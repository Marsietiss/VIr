//! How long the drain of the queued texture uploads may keep the thread that submits
//! (`Host::texture_send`): a time budget for the uploads that can wait, the same work moved to
//! other threads where it can be, and the counts of both.
//!
//! The thread that submits (`crate::submitahead`) sends, ahead of each submission's lists,
//! everything the registry of textures has queued. Nothing bounded that: what a burst of the
//! title's streaming brought was made, copied and shown in the next submission, however much it
//! was, and the present waits for that thread. A frame must not wait for data still coming in:
//! the older levels stay on the screen until the new ones are there.
//!
//! **What may wait** (`LARP_TEX_DRAIN_BUDGET_US`). The mip handles' queue (`crate::mips::Op`),
//! where the title's streamed and loaded textures are: the bytes are detiled into our own upload
//! memory by the storage workers before an op is queued, so an op that waits borrows nothing of
//! the title's. A texture no drain has shown waits *behind* the handle's entry of the registry
//! (`crate::texevents::handle_shows`), every slot is made from the entry, and so until its drain
//! every draw sees the older texture whole. The one that does not wait is the texture that became
//! an entry with no drain behind it (a handle's first: there is no older one), which a slot may
//! name already: it is marked when it becomes the entry ([`Marks::at_once`]) and its ops, and
//! every op they follow from ([`plan`]), go with the next submission whatever the time.
//!
//! **What may not.** The textures the title places in its own memory (`crate::texevents::take`).
//! Their first uploads may be read by the submission's draws (shaders index the heap: which slots
//! a list reads is not known). Their later uploads are no better: a view is written before its
//! bytes land, so the upload that brings them *is* a later one, and what the texture held before is
//! whatever the memory held; nothing the layer knows tells that from older contents that are whole.
//! So all of them go with the next submission, as before, and only the reading is helped
//! (`LARP_TEX_DRAIN_OFFTHREAD`). As none waits, a drain still takes that whole queue at once and
//! its count of reserved bytes (`Queue::taken`) stays right.
//!
//! **The order.** Ops that touch one texture, or show one handle, never change places: an op
//! waits if one before it that it follows from does. What waits goes back to the front of the
//! queue in its order.
//!
//! **The budget is a frame's**, not a drain's: a frame has some tens of submissions, each with its
//! drain, and what they spent is added up ([`Period`]). It doubles every [`AGE_STEP`] frames while
//! a rest is left, up to 64 times, and one op that may wait goes each frame at least, so a rest
//! always ends.
//!
//! Both switches off: `crate::mips::take` and `crate::texevents::take` as before.
//!
//! `LARP_TEX_MAKE_AHEAD` is for the textures themselves, whoever makes them ([`make_ahead`]).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::host::FastSet;

/// A number read from the environment at the first ask and set live by the control port.
pub(crate) struct Live(AtomicU64);

impl Live {
    const UNREAD: u64 = u64::MAX;

    pub(crate) const fn new() -> Live {
        Live(AtomicU64::new(Self::UNREAD))
    }

    pub(crate) fn get(&self, launch: impl FnOnce() -> u64) -> u64 {
        match self.0.load(Relaxed) {
            Self::UNREAD => {
                // (One set live meanwhile stays.)
                let read = launch();
                self.0.compare_exchange(Self::UNREAD, read, Relaxed, Relaxed).map_or_else(|set| set, |_| read)
            }
            set => set,
        }
    }

    /// Sets it; what it was.
    pub(crate) fn set(&self, to: u64, launch: impl FnOnce() -> u64) -> u64 {
        let was = self.get(launch);
        self.0.store(to, Relaxed);
        was
    }
}

const BUDGET: &str = "LARP_TEX_DRAIN_BUDGET_US";
const OFFTHREAD: &str = "LARP_TEX_DRAIN_OFFTHREAD";
const AHEAD: &str = "LARP_TEX_MAKE_AHEAD";
static BUDGET_US: Live = Live::new();
static OFF: Live = Live::new();
static AHEAD_ON: Live = Live::new();
/// `LARP_TEX_DRAIN_OFFTHREAD` or `LARP_TEX_MAKE_AHEAD` was on at some time of the run: textures may
/// have been made ahead (`crate::texevents::precreates` keeps their counts from then on).
static AHEAD_EVER: AtomicBool = AtomicBool::new(false);

/// The most a budget may be: a second.
pub(crate) const MOST_US: u64 = 1_000_000;

/// The budget a value of the variable says, in microseconds; unset, empty or 0: none.
pub(crate) fn budget_of(value: Option<&str>) -> Result<u64, String> {
    let value = value.unwrap_or("").trim();
    if value.is_empty() {
        return Ok(0);
    }
    match value.parse::<u64>() {
        Ok(us) if us <= MOST_US => Ok(us),
        _ => Err(format!("microseconds a frame, 1..={MOST_US}, or 0 for no budget")),
    }
}

fn budget_at_launch() -> u64 {
    match budget_of(std::env::var(BUDGET).ok().as_deref()) {
        Ok(0) => 0,
        Ok(us) => {
            tracing::info!("{BUDGET}={us}: texture uploads that may wait go to a later frame past {us} us a frame");
            us
        }
        Err(wants) => {
            tracing::warn!("{BUDGET} wants {wants}: no budget");
            0
        }
    }
}

fn off_at_launch() -> u64 {
    let on = larp_core::switch::on(OFFTHREAD);
    if on {
        AHEAD_EVER.store(true, Relaxed);
        tracing::info!("{OFFTHREAD}=1: textures made and title bytes read for the drains on other threads");
    }
    u64::from(on)
}

fn ahead_at_launch() -> u64 {
    let on = larp_core::switch::on(AHEAD);
    if on {
        AHEAD_EVER.store(true, Relaxed);
        tracing::info!(
            "{AHEAD}=1: the mip handles' textures made when their copies are queued, the textures' heaps with their \
             pool's lock let go and one ahead"
        );
    }
    u64::from(on)
}

/// `LARP_TEX_DRAIN_BUDGET_US` in force, in microseconds (0, the default: no budget). A test
/// override is per thread.
fn budget_us() -> u64 {
    #[cfg(test)]
    if let Some(value) = larp_core::switch::override_raw(BUDGET) {
        return budget_of(value.as_deref()).unwrap_or(0);
    }
    BUDGET_US.get(budget_at_launch)
}

/// `LARP_TEX_DRAIN_OFFTHREAD` in force (off by default). A test override is per thread.
pub(crate) fn offthread() -> bool {
    #[cfg(test)]
    if let Some(value) = larp_core::switch::override_raw(OFFTHREAD) {
        return larp_core::switch::on_value(OFFTHREAD, value.as_deref());
    }
    OFF.get(off_at_launch) != 0
}

/// `LARP_TEX_MAKE_AHEAD` in force (off by default): the textures of the mip handles' queued ops are
/// made by the thread `larp-mips-ahead` (as with `LARP_MIPS_AHEAD`), and the heaps textures are placed
/// in are made with the lock of their pool let go, the next one ahead of need (`crate::texheap`). A
/// test override is per thread.
pub(crate) fn make_ahead() -> bool {
    #[cfg(test)]
    if let Some(value) = larp_core::switch::override_raw(AHEAD) {
        return larp_core::switch::on_value(AHEAD, value.as_deref());
    }
    AHEAD_ON.get(ahead_at_launch) != 0
}

/// Whether a switch here that makes textures ahead was on at any time of the run.
pub(crate) fn made_ahead_ever() -> bool {
    AHEAD_EVER.load(Relaxed)
}

/// The control port's `tex_drain_budget_us`: the budget from the next drain on, 0 for none; the
/// one before.
pub fn set_budget_live(us: u64) -> Result<u64, String> {
    if us > MOST_US {
        return Err(format!("tex_drain_budget_us: at most {MOST_US}"));
    }
    Ok(BUDGET_US.set(us, budget_at_launch))
}

/// The control port's `tex_drain_offthread`, from the next upload and drain on; what it was.
pub fn set_offthread_live(on: bool) -> bool {
    if on {
        AHEAD_EVER.store(true, Relaxed);
    }
    OFF.set(u64::from(on), off_at_launch) != 0
}

/// The control port's `tex_make_ahead`, from the next texture on; what it was.
pub fn set_make_ahead_live(on: bool) -> bool {
    if on {
        AHEAD_EVER.store(true, Relaxed);
    }
    AHEAD_ON.set(u64::from(on), ahead_at_launch) != 0
}

/// What the drains keep with a texture of the registry.
#[derive(Default)]
pub(crate) struct Marks {
    /// It may be read with no drain behind it: it became an entry unsent (a handle's first), or
    /// its place needs its copies at once (`crate::mips`, the textures moved to another heap).
    at_once: AtomicBool,
    /// The period ([`Period::number`]) whose drain handed it to the thread that makes textures
    /// ahead; 0: none did.
    handed: AtomicU64,
}

/// How many frames a texture handed to another thread is waited for before the drain makes it.
const HANDED_FRAMES: u64 = 8;

impl Marks {
    /// Its copies go with the next submission.
    pub(crate) fn set_at_once(&self) {
        self.at_once.store(true, Relaxed);
    }

    /// Whether its copies must go with the next submission as long as no drain has shown it.
    pub(crate) fn at_once(&self) -> bool {
        self.at_once.load(Relaxed)
    }

    /// Whether a drain of period `number` leaves the making of it to another thread, which it is
    /// handed to with `send` the first time (false: refused).
    fn hand_over(&self, number: u64, send: impl FnOnce() -> bool) -> bool {
        match self.handed.load(Relaxed) {
            0 => {
                if !send() {
                    return false;
                }
                self.handed.store(number.max(1), Relaxed);
                add(HANDED, 1);
                true
            }
            at => number.saturating_sub(at) < HANDED_FRAMES,
        }
    }
}

/// What a queued op touches: the texture it writes, the texture it reads (by address), the handle
/// it shows; and whether it must go now.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Touch {
    pub(crate) writes: Option<usize>,
    pub(crate) reads: Option<usize>,
    pub(crate) handle: Option<u64>,
    pub(crate) urgent: bool,
}

/// What a set of ops touches.
#[derive(Default)]
struct Touched {
    written: FastSet<usize>,
    read: FastSet<usize>,
    handles: FastSet<u64>,
}

impl Touched {
    fn add(&mut self, t: &Touch) {
        self.written.extend(t.writes);
        self.read.extend(t.reads);
        self.handles.extend(t.handle);
    }

    /// Whether `t` and one of these may not change places.
    fn meets(&self, t: &Touch) -> bool {
        t.writes.is_some_and(|w| self.written.contains(&w) || self.read.contains(&w))
            || t.reads.is_some_and(|r| self.written.contains(&r))
            || t.handle.is_some_and(|h| self.handles.contains(&h))
    }
}

/// Which of the queued `ops` go now (by place). Every urgent one does, with every earlier one it
/// may not go before: `may(i, true)` is told, and its answer does not count. Then, in order, each
/// other one goes if it follows from none left waiting and `may(i, false)` allows it.
pub(crate) fn plan(ops: &[Touch], mut may: impl FnMut(usize, bool) -> bool) -> Vec<bool> {
    let mut now = vec![false; ops.len()];
    if ops.iter().any(|t| t.urgent) {
        let mut needed = Touched::default();
        for (i, t) in ops.iter().enumerate().rev() {
            if t.urgent || needed.meets(t) {
                now[i] = true;
                needed.add(t);
            }
        }
        for i in (0..ops.len()).filter(|&i| now[i]) {
            may(i, true);
        }
    }
    let mut waiting = Touched::default();
    for (i, t) in ops.iter().enumerate() {
        if now[i] {
            continue;
        }
        if !waiting.meets(t) && may(i, false) {
            now[i] = true;
        } else {
            waiting.add(t);
        }
    }
    now
}

/// `items` in two, each in its order: those that go `now`, and the rest.
pub(crate) fn split<T>(items: Vec<T>, now: &[bool]) -> (Vec<T>, Vec<T>) {
    if now.iter().all(|&n| n) {
        return (items, Vec::new());
    }
    let (mut go, mut rest) = (Vec::with_capacity(items.len()), Vec::new());
    for (item, &n) in items.into_iter().zip(now) {
        if n { go.push(item) } else { rest.push(item) }
    }
    (go, rest)
}

/// Puts the `rest` of a drain back at the front of `queue`, ahead of what came meanwhile.
pub(crate) fn put_back<T>(queue: &mut Vec<T>, mut rest: Vec<T>) {
    rest.append(queue);
    *queue = rest;
}

/// The frames a rest has been left for before the budget doubles (again).
const AGE_STEP: u64 = 16;
/// How often it doubles at most.
const AGE_MOST: u64 = 6;

/// The budget of a frame, in nanoseconds, `age` frames after the queue last emptied.
fn aged(budget_us: u64, age: u64) -> u64 {
    (budget_us * 1_000) << (age / AGE_STEP).min(AGE_MOST)
}

/// What one budget is for: a frame of the title's, or [`Period::LONGEST`] where none is presented
/// meanwhile (a loading with submissions and no present must not stop the uploads).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Period {
    /// Periods so far; 0: none.
    number: u64,
    frame: u64,
    began: Option<Instant>,
    /// Nanoseconds its drains took so far.
    used: u64,
    /// Ops its drains took that could have waited.
    willing: u64,
    /// Ops the last drain left, and the periods in a row that began with some left.
    rest: usize,
    age: u64,
}

impl Period {
    const LONGEST: Duration = Duration::from_millis(100);

    /// The period of a drain at `now`, in `frame`: this one or the next.
    fn at(self, frame: u64, now: Instant) -> Period {
        let over = self.began.is_none_or(|b| now.saturating_duration_since(b) >= Self::LONGEST);
        if self.frame == frame && !over {
            return self;
        }
        Period {
            number: self.number + 1,
            frame,
            began: Some(now),
            used: 0,
            willing: 0,
            rest: self.rest,
            age: if self.rest == 0 { 0 } else { self.age + 1 },
        }
    }
}

/// As the last drain left it. (One drain at a time: the lock is never waited for.)
static PERIOD: Mutex<Period> =
    Mutex::new(Period { number: 0, frame: 0, began: None, used: 0, willing: 0, rest: 0, age: 0 });

/// `took` more of the frame's time went to its drains, behind their end: the thread that submits
/// recorded what was left of them, or waited for who did (`LARP_TEX_DRAIN_IN_PRELUDE`).
pub(crate) fn later(took: Duration) {
    PERIOD.lock().unwrap_or_else(|e| e.into_inner()).used += took.as_nanos() as u64;
}

/// What recording one op and showing it takes, in nanoseconds, from the sends so far; a send's
/// own cost (its list, its submission) apart, and kept between bounds so that a run of small
/// sends, which are nearly all that cost, does not make the next ones smaller.
static OP_NS: AtomicU64 = AtomicU64::new(3_000);
const SEND_NS: u64 = 100_000;

fn op_ns_after(was: u64, ops: u64, took_ns: u64) -> u64 {
    let one = (took_ns.saturating_sub(SEND_NS) / ops.max(1)).clamp(1_000, 50_000);
    (was * 7 + one) / 8
}

/// One drain of the queued texture uploads: its clock, its budget and what it did. One at a time
/// (`Host::submit_locked` holds the lock over the sends).
pub(crate) struct Meter {
    began: Instant,
    period: Period,
    /// The frame's, in nanoseconds, if it has a budget.
    limit: Option<u64>,
    offthread: bool,
    /// Expected of the ops taken, to be spent when they are recorded.
    expected: u64,
    op_ns: u64,
    handles_us: u64,
    placed_us: u64,
    worked: bool,
    #[cfg(test)]
    clock: Option<u64>,
}

impl Meter {
    /// A drain begins.
    pub(crate) fn begin() -> Meter {
        let began = Instant::now();
        let period = PERIOD.lock().unwrap_or_else(|e| e.into_inner()).at(crate::frame::current(), began);
        let budget = budget_us();
        Meter {
            began,
            period,
            limit: (budget != 0).then(|| aged(budget, period.age)),
            offthread: offthread(),
            expected: 0,
            op_ns: OP_NS.load(Relaxed),
            handles_us: 0,
            placed_us: 0,
            worked: false,
            #[cfg(test)]
            clock: None,
        }
    }

    /// Whether ops may be left waiting at all: a switch is on.
    pub(crate) fn on(&self) -> bool {
        self.limit.is_some() || self.offthread
    }

    /// What the frame's drains used, this one so far and what it has to record yet among it.
    fn spent(&self) -> u64 {
        #[cfg(test)]
        if let Some(ns) = self.clock {
            return self.period.used + ns + self.expected;
        }
        self.period.used + self.began.elapsed().as_nanos() as u64 + self.expected
    }

    /// Whether an op that can wait has to: the frame's time is used, and one such went in it.
    fn full(&self) -> bool {
        self.period.willing > 0 && self.limit.is_some_and(|limit| self.spent() >= limit)
    }

    /// [`plan`]'s question for an op whose texture keeps `marks`: whether it goes now. `unmade`:
    /// the texture is to be made first, by the drain with `make`, or ahead by the thread it is
    /// handed to with `send` (false: it takes no more) while the op waits.
    pub(crate) fn may(
        &mut self,
        urgent: bool,
        marks: &Marks,
        unmade: bool,
        send: impl FnOnce() -> bool,
        make: impl FnOnce(),
    ) -> bool {
        if !urgent {
            // (Handed over whether or not there is time: it is made by the time there is.)
            if unmade && self.offthread && marks.hand_over(self.period.number, send) {
                return false;
            }
            if self.full() {
                return false;
            }
            self.period.willing += 1;
        }
        let began = (urgent && unmade).then(Instant::now);
        if unmade {
            make();
        }
        self.expected += self.op_ns;
        if urgent {
            add(URGENT, 1);
            add(URGENT_NS, self.op_ns + began.map_or(0, |b| b.elapsed().as_nanos() as u64));
        }
        true
    }

    /// The ops planned (`now`, as queued) were parted: the rest is counted, each op once.
    pub(crate) fn parted(&mut self, now: &[bool]) {
        let rest = now.iter().filter(|&&n| !n).count();
        // (What the drain before left is at the queue's front.)
        let new = now.iter().skip(self.period.rest).filter(|&&n| !n).count();
        add(PUT_OFF, new as u64);
        most(MOST_REST, rest as u64);
        self.period.rest = rest;
        if rest == 0 {
            self.period.age = 0;
        }
        most(MOST_AGE, self.period.age);
    }

    /// Every op queued goes (both switches off, or none queued).
    pub(crate) fn all(&mut self) {
        (self.period.rest, self.period.age) = (0, 0);
    }

    /// `ops` ops of the handles, `levels` mip levels copied among them, were recorded, sent and shown in
    /// `took`.
    pub(crate) fn handles_sent(&mut self, ops: usize, levels: u64, took: Duration) {
        self.worked = true;
        add(OPS, ops as u64);
        add(LEVELS, levels);
        most(MOST_LEVELS, levels);
        crate::hitchline::mip_levels(levels);
        if self.on() {
            OP_NS.store(op_ns_after(self.op_ns, ops as u64, took.as_nanos() as u64), Relaxed);
        }
    }

    /// The handles' part is over; the placed textures' begins.
    pub(crate) fn handles_done(&mut self) {
        self.handles_us = self.began.elapsed().as_micros() as u64;
    }

    /// The placed textures' part is over (`worked`: something waited there).
    pub(crate) fn placed_done(&mut self, worked: bool) {
        self.worked |= worked;
        self.placed_us = (self.began.elapsed().as_micros() as u64).saturating_sub(self.handles_us);
    }

    /// The drain is over: its time is the frame's, and counted if it had anything to do.
    pub(crate) fn end(mut self) {
        let took = self.began.elapsed();
        self.period.used += took.as_nanos() as u64;
        *PERIOD.lock().unwrap_or_else(|e| e.into_inner()) = self.period;
        let us = took.as_micros() as u64;
        if !self.worked && us < 1_000 {
            return;
        }
        add(DRAINS, 1);
        add(DRAIN_US, us);
        crate::hitchline::waited(crate::hitchline::Wait::Drain, us);
        most(MOST_US_ALL, us);
        most(MOST_US_HANDLES, self.handles_us);
        most(MOST_US_PLACED, self.placed_us);
    }
}

const DRAINS: usize = 0;
const DRAIN_US: usize = 1;
const OPS: usize = 2;
const URGENT: usize = 3;
const URGENT_NS: usize = 4;
const PUT_OFF: usize = 5;
const MADE: usize = 6;
const MADE_US: usize = 7;
const HANDED: usize = 8;
const PLACED_FIRST: usize = 9;
const PLACED_AGAIN: usize = 10;
const PLACED_US: usize = 11;
const EARLY: usize = 12;
const JOINED: usize = 13;
const MADE_ELSEWHERE: usize = 14;
const HEAPS: usize = 15;
const HEAPS_US: usize = 16;
const SPARES_TAKEN: usize = 17;
const SPARES_MADE: usize = 18;
const LEVELS: usize = 19;
const N: usize = 20;
/// Since the start.
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

const MOST_US_ALL: usize = 0;
const MOST_US_HANDLES: usize = 1;
const MOST_US_PLACED: usize = 2;
const MOST_REST: usize = 3;
const MOST_AGE: usize = 4;
const MOST_US_MADE: usize = 5;
const MOST_US_HEAP: usize = 6;
const MOST_US_SPARE: usize = 7;
const MOST_LEVELS: usize = 8;
const MOSTS_N: usize = 9;
/// Since the last line.
static MOSTS: [AtomicU64; MOSTS_N] = [const { AtomicU64::new(0) }; MOSTS_N];

fn add(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Relaxed);
}

fn most(what: usize, n: u64) {
    MOSTS[what].fetch_max(n, Relaxed);
}

/// The drains since the start, for `crate::hitchline`: the handles' ops they sent, the uploads of
/// placed textures, the ops put off.
pub(crate) fn totals() -> [u64; 3] {
    let at = |i: usize| COUNTS[i].load(Relaxed);
    [at(OPS), at(PLACED_FIRST) + at(PLACED_AGAIN), at(PUT_OFF)]
}

/// A host texture of the registry was made in `took` (or waited for, where another thread was making
/// it): by a drain (`here`), which the thread that submits waited for, or by another thread.
pub(crate) fn made(here: bool, took: Duration) {
    let us = took.as_micros() as u64;
    if here {
        add(MADE, 1);
        add(MADE_US, us);
        most(MOST_US_MADE, us);
    } else {
        add(MADE_ELSEWHERE, 1);
    }
    crate::hitchline::texture_made(us, here);
}

/// `n` heaps were made in `us` for a texture that found no room, by its maker.
pub(crate) fn heaps_made(n: u64, us: u64) {
    add(HEAPS, n);
    add(HEAPS_US, us);
    most(MOST_US_HEAP, us);
    crate::hitchline::waited_n(crate::hitchline::Wait::Heap, us, n);
}

/// `n` textures without room took a heap made ahead (`LARP_TEX_MAKE_AHEAD`).
pub(crate) fn spares_taken(n: u64) {
    add(SPARES_TAKEN, n);
}

/// A heap was made ahead in `us`.
pub(crate) fn spare_made(us: u64) {
    add(SPARES_MADE, 1);
    most(MOST_US_SPARE, us);
}

/// A drain took `first` first uploads of placed textures and `again` later ones, and spent `took`
/// on having their bytes.
pub(crate) fn placed(first: u64, again: u64, took: Duration) {
    add(PLACED_FIRST, first);
    add(PLACED_AGAIN, again);
    add(PLACED_US, took.as_micros() as u64);
}

/// A write of the layer's handed `n` uploads to the texture threads (`LARP_TEX_DRAIN_OFFTHREAD`).
pub(crate) fn early(n: usize) {
    add(EARLY, n as u64);
}

/// A write of the layer's found an upload of its texture queued and not begun, which reads its
/// bytes too.
pub(crate) fn joined() {
    add(JOINED, 1);
}

/// The line of the drains since the last, over `frames` frames; none without one.
pub(crate) fn line(frames: f64) {
    static BEFORE: Mutex<[u64; N]> = Mutex::new([0; N]);
    if frames <= 0.0 {
        return;
    }
    let c: [u64; N] = {
        let mut before = BEFORE.lock().unwrap_or_else(|e| e.into_inner());
        let now: [u64; N] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
        if now[DRAINS] == before[DRAINS] {
            return;
        }
        let since = std::array::from_fn(|i| now[i] - before[i]);
        *before = now;
        since
    };
    let m: [u64; MOSTS_N] = std::array::from_fn(|i| MOSTS[i].swap(0, Relaxed));
    let per = |i: usize| c[i] as f64 / frames;
    let ms = |us: u64| us as f64 / 1e3;
    tracing::info!(
        "texture drain ({BUDGET}={}, {OFFTHREAD}={}), over {frames:.0} frames: {:.1} drains and {:.3} ms a frame, the \
         longest {:.2} ms (handles' part at most {:.2}, placed textures' {:.2}); handles: {:.1} ops and {:.1} levels copied a frame, at most \
         {} levels in one drain, {} ops in all could not wait ({:.1} ms), {} put off, at most {} left and for {} frames in a row; {} textures made by the \
         drains ({:.1} ms, the longest {:.2}), {} by other threads ({AHEAD}={}), {} handed over; placed: {} first uploads and {} later ones, none can wait ({:.1} ms), \
         {} handed over at their write, {} joined; heaps for textures: {} made for a texture that needed it \
         ({:.1} ms, the longest {:.2}), {} made ahead (the longest {:.2} ms), {} of those taken",
        budget_us(),
        u8::from(offthread()),
        per(DRAINS),
        ms(c[DRAIN_US]) / frames,
        ms(m[MOST_US_ALL]),
        ms(m[MOST_US_HANDLES]),
        ms(m[MOST_US_PLACED]),
        per(OPS),
        per(LEVELS),
        m[MOST_LEVELS],
        c[URGENT],
        c[URGENT_NS] as f64 / 1e6,
        c[PUT_OFF],
        m[MOST_REST],
        m[MOST_AGE],
        c[MADE],
        ms(c[MADE_US]),
        ms(m[MOST_US_MADE]),
        c[MADE_ELSEWHERE],
        u8::from(make_ahead()),
        c[HANDED],
        c[PLACED_FIRST],
        c[PLACED_AGAIN],
        ms(c[PLACED_US]),
        c[EARLY],
        c[JOINED],
        c[HEAPS],
        ms(c[HEAPS_US]),
        ms(m[MOST_US_HEAP]),
        c[SPARES_MADE],
        ms(m[MOST_US_SPARE]),
        c[SPARES_TAKEN],
    );
}

#[cfg(test)]
impl Meter {
    /// The first drain of period `number`, which has a budget of `limit` nanoseconds; its clock
    /// stands at 0 and its ops are expected to take `op_ns` each.
    pub(crate) fn for_test(limit: Option<u64>, offthread: bool, number: u64, op_ns: u64) -> Meter {
        let period = Period { number, ..Period::default() };
        Meter { period, limit, offthread, op_ns, clock: Some(0), ..Meter::begin() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn upload(into: usize) -> Touch {
        Touch { writes: Some(into), ..Touch::default() }
    }

    fn copy(from: usize, into: usize) -> Touch {
        Touch { writes: Some(into), reads: Some(from), ..Touch::default() }
    }

    fn shows(handle: u64, hosted: usize) -> Touch {
        Touch { reads: Some(hosted), handle: Some(handle), ..Touch::default() }
    }

    fn urgent(t: Touch) -> Touch {
        Touch { urgent: true, ..t }
    }

    #[test]
    fn a_budget_is_microseconds_and_off_unless_set() {
        assert_eq!(budget_of(None), Ok(0));
        assert_eq!(budget_of(Some("")), Ok(0));
        assert_eq!(budget_of(Some("0 ")), Ok(0));
        assert_eq!(budget_of(Some(" 1500 ")), Ok(1500));
        assert!(budget_of(Some("1ms")).is_err());
        assert!(budget_of(Some("1000001")).is_err());
        larp_core::switch::set_override(BUDGET, None);
        larp_core::switch::set_override(OFFTHREAD, None);
        assert!(!Meter::begin().on(), "unset: today's drain");
        larp_core::switch::set_override(BUDGET, Some("500"));
        assert!(Meter::begin().limit.is_some_and(|l| l >= 500_000));
        larp_core::switch::set_override(BUDGET, Some("0"));
        larp_core::switch::set_override(OFFTHREAD, Some("1"));
        let m = Meter::begin();
        assert!(m.on() && m.limit.is_none() && m.offthread);
        larp_core::switch::set_override(OFFTHREAD, None);
        larp_core::switch::set_override(BUDGET, None);
        assert!(set_budget_live(MOST_US + 1).is_err());
    }

    #[test]
    fn a_live_value_replaces_the_launch_one_and_says_what_was() {
        let live = Live::new();
        assert_eq!(live.get(|| 700), 700);
        assert_eq!(live.get(|| unreachable!("read once")), 700);
        assert_eq!(live.set(0, || unreachable!()), 700);
        assert_eq!(live.get(|| unreachable!()), 0);
        // Set before any drain asked: the launch value is still what it was.
        let live = Live::new();
        assert_eq!(live.set(300, || 900), 900);
        assert_eq!(live.get(|| unreachable!()), 300);
    }

    #[test]
    fn with_time_for_all_the_order_is_the_queues() {
        let ops = [upload(1), shows(7, 1), copy(1, 2), urgent(shows(8, 3)), shows(7, 2)];
        let now = plan(&ops, |_, _| true);
        assert_eq!(now, [true; 5]);
        let (go, rest) = split(vec![0, 1, 2, 3, 4], &now);
        assert_eq!(go, [0, 1, 2, 3, 4]);
        assert!(rest.is_empty());
    }

    /// No time at all: what is urgent goes, with all it follows from, and nothing else.
    #[test]
    fn what_is_urgent_goes_with_all_it_follows_from() {
        let ops = [
            upload(1),           // 0: into the source of the urgent one's copy
            upload(9),           // 1: of another texture
            shows(7, 1),         // 2: the source shown by another handle: no part of it
            copy(1, 2),          // 3: into the urgent one's texture
            upload(2),           // 4: as 3
            urgent(shows(8, 2)), // 5
            shows(6, 9),         // 6
            upload(3),           // 7: of another texture, after it
        ];
        let mut asked = Vec::new();
        let now = plan(&ops, |i, urgent| {
            asked.push((i, urgent));
            false
        });
        assert_eq!(now, [true, false, false, true, true, true, false, false]);
        assert_eq!(asked[..4], [(0, true), (3, true), (4, true), (5, true)]);
        // 6 follows from 1, which waits: not even asked.
        assert_eq!(asked[4..], [(1, false), (2, false), (7, false)]);
    }

    #[test]
    fn what_follows_from_a_waiting_one_waits_and_the_rest_may_go() {
        let ops = [upload(1), shows(7, 1), upload(2), shows(8, 2), copy(1, 3), shows(7, 4)];
        // Only the first has to wait for its own sake.
        let now = plan(&ops, |i, _| i != 0);
        assert_eq!(now, [false, false, true, true, false, false]);
    }

    /// Queues of any shape, any answers: the urgent go at once, no two ops that may not change
    /// places do over the drains, and every op goes exactly once.
    #[test]
    fn over_the_drains_no_dependent_ops_change_places_and_none_is_lost() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for _ in 0..400 {
            let mut queue: Vec<(usize, Touch)> = Vec::new();
            let mut all: Vec<Touch> = Vec::new();
            let mut sent: Vec<usize> = Vec::new();
            for drain in 0..60 {
                if drain < 6 {
                    for _ in 0..next(8) {
                        let (a, b) = (next(6) as usize, next(6) as usize);
                        let op = match next(3) {
                            0 => upload(a),
                            1 => copy(a, b + 10),
                            _ => shows(next(4), a + 10 * next(2) as usize),
                        };
                        let op = Touch { urgent: next(6) == 0, ..op };
                        queue.push((all.len(), op));
                        all.push(op);
                    }
                }
                let touches: Vec<Touch> = queue.iter().map(|(_, t)| *t).collect();
                let mut willing = 0;
                let now = plan(&touches, |_, urgent| {
                    willing += u32::from(!urgent);
                    // (One that can wait goes each frame, as `Meter::full` has it.)
                    urgent || willing == 1 || next(3) == 0
                });
                for (t, &n) in touches.iter().zip(&now) {
                    assert!(n || !t.urgent, "an urgent op was left");
                }
                let (go, rest) = split(std::mem::take(&mut queue), &now);
                sent.extend(go.iter().map(|(i, _)| *i));
                put_back(&mut queue, rest);
                assert!(queue.windows(2).all(|w| w[0].0 < w[1].0), "the rest keeps its order");
            }
            assert!(queue.is_empty(), "a rest always ends");
            let mut once = sent.clone();
            once.sort_unstable();
            assert_eq!(once, (0..all.len()).collect::<Vec<_>>(), "each once");
            let place: std::collections::HashMap<usize, usize> =
                sent.iter().enumerate().map(|(at, &i)| (i, at)).collect();
            for i in 0..all.len() {
                for j in i + 1..all.len() {
                    let mut one = Touched::default();
                    one.add(&all[i]);
                    if one.meets(&all[j]) {
                        assert!(place[&i] < place[&j], "{i} {:?} and {j} {:?} changed places", all[i], all[j]);
                    }
                }
            }
        }
    }

    #[test]
    fn what_waited_goes_back_ahead_of_what_came_meanwhile() {
        let mut queue = vec![5, 6];
        put_back(&mut queue, vec![2, 4]);
        assert_eq!(queue, [2, 4, 5, 6]);
        put_back(&mut queue, Vec::new());
        assert_eq!(queue, [2, 4, 5, 6]);
    }

    /// The budget stops the ops that can wait, never an urgent one, and lets one go at least.
    #[test]
    fn the_budget_stops_only_what_can_wait() {
        let marks = Marks::default();
        let go = |m: &mut Meter, urgent: bool| m.may(urgent, &marks, false, || unreachable!(), || unreachable!());
        let mut m = Meter::for_test(Some(10_000), false, 1, 4_000);
        assert!(go(&mut m, false) && go(&mut m, false) && go(&mut m, false), "0, 4 and 8 us used");
        assert!(!go(&mut m, false), "12 us used");
        assert!(go(&mut m, true), "urgent");
        // The urgent ones used it all: one that can wait goes all the same.
        let mut m = Meter::for_test(Some(10_000), false, 1, 4_000);
        m.clock = Some(50_000);
        assert!(go(&mut m, true));
        assert!(go(&mut m, false));
        assert!(!go(&mut m, false));
        // No budget: no end.
        let mut m = Meter::for_test(None, true, 1, 1_000_000);
        assert!((0..1000).all(|_| go(&mut m, false)));
    }

    #[test]
    fn a_rest_doubles_the_budget_until_it_ends() {
        assert_eq!(aged(500, 0), 500_000);
        assert_eq!(aged(500, 15), 500_000);
        assert_eq!(aged(500, 16), 1_000_000);
        assert_eq!(aged(500, 96), 32_000_000);
        assert_eq!(aged(500, u64::MAX), 32_000_000);
        assert_eq!(aged(MOST_US, u64::MAX), 64_000_000_000);
    }

    /// A frame's drains share one budget; the next frame has a new one, as has a time without a
    /// present; what is left ages by frames, not by drains.
    #[test]
    fn the_budget_is_a_frames_and_a_rest_ages_by_frames() {
        let t = Instant::now();
        let ms = Duration::from_millis;
        let first = Period::default().at(7, t);
        assert_eq!((first.number, first.frame, first.age), (1, 7, 0));
        let used = Period { used: 900, willing: 2, rest: 3, ..first };
        assert_eq!(used.at(7, t + ms(99)), used, "the same frame's next drain");
        let next = used.at(8, t + ms(16));
        assert_eq!((next.number, next.used, next.willing, next.rest, next.age), (2, 0, 0, 3, 1));
        let still = used.at(7, t + ms(100));
        assert_eq!((still.number, still.used, still.age), (2, 0, 1), "no present for 100 ms");
        assert_eq!(Period { rest: 0, age: 5, ..next }.at(9, t + ms(32)).age, 0);

        let marks = Marks::default();
        let go = |m: &mut Meter| m.may(false, &marks, false, || unreachable!(), || unreachable!());
        let mut m = Meter::for_test(Some(10_000), false, 1, 1_000);
        (m.period.used, m.period.willing) = (10_000, 1);
        assert!(!go(&mut m), "the drains before used it");
        m.period.willing = 0;
        assert!(go(&mut m) && !go(&mut m), "one goes each frame");
    }

    /// Each op that waits is counted put off once, however many drains leave it.
    #[test]
    fn a_rest_is_counted_once_and_remembered() {
        let mut m = Meter::for_test(Some(1), false, 1, 0);
        let before = COUNTS[PUT_OFF].load(Relaxed);
        m.parted(&[true, false, false]);
        assert_eq!((m.period.rest, COUNTS[PUT_OFF].load(Relaxed) - before), (2, 2));
        m.parted(&[false, false, true, false]);
        assert_eq!((m.period.rest, COUNTS[PUT_OFF].load(Relaxed) - before), (3, 3));
        m.period.age = 4;
        m.parted(&[true; 3]);
        assert_eq!((m.period.rest, m.period.age, COUNTS[PUT_OFF].load(Relaxed) - before), (0, 0, 3));
    }

    /// `LARP_TEX_DRAIN_OFFTHREAD`: a texture to be made is handed over once and waited for so many
    /// frames, then made by the drain; an urgent one is made at once, as is one no thread takes.
    #[test]
    fn a_texture_handed_over_is_waited_for_and_then_made_here() {
        let marks = Marks::default();
        let (sent, made) = (std::cell::Cell::new(0), std::cell::Cell::new(0));
        let drain = |number: u64, marks: &Marks, urgent: bool, takes: bool| {
            let mut m = Meter::for_test(None, true, number, 0);
            let send = || {
                sent.set(sent.get() + 1);
                takes
            };
            m.may(urgent, marks, true, send, || made.set(made.get() + 1))
        };
        for number in 5..5 + HANDED_FRAMES {
            assert!(!drain(number, &marks, false, true));
        }
        assert_eq!((sent.get(), made.get()), (1, 0));
        assert!(drain(5 + HANDED_FRAMES, &marks, false, true));
        assert_eq!((sent.get(), made.get()), (1, 1));
        let other = Marks::default();
        assert!(drain(1, &other, true, true), "urgent");
        assert_eq!((sent.get(), made.get()), (1, 2));
        assert!(drain(1, &other, false, false), "no thread takes it");
        assert_eq!((sent.get(), made.get()), (2, 3));
        // The switch off: made here, handed to none.
        let mut m = Meter::for_test(Some(1), false, 1, 0);
        assert!(m.may(false, &other, true, || unreachable!(), || made.set(made.get() + 1)));
        assert_eq!(made.get(), 4);
    }

    #[test]
    fn the_cost_of_an_op_follows_the_sends_within_bounds() {
        // A send of one op is all its own cost: not an op of 120 us.
        assert!(op_ns_after(3_000, 1, 120_000) < 6_000);
        assert_eq!(op_ns_after(3_000, 100, 400_000), 3_000);
        let mut ns = 3_000;
        for _ in 0..100 {
            ns = op_ns_after(ns, 1, 80_000_000);
        }
        assert!((45_000..=50_000).contains(&ns));
        for _ in 0..100 {
            ns = op_ns_after(ns, 10, 0);
        }
        assert!((1_000..=1_010).contains(&ns));
    }
}
