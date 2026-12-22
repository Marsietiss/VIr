//! RAM-TWIN-1: no PC-side twin for title GPU memory only the card uses,
//! decided per range by what the CPU does with it. `LARP_RAM_CARD_ONLY`:
//! unset or `0` off (one env read, nothing else); `2` measure only; `1`
//! measure and give back. Needs `LARP_RAM=count` (the count's thread runs
//! it, `crate::ramcut`); with `LARP_RAM=trim` the old blind trim already
//! takes these pages, so the switch says so and stays off.
//!
//! **The ranges.** The pager arena's GPU chunks (`crate::pager::census_ranges`
//! slot 0: blocks, small GPU pages, blocks resting for a storage read). Each
//! is a ledger entry keyed by its exact `[start, end)`: a chunk released and
//! handed out again in another shape is a new entry; one gone from the list
//! is forgotten.
//!
//! **What the CPU does with each, measured every walk (5 s):**
//! - a WRITE: the write-watch journal's highest asking over the range moved
//!   (`crate::watch::last_writes`), or the kernel holds MORE dirty pages there
//!   than at the last walk (`crate::watch::dirty_pages`, read without reset).
//!   RAM-60: until then any dirty page counted as a write, but one that no
//!   asking takes stays dirty for ever, so whatever was written once at load
//!   counted as written at every walk and nothing was ever card-only
//!   (pc5-r59-fill: 44 MB "written" for a minute over 32 unchanged ranges,
//!   812-1,028 of ~1,200 MB in play). A rewrite of a page already dirty is not
//!   seen here: it shows as came back, once, and the range is hot for life;
//! - a READ (or write) after a give-back: pages of a range given back are
//!   resident again at the next walk. The range is HOT for the rest of its
//!   life (never given back again); with no write it counts as read.
//! A range is CARD-ONLY when it is older than `LARP_RAM_CARD_ONLY_AGE_S`
//! (default 20), had no write for as long, and never came back.
//!
//! **The give-back (`1`, once in play).** A card-only range leaves the
//! working set with `VirtualUnlock` (as `crate::ramcut`'s trim: bytes kept,
//! committed, same address and protection; the page goes to the modified
//! then standby list, available to every process). A CPU access is the
//! system's own soft fault returning the same bytes on the touching thread:
//! no handler, no read-back from the card, no wait of ours on any thread.
//! Unlike the old card-held trim (MEM-PRO2 r7), which took every resident
//! card-held page (hosted textures too) in 128 MB calls and stopped the whole
//! holder once a tenth came back:
//! - only ranges proven card-only by the above; a range that came back is
//!   never taken again, the others keep being taken;
//! - in `LARP_RAM_CARD_ONLY_SLICE_KB` (default 1024) calls with a yield
//!   between. That does not let the other threads in: see below;
//! - at most `LARP_RAM_CARD_ONLY_MB` (default 256) a walk;
//! - a fuse: more than `LARP_RAM_CARD_ONLY_FUSE_MB` (default 32) came back
//!   in one walk pauses the give-back 30 s (a scene change touching what was
//!   cold).
//!
//! One line a walk: the card-only share, written/young/out/hot bytes, what
//! was given back and came back, the slowest slice.
//!
//! **Whom a give-back holds up** (measured on Windows 11, 20 Dec, one thread
//! giving 256 MB back and another at one call at a time; and the zones of the
//! r66nat capture). `VirtualUnlock` takes two locks of the system's:
//! - the process's address space: whoever reserves, frees, decommits or maps
//!   memory anywhere in the process waits for it, a heap block of megabytes
//!   too (a buffer or a heap made, a large `Vec`);
//! - the reservation the pages are in: for the arena, every asking of the
//!   write watch, `VirtualProtect` and `VirtualQuery` in it.
//!
//! Page faults, first touches and the pages' own return, take neither and go
//! on; the working set asked for (`K32QueryWorkingSet`) holds nobody either.
//! A slice holds the locks for 0.03 ms, but the next one asks for them 0.2 us
//! after they were let go, and a thread that waits needs longer than that to
//! wake: it got in once in a burst or at its end. So a burst of slices is as
//! one hold of 20 to 40 ms, whatever the slice's size and with the yield: the
//! thread that submits, the read-backs' and the title's recording threads all
//! stood until its end.
//!
//! **`LARP_RAM_GIVE_SPREAD=1`** (off by default; live `ram_give_spread`, from
//! the next walk on) is for all that the count's thread gives back: this, the
//! named holders' trim (`LARP_RAM_TRIM_HOLDERS`) and the cold memory
//! (`LARP_RAM_COLD`). The walk only decides. Its ranges go out behind it in
//! runs of [`RUN`], a sleep between them, spread over the time to the next
//! walk and done before it, so what the next walk finds resident again did
//! come back. Never a burst: where the time is short the next walk is later.
//! The count's thread runs at normal, below the title's job pools and the
//! threads that submit: one of those that took its core within a slice held it
//! off with the lock in its hand (one slice of 0.03 ms took 1.12, r132), and
//! whoever waited for the lock with it. So a run, and only a run, is at the
//! highest priority there is ([`System::hurry`]).
//! One line a walk, on or off, says the runs, the longest, and how much of
//! that one the thread was on a core: the rest it waited for the lock itself.
//!
//! **The driver's cache file** (PACING-3): the runs over the bound (6.0, 8.0,
//! 10.9 and in int100 10.2 ms, asked under 1) were each ONE slice of 256 KB
//! with 11-32 us of it on a core, all in the load's first frames, while
//! `crate::drivercache` took the 8 GB view of the driver's shader cache out of
//! the working set, 64 MB a call, each a hold of the address space of 4 to
//! 11 ms. Two such calls go on side by side; but a thread that reserves, frees
//! or maps memory wants it alone, waits for the call to end, and the slice
//! that comes after it waits behind it. (Measured with 1 GB, medians: a slice
//! beside the trim alone 0.12 ms, with a thread that reserves 7.0, and that
//! thread 8.6.) With this switch that view goes out in runs like these: both
//! wait 0.3 ms.
//!
//! **A storm of page faults** (PACING, r144) was held to be the cause of them
//! first (2.03 million faults in the frame: the driver touching that view
//! once, 8 GB of 4 KB pages, before the trim), and is looked for all the same:
//! int100's drive had none. Before a run the
//! thread reads the process's page faults since it last looked
//! ([`STORM_PER_MS`]); in a storm it sits out [`GAP`]'s longest and looks
//! again, at most [`SIT_OUT_MOST`] in all (then it goes on, and says so). A run
//! that waited for the lock all the same (its time off a core passed [`RUN`])
//! is followed by the longest sleep. The walk's line says the runs put off,
//! the time sat out, and the storms gone through.

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// What `LARP_RAM_CARD_ONLY` asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    /// Classify and give back.
    Give,
    /// Classify only (no read measure: nothing goes out).
    Measure,
}

pub(crate) fn mode_of(v: Option<&str>) -> Mode {
    match v.map(str::trim) {
        Some("1") => Mode::Give,
        Some("2") => Mode::Measure,
        _ => Mode::Off,
    }
}

/// `LARP_RAM_CARD_ONLY`, read once; off unless `LARP_RAM=count`.
pub fn mode() -> Mode {
    static M: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        let m = mode_of(std::env::var("LARP_RAM_CARD_ONLY").ok().as_deref());
        if m != Mode::Off && crate::ramcut::mode() != crate::ramcut::Mode::Count {
            tracing::warn!(
                ram = ?crate::ramcut::mode(),
                "RAM-TWIN LARP_RAM_CARD_ONLY needs LARP_RAM=count (trim already takes these pages; off does no walk): off"
            );
            return Mode::Off;
        }
        m
    })
}

fn num(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// The settings.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Knobs {
    pub age: Duration,
    pub cap: usize,
    pub slice: usize,
    pub fuse: u64,
    pub pause: Duration,
}

impl Knobs {
    pub(crate) fn from_env() -> Knobs {
        Knobs {
            age: Duration::from_secs(num("LARP_RAM_CARD_ONLY_AGE_S", 20)),
            cap: (num("LARP_RAM_CARD_ONLY_MB", 256).min(8192) as usize) << 20,
            slice: (num("LARP_RAM_CARD_ONLY_SLICE_KB", 1024).clamp(64, 1 << 20) as usize) << 10,
            fuse: num("LARP_RAM_CARD_ONLY_FUSE_MB", 32) << 20,
            pause: Duration::from_secs(30),
        }
    }
}

impl Default for Knobs {
    fn default() -> Knobs {
        Knobs { age: Duration::from_secs(20), cap: 256 << 20, slice: 1 << 20, fuse: 32 << 20, pause: Duration::from_secs(30) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Resident (as made) or not yet proven card-only.
    Kept,
    /// Given back at a walk; not seen back since.
    Out,
    /// Came back after a give-back: the CPU uses it. `wrote`: a write was seen.
    Hot { wrote: bool },
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    seen: Instant,
    wrote_at: Instant,
    asking: u64,
    /// Dirty pages at the last walk.
    dirty: usize,
    state: State,
}

/// What one walk found of one range.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Look {
    /// The journal's highest asking over the range.
    pub asking: u64,
    /// Dirty pages no asking took yet (`None`: not write-watched: never given back).
    pub dirty: Option<usize>,
    /// Resident 4 KiB pages now.
    pub resident: usize,
}

/// A walk's figures (bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Figures {
    pub ranges: u64,
    pub total: u64,
    pub resident: u64,
    /// Written within the age.
    pub written: u64,
    /// Younger than the age, not written.
    pub young: u64,
    /// Card-only now (proven, still resident: to give back).
    pub card_only: u64,
    /// Given back and not seen back.
    pub out: u64,
    /// Came back with no write seen: CPU reads.
    pub hot_read: u64,
    /// Came back written.
    pub hot_write: u64,
    /// Not write-watched (never given back).
    pub unwatched: u64,
    /// Came back at this walk.
    pub back: u64,
    /// Resident pages of ranges given back earlier that came back at this walk.
    pub back_resident: u64,
}

/// The ledger of the arena's GPU chunks.
#[derive(Default)]
pub(crate) struct Ledger {
    entries: HashMap<(usize, usize), Entry>,
    paused_until: Option<Instant>,
    pub totals: [u64; 2],
}

const PAGE: u64 = 4096;

impl Ledger {
    /// One walk: notes what each range of `ranges` (with its `looks`) did and
    /// returns the figures and, when `giving`, the ranges to give back now
    /// (in address order, at most `k.cap` bytes; a range is never split).
    pub(crate) fn step(&mut self, now: Instant, ranges: &[(usize, usize)], looks: &[Look], giving: bool, k: &Knobs) -> (Figures, Vec<(usize, usize)>) {
        let mut f = Figures::default();
        let mut live: HashMap<(usize, usize), Entry> = HashMap::with_capacity(ranges.len());
        let mut give = Vec::new();
        let mut left = k.cap;
        // First pass: states; the fuse needs this walk's came-back bytes first.
        let mut decided: Vec<(usize, usize, Entry, bool)> = Vec::with_capacity(ranges.len());
        for (&(a, b), look) in ranges.iter().zip(looks) {
            let len = (b - a) as u64;
            let mut e = self.entries.get(&(a, b)).copied().unwrap_or(Entry {
                seen: now,
                wrote_at: now,
                asking: look.asking,
                dirty: look.dirty.unwrap_or(0),
                state: State::Kept,
            });
            let dirty = look.dirty.unwrap_or(0);
            let wrote = look.asking > e.asking || dirty > e.dirty;
            e.dirty = dirty;
            if wrote {
                e.wrote_at = now;
                e.asking = e.asking.max(look.asking);
            }
            // Only resident pages say a range came back: an asking may take
            // what was dirty before it went out, with nothing touched since.
            if e.state == State::Out && look.resident != 0 {
                e.state = State::Hot { wrote };
                f.back += len;
                f.back_resident += look.resident as u64 * PAGE;
            } else if let State::Hot { wrote: false } = e.state
                && wrote
            {
                e.state = State::Hot { wrote: true };
            }
            let card_only = e.state == State::Kept
                && look.dirty.is_some()
                && now.duration_since(e.seen) >= k.age
                && now.duration_since(e.wrote_at) >= k.age;
            decided.push((a, b, e, card_only && look.resident != 0));
            f.ranges += 1;
            f.total += len;
            f.resident += look.resident as u64 * PAGE;
            match e.state {
                State::Out => f.out += len,
                State::Hot { wrote: true } => f.hot_write += len,
                State::Hot { wrote: false } => f.hot_read += len,
                State::Kept if look.dirty.is_none() => f.unwatched += len,
                State::Kept if now.duration_since(e.wrote_at) < k.age && e.wrote_at > e.seen => f.written += len,
                State::Kept if !card_only => f.young += len,
                State::Kept => f.card_only += look.resident as u64 * PAGE,
            }
        }
        self.totals[1] += f.back;
        if f.back > k.fuse {
            self.paused_until = Some(now + k.pause);
        }
        let paused = self.paused_until.is_some_and(|t| now < t);
        for (a, b, mut e, take) in decided {
            if giving && !paused && take && left >= b - a {
                left -= b - a;
                e.state = State::Out;
                give.push((a, b));
            }
            live.insert((a, b), e);
        }
        self.entries = live;
        give.sort_unstable();
        self.totals[0] += give.iter().map(|r| (r.1 - r.0) as u64).sum::<u64>();
        (f, give)
    }

    /// Whether `range` is followed (seen at the last walk).
    pub(crate) fn has(&self, range: (usize, usize)) -> bool {
        self.entries.contains_key(&range)
    }

    pub(crate) fn paused(&self, now: Instant) -> bool {
        self.paused_until.is_some_and(|t| now < t)
    }
}

const SPREAD: &str = "LARP_RAM_GIVE_SPREAD";
static SPREAD_ON: crate::texdrain::Live = crate::texdrain::Live::new();

fn spread_at_launch() -> u64 {
    let on = larp_core::switch::on(SPREAD);
    if on {
        tracing::info!("{SPREAD}=1: what the RAM count's thread gives back goes out in short runs until its next walk");
    }
    u64::from(on)
}

/// `LARP_RAM_GIVE_SPREAD` in force (off by default). A test override is per thread.
pub(crate) fn spread() -> bool {
    #[cfg(test)]
    if let Some(value) = larp_core::switch::override_raw(SPREAD) {
        return larp_core::switch::on_value(SPREAD, value.as_deref());
    }
    SPREAD_ON.get(spread_at_launch) != 0
}

/// The control port's `ram_give_spread`, from the next walk on (a give-back on its way ends as it
/// began); what it was.
pub fn set_spread_live(on: bool) -> bool {
    SPREAD_ON.set(u64::from(on), spread_at_launch) != 0
}

/// Spread: slices go on for this long before a sleep. The run ends with the slice that passes it.
pub(crate) const RUN: Duration = Duration::from_micros(250);
/// Spread: the largest slice (some 0.03 ms; one of 1 MiB took up to 0.4).
const SPREAD_SLICE: usize = 256 << 10;
/// Spread: the sleep between two runs, at least and at most. Over a frame's time more apart is of no
/// use, and the memory is wanted back.
const GAP: (Duration, Duration) = (Duration::from_millis(1), Duration::from_millis(25));
/// Spread: the process's page faults a millisecond from which a run is put off (a storm; r144's drives
/// never passed 1,200, a texture burst of 4,268 made 380).
pub(crate) const STORM_PER_MS: u64 = 5_000;
/// Spread: the shortest time the faults are counted over before a run.
const PROBE: Duration = Duration::from_millis(1);
/// Spread: the longest a give-back sits storms out in all; then the runs go on in it.
const SIT_OUT_MOST: Duration = Duration::from_secs(10);

/// What a give-back did. Slices with no sleep between them are one run: the threads that wait for the
/// locks do not get in between them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Given {
    pub bytes: u64,
    pub slices: u64,
    pub runs: u64,
    pub slowest_us: u64,
    pub longest_run_us: u64,
    /// Of the longest run: the thread was on a core. The rest it waited for another's hold of the same
    /// locks, or had been set aside.
    pub longest_run_on_core_us: u64,
    /// From the first slice to the end of the last.
    pub took_us: u64,
    /// Spread: runs put off for a storm of page faults ([`STORM_PER_MS`]), the time sat out for them,
    /// and the runs that went on in a storm at [`SIT_OUT_MOST`].
    pub put_off: u64,
    pub sat_out_us: u64,
    pub in_storm: u64,
}

impl Given {
    /// `also`, done by the same thread apart from this.
    pub(crate) fn add(&mut self, also: Given) {
        self.bytes += also.bytes;
        self.slices += also.slices;
        self.runs += also.runs;
        self.slowest_us = self.slowest_us.max(also.slowest_us);
        self.longer(also.longest_run_us, || also.longest_run_on_core_us);
        self.took_us += also.took_us;
        self.put_off += also.put_off;
        self.sat_out_us += also.sat_out_us;
        self.in_storm += also.in_storm;
    }

    /// A run took `us`, `on_core` of it on a core.
    fn longer(&mut self, us: u64, on_core: impl FnOnce() -> u64) {
        if us > self.longest_run_us {
            (self.longest_run_us, self.longest_run_on_core_us) = (us, on_core());
        }
    }
}

/// The system, as a give-back asks it (the tests have one of their own).
trait System {
    fn now(&mut self) -> Instant;
    /// Takes `[at, at + len)` out of the working set.
    fn unlock(&mut self, at: usize, len: usize);
    fn yield_now(&mut self);
    fn sleep(&mut self, time: Duration);
    /// This thread before every other that is ready to run, until it is told `false`: what holds a lock
    /// others wait for is not set aside for one of them.
    fn hurry(&mut self, on: bool);
    /// Cycles this thread has been on a core, and that many as time.
    fn cycles(&mut self) -> u64;
    fn time(&mut self, cycles: u64) -> Duration;
    /// The process's page faults since it began (the system's count: 32 bits, it wraps).
    fn faults(&mut self) -> u32;
}

/// The running system.
struct Os<F: FnMut(Duration)> {
    sleep: F,
    /// In a hurry: the priority to go back to.
    before: Option<i32>,
}

impl<F: FnMut(Duration)> Os<F> {
    fn new(sleep: F) -> Os<F> {
        Os { sleep, before: None }
    }
}

impl<F: FnMut(Duration)> Drop for Os<F> {
    fn drop(&mut self) {
        self.hurry(false);
    }
}

impl<F: FnMut(Duration)> System for Os<F> {
    fn now(&mut self) -> Instant {
        Instant::now()
    }

    fn unlock(&mut self, at: usize, len: usize) {
        use windows_sys::Win32::System::Memory::VirtualUnlock;
        let _zone = larp_tracy::zone!("ram card-only: give back slice");
        // SAFETY: an address range of this process; unlocking pages that are not locked only takes
        // them out of the working set (bytes, commit, protection and address unchanged), and does
        // nothing to a range freed meanwhile. (It says "not locked" for both.)
        unsafe { VirtualUnlock(at as *const _, len) };
    }

    fn yield_now(&mut self) {
        std::thread::yield_now();
    }

    fn sleep(&mut self, time: Duration) {
        (self.sleep)(time);
    }

    fn hurry(&mut self, on: bool) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL,
        };
        // SAFETY: plain calls on this thread. (One that fails leaves the priority as it was.)
        unsafe {
            let me = GetCurrentThread();
            if on && self.before.is_none() {
                self.before = Some(GetThreadPriority(me));
                SetThreadPriority(me, THREAD_PRIORITY_TIME_CRITICAL);
            } else if !on && let Some(before) = self.before.take() {
                SetThreadPriority(me, before);
            }
        }
    }

    fn cycles(&mut self) -> u64 {
        crate::coretime::mine()
    }

    fn time(&mut self, cycles: u64) -> Duration {
        crate::coretime::time(cycles)
    }

    fn faults(&mut self) -> u32 {
        crate::ramcut::page_faults() as u32
    }
}

/// Gives `ranges` back in slices of `slice` bytes, one behind the other with a yield between: one run.
pub(crate) fn give_back(ranges: &[(usize, usize)], slice: usize) -> Given {
    give(ranges, slice, None, None, &mut Os::new(std::thread::sleep))
}

/// Gives `ranges` back in runs of [`RUN`] with sleeps (`sleep`) between them, done by `until` where the
/// shortest sleeps allow it. A run is in a hurry ([`System::hurry`]), its sleeps and what is around it
/// are not.
pub(crate) fn give_back_spread(ranges: &[(usize, usize)], slice: usize, until: Instant, sleep: impl FnMut(Duration)) -> Given {
    give_back_spread_from(ranges, slice, until, None, sleep)
}

/// [`give_back_spread`], the page faults counted from `seen` (when, how many) on.
fn give_back_spread_from(
    ranges: &[(usize, usize)],
    slice: usize,
    until: Instant,
    seen: Option<(Instant, u32)>,
    sleep: impl FnMut(Duration),
) -> Given {
    give(ranges, slice.min(SPREAD_SLICE), Some(until), seen, &mut Os::new(sleep))
}

/// The process's page faults now, for a give-back spread behind this ([`give_back_spread_from`]).
fn faults_now() -> (Instant, u32) {
    (Instant::now(), crate::ramcut::page_faults() as u32)
}

/// Spread (`until`): the page faults are counted from `seen` on, or from the call (then the first run waits
/// for [`PROBE`]).
fn give(
    ranges: &[(usize, usize)],
    slice: usize,
    until: Option<Instant>,
    seen: Option<(Instant, u32)>,
    system: &mut impl System,
) -> Given {
    let mut given = Given::default();
    let mut left: u64 = ranges.iter().map(|&(a, b)| (b - a).div_ceil(slice) as u64).sum();
    let mut began = None;
    // The run the slice is in: when it began, the thread's cycles then, and its slices.
    let mut run: Option<(Instant, u64, u64)> = None;
    // Spread: the page faults when they were last read; the last run waited for the lock.
    let mut seen = until.map(|_| seen.unwrap_or_else(|| (system.now(), system.faults())));
    let mut waited = false;
    for &(a, b) in ranges {
        let mut at = a;
        while at < b {
            let to = (at + slice).min(b);
            if run.is_none()
                && let Some(seen) = seen.as_mut()
            {
                calm(system, seen, &mut given);
                system.hurry(true);
            }
            let from = system.now();
            let (run_began, cycles, slices) = run.unwrap_or_else(|| (from, system.cycles(), 0));
            let slices = slices + 1;
            system.unlock(at, to - at);
            let now = system.now();
            let us = (now - from).as_micros() as u64;
            crate::hitchline::waited(crate::hitchline::Wait::GivenBack, us);
            given.runs += u64::from(slices == 1);
            run = Some((run_began, cycles, slices));
            given.bytes += (to - at) as u64;
            given.slices += 1;
            given.slowest_us = given.slowest_us.max(us);
            given.took_us = (now - *began.get_or_insert(from)).as_micros() as u64;
            at = to;
            left -= 1;
            let ends = left == 0 || until.is_some() && now - run_began >= RUN;
            if ends {
                let ran = system.cycles().saturating_sub(cycles);
                let ran = system.time(ran);
                let took = now - run_began;
                waited = took.saturating_sub(ran) > RUN;
                given.longer(took.as_micros() as u64, || ran.as_micros() as u64);
            }
            match until {
                None => system.yield_now(),
                Some(until) if ends => {
                    system.hurry(false);
                    if left > 0 {
                        // One that waited for another's hold: the longest sleep, whatever the time left.
                        let sleep = if waited { GAP.1 } else { gap(until.saturating_duration_since(now), left, slices) };
                        system.sleep(sleep);
                    }
                    run = None;
                }
                Some(_) => {}
            }
        }
    }
    given
}

/// Before a run: while the process takes page faults at a storm's rate since `seen` (counted over
/// [`PROBE`] at least), sits out [`GAP`]'s longest, up to [`SIT_OUT_MOST`] for the give-back in all.
fn calm(system: &mut impl System, seen: &mut (Instant, u32), given: &mut Given) {
    loop {
        let mut now = system.now();
        let short = PROBE.saturating_sub(now - seen.0);
        if !short.is_zero() {
            system.sleep(short);
            now = system.now();
        }
        let faults = system.faults();
        let us = ((now - seen.0).as_micros() as u64).max(1);
        let per_ms = u64::from(faults.wrapping_sub(seen.1)) * 1000 / us;
        *seen = (now, faults);
        if per_ms < STORM_PER_MS {
            return;
        }
        if given.sat_out_us >= SIT_OUT_MOST.as_micros() as u64 {
            given.in_storm += 1;
            return;
        }
        given.put_off += 1;
        system.sleep(GAP.1);
        given.sat_out_us += (system.now() - now).as_micros() as u64;
    }
}

/// The sleep after a run of `slices` with `left` more to go in `time`: the runs to come, as long as this
/// one, spread evenly over it.
fn gap(time: Duration, left: u64, slices: u64) -> Duration {
    let runs = u32::try_from(left.div_ceil(slices.max(1))).unwrap_or(u32::MAX);
    (time / runs.saturating_add(1)).clamp(GAP.0, GAP.1)
}

/// What the count's thread gives back in one walk: at once as the walk finds it, or, spread, all of it
/// behind the walk ([`Round::rest`]).
pub(crate) struct Round {
    spread: bool,
    /// Spread: the page faults at the walk's beginning, that the first run counts from.
    seen: Option<(Instant, u32)>,
    /// Spread: the ranges to go out, and the largest slice asked for.
    later: Vec<(usize, usize)>,
    slice: usize,
    asked: u64,
    given: Given,
}

impl Round {
    pub(crate) fn new(spread: bool) -> Round {
        Round { spread, seen: spread.then(faults_now), later: Vec::new(), slice: SPREAD_SLICE, asked: 0, given: Given::default() }
    }

    pub(crate) fn spread(&self) -> bool {
        self.spread
    }

    /// `ranges` are to go, in slices of `slice`; what was done now (spread: their bytes alone).
    pub(crate) fn give(&mut self, ranges: &[(usize, usize)], slice: usize) -> Given {
        let bytes = ranges.iter().map(|r| (r.1 - r.0) as u64).sum::<u64>();
        self.asked += bytes;
        if self.spread {
            self.later.extend_from_slice(ranges);
            self.slice = self.slice.min(slice);
            return Given { bytes, ..Given::default() };
        }
        let given = give_back(ranges, slice);
        self.given.add(given);
        given
    }

    /// What another did at once for this walk.
    pub(crate) fn done(&mut self, given: Given) {
        self.asked += given.bytes;
        self.given.add(given);
    }

    /// The end of the walk: what is to go goes out, by `until`, and the line is written.
    pub(crate) fn rest(mut self, until: Instant, sleep: impl FnMut(Duration)) -> Given {
        if !self.later.is_empty() {
            self.given.add(give_back_spread_from(&self.later, self.slice, until, self.seen, sleep));
        }
        let g = self.given;
        if self.asked != 0 {
            tracing::info!(
                spread = self.spread,
                asked_mb = self.asked >> 20,
                given_mb = g.bytes >> 20,
                runs = g.runs,
                longest_run_us = g.longest_run_us,
                longest_run_on_core_us = g.longest_run_on_core_us,
                slices = g.slices,
                slowest_slice_us = g.slowest_us,
                took_ms = g.took_us / 1000,
                put_off_for_faults = g.put_off,
                sat_out_ms = g.sat_out_us / 1000,
                runs_in_a_storm = g.in_storm,
                late_ms = if self.spread { Instant::now().saturating_duration_since(until).as_millis() as u64 } else { 0 },
                "RAM give-back of this walk (LARP_RAM_GIVE_SPREAD: spread; a run is as one hold of the process's address \
                 space: whoever reserves, frees or maps memory, or asks the arena's write watch, waits for its end; \
                 spread runs are put off while the process takes over 5,000 page faults a ms, at most 10 s a walk)"
            );
        }
        g
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: usize = 1 << 20;

    fn look(asking: u64, dirty: bool, resident_mb: usize) -> Look {
        Look { asking, dirty: Some(dirty as usize), resident: resident_mb * MB / 4096 }
    }

    #[test]
    fn off_unless_one_or_two() {
        assert_eq!(mode_of(None), Mode::Off);
        assert_eq!(mode_of(Some("0")), Mode::Off);
        assert_eq!(mode_of(Some("yes")), Mode::Off);
        assert_eq!(mode_of(Some(" 1 ")), Mode::Give);
        assert_eq!(mode_of(Some("2")), Mode::Measure);
    }

    #[test]
    fn a_quiet_old_range_is_given_back_and_a_young_one_is_not() {
        let k = Knobs::default();
        let mut l = Ledger::default();
        let t0 = Instant::now();
        let r = [(0x10_0000, 0x10_0000 + 4 * MB)];
        let (f, g) = l.step(t0, &r, &[look(5, false, 4)], true, &k);
        assert!(g.is_empty(), "young");
        assert_eq!(f.young, 4 * MB as u64);
        let (f, g) = l.step(t0 + Duration::from_secs(25), &r, &[look(5, false, 4)], true, &k);
        assert_eq!(g, r.to_vec());
        assert_eq!(f.card_only, 4 * MB as u64);
        let (f, g) = l.step(t0 + Duration::from_secs(30), &r, &[look(5, false, 0)], true, &k);
        assert!(g.is_empty());
        assert_eq!(f.out, 4 * MB as u64);
        assert_eq!(f.back, 0);
    }

    #[test]
    fn a_written_range_waits_and_measure_never_gives() {
        let k = Knobs::default();
        let mut l = Ledger::default();
        let t0 = Instant::now();
        let r = [(0x20_0000, 0x20_0000 + MB)];
        l.step(t0, &r, &[look(1, false, 1)], true, &k);
        // Written at 15 s (journal asking moved), then again by a dirty page at 30 s.
        let (f, _) = l.step(t0 + Duration::from_secs(15), &r, &[look(2, false, 1)], true, &k);
        assert_eq!(f.written, MB as u64);
        let (_, g) = l.step(t0 + Duration::from_secs(30), &r, &[look(2, true, 1)], true, &k);
        assert!(g.is_empty(), "written 0 s ago");
        let (_, g) = l.step(t0 + Duration::from_secs(45), &r, &[look(2, false, 1)], true, &k);
        assert!(g.is_empty(), "written 15 s ago");
        let (_, g) = l.step(t0 + Duration::from_secs(55), &r, &[look(2, false, 1)], false, &k);
        assert!(g.is_empty(), "measure only");
        let (_, g) = l.step(t0 + Duration::from_secs(60), &r, &[look(2, false, 1)], true, &k);
        assert_eq!(g, r.to_vec());
    }

    /// RAM-60: pages written at load that no asking ever takes stay dirty; the
    /// range must still go cold, a growing count must still hold it, and an
    /// asking that takes old dirty pages while it is out is not a come-back.
    #[test]
    fn pages_left_dirty_since_load_do_not_hold_a_range_for_ever() {
        let k = Knobs::default();
        let mut l = Ledger::default();
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let r = [(0x80_0000, 0x80_0000 + MB)];
        let d = |dirty: usize, asking: u64, resident: usize| [Look { asking, dirty: Some(dirty), resident }];
        l.step(at(0), &r, &d(256, 0, 256), true, &k);
        let (f, g) = l.step(at(20), &r, &d(256, 0, 256), true, &k);
        assert_eq!((g, f.card_only), (r.to_vec(), MB as u64), "dirty since load, not written since");
        // The layer asks: the old dirty pages move to the journal, nothing is resident.
        let (f, _) = l.step(at(25), &r, &d(0, 7, 0), true, &k);
        assert_eq!((f.back, f.out), (0, MB as u64));
        // Must fail otherwise: a count that grows is a write.
        let mut l = Ledger::default();
        l.step(at(0), &r, &d(10, 0, 256), true, &k);
        l.step(at(15), &r, &d(11, 0, 256), true, &k);
        let (_, g) = l.step(at(30), &r, &d(11, 0, 256), true, &k);
        assert!(g.is_empty(), "written 15 s ago");
        let (_, g) = l.step(at(35), &r, &d(11, 0, 256), true, &k);
        assert_eq!(g, r.to_vec());
    }

    #[test]
    fn a_range_that_came_back_is_hot_for_life_and_a_new_shape_starts_over() {
        let k = Knobs::default();
        let mut l = Ledger::default();
        let t0 = Instant::now();
        let r = [(0x40_0000, 0x40_0000 + 2 * MB)];
        l.step(t0, &r, &[look(0, false, 2)], true, &k);
        let (_, g) = l.step(t0 + Duration::from_secs(20), &r, &[look(0, false, 2)], true, &k);
        assert_eq!(g.len(), 1);
        // A read brought one page back.
        let (f, _) = l.step(t0 + Duration::from_secs(25), &r, &[Look { asking: 0, dirty: Some(0), resident: 1 }], true, &k);
        assert_eq!(f.back, 2 * MB as u64);
        assert_eq!(f.hot_read, 2 * MB as u64);
        for s in [60, 600, 6000] {
            let (f, g) = l.step(t0 + Duration::from_secs(s), &r, &[look(0, false, 2)], true, &k);
            assert!(g.is_empty(), "hot ranges stay");
            assert_eq!(f.hot_read, 2 * MB as u64);
        }
        // Then written: counted as written hot.
        let (f, _) = l.step(t0 + Duration::from_secs(6005), &r, &[look(9, false, 2)], true, &k);
        assert_eq!(f.hot_write, 2 * MB as u64);
        // The chunk is released and the address handed out in another shape: a new entry.
        let r2 = [(0x40_0000, 0x40_0000 + MB)];
        let (f, g) = l.step(t0 + Duration::from_secs(6010), &r2, &[look(9, false, 1)], true, &k);
        assert!(g.is_empty());
        assert_eq!(f.young, MB as u64);
        assert_eq!(f.hot_read + f.hot_write, 0);
    }

    #[test]
    fn the_cap_the_fuse_and_unwatched_memory() {
        let k = Knobs { cap: 3 * MB, fuse: MB as u64, ..Knobs::default() };
        let mut l = Ledger::default();
        let t0 = Instant::now();
        let r: Vec<(usize, usize)> = (0..4).map(|i| (0x100_0000 + i * 2 * MB, 0x100_0000 + i * 2 * MB + 2 * MB)).collect();
        let mut looks = vec![look(0, false, 2); 4];
        looks[3].dirty = None;
        l.step(t0, &r, &looks, true, &k);
        let (f, g) = l.step(t0 + Duration::from_secs(20), &r, &looks, true, &k);
        assert_eq!(g, vec![r[0]], "3 MB cap: one 2 MB range, never split");
        assert_eq!(f.unwatched, 2 * MB as u64);
        let (_, g) = l.step(t0 + Duration::from_secs(25), &r, &[look(0, false, 0), looks[1], looks[2], looks[3]], true, &k);
        assert_eq!(g, vec![r[1]]);
        // r[1] comes back (2 MB > 1 MB fuse): the give-back pauses 30 s.
        let (f, g) = l.step(t0 + Duration::from_secs(30), &r, &[look(0, false, 0), look(0, false, 2), looks[2], looks[3]], true, &k);
        assert_eq!(f.back, 2 * MB as u64);
        assert!(g.is_empty(), "fused");
        assert!(l.paused(t0 + Duration::from_secs(30)));
        let (_, g) = l.step(t0 + Duration::from_secs(61), &r, &[look(0, false, 0), look(0, false, 2), looks[2], looks[3]], true, &k);
        assert_eq!(g, vec![r[2]], "the hot one and the unwatched one stay");
    }

    #[test]
    fn the_give_back_keeps_the_bytes() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const LEN: usize = 4 << 20;
        // SAFETY: a fresh allocation of ours, freed at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        // SAFETY: LEN bytes committed at `at`.
        let s = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
        for (i, b) in s.iter_mut().enumerate() {
            *b = (i * 7 + 3) as u8;
        }
        let given = give_back(&[(at, at + LEN)], 1 << 20);
        assert_eq!((given.bytes, given.slices, given.runs), (LEN as u64, 4, 1));
        assert!(s.iter().enumerate().all(|(i, &b)| b == (i * 7 + 3) as u8));
        // All resident again; spread, the same bytes go and come back the same.
        let mut sleeps = 0;
        let until = Instant::now() + Duration::from_millis(200);
        let given = give_back_spread(&[(at, at + LEN)], 1 << 20, until, |d| {
            sleeps += 1;
            std::thread::sleep(d);
        });
        // (Sleeps: the first run's count of the page faults, those put off for a storm of them that the
        // tests beside this one may make, and one between two runs.)
        assert_eq!((given.bytes, given.slices, given.runs + given.put_off), (LEN as u64, 16, sleeps));
        let resident = || crate::ramcut::resident_ex(at, LEN / 4096).iter().filter(|&&r| r).count();
        assert_eq!(resident(), 0);
        assert!(s.iter().enumerate().all(|(i, &b)| b == (i * 7 + 3) as u8));
        assert_eq!(resident(), LEN / 4096);
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        // Freed meanwhile: nothing happens.
        assert_eq!(give_back(&[(at, at + LEN)], 1 << 20).bytes, LEN as u64);
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Did {
        Unlock(usize, usize),
        Yield,
        Sleep(Duration),
        Hurry(bool),
    }

    /// A system whose clock moves by what is asked of it: an unlock takes `per_mb` a MiB (and 2 us), a
    /// sleep `tick` at least.
    struct Fake {
        now: Instant,
        per_mb: Duration,
        tick: Duration,
        did: Vec<Did>,
        /// Nanoseconds on a core, a cycle each: the unlocks, but for what `wait` says of the one at this
        /// address.
        cycles: u64,
        wait: Option<(usize, Duration)>,
        /// Page faults: half a one a microsecond, and 20 more in `storm` (from, to: after the start);
        /// how often they were read; when the first unlock was.
        t0: Instant,
        storm: Option<(Duration, Duration)>,
        faults_read: u64,
        first_unlock: Option<Instant>,
    }

    impl Fake {
        fn new(per_mb_us: u64, tick: Duration) -> Fake {
            let now = Instant::now();
            Fake {
                now,
                per_mb: Duration::from_micros(per_mb_us),
                tick,
                did: Vec::new(),
                cycles: 0,
                wait: None,
                t0: now,
                storm: None,
                faults_read: 0,
                first_unlock: None,
            }
        }

        /// Every unlock, and no sleep, is in a hurry (`on`; off: none is), and at the end there is none.
        fn hurried(&self, on: bool) -> bool {
            let mut now = false;
            let right = self.did.iter().all(|did| match did {
                Did::Hurry(to) => std::mem::replace(&mut now, *to) != *to,
                Did::Unlock(..) => now == on,
                Did::Sleep(_) | Did::Yield => !now,
            });
            right && !now
        }

        /// The unlocked ranges, joined where one follows the other.
        fn gone(&self) -> Vec<(usize, usize)> {
            let mut out: Vec<(usize, usize)> = Vec::new();
            for did in &self.did {
                if let Did::Unlock(at, len) = *did {
                    match out.last_mut() {
                        Some(last) if last.1 == at => last.1 = at + len,
                        _ => out.push((at, at + len)),
                    }
                }
            }
            out
        }
    }

    impl System for Fake {
        fn now(&mut self) -> Instant {
            self.now
        }

        fn unlock(&mut self, at: usize, len: usize) {
            self.did.push(Did::Unlock(at, len));
            self.first_unlock.get_or_insert(self.now);
            let took = Duration::from_micros(2) + self.per_mb.mul_f64(len as f64 / MB as f64);
            self.cycles += took.as_nanos() as u64;
            self.now += took + self.wait.filter(|w| w.0 == at).map_or(Duration::ZERO, |w| w.1);
        }

        fn hurry(&mut self, on: bool) {
            self.did.push(Did::Hurry(on));
        }

        fn cycles(&mut self) -> u64 {
            self.cycles
        }

        fn time(&mut self, cycles: u64) -> Duration {
            Duration::from_nanos(cycles)
        }

        fn yield_now(&mut self) {
            self.did.push(Did::Yield);
        }

        fn sleep(&mut self, time: Duration) {
            self.did.push(Did::Sleep(time));
            self.now += time.max(self.tick);
        }

        fn faults(&mut self) -> u32 {
            self.faults_read += 1;
            let e = self.now - self.t0;
            let storm = self.storm.map_or(Duration::ZERO, |(a, b)| e.clamp(a, b) - a);
            (e.as_micros() / 2 + storm.as_micros() * 20) as u32
        }
    }

    /// A walk of the r66nat capture's size: 256 MB of the arena in ranges from a page to 8 MB, 38 ms.
    fn capture() -> Vec<(usize, usize)> {
        let sizes = [4 << 10, 64 << 10, 64 << 10, 128 << 10, 8 * MB, 64 << 10, MB + (300 << 10), 16 << 10];
        let mut at = 0x1_0000_0000;
        let mut left = 256 * MB;
        let mut out = Vec::new();
        for size in sizes.into_iter().cycle() {
            let size = size.min(left);
            if size == 0 {
                break;
            }
            out.push((at, at + size));
            at += size + MB;
            left -= size;
        }
        out
    }

    /// Off: the calls of before, in their order: slice, yield, slice, yield, never a sleep. All one run.
    #[test]
    fn off_the_slices_follow_each_other() {
        larp_core::switch::set_override(SPREAD, None);
        assert!(!spread(), "off by default");
        let mut system = Fake::new(140, Duration::ZERO);
        let r = [(0x10_0000, 0x10_0000 + 2 * MB + 4096), (0x90_0000, 0x90_0000 + 4096)];
        let given = give(&r, MB, None, None, &mut system);
        let want = [(0x10_0000, MB), (0x10_0000 + MB, MB), (0x10_0000 + 2 * MB, 4096), (0x90_0000, 4096)];
        assert_eq!(system.did, want.iter().flat_map(|&(at, len)| [Did::Unlock(at, len), Did::Yield]).collect::<Vec<_>>());
        assert_eq!((given.bytes, given.slices, given.runs), (2 * MB as u64 + 8192, 4, 1));
        assert_eq!(given.longest_run_us, given.took_us);
        assert_eq!(given.longest_run_on_core_us, given.took_us);
        assert!(system.hurried(false));
        assert_eq!(system.faults_read, 0, "off reads no page faults");
        // A whole walk's: the burst, as one hold.
        let given = give(&capture(), MB, None, None, &mut system);
        assert_eq!((given.bytes, given.runs), (256 * MB as u64, 1));
        assert!(given.longest_run_us > 30_000, "{given:?}");
    }

    /// On: the same bytes, no run near a millisecond, a real sleep between any two, and done before the
    /// next walk, with sleeps of the length asked and with the system's clock at its slowest.
    #[test]
    fn on_the_same_bytes_go_out_in_short_runs_before_the_next_walk() {
        larp_core::switch::set_override(SPREAD, Some("1"));
        assert!(spread());
        larp_core::switch::set_override(SPREAD, None);
        let r = capture();
        for (tick_us, per_mb) in [(0, 140), (15_625, 140), (0, 420)] {
            let mut system = Fake::new(per_mb, Duration::from_micros(tick_us));
            let until = system.now + Duration::from_millis(4_300);
            let given = give(&r, SPREAD_SLICE, Some(until), None, &mut system);
            assert_eq!(system.gone(), r, "every range, whole, in its order");
            assert_eq!(given.bytes, 256 * MB as u64);
            assert!(given.longest_run_us < 500, "{given:?}");
            assert!(given.runs > 80, "{given:?}");
            assert!(system.now <= until, "late: {given:?}");
            let sleeps: Vec<Duration> = system.did.iter().filter_map(|d| if let Did::Sleep(t) = d { Some(*t) } else { None }).collect();
            assert_eq!(sleeps.len() as u64, given.runs, "the first run's count of the faults; no sleep behind the last");
            assert_eq!(sleeps[0], PROBE);
            assert_eq!((given.put_off, given.sat_out_us, given.in_storm), (0, 0, 0), "a drive's faults put nothing off");
            assert!(sleeps.iter().all(|t| (GAP.0..=GAP.1).contains(t)));
            assert!(!system.did.contains(&Did::Yield));
            assert!(system.hurried(true), "the runs, and nothing else, are in a hurry");
            assert_eq!(given.longest_run_on_core_us, given.longest_run_us);
        }
    }

    /// A slice that waits for another's hold of the lock: the run ends with it, and is told apart from a
    /// run of that length.
    #[test]
    fn a_slice_that_waits_is_told_from_one_that_works() {
        let r = capture();
        let mut system = Fake::new(140, Duration::ZERO);
        let until = system.now + Duration::from_millis(4_300);
        system.wait = Some((r[4].0 + 5 * SPREAD_SLICE, Duration::from_micros(1_100)));
        let given = give(&r, SPREAD_SLICE, Some(until), None, &mut system);
        assert_eq!(system.gone(), r);
        assert!((1_100..1_400).contains(&given.longest_run_us), "{given:?}");
        assert!((30..300).contains(&given.longest_run_on_core_us), "{given:?}");
        let at = system.did.iter().position(|d| matches!(d, Did::Unlock(at, _) if *at == r[4].0 + 5 * SPREAD_SLICE)).unwrap();
        assert_eq!(system.did[at + 1], Did::Hurry(false), "nothing more in that run");
        assert_eq!(system.did[at + 2], Did::Sleep(GAP.1), "one that waited: the longest sleep");
        assert!(system.hurried(true));
        // Two parts of a walk: the longer one's.
        let mut sum = given;
        sum.add(Given { longest_run_us: 400, longest_run_on_core_us: 390, ..Given::default() });
        assert_eq!((sum.longest_run_us, sum.longest_run_on_core_us), (given.longest_run_us, given.longest_run_on_core_us));
        sum.add(Given { longest_run_us: 2_000, longest_run_on_core_us: 390, ..Given::default() });
        assert_eq!((sum.longest_run_us, sum.longest_run_on_core_us), (2_000, 390));
    }

    /// The priority is the run's alone: the sleeps, and the thread afterwards, have their own again.
    #[test]
    fn the_threads_priority_is_its_own_again_after_a_run() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_TIME_CRITICAL,
        };
        // SAFETY: plain calls on this thread.
        let priority = || unsafe { GetThreadPriority(GetCurrentThread()) };
        std::thread::spawn(move || {
            const LEN: usize = 64 << 20;
            // SAFETY: plain calls; a fresh allocation of ours, freed at the end.
            let at = unsafe {
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
            } as usize;
            assert_ne!(at, 0);
            // SAFETY: LEN bytes committed at `at`.
            (at..at + LEN).step_by(4096).for_each(|p| unsafe { (p as *mut u8).write_volatile(1) });
            let mut sleeps = 0;
            let given = give_back_spread(&[(at, at + LEN)], MB, Instant::now(), |time| {
                assert_eq!(priority(), THREAD_PRIORITY_BELOW_NORMAL);
                sleeps += 1;
                std::thread::sleep(time);
            });
            assert!(sleeps > 0, "{given:?}");
            assert_eq!(priority(), THREAD_PRIORITY_BELOW_NORMAL);
            let mut system = Os::new(std::thread::sleep);
            system.hurry(true);
            assert_eq!(priority(), THREAD_PRIORITY_TIME_CRITICAL);
            system.hurry(true);
            drop(system);
            assert_eq!(priority(), THREAD_PRIORITY_BELOW_NORMAL);
            // SAFETY: ours.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        })
        .join()
        .unwrap();
    }

    /// The running system without the hurry: as the runs were before.
    struct Calm<F: FnMut(Duration)>(Os<F>);

    impl<F: FnMut(Duration)> System for Calm<F> {
        fn now(&mut self) -> Instant {
            self.0.now()
        }
        fn unlock(&mut self, at: usize, len: usize) {
            self.0.unlock(at, len);
        }
        fn yield_now(&mut self) {
            self.0.yield_now();
        }
        fn sleep(&mut self, time: Duration) {
            self.0.sleep(time);
        }
        fn hurry(&mut self, _: bool) {}
        fn cycles(&mut self) -> u64 {
            self.0.cycles()
        }
        fn time(&mut self, cycles: u64) -> Duration {
            self.0.time(cycles)
        }
        fn faults(&mut self) -> u32 {
            self.0.faults()
        }
    }

    /// What else might hold a slice up: another thread that makes, touches and frees 128 MB all the while
    /// (some 5 ms for each free alone). It does not for long.
    #[test]
    #[ignore = "a measurement of this PC's own times"]
    fn another_threads_large_frees_do_not_hold_a_run_up() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const LEN: usize = 128 << 20;
        // SAFETY: fresh allocations of ours, touched, each freed once.
        let touched = || unsafe {
            let at = VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(at, 0);
            (at..at + LEN).step_by(4096).for_each(|p| (p as *mut u8).write_volatile(1));
            at
        };
        let ours = touched();
        let stop = AtomicBool::new(false);
        let given = std::thread::scope(|s| {
            s.spawn(|| {
                let (mut frees, mut most) = (0, Duration::ZERO);
                while !stop.load(Relaxed) {
                    let at = touched();
                    let began = Instant::now();
                    // SAFETY: as above.
                    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
                    (frees, most) = (frees + 1, most.max(began.elapsed()));
                }
                eprintln!("{frees} frees of 128 MB, the longest {most:?}");
            });
            let given = give_back_spread(&[(ours, ours + LEN)], MB, Instant::now() + Duration::from_millis(800), std::thread::sleep);
            stop.store(true, Relaxed);
            given
        });
        eprintln!("{given:?}");
        assert!(given.longest_run_us < 1_000, "{given:?}");
        // SAFETY: as above.
        unsafe { VirtualFree(ours as *mut _, 0, MEM_RELEASE) };
    }

    /// The thing itself, on one core of this PC (a measurement): a thread of the title's pools' priority
    /// works there for 1.5 ms again and again, with sleeps of uneven lengths, while 64 MB are given back. A
    /// run without the hurry is held off in the middle for as long as that thread works; one with it is not.
    #[test]
    #[ignore = "a measurement of this PC's own times"]
    fn a_run_is_not_set_aside_for_a_thread_of_the_titles() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess, GetCurrentProcessorNumber, GetCurrentThread, GetProcessAffinityMask, SetThreadAffinityMask,
            SetThreadPriority, THREAD_PRIORITY_HIGHEST,
        };
        const LEN: usize = 64 << 20;
        // The last of the cores this process may use (a test run may have been given a few only).
        let (mut ours, mut all) = (0usize, 0usize);
        // SAFETY: a plain query into two values of ours.
        assert_ne!(unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut ours, &mut all) }, 0);
        let core = ours.ilog2();
        // SAFETY: plain calls on this thread.
        let pin = || unsafe {
            assert_ne!(SetThreadAffinityMask(GetCurrentThread(), 1 << core), 0, "core {core} of {ours:#x}");
            std::thread::yield_now();
            assert_eq!(GetCurrentProcessorNumber(), core);
        };
        // SAFETY: a fresh allocation of ours, freed at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let stop = AtomicBool::new(false);
        let mut longest = [Vec::new(), Vec::new()];
        std::thread::scope(|s| {
            s.spawn(|| {
                pin();
                // SAFETY: a plain call on this thread.
                assert_ne!(unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) }, 0);
                let mut uneven = 1u64;
                while !stop.load(Relaxed) {
                    let began = Instant::now();
                    while began.elapsed() < Duration::from_micros(1_500) {
                        std::hint::spin_loop();
                    }
                    uneven = uneven.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    std::thread::sleep(Duration::from_micros(300 + (uneven >> 33) % 1_400));
                }
            });
            let give_in = s.spawn(|| {
                pin();
                for hurry in [false, true].into_iter().cycle().take(40) {
                    // SAFETY: LEN bytes committed at `at`.
                    (at..at + LEN).step_by(4096).for_each(|p| unsafe { (p as *mut u8).write_volatile(1) });
                    let until = Some(Instant::now());
                    let mut os = Os::new(std::thread::sleep);
                    let given = if hurry {
                        give(&[(at, at + LEN)], SPREAD_SLICE, until, None, &mut os)
                    } else {
                        give(&[(at, at + LEN)], SPREAD_SLICE, until, None, &mut Calm(os))
                    };
                    longest[usize::from(hurry)].push((given.longest_run_us, given.longest_run_on_core_us));
                }
            });
            let done = give_in.join();
            stop.store(true, Relaxed);
            done.unwrap();
        });
        longest.iter_mut().for_each(|l| l.sort_unstable_by(|a, b| b.cmp(a)));
        eprintln!("the longest run of each of 20 times 64 MB, us (on a core): without the hurry {:?}", longest[0]);
        eprintln!("with it {:?}", longest[1]);
        let (calm, hurried) = (longest[0][0], longest[1][0]);
        assert!(calm.0 > 1_200 && calm.1 < 700, "{calm:?}");
        assert!(hurried.0 < 700, "{hurried:?}");
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// No time left is no reason for a burst: the runs stay short and all of it goes.
    #[test]
    fn late_the_runs_stay_short() {
        let r = capture();
        let mut system = Fake::new(140, Duration::ZERO);
        let until = system.now;
        let given = give(&r, SPREAD_SLICE, Some(until), None, &mut system);
        assert_eq!(system.gone(), r);
        assert!(given.longest_run_us < 500, "{given:?}");
        assert!(system.did.iter().all(|d| !matches!(d, Did::Sleep(t) if *t != GAP.0)));
        // Little to give: one run, no sleep but the count of the faults; none at all where they were
        // counted from earlier (a walk's round, from its beginning).
        let mut system = Fake::new(140, Duration::ZERO);
        let until = system.now + Duration::from_secs(4);
        let given = give(&r[..3], SPREAD_SLICE, Some(until), None, &mut system);
        assert_eq!((given.runs, given.slices), (1, 3));
        assert_eq!(system.did.iter().filter(|d| matches!(d, Did::Sleep(_))).collect::<Vec<_>>(), [&Did::Sleep(PROBE)]);
        let mut system = Fake::new(140, Duration::ZERO);
        system.now += Duration::from_millis(30);
        let seen = Some((system.t0, 0));
        let given = give(&r[..3], SPREAD_SLICE, Some(system.now + Duration::from_secs(4)), seen, &mut system);
        assert_eq!((given.runs, given.slices), (1, 3));
        assert!(!system.did.iter().any(|d| matches!(d, Did::Sleep(_))));
    }

    /// PACING (r144: two runs of 6.0 and 8.0 ms, each one slice that waited in the load's 16,000-19,000
    /// page faults a millisecond): no slice goes out while the process takes a storm's faults; it all goes
    /// after, in short runs.
    #[test]
    fn a_storm_of_page_faults_puts_the_runs_off() {
        let r = capture();
        let mut system = Fake::new(140, Duration::ZERO);
        system.storm = Some((Duration::ZERO, Duration::from_millis(300)));
        let until = system.now + Duration::from_millis(4_300);
        let given = give(&r, SPREAD_SLICE, Some(until), None, &mut system);
        assert_eq!(system.gone(), r, "all of it, whole, in its order");
        let first = system.first_unlock.unwrap() - system.t0;
        assert!(first >= Duration::from_millis(300), "a slice in the storm, at {first:?}");
        assert!(first < Duration::from_millis(300) + 2 * GAP.1, "seen at the next look: {first:?}");
        assert!((11..=13).contains(&given.put_off), "{given:?}");
        assert!((275_000..=325_000).contains(&given.sat_out_us), "{given:?}");
        assert_eq!(given.in_storm, 0);
        assert!(given.longest_run_us < 500, "{given:?}");
        assert!(system.hurried(true), "sitting out is not in a hurry");
        // A storm that begins between two runs: the next run waits for its end.
        let mut system = Fake::new(140, Duration::ZERO);
        system.storm = Some((Duration::from_millis(500), Duration::from_millis(700)));
        let given = give(&r, SPREAD_SLICE, Some(system.now + Duration::from_millis(4_300)), None, &mut system);
        assert_eq!(system.gone(), r);
        assert!((6..=10).contains(&given.put_off), "{given:?}");
        assert!(given.longest_run_us < 500, "{given:?}");
    }

    /// A storm that does not end: sat out for SIT_OUT_MOST in all, then it all goes, and the line says so.
    #[test]
    fn a_storm_is_sat_out_for_ten_seconds_at_most() {
        let r = capture();
        let mut system = Fake::new(140, Duration::ZERO);
        system.storm = Some((Duration::ZERO, Duration::from_secs(3_600)));
        let given = give(&r, SPREAD_SLICE, Some(system.now + Duration::from_millis(4_300)), None, &mut system);
        assert_eq!(system.gone(), r);
        let most = SIT_OUT_MOST.as_micros() as u64;
        assert!((most..most + GAP.1.as_micros() as u64).contains(&given.sat_out_us), "{given:?}");
        assert_eq!(given.in_storm, given.runs, "every run went on in it");
        assert!(given.longest_run_us < 500, "{given:?}");
    }

    /// A walk's round: at once, or all of it behind the walk; both count the same bytes, and the hitch
    /// line has every slice.
    #[test]
    fn a_round_gives_at_once_or_behind_the_walk() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const LEN: usize = 64 << 20;
        // SAFETY: a fresh allocation of ours, freed at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        // SAFETY: LEN bytes committed at `at`.
        let touch = || (at..at + LEN).step_by(4096).for_each(|p| unsafe { (p as *mut u8).write_volatile(1) });
        let resident = || crate::ramcut::resident_ex(at, LEN / 4096).iter().filter(|&&r| r).count();
        let ranges = [(at, at + LEN / 2), (at + LEN / 2, at + LEN)];
        let until = || Instant::now() + Duration::from_millis(400);
        // Off: gone in the walk, nothing left for its end.
        touch();
        let mut round = Round::new(false);
        let now = round.give(&ranges[..1], MB);
        assert_eq!((now.bytes, now.slices, now.runs), (LEN as u64 / 2, 32, 1));
        round.done(give_back(&ranges[1..], MB));
        assert_eq!(resident(), 0);
        let given = round.rest(until(), |_| panic!("off never sleeps"));
        assert_eq!((given.bytes, given.slices, given.runs), (LEN as u64, 64, 2));
        // On: the walk takes nothing; its end takes the same.
        touch();
        let counted = crate::hitchline::given_back();
        let mut round = Round::new(true);
        for r in &ranges {
            let now = round.give(std::slice::from_ref(r), MB);
            assert_eq!(now, Given { bytes: LEN as u64 / 2, ..Given::default() });
        }
        assert_eq!(resident(), LEN / 4096);
        let given = round.rest(until(), std::thread::sleep);
        assert_eq!(resident(), 0);
        assert_eq!((given.bytes, given.slices), (LEN as u64, 256));
        assert!(given.runs > 1, "{given:?}");
        // (At least: the tests beside this one give back too, into the same count.)
        assert!(crate::hitchline::given_back() - counted >= 256);
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The thing itself, on this PC (a measurement: run by hand): the longest that one reservation and
    /// its release take another thread while 256 MB are given back.
    #[test]
    #[ignore = "a measurement of this PC's own times"]
    fn a_thread_that_reserves_memory_waits_for_a_burst_and_not_for_a_spread() {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const LEN: usize = 256 << 20;
        // SAFETY: a fresh allocation of ours, freed at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let run = |spread: bool| {
            // SAFETY: LEN bytes committed at `at`.
            (at..at + LEN).step_by(4096).for_each(|p| unsafe { (p as *mut u8).write_volatile(1) });
            let (stop, longest) = (AtomicBool::new(false), AtomicU64::new(0));
            let given = std::thread::scope(|s| {
                s.spawn(|| {
                    // Above whatever else runs on the PC (a build beside the test held it off for 118 ms):
                    // what is timed is the wait for the locks, not for a core.
                    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST};
                    // SAFETY: a plain call on this thread.
                    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
                    while !stop.load(Relaxed) {
                        let t = Instant::now();
                        // SAFETY: a reservation of ours, released at once.
                        unsafe { VirtualFree(VirtualAlloc(std::ptr::null(), 65536, MEM_RESERVE, PAGE_READWRITE), 0, MEM_RELEASE) };
                        longest.fetch_max(t.elapsed().as_micros() as u64, Relaxed);
                    }
                });
                std::thread::sleep(Duration::from_millis(20));
                let mut round = Round::new(spread);
                round.give(&[(at, at + LEN)], MB);
                let given = round.rest(Instant::now() + Duration::from_secs(3), std::thread::sleep);
                stop.store(true, Relaxed);
                given
            });
            (longest.load(Relaxed), given)
        };
        let mut waited = [Vec::new(), Vec::new()];
        for _ in 0..5 {
            for spread in [false, true] {
                let (longest, given) = run(spread);
                eprintln!("spread {spread}: a reservation waited at most {longest} us; {given:?}");
                assert_eq!(given.bytes, LEN as u64);
                waited[usize::from(spread)].push(longest);
            }
        }
        waited.iter_mut().for_each(|w| w.sort_unstable());
        assert!(waited[0][2] > 5_000 && waited[1][2] < 2_000, "{waited:?}");
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}
