//! What the thread that submits (`larp-submit-ahead`, `crate::submitahead`) spends its time on, and so
//! what the calls behind it wait for.
//!
//! The hitch line's "submit thread late" is the time from each call's giving to its beginning, summed
//! over the calls: 40 calls behind one stop of 4 ms are 160 ms. It names no cause, and it is not the
//! frame's time. Here every moment of the thread belongs to one [`Cause`]: the waits it makes
//! (`crate::stall::doing`, `crate::submitzones::within`, the locks of `crate::hitchline::lock`), the
//! calls into the driver, and else the stage of the submission it is in (`crate::submitzones`). So
//! - the causes of a frame add up to the frame ([`Figures::spent`]);
//! - a call's lateness is the thread's causes between the call's giving and its beginning, and the
//!   lateness of all of a frame's calls is split the same way ([`Figures::late`]);
//! - the time in which any call waited is counted once ([`Figures::waiting`]).
//!
//! The room under the most lists in the air is a wait for flights to land: the part of it in which the
//! thread that lands them stood at the card's fence is [`Cause::Card`], the rest (landed by the card,
//! not yet by us) [`Cause::Landing`] ([`at_card`], [`landed_after_card`]).
//!
//! Costs a clock read at each change of cause, on that thread alone; off with `LARP_HITCH_LINE_MS=0`.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::fmt::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering, Ordering::Relaxed, fence};
use std::time::Instant;

/// What the thread that submits is at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Cause {
    /// No call is in the line.
    Idle,
    /// A call was given to the idle thread, which does not run yet.
    Wake,
    /// Work on the card that has not ended.
    Card,
    /// Work the card has ended, until the thread that lands flights is through with it.
    Landing,
    SubmissionLock,
    GuardsLock,
    JournalLock,
    /// The registry of textures', the mip handles'.
    TextureLocks,
    /// A change of title memory's mapping, and reads of it in place.
    Mapping,
    /// The other threads' parts of a wide refresh.
    Helpers,
    /// A pipeline, made here or by another thread.
    Pipeline,
    /// The copy queue's fence (`crate::copywait`).
    CopyQueue,
    /// The submission's `ExecuteCommandLists` and signal on its host queue.
    Send,
    /// Every other host call of the layer's: lists opened and closed, the copies' sends, tile mappings.
    Driver,
    /// Time spent presenting.
    Present,
    /// The stages of a submission, outside all of the above.
    Steps,
    Preludes,
    /// What of the texture stage is none of the next four.
    Textures,
    TextureOps,
    TextureRecord,
    TextureSlots,
    TexturePlaced,
    /// Buffer objects taken for the submission's lists (`crate::submitzones::Place::ObjectsTaken`).
    Objects,
    SmallCopies,
    /// The uploads' lists ahead of the submission, joined (`crate::host`'s `front`).
    Front,
    /// The rest of the thread's calls.
    Rest,
}

pub(crate) const CAUSES: usize = 26;

const NAMES: [(Cause, &str); CAUSES] = [
    (Cause::Idle, "no call to run"),
    (Cause::Wake, "waking up"),
    (Cause::Card, "waiting for the card"),
    (Cause::Landing, "waiting for flights the card has ended to land"),
    (Cause::SubmissionLock, "the submission lock"),
    (Cause::GuardsLock, "the guards' lock"),
    (Cause::JournalLock, "the journal's lock"),
    (Cause::TextureLocks, "the textures' locks"),
    (Cause::Mapping, "mapping changes"),
    (Cause::Helpers, "the refresh's other threads"),
    (Cause::Pipeline, "a pipeline"),
    (Cause::CopyQueue, "the copy queue's fence"),
    (Cause::Send, "the driver's ExecuteCommandLists"),
    (Cause::Driver, "other driver calls"),
    (Cause::Present, "the present"),
    (Cause::Steps, "copies and refreshes"),
    (Cause::Preludes, "preludes"),
    (Cause::Textures, "texture uploads"),
    (Cause::TextureOps, "texture ops taken"),
    (Cause::TextureRecord, "texture copies recorded"),
    (Cause::TextureSlots, "texture slots made again"),
    (Cause::TexturePlaced, "placed textures"),
    (Cause::Objects, "buffer objects taken"),
    (Cause::SmallCopies, "small copies"),
    (Cause::Front, "the uploads' lists joined"),
    (Cause::Rest, "the rest of its calls"),
];

/// Nanoseconds by [`Cause`].
type Times = [u64; CAUSES];

/// The thread's account. Times are nanoseconds since [`base`].
struct Clock {
    cause: Cause,
    since: u64,
    spent: Times,
    late: Times,
    waiting: u64,
    /// When the last call was taken.
    taken: u64,
    /// What the thread was at, oldest first: the end of it and the cause; what lies before `from`, where
    /// the first of them begins, is in `before`. No call still in the line was given before `from`.
    past: VecDeque<(u64, Cause)>,
    from: u64,
    before: Times,
}

/// The most changes of cause kept; a frame has some thousand. Calls that have waited for longer than
/// these go back are split from there on.
const PAST: usize = 1 << 14;

impl Clock {
    fn new(now: u64) -> Clock {
        Clock {
            cause: Cause::Rest,
            since: now,
            spent: [0; CAUSES],
            late: [0; CAUSES],
            waiting: 0,
            taken: now,
            past: VecDeque::new(),
            from: now,
            before: [0; CAUSES],
        }
    }

    /// The thread is at `next` from `now` on; what it was at.
    fn turn(&mut self, next: Cause, now: u64) -> Cause {
        let was = self.cause;
        if now > self.since {
            self.spent[was as usize] += now - self.since;
            self.since = now;
            match self.past.back_mut() {
                Some(last) if last.1 == was => last.0 = now,
                _ => {
                    if self.past.len() == PAST {
                        self.forget_first();
                    }
                    self.past.push_back((now, was));
                }
            }
        }
        self.cause = next;
        was
    }

    fn forget_first(&mut self) {
        if let Some((end, cause)) = self.past.pop_front() {
            self.before[cause as usize] += end - self.from;
            self.from = end;
        }
    }

    /// The last `ns` of what the thread has been at until `now` were `other`.
    fn last_part(&mut self, other: Cause, ns: u64, now: u64) {
        let was = self.turn(other, now.saturating_sub(ns).max(self.since));
        self.turn(was, now);
    }

    /// A call given at `at` is taken out of the line at `now`.
    fn taken(&mut self, at: u64, now: u64) {
        if self.cause == Cause::Idle {
            self.turn(Cause::Wake, at.clamp(self.since, now.max(self.since)));
        }
        self.turn(Cause::Rest, now);
        // What was before the call was given is not what it waited for.
        while self.past.front().is_some_and(|first| first.0 <= at) {
            self.forget_first();
        }
        if let Some(&(_, cause)) = self.past.front()
            && at > self.from
        {
            self.before[cause as usize] += at - self.from;
            self.from = at;
        }
        for i in 0..CAUSES {
            self.late[i] += self.spent[i] - self.before[i];
        }
        self.waiting += now.saturating_sub(at.max(self.taken));
        self.taken = now;
    }
}

/// The account as other threads read it: written by the one thread, under `turns` (odd while it writes).
#[repr(align(64))]
struct Told {
    turns: AtomicU64,
    /// What the thread is at, and since when.
    cause: AtomicU64,
    since: AtomicU64,
    waiting: AtomicU64,
    spent: [AtomicU64; CAUSES],
    late: [AtomicU64; CAUSES],
}

static TOLD: Told = Told {
    turns: AtomicU64::new(0),
    cause: AtomicU64::new(0),
    since: AtomicU64::new(0),
    waiting: AtomicU64::new(0),
    spent: [const { AtomicU64::new(0) }; CAUSES],
    late: [const { AtomicU64::new(0) }; CAUSES],
};

impl Told {
    fn tell(&self, what: impl FnOnce(&Told)) {
        let turns = self.turns.load(Relaxed);
        self.turns.store(turns + 1, Relaxed);
        fence(Ordering::Release);
        what(self);
        self.turns.store(turns + 2, Ordering::Release);
    }

    /// The clock turned from `was`.
    fn turned(&self, clock: &Clock, was: Cause) {
        self.tell(|t| {
            t.spent[was as usize].store(clock.spent[was as usize], Relaxed);
            t.cause.store(clock.cause as u64, Relaxed);
            t.since.store(clock.since, Relaxed);
        });
    }

    fn all(&self, clock: &Clock) {
        self.tell(|t| {
            for i in 0..CAUSES {
                t.spent[i].store(clock.spent[i], Relaxed);
                t.late[i].store(clock.late[i], Relaxed);
            }
            t.waiting.store(clock.waiting, Relaxed);
            t.cause.store(clock.cause as u64, Relaxed);
            t.since.store(clock.since, Relaxed);
        });
    }

    /// The account at `now`, with what the thread is at until then.
    fn read(&self, now: impl Fn() -> u64) -> Figures {
        /// The thread may be set aside while it writes; the title's present does not wait for that (what
        /// is read then is short of one change).
        const LOOKS: u32 = 1_000;
        let mut looks = 0;
        loop {
            looks += 1;
            let turns = self.turns.load(Ordering::Acquire);
            let mut figures = Figures {
                spent: std::array::from_fn(|i| self.spent[i].load(Relaxed)),
                late: std::array::from_fn(|i| self.late[i].load(Relaxed)),
                waiting: self.waiting.load(Relaxed),
                ..Figures::default()
            };
            let (cause, since) = (self.cause.load(Relaxed), self.since.load(Relaxed));
            fence(Ordering::Acquire);
            if turns % 2 == 0 && self.turns.load(Relaxed) == turns || looks == LOOKS {
                figures.spent[cause as usize % CAUSES] += now().saturating_sub(since);
                return figures;
            }
            std::hint::spin_loop();
        }
    }
}

/// The longest time at one cause without a change, by cause, since the hitch line last asked.
static LONGEST: [AtomicU64; CAUSES] = [const { AtomicU64::new(0) }; CAUSES];

thread_local! {
    /// This is the thread that submits, and its time is kept.
    static MINE: Cell<bool> = const { Cell::new(false) };
    static CLOCK: RefCell<Option<Clock>> = const { RefCell::new(None) };
}

static THREAD: OnceLock<crate::coretime::Thread> = OnceLock::new();
/// The account began.
static BEGUN: OnceLock<()> = OnceLock::new();

fn base() -> Instant {
    static BASE: OnceLock<Instant> = OnceLock::new();
    *BASE.get_or_init(Instant::now)
}

fn now() -> u64 {
    since_base(Instant::now())
}

fn since_base(at: Instant) -> u64 {
    at.saturating_duration_since(base()).as_nanos() as u64
}

/// The calling thread is the one that submits: its time is kept from now on.
pub(crate) fn begin() {
    if !crate::hitchline::on() {
        return;
    }
    let clock = Clock::new(now());
    TOLD.all(&clock);
    CLOCK.set(Some(clock));
    if let Some(thread) = crate::coretime::Thread::current() {
        let _ = THREAD.set(thread);
    }
    MINE.set(true);
    let _ = BEGUN.set(());
}

fn with<R>(what: impl FnOnce(&mut Clock) -> R) -> Option<R> {
    CLOCK.with_borrow_mut(|clock| clock.as_mut().map(what))
}

fn turn(next: Cause) -> Option<Cause> {
    with(|clock| {
        let (since, now) = (clock.since, now());
        let was = clock.turn(next, now);
        longer(was, now.saturating_sub(since));
        TOLD.turned(clock, was);
        was
    })
}

/// The thread was at `cause` for `ns` in one piece. (Only it adds; what the hitch line takes meanwhile it
/// has.)
fn longer(cause: Cause, ns: u64) {
    let most = &LONGEST[cause as usize];
    if ns > most.load(Relaxed) {
        most.store(ns, Relaxed);
    }
}

/// The thread that submits is at a cause until this goes; nothing on another thread.
#[must_use]
pub(crate) struct Within(Option<Cause>);

impl Drop for Within {
    fn drop(&mut self) {
        if let Some(was) = self.0 {
            turn(was);
        }
    }
}

/// `cause`, if this is the thread that submits, until the guard goes.
#[inline]
pub(crate) fn within(cause: Cause) -> Within {
    Within(if MINE.get() { turn(cause) } else { None })
}

/// A host call, until the guard goes: at a submission's sending it is [`Cause::Send`] already.
#[inline]
pub(crate) fn driver() -> Within {
    if MINE.get() && with(|clock| clock.cause) != Some(Cause::Send) { within(Cause::Driver) } else { Within(None) }
}

/// The next stage ([`crate::submitzones::to`]): what is around it puts back what was before.
#[inline]
pub(crate) fn stage(cause: Cause) {
    if MINE.get() {
        turn(cause);
    }
}

/// The line is empty: the thread that submits goes to sleep (until [`taken`]).
pub(crate) fn idle() {
    stage(Cause::Idle);
}

/// The thread that submits took a call given at `at`.
pub(crate) fn taken(at: Instant) {
    if MINE.get() {
        with(|clock| {
            clock.taken(since_base(at), now());
            TOLD.all(clock);
        });
    }
}

/// The thread that lands flights at the card's fence: the time of it so far, and since when it stands
/// there now (0: it does not).
static AT_CARD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The thread that lands flights waits for the card until this goes.
#[must_use]
pub(crate) struct AtCard(u64);

pub(crate) fn landing_thread_at_card() -> AtCard {
    let since = now().max(1);
    AT_CARD[1].store(since, Ordering::Release);
    AtCard(since)
}

impl Drop for AtCard {
    fn drop(&mut self) {
        AT_CARD[1].store(0, Ordering::Release);
        AT_CARD[0].fetch_add(now().saturating_sub(self.0), Ordering::Release);
    }
}

/// The time the thread that lands flights has stood at the card's fence: while it does, the card has work
/// that has not ended.
pub(crate) fn at_card() -> u64 {
    // (Between its two stores a wait is missing for an instant; the sum is right again at the next look.)
    let (since, all) = (AT_CARD[1].load(Ordering::Acquire), AT_CARD[0].load(Ordering::Acquire));
    all + if since == 0 { 0 } else { now().saturating_sub(since) }
}

/// The wait the thread that submits is in ([`Cause::Card`]) is over; `at_card_before`: [`at_card`] as it
/// began. What of it was not for the card was for the landing.
pub(crate) fn landed_after_card(at_card_before: u64) {
    if !MINE.get() {
        return;
    }
    let card = at_card().saturating_sub(at_card_before);
    with(|clock| {
        let now = now();
        let wait = now.saturating_sub(clock.since);
        let landing = wait.saturating_sub(card);
        clock.last_part(Cause::Landing, landing, now);
        longer(Cause::Card, wait - landing);
        longer(Cause::Landing, landing);
        TOLD.all(clock);
    });
}

/// The account so far, in nanoseconds.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Figures {
    /// Of the thread, by [`Cause`]: their sum is the time gone by.
    spent: Times,
    /// Of the calls it took: from each one's giving to its beginning.
    late: Times,
    /// With at least one call waiting, of those it took.
    waiting: u64,
    /// The thread that lands flights stood at the card's fence.
    at_card: u64,
    /// The thread's cycles on a core.
    cycles: u64,
    /// The longest at one cause in one piece ([`Figures::frame`] alone).
    longest: Times,
}

impl Figures {
    /// `None`: no such thread, or its time is not kept.
    pub(crate) fn now() -> Option<Figures> {
        BEGUN.get()?;
        let cycles = THREAD.get().map_or(0, crate::coretime::Thread::cycles);
        Some(Figures { at_card: at_card(), cycles, ..TOLD.read(now) })
    }

    /// [`Figures::now`] for the hitch line, at each present: with the longest since the last.
    pub(crate) fn frame() -> Option<Figures> {
        Some(Figures { longest: std::array::from_fn(|i| LONGEST[i].swap(0, Relaxed)), ..Figures::now()? })
    }

    /// What was added since `before`.
    pub(crate) fn since(&self, before: &Figures) -> Figures {
        let less = |now: &Times, was: &Times| std::array::from_fn(|i| now[i].saturating_sub(was[i]));
        Figures {
            spent: less(&self.spent, &before.spent),
            late: less(&self.late, &before.late),
            waiting: self.waiting.saturating_sub(before.waiting),
            at_card: self.at_card.saturating_sub(before.at_card),
            cycles: self.cycles.saturating_sub(before.cycles),
            longest: self.longest,
        }
    }

    /// `the submit thread's time by the clock: …`, each figure over `frames`, the causes from 0.1 ms on, the
    /// longest first; behind each the longest in one piece, from 1 ms on.
    pub(crate) fn say(&self, frames: f64) -> String {
        self.text(crate::coretime::time(self.cycles).as_nanos() as u64, frames)
    }

    fn text(&self, on_core: u64, frames: f64) -> String {
        let ms = |ns: u64| ns as f64 / 1e6 / frames;
        let mut t = String::from("the submit thread's time by the clock");
        let causes = |t: &mut String, times: &Times, longest: &Times| {
            let mut all: Vec<(f64, &str, u64)> =
                NAMES.iter().map(|&(c, name)| (ms(times[c as usize]), name, longest[c as usize])).collect();
            all.retain(|c| c.0 >= 0.1);
            all.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (i, (ms, name, longest)) in all.iter().enumerate() {
                let _ = write!(t, "{} {name} {ms:.1}", if i == 0 { ":" } else { "," });
                if *longest >= 1_000_000 {
                    let _ = write!(t, " (one {:.1})", *longest as f64 / 1e6);
                }
            }
            if all.is_empty() {
                t.push_str(": nothing from 0.1 ms on");
            }
        };
        causes(&mut t, &self.spent, &self.longest);
        let _ = write!(t, " ({:.1} on a core); calls waited for it in {:.1} ms of it, all of them together", ms(on_core), ms(self.waiting));
        causes(&mut t, &self.late, &[0; CAUSES]);
        let _ = write!(t, "; the card had unfinished work for {:.1} ms at least", ms(self.at_card));
        t
    }
}

/// The line of each few seconds, beside `crate::submitahead::line`: a frame's mean.
pub(crate) fn line(frames: f64) {
    use std::sync::Mutex;
    static BEFORE: Mutex<Option<Figures>> = Mutex::new(None);
    let Some(now) = Figures::now() else { return };
    let before = BEFORE.lock().unwrap_or_else(|e| e.into_inner()).replace(now);
    if frames > 0.0 && let Some(before) = before {
        tracing::info!("submit thread, a frame over {frames:.0} frames, ms: {}", now.since(&before).say(frames));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    fn ms(times: &Times) -> Vec<(Cause, u64)> {
        NAMES.iter().map(|n| (n.0, times[n.0 as usize] / MS)).filter(|n| n.1 != 0).collect()
    }

    #[test]
    fn the_names_are_in_the_order_of_the_causes() {
        for (i, (cause, name)) in NAMES.iter().enumerate() {
            assert_eq!(*cause as usize, i, "{name}");
        }
    }

    /// Three calls given at 0, 2 and 4 ms behind one that waits for the card from 1 to 11 ms: the
    /// lateness of each is what the thread did meanwhile, and the time by the clock is counted once.
    #[test]
    fn lateness_is_what_the_thread_did_from_the_giving_on() {
        let mut c = Clock::new(0);
        c.turn(Cause::Idle, 0);
        c.taken(0, 0);
        let was = c.turn(Cause::Steps, 0);
        assert_eq!(was, Cause::Rest);
        assert_eq!(c.turn(Cause::Card, MS), Cause::Steps);
        assert_eq!(c.turn(Cause::Steps, 11 * MS), Cause::Card);
        c.turn(Cause::Rest, 12 * MS);
        c.taken(0, 12 * MS);
        assert_eq!(ms(&c.late), [(Cause::Card, 10), (Cause::Steps, 2)]);
        // (Its own 1 ms is the next one's lateness too.)
        c.taken(2 * MS, 13 * MS);
        assert_eq!(ms(&c.late), [(Cause::Card, 19), (Cause::Steps, 3), (Cause::Rest, 1)]);
        c.taken(4 * MS, 13 * MS);
        assert_eq!(ms(&c.late), [(Cause::Card, 26), (Cause::Steps, 4), (Cause::Rest, 2)]);
        assert_eq!(c.late.iter().sum::<u64>(), (12 + 11 + 9) * MS, "the three calls' lateness, all of it");
        assert_eq!(c.waiting, 13 * MS);
        assert_eq!(c.spent.iter().sum::<u64>(), 13 * MS, "the thread's time, all of it");
    }

    /// An idle thread's call waits for its waking only.
    #[test]
    fn a_call_for_an_idle_thread_waits_for_its_waking() {
        let mut c = Clock::new(0);
        c.turn(Cause::Idle, 5 * MS);
        c.taken(25 * MS, 27 * MS);
        assert_eq!(ms(&c.spent), [(Cause::Idle, 20), (Cause::Wake, 2), (Cause::Rest, 5)]);
        assert_eq!(ms(&c.late), [(Cause::Wake, 2)]);
        assert_eq!(c.waiting, 2 * MS);
        assert_eq!(c.cause, Cause::Rest);
    }

    /// A wait for flights is the card's while the thread that lands them stands at the card, and the
    /// landing's after.
    #[test]
    fn a_wait_for_flights_is_the_cards_and_then_the_landings() {
        let mut c = Clock::new(0);
        c.turn(Cause::Card, 0);
        c.last_part(Cause::Landing, 3 * MS, 10 * MS);
        c.turn(Cause::Rest, 10 * MS);
        assert_eq!(ms(&c.spent), [(Cause::Card, 7), (Cause::Landing, 3)]);
        // More than the wait has (a clock read later): all of it, and no more.
        c.turn(Cause::Card, 10 * MS);
        c.last_part(Cause::Landing, 30 * MS, 12 * MS);
        c.turn(Cause::Rest, 12 * MS);
        assert_eq!(ms(&c.spent), [(Cause::Card, 7), (Cause::Landing, 5)]);
    }

    /// A clock read earlier than the last changes nothing, and what is kept of the past has an end.
    #[test]
    fn the_past_is_bounded_and_time_does_not_go_back() {
        let mut c = Clock::new(100);
        c.turn(Cause::Steps, 50);
        assert_eq!((c.since, c.past.len()), (100, 0));
        for i in 0..3 * PAST as u64 {
            c.turn(if i % 2 == 0 { Cause::Driver } else { Cause::Steps }, 100 + i);
        }
        assert_eq!(c.past.len(), PAST);
        let end = 100 + 3 * PAST as u64;
        c.taken(0, end);
        // Given before all that is kept: split from where that begins.
        assert_eq!(c.late.iter().sum::<u64>(), end - c.from);
        assert!(c.late.iter().sum::<u64>() >= PAST as u64 - 1);
        assert_eq!(c.spent.iter().sum::<u64>(), end - 100);
        // Nothing is kept for calls that are gone.
        c.taken(end + 10, end + 10);
        assert!(c.past.len() <= 1);
    }

    #[test]
    fn the_line_names_the_causes_the_longest_first() {
        let mut f = Figures { waiting: 17 * MS, at_card: 28 * MS, ..Figures::default() };
        f.longest[Cause::Card as usize] = 12 * MS + MS / 2;
        f.longest[Cause::Driver as usize] = MS / 2;
        f.spent[Cause::Card as usize] = 15 * MS;
        f.spent[Cause::Driver as usize] = 4 * MS;
        f.spent[Cause::Wake as usize] = MS / 20;
        f.late[Cause::Driver as usize] = 24 * MS;
        f.late[Cause::Card as usize] = 120 * MS;
        assert_eq!(
            f.text(9 * MS, 1.0),
            "the submit thread's time by the clock: waiting for the card 15.0 (one 12.5), other driver calls 4.0 (9.0 \
             on a core); calls waited for it in 17.0 ms of it, all of them together: waiting for the card 120.0, other \
             driver calls 24.0; the card had unfinished work for 28.0 ms at least"
        );
        f.longest = [0; CAUSES];
        let mean = f.text(9 * MS, 2.0);
        assert!(mean.contains(": waiting for the card 7.5, other driver calls 2.0 (4.5 on a core)"), "{mean}");
        // Not read as a count of `crate::hitchline`'s own ("name N ms/count").
        assert!(!mean.contains("ms/"));
    }

    /// What others read while the thread writes is one moment's account: its sum is the time gone by.
    #[test]
    fn what_is_read_beside_the_writing_adds_up() {
        use std::sync::atomic::AtomicBool;
        static T: Told = Told {
            turns: AtomicU64::new(0),
            cause: AtomicU64::new(0),
            since: AtomicU64::new(0),
            waiting: AtomicU64::new(0),
            spent: [const { AtomicU64::new(0) }; CAUSES],
            late: [const { AtomicU64::new(0) }; CAUSES],
        };
        static DONE: AtomicBool = AtomicBool::new(false);
        // Time as the writer counts it: the sum is never past it, and never goes back.
        let writer = std::thread::spawn(|| {
            let mut c = Clock::new(0);
            for at in 1..400_000u64 {
                let next = [Cause::Card, Cause::Driver, Cause::Rest][at as usize % 3];
                let was = c.turn(next, at);
                if at % 5 == 0 { T.all(&c) } else { T.turned(&c, was) }
            }
            DONE.store(true, Ordering::Release);
        });
        let (mut last, mut looks) = (0, 0u64);
        while !DONE.load(Ordering::Acquire) {
            // (`now` 0: only what the thread had counted at its last change.)
            let sum: u64 = T.read(|| 0).spent.iter().sum();
            let since = T.read(|| 0).spent.iter().sum::<u64>();
            assert!(sum >= last && since >= sum, "{last} {sum} {since}");
            (last, looks) = (sum, looks + 1);
        }
        writer.join().unwrap();
        assert_eq!(T.read(|| 400_000).spent.iter().sum::<u64>(), 400_000);
        println!("{looks} looks beside 400,000 changes");
    }

    /// Nothing is kept on a thread that is not the one that submits; what a change of cause costs on it.
    #[test]
    fn only_the_submit_threads_time_is_kept_and_cheaply() {
        {
            let _card = within(Cause::Card);
            assert!(!MINE.get() && with(|_| ()).is_none());
        }
        let cost = |n: u32| {
            let began = Instant::now();
            for _ in 0..n {
                drop(std::hint::black_box(within(std::hint::black_box(Cause::Driver))));
            }
            began.elapsed().as_nanos() as f64 / f64::from(n)
        };
        let elsewhere = cost(1_000_000);
        let on_it = std::thread::spawn(move || {
            // (Not `begin`: the line's own thread may be running in this process.)
            CLOCK.set(Some(Clock::new(now())));
            MINE.set(true);
            cost(200_000)
        });
        let on_it = on_it.join().unwrap();
        println!("a cause entered and left: {on_it:.0} ns on the thread that submits, {elsewhere:.1} ns on another");
        assert!(elsewhere < 50.0);
        assert!(on_it < 2_000.0);
    }
}
