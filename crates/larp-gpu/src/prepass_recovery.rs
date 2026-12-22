//! Experimental bounded mesh prepass recovery. Off by default.
//! No global record ring: one arena lease per live recording, returned only
//! when HostList::clear has established that every submission has retired.
//! Inside one recording, a batch must fit at most RUN_PAGES and the previous
//! batch's consumers must be ordered before reuse.
use crate::host::host;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
pub(crate) static ROUTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Held indirect mesh draws not admitted because their list had no batch page counter left
/// ([`BATCH_WORD_COUNT`]): drawn whole by the original program.
pub(crate) static UNROUTED: AtomicU64 = AtomicU64::new(0);

pub(crate) const GROUP_CAP: u32 = larp_shader::emit::PREPASS_GROUPS;
pub(crate) const MAX_BATCH_DRAWS: u32 = 128;
/// A ring of 131,072 pages: one dispatch of the table's 4,096 groups of up to 31 pages
/// fits a batch alone, so a dispatch refused by a full batch always fits the next one.
pub(crate) const ARENA_BYTES: u64 = 164 << 20;
pub(crate) const BATCH_WORD_FIRST: u32 = 14;
pub(crate) const BATCH_WORD_COUNT: u32 = 50;
const ARENAS: usize = 4;

/// The arenas alive and, of them, those retired, under one lock (`T`: the buffer; a stand-in in
/// the tests).
struct Shelf<T> {
    /// Leased, retired, and being made.
    alive: usize,
    /// Retired arenas, oldest first, each with the time it came back.
    free: Vec<(T, std::time::Instant)>,
    /// The most leased at once since the last [`Shelf::window`].
    peak: usize,
    /// The most leased at once in each [`STEP`] of the last [`LATELY`], as (step, most), by the
    /// step's place in a ring ([`Shelf::lately`]). Not `peak`, which each 5 s line starts again.
    steps: [(u64, usize); STEPS],
}

/// How far back the most leased at once is kept for what idle release leaves alive, and in what
/// steps: lists that overlap once in a while keep the arenas they need.
const LATELY: std::time::Duration = std::time::Duration::from_secs(60);
const STEP: std::time::Duration = std::time::Duration::from_secs(5);
const STEPS: usize = (LATELY.as_secs() / STEP.as_secs()) as usize + 1;

/// The step `now` falls in, from the first asked about on.
fn step_at(now: std::time::Instant) -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    // (From 1: 0 is a step never written.)
    1 + now.saturating_duration_since(*START.get_or_init(|| now)).as_secs() / STEP.as_secs()
}

/// What a lease is given ([`Shelf::ask`]).
#[derive(Debug, PartialEq)]
enum Given<T> {
    /// A retired arena, the one back last.
    Kept(T),
    /// None is retired: one is made now, and counted alive already.
    Make,
    /// [`ARENAS`] are leased: the list's draws run whole by the original program.
    Refused,
}

impl<T> Shelf<T> {
    const fn new() -> Self {
        Self { alive: 0, free: Vec::new(), peak: 0, steps: [(0, 0); STEPS] }
    }

    fn leased(&self) -> usize {
        self.alive - self.free.len()
    }

    fn ask(&mut self, now: std::time::Instant) -> Given<T> {
        let given = match self.free.pop() {
            Some((arena, _)) => Given::Kept(arena),
            None if self.alive < ARENAS => {
                self.alive += 1;
                Given::Make
            }
            None => return Given::Refused,
        };
        self.peak = self.peak.max(self.leased());
        self.note(step_at(now));
        given
    }

    /// What is leased now counts for `step`.
    fn note(&mut self, step: u64) {
        let leased = self.leased();
        let at = &mut self.steps[(step % STEPS as u64) as usize];
        *at = (step, if at.0 == step { at.1.max(leased) } else { leased });
    }

    /// The most leased at once in the [`LATELY`] before `now`, and now.
    fn lately(&self, now: std::time::Instant) -> usize {
        let step = step_at(now);
        self.steps
            .iter()
            .filter(|(at, _)| *at != 0 && *at + STEPS as u64 > step)
            .map(|&(_, most)| most)
            .fold(self.leased(), usize::max)
    }

    /// The one [`Given::Make`] counted could not be made.
    fn not_made(&mut self) {
        self.alive -= 1;
    }

    fn back(&mut self, arena: T, now: std::time::Instant) {
        // (Leased until now, in this step too.)
        self.note(step_at(now));
        self.free.push((arena, now));
    }

    /// Takes out the arenas idle for `after` or longer ([`releasable`]): retired ones only, so a
    /// leased one never goes, and as many stay alive as were leased at once lately.
    fn take_idle(&mut self, after: std::time::Duration, now: std::time::Instant) -> Vec<T> {
        let ages: Vec<_> = self.free.iter().map(|(_, at)| now.saturating_duration_since(*at)).collect();
        let n = releasable(&ages, self.alive, self.lately(now), after);
        self.alive -= n;
        self.free.drain(..n).map(|(arena, _)| arena).collect()
    }

    /// The most leased at once since the last call.
    fn window(&mut self) -> usize {
        let leased = self.leased();
        std::mem::replace(&mut self.peak, leased)
    }
}

static SHELF: Mutex<Shelf<ID3D12Resource>> = Mutex::new(Shelf::new());

fn shelf() -> std::sync::MutexGuard<'static, Shelf<ID3D12Resource>> {
    SHELF.lock().unwrap_or_else(|e| e.into_inner())
}

/// Since the start: arenas given back idle; leases refused ([`Given::Refused`], or the card
/// could not make one); the longest one took to make, in microseconds.
static RELEASED: AtomicUsize = AtomicUsize::new(0);
static REFUSED: AtomicUsize = AtomicUsize::new(0);
static SLOWEST_US: AtomicU64 = AtomicU64::new(0);

/// MEM-PRO6 (`LARP_RAM_PREPASS_IDLE=<seconds>`, off by default; live: the control port's
/// `prepass_idle`): an arena retired for at least this long is given back to the card, keeping
/// alive as many as lists held at once in the last minute, and one at least (VRAM2: with one kept
/// whatever the lists held, each overlap of two lists further apart than the idle time made a
/// 164 MB buffer again while recording).
///
/// Nothing on the card reads one that goes. Only commands of the list that leases an arena name
/// it (`HostList::prepass_arena`, asked by the draws recorded into that list), the lease ends in
/// `HostList::clear` alone, and that runs once the fence of the list's last submission has passed
/// (`crate::list::recycle` behind a landed flight, or a reset) or for a list that never ran. And
/// what goes is handed to `crate::host::retire`, which lets it go only once every submission
/// running at that moment has finished, whatever its list.
///
/// The next lease with none retired makes a new one at once, as before (the [`ARENAS`] cap counts
/// live ones), so no draw loses its route; the cost is a 164 MB buffer made again after an idle
/// spell ([`text`] says the longest that took).
fn idle_secs_of(v: Option<&str>) -> Option<u64> {
    v.and_then(|s| s.trim().parse::<u64>().ok()).filter(|&n| n > 0)
}
fn idle_at_launch() -> Option<u64> {
    static AFTER: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *AFTER.get_or_init(|| {
        let n = idle_secs_of(std::env::var("LARP_RAM_PREPASS_IDLE").ok().as_deref());
        if let Some(n) = n {
            tracing::info!(seconds = n, "bounded mesh prepass arenas (LARP_RAM_PREPASS_IDLE): idle ones given back, one kept");
        }
        n
    })
}

/// The control port's `prepass_idle`: seconds, 0 off, [`AT_LAUNCH`] the launch's value.
static IDLE_LIVE: AtomicU64 = AtomicU64::new(AT_LAUNCH);
const AT_LAUNCH: u64 = u64::MAX;

/// The seconds in force: the live value, or the launch's while none was set.
fn in_force(launch: Option<u64>, live: u64) -> Option<u64> {
    match live {
        AT_LAUNCH => launch,
        0 => None,
        n => Some(n),
    }
}

fn idle_after() -> Option<std::time::Duration> {
    in_force(idle_at_launch(), IDLE_LIVE.load(Ordering::Relaxed)).map(std::time::Duration::from_secs)
}

/// The control port's `prepass_idle` (seconds; 0: off), for one-launch rotation benches; the
/// seconds before (0: off). From the next lease, return or card memory line.
pub fn set_idle_live(secs: u64) -> u64 {
    let was = idle_after().map_or(0, |d| d.as_secs());
    IDLE_LIVE.store(secs.min(AT_LAUNCH - 1), Ordering::Relaxed);
    was
}

/// How many arenas of `free` (ages, oldest first) to give back: those idle at least `after`,
/// oldest first, while `keep` of the `allocated`, and one at least, stay alive.
fn releasable(ages: &[std::time::Duration], allocated: usize, keep: usize, after: std::time::Duration) -> usize {
    let idle = ages.iter().take_while(|&&a| a >= after).count();
    idle.min(allocated.saturating_sub(keep.max(1)))
}

fn say_alive(why: &str) {
    let (alive, free) = {
        let shelf = shelf();
        (shelf.alive, shelf.free.len())
    };
    tracing::info!(
        alive,
        free,
        released = RELEASED.load(Ordering::Relaxed),
        mb_each = ARENA_BYTES >> 20,
        "bounded mesh prepass arenas alive: {why}"
    );
}

/// Gives back arenas idle past `LARP_RAM_PREPASS_IDLE` (off: nothing). Called at each lease and
/// return, and every 5 s ([`text`]: no list may lease one for long).
fn release_idle() {
    let Some(after) = idle_after() else { return };
    give_back_idle(after);
}

/// Gives back the arenas idle for `after` or longer (also `LARP_VRAM_GOV`'s, `crate::cardmem::governor`):
/// how many, and their bytes.
pub(crate) fn give_back_idle(after: std::time::Duration) -> (u64, u64) {
    let gone = shelf().take_idle(after, std::time::Instant::now());
    let count = gone.len() as u64;
    if gone.is_empty() {
        return (0, 0);
    }
    RELEASED.fetch_add(gone.len(), Ordering::Relaxed);
    for arena in gone {
        // Behind every submission running now ([`idle_secs_of`]'s note).
        crate::host::retire(arena);
    }
    say_alive("idle ones given back");
    (count, count * ARENA_BYTES)
}

/// For the line behind the card memory's, every 5 s in every build (empty with the bounded
/// prepass off): the arenas alive and retired, and the most lists that held one at once since the
/// last line. Where that stays under those alive, the rest only wait, and
/// `LARP_RAM_PREPASS_IDLE` gives them back.
pub(crate) fn text() -> String {
    if !on() {
        return String::new();
    }
    release_idle();
    let (alive, free, most, lately) = {
        let mut shelf = shelf();
        (shelf.alive, shelf.free.len(), shelf.window(), shelf.lately(std::time::Instant::now()))
    };
    format!(
        "mesh prepass arenas {alive} of {} MB, {free} of them free now, at most {most} in use at once since the last line, \
         {lately} in the last minute ({} given back idle, {} leases refused, the slowest made in {:.1} ms)",
        ARENA_BYTES >> 20,
        RELEASED.load(Ordering::Relaxed),
        REFUSED.load(Ordering::Relaxed),
        SLOWEST_US.load(Ordering::Relaxed) as f64 / 1000.0,
    )
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_MESH_PREPASS_BOUNDED").is_ok_and(|s| s == "1"))
}

/// Page budget for one bounded batch inside an arena whose ring has `ring`
/// pages: leaves a full apron of margin so no group in the batch can ever
/// overlap another group's pages after wrap.
pub(crate) fn batch_page_budget(ring: u32) -> Option<u32> {
    ring.checked_sub(larp_shader::emit::PREPASS_APRON_PAGES).filter(|&b| b > 0)
}

/// Whether a program whose per-group record takes `group_pages` pages can
/// participate in bounded GPU-budgeted admission (fits the apron and at least
/// one group fits the batch budget).
pub(crate) fn group_pages_valid(group_pages: u32) -> bool {
    group_pages > 0
        && group_pages <= larp_shader::emit::PREPASS_APRON_PAGES
        && crate::draw::prepass_ring(ARENA_BYTES)
            .and_then(batch_page_budget)
            .is_some_and(|budget| u64::from(group_pages) * u64::from(GROUP_CAP) <= u64::from(budget))
}

pub(crate) struct Arena(Option<ID3D12Resource>);
impl Arena {
    pub(crate) fn take() -> Option<Self> {
        // (Its own statement: the shelf's lock is let go before one is made.)
        let given = shelf().ask(std::time::Instant::now());
        // After the lease, not before it: an idle arena this list takes is not given back first,
        // and another one made for it.
        release_idle();
        match given {
            Given::Kept(arena) => return Some(Self(Some(arena))),
            Given::Make => {}
            Given::Refused => {
                REFUSED.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        }
        let from = std::time::Instant::now();
        let Some(buffer) = host().and_then(|h| h.uav_buffer(crate::hostmem::Pool::Copies, ARENA_BYTES)) else {
            shelf().not_made();
            REFUSED.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        SLOWEST_US.fetch_max(from.elapsed().as_micros() as u64, Ordering::Relaxed);
        crate::host::name(&buffer, || "bounded mesh prepass arena".into());
        say_alive("one made");
        crate::cardmem::governor::made(crate::cardmem::governor::Origin::Arenas, ARENA_BYTES);
        Some(Self(Some(buffer)))
    }
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        self.0.as_ref().expect("live arena lease")
    }
}
impl Drop for Arena {
    fn drop(&mut self) {
        if let Some(b) = self.0.take() {
            shelf().back(b, std::time::Instant::now());
            release_idle();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_batch_reservation_covers_every_admitted_group() {
        let ring = crate::draw::prepass_ring(ARENA_BYTES).unwrap();
        assert_eq!(ring, 131_072);
        let budget = batch_page_budget(ring).unwrap();
        assert_eq!(budget, 131_072 - larp_shader::emit::PREPASS_APRON_PAGES);
        assert!(budget < ring);
        assert!(MAX_BATCH_DRAWS <= crate::draw::PREPASS_RUN_DRAWS);
        assert!(MAX_BATCH_DRAWS <= larp_shader::emit::PREPASS_SLOTS);
        assert_eq!(BATCH_WORD_FIRST + BATCH_WORD_COUNT, 64);
        // Heavy-scene draws up to the largest observed (3344 groups @ 19 pages)
        // fit cleanly in one batch with room to spare.
        assert!(3344u32 * 19 <= budget);
        // A whole table (4,096 groups) of the two prepassed programs (19 pages) fits one batch.
        assert!(GROUP_CAP * 19 <= budget);
        assert!(group_pages_valid(19));
        assert!(group_pages_valid(31));
        assert!(!group_pages_valid(32));
        // Negative controls: 0 pages or pages exceeding apron are refused.
        assert!(!group_pages_valid(0));
        assert!(!group_pages_valid(larp_shader::emit::PREPASS_APRON_PAGES + 1));
        assert!(!group_pages_valid(u32::MAX));
    }

    #[test]
    fn idle_arenas_go_oldest_first_and_one_stays() {
        use std::time::Duration as D;
        let s = D::from_secs;
        assert_eq!(idle_secs_of(None), None);
        assert_eq!(idle_secs_of(Some("0")), None);
        assert_eq!(idle_secs_of(Some("x")), None);
        assert_eq!(idle_secs_of(Some(" 5 ")), Some(5));
        // 4 alive, 3 retired (oldest first): the two past 5 s go.
        assert_eq!(releasable(&[s(9), s(6), s(1)], 4, 1, s(5)), 2);
        // All alive ones retired and idle: one is kept, or as many as lists held at once lately.
        assert_eq!(releasable(&[s(9), s(8), s(7), s(6)], 4, 0, s(5)), 3);
        assert_eq!(releasable(&[s(9), s(8), s(7), s(6)], 4, 1, s(5)), 3);
        assert_eq!(releasable(&[s(9), s(8), s(7), s(6)], 4, 3, s(5)), 1);
        assert_eq!(releasable(&[s(9), s(8), s(7), s(6)], 4, 4, s(5)), 0);
        assert_eq!(releasable(&[s(9)], 1, 1, s(5)), 0);
        // None idle long enough, or nothing retired.
        assert_eq!(releasable(&[s(4), s(1)], 4, 1, s(5)), 0);
        assert_eq!(releasable(&[], 4, 1, s(5)), 0);
        // Must fail: a newer arena ahead of an older one is not passed over (oldest first only).
        assert_eq!(releasable(&[s(1), s(9)], 4, 1, s(5)), 0);
    }

    /// `Arena::take` as it runs: lease, then idle release. Two lists overlap for a moment every
    /// 20 s, with arenas given back after 10 s idle. Must fail: released first, the idle arena the
    /// list is about to take goes and one is made in its place; and with one kept whatever the lists
    /// held, every overlap makes the second again.
    #[test]
    fn a_lease_takes_the_idle_arena_and_the_last_minutes_overlap_is_kept() {
        use std::time::{Duration, Instant};
        let start = Instant::now();
        let at = |s: u64| start + Duration::from_secs(s);
        let after = Duration::from_secs(10);
        // `one_kept`: with the old fault, one kept whatever the lists held.
        let run = |one_kept: bool| {
            let mut shelf: Shelf<u32> = Shelf::new();
            let mut made = 0;
            let release = |shelf: &mut Shelf<u32>, now: u64| {
                if one_kept {
                    shelf.steps = [(0, 0); STEPS];
                }
                shelf.take_idle(after, at(now)).len()
            };
            for now in (0..200).step_by(20) {
                let mut held = Vec::new();
                for _ in 0..2 {
                    held.push(match shelf.ask(at(now)) {
                        Given::Kept(arena) => arena,
                        Given::Make => {
                            made += 1;
                            made
                        }
                        Given::Refused => panic!("two of four"),
                    });
                    release(&mut shelf, now);
                }
                for arena in held {
                    shelf.back(arena, at(now + 1));
                }
                // (The 5 s line releases too.)
                for line in [5, 10, 15] {
                    release(&mut shelf, now + line);
                }
            }
            // A minute and more with one list alone: the second goes after all.
            for now in (200..300).step_by(2) {
                let Given::Kept(arena) = shelf.ask(at(now)) else { panic!("one is kept") };
                release(&mut shelf, now);
                shelf.back(arena, at(now));
            }
            (made, shelf.alive)
        };
        assert_eq!(run(false), (2, 1));
        assert_eq!(run(true), (11, 1), "one kept: the second made at each of ten overlaps");
        // One arena alone, left idle past the time, is the one the next lease takes.
        let alone = |before: bool| {
            let mut shelf: Shelf<u32> = Shelf::new();
            for arena in 1..=2 {
                assert_eq!(shelf.ask(at(0)), Given::Make);
                if arena == 2 {
                    shelf.back(1, at(1));
                    shelf.back(2, at(1));
                }
            }
            if before {
                shelf.take_idle(after, at(100));
            }
            let first = shelf.ask(at(100));
            let second = shelf.ask(at(100));
            (first, second)
        };
        assert_eq!(alone(false), (Given::Kept(2), Given::Kept(1)));
        assert_eq!(alone(true), (Given::Kept(2), Given::Make), "released first, the second is made again");
    }

    #[test]
    fn prepass_idle_is_the_launchs_until_set_live() {
        assert_eq!(in_force(None, AT_LAUNCH), None);
        assert_eq!(in_force(Some(20), AT_LAUNCH), Some(20));
        assert_eq!(in_force(Some(20), 0), None);
        assert_eq!(in_force(None, 10), Some(10));
        assert_eq!(in_force(Some(20), 10), Some(10));
    }

    /// The shelf with idle release and without, through the same leases: a lease is refused in the
    /// same places, a leased arena never goes, and one given back is made again at the next ask.
    #[test]
    fn idle_release_takes_no_lease_away_and_refuses_none() {
        use std::time::{Duration, Instant};
        let start = Instant::now();
        let at = |s: u64| start + Duration::from_secs(s);
        let run = |after: Option<Duration>| {
            let mut shelf: Shelf<u32> = Shelf::new();
            let (mut next, mut gone_all, mut answers) = (0, Vec::new(), Vec::new());
            let mut lease = |shelf: &mut Shelf<u32>, now: u64, held: &mut Vec<u32>| {
                let gone = after.map_or_else(Vec::new, |a| shelf.take_idle(a, at(now)));
                assert!(gone.iter().all(|g| !held.contains(g)), "a leased arena went");
                gone_all.extend(gone);
                match shelf.ask(at(now)) {
                    Given::Kept(arena) => {
                        assert!(!held.contains(&arena) && !gone_all.contains(&arena));
                        held.push(arena);
                        answers.push(true);
                    }
                    Given::Make => {
                        next += 1;
                        held.push(next);
                        answers.push(true);
                    }
                    Given::Refused => answers.push(false),
                }
            };
            let mut held = Vec::new();
            // Four lists at once, and a fifth that finds none.
            for _ in 0..5 {
                lease(&mut shelf, 0, &mut held);
            }
            assert_eq!((shelf.alive, shelf.free.len(), shelf.window()), (4, 0, 4));
            for arena in held.drain(..) {
                shelf.back(arena, at(1));
            }
            // One list at a time for a while: the others idle, kept for a minute.
            for now in 2..80 {
                if now == 50 {
                    assert_eq!(shelf.alive, 4, "four were held at once in the last minute");
                }
                lease(&mut shelf, now, &mut held);
                shelf.back(held.pop().unwrap(), at(now));
            }
            let alone = (shelf.alive, shelf.window());
            // Four at once again.
            for _ in 0..5 {
                lease(&mut shelf, 80, &mut held);
            }
            (alone, shelf.alive, gone_all.len(), answers)
        };
        let (alone_off, alive_off, gone_off, answers_off) = run(None);
        let (alone_on, alive_on, gone_on, answers_on) = run(Some(Duration::from_secs(5)));
        assert_eq!((alone_off, alive_off, gone_off), ((4, 4), 4, 0));
        // On: the one in use stays, the three idle ones went, and came again when asked.
        assert_eq!((alone_on, alive_on, gone_on), ((1, 4), 4, 3));
        assert_eq!(answers_on, answers_off);
        assert_eq!(answers_on.iter().filter(|a| !**a).count(), 2);
    }

    #[test]
    fn an_arena_that_could_not_be_made_is_not_counted_alive() {
        let mut shelf: Shelf<u32> = Shelf::new();
        let now = std::time::Instant::now();
        assert_eq!(shelf.ask(now), Given::Make);
        shelf.not_made();
        assert_eq!((shelf.alive, shelf.leased()), (0, 0));
        assert_eq!(shelf.ask(now), Given::Make);
    }
}
