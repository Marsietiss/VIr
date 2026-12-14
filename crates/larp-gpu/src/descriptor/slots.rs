//! DESC-SLOTS-1: the dynamic descriptor slots of the host view heaps
//! (`super::host::HostHeap::dynamic`) when they run short, and their
//! always-on counter.
//!
//! A list takes dynamic slots while it is recorded (`crate::draw::State`:
//! single slots 16 at a time, root UAVs one each; `crate::memory` one run
//! per heap for the heap's life) and gives them back when its submission has
//! run (`crate::list::tables_done` after a waited submission, or the drop of
//! its `crate::list::Detached` state when the relay lands a late flight or a
//! list held at a memory value is run), is reset or is released. Nothing
//! else gives them back: while the card does not finish what was sent, the
//! slots of every list recorded meanwhile stay taken, and the 131,072 single
//! slots of a heap run out (12-13 02:33:50Z, after the title re-made its
//! upscaler twice under card memory over budget: 72,704 refusals in 0.86 s).
//!
//! The old path (switch off) refuses at once: what asked is not made (a
//! draw or dispatch dropped, a table not built). With `LARP_DESC_SLOTS=1` an
//! asker with no smaller fallback waits for slots to be given back (a list
//! landed) for at most `LARP_DESC_SLOTS_WAIT_MS` (default 200 ms), then
//! takes the stated fallback (the old refusal, counted and said). After a
//! wait that ran out, later asks do not wait again until something is given
//! back (the pool is "dry"): a card that stopped never holds the title for
//! more than one budget, so no queue can be held behind a wait of ours for
//! longer than that (a list held at a memory value whose writer is the list
//! being recorded is never waited for past the budget).
//!
//! The counter line (always on, both paths) says per report window: slots
//! in use / capacity over the live view heaps, the window's high-water,
//! refusals of runs (the asker falls back to one slot) and of single slots
//! (the asker has nothing), and with the switch the waits.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// `LARP_DESC_SLOTS` (launch, default off): an asker with no fallback waits
/// for a landed list before it is refused.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_DESC_SLOTS").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"));
        if on {
            tracing::info!(
                wait_ms = budget().as_millis() as u64,
                "dynamic descriptor slots (LARP_DESC_SLOTS=1): an asker with no fallback waits for a landed list \
                 before it is refused"
            );
        }
        on
    })
}

/// `LARP_DESC_SLOTS_WAIT_MS` (launch, default 200, 1..=5000): the longest
/// one ask waits.
pub(crate) fn budget() -> Duration {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("LARP_DESC_SLOTS_WAIT_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(200, |ms| ms.clamp(1, 5000))
    }))
}

/// Slots given back: a generation number bumped at each give-back, and the
/// waiters' wake. `dry`: a wait ran out and nothing was given back since.
pub(crate) struct Freed {
    given: Mutex<u64>,
    moved: Condvar,
    dry: AtomicBool,
}

impl Freed {
    pub(crate) const fn new() -> Self {
        Self { given: Mutex::new(0), moved: Condvar::new(), dry: AtomicBool::new(false) }
    }

    /// Slots were given back: waiters try again, the pool is not dry.
    pub(crate) fn gave(&self) {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        *given = given.wrapping_add(1);
        self.dry.store(false, Relaxed);
        drop(given);
        self.moved.notify_all();
    }

    fn generation(&self) -> u64 {
        *self.given.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Waits until something is given back after generation `seen`, or
    /// until `deadline`: whether something was.
    fn wait_after(&self, seen: u64, deadline: Instant) -> bool {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let now = Instant::now();
            if now >= deadline {
                // Publish under the same lock as gave(). A newer return
                // invalidates this failed attempt, even if its budget expired.
                if *given == seen {
                    self.dry.store(true, Relaxed);
                }
                return false;
            }
            if *given != seen {
                return true;
            }
            given = self
                .moved
                .wait_timeout(given, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

/// The give-backs of every host view heap.
pub(crate) static FREED: Freed = Freed::new();

/// The counter's figures. Window figures are taken (and zeroed) by
/// [`Stats::take_line`]; `high` is the window's high-water of slots in use
/// in one heap.
pub(crate) struct Stats {
    high: AtomicU64,
    refused_runs: AtomicU64,
    refused_singles: AtomicU64,
    waits: AtomicU64,
    waited_us: AtomicU64,
    got_after_wait: AtomicU64,
    timed_out: AtomicU64,
    dry_refused: AtomicU64,
    failures_total: AtomicU64,
}

impl Stats {
    pub(crate) const fn new() -> Self {
        Self {
            high: AtomicU64::new(0),
            refused_runs: AtomicU64::new(0),
            refused_singles: AtomicU64::new(0),
            waits: AtomicU64::new(0),
            waited_us: AtomicU64::new(0),
            got_after_wait: AtomicU64::new(0),
            timed_out: AtomicU64::new(0),
            dry_refused: AtomicU64::new(0),
            failures_total: AtomicU64::new(0),
        }
    }

    /// `in_use` slots of one heap are taken now.
    pub(crate) fn in_use(&self, in_use: u32) {
        self.high.fetch_max(u64::from(in_use), Relaxed);
    }

    /// A take of `n` slots found no free run.
    pub(crate) fn refused(&self, n: u32) {
        if n > 1 { &self.refused_runs } else { &self.refused_singles }.fetch_add(1, Relaxed);
        self.failures_total.fetch_add(1, Relaxed);
    }

    /// The window's line: `live` = (slots in use, capacity) over the live
    /// view heaps now. Zeroes the window's figures.
    pub(crate) fn take_line(&self, live: (u64, u64), switch: bool) -> String {
        let (in_use, capacity) = live;
        let high = self.high.swap(in_use, Relaxed).max(in_use);
        let runs = self.refused_runs.swap(0, Relaxed);
        let singles = self.refused_singles.swap(0, Relaxed);
        let waits = self.waits.swap(0, Relaxed);
        let waited_ms = self.waited_us.swap(0, Relaxed) as f64 / 1000.0;
        let got = self.got_after_wait.swap(0, Relaxed);
        let timed_out = self.timed_out.swap(0, Relaxed);
        let dry = self.dry_refused.swap(0, Relaxed);
        let total = self.failures_total.load(Relaxed);
        let mut line = format!(
            "dynamic descriptor slots (DESC-SLOTS-1): in use {in_use} of {capacity}, high-water {high} in one heap; \
             failures {} this window ({runs} runs refused, their askers fall back to one slot; {singles} single \
             slots refused, what asked is not made), {total} since the start",
            runs + singles
        );
        if switch {
            line.push_str(&format!(
                "; LARP_DESC_SLOTS=1: {waits} asks waited for a landed list ({waited_ms:.1} ms in all), {got} got \
                 slots after the wait, {timed_out} waits ran out (refused: the old path's drop), {dry} refused \
                 without a wait while the pool was dry"
            ));
        } else {
            line.push_str("; LARP_DESC_SLOTS off: a refused ask is not waited for");
        }
        line
    }
}

pub(crate) static STATS: Stats = Stats::new();

/// One ask with no smaller fallback, on the switch's path: `take` tries
/// (and must not wait or warn); when it finds nothing, waits for a give-back
/// on `freed` and tries again, until `budget` is spent. A refusal after the
/// wait marks the pool dry: later asks are refused at once until something
/// is given back. Counted on `stats`.
pub(crate) fn take_waiting(
    mut take: impl FnMut() -> Option<u32>,
    freed: &Freed,
    stats: &Stats,
    budget: Duration,
) -> Option<u32> {
    // The generation before the first try: a give-back between the try and
    // the wait is not missed.
    let mut seen = freed.generation();
    if let Some(first) = take() {
        return Some(first);
    }
    if freed.dry.load(Relaxed) {
        stats.dry_refused.fetch_add(1, Relaxed);
        return None;
    }
    stats.waits.fetch_add(1, Relaxed);
    let started = Instant::now();
    let deadline = started + budget;
    let got = loop {
        if !freed.wait_after(seen, deadline) {
            break None;
        }
        seen = freed.generation();
        if let Some(first) = take() {
            break Some(first);
        }
    };
    stats.waited_us.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    match got {
        Some(first) => {
            stats.got_after_wait.fetch_add(1, Relaxed);
            Some(first)
        }
        None => {
            stats.timed_out.fetch_add(1, Relaxed);
            static SAID: AtomicU64 = AtomicU64::new(0);
            let n = SAID.fetch_add(1, Relaxed);
            if n < 16 || n.is_power_of_two() {
                tracing::warn!(
                    waited_ms = budget.as_millis() as u64,
                    nth = n + 1,
                    "dynamic descriptor slots (LARP_DESC_SLOTS=1): wait budget expired without a usable allocation; request dropped"
                );
            }
            None
        }
    }
}

/// The counter's line, at each report window (always on).
pub(crate) fn report() {
    let live = crate::descriptor::dynamic_in_use();
    tracing::info!("{}", STATS.take_line(live, on()));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;

    /// Positive control of the always-on counter: refusals print.
    #[test]
    fn the_counter_line_prints_failures_when_there_were_some() {
        let stats = Stats::new();
        let quiet = stats.take_line((0, 131_071), false);
        assert!(quiet.contains("failures 0 this window"), "{quiet}");
        stats.in_use(131_060);
        stats.refused(16);
        stats.refused(16);
        stats.refused(1);
        let line = stats.take_line((131_060, 131_071), false);
        assert!(line.contains("in use 131060 of 131071"), "{line}");
        assert!(line.contains("high-water 131060"), "{line}");
        assert!(line.contains("failures 3 this window (2 runs refused"), "{line}");
        assert!(line.contains("1 single slots refused"), "{line}");
        assert!(line.contains("3 since the start"), "{line}");
        // The window's figures start again; the total stays.
        let next = stats.take_line((10, 131_071), true);
        assert!(next.contains("failures 0 this window"), "{next}");
        assert!(next.contains("3 since the start"), "{next}");
        assert!(next.contains("LARP_DESC_SLOTS=1"), "{next}");
    }

    /// A pool of `capacity` slots, taken and given back by count (the run
    /// search of `HostHeap::dynamic` is not what runs out here: the slots
    /// are held).
    struct Pool {
        free: AtomicU32,
    }

    impl Pool {
        fn take(&self, n: u32) -> Option<u32> {
            self.free
                .fetch_update(Relaxed, Relaxed, |f| f.checked_sub(n))
                .ok()
                .map(|_| 0)
        }
        fn give(&self, n: u32, freed: &Freed) {
            self.free.fetch_add(n, Relaxed);
            freed.gave();
        }
    }

    /// The incident's shape: the title re-makes its upscaler `remakes`
    /// times; each time it records `lists` lists of `per_list` slots while
    /// the card has not run what was sent (nothing lands), then the card
    /// lands them `land_after` later. Returns the asks refused.
    fn remakes(waiting: bool, remakes: u32, lists: u32, per_list: u32, capacity: u32) -> u64 {
        let pool = Arc::new(Pool { free: AtomicU32::new(capacity) });
        let freed = Arc::new(Freed::new());
        let stats = Stats::new();
        let refused = AtomicU64::new(0);
        for _ in 0..remakes {
            // The lander: the card runs what was sent a little later.
            let lander = {
                let (pool, freed) = (pool.clone(), freed.clone());
                let in_air = capacity - pool.free.load(Relaxed);
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(30));
                    pool.give(in_air, &freed);
                })
            };
            for _ in 0..lists {
                let got = if waiting {
                    take_waiting(|| pool.take(per_list), &freed, &stats, Duration::from_millis(2000))
                } else {
                    pool.take(per_list)
                };
                if got.is_none() {
                    refused.fetch_add(1, Relaxed);
                }
            }
            // What this re-make recorded is in the air at the next one.
            lander.join().unwrap();
        }
        refused.load(Relaxed)
    }

    /// Must-fail case of the old path: re-making the upscaler while lists
    /// are in the air exhausts the pool, and asks are refused.
    #[test]
    fn repeated_upscaler_remakes_exhaust_the_pool_on_the_old_path() {
        // 131,071 usable single slots; 4 re-makes of 5,000 lists of 16 (80,000
        // slots each: the second outruns what the first left free).
        let refused = remakes(false, 4, 5_000, 16, 131_071);
        assert!(refused > 0, "the old path must run out: {refused} refused");
    }

    /// The new path: an ask that finds the pool short waits for the lists
    /// in the air to land, and nothing is refused however many re-makes.
    #[test]
    fn repeated_upscaler_remakes_never_exhaust_the_pool_on_the_new_path() {
        let refused = remakes(true, 6, 5_000, 16, 131_071);
        assert_eq!(refused, 0);
    }

    /// A card that never lands anything: the ask waits one budget, is
    /// refused (the stated fallback), and later asks do not wait (no queue
    /// is held behind us) until something is given back.
    #[test]
    fn a_stopped_card_costs_one_budget_then_the_pool_is_dry_until_a_give_back() {
        let pool = Pool { free: AtomicU32::new(0) };
        let freed = Freed::new();
        let stats = Stats::new();
        let budget = Duration::from_millis(40);
        let started = Instant::now();
        assert_eq!(take_waiting(|| pool.take(1), &freed, &stats, budget), None);
        let first = started.elapsed();
        assert!(first >= budget, "{first:?}");
        let again = Instant::now();
        for _ in 0..1000 {
            assert_eq!(take_waiting(|| pool.take(1), &freed, &stats, budget), None);
        }
        assert!(again.elapsed() < budget, "dry asks must not wait: {:?}", again.elapsed());
        assert_eq!(stats.timed_out.load(Relaxed), 1);
        assert_eq!(stats.dry_refused.load(Relaxed), 1000);
        pool.give(1, &freed);
        assert_eq!(take_waiting(|| pool.take(1), &freed, &stats, budget), Some(0));
    }

    #[test]
    fn timeout_and_return_are_ordered_by_generation() {
        let freed = Freed::new();
        let seen = freed.generation();
        assert!(!freed.wait_after(seen, Instant::now()));
        assert!(freed.dry.load(Relaxed));
        freed.gave();
        assert!(!freed.dry.load(Relaxed));
        assert!(!freed.wait_after(seen, Instant::now()));
        assert!(!freed.dry.load(Relaxed));
    }

    #[test]
    fn unrelated_returns_cannot_extend_the_wait_budget() {
        let freed = Freed::new();
        let stats = Stats::new();
        let mut attempts = 0;
        let got = take_waiting(
            || {
                attempts += 1;
                assert_eq!(attempts, 1, "retried after the deadline");
                freed.gave();
                None
            },
            &freed,
            &stats,
            Duration::ZERO,
        );
        assert_eq!(got, None);
        assert_eq!(stats.timed_out.load(Relaxed), 1);
        assert!(!freed.dry.load(Relaxed));
    }

    /// A give-back that comes while an ask waits wakes it at once.
    #[test]
    fn a_give_back_wakes_a_waiting_ask() {
        let pool = Arc::new(Pool { free: AtomicU32::new(0) });
        let freed = Arc::new(Freed::new());
        let stats = Stats::new();
        let giver = {
            let (pool, freed) = (pool.clone(), freed.clone());
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                pool.give(16, &freed);
            })
        };
        let started = Instant::now();
        let got = take_waiting(|| pool.take(16), &freed, &stats, Duration::from_secs(5));
        giver.join().unwrap();
        assert_eq!(got, Some(0));
        assert!(started.elapsed() < Duration::from_secs(2));
        assert_eq!(stats.got_after_wait.load(Relaxed), 1);
    }
}
