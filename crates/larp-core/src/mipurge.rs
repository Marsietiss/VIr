//! MEMORY-1, `LARP_MI_PURGE` (opt-in, read once): mimalloc's free pages given back from the
//! threads that hold them, not only from the one that counts.
//!
//! Why: mimalloc (v3) keeps the empty and partly used pages of a thread's heap with that
//! thread; `mi_collect` collects the CALLING thread's heap (and the arenas' due purges). The
//! only caller so far is the count's thread (`LARP_RAM=trim`, every 5 s), so the pipeline
//! workers', DirectStorage workers' and title threads' freed pages wait for their own
//! thread's occasional generic collect: mem1-diag2 counted 1,920 MB committed in mimalloc
//! outside any live block (676 MB of it resident) at 30.7 GB private.
//!
//! What it does: [`tick`] on such a thread (after a pipeline job, a DirectStorage job, a title
//! `XMemFree`) runs `mi_collect(true)` there at most every [`EVERY`]; [`sweep`] (the hold's
//! end) makes every ticking thread collect at its next tick, and collects its own thread now.
//! A number instead of `1` also sets mimalloc's `purge_delay` to that many ms and the arenas'
//! purge multiplier to 1 (larp-more-better v0.6.1 1ba3715 sets 10 ms on small-RAM hosts,
//! GPL-3.0-or-later; its post-warmup `mi_collect` is the idea [`sweep`] widens).
//!
//! `LARP_MI_COLLECT=<seconds>` revisits idle workers for cross-thread frees after warmup
//! and commits regular mimalloc pages on demand in 64 KiB slices. The switches work
//! independently. No foreign thread's heap is traversed.
//!
//! Off (unset, `0`, `off`): [`tick`] is one relaxed load; nothing is collected or set. The
//! binary hands the allocator's entries in ([`install`]); without them (tests, other
//! binaries) nothing is called either.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The least time between two collects of one thread.
pub const EVERY: Duration = Duration::from_secs(2);

/// mimalloc v3's `mi_option_purge_delay` and `mi_option_arena_purge_mult` (`mimalloc.h`).
pub const OPTION_PURGE_DELAY: i32 = 15;
pub const OPTION_ARENA_PURGE_MULT: i32 = 24;

// mi_option_page_commit_on_demand in libmimalloc-sys 0.1.49, v3/mimalloc.h.
const OPTION_PAGE_COMMIT_ON_DEMAND: i32 = 40;
static INTERVAL: OnceLock<Duration> = OnceLock::new();
static ON: AtomicBool = AtomicBool::new(false);
static EPOCH: AtomicU64 = AtomicU64::new(0);
static COLLECTS: AtomicU64 = AtomicU64::new(0);
/// Control port `mi_collect off`: the LARP_MI_COLLECT idle collects pause (LARP_MI_PURGE ticks stay), for rotation benches.
static COLLECT_PAUSED: AtomicBool = AtomicBool::new(false);

/// Live switch for rotation benches; returns whether collects were running before.
pub fn set_collect_live(on: bool) -> Result<bool, String> {
    if interval().is_none() {
        return Err("mi_collect: launch with LARP_MI_COLLECT=<s> first".into());
    }
    Ok(!COLLECT_PAUSED.swap(!on, Relaxed))
}
static COLLECT: OnceLock<fn(bool)> = OnceLock::new();
static OPTION_SET: OnceLock<fn(i32, i64)> = OnceLock::new();
/// The purge delay of the launch and the one in force, in ms.
static DELAY_LAUNCH: AtomicI64 = AtomicI64::new(0);
static DELAY_NOW: AtomicI64 = AtomicI64::new(0);
/// `LARP_MI_SOFT=1` (off by default) or control port `mi_force off`: the collects stop forcing, so freed pages wait out the purge
/// delay (a forced collect gives every free page back at once, whatever the delay).
static SOFT: AtomicBool = AtomicBool::new(false);

/// What `mi_purge_ms` asks: 2..=60000 ms, or 0 for the launch's value.
pub fn delay_of(value: &str, launch: i64) -> Result<i64, String> {
    match value.trim().parse::<i64>() {
        Ok(0) => Ok(launch),
        Ok(ms @ 2..=60_000) => Ok(ms),
        _ => Err("mi_purge_ms: 2..=60000, or 0 for the launch value".into()),
    }
}

/// Live switch for rotation benches: mimalloc reads the option at each free it schedules.
/// Returns the delay before and the one now.
pub fn set_delay_live(value: &str) -> Result<(i64, i64), String> {
    let launch = DELAY_LAUNCH.load(Relaxed);
    let set = OPTION_SET.get().filter(|_| launch > 0).ok_or("mi_purge_ms: launch with LARP_MI_PURGE=<ms> first")?;
    let ms = delay_of(value, launch)?;
    set(OPTION_PURGE_DELAY, ms);
    Ok((DELAY_NOW.swap(ms, Relaxed), ms))
}

/// Live switch for rotation benches; returns whether collects were forcing before.
pub fn set_force_live(on: bool) -> Result<bool, String> {
    if COLLECT.get().is_none() {
        return Err("mi_force: launch with LARP_MI_PURGE or LARP_MI_COLLECT first".into());
    }
    Ok(!SOFT.swap(!on, Relaxed))
}

/// Whether `LARP_MI_SOFT` asks for collects that do not force (needs `LARP_MI_PURGE`).
fn soft_of(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

/// Whether a collect asked with `force` forces.
fn forces(force: bool, soft: bool) -> bool {
    force && !soft
}

thread_local! {
    static LAST: Cell<Option<Instant>> = const { Cell::new(None) };
    static SEEN: Cell<u64> = const { Cell::new(0) };
}

/// What the value asks: unset is [`DEFAULT_PURGE_MS`] (the code's default since 21 Dec, pc5-r71mi /
/// r73up: page faults 183k -> 67k a second, p99 no worse); `None` off (empty, `0`, `off`, not
/// understood); `Some(None)` per-thread collects only (`1`, `on`); `Some(Some(ms))` and the purge
/// delay set (a number of 2 or more; `1` is the switch).
pub fn mode_of(value: Option<&str>) -> Option<Option<i64>> {
    match value.map(str::trim) {
        None => Some(Some(DEFAULT_PURGE_MS)),
        Some("" | "0" | "off") => None,
        Some("1" | "on") => Some(None),
        Some(n) => n.parse::<i64>().ok().filter(|&ms| ms >= 2).map(Some),
    }
}

/// The purge delay with `LARP_MI_PURGE` unset, in ms.
pub const DEFAULT_PURGE_MS: i64 = 1000;

pub fn interval_of(value: Option<&str>) -> Option<Duration> {
    let seconds = value?.trim().parse::<u32>().ok()?;
    (seconds > 0).then(|| Duration::from_secs(seconds.into()))
}

/// Re-arm after an idle collection so frees arriving later get drained too.
pub fn interval() -> Option<Duration> {
    INTERVAL.get().copied()
}

/// The binary's allocator entries: `collect` is `mi_collect`, `option_set` is
/// `mi_option_set`. With both switches off, no callbacks or options are set.
pub fn install(collect: fn(bool), option_set: fn(i32, i64)) {
    if let Some(period) = interval_of(std::env::var("LARP_MI_COLLECT").ok().as_deref()) {
        let _ = COLLECT.set(collect);
        option_set(OPTION_PAGE_COMMIT_ON_DEMAND, 1);
        let _ = INTERVAL.set(period);
        tracing::info!(seconds = period.as_secs(), "LARP_MI_COLLECT enabled, commit pages on demand");
    }
    let raw = std::env::var("LARP_MI_PURGE").ok();
    let Some(delay) = mode_of(raw.as_deref()) else {
        if raw.is_some() {
            tracing::info!("mimalloc purge (LARP_MI_PURGE): off");
        }
        return;
    };
    let _ = COLLECT.set(collect);
    if let Some(ms) = delay {
        option_set(OPTION_PURGE_DELAY, ms);
        option_set(OPTION_ARENA_PURGE_MULT, 1);
        let _ = OPTION_SET.set(option_set);
        DELAY_LAUNCH.store(ms, Relaxed);
        DELAY_NOW.store(ms, Relaxed);
    }
    let soft = soft_of(std::env::var("LARP_MI_SOFT").ok().as_deref());
    SOFT.store(soft, Relaxed);
    ON.store(true, Relaxed);
    tracing::info!(
        purge_delay_ms = delay,
        soft,
        every_ms = EVERY.as_millis() as u64,
        "mimalloc purge (LARP_MI_PURGE): pipeline, DirectStorage and title threads collect their own heap; a sweep at the hold's end"
    );
}

pub fn on() -> bool {
    ON.load(Relaxed)
}

/// Whether a thread that last collected at `last` (and saw sweep `seen` of `epoch`) collects
/// at `now`.
pub fn due(last: Option<Instant>, now: Instant, seen: u64, epoch: u64) -> bool {
    seen != epoch || last.is_none_or(|t| now.duration_since(t) >= EVERY)
}

/// On a thread that frees our heap's blocks: collects its heap when due; `force` as
/// `mi_collect`'s (workers: true; title threads, which may be drawing: false, the lighter
/// collect). Off: one load.
pub fn tick(force: bool) {
    if !on() {
        return;
    }
    let now = Instant::now();
    let epoch = EPOCH.load(Relaxed);
    if !due(LAST.get(), now, SEEN.get(), epoch) {
        return;
    }
    LAST.set(Some(now));
    SEEN.set(epoch);
    collect_here(force);
}

/// Every ticking thread collects at its next tick; this one now. Off: nothing.
pub fn sweep(why: &str) {
    if !on() {
        return;
    }
    EPOCH.fetch_add(1, Relaxed);
    collect_here(true);
    tracing::info!(why, collects = COLLECTS.load(Relaxed), "mimalloc purge (LARP_MI_PURGE): sweep");
}

/// A deadline survives spurious notifications. Only the new switch repeats.
pub struct Idle(Option<(Instant, Duration)>);

impl Idle {
    pub fn pipeline() -> Self {
        let delay = match (on(), interval()) {
            (true, period) => Some(period.unwrap_or(EVERY).min(EVERY)),
            (false, period) => period,
        };
        Self(delay.map(|d| (Instant::now(), d)))
    }

    pub fn remaining(&self) -> Option<Duration> {
        self.0.map(|(since, delay)| delay.saturating_sub(since.elapsed()))
    }

    pub fn collect(&mut self) {
        idle_collect();
        self.0 = interval().map(|d| (Instant::now(), d));
    }
}

/// Run outside the work queue lock. The old purge switch alone fires just once.
pub fn idle_collect() {
    if interval().is_some() && !COLLECT_PAUSED.load(Relaxed) {
        collect_here(true);
    } else {
        tick(true);
    }
}

fn collect_here(force: bool) {
    if let Some(f) = COLLECT.get() {
        f(forces(force, SOFT.load(Relaxed)));
        COLLECTS.fetch_add(1, Relaxed);
    }
}

/// Collects done so far.
pub fn collects() -> u64 {
    COLLECTS.load(Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn periodic_collection_is_opt_in() {
        for value in [None, Some(""), Some("0"), Some("off"), Some("-1"), Some("x")] {
            assert_eq!(interval_of(value), None);
        }
        assert_eq!(interval_of(Some(" 5 ")), Some(Duration::from_secs(5)));
        assert_eq!(interval_of(Some("1")), Some(Duration::from_secs(1)));
    }

    #[test]
    fn values() {
        assert_eq!(mode_of(None), Some(Some(DEFAULT_PURGE_MS)), "unset: the default since 21 Dec");
        assert_eq!(mode_of(Some("0")), None);
        assert_eq!(mode_of(Some("off")), None);
        assert_eq!(mode_of(Some("x")), None);
        assert_eq!(mode_of(Some("1")), Some(None));
        assert_eq!(mode_of(Some("on")), Some(None));
        assert_eq!(mode_of(Some("10")), Some(Some(10)));
    }

    #[test]
    fn live_delay_and_force() {
        assert_eq!(delay_of("0", 10), Ok(10));
        assert_eq!(delay_of(" 1000 ", 10), Ok(1000));
        for bad in ["1", "-1", "60001", "x", ""] {
            assert!(delay_of(bad, 10).is_err());
        }
        // Not installed in tests: both refuse rather than pretend.
        assert!(set_delay_live("1000").is_err());
        assert!(set_force_live(false).is_err());
        for (value, soft) in [(None, false), (Some(""), false), (Some("0"), false), (Some("1"), true), (Some(" on "), true)] {
            assert_eq!(soft_of(value), soft);
        }
        assert!(forces(true, false));
        assert!(!forces(true, true));
        assert!(!forces(false, false));
    }

    #[test]
    fn due_rate_limits_and_a_sweep_overrides() {
        let t = Instant::now();
        assert!(due(None, t, 0, 0));
        assert!(!due(Some(t), t + Duration::from_millis(500), 0, 0));
        assert!(due(Some(t), t + EVERY, 0, 0));
        // A sweep since: due at once.
        assert!(due(Some(t), t + Duration::from_millis(1), 0, 1));
    }

    #[test]
    fn off_tick_calls_nothing() {
        // Not installed in tests: on() is false and nothing is collected.
        tick(true);
        idle_collect();
        assert_eq!(Idle::pipeline().remaining(), None);
        sweep("test");
        assert_eq!(collects(), 0);
    }
}
