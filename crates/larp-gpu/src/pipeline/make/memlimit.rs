//! PERF/LOWS-1, `LARP_PSO_MEMORY_LIMIT=1` (opt-in, read once): while the workers build
//! pipelines, how many of them may start one follows the PC's free memory. Each driver
//! compile holds some 400-600 MB while it runs (`super::default_workers_for`), and a rebuild
//! after a new build makes tens of thousands of them back to back: with every worker busy
//! and memory short, Windows pages, and one run stalled 2.5 s under that pressure.
//!
//! Free memory is the smaller of the available physical memory (`GlobalMemoryStatusEx`) and
//! the Windows commit headroom up to what the page files can grow to (`super::SystemCommit`,
//! the drawn pipelines' guard reads the same). Sampled at most every [`SAMPLE`] by a worker
//! about to take its next pipeline, outside the queue's lock. The rule ([`tier_after`]):
//! - every worker from [`HALF_RESUME`] (3.5 GiB) free, and below [`HALF_BELOW`] (3 GiB) half
//!   of them (at least two);
//! - two below [`TWO_BELOW`] (1 GiB), back to half from [`TWO_RESUME`] (1.5 GiB);
//!
//! each step back up needs 512 MiB more than the step down, so a reading near a mark does not
//! switch it every sample. One log line at each change. A worker past the limit
//! (by its index) takes only pipelines a draw or dispatch asked for, which would otherwise be
//! made on the asking thread anyway; it never drops one, and every queued pipeline is still
//! made, later. A compile already inside the driver cannot be stopped (I_Lim, see `pace`):
//! the limit acts at the start of the next one.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How many workers may start a pipeline now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Tier {
    All = 0,
    Half = 1,
    Two = 2,
}

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
/// Below this free, half of the workers.
pub(super) const HALF_BELOW: u64 = 3 * GIB;
/// From this free again, all of them.
pub(super) const HALF_RESUME: u64 = 3 * GIB + 512 * MIB;
/// Below this free, two.
pub(super) const TWO_BELOW: u64 = GIB;
/// From this free again, half.
pub(super) const TWO_RESUME: u64 = GIB + 512 * MIB;

/// The most often memory is read.
pub(super) const SAMPLE: Duration = Duration::from_millis(250);

/// The tier after a reading of `free` bytes, given the tier before (the module's text).
pub(super) fn tier_after(before: Tier, free: u64) -> Tier {
    match before {
        Tier::All if free < TWO_BELOW => Tier::Two,
        Tier::All if free < HALF_BELOW => Tier::Half,
        Tier::All => Tier::All,
        Tier::Half if free < TWO_BELOW => Tier::Two,
        Tier::Half if free >= HALF_RESUME => Tier::All,
        Tier::Half => Tier::Half,
        Tier::Two if free >= HALF_RESUME => Tier::All,
        Tier::Two if free >= TWO_RESUME => Tier::Half,
        Tier::Two => Tier::Two,
    }
}

/// How many of `workers` may start a pipeline in `tier`: all; half, at least two; two
/// (never more than there are).
pub(super) fn limit(tier: Tier, workers: usize) -> usize {
    match tier {
        Tier::All => workers,
        Tier::Half => (workers / 2).max(2).min(workers),
        Tier::Two => workers.min(2),
    }
}

/// Whether `LARP_PSO_MEMORY_LIMIT` asks for the limit (one start line when set).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var_os("LARP_PSO_MEMORY_LIMIT");
        let on = super::lows_opt_in("LARP_PSO_MEMORY_LIMIT", raw.as_deref());
        if raw.is_some() {
            tracing::info!(
                on,
                "pipelines (LARP_PSO_MEMORY_LIMIT): workers building at once follow free memory: all from 3.5 GiB, \
                 half below 3 GiB, two below 1 GiB (free = the smaller of free RAM and commit headroom)"
            );
        }
        on
    })
}

/// The tier now ([`Tier`] as a number).
static TIER: AtomicU8 = AtomicU8::new(Tier::All as u8);
/// When memory was last read, in milliseconds since [`epoch`] plus one (0: never).
static SAMPLED_MS: AtomicU64 = AtomicU64::new(0);
/// Serializes the reading and the change of [`TIER`].
static READING: Mutex<()> = Mutex::new(());

fn epoch() -> Instant {
    static AT: OnceLock<Instant> = OnceLock::new();
    *AT.get_or_init(Instant::now)
}

fn tier_now() -> Tier {
    match TIER.load(Relaxed) {
        0 => Tier::All,
        1 => Tier::Half,
        _ => Tier::Two,
    }
}

/// How many of `workers` may start any pipeline now (PIPELINE-SPEED-1's stage lines say it).
pub(super) fn may_start(workers: usize) -> usize {
    limit(tier_now(), workers)
}

/// Whether worker `index` of `workers` running may start any pipeline now (else only asked-for ones).
pub(super) fn admits(index: usize, workers: usize) -> bool {
    index < limit(tier_now(), workers)
}

/// Reads memory if [`SAMPLE`] has passed since the last reading, and moves the tier
/// ([`tier_after`]), saying so when it changes. Called outside the queue's lock.
pub(super) fn refresh_maybe(workers: usize) {
    let now = epoch().elapsed().as_millis() as u64 + 1;
    let last = SAMPLED_MS.load(Relaxed);
    if last != 0 && now.saturating_sub(last) < SAMPLE.as_millis() as u64 {
        return;
    }
    let Ok(_one) = READING.try_lock() else {
        return;
    };
    SAMPLED_MS.store(now, Relaxed);
    let Some((free, ram, headroom)) = free_now() else {
        return;
    };
    let before = tier_now();
    let after = tier_after(before, free);
    if after == before {
        return;
    }
    TIER.store(after as u8, Relaxed);
    tracing::info!(
        building = limit(after, workers),
        workers,
        free_ram_mib = ram >> 20,
        commit_headroom_mib = headroom >> 20,
        "pipelines (LARP_PSO_MEMORY_LIMIT): {} of {workers} workers may start a pipeline ({})",
        limit(after, workers),
        match after {
            Tier::All => "free memory at 3.5 GiB or more",
            Tier::Half => "free memory below 3 GiB",
            Tier::Two => "free memory below 1 GiB",
        }
    );
}

/// Free memory now: the smaller of available RAM and commit headroom, and both.
pub(super) fn free_now() -> Option<(u64, u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: a correctly sized struct.
    let ram = (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.ullAvailPhys)?;
    let headroom = super::SystemCommit::sample().map_or(u64::MAX, |c| c.headroom());
    Some((ram.min(headroom), ram, headroom))
}

// The hold's extra workers (USER 22 Dec: "max out the workers"): a first start's whole set is made
// while the title stands at its menu, by one worker for each logical processor. Those past the count
// installed memory alone lets (`super::hold_base_for`) start a pipeline only while free memory has
// room for one more compile, whatever `LARP_PSO_MEMORY_LIMIT` says.

/// Free memory the extra workers leave alone.
pub(super) const EXTRA_KEEP: u64 = 4 * GIB;
/// What one more compile is taken to need (8 -> 12 workers on 32 GiB: 0.4 GB each, measured).
pub(super) const EXTRA_EACH: u64 = 640 * MIB;

/// How many workers may be building at once, extra ones included, with `busy` of them building
/// when `free` bytes were read: never under `base`.
pub(super) fn hold_limit(base: usize, busy: usize, free: u64) -> usize {
    base.max(busy.saturating_add((free.saturating_sub(EXTRA_KEEP) / EXTRA_EACH) as usize))
}

/// The last [`hold_limit`], and when it was read (milliseconds since [`epoch`] plus one; 0: never).
static EXTRA_LIMIT: AtomicU64 = AtomicU64::new(0);
static EXTRA_READ_MS: AtomicU64 = AtomicU64::new(0);

/// Whether extra worker `index` (from `base` on) may start a pipeline now, `busy` workers building.
/// Memory is read at most every [`SAMPLE`]; called outside the queue's lock.
pub(super) fn extra_admits(index: usize, base: usize, busy: usize) -> bool {
    let now = epoch().elapsed().as_millis() as u64 + 1;
    let last = EXTRA_READ_MS.load(Relaxed);
    if (last == 0 || now.saturating_sub(last) >= SAMPLE.as_millis() as u64)
        && EXTRA_READ_MS.compare_exchange(last, now, Relaxed, Relaxed).is_ok()
    {
        // Not read: no extra worker.
        let limit = free_now().map_or(base, |(free, ..)| hold_limit(base, busy, free));
        EXTRA_LIMIT.store(limit as u64, Relaxed);
    }
    (index as u64) < EXTRA_LIMIT.load(Relaxed)
}
