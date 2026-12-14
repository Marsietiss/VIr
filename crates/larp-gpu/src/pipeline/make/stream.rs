//! PIPELINE-SPEED-1, `LARP_PIPELINE_STREAM=1` (opt-in, read once): graphics pipelines made
//! ahead that no draw of this session has used are let go while the PC's memory is low, and
//! made again in the background before they are needed where that can be foreseen.
//!
//! Why: the keep rules make some 11,000 graphics pipelines resident before the world, of
//! which all listed runs together ever drew about 6,000; each holds driver memory in the
//! process (measured offline, `super::offline`). On a first start that memory met the
//! world's streaming with 0.5 to 1 GB of RAM left, and the PC paged.
//!
//! How, without touching the draw path of a made pipeline: `Pending::made` stays a slot
//! that is set once. With the switch on, a pipeline the keep rules keep before any draw
//! asked for it is put in a second slot, [`super::Pending::held`], under that slot's lock.
//! Its first draw moves it to `made` under the same lock (once a pipeline, a few hundred
//! nanoseconds on the drawing thread; from then on the draw path is the one of today).
//! Only a held pipeline can be let go, so no command list, bound state, memo or raw pointer
//! has ever seen it: nothing reads `held` but the mover, the release and the worker that
//! fills it. A compute pipeline is never held.
//!
//! When: free physical memory under [`Marks::low_mb`] sets the low mark and it is left only
//! over [`Marks::clear_mb`] ([`mark_after`]); never while the title is held at its menu or in
//! the first [`WORLD_GRACE`] of its world; at most [`PER_SECOND`] a second. The reading is
//! this module's own (`GlobalMemoryStatusEx`): the CPU helper's self-test does not move it.
//!
//! Order ([`class_of`]): effect pipelines no listed run ever drew, then the others no listed
//! run drew, then those an earlier run drew that this session has not; in a class the
//! oldest first.
//!
//! The keep rules are not changed: a pipeline they keep while the low mark is set is held
//! like any other and let go in its turn (the youngest of its class last), so the reload
//! knows it and its waits are counted.
//!
//! Back: a pipeline let go stands as one made for its blob and released does today (its
//! first draw asks the workers for it and waits; counted here with its time and key). It is
//! queued again on the workers when a draw first uses a pipeline that precedes it in the
//! first-use order of earlier runs ([`WINDOW`] places), and all of them once the low mark
//! is left. One no listed run ever drew has no place in that order: its first draw under
//! the low mark waits (the risk of this switch).
//!
//! Off: `held` is never filled and nothing here runs but one load where a pipeline is found
//! not made.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Pending;

/// Let go at most this many a second.
pub(super) const PER_SECOND: u64 = 200;
/// Queued again at most this many a second once the low mark is left.
const BACK_PER_SECOND: u64 = 100;
/// No release in the first seconds of the world.
pub(super) const WORLD_GRACE: Duration = Duration::from_secs(20);
/// Places looked ahead in the first-use order at a first use.
pub(super) const WINDOW: usize = 24;
/// The summary line while something happens, at most this often.
const SAY_EVERY: Duration = Duration::from_secs(5);

/// The low mark's two values, in MB of free physical memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Marks {
    pub low_mb: u64,
    pub clear_mb: u64,
}

/// `LARP_PIPELINE_STREAM_LOW_MB` (default 2048) and `LARP_PIPELINE_STREAM_CLEAR_MB` (default
/// the low value and 1536 more; never less than 512 over it).
pub(super) fn marks_of(low: Option<&str>, clear: Option<&str>) -> Marks {
    let number = |v: Option<&str>| v.and_then(|v| v.trim().parse::<u64>().ok());
    let low_mb = number(low).filter(|&mb| mb > 0).unwrap_or(2048);
    let clear_mb = number(clear).unwrap_or(low_mb + 1536).max(low_mb + 512);
    Marks { low_mb, clear_mb }
}

/// The low mark after a reading: set under the low value, left only from the clear value.
pub(super) fn mark_after(low: bool, free_mb: u64, marks: Marks) -> bool {
    if low {
        free_mb < marks.clear_mb
    } else {
        free_mb < marks.low_mb
    }
}

/// Whether a release may happen now: the low mark set, the title not held, and its world
/// older than [`WORLD_GRACE`].
pub(super) fn may_release(low: bool, hold: bool, world_for: Option<Duration>) -> bool {
    low && !hold && world_for.is_some_and(|d| d >= WORLD_GRACE)
}

/// How many may be let go (or queued again) in a look after `since` at `per_second`.
pub(super) fn allowance(since: Duration, per_second: u64) -> u64 {
    (since.as_millis() as u64 * per_second / 1000).min(per_second)
}

/// The release class of a held graphics pipeline, lowest first: 0 an effect pipeline no
/// listed run drew, 1 another no listed run drew, 2 one an earlier run drew.
pub(super) fn class_of(effect: bool, drawn_before: bool) -> u8 {
    match (drawn_before, effect) {
        (false, true) => 0,
        (false, false) => 1,
        (true, _) => 2,
    }
}

/// Whether a held pipeline may be let go at all: never a compute pipeline, and only one
/// whose blob is there to make it from again.
pub(super) fn lets_go(compute: bool, blob: bool) -> bool {
    !compute && blob
}

/// `LARP_PIPELINE_STREAM`, read once.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var_os("LARP_PIPELINE_STREAM");
        let on = super::lows_opt_in("LARP_PIPELINE_STREAM", raw.as_deref());
        if on {
            let m = marks();
            tracing::info!(
                low_mb = m.low_mb,
                clear_mb = m.clear_mb,
                per_second = PER_SECOND,
                world_grace_s = WORLD_GRACE.as_secs(),
                "pipelines (LARP_PIPELINE_STREAM): graphics pipelines made ahead that no draw of this session used \
                 are let go while free memory is under low_mb, and made again in the background"
            );
        }
        on
    })
}

fn marks() -> Marks {
    static MARKS: OnceLock<Marks> = OnceLock::new();
    *MARKS.get_or_init(|| {
        marks_of(
            std::env::var("LARP_PIPELINE_STREAM_LOW_MB").ok().as_deref(),
            std::env::var("LARP_PIPELINE_STREAM_CLEAR_MB")
                .ok()
                .as_deref(),
        )
    })
}

/// Free physical memory, in MB.
fn free_mb() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: a structure of the size given.
    unsafe {
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        GlobalMemoryStatusEx(&mut m);
        m.ullAvailPhys >> 20
    }
}

/// The process's private bytes.
fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a counters structure of the size given, of this process.
    unsafe {
        let mut p: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        p.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            (&raw mut p).cast::<PROCESS_MEMORY_COUNTERS>(),
            p.cb,
        );
        p.PrivateUsage as u64
    }
}

/// Held pipelines in the order they were made (the oldest first), by class.
static HELD: Mutex<[Vec<Arc<Pending>>; 3]> = Mutex::new([Vec::new(), Vec::new(), Vec::new()]);
/// Pipelines let go and not made again yet, by key.
static GONE: Mutex<Option<HashMap<String, Arc<Pending>>>> = Mutex::new(None);
/// How many are in [`GONE`] (read at every first use: 0 ends the look at once).
static GONE_NOW: AtomicU64 = AtomicU64::new(0);

static LOW: AtomicBool = AtomicBool::new(false);
static HELD_EVER: AtomicU64 = AtomicU64::new(0);
static MOVED: AtomicU64 = AtomicU64::new(0);
static LET_GO: AtomicU64 = AtomicU64::new(0);
static REGAINED_KB: AtomicU64 = AtomicU64::new(0);
static GREW_KB: AtomicU64 = AtomicU64::new(0);
static BACK_AHEAD: AtomicU64 = AtomicU64::new(0);
static BACK_QUEUED: AtomicU64 = AtomicU64::new(0);
static WAITED: AtomicU64 = AtomicU64::new(0);
static WAITED_US: AtomicU64 = AtomicU64::new(0);
/// Of [`WAITED`], the waits for a pipeline no listed run ever drew: it has no place in the
/// first-use order, so no first use could have brought it back in time (the accepted limit).
static WAITED_NO_LIST: AtomicU64 = AtomicU64::new(0);
static WAITED_NO_LIST_US: AtomicU64 = AtomicU64::new(0);

/// A worker put `p` in its held slot (`class` from [`class_of`]); `again` when it had been
/// let go before: it is back ahead of its first draw. With `candidate` it can be let go
/// (again); one brought back for a foreseen draw is not.
pub(super) fn held(p: &Arc<Pending>, class: u8, again: bool, candidate: bool) {
    if candidate {
        HELD.lock().unwrap_or_else(|e| e.into_inner())[usize::from(class.min(2))].push(p.clone());
    }
    HELD_EVER.fetch_add(1, Relaxed);
    if again {
        BACK_AHEAD.fetch_add(1, Relaxed);
        forget_gone(p.key());
    }
}

/// A draw moved a held pipeline to its made slot.
pub(super) fn moved() {
    MOVED.fetch_add(1, Relaxed);
}

fn forget_gone(key: &str) {
    let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
    if gone.as_mut().is_some_and(|gone| gone.remove(key).is_some()) {
        GONE_NOW.fetch_sub(1, Relaxed);
    }
}

/// A draw waited `waited` for a pipeline this switch had let go. `made`: it got it in that
/// wait; else the draw was dropped for the frame's budget and asks again at the next frame
/// (`first`: this is its first ask since the pipeline went). A pipeline counts as one wait;
/// the time of every ask is added.
pub(super) fn waited(key: &str, waited: Duration, made: bool, first: bool) {
    let us = waited.as_micros() as u64;
    let foreseeable = super::first_use_order().at.contains_key(key);
    WAITED_US.fetch_add(us, Relaxed);
    if !foreseeable {
        WAITED_NO_LIST_US.fetch_add(us, Relaxed);
    }
    if first {
        WAITED.fetch_add(1, Relaxed);
        if !foreseeable {
            WAITED_NO_LIST.fetch_add(1, Relaxed);
        }
        forget_gone(key);
    }
    if !(first || made) {
        return;
    }
    tracing::info!(
        ms = format_args!("{:.1}", waited.as_secs_f64() * 1000.0),
        made,
        in_the_first_use_order = foreseeable,
        pipeline = key,
        "pipelines (LARP_PIPELINE_STREAM): a draw waited for a pipeline that was let go{}",
        if made {
            ""
        } else {
            " (dropped for the frame's budget; it asks again)"
        }
    );
}

/// A draw first used `key`: pipelines let go that follow it in the first-use order of
/// earlier runs are queued on the workers. Nothing is let go: one load.
pub(super) fn first_use(key: &str) {
    if GONE_NOW.load(Relaxed) == 0 {
        return;
    }
    let order = super::first_use_order();
    let Some(&at) = order.at.get(key) else { return };
    let again: Vec<Arc<Pending>> = {
        let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(gone) = gone.as_mut() else { return };
        order
            .keys
            .iter()
            .skip(at as usize + 1)
            .take(WINDOW)
            .filter_map(|next| gone.remove(next))
            .collect()
    };
    for p in &again {
        GONE_NOW.fetch_sub(1, Relaxed);
        if p.queue_again(true) {
            BACK_QUEUED.fetch_add(1, Relaxed);
        }
    }
}

struct State {
    last: Instant,
    world_since: Option<Instant>,
    said: Instant,
    said_counts: [u64; 4],
    /// The low episode's "nothing to let go" line was said.
    nothing_said: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Called by the progress thread at each of its looks (every 250 ms). Off: nothing.
pub(super) fn tick(hold: bool, world: bool) {
    if !on() {
        return;
    }
    // Read here, on the progress thread, before a draw needs it.
    let _ = super::first_use_order();
    let now = Instant::now();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_with(|| State {
        last: now,
        world_since: None,
        said: now,
        said_counts: [0; 4],
        nothing_said: false,
    });
    let since = now - state.last;
    state.last = now;
    if world && state.world_since.is_none() {
        state.world_since = Some(now);
    }
    let free_mb = free_mb();
    let marks = marks();
    let was = LOW.load(Relaxed);
    let low = mark_after(was, free_mb, marks);
    if low != was {
        LOW.store(low, Relaxed);
        state.nothing_said = false;
        tracing::info!(
            free_mb,
            low_mb = marks.low_mb,
            clear_mb = marks.clear_mb,
            held_now = held_now(),
            let_go_and_not_back = GONE_NOW.load(Relaxed),
            "pipelines (LARP_PIPELINE_STREAM): the low mark is {}",
            if low {
                "set: unused pipelines are let go"
            } else {
                "left: those let go are queued again"
            }
        );
    }
    if may_release(low, hold, state.world_since.map(|at| now - at)) {
        let most = allowance(since, PER_SECOND);
        // What the process really got back, read right around the release: the driver may
        // keep some of what it held for a pipeline.
        let before = private_bytes();
        let n = release(most);
        let after = private_bytes();
        if n > 0 {
            if after <= before {
                REGAINED_KB.fetch_add((before - after) >> 10, Relaxed);
            } else {
                GREW_KB.fetch_add((after - before) >> 10, Relaxed);
            }
        } else if most > 0 && !state.nothing_said {
            state.nothing_said = true;
            tracing::info!(
                free_mb,
                held_ever = HELD_EVER.load(Relaxed),
                moved_by_draws = MOVED.load(Relaxed),
                let_go = LET_GO.load(Relaxed),
                "pipelines (LARP_PIPELINE_STREAM): memory is low and no pipeline is left to let go (every \
                 held one was drawn, is let go already, or has no blob to come back from)"
            );
        }
    } else if !low && !hold && GONE_NOW.load(Relaxed) > 0 {
        back(allowance(since, BACK_PER_SECOND));
    }
    let counts = [
        LET_GO.load(Relaxed),
        BACK_AHEAD.load(Relaxed),
        BACK_QUEUED.load(Relaxed),
        WAITED.load(Relaxed),
    ];
    if counts != state.said_counts && now - state.said >= SAY_EVERY {
        state.said = now;
        state.said_counts = counts;
        tracing::info!(
            let_go = counts[0],
            regained_mb = REGAINED_KB.load(Relaxed) >> 10,
            private_grew_meanwhile_mb = GREW_KB.load(Relaxed) >> 10,
            made_again_ahead = counts[1],
            queued_again = counts[2],
            draws_waited = counts[3],
            draws_waited_ms = format_args!("{:.1}", WAITED_US.load(Relaxed) as f64 / 1000.0),
            of_them_no_list_knows = WAITED_NO_LIST.load(Relaxed),
            of_them_no_list_knows_ms =
                format_args!("{:.1}", WAITED_NO_LIST_US.load(Relaxed) as f64 / 1000.0),
            let_go_and_not_back = GONE_NOW.load(Relaxed),
            held_now = held_now(),
            moved_by_draws = MOVED.load(Relaxed),
            free_mb,
            low,
            "pipelines (LARP_PIPELINE_STREAM): let go and back (regained_mb is the process's private memory \
             measured around each release)"
        );
    }
}

fn held_now() -> usize {
    HELD.lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(Vec::len)
        .sum()
}

/// Lets go at most `most` held pipelines, by class and age. How many it did.
fn release(most: u64) -> u64 {
    let mut done = 0;
    let mut gone_new = Vec::new();
    {
        let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        for class in held.iter_mut() {
            let mut kept = Vec::new();
            for p in class.drain(..) {
                // One a draw moved meanwhile leaves the list; one past the allowance stays.
                if p.is_made() {
                    continue;
                }
                if done >= most {
                    kept.push(p);
                } else if p.let_go() {
                    done += 1;
                    gone_new.push(p);
                }
            }
            *class = kept;
        }
    }
    if !gone_new.is_empty() {
        let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
        let gone = gone.get_or_insert_with(HashMap::new);
        for p in gone_new {
            if gone.insert(p.key().to_owned(), p).is_none() {
                GONE_NOW.fetch_add(1, Relaxed);
            }
        }
    }
    LET_GO.fetch_add(done, Relaxed);
    done
}

/// Queues at most `most` of those let go on the workers again.
fn back(most: u64) {
    let again: Vec<Arc<Pending>> = {
        let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(gone) = gone.as_mut() else { return };
        let keys: Vec<String> = gone.keys().take(most as usize).cloned().collect();
        keys.iter().filter_map(|key| gone.remove(key)).collect()
    };
    for p in &again {
        GONE_NOW.fetch_sub(1, Relaxed);
        if p.queue_again(false) {
            BACK_QUEUED.fetch_add(1, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_marks_have_a_gap() {
        assert_eq!(
            marks_of(None, None),
            Marks {
                low_mb: 2048,
                clear_mb: 3584
            }
        );
        assert_eq!(
            marks_of(Some("1000"), None),
            Marks {
                low_mb: 1000,
                clear_mb: 2536
            }
        );
        // A clear value under the low one, or too near it, is raised to 512 over it.
        assert_eq!(
            marks_of(Some("1000"), Some("900")),
            Marks {
                low_mb: 1000,
                clear_mb: 1512
            }
        );
        assert_eq!(
            marks_of(Some("0"), Some("x")),
            Marks {
                low_mb: 2048,
                clear_mb: 3584
            }
        );
    }

    /// Set under the low value, left only from the clear value; must fail: a reading between
    /// the two changes nothing either way.
    #[test]
    fn the_low_mark_is_set_low_and_left_only_over_the_clear_value() {
        let m = Marks {
            low_mb: 2048,
            clear_mb: 3584,
        };
        assert!(!mark_after(false, 2048, m));
        assert!(mark_after(false, 2047, m));
        assert!(mark_after(true, 3000, m), "between the values: still low");
        assert!(
            !mark_after(false, 3000, m),
            "between the values: still not low"
        );
        assert!(mark_after(true, 3583, m));
        assert!(!mark_after(true, 3584, m));
    }

    /// Never while the title is held, before its world, or in the world's first seconds; and
    /// not without the low mark.
    #[test]
    fn no_release_in_the_hold_or_the_worlds_first_seconds() {
        let old = Some(WORLD_GRACE);
        assert!(may_release(true, false, old));
        assert!(!may_release(false, false, old), "memory is not low");
        assert!(!may_release(true, true, old), "the title is held");
        assert!(!may_release(true, false, None), "no world yet");
        assert!(
            !may_release(true, false, Some(WORLD_GRACE - Duration::from_millis(1))),
            "the world's first seconds"
        );
    }

    #[test]
    fn releases_are_bounded_a_second() {
        assert_eq!(
            allowance(Duration::from_millis(250), PER_SECOND),
            PER_SECOND / 4
        );
        assert_eq!(
            allowance(Duration::from_secs(60), PER_SECOND),
            PER_SECOND,
            "a long gap gives one second's worth"
        );
        assert_eq!(allowance(Duration::ZERO, PER_SECOND), 0);
    }

    /// Effect pipelines no listed run drew first, then the others never drawn, then those an
    /// earlier run drew.
    #[test]
    fn the_order_is_undrawn_effects_then_undrawn_then_drawn_before() {
        assert_eq!(class_of(true, false), 0);
        assert_eq!(class_of(false, false), 1);
        assert_eq!(class_of(false, true), 2);
        assert_eq!(
            class_of(true, true),
            2,
            "an effect pipeline an earlier run drew is not let go first"
        );
    }

    /// Never a compute pipeline, and none without its blob.
    #[test]
    fn compute_pipelines_and_those_without_a_blob_are_never_let_go() {
        assert!(lets_go(false, true));
        assert!(!lets_go(true, true), "a compute pipeline");
        assert!(!lets_go(false, false), "no blob to make it from again");
    }

    /// Off: the progress thread's look does nothing (no state, no release, no low mark).
    #[test]
    fn unset_the_look_does_nothing() {
        if std::env::var_os("LARP_PIPELINE_STREAM").is_some() {
            return;
        }
        assert!(!on());
        tick(false, true);
        assert!(STATE.lock().unwrap_or_else(|e| e.into_inner()).is_none());
        assert!(!LOW.load(Relaxed));
        assert_eq!(LET_GO.load(Relaxed), 0);
    }
}
