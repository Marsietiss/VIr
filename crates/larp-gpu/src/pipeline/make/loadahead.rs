//! WARMFIRST part 2, `LARP_LOAD_AHEAD` (on unless `0`, read once; off by default before
//! FIRSTDRAW-1, 22 Dec): a graphics pipeline that
//! is not made (made for its blob at the menu and released, as the keep rules leave most of them)
//! is queued on the pipeline workers when the title's list sets it, ahead of the draw that asks
//! for it, and when a draw first asks for a pipeline that precedes it in the first-use order of
//! earlier runs. The draw then finds it made instead of loading it itself.
//!
//! Why: a tester's first start of 0.6.0 (RTX 4070 SUPER, 21 Dec): after every known pipeline was
//! made, draws in play still had 1,166 made on request (wait 6.4 to 12.6 ms a pipeline on
//! average: the driver's load of a kept blob, not a compile), 769 of them in 78 hitch lines,
//! 6.06 s in all, one frame of 1,451 ms with 385 of them one after the other on the translating
//! thread. With `LARP_DEFER_LISTS` (the default) the title's thread only writes a list's calls
//! down and threads of ours translate them later: the set is seen at the title's call, the draw's
//! ask only at the translation. Queued at the call, the loads run on the workers side by side
//! while the list is still being recorded and translated.
//!
//! The picture: unchanged. A draw still waits for a pipeline not made (`super::ready`); this only
//! starts the same making earlier, from the same blob, on a worker. One queued here is kept once
//! made, as one the CPU helper made ahead (`Pending::ahead`, under the commit guard): it is about
//! to be drawn, and its draw would keep it anyway. Never while the title is held at its menu,
//! never a compute pipeline, nor one queued, being made or made, nor without workers, nor while
//! memory reads low (counted).
//!
//! FIRSTDRAW-1 (22 Dec):
//! - One a list just set is queued and kept while memory reads low too (`Pending::set_now`): its
//!   draw follows and would make it all the same, on the thread that translates the list. On a PC
//!   with little memory every such pipeline waited there, one after the other.
//! - `LARP_CREATE_AHEAD` (on unless `0`): one the title creates in play that was made for its blob
//!   and let go is queued at its creation. In the cold start of 0.6.2 536 of 1,019 pipelines waited
//!   for were created after the menu, 19 ms to 168 s before their first draw. Only after the
//!   render phases are built: the world's load before that creates some 23,500 at once, 7 GB of
//!   them if kept (those of them known to be drawn are kept already, `shipped`).
//! - These and those from the first-use order are guesses, and stay once made: only while the
//!   budget of resident pipelines has room (`admit`, to which each is charged), and past it at most
//!   [`guessed_most`] a run, the two together (FIRSTDRAW-2, REVIEW-111 B: the order had no end).
//! - `LARP_CREATE_HOLD_MS=<n>` (off unless set): the title's creation of one queued so returns
//!   once it is made, or after `n` ms. If nothing of the frame waits for the creating thread, the
//!   title goes on showing what it has (a lower level of detail) until the object is ready. Never
//!   on a thread seen recording lists, submitting, presenting or waiting for the frame's events
//!   (`crate::titlethread`). Its counts say whether frames went on meanwhile. All holds together are
//!   bounded too (FIRSTDRAW-2, `super::holdbound`: threads at once, time a second, a stuck frame).
//!
//! Line every 15 s while it acts (`pipelines (LARP_LOAD_AHEAD)`): those queued at the title's set
//! and from the first-use order, those found made at a draw's first ask, and those a draw still
//! waited for (count, ms, longest). PIPE-WAIT-1's line (`firstdraw`) still counts every wait.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Pending;
use super::holdbound::{Bound, Bounds, STUCK};

/// Places looked ahead in the first-use order of earlier runs at a draw's first ask.
const WINDOW: usize = 32;
/// The line at most this often.
const SAY_EVERY: Duration = Duration::from_secs(15);

/// `LARP_LOAD_AHEAD`, `LARP_CREATE_AHEAD`: on unless `0`, `off`, `false` or `no`.
fn parse(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// `LARP_CREATE_AHEAD` (with `LARP_LOAD_AHEAD`).
fn create_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && parse(std::env::var("LARP_CREATE_AHEAD").ok().as_deref()))
}

/// The most queued on a guess in a run once the budget is spent (or with none), some 300 KB of the
/// driver's memory each: 600 MB, on a PC with less than 24 GB of memory (`super::shipped`'s bound)
/// 150.
fn guessed_most(ram_gib: Option<u64>) -> u64 {
    if ram_gib.is_some_and(|g| g >= 24) { 2048 } else { 512 }
}

/// Whether one more may be queued on a guess: the budget has `room`, or fewer than `most` were
/// queued past it.
fn guess_allowed(room: bool, past_budget: u64, most: u64) -> bool {
    room || past_budget < most
}

/// `LARP_CREATE_HOLD_MS`: the longest a creation is held, 1 to 1000 ms; `None` (off) otherwise.
fn hold_of(value: Option<&str>) -> Option<Duration> {
    let ms = value?.trim().parse::<u64>().ok()?;
    (1..=1000).contains(&ms).then(|| Duration::from_millis(ms))
}

fn hold_most() -> Option<Duration> {
    static MOST: OnceLock<Option<Duration>> = OnceLock::new();
    *MOST.get_or_init(|| {
        let most = hold_of(std::env::var("LARP_CREATE_HOLD_MS").ok().as_deref());
        if let Some(most) = most {
            tracing::info!(
                most_ms = most.as_millis() as u64,
                "pipelines (LARP_CREATE_HOLD_MS): the title's creation of a pipeline in play returns once it is made, \
                 not on a thread that does the frame's work"
            );
        }
        most
    })
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("LARP_LOAD_AHEAD").ok().as_deref());
        if on {
            tracing::info!(
                "pipelines (LARP_LOAD_AHEAD, WARMFIRST): a graphics pipeline not made is queued on the workers when the \
                 title's list sets it, when the title creates it in play (LARP_CREATE_AHEAD) and when a draw first asks \
                 for one before it in the first-use order of earlier runs; \
                 a draw still waits for one not made (no picture change)"
            );
        }
        on
    })
}

/// Why one was not queued ahead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refused {
    Holding,
    Compute,
    Made,
    Queued,
    LeftOut,
    NoWorkers,
    MemoryLow,
}

/// The decision before a pipeline is queued ahead, pure so it is testable: `None` = queue it.
fn refusal(holding: bool, compute: bool, made: bool, state: u8, left_out: bool, workers: bool, memory_low: bool) -> Option<Refused> {
    if holding {
        Some(Refused::Holding)
    } else if compute {
        Some(Refused::Compute)
    } else if made {
        Some(Refused::Made)
    } else if state != super::NOT_QUEUED {
        Some(Refused::Queued)
    } else if left_out {
        Some(Refused::LeftOut)
    } else if !workers {
        Some(Refused::NoWorkers)
    } else if memory_low {
        Some(Refused::MemoryLow)
    } else {
        None
    }
}

struct Counts {
    at_set: AtomicU64,
    from_order: AtomicU64,
    /// Queued at the title's creation in play.
    at_creation: AtomicU64,
    /// Guesses queued with the budget spent, and those left out past [`guessed_most`].
    past_budget: AtomicU64,
    past_most: AtomicU64,
    /// Queued at a list's set while memory read low.
    set_low: AtomicU64,
    refused_low: AtomicU64,
    /// Queued ahead, then asked for by a draw: how many, and of them found made.
    asked: AtomicU64,
    found_made: AtomicU64,
    /// Queued ahead and still waited for by a draw: how many, ns, longest ns.
    waited: AtomicU64,
    waited_ns: AtomicU64,
    waited_longest_ns: AtomicU64,
}

static COUNTS: Counts = Counts {
    at_set: AtomicU64::new(0),
    from_order: AtomicU64::new(0),
    at_creation: AtomicU64::new(0),
    past_budget: AtomicU64::new(0),
    past_most: AtomicU64::new(0),
    set_low: AtomicU64::new(0),
    refused_low: AtomicU64::new(0),
    asked: AtomicU64::new(0),
    found_made: AtomicU64::new(0),
    waited: AtomicU64::new(0),
    waited_ns: AtomicU64::new(0),
    waited_longest_ns: AtomicU64::new(0),
};

/// `LARP_CREATE_HOLD_MS`: creations held, those of a thread with the frame's work (not held),
/// those a bound left out or let go early, held ones not made in time, their time, and of those
/// held over [`LONG_HOLD`] how many there were and in how many of them the title came to no new
/// frame. And what a hold can win at all: the draws' and dispatches' waits in play, those of them
/// for a pipeline the title created in play ([`in_reach`]), their time.
struct Holds {
    held: AtomicU64,
    frame_thread: AtomicU64,
    left_out: AtomicU64,
    let_go: AtomicU64,
    late: AtomicU64,
    ns: AtomicU64,
    longest_ns: AtomicU64,
    long: AtomicU64,
    long_no_frame: AtomicU64,
    waits: AtomicU64,
    in_reach: AtomicU64,
    in_reach_ns: AtomicU64,
    /// The first creation in play (`super::pace::now_ns`); 0: none yet.
    play_from: AtomicU64,
}

static HOLDS: Holds = Holds {
    held: AtomicU64::new(0),
    frame_thread: AtomicU64::new(0),
    left_out: AtomicU64::new(0),
    let_go: AtomicU64::new(0),
    late: AtomicU64::new(0),
    ns: AtomicU64::new(0),
    longest_ns: AtomicU64::new(0),
    long: AtomicU64::new(0),
    long_no_frame: AtomicU64::new(0),
    waits: AtomicU64::new(0),
    in_reach: AtomicU64::new(0),
    in_reach_ns: AtomicU64::new(0),
    play_from: AtomicU64::new(0),
};

/// Whether a hold at its creation could have shortened a wait that began at `asked`: the title
/// created it in play (`play_from` on), before the ask. One created in the world's load or at the
/// menu was never held.
fn in_reach(play_from: u64, created: u64, asked: u64) -> bool {
    play_from != 0 && (play_from..=asked).contains(&created)
}

/// Longer than this, a title that goes on has come to a new frame.
const LONG_HOLD: Duration = STUCK;

/// The bounds of all holds together.
static BOUNDS: Mutex<Bounds> = Mutex::new(Bounds::new());
/// A held creation looks at them this often.
const LOOK_EVERY: Duration = Duration::from_millis(5);

/// Queues `p` ahead unless [`refusal`] says no; whether it was queued. `set_now`: a list just set
/// it, so low memory is no reason not to.
fn queue_ahead(p: &Arc<Pending>, set_now: bool) -> bool {
    let made = p.made.get().is_some() || p.is_held();
    let pre = refusal(
        super::holding_input(),
        p.computes(),
        made,
        p.queue_state.load(Relaxed),
        super::super::skipped_shader(&p.shaders).is_some() || p.shaders.is_empty(),
        super::workers(),
        false,
    );
    if pre.is_some() {
        return false;
    }
    let low = super::DRAWN_COMMIT_LOW.load(Relaxed) || crate::cpuhelp::ram_low();
    if low && !set_now {
        COUNTS.refused_low.fetch_add(1, Relaxed);
        return false;
    }
    let queued = {
        let mut queue = super::QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let queued = super::enqueue_front(&mut queue, p);
        if queued {
            // Kept once made (under the commit guard), as the CPU helper's: set under the queue's
            // lock, before a worker can take it.
            p.ahead.store(true, Relaxed);
            p.load_ahead.store(true, Relaxed);
            p.set_now.fetch_or(set_now, Relaxed);
        }
        queued
    };
    if queued {
        COUNTS.set_low.fetch_add(u64::from(low), Relaxed);
        super::AVAILABLE.notify_one();
    }
    queued
}

/// [`queue_ahead`] on a guess (a creation in play, the first-use order), within [`guess_allowed`].
fn queue_guessed(p: &Arc<Pending>) -> bool {
    if p.queue_state.load(Relaxed) != super::NOT_QUEUED || p.made.get().is_some() || p.is_held() {
        return false;
    }
    static MOST: OnceLock<u64> = OnceLock::new();
    let room = super::admit::has_room();
    if !guess_allowed(room, COUNTS.past_budget.load(Relaxed), *MOST.get_or_init(|| guessed_most(super::total_ram_gib()))) {
        COUNTS.past_most.fetch_add(1, Relaxed);
        return false;
    }
    let queued = queue_ahead(p, false);
    COUNTS.past_budget.fetch_add(u64::from(queued && !room), Relaxed);
    queued
}

/// The title's list set `p` (`crate::list::thin`, on the title's thread at the call).
pub(crate) fn at_set(p: &Arc<Pending>) {
    if p.queue_state.load(Relaxed) != super::NOT_QUEUED || p.made.get().is_some() {
        return;
    }
    if queue_ahead(p, true) {
        COUNTS.at_set.fetch_add(1, Relaxed);
    }
}

/// The title created `p` in play, the render phases built (`super::created`, on the title's
/// thread at the call): queued ahead, and kept, if it was made for its blob and let go or was
/// never made; held for with `LARP_CREATE_HOLD_MS`.
pub(super) fn at_creation(p: &Arc<Pending>) {
    if !create_on() || p.computes() {
        return;
    }
    if queue_guessed(p) {
        COUNTS.at_creation.fetch_add(1, Relaxed);
    }
    if let Some(most) = hold_most() {
        let _ = HOLDS.play_from.compare_exchange(0, p.created_ns.load(Relaxed), Relaxed, Relaxed);
        hold(p, most);
    }
}

/// Whether a creation still waits for `p`: not made, nor let go again.
fn still_coming(p: &Pending) -> bool {
    p.made.get().is_none() && !p.is_held() && p.queue_state.load(Relaxed) != super::NOT_QUEUED
}

/// Holds the title's creation of `p` until it is made, `most` at the longest and within [`BOUNDS`].
fn hold(p: &Arc<Pending>, most: Duration) {
    if !still_coming(p) {
        return;
    }
    if crate::titlethread::roles() != 0 {
        HOLDS.frame_thread.fetch_add(1, Relaxed);
        return;
    }
    static START: OnceLock<Instant> = OnceLock::new();
    let start = *START.get_or_init(Instant::now);
    let bounds = || BOUNDS.lock().unwrap_or_else(|e| e.into_inner());
    let (began, frame) = (Instant::now(), crate::frame::current());
    if bounds().enter(start.elapsed(), frame).is_some() {
        HOLDS.left_out.fetch_add(1, Relaxed);
        return;
    }
    {
        let _waiter = super::DoneWaiter::enter();
        let (lock, done) = &p.done;
        let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
        while still_coming(p) {
            let left = most.saturating_sub(began.elapsed());
            if left.is_zero() {
                HOLDS.late.fetch_add(1, Relaxed);
                break;
            }
            let from = Instant::now();
            held = done.wait_timeout(held, left.min(LOOK_EVERY)).unwrap_or_else(|e| e.into_inner()).0;
            let bound = bounds().waited(start.elapsed(), crate::frame::current(), from.elapsed());
            if let Some(bound) = bound
                && still_coming(p)
            {
                HOLDS.let_go.fetch_add(1, Relaxed);
                if bound == Bound::Off {
                    say_off();
                }
                break;
            }
        }
    }
    bounds().leave();
    let took = began.elapsed();
    let ns = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
    HOLDS.held.fetch_add(1, Relaxed);
    HOLDS.ns.fetch_add(ns, Relaxed);
    HOLDS.longest_ns.fetch_max(ns, Relaxed);
    if took >= LONG_HOLD {
        HOLDS.long.fetch_add(1, Relaxed);
        HOLDS.long_no_frame.fetch_add(u64::from(crate::frame::current() == frame), Relaxed);
    }
}

/// [`Bound::Off`], said once.
fn say_off() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            stuck_ms = STUCK.as_millis() as u64,
            "pipelines (LARP_CREATE_HOLD_MS): the title came to no new frame in three frames while its creations were \
             held; none is held for the rest of the run"
        );
    });
}

/// A draw asked for `p` the first time (`super::ready`): counted if it was queued ahead, and
/// the pipelines after it in the first-use order of earlier runs are queued ahead.
pub(super) fn first_ask(p: &Pending) {
    if p.load_ahead.load(Relaxed) {
        COUNTS.asked.fetch_add(1, Relaxed);
        if p.made.get().is_some() || p.is_held() {
            COUNTS.found_made.fetch_add(1, Relaxed);
        }
    }
    if p.computes() {
        return;
    }
    let order = super::first_use_order();
    let next = {
        static SEEN: Mutex<Option<HashSet<String>>> = Mutex::new(None);
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        successors(&order.keys, &order.at, &p.key, WINDOW, seen.get_or_insert_with(Default::default))
    };
    if next.is_empty() {
        return;
    }
    let found: Vec<Arc<Pending>> = {
        let shared = super::SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = shared.as_ref() else { return };
        next.iter().filter_map(|k| map.get(k).cloned()).collect()
    };
    for q in &found {
        if queue_guessed(q) {
            COUNTS.from_order.fetch_add(1, Relaxed);
        }
    }
}

/// The keys after `key` in the first-use order, `window` of them, each once a run.
fn successors(
    keys: &[String],
    at: &std::collections::HashMap<String, u32>,
    key: &str,
    window: usize,
    seen: &mut HashSet<String>,
) -> Vec<String> {
    let Some(&i) = at.get(key) else { return Vec::new() };
    keys.iter().skip(i as usize + 1).take(window).filter(|k| seen.insert((*k).clone())).cloned().collect()
}

/// A draw waited for `p` from `asked_ns` to `ended_ns` (`super::finished`): counted if it was
/// queued ahead.
pub(super) fn waited(p: &Pending, asked_ns: u64, ended_ns: u64) {
    let ns = ended_ns.saturating_sub(asked_ns);
    if hold_most().is_some() {
        HOLDS.waits.fetch_add(1, Relaxed);
        if !p.computes() && in_reach(HOLDS.play_from.load(Relaxed), p.created_ns.load(Relaxed), asked_ns) {
            HOLDS.in_reach.fetch_add(1, Relaxed);
            HOLDS.in_reach_ns.fetch_add(ns, Relaxed);
        }
    }
    if !p.load_ahead.load(Relaxed) {
        return;
    }
    COUNTS.waited.fetch_add(1, Relaxed);
    COUNTS.waited_ns.fetch_add(ns, Relaxed);
    COUNTS.waited_longest_ns.fetch_max(ns, Relaxed);
}

/// The line, every [`SAY_EVERY`] while the counts move (the progress thread, every 250 ms).
pub(super) fn say_maybe() {
    static LAST: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    let at_set = COUNTS.at_set.load(Relaxed);
    let from_order = COUNTS.from_order.load(Relaxed);
    let asked = COUNTS.asked.load(Relaxed);
    let at_creation = COUNTS.at_creation.load(Relaxed);
    let held = HOLDS.held.load(Relaxed) + HOLDS.waits.load(Relaxed);
    let moved = at_set + from_order + at_creation + asked + COUNTS.refused_low.load(Relaxed) + held;
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|(t, n)| n == moved || t.elapsed() < SAY_EVERY) || (last.is_none() && moved == 0) {
        return;
    }
    *last = Some((Instant::now(), moved));
    drop(last);
    let ms = |ns: u64| ns as f64 / 1e6;
    tracing::info!(
        queued_at_set = at_set,
        queued_from_first_use_order = from_order,
        queued_at_creation = at_creation,
        guesses_past_the_budget = COUNTS.past_budget.load(Relaxed),
        guesses_left_out = COUNTS.past_most.load(Relaxed),
        refused_memory_low = COUNTS.refused_low.load(Relaxed),
        queued_at_set_memory_low = COUNTS.set_low.load(Relaxed),
        asked_by_a_draw = asked,
        found_made = COUNTS.found_made.load(Relaxed),
        draws_still_waited = COUNTS.waited.load(Relaxed),
        still_waited_ms = format_args!("{:.1}", ms(COUNTS.waited_ns.load(Relaxed))),
        still_waited_longest_ms = format_args!("{:.1}", ms(COUNTS.waited_longest_ns.load(Relaxed))),
        "pipelines (LARP_LOAD_AHEAD): pipelines queued on the workers ahead of their draw since the start, those a \
         draw found made, and those a draw still waited for"
    );
    if hold_most().is_some() {
        tracing::info!(
            held = HOLDS.held.load(Relaxed),
            not_held_frame_thread = HOLDS.frame_thread.load(Relaxed),
            not_held_bound = HOLDS.left_out.load(Relaxed),
            let_go_bound = HOLDS.let_go.load(Relaxed),
            frames_that_waited = BOUNDS.lock().unwrap_or_else(|e| e.into_inner()).stops,
            not_made_in_time = HOLDS.late.load(Relaxed),
            held_ms = format_args!("{:.1}", ms(HOLDS.ns.load(Relaxed))),
            longest_ms = format_args!("{:.1}", ms(HOLDS.longest_ns.load(Relaxed))),
            over_40_ms = HOLDS.long.load(Relaxed),
            of_them_without_a_new_frame = HOLDS.long_no_frame.load(Relaxed),
            draws_waited = HOLDS.waits.load(Relaxed),
            of_them_created_in_play = HOLDS.in_reach.load(Relaxed),
            created_in_play_waited_ms = format_args!("{:.1}", ms(HOLDS.in_reach_ns.load(Relaxed))),
            "pipelines (LARP_CREATE_HOLD_MS): the title's creations held until their pipeline was made, since the start; \
             of the waits only those for a pipeline created in play were in a hold's reach"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switches_are_on_unless_turned_off() {
        assert!(parse(None), "unset: on");
        for off in ["0", " 0 ", "off", "FALSE", "no"] {
            assert!(!parse(Some(off)), "{off:?}");
        }
        for on in ["", "1", " on ", "TRUE", "yes"] {
            assert!(parse(Some(on)), "{on:?}");
        }
    }

    #[test]
    fn a_creation_is_held_only_when_asked_for() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("1001"), Some("-5")] {
            assert_eq!(hold_of(off), None, "{off:?}");
        }
        assert_eq!(hold_of(Some(" 250 ")), Some(Duration::from_millis(250)));
    }

    #[test]
    fn only_a_creation_in_play_before_the_ask_is_in_a_holds_reach() {
        assert!(in_reach(100, 100, 150) && in_reach(100, 120, 120));
        assert!(!in_reach(100, 90, 150), "the world's load");
        assert!(!in_reach(100, 0, 150), "never created after the menu");
        assert!(!in_reach(100, 160, 150), "created after the draw asked");
        assert!(!in_reach(0, 0, 150), "nothing created in play yet");
    }

    /// One that is never made and would be held for 20 s: let go by the bounds, with no frame of
    /// the title for 40 ms, or with frames of other tests after a quarter of a second.
    #[test]
    fn a_creation_never_made_is_let_go_by_the_bounds() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        hold(&p, Duration::from_secs(20));
        assert_eq!(HOLDS.held.load(Relaxed), 0, "not queued: nothing to wait for");
        p.queue_state.store(super::super::QUEUED, Relaxed);
        let began = Instant::now();
        hold(&p, Duration::from_secs(20));
        assert!(began.elapsed() < Duration::from_secs(5), "{:?}", began.elapsed());
        assert_eq!((HOLDS.held.load(Relaxed), HOLDS.let_go.load(Relaxed), HOLDS.late.load(Relaxed)), (1, 1, 0));
    }

    #[test]
    fn fewer_guesses_are_queued_on_a_small_pc() {
        assert_eq!(guessed_most(Some(15)), 512);
        assert_eq!(guessed_most(None), 512);
        assert_eq!(guessed_most(Some(31)), 2048);
    }

    /// REVIEW-111 B: guesses end where the budget and the few past it do.
    #[test]
    fn guesses_end_past_the_budget() {
        assert!(guess_allowed(true, 0, 512) && guess_allowed(true, 512, 512), "room: always");
        assert!(guess_allowed(false, 511, 512));
        assert!(!guess_allowed(false, 512, 512));
    }

    #[test]
    fn only_a_graphics_pipeline_not_made_nor_queued_is_queued_ahead_in_play() {
        let n = super::super::NOT_QUEUED;
        assert_eq!(refusal(false, false, false, n, false, true, false), None, "in play, not made, not queued");
        assert_eq!(refusal(true, false, false, n, false, true, false), Some(Refused::Holding));
        assert_eq!(refusal(false, true, false, n, false, true, false), Some(Refused::Compute));
        assert_eq!(refusal(false, false, true, n, false, true, false), Some(Refused::Made));
        assert_eq!(refusal(false, false, false, super::super::QUEUED, false, true, false), Some(Refused::Queued));
        assert_eq!(refusal(false, false, false, super::super::MAKING, false, true, false), Some(Refused::Queued));
        assert_eq!(refusal(false, false, false, n, true, true, false), Some(Refused::LeftOut));
        assert_eq!(refusal(false, false, false, n, false, false, false), Some(Refused::NoWorkers), "never made on the title's thread");
        assert_eq!(refusal(false, false, false, n, false, true, true), Some(Refused::MemoryLow));
    }

    #[test]
    fn a_first_ask_brings_the_next_in_first_use_order_each_once() {
        let keys: Vec<String> = ["a", "b", "c", "d", "e"].iter().map(|k| (*k).to_owned()).collect();
        let at = keys.iter().enumerate().map(|(i, k)| (k.clone(), i as u32)).collect();
        let mut seen = HashSet::new();
        assert_eq!(successors(&keys, &at, "b", 2, &mut seen), ["c", "d"]);
        assert!(successors(&keys, &at, "b", 2, &mut seen).is_empty(), "each once a run");
        assert_eq!(successors(&keys, &at, "c", 2, &mut seen), ["e"]);
        assert!(successors(&keys, &at, "zz", 2, &mut seen).is_empty(), "a key no earlier run drew predicts nothing");
    }
}
