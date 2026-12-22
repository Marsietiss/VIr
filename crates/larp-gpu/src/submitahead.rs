//! `LARP_SUBMIT_AHEAD` (on by default since 21 Dec, `0` turns it off): offloads the title's queue submissions and
//! subsequent queue `Signal`/`Wait` calls onto a dedicated layer thread
//! (`larp-submit-ahead`), preserving strict call order while letting the
//! title's `ExecuteCommandLists` return as soon as host-side command lists are
//! detached.
//!
//! Ported from `RicerBoy/DropItLikeItsHot` (`1.3 RC4`, GPL-3.0-or-later).
//!
//! What runs where:
//! - On the title's thread, at `ExecuteCommandLists`: what touches the title's
//!   lists (`crate::list::detach`, `detach_parts` from the first list cut at a
//!   memory-value wait, and frame-generation's note of an upscaler dispatch).
//!   The title may reset its lists immediately once the call returns.
//! - On `larp-submit-ahead`, in the order of the title's calls across all
//!   queues: submission preparation and host `ExecuteCommandLists`
//!   (`crate::queue::Ahead::run`), plus any queue `Signal`, `Wait`, or
//!   forwarded PIX marker.
//!
//! Drain points ([`drain`]) where the title thread waits until every call
//! queued so far has executed: `PresentX`, final queue `Release`, queue
//! `Suspend`, blocking `SetEventOnCompletion` with no event handle, and a
//! null-queue `ExecuteCommandLists`. Fences still signal when their flights
//! land after the worker submits them, so title fence waits remain ordered.
//!
//! Disabled automatically when `LARP_GPU_TIMING` is enabled (no late flights).
//! Logs a periodic summary line alongside the frame line ([`line`]). What the
//! worker's time, and so the lateness of the calls behind it, is made of:
//! `crate::latesplit`.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

/// Maximum queued calls before the title thread waits for room (counted).
const MOST_QUEUED: usize = 64;

/// Whether `LARP_SUBMIT_AHEAD` is active (on by default since 21 Dec, `0` turns it off).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // (Unit tests: asked for only, as their queue cases were written for the direct path.)
        #[cfg(test)]
        let asked = larp_core::switch::on("LARP_SUBMIT_AHEAD");
        #[cfg(not(test))]
        let asked = larp_core::switch::on_unless_off("LARP_SUBMIT_AHEAD");
        if !asked {
            return false;
        }
        if !crate::host::late() {
            tracing::warn!("submit ahead (LARP_SUBMIT_AHEAD): requires late submission, and LARP_GPU_TIMING is set; off");
            return false;
        }
        tracing::info!(
            "submit ahead (LARP_SUBMIT_AHEAD=1): title queue calls run in order on larp-submit-ahead; \
             ExecuteCommandLists returns once host lists are detached"
        );
        true
    })
}

/// A call queued for `larp-submit-ahead`.
enum Work {
    /// A detached title submission.
    Lists(crate::queue::Ahead),
    /// A queue `Signal` or `Wait`.
    Call(Box<dyn FnOnce() + Send>),
}

/// Pending calls in FIFO order, plus monotonic pushed/done counters.
struct Line {
    queue: VecDeque<(Work, Instant)>,
    pushed: u64,
    done: u64,
}

static LINE: Mutex<Line> = Mutex::new(Line {
    queue: VecDeque::new(),
    pushed: 0,
    done: 0,
});
/// Signalled when work is pushed to [`LINE`].
static GIVEN: Condvar = Condvar::new();
/// Signalled when the worker completes work (wakes drains and full-queue waiters).
static RAN: Condvar = Condvar::new();
thread_local! {
    /// True on the `larp-submit-ahead` worker thread.
    static WORKER: Cell<bool> = const { Cell::new(false) };
}

fn lock() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
pub(crate) fn test_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
pub(crate) fn has_pending() -> bool {
    let line = lock();
    line.pushed != line.done
}

#[cfg(test)]
pub(crate) fn drain_pending(why: Drain) {
    if WORKER.get() {
        return;
    }
    wait_all(why);
}

/// Reason the title thread drained the worker ([`drain`]).
#[derive(Clone, Copy)]
pub(crate) enum Drain {
    Present = 0,
    Fence = 1,
    Release = 2,
    Other = 3,
}

// Per-interval telemetry counters.
const CALLS: usize = 0;
const LISTS: usize = 1;
const OTHER: usize = 2;
const TAKE_US: usize = 3;
const RUN_US: usize = 4;
const DELAY_US: usize = 5;
const DELAY_MOST_US: usize = 6;
const QUEUED_MOST: usize = 7;
const FULL: usize = 8;
const FULL_US: usize = 9;
const RUNS: usize = 10;
/// Drains that waited, and their microseconds, by [`Drain`] (2 slots each).
const DRAINS: usize = 11;
/// Runs begun more than [`LATE_US`] after enqueue.
const LATE: usize = DRAINS + 8;
const N: usize = LATE + 1;

/// Threshold (8 ms, half a 60 FPS frame) past which a queued run is counted late ([`LATE`]).
const LATE_US: u64 = 8_000;

static STATS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(i: usize, n: u64) {
    STATS[i].fetch_add(n, Relaxed);
}

/// Spawns `larp-submit-ahead` once; returns false if spawning failed (calls run inline).
fn started() -> bool {
    static STARTED: OnceLock<bool> = OnceLock::new();
    *STARTED.get_or_init(|| match std::thread::Builder::new().name("larp-submit-ahead".into()).spawn(worker) {
        Ok(_) => true,
        Err(e) => {
            tracing::warn!(error = %e, "submit ahead (LARP_SUBMIT_AHEAD): failed to spawn worker thread; running inline");
            false
        }
    })
}

/// Enqueues `work` in FIFO order behind previously queued calls.
///
/// `timing`: the call's stamp, when [`ADMISSION`] was taken and when the work was prepared
/// (`crate::submitidx`; `None` outside its one capture); given back with the ticket and its kind.
fn push(
    work: Work,
    timing: Option<(crate::submitidx::Stamp, u64, u64)>,
) -> Option<(crate::submitidx::Stamp, [u64; 3], u64, u64)> {
    if !started() {
        run(work);
        return None;
    }
    let mut line = lock();
    if line.queue.len() >= MOST_QUEUED {
        let began = Instant::now();
        let _waiting = crate::stall::doing(crate::stall::Doing::LineWait, 0);
        add(FULL, 1);
        #[cfg(test)]
        FULL_REACHED.notify_all();
        while line.queue.len() >= MOST_QUEUED {
            line = RAN.wait(line).unwrap_or_else(|e| e.into_inner());
        }
        let us = began.elapsed().as_micros() as u64;
        add(FULL_US, us);
        crate::hitchline::waited(crate::hitchline::Wait::Line, us);
    }
    let kind = matches!(&work, Work::Lists(_)) as u64;
    line.queue.push_back((work, Instant::now()));
    line.pushed += 1;
    let published = timing.map(|(trace, locked, prepared)| (trace, [locked, prepared, trace.tick()], line.pushed));
    STATS[QUEUED_MOST].fetch_max(line.queue.len() as u64, Relaxed);
    drop(line);
    GIVEN.notify_one();
    published.map(|(trace, times, ticket)| (trace, times, ticket, kind))
}

#[cfg(test)]
static FULL_REACHED: Condvar = Condvar::new();

static ADMISSION: Mutex<()> = Mutex::new(());

/// Serializes preparation and admission of every queue operation.
fn push_prepared(prepare: impl FnOnce() -> Work) {
    let trace = crate::submitidx::stamp();
    let waiting = crate::stall::doing(crate::stall::Doing::LineWait, 0);
    let admission = ADMISSION.lock().unwrap_or_else(|e| e.into_inner());
    let locked = trace.map(|trace| trace.tick());
    drop(waiting);
    let work = prepare();
    let published = push(work, trace.zip(locked).map(|(trace, locked)| (trace, locked, trace.tick())));
    drop(admission);
    if let Some((trace, times, ticket, kind)) = published {
        trace.row('E', ticket, kind, times, 0);
    }
}

/// Detaches a title submission under the same admission lock as queue calls.
pub(crate) fn push_lists(take: impl FnOnce() -> crate::queue::Ahead, began: Instant) {
    push_prepared(|| {
        let ahead = take();
        add(CALLS, 1);
        add(LISTS, ahead.lists() as u64);
        Work::Lists(ahead)
    });
    add(TAKE_US, began.elapsed().as_micros() as u64);
}

/// Enqueues a queue operation through the same admission lock as submissions.
pub(crate) fn push_call(call: impl FnOnce() + Send + 'static) {
    add(OTHER, 1);
    push_prepared(|| Work::Call(Box::new(call)));
}

/// Waits until every call enqueued before this point has run.
/// No-op on the worker thread itself or when the switch is off.
pub(crate) fn drain(why: Drain) {
    if !on() || WORKER.get() {
        return;
    }
    wait_all(why);
}

fn wait_all(why: Drain) {
    let trace = matches!(why, Drain::Present).then(crate::submitidx::stamp).flatten();
    let began = Instant::now();
    let _waiting = crate::stall::doing(crate::stall::Doing::LineWait, why as u64);
    let admission = ADMISSION.lock().unwrap_or_else(|e| e.into_inner());
    let mut line = lock();
    let target = line.pushed;
    let snapshot = trace.map(|trace| (trace, line.done, trace.tick()));
    drop(admission);
    if line.done >= target {
        return;
    }
    while line.done < target {
        line = RAN.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    let observed = trace.map(|trace| (trace.tick(), line.done));
    drop(line);
    if let Some(((trace, done, snapshot), (observed, final_done))) = snapshot.zip(observed) {
        trace.row('D', target, done, [snapshot, observed, observed], final_done);
    }
    let us = began.elapsed().as_micros() as u64;
    add(DRAINS + 2 * why as usize, 1);
    add(DRAINS + 2 * why as usize + 1, us);
    let at = if matches!(why, Drain::Present) { crate::hitchline::Wait::Present } else { crate::hitchline::Wait::Line };
    crate::hitchline::waited(at, us);
}

fn run(work: Work) {
    match work {
        Work::Lists(ahead) => ahead.run(),
        Work::Call(call) => call(),
    }
}

/// Worker loop for `larp-submit-ahead`: executes queued calls in strict FIFO order.
fn worker() {
    WORKER.set(true);
    crate::host::frame_thread();
    // (Larp-perf: it does what the title's submitting thread did, which runs at the level of
    // the title's job pools with `LARP_RECORD_SIDE=1`; at normal they set it aside.)
    crate::host::list_first_thread();
    crate::latesplit::begin();
    loop {
        let (work, at, popped) = {
            let mut line = lock();
            if line.queue.is_empty() {
                crate::latesplit::idle();
            }
            while line.queue.is_empty() {
                let idle = crate::stall::doing(crate::stall::Doing::Idle, 0);
                // `LARP_UPLOAD_WHEN_IDLE`: nothing of the title's is left to send, so what waits to go
                // up may go now, ahead of whatever comes next (`crate::idlesend`).
                let Some(after) = crate::idlesend::after() else {
                    line = GIVEN.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                };
                let (back, waited) = GIVEN.wait_timeout(line, after).unwrap_or_else(|e| e.into_inner());
                line = back;
                if waited.timed_out() && line.queue.is_empty() && crate::idlesend::due() {
                    drop((line, idle));
                    crate::idlesend::send();
                    line = lock();
                    match line.queue.front() {
                        Some((_, at)) => crate::idlesend::came(at.elapsed()),
                        None => crate::latesplit::idle(),
                    }
                }
            }
            let Some((work, at)) = line.queue.pop_front() else {
                continue;
            };
            let popped = crate::submitidx::stamp().map(|trace| (trace, line.done + 1));
            (work, at, popped)
        };
        let delay = at.elapsed().as_micros() as u64;
        crate::latesplit::taken(at);
        add(RUNS, 1);
        add(DELAY_US, delay);
        STATS[DELAY_MOST_US].fetch_max(delay, Relaxed);
        crate::hitchline::waited(crate::hitchline::Wait::Late, delay);
        if delay > LATE_US {
            add(LATE, 1);
        }
        let began = Instant::now();
        let calling = popped.map(|(trace, ticket)| {
            crate::submitidx::set_worker(ticket);
            (trace, ticket, trace.tick(), matches!(&work, Work::Lists(_)) as u64)
        });
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(work)));
        let returned = calling.map(|(trace, ..)| (trace.tick(), crate::submitidx::finish_worker()));
        if result.is_err() {
            // Mirror the title-thread FFI boundary where unwinding is impossible.
            tracing::error!(
                "submit ahead (LARP_SUBMIT_AHEAD): a queued title call panicked on larp-submit-ahead; aborting"
            );
            std::process::abort();
        }
        let ran = began.elapsed().as_micros() as u64;
        add(RUN_US, ran);
        crate::hitchline::waited(crate::hitchline::Wait::Run, ran);
        let completed = {
            let mut line = lock();
            line.done += 1;
            calling.map(|(trace, ..)| (line.done, trace.tick()))
        };
        RAN.notify_all();
        if let Some((((trace, ticket, start, kind), (body_end, count)), (done, end))) =
            calling.zip(returned).zip(completed)
            && ticket == done
        {
            trace.row('W', ticket, kind, [start, body_end, end], count);
        }
    }
}

/// Logs per-frame `LARP_SUBMIT_AHEAD` telemetry alongside the periodic frame line.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    crate::idlesend::line(frames);
    let s: [u64; N] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
    let per = |v: u64| v as f64 / frames;
    let ms = |us: u64| us as f64 / 1e3 / frames;
    let runs = s[RUNS].max(1);
    let drain = |d: Drain| {
        (
            per(s[DRAINS + 2 * d as usize]),
            ms(s[DRAINS + 2 * d as usize + 1]),
        )
    };
    let (present, fence, release, other) = (
        drain(Drain::Present),
        drain(Drain::Fence),
        drain(Drain::Release),
        drain(Drain::Other),
    );
    tracing::info!(
        "submit ahead (LARP_SUBMIT_AHEAD), a frame over {frames:.0} frames: {:.1} title submissions ({:.1} lists) \
         and {:.1} signals and waits behind them; on the title's threads {:.3} ms taking the lists, {:.3} ms waiting \
         at present ({:.1}), {:.3} at a fence ({:.1}), {:.3} at queue release ({:.1}), {:.3} elsewhere ({:.1}), \
         {:.3} for room in a full line ({:.1}); on larp-submit-ahead {:.3} ms running them, begun {:.3} ms after \
         enqueue on average and {:.3} at most, {} runs over 8 ms late; at most {} calls waiting",
        per(s[CALLS]),
        per(s[LISTS]),
        per(s[OTHER]),
        ms(s[TAKE_US]),
        present.1,
        present.0,
        fence.1,
        fence.0,
        release.1,
        release.0,
        other.1,
        other.0,
        ms(s[FULL_US]),
        per(s[FULL]),
        ms(s[RUN_US]),
        s[DELAY_US] as f64 / 1e3 / runs as f64,
        s[DELAY_MOST_US] as f64 / 1e3,
        s[LATE],
        s[QUEUED_MOST],
    );
}

#[cfg(test)]
mod tests {
    use super::{Drain, Work, push_prepared, wait_all};
    use std::sync::{Arc, Mutex};

    #[test]
    fn a_full_line_is_small() {
        assert!(size_of::<(Work, std::time::Instant)>() * super::MOST_QUEUED <= 32 << 10);
    }

    #[test]
    fn preparation_reserves_order_before_detaching() {
        let _serial = super::test_guard();
        wait_all(Drain::Other);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let prepared_seen = Arc::clone(&seen);
        let preparing = std::thread::spawn(move || {
            push_prepared(|| {
                let _ = entered_tx.send(());
                let _ = release_rx.recv();
                Work::Call(Box::new(move || {
                    prepared_seen.lock().unwrap().push("submit")
                }))
            });
        });
        entered_rx.recv().unwrap();
        let reserved = super::ADMISSION.try_lock().is_err();
        let trailing_seen = Arc::clone(&seen);
        let trailing = std::thread::spawn(move || {
            super::push_call(move || trailing_seen.lock().unwrap().push("signal"));
        });
        drop(release_tx);
        preparing.join().unwrap();
        trailing.join().unwrap();
        wait_all(Drain::Other);
        assert!(
            reserved,
            "preparation must reserve queue admission before detaching"
        );
        assert_eq!(*seen.lock().unwrap(), vec!["submit", "signal"]);
    }

    /// Fill the bounded FIFO while its worker is blocked, then admit one more call.
    #[test]
    fn calls_run_in_order_and_a_drain_waits_for_them() {
        let _serial = super::test_guard();
        wait_all(Drain::Other);
        super::STATS[super::QUEUED_MOST].store(0, super::Relaxed);
        let full_before = super::STATS[super::FULL].load(super::Relaxed);
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        super::push_call(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv();
        });
        entered_rx.recv().unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        for i in 0..super::MOST_QUEUED {
            let seen = Arc::clone(&seen);
            super::push_call(move || seen.lock().unwrap().push(i));
        }
        let trailing_seen = Arc::clone(&seen);
        let producer = std::thread::spawn(move || {
            super::push_call(move || trailing_seen.lock().unwrap().push(super::MOST_QUEUED));
            let _line = super::lock();
            super::FULL_REACHED.notify_all();
        });
        {
            let mut line = super::lock();
            while super::STATS[super::FULL].load(super::Relaxed) == full_before
                && line.queue.len() <= super::MOST_QUEUED
            {
                line = super::FULL_REACHED
                    .wait(line)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
        drop(release_tx);
        producer.join().unwrap();
        wait_all(Drain::Other);
        assert_eq!(
            *seen.lock().unwrap(),
            (0..=super::MOST_QUEUED).collect::<Vec<_>>()
        );
        assert!(super::STATS[super::QUEUED_MOST].load(super::Relaxed) <= super::MOST_QUEUED as u64);
    }
}
