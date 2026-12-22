//! COPY-WAIT-HOST (`LARP_COPY_WAIT_HOST_US=<us>`, off unless set above 0; GPU-FEED): before a host
//! queue is told to wait on the card for the copy queue's fence (`Host::behind_copies`), the
//! thread that sends polls that fence for at most this many microseconds. Reached in time: no
//! wait goes on the queue, so nothing is put between the submission and the lists ahead of it on
//! the card, and the queue's held lists are not cut there (`Host::queue_op`, `LARP_JOIN_SENDS`).
//! Not reached: the queue's wait is put as before.
//!
//! Why (pc5-rv43-ct, int43, 10 in-game report windows): the host sends a submission 9 to 13 ms
//! before the card ends the list ahead of it, while the copies it is put behind (the fed graphics
//! heap, 33 MB in 15.7 sends a frame, buffer objects, taken buffers, pieces) were sent just before
//! it and take about 0.1 to 0.3 ms on the copy engine. 17 to 19 submissions a frame were put
//! behind a copy fence the card had not reached when they were sent; the graphics queue stood 0.34
//! ms a frame in 13.5 stretches at those waits, the compute queue 2.2 ms in 8.6 (and 6.3 ms in 1.5
//! with a title wait too). Holding the sending thread for a fraction of a millisecond costs the card
//! nothing while it has 9 ms of work ahead of the submission.
//!
//! What is relied on: a fence whose completed value the CPU read at or above a value means the
//! copy queue has run everything signalled behind up to it, and later work on any queue sees its
//! writes. `Host::behind_copies` relies on the same read already (its check before the wait); this
//! only repeats it for a bounded time.
//!
//! Bounded: the copy queue may itself stand behind the graphics queue (tile mappings of the pieces'
//! buffers, `Host::copies_behind_tiles`), whose work the host is 10 ms ahead of; then the poll runs
//! out and the queue's wait is put as it was. The poll is under the submission lock, so the bound
//! is also what any other submitting thread can be held: at most [`MAX_US`].
//!
//! Counted for the log beside the copy queue's line ([`line`]): polls reached, polls run out, and
//! the milliseconds polled a frame.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The most a poll may take, whatever the switch says.
pub(crate) const MAX_US: u64 = 5_000;

/// Polls spun before the poll yields its processor between reads.
const SPINS: u32 = 64;

/// The switch's value: `None` off (unset, empty, 0, not a number), else the bound in
/// microseconds, at most [`MAX_US`].
fn parse(value: Option<&str>) -> Option<u64> {
    value?.trim().parse::<u64>().ok().filter(|&us| us > 0).map(|us| us.min(MAX_US))
}

/// `LARP_COPY_WAIT_HOST_US`, read once; an INFO line the first time when on.
pub(crate) fn bound_us() -> Option<u64> {
    static US: OnceLock<Option<u64>> = OnceLock::new();
    *US.get_or_init(|| {
        let us = parse(std::env::var("LARP_COPY_WAIT_HOST_US").ok().as_deref());
        if let Some(us) = us {
            tracing::info!(
                "LARP_COPY_WAIT_HOST_US={us} active: a host queue's wait for the copy queue is first polled on the host \
                 for up to {us} us, and no queue wait is put where the copies are done by then (COPY-WAIT-HOST; GPU-FEED)"
            );
        }
        us
    })
}

/// Polls reached in time, polls run out, microseconds polled.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Reads `reached` until it is true or `bound_us` microseconds have passed: whether it was true.
/// Spins first, then yields between reads. Counted ([`line`]).
pub(crate) fn poll(bound_us: u64, mut reached: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    let bound = Duration::from_micros(bound_us.min(MAX_US));
    let mut spins = 0u32;
    let _split = crate::latesplit::within(crate::latesplit::Cause::CopyQueue);
    let got = loop {
        if reached() {
            break true;
        }
        if start.elapsed() >= bound {
            // One read past the bound: the last chance before the queue's wait is put.
            break reached();
        }
        if spins < SPINS {
            spins += 1;
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    };
    let took = start.elapsed();
    COUNTS[usize::from(!got)].fetch_add(1, Relaxed);
    let us = took.as_micros() as u64;
    COUNTS[2].fetch_add(us, Relaxed);
    crate::hitchline::copy_polled(us, got);
    crate::pacecount::polled(took);
    got
}

/// Microseconds polled since the last [`line`].
pub(crate) fn polled_us() -> u64 {
    COUNTS[2].load(Relaxed)
}

/// The log's line for the report since the last one, over `frames` frames: `None` with the
/// switch off or nothing polled.
pub(crate) fn line(frames: f64) -> Option<String> {
    bound_us()?;
    let [reached, out, us] = COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    if reached + out == 0 || frames <= 0.0 {
        return None;
    }
    Some(format!(
        "host polls of the copy queue's fence (LARP_COPY_WAIT_HOST_US) per frame: {:.1} reached in time (no queue \
         wait put), {:.1} ran out (the queue's wait put), {:.3} ms polled",
        reached as f64 / frames,
        out as f64 / frames,
        us as f64 / 1e3 / frames
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Off unset, empty, at 0 and at words; on at a number, capped at the most.
    #[test]
    fn copy_wait_host_us_parses() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("")), None);
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("on")), None);
        assert_eq!(parse(Some(" 300 ")), Some(300));
        assert_eq!(parse(Some("999999")), Some(MAX_US));
    }

    /// Reached at once: true after one read, without waiting.
    #[test]
    fn copy_wait_host_poll_reached_at_once() {
        let mut reads = 0;
        assert!(poll(1_000, || {
            reads += 1;
            true
        }));
        assert_eq!(reads, 1);
    }

    /// Reached after some reads: true, and the reads stop there.
    #[test]
    fn copy_wait_host_poll_reached_later() {
        let mut reads = 0;
        assert!(poll(MAX_US, || {
            reads += 1;
            reads == 10
        }));
        assert_eq!(reads, 10);
    }

    /// Never reached: false, after about the bound and not much longer (must fail: a poll
    /// that waits without a bound would hang here).
    #[test]
    fn copy_wait_host_poll_runs_out_in_time() {
        let start = Instant::now();
        assert!(!poll(2_000, || false));
        let took = start.elapsed();
        assert!(took >= Duration::from_micros(2_000), "ran out early: {took:?}");
        assert!(took < Duration::from_millis(200), "ran far past its bound: {took:?}");
    }
}
