//! CARD-SEAMS (Pro 6, 19 Dec): the card's idle time between host lists, and two switches that cut
//! the call boundaries behind it. Both off unless `=1`; runtime-only (no shader, no pipeline).
//!
//! What was measured (int56 card-time run pc5-rv56-ct, 60 s): the graphics queue stood 2.3 ms a
//! frame "sent and not begun" in about 50 stretches, ~45 us each, before submissions it had been
//! sent some 13 ms earlier and with no wait put on the queue; between two lists of one call only
//! ~5 us each, most of which is the timestamps' own read-back. So the price is the call boundary
//! (an `ExecuteCommandLists` call ended by a fence `Signal`, which the card reaches only when all
//! work ahead of it has drained), not the list boundary. `LARP_JOIN_SENDS` was on, and still the
//! log said "73.9 calls for 73.9 sends": nothing was joined, for three reasons:
//!
//! 1. the card's clock signals its own fence behind each of our sends (`Host::card_sent`) unless
//!    `LARP_JOIN_SENDS_CLOCK=1` (or `LARP_QUEUE_FENCE_PACK=1`) owes it; with the overlay shown,
//!    `LARP_LAZY_CARD_CLOCK=1` does not take the clock away;
//! 2. our layer lists ahead of a title submission are sent as leaving states to their call's end
//!    (`sendjoin::Leaves::States`: buffers they copied into decay to the common state only there),
//!    so where sends do join, a call still ends behind each of them;
//! 3. the layer's sends are followed by a signal of their own (`Host::sends_signal`), the value
//!    the compute queue's later lists wait for, so they never share the title lists' call.
//!
//! `LARP_SEAM_SEAL=1` answers 2: the layer's lists that leave states (readback objects' bytes up,
//! card copies brought up to date, copies between card copies) end in explicit transitions of
//! every buffer they wrote or read by copy back to the common state, and a UAV barrier where a
//! pass wrote: what the call's end would do (decay, with its flush), done by the list itself. They
//! then leave nothing ([`crate::sendjoin::Leaves::Nothing`]) and may share a call with what follows.
//!
//! `LARP_SENDS_SIGNAL_FOLD=1` answers 3 for graphics submissions: no signal behind the layer's
//! sends; the value the compute queue goes behind is the submission's own last signal, made under
//! the same submission lock right after its lists. Compute lists sent later then wait for the
//! graphics submission's lists too, not only its sends (later, never earlier: always safe; the
//! compute queue stands most of the frame anyway). A compute submission's own sends keep their
//! signal: its lists need them before its end.
//!
//! The proof line ([`line`], with either switch set to anything, `0` too, for the count to compare
//! with): per frame and per host queue the title submissions, `ExecuteCommandLists` calls and their
//! lists, our fence signals (submission ends and group marks, after sends, folded away), the
//! clock's signals, the waits put on the queue, and the sends sealed; with `LARP_CARD_TIMES` on the
//! graphics queue's time between lists in the same window and its parts.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `LARP_SEAM_SEAL`.
pub(crate) fn seal() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::donorsw::opt_in("LARP_SEAM_SEAL");
        if on {
            tracing::info!(
                "the layer's lists ahead of a submission end with their buffers back in the common state and may share a call (LARP_SEAM_SEAL=1; CARD-SEAMS)"
            );
        }
        on
    })
}

/// `LARP_SENDS_SIGNAL_FOLD`.
pub(crate) fn fold() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::donorsw::opt_in("LARP_SENDS_SIGNAL_FOLD");
        if on {
            tracing::info!(
                "no signal behind the layer's sends of a graphics submission: the compute queue goes behind the submission's own (LARP_SENDS_SIGNAL_FOLD=1; CARD-SEAMS)"
            );
        }
        on
    })
}

/// Whether the counts are kept and the line written: either switch set to anything.
pub(crate) fn counted() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| {
        std::env::var_os("LARP_SEAM_SEAL").is_some() || std::env::var_os("LARP_SENDS_SIGNAL_FOLD").is_some()
    })
}

/// What [`Leaves`](crate::sendjoin::Leaves) a layer list that would leave states leaves: with
/// the switch it was sealed ([`sealed`] counts it).
pub(crate) fn leaves(sealed: bool) -> crate::sendjoin::Leaves {
    if sealed { crate::sendjoin::Leaves::Nothing } else { crate::sendjoin::Leaves::States }
}

const SUBMISSIONS: usize = 0;
const CALLS: usize = 1;
const LISTS: usize = 2;
const SIGNALS: usize = 3;
const AFTER_SENDS: usize = 4;
const FOLDED: usize = 5;
const CLOCK: usize = 6;
const WAITS: usize = 7;
const SEALED: usize = 8;
const KINDS: usize = 9;

static COUNTS: [[AtomicU64; KINDS]; 2] = [const { [const { AtomicU64::new(0) }; KINDS] }; 2];

fn add(queue: usize, kind: usize, n: u64) {
    if counted() && queue < 2 {
        COUNTS[queue][kind].fetch_add(n, Relaxed);
    }
}

/// A title submission is prepared for host queue `queue`.
pub(crate) fn submission(queue: usize) {
    add(queue, SUBMISSIONS, 1);
}

/// An `ExecuteCommandLists` call of `lists` lists on host queue `queue`.
pub(crate) fn call(queue: usize, lists: usize) {
    add(queue, CALLS, 1);
    add(queue, LISTS, lists as u64);
}

/// A signal of the host queue's own fence (`Host::signal`).
pub(crate) fn signal(queue: usize) {
    add(queue, SIGNALS, 1);
}

/// Of those, one behind the layer's sends (`Host::sends_signal`).
pub(crate) fn after_sends(queue: usize) {
    add(queue, AFTER_SENDS, 1);
}

/// A signal behind the layer's sends left out (`LARP_SENDS_SIGNAL_FOLD`).
pub(crate) fn folded(queue: usize) {
    add(queue, FOLDED, 1);
}

/// A signal of the card clock's own fence.
pub(crate) fn clock(queue: usize) {
    add(queue, CLOCK, 1);
}

/// A wait for the other queue put on host queue `queue`.
pub(crate) fn wait(queue: usize) {
    add(queue, WAITS, 1);
}

/// A layer list sealed (`LARP_SEAM_SEAL`) and sent to `queue`.
pub(crate) fn sealed(queue: usize) {
    add(queue, SEALED, 1);
}

/// The graphics queue's time between lists in the card-time report's window, ms a frame (as f64
/// bits): all of it, sent and not begun, inside one submission, the read-backs; and the gaps a frame.
static BETWEEN: [AtomicU64; 5] = [const { AtomicU64::new(u64::MAX) }; 5];

/// `crate::cardzones::report`'s graphics queue figures, for [`line`].
pub(crate) fn between(all: f64, sent: f64, inside: f64, read_backs: f64, gaps: f64) {
    if counted() {
        for (cell, v) in BETWEEN.iter().zip([all, sent, inside, read_backs, gaps]) {
            cell.store(v.to_bits(), Relaxed);
        }
    }
}

/// The line the frame report carries (every report, ~5 s): see the module's notes.
pub(crate) fn line(frames: f64) -> Option<String> {
    if !counted() || frames <= 0.0 {
        return None;
    }
    let take = |q: usize, k: usize| COUNTS[q][k].swap(0, Relaxed) as f64 / frames;
    let queue = |q: usize| {
        let [s, c, l, g, a, f, k, w, z] = [
            take(q, SUBMISSIONS),
            take(q, CALLS),
            take(q, LISTS),
            take(q, SIGNALS),
            take(q, AFTER_SENDS),
            take(q, FOLDED),
            take(q, CLOCK),
            take(q, WAITS),
            take(q, SEALED),
        ];
        format!(
            "{s:.1} title submissions, {c:.1} calls of {l:.1} lists, {g:.1} fence signals ({a:.1} behind sends, {f:.1} folded away), \
             {k:.1} clock signals, {w:.1} waits for the other queue, {z:.1} sealed sends"
        )
    };
    let (graphics, compute) = (queue(crate::queues::GRAPHICS), queue(crate::queues::COMPUTE));
    let card = {
        let v: Vec<u64> = BETWEEN.iter().map(|c| c.swap(u64::MAX, Relaxed)).collect();
        if v[0] == u64::MAX {
            String::new()
        } else {
            let f = |i: usize| f64::from_bits(v[i]);
            format!(
                "; graphics queue between lists {:.3} ms a frame in {:.1} gaps (sent and not begun {:.3}, inside one submission {:.3}, \
                 timestamps' read-backs {:.3})",
                f(0),
                f(4),
                f(1),
                f(2),
                f(3)
            )
        }
    };
    Some(format!(
        "card seams per frame (LARP_SEAM_SEAL={}, LARP_SENDS_SIGNAL_FOLD={}, LARP_JOIN_SENDS={}, clock owed={}): graphics: {graphics}; compute: {compute}{card}",
        u8::from(seal()),
        u8::from(fold()),
        u8::from(crate::sendjoin::on()),
        u8::from(crate::sendjoin::clock_on()),
    ))
}

#[cfg(test)]
mod tests {
    /// Sealed lists leave nothing to their call's end, unsealed ones leave states. Must fail: a
    /// rule that let an unsealed list join (`Nothing` for both) is caught.
    #[test]
    fn only_sealed_lists_leave_nothing() {
        use crate::sendjoin::Leaves;
        assert_eq!(super::leaves(true), Leaves::Nothing);
        assert_eq!(super::leaves(false), Leaves::States);
        let planted = |_: bool| Leaves::Nothing;
        assert_ne!(planted(false), super::leaves(false), "the planted rule must be caught");
    }
}
