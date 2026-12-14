//! `LARP_BURST_LOGS` (launch; default off, everything as before): port of larpcity #4910
//! (vfrcp's fork, GPL-3.0): the logs the pass over the buffer views shaders pick by index reads
//! (`crate::draw` `heap_buffers`) keep a streaming burst.
//!
//! That pass reads the changes since its last pass (`descriptor::stage::changes_in`, the host
//! copies changed; `descriptor::ended_in`, views a release ended). When a log has lost entries it
//! looks at every buffer slot of the heap: 83,000-95,000 slots, about 0.1 s (1.3 s at load, the
//! reporter of larpcity #3919, EXA). A burst while aiming (#3919: about 2,700 placed textures,
//! 14,000-16,000 streamed buffers, 34,000-42,000 views a frame, 5-7 frames) tells far more than
//! the 4,096 changes / 16,384 ended views the logs kept.
//!
//! With the switch both logs keep 262,144 (6 MiB + 4 MiB when full). `met_since`, asked under the
//! log's lock at every staged view a recording thread checks, reads at most the last 4,096
//! changes and answers true past them, which is what the 4,096-entry log answered: its answers
//! and its cost are those of the old log. A larger gap still falls back to every slot.
//!
//! Exactness: what a slot shows is unchanged; the pass hears of every change in the burst
//! instead of looking at every slot (which finds the same slots and more).
//!
//! The fork's own number: none beyond #3919's 0.1-1.3 s per full pass (EXA).

use std::collections::VecDeque;

/// The changes log with the switch.
pub(crate) const LOG: usize = 1 << 18;
/// The ended-views log with the switch.
pub(crate) const ENDED_LOG: usize = 1 << 18;

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the switch is on (read once).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_BURST_LOGS");
        if on {
            tracing::info!("LARP_BURST_LOGS: the heap pass's change logs keep 262,144 entries (#4910)");
        }
        on
    })
}

/// Adds `change` (count, start, end) to `log`, which keeps the last `cap`.
pub(crate) fn log_change(log: &mut VecDeque<(u64, u64, u64)>, change: (u64, u64, u64), cap: usize) {
    while log.len() >= cap {
        log.pop_front();
    }
    log.push_back(change);
}

/// Whether a change told after `stamp` met `[start, end)` in `log`; true too if the log no
/// longer has them all, or (with `look`, the old log's size) if more than `look` were told since:
/// the old log's answer then.
pub(crate) fn met_in(log: &VecDeque<(u64, u64, u64)>, stamp: u64, (start, end): (u64, u64), look: Option<u64>) -> bool {
    look.is_some_and(|look| log.back().is_some_and(|c| c.0.saturating_sub(stamp) > look))
        || log.front().is_some_and(|c| c.0 > stamp + 1)
        || log.iter().rev().take_while(|c| c.0 > stamp).any(|c| c.1 < end && start < c.2)
}

/// The ranges changed with counts in `(after, upto]`; `None` if `log` no longer has them all
/// (as `descriptor::stage::changes_in`).
#[cfg(test)]
fn changes_from(log: &VecDeque<(u64, u64, u64)>, after: u64, upto: u64) -> Option<Vec<(u64, u64)>> {
    if upto <= after {
        return Some(Vec::new());
    }
    if log.front().is_none_or(|c| c.0 > after + 1) {
        return None;
    }
    Some(log.iter().rev().skip_while(|c| c.0 > upto).take_while(|c| c.0 > after).map(|c| (c.1, c.2)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A burst of 4 x 4,096 changes: the old log (planted: cap 4,096) loses them and the pass
    /// would look at every slot; the burst log keeps them all. `met_in` with the burst log gives
    /// the old log's answers. Must fail without the switch: the old cap returns `None`.
    #[test]
    fn burst_logs_keep_a_burst_and_met_answers_as_before() {
        let burst = 4 * 4096u64;
        let fill = |cap: usize| {
            let mut log = VecDeque::new();
            for seq in 1..=burst {
                log_change(&mut log, (seq, seq << 8, (seq << 8) + 16), cap);
            }
            log
        };
        let old = fill(4096);
        let new = fill(LOG);
        assert_eq!(changes_from(&old, 0, burst), None, "the old log lost the burst: every slot");
        assert_eq!(changes_from(&new, 0, burst).map(|v| v.len() as u64), Some(burst));
        // met: the same answers as the old log for every stamp and a range in and out.
        for stamp in [0, 1, burst - 4097, burst - 4096, burst - 4095, burst - 100, burst - 1, burst] {
            for range in [(1, 2), ((burst - 50) << 8, ((burst - 50) << 8) + 1), (stamp << 8, (stamp << 8) + 16)] {
                assert_eq!(met_in(&new, stamp, range, Some(4096)), met_in(&old, stamp, range, None), "stamp {stamp} range {range:?}");
            }
        }
        // Without the look bound (planted) the burst log answers differently for a stale stamp.
        assert_ne!(met_in(&new, burst - 4097, (1, 2), None), met_in(&old, burst - 4097, (1, 2), None));
        // Full: the oldest go, an ask from before them is told so.
        let mut log = new;
        for seq in burst + 1..=LOG as u64 + 10 {
            log_change(&mut log, (seq, seq << 8, (seq << 8) + 16), LOG);
        }
        assert_eq!(log.len(), LOG);
        assert_eq!(changes_from(&log, 9, LOG as u64 + 10), None);
    }
}
