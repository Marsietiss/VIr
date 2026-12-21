//! `LARP_PACE_COUNT=1` (off otherwise; counts only, nothing is changed): what is left in the
//! submitting threads' way, as one line beside the five-second frame report, to size the next cuts
//! of the pacing design:
//!
//! - the signals put on the host queues, by why: a submission's end, a mark between its groups,
//!   behind the layer's sends; and the card clock's own, by why the clock is there although
//!   `LARP_LAZY_CARD_CLOCK=1` ([`Clock`]);
//! - the copy fence polls under the submission lock (`crate::copywait`);
//! - the timed sleeps of a thread that waits for a list to be translated (`crate::list::thin`), on
//!   the title's threads and on others, and the time such a thread translated itself;
//! - the waits at the heap pass gate (`crate::draw`), on the threads that translate and on others.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::donorsw::opt_in("LARP_PACE_COUNT");
        if on {
            tracing::info!("LARP_PACE_COUNT=1: signals, copy fence polls, translation waits and heap pass gate waits are counted");
        }
        on
    })
}

/// Why the card's clock signals behind a send.
#[derive(Clone, Copy)]
pub(crate) enum Clock {
    /// An overlay panel is shown.
    Shown = 0,
    /// None is, but one was: the clock stays once it is made (`Host::card_clock`).
    Kept = 1,
    /// `LARP_LAZY_CARD_CLOCK` is off (or a diagnostics build): always there.
    Always = 2,
}

/// Times, microseconds, the longest.
struct Sum([AtomicU64; 3]);

impl Sum {
    const fn new() -> Self {
        Sum([const { AtomicU64::new(0) }; 3])
    }

    fn add(&self, took: Duration) {
        let us = took.as_micros() as u64;
        self.0[0].fetch_add(1, Relaxed);
        self.0[1].fetch_add(us, Relaxed);
        self.0[2].fetch_max(us, Relaxed);
    }

    fn take(&self) -> [u64; 3] {
        self.0.each_ref().map(|c| c.swap(0, Relaxed))
    }
}

/// Per host queue: signals of its fence, of those group marks and those behind sends.
static SIGNALS: [[AtomicU64; 3]; 2] = [const { [const { AtomicU64::new(0) }; 3] }; 2];
/// Per host queue and [`Clock`].
static CLOCKS: [[AtomicU64; 3]; 2] = [const { [const { AtomicU64::new(0) }; 3] }; 2];
static POLLS: Sum = Sum::new();
/// On the title's (and other) threads, then on those that translate.
static SLEEPS: [Sum; 2] = [const { Sum::new() }; 2];
/// Sleeps that ran to their time, with nothing told.
static RAN_OUT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Lists (or parts) a waiting thread translated itself.
static OWN: [Sum; 2] = [const { Sum::new() }; 2];
static GATE: [Sum; 2] = [const { Sum::new() }; 2];

fn note(cell: &AtomicU64) {
    if on() {
        cell.fetch_add(1, Relaxed);
    }
}

/// A signal of host queue `queue`'s fence.
pub(crate) fn signal(queue: usize) {
    note(&SIGNALS[queue][0]);
}

/// Of those, one between the groups of a submission.
pub(crate) fn mark(queue: usize) {
    note(&SIGNALS[queue][1]);
}

/// Of those, one behind the layer's sends.
pub(crate) fn after_sends(queue: usize) {
    note(&SIGNALS[queue][2]);
}

/// A signal of the clock's fence on host queue `queue`.
pub(crate) fn clock(queue: usize, why: impl FnOnce() -> Clock) {
    if on() {
        CLOCKS[queue][why() as usize].fetch_add(1, Relaxed);
    }
}

/// The copy queue's fence was polled for `took`.
pub(crate) fn polled(took: Duration) {
    if on() {
        POLLS.add(took);
    }
}

/// The time, with the switch on.
pub(crate) fn began() -> Option<Instant> {
    on().then(Instant::now)
}

/// A thread that waits for a translation slept since `began`; `ran_out`: to the sleep's end.
pub(crate) fn slept(began: Option<Instant>, ours: bool, ran_out: bool) {
    if let Some(began) = began {
        SLEEPS[usize::from(ours)].add(began.elapsed());
        RAN_OUT[usize::from(ours)].fetch_add(u64::from(ran_out), Relaxed);
    }
}

/// It translated since `began` in place of waiting.
pub(crate) fn translated(began: Option<Instant>, ours: bool) {
    if let Some(began) = began {
        OWN[usize::from(ours)].add(began.elapsed());
    }
}

/// A recorder stood at the heap pass gate for `waited` (counted from where `crate::draw` does).
pub(crate) fn gate(waited: Duration) {
    if on() {
        GATE[usize::from(crate::list::thread_translates())].add(waited);
    }
}

/// The line, over `frames` frames; none with the switch off.
pub(crate) fn line(frames: f64) -> Option<String> {
    if !on() || frames <= 0.0 {
        return None;
    }
    let take = |c: &[AtomicU64; 3]| c.each_ref().map(|c| c.swap(0, Relaxed));
    Some(said(&Taken {
        signals: SIGNALS.each_ref().map(take),
        clocks: CLOCKS.each_ref().map(take),
        polls: POLLS.take(),
        sleeps: SLEEPS.each_ref().map(Sum::take),
        ran_out: RAN_OUT.each_ref().map(|c| c.swap(0, Relaxed)),
        own: OWN.each_ref().map(Sum::take),
        gate: GATE.each_ref().map(Sum::take),
    }, frames))
}

struct Taken {
    signals: [[u64; 3]; 2],
    clocks: [[u64; 3]; 2],
    polls: [u64; 3],
    sleeps: [[u64; 3]; 2],
    ran_out: [u64; 2],
    own: [[u64; 3]; 2],
    gate: [[u64; 3]; 2],
}

fn said(t: &Taken, frames: f64) -> String {
    let per = |n: u64| n as f64 / frames;
    let sum = |[n, us, most]: [u64; 3]| {
        format!("{:.1} of {:.3} ms, the longest {:.2} ms", per(n), us as f64 / 1e3 / frames, most as f64 / 1e3)
    };
    let queue = |q: usize| {
        let [all, marks, sends] = t.signals[q];
        let [shown, kept, always] = t.clocks[q];
        format!(
            "{:.1} signals ({:.1} at a submission's end, {:.1} between its groups, {:.1} behind sends) and {:.1} of the clock's \
             (a panel shown {:.1}, none shown but the clock kept {:.1}, not lazy {:.1})",
            per(all),
            per(all.saturating_sub(marks + sends)),
            per(marks),
            per(sends),
            per(shown + kept + always),
            per(shown),
            per(kept),
            per(always),
        )
    };
    let waits = |i: usize| {
        format!(
            "{} asleep ({:.1} to the sleep's end), {} translating itself",
            sum(t.sleeps[i]),
            per(t.ran_out[i]),
            sum(t.own[i])
        )
    };
    format!(
        "pace counts (LARP_PACE_COUNT=1), a frame: graphics queue {}; compute queue {}; copy fence polls under the \
         submission lock {}; waits for a list's translation on the title's threads {}, on translating threads {}; \
         waits at the heap pass gate on translating threads {}, on others {}",
        queue(crate::queues::GRAPHICS),
        queue(crate::queues::COMPUTE),
        sum(t.polls),
        waits(0),
        waits(1),
        sum(t.gate[1]),
        sum(t.gate[0]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_names_each_count_a_frame() {
        let l = said(
            &Taken {
                signals: [[100, 20, 10], [40, 0, 0]],
                clocks: [[0, 30, 0], [0, 0, 8]],
                polls: [20, 11_000, 300],
                sleeps: [[30, 25_000, 2_100], [0; 3]],
                ran_out: [5, 0],
                own: [[10, 4_000, 900], [0; 3]],
                gate: [[0; 3], [70, 131_000, 5_000]],
            },
            10.0,
        );
        for part in [
            "graphics queue 10.0 signals (7.0 at a submission's end, 2.0 between its groups, 1.0 behind sends) and 3.0 of the clock's",
            "none shown but the clock kept 3.0",
            "compute queue 4.0 signals (4.0 at",
            "not lazy 0.8",
            "polls under the submission lock 2.0 of 1.100 ms, the longest 0.30 ms",
            "on the title's threads 3.0 of 2.500 ms, the longest 2.10 ms asleep (0.5 to the sleep's end), 1.0 of 0.400 ms",
            "gate on translating threads 7.0 of 13.100 ms, the longest 5.00 ms, on others 0.0",
        ] {
            assert!(l.contains(part), "{part}\n{l}");
        }
    }

    #[test]
    fn a_sum_is_taken_once() {
        let s = Sum::new();
        s.add(Duration::from_micros(100));
        s.add(Duration::from_micros(300));
        assert_eq!(s.take(), [2, 400, 300]);
        assert_eq!(s.take(), [0; 3]);
    }

    /// Unset (as in tests): no line, no clock read, nothing counted.
    #[test]
    fn off_counts_nothing() {
        if std::env::var_os("LARP_PACE_COUNT").is_some() {
            return;
        }
        assert!(began().is_none());
        signal(0);
        mark(0);
        after_sends(1);
        clock(0, || panic!("the reason was asked"));
        polled(Duration::from_millis(1));
        slept(began(), false, true);
        translated(began(), true);
        gate(Duration::from_millis(1));
        assert_eq!(line(10.0), None);
        assert!(SIGNALS.iter().flatten().chain(CLOCKS.iter().flatten()).chain(&RAN_OUT).all(|c| c.load(Relaxed) == 0));
        assert!([&POLLS].into_iter().chain(&SLEEPS).chain(&OWN).chain(&GATE).all(|s| s.take() == [0; 3]));
    }
}
