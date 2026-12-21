//! SUBMITFEED-1: no trips to the compute queue that bring nothing back.
//!
//! With `LARP_NATIVE_COMPUTE_QUEUE=1` (`crate::queues::native`) a compute submission whose lists are
//! direct ones runs on the graphics queue between two fence handoffs, and still signals the compute
//! queue's fence. The graphics queue then waits for the compute queue, which has run nothing and only
//! waits for the graphics queue: about 0.1 ms of standing card each time (int95 captures, 21 Dec).
//!
//! * `LARP_QUEUE_TRIP_FOLD=1` ([`on`]): a wait of the graphics queue for a value of the compute
//!   queue's fence is put for the last value before it with work of the compute queue behind it
//!   ([`Fold`]). What lies between them is waits for the graphics queue's own earlier work, which that
//!   queue keeps by itself. A wait for the copy queue in between is looked at apart
//!   (`Host::folded_to`).
//! * `LARP_COMPUTE_ON_GRAPHICS=1`, or 16-digit program hashes joined by `,` ([`wanted`]): a compute
//!   list with one of these programs is made as a direct list, though a compute list would take it. For
//!   short lists the graphics queue stands still for anyway: [`SHORT`]. It turns the fold on too:
//!   without it such a list would only cost another trip.
//!
//! * `LARP_NATIVE_COMPUTE_RT` ([`builds`], on by default since 21 Dec, `0` turns it off): the compute list the layer records its ray-tracing builds
//!   into stays on the compute queue. The builds are recorded in the middle of the title's list, so it
//!   is handed over before its close and was made as a direct list: 0.35 ms of builds with the graphics
//!   queue to itself and 0.14 ms of trip, where they ran beside the G-buffer without
//!   `LARP_NATIVE_COMPUTE_QUEUE`.
//!
//! The first two are off by default, and none does anything with `LARP_NATIVE_COMPUTE_QUEUE=0`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};

const FOLD: &str = "LARP_QUEUE_TRIP_FOLD";
const BUILDS: &str = "LARP_NATIVE_COMPUTE_RT";
const PICK: &str = "LARP_COMPUTE_ON_GRAPHICS";

/// A program of each compute list the graphics queue stood still for from its begin to its end in every
/// frame of the int95 and int96 captures (card's time of the list, time the graphics queue stood).
/// Not 0e45e59e93b736e4 (0.2 ms): the graphics queue stands for it with ray reconstruction on (328 us)
/// and works beside it with it off, where moving it would add its time to the frame.
const SHORT: [&str; 2] = [
    // 16 us, 154 us
    "a1f6cdf8874960a9",
    // 122 to 199 us, 204 to 298 us
    "cabb87599722e59a",
];

#[cfg(test)]
thread_local! {
    /// [`wanted`]'s programs for this test thread (`None`: the switch as read).
    pub(crate) static TEST_PICKS: std::cell::Cell<Option<&'static [&'static str]>> = const { std::cell::Cell::new(None) };
    /// [`on`] for this test thread (`None`: the switch as read).
    pub(crate) static TEST_FOLD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `LARP_COMPUTE_ON_GRAPHICS`'s programs, and what of it is no hash.
fn parse(value: Option<&str>) -> (Vec<String>, Vec<String>) {
    match value.map(str::trim) {
        None | Some("" | "0" | "off" | "false" | "no") => Default::default(),
        Some("1" | "on" | "true" | "yes") => (SHORT.map(str::to_owned).to_vec(), Vec::new()),
        Some(list) => list
            .split([',', ';', '+'])
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .partition(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit())),
    }
}

fn picks() -> &'static [String] {
    static PICKS: OnceLock<Vec<String>> = OnceLock::new();
    PICKS.get_or_init(|| {
        let (picks, bad) = parse(std::env::var(PICK).ok().as_deref());
        if !bad.is_empty() {
            tracing::warn!("{PICK}: not 16-digit program hashes, left out: {}", bad.join(", "));
        }
        if picks.is_empty() {
            return picks;
        }
        if !crate::queues::native() {
            tracing::warn!("{PICK} does nothing without LARP_NATIVE_COMPUTE_QUEUE=1");
            return Vec::new();
        }
        tracing::info!(
            "host queues: compute lists with one of these programs run on the graphics queue ({PICK}; {FOLD} is on with it): {}",
            picks.join(", ")
        );
        picks
    })
}

/// Whether a compute list that sets title pipelines of these program `hashes` is to run on the
/// graphics queue.
#[cfg_attr(not(feature = "defer-lists"), allow(dead_code))]
pub(crate) fn wanted<'a>(mut hashes: impl Iterator<Item = &'a str>) -> bool {
    #[cfg(test)]
    if let Some(picks) = TEST_PICKS.get() {
        return hashes.any(|h| picks.contains(&h));
    }
    let picks = picks();
    !picks.is_empty() && hashes.any(|h| picks.iter().any(|p| p == h))
}

/// Whether [`wanted`] can say yes at all.
pub(crate) fn picking() -> bool {
    #[cfg(test)]
    if let Some(picks) = TEST_PICKS.get() {
        return !picks.is_empty();
    }
    !picks().is_empty()
}

/// `LARP_QUEUE_TRIP_FOLD`.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FOLD.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::donorsw::opt_in(FOLD);
        if asked && !crate::queues::native() {
            tracing::warn!("{FOLD}=1 does nothing without LARP_NATIVE_COMPUTE_QUEUE=1");
            return false;
        }
        let on = asked || picking();
        if on {
            tracing::info!("host queues: the graphics queue does not wait for signals of the compute queue with no work of it behind them ({FOLD}=1)");
        }
        on
    })
}

/// `LARP_NATIVE_COMPUTE_RT`: on unless set to an off word, and only with `LARP_NATIVE_COMPUTE_QUEUE` on.
#[cfg_attr(not(feature = "defer-lists"), allow(dead_code))]
pub(crate) fn builds() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = builds_chosen(crate::queues::native(), std::env::var_os(BUILDS).as_deref());
        if on {
            tracing::info!(
                "host queues: a compute list with ray-tracing builds of ours stays on the compute queue ({BUILDS}=1){}",
                larp_core::switch::default_note(BUILDS)
            );
        }
        on
    })
}

/// [`builds`] with the compute queue on or not (`native`) and the switch at `value` (`None`: unset).
fn builds_chosen(native: bool, value: Option<&std::ffi::OsStr>) -> bool {
    native && larp_core::switch::on_unless_off_in(BUILDS, value)
}

/// The compute queue's signals with work behind them that are kept.
const KEPT: usize = 512;

/// Which values of the compute queue's fence have work of that queue between them and the value before.
#[derive(Default)]
pub(crate) struct Fold {
    /// Raised before and after each `ExecuteCommandLists` on the queue, and what else must count as
    /// work: a signal between the two counts with it, and so does the next.
    works: AtomicU64,
    line: Mutex<Line>,
}

#[derive(Default)]
struct Line {
    /// [`Fold::works`] as the last signal found it.
    seen: u64,
    last: u64,
    /// Values with work behind them, rising.
    real: VecDeque<u64>,
}

impl Fold {
    /// Runs `f`, which gives the compute queue something the graphics queue has to wait for.
    pub(crate) fn work<R>(&self, f: impl FnOnce() -> R) -> R {
        self.works.fetch_add(1, SeqCst);
        let done = f();
        self.works.fetch_add(1, SeqCst);
        done
    }

    /// The queue's fence is signalled to `value` by `signal`, everything held for the queue sent.
    pub(crate) fn signal<R>(&self, value: u64, signal: impl FnOnce() -> R) -> R {
        let mut line = self.line.lock().unwrap_or_else(|e| e.into_inner());
        let before = self.works.load(SeqCst);
        let done = signal();
        if before != line.seen || self.works.load(SeqCst) != before {
            line.real.push_back(value);
            if line.real.len() > KEPT {
                line.real.pop_front();
            }
        }
        (line.seen, line.last) = (before, value);
        done
    }

    /// The least value a queue has to wait for that is to wait for `value` and keeps the order of the
    /// graphics queue's work by itself: `value` where that is not known.
    pub(crate) fn needed(&self, value: u64) -> u64 {
        let line = self.line.lock().unwrap_or_else(|e| e.into_inner());
        if value > line.last {
            return value;
        }
        let at = line.real.partition_point(|&r| r <= value);
        at.checked_sub(1).map_or(value, |i| line.real[i])
    }
}

/// Since the last report: waits left out, waits put for an earlier value.
static FOLDED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The same, since the start.
static TOTAL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The graphics queue was to wait for `asked` and waits for `needed`, if `waits`, or not at all.
pub(crate) fn folded(asked: u64, needed: u64, waits: bool) {
    FOLDED[usize::from(waits)].fetch_add(1, Relaxed);
    if TOTAL[usize::from(waits)].fetch_add(1, Relaxed) == 0 {
        let what = if waits { "put for an earlier value" } else { "left out" };
        tracing::info!("queue trip fold: ACTED: first wait of the graphics queue {what} (compute value {asked}, needed {needed})");
    }
}

/// The report's line, per frame.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let [out, earlier] = FOLDED.each_ref().map(|n| n.swap(0, Relaxed) as f64 / frames);
    let [all_out, all_earlier] = TOTAL.each_ref().map(|n| n.load(Relaxed));
    tracing::info!(
        "queue trip fold per frame: waits of the graphics queue left out {out:.1}, put for an earlier value {earlier:.1} \
         (since the start {all_out} and {all_earlier})"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn the_programs_are_the_known_ones_or_those_named() {
        for off in [None, Some(""), Some("0"), Some("off")] {
            assert_eq!(parse(off), Default::default(), "{off:?}");
        }
        assert_eq!(parse(Some("1")).0, SHORT);
        assert!(SHORT.iter().all(|h| parse(Some(h)) == (vec![(*h).to_owned()], vec![])));
        let (good, bad) = parse(Some("A1F6CDF8874960A9, 0e45, zz45e59e93b736e4"));
        assert_eq!(good, ["a1f6cdf8874960a9"]);
        assert_eq!(bad, ["0e45", "zz45e59e93b736e4"]);
    }

    /// Off (no switch in a test process) nothing is picked and nothing folds.
    #[test]
    fn off_by_default() {
        if std::env::var_os(FOLD).is_none() && std::env::var_os(PICK).is_none() {
            assert!(!on() && !picking() && !wanted(SHORT.into_iter()));
        }
        TEST_PICKS.set(Some(&["a1f6cdf8874960a9"]));
        assert!(picking() && wanted(["0", "a1f6cdf8874960a9"].into_iter()) && !wanted(["0"].into_iter()));
        TEST_PICKS.set(None);
    }

    /// `LARP_NATIVE_COMPUTE_RT` is on unset (21 Dec), off at an off word, and inert without the compute queue.
    #[test]
    fn builds_stay_on_the_compute_queue_unless_switched_off() {
        let chosen = |native, value: Option<&str>| builds_chosen(native, value.map(std::ffi::OsStr::new));
        for on in [None, Some("1"), Some("on")] {
            assert!(chosen(true, on), "{on:?}");
        }
        for off in ["0", "off", "no"] {
            assert!(!chosen(true, Some(off)), "{off:?}");
        }
        for any in [None, Some("1"), Some("0")] {
            assert!(!chosen(false, any), "LARP_NATIVE_COMPUTE_QUEUE=0: inert at {any:?}");
        }
    }

    /// The set measured 21 Dec as the program reads it, each case in a process of its own: with nothing
    /// set the compute queue (where the build has written-down lists) and the builds on it are on and
    /// no mesh prepass runs.
    #[test]
    fn the_set_of_21_dec_is_on_unset() {
        crate::pipeline::isolated_pipeline_test(&[], || {
            assert_eq!(crate::queues::native(), cfg!(feature = "defer-lists"));
            assert_eq!(builds(), cfg!(feature = "defer-lists"));
            assert!(!crate::pipeline::prepass_on(), "no mesh prepass");
            assert_eq!(larp_shader::emit::static_view_promo(), larp_shader::emit::STATIC_VIEWS_ALL);
            assert!(!on() && !picking(), "no part of the set");
        });
    }

    #[test]
    fn explicit_values_give_the_old_behaviour() {
        let old = [
            ("LARP_NATIVE_COMPUTE_QUEUE", "0"),
            ("LARP_NATIVE_COMPUTE_RT", "0"),
            ("LARP_STATIC_VIEW_PROMO", "0"),
            ("LARP_MESH_PREPASS", "1"),
        ];
        crate::pipeline::isolated_pipeline_test(&old, || {
            assert!(!crate::queues::native() && !builds());
            assert!(crate::pipeline::prepass_on());
            assert_eq!(larp_shader::emit::static_view_promo(), larp_shader::emit::STATIC_VIEWS_OFF);
        });
    }

    #[test]
    fn builds_asked_for_without_the_compute_queue_are_inert() {
        let env = [("LARP_NATIVE_COMPUTE_QUEUE", "0"), ("LARP_NATIVE_COMPUTE_RT", "1")];
        crate::pipeline::isolated_pipeline_test(&env, || assert!(!crate::queues::native() && !builds()));
    }

    #[test]
    fn builds_alone_can_be_switched_off() {
        crate::pipeline::isolated_pipeline_test(&[("LARP_NATIVE_COMPUTE_RT", "0")], || {
            assert_eq!(crate::queues::native(), cfg!(feature = "defer-lists"));
            assert!(!builds());
        });
    }

    #[test]
    fn a_signal_with_nothing_behind_it_needs_the_one_before() {
        let fold = Fold::default();
        fold.signal(1, || {});
        assert_eq!(fold.needed(1), 1, "nothing known before it: as asked");
        fold.work(|| {});
        fold.signal(2, || {});
        fold.signal(3, || {});
        fold.signal(4, || {});
        fold.work(|| {});
        fold.signal(5, || {});
        assert_eq!([2, 3, 4, 5].map(|v| fold.needed(v)), [2, 2, 2, 5]);
        assert_eq!(fold.needed(6), 6, "not signalled yet");
        // Work another thread sends while the fence is signalled counts for it and for the next.
        fold.signal(6, || fold.work(|| {}));
        fold.signal(7, || {});
        fold.signal(8, || {});
        assert_eq!([6, 7, 8].map(|v| fold.needed(v)), [6, 7, 7]);
        // Begun before the signal, ended after it: the same.
        fold.works.fetch_add(1, SeqCst);
        fold.signal(9, || {});
        fold.works.fetch_add(1, SeqCst);
        fold.signal(10, || {});
        assert_eq!([9, 10].map(|v| fold.needed(v)), [9, 10]);
    }

    #[test]
    fn values_no_longer_kept_are_waited_for_as_asked() {
        let fold = Fold::default();
        for v in 1..=KEPT as u64 + 10 {
            fold.work(|| {});
            fold.signal(v, || {});
        }
        assert_eq!(fold.needed(3), 3);
        assert_eq!(fold.needed(400), 400);
    }

    /// Two queues given the same random work, waits and signals, with the graphics queue's waits as
    /// asked and as folded: whatever is behind such a wait has the same work done before it.
    #[test]
    fn what_a_wait_puts_first_stays_first() {
        fn run(seed: u64, needed: impl Fn(&Fold, u64) -> u64) -> bool {
            let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
            let mut rnd = |n: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x % n
            };
            let fold = Fold::default();
            // Per queue what is done before its next work, as asked [0] and folded [1]; per fence value.
            let mut done: [[BTreeSet<u32>; 2]; 2] = Default::default();
            let mut fences: [Vec<[BTreeSet<u32>; 2]>; 2] = Default::default();
            for work in 0..60 {
                let q = rnd(2) as usize;
                match rnd(3) {
                    0 => {
                        let mut give = || done[q].iter_mut().for_each(|d| _ = d.insert(work));
                        if q == 1 { fold.work(give) } else { give() }
                    }
                    1 => {
                        fences[q].push(done[q].clone());
                        if q == 1 {
                            fold.signal(fences[1].len() as u64, || {});
                        }
                    }
                    _ if !fences[1 - q].is_empty() => {
                        let asked = 1 + rnd(fences[1 - q].len() as u64);
                        let put = if q == 0 { needed(&fold, asked) } else { asked };
                        for (d, v) in [asked, put].into_iter().enumerate() {
                            let more = fences[1 - q][v as usize - 1][d].clone();
                            done[q][d].extend(more);
                        }
                    }
                    _ => {}
                }
                if done[0][0] != done[0][1] {
                    return false;
                }
            }
            true
        }
        assert!((1..2000).all(|seed| run(seed, Fold::needed)));
        // Must fail: one value further back than the fold allows.
        assert!(!(1..2000).all(|seed| run(seed, |f, v| f.needed(f.needed(v).saturating_sub(1).max(1)))));
    }
}
