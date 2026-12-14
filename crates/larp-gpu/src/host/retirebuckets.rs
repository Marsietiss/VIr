//! `LARP_RETIRE_BUCKETS=1` (launch, off by default): the objects let go
//! while a submission may still use them wait in one bucket per submission
//! number instead of one list ([`super::retire`], [`super::retire_release`]).
//! The title's threads read the number before they take the lock, so arrival
//! order is nearly but not quite sorted; the list is taken whole and split
//! on every [`super::bury`] (each submission) with the lock held, while
//! title threads wait to retire. Here a push goes to the newest bucket (or
//! one of its own) and a drain takes only the finished buckets from the
//! front. Entries leave in submission order, ties in arrival order (the
//! list's leave in arrival order); emptied buckets are kept for reuse (at
//! most [`RetirementQueue::SPARE`]).
//!
//! Ported by hand from RicerBoy/DropItLikeItsHot b01eee1d2 (dilih-stable
//! 1.4.1, `crates/larp-gpu/src/host/retirebuckets.rs`, GPL-3.0;
//! CREDITS.md), which has it from the Atlas package's C11 (after Darner's
//! retirement buckets, Darner #274; GPL-3.0-or-later). Off by default there
//! and here.
//!
//! Ours beside theirs: our retirement keeps a count of what waits
//! (`RETIRED_QUEUED`, changed under the list's lock) and checks under that
//! lock that the submission has not finished meanwhile; the buckets do both
//! under their own locks ([`Buckets`]), and the submit window's batches
//! (`stamp_ready_retirements`) go into them too. With the switch on, a line
//! every 30 s at most says the drains' lock hold and the retiring threads'
//! lock waits.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use super::{ReleaseEntry, Retired};

const NAME: &str = "LARP_RETIRE_BUCKETS";

/// Whether `LARP_RETIRE_BUCKETS` is on (the switch words of
/// `larp_core::switch`; read once, logged once; a test's override first).
pub(super) fn on() -> bool {
    #[cfg(test)]
    if let Some(v) = larp_core::switch::override_raw(NAME) {
        return larp_core::switch::on_value(NAME, v.as_deref());
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on(NAME);
        if on {
            tracing::info!(
                "LARP_RETIRE_BUCKETS (off by default): retired objects wait in one bucket per submission (DropItLikeItsHot 1.4.1, Atlas C11)"
            );
        }
        on
    })
}

/// Retired objects by the submission number they wait for.
pub(super) struct RetirementQueue<T> {
    buckets: std::collections::BTreeMap<u64, Vec<T>>,
    spare: Vec<Vec<T>>,
    len: usize,
}

impl<T> RetirementQueue<T> {
    const SPARE: usize = 64;

    const fn new() -> Self {
        Self { buckets: std::collections::BTreeMap::new(), spare: Vec::new(), len: 0 }
    }

    fn push(&mut self, at: u64, object: T) {
        self.len += 1;
        // Most pushes are for the newest number.
        if let Some(mut last) = self.buckets.last_entry()
            && *last.key() == at
        {
            last.get_mut().push(object);
            return;
        }
        let spare = &mut self.spare;
        self.buckets.entry(at).or_insert_with(|| spare.pop().unwrap_or_default()).push(object);
    }

    fn len(&self) -> usize {
        self.len
    }

    /// Moves the entries waiting for submissions up to `finished` to `done`,
    /// in submission order, without dropping them here. How many.
    fn take_ready(&mut self, finished: u64, done: &mut Vec<(u64, T)>) -> usize {
        let before = self.len;
        while let Some(first) = self.buckets.first_entry() {
            if *first.key() > finished {
                break;
            }
            let (at, mut bucket) = first.remove_entry();
            self.len -= bucket.len();
            done.extend(bucket.drain(..).map(|object| (at, object)));
            if self.spare.len() < Self::SPARE {
                self.spare.push(bucket);
            }
        }
        before - self.len
    }
}

type Release = (usize, Box<dyn std::any::Any + Send>);

/// The two bucket queues, in place of `super::RETIRED` and
/// `super::RETIRED_RELEASE`. `finished` and `queued` are the host's
/// `FINISHED` and `RETIRED_QUEUED` (a test's own): as the lists do, a push
/// checks under the queue's lock that its submission has not finished, and
/// the count changes under that lock.
pub(super) struct Buckets {
    retired: Mutex<RetirementQueue<Retired>>,
    release: Mutex<RetirementQueue<Release>>,
}

/// The host's.
pub(super) static BUCKETS: Buckets = Buckets::new();

/// The drains' lock hold (calls, sum, most, ns) and the retiring threads'
/// lock waits (count, sum, most, ns), since the last line.
static BURY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static WAIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn count_time(a: &[AtomicU64; 3], since: std::time::Instant) {
    let ns = u64::try_from(since.elapsed().as_nanos()).unwrap_or(u64::MAX);
    a[0].fetch_add(1, Ordering::Relaxed);
    a[1].fetch_add(ns, Ordering::Relaxed);
    a[2].fetch_max(ns, Ordering::Relaxed);
}

impl Buckets {
    pub(super) const fn new() -> Self {
        Self { retired: Mutex::new(RetirementQueue::new()), release: Mutex::new(RetirementQueue::new()) }
    }

    /// [`super::retire`]'s wait, in the bucket of submission `at`. The
    /// objects back, to be dropped by the caller outside the lock, if that
    /// submission finished meanwhile.
    pub(super) fn retire(
        &self,
        at: u64,
        objects: Vec<Retired>,
        finished: &AtomicU64,
        queued: &AtomicUsize,
    ) -> Vec<Retired> {
        let asked = std::time::Instant::now();
        let mut q = self.retired.lock().unwrap_or_else(|e| e.into_inner());
        count_time(&WAIT, asked);
        if at <= finished.load(Ordering::SeqCst) {
            return objects;
        }
        queued.fetch_add(objects.len(), Ordering::SeqCst);
        for object in objects {
            q.push(at, object);
        }
        Vec::new()
    }

    /// [`super::retire_release`]'s wait, as [`Buckets::retire`]; the entries'
    /// own numbers are replaced by `at`.
    pub(super) fn retire_release(
        &self,
        at: u64,
        entries: Vec<ReleaseEntry>,
        finished: &AtomicU64,
        queued: &AtomicUsize,
    ) -> Vec<ReleaseEntry> {
        let asked = std::time::Instant::now();
        let mut q = self.release.lock().unwrap_or_else(|e| e.into_inner());
        count_time(&WAIT, asked);
        if at <= finished.load(Ordering::SeqCst) {
            return entries;
        }
        queued.fetch_add(entries.len(), Ordering::SeqCst);
        for (_, bytes, object) in entries {
            q.push(at, (bytes, object));
        }
        Vec::new()
    }

    /// [`super::bury`]'s drain: the plain objects up to `finished` dropped
    /// here (after the locks), the release-only ones given back for the
    /// reaper.
    pub(super) fn take(&self, finished: u64, queued: &AtomicUsize) -> Vec<ReleaseEntry> {
        let began = std::time::Instant::now();
        let mut done = Vec::new();
        {
            let mut q = self.retired.lock().unwrap_or_else(|e| e.into_inner());
            let n = q.take_ready(finished, &mut done);
            if n != 0 {
                queued.fetch_sub(n, Ordering::SeqCst);
            }
        }
        let mut release = Vec::new();
        {
            let mut q = self.release.lock().unwrap_or_else(|e| e.into_inner());
            let n = q.take_ready(finished, &mut release);
            if n != 0 {
                queued.fetch_sub(n, Ordering::SeqCst);
            }
        }
        // (The locks' hold, not the drops: those are the same either way.)
        count_time(&BURY, began);
        drop(done);
        release.into_iter().map(|(at, (bytes, object))| (at, bytes, object)).collect()
    }

    /// Objects waiting in the buckets.
    pub(super) fn waiting(&self) -> usize {
        self.retired.lock().unwrap_or_else(|e| e.into_inner()).len()
            + self.release.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// When on, every 30 s at most: the drains' lock hold and the retiring
/// threads' lock waits since the last line.
pub(super) fn line() {
    if !on() {
        return;
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let t = last.get_or_insert_with(std::time::Instant::now);
        if t.elapsed().as_secs() < 30 {
            return;
        }
        *t = std::time::Instant::now();
    }
    let [b, w] = [&BURY, &WAIT].map(|a| a.each_ref().map(|x| x.swap(0, Ordering::Relaxed)));
    tracing::info!(
        bury_calls = b[0],
        bury_us_mean = format_args!("{:.1}", b[1] as f64 / 1e3 / b[0].max(1) as f64),
        bury_us_most = format_args!("{:.1}", b[2] as f64 / 1e3),
        retire_lock_waits = w[0],
        retire_wait_ns_mean = format_args!("{:.0}", w[1] as f64 / w[0].max(1) as f64),
        retire_wait_us_most = format_args!("{:.1}", w[2] as f64 / 1e3),
        waiting = BUCKETS.waiting(),
        "host retirement buckets over the last 30 s (LARP_RETIRE_BUCKETS)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaves_in_submission_order_ties_in_arrival_order() {
        let mut q = RetirementQueue::new();
        for (at, v) in [(5, 'a'), (5, 'b'), (3, 'c'), (6, 'd'), (5, 'e'), (4, 'f')] {
            q.push(at, v);
        }
        assert_eq!(q.len(), 6);
        let mut done = Vec::new();
        assert_eq!(q.take_ready(5, &mut done), 5);
        assert_eq!(done, vec![(3, 'c'), (4, 'f'), (5, 'a'), (5, 'b'), (5, 'e')]);
        assert_eq!(q.len(), 1);
        done.clear();
        assert_eq!(q.take_ready(5, &mut done), 0);
        assert!(done.is_empty());
        q.take_ready(6, &mut done);
        assert_eq!(done, vec![(6, 'd')]);
        assert_eq!(q.len(), 0);
    }

    /// The safety rule: nothing leaves before its submission finished (an
    /// object freed while the card still uses it is a device hang). Fails if
    /// `take_ready` compared with the wrong side or took one bucket too many.
    #[test]
    fn nothing_before_its_submission_finished() {
        let mut q = RetirementQueue::new();
        q.push(10, 1);
        q.push(11, 2);
        let mut done = Vec::new();
        q.take_ready(9, &mut done);
        assert!(done.is_empty());
        assert_eq!(q.len(), 2);
        q.take_ready(10, &mut done);
        assert_eq!(done, vec![(10, 1)], "the bucket of the finished submission alone");
        assert_eq!(q.len(), 1);
    }

    #[test]
    fn emptied_buckets_are_reused_up_to_the_cap() {
        let mut q = RetirementQueue::new();
        for at in 0..200 {
            q.push(at, at);
        }
        let mut done = Vec::new();
        q.take_ready(199, &mut done);
        assert_eq!(done.len(), 200);
        assert_eq!(q.spare.len(), RetirementQueue::<u64>::SPARE);
        q.push(500, 1);
        assert_eq!(q.spare.len(), RetirementQueue::<u64>::SPARE - 1);
    }

    /// The buckets against the list they stand in for (`super::bury`'s
    /// take-whole-and-partition), over a mixed order of pushes and drains:
    /// every drain lets go of exactly the same entries, and what stays is the
    /// same. Fails if a bucket drain took an entry the list would keep, or
    /// kept one the list lets go.
    #[test]
    fn every_drain_takes_what_the_list_takes() {
        let mut q = RetirementQueue::new();
        let mut list: Vec<(u64, u32)> = Vec::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut started, mut finished) = (1u64, 0u64);
        let (mut let_go, mut kept) = (0usize, 0usize);
        for id in 0..4000u32 {
            match next() % 8 {
                0 => started += 1,
                1 if finished < started => {
                    finished += 1 + next() % (started - finished);
                    let finished = finished.min(started);
                    let (mut gone, keep): (Vec<_>, Vec<_>) =
                        std::mem::take(&mut list).into_iter().partition(|(at, _)| *at <= finished);
                    list = keep;
                    let mut done = Vec::new();
                    assert_eq!(q.take_ready(finished, &mut done), gone.len());
                    // (the list lets go in arrival order, the buckets by submission: the same set)
                    gone.sort_unstable();
                    done.sort_unstable();
                    assert_eq!(done, gone, "drain at {finished}");
                    assert_eq!(q.len(), list.len());
                    let_go += gone.len();
                    kept += list.len();
                }
                _ => {
                    // (a title thread read the number a little earlier: nearly sorted arrivals)
                    let at = started.saturating_sub(next() % 3).max(finished + 1);
                    q.push(at, id);
                    list.push((at, id));
                }
            }
        }
        assert!(let_go > 0 && kept > 0, "the walk must have drains that let go and drains that keep");
    }

    /// [`Buckets`] keeps the host's two rules: an object whose submission
    /// finished before the lock was taken comes back to be dropped at once
    /// (never queued behind a drain that already ran), and the count of what
    /// waits follows every push and drain.
    #[test]
    fn a_push_after_its_submission_finished_comes_back_and_the_count_follows() {
        let b = Buckets::new();
        let (finished, queued) = (AtomicU64::new(4), AtomicUsize::new(0));
        let one = || vec![Retired(Box::new(0u8))];
        assert_eq!(b.retire(4, one(), &finished, &queued).len(), 1, "finished already: back to the caller");
        assert_eq!(queued.load(Ordering::SeqCst), 0);
        assert!(b.retire(5, one(), &finished, &queued).is_empty());
        let boxed = |v: u8| Box::new(v) as Box<dyn std::any::Any + Send>;
        let release: Vec<ReleaseEntry> = vec![(0, 16, boxed(0)), (0, 32, boxed(1))];
        assert!(b.retire_release(6, release, &finished, &queued).is_empty());
        assert_eq!((queued.load(Ordering::SeqCst), b.waiting()), (3, 3));
        // Submission 5 finishes: its plain object is dropped, nothing release-only is ready.
        assert!(b.take(5, &queued).is_empty());
        assert_eq!((queued.load(Ordering::SeqCst), b.waiting()), (2, 2));
        let ready = b.take(6, &queued);
        assert_eq!(ready.iter().map(|(at, bytes, _)| (*at, *bytes)).collect::<Vec<_>>(), [(6, 16), (6, 32)]);
        assert_eq!((queued.load(Ordering::SeqCst), b.waiting()), (0, 0));
    }

    #[test]
    fn off_unless_set() {
        larp_core::switch::set_override(NAME, None);
        assert!(!on());
        larp_core::switch::set_override(NAME, Some("0"));
        assert!(!on());
        larp_core::switch::set_override(NAME, Some("1"));
        assert!(on());
        larp_core::switch::set_override(NAME, None);
    }
}
