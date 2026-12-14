//! CARD-GAPS: `LARP_SEND_EARLY`, the finished lists of a submission go to a card that is running dry
//! while its later lists are still being translated (off unless `=1`: the old path, call for call).
//!
//! With `LARP_DEFER_LISTS=1` a title submission names lists that threads of ours may still be
//! translating, and the submitting thread waits for ALL of them before any goes to the card
//! (`list::thin::submitted`; in one saved stack sample, n2-base, six of ten samples of that thread
//! stood there). While the card has earlier work that costs nothing. When it has none left, it stands
//! although the submission's first lists are ready.
//!
//! With the switch, for a graphics submission whose next list is not translated yet, the lists
//! before it are submitted at once if the card is about to have nothing to run ([`Cut::dry`]).
//! Otherwise nothing is split: each part costs a submission's preparing on the submitting thread.
//!
//! What is relied on: one `ExecuteCommandLists` call of `[a, b]` is the same work in the same order as
//! a call of `[a]` then one of `[b]`. The parts go through [`crate::queue`]'s whole submission path one
//! after the other, as two calls of the title's would, so what a later part must wait for (title
//! memory an earlier part writes) is settled by the rules between any two submissions. Nothing else
//! gets between the parts of one title queue: they are sent under that queue's lock ([`order`]).
//!
//! Not split: a submission that names a list twice (its host side is taken once), a compute queue's
//! (the host's compute queue is empty most of the time, so every submission would be cut), and a run
//! that waits for each submission (`LARP_GPU_TIMING`).

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};

/// `LARP_SEND_EARLY`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::donorsw::opt_in("LARP_SEND_EARLY");
        if on {
            tracing::info!(
                "a graphics submission's finished lists go to a card running dry while its later lists are translated (LARP_SEND_EARLY=1; CARD-GAPS)"
            );
        }
        on
    })
}

/// The most parts sent ahead of the rest of one submission: a bound on the preparing added.
pub(crate) const MOST: usize = 3;
/// The least a part sent ahead holds, in chunks of calls (`list::thin`, 3 KiB each): a few small
/// lists would keep the card busy for less than the part costs. A guess, not measured.
pub(crate) const LEAST: u64 = 3;

/// What [`run`] needs of a submission.
pub(crate) trait Cut {
    /// List `i` is translated to its end.
    fn done(&mut self, i: usize) -> bool;
    /// How much list `i` holds ([`LEAST`]'s measure).
    fn weight(&mut self, i: usize) -> u64;
    /// The card has nearly nothing left to run, with `ahead` parts of this submission sent already.
    fn dry(&mut self, ahead: usize) -> bool;
    /// Waits for list `i`: until it is done, or with `brief` for a moment only.
    fn wait(&mut self, i: usize, brief: bool);
    /// Submits these lists.
    fn send(&mut self, lists: Range<usize>);
}

/// Submits lists `0..n` in order, each only when translated, the last of them always in a final
/// [`Cut::send`] (made for an empty submission too, as without the switch). How many parts went
/// ahead of it.
pub(crate) fn run(n: usize, cut: &mut impl Cut) -> usize {
    let (mut sent, mut ahead, mut weight) = (0, 0, 0);
    for i in 0..n {
        while !cut.done(i) {
            let could = ahead < MOST && i > sent && weight >= LEAST;
            if could && cut.dry(ahead) {
                cut.send(sent..i);
                (sent, ahead, weight) = (i, ahead + 1, 0);
            } else {
                cut.wait(i, could);
            }
        }
        weight += cut.weight(i);
    }
    cut.send(sent..n);
    ahead
}

/// Whether `lists` names one twice.
pub(crate) fn repeats<T: PartialEq>(lists: &[T]) -> bool {
    lists.iter().enumerate().any(|(i, l)| lists[..i].contains(l))
}

/// [`Cut::dry`]'s rule, with `unfinished` signals the card has not reached on the queue: at most the
/// one it is running for the first part; nothing at all for a further one, which follows a part
/// that was just sent.
pub(crate) fn dry(unfinished: u64, ahead: usize) -> bool {
    unfinished <= u64::from(ahead == 0)
}

/// Held by a title queue's submission from its first part to its last, so that another thread's
/// submission to the same title queue does not land between them. Title queues share these by
/// address; a thread holds one at a time and waits under it only for the card and for translation,
/// neither of which submits.
pub(crate) fn order(queue: usize) -> MutexGuard<'static, ()> {
    static ORDER: [Mutex<()>; 8] = [const { Mutex::new(()) }; 8];
    ORDER[(queue >> 4) % ORDER.len()].lock().unwrap_or_else(|e| e.into_inner())
}

/// Since the last line: graphics submissions, those that went in parts, the parts ahead, the lists
/// in them, microseconds from a submission's first part to its last one.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

pub(crate) fn count(parts: usize, lists: usize, earlier: std::time::Duration) {
    COUNTS[0].fetch_add(1, Relaxed);
    if parts > 0 {
        COUNTS[1].fetch_add(1, Relaxed);
        COUNTS[2].fetch_add(parts as u64, Relaxed);
        COUNTS[3].fetch_add(lists as u64, Relaxed);
        COUNTS[4].fetch_add(earlier.as_micros() as u64, Relaxed);
    }
}

/// For the frame report, with the switch on.
pub(crate) fn line(frames: f64) -> Option<String> {
    if !on() || frames <= 0.0 {
        return None;
    }
    Some(said(COUNTS.each_ref().map(|c| c.swap(0, Relaxed)), frames))
}

fn said([all, split, parts, lists, us]: [u64; 5], frames: f64) -> String {
    format!(
        "sent early (LARP_SEND_EARLY) per frame: {:.2} of {:.1} graphics submissions went in parts, {:.2} parts of {:.1} \
         lists ahead of the rest, the first {:.2} ms before the last on average",
        split as f64 / frames,
        all as f64 / frames,
        parts as f64 / frames,
        lists as f64 / frames,
        if split == 0 { 0.0 } else { us as f64 / split as f64 / 1000.0 },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A submission played in steps: list `i` is done at step `at[i]`; every wait is a step (a
    /// whole one lasts until the list is done); the card is dry from step `dry_from` on until a
    /// part is sent, and again `lasts` steps after each.
    struct Played {
        at: Vec<u64>,
        weights: Vec<u64>,
        now: u64,
        dry_from: u64,
        lasts: u64,
        sends: Vec<(u64, Range<usize>)>,
        brief: usize,
    }

    impl Played {
        fn new(at: &[u64], dry_from: u64, lasts: u64) -> Self {
            Played { at: at.to_vec(), weights: vec![LEAST; at.len()], now: 0, dry_from, lasts, sends: vec![], brief: 0 }
        }

        fn ranges(&self) -> Vec<Range<usize>> {
            self.sends.iter().map(|s| s.1.clone()).collect()
        }
    }

    impl Cut for Played {
        fn done(&mut self, i: usize) -> bool {
            self.at[i] <= self.now
        }
        fn weight(&mut self, i: usize) -> u64 {
            self.weights[i]
        }
        fn dry(&mut self, _: usize) -> bool {
            self.now >= self.dry_from
        }
        fn wait(&mut self, i: usize, brief: bool) {
            self.brief += usize::from(brief);
            self.now = if brief { self.now + 1 } else { self.at[i].max(self.now) };
        }
        fn send(&mut self, lists: Range<usize>) {
            assert!(lists.clone().all(|i| self.at[i] <= self.now), "a list was sent before it was translated");
            self.sends.push((self.now, lists));
            self.dry_from = self.now + self.lasts;
        }
    }

    #[test]
    fn a_dry_card_gets_the_finished_lists_before_the_late_one() {
        let mut p = Played::new(&[0, 0, 10, 10], 0, 100);
        assert_eq!(run(4, &mut p), 1);
        assert_eq!(p.sends, vec![(0, 0..2), (10, 2..4)]);
    }

    #[test]
    fn a_card_that_runs_dry_during_the_wait_gets_them_then() {
        let mut p = Played::new(&[0, 10], 4, 100);
        assert_eq!(run(2, &mut p), 1);
        assert_eq!(p.sends, vec![(4, 0..1), (10, 1..2)]);
    }

    /// The common case in play must stay one submission.
    #[test]
    fn a_busy_card_or_translated_lists_get_one_submission() {
        let mut busy = Played::new(&[0, 3, 10], u64::MAX, 0);
        assert_eq!(run(3, &mut busy), 0);
        assert_eq!(busy.sends, vec![(10, 0..3)]);
        let mut ready = Played::new(&[0, 0, 0], 0, 0);
        assert_eq!(run(3, &mut ready), 0);
        assert_eq!(ready.sends, vec![(0, 0..3)]);
        let mut empty = Played::new(&[], 0, 0);
        assert_eq!(run(0, &mut empty), 0);
        assert_eq!(empty.sends, vec![(0, 0..0)], "an empty submission still reaches the queue, as without the switch");
    }

    #[test]
    fn small_lists_are_not_sent_ahead_and_a_first_list_is_waited_for_whole() {
        let mut p = Played::new(&[0, 10], 0, 0);
        p.weights = vec![LEAST - 1, 1];
        assert_eq!(run(2, &mut p), 0);
        assert_eq!((p.sends.clone(), p.brief), (vec![(10, 0..2)], 0));
        let mut first = Played::new(&[7, 7], 0, 0);
        assert_eq!(run(2, &mut first), 0);
        assert_eq!((first.sends.clone(), first.brief), (vec![(7, 0..2)], 0));
    }

    #[test]
    fn at_most_so_many_parts_go_ahead() {
        let at: Vec<u64> = (0..20).map(|i| i * 5).collect();
        let mut p = Played::new(&at, 0, 0);
        assert_eq!(run(20, &mut p), MOST);
        assert_eq!(p.sends.len(), MOST + 1);
    }

    /// Any timing: every list once, in the title's order. Must fail: a run that loses a list or
    /// swaps two parts is told from a right one by the same check.
    #[test]
    fn every_list_goes_once_and_in_order_whatever_the_timing() {
        let whole = |parts: &[Range<usize>], n: usize| parts.iter().cloned().flatten().eq(0..n);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |below: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % below
        };
        let mut split = 0;
        for _ in 0..5000 {
            let n = next(12) as usize;
            let at: Vec<u64> = (0..n).map(|_| next(30)).collect();
            let mut p = Played::new(&at, next(40), next(10));
            p.weights = (0..n).map(|_| next(6)).collect();
            let ahead = run(n, &mut p);
            assert_eq!(p.sends.len(), ahead + 1);
            assert!(whole(&p.ranges(), n), "{:?} of {n}", p.sends);
            split += usize::from(ahead > 0);
        }
        assert!(split > 500, "the runs split often enough to say something: {split}");
        assert!(!whole(&[0..2, 3..4], 4), "a lost list is caught");
        assert!(!whole(&[2..4, 0..2], 4), "swapped parts are caught");
    }

    #[test]
    fn the_dry_rule_and_the_repeat_check() {
        assert!(dry(0, 0) && dry(1, 0) && !dry(2, 0), "first part: at most the one being run");
        assert!(dry(0, 1) && !dry(1, 1), "a further part: nothing left at all");
        assert!(!repeats::<u8>(&[]) && !repeats(&[1, 2, 3]) && repeats(&[1, 2, 1]));
    }

    #[test]
    fn the_line_says_what_was_split() {
        let l = said([300, 20, 30, 90, 40_000], 10.0);
        assert!(l.contains("2.00 of 30.0 graphics submissions") && l.contains("3.00 parts of 9.0 lists") && l.contains("2.00 ms before"), "{l}");
        assert!(said([0; 5], 10.0).contains("0.00 ms before"));
    }
}
