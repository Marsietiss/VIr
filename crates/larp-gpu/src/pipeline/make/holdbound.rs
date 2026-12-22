//! FIRSTDRAW-2: what bounds `LARP_CREATE_HOLD_MS` ([`super::loadahead`]'s `hold`) beyond its longest
//! time for one creation.
//!
//! Why: the title creates its pipelines on five threads that share the work evenly (4,682 to 4,703
//! each in one world load), so most likely the workers of one pool. While one is held, what else
//! the pool has to do waits, and the title may hold a lock of its own across the call: neither can
//! be seen from here. A burst of 100 creations of 250 ms each would hold those threads for 25 s.
//!
//! So, over all threads together:
//! - at most [`AT_ONCE`] are held at a time: the others of the pool go on;
//! - at most [`A_SECOND`] is held in each second of the run, a creation past it returns at once;
//! - a title that comes to no new frame for [`STUCK`] while threads are held, in one hold or in
//!   several, may be waiting for them: all are let go, none is held again in that frame, and after
//!   [`STOPS`] such frames none is for the rest of the run.
//!
//! A creation not held is as with the switch off: its pipeline stays queued ahead of its draw.

use std::time::Duration;

/// The most threads held at a time.
pub(super) const AT_ONCE: u32 = 2;
/// The most time held in a second, all threads together.
pub(super) const A_SECOND: Duration = Duration::from_millis(250);
/// Held this long in one frame of the title, the frame is taken to wait for the thread held.
pub(super) const STUCK: Duration = Duration::from_millis(40);
/// Frames taken to wait before the hold is off for the rest of the run.
pub(super) const STOPS: u32 = 3;

/// Why a creation is not held, or no longer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Bound {
    AtOnce,
    Second,
    Stuck,
    Off,
}

/// The state. Times are since any fixed start.
#[derive(Debug)]
pub(super) struct Bounds {
    /// Threads held now.
    held: u32,
    /// The second `spent` was held in.
    second: u64,
    spent: Duration,
    /// The title's frame threads were last held in, since when, and how long in it.
    frame: u64,
    since: Duration,
    in_frame: Duration,
    /// The frame counted in `stops` last.
    stopped_in: Option<u64>,
    pub(super) stops: u32,
}

impl Bounds {
    pub(super) const fn new() -> Bounds {
        Bounds {
            held: 0,
            second: 0,
            spent: Duration::ZERO,
            frame: u64::MAX,
            since: Duration::ZERO,
            in_frame: Duration::ZERO,
            stopped_in: None,
            stops: 0,
        }
    }

    fn look(&mut self, now: Duration, frame: u64) {
        if self.second != now.as_secs() {
            (self.second, self.spent) = (now.as_secs(), Duration::ZERO);
        }
        if self.frame != frame {
            (self.frame, self.since, self.in_frame) = (frame, now, Duration::ZERO);
        }
    }

    fn bound(&self) -> Option<Bound> {
        if self.stops >= STOPS {
            Some(Bound::Off)
        } else if self.stopped_in == Some(self.frame) {
            Some(Bound::Stuck)
        } else if self.spent >= A_SECOND {
            Some(Bound::Second)
        } else {
            None
        }
    }

    /// Before a thread is held: `None`, and it counts as held until [`Bounds::leave`]; or why not.
    pub(super) fn enter(&mut self, now: Duration, frame: u64) -> Option<Bound> {
        self.look(now, frame);
        let why = self.bound().or_else(|| (self.held >= AT_ONCE).then_some(Bound::AtOnce));
        if why.is_none() {
            self.held += 1;
        }
        why
    }

    /// A held thread waited for `took` until `now`: why it is to be let go, if it is.
    pub(super) fn waited(&mut self, now: Duration, frame: u64, took: Duration) -> Option<Bound> {
        self.look(now, frame);
        self.spent += took;
        self.in_frame += took;
        // (Both: a frame long under way for a reason of its own is not blamed on the first hold in
        // it, nor two threads held side by side counted as one held twice as long.)
        if self.in_frame >= STUCK && now.saturating_sub(self.since) >= STUCK && self.stopped_in != Some(frame) {
            self.stopped_in = Some(frame);
            self.stops += 1;
        }
        self.bound()
    }

    pub(super) fn leave(&mut self) {
        self.held = self.held.saturating_sub(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// Creations one after the other from `from`, each made after `each`, waited for in steps of
    /// 5 ms, the title at a new frame every `frame_ms` (0: never): the time held of each.
    fn burst(b: &mut Bounds, from: Duration, n: usize, each: Duration, frame_ms: u64) -> Vec<Duration> {
        let mut now = from;
        let frame = |now: Duration| if frame_ms == 0 { 7 } else { now.as_millis() as u64 / frame_ms };
        let mut out = Vec::new();
        for _ in 0..n {
            let mut held = Duration::ZERO;
            if b.enter(now, frame(now)).is_none() {
                while held < each {
                    now += ms(5);
                    held += ms(5);
                    if b.waited(now, frame(now), ms(5)).is_some() {
                        break;
                    }
                }
                b.leave();
            }
            out.push(held);
        }
        out
    }

    /// 100 creations at once that would each take 250 ms: 25 s before, a quarter of a second now.
    #[test]
    fn a_burst_holds_a_quarter_of_a_second_at_most() {
        let mut b = Bounds::new();
        let held: Duration = burst(&mut b, ms(3000), 100, ms(250), 16).iter().sum();
        assert_eq!(held, A_SECOND);
        // The next second has its own.
        let held: Duration = burst(&mut b, ms(4000), 100, ms(10), 16).iter().sum();
        assert_eq!(held, A_SECOND);
        assert_eq!(b.stops, 0, "frames went on");
    }

    /// A lone creation is held for as long as it takes while frames go on.
    #[test]
    fn one_creation_is_held_until_it_is_made() {
        let mut b = Bounds::new();
        assert_eq!(burst(&mut b, ms(3000), 1, ms(90), 16), [ms(90)]);
        assert_eq!(b.stops, 0);
    }

    #[test]
    fn at_most_two_threads_are_held_at_once() {
        let mut b = Bounds::new();
        assert_eq!(b.enter(ms(10), 1), None);
        assert_eq!(b.enter(ms(10), 1), None);
        assert_eq!(b.enter(ms(10), 1), Some(Bound::AtOnce));
        b.leave();
        assert_eq!(b.enter(ms(11), 1), None);
    }

    /// The title comes to no new frame: let go after 40 ms, also when they are many short holds,
    /// not held again in that frame, and off after the third such frame.
    #[test]
    fn a_frame_that_waits_ends_the_hold() {
        let mut b = Bounds::new();
        assert_eq!(burst(&mut b, ms(3000), 3, ms(250), 0), [STUCK, ms(0), ms(0)]);
        assert_eq!(b.stops, 1);

        let mut b = Bounds::new();
        let held: Duration = burst(&mut b, ms(3000), 20, ms(10), 0).iter().sum();
        assert_eq!((held, b.stops), (STUCK, 1), "short ones add up");

        for (i, at) in [(1, 5000), (2, 7000)] {
            assert_eq!(b.enter(ms(at), 100 + i), None, "a new frame: held again");
            assert_eq!(b.waited(ms(at + 40), 100 + i, STUCK), Some(if i == 2 { Bound::Off } else { Bound::Stuck }));
            b.leave();
        }
        assert_eq!(b.enter(ms(9000), 200), Some(Bound::Off), "for the rest of the run");
    }

    /// A frame that already took long for another reason is not blamed on a short hold in it.
    #[test]
    fn a_long_frame_is_not_blamed_on_a_short_hold() {
        let mut b = Bounds::new();
        assert_eq!(burst(&mut b, ms(3000), 1, ms(10), 0), [ms(10)]);
        assert_eq!(burst(&mut b, ms(3800), 1, ms(10), 0), [ms(10)]);
        assert_eq!(b.stops, 0);
    }
}
