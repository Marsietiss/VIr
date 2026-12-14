//! CARD-GAPS: `LARP_CARD_CLOCK`, how long the graphics queue had nothing to run and what the
//! submitting thread was doing then, in the log at every frame report (off unless `=1`).
//!
//! The card's clock (`host::CARD_CLOCK_US`) runs in every run, and costs the card nothing more here:
//! no timestamps, no lists of its own. But its line is a debug one, it counts only time in which BOTH
//! host queues are empty, and it puts the submitting thread's wait for lists being translated
//! under "the title had not submitted". Here the graphics queue's own empty stretches are cut by
//! what its submitting thread did meanwhile:
//!
//! - it waited for the submission's lists to be translated ([`TRANSLATING`]);
//! - it was in the submission otherwise: preparing, waiting for the submission lock, sending
//!   ([`SUBMITTING`]);
//! - neither: the title had given the queue nothing.
//!
//! A stretch begins when the clock's thread notes that the card reached the queue's last signal (some
//! tens of microseconds late, so a stretch is under-told by that) and ends at the next send.

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// `LARP_CARD_CLOCK`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::donorsw::opt_in("LARP_CARD_CLOCK"))
}

/// Time some thread has been in a place, threads that overlap counted once.
#[derive(Clone, Copy)]
struct Meter {
    inside: u32,
    since: Option<Instant>,
    total: Duration,
}

impl Meter {
    const NEW: Meter = Meter { inside: 0, since: None, total: Duration::ZERO };

    fn enter(&mut self, now: Instant) {
        if self.inside == 0 {
            self.since = Some(now);
        }
        self.inside += 1;
    }

    fn leave(&mut self, now: Instant) {
        self.inside = self.inside.saturating_sub(1);
        if self.inside == 0
            && let Some(since) = self.since.take()
        {
            self.total += now.saturating_duration_since(since);
        }
    }

    fn at(&self, now: Instant) -> Duration {
        self.total + self.since.map_or(Duration::ZERO, |since| now.saturating_duration_since(since))
    }
}

/// The places ([`Inside`]).
#[cfg_attr(not(feature = "defer-lists"), allow(dead_code))]
pub(crate) const TRANSLATING: usize = 0;
/// The whole of a graphics submission, [`TRANSLATING`] included.
pub(crate) const SUBMITTING: usize = 1;

/// A stretch of at least this long is counted apart: those are what a frame's time shows.
const LONG: Duration = Duration::from_micros(500);

struct Dry {
    places: [Meter; 2],
    /// While the queue is empty: since when, and what the meters said then.
    open: Option<(Instant, [Duration; 2])>,
    count: Counts,
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Counts {
    stretches: u32,
    long: u32,
    all: Duration,
    in_long: Duration,
    longest: Duration,
    translating: Duration,
    /// In a submission and not waiting for translation.
    sending: Duration,
}

impl Dry {
    const NEW: Dry = Dry {
        places: [Meter::NEW; 2],
        open: None,
        count: Counts {
            stretches: 0,
            long: 0,
            all: Duration::ZERO,
            in_long: Duration::ZERO,
            longest: Duration::ZERO,
            translating: Duration::ZERO,
            sending: Duration::ZERO,
        },
    };

    fn begin(&mut self, now: Instant) {
        self.open.get_or_insert((now, self.places.map(|p| p.at(now))));
    }

    fn end(&mut self, now: Instant) {
        let Some((since, then)) = self.open.take() else { return };
        let long = now.saturating_duration_since(since);
        let [translating, submitting] = [0, 1].map(|i| self.places[i].at(now).saturating_sub(then[i]));
        let c = &mut self.count;
        c.stretches += 1;
        c.all += long;
        c.longest = c.longest.max(long);
        if long >= LONG {
            c.long += 1;
            c.in_long += long;
        }
        c.translating += translating;
        c.sending += submitting.saturating_sub(translating);
    }
}

static DRY: Mutex<Dry> = Mutex::new(Dry::NEW);

fn dry() -> std::sync::MutexGuard<'static, Dry> {
    DRY.lock().unwrap_or_else(|e| e.into_inner())
}

/// The card has run everything sent to the graphics queue, as of `now`.
pub(crate) fn begin(now: Instant) {
    if on() {
        dry().begin(now);
    }
}

/// Something was sent to the graphics queue again.
pub(crate) fn end() {
    if on() {
        dry().end(Instant::now());
    }
}

/// While it lives a graphics submission's thread is in a place.
pub(crate) struct Inside(usize);

impl Drop for Inside {
    fn drop(&mut self) {
        dry().places[self.0].leave(Instant::now());
    }
}

/// `None`, and nothing done, with the switch off or for another queue's submission.
pub(crate) fn inside(place: usize, graphics: bool) -> Option<Inside> {
    (graphics && on()).then(|| {
        dry().places[place].enter(Instant::now());
        Inside(place)
    })
}

/// Tests on the device: stretches ended so far, and their time spent waiting for translation.
#[cfg(all(test, feature = "defer-lists"))]
pub(crate) fn seen() -> (u32, Duration) {
    let d = dry();
    (d.count.stretches, d.count.translating)
}

/// For the frame report, beside what the card's clock itself counted (milliseconds a frame): both
/// queues empty, both running, and each queue standing at a wait for the other.
pub(crate) fn line(frames: f64, none: f64, both: f64, held: [f64; 2]) -> Option<String> {
    if !on() || frames <= 0.0 {
        return None;
    }
    let count = std::mem::take(&mut dry().count);
    Some(said(&count, frames, none, both, held))
}

fn said(c: &Counts, frames: f64, none: f64, both: f64, held: [f64; 2]) -> String {
    let ms = |d: Duration| d.as_secs_f64() * 1000.0 / frames;
    let title = c.all.saturating_sub(c.translating + c.sending);
    format!(
        "card clock (LARP_CARD_CLOCK) per frame: graphics queue empty {:.2} ms in {:.1} stretches ({:.2} ms of it in {:.2} \
         of 0.5 ms or more, the longest {:.1} ms): {:.2} ms while its submission waited for lists being translated, {:.2} ms \
         while one was prepared or sent, {:.2} ms with nothing given by the title; both queues empty {none:.2} ms, both \
         running {both:.2} ms; standing at a wait for the other queue: graphics {:.2} ms, compute {:.2} ms",
        ms(c.all),
        f64::from(c.stretches) / frames,
        ms(c.in_long),
        f64::from(c.long) / frames,
        c.longest.as_secs_f64() * 1000.0,
        ms(c.translating),
        ms(c.sending),
        ms(title),
        held[0],
        held[1],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn us(n: u64) -> Duration {
        Duration::from_micros(n)
    }

    /// Empty 100..1100: in a submission from 300, waiting for translation 300..800.
    #[test]
    fn a_stretch_is_cut_by_what_the_thread_did() {
        let t = Instant::now();
        let mut d = Dry::NEW;
        d.begin(t + us(100));
        d.places[SUBMITTING].enter(t + us(300));
        d.places[TRANSLATING].enter(t + us(300));
        d.places[TRANSLATING].leave(t + us(800));
        d.end(t + us(1100));
        d.places[SUBMITTING].leave(t + us(1500));
        let c = d.count;
        assert_eq!((c.stretches, c.long, c.all, c.longest), (1, 1, us(1000), us(1000)));
        assert_eq!((c.translating, c.sending), (us(500), us(300)));
        let l = said(&c, 1.0, 0.25, 2.0, [0.5, 0.75]);
        assert!(l.contains("empty 1.00 ms in 1.0 stretches"), "{l}");
        assert!(l.contains("0.50 ms while its submission waited") && l.contains("0.30 ms while one was") && l.contains("0.20 ms with nothing"), "{l}");
        assert!(l.contains("graphics 0.50 ms, compute 0.75 ms"), "{l}");
    }

    /// Only what falls inside the stretch counts: work before it and after it does not.
    #[test]
    fn work_while_the_card_is_busy_is_not_counted() {
        let t = Instant::now();
        let mut d = Dry::NEW;
        d.places[SUBMITTING].enter(t);
        d.places[TRANSLATING].enter(t);
        d.begin(t + us(400));
        d.places[TRANSLATING].leave(t + us(500));
        d.end(t + us(600));
        d.places[TRANSLATING].enter(t + us(700));
        d.places[TRANSLATING].leave(t + us(9000));
        d.places[SUBMITTING].leave(t + us(9000));
        let c = d.count;
        assert_eq!((c.all, c.translating, c.sending, c.long), (us(200), us(100), us(100), 0));
    }

    #[test]
    fn overlapping_threads_count_once_and_ends_without_a_start_do_nothing() {
        let t = Instant::now();
        let mut m = Meter::NEW;
        m.enter(t);
        m.enter(t + us(10));
        m.leave(t + us(20));
        assert_eq!(m.at(t + us(25)), us(25));
        m.leave(t + us(30));
        m.leave(t + us(40));
        assert_eq!(m.at(t + us(100)), us(30));
        let mut d = Dry::NEW;
        d.end(t);
        assert_eq!(d.count, Counts::default());
        d.begin(t);
        d.begin(t + us(50));
        d.end(t + us(60));
        assert_eq!(d.count.all, us(60), "a second begin does not move the first");
    }

    /// Unset (as in tests): no line, no guard.
    #[test]
    fn off_does_nothing() {
        if std::env::var_os("LARP_CARD_CLOCK").is_some() {
            return;
        }
        assert!(inside(SUBMITTING, true).is_none());
        begin(Instant::now());
        end();
        assert_eq!(line(10.0, 0.0, 0.0, [0.0; 2]), None);
        assert_eq!(dry().count, Counts::default());
    }
}
