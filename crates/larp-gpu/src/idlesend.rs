//! `LARP_UPLOAD_WHEN_IDLE` (PACING-2): what waits to go up to the card goes while the thread that
//! submits has nothing to do.
//!
//! The title gives most of a frame's submissions in one run at its frame's end (about 20, with as
//! many signals and waits, 208 lists), and then waits at its present until `larp-submit-ahead` has
//! worked them off: 8.4 to 9.1 ms a frame in the r144 drive with Ray Reconstruction off, while that
//! same thread stood idle for 15 to 35 ms of its long frames before. Nothing of ours holds a call
//! back: each goes into the line as the title makes it. What is ours is that every upload (the
//! textures' drains, the fed heap's, the buffer objects' and the pieces' copies) waits for the next
//! submission and so is done inside that run: about 8 of the 20 ms the thread works in a long frame,
//! with the waits for the copy queue it causes.
//!
//! With the switch, a thread that has stood idle for the time asked looks whether uploads wait, and
//! sends them as a submission of the layer's own with no list (`Host::uploads_alone`).
//!
//! **The order.** The line is empty: every call the title made so far has gone to the queues. What
//! waits now would go ahead of the next submission, whatever that is, and behind all those: just
//! where it goes. So the queues get what they would get if the title had made an empty submission
//! here, which it may at any time; nothing is asked of the title that it does not promise already.
//! The bytes were taken when the title wrote them, not now. The texture drains keep their budget
//! (`crate::texdrain`), of which these are the frame's first.
//!
//! What it can cost: a call of the title's that comes meanwhile waits for the send to end (counted),
//! and bytes written again before the frame's end go up twice (the copy queue's line shows it).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::texdrain::Live;

const NAME: &str = "LARP_UPLOAD_WHEN_IDLE";
static AFTER_US: Live = Live::new();

/// `1`: how long the thread stands idle before it looks.
const US_DEFAULT: u64 = 1_000;
const US_MOST: u64 = 100_000;
/// The least time from the end of one such send to the next.
const GAP: Duration = Duration::from_millis(3);

fn parse(value: Option<&str>) -> Result<u64, String> {
    match value.unwrap_or("").trim() {
        "" | "0" => Ok(0),
        "1" => Ok(US_DEFAULT),
        us => match us.parse::<u64>() {
            Ok(us) if (100..=US_MOST).contains(&us) => Ok(us),
            _ => Err(format!("0 for off, 1 for {US_DEFAULT} us of idling first, or that many us, 100..={US_MOST}")),
        },
    }
}

fn at_launch() -> u64 {
    match parse(std::env::var(NAME).ok().as_deref()) {
        Ok(0) => 0,
        Ok(us) => {
            tracing::info!("{NAME}: uploads that wait go up once larp-submit-ahead has stood idle for {us} us");
            us
        }
        Err(wants) => {
            tracing::warn!("{NAME} wants {wants}: off");
            0
        }
    }
}

/// The control port's `upload_when_idle`: as the switch's value; the microseconds before and now.
/// (From the next call of the title's on, where the thread stands with no time to look at.)
pub fn set_live(value: &str) -> Result<(u64, u64), String> {
    let us = parse(Some(value)).map_err(|wants| format!("upload_when_idle: {wants}"))?;
    Ok((AFTER_US.set(us, at_launch), us))
}

/// How long the thread that submits stands idle at a time before it asks [`due`]; `None`: until it
/// is called.
pub(crate) fn after() -> Option<Duration> {
    match AFTER_US.get(at_launch) {
        0 => None,
        us => Some(Duration::from_micros(us)),
    }
}

thread_local! {
    /// When the last send ended.
    static LAST: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
}

fn rested(last: Option<Instant>, now: Instant) -> bool {
    last.is_none_or(|last| now.saturating_duration_since(last) >= GAP)
}

/// Whether there is something to send, and time since the last.
pub(crate) fn due() -> bool {
    rested(LAST.get(), Instant::now()) && waiting()
}

/// Whether any upload waits for the next submission.
fn waiting() -> bool {
    crate::heapfeed::queued()
        || crate::shadow::owned_sends_waiting()
        || crate::pieces::waiting()
        || crate::mips::waiting()
        || crate::texevents::uploads_waiting()
}

/// What waits goes. On the thread that submits, with nothing in its line.
pub(crate) fn send() {
    let Some(host) = crate::host::host_if_initialized() else { return };
    let _zone = larp_tracy::zone!("submit: uploads sent while idle");
    let began = Instant::now();
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| host.uploads_alone())).is_err() {
        // (As for the title's calls there: the thread cannot go on, and the title would wait forever.)
        tracing::error!("{NAME}: a send of its own panicked on larp-submit-ahead; aborting");
        std::process::abort();
    }
    let ended = Instant::now();
    LAST.set(Some(ended));
    let us = (ended - began).as_micros() as u64;
    add(SENDS, 1);
    add(US, us);
    MOST_US.fetch_max(us, Relaxed);
}

/// A call of the title's was put in the line `waited` before a send ended.
pub(crate) fn came(waited: Duration) {
    let us = waited.as_micros() as u64;
    add(CAME, 1);
    add(CAME_US, us);
    MOST_CAME_US.fetch_max(us, Relaxed);
}

const SENDS: usize = 0;
const US: usize = 1;
const CAME: usize = 2;
const CAME_US: usize = 3;
const N: usize = 4;
/// Since the last line.
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static MOST_US: AtomicU64 = AtomicU64::new(0);
static MOST_CAME_US: AtomicU64 = AtomicU64::new(0);

fn add(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Relaxed);
}

/// The log's line, over `frames` frames; nothing while the switch is off.
pub(crate) fn line(frames: f64) {
    let c: [u64; N] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let most = [&MOST_US, &MOST_CAME_US].map(|m| m.swap(0, Relaxed));
    if frames > 0.0 && (after().is_some() || c[SENDS] != 0) {
        tracing::info!("{}", said(&c, most, frames));
    }
}

fn said(c: &[u64; N], most: [u64; 2], frames: f64) -> String {
    let ms = |us: u64| us as f64 / 1e3;
    format!(
        "uploads sent while larp-submit-ahead was idle ({NAME}), a frame: {:.1} submissions of their own, {:.3} ms, one at \
         most {:.2}; {:.2} calls of the title's came meanwhile and waited {:.3} ms, one at most {:.2}",
        c[SENDS] as f64 / frames,
        ms(c[US]) / frames,
        ms(most[0]),
        c[CAME] as f64 / frames,
        ms(c[CAME_US]) / frames,
        ms(most[1]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_its_values() {
        for off in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert_eq!(parse(off), Ok(0), "{off:?}");
        }
        assert_eq!(parse(Some("1")), Ok(US_DEFAULT));
        assert_eq!(parse(Some("2500")), Ok(2_500));
        for bad in ["on", "2", "99", "100001", "-1"] {
            assert!(parse(Some(bad)).is_err(), "{bad}");
        }
    }

    /// The thread rests between two sends, so that an idle stretch is not a run of small ones.
    #[test]
    fn a_send_is_followed_by_a_rest() {
        let now = Instant::now();
        assert!(rested(None, now), "the first");
        assert!(!rested(Some(now), now + GAP / 2));
        assert!(rested(Some(now), now + GAP));
    }

    #[test]
    fn the_line_says_what_was_sent_and_what_waited_for_it() {
        let line = said(&[20, 8_000, 5, 500], [1_250, 300], 10.0);
        assert!(line.contains("a frame: 2.0 submissions of their own, 0.800 ms, one at most 1.25;"), "{line}");
        assert!(line.contains("0.50 calls of the title's came meanwhile and waited 0.050 ms, one at most 0.30"), "{line}");
    }
}
