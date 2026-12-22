//! MEM-8: how often memory would have been let go while the card could still use it, by the rules before
//! their mends (`fix/mip-copy-fence`), one line a minute, zeros said too. It counts and changes nothing.
//!
//! Sends: a compute submission's own sends to the graphics queue (`crate::host` `Flight::sends`) still to
//! run when its lists were done. The two fences are read one after the other, the graphics queue's first,
//! so a send that ends between the two reads counts as well: the longest time says how real it is.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

const LINES: Duration = Duration::from_secs(60);

/// Compute submissions with sends, those done before their sends, and the longest the sends then went on
/// (microseconds).
static SENDS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A compute submission made sends to the graphics queue.
pub(crate) fn with_sends() {
    SENDS[0].fetch_add(1, Relaxed);
    crate::needed::COPIES_BEHIND.add(0, 1);
}

/// What a look at the flights found: how many were done before their sends, how long earlier ones went on.
pub(crate) fn sends((early, took_us): (u64, Option<u64>)) {
    if early != 0 {
        SENDS[1].fetch_add(early, Relaxed);
        crate::needed::COPIES_BEHIND.add(early, 0);
    }
    if let Some(us) = took_us {
        SENDS[2].fetch_max(us, Relaxed);
    }
}

/// Whether a line is due at `now`: a minute after the first ask, then a minute after each.
fn due(last: &mut Option<Instant>, now: Instant) -> bool {
    if now.saturating_duration_since(*last.get_or_insert(now)) < LINES {
        return false;
    }
    *last = Some(now);
    true
}

/// The line, once a minute; on the thread that lands flights, with no lock held.
pub(crate) fn line() {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    if !LAST.try_lock().is_ok_and(|mut last| due(&mut last, Instant::now())) {
        return;
    }
    let [with, early, longest] = SENDS.each_ref().map(|n| n.load(Relaxed));
    tracing::info!(
        "card memory let go early by the old rules, since the start (0: never): compute submissions done before their own \
         copies on the graphics queue {early} of {with} with copies, the copies then ran on for at most {longest} us"
    );
}

#[test]
fn the_line_comes_once_a_minute() {
    let (start, mut last) = (Instant::now(), None);
    let lines = (0..=600u64).filter(|s| due(&mut last, start + Duration::from_secs(*s))).count();
    assert_eq!(lines, 10);
}
