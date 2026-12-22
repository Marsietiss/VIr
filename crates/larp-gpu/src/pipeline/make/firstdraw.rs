//! What a draw or dispatch in play waited for when its pipeline was not made: counters, always on
//! (PIPEWAIT, 21 Dec).
//!
//! Why: a pipeline [`super::admit`] refused is made only for its blob, and its first draw makes it
//! again from that blob. "pipeline waits 10366 ms/2" in a hitch line does not say whether it was such
//! a remake or one never seen before, nor whether it waited behind other work or for the driver. Of
//! the two stops that led here one was a remake that sat 5.1 s in one driver call (the driver
//! storing into Windows' cache of its compilations, `D3DSCache.dll` writing its file), the other a
//! cold compile. A blob alone does not make a remake cheap: without an entry in that cache, which
//! is one per path of the exe, the driver compiles again. So the driver's part is said apart.
//!
//! One pipeline counts once, however many threads waited for it, from its first ask to its making's
//! end. Not counted: while the title is held at its menu, and those nobody waited for (optional
//! variants). Two places say them: the hitch line has its frame's ([`frame_text`]), and a line of
//! their own the sums since the start ([`note`]).

use std::cell::Cell;
use std::fmt::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Asked for and not begun after this long: it waited behind other work.
const BEHIND_NS: u64 = 1_000_000;
/// Between two lines of the sums at least, unless one took [`LONG_NS`].
const APART_NS: u64 = 5_000_000_000;
const LONG_NS: u64 = 33_000_000;

thread_local! {
    /// The driver's creation this thread did last: nanoseconds, and whether from a blob.
    static DRIVER: Cell<Option<(u64, bool)>> = const { Cell::new(None) };
}

/// A making begins on this thread.
pub(super) fn begin() {
    DRIVER.set(None);
}

/// The driver's creation call on this thread took `us` (`super::super::blobs`).
pub(in crate::pipeline) fn set_create(us: u64, from_blob: bool) {
    DRIVER.set(Some((us * 1000, from_blob)));
}

/// The last creation on this thread, taken.
pub(super) fn take_create() -> Option<(u64, bool)> {
    DRIVER.take()
}

/// One pipeline a draw or dispatch waited for; times are [`super::pace::now_ns`]'s.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Made {
    pub(super) asked: u64,
    pub(super) began: u64,
    pub(super) ended: u64,
    /// The title's last creation of it in play; 0: none.
    pub(super) created: u64,
    /// Made for its blob and released before (refused by the budget, or never kept).
    pub(super) again: bool,
    /// [`take_create`].
    pub(super) driver: Option<(u64, bool)>,
}

/// How many, their nanoseconds, the longest one's and what of that was the driver's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Sum {
    n: u64,
    ns: u64,
    longest: u64,
    longest_driver: u64,
}

impl Sum {
    fn add(&mut self, ns: u64, driver: u64) {
        self.n += 1;
        self.ns += ns;
        if ns >= self.longest {
            (self.longest, self.longest_driver) = (ns, driver);
        }
    }

    fn text(&self) -> String {
        let ms = |ns: u64| ns as f64 / 1e6;
        let mut t = format!("{} in {:.1} ms", self.n, ms(self.ns));
        if self.n > 0 {
            let _ = write!(t, " (longest {:.1}, of it the driver's call {:.1})", ms(self.longest), ms(self.longest_driver));
        }
        t
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Sums {
    /// Made again from the blob; made again without it (none, or refused); made the first time.
    from_blob: Sum,
    compiled_again: Sum,
    first: Sum,
    /// Begun later than [`BEHIND_NS`] after the ask, with that time; begun before it.
    behind: u64,
    behind_longest: u64,
    under_way: u64,
    /// Those the title created in play, and the time from that to the ask: what an earlier start
    /// at the creation could win.
    created: u64,
    lead_shortest: u64,
    lead_longest: u64,
}

impl Sums {
    fn add(&mut self, m: &Made) {
        let took = m.ended.saturating_sub(m.asked);
        let (driver, blob) = m.driver.unwrap_or((0, false));
        match (m.again, blob) {
            (true, true) => &mut self.from_blob,
            (true, false) => &mut self.compiled_again,
            (false, _) => &mut self.first,
        }
        .add(took, driver);
        let late = m.began.saturating_sub(m.asked);
        if late >= BEHIND_NS {
            self.behind += 1;
            self.behind_longest = self.behind_longest.max(late);
        } else if m.began < m.asked {
            self.under_way += 1;
        }
        if m.created != 0 && m.created <= m.asked {
            let lead = m.asked - m.created;
            self.lead_shortest = if self.created == 0 { lead } else { self.lead_shortest.min(lead) };
            self.lead_longest = self.lead_longest.max(lead);
            self.created += 1;
        }
    }

    fn text(&self) -> String {
        let ms = |ns: u64| ns as f64 / 1e6;
        let mut t = format!(
            "made again from the blob {}, made again without it {}, made the first time {}; waited behind other work {}",
            self.from_blob.text(),
            self.compiled_again.text(),
            self.first.text(),
            self.behind
        );
        if self.behind > 0 {
            let _ = write!(t, " (longest {:.1} ms)", ms(self.behind_longest));
        }
        let _ = write!(t, ", already being made {}; created by the title in play {}", self.under_way, self.created);
        if self.created > 0 {
            let _ = write!(t, " ({:.1} to {:.1} ms before the ask)", ms(self.lead_shortest), ms(self.lead_longest));
        }
        t
    }
}

struct State {
    frame: Sums,
    total: Sums,
    said: u64,
}

static STATE: Mutex<State> = Mutex::new(State { frame: Sums::NONE, total: Sums::NONE, said: 0 });
/// Whether [`State::frame`] has any: a present without costs one load.
static ANY: AtomicBool = AtomicBool::new(false);

impl Sums {
    const NONE: Sums = {
        const ZERO: Sum = Sum { n: 0, ns: 0, longest: 0, longest_driver: 0 };
        Sums {
            from_blob: ZERO,
            compiled_again: ZERO,
            first: ZERO,
            behind: 0,
            behind_longest: 0,
            under_way: 0,
            created: 0,
            lead_shortest: 0,
            lead_longest: 0,
        }
    };
}

/// A pipeline a draw or dispatch waited for in play is made.
pub(super) fn note(m: &Made) {
    let total = {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        state.frame.add(m);
        state.total.add(m);
        ANY.store(true, Relaxed);
        let long = m.ended.saturating_sub(m.asked) >= LONG_NS;
        if state.said != 0 && !long && m.ended.saturating_sub(state.said) < APART_NS {
            return;
        }
        state.said = m.ended.max(1);
        state.total
    };
    tracing::info!(
        "pipelines (LARP_PIPELINE_ADMIT_MB): a draw or dispatch in play waited for them, since the start: {}",
        total.text()
    );
}

/// The hitch line's part, of the pipelines made since the last present; empty with none.
pub(crate) fn frame_text() -> Option<String> {
    if !ANY.load(Relaxed) {
        return None;
    }
    let frame = {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        ANY.store(false, Relaxed);
        std::mem::take(&mut state.frame)
    };
    Some(format!("; the pipelines waited for: {}", frame.text()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    /// The two stops of 21 Dec as they were: a refused one made again at once by the asking
    /// thread, 5,117 of 5,194 ms in the driver; and one never seen, on a worker.
    #[test]
    fn a_remake_and_a_first_making_are_told_apart() {
        let mut s = Sums::default();
        s.add(&Made { asked: 10 * MS, began: 10 * MS + 1, ended: 5204 * MS, again: true, driver: Some((5117 * MS, true)), ..Made::default() });
        assert_eq!(s.from_blob, Sum { n: 1, ns: 5194 * MS, longest: 5194 * MS, longest_driver: 5117 * MS });
        assert_eq!((s.first.n, s.compiled_again.n, s.behind, s.under_way), (0, 0, 0, 0));
        s.add(&Made { asked: 20 * MS, began: 19 * MS, ended: 1725 * MS, created: 18 * MS, again: false, driver: Some((1623 * MS, false)) });
        assert_eq!((s.first.n, s.first.longest_driver, s.under_way, s.created), (1, 1623 * MS, 1, 1));
        assert_eq!((s.lead_shortest, s.lead_longest), (2 * MS, 2 * MS));
        let t = s.text();
        assert!(t.contains("made again from the blob 1 in 5194.0 ms (longest 5194.0, of it the driver's call 5117.0)"), "{t}");
        assert!(t.contains("waited behind other work 0, already being made 1"), "{t}");
        assert!(t.contains("created by the title in play 1 (2.0 to 2.0 ms before the ask)"), "{t}");
    }

    /// One begun late is behind other work, one whose blob was refused is a compile again.
    #[test]
    fn a_late_start_and_a_refused_blob_are_counted() {
        let mut s = Sums::default();
        s.add(&Made { asked: 1, began: 1 + 40 * MS, ended: 50 * MS, again: true, driver: Some((9 * MS, false)), ..Made::default() });
        assert_eq!((s.behind, s.behind_longest, s.compiled_again.n, s.from_blob.n), (1, 40 * MS, 1, 0));
        // Begun within a millisecond is not behind anything (the negative control).
        s.add(&Made { asked: MS, began: MS + MS / 2, ended: 3 * MS, again: true, driver: Some((MS, true)), ..Made::default() });
        assert_eq!((s.behind, s.from_blob.n), (1, 1));
        assert!(s.text().contains("waited behind other work 1 (longest 40.0 ms)"));
    }
}
