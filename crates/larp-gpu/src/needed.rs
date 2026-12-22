//! One line a minute: how often each of the three fixes of the hang's hunt
//! (22 Dec) would have been needed since the start. A drive without a loss
//! says little by itself; these counts say whether a cause was there.
//!
//! - The batch culls' records (`LARP_INDIRECT_GUARD`, `crate::indirect`):
//!   those that were nobody's count when their submission was prepared,
//!   those written anew while an earlier list that reads them had not been
//!   reset, and those title memory held otherwise when their list was reset.
//!   The last two see the same thing from its two ends, one rewrite can be in
//!   both: not to be added up. Both go by the layer's clock (its reset, not
//!   the card's end): upper limits.
//! - A compute submission whose lists were done while its copies on the
//!   graphics queue were not ([`COPIES_BEHIND`]).
//! - A loop of a translated program stopped at its bound ([`LOOPS_STOPPED`]).
//!
//! Counting only: nothing here changes what is executed.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// One of the counts below, and whether the code that counts it is in this
/// build ([`Count::there`]): a count nobody makes is not a zero.
pub(crate) struct Count {
    n: AtomicU64,
    of: AtomicU64,
    there: bool,
}

impl Count {
    const fn new(there: bool) -> Self {
        Self { n: AtomicU64::new(0), of: AtomicU64::new(0), there }
    }

    /// One more case looked at, `hit`: the fix was needed for it.
    #[allow(dead_code)]
    pub(crate) fn saw(&self, hit: bool) {
        self.of.fetch_add(1, Relaxed);
        if hit {
            self.n.fetch_add(1, Relaxed);
        }
    }

    /// `of` more cases looked at, and `n` found where the fix was needed (`crate::early`, which finds
    /// a case's end apart from its start).
    pub(crate) fn add(&self, n: u64, of: u64) {
        self.of.fetch_add(of, Relaxed);
        self.n.fetch_add(n, Relaxed);
    }

    fn now(&self) -> Option<[u64; 2]> {
        self.there.then(|| [self.n.load(Relaxed), self.of.load(Relaxed)])
    }
}

/// Of the compute submissions with copies of their own on the graphics
/// queue (once each): those whose lists were done before the copies.
/// `true` with the commit that calls [`Count::saw`].
pub(crate) static COPIES_BEHIND: Count = Count::new(true);
/// Of the runs of programs with a bounded loop that were read back: those
/// that reached the bound. `true` with the commit that counts them.
///
/// Not counted with the bound itself (`larp_shader`'s `BOUNDED_LOOPS`): only the card knows that
/// a lane reached it, and the translation's own report (`LARP_LOOP_REPORT`, diagnostics builds)
/// costs a view slot and a store in every program's code. What the processor can count instead
/// is the counts in the title's memory when the dispatch is translated and again when its list
/// is reset, as the batch culls' records are read: not written yet.
pub(crate) static LOOPS_STOPPED: Count = Count::new(false);

const EVERY: std::time::Duration = std::time::Duration::from_secs(60);

/// The line, at most once a minute, from the frame meter (`crate::host`).
pub(crate) fn line() {
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|at| at.elapsed() < EVERY) {
            return;
        }
        *last = Some(std::time::Instant::now());
    }
    tracing::info!("{}", now());
}

/// The counts as they stand, for the line and for the note at a removal of
/// the host device.
pub(crate) fn now() -> String {
    words(crate::indirect::guard_totals(), COPIES_BEHIND.now(), LOOPS_STOPPED.now())
}

/// `guard`: records prepared, nobody's count, written anew in the air, held
/// otherwise at the reset; the others: needed, of how many. `None`: not
/// counted in this run.
fn words(guard: Option<[u64; 4]>, copies: Option<[u64; 2]>, loops: Option<[u64; 2]>) -> String {
    let guard = guard.map_or_else(
        || "batch cull records not counted (the guard is off, or its book was in use)".to_owned(),
        |[of, none, anew, other]| {
            format!(
                "batch cull records that were nobody's count {none} of {of}, written anew while a list reading them \
                 was out {anew} of {of} (seen from the other end, at the list's reset: {other})"
            )
        },
    );
    let copies = copies.map_or_else(
        || "copies behind a finished compute submission not counted".to_owned(),
        |[n, of]| format!("compute submissions finished before their copies {n} of {of}"),
    );
    let loops = loops.map_or_else(
        || "loops at their bound not counted".to_owned(),
        |[n, of]| format!("loops stopped at their bound {n} of {of}"),
    );
    format!("FIXES NEEDED since the start: {guard}; {copies}; {loops}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_count_nobody_makes_is_not_a_zero() {
        let nothing = words(None, None, None);
        assert_eq!(nothing.matches("not counted").count(), 3);
        assert!(!nothing.contains(" 0 "));
        let all = words(Some([900, 3, 2, 5]), Some([0, 41]), Some([1, 7]));
        assert_eq!(
            all,
            "FIXES NEEDED since the start: batch cull records that were nobody's count 3 of 900, written anew while a \
             list reading them was out 2 of 900 (seen from the other end, at the list's reset: 5); compute \
             submissions finished before their copies 0 of 41; loops stopped at their bound 1 of 7"
        );
    }

    #[test]
    fn a_case_is_counted_once_and_only_a_hit_as_needed() {
        let count = Count::new(true);
        count.saw(false);
        count.saw(true);
        count.saw(false);
        assert_eq!(count.now(), Some([1, 3]));
        assert_eq!(Count::new(false).now(), None);
    }
}
