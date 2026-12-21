//! Revisit large read-only shadows that fell back to system memory
//! under the VRAM placement line or the shadow pools' caps.
//!
//! Ported from skuza-oss/vodka 64253c8 (Gimzzy's placeline, GPL-3.0-or-later;
//! credit Gimzzy / skuza-oss). Adapted to this tree: the room is asked under
//! OUR placement gate (`LARP_PLACE_GATE`, four fifths by default, `target`
//! with the switch) instead of the donor's hard four fifths, the switch is
//! OFF by default (the donor defaults it on), and the mover prints the
//! admission breakdown (CONDUCTOR) the donor lacks. With the default gate
//! and the use above four fifths after a heavy scene the room is 0 and
//! nothing moves: pair `LARP_PLACE_MOVE=1` with `LARP_PLACE_GATE=target`
//! (LARP-SLOWDOWN-1) for the re-home to have room at the quiet spot.
//!
//! A spilled copy is eligible while it is GPU-read recently (a binding
//! stamps frame+2) and never CPU-written (`wrote()` is terminal). The mover
//! runs under the submission lock, once a frame, promotes at most 64 MiB,
//! builds the replacement card side first, swaps the table entry, re-points
//! new bindings (`descriptor::stage::changed`) and retires the old copy
//! behind the flights that still hold it.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::askwhy::Who;
use crate::shadow::Shadow;

/// The most bytes promoted in one frame.
const PER_FRAME: u64 = 64 << 20;
const UNTRACKED: u64 = 0;
const SPILLED: u64 = 1;
const INELIGIBLE: u64 = u64::MAX;

/// `LARP_PLACE_MOVE=1`: the mover runs. Default off: every hook is one
/// cached flag load and nothing is tracked, counted or moved.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on_unless_off("LARP_PLACE_MOVE"))
}

/// A spilled copy's eligibility, kept on the copy itself.
pub(crate) struct Mark(AtomicU64);

impl Mark {
    pub(crate) const fn new() -> Self {
        Self(AtomicU64::new(UNTRACKED))
    }

    /// The copy was made in the PC's memory though its size would have fit
    /// the card: a candidate once the room returns.
    pub(crate) fn spilled(&mut self) {
        if enabled() {
            *self.0.get_mut() = SPILLED;
        }
    }

    /// A binding asked for the copy: a GPU read stamps frame+2 (recent for
    /// this frame and the next). Write-kind consumers (a copy's source or
    /// destination, a fill, an RT range) stamp nothing. INELIGIBLE stays
    /// terminal: a recording thread may declare a write while another is
    /// recording a read.
    pub(crate) fn asked(&self, who: Who) {
        let state = self.0.load(Relaxed);
        if state == UNTRACKED || state == INELIGIBLE
            || matches!(who, Who::CopySource | Who::CopyDest | Who::Fill | Who::RtRange)
        {
            return;
        }
        let now = crate::frame::current() + 2;
        if state < now {
            // INELIGIBLE must remain terminal under the race.
            self.0.fetch_max(now, Relaxed);
        }
    }

    /// The CPU wrote the copy (a shader-write declaration): never promote.
    pub(crate) fn wrote(&self) {
        if self.0.load(Relaxed) != UNTRACKED {
            self.0.store(INELIGIBLE, Relaxed);
        }
    }

    /// The copy was promoted: its mark is spent.
    pub(crate) fn promoted(&self) {
        self.0.store(INELIGIBLE, Relaxed);
    }

    fn eligible(&self) -> bool {
        !matches!(self.0.load(Relaxed), UNTRACKED | INELIGIBLE)
    }

    /// GPU-read recently enough to promote at `frame`.
    pub(crate) fn recent(&self, frame: u64) -> bool {
        let state = self.0.load(Relaxed);
        state > SPILLED && state != INELIGIBLE && state >= frame + 1
    }
}

static SPILLS: Mutex<Vec<Weak<Shadow>>> = Mutex::new(Vec::new());

/// Called after a shadow is stored, with neither shadow table locked.
pub(crate) fn note(copy: &Arc<Shadow>) {
    if !enabled() {
        return;
    }
    // A recording thread may already have bound the copy after the table
    // was unlocked. Its frame stamp still identifies an eligible spill.
    if copy.place.eligible() {
        SPILLS.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(copy));
    }
}

/// The mover's counts of several frames, for one line every [`LINE_EVERY`].
struct Sums {
    since: Option<std::time::Instant>,
    frames: u64,
    sums: [u64; 13],
}

const LINE_EVERY: std::time::Duration = std::time::Duration::from_secs(5);

impl Sums {
    const NEW: Sums = Sums { since: None, frames: 0, sums: [0; 13] };

    /// A frame's counts at `at`; the frames and sums to say where a line is due, which start again.
    fn add(&mut self, counts: [u64; 13], at: std::time::Instant) -> Option<(u64, [u64; 13])> {
        let since = *self.since.get_or_insert(at);
        self.frames += 1;
        for (sum, n) in self.sums.iter_mut().zip(counts) {
            *sum += n;
        }
        if at.duration_since(since) < LINE_EVERY {
            return None;
        }
        let said = (self.frames, self.sums);
        *self = Sums { since: Some(at), ..Sums::NEW };
        Some(said)
    }
}

/// Called under the submission lock before planning any new flight.
pub(crate) fn mover() {
    if !enabled() {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
    let frame = crate::frame::current();
    if LAST.swap(frame, Relaxed) == frame {
        return;
    }

    // The population: every spill noted, alive or not. Each entry lands in
    // exactly one of: candidate (recent), eligible-later, dropped.
    let (candidates, spills, later, dropped) = {
        let mut spills = SPILLS.lock().unwrap_or_else(|e| e.into_inner());
        let mut candidates = Vec::new();
        let (mut total, mut later, mut dropped) = (0u64, 0u64, 0u64);
        spills.retain(|weak| {
            total += 1;
            let Some(copy) = weak.upgrade() else {
                dropped += 1;
                return false;
            };
            if copy.place.recent(frame) {
                candidates.push(copy);
                true
            } else if copy.place.eligible() {
                later += 1;
                true
            } else {
                dropped += 1;
                false
            }
        });
        (candidates, total, later, dropped)
    };

    let mut room = super::placement_room().min(PER_FRAME);
    let (mut moved, mut promoted) = (0u64, 0u64);
    // Refusals by consumer, named (admission breakdown).
    let (mut no_room, mut flights, mut pending, mut cap, mut make, mut stale, mut gone) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    for copy in &candidates {
        let (start, len) = copy.span();
        let bytes = len.next_multiple_of(1 << 16);
        if bytes > room {
            no_room += 1;
            continue;
        }
        if crate::host::flights_write(start as usize, (start + len) as usize) {
            flights += 1;
            continue;
        }
        if copy.writes_pending() {
            pending += 1;
            continue;
        }
        match crate::shadow::place_move(copy, bytes, frame) {
            crate::shadow::Moved::Yes => {
                room -= bytes;
                moved += bytes;
                promoted += 1;
            }
            crate::shadow::Moved::Cap => cap += 1,
            crate::shadow::Moved::Make => make += 1,
            crate::shadow::Moved::Stale => stale += 1,
            crate::shadow::Moved::Gone => gone += 1,
        }
    }
    let counted = promoted + no_room + flights + pending + cap + make + stale + gone;
    let unaccounted = (candidates.len() as u64).saturating_sub(counted);
    debug_assert_eq!(unaccounted, 0, "a mover path is not counted");
    // The sums of some seconds in one line: a line a frame made a log of 310 MB in a session.
    let now = [
        spills, candidates.len() as u64, later, dropped, promoted, no_room, flights, pending, cap, make, stale, gone, unaccounted,
    ];
    static SUMS: Mutex<Sums> = Mutex::new(Sums::NEW);
    let due = SUMS.lock().unwrap_or_else(|e| e.into_inner()).add(now, std::time::Instant::now());
    if let Some((frames, s)) = due {
        let [spills, candidates, later, dropped, promoted, no_room, flights, pending, cap, make, stale, gone, unaccounted] = s;
        tracing::info!(
            frame,
            "placement mover (LARP_PLACE_MOVE), the sums of {frames} frames: spills {spills} = candidates {candidates} + eligible-later {later} + dropped {dropped}; \
             candidates {candidates} = promoted {promoted} + refused room {no_room} + flights {flights} + pending {pending} + cap {cap} + make {make} + stale {stale} + gone {gone}, unaccounted {unaccounted}",
        );
    }
    if moved != 0 {
        tracing::debug!(frame, mib = (moved as f64) / ((1 << 20) as f64), "card memory: promoted read-only shadows");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ten seconds at 60 frames a second: two lines, not 600, and no frame's counts are lost.
    #[test]
    fn the_movers_line_is_the_sum_of_some_seconds() {
        let start = std::time::Instant::now();
        let mut sums = Sums::NEW;
        let said: Vec<_> = (0..=600u32)
            .filter_map(|i| sums.add([1; 13], start + std::time::Duration::from_millis(17) * i))
            .collect();
        assert_eq!(said.len(), 2);
        assert!(said.iter().all(|(frames, s)| *frames == s[0]));
        assert_eq!(said.iter().map(|(f, _)| f).sum::<u64>() + sums.frames, 601);
    }

    /// The donor's case: only recent read-only bindings are candidates.
    #[test]
    fn only_recent_read_only_bindings_are_candidates() {
        let frame = crate::frame::current();
        let mark = Mark(AtomicU64::new(SPILLED));
        mark.asked(Who::CopySource);
        assert!(!mark.recent(frame));
        mark.asked(Who::Vertex);
        assert!(mark.eligible());
        assert!(mark.recent(frame));
        assert!(mark.recent(frame + 1));
        assert!(!mark.recent(frame + 2));
        mark.wrote();
        mark.asked(Who::Index);
        assert!(!mark.recent(frame));
        assert!(!mark.eligible());
    }

    /// MUST-FAIL case: a CPU-written shadow is never promoted. Without the
    /// `wrote()` hook in `Shadow::gpu_writes` (or without its terminal
    /// store) a written shadow stays a candidate and this fails.
    #[test]
    fn a_cpu_written_shadow_is_never_a_candidate() {
        let frame = crate::frame::current();
        let mark = Mark(AtomicU64::new(SPILLED));
        mark.asked(Who::Vertex);
        assert!(mark.recent(frame), "read-only and recent: a candidate");
        mark.wrote();
        assert!(!mark.eligible(), "a CPU write must end eligibility");
        assert!(!mark.recent(frame), "a CPU-written shadow must not be promoted");
        // A later read binding must not revive it (the fetch_max race).
        mark.asked(Who::Index);
        mark.asked(Who::Vertex);
        assert!(!mark.eligible());
        assert!(!mark.recent(frame + 1));
    }

    /// An untracked copy (never spilled) is never a candidate, and a write
    /// to it leaves it untracked (nothing to end).
    #[test]
    fn untracked_copies_are_not_candidates() {
        let frame = crate::frame::current();
        let mark = Mark::new();
        mark.asked(Who::Vertex);
        assert!(!mark.eligible());
        assert!(!mark.recent(frame));
        mark.wrote();
        assert!(!mark.eligible());
    }

    /// A promoted copy's mark is spent: it is not promoted twice.
    #[test]
    fn promotion_spends_the_mark() {
        let frame = crate::frame::current();
        let mark = Mark(AtomicU64::new(SPILLED));
        mark.asked(Who::Vertex);
        assert!(mark.recent(frame));
        mark.promoted();
        assert!(!mark.eligible());
        assert!(!mark.recent(frame));
    }

    /// Write-kind consumers stamp nothing: a copy used as a copy's source
    /// or destination, a fill or an RT range is not proven GPU-read.
    #[test]
    fn write_kind_consumers_do_not_stamp() {
        let frame = crate::frame::current();
        for who in [Who::CopySource, Who::CopyDest, Who::Fill, Who::RtRange] {
            let mark = Mark(AtomicU64::new(SPILLED));
            mark.asked(who);
            assert!(!mark.recent(frame), "{who:?} must not stamp a read");
            assert!(mark.eligible(), "still eligible for a later real read");
        }
    }
}
