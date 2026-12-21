//! `LARP_SKIP_EMPTY_WORK=1` (launch, off by default): a title call that asks
//! the card for no work returns at once in [`super::State`], before its
//! pipeline, tables, views, vertex buffers and barriers are set for work the
//! card would not do. What the title set stays owed to the next call, as
//! every set does. Counted per frame in a line every 30 s at most.
//!
//! What "no work" is, from the call's own arguments alone:
//! - a dispatch with a zero count in a dimension (groups, or threads for
//!   `DispatchX`): D3D12 runs nothing for it;
//! - a mesh dispatch of no groups (the title's mesh programs take x only);
//! - a draw of no vertices or indices, or of no instances;
//! - an indirect execution whose MAXIMUM command count is 0: the card runs
//!   min(count buffer, maximum) records, so none.
//!
//! What it is NOT: an indirect execution with a maximum above 0. Its record
//! (group, vertex or instance counts) and its count buffer live in card
//! memory that earlier dispatches of the same list may write; the processor
//! cannot know they are zero, so such a call is always recorded. Emptiness
//! there stays the card's to find (`LARP_INDIRECT_SPLIT` is the switch for
//! the parts a screen cannot fill).
//!
//! Not run for a call left out: the hooks that hang on a title call's
//! program (`LARP_AMORTIZE`'s site count, the opacity-micromap bake, the
//! ray-reconstruction and ambient-band observers, the census lines, the
//! title's open occlusion queries' draw counts for a direct draw). A bake
//! program's empty dispatch is counted as not recorded, as its other
//! unrecorded dispatches are. An empty indirect execution reports "ran"
//! (nothing of it was dropped), as a masked-out one does.
//!
//! Ported by hand from RicerBoy/DropItLikeItsHot b01eee1d2 (dilih-stable
//! 1.4.1, `crates/larp-gpu/src/draw/emptywork.rs`, GPL-3.0; CREDITS.md),
//! which has it from the Atlas package's Loom C52 (GPL-3.0-or-later; its
//! occlusion part is not ported there or here). Off by default in both.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

const NAME: &str = "LARP_SKIP_EMPTY_WORK";

/// What was left out: dispatch, mesh, draw, indirect.
pub(crate) const DISPATCH: usize = 0;
pub(crate) const MESH: usize = 1;
pub(crate) const DRAW: usize = 2;
pub(crate) const INDIRECT: usize = 3;
static EMPTY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Whether `LARP_SKIP_EMPTY_WORK` is on (the switch words of
/// `larp_core::switch`; read once, logged once; a test's override first).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(v) = larp_core::switch::override_raw(NAME) {
        return larp_core::switch::on_unless_off_value(NAME, v.as_deref());
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on_unless_off(NAME);
        if on {
            tracing::info!(
                "LARP_SKIP_EMPTY_WORK (on by default since 21 Dec, 0 turns it off): title calls with no work return before their state is set (DropItLikeItsHot 1.4.1, Atlas C52)"
            );
        }
        on
    })
}

/// A dispatch of `x`, `y`, `z` groups (or threads) runs nothing.
#[inline]
pub(crate) fn no_groups(x: u32, y: u32, z: u32) -> bool {
    x == 0 || y == 0 || z == 0
}

/// A draw of `elements` vertices or indices in `instances` instances draws
/// nothing.
#[inline]
pub(crate) fn no_elements(elements: u32, instances: u32) -> bool {
    elements == 0 || instances == 0
}

/// An indirect execution of at most `max` records runs none. Only the
/// maximum says so: the records and the count buffer are the card's (the
/// module's notes).
#[inline]
pub(crate) fn no_commands(max: u32) -> bool {
    max == 0
}

/// Whether a call of `kind` with `empty` work is left out (counted).
#[inline]
pub(crate) fn skip(kind: usize, empty: bool) -> bool {
    if empty && on() {
        EMPTY[kind].fetch_add(1, Ordering::Relaxed);
        return true;
    }
    false
}

/// The counts since the last line, per frame: every 30 s at most, with
/// `frames` the frames since the last call.
pub(crate) fn report(frames: f64) {
    if !on() {
        return;
    }
    static SPAN: std::sync::Mutex<Option<(std::time::Instant, f64)>> = std::sync::Mutex::new(None);
    let mut span = SPAN.lock().unwrap_or_else(|e| e.into_inner());
    let (since, total) = span.get_or_insert_with(|| (std::time::Instant::now(), 0.0));
    *total += frames;
    if since.elapsed().as_secs() < 30 {
        return;
    }
    let f = total.max(1.0);
    let [dispatches, mesh, draws, indirect] = EMPTY.each_ref().map(|v| v.swap(0, Ordering::Relaxed) as f64 / f);
    tracing::info!(
        "LARP_SKIP_EMPTY_WORK per frame over the last 30 s: dispatches {dispatches:.1}, mesh {mesh:.1}, draws {draws:.1}, indirect {indirect:.1} left out"
    );
    *span = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Off (an off word; unset is on since 21 Dec): nothing is left out, whatever the
    /// counts. On: only calls with no work. Fails if the switch acted when
    /// off, or if a call with work were left out when on.
    #[test]
    fn off_keeps_every_call_and_on_leaves_out_only_empty_ones() {
        // (unset is on, the default since 21 Dec)
        larp_core::switch::set_override(NAME, None);
        assert!(on());
        for off in [Some("0"), Some("off")] {
            larp_core::switch::set_override(NAME, off);
            assert!(!on());
            for kind in [DISPATCH, MESH, DRAW, INDIRECT] {
                assert!(!skip(kind, true), "off ({off:?}): an empty call is recorded as before");
                assert!(!skip(kind, false));
            }
        }
        larp_core::switch::set_override(NAME, Some("1"));
        for kind in [DISPATCH, MESH, DRAW, INDIRECT] {
            assert!(skip(kind, true));
            assert!(!skip(kind, false), "a call with work is never left out");
        }
        larp_core::switch::set_override(NAME, None);
    }

    /// What no work is: a zero in any dispatch dimension, no elements or no
    /// instances, a maximum of no commands. Fails if a call with work in
    /// every dimension counted as empty (it would vanish), or if an
    /// indirect execution with a maximum above 0 did (its counts are the
    /// card's to know).
    #[test]
    fn what_counts_as_no_work() {
        assert!(no_groups(0, 1, 1) && no_groups(8, 0, 1) && no_groups(8, 8, 0) && no_groups(0, 0, 0));
        assert!(!no_groups(1, 1, 1) && !no_groups(u32::MAX, 1, 65_535));
        assert!(no_elements(0, 1) && no_elements(3, 0) && no_elements(0, 0));
        assert!(!no_elements(3, 1) && !no_elements(1, u32::MAX));
        assert!(no_commands(0));
        assert!(!no_commands(1) && !no_commands(u32::MAX));
    }
}
