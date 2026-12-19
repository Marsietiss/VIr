//! TWIN-SKIP (`LARP_TWIN_SKIP=1`, off by default; runtime-only, no shader, no pipeline): the
//! copies between a depth texture and its colour twin that would copy what is already there are
//! left out.
//!
//! A depth texture has no unordered access on the host; its colour twin stands in for it
//! (`crate::resource::Twin`). At a title barrier into unordered access the depth texture is copied
//! into the twin (`HostList::twin_in`); at one out of it the twin is copied back, and a 24-bit
//! depth plane's twin is drawn into the plane by a full pass (`HostList::twin_out`). Card time
//! (pc5-rv46-ct, int46, 12 in-game windows): "layer: depth textures and their twins" 0.217 ms a
//! frame in 10.8 stretches, 0.20 to 0.30 ms in each window, longest 0.63 ms, on the graphics queue.
//!
//! What is left out, per host list and in its recorded order (which on one queue is the card's):
//! - out: a copy back (and the plane pass) where the same list copied the texture into the twin, for
//!   these subresources or more, and has recorded no title draw, dispatch, indirect execution, copy,
//!   clear or resolve since. Nothing can have written the twin then (a shader writes it only in a
//!   draw or dispatch, however it reaches the view), so it holds what the texture does.
//! - in: a copy into the twin where the same list had the two equal for these subresources (a copy
//!   either way, or one left out) and has recorded none of that work since. Nothing can have written
//!   the texture or the twin then (the title writes a depth texture only by draws, clears, copies and
//!   resolves; another list cannot run inside this one).
//!
//! A list's record is emptied when it is reset; a list cut in parts keeps none across the cut. With
//! the switch off nothing is recorded or looked up: one load at each copy.
//!
//! Proof ([`line`], every 5 s while on): copies made and left out each way, and with
//! `LARP_CARD_TIMES` the card's ms a frame of the copies kept, from its last report.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `LARP_TWIN_SKIP`, read once; an INFO line the first time when on.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_TWIN_SKIP");
        if on {
            tracing::info!(
                "LARP_TWIN_SKIP active: copies between depth textures and their twins that would copy what is already \
                 there (no title work on the list since the two were last made equal) are left out (TWIN-SKIP)"
            );
        }
        on
    })
}

/// The card-times name of the copies (`HostList::twin_copy`).
pub(crate) const CARD_NAME: &str = "layer: depth textures and their twins";

/// Whether subresource range `outer` holds all of `inner`, as the copies read a barrier's range
/// (`crate::host::twin_copy_indices`: words first mip, mips, first slice, slices; mips 0 makes the
/// first word one subresource's index, `u32::MAX` every one). The planes' words are not read by the
/// copies (a twin has one plane; one of a stencil plane is copied whole). Unsure: false.
pub(crate) fn covers(outer: [u32; 6], inner: [u32; 6]) -> bool {
    if outer[1] == 0 && outer[0] == u32::MAX {
        return true;
    }
    if outer[1] == 0 || inner[1] == 0 {
        return outer[..4] == inner[..4];
    }
    let span = |first: u32, n: u32| (u64::from(first), u64::from(first) + u64::from(n));
    let (om, im) = (span(outer[0], outer[1]), span(inner[0], inner[1]));
    let (os, is) = (span(outer[2], outer[3]), span(inner[2], inner[3]));
    om.0 <= im.0 && im.1 <= om.1 && os.0 <= is.0 && is.1 <= os.1
}

/// One list's pairs known equal: the twin (its pointer), the subresources, and the list's work count
/// when they were made equal.
#[derive(Default)]
pub(crate) struct Equal(Vec<(usize, [u32; 6], u64)>);

impl Equal {
    /// Whether the twin at `twin` holds what its depth texture does over `sub`, with the list's work
    /// count now `work`.
    pub(crate) fn holds(&self, twin: usize, sub: [u32; 6], work: u64) -> bool {
        self.0.iter().any(|&(t, s, w)| t == twin && w == work && covers(s, sub))
    }

    /// The two are equal over `sub` from here (a copy either way, or one left out).
    pub(crate) fn made(&mut self, twin: usize, sub: [u32; 6], work: u64) {
        // Entries of older work counts can never match again.
        self.0.retain(|&(_, _, w)| w == work);
        if !self.holds(twin, sub, work) {
            self.0.push((twin, sub, work));
        }
    }

    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }
}

/// Copies into twins made and left out, copies out of twins made and left out.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A copy into the twin (`into`) or out of it, made or left out (`skipped`).
pub(crate) fn count(into: bool, skipped: bool) {
    COUNTS[usize::from(!into) * 2 + usize::from(skipped)].fetch_add(1, Relaxed);
}

/// The card's microseconds a frame of [`CARD_NAME`] in `LARP_CARD_TIMES`' last report (+1, 0 none).
static CARD_US: AtomicU64 = AtomicU64::new(0);

/// From `crate::cardzones::report`: the card's ms a frame by name.
pub(crate) fn card_report<'a>(all: impl IntoIterator<Item = (f64, &'a str)>) {
    if !on() {
        return;
    }
    let ms = all.into_iter().find(|(_, name)| *name == CARD_NAME).map_or(0.0, |(ms, _)| ms);
    CARD_US.store((ms * 1000.0).round() as u64 + 1, Relaxed);
}

/// The proof line since the last one: `None` off.
pub(crate) fn line() -> Option<String> {
    if !on() {
        return None;
    }
    let [into, into_skipped, out, out_skipped] = COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    let card = match CARD_US.swap(0, Relaxed) {
        0 => "card times off".to_owned(),
        us => format!("the copies kept {:.3} ms a frame on the card", (us - 1) as f64 / 1000.0),
    };
    Some(format!(
        "LARP_TWIN_SKIP: depth twin copies since the last line: into twins {into} made, {into_skipped} left out; out of \
         twins (with the plane pass) {out} made, {out_skipped} left out; {card}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::barriers::WHOLE;

    #[test]
    fn twin_skip_ranges_cover() {
        assert!(covers(WHOLE, [2, 1, 0, 1, 0, 1]));
        assert!(covers(WHOLE, [5, 0, 0, 0, 0, 0]));
        assert!(!covers([2, 1, 0, 1, 0, 1], WHOLE));
        assert!(covers([0, 4, 0, 1, 0, 1], [2, 2, 0, 1, 0, 1]));
        assert!(!covers([0, 4, 0, 1, 0, 1], [3, 2, 0, 1, 0, 1]));
        assert!(!covers([0, 4, 0, 1, 0, 1], [0, 1, 0, 2, 0, 1]), "a slice past it");
        assert!(covers([5, 0, 0, 0, 0, 0], [5, 0, 0, 0, 0, 0]));
        assert!(!covers([5, 0, 0, 0, 0, 0], [4, 0, 0, 0, 0, 0]));
        assert!(!covers([0, 4, 0, 1, 0, 1], [2, 0, 0, 0, 0, 0]), "an index against a range: unsure");
    }

    /// Equal while no work came between; any work ends it; another twin or range is not held.
    #[test]
    fn twin_skip_equal_needs_no_work_between() {
        let mut e = Equal::default();
        e.made(1, [0, 4, 0, 1, 0, 1], 7);
        assert!(e.holds(1, [1, 1, 0, 1, 0, 1], 7));
        assert!(!e.holds(1, [1, 1, 0, 1, 0, 1], 8), "work between");
        assert!(!e.holds(2, [1, 1, 0, 1, 0, 1], 7), "another twin");
        assert!(!e.holds(1, [3, 2, 0, 1, 0, 1], 7), "a range past it");
        e.made(2, WHOLE, 8);
        assert!(!e.holds(1, [1, 1, 0, 1, 0, 1], 8), "old entries gone");
        assert!(e.holds(2, [0, 1, 0, 1, 0, 1], 8));
        e.clear();
        assert!(!e.holds(2, [0, 1, 0, 1, 0, 1], 8));
    }
}
