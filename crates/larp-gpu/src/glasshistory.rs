//! Says whether the programs the translator's switches for the reflections change ran (the changes are
//! `larp_shader`'s; which of a switch's programs the title runs is its own setting, so a run that
//! tests a switch has to show that one of them did).
//!
//! - RT-SHIMMER-3, `LARP_GLASS_HISTORY` (`by_hash/glass_history.rs`): the two programs that resolve
//!   the reflections on glass over time hold this frame's sample in the range of its neighbours and
//!   keep more of a still surface's history.
//! - GLASS-RAYS-1, `LARP_GLASS_RAYS` (`by_hash/glass_rays.rs`): the two programs that cull the
//!   reflections' rays by a budget keep every ray on glass (`all`), or spread the losses over the
//!   frames (`spread`).
//! - GLASS-RAYS-1 part B, `LARP_REFLECTION_QUALITY` (`by_hash/reflections.rs`, `crate::reflections`): the programs
//!   of the reflections made for Ray Reconstruction. The title runs one of each two ray set-ups.

use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering};

/// Presents without a dispatch of any of the programs after which that is said.
const WAIT: u64 = 1200;

/// A switch that changes some programs, and what the log has said of it.
struct Watch {
    switch: &'static str,
    modes: &'static str,
    mode: fn() -> Option<&'static str>,
    /// Whether the translator left the program as the title's, its code not being the one known.
    refused: fn(&str) -> bool,
    /// The programs, by the hash a pipeline's shader carries, and what each is.
    programs: &'static [(&'static str, &'static str)],
    /// Programs logged, a bit each.
    seen: AtomicU16,
    presents: AtomicU64,
    told: AtomicBool,
}

static WATCHES: [Watch; 3] = [HISTORY, RAYS, QUALITY];

#[allow(clippy::declare_interior_mutable_const)]
const HISTORY: Watch = Watch {
    switch: "LARP_GLASS_HISTORY",
    modes: "careful, strong",
    mode: larp_shader::emit::glass_history,
    refused: |_| false,
    programs: &[
        ("34992f2b65a789a5", "the resolve that counts its frames"),
        ("1069ceb574bc92ca", "the resolve of a constant weight"),
    ],
    seen: AtomicU16::new(0),
    presents: AtomicU64::new(0),
    told: AtomicBool::new(false),
};

#[allow(clippy::declare_interior_mutable_const)]
const RAYS: Watch = Watch {
    switch: "LARP_GLASS_RAYS",
    modes: "all, spread",
    mode: larp_shader::emit::glass_rays,
    refused: larp_shader::emit::glass_rays_refused,
    programs: &[
        ("03e3e26783a5799b", "the rays' cull that sorts them by direction"),
        ("88def822f75bd744", "the rays' cull"),
    ],
    seen: AtomicU16::new(0),
    presents: AtomicU64::new(0),
    told: AtomicBool::new(false),
};

#[allow(clippy::declare_interior_mutable_const)]
const QUALITY: Watch = Watch {
    switch: crate::reflections::SWITCH,
    modes: "1, menu",
    mode: || crate::reflections::asked().then_some("menu"),
    refused: larp_shader::emit::reflection_quality_refused,
    programs: &[
        ("03e3e26783a5799b", "the rays' cull"),
        ("f0c91b4d2578f5bf", "the materials' mask"),
        ("fd8393c7f4e0e3da", "the opaque ray set-up"),
        ("7168dd781ca7efb9", "the opaque ray set-up with the screen's pixels"),
        ("049459e0c78e0d50", "the water's ray set-up"),
        ("11276d0c8bbe180a", "the water's ray set-up with the screen's pixels"),
        ("4031c6c05fa7ec48", "the opaque resolve"),
        ("1069ceb574bc92ca", "the glass's resolve"),
        ("441c0b3940ddfa2d", "the water's resolve"),
    ],
    seen: AtomicU16::new(0),
    presents: AtomicU64::new(0),
    told: AtomicBool::new(false),
};

impl Watch {
    /// What the log says of a dispatch of `hash`, once a program: `None` when it is neither, or said.
    fn line(&self, mode: &str, hash: &str, replaced: bool) -> Option<(bool, String)> {
        let i = self.programs.iter().position(|p| p.0 == hash)?;
        if self.seen.fetch_or(1 << i, Ordering::Relaxed) >> i & 1 == 1 {
            return None;
        }
        let (switch, (hash, what)) = (self.switch, self.programs[i]);
        Some(if replaced {
            (false, format!("{switch}={mode}: NOTHING CHANGED in {hash}, {what}: a replacement of the folder runs in its place"))
        } else if (self.refused)(hash) {
            (false, format!("{switch}={mode}: NOTHING CHANGED in {hash}, {what}: REFUSED, its code is not the one the change is made for"))
        } else {
            (true, format!("{switch}={mode}: CHANGED: {hash}, {what}, ran in its new form"))
        })
    }

    fn tick(&self) {
        if self.told.load(Ordering::Relaxed) {
            return;
        }
        let switch = self.switch;
        let Some(mode) = (self.mode)() else {
            self.told.store(true, Ordering::Relaxed);
            if let Some(v) = std::env::var_os(switch)
                && !["", "0", "off"].iter().any(|w| v.eq_ignore_ascii_case(w))
            {
                tracing::warn!("{switch}={v:?} is none of {}: NOTHING CHANGED", self.modes);
            }
            return;
        };
        let n = self.presents.fetch_add(1, Ordering::Relaxed) + 1;
        if self.seen.load(Ordering::Relaxed) != 0 {
            self.told.store(true, Ordering::Relaxed);
        } else if n == WAIT {
            self.told.store(true, Ordering::Relaxed);
            tracing::warn!("{switch}={mode}: NOTHING CHANGED so far: in {WAIT} presents none of its programs ran (menus and loading have none)");
        }
    }
}

/// Whether any of the switches is on.
pub(crate) fn on() -> bool {
    WATCHES.iter().any(|w| (w.mode)().is_some())
}

/// A compute dispatch of a program; `replaced` is asked only for the ones of a switch that is on.
pub(crate) fn dispatched(hash: &str, replaced: impl Fn() -> bool) {
    for w in &WATCHES {
        let Some(mode) = (w.mode)() else { continue };
        // (The hashes are told apart from almost every other by their first byte.)
        if !w.programs.iter().any(|p| p.0 == hash) {
            continue;
        }
        match w.line(mode, hash, replaced()) {
            Some((true, text)) => tracing::info!("{text}"),
            Some((false, text)) => tracing::warn!("{text}"),
            None => {}
        }
    }
}

/// Once a present.
pub(crate) fn tick() {
    WATCHES.iter().for_each(Watch::tick);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_program_is_said_once() {
        for (watch, mode) in [(HISTORY, "careful"), (RAYS, "all"), (QUALITY, "menu")] {
            let [(first, _), (second, _), ..] = *watch.programs else { panic!() };
            assert!(watch.line(mode, "63381c3250b287fa", false).is_none(), "another program");
            let (changed, text) = watch.line(mode, first, false).unwrap();
            assert!(changed && text.contains(&format!(": CHANGED: {first}")));
            assert!(watch.line(mode, first, false).is_none());
            let (changed, text) = watch.line(mode, second, true).unwrap();
            assert!(!changed && text.contains(&format!("NOTHING CHANGED in {second}")));
            assert!(watch.line(mode, second, true).is_none());
        }
        let refused = Watch { refused: |_| true, ..RAYS };
        let (changed, text) = refused.line("all", "88def822f75bd744", false).unwrap();
        assert!(!changed && text.contains("REFUSED"));
    }
}
