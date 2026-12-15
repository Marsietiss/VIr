//! GLASS-RAYS-1 part B, `LARP_REFLECTION_QUALITY`: the host's half of the title's reflections made for Ray
//! Reconstruction, at the rate the menu's "Reflection quality" asks for (`larp_shader`'s `lower/reflections.rs`
//! is the other half and says what is done). Ported from Darner (GPL-3.0, (c) its authors,
//! github.com/tyr0nsur/Darner, mirror of 2026-12-15 c179e25: `darner-gpu/src/dlss/rr.rs`, `rr/energy.rs`,
//! `draw.rs`).
//!
//! Rays a pixel, by the menu's value (Darner's table): low 1/16 to 1/4, medium 1/8 to 1/2 (glass 1/4), high
//! 1/4 to 1, ultra 1. The value is read each frame: a change in the menu needs no new translation.
//!
//! Everything waits for [`route`]: until the title's code was patched for it (its filters off, its trace at the
//! full size), the rates given are 0 and the translated programs do what the title's do.

pub(crate) mod energy;

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT};

pub(crate) const SWITCH: &str = "LARP_REFLECTION_QUALITY";

static ROUTE: AtomicBool = AtomicBool::new(false);
static QUALITY: AtomicU32 = AtomicU32::new(0);

const NAMES: [&str; 4] = ["low", "medium", "high", "ultra"];
const RAYS: [&str; 4] = ["1/16 to 1/4", "1/8 to 1/2, glass 1/4", "1/4 to 1", "1"];

/// Whether the switch asks for it (`apps/larp` then patches the title's code and says [`route`]).
pub fn asked() -> bool {
    larp_shader::emit::reflection_quality()
}

/// The title's code was patched for it.
pub fn route() {
    ROUTE.store(true, Relaxed);
    let q = QUALITY.load(Relaxed) as usize;
    tracing::info!("{SWITCH}: CHANGED: the title's reflections are traced for Ray Reconstruction; quality {}: {} rays a pixel", NAMES[q], RAYS[q]);
}

/// The value the title runs with, the menu's or its own: 0 low to 3 ultra.
pub fn set_quality(level: u32) {
    let level = level.min(3);
    if QUALITY.swap(level, Relaxed) != level && ROUTE.load(Relaxed) {
        let q = level as usize;
        tracing::info!("{SWITCH}: quality {}: {} rays a pixel", NAMES[q], RAYS[q]);
    }
}

/// For the overlay and the start's lines.
pub fn quality_name() -> &'static str {
    NAMES[QUALITY.load(Relaxed) as usize]
}

pub(crate) fn routed() -> bool {
    ROUTE.load(Relaxed)
}

/// The three layers' rates (`larp_shader::emit::REFLECTION_RATES`) of a quality.
pub(crate) const fn rates_of(quality: u32) -> u32 {
    match quality {
        0 => 0x555,
        1 => 0x616,
        2 => 0x777,
        _ => 0x444,
    }
}

pub(crate) fn rates() -> u32 {
    if routed() { rates_of(QUALITY.load(Relaxed)) } else { 0 }
}

/// The frame's number, for the hash and the order of the rays.
pub(crate) fn frame() -> u32 {
    (crate::queue::presented() + 1) as u32
}

/// The opaque layer's rate, and what its samples count for where that is one number.
fn opaque_rate() -> (u32, f32) {
    let code = rates() & 7;
    (code, if matches!(code, 1..=3) { 4.0 / code as f32 } else { 1.0 })
}

/// Whether the switch takes program `hash` from a replacement that `switch` turned on (a file cannot carry its
/// change): our translation runs instead, and that is said once.
pub(crate) fn takes(hash: &str, switch: &str) -> bool {
    if !asked() || !larp_shader::emit::reflection_program(hash) {
        return false;
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("{SWITCH}: {hash}'s replacement ({switch}=1) is not used: the switch changes its translation"));
    true
}

/// A texture of 32-bit words.
pub(crate) fn word_format(f: DXGI_FORMAT) -> bool {
    matches!(f, DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32_TYPELESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No rate without the route: the programs then do what the title's do.
    #[test]
    fn no_rate_before_the_title_is_patched() {
        set_quality(3);
        assert_eq!(rates(), 0);
        set_quality(9);
        assert_eq!(quality_name(), "ultra");
    }

    #[test]
    fn the_rates_are_the_layers_codes() {
        for (q, opaque, glass, water) in [(0, 5, 5, 5), (1, 6, 1, 6), (2, 7, 7, 7), (3, 4, 4, 4)] {
            assert_eq!(rates_of(q), opaque | glass << 4 | water << 8);
        }
    }

    #[test]
    fn the_weight_pass_compiles() {
        assert!(!energy::compiled().expect("weight_norm").is_empty());
    }
}
