//! The launcher's look for the painted panel and card (`apps/larp` `launcher.rs` on
//! `exp/launcher-polish`: its colours, Segoe UI): dark panels, one violet accent, light text; amber
//! and red only for what is wrong. The colours are display (sRGB) values: the overlay's blend pass
//! makes them linear for a float back buffer and puts them at paper white in HDR10 (`overlay.rs`,
//! `blend`), so white here is the paper white the menu sets, not the display's peak.

use super::canvas::Canvas;

/// The launcher's `PANEL`, `BORDER`, `TEXT`, `MUTED`, `ACCENT`, `WARN` and `ERROR`.
pub(crate) const PANEL: [u8; 3] = [27, 25, 35];
pub(crate) const BORDER: [u8; 3] = [52, 48, 63];
pub(crate) const TEXT: [u8; 3] = [240, 237, 245];
pub(crate) const MUTED: [u8; 3] = [161, 155, 174];
pub(crate) const ACCENT: [u8; 3] = [172, 145, 245];
pub(crate) const WARN: [u8; 3] = [230, 180, 100];
pub(crate) const BAD: [u8; 3] = [240, 128, 128];
/// The track under a bar, and the graph's ground and lines.
pub(crate) const TRACK: [u8; 3] = [44, 41, 56];
pub(crate) const GROUND: [u8; 3] = [33, 31, 43];
pub(crate) const LINE: [u8; 3] = [78, 72, 96];

/// The reference's height: layouts are drawn for a screen of this many pixels and scaled to the
/// screen's own (as the small panel's, `small.rs`).
pub(crate) const REF_H: f32 = 941.0;

/// Reference units to pixels for a screen `height` high, times the menu's panel size.
pub(crate) fn scale(height: u32) -> f32 {
    (height as f32 / REF_H).max(0.5) * crate::overlay::panels::scale()
}

/// A box with rounded corners (`r` pixels) in `colour` at `alpha`, and a line of `border` one
/// pixel wide around it (none at alpha 0): drawn first, under what is written on it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rounded(c: &mut Canvas, x0: f32, y0: f32, x1: f32, y1: f32, r: f32, colour: [u8; 3], alpha: f32, border: Option<[u8; 3]>) {
    // How much of the pixel (x, y) is inside the box, its corners round: by the distance from a
    // corner's centre, a pixel's width of edge.
    let inside = |x: f32, y: f32, inset: f32| -> f32 {
        let (cx, cy) = (x + 0.5, y + 0.5);
        let (l, t, rr, b) = (x0 + inset, y0 + inset, x1 - inset, y1 - inset);
        let rad = (r - inset).max(0.0);
        let dx = if cx < l + rad { l + rad - cx } else if cx > rr - rad { cx - (rr - rad) } else { 0.0 };
        let dy = if cy < t + rad { t + rad - cy } else if cy > b - rad { cy - (b - rad) } else { 0.0 };
        let d = if dx > 0.0 && dy > 0.0 {
            (dx * dx + dy * dy).sqrt() - rad
        } else {
            (l - cx).max(cx - rr).max(t - cy).max(cy - b)
        };
        (0.5 - d).clamp(0.0, 1.0)
    };
    for y in y0.floor().max(0.0) as i32..(y1.ceil() as i32).min(c.h as i32) {
        for x in x0.floor().max(0.0) as i32..(x1.ceil() as i32).min(c.w as i32) {
            let (fx, fy) = (x as f32, y as f32);
            let outer = inside(fx, fy, 0.0);
            if outer <= 0.0 {
                continue;
            }
            match border {
                Some(line) => {
                    let inner = inside(fx, fy, 1.0);
                    c.blend(x, y, colour, alpha * inner);
                    c.blend(x, y, line, alpha.max(0.6) * (outer - inner).max(0.0));
                }
                None => c.blend(x, y, colour, alpha * outer),
            }
        }
    }
}

/// A bar: its track the whole width, `share` (0 to 1) of it filled in `colour`, with rounded ends.
pub(crate) fn bar(c: &mut Canvas, x0: f32, y0: f32, x1: f32, h: f32, share: f32, colour: [u8; 3]) {
    rounded(c, x0, y0, x1, y0 + h, h / 2.0, TRACK, 1.0, None);
    let fill = x0 + (x1 - x0) * share.clamp(0.0, 1.0);
    if fill > x0 + 0.5 {
        rounded(c, x0, y0, fill.max(x0 + h), y0 + h, h / 2.0, colour, 1.0, None);
    }
}
