//! UPSCALER-TIME-2 (`LARP_RR_LEAN`, off): our preparation for Ray Reconstruction without the work
//! nobody reads. What its evaluation is given stays the same, bit for bit (`super::bench`).
//!
//! - `pass`, the conversion pass (`super::convert`) on the card: the hit distance texture is neither
//!   written nor taken to the pass's layout and back in a frame without a hit distance (it was
//!   cleared to 0 and then not given), nor the bias mask's in one without the mask; the roughness is
//!   taken from the normals' texel where both are one texture (it was fetched twice). On the
//!   processor: the pass's descriptor heap is used again once its list has run (one was made every
//!   frame).
//! - `bind`, the look for the G-buffer at every change of render targets (`super::gbuffer`), on the
//!   processor alone: targets that cannot be it by their count or formats are left at once; before,
//!   each was pinned and described first.
//!
//! `1` is both. `alternate` is the measurement: `bind` always, and `pass` in turns of
//! [`SPELL`] presents with and without, so one run holds both sides
//! (`LARP_CARD_TIMES_UPSCALER=1` has a name for each).

use std::sync::OnceLock;

const SWITCH: &str = "LARP_RR_LEAN";

/// Presents of each half of `alternate`.
const SPELL: u64 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Mode {
    pass: Pass,
    bind: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    Off,
    On,
    Alternate,
}

const OFF: Mode = Mode { pass: Pass::Off, bind: false };

fn parse(value: Option<&str>) -> Result<Mode, &str> {
    match value.unwrap_or("").trim().to_ascii_lowercase().as_str() {
        "" | "0" | "off" | "false" | "no" => Ok(OFF),
        "1" | "on" | "true" | "yes" => Ok(Mode { pass: Pass::On, bind: true }),
        "pass" => Ok(Mode { pass: Pass::On, bind: false }),
        "bind" => Ok(Mode { pass: Pass::Off, bind: true }),
        "alternate" => Ok(Mode { pass: Pass::Alternate, bind: true }),
        _ => Err(value.unwrap_or("").trim()),
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var(SWITCH).ok();
        let mode = parse(value.as_deref()).unwrap_or_else(|v| {
            tracing::warn!("{SWITCH}=\"{v}\" is none of 1, pass, bind, alternate: NOTHING CHANGED");
            OFF
        });
        if mode != OFF {
            tracing::info!(pass = ?mode.pass, bind = mode.bind, "{SWITCH}: CHANGED, our preparation for Ray Reconstruction leaves out what nobody reads");
        }
        mode
    })
}

fn pass_at(pass: Pass, present: u64) -> bool {
    match pass {
        Pass::Off => false,
        Pass::On => true,
        Pass::Alternate => (present / SPELL).is_multiple_of(2),
    }
}

/// Whether the conversion pass recorded now is the lean one.
pub(crate) fn pass() -> bool {
    let pass = mode().pass;
    pass != Pass::Off && pass_at(pass, crate::queue::presented())
}

/// Whether render targets that cannot be the G-buffer are left at once.
pub(super) fn bind() -> bool {
    mode().bind
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_values_and_turns() {
        for off in [None, Some(""), Some("0 "), Some("OFF")] {
            assert_eq!(parse(off), Ok(OFF), "{off:?}");
        }
        assert_eq!(parse(Some("1")), Ok(Mode { pass: Pass::On, bind: true }));
        assert_eq!(parse(Some("pass")), Ok(Mode { pass: Pass::On, bind: false }));
        assert_eq!(parse(Some(" bind")), Ok(Mode { pass: Pass::Off, bind: true }));
        assert_eq!(parse(Some("Alternate")), Ok(Mode { pass: Pass::Alternate, bind: true }));
        assert_eq!(parse(Some(" lean ")), Err("lean"));
        for p in 0..4 * SPELL {
            assert!(!pass_at(Pass::Off, p) && pass_at(Pass::On, p));
            assert_eq!(pass_at(Pass::Alternate, p), (p / SPELL) % 2 == 0, "present {p}");
        }
    }
}
