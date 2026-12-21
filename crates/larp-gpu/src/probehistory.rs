//! RT-CYCLE (`LARP_PROBE_HISTORY`): the screen probes' temporal resolve keeps more of its history on
//! sheltered surfaces.
//!
//! CS_ScreenProbes_TemporalResolve (34fb51b8) blends each frame's indirect light into a history of
//! up to 16 frames. Where the float at byte [`AT`] of its constants (the weight of the bent cones'
//! occlusion) is above 0, it first multiplies the history's length by three terms:
//!
//! - the tile term: the fourth power of a texture of 8 x 8 pixel tiles. It is no occlusion but a
//!   confidence: CS_ScreenSpaceBentConesCheckerboard (117143a2) compares each pixel's stored
//!   visibility of the last frame (two bits) with the range of this frame's cones about it, and
//!   CS_ScreenSpaceBentCones_DisocclusionDilate (3811b073) spreads the low tiles over their
//!   neighbours twice and, the last time, gives `1 + w (c^2 - 1)`, `w` the float at [`TILES_AT`];
//! - the pixel term: the same comparison for the pixel alone, 1 up to a change of 0.3, 0 from 0.7;
//! - the slope: `1 + s (visibility - 1)`, `s` the float at [`SLOPE_AT`]: sheltered pixels keep less,
//!   whether anything changed or not.
//!
//! The responsiveness of the probes (their own test of changed light, the low bits of the final
//! gather's metadata), depth, normal, material, motion and the frame count weigh it besides, and no
//! mode here touches those.
//!
//! - `full`: the float at [`AT`] is 0 for the resolve, its own way to leave the three terms out.
//! - `floor` / `floor:<n>`: the tile term and the slope together never leave less than `n` of 16
//!   frames (8 unless said); the pixel term stays whole, so a pixel whose own visibility changed
//!   starts anew as in the title. Two constants, each in one program's copy ([`floor`]).
//! - Diagnostics, each turn logged: `alternate`, [`SPELL`] frames as the title has it, then as many
//!   of `full`; `turns`, as many each of the title's, `floor` and `full`.
//!
//! As `crate::frameword`, the change is made on the card in a copy of the view this program alone
//! reads: title memory and every shader stay as they are. Light is only averaged over more frames,
//! none is taken out.

use std::sync::OnceLock;

use crate::frameword::{Change, Watch};

/// The switch's name.
pub(crate) const SWITCH: &str = "LARP_PROBE_HISTORY";

/// The byte of the float that has the resolve weigh its history by the three terms.
pub(crate) const AT: u32 = 0xdc;

/// The byte of the resolve's slope of the history over the visibility.
pub(crate) const SLOPE_AT: u32 = 0x208;

/// The slope the title has there (read back in every frame of a run).
const TITLE_SLOPE: f32 = 0.5;

/// The byte of the tile pass's `w`: no tile it gives is below `1 - w`.
pub(crate) const TILES_AT: u32 = 0x20c;

/// The frames a full history has.
const WHOLE: u32 = 16;

/// Frames of each turn of the diagnostics: twice `crate::frameword`'s, so that with both switches
/// alternating the four pairs come in turn.
const SPELL: u32 = 2 * crate::frameword::SPELL;

pub(crate) static WATCH: Watch = Watch::new(SWITCH, "the screen probes' temporal resolve");
pub(crate) static TILES_WATCH: Watch = Watch::new(SWITCH, "the bent cones' tile pass");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    Full,
    Floor(u32),
    Alternate,
    Turns,
}

/// The program whose constants are changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    Resolve,
    Tiles,
}

/// Unset is `full`, the code's default since 21 Dec (proven in the n98-watch set).
fn parse(value: Option<&str>) -> Result<Mode, &str> {
    let value = value.unwrap_or("full").trim();
    match value {
        "" | "0" | "off" => Ok(Mode::Off),
        "full" => Ok(Mode::Full),
        "floor" => Ok(Mode::Floor(8)),
        "alternate" => Ok(Mode::Alternate),
        "turns" => Ok(Mode::Turns),
        _ => value
            .strip_prefix("floor:")
            .and_then(|n| n.parse().ok())
            .filter(|n| (1..=WHOLE).contains(n))
            .map(Mode::Floor)
            .ok_or(value),
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var(SWITCH).ok();
        parse(value.as_deref()).unwrap_or_else(|v| {
            tracing::warn!("{SWITCH}=\"{v}\" is none of full, floor, floor:1 to floor:16, alternate, turns: the history stays the title's");
            Mode::Off
        })
    })
}

/// Whether the switch is on (read once).
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// What frame `n` has: off (the title's), full or a floor.
fn turn(mode: Mode, n: u32) -> Mode {
    match mode {
        Mode::Alternate => [Mode::Off, Mode::Full][(n / SPELL % 2) as usize],
        Mode::Turns => [Mode::Off, Mode::Floor(8), Mode::Full][(n / SPELL % 3) as usize],
        steady => steady,
    }
}

/// The resolve's slope and the tile pass's `w` with which `(1 - slope) (1 - w)^4`, the least the two
/// terms leave, is `n` of [`WHOLE`] frames. Each takes the same share; the slope never more than the
/// title's.
fn floor(n: u32) -> (f32, f32) {
    let least = n as f32 / WHOLE as f32;
    let slope = (1.0 - least.sqrt()).min(TITLE_SLOPE);
    (slope, (1.0 - (least / (1.0 - slope)).powf(0.25)).max(0.0))
}

/// The float of `part` that frame `n` has changed: its byte and value.
fn value(mode: Mode, part: Part, n: u32) -> Option<(u32, f32)> {
    match (turn(mode, n), part) {
        (Mode::Full, Part::Resolve) => Some((AT, 0.0)),
        (Mode::Floor(k), Part::Resolve) => Some((SLOPE_AT, floor(k).0)),
        (Mode::Floor(k), Part::Tiles) => Some((TILES_AT, floor(k).1)),
        _ => None,
    }
}

/// Whether `mode` ever changes the tile pass's constants.
fn changes_tiles(mode: Mode) -> bool {
    matches!(mode, Mode::Floor(_) | Mode::Turns)
}

/// What the bind of `part` of frame `n` (at `present`) is to find changed.
pub(crate) fn change(part: Part, n: u32, present: u64) -> Option<Change> {
    if !on() {
        return None;
    }
    match part {
        Part::Resolve => WATCH.bound(present),
        Part::Tiles if changes_tiles(mode()) => TILES_WATCH.bound(present),
        Part::Tiles => {}
    }
    value(mode(), part, n).map(|(at, v)| Change::whole(at, v.to_bits()))
}

/// Once a present, with the switch on: what was not changed is said.
pub(crate) fn tick(present: u64) {
    WATCH.tick(present);
    if changes_tiles(mode()) {
        TILES_WATCH.tick(present);
    }
}

/// The first bind of frame `n`: a turn of a diagnostic is logged.
pub(crate) fn frame(n: u32, present: u64) {
    if matches!(mode(), Mode::Alternate | Mode::Turns) && n.is_multiple_of(SPELL) {
        let what = match turn(mode(), n) {
            Mode::Full => "the whole history".to_owned(),
            Mode::Floor(k) => format!("a history of no less than {k} frames where sheltered"),
            _ => "the title's history".to_owned(),
        };
        tracing::info!("{SWITCH}: from frame {n} (present {present}) the screen probes' resolve has {what}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_values() {
        assert_eq!(parse(None), Ok(Mode::Full), "unset: the default since 21 Dec");
        for off in [Some(""), Some("0"), Some(" off ")] {
            assert_eq!(parse(off), Ok(Mode::Off));
        }
        assert_eq!(parse(Some(" full ")), Ok(Mode::Full));
        assert_eq!(parse(Some("alternate")), Ok(Mode::Alternate));
        assert_eq!(parse(Some("turns")), Ok(Mode::Turns));
        assert_eq!(parse(Some("floor")), Ok(Mode::Floor(8)));
        assert_eq!(parse(Some("floor:12")), Ok(Mode::Floor(12)));
        for bad in ["1", "floor:0", "floor:17", "floor:", "floor:x"] {
            assert_eq!(parse(Some(bad)), Err(bad));
        }
    }

    #[test]
    fn off_changes_nothing() {
        for part in [Part::Resolve, Part::Tiles] {
            assert!((0..2000).all(|n| value(Mode::Off, part, n).is_none()));
            if std::env::var_os(SWITCH).is_none() {
                assert!(on(), "unset: `full`, the default since 21 Dec");
            }
        }
        // `full` is as it was: one float of the resolve, none of the tile pass.
        assert!((0..2000).all(|n| value(Mode::Full, Part::Resolve, n) == Some((0xdc, 0.0))));
        assert!((0..2000).all(|n| value(Mode::Full, Part::Tiles, n).is_none() && value(Mode::Alternate, Part::Tiles, n).is_none()));
        assert!(!changes_tiles(Mode::Full) && !changes_tiles(Mode::Alternate));
    }

    /// The least that a floor's two terms leave is its frames, for a tile of no confidence at all and
    /// a pixel of no visibility; the title's constants leave none (the negative control).
    #[test]
    fn a_floor_leaves_its_frames() {
        // The resolve's and the tile pass's arithmetic.
        let frames = |slope: f32, w: f32, tile: f32, visibility: f32| {
            let given = 1.0 + w * (tile * tile - 1.0);
            16.0 * given.powi(4) * (1.0 + slope * (visibility - 1.0))
        };
        for n in 1..=16 {
            let (slope, w) = floor(n);
            assert!((0.0..=TITLE_SLOPE).contains(&slope) && (0.0..1.0).contains(&w), "{n}: {slope} {w}");
            let least = frames(slope, w, 0.0, 0.0);
            assert!((least - n as f32).abs() < 0.01, "{n}: {least}");
            assert!((frames(slope, w, 1.0, 1.0) - 16.0).abs() < 1e-3, "an open, still pixel keeps all 16");
        }
        assert!(frames(TITLE_SLOPE, 1.0, 0.0, 0.0) == 0.0);
        assert!(frames(TITLE_SLOPE, 1.0, 0.7, 1.0) < 1.0, "a tile of 0.7 leaves less than a frame");
    }

    /// `turns` has the three in turn, and each changes what it says.
    #[test]
    fn turns_come_in_turn() {
        let at = |n: u32, part| value(Mode::Turns, part, n * SPELL).map(|v| v.0);
        assert_eq!([0, 1, 2, 3].map(|n| at(n, Part::Resolve)), [None, Some(SLOPE_AT), Some(AT), None]);
        assert_eq!([0, 1, 2, 3].map(|n| at(n, Part::Tiles)), [None, Some(TILES_AT), None, None]);
        assert!(changes_tiles(Mode::Turns));
        assert!((0..SPELL).all(|n| turn(Mode::Turns, n) == Mode::Off && turn(Mode::Turns, SPELL + n) == Mode::Floor(8)));
    }

    /// The port of the resolve reads the float here, and takes the two terms only above 0.
    #[test]
    fn the_resolve_reads_the_float_here() {
        let hlsl = include_str!("../../../shaders/native/34fb51b8a0312e82.compute.hlsl");
        assert!(hlsl.contains(&format!("useRoughDisocc = asfloat(cbMain.Load(min(cbMainBase + {AT}u, RAW_MAX_OFFSET)));")));
        assert_eq!(hlsl.matches("useRoughDisocc").count(), 2, "read once, used once");
        assert!(hlsl.contains("(useRoughDisocc > 0.0f)"));
        assert!(!(f32::from_bits(0f32.to_bits()) > 0.0));
        // The slope: the third float from +512, used once; the fourth, the tile pass's, is not read here.
        assert!(hlsl.contains("cbMain512 = asfloat(cbMain.Load3(min(cbMainBase + 512u, RAW_MAX_OFFSET)));"));
        assert_eq!((512 + 8, 512 + 12), (SLOPE_AT, TILES_AT));
        assert!(hlsl.contains("float roughMod = mad(cbMain512.z, rough3 - 1.0f, 1.0f);"));
        assert_eq!(hlsl.matches("cbMain512.z").count(), 1);
    }

    /// With both switches alternating, each of the four pairs has its own frames.
    #[test]
    fn the_four_pairs_come_in_turn() {
        let half = crate::frameword::SPELL;
        let pair = |n: u32| ((n / half) % 2, turn(Mode::Alternate, n) == Mode::Full);
        let pairs: Vec<_> = (0..4).map(|i| pair(i * half)).collect();
        assert_eq!(pairs, [(0, false), (1, false), (0, true), (1, true)]);
        assert!((0..4 * half).all(|n| pair(n) == pairs[(n / half) as usize]));
    }

    /// Why a history of a few frames shimmers and one of 16 does not: a light that comes back every
    /// 32 frames, or every 8, through the resolve's blend (1 of `keep` frames each time).
    #[test]
    fn a_whole_history_averages_the_cycle() {
        // The spread left of a cycle of `cycle` unrelated values of spread 1.
        let left = |cycle: usize, keep: f64| {
            let mut total = 0.0;
            for seed in 0..64u64 {
                let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
                let values: Vec<f64> = (0..cycle)
                    .map(|_| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        ((x >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 12f64.sqrt()
                    })
                    .collect();
                let (mut h, mut out) = (0.0, Vec::new());
                for i in 0..64 * cycle {
                    h += (values[i % cycle] - h) / keep;
                    if i >= 63 * cycle {
                        out.push(h);
                    }
                }
                let mean = out.iter().sum::<f64>() / cycle as f64;
                total += out.iter().map(|o| (o - mean).powi(2)).sum::<f64>() / cycle as f64;
            }
            (total / 64.0).sqrt()
        };
        let (short, whole, both) = (left(32, 4.0), left(32, 16.0), left(8, 16.0));
        assert!(whole < 0.45 * short, "{whole} of {short}");
        assert!(both < 0.7 * whole, "{both} of {whole}");
    }
}
