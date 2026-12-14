//! RT-SHIMMER-2 (`LARP_GATHER_LAYER`, `LARP_AO_LAYER`): the blue-noise layer of the title's final
//! gather and of its bent-cone ambient occlusion, changed on the card.
//!
//! Both programs take the layer of a 128x128x8 blue-noise volume from the three low bits of a frame
//! word (byte [`AT`] of a constant view; for the gather the screen probes' own block): the final
//! gather (2dc364df, 940c2635) moves each pixel's place in the probe grid by it and picks its
//! reservoir with it, the occlusion (117143a2) turns its cones by it. So each pixel has eight values
//! in turn, and what it sees of them depends on where the upscaler's jitter put the pixel in that
//! frame. The jitter has 18 places at quality: the two come back together only every 72 frames, and
//! the difference between them lies at 72 and 36 frames, slower than any history averages. Measured
//! (n36, n39, n23: about half of the noise under the bridge is on multiples of 1/72).
//!
//! - `freeze`: the layer is 0 in every frame (one pattern, still; what the jitter makes of it comes
//!   back every 18 frames).
//! - `cycle2` .. `cycle8`: the layer is the count of frames modulo that many. `cycle6` comes back
//!   with a jitter of 18 places every 18 frames, `cycle8` is the title's own order (with
//!   `LARP_JITTER_CYCLE=8` or `16` it is the jitter that fits the layers instead).
//! - `alternate` (diagnostic, the positive control): [`Layer::spell`] frames of the title's own
//!   layer, then as many of `freeze`, in turn; `alternate-cycleN` the same with `cycleN`. Each turn
//!   is logged. The two programs' spells differ by a factor of two, so with both alternating the
//!   four pairs come in turn.
//!
//! As `crate::frameword`: the change is made on the card in a copy of the view that program alone
//! reads, title memory and every shader stay as they are, and the log says `CHANGED` once a changed
//! word was read back, or `NOTHING CHANGED` when none was. Off, nothing is copied.

use std::sync::OnceLock;

use crate::frameword::{Change, Watch};

/// The byte of the frame word in either program's constant view.
pub(crate) const AT: u32 = 0x28;

/// The layers of the blue-noise volume.
const LAYERS: u32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    /// The count of frames modulo this many (1: one layer).
    Cycle(u32),
    /// The title's own and `Cycle` of this many in turn.
    Alternate(u32),
}

/// `cycleN`'s count, 2 to [`LAYERS`].
fn cycle(text: &str) -> Option<u32> {
    text.strip_prefix("cycle")?
        .parse()
        .ok()
        .filter(|n| (2..=LAYERS).contains(n))
}

/// Unset, blank, `0` and `off` are off; another value is refused (its trimmed text).
fn parse(value: Option<&str>) -> Result<Mode, &str> {
    let v = value.unwrap_or("").trim();
    match v {
        "" | "0" | "off" => Ok(Mode::Off),
        "freeze" => Ok(Mode::Cycle(1)),
        "alternate" => Ok(Mode::Alternate(1)),
        _ => match v.strip_prefix("alternate-") {
            Some(rest) => cycle(rest).map(Mode::Alternate).ok_or(v),
            None => cycle(v).map(Mode::Cycle).ok_or(v),
        },
    }
}

/// The layer word of frame `n` (none: the title's own), each half of an alternation `spell` frames.
fn word_of(mode: Mode, spell: u32, n: u32) -> Option<u32> {
    match mode {
        Mode::Off => None,
        Mode::Cycle(of) => Some(n % of),
        Mode::Alternate(_) if (n / spell).is_multiple_of(2) => None,
        Mode::Alternate(of) => Some(n % of),
    }
}

/// One program's switch.
pub(crate) struct Layer {
    switch: &'static str,
    what: &'static str,
    /// Frames of each half of `alternate`.
    spell: u32,
    mode: OnceLock<Mode>,
    pub(crate) watch: Watch,
}

/// The final gather's (2dc364df, 940c2635).
pub(crate) static GATHER: Layer = Layer::new(
    "LARP_GATHER_LAYER",
    "the final gather",
    crate::frameword::SPELL,
);

/// The bent-cone ambient occlusion's (117143a2).
pub(crate) static AO: Layer = Layer::new(
    "LARP_AO_LAYER",
    "the bent-cone ambient occlusion",
    2 * crate::frameword::SPELL,
);

impl Layer {
    const fn new(switch: &'static str, what: &'static str, spell: u32) -> Layer {
        Layer {
            switch,
            what,
            spell,
            mode: OnceLock::new(),
            watch: Watch::new(switch, what),
        }
    }

    fn mode(&self) -> Mode {
        *self.mode.get_or_init(|| {
            let value = std::env::var(self.switch).ok();
            parse(value.as_deref()).unwrap_or_else(|v| {
                tracing::warn!(
                    "{}=\"{v}\" is none of freeze, cycle2 to cycle8, alternate and alternate-cycle2 to -cycle8: the \
                     noise layer of {} stays the title's",
                    self.switch,
                    self.what
                );
                Mode::Off
            })
        })
    }

    /// Whether the switch is on (read once).
    pub(crate) fn on(&self) -> bool {
        self.mode() != Mode::Off
    }

    /// What the program's bind of frame `n` (at `present`) is to find changed.
    pub(crate) fn change(&self, n: u32, present: u64) -> Option<Change> {
        if !self.on() {
            return None;
        }
        self.watch.bound(present);
        word_of(self.mode(), self.spell, n).map(|w| Change::whole(AT, w))
    }

    /// The first bind of frame `n`: a turn of an alternation is logged.
    fn frame(&self, n: u32, present: u64) {
        if let Mode::Alternate(of) = self.mode()
            && n.is_multiple_of(self.spell)
        {
            let (switch, what) = (self.switch, self.what);
            match word_of(Mode::Alternate(of), self.spell, n) {
                None => tracing::info!(
                    "{switch}: from frame {n} (present {present}) the noise layer of {what} is the title's"
                ),
                Some(_) if of == 1 => {
                    tracing::info!(
                        "{switch}: from frame {n} (present {present}) the noise layer of {what} is frozen at 0"
                    );
                }
                Some(_) => {
                    tracing::info!(
                        "{switch}: from frame {n} (present {present}) the noise layer of {what} is a cycle of {of}"
                    );
                }
            }
        }
    }
}

/// Whether either switch is on.
pub(crate) fn on() -> bool {
    GATHER.on() || AO.on()
}

/// The first bind of frame `n` (`crate::frameword::frame`): the turns are logged.
pub(crate) fn frame(n: u32, present: u64) {
    GATHER.frame(n, present);
    AO.frame(n, present);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_values() {
        for off in [None, Some(""), Some(" 0 "), Some("off")] {
            assert_eq!(parse(off), Ok(Mode::Off));
        }
        assert_eq!(parse(Some(" freeze ")), Ok(Mode::Cycle(1)));
        assert_eq!(parse(Some("cycle6")), Ok(Mode::Cycle(6)));
        assert_eq!(parse(Some("cycle8")), Ok(Mode::Cycle(8)));
        assert_eq!(parse(Some("alternate")), Ok(Mode::Alternate(1)));
        assert_eq!(parse(Some("alternate-cycle6")), Ok(Mode::Alternate(6)));
        for refused in [
            "1",
            "cycle1",
            "cycle9",
            "cycle",
            "alternate-",
            "alternate-freeze",
            "alternate-cycle16",
        ] {
            assert_eq!(parse(Some(refused)), Err(refused));
        }
    }

    /// Off, nothing is ever changed (the test process has the switches unset).
    #[test]
    fn off_changes_nothing() {
        assert!((0..2000).all(|n| word_of(Mode::Off, 128, n).is_none()));
        for layer in [&GATHER, &AO] {
            if std::env::var_os(layer.switch).is_none() {
                assert!(
                    !layer.on() && (0..100).all(|n| layer.change(n, 1).is_none()),
                    "{}",
                    layer.switch
                );
            }
        }
    }

    /// Every word is a layer of the volume, a cycle comes back after its count and no sooner, and
    /// the halves of an alternation are the title's own and the cycle.
    #[test]
    fn the_layers_freeze_cycle_and_take_turns() {
        assert!((0..300).all(|n| word_of(Mode::Cycle(1), 128, n) == Some(0)));
        for of in 2..=LAYERS {
            let words: Vec<u32> = (0..144)
                .map(|n| word_of(Mode::Cycle(of), 128, n).unwrap())
                .collect();
            assert!(words.iter().all(|&w| w < LAYERS));
            let repeats = |p: usize| words.iter().zip(&words[p..]).all(|(a, b)| a == b);
            assert!(
                repeats(of as usize) && (1..of as usize).all(|p| !repeats(p)),
                "cycle{of}"
            );
        }
        for (mode, spell) in [(Mode::Alternate(1), 128), (Mode::Alternate(6), 256)] {
            for n in 0..4 * spell {
                let own = (n / spell) % 2 == 0;
                assert_eq!(word_of(mode, spell, n).is_none(), own, "{mode:?} frame {n}");
            }
        }
    }

    /// Why the layer matters with a jitter of 18 places: the pair (layer, jitter place) of a frame
    /// comes back every 72 frames with the title's eight layers, every 18 with six or with one, and
    /// every 16 or 8 with eight layers and a jitter of 16 or 8 places.
    #[test]
    fn layer_and_jitter_come_back_together() {
        let back = |layers: u32, places: u32| {
            (1..=1024)
                .find(|&p| {
                    (0..2048u32)
                        .all(|n| n % layers == (n + p) % layers && n % places == (n + p) % places)
                })
                .unwrap()
        };
        assert_eq!(back(8, 18), 72);
        assert_eq!(back(6, 18), 18);
        assert_eq!(back(1, 18), 18);
        assert_eq!(back(8, 16), 16);
        assert_eq!(back(8, 8), 8);
        assert_eq!(back(32, 18), 288);
    }

    /// With both programs alternating, each of the four pairs has its own frames.
    #[test]
    fn the_four_pairs_come_in_turn() {
        assert_eq!(AO.spell, 2 * GATHER.spell);
        let pair = |n: u32| {
            (
                word_of(Mode::Alternate(1), GATHER.spell, n).is_some(),
                word_of(Mode::Alternate(1), AO.spell, n).is_some(),
            )
        };
        let pairs: Vec<_> = (0..4).map(|i| pair(i * GATHER.spell)).collect();
        assert_eq!(
            pairs,
            [(false, false), (true, false), (false, true), (true, true)]
        );
    }

    /// The gather's ports use the frame word for the noise layer alone, so a whole word of 0 to 7 is
    /// all they can tell from the title's.
    #[test]
    fn the_gathers_read_the_layer_alone() {
        for hlsl in [
            include_str!("../../../shaders/native/2dc364df5d3278b8.compute.hlsl"),
            include_str!("../../../shaders/native/940c2635dc1312f4.compute.hlsl"),
        ] {
            assert_eq!(
                hlsl.matches("frameIndex").count(),
                2,
                "read once, used once"
            );
            assert!(hlsl.contains("const uint frameIndex = cbMain32zw.x;"));
            assert!(hlsl.contains("((frameIndex << 14u) & 114688u)"));
        }
        assert_eq!(114688, (LAYERS - 1) << 14);
        assert_eq!(
            AT,
            crate::frameword::AT,
            "the gather reads the screen probes' block"
        );
    }
}
