//! RT-CYCLE (`LARP_PROBE_FRAME_WORD`): the frame word of the title's screen-probe programs, changed
//! on the card.
//!
//! ActivateProbes (b538852f), ActivateRays (39f0e9ae) and EvaluateRayRequests (cb6adcc6) hash one
//! dword of a constant view (byte [`AT`], its low 24 bits for the rays) into each probe's pixel and
//! its rays. If it comes back every 32 frames, so do the probes and rays.
//!
//! Title memory's bytes at the word's address need not be what the shaders read
//! (`crate::probewords`), so the change needs no knowledge of its value: those three programs read
//! a copy of the view the card took where the list stands, over which the list puts [`Change`]. No
//! other program sees it, and title memory is not written.
//!
//! - `long`: bytes 1 and 2 are the count of frames. The low byte stays the title's, so what it uses
//!   of the low bits (the probe grid's shift, bits 0 and 1) is as it was, and the 24 bits hashed do
//!   not come back within 65,536 frames, whatever the title's word does.
//! - `scramble`: the same bytes, a hash of the count.
//! - `cycle4`, `cycle8`, `cycle16`: the whole word is the count of frames modulo that many. The
//!   resolve's history of 16 frames (`crate::probehistory`) holds such an order whole, so it comes to
//!   rest, and it still has each of the four grid shifts as often. (A frozen word rests too, but on
//!   one place of each probe: the light of one sample, seen 5 % darker.)
//! - `alternate-cycle8` (diagnostic): [`SPELL`] frames of the title's own word, then as many of
//!   `cycle8`, in turn; each turn is logged.
//! - `freeze` (diagnostic): the whole word is 0 in every frame.
//! - `alternate` (diagnostic, the positive control): [`SPELL`] frames of `freeze`, then as many with
//!   a random whole word in each frame, and so on. The two differ from each other whatever the
//!   title's word does: the picture's frame-to-frame change must step at each turn (said in the log)
//!   if the path reaches the shaders and the word matters to the picture.
//!
//! What the shaders find is read back until a change is seen there ([`landed`]), which the log says
//! once; that none was seen within [`WAIT`] presents, or that no such program was bound at all, is
//! said too. Off, nothing is copied and every list is built as before. No shader changes.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, Once, OnceLock};

/// The switch's name.
pub(crate) const SWITCH: &str = "LARP_PROBE_FRAME_WORD";

/// The byte of the frame word in the constant view.
pub(crate) const AT: u32 = 0x28;

/// Frames of each half of `alternate`.
pub(crate) const SPELL: u32 = 128;

/// Presents within which a change must be seen.
const WAIT: u64 = 600;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    Long,
    Scramble,
    /// The count of frames modulo this many.
    Cycle(u32),
    Freeze,
    Alternate,
    AlternateCycle(u32),
}

/// Blank, `0` and `off` are off; another value is refused (its trimmed text).
/// Unset is `cycle8`, the code's default since 21 Dec (proven in the n98-watch set).
fn parse(value: Option<&str>) -> Result<Mode, &str> {
    match value.unwrap_or("cycle8").trim() {
        "" | "0" | "off" => Ok(Mode::Off),
        "long" => Ok(Mode::Long),
        "scramble" => Ok(Mode::Scramble),
        "cycle4" => Ok(Mode::Cycle(4)),
        "cycle8" => Ok(Mode::Cycle(8)),
        "cycle16" => Ok(Mode::Cycle(16)),
        "alternate-cycle8" => Ok(Mode::AlternateCycle(8)),
        "freeze" => Ok(Mode::Freeze),
        "alternate" => Ok(Mode::Alternate),
        other => Err(other),
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var(SWITCH).ok();
        parse(value.as_deref()).unwrap_or_else(|v| {
            tracing::warn!(
                "{SWITCH}=\"{v}\" is none of long, scramble, cycle4, cycle8, cycle16, freeze, alternate and \
                 alternate-cycle8: the frame word stays the title's"
            );
            Mode::Off
        })
    })
}

/// Whether the switch is on (read once).
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// Bytes put over the constants: `len` of `bytes` from byte `at` of the view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Change {
    pub(crate) at: u32,
    bytes: [u8; 4],
    len: usize,
}

impl Change {
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }

    /// The dword at byte `at` made `v`.
    pub(crate) fn whole(at: u32, v: u32) -> Change {
        Change { at, bytes: v.to_le_bytes(), len: 4 }
    }

    /// The byte of the dword the change is in.
    pub(crate) fn word(&self) -> u32 {
        self.at & !3
    }

    /// The word `before` with the change made.
    fn of(&self, before: u32) -> u32 {
        let mut w = before.to_le_bytes();
        let from = (self.at - self.word()) as usize;
        w[from..from + self.len].copy_from_slice(self.bytes());
        u32::from_le_bytes(w)
    }
}

/// A well-mixed word of `x` (the finalizer of MurmurHash3).
fn mixed(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 13;
    x = x.wrapping_mul(0xc2b2_ae35);
    x ^ (x >> 16)
}

/// The change of frame `n`.
fn change_of(mode: Mode, n: u32) -> Option<Change> {
    let high = |v: u32| Change { at: AT + 1, bytes: [v as u8, (v >> 8) as u8, 0, 0], len: 2 };
    let whole = |v: u32| Change::whole(AT, v);
    match mode {
        Mode::Off => None,
        Mode::Long => Some(high(n)),
        Mode::Scramble => Some(high(mixed(n.wrapping_add(1)))),
        Mode::Cycle(of) => Some(whole(n % of)),
        Mode::AlternateCycle(_) if (n / SPELL).is_multiple_of(2) => None,
        Mode::AlternateCycle(of) => Some(whole(n % of)),
        Mode::Freeze => Some(whole(0)),
        Mode::Alternate if (n / SPELL).is_multiple_of(2) => Some(whole(0)),
        Mode::Alternate => Some(whole(mixed(n.wrapping_add(1)))),
    }
}

/// Frames so far: binds of ActivateProbes, the first of the three programs in a frame.
static FRAMES: AtomicU32 = AtomicU32::new(0);

/// The frame of a bind; `first`: of ActivateProbes, which begins one (and has the turns logged).
pub(crate) fn frame(first: bool, present: u64) -> u32 {
    if !first {
        return FRAMES.load(Relaxed);
    }
    let n = FRAMES.fetch_add(1, Relaxed).wrapping_add(1);
    if n.is_multiple_of(SPELL) {
        let odd = !(n / SPELL).is_multiple_of(2);
        let what = match mode() {
            Mode::Alternate => Some(if odd { "random in each frame" } else { "frozen at 0" }),
            Mode::AlternateCycle(_) => Some(if odd { "a cycle of 8" } else { "the title's" }),
            _ => None,
        };
        if let Some(what) = what {
            tracing::info!("{SWITCH}: from frame {n} (present {present}) the screen probes' frame word is {what}");
        }
    }
    crate::probehistory::frame(n, present);
    crate::noiselayer::frame(n, present);
    n
}

pub(crate) static WATCH: Watch = Watch::new(SWITCH, "the three screen-probe programs");

/// What a bind of one of the three programs is to find changed in frame `n`.
pub(crate) fn change(n: u32, present: u64) -> Option<Change> {
    if !on() {
        return None;
    }
    WATCH.bound(present);
    change_of(mode(), n)
}

/// What a read back says of a change.
#[derive(Debug, PartialEq, Eq)]
enum Seen {
    /// The shader's copy has the word changed.
    Changed,
    /// The change was made, and the title's word was the same already.
    Same,
    /// The shader's copy has not what was put there.
    Lost,
}

fn seen(before: u32, after: u32, change: &Change) -> Seen {
    match (after == change.of(before), after == before) {
        (false, _) => Seen::Lost,
        (true, true) => Seen::Same,
        (true, false) => Seen::Changed,
    }
}

/// Whether a switch that changes constants on the card did so, for the log: one line when a changed
/// copy was first given to a shader, another when none was within [`WAIT`] presents, so that no run
/// passes silently in which the switch did nothing.
pub(crate) struct Watch {
    switch: &'static str,
    programs: &'static str,
    /// The present of the first look, and of the programs' first bind ([`NEVER`]: none yet).
    start: AtomicU64,
    bound: AtomicU64,
    /// Whether a bind's list named a changed copy for its shader.
    placed: AtomicBool,
    /// Whether a changed word was read back.
    confirmed: AtomicBool,
    /// The (target, present) a change was last read back of.
    asked: Mutex<[u64; 8]>,
    said: [Once; 4],
}

const NEVER: u64 = u64::MAX;

impl Watch {
    pub(crate) const fn new(switch: &'static str, programs: &'static str) -> Watch {
        Watch {
            switch,
            programs,
            start: AtomicU64::new(NEVER),
            bound: AtomicU64::new(NEVER),
            placed: AtomicBool::new(false),
            confirmed: AtomicBool::new(false),
            asked: Mutex::new([NEVER; 8]),
            said: [const { Once::new() }; 4],
        }
    }

    /// One of the programs is bound at `present`.
    pub(crate) fn bound(&self, present: u64) {
        let _ = self.bound.compare_exchange(NEVER, present, Relaxed, Relaxed);
    }

    /// A bind's list names the changed copy (`done`), or could not: its shader reads the title's view.
    pub(crate) fn placed(&self, done: bool) {
        if done {
            self.placed.store(true, Relaxed);
        } else {
            self.said[0].call_once(|| {
                tracing::error!("{}: a bind had no place for the changed copy: its shader reads the title's", self.switch);
            });
        }
    }

    /// Whether a change of program `target` at `present` is to be read back: until one was seen,
    /// once a present and program.
    pub(crate) fn unconfirmed(&self, target: usize, present: u64) -> bool {
        if self.confirmed.load(Relaxed) {
            return false;
        }
        let mut asked = self.asked.lock().unwrap_or_else(|e| e.into_inner());
        let Some(last) = asked.get_mut(target) else { return false };
        std::mem::replace(last, present) != present
    }

    /// A bind of program `name` at `present` had `before` on the card, and the copy its list names
    /// for the shader has `after`. (Not seen while no list named a copy: [`Watch::placed`].)
    pub(crate) fn landed(&self, name: &str, present: u64, before: u32, after: u32, change: &Change) {
        let (switch, at) = (self.switch, change.word());
        match seen(before, after, change) {
            Seen::Changed => {
                if self.placed.load(Relaxed) && !self.confirmed.swap(true, Relaxed) {
                    tracing::info!(
                        "{switch}: CHANGED, read back from the card: at present {present} {name} had {before:#010x} ({}) \
                         at +{at:#x}, and the copy its shader is given has {after:#010x} ({})",
                        f32::from_bits(before),
                        f32::from_bits(after)
                    );
                }
            }
            Seen::Same => {}
            Seen::Lost => self.said[1].call_once(|| {
                tracing::error!(
                    "{switch}: at present {present} {name} had {before:#010x} at +{at:#x}, {:#010x} was to be there, and \
                     the copy its shader is given has {after:#010x}",
                    change.of(before)
                );
            }),
        }
    }

    /// Once a present, with the switch on: says, once each, that no program was bound yet and that
    /// nothing was changed.
    pub(crate) fn tick(&self, present: u64) {
        let (switch, programs) = (self.switch, self.programs);
        let _ = self.start.compare_exchange(NEVER, present, Relaxed, Relaxed);
        match missed(self.start.load(Relaxed), self.bound.load(Relaxed), self.confirmed.load(Relaxed), present) {
            Missed::Nothing => {}
            Missed::NoProgram => self.said[2].call_once(|| {
                tracing::warn!(
                    "{switch}: {programs}: not bound in {WAIT} presents (a menu or a load has none): nothing is changed yet"
                );
            }),
            Missed::NoChange => self.said[3].call_once(|| {
                tracing::error!(
                    "{switch}: NOTHING CHANGED: in {WAIT} presents since the first bind of {programs} no changed word was \
                     read back from the card: this run does not test the switch"
                );
            }),
        }
    }
}

/// What a switch is to be said to have missed at `present`, since the first look at `start`.
#[derive(Debug, PartialEq, Eq)]
enum Missed {
    Nothing,
    NoProgram,
    NoChange,
}

fn missed(start: u64, bound: u64, confirmed: bool, present: u64) -> Missed {
    if confirmed {
        return Missed::Nothing;
    }
    match bound {
        NEVER if present.saturating_sub(start) >= WAIT => Missed::NoProgram,
        NEVER => Missed::Nothing,
        bound if present.saturating_sub(bound) >= WAIT => Missed::NoChange,
        _ => Missed::Nothing,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_values() {
        assert_eq!(parse(None), Ok(Mode::Cycle(8)), "unset: the default since 21 Dec");
        for off in [Some(""), Some(" 0 "), Some("off")] {
            assert_eq!(parse(off), Ok(Mode::Off));
        }
        assert_eq!(parse(Some(" long ")), Ok(Mode::Long));
        assert_eq!(parse(Some("scramble")), Ok(Mode::Scramble));
        assert_eq!(parse(Some("freeze")), Ok(Mode::Freeze));
        assert_eq!(parse(Some("alternate")), Ok(Mode::Alternate));
        assert_eq!(parse(Some("cycle8")), Ok(Mode::Cycle(8)));
        assert_eq!(parse(Some("alternate-cycle8")), Ok(Mode::AlternateCycle(8)));
        assert_eq!(parse(Some("cycle5")), Err("cycle5"));
        assert_eq!(parse(Some("1")), Err("1"));
    }

    /// Off, nothing is ever changed; unset (the test process) is on, `cycle8`.
    #[test]
    fn off_changes_nothing() {
        assert!((0..1000).all(|n| change_of(Mode::Off, n).is_none()));
        if std::env::var_os(SWITCH).is_none() {
            assert!(on());
        }
    }

    /// The low 24 bits the shaders find in `frames` frames, the title's word being `title(frame)`.
    fn found(mode: Mode, frames: u32, title: impl Fn(u32) -> u32) -> Vec<u32> {
        (0..frames).map(|n| change_of(mode, n).map_or(title(n), |c| c.of(title(n))) & 0xff_ffff).collect()
    }

    /// Whether the sequence comes back after `period` frames, all along.
    fn repeats(words: &[u32], period: usize) -> bool {
        words.iter().zip(&words[period..]).all(|(a, b)| a == b)
    }

    /// Whatever the title's word does (32 values, one value, a free count), it does not come back.
    #[test]
    fn the_cycle_is_gone_and_the_low_byte_stays() {
        let titles: [fn(u32) -> u32; 3] = [|n| n % 32, |_| 896, |n| n + 896];
        // Negative control: the title's own cycle is seen by this test.
        assert!(repeats(&found(Mode::Off, 2048, titles[0]), 32));
        for title in titles {
            for mode in [Mode::Long, Mode::Scramble] {
                let words = found(mode, 2048, title);
                for period in 1..1024 {
                    assert!(!repeats(&words, period), "{mode:?} repeats at {period}");
                }
                assert!(words.iter().enumerate().all(|(n, w)| w & 0xff == title(n as u32) & 0xff));
            }
        }
    }

    /// The controls: frozen is one word whatever the title does; the two halves of `alternate` are
    /// one word and as many as frames.
    #[test]
    fn the_controls_freeze_and_vary() {
        assert!(found(Mode::Freeze, 300, |n| n).iter().all(|&w| w == 0));
        let words = found(Mode::Alternate, 4 * SPELL, |n| n % 32);
        for (i, half) in words.chunks(SPELL as usize).enumerate() {
            let mut kinds = half.to_vec();
            kinds.sort_unstable();
            kinds.dedup();
            assert_eq!(kinds.len(), if i % 2 == 0 { 1 } else { SPELL as usize }, "half {i}");
        }
    }

    /// A short order comes back after that many frames and no sooner, and has every grid shift (the
    /// word's two low bits) as often; alternating, it takes turns with the title's own.
    #[test]
    fn a_short_order_has_every_shift() {
        for (of, name) in [(4, "cycle4"), (8, "cycle8"), (16, "cycle16")] {
            let words = found(parse(Some(name)).unwrap(), 256, |n| n % 32);
            assert!(repeats(&words, of) && (1..of).all(|p| !repeats(&words, p)), "{name}");
            for shift in 0..4 {
                assert_eq!(words[..of].iter().filter(|&&w| w & 3 == shift).count(), of / 4);
            }
        }
        let words = found(Mode::AlternateCycle(8), 2 * SPELL, |n| n % 32);
        let (own, short) = words.split_at(SPELL as usize);
        assert!(repeats(own, 32) && !repeats(own, 8) && repeats(short, 8));
    }

    /// The read back tells a change from none and from one that did not arrive (planted).
    #[test]
    fn a_change_is_seen_only_where_it_is() {
        let c = change_of(Mode::Long, 0x1234).unwrap();
        assert_eq!((c.at, c.bytes()), (AT + 1, &[0x34, 0x12][..]));
        assert_eq!(c.of(0xaa00_00bb), 0xaa12_34bb);
        assert_eq!(seen(0xaa00_00bb, 0xaa12_34bb, &c), Seen::Changed);
        assert_eq!(seen(0xaa12_34bb, 0xaa12_34bb, &c), Seen::Same);
        assert_eq!(seen(0xaa00_00bb, 0xaa00_00bb, &c), Seen::Lost);
    }

    /// A run in which the switch does nothing says so.
    #[test]
    fn silence_is_said() {
        assert_eq!(missed(100, NEVER, false, 100 + WAIT - 1), Missed::Nothing);
        assert_eq!(missed(100, NEVER, false, 100 + WAIT), Missed::NoProgram);
        assert_eq!(missed(100, 5000, false, 5000 + WAIT - 1), Missed::Nothing);
        assert_eq!(missed(100, 5000, false, 5000 + WAIT), Missed::NoChange);
        assert_eq!(missed(100, 5000, true, 50_000), Missed::Nothing);
        // A change read back counts only where a list named the copy.
        let w = Watch::new("a switch", "a program");
        let c = Change::whole(AT, 7);
        w.landed("a program", 1, 5, 7, &c);
        assert!(w.unconfirmed(0, 1), "no list named it");
        w.placed(true);
        w.landed("a program", 2, 7, 7, &c);
        assert!(w.unconfirmed(0, 2) && !w.unconfirmed(0, 2), "it was 7 before");
        w.landed("a program", 3, 5, 7, &c);
        assert!(!w.unconfirmed(0, 3));
    }
}
