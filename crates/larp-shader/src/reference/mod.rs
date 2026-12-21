//! TRANSLATOR-2, piece 2b: the reference. A console compute program run on the CPU from its
//! machine code: 32 or 64 lanes a wave, EXEC, VCC, SCC, M0, MODE, group memory and memory.
//!
//! It shares [`crate::gfx10`]'s decoder with the translator and nothing else: not the IR, the
//! structurer, the resource tracking or the lowering. So a wrong answer of those shows against
//! it. (A wrong decode would not; `gfx10`'s own tests print every instruction in AMD's syntax.)
//!
//! Rules are AMD's "RDNA 2" Instruction Set Architecture (30 November 2020) and, for the
//! unfused `v_mad_f32`/`v_mac_f32` that guide no longer has, the RDNA 1 guide's "multiply, then
//! add". Where both are silent, [`Run::open`] names what the run met, so that nobody takes
//! such a result for the console's. No console is at hand: this is a model, not a capture.
//!
//! Programs of the graphics stages run too ([`run_from`]): their starting registers and
//! attributes are given, their exports and messages kept ([`stage`]).
//!
//! What it does not know it refuses by name ([`run`] gives an error): tiled, mipped and
//! compressed images ([`image`]), swizzled buffers.

pub mod bvh;
mod formats;
mod image;
mod level {
    // (kept inline: a new file of this crate goes into `aux_sources` in lib.rs, which is in the
    // translator's key; inline in an auxiliary file it changes no kept translation)
//! The level of detail of a sample, bit for bit as gfx1036 finds it (measured with `image_get_lod`,
//! `builds\igpu-oracle\lodm.py`; that the console's chip does the same is not proven).
//!
//! A step is what a coordinate changes by from a quad's first lane to the one right of it, and to the one
//! below. Levels are in 256ths.

/// What a view says of its levels: the first and the last one, and the least level it lets be read, in
/// 256ths, all counted from the image's largest.
pub(super) struct Levels {
    pub first: u32,
    pub last: u32,
    pub least: u32,
}

impl Levels {
    pub fn of(d: &[u32]) -> Levels {
        Levels { first: d[3] >> 12 & 15, last: d[3] >> 16 & 15, least: d[1] >> 8 & 0xfff }
    }
}

/// What a sampler says of levels.
pub(super) struct Pick {
    bias: i32,
    min: i32,
    max: i32,
    /// 0 takes the first level, 1 the nearest one, 2 goes between two.
    mip: u32,
    /// The logarithm of the longest footprint's ratio, `None` without anisotropy.
    ratio: Option<u32>,
}

impl Pick {
    pub fn of(d: &[u32]) -> Pick {
        let long = |shift: u32| d[2] >> shift & 3 >= 2;
        Pick {
            bias: (d[2] << 18) as i32 >> 18,
            min: (d[1] & 0xfff) as i32,
            max: (d[1] >> 12 & 0xfff) as i32,
            mip: d[2] >> 26 & 3,
            ratio: (long(20) || long(22)).then(|| d[0] >> 9 & 7),
        }
    }

    /// The level before any limit, by the steps; `None` for a footprint of no size (it takes no bias).
    /// `size`: the image's largest level's. A solid image (3-D) knows no anisotropy.
    pub fn raw(&self, steps: [[f32; 3]; 2], size: [u32; 3], solid: bool, levels: &Levels) -> Option<i32> {
        let f = Footprint::of(steps, size, solid);
        let level = match self.ratio.filter(|_| !solid) {
            None => log2(f.long, f.exponent)?,
            // (a ratio the field does not name holds nothing back)
            Some(r) => {
                let held = |s| log2(s, f.exponent).map_or(-64 << 8, |l| l.clamp(-64 << 8, (64 << 8) - 1));
                held(f.short).max(held(f.long) - (if r <= 4 { r as i32 } else { 0 } << 8))
            }
        };
        Some(level + self.bias - (levels.first << 8) as i32)
    }

    /// The level the sample reads, counted from the view's first; `None` where the view has none to read.
    pub fn limited(&self, raw: i32, levels: &Levels) -> Option<i32> {
        if levels.least > levels.last << 8 {
            return None;
        }
        let least = levels.least as i32 - (levels.first << 8) as i32;
        let last = (levels.last as i32 - levels.first as i32) << 8;
        Some(match self.mip {
            0 => (least >> 8 << 8).min(last).max(0),
            m => {
                let level = raw.min(self.max).max(self.min).max(least).min(last).max(0);
                if m == 2 { level } else { level + 128 >> 8 << 8 }
            }
        })
    }
}

/// A texel footprint's long and short half axes; 2048 is 2^`exponent` texels.
struct Footprint {
    long: i64,
    short: i64,
    exponent: i32,
}

/// The exponent of an axis along which nothing changes.
const STILL: i32 = -9999;

impl Footprint {
    fn of(steps: [[f32; 3]; 2], size: [u32; 3], solid: bool) -> Footprint {
        let axes: [_; 3] = std::array::from_fn(|k| if k < 2 || solid { axis([steps[0][k], steps[1][k]], size[k]) } else { ([0; 2], STILL) });
        let exponent = axes.iter().map(|a| a.1).fold(STILL, i32::max);
        let [x, y, z] = axes.map(|(v, e)| v.map(|v| halves_up(v, (exponent - e).min(40) as u32)));
        if solid {
            let [a, b] = [0, 1].map(|k| length(length(x[k], y[k]), z[k]));
            return Footprint { long: a.max(b).min(4095), short: 0, exponent };
        }
        // The long axis of the ellipse is half the sum of two lengths, the short one half their difference.
        let p = length(x[0] + y[1], x[1] - y[0]);
        let q = length(x[0] - y[1], x[1] + y[0]);
        Footprint { long: p + q >> 1, short: (p - q >> 1).abs(), exponent }
    }
}

fn halves_up(v: i64, shift: u32) -> i64 {
    if shift == 0 { v } else { v + (1 << (shift - 1)) >> shift }
}

/// A coordinate's two steps times the image's size, on one exponent: 11 bits each (halves away from zero,
/// never 2048), times the size's first 11 bits as 1 to 2.
fn axis(steps: [f32; 2], size: u32) -> ([i64; 2], i32) {
    let parts = steps.map(|v| {
        let b = v.to_bits();
        let (e, m) = ((b >> 23 & 0xff) as i32, i64::from(b & 0x7f_ffff));
        match e {
            0 => None,
            // (an infinity is the largest number one exponent up, what is no number does not change)
            255 => (m == 0).then_some((0xff_ffff, 129, b >> 31)),
            _ => Some((m | 1 << 23, e - 126, b >> 31)),
        }
    });
    let Some(e) = parts.iter().flatten().map(|p| p.1).max() else { return ([0; 2], STILL) };
    let bits = 32 - size.leading_zeros() as i32;
    let size = if bits > 11 { size >> (bits - 11) } else { size << (11 - bits) };
    let on = |p: Option<(i64, i32, u32)>| {
        let Some((m, own, minus)) = p else { return 0 };
        let n = halves_up(m, 13 + (e - own).min(40) as u32).min(2047);
        halves_up(if minus == 1 { -n } else { n } * i64::from(size), 10)
    };
    (parts.map(on), e + bits - 1)
}

/// The length of (`a`, `b`): the largest of five lines that touch the circle, in 256ths.
fn length(a: i64, b: i64) -> i64 {
    let (a, b) = (a.abs(), b.abs());
    let (a, b) = (a.max(b), a.min(b));
    let most = [(256, 16), (250, 56), (238, 96), (221, 130), (197, 164)].iter().map(|&(p, q)| p * a + q * b).fold(0, i64::max);
    halves_up(most, 8)
}

/// The logarithm of `s`, 2048 of which are 2^`exponent`, in 256ths: eight straight pieces an octave.
fn log2(s: i64, exponent: i32) -> Option<i32> {
    const BASE: [i32; 8] = [2, 177, 332, 473, 601, 719, 829, 931];
    const SLOPE: [i32; 8] = [176, 155, 142, 129, 119, 110, 102, 95];
    if s == 0 {
        return None;
    }
    let bits = 64 - s.leading_zeros() as i32;
    let t = ((s << 13 >> bits) - 4096) as i32;
    let k = (t >> 9) as usize;
    Some((bits + exponent - 12 << 8) + (BASE[k] * 512 + SLOPE[k] * (t & 511) >> 11))
}

#[cfg(test)]
#[test]
fn levels_are_what_the_chip_gives() {
    let plain = Pick { bias: 0, min: 0, max: 0xfff, mip: 2, ratio: None };
    let one = Levels { first: 0, last: 8, least: 0 };
    let at = |p: &Pick, a: [f32; 2], b: [f32; 2], size| p.raw([[a[0], a[1], 0.0], [b[0], b[1], 0.0]], size, false, &one);
    // (a power of two is itself, a step of 4 and one of 16 texels along x 4 and 11/256: measured)
    assert_eq!(at(&plain, [1.0, 0.0], [0.0, 0.0], [256, 256, 1]), Some(8 << 8));
    assert_eq!(at(&plain, [4.0 / 256.0, 0.0], [16.0 / 256.0, 0.0], [256, 256, 1]), Some((4 << 8) + 11));
    assert_eq!(at(&plain, [0.0; 2], [f32::NAN, 0.0], [256, 256, 1]), None);
    // The five lines give 2 units in 2048 more than the length of (1, 1/32) has: the true one would be 0.
    assert_eq!(length(2048, 64), 2052);
    assert_ne!(length(2048, 64), (2048f64.hypot(64.0)).round() as i64);
    let long = Pick { ratio: Some(4), ..plain };
    assert_eq!(at(&long, [1.0, 0.0], [0.0, 0.0], [256, 256, 1]), Some(4 << 8));
    assert_eq!(at(&long, [1.0, 0.0], [0.0, 0.25], [256, 256, 1]), Some(6 << 8));
    assert_eq!(at(&long, [0.0; 2], [0.0; 2], [256, 256, 1]), Some(-64 << 8));
    // A least level above the last leaves nothing to read; the sampler's least one wins over its most.
    assert_eq!(long.limited(0, &Levels { first: 0, last: 1, least: 257 }), None);
    assert_eq!(Pick { min: 4 << 8, max: 2 << 8, ratio: None, ..long }.limited(0, &one), Some(4 << 8));
}
}
pub mod num;
mod run;
mod scalar;
mod share;
mod stage;
mod table {
    // (kept inline: a new file of this crate goes into `aux_sources` in lib.rs, which is in the
    // translator's key; inline in an auxiliary file it changes no kept translation)
//! The chip's unit for roots, logarithms, powers and turns, in whole numbers: what it gives, bit for bit.
//!
//! Measured on an RDNA 2 chip (gfx1036), not read: AMD's guide says only "to about a last place". That the
//! console's chip has the same tables is likely and not proven.
//!
//! All of them have one shape. The input's upper bits choose a row `[c0, c1, c2, n]`, its other bits are the
//! step `d`, and the answer is
//!
//! ```text
//! y = c0 ± line(c1 * d) ± square((c2 ± n * d) * d^2)
//! ```
//!
//! with `c2 ± n * d` rounded to some 27 bits before it meets `d^2`, of which 24 bits are kept, and each
//! product rounded ([`near`]) and, when its top bit is set, rounded one place higher ([`two`]).
//!
//! | function | rows | inputs compared with the chip | differ |
//! |---|---|---|---|
//! | rcp, rsq, sqrt f32 | 32, 2 x 32, 2 x 16 | every mantissa, both parities of the exponent | 0 |
//! | rcp, rsq, sqrt f64 | the same rows | 1,300,000 at random, every exponent, denormals, next to powers of two | 0 |
//! | exp f32 | 32 | every input from 2^-37 to 2^10, both signs | 0 |
//! | log f32 | 33, and 5 around 1 | every positive input | 0 |
//! | sin, cos f32 | 16 and 16, shared | every positive input; 6,300,000 negative ones | 0 |
//! | sin, cos f16 | the same rows | every input | 0 |
//!
//! (rcp, rsq, sqrt, exp and log of halves are the true value rounded once: every input, 0 differ.)

use super::num::{F64, Num, int, round, value};

type Row = [i64; 4];

/// `x / 2^s` to the nearest whole number, a tie to the even one.
fn near(x: i64, s: u32) -> i64 {
    let (q, r, half) = (x >> s, x & ((1 << s) - 1), 1 << (s - 1));
    q + i64::from(r > half || r == half && q & 1 == 1)
}

/// The same, one place coarser from `2^top` on.
fn two(x: i64, s: u32, top: u32) -> i64 {
    if x >= 1 << top { near(x, s + 1) << 1 } else { near(x, s) }
}

/// The square's part: `a` times the upper 17 bits of the step, squared, of which 24 bits are kept.
fn square(a: i64, h: i64, keep: u32) -> i64 {
    two(a * (h * h >> keep), 23, 47)
}

/// How many bits `y` has.
fn bits(y: i64) -> u32 {
    64 - y.leading_zeros()
}

fn fin(neg: bool, y: i64, e: i32) -> Num {
    Num::Fin { neg, m: y as u128, e }
}

/// `m` with its upper bit at place `to`, and its exponent: the value is `m * 2^(e - to)`.
fn normal(m: u128, e: i32, to: u32) -> (i64, i32) {
    let top = 127 - m.leading_zeros();
    (if top > to { m >> (top - to) } else { m << (to - top) } as i64, e + top as i32)
}

/// Which of the three.
#[derive(Clone, Copy, PartialEq)]
pub enum Root {
    Rcp,
    Rsq,
    Sqrt,
}

/// The unit's own answer for `m * 2^e`, positive and not 0: the number of 2^-35 and that exponent, and the
/// upper five of the input's bits under its leading one. It reads 29 of them.
fn root(op: Root, m: u128, e: i32) -> (i64, i32, i64) {
    let (u, e) = normal(m, e, 29);
    let (u, odd) = (u & ((1 << 29) - 1), (e & 1) as usize);
    let half = (e - odd as i32) / 2;
    let seg = u >> if op == Root::Sqrt { 25 } else { 24 };
    let d = if op == Root::Sqrt { (u & 0x1ff_ffff) >> 1 } else { u & 0xff_ffff };
    let [c0, c1, c2, n] = match op {
        Root::Rcp => RCP[seg as usize],
        Root::Rsq => RSQ[odd][seg as usize],
        Root::Sqrt => SQRT[odd][seg as usize],
    };
    let q = square(near(c2 - n * (d >> 4), 14), d >> 7, 10);
    let (y, e) = match op {
        Root::Sqrt => (c0 + 128 * (two(c1 * d, 21, 45) >> 1) - q, half),
        Root::Rcp => (c0 - 128 * ((two(c1 * d, 20, 44) + 1) >> 1) + 2 * q, -e - 1),
        Root::Rsq => {
            // (two bits of the step do not reach the line's product in the last row)
            let d = if seg == 31 { d & !0x30 } else { d };
            (c0 - 128 * ((two(c1 * d, 20, 44) + 3) >> 2) + q, -half - 1)
        }
    };
    (y, e - 35, u >> 24)
}

/// rcp, rsq or sqrt of the double `m * 2^e`: the unit's own answer, of 37 bits at most.
pub fn root64(op: Root, neg: bool, m: u128, e: i32) -> Num {
    let (y, to, _) = root(op, m, e);
    let (full, _) = normal(m, e, 52);
    // (a reciprocal whose input has all its bits set is one place above the power of two; one that the rows
    // make 1 of an input that is not, is one place under it)
    let by = match op {
        Root::Rcp if full == (1 << 53) - 1 => 1,
        Root::Rcp | Root::Rsq if y == 1 << 36 && full & ((1 << 23) - 1) != 0 => -1,
        _ => return fin(neg, y, to),
    };
    let power = round(fin(neg, 1, to + if by == 1 { 35 } else { 36 }), F64, 0, false);
    value(if power << 1 == F64.inf() << 1 { power } else { power.wrapping_add_signed(by) }, F64, false)
}

/// rcp, rsq or sqrt of the single `m * 2^e`. It goes up from 5/8 of a last place on, next to a power of two
/// from 1/2 (a tie to the even one).
pub fn root32(op: Root, neg: bool, m: u128, e: i32) -> Num {
    let (y, e, upper) = root(op, m, e);
    let s = bits(y) - 24;
    let plain = if op == Root::Sqrt { upper >= 30 } else { upper == 0 };
    let edge = (if plain { 4 } else { 5 }) << (s - 3);
    let (q, r) = (y >> s, y & ((1 << s) - 1));
    fin(neg, q + i64::from(r > edge || r == edge && q & 1 == 1), e + s as i32)
}

/// Two to the power of the single `m * 2^e`.
pub fn exp32(neg: bool, m: u128, e: i32) -> Num {
    let (m, e) = normal(m, e, 23);
    if e < -24 {
        return int(1);
    }
    if e >= 8 {
        return if neg { int(0) } else { Num::Inf(false) };
    }
    // (29 places after the point, cut)
    let u = if e + 6 >= 0 { m << (e + 6) } else { m >> -(e + 6) };
    let u = if neg { !u } else { u };
    let d = u & 0xff_ffff;
    let [c0, c1, c2, n] = EXP[(u >> 24 & 31) as usize];
    let y = c0 + 256 * (two(c1 * d, 23, 47) >> 1) + square(near(c2 + n * (d >> 6), 13), d >> 6, 12);
    fin(false, near(y, 13), (u >> 29) as i32 - 23)
}

/// The base 2 logarithm of the single `m * 2^e`, positive and not 0: cut toward minus infinity, but next to 1
/// one place of it too large.
pub fn log32(m: u128, e: i32) -> Num {
    let (m, e) = normal(m, e, 23);
    let m = m & 0x7f_ffff;
    if e == 0 && m < 1 << 18 {
        return if m == 0 { int(0) } else { log_near_1(false, m) };
    }
    if e == -1 && (1 << 23) - m < 1 << 18 {
        return log_near_1(true, (1 << 23) - m);
    }
    let (seg, x) = (m >> 18, m & 0x3_ffff);
    let [c0, c1, c2, n] = LOG[(seg + i64::from(seg > 1 || seg == 1 && x >> 17 == 1)) as usize];
    let a = near(c2 * 128 + n * x, 21);
    let y = c0 * 64 + ((c1 * x >> 18) << 6) - (two(a * (x * x >> 12), 23, 47) << 1) + (i64::from(e) << 36);
    let s = bits(y.abs()).saturating_sub(24);
    fin(y < 0, (y >> s).abs(), s as i32 - 36)
}

/// The same of `1 + k * 2^-23`, or (`under`) `1 - k * 2^-24`: a small step is moved up by four bits at a time.
fn log_near_1(under: bool, k: i64) -> Num {
    let s = [(4, 16), (64, 12), (1024, 8), (16384, 4)].iter().find(|x| k < x.0).map_or(0, |x| x.1);
    let row = if under { 3 + usize::from(k >> 17 != 0) } else { [0, 1, 2, 2][(k >> 16) as usize] };
    let [c0, c1, c2, n] = LOG_1[row];
    let (d, a) = (k << s, near(c2 * 128 + n * k, 21));
    let sq = a * (d * d >> (12 + s));
    let line = c1 * d >> 15;
    let y = if under { c0 + (line << 2) + (sq >> 24) } else { c0 + (line << 3) - (two(sq, 23, 47) << 1) };
    let b = bits(y).saturating_sub(24);
    fin(under, (y >> b) + 1, b as i32 - 36 - s as i32)
}

/// The sine (`cos`: the cosine) of `m * 2^e` turns, not 0: the unit's own answer, and whether a single is cut
/// from it (else rounded to the nearest).
pub fn turn(cos: bool, neg: bool, m: u128, e: i32) -> (Num, bool) {
    let (m, e) = normal(m, e, 23);
    if !cos && (e < -12 || e == -12 && m < 0xc0_0000) {
        // (so small that the line alone is taken, of all the input's bits: two pi, a little less)
        return (fin(neg, m * 0xc9_0fd5, e - 23 - 21), false);
    }
    // whole turns go. 28 places after the point are read, 31 of a sine's input under 1/64
    let places = if !cos && e < -6 { 31 } else { 28 };
    let up = e - 23 + places;
    let x = if up >= 32 {
        0
    } else if up >= 0 {
        (m << up) & ((1 << places) - 1)
    } else if up > -24 {
        m >> -up
    } else {
        0
    };
    let x = x << (56 - places);
    let quarter = (x >> 54) + i64::from(cos);
    let x = x & ((1 << 54) - 1);
    // (backward in every other quarter: the other bits, not the difference)
    let (y, e) = eighth(if quarter & 1 == 1 { !x & ((1 << 54) - 1) } else { x });
    let neg = (neg && !cos) != (quarter & 2 != 0);
    (if y == 0 { int(0) } else { fin(neg, y, e) }, true)
}

/// The sine of `x * 2^-56` turns, under a quarter: the sine's rows up to an eighth, the cosine's from there on
/// for what is left to a quarter.
fn eighth(x: i64) -> (i64, i32) {
    let past = x >> 53 != 0;
    let x = if past { !x & ((1 << 54) - 1) } else { x };
    let whole = x >> 28;
    if past && whole < 0x16c0 {
        return (1, 0);
    }
    let seg = whole >> 21;
    let [c0, c1, c2, n] = TURN[(seg + if past { 16 } else { 0 }) as usize];
    // how many places more the line reads: near 0 four at a time
    let s = match seg {
        0 if !past => [(1, 24), (5, 20), (9, 16), (13, 12), (17, 8)].iter().find(|v| whole < 1 << v.0).map_or(4, |v| v.1),
        1 if !past => 2,
        _ => 0,
    };
    // (half of it, rounded up; the carry is lost when the lower 21 bits are all ones)
    let k = (x >> (28 - s)) - (seg << (21 + s));
    let d = (k >> 1) + i64::from(k & 1 == 1 && k & 0x1f_ffff != 0x1f_ffff);
    let line = match s {
        0 => {
            let r = two(c1 * (d << 4), 23, 47);
            if past { -((r + 1) >> 1) } else { r >> 1 }
        }
        _ => c1 * d >> 20,
    };
    let k = whole & 0x1f_ffff;
    let a = near((c2 << 29) + (n << 10) * ((k >> 3) + i64::from(n < 0)), 21);
    let g = if s > 4 { s - 4 } else { 0 };
    let h = k >> 4;
    let q = two(a * ((h * h << g) >> 10), 23, 47);
    ((((c0 << s) + line) << 6) - (q << (s - g)), -34 - s)
}

/// `y` without the bits a single has no place for.
pub fn cut(y: Num) -> Num {
    match y {
        Num::Fin { neg, m, e } if m >> 24 != 0 => {
            let s = 104 - m.leading_zeros();
            Num::Fin { neg, m: m >> s, e: e + s as i32 }
        }
        y => y,
    }
}

/// `v_trig_preop_f64`: 53 bits of 2 / pi, from 53 times the segment on, and for a large operand as many places
/// further as its exponent is over 1077; scaled to their place, by 2^128 more for the largest. The guide has
/// it so; that the table ends after 1184 bits is the chip's (200,000 random operands, 0 differ).
pub fn preop(a: u64, segment: u32) -> Num {
    let exp = (a >> 52 & 0x7ff) as u32;
    let at = (segment & 31) * 53 + exp.saturating_sub(1077);
    let bit = |k: u32| TWO_BY_PI.get(k as usize / 32).is_some_and(|w| w >> (31 - k % 32) & 1 == 1);
    let m = (at..at + 53).fold(0, |m, k| m << 1 | u128::from(bit(k)));
    Num::Fin { neg: false, m, e: -53 - at as i32 + if exp >= 1968 { 128 } else { 0 } }
}

/// The 1184 bits of 2 / pi after its point.
#[rustfmt::skip]
const TWO_BY_PI: [u32; 37] = [
    0xa2f9_836e, 0x4e44_1529, 0xfc27_57d1, 0xf534_ddc0, 0xdb62_9599, 0x3c43_9041, 0xfe51_63ab, 0xdebb_c561,
    0xb724_6e3a, 0x424d_d2e0, 0x0649_2eea, 0x09d1_921c, 0xfe1d_eb1c, 0xb129_a73e, 0xe882_35f5, 0x2ebb_4484,
    0xe99c_7026, 0xb45f_7e41, 0x3991_d639, 0x8353_39f4, 0x9c84_5f8b, 0xbdf9_283b, 0x1ff8_97ff, 0xde05_980f,
    0xef2f_118b, 0x5a0a_6d1f, 0x6d36_7ecf, 0x27cb_09b7, 0x4f46_3f66, 0x9e5f_ea2d, 0x7527_bac7, 0xebe5_f17b,
    0x3d07_39f7, 0x8a52_92ea, 0x6bfb_5fb1, 0x1f8d_5d08, 0x5603_3046,
];

/// 1 / 1.f, f in 32 parts.
#[rustfmt::skip]
const RCP: [Row; 32] = [
    [68719476736, 2097138, 274567520748, 7700],
    [66637068800, 1971966, 250370581852, 6820],
    [64677154304, 1857674, 228933494864, 6064],
    [62829235712, 1753039, 209878772448, 5408],
    [61083979264, 1657001, 192879258904, 4840],
    [59433060864, 1568644, 177666518792, 4344],
    [57869032960, 1487171, 164014059708, 3908],
    [56385211904, 1411884, 151724749368, 3528],
    [54975581696, 1342172, 140630815624, 3192],
    [53634713088, 1277499, 130593846448, 2896],
    [52357697024, 1217390, 121492207032, 2632],
    [51140076032, 1161426, 113212651172, 2396],
    [49977801216, 1109234, 105671292788, 2188],
    [48867183104, 1060483, 98784245804, 2004],
    [47804853760, 1014876, 92484401364, 1836],
    [46787728896, 972149, 86708844908, 1684],
    [45812984320, 932065, 81403050480, 1552],
    [44878025216, 894410, 76520880748, 1428],
    [43980464640, 858991, 72020392664, 1320],
    [43118103040, 825636, 67868031804, 1220],
    [42288908800, 794186, 64030243736, 1128],
    [41491004928, 764500, 60473474024, 1048],
    [40722652672, 736447, 57176751156, 972],
    [39982241280, 709911, 54114909304, 904],
    [39268272640, 684783, 51266976952, 840],
    [38579355136, 660966, 48616176880, 784],
    [37914194432, 638371, 46145731876, 732],
    [37271580160, 616915, 43838864724, 684],
    [36650387968, 596522, 41682992512, 640],
    [36049561088, 577124, 39669726632, 600],
    [35468117504, 558658, 37778095568, 560],
    [34905131520, 541063, 36008099316, 524],
];
/// 1 / sqrt(1.f) and 1 / sqrt(2 * 1.f), f in 32 parts.
#[rustfmt::skip]
const RSQ: [[Row; 32]; 2] = [[
    [68719476736, 2097144, 205982264592, 4848],
    [67670263296, 2002546, 190740164344, 4360],
    [66667685376, 1914852, 177033179304, 3928],
    [65708387840, 1833376, 164659982872, 3560],
    [64789343744, 1757518, 153469580136, 3224],
    [63907814912, 1686752, 143310976136, 2936],
    [63061317120, 1620610, 134075118984, 2680],
    [62247588352, 1558680, 125644568176, 2448],
    [61464568320, 1500596, 117943826240, 2240],
    [60710373888, 1446032, 110889007096, 2056],
    [59983276544, 1394698, 104404613272, 1896],
    [59281694208, 1346330, 98440313136, 1744],
    [58604166656, 1300694, 92945775032, 1608],
    [57949351424, 1257578, 87870667312, 1488],
    [57316005376, 1216794, 83173046936, 1384],
    [56702982656, 1178168, 78819359488, 1280],
    [56109218304, 1141542, 74776050520, 1192],
    [55533723136, 1106776, 71026342824, 1112],
    [54975581696, 1073740, 67528293368, 1032],
    [54433936896, 1042314, 64265124920, 968],
    [53907993088, 1012392, 61220060280, 904],
    [53397004800, 983876, 58376322232, 840],
    [52900277760, 956672, 55708744936, 792],
    [52417159680, 930700, 53208939800, 744],
    [51947041280, 905882, 50868518216, 696],
    [51489349120, 882148, 48670702960, 656],
    [51043545600, 859434, 46598716824, 616],
    [50609124864, 837676, 44644171192, 584],
    [50185609728, 816822, 42807066080, 544],
    [49772552704, 796818, 41079012856, 520],
    [49369529856, 777618, 39443234328, 488],
    [48976140800, 759178, 37891341872, 464],
], [
    [48592007168, 1482904, 145651397280, 3424],
    [47850101248, 1416014, 134872036344, 3080],
    [47141171712, 1354004, 125174805800, 2776],
    [46462846464, 1296392, 116433876528, 2512],
    [45812984320, 1242752, 108515030808, 2280],
    [45189649920, 1192712, 101334382568, 2072],
    [44591085056, 1145944, 94799657120, 1888],
    [44015691264, 1102152, 88843745600, 1728],
    [43462013440, 1061082, 83399539152, 1584],
    [42928716288, 1022500, 78408317520, 1456],
    [42414582272, 986200, 73828137672, 1336],
    [41918488064, 951998, 69608667952, 1232],
    [41439403520, 919728, 65724742544, 1136],
    [40976379392, 889242, 62134418400, 1056],
    [40528536064, 860404, 58812529712, 976],
    [40095063552, 833090, 55733910648, 904],
    [39675208192, 807192, 52873395384, 840],
    [39268272640, 782608, 50222595312, 784],
    [38873606656, 759248, 47747956008, 728],
    [38490606080, 737028, 45441088856, 680],
    [38118707712, 715870, 43285216640, 640],
    [37757384192, 695704, 41271950768, 592],
    [37406145024, 676470, 39392902608, 560],
    [37064529408, 658104, 37622906360, 520],
    [36732105216, 640556, 35970350616, 488],
    [36408467968, 623774, 34410069552, 464],
    [36093237760, 607710, 32950451792, 432],
    [35786055168, 592326, 31566331496, 408],
    [35486585344, 577580, 30274485888, 384],
    [35194509824, 563436, 29041360536, 360],
    [34909529600, 549860, 27892121256, 344],
    [34631361024, 536820, 26793213624, 328],
]];
/// sqrt(1.f) and sqrt(2 * 1.f), f in 16 parts.
#[rustfmt::skip]
const SQRT: [[Row; 16]; 2] = [[
    [34359738880, 2097143, 137246011696, 3792],
    [35417207296, 2034529, 125334188856, 3272],
    [36444005888, 1977208, 115053950176, 2848],
    [37442656768, 1924474, 106103305792, 2496],
    [38415355392, 1875745, 98251569000, 2200],
    [39364025856, 1830541, 91326773344, 1952],
    [40290364928, 1788454, 85177923888, 1744],
    [41195878912, 1749143, 79687580136, 1560],
    [42081913344, 1712315, 74763467392, 1408],
    [42949673472, 1677719, 70325893896, 1272],
    [43800243712, 1645139, 66311945080, 1160],
    [44634609152, 1614387, 62662900704, 1056],
    [45453661696, 1585296, 59336817728, 960],
    [46258213376, 1557724, 56295947408, 880],
    [47049009664, 1531542, 53506735312, 816],
    [47826731008, 1506637, 50939821328, 752],
], [
    [48592007680, 2965809, 194095606544, 5360],
    [50087495168, 2877259, 177251282416, 4624],
    [51539608064, 2796194, 162709631048, 4024],
    [52951912960, 2721617, 150051222072, 3528],
    [54327516672, 2652705, 138953094104, 3112],
    [55669138944, 2588776, 129155200304, 2768],
    [56979180032, 2529256, 120460408416, 2464],
    [58259770880, 2473662, 112696751960, 2216],
    [59512813056, 2421579, 105730013240, 1992],
    [60740010496, 2372654, 99455334648, 1800],
    [61942899200, 2326579, 93776247192, 1640],
    [63122869760, 2283088, 88621447728, 1488],
    [64281184768, 2241948, 83919633064, 1368],
    [65418993152, 2202954, 79616277280, 1248],
    [66537347584, 2165927, 75673631616, 1152],
    [67637212160, 2130707, 72041364440, 1064],
]];
/// 2^f, f in 32 parts.
#[rustfmt::skip]
const EXP: [Row; 32] = [
    [68719476736, 5814541, 66029715456, 1856],
    [70224237312, 5941862, 67475578880, 1856],
    [71761947904, 6071972, 68953104384, 1920],
    [73333329664, 6204931, 70462980128, 1984],
    [74939120896, 6340801, 72005918752, 1984],
    [76580073728, 6479647, 73582641152, 2048],
    [78256958976, 6621533, 75193892864, 2112],
    [79970563328, 6766525, 76840419328, 2112],
    [81721690624, 6914693, 78523007040, 2176],
    [83511162624, 7066105, 80242434080, 2240],
    [85339818752, 7220833, 81999519744, 2304],
    [87208517888, 7378948, 83795075072, 2304],
    [89118135552, 7540526, 85629943808, 2368],
    [91069568768, 7705642, 87504994368, 2432],
    [93063732480, 7874374, 89421111296, 2496],
    [95101562880, 8046800, 91379179520, 2560],
    [97184015872, 8223002, 93380116480, 2624],
    [99312068864, 8403062, 95424880640, 2688],
    [101486720256, 8587066, 97514405824, 2688],
    [103708989952, 8775098, 99649699712, 2752],
    [105979920896, 8967247, 101831745536, 2816],
    [108300579072, 9163605, 104061566976, 2880],
    [110672052992, 9364261, 106340220928, 2944],
    [113095455232, 9569312, 108668764160, 3008],
    [115571923456, 9778853, 111048302592, 3072],
    [118102619136, 9992982, 113479942176, 3136],
    [120688729600, 10211799, 115964829696, 3200],
    [123331468544, 10435409, 118504128512, 3328],
    [126032076032, 10663914, 121099034656, 3392],
    [128791819008, 10897424, 123750752320, 3456],
    [131611992832, 11136046, 126460542976, 3520],
    [134493920256, 11379894, 129229668352, 3584],
];
/// log2(1.f), f in 32 parts, the second of them in two halves.
#[rustfmt::skip]
const LOG: [Row; 33] = [
    [15, 48408716, 198167323264, -1925858],
    [47667825, 46941872, 186422798208, -1799054],
    [47667912, 46941400, 186183558592, -1719989],
    [93912517, 45561164, 175550310257, -1610016],
    [138816594, 44259420, 165666924864, -1477533],
    [182455591, 43030000, 156595038976, -1359325],
    [224898847, 41867032, 148248620251, -1253542],
    [266210154, 40765264, 140551958144, -1158417],
    [306448312, 39720012, 133439385600, -1072666],
    [345667679, 38727012, 126853116160, -995087],
    [383918558, 37782456, 120742982016, -924970],
    [421247645, 36882872, 115063699712, -861215],
    [457698312, 36025136, 109775664064, -803096],
    [493310964, 35206384, 104843916480, -750066],
    [528123258, 34424020, 100237425298, -701756],
    [562170399, 33675672, 95927580160, -657310],
    [595485263, 32959172, 91890185920, -616715],
    [628098719, 32272524, 88102352704, -579376],
    [660039693, 31613900, 84543895424, -544955],
    [691335339, 30981624, 81197054016, -513361],
    [722011229, 30374144, 78044805292, -484038],
    [752091435, 29790024, 75072452928, -456830],
    [781598650, 29227948, 72266660224, -431594],
    [810554297, 28686692, 69615352263, -408222],
    [838978616, 28165116, 67107830336, -386761],
    [866890752, 27662168, 64732985946, -366593],
    [894308853, 27176868, 62481660544, -347636],
    [921250083, 26708300, 60345875181, -330396],
    [947730761, 26255620, 58318371648, -313859],
    [973766367, 25818024, 56390777728, -298469],
    [999371610, 25394776, 54557211556, -284397],
    [1024560488, 24985192, 52813528031, -270890],
    [1049346329, 24588640, 51149110464, -258238],
];
/// The same next to 1: above it by under 2^-7, 2^-6 and 2^-5, under it by under 2^-7 and 2^-6.
#[rustfmt::skip]
const LOG_1: [Row; 5] = [
    [0, 48408812, 198280700448, -1999052],
    [384, 48408744, 198207300138, -1948887],
    [5712, 48408288, 197989327681, -1883467],
    [0, 48408812, 198278815987, 1017624],
    [-400, 48408884, 198202531842, 1044214],
];
/// The sine, then the cosine, of an eighth of a turn, each in 16 parts.
#[rustfmt::skip]
const TURN: [Row; 32] = [
    [0, 13176800, 0, 1322],
    [13171496, 13160928, 1984, 1320],
    [26311272, 13113360, 3964, 1312],
    [39387656, 13034192, 5932, 1304],
    [52369152, 12923632, 7889, 1290],
    [65224488, 12781920, 9825, 1274],
    [77922696, 12609424, 11738, 1256],
    [90433176, 12406544, 13623, 1234],
    [102725800, 12173776, 15474, 1210],
    [114770944, 11911696, 17288, 1182],
    [126539592, 11620896, 19061, 1152],
    [138003400, 11302128, 20788, 1118],
    [149134744, 10956128, 22464, 1082],
    [159906808, 10583712, 24088, 1042],
    [170293648, 10185808, 25652, 1002],
    [180270232, 9763376, 27155, 958],
    [268435456, 0, 40436, -32],
    [268112112, 646544, 40387, -98],
    [267142864, 1291536, 40241, -162],
    [265530040, 1933408, 39998, -226],
    [263277536, 2570656, 39659, -290],
    [260390776, 3201664, 39224, -352],
    [256876712, 3824992, 38695, -414],
    [252743808, 4439104, 38072, -476],
    [248002016, 5042512, 37358, -536],
    [242662776, 5633792, 36552, -594],
    [236738936, 6211488, 35660, -652],
    [230244768, 6774208, 34682, -708],
    [223195920, 7320608, 33621, -762],
    [215609376, 7849392, 32478, -814],
    [207503408, 8359248, 31257, -864],
    [198897552, 8848976, 29961, -912],
];
}
mod vector;

pub use image::{Wanted, asked, mistaken, unmade};
pub use run::{CODE, Dispatch, Memory, Order, Run, run, run_from};
pub use stage::{Export, Param, Start};

#[cfg(test)]
mod igpu_tests {
    // (kept inline: a new file of this crate goes into `aux_sources` in lib.rs, which is in the
    // translator's key; inline in an auxiliary file it changes no kept translation)
//! IGPU-ORACLE: the reference against a real RDNA 2 chip (gfx1036, the integrated Radeon of a
//! Ryzen 9000). The chip side runs outside this crate (`builds\igpu-oracle\*.py`, HIP and comgr
//! from the AMD driver, nothing linked here); each run leaves a case file: the machine code it
//! ran, the memory it started from, the groups' first SGPRs and the bytes the chip wrote. This
//! test runs the same code on the same memory through [`super::run`] and compares byte for byte.
//!
//! `LARP_IGPU_CASES=<folder>[;<folder>..]`: every `*.case` in them (`LARP_IGPU_ONLY=<text>`: whose
//! file name holds it). Without it the test says so and passes.
//! `LARP_IGPU_NAMES=1`: also the instructions each case ran, for a list of what no case holds.
//! `LARP_IGPU_STRICT=1`: a difference fails the test (by default it is reported: the chip is
//! not the console, see research\IGPU-ORACLE-1.md).
//!
//! Case file, one item a line: `name`, `wave64 0|1`, `vgprs n`, `threads x y z`, `ids n`,
//! `float_mode n`, `code <hex>`, `group <sgpr hex words>` (one line a group, run in order on the
//! same memory), `mem <addr hex> <hex bytes>`, `out <addr hex> <hex bytes the chip left>`,
//! `param <12 hex words>` (an attribute a line: P0, P10 and P20, four channels each; the chip's program
//! puts the same words into group memory, where its interpolation reads them),
//! `lds_bytes n` (group memory, 0 at the start), `lane_bytes n` (bytes of an output that belong to one lane, for the report; 0 = none).

use super::{Dispatch, Memory, Order, Param, Start, run_from};
use std::path::Path;

#[derive(Default)]
struct Case {
    name: String,
    wave64: bool,
    vgprs: u16,
    threads: [u32; 3],
    ids: u8,
    float_mode: u8,
    code: Vec<u8>,
    groups: Vec<Vec<u32>>,
    mem: Vec<(u64, Vec<u8>)>,
    out: Vec<(u64, Vec<u8>)>,
    lane_bytes: usize,
    lds_bytes: u32,
    params: Vec<Param>,
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len() / 2).map(|k| u8::from_str_radix(&s[2 * k..2 * k + 2], 16).expect("hex byte")).collect()
}

fn parse(text: &str) -> Case {
    let mut c = Case { ids: 1, float_mode: 0xc0, ..Case::default() };
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let mut w = line.split_whitespace();
        let key = w.next().unwrap_or_default();
        let rest: Vec<&str> = w.collect();
        let num = |k: usize| rest[k].parse::<u64>().expect("number");
        let addr = |k: usize| u64::from_str_radix(rest[k], 16).expect("address");
        match key {
            "name" => c.name = rest.join(" "),
            "wave64" => c.wave64 = num(0) == 1,
            "vgprs" => c.vgprs = num(0) as u16,
            "threads" => c.threads = [num(0) as u32, num(1) as u32, num(2) as u32],
            "ids" => c.ids = num(0) as u8,
            "float_mode" => c.float_mode = num(0) as u8,
            "code" => c.code = hex(rest[0]),
            "group" => c.groups.push(rest.iter().map(|x| u32::from_str_radix(x, 16).expect("sgpr")).collect()),
            "mem" => c.mem.push((addr(0), hex(rest.get(1).copied().unwrap_or_default()))),
            "out" => c.out.push((addr(0), hex(rest[1]))),
            "lane_bytes" => c.lane_bytes = num(0) as usize,
            "lds_bytes" => c.lds_bytes = num(0) as u32,
            "param" => {
                let x: Vec<u32> = rest.iter().map(|x| u32::from_str_radix(x, 16).expect("a vertex value")).collect();
                c.params.push([0, 4, 8].map(|k| [x[k], x[k + 1], x[k + 2], x[k + 3]]));
            }
            other => panic!("unknown case line {other}"),
        }
    }
    c
}

/// Equal bytes, the differing ones (offset in the output, chip, model), and the run's open rules.
struct Verdict {
    bytes: usize,
    diffs: Vec<(usize, usize, Vec<u8>, Vec<u8>)>,
    open: Vec<&'static str>,
}

fn check(c: &Case) -> Result<Verdict, String> {
    let mut mem = Memory(c.mem.clone());
    let mut open = std::collections::BTreeSet::new();
    let mut reached = std::collections::BTreeSet::new();
    for sgprs in &c.groups {
        let d = Dispatch {
            wave64: c.wave64,
            vgprs: c.vgprs,
            threads: c.threads,
            sgprs: sgprs.clone(),
            ids: c.ids,
            lds_bytes: c.lds_bytes,
            float_mode: c.float_mode,
            order: Order::Forward,
            limit: 1 << 24,
        };
        let r = run_from(&c.code, &d, &Start { params: c.params.clone(), ..Start::default() }, &mut mem)?;
        reached.extend(r.reached);
        open.extend(r.open);
    }
    if std::env::var_os("LARP_IGPU_NAMES").is_some() {
        // what the case ran, for a list of the instructions no case holds
        let names: std::collections::BTreeSet<_> = crate::gfx10::decode(&c.code)
            .map_err(|e| e.to_string())?
            .iter()
            .filter(|i| reached.contains(&i.offset))
            .filter_map(|i| i.name())
            .collect();
        println!("NAMES    {}", names.into_iter().collect::<Vec<_>>().join(" "));
    }
    let mut v = Verdict { bytes: 0, diffs: Vec::new(), open: open.into_iter().collect() };
    for (k, (at, chip)) in c.out.iter().enumerate() {
        let lane = c.lane_bytes.max(4);
        for (j, want) in chip.chunks(lane).enumerate() {
            let mut got = Vec::with_capacity(want.len());
            for b in 0..want.len() {
                got.push(mem.read(at + (j * lane + b) as u64, 1)? as u8);
            }
            v.bytes += want.len();
            if got != want {
                v.diffs.push((k, j, want.to_vec(), got));
            }
        }
    }
    Ok(v)
}

#[test]
fn igpu_cases_against_the_reference() {
    let Ok(dir) = std::env::var("LARP_IGPU_CASES") else {
        eprintln!("igpu cases: LARP_IGPU_CASES not set, nothing to compare (see builds\\igpu-oracle)");
        return;
    };
    let strict = std::env::var("LARP_IGPU_STRICT").is_ok_and(|v| v == "1");
    let only = std::env::var("LARP_IGPU_ONLY").unwrap_or_default();
    let mut files: Vec<_> =
        dir.split(';').flat_map(|d| std::fs::read_dir(Path::new(d)).expect("cases folder").flatten()).map(|e| e.path()).collect();
    files.retain(|p| p.extension().is_some_and(|e| e == "case") && p.file_name().is_some_and(|n| n.to_string_lossy().contains(&only)));
    files.sort();
    assert!(!files.is_empty(), "no *.case in {dir}");
    let (mut same, mut differ, mut refused) = (0, 0, 0);
    for p in &files {
        let c = parse(&std::fs::read_to_string(p).expect("case file"));
        match check(&c) {
            Err(e) => {
                refused += 1;
                println!("REFUSED  {}: {e}", c.name);
            }
            Ok(v) if v.diffs.is_empty() => {
                same += 1;
                println!("SAME     {} ({} bytes){}", c.name, v.bytes, if v.open.is_empty() { String::new() } else { format!(" open: {:?}", v.open) });
            }
            Ok(v) => {
                differ += 1;
                println!("DIFFERS  {}: {} of {} lane outputs{}", c.name, v.diffs.len(), v.bytes / c.lane_bytes.max(4),
                    if v.open.is_empty() { String::new() } else { format!(" open: {:?}", v.open) });
                for (k, j, chip, model) in v.diffs.iter().take(8) {
                    println!("         out {k} lane {j}: chip {} model {}", hexs(chip), hexs(model));
                }
            }
        }
    }
    println!("igpu cases: {same} same, {differ} differ, {refused} refused, of {}", files.len());
    if strict {
        assert_eq!(differ + refused, 0, "differences in strict mode");
    }
}

fn hexs(b: &[u8]) -> String {
    b.chunks(4).map(|w| w.iter().rev().map(|x| format!("{x:02x}")).collect::<String>()).collect::<Vec<_>>().join(" ")
}

/// Must-fail control of the comparison itself: a planted wrong chip byte is found.
#[test]
fn a_planted_difference_is_found() {
    // s_endpgm only: memory is left as it was, so the 'chip' bytes must equal the start.
    let mut c = Case { name: "planted".into(), vgprs: 4, threads: [32, 1, 1], ids: 1, float_mode: 0xc0, lane_bytes: 4, ..Case::default() };
    c.code = 0xbf81_0000u32.to_le_bytes().to_vec();
    c.groups.push(vec![0; 4]);
    c.mem.push((0x1000, vec![1, 2, 3, 4, 5, 6, 7, 8]));
    c.out.push((0x1000, vec![1, 2, 3, 4, 5, 6, 7, 8]));
    assert!(check(&c).expect("runs").diffs.is_empty());
    c.out[0].1[5] = 0xff;
    let v = check(&c).expect("runs");
    assert_eq!(v.diffs.len(), 1);
    assert_eq!(v.diffs[0].1, 1);
}
}
#[cfg(test)]
mod image_tests;
#[cfg(test)]
mod profile_tests;
#[cfg(test)]
mod tests;
