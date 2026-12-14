//! Formatted buffer reads and writes: one element of a format to and from four components.
//!
//! The formats' numbers are the guide's table 47. A packed format's name lists its fields from
//! the top of the dword down (`2_10_10_10`: W on top, X in the low ten bits).

use super::num::{F16, F32, Fmt, int, round, value};
use super::run::R;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

use Kind::{Float, Sint, Snorm, Sscaled, Uint, Unorm, Uscaled};

/// A format: the bits of X, Y, Z and W (0: not in it), the first in the lowest bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    pub bits: [u32; 4],
    pub kind: Kind,
}

impl Format {
    pub fn of(n: u32) -> R<Format> {
        const ALL: [Kind; 7] = [Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
        const WHOLE: [Kind; 3] = [Uint, Sint, Float];
        let (bits, kind) = match n {
            1..=6 => ([8, 0, 0, 0], ALL[n as usize - 1]),
            7..=13 => ([16, 0, 0, 0], ALL[n as usize - 7]),
            14..=19 => ([8, 8, 0, 0], ALL[n as usize - 14]),
            20..=22 => ([32, 0, 0, 0], WHOLE[n as usize - 20]),
            23..=29 => ([16, 16, 0, 0], ALL[n as usize - 23]),
            36 => ([11, 11, 10, 0], Float),
            43 => ([10, 11, 11, 0], Float),
            44 => ([2, 10, 10, 10], Unorm),
            45 => ([2, 10, 10, 10], Snorm),
            48 => ([2, 10, 10, 10], Uint),
            49 => ([2, 10, 10, 10], Sint),
            50..=55 => ([10, 10, 10, 2], ALL[n as usize - 50]),
            56..=61 => ([8; 4], ALL[n as usize - 56]),
            62..=64 => ([32, 32, 0, 0], WHOLE[n as usize - 62]),
            65..=71 => ([16; 4], ALL[n as usize - 65]),
            72..=74 => ([32, 32, 32, 0], WHOLE[n as usize - 72]),
            75..=77 => ([32; 4], WHOLE[n as usize - 75]),
            _ => return Err(format!("buffer format {n}")),
        };
        Ok(Format { bits, kind })
    }
    /// The element's bytes.
    pub fn size(self) -> usize {
        self.bits.iter().sum::<u32>() as usize / 8
    }
    fn whole(self) -> bool {
        matches!(self.kind, Uint | Sint)
    }
    /// The 1 of this format's components.
    pub fn one(self) -> u32 {
        if self.whole() { 1 } else { 0x3f80_0000 }
    }
    /// The components of the element `bytes` as 32-bit results; `None` for one it has not.
    pub fn read(self, bytes: &[u8]) -> [Option<u32>; 4] {
        let mut all = [0; 16];
        all[..bytes.len()].copy_from_slice(bytes);
        let all = u128::from_le_bytes(all);
        let mut at = 0;
        self.bits.map(|n| {
            let field = (all >> at & ((1u128 << n) - 1)) as u32;
            at += n;
            (n != 0).then(|| one(field, n, self.kind))
        })
    }
    /// The element's bytes with these components (the missing ones of the format are not read),
    /// and whether the guide settles every one of them: it does not say how a value between two
    /// of the format's is rounded, so one that is not exact there is this model's guess.
    pub fn write(self, c: [u32; 4]) -> (Vec<u8>, bool) {
        let (mut all, mut at, mut sure) = (0u128, 0, true);
        for (c, n) in c.into_iter().zip(self.bits) {
            if n != 0 {
                let (field, exact) = stored(c, n, self.kind);
                all |= u128::from(field) << at;
                sure &= exact;
                at += n;
            }
        }
        (all.to_le_bytes()[..self.size()].to_vec(), sure)
    }
}

/// The 32-bit component `c` as a field of `n` bits, and whether that is settled.
fn stored(c: u32, n: u32, kind: Kind) -> (u32, bool) {
    let low = ((1u64 << n) - 1) as u32;
    let top = match kind {
        // (whole numbers: the low bits; a value past the field may be cut or held at its end)
        Uint => return (c & low, c & !low == 0),
        Sint => return (c & low, ((c << (32 - n)) as i32) >> (32 - n) == c as i32),
        Float if n == 32 => return (c, true),
        Float => {
            // Eleven and ten bits: a half's five bits of exponent, no sign: below zero is zero.
            let f = if n == 16 { F16 } else { Fmt { p: n - 4, ..F16 } };
            let x = value(c.into(), F32, false);
            if n != 16 && !F32.is_nan(c.into()) && c >> 31 == 1 {
                return (0, true);
            }
            let field = round(x, f, 0, false);
            let nan = F32.is_nan(c.into());
            return (field as u32, !nan && round(value(field, f, false), F32, 0, false) == u64::from(c));
        }
        Unorm | Uscaled => low,
        Snorm | Sscaled => low >> 1,
    };
    let x = f64::from(f32::from_bits(c));
    if x.is_nan() {
        return (0, false);
    }
    let signed = matches!(kind, Snorm | Sscaled);
    // (a float by at most 2^16 - 1: exact in a double)
    let x = if matches!(kind, Unorm | Snorm) { x.clamp(-1.0, 1.0) * f64::from(top) } else { x };
    let least = match kind {
        Snorm => -f64::from(top),
        Sscaled => -f64::from(top) - 1.0,
        _ => 0.0,
    };
    let x = x.clamp(least, f64::from(top));
    let near = x.round_ties_even();
    // Direct3D 11.3 (3.2.3.6) lets a conversion be off by 0.6 of a step: within a tenth of the
    // middle of two, either is right by it.
    let sure = (x - x.floor() - 0.5).abs() > 0.1;
    ((if signed { near as i32 as u32 } else { near as u32 }) & low, sure)
}

fn one(field: u32, n: u32, kind: Kind) -> u32 {
    let signed = ((field << (32 - n)) as i32) >> (32 - n);
    let x: f32 = match kind {
        Uint => return field,
        Sint => return signed as u32,
        Uscaled => return round(int(field.into()), F32, 0, false) as u32,
        Sscaled => return round(int(signed.into()), F32, 0, false) as u32,
        // (the nearest float: a quotient by at most 2^16 - 1 is never so near the middle of
        // two that the division in doubles could cross it)
        Unorm => (f64::from(field) / f64::from((1u32 << n) - 1)) as f32,
        Snorm => (f64::from(signed) / f64::from((1u32 << (n - 1)) - 1)).max(-1.0) as f32,
        Float => {
            let f = match n {
                32 => return field,
                16 => F16,
                // Five bits of exponent as a half's, no sign, and the rest of the fraction.
                _ => Fmt { p: n - 4, ..F16 },
            };
            return round(value(field.into(), f, false), F32, 0, false) as u32;
        }
    };
    x.to_bits()
}

#[test]
fn elements_of_every_kind_read_as_their_values() {
    let read = |n: u32, bytes: &[u8]| Format::of(n).unwrap().read(bytes);
    let f = |x: f32| Some(x.to_bits());
    assert_eq!(read(56, &[0, 255, 51, 128]), [f(0.0), f(1.0), f(0.2), f(128.0 / 255.0)]);
    assert_eq!(read(57, &[0x80, 0x81, 0x7f, 0]), [f(-1.0), f(-1.0), f(1.0), f(0.0)]);
    assert_eq!(read(60, &[1, 2, 3, 255]), [Some(1), Some(2), Some(3), Some(255)]);
    assert_eq!(read(61, &[255, 0, 1, 128]), [Some(u32::MAX), Some(0), Some(1), Some(-128i32 as u32)]);
    assert_eq!(read(29, &[0, 0x3c, 1, 0]), [f(1.0), f(2f32.powi(-24)), None, None]);
    // R10G10B10A2: X in the low bits. R11G11B10: 1.0 in X is exponent 15.
    assert_eq!(read(50, &(3u32 << 30 | 1023).to_le_bytes()), [f(1.0), f(0.0), f(0.0), f(1.0)]);
    assert_eq!(read(36, &(15u32 << 6 | 1 << 11 | 31 << 27).to_le_bytes()), [f(1.0), f(2f32.powi(-20)), f(f32::INFINITY), None]);
    assert_eq!(read(3, &[200]), [f(200.0), None, None, None]);
    assert!(Format::of(0).is_err() && Format::of(30).is_err() && Format::of(78).is_err());
}

#[test]
fn what_is_written_reads_back() {
    for (n, c) in [(77, [1, 2, 3, 4]), (75, [5, 6, 7, 8]), (60, [1, 2, 3, 255]), (71, [0x3f80_0000, 0xc000_0000, 0, 0x3f00_0000])] {
        let f = Format::of(n).unwrap();
        let (bytes, sure) = f.write(c);
        assert!(sure, "format {n}");
        assert_eq!(f.read(&bytes), c.map(Some), "format {n}");
    }
}

#[test]
fn normalised_and_packed_fields_are_written_as_their_nearest_values() {
    let write = |n: u32, c: [f32; 4]| Format::of(n).unwrap().write(c.map(f32::to_bits));
    assert_eq!(write(56, [0.0, 1.0, 0.2, 2.0]), (vec![0, 255, 51, 255], true));
    assert_eq!(write(57, [-1.0, -2.0, 1.0, 0.0]), (vec![0x81, 0x81, 0x7f, 0], true));
    assert_eq!(write(50, [1.0, 0.0, 0.0, 1.0]), ((3u32 << 30 | 1023).to_le_bytes().to_vec(), true));
    // R11G11B10: 1.0 is exponent 15; a value below zero is zero; what is not exact says so
    assert_eq!(write(36, [1.0, -4.0, f32::INFINITY, 0.0]), ((15u32 << 6 | 31 << 27).to_le_bytes().to_vec(), true));
    assert!(!write(36, [1.001, 0.0, 0.0, 0.0]).1);
    // the middle of two steps is nobody's, a fifth from it is
    assert!(!write(1, [127.5 / 255.0, 0.0, 0.0, 0.0]).1);
    assert_eq!(write(1, [127.3 / 255.0, 0.0, 0.0, 0.0]), (vec![127], true));
    // every normalised and scaled field written from what it reads as is itself
    for n in [1, 2, 3, 4, 7, 8, 50, 51, 56, 57, 65, 66] {
        let f = Format::of(n).unwrap();
        for k in 0..256u32 {
            let bytes: Vec<u8> = (0..f.size() as u32).map(|i| (k.wrapping_mul(37).wrapping_add(i * 91) ^ k) as u8).collect();
            let (back, sure) = f.write(f.read(&bytes).map(|x| x.unwrap_or(0)));
            // (the least signed value reads as -1, the next one's)
            assert_eq!(f.read(&back), f.read(&bytes), "format {n}, {bytes:02x?}");
            assert!(sure, "format {n}");
        }
    }
}
