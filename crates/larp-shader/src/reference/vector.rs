//! Vector ALU: VOP1, VOP2, VOPC, VOP3, VOP3P, with SDWA and DPP.

use super::num::{self, F16, F32, F64, Fmt, Num, Whole, add, int, integral, mul, neg, round, to_int, value};
use super::run::{EXEC, Machine, R, Wave, inline_f32};
use super::scalar::{compare, index};
use crate::gfx10::{Dpp, Encoding, Instruction, Operand, Valu};

/// How an operand is read: its width, and which constants and modifiers it takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ty {
    B16,
    B32,
    B64,
    F(Fmt),
}

impl Ty {
    fn of(word: &str) -> R<Ty> {
        Ok(match word {
            "f16" => Ty::F(F16),
            "f32" => Ty::F(F32),
            "f64" => Ty::F(F64),
            "b16" | "i16" | "u16" => Ty::B16,
            "b32" | "i32" | "u32" | "i24" | "u24" | "u8" => Ty::B32,
            "b64" | "i64" | "u64" => Ty::B64,
            _ => return Err(format!("an operand of type {word}")),
        })
    }
    fn half(self) -> bool {
        matches!(self, Ty::B16 | Ty::F(F16))
    }
}

/// The types of the sources of `name`.
fn types(name: &str) -> R<[Ty; 3]> {
    let last = name.rsplit('_').next().unwrap_or("");
    Ok(match name {
        // (raw bits, with a float's sign modifiers)
        "v_mov_b32" | "v_cndmask_b32" => [Ty::F(F32); 3],
        "v_ldexp_f32" => [Ty::F(F32), Ty::B32, Ty::B32],
        "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => [Ty::B32, Ty::B64, Ty::B64],
        "v_mad_u32_u16" | "v_mad_i32_i16" => [Ty::B16, Ty::B16, Ty::B32],
        "v_cvt_pk_u8_f32" => [Ty::F(F32), Ty::B32, Ty::B32],
        "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => [Ty::F(F32); 3],
        n if n.contains("_class_") => [Ty::of(last)?, Ty::B32, Ty::B32],
        n if n.starts_with("v_cvt_f32_ubyte") => [Ty::B32; 3],
        // (`v_cvt_<to>_<from>`: the last word is the source's)
        _ => [Ty::of(last)?; 3],
    })
}

/// Whether the result is 16 bits that leave the register's other half as it was.
fn half_result(name: &str) -> bool {
    match name {
        "v_cvt_f16_f32" => true,
        "v_pack_b32_f16" => false,
        n if n.starts_with("v_cvt_") || n.starts_with("v_mad_u32_") || n.starts_with("v_mad_i32_") => false,
        n => ["f16", "b16", "i16", "u16"].iter().any(|t| n.ends_with(t)),
    }
}

/// MODE's rules for a format: round mode, denormal inputs flushed, denormal results flushed.
pub(super) fn rules(mode: u32, f: Fmt) -> (u8, bool, bool) {
    let (r, d) = if f == F32 { (mode & 3, mode >> 4 & 3) } else { (mode >> 2 & 3, mode >> 6 & 3) };
    (r as u8, d & 1 == 0, d & 2 == 0)
}

/// A result before its output modifier, clamp and rounding.
enum Out {
    Bits(u64),
    Float(Num, Fmt),
}

/// Rounds a float result as MODE says, with the output modifier and the clamp.
pub(super) fn finish(mode: u32, x: Num, f: Fmt, omod: u8, clamp: bool) -> u64 {
    let (r, _, flush) = rules(mode, f);
    // (6.2.2: ignored while the mode keeps denormal results or the IEEE bit is set; -0 to +0)
    let scaled = omod != 0 && flush && mode >> 9 & 1 == 0;
    let x = if scaled { num::scale(x, [0, 1, 2, -1][usize::from(omod & 3)]) } else { x };
    let mut bits = round(x, f, r, flush);
    if scaled && f.is_zero(bits) {
        bits = 0;
    }
    if clamp {
        bits = match bits {
            b if f.is_nan(b) => if mode >> 8 & 1 == 1 { 0 } else { b },
            b if b & f.sign() != 0 => 0,
            b => b.min(f.one()),
        };
    }
    bits
}

/// The inline float constant `code` (240 to 248) as a double's bits.
pub(super) fn double(code: u8) -> u64 {
    if code == 248 { 0x3fc4_5f30_6dc9_c882 } else { f64::from(f32::from_bits(inline_f32(code))).to_bits() }
}

/// The inline float constant `code` as an operand of type `ty`.
fn inline(code: u8, ty: Ty) -> R<u64> {
    let single = inline_f32(code);
    Ok(match ty {
        Ty::B32 | Ty::F(F32) => single.into(),
        // (1/2pi is rounded from the exact value in each format)
        Ty::F(F16) if code == 248 => 0x3118,
        Ty::F(F16) => round(value(single.into(), F32, false), F16, 0, false),
        Ty::B64 | Ty::F(_) => double(code),
        Ty::B16 => return Err("a float constant in a 16-bit whole operand".to_owned()),
    })
}

/// The bits of source `op` in `lane`, without selects and modifiers.
fn raw(w: &Wave, op: &Operand, lane: usize, ty: Ty) -> R<u64> {
    Ok(match *op {
        Operand::Vector { reg, dwords } => {
            let lo = u64::from(w.vreg(reg.into())[lane]);
            if dwords == 2 { lo | u64::from(w.vreg(usize::from(reg) + 1)[lane]) << 32 } else { lo }
        }
        Operand::Const(c @ 240..=248) => inline(c, ty)?,
        Operand::Literal(v) if ty == Ty::F(F64) => u64::from(v) << 32,
        ref op => {
            let v = w.scalar(op, false)?;
            if matches!(ty, Ty::B64 | Ty::F(F64)) { v } else { v & 0xffff_ffff }
        }
    })
}

fn sdwa_select(x: u64, sel: u8, signed: bool) -> R<u64> {
    let (at, n) = match sel {
        0..=3 => (8 * u32::from(sel), 8),
        4 | 5 => (16 * u32::from(sel - 4), 16),
        6 => return Ok(x),
        _ => return Err("a reserved SDWA select".to_owned()),
    };
    let field = (x >> at & ((1 << n) - 1)) as u32;
    Ok(if signed { ((field << (32 - n)) as i32 >> (32 - n)) as u32 } else { field }.into())
}

/// The lane DPP reads for `lane`: `None` past the end of its row.
fn dpp_lane(d: &Dpp, lane: usize) -> R<Option<usize>> {
    let (row, i) = (lane & !15, lane & 15);
    Ok(Some(match *d {
        Dpp::Lanes { sel, .. } => (lane & !7) + (sel >> (3 * (lane & 7)) & 7) as usize,
        Dpp::Row { ctrl, .. } => {
            let n = usize::from(ctrl & 15);
            match ctrl {
                0..=0xff => (lane & !3) + usize::from(ctrl >> (2 * (lane & 3)) & 3),
                0x101..=0x10f if i + n > 15 => return Ok(None),
                0x101..=0x10f => lane + n,
                0x111..=0x11f if i < n => return Ok(None),
                0x111..=0x11f => lane - n,
                0x121..=0x12f => row + (i + 16 - n) % 16,
                0x140 => row + 15 - i,
                0x141 => (lane & !7) + 7 - (lane & 7),
                _ => return Err(format!("the DPP control {ctrl:#x}")),
            }
        }
    }))
}

/// Writes one lane of a VGPR; a register the wave has not drops the write.
pub(super) fn put(w: &mut Wave, reg: usize, lane: usize, v: u32) {
    if let Some(r) = w.v.get_mut(reg) {
        r[lane] = v;
    }
}

pub(super) fn vgpr(op: Option<Operand>) -> R<(usize, u8)> {
    match op {
        Some(Operand::Vector { reg, dwords }) => Ok((reg.into(), dwords)),
        _ => Err("an operand outside the VGPRs".to_owned()),
    }
}

/// The instructions that move whole lanes; `false` where `name` is none of them.
fn lanes(m: &mut Machine, w: &mut Wave, name: &str, v: &Valu) -> R<bool> {
    let on: Vec<usize> = (0..m.lanes).filter(|&l| w.has(l)).collect();
    match name {
        "v_nop" | "v_pipeflush" | "v_clrexcp" => {}
        "v_readfirstlane_b32" => {
            let x = raw(w, &v.src[0], on.first().copied().unwrap_or(0), Ty::B32)?;
            w.set_op(v.dst, x)?;
        }
        "v_readlane_b32" => {
            let lane = w.scalar(&v.src[1], false)? as usize % m.lanes;
            let x = raw(w, &v.src[0], lane, Ty::B32)?;
            w.set_op(v.dst, x)?;
        }
        "v_writelane_b32" => {
            let lane = w.scalar(&v.src[1], false)? as usize % m.lanes;
            let x = w.scalar(&v.src[0], false)? as u32;
            put(w, vgpr(v.dst)?.0, lane, x);
        }
        "v_permlane16_b32" | "v_permlanex16_b32" => {
            let sel = w.scalar(&v.src[1], false)? & 0xffff_ffff | w.scalar(&v.src[2], false)? << 32;
            let (fi, bound) = (v.opsel & 1 == 1, v.opsel & 2 == 2);
            let (from, to) = (vgpr(Some(v.src[0]))?.0, vgpr(v.dst)?.0);
            let old = *w.vreg(from);
            for &lane in &on {
                let row = lane & !15 ^ if name.contains('x') { 16 } else { 0 };
                let l = row + (sel >> (4 * (lane & 15)) & 15) as usize;
                if fi || w.has(l) {
                    put(w, to, lane, old[l]);
                } else if bound {
                    put(w, to, lane, 0);
                } else {
                    m.open.insert("v_permlane without bound_ctrl reads a lane that is not in EXEC");
                }
            }
        }
        "v_swap_b32" => {
            let (a, b) = (vgpr(v.dst)?.0, vgpr(Some(v.src[0]))?.0);
            for &lane in &on {
                let (x, y) = (w.vreg(a)[lane], w.vreg(b)[lane]);
                put(w, a, lane, y);
                put(w, b, lane, x);
            }
        }
        "v_movrels_b32" | "v_movreld_b32" => {
            let to = vgpr(v.dst)?.0;
            for &lane in &on {
                if name == "v_movrels_b32" {
                    let x = w.vreg(vgpr(Some(v.src[0]))?.0 + index(w))[lane];
                    put(w, to, lane, x);
                } else {
                    let x = raw(w, &v.src[0], lane, Ty::B32)? as u32;
                    put(w, to + index(w), lane, x);
                }
            }
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Where a lane's first source comes from.
enum From {
    Lane(usize),
    Zero,
    /// The lane is left alone.
    Nowhere,
}

fn from_lane(m: &mut Machine, w: &Wave, d: &Dpp, lane: usize) -> R<From> {
    let place = dpp_lane(d, lane)?.filter(|&l| l < m.lanes);
    let (fi, bound) = match *d {
        Dpp::Row { row_mask, bank_mask, bound_ctrl, fi, .. } => {
            if row_mask >> (lane / 16) & 1 == 0 || bank_mask >> (lane / 4 % 4) & 1 == 0 {
                return Ok(From::Nowhere);
            }
            (fi, bound_ctrl)
        }
        Dpp::Lanes { fi, .. } => (fi, true),
    };
    Ok(match place {
        Some(l) if fi || w.has(l) => From::Lane(l),
        _ if bound => From::Zero,
        place => {
            if place.is_some() {
                m.open.insert("DPP16 without bound_ctrl reads a lane that is not in EXEC");
            }
            From::Nowhere
        }
    })
}

/// Source `i` of a lane: the select, then the sign modifiers.
fn source(w: &Wave, v: &Valu, i: usize, lane: usize, zero: bool, ty: Ty) -> R<u64> {
    let op = &v.src[i];
    let mut x = if zero { 0 } else { raw(w, op, lane, ty)? };
    if let Some(d) = &v.sdwa {
        x = sdwa_select(x, d.src_sel[i.min(1)], d.sext >> i & 1 == 1)?;
    } else if v.opsel >> i & 1 == 1 {
        if !ty.half() || !matches!(op, Operand::Vector { .. } | Operand::Scalar { .. }) {
            return Err("op_sel on an operand that is no half".to_owned());
        }
        x >>= 16;
    }
    if ty.half() {
        x &= 0xffff;
    }
    let (abs, negate) = (v.abs >> i & 1 == 1, v.neg >> i & 1 == 1);
    if abs || negate {
        let Ty::F(f) = ty else { return Err("a float's sign modifier on whole numbers".to_owned()) };
        x = if abs { x & !f.sign() } else { x };
        x = if negate { x ^ f.sign() } else { x };
    }
    Ok(x)
}

pub(super) fn alu(m: &mut Machine, w: &mut Wave, inst: &Instruction, name: &str, v: &Valu) -> R<()> {
    if lanes(m, w, name, v)? {
        return Ok(());
    }
    let ty = types(name)?;
    let packed = inst.encoding == Encoding::Vop3p;
    let compares = name.starts_with("v_cmp");
    let mode = w.mode;
    let mut out: Vec<(usize, u64)> = Vec::with_capacity(m.lanes);
    // A mask is written whole: lanes out of EXEC get 0.
    let mut mask = 0u64;
    for lane in 0..m.lanes {
        if !w.has(lane) {
            continue;
        }
        let (from, zero) = match &v.dpp {
            None => (lane, false),
            Some(d) => match from_lane(m, w, d, lane)? {
                From::Lane(l) => (l, false),
                From::Zero => (lane, true),
                From::Nowhere => continue,
            },
        };
        let mut s = [0u64; 3];
        for i in 0..v.src.len().min(3) {
            s[i] = if i == 2 && (name == "v_cndmask_b32" || name.contains("_ci_")) {
                w.scalar(&v.src[i], false)? >> lane & 1
            } else if packed {
                // (halves, signs and all are the operation's)
                raw(w, &v.src[i], lane, ty[i])?
            } else if i == 0 {
                source(w, v, i, from, zero, ty[i])?
            } else {
                source(w, v, i, lane, false, ty[i])?
            };
        }
        if compares {
            mask |= u64::from(test(mode, name, ty[0], s)?) << lane;
            continue;
        }
        let acc = match v.dst {
            Some(Operand::Vector { reg, .. }) => w.vreg(reg.into())[lane],
            _ => 0,
        };
        let r = if packed {
            packed_op(m, mode, name, v, s, acc)?
        } else {
            let (r, c) = op(m, mode, name, s, acc.into(), lane)?;
            mask |= u64::from(c) << lane;
            match r {
                Out::Bits(_) if v.clamp || v.omod != 0 => {
                    return Err("a clamp or output modifier on a result that is no float".to_owned());
                }
                Out::Bits(b) => b,
                Out::Float(x, f) => {
                    let r = finish(mode, x, f, v.omod, v.clamp);
                    // (the modifier on the exact result, or on the one already rounded and
                    // flushed: they part at the ends of the range)
                    let after = value(finish(mode, x, f, 0, false), f, false);
                    if finish(mode, after, f, v.omod, v.clamp) != r {
                        m.open.insert("whether an output modifier comes before the rounding");
                    }
                    r
                }
            }
        };
        if name == "v_fmac_f16" && v.opsel >> 3 & 1 == 1 {
            m.open.insert("which half v_fmac_f16 adds to under op_sel's fourth bit");
        }
        out.push((lane, r));
    }
    if compares {
        let exec = Operand::Scalar { code: EXEC as u8, dwords: if m.wave64 { 2 } else { 1 } };
        return w.set_op(if name.starts_with("v_cmpx") { Some(exec) } else { v.dst }, mask);
    }
    let (reg, dwords) = vgpr(v.dst)?;
    let half = !packed && half_result(name);
    for (lane, r) in out {
        if dwords == 2 {
            put(w, reg, lane, r as u32);
            put(w, reg + 1, lane, (r >> 32) as u32);
            continue;
        }
        let old = w.vreg(reg)[lane];
        let x = r as u32;
        if half && v.sdwa.is_some() && !compares {
            m.open.insert("what a 16-bit result under SDWA leaves in the dword's other half");
        }
        let x = if let Some(d) = v.sdwa.as_ref().filter(|d| d.dst_sel != 6) {
            let (at, n) = match d.dst_sel {
                s @ 0..=3 => (8 * u32::from(s), 8),
                s => (16 * (u32::from(s) & 1), 16),
            };
            let field = (1u32 << n) - 1;
            match d.dst_unused {
                0 => (x & field) << at,
                // (the sign goes up; below the field are zeros)
                1 => (((x << (32 - n)) as i32 >> (32 - n)) as u32) << at,
                _ => old & !(field << at) | (x & field) << at,
            }
        } else if half {
            if v.opsel & 8 != 0 { old & 0xffff | x << 16 } else { old & 0xffff_0000 | x & 0xffff }
        } else {
            x
        };
        put(w, reg, lane, x);
    }
    if v.carry.is_some() {
        w.set_op(v.carry, mask)?;
    }
    Ok(())
}

/// A vector compare of one lane.
fn test(mode: u32, name: &str, ty: Ty, s: [u64; 3]) -> R<bool> {
    let what = name.trim_start_matches("v_cmpx_").trim_start_matches("v_cmp_");
    let Ty::F(f) = ty else { return compare(what, s[0], s[1]) };
    if what.starts_with("class") {
        let (x, neg) = (s[0] & (f.sign() - 1), s[0] & f.sign() != 0);
        let bit = match x {
            x if f.is_nan(x) => u32::from(x >> (f.p - 2) & 1 == 1),
            x if x == f.inf() => if neg { 2 } else { 9 },
            0 => if neg { 5 } else { 6 },
            x if f.is_denormal(x) => if neg { 4 } else { 7 },
            _ => if neg { 3 } else { 8 },
        };
        return Ok(s[1] >> bit & 1 == 1);
    }
    let (_, flush, _) = rules(mode, f);
    let order = if f.is_nan(s[0]) || f.is_nan(s[1]) {
        None
    } else {
        Some(num::cmp(value(s[0], f, flush), value(s[1], f, flush)))
    };
    use std::cmp::Ordering::{Equal, Greater, Less};
    let is = |o| order == Some(o);
    Ok(match what.split('_').next().unwrap_or("") {
        "f" => false,
        "lt" => is(Less),
        "eq" => is(Equal),
        "le" => is(Less) || is(Equal),
        "gt" => is(Greater),
        "lg" => is(Less) || is(Greater),
        "ge" => is(Greater) || is(Equal),
        "o" => order.is_some(),
        "u" => order.is_none(),
        "nge" => !(is(Greater) || is(Equal)),
        "nlg" => !(is(Less) || is(Greater)),
        "ngt" => !is(Greater),
        "nle" => !(is(Less) || is(Equal)),
        "neq" => !is(Equal),
        "nlt" => !is(Less),
        "tru" => true,
        _ => return Err("not in the reference".to_owned()),
    })
}

/// The lesser or the greater as `v_min_f32` and `v_max_f32` pick it, IEEE mode off: the other
/// one beside a NaN, -0 under +0.
fn pick(a: Num, b: Num, max: bool) -> Num {
    use std::cmp::Ordering::Less;
    match (a, b) {
        (Num::Nan, x) | (x, Num::Nan) => x,
        (Num::Fin { neg, m: 0, .. }, Num::Fin { m: 0, .. }) => if neg == max { b } else { a },
        _ => if (num::cmp(a, b) == Less) == max { b } else { a },
    }
}

/// One lane's result and its carry.
fn op(m: &mut Machine, mode: u32, name: &str, s: [u64; 3], acc: u64, lane: usize) -> R<(Out, bool)> {
    let [a, b, c] = s;
    let (x, y, z) = (a as u32, b as u32, c as u32);
    let (i, j, k) = (x as i32, y as i32, z as i32);
    let single = |v: u64| value(v & 0xffff_ffff, F32, rules(mode, F32).1);
    let half = |v: u64| value(v & 0xffff, F16, rules(mode, F16).1);
    let bits = |v: u32| Ok((Out::Bits(v.into()), false));
    let f32_out = |v: Num| Ok((Out::Float(v, F32), false));
    // Conversions and the operations with operands of other types first.
    match name {
        // (the bits, untouched by MODE)
        "v_mov_b32" => return bits(x),
        "v_cndmask_b32" => return bits(if c == 1 { y } else { x }),
        "v_cvt_f32_u32" => return f32_out(int(x.into())),
        "v_cvt_f32_i32" => return f32_out(int(i.into())),
        "v_cvt_f32_f16" => return f32_out(half(a)),
        "v_cvt_f16_f32" => return Ok((Out::Float(single(a), F16), false)),
        "v_cvt_f32_f64" => return f32_out(value(a, F64, rules(mode, F64).1)),
        "v_cvt_u32_f32" => return bits(to_int(single(a), false, 0, u32::MAX.into()) as u32),
        "v_cvt_i32_f32" => return bits(to_int(single(a), false, i32::MIN.into(), i32::MAX.into()) as u32),
        "v_cvt_flr_i32_f32" => return bits(to_int(single(a), true, i32::MIN.into(), i32::MAX.into()) as u32),
        "v_cvt_pkrtz_f16_f32" => {
            let h = |v| round(single(v), F16, 3, rules(mode, F16).2) as u32;
            return bits(h(a) | h(b) << 16);
        }
        "v_cvt_pk_u8_f32" => {
            // (the guide is silent on both: Mesa's README-ISA.md says that it rounds as MODE has it for 32-bit
            // floats and stops at 0 and 255)
            let how = [Whole::Even, Whole::Ceil, Whole::Floor, Whole::Trunc][usize::from(rules(mode, F32).0)];
            let at = 8 * (y & 3);
            let byte = to_int(integral(single(a), how), false, 0, 255) as u32;
            return bits(z & !(255 << at) | byte << at);
        }
        // (a move of bits; whether it flushes a denormal half is not written, and the title's
        // mode keeps them)
        "v_pack_b32_f16" => return bits((a & 0xffff | (b & 0xffff) << 16) as u32),
        n if n.starts_with("v_cvt_f32_ubyte") => {
            let at = 8 * n[15..].parse::<u32>().map_err(|e| e.to_string())?;
            return f32_out(int((x >> at & 255).into()));
        }
        "v_ldexp_f32" => return f32_out(num::scale(single(a), j)),
        "v_lshlrev_b64" => return Ok((Out::Bits(b << (a & 63)), false)),
        "v_lshrrev_b64" => return Ok((Out::Bits(b >> (a & 63)), false)),
        "v_ashrrev_i64" => return Ok((Out::Bits(((b as i64) >> (a & 63)) as u64), false)),
        "v_add_f64" => {
            if rules(mode, F64) != (0, false, false) {
                return Err("doubles in another mode than nearest, denormals kept".to_owned());
            }
            return Ok((Out::Bits((f64::from_bits(a) + f64::from_bits(b)).to_bits()), false));
        }
        "v_add_co_u32" => return Ok((Out::Bits(x.wrapping_add(y).into()), a + b > u32::MAX.into())),
        "v_sub_co_u32" => return Ok((Out::Bits(x.wrapping_sub(y).into()), b > a)),
        "v_subrev_co_u32" => return Ok((Out::Bits(y.wrapping_sub(x).into()), a > b)),
        "v_add_co_ci_u32" => {
            return Ok((Out::Bits(x.wrapping_add(y).wrapping_add(z).into()), a + b + c > u32::MAX.into()));
        }
        "v_sub_co_ci_u32" => return Ok((Out::Bits(x.wrapping_sub(y).wrapping_sub(z).into()), b + c > a)),
        "v_subrev_co_ci_u32" => return Ok((Out::Bits(y.wrapping_sub(x).wrapping_sub(z).into()), a + c > b)),
        "v_mad_u32_u16" => return bits((x & 0xffff).wrapping_mul(y & 0xffff).wrapping_add(z)),
        "v_mad_i32_i16" => return bits((i32::from(x as i16) * i32::from(y as i16)).wrapping_add(k) as u32),
        _ => {}
    }
    if name.ends_with("_f32") {
        let r = float_op(m, mode, name, F32, s.map(single), single(acc))?;
        return f32_out(r);
    }
    if name.ends_with("_f16") {
        let r = float_op(m, mode, name, F16, s.map(half), half(acc))?;
        return Ok((Out::Float(r, F16), false));
    }
    let low24 = |v: i32| v << 8 >> 8;
    // The lanes under this one, as a mask.
    let below = (1u64 << lane) - 1;
    bits(match name {
        "v_and_b32" => x & y,
        "v_or_b32" => x | y,
        "v_xor_b32" => x ^ y,
        "v_xnor_b32" => !(x ^ y),
        "v_not_b32" => !x,
        "v_bfrev_b32" => x.reverse_bits(),
        "v_ffbh_u32" => if x == 0 { u32::MAX } else { x.leading_zeros() },
        "v_ffbl_b32" => if x == 0 { u32::MAX } else { x.trailing_zeros() },
        "v_ffbh_i32" => match (x ^ (i >> 31) as u32).leading_zeros() {
            32 => u32::MAX,
            n => n,
        },
        "v_lshlrev_b32" => y << (x & 31),
        "v_lshrrev_b32" => y >> (x & 31),
        "v_ashrrev_i32" => (j >> (x & 31)) as u32,
        "v_add_nc_u32" | "v_add_nc_i32" => x.wrapping_add(y),
        "v_sub_nc_u32" | "v_sub_nc_i32" => x.wrapping_sub(y),
        "v_subrev_nc_u32" => y.wrapping_sub(x),
        "v_min_i32" => i.min(j) as u32,
        "v_max_i32" => i.max(j) as u32,
        "v_min_u32" => x.min(y),
        "v_max_u32" => x.max(y),
        "v_min3_i32" => i.min(j).min(k) as u32,
        "v_max3_i32" => i.max(j).max(k) as u32,
        "v_med3_i32" => i.max(j).min(i.min(j).max(k)) as u32,
        "v_min3_u32" => x.min(y).min(z),
        "v_max3_u32" => x.max(y).max(z),
        "v_med3_u32" => x.max(y).min(x.min(y).max(z)),
        "v_mul_u32_u24" => (x & 0xff_ffff).wrapping_mul(y & 0xff_ffff),
        "v_mul_hi_u32_u24" => (u64::from(x & 0xff_ffff) * u64::from(y & 0xff_ffff) >> 32) as u32,
        "v_mul_i32_i24" => low24(i).wrapping_mul(low24(j)) as u32,
        "v_mul_hi_i32_i24" => (i64::from(low24(i)) * i64::from(low24(j)) >> 32) as u32,
        "v_mad_u32_u24" => (x & 0xff_ffff).wrapping_mul(y & 0xff_ffff).wrapping_add(z),
        "v_mad_i32_i24" => low24(i).wrapping_mul(low24(j)).wrapping_add(k) as u32,
        "v_mul_lo_u32" | "v_mul_lo_i32" => x.wrapping_mul(y),
        "v_mul_hi_u32" => (a * b >> 32) as u32,
        "v_mul_hi_i32" => (i64::from(i) * i64::from(j) >> 32) as u32,
        "v_bfe_u32" => x >> (y & 31) & ((1 << (z & 31)) - 1),
        "v_bfe_i32" => {
            // (by the field's own sign: the guide's formula shows no extension, its types do. A
            // field past bit 31 ends there: LLVM folds the instruction so for this hardware)
            let (at, n) = (y & 31, z & 31);
            match n {
                0 => 0,
                n if at + n < 32 => (i << (32 - at - n) >> (32 - n)) as u32,
                _ => (i >> at) as u32,
            }
        }
        "v_bfi_b32" => x & y | !x & z,
        "v_bfm_b32" => ((1 << (x & 31)) - 1) << (y & 31),
        "v_alignbit_b32" => ((a << 32 | b) >> (c & 31)) as u32,
        "v_alignbyte_b32" => ((a << 32 | b) >> (8 * (c & 3))) as u32,
        "v_bcnt_u32_b32" => x.count_ones().wrapping_add(y),
        "v_mbcnt_lo_u32_b32" => (x & below as u32).count_ones().wrapping_add(y),
        "v_mbcnt_hi_u32_b32" => (x & (below >> 32) as u32).count_ones().wrapping_add(y),
        "v_lshl_add_u32" => (x << (y & 31)).wrapping_add(z),
        "v_add_lshl_u32" => x.wrapping_add(y) << (z & 31),
        "v_lshl_or_b32" => x << (y & 31) | z,
        "v_and_or_b32" => x & y | z,
        "v_or3_b32" => x | y | z,
        "v_xor3_b32" => x ^ y ^ z,
        "v_xad_u32" => (x ^ y).wrapping_add(z),
        "v_add3_u32" => x.wrapping_add(y).wrapping_add(z),
        "v_sad_u32" => x.abs_diff(y).wrapping_add(z),
        "v_perm_b32" => {
            let bytes = (a << 32 | b).to_le_bytes();
            let sign = |n: usize| if bytes[n] >> 7 == 1 { 255 } else { 0 };
            u32::from_le_bytes(z.to_le_bytes().map(|sel| match sel {
                0..=7 => bytes[usize::from(sel)],
                8..=11 => sign(2 * usize::from(sel - 8) + 1),
                12 => 0,
                _ => 255,
            }))
        }
        "v_lshlrev_b16" => (y & 0xffff) << (x & 15) & 0xffff,
        "v_lshrrev_b16" => (y & 0xffff) >> (x & 15),
        "v_ashrrev_i16" => (i32::from(y as i16) >> (x & 15)) as u32 & 0xffff,
        "v_add_nc_u16" | "v_add_nc_i16" => x.wrapping_add(y) & 0xffff,
        "v_sub_nc_u16" | "v_sub_nc_i16" => x.wrapping_sub(y) & 0xffff,
        "v_mul_lo_u16" => x.wrapping_mul(y) & 0xffff,
        "v_mad_u16" | "v_mad_i16" => x.wrapping_mul(y).wrapping_add(z) & 0xffff,
        "v_max_u16" => x.max(y),
        "v_min_u16" => x.min(y),
        "v_max_i16" => (x as i16).max(y as i16) as u16 as u32,
        "v_min_i16" => (x as i16).min(y as i16) as u16 as u32,
        _ => return Err("not in the reference".to_owned()),
    })
}

/// The operations on singles and on halves.
fn float_op(m: &mut Machine, mode: u32, name: &str, f: Fmt, v: [Num; 3], acc: Num) -> R<Num> {
    let (r, flush_in, flush) = rules(mode, f);
    let [a, b, c] = v;
    let zero = |x: Num| matches!(x, Num::Fin { m: 0, .. });
    // A multiply of its own: rounded, then read again.
    let rounded = |x: Num| value(round(x, f, r, flush), f, flush_in);
    // (DX9: zero times anything is zero, +0)
    let legacy = || if zero(a) || zero(b) { int(0) } else { mul(a, b) };
    let stem = name.trim_start_matches("v_").trim_end_matches("_f32").trim_end_matches("_f16");
    Ok(match stem {
        "add" => add(a, b, r),
        "sub" => add(a, neg(b), r),
        "subrev" => add(b, neg(a), r),
        "mul" => mul(a, b),
        "mul_legacy" => legacy(),
        "fma" | "fmaak" | "fmamk" => add(mul(a, b), c, r),
        "fmac" => add(mul(a, b), acc, r),
        "mad" | "madak" | "madmk" => add(rounded(mul(a, b)), c, r),
        "mac" => add(rounded(mul(a, b)), acc, r),
        "mad_legacy" => add(rounded(legacy()), c, r),
        "mac_legacy" => add(rounded(legacy()), acc, r),
        "min" => pick(a, b, false),
        "max" => pick(a, b, true),
        "min3" => pick(pick(a, b, false), c, false),
        "max3" => pick(pick(a, b, true), c, true),
        "med3" => {
            if v.iter().any(|x| matches!(x, Num::Nan)) {
                return Ok(pick(pick(a, b, false), c, false));
            }
            let top = pick(pick(a, b, true), c, true);
            let is = |x: Num| num::cmp(top, x) == std::cmp::Ordering::Equal;
            if is(a) {
                pick(b, c, true)
            } else if is(b) {
                pick(a, c, true)
            } else {
                pick(a, b, true)
            }
        }
        "floor" => integral(a, Whole::Floor),
        "ceil" => integral(a, Whole::Ceil),
        "trunc" => integral(a, Whole::Trunc),
        "rndne" => integral(a, Whole::Even),
        "fract" => match a {
            Num::Inf(_) | Num::Nan => Num::Nan,
            // (never 1: LLVM takes `min(x - floor(x), the greatest under 1)` as this
            // instruction on this hardware)
            a => match value(round(add(a, neg(integral(a, Whole::Floor)), r), f, r, flush), f, false) {
                x if num::cmp(x, int(1)) != std::cmp::Ordering::Less => value(f.one() - 1, f, false),
                x => x,
            },
        },
        "cubeid" | "cubesc" | "cubetc" | "cubema" => cube(stem, v),
        "rcp" | "rcp_iflag" | "rsq" | "sqrt" | "exp" | "log" | "sin" | "cos" => {
            let (y, exact) = inexact(stem, a);
            if !exact {
                m.open.insert(match stem {
                    "rcp" | "rcp_iflag" => "the last place of v_rcp",
                    "rsq" => "the last place of v_rsq",
                    "sqrt" => "the last place of v_sqrt",
                    "exp" => "the last place of v_exp",
                    "log" => "the last place of v_log",
                    _ => "the last places of v_sin and v_cos",
                });
                return Ok(moved(y, matches!(stem, "sin" | "cos" | "log")));
            }
            y
        }
        _ => return Err("not in the reference".to_owned()),
    })
}

/// `y`, the true value of one of [`inexact`]'s functions, moved by [`num::nudge`] times a last place
/// of a 32-bit float: its own, or (`of_one`, for functions that pass through 0) that of 1 at least.
fn moved(y: Num, of_one: bool) -> Num {
    let (Num::Fin { neg, m, e }, n) = (y, num::nudge()) else { return y };
    if n == 0.0 {
        return y;
    }
    let v = m as f64 * 2f64.powi(e) * if neg { -1.0 } else { 1.0 };
    let size = if of_one { v.abs().max(1.0) } else { v.abs() };
    value((v + n * size * 2f64.powi(-23)).to_bits(), F64, false)
}

/// The functions the hardware gives to about a last place: the true value (by doubles), and
/// whether it is one no table could miss (a special value; a power of two's reciprocal). That
/// the others are exact at powers of two, and the sign of sin's zeros, nothing says.
fn inexact(stem: &str, a: Num) -> (Num, bool) {
    let x = match a {
        Num::Nan => return (Num::Nan, true),
        Num::Inf(n) => if n { f64::NEG_INFINITY } else { f64::INFINITY },
        Num::Fin { neg, m, e } => {
            let v = m as f64 * 2f64.powi(e);
            if neg { -v } else { v }
        }
    };
    let turns = matches!(stem, "sin" | "cos");
    let quarter = turns && (4.0 * x).fract() == 0.0;
    let y = match stem {
        "rcp" | "rcp_iflag" => 1.0 / x,
        "rsq" => 1.0 / if x == 0.0 { x } else { x.sqrt() },
        "sqrt" => x.sqrt(),
        "exp" => x.exp2(),
        "log" => x.log2(),
        // (in turns; a quarter turn is met exactly)
        _ if quarter => {
            let q = (4.0 * (x - x.trunc())) as i32 + i32::from(stem == "cos");
            match q.rem_euclid(4) {
                1 => 1.0,
                3 => -1.0,
                _ if stem == "sin" => 0.0f64.copysign(x),
                _ => 0.0,
            }
        }
        "sin" => (std::f64::consts::TAU * (x - x.trunc())).sin(),
        _ => (std::f64::consts::TAU * (x - x.trunc())).cos(),
    };
    let power = matches!(a, Num::Fin { m, .. } if m.is_power_of_two());
    let whole = matches!(stem, "rcp" | "rcp_iflag") && power;
    (value(y.to_bits(), F64, false), whole || x == 0.0 || !y.is_finite() || x.is_infinite())
}

/// The cube map's face, coordinates and major axis (by the guide's tables).
fn cube(what: &str, [x, y, z]: [Num; 3]) -> Num {
    use std::cmp::Ordering::Less;
    let size = |a: Num| match a {
        Num::Inf(_) => Num::Inf(false),
        Num::Fin { m, e, .. } => Num::Fin { neg: false, m, e },
        Num::Nan => Num::Nan,
    };
    let nan = |a: Num| matches!(a, Num::Nan);
    // (a test with a NaN fails)
    let ge = |a: Num, b: Num| !nan(a) && !nan(b) && num::cmp(size(a), size(b)) != Less;
    let below = |a: Num| !nan(a) && num::cmp(a, int(0)) == Less;
    let flip = |a: Num, yes: bool| if yes { neg(a) } else { a };
    let (major, face) = if ge(z, x) && ge(z, y) {
        (z, 4)
    } else if ge(y, x) {
        (y, 2)
    } else {
        (x, 0)
    };
    let under = below(major);
    match (what, face) {
        ("cubeid", _) => int(face + i64::from(under)),
        ("cubema", _) => num::scale(major, 1),
        ("cubesc", 4) => flip(x, under),
        ("cubesc", 2) => x,
        ("cubesc", _) => flip(z, !under),
        (_, 2) => flip(z, under),
        _ => neg(y),
    }
}

/// VOP3P: two halves at once, or one multiply-add of mixed operands.
fn packed_op(m: &mut Machine, mode: u32, name: &str, v: &Valu, s: [u64; 3], acc: u32) -> R<u64> {
    if let Some(tail) = name.strip_prefix("v_fma_mix") {
        let mut x = [Num::Nan; 3];
        for (i, x) in x.iter_mut().enumerate() {
            let f = if v.opsel_hi >> i & 1 == 1 { F16 } else { F32 };
            let mut b = s[i];
            if f == F16 {
                // The low half is the constant as a half: read off the title's `.. * .. + 1.0` with
                // all three operands halves, where the low bits of an f32 1.0 would be a zero, which
                // has a code of its own. Not measured.
                if let Operand::Const(c @ 240..=248) = v.src[i] {
                    if v.opsel >> i & 1 == 1 {
                        return Err("the high half of a float constant".to_owned());
                    }
                    m.open.insert("a float constant as a half of a mixed multiply-add");
                    const HALVES: [u64; 9] = [0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118];
                    b = HALVES[c as usize - 240];
                }
                b = b >> (16 * (v.opsel >> i & 1)) & 0xffff;
            }
            // (`neg_hi` is the absolute value here)
            b = if v.neg_hi >> i & 1 == 1 { b & !f.sign() } else { b };
            b = if v.neg >> i & 1 == 1 { b ^ f.sign() } else { b };
            *x = value(b, f, rules(mode, f).1);
        }
        let f = if tail == "_f32" { F32 } else { F16 };
        let r = finish(mode, add(mul(x[0], x[1]), x[2], rules(mode, f).0), f, 0, v.clamp);
        return Ok(match tail {
            "_f32" => r,
            "lo_f16" => u64::from(acc & 0xffff_0000) | r,
            _ => u64::from(acc & 0xffff) | r << 16,
        });
    }
    let ty = types(name)?;
    let one = format!("v_{}", name.trim_start_matches("v_pk_"));
    let mut r = 0;
    for h in 0..2 {
        let (sel, sign) = if h == 0 { (v.opsel, v.neg) } else { (v.opsel_hi, v.neg_hi) };
        let mut x = [0; 3];
        for (i, x) in x.iter_mut().enumerate().take(v.src.len()) {
            let mut b = s[i] >> (16 * (sel >> i & 1)) & 0xffff;
            if sign >> i & 1 == 1 {
                let Ty::F(f) = ty[i] else { return Err("a sign on whole halves".to_owned()) };
                b ^= f.sign();
            }
            *x = b;
        }
        let half = match op(m, mode, &one, x, u64::from(acc >> (16 * h) & 0xffff), 0)?.0 {
            Out::Float(y, f) => finish(mode, y, f, 0, v.clamp),
            Out::Bits(_) if v.clamp => return Err("a clamp of whole halves".to_owned()),
            Out::Bits(y) => y,
        };
        r |= (half & 0xffff) << (16 * h);
    }
    Ok(r)
}
