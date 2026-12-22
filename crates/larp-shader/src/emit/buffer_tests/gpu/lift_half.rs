//! RECOMP-1: the 16-bit float operations of the title's 16-bit mesh programs, as the translation
//! lowers them (`lower.rs` `valu16_op`, the `v_fma_mix*` / `v_pack_b32_f16` /
//! `v_cvt_pkrtz_f16_f32` arms of `valu_op`), step for step, so that the native form gives the
//! translation's bits:
//! - `v_cvt_f16_f32`: the output modifier and clamp unless `LARP_HALF_EXACT` (`half_exact`),
//!   then the narrowing (`f16_narrow`), the half's clamp under `LARP_HALF_EXACT`
//!   (`half_clamp`), the half written into the low or high half of the destination, the other
//!   kept (`write_half`, SDWA's word selects too);
//! - `v_fma_mixlo_f16` / `v_fma_mixhi_f16`: sources as `v_fma_mix_f32`'s, the sum a plain
//!   `mad` or under `LARP_HALF_EXACT` rounded to odd (`fmad_odd`; `product_odd` for an added
//!   constant zero under `LARP_HALF_LEAN`; `fmad_odd_at_ties` under `LARP_HALF_TIES`), then
//!   narrowed into one half;
//! - `v_cvt_f32_f16` with an op_sel or a source modifier (the plain one is `lift.rs`'s);
//! - `v_pack_b32_f16`, `v_cvt_pkrtz_f16_f32` (toward zero whatever MODE says).
//!
//! The narrowing is the host's own conversion (`fptrunc` to a `float16_t`, so the file is
//! compiled with `-enable-16bit-types`), with the console's NaN made as `LARP_FP16_NATIVE_CVT`
//! says (`f16_rne`, `f16_rtz`); without that switch (or a host without native halves) the
//! translation narrows by integer steps, which is refused here. MODE's 16-bit round field is
//! followed per block as the translation follows it (`lower::round16`, `round16_after`).
//!
//! Every float step is `precise` (as the translation's are strict: `LARP_FAST_FP` is not
//! taken). Shortcut: the half levers are read from `LARP_XLATE_LOADS` and the two name lists
//! (`LARP_HALF_LEAN`, `LARP_HALF_TIES`) alone, not from `LARP_NATIVE_IR` / `LARP_REG_BUDGET`,
//! whose programs are refused.

use super::{INLINE_F16, L, R, Refused, constant, hex, no};
use crate::gfx10::{Fields, Operand};
use crate::ir::{self, Reg};
use crate::resource::Site;

/// The operations taken here (`v_cvt_f32_f16` only with an op_sel or a modifier).
pub(super) fn takes(inst: &ir::Inst) -> bool {
    let Fields::Valu(v) = &inst.fields else { return false };
    match inst.name() {
        "v_cvt_f16_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" | "v_pack_b32_f16" | "v_cvt_pkrtz_f16_f32" => true,
        "v_cvt_f32_f16" => v.opsel != 0 || v.abs != 0 || v.neg != 0,
        _ => false,
    }
}

/// How the translation rounds halves at an instruction.
#[derive(Clone, Copy)]
pub(super) struct Mode {
    /// MODE's 16-bit round field (0 nearest even, 3 toward zero; none: not known).
    pub(super) mode16: Option<u8>,
    /// `LARP_HALF_EXACT` where the field is known and one of the two (`Lower::half_exact`).
    pub(super) exact: bool,
    /// `LARP_HALF_LEAN` for this program (`LOADS_HALF_LEAN`).
    lean: bool,
    /// `LARP_HALF_TIES` for this program (`LOADS_HALF_TIES`).
    ties: bool,
}

pub(super) fn mode(l: &L, s: Site) -> R<Mode> {
    use crate::emit::xcost;
    for name in ["LARP_NATIVE_IR", "LARP_REG_BUDGET"] {
        if std::env::var(name).is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0") {
            return no(format!("16-bit operations under {name}"));
        }
    }
    let mut m = crate::emit::lower::round16(l.p)[s.0];
    for inst in &l.p.blocks[s.0].insts[..s.1] {
        m = crate::emit::lower::round16_after(inst, m);
    }
    let stage = Some(l.native.stage);
    let lets = !crate::emit::ports::scope_active() || crate::emit::ports::scope_admits(l.hash, stage);
    let loads = xcost::parse_loads(crate::word_or_default("LARP_XLATE_LOADS").as_deref());
    let lean = (loads & xcost::LOADS_HALF_LEAN != 0 || xcost::half_lean_names(l.hash, stage)) && m == Some(0);
    let ties = loads & xcost::LOADS_HALF_TIES != 0 || xcost::half_ties_names(l.hash, stage);
    let exact = crate::emit::ports::half_exact_raw() && lets && matches!(m, Some(0 | 3));
    Ok(Mode { mode16: m, exact, lean, ties })
}

pub(super) fn fl(l: &mut L, e: &str) -> String {
    let t = l.temp();
    l.line(&format!("precise float hf{t} = {e};"));
    format!("hf{t}")
}

pub(super) fn ui(l: &mut L, e: &str) -> String {
    let t = l.temp();
    l.line(&format!("uint hu{t} = {e};"));
    format!("hu{t}")
}

fn bo(l: &mut L, e: &str) -> String {
    let t = l.temp();
    l.line(&format!("bool hb{t} = {e};"));
    format!("hb{t}")
}

/// `f` (a float) as an f16 in the low bits, to nearest even on NVIDIA: the host's `fptrunc`,
/// the console's NaN beside it (`Lower::f16_rne`).
pub(super) fn rne(l: &mut L, f: &str) -> R<String> {
    use crate::emit::lower::{native_fp16_cvt, native_fp16_fast_nans, native_fp16_lean_nans};
    if !native_fp16_cvt() {
        return no("a 16-bit narrowing without the host's conversion (LARP_FP16_NATIVE_CVT, LARP_FP16_FULL)");
    }
    let x = ui(l, &format!("asuint({f})"));
    let r = ui(l, &format!("uint(asuint16((float16_t){f}))"));
    if native_fp16_fast_nans() {
        return Ok(r);
    }
    if native_fp16_lean_nans() {
        // (`Bfi(10, 0, x >> 13 | 0x200, x >> 16)`)
        let nan = ui(l, &format!("(({x} >> 16u) & 0xfc00u) | ((({x} >> 13u) | 0x200u) & 0x3ffu)"));
        return Ok(ui(l, &format!("isnan({f}) ? {nan} : {r}")));
    }
    let nan = ui(l, &format!("(({x} >> 13u) & 0x3ffu) | 0x7e00u | (({x} >> 16u) & 0x8000u)"));
    Ok(ui(l, &format!("(({x} & 0x7fffffffu) > 0x7f800000u) ? {nan} : {r}")))
}

/// `f` as an f16 toward zero: [`rne`] one step back where it went away from zero
/// (`Lower::f16_rtz`).
fn rtz(l: &mut L, f: &str) -> R<String> {
    let x = ui(l, &format!("asuint({f})"));
    let r = rne(l, f)?;
    let wide = ui(l, &format!("asuint(float(asfloat16(uint16_t({r}))))"));
    let mut away = format!("(({wide} & 0x7fffffffu) > ({x} & 0x7fffffffu))");
    if !crate::emit::lower::native_fp16_fast_nans() {
        away = format!("({away} && (({x} & 0x7fffffffu) <= 0x7f800000u))");
    }
    let away = bo(l, &away);
    Ok(ui(l, &format!("{r} - ({away} ? 1u : 0u)")))
}

/// `Lower::f16_narrow`: toward zero where MODE says so, else to nearest even.
pub(super) fn narrow(l: &mut L, m: Mode, f: &str) -> R<String> {
    if m.mode16 == Some(3) { rtz(l, f) } else { rne(l, f) }
}

/// `f` (a float expression) narrowed to an f16 at site `s` as the translation narrows there
/// (`Lower::f16_narrow`): for the pixel stage's 16-bit interpolation (`lift_draw.rs`).
pub(super) fn narrow_at(l: &mut L, s: Site, f: &str) -> R<String> {
    let m = mode(l, s)?;
    let f = fl(l, f);
    narrow(l, m, &f)
}

/// `Lower::half_clamp`: to [0, 1] on the half's bits, a NaN and a negative to +0.
pub(super) fn half_clamp(l: &mut L, h: &str) -> String {
    let x = ui(l, &format!("{h} > 0x3c00u ? 0x3c00u : {h}"));
    ui(l, &format!("{h} > 0x7c00u ? 0u : {x}"))
}

/// `Lower::off_zero`: less or greater than zero (no for a NaN).
fn off_zero(l: &mut L, x: &str) -> String {
    bo(l, &format!("({x} < 0.0f) || ({x} > 0.0f)"))
}

/// `Lower::sum_error`: what `s`, the f32 sum of `a` and `b`, lacks of the exact one.
pub(super) fn sum_error(l: &mut L, a: &str, b: &str, s: &str) -> String {
    let t = fl(l, &format!("{s} - {a}"));
    let u = fl(l, &format!("{s} - {t}"));
    let a = fl(l, &format!("{a} - {u}"));
    let b = fl(l, &format!("{b} - {t}"));
    fl(l, &format!("{a} + {b}"))
}

/// `Lower::to_odd`: `r` moved to its odd neighbour on the side of `rest` where it is even and
/// inexact (neither 0 nor infinite nor a NaN).
pub(super) fn to_odd(l: &mut L, r: &str, rest: &str) -> String {
    let off = off_zero(l, rest);
    let x = ui(l, &format!("asuint({r})"));
    let step = ui(l, &format!("int({x} ^ asuint({rest})) < 0 ? 0xffffffffu : 1u"));
    let go = bo(l, &format!("{off} && (({x} & 1u) == 0u) && ((({x} & 0x7fffffffu) - 1u) < 0x7f7fffffu)"));
    fl(l, &format!("asfloat({go} ? {x} + {step} : {x})"))
}

/// `Lower::step_to_odd`: `r` toward zero by one where the exact value lies that way, then its
/// last bit set, where `go` holds.
fn step_to_odd(l: &mut L, r: &str, rest: &str, go: &str) -> String {
    let x = ui(l, &format!("asuint({r})"));
    let y = ui(l, &format!("({x} + uint(int({x} ^ asuint({rest})) >> 31)) | 1u"));
    fl(l, &format!("asfloat({go} ? {y} : {x})"))
}

/// `Lower::to_odd_lean`.
fn to_odd_lean(l: &mut L, r: &str, rest: &str) -> String {
    let off = off_zero(l, rest);
    let go = bo(l, &format!("{off} && (((asuint({r}) & 0x7fffffffu) - 1u) < 0x7f7fffffu)"));
    step_to_odd(l, r, rest, &go)
}

/// `Lower::product_odd`: `a * b + zero` (a constant zero) rounded to odd.
fn product_odd(l: &mut L, a: &str, b: &str, zero: &str) -> String {
    let r = fl(l, &format!("mad({a}, {b}, {zero})"));
    let back = fl(l, &format!("asfloat(0x80000000u) - {r}"));
    let rest = fl(l, &format!("mad({a}, {b}, {back})"));
    let off = off_zero(l, &rest);
    step_to_odd(l, &r, &rest, &off)
}

/// `Lower::fmad_to_odd`: from the rounded sum `r` on.
fn fmad_to_odd(l: &mut L, m: Mode, a: &str, b: &str, acc: &str, r: &str, halves: bool) -> String {
    let p = fl(l, &format!("{a} * {b}"));
    if halves {
        let rest = sum_error(l, &p, acc, r);
        return to_odd(l, r, &rest);
    }
    let np = fl(l, &format!("asfloat(0x80000000u) - {p}"));
    let u2 = fl(l, &format!("mad({a}, {b}, {np})"));
    let a1 = fl(l, &format!("{acc} + {u2}"));
    let z1 = sum_error(l, acc, &u2, &a1);
    let b1 = fl(l, &format!("{p} + {a1}"));
    let b2 = sum_error(l, &p, &a1, &b1);
    let t = fl(l, &format!("{b1} - {r}"));
    let t = fl(l, &format!("{t} + {b2}"));
    let rest = fl(l, &format!("{t} + {z1}"));
    let gone = bo(
        l,
        &format!("({p} == 0.0f) && ((asuint({a}) & 0x7f800000u) != 0u) && ((asuint({b}) & 0x7f800000u) != 0u)"),
    );
    let side = fl(l, &format!("asfloat(((asuint({a}) ^ asuint({b})) & 0x80000000u) | 0x3f800000u)"));
    let rest = fl(l, &format!("{gone} ? {side} : {rest}"));
    if m.lean {
        return to_odd_lean(l, r, &rest);
    }
    let odd = to_odd(l, r, &rest);
    let x = ui(l, &format!("asuint({odd})"));
    let finite = |v: &str| format!("((asuint({v}) & 0x7fffffffu) < 0x7f800000u)");
    let past = bo(
        l,
        &format!("(({x} & 0x7fffffffu) == 0x7f800000u) && {} && {} && {}", finite(a), finite(b), finite(acc)),
    );
    fl(l, &format!("asfloat({past} ? {x} - 1u : {x})"))
}

/// `Lower::fmad_odd`: `a * b + acc` rounded to odd (`halves`: `a` and `b` widened halves).
pub(super) fn fmad_odd(l: &mut L, m: Mode, a: &str, b: &str, acc: &str, halves: bool) -> String {
    let r = fl(l, &format!("mad({a}, {b}, {acc})"));
    if halves || !m.ties {
        return fmad_to_odd(l, m, a, b, acc, &r, halves);
    }
    // `Lower::fmad_odd_at_ties`: worked out only where the low 12 bits are 0 (and not a zero)
    let x = ui(l, &format!("asuint({r})"));
    let tie = bo(l, &format!("(({x} & 0xfffu) == 0u) && (({x} & 0x7fffffffu) != 0u)"));
    let o = fl(l, &r);
    l.line(&format!("[branch] if ({tie}) {{"));
    l.depth += 1;
    let odd = fmad_to_odd(l, m, a, b, acc, &r, false);
    l.line(&format!("{o} = {odd};"));
    l.depth -= 1;
    l.line("}");
    o
}

/// A literal the lifter wrote for a value (`hex`), as the translation's `int_k` sees one.
fn literal(e: &str) -> Option<u32> {
    let body = e.strip_suffix('u')?;
    match body.strip_prefix("0x") {
        Some(h) => u32::from_str_radix(h, 16).ok(),
        None => body.parse().ok(),
    }
}

/// Source `k` as an f32, as the translation's `fsrc` reads it: SDWA's byte or word select
/// (`select_bits`, as `vsrc` gives it), then `FAbs` and the subtraction from -0.
fn fsrc(l: &mut L, inst: &ir::Inst, k: usize) -> R<String> {
    let Fields::Valu(v) = &inst.fields else { unreachable!() };
    let mut x = format!("asfloat({})", l.vsrc(inst, k)?);
    if v.abs >> k & 1 != 0 {
        x = format!("abs({x})");
    }
    if v.neg >> k & 1 != 0 {
        x = format!("(-{x})");
    }
    Ok(x)
}

/// An f16 operand's bits (`Lower::f16_operand`: the inline float constants as halves).
pub(super) fn f16_operand(l: &mut L, inst: &ir::Inst, op: &Operand) -> R<String> {
    match *op {
        Operand::Const(c @ 240..=248) => Ok(hex(INLINE_F16[usize::from(c - 240)])),
        _ => l.src(inst, op, 0),
    }
}

/// Source `k` of a 16-bit operation, its half (`Lower::half_src`: op_sel or SDWA's word),
/// in the low 16 bits.
pub(super) fn half_src(l: &mut L, inst: &ir::Inst, k: usize) -> R<String> {
    let Fields::Valu(v) = &inst.fields else { unreachable!() };
    let at = inst.machine.offset;
    let op = *v.src.get(k).ok_or(Refused(format!("{at:#x}: a missing operand")))?;
    let mut high = v.opsel >> k & 1 != 0;
    if let Some(sd) = v.sdwa {
        match sd.src_sel.get(k).copied().unwrap_or(6) {
            4 | 6 => {}
            5 => high = true,
            _ => return no(format!("{at:#x}: a byte select on a 16-bit operation")),
        }
    }
    let x = f16_operand(l, inst, &op)?;
    Ok(if high { format!("(({x} >> 16u) & 0xffffu)") } else { format!("({x} & 0xffffu)") })
}

/// The written register's value, its old value, and the guard: the caller assigns.
pub(super) fn place(l: &mut L, inst: &ir::Inst, expr: &str, guard: Option<&str>) -> R<()> {
    let at = inst.machine.offset;
    let outs = L::outs(inst);
    let [(w, old)] = outs[..] else {
        return no(format!("{at:#x}: {}: {} results", inst.name(), outs.len()));
    };
    match (guard, old) {
        (Some(g), Some(o)) => l.assign(w, expr, Some((g, o))),
        (Some(_), None) => return no(format!("{at:#x}: {}: a guarded write with no old value", inst.name())),
        (None, _) => l.assign(w, expr, None),
    }
    Ok(())
}

/// The destination register's value before `inst` (`0u`: none of its own, as the
/// translation's `write_half` keeps zero).
fn old_of(l: &mut L, inst: &ir::Inst, reg: u8) -> String {
    match inst.read(Reg::V(reg)) {
        Some(o) => l.val(o),
        None => "0u".into(),
    }
}

/// `lift.rs` `need_operands`' hook: the destination's old value a 16-bit write keeps the other
/// half of (`write_half`; an interpolation's op_sel picks the half too), which is no operand.
pub(super) fn kept(inst: &ir::Inst) -> Option<ir::Value> {
    let name = inst.name();
    let keeps = match (name, &inst.fields) {
        ("v_cvt_f16_f32", Fields::Valu(v)) => !v.sdwa.is_some_and(|sd| sd.dst_unused != 2),
        ("v_fma_mixlo_f16" | "v_fma_mixhi_f16", _) => true,
        (_, Fields::Valu(_)) => name.starts_with("v_interp_") && name.ends_with("_f16") && name != "v_interp_p1ll_f16",
        _ => false,
    };
    if !keeps {
        return None;
    }
    match L::outs(inst)[..] {
        [(_, old)] => old,
        _ => None,
    }
}

/// `lift.rs` `valu`'s hook: `None` where [`takes`] says no.
pub(super) fn valu(l: &mut L, s: Site, data: bool) -> Option<R<()>> {
    let inst = l.inst(s);
    if !takes(inst) {
        return None;
    }
    if !data {
        return Some(Ok(()));
    }
    Some(op(l, s, inst))
}

fn op(l: &mut L, s: Site, inst: &ir::Inst) -> R<()> {
    let Fields::Valu(v) = &inst.fields else { unreachable!() };
    let name = inst.name();
    let at = inst.machine.offset;
    if v.dpp.is_some() {
        return no(format!("{at:#x}: {name} with DPP"));
    }
    let m = mode(l, s)?;
    let guard = match l.guard_of(s) {
        Some(g) => Some(l.boolean(g)?),
        None => None,
    };
    let guard = guard.as_deref();
    let Some(Operand::Vector { reg, .. }) = v.dst else {
        return no(format!("{at:#x}: {name}: a result outside a VGPR"));
    };
    match name {
        "v_cvt_f32_f16" => {
            if v.clamp || v.omod != 0 || v.sdwa.is_some() {
                return no(format!("{at:#x}: {name} with clamp, an output modifier or SDWA"));
            }
            let mut f = format!("f16tof32({})", half_src(l, inst, 0)?);
            if v.abs & 1 != 0 {
                f = format!("abs({f})");
            }
            if v.neg & 1 != 0 {
                f = format!("(-{f})");
            }
            let f = fl(l, &f);
            place(l, inst, &format!("asuint({f})"), guard)
        }
        "v_cvt_f16_f32" => {
            // (`valu16_op`: `fsrc`, then `float_result`)
            let mut f = fsrc(l, inst, 0)?;
            if v.omod != 0 && !m.exact {
                let factor = ["1.0f", "2.0f", "4.0f", "0.5f"][usize::from(v.omod)];
                f = format!("({f}) * {factor}");
            }
            if v.clamp && !m.exact {
                f = format!("saturate({f})");
            }
            let f = fl(l, &f);
            let mut h = narrow(l, m, &f)?;
            if v.clamp && m.exact {
                h = half_clamp(l, &h);
            }
            // (`write_half`: op_sel bit 3 the high half; SDWA's word and what the other keeps)
            let mut high = v.opsel >> 3 & 1 != 0;
            let mut keep = true;
            if let Some(sd) = v.sdwa {
                match (sd.dst_sel, sd.dst_unused) {
                    (4, 2) => {}
                    (5, 2) => high = true,
                    (4 | 6, _) => keep = false,
                    (5, _) => (high, keep) = (true, false),
                    _ => return no(format!("{at:#x}: an SDWA destination of a 16-bit operation")),
                }
            }
            let old = if keep { old_of(l, inst, reg) } else { "0u".into() };
            let e = if high {
                format!("({old} & 0xffffu) | (({h} & 0xffffu) << 16u)")
            } else {
                format!("({old} & 0xffff0000u) | ({h} & 0xffffu)")
            };
            place(l, inst, &e, guard)
        }
        "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
            if v.omod != 0 {
                return no(format!("{at:#x}: {name} with an output modifier"));
            }
            let mut xs = Vec::new();
            let mut adds_zero = false;
            for i in 0..3 {
                let op = *v.src.get(i).ok_or(Refused(format!("{at:#x}: {name}: a missing operand")))?;
                let mut x = if v.opsel_hi >> i & 1 != 0 {
                    let raw = f16_operand(l, inst, &op)?;
                    adds_zero = i == 2 && literal(&raw) == Some(0);
                    let h = if v.opsel >> i & 1 != 0 { format!("({raw} >> 16u)") } else { raw };
                    format!("f16tof32({h})")
                } else {
                    let raw = match op {
                        Operand::Const(c) => hex(constant(c).ok_or(Refused(format!("{at:#x}: a special source ({c})")))?),
                        _ => l.src(inst, &op, 0)?,
                    };
                    adds_zero = i == 2 && literal(&raw).is_some_and(|k| k & 0x7fff_ffff == 0);
                    format!("asfloat({raw})")
                };
                if v.neg_hi >> i & 1 != 0 {
                    x = format!("abs({x})");
                }
                if v.neg >> i & 1 != 0 {
                    x = format!("(-{x})");
                }
                xs.push(fl(l, &x));
            }
            let mut r = if m.exact && adds_zero && m.lean && v.opsel_hi & 3 != 3 {
                product_odd(l, &xs[0], &xs[1], &xs[2])
            } else if m.exact {
                fmad_odd(l, m, &xs[0], &xs[1], &xs[2], v.opsel_hi & 3 == 3)
            } else {
                fl(l, &format!("mad({}, {}, {})", xs[0], xs[1], xs[2]))
            };
            if v.clamp && !m.exact {
                r = fl(l, &format!("saturate({r})"));
            }
            let old = old_of(l, inst, reg);
            let mut h = narrow(l, m, &r)?;
            if v.clamp && m.exact {
                h = half_clamp(l, &h);
            }
            let e = if name == "v_fma_mixhi_f16" {
                format!("({old} & 0xffffu) | ({h} << 16u)")
            } else {
                format!("({old} & 0xffff0000u) | {h}")
            };
            place(l, inst, &e, guard)
        }
        "v_pack_b32_f16" => {
            if v.clamp || v.omod != 0 {
                return no(format!("{at:#x}: {name}: integer output modifiers"));
            }
            let mut halves = Vec::new();
            for k in 0..2 {
                let op = *v.src.get(k).ok_or(Refused(format!("{at:#x}: a missing operand")))?;
                let mut x = f16_operand(l, inst, &op)?;
                if v.opsel >> k & 1 != 0 {
                    x = format!("({x} >> 16u)");
                }
                let mask = if v.abs >> k & 1 != 0 { "0x7fffu" } else { "0xffffu" };
                x = format!("({x} & {mask})");
                if v.neg >> k & 1 != 0 {
                    x = format!("({x} ^ 0x8000u)");
                }
                halves.push(x);
            }
            let e = ui(l, &format!("{} | ({} << 16u)", halves[0], halves[1]));
            place(l, inst, &e, guard)
        }
        "v_cvt_pkrtz_f16_f32" => {
            if v.clamp || v.omod != 0 {
                return no(format!("{at:#x}: {name}: integer output modifiers"));
            }
            let a = fsrc(l, inst, 0)?;
            let b = fsrc(l, inst, 1)?;
            let (a, b) = (fl(l, &a), fl(l, &b));
            let lo = rtz(l, &a)?;
            let hi = rtz(l, &b)?;
            let e = ui(l, &format!("{lo} | ({hi} << 16u)"));
            place(l, inst, &e, guard)
        }
        _ => unreachable!("takes"),
    }
}

#[cfg(test)]
mod tests {
    use super::literal;

    #[test]
    fn literals_read_as_the_lifter_writes_them() {
        assert_eq!(literal("0u"), Some(0));
        assert_eq!(literal("7u"), Some(7));
        assert_eq!(literal("0x80000000u"), Some(0x8000_0000));
        assert_eq!(literal("_12"), None);
        assert_eq!(literal("asfloat(0u)"), None);
    }
}
