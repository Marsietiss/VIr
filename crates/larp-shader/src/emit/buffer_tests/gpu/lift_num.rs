//! RECOMP-VS: 16-bit arithmetic (`v_*_f16`, `v_pk_*`, `v_*_u16`/`_i16`/`_b16`, compares of halves) and the
//! VGPR writes picked by M0 or by a lane (`v_movreld_b32`, `v_writelane_b32`), each as the translation
//! lowers it (`lower.rs` `valu16_op`, `packed16`, `compare`), step for step, so the native form gives the
//! translation's bits. How a half is narrowed, clamped, rounded to odd and written is RECOMP-1's
//! `lift_half.rs`; what is here is the operations on top. Test code, as `lift.rs`.
//!
//! The host's own half operations (one 16-bit add, product or fused multiply-add) are taken exactly where
//! the translation takes them: to nearest even, no modifiers, `LARP_FP16_FULL` on a host that has them.

use super::{L, M0, R, Refused, half, hex, no, ops};
use crate::gfx10::{Fields, Operand};
use crate::ir::{self, Reg};
use crate::resource::Site;

/// 16-bit operations of one result half with float modifiers: one, two and three sources.
const FLOAT1: [&str; 13] = [
    "v_rcp_f16",
    "v_sqrt_f16",
    "v_rsq_f16",
    "v_log_f16",
    "v_exp_f16",
    "v_fract_f16",
    "v_trunc_f16",
    "v_floor_f16",
    "v_ceil_f16",
    "v_rndne_f16",
    "v_sin_f16",
    "v_cos_f16",
    "v_cvt_f16_u16",
];
const FLOAT2: [&str; 6] = ["v_add_f16", "v_sub_f16", "v_subrev_f16", "v_mul_f16", "v_max_f16", "v_min_f16"];
const FLOAT3: [&str; 7] = ["v_fma_f16", "v_mad_f16", "v_fmac_f16", "v_mac_f16", "v_max3_f16", "v_min3_f16", "v_med3_f16"];
/// 16-bit operations of one integer half, no modifiers.
const INT: [&str; 13] = [
    "v_add_nc_u16",
    "v_sub_nc_u16",
    "v_subrev_nc_u16",
    "v_mul_lo_u16",
    "v_lshlrev_b16",
    "v_lshrrev_b16",
    "v_ashrrev_i16",
    "v_max_u16",
    "v_max_i16",
    "v_min_u16",
    "v_min_i16",
    "v_cvt_u16_f16",
    "v_cvt_i16_f16",
];
/// Operations on both halves of their registers.
const PACKED: [&str; 18] = [
    "v_pk_fma_f16",
    "v_pk_add_f16",
    "v_pk_mul_f16",
    "v_pk_min_f16",
    "v_pk_max_f16",
    "v_pk_mad_u16",
    "v_pk_mad_i16",
    "v_pk_add_u16",
    "v_pk_sub_u16",
    "v_pk_add_i16",
    "v_pk_sub_i16",
    "v_pk_mul_lo_u16",
    "v_pk_lshlrev_b16",
    "v_pk_lshrrev_b16",
    "v_pk_max_u16",
    "v_pk_min_u16",
    "v_pk_max_i16",
    "v_pk_min_i16",
];

/// Whether `name` writes one half of its destination (the other one kept unless SDWA pads it).
pub(super) fn one_half(name: &str) -> bool {
    FLOAT1.contains(&name) || name == "v_cvt_f16_i16" || FLOAT2.contains(&name) || FLOAT3.contains(&name) || INT.contains(&name)
}

/// `lift.rs` `valu`'s hook: `None` where the operation is not one of these.
pub(super) fn valu(l: &mut L, s: Site, data: bool) -> Option<R<()>> {
    let inst = l.inst(s);
    let name = inst.name();
    let run: fn(&mut L, Site, &ir::Inst, Option<&str>) -> R<()> = match name {
        "v_movreld_b32" => written_by_m0,
        "v_writelane_b32" => written_by_lane,
        _ if PACKED.contains(&name) => packed,
        _ if one_half(name) => half_op,
        _ => return None,
    };
    if !data {
        return Some(Ok(()));
    }
    let Fields::Valu(v) = &inst.fields else { return None };
    if v.dpp.is_some() {
        return Some(no(format!("{:#x}: {name} with DPP", inst.machine.offset)));
    }
    // (the lifter's scope of switches is a run's: the levers of halves are read as a whole)
    if crate::emit::ports::scope_active() {
        return Some(no(format!("{:#x}: {name} under a scope of switches", inst.machine.offset)));
    }
    let guard = match l.guard_of(s).map(|g| l.boolean(g)) {
        Some(Ok(g)) => Some(g),
        Some(Err(why)) => return Some(Err(why)),
        None => None,
    };
    Some(run(l, s, inst, guard.as_deref()))
}

/// Source `k` of a 16-bit operation as a float, exactly, with its modifiers (`Lower::half_fsrc`).
pub(super) fn float(l: &mut L, inst: &ir::Inst, k: usize) -> R<String> {
    let Fields::Valu(v) = &inst.fields else { unreachable!() };
    let mut f = format!("f16tof32({})", half::half_src(l, inst, k)?);
    if v.abs >> k & 1 != 0 {
        f = format!("abs({f})");
    }
    if v.neg >> k & 1 != 0 {
        f = format!("(-{f})");
    }
    Ok(half::fl(l, &f))
}

/// Source `k` of a 16-bit compare or operation as an integer (`signed`: an `int`, else a `uint`).
pub(super) fn integer(l: &mut L, inst: &ir::Inst, k: usize, signed: bool) -> R<String> {
    let h = half::half_src(l, inst, k)?;
    Ok(if signed { signed_half(&h) } else { h })
}

fn signed_half(h: &str) -> String {
    format!("(int({h} << 16u) >> 16)")
}

/// `v_cmp_class_f16`: bit k of source 1 tests class k of source 0 (`lift.rs` `fclass`, of a half).
pub(super) fn class(l: &mut L, inst: &ir::Inst) -> R<String> {
    let Fields::Valu(v) = &inst.fields else { unreachable!() };
    let mut x = half::half_src(l, inst, 0)?;
    if v.abs & 1 != 0 {
        x = format!("({x} & 0x7fffu)");
    }
    if v.neg & 1 != 0 {
        x = format!("({x} ^ 0x8000u)");
    }
    let mask = l.vsrc(inst, 1)?;
    let x = half::ui(l, &x);
    let e = half::ui(l, &format!("({x} >> 10u) & 31u"));
    let m = half::ui(l, &format!("{x} & 0x3ffu"));
    let t = half::ui(l, &format!("{e} == 31u ? 9u : ({e} == 0u ? ({m} == 0u ? 6u : 7u) : 8u)"));
    let t = half::ui(l, &format!("({x} >> 15u) != 0u ? 11u - {t} : {t}"));
    let t = half::ui(l, &format!("({e} == 31u && {m} != 0u) ? (({x} & 0x200u) != 0u ? 1u : 0u) : {t}"));
    Ok(format!("((({mask}) >> {t}) & 1u) != 0u"))
}

/// The half `h` (its low 16 bits) in its place of `inst`'s destination (`Lower::write_half`).
fn write_half(l: &mut L, inst: &ir::Inst, h: &str, guard: Option<&str>) -> R<()> {
    let at = inst.machine.offset;
    let Fields::Valu(v) = &inst.fields else { unreachable!() };
    let Some((high, keep)) = ops::half_place(v.opsel, v.sdwa.map(|s| (s.dst_sel, s.dst_unused))) else {
        return no(format!("{at:#x}: {}: an SDWA destination of a 16-bit operation", inst.name()));
    };
    let old = if keep { ops::old(l, inst) } else { "0u".into() };
    half::place(l, inst, &in_half(h, high, &old), guard)
}

fn in_half(h: &str, high: bool, old: &str) -> String {
    match (high, old) {
        (false, "0u") => format!("({h}) & 0xffffu"),
        (true, "0u") => format!("({h}) << 16u"),
        (false, _) => format!("({old} & 0xffff0000u) | (({h}) & 0xffffu)"),
        (true, _) => format!("({old} & 0xffffu) | (({h}) << 16u)"),
    }
}

/// Whether the translation makes a fused multiply-add of halves as one half `FMad`
/// (`Lower::half_fmad_wanted`).
fn fused(m: half::Mode, plain: bool) -> bool {
    use crate::emit::{lower, ports, xcost};
    plain && m.mode16 == Some(0) && ports::fma_precise() && (lower::native_fp16_enabled() || xcost::f16_native() == xcost::F16_NATIVE)
}

/// The bits of `e`, an expression of the host's halves.
fn native(l: &mut L, e: &str) -> String {
    let t = l.temp();
    l.line(&format!("precise float16_t hn{t} = {e};"));
    half::ui(l, &format!("uint(asuint16(hn{t}))"))
}

/// The bits `x` as one of the host's halves.
fn host_half(x: &str) -> String {
    format!("asfloat16(uint16_t({x}))")
}

fn half_mods(x: String, abs: bool, neg: bool) -> String {
    let x = if abs { format!("({x} & 0x7fffu)") } else { x };
    if neg { format!("({x} ^ 0x8000u)") } else { x }
}

/// Of two zeros and NaNs as `lift.rs` `max_min`.
fn max_min(l: &mut L, max: bool, a: &str, b: &str) -> String {
    half::fl(l, &L::max_min(max, a, b))
}

/// `Lower::med3` of values that are no constants to it (a widened half never is one).
fn med3(l: &mut L, at: usize, a: &str, b: &str, c: &str) -> R<String> {
    if crate::emit::lower::host_float_bits() & 4 != 0 {
        return no(format!("{at:#x}: v_med3_f16 under LARP_HOST_FLOAT's clamp"));
    }
    let (lo, hi) = (half::fl(l, &format!("min({a}, {b})")), half::fl(l, &format!("max({a}, {b})")));
    let median = if crate::emit::ports::med3_zero() {
        let top = half::fl(l, &format!("max({hi}, {c})"));
        let (bc, ac, ab) = (max_min(l, true, b, c), max_min(l, true, a, c), max_min(l, true, a, b));
        format!("({top} == {a} ? {bc} : ({top} == {b} ? {ac} : {ab}))")
    } else {
        format!("max({lo}, min({hi}, {c}))")
    };
    Ok(half::fl(l, &format!("(isnan({a}) || isnan({b}) || isnan({c})) ? min({lo}, {c}) : {median}")))
}

/// `Lower::half_sum_odd`: `a + b` rounded to odd.
fn sum_odd(l: &mut L, a: &str, b: &str) -> String {
    let r = half::fl(l, &format!("{a} + {b}"));
    let rest = half::sum_error(l, a, b, &r);
    half::to_odd(l, &r, &rest)
}

/// An f32 result of a 16-bit operation, narrowed as MODE says (`valu16_op` `float_result`): its bits.
/// (With exact halves the output modifier does nothing and the clamp is the half's.)
fn narrowed(l: &mut L, m: half::Mode, f: &str, omod: u8, clamp: bool) -> R<String> {
    let mut f = f.to_owned();
    if omod != 0 && !m.exact {
        f = half::fl(l, &format!("{f} * {}", ["1.0f", "2.0f", "4.0f", "0.5f"][usize::from(omod)]));
    }
    if clamp && !m.exact {
        f = half::fl(l, &format!("saturate({f})"));
    }
    let h = half::narrow(l, m, &f)?;
    Ok(if clamp && m.exact { half::half_clamp(l, &h) } else { h })
}

/// An operation that writes one half of its destination.
fn half_op(l: &mut L, s: Site, inst: &ir::Inst, guard: Option<&str>) -> R<()> {
    let Fields::Valu(v) = &inst.fields else { unreachable!() };
    let (name, at) = (inst.name(), inst.machine.offset);
    if INT.contains(&name) {
        let h = integer_op(l, inst)?;
        return write_half(l, inst, &h, guard);
    }
    let m = half::mode(l, s)?;
    let plain = v.omod == 0 && !v.clamp;
    // (`valu16_op`: one operation of the host's halves)
    if let Some(e) = native_pair(name)
        && crate::emit::lower::native_fp16_enabled()
        && m.mode16 == Some(0)
        && plain
        && v.abs == 0
        && v.neg == 0
    {
        let (a, b) = (host_half(&half::half_src(l, inst, 0)?), host_half(&half::half_src(l, inst, 1)?));
        let h = native(l, &e(&a, &b));
        return write_half(l, inst, &h, guard);
    }
    // (the half a sum is added to: the one of the destination it is written to)
    let sums = matches!(name, "v_fmac_f16" | "v_mac_f16");
    let acc = |l: &mut L| -> R<String> {
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return no(format!("{at:#x}: {name}: an accumulator"));
        };
        let x = l.val(inst.read(Reg::V(reg)).ok_or(Refused(format!("{at:#x}: {name}: an accumulator")))?);
        Ok(if v.opsel >> 3 & 1 != 0 { format!("({x} >> 16u)") } else { format!("({x} & 0xffffu)") })
    };
    if matches!(name, "v_fma_f16" | "v_fmac_f16") && fused(m, m.exact || plain) {
        let mut xs = Vec::new();
        for k in 0..if sums { 2 } else { 3 } {
            let x = half::half_src(l, inst, k)?;
            xs.push(host_half(&half_mods(x, v.abs >> k & 1 != 0, v.neg >> k & 1 != 0)));
        }
        if sums {
            let x = acc(l)?;
            xs.push(host_half(&x));
        }
        let mut h = native(l, &format!("mad({}, {}, {})", xs[0], xs[1], xs[2]));
        if v.clamp {
            h = half::half_clamp(l, &h);
        }
        return write_half(l, inst, &h, guard);
    }
    let r = if FLOAT2.contains(&name) {
        let (a, b) = (float(l, inst, 0)?, float(l, inst, 1)?);
        let odd = m.exact && m.mode16 == Some(3);
        match name {
            "v_add_f16" if odd => sum_odd(l, &a, &b),
            "v_sub_f16" | "v_subrev_f16" if odd => {
                let (a, b) = if name == "v_sub_f16" { (a, b) } else { (b, a) };
                let b = half::fl(l, &format!("-{b}"));
                sum_odd(l, &a, &b)
            }
            "v_add_f16" => half::fl(l, &format!("{a} + {b}")),
            "v_sub_f16" => half::fl(l, &format!("{a} - {b}")),
            "v_subrev_f16" => half::fl(l, &format!("{b} - {a}")),
            "v_mul_f16" => half::fl(l, &format!("{a} * {b}")),
            _ => max_min(l, name == "v_max_f16", &a, &b),
        }
    } else if FLOAT3.contains(&name) {
        let (a, b) = (float(l, inst, 0)?, float(l, inst, 1)?);
        let c = if sums {
            let x = acc(l)?;
            half::fl(l, &format!("f16tof32({x})"))
        } else {
            float(l, inst, 2)?
        };
        match name {
            "v_fma_f16" | "v_fmac_f16" if m.exact => half::fmad_odd(l, m, &a, &b, &c, true),
            "v_max3_f16" | "v_min3_f16" => {
                let t = max_min(l, name == "v_max3_f16", &a, &b);
                max_min(l, name == "v_max3_f16", &t, &c)
            }
            "v_med3_f16" => med3(l, at, &a, &b, &c)?,
            _ => half::fl(l, &format!("mad({a}, {b}, {c})")),
        }
    } else {
        let e = match name {
            "v_cvt_f16_u16" | "v_cvt_f16_i16" => format!("float({})", integer(l, inst, 0, name == "v_cvt_f16_i16")?),
            "v_sin_f16" | "v_cos_f16" => {
                let f = if name == "v_sin_f16" { "sin" } else { "cos" };
                l.trig.insert(f);
                format!("{f}_turns({})", float(l, inst, 0)?)
            }
            "v_fract_f16" => {
                // (never 1.0: the largest half under it there)
                let x = float(l, inst, 0)?;
                let r = half::fl(l, &format!("frac({x})"));
                let (limit, below) = ((1.0f32 - 1.0 / 4096.0).to_bits(), (1.0f32 - 1.0 / 2048.0).to_bits());
                format!("{r} >= asfloat({}) ? asfloat({}) : {r}", hex(limit), hex(below))
            }
            _ => {
                let x = float(l, inst, 0)?;
                unary(name, &x).ok_or(Refused(format!("{at:#x}: {name}")))?
            }
        };
        half::fl(l, &e)
    };
    let h = narrowed(l, m, &r, v.omod, v.clamp)?;
    write_half(l, inst, &h, guard)
}

/// A 16-bit sum, difference or product as one operation of the host's halves.
fn native_pair(name: &str) -> Option<fn(&str, &str) -> String> {
    Some(match name {
        "v_add_f16" | "v_pk_add_f16" => |a, b| format!("{a} + {b}"),
        "v_sub_f16" => |a, b| format!("{a} - {b}"),
        "v_subrev_f16" => |a, b| format!("{b} - {a}"),
        "v_mul_f16" | "v_pk_mul_f16" => |a, b| format!("{a} * {b}"),
        _ => return None,
    })
}

/// The host's own operation of one float for a 16-bit one.
fn unary(name: &str, x: &str) -> Option<String> {
    let f = match name {
        "v_rcp_f16" => return Some(format!("1.0f / {x}")),
        "v_sqrt_f16" => "sqrt",
        "v_rsq_f16" => "rsqrt",
        "v_log_f16" => "log2",
        "v_exp_f16" => "exp2",
        "v_trunc_f16" => "trunc",
        "v_floor_f16" => "floor",
        "v_ceil_f16" => "ceil",
        "v_rndne_f16" => "round",
        _ => return None,
    };
    Some(format!("{f}({x})"))
}

/// An operation of [`INT`]: its result, right in the low 16 bits.
fn integer_op(l: &mut L, inst: &ir::Inst) -> R<String> {
    let Fields::Valu(v) = &inst.fields else { unreachable!() };
    let (name, at) = (inst.name(), inst.machine.offset);
    if v.clamp || v.omod != 0 {
        return no(format!("{at:#x}: {name}: modifiers on a 16-bit integer operation"));
    }
    if matches!(name, "v_cvt_u16_f16" | "v_cvt_i16_f16") {
        // (toward zero, held in the range, a NaN 0)
        let x = float(l, inst, 0)?;
        let (lo, hi) = if name == "v_cvt_u16_f16" { ("0.0f", "65535.0f") } else { ("-32768.0f", "32767.0f") };
        return Ok(half::ui(l, &format!("isnan({x}) ? 0u : uint(int(min(max({x}, {lo}), {hi})))")));
    }
    if v.abs != 0 || v.neg != 0 {
        return no(format!("{at:#x}: {name}: modifiers on a 16-bit integer operation"));
    }
    let signed = name.ends_with("_i16") && name != "v_ashrrev_i16";
    let (a, b) = (integer(l, inst, 0, signed)?, integer(l, inst, 1, signed)?);
    Ok(half::ui(l, &pair16(name.trim_start_matches("v_"), &a, &b).ok_or(Refused(format!("{at:#x}: {name}")))?))
}

/// A 16-bit integer operation of two halves (`uint`s; `int`s for the signed ones, but a shift's).
fn pair16(op: &str, a: &str, b: &str) -> Option<String> {
    Some(match op {
        "add_nc_u16" | "add_u16" | "add_i16" => format!("uint({a} + {b})"),
        "sub_nc_u16" | "sub_u16" | "sub_i16" => format!("uint({a} - {b})"),
        "subrev_nc_u16" => format!("{b} - {a}"),
        "mul_lo_u16" => format!("{a} * {b}"),
        // (source 0 the shift, of four bits)
        "lshlrev_b16" => format!("{b} << ({a} & 15u)"),
        "lshrrev_b16" => format!("{b} >> ({a} & 15u)"),
        "ashrrev_i16" => format!("uint({} >> ({a} & 15u))", signed_half(b)),
        "max_u16" | "max_i16" => format!("uint(max({a}, {b}))"),
        "min_u16" | "min_i16" => format!("uint(min({a}, {b}))"),
        _ => return None,
    })
}

/// A packed operation (`Lower::packed16`): each half as the 16-bit operation makes it.
fn packed(l: &mut L, s: Site, inst: &ir::Inst, guard: Option<&str>) -> R<()> {
    let Fields::Valu(v) = &inst.fields else { unreachable!() };
    let (name, at) = (inst.name(), inst.machine.offset);
    let op = name.trim_start_matches("v_pk_");
    let is_float = op.ends_with("_f16");
    if v.omod != 0 || !is_float && (v.clamp || v.neg != 0 || v.neg_hi != 0) {
        return no(format!("{at:#x}: {name}: modifiers"));
    }
    let n = if matches!(op, "fma_f16" | "mad_u16" | "mad_i16") { 3 } else { 2 };
    let m = if is_float { Some(half::mode(l, s)?) } else { None };
    let mut halves = Vec::new();
    for high in [false, true] {
        let neg = if high { v.neg_hi } else { v.neg };
        let mut xs = Vec::new();
        for k in 0..n {
            // (`packed_src`: op_sel the half the low result reads, op_sel_hi the high one's; an
            // inline float constant is a half to a float operation, its f32 bits to an integer one)
            let op = *v.src.get(k).ok_or(Refused(format!("{at:#x}: {name}: a missing operand")))?;
            let x = if is_float { half::f16_operand(l, inst, &op)? } else { l.src(inst, &op, 0)? };
            let sel = if high { v.opsel_hi } else { v.opsel } >> k & 1 != 0;
            xs.push(if sel { format!("({x} >> 16u)") } else { format!("({x} & 0xffffu)") });
        }
        let h = match m {
            Some(m) => packed_float(l, m, op, &xs, neg, v.neg | v.neg_hi, v.clamp)?,
            None => {
                let signed = op.ends_with("_i16");
                let xs: Vec<String> = xs.iter().map(|x| if signed { signed_half(x) } else { x.clone() }).collect();
                let e = if n == 3 { format!("uint({} * {} + {})", xs[0], xs[1], xs[2]) } else { pair16(op, &xs[0], &xs[1]).ok_or(Refused(format!("{at:#x}: {name}")))? };
                half::ui(l, &format!("({e}) & 0xffffu"))
            }
        };
        halves.push(h);
    }
    half::place(l, inst, &format!("{} | ({} << 16u)", halves[0], halves[1]), guard)
}

/// One half of a packed float operation, its bits (`any_neg`: a negation of either half's sources).
fn packed_float(l: &mut L, m: half::Mode, op: &str, xs: &[String], neg: u8, any_neg: u8, clamp: bool) -> R<String> {
    if op == "fma_f16" && fused(m, m.exact || !clamp) {
        let xs: Vec<String> = xs.iter().enumerate().map(|(k, x)| host_half(&half_mods(x.clone(), false, neg >> k & 1 != 0))).collect();
        let h = native(l, &format!("mad({}, {}, {})", xs[0], xs[1], xs[2]));
        return Ok(if clamp && m.exact { half::half_clamp(l, &h) } else { h });
    }
    if let Some(e) = native_pair(&format!("v_pk_{op}"))
        && crate::emit::lower::native_fp16_enabled()
        && m.mode16 == Some(0)
        && !clamp
        && any_neg == 0
    {
        return Ok(native(l, &e(&host_half(&xs[0]), &host_half(&xs[1]))));
    }
    let mut f = Vec::new();
    for (k, x) in xs.iter().enumerate() {
        let x = format!("f16tof32({x})");
        f.push(half::fl(l, &if neg >> k & 1 != 0 { format!("-{x}") } else { x }));
    }
    let r = match op {
        "add_f16" if m.exact && m.mode16 == Some(3) => sum_odd(l, &f[0], &f[1]),
        "fma_f16" if m.exact => half::fmad_odd(l, m, &f[0], &f[1], &f[2], true),
        "add_f16" => half::fl(l, &format!("{} + {}", f[0], f[1])),
        "mul_f16" => half::fl(l, &format!("{} * {}", f[0], f[1])),
        "min_f16" | "max_f16" => max_min(l, op == "max_f16", &f[0], &f[1]),
        _ => half::fl(l, &format!("mad({}, {}, {})", f[0], f[1], f[2])),
    };
    narrowed(l, m, &r, 0, clamp)
}

/// `v_movreld_b32`: source 0 into the register M0 past the encoded one, of those the program has.
fn written_by_m0(l: &mut L, _: Site, inst: &ir::Inst, guard: Option<&str>) -> R<()> {
    let Fields::Valu(v) = &inst.fields else { unreachable!() };
    let at = inst.machine.offset;
    let Some(Operand::Vector { reg, .. }) = v.dst else {
        return no(format!("{at:#x}: v_movreld_b32: its result"));
    };
    if v.clamp || v.omod != 0 || v.abs != 0 || v.neg != 0 || v.sdwa.is_some() {
        return no(format!("{at:#x}: v_movreld_b32 with modifiers"));
    }
    let m0 = inst.read(Reg::S(M0)).ok_or(Refused(format!("{at:#x}: v_movreld_b32: M0")))?;
    let (m0, x) = (l.val(m0), l.vsrc(inst, 0)?);
    let (m0, x) = (half::ui(l, &m0), half::ui(l, &x));
    for k in 0..=255 - reg {
        let Some(w) = inst.write(Reg::V(reg + k)) else { break };
        if !l.need.contains(&w) {
            continue;
        }
        let old = match inst.read(Reg::V(reg + k)) {
            Some(o) => l.val(o),
            None => "0u".into(),
        };
        let here = match guard {
            Some(g) => format!("({g} && {m0} == {k}u)"),
            None => format!("{m0} == {k}u"),
        };
        l.assign(w, &format!("{here} ? {x} : {old}"), None);
    }
    Ok(())
}

/// `v_writelane_b32`: the lane named takes the scalar, whatever its EXEC bit (`LARP_LANE_EXACT`), so
/// only where every thread is there to take it.
fn written_by_lane(l: &mut L, s: Site, inst: &ir::Inst, guard: Option<&str>) -> R<()> {
    let at = inst.machine.offset;
    let exact = crate::emit::ports::lane_exact();
    if exact && !l.together.get(s.0).copied().unwrap_or(false) {
        return no(format!("{at:#x}: a lane write where not every thread runs"));
    }
    let (x, lane) = (l.vsrc(inst, 0)?, l.vsrc(inst, 1)?);
    let old = ops::old(l, inst);
    let lane = if exact { format!("({lane} & {}u)", l.wave - 1) } else { lane };
    half::place(l, inst, &format!("(_lane == {lane}) ? {x} : {old}"), if exact { None } else { guard })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_go_to_their_half() {
        assert_eq!(in_half("h", false, "0u"), "(h) & 0xffffu");
        assert_eq!(in_half("h", true, "0u"), "(h) << 16u");
        assert_eq!(in_half("h", false, "o"), "(o & 0xffff0000u) | ((h) & 0xffffu)");
        assert_eq!(in_half("h", true, "o"), "(o & 0xffffu) | ((h) << 16u)");
        assert_eq!(half_mods("x".into(), true, true), "((x & 0x7fffu) ^ 0x8000u)");
    }

    #[test]
    fn sixteen_bit_integers_are_the_translations() {
        assert_eq!(pair16("subrev_nc_u16", "a", "b").as_deref(), Some("b - a"));
        assert_eq!(pair16("lshrrev_b16", "a", "b").as_deref(), Some("b >> (a & 15u)"), "source 0 is the shift");
        assert_eq!(pair16("ashrrev_i16", "a", "b").as_deref(), Some("uint((int(b << 16u) >> 16) >> (a & 15u))"));
        assert_eq!(pair16("max_i16", "a", "b").as_deref(), Some("uint(max(a, b))"));
        assert_eq!(pair16("mad_u16", "a", "b"), None, "three sources");
        // must fail: a difference and its reverse are not one
        assert_ne!(pair16("sub_nc_u16", "a", "b"), pair16("subrev_nc_u16", "a", "b"));
    }

    #[test]
    fn every_operation_has_a_form() {
        for name in FLOAT1 {
            let own = matches!(name, "v_fract_f16" | "v_sin_f16" | "v_cos_f16" | "v_cvt_f16_u16");
            assert_eq!(unary(name, "x").is_some(), !own, "{name}");
        }
        for name in INT {
            let own = name.starts_with("v_cvt_");
            assert_eq!(pair16(name.trim_start_matches("v_"), "a", "b").is_some(), !own, "{name}");
        }
        for name in PACKED.iter().filter(|n| !n.ends_with("_f16") && !n.contains("mad")) {
            assert!(pair16(name.trim_start_matches("v_pk_"), "a", "b").is_some(), "{name}");
        }
        assert!(one_half("v_fmac_f16") && one_half("v_cvt_f16_i16") && !one_half("v_pk_add_f16"));
    }
}
