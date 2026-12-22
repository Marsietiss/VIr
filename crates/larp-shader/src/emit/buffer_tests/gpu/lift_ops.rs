//! RECOMP-VS: single operations the lifter lacked (`lift.rs`; its hooks name `ops::`): 64-bit compares and
//! shifts, the first bit from the top, SDWA destinations ([`placed`]), and the operations of [`TAKES`]
//! ([`value`]): bytes packed from floats, cube face coordinates, a register picked by M0, signed products
//! and fields, typed buffer accesses of 16-bit channels ([`d16_store`], [`d16_load`]), `s_mov_b64` of numbers
//! ([`mov64`]). Test code, as `lift.rs`.

use super::{L, M0, R, Refused, View, constant, half, heap, hex, no, num};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{self, Reg};
use crate::native::{ResourceType, RootType};
use crate::resource::{Site, Source};

/// The operations [`value`] writes (one VGPR result).
pub(super) const TAKES: [&str; 12] = [
    "v_cvt_pk_u8_f32",
    "v_cubeid_f32",
    "v_cubesc_f32",
    "v_cubetc_f32",
    "v_cubema_f32",
    "v_movrels_b32",
    "v_mul_i32_i24",
    "v_mad_i32_i24",
    "v_mul_hi_i32",
    "v_bfe_i32",
    "v_bfm_b32",
    "v_xnor_b32",
];

/// A 16-bit result's half of its register (`lower.rs` `write_half`): whether the high one, and whether
/// the other one is kept (else zero). None: a destination the translation refuses.
pub(super) fn half_place(opsel: u8, sdwa: Option<(u8, u8)>) -> Option<(bool, bool)> {
    let high = opsel >> 3 & 1 != 0;
    Some(match sdwa {
        None | Some((4, 2)) => (high, true),
        Some((5, 2)) => (true, true),
        Some((4 | 6, _)) => (high, false),
        Some((5, _)) => (true, false),
        _ => return None,
    })
}

/// The destination registers of `inst` whose old values go into its result: a sum it adds to, the bits
/// a write of part of the register keeps, the registers and lanes a picked write leaves.
pub(super) fn old_reads(inst: &ir::Inst) -> Vec<Reg> {
    let Fields::Valu(v) = &inst.fields else { return Vec::new() };
    let Some(Operand::Vector { reg, .. }) = v.dst else { return Vec::new() };
    let sdwa = v.sdwa.map(|s| (s.dst_sel, s.dst_unused));
    let name = inst.name();
    let kept = match name {
        "v_fmac_f32" | "v_mac_f32" | "v_fmac_f16" | "v_mac_f16" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" | "v_writelane_b32" => true,
        "v_movreld_b32" => return (0..=255 - reg).map(|k| Reg::V(reg + k)).take_while(|&r| inst.write(r).is_some()).collect(),
        _ if name == "v_cvt_f16_f32" || num::one_half(name) => half_place(v.opsel, sdwa).is_some_and(|p| p.1),
        _ => sdwa.is_some_and(|(sel, unused)| sel < 6 && unused == 2),
    };
    if kept { vec![Reg::V(reg)] } else { Vec::new() }
}

/// The old value of the destination of `inst`, 0 where it has none (as the translation).
pub(super) fn old(l: &mut L, inst: &ir::Inst) -> String {
    match old_reads(inst).first().and_then(|&r| inst.read(r)) {
        Some(v) => l.val(v),
        None => "0u".into(),
    }
}

/// The low byte or word of `x` at `sel` of a register (`lower.rs` `place_bits`): the other bits 0, the
/// sign above it (1), or those of `old` (2).
fn place(x: &str, sel: u8, unused: u8, old: &str) -> String {
    let (width, at) = if sel < 4 { (8u32, 8 * u32::from(sel)) } else { (16, 16 * u32::from(sel - 4)) };
    let (left, right) = (32 - width, 32 - width - at);
    match unused {
        1 => format!("uint(int(({x}) << {left}u) >> {right}u)"),
        2 => format!("(({old} & {}) | ((({x}) << {left}u) >> {right}u))", hex(!((((1u64 << width) - 1) as u32) << at))),
        _ => format!("((({x}) << {left}u) >> {right}u)"),
    }
}

/// The result `x` of `inst` as its register takes it: an SDWA destination's byte or word.
pub(super) fn placed(l: &mut L, inst: &ir::Inst, x: String) -> String {
    let Fields::Valu(v) = &inst.fields else { return x };
    match v.sdwa {
        // (a half result is placed by its own operation: `lift_half.rs`, `lift_num.rs`)
        Some(s) if s.dst_sel < 6 => {
            let o = old(l, inst);
            place(&x, s.dst_sel, s.dst_unused, &o)
        }
        _ => x,
    }
}

/// A cube face coordinate (`lower.rs`): the major axis z where |z| is no less than |x| and |y|, else y
/// where |y| is no less than |x|, else x; of `c<t>`, the direction.
fn cube(name: &str, t: usize) -> String {
    let (x, y, z) = (format!("c{t}.x"), format!("c{t}.y"), format!("c{t}.z"));
    let (zv, yv, xv) = match name {
        "v_cubeid_f32" => (format!("({z} < 0.0f ? 5.0f : 4.0f)"), format!("({y} < 0.0f ? 3.0f : 2.0f)"), format!("({x} < 0.0f ? 1.0f : 0.0f)")),
        "v_cubesc_f32" => (format!("({z} < 0.0f ? -{x} : {x})"), x.clone(), format!("({x} < 0.0f ? {z} : -{z})")),
        "v_cubetc_f32" => (format!("(-{y})"), format!("({y} < 0.0f ? -{z} : {z})"), format!("(-{y})")),
        _ => (format!("({z} * 2.0f)"), format!("({y} * 2.0f)"), format!("({x} * 2.0f)")),
    };
    format!("((abs({z}) >= abs({x}) && abs({z}) >= abs({y})) ? {zv} : (abs({y}) >= abs({x}) ? {yv} : {xv}))")
}

/// Integer operations of 32 bits (`lower.rs` `integer`).
fn integers(name: &str, x: &[String]) -> String {
    let low24 = |x: &str| format!("(int({x} << 8u) >> 8)");
    match name {
        "v_mul_i32_i24" => format!("uint({} * {})", low24(&x[0]), low24(&x[1])),
        "v_mad_i32_i24" => format!("uint({} * {}) + {}", low24(&x[0]), low24(&x[1]), x[2]),
        "v_mul_hi_i32" => format!("uint(uint64_t(int64_t(int({})) * int64_t(int({}))) >> 32)", x[0], x[1]),
        // (the width where `bfe_si` has a scalar field's; its low five bits, so never the whole register)
        "v_bfe_i32" => format!("bfe_si({}, ({} & 31u) | (({} & 31u) << 16u))", x[0], x[1], x[2]),
        "v_bfm_b32" => format!("((1u << ({} & 31u)) - 1u) << ({} & 31u)", x[0], x[1]),
        _ => format!("~({} ^ {})", x[0], x[1]),
    }
}

/// Scalar operations (`lower.rs`): the result, and SCC where it is the result's being other than 0.
pub(super) fn scalar(name: &str, x: &[String]) -> Option<(String, Option<String>)> {
    Some(match (name, x) {
        ("s_abs_i32", [a, ..]) => (format!("uint(abs(int({a})))"), Some("nonzero".into())),
        ("s_bfm_b32", [a, b, ..]) => (format!("((1u << ({a} & 31u)) - 1u) << ({b} & 31u)"), None),
        _ => return None,
    })
}

/// The result of an operation of [`TAKES`], as bits.
pub(super) fn value(l: &mut L, s: Site) -> R<String> {
    let inst = l.inst(s);
    let at = inst.machine.offset;
    let name = inst.name();
    let Fields::Valu(v) = &inst.fields else { unreachable!() };
    if v.clamp || v.omod != 0 {
        return no(format!("{at:#x}: {name}: an output modifier"));
    }
    match name {
        "v_mul_i32_i24" | "v_mad_i32_i24" | "v_mul_hi_i32" | "v_bfe_i32" | "v_bfm_b32" | "v_xnor_b32" => {
            if v.abs != 0 || v.neg != 0 {
                return no(format!("{at:#x}: {name} with source modifiers"));
            }
            let xs = (0..if matches!(name, "v_mad_i32_i24" | "v_bfe_i32") { 3 } else { 2 }).map(|k| l.vsrc(inst, k)).collect::<R<Vec<_>>>()?;
            Ok(integers(name, &xs))
        }
        "v_cvt_pk_u8_f32" => {
            if (v.abs | v.neg) >> 1 != 0 {
                return no(format!("{at:#x}: {name} with modifiers of its integers"));
            }
            // (rounded to nearest even, kept in a byte, into byte src1 & 3 of src2)
            let (x, b, d) = (l.fsrc(inst, 0)?, l.vsrc(inst, 1)?, l.vsrc(inst, 2)?);
            let t = l.temp();
            l.line(&format!("uint b{t} = ({b} & 3u) << 3u;"));
            Ok(format!("({d} & ~(0xffu << b{t})) | (uint(min(max(round({x}), 0.0f), 255.0f)) << b{t})"))
        }
        "v_movrels_b32" => {
            if v.abs != 0 || v.neg != 0 {
                return no(format!("{at:#x}: {name} with source modifiers"));
            }
            let Some(&Operand::Vector { reg, .. }) = v.src.first() else {
                return no(format!("{at:#x}: {name}: its source"));
            };
            let m0 = inst.read(Reg::S(M0)).ok_or(Refused(format!("{at:#x}: {name}: M0")))?;
            // (every register from the encoded one to the program's last; past them 0)
            let regs: Vec<_> = (0..=255 - reg).map_while(|k| inst.read(Reg::V(reg + k))).collect();
            let regs: Vec<String> = regs.into_iter().map(|x| l.val(x)).collect();
            let m0 = l.val(m0);
            let (t, n) = (l.temp(), regs.len());
            l.line(&format!("uint v{t}[{n}] = {{ {} }};", regs.join(", ")));
            Ok(format!("({m0} < {n}u ? v{t}[min({m0}, {}u)] : 0u)", n - 1))
        }
        _ => {
            let c = (l.fsrc(inst, 0)?, l.fsrc(inst, 1)?, l.fsrc(inst, 2)?);
            let t = l.temp();
            l.line(&format!("float3 c{t} = float3({}, {}, {});", c.0, c.1, c.2));
            Ok(format!("asuint({})", cube(name, t)))
        }
    }
}

/// `v_lshlrev_b64`, `v_lshrrev_b64`, `v_ashrrev_i64`: a 64-bit value shifted, into two registers.
pub(super) fn shifted(l: &mut L, inst: &ir::Inst, guard: Option<&str>) -> R<()> {
    let at = inst.machine.offset;
    let Fields::Valu(v) = &inst.fields else { unreachable!() };
    let Some(Operand::Vector { reg, .. }) = v.dst else {
        return no(format!("{at:#x}: {}: its result", inst.name()));
    };
    if v.clamp || v.omod != 0 || v.sdwa.is_some() || v.abs & 1 != 0 || v.neg & 1 != 0 {
        return no(format!("{at:#x}: {} with modifiers", inst.name()));
    }
    let (n, x) = (l.vsrc(inst, 0)?, wide(l, inst, 1)?);
    let t = l.temp();
    l.line(&format!("uint64_t q{t} = {};", wide_shift(inst.name(), &x, &n)));
    for (k, part) in [(0, format!("uint(q{t})")), (1, format!("uint(q{t} >> 32)"))] {
        let r = Reg::V(reg + k);
        let Some(w) = inst.write(r) else { continue };
        if !l.need.contains(&w) {
            continue;
        }
        match (guard, inst.read(r)) {
            (Some(g), Some(o)) => l.assign(w, &part, Some((g, o))),
            (Some(_), None) => return no(format!("{at:#x}: {}: a guarded write with no old value", inst.name())),
            // (a variable of its own: the temporary is the block's)
            (None, _) => {
                let name = l.val(w);
                l.line(&format!("{name} = {part};"));
            }
        }
    }
    Ok(())
}

fn wide_shift(name: &str, x: &str, n: &str) -> String {
    match name {
        "v_lshlrev_b64" => format!("{x} << ({n} & 63u)"),
        "v_lshrrev_b64" => format!("{x} >> ({n} & 63u)"),
        _ => format!("uint64_t(int64_t({x}) >> ({n} & 63u))"),
    }
}

/// The 64-bit integer an inline constant is (`lower.rs` `src64`: sign-extended), as HLSL.
fn wide_constant(x: u32) -> String {
    format!("{:#x}ull", i64::from(x as i32) as u64)
}

/// Source `k` of `inst` as a `uint64_t` (`lower.rs` `src64`).
fn wide(l: &mut L, inst: &ir::Inst, k: usize) -> R<String> {
    let at = inst.machine.offset;
    let Fields::Valu(v) = &inst.fields else { unreachable!() };
    if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 || v.sdwa.is_some() || v.dpp.is_some() {
        return no(format!("{at:#x}: {}: modifiers of a 64-bit operand", inst.name()));
    }
    let Some(op) = v.src.get(k) else {
        return no(format!("{at:#x}: no source {k}"));
    };
    match *op {
        Operand::Const(c @ 128..=208) => match constant(c) {
            Some(x) => Ok(wide_constant(x)),
            None => no(format!("{at:#x}: a special source ({c})")),
        },
        // (a float constant's 64-bit form: the translation has two, by its switches)
        Operand::Const(c) => no(format!("{at:#x}: a special source of a 64-bit operation ({c})")),
        Operand::Literal(x) => Ok(format!("{x:#x}ull")),
        Operand::Scalar { code: NULL, .. } => Ok("0ull".into()),
        _ => {
            let (lo, hi) = (l.src(inst, op, 0)?, l.src(inst, op, 1)?);
            Ok(format!("((uint64_t({hi}) << 32) | uint64_t({lo}))"))
        }
    }
}

/// `a <op> b` of 64-bit integers.
fn compared(op: &str, signed: bool, a: &str, b: &str) -> Option<String> {
    let sign = match op {
        "eq" => return Some(format!("({a} == {b})")),
        "ne" | "lg" => return Some(format!("({a} != {b})")),
        "lt" => "<",
        "le" => "<=",
        "gt" => ">",
        "ge" => ">=",
        _ => return None,
    };
    Some(if signed { format!("(int64_t({a}) {sign} int64_t({b}))") } else { format!("({a} {sign} {b})") })
}

/// `v_cmp_<op>_u64` and `_i64` (`lower.rs`).
pub(super) fn compare64(l: &mut L, inst: &ir::Inst, op: &str, signed: bool) -> R<String> {
    let (a, b) = (wide(l, inst, 0)?, wide(l, inst, 1)?);
    compared(op, signed, &a, &b).ok_or(Refused(format!("{:#x}: {}", inst.machine.offset, inst.name())))
}

/// `v_ffbh_u32`, `v_ffbh_i32`: the first set bit (signed: the first bit unlike the sign) counted from
/// the top, -1 for none; HLSL's counts from the bottom.
pub(super) fn first_high(l: &mut L, signed: bool, x: &str) -> String {
    let t = l.temp();
    l.line(&first_high_line(t, signed, x));
    format!("(r{t} == 0xffffffffu ? 0xffffffffu : 31u - r{t})")
}

fn first_high_line(t: usize, signed: bool, x: &str) -> String {
    format!("uint r{t} = uint(firstbithigh({}));", if signed { format!("int({x})") } else { x.to_owned() })
}


/// `buffer_store_format_d16_xyzw` (compute), as the translation has it (`lower.rs` `buffer`, a typed
/// store with `d16`): four 16-bit channels from two registers, low half first, at the element of the
/// index (0 without one). Through a table place the translation names for the host as moving halves
/// (`HostShader::half_views`, `halves.rs`): each channel's 16 bits as they are, through an unsigned
/// handle. Otherwise each half widened as a half float (`f16tof32` is `legacyF16ToF32`), and through a
/// view the program picks from the heap whose host word marks an integer format (`lower.rs`
/// `integer_view`), the 16 bits zero- or sign-extended instead, through the float handle. No offset, as
/// [`L::buffer_store`].
pub(super) fn d16_store(l: &mut L, s: Site) -> R<()> {
    let inst = l.inst(s);
    let name = inst.name();
    let at = inst.machine.offset;
    let Fields::Buffer { data, addr, soffset, offset, offen, idxen, .. } = &inst.fields else { unreachable!() };
    if *offen || *offset != 0 {
        return no(format!("{at:#x}: a typed buffer store at an offset"));
    }
    if !matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128)) {
        return no(format!("{at:#x}: a typed buffer store with a scalar offset"));
    }
    let index = if *idxen {
        let Operand::Vector { reg, .. } = *addr else {
            return no(format!("{at:#x}: a buffer address"));
        };
        let v = inst.read(Reg::V(reg)).ok_or(Refused(format!("{at:#x}: a buffer address")))?;
        l.val(v)
    } else {
        "0u".into()
    };
    let Some(Operand::Vector { reg: dreg, .. }) = *data else {
        return no(format!("{at:#x}: {name}: its data"));
    };
    let mut regs = Vec::new();
    for k in 0..2u8 {
        let v = inst.read(Reg::V(dreg + k)).ok_or(Refused(format!("{at:#x}: {name}: its data")))?;
        regs.push(l.val(v));
    }
    let halves = half_place_of(l, s);
    let picked = heap::picked(l, s);
    let t = l.temp();
    let ch: Vec<String> = (0..4).map(|k| format!("({} >> {}u)", regs[k / 2], 16 * (k % 2))).collect();
    l.typed_ty = if halves { "RWBuffer<uint4>" } else { "RWBuffer<float4>" };
    let view = l.view(s, true);
    l.typed_ty = "Buffer<float4>";
    let View::Typed { handle } = view? else {
        return no(format!("{at:#x}: a typed store through a raw view"));
    };
    let value = if halves {
        format!("uint4({})", ch.iter().map(|c| format!("{c} & 0xffffu")).collect::<Vec<_>>().join(", "))
    } else if picked {
        // (`lower.rs` `integer_view`, `slot_word`: the host's word of the heap slot)
        let w = heap::typed_slot(&handle, at)?;
        let word = heap::slot_word(l, &w);
        l.line(&format!("bool i{t} = ({word} & {:#x}u) != 0u;", crate::emit::shader::VIEW_INTEGER));
        l.line(&format!("bool g{t} = ({word} & {:#x}u) != 0u;", crate::emit::shader::VIEW_SIGNED));
        let one = |c: &String| format!("asfloat(i{t} ? (g{t} ? uint(int({c} << 16u) >> 16) : {c} & 0xffffu) : asuint(f16tof32({c})))");
        format!("float4({})", ch.iter().map(one).collect::<Vec<_>>().join(", "))
    } else {
        format!("float4({})", ch.iter().map(|c| format!("f16tof32({c})")).collect::<Vec<_>>().join(", "))
    };
    let guard = match l.guard_of(s) {
        Some(g) => Some(l.boolean(g)?),
        None => None,
    };
    let line = format!("{handle}[{index}] = {value};");
    match guard {
        Some(g) => l.line(&format!("if ({g}) {line}")),
        None => l.line(&line),
    }
    Ok(())
}


/// `s_mov_b64` of numbers (`lower.rs` `salu64`): each half by itself, a half nothing reads may have no
/// value. An inline integer is sign-extended, a literal zero-extended; a float constant (whose 64-bit
/// form the translation picks by its switches) and a lane mask are refused.
pub(super) fn mov64(l: &mut L, inst: &ir::Inst, dst: &Option<Operand>, src: &[Operand]) -> R<()> {
    let at = inst.machine.offset;
    let Some(Operand::Scalar { code, .. }) = *dst else {
        return no(format!("{at:#x}: s_mov_b64: its result"));
    };
    let Some(op) = src.first() else {
        return no(format!("{at:#x}: s_mov_b64: no source"));
    };
    for h in 0..2u8 {
        let Some(w) = inst.write(Reg::S(code + h)) else { continue };
        if !l.need.contains(&w) {
            continue;
        }
        if l.is_mask(w) {
            return no(format!("{at:#x}: s_mov_b64 of a lane mask"));
        }
        let part = match *op {
            Operand::Scalar { code: NULL, .. } => "0u".to_owned(),
            Operand::Scalar { .. } => l.src(inst, op, h)?,
            Operand::Const(c @ 128..=208) => match constant(c) {
                Some(x) if h == 0 => hex(x),
                Some(x) => hex(if (x as i32) < 0 { u32::MAX } else { 0 }),
                None => return no(format!("{at:#x}: a special source ({c})")),
            },
            Operand::Literal(x) => hex(if h == 0 { x } else { 0 }),
            _ => return no(format!("{at:#x}: s_mov_b64 of a float constant or a special source")),
        };
        l.assign(w, &part, None);
    }
    Ok(())
}


/// The float a `v_mov_b32` or `s_mov_b32` at `d` gives the median `inst` as a constant the translation
/// sees (`lower.rs` `med3_off_zero`, `float_k`: an operand whose value is a constant): an unmodified
/// literal or inline constant, moved with no lane guard (a guarded move is a select there) in the
/// median's own block (from another block the value may come through a phi). None: not known to be.
pub(super) fn moved_constant(l: &L, inst: &ir::Inst, d: Site) -> Option<f32> {
    let here = inst.writes.first().and_then(|w| l.defs.get(&w.1)).map(|s| s.0)?;
    if d.0 != here || l.guard_of(d).is_some() {
        return None;
    }
    let op = match &l.inst(d).fields {
        Fields::Valu(v) if v.abs & 1 == 0 && v.neg & 1 == 0 && !v.clamp && v.omod == 0 && v.sdwa.is_none() && v.dpp.is_none() => v.src.first().copied(),
        Fields::Sop { src, .. } => src.first().copied(),
        _ => None,
    }?;
    match op {
        Operand::Literal(x) => Some(f32::from_bits(x)),
        Operand::Const(c) => constant(c).map(f32::from_bits),
        _ => None,
    }
}


/// The table place (`halves.rs` `table_place`) the buffer instruction at `s` reaches its view through,
/// and whether the translation names it for the host as moving halves (`HostShader::half_views`).
fn half_place_of(l: &L, s: Site) -> bool {
    let place = match l.descs.get(&s) {
        Some(Source::Loaded { load, first }) => l.scalar.get(load).copied().and_then(|a| {
            let rp = l.native.layout.get(a.param)?;
            (rp.root == RootType::Table && a.dynamic.is_none()).then(|| (rp.slot, a.offset / 4 + u32::from(*first)))
        }),
        _ => None,
    };
    place.is_some_and(|p| l.shader.half_views.contains(&p))
}

/// `buffer_load_format_d16_*` (`lower.rs` `buffer`, a typed load with `d16`): two 16-bit channels a
/// register, low half first (an odd last high half 0), at the element of the index. Through a place
/// moving halves the 16 bits of each channel as they are, through an unsigned handle; otherwise each
/// float channel to an f16 to nearest even ([`half::rne`]), and through a view picked from the heap whose
/// host word marks an integer format the channel's low 16 bits instead. A view the layout names
/// writable through a writable handle; no offset (the translation refuses one).
pub(super) fn d16_load(l: &mut L, s: Site) -> R<()> {
    let inst = l.inst(s);
    let name = inst.name();
    let at = inst.machine.offset;
    let Fields::Buffer { data, addr, soffset, offset, offen, idxen, .. } = &inst.fields else { unreachable!() };
    let count: usize = match name.strip_prefix("buffer_load_format_d16_") {
        Some("x") => 1,
        Some("xy") => 2,
        Some("xyz") => 3,
        Some("xyzw") => 4,
        _ => return no(format!("{at:#x}: {name}")),
    };
    if *offen || *offset != 0 || !matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128)) {
        return no(format!("{at:#x}: a typed buffer load at an offset"));
    }
    let index = if *idxen {
        let Operand::Vector { reg, .. } = *addr else {
            return no(format!("{at:#x}: a buffer address"));
        };
        let v = inst.read(Reg::V(reg)).ok_or(Refused(format!("{at:#x}: a buffer address")))?;
        l.val(v)
    } else {
        "0u".into()
    };
    let Some(Operand::Vector { reg: dreg, .. }) = *data else {
        return no(format!("{at:#x}: a buffer result"));
    };
    let regs = count.div_ceil(2);
    let outs: Vec<(ir::Value, Option<ir::Value>)> = (0..regs as u8)
        .map(|k| inst.write(Reg::V(dreg + k)).map(|w| (w, inst.read(Reg::V(dreg + k)))))
        .collect::<Option<Vec<_>>>()
        .ok_or(Refused(format!("{at:#x}: {name}: its results")))?;
    let halves = half_place_of(l, s);
    let picked = heap::picked(l, s);
    let uav = l.descs.get(&s).and_then(|x| l.used_kind_of(x)).is_some_and(|u| u.kind == ResourceType::Uav);
    l.typed_ty = match (halves, uav) {
        (true, true) => "RWBuffer<uint4>",
        (true, false) => "Buffer<uint4>",
        (false, true) => "RWBuffer<float4>",
        (false, false) => "Buffer<float4>",
    };
    let view = l.view(s, true);
    l.typed_ty = "Buffer<float4>";
    let View::Typed { handle } = view? else {
        return no(format!("{at:#x}: a typed load through a raw view"));
    };
    let guard = match l.guard_of(s) {
        Some(g) => Some(l.boolean(g)?),
        None => None,
    };
    if let Some(g) = &guard {
        l.line(&format!("if ({g}) {{"));
        l.depth += 1;
    }
    let t = l.temp();
    let c = ["x", "y", "z", "w"];
    let mut chans = Vec::new();
    if halves {
        l.line(&format!("uint4 t{t} = {handle}[{index}];"));
        chans.extend((0..count).map(|k| format!("(t{t}.{} & 0xffffu)", c[k])));
    } else {
        l.line(&format!("float4 t{t} = {handle}[{index}];"));
        let int = if picked {
            // (`lower.rs` `integer_view`, `slot_word`)
            let w = heap::typed_slot(&handle, at)?;
            let word = heap::slot_word(l, &w);
            Some(format!("(({word} & {:#x}u) != 0u)", crate::emit::shader::VIEW_INTEGER))
        } else {
            None
        };
        for k in 0..count {
            let f = format!("t{t}.{}", c[k]);
            let h = half::rne(l, &f)?;
            chans.push(match &int {
                Some(i) => format!("({i} ? (asuint({f}) & 0xffffu) : {h})"),
                None => h,
            });
        }
    }
    for (k, &(w, _)) in outs.iter().enumerate() {
        if !l.need.contains(&w) {
            continue;
        }
        let x = match chans.get(2 * k + 1) {
            Some(hi) => format!("({} | ({hi} << 16u))", chans[2 * k]),
            None => chans[2 * k].clone(),
        };
        let v = l.val(w);
        l.line(&format!("{v} = {x};"));
    }
    if guard.is_some() {
        l.depth -= 1;
        l.line("} else {");
        l.depth += 1;
        for &(w, old) in &outs {
            if l.need.contains(&w) {
                let Some(o) = old else {
                    return no(format!("{at:#x}: {name}: a guarded load with no old value"));
                };
                let (a, b) = (l.val(w), l.val(o));
                l.line(&format!("{a} = {b};"));
            }
        }
        l.depth -= 1;
        l.line("}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_operands_and_compares_are_the_translations() {
        assert_eq!(wide_constant(3), "0x3ull");
        assert_eq!(wide_constant(u32::MAX), "0xffffffffffffffffull", "an inline -1 is sign-extended");
        assert_eq!(compared("ne", false, "a", "b").as_deref(), Some("(a != b)"));
        assert_eq!(compared("lt", true, "a", "b").as_deref(), Some("(int64_t(a) < int64_t(b))"));
        assert_eq!(compared("ge", false, "a", "b").as_deref(), Some("(a >= b)"));
        assert_eq!(compared("t", false, "a", "b"), None);
        assert_eq!(first_high_line(4, true, "_1"), "uint r4 = uint(firstbithigh(int(_1)));");
    }

    #[test]
    fn small_integer_operations_are_the_translations() {
        let x = ["a".to_owned(), "b".to_owned(), "c".to_owned()];
        assert_eq!(integers("v_mul_i32_i24", &x), "uint((int(a << 8u) >> 8) * (int(b << 8u) >> 8))");
        assert_eq!(integers("v_bfe_i32", &x), "bfe_si(a, (b & 31u) | ((c & 31u) << 16u))");
        assert_eq!(integers("v_bfm_b32", &x), "((1u << (a & 31u)) - 1u) << (b & 31u)");
        assert_eq!(scalar("s_abs_i32", &x).unwrap().1.as_deref(), Some("nonzero"));
        assert_eq!(scalar("s_bfm_b32", &x).unwrap().1, None, "SCC is not written");
        assert!(scalar("s_abs_diff_i32", &x).is_none());
        for name in TAKES {
            assert!(!num::one_half(name), "{name} has two forms");
        }
    }

    #[test]
    fn an_sdwa_destination_places_its_field() {
        assert_eq!(place("a", 1, 0, "o"), "(((a) << 24u) >> 16u)");
        assert_eq!(place("a", 4, 1, "o"), "uint(int((a) << 16u) >> 16u)");
        assert_eq!(place("a", 5, 2, "o"), "((o & 0xffffu) | (((a) << 16u) >> 0u))");
        assert_eq!(half_place(0, None), Some((false, true)));
        assert_eq!(half_place(8, None), Some((true, true)));
        assert_eq!((half_place(0, Some((5, 0))), half_place(0, Some((6, 0))), half_place(0, Some((4, 2)))), (Some((true, false)), Some((false, false)), Some((false, true))));
        assert_eq!(half_place(0, Some((1, 0))), None, "must fail: a byte of a half");
        assert_eq!(wide_shift("v_ashrrev_i64", "x", "n"), "uint64_t(int64_t(x) >> (n & 63u))");
    }
}
