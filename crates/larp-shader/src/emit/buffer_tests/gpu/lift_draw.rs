//! RECOMP-1: the lifter's pixel stage, beside its mesh and compute stages (`lift.rs`, AUTOREWRITE's;
//! the hooks there are one line each and name this module). A title pixel program's console code
//! written as native HLSL against its translation's interface (`shaders/replace/README.md`), the
//! same way as there: one thread a pixel, the console's control flow as the structurisation gives
//! it, each vector instruction under its guard. Test code, as `lift.rs`: in no translation and in
//! no key; what it writes derives from the title's programs and stays under `builds\`.
//!
//! What the pixel stage adds:
//! - the inputs as the translation declares them (`ISG1`, each row's interpolation mode from
//!   `PSV0`), as the input struct; an interpolation (`v_interp_p2_f32`, `v_interp_mov_f32` of the
//!   provoking vertex) is the field the host interpolated, as `lower/interp.rs` has it; a first
//!   half (`v_interp_p1_f32`) something else reads is the pair it starts, as there;
//! - SV_Position and the front face as loaded (`lower.rs` `input`, `load_any_input`); a
//!   barycentric i or j read as a value the y or z of SV_Barycentrics of its mode (`barycentric`);
//! - colour exports to the translation's targets (`OSG1`; `lower.rs` `color_outputs`), with the
//!   pipeline's rounding of them (`ports::ExportRounding::cut`): the lifter runs under
//!   `LARP_LIFT_ROUNDING=<cut>-<half>` (hex) for a pipeline that rounds, as the translation of it
//!   is made (`with_export_rounding`); a depth export of channel 0;
//! - a guarded export as the translation takes it (`lower.rs` `export`: the done export, or one
//!   under the done export's guard, discards the lanes outside its guard; others are refused);
//! - a lane that ends where not every way in passed the done export is discarded (`lower.rs`,
//!   `LaneExit::End`, `exported`);
//! - samples with screen derivatives: `Sample`, `SampleBias`, `SampleGrad`, `SampleCmp`, and the
//!   level query (`CalculateLevelOfDetail` and its unclamped form), as the translation's pixel
//!   programs make them (`lower.rs` `image`, opcodes 60, 61, 63, 64, 81): made where the block
//!   runs, the result kept by the guard;
//! - `[earlydepthstencil]` where the translation sets ForceEarlyDepthStencil (`lower.rs`
//!   `early_depth`); a pixel loop's limit (`lower.rs` `iteration_limit`, 128).
//! - a `ds_swizzle_b32` within each quad (no group memory: `lower/lds.rs`) as the translation's
//!   quad operations (`lower.rs` `quad_read`: `QuadReadLaneAt`, `QuadReadAcrossX/Y/Diagonal`, by
//!   the place in the quad taken at the entry).
//! - 16-bit inputs (`lower/interp.rs`): each half where the translation declares it (one a dword,
//!   or two, `packed_half` of `input_packs`), interpolated by the host as a 32-bit float;
//!   `v_interp_p1ll_f16` that float, `v_interp_p2_f16` it narrowed (omod, clamp, then
//!   `lift_half.rs` `narrow_at`, into the half op_sel picks), a flat 32-bit read both halves;
//! - clip and cull distances read as inputs (attribute rows of their own);
//! - inputs read per vertex (`lower/interp.rs` `Weights`): P10 and P20, an interpolation with
//!   computed i or j, an input also interpolated weighed with SV_Barycentrics, each vertex the
//!   constant element's `GetAttributeAtVertex`.
//!
//! Refused, the translation staying the program's form: 32-bit interpolation of a 16-bit input
//! (and 16-bit reads of a 32-bit one), other system inputs, stencil and coverage
//! exports, float targets rounded to halves, a lane's place in its wave or a first-lane read of
//! values the lanes may hold unlike (the host packs pixels into waves its own way), a program
//! the translation lowers in its own way or with rules of its own (`by_hash`), swizzles beyond
//! the quad and DPP.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use super::{L, Mesh, R, Refused, no, signature_rows};
use crate::dxbc::{Container, FourCC};
use crate::emit::ports::ExportRounding;
use crate::gfx10::{Fields, Operand};
use crate::io::{Input, Interp, Io, Target};
use crate::ir::{Inst, Reg, Value};
use crate::native::{NativeProgram, StageIo};
use crate::resource::Site;

/// The pixel samples the lifter writes ([`image`]), beside the level and texel reads `lift.rs`
/// writes for every stage.
pub(super) const SAMPLES: [&str; 11] = [
    "image_sample",
    "image_sample_b",
    "image_sample_d",
    "image_sample_c",
    "image_get_lod",
    "image_sample_lz",
    "image_sample_l",
    "image_gather4_lz",
    "image_sample_c_lz",
    "image_load",
    "image_load_mip",
];

/// An element of the translation's pixel signature (`ISG1` or `OSG1`) as the native declares it:
/// a field of the input struct, or an output parameter.
#[derive(Debug, Clone)]
struct El {
    field: String,
    name: String,
    index: u32,
    /// The D3D system value (0 none, 1 position, 2 / 3 clip / cull distance, 9 front face, 64
    /// target, 65 depth, 67 depth greater-equal, 68 depth less-equal).
    system: u32,
    /// `uint`, `int` or `float`.
    ty: &'static str,
    reg: u32,
    first: u32,
    count: u32,
    /// The interpolation mode (`PSV0`; inputs alone, 0 for outputs).
    interp: u8,
}

impl El {
    fn decl_ty(&self) -> String {
        if self.count == 1 { self.ty.to_owned() } else { format!("{}{}", self.ty, self.count) }
    }

    /// Channel `c` (of the row) of the element named `base` (`_in.<field>` or the output).
    fn channel(&self, base: &str, c: u32) -> String {
        if self.count == 1 { base.to_owned() } else { format!("{base}.{}", ["x", "y", "z", "w"][(c - self.first) as usize]) }
    }

    fn semantic(&self) -> String {
        match self.system {
            1 => "SV_Position".into(),
            9 => "SV_IsFrontFace".into(),
            64 => format!("SV_Target{}", self.index),
            65 => "SV_Depth".into(),
            67 => "SV_DepthGreaterEqual".into(),
            68 => "SV_DepthLessEqual".into(),
            _ => format!("{}{}", self.name, self.index),
        }
    }
}

/// A pixel program's interface and what its exports need, as its translation has them.
#[derive(Default)]
pub(super) struct Ps {
    ins: Vec<El>,
    outs: Vec<El>,
    /// The console's colour slot n: the output (`outs`) its export stores to.
    colors: [Option<usize>; 8],
    rounding: ExportRounding,
    /// Interpolations by site, first halves as the pair they start.
    interps: HashMap<Site, Interp>,
    /// Attribute rows read per vertex (`lower/interp.rs` `per_vertex`).
    per_vertex: HashSet<u8>,
    /// Attribute rows the console holds 16-bit, and whether each packs two a dword.
    half_rows: HashMap<u8, bool>,
    /// The console's input elements and the rows packed two a dword (`lower.rs` `input_packs`),
    /// where each half of a 16-bit row is (`packed_half`).
    in_elements: Vec<crate::emit::container::SigElement>,
    packs: Vec<(u8, Option<u8>)>,
    /// Per block: every way in passed the done export (`lower.rs` `exported`).
    exported: Vec<bool>,
    /// Per block: it has the done export.
    done_in: Vec<bool>,
    early: bool,
    /// The lane's place in its quad is read (`_qpos`, [`quad_read`]).
    quad_pos: bool,
    /// The block being written ([`at_block`]), and each kill's quad answer once made there
    /// ([`quad_live`]).
    cur: usize,
    quad_live: HashMap<crate::ir::Value, String>,
}

/// The group of a pixel program: one wave of pixels, no vertices.
pub(super) fn group(c: &Container, native: &NativeProgram) -> R<Mesh> {
    if !matches!(native.io, StageIo::Ps { .. }) {
        return no("a pixel program without pixel stage data");
    }
    // (`by_hash`: a program the translation lowers in its own way; the lifter follows the
    // ordinary rules and the ones it names alone, as for compute programs)
    let lw = crate::emit::by_hash::lowering(c);
    let own = crate::emit::by_hash::Lowering { counted: lw.counted, rounded_points: lw.rounded_points, ..Default::default() };
    if lw != own {
        return no(format!("a pixel program the translation lowers in its own way ({lw:?})"));
    }
    // (`by_hash` rules, e.g. a swizzle's lanes outside EXEC read as 0: the translation's own)
    if crate::emit::by_hash::rules(c) != Default::default() {
        return no("a pixel program with rules of its own (by_hash)");
    }
    let rounding = crate::emit::ports::export_rounding();
    if rounding.half != 0 {
        return no(format!("float targets rounded to halves ({:#04x})", rounding.half));
    }
    let wave = if native.wave64 { 64 } else { 32 };
    // (the translation's `inputs`: the console's elements, `input_packs` of them)
    let in_elements = match c.part(FourCC::ISG1) {
        Some(p) => crate::emit::signature(p.data).map_err(|e| Refused(format!("the input signature: {e:?}")))?,
        None => Vec::new(),
    };
    let packs = crate::emit::lower::input_packs(&native.io, &in_elements);
    let ps = Ps { rounding, in_elements, packs, ..Default::default() };
    Ok(Mesh { threads: wave, max_v: 0, max_p: 0, stride: 0, compute: None, pixel: Some(Box::new(ps)), rows: None })
}

/// `LARP_LIFT_ROUNDING=<cut>-<half>` (two hex bytes: the pipeline's `ExportRounding`, as a
/// rounded pixel program's saved container is named, `.round-<cut>-<half>.cdxil`); none: the default.
pub(in super::super) fn rounding_from_env() -> ExportRounding {
    rounding_of(&super::env("LARP_LIFT_ROUNDING").unwrap_or_default())
}

fn rounding_of(v: &str) -> ExportRounding {
    let mut it = v.split('-').map(|x| u8::from_str_radix(x.trim(), 16));
    match (it.next(), it.next()) {
        (Some(Ok(cut)), Some(Ok(half))) => ExportRounding { cut, half },
        _ => ExportRounding::default(),
    }
}

/// The interpolation mode as HLSL names it (D3D's `InterpolationMode`).
pub(super) fn modifier(mode: u8) -> &'static str {
    match mode {
        1 => "nointerpolation ",
        3 => "centroid ",
        4 => "noperspective ",
        5 => "noperspective centroid ",
        6 => "sample ",
        7 => "noperspective sample ",
        _ => "",
    }
}

fn type_name(ty: u32, what: &str) -> R<&'static str> {
    match ty {
        1 => Ok("uint"),
        2 => Ok("int"),
        3 => Ok("float"),
        other => no(format!("{what}: component type {other}")),
    }
}

/// The elements of a signature part, with the modes `modes` gives (inputs).
fn elements(part: &[u8], prefix: &str, modes: &HashMap<(bool, u32, u8, u8), u8>, line: &mut String, inputs: bool) -> R<Vec<El>> {
    let mut out = Vec::new();
    for (name, index, system, ty, reg, mask) in signature_rows(part)? {
        let first = u32::from(mask.trailing_zeros() as u8);
        let count = mask.count_ones();
        if mask == 0 || u32::from(mask) >> first != (1 << count) - 1 {
            return no(format!("{prefix} {name}{index}: a mask of gaps ({mask:#x})"));
        }
        if name.ends_with(|c: char| c.is_ascii_digit()) && system == 0 {
            return no(format!("{prefix} {name}{index}: a semantic name ending in a digit"));
        }
        // (SV_Barycentrics, kind 28, is unpacked: PSV0 keys it by its kind, `psv_interps`)
        let key = if inputs && system == 23 { (false, 0, 0, 28) } else { (true, reg, first as u8, 0) };
        let interp = if inputs { modes.get(&key).copied().unwrap_or(0) } else { 0 };
        if inputs {
            let _ = write!(line, "{name}:{index}:{system}:{ty}:{reg}:{mask}:{interp};");
        } else {
            let _ = write!(line, "{name}:{index}:{system}:{ty}:{reg}:{mask};");
        }
        let ty = type_name(ty, &format!("{prefix} {name}{index}"))?;
        // (clip and cull distances read as inputs: attribute rows, `attribute`)
        // (SV_Barycentrics: `lower.rs` `barycentric`'s element, i and j its y and z)
        let known = if inputs { matches!(system, 0 | 1 | 9) || matches!(system, 2 | 3 | 23) && ty == "float" } else { matches!(system, 64 | 65 | 67 | 68) };
        if !known {
            return no(format!("{prefix} {name}{index}: system value {system}"));
        }
        if system == 23 && (first != 0 || count < 3 || out.iter().any(|e: &El| e.system == 23)) {
            return no(format!("{prefix} {name}{index}: barycentrics without i and j, or of a second mode"));
        }
        let field = if system == 23 { format!("bary{index}") } else { format!("{}{reg}_{first}", if inputs { "i" } else { "o" }) };
        out.push(El { field, name, index, system, ty, reg, first, count, interp });
    }
    Ok(out)
}

/// What the pixel stage needs once the structure, the I/O and the shape are known: the
/// translation's signatures, the targets the exports store to, the interpolations, where a lane
/// that ends is discarded. In place of the mesh stage's allocation (a pixel program has none).
pub(super) fn prepare(l: &mut L, io: &Io, allocs: &[Site]) -> R<()> {
    if !allocs.is_empty() {
        return no("a pixel program with an allocation message");
    }
    let StageIo::Ps { inputs, db_shader_control, cb_shader_mask, .. } = &l.native.io else {
        return no("a pixel program without pixel stage data");
    };
    let c = Container::parse(&l.shader.dxil).map_err(|e| Refused(format!("the translation's container: {e:?}")))?;
    let modes = c.part(FourCC::PSV0).and_then(|p| crate::emit::psv_interps(p.data, true)).ok_or(Refused("the translation's PSV0".into()))?;
    let none = HashMap::new();
    let mut in_line = String::from("// SIGNATURE-IN ");
    let mut out_line = String::from("// SIGNATURE ");
    let ins = match c.part(FourCC::ISG1) {
        Some(p) => elements(p.data, "input", &modes, &mut in_line, true)?,
        None => Vec::new(),
    };
    let outs = match c.part(FourCC::OSG1) {
        Some(p) => elements(p.data, "output", &none, &mut out_line, false)?,
        None => Vec::new(),
    };
    let colors = colors(&outs, *cb_shader_mask, &io.exports);
    // (`lower.rs` `early_depth`: tests before the program, where it exports no depth, stencil
    // or coverage)
    const DEPTH_BEFORE_SHADER: u32 = 1 << 12;
    const EXPORTS: u32 = 0b111 | 1 << 8;
    let early = db_shader_control & DEPTH_BEFORE_SHADER != 0 && db_shader_control & EXPORTS == 0 && !outs.iter().any(|o| o.system != 64);
    // the interpolations, first halves as the pair they start (`lower.rs` `interps`)
    let mut interps: HashMap<Site, Interp> = io.interps.iter().cloned().collect();
    for (_, i) in &io.interps {
        if let Interp::Interpolated { first, .. } = i {
            for s in first {
                interps.entry(*s).or_insert_with(|| i.clone());
            }
        }
    }
    let interpolated = |row: u8| io.interps.iter().any(|(_, i)| matches!(i, Interp::Interpolated { attribute, .. } | Interp::Weighted { attribute } if attribute.row == row));
    let per_vertex: HashSet<u8> = io
        .interps
        .iter()
        .filter_map(|(_, i)| match *i {
            Interp::Weighted { attribute } => Some(attribute.row),
            Interp::Vertex { attribute, vertex } if vertex != 2 && interpolated(attribute.row) => Some(attribute.row),
            _ => None,
        })
        .collect();
    let half_rows: HashMap<u8, bool> = inputs.iter().filter(|i| i.fp16).map(|i| (i.row, i.pack2)).collect();
    // where a lane that ends is discarded (`lower.rs`: in the order the translation makes its
    // blocks, a block is exported where every way in comes from one that is or has the done export)
    let n = l.p.blocks.len();
    let done_in: Vec<bool> = (0..n).map(|b| (0..l.p.blocks[b].insts.len()).any(|i| l.exports.get(&(b, i)).is_some_and(|e| e.done))).collect();
    let preds: Vec<Vec<usize>> = l.p.blocks.iter().map(|b| b.preds.clone()).collect();
    let exported = exported(&l.order, &preds, &done_in);
    l.signature = format!("{out_line}\n{in_line}");
    let ps = l.m.pixel.as_mut().ok_or(Refused("not a pixel program".into()))?;
    ps.ins = ins;
    ps.outs = outs;
    ps.colors = colors;
    ps.interps = interps;
    ps.per_vertex = per_vertex;
    ps.half_rows = half_rows;
    ps.exported = exported;
    ps.done_in = done_in;
    ps.early = early;
    Ok(())
}

/// The output each colour slot stores to (`lower.rs` `color_outputs`): slot n to the target of
/// row n, or, where the program exports to slots 0..k and the mask names k targets, to the k named
/// ones in order.
fn colors(outs: &[El], cb_shader_mask: u32, exports: &[crate::io::Export]) -> [Option<usize>; 8] {
    let mut direct = [None; 8];
    for (id, o) in outs.iter().enumerate() {
        if o.system == 64 && o.reg < 8 {
            direct[o.reg as usize].get_or_insert(id);
        }
    }
    let mut compact = [None; 8];
    let mut count = 0;
    for (row, id) in direct.iter().enumerate() {
        if (cb_shader_mask >> (4 * row)) & 0xf != 0 {
            let Some(id) = *id else { return direct };
            compact[count] = Some(id);
            count += 1;
        }
    }
    let mut slots = 0u16;
    for e in exports {
        if let Target::Color(n @ 0..=7) = e.target {
            slots |= 1 << n;
        }
    }
    if slots == (1 << count) - 1 { compact } else { direct }
}

/// Per block, in the order the translation makes them (`order`, reverse post-order), whether every
/// way in comes from a block that is so or has the done export (`lower.rs` `exported`,
/// `exported_out`; a way in from a block not made yet, a loop's way back, counts as its done
/// export alone).
fn exported(order: &[usize], preds: &[Vec<usize>], done_in: &[bool]) -> Vec<bool> {
    let reached: HashSet<usize> = order.iter().copied().collect();
    let mut exported = vec![false; preds.len()];
    for &b in order {
        let ways: Vec<usize> = preds[b].iter().copied().filter(|q| reached.contains(q)).collect();
        exported[b] = !ways.is_empty() && ways.iter().all(|&q| exported[q] || done_in[q]);
    }
    exported
}

/// What a colour or depth export stores to output `o`'s channel: the value's bits as the output's
/// type, a colour of a target the pipeline cuts (`cut`, a bit a target) with its 13 low bits
/// cleared (`lower.rs` `rounded_colour`).
fn stored(o: &El, colour: bool, cut: u8, x: &str) -> String {
    match o.ty {
        "float" if colour && o.index < 8 && cut >> o.index & 1 != 0 => format!("asfloat({x} & 0xffffe000u)"),
        "float" => format!("asfloat({x})"),
        "int" => format!("int({x})"),
        _ => x.to_owned(),
    }
}

fn ps<'b>(l: &'b L) -> &'b Ps {
    l.m.pixel.as_deref().expect("a pixel program")
}

/// An interpolation instruction (whose operands the host's interpolation stands for).
pub(super) fn interpolates(inst: &Inst) -> bool {
    matches!(inst.fields, Fields::Vintrp { .. }) || inst.name().starts_with("v_interp_")
}

/// `lift.rs` `block`'s hook: the block being written, for [`quad_live`].
pub(super) fn at_block(l: &mut L, b: usize) {
    if let Some(ps) = l.m.pixel.as_deref_mut() {
        ps.cur = b;
    }
}

/// `Atom::QuadLive` of the live mask `v` (`lower.rs` `quad_live`): whether some lane of this
/// lane's quad is live, a kill's condition for going on. Made at the kill's branch, in the
/// block that writes `v` where the quad's lanes are there together (`quad_blocks`): this lane's
/// live bit (a host helper lane counts as not live) asked of the four lanes of the quad; kept
/// from there on. Everywhere else, and before, it is true.
pub(super) fn quad_live(l: &mut L, v: crate::ir::Value) -> R<String> {
    if let Some(q) = ps(l).quad_live.get(&v) {
        return Ok(q.clone());
    }
    let cur = ps(l).cur;
    if l.defs.get(&v).map(|s| s.0) != Some(cur) {
        return Ok("true".into());
    }
    let whole = crate::emit::lower::quad_blocks(l.st).is_some_and(|w| w.get(cur).copied().unwrap_or(false));
    let Some(&live) = l.st.masks.get(&v).filter(|_| whole) else {
        return Ok("true".into());
    };
    let own = l.boolean(live)?;
    let t = l.temp();
    l.line(&format!("uint qo{t} = ({own} && !IsHelperLane()) ? 1u : 0u;"));
    let name = format!("ql_{}", v.0);
    l.bools.insert(name.clone());
    l.line(&format!(
        "{name} = (qo{t} | QuadReadLaneAt(qo{t}, 0u) | QuadReadLaneAt(qo{t}, 1u) | QuadReadLaneAt(qo{t}, 2u) | QuadReadLaneAt(qo{t}, 3u)) != 0u;"
    ));
    if let Some(ps) = l.m.pixel.as_deref_mut() {
        ps.quad_live.insert(v, name.clone());
    }
    Ok(name)
}

/// The pixel stage's own instructions: interpolations and samples; `None` for the rest.
pub(super) fn emit(l: &mut L, s: Site) -> Option<R<()>> {
    let inst = l.inst(s);
    if interpolates(inst) {
        return Some(interp(l, s));
    }
    if matches!(inst.fields, Fields::Image { .. }) {
        return Some(image(l, s));
    }
    if matches!(inst.fields, Fields::Ds { .. }) {
        return Some(swizzle(l, s));
    }
    None
}

/// A `ds_swizzle_b32` within each quad, which touches no group memory (`lower/lds.rs` `ds`): the
/// one LDS-encoded instruction a pixel program takes.
pub(super) fn quad_swizzle(inst: &Inst) -> bool {
    match &inst.fields {
        Fields::Ds { offset0, offset1, gds: false, .. } if inst.name() == "ds_swizzle_b32" => quad_offset(u32::from(*offset0) | u32::from(*offset1) << 8),
        _ => false,
    }
}

/// `lower.rs` `quad_swizzle`: the 2-bit selectors (bit 15), or and/or/xor masks that keep a
/// lane's quad (bits 2..4) and change only the two bits below.
fn quad_offset(offset: u32) -> bool {
    offset & 0x8000 != 0 || offset & 0x1C == 0x1C && offset & 0x380 == 0 && offset >> 10 & 0x1F < 4
}

/// The place in the quad each place reads (`lower/lds.rs`): the selectors, or the masks on the
/// two low bits.
fn swizzle_pick(offset: u32) -> [u32; 4] {
    std::array::from_fn(|p| {
        let p = p as u32;
        if offset & 0x8000 != 0 {
            offset >> (2 * p) & 3
        } else {
            let (and, or, xor) = (offset & 3, offset >> 5 & 3, offset >> 10 & 3);
            ((p & and) | or) ^ xor
        }
    })
}

/// How a quad read is made (`lower.rs` `quad_read`): one lane for every place (`QuadReadLaneAt`),
/// one exchange for every place, or an exchange a place, picked by the lane's place in its quad;
/// an exchange is 0 the lane's own value, 1 across x, 2 across y, 3 the diagonal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuadWay {
    Lane(u32),
    Across(usize),
    ByPlace([usize; 4]),
}

fn quad_way(pick: [u32; 4]) -> QuadWay {
    if pick.iter().all(|&q| q == pick[0]) {
        return QuadWay::Lane(pick[0]);
    }
    let by: [usize; 4] = std::array::from_fn(|p| (pick[p] ^ p as u32) as usize);
    if by.iter().all(|&d| d == by[0]) { QuadWay::Across(by[0]) } else { QuadWay::ByPlace(by) }
}

/// [`quad_way`] written out; the place in the quad (`_qpos`) is taken at the entry, as there.
/// The reads are made before any choice (a guarded choice must not hide them from lanes).
fn quad_read(l: &mut L, x: &str, pick: [u32; 4]) -> String {
    let by = match quad_way(pick) {
        QuadWay::Lane(q) => {
            let t = l.temp();
            l.line(&format!("uint q{t} = QuadReadLaneAt({x}, {q}u);"));
            return format!("q{t}");
        }
        QuadWay::Across(d) => [d; 4],
        QuadWay::ByPlace(by) => by,
    };
    let mut across: [Option<String>; 4] = [Some(x.to_owned()), None, None, None];
    for &d in &by {
        if across[d].is_none() {
            let t = l.temp();
            let f = ["", "QuadReadAcrossX", "QuadReadAcrossY", "QuadReadAcrossDiagonal"][d];
            l.line(&format!("uint q{t} = {f}({x});"));
            across[d] = Some(format!("q{t}"));
        }
    }
    let read = |d: usize| across[d].clone().expect("made above");
    if by.iter().all(|&d| d == by[0]) {
        return read(by[0]);
    }
    if let Some(ps) = l.m.pixel.as_deref_mut() {
        ps.quad_pos = true;
    }
    let mut r = read(by[0]);
    for p in 1..4 {
        if by[p] != by[0] {
            r = format!("(_qpos == {p}u ? {} : {r})", read(by[p]));
        }
    }
    r
}

fn swizzle(l: &mut L, s: Site) -> R<()> {
    let inst = l.inst(s);
    let (at, name) = (inst.machine.offset, inst.name());
    if !quad_swizzle(inst) {
        return no(format!("{at:#x}: {name} (group memory, or lanes beyond the quad)"));
    }
    let Fields::Ds { dst, addr, offset0, offset1, .. } = &inst.fields else { unreachable!() };
    let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
    let (Some(Operand::Vector { reg: a, .. }), Some(Operand::Vector { reg: d, .. })) = (addr, dst) else {
        return no(format!("{at:#x}: {name} outside VGPRs"));
    };
    let (Some(v), Some(w)) = (inst.read(Reg::V(*a)), inst.write(Reg::V(*d))) else {
        return no(format!("{at:#x}: {name}: its source or result"));
    };
    let old = inst.read(Reg::V(*d));
    let x = l.val(v);
    let r = quad_read(l, &x, swizzle_pick(offset));
    match l.guard_of(s) {
        Some(g) => {
            let g = l.boolean(g)?;
            let Some(o) = old else {
                return no(format!("{at:#x}: {name}: a guarded write with no old value"));
            };
            l.assign(w, &r, Some((&g, o)));
        }
        None => l.assign(w, &r, None),
    }
    Ok(())
}

/// Channel `ch` of attribute row `row` as the translation declares it, as uint bits.
fn attribute(l: &L, row: u8, ch: u8) -> R<String> {
    let e = ps(l)
        .ins
        .iter()
        .find(|e| matches!(e.system, 0 | 2 | 3) && e.reg == u32::from(row) && (e.first..e.first + e.count).contains(&u32::from(ch)))
        .ok_or(Refused(format!("attribute row {row} channel {ch}: an input the translation does not declare")))?;
    let x = e.channel(&format!("_in.{}", e.field), u32::from(ch));
    Ok(match e.ty {
        "float" => format!("asuint({x})"),
        "int" => format!("uint({x})"),
        _ => x,
    })
}

/// `lower/interp.rs` `Eval::Weights`: P0 when `p0`, plus i (P1 - P0), plus j (P2 - P0), the
/// weights as floats; plus `add` (what a second half adds to the evaluated channel).
struct Weights {
    p0: bool,
    i: Option<String>,
    j: Option<String>,
    add: Option<String>,
}

/// Channel `ch` of row `row`, as uint bits: the host's interpolation, or weighed (`lower/interp.rs`
/// `eval_channel` and the `add` of `interp`).
fn total(l: &mut L, row: u8, ch: u8, w: Option<&Weights>) -> R<String> {
    let Some(w) = w else {
        return attribute(l, row, ch);
    };
    let v0 = super::half::fl(l, &vertex(l, row, ch, 0)?);
    let mut acc = w.p0.then(|| v0.clone());
    for (k, wt) in [(1, &w.i), (2, &w.j)] {
        let Some(wt) = wt else { continue };
        let vk = vertex(l, row, ch, k)?;
        let d = super::half::fl(l, &format!("{vk} - {v0}"));
        acc = Some(match acc {
            Some(a) => super::half::fl(l, &format!("mad({wt}, {d}, {a})")),
            None => super::half::fl(l, &format!("{wt} * {d}")),
        });
    }
    let mut x = acc.ok_or(Refused("an interpolation of no weights".into()))?;
    if let Some(a) = &w.add {
        x = super::half::fl(l, &format!("{a} + {x}"));
    }
    Ok(format!("asuint({x})"))
}

/// Vertex `k` (0 the provoking vertex, as `lower.rs` `barycentric` orders them) of channel `ch`
/// of row `row`, a constant element (`lower/interp.rs` `vertex_input`: `attributeAtVertex`), as
/// a float.
fn vertex(l: &L, row: u8, ch: u8, k: u8) -> R<String> {
    let e = ps(l)
        .ins
        .iter()
        .find(|e| e.system == 0 && e.reg == u32::from(row) && (e.first..e.first + e.count).contains(&u32::from(ch)))
        .ok_or(Refused(format!("attribute row {row} channel {ch}: an input the translation does not declare")))?;
    if e.interp != 1 {
        return no(format!("attribute row {row}: read per vertex, not declared constant"));
    }
    let x = e.channel(&format!("GetAttributeAtVertex(_in.{}, {k}u)", e.field), u32::from(ch));
    Ok(if e.ty == "float" { x } else { format!("asfloat({x})") })
}

/// `lift.rs` `need_operands`' hook: what an interpolation of computed weights reads (the weight;
/// a second half also the old value, the f16 form's third source).
pub(super) fn interp_reads(l: &L, s: Site) -> Vec<Value> {
    let inst = l.inst(s);
    let Some(Interp::Weighted { .. }) = l.m.pixel.as_deref().and_then(|p| p.interps.get(&s)) else {
        return Vec::new();
    };
    let ops = match &inst.fields {
        Fields::Vintrp { dst, src, .. } => [Some(*src), Some(*dst)],
        Fields::Valu(v) => [v.src.get(1).copied(), v.src.get(2).copied()],
        _ => return Vec::new(),
    };
    let n = if inst.name().starts_with("v_interp_p1") { 1 } else { 2 };
    ops[..n]
        .iter()
        .flatten()
        .filter_map(|op| match *op {
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
            Operand::Scalar { code, .. } => inst.read(Reg::S(code)),
            _ => None,
        })
        .collect()
}

fn interp(l: &mut L, s: Site) -> R<()> {
    let inst = l.inst(s);
    let (at, name) = (inst.machine.offset, inst.name());
    // (`lower/interp.rs`: the f16 forms are VOP3, without source modifiers)
    let (dst, valu) = match &inst.fields {
        Fields::Vintrp { dst, .. } => (*dst, None),
        Fields::Valu(v) => {
            if v.abs != 0 || v.neg != 0 {
                return no(format!("{at:#x}: {name}: interpolation operand modifiers"));
            }
            (v.dst.ok_or(Refused(format!("{at:#x}: {name}")))?, Some(v))
        }
        _ => return no(format!("{at:#x}: {name}")),
    };
    let Operand::Vector { reg, .. } = dst else {
        return no(format!("{at:#x}: {name}"));
    };
    let Some(w) = inst.write(Reg::V(reg)) else {
        return no(format!("{at:#x}: {name}: its result"));
    };
    let Some(i) = ps(l).interps.get(&s).cloned() else {
        return no(format!("{at:#x}: the first half of an interpolation"));
    };
    // (`lower/interp.rs`: the host's interpolation, or the vertices weighed here, `Weights`)
    let float = |l: &mut L, op: Option<Operand>| -> R<String> {
        let op = op.ok_or(Refused(format!("{at:#x}: {name}: an interpolation operand")))?;
        Ok(format!("asfloat({})", l.src(inst, &op, 0)?))
    };
    let (src, old) = match &inst.fields {
        Fields::Valu(v) => (v.src.get(1).copied(), v.src.get(2).copied()),
        _ => (Some(dst), Some(dst)),
    };
    let src = if let Fields::Vintrp { src, .. } = &inst.fields { Some(*src) } else { src };
    let (a, flat, weights) = match i {
        Interp::Interpolated { attribute, barycentric, .. } => {
            if ps(l).per_vertex.contains(&attribute.row) {
                // (constant, as it is read per vertex elsewhere: weighed with SV_Barycentrics)
                let mut ij = Vec::new();
                for index in 0..2 {
                    ij.push(format!("asfloat({})", input(l, &Input::Barycentric { kind: barycentric, index })?));
                }
                let j = ij.pop();
                (attribute, false, Some(Weights { p0: true, i: ij.pop(), j, add: None }))
            } else {
                (attribute, false, None)
            }
        }
        // (P0, the provoking vertex: a flat input)
        Interp::Vertex { attribute, vertex: 2 } => (attribute, true, None),
        // (P10 and P20 of an input the program also interpolates)
        Interp::Vertex { attribute, vertex } if ps(l).interps.values().any(|i| matches!(i, Interp::Interpolated { attribute: x, .. } | Interp::Weighted { attribute: x } if x.row == attribute.row)) => {
            let one = Some("1.0f".to_string());
            let (i, j) = if vertex == 0 { (one, None) } else { (None, one) };
            (attribute, false, Some(Weights { p0: false, i, j, add: None }))
        }
        Interp::Vertex { .. } => return no(format!("{at:#x}: a non-provoking vertex value")),
        // (a half with computed i or j: P0 + i P10, or the old value (f16: the third source)
        // + j P20)
        Interp::Weighted { attribute } if name.starts_with("v_interp_p1") => {
            let i = Some(float(l, src)?);
            (attribute, false, Some(Weights { p0: true, i, j: None, add: None }))
        }
        Interp::Weighted { attribute } => {
            let add = Some(float(l, old)?);
            let j = Some(float(l, src)?);
            (attribute, false, Some(Weights { p0: false, i: None, j, add }))
        }
    };
    let w8 = weights.as_ref();
    let f16 = name.ends_with("_f16");
    let Some(&pack2) = ps(l).half_rows.get(&a.row) else {
        if f16 || a.high {
            return no(format!("{at:#x}: a 16-bit read of a 32-bit input (row {})", a.row));
        }
        let x = total(l, a.row, a.channel, w8)?;
        // (a pixel interpolates in every lane; guards only hide inactive ones)
        l.assign(w, &x, None);
        return Ok(());
    };
    // 16-bit values (`lower/interp.rs`): one in the low half of each dword, or two a dword
    // (`packed_half`); the host's are 32-bit floats, interpolated so and narrowed here
    let half = |l: &mut L, h: u8| -> R<Option<String>> {
        let src = if pack2 { crate::emit::lower::packed_half(&ps(l).in_elements, &ps(l).packs, a.row, h) } else { (h % 2 == 0).then_some((a.row, h / 2)) };
        match src {
            Some((row, ch)) => total(l, row, ch, w8).map(Some),
            None => Ok(None),
        }
    };
    let missing = || Refused(format!("{at:#x}: a packed input half no element holds (row {})", a.row));
    let h = 2 * a.channel + u8::from(a.high);
    let x = if name == "v_interp_p1ll_f16" {
        // (an f32 result from 16-bit vertex values)
        half(l, h)?.ok_or_else(missing)?
    } else if let (true, Some(v)) = (f16, valu) {
        // (omod, then clamp, before the one rounding to 16 bits; op_sel[3] the destination's
        // high half, the other kept)
        let mut f = format!("asfloat({})", half(l, h)?.ok_or_else(missing)?);
        if v.omod != 0 {
            f = format!("({f}) * {}", ["1.0f", "2.0f", "4.0f", "0.5f"][usize::from(v.omod)]);
        }
        if v.clamp {
            f = format!("saturate({f})");
        }
        let lo = super::half::narrow_at(l, s, &f)?;
        let old = match inst.read(Reg::V(reg)) {
            Some(o) => l.val(o),
            None => "0u".into(),
        };
        if v.opsel >> 3 & 1 == 0 {
            format!("({old} & 0xffff0000u) | ({lo} & 0xffffu)")
        } else {
            format!("({old} & 0xffffu) | (({lo} & 0xffffu) << 16u)")
        }
    } else if flat && !f16 {
        // (the whole dword of a flat input: both halves)
        let mut parts = Vec::new();
        for k in [2 * a.channel, 2 * a.channel + 1] {
            parts.push(match half(l, k)? {
                Some(x) => super::half::narrow_at(l, s, &format!("asfloat({x})"))?,
                None => "0u".into(),
            });
        }
        format!("{} | ({} << 16u)", parts[0], parts[1])
    } else {
        return no(format!("{at:#x}: 32-bit interpolation of a 16-bit input (row {})", a.row));
    };
    l.assign(w, &x, None);
    Ok(())
}

/// A pixel system input (`lower.rs` `input`): SV_Position's channel, the front face, as loaded;
/// a barycentric i or j (`lower.rs` `barycentric`) the y or z of SV_Barycentrics declared with
/// its interpolation mode (vertex 0 the provoking vertex, the console's P0).
pub(super) fn input(l: &L, input: &Input) -> R<String> {
    let (system, ch, mode) = match *input {
        Input::Position(c) => (1, u32::from(c), None),
        Input::FrontFace => (9, 0, None),
        Input::Barycentric { kind, index } => match crate::emit::lower::interp_mode(kind) {
            Some(m) if index <= 1 => (23, u32::from(index) + 1, Some(m)),
            _ => return no("pull-model barycentrics"),
        },
        other => return no(format!("an input the lifter does not give ({other:?})")),
    };
    let e = ps(l)
        .ins
        .iter()
        .find(|e| e.system == system && mode.is_none_or(|m| e.interp == m))
        .ok_or(Refused(format!("{input:?}: a system input the translation does not declare")))?;
    if !(e.first..e.first + e.count).contains(&ch) {
        return no(format!("{input:?}: a channel the translation does not declare"));
    }
    let x = e.channel(&format!("_in.{}", e.field), ch);
    Ok(match e.ty {
        "float" => format!("asuint({x})"),
        "int" => format!("uint({x})"),
        _ => x,
    })
}

/// A pixel export (`lower.rs` `export`, the pixel paths).
pub(super) fn export(l: &mut L, s: Site) -> R<()> {
    let e = l.exports[&s].clone();
    let at = l.inst(s).machine.offset;
    if e.compressed {
        return no(format!("{at:#x}: a compressed export"));
    }
    if let Some(g) = l.guard_of(s) {
        // (the done export, or one before it under its guard: the lanes outside are discarded,
        // which the done export does as well)
        let n = l.p.blocks[s.0].insts.len();
        let before_done = (s.1 + 1..n).any(|k| l.exports.get(&(s.0, k)).is_some_and(|d| d.done) && l.guard_of((s.0, k)) == Some(g));
        if !(e.done || before_done) {
            return no(format!("{at:#x}: a conditional export"));
        }
        let b = l.boolean(g)?;
        l.line(&format!("if (!({b})) discard;"));
    }
    let mut stores = Vec::new();
    for ch in 0..4u8 {
        let Some(v) = e.values[usize::from(ch)] else { continue };
        let found = match e.target {
            Target::Color(n) => ps(l).colors.get(usize::from(n)).copied().flatten().map(|id| (id, u32::from(ch))),
            Target::Depth => match ch {
                0 => ps(l).outs.iter().position(|o| matches!(o.system, 65 | 67 | 68)).map(|id| (id, 0)),
                _ if ps(l).outs.iter().any(|o| o.system != 64) => return no(format!("{at:#x}: a stencil or coverage export")),
                _ => None,
            },
            Target::Null => None,
            other => return no(format!("{at:#x}: an export to {other:?}")),
        };
        let Some((id, col)) = found else { continue };
        let o = ps(l).outs[id].clone();
        if !(o.first..o.first + o.count).contains(&col) {
            return no(format!("{at:#x}: channel {col} of {} the translation does not declare", o.semantic()));
        }
        let x = l.val(v);
        let rhs = stored(&o, matches!(e.target, Target::Color(_)), ps(l).rounding.cut, &x);
        stores.push(format!("{} = {rhs};", o.channel(&o.field, col)));
    }
    for st in stores {
        l.line(&st);
    }
    Ok(())
}

/// Whether a lane that ends in block `b` is discarded (`lower.rs`, `LaneExit::End`: not every way
/// in passed the done export, and `b` has none).
pub(super) fn discards(l: &L, b: usize) -> bool {
    let p = ps(l);
    !p.exported[b] && !p.done_in[b]
}

/// A pixel loop's limit (`lower.rs` `iteration_limit`), or the one the switch names.
pub(super) fn iteration_limit() -> u32 {
    match crate::emit::loop_limit() {
        crate::emit::lower::LOOP_LIMIT => 1 << 7,
        named => named,
    }
}

/// What the lifter cannot give a pixel program, found once its code is written: a lane's place in
/// its wave, a first-lane read made through group memory.
pub(super) fn check(l: &L) -> R<()> {
    let uses = |name: &str| l.body.contains(name) || l.pre.contains(name);
    if uses("_lane") {
        return no("a lane's place in its wave (a pixel program: the host packs pixels into waves its own way)");
    }
    if l.firsts > 0 {
        return no("a first-lane read of a value the lanes may hold unlike (a pixel program)");
    }
    Ok(())
}

/// The entry of a pixel program: the input struct, the outputs.
pub(super) fn entry(l: &L, f: &mut String) {
    entry_of(ps(l), f);
}

fn entry_of(p: &Ps, f: &mut String) {
    if !p.ins.is_empty() {
        let _ = writeln!(f, "\nstruct Input\n{{");
        for e in &p.ins {
            let m = if matches!(e.system, 0 | 1 | 23) { modifier(e.interp) } else { "" };
            let _ = writeln!(f, "    {m}{} {} : {};", e.decl_ty(), e.field, e.semantic());
        }
        let _ = writeln!(f, "}};");
    }
    let _ = writeln!(f);
    if p.early {
        let _ = writeln!(f, "[earlydepthstencil]");
    }
    let mut params: Vec<String> = Vec::new();
    if !p.ins.is_empty() {
        params.push("Input _in".into());
    }
    params.extend(p.outs.iter().map(|o| format!("out {} {} : {}", o.decl_ty(), o.field, o.semantic())));
    let _ = writeln!(f, "void main({})\n{{", params.join(", "));
    if p.quad_pos {
        // (`lower.rs` `quad_position`: at the entry, every lane there)
        let _ = writeln!(f, "    uint _qlane = WaveGetLaneIndex();");
        let _ = writeln!(f, "    uint _qpos = 0u;");
        for n in 1..4 {
            let _ = writeln!(f, "    _qpos = QuadReadLaneAt(_qlane, {n}u) == _qlane ? {n}u : _qpos;");
        }
    }
    // (what no export writes: zero, the translation's outputs stored only where it exports)
    for o in &p.outs {
        let _ = writeln!(f, "    {} = ({})0;", o.field, o.decl_ty());
    }
}

/// A pixel sample ([`SAMPLES`]): the level and texel reads as `lift.rs` writes them for every
/// stage; with screen derivatives as the translation's pixel programs have them (`lower.rs`
/// `image`: `image_sample` opcode 60 `sample`, `_b` 61 `sampleBias` (the bias the first address),
/// `_d` 63 `sampleGrad` (x then y gradients before the coordinates), `_c` 64 `sampleCmp` (the
/// reference before the coordinates)). 32-bit addresses, no offsets, no clamp, no cubes and no 2-D
/// arrays (a sample may name one as a cube array, `lower.rs` `array_kind`).
fn image(l: &mut L, s: Site) -> R<()> {
    let inst = l.inst(s);
    let name = inst.name();
    let at = inst.machine.offset;
    let (bias, grad, cmp, lod) = match name {
        "image_sample" => (false, false, false, false),
        "image_sample_b" => (true, false, false, false),
        "image_sample_d" => (false, true, false, false),
        "image_sample_c" => (false, false, true, false),
        "image_get_lod" => (false, false, false, true),
        "image_store" => return no(format!("{at:#x}: a memory write ({name}) in a pixel program")),
        _ if SAMPLES.contains(&name) => return l.image(s),
        _ => return no(format!("{at:#x}: {name} (an image access the lifter does not take yet)")),
    };
    let Fields::Image { data, addr, dmask, dim, unorm, a16, d16, tfe, lwe, .. } = &inst.fields else { unreachable!() };
    if *tfe || *lwe || *a16 || *d16 || *unorm {
        return no(format!("{at:#x}: {name} with tfe, lwe, 16-bit values or texel coordinates"));
    }
    let (ty, coords, spatial) = match dim {
        0 => ("Texture1D<float4>", 1usize, 1usize),
        1 => ("Texture2D<float4>", 2, 2),
        2 if !cmp => ("Texture3D<float4>", 3, 3),
        4 => ("Texture1DArray<float4>", 2, 1),
        _ => return no(format!("{at:#x}: {name} of dimension {dim} (cubes and sampled 2-D arrays not yet)")),
    };
    let dmask = if *dmask == 0 { 1 } else { *dmask };
    if cmp && dmask != 1 {
        return no(format!("{at:#x}: a comparison sample of a channel other than the first"));
    }
    if lod && dmask & 0xC != 0 {
        return no(format!("{at:#x}: a level query of channels past the two levels"));
    }
    let mut regs = Vec::new();
    for a in addr {
        if let Operand::Vector { reg, dwords } = *a {
            regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    let Operand::Vector { reg: dreg, .. } = *data else {
        return no(format!("{at:#x}: an image result"));
    };
    let word = |l: &mut L, k: usize| -> R<String> {
        let r = *regs.get(k).ok_or(Refused(format!("{at:#x}: an image address")))?;
        let v = inst.read(Reg::V(r)).ok_or(Refused(format!("{at:#x}: an image address")))?;
        Ok(format!("asfloat({})", l.val(v)))
    };
    let first = usize::from(bias) + usize::from(cmp);
    let extra = match (bias, cmp) {
        (true, _) => Some(word(l, 0)?),
        (_, true) => Some(word(l, first - 1)?),
        _ => None,
    };
    let base = first + if grad { 2 * spatial } else { 0 };
    let vector = |cs: Vec<String>| if cs.len() == 1 { cs[0].clone() } else { format!("float{}({})", cs.len(), cs.join(", ")) };
    let mut cs = Vec::new();
    // (a level query: the spatial coordinates alone, `lower.rs` opcode 81)
    for k in base..base + if lod { spatial } else { coords } {
        cs.push(word(l, k)?);
    }
    let coord = vector(cs);
    let grads = if grad {
        let mut dx = Vec::new();
        let mut dy = Vec::new();
        for k in 0..spatial {
            dx.push(word(l, first + k)?);
            dy.push(word(l, first + spatial + k)?);
        }
        Some((vector(dx), vector(dy)))
    } else {
        None
    };
    l.typed_ty = ty;
    let view = l.view(s, true);
    l.typed_ty = "Buffer<float4>";
    let super::View::Typed { handle } = view? else {
        return no(format!("{at:#x}: an image through a raw view"));
    };
    let smp = l.sampler(s)?;
    let guard = match l.guard_of(s) {
        Some(g) => Some(l.boolean(g)?),
        None => None,
    };
    let chans: Vec<u8> = (0..4u8).filter(|c| dmask >> c & 1 != 0).collect();
    let mut outs = Vec::new();
    for k in 0..chans.len() as u8 {
        let w = inst.write(Reg::V(dreg + k)).ok_or(Refused(format!("{at:#x}: {name}: its results")))?;
        outs.push((w, inst.read(Reg::V(dreg + k))));
    }
    // (sampled where the block runs, the result kept by the guard: `lower.rs` writes a sample's
    // channels under the guard, the sample itself made for every lane there, as derivatives need)
    let t = l.temp();
    if lod {
        // channel 0 the clamped level, 1 the unclamped one (`lower.rs` opcode 81, `calculateLOD`)
        l.line(&format!("float4 t{t} = float4({handle}.CalculateLevelOfDetail({smp}, {coord}), {handle}.CalculateLevelOfDetailUnclamped({smp}, {coord}), 0.0f, 0.0f);"));
    } else {
        let call = match (&extra, &grads) {
            (Some(b), _) if bias => format!("{handle}.SampleBias({smp}, {coord}, {b})"),
            (Some(r), _) => format!("{handle}.SampleCmp({smp}, {coord}, {r}).xxxx"),
            (None, Some((dx, dy))) => format!("{handle}.SampleGrad({smp}, {coord}, {dx}, {dy})"),
            (None, None) => format!("{handle}.Sample({smp}, {coord})"),
        };
        l.line(&format!("float4 t{t} = {call};"));
    }
    for (k, (w, old)) in outs.iter().enumerate() {
        if !l.need.contains(w) {
            continue;
        }
        let n = l.val(*w);
        let q = ["x", "y", "z", "w"][chans[k] as usize];
        match &guard {
            Some(g) => {
                let Some(o) = old else {
                    return no(format!("{at:#x}: {name}: a guarded read with no old value"));
                };
                let o = l.val(*o);
                l.line(&format!("{n} = {g} ? asuint(t{t}.{q}) : {o};"));
            }
            None => l.line(&format!("{n} = asuint(t{t}.{q});")),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A signature part (`ISG1`/`OSG1`) of rows (name, index, system, type, register, mask).
    fn part(rows: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
        let mut head = Vec::new();
        let mut names = Vec::new();
        let base = 8 + 32 * rows.len();
        for &(name, index, system, ty, reg, mask) in rows {
            let at = (base + names.len()) as u32;
            names.extend_from_slice(name.as_bytes());
            names.push(0);
            for w in [0, at, index, system, ty, reg] {
                head.extend_from_slice(&u32::to_le_bytes(w));
            }
            head.extend_from_slice(&[mask, 0, 0, 0]);
            head.extend_from_slice(&u32::to_le_bytes(0));
        }
        let mut out = Vec::new();
        out.extend_from_slice(&u32::to_le_bytes(rows.len() as u32));
        out.extend_from_slice(&u32::to_le_bytes(8));
        out.extend(head);
        out.extend(names);
        out
    }

    fn target(reg: u32) -> El {
        El { field: format!("o{reg}_0"), name: "SV_Target".into(), index: reg, system: 64, ty: "float", reg, first: 0, count: 4, interp: 0 }
    }

    fn export(target: Target) -> crate::io::Export {
        crate::io::Export { site: (0, 0), target, values: [None; 4], compressed: false, done: false }
    }

    #[test]
    fn pixel_inputs_are_declared_as_the_translation_declares_them() {
        let rows = [("SV_Position", 0, 1, 3, 0, 0xF), ("TEXCOORD", 1, 0, 3, 1, 0x3), ("TEXCOORD", 2, 0, 1, 2, 0x1), ("SV_IsFrontFace", 0, 9, 1, 3, 0x1)];
        let modes = HashMap::from([((true, 0, 0, 0), 4), ((true, 1, 0, 0), 3), ((true, 2, 0, 0), 1), ((true, 3, 0, 0), 1)]);
        let mut line = String::new();
        let ins = elements(&part(&rows), "input", &modes, &mut line, true).expect("the rows");
        assert_eq!(line, "SV_Position:0:1:3:0:15:4;TEXCOORD:1:0:3:1:3:3;TEXCOORD:2:0:1:2:1:1;SV_IsFrontFace:0:9:1:3:1:1;");
        let fields: Vec<(String, String, String)> = ins.iter().map(|e| (e.field.clone(), e.decl_ty(), e.semantic())).collect();
        assert_eq!(fields[0], ("i0_0".into(), "float4".into(), "SV_Position".into()));
        assert_eq!(fields[1], ("i1_0".into(), "float2".into(), "TEXCOORD1".into()));
        assert_eq!(fields[2], ("i2_0".into(), "uint".into(), "TEXCOORD2".into()));
        assert_eq!(fields[3], ("i3_0".into(), "uint".into(), "SV_IsFrontFace".into()));
        assert_eq!((modifier(4), modifier(3), modifier(1), modifier(2)), ("noperspective ", "centroid ", "nointerpolation ", ""));
        assert_eq!(ins[1].channel("_in.i1_0", 1), "_in.i1_0.y");
        assert_eq!(ins[2].channel("_in.i2_0", 0), "_in.i2_0");
        // must fail: rows the native could not declare the same
        let refused = |rows: &[(&str, u32, u32, u32, u32, u8)]| elements(&part(rows), "input", &modes, &mut String::new(), true).is_err();
        assert!(refused(&[("TEXCOORD", 1, 0, 3, 1, 0x5)]), "a mask with a gap");
        assert!(refused(&[("ATTR0", 0, 0, 3, 1, 0x1)]), "a name ending in a digit");
        assert!(refused(&[("SV_PrimitiveID", 0, 7, 1, 1, 0x1)]), "a system input not given");
        assert!(refused(&[("TEXCOORD", 1, 0, 0, 1, 0x1)]), "an unknown component type");
        assert!(elements(&part(&[("SV_Target", 0, 64, 3, 0, 0xF), ("SV_Coverage", 0, 66, 1, 1, 0x1)]), "output", &HashMap::new(), &mut String::new(), false).is_err(), "a coverage output");
    }

    #[test]
    fn colour_slots_store_where_the_translation_stores() {
        let outs = [target(0), target(2)];
        let mask = 0x0F0F;
        // exports to slots 0 and 1 and two targets named: the named ones in order
        let compact = colors(&outs, mask, &[export(Target::Color(0)), export(Target::Color(1))]);
        assert_eq!(compact[..3], [Some(0), Some(1), None]);
        // exports to slots 0 and 2: by row
        let direct = colors(&outs, mask, &[export(Target::Color(0)), export(Target::Color(2))]);
        assert_eq!(direct[..3], [Some(0), None, Some(1)]);
        // a named row with no target: by row
        assert_eq!(colors(&outs, 0x00FF, &[export(Target::Color(0)), export(Target::Color(1))])[..3], [Some(0), None, Some(1)]);
        // must fail: an output that is no target takes no slot
        let depth = El { system: 65, ..target(1) };
        assert_eq!(colors(&[depth], 0xF, &[export(Target::Color(0))]), [None; 8]);
    }

    #[test]
    fn a_lane_that_ends_is_discarded_where_the_translation_discards() {
        // 0 -> 1 (the done export) -> 3, 0 -> 2 -> 3: a way into 3 without it
        let preds = vec![vec![], vec![0], vec![0], vec![1, 2]];
        // (block 1 has it, so a lane ending there is kept; none is entered past it on every way)
        let e = exported(&[0, 1, 2, 3], &preds, &[false, true, false, false]);
        assert_eq!(e, [false, false, false, false]);
        // both ways through it: exported
        let e = exported(&[0, 1, 2, 3], &preds, &[false, true, true, false]);
        assert!(e[3]);
        // a loop's way back counts by its done export alone (`exported_out`), before it is made
        let preds = vec![vec![], vec![0, 2], vec![1]];
        assert!(exported(&[0, 1, 2], &preds, &[true, false, true])[1]);
        assert!(!exported(&[0, 1, 2], &preds, &[true, false, false])[1], "must fail: the way back without it");
        // a block no way reaches (not in the order) is no way in
        let preds = vec![vec![], vec![0, 3], vec![], vec![]];
        assert!(exported(&[0, 1], &preds, &[true, false, false, false])[1]);
    }

    #[test]
    fn rounded_pipelines_are_named_and_cut_as_the_translation_cuts() {
        assert_eq!(rounding_of("01-00"), ExportRounding { cut: 1, half: 0 });
        assert_eq!(rounding_of("ff-02"), ExportRounding { cut: 0xff, half: 2 });
        assert_eq!(rounding_of(""), ExportRounding::default());
        assert_eq!(rounding_of("zz-00"), ExportRounding::default(), "must fail: not hex");
        let t1 = target(1);
        assert_eq!(stored(&t1, true, 0b10, "_5"), "asfloat(_5 & 0xffffe000u)");
        assert_eq!(stored(&t1, true, 0b01, "_5"), "asfloat(_5)", "another target's cut");
        assert_eq!(stored(&t1, false, 0b10, "_5"), "asfloat(_5)", "a depth is not cut");
        assert_eq!(stored(&El { ty: "uint", ..target(1) }, true, 0b10, "_5"), "_5");
        assert_eq!(stored(&El { ty: "int", ..target(1) }, true, 0, "_5"), "int(_5)");
    }

    #[test]
    fn the_pixel_entry_declares_the_interface() {
        let mut modes_line = String::new();
        let modes = HashMap::from([((true, 0, 0, 0), 4), ((true, 1, 0, 0), 1)]);
        let ins = elements(&part(&[("SV_Position", 0, 1, 3, 0, 0xF), ("TEXCOORD", 1, 0, 3, 1, 0x3)]), "input", &modes, &mut modes_line, true).unwrap();
        let p = Ps { ins, outs: vec![target(0)], early: true, ..Default::default() };
        let mut f = String::new();
        entry_of(&p, &mut f);
        for want in [
            "struct Input\n{\n    noperspective float4 i0_0 : SV_Position;\n    nointerpolation float2 i1_0 : TEXCOORD1;\n};",
            "[earlydepthstencil]\nvoid main(Input _in, out float4 o0_0 : SV_Target0)\n{",
            "    o0_0 = (float4)0;",
        ] {
            assert!(f.contains(want), "{want:?} not in:\n{f}");
        }
        // no inputs: no struct and no parameter for it; no early test where the translation has none
        let p = Ps { outs: vec![target(0)], ..Default::default() };
        let mut f = String::new();
        entry_of(&p, &mut f);
        assert!(f.contains("void main(out float4 o0_0 : SV_Target0)") && !f.contains("struct Input") && !f.contains("earlydepthstencil"), "{f}");
        assert_eq!(iteration_limit() == 1 << 7, crate::emit::loop_limit() == crate::emit::lower::LOOP_LIMIT);
        // the place in the quad, read at the entry where a quad read needs it
        let p = Ps { outs: vec![target(0)], quad_pos: true, ..Default::default() };
        let mut f = String::new();
        entry_of(&p, &mut f);
        assert!(f.contains("{\n    uint _qlane = WaveGetLaneIndex();\n    uint _qpos = 0u;\n") && f.contains("_qpos = QuadReadLaneAt(_qlane, 3u) == _qlane ? 3u : _qpos;"), "{f}");
    }

    #[test]
    fn quad_swizzles_read_as_the_translation_reads_them() {
        // the 2-bit selectors (bit 15): place p reads place offset >> 2p & 3
        assert_eq!(swizzle_pick(0x8000 | 1 | 3 << 4 | 2 << 6), [1, 0, 3, 2]);
        // and/or/xor masks that keep the quad: xor 1 swaps across x, `or` 2 with `and` 0 reads place 2
        let (xor1, place2) = (0x1F | 1 << 10, 0x1C | 2 << 5);
        assert!(quad_offset(xor1) && quad_offset(place2) && quad_offset(0x8000));
        assert_eq!(swizzle_pick(xor1), [1, 0, 3, 2]);
        assert_eq!(swizzle_pick(place2), [2, 2, 2, 2]);
        // must fail: masks that reach another quad (xor 4, `or` into bit 2, `and` dropping bit 2)
        assert!(!quad_offset(0x1F | 4 << 10) && !quad_offset(0x1F | 4 << 5) && !quad_offset(0x0F));
        // the ways, as `quad_read` makes them
        assert_eq!(quad_way([2, 2, 2, 2]), QuadWay::Lane(2));
        assert_eq!(quad_way([1, 0, 3, 2]), QuadWay::Across(1));
        assert_eq!(quad_way([2, 3, 0, 1]), QuadWay::Across(2));
        assert_eq!(quad_way([3, 2, 1, 0]), QuadWay::Across(3));
        assert_eq!(quad_way([0, 1, 2, 3]), QuadWay::Across(0));
        assert_eq!(quad_way([1, 1, 3, 3]), QuadWay::ByPlace([1, 0, 1, 0]));
        // must fail: a pairwise swap is no broadcast
        assert_ne!(quad_way([1, 0, 3, 2]), QuadWay::Lane(1));
    }
}
