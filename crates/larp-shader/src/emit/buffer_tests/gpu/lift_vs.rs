//! RECOMP-VS: the lifter's vertex stage, beside its mesh and compute stages (`lift.rs`) and its pixel
//! stage (`lift_draw.rs`, the model of this one; the hooks in `lift.rs` are one line each and name this
//! module). A title vertex program's console code written as native HLSL against its translation's
//! interface (`shaders/replace/README.md`, "Per stage"): one thread a vertex, the console's control
//! flow as the structurisation gives it. Test code, as `lift.rs`: in no translation and in no key; what
//! it writes derives from the title's programs and stays under `builds\`.
//!
//! What the vertex stage adds:
//! - the inputs as the translation declares them (`ISG1`): the attributes the host's input layout
//!   feeds (the console's fetch routine is no part of the program: `lower.rs` `input`,
//!   `Input::Attribute`), the vertex and the instance id, as loaded;
//! - the exports to the translation's outputs (`OSG1`, the interpolation mode of each from `PSV0`: dxc
//!   packs rows by it): the position, the parameters by the row the stage data gives, a 16-bit
//!   row's halves as 32-bit floats (`lift_mesh.rs` `half_sources`), the clip and cull distances of
//!   `pos1` and `pos2` ([`distance`]);
//! - what no export writes is zero (the translation leaves it undefined).
//!
//! Refused, with the reason: a guarded or a compressed export and a target or viewport index (the
//! translation refuses them as well), a 16-bit input, the primitive id, memory writes, samples with
//! screen derivatives (there are none in this stage), a lane's place in its wave or a first-lane
//! read of values the lanes may hold unlike (the host packs vertices into waves its own way), a
//! program the translation lowers in its own way (`by_hash`).

use std::collections::HashMap;
use std::fmt::Write as _;

use super::{L, Mesh, Out, R, Refused, mesh, no, signature_rows};
use crate::dxbc::{Container, FourCC};
use crate::io::{Input, Target};
use crate::native::{NativeProgram, StageIo};
use crate::resource::Site;

/// The image reads a vertex program may make: those of a named level, and texels.
pub(super) const READS: [&str; 6] = ["image_sample_lz", "image_sample_l", "image_gather4_lz", "image_sample_c_lz", "image_load", "image_load_mip"];

const POSITION: u32 = 1;
const CLIP: u32 = 2;
const CULL: u32 = 3;
const VERTEX_ID: u32 = 6;
const INSTANCE_ID: u32 = 8;

/// An element of the translation's vertex signature (`ISG1` or `OSG1`) as the native declares it, a
/// field of the input or output struct.
#[derive(Debug, Clone)]
struct El {
    o: Out,
    /// The interpolation mode (`PSV0`; outputs alone).
    interp: u8,
}

impl El {
    fn decl(&self) -> String {
        if self.o.count == 1 { self.o.ty.to_owned() } else { format!("{}{}", self.o.ty, self.o.count) }
    }

    fn holds(&self, c: u32) -> bool {
        (self.o.first..self.o.first + self.o.count).contains(&c)
    }

    /// Channel `c` (of the row) of the element in `base`.
    fn channel(&self, base: &str, c: u32) -> String {
        if self.o.count == 1 { format!("{base}.{}", self.o.field) } else { format!("{base}.{}.{}", self.o.field, ["x", "y", "z", "w"][(c - self.o.first) as usize]) }
    }

    fn semantic(&self) -> String {
        match self.o.system {
            POSITION => "SV_Position".into(),
            CLIP => format!("SV_ClipDistance{}", self.o.index),
            CULL => format!("SV_CullDistance{}", self.o.index),
            VERTEX_ID => "SV_VertexID".into(),
            INSTANCE_ID => "SV_InstanceID".into(),
            _ => format!("{}{}", self.o.semantic, self.o.index),
        }
    }
}

/// A vertex program's interface, as its translation has it.
#[derive(Default)]
pub(super) struct Vs {
    ins: Vec<El>,
    outs: Vec<El>,
    /// The console's output rows (16-bit ones, how they are packed).
    rows: Box<mesh::Rows>,
}

/// The group of a vertex program: one wave of vertices.
pub(super) fn group(c: &Container, native: &NativeProgram) -> R<Mesh> {
    if !matches!(native.io, StageIo::Vs { .. }) {
        return no("a vertex program without vertex stage data");
    }
    let lw = crate::emit::by_hash::lowering(c);
    let own = crate::emit::by_hash::Lowering { counted: lw.counted, rounded_points: lw.rounded_points, ..Default::default() };
    if lw != own {
        return no(format!("a vertex program the translation lowers in its own way ({lw:?})"));
    }
    let wave = if native.wave64 { 64 } else { 32 };
    Ok(Mesh { threads: wave, max_v: 0, max_p: 0, stride: 0, compute: None, pixel: None, rows: None })
}

/// The elements of a signature part in register order (dxc gives rows in the order declared), and the
/// signature line `sig.py` checks the compiled native by (`tag`).
fn elements(part: &[u8], inputs: bool, modes: &HashMap<(bool, u32, u8, u8), u8>) -> R<(Vec<El>, String)> {
    let prefix = if inputs { "input" } else { "output" };
    let mut line = String::from(if inputs { "// SIGNATURE-IN " } else { "// SIGNATURE " });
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
        let interp = modes.get(&(true, reg, first as u8, 0)).copied().unwrap_or(0);
        if inputs {
            let _ = write!(line, "{name}:{index}:{system}:{ty}:{reg}:{mask}:{interp};");
        } else {
            let _ = write!(line, "{name}:{index}:{system}:{ty}:{reg}:{mask};");
        }
        let ty = match ty {
            1 => "uint",
            2 => "int",
            3 => "float",
            other => return no(format!("{prefix} {name}{index}: component type {other}")),
        };
        let known = if inputs { matches!(system, 0 | VERTEX_ID | INSTANCE_ID) } else { matches!(system, 0 | POSITION | CLIP | CULL) };
        if !known {
            return no(format!("{prefix} {name}{index}: system value {system}"));
        }
        let field = format!("{}{reg}_{first}", if inputs { "i" } else { "o" });
        out.push(El { o: Out { field, semantic: name, index, system, ty, reg, first, count }, interp });
    }
    out.sort_by_key(|e| (e.o.reg, e.o.first));
    Ok((out, line))
}

/// What the vertex stage needs once the structure and the I/O are known. In place of the mesh stage's
/// allocation (a vertex program has none).
pub(super) fn prepare(l: &mut L, c: &Container, allocs: &[Site]) -> R<()> {
    if !allocs.is_empty() {
        return no("a vertex program with an allocation message");
    }
    let t = Container::parse(&l.shader.dxil).map_err(|e| Refused(format!("the translation's container: {e:?}")))?;
    let psv = t.part(FourCC::PSV0).ok_or(Refused("the translation's PSV0".into()))?;
    let modes = |inputs| crate::emit::psv_interps(psv.data, inputs).ok_or(Refused("the translation's PSV0".into()));
    let (ins, in_line) = match t.part(FourCC::ISG1) {
        Some(p) => elements(p.data, true, &modes(true)?)?,
        None => (Vec::new(), "// SIGNATURE-IN ".to_owned()),
    };
    let Some(part) = t.part(FourCC::OSG1) else {
        return no("the translation has no output signature");
    };
    let (outs, out_line) = elements(part.data, false, &modes(false)?)?;
    l.signature = format!("{out_line}\n{in_line}");
    l.vs = Some(Box::new(Vs { ins, outs, rows: mesh::rows(c, l.native)? }));
    Ok(())
}

fn vs<'b>(l: &'b L) -> &'b Vs {
    l.vs.as_deref().expect("a vertex program")
}

/// A vertex input (`lower.rs` `input`, `load_input`) as uint bits.
pub(super) fn input(l: &L, input: &Input) -> R<String> {
    given(vs(l), input)
}

fn given(p: &Vs, input: &Input) -> R<String> {
    let (e, ch) = match *input {
        Input::VertexId => (p.ins.iter().find(|e| e.o.system == VERTEX_ID), 0),
        Input::InstanceId => (p.ins.iter().find(|e| e.o.system == INSTANCE_ID), 0),
        Input::Attribute { row, channel } => {
            let c = u32::from(channel);
            (p.ins.iter().find(|e| e.o.system == 0 && e.o.reg == u32::from(row) && e.holds(c)), c)
        }
        other => return no(format!("an input the lifter does not give ({other:?})")),
    };
    let e = e.ok_or(Refused(format!("{input:?}: an input the translation does not declare")))?;
    let x = e.channel("_in", if e.o.system == 0 { ch } else { e.o.first });
    Ok(match e.o.ty {
        "float" => format!("asuint({x})"),
        "int" => format!("uint({x})"),
        _ => x,
    })
}

/// The output element and channel `pos<n>`'s channel `ch` gives (`lower.rs` `export`: the clip, then the
/// cull distances, in semantic order, four a vector from `pos1` on); none past those declared.
pub(super) fn distance<'a>(outs: impl Iterator<Item = &'a Out>, n: u8, ch: u8) -> Option<(usize, u32)> {
    let mut dists: Vec<(usize, &Out)> = outs.enumerate().filter(|(_, o)| matches!(o.system, CLIP | CULL)).collect();
    dists.sort_by_key(|(_, o)| (o.system, o.index));
    let mut flat = dists.iter().flat_map(|&(i, o)| (0..o.count).map(move |c| (i, o.first + c)));
    flat.nth(usize::from(n - 1) * 4 + usize::from(ch))
}

/// The stores of one export: `(output, channel of its row, bits)`.
fn stores(p: &Vs, target: &Target, vals: &[Option<String>]) -> R<Vec<String>> {
    let put = |id: usize, c: u32, x: &str| {
        let e = &p.outs[id];
        let lhs = e.channel("_out", c);
        match e.o.ty {
            "float" => format!("{lhs} = asfloat({x});"),
            "int" => format!("{lhs} = int({x});"),
            _ => format!("{lhs} = {x};"),
        }
    };
    let mut out = Vec::new();
    if let Target::Param { row, .. } = *target
        && let Some(pack2) = p.rows.packed(row)
    {
        // (an f16 half, declared a 32-bit float on the host)
        for (ch, high, reg, c) in mesh::half_sources(&p.rows, row, pack2) {
            let Some(x) = vals.get(usize::from(ch)).and_then(Option::as_ref) else { continue };
            let Some(e) = p.outs.iter().find(|e| e.o.system == 0 && e.o.reg == reg && e.holds(u32::from(c))) else { continue };
            if e.o.ty != "float" {
                return no(format!("param row {row}: a 16-bit half into a {} output", e.o.ty));
            }
            let bits = if high { format!("({x} >> 16u)") } else { x.clone() };
            out.push(format!("{} = f16tof32({bits});", e.channel("_out", u32::from(c))));
        }
        return Ok(out);
    }
    for ch in 0..4u8 {
        let Some(x) = vals.get(usize::from(ch)).and_then(Option::as_ref) else { continue };
        let c = u32::from(ch);
        let found = match *target {
            Target::Position(0) => p.outs.iter().position(|e| e.o.system == POSITION).map(|id| (id, c)),
            Target::Position(n @ 1..=2) => distance(p.outs.iter().map(|e| &e.o), n, ch),
            Target::Param { row, .. } => {
                if p.rows.marked_half(row, ch) {
                    return no(format!("param row {row}: a 16-bit output the stage data does not mark"));
                }
                p.outs.iter().position(|e| e.o.system == 0 && e.o.reg == u32::from(row) && e.holds(c)).map(|id| (id, c))
            }
            Target::Null | Target::Unread => None,
            ref other => return no(format!("an export to {other:?}")),
        };
        if let Some((id, c)) = found {
            out.push(put(id, c, x));
        }
    }
    Ok(out)
}

/// A vertex export (`lower.rs` `export`).
pub(super) fn export(l: &mut L, s: Site) -> R<()> {
    let e = l.exports[&s].clone();
    let at = l.inst(s).machine.offset;
    if e.compressed {
        return no(format!("{at:#x}: a compressed export"));
    }
    if l.guard_of(s).is_some() {
        return no(format!("{at:#x}: a conditional export"));
    }
    let vals: Vec<Option<String>> = e.values.iter().map(|v| v.map(|v| l.val(v))).collect();
    let lines = stores(vs(l), &e.target, &vals).map_err(|Refused(why)| Refused(format!("{at:#x}: {why}")))?;
    for x in lines {
        l.line(&x);
    }
    Ok(())
}

/// What the lifter cannot give a vertex program, found once its code is written.
pub(super) fn check(l: &L) -> R<()> {
    let uses = |name: &str| l.body.contains(name) || l.pre.contains(name);
    if uses("_lane") {
        return no("a lane's place in its wave (a vertex program: the host packs vertices into waves its own way)");
    }
    if l.firsts > 0 {
        return no("a first-lane read of a value the lanes may hold unlike (a vertex program)");
    }
    Ok(())
}

/// The entry of a vertex program: the input and output structs.
pub(super) fn entry(l: &L, f: &mut String) {
    entry_of(vs(l), f);
}

fn entry_of(p: &Vs, f: &mut String) {
    if !p.ins.is_empty() {
        let _ = writeln!(f, "\nstruct Input\n{{");
        for e in &p.ins {
            let _ = writeln!(f, "    {} {} : {};", e.decl(), e.o.field, e.semantic());
        }
        let _ = writeln!(f, "}};");
    }
    let _ = writeln!(f, "\nstruct Output\n{{");
    for e in &p.outs {
        let m = if e.o.system == 0 { super::draw::modifier(e.interp) } else { "" };
        let _ = writeln!(f, "    {m}{} {} : {};", e.decl(), e.o.field, e.semantic());
    }
    let _ = writeln!(f, "}};\n");
    let _ = writeln!(f, "void main({}out Output _out)\n{{", if p.ins.is_empty() { "" } else { "Input _in, " });
    let _ = writeln!(f, "    _out = (Output)0;");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A signature part of rows (name, index, system, type, register, mask).
    fn part(rows: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
        let (mut head, mut names) = (Vec::new(), Vec::new());
        let base = 8 + 32 * rows.len();
        for &(name, index, system, ty, reg, mask) in rows {
            let at = (base + names.len()) as u32;
            names.extend_from_slice(name.as_bytes());
            names.push(0);
            for w in [0, at, index, system, ty, reg] {
                head.extend_from_slice(&u32::to_le_bytes(w));
            }
            head.extend_from_slice(&[mask, 0, 0, 0, 0, 0, 0, 0]);
        }
        [&u32::to_le_bytes(rows.len() as u32)[..], &u32::to_le_bytes(8)[..], &head, &names].concat()
    }

    fn program() -> Vs {
        let ins = [("POSITION", 0, 0, 3, 0, 0x7), ("SV_VertexID", 0, 6, 1, 3, 0x1), ("BLENDINDICES", 0, 0, 2, 1, 0x3), ("SV_InstanceID", 0, 8, 1, 2, 0x1)];
        let outs = [("TEXCOORD", 1, 0, 3, 1, 0x3), ("SV_Position", 0, 1, 3, 0, 0xF), ("COLOR", 0, 0, 1, 2, 0x4), ("SV_CullDistance", 0, 3, 3, 3, 0x4), ("SV_ClipDistance", 0, 2, 3, 3, 0x3)];
        let modes = HashMap::from([((true, 2, 2, 0), 1)]);
        let (ins, line) = elements(&part(&ins), true, &HashMap::new()).expect("the inputs");
        assert_eq!(line, "// SIGNATURE-IN POSITION:0:0:3:0:7:0;SV_VertexID:0:6:1:3:1:0;BLENDINDICES:0:0:2:1:3:0;SV_InstanceID:0:8:1:2:1:0;");
        let (outs, line) = elements(&part(&outs), false, &modes).expect("the outputs");
        assert!(line.starts_with("// SIGNATURE TEXCOORD:1:0:3:1:3;SV_Position:0:1:3:0:15;"), "{line}");
        Vs { ins, outs, rows: Box::default() }
    }

    #[test]
    fn vertex_inputs_are_read_as_the_translation_reads_them() {
        let p = program();
        let x = |i: Input| given(&p, &i).map_err(|e| e.0);
        assert_eq!(x(Input::VertexId).unwrap(), "_in.i3_0");
        assert_eq!(x(Input::InstanceId).unwrap(), "_in.i2_0");
        assert_eq!(x(Input::Attribute { row: 0, channel: 2 }).unwrap(), "asuint(_in.i0_0.z)");
        assert_eq!(x(Input::Attribute { row: 1, channel: 1 }).unwrap(), "uint(_in.i1_0.y)");
        // must fail: a channel no input holds, a system input's row as an attribute, the primitive id
        assert!(x(Input::Attribute { row: 1, channel: 2 }).is_err());
        assert!(x(Input::Attribute { row: 2, channel: 0 }).is_err());
        assert!(x(Input::PrimitiveId).is_err());
    }

    #[test]
    fn vertex_exports_store_where_the_translation_stores() {
        let p = program();
        let v = |n: usize| (0..4).map(|k| (k < n).then(|| format!("_{k}"))).collect::<Vec<_>>();
        let s = |t: Target, n: usize| stores(&p, &t, &v(n)).map_err(|e| e.0).unwrap();
        assert_eq!(s(Target::Position(0), 4)[3], "_out.o0_0.w = asfloat(_3);");
        let param = |row| Target::Param { usage: crate::native::Usage::Generic, row };
        // (channels the row does not declare are dropped)
        assert_eq!(s(param(1), 4), ["_out.o1_0.x = asfloat(_0);", "_out.o1_0.y = asfloat(_1);"]);
        assert_eq!(s(param(2), 4), ["_out.o2_2 = _2;"]);
        assert!(s(param(7), 4).is_empty(), "a row nothing declares");
        // the clip distances, then the cull distance, whatever order the signature has them in
        assert_eq!(s(Target::Position(1), 4), ["_out.o3_0.x = asfloat(_0);", "_out.o3_0.y = asfloat(_1);", "_out.o3_2 = asfloat(_2);"]);
        assert!(s(Target::Position(2), 4).is_empty());
        assert!(stores(&p, &Target::Primitive, &v(1)).is_err(), "must fail: a primitive export");
    }

    #[test]
    fn eight_distances_fill_two_vectors() {
        let (outs, _) = elements(&part(&[("SV_ClipDistance", 1, 2, 3, 2, 0x3), ("SV_ClipDistance", 0, 2, 3, 1, 0xF)]), false, &HashMap::new()).unwrap();
        let at = |n, ch| distance(outs.iter().map(|e| &e.o), n, ch).map(|(id, c)| (outs[id].o.index, c));
        assert_eq!((at(1, 0), at(1, 3), at(2, 0), at(2, 1), at(2, 2)), (Some((0, 0)), Some((0, 3)), Some((1, 0)), Some((1, 1)), None));
    }

    #[test]
    fn the_vertex_entry_declares_the_interface() {
        let mut f = String::new();
        entry_of(&program(), &mut f);
        for want in [
            "struct Input\n{\n    float3 i0_0 : POSITION0;\n    int2 i1_0 : BLENDINDICES0;\n    uint i2_0 : SV_InstanceID;\n    uint i3_0 : SV_VertexID;\n};",
            "struct Output\n{\n    float4 o0_0 : SV_Position;\n    float2 o1_0 : TEXCOORD1;\n    nointerpolation uint o2_2 : COLOR0;\n    float2 o3_0 : SV_ClipDistance0;\n    float o3_2 : SV_CullDistance0;\n};",
            "void main(Input _in, out Output _out)\n{\n    _out = (Output)0;",
        ] {
            assert!(f.contains(want), "{want:?} not in:\n{f}");
        }
        let mut f = String::new();
        entry_of(&Vs { ins: Vec::new(), ..program() }, &mut f);
        assert!(f.contains("void main(out Output _out)") && !f.contains("struct Input"), "{f}");
        // must fail: rows the native could not declare the same
        let refused = |r, inputs| elements(&part(&[r]), inputs, &HashMap::new()).is_err();
        assert!(refused(("TEXCOORD", 1, 0, 3, 1, 0x5), true), "a mask with a gap");
        assert!(refused(("SV_RenderTargetArrayIndex", 0, 4, 1, 1, 0x1), false), "a target index");
        assert!(refused(("SV_Position", 0, 1, 3, 1, 0xF), true), "a system input not given");
    }
}
