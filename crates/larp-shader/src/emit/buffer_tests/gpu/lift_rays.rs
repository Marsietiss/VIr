//! RECOMP-VS: the programs the translation lowers by a rule of their own (`by_hash::Lowering`).
//! A rule that only says how two host waves reach what one console wave gives (`alike`, `halves`,
//! `batch`) asks nothing of the lifter: it finds what the lanes hold alike itself and refuses what it
//! cannot. The changes `LARP_REFLECTION_QUALITY` makes in the rays' cull and their set-ups
//! (`lower/reflections.rs`, from Darner) are made here at the same instructions, to the same values.

use super::*;
use crate::emit::by_hash::{Lowering, Reflections};
use crate::emit::{REFLECTION_FRAME as FRAME, REFLECTION_RATES as RATES, USER_REFLECTIONS};

/// What of `lw` the lifter follows.
pub(super) fn followed(lw: &Lowering) -> Lowering {
    let rays = lw.reflections.filter(|r| matches!(r, Reflections::Cull | Reflections::OpaqueRays { .. }));
    Lowering { alike: lw.alike, halves: lw.halves, batch: lw.batch, reflections: rays, ..Default::default() }
}

/// The registers the change `r` reads where other instructions hold them: (the instruction, the register).
fn places(r: Reflections) -> Vec<(usize, Reg)> {
    match r {
        Reflections::Cull => vec![(0x0990, Reg::V(12)), (0x0038, Reg::S(6)), (0x019c, Reg::V(2)), (0x01a0, Reg::V(3)), (0x0a3c, Reg::V(21))],
        Reflections::OpaqueRays { frame: (at, sgpr), numbers, .. } => {
            let mut all = vec![(at, Reg::S(sgpr))];
            if numbers {
                all.extend([(0x0328, Reg::V(10)), (0x0328, Reg::V(11)), (0x1a90, Reg::S(15))]);
            }
            all
        }
        _ => Vec::new(),
    }
}

/// Whether the change `r` makes the instruction at byte `offset` give another value (each lane its own).
pub(super) fn changes(r: Option<Reflections>, offset: usize) -> bool {
    match r {
        Some(Reflections::Cull) => matches!(offset, 0x0a08 | 0x0a4c | 0x0b94),
        Some(Reflections::OpaqueRays { table, numbers, .. }) => offset == table || numbers && matches!(offset, 0x1ab8 | 0x1abc),
        _ => false,
    }
}

/// The value register `reg` holds where the instruction at byte `at` reads it.
fn held(l: &L, at: usize, reg: Reg) -> R<Value> {
    l.p.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| i.machine.offset == at)
        .and_then(|i| i.read(reg))
        .ok_or(Refused(format!("{at:#x}: a register the reflections' change reads")))
}

/// The values the change reads, needed beside what the program's own results need.
pub(super) fn needs(l: &mut L, work: &mut Vec<Need>) -> R<()> {
    for (at, reg) in l.rays.map(places).unwrap_or_default() {
        let v = held(l, at, reg)?;
        l.need_value(v, work);
    }
    Ok(())
}

/// A word of the host's, bound as the translation binds it.
fn host(l: &mut L, dword: u32) -> R<String> {
    let u = l
        .shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(USER_REFLECTIONS) && u.slot == 0 && u.dword == dword)
        .map(|u| u.index)
        .ok_or(Refused(format!("the host's word {dword} of the reflections")))?;
    l.ud_dwords = l.ud_dwords.max(u + 1);
    Ok(match l.zero {
        Some(_) => format!("ud[{}u + _zero][{}]", u / 4, u % 4),
        None => format!("ud[{}][{}]", u / 4, u % 4),
    })
}

fn word(l: &mut L, expr: &str) -> String {
    let k = l.temp();
    l.line(&format!("uint q{k} = {expr};"));
    format!("q{k}")
}

fn at(l: &mut L, place: usize, reg: Reg) -> R<String> {
    let v = held(l, place, reg)?;
    Ok(l.val(v))
}

/// `rq_rate`: the rate of `layer` (0 opaque, 1 glass, 2 water) in the host's word.
fn rate(l: &mut L) -> R<String> {
    let layer = at(l, 0x0038, Reg::S(6))?;
    let rates = host(l, RATES)?;
    Ok(word(l, &format!("({layer} < 3u) ? (({rates} >> (({layer} << 2u) & 31u)) & 7u) : 0u")))
}

/// `rq_share`: the share an adaptive pixel gets, 0 to 3, by its rate and the title's level.
fn share(l: &mut L, rate: &str, level: &str) -> String {
    word(l, &format!("({rate} == 7u) ? {level} : (({rate} == 6u) ? min({level} + 1u, 3u) : min({level}, 2u))"))
}

/// The title's level, 0 to 3, as 0x0a08's register carries it (level + 1).
fn level(l: &mut L) -> R<String> {
    let v = at(l, 0x0a3c, Reg::V(21))?;
    Ok(word(l, &format!("({v} - 1u) & 3u")))
}

/// `rq_place`: where a pixel stands, 0 to 3, in a random order of its block's four.
fn place(l: &mut L, [bx, by]: [&str; 2], cycle: &str, tag: u32, [lx, ly]: [&str; 2]) -> String {
    let mut h = word(l, &format!("(({bx} << 16u) | {by}) ^ 0x9e3779b9u"));
    for mix in [cycle.to_owned(), format!("{tag:#x}u")] {
        h = word(l, &format!("{h} ^ ({mix} + ({h} << 6u) + ({h} >> 2u))"));
    }
    for (shift, by) in [(16, 0x21f0_aaadu32), (15, 0xf35a_2d97)] {
        h = word(l, &format!("({h} ^ ({h} >> {shift}u)) * {by:#x}u"));
    }
    h = word(l, &format!("{h} ^ ({h} >> 15u)"));
    // (which two pixels go first, three ways; which of the pairs; the order in each)
    let pair = word(l, &format!("(({h} & 0xffffu) * 3u) >> 16u"));
    let high = word(l, &format!("(({pair} == 0u) ? {ly} : (({pair} == 1u) ? {lx} : ({lx} ^ {ly}))) ^ (({h} >> 16u) & 1u)"));
    let turn = format!("(({high} == 0u) ? (({h} >> 17u) & 1u) : (({h} >> 18u) & 1u))");
    let low = word(l, &format!("(({pair} == 0u) ? {lx} : {ly}) ^ {turn}"));
    word(l, &format!("({high} << 1u) | {low}"))
}

/// The bits `r` an instruction gives, as the change has them.
pub(super) fn changed(l: &mut L, inst: &ir::Inst, r: String) -> R<String> {
    match l.rays {
        // (the level carried to where its answer is used: the code compares it with 0 alone)
        Some(Reflections::Cull) if inst.machine.offset == 0x0a08 => {
            let v = at(l, 0x0990, Reg::V(12))?;
            Ok(format!("(({v} & 3u) + 1u)"))
        }
        // (the ray's word: with an adaptive rate the pixel's share in bits 24 and 25)
        Some(Reflections::Cull) if inst.machine.offset == 0x0b94 => {
            let (rate, level) = (rate(l)?, level(l)?);
            let share = share(l, &rate, &level);
            let r = word(l, &r);
            Ok(format!("(({rate} >= 5u) ? (({r} & 0xfcffffffu) | ({share} << 24u)) : {r})"))
        }
        // (the place in the 128x128 table of samples, moved each of the 8 turns of its layers)
        Some(Reflections::OpaqueRays { table, frame: (place, sgpr), .. }) if inst.machine.offset == table => {
            let frame = at(l, place, Reg::S(sgpr))?;
            let r = word(l, &r);
            let turn = word(l, &format!("({frame} >> 3u) & 7u"));
            let moved = word(l, &format!("(((({r} >> 7u) + {turn} * 89u) & 127u) << 7u) | (({r} + {turn} * 37u) & 127u)"));
            Ok(format!("(({} != 0u) ? {moved} : {r})", host(l, RATES)?))
        }
        // (its two random bytes: `256 u - 0.5` of a hash of pixel, try and frame)
        Some(Reflections::OpaqueRays { numbers: true, .. }) if matches!(inst.machine.offset, 0x1ab8 | 0x1abc) => {
            let (x, y) = (at(l, 0x0328, Reg::V(10))?, at(l, 0x0328, Reg::V(11))?);
            let attempt = at(l, 0x1a90, Reg::S(15))?;
            let x = format!("({x} ^ ({attempt} << 16u))");
            let r = word(l, &r);
            let u = random(l, &x, &y, inst.machine.offset == 0x1ab8)?;
            Ok(format!("(({} != 0u) ? {u} : {r})", host(l, RATES)?))
        }
        _ => Ok(r),
    }
}

/// `reflection_number`: PCG3D (Jarzynski and Olano, 2020) of pixel, try and frame, as the bits of `256 u - 0.5`.
fn random(l: &mut L, x: &str, y: &str, second: bool) -> R<String> {
    let z = host(l, FRAME)?;
    let mut v: Vec<String> = [x, y, z.as_str()].iter().map(|a| word(l, &format!("{a} * 1664525u + 1013904223u"))).collect();
    for round in 0..2 {
        for (i, j, k) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
            v[i] = word(l, &format!("{} + {} * {}", v[i], v[j], v[k]));
        }
        if round == 0 {
            for a in &mut v {
                *a = word(l, &format!("{a} ^ ({a} >> 16u)"));
            }
        }
    }
    let k = l.temp();
    // (256 / 2^24 is exact, the product too; the sum rounds once, as the translation's)
    l.line(&format!("precise float q{k} = float({} >> 8u) * asfloat({:#x}u) + -0.5f;", v[usize::from(second)], (256.0f32 / 16_777_216.0).to_bits()));
    Ok(format!("asuint(q{k})"))
}

/// The compare `c` ("this ray is kept"): the layer's rate in place of the title's budget, where it has one.
pub(super) fn kept(l: &mut L, inst: &ir::Inst, c: String) -> R<String> {
    if l.rays != Some(Reflections::Cull) || inst.machine.offset != 0x0a4c {
        return Ok(c);
    }
    let (x, y) = (at(l, 0x019c, Reg::V(2))?, at(l, 0x01a0, Reg::V(3))?);
    let level = level(l)?;
    let frame = host(l, FRAME)?;
    let frame = word(l, &frame);
    let rate = rate(l)?;
    let sparse = format!("({rate} - 5u < 2u)");
    let cycle = word(l, &format!("{sparse} ? ({frame} >> 4u) : ({frame} >> 2u)"));
    let (bx, by) = (word(l, &format!("{x} >> 1u")), word(l, &format!("{y} >> 1u")));
    let (fx, fy) = (word(l, &format!("{bx} >> 1u")), word(l, &format!("{by} >> 1u")));
    let (ix, iy) = (format!("({x} & 1u)"), format!("({y} & 1u)"));
    let (qx, qy) = (format!("({bx} & 1u)"), format!("({by} & 1u)"));
    let pixel = place(l, [&bx, &by], &cycle, 0x424c_4b53, [&ix, &iy]);
    let quad = place(l, [&fx, &fy], &cycle, 0x5355_5052, [&qx, &qy]);
    let turn = |place: &str, step: &str| format!("(({place} - ({step})) & 3u)");
    // (1 to 4 of each four pixels, by the rate or, at 7, by the pixel's own level)
    let count = word(l, &format!("({rate} == 7u) ? {level} + 1u : {rate}"));
    let dense = format!("({} < {count})", turn(&pixel, &format!("{frame} * {count}")));
    // (5 and 6: 1/16, 1/8, 1/4, 1/2, over 4x4 pixels)
    let one_16 = format!("({} == 0u && {} == 0u)", turn(&quad, &frame), turn(&pixel, &format!("{frame} >> 2u")));
    let one_8 = format!("({} < 2u && {} == 0u)", turn(&quad, &format!("({frame} & 1u) << 1u")), turn(&pixel, &format!("{frame} >> 1u")));
    let one_4 = format!("({} == 0u)", turn(&pixel, &frame));
    let one_2 = format!("({} < 2u)", turn(&pixel, &format!("{frame} << 1u")));
    let share = share(l, &rate, &level);
    let few = format!("(({share} == 0u) ? {one_16} : (({share} == 1u) ? {one_8} : (({share} == 2u) ? {one_4} : {one_2})))");
    Ok(format!("(({rate} != 0u) ? ({sparse} ? {few} : {dense}) : ({c}))"))
}

// ---- the node test (`image_bvh_intersect_ray`, `image_bvh64_intersect_ray`; `emit/intersect.rs`) ----

/// What of the host's the program's node tests read.
#[derive(Default)]
pub(super) struct Nodes {
    /// Title memory: its directory (`SLOT_MEMORY`) and the ring of pages without a copy (`SLOT_FAULTS`).
    memory: bool,
}

/// The declarations the node tests need (`shader.rs` `root_srv_handle`, `root_uav_handle`: space 1).
pub(super) fn header(l: &L, f: &mut String) {
    use crate::emit::shader::{SLOT_FAULTS, SLOT_MEMORY};
    use std::fmt::Write as _;
    if l.nodes.memory {
        let _ = writeln!(f, "ByteAddressBuffer memdir : register(t{SLOT_MEMORY}, space1);");
        let _ = writeln!(f, "RWByteAddressBuffer memfaults : register(u{SLOT_FAULTS}, space1);");
    }
}

fn nodes_of(l: &L, s: Site) -> R<crate::resource::BvhNodes> {
    l.bvh.iter().find(|n| n.0 == s).map(|n| n.1).ok_or(Refused(format!("{:#x}: an untracked ray-tracing structure", l.inst(s).machine.offset)))
}

/// The registers of the node test's operands: the pointer (two in the 64-bit form), the extent, the origin,
/// the direction and its inverse.
fn operand_regs(inst: &ir::Inst) -> Vec<u8> {
    let Fields::Image { addr, .. } = &inst.fields else { return Vec::new() };
    let mut regs = Vec::new();
    for a in addr {
        if let Operand::Vector { reg, dwords } = *a {
            regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    regs
}

/// What the node test reads besides its operands: the descriptor of a host buffer, or the descriptor's two
/// address dwords made from numbers.
pub(super) fn need_node(l: &mut L, s: Site, work: &mut Vec<Need>) -> R<()> {
    let inst = l.inst(s);
    let at = inst.machine.offset;
    match nodes_of(l, s)? {
        crate::resource::BvhNodes::Resource => l.need_source(s, work),
        crate::resource::BvhNodes::Memory { .. } => {
            let Fields::Image { rsrc: Operand::Scalar { code, .. }, .. } = inst.fields else {
                return no(format!("{at:#x}: a ray-tracing structure descriptor not in SGPRs"));
            };
            for k in 0..2 {
                let v = inst.read(Reg::S(code + k)).ok_or(Refused(format!("{at:#x}: an unread operand")))?;
                l.need_value(v, work);
            }
            Ok(())
        }
    }
}

/// Where the node is: a raw view and its byte (the second half of a 128-byte node in title memory has a look
/// of its own, made where it is read).
enum At {
    Buffer { handle: String, byte: String },
    Memory { handle: String, byte: String, low: String, high: String },
}

/// The host's word `USER_MEMORY_BASE` (the heap slot of the first copy of title memory).
fn memory_base(l: &mut L) -> R<String> {
    let u = l
        .shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(crate::emit::shader::USER_MEMORY_BASE) && u.slot == 0 && u.dword == 0)
        .map(|u| u.index)
        .ok_or(Refused("the host's word of title memory's copies".into()))?;
    l.ud_dwords = l.ud_dwords.max(u + 1);
    Ok(match l.zero {
        Some(_) => format!("ud[{}u + _zero][{}]", u / 4, u % 4),
        None => format!("ud[{}][{}]", u / 4, u % 4),
    })
}

/// `Lower::memory`: the copy holding title address `low`/`high` and the address's byte in it, through the
/// directory of 64 KiB pages; a page without a copy is noted in the ring (by the lanes `guard` lets run).
fn memory(l: &mut L, low: &str, high: &str, guard: Option<&str>) -> R<(String, String)> {
    use crate::emit::shader::{MEMORY_FAULTS, MEMORY_PAGES};
    l.nodes.memory = true;
    let t = l.temp();
    l.line(&format!("uint pg{t} = min(({low} >> 16u) | (({high} & 0xffu) << 16u), {}u);", MEMORY_PAGES - 1));
    l.line(&format!("uint2 de{t} = memdir.Load2(pg{t} << 3u);"));
    let missing = match guard {
        Some(g) => format!("de{t}.x == 0u && {g}"),
        None => format!("de{t}.x == 0u"),
    };
    let places = if crate::emit::xcost::wrong_cut() { MEMORY_FAULTS } else { MEMORY_FAULTS - 1 };
    l.line(&format!("if ({missing}) memfaults.Store(((pg{t} % {places}u) + 1u) << 2u, pg{t});"));
    let base = memory_base(l)?;
    l.line(&format!("RWByteAddressBuffer mh{t} = ResourceDescriptorHeap[NonUniformResourceIndex({base} + de{t}.x)];"));
    l.line(&format!("uint mb{t} = de{t}.y + ({low} & 0xffffu);"));
    Ok((format!("mh{t}"), format!("mb{t}")))
}

/// `count` dwords of the node from byte `base` + `offset`, four at a time (`bvh_node_words`).
fn node_words(l: &mut L, at: &At, base: Option<&str>, offset: u32, count: u32) -> R<Vec<String>> {
    // (the second half of a 128-byte node: its own look, made once a call)
    let mut second: Option<(String, String)> = None;
    let mut out = Vec::new();
    for start in (0..count).step_by(4) {
        let n = (count - start).min(4);
        let node_byte = offset + 4 * start;
        let (handle, byte) = match at {
            At::Buffer { handle, byte } => (handle.clone(), byte.clone()),
            At::Memory { handle, byte, .. } if node_byte < 64 => (handle.clone(), byte.clone()),
            At::Memory { low, high, .. } => {
                if second.is_none() {
                    // (`address_plus`: 64 bytes on, a carry into the high dword; every lane here runs it)
                    let t = l.temp();
                    l.line(&format!("uint al{t} = {low} + 64u, ah{t} = {high} + (al{t} < {low} ? 1u : 0u);"));
                    let (h, b) = memory(l, &format!("al{t}"), &format!("ah{t}"), None)?;
                    second = Some((h, format!("({b} - 64u)")));
                }
                second.clone().expect("made")
            }
        };
        let byte = match base {
            Some(b) => format!("{byte} + {b} + {node_byte}u"),
            None => format!("{byte} + {node_byte}u"),
        };
        let t = l.temp();
        match n {
            1 => {
                l.line(&format!("uint nw{t} = {handle}.Load({byte});"));
                out.push(format!("nw{t}"));
            }
            _ => {
                l.line(&format!("uint{n} nw{t} = {handle}.Load{n}({byte});"));
                out.extend((0..n as usize).map(|k| format!("nw{t}.{}", ["x", "y", "z", "w"][k])));
            }
        }
    }
    Ok(out)
}

/// The node test, as the translation makes it (`emit/intersect.rs` `bvh`): four result dwords by the node's
/// kind, the box test for kinds 4 and 5, the triangle test for 0-3, a triangle's miss for 6 and 7; float
/// operations in the translation's order (`-Gis`: none fused or reordered).
pub(super) fn node_test(l: &mut L, s: Site) -> R<()> {
    use crate::bvh;
    let inst = l.inst(s);
    let name = inst.name();
    let at = inst.machine.offset;
    let Fields::Image { data, rsrc, dmask, a16, d16, tfe, lwe, .. } = &inst.fields else { unreachable!() };
    if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
        return no(format!("{at:#x}: a ray-tracing node test with 16-bit operands or a partial result"));
    }
    let wide = name == "image_bvh64_intersect_ray";
    let regs = operand_regs(inst);
    if regs.len() != if wide { 12 } else { 11 } {
        return no(format!("{at:#x}: a ray-tracing node test's operands"));
    }
    let Operand::Vector { reg: dst, .. } = *data else {
        return no(format!("{at:#x}: a ray-tracing node test's result"));
    };
    let nodes = nodes_of(l, s)?;
    let sort = match nodes {
        crate::resource::BvhNodes::Resource => true,
        crate::resource::BvhNodes::Memory { word1, word3 } => {
            if word3 & bvh::RETURN_BARYCENTRICS == 0 {
                return no(format!("{at:#x}: a ray-tracing structure that returns triangle ids"));
            }
            word1 & bvh::BOX_SORT != 0
        }
    };
    let mut x = Vec::new();
    for &r in &regs {
        let v = inst.read(Reg::V(r)).ok_or(Refused(format!("{at:#x}: an unread operand")))?;
        x.push(l.val(v));
    }
    let outs: Vec<(Value, Option<Value>)> = (0..4u8)
        .map(|k| inst.write(Reg::V(dst + k)).map(|w| (w, inst.read(Reg::V(dst + k)))))
        .collect::<Option<Vec<_>>>()
        .ok_or(Refused(format!("{at:#x}: {name}: its results")))?;
    let guard = match l.guard_of(s) {
        Some(g) => Some(l.boolean(g)?),
        None => None,
    };
    let t = l.temp();
    let p = format!("rp{t}");
    l.line(&format!("uint {p} = {};", x[0]));
    let f: Vec<String> = x[1 + usize::from(wide)..].iter().map(|v| format!("asfloat({v})")).collect();
    l.line(&format!("float re{t} = {};", f[0]));
    l.line(&format!("float3 ro{t} = float3({}, {}, {});", f[1], f[2], f[3]));
    l.line(&format!("float3 rd{t} = float3({}, {}, {});", f[4], f[5], f[6]));
    l.line(&format!("float3 ri{t} = float3({}, {}, {});", f[7], f[8], f[9]));
    let node = match nodes {
        crate::resource::BvhNodes::Resource => {
            let View::Raw { handle, shift } = l.view(s, false)? else {
                return no(format!("{at:#x}: a ray-tracing structure not through a raw view"));
            };
            At::Buffer { handle, byte: format!("shifted(({p} & ~7u) << 3u, {shift})") }
        }
        crate::resource::BvhNodes::Memory { .. } => {
            let Operand::Scalar { code, .. } = *rsrc else {
                return no(format!("{at:#x}: a ray-tracing structure descriptor not in SGPRs"));
            };
            let mut w = Vec::new();
            for k in 0..2 {
                let v = inst.read(Reg::S(code + k)).ok_or(Refused(format!("{at:#x}: an unread operand")))?;
                w.push(l.val(v));
            }
            // (`bvh_address`: the base in 256-byte units plus (pointer >> 3) << 6, in 64 bits)
            let high = if wide { format!("uint64_t({})", x[1]) } else { "0ull".into() };
            l.line(&format!(
                "uint64_t ra{t} = (((uint64_t({} & 0xffu) << 32) | uint64_t({})) << 8) + ((((({high}) << 32) | uint64_t({p})) >> 3) << 6);",
                w[1], w[0]
            ));
            let (low, high) = (format!("ral{t}"), format!("rah{t}"));
            l.line(&format!("uint {low} = uint(ra{t}), {high} = uint(ra{t} >> 32);"));
            let (handle, byte) = memory(l, &low, &high, guard.as_deref())?;
            At::Memory { handle, byte, low, high }
        }
    };
    let r = format!("rr{t}");
    l.line(&format!("uint4 {r};"));
    if let Some(g) = &guard {
        l.line(&format!("if ({g}) {{"));
        l.depth += 1;
    }
    l.line(&format!("uint rk{t} = {p} & 7u;"));
    l.line(&format!("if (({p} & 6u) == 4u) {{"));
    l.depth += 1;
    boxes(l, t, &node, sort)?;
    l.depth -= 1;
    l.line(&format!("}} else if (rk{t} < 4u) {{"));
    l.depth += 1;
    triangle(l, t, &node)?;
    l.depth -= 1;
    l.line("} else {");
    let miss = bvh::MISS.map(|m| format!("{:#x}u", m.to_bits()));
    l.line(&format!("    {r} = uint4({}, {}, {}, {});", miss[0], miss[1], miss[2], miss[3]));
    l.line("}");
    for (k, (w, _)) in outs.iter().enumerate() {
        if l.need.contains(w) {
            let v = l.val(*w);
            l.line(&format!("{v} = {r}.{};", ["x", "y", "z", "w"][k]));
        }
    }
    if guard.is_some() {
        l.depth -= 1;
        l.line("} else {");
        l.depth += 1;
        for (w, old) in &outs {
            if l.need.contains(w) {
                let Some(o) = old else {
                    return no(format!("{at:#x}: {name}: a guarded node test with no old value"));
                };
                let (a, b) = (l.val(*w), l.val(*o));
                l.line(&format!("{a} = {b};"));
            }
        }
        l.depth -= 1;
        l.line("}");
    }
    Ok(())
}

/// The box test (`bvh_boxes`) into `rr<t>`.
fn boxes(l: &mut L, t: usize, node: &At, sort: bool) -> R<()> {
    let children = node_words(l, node, None, 0, 4)?;
    // (32-bit floats: 24 dwords from byte 16; 16-bit: 24 halves in 12 dwords, the low half first)
    l.line(&format!("float bc{t}[24];"));
    l.line(&format!("if ((rp{t} & 7u) == 5u) {{"));
    l.depth += 1;
    let words = node_words(l, node, None, 16, 24)?;
    for (n, w) in words.iter().enumerate() {
        l.line(&format!("bc{t}[{n}] = asfloat({w});"));
    }
    l.depth -= 1;
    l.line("} else {");
    l.depth += 1;
    let words = node_words(l, node, None, 16, 12)?;
    for n in 0..24 {
        let w = &words[n / 2];
        l.line(&format!("bc{t}[{n}] = f16tof32({});", if n % 2 == 1 { format!("{w} >> 16u") } else { w.clone() }));
    }
    l.depth -= 1;
    l.line("}");
    // (the inverse held finite: maximum then minimum)
    l.line(&format!("precise float3 bi{t} = min(max(ri{t}, asfloat({:#x}u)), asfloat({:#x}u));", (-f32::MAX).to_bits(), f32::MAX.to_bits()));
    let exact = crate::emit::ports::bvh_box_exact();
    let checked = if crate::emit::ports::bvh_box_exact_planted() { 0 } else { 3 };
    let none_id = format!("{:#x}u", crate::bvh::NONE);
    l.line(&format!("uint bid{t}[4]; float bdi{t}[4];"));
    for n in 0..4 {
        let b = |k: usize| format!("bc{t}[{}]", 6 * n + k);
        let mut near = Vec::new();
        let mut far = Vec::new();
        for (a, c) in ["x", "y", "z"].iter().enumerate() {
            let k = l.temp();
            l.line(&format!("precise float lo{k} = ({} - ro{t}.{c}) * bi{t}.{c};", b(a)));
            l.line(&format!("precise float hi{k} = ({} - ro{t}.{c}) * bi{t}.{c};", b(3 + a)));
            near.push(format!("min(lo{k}, hi{k})"));
            far.push(format!("max(lo{k}, hi{k})"));
        }
        let k = l.temp();
        l.line(&format!("precise float en{k} = max(max({}, {}), {});", near[0], near[1], near[2]));
        l.line(&format!("precise float le{k} = min(min({}, {}), {});", far[0], far[1], far[2]));
        l.line(&format!("precise float fr{k} = max(en{k}, 0.0f);"));
        if exact {
            let mut hit = vec![format!("le{k} >= fr{k}"), format!("fr{k} <= re{t}")];
            for a in 0..checked {
                hit.insert(a, format!("{} <= {}", b(a), b(3 + a)));
            }
            l.line(&format!("bool bh{k} = {};", hit.join(" && ")));
            l.line(&format!("bid{t}[{n}] = bh{k} ? {} : {none_id}; bdi{t}[{n}] = bh{k} ? fr{k} : asfloat(0x7f800000u);", children[n]));
        } else {
            l.line(&format!("bool bh{k} = le{k} >= fr{k} && en{k} < re{t} && !isnan({});", b(0)));
            l.line(&format!("bid{t}[{n}] = bh{k} ? {} : {none_id}; bdi{t}[{n}] = bh{k} ? en{k} : asfloat(0x7f800000u);", children[n]));
        }
    }
    if sort {
        let swaps = if exact { [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] } else { [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] };
        for (a, b) in swaps {
            let k = l.temp();
            l.line(&format!(
                "{{ bool sw{k} = bdi{t}[{b}] < bdi{t}[{a}]; float da{k} = bdi{t}[{a}], db{k} = bdi{t}[{b}]; uint ia{k} = bid{t}[{a}], ib{k} = bid{t}[{b}]; \
                 bdi{t}[{a}] = sw{k} ? db{k} : da{k}; bdi{t}[{b}] = sw{k} ? da{k} : db{k}; bid{t}[{a}] = sw{k} ? ib{k} : ia{k}; bid{t}[{b}] = sw{k} ? ia{k} : ib{k}; }}"
            ));
        }
    }
    l.line(&format!("rr{t} = uint4(bid{t}[0], bid{t}[1], bid{t}[2], bid{t}[3]);"));
    Ok(())
}

/// The triangle test (`bvh_triangle`) into `rr<t>`: watertight, the ray sheared along its largest axis.
fn triangle(l: &mut L, t: usize, node: &At) -> R<()> {
    use crate::bvh::vertex_map;
    let id = node_words(l, node, None, 60, 1)?.remove(0);
    l.line(&format!("uint ti{t} = {id} >> (rk{t} << 3u);"));
    l.line(&format!("uint tI{t} = ti{t} & 3u, tJ{t} = (ti{t} >> 2u) & 3u;"));
    l.line(&format!("uint tF{t} = (3u - tI{t} - tJ{t}) & 3u;"));
    l.line(&format!(
        "uint tm{t} = rk{t} == 0u ? {:#x}u : (rk{t} == 1u ? {:#x}u : (rk{t} == 2u ? {:#x}u : {:#x}u));",
        vertex_map(0),
        vertex_map(1),
        vertex_map(2),
        vertex_map(3)
    ));
    for (n, which) in ["tF", "tI", "tJ"].iter().enumerate() {
        let k = l.temp();
        l.line(&format!("uint tb{k} = ((tm{t} >> ({which}{t} << 2u)) & 15u) * 12u;"));
        let base = format!("tb{k}");
        let w = node_words(l, node, Some(&base), 0, 3)?;
        l.line(&format!("precise float3 tp{n}_{t} = float3(asfloat({}) - ro{t}.x, asfloat({}) - ro{t}.y, asfloat({}) - ro{t}.z);", w[0], w[1], w[2]));
    }
    l.line(&format!("float3 ts{t} = abs(rd{t});"));
    l.line(&format!("bool txy{t} = ts{t}.x >= ts{t}.y, txz{t} = ts{t}.x >= ts{t}.z, tyz{t} = ts{t}.y >= ts{t}.z;"));
    l.line(&format!("bool tz0{t} = txy{t} && txz{t}, tz1{t} = !txy{t} && tyz{t};"));
    // (component (kz + n) % 3 of q)
    let pick = |q: &str, n: usize| {
        let c = ["x", "y", "z"];
        format!("(tz0{t} ? {q}.{} : (tz1{t} ? {q}.{} : {q}.{}))", c[n % 3], c[(1 + n) % 3], c[(2 + n) % 3])
    };
    l.line(&format!("bool tbk{t} = {} < 0.0f;", pick(&format!("rd{t}"), 0)));
    let axes = |l: &mut L, q: &str, out: &str| {
        let (x, y, z) = (pick(q, 1), pick(q, 2), pick(q, 0));
        l.line(&format!("float3 {out} = float3(tbk{t} ? {y} : {x}, tbk{t} ? {x} : {y}, {z});"));
    };
    axes(l, &format!("rd{t}"), &format!("td{t}"));
    l.line(&format!("float tsz{t} = {};", pick(&format!("ri{t}"), 0)));
    l.line(&format!("precise float tsx{t} = td{t}.x * tsz{t}, tsy{t} = td{t}.y * tsz{t};"));
    for n in 0..3 {
        axes(l, &format!("tp{n}_{t}"), &format!("tq{n}_{t}"));
        l.line(&format!(
            "precise float tx{n}_{t} = tq{n}_{t}.x - tsx{t} * tq{n}_{t}.z, ty{n}_{t} = tq{n}_{t}.y - tsy{t} * tq{n}_{t}.z, tz{n}_{t} = tsz{t} * tq{n}_{t}.z;"
        ));
    }
    // (p * q - r * s)
    l.line(&format!("precise float tu{t} = tx2_{t} * ty1_{t} - ty2_{t} * tx1_{t};"));
    l.line(&format!("precise float tv{t} = tx0_{t} * ty2_{t} - ty0_{t} * tx2_{t};"));
    l.line(&format!("precise float tw{t} = tx1_{t} * ty0_{t} - ty1_{t} * tx0_{t};"));
    l.line(&format!(
        "bool tin{t} = !((tu{t} < 0.0f || tv{t} < 0.0f || tw{t} < 0.0f) && (tu{t} > 0.0f || tv{t} > 0.0f || tw{t} > 0.0f));"
    ));
    l.line(&format!("precise float tdet{t} = tu{t} + (tv{t} + tw{t});"));
    l.line(&format!("precise float tt{t} = (tu{t} * tz0_{t} + tv{t} * tz1_{t}) + tw{t} * tz2_{t};"));
    l.line(&format!(
        "bool thit{t} = tin{t} && ((tdet{t} > 0.0f && tt{t} >= 0.0f) || (tdet{t} < 0.0f && tt{t} <= 0.0f));"
    ));
    let miss = crate::bvh::MISS.map(|m| format!("{:#x}u", m.to_bits()));
    l.line(&format!(
        "rr{t} = thit{t} ? uint4(asuint(tt{t}), asuint(tdet{t}), asuint(tv{t}), asuint(tw{t})) : uint4({}, {}, {}, {});",
        miss[0], miss[1], miss[2], miss[3]
    ));
    Ok(())
}
