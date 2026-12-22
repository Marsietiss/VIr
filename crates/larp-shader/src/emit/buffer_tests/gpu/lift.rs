//! AUTOREWRITE-2: the lifter. A title mesh program's console code, in the translator's SSA
//! (`ir.rs`, as `spill::build` makes it for the translation), written as native HLSL against the
//! translation's lists interface (`shaders/replace/README.md`), for dxc to compile and
//! `tools/same` to judge. Test code: it is in no translation and in no key; what it writes
//! derives from the title's programs and goes to `builds\native-programs`, never into the repo.
//!
//! The shape: one thread a console lane (the HLSL group is the console's, `threads` lanes; lane
//! `t` is console wave `t / 64`'s lane `t % 64`), the console's control flow kept as the
//! structurisation (`structure.rs`) gives it for one lane (a branch on a lane mask is the lane's
//! own branch, as the translation takes it), each vector instruction under its guard, the
//! allocation message (`s_sendmsg` GS_ALLOC_REQ) as `SetMeshOutputCounts` of the counts it asks,
//! set at the end of the last block every thread runs before it, and the exports as the
//! translation writes them (a lane writes its own vertex and primitive). What the lifter cannot
//! write so is refused with the reason; a refused program keeps the translator's form (fail
//! closed: only `same`'s SAME installs a lifted one, `tools/same/lift.sh`).
//!
//! Driver: `lift_programs` (ignored; `tools/same/lift.sh` runs it):
//! - `LARP_LIFT_CONTAINER=<file.cdxil>`: the program;
//! - `LARP_LIFT_OUT=<file.hlsl>`: where its HLSL goes (none: refused or listed only);
//! - `LARP_LIFT_LIST=1`: the SSA listed on stderr first.
//!
//! Prints one line `LIFT-RESULT\t<name>\tLIFTED|REFUSED\t<why>`.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;

use crate::dxbc::{Container, FourCC};
use crate::emit::HostShader;
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::io::{Export, Input, Target};
use crate::ir::{self, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, ResourceType, RootType, StageIo, UsedResource};
use crate::resource::{Address, CODE, MEMORY, Role, Site, Source};
use crate::structure::{Atom, Bool, LaneExit, Structured};

/// RECOMP-1: the pixel stage (`lift_draw.rs`); the hooks here name `draw::`.
#[path = "lift_draw.rs"]
pub(super) mod draw;
#[path = "lift_mesh.rs"]
mod mesh;
/// RECOMP-VS: the vertex stage; the hooks here name `vertex::`.
#[path = "lift_vs.rs"]
mod vertex;
/// RECOMP-VS: descriptors joined by control flow, selected or each lane's own.
#[path = "lift_desc.rs"]
mod desc;
/// RECOMP-VS: buffers picked from the view heap, the sizes of writable views.
#[path = "lift_heap.rs"]
mod heap;
/// RECOMP-VS: single operations (64-bit compares and shifts, cubes, signed products, SDWA destinations).
#[path = "lift_ops.rs"]
mod ops;
#[path = "lift_half.rs"]
mod half;
/// RECOMP-VS: 16-bit arithmetic, VGPR writes picked by M0 or a lane.
#[path = "lift_num.rs"]
mod num;
#[path = "lift_rays.rs"]
mod rays;
/// RECOMP-1: shared tails in the region walk (`lift_tail.rs`).
#[path = "lift_tail.rs"]
mod tail;

const EXEC_LO: u8 = 126;
const EXEC_HI: u8 = 127;
const M0: u8 = 124;
const GS_ALLOC_REQ: u16 = 9;
/// A texel access's view (`L::texel`): [read-only float, read-only uint, writable float,
/// writable uint] by shape (1-D, 2-D, 3-D, 1-D array, 2-D array).
const TEXEL_TYPES: [[&str; 5]; 4] = [
    ["Texture1D<float4>", "Texture2D<float4>", "Texture3D<float4>", "Texture1DArray<float4>", "Texture2DArray<float4>"],
    ["Texture1D<uint4>", "Texture2D<uint4>", "Texture3D<uint4>", "Texture1DArray<uint4>", "Texture2DArray<uint4>"],
    ["RWTexture1D<float4>", "RWTexture2D<float4>", "RWTexture3D<float4>", "RWTexture1DArray<float4>", "RWTexture2DArray<float4>"],
    ["RWTexture1D<uint4>", "RWTexture2D<uint4>", "RWTexture3D<uint4>", "RWTexture1DArray<uint4>", "RWTexture2DArray<uint4>"],
];
/// Characters a lane boolean may take written out; a larger one is refused.
const BOOL_TEXT: usize = 4096;

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// The SSA of `p`, a line an instruction: offset, text, the values it reads and writes.
fn listing(p: &Program, wave64: bool) -> String {
    let mut out = String::new();
    let reg = |r: &Reg| match r {
        Reg::S(n) => format!("s{n}"),
        Reg::V(n) => format!("v{n}"),
        Reg::Scc => "scc".to_owned(),
    };
    let vals = |rs: &[(Reg, Value)]| rs.iter().map(|(r, v)| format!("{}=%{}", reg(r), v.0)).collect::<Vec<_>>().join(" ");
    out += &format!("inputs: {}\n", vals(&p.inputs));
    for (i, b) in p.blocks.iter().enumerate() {
        out += &format!("block {i} @{:#x} preds {:?}\n", b.offset, b.preds);
        for phi in &b.phis {
            out += &format!("  phi {}=%{} <- {:?}\n", reg(&phi.reg), phi.value.0, phi.args.iter().map(|a| a.0).collect::<Vec<_>>());
        }
        for inst in &b.insts {
            out += &format!("  {:06x} {:<48} w[{}] r[{}]\n", inst.machine.offset, inst.machine.text(wave64), vals(&inst.writes), vals(&inst.reads));
        }
        out += &format!("  exit {:?}\n", b.exit);
    }
    out
}

#[derive(Debug)]
struct Refused(String);
type R<T> = Result<T, Refused>;

/// The f16 bits of inline float constants 240..=248 (`lower.rs` `inline_f16`).
const INLINE_F16: [u32; 9] = [0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118];

fn no<T>(why: impl Into<String>) -> R<T> {
    Err(Refused(why.into()))
}

/// A constant operand's bits (integer inline constants are their integer's bits, float ones
/// the float's).
fn constant(code: u8) -> Option<u32> {
    Some(match code {
        128..=192 => u32::from(code - 128),
        193..=208 => (-(i32::from(code) - 192)) as u32,
        240 => 0.5f32.to_bits(),
        241 => (-0.5f32).to_bits(),
        242 => 1.0f32.to_bits(),
        243 => (-1.0f32).to_bits(),
        244 => 2.0f32.to_bits(),
        245 => (-2.0f32).to_bits(),
        246 => 4.0f32.to_bits(),
        247 => (-4.0f32).to_bits(),
        248 => 0x3E22_F983,
        _ => return None,
    })
}

/// The loop of back edge `latch` -> `head` the lifter takes ([`Loop`]): `head` entered from one
/// block outside and from `latch` alone, every block of the loop (those reaching `latch`
/// without passing `head`) going only to blocks of the loop but for its ways out, all to one
/// block: the counted one, a branch of one block (`latch` itself, the branch back, or a block
/// before it whose other way stays in; `latch` then jumps back), and other blocks' branches
/// whose other way stays in (breaks); and no block outside going in but to `head`. None:
/// another shape (the shape check refuses it as a loop). `backs`: every block going back to
/// `head` (`latch` among them); the others go round early ([`Loop::continues`]). `head` may be
/// entered from several blocks outside (a funnel, [`L::funnels`]).
fn natural_loop(p: &Program, exits: &[LaneExit], head: usize, latch: usize, backs: &[usize]) -> Option<Loop> {
    if p.blocks[head].preds.iter().filter(|&&q| q == latch).count() != 1 {
        return None;
    }
    let mut body = vec![head];
    let mut work = backs.to_vec();
    while let Some(x) = work.pop() {
        if body.contains(&x) {
            continue;
        }
        body.push(x);
        work.extend(p.blocks[x].preds.iter().copied());
    }
    if p.blocks[head].preds.iter().all(|q| body.contains(q)) {
        return None;
    }
    // (another way back: a jump, or a branch whose other way stays in, each once)
    let continues: Vec<usize> = backs.iter().copied().filter(|&x| x != latch).collect();
    for &x in &continues {
        let ok = match exits[x] {
            LaneExit::Jump(t) => t == head,
            LaneExit::Branch { taken, not_taken, .. } => {
                taken != not_taken && (taken == head) != (not_taken == head) && body.contains(&if taken == head { not_taken } else { taken })
            }
            _ => false,
        };
        if !ok || p.blocks[head].preds.iter().filter(|&&q| q == x).count() != 1 {
            return None;
        }
    }
    let mut out = Vec::new();
    for &x in &body {
        let ways: Vec<usize> = match exits[x] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End | LaneExit::Indirect => return None,
        };
        out.extend(ways.iter().filter(|t| !body.contains(t)).map(|&t| (x, t)));
        if x != head && p.blocks[x].preds.iter().any(|q| !body.contains(q)) {
            return None;
        }
    }
    // (all ways out to one block, some through a block of their own that only jumps there: a
    // tail, run on the way out)
    let tail_to = |t: usize| match exits[t] {
        LaneExit::Jump(u) if p.blocks[t].preds.len() == 1 && !body.contains(&u) => Some(u),
        _ => None,
    };
    let &(_, first) = out.first()?;
    let after = [Some(first), tail_to(first)]
        .into_iter()
        .flatten()
        .find(|&a| out.iter().all(|&(_, t)| t == a || tail_to(t) == Some(a)))?;
    let tails: HashMap<usize, usize> = out.iter().filter(|&&(_, t)| t != after).map(|&(x, t)| (x, t)).collect();
    if tails.len() != out.iter().filter(|&&(_, t)| t != after).count() || tails.values().collect::<HashSet<_>>().len() != tails.len() {
        return None;
    }
    // (the counted way out: the latch's branch, else the one way out; any other is a break)
    let exit = match out[..] {
        [(x, _)] => x,
        _ if out.iter().any(|&(x, _)| x == latch) => latch,
        // (a latch that only jumps back: the branch of its one way in, if that leaves)
        _ if matches!(exits[latch], LaneExit::Jump(h) if h == head)
            && p.blocks[latch].preds.len() == 1
            && out.iter().any(|&(x, _)| x == p.blocks[latch].preds[0]) =>
        {
            p.blocks[latch].preds[0]
        }
        _ => return None,
    };
    let breaks: Vec<usize> = out.iter().map(|&(x, _)| x).filter(|&x| x != exit).collect();
    if breaks.iter().any(|&x| !matches!(exits[x], LaneExit::Branch { taken, not_taken, .. } if taken != not_taken)) {
        return None;
    }
    let LaneExit::Branch { taken, not_taken, .. } = exits[exit] else { return None };
    let out_way = tails.get(&exit).copied().unwrap_or(after);
    let stay = if taken == out_way { not_taken } else { taken };
    if stay == out_way || (exit == latch) != (stay == head) || exit != latch && !matches!(exits[latch], LaneExit::Jump(h) if h == head) {
        return None;
    }
    body.sort_unstable();
    Some(Loop { latch, exit, stay, stay_on_taken: taken == stay, after, body, counted: false, breaks, tails, aborts: false, continues })
}

/// The scalar loads whose dwords the translation writes as their places in the table
/// (`lower.rs` `descriptor_data`): a load of a descriptor the code keeps per lane
/// (`Resources::lane_copied`) that no access uses as a descriptor, nor another load of as many
/// dwords from its address, and that is no counted view (`by_hash` `COUNTED_VIEWS`).
fn lane_places(res: &crate::resource::Resources, p: &Program, counted: bool) -> HashSet<Site> {
    let used = |load: Site| {
        res.descriptors
            .iter()
            .filter(|d| d.role == Role::Resource)
            .any(|d| d.source.leaves().iter().any(|l| matches!(l, Source::Loaded { load: x, .. } if *x == load)))
    };
    let name = |s: Site| p.blocks[s.0].insts[s.1].name();
    res.lane_copied
        .iter()
        .copied()
        .filter(|&site| {
            let Some(&(_, a)) = res.scalar.iter().find(|(s, _)| *s == site) else { return false };
            let twin = res.scalar.iter().any(|&(s, b)| s != site && b == a && name(s) == name(site) && used(s));
            !used(site) && !twin && a.dynamic.is_none() && !(counted && name(site) == "s_load_dwordx4")
        })
        .collect()
}

/// The program's constant table as the translation keeps it (`lower.rs` `code_dword`): from the
/// lowest constant-table address a scalar or global access or a built descriptor names (a dword
/// boundary), or from the end of the instructions where bytes follow them and that lies higher,
/// to the end of the code; a read past its last dword reads the last.
fn code_table(p: &Program, res: &crate::resource::Resources, code: &[u8]) -> Option<(u32, Vec<u32>)> {
    let first = res
        .scalar
        .iter()
        .map(|s| s.1)
        .chain(res.descriptors.iter().flat_map(|d| {
            d.source.leaves().into_iter().filter_map(|l| match l {
                Source::Built { address, .. } => Some(*address),
                _ => None,
            })
        }))
        .filter(|a| a.param == CODE)
        .map(|a| a.offset & !3)
        .min()?;
    let end = p.blocks.iter().flat_map(|b| b.insts.iter()).map(|i| i.machine.offset + 4 * i.machine.words.len()).max().unwrap_or(0) as u32;
    let first = if (end as usize) < code.len() { first.max(end & !3) } else { first };
    let words: Vec<u32> = code
        .get(first as usize..)?
        .chunks(4)
        .map(|c| {
            let mut w = [0u8; 4];
            w[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(w)
        })
        .collect();
    (!words.is_empty()).then_some((first, words))
}

/// The access that tells each scalar descriptor load's view kind, with the descriptor's first
/// dword in the load (`lower.rs` `descriptor_data`): its first use not by a scalar load, else
/// its first, else (`twin`) that of another load of as many dwords from its address.
fn size_uses(res: &crate::resource::Resources, p: &Program) -> HashMap<Site, (Site, u8)> {
    let mut uses: HashMap<Site, Vec<(Site, u8)>> = HashMap::new();
    for d in res.descriptors.iter().filter(|d| d.role == Role::Resource) {
        let mut mine = Vec::new();
        for leaf in d.source.leaves() {
            if let Source::Loaded { load, first } = *leaf
                && !mine.contains(&load)
            {
                mine.push(load);
                uses.entry(load).or_default().push((d.site, first));
            }
        }
    }
    let inst = |s: Site| &p.blocks[s.0].insts[s.1];
    let use_of = |of: Site| {
        let all = uses.get(&of)?;
        all.iter().find(|u| !matches!(inst(u.0).fields, Fields::Smem { .. })).or(all.first()).copied()
    };
    let mut out = HashMap::new();
    for &(site, a) in &res.scalar {
        if !inst(site).name().starts_with("s_load_dword") {
            continue;
        }
        let twin = || res.scalar.iter().filter(|&&(s, b)| s != site && b == a && inst(s).name() == inst(site).name()).find_map(|&(s, _)| use_of(s));
        if let Some(u) = use_of(site).or_else(twin) {
            out.insert(site, u);
        }
    }
    out
}

/// Waterfall loops the resource tracker does not prove because the descriptor they go over
/// was traced past them (a sampler copied into VGPRs on paths that all load it from one place:
/// `Resources` takes the access through the load): a block that loops to itself on
/// `s_cbranch_execnz`, whose first-lane reads of lane values are read only by equality
/// compares of the read against the lane's own value (each dword) and as the descriptor
/// operands of its image and buffer accesses. Each lane runs the body once whatever lane the
/// loop serves first, and the access reads the descriptor the tracker names, as the translation
/// has it: the reads are the lane's own and the compares true (the loop runs once).
fn lane_own_loops(p: &Program, res: &crate::resource::Resources, readers: &crate::emit::lower::Readers) -> (Vec<Site>, Vec<Value>) {
    let (mut compares, mut reads) = (Vec::new(), Vec::new());
    let tracked: HashSet<Site> = res.descriptors.iter().map(|d| d.site).collect();
    for (b, block) in p.blocks.iter().enumerate() {
        let looping = matches!(block.exit, ir::Exit::Branch { taken, not_taken } if taken == b && not_taken != b)
            && block.insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz");
        if !looping {
            continue;
        }
        // first-lane reads of a VGPR in this block: result -> the lane value read
        let mut first: HashMap<Value, Value> = HashMap::new();
        for inst in &block.insts {
            if inst.name() != "v_readfirstlane_b32" {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else { continue };
            let Some(&Operand::Vector { reg, .. }) = v.src.first() else { continue };
            let (Some(x), Some(w)) = (inst.read(Reg::V(reg)), inst.writes.first()) else { continue };
            first.insert(w.1, x);
        }
        if first.is_empty() {
            continue;
        }
        let mut mine = Vec::new();
        let mut ok = true;
        for (&r, &x) in &first {
            if readers.phis.get(&r).is_some_and(|v| !v.is_empty()) {
                ok = false;
                break;
            }
            for &(ub, ui) in readers.insts.get(&r).into_iter().flatten() {
                let u = &p.blocks[ub].insts[ui];
                if ub != b {
                    ok = false;
                    break;
                }
                if matches!(u.fields, Fields::Image { .. } | Fields::Buffer { .. }) && tracked.contains(&(ub, ui)) {
                    continue;
                }
                let name = u.name();
                let dwords = match name.strip_prefix("v_cmp_eq_").or(name.strip_prefix("v_cmpx_eq_")) {
                    Some("u32" | "i32") => 1u8,
                    Some("u64" | "i64") => 2,
                    _ => {
                        ok = false;
                        break;
                    }
                };
                let Fields::Valu(f) = &u.fields else {
                    ok = false;
                    break;
                };
                if f.abs != 0 || f.neg != 0 || f.sdwa.is_some() || f.dpp.is_some() {
                    ok = false;
                    break;
                }
                // the first lane's dwords on one side, the lane's own on the other
                let pair = |a: &Operand, c: &Operand| -> bool {
                    let (&Operand::Scalar { code, .. }, &Operand::Vector { reg, .. }) = (a, c) else { return false };
                    (0..dwords).all(|k| {
                        let (Some(s), Some(v)) = (u.read(Reg::S(code + k)), u.read(Reg::V(reg + k))) else { return false };
                        first.get(&s) == Some(&v)
                    })
                };
                let (Some(a), Some(c)) = (f.src.first(), f.src.get(1)) else {
                    ok = false;
                    break;
                };
                if !(pair(a, c) || pair(c, a)) {
                    ok = false;
                    break;
                }
                if !mine.contains(&(ub, ui)) {
                    mine.push((ub, ui));
                }
            }
            if !ok {
                break;
            }
        }
        if ok && !mine.is_empty() && !first.keys().any(|r| res.waterfall.reads.contains(r)) {
            compares.extend(mine);
            reads.extend(first.keys().copied());
        }
    }
    (compares, reads)
}

/// A name of a value (`_12`) or a constant (`7u`, `0x1fu`): what a copy can stand for.
fn simple(e: &str) -> bool {
    let b = e.as_bytes();
    if b.len() > 1 && b[0] == b'_' && b[1..].iter().all(u8::is_ascii_digit) {
        return true;
    }
    let Some(body) = e.strip_suffix('u') else { return false };
    if let Some(h) = body.strip_prefix("0x") {
        return !h.is_empty() && h.bytes().all(|c| c.is_ascii_hexdigit());
    }
    !body.is_empty() && body.bytes().all(|c| c.is_ascii_digit())
}

fn hex(x: u32) -> String {
    if x < 10 { format!("{x}u") } else { format!("{x:#x}u") }
}

/// How a descriptor's bytes are read.
#[derive(Debug, Clone)]
enum View {
    /// A raw view `handle`; its bytes begin `shift` before the console's (added to every
    /// offset unless the sum passes 2^32).
    Raw { handle: String, shift: String },
    /// A table's constant view: raw bytes of `handle` from byte `at`, dwords on 4 bytes.
    Constants { handle: String, at: String },
    /// A root SRV of the title's (`t<slot>` space1), from its first byte.
    Root { name: String },
    /// A root CBV (`b<slot>` space1): a view the translation reads through a root view of its
    /// own, at offsets fixed in the code below `end`.
    Rows { name: String, end: u32 },
    /// A typed buffer view `handle` (`Buffer<float4>`).
    Typed { handle: String },
    /// A raw writable view `handle` (`RWByteAddressBuffer`), its bytes beginning `shift` before
    /// the console's as [`View::Raw`]'s; never read early (the program writes memory).
    RawRw { handle: String, shift: String },
    /// The program's own constant table ([`code_table`]): `code_word(byte)`.
    Code,
}

/// What a view's setup reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Setup {
    /// A raw view through the lists (list word, slot, shift).
    Raw,
    /// A constant view through the lists (list word, slot, first byte).
    Constants,
    /// A typed view through the lists.
    TypedList,
    /// A typed view by heap index (`addr >> 5`).
    TypedHeap,
    /// A raw writable view through the lists (list word, slot, shift).
    RawUav,
    /// A raw view by heap index (`addr >> 5`; slot, shift), and a writable one (`heap`).
    RawHeap,
    RawHeapUav,
}

/// A VALU result: integer bits, or a float operation (written `precise`).
enum E {
    U(String),
    F(String),
}

struct Mesh {
    threads: u32,
    max_v: u32,
    max_p: u32,
    stride: u32,
    /// A compute program: its group's shape (`numthreads`), `threads` lanes; no vertices.
    compute: Option<[u32; 3]>,
    /// RECOMP-1: a pixel program (`draw`): its interface; `threads` the console wave.
    pixel: Option<Box<draw::Ps>>,
    /// RECOMP-1: a mesh program's output rows as the translation reads them (`mesh`: 16-bit rows,
    /// the zeroed first entry).
    rows: Option<Box<mesh::Rows>>,
}

/// An element of the translation's vertex output signature (`OSG1`), as the native declares
/// it: a field of the vertex struct.
#[derive(Debug, Clone)]
struct Out {
    field: String,
    semantic: String,
    index: u32,
    system: u32,
    /// `uint`, `int` or `float`.
    ty: &'static str,
    reg: u32,
    first: u32,
    count: u32,
}

/// The rows of a signature part: (name, index, system value, component type, register, mask).
fn signature_rows(part: &[u8]) -> R<Vec<(String, u32, u32, u32, u32, u8)>> {
    use crate::dxbc::u32_at;
    let bad = |_| Refused("the translation's output signature is malformed".into());
    let count = u32_at(part, 0).map_err(bad)? as usize;
    let base = u32_at(part, 4).map_err(bad)? as usize;
    let mut out = Vec::new();
    for i in 0..count.min(64) {
        let at = base + 32 * i;
        if u32_at(part, at).map_err(bad)? != 0 || u32_at(part, at + 28).map_err(bad)? != 0 {
            return no("an output of another stream or of minimum precision");
        }
        let name_at = u32_at(part, at + 4).map_err(bad)? as usize;
        let name = part.get(name_at..).and_then(|s| s.split(|&b| b == 0).next()).ok_or(Refused("a signature name".into()))?;
        let mask = *part.get(at + 24).ok_or(Refused("a signature mask".into()))?;
        out.push((
            String::from_utf8_lossy(name).into_owned(),
            u32_at(part, at + 8).map_err(bad)?,
            u32_at(part, at + 12).map_err(bad)?,
            u32_at(part, at + 16).map_err(bad)?,
            u32_at(part, at + 20).map_err(bad)?,
            mask,
        ));
    }
    Ok(out)
}

/// The vertex outputs the translation declares, and the signature line `lift.sh` checks the
/// compiled native against (`// SIGNATURE name:index:system:type:register:mask;...`).
fn outputs(shader: &HostShader) -> R<(Vec<Out>, String)> {
    let c = Container::parse(&shader.dxil).map_err(|e| Refused(format!("the translation's container: {e:?}")))?;
    let Some(part) = c.part(FourCC::OSG1) else {
        return no("the translation has no output signature");
    };
    if c.part(FourCC::PSG1).is_some_and(|p| crate::dxbc::u32_at(p.data, 0).is_ok_and(|n| n != 0)) {
        return no("per-primitive outputs");
    }
    let rows = signature_rows(part.data)?;
    let mut line = String::from("// SIGNATURE ");
    let mut outs = Vec::new();
    for (name, index, system, ty, reg, mask) in rows {
        let _ = write!(line, "{name}:{index}:{system}:{ty}:{reg}:{mask};");
        let first = u32::from(mask.trailing_zeros() as u8);
        let count = mask.count_ones();
        if mask == 0 || u32::from(mask) >> first != (1 << count) - 1 {
            return no(format!("output {name}{index}: a mask of gaps ({mask:#x})"));
        }
        let ty = match ty {
            1 => "uint",
            2 => "int",
            3 => "float",
            other => return no(format!("output {name}{index}: component type {other}")),
        };
        match system {
            0 => {}
            1 if name.eq_ignore_ascii_case("SV_Position") && count == 4 && ty == "float" => {}
            // (RECOMP-1 `mesh::distances`: clip and cull distances)
            2 | 3 if ty == "float" => {}
            other => return no(format!("output {name}{index}: system value {other}")),
        }
        outs.push(Out { field: format!("o{reg}_{first}"), semantic: name, index, system, ty, reg, first, count });
    }
    if !outs.iter().any(|o| o.system == 1) {
        return no("no position output");
    }
    Ok((outs, line))
}

struct Alloc {
    m0: Value,
    /// The block at whose end the counts are set.
    at: usize,
}

enum Need {
    Value(Value),
    Lane(Value),
    Scc(Value),
    MaskPhi(Value),
}

/// A loop the lifter takes ([`natural_loop`]): entered at its first block from one block
/// outside, left by one branch ([`Loop::exit`]) and maybe by others to the same block
/// ([`Loop::breaks`]), with one edge back to its first block. Its
/// threads may leave it apart (a branch on each thread's own condition) where no scalar value
/// made in it is read after it.
#[derive(Clone, Debug)]
struct Loop {
    /// The block that goes back (its branch, or a jump).
    latch: usize,
    /// The block whose branch leaves the loop: `latch`, or a block before it whose other way
    /// (`stay`) leads on to `latch` (which then jumps back).
    exit: usize,
    /// `exit`'s way that stays in the loop: the first block when `exit` is `latch`.
    stay: usize,
    /// `exit` stays on `taken`.
    stay_on_taken: bool,
    /// The block after the loop.
    after: usize,
    /// The loop's blocks.
    body: Vec<usize>,
    /// The translation counts its rounds to the limit ([`iteration_limit`]) and leaves it
    /// there by `exit`'s way out (`lower.rs`: `count_iteration`, `folded_latch`).
    counted: bool,
    /// Blocks of the loop whose branch leaves it too, to `after` (a `break`; the translation
    /// counts only the back edge, so these leave uncounted).
    breaks: Vec<usize>,
    /// Ways out through a tail (by the block that leaves): a block of its own that only jumps
    /// to `after`, run on the way out.
    tails: HashMap<usize, usize>,
    /// Counted at the latch, which jumps back: past the limit the thread returns (the
    /// translation's `abort_block`), `exit`'s branch uncounted.
    aborts: bool,
    /// Other blocks going back to the first (a `continue`): a branch whose other way stays in,
    /// or a jump; each counted as the translation counts a back edge ([`L::go_round`]).
    continues: Vec<usize>,
}

/// The rounds after which the translation leaves a counted loop, per thread and entry: its
/// mesh programs' limit, or its compute programs' (`by_hash` `COMPUTE_ROUNDS`: a program with
/// rounds of its own, `loop_rounds`, is refused, its lowering not the plain one) (`lower.rs`
/// `iteration_limit`; a limit the switch names otherwise).
fn iteration_limit(compute: bool) -> u32 {
    match crate::emit::loop_limit() {
        crate::emit::lower::LOOP_LIMIT if compute => crate::emit::by_hash::COMPUTE_ROUNDS,
        crate::emit::lower::LOOP_LIMIT => 1 << 8,
        named => named,
    }
}

struct L<'a> {
    p: &'a Program,
    st: &'a Structured,
    native: &'a NativeProgram,
    shader: &'a HostShader,
    m: Mesh,
    wave: u32,
    defs: HashMap<Value, Site>,
    phi_at: HashMap<Value, (usize, usize)>,
    input_reg: HashMap<Value, Reg>,
    io_in: HashMap<Value, Input>,
    params: HashMap<Value, (usize, u32)>,
    scalar: HashMap<Site, Address>,
    descs: HashMap<Site, Source>,
    /// Scalar loads of one descriptor the code keeps per lane and only compares
    /// (`Resources::lane_copied`): each dword stands in as its place in the table, as the
    /// translation has it (`lower.rs` `descriptor_data`).
    lane_places: HashSet<Site>,
    /// Scalar loads of descriptors by the access that tells the view's kind, with the
    /// descriptor's first dword in the load (`lower.rs` `descriptor_data`: `use_of`, `twin`):
    /// where the code reads a buffer view's record count as a number.
    size_uses: HashMap<Site, (Site, u8)>,
    exports: HashMap<Site, Export>,
    /// Values the same in every thread of the group (scalars and lane values alike).
    uni: HashSet<Value>,
    /// Compare results whose lane bit is the same in every lane.
    lane_uni: HashSet<Value>,
    /// Mask joins ([`Atom::Phi`]) the same in every lane.
    phi_uni: HashSet<Value>,
    /// Joins at a loop's first block that its back edge brings a value not uniform to (a
    /// thread's own sum round the loop): unlike, whether or not the loop is left together.
    unlike: HashSet<Value>,
    /// Values the same in every lane of a console wave (a first-lane read's result, what
    /// such values and group-uniform ones make), and compare results whose lane bit is.
    wave_uni: HashSet<Value>,
    lane_wave: HashSet<Value>,
    order: Vec<usize>,
    ipdom: Vec<usize>,
    idom: Vec<usize>,
    /// Data values the outputs need.
    need: HashSet<Value>,
    need_lane: HashSet<Value>,
    need_scc: HashSet<Value>,
    need_mphi: HashSet<Value>,
    /// Instructions written for their data results.
    insts: HashSet<Site>,
    /// Compares written for their lane bit, SALU instructions for their SCC.
    lane_insts: HashSet<Site>,
    scc_insts: HashSet<Site>,
    alloc: Option<Alloc>,
    // emission
    body: String,
    depth: usize,
    uints: BTreeSet<u32>,
    bools: BTreeSet<String>,
    tables: bool,
    shifts: bool,
    /// The program's constant table, as the translation keeps it ([`code_table`]): its first
    /// byte in the code and its dwords; `code_used` once a read takes it.
    code: Option<(u32, Vec<u32>)>,
    code_used: bool,
    /// The program's hash as the translation's switches scope it (`by_hash::hash`).
    hash: u64,
    root_srvs: BTreeSet<u8>,
    root_cbvs: BTreeSet<u8>,
    ud_dwords: u32,
    zero: Option<u32>,
    /// `LARP_LIFT_NO_ZERO`: the host's zero row left out (the rows read where the code names them).
    zero_left: bool,
    emitted: Vec<bool>,
    /// Uniform loops, by their first block ([`Loop`]). The shape takes a loop's last block as
    /// one that goes on to the block after the loop.
    loops: HashMap<usize, Loop>,
    /// The loops whose emission has begun.
    entered: HashSet<usize>,
    /// RECOMP-1 `tail`: shared blocks an open branch writes once after its arms, with their flags.
    shared: HashMap<usize, String>,
    /// A loop's other ways out ([`Loop::breaks`]): the block, and the block after the loop.
    breaks: HashMap<usize, usize>,
    /// Loops' ways out through a tail, by the block that leaves ([`Loop::tails`]).
    tails: HashMap<usize, usize>,
    /// Loops' other ways back ([`Loop::continues`]): the block, and the loop's first block.
    continues: HashMap<usize, usize>,
    /// A loop entered from several blocks, by the branch before them all whose ways join again
    /// after the loop: each way that enters sets `enter<head>`, the loop run after the branch
    /// where it is set.
    funnels: HashMap<usize, usize>,
    /// The funnels whose branch is being emitted: reaching the loop's first block sets the flag.
    funnel_open: HashSet<usize>,
    temp: usize,
    /// Values that are another's name or a constant (a copy): written as that, no variable.
    alias: HashMap<u32, String>,
    /// Statements at the program's start, after the inputs: the views whose addresses are
    /// inputs, set up once (handle, list word, shift) where every access can see them.
    pre: String,
    views: HashMap<String, View>,
    outs: Vec<Out>,
    signature: String,
    /// Handles set up at the program's start, and the reads issued there (by their text).
    entry_handles: HashSet<String>,
    early: HashMap<String, usize>,
    /// The block exits as the lifter takes them: the structurisation's, with each branch whose
    /// lane boolean is constant once a waterfall loop's compares are true taken as a jump (the
    /// loop runs once: each lane reads its own descriptor, as the translation has it).
    exits: Vec<LaneExit>,
    /// A waterfall loop's compares (true in every lane) and first-lane reads (each lane's own).
    wf_true: HashSet<Value>,
    wf_reads: HashSet<Value>,
    /// Sampler descriptors by the access that reads them.
    samplers: HashMap<Site, Source>,
    /// Immediate samplers used (`s<n>`, space0: the host's static samplers).
    static_samplers: BTreeSet<usize>,
    /// Static samplers a comparison sample reads (`SamplerComparisonState`).
    static_cmp_samplers: BTreeSet<usize>,
    /// The HLSL type of the typed view `view` makes next.
    typed_ty: &'static str,
    /// The view asked for is written (a raw store or an atomic operation): a writable one.
    raw_rw: bool,
    /// Per block: every thread of the group runs it together (no branch the threads may take
    /// apart lies before it), as the last uniformity pass found.
    together: Vec<bool>,
    /// Dominators and post-dominators of the shape with each loop's back edge going on to the
    /// block after it and its breaks kept (where threads join again: [`L::rejoined`]).
    join_dom: Vec<usize>,
    join_pd: Vec<usize>,
    /// First-lane reads made through group memory (`first<k>`, one array a read).
    firsts: usize,
    /// Per wave-wide branch (block): the lane's own condition, its vote's stand-in, and whether
    /// the wave takes it when some lane's condition holds (else every lane's).
    wide_votes: HashMap<usize, (Bool, Bool, bool)>,
    /// A vote was written: its group memory word.
    votes: bool,
    /// The dither compares `LARP_REFLECTION_QUALITY` changes (`lower/reflections.rs`), by offset.
    reflect_tests: Vec<usize>,
    /// DPP exchanges through group memory (`xch<k>`, and `xon<k>` for the lanes in EXEC).
    xchs: usize,
    /// A compute program's group memory, dwords (`lower/lds.rs`: `_lds`, written when used).
    lds: u32,
    lds_used: bool,
    /// Since the last barrier, in the order the code is written: group memory written, read.
    lds_wrote: bool,
    lds_read: bool,
    xons: BTreeSet<usize>,
    /// Source 0 of the instruction being emitted as read from another lane (DPP).
    src0_dpp: Option<String>,
    /// Widths of the normalized quotients typed-format loads use (`norm<w>`).
    norms: BTreeSet<u32>,
    /// `sin_turns` / `cos_turns` used.
    trig: BTreeSet<&'static str>,
    /// `rcp_rounded` used.
    rcp_rounded: bool,
    /// The counts are the declared maxima, set at the start (the allocation's counts are no
    /// thread's to make).
    maxima: bool,
    /// The translation rounds point samples' coordinates (`by_hash` `rounded_points`).
    rounded_points: bool,
    /// Who reads each value (`lower.rs` `Readers`, for `rcp_quantized`).
    readers: crate::emit::lower::Readers,
    /// RECOMP-VS: a vertex program's interface (`vertex`).
    vs: Option<Box<vertex::Vs>>,
    /// RECOMP-VS: the joined descriptors' variables (`desc`).
    joins: desc::Joins,
    /// RECOMP-VS: what of the host's the views picked from the heap read (`heap`).
    picks: heap::Picks,
    /// (RECOMP-VS: the node tests' structures and what they read of the host's, `lift_rays.rs`)
    bvh: Vec<(Site, crate::resource::BvhNodes)>,
    nodes: rays::Nodes,
    /// RECOMP-VS: what `LARP_REFLECTION_QUALITY` changes in the program (`rays`).
    rays: Option<crate::emit::by_hash::Reflections>,
}

fn is_valu(f: &Fields) -> bool {
    matches!(f, Fields::Valu(_))
}

impl<'a> L<'a> {
    fn is_mask(&self, v: Value) -> bool {
        self.st.masks.contains_key(&v) || self.st.highs.contains_key(&v)
    }

    fn inst(&self, s: Site) -> &'a ir::Inst {
        &self.p.blocks[s.0].insts[s.1]
    }

    fn guard_of(&self, s: Site) -> Option<Bool> {
        self.st.guards[s.0].get(s.1).copied().flatten()
    }

    fn line(&mut self, text: &str) {
        for _ in 0..self.depth + 1 {
            self.body.push_str("    ");
        }
        self.body.push_str(text);
        self.body.push('\n');
    }

    fn val(&mut self, v: Value) -> String {
        if let Some(a) = self.alias.get(&v.0) {
            return a.clone();
        }
        self.uints.insert(v.0);
        format!("_{}", v.0)
    }

    /// Whether every value `expr` names is an input (set before anything else runs).
    fn at_entry(&self, expr: &str) -> bool {
        let b = expr.as_bytes();
        let mut i = 0;
        while i < b.len() {
            let starts = b[i] == b'_' && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_'));
            if starts {
                let mut j = i + 1;
                while j < b.len() && b[j].is_ascii_digit() {
                    j += 1;
                }
                if j == i + 1 {
                    return false; // a name of the prelude's (`_t`, `_lane`, ...)
                }
                let n: u32 = expr[i + 1..j].parse().unwrap_or(u32::MAX);
                if !self.input_reg.contains_key(&Value(n)) || self.alias.contains_key(&n) {
                    return false;
                }
                i = j;
            } else {
                i += 1;
            }
        }
        true
    }

    fn temp(&mut self) -> usize {
        self.temp += 1;
        self.temp
    }

    /// `b` with a waterfall loop's compares true: its value when that makes it constant.
    fn fold(&self, b: Bool) -> Option<bool> {
        if b == Bool::TRUE {
            return Some(true);
        }
        if b == Bool::FALSE {
            return Some(false);
        }
        let (atom, lo, hi) = self.st.bools.node(b)?;
        if let Atom::Lane(v) = atom
            && self.wf_true.contains(&v)
        {
            return self.fold(hi);
        }
        match (self.fold(lo), self.fold(hi)) {
            (Some(x), Some(y)) if x == y => Some(x),
            _ => None,
        }
    }

    /// A compute group of at most one console wave: what is the same in every lane of the
    /// console wave is the same in every thread.
    fn one_wave(&self) -> bool {
        self.m.compute.is_some() && self.m.threads <= self.wave
    }

    /// A wave-wide branch closing `b`: every thread of the group (one console wave) says
    /// whether its condition holds (or fails, for a branch the wave takes when every lane's
    /// does) into one group memory word, and all of them take the branch as the wave does.
    /// The barrier before keeps the last vote's readers from seeing this one's reset.
    fn vote(&mut self, b: usize) -> R<()> {
        let Some(&(when, vote, any)) = self.wide_votes.get(&b) else { return Ok(()) };
        if !self.together.get(b).copied().unwrap_or(false) {
            return no(format!("block {b}: a wave-wide branch where not every thread runs"));
        }
        let c = self.boolean(when)?;
        let v = self.boolean(vote)?;
        self.votes = true;
        self.line("GroupMemoryBarrierWithGroupSync();");
        self.line("if (_t == 0u) _vote = 0u;");
        self.line("GroupMemoryBarrierWithGroupSync();");
        let lane = if any { c } else { format!("!({c})") };
        self.line(&format!("if ({lane}) InterlockedOr(_vote, 1u);"));
        self.line("GroupMemoryBarrierWithGroupSync();");
        self.line(&format!("{v} = _vote {} 0u;", if any { "!=" } else { "==" }));
        Ok(())
    }

    fn bool_uniform(&self, b: Bool) -> bool {
        if b == Bool::TRUE || b == Bool::FALSE {
            return true;
        }
        if let Some(_) = self.fold(b) {
            return true;
        }
        self.st.bools.support(b).iter().all(|a| match *a {
            Atom::Uniform(v) => self.uni.contains(&v),
            Atom::Lane(v) => self.lane_uni.contains(&v) || self.wf_true.contains(&v),
            Atom::Phi(v) => self.phi_uni.contains(&v),
            _ => false,
        })
    }

    /// `b` the same in every lane of a console wave.
    fn bool_wave(&self, b: Bool) -> bool {
        self.bool_uniform(b)
            || self.st.bools.support(b).iter().all(|a| match *a {
                Atom::Uniform(v) => self.uni.contains(&v) || self.wave_uni.contains(&v),
                Atom::Lane(v) => self.lane_uni.contains(&v) || self.wf_true.contains(&v) || self.lane_wave.contains(&v),
                Atom::Phi(v) => self.phi_uni.contains(&v),
                _ => false,
            })
    }

    /// The registers an instruction reads as operands, without EXEC.
    fn operands(&self, inst: &ir::Inst) -> Vec<Reg> {
        ir::operand_reads(self.p, inst)
            .into_iter()
            .filter(|r| !matches!(r, Reg::S(EXEC_LO) | Reg::S(EXEC_HI)))
            // (the destination's old value, where the instruction adds to it or keeps part of it)
            .chain(ops::old_reads(inst).into_iter().filter(|&r| inst.read(r).is_some()))
            .collect()
    }

    /// The values an instruction writes as data, each with the value its register held before.
    fn outs(inst: &ir::Inst) -> Vec<(Value, Option<Value>)> {
        inst.writes
            .iter()
            .filter(|w| w.0 != Reg::Scc)
            .map(|w| (w.1, inst.read(w.0)))
            .collect()
    }

    fn dominates(&self, a: usize, mut b: usize) -> bool {
        loop {
            if a == b {
                return true;
            }
            let up = self.idom[b];
            if up == b || up == usize::MAX {
                return false;
            }
            b = up;
        }
    }

    // ---- what is the same in every thread ----

    /// Which values are the same in every thread of the group. A loop's block is first taken to
    /// leave in every thread together and its joins to stay uniform where their first values
    /// are; a loop whose branch or joins then turn out not uniform is taken back and the pass
    /// made again, until nothing changes.
    fn uniformity(&mut self) {
        let mut assumed: HashSet<usize> = self.loops.keys().copied().collect();
        loop {
            self.uni.clear();
            self.lane_uni.clear();
            self.phi_uni.clear();
            self.wave_uni.clear();
            self.lane_wave.clear();
            self.uniformity_pass(&assumed);
            // (a join taken uniform from its first values that the back edge brings a value not
            // uniform to is unlike, and the pass made again; only a way out not uniform then
            // takes the loop back)
            let mut more = false;
            for &b in &assumed {
                for v in self.unlike_joins(b) {
                    more |= self.unlike.insert(v);
                }
            }
            if more {
                continue;
            }
            let wrong: Vec<usize> = assumed.iter().copied().filter(|&b| !self.loop_uniform(b)).collect();
            if wrong.is_empty() {
                return;
            }
            for b in wrong {
                assumed.remove(&b);
            }
        }
    }

    /// A scalar value (not a lane mask) the loop makes and a block after it reads.
    fn scalar_out(&self, lp: &Loop) -> Option<Value> {
        let inside: HashSet<usize> = lp.body.iter().copied().collect();
        // (a value the same in every thread is made of values that are, none the loop carries
        // round, whose joins are not: the same however many rounds a thread ran)
        let scalar = |r: Reg, v: Value| {
            matches!(r, Reg::S(_) | Reg::Scc) && !matches!(r, Reg::S(EXEC_LO) | Reg::S(EXEC_HI)) && !self.is_mask(v) && !self.uni.contains(&v)
        };
        let mut made = HashSet::new();
        for &x in &lp.body {
            let block = &self.p.blocks[x];
            made.extend(block.phis.iter().filter(|phi| scalar(phi.reg, phi.value)).map(|phi| phi.value));
            for inst in &block.insts {
                made.extend(inst.writes.iter().filter(|w| scalar(w.0, w.1)).map(|w| w.1));
            }
        }
        for (_, block) in self.p.blocks.iter().enumerate().filter(|(b, _)| !inside.contains(b)) {
            if let Some(&v) = block.phis.iter().flat_map(|phi| phi.args.iter()).find(|a| made.contains(a)) {
                return Some(v);
            }
            if let Some(v) = block.insts.iter().flat_map(|inst| inst.reads.iter()).map(|r| r.1).find(|v| made.contains(v)) {
                return Some(v);
            }
        }
        None
    }

    /// The same in every lane that runs block `b` (a first-lane read there reads the lane's
    /// own): made in `b`, under its EXEC, of values the same in every thread or so made, by no
    /// lane's own operation (a lane index, a lane exchange, an atomic, group memory).
    fn alike_where_run(&self, v: Value, b: usize, g: Option<Bool>, depth: u32) -> bool {
        if self.uni.contains(&v) || self.wave_uni.contains(&v) {
            return true;
        }
        if depth > 16 || self.wf_reads.contains(&v) {
            return false;
        }
        let Some(&s) = self.defs.get(&v) else { return false };
        // (made by the lanes that read it, or more: under the read's own EXEC or none)
        if s.0 != b || self.guard_of(s).is_some_and(|d| Some(d) != g) {
            return false;
        }
        let inst = self.inst(s);
        let name = inst.name();
        if name.starts_with("v_mbcnt")
            || name.contains("lane")
            || name.contains("atomic")
            || matches!(&inst.fields, Fields::Valu(x) if x.dpp.is_some())
            || matches!(&inst.fields, Fields::Ds { .. })
        {
            return false;
        }
        self.operands(inst).iter().all(|&r| match inst.read(r) {
            Some(x) => !self.is_mask(x) && self.alike_where_run(x, b, g, depth + 1),
            None => true,
        })
    }

    /// `LARP_LIFT_WHY=1`: what the values `start` are made of, back to the first values not
    /// uniform, on stderr.
    fn why_walk(&self, start: Vec<Value>) {
        let mut work: Vec<(Value, usize)> = start.into_iter().map(|v| (v, 0)).collect();
        let mut seen = HashSet::new();
        while let Some((v, d)) = work.pop() {
            if d > 12 || !seen.insert(v) {
                continue;
            }
            let uni = self.uni.contains(&v) || self.phi_uni.contains(&v);
            if uni && d > 0 {
                eprintln!("lift:   %{} uni true", v.0);
                continue;
            }
            match self.defs.get(&v) {
                Some(&s) => {
                    let i = self.inst(s);
                    let ops: Vec<String> = self.operands(i).iter().filter_map(|&r| i.read(r)).map(|x| format!("%{}{}", x.0, if self.is_mask(x) { format!(" mask {:?}", self.st.masks.get(&x).map(|m| self.st.bools.support(*m))) } else { String::new() })).collect();
                    eprintln!("lift:   %{} uni {uni} by {:#x} {} (block {}; operands {ops:?}; wf {})", v.0, i.machine.offset, i.name(), s.0, i.writes.iter().any(|w| self.wf_reads.contains(&w.1)));
                    for r in self.operands(i) {
                        if let Some(x) = i.read(r) {
                            work.push((x, d + 1));
                        }
                    }
                }
                None => {
                    let phi = self.p.blocks.iter().enumerate().find_map(|(pb, blk)| blk.phis.iter().find(|ph| ph.value == v).map(|ph| (pb, ph.args.clone())));
                    match phi {
                        Some((pb, args)) => {
                            eprintln!(
                                "lift:   %{} uni {uni} (number {}, mask {}) a join at block {pb} of {:?} (together {}; mask join {}, read as a mask {})",
                                v.0,
                                self.uni.contains(&v),
                                self.phi_uni.contains(&v),
                                args.iter().map(|a| a.0).collect::<Vec<_>>(),
                                self.together.get(pb).copied().unwrap_or(false),
                                self.st.phi_masks.contains_key(&v),
                                self.is_mask(v)
                            );
                            work.extend(args.into_iter().map(|a| (a, d + 1)));
                        }
                        None => eprintln!("lift:   %{} uni {uni} (an input)", v.0),
                    }
                }
            }
        }
    }

    /// The places among the loop first at `b`'s ways in of its ways back (the latch's and its
    /// continues').
    fn back_preds(&self, b: usize) -> Vec<usize> {
        let Some(lp) = self.loops.get(&b) else { return Vec::new() };
        let preds = &self.p.blocks[b].preds;
        std::iter::once(lp.latch).chain(lp.continues.iter().copied()).filter_map(|x| preds.iter().position(|&q| q == x)).collect()
    }

    /// The joins at the loop first at `b` the pass took uniform whose value from the back edge
    /// is not ([`Self::loop_uniform`]'s joins).
    fn unlike_joins(&self, b: usize) -> Vec<Value> {
        let ks = self.back_preds(b);
        self.p.blocks[b]
            .phis
            .iter()
            .filter(|phi| {
                ks.iter().any(|&k| {
                    let mask = self.st.phi_masks.get(&phi.value).is_some_and(|e| self.phi_uni.contains(&phi.value) && !self.bool_uniform(e[k]));
                    mask || self.uni.contains(&phi.value) && !self.uni.contains(&phi.args[k])
                })
            })
            .map(|phi| phi.value)
            .collect()
    }

    /// The loop first at `b` is left in every thread together, and its joins' values from its
    /// back edge are as uniform as the pass took them.
    fn loop_uniform(&self, b: usize) -> bool {
        let Some((latch, exit)) = self.loops.get(&b).map(|lp| (lp.latch, lp.exit)) else { return false };
        let LaneExit::Branch { when, .. } = self.exits[exit] else { return false };
        if !self.bool_uniform(when) {
            if env("LARP_LIFT_WHY").as_deref() == Some("1") {
                eprintln!("lift: loop {b}: the way out at block {exit} not uniform (atoms {:?})", self.st.bools.support(when));
                // (what the way out is made of, back to the first value not uniform)
                let start: Vec<Value> = self.st.bools.support(when).iter().filter_map(|a| match *a {
                    Atom::Uniform(v) | Atom::Lane(v) | Atom::Phi(v) => Some(v),
                    _ => None,
                }).collect();
                self.why_walk(start);
            }
            return false;
        }
        if !self.loops[&b].breaks.iter().all(|&x| matches!(self.exits[x], LaneExit::Branch { when, .. } if self.bool_uniform(when))) {
            return false;
        }
        // (a way back that some threads take and others not: they go on apart)
        if !self.loops[&b].continues.iter().all(|&x| match self.exits[x] {
            LaneExit::Branch { when, .. } => self.bool_uniform(when),
            _ => true,
        }) {
            return false;
        }
        let _ = latch;
        let ks = self.back_preds(b);
        if ks.is_empty() {
            return false;
        }
        let why = env("LARP_LIFT_WHY").as_deref() == Some("1");
        ks.iter().all(|&k| self.p.blocks[b].phis.iter().all(|phi| {
            let ok = match self.st.phi_masks.get(&phi.value) {
                Some(edges) => {
                    (!self.phi_uni.contains(&phi.value) || self.bool_uniform(edges[k]))
                        && (!self.uni.contains(&phi.value) || self.uni.contains(&phi.args[k]))
                }
                None => !self.uni.contains(&phi.value) || self.uni.contains(&phi.args[k]),
            };
            if !ok && why {
                // (`LARP_LIFT_WHY=1`: the join that takes the loop back, on stderr)
                let atoms = self.st.phi_masks.get(&phi.value).map(|e| self.st.bools.support(e[k]));
                eprintln!("lift: loop {b}: join %{} not uniform from the back edge (%{}; mask atoms {atoms:?})", phi.value.0, phi.args[k].0);
                self.why_walk(vec![phi.args[k]]);
            }
            ok
        }))
    }

    /// Every thread that runs the block before `b` (its dominator, or the block before the
    /// loops it follows) runs `b`: `b` post-dominates it in the shape with the breaks kept,
    /// the console's threads joined again there (EXEC as before the branch).
    fn rejoined(&self, b: usize, together: &[bool]) -> bool {
        let n = self.p.blocks.len();
        let mut d = self.join_dom.get(b).copied().unwrap_or(usize::MAX);
        while d < n
            && d != b
            && let Some(lp) = self.loops.get(&d)
            && !lp.body.contains(&b)
        {
            let up = self.join_dom[d];
            if up == d {
                return false;
            }
            d = up;
        }
        if d >= n || d == b || !together[d] {
            return false;
        }
        let mut x = d;
        for _ in 0..=n {
            x = match self.join_pd.get(x) {
                Some(&y) if y < n => y,
                _ => return false,
            };
            if x == b {
                return true;
            }
        }
        false
    }

    fn uniformity_pass(&mut self, assumed: &HashSet<usize>) {
        let n = self.p.blocks.len();
        let mut together = vec![false; n];
        // (the group's id, the same in every thread; the group info word, the wave's index in it,
        // in every lane of the console wave: in every thread of a group of one)
        let groups: Vec<Value> =
            self.io_in.iter().filter(|(_, i)| matches!(**i, Input::MeshGroup | Input::GroupId(_))).map(|(v, _)| *v).collect();
        self.uni.extend(groups);
        let info: Vec<Value> = self.io_in.iter().filter(|(_, i)| **i == Input::GroupInfo).map(|(v, _)| *v).collect();
        if self.one_wave() {
            self.uni.extend(info.iter().copied());
        }
        self.wave_uni.extend(info);
        let params: Vec<Value> = self.params.keys().copied().collect();
        self.uni.extend(params);
        let votes: Vec<Value> = self.wide_votes.keys().map(|&b| Value(WIDE_VOTE + b as u32)).collect();
        self.uni.extend(votes);
        for &b in &self.order.clone() {
            let block = &self.p.blocks[b];
            // (a loop taken to be uniform: its back edge is taken as the pass goes, and checked
            // after it, `loop_uniform`)
            let backs: Vec<usize> =
                self.loops.get(&b).map(|lp| std::iter::once(lp.latch).chain(lp.continues.iter().copied()).collect()).unwrap_or_default();
            let back = |q: usize| backs.contains(&q) && assumed.contains(&b);
            // (every way in from a block all threads run, by a jump or a branch they all take
            // alike: a join's value is chosen alike in every thread)
            let alike = b == 0
                || block.preds.iter().all(|&q| {
                    back(q)
                        || together[q]
                            && match self.exits[q] {
                                LaneExit::Jump(_) => true,
                                LaneExit::Branch { when, .. } => self.bool_uniform(when),
                                _ => false,
                            }
                });
            // (or the block where threads that took a branch apart join again: its joins stay
            // unlike, `alike` false; a loop's first block only as the pass assumed its loop)
            together[b] = alike || !self.loops.contains_key(&b) && self.rejoined(b, &together);
            // (a loop's first block entered from one block, the pass taking its loop uniform:
            // every thread there came that way or round the loop, its joins chosen alike, the
            // same in the threads that run it if their values are; a program's threads that left
            // early, a bounds test, do not run it)
            let alike = alike || block.preds.iter().filter(|&&q| !back(q)).count() == 1 && block.preds.iter().any(|&q| back(q));
            for phi in &block.phis {
                if self.unlike.contains(&phi.value) {
                    continue;
                }
                let forward = |k: usize| !back(block.preds[k]);
                if let Some(edges) = self.st.phi_masks.get(&phi.value) {
                    if alike && edges.iter().enumerate().all(|(k, &m)| !forward(k) || self.bool_uniform(m)) {
                        self.phi_uni.insert(phi.value);
                    }
                }
                // (a join the structure took as a mask's that no instruction reads as one, a
                // loop's count: a number, uniform as its values are)
                if (!self.st.phi_masks.contains_key(&phi.value) || !self.is_mask(phi.value))
                    && alike
                    && phi.args.iter().enumerate().all(|(k, a)| !forward(k) || self.uni.contains(a))
                {
                    self.uni.insert(phi.value);
                    // (a number: its bits as a lane mask, each lane its own, are no one value; taken
                    // as unlike there, which only makes less uniform)
                    if phi.args.iter().all(|&a| !self.is_mask(a)) {
                        self.phi_uni.remove(&phi.value);
                    }
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let name = inst.name();
                // (the lanes of a mask counted where every thread runs: [`Self::salu`])
                if name.starts_with("s_bcnt1_i32_b") && together[b] && inst.reads.iter().any(|&(r, v)| r != Reg::Scc && self.is_mask(v)) {
                    for w in &inst.writes {
                        self.wave_uni.insert(w.1);
                        if self.one_wave() {
                            self.uni.insert(w.1);
                        }
                    }
                    continue;
                }
                let lane_dependent = name.starts_with("v_mbcnt")
                    || rays::changes(self.rays, inst.machine.offset)
                    || (name.contains("lane") && !matches!(name, "v_readfirstlane_b32" | "v_readlane_b32"))
                    || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some())
                    || matches!(&inst.fields, Fields::Ds { .. });
                if lane_dependent || inst.writes.iter().any(|w| self.wf_reads.contains(&w.1)) {
                    continue;
                }
                // (the same in every lane of the console wave: a first-lane read's result; what
                // operands that are make, under a guard that is, over old values that are)
                let mut wok = true;
                for r in self.operands(inst) {
                    let Some(v) = inst.read(r) else { continue };
                    if self.is_mask(v) {
                        if let Some(&m) = self.st.masks.get(&v) {
                            wok &= self.bool_wave(m);
                        }
                    } else {
                        wok &= self.uni.contains(&v) || self.wave_uni.contains(&v);
                    }
                }
                if is_valu(&inst.fields) || matches!(inst.fields, Fields::Buffer { .. } | Fields::Image { .. }) {
                    if let Some(g) = self.guard_of((b, i)) {
                        wok &= self.bool_wave(g);
                        for (_, old) in Self::outs(inst) {
                            wok &= old.is_some_and(|o| self.uni.contains(&o) || self.wave_uni.contains(&o));
                        }
                    }
                }
                if wok || matches!(name, "v_readfirstlane_b32" | "v_readlane_b32") {
                    let on_masks = inst
                        .reads
                        .iter()
                        .chain(inst.writes.iter())
                        .any(|&(r, v)| matches!(r, Reg::S(EXEC_LO) | Reg::S(EXEC_HI)) || self.is_mask(v));
                    // (a group of one console wave: the same in every thread)
                    let one = self.one_wave();
                    for w in &inst.writes {
                        if name.starts_with("v_cmp") && self.is_mask(w.1) {
                            self.lane_wave.insert(w.1);
                            if one {
                                self.lane_uni.insert(w.1);
                            }
                        } else if !self.is_mask(w.1) && !(w.0 == Reg::Scc && on_masks) {
                            self.wave_uni.insert(w.1);
                            if one {
                                self.uni.insert(w.1);
                            }
                        }
                    }
                }
                let mut ok = true;
                for r in self.operands(inst) {
                    let Some(v) = inst.read(r) else { continue };
                    if self.is_mask(v) {
                        if let Some(&m) = self.st.masks.get(&v) {
                            ok &= self.bool_uniform(m);
                        }
                    } else {
                        ok &= self.uni.contains(&v);
                    }
                }
                if is_valu(&inst.fields) || matches!(inst.fields, Fields::Buffer { .. } | Fields::Image { .. }) {
                    if let Some(g) = self.guard_of((b, i)) {
                        ok &= self.bool_uniform(g);
                        for (_, old) in Self::outs(inst) {
                            ok &= old.is_some_and(|o| self.uni.contains(&o));
                        }
                    }
                }
                if !ok {
                    continue;
                }
                // (SCC of an operation on lane masks is "some lane of the wave")
                let on_masks = inst
                    .reads
                    .iter()
                    .chain(inst.writes.iter())
                    .any(|&(r, v)| matches!(r, Reg::S(EXEC_LO) | Reg::S(EXEC_HI)) || self.is_mask(v));
                let compare = name.starts_with("v_cmp");
                for w in &inst.writes {
                    if compare && self.is_mask(w.1) {
                        self.lane_uni.insert(w.1);
                    } else if !self.is_mask(w.1) && !(w.0 == Reg::Scc && on_masks) {
                        self.uni.insert(w.1);
                    }
                }
            }
        }
        self.together = together;
    }

    // ---- what the outputs need ----

    fn need_value(&mut self, v: Value, work: &mut Vec<Need>) {
        if self.need.insert(v) {
            work.push(Need::Value(v));
        }
    }

    fn need_scc(&mut self, v: Value, work: &mut Vec<Need>) {
        if self.need_scc.insert(v) {
            work.push(Need::Scc(v));
        }
    }

    fn need_bool(&mut self, b: Bool, work: &mut Vec<Need>) -> R<()> {
        if b == Bool::TRUE || b == Bool::FALSE {
            return Ok(());
        }
        if self.fold(b).is_some() {
            return Ok(());
        }
        for a in self.st.bools.support(b) {
            match a {
                Atom::Lane(v) if self.wf_true.contains(&v) => {}
                Atom::Lane(v) => {
                    if self.need_lane.insert(v) {
                        work.push(Need::Lane(v));
                    }
                }
                Atom::Uniform(v) if v.0 >= WIDE_VOTE => {}
                Atom::Uniform(v) => self.need_scc(v, work),
                Atom::Phi(v) => {
                    if self.need_mphi.insert(v) {
                        work.push(Need::MaskPhi(v));
                    }
                }
                Atom::Constant(_) => {}
                // (RECOMP-1: `s_wqm`'s quad answer, true as the translation takes it: `lower.rs` `atom`)
                Atom::Quad(_) => {}
                // (RECOMP-1 `draw::quad_live`: a pixel kill's quad answer reads its live mask)
                Atom::QuadLive(v) if self.m.pixel.is_some() => {
                    if let Some(&m) = self.st.masks.get(&v) {
                        self.need_bool(m, work)?;
                    }
                }
                other => return no(format!("a lane mask the lifter cannot read ({other:?})")),
            }
        }
        Ok(())
    }

    /// The data operands of `inst` and the masks it reads as lane masks.
    fn need_operands(&mut self, s: Site, work: &mut Vec<Need>) -> R<()> {
        let inst = self.inst(s);
        let at = inst.machine.offset;
        if let Some(o) = half::kept(inst) {
            self.need_value(o, work); // (the half a 16-bit write keeps)
        }
        if self.m.pixel.is_some() && draw::interpolates(inst) {
            for v in draw::interp_reads(self, s) {
                self.need_value(v, work); // (computed weights)
            }
            return Ok(()); // (the host's interpolation of the input: no operand)
        }
        match &inst.fields {
            Fields::Smem { .. } if self.lane_places.contains(&s) => {}
            Fields::Sop { src, .. }
                if inst.name() == "s_ff1_i32_b64"
                    && matches!(src.first(), Some(&Operand::Scalar { code, .. }) if inst.read(Reg::S(code)).is_some_and(|v| self.is_mask(v))) => {}
            Fields::Smem { .. } if self.scalar.get(&s).is_some_and(|a| a.param == CODE) => {
                if let Some(d) = self.scalar[&s].dynamic {
                    self.need_value(d, work);
                }
            }
            // (a descriptor's dwords read as numbers: what its view needs, `size_words`)
            Fields::Smem { .. } if !inst.name().starts_with("s_buffer_") => {
                let Some(&(_, first)) = self.size_uses.get(&s) else {
                    return no(format!("{at:#x}: {} read as numbers (a descriptor nothing reads through, or memory)", inst.name()));
                };
                self.need_from(Source::Loaded { load: s, first }, at, work)?;
            }
            Fields::Smem { soffset, .. } => {
                if let Operand::Scalar { code, .. } = *soffset
                    && code != NULL
                    && let Some(v) = inst.read(Reg::S(code))
                {
                    self.need_value(v, work);
                }
                self.need_source(s, work)?;
            }
            Fields::Buffer { addr, data, soffset, offen, idxen, .. } => {
                let written = match inst.name() {
                    "buffer_store_format_xyzw" | "buffer_store_dwordx4" => 4,
                    "buffer_store_dwordx3" => 3,
                    "buffer_store_dwordx2" | "buffer_atomic_cmpswap" | "buffer_store_format_d16_xyzw" => 2,
                    x if x.starts_with("buffer_store") || x.starts_with("buffer_atomic") => 1,
                    _ => 0,
                };
                if written > 0 {
                    // (the dwords it writes, `buffer_store`, `buffer`)
                    let Some(Operand::Vector { reg, .. }) = *data else {
                        return no(format!("{at:#x}: {}: its data", inst.name()));
                    };
                    for k in 0..written {
                        match inst.read(Reg::V(reg + k)) {
                            Some(v) => self.need_value(v, work),
                            None => return no(format!("{at:#x}: {}: its data", inst.name())),
                        }
                    }
                }
                if let Operand::Vector { reg, .. } = *addr {
                    for k in 0..(u8::from(*idxen) + u8::from(*offen)) {
                        match inst.read(Reg::V(reg + k)) {
                            Some(v) => self.need_value(v, work),
                            None => return no(format!("{at:#x}: a buffer address")),
                        }
                    }
                }
                if let Operand::Scalar { code, .. } = *soffset
                    && code != NULL
                    && let Some(v) = inst.read(Reg::S(code))
                {
                    self.need_value(v, work);
                }
                self.need_source(s, work)?;
            }
            Fields::Flat { .. } => {
                // (the address as the translation reads it: a root view's offset, constant and
                // computed; the 64-bit pointer itself is the bound view)
                let a = self.scalar.get(&s).copied().ok_or(Refused(format!("{at:#x}: an untracked global address")))?;
                if let Some(d) = a.dynamic {
                    self.need_value(d, work);
                }
            }
            Fields::Image { addr, data, d16, .. } => {
                for a in addr {
                    if let Operand::Vector { reg, dwords } = *a {
                        for k in 0..dwords {
                            match inst.read(Reg::V(reg + k)) {
                                Some(v) => self.need_value(v, work),
                                None => return no(format!("{at:#x}: an image address")),
                            }
                        }
                    }
                }
                // (RECOMP-VS: a node test reads a host buffer's descriptor or two dwords of numbers, `lift_rays.rs`)
                if inst.name().starts_with("image_bvh") {
                    rays::need_node(self, s, work)?;
                } else {
                    self.need_source(s, work)?;
                    let name = inst.name();
                    if name.starts_with("image_store") {
                        // (the four channels it writes, `texel`)
                        let Operand::Vector { reg, .. } = *data else {
                            return no(format!("{at:#x}: {name}: its data"));
                        };
                        for k in 0..if *d16 { 2 } else { 4 } {
                            match inst.read(Reg::V(reg + k)) {
                                Some(v) => self.need_value(v, work),
                                None => return no(format!("{at:#x}: {name}: its data")),
                            }
                        }
                    } else if !name.starts_with("image_load") {
                        self.need_sampler(s, work)?;
                    }
                }
            }
            _ => {
                for r in self.operands(inst) {
                    let Some(v) = inst.read(r) else { continue };
                    if r == Reg::Scc {
                        self.need_scc(v, work);
                    } else if self.is_mask(v) {
                        if let Some(&m) = self.st.masks.get(&v) {
                            self.need_bool(m, work)?;
                        }
                    } else {
                        self.need_value(v, work);
                    }
                }
            }
        }
        if matches!(&inst.fields, Fields::Valu(x) if x.dpp.is_some()) {
            for (w, old) in Self::outs(inst) {
                if let Some(o) = old
                    && !self.is_mask(w)
                {
                    self.need_value(o, work);
                }
            }
        }
        // (RECOMP-1: a pixel quad swizzle, `draw::quad_swizzle`, is kept by its guard too)
        if (is_valu(&inst.fields) || matches!(inst.fields, Fields::Buffer { .. } | Fields::Image { .. } | Fields::Flat { .. }) || matches!(inst.fields, Fields::Ds { .. }) && self.m.pixel.is_some())
            && let Some(g) = self.guard_of(s)
        {
            self.need_bool(g, work)?;
            // (a lane mask it writes, EXEC by `v_cmpx` or a compare's: the structure's, no
            // number kept in the lanes it skips)
            for (w, old) in Self::outs(inst) {
                if let Some(o) = old
                    && !self.is_mask(w)
                {
                    self.need_value(o, work);
                }
            }
        }
        Ok(())
    }

    /// What the address of the descriptor an access at `s` reads needs.
    fn need_source(&mut self, s: Site, work: &mut Vec<Need>) -> R<()> {
        let at = self.inst(s).machine.offset;
        let Some(src) = self.descs.get(&s).cloned() else {
            return no(format!("{at:#x}: an untracked descriptor"));
        };
        self.need_from(src, at, work)
    }

    /// What the address of the sampler an access at `s` reads needs.
    fn need_sampler(&mut self, s: Site, work: &mut Vec<Need>) -> R<()> {
        let at = self.inst(s).machine.offset;
        match self.samplers.get(&s).cloned() {
            Some(Source::Constant(_)) => Ok(()),
            Some(src) => self.need_from(src, at, work),
            None => no(format!("{at:#x}: an untracked sampler")),
        }
    }

    fn need_from(&mut self, src: Source, at: usize, work: &mut Vec<Need>) -> R<()> {
        match src {
            Source::Loaded { load, .. } => {
                let li = self.inst(load);
                let Fields::Smem { base, soffset, .. } = &li.fields else {
                    return no(format!("{at:#x}: a descriptor load"));
                };
                let Operand::Scalar { code, .. } = *base else {
                    return no(format!("{at:#x}: a descriptor load"));
                };
                match li.read(Reg::S(code)) {
                    Some(v) => self.need_value(v, work),
                    None => return no(format!("{at:#x}: a descriptor load")),
                }
                if let Operand::Scalar { code, .. } = *soffset
                    && code != NULL
                    && let Some(v) = li.read(Reg::S(code))
                {
                    self.need_value(v, work);
                }
            }
            Source::Built { address, .. } => {
                if let Some(d) = address.dynamic {
                    self.need_value(d, work);
                }
            }
            other => return desc::need(self, &other, at, work),
        }
        Ok(())
    }

    fn needs(&mut self) -> R<()> {
        let mut work = Vec::new();
        let mut sites: Vec<Site> = self.exports.keys().copied().collect();
        sites.sort_unstable();
        for s in sites {
            let e = self.exports[&s].clone();
            for v in e.values.iter().flatten() {
                self.need_value(*v, &mut work);
            }
            if let Some(g) = self.guard_of(s) {
                self.need_bool(g, &mut work)?;
            }
        }
        for b in 0..self.p.blocks.len() {
            if let LaneExit::Branch { when, .. } = self.exits[b] {
                self.need_bool(when, &mut work)?;
            }
        }
        let lanes: Vec<Bool> = self.wide_votes.values().map(|w| w.0).collect();
        for w in lanes {
            self.need_bool(w, &mut work)?;
        }
        if let Some(m0) = self.alloc.as_ref().map(|a| a.m0) {
            self.need_value(m0, &mut work);
        }
        rays::needs(self, &mut work)?;
        // (a compute program gives what it stores: each store, its operands and its guard)
        for b in 0..self.p.blocks.len() {
            for i in 0..self.p.blocks[b].insts.len() {
                let name = self.inst((b, i)).name();
                let writes = name.starts_with("image_store")
                    || name.starts_with("buffer_store")
                    || name.starts_with("buffer_atomic")
                    || matches!(self.inst((b, i)).fields, Fields::Ds { .. }) && !name.starts_with("ds_read");
                if writes && self.insts.insert((b, i)) {
                    self.need_operands((b, i), &mut work)?;
                }
            }
        }
        while let Some(n) = work.pop() {
            match n {
                Need::Value(v) => {
                    if self.input_reg.contains_key(&v) {
                        continue;
                    }
                    if let Some(&(b, k)) = self.phi_at.get(&v) {
                        if self.is_mask(v) {
                            return no(format!("a lane mask joined at block {b} read as a number"));
                        }
                        for a in self.p.blocks[b].phis[k].args.clone() {
                            self.need_value(a, &mut work);
                        }
                        continue;
                    }
                    let Some(&s) = self.defs.get(&v) else {
                        return no(format!("a value with no definition (%{})", v.0));
                    };
                    if self.is_mask(v) {
                        let at = self.inst(s).machine.offset;
                        return no(format!("{at:#x}: a lane mask read as a number ({})", self.inst(s).name()));
                    }
                    if self.insts.insert(s) {
                        self.need_operands(s, &mut work)?;
                    }
                }
                Need::Lane(v) => {
                    let Some(&s) = self.defs.get(&v) else {
                        return no("a compare with no definition");
                    };
                    if self.lane_insts.insert(s) {
                        self.need_operands(s, &mut work)?;
                    }
                }
                Need::Scc(v) => {
                    if let Some(&(b, k)) = self.phi_at.get(&v) {
                        for a in self.p.blocks[b].phis[k].args.clone() {
                            self.need_scc(a, &mut work);
                        }
                        continue;
                    }
                    let Some(&s) = self.defs.get(&v) else {
                        return no("an SCC with no definition");
                    };
                    if self.st.scc_some.contains_key(&v) {
                        let at = self.inst(s).machine.offset;
                        return no(format!("{at:#x}: SCC of a lane mask operation (some lane of the wave)"));
                    }
                    if self.scc_insts.insert(s) {
                        self.need_operands(s, &mut work)?;
                    }
                }
                Need::MaskPhi(v) => {
                    let Some(edges) = self.st.phi_masks.get(&v).cloned() else {
                        return no("a mask join with no edges");
                    };
                    for m in edges {
                        self.need_bool(m, &mut work)?;
                    }
                }
            }
        }
        Ok(())
    }

    // ---- lane booleans ----

    fn atom(&mut self, a: Atom) -> R<String> {
        let named = |l: &mut Self, p: &str, v: Value| {
            let n = format!("{p}_{}", v.0);
            l.bools.insert(n.clone());
            n
        };
        Ok(match a {
            Atom::Lane(v) => named(self, "l", v),
            Atom::Uniform(v) => named(self, "c", v),
            Atom::Phi(v) => named(self, "m", v),
            Atom::Constant(c) => {
                let (lo, hi) = (c as u32, (c >> 32) as u32);
                if self.wave == 32 {
                    format!("((({} >> _lane) & 1u) != 0u)", hex(lo))
                } else {
                    format!("((((_lane < 32u) ? {} : {}) >> (_lane & 31u)) & 1u) != 0u)", hex(lo), hex(hi))
                }
            }
            // (RECOMP-1: `s_wqm`'s "some lane of the quad is set", true as the translation takes it
            // (`lower.rs` `atom`: the lanes it adds only feed derivatives))
            Atom::Quad(_) => "true".into(),
            // (RECOMP-1 `draw::quad_live`: a pixel kill's quad answer)
            Atom::QuadLive(v) if self.m.pixel.is_some() => draw::quad_live(self, v)?,
            other => return no(format!("a lane mask the lifter cannot read ({other:?})")),
        })
    }

    fn boolean(&mut self, b: Bool) -> R<String> {
        let mut memo = HashMap::new();
        self.boolean_in(b, &mut memo)
    }

    fn boolean_in(&mut self, b: Bool, memo: &mut HashMap<Bool, String>) -> R<String> {
        if b == Bool::TRUE {
            return Ok("true".into());
        }
        if b == Bool::FALSE {
            return Ok("false".into());
        }
        if let Some(s) = memo.get(&b) {
            return Ok(s.clone());
        }
        if let Some(k) = self.fold(b) {
            return Ok(if k { "true" } else { "false" }.into());
        }
        let Some((atom, lo, hi)) = self.st.bools.node(b) else {
            return no("a lane mask node");
        };
        if let Atom::Lane(v) = atom
            && self.wf_true.contains(&v)
        {
            return self.boolean_in(hi, memo);
        }
        let a = self.atom(atom)?;
        let s = if lo == Bool::FALSE && hi == Bool::TRUE {
            a
        } else if lo == Bool::TRUE && hi == Bool::FALSE {
            format!("!{a}")
        } else if lo == Bool::FALSE {
            format!("({a} && {})", self.boolean_in(hi, memo)?)
        } else if hi == Bool::FALSE {
            format!("(!{a} && {})", self.boolean_in(lo, memo)?)
        } else if lo == Bool::TRUE {
            format!("(!{a} || {})", self.boolean_in(hi, memo)?)
        } else if hi == Bool::TRUE {
            format!("({a} || {})", self.boolean_in(lo, memo)?)
        } else {
            format!("({a} ? {} : {})", self.boolean_in(hi, memo)?, self.boolean_in(lo, memo)?)
        };
        if s.len() > BOOL_TEXT {
            return no("a lane mask too large to write out");
        }
        memo.insert(b, s.clone());
        Ok(s)
    }

    // ---- operands ----

    /// Operand `op` of `inst` (dword `k` of it) as a `uint`.
    fn src(&mut self, inst: &ir::Inst, op: &Operand, k: u8) -> R<String> {
        let at = inst.machine.offset;
        match *op {
            Operand::Scalar { code, .. } if code == NULL => Ok("0u".into()),
            Operand::Scalar { code, .. } => {
                let Some(v) = inst.read(Reg::S(code + k)) else {
                    return no(format!("{at:#x}: an operand s{}", code + k));
                };
                if self.is_mask(v) {
                    return no(format!("{at:#x}: a lane mask read as a number"));
                }
                Ok(self.val(v))
            }
            Operand::Vector { reg, .. } => {
                let Some(v) = inst.read(Reg::V(reg + k)) else {
                    return no(format!("{at:#x}: an operand v{}", reg + k));
                };
                Ok(self.val(v))
            }
            Operand::Const(c) if k == 0 => match constant(c) {
                Some(x) => Ok(hex(x)),
                None => no(format!("{at:#x}: a special source ({c})")),
            },
            Operand::Literal(x) if k == 0 => Ok(hex(x)),
            _ => no(format!("{at:#x}: a 64-bit constant operand")),
        }
    }

    /// Source `k` of a VALU instruction as a `uint`, with SDWA's select.
    fn vsrc(&mut self, inst: &ir::Inst, k: usize) -> R<String> {
        let Fields::Valu(v) = &inst.fields else { unreachable!() };
        let at = inst.machine.offset;
        let Some(op) = v.src.get(k) else {
            return no(format!("{at:#x}: no source {k}"));
        };
        if k == 0
            && let Some(d) = &self.src0_dpp
        {
            return Ok(d.clone());
        }
        let x = self.src(inst, op, 0)?;
        Ok(match &v.sdwa {
            Some(s) if k < 2 => {
                let sel = s.src_sel[k];
                let sext = s.sext >> k & 1 != 0;
                match (sel, sext) {
                    (6, _) => x,
                    (0..=3, false) => format!("(({x} >> {}u) & 0xffu)", 8 * sel),
                    (4..=5, false) => format!("(({x} >> {}u) & 0xffffu)", 16 * (sel - 4)),
                    (0..=3, true) => format!("uint(int({x} << {}u) >> 24)", 24 - 8 * sel),
                    (4..=5, true) => format!("uint(int({x} << {}u) >> 16)", 16 - 16 * (sel - 4)),
                    _ => return no(format!("{at:#x}: an SDWA select ({sel})")),
                }
            }
            _ => x,
        })
    }

    /// Source `k` of a VALU instruction as the bits of a float, with its absolute value and
    /// negation.
    fn fbits(&mut self, inst: &ir::Inst, k: usize) -> R<String> {
        let Fields::Valu(v) = &inst.fields else { unreachable!() };
        if v.sdwa.is_some_and(|s| s.src_sel.get(k).is_some_and(|&x| x != 6)) {
            return no(format!("{:#x}: SDWA on a float operand", inst.machine.offset));
        }
        let mut x = self.vsrc(inst, k)?;
        if v.abs >> k & 1 != 0 {
            x = format!("({x} & 0x7fffffffu)");
        }
        if v.neg >> k & 1 != 0 {
            x = format!("({x} ^ 0x80000000u)");
        }
        Ok(x)
    }

    fn fsrc(&mut self, inst: &ir::Inst, k: usize) -> R<String> {
        Ok(format!("asfloat({})", self.fbits(inst, k)?))
    }

    /// A lane-mask operand of `inst` as the lane's bit.
    fn mask_src(&mut self, inst: &ir::Inst, op: &Operand) -> R<String> {
        let at = inst.machine.offset;
        match *op {
            Operand::Scalar { code, .. } if code != NULL => {
                let Some(lo) = inst.read(Reg::S(code)) else {
                    return no(format!("{at:#x}: a mask operand"));
                };
                match self.st.masks.get(&lo) {
                    Some(&m) => self.boolean(m),
                    None => no(format!("{at:#x}: a number read as a lane mask")),
                }
            }
            Operand::Const(128) => Ok("false".into()),
            Operand::Const(193) => Ok("true".into()),
            _ => no(format!("{at:#x}: a lane mask operand the lifter cannot read")),
        }
    }

    // ---- inputs ----

    fn inputs(&mut self) -> R<String> {
        let mut out = String::new();
        let mut needed: Vec<Value> = self.input_reg.keys().copied().filter(|v| self.need.contains(v)).collect();
        needed.sort_unstable();
        for v in needed {
            let expr = if let Some(input) = self.io_in.get(&v) {
                match input {
                    Input::MeshGroup => format!("_gid.x * {}u", self.m.stride),
                    Input::MergedWaveInfo => format!("(_t / {}u) << 24u", self.wave),
                    // (compute, `lower.rs` `thread_id`: the console group's place of flat thread
                    // `_t`, as `numthreads` of the console's shape has it)
                    Input::ThreadIdInGroup(c) if self.m.compute.is_some() => format!("_tid.{}", ["x", "y", "z"][usize::from(*c).min(2)]),
                    // (`lower.rs` `GroupId`: a group number the host splits a dispatch by is the
                    // group's own plus the host's base, `USER_GROUP_BASE`)
                    Input::GroupId(c) if self.m.compute.is_some() => {
                        let axis = ["x", "y", "z"][usize::from(*c).min(2)];
                        match self.shader.user_data.iter().find(|u| u.root == RootType::Other(crate::emit::USER_GROUP_BASE)) {
                            Some(u) if *c == 0 => {
                                self.ud_dwords = self.ud_dwords.max(u.index + 1);
                                match self.zero {
                                    Some(_) => format!("(_gid.x + ud[{}u + _zero][{}])", u.index / 4, u.index % 4),
                                    None => format!("(_gid.x + ud[{}][{}])", u.index / 4, u.index % 4),
                                }
                            }
                            _ => format!("_gid.{axis}"),
                        }
                    }
                    other if self.m.pixel.is_some() => draw::input(self, other)?,
                    other if self.vs.is_some() => vertex::input(self, other)?,
                    other => return no(format!("an input the lifter does not give ({other:?})")),
                }
            } else if let Some(&(param, dword)) = self.params.get(&v) {
                let rp = self.native.layout[param];
                match rp.root {
                    RootType::Constants | RootType::Table => {
                        let first = if crate::spill::is_spilled(self.native) { 16 } else { 0 };
                        let index = u32::from(rp.user_data) + dword - first;
                        let bound = self.shader.user_data.iter().any(|u| u.index == index && u.slot == rp.slot && u.root == rp.root && u.dword == dword);
                        if !bound {
                            return no(format!("user-data dword {index} (root parameter {}) the translation does not bind", rp.slot));
                        }
                        self.ud_dwords = self.ud_dwords.max(index + 1);
                        match self.zero {
                            Some(_) => format!("ud[{}u + _zero][{}]", index / 4, index % 4),
                            None => format!("ud[{}][{}]", index / 4, index % 4),
                        }
                    }
                    RootType::ResourceHeap | RootType::SamplerHeap => "0u".into(),
                    other => return no(format!("root parameter {} ({other:?}) read as a number", rp.slot)),
                }
            } else {
                // a register the hardware leaves undefined: what the program does with it does not
                // reach an output (the lanes that read it do not export it)
                "0u".into()
            };
            if expr == "0u" {
                self.alias.insert(v.0, expr);
                continue;
            }
            let name = self.val(v);
            let _ = writeln!(out, "    {name} = {expr};");
        }
        Ok(out)
    }

    // ---- views ----

    fn used_kind(&self, rp_user: u8, dword: u32) -> Option<UsedResource> {
        self.native
            .used
            .iter()
            .filter(|u| u.root == RootType::Table && u.user_data == rp_user && u.table_offset_dwords <= dword)
            .max_by_key(|u| u.table_offset_dwords)
            .copied()
    }

    fn view(&mut self, s: Site, typed: bool) -> R<View> {
        let at = self.inst(s).machine.offset;
        let Some(src) = self.descs.get(&s).cloned() else {
            return no(format!("{at:#x}: an untracked descriptor"));
        };
        self.view_of(src, at, typed)
    }

    /// `s_load_dword*` from the program's constant table (`lower.rs` `code_smem`): at the
    /// address's constant and computed parts; a computed part held per lane is refused unless
    /// it is the same in every thread (the translation takes the first lane's).
    fn code_smem(&mut self, s: Site, a: Address) -> R<()> {
        let inst = self.inst(s);
        let at = inst.machine.offset;
        let Fields::Smem { data: Some(Operand::Scalar { code, .. }), .. } = inst.fields else {
            return no(format!("{at:#x}: a load from the code"));
        };
        let n: u32 = match inst.name().strip_prefix("s_load_dword") {
            Some("") => 1,
            Some("x2") => 2,
            Some("x4") => 4,
            Some("x8") => 8,
            Some("x16") => 16,
            _ => return no(format!("{at:#x}: {} from the code", inst.name())),
        };
        let (off, fixed) = match a.dynamic {
            Some(d) => {
                let per_lane = self.defs.get(&d).is_some_and(|&ds| self.inst(ds).writes.iter().any(|w| w.1 == d && matches!(w.0, Reg::V(_))));
                if per_lane && !self.uni.contains(&d) {
                    return no(format!("{at:#x}: the code's table read at an address the lanes may hold unlike"));
                }
                (format!("({} + {})", hex(a.offset), self.val(d)), None)
            }
            None => (format!("({})", hex(a.offset)), Some(a.offset)),
        };
        let words = self.load(&View::Code, &off, fixed, n, at as u32)?;
        for (k, w) in words.iter().enumerate() {
            if let Some(v) = inst.write(Reg::S(code + k as u8))
                && self.need.contains(&v)
            {
                self.assign(v, w, None);
            }
        }
        Ok(())
    }

    /// The dwords of the descriptor load at `s` the program reads as numbers, as the
    /// translation makes them (`lower.rs` `descriptor_data`): a raw buffer view's record count
    /// (dword 2) from the host view's size, less the bytes the view begins early by, over the
    /// entry's stride. Any other dword read as a number is refused.
    fn size_words(&mut self, s: Site, u: Site, first: u8) -> R<()> {
        let inst = self.inst(s);
        let at = inst.machine.offset;
        let Fields::Smem { data: Some(Operand::Scalar { code, .. }), .. } = inst.fields else {
            return no(format!("{at:#x}: a descriptor load"));
        };
        let a = self.scalar.get(&s).copied().ok_or(Refused(format!("{at:#x}: an untracked descriptor load")))?;
        let rp = self.native.layout[a.param];
        // (RECOMP-VS: a view picked from the heap too: `lower.rs` `descriptor_data` measures it alike, with no
        // used-resource entry to give a stride)
        if !matches!(rp.root, RootType::Table | RootType::ResourceHeap) {
            return no(format!("{at:#x}: a descriptor read as numbers through {:?}", rp.root));
        }
        let used = if rp.root == RootType::Table { self.used_kind(rp.user_data, a.offset / 4 + u32::from(first)) } else { None };
        let ui = self.inst(u);
        let un = ui.name();
        if un.contains("store") || un.contains("atomic") || used.is_some_and(|x| x.kind == ResourceType::Uav) {
            return heap::written_size(self, s, u, first);
        }
        if let Fields::Image { dim, .. } = ui.fields
            && !un.starts_with("image_bvh")
        {
            return self.image_size_words(s, code, first, dim, un, at);
        }
        let raw = match ui.fields {
            Fields::Buffer { .. } => !un.starts_with("buffer_load_format") && !used.is_some_and(|x| x.kind == ResourceType::Cbv),
            Fields::Smem { .. } => used.is_some_and(|x| x.kind == ResourceType::Srv),
            _ => false,
        };
        if !raw {
            return no(format!("{at:#x}: a descriptor read as numbers whose view is not a raw buffer ({un})"));
        }
        let mut words = Vec::new();
        for (k, w) in inst.writes.iter().enumerate() {
            if w.0 == Reg::S(code + k as u8) && self.need.contains(&w.1) {
                if (k as u32).wrapping_sub(u32::from(first)) != 2 {
                    return no(format!("{at:#x}: a descriptor's address or format read as numbers"));
                }
                words.push(w.1);
            }
        }
        let View::Raw { handle, shift } = self.view_of(Source::Loaded { load: s, first }, at, false)? else {
            return no(format!("{at:#x}: a descriptor read as numbers whose view is not a raw buffer"));
        };
        let t = self.temp();
        self.line(&format!("uint d{t};"));
        self.line(&format!("{handle}.GetDimensions(d{t});"));
        let mut n = format!("(max(d{t}, {shift}) - {shift})");
        if let Some(stride) = used.map(|x| x.stride).filter(|&x| x > 1) {
            n = format!("({n} / {stride}u)");
        }
        for v in words {
            self.assign(v, &n, None);
        }
        Ok(())
    }

    /// An image descriptor's size fields read as numbers (`lower.rs` `descriptor_data`): rebuilt
    /// from the view's dimensions at level 0 in the GFX10 layout, relative to the first dword:
    /// 1 bits 30-31 and 2 bits 0-13 width - 1, 2 bits 14-29 height - 1, 3 the identity swizzle
    /// (0xfac), last level at 16 and type at 28, 4 depth or layers - 1. Other dwords refused.
    fn image_size_words(&mut self, s: Site, code: u8, first: u8, dim: u8, un: &str, at: usize) -> R<()> {
        let inst = self.inst(s);
        let (kind, ty) = match dim {
            0 => (1u32, "Texture1D<float4>"),
            1 => (2, "Texture2D<float4>"),
            2 => (4, "Texture3D<float4>"),
            4 => (6, "Texture1DArray<float4>"),
            5 if un.starts_with("image_gather4") => (7, "Texture2DArray<float4>"),
            _ => return no(format!("{at:#x}: the size of an image of dimension {dim} read as numbers ({un})")),
        };
        let mut words = Vec::new();
        for (k, w) in inst.writes.iter().enumerate() {
            if w.0 == Reg::S(code + k as u8) && self.need.contains(&w.1) {
                let rel = (k as u32).wrapping_sub(u32::from(first));
                if !(1..=4).contains(&rel) {
                    return no(format!("{at:#x}: an image descriptor's address or format read as numbers"));
                }
                words.push((rel, w.1));
            }
        }
        self.typed_ty = ty;
        let view = self.view_of(Source::Loaded { load: s, first }, at, true);
        self.typed_ty = "Buffer<float4>";
        let View::Typed { handle } = view? else {
            return no(format!("{at:#x}: an image's size through a raw view"));
        };
        let t = self.temp();
        self.line(&format!("uint w{t}, h{t} = 1u, d{t} = 1u, l{t};"));
        let call = match kind {
            1 => format!("{handle}.GetDimensions(0u, w{t}, l{t});"),
            2 => format!("{handle}.GetDimensions(0u, w{t}, h{t}, l{t});"),
            6 => format!("{handle}.GetDimensions(0u, w{t}, d{t}, l{t});"),
            _ => format!("{handle}.GetDimensions(0u, w{t}, h{t}, d{t}, l{t});"),
        };
        self.line(&call);
        let ty_bits = [0u32, 8, 9, 0, 10, 0, 12, 13][kind as usize];
        for (rel, v) in words {
            let e = match rel {
                1 => format!("((w{t} - 1u) << 30u)"),
                2 => format!("((((w{t} - 1u) >> 2u) & 0x3fffu) | ((h{t} - 1u) << 14u))"),
                3 => format!("({:#x}u | ((l{t} - 1u) << 16u))", 0xFACu32 | ty_bits << 28),
                _ => format!("(d{t} - 1u)"),
            };
            self.assign(v, &e, None);
        }
        Ok(())
    }

    fn view_of(&mut self, src: Source, at: usize, typed: bool) -> R<View> {
        match src {
            Source::Loaded { load, first } => {
                let Some(a) = self.scalar.get(&load).copied() else {
                    return no(format!("{at:#x}: an untracked descriptor load"));
                };
                let rp = self.native.layout[a.param];
                let li = self.inst(load);
                let Fields::Smem { base, offset, soffset, .. } = &li.fields else {
                    return no(format!("{at:#x}: a descriptor load"));
                };
                let Operand::Scalar { code, .. } = *base else {
                    return no(format!("{at:#x}: a descriptor load"));
                };
                let base_v = li.read(Reg::S(code)).ok_or(Refused(format!("{at:#x}: a descriptor load")))?;
                let mut uniform = self.uni.contains(&base_v);
                let mut addr = format!("{} + {}", self.val(base_v), hex((*offset as u32).wrapping_add(4 * u32::from(first))));
                if let Operand::Scalar { code, .. } = *soffset
                    && code != NULL
                {
                    let so = li.read(Reg::S(code)).ok_or(Refused(format!("{at:#x}: a descriptor load")))?;
                    uniform &= self.uni.contains(&so);
                    addr = format!("{addr} + {}", self.val(so));
                }
                let dword = a.offset / 4 + u32::from(first);
                match rp.root {
                    RootType::Table => {
                        let entry = dword / 8;
                        if a.dynamic.is_none()
                            && let Some(d) = self.shader.direct_constants.iter().find(|d| d.table_param == rp.slot && d.entry == entry)
                        {
                            if typed {
                                return no(format!("{at:#x}: a typed read of a direct view"));
                            }
                            if self.shader.root_cbvs.contains(&d.root_slot) {
                                self.root_cbvs.insert(d.root_slot);
                                return Ok(View::Rows { name: format!("rows{}", d.root_slot), end: d.end });
                            }
                            return no(format!("{at:#x}: a direct view not bound as a root CBV (slot {})", d.root_slot));
                        }
                        self.tables = true;
                        if typed {
                            return Ok(self.setup(Setup::TypedList, &addr, uniform));
                        }
                        // (`lower.rs` `buffer`: a write, or any access through a view the layout
                        // names writable, goes through a raw UAV handle of the list word itself,
                        // `listed`, at the shift of `view_shift`)
                        match self.used_kind(rp.user_data, dword).map(|u| u.kind) {
                            Some(ResourceType::Uav) => {
                                self.shifts = true;
                                Ok(self.setup(Setup::RawUav, &addr, uniform))
                            }
                            other if self.raw_rw => no(format!("{at:#x}: a write through a table view of kind {other:?}")),
                            Some(ResourceType::Cbv) => Ok(self.setup(Setup::Constants, &addr, uniform)),
                            Some(ResourceType::Srv) => {
                                self.shifts = true;
                                Ok(self.setup(Setup::Raw, &addr, uniform))
                            }
                            other => no(format!("{at:#x}: a table view of kind {other:?}")),
                        }
                    }
                    RootType::ResourceHeap => {
                        if typed {
                            return Ok(self.setup(Setup::TypedHeap, &addr, uniform));
                        }
                        self.shifts = true;
                        Ok(self.setup(if self.raw_rw { Setup::RawHeapUav } else { Setup::RawHeap }, &addr, uniform))
                    }
                    other => no(format!("{at:#x}: a descriptor loaded through {other:?}")),
                }
            }
            Source::Built { address, .. } => {
                if typed {
                    return no(format!("{at:#x}: a typed read of a root view"));
                }
                self.root_view(address.param, at)
            }
            other => desc::view(self, &other, at, typed),
        }
    }

    /// The root view of root parameter `param`, a raw `t<slot>, space1` of the translation's.
    /// Refused where the translation adds a bias to its offsets (`lower.rs` `root_bias`: an
    /// unordered-access root, or a shader-resource root of a spilled program).
    fn root_view(&mut self, param: usize, at: usize) -> R<View> {
        let Some(&rp) = self.native.layout.get(param) else {
            return no(format!("{at:#x}: a root view of no root parameter"));
        };
        if rp.root != RootType::Descriptor {
            return no(format!("{at:#x}: a built descriptor"));
        }
        let kind = self.native.used.iter().find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data).map(|u| u.kind);
        match kind {
            Some(ResourceType::Srv) if self.shader.root_srvs.contains(&rp.slot) => {
                if crate::spill::is_spilled(self.native) {
                    return no(format!("{at:#x}: a root view the translation reads with a bias (a spilled program, slot {})", rp.slot));
                }
                self.root_srvs.insert(rp.slot);
                Ok(View::Root { name: format!("root{}", rp.slot) })
            }
            other => no(format!("{at:#x}: a root view of kind {other:?} (slot {})", rp.slot)),
        }
    }

    /// The view a descriptor at table address `addr` gives: set up once at the program's start
    /// when `addr` is made of inputs only, else here.
    fn setup(&mut self, kind: Setup, addr: &str, uniform: bool) -> View {
        let entry = self.at_entry(addr);
        let ty = self.typed_ty;
        let key = format!("{kind:?}|{ty}|{addr}");
        if entry && let Some(v) = self.views.get(&key) {
            return v.clone();
        }
        let k = self.temp();
        let (lines, view) = match kind {
            Setup::Raw => (
                vec![
                    format!("uint w{k} = list_word({addr});"),
                    format!("ByteAddressBuffer h{k} = ResourceDescriptorHeap[{}];", index(&format!("raw_slot(w{k})"), uniform)),
                    format!("uint s{k} = raw_shift(w{k});"),
                ],
                View::Raw { handle: format!("h{k}"), shift: format!("s{k}") },
            ),
            Setup::Constants => (
                vec![
                    format!("uint w{k} = list_word({addr});"),
                    format!("ByteAddressBuffer h{k} = ResourceDescriptorHeap[{}];", index(&format!("raw_slot(w{k})"), uniform)),
                    format!("uint a{k} = constant_at(w{k});"),
                ],
                View::Constants { handle: format!("h{k}"), at: format!("a{k}") },
            ),
            Setup::TypedList => (
                vec![format!("{ty} h{k} = ResourceDescriptorHeap[{}];", index(&format!("min(list_word({addr}), NULL_SLOT)"), uniform))],
                View::Typed { handle: format!("h{k}") },
            ),
            Setup::RawUav => (
                vec![
                    format!("uint w{k} = list_word({addr});"),
                    format!("RWByteAddressBuffer h{k} = ResourceDescriptorHeap[{}];", index(&format!("min(w{k}, NULL_SLOT)"), uniform)),
                    format!("uint s{k} = raw_shift(w{k});"),
                ],
                View::RawRw { handle: format!("h{k}"), shift: format!("s{k}") },
            ),
            // (`lower.rs` `heap_slot`, `view_shift`: the slot kept inside the title's, its shift)
            Setup::RawHeap | Setup::RawHeapUav => {
                let rw = matches!(kind, Setup::RawHeapUav);
                let (handle, shift) = (format!("h{k}"), format!("s{k}"));
                (
                    vec![
                        format!("uint w{k} = min(({addr}) >> 5u, TITLE_LIMIT);"),
                        format!("{}ByteAddressBuffer h{k} = ResourceDescriptorHeap[{}];", if rw { "RW" } else { "" }, index(&format!("w{k}"), uniform)),
                        format!("uint s{k} = raw_shift(w{k});"),
                    ],
                    if rw { View::RawRw { handle, shift } } else { View::Raw { handle, shift } },
                )
            }
            Setup::TypedHeap => (
                // (the slot named too, `w<k>`: RECOMP-VS's `heap::typed_slot`)
                vec![format!("uint w{k} = min(({addr}) >> 5u, TITLE_LIMIT);"), format!("{ty} h{k} = ResourceDescriptorHeap[{}];", index(&format!("w{k}"), uniform))],
                View::Typed { handle: format!("h{k}") },
            ),
        };
        if entry {
            if let View::Raw { handle, .. } | View::Constants { handle, .. } | View::Typed { handle } = &view {
                self.entry_handles.insert(handle.clone());
            }
            for l in lines {
                self.pre.push_str("    ");
                self.pre.push_str(&l);
                self.pre.push('\n');
            }
            self.views.insert(key, view.clone());
        } else {
            for l in lines {
                self.line(&l);
            }
        }
        view
    }

    /// `n` dwords from byte `off` of view `v` (`fixed`: `off` is that constant), as `uint`
    /// expressions; the statements they need go first.
    fn load(&mut self, v: &View, off: &str, fixed: Option<u32>, n: u32, at: u32) -> R<Vec<String>> {
        let swz = ["x", "y", "z", "w"];
        let parts = |t: usize| -> Vec<String> {
            (0..n as usize).map(|k| if n == 1 { format!("t{t}") } else { format!("t{t}.{}", swz[k]) }).collect()
        };
        let (w, ty) = if n == 1 { (String::new(), "uint".to_owned()) } else { (n.to_string(), format!("uint{n}")) };
        // the read as a statement `t<k> = <read>;`: at the program's start, once, where the view
        // and the offset are known there (a read of a read-only view: nothing changes but when it
        // is issued, together with the program's other independent reads), else here
        let read = match v {
            View::Root { name } => Some((true, format!("{name}.Load{w}({off})"))),
            View::Raw { handle, shift } => Some((self.entry_handles.contains(handle), format!("{handle}.Load{w}(shifted({off}, {shift}))"))),
            View::RawRw { handle, shift } => Some((false, format!("{handle}.Load{w}(shifted({off}, {shift}))"))),
            View::Constants { handle, at: base } => {
                // (dword k at base + ((off + 4k) & ~3) = base + (off & ~3) + 4k)
                let o = match fixed {
                    Some(c) => hex(c & !3),
                    None => format!("(({off}) & ~3u)"),
                };
                Some((self.entry_handles.contains(handle), format!("{handle}.Load{w}({base} + {o})")))
            }
            _ => None,
        };
        if let Some((entry_view, expr)) = read {
            if entry_view && self.at_entry(off) {
                if let Some(&t) = self.early.get(&expr) {
                    return Ok(parts(t));
                }
                let t = self.temp();
                self.pre.push_str(&format!("    {ty} t{t} = {expr};\n"));
                self.early.insert(expr, t);
                return Ok(parts(t));
            }
            let t = self.temp();
            self.line(&format!("{ty} t{t} = {expr};"));
            return Ok(parts(t));
        }
        Ok(match v {
            View::Root { .. } | View::Raw { .. } | View::RawRw { .. } | View::Constants { .. } => unreachable!(),
            View::Rows { name, end } => {
                let Some(c) = fixed else {
                    return no(format!("{at:#x}: a direct view read at an offset the code computes"));
                };
                if c.saturating_add(4 * n) > *end {
                    return no(format!("{at:#x}: a direct view read past its bytes"));
                }
                (0..n).map(|k| c + 4 * k).map(|b| format!("{name}[{}][{}]", b >> 4, (b >> 2) & 3)).collect()
            }
            View::Typed { .. } => return no(format!("{at:#x}: a raw read through a typed view")),
            View::Code => {
                if self.code.is_none() {
                    return no(format!("{at:#x}: a read of the program's constant table, which has none"));
                }
                self.code_used = true;
                (0..n)
                    .map(|k| match fixed {
                        Some(c) => format!("code_word({})", hex(c.wrapping_add(4 * k))),
                        None if k == 0 => format!("code_word({off})"),
                        None => format!("code_word({off} + {}u)", 4 * k),
                    })
                    .collect()
            }
        })
    }

    // ---- instructions ----

    fn assign(&mut self, v: Value, expr: &str, guard: Option<(&str, Value)>) {
        if guard.is_none() && simple(expr) {
            self.alias.insert(v.0, expr.to_owned());
            return;
        }
        let name = self.val(v);
        match guard {
            None => self.line(&format!("{name} = {expr};")),
            Some((g, old)) => {
                let o = self.val(old);
                self.line(&format!("{name} = {g} ? {expr} : {o};"));
            }
        }
    }

    fn emit_inst(&mut self, s: Site) -> R<()> {
        let data = self.insts.contains(&s);
        let lane = self.lane_insts.contains(&s);
        let scc = self.scc_insts.contains(&s);
        if !(data || lane || scc) {
            return Ok(());
        }
        if self.m.pixel.is_some()
            && let Some(r) = draw::emit(self, s)
        {
            return r;
        }
        let inst = self.inst(s);
        match &inst.fields {
            Fields::Sop { dst, src, imm } => self.salu(s, dst, src, *imm, data, scc),
            Fields::Valu(_) => self.valu(s, data, lane),
            Fields::Smem { .. } => self.smem(s),
            Fields::Buffer { .. } => self.buffer(s),
            Fields::Image { .. } => self.image(s),
            Fields::Flat { .. } => self.flat(s),
            Fields::Ds { .. } => self.ds(s),
            _ => no(format!("{:#x}: {}", inst.machine.offset, inst.name())),
        }
    }

    fn salu(&mut self, s: Site, dst: &Option<Operand>, src: &[Operand], imm: Option<u16>, data: bool, scc: bool) -> R<()> {
        let inst = self.inst(s);
        let name = inst.name();
        let at = inst.machine.offset;
        let a = |l: &mut Self, k: usize| -> R<String> {
            match src.get(k) {
                Some(op) => l.src(inst, op, 0),
                None => no(format!("{at:#x}: {name}: no source {k}")),
            }
        };
        let scc_in = |l: &mut Self| -> R<String> {
            match inst.read(Reg::Scc) {
                Some(v) => {
                    let n = format!("c_{}", v.0);
                    l.bools.insert(n.clone());
                    Ok(n)
                }
                None => no(format!("{at:#x}: {name}: no SCC")),
            }
        };
        // (RECOMP-VS: a 64-bit move of numbers, each half by itself, `lift_ops.rs`)
        if name == "s_mov_b64" && data && !scc {
            return ops::mov64(self, inst, dst, src);
        }
        // (the result, and SCC: "nonzero" for the result's, else a condition of its own)
        let (r, c): (String, Option<String>) = match name {
            "s_mov_b32" => (a(self, 0)?, None),
            "s_movk_i32" => (hex(imm.map(|i| i as i16 as i32 as u32).unwrap_or(0)), None),
            "s_cmov_b32" | "s_cmovk_i32" => {
                let old = match *dst {
                    Some(Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
                    _ => None,
                };
                let old = old.ok_or(Refused(format!("{at:#x}: {name}")))?;
                let o = self.val(old);
                let x = if name == "s_cmovk_i32" { hex(imm.map(|i| i as i16 as i32 as u32).unwrap_or(0)) } else { a(self, 0)? };
                (format!("{} ? {x} : {o}", scc_in(self)?), None)
            }
            "s_cselect_b32" => (format!("{} ? {} : {}", scc_in(self)?, a(self, 0)?, a(self, 1)?), None),
            "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32" | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" => {
                let (x, y) = (a(self, 0)?, a(self, 1)?);
                let e = match name {
                    "s_and_b32" => format!("{x} & {y}"),
                    "s_or_b32" => format!("{x} | {y}"),
                    "s_xor_b32" => format!("{x} ^ {y}"),
                    "s_andn2_b32" => format!("{x} & ~{y}"),
                    "s_orn2_b32" => format!("{x} | ~{y}"),
                    "s_nand_b32" => format!("~({x} & {y})"),
                    "s_nor_b32" => format!("~({x} | {y})"),
                    _ => format!("~({x} ^ {y})"),
                };
                (e, Some("nonzero".into()))
            }
            "s_not_b32" => (format!("~{}", a(self, 0)?), Some("nonzero".into())),
            "s_lshl_b32" => (format!("{} << ({} & 31u)", a(self, 0)?, a(self, 1)?), Some("nonzero".into())),
            "s_lshr_b32" => (format!("{} >> ({} & 31u)", a(self, 0)?, a(self, 1)?), Some("nonzero".into())),
            "s_ashr_i32" => (format!("uint(int({}) >> ({} & 31u))", a(self, 0)?, a(self, 1)?), Some("nonzero".into())),
            "s_bfe_u32" => (format!("bfe_s({}, {})", a(self, 0)?, a(self, 1)?), Some("nonzero".into())),
            "s_bfe_i32" => (format!("bfe_si({}, {})", a(self, 0)?, a(self, 1)?), Some("nonzero".into())),
            "s_abs_i32" | "s_bfm_b32" => {
                let xs = (0..if name == "s_abs_i32" { 1 } else { 2 }).map(|k| a(self, k)).collect::<R<Vec<_>>>()?;
                ops::scalar(name, &xs).ok_or(Refused(format!("{at:#x}: {name}")))?
            }
            "s_brev_b32" => (format!("reversebits({})", a(self, 0)?), None),
            "s_bcnt1_i32_b32" | "s_bcnt1_i32_b64"
                if matches!(src.first(), Some(&Operand::Scalar { code, .. }) if inst.read(Reg::S(code)).is_some_and(|v| self.is_mask(v))) =>
            {
                let Some(&Operand::Scalar { code, .. }) = src.first() else { unreachable!() };
                let lo = inst.read(Reg::S(code)).ok_or(Refused(format!("{at:#x}: {name}")))?;
                let m = *self.st.masks.get(&lo).ok_or(Refused(format!("{at:#x}: {name}: a mask the lifter cannot read")))?;
                if !self.together.get(s.0).copied().unwrap_or(false) {
                    wants_every_thread(s.0);
                    return no(format!("{at:#x}: {name}: the lanes of a mask counted where not every thread runs"));
                }
                let bit = self.boolean(m)?;
                let k = self.firsts;
                self.firsts += 1;
                let w = self.wave;
                if self.loops.values().any(|lp| lp.body.contains(&s.0)) {
                    self.line("GroupMemoryBarrierWithGroupSync();");
                }
                self.line(&format!("if (_lane == 0u) first{k}[_t / {w}u] = 0u;"));
                self.line("GroupMemoryBarrierWithGroupSync();");
                self.line(&format!("if ({bit}) InterlockedAdd(first{k}[_t / {w}u], 1u);"));
                self.line("GroupMemoryBarrierWithGroupSync();");
                let t = self.temp();
                self.line(&format!("uint n{t} = first{k}[_t / {w}u];"));
                (format!("n{t}"), Some("nonzero".into()))
            }
            "s_bcnt1_i32_b32" => (format!("countbits({})", a(self, 0)?), Some("nonzero".into())),
            "s_ff1_i32_b32" => (format!("firstbitlow({})", a(self, 0)?), None),
            // (of a lane mask: the first lane of a console wave all of whose threads run it, a
            // compute wave filled from lane 0; another mask is refused)
            "s_ff1_i32_b64" => match src.first() {
                Some(&Operand::Scalar { code, .. }) if inst.read(Reg::S(code)).is_some_and(|v| self.is_mask(v)) => {
                    let lo = inst.read(Reg::S(code)).ok_or(Refused(format!("{at:#x}: {name}")))?;
                    match self.st.masks.get(&lo).and_then(|&m| self.fold(m)) {
                        Some(true) => ("0u".into(), None),
                        Some(false) => ("0xffffffffu".into(), None),
                        None => return no(format!("{at:#x}: the first lane of a lane mask")),
                    }
                }
                Some(op) => {
                    let (lo, hi) = (self.src(inst, op, 0)?, self.src(inst, op, 1)?);
                    (format!("({lo} != 0u ? firstbitlow({lo}) : ({hi} != 0u ? 32u + firstbitlow({hi}) : 0xffffffffu))"), None)
                }
                None => return no(format!("{at:#x}: {name}: no source")),
            },
            // (`lower.rs`: the counter as a number is the next instruction's offset in the code,
            // high dword 0; tables in the code are read by their tracked address)
            "s_getpc_b64" => {
                let Some(Operand::Scalar { code: d, .. }) = *dst else {
                    return no(format!("{at:#x}: {name}: its destination"));
                };
                if data {
                    for (w, _) in Self::outs(inst) {
                        let k = inst.writes.iter().find(|x| x.1 == w).map(|x| x.0);
                        let part = if k == Some(Reg::S(d)) { hex(at as u32 + 4) } else { "0u".to_owned() };
                        self.assign(w, &part, None);
                    }
                }
                return Ok(());
            }
            "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                let op = src.first().ok_or(Refused(format!("{at:#x}: {name}: no source")))?;
                let (lo, hi, n) = (self.src(inst, op, 0)?, self.src(inst, op, 1)?, a(self, 1)?);
                let q = format!("((uint64_t({hi}) << 32) | uint64_t({lo}))");
                let e = match name {
                    "s_lshl_b64" => format!("{q} << ({n} & 63u)"),
                    "s_lshr_b64" => format!("{q} >> ({n} & 63u)"),
                    _ => format!("uint64_t(int64_t({q}) >> ({n} & 63u))"),
                };
                let t = self.temp();
                self.line(&format!("uint64_t q{t} = {e};"));
                let Some(Operand::Scalar { code: d, .. }) = *dst else {
                    return no(format!("{at:#x}: {name}: its destination"));
                };
                if data {
                    for (w, _) in Self::outs(inst) {
                        let k = inst.writes.iter().find(|x| x.1 == w).map(|x| x.0);
                        let part = if k == Some(Reg::S(d)) { format!("uint(q{t})") } else { format!("uint(q{t} >> 32)") };
                        let name = self.val(w);
                        self.line(&format!("{name} = {part};"));
                    }
                }
                if scc {
                    let w = inst.write(Reg::Scc).ok_or(Refused(format!("{at:#x}: no SCC")))?;
                    let b = format!("c_{}", w.0);
                    self.bools.insert(b.clone());
                    self.line(&format!("{b} = q{t} != 0;"));
                }
                return Ok(());
            }
            "s_sext_i32_i8" => (format!("uint(int({} << 24u) >> 24)", a(self, 0)?), None),
            "s_sext_i32_i16" => (format!("uint(int({} << 16u) >> 16)", a(self, 0)?), None),
            "s_pack_ll_b32_b16" => (format!("({} & 0xffffu) | ({} << 16u)", a(self, 0)?, a(self, 1)?), None),
            "s_pack_lh_b32_b16" => (format!("({} & 0xffffu) | ({} & 0xffff0000u)", a(self, 0)?, a(self, 1)?), None),
            "s_pack_hh_b32_b16" => (format!("({} >> 16u) | ({} & 0xffff0000u)", a(self, 0)?, a(self, 1)?), None),
            "s_add_u32" | "s_add_i32" | "s_sub_u32" | "s_sub_i32" | "s_mul_i32" | "s_min_u32" | "s_max_u32" | "s_min_i32" | "s_max_i32" => {
                let (x0, y0) = (a(self, 0)?, a(self, 1)?);
                let t = self.temp();
                self.line(&format!("uint x{t} = {x0}, y{t} = {y0};"));
                let (x, y) = (format!("x{t}"), format!("y{t}"));
                let r = match name {
                    "s_add_u32" | "s_add_i32" => format!("{x} + {y}"),
                    "s_sub_u32" | "s_sub_i32" => format!("{x} - {y}"),
                    "s_mul_i32" => format!("{x} * {y}"),
                    "s_min_u32" => format!("min({x}, {y})"),
                    "s_max_u32" => format!("max({x}, {y})"),
                    "s_min_i32" => format!("uint(min(int({x}), int({y})))"),
                    _ => format!("uint(max(int({x}), int({y})))"),
                };
                let c = match name {
                    "s_add_u32" => Some(format!("({r}) < {x}")),
                    "s_sub_u32" => Some(format!("{x} < {y}")),
                    "s_add_i32" => Some(format!("((({x} ^ ({r})) & ({y} ^ ({r}))) >> 31u) != 0u")),
                    "s_sub_i32" => Some(format!("((({x} ^ {y}) & ({x} ^ ({r}))) >> 31u) != 0u")),
                    "s_min_u32" => Some(format!("{x} < {y}")),
                    "s_max_u32" => Some(format!("{x} > {y}")),
                    "s_min_i32" => Some(format!("int({x}) < int({y})")),
                    "s_max_i32" => Some(format!("int({x}) > int({y})")),
                    _ => None,
                };
                (r, c)
            }
            "s_addc_u32" | "s_subb_u32" => {
                let (x, y) = (a(self, 0)?, a(self, 1)?);
                let cin = scc_in(self)?;
                let op = if name == "s_addc_u32" { "+" } else { "-" };
                let t = self.temp();
                self.line(&format!("uint64_t w{t} = uint64_t({x}) {op} uint64_t({y}) {op} uint64_t({cin} ? 1u : 0u);"));
                (format!("uint(w{t})"), Some(format!("(w{t} >> 32) != 0")))
            }
            // (SOPK: the destination is the first source; no SCC from the signed forms here)
            "s_addk_i32" | "s_mulk_i32" => {
                let old = match *dst {
                    Some(Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
                    _ => None,
                };
                let old = old.ok_or(Refused(format!("{at:#x}: {name}")))?;
                let o = self.val(old);
                let k = hex(imm.map(|i| i as i16 as i32 as u32).unwrap_or(0));
                let op = if name == "s_addk_i32" { "+" } else { "*" };
                (format!("{o} {op} {k}"), None)
            }
            "s_flbit_i32_b32" => {
                let x = a(self, 0)?;
                (format!("({x} == 0u ? 0xffffffffu : 31u - firstbithigh({x}))"), None)
            }
            "s_bitset0_b32" | "s_bitset1_b32" => {
                let old = match *dst {
                    Some(Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
                    _ => None,
                };
                let old = old.ok_or(Refused(format!("{at:#x}: {name}")))?;
                let o = self.val(old);
                let bit = format!("(1u << ({} & 31u))", a(self, 0)?);
                (if name == "s_bitset1_b32" { format!("{o} | {bit}") } else { format!("{o} & ~{bit}") }, None)
            }
            "s_mul_hi_u32" => (format!("uint((uint64_t({}) * uint64_t({})) >> 32)", a(self, 0)?, a(self, 1)?), None),
            "s_mul_hi_i32" => (format!("uint(uint64_t(int64_t(int({})) * int64_t(int({}))) >> 32)", a(self, 0)?, a(self, 1)?), None),
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let k = name.as_bytes()[6] - b'0';
                let (x, y) = (a(self, 0)?, a(self, 1)?);
                let t = self.temp();
                self.line(&format!("uint64_t w{t} = (uint64_t({x}) << {k}) + uint64_t({y});"));
                (format!("uint(w{t})"), Some(format!("(w{t} >> 32) != 0")))
            }
            n if n.starts_with("s_cmp_") || n.starts_with("s_cmpk_") || n.starts_with("s_bitcmp") => {
                let x = a(self, 0)?;
                let y = match imm {
                    Some(i) if n.starts_with("s_cmpk_") => {
                        if n.ends_with("_i32") { hex(i as i16 as i32 as u32) } else { hex(u32::from(i)) }
                    }
                    _ => a(self, 1)?,
                };
                let op = n.trim_start_matches("s_cmpk_").trim_start_matches("s_cmp_");
                let c = match op {
                    "eq_u32" | "eq_i32" => format!("{x} == {y}"),
                    "lg_u32" | "lg_i32" => format!("{x} != {y}"),
                    "gt_u32" => format!("{x} > {y}"),
                    "ge_u32" => format!("{x} >= {y}"),
                    "lt_u32" => format!("{x} < {y}"),
                    "le_u32" => format!("{x} <= {y}"),
                    "gt_i32" => format!("int({x}) > int({y})"),
                    "ge_i32" => format!("int({x}) >= int({y})"),
                    "lt_i32" => format!("int({x}) < int({y})"),
                    "le_i32" => format!("int({x}) <= int({y})"),
                    "s_bitcmp0_b32" => format!("(({x} >> ({y} & 31u)) & 1u) == 0u"),
                    "s_bitcmp1_b32" => format!("(({x} >> ({y} & 31u)) & 1u) != 0u"),
                    _ => return no(format!("{at:#x}: {n}")),
                };
                if scc {
                    let w = inst.write(Reg::Scc).ok_or(Refused(format!("{at:#x}: {n}")))?;
                    let b = format!("c_{}", w.0);
                    self.bools.insert(b.clone());
                    self.line(&format!("{b} = {c};"));
                }
                return Ok(());
            }
            _ => return no(format!("{at:#x}: {name}")),
        };
        let rr = if simple(&r) {
            r
        } else {
            let t = self.temp();
            self.line(&format!("uint r{t} = {r};"));
            format!("r{t}")
        };
        if data {
            let w: Vec<Value> = Self::outs(inst).into_iter().map(|w| w.0).collect();
            if w.len() != 1 {
                return no(format!("{at:#x}: a 64-bit scalar result read as numbers"));
            }
            // (a temporary is the block's: the value gets a variable of its own)
            if rr.starts_with('r') {
                let name = self.val(w[0]);
                self.line(&format!("{name} = {rr};"));
            } else {
                self.assign(w[0], &rr, None);
            }
        }
        if scc {
            let Some(c) = c else {
                return no(format!("{at:#x}: SCC of {name}"));
            };
            let c = if c == "nonzero" { format!("{rr} != 0u") } else { c };
            let w = inst.write(Reg::Scc).ok_or(Refused(format!("{at:#x}: no SCC")))?;
            let b = format!("c_{}", w.0);
            self.bools.insert(b.clone());
            self.line(&format!("{b} = {c};"));
        }
        Ok(())
    }

    fn valu(&mut self, s: Site, data: bool, lane: bool) -> R<()> {
        let inst = self.inst(s);
        let Fields::Valu(v) = &inst.fields else { unreachable!() };
        let name = inst.name();
        let at = inst.machine.offset;
        // (RECOMP-1: 16-bit float operations, `lift_half.rs`)
        if let Some(r) = half::valu(self, s, data) {
            return r;
        }
        // (RECOMP-VS: 16-bit arithmetic, `lift_num.rs`)
        if let Some(r) = num::valu(self, s, data) {
            return r;
        }
        // (clamp on a float result: `lower.rs` `write_f`, Saturate after the operation)
        let float_out = name.ends_with("_f32") && !name.starts_with("v_cvt_") && !name.starts_with("v_cmp") || name.starts_with("v_cvt_f32_");
        if (v.clamp || v.omod != 0) && !float_out || v.dpp.is_some() && (name.starts_with("v_cmp") || v.sdwa.is_some()) {
            return no(format!("{at:#x}: {name} with clamp or an output modifier, or a DPP compare"));
        }
        // (a byte or word of the destination: `ops::placed`)
        if v.sdwa.is_some_and(|s| s.dst_sel != 6 && (name.starts_with("v_cmp") || s.dst_unused > 2)) {
            return no(format!("{at:#x}: {name}: an SDWA destination select"));
        }
        if matches!(name, "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32") {
            return self.carry_add(s, data, lane);
        }
        if let Some(rest) = name.strip_prefix("v_cmpx_").or(name.strip_prefix("v_cmp_")) {
            if !lane {
                return no(format!("{at:#x}: {name} read as a number"));
            }
            let c = self.compare(inst, rest)?;
            let c = rays::kept(self, inst, c)?;
            let Some(w) = inst.writes.iter().find(|w| matches!(w.0, Reg::S(_)) && self.st.masks.contains_key(&w.1)) else {
                return no(format!("{at:#x}: {name}: no mask written"));
            };
            let b = format!("l_{}", w.1.0);
            self.bools.insert(b.clone());
            self.line(&format!("{b} = {c};"));
            return Ok(());
        }
        if !data {
            return Ok(());
        }
        let guard = match self.guard_of(s) {
            Some(g) => Some(self.boolean(g)?),
            None => None,
        };
        let enable = match v.dpp {
            Some(d) => self.dpp(s, d, guard.as_deref())?,
            None => None,
        };
        let ints = |l: &mut Self, n: usize| -> R<Vec<String>> { (0..n).map(|k| l.vsrc(inst, k)).collect() };
        let fl = |l: &mut Self, n: usize| -> R<Vec<String>> { (0..n).map(|k| l.fsrc(inst, k)).collect() };
        let mods = v.abs != 0 || v.neg != 0;
        if matches!(name, "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64") {
            // (two results)
            return ops::shifted(self, inst, guard.as_deref());
        }
        let e: E = match name {
            "v_mov_b32" => E::U(if mods { self.fbits(inst, 0)? } else { ints(self, 1)?.remove(0) }),
            "v_readfirstlane_b32" => {
                let Some(Operand::Vector { reg, .. }) = v.src.first().copied() else {
                    return no(format!("{at:#x}: {name}"));
                };
                let x = inst.read(Reg::V(reg)).ok_or(Refused(format!("{at:#x}: {name}")))?;
                let own = inst.writes.iter().any(|w| self.wf_reads.contains(&w.1));
                // (every lane of the console wave holds it: the first lane's is the lane's own)
                if own || self.uni.contains(&x) || self.wave_uni.contains(&x) || self.alike_where_run(x, s.0, self.guard_of(s), 0) {
                    E::U(self.val(x))
                } else {
                    // The lanes may hold it unlike. Where every lane runs (no guard: EXEC as the
                    // program began, and the whole group arrives together) the console's first
                    // lane is lane 0 of the console wave, thread `_t & ~(wave - 1)`: its value
                    // through group memory, one array a read (a barrier before the write too
                    // inside a loop, after the last round's reads).
                    if !self.together.get(s.0).copied().unwrap_or(false) {
                        if env("LARP_LIFT_WHY").as_deref() == Some("1") {
                            eprintln!("lift: the first-lane read at {at:#x} reads %{}, made of:", x.0);
                            self.why_walk(vec![x]);
                        }
                        wants_every_thread(s.0);
                        return no(format!("{at:#x}: a first-lane read of a value the lanes may hold unlike, where not every lane runs"));
                    }
                    let xs = self.val(x);
                    let k = self.firsts;
                    self.firsts += 1;
                    let w = self.wave;
                    if self.loops.values().any(|lp| lp.body.contains(&s.0)) {
                        self.line("GroupMemoryBarrierWithGroupSync();");
                    }
                    // (under a guard, the console's first lane is the lowest in EXEC, lane 0 when
                    // none is: the wave's lowest guarded lane through group memory first)
                    let lane0 = match &guard {
                        Some(g) => {
                            let m = self.firsts;
                            self.firsts += 1;
                            let t = self.temp();
                            self.line(&format!("if (_lane == 0u) first{m}[_t / {w}u] = 0xffffffffu;"));
                            self.line("GroupMemoryBarrierWithGroupSync();");
                            self.line(&format!("if ({g}) InterlockedMin(first{m}[_t / {w}u], _lane);"));
                            self.line("GroupMemoryBarrierWithGroupSync();");
                            self.line(&format!("uint q{t} = first{m}[_t / {w}u];"));
                            format!("(q{t} == 0xffffffffu ? 0u : q{t})")
                        }
                        None => "0u".into(),
                    };
                    self.line(&format!("if (_lane == {lane0}) first{k}[_t / {w}u] = {xs};"));
                    self.line("GroupMemoryBarrierWithGroupSync();");
                    let t = self.temp();
                    self.line(&format!("uint r{t} = first{k}[_t / {w}u];"));
                    E::U(format!("r{t}"))
                }
            }
            "v_readlane_b32" => {
                let Some(Operand::Vector { reg, .. }) = v.src.first().copied() else {
                    return no(format!("{at:#x}: {name}"));
                };
                let x = inst.read(Reg::V(reg)).ok_or(Refused(format!("{at:#x}: {name}")))?;
                if self.uni.contains(&x) || self.wave_uni.contains(&x) {
                    E::U(self.val(x))
                } else {
                    // (lane `sel` of the console wave, every thread there, the lanes outside EXEC
                    // holding their old values: through group memory as a first-lane read)
                    if guard.is_some() || !self.together.get(s.0).copied().unwrap_or(false) {
                        wants_every_thread(s.0);
                        return no(format!("{at:#x}: a read of another lane where not every thread runs"));
                    }
                    let sel = self.vsrc(inst, 1)?;
                    let xs = self.val(x);
                    let k = self.firsts;
                    self.firsts += 1;
                    let w = self.wave;
                    if self.loops.values().any(|lp| lp.body.contains(&s.0)) {
                        self.line("GroupMemoryBarrierWithGroupSync();");
                    }
                    self.line(&format!("if (_lane == (({sel}) & {}u)) first{k}[_t / {w}u] = {xs};", w - 1));
                    self.line("GroupMemoryBarrierWithGroupSync();");
                    let t = self.temp();
                    self.line(&format!("uint r{t} = first{k}[_t / {w}u];"));
                    E::U(format!("r{t}"))
                }
            }
            "v_permlane16_b32" | "v_permlanex16_b32" => {
                // (lane i of a row of 16 reads lane nibble i of {src2, src1} of its own row, or
                // the other of its 32 for x16; every lane there and in EXEC, so `fi` and
                // `bound_ctrl` say nothing)
                if guard.is_some() || !self.together.get(s.0).copied().unwrap_or(false) || self.m.threads % 32 != 0 {
                    wants_every_thread(s.0);
                    return no(format!("{at:#x}: {name} where not every thread runs"));
                }
                let o = ints(self, 3)?;
                let k = self.xchs;
                self.xchs += 1;
                if self.loops.values().any(|lp| lp.body.contains(&s.0)) {
                    self.line("GroupMemoryBarrierWithGroupSync();");
                }
                self.line(&format!("xch{k}[_t] = {};", o[0]));
                self.line("GroupMemoryBarrierWithGroupSync();");
                let t = self.temp();
                let row = if name == "v_permlanex16_b32" { "((_lane & 16u) ^ 16u)" } else { "(_lane & 16u)" };
                self.line(&format!("uint p{t} = _lane & 15u;"));
                self.line(&format!("uint n{t} = ((p{t} < 8u) ? ({} >> (p{t} * 4u)) : ({} >> ((p{t} - 8u) * 4u))) & 15u;", o[1], o[2]));
                E::U(format!("xch{k}[min(_t - _lane + ((_lane & ~31u) | {row} | n{t}), {}u)]", self.m.threads - 1))
            }
            "v_cndmask_b32" => {
                let m = match v.src.get(2) {
                    Some(op) => self.mask_src(inst, op)?,
                    None => return no(format!("{at:#x}: {name}")),
                };
                let (x, y) = if mods { (self.fbits(inst, 0)?, self.fbits(inst, 1)?) } else {
                    let o = ints(self, 2)?;
                    (o[0].clone(), o[1].clone())
                };
                E::U(format!("{m} ? {y} : {x}"))
            }
            n if ops::TAKES.contains(&n) => E::U(ops::value(self, s)?),
            _ if mods && !name.ends_with("_f32") => return no(format!("{at:#x}: {name} with source modifiers")),
            "v_add_nc_u32" | "v_add_u32" => {
                let o = ints(self, 2)?;
                E::U(format!("{} + {}", o[0], o[1]))
            }
            "v_sub_nc_u32" | "v_sub_u32" => {
                let o = ints(self, 2)?;
                E::U(format!("{} - {}", o[0], o[1]))
            }
            "v_subrev_nc_u32" | "v_subrev_u32" => {
                let o = ints(self, 2)?;
                E::U(format!("{} - {}", o[1], o[0]))
            }
            "v_and_b32" | "v_or_b32" | "v_xor_b32" => {
                let o = ints(self, 2)?;
                let op = match name {
                    "v_and_b32" => "&",
                    "v_or_b32" => "|",
                    _ => "^",
                };
                E::U(format!("{} {op} {}", o[0], o[1]))
            }
            "v_not_b32" => E::U(format!("~{}", ints(self, 1)?[0])),
            "v_or3_b32" => {
                let o = ints(self, 3)?;
                E::U(format!("{} | {} | {}", o[0], o[1], o[2]))
            }
            "v_xor3_b32" => {
                let o = ints(self, 3)?;
                E::U(format!("{} ^ {} ^ {}", o[0], o[1], o[2]))
            }
            "v_and_or_b32" => {
                let o = ints(self, 3)?;
                E::U(format!("({} & {}) | {}", o[0], o[1], o[2]))
            }
            "v_xad_u32" => {
                let o = ints(self, 3)?;
                E::U(format!("({} ^ {}) + {}", o[0], o[1], o[2]))
            }
            "v_lshlrev_b32" => {
                let o = ints(self, 2)?;
                E::U(format!("{} << ({} & 31u)", o[1], o[0]))
            }
            "v_lshrrev_b32" => {
                let o = ints(self, 2)?;
                E::U(format!("{} >> ({} & 31u)", o[1], o[0]))
            }
            "v_ashrrev_i32" => {
                let o = ints(self, 2)?;
                E::U(format!("uint(int({}) >> ({} & 31u))", o[1], o[0]))
            }
            "v_lshl_add_u32" => {
                let o = ints(self, 3)?;
                E::U(format!("({} << ({} & 31u)) + {}", o[0], o[1], o[2]))
            }
            "v_add_lshl_u32" => {
                let o = ints(self, 3)?;
                E::U(format!("({} + {}) << ({} & 31u)", o[0], o[1], o[2]))
            }
            "v_lshl_or_b32" => {
                let o = ints(self, 3)?;
                E::U(format!("({} << ({} & 31u)) | {}", o[0], o[1], o[2]))
            }
            "v_bfe_u32" => {
                let o = ints(self, 3)?;
                E::U(format!("bfe_v({}, {}, {})", o[0], o[1], o[2]))
            }
            "v_bfi_b32" => {
                let o = ints(self, 3)?;
                E::U(format!("({0} & {1}) | (~{0} & {2})", o[0], o[1], o[2]))
            }
            "v_bfrev_b32" => E::U(format!("reversebits({})", ints(self, 1)?[0])),
            "v_bcnt_u32_b32" => {
                let o = ints(self, 2)?;
                E::U(format!("countbits({}) + {}", o[0], o[1]))
            }
            "v_ffbl_b32" => E::U(format!("firstbitlow({})", ints(self, 1)?[0])),
            "v_mad_u32_u24" => {
                let o = ints(self, 3)?;
                E::U(format!("({} & 0xffffffu) * ({} & 0xffffffu) + {}", o[0], o[1], o[2]))
            }
            "v_mul_u32_u24" => {
                let o = ints(self, 2)?;
                E::U(format!("({} & 0xffffffu) * ({} & 0xffffffu)", o[0], o[1]))
            }
            "v_mul_lo_u32" => {
                let o = ints(self, 2)?;
                E::U(format!("{} * {}", o[0], o[1]))
            }
            "v_mul_hi_u32" => {
                let o = ints(self, 2)?;
                E::U(format!("uint((uint64_t({}) * uint64_t({})) >> 32)", o[0], o[1]))
            }
            "v_min_u32" | "v_max_u32" => {
                let o = ints(self, 2)?;
                E::U(format!("{}({}, {})", &name[2..5], o[0], o[1]))
            }
            "v_min_i32" | "v_max_i32" => {
                let o = ints(self, 2)?;
                E::U(format!("uint({}(int({}), int({})))", &name[2..5], o[0], o[1]))
            }
            "v_min3_u32" | "v_max3_u32" => {
                let o = ints(self, 3)?;
                let f = &name[2..5];
                E::U(format!("{f}({f}({}, {}), {})", o[0], o[1], o[2]))
            }
            "v_med3_u32" => {
                let o = ints(self, 3)?;
                E::U(format!("max(min({0}, {1}), min(max({0}, {1}), {2}))", o[0], o[1], o[2]))
            }
            "v_min3_i32" | "v_max3_i32" => {
                let o = ints(self, 3)?;
                let f = &name[2..5];
                E::U(format!("uint({f}({f}(int({}), int({})), int({})))", o[0], o[1], o[2]))
            }
            "v_alignbit_b32" | "v_alignbyte_b32" => {
                let o = ints(self, 3)?;
                let t = self.temp();
                let sh = if name == "v_alignbyte_b32" { format!("(({} & 3u) << 3)", o[2]) } else { format!("({} & 31u)", o[2]) };
                self.line(&format!("uint a{t} = {sh};"));
                E::U(format!("(({1} >> a{t}) | (a{t} == 0u ? 0u : {0} << ((32u - a{t}) & 31u)))", o[0], o[1]))
            }
            "v_med3_i32" => {
                let o = ints(self, 3)?;
                E::U(format!("uint(max(min(int({0}), int({1})), min(max(int({0}), int({1})), int({2}))))", o[0], o[1], o[2]))
            }
            "v_perm_b32" => {
                let o = ints(self, 2)?;
                let Some(sel) = v.src.get(2).and_then(|op| match *op {
                    Operand::Literal(x) => Some(x),
                    Operand::Const(c) => constant(c),
                    _ => None,
                }) else {
                    return no(format!("{at:#x}: v_perm_b32 with a selector the code computes"));
                };
                E::U(perm(&o[0], &o[1], sel).ok_or(Refused(format!("{at:#x}: v_perm_b32 selector {sel:#x}")))?)
            }
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                let Some(mask) = v.src.first().and_then(|op| match *op {
                    Operand::Literal(x) => Some(x),
                    Operand::Const(c) => constant(c),
                    _ => None,
                }) else {
                    return no(format!("{at:#x}: {name} of a mask the code computes"));
                };
                let b = self.vsrc(inst, 1)?;
                let below = if name == "v_mbcnt_lo_u32_b32" {
                    "(_lane < 32u ? ((1u << _lane) - 1u) : 0xffffffffu)"
                } else if self.wave == 32 {
                    "0u"
                } else {
                    "(_lane < 32u ? 0u : ((1u << (_lane - 32u)) - 1u))"
                };
                E::U(format!("countbits({} & {below}) + {b}", hex(mask)))
            }
            "v_cvt_f32_u32" => E::F(format!("float({})", ints(self, 1)?[0])),
            "v_cvt_f32_f16" if v.opsel == 0 => E::F(format!("f16tof32({})", ints(self, 1)?[0])),
            "v_cvt_f32_i32" => E::F(format!("float(int({}))", ints(self, 1)?[0])),
            "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                let k = name.as_bytes()[name.len() - 1] - b'0';
                E::F(format!("float(({} >> {}u) & 0xffu)", ints(self, 1)?[0], 8 * k))
            }
            "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32" => {
                let o = fl(self, 2)?;
                E::F(match name {
                    "v_add_f32" => format!("{} + {}", o[0], o[1]),
                    "v_sub_f32" => format!("{} - {}", o[0], o[1]),
                    "v_subrev_f32" => format!("{} - {}", o[1], o[0]),
                    "v_mul_f32" => format!("{} * {}", o[0], o[1]),
                    _ => self.legacy_product(inst, &o[0], &o[1]),
                })
            }
            "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" => {
                let o = fl(self, 3)?;
                E::F(format!("mad({}, {}, {})", o[0], o[1], o[2]))
            }
            "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" => {
                let o = fl(self, 3)?;
                E::F(format!("mac({}, {}, {})", o[0], o[1], o[2]))
            }
            "v_fmac_f32" | "v_mac_f32" => {
                let o = fl(self, 2)?;
                let acc = Self::outs(inst).first().and_then(|w| w.1).ok_or(Refused(format!("{at:#x}: {name}: no accumulator")))?;
                let acc = format!("asfloat({})", self.val(acc));
                let f = if name == "v_fmac_f32" { "mad" } else { "mac" };
                E::F(format!("{f}({}, {}, {acc})", o[0], o[1]))
            }
            "v_floor_f32" | "v_ceil_f32" | "v_trunc_f32" => E::F(format!("{}({})", &name[2..name.len() - 4], fl(self, 1)?[0])),
            // (as the translation: a divide for the unsigned divide's estimate, the host's own
            // unary operations; `v_rcp_f32`, which the translation corrects where a rounding reads
            // it soon after, is not taken yet)
            "v_rcp_iflag_f32" => E::F(format!("(1.0f / {})", fl(self, 1)?[0])),
            "v_max_f32" | "v_min_f32" | "v_max3_f32" | "v_min3_f32" => {
                let max = name.starts_with("v_max");
                let o = fl(self, if name.ends_with("3_f32") { 3 } else { 2 })?;
                let f = |a: &str, b: &str| Self::max_min(max, a, b);
                E::F(if o.len() == 3 { f(&f(&o[0], &o[1]), &o[2]) } else { f(&o[0], &o[1]) })
            }
            "v_med3_f32" => {
                let o = fl(self, 3)?;
                E::F(self.med3(inst, &o)?)
            }
            "v_fract_f32" => {
                // (`lower.rs` `fract`: never 1.0, the largest float under it there)
                let x = fl(self, 1)?.remove(0);
                let t = self.temp();
                self.line(&format!("float r{t} = frac({x});"));
                E::F(format!("(r{t} >= 1.0f ? asfloat(0x3f7fffffu) : r{t})"))
            }
            "v_mad_legacy_f32" => {
                let o = fl(self, 3)?;
                E::F(format!("({}) + {}", self.legacy_product(inst, &o[0], &o[1]), o[2]))
            }
            "v_add3_u32" => {
                let o = ints(self, 3)?;
                E::U(format!("{} + {} + {}", o[0], o[1], o[2]))
            }
            // (as the translation: the host's conversions, which saturate and give 0 for NaN)
            "v_cvt_u32_f32" => E::U(format!("uint({})", fl(self, 1)?[0])),
            "v_cvt_i32_f32" => E::U(format!("asuint(int({}))", fl(self, 1)?[0])),
            "v_cvt_flr_i32_f32" => E::U(format!("asuint(int(floor({})))", fl(self, 1)?[0])),
            "v_cvt_rpi_i32_f32" => E::U(format!("asuint(int(floor({} + 0.5f)))", fl(self, 1)?[0])),
            "v_rsq_f32" | "v_sqrt_f32" | "v_log_f32" | "v_exp_f32" => {
                let f = match name {
                    "v_rsq_f32" => "rsqrt",
                    "v_sqrt_f32" => "sqrt",
                    "v_log_f32" => "log2",
                    _ => "exp2",
                };
                E::F(format!("{f}({})", fl(self, 1)?[0]))
            }
            "v_rndne_f32" => E::F(format!("round({})", fl(self, 1)?[0])),
            // (`lower.rs` `trig_turns`: an angle in turns, its whole turns taken off first)
            "v_sin_f32" | "v_cos_f32" => {
                let f = if name == "v_sin_f32" { "sin" } else { "cos" };
                self.trig.insert(f);
                E::F(format!("{f}_turns({})", fl(self, 1)?[0]))
            }
            // (`lower.rs`: each source f32, or with op_sel_hi an f16 half (op_sel: the high one);
            // neg_hi the absolute value, neg a negation; `fmad`)
            "v_fma_mix_f32" => {
                if v.abs != 0 {
                    return no(format!("{at:#x}: {name} with abs"));
                }
                let mut xs = Vec::new();
                for i in 0..3 {
                    let op = *v.src.get(i).ok_or(Refused(format!("{at:#x}: {name}: a missing operand")))?;
                    let mut x = if v.opsel_hi >> i & 1 != 0 {
                        let raw = match op {
                            Operand::Const(c @ 240..=248) => hex(INLINE_F16[usize::from(c - 240)]),
                            _ => self.src(inst, &op, 0)?,
                        };
                        let h = if v.opsel >> i & 1 != 0 { format!("({raw} >> 16u)") } else { raw };
                        format!("f16tof32({h})")
                    } else {
                        format!("asfloat({})", self.src(inst, &op, 0)?)
                    };
                    if v.neg_hi >> i & 1 != 0 {
                        x = format!("abs({x})");
                    }
                    if v.neg >> i & 1 != 0 {
                        x = format!("(-{x})");
                    }
                    xs.push(x);
                }
                E::F(format!("mad({}, {}, {})", xs[0], xs[1], xs[2]))
            }
            // (`lower.rs`: the host's quotient; the rounded reciprocal where a rounding reads it
            // soon after, `rcp_quantized`, `rcp_rounded`)
            "v_rcp_f32" => {
                let a = fl(self, 1)?.remove(0);
                if crate::emit::lower::rcp_quantized_in(self.p, &self.readers, inst) || crate::emit::lower::probe_math(1) {
                    let t = self.temp();
                    self.line(&format!("float a{t} = {a};"));
                    self.line(&format!("precise float q{t} = 1.0f / a{t};"));
                    self.rcp_rounded = true;
                    E::F(format!("asfloat(rcp_rounded(asuint(a{t}), asuint(q{t})))"))
                } else {
                    E::F(format!("(1.0f / {a})"))
                }
            }
            "v_ffbh_u32" | "v_ffbh_i32" => {
                let x = ints(self, 1)?.remove(0);
                E::U(ops::first_high(self, name == "v_ffbh_i32", &x))
            }
            _ => return no(format!("{at:#x}: {name}")),
        };
        // (`lower.rs` `write_f`: the output modifier's product, -0 to +0 under LARP_OMOD_ZERO,
        // then the clamp)
        let e = match e {
            E::F(x) if v.omod != 0 => {
                let factor = ["1.0f", "2.0f", "4.0f", "0.5f"][usize::from(v.omod)];
                let t = self.temp();
                // (the whole result times the factor: `x` may be `a - b`)
                self.line(&format!("precise float m{t} = ({x}) * {factor};"));
                let zero = crate::emit::ports::omod_zero_raw()
                    && (!crate::emit::ports::scope_active() || crate::emit::ports::scope_admits(self.hash, Some(self.native.stage)));
                E::F(if zero { format!("(asuint(m{t}) == 0x80000000u ? 0.0f : m{t})") } else { format!("m{t}") })
            }
            e => e,
        };
        let e = match e {
            E::F(x) if v.clamp => E::F(format!("saturate({x})")),
            E::U(_) if v.clamp || v.omod != 0 => return no(format!("{at:#x}: {name}: an output modifier on an integer result")),
            e => e,
        };
        self.src0_dpp = None;
        // (the lanes DPP leaves unwritten keep their value, as those outside EXEC)
        let guard = match (guard, enable) {
            (Some(g), Some(e)) => Some(format!("(({g}) && ({e}))")),
            (g, e) => g.or(e),
        };
        let outs = Self::outs(inst);
        let [(w, old)] = outs[..] else {
            return no(format!("{at:#x}: {name}: {} results", outs.len()));
        };
        // (a scalar register a vector instruction writes, `v_readfirstlane`, `v_readlane`: the
        // wave's, written whatever EXEC holds)
        let guard = if inst.writes.iter().any(|x| x.1 == w && matches!(x.0, Reg::S(_))) { None } else { guard };
        let expr = match e {
            E::U(x) => x,
            E::F(x) => {
                let t = self.temp();
                self.line(&format!("precise float f{t} = {x};"));
                format!("asuint(f{t})")
            }
        };
        let expr = ops::placed(self, inst, expr);
        let expr = rays::changed(self, inst, expr)?;
        match (guard, old) {
            (Some(g), Some(o)) => self.assign(w, &expr, Some((&g, o))),
            (Some(_), None) => return no(format!("{at:#x}: {name}: a guarded write with no old value")),
            (None, _) => self.assign(w, &expr, None),
        }
        Ok(())
    }

    /// A 32-bit add or subtract with the carry (borrow) out as the lane's bit of a mask, and in
    /// (`_co_ci_`) from one: the sum in 64 bits, its upper half the carry.
    fn carry_add(&mut self, s: Site, data: bool, lane: bool) -> R<()> {
        let inst = self.inst(s);
        let name = inst.name();
        let at = inst.machine.offset;
        let Fields::Valu(v) = &inst.fields else { unreachable!() };
        if v.abs != 0 || v.neg != 0 || v.sdwa.is_some() || v.dpp.is_some() || v.clamp || v.omod != 0 {
            return no(format!("{at:#x}: {name} with modifiers"));
        }
        let (a, b) = (self.vsrc(inst, 0)?, self.vsrc(inst, 1)?);
        let cin = if name.contains("_co_ci_") {
            let op = v.src.get(2).ok_or(Refused(format!("{at:#x}: {name}: no carry in")))?;
            format!("({} ? 1u : 0u)", self.mask_src(inst, op)?)
        } else {
            "0u".into()
        };
        let (x, y) = if name.starts_with("v_subrev") { (b, a) } else { (a, b) };
        let op = if name.starts_with("v_sub") { "-" } else { "+" };
        let t = self.temp();
        self.line(&format!("uint64_t w{t} = uint64_t({x}) {op} uint64_t({y}) {op} uint64_t({cin});"));
        if lane {
            let Some(w) = inst.writes.iter().find(|w| matches!(w.0, Reg::S(_)) && self.st.masks.contains_key(&w.1)) else {
                return no(format!("{at:#x}: {name}: no mask written"));
            };
            let bname = format!("l_{}", w.1.0);
            self.bools.insert(bname.clone());
            self.line(&format!("{bname} = (w{t} >> 32) != 0;"));
        }
        if data {
            let Some(&(r, w)) = inst.writes.iter().find(|w| matches!(w.0, Reg::V(_))) else {
                return no(format!("{at:#x}: {name}: no result"));
            };
            let guard = match self.guard_of(s) {
                Some(g) => Some(self.boolean(g)?),
                None => None,
            };
            let expr = format!("uint(w{t})");
            match (guard, inst.read(r)) {
                (Some(g), Some(o)) => self.assign(w, &expr, Some((&g, o))),
                (Some(_), None) => return no(format!("{at:#x}: {name}: a guarded write with no old value")),
                (None, _) => self.assign(w, &expr, None),
            }
        }
        Ok(())
    }

    /// Group memory (`lower/lds.rs` `ds`): `_lds`, a dword an element, the address taken as
    /// dword-aligned and in bounds as there; a read through the guard (the old values outside
    /// it), a write, an atomic operation under it. The console's wave runs an instruction in
    /// every lane before the next, and its compiler leaves out the barriers that would order
    /// them within the wave: where every thread runs, an access after another's that could
    /// meet it (a read after a write, a write after either) waits at a barrier first.
    fn ds(&mut self, s: Site) -> R<()> {
        let inst = self.inst(s);
        let name = inst.name();
        let at = inst.machine.offset;
        let Fields::Ds { dst, addr, data, offset0, offset1, .. } = &inst.fields else { unreachable!() };
        let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
        let read = name.starts_with("ds_read");
        let meets = if read { self.lds_wrote } else { self.lds_wrote || self.lds_read };
        if meets && self.m.threads > 1 && self.together.get(s.0).copied().unwrap_or(false) {
            self.line("GroupMemoryBarrierWithGroupSync();");
            self.lds_wrote = false;
            self.lds_read = false;
        }
        if read {
            self.lds_read = true;
        } else {
            self.lds_wrote = true;
        }
        self.lds_used = true;
        let Some(Operand::Vector { reg: areg, .. }) = *addr else {
            return no(format!("{at:#x}: {name}: its address"));
        };
        let av = inst.read(Reg::V(areg)).ok_or(Refused(format!("{at:#x}: {name}: its address")))?;
        let a = self.val(av);
        let t = self.temp();
        self.line(&format!("uint a{t} = {a};"));
        let place = |o: u32| format!("_lds[(a{t} + {o}u) >> 2u]");
        let guard = match self.guard_of(s) {
            Some(g) => Some(self.boolean(g)?),
            None => None,
        };
        let dreg = match *dst {
            Some(Operand::Vector { reg, .. }) => Some(reg),
            _ => None,
        };
        let data_of = |l: &mut Self, e: usize, k: u8| -> R<String> {
            let Some(&Operand::Vector { reg, .. }) = data.get(e) else {
                return no(format!("{at:#x}: {name}: its data"));
            };
            let v = inst.read(Reg::V(reg + k)).ok_or(Refused(format!("{at:#x}: {name}: its data")))?;
            Ok(l.val(v))
        };
        let width = |n: &str| match n.rsplit('_').next() {
            Some("b64") => 2u32,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        // (byte offset, dwords) an element; read2/write2 scale their two offsets by the element
        // size (x64 for st64)
        let pair = |n: &str| -> Vec<(u32, u32)> {
            let w = width(n);
            let scale = 4 * w * if n.contains("st64") { 64 } else { 1 };
            vec![(u32::from(*offset0) * scale, w), (u32::from(*offset1) * scale, w)]
        };
        let base = name.trim_end_matches("_hi").trim_end_matches("_d16");
        let sub = match base {
            "ds_read_u8" | "ds_read_i8" | "ds_write_b8" => Some(8u32),
            "ds_read_u16" | "ds_read_i16" | "ds_write_b16" => Some(16),
            _ => None,
        }
        .filter(|_| base == name || name.ends_with("_d16") && base.starts_with("ds_read") || name.ends_with("_d16_hi"));
        // (the results, in the registers' order; each from an expression)
        let mut results: Vec<String> = Vec::new();
        let open = |l: &mut Self| {
            if let Some(g) = &guard {
                l.line(&format!("if ({g}) {{"));
                l.depth += 1;
            }
        };
        if let Some(bits) = sub {
            let mask = (1u64 << bits) as u32 - 1;
            self.line(&format!("uint b{t} = ((a{t} + {offset}u) & 3u) << 3u;"));
            if read {
                let w = format!("({} >> b{t})", place(offset));
                let x = if base.contains("_i") {
                    format!("uint(int({w} << {}u) >> {})", 32 - bits, 32 - bits)
                } else {
                    format!("({w} & {}u)", mask)
                };
                let x = if base == name {
                    x
                } else {
                    let r = dreg.ok_or(Refused(format!("{at:#x}: {name}: its result")))?;
                    let old = inst.read(Reg::V(r)).map(|v| self.val(v)).unwrap_or_else(|| "0u".into());
                    if name.ends_with("_hi") {
                        format!("(({old} & 0xffffu) | (({x} & 0xffffu) << 16u))")
                    } else {
                        format!("(({old} & 0xffff0000u) | ({x} & 0xffffu))")
                    }
                };
                open(self);
                results.push(x);
            } else {
                let mut x = data_of(self, 0, 0)?;
                if name != base {
                    x = format!("({x} >> 16u)");
                }
                open(self);
                let p = place(offset);
                self.line(&format!("InterlockedAnd({p}, ~({}u << b{t}));", mask));
                self.line(&format!("InterlockedOr({p}, ({x} & {}u) << b{t});", mask));
            }
        } else if let Some(rest) = name.strip_prefix("ds_read") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return no(format!("{at:#x}: {name}"));
            };
            open(self);
            for (off, w) in elements {
                for k in 0..w {
                    results.push(place(off + 4 * k));
                }
            }
        } else if let Some(rest) = name.strip_prefix("ds_write") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return no(format!("{at:#x}: {name}"));
            };
            let mut stores = Vec::new();
            for (e, (off, w)) in elements.into_iter().enumerate() {
                for k in 0..w {
                    stores.push((off + 4 * k, data_of(self, e, k as u8)?));
                }
            }
            open(self);
            for (off, x) in stores {
                let p = place(off);
                self.line(&format!("{p} = {x};"));
            }
        } else {
            // (atomics: the old value back with `_rtn`; compare with data0, store data1)
            let op = name.strip_prefix("ds_").map(|n| n.replace("_rtn", "")).unwrap_or_default();
            let call = match op.as_str() {
                "add_u32" => "InterlockedAdd",
                "sub_u32" => "InterlockedAdd",
                "and_b32" => "InterlockedAnd",
                "or_b32" => "InterlockedOr",
                "xor_b32" => "InterlockedXor",
                "min_u32" => "InterlockedMin",
                "max_u32" => "InterlockedMax",
                "wrxchg_b32" => "InterlockedExchange",
                "cmpst_b32" => "InterlockedCompareExchange",
                _ => return no(format!("{at:#x}: {name}")),
            };
            let v0 = data_of(self, 0, 0)?;
            let v1 = if op == "cmpst_b32" { Some(data_of(self, 1, 0)?) } else { None };
            open(self);
            let p = place(offset);
            self.line(&format!("uint o{t};"));
            match (op.as_str(), v1) {
                ("sub_u32", _) => self.line(&format!("{call}({p}, 0u - {v0}, o{t});")),
                (_, Some(v1)) => self.line(&format!("{call}({p}, {v0}, {v1}, o{t});")),
                _ => self.line(&format!("{call}({p}, {v0}, o{t});")),
            }
            if name.contains("_rtn") {
                results.push(format!("o{t}"));
            }
        }
        // the results, the old values outside the guard
        let outs: Vec<(Value, Option<Value>)> = match dreg {
            Some(r) if !results.is_empty() => (0..results.len() as u8)
                .map(|k| inst.write(Reg::V(r + k)).map(|w| (w, inst.read(Reg::V(r + k)))))
                .collect::<Option<Vec<_>>>()
                .ok_or(Refused(format!("{at:#x}: {name}: its results")))?,
            _ => Vec::new(),
        };
        for (k, (w, _)) in outs.iter().enumerate() {
            if self.need.contains(w) {
                let n = self.val(*w);
                self.line(&format!("{n} = {};", results[k]));
            }
        }
        if guard.is_some() {
            self.depth -= 1;
            let olds: Vec<(Value, Option<Value>)> = outs.iter().filter(|(w, _)| self.need.contains(w)).copied().collect();
            if olds.is_empty() {
                self.line("}");
            } else {
                self.line("} else {");
                self.depth += 1;
                for (w, old) in olds {
                    let Some(o) = old else {
                        return no(format!("{at:#x}: {name}: a guarded read with no old value"));
                    };
                    let (x, y) = (self.val(w), self.val(o));
                    self.line(&format!("{x} = {y};"));
                }
                self.depth -= 1;
                self.line("}");
            }
        }
        Ok(())
    }

    /// DPP (`lower.rs` `dpp`): source 0 as another lane of the console wave holds it, through
    /// group memory in a block every thread runs (each thread's register as it stands, the lanes
    /// outside EXEC holding their old values as the console's do); the lanes that write (none:
    /// all). Under `LARP_LANE_EXACT`, as the translation reads it: a source lane outside EXEC
    /// gives 0 (DPP8, or `bound_ctrl`) or leaves the reading lane unwritten, unless `fi`.
    fn dpp(&mut self, s: Site, d: Dpp, guard: Option<&str>) -> R<Option<String>> {
        let inst = self.inst(s);
        let at = inst.machine.offset;
        let Fields::Valu(v) = &inst.fields else { unreachable!() };
        if !self.together.get(s.0).copied().unwrap_or(false) {
            wants_every_thread(s.0);
            return no(format!("{at:#x}: DPP where not every thread runs"));
        }
        let Some(&Operand::Vector { reg, .. }) = v.src.first() else {
            return no(format!("{at:#x}: a DPP operand"));
        };
        let x = inst.read(Reg::V(reg)).ok_or(Refused(format!("{at:#x}: a DPP operand")))?;
        let xs = self.val(x);
        let (src, inside, masks, zero) = match d {
            Dpp::Lanes { sel, .. } => (format!("((_lane & ~7u) | (({sel:#x}u >> ((_lane & 7u) * 3u)) & 7u))"), None, None, false),
            Dpp::Row { ctrl, row_mask, bank_mask, bound_ctrl, .. } => {
                let n = u32::from(ctrl & 15);
                let (src, inside) = match ctrl {
                    0..=0xFF => (format!("((_lane & ~3u) | (({ctrl:#x}u >> ((_lane & 3u) * 2u)) & 3u))"), None),
                    0x101..=0x10F => (format!("(_lane + {n}u)"), Some(format!("((_lane & 15u) < {}u)", 16 - n))),
                    0x111..=0x11F => (format!("(_lane - {n}u)"), Some(format!("((_lane & 15u) >= {n}u)"))),
                    0x121..=0x12F => (format!("((_lane & ~15u) | (((_lane & 15u) - {n}u) & 15u))"), None),
                    0x140 => ("(_lane ^ 15u)".into(), None),
                    0x141 => ("(_lane ^ 7u)".into(), None),
                    0x150..=0x15F => (format!("((_lane & ~15u) | {n}u)"), None),
                    0x160..=0x16F => (format!("(_lane ^ {n}u)"), None),
                    _ => return no(format!("{at:#x}: a DPP lane pattern ({ctrl:#x})")),
                };
                (src, inside, (row_mask != 0xF || bank_mask != 0xF).then_some((row_mask, bank_mask)), bound_ctrl)
            }
        };
        let (fi, gives_zero) = match d {
            Dpp::Lanes { fi, .. } => (fi, true),
            Dpp::Row { fi, bound_ctrl, .. } => (fi, bound_ctrl),
        };
        let lane_exact = crate::emit::ports::lane_exact_raw()
            && (!crate::emit::ports::scope_active() || crate::emit::ports::scope_admits(self.hash, Some(self.native.stage)));
        let exact = guard.filter(|_| !fi && lane_exact && self.m.compute.is_some());
        let k = self.xchs;
        self.xchs += 1;
        let t = self.temp();
        // (a source lane past the group's threads is read at the last, its value not taken)
        let there = format!("min(_t - _lane + {src}, {}u)", self.m.threads - 1);
        let val = match exact {
            Some(g) if gives_zero => format!("(({g}) ? {xs} : 0u)"),
            _ => xs,
        };
        if self.loops.values().any(|lp| lp.body.contains(&s.0)) {
            self.line("GroupMemoryBarrierWithGroupSync();");
        }
        self.line(&format!("xch{k}[_t] = {val};"));
        let mut enable: Vec<String> = Vec::new();
        if let Some(g) = exact
            && !gives_zero
        {
            self.line(&format!("xon{k}[_t] = ({g}) ? 1u : 0u;"));
            self.xons.insert(k);
            enable.push(format!("(xon{k}[{there}] != 0u)"));
        }
        self.line("GroupMemoryBarrierWithGroupSync();");
        let mut r = format!("xch{k}[{there}]");
        if let Some(i) = inside {
            if zero {
                r = format!("({i} ? {r} : 0u)");
            } else {
                enable.push(i);
            }
        }
        if let Some((rm, bm)) = masks {
            enable.push(format!("((({rm}u >> ((_lane >> 4u) & 3u)) & ({bm}u >> ((_lane >> 2u) & 3u)) & 1u) != 0u)"));
        }
        self.line(&format!("uint d{t} = {r};"));
        self.src0_dpp = Some(format!("d{t}"));
        Ok((!enable.is_empty()).then(|| enable.join(" && ")))
    }

    /// `v_mul_legacy_f32` (+0 where a factor is ±0) in the form the translation gives it under
    /// the arm's switches (`lower.rs` `legacy_mul`, `bitcode/guards.rs`): a square exactly, a
    /// product by a normal constant too under `LARP_HOST_FLOAT` bit 1; under `LARP_LEGACY_MUL_FAST=3` no guard unless a factor is
    /// a result that can be an infinity or a NaN; under `LARP_LEGACY_MUL_FAST` one compare of
    /// the product; else the compare of each factor.
    /// A float maximum or minimum as the translation makes it (`lower.rs` `max_min`): the host's,
    /// or with the zeros' signs fixed unless `LARP_HOST_FLOAT` bit 0 is set.
    fn max_min(max: bool, a: &str, b: &str) -> String {
        let native = crate::emit::lower::host_float_bits() & 1 != 0;
        match (native, max) {
            (true, true) => format!("max({a}, {b})"),
            (true, false) => format!("min({a}, {b})"),
            (false, true) => format!("fmax_z({a}, {b})"),
            (false, false) => format!("fmin_z({a}, {b})"),
        }
    }

    /// `v_med3_f32` as the translation makes it (`lower.rs` `med3`, `med3_by_top`): the
    /// host's min and max, the median by the top value under `LARP_MED3_ZERO` (unless two
    /// operands are constants other than 0), the least where an operand is NaN. Refused where
    /// `LARP_HOST_FLOAT` bit 2 asks a clamp, or where an operand may be a constant the lifter
    /// cannot tell (a modified one, or one made by a move).
    fn med3(&mut self, inst: &ir::Inst, o: &[String]) -> R<String> {
        let at = inst.machine.offset;
        let Fields::Valu(v) = &inst.fields else { unreachable!() };
        if crate::emit::lower::host_float_bits() & 4 != 0 {
            return no(format!("{at:#x}: v_med3_f32 under LARP_HOST_FLOAT's clamp"));
        }
        let ports = crate::emit::ports::med3_zero_raw()
            && (!crate::emit::ports::scope_active() || crate::emit::ports::scope_admits(self.hash, Some(self.native.stage)));
        let mut constants = 0;
        for k in 0..3 {
            match v.src.get(k) {
                Some(Operand::Literal(x)) if v.abs >> k & 1 == 0 && v.neg >> k & 1 == 0 => constants += usize::from(f32::from_bits(*x) != 0.0),
                Some(&Operand::Const(c)) if v.abs >> k & 1 == 0 && v.neg >> k & 1 == 0 => {
                    constants += usize::from(constant(c).is_some_and(|x| f32::from_bits(x) != 0.0));
                }
                Some(Operand::Literal(_) | Operand::Const(_)) => return no(format!("{at:#x}: v_med3_f32 of a modified constant")),
                Some(Operand::Vector { reg, .. }) | Some(Operand::Scalar { code: reg, .. }) if ports => {
                    let r = if matches!(v.src[k], Operand::Vector { .. }) { Reg::V(*reg) } else { Reg::S(*reg) };
                    if let Some(&d) = inst.read(r).and_then(|x| self.defs.get(&x))
                        && self.inst(d).name().ends_with("mov_b32")
                    {
                        // (RECOMP-VS: a constant moved unguarded in the same block, `lift_ops.rs`: a
                        // constant to the translation, which folds the move; one under a modifier
                        // is refused, as a modified constant is)
                        match ops::moved_constant(self, inst, d) {
                            Some(_) if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 => return no(format!("{at:#x}: v_med3_f32 of a modified constant")),
                            Some(x) => constants += usize::from(x != 0.0),
                            None => return no(format!("{at:#x}: v_med3_f32 of a moved value (a constant to the translation?)")),
                        }
                    }
                }
                _ => {}
            }
        }
        let t = self.temp();
        self.line(&format!("float a{t} = {}, b{t} = {}, c{t} = {};", o[0], o[1], o[2]));
        let (a, b, c) = (format!("a{t}"), format!("b{t}"), format!("c{t}"));
        self.line(&format!("float lo{t} = min({a}, {b}), hi{t} = max({a}, {b});"));
        let median = if ports && constants < 2 {
            self.line(&format!("float top{t} = max(hi{t}, {c});"));
            let (bc, ac, ab) = (Self::max_min(true, &b, &c), Self::max_min(true, &a, &c), Self::max_min(true, &a, &b));
            format!("(top{t} == {a} ? {bc} : (top{t} == {b} ? {ac} : {ab}))")
        } else {
            format!("max(lo{t}, min(hi{t}, {c}))")
        };
        Ok(format!("((isnan({a}) || isnan({b}) || isnan({c})) ? min(lo{t}, {c}) : {median})"))
    }
    fn legacy_product(&self, inst: &ir::Inst, a: &str, b: &str) -> String {
        use crate::emit::bitcode::guards::Level;
        use crate::emit::lower;
        let Fields::Valu(v) = &inst.fields else { unreachable!() };
        let stage = lower::legacy_mul_stage(false, false);
        if v.src.first() == v.src.get(1) && (v.abs & 1) == (v.abs >> 1 & 1) && (v.neg & 1) == (v.neg >> 1 & 1) {
            return format!("{a} * {b}");
        }
        if stage && lower::legacy_mul_guards() == Some(Level::Bold) && !self.makes_wild(inst, 0) && !self.makes_wild(inst, 1) {
            return format!("{a} * {b}");
        }
        let k = |op: Option<&Operand>| match op {
            Some(Operand::Literal(x)) => Some(f32::from_bits(*x)),
            Some(Operand::Const(c)) => constant(*c).map(f32::from_bits),
            _ => None,
        };
        // (`LARP_HOST_FLOAT` bit 1 alone asks the other factor only; without it the constant is a
        // factor like another, and the fast form gives +0 for a NaN times it)
        let one = lower::host_float_bits() & 2 != 0;
        if one && k(v.src.first()).is_some_and(f32::is_normal) {
            return format!("({b} == 0.0f ? 0.0f : {a} * {b})");
        }
        if one && k(v.src.get(1)).is_some_and(f32::is_normal) {
            return format!("({a} == 0.0f ? 0.0f : {a} * {b})");
        }
        if stage && lower::legacy_mul_fast() {
            return format!("legacy_fast({a}, {b})");
        }
        format!("mul_legacy({a}, {b})")
    }

    /// `bitcode/guards.rs` `makes_wild` on the console code: whether source `k` of `inst` is
    /// the result of an operation that can make an infinity or a NaN (a reciprocal, root,
    /// logarithm, exponential, sine, division) or a constant at the end of the range, looked
    /// at through copies, sign changes and products by constants.
    fn makes_wild(&self, inst: &ir::Inst, k: usize) -> bool {
        const LARGE: f32 = 1e18;
        let Fields::Valu(v) = &inst.fields else { return true };
        let Some(op) = v.src.get(k).copied() else { return true };
        let reg = match op {
            Operand::Literal(x) => return !(f32::from_bits(x).abs() < LARGE),
            Operand::Const(c) => return constant(c).is_none_or(|x| !(f32::from_bits(x).abs() < LARGE)),
            Operand::Scalar { code, .. } => Reg::S(code),
            Operand::Vector { reg, .. } => Reg::V(reg),
            _ => return true,
        };
        let Some(mut val) = inst.read(reg) else { return true };
        for _ in 0..8 {
            let Some(&s) = self.defs.get(&val) else { return false };
            let d = self.inst(s);
            let name = d.name();
            if ["v_rcp", "v_rsq", "v_sqrt", "v_log", "v_exp", "v_sin", "v_cos", "v_div", "v_ldexp"].iter().any(|p| name.starts_with(p)) {
                return true;
            }
            let Fields::Valu(dv) = &d.fields else { return false };
            let follow = match name {
                "v_mov_b32" => Some(0),
                "v_mul_f32" | "v_mul_legacy_f32" => {
                    let is_k = |o: Option<&Operand>| matches!(o, Some(Operand::Literal(_) | Operand::Const(_)));
                    if is_k(dv.src.get(1)) { Some(0) } else if is_k(dv.src.first()) { Some(1) } else { None }
                }
                "v_sub_f32" if matches!(dv.src.first(), Some(Operand::Const(128))) => Some(1),
                _ => None,
            };
            let Some(j) = follow else { return false };
            let next = match dv.src.get(j).copied() {
                Some(Operand::Scalar { code, .. }) => d.read(Reg::S(code)),
                Some(Operand::Vector { reg, .. }) => d.read(Reg::V(reg)),
                Some(Operand::Literal(x)) => return !(f32::from_bits(x).abs() < LARGE),
                _ => return false,
            };
            let Some(n) = next else { return false };
            val = n;
        }
        true
    }

    fn compare(&mut self, inst: &ir::Inst, rest: &str) -> R<String> {
        let c = self.compare_plain(inst, rest)?;
        if !self.reflect_tests.contains(&inst.machine.offset) {
            return Ok(c);
        }
        // (`lower/reflections.rs` `reflection_mask`: with the host's rates on, a term of 1 alone
        // gives a pixel no ray)
        let term = self.fsrc(inst, 0)?;
        let u = self
            .shader
            .user_data
            .iter()
            .find(|u| u.root == RootType::Other(crate::emit::USER_REFLECTIONS) && u.slot == 0 && u.dword == crate::emit::REFLECTION_RATES)
            .map(|u| u.index)
            .ok_or(Refused(format!("{:#x}: the host's word of reflection rates", inst.machine.offset)))?;
        self.ud_dwords = self.ud_dwords.max(u + 1);
        let rates = match self.zero {
            Some(_) => format!("ud[{}u + _zero][{}]", u / 4, u % 4),
            None => format!("ud[{}][{}]", u / 4, u % 4),
        };
        Ok(format!("({rates} != 0u ? ({term} >= 1.0f) : {c})"))
    }

    fn compare_plain(&mut self, inst: &ir::Inst, rest: &str) -> R<String> {
        let at = inst.machine.offset;
        let (op, ty) = rest.rsplit_once('_').ok_or(Refused(format!("{at:#x}: v_cmp_{rest}")))?;
        // (`lower.rs` `v_cmp_class_f32`: bit k of source 1 tests class k of source 0, its
        // modifiers taken: signalling NaN, quiet NaN, -inf, -normal, -denormal, -0, +0,
        // +denormal, +normal, +inf; `fclass`)
        if op == "class" && ty == "f32" {
            let (x, m) = (self.fbits(inst, 0)?, self.vsrc(inst, 1)?);
            return Ok(format!("((({m}) >> fclass({x})) & 1u) != 0u"));
        }
        if op == "class" && ty == "f16" {
            return num::class(self, inst);
        }
        match ty {
            "f32" | "f16" => {
                let half = ty == "f16";
                let (a, b) = if half { (num::float(self, inst, 0)?, num::float(self, inst, 1)?) } else { (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?) };
                Ok(match op {
                    "f" => "false".into(),
                    "t" | "tru" => "true".into(),
                    "lt" => format!("({a} < {b})"),
                    "eq" => format!("({a} == {b})"),
                    "le" => format!("({a} <= {b})"),
                    "gt" => format!("({a} > {b})"),
                    "lg" => format!("({a} < {b} || {a} > {b})"),
                    "ge" => format!("({a} >= {b})"),
                    "o" => format!("({a} == {a} && {b} == {b})"),
                    "u" => format!("({a} != {a} || {b} != {b})"),
                    "nge" => format!("!({a} >= {b})"),
                    "nlg" => format!("!({a} < {b} || {a} > {b})"),
                    "ngt" => format!("!({a} > {b})"),
                    "nle" => format!("!({a} <= {b})"),
                    "neq" => format!("!({a} == {b})"),
                    "nlt" => format!("!({a} < {b})"),
                    _ => return no(format!("{at:#x}: v_cmp_{rest}")),
                })
            }
            "u32" | "i32" | "u16" | "i16" => {
                let half = ty.ends_with("16");
                let whole = |l: &mut Self, k| if half { num::integer(l, inst, k, ty == "i16") } else { l.vsrc(inst, k) };
                let (mut a, mut b) = (whole(self, 0)?, whole(self, 1)?);
                if ty == "i32" {
                    (a, b) = (format!("int({a})"), format!("int({b})"));
                }
                Ok(match op {
                    "f" => "false".into(),
                    "t" => "true".into(),
                    "lt" => format!("({a} < {b})"),
                    "eq" => format!("({a} == {b})"),
                    "le" => format!("({a} <= {b})"),
                    "gt" => format!("({a} > {b})"),
                    "ne" | "lg" => format!("({a} != {b})"),
                    "ge" => format!("({a} >= {b})"),
                    _ => return no(format!("{at:#x}: v_cmp_{rest}")),
                })
            }
            "u64" | "i64" => ops::compare64(self, inst, op, ty == "i64"),
            _ => no(format!("{at:#x}: v_cmp_{rest}")),
        }
    }

    fn smem(&mut self, s: Site) -> R<()> {
        let inst = self.inst(s);
        let name = inst.name();
        let at = inst.machine.offset;
        let Fields::Smem { data, offset, soffset, .. } = &inst.fields else { unreachable!() };
        if self.lane_places.contains(&s)
            && let (Some(Operand::Scalar { code, .. }), Some(a)) = (*data, self.scalar.get(&s).copied())
        {
            for (k, w) in inst.writes.iter().enumerate() {
                if w.0 == Reg::S(code + k as u8) && self.need.contains(&w.1) {
                    self.assign(w.1, &hex(a.offset / 4 + k as u32), None);
                }
            }
            return Ok(());
        }
        if let Some(a) = self.scalar.get(&s).copied().filter(|a| a.param == CODE) {
            return self.code_smem(s, a);
        }
        if !name.starts_with("s_buffer_")
            && let Some(&(u, first)) = self.size_uses.get(&s)
        {
            return self.size_words(s, u, first);
        }
        let Some(rest) = name.strip_prefix("s_buffer_load_dword") else {
            return no(format!("{at:#x}: {name} read as numbers (a descriptor or memory by address)"));
        };
        let n: u32 = match rest {
            "" => 1,
            "x2" => 2,
            "x4" => 4,
            "x8" => 8,
            "x16" => 16,
            _ => return no(format!("{at:#x}: {name}")),
        };
        let Some(Operand::Scalar { code: dcode, .. }) = *data else {
            return no(format!("{at:#x}: {name}"));
        };
        let view = self.view(s, false)?;
        let mut fixed = Some(*offset as u32);
        let mut off = hex(*offset as u32);
        if let Operand::Scalar { code, .. } = *soffset
            && code != NULL
        {
            let so = inst.read(Reg::S(code)).ok_or(Refused(format!("{at:#x}: {name}")))?;
            off = format!("{off} + {}", self.val(so));
            fixed = None;
        }
        if let Some(Source::Built { address, .. }) = self.descs.get(&s).cloned() {
            if address.offset != 0 {
                off = format!("{off} + {}", hex(address.offset));
                fixed = fixed.map(|f| f.wrapping_add(address.offset));
            }
            if let Some(d) = address.dynamic {
                off = format!("{off} + {}", self.val(d));
                fixed = None;
            }
        }
        // the dwords by rows of 16 console bytes (one shift a row, as the translation's
        // `LARP_CUT_SMEM`) where the offset is fixed, else one at a time
        let mut words: Vec<String> = Vec::new();
        let mut k = 0;
        while k < n {
            let (o, fixed_k, w) = match fixed {
                Some(c) => {
                    let byte = c.wrapping_add(4 * k);
                    let room = (16 - (byte & 15)) / 4;
                    (hex(byte), Some(byte), room.min(n - k).max(1))
                }
                None => (if k == 0 { format!("({off})") } else { format!("({off} + {}u)", 4 * k) }, None, (n - k).min(4)),
            };
            // (a buffer picked from the heap: raw or a constant one, as the host's table says)
            words.extend(if heap::picked(self, s) { heap::scalar(self, &view, &o, w, false, at)? } else { self.load(&view, &o, fixed_k, w, at as u32)? });
            k += w;
        }
        for (k, w) in words.iter().enumerate() {
            if let Some(v) = inst.write(Reg::S(dcode + k as u8))
                && self.need.contains(&v)
            {
                self.assign(v, w, None);
            }
        }
        Ok(())
    }

    fn buffer(&mut self, s: Site) -> R<()> {
        let inst = self.inst(s);
        let name = inst.name();
        let at = inst.machine.offset;
        let Fields::Buffer { data, addr, soffset, offset, offen, idxen, format, lds, tfe, .. } = &inst.fields else { unreachable!() };
        if *lds || *tfe || format.is_some() && !name.starts_with("tbuffer_load_format_") {
            return no(format!("{at:#x}: {name} (LDS, tfe or a format of its own)"));
        }
        if name == "buffer_store_format_xyzw" {
            return self.buffer_store(s);
        }
        // (RECOMP-VS: four 16-bit channels, `lift_ops.rs`)
        if name == "buffer_store_format_d16_xyzw" {
            return ops::d16_store(self, s);
        }
        if name.starts_with("buffer_load_format_d16_") {
            return ops::d16_load(self, s);
        }
        // (`lower.rs` `buffer`: a raw store of dwords; an atomic operation on one dword, the
        // dword from before coming back with `glc`)
        let atomic = name.strip_prefix("buffer_atomic_");
        if let Some(op) = atomic
            && !matches!(op, "add" | "and" | "or" | "xor" | "smin" | "smax" | "umin" | "umax" | "swap" | "cmpswap")
        {
            return no(format!("{at:#x}: {name}"));
        }
        if atomic.is_some() && heap::picked(self, s) {
            return no(format!("{at:#x}: {name} through a view picked from the heap (typed or raw, as the host made it)"));
        }
        let store = name.starts_with("buffer_store_");
        let returns = atomic.is_some() && matches!(inst.fields, Fields::Buffer { cache, .. } if cache.glc);
        let kind = if atomic.is_some() { Some("dword") } else { name.strip_prefix("buffer_load_").or(name.strip_prefix("tbuffer_load_")).or(name.strip_prefix("buffer_store_")) };
        let (typed, n) = match kind {
            Some("dword") => (false, 1u32),
            Some("dwordx2") => (false, 2),
            Some("dwordx3") => (false, 3),
            Some("dwordx4") => (false, 4),
            Some("format_x") => (true, 1),
            Some("format_xy") => (true, 2),
            Some("format_xyz") => (true, 3),
            Some("format_xyzw") => (true, 4),
            _ => return no(format!("{at:#x}: {name}")),
        };
        if typed && (store || atomic.is_some()) {
            return no(format!("{at:#x}: {name} (a typed write of some channels)"));
        }
        let Operand::Vector { reg: areg, .. } = *addr else {
            return no(format!("{at:#x}: a buffer address"));
        };
        let Some(Operand::Vector { reg: dreg, .. }) = *data else {
            return no(format!("{at:#x}: a buffer result"));
        };
        let vaddr = |l: &mut Self, k: u8| -> R<String> {
            let v = inst.read(Reg::V(areg + k)).ok_or(Refused(format!("{at:#x}: a buffer address")))?;
            Ok(l.val(v))
        };
        // A format of its own (`lower.rs` `format_load`): the element's dwords through the raw
        // view, at the raw access's byte, each channel converted as the console's buffer unit does.
        let fmt = match *format {
            Some(f) => {
                let (bits, numeric) = crate::emit::lower::buffer_format(f).ok_or(Refused(format!("{at:#x}: buffer format {f}")))?;
                let total: u32 = bits.iter().sum();
                if *idxen {
                    return no(format!("{at:#x}: a typed-format load by index"));
                }
                if total % 32 != 0 {
                    return no(format!("{at:#x}: a buffer format below a dword ({f})"));
                }
                Some((bits, numeric, total / 32))
            }
            None => None,
        };
        let typed = typed && fmt.is_none();
        let vindex = if *idxen { Some(vaddr(self, 0)?) } else { None };
        let mut off = hex(u32::from(*offset));
        let mut fixed = Some(u32::from(*offset));
        if *offen {
            off = format!("{off} + {}", vaddr(self, u8::from(*idxen))?);
            fixed = None;
        }
        if !matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128)) {
            let so = self.src(inst, soffset, 0)?;
            off = format!("{off} + {so}");
            fixed = None;
        }
        // (`lower.rs` `buffer`: a typed read of a view the layout names writable through a
        // writable handle)
        let uav = self.descs.get(&s).and_then(|x| self.used_kind_of(x)).is_some_and(|u| u.kind == ResourceType::Uav);
        if typed && uav {
            self.typed_ty = "RWBuffer<float4>";
        }
        self.raw_rw = store || atomic.is_some();
        let view = self.view(s, typed);
        self.raw_rw = false;
        self.typed_ty = "Buffer<float4>";
        let view = view?;
        let guard = match self.guard_of(s) {
            Some(g) => Some(self.boolean(g)?),
            None => None,
        };
        let results: u8 = if store || atomic.is_some() && !returns { 0 } else { n as u8 };
        let outs: Vec<(Value, Option<Value>)> = (0..results)
            .map(|k| inst.write(Reg::V(dreg + k)).map(|w| (w, inst.read(Reg::V(dreg + k)))))
            .collect::<Option<Vec<_>>>()
            .ok_or(Refused(format!("{at:#x}: {name}: its results")))?;
        if let Some(g) = &guard {
            self.line(&format!("if ({g}) {{"));
            self.depth += 1;
        }
        let words: Vec<String> = if typed {
            if *offen || fixed != Some(0) {
                return no(format!("{at:#x}: a typed buffer load at an offset"));
            }
            let View::Typed { handle } = &view else {
                return no(format!("{at:#x}: a typed load through a raw view"));
            };
            let t = self.temp();
            self.line(&format!("uint4 t{t} = asuint({handle}[{}]);", vindex.clone().unwrap_or_else(|| "0u".into())));
            (0..n as usize).map(|k| format!("t{t}.{}", ["x", "y", "z", "w"][k])).collect()
        } else {
            if let Some(i) = &vindex {
                let used = match self.descs.get(&s) {
                    Some(Source::Loaded { load, first }) => self
                        .scalar
                        .get(load)
                        .copied()
                        .and_then(|a| self.used_kind(self.native.layout[a.param].user_data, a.offset / 4 + u32::from(*first))),
                    Some(x) if desc::joined(x) => self.used_kind_of(x),
                    _ => None,
                };
                match used {
                    // (`lower.rs` `buffer`: a structured buffer by its used-resource entry's
                    // stride, read raw at the element's byte, `element_byte`)
                    Some(u) if u.kind != ResourceType::Cbv && u.stride >= 4 && u.stride % 4 == 0 => {
                        let byte = format!("{i} * {}u + {off}", u.stride);
                        off = if crate::emit::ports::index_wrap() {
                            format!("({i} > {}u ? 0xffffffffu : {byte})", 0x7fff_ffff / u.stride)
                        } else {
                            byte
                        };
                    }
                    None if heap::picked(self, s) => off = heap::element(self, &view, i, &off, at)?,
                    // (a raw buffer, stride 1: the index is the byte)
                    Some(u) if u.kind != ResourceType::Cbv && u.stride == 1 => off = format!("{i} + {off}"),
                    // (RECOMP-VS: `lower.rs` `buffer`, a constant buffer read per lane: rows of 16 bytes)
                    Some(u) if u.kind == ResourceType::Cbv && matches!(view, View::Constants { .. }) => off = format!("{i} * 16u + {off}"),
                    _ => return no(format!("{at:#x}: a buffer read by index of a stride the lifter does not take")),
                }
            }
            if let Some(Source::Built { address, .. }) = self.descs.get(&s).cloned() {
                if address.offset != 0 {
                    off = format!("{off} + {}", hex(address.offset));
                }
                if let Some(d) = address.dynamic {
                    off = format!("{off} + {}", self.val(d));
                }
            }
            if store || atomic.is_some() {
                let View::RawRw { handle, shift } = &view else {
                    return no(format!("{at:#x}: {name} through a view the lifter does not write"));
                };
                let place = format!("shifted(({off}), {shift})");
                let mut vals = Vec::new();
                for k in 0..if atomic == Some("cmpswap") { 2u8 } else { n as u8 } {
                    let v = inst.read(Reg::V(dreg + k)).ok_or(Refused(format!("{at:#x}: {name}: its data")))?;
                    vals.push(self.val(v));
                }
                if store {
                    self.line(&match n {
                        1 => format!("{handle}.Store({place}, {});", vals[0]),
                        _ => format!("{handle}.Store{n}({place}, uint{n}({}));", vals.join(", ")),
                    });
                    Vec::new()
                } else {
                    let t = self.temp();
                    let v = &vals[0];
                    let (ty, call) = match atomic.unwrap_or_default() {
                        "add" => ("uint", format!("InterlockedAdd({place}, {v}, t{t})")),
                        "and" => ("uint", format!("InterlockedAnd({place}, {v}, t{t})")),
                        "or" => ("uint", format!("InterlockedOr({place}, {v}, t{t})")),
                        "xor" => ("uint", format!("InterlockedXor({place}, {v}, t{t})")),
                        "umin" => ("uint", format!("InterlockedMin({place}, {v}, t{t})")),
                        "umax" => ("uint", format!("InterlockedMax({place}, {v}, t{t})")),
                        "smin" => ("int", format!("InterlockedMin({place}, asint({v}), t{t})")),
                        "smax" => ("int", format!("InterlockedMax({place}, asint({v}), t{t})")),
                        "swap" => ("uint", format!("InterlockedExchange({place}, {v}, t{t})")),
                        // (the value to compare with second, the one to write first)
                        _ => ("uint", format!("InterlockedCompareExchange({place}, {}, {v}, t{t})", vals[1])),
                    };
                    self.line(&format!("{ty} t{t};"));
                    self.line(&format!("{handle}.{call};"));
                    vec![if ty == "int" { format!("asuint(t{t})") } else { format!("t{t}") }]
                }
            } else {
            let words = self.load(&view, &format!("({off})"), None, fmt.map_or(n, |f| f.2), at as u32)?;
            match fmt {
                Some((bits, numeric, _)) => self.channels(&words, bits, numeric, n, at as u32)?,
                None => words,
            }
            }
        };
        for (k, (w, _)) in outs.iter().enumerate() {
            if self.need.contains(w) {
                let name = self.val(*w);
                self.line(&format!("{name} = {};", words[k]));
            }
        }
        if guard.is_some() {
            self.depth -= 1;
            self.line("} else {");
            self.depth += 1;
            for (w, old) in &outs {
                if self.need.contains(w) {
                    let Some(o) = old else {
                        return no(format!("{at:#x}: {name}: a guarded load with no old value"));
                    };
                    let (a, b) = (self.val(*w), self.val(*o));
                    self.line(&format!("{a} = {b};"));
                }
            }
            self.depth -= 1;
            self.line("}");
        }
        Ok(())
    }

    /// The channels of a typed-format element from its dwords (`lower.rs` `format_load`):
    /// fields from the lowest bits up; normalized codes as the float nearest their quotient
    /// (`norm<w>`, as `norm_quotient`), the ends exactly ±1.0; channels past the format's
    /// 0, 0, 0, 1.
    fn channels(&mut self, words: &[String], bits: &[u32], numeric: crate::emit::lower::Numeric, n: u32, at: u32) -> R<Vec<String>> {
        use crate::emit::lower::Numeric::*;
        let mut out = Vec::new();
        let mut place = 0u32;
        for &w in bits {
            let word = &words[(place / 32) as usize];
            let field = if w == 32 { word.clone() } else { format!("(({word} >> {}u) & {:#x}u)", place % 32, (1u64 << w) - 1) };
            place += w;
            let signed = if w == 32 { format!("int({field})") } else { format!("(int({field} << {}u) >> {})", 32 - w, 32 - w) };
            let x = match numeric {
                Unorm => {
                    if w > 16 || matches!(w, 11 | 12) {
                        return no(format!("{at:#x}: a normalized channel of {w} bits"));
                    }
                    self.norms.insert(w);
                    let top = (1u32 << w) - 1;
                    format!("({field} == {top:#x}u ? 0x3f800000u : norm{w}({field}))")
                }
                Snorm => {
                    if w > 17 || matches!(w - 1, 11 | 12) {
                        return no(format!("{at:#x}: a normalized channel of {w} bits"));
                    }
                    self.norms.insert(w - 1);
                    let top = (1u32 << (w - 1)) - 1;
                    let t = self.temp();
                    self.line(&format!("int s{t} = {signed};"));
                    format!(
                        "(s{t} <= -{top} ? 0xbf800000u : (s{t} >= {top} ? 0x3f800000u : (norm{}(uint(s{t} < 0 ? -s{t} : s{t})) | (s{t} < 0 ? 0x80000000u : 0u))))",
                        w - 1
                    )
                }
                Uscaled => format!("asuint(float({field}))"),
                Sscaled => format!("asuint(float({signed}))"),
                Uint => field,
                Sint => format!("uint({signed})"),
                Float if w == 32 => field,
                Float => {
                    let sh = if w == 16 { 0 } else { 15 - w };
                    format!("asuint(f16tof32({field} << {sh}u))")
                }
            };
            out.push(x);
        }
        let one = if matches!(numeric, Uint | Sint) { "1u" } else { "0x3f800000u" };
        for k in out.len() as u32..n {
            out.push(if k == 3 { one.to_owned() } else { "0u".to_owned() });
        }
        out.truncate(n as usize);
        Ok(out)
    }

    /// A global load (`lower.rs` `flat`): from the root view of the address the tracker found,
    /// at its offset (constant and computed); a byte or a half from its dword, taken not to cross
    /// one, as the translation takes it. Refused: the program's constant table and raw addresses.
    fn flat(&mut self, s: Site) -> R<()> {
        let inst = self.inst(s);
        let name = inst.name();
        let at = inst.machine.offset;
        let Fields::Flat { dst, lds, .. } = &inst.fields else { unreachable!() };
        if *lds {
            return no(format!("{at:#x}: {name} into LDS"));
        }
        let (n, sub) = match name.strip_prefix("global_load_") {
            Some("dword") => (1u32, None),
            Some("dwordx2") => (2, None),
            Some("dwordx3") => (3, None),
            Some("dwordx4") => (4, None),
            Some("ubyte") => (1, Some((8u32, false))),
            Some("sbyte") => (1, Some((8, true))),
            Some("ushort") => (1, Some((16, false))),
            Some("sshort") => (1, Some((16, true))),
            _ => return no(format!("{at:#x}: {name}")),
        };
        let a = self.scalar.get(&s).copied().ok_or(Refused(format!("{at:#x}: an untracked global address")))?;
        if a.param == MEMORY {
            return no(format!("{at:#x}: {name} by raw address (the directory of title memory)"));
        }
        let Some(Operand::Vector { reg: dreg, .. }) = *dst else {
            return no(format!("{at:#x}: a global load result"));
        };
        let view = if a.param == CODE { View::Code } else { self.root_view(a.param, at)? };
        let (off, fixed) = match a.dynamic {
            Some(d) => (format!("({} + {})", hex(a.offset), self.val(d)), None),
            None => (format!("({})", hex(a.offset)), Some(a.offset)),
        };
        let guard = match self.guard_of(s) {
            Some(g) => Some(self.boolean(g)?),
            None => None,
        };
        let outs: Vec<(Value, Option<Value>)> = (0..n as u8)
            .map(|k| inst.write(Reg::V(dreg + k)).map(|w| (w, inst.read(Reg::V(dreg + k)))))
            .collect::<Option<Vec<_>>>()
            .ok_or(Refused(format!("{at:#x}: {name}: its results")))?;
        if let Some(g) = &guard {
            self.line(&format!("if ({g}) {{"));
            self.depth += 1;
        }
        let words: Vec<String> = match sub {
            None => self.load(&view, &off, fixed, n, at as u32)?,
            Some((width, signed)) => {
                let word = self.load(&view, &format!("({off} & ~3u)"), fixed.map(|c| c & !3), 1, at as u32)?;
                let left = 32 - width;
                let x = format!("(({} >> (({off} & 3u) << 3u)) << {left}u)", word[0]);
                vec![if signed { format!("uint(int({x}) >> {left})") } else { format!("({x} >> {left}u)") }]
            }
        };
        for (k, (w, _)) in outs.iter().enumerate() {
            if self.need.contains(w) {
                let name = self.val(*w);
                self.line(&format!("{name} = {};", words[k]));
            }
        }
        if guard.is_some() {
            self.depth -= 1;
            self.line("} else {");
            self.depth += 1;
            for (w, old) in &outs {
                if self.need.contains(w) {
                    let Some(o) = old else {
                        return no(format!("{at:#x}: {name}: a guarded load with no old value"));
                    };
                    let (a, b) = (self.val(*w), self.val(*o));
                    self.line(&format!("{a} = {b};"));
                }
            }
            self.depth -= 1;
            self.line("}");
        }
        Ok(())
    }

    /// The sampler an access at `s` reads, as an HLSL expression.
    fn sampler(&mut self, s: Site) -> R<String> {
        let at = self.inst(s).machine.offset;
        // (a comparison sample: the translation's comparison sampler, `lower.rs` 0x8000)
        let cmp = self.inst(s).name().starts_with("image_sample_c");
        match self.samplers.get(&s).cloned() {
            Some(Source::Constant(words)) => {
                let [w0, w1, w2, w3, ..] = words[..] else {
                    return no(format!("{at:#x}: an immediate sampler of {} words", words.len()));
                };
                // (`lower.rs` `point_rounds`: the translation rounds such a sampler's coordinates
                // for a sample (not a gather) of a program `by_hash` lists; the lifter does not)
                let sample = self.inst(s).name().starts_with("image_sample");
                if sample && self.rounded_points && w0 & (1 << 27) == 0 && w2 >> 20 & 0xF == 0 && w2 >> 26 & 3 <= 1 {
                    return no(format!("{at:#x}: an immediate point sampler the translation rounds"));
                }
                let Some(k) = self.shader.samplers.iter().position(|s| *s == [w0, w1, w2, w3]) else {
                    return no(format!("{at:#x}: an immediate sampler the translation does not declare"));
                };
                let (mine, other) = if cmp { (&mut self.static_cmp_samplers, &self.static_samplers) } else { (&mut self.static_samplers, &self.static_cmp_samplers) };
                if other.contains(&k) {
                    return no(format!("{at:#x}: a static sampler read with and without a comparison"));
                }
                mine.insert(k);
                // (not `s<k>`: a view's shift has that name)
                Ok(format!("smp{k}"))
            }
            Some(Source::Loaded { load, first }) => {
                let Some(a) = self.scalar.get(&load).copied() else {
                    return no(format!("{at:#x}: an untracked sampler load"));
                };
                let rp = self.native.layout[a.param];
                if !matches!(rp.root, RootType::Table | RootType::SamplerHeap) {
                    return no(format!("{at:#x}: a sampler loaded through {:?}", rp.root));
                }
                let li = self.inst(load);
                let Fields::Smem { base, offset, soffset, .. } = &li.fields else {
                    return no(format!("{at:#x}: a sampler load"));
                };
                let Operand::Scalar { code, .. } = *base else {
                    return no(format!("{at:#x}: a sampler load"));
                };
                let base_v = li.read(Reg::S(code)).ok_or(Refused(format!("{at:#x}: a sampler load")))?;
                let mut uniform = self.uni.contains(&base_v);
                let mut addr = format!("{} + {}", self.val(base_v), hex((*offset as u32).wrapping_add(4 * u32::from(first))));
                if let Operand::Scalar { code, .. } = *soffset
                    && code != NULL
                {
                    let so = li.read(Reg::S(code)).ok_or(Refused(format!("{at:#x}: a sampler load")))?;
                    uniform &= self.uni.contains(&so);
                    addr = format!("{addr} + {}", self.val(so));
                }
                // (a sampler table keeps the title's order: descriptor at byte o is index o / 16)
                let key = format!("Sampler{}|{addr}", if cmp { "Cmp" } else { "" });
                if let Some(View::Typed { handle }) = self.views.get(&key) {
                    return Ok(handle.clone());
                }
                let k = self.temp();
                let ty = if cmp { "SamplerComparisonState" } else { "SamplerState" };
                let line = format!("{ty} q{k} = SamplerDescriptorHeap[{}];", index(&format!("({addr}) >> 4u"), uniform));
                if self.at_entry(&addr) {
                    self.pre.push_str(&format!("    {line}\n"));
                    self.views.insert(key, View::Typed { handle: format!("q{k}") });
                } else {
                    self.line(&line);
                }
                Ok(format!("q{k}"))
            }
            Some(other) => desc::sampler(self, &other, at, cmp),
            None => no(format!("{at:#x}: an untracked sampler")),
        }
    }

    /// `image_sample_lz` and `image_sample_l` of a 1-D, 2-D, 3-D or 1-D array view, 32-bit
    /// coordinates: `SampleLevel` at level 0 or the given one, as the translation reads them in a
    /// mesh program (`lower.rs` `image`, opcode 62).
    fn image(&mut self, s: Site) -> R<()> {
        let inst = self.inst(s);
        let name = inst.name();
        let at = inst.machine.offset;
        if matches!(name, "image_load" | "image_load_mip" | "image_store") {
            return self.texel(s);
        }
        if name.starts_with("image_bvh") {
            return rays::node_test(self, s);
        }
        let Fields::Image { data, addr, dmask, dim, unorm, a16, d16, tfe, lwe, .. } = &inst.fields else { unreachable!() };
        if *tfe || *lwe || *a16 || *d16 || *unorm {
            return no(format!("{at:#x}: {name} with tfe, lwe, 16-bit values or texel coordinates"));
        }
        let (level, gather, cmp) = match name {
            "image_sample_lz" => (false, false, false),
            "image_sample_l" => (true, false, false),
            "image_gather4_lz" => (false, true, false),
            // (`lower.rs` opcode 65, `SampleCmpLevelZero`: the reference value first, then the
            // coordinates)
            "image_sample_c_lz" => (false, false, true),
            _ => return no(format!("{at:#x}: {name}")),
        };
        let (ty, coords) = match (dim, gather) {
            (0, false) => ("Texture1D<float4>", 1usize),
            (1, _) => ("Texture2D<float4>", 2),
            (2, false) => ("Texture3D<float4>", 3),
            (4, false) => ("Texture1DArray<float4>", 2),
            // (`lower.rs` `array_kind`: a 2-D array, the slice a float the host's sampler rounds; a
            // cube array only for the sample `by_hash` names, a lowering of its own the lifter
            // refuses before)
            (5, _) => ("Texture2DArray<float4>", 3),
            _ => return no(format!("{at:#x}: {name} of dimension {dim} (cubes and sampled 2-D arrays not yet)")),
        };
        let dmask = if *dmask == 0 { 1 } else { *dmask };
        if gather && dmask.count_ones() != 1 {
            return no(format!("{at:#x}: a gather of several channels"));
        }
        if cmp && dmask != 1 {
            return no(format!("{at:#x}: a comparison sample of a channel other than the first"));
        }
        // (`lower.rs` `LARP_GATHER_BITS`: a gather through a clamped sampler whose texels the
        // program takes as integers gives a load's bits where the host's gather flushed a denormal
        // or quieted a NaN, `gathered_bits`)
        let bits = gather
            && matches!(dim, 1 | 5)
            && matches!(self.samplers.get(&s), Some(Source::Constant(w)) if w.first().is_some_and(|w| w & 0x3F == 0x12))
            && crate::emit::ports::gather_bits_raw()
            && (!crate::emit::ports::scope_active() || crate::emit::ports::scope_admits(self.hash, Some(self.native.stage)))
            && crate::emit::lower::gather_read_as_bits_in(self.p, &self.readers, inst);
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        let Operand::Vector { reg: dreg, .. } = *data else {
            return no(format!("{at:#x}: an image result"));
        };
        let first = usize::from(cmp);
        let reference = if cmp {
            let r = *regs.first().ok_or(Refused(format!("{at:#x}: an image address")))?;
            let v = inst.read(Reg::V(r)).ok_or(Refused(format!("{at:#x}: an image address")))?;
            Some(format!("asfloat({})", self.val(v)))
        } else {
            None
        };
        let mut cs = Vec::new();
        for k in first..first + coords + usize::from(level) {
            let r = *regs.get(k).ok_or(Refused(format!("{at:#x}: an image address")))?;
            let v = inst.read(Reg::V(r)).ok_or(Refused(format!("{at:#x}: an image address")))?;
            cs.push(format!("asfloat({})", self.val(v)));
        }
        let lod = if level { cs.pop().unwrap_or_default() } else { "0.0f".into() };
        let coord = if coords == 1 { cs[0].clone() } else { format!("float{coords}({})", cs.join(", ")) };
        self.typed_ty = ty;
        let view = self.view(s, true);
        self.typed_ty = "Buffer<float4>";
        let View::Typed { handle } = view? else {
            return no(format!("{at:#x}: an image through a raw view"));
        };
        let smp = self.sampler(s)?;
        let guard = match self.guard_of(s) {
            Some(g) => Some(self.boolean(g)?),
            None => None,
        };
        let chans: Vec<u8> = if gather { vec![0, 1, 2, 3] } else { (0..4u8).filter(|c| dmask >> c & 1 != 0).collect() };
        let mut outs = Vec::new();
        for k in 0..chans.len() as u8 {
            let w = inst.write(Reg::V(dreg + k)).ok_or(Refused(format!("{at:#x}: {name}: its results")))?;
            outs.push((w, inst.read(Reg::V(dreg + k))));
        }
        if let Some(g) = &guard {
            self.line(&format!("if ({g}) {{"));
            self.depth += 1;
        }
        let t = self.temp();
        if gather {
            let ch = dmask.trailing_zeros() as usize;
            let f = ["GatherRed", "GatherGreen", "GatherBlue", "GatherAlpha"][ch];
            self.line(&format!("float4 t{t} = {handle}.{f}({smp}, {coord});"));
            if bits {
                // the gather's texels (u0,v1) (u1,v1) (u1,v0) (u0,v0) at level 0, the coordinates
                // taken to the sampler's 1/256 of a texel and held at the edge
                let array = *dim == 5;
                self.line(&format!("uint w{t}, h{t}, e{t} = 1u, n{t};"));
                if array {
                    self.line(&format!("{handle}.GetDimensions(0u, w{t}, h{t}, e{t}, n{t});"));
                } else {
                    self.line(&format!("{handle}.GetDimensions(0u, w{t}, h{t}, n{t});"));
                }
                for (k, (c, d)) in [(&cs[0], "w"), (&cs[1], "h")].into_iter().enumerate() {
                    self.line(&format!("precise float s{k}_{t} = {c} * float({d}{t}) - asfloat({:#x}u);", (0.5f32 - 1.0 / 512.0).to_bits()));
                    self.line(&format!("precise float f{k}_{t} = floor(s{k}_{t}) + 0.0f;"));
                    self.line(&format!("precise float g{k}_{t} = f{k}_{t} + 1.0f;"));
                    self.line(&format!("precise float m{k}_{t} = float({d}{t}) - 1.0f;"));
                    self.line(&format!("int lo{k}_{t} = int(min(max(f{k}_{t}, 0.0f), m{k}_{t}));"));
                    self.line(&format!("int hi{k}_{t} = int(min(max(g{k}_{t}, 0.0f), m{k}_{t}));"));
                }
                let z = if array {
                    self.line(&format!("precise float zl{t} = float(e{t}) - 1.0f;"));
                    self.line(&format!("int z{t} = int(min(max(round({}), 0.0f), zl{t}));", cs[2]));
                    format!(", z{t}")
                } else {
                    String::new()
                };
                let c = ["x", "y", "z", "w"][ch];
                self.line(&format!("uint4 u{t} = asuint(t{t});"));
                let texels = [("lo0", "hi1"), ("hi0", "hi1"), ("hi0", "lo1"), ("lo0", "lo1")];
                for (k, (x, y)) in texels.into_iter().enumerate() {
                    let q = ["x", "y", "z", "w"][k];
                    let n = if array { 4 } else { 3 };
                    self.line(&format!("uint b{k}_{t} = asuint({handle}.Load(int{n}({x}_{t}, {y}_{t}{z}, 0)).{c});"));
                    self.line(&format!("uint a{k}_{t} = u{t}.{q} & 0x7fffffffu, c{k}_{t} = b{k}_{t} & 0x7fffffffu;"));
                    self.line(&format!(
                        "u{t}.{q} = (a{k}_{t} == 0u && c{k}_{t} < 0x800000u) || (0x7f800000u < a{k}_{t} && 0x7f800000u < c{k}_{t}) ? b{k}_{t} : u{t}.{q};"
                    ));
                }
            }
        } else if let Some(r) = &reference {
            self.line(&format!("float4 t{t} = {handle}.SampleCmpLevelZero({smp}, {coord}, {r}).xxxx;"));
        } else {
            self.line(&format!("float4 t{t} = {handle}.SampleLevel({smp}, {coord}, {lod});"));
        }
        for (k, (w, _)) in outs.iter().enumerate() {
            if self.need.contains(w) {
                let n = self.val(*w);
                let q = ["x", "y", "z", "w"][chans[k] as usize];
                self.line(&if bits { format!("{n} = u{t}.{q};") } else { format!("{n} = asuint(t{t}.{q});") });
            }
        }
        if guard.is_some() {
            self.depth -= 1;
            self.line("} else {");
            self.depth += 1;
            for (w, old) in &outs {
                if self.need.contains(w) {
                    let Some(o) = old else {
                        return no(format!("{at:#x}: {name}: a guarded read with no old value"));
                    };
                    let (a, b) = (self.val(*w), self.val(*o));
                    self.line(&format!("{a} = {b};"));
                }
            }
            self.depth -= 1;
            self.line("}");
        }
        Ok(())
    }

    /// `buffer_store_format_xyzw` (compute), as the translation has it (`lower.rs` `buffer`, a
    /// typed store): all four channels as floats, at the element of the index (0 without one),
    /// through an `RWBuffer<float4>` of the view's slot (the console converts by the view's
    /// format, the host too). No offset: the translation takes none (an immediate or address
    /// offset is refused there; a scalar one it drops, refused here).
    fn buffer_store(&mut self, s: Site) -> R<()> {
        let inst = self.inst(s);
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
            self.val(v)
        } else {
            "0u".into()
        };
        let Some(Operand::Vector { reg: dreg, .. }) = *data else {
            return no(format!("{at:#x}: {name}: its data"));
        };
        let mut vals = Vec::new();
        for k in 0..4u8 {
            let v = inst.read(Reg::V(dreg + k)).ok_or(Refused(format!("{at:#x}: {name}: its data")))?;
            vals.push(format!("asfloat({})", self.val(v)));
        }
        self.typed_ty = "RWBuffer<float4>";
        let view = self.view(s, true);
        self.typed_ty = "Buffer<float4>";
        let View::Typed { handle } = view? else {
            return no(format!("{at:#x}: a typed store through a raw view"));
        };
        let guard = match self.guard_of(s) {
            Some(g) => Some(self.boolean(g)?),
            None => None,
        };
        let line = format!("{handle}[{index}] = float4({});", vals.join(", "));
        match guard {
            Some(g) => self.line(&format!("if ({g}) {line}")),
            None => self.line(&line),
        }
        Ok(())
    }

    /// `image_load`, `image_load_mip` and `image_store` (compute), as the translation has them
    /// (`lower.rs` `image`, opcodes 66 and 67): texel coordinates at the level given (0 for
    /// `image_load`); a view the program stores to, or the layout names writable, through an
    /// `RW` type of no levels; a load the program takes as integers alone
    /// (`image_load_read_as_int`) through a `uint4` view, else `float4`; a store of all four
    /// channels as floats (the console converts by the view's format, the host too).
    fn texel(&mut self, s: Site) -> R<()> {
        let inst = self.inst(s);
        let name = inst.name();
        let at = inst.machine.offset;
        let Fields::Image { data, addr, dmask, dim, a16, d16, tfe, lwe, .. } = &inst.fields else { unreachable!() };
        if *tfe || *lwe || *a16 || *d16 {
            return no(format!("{at:#x}: {name} with tfe, lwe or 16-bit values"));
        }
        let store = name == "image_store";
        let (shape, coords) = match dim {
            0 => (0, 1usize),
            1 => (1, 2),
            2 => (2, 3),
            4 => (3, 2),
            5 => (4, 3),
            _ => return no(format!("{at:#x}: {name} of dimension {dim}")),
        };
        if store && *dmask != 0xF {
            return no(format!("{at:#x}: an image store of some channels"));
        }
        let dmask = if *dmask == 0 { 1 } else { *dmask };
        let Some(src) = self.descs.get(&s).cloned() else {
            return no(format!("{at:#x}: an untracked descriptor"));
        };
        let uav = store || self.used_kind_of(&src).is_some_and(|u| u.kind == ResourceType::Uav);
        let int = !store && crate::emit::lower::image_load_read_as_int_in(self.p, &self.readers, inst);
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        let mip = name == "image_load_mip";
        if uav && mip {
            return no(format!("{at:#x}: {name} of a writable view"));
        }
        let mut cs = Vec::new();
        for k in 0..coords + usize::from(mip) {
            let r = *regs.get(k).ok_or(Refused(format!("{at:#x}: an image address")))?;
            let v = inst.read(Reg::V(r)).ok_or(Refused(format!("{at:#x}: an image address")))?;
            cs.push(self.val(v));
        }
        let level = if mip { cs.pop().unwrap_or_default() } else { "0u".into() };
        self.typed_ty = TEXEL_TYPES[usize::from(uav) * 2 + usize::from(int)][shape];
        let view = self.view(s, true);
        self.typed_ty = "Buffer<float4>";
        let View::Typed { handle } = view? else {
            return no(format!("{at:#x}: an image through a raw view"));
        };
        let place = if uav {
            let c = if coords == 1 { cs[0].clone() } else { format!("uint{coords}({})", cs.join(", ")) };
            format!("{handle}[{c}]")
        } else {
            let n = coords + 1;
            let c: Vec<String> = cs.iter().chain([&level]).map(|x| format!("int({x})")).collect();
            format!("{handle}.Load(int{n}({}))", c.join(", "))
        };
        let guard = match self.guard_of(s) {
            Some(g) => Some(self.boolean(g)?),
            None => None,
        };
        let Operand::Vector { reg: dreg, .. } = *data else {
            return no(format!("{at:#x}: {name}: its data"));
        };
        if store {
            let mut vals = Vec::new();
            for k in 0..4u8 {
                let v = inst.read(Reg::V(dreg + k)).ok_or(Refused(format!("{at:#x}: {name}: its data")))?;
                vals.push(format!("asfloat({})", self.val(v)));
            }
            let line = format!("{place} = float4({});", vals.join(", "));
            match guard {
                Some(g) => self.line(&format!("if ({g}) {line}")),
                None => self.line(&line),
            }
            return Ok(());
        }
        let chans: Vec<u8> = (0..4u8).filter(|c| dmask >> c & 1 != 0).collect();
        let mut outs = Vec::new();
        for k in 0..chans.len() as u8 {
            let w = inst.write(Reg::V(dreg + k)).ok_or(Refused(format!("{at:#x}: {name}: its results")))?;
            outs.push((w, inst.read(Reg::V(dreg + k))));
        }
        if let Some(g) = &guard {
            self.line(&format!("if ({g}) {{"));
            self.depth += 1;
        }
        let t = self.temp();
        self.line(&format!("{} t{t} = {place};", if int { "uint4" } else { "float4" }));
        for (k, (w, _)) in outs.iter().enumerate() {
            if self.need.contains(w) {
                let n = self.val(*w);
                let q = ["x", "y", "z", "w"][chans[k] as usize];
                self.line(&if int { format!("{n} = t{t}.{q};") } else { format!("{n} = asuint(t{t}.{q});") });
            }
        }
        if guard.is_some() {
            self.depth -= 1;
            self.line("} else {");
            self.depth += 1;
            for (w, old) in &outs {
                if self.need.contains(w) {
                    let Some(o) = old else {
                        return no(format!("{at:#x}: {name}: a guarded read with no old value"));
                    };
                    let (a, b) = (self.val(*w), self.val(*o));
                    self.line(&format!("{a} = {b};"));
                }
            }
            self.depth -= 1;
            self.line("}");
        }
        Ok(())
    }

    /// The layout's entry for the view `src` names (`lower.rs` `used_kind`).
    fn used_kind_of(&self, src: &Source) -> Option<UsedResource> {
        match src {
            Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } => self.used_kind_of(args.first()?),
            Source::LanePhi { args, .. } => args.iter().flatten().find_map(|a| self.used_kind_of(a)),
            Source::Built { address, .. } => {
                let rp = self.native.layout.get(address.param)?;
                self.native.used.iter().find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data).copied()
            }
            Source::Loaded { load, first } | Source::Fetched { load, first } => {
                let a = self.scalar.get(load)?;
                let rp = self.native.layout.get(a.param)?;
                if rp.root != RootType::Table {
                    return None;
                }
                self.used_kind(rp.user_data, a.offset / 4 + u32::from(*first))
            }
            _ => None,
        }
    }

    fn export(&mut self, s: Site) -> R<()> {
        if self.m.pixel.is_some() {
            return draw::export(self, s);
        }
        if self.vs.is_some() {
            return vertex::export(self, s);
        }
        let e = self.exports[&s].clone();
        let at = self.inst(s).machine.offset;
        if e.compressed {
            return no(format!("{at:#x}: a compressed export"));
        }
        let guard = match self.guard_of(s) {
            Some(g) => format!("{} && ", self.boolean(g)?),
            None => String::new(),
        };
        let vals: Vec<Option<String>> = e.values.iter().map(|v| v.map(|v| self.val(v))).collect();
        match e.target {
            Target::Position(0) => {
                if vals.iter().all(Option::is_none) {
                    return Ok(());
                }
                if vals.iter().any(Option::is_none) {
                    return no(format!("{at:#x}: a position export of some channels"));
                }
                let limit = if self.m.threads > self.m.max_v { format!(" && _t < {}u", self.m.max_v) } else { String::new() };
                let v: Vec<String> = vals.into_iter().flatten().collect();
                let pos = self.outs.iter().find(|o| o.system == 1).map(|o| o.field.clone()).unwrap_or_default();
                self.line(&format!("if ({guard}_t < _nv{limit}) {{"));
                self.depth += 1;
                self.line(&format!("verts[_t].{pos} = asfloat(uint4({}, {}, {}, {}));", v[0], v[1], v[2], v[3]));
                self.depth -= 1;
                self.line("}");
            }
            Target::Position(n @ 1..=2) => mesh::distances(self, n, &guard, &vals)?,
            Target::Param { usage, row } => {
                // (RECOMP-1 `mesh`: the zeroed first entry's row; a 16-bit row is written there)
                let Some(row) = mesh::param(self, usage, row, &guard, &vals)? else { return Ok(()) };
                let mine: Vec<Out> = self.outs.iter().filter(|o| o.reg == u32::from(row) && o.system == 0).cloned().collect();
                if mine.is_empty() {
                    // (a row the translation does not declare: nothing reads it)
                    return Ok(());
                }
                let limit = if self.m.threads > self.m.max_v { format!(" && _t < {}u", self.m.max_v) } else { String::new() };
                let mut writes = Vec::new();
                for o in &mine {
                    for c in o.first..o.first + o.count {
                        let Some(x) = vals.get(c as usize).cloned().flatten() else { continue };
                        let lhs = if o.count == 1 { format!("verts[_t].{}", o.field) } else { format!("verts[_t].{}.{}", o.field, ["x", "y", "z", "w"][(c - o.first) as usize]) };
                        let rhs = match o.ty {
                            "float" => format!("asfloat({x})"),
                            "int" => format!("int({x})"),
                            _ => x,
                        };
                        writes.push(format!("{lhs} = {rhs};"));
                    }
                }
                if writes.is_empty() {
                    return Ok(());
                }
                self.line(&format!("if ({guard}_t < _nv{limit}) {{"));
                self.depth += 1;
                for w in writes {
                    self.line(&w);
                }
                self.depth -= 1;
                self.line("}");
            }
            Target::Primitive => {
                let Some(x) = vals[0].clone() else {
                    return no(format!("{at:#x}: a primitive export without its corners"));
                };
                if vals[1..].iter().any(Option::is_some) {
                    return no(format!("{at:#x}: a primitive export of more than one dword"));
                }
                let limit = if self.m.threads > self.m.max_p { format!(" && _t < {}u", self.m.max_p) } else { String::new() };
                let mask = hex(corner_mask());
                self.line(&format!("if ({guard}_t < _np{limit}) {{"));
                self.depth += 1;
                let t = self.temp();
                self.line(&format!("uint3 i{t} = uint3({x} & {mask}, ({x} >> 10u) & {mask}, ({x} >> 20u) & {mask});"));
                self.line(&format!("tris[_t] = (int({x}) < 0 || any(i{t} >= _nv)) ? uint3(0u, 0u, 0u) : i{t};"));
                self.depth -= 1;
                self.line("}");
            }
            other => return no(format!("{at:#x}: an export to {other:?}")),
        }
        Ok(())
    }

    // ---- control flow ----

    fn edge(&mut self, from: usize, to: usize) -> R<()> {
        let block = &self.p.blocks[to];
        let Some(k) = block.preds.iter().position(|&q| q == from) else {
            return no(format!("an edge {from} -> {to} not among the predecessors"));
        };
        desc::edge(self, from, to)?;
        for phi in block.phis.clone() {
            let arg = phi.args[k];
            if self.need_mphi.contains(&phi.value) {
                let m = self.st.phi_masks[&phi.value][k];
                let b = self.boolean(m)?;
                let n = format!("m_{}", phi.value.0);
                self.bools.insert(n.clone());
                self.line(&format!("{n} = {b};"));
            } else if self.need_scc.contains(&phi.value) {
                let (n, a) = (format!("c_{}", phi.value.0), format!("c_{}", arg.0));
                self.bools.insert(n.clone());
                self.bools.insert(a.clone());
                self.line(&format!("{n} = {a};"));
            } else if self.need.contains(&phi.value) {
                let (n, a) = (self.val(phi.value), self.val(arg));
                self.line(&format!("{n} = {a};"));
            }
        }
        Ok(())
    }

    fn block(&mut self, b: usize) -> R<()> {
        self.line(&format!("// block {b} @{:#x}", self.p.blocks[b].offset));
        draw::at_block(self, b);
        for i in 0..self.p.blocks[b].insts.len() {
            let s = (b, i);
            let inst = self.inst(s);
            let name = inst.name();
            if self.exports.contains_key(&s) {
                self.export(s)?;
                continue;
            }
            if let Fields::Sopp { imm } = inst.fields
                && name == "s_sendmsg"
            {
                if imm & 0xF == GS_ALLOC_REQ {
                    continue; // the counts: at the end of the block they are set in
                }
                return no(format!("{:#x}: a message other than the allocation ({imm:#x})", inst.machine.offset));
            }
            if name == "s_barrier" {
                // (group memory: every thread there, as the console's waves all arrive)
                if self.lds > 0 {
                    if !self.together.get(b).copied().unwrap_or(false) {
                        wants_every_thread(b);
                        return no(format!("{:#x}: a barrier where not every thread runs", inst.machine.offset));
                    }
                    self.line("GroupMemoryBarrierWithGroupSync();");
                    self.lds_wrote = false;
                    self.lds_read = false;
                }
                continue;
            }
            self.emit_inst(s)?;
        }
        self.vote(b)?;
        if self.alloc.as_ref().is_some_and(|a| a.at == b) {
            let (m0, at) = self.alloc.as_ref().map(|a| (a.m0, a.at)).expect("an allocation");
            match self.remat(m0, at, 0) {
                Ok(m) => {
                    self.line(&format!("uint _m0 = {m};"));
                    self.line(&format!("_nv = min(_m0 & 0xfffu, {}u);", self.m.max_v));
                    self.line(&format!("_np = min((_m0 >> 12u) & 0xfffu, {}u);", self.m.max_p));
                    self.line("SetMeshOutputCounts(_nv, _np);");
                }
                // counts no thread of the group can make (the request is one wave's, of values
                // its first lanes hold): the translation's form, the declared maxima set at the
                // start and every primitive culled first (`lower/mesh.rs` `mesh_prologue`)
                Err(_) => self.maxima = true,
            }
        }
        Ok(())
    }

    /// `v` as an expression at the end of block `at`: its name where its definition dominates
    /// `at`, else (a scalar instruction between `at` and the allocation) the expression again.
    fn remat(&mut self, v: Value, at: usize, depth: usize) -> R<String> {
        if depth > 16 {
            return no("the allocation's counts made too far from where they are set");
        }
        if !self.uni.contains(&v) {
            return no("the allocation's counts differ between the group's threads");
        }
        let def_block = if self.input_reg.contains_key(&v) {
            Some(0)
        } else if let Some(&(b, _)) = self.phi_at.get(&v) {
            Some(b)
        } else {
            self.defs.get(&v).map(|s| s.0)
        };
        let Some(db) = def_block else {
            return no("the allocation's counts have no definition");
        };
        if self.dominates(db, at) {
            return Ok(self.val(v));
        }
        let Some(&s) = self.defs.get(&v) else {
            return no("the allocation's counts joined after the block they are set in");
        };
        let inst = self.inst(s);
        let Fields::Sop { src, imm, .. } = &inst.fields else {
            return no(format!("{:#x}: the allocation's counts made by {}", inst.machine.offset, inst.name()));
        };
        let mut ops = Vec::new();
        for op in src {
            ops.push(match *op {
                Operand::Scalar { code, .. } if code != NULL => {
                    let x = inst.read(Reg::S(code)).ok_or(Refused("the allocation's counts".into()))?;
                    self.remat(x, at, depth + 1)?
                }
                _ => self.src(inst, op, 0)?,
            });
        }
        Ok(match (inst.name(), &ops[..]) {
            ("s_mov_b32", [a]) => a.clone(),
            ("s_movk_i32", []) => hex(imm.map(|i| i as i16 as i32 as u32).unwrap_or(0)),
            ("s_lshl_b32", [a, b]) => format!("({a} << ({b} & 31u))"),
            ("s_lshr_b32", [a, b]) => format!("({a} >> ({b} & 31u))"),
            ("s_or_b32", [a, b]) => format!("({a} | {b})"),
            ("s_and_b32", [a, b]) => format!("({a} & {b})"),
            ("s_add_u32" | "s_add_i32", [a, b]) => format!("({a} + {b})"),
            ("s_bfe_u32", [a, b]) => format!("bfe_s({a}, {b})"),
            ("s_pack_ll_b32_b16", [a, b]) => format!("(({a} & 0xffffu) | ({b} << 16u))"),
            (n, _) => return no(format!("{:#x}: the allocation's counts made by {n}", inst.machine.offset)),
        })
    }

    /// A join the region walk reaches again from another arm (a block two branches share
    /// without one enclosing the other) written again there: the same instructions on the same
    /// names, each way setting its joins by its own edge, as the translation's branch to it
    /// does. Only small blocks with nothing that must happen once (exports, the allocation, a
    /// first-lane read through group memory, a loop's first block).
    fn copyable(&self, b: usize) -> bool {
        let block = &self.p.blocks[b];
        block.insts.len() <= 64
            && !self.loops.contains_key(&b)
            && self.alloc.as_ref().is_none_or(|a| a.at != b)
            && (0..block.insts.len()).all(|i| !self.exports.contains_key(&(b, i)))
            && block.insts.iter().all(|inst| {
                inst.name() != "v_readfirstlane_b32"
                    || inst.writes.iter().any(|w| self.wf_reads.contains(&w.1))
                    || ir::operand_reads(self.p, inst).iter().all(|&r| inst.read(r).is_none_or(|v| self.uni.contains(&v) || matches!(r, Reg::S(_))))
            })
    }

    fn region(&mut self, from: usize, stop: usize) -> R<()> {
        let exit = self.p.blocks.len();
        let mut b = from;
        while b != stop {
            if b == exit {
                return Ok(());
            }
            // (a way into a loop entered from several blocks: the flag, the loop after the branch)
            if self.funnel_open.contains(&b) {
                self.line(&format!("enter{b} = true;"));
                return Ok(());
            }
            if tail::reached(self, b) {
                return Ok(()); // (RECOMP-1: a shared block, written after the branch's arms)
            }
            if let Some(lp) = self.loops.get(&b).cloned()
                && self.entered.insert(b)
            {
                self.a_loop(b, &lp)?;
                if lp.breaks.is_empty() && lp.tails.is_empty() {
                    self.edge(lp.exit, lp.after)?;
                }
                b = lp.after;
                continue;
            }
            if self.emitted[b] && !self.copyable(b) {
                return no(format!("block {b} reached on two ways the lifter cannot nest"));
            }
            self.emitted[b] = true;
            self.block(b)?;
            match self.exits[b] {
                LaneExit::Jump(t) if self.continues.get(&b) == Some(&t) => {
                    self.go_round(b, t, None)?;
                    return Ok(());
                }
                LaneExit::Jump(t) => {
                    self.edge(b, t)?;
                    b = t;
                }
                LaneExit::Branch { taken, not_taken, .. } if taken == not_taken => {
                    self.edge(b, taken)?;
                    b = taken;
                }
                // (a loop's other way back: counted, the first block's joins set, `continue`)
                LaneExit::Branch { when, taken, not_taken } if self.continues.contains_key(&b) => {
                    let h = self.continues[&b];
                    let c = self.boolean(when)?;
                    let (back, on) = if taken == h { (c, not_taken) } else { (format!("!{c}"), taken) };
                    self.go_round(b, h, Some(back))?;
                    self.edge(b, on)?;
                    b = on;
                }
                // (a loop's other way out: the joins after the loop set, then `break`)
                LaneExit::Branch { when, taken, not_taken } if self.breaks.contains_key(&b) => {
                    let after = self.breaks[&b];
                    let out_way = self.tails.get(&b).copied().unwrap_or(after);
                    let c = self.boolean(when)?;
                    let (leave, on) = if taken == out_way { (c, not_taken) } else { (format!("!{c}"), taken) };
                    self.line(&format!("if ({leave}) {{"));
                    self.depth += 1;
                    self.leave(b, after)?;
                    self.line("break;");
                    self.depth -= 1;
                    self.line("}");
                    self.edge(b, on)?;
                    b = on;
                }
                LaneExit::Branch { when, taken, not_taken } => {
                    let j = self.ipdom[b];
                    let funnel = self.funnels.get(&b).copied();
                    if let Some(h) = funnel {
                        self.line(&format!("bool enter{h} = false;"));
                        self.funnel_open.insert(h);
                    }
                    let c = self.boolean(when)?;
                    self.lds_before_branch(b, [taken, not_taken], j);
                    let shared = tail::open(self, b, j, [taken, not_taken]);
                    self.line(&format!("if ({c}) {{"));
                    self.depth += 1;
                    self.edge(b, taken)?;
                    self.region(taken, j)?;
                    self.depth -= 1;
                    self.line("} else {");
                    self.depth += 1;
                    self.edge(b, not_taken)?;
                    self.region(not_taken, j)?;
                    self.depth -= 1;
                    self.line("}");
                    tail::close(self, shared, j)?;
                    if let Some(h) = funnel {
                        // (the loop, where a way in set its flag; its ways out set the joins at `j`)
                        self.funnel_open.remove(&h);
                        let lp = self.loops[&h].clone();
                        if !self.entered.insert(h) {
                            return no(format!("block {h}: a loop entered twice"));
                        }
                        self.line(&format!("if (enter{h}) {{"));
                        self.depth += 1;
                        self.a_loop(h, &lp)?;
                        if lp.breaks.is_empty() && lp.tails.is_empty() {
                            self.edge(lp.exit, lp.after)?;
                        }
                        self.depth -= 1;
                        self.line("}");
                    }
                    b = j;
                }
                LaneExit::End => {
                    if self.m.pixel.is_some() && draw::discards(self, b) {
                        self.line("discard;"); // (a lane leaving without its final export was killed)
                    }
                    if stop != exit {
                        self.line("return;");
                    }
                    return Ok(());
                }
                LaneExit::Indirect => return no(format!("block {b}: an indirect jump")),
            }
        }
        Ok(())
    }

    /// The loop first at `b` (entered: its joins' first values set by the edge before): its
    /// blocks to the one that leaves, that one's branch (counted as the translation counts, to
    /// its limit: [`Loop::counted`]), the blocks on to the last; going round, the first block's
    /// joins take their values from the back edge all at once (through temporaries: a join's
    /// value may be another join's).
    /// The way out of a loop from `x` to `after`: through `x`'s tail if it has one.
    fn leave(&mut self, x: usize, after: usize) -> R<()> {
        match self.tails.get(&x).copied() {
            Some(t) => {
                if self.emitted[t] {
                    return no(format!("block {t} reached on two ways the lifter cannot nest"));
                }
                self.edge(x, t)?;
                self.emitted[t] = true;
                self.block(t)?;
                self.edge(t, after)
            }
            None => self.edge(x, after),
        }
    }

    /// Group memory touched before a branch out of a block every thread runs, and touched again
    /// inside it where not every thread runs (a read after a write, a write after either): the
    /// console's wave runs every lane's access before the next and its compiler leaves the barrier
    /// out, but a group of more threads than the card's wave is several waves there (5741294c: 64
    /// threads' `InterlockedMax` on `_lds[0]`, then thread 0 reads it inside `if`, which the card's
    /// second wave of 32 had not reached). [`Self::ds`] cannot put a barrier where not every thread
    /// runs, so it stands here, before the branch.
    fn lds_before_branch(&mut self, b: usize, ways: [usize; 2], stop: usize) {
        if !(self.lds_wrote || self.lds_read) || self.m.threads <= 1 || !self.together.get(b).copied().unwrap_or(false) {
            return;
        }
        let mut seen = vec![false; self.p.blocks.len()];
        let mut todo: Vec<usize> = ways.into_iter().filter(|&x| x != stop).collect();
        let mut meets = false;
        while let Some(x) = todo.pop() {
            if x >= seen.len() || std::mem::replace(&mut seen[x], true) {
                continue;
            }
            if !self.together.get(x).copied().unwrap_or(false) {
                for i in &self.p.blocks[x].insts {
                    if matches!(i.fields, Fields::Ds { .. }) && (self.lds_wrote || !i.name().starts_with("ds_read")) {
                        meets = true;
                    }
                }
            }
            match self.exits[x] {
                LaneExit::Jump(t) => todo.push(t),
                LaneExit::Branch { taken, not_taken, .. } => todo.extend([taken, not_taken]),
                _ => {}
            }
            todo.retain(|&t| t != stop);
        }
        if meets {
            self.line("GroupMemoryBarrierWithGroupSync();");
            self.lds_wrote = false;
            self.lds_read = false;
        }
    }

    fn a_loop(&mut self, b: usize, lp: &Loop) -> R<()> {
        let LaneExit::Branch { when, .. } = self.exits[lp.exit] else {
            return no(format!("block {}: a loop left by a block without a branch", lp.exit));
        };
        // (group memory in the loop: what a round writes the next one may read, before any barrier)
        if lp.body.iter().any(|&x| self.p.blocks[x].insts.iter().any(|i| matches!(i.fields, Fields::Ds { .. }))) {
            self.lds_wrote = true;
            self.lds_read = true;
        }
        let rounds = format!("i{b}");
        if lp.counted {
            self.line(&format!("uint {rounds} = 0u;"));
        }
        self.line("[loop] for (;;) {");
        self.depth += 1;
        if lp.exit != b {
            self.region(b, lp.exit)?;
        }
        if self.emitted[lp.exit] {
            return no(format!("block {} reached on two ways the lifter cannot nest", lp.exit));
        }
        self.emitted[lp.exit] = true;
        self.block(lp.exit)?;
        let c = self.boolean(when)?;
        let stay = if lp.stay_on_taken { c } else { format!("!{c}") };
        let leave = if lp.counted && !lp.aborts {
            format!("!({stay} && {rounds} + 1u < {}u)", self.count_limit())
        } else {
            format!("!({stay})")
        };
        self.line(&format!("if ({leave}) {{"));
        if !lp.breaks.is_empty() || !lp.tails.is_empty() {
            // (with breaks or tails the joins after the loop are set where each way leaves)
            self.depth += 1;
            self.leave(lp.exit, lp.after)?;
            self.depth -= 1;
        }
        self.line("    break;");
        self.line("}");
        if lp.exit != lp.latch {
            self.edge(lp.exit, lp.stay)?;
            self.region(lp.stay, lp.latch)?;
            if self.emitted[lp.latch] {
                return no(format!("block {} reached on two ways the lifter cannot nest", lp.latch));
            }
            self.emitted[lp.latch] = true;
            self.block(lp.latch)?;
            if lp.aborts {
                self.line(&format!("if ({rounds} + 1u >= {}u) return;", self.count_limit()));
                self.line(&format!("{rounds} = {rounds} + 1u;"));
            }
        }
        // (the round counted at the end, where every way round passes: `go_round` counts its own)
        if lp.counted && !lp.aborts {
            self.line(&format!("{rounds} = {rounds} + 1u;"));
        }
        self.back_sets(b, lp.latch)?;
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// The rounds after which the translation leaves a counted loop of this program: a pixel
    /// program's (`lift_draw.rs`), else [`iteration_limit`].
    fn count_limit(&self) -> u32 {
        if self.m.pixel.is_some() { draw::iteration_limit() } else { iteration_limit(self.m.compute.is_some()) }
    }

    /// Another way back to loop head `h`, from `x` ([`Loop::continues`]), as the translation
    /// counts each back edge (`lower.rs` `count_iteration`): a branch (`when`: going back) goes
    /// back only below the limit, on through its other way at it; a jump past the limit ends
    /// the program (`abort_block`). Then the head's joins from `x`, `continue`.
    fn go_round(&mut self, x: usize, h: usize, when: Option<String>) -> R<()> {
        let counted = self.loops.get(&h).is_some_and(|lp| lp.counted);
        let rounds = format!("i{h}");
        let limit = self.count_limit();
        let branch = when.is_some();
        match when {
            Some(c) => {
                let c = if counted { format!("({c}) && {rounds} + 1u < {limit}u") } else { c };
                self.line(&format!("if ({c}) {{"));
                self.depth += 1;
            }
            None if counted => self.line(&format!("if ({rounds} + 1u >= {limit}u) return;")),
            None => {}
        }
        if counted {
            self.line(&format!("{rounds} = {rounds} + 1u;"));
        }
        self.back_sets(h, x)?;
        self.line("continue;");
        if branch {
            self.depth -= 1;
            self.line("}");
        }
        Ok(())
    }

    /// Loop head `b`'s joins take their values from the way back from `from` all at once
    /// (through temporaries: a join's value may be another join's).
    fn back_sets(&mut self, b: usize, from: usize) -> R<()> {
        let block = &self.p.blocks[b];
        let Some(k) = block.preds.iter().position(|&q| q == from) else {
            return no(format!("block {b}: a loop without its back edge from {from}"));
        };
        desc::edge(self, from, b)?;
        let mut sets = Vec::new();
        for phi in block.phis.clone() {
            let arg = phi.args[k];
            let (ty, name, value) = if self.need_mphi.contains(&phi.value) {
                let m = self.st.phi_masks[&phi.value][k];
                let n = format!("m_{}", phi.value.0);
                self.bools.insert(n.clone());
                ("bool", n, self.boolean(m)?)
            } else if self.need_scc.contains(&phi.value) {
                let (n, a) = (format!("c_{}", phi.value.0), format!("c_{}", arg.0));
                self.bools.insert(n.clone());
                self.bools.insert(a.clone());
                ("bool", n, a)
            } else if self.need.contains(&phi.value) {
                ("uint", self.val(phi.value), self.val(arg))
            } else {
                continue;
            };
            if name == value {
                continue;
            }
            let t = self.temp();
            self.line(&format!("{ty} t{t} = {value};"));
            sets.push(format!("{name} = t{t};"));
        }
        for set in sets {
            self.line(&set);
        }
        Ok(())
    }

    fn file(&mut self, inputs: &str) -> String {
        let mut f = String::new();
        let rows = self.ud_dwords.max(self.shader.user_data_dwords()).div_ceil(4).max(1);
        let _ = writeln!(f, "// Lifted by AUTOREWRITE-2 (crates/larp-shader/src/emit/buffer_tests/gpu/lift.rs) from the");
        let _ = writeln!(f, "// console program's SSA; not by hand. Bindings: the translation's lists interface.");
        match self.m.compute {
            Some([x, y, z]) => {
                let _ = writeln!(f, "// A compute program: groups of {x}x{y}x{z} threads (wave{}).", self.wave);
            }
            None if self.m.pixel.is_some() => {
                let _ = writeln!(f, "// A pixel program (wave{} on the console).", self.wave);
            }
            None if self.vs.is_some() => {
                let _ = writeln!(f, "// A vertex program (wave{} on the console).", self.wave);
            }
            None => {
                let _ = writeln!(f, "// {} threads (wave{}), at most {} vertices and {} triangles.", self.m.threads, self.wave, self.m.max_v, self.m.max_p);
            }
        }
        if self.zero_left {
            let _ = writeln!(f, "// The host's zero row left out (LARP_LIFT_NO_ZERO): user data read at the rows the code names.");
        }
        let _ = writeln!(f, "{}", self.signature);
        let _ = writeln!(f, "#include \"view_heap_layout.hlsli\"\n");
        let _ = writeln!(f, "cbuffer UserData : register(b0, space0) {{ uint4 ud[{rows}]; }}");
        if self.tables {
            let _ = writeln!(f, "ByteAddressBuffer lists : register(t252, space1);");
        }
        if self.shifts {
            let _ = writeln!(f, "ByteAddressBuffer shifts : register(t253, space1);");
        }
        heap::header(self, &mut f);
        rays::header(self, &mut f);
        for s in &self.root_srvs {
            let _ = writeln!(f, "ByteAddressBuffer root{s} : register(t{s}, space1);");
        }
        for s in &self.root_cbvs {
            let _ = writeln!(f, "cbuffer Rows{s} : register(b{s}, space1) {{ uint4 rows{s}[4096]; }}");
        }
        for k in &self.static_cmp_samplers {
            let _ = writeln!(f, "SamplerComparisonState smp{k} : register(s{k}, space0);");
        }
        for k in &self.static_samplers {
            let _ = writeln!(f, "SamplerState smp{k} : register(s{k}, space0);");
        }
        let _ = writeln!(f);
        let _ = writeln!(f, "uint shifted(uint off, uint s) {{ uint a = off + s; return a < s ? off : a; }}");
        if self.code_used
            && let Some((first, words)) = &self.code
        {
            // (the program's constant table, from the title's code: as the translation keeps it)
            let _ = write!(f, "static const uint code_table[{}] = {{", words.len());
            for (k, w) in words.iter().enumerate() {
                let _ = write!(f, "{}{w:#x}u", if k % 8 == 0 { "\n    " } else { " " });
                if k + 1 < words.len() {
                    f.push(',');
                }
            }
            let _ = writeln!(f, "\n}};");
            let _ = writeln!(f, "uint code_word(uint byte) {{ return code_table[min((byte - {first}u) >> 2u, {}u)]; }}", words.len() - 1);
        }
        if self.tables {
            let _ = writeln!(f, "uint list_word(uint at) {{ return lists.Load((at >> 5u) << 2u); }}");
            let _ = writeln!(f, "uint raw_slot(uint e) {{ return min((e >> 31u) != 0u ? HEAP_VIEW_SLOT : e, NULL_SLOT); }}");
            let _ = writeln!(f, "uint constant_at(uint e) {{ return (e >> 31u) != 0u ? e << 4u : 0u; }}");
        }
        if self.shifts {
            let _ = writeln!(f, "uint raw_shift(uint e) {{ return (e >> 31u) != 0u ? e << 4u : shifts.Load(min(e, 2097151u) << 2u); }}");
        }
        let _ = writeln!(f, "uint fclass(uint x) {{ uint e = (x >> 23u) & 0xffu, m = x & 0x7fffffu; uint t = e == 0xffu ? 9u : (e == 0u ? (m == 0u ? 6u : 7u) : 8u); t = (x >> 31u) != 0u ? 11u - t : t; return (e == 0xffu && m != 0u) ? ((x & 0x400000u) != 0u ? 1u : 0u) : t; }}");
        let _ = writeln!(f, "uint bfe_s(uint a, uint b) {{ uint at = b & 31u, n = (b >> 16u) & 127u; return n == 0u ? 0u : (at + n >= 32u ? a >> at : (a >> at) & ((1u << n) - 1u)); }}");
        let _ = writeln!(f, "uint bfe_v(uint a, uint b, uint c) {{ return (a >> (b & 31u)) & ((1u << (c & 31u)) - 1u); }}");
        // (`lower.rs` `bfe_form`, signed: the shift arithmetic, a field narrower than 32 bits and
        // not empty sign-extended from its top bit)
        let _ = writeln!(f, "uint bfe_si(uint a, uint b) {{ uint w = (b >> 16u) & 127u; bool keep = w >= 32u || (w & 31u) == 0u; uint r = uint(int(a) >> (b & 31u)) & (w >= 32u ? 0xffffffffu : (1u << (w & 31u)) - 1u); uint left = (32u - (w & 31u)) & 31u; return keep ? r : uint(int(r << left) >> left); }}");
        let _ = writeln!(f, "#ifdef LEGACY_FAST");
        let _ = writeln!(f, "float mul_legacy(float a, float b) {{ precise float p = a * b; return p; }}");
        let _ = writeln!(f, "#else");
        let _ = writeln!(f, "float mul_legacy(float a, float b) {{ precise float p = a * b; return (a == 0.0f || b == 0.0f) ? 0.0f : p; }}");
        let _ = writeln!(f, "#endif");
        let _ = writeln!(f, "float legacy_fast(float a, float b) {{ precise float p = a * b; return (p == 0.0f || p != p) ? 0.0f : p; }}");
        let _ = writeln!(f, "float mac(float a, float b, float c) {{ precise float p = a * b; precise float r = p + c; return r; }}");
        // (`lower.rs` `max_min`: of two zeros +0 unless both are -0 for a maximum, -0 unless neither for a minimum)
        let _ = writeln!(f, "float fmax_z(float a, float b) {{ float r = max(a, b); return ((asuint(a) | asuint(b)) & 0x7fffffffu) == 0u ? asfloat(asuint(a) & asuint(b)) : r; }}");
        let _ = writeln!(f, "float fmin_z(float a, float b) {{ float r = min(a, b); return ((asuint(a) | asuint(b)) & 0x7fffffffu) == 0u ? asfloat(asuint(a) | asuint(b)) : r; }}");
        for &g in &self.trig {
            // (`lower.rs` `trig_turns`: the whole turns off first, a zero unreduced, exactly +0 at
            // a half turn (sine) or a quarter (cosine))
            let at = if g == "sin" { "0.5f" } else { "0.25f" };
            let _ = writeln!(
                f,
                "float {g}_turns(float x) {{ precise float w = round(x); precise float p = x - w; p = x == 0.0f ? x : p; precise float a = p * asfloat({:#x}u); float r = {g}(a); return abs(p) == {at} ? 0.0f : r; }}",
                std::f32::consts::TAU.to_bits()
            );
        }
        if self.rcp_rounded {
            // (`lower.rs` `rcp_rounded`: the host's quotient moved to the rounded reciprocal; exponents
            // outside 1..=251 keep it)
            let _ = writeln!(f, "uint rcp_rounded(uint a, uint r) {{");
            let _ = writeln!(f, "    uint e = (a >> 23u) & 0xffu;");
            let _ = writeln!(f, "    uint ma = (a & 0x7fffffu) | 0x800000u;");
            let _ = writeln!(f, "    int d = int(ma * ((r & 0x7fffffu) | 0x800000u));");
            let _ = writeln!(f, "    precise float inv = asfloat(r & 0x7fffffffu) * asfloat(a & 0x7f800000u);");
            let _ = writeln!(f, "    precise float inv2 = inv * asfloat(0x34000000u);");
            let _ = writeln!(f, "    precise float off = round(float(d) * inv2);");
            let _ = writeln!(f, "    uint rb = r - uint(int(off));");
            let _ = writeln!(f, "    int d2 = int((ma * ((rb & 0x7fffffu) | 0x800000u)) << 1u);");
            let _ = writeln!(f, "    int t = int(ma);");
            let _ = writeln!(f, "    rb = rb - (d2 > t ? 1u : 0u) + (d2 < -t ? 1u : 0u);");
            let _ = writeln!(f, "    return e - 1u <= {}u ? rb : r;", 251 - 1);
            let _ = writeln!(f, "}}");
        }
        for &w in &self.norms {
            // (`lower.rs` `norm_quotient`: the float nearest a / (2^w - 1), in integers, exact on any host)
            let d = (1u64 << w) - 1;
            let (k, r) = ((1u64 << 32) / d, (1u64 << 32) % d);
            let more = if r == 1 { String::new() } else { format!(" + (a * {r}u) / {d}u") };
            if crate::emit::xcost::cut(crate::emit::xcost::CUT_NORM) && (2..=16).contains(&w) {
                // (`LARP_CUT_NORM`: 1/d = 2^-w + 2^-w/d, the first product an exact scale: the same bits)
                let (scale, tail) = crate::emit::lower::norm_scale(w);
                let _ = writeln!(
                    f,
                    "uint norm{w}(uint a) {{ precise float x = float(a); precise float r = x * asfloat({:#x}u); precise float q = mad(x, asfloat({:#x}u), r); return asuint(q); }}",
                    tail.to_bits(),
                    scale.to_bits()
                );
                continue;
            }
            let _ = writeln!(
                f,
                "uint norm{w}(uint a) {{ uint q = a * {k}u{more}; uint sh = q < 0x1000000u ? 0u : (asuint(float(q >> 8u)) >> 23u) - 142u; uint m = (q >> sh) + (((q << 1u) >> sh) & 1u); precise float r = float(m) * asfloat((sh + 95u) << 23u); return asuint(r); }}"
            );
        }
        for k in 0..self.firsts {
            let _ = writeln!(f, "groupshared uint first{k}[{}];", self.m.threads.div_ceil(self.wave));
        }
        if self.votes {
            let _ = writeln!(f, "groupshared uint _vote;");
        }
        if self.lds_used {
            let _ = writeln!(f, "groupshared uint _lds[{}];", self.lds);
        }
        for k in 0..self.xchs {
            let _ = writeln!(f, "groupshared uint xch{k}[{}];", self.m.threads);
            if self.xons.contains(&k) {
                let _ = writeln!(f, "groupshared uint xon{k}[{}];", self.m.threads);
            }
        }
        if self.m.pixel.is_some() {
            draw::entry(self, &mut f);
        } else if self.vs.is_some() {
            vertex::entry(self, &mut f);
        } else if let Some([x, y, z]) = self.m.compute {
            let _ = writeln!(f, "\n[numthreads({x}, {y}, {z})]");
            let _ = writeln!(f, "void main(uint _t : SV_GroupIndex, uint3 _gid : SV_GroupID, uint3 _tid : SV_GroupThreadID)\n{{");
        } else {
            let _ = writeln!(f, "\nstruct Vertex\n{{");
            let modes = mesh::packing(&self.outs); // (RECOMP-1: rows dxc packs as the translation does)
            for (o, m) in self.outs.iter().zip(modes) {
                let ty = if o.count == 1 { o.ty.to_owned() } else { format!("{}{}", o.ty, o.count) };
                let sem = if o.system == 1 { "SV_Position".to_owned() } else { format!("{}{}", o.semantic, o.index) };
                let _ = writeln!(f, "    {m}{ty} {} : {sem};", o.field);
            }
            let _ = writeln!(f, "}};\n");
            let _ = writeln!(f, "[numthreads({}, 1, 1)]", self.m.threads);
            let _ = writeln!(f, "[outputtopology(\"triangle\")]");
            let _ = writeln!(
                f,
                "void main(uint _t : SV_GroupIndex, uint3 _gid : SV_GroupID, out vertices Vertex verts[{}], out indices uint3 tris[{}])\n{{",
                self.m.max_v, self.m.max_p
            );
        }
        if self.m.pixel.is_none() && self.vs.is_none() {
            let _ = writeln!(f, "    uint _lane = _t & {}u;", self.wave - 1);
        }
        if let Some(z) = self.zero {
            let _ = writeln!(f, "    uint _zero = ud[{}][{}];", z / 4, z % 4);
        }
        if self.m.compute.is_some() || self.m.pixel.is_some() || self.vs.is_some() {
            // (no vertices: nothing to count)
        } else if self.maxima {
            let (mv, mp, th) = (self.m.max_v, self.m.max_p, self.m.threads.max(1));
            // (a primitive naming a vertex no lane writes is culled: lane n writes vertex n alone)
            let _ = writeln!(f, "    uint _nv = {}u, _np = {mp}u;", mv.min(th));
            let _ = writeln!(f, "    SetMeshOutputCounts({mv}u, {mp}u);");
            for pass in 0..mp.div_ceil(th) {
                let index = if pass == 0 { "_t".to_owned() } else { format!("_t + {}u", pass * th) };
                if (pass + 1) * th > mp {
                    let _ = writeln!(f, "    if ({index} < {mp}u) tris[{index}] = uint3(0u, 0u, 0u);");
                } else {
                    let _ = writeln!(f, "    tris[{index}] = uint3(0u, 0u, 0u);");
                }
            }
        } else {
            let _ = writeln!(f, "    uint _nv = 0u, _np = 0u;");
        }
        let names: Vec<String> = self.uints.iter().map(|v| format!("_{v} = 0u")).collect();
        for chunk in names.chunks(12) {
            let _ = writeln!(f, "    uint {};", chunk.join(", "));
        }
        let names: Vec<String> = self.bools.iter().map(|b| format!("{b} = false")).collect();
        for chunk in names.chunks(12) {
            let _ = writeln!(f, "    bool {};", chunk.join(", "));
        }
        f.push_str(inputs);
        f.push_str(&self.pre);
        f.push_str(&self.body);
        f.push_str("}\n");
        f
    }
}

fn kind_of(s: &Source) -> &'static str {
    match s {
        Source::Loaded { .. } => "loaded",
        Source::Built { .. } => "built",
        Source::Constant(_) => "constant",
        Source::Phi { .. } => "joined",
        Source::Select { .. } => "selected",
        Source::Fetched { .. } => "fetched per lane",
        Source::Lanes { .. } => "picked per lane",
        Source::LanePhi { .. } => "joined per lane",
    }
}

fn index(slot: &str, uniform: bool) -> String {
    if uniform { slot.to_owned() } else { format!("NonUniformResourceIndex({slot})") }
}

/// `v_perm_b32` with a fixed selector: bytes of (`a` << 32 | `b`), 12 a zero byte, 13 up 0xff.
fn perm(a: &str, b: &str, sel: u32) -> Option<String> {
    let mut parts = Vec::new();
    for k in 0..4 {
        let s = sel >> (8 * k) & 0xff;
        let byte = match s {
            0..=3 => format!("(({b} >> {}u) & 0xffu)", 8 * s),
            4..=7 => format!("(({a} >> {}u) & 0xffu)", 8 * (s - 4)),
            12 => continue,
            13..=255 => "0xffu".to_owned(),
            _ => return None,
        };
        parts.push(if k == 0 { byte } else { format!("({byte} << {}u)", 8 * k) });
    }
    Some(if parts.is_empty() { "0u".into() } else { parts.join(" | ") })
}

fn corner_mask() -> u32 {
    if std::env::var_os("LARP_MESH_EDGE_FLAGS").is_some_and(|v| v == "1") { 0x1FF } else { 0x3FF }
}

/// What v5 carries: the group's number times max(threads, vertices, primitives), as the
/// translation gives it (`emit::mod` `mesh_stride`).
fn mesh_stride(c: &Container, ms: &crate::native::MeshIo) -> u32 {
    let psv = c.part(FourCC::PSV0).map(|p| p.data);
    let threads = psv
        .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
        .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
    threads.map_or(ms.threads, |t| t.max(ms.max_vertices).max(ms.max_primitives))
}

/// The lifted HLSL, and the translation's container as the host here (NVIDIA) gets it, to
/// measure the native against.
/// Uniform stand-ins for the console wave's vote at a wave-wide branch ([`L::vote`]): value
/// `WIDE_VOTE + block`, no instruction's.
const WIDE_VOTE: u32 = 0x7000_0000;

const SEVERAL_WAVES: &str = "wave-wide branches in a group of several console waves";

thread_local! {
    /// Blocks where the lifter wanted every thread of the console wave and did not have it.
    static NEEDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The structure of the last try ([`lift`]).
    static LAST_ST: std::cell::RefCell<Option<Structured>> = const { std::cell::RefCell::new(None) };
}

fn wants_every_thread(b: usize) {
    NEEDS.with_borrow_mut(|n| n.push(b));
}

/// [`lift_with`], and where code that reads other lanes stands where not every thread of the
/// console wave runs, again with the branches around it taken by the whole wave (as the
/// translation's `widen_with`): a group of one console wave votes at each in group memory.
fn lift(bytes: &[u8], list: bool) -> R<(String, Vec<u8>, &'static str)> {
    let mut wide: HashSet<usize> = HashSet::new();
    let mut first: Option<String> = None;
    loop {
        NEEDS.take();
        let r = lift_with(bytes, list, &wide);
        let needs = NEEDS.take();
        let st = LAST_ST.take();
        match r {
            Err(Refused(why)) if why == SEVERAL_WAVES => return Err(Refused(first.unwrap_or(why))),
            Err(Refused(why)) if !needs.is_empty() => {
                first.get_or_insert_with(|| why.clone());
                let more: Vec<usize> = st
                    .as_ref()
                    .and_then(|st| crate::emit::lower::branches_around(st, &needs))
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|b| !wide.contains(b))
                    .collect();
                if more.is_empty() {
                    return Err(Refused(why));
                }
                if env("LARP_LIFT_WHY").as_deref() == Some("1") {
                    eprintln!("lift: wave-wide branches {more:?} for blocks {needs:?} ({why})");
                }
                wide.extend(more);
            }
            r => return r,
        }
    }
}

fn lift_with(bytes: &[u8], list: bool, wide: &HashSet<usize>) -> R<(String, Vec<u8>, &'static str)> {
    crate::emit::set_host_max_wave(32);
    crate::emit::set_host_nvidia(true);
    crate::emit::set_host_native_fp16(true);
    let c = Container::parse(bytes).map_err(|e| Refused(format!("not a container: {e:?}")))?;
    let native = crate::emit::translated_program(&c).map_err(|e| Refused(format!("{e:?}")))?;
    // the group: a mesh program's lanes and limits, or a compute program's shape
    let mut reflect_tests: Vec<usize> = Vec::new();
    let group = match (&native.stage, &native.io) {
        (HwStage::Ms, StageIo::Ms(ms)) => {
            if ms.topology != 2 {
                return no(format!("topology {} (triangles only)", ms.topology));
            }
            if let Some(o) = ms.outputs.iter().find(|o| o.param & 0x80 != 0) {
                return no(format!("a per-primitive output (param {})", o.param));
            }
            Mesh { threads: ms.threads, max_v: ms.max_vertices, max_p: ms.max_primitives, stride: mesh_stride(&c, ms), compute: None, pixel: None, rows: Some(mesh::rows(&c, &native)?) }
        }
        (HwStage::Ms, _) => return no("a mesh program without mesh stage data"),
        (HwStage::Cs, StageIo::Cs(cs)) => {
            let [x, y, z] = cs.threads;
            if x * y * z == 0 || x * y * z > 1024 {
                return no(format!("a compute group of {x}x{y}x{z}"));
            }
            // (`by_hash`: a program the translation lowers in its own way; the lifter follows
            // the ordinary rules and the ones it names alone)
            let lw = crate::emit::by_hash::lowering(&c);
            // (`LARP_REFLECTION_QUALITY`'s dither compares, `lower/reflections.rs` `reflection_mask`)
            let masks = match lw.reflections {
                Some(crate::emit::by_hash::Reflections::Masks { tests }) => Some(tests),
                _ => None,
            };
            reflect_tests = masks.map(|t| t.to_vec()).unwrap_or_default();
            // (RECOMP-VS: by_hash's wave rules and the reflections' cull and opaque set-up, `lift_rays.rs`)
            let mut own = crate::emit::by_hash::Lowering { counted: lw.counted, rounded_points: lw.rounded_points, ..rays::followed(&lw) };
            if masks.is_some() {
                own.reflections = masks.map(|tests| crate::emit::by_hash::Reflections::Masks { tests });
            }
            if lw != own {
                return no(format!("a compute program the translation lowers in its own way ({lw:?})"));
            }
            Mesh { threads: x * y * z, max_v: 0, max_p: 0, stride: 0, compute: Some([x, y, z]), pixel: None, rows: None }
        }
        (HwStage::Ps, _) => draw::group(&c, &native)?,
        (HwStage::Vs, _) => vertex::group(&c, &native)?,
        (stage, _) => return no(format!("not a mesh, vertex, pixel or compute program ({stage:?})")),
    };
    let shader = crate::emit::translate_with_lists(bytes).map_err(|e| Refused(format!("not translated: {e:?}")))?;
    let (outs, signature) = if group.compute.is_some() || group.pixel.is_some() || native.stage == HwStage::Vs { (Vec::new(), String::new()) } else { outputs(&shader)? };
    let p = crate::spill::build(&native).map_err(|e| Refused(format!("no SSA: {e:?}")))?;
    let mut st = if wide.is_empty() { crate::structure::structure(&p) } else { crate::structure::structure_wide(&p, wide) }
        .map_err(|e| Refused(format!("not structured: {e:?}")))?;
    LAST_ST.with_borrow_mut(|s| *s = Some(st.clone()));
    let io = crate::io::raise(&p, &native).map_err(|e| Refused(format!("no I/O: {e:?}")))?;
    let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).map_err(|e| Refused(format!("resources: {e:?}")))?;
    if list {
        eprintln!("{}", listing(&p, native.wave64));
        eprintln!("layout: {:?}\nused: {:?}\nio: {:?}", native.layout, native.used, native.io);
        eprintln!(
            "user data: {:?}\nroot srvs {:?} cbvs {:?} direct {:?} slot views {:?}",
            shader.user_data, shader.root_srvs, shader.root_cbvs, shader.direct_constants, shader.slot_views
        );
        eprintln!("exits: {:?}", st.exits);
        eprintln!("joined descriptors: {:#?}", desc::listed(&res));
        eprintln!("waterfall: compares {:?} reads {:?} loads {:?}", res.waterfall.compares, res.waterfall.reads, res.waterfall.loads);
        eprintln!("samplers: {:?}", res.descriptors.iter().filter(|d| d.role == Role::Sampler).map(|d| (d.site, kind_of(&d.source))).collect::<Vec<_>>());
    }
    if !st.left.is_empty() || !st.revived.is_empty() || !st.leaks.is_empty() {
        return no("a structurisation with skipped regions");
    }
    // (a wave-wide branch: the group's threads vote in group memory, every one of them there,
    // which is the console wave's vote only where the group is one console wave)
    if !st.wide.is_empty() && !(group.compute.is_some() && group.threads <= if native.wave64 { 64 } else { 32 }) {
        return no(SEVERAL_WAVES);
    }
    let mut exits = st.exits.clone();
    let mut wide_votes = HashMap::new();
    let mut wide_list: Vec<usize> = st.wide.iter().copied().collect();
    wide_list.sort_unstable();
    for b in wide_list {
        let (LaneExit::Branch { when, taken, not_taken }, Some(any)) = (st.exits[b], st.wave_any[b]) else {
            return no(format!("block {b}: a wave-wide branch the lifter cannot read"));
        };
        let vote = st.bools.atom(Atom::Uniform(Value(WIDE_VOTE + b as u32)), 0);
        exits[b] = LaneExit::Branch { when: vote, taken, not_taken };
        wide_votes.insert(b, (when, vote, any));
    }
    // (RECOMP-VS: ray tests lifted, `lift_rays.rs` `node_test`)
    let n = p.blocks.len();
    let mut l = L {
        reflect_tests,
        p: &p,
        st: &st,
        native: &native,
        shader: &shader,
        m: group,
        wave: if native.wave64 { 64 } else { 32 },
        defs: HashMap::new(),
        phi_at: HashMap::new(),
        input_reg: p.inputs.iter().map(|&(r, v)| (v, r)).collect(),
        io_in: io.inputs.iter().copied().collect(),
        params: res.params.iter().map(|&(v, i, d)| (v, (i, d))).collect(),
        scalar: res.scalar.iter().copied().collect(),
        descs: res.descriptors.iter().filter(|d| d.role == Role::Resource).map(|d| (d.site, d.source.clone())).collect(),
        lane_places: lane_places(&res, &p, crate::emit::by_hash::lowering(&c).counted),
        size_uses: size_uses(&res, &p),
        exports: io.exports.iter().map(|e| (e.site, e.clone())).collect(),
        uni: HashSet::new(),
        unlike: HashSet::new(),
        lane_uni: HashSet::new(),
        phi_uni: HashSet::new(),
        order: ir::reverse_postorder(&p.blocks),
        ipdom: vec![n; n],
        idom: (0..n).collect(),
        need: HashSet::new(),
        need_lane: HashSet::new(),
        need_scc: HashSet::new(),
        need_mphi: HashSet::new(),
        insts: HashSet::new(),
        lane_insts: HashSet::new(),
        scc_insts: HashSet::new(),
        alloc: None,
        body: String::new(),
        depth: 0,
        uints: BTreeSet::new(),
        bools: BTreeSet::new(),
        tables: false,
        shifts: false,
        code: code_table(&p, &res, &native.code),
        code_used: false,
        hash: crate::emit::by_hash::hash(&c),
        root_srvs: BTreeSet::new(),
        root_cbvs: BTreeSet::new(),
        ud_dwords: 0,
        zero: None,
        zero_left: false,
        emitted: vec![false; n],
        loops: HashMap::new(),
        entered: HashSet::new(),
        shared: HashMap::new(),
        breaks: HashMap::new(),
        continues: HashMap::new(),
        funnels: HashMap::new(),
        funnel_open: HashSet::new(),
        tails: HashMap::new(),
        temp: 0,
        alias: HashMap::new(),
        pre: String::new(),
        views: HashMap::new(),
        outs,
        signature,
        entry_handles: HashSet::new(),
        early: HashMap::new(),
        exits,
        wide_votes,
        votes: false,
        wf_true: HashSet::new(),
        wave_uni: HashSet::new(),
        lane_wave: HashSet::new(),
        wf_reads: res.waterfall.reads.iter().copied().collect(),
        samplers: res.descriptors.iter().filter(|d| d.role == Role::Sampler).map(|d| (d.site, d.source.clone())).collect(),
        static_samplers: BTreeSet::new(),
        static_cmp_samplers: BTreeSet::new(),
        typed_ty: "Buffer<float4>",
        raw_rw: false,
        together: Vec::new(),
        join_dom: Vec::new(),
        join_pd: Vec::new(),
        firsts: 0,
        xchs: 0,
        lds: match &native.io {
            StageIo::Cs(cs) => cs.lds_bytes() / 4,
            _ => 0,
        },
        lds_used: false,
        lds_wrote: false,
        lds_read: false,
        xons: BTreeSet::new(),
        src0_dpp: None,
        norms: BTreeSet::new(),
        trig: BTreeSet::new(),
        rcp_rounded: false,
        maxima: false,
        rounded_points: crate::emit::by_hash::lowering(&c).rounded_points,
        rays: rays::followed(&crate::emit::by_hash::lowering(&c)).reflections,
        readers: crate::emit::lower::Readers::of(&p, &res),
        vs: None,
        joins: desc::Joins::default(),
        picks: heap::Picks::default(),
        bvh: res.bvh.clone(),
        nodes: rays::Nodes::default(),
    };
    for (b, block) in p.blocks.iter().enumerate() {
        for (k, phi) in block.phis.iter().enumerate() {
            l.phi_at.insert(phi.value, (b, k));
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for w in &inst.writes {
                l.defs.insert(w.1, (b, i));
            }
            let name = inst.name();
            if let Fields::Ds { gds, .. } = inst.fields
                && !(l.m.pixel.is_some() && draw::quad_swizzle(inst))
                && (gds || l.m.compute.is_none() || l.lds == 0 || name.starts_with("ds_swizzle") || name.contains("permute"))
            {
                return no(format!("{:#x}: {name} (GDS, LDS outside a compute program, or a lane move)", inst.machine.offset));
            }
            if matches!(inst.fields, Fields::Vintrp { .. }) && l.m.pixel.is_none() || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_") {
                return no(format!("{:#x}: {name} (flat or interpolation)", inst.machine.offset));
            }
            let texel = l.m.compute.is_some() && matches!(name, "image_load" | "image_load_mip" | "image_store");
            let drawn = l.m.pixel.is_some() && draw::SAMPLES.contains(&name) || native.stage == HwStage::Vs && vertex::READS.contains(&name)
                // (RECOMP-VS: ray tests, `rays::node_test`)
                || name.starts_with("image_bvh");
            if matches!(inst.fields, Fields::Image { .. }) && !matches!(name, "image_sample_lz" | "image_sample_l" | "image_gather4_lz" | "image_sample_c_lz") && !texel && !drawn {
                return no(format!("{:#x}: {name} (an image access the lifter does not take yet)", inst.machine.offset));
            }
            // (a compute program's buffer writes: a typed store of four channels, raw stores of
            // dwords, atomic operations of one dword, `buffer`)
            let written = l.m.compute.is_some() && (matches!(name, "buffer_store_format_xyzw" | "buffer_store_format_d16_xyzw") || name.starts_with("buffer_store_dword") || name.starts_with("buffer_atomic_"));
            if (name.starts_with("buffer_store") || name.starts_with("buffer_atomic")) && !written || name.starts_with("s_store") || name.starts_with("s_atomic") {
                return no(format!("{:#x}: a memory write ({name})", inst.machine.offset));
            }
        }
    }
    // the shape: successors, post-dominators, dominators; no loop
    let (own_compares, own_reads) = lane_own_loops(&p, &res, &l.readers);
    l.wf_reads.extend(own_reads);
    for &s in res.waterfall.compares.iter().chain(&own_compares) {
        let masks: Vec<Value> = l.inst(s).writes.iter().map(|w| w.1).filter(|&v| l.is_mask(v)).collect();
        l.wf_true.extend(masks);
    }
    for b in 0..n {
        if let LaneExit::Branch { when, taken, not_taken } = l.exits[b]
            && let Some(k) = l.fold(when)
        {
            l.exits[b] = LaneExit::Jump(if k { taken } else { not_taken });
        }
    }
    let mut rpo = vec![usize::MAX; n];
    for (i, &b) in l.order.iter().enumerate() {
        rpo[b] = i;
    }
    let mut succ = vec![Vec::new(); n + 1];
    // (every head's ways back, and the one taken as the latch where there are several: the
    // last in the order that makes a loop of the shape, the others `continue`s)
    let mut backs_of: HashMap<usize, Vec<usize>> = HashMap::new();
    for b in 0..n {
        let ways = match l.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } if taken != not_taken => vec![taken, not_taken],
            LaneExit::Branch { taken, .. } => vec![taken],
            _ => Vec::new(),
        };
        for t in ways {
            if t < n && rpo[t] != usize::MAX && rpo[b] != usize::MAX && rpo[t] <= rpo[b] {
                backs_of.entry(t).or_default().push(b);
            }
        }
    }
    let mut latch_of: HashMap<usize, usize> = HashMap::new();
    for (&h, backs) in &backs_of {
        if backs.len() < 2 {
            continue;
        }
        let mut order = backs.clone();
        order.sort_by_key(|&x| std::cmp::Reverse(rpo[x]));
        if let Some(&x) = order.iter().find(|&&x| natural_loop(&p, &l.exits, h, x, backs).is_some()) {
            latch_of.insert(h, x);
        }
    }
    for b in 0..n {
        succ[b] = match l.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End => vec![n],
            LaneExit::Indirect => return no(format!("block {b}: an indirect jump")),
        };
        // a loop whose last block goes back to its first ([`natural_loop`]): that block goes
        // on to the block after the loop (whether its threads leave it together is known once
        // the uniform values are)
        let back = |t: usize| t < n && rpo[t] != usize::MAX && rpo[b] != usize::MAX && rpo[t] <= rpo[b];
        let head = match l.exits[b] {
            LaneExit::Jump(t) if back(t) => Some(t),
            LaneExit::Branch { taken, not_taken, .. } => [taken, not_taken].into_iter().find(|&t| back(t)),
            _ => None,
        };
        // (another way back of a loop whose latch is another block: set where its loop is)
        if let Some(head) = head
            && latch_of.get(&head).is_some_and(|&x| x != b)
        {
            continue;
        }
        if let Some(head) = head
            && latch_of.get(&head).is_none_or(|&x| x == b)
            && let Some(mut lp) = natural_loop(&p, &l.exits, head, b, backs_of.get(&head).map_or(&[b][..], |v| &v[..]))
        {
            // (`lower.rs`: every loop's rounds are counted but those of a loop counting to a
            // literal; a latch of its own is counted by the branch before it under
            // `LARP_LOOP_EXIT`, else at the latch, whose limit ends the program)
            let reached = |q: usize| rpo[q] != usize::MAX && rpo[head] <= rpo[q];
            lp.counted = crate::emit::counted::Counted::new(&p).passes(head, reached).is_none();
            if lp.counted && lp.exit != lp.latch && !(crate::emit::loop_exit() && lp.stay == lp.latch && p.blocks[lp.latch].preds == [lp.exit]) {
                // (`lower.rs` `count_iteration` at a latch that jumps back: past the limit the
                // program returns, `abort_block`; a compute thread may, a mesh group's not)
                if l.m.compute.is_none() {
                    return no(format!("a loop the translation ends the program in at its limit (block {head})"));
                }
                lp.aborts = true;
            }
            // (a jump back of its own past the limit ends the program too, a mesh group's not;
            // one behind a way out is counted there under `LARP_LOOP_EXIT`, `folded_latch`: not
            // taken yet)
            for &x in &lp.continues {
                if lp.counted && matches!(l.exits[x], LaneExit::Jump(_)) {
                    if l.m.compute.is_none() {
                        return no(format!("a loop the translation ends the program in at its limit (block {head})"));
                    }
                    if crate::emit::loop_exit()
                        && let [y] = p.blocks[x].preds[..]
                        && matches!(l.exits[y], LaneExit::Branch { taken, not_taken, .. } if !lp.body.contains(&taken) || !lp.body.contains(&not_taken))
                    {
                        return no(format!("a loop gone round by a jump behind a way out (block {x}, loop {head})"));
                    }
                }
            }
            // (through the latch's tail, if it leaves by one: that block stays reached)
            succ[b] = vec![lp.tails.get(&b).copied().unwrap_or(lp.after)];
            l.loops.insert(head, lp);
            // (the latch's way on stands for the loop's way out, wherever the order put it)
            continue;
        }
        for &t in &succ[b] {
            if t < n && rpo[t] != usize::MAX && rpo[b] != usize::MAX && rpo[t] <= rpo[b] {
                if env("LARP_LIFT_WHY").as_deref() == Some("1") {
                    // (`LARP_LIFT_WHY=1`: the loop's blocks and their ways, on stderr)
                    let mut body = vec![t];
                    let mut work = vec![b];
                    while let Some(x) = work.pop() {
                        if !body.contains(&x) {
                            body.push(x);
                            work.extend(p.blocks[x].preds.iter().copied());
                        }
                    }
                    body.sort_unstable();
                    for &x in &body {
                        eprintln!("lift: loop {t}: block {x} preds {:?} exit {:?}", p.blocks[x].preds, l.exits[x]);
                    }
                }
                return no(format!("a loop (block {b} back to {t})"));
            }
        }
    }
    // (where threads join again: the shape with the breaks still leaving)
    let mut jrev = vec![Vec::new(); n + 1];
    for (b, ss) in succ.iter().enumerate() {
        for &t in ss {
            jrev[t].push(b);
        }
    }
    l.join_pd = ir::idoms_from(&jrev, n)[..n].to_vec();
    let jfwd: Vec<Vec<usize>> = succ[..n].iter().map(|s| s.iter().copied().filter(|&t| t < n).collect()).collect();
    l.join_dom = ir::idoms_from(&jfwd, 0)[..n].to_vec();
    // (a loop's other ways out: their blocks go on inside it, a `break` where they leave)
    let breaks: Vec<(usize, usize)> = l.loops.values().flat_map(|lp| lp.breaks.iter().map(|&x| (x, lp.after))).collect();
    let tails: Vec<(usize, usize)> = l.loops.values().flat_map(|lp| lp.tails.iter().map(|(&x, &t)| (x, t))).collect();
    for &(x, after) in &breaks {
        let tail = tails.iter().find(|y| y.0 == x).map(|y| y.1);
        succ[x].retain(|&t| t != after && Some(t) != tail);
    }
    l.breaks.extend(breaks);
    l.tails.extend(tails);
    // (a loop's other ways back: a branch goes on by its other way; a jump stands, for where
    // ways join, for the block the loop goes on to from it: the latch past the way out, else the
    // way out)
    let reach = |from: usize, to: usize, stops: &[usize]| {
        let mut seen = HashSet::new();
        let mut work = vec![from];
        while let Some(y) = work.pop() {
            if y == to {
                return true;
            }
            if y >= n || stops.contains(&y) || !seen.insert(y) {
                continue;
            }
            match l.exits[y] {
                LaneExit::Jump(t) => work.push(t),
                LaneExit::Branch { taken, not_taken, .. } => work.extend([taken, not_taken]),
                _ => {}
            }
        }
        false
    };
    let mut conts = Vec::new();
    for (&h, lp) in &l.loops {
        for &x in &lp.continues {
            match l.exits[x] {
                LaneExit::Jump(_) => {
                    let past = lp.exit != lp.latch && reach(lp.stay, x, &[h, lp.exit]);
                    succ[x] = vec![if past { lp.latch } else { lp.exit }];
                }
                _ => succ[x].retain(|&t| t != h),
            }
            conts.push((x, h));
        }
    }
    l.continues.extend(conts);
    let mut rev = vec![Vec::new(); n + 1];
    for (b, ss) in succ.iter().enumerate() {
        for &t in ss {
            rev[t].push(b);
        }
    }
    let pd = ir::idoms_from(&rev, n);
    l.ipdom[..n].copy_from_slice(&pd[..n]);
    let fwd: Vec<Vec<usize>> = succ[..n].iter().map(|s| s.iter().copied().filter(|&t| t < n).collect()).collect();
    let dom = ir::idoms_from(&fwd, 0);
    l.idom[..n].copy_from_slice(&dom[..n]);
    // (a loop's first block before every block of it: no other way in)
    // (a break's tail is reached only where it leaves, `leave`: no way in the shape)
    let tail_blocks: HashSet<usize> = l.tails.values().copied().collect();
    for (&h, lp) in &l.loops {
        if lp.body.iter().any(|&x| !tail_blocks.contains(&x) && !l.dominates(h, x)) {
            return no(format!("a loop entered other than at its first block ({h})"));
        }
    }
    // (a loop entered from several blocks: the branch before them all, whose ways join again
    // after the loop, a funnel)
    let mut heads: Vec<usize> = l.loops.keys().copied().collect();
    heads.sort_unstable();
    for h in heads {
        let lp = &l.loops[&h];
        let entries = p.blocks[h].preds.iter().filter(|q| !lp.body.contains(q)).count();
        if entries < 2 {
            continue;
        }
        let d = l.idom[h];
        let ok = d < n
            && matches!(l.exits[d], LaneExit::Branch { taken, not_taken, .. } if taken != not_taken)
            && l.ipdom[d] == lp.after
            && !l.breaks.contains_key(&d)
            && !l.continues.contains_key(&d)
            && !l.funnels.contains_key(&d)
            && !l.loops.values().any(|o| o.exit == d || o.latch == d);
        if !ok {
            return no(format!("a loop entered from {entries} blocks (block {h})"));
        }
        l.funnels.insert(d, h);
    }
    // the allocation, and where its counts are set: the last block every thread runs (one on
    // the entry's chain of post-dominators) that dominates it
    let allocs: Vec<Site> = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| block.insts.iter().enumerate().map(move |(i, inst)| ((b, i), inst)))
        .filter(|(_, inst)| inst.name() == "s_sendmsg" && matches!(inst.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ))
        .map(|(s, _)| s)
        .collect();
    // (a compute program: neither an allocation nor an export; what it gives is what it stores)
    let site = if l.m.pixel.is_some() {
        draw::prepare(&mut l, &io, &allocs)?;
        None
    } else if native.stage == HwStage::Vs {
        vertex::prepare(&mut l, &c, &allocs)?;
        None
    } else if l.m.compute.is_some() {
        if !allocs.is_empty() || !l.exports.is_empty() {
            return no("a compute program with an allocation or an export");
        }
        None
    } else {
        let [site] = allocs[..] else {
            return no(format!("{} allocation messages (one wanted)", allocs.len()));
        };
        let m0 = l.inst(site).read(Reg::S(M0)).ok_or(Refused("the allocation without M0".into()))?;
        let mut chain = Vec::new();
        let mut b = 0;
        while b < n {
            chain.push(b);
            b = l.ipdom[b];
        }
        let Some(&at) = chain.iter().rev().find(|&&h| l.dominates(h, site.0)) else {
            return no("no block every thread runs before the allocation");
        };
        for s in l.exports.keys() {
            if !l.dominates(at, s.0) || s.0 == at {
                return no(format!("an export at block {} before the counts are set (block {at})", s.0));
            }
        }
        l.alloc = Some(Alloc { m0, at });
        Some(site)
    };
    l.uniformity();
    let mut loops: Vec<usize> = l.loops.keys().copied().collect();
    loops.sort_unstable();
    for b in loops {
        // (threads that may leave apart: each runs the loop on its own, as the translation
        // has them, so a scalar value made in it, the wave's on the console, may differ after it)
        // (a waterfall loop, a lane's own descriptor read by the first lane: each lane runs it
        // for its own, `lower.rs` `Source::Fetched`, and what it makes is the lane's own there)
        let waterfall = l.loops[&b].body.iter().any(|&x| l.p.blocks[x].insts.iter().any(|i| i.writes.iter().any(|w| l.wf_true.contains(&w.1))));
        if !l.loop_uniform(b)
            && !waterfall
            && let Some(v) = l.scalar_out(&l.loops[&b])
        {
            return no(format!("a loop whose threads may leave it apart hands %{} on (block {b})", v.0));
        }
        let body = l.loops[&b].body.clone();
        if body.iter().any(|&x| l.alloc.as_ref().is_some_and(|a| a.at == x) || l.exports.keys().any(|s| s.0 == x) || site.is_some_and(|s| s.0 == x)) {
            return no(format!("a loop that exports or sets the counts (block {b})"));
        }
    }
    l.needs()?;
    // the user-data row the host keeps 0 (NVIDIA), added to every other row's place
    // (`shader.rs` USER_ZERO: stale root constants at a row the code names, seen in pixel
    // programs of mesh pipelines). `LARP_LIFT_NO_ZERO=1`: a mesh program reads its rows at the
    // places the code names, one read less before every chain (the zero row stays bound)
    if let Some(z) = shader.user_data.iter().find(|u| u.root == RootType::Other(crate::emit::USER_ZERO)) {
        if l.m.compute.is_none() && env("LARP_LIFT_NO_ZERO").as_deref() == Some("1") {
            l.zero_left = true;
        } else {
            l.zero = Some(z.index);
            l.ud_dwords = l.ud_dwords.max(z.index + 1);
        }
    }
    let inputs = l.inputs()?;
    l.region(0, n)?;
    // fail closed on the lifter's own slips: a value read that nothing writes
    let written: HashSet<u32> = inputs
        .lines()
        .chain(l.body.lines())
        .filter_map(|line| line.trim_start().strip_prefix('_')?.split_once(" = ")?.0.parse().ok())
        .collect();
    if let Some(v) = l.uints.iter().find(|v| !written.contains(v)) {
        return no(format!("%{v} is read and nothing writes it (a lifter gap)"));
    }
    if l.m.pixel.is_some() {
        draw::check(&l)?;
    }
    if l.vs.is_some() {
        vertex::check(&l)?;
    }
    let stage = if l.vs.is_some() { "vertex" } else if l.m.pixel.is_some() { "pixel" } else if l.m.compute.is_some() { "compute" } else { "mesh" };
    Ok((l.file(&inputs), shader.dxil.clone(), stage))
}

#[test]
#[ignore = "AUTOREWRITE-2: tools/same/lift.sh runs it, a program a run"]
fn lift_programs() {
    let container = env("LARP_LIFT_CONTAINER").expect("LARP_LIFT_CONTAINER: the program's container");
    let name = std::path::Path::new(&container).file_stem().unwrap_or_default().to_string_lossy().into_owned();
    let bytes = std::fs::read(&container).unwrap_or_else(|e| panic!("{container}: {e}"));
    // (RECOMP-1: a pixel program of a pipeline that rounds its colours, as its translation is made)
    let lifted = crate::emit::ports::with_export_rounding(draw::rounding_from_env(), || lift(&bytes, env("LARP_LIFT_LIST").as_deref() == Some("1")));
    match lifted {
        Ok((hlsl, translation, stage)) => {
            if let Some(out) = env("LARP_LIFT_OUT") {
                std::fs::write(&out, hlsl).unwrap_or_else(|e| panic!("{out}: {e}"));
                let t = format!("{}.translation.dxil", out.trim_end_matches(".hlsl"));
                std::fs::write(&t, translation).unwrap_or_else(|e| panic!("{t}: {e}"));
            }
            println!("\nLIFT-RESULT\t{name}\tLIFTED\t{stage}");
        }
        Err(Refused(why)) => println!("\nLIFT-RESULT\t{name}\tREFUSED\t{why}"),
    }
}
