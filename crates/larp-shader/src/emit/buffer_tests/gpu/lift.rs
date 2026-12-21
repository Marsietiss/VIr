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
use crate::gfx10::{Fields, NULL, Operand};
use crate::io::{Export, Input, Target};
use crate::ir::{self, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, ResourceType, RootType, StageIo, UsedResource};
use crate::resource::{Address, CODE, MEMORY, Role, Site, Source};
use crate::structure::{Atom, Bool, LaneExit, Structured};

const EXEC_LO: u8 = 126;
const EXEC_HI: u8 = 127;
const M0: u8 = 124;
const GS_ALLOC_REQ: u16 = 9;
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
/// without passing `head`) going only to blocks of the loop but for one way out, a branch of
/// one block (`latch` itself, the branch back, or a block before it whose other way stays in;
/// `latch` then jumps back), and no block outside going in but to `head`. None: another shape
/// (the shape check refuses it as a loop).
fn natural_loop(p: &Program, exits: &[LaneExit], head: usize, latch: usize) -> Option<Loop> {
    if p.blocks[head].preds.len() != 2 || p.blocks[head].preds.iter().filter(|&&q| q == latch).count() != 1 {
        return None;
    }
    let mut body = vec![head];
    let mut work = vec![latch];
    while let Some(x) = work.pop() {
        if body.contains(&x) {
            continue;
        }
        body.push(x);
        work.extend(p.blocks[x].preds.iter().copied());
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
    let [(exit, after)] = out[..] else { return None };
    let LaneExit::Branch { taken, not_taken, .. } = exits[exit] else { return None };
    let stay = if taken == after { not_taken } else { taken };
    if stay == after || (exit == latch) != (stay == head) || exit != latch && !matches!(exits[latch], LaneExit::Jump(h) if h == head) {
        return None;
    }
    body.sort_unstable();
    Some(Loop { latch, exit, stay, stay_on_taken: taken == stay, after, body, counted: false })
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
/// outside, left by one branch ([`Loop::exit`]), with one edge back to its first block. Its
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
}

/// The rounds after which the translation leaves a counted loop, per thread and entry: its
/// mesh programs' limit (`lower.rs` `iteration_limit`; a limit the switch names otherwise).
fn iteration_limit() -> u32 {
    match crate::emit::loop_limit() {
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
    root_srvs: BTreeSet<u8>,
    root_cbvs: BTreeSet<u8>,
    ud_dwords: u32,
    zero: Option<u32>,
    emitted: Vec<bool>,
    /// Uniform loops, by their first block ([`Loop`]). The shape takes a loop's last block as
    /// one that goes on to the block after the loop.
    loops: HashMap<usize, Loop>,
    /// The loops whose emission has begun.
    entered: HashSet<usize>,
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
    /// The HLSL type of the typed view `view` makes next.
    typed_ty: &'static str,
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

    /// The registers an instruction reads as operands, without EXEC.
    fn operands(&self, inst: &ir::Inst) -> Vec<Reg> {
        ir::operand_reads(self.p, inst)
            .into_iter()
            .filter(|r| !matches!(r, Reg::S(EXEC_LO) | Reg::S(EXEC_HI)))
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
            self.uniformity_pass(&assumed);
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
        let scalar = |r: Reg, v: Value| matches!(r, Reg::S(_) | Reg::Scc) && !matches!(r, Reg::S(EXEC_LO) | Reg::S(EXEC_HI)) && !self.is_mask(v);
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

    /// The loop first at `b` is left in every thread together, and its joins' values from its
    /// back edge are as uniform as the pass took them.
    fn loop_uniform(&self, b: usize) -> bool {
        let Some((latch, exit)) = self.loops.get(&b).map(|lp| (lp.latch, lp.exit)) else { return false };
        let LaneExit::Branch { when, .. } = self.exits[exit] else { return false };
        if !self.bool_uniform(when) {
            return false;
        }
        let Some(k) = self.p.blocks[b].preds.iter().position(|&q| q == latch) else { return false };
        self.p.blocks[b].phis.iter().all(|phi| match self.st.phi_masks.get(&phi.value) {
            Some(edges) => !self.phi_uni.contains(&phi.value) || self.bool_uniform(edges[k]),
            None => !self.uni.contains(&phi.value) || self.uni.contains(&phi.args[k]),
        })
    }

    fn uniformity_pass(&mut self, assumed: &HashSet<usize>) {
        let n = self.p.blocks.len();
        let mut together = vec![false; n];
        let groups: Vec<Value> = self.io_in.iter().filter(|(_, i)| **i == Input::MeshGroup).map(|(v, _)| *v).collect();
        self.uni.extend(groups);
        let params: Vec<Value> = self.params.keys().copied().collect();
        self.uni.extend(params);
        for &b in &self.order.clone() {
            let block = &self.p.blocks[b];
            // (a loop taken to be uniform: its back edge is taken as the pass goes, and checked
            // after it, `loop_uniform`)
            let latch = self.loops.get(&b).map(|lp| lp.latch);
            let back = |q: usize| Some(q) == latch && assumed.contains(&b);
            together[b] = b == 0
                || block.preds.iter().all(|&q| {
                    back(q)
                        || together[q]
                            && match self.exits[q] {
                                LaneExit::Jump(_) => true,
                                LaneExit::Branch { when, .. } => self.bool_uniform(when),
                                _ => false,
                            }
                });
            for phi in &block.phis {
                let forward = |k: usize| !back(block.preds[k]);
                if let Some(edges) = self.st.phi_masks.get(&phi.value) {
                    if together[b] && edges.iter().enumerate().all(|(k, &m)| !forward(k) || self.bool_uniform(m)) {
                        self.phi_uni.insert(phi.value);
                    }
                } else if together[b] && phi.args.iter().enumerate().all(|(k, a)| !forward(k) || self.uni.contains(a)) {
                    self.uni.insert(phi.value);
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let name = inst.name();
                let lane_dependent = name.starts_with("v_mbcnt")
                    || (name.contains("lane") && name != "v_readfirstlane_b32")
                    || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some())
                    || matches!(&inst.fields, Fields::Ds { .. });
                if lane_dependent || inst.writes.iter().any(|w| self.wf_reads.contains(&w.1)) {
                    continue;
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
                Atom::Uniform(v) => self.need_scc(v, work),
                Atom::Phi(v) => {
                    if self.need_mphi.insert(v) {
                        work.push(Need::MaskPhi(v));
                    }
                }
                Atom::Constant(_) => {}
                other => return no(format!("a lane mask the lifter cannot read ({other:?})")),
            }
        }
        Ok(())
    }

    /// The data operands of `inst` and the masks it reads as lane masks.
    fn need_operands(&mut self, s: Site, work: &mut Vec<Need>) -> R<()> {
        let inst = self.inst(s);
        let at = inst.machine.offset;
        match &inst.fields {
            Fields::Smem { .. } if self.lane_places.contains(&s) => {}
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
            Fields::Buffer { addr, soffset, offen, idxen, .. } => {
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
            Fields::Image { addr, .. } => {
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
                self.need_source(s, work)?;
                self.need_sampler(s, work)?;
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
                // (an accumulating instruction reads its destination too, which is no operand)
                if matches!(inst.name(), "v_fmac_f32" | "v_mac_f32")
                    && let Some(&(_, Some(acc))) = Self::outs(inst).first()
                {
                    self.need_value(acc, work);
                }
            }
        }
        if (is_valu(&inst.fields) || matches!(inst.fields, Fields::Buffer { .. } | Fields::Image { .. } | Fields::Flat { .. }))
            && let Some(g) = self.guard_of(s)
        {
            self.need_bool(g, work)?;
            for (_, old) in Self::outs(inst) {
                if let Some(o) = old {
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
            other => return no(format!("{at:#x}: a descriptor the lifter cannot follow ({})", kind_of(&other))),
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
        if let Some(m0) = self.alloc.as_ref().map(|a| a.m0) {
            self.need_value(m0, &mut work);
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
        if v.sdwa.is_some() {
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
        if rp.root != RootType::Table {
            return no(format!("{at:#x}: a descriptor read as numbers through {:?}", rp.root));
        }
        let used = self.used_kind(rp.user_data, a.offset / 4 + u32::from(first));
        let ui = self.inst(u);
        let un = ui.name();
        if un.contains("store") || un.contains("atomic") || used.is_some_and(|x| x.kind == ResourceType::Uav) {
            return no(format!("{at:#x}: a writable view's descriptor read as numbers"));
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
                        match self.used_kind(rp.user_data, dword).map(|u| u.kind) {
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
                        no(format!("{at:#x}: an untyped view picked from the heap by index"))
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
            other => no(format!("{at:#x}: a descriptor the lifter cannot follow ({})", kind_of(&other))),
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
            Setup::TypedHeap => (
                vec![format!("{ty} h{k} = ResourceDescriptorHeap[{}];", index(&format!("min(({addr}) >> 5u, TITLE_LIMIT)"), uniform))],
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
            View::Root { .. } | View::Raw { .. } | View::Constants { .. } => unreachable!(),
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
        let inst = self.inst(s);
        match &inst.fields {
            Fields::Sop { dst, src, imm } => self.salu(s, dst, src, *imm, data, scc),
            Fields::Valu(_) => self.valu(s, data, lane),
            Fields::Smem { .. } => self.smem(s),
            Fields::Buffer { .. } => self.buffer(s),
            Fields::Image { .. } => self.image(s),
            Fields::Flat { .. } => self.flat(s),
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
            "s_brev_b32" => (format!("reversebits({})", a(self, 0)?), None),
            "s_bcnt1_i32_b32" => (format!("countbits({})", a(self, 0)?), Some("nonzero".into())),
            "s_ff1_i32_b32" => (format!("firstbitlow({})", a(self, 0)?), None),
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
        if v.dpp.is_some() || v.clamp || v.omod != 0 {
            return no(format!("{at:#x}: {name} with DPP, clamp or an output modifier"));
        }
        if v.sdwa.is_some_and(|s| s.dst_sel != 6) {
            return no(format!("{at:#x}: {name}: an SDWA destination select"));
        }
        if let Some(rest) = name.strip_prefix("v_cmpx_").or(name.strip_prefix("v_cmp_")) {
            if !lane {
                return no(format!("{at:#x}: {name} read as a number"));
            }
            let c = self.compare(inst, rest)?;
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
        let ints = |l: &mut Self, n: usize| -> R<Vec<String>> { (0..n).map(|k| l.vsrc(inst, k)).collect() };
        let fl = |l: &mut Self, n: usize| -> R<Vec<String>> { (0..n).map(|k| l.fsrc(inst, k)).collect() };
        let mods = v.abs != 0 || v.neg != 0;
        let e: E = match name {
            "v_mov_b32" => E::U(if mods { self.fbits(inst, 0)? } else { ints(self, 1)?.remove(0) }),
            "v_readfirstlane_b32" => {
                let Some(Operand::Vector { reg, .. }) = v.src.first().copied() else {
                    return no(format!("{at:#x}: {name}"));
                };
                let x = inst.read(Reg::V(reg)).ok_or(Refused(format!("{at:#x}: {name}")))?;
                let own = inst.writes.iter().any(|w| self.wf_reads.contains(&w.1));
                if !own && !self.uni.contains(&x) {
                    return no(format!("{at:#x}: a first-lane read of a value the lanes may hold unlike"));
                }
                E::U(self.val(x))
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
            "v_cvt_f32_u32" => E::U(format!("asuint(float({}))", ints(self, 1)?[0])),
            "v_cvt_f32_i32" => E::U(format!("asuint(float(int({})))", ints(self, 1)?[0])),
            "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                let k = name.as_bytes()[name.len() - 1] - b'0';
                E::U(format!("asuint(float(({} >> {}u) & 0xffu))", ints(self, 1)?[0], 8 * k))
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
            "v_fma_f32" => {
                let o = fl(self, 3)?;
                E::F(format!("mad({}, {}, {})", o[0], o[1], o[2]))
            }
            "v_mad_f32" => {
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
            "v_rndne_f32" => E::F(format!("round({})", fl(self, 1)?[0])),
            _ => return no(format!("{at:#x}: {name}")),
        };
        let outs = Self::outs(inst);
        let [(w, old)] = outs[..] else {
            return no(format!("{at:#x}: {name}: {} results", outs.len()));
        };
        let expr = match e {
            E::U(x) => x,
            E::F(x) => {
                let t = self.temp();
                self.line(&format!("precise float f{t} = {x};"));
                format!("asuint(f{t})")
            }
        };
        match (guard, old) {
            (Some(g), Some(o)) => self.assign(w, &expr, Some((&g, o))),
            (Some(_), None) => return no(format!("{at:#x}: {name}: a guarded write with no old value")),
            (None, _) => self.assign(w, &expr, None),
        }
        Ok(())
    }

    /// `v_mul_legacy_f32` (+0 where a factor is ±0) in the form the translation gives it under
    /// the arm's switches (`lower.rs` `legacy_mul`, `bitcode/guards.rs`): a square or a product
    /// by a normal constant exactly; under `LARP_LEGACY_MUL_FAST=3` no guard unless a factor is
    /// a result that can be an infinity or a NaN; under `LARP_LEGACY_MUL_FAST` one compare of
    /// the product; else the compare of each factor.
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
        if k(v.src.first()).is_some_and(f32::is_normal) {
            return format!("({b} == 0.0f ? 0.0f : {a} * {b})");
        }
        if k(v.src.get(1)).is_some_and(f32::is_normal) {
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
        let at = inst.machine.offset;
        let (op, ty) = rest.rsplit_once('_').ok_or(Refused(format!("{at:#x}: v_cmp_{rest}")))?;
        match ty {
            "f32" => {
                let (a, b) = (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?);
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
            "u32" | "i32" => {
                let (mut a, mut b) = (self.vsrc(inst, 0)?, self.vsrc(inst, 1)?);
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
            words.extend(self.load(&view, &o, fixed_k, w, at as u32)?);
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
        if *lds || *tfe || format.is_some() {
            return no(format!("{at:#x}: {name} (LDS, tfe or a format of its own)"));
        }
        let (typed, n) = match name.strip_prefix("buffer_load_") {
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
        let view = self.view(s, typed)?;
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
                let raw = match self.descs.get(&s) {
                    Some(Source::Loaded { load, first }) => self
                        .scalar
                        .get(load)
                        .copied()
                        .and_then(|a| self.used_kind(self.native.layout[a.param].user_data, a.offset / 4 + u32::from(*first)))
                        .is_some_and(|u| u.stride == 1),
                    _ => false,
                };
                if !raw {
                    return no(format!("{at:#x}: a buffer read by index of a stride the lifter does not take"));
                }
                off = format!("{i} + {off}");
            }
            if let Some(Source::Built { address, .. }) = self.descs.get(&s).cloned() {
                if address.offset != 0 {
                    off = format!("{off} + {}", hex(address.offset));
                }
                if let Some(d) = address.dynamic {
                    off = format!("{off} + {}", self.val(d));
                }
            }
            self.load(&view, &format!("({off})"), None, n, at as u32)?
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
        match self.samplers.get(&s).cloned() {
            Some(Source::Constant(words)) => {
                let [w0, w1, w2, w3, ..] = words[..] else {
                    return no(format!("{at:#x}: an immediate sampler of {} words", words.len()));
                };
                // (`lower.rs` `point_rounds`: the translation may round such a sampler's
                // coordinates for some programs; the lifter does not)
                if w0 & (1 << 27) == 0 && w2 >> 20 & 0xF == 0 && w2 >> 26 & 3 <= 1 {
                    return no(format!("{at:#x}: an immediate point sampler"));
                }
                let Some(k) = self.shader.samplers.iter().position(|s| *s == [w0, w1, w2, w3]) else {
                    return no(format!("{at:#x}: an immediate sampler the translation does not declare"));
                };
                self.static_samplers.insert(k);
                Ok(format!("s{k}"))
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
                let key = format!("Sampler|{addr}");
                if let Some(View::Typed { handle }) = self.views.get(&key) {
                    return Ok(handle.clone());
                }
                let k = self.temp();
                let line = format!("SamplerState q{k} = SamplerDescriptorHeap[{}];", index(&format!("({addr}) >> 4u"), uniform));
                if self.at_entry(&addr) {
                    self.pre.push_str(&format!("    {line}\n"));
                    self.views.insert(key, View::Typed { handle: format!("q{k}") });
                } else {
                    self.line(&line);
                }
                Ok(format!("q{k}"))
            }
            Some(other) => no(format!("{at:#x}: a sampler the lifter cannot follow ({})", kind_of(&other))),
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
        let Fields::Image { data, addr, dmask, dim, unorm, a16, d16, tfe, lwe, .. } = &inst.fields else { unreachable!() };
        if *tfe || *lwe || *a16 || *d16 || *unorm {
            return no(format!("{at:#x}: {name} with tfe, lwe, 16-bit values or texel coordinates"));
        }
        let (level, gather) = match name {
            "image_sample_lz" => (false, false),
            "image_sample_l" => (true, false),
            "image_gather4_lz" => (false, true),
            _ => return no(format!("{at:#x}: {name}")),
        };
        let (ty, coords) = match (dim, gather) {
            (0, false) => ("Texture1D<float4>", 1usize),
            (1, _) => ("Texture2D<float4>", 2),
            (2, false) => ("Texture3D<float4>", 3),
            (4, false) => ("Texture1DArray<float4>", 2),
            // (`lower.rs` `array_kind`: a 2-D array, but for samples a program may name as a cube
            // array; gathers are never)
            (5, true) => ("Texture2DArray<float4>", 3),
            _ => return no(format!("{at:#x}: {name} of dimension {dim} (cubes and sampled 2-D arrays not yet)")),
        };
        let dmask = if *dmask == 0 { 1 } else { *dmask };
        if gather && dmask.count_ones() != 1 {
            return no(format!("{at:#x}: a gather of several channels"));
        }
        if gather
            && crate::emit::ports::gather_bits_raw()
            && matches!(self.samplers.get(&s), Some(Source::Constant(w)) if w.first().is_some_and(|w| w & 0x3F == 0x12))
        {
            // (`LARP_GATHER_BITS`: the translation may read such a gather's texels as bits)
            return no(format!("{at:#x}: a gather of a clamped sampler under LARP_GATHER_BITS"));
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
        let mut cs = Vec::new();
        for k in 0..coords + usize::from(level) {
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
            let f = ["GatherRed", "GatherGreen", "GatherBlue", "GatherAlpha"][dmask.trailing_zeros() as usize];
            self.line(&format!("float4 t{t} = {handle}.{f}({smp}, {coord});"));
        } else {
            self.line(&format!("float4 t{t} = {handle}.SampleLevel({smp}, {coord}, {lod});"));
        }
        for (k, (w, _)) in outs.iter().enumerate() {
            if self.need.contains(w) {
                let n = self.val(*w);
                self.line(&format!("{n} = asuint(t{t}.{});", ["x", "y", "z", "w"][chans[k] as usize]));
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

    fn export(&mut self, s: Site) -> R<()> {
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
            Target::Param { row, .. } => {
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
                continue; // no LDS (refused before): nothing for a barrier to order
            }
            self.emit_inst(s)?;
        }
        if self.alloc.as_ref().is_some_and(|a| a.at == b) {
            let (m0, at) = self.alloc.as_ref().map(|a| (a.m0, a.at)).expect("an allocation");
            let m = self.remat(m0, at, 0)?;
            self.line(&format!("uint _m0 = {m};"));
            self.line(&format!("_nv = min(_m0 & 0xfffu, {}u);", self.m.max_v));
            self.line(&format!("_np = min((_m0 >> 12u) & 0xfffu, {}u);", self.m.max_p));
            self.line("SetMeshOutputCounts(_nv, _np);");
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

    fn region(&mut self, from: usize, stop: usize) -> R<()> {
        let exit = self.p.blocks.len();
        let mut b = from;
        while b != stop {
            if b == exit {
                return Ok(());
            }
            if let Some(lp) = self.loops.get(&b).cloned()
                && self.entered.insert(b)
            {
                self.a_loop(b, &lp)?;
                self.edge(lp.exit, lp.after)?;
                b = lp.after;
                continue;
            }
            if self.emitted[b] {
                return no(format!("block {b} reached on two ways the lifter cannot nest"));
            }
            self.emitted[b] = true;
            self.block(b)?;
            match self.exits[b] {
                LaneExit::Jump(t) => {
                    self.edge(b, t)?;
                    b = t;
                }
                LaneExit::Branch { taken, not_taken, .. } if taken == not_taken => {
                    self.edge(b, taken)?;
                    b = taken;
                }
                LaneExit::Branch { when, taken, not_taken } => {
                    let j = self.ipdom[b];
                    let c = self.boolean(when)?;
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
                    b = j;
                }
                LaneExit::End => {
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
    fn a_loop(&mut self, b: usize, lp: &Loop) -> R<()> {
        let LaneExit::Branch { when, .. } = self.exits[lp.exit] else {
            return no(format!("block {}: a loop left by a block without a branch", lp.exit));
        };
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
        if lp.counted {
            self.line(&format!("if (!({stay} && {rounds} + 1u < {}u)) {{", iteration_limit()));
            self.line("    break;");
            self.line("}");
            self.line(&format!("{rounds} = {rounds} + 1u;"));
        } else {
            self.line(&format!("if (!({stay})) {{"));
            self.line("    break;");
            self.line("}");
        }
        if lp.exit != lp.latch {
            self.edge(lp.exit, lp.stay)?;
            self.region(lp.stay, lp.latch)?;
            if self.emitted[lp.latch] {
                return no(format!("block {} reached on two ways the lifter cannot nest", lp.latch));
            }
            self.emitted[lp.latch] = true;
            self.block(lp.latch)?;
        }
        let block = &self.p.blocks[b];
        let Some(k) = block.preds.iter().position(|&q| q == lp.latch) else {
            return no(format!("block {b}: a loop without its back edge"));
        };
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
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    fn file(&mut self, inputs: &str) -> String {
        let mut f = String::new();
        let rows = self.ud_dwords.max(self.shader.user_data_dwords()).div_ceil(4).max(1);
        let _ = writeln!(f, "// Lifted by AUTOREWRITE-2 (crates/larp-shader/src/emit/buffer_tests/gpu/lift.rs) from the");
        let _ = writeln!(f, "// console program's SSA; not by hand. Bindings: the translation's lists interface.");
        let _ = writeln!(f, "// {} threads (wave{}), at most {} vertices and {} triangles.", self.m.threads, self.wave, self.m.max_v, self.m.max_p);
        let _ = writeln!(f, "{}", self.signature);
        let _ = writeln!(f, "#include \"view_heap_layout.hlsli\"\n");
        let _ = writeln!(f, "cbuffer UserData : register(b0, space0) {{ uint4 ud[{rows}]; }}");
        if self.tables {
            let _ = writeln!(f, "ByteAddressBuffer lists : register(t252, space1);");
        }
        if self.shifts {
            let _ = writeln!(f, "ByteAddressBuffer shifts : register(t253, space1);");
        }
        for s in &self.root_srvs {
            let _ = writeln!(f, "ByteAddressBuffer root{s} : register(t{s}, space1);");
        }
        for s in &self.root_cbvs {
            let _ = writeln!(f, "cbuffer Rows{s} : register(b{s}, space1) {{ uint4 rows{s}[4096]; }}");
        }
        for k in &self.static_samplers {
            let _ = writeln!(f, "SamplerState s{k} : register(s{k}, space0);");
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
        let _ = writeln!(f, "uint bfe_s(uint a, uint b) {{ uint at = b & 31u, n = (b >> 16u) & 127u; return n == 0u ? 0u : (at + n >= 32u ? a >> at : (a >> at) & ((1u << n) - 1u)); }}");
        let _ = writeln!(f, "uint bfe_v(uint a, uint b, uint c) {{ return (a >> (b & 31u)) & ((1u << (c & 31u)) - 1u); }}");
        let _ = writeln!(f, "#ifdef LEGACY_FAST");
        let _ = writeln!(f, "float mul_legacy(float a, float b) {{ precise float p = a * b; return p; }}");
        let _ = writeln!(f, "#else");
        let _ = writeln!(f, "float mul_legacy(float a, float b) {{ precise float p = a * b; return (a == 0.0f || b == 0.0f) ? 0.0f : p; }}");
        let _ = writeln!(f, "#endif");
        let _ = writeln!(f, "float legacy_fast(float a, float b) {{ precise float p = a * b; return (p == 0.0f || p != p) ? 0.0f : p; }}");
        let _ = writeln!(f, "float mac(float a, float b, float c) {{ precise float p = a * b; precise float r = p + c; return r; }}");
        let _ = writeln!(f, "\nstruct Vertex\n{{");
        for o in &self.outs {
            let ty = if o.count == 1 { o.ty.to_owned() } else { format!("{}{}", o.ty, o.count) };
            let sem = if o.system == 1 { "SV_Position".to_owned() } else { format!("{}{}", o.semantic, o.index) };
            let _ = writeln!(f, "    {ty} {} : {sem};", o.field);
        }
        let _ = writeln!(f, "}};\n");
        let _ = writeln!(f, "[numthreads({}, 1, 1)]", self.m.threads);
        let _ = writeln!(f, "[outputtopology(\"triangle\")]");
        let _ = writeln!(
            f,
            "void main(uint _t : SV_GroupIndex, uint3 _gid : SV_GroupID, out vertices Vertex verts[{}], out indices uint3 tris[{}])\n{{",
            self.m.max_v, self.m.max_p
        );
        let _ = writeln!(f, "    uint _lane = _t & {}u;", self.wave - 1);
        if let Some(z) = self.zero {
            let _ = writeln!(f, "    uint _zero = ud[{}][{}];", z / 4, z % 4);
        }
        let _ = writeln!(f, "    uint _nv = 0u, _np = 0u;");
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
fn lift(bytes: &[u8], list: bool) -> R<(String, Vec<u8>)> {
    crate::emit::set_host_max_wave(32);
    crate::emit::set_host_nvidia(true);
    crate::emit::set_host_native_fp16(true);
    let c = Container::parse(bytes).map_err(|e| Refused(format!("not a container: {e:?}")))?;
    let native = crate::emit::translated_program(&c).map_err(|e| Refused(format!("{e:?}")))?;
    if native.stage != HwStage::Ms {
        return no(format!("not a mesh program ({:?})", native.stage));
    }
    let StageIo::Ms(ms) = &native.io else {
        return no("a mesh program without mesh stage data");
    };
    if ms.topology != 2 {
        return no(format!("topology {} (triangles only)", ms.topology));
    }
    if let Some(o) = ms.outputs.iter().find(|o| o.fp16 || o.pack2 || o.param & 0x80 != 0) {
        return no(format!("a 16-bit or per-primitive output (param {})", o.param));
    }
    let shader = crate::emit::translate_with_lists(bytes).map_err(|e| Refused(format!("not translated: {e:?}")))?;
    let (outs, signature) = outputs(&shader)?;
    let p = crate::spill::build(&native).map_err(|e| Refused(format!("no SSA: {e:?}")))?;
    let st = crate::structure::structure(&p).map_err(|e| Refused(format!("not structured: {e:?}")))?;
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
    }
    if !st.left.is_empty() || !st.revived.is_empty() || !st.leaks.is_empty() || !st.wide.is_empty() {
        return no("a structurisation with skipped regions or wave-wide branches");
    }
    if !res.bvh.is_empty() {
        return no("a ray test");
    }
    let n = p.blocks.len();
    let mut l = L {
        p: &p,
        st: &st,
        native: &native,
        shader: &shader,
        m: Mesh { threads: ms.threads, max_v: ms.max_vertices, max_p: ms.max_primitives, stride: mesh_stride(&c, ms) },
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
        root_srvs: BTreeSet::new(),
        root_cbvs: BTreeSet::new(),
        ud_dwords: 0,
        zero: None,
        emitted: vec![false; n],
        loops: HashMap::new(),
        entered: HashSet::new(),
        temp: 0,
        alias: HashMap::new(),
        pre: String::new(),
        views: HashMap::new(),
        outs,
        signature,
        entry_handles: HashSet::new(),
        early: HashMap::new(),
        exits: st.exits.clone(),
        wf_true: HashSet::new(),
        wf_reads: res.waterfall.reads.iter().copied().collect(),
        samplers: res.descriptors.iter().filter(|d| d.role == Role::Sampler).map(|d| (d.site, d.source.clone())).collect(),
        static_samplers: BTreeSet::new(),
        typed_ty: "Buffer<float4>",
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
            if matches!(inst.fields, Fields::Ds { .. }) {
                return no(format!("{:#x}: LDS (group memory)", inst.machine.offset));
            }
            if matches!(inst.fields, Fields::Vintrp { .. }) || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_") {
                return no(format!("{:#x}: {name} (flat or interpolation)", inst.machine.offset));
            }
            if matches!(inst.fields, Fields::Image { .. }) && !matches!(name, "image_sample_lz" | "image_sample_l" | "image_gather4_lz") {
                return no(format!("{:#x}: {name} (an image access the lifter does not take yet)", inst.machine.offset));
            }
            if name.starts_with("buffer_store") || name.starts_with("buffer_atomic") || name.starts_with("s_store") || name.starts_with("s_atomic") {
                return no(format!("{:#x}: a memory write ({name})", inst.machine.offset));
            }
        }
    }
    // the shape: successors, post-dominators, dominators; no loop
    for &s in &res.waterfall.compares {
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
        if let Some(head) = head
            && let Some(mut lp) = natural_loop(&p, &l.exits, head, b)
        {
            // (`lower.rs`: every loop's rounds are counted but those of a loop counting to a
            // literal; a latch of its own is counted by the branch before it under
            // `LARP_LOOP_EXIT`, else at the latch, whose limit ends the program)
            let reached = |q: usize| rpo[q] != usize::MAX && rpo[head] <= rpo[q];
            lp.counted = crate::emit::counted::Counted::new(&p).passes(head, reached).is_none();
            if lp.counted && lp.exit != lp.latch && !(crate::emit::loop_exit() && lp.stay == lp.latch && p.blocks[lp.latch].preds == [lp.exit]) {
                return no(format!("a loop the translation ends the program in at its limit (block {head})"));
            }
            succ[b] = vec![lp.after];
            l.loops.insert(head, lp);
            // (the latch's way on stands for the loop's way out, wherever the order put it)
            continue;
        }
        for &t in &succ[b] {
            if t < n && rpo[t] != usize::MAX && rpo[b] != usize::MAX && rpo[t] <= rpo[b] {
                return no(format!("a loop (block {b} back to {t})"));
            }
        }
    }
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
    for (&h, lp) in &l.loops {
        if lp.body.iter().any(|&x| !l.dominates(h, x)) {
            return no(format!("a loop entered other than at its first block ({h})"));
        }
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
    l.uniformity();
    let mut loops: Vec<usize> = l.loops.keys().copied().collect();
    loops.sort_unstable();
    for b in loops {
        // (threads that may leave apart: each runs the loop on its own, as the translation
        // has them, so a scalar value made in it, the wave's on the console, may differ after it)
        if !l.loop_uniform(b)
            && let Some(v) = l.scalar_out(&l.loops[&b])
        {
            return no(format!("a loop whose threads may leave it apart hands %{} on (block {b})", v.0));
        }
        let body = l.loops[&b].body.clone();
        if body.iter().any(|&x| l.alloc.as_ref().is_some_and(|a| a.at == x) || l.exports.keys().any(|s| s.0 == x) || x == site.0) {
            return no(format!("a loop that exports or sets the counts (block {b})"));
        }
    }
    l.needs()?;
    // the user-data row the host keeps 0 (NVIDIA)
    if let Some(z) = shader.user_data.iter().find(|u| u.root == RootType::Other(crate::emit::USER_ZERO)) {
        l.zero = Some(z.index);
        l.ud_dwords = l.ud_dwords.max(z.index + 1);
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
    Ok((l.file(&inputs), shader.dxil.clone()))
}

#[test]
#[ignore = "AUTOREWRITE-2: tools/same/lift.sh runs it, a program a run"]
fn lift_programs() {
    let container = env("LARP_LIFT_CONTAINER").expect("LARP_LIFT_CONTAINER: the program's container");
    let name = std::path::Path::new(&container).file_stem().unwrap_or_default().to_string_lossy().into_owned();
    let bytes = std::fs::read(&container).unwrap_or_else(|e| panic!("{container}: {e}"));
    match lift(&bytes, env("LARP_LIFT_LIST").as_deref() == Some("1")) {
        Ok((hlsl, translation)) => {
            if let Some(out) = env("LARP_LIFT_OUT") {
                std::fs::write(&out, hlsl).unwrap_or_else(|e| panic!("{out}: {e}"));
                let t = format!("{}.translation.dxil", out.trim_end_matches(".hlsl"));
                std::fs::write(&t, translation).unwrap_or_else(|e| panic!("{t}: {e}"));
            }
            println!("\nLIFT-RESULT\t{name}\tLIFTED\t");
        }
        Err(Refused(why)) => println!("\nLIFT-RESULT\t{name}\tREFUSED\t{why}"),
    }
}
