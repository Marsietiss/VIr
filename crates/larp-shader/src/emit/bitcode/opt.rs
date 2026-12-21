//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::hash::{Hash, Hasher};

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef,
    V, for_each_operand, pred, successors,
};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};

// `LARP_VODKA_PASSES` (`emit::ports::vodka_passes`); off, nothing in it runs.
mod vodka;

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;
/// Not in [`ALL`], never set by `LARP_SHADER_OPT`: `LARP_XLATE_LOADS=wide`
/// (`crate::emit::xcost`; ported from the open upstream pull request 3145,
/// `coalesce_raw_loads`, GPL-3.0-or-later): one-dword raw reads of one read-only view
/// at adjacent places in one block, with no write between them, read as one read of
/// up to four dwords. D3D bounds each dword of a raw read on its own (an out-of-bounds
/// dword reads 0), so the wide read gives each dword what its own read gave.
pub const WIDE: u32 = 128;
/// Not in [`ALL`]: `LARP_XLATE_LOADS=dom` (pull request 3145, `DOM_LOADS`): a raw
/// read of a read-only view gives the result of the same read in a block above it
/// when no write (a store, an atomic, a barrier) lies on any path between them
/// ([`Module::memory_regions`]): [`LOADS`] across blocks, under the same reasoning
/// (another thread's unsynchronised store may fall before both reads).
pub const DOM_LOADS: u32 = 256;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    pub native_low_precision: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
#[derive(Debug)]
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts` and `types`, with backward-shift
/// deletion (zero tombstones, zero `Key`/`Vec<V>` heap allocations).
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[inline]
fn inst_key_hash(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<u64> {
    let inst = &insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            // Integer sums, products and bit operations whichever way round;
            // float ones as written (which NaN an operation of two NaNs gives
            // is the hardware's choice by operand).
            let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            h.add(2);
            h.add(u64::from(*p));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            for a in args {
                a.hash(&mut h);
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[inline]
fn inst_key_eq(insts: &[Inst], types: &[TypeDef], a_idx: u32, b_idx: u32) -> bool {
    let ia = &insts[a_idx as usize];
    let ib = &insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = matches!(op1, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ia.ty.0 as usize], TypeDef::Int(_));
            let c2 = matches!(op2, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ib.ty.0 as usize], TypeDef::Int(_));
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => p1 == p2 && x1 == x2 && y1 == y2,
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => f1 == f2 && args1 == args2,
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(&mut self, insts: &[Inst], types: &[TypeDef], i: u32) -> Lookup {
        let Some(hash) = inst_key_hash(insts, types, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(insts, types, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            debug_assert_ne!(cur, EMPTY_SLOT, "InstSet::remove of absent entry");
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// Precomputed per-function flags for [`Module::merge`]'s [`FIXED`] pass so
/// instruction loops compare integer IDs instead of matching `dx.op.` strings.
struct FixedFuncs {
    buf_load: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    Other,
    Wave,
    Heap,
    Atomic64,
    TypedLoad,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
pub(super) struct Tree {
    pub(super) order: Vec<usize>,
    pub(super) children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    pub(super) preds: Vec<Vec<usize>>,
    /// Per block: its immediate dominator (the entry's is itself; a block
    /// not reached has `usize::MAX`). `LARP_CUT_LICM` (the fork's #4536).
    pub(super) idom: Vec<usize>,
}

// `LARP_CUT_LICM`: ported from the vfrcp fork's #4536 (GPL-3.0), behind the switch.
/// Whether block `a` dominates block `b` in the tree of `idom`.
pub(super) fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    if idom.get(a).is_none_or(|&d| d == usize::MAX) {
        return false;
    }
    loop {
        if b == a {
            return true;
        }
        match idom.get(b) {
            Some(&d) if d != usize::MAX && b != 0 => b = d,
            _ => return false,
        }
    }
}

/// A natural loop: its header and the blocks that reach a back edge to it
/// without passing it.
pub(super) struct NaturalLoop {
    pub(super) header: usize,
    pub(super) in_loop: Vec<bool>,
    size: usize,
}

/// `LARP_CUT_LICM`: the cheap instructions (neither calls nor loads) moved out of
/// one loop at most: each holds a register for the whole loop.
const LICM_CHEAP: usize = 32;

/// `LARP_CUT_LICM`: the rows of 16 bytes a constant buffer can hold
/// (`D3D12_REQ_CONSTANT_BUFFER_ELEMENT_COUNT`). A row at a constant index
/// below it may be read before the branch that guarded it.
const CBUFFER_ROWS: u64 = 4096;

/// `LARP_LICM_PRESSURE` / `LARP_DOM_PRESSURE` (translator audit P1 / P2): whether the
/// pressure accounting runs and whether it decides. `Count` (tests only) estimates and
/// records without refusing anything: the module is that of `Off`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Gate {
    Off,
    #[cfg_attr(not(test), allow(dead_code))]
    Count,
    On,
}

#[cfg(test)]
thread_local! {
    /// Tests only: the gates of [`pressure_gates`] on this thread, in place of the switches.
    static GATES: std::cell::Cell<Option<(Gate, Gate)>> = const { std::cell::Cell::new(None) };
    /// What the accounting found on this thread since the last [`take_pressure`].
    static FOUND: std::cell::RefCell<Pressure> = std::cell::RefCell::new(Pressure::default());
}

/// Tests only: while alive, [`pressure_gates`] gives `(licm, dom)` on this thread.
#[cfg(test)]
pub(crate) struct GateOverride(Option<(Gate, Gate)>);

#[cfg(test)]
impl GateOverride {
    pub(crate) fn set(licm: Gate, dom: Gate) -> Self {
        Self(GATES.replace(Some((licm, dom))))
    }
}

#[cfg(test)]
impl Drop for GateOverride {
    fn drop(&mut self) {
        GATES.set(self.0);
    }
}

/// The gates of the program being translated: (`LARP_LICM_PRESSURE`, `LARP_DOM_PRESSURE`),
/// each `1` on (keyed by `by_hash::rules_for`) or off.
pub(crate) fn pressure_gates() -> (Gate, Gate) {
    #[cfg(test)]
    if let Some(g) = GATES.get() {
        return g;
    }
    use crate::emit::by_hash;
    let gate = |flag| if by_hash::own(flag) { Gate::On } else { Gate::Off };
    (gate(by_hash::LICM_PRESSURE), gate(by_hash::DOM_PRESSURE))
}

/// `LARP_LICM_PRESSURE`: the most 32-bit words the hoists out of one loop may add to the
/// values live through it, net of the operands they leave unread in it. The 16 values a loop
/// may hold for the next step under `LARP_LOOP_PREFETCH=3`: one budget for values held round
/// a loop. A hard cap on a DXIL-level estimate, not a model of the driver's allocator.
pub(super) const LICM_WORDS: i64 = super::latency::PREFETCH_BUDGET as i64;

/// `LARP_DOM_PRESSURE`: the live words (DXIL values, [`Module::sink_width`]) on a stretch of
/// blocks past which a reread in another block is kept rather than holding the earlier read's
/// components through it. GUESS (not measured): 128 registers a thread is the 16-warp step of
/// the RTX 5080's register file; the fog gathers sit at 160-168 driver registers
/// (GPU-RECOMPILE-2), their DXIL peaks at 150-240 values.
pub(super) const DOM_HIGH: u32 = 128;

/// What the pressure accounting found (each candidate counted once, by its last outcome).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Pressure {
    /// `LARP_CUT_LICM`: loops with a legal candidate, and the words live through them when
    /// first met (summed over those loops).
    pub loops: u32,
    pub base: u64,
    /// Hoists admitted and the words they add to what is live through their loops (net).
    pub hoisted: u32,
    pub hoist_words: i64,
    /// Hoists refused by the budget, and the words each would have added when last weighed.
    pub refused: u32,
    pub refused_words: i64,
    /// Dominated rereads (`LARP_XLATE_LOADS=dom`, and `FIXED`'s buffer reads): given the
    /// earlier read's value in the same block (never weighed), in another block (and the
    /// words that now live from the earlier read to it), kept (and the words they would hold).
    pub local: u32,
    pub reused: u32,
    pub reuse_words: i64,
    pub kept: u32,
    pub kept_words: i64,
    /// Of `reused` / `kept`: those `FIXED` met (the rest `DOM_LOADS`).
    pub fixed: u32,
    /// The most live words on a stretch a reuse in another block would cross.
    pub peak: u32,
}

impl Pressure {
    fn add(&mut self, o: &Pressure) {
        self.loops += o.loops;
        self.base += o.base;
        self.hoisted += o.hoisted;
        self.hoist_words += o.hoist_words;
        self.refused += o.refused;
        self.refused_words += o.refused_words;
        self.local += o.local;
        self.reused += o.reused;
        self.reuse_words += o.reuse_words;
        self.kept += o.kept;
        self.kept_words += o.kept_words;
        self.fixed += o.fixed;
        self.peak = self.peak.max(o.peak);
    }
}

static PRESSURE_TOTAL: std::sync::Mutex<Option<Pressure>> = std::sync::Mutex::new(None);

/// What the pressure accounting found since the start, over every program it ran on (for an
/// end-of-load line; no log reads it yet).
#[allow(dead_code)]
pub(crate) fn pressure_totals() -> Pressure {
    PRESSURE_TOTAL.lock().ok().and_then(|p| p.clone()).unwrap_or_default()
}

/// Tests only: what the accounting found on this thread since the last call (every form of
/// every program translated here in between).
#[cfg(test)]
pub(crate) fn take_pressure() -> Pressure {
    FOUND.take()
}

/// One `optimise` call's accounting: per loop header the words added and those live through
/// it when first met; per hoist (loop header, instruction) and per reread its last outcome
/// `(admitted, words[, met by FIXED])`.
#[derive(Default)]
struct Ledger {
    words: FxHashMap<usize, i64>,
    base: FxHashMap<usize, u64>,
    hoists: FxHashMap<(usize, u32), (bool, i64)>,
    rereads: FxHashMap<u32, (bool, i64, bool)>,
    local: u32,
    peak: u32,
}

impl Ledger {
    fn found(&self) -> Pressure {
        let mut p = Pressure {
            loops: self.base.len() as u32,
            base: self.base.values().sum(),
            local: self.local,
            peak: self.peak,
            ..Pressure::default()
        };
        for &(admitted, words) in self.hoists.values() {
            if admitted {
                p.hoisted += 1;
                p.hoist_words += words;
            } else {
                p.refused += 1;
                p.refused_words += words;
            }
        }
        for &(admitted, words, fixed) in self.rereads.values() {
            if admitted {
                p.reused += 1;
                p.reuse_words += words;
            } else {
                p.kept += 1;
                p.kept_words += words;
            }
            p.fixed += u32::from(fixed);
        }
        p
    }
}

/// The accounting's view of the module as it stands: each value's readers and block, and per
/// block the values live on entry and the words they take.
struct PView {
    users: Vec<Vec<u32>>,
    home: Vec<usize>,
    live_in: Vec<super::sink::Bits>,
    words: Vec<u32>,
}

/// `LARP_CUT_LICM`: whether a call with an effect may end the lane's run, so that
/// what follows it is not run on every entry into its loop: a discard, and
/// any call but a barrier, an output or a store to a resource.
fn may_end_lane(f: &Func) -> bool {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    !(name == "barrier"
        || name.starts_with("storeOutput")
        || name.starts_with("storeVertexOutput")
        || name.starts_with("storePrimitiveOutput")
        || matches!(name, "emitIndices" | "setMeshOutputCounts" | "emitStream" | "cutStream")
        || name.starts_with("bufferStore")
        || name.starts_with("rawBufferStore")
        || name.starts_with("textureStore")
        || name.starts_with("atomicBinOp")
        || name.starts_with("atomicCompareExchange"))
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
pub(super) fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
}

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
        }
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
pub(super) fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        // `LARP_XLATE_LOADS`; unset, `passes` is as given.
        let loads = crate::emit::xcost::xlate_loads();
        let mut passes = passes;
        if loads & crate::emit::xcost::LOADS_WIDE != 0 {
            passes |= WIDE;
        }
        if loads & crate::emit::xcost::LOADS_DOM != 0 {
            passes |= DOM_LOADS;
        }
        let effects = (passes & (FOLD | REUSE | FACTS | LOADS | FIXED | DEAD | DOM_LOADS | WIDE) != 0)
            .then(|| self.effects());
        let mut dead_clean = false;
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | DOM_LOADS | WIDE) != 0 {
            let effects = effects.as_deref().expect("effects computed");
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            // `LARP_CUT_LICM`: per loop header, the cheap instructions moved out of it so
            // far; `licm_loops` becomes `false` once no natural loop is left unless
            // `prune` removes an edge in a later round. Off, nothing here runs.
            let licm_on = crate::emit::xcost::cut(crate::emit::xcost::CUT_LICM);
            let mut licm_loops = licm_on;
            let mut licm_cheap = FxHashMap::<usize, usize>::default();
            // `LARP_LICM_PRESSURE` / `LARP_DOM_PRESSURE`; off, nothing of it runs.
            let (licm_gate, dom_gate) = pressure_gates();
            let licm_gate = if licm_on { licm_gate } else { Gate::Off };
            let mut ledger = Ledger::default();
            for _ in 0..4 {
                let mut changed = self.merge(passes, effects, dom_gate, &mut ledger);
                let mut reached = None;
                if passes & FOLD != 0 {
                    changed |= self.retype_float_phis();
                    let pruned = self.prune();
                    if pruned && licm_on {
                        licm_loops = true;
                    }
                    changed |= pruned;
                    if changed {
                        dead_clean = false;
                    }
                    if passes & DEAD != 0 && !dead_clean {
                        // Drop dead ALU and unread phis first so dead diamonds
                        // become empty trampolines for `simplify_cfg`.
                        // `LARP_PROVEN_READS` (upstream #550): what dropped code leaves is
                        // looked at once more.
                        let proven = crate::emit::ports::proven_reads();
                        let held = |m: &Self| m.blocks.iter().map(|b| b.body.len()).sum::<usize>();
                        let before = if proven { held(self) } else { 0 };
                        reached = Some(self.drop_dead_insts(effects));
                        changed |= proven && held(self) != before;
                        dead_clean = true;
                    }
                    let simplified = self.simplify_cfg(reached);
                    if simplified {
                        dead_clean = false;
                    }
                    changed |= simplified;
                } else if changed {
                    dead_clean = false;
                }
                // `LARP_VODKA_PASSES` (`opt/vodka.rs`); off, nothing here runs. What its
                // passes replace is left unread: the dead pass runs again.
                let vodka = crate::emit::ports::vodka_passes();
                if vodka != 0 && self.vodka_round(vodka) {
                    changed = true;
                    dead_clean = false;
                }
                if passes & WIDE != 0 {
                    // The joined reads leave the old ones unread: the dead pass runs again.
                    if self.coalesce_raw_loads(None) {
                        changed = true;
                        dead_clean = false;
                    }
                }
                // Moving an instruction leaves what is dead as it was.
                if licm_loops {
                    match self.licm(effects, &mut licm_cheap, licm_gate, &mut ledger) {
                        Some(moved) => changed |= moved,
                        None => licm_loops = false,
                    }
                }
                if !changed {
                    break;
                }
            }
            if licm_gate != Gate::Off || dom_gate != Gate::Off {
                let found = ledger.found();
                if let Ok(mut total) = PRESSURE_TOTAL.lock() {
                    total.get_or_insert_with(Pressure::default).add(&found);
                }
                #[cfg(test)]
                FOUND.with_borrow_mut(|p| p.add(&found));
            }
        }
        // `LARP_VIEW_BASES` (`bitcode/bases.rs`, DRAW-TIME-1); off, nothing here runs. The
        // places it no longer reads are left unread: the dead pass runs again.
        if loads & crate::emit::xcost::LOADS_BASES != 0 {
            let join = loads & crate::emit::xcost::LOADS_BASE_JOINS != 0 && crate::emit::lower::smem_rows_host();
            let plant = crate::emit::xcost::spec_test_bits() & crate::emit::xcost::SPEC_PLANT != 0;
            let found = self.view_bases(join, plant);
            crate::emit::xcost::count_view_bases(&found);
            if found.based > 0 {
                dead_clean = false;
            }
        }
        // `LARP_ROW_JOINS` (`bitcode/rows.rs`, CARD-NATIVE-1); off, nothing here runs. The
        // places and reads it joined are left unread: the dead pass runs again.
        if loads & crate::emit::xcost::LOADS_ROWS != 0 && crate::emit::lower::smem_rows_host() {
            let plant = crate::emit::xcost::spec_test_bits() & crate::emit::xcost::SPEC_PLANT != 0;
            let found = self.row_joins(plant);
            crate::emit::xcost::count_row_joins(&found);
            if found.pieces > 0 {
                dead_clean = false;
            }
        }
        // `LARP_LEGACY_MUL_PROVE` (`bitcode/legacy.rs`); off, nothing here runs.
        // A guard it leaves out has its compares unread: the dead pass runs again.
        if crate::emit::xcost::legacy_mul_prove() && self.prove_legacy_muls().proven > 0 {
            dead_clean = false;
        }
        // `LARP_MAXMIN_PROVE` / `LARP_CLAMP_PROVE` (`bitcode/spec.rs`, GPU-RECOMPILE-1); off,
        // nothing here runs. A fix or clamp left out leaves its compare unread: dead pass again.
        if crate::emit::xcost::maxmin_prove() && self.prove_maxmin_fixes().proven > 0 {
            dead_clean = false;
        }
        if loads & crate::emit::xcost::LOW_HALF != 0 && self.strip_half_packing() != 0 {
            dead_clean = false;
        }
        if self.cut2_0144() != 0 { dead_clean = false; } // `LARP_CUT2_0144` (`bitcode/cut2_0144.rs`)
        if self.reg_budget_plant() != 0 { dead_clean = false; } // tests only: `LARP_REG_BUDGET`'s planted form
        if let l @ 1.. = super::cut2_3b8e::level(crate::emit::by_hash::current_hash()) { if self.cut2_3b8e_hoist(l) != 0 { dead_clean = false; } }
        if crate::emit::xcost::clamp_prove() && self.prove_clamps().proven > 0 {
            dead_clean = false;
        }
        use crate::emit::by_hash;
        if by_hash::own(by_hash::LIVERY) {
            let (seen, folded) = self.repeated_masks(true);
            #[cfg(test)]
            eprintln!("livery masks {:016x}: {seen} sites, {folded} folded", by_hash::current_hash());
            let _ = seen;
            if folded != 0 { dead_clean = false; }
        }
        if crate::emit::xcost::cut(crate::emit::xcost::CUT_MASK) && self.prove_masks() {
            dead_clean = false;
        }
        // `LARP_UNIFORM` (`bitcode/uniform.rs`, GPU-RECOMPILE-1); off, nothing here runs. It
        // may declare `waveReadLaneFirst`: the dead pass then reads the effects afresh.
        let mut declared = false;
        if crate::emit::xcost::uniform_recover() {
            let funcs = self.funcs.len();
            if self.uniform_recover().changed() {
                dead_clean = false;
            }
            declared = self.funcs.len() != funcs;
        }
        // GPU-RECOMPILE-2 (`bitcode/latency.rs`, `bitcode/remat.rs`); off, nothing here runs.
        // Each leaves the reads or values it made again unread: the dead pass runs again.
        // `LARP_SINK` first: values moved down to their readers; `LARP_LOAD_SPEC` may then
        // issue a guarded read above its branch again (the latency trade, chosen per program
        // by `LARP_RECOMPILE=best`).
        if crate::emit::xcost::sink_code_runs() {
            let plant = crate::emit::xcost::spec_test_bits() & crate::emit::xcost::SPEC_PLANT != 0;
            let s = self.sink(crate::emit::xcost::sink_forms(), plant);
            if s.sunk + s.moved > 0 {
                dead_clean = false;
            }
        }
        // TITLE-COMPUTE (`bitcode/group.rs`); off, nothing here runs. A read moved out of a loop
        // leaves its address there unread: the dead pass runs again.
        if crate::emit::xcost::group_code_runs() {
            let group = crate::emit::xcost::xlate_loads();
            let plant = crate::emit::xcost::spec_test_bits() & crate::emit::xcost::SPEC_PLANT != 0;
            let past_writes = group & crate::emit::xcost::LOADS_LOOP2 != 0;
            if (past_writes || group & crate::emit::xcost::LOADS_LOOP != 0) && self.loop_reads(plant, past_writes) > 0 {
                dead_clean = false;
            }
            if group & crate::emit::xcost::LOADS_MEET != 0 {
                self.drop_meetings(plant);
            }
        }
        if crate::emit::xcost::latency_code_runs() {
            let plant = crate::emit::xcost::spec_test_bits() & crate::emit::xcost::SPEC_PLANT != 0;
            if crate::emit::xcost::load_spec() && self.load_spec(plant).moved > 0 {
                dead_clean = false;
            }
            // a read made for the next step makes its components phis, whose dependent
            // reads can then be made for the next step too: up to three rounds
            let form = crate::emit::xcost::loop_prefetch_form();
            if form != 0 {
                // form 3 keeps to its register budget: one round (a later round would add more)
                for _ in 0..(if form >= 3 { 1 } else { 3 }) {
                    if self.loop_prefetch(plant, form).moved == 0 {
                        break;
                    }
                    dead_clean = false;
                }
            }
        }
        if self.cut2_de41() > 0 { dead_clean = false; } // LARP_CUT2_DE41 (bitcode/cut2_de41.rs)
        if self.cut2_d4f7() > 0 { dead_clean = false; } // LARP_CUT2_D4F7 (bitcode/cut2_d4f7.rs)
        if self.loop_ver() > 0 { dead_clean = false; } // LARP_LOOP_VER (bitcode/loop_ver.rs)
        if crate::emit::xcost::remat_code_runs() {
            let plant = crate::emit::xcost::spec_test_bits() & crate::emit::xcost::SPEC_PLANT != 0;
            if self.remat(crate::emit::xcost::remat_forms(), plant).made > 0 {
                dead_clean = false;
            }
        }
        // `LARP_CUT2_D4FX` (`bitcode/cut2_d4fx.rs`); off, nothing here runs. New instructions: the
        // dead pass reads the effects afresh.
        if self.cut2_d4fx() > 0 { dead_clean = false; declared = true; }
        // the site tap of `LARP_CUT_BFE` (tests, UNNEEDED-WORK-1): in every arm, before the fold
        #[cfg(test)]
        if crate::emit::xcost::site_tapped(crate::emit::xcost::CUT_BFE) && self.tap_bit_fields() {
            dead_clean = false;
            declared = true;
        }
        if crate::emit::xcost::cut(crate::emit::xcost::CUT_BFE) && self.fold_bit_fields() {
            dead_clean = false;
            declared = true;
        }
        if crate::emit::xcost::cut(crate::emit::xcost::CUT_BARRIERS) && self.drop_barriers() {
            dead_clean = false;
        }
        // `LARP_MESH_LOOP_READS` (DRAW-TIME-1); off, nothing here runs. Moved instructions
        // are read as before: nothing new is dead.
        if let Some(plant) = self.reads_once {
            let effects = self.effects();
            let moved = self.loop_reads_once(&effects, plant);
            crate::emit::xcost::count_loop_reads(moved);
        }
        // `LARP_WATERFALL_FLAT` (`bitcode/waterfall.rs`); off, nothing here runs. Before the
        // prelude, so that both copies of a group's loop have the straight form.
        if self.waterfall_flat_now() {
            dead_clean = false;
        }
        // `LARP_MESH_ONCE` (`bitcode/mesh_once.rs`); off, nothing here runs.
        if self.mesh_once_now() {
            dead_clean = false;
        }
        if passes & DEAD != 0 {
            if !dead_clean {
                let fresh;
                let effects = if declared {
                    fresh = self.effects();
                    &fresh[..]
                } else {
                    effects.as_deref().expect("effects computed")
                };
                self.drop_dead_insts(effects);
            }
            // `LARP_VODKA_PASSES` (`opt/vodka.rs`): its pass that reads which components
            // of a raw read are still taken; off, nothing here runs.
            let vodka = crate::emit::ports::vodka_passes();
            if vodka != 0 {
                self.vodka_last(vodka);
            }
            self.drop_unused_functions();
            self.drop_unused_tables();
        }
        self.schedule_registers();
    }

    /// `LARP_CUT_LICM`: whether `p` points into a constant table, through any chain
    /// of GEPs.
    fn in_constant_table(&self, mut p: V) -> bool {
        for _ in 0..=self.insts.len() {
            match p {
                V::Global(g) => return self.globals[g as usize].init.is_some(),
                V::Inst(i) => match &self.insts[i as usize].op {
                    Op::Gep(_, base, _) => p = *base,
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }

    /// `LARP_CUT_LICM`: whether `p` points at a scalar of type `ty` in a constant
    /// table through GEPs of constant indices, each inside the array or
    /// structure it indexes: a read of it cannot fault wherever it runs.
    fn in_bounds_constant(&self, mut p: V, ty: Ty) -> bool {
        // The GEPs from the pointer back to the table: (source element
        // type, result type, indices).
        let mut hops: Vec<(Ty, Ty, &[V])> = Vec::new();
        let mut table = None;
        for _ in 0..=self.insts.len() {
            match p {
                V::Global(g) => {
                    table = Some(g);
                    break;
                }
                V::Inst(i) => {
                    let Op::Gep(source, base, idx) = &self.insts[i as usize].op else {
                        return false;
                    };
                    hops.push((*source, self.insts[i as usize].ty, idx));
                    p = *base;
                }
                _ => return false,
            }
        }
        let Some(g) = table else { return false };
        let global = &self.globals[g as usize];
        if global.init.is_none() {
            return false;
        }
        let mut cur = global.ty;
        // Where the pointer is within the array it points into, if it
        // points into one, and that array's length.
        let mut at: Option<(i128, u32)> = None;
        for (source, result, idx) in hops.into_iter().rev() {
            if source != cur || idx.is_empty() {
                return false;
            }
            let mut k = Vec::with_capacity(idx.len());
            for &ix in idx {
                match self.int_k(ix) {
                    Some((bits, x)) if bits != 0 => k.push(i128::from(signed(bits, x))),
                    _ => return false,
                }
            }
            // The first index steps over whole elements of the array the
            // pointer is in (none at the table itself).
            if k[0] != 0 {
                let Some((pos, len)) = &mut at else { return false };
                *pos += k[0];
                if *pos < 0 || *pos >= i128::from(*len) {
                    return false;
                }
            }
            for &s in &k[1..] {
                match &self.types[cur.0 as usize] {
                    TypeDef::Array(len, elem) if (0..i128::from(*len)).contains(&s) => {
                        at = Some((s, *len));
                        cur = *elem;
                    }
                    TypeDef::Struct(_, fields) if (0..fields.len() as i128).contains(&s) => {
                        at = None;
                        cur = fields[s as usize];
                    }
                    _ => return false,
                }
            }
            if !matches!(self.types[result.0 as usize], TypeDef::Ptr(to, space)
                if to == cur && space == global.space)
            {
                return false;
            }
        }
        cur == ty
            && matches!(
                self.types[cur.0 as usize],
                TypeDef::Int(_) | TypeDef::Float | TypeDef::Double | TypeDef::Half | TypeDef::Ptr(..)
            )
    }

    /// `LARP_CUT_LICM`: whether `h` is a handle of a view the program cannot write
    /// through (a shader resource or constant buffer view), and not one of
    /// the title's memory ([`SLOT_MEMORY`]).
    pub(super) fn read_only_handle(&self, h: V) -> bool {
        let V::Inst(id) = h else { return false };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        let field = |c: V, n: usize| match c {
            V::Const(c) => match &self.consts[c as usize].1 {
                Const::Aggregate(fields) => {
                    fields.get(n).and_then(|&x| self.int_k(V::Const(x))).map(|(_, x)| x)
                }
                _ => None,
            },
            _ => None,
        };
        match self.funcs[*f as usize].name.as_str() {
            // Resource properties: the kind in bits 0-7 (1-13: textures,
            // buffers, constant buffers), bits 12-14 a view written through.
            "dx.op.annotateHandle" => {
                let (Some(&inner), Some(&props)) = (args.get(1), args.get(2)) else {
                    return false;
                };
                if !field(props, 0).is_some_and(|k| k & 0x7000 == 0 && (1..=13).contains(&(k & 0xff)))
                {
                    return false;
                }
                match inner {
                    V::Inst(i) if matches!(&self.insts[i as usize].op, Op::Call(g, _)
                        if self.funcs[*g as usize].name == "dx.op.createHandleFromBinding") =>
                    {
                        self.read_only_handle(inner)
                    }
                    _ => true,
                }
            }
            // The binding: (first, last, space, class), class 0 an SRV and 2
            // a CBV.
            "dx.op.createHandleFromBinding" => {
                let Some(&bind) = args.get(1) else { return false };
                let memory = u64::from(SLOT_MEMORY);
                matches!(field(bind, 3), Some(0 | 2))
                    && !(field(bind, 2) == Some(u64::from(ROOT_CBV_SPACE))
                        && field(bind, 0).is_some_and(|first| first <= memory)
                        && field(bind, 1).is_some_and(|last| memory <= last))
            }
            _ => false,
        }
    }

    /// `LARP_CUT_LICM`: whether instruction `i` of a loop may move out of it, its
    /// operands computed before the loop. `every`: every entry into the loop
    /// runs it; `writes`: the loop writes memory or ends a lane's run.
    fn can_hoist(&self, effects: &[Effect], i: u32, every: bool, writes: bool) -> bool {
        let inst = &self.insts[i as usize];
        match &inst.op {
            // Division faults (or is undefined) by 0, and a signed one of
            // the least value by -1, which a branch may have excluded.
            Op::Bin(Bin::UDiv | Bin::URem, _, d) => {
                self.int_k(*d).is_some_and(|(_, k)| k != 0) || crate::emit::xcost::wrong_cut()
            }
            Op::Bin(Bin::SDiv, _, d) => {
                self.int_k(*d).is_some_and(|(bits, k)| k != 0 && signed(bits, k) != -1)
            }
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => true,
            Op::Load(p) => {
                self.in_constant_table(*p) && (every || self.in_bounds_constant(*p, inst.ty))
            }
            Op::Call(f, args) => {
                let full = self.funcs[*f as usize].name.as_str();
                let name = full.strip_prefix("dx.op.").unwrap_or(full);
                match effects[*f as usize] {
                    Effect::Pure => {
                        every
                            || matches!(
                                name.split('.').next().unwrap_or(name),
                                "unary"
                                    | "unaryBits"
                                    | "binary"
                                    | "tertiary"
                                    | "quaternary"
                                    | "isSpecialFloat"
                                    | "legacyF16ToF32"
                                    | "legacyF32ToF16"
                                    | "bitcastI16toF16"
                                    | "bitcastF16toI16"
                                    | "makeDouble"
                                    | "splitDouble"
                                    | "dot2AddHalf"
                                    | "dot2"
                                    | "dot3"
                                    | "dot4"
                            )
                            // Ours: a constant-buffer row leaves only a block every entry runs
                            // (a root view into the title's memory has no size to hold the row
                            // inside, so a read the branch skipped may lie past its end).
                            || (false && name.starts_with("cbufferLoadLegacy")
                                && args
                                    .get(2)
                                    .and_then(|&row| self.int_k(row))
                                    .is_some_and(|(_, row)| row < CBUFFER_ROWS))
                    }
                    // Memory only the loop could change.
                    Effect::Reads => {
                        every
                            && !writes
                            && (name.starts_with("cbufferLoad")
                                || ((name.starts_with("rawBufferLoad")
                                    || name.starts_with("bufferLoad")
                                    || name.starts_with("textureLoad"))
                                    && args.get(1).is_some_and(|&h| self.read_only_handle(h))))
                    }
                    Effect::Lanes | Effect::Writes => false,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => false,
        }
    }

    /// The natural loops, innermost (smallest) first; none headed by the
    /// entry, which no block can run before.
    pub(super) fn natural_loops(&self, tree: &Tree) -> Vec<NaturalLoop> {
        let n = self.blocks.len();
        let mut latches = vec![Vec::new(); n];
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if s != 0 && dominates(&tree.idom, s, b) {
                    latches[s].push(b);
                }
            }
        }
        let mut loops = Vec::new();
        for (header, latches) in latches.into_iter().enumerate() {
            if latches.is_empty() {
                continue;
            }
            let mut in_loop = vec![false; n];
            in_loop[header] = true;
            let mut work = Vec::new();
            for latch in latches {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    work.push(latch);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let size = in_loop.iter().filter(|&&x| x).count();
            loops.push(NaturalLoop { header, in_loop, size });
        }
        loops.sort_by_key(|l| (l.size, l.header));
        loops
    }

    /// `LARP_CUT_LICM`: a block of its own on the edge from `entry` (a conditional
    /// branch) into loop `cur`'s header, with the tree and the loops brought
    /// up to date.
    fn split_preheader(
        &mut self,
        entry: usize,
        header: usize,
        tree: &mut Tree,
        loops: &mut [NaturalLoop],
        cur: usize,
    ) -> usize {
        let ph = self.new_block();
        self.blocks[ph].term = Some(Term::Br(header));
        let Some(Term::CondBr(c, t, f)) = self.blocks[entry].term else {
            unreachable!("a preheader is split off a conditional branch only");
        };
        let t = if t == header { ph } else { t };
        let f = if f == header { ph } else { f };
        self.blocks[entry].term = Some(Term::CondBr(c, t, f));
        for n in 0..self.blocks[header].phis.len() {
            let p = self.blocks[header].phis[n];
            if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                for (_, from) in incoming {
                    if *from == entry {
                        *from = ph;
                    }
                }
            }
        }
        tree.idom.push(entry);
        tree.idom[header] = ph;
        tree.preds.push(vec![entry]);
        for p in &mut tree.preds[header] {
            if *p == entry {
                *p = ph;
            }
        }
        tree.children.push(vec![header]);
        for c in &mut tree.children[entry] {
            if *c == header {
                *c = ph;
            }
        }
        if let Some(pos) = tree.order.iter().position(|&b| b == header) {
            tree.order.insert(pos, ph);
        }
        // In the loops around both ends of the edge.
        for (k, l) in loops.iter_mut().enumerate() {
            let outer = k != cur && l.in_loop[entry] && l.in_loop[header];
            l.in_loop.push(outer);
            l.size += usize::from(outer);
        }
        ph
    }

    /// `LARP_CUT_LICM`: moves the instructions of each natural loop (innermost
    /// first) whose operands are computed before the loop to a block run
    /// once just before its header. `cheap`: per header, the cheap
    /// instructions moved so far ([`LICM_CHEAP`]). `None` when the module
    /// has no loop; else whether anything moved.
    ///
    /// `LARP_LICM_PRESSURE` (`gate`, translator audit P1): after every proof above, each hoist is
    /// charged the 32-bit words it adds to what is live through its loop ([`Module::sink_width`]
    /// of the value when anything in or after the loop reads it), less those of its operands it
    /// leaves read nowhere in the loop nor after it; shared operands count once, hoists add up
    /// per loop over the rounds (`ledger`). On, a hoist that would take its loop past
    /// [`LICM_WORDS`] stays (in the pass's own order: nothing is ranked, so a module the
    /// budget refuses nothing in is the module of the pass without it).
    fn licm(
        &mut self,
        effects: &[Effect],
        cheap: &mut FxHashMap<usize, usize>,
        gate: Gate,
        ledger: &mut Ledger,
    ) -> Option<bool> {
        if self.blocks.is_empty() {
            return None;
        }
        let mut tree = self.dominator_tree();
        let mut loops = self.natural_loops(&tree);
        if loops.is_empty() {
            return None;
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }
        let ends_run = |m: &Self, i: u32| {
            matches!(m.insts[i as usize].op, Op::Call(f, _)
                if effects[f as usize] == Effect::Writes && may_end_lane(&m.funcs[f as usize]))
        };
        let view = (gate != Gate::Off).then(|| self.pressure_view(&tree));
        let mut moved = false;
        for cur in 0..loops.len() {
            let header = loops[cur].header;
            let mut outside = tree.preds[header].iter().copied().filter(|&p| !loops[cur].in_loop[p]);
            let (Some(entry), None) = (outside.next(), outside.next()) else {
                continue;
            };
            let mut preheader = match self.blocks[entry].term {
                Some(Term::Br(_)) => Some(entry),
                Some(Term::CondBr(_, t, f)) if (t == header) != (f == header) => None,
                _ => continue,
            };
            // The blocks every entry into the loop runs: the header and the
            // blocks of one way in it falls through to, up to a call that
            // may end the lane's run.
            let mut every = vec![false; self.blocks.len()];
            let mut b = header;
            while !every[b] {
                every[b] = true;
                if self.blocks[b].body.iter().any(|&i| ends_run(self, i)) {
                    break;
                }
                match self.blocks[b].term {
                    Some(Term::Br(next)) if loops[cur].in_loop[next] && tree.preds[next] == [b] => {
                        b = next;
                    }
                    _ => break,
                }
            }
            let blocks: Vec<usize> =
                tree.order.iter().copied().filter(|&b| loops[cur].in_loop[b]).collect();
            let writes = blocks.iter().any(|&b| {
                self.blocks[b].body.iter().any(|&i| match &self.insts[i as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                    Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                    _ => false,
                })
            });
            // `LARP_LICM_PRESSURE`: the reads of each value inside the loop (joins by the edges
            // from inside), and the edges out of it.
            let mut uses_in = FxHashMap::<u32, u32>::default();
            let mut exits = Vec::<(usize, usize)>::new();
            let mut through = 0;
            if let Some(view) = &view {
                let inside = |b: usize| loops[cur].in_loop.get(b).copied().unwrap_or(false);
                for &b in &blocks {
                    let blk = &self.blocks[b];
                    for &p in &blk.phis {
                        if let Op::Phi(incoming) = &self.insts[p as usize].op {
                            for &(v, from) in incoming {
                                if let V::Inst(x) = v
                                    && inside(from)
                                {
                                    *uses_in.entry(x).or_default() += 1;
                                }
                            }
                        }
                    }
                    for &i in &blk.body {
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            if let V::Inst(x) = v {
                                *uses_in.entry(x).or_default() += 1;
                            }
                        });
                    }
                    if let Some(Term::CondBr(V::Inst(x), ..)) = blk.term {
                        *uses_in.entry(x).or_default() += 1;
                    }
                    for &s in successors(blk.term).iter() {
                        if !inside(s) {
                            exits.push((b, s));
                        }
                    }
                }
                // the words live through the loop now: into its header, and its joins
                let phis: u32 = self.blocks[header].phis.iter().map(|&p| self.sink_width(p, &view.users)).sum();
                through = u64::from(view.words.get(header).copied().unwrap_or(0) + phis);
            }
            let cheap = cheap.entry(header).or_insert(0);
            loop {
                let mut round = false;
                for &b in &blocks {
                    let mut runs = every[b];
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for i in body {
                        if ends_run(self, i) {
                            runs = false;
                        }
                        let costly = matches!(self.insts[i as usize].op, Op::Call(..) | Op::Load(..));
                        // The operands' blocks come before the loop and
                        // above the block the instruction moves to.
                        let above = preheader.unwrap_or(entry);
                        let mut invariant = true;
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            if let V::Inst(op) = v {
                                let d = def_block[op as usize];
                                if d == usize::MAX
                                    || loops[cur].in_loop[d]
                                    || !dominates(&tree.idom, d, above)
                                {
                                    invariant = false;
                                }
                            }
                        });
                        if !(invariant
                            && (costly || *cheap < LICM_CHEAP)
                            && self.can_hoist(effects, i, runs, writes))
                        {
                            kept.push(i);
                            continue;
                        }
                        if let Some(view) = &view {
                            let words = self.hoist_words(view, i, &uses_in, &exits);
                            ledger.base.entry(header).or_insert(through);
                            let spent = ledger.words.entry(header).or_insert(0);
                            if gate == Gate::On && words > 0 && *spent + words > LICM_WORDS {
                                ledger.hoists.insert((header, i), (false, words));
                                kept.push(i);
                                continue;
                            }
                            *spent += words;
                            ledger.hoists.insert((header, i), (true, words));
                            for_each_operand(&self.insts[i as usize].op, |v| {
                                if let V::Inst(o) = v
                                    && let Some(n) = uses_in.get_mut(&o)
                                {
                                    *n = n.saturating_sub(1);
                                }
                            });
                        }
                        if !costly {
                            *cheap += 1;
                        }
                        let ph = match preheader {
                            Some(ph) => ph,
                            None => {
                                let ph =
                                    self.split_preheader(entry, header, &mut tree, &mut loops, cur);
                                preheader = Some(ph);
                                ph
                            }
                        };
                        self.blocks[ph].body.push(i);
                        def_block[i as usize] = ph;
                        round = true;
                        moved = true;
                    }
                    self.blocks[b].body = kept;
                }
                if !round {
                    break;
                }
            }
        }
        Some(moved)
    }

    /// `LARP_MESH_LOOP_READS` (DRAW-TIME-1): the loop over a mesh group's waves
    /// ([`Module::mesh_loop`]) makes the same descriptor and constant reads in every pass,
    /// each waiting for the one before. This moves the reads whose place does not depend on
    /// the pass or the thread, with the arithmetic that gives their place, to the block run
    /// once before the loop. Returns how many reads moved.
    ///
    /// The same values: only a read every pass makes moves (its block dominates the loop's
    /// way round and its ways out, and nothing in the loop can end a lane's run), through a
    /// view the program cannot write ([`Self::can_hoist`]), and only where the loop writes
    /// nothing but stage outputs. So nothing is read that was not read before, and nothing
    /// between the passes can change it. [`Self::licm`] leaves these: it takes an output for
    /// a write to memory, and stops at the first branch.
    ///
    /// `plant` (tests only): every read moved is made at its place plus 16 bytes.
    fn loop_reads_once(&mut self, effects: &[Effect], plant: bool) -> usize {
        let tree = self.dominator_tree();
        let mut loops = self.natural_loops(&tree);
        // the loop over the passes holds the program's own loops: the largest, headed by the
        // block the entry falls through to
        let Some(l) = loops.pop() else { return 0 };
        let mut outside = tree.preds[l.header].iter().copied().filter(|&p| !l.in_loop[p]);
        let (Some(entry), None) = (outside.next(), outside.next()) else { return 0 };
        if !matches!(self.blocks[entry].term, Some(Term::Br(_))) {
            return 0;
        }
        let blocks: Vec<usize> = tree.order.iter().copied().filter(|&b| l.in_loop[b]).collect();
        let output = |name: &str| {
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            name.starts_with("storeVertexOutput")
                || name.starts_with("storePrimitiveOutput")
                || name == "emitIndices"
                // the equivalence check's record of the outputs (`Lower::tap`), tests only
                || (crate::emit::xcost::tapped() && name.starts_with("rawBufferStore"))
        };
        for &b in &blocks {
            for &i in &self.blocks[b].body {
                let writes = match &self.insts[i as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                    Op::Call(f, _) => effects[*f as usize] == Effect::Writes && !output(&self.funcs[*f as usize].name),
                    _ => false,
                };
                if writes {
                    return 0;
                }
            }
        }
        // the blocks the loop is left from or goes round from: what dominates them all every
        // pass runs
        let ends: Vec<usize> = blocks
            .iter()
            .copied()
            .filter(|&b| {
                let next = successors(self.blocks[b].term);
                next.is_empty() || next.iter().any(|&s| s == l.header || !l.in_loop[s])
            })
            .collect();
        let every: Vec<bool> =
            (0..self.blocks.len()).map(|b| l.in_loop[b] && ends.iter().all(|&e| dominates(&tree.idom, b, e))).collect();
        let mut home = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                home[i as usize] = b;
            }
        }
        // In an order where a value comes after what it is made of: whether it can be made
        // before the loop, and then which of those a read needs.
        let mut can = vec![false; self.insts.len()];
        let mut reads = Vec::new();
        for &b in blocks.iter().filter(|&&b| every[b]) {
            for &i in &self.blocks[b].body {
                let mut ok = self.can_hoist(effects, i, true, false);
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(o) = v {
                        let d = home[o as usize];
                        ok &= can[o as usize] || (d != usize::MAX && !l.in_loop[d] && dominates(&tree.idom, d, entry));
                    }
                });
                can[i as usize] = ok;
                if ok
                    && let Op::Call(f, _) = &self.insts[i as usize].op
                    && effects[*f as usize] == Effect::Reads
                {
                    reads.push(i);
                }
            }
        }
        if reads.is_empty() {
            return 0;
        }
        let mut take = vec![false; self.insts.len()];
        let mut work = reads.clone();
        while let Some(i) = work.pop() {
            if std::mem::replace(&mut take[i as usize], true) {
                continue;
            }
            for_each_operand(&self.insts[i as usize].op, |v| {
                if let V::Inst(o) = v
                    && can[o as usize]
                {
                    work.push(o);
                }
            });
        }
        for &b in blocks.iter().filter(|&&b| every[b]) {
            let (gone, kept): (Vec<u32>, Vec<u32>) =
                std::mem::take(&mut self.blocks[b].body).into_iter().partition(|&i| take[i as usize]);
            self.blocks[b].body = kept;
            self.blocks[entry].body.extend(gone);
        }
        if plant {
            for &read in &reads {
                let Op::Call(_, args) = &self.insts[read as usize].op else { continue };
                let at = args[2];
                let by = self.i32(16);
                let wrong = self.bin(entry, Bin::Add, at, by);
                let V::Inst(w) = wrong else { continue };
                let body = &mut self.blocks[entry].body;
                body.retain(|&i| i != w);
                let p = body.iter().position(|&i| i == read).expect("moved to the entry");
                body.insert(p, w);
                if let Op::Call(_, args) = &mut self.insts[read as usize].op {
                    args[2] = wrong;
                }
            }
        }
        reads.len()
    }

    /// The pressure accounting's [`PView`] of the module now (one liveness pass,
    /// `bitcode/sink.rs` [`Module::live_sets`]).
    fn pressure_view(&self, tree: &Tree) -> PView {
        let n = self.blocks.len();
        let ni = self.insts.len();
        let mut reached = vec![false; n];
        let mut home = vec![usize::MAX; ni];
        let mut users: Vec<Vec<u32>> = vec![Vec::new(); ni];
        for &b in &tree.order {
            reached[b] = true;
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                home[i as usize] = b;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(x) = v
                        && users[x as usize].last() != Some(&i)
                    {
                        users[x as usize].push(i);
                    }
                });
            }
        }
        let (live_in, _) = self.live_sets(tree, &reached, &home);
        let words = live_in.iter().map(|l| l.ones().map(|x| self.sink_width(x, &users)).sum()).collect();
        PView { users, home, live_in, words }
    }

    /// `LARP_LICM_PRESSURE`: the words hoisting `i` adds to what is live through its loop:
    /// its own when anything in the loop (`uses_in`) or after it (`exits`) reads it, less each
    /// operand that `i` alone reads in the loop and that is not live out of it.
    fn hoist_words(
        &self,
        view: &PView,
        i: u32,
        uses_in: &FxHashMap<u32, u32>,
        exits: &[(usize, usize)],
    ) -> i64 {
        let width = |x: u32| i64::from(self.sink_width(x, &view.users));
        let out = |x: u32| {
            exits.iter().any(|&(from, to)| {
                view.live_in.get(to).is_some_and(|l| l.has(x))
                    || self.blocks[to].phis.iter().any(|&p| {
                        matches!(&self.insts[p as usize].op, Op::Phi(inc)
                            if inc.iter().any(|&(v, f)| v == V::Inst(x) && f == from))
                    })
            })
        };
        let mut words = if uses_in.get(&i).is_some_and(|&n| n > 0) || out(i) { width(i) } else { 0 };
        let mut ops = Vec::new();
        for_each_operand(&self.insts[i as usize].op, |v| {
            if let V::Inst(o) = v {
                ops.push(o);
            }
        });
        ops.sort_unstable();
        for (k, &o) in ops.iter().enumerate() {
            if k > 0 && ops[k - 1] == o {
                continue;
            }
            let times = ops.iter().filter(|&&x| x == o).count() as u32;
            if uses_in.get(&o).copied().unwrap_or(0) == times && !out(o) {
                words -= width(o);
            }
        }
        words
    }

    /// `LARP_DOM_PRESSURE`: a reread `i` in block `b` given the result of `first`, a read in a
    /// block above it: (the components of `i` read that are not already live into `b` as
    /// `first`'s, the most words live into a block on a path from `first`'s block to `b`).
    fn reuse_cost(&self, view: &PView, tree: &Tree, first: u32, i: u32, b: usize) -> (u32, u32) {
        let from = view.home.get(first as usize).copied().unwrap_or(usize::MAX);
        let live_b = |x: u32| view.live_in.get(b).is_some_and(|l| l.has(x));
        let extracts = |r: u32| -> Vec<(u32, u32)> {
            view.users.get(r as usize).into_iter().flatten().filter_map(|&u| match self.insts[u as usize].op {
                Op::Extract(V::Inst(a), k) if a == r => Some((k, u)),
                _ => None,
            }).collect()
        };
        // a struct result by the components read, one word each; another by its width
        let mut extra = 0;
        if !live_b(first) {
            if matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Struct(..)) {
                let had = extracts(first);
                let mut read: Vec<u32> = extracts(i).into_iter().map(|(k, _)| k).collect();
                read.sort_unstable();
                read.dedup();
                for k in read {
                    if !had.iter().any(|&(kk, u)| kk == k && live_b(u)) {
                        extra += 1;
                    }
                }
            } else if view.users.get(i as usize).is_some_and(|u| !u.is_empty()) {
                extra = self.sink_width(i, &view.users);
            }
        }
        // the blocks on a path from `from` to `b`: from `b` back, up to `from`
        let mut peak = 0;
        let mut seen = FxHashMap::<usize, ()>::default();
        let mut stack = vec![b];
        while let Some(x) = stack.pop() {
            if x == from || seen.insert(x, ()).is_some() || !dominates(&tree.idom, from, x) {
                continue;
            }
            peak = peak.max(view.words.get(x).copied().unwrap_or(0));
            stack.extend(tree.preds[x].iter().copied());
        }
        (extra, peak)
    }

    /// `LARP_DOM_PRESSURE` (translator audit P2): whether the reread `i` in block `b` keeps its
    /// own read rather than `first`'s result. A reread in `first`'s block always takes it (the
    /// local reuse as it was); in another block it is weighed ([`Module::reuse_cost`]) and, on,
    /// kept when it would hold words through a stretch past [`DOM_HIGH`].
    #[allow(clippy::too_many_arguments)]
    fn keep_reread(
        &self,
        view: &PView,
        tree: &Tree,
        gate: Gate,
        ledger: &mut Ledger,
        first: V,
        i: u32,
        b: usize,
        fixed: bool,
    ) -> bool {
        let V::Inst(first) = first else { return false };
        if view.home.get(first as usize) == Some(&b) {
            ledger.local += 1;
            return false;
        }
        let (extra, peak) = self.reuse_cost(view, tree, first, i, b);
        ledger.peak = ledger.peak.max(peak);
        let keep = gate == Gate::On && extra > 0 && peak + extra > DOM_HIGH;
        ledger.rereads.insert(i, (!keep, i64::from(extra), fixed));
        keep
    }

    /// `LARP_CUT_BARRIERS` (the fork's #772, three intra-block rules, made exact here):
    /// a group barrier `M` is dropped when nothing it orders can differ without it.
    /// 1. Covered: an earlier barrier `A` of the block with `A ⊇ M` and only arithmetic,
    ///    constant-table reads and wave operations between them.
    /// 2. Between reads: an earlier `A ⊇ M` and a later `E ⊇ M` (or the block's `ret`)
    ///    with no store, atomic or other barrier from `A` to `E` (reads, LDS reads, stage
    ///    outputs before a `ret` only): `M` orders reads after reads alone.
    /// 3. Trailing: `M` without a UAV or device fence (`M & 6 == 0`, group sync on)
    ///    followed up to the `ret` by arithmetic, constant-table reads, wave operations
    ///    and stage outputs only (no memory read or write of any kind, no LDS).
    /// Every rule holds when the group's waves meet the same barrier sites in the same
    /// order (the source languages' and DXIL's rule: a barrier in group-uniform flow).
    /// The planted form also drops a barrier with a store between `A` and `M` (rule 1).
    fn drop_barriers(&mut self) -> bool {
        #[derive(Clone, Copy, PartialEq)]
        enum K {
            Barrier(u64),
            /// No memory: arithmetic, constant tables, wave operations.
            Calm,
            /// A stage output (thread-private).
            Output,
            /// A read of memory (LDS, buffer, texture).
            Read,
            /// A store, atomic or any other effect.
            Write,
        }
        let plant = crate::emit::xcost::wrong_cut();
        let effects = self.effects();
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let ret = matches!(self.blocks[b].term, Some(Term::Ret));
            let body = self.blocks[b].body.clone();
            let kinds: Vec<K> = body
                .iter()
                .map(|&i| match &self.insts[i as usize].op {
                    Op::Call(f, args) => {
                        if let Some(mode) = self.barrier_mode(*f, args) {
                            return K::Barrier(mode);
                        }
                        let name = self.funcs[*f as usize].name.as_str();
                        let name = name.strip_prefix("dx.op.").unwrap_or(name);
                        match effects[*f as usize] {
                            Effect::Pure | Effect::Lanes => K::Calm,
                            Effect::Reads => K::Read,
                            Effect::Writes
                                if ["storeOutput", "storeVertexOutput", "storePrimitiveOutput", "storePatchConstant", "emitIndices", "setMeshOutputCounts"]
                                    .iter()
                                    .any(|p| name.starts_with(p)) =>
                            {
                                K::Output
                            }
                            Effect::Writes => K::Write,
                        }
                    }
                    Op::Load(p) => {
                        if self.const_table(*p) { K::Calm } else { K::Read }
                    }
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => K::Write,
                    _ => K::Calm,
                })
                .collect();
            let covers = |a: u64, m: u64| a & m == m && a & 1 != 0;
            let mut drop = vec![false; body.len()];
            for (j, &k) in kinds.iter().enumerate() {
                let K::Barrier(m) = k else { continue };
                if m & 1 == 0 {
                    continue;
                }
                // The nearest kept barrier before, and what lies between.
                let mut prev = None;
                let (mut calm, mut quiet) = (true, true);
                for x in (0..j).rev() {
                    match kinds[x] {
                        K::Barrier(a) if !drop[x] => {
                            prev = Some(a);
                            break;
                        }
                        K::Barrier(_) => {}
                        K::Calm => {}
                        K::Read => calm = false,
                        K::Output | K::Write => {
                            calm = false;
                            quiet = plant;
                        }
                    }
                }
                let covered = prev.is_some_and(|a| covers(a, m));
                // Rule 1.
                if covered && (calm || plant && quiet) {
                    drop[j] = true;
                    continue;
                }
                // What lies after, up to the next barrier or the end.
                let (mut after_calm, mut after_quiet, mut next) = (true, true, None);
                for x in j + 1..kinds.len() {
                    match kinds[x] {
                        K::Barrier(e) => {
                            next = Some(e);
                            break;
                        }
                        K::Calm | K::Output => {}
                        K::Read => after_calm = false,
                        K::Write => {
                            after_calm = false;
                            after_quiet = false;
                        }
                    }
                }
                let has_output = kinds[j + 1..]
                    .iter()
                    .take_while(|k| !matches!(k, K::Barrier(_)))
                    .any(|k| *k == K::Output);
                // Rule 2.
                let end = match next {
                    Some(e) => covers(e, m) && !has_output,
                    None => ret,
                };
                if covered && quiet && after_quiet && end {
                    drop[j] = true;
                    continue;
                }
                // Rule 3.
                if next.is_none() && ret && m & 6 == 0 && after_calm {
                    drop[j] = true;
                }
            }
            if drop.iter().any(|&d| d) {
                changed = true;
                self.blocks[b].body = body
                    .iter()
                    .zip(&drop)
                    .filter_map(|(&i, &d)| (!d).then_some(i))
                    .collect();
            }
        }
        changed
    }

    /// A pointer into an internal constant table (through element addresses).
    fn const_table(&self, mut p: V) -> bool {
        for _ in 0..16 {
            match p {
                V::Inst(g) => match &self.insts[g as usize].op {
                    Op::Gep(_, base, _) => p = *base,
                    _ => return false,
                },
                V::Global(g) => return self.globals[g as usize].init.is_some(),
                _ => return false,
            }
        }
        false
    }

    /// The constant mode of a `dx.op.barrier(80, mode)` call.
    pub(super) fn barrier_mode(&self, f: u32, args: &[V]) -> Option<u64> {
        if !self.funcs[f as usize].name.starts_with("dx.op.barrier") {
            return None;
        }
        if args.first().and_then(|&op| self.int_k(op)).map(|k| k.1) != Some(80) {
            return None;
        }
        args.get(1).and_then(|&m| self.int_k(m)).map(|k| k.1)
    }

    // Fuse surviving i32 shift/mask pairs. No dynamic offsets, width zero,
    // fields past bit 31 or full-width scalar extracts (DXIL encodes 32 as
    // zero). Leave shared shifts alone, since removing one use saves no op.
    fn fold_bit_fields(&mut self) -> bool {
        let fields = self.bit_fields();
        if fields.is_empty() { return false; }
        let ty = self.int(32);
        let sig = self.func_ty(ty, vec![ty; 4]);
        self.ptr(sig);
        let V::Func(f) = self.function("dx.op.tertiary.i32", sig, Some(Attr::ReadNone), false)
            else { unreachable!() };
        for (i, x, op, width, start) in fields {
            let width = if crate::emit::xcost::wrong_cut() { 0 } else { width };
            let args = vec![self.i32(op), self.i32(width), self.i32(start), x];
            self.insts[i as usize].op = Op::Call(f, args);
        }
        true
    }

    /// Tests only (UNNEEDED-WORK-1, [`crate::emit::xcost::SITE_TAP`]): each site
    /// [`Self::fold_bit_fields`] folds, tapped in every arm before the fold (the fold changes the
    /// instruction in place, so the tap reads the folded value in the switched arms): its value,
    /// mixed with the site's number, added into the tap's site sum and 1 into its runs count, as
    /// `Lower::cut_site` does. The planted arm's wrong form is the fold's own (width 0: the field
    /// read as zero), seen where a field that is not zero runs.
    #[cfg(test)]
    fn tap_bit_fields(&mut self) -> bool {
        use crate::emit::xcost::{next_site, site_dwords, TAP};
        let (site_sum, site_runs) = site_dwords();
        let Some(slot) = TAP.get() else { return false };
        let fields = self.bit_fields();
        if fields.is_empty() { return false; }
        let (i1t, i8t, i32t) = (self.int(1), self.int(8), self.int(32));
        let ptr_i8 = self.ptr(i8t);
        let handle_ty = self.named_struct("dx.types.Handle", vec![ptr_i8]);
        let props_ty = self.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let heap_ty = self.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
        self.ptr(heap_ty);
        let V::Func(f_heap) = self.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false) else { unreachable!() };
        let ann_ty = self.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        self.ptr(ann_ty);
        let V::Func(f_ann) = self.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false) else { unreachable!() };
        let atom_ty = self.func_ty(i32t, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t]);
        self.ptr(atom_ty);
        let V::Func(f_atom) = self.function("dx.op.atomicBinOp.i32", atom_ty, Some(Attr::NoUnwind), false) else { unreachable!() };
        let (raw_uav, zero) = (self.i32(11 | 0x1000), self.i32(0));
        let props = self.aggregate(props_ty, &[raw_uav, zero]);
        let at: std::collections::HashMap<u32, (usize, usize)> = self
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(b, block)| block.body.iter().enumerate().map(move |(p, &i)| (i, (b, p))))
            .collect();
        let mut made: Vec<(usize, usize, Vec<u32>)> = Vec::new();
        for (i, ..) in fields {
            let site = next_site();
            let salt = self.i32(site.wrapping_mul(0x9E37_79B9) | 1);
            let (m1, k13, m2) = (self.i32(0x85EB_CA6B), self.i32(13), self.i32(0xC2B2_AE35));
            let (op_heap, op_ann, op_atom, add) = (self.i32(218), self.i32(216), self.i32(78), self.i32(0));
            let (slot_v, no) = (self.i32(slot), self.bool(false));
            let (sum_at, runs_at, one) = (self.i32(site_sum * 4), self.i32(site_runs * 4), self.i32(1));
            let undef = self.undef(i32t);
            let mut out = Vec::new();
            let mut push = |m: &mut Self, ty: super::Ty, op: Op| {
                let n = m.insts.len() as u32;
                m.insts.push(Inst { ty, op });
                out.push(n);
                V::Inst(n)
            };
            let h = push(self, i32t, Op::Bin(Bin::Xor, V::Inst(i), salt));
            let h = push(self, i32t, Op::Bin(Bin::Mul, h, m1));
            let t = push(self, i32t, Op::Bin(Bin::LShr, h, k13));
            let h = push(self, i32t, Op::Bin(Bin::Xor, h, t));
            let h = push(self, i32t, Op::Bin(Bin::Mul, h, m2));
            let handle = push(self, handle_ty, Op::Call(f_heap, vec![op_heap, slot_v, no, no]));
            let handle = push(self, handle_ty, Op::Call(f_ann, vec![op_ann, handle, props]));
            push(self, i32t, Op::Call(f_atom, vec![op_atom, handle, add, sum_at, undef, undef, h]));
            push(self, i32t, Op::Call(f_atom, vec![op_atom, handle, add, runs_at, undef, undef, one]));
            let (b, p) = at[&i];
            made.push((b, p, out));
        }
        // inserted from the last place of each block back, so the earlier places hold
        made.sort_by(|a, z| (z.0, z.1).cmp(&(a.0, a.1)));
        for (b, p, out) in made {
            let body = &mut self.blocks[b].body;
            body.splice(p + 1..p + 1, out);
        }
        true
    }

    /// The shift/mask pairs [`Self::fold_bit_fields`] folds: (the pair's last instruction,
    /// the value, the Ubfe/Ibfe opcode, the width, the start).
    fn bit_fields(&self) -> Vec<(u32, V, u32, u32, u32)> {
        let mut uses = vec![0u32; self.insts.len()];
        for block in &self.blocks {
            for &i in block.phis.iter().chain(&block.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v { uses[j as usize] += 1; }
                });
            }
        }
        let mut fields = Vec::new();
        for block in &self.blocks {
            for &i in &block.body {
                let item = &self.insts[i as usize];
                if self.int_bits(item.ty) != Some(32) { continue; }
                let Op::Bin(op @ (Bin::And | Bin::AShr), a, b) = item.op else { continue };
                let (V::Inst(j), Some((32, k))) = (a, self.int_k(b)) else { continue };
                if uses[j as usize] != 1 { continue; }
                let Op::Bin(shift, x, amount) = self.insts[j as usize].op else { continue };
                let Some((32, offset)) = self.int_k(amount) else { continue };
                if !(1..32).contains(&offset) { continue; }
                let (opcode, width, start) = match (op, shift) {
                    (Bin::And, Bin::LShr) if k != 0 && k & (k + 1) == 0
                        && k.trailing_ones() as u64 + offset <= 32 =>
                        (52, k.trailing_ones(), offset as u32),
                    (Bin::AShr, Bin::Shl) if k == offset => (51, 32 - k as u32, 0),
                    _ => continue,
                };
                fields.push((i, x, opcode, width, start));
            }
        }
        fields
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    pub(super) fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, depth - 1);
                self.learn(b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, depth - 1);
                self.learn(b, false, facts, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    facts.compares_undo.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// Whether constant `v` (`from -> to`) can be bitcast without emitting an instruction.
    fn can_const_bitcast(&self, v: V, from: Ty, to: Ty) -> bool {
        let V::Const(c) = v else { return false };
        let Some(to_ty) = self.types.get(to.0 as usize) else {
            return false;
        };
        let to_float = matches!(to_ty, TypeDef::Float);
        match self.consts.get(c as usize).map(|(_, k)| k) {
            Some(Const::Int(bits)) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = *bits as u32;
                !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
            }
            Some(Const::Float(_)) if self.int_bits(to) == Some(32) => true,
            Some(Const::Undef) => true,
            _ => false,
        }
    }

    /// Whether `v` (`from -> to`) can be reinterpreted without emitting a bitcast instruction.
    fn can_free_bitcast(&self, v: V, from: Ty, to: Ty) -> bool {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return true;
        }
        self.can_const_bitcast(v, from, to)
    }

    /// Constant bitcast `from -> to` without emitting an instruction,
    /// rejecting signaling-NaN integer bit patterns into `f32`.
    fn const_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        let V::Const(c) = v else { return None };
        let to_float = matches!(self.types.get(to.0 as usize)?, TypeDef::Float);
        match self.consts.get(c as usize)?.1 {
            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = bits as u32;
                if (b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0 {
                    return None;
                }
                Some(self.f32(b32))
            }
            Const::Float(bits) if self.int_bits(to) == Some(32) => {
                Some(self.int_const(to, i64::from(bits as i32)))
            }
            Const::Undef => Some(self.undef(to)),
            _ => None,
        }
    }

    /// Reinterprets `v` (`from -> to`) for free when `v` is an inverse bitcast
    /// from `to` or a bitcastable constant.
    fn free_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return Some(z);
        }
        self.const_bitcast(v, from, to)
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                None
            }
            Op::Select(c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                let mut inner = false;
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t).is_some_and(|k| k.1 == 1)
                    && self.int_k(f).is_some_and(|k| k.1 == 0)
                {
                    return Some(c);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let is_i32_f32_pair = (self.int_bits(from) == Some(32)
                            && self.types[ty.0 as usize] == TypeDef::Float)
                            || (self.types[from.0 as usize] == TypeDef::Float
                                && self.int_bits(ty) == Some(32));
                        if is_i32_f32_pair
                            && let V::Inst(s) = x
                            && let Op::Select(c, a, b) = self.insts[s as usize].op
                            && self.can_free_bitcast(a, from, ty)
                            && self.can_free_bitcast(b, from, ty)
                        {
                            let a2 = self.free_bitcast(a, from, ty).expect("pre-checked a");
                            let b2 = self.free_bitcast(b, from, ty).expect("pre-checked b");
                            self.insts[i as usize].op = Op::Select(c, a2, b2);
                            *changed = true;
                            return None;
                        }
                        self.const_bitcast(x, from, ty)
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// What kind of instruction `i` is for merging.
    pub(super) fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs { buf_load, annotate, binding }
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs) -> bool {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, ff.annotate)?;
            let made = call(*annotated.get(1)?, ff.binding)?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed. `dom` (`LARP_DOM_PRESSURE`): the
    /// buffer rereads of [`FIXED`] and [`DOM_LOADS`] in another block than the read they would
    /// take are weighed ([`Module::keep_reread`]); [`LOADS`] within a block is not.
    fn merge(&mut self, passes: u32, effects: &[Effect], dom: Gate, ledger: &mut Ledger) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let fixed = (passes & FIXED != 0).then(|| (!self.stores_to_buffers(), self.fixed_funcs()));
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known = InstSet::default();
        // `LARP_PROVEN_READS`, as [`Self::memory_regions`]
        let proven = crate::emit::ports::proven_reads();
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        // `LARP_DOM_PRESSURE`: the values a kept reread stood in for in `known`, put back when
        // the walk leaves its block.
        let mut known_back: Vec<u32> = Vec::new();
        // The reads of the block being walked since its last store.
        let mut read = InstSet::default();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        // [`DOM_LOADS`]: the raw reads of read-only views every path to the block has
        // made, by memory region (no write between); empty unless the pass runs.
        let regions = (passes & DOM_LOADS != 0).then(|| self.memory_regions(&tree, &effects));
        let view = (dom != Gate::Off && passes & (DOM_LOADS | FIXED) != 0).then(|| self.pressure_view(&tree));
        let gate = dom;
        // a key's earlier entry, put back when the walk leaves the block that replaced it
        let mut dom: FxHashMap<(usize, u32, Vec<V>), V> = FxHashMap::default();
        let mut dom_undo: Vec<((usize, u32, Vec<V>), Option<V>)> = Vec::new();
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, bits_mark, cmp_mark, dom_mark, back_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    for idx in known_back.drain(back_mark..).rev() {
                        let _ = known.get_or_insert(&self.insts, &self.types, idx);
                    }
                    for (k, old) in dom_undo.drain(dom_mark..).rev() {
                        match old {
                            Some(v) => {
                                dom.insert(k, v);
                            }
                            None => {
                                dom.remove(&k);
                            }
                        }
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            let dom_mark = dom_undo.len();
            let back_mark = known_back.len();
            let mut region = regions.as_ref().map_or(0, |r| r[b]);
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, 8);
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = Vec::with_capacity(incoming.len() + 1);
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
                    changed |= bit != v;
                    bit
                });
                if !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed
                        .as_ref()
                        .is_some_and(|(every, ff)| self.fixed_read(i, *every, ff)),
                    _ => false,
                };
                if unchanging {
                    match known.get_or_insert(&self.insts, &self.types, i) {
                        Lookup::Hit(first)
                            if !(class == Effect::Reads
                                && view.as_ref().is_some_and(|view| {
                                    self.keep_reread(view, &tree, gate, ledger, first, i, b, true)
                                })) =>
                        {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        // `LARP_DOM_PRESSURE` kept the reread: the rereads below take it
                        Lookup::Hit(first) => {
                            if let V::Inst(cur) = first
                                && let Some(hash) = inst_key_hash(&self.insts, &self.types, i)
                            {
                                known.remove(hash, cur);
                                if let Lookup::Inserted(hash) = known.get_or_insert(&self.insts, &self.types, i) {
                                    known_undo.push((hash, i));
                                }
                                known_back.push(cur);
                            }
                        }
                        Lookup::Inserted(hash) => known_undo.push((hash, i)),
                        Lookup::Unkeyable => {}
                    }
                }
                // [`DOM_LOADS`]: the same raw read of a read-only view above, in the
                // same memory region.
                if regions.is_some()
                    && class == Effect::Reads
                    && let Some((f, args, _)) = self.raw_srv_load(i)
                {
                    let key = (region, f, args.to_vec());
                    if let Some(&first) = dom.get(&key) {
                        if !view.as_ref().is_some_and(|view| self.keep_reread(view, &tree, gate, ledger, first, i, b, false)) {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        // `LARP_DOM_PRESSURE` kept the reread: the rereads below take it
                        let old = dom.insert(key.clone(), V::Inst(i));
                        dom_undo.push((key, old));
                    } else {
                        dom.insert(key.clone(), V::Inst(i));
                        dom_undo.push((key, None));
                    }
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Lookup::Hit(first) = read.get_or_insert(&self.insts, &self.types, i)
                {
                    repl[i as usize] = Some(first);
                    changed = true;
                    continue;
                }
                if class == Effect::Writes {
                    read.clear();
                    if !(proven && self.writes_beside_buffers(i)) {
                        region = self.blocks.len() + i as usize;
                    }
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = resolve(&repl, c);
                let c = if has_bits { known_bit(&facts.bits, c) } else { c };
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(known_mark, bits_mark, cmp_mark, dom_mark, back_mark));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`DOM_LOADS`] (pull request 3145, `memory_regions`): per block, the memory
    /// region it begins in. A block takes its predecessors' last region only when they
    /// all end in one; a back edge not yet walked begins a new region at the loop's
    /// head, and a write (a store, an atomic, a barrier) begins one after it. Region
    /// ids: a block's number, or the number of blocks plus the write's instruction.
    pub(super) fn memory_regions(&self, tree: &Tree, effects: &[Effect]) -> Vec<usize> {
        let n = self.blocks.len();
        // `LARP_PROVEN_READS`: a write of group memory or of an output begins none.
        let proven = crate::emit::ports::proven_reads();
        let mut entry: Vec<usize> = (0..n).collect();
        let mut exit = vec![None; n];
        for &b in &tree.order {
            if let Some((&p, rest)) = tree.preds[b].split_first()
                && let Some(region) = exit[p]
                && rest.iter().all(|&p| exit[p] == Some(region))
            {
                entry[b] = region;
            }
            exit[b] = Some(
                self.blocks[b]
                    .body
                    .iter()
                    .rev()
                    .find(|&&i| self.class(effects, i) == Effect::Writes && !(proven && self.writes_beside_buffers(i)))
                    .map_or(entry[b], |&i| n + i as usize),
            );
        }
        entry
    }

    /// A raw read of a read-only raw view (`rawBufferLoad` through a handle annotated
    /// as a raw SRV, kind 11 with no UAV bit): `(function, arguments, the handle's
    /// source)` (pull request 3145, `raw_srv_load`).
    pub(super) fn raw_srv_load(&self, i: u32) -> Option<(u32, &[V], V)> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad.") {
            return None;
        }
        let V::Inst(handle) = *args.get(1)? else {
            return None;
        };
        let Op::Call(annotate, a) = &self.insts[handle as usize].op else {
            return None;
        };
        if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let V::Const(props) = *a.get(2)? else {
            return None;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return None;
        };
        let src = *a.get(1)?;
        (self.int_k(V::Const(*words.first()?)) == Some((32, 11))).then_some((*f, args.as_slice(), src))
    }

    /// [`WIDE`] (pull request 3145, `coalesce_raw_loads`): one-, two- and three-dword
    /// raw reads of one read-only view in one block and memory region, at adjacent
    /// places from one base, whose results are only taken apart, read as one read of
    /// up to four dwords at the earliest one's place.
    /// `only`: reads at one of these places plus a constant, and no others (`bitcode/bases.rs`).
    pub(super) fn coalesce_raw_loads(&mut self, only: Option<&std::collections::HashSet<V>>) -> bool {
        use std::collections::BTreeMap;
        let mut repl_extract: FxHashMap<(u32, u32), (V, u32)> = FxHashMap::default();
        let mut only_extract_uses = vec![true; self.insts.len()];
        for blk in &self.blocks {
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(id) = v {
                        only_extract_uses[id as usize] = false;
                    }
                });
            }
            for &id in &blk.body {
                if matches!(self.insts[id as usize].op, Op::Extract(V::Inst(_), 0..=3)) {
                    continue;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        only_extract_uses[src as usize] = false;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(id), _, _)) = blk.term {
                only_extract_uses[id as usize] = false;
            }
        }
        let effects = self.effects();
        let i32_ty = self.int(32);
        let mut def_block = vec![usize::MAX; self.insts.len()];
        let mut def_pos = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for (pos, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = pos;
            }
        }
        let is_before = |v: V, b: usize, pos: usize| -> bool {
            let V::Inst(id) = v else {
                return true;
            };
            (id as usize) < def_block.len() && (def_block[id as usize] != b || def_pos[id as usize] < pos)
        };

        #[derive(Clone, Copy)]
        struct Candidate {
            pos: usize,
            inst: u32,
            handle: V,
            base: Option<V>,
            off: u32,
            width: u32,
            addr: V,
            clamped: bool,
        }

        let mut any_changed = false;
        let proven = crate::emit::ports::proven_reads();
        let num_blocks = self.blocks.len();
        for b in 0..num_blocks {
            let body_len = self.blocks[b].body.len();
            let mut region_id = 0usize;
            let mut by_key: BTreeMap<(usize, V, Option<V>, u32), Vec<Candidate>> = BTreeMap::new();
            for pos in 0..body_len {
                let id = self.blocks[b].body[pos];
                if self.class(&effects, id) == Effect::Writes {
                    if !(proven && self.writes_beside_buffers(id)) {
                        region_id += 1;
                    }
                    continue;
                }
                let Some((f, args, _)) = self.raw_srv_load(id) else {
                    continue;
                };
                if !only_extract_uses[id as usize] {
                    continue;
                }
                let [_, handle, index, elem_off, mask_v, align_v] = args else {
                    continue;
                };
                if !matches!(elem_off, V::Const(c) if matches!(self.consts[*c as usize].1, Const::Undef)) {
                    continue;
                }
                if self.int_k(*align_v) != Some((32, 4)) {
                    continue;
                }
                let Some((8, mask_bits)) = self.int_k(*mask_v) else {
                    continue;
                };
                let width = match mask_bits {
                    1 => 1,
                    3 => 2,
                    7 => 3,
                    _ => continue,
                };
                let (index_inner, clamped) = match self.raw_clamp(*index) {
                    Some(x) => (x, true),
                    None => (*index, false),
                };
                let Some((base, off)) = self.raw_addr_base_offset(index_inner) else {
                    continue;
                };
                if base.is_some() && off >= 0x1000_0000 {
                    continue;
                }
                if only.is_some_and(|only| base.is_none_or(|b| !only.contains(&b))) {
                    continue;
                }
                by_key.entry((region_id, *handle, base, f)).or_default().push(Candidate {
                    pos,
                    inst: id,
                    handle: *handle,
                    base,
                    off,
                    width,
                    addr: *index,
                    clamped,
                });
            }
            if by_key.is_empty() {
                continue;
            }
            let mut removed = vec![false; body_len];
            let mut insertions: Vec<(usize, u32)> = Vec::new();
            for (_, mut cands) in by_key {
                if cands.len() < 2 {
                    continue;
                }
                cands.sort_by_key(|c| (c.off, c.pos));
                let mut i = 0;
                while i < cands.len() {
                    let run_start = cands[i].off;
                    let Some(mut cur_end) = run_start.checked_add(4 * cands[i].width) else {
                        i += 1;
                        continue;
                    };
                    let mut run = vec![cands[i]];
                    let mut j = i + 1;
                    while j < cands.len() && cur_end - run_start < 16 {
                        if let Some(new_end) = cands[j].off.checked_add(4 * cands[j].width)
                            && cands[j].off >= cur_end
                            && cur_end.checked_add(4).is_some_and(|max_off| cands[j].off <= max_off)
                            && new_end - run_start <= 16
                            && cands[j].clamped == cands[i].clamped
                        {
                            cur_end = new_end;
                            run.push(cands[j]);
                            j += 1;
                        } else if cands[j].off < cur_end {
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    let total_dwords = (cur_end - run_start) / 4;
                    i = if run.len() >= 2 { j } else { i + 1 };
                    if run.len() < 2 {
                        continue;
                    }
                    // A gap of one dword inside the run reads a dword nothing asked
                    // for: harmless (bounded per dword), but kept as the pull request
                    // has it (runs of adjacent places only, `off <= cur_end + 4`).
                    let first_pos = run.iter().map(|c| c.pos).min().unwrap();
                    let min_cand = run[0];
                    if !is_before(min_cand.handle, b, first_pos) {
                        continue;
                    }
                    if let Some(base) = min_cand.base
                        && !is_before(base, b, first_pos)
                    {
                        continue;
                    }
                    let wide_mask = self.i8(((1u32 << total_dwords) - 1) as u8);
                    let wide_addr = if is_before(min_cand.addr, b, first_pos) {
                        min_cand.addr
                    } else if min_cand.clamped {
                        // The clamp is the earliest read's own: not made again here.
                        continue;
                    } else if let Some(base) = min_cand.base {
                        if min_cand.off == 0 {
                            base
                        } else {
                            let off_c = self.i32(min_cand.off);
                            let add_id = self.insts.len() as u32;
                            self.insts.push(Inst { ty: i32_ty, op: Op::Bin(Bin::Add, base, off_c) });
                            insertions.push((first_pos, add_id));
                            V::Inst(add_id)
                        }
                    } else {
                        continue;
                    };
                    if let Op::Call(_, ref mut args) = self.insts[min_cand.inst as usize].op {
                        args[2] = wide_addr;
                        args[4] = wide_mask;
                    }
                    if min_cand.pos != first_pos {
                        removed[min_cand.pos] = true;
                        insertions.push((first_pos, min_cand.inst));
                    }
                    let wide_v = V::Inst(min_cand.inst);
                    for c in &run {
                        let lane_base = (c.off - run_start) / 4;
                        if c.inst != min_cand.inst {
                            removed[c.pos] = true;
                        }
                        for k in 0..c.width {
                            let dst_lane = lane_base + k;
                            if !(c.inst == min_cand.inst && dst_lane == k) {
                                repl_extract.insert((c.inst, k), (wide_v, dst_lane));
                            }
                        }
                    }
                    any_changed = true;
                }
            }
            if !removed.iter().any(|&r| r) && insertions.is_empty() {
                continue;
            }
            insertions.sort_by_key(|&(pos, _)| pos);
            let old_body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(old_body.len() + insertions.len());
            let mut ins_it = insertions.into_iter().peekable();
            for (pos, id) in old_body.into_iter().enumerate() {
                while let Some(&(ins_pos, ins_id)) = ins_it.peek()
                    && ins_pos == pos
                {
                    new_body.push(ins_id);
                    ins_it.next();
                }
                if !removed[pos] {
                    new_body.push(id);
                }
            }
            for (_, ins_id) in ins_it {
                new_body.push(ins_id);
            }
            self.blocks[b].body = new_body;
        }
        if !repl_extract.is_empty() {
            for inst in &mut self.insts {
                if let Op::Extract(V::Inst(src), k) = inst.op
                    && let Some(&(new_v, new_k)) = repl_extract.get(&(src, k))
                {
                    inst.op = Op::Extract(new_v, new_k);
                }
            }
        }
        any_changed
    }

    /// The offset inside the host's bound on a raw access (`Shader::op`: `UMin(x,
    /// 0x7FFFFFC0)`), if `v` is that bound. (Not in pull request 3145, whose passes
    /// see the bound as an opaque value and so join no read of a computed place:
    /// reads at `min(base + k, L)` for adjacent `k` read the same dwords as one read
    /// at `min(base + k0, L)` wherever `base + k` stays at or below `L`; past it every
    /// form reads past the end of every host view, which bounds the access: zeros.)
    pub(super) fn raw_clamp(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        if self.funcs[*f as usize].name != "dx.op.binary.i32" {
            return None;
        }
        let [op, x, limit] = args.as_slice() else { return None };
        (self.int_k(*op) == Some((32, 40)) && self.int_k(*limit) == Some((32, 0x7FFF_FFC0))).then_some(*x)
    }

    /// `v` as a base plus a constant byte offset (pull request 3145).
    pub(super) fn raw_addr_base_offset(&self, v: V) -> Option<(Option<V>, u32)> {
        if let Some((32, k)) = self.int_k(v) {
            return Some((None, k as u32));
        }
        if let V::Inst(id) = v {
            match &self.insts[id as usize].op {
                Op::Bin(Bin::Add, a, b) => {
                    if let Some((32, k)) = self.int_k(*b) {
                        return Some((Some(*a), k as u32));
                    }
                    if let Some((32, k)) = self.int_k(*a) {
                        return Some((Some(*b), k as u32));
                    }
                }
                Op::Bin(Bin::Or, a, b) => {
                    let (base, k) = if let Some((32, k)) = self.int_k(*b) {
                        (*a, k as u32)
                    } else if let Some((32, k)) = self.int_k(*a) {
                        (*b, k as u32)
                    } else {
                        return Some((Some(v), 0));
                    };
                    if k == 0 || self.low_zero_bits(base) >= (32 - k.leading_zeros()) {
                        return Some((Some(base), k));
                    }
                }
                _ => {}
            }
        }
        Some((Some(v), 0))
    }

    /// Low bits of `v` known to be zero (pull request 3145).
    fn low_zero_bits(&self, v: V) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return (k as u32).trailing_zeros();
        }
        let V::Inst(id) = v else {
            return 0;
        };
        match &self.insts[id as usize].op {
            Op::Bin(Bin::Shl, _, s) => self.int_k(*s).map_or(0, |(_, k)| k.min(32) as u32),
            Op::Bin(Bin::Mul | Bin::And, a, b) => {
                let za = self.int_k(*a).map_or(0, |(_, k)| (k as u32).trailing_zeros());
                let zb = self.int_k(*b).map_or(0, |(_, k)| (k as u32).trailing_zeros());
                za.max(zb)
            }
            _ => 0,
        }
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Simplifies the CFG in place by folding identical-target conditional
    /// branches (`CondBr(_, t, t)` -> `Br(t)`), threading empty phi-free
    /// trampolines into phi-free targets, and coalescing single-predecessor
    /// unconditional chains (`a: Br(b)` into `a`).
    fn simplify_cfg(&mut self, reached: Option<Vec<bool>>) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let mut reached = reached.unwrap_or_else(|| self.reached());
        let mut pred_count = vec![0usize; n];
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                pred_count[s] += 1;
            }
        }
        let resolve_opt = |repl: &[Option<V>], v: V| -> V {
            if repl.is_empty() { v } else { resolve(repl, v) }
        };
        let mut repl: Vec<Option<V>> = Vec::new();
        let mut phi_marks = vec![0u32; self.insts.len()];
        let mut phi_gen = 0u32;
        let mut any_changed = false;
        let mut any_phi_replaced = false;

        loop {
            let mut round = false;

            // 1. Fold `CondBr(_, t, t)` -> `Br(t)` when every phi in `t`
            // agrees on a single incoming value for `b`.
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let mut can_fold = true;
                for &p in &self.blocks[t].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        can_fold = false;
                        break;
                    };
                    let mut vals = incoming
                        .iter()
                        .filter(|&&(_, from)| from == b)
                        .map(|&(v, _)| resolve_opt(&repl, v));
                    if let Some(first) = vals.next()
                        && !vals.all(|v| v == first)
                    {
                        can_fold = false;
                        break;
                    }
                }
                if !can_fold {
                    continue;
                }
                for &p in &self.blocks[t].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from == b {
                                if kept_one {
                                    return false;
                                }
                                kept_one = true;
                            }
                            true
                        });
                    }
                }
                self.blocks[b].term = Some(Term::Br(t));
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            // 2. Coalesce single-predecessor unconditional fallthrough `a -> b`.
            for a in 0..n {
                if !reached[a] {
                    continue;
                }
                while let Some(Term::Br(b)) = self.blocks[a].term {
                    if b == 0 || b == a || pred_count[b] != 1 {
                        break;
                    }
                    let mut phi_vals: Vec<(u32, V)> = Vec::new();
                    let mut ok = true;
                    if !self.blocks[b].phis.is_empty() {
                        phi_gen += 1;
                        for &pid in &self.blocks[b].phis {
                            phi_marks[pid as usize] = phi_gen;
                        }
                    }
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            ok = false;
                            break;
                        };
                        let mut from_a = incoming
                            .iter()
                            .filter(|&&(_, from)| from == a)
                            .map(|&(v, _)| resolve_opt(&repl, v));
                        let Some(first) = from_a.next() else {
                            ok = false;
                            break;
                        };
                        if !from_a.all(|v| v == first) {
                            ok = false;
                            break;
                        }
                        if let V::Inst(id) = first {
                            if phi_marks[id as usize] == phi_gen {
                                ok = false;
                                break;
                            }
                            #[cfg(debug_assertions)]
                            debug_assert!(
                                !self.blocks[b].body.contains(&id),
                                "coalesced block {b} phi references instruction {id} in its own body"
                            );
                        }
                        phi_vals.push((p, first));
                    }
                    if !ok {
                        break;
                    }
                    if !phi_vals.is_empty() && repl.is_empty() {
                        repl.resize(self.insts.len(), None);
                    }
                    for (p, v) in phi_vals {
                        repl[p as usize] = Some(v);
                        any_phi_replaced = true;
                    }
                    let b_body = std::mem::take(&mut self.blocks[b].body);
                    let b_term = self.blocks[b].term.take();
                    self.blocks[b].phis.clear();
                    self.blocks[a].body.extend(b_body);
                    self.blocks[a].term = b_term;
                    reached[b] = false;
                    pred_count[b] = 0;

                    let succs = successors(b_term);
                    for (idx, &s) in succs.iter().enumerate() {
                        if succs[..idx].contains(&s) {
                            continue;
                        }
                        for &q in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[q as usize].op {
                                for (_, from) in incoming.iter_mut() {
                                    if *from == b {
                                        *from = a;
                                    }
                                }
                            }
                        }
                    }
                    round = true;
                    any_changed = true;
                }
            }

            // 3. Thread jumps through empty phi-free trampolines (`e: Br(t)` with
            //    phi-free `t != 0`): `CondBr` threading preserves critical-edge
            //    splitters (dedicated exits and preheaders), while `Br` threading
            //    may point multiple predecessors at a phi-free target (repaired by
            //    `single_latches()` before `write()`):
            //    - Fold dead diamonds (`CondBr(_, a, b)` where both arms reach the
            //      same phi-free target `t`) -> `Br(t)`.
            //    - Thread `Br(dst)` -> `Br(t)`.
            //    - Thread a `CondBr` arm only when it holds the unique entry chain
            //      to a single-predecessor `t`.
            let mut thread_next = vec![None; n];
            for e in 1..n {
                if reached[e]
                    && self.blocks[e].phis.is_empty()
                    && self.blocks[e].body.is_empty()
                    && let Some(Term::Br(t)) = self.blocks[e].term
                    && t != 0
                    && t != e
                    && self.blocks[t].phis.is_empty()
                {
                    thread_next[e] = Some(t);
                }
            }
            let mut state = vec![0u8; n];
            state[0] = 2;
            let mut dest: Vec<usize> = (0..n).collect();
            let mut stack: Vec<usize> = Vec::new();
            for start in 1..n {
                if state[start] != 0 || thread_next[start].is_none() {
                    state[start] = 2;
                    continue;
                }
                stack.clear();
                let mut cur = start;
                let final_dest = loop {
                    if state[cur] == 2 {
                        break dest[cur];
                    }
                    if state[cur] == 1 {
                        let cyc_start =
                            stack.iter().position(|&b| b == cur).expect("cycle node on stack");
                        let rep = stack[cyc_start..]
                            .iter()
                            .copied()
                            .min_by_key(|&b| (pred_count[b] <= 1, b))
                            .expect("non-empty cycle");
                        if let Some(old_next) = thread_next[rep].take() {
                            self.blocks[rep].term = Some(Term::Br(rep));
                            pred_count[old_next] -= 1;
                            pred_count[rep] += 1;
                            round = true;
                            any_changed = true;
                        }
                        break rep;
                    }
                    if let Some(nxt) = thread_next[cur] {
                        state[cur] = 1;
                        stack.push(cur);
                        cur = nxt;
                    } else {
                        state[cur] = 2;
                        dest[cur] = cur;
                        break cur;
                    }
                };
                for b in stack.drain(..) {
                    state[b] = 2;
                    dest[b] = final_dest;
                }
            }

            let can_single_thread = |arm: usize, target: usize, pred_count: &[usize]| -> bool {
                if arm == target || !reached[target] || pred_count[target] != 1 {
                    return false;
                }
                let mut cur = arm;
                let mut steps = 0usize;
                while cur != target {
                    if pred_count[cur] != 1 || steps >= n {
                        return false;
                    }
                    let Some(nxt) = thread_next[cur] else {
                        return false;
                    };
                    cur = nxt;
                    steps += 1;
                }
                true
            };

            // Phase 3A: rewrite non-trampoline predecessors first so trampolines keep
            // stable terminators until Phase 3B reaps dead ones.
            for p in 0..n {
                if !reached[p] || thread_next[p].is_some() {
                    continue;
                }
                match self.blocks[p].term {
                    Some(Term::Br(dst)) => {
                        let ta = dest[dst];
                        if ta != dst {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[dst] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        }
                    }
                    Some(Term::CondBr(c, a, b)) => {
                        let (ta, tb) = (dest[a], dest[b]);
                        if ta == tb && self.blocks[ta].phis.is_empty() {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[a] -= 1;
                            pred_count[b] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        } else if ta != tb {
                            let mut na = a;
                            let mut nb = b;
                            let mut term_changed = false;
                            if a != ta && can_single_thread(a, ta, &pred_count) {
                                na = ta;
                                pred_count[a] -= 1;
                                pred_count[ta] += 1;
                                term_changed = true;
                            }
                            if b != tb && can_single_thread(b, tb, &pred_count) {
                                nb = tb;
                                pred_count[b] -= 1;
                                pred_count[tb] += 1;
                                term_changed = true;
                            }
                            if term_changed {
                                self.blocks[p].term = Some(Term::CondBr(c, na, nb));
                                round = true;
                                any_changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }

            let reap_dead_trampolines = |blocks: &mut [super::Block],
                                         reached: &mut [bool],
                                         pred_count: &mut [usize],
                                         thread_next: &[Option<usize>],
                                         round: &mut bool,
                                         any_changed: &mut bool| {
                let mut dead_q = Vec::new();
                for e in 1..n {
                    if reached[e] && pred_count[e] == 0 && thread_next[e].is_some() {
                        dead_q.push(e);
                    }
                }
                let mut qi = 0;
                while qi < dead_q.len() {
                    let e = dead_q[qi];
                    qi += 1;
                    if !reached[e] {
                        continue;
                    }
                    if let Some(Term::Br(nxt)) = blocks[e].term {
                        reached[e] = false;
                        blocks[e].term = None;
                        pred_count[nxt] -= 1;
                        if reached[nxt] && pred_count[nxt] == 0 && thread_next[nxt].is_some() {
                            dead_q.push(nxt);
                        }
                        *round = true;
                        *any_changed = true;
                    }
                }
            };

            // Phase 3B: reap dead trampolines using live terminators.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            // Phase 3C: shorten any surviving trampoline chains (critical-edge splitters).
            for e in 1..n {
                if !reached[e] || thread_next[e].is_none() {
                    continue;
                }
                if let Some(Term::Br(dst)) = self.blocks[e].term {
                    let ta = dest[dst];
                    if ta != dst {
                        self.blocks[e].term = Some(Term::Br(ta));
                        pred_count[dst] -= 1;
                        pred_count[ta] += 1;
                        round = true;
                        any_changed = true;
                    }
                }
            }

            // Phase 3D: reap interior trampolines orphaned by Phase 3C.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            if !round {
                break;
            }
        }

        if any_phi_replaced {
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for (b, blk) in blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
        }

        any_changed
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// Keeps the instructions with an effect, the branch conditions, and what
    /// they read, transitively; empties unreachable blocks and returns
    /// reachability (leaving function/table cleanup to [`Self::optimise`]).
    pub(super) fn drop_dead_insts(&mut self, effects: &[Effect]) -> Vec<bool> {
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        reached
    }

    /// Retypes `i32` PHI nodes whose only incoming edges and non-PHI uses are
    /// `bitcast f32 <-> i32` (or constant float bit patterns / peer candidates)
    /// directly to `f32`, eliminating loop-edge bitcasts.
    fn retype_float_phis(&mut self) -> bool {
        let Some(i32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let Some(f32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32))
        else {
            return false;
        };

        let n_insts = self.insts.len();
        let mut is_cand = vec![false; n_insts];
        let mut init_cands: Vec<u32> = Vec::new();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if self.insts[p as usize].ty == i32t
                    && matches!(&self.insts[p as usize].op, Op::Phi(inc) if !inc.is_empty())
                {
                    is_cand[p as usize] = true;
                    init_cands.push(p);
                }
            }
        }
        if init_cands.is_empty() {
            return false;
        }

        let mut non_phi_users: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut phi_consumers: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut phi_inputs: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(src) = v
                            && is_cand[src as usize]
                        {
                            phi_consumers.entry(src).or_default().push(p);
                            if is_cand[p as usize] {
                                phi_inputs.entry(p).or_default().push(src);
                            }
                        }
                    }
                }
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && is_cand[src as usize]
                    {
                        non_phi_users.entry(src).or_default().push(id);
                    }
                });
            }
        }

        let is_bitcast_f32_to_i32 = |m: &Self, v: V| -> Option<V> {
            let V::Inst(src) = v else { return None };
            match m.insts[src as usize].op {
                Op::Cast(Cast::Bitcast, f_val) if m.type_of(f_val) == f32t => Some(f_val),
                _ => None,
            }
        };
        let is_bitcast_i32_to_f32 = |m: &Self, uid: u32, pid: u32| -> bool {
            matches!(
                m.insts[uid as usize].op,
                Op::Cast(Cast::Bitcast, V::Inst(src)) if src == pid && m.insts[uid as usize].ty == f32t
            )
        };

        for &p in &init_cands {
            let ok = non_phi_users
                .get(&p)
                .is_none_or(|us| us.iter().all(|&u| is_bitcast_i32_to_f32(self, u, p)));
            if !ok {
                is_cand[p as usize] = false;
            }
        }

        let prune = |m: &Self, is_cand: &mut [bool]| {
            let mut work = std::collections::VecDeque::new();
            let mut in_q = vec![false; n_insts];
            for &p in &init_cands {
                if is_cand[p as usize] {
                    work.push_back(p);
                    in_q[p as usize] = true;
                }
            }
            while let Some(p) = work.pop_front() {
                in_q[p as usize] = false;
                if !is_cand[p as usize] {
                    continue;
                }
                let consumers_ok = phi_consumers
                    .get(&p)
                    .is_none_or(|qs| qs.iter().all(|&q| is_cand[q as usize]));
                let inputs_ok = consumers_ok
                    && match &m.insts[p as usize].op {
                        Op::Phi(inc) => inc.iter().all(|&(v, _)| match v {
                            V::Inst(src) => is_cand[src as usize] || is_bitcast_f32_to_i32(m, v).is_some(),
                            V::Const(c) => match m.consts[c as usize].1 {
                                Const::Int(bits) => {
                                    let b32 = bits as u32;
                                    !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
                                }
                                Const::Undef => true,
                                _ => false,
                            },
                            _ => false,
                        }),
                        _ => false,
                    };
                if !inputs_ok {
                    is_cand[p as usize] = false;
                    for &q in phi_consumers.get(&p).into_iter().flatten() {
                        if is_cand[q as usize] && !in_q[q as usize] {
                            in_q[q as usize] = true;
                            work.push_back(q);
                        }
                    }
                    for &src in phi_inputs.get(&p).into_iter().flatten() {
                        if is_cand[src as usize] && !in_q[src as usize] {
                            in_q[src as usize] = true;
                            work.push_back(src);
                        }
                    }
                }
            }
        };
        prune(self, &mut is_cand);

        let mut reaches_bitcast = vec![false; n_insts];
        let mut rq = std::collections::VecDeque::new();
        for &p in &init_cands {
            if is_cand[p as usize] && !non_phi_users.get(&p).is_none_or(Vec::is_empty) {
                reaches_bitcast[p as usize] = true;
                rq.push_back(p);
            }
        }
        while let Some(q) = rq.pop_front() {
            for &src in phi_inputs.get(&q).into_iter().flatten() {
                if is_cand[src as usize] && !reaches_bitcast[src as usize] {
                    reaches_bitcast[src as usize] = true;
                    rq.push_back(src);
                }
            }
        }
        for &p in &init_cands {
            is_cand[p as usize] &= reaches_bitcast[p as usize];
        }
        prune(self, &mut is_cand);

        let mut cand_list: Vec<u32> = init_cands
            .iter()
            .copied()
            .filter(|&p| is_cand[p as usize])
            .collect();
        if cand_list.is_empty() {
            return false;
        }
        cand_list.sort_unstable();

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        for &p in &cand_list {
            if let Some(users) = non_phi_users.get(&p) {
                for &u in users {
                    repl[u as usize] = Some(V::Inst(p));
                }
            }
        }
        let mut new_phis: Vec<(u32, Vec<(V, usize)>)> = Vec::with_capacity(cand_list.len());
        for &p in &cand_list {
            let Op::Phi(inc) = self.insts[p as usize].op.clone() else {
                continue;
            };
            let mut next_inc = Vec::with_capacity(inc.len());
            for (v, pred_blk) in inc {
                let mapped = match v {
                    V::Inst(src) if is_cand[src as usize] => V::Inst(src),
                    V::Inst(src) => match self.insts[src as usize].op {
                        Op::Cast(Cast::Bitcast, f_val) => resolve(&repl, f_val),
                        _ => unreachable!(),
                    },
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits) => self.f32(bits as u32),
                        Const::Undef => self.undef(f32t),
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                };
                next_inc.push((mapped, pred_blk));
            }
            new_phis.push((p, next_inc));
        }
        for (p, next_inc) in new_phis {
            self.insts[p as usize].ty = f32t;
            self.insts[p as usize].op = Op::Phi(next_inc);
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| repl[id as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let half = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Half;
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
            }
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != target {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native_low_precision |= half(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let ty = self.type_of(v);
                    u.int64 |= wide(ty);
                    u.native_low_precision |= half(ty);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Atomic64 => u.atomic64 = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::Other => {}
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            // A stale instruction (one that left its block) may hold a number
            // an earlier pass already dropped: leave it, nothing reads it.
            V::Global(g) if used.get(g as usize) == Some(&true) => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used.get(*f as usize) == Some(&true)
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum RefKey {
        Bin(u8, V, V),
        Cast(u8, Ty, V),
        Cmp(u8, V, V),
        Select(V, V, V),
        Extract(V, u32),
        Call(u32, Vec<V>),
        Gep(Ty, V, Vec<V>),
        Load(V),
    }

    fn ref_key(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<RefKey> {
        let inst = &insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
                let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                RefKey::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => RefKey::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
            Op::Extract(a, n) => RefKey::Extract(*a, *n),
            Op::Call(f, args) => RefKey::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => RefKey::Load(*p),
            _ => return None,
        })
    }

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));

        // Build a diverse pool of instructions covering all 8 keyable Op variants
        // (including commutative int vs non-commutative float Bin, duplicate Calls/Geps)
        // plus unkeyable Phi/Store.
        let mut insts = Vec::new();
        let vals = [V::Const(0), V::Const(1), V::Const(2), V::Const(3), V::Const(4), V::Const(5)];
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    // Commutative int Add (reversed on round 1 -> must collide!)
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative float Add (reversed -> must NOT collide when a != b!)
                    insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative int Sub
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Sub, x, y) });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]) });
                insts.push(Inst { ty: i1t, op: Op::Cmp(pred::EQ, vals[(k % 6) as usize], vals[((k + 1) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Select(vals[0], vals[(k % 6) as usize], vals[((k + 2) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Extract(vals[(k % 6) as usize], k % 4) });
                insts.push(Inst { ty: i32t, op: Op::Call(k % 3, vec![vals[0], vals[(k % 6) as usize], vals[((k + 3) % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Load(vals[(k % 6) as usize]) });
            }
            insts.push(Inst { ty: i32t, op: Op::Phi(vec![(vals[0], 0)]) });
            insts.push(Inst { ty: i32t, op: Op::Store(vals[0], vals[1]) });
        }

        let mut set = InstSet::default();
        let mut ref_map: HashMap<RefKey, V> = HashMap::new();
        let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000 {
            let action = next() % 10;
            if action == 0 && !active.is_empty() && step % 37 == 0 {
                set.clear();
                ref_map.clear();
                active.clear();
                assert_eq!(set.len, 0);
            } else if action < 4 && !active.is_empty() {
                // Remove from arbitrary position to exercise backward-shift across wrap boundaries.
                let pos = (next() as usize) % active.len();
                let (hash, idx, key) = active.swap_remove(pos);
                set.remove(hash, idx);
                let removed = ref_map.remove(&key);
                assert_eq!(removed, Some(V::Inst(idx)));
                assert_eq!(set.len, ref_map.len());
            } else {
                let idx = (next() as usize % insts.len()) as u32;
                let rk = ref_key(&insts, &types, idx);
                match (set.get_or_insert(&insts, &types, idx), rk) {
                    (Lookup::Unkeyable, None) => {}
                    (Lookup::Hit(got), Some(key)) => {
                        assert_eq!(ref_map.get(&key).copied(), Some(got));
                    }
                    (Lookup::Inserted(hash), Some(key)) => {
                        assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                        active.push((hash, idx, key));
                    }
                    other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                }
                assert_eq!(set.len, ref_map.len());
            }
        }
        // Drain everything in reverse (LIFO dominator-tree pattern).
        while let Some((hash, idx, key)) = active.pop() {
            set.remove(hash, idx);
            assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
        }
        assert_eq!(set.len, 0);
        assert!(ref_map.is_empty());
    }

    fn build_random_module(seed: u64) -> Module {
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);

        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);

        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);

        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function("dx.op.waveReadLaneFirst.i32", f_wave_ty, Some(Attr::ReadOnly), false);

        // Unused function + unused constant table to exercise DEAD cleanup.
        let f_dead_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_dead_ty);
        let _f_dead = m.function("dx.op.unusedHelper", f_dead_ty, Some(Attr::ReadNone), false);
        let arr_ty = m.array(4, i32t);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let tbl_init = m.aggregate(arr_ty, &[c0, c1, c2, c3]);
        let live_tbl = m.constant_global("live_tbl", tbl_init);
        let _dead_tbl = m.constant_global("dead_tbl", tbl_init);
        let lds = m.global("lds", arr_ty, 3);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_join = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_srv = m.aggregate(bind_ty, &[slot, slot, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_bin = m.i32(40);
        let op_wave = m.i32(118);
        let b_false = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_raw = m.call(b_entry, f_bind, vec![op_bind, bind_srv, slot, b_false]);
        let h_srv = m.call(b_entry, f_ann, vec![op_ann, h_raw, props]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![op_ann, h_uav_raw, props]);

        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let mut pool: Vec<V> = vec![c0, c1, c2, c3];

        // Entry: fixed loads, ALU, branch facts (And / Cmp).
        for k in 0..8 {
            let off = m.i32(((next() % 4) as u32) * 4);
            let r = m.call(b_entry, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
            let v = m.extract(b_entry, r, (k % 4) as u32);
            pool.push(v);
        }
        let cmp_a = m.cmp(b_entry, pred::IULT, pool[4], pool[5]);
        let cmp_b = m.cmp(b_entry, pred::NE, pool[6], c0);
        let cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Both branches emit redundant ALU, opposite compares, selects, casts, GEPs, loads, waves.
        let mut branch_out = [c0; 2];
        for (bi, &blk) in [b_then, b_else].iter().enumerate() {
            let mut local = pool.clone();
            for _ in 0..24 {
                let a = local[next() as usize % local.len()];
                let b = local[next() as usize % local.len()];
                let v = match next() % 8 {
                    0 => m.bin(blk, Bin::Add, a, b),
                    1 => m.bin(blk, Bin::Xor, a, b),
                    2 => m.bin(blk, Bin::And, a, b),
                    3 => {
                        let f = m.cast(blk, Cast::Bitcast, a, f32t);
                        m.cast(blk, Cast::Bitcast, f, i32t)
                    }
                    4 => {
                        let c = m.cmp(blk, pred::IUGE, pool[4], pool[5]);
                        m.select(blk, c, a, b)
                    }
                    5 => {
                        let off = m.i32(((next() % 4) as u32) * 4);
                        let r = m.call(blk, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
                        m.extract(blk, r, 0)
                    }
                    6 => m.call(blk, f_bin, vec![op_bin, a, b]),
                    _ => {
                        let p = m.element(blk, live_tbl, c1);
                        m.load(blk, p)
                    }
                };
                local.push(v);
            }
            let last_v = *local.last().unwrap();
            let w1 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let w2 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let sum = m.bin(blk, Bin::Add, w1, w2);
            if bi == 0 && seed.is_multiple_of(2) {
                let p = m.element(blk, lds, c0);
                m.store(blk, p, sum);
            }
            branch_out[bi] = sum;
            m.terminate(blk, Term::Br(b_join));
        }

        // Duplicate phis in join block -> REUSE deduplicates them.
        let p1 = m.phi(b_join, i32t);
        let p2 = m.phi(b_join, i32t);
        m.set_phi(p1, vec![(branch_out[0], b_then), (branch_out[1], b_else)]);
        m.set_phi(p2, vec![(branch_out[1], b_else), (branch_out[0], b_then)]);
        let joined = m.bin(b_join, Bin::Add, p1, p2);
        // Constant branch on some seeds to exercise prune().
        if seed.is_multiple_of(3) {
            let always = m.bool(true);
            m.terminate(b_join, Term::CondBr(always, b_loop, b_exit));
        } else {
            m.terminate(b_join, Term::Br(b_loop));
        }

        // Loop with induction phi + invariant table read.
        let l_phi = m.phi(b_loop, i32t);
        let inv_r = m.call(b_loop, f_load, vec![op_load, h_srv, c0, undef, mask15, four]);
        let inv_v = m.extract(b_loop, inv_r, 0);
        let l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
        let l_cmp = m.cmp(b_loop, pred::IULT, l_next, c16);
        m.set_phi(l_phi, vec![(joined, b_join), (l_next, b_loop)]);
        m.terminate(b_loop, Term::CondBr(l_cmp, b_loop, b_exit));

        let exit_phi = m.phi(b_exit, i32t);
        if seed.is_multiple_of(3) {
            m.set_phi(exit_phi, vec![(joined, b_join), (l_next, b_loop)]);
        } else {
            m.set_phi(exit_phi, vec![(l_next, b_loop)]);
        }
        m.call(
            b_exit,
            f_store,
            vec![op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four],
        );
        m.terminate(b_exit, Term::Ret);
        m
    }

    #[test]
    fn optimise_usage_and_write_are_deterministic_across_random_modules() {
        for seed in 0..50u64 {
            let mut m1 = build_random_module(seed);
            let mut m2 = build_random_module(seed);
            m1.optimise(ALL);
            m2.optimise(ALL);
            assert_eq!(m1.usage(), m2.usage());
            m1.single_latches();
            m2.single_latches();
            let b1 = m1.write();
            let b2 = m2.write();
            assert_eq!(b1, b2, "non-deterministic output on seed {seed}");
            assert!(b1.starts_with(b"BC\xC0\xDE"));
            // Unused helper function & unused constant table must be dropped.
            assert!(!m1.funcs.iter().any(|f| f.name == "dx.op.unusedHelper"));
            assert!(!m1.globals.iter().any(|g| g.name == "dead_tbl"));
        }
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_bitcode_opt_and_write() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1) Print combined digest of 50 seeded modules (for cross-branch bit-exact checks).
        let mut digest = blake3::Hasher::new();
        for seed in 0..50u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let u = m.usage();
            m.single_latches();
            let bytes = m.write();
            digest.update(&[
                u8::from(u.wave_ops),
                u8::from(u.int64),
                u8::from(u.typed_uav_loads),
                u8::from(u.heap_views),
                u8::from(u.heap_samplers),
                u8::from(u.atomic64),
            ]);
            digest.update(&(bytes.len() as u64).to_le_bytes());
            digest.update(&bytes);
        }
        println!("50-module blake3={}", digest.finalize().to_hex());

        // 2) Benchmark building + optimising + writing 2,000 complex modules.
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for seed in 0..2_000u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let _ = black_box(m.usage());
            m.single_latches();
            total_bytes += black_box(m.write()).len();
        }
        let elapsed_mod = t0.elapsed();

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders × 400 loop steps).
        let mut big_digest = blake3::Hasher::new();
        let t1 = Instant::now();
        let mut big_bytes = 0usize;
        for k in 0..200u32 {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let four = s.m.i32(4);
            let mut acc = s.m.i32(k);
            for step in 0..400u32 {
                let off = s.m.i32((step % 32) * 4);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask, four]);
                let v0 = s.m.extract(b, r, 0);
                let v1 = s.m.extract(b, r, 1);
                let m0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let m1 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let sum = s.m.bin(b, Bin::Add, m0, m1);
                acc = s.m.bin(b, Bin::Xor, acc, sum);
            }
            let out_off = s.m.i32(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, out_off, undef, acc, acc, acc, acc, mask, four]);
            s.m.terminate(b, Term::Ret);
            let dxil = black_box(s.finish());
            if k < 4 {
                big_digest.update(&dxil);
            }
            big_bytes += dxil.len();
        }
        let elapsed_big = t1.elapsed();
        println!("large-shader blake3={}", big_digest.finalize().to_hex());

        println!(
            "2000 complex modules (build+opt+usage+write): {:.2}ms ({total_bytes} bytes)",
            elapsed_mod.as_secs_f64() * 1e3
        );
        println!(
            "200 large shaders (Shader::op+opt+write+md5): {:.2}ms ({big_bytes} bytes)",
            elapsed_big.as_secs_f64() * 1e3
        );
    }

    /// Three one-dword reads of one read-only raw view at a base plus 0, 4 and 8 (each
    /// result only taken apart), summed and stored; with `store`, a store to the written
    /// view between the first read and the second.
    fn three_read_module(store: bool) -> Module {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);
        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let (c0, c1, c4, c8, c11) = (m.i32(0), m.i32(1), m.i32(4), m.i32(8), m.i32(11));
        let space = m.i32(ROOT_CBV_SPACE);
        let (srv_cls, uav_cls) = (m.i8(0), m.i8(1));
        let bind_srv = m.aggregate(bind_ty, &[c0, c0, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let (op_bind, op_ann, op_load, op_store) = (m.i32(217), m.i32(216), m.i32(139), m.i32(140));
        let no = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h = m.call(b, f_bind, vec![op_bind, bind_srv, c0, no]);
        let srv = m.call(b, f_ann, vec![op_ann, h, props]);
        let h = m.call(b, f_bind, vec![op_bind, bind_uav, c1, no]);
        let uav = m.call(b, f_ann, vec![op_ann, h, props]);
        let undef = m.undef(i32t);
        let (one, all) = (m.i8(1), m.i8(15));
        let read = |m: &mut Module, at: V| {
            let r = m.call(b, f_load, vec![op_load, srv, at, undef, one, c4]);
            m.extract(b, r, 0)
        };
        let base = read(&mut m, c0);
        let x0 = read(&mut m, base);
        if store {
            m.call(b, f_store, vec![op_store, uav, base, undef, x0, x0, x0, x0, all, c4]);
        }
        let a4 = m.bin(b, Bin::Add, base, c4);
        let x1 = read(&mut m, a4);
        let a8 = m.bin(b, Bin::Add, base, c8);
        let x2 = read(&mut m, a8);
        let s = m.bin(b, Bin::Add, x0, x1);
        let s = m.bin(b, Bin::Add, s, x2);
        m.call(b, f_store, vec![op_store, uav, c0, undef, s, s, s, s, all, c4]);
        m.terminate(b, Term::Ret);
        m
    }

    /// `LARP_LEGACY_MUL_PROVE` leaves a guard out after the clean-up rounds, and the
    /// dead pass then takes its compare. Must fail: the dead pass skipped because a round
    /// had run it (`dead_clean`), which leaves the unread compare in the shader.
    #[test]
    fn a_legacy_guard_proved_needless_leaves_no_compare() {
        use crate::emit::bitcode::pred;
        use crate::emit::xcost::Override;
        let compares = |legacy: bool| {
            let _o = Override::set(0, legacy, 0);
            // Three reads and a store of their sum; here the sum is one factor of a
            // guarded product of unsigned integers, which the pass proves needless.
            let mut m = three_read_module(false);
            let store = *m.blocks[0].body.last().expect("the store");
            let Op::Call(f, args) = m.insts[store as usize].op.clone() else { panic!("the store is a call") };
            m.blocks[0].body.pop();
            let float = m.float();
            let i32t = m.int(32);
            let x = m.cast(0, Cast::UiToFp, args[4], float);
            let zero = m.f32(0);
            let c = m.cmp(0, pred::OEQ, x, zero);
            let product = m.bin(0, Bin::Mul, x, x);
            let guarded = m.select(0, c, zero, product);
            let bits = m.cast(0, Cast::Bitcast, guarded, i32t);
            let mut args = args;
            for a in &mut args[4..8] {
                *a = bits;
            }
            m.call(0, V::Func(f), args);
            m.optimise(ALL);
            m.blocks.iter().flat_map(|b| &b.body).filter(|&&i| matches!(m.insts[i as usize].op, Op::Cmp(..))).count()
        };
        assert_eq!(compares(false), 1, "the guard is not there with the switch off (positive control)");
        assert_eq!(compares(true), 0, "the guard's compare stayed");
    }

    /// The dwords each raw read of `m` reads (its mask's bits), in order.
    fn read_widths(m: &Module) -> Vec<u32> {
        m.blocks
            .iter()
            .flat_map(|blk| blk.body.iter())
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad.") => {
                    m.int_k(args[4]).map(|(_, k)| (k as u32).count_ones())
                }
                _ => None,
            })
            .collect()
    }

    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    /// `LARP_CUT_LICM` (the fork's #4536 test, ours): a guarded one-block loop; the
    /// arithmetic, constant divisions and the constant-buffer row of the header leave it for
    /// a preheader split off the conditional entry; divisions by a value that may be 0 or
    /// -1, a buffer read through a view not known read-only and a wave operation stay. Off,
    /// nothing moves and the module is the same bytes. The planted form (a division by a
    /// value that may be 0 moved out) is caught.
    #[test]
    fn cut_licm_moves_only_what_cannot_fault_and_catches_a_moved_division() {
        use crate::emit::xcost::{CUT_LICM, SPEC_PLANT, SpecOverride};
        fn in_block(m: &Module, b: usize, v: V) -> bool {
            let V::Inst(i) = v else { panic!() };
            m.blocks[b].body.contains(&i)
        }
        let build = || {
            let mut k = kit();
            let i32t = k.m.int(32);
            let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
            let cfty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let inp = k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
            let wave = k.m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
            let (k0, k1, k3, k7, k59) = (k.m.i32(0), k.m.i32(1), k.m.i32(3), k.m.i32(7), k.m.i32(59));
            let km1 = k.m.i32(u32::MAX);
            let n = k.m.call(k.b, inp, vec![k0, k0]);
            let a = k.m.call(k.b, inp, vec![k1, k0]);
            let d = k.m.call(k.b, inp, vec![k1, k1]);
            let enter = k.m.cmp(k.b, pred::IUGT, n, k0);
            let (head, exit) = (k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::CondBr(enter, head, exit));
            let idx = k.m.phi(head, i32t);
            let acc = k.m.phi(head, i32t);
            let mul = k.m.bin(head, Bin::Mul, a, k3);
            let add = k.m.bin(head, Bin::Add, mul, k7);
            let div_by_3 = k.m.bin(head, Bin::UDiv, add, k3);
            let row = k.m.call(head, cb, vec![k59, k0, k1]);
            let div_by_d = k.m.bin(head, Bin::UDiv, a, d);
            let rem_by_d = k.m.bin(head, Bin::URem, a, d);
            let sdiv_by_m1 = k.m.bin(head, Bin::SDiv, a, km1);
            let read = k.m.call(head, k.reads, vec![k0, k1]);
            let lane = k.m.call(head, wave, vec![a, k1]);
            let mut sum = acc;
            for v in [div_by_3, row, div_by_d, rem_by_d, sdiv_by_m1, read, lane] {
                sum = k.m.bin(head, Bin::Add, sum, v);
            }
            let next_idx = k.m.bin(head, Bin::Add, idx, k1);
            let more = k.m.cmp(head, pred::IULT, next_idx, n);
            k.m.terminate(head, Term::CondBr(more, head, exit));
            k.m.set_phi(idx, vec![(k0, k.b), (next_idx, head)]);
            k.m.set_phi(acc, vec![(k0, k.b), (sum, head)]);
            let out = k.m.phi(exit, i32t);
            k.m.set_phi(out, vec![(k0, k.b), (sum, head)]);
            k.m.call(exit, k.writes, vec![k0, out]);
            k.m.terminate(exit, Term::Ret);
            (k, head, vec![mul, add, div_by_3, row], vec![div_by_d, rem_by_d, sdiv_by_m1, read, lane])
        };
        // Off: nothing moves; the same bytes as a module never optimised for it.
        let off_bytes = {
            let _arm = SpecOverride::set(0);
            let (mut k, head, hoist, stay) = build();
            let blocks = k.m.blocks.len();
            k.m.optimise(FIXED);
            assert_eq!(k.m.blocks.len(), blocks);
            for v in hoist.iter().chain(&stay) {
                assert!(in_block(&k.m, head, *v));
            }
            k.m.write()
        };
        let on_bytes = {
            let _arm = SpecOverride::set(CUT_LICM);
            let (mut k, head, hoist, stay) = build();
            let entry = k.b;
            k.m.optimise(FIXED);
            let Some(Term::CondBr(_, ph, _)) = k.m.blocks[entry].term else { panic!() };
            assert_ne!(ph, head, "a conditional entry gets a preheader of its own");
            for v in hoist {
                assert!(in_block(&k.m, ph, v) && !in_block(&k.m, head, v), "{v:?} leaves the loop");
            }
            for v in stay {
                assert!(in_block(&k.m, head, v), "{v:?} stays in the loop");
            }
            k.m.write()
        };
        assert_ne!(off_bytes, on_bytes);
        // The plant: the division by `d` (may be 0) moves out: caught.
        let _arm = SpecOverride::set(CUT_LICM | SPEC_PLANT);
        let (mut k, head, _, stay) = build();
        k.m.optimise(FIXED);
        assert!(!in_block(&k.m, head, stay[0]), "the planted division stayed: the plant is not reached");
    }

    /// `LARP_CUT_BARRIERS`: each rule drops its barrier; a store, an LDS store, a read
    /// after a trailing barrier or a weaker covering barrier keeps it; the planted form
    /// (a store between covering barriers ignored) is caught.
    #[test]
    fn cut_barriers_drops_only_barriers_that_order_nothing() {
        use crate::emit::xcost::{CUT_BARRIERS, SPEC_PLANT, SpecOverride};
        #[derive(Clone, Copy)]
        enum S { B(u32), Read, Lds, LdsStore, Store, Out, Add }
        let run = |bits: u32, prog: &[S], ret: bool| -> Vec<u64> {
            let _arm = SpecOverride::set(bits);
            let Kit { mut m, b, reads, writes } = kit();
            let i32t = m.int(32);
            let void = m.void();
            let bty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(bty);
            let barrier = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let oty = m.func_ty(void, vec![i32t, i32t]);
            let out = m.function("dx.op.storeOutput.i32", oty, Some(Attr::NoUnwind), false);
            let arr = m.array(4, i32t);
            let lds = m.global("lds", arr, 3);
            let zero = m.i32(0);
            let k80 = m.i32(80);
            let slot = m.element(b, lds, zero);
            let mut x = zero;
            for st in prog {
                match *st {
                    S::B(mode) => {
                        let k = m.i32(mode);
                        m.call(b, barrier, vec![k80, k]);
                    }
                    S::Read => x = m.call(b, reads, vec![zero, x]),
                    S::Lds => x = m.load(b, slot),
                    S::LdsStore => m.store(b, slot, x),
                    S::Store => {
                        m.call(b, writes, vec![zero, x]);
                    }
                    S::Out => {
                        m.call(b, out, vec![zero, x]);
                    }
                    S::Add => x = m.bin(b, Bin::Add, x, x),
                }
            }
            if ret {
                m.terminate(b, Term::Ret);
            } else {
                let next = m.new_block();
                m.terminate(b, Term::Br(next));
                m.terminate(next, Term::Ret);
            }
            if bits & CUT_BARRIERS != 0 {
                m.drop_barriers();
            }
            m.blocks[b]
                .body
                .iter()
                .filter_map(|&i| match &m.insts[i as usize].op {
                    Op::Call(f, args) => m.barrier_mode(*f, args),
                    _ => None,
                })
                .collect()
        };
        use S::*;
        let on = CUT_BARRIERS;
        let plant = CUT_BARRIERS | SPEC_PLANT;
        // (program, ends in ret, barriers left with the cut on)
        let cases: &[(&[S], bool, &[u64])] = &[
            // Rule 1: covered, arithmetic between; a stronger one stays.
            (&[LdsStore, B(11), Add, B(9), B(15), Lds, Store], true, &[11, 15]),
            // Rule 1 must keep: an LDS store between.
            (&[B(9), LdsStore, B(9), Lds, Store], true, &[9, 9]),
            // Rule 2: reads only between the anchor and the end.
            (&[LdsStore, B(9), Lds, B(9), Read, Lds, B(9), LdsStore], true, &[9, 9]),
            // Rule 2 must keep: an LDS store after the middle one.
            (&[LdsStore, B(9), Lds, B(9), LdsStore, B(9), Lds, Store], true, &[9, 9, 9]),
            // Rule 2 must keep: the end does not cover the middle (no TGSM fence).
            (&[LdsStore, B(9), Lds, B(9), Lds, B(1), LdsStore], false, &[9, 9, 1]),
            // Rule 3: trailing, outputs only after it.
            (&[LdsStore, B(9), Lds, B(9), Add, Out], true, &[9]),
            // Rule 3 must keep: not the end of the program.
            (&[LdsStore, B(9), Lds, Store, B(9), Add, Out], false, &[9, 9]),
            // Rule 3 must keep: a UAV fence, or a read after it.
            (&[Lds, Store, B(11), Out], true, &[11]),
            (&[LdsStore, B(9), Lds, Store, B(9), Lds, Out], true, &[9, 9]),
        ];
        for (n, (prog, ret, want)) in cases.iter().enumerate() {
            let off = run(0, prog, *ret);
            let got = run(on, prog, *ret);
            assert_eq!(&got[..], *want, "case {n}");
            assert!(off.len() >= got.len(), "case {n}");
        }
        // The planted form drops the barrier after an LDS store (case 1).
        assert_eq!(run(plant, cases[1].0, true), vec![9], "the plant was not caught");
    }

    #[test]
    fn cut_fields_and_masks_keep_bits_and_reject_wrong_sites() {
        use crate::emit::xcost::{CUT_BFE, CUT_MASK, SPEC_PLANT, SpecOverride};
        for plant in [0, SPEC_PLANT] {
            let _arm = SpecOverride::set(CUT_BFE | CUT_MASK | plant);
            let Kit { mut m, b, reads, writes } = kit();
            let zero = m.i32(0);
            let x = m.call(b, reads, vec![zero, zero]);
            let (k8, k24, k255, hole) = (m.i32(8), m.i32(24), m.i32(255), m.i32(253));
            let mid = m.bin(b, Bin::LShr, x, k8);
            let get = m.bin(b, Bin::And, mid, k255);
            let high = m.bin(b, Bin::LShr, x, k24);
            let fit = m.bin(b, Bin::And, high, k255);
            let unsafe_mask = m.bin(b, Bin::And, high, hole);
            m.call(b, writes, vec![get, fit]);
            m.call(b, writes, vec![unsafe_mask, x]);
            assert!(m.prove_masks());
            let saved = stores(&m, b);
            assert_eq!(saved[1][0], unsafe_mask);
            assert_eq!(saved[0][1], if plant == 0 { high } else { zero });
            assert!(m.fold_bit_fields());
            let V::Inst(i) = get else { panic!() };
            let Op::Call(_, args) = &m.insts[i as usize].op else { panic!() };
            assert_eq!(m.int_k(args[0]), Some((32, 52)));
            let width = m.int_k(args[1]).unwrap().1;
            let start = m.int_k(args[2]).unwrap().1;
            let input = 0x02ab_cd00u32;
            assert_eq!((input >> start) & ((1 << width) - 1) == 0xcd, plant == 0);
            assert_eq!(saved[0][1] == high && input >> 24 != 0, plant == 0);
            assert_ne!((input >> 24) & 253, input >> 24);
        }
    }

    /// `LARP_XLATE_LOADS=wide` ([`WIDE`]): the three adjacent reads are one three-dword
    /// read; off, they stay; a store between them keeps them apart (the must-fail case: a
    /// join across it reads before the store what the program read after it).
    #[test]
    fn wide_joins_three_adjacent_reads_and_not_across_a_store() {
        use crate::emit::xcost::{LOADS_WIDE, Override};
        let run = |store: bool, loads: u32| {
            let _o = Override::set(0, false, loads);
            let mut m = three_read_module(store);
            m.optimise(ALL);
            read_widths(&m)
        };
        let off = run(false, 0);
        assert_eq!(off, vec![1, 1, 1, 1], "the four reads are not there off (positive control)");
        let on = run(false, LOADS_WIDE);
        assert_eq!(on, vec![1, 3], "the three adjacent reads were not joined into one");
        let off = run(true, 0);
        let on = run(true, LOADS_WIDE);
        assert_eq!(off, vec![1, 1, 1, 1]);
        assert!(!on.contains(&3), "joined across a store: {on:?}");
        assert_eq!(on, vec![1, 1, 2], "the two reads after the store were not joined: {on:?}");
    }

    #[test]
    fn simplify_cfg_coalesces_chains_dead_diamonds_and_unlocks_cross_block_loads() {
        // 1. Chain `entry -> b1 -> b2` with chained single-pred phis and duplicate
        //    shared loads after an LDS store: coalescing into `entry` unlocks
        //    within-block `LOADS` reuse across the former block boundary.
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(4, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let (b1, b2) = (k.m.new_block(), k.m.new_block());

        let ptr0 = k.m.element(k.b, lds, k0);
        let ld0 = k.m.load(k.b, ptr0);
        k.m.store(k.b, ptr0, ld0);
        k.m.terminate(k.b, Term::Br(b1));

        let p1 = k.m.phi(b1, i32t);
        k.m.set_phi(p1, vec![(ld0, k.b)]);
        let ld1 = k.m.load(b1, ptr0);
        k.m.terminate(b1, Term::Br(b2));

        let p2 = k.m.phi(b2, i32t);
        k.m.set_phi(p2, vec![(p1, b1)]);
        let ld2 = k.m.load(b2, ptr0);
        let sum = k.m.bin(b2, Bin::Add, p2, ld1);
        let sum2 = k.m.bin(b2, Bin::Add, sum, ld2);
        k.m.call(b2, k.writes, vec![sum2, k1]);
        k.m.terminate(b2, Term::Ret);

        k.m.optimise(FOLD | REUSE | LOADS | DEAD);
        let reached = k.m.reached();
        assert_eq!(reached.iter().filter(|&&r| r).count(), 1);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        let load_count = k.m.blocks[k.b]
            .body
            .iter()
            .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Load(_)))
            .count();
        assert_eq!(load_count, 2, "cross-block duplicate LDS load after store must reuse");
        k.m.write();

        // 2. Empty dead diamond collapses completely into a single straight-line block.
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let c = m.cmp(b, pred::IULT, x, y);
        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(c, then, other));
        let _dead_then = m.bin(then, Bin::Add, x, y);
        let _dead_other = m.bin(other, Bin::Xor, x, y);
        m.terminate(then, Term::Br(join));
        m.terminate(other, Term::Br(join));
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (x, other)]);
        m.call(join, writes, vec![p, y]);
        m.terminate(join, Term::Ret);
        m.optimise(ALL);
        assert_eq!(m.reached().iter().filter(|&&r| r).count(), 1);
        assert!(matches!(m.blocks[b].term, Some(Term::Ret)));
        assert_eq!(stores(&m, b), [[x, y]]);
        m.write();

        // 3. Negative controls: live loop header and degenerate dead phi cycle.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let (head, pre, dead_cyc, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let iv = k.m.phi(head, i32t);
        let next = k.m.bin(head, Bin::Add, iv, k1);
        let more = k.m.cmp(head, pred::IULT, next, k4);
        k.m.terminate(head, Term::CondBr(more, head, pre));
        k.m.set_phi(iv, vec![(k0, k.b), (next, head)]);
        k.m.call(pre, k.writes, vec![next, k0]);
        k.m.terminate(pre, Term::Br(dead_cyc));
        let ca = k.m.phi(dead_cyc, i32t);
        let cb = k.m.phi(dead_cyc, i32t);
        k.m.set_phi(ca, vec![(cb, pre)]);
        k.m.set_phi(cb, vec![(ca, pre)]);
        k.m.call(dead_cyc, k.writes, vec![next, k1]);
        k.m.terminate(dead_cyc, Term::Br(exit));
        k.m.terminate(exit, Term::Ret);
        // Without DEAD first, dead phi cycle prevents merging `dead_cyc` into `pre`.
        k.m.optimise(FOLD);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Br(t)) if t == dead_cyc));
        assert!(!k.m.blocks[dead_cyc].phis.is_empty());
        k.m.write();
        // With FULL passes, `drop_dead_insts` clears the dead cycle and coalesces cleanly.
        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, pre), [[next, k0], [next, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_resolves_descending_block_phi_chain() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x_val = k.m.call(k.b, k.reads, vec![one, one]);
        let y_val = k.m.call(k.b, k.reads, vec![two, two]);
        let cond = k.m.cmp(k.b, pred::IULT, x_val, y_val);
        // Blocks in non-topological index order: chain `x(3) -> a(1) -> b(2)`.
        let a = k.m.new_block(); // 1
        let b = k.m.new_block(); // 2
        let x = k.m.new_block(); // 3
        let alt = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(cond, x, alt));
        k.m.call(alt, k.writes, vec![y_val, one]);
        k.m.terminate(alt, Term::Ret);

        // Allocate `p_b` before `p_a` so `p_b < p_a` in `insts`.
        let p_b = k.m.phi(b, i32t);
        let p_a = k.m.phi(a, i32t);
        k.m.set_phi(p_a, vec![(x_val, x)]);
        k.m.set_phi(p_b, vec![(p_a, a)]);

        k.m.terminate(x, Term::Br(a));
        k.m.terminate(a, Term::Br(b));
        k.m.call(b, k.writes, vec![p_b, two]);
        k.m.terminate(b, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let reached = k.m.reached();
        assert!(!reached[a] && !reached[b], "a and b must coalesce into x");
        assert!(reached[x]);
        assert!(matches!(k.m.blocks[x].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, x), [[x_val, two]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_prune_then_coalesce_resolves_phi_via_repl() {
        // Exercises `prune()` -> `simplify_cfg` coalesce `repl` rewriting in one round.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let true_k = k.m.bool(true);
        // Descending block indices: exit(3) -> alt(2) -> join `j`(1), dead `o`(4).
        let j = k.m.new_block(); // 1
        let alt = k.m.new_block(); // 2
        let exit = k.m.new_block(); // 3
        let o = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(true_k, j, o));
        k.m.terminate(o, Term::Br(j));

        let phi = k.m.phi(j, i32t);
        k.m.set_phi(phi, vec![(v1, k.b), (v2, o)]);
        let cond_in = k.m.call(k.b, k.reads, vec![k2, k2]);
        let c = k.m.cmp(j, pred::IULT, phi, cond_in);
        k.m.terminate(j, Term::CondBr(c, exit, alt));

        k.m.call(alt, k.writes, vec![phi, k2]);
        k.m.terminate(alt, Term::Br(exit));
        let succ_phi = k.m.phi(exit, i32t);
        k.m.set_phi(succ_phi, vec![(phi, j), (k0, alt)]);
        k.m.call(exit, k.writes, vec![succ_phi, k1]);
        k.m.terminate(exit, Term::Ret);

        // Run `prune` + `simplify_cfg` directly (no `merge` beforehand) so `repl` fires.
        assert!(k.m.prune());
        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[j] && !reached[o], "j must coalesce into entry after prune");
        let Some(Term::CondBr(term_c, _, _)) = k.m.blocks[k.b].term else {
            panic!("expected CondBr in entry");
        };
        let &Op::Cmp(_, ca, _) = &k.m.insts[match term_c {
            V::Inst(id) => id as usize,
            _ => panic!("expected cmp inst as condition"),
        }]
        .op
        else {
            panic!("expected cmp op");
        };
        assert_eq!(ca, v1, "cmp operand must resolve through repl to v1");
        assert_eq!(stores(&k.m, alt), [[v1, k2]], "store operand must resolve to v1");
        let Op::Phi(inc) = &k.m.insts[match succ_phi {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi inst"),
        }]
        .op
        else {
            panic!("expected phi");
        };
        assert_eq!(inc, &[(v1, k.b), (k0, alt)], "successor phi must rewrite operand and block");
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_agreeing_phis_folds() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let z = k.m.new_block();
        let t = k.m.new_block();
        let br_c = k.m.cmp(b, pred::IULT, y, k2);
        k.m.terminate(k.b, Term::CondBr(cond, b, z));
        k.m.terminate(b, Term::CondBr(br_c, t, t));
        k.m.terminate(z, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (x, b), (y, z)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None));
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(x, b), (y, z)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_disagreeing_phis_kept() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.terminate(b, Term::CondBr(cond, t, t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (y, b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, c)) if a == t && c == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc.len(), 2);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_self_loop_same_target() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let b = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.call(b, k.writes, vec![x, k0]);
        k.m.terminate(b, Term::CondBr(cond, b, b));

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[k.b] && reached[b], "loop entry k.b and self-loop b remain distinct");
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == b));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_thread_into_existing_pred_target_phi_free() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k1]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(!reached[e] && !reached[t]);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[x, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_thread_into_phi_target() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, v1, v2);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(v1, e), (v2, k.b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[e] && reached[t], "empty edge block e must stay for t's phi");
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, b)) if a == e && b == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(v1, e), (v2, k.b)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_cycle_terminates() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e1, exit));
        k.m.terminate(e1, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.call(exit, k.writes, vec![x, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        let live_empty: Vec<usize> = [e1, e2].into_iter().filter(|&b| reached[b]).collect();
        assert_eq!(live_empty.len(), 1, "cycle collapses to a single self-loop block");
        let rep = live_empty[0];
        assert!(matches!(k.m.blocks[rep].term, Some(Term::Br(dst)) if dst == rep));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_chain_descending_indices() {
        let mut k = kit();
        let (k0, k1, k2, k3, k4, k5) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(2),
            k.m.i32(3),
            k.m.i32(4),
            k.m.i32(5),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c0 = k.m.cmp(k.b, pred::IULT, x, k1);
        let c1 = k.m.cmp(k.b, pred::IULT, x, k2);
        let c2 = k.m.cmp(k.b, pred::IULT, x, k3);
        let c3 = k.m.cmp(k.b, pred::IULT, x, k4);
        let c4 = k.m.cmp(k.b, pred::IULT, x, k5);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let e3 = k.m.new_block();
        let t = k.m.new_block();
        let p0 = k.m.new_block();
        let p1 = k.m.new_block();
        let p2 = k.m.new_block();
        let p3 = k.m.new_block();
        let p4 = k.m.new_block();
        // Every node in `e3 -> e2 -> e1 -> t` has `pred_count >= 2` (e3: 3, e2: 2, e1: 2, t: 2),
        // blocking Step 2 coalescing so Step 3 threads `p4`, folds `p0`/`p2`, and reaps `e3 -> e2 -> e1`.
        k.m.terminate(k.b, Term::CondBr(c0, p0, p1));
        k.m.call(p0, k.writes, vec![x, k0]);
        k.m.terminate(p0, Term::CondBr(c1, e3, e2));
        k.m.call(p1, k.writes, vec![x, k1]);
        k.m.terminate(p1, Term::CondBr(c2, p2, p3));
        k.m.call(p2, k.writes, vec![x, k2]);
        k.m.terminate(p2, Term::CondBr(c3, e3, e1));
        k.m.call(p3, k.writes, vec![x, k3]);
        k.m.terminate(p3, Term::CondBr(c4, p4, t));
        k.m.call(p4, k.writes, vec![x, k4]);
        k.m.terminate(p4, Term::Br(e3));
        k.m.terminate(e3, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.terminate(e1, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[e3] && !reached[e2] && !reached[e1] && reached[t]);
        assert!(matches!(k.m.blocks[p0].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p2].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p4].term, Some(Term::Br(dst)) if dst == t));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_coalesces_latch_into_header_self_loop() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h = k.m.new_block();
        let l = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let iv = k.m.phi(h, i32t);
        k.m.terminate(h, Term::Br(l));
        let next = k.m.bin(l, Bin::Add, iv, k1);
        let c = k.m.cmp(l, pred::IULT, next, k4);
        k.m.terminate(l, Term::CondBr(c, h, exit));
        k.m.set_phi(iv, vec![(k0, k.b), (next, l)]);
        k.m.call(exit, k.writes, vec![next, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[h] && !reached[l], "latch l must coalesce into h");
        let Op::Phi(inc) = &k.m.insts[match iv {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(k0, k.b), (next, h)]);
        k.m.single_latches();
        k.m.write();
    }

    #[test]
    fn simplify_cfg_ignores_unreachable_preds_fold_only_and_dead() {
        for passes in [FOLD, ALL] {
            let mut k = kit();
            let i32t = k.m.int(32);
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let x = k.m.call(k.b, k.reads, vec![k0, k0]);
            let c = k.m.cmp(k.b, pred::IULT, x, k1);
            let b = k.m.new_block();
            let u1 = k.m.new_block();
            let u2 = k.m.new_block();
            k.m.terminate(k.b, Term::Br(b));
            let p = k.m.phi(b, i32t);
            k.m.set_phi(p, vec![(x, k.b)]);
            k.m.call(b, k.writes, vec![p, k0]);
            k.m.terminate(b, Term::Ret);
            // Unreachable cycle referencing `p` and branching into `b`.
            let bt = k.m.bool(true);
            let uc = k.m.bin(u1, Bin::Xor, c, bt);
            let _ = k.m.bin(u1, Bin::Add, p, k1);
            k.m.terminate(u1, Term::CondBr(uc, u2, b));
            k.m.terminate(u2, Term::Br(u1));

            k.m.optimise(passes);
            k.m.write();
        }
    }

    #[test]
    fn simplify_cfg_preserves_dedicated_loop_exit() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let init_v = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_c = k.m.cmp(k.b, pred::IULT, init_v, k4);
        let h = k.m.new_block();
        let exit_edge = k.m.new_block();
        let other_arm = k.m.new_block();
        let multi_exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(init_c, h, other_arm));
        let iv = k.m.phi(h, i32t);
        let next = k.m.bin(h, Bin::Add, iv, k1);
        let cont = k.m.cmp(h, pred::IULT, next, k4);
        k.m.terminate(h, Term::CondBr(cont, h, exit_edge));
        k.m.set_phi(iv, vec![(k0, k.b), (next, h)]);
        k.m.terminate(exit_edge, Term::Br(multi_exit));
        k.m.call(other_arm, k.writes, vec![init_v, k1]);
        k.m.terminate(other_arm, Term::Br(multi_exit));
        k.m.call(multi_exit, k.writes, vec![init_v, k0]);
        k.m.terminate(multi_exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[exit_edge], "dedicated loop exit edge must be preserved");
        assert!(matches!(k.m.blocks[h].term, Some(Term::CondBr(_, back, ex)) if back == h && ex == exit_edge));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_shared_latch_created() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h_out = k.m.new_block();
        let h_in = k.m.new_block();
        let l_out = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h_out));

        let iv_out = k.m.phi(h_out, i32t);
        let next_out = k.m.bin(h_out, Bin::Add, iv_out, k1);
        let cond_out = k.m.cmp(h_out, pred::IULT, next_out, k4);
        k.m.terminate(h_out, Term::CondBr(cond_out, h_in, exit));
        k.m.set_phi(iv_out, vec![(k0, k.b), (next_out, l_out)]);

        let iv_in = k.m.phi(h_in, i32t);
        let next_in = k.m.bin(h_in, Bin::Add, iv_in, k1);
        let cond_in = k.m.cmp(h_in, pred::IULT, next_in, k4);
        k.m.call(h_in, k.writes, vec![iv_in, iv_out]);
        k.m.terminate(h_in, Term::CondBr(cond_in, h_in, l_out));
        k.m.set_phi(iv_in, vec![(k0, h_out), (next_in, h_in)]);

        k.m.terminate(l_out, Term::Br(h_out));
        k.m.call(exit, k.writes, vec![next_out, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        k.m.single_latches();
        let reached = k.m.reached();
        // Ensure no single block branches back to both h_out and h_in.
        for (b, blk) in k.m.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            if let Some(Term::CondBr(_, t, f)) = blk.term {
                assert!(
                    !((t == h_in && f == h_out) || (t == h_out && f == h_in)),
                    "block {b} must not share a latch for both loops"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn optimise_final_dce_runs_after_last_cfg_change() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let dead_arg = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cmp = k.m.cmp(k.b, pred::IULT, dead_arg, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cmp, e1, e2));
        k.m.terminate(e1, Term::Br(exit));
        k.m.terminate(e2, Term::Br(exit));
        k.m.call(exit, k.writes, vec![k0, k1]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[k0, k1]]);
        assert!(
            !k.m.funcs.iter().any(|f| f.name == "dx.op.bufferLoad.i32"),
            "now-unused ReadOnly declaration must be dropped after final DCE"
        );
        k.m.write();
    }

    #[test]
    fn optimise_single_pass_flags_do_not_panic() {
        for flag in [DEAD, FOLD, FIRST, 0] {
            let mut m = build_random_module(7);
            m.optimise(flag);
            m.write();
        }
    }

    #[test]
    fn optimise_is_idempotent_with_cfg_simplification() {
        for seed in 0..30u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let b1 = m.write();
            m.optimise(ALL);
            let b2 = m.write();
            assert_eq!(b1, b2, "optimise(ALL) not idempotent on seed {seed}");
        }
    }

    #[test]
    fn loads_lanes_reuse_after_coalesce_but_not_across_join() {
        let build_wave_kit = || {
            let mut k = kit();
            let i1 = k.m.int(1);
            let i32t = k.m.int(32);
            let wty = k.m.func_ty(i1, vec![i32t, i1]);
            k.m.ptr(wty);
            let wave = k.m.function("waveAnyTrue.i1", wty, Some(Attr::ReadOnly), false);
            (k, wave)
        };
        let wave_calls = |m: &Module| -> usize {
            let reached = m.reached();
            m.blocks
                .iter()
                .enumerate()
                .filter(|&(b, _)| reached[b])
                .flat_map(|(_, blk)| blk.body.iter())
                .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "waveAnyTrue.i1"))
                .count()
        };

        // 1. Coalesced `b -> b1` allows identical wave ops to merge within the combined block.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w1 = k.m.call(k.b, wave, vec![op101, bcond]);
        let b1 = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b1));
        let w2 = k.m.call(b1, wave, vec![op101, bcond]);
        let s1 = k.m.select(b1, w1, k1, k0);
        let s2 = k.m.select(b1, w2, k1, k0);
        let sum = k.m.bin(b1, Bin::Add, s1, s2);
        k.m.call(b1, k.writes, vec![sum, k0]);
        k.m.terminate(b1, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(wave_calls(&k.m), 1, "wave ops must reuse once b -> b1 coalesces");
        k.m.write();

        // 2. Across a non-empty diamond join, `join` cannot reuse `b`'s wave op.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, k2, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w_pre = k.m.call(k.b, wave, vec![op101, bcond]);
        let (bt, bf, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(bcond, bt, bf));
        k.m.call(bt, k.writes, vec![k1, k0]);
        k.m.terminate(bt, Term::Br(join));
        k.m.call(bf, k.writes, vec![k2, k0]);
        k.m.terminate(bf, Term::Br(join));
        let w_join = k.m.call(join, wave, vec![op101, bcond]);
        let s_pre = k.m.select(join, w_pre, k1, k0);
        let s_join = k.m.select(join, w_join, k1, k0);
        let sum = k.m.bin(join, Bin::Add, s_pre, s_join);
        k.m.call(join, k.writes, vec![sum, k1]);
        k.m.terminate(join, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(wave_calls(&k.m), 2, "wave op in join must not reuse pre-branch wave op");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_eliminates_loop_bitcasts_preserves_bits_and_validates() {
        // 1. Unit IR: i32 PHI carrying Bitcast(f32 -> i32), -0.0, denormal, and qNaN retypes to f32.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_nzero, k_denorm, k_nan) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x8000_0000),
            k.m.i32(0x0000_0001),
            k.m.i32(0x7fc0_0001),
        );
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let pick_nan = k.m.cmp(k.b, pred::EQ, init_bits, k0);
        let pick_denorm = k.m.cmp(k.b, pred::EQ, init_bits, k1);
        let br_nan = k.m.new_block();
        let br_other = k.m.new_block();
        let br_denorm = k.m.new_block();
        let br_nzero = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(pick_nan, br_nan, br_other));
        k.m.terminate(br_other, Term::CondBr(pick_denorm, br_denorm, br_nzero));
        k.m.terminate(br_nan, Term::Br(head));
        k.m.terminate(br_denorm, Term::Br(head));
        k.m.terminate(br_nzero, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let f_phi = k.m.phi(head, i32t);
        let f_val = k.m.cast(head, Cast::Bitcast, f_phi, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let f_next = k.m.bin(head, Bin::Add, f_val, one_f);
        let f_next_i = k.m.cast(head, Cast::Bitcast, f_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(
            idx,
            vec![(k0, br_nan), (k0, br_denorm), (k0, br_nzero), (next_idx, head)],
        );
        k.m.set_phi(
            f_phi,
            vec![
                (k_nan, br_nan),
                (k_denorm, br_denorm),
                (k_nzero, br_nzero),
                (f_next_i, head),
            ],
        );

        let f_exit = k.m.cast(exit, Cast::Bitcast, f_phi, f32t);
        let f_exit_scaled = k.m.bin(exit, Bin::Add, f_exit, one_f);
        let f_exit_int = k.m.cast(exit, Cast::FpToSi, f_exit_scaled, i32t);
        let out_mix = k.m.bin(exit, Bin::Add, f_exit_int, idx);
        k.m.call(exit, k.writes, vec![k0, out_mix]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(idx_id) = idx else { unreachable!() };
        let V::Inst(f_phi_id) = f_phi else { unreachable!() };
        assert_eq!(k.m.insts[idx_id as usize].ty, i32t, "integer induction phi stays i32");
        assert_eq!(k.m.insts[f_phi_id as usize].ty, f32t, "float loop phi must retype to f32");
        let Op::Phi(inc) = &k.m.insts[f_phi_id as usize].op else {
            panic!()
        };
        let has_bits = |bits: u32| {
            inc.iter().any(|&(v, _)| match v {
                V::Const(c) => matches!(k.m.consts[c as usize].1, Const::Float(b) if b == bits),
                _ => false,
            })
        };
        assert!(has_bits(0x7fc0_0001), "qNaN payload bit pattern must be preserved");
        assert!(has_bits(0x0000_0001), "denormal bit pattern must be preserved");
        assert!(has_bits(0x8000_0000), "-0.0 bit pattern must be preserved");
        assert!(inc.iter().any(|&(v, _)| v == f_next), "backedge must take f_next directly");

        // 2. Real Shader container validated by dxil.dll.
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([1, 1, 1]);
        s.user_data = 1;
        let ud = s.user_data_handle();
        let (e, si32, sf32) = (s.entry, s.t.i32, s.t.f32);
        let cbuf_ret = s.m.named_struct("dx.types.CBufRet.f32", vec![sf32; 4]);
        let (sk0, sk1, sk4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));
        let seed_cb = s.op(e, "cbufferLoadLegacy.f32", Attr::ReadOnly, cbuf_ret, 59, &[ud, sk0]);
        let seed_f = s.m.extract(e, seed_cb, 0);
        let seed_f_i = s.m.cast(e, Cast::Bitcast, seed_f, si32);
        let head_b = s.m.new_block();
        let exit_b = s.m.new_block();
        s.m.terminate(e, Term::Br(head_b));
        let i_phi = s.m.phi(head_b, si32);
        let acc_i_phi = s.m.phi(head_b, si32);
        let acc_f = s.m.cast(head_b, Cast::Bitcast, acc_i_phi, sf32);
        let half_f = s.m.f32(0.5f32.to_bits());
        let acc_next_f = s.m.bin(head_b, Bin::Add, acc_f, half_f);
        let acc_next_i = s.m.cast(head_b, Cast::Bitcast, acc_next_f, si32);
        let i_next = s.m.bin(head_b, Bin::Add, i_phi, sk1);
        let cont = s.m.cmp(head_b, pred::IULT, i_next, sk4);
        s.m.terminate(head_b, Term::CondBr(cont, head_b, exit_b));
        s.m.set_phi(i_phi, vec![(sk0, e), (i_next, head_b)]);
        s.m.set_phi(acc_i_phi, vec![(seed_f_i, e), (acc_next_i, head_b)]);
        let final_f = s.m.cast(exit_b, Cast::Bitcast, acc_i_phi, sf32);
        let uav = s.heap_handle(exit_b, sk0, false, false, (11 | 0x1000, 0));
        let undef_f = s.m.undef(sf32);
        let undef = s.m.undef(si32);
        let mask1 = k_mask(&mut s.m);
        s.op(
            exit_b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, sk0, undef, final_f, undef_f, undef_f, undef_f, mask1, sk4],
        );
        s.m.terminate(exit_b, Term::Ret);

        let V::Inst(acc_phi_id) = acc_i_phi else { unreachable!() };
        s.m.optimise(ALL);
        assert_eq!(s.m.insts[acc_phi_id as usize].ty, sf32);
        let mut dxil = s.finish();
        #[cfg(windows)]
        if let Some(path) = crate::emit::validator::Validator::default_path() {
            let mut v = crate::emit::validator::Validator::load(Some(&path))
                .expect("Windows SDK dxil.dll validator should load");
            v.validate(&mut dxil).unwrap();
        }
    }

    fn k_mask(m: &mut Module) -> V {
        m.i8(1)
    }

    #[test]
    fn retype_float_phis_rejects_signaling_nan_bits() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_snan, k_inf) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x7f80_0001),
            k.m.i32(0x7f80_0000),
        );
        let sel_in = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::EQ, sel_in, k0);
        let (br_a, br_b, head, exit) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        k.m.terminate(k.b, Term::CondBr(cond, br_a, br_b));
        k.m.terminate(br_a, Term::Br(head));
        k.m.terminate(br_b, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let snan_phi = k.m.phi(head, i32t);
        let inf_phi = k.m.phi(head, i32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let snan_f = k.m.cast(head, Cast::Bitcast, snan_phi, f32t);
        let snan_next = k.m.bin(head, Bin::Add, snan_f, one_f);
        let snan_next_i = k.m.cast(head, Cast::Bitcast, snan_next, i32t);
        let inf_f = k.m.cast(head, Cast::Bitcast, inf_phi, f32t);
        let inf_next = k.m.bin(head, Bin::Add, inf_f, one_f);
        let inf_next_i = k.m.cast(head, Cast::Bitcast, inf_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, br_a), (k0, br_b), (next_idx, head)]);
        k.m.set_phi(
            snan_phi,
            vec![(k_snan, br_a), (k_inf, br_b), (snan_next_i, head)],
        );
        k.m.set_phi(
            inf_phi,
            vec![(k_inf, br_a), (k_inf, br_b), (inf_next_i, head)],
        );

        let snan_out = k.m.cast(exit, Cast::Bitcast, snan_phi, f32t);
        let inf_out = k.m.cast(exit, Cast::Bitcast, inf_phi, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, snan_out, inf_out);
        let sum_i = k.m.cast(exit, Cast::FpToUi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(snan_id) = snan_phi else { unreachable!() };
        let V::Inst(inf_id) = inf_phi else { unreachable!() };
        assert_eq!(k.m.insts[snan_id as usize].ty, i32t, "sNaN incoming phi must remain i32");
        assert_eq!(k.m.insts[inf_id as usize].ty, f32t, "Inf incoming phi may retype to f32");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_prunes_candidates_feeding_unretyped_cyclic_i32_phi() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_f = k.m.cast(k.b, Cast::Bitcast, init_bits, f32t);
        let init_i = k.m.cast(k.b, Cast::Bitcast, init_f, i32t);

        let loop1 = k.m.new_block();
        let loop2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(loop1));

        let idx = k.m.phi(loop1, i32t);
        let p = k.m.phi(loop1, i32t);
        let s = k.m.phi(loop1, i32t);
        let p_f = k.m.cast(loop1, Cast::Bitcast, p, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let p_next_f = k.m.bin(loop1, Bin::Add, p_f, one_f);
        let p_next_i = k.m.cast(loop1, Cast::Bitcast, p_next_f, i32t);
        let next_idx = k.m.bin(loop1, Bin::Add, idx, k1);
        let more1 = k.m.cmp(loop1, pred::IULT, next_idx, k1);
        k.m.terminate(loop1, Term::CondBr(more1, loop1, loop2));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, loop1)]);
        k.m.set_phi(p, vec![(init_i, k.b), (p_next_i, loop1)]);
        k.m.set_phi(s, vec![(init_i, k.b), (p, loop1)]);

        // Cyclic `i32` consumer PHI `q` never reaches a bitcast user, so it stays `i32`.
        // `p` feeds `q`, and `s` consumes `p`; both must be pruned so no dangling `f32`
        // edge enters `q` and no unresolved `s` input remains.
        let q = k.m.phi(loop2, i32t);
        let more2 = k.m.cmp(loop2, pred::IULT, init_bits, k1);
        k.m.set_phi(q, vec![(p, loop1), (q, loop2)]);
        k.m.terminate(loop2, Term::CondBr(more2, loop2, exit));

        let p_out = k.m.cast(exit, Cast::Bitcast, p, f32t);
        let s_out = k.m.cast(exit, Cast::Bitcast, s, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, p_out, s_out);
        let sum_i = k.m.cast(exit, Cast::FpToSi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(!k.m.retype_float_phis());
        for phi_v in [p, s, q] {
            let V::Inst(id) = phi_v else { unreachable!() };
            let phi_ty = k.m.insts[id as usize].ty;
            assert_eq!(phi_ty, i32t, "PHI {id} must stay i32");
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            for &(v, _) in inc {
                assert_eq!(
                    k.m.type_of(v),
                    phi_ty,
                    "PHI {id} incoming {v:?} must match PHI type"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn retype_float_phis_rejects_negative_and_max_payload_snan() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, one_f) = (k.m.i32(0), k.m.i32(1), k.m.f32(1.0f32.to_bits()));
        let (k_nsnan, k_msnan, k_qnan, k_ninf, k_ndenorm) = (
            k.m.i32(0xff80_0001),
            k.m.i32(0x7fbf_ffff),
            k.m.i32(0xffc0_0001),
            k.m.i32(0xff80_0000),
            k.m.i32(0x8000_0001),
        );
        let sel = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c1 = k.m.cmp(k.b, pred::EQ, sel, k0);
        let b1 = k.m.new_block();
        let b2 = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(c1, b1, b2));
        k.m.terminate(b1, Term::Br(head));
        k.m.terminate(b2, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.set_phi(idx, vec![(k0, b1), (k0, b2), (next_idx, head)]);

        let make_loop_phi = |m: &mut Module, init_a: V, init_b: V| {
            let p = m.phi(head, i32t);
            let pf = m.cast(head, Cast::Bitcast, p, f32t);
            let next_f = m.bin(head, Bin::Add, pf, one_f);
            let next_i = m.cast(head, Cast::Bitcast, next_f, i32t);
            m.set_phi(p, vec![(init_a, b1), (init_b, b2), (next_i, head)]);
            (p, m.cast(exit, Cast::Bitcast, p, f32t))
        };

        let (p_nsnan, u_nsnan) = make_loop_phi(&mut k.m, k_nsnan, k_ninf);
        let (p_msnan, u_msnan) = make_loop_phi(&mut k.m, k_msnan, k_ninf);
        let (p_ok, u_ok) = make_loop_phi(&mut k.m, k_qnan, k_ninf);
        let (p_nd, u_nd) = make_loop_phi(&mut k.m, k_ndenorm, k_qnan);
        k.m.terminate(head, Term::CondBr(more, head, exit));

        let s1 = k.m.bin(exit, Bin::Add, u_nsnan, u_msnan);
        let s2 = k.m.bin(exit, Bin::Add, u_ok, u_nd);
        let sum = k.m.bin(exit, Bin::Add, s1, s2);
        let out_i = k.m.cast(exit, Cast::Bitcast, sum, i32t);
        k.m.call(exit, k.writes, vec![k0, out_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(k.m.retype_float_phis());
        let ty_of = |v: V| -> Ty { k.m.type_of(v) };
        assert_eq!(ty_of(p_nsnan), i32t, "negative sNaN 0xff80_0001 must stay i32");
        assert_eq!(ty_of(p_msnan), i32t, "max-payload sNaN 0x7fbf_ffff must stay i32");
        assert_eq!(ty_of(p_ok), f32t, "0xffc0_0001 / 0xff80_0000 must retype to f32");
        assert_eq!(ty_of(p_nd), f32t, "0x8000_0001 / 0xffc0_0001 must retype to f32");

        let float_bits_in_phi = |phi: V| -> Vec<u32> {
            let V::Inst(id) = phi else { unreachable!() };
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            inc.iter()
                .filter_map(|&(v, _)| match v {
                    V::Const(c) => match k.m.consts[c as usize].1 {
                        Const::Float(b) => Some(b),
                        _ => None,
                    },
                    _ => None,
                })
                .collect()
        };
        assert_eq!(float_bits_in_phi(p_ok), vec![0xffc0_0001, 0xff80_0000]);
        assert_eq!(float_bits_in_phi(p_nd), vec![0x8000_0001, 0xffc0_0001]);
        k.m.write();
    }

    #[test]
    fn retype_float_phis_swapped_header_phis() {
        let mut results: Vec<[bool; 2]> = Vec::new();
        for p_first in [true, false] {
            let mut k = kit();
            let (i32t, f32t) = (k.m.int(32), k.m.float());
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let ra = k.m.call(k.b, k.reads, vec![k0, k0]);
            let rb = k.m.call(k.b, k.reads, vec![k0, k1]);
            let fa = k.m.cast(k.b, Cast::SiToFp, ra, f32t);
            let fb = k.m.cast(k.b, Cast::SiToFp, rb, f32t);
            let ba = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
            let bb = k.m.cast(k.b, Cast::Bitcast, fb, i32t);
            let l = k.m.new_block();
            let exit = k.m.new_block();
            k.m.terminate(k.b, Term::Br(l));

            let (p, q) = if p_first {
                (k.m.phi(l, i32t), k.m.phi(l, i32t))
            } else {
                let q = k.m.phi(l, i32t);
                let p = k.m.phi(l, i32t);
                (p, q)
            };
            k.m.set_phi(p, vec![(ba, k.b), (q, l)]);
            k.m.set_phi(q, vec![(bb, k.b), (p, l)]);
            let pf = k.m.cast(l, Cast::Bitcast, p, f32t);
            let qf = k.m.cast(l, Cast::Bitcast, q, f32t);
            let cnt = k.m.call(l, k.reads, vec![k1, k0]);
            let cont = k.m.cmp(l, pred::NE, cnt, k0);
            k.m.terminate(l, Term::CondBr(cont, l, exit));
            let sum = k.m.bin(exit, Bin::Add, pf, qf);
            let sum_i = k.m.cast(exit, Cast::Bitcast, sum, i32t);
            k.m.call(exit, k.writes, vec![k0, sum_i]);
            k.m.terminate(exit, Term::Ret);

            assert!(k.m.retype_float_phis());
            for phi in [p, q] {
                let V::Inst(id) = phi else { unreachable!() };
                assert_eq!(k.m.insts[id as usize].ty, f32t);
                let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                    panic!()
                };
                for &(v, _) in inc {
                    assert_eq!(k.m.type_of(v), f32t);
                }
            }
            k.m.write();
            results.push([k.m.type_of(p) == f32t, k.m.type_of(q) == f32t]);
        }
        assert_eq!(results[0], [true, true]);
        assert_eq!(results[0], results[1]);
    }

    #[test]
    fn retype_float_phis_duplicate_pred_entries_stay_identical() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k_const, k_undef) = (k.m.i32(0), k.m.i32(0x3f80_0000), k.m.undef(i32t));
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::NE, r, k0);
        let h = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, h, h));

        let p_const = k.m.phi(h, i32t);
        let p_undef = k.m.phi(h, i32t);
        k.m.set_phi(p_const, vec![(k_const, k.b), (k_const, k.b)]);
        k.m.set_phi(p_undef, vec![(k_undef, k.b), (k_undef, k.b)]);
        let f1 = k.m.cast(h, Cast::Bitcast, p_const, f32t);
        let f2 = k.m.cast(h, Cast::Bitcast, p_undef, f32t);
        let sum = k.m.bin(h, Bin::Add, f1, f2);
        let sum_i = k.m.cast(h, Cast::Bitcast, sum, i32t);
        k.m.call(h, k.writes, vec![k0, sum_i]);
        k.m.terminate(h, Term::Ret);

        assert!(k.m.retype_float_phis());
        for phi in [p_const, p_undef] {
            let V::Inst(id) = phi else { unreachable!() };
            assert_eq!(k.m.insts[id as usize].ty, f32t);
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            assert_eq!(inc.len(), 2);
            assert_eq!(inc[0], inc[1], "duplicate pred entries must stay identical V");
        }
        k.m.write();
    }

    #[test]
    fn retype_float_phis_idempotent_and_no_f32_type() {
        // 1. i32-only module (no float type registered) returns false cleanly.
        let mut k = kit();
        let i32t = k.m.int(32);
        let k0 = k.m.i32(0);
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let h = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let p = k.m.phi(h, i32t);
        k.m.set_phi(p, vec![(r, k.b)]);
        k.m.call(h, k.writes, vec![k0, p]);
        k.m.terminate(h, Term::Ret);
        assert!(!k.m.retype_float_phis());
        k.m.write();

        // 2. Second call after retype returns false.
        let mut k2 = kit();
        let (i32t, f32t) = (k2.m.int(32), k2.m.float());
        let (k0, kf) = (k2.m.i32(0), k2.m.f32(1.0f32.to_bits()));
        let r = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let rf = k2.m.cast(k2.b, Cast::SiToFp, r, f32t);
        let rbi = k2.m.cast(k2.b, Cast::Bitcast, rf, i32t);
        let br_f = k2.m.cmp(k2.b, pred::NE, r, k0);
        let (b1, b2, j) = (k2.m.new_block(), k2.m.new_block(), k2.m.new_block());
        k2.m.terminate(k2.b, Term::CondBr(br_f, b1, b2));
        k2.m.terminate(b1, Term::Br(j));
        k2.m.terminate(b2, Term::Br(j));
        let phi = k2.m.phi(j, i32t);
        let one_bits = k2.m.i32(0x3f80_0000);
        k2.m.set_phi(phi, vec![(rbi, b1), (one_bits, b2)]);
        let used = k2.m.cast(j, Cast::Bitcast, phi, f32t);
        let sum = k2.m.bin(j, Bin::Add, used, kf);
        let sum_i = k2.m.cast(j, Cast::Bitcast, sum, i32t);
        k2.m.call(j, k2.writes, vec![k0, sum_i]);
        k2.m.terminate(j, Term::Ret);
        assert!(k2.m.retype_float_phis());
        assert!(!k2.m.retype_float_phis(), "second retype call must return false");
        k2.m.write();
    }

    #[test]
    fn bitcast_select_fold() {
        // 1. Fold `bitcast(select(c, bc(fa), undef_i)) -> select(c, fa, undef_f)`.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let k0 = k.m.i32(0);
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::NE, r, k0);
        let fa = k.m.cast(k.b, Cast::SiToFp, r, f32t);
        let bc_fa = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
        let undef_i = k.m.undef(i32t);
        let sel = k.m.select(k.b, cond, bc_fa, undef_i);
        let bc_sel = k.m.cast(k.b, Cast::Bitcast, sel, f32t);
        let out_i = k.m.cast(k.b, Cast::FpToSi, bc_sel, i32t);
        k.m.call(k.b, k.writes, vec![k0, out_i]);
        k.m.terminate(k.b, Term::Ret);

        let V::Inst(sel_id) = bc_sel else { unreachable!() };
        k.m.optimise(FOLD | DEAD);
        assert!(matches!(
            k.m.insts[sel_id as usize].op,
            Op::Select(c, a, b) if c == cond && a == fa && matches!(b, V::Const(ci) if k.m.consts[ci as usize] == (f32t, Const::Undef))
        ));
        k.m.write();

        // 2. sNaN on second arm must refuse the fold WITHOUT leaking constants into `m.consts` from the first arm.
        let mut k2 = kit();
        let (i32t, f32t) = (k2.m.int(32), k2.m.float());
        let (k0, k_one_bits, k_snan) = (k2.m.i32(0), k2.m.i32(0x3f80_0000), k2.m.i32(0x7f80_0001));
        let r = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let cond = k2.m.cmp(k2.b, pred::NE, r, k0);
        let sel = k2.m.select(k2.b, cond, k_one_bits, k_snan);
        let bc_sel = k2.m.cast(k2.b, Cast::Bitcast, sel, f32t);
        let out_i = k2.m.cast(k2.b, Cast::FpToSi, bc_sel, i32t);
        k2.m.call(k2.b, k2.writes, vec![k0, out_i]);
        k2.m.terminate(k2.b, Term::Ret);

        let consts_before = k2.m.consts.len();
        let mut changed = false;
        let V::Inst(bc_id) = bc_sel else { unreachable!() };
        assert_eq!(k2.m.simplify(bc_id, &mut changed), None);
        assert!(!changed, "sNaN second arm must not fold");
        assert_eq!(
            k2.m.consts.len(),
            consts_before,
            "failed select-bitcast fold must not leak first-arm f32 constant"
        );
    }

    fn inside(m: &Module, b: usize, v: V) -> bool {
        let V::Inst(i) = v else { panic!() };
        m.blocks[b].body.contains(&i)
    }

    /// A guarded one-block loop over `n` (an input) for the pressure tests: `make` adds the
    /// header's body given (the module, the header, the loop's running sum, `a`, `d`: two
    /// inputs made before the loop) and returns the values it wants checked and the new sum.
    fn pressure_loop(make: impl FnOnce(&mut Kit, usize, V, V, V) -> (Vec<V>, V)) -> (Kit, usize, Vec<V>) {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let inp = k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let n = k.m.call(k.b, inp, vec![k0, k0]);
        let a = k.m.call(k.b, inp, vec![k1, k0]);
        let d = k.m.call(k.b, inp, vec![k1, k1]);
        let enter = k.m.cmp(k.b, pred::IUGT, n, k0);
        let (head, exit) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(enter, head, exit));
        let idx = k.m.phi(head, i32t);
        let acc = k.m.phi(head, i32t);
        let (checked, sum) = make(&mut k, head, acc, a, d);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, n);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, head)]);
        k.m.set_phi(acc, vec![(k0, k.b), (sum, head)]);
        let out = k.m.phi(exit, i32t);
        k.m.set_phi(out, vec![(k0, k.b), (sum, head)]);
        k.m.call(exit, k.writes, vec![k0, out]);
        k.m.terminate(exit, Term::Ret);
        (k, head, checked)
    }

    /// `LARP_LICM_PRESSURE` (audit P1), a loop where hoisting pays: `a * 3 + 7` and a
    /// constant-buffer row, each read every step. Moving the product frees `a` (read nowhere
    /// else in or after the loop), the sum frees the product: the loop gains one word (the
    /// row). On, everything moves as it does without the budget, to the same bytes; the
    /// estimate is 1 word for 3 hoists. Must fail: a charge that forgot the freed operands
    /// would put 3 words here.
    #[test]
    fn licm_pressure_admits_a_hoist_that_pays() {
        use crate::emit::xcost::{CUT_LICM, SpecOverride};
        let build = || {
            pressure_loop(|k, head, acc, a, _| {
                let i32t = k.m.int(32);
                let cfty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
                let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
                let (k0, k1, k3, k7, k59) = (k.m.i32(0), k.m.i32(1), k.m.i32(3), k.m.i32(7), k.m.i32(59));
                let mul = k.m.bin(head, Bin::Mul, a, k3);
                let add = k.m.bin(head, Bin::Add, mul, k7);
                let row = k.m.call(head, cb, vec![k59, k0, k1]);
                let s = k.m.bin(head, Bin::Add, acc, add);
                let s = k.m.bin(head, Bin::Add, s, row);
                (vec![mul, add, row], s)
            })
        };
        let _arm = SpecOverride::set(CUT_LICM);
        let run = |licm: Gate| {
            let _g = GateOverride::set(licm, Gate::Off);
            let (mut k, head, moved) = build();
            take_pressure();
            k.m.optimise(FIXED);
            for v in &moved {
                assert!(!inside(&k.m, head, *v), "{v:?} leaves the loop ({licm:?})");
            }
            (k.m.write(), take_pressure())
        };
        let (off, none) = run(Gate::Off);
        assert_eq!(none, Pressure::default(), "off: nothing is weighed");
        let (on, found) = run(Gate::On);
        assert_eq!(on, off, "the budget refuses nothing here: the same bytes");
        assert_eq!((found.hoisted, found.refused, found.hoist_words, found.loops), (3, 0, 1, 1), "{found:?}");
        // through the loop before: `a`, `n` and the two joins
        assert_eq!(found.base, 4, "{found:?}");
    }

    /// `LARP_LICM_PRESSURE`, a loop where hoisting would overrun the budget: twenty sums
    /// `a + j`, each read every step, while `a` itself is read every step too (so no hoist
    /// frees it): each hoist holds one more word through the loop. On, the first
    /// [`LICM_WORDS`] (16) move and 4 stay, refused by the budget; without it (and with the
    /// accounting counting only) all 20 move. Must fail: the off and counting arms, where all
    /// 20 leave, show the test sees a hoist the budget did not stop.
    #[test]
    fn licm_pressure_refuses_hoists_past_the_budget() {
        use crate::emit::xcost::{CUT_LICM, SpecOverride};
        let build = || {
            pressure_loop(|k, head, acc, a, _| {
                let mut s = k.m.bin(head, Bin::Add, acc, a);
                let mut sums = Vec::new();
                for j in 0..20 {
                    let kj = k.m.i32(100 + j);
                    let v = k.m.bin(head, Bin::Add, a, kj);
                    s = k.m.bin(head, Bin::Add, s, v);
                    sums.push(v);
                }
                (sums, s)
            })
        };
        let _arm = SpecOverride::set(CUT_LICM);
        let run = |licm: Gate| {
            let _g = GateOverride::set(licm, Gate::Off);
            let (mut k, head, sums) = build();
            take_pressure();
            k.m.optimise(FIXED);
            let stayed: Vec<bool> = sums.iter().map(|&v| inside(&k.m, head, v)).collect();
            (k.m.write(), stayed, take_pressure())
        };
        let (off, off_stayed, _) = run(Gate::Off);
        assert!(off_stayed.iter().all(|&s| !s), "without the budget all twenty leave");
        let (count, count_stayed, counted) = run(Gate::Count);
        assert_eq!((count, count_stayed), (off.clone(), off_stayed), "counting changes nothing");
        assert_eq!((counted.hoisted, counted.refused, counted.hoist_words), (20, 0, 20), "{counted:?}");
        let (on, on_stayed, found) = run(Gate::On);
        assert_ne!(on, off);
        assert_eq!(on_stayed, [vec![false; 16], vec![true; 4]].concat(), "the first 16 move, the last 4 stay");
        assert_eq!((found.hoisted, found.refused, found.hoist_words, found.refused_words), (16, 4, 16, 4), "{found:?}");
    }

    /// `LARP_LICM_PRESSURE` never moves what the proofs keep, with the budget all but unspent:
    /// a buffer read after a store in the loop (moving it above the store is the planted
    /// invalid order), a division by an input that may be 0. On and counting, both stay.
    /// Must fail: the planted cut (`SPEC_PLANT`: a division by a value that may be 0 moves)
    /// moves the division with the budget on too, and the test sees it.
    #[test]
    fn licm_pressure_keeps_what_the_proofs_keep() {
        use crate::emit::xcost::{CUT_LICM, SPEC_PLANT, SpecOverride};
        let build = || {
            pressure_loop(|k, head, acc, a, d| {
                let (k0, k1) = (k.m.i32(0), k.m.i32(1));
                let writes = k.writes;
                let reads = k.reads;
                k.m.call(head, writes, vec![k1, acc]);
                let read = k.m.call(head, reads, vec![k0, k1]);
                let div = k.m.bin(head, Bin::UDiv, a, d);
                let s = k.m.bin(head, Bin::Add, acc, read);
                let s = k.m.bin(head, Bin::Add, s, div);
                (vec![read, div], s)
            })
        };
        for gate in [Gate::Count, Gate::On] {
            let _arm = SpecOverride::set(CUT_LICM);
            let _g = GateOverride::set(gate, Gate::Off);
            let (mut k, head, kept) = build();
            k.m.optimise(FIXED);
            for v in kept {
                assert!(inside(&k.m, head, v), "{v:?} stays in the loop ({gate:?})");
            }
        }
        let _arm = SpecOverride::set(CUT_LICM | SPEC_PLANT);
        let _g = GateOverride::set(Gate::On, Gate::Off);
        let (mut k, head, kept) = build();
        k.m.optimise(FIXED);
        assert!(inside(&k.m, head, kept[0]), "the read after the store stays");
        assert!(!inside(&k.m, head, kept[1]), "the planted division moved: caught");
    }

    /// A raw read of a read-only view at place 0 in the entry, `live` sums of it made there and
    /// read only on one side of a branch (`x`), and the same read again after the join (in
    /// `join`, then once more there). With `store`, the program also stores to a written view
    /// at its end (then only `LARP_XLATE_LOADS=dom` gives a reread the earlier value; without,
    /// [`FIXED`] does: no buffer store). `between`: a store on the `x` side (no reuse may
    /// cross it). Returns the module, `join` and the two rereads.
    fn reread_module(live: u32, store: bool, between: bool) -> (Module, usize, V, V) {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);
        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);
        let (b, x, join) = (m.new_block(), m.new_block(), m.new_block());
        let (c0, c1, c4, c11) = (m.i32(0), m.i32(1), m.i32(4), m.i32(11));
        let space = m.i32(ROOT_CBV_SPACE);
        let (srv_cls, uav_cls) = (m.i8(0), m.i8(1));
        let bind_srv = m.aggregate(bind_ty, &[c0, c0, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let (op_bind, op_ann, op_load, op_store) = (m.i32(217), m.i32(216), m.i32(139), m.i32(140));
        let no = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h = m.call(b, f_bind, vec![op_bind, bind_srv, c0, no]);
        let srv = m.call(b, f_ann, vec![op_ann, h, props]);
        let h = m.call(b, f_bind, vec![op_bind, bind_uav, c1, no]);
        let uav = m.call(b, f_ann, vec![op_ann, h, props]);
        let undef = m.undef(i32t);
        let (one, all) = (m.i8(1), m.i8(15));
        let r1 = m.call(b, f_load, vec![op_load, srv, c0, undef, one, c4]);
        let e1 = m.extract(b, r1, 0);
        let sums: Vec<V> = (0..live).map(|j| {
            let kj = m.i32(1000 + j);
            m.bin(b, Bin::Add, e1, kj)
        }).collect();
        let go = m.cmp(b, pred::IUGT, e1, c0);
        m.terminate(b, Term::CondBr(go, x, join));
        let mut s = c0;
        for v in sums {
            s = m.bin(x, Bin::Add, s, v);
        }
        if between {
            m.call(x, f_store, vec![op_store, uav, c0, undef, s, s, s, s, all, c4]);
        }
        m.terminate(x, Term::Br(join));
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(s, x), (c0, b)]);
        let r2 = m.call(join, f_load, vec![op_load, srv, c0, undef, one, c4]);
        let e2 = m.extract(join, r2, 0);
        let r3 = m.call(join, f_load, vec![op_load, srv, c0, undef, one, c4]);
        let e3 = m.extract(join, r3, 0);
        let t = m.bin(join, Bin::Add, p, e2);
        let t = m.bin(join, Bin::Add, t, e3);
        if store {
            m.call(join, f_store, vec![op_store, uav, c4, undef, t, t, t, t, all, c4]);
        }
        m.terminate(join, Term::Ret);
        (m, join, r2, r3)
    }

    /// `LARP_DOM_PRESSURE` (audit P2), through `LARP_XLATE_LOADS=dom` (`store`) and through
    /// [`FIXED`] (no buffer store): the reread after the join would hold the entry's read
    /// through `x`, where `live` values are live. 140 (past [`DOM_HIGH`]): on, the reread stays
    /// and the next reread in its block takes it (the local reuse); 8: it takes the entry's read
    /// as without the switch, to the same bytes. A store on the way (`between`, the planted
    /// invalid order for `dom`) keeps both rereads apart whatever the gate. Must fail: off, the
    /// first case's reread goes (the test sees a reuse the switch did not stop).
    #[test]
    fn dom_pressure_keeps_a_reread_past_a_high_pressure_stretch() {
        use crate::emit::xcost::{LOADS_DOM, Override};
        for store in [true, false] {
            let _o = Override::set(0, false, if store { LOADS_DOM } else { 0 });
            let run = |live: u32, between: bool, dom: Gate| {
                let _g = GateOverride::set(Gate::Off, dom);
                let (mut m, join, r2, r3) = reread_module(live, store, between);
                take_pressure();
                m.optimise(FIXED);
                (m.write(), inside(&m, join, r2), inside(&m, join, r3), take_pressure())
            };
            let (off, r2_off, r3_off, _) = run(140, false, Gate::Off);
            assert!(!r2_off && !r3_off, "off: both rereads take the entry's read (store {store})");
            let (count, _, _, counted) = run(140, false, Gate::Count);
            assert_eq!(count, off, "counting changes nothing (store {store})");
            assert_eq!((counted.reused, counted.kept, counted.reuse_words), (2, 0, 2), "{counted:?}");
            let (on, r2_on, r3_on, found) = run(140, false, Gate::On);
            assert_ne!(on, off);
            assert!(r2_on && !r3_on, "on: the reread stays, the next takes it (store {store})");
            assert_eq!((found.kept, found.kept_words, found.local), (1, 1, 1), "{found:?}");
            assert_eq!(found.fixed, u32::from(!store), "{found:?}");
            assert!(found.peak >= 140, "{found:?}");
            let (low_off, ..) = run(8, false, Gate::Off);
            let (low_on, r2_low, _, low) = run(8, false, Gate::On);
            assert!(!r2_low && low_on == low_off, "8 live: the reuse stays (store {store})");
            assert_eq!((low.reused, low.kept), (2, 0), "{low:?}");
            if store {
                for dom in [Gate::Off, Gate::On] {
                    let (_, r2, r3, _) = run(8, true, dom);
                    assert!(r2 && !r3, "a store between: the reread stays, the next takes it ({dom:?})");
                }
            }
        }
    }

    /// Counting changes no module: random modules optimised with every pass, the dominated
    /// rereads and the loop motion, gates off and counting, give the same bytes.
    #[test]
    fn pressure_counting_leaves_random_modules_as_they_were() {
        use crate::emit::xcost::{CUT_LICM, LOADS_DOM, Override, SpecOverride};
        let _o = Override::set(0, false, LOADS_DOM);
        let _s = SpecOverride::set(CUT_LICM);
        for seed in 0..48u64 {
            let bytes = |gate: Gate| {
                let _g = GateOverride::set(gate, gate);
                let mut m = build_random_module(seed);
                m.optimise(ALL);
                m.write()
            };
            assert!(bytes(Gate::Off) == bytes(Gate::Count), "seed {seed}");
        }
    }

    /// The pressure census (translator audit P1 / P2): every `*.cdxil` under the folders of
    /// `LARP_PRESSURE_CENSUS` (`;`-separated) translated as on the RTX 5080 with the switches
    /// of this process's environment (run it with the play launch's: `LARP_CUT_LICM=1`,
    /// `LARP_XLATE_LOADS=dom`, ...), with the accounting off, counting, and each gate on.
    /// Asserts that counting changes no program; prints per program what each gate found and
    /// whether its bytes changed. Counts, not card time.
    #[test]
    #[ignore = "the title's programs: LARP_PRESSURE_CENSUS=<folder>[;<folder>...], run by hand"]
    fn pressure_census() {
        let Some(dirs) = std::env::var_os("LARP_PRESSURE_CENSUS") else { return };
        crate::emit::set_host_max_wave(32);
        crate::emit::set_host_nvidia(true);
        crate::emit::set_host_native_fp16(true);
        crate::emit::set_view_heap_limit(1_000_000 - 1);
        crate::emit::set_view_title_limit(1_000_000 - 1 - 1 - (1 << 17) - (1 << 18));
        let mut files: Vec<std::path::PathBuf> = std::env::split_paths(&dirs)
            .flat_map(|d| std::fs::read_dir(d).expect("census folder").flatten().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "cdxil"))
            .collect();
        // one program once, whichever folder or name (`<hash>.cdxil`, `<hash>.<stage>.cdxil`)
        let hash_of = |p: &std::path::PathBuf| p.file_name().and_then(|n| n.to_str()).and_then(|n| n.split('.').next()).map(str::to_owned);
        files.sort_by_key(hash_of);
        files.dedup_by_key(|p| hash_of(p));
        let (mut programs, mut took_licm, mut took_dom, mut licm_changed, mut dom_changed) = (0, 0, 0, 0, 0);
        let (mut total_count, mut total_licm, mut total_dom) = (Pressure::default(), Pressure::default(), Pressure::default());
        for f in &files {
            let name = f.file_name().unwrap().to_string_lossy().into_owned();
            let bytes = std::fs::read(f).expect("container");
            let run = |licm: Gate, dom: Gate| {
                let _g = GateOverride::set(licm, dom);
                take_pressure();
                let out = crate::emit::translate(&bytes).map(|t| t.dxil);
                (out, take_pressure())
            };
            let (off, _) = run(Gate::Off, Gate::Off);
            let Ok(off) = off else {
                println!("{name}: not translated");
                continue;
            };
            programs += 1;
            let (count, c) = run(Gate::Count, Gate::Count);
            assert!(count.as_ref().ok() == Some(&off), "{name}: counting changed the program");
            let (licm, l) = run(Gate::On, Gate::Off);
            let (dom, d) = run(Gate::Off, Gate::On);
            let licm_diff = licm.as_ref().ok() != Some(&off);
            let dom_diff = dom.as_ref().ok() != Some(&off);
            took_licm += u32::from(c.hoisted + c.refused > 0);
            took_dom += u32::from(c.reused + c.kept + c.local > 0);
            licm_changed += u32::from(licm_diff);
            dom_changed += u32::from(dom_diff);
            total_count.add(&c);
            total_licm.add(&l);
            total_dom.add(&d);
            if c.hoisted + c.refused + c.reused + c.kept > 0 || licm_diff || dom_diff {
                println!(
                    "{name}: LICM loops {} through {} words; now {} hoists +{} words; on {} admitted +{}, {} refused (+{} words){}; \
                     reread local {}, other block now {} (+{} words, {} by FIXED, peak {}); on kept {} (+{} words held off){}",
                    c.loops, c.base, c.hoisted, c.hoist_words, l.hoisted, l.hoist_words, l.refused, l.refused_words,
                    if licm_diff { " CHANGED" } else { "" },
                    c.local, c.reused, c.reuse_words, c.fixed, c.peak, d.kept, d.kept_words,
                    if dom_diff { " CHANGED" } else { "" },
                );
            }
        }
        println!(
            "census: {programs} programs; LICM in {took_licm} (changed by LARP_LICM_PRESSURE: {licm_changed}), rereads in {took_dom} \
             (changed by LARP_DOM_PRESSURE: {dom_changed})\n  counting: {total_count:?}\n  licm on: {total_licm:?}\n  dom on: {total_dom:?}"
        );
    }

    /// With the switches unset the module is that of the base (65238fdc, before the accounting):
    /// 48 random modules optimised with every pass, `LARP_XLATE_LOADS=dom` and `LARP_CUT_LICM`,
    /// against the digests (first 16 hex digits of BLAKE3) the base's build gave for them
    /// ([`off_digests`] run on both). Must fail: any change of the off path's bytes.
    #[test]
    fn off_path_matches_the_base_on_random_modules() {
        use crate::emit::xcost::{CUT_LICM, LOADS_DOM, Override, SpecOverride};
        const BASE: [&str; 48] = [
            "737110ede676758d", "a628632ae59cf311", "fc578b1eac4bb7f2", "f041f1ecda4ffe7a",
            "4c7f0e72827c1ffd", "740b0736103aff44", "9f98bcbd03102dc9", "3f2eb726a9ca7315",
            "f982d49f06442768", "e6b164a1e581cd0f", "c83708742f9c3d12", "aede1eb2a9dd1956",
            "859212548972e362", "253863088e7ab97c", "f53a8d38d2b584c7", "c8c8347b1b1b50f4",
            "65e7b2718d0d9192", "6f932847f73ef45b", "6a4489904ade345d", "fce33b6875e81d0e",
            "57fea2d5e2d78a28", "df5162b2c9bd2c8f", "809da2b53d12a29a", "49923c3e01672945",
            "49cfd6a5fab45777", "28cbfe985e3315a6", "d4827c22d0aeb477", "4058f34cc79ec9e2",
            "65b0f8bf029eb02b", "5a95b62662dd44a3", "80e9573e1fe3b687", "88e62c7a7843935b",
            "c431d803b8624aa9", "63a7ef21c4463d04", "0fccb47e979e2881", "8e742f39fc14fa13",
            "efe8b58ee1e4f035", "a3f801dd524b7155", "1d2ccd3931298039", "01df148967cea76e",
            "16dd8d80a0e50b74", "434964398059b921", "bfc85fddf54313c5", "d7fdee320323f25b",
            "6941a314e7a62c85", "762c5ec065e51f51", "4aa2753afa3e3990", "99c9d476c101aa22",
        ];
        let _o = Override::set(0, false, LOADS_DOM);
        let _s = SpecOverride::set(CUT_LICM);
        assert_eq!(pressure_gates(), (Gate::Off, Gate::Off), "run with LARP_LICM_PRESSURE and LARP_DOM_PRESSURE unset");
        // and no key takes them (`by_hash::rules_for` keys only a program whose flags are set)
        use crate::emit::by_hash::{DOM_PRESSURE, LICM_PRESSURE, own_flags};
        assert_eq!(own_flags(0x915e_d81e_a580_a276) & (LICM_PRESSURE | DOM_PRESSURE), 0);
        for (seed, base) in BASE.iter().enumerate() {
            let mut m = build_random_module(seed as u64);
            m.optimise(ALL);
            let d = blake3::hash(&m.write());
            assert_eq!(&d.to_hex()[..16], *base, "seed {seed}");
        }
    }

    /// The off path against the base (65238fdc): the digests of random modules and of the
    /// programs under `LARP_PRESSURE_CENSUS` with the switches unset, printed as the same test
    /// added to a checkout of the base prints them (compare the two outputs line by line).
    #[test]
    #[ignore = "digests of the translations with the switches unset, against a build of the base: run by hand"]
    fn off_digests() {
        use crate::emit::xcost::{CUT_LICM, LOADS_DOM, Override, SpecOverride};
        {
            let _o = Override::set(0, false, LOADS_DOM);
            let _s = SpecOverride::set(CUT_LICM);
            for seed in 0..48u64 {
                let mut m = build_random_module(seed);
                m.optimise(ALL);
                let d = blake3::hash(&m.write());
                println!("random {seed} {}", &d.to_hex()[..16]);
            }
        }
        let Some(dirs) = std::env::var_os("LARP_PRESSURE_CENSUS") else { return };
        crate::emit::set_host_max_wave(32);
        crate::emit::set_host_nvidia(true);
        crate::emit::set_host_native_fp16(true);
        crate::emit::set_view_heap_limit(1_000_000 - 1);
        crate::emit::set_view_title_limit(1_000_000 - 1 - 1 - (1 << 17) - (1 << 18));
        let mut files: Vec<std::path::PathBuf> = std::env::split_paths(&dirs)
            .flat_map(|d| std::fs::read_dir(d).expect("census folder").flatten().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "cdxil"))
            .collect();
        let hash_of = |p: &std::path::PathBuf| p.file_name().and_then(|n| n.to_str()).and_then(|n| n.split('.').next()).map(str::to_owned);
        files.sort_by_key(hash_of);
        files.dedup_by_key(|p| hash_of(p));
        for f in &files {
            let bytes = std::fs::read(f).expect("container");
            match crate::emit::translate(&bytes) {
                Ok(t) => println!("off {} {}", hash_of(f).unwrap(), &blake3::hash(&t.dxil).to_hex()[..16]),
                Err(_) => println!("off {} not-translated", hash_of(f).unwrap()),
            }
        }
    }
}
