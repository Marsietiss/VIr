//! GPU-RECOMPILE-1, `LARP_UNIFORM=1` ([`Module::uniform_recover`]): recovers the console
//! program's scalar (wave-wide) work that the translation spread over every lane.
//!
//! The console runs a scalar unit beside the vector one: `s_load` / `s_buffer_load`, the
//! address arithmetic of descriptors and the branches on scalar conditions run ONCE per
//! wave. The translation writes each of them as per-lane DXIL (a raw buffer read at an
//! address every lane computes alike, the wrap test and clamp of that address, the
//! descriptor index, the branch), and nothing in the DXIL tells the host compiler that the
//! values are the same in every lane: a read's result is per lane to it, so every value
//! made from it is too, and so is every branch on them. This pass proves which values are
//! the same in every lane and says so (`WaveReadLaneFirst`), which lets the host compiler
//! keep the whole chain (addresses, descriptor indices, loaded constants, branches) in its
//! uniform registers and branch once per wave: the console's own split, recovered.
//!
//! What is proved, and why the result is the same bits (exact by construction):
//! - A value is INVARIANT when it is the same in every lane of the dispatch's wave at every
//!   point it is used: constants, constant-buffer reads at invariant rows, the group's id
//!   (one per wave), arithmetic / compares / selects / casts / pure `dx.op` math of
//!   invariant values, and reads of a READ-ONLY view (an SRV or constant buffer: the
//!   handle's `annotateHandle` properties without the UAV bit) whose handle and address are
//!   invariant. Phis, wave reductions, thread / lane ids, inputs and UAV reads are never
//!   invariant (a loop's value differs between iterations, a reduction between active
//!   sets). Because every root is invariant for the whole wave, so is every value made
//!   from them: no loop or divergence makes two lanes see two values.
//! - `WaveReadLaneFirst(x)` is `x` when `x` is the same in every active lane. So:
//!   (a) each component read from an invariant read is replaced by `WaveReadLaneFirst` of
//!   it; (b) a branch on an invariant condition branches on `WaveReadLaneFirst` of it;
//!   (c) `WaveActiveAllTrue(c)` / `WaveActiveAnyTrue(c)` of an invariant `c` is `c`.
//! - The read-only rule is D3D12's: a view read as an SRV is not written in the same
//!   dispatch. Where that rule were broken (a racing write through another view of the
//!   same memory) the per-lane reads of the translation could differ between lanes; the
//!   console's own instruction was ONE scalar read per wave, which is what (a) gives.
//!
//! Tests only (`xcost::SPEC_PLANT`): each site is made wrong (a read's low bit flipped, a
//! branch and a folded wave test inverted), the must-fail control of the device
//! differential.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{Attr, Bin, Cast, Const, Inst, Module, Op, Term, TypeDef, V};

static READS_SEEN: AtomicU64 = AtomicU64::new(0);
static READS_MARKED: AtomicU64 = AtomicU64::new(0);
static BRANCHES_MARKED: AtomicU64 = AtomicU64::new(0);
static WAVE_FOLDED: AtomicU64 = AtomicU64::new(0);

/// (reads seen, read components marked uniform, branches marked, wave tests folded) since
/// the start: a positive control (reads seen 0 = the pass did not run, not "nothing to do").
pub fn counts() -> (u64, u64, u64, u64) {
    (READS_SEEN.load(Relaxed), READS_MARKED.load(Relaxed), BRANCHES_MARKED.load(Relaxed), WAVE_FOLDED.load(Relaxed))
}

/// What one run found in a module.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Recovered {
    /// Reads (raw, typed buffer, texture) of the module.
    pub reads: u32,
    /// Read components now marked uniform.
    pub marked: u32,
    pub branches: u32,
    pub folded: u32,
}

impl Recovered {
    pub(crate) fn changed(&self) -> bool {
        self.marked + self.branches + self.folded > 0
    }
}

// dx.op codes (DXIL).
const MATH_FIRST: i64 = 6; // FAbs .. Dot4 (56): pure arithmetic of their arguments
const MATH_LAST: i64 = 56;
const CBUFFER_LOAD: i64 = 58;
const CBUFFER_LOAD_LEGACY: i64 = 59;
const TEXTURE_LOAD: i64 = 66;
const BUFFER_LOAD: i64 = 68;
const GET_DIMENSIONS: i64 = 72;
const GROUP_ID: i64 = 94;
const WAVE_ANY_TRUE: i64 = 113;
const WAVE_ALL_TRUE: i64 = 114;
const WAVE_READ_FIRST: i64 = 118;
const LEGACY_F32_TO_F16: i64 = 130;
const LEGACY_F16_TO_F32: i64 = 131;
const RAW_BUFFER_LOAD: i64 = 139;
const ANNOTATE_HANDLE: i64 = 216;
const HANDLE_FROM_BINDING: i64 = 217;
const HANDLE_FROM_HEAP: i64 = 218;
/// `annotateHandle` properties, first dword: the UAV bit (DXIL resource properties).
const PROPS_UAV: i64 = 1 << 12;

impl Module {
    fn uni_dx(&self, i: u32) -> Option<i64> {
        match &self.insts[i as usize].op {
            Op::Call(f, args) if self.funcs[*f as usize].name.starts_with("dx.op.") => args.first().and_then(|&a| self.int_value(a)),
            _ => None,
        }
    }

    /// Whether `handle` (an `annotateHandle`) is a read-only view: an SRV or a constant buffer.
    fn uni_read_only(&self, handle: V) -> bool {
        let V::Inst(h) = handle else { return false };
        if self.uni_dx(h) != Some(ANNOTATE_HANDLE) {
            return false;
        }
        let Op::Call(_, args) = &self.insts[h as usize].op else { return false };
        let Some(&V::Const(props)) = args.get(2) else { return false };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else { return false };
        let Some(&first) = fields.first() else { return false };
        matches!(self.int_value(V::Const(first)), Some(k) if k & PROPS_UAV == 0)
    }

    /// The invariant values of the module (see the module notes): `inv[i]` for instruction `i`.
    pub(crate) fn invariant_insts(&self) -> Vec<bool> {
        use crate::emit::by_hash;
        self.invariant_with_joins(by_hash::own(by_hash::JOINS))
    }

    #[cfg(test)]
    pub(crate) fn invariant_with_joins_pub(&self, joins: bool) -> Vec<bool> {
        self.invariant_with_joins(joins)
    }

    /// `remat.rs` [`super::remat::REMAT_UREAD`]: the invariant values, joins taken.
    pub(super) fn invariant_with_joins_for_remat(&self) -> Vec<bool> {
        self.invariant_with_joins(true)
    }

    fn invariant_with_joins(&self, joins: bool) -> Vec<bool> {
        let mut inv = vec![false; self.insts.len()];
        let is = |inv: &Vec<bool>, v: V| match v {
            V::Const(_) => true,
            V::Inst(i) => inv[i as usize],
            V::Global(_) | V::Func(_) => false,
        };
        // SSA without phis among the roots: the only cycles go through phis, which are never
        // invariant, so repeating until nothing changes reaches the least solution.
        loop {
            let mut changed = false;
            for blk in &self.blocks {
                if joins {
                    // Distinct uniform inputs can still differ across divergent edges.
                    // Accept only the very same invariant SSA value on every edge.
                    for &p in &blk.phis {
                        if !inv[p as usize] && let Op::Phi(edges) = &self.insts[p as usize].op
                            && let Some(&(v, _)) = edges.first()
                            && is(&inv, v) && edges.iter().all(|&(other, _)| other == v)
                        {
                            inv[p as usize] = true;
                            changed = true;
                        }
                    }
                }
                for &i in &blk.body {
                    if inv[i as usize] {
                        continue;
                    }
                    let ok = match &self.insts[i as usize].op {
                        Op::Bin(_, a, b) | Op::Cmp(_, a, b) => is(&inv, *a) && is(&inv, *b),
                        Op::Cast(_, a) | Op::Extract(a, _) => is(&inv, *a),
                        Op::Select(c, t, f) => is(&inv, *c) && is(&inv, *t) && is(&inv, *f),
                        Op::Call(_, args) => match self.uni_dx(i) {
                            Some(k) if (MATH_FIRST..=MATH_LAST).contains(&k)
                                || matches!(k, CBUFFER_LOAD | CBUFFER_LOAD_LEGACY | GET_DIMENSIONS | LEGACY_F32_TO_F16 | LEGACY_F16_TO_F32 | ANNOTATE_HANDLE | HANDLE_FROM_BINDING | HANDLE_FROM_HEAP) =>
                            {
                                args.iter().all(|&a| is(&inv, a))
                            }
                            Some(GROUP_ID) => true,
                            Some(RAW_BUFFER_LOAD | BUFFER_LOAD | TEXTURE_LOAD) => {
                                args.len() > 1 && self.uni_read_only(args[1]) && args.iter().all(|&a| is(&inv, a))
                            }
                            _ => false,
                        },
                        _ => false,
                    };
                    if ok {
                        inv[i as usize] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                return inv;
            }
        }
    }

    /// `dx.op.waveReadLaneFirst.<ty>` for an i1 / i32 / f32 / f16 value type.
    fn uni_read_first(&mut self, ty: super::Ty) -> Option<u32> {
        let suffix = match self.types[ty.0 as usize] {
            TypeDef::Int(1) => "i1",
            TypeDef::Int(16) => "i16",
            TypeDef::Int(32) => "i32",
            TypeDef::Int(64) => "i64",
            TypeDef::Float => "f32",
            TypeDef::Half => "f16",
            _ => return None,
        };
        let i32t = self.int(32);
        let fty = self.func_ty(ty, vec![i32t, ty]);
        self.ptr(fty);
        let V::Func(f) = self.function(&format!("dx.op.waveReadLaneFirst.{suffix}"), fty, Some(Attr::NoUnwind), false) else {
            return None;
        };
        Some(f)
    }

    /// `v` marked uniform at the end of `out` (`WaveReadLaneFirst`; a bool through i32:
    /// `zext`, read, `!= 0`, the overloads every DXIL version takes); the instructions made
    /// go into `made`. `None` for a type it does not take.
    fn uni_mark(&mut self, out: &mut Vec<u32>, made: &mut std::collections::HashSet<u32>, v: V) -> Option<V> {
        let ty = self.type_of(v);
        let boolean = matches!(self.types[ty.0 as usize], TypeDef::Int(1));
        let at_ty = if boolean { self.int(32) } else { ty };
        let f = self.uni_read_first(at_ty)?;
        let code = self.i32(WAVE_READ_FIRST as u32);
        let mut push = |m: &mut Module, ty: super::Ty, op: Op| {
            let i = m.insts.len() as u32;
            m.insts.push(Inst { ty, op });
            out.push(i);
            made.insert(i);
            V::Inst(i)
        };
        if boolean {
            let z = push(self, at_ty, Op::Cast(Cast::ZExt, v));
            let r = push(self, at_ty, Op::Call(f, vec![code, z]));
            let zero = self.i32(0);
            Some(push(self, ty, Op::Cmp(super::pred::NE, r, zero)))
        } else {
            Some(push(self, ty, Op::Call(f, vec![code, v])))
        }
    }

    /// The wrong form of `v` (the must-fail control): its low bit flipped (a bool inverted).
    fn uni_planted(&mut self, out: &mut Vec<u32>, v: V) -> V {
        let ty = self.type_of(v);
        // 1: a bool, 2: another integer, 3: an f32, 0: left as it is
        let kind = match &self.types[ty.0 as usize] {
            TypeDef::Int(1) => 1,
            TypeDef::Int(_) => 2,
            TypeDef::Float => 3,
            _ => 0,
        };
        let mut mk = |m: &mut Module, ty: super::Ty, op: Op| {
            let i = m.insts.len() as u32;
            m.insts.push(Inst { ty, op });
            out.push(i);
            V::Inst(i)
        };
        match kind {
            1 => {
                let t = self.bool(true);
                mk(self, ty, Op::Bin(Bin::Xor, v, t))
            }
            2 => {
                let one = self.int_const(ty, 1);
                mk(self, ty, Op::Bin(Bin::Xor, v, one))
            }
            3 => {
                let i32t = self.int(32);
                let one = self.i32(1);
                let b = mk(self, i32t, Op::Cast(Cast::Bitcast, v));
                let x = mk(self, i32t, Op::Bin(Bin::Xor, b, one));
                mk(self, ty, Op::Cast(Cast::Bitcast, x))
            }
            _ => v,
        }
    }

    /// Runs the pass (module notes). Changes nothing where it marks nothing.
    pub(crate) fn uniform_recover(&mut self) -> Recovered {
        let plant = crate::emit::xcost::spec_test_bits() & crate::emit::xcost::SPEC_PLANT != 0;
        let inv = self.invariant_insts();
        let mut found = Recovered::default();
        // (a) components of invariant reads
        let mut read_of = vec![false; self.insts.len()];
        for blk in &self.blocks {
            for &i in &blk.body {
                if matches!(self.uni_dx(i), Some(RAW_BUFFER_LOAD | BUFFER_LOAD | TEXTURE_LOAD)) {
                    found.reads += 1;
                    read_of[i as usize] = inv[i as usize];
                }
            }
        }
        // replacement of an instruction's uses, and the instructions made here (never remapped)
        let mut repl: HashMap<u32, V> = HashMap::new();
        let mut made: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for b in 0..self.blocks.len() {
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut out = Vec::with_capacity(body.len());
            for &i in &body {
                out.push(i);
                let src = match self.insts[i as usize].op {
                    Op::Extract(V::Inst(r), _) if read_of[r as usize] => Some(i),
                    _ => None,
                };
                if let Some(i) = src {
                    let Some(mut v) = self.uni_mark(&mut out, &mut made, V::Inst(i)) else { continue };
                    if plant {
                        let before = self.insts.len() as u32;
                        v = self.uni_planted(&mut out, v);
                        made.extend(before..self.insts.len() as u32);
                    }
                    repl.insert(i, v);
                    found.marked += 1;
                }
            }
            self.blocks[b].body = out;
        }
        // (c) wave tests of invariant conditions
        let mut folded: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for blk in 0..self.blocks.len() {
            let body = self.blocks[blk].body.clone();
            let mut out = Vec::with_capacity(body.len());
            for &i in &body {
                out.push(i);
                if !matches!(self.uni_dx(i), Some(WAVE_ANY_TRUE | WAVE_ALL_TRUE)) {
                    continue;
                }
                let Op::Call(_, args) = &self.insts[i as usize].op else { continue };
                let Some(&c) = args.get(1) else { continue };
                let invariant = match c {
                    V::Const(_) => true,
                    V::Inst(x) => inv[x as usize],
                    _ => false,
                };
                if !invariant {
                    continue;
                }
                let mut v = c;
                if plant {
                    let before = self.insts.len() as u32;
                    v = self.uni_planted(&mut out, v);
                    made.extend(before..self.insts.len() as u32);
                }
                repl.insert(i, v);
                folded.insert(i);
                found.folded += 1;
            }
            self.blocks[blk].body = out;
        }
        // (b) branches on invariant conditions (not on a constant: the clean-up folds those);
        // a folded wave test's condition is the invariant value it was folded to
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(V::Inst(c), t, e)) = self.blocks[b].term else { continue };
            let (invariant, operand) = match repl.get(&c) {
                Some(&r) => (folded.contains(&c), r),
                None => ((c as usize) < inv.len() && inv[c as usize], V::Inst(c)),
            };
            if !invariant || matches!(operand, V::Const(_)) {
                continue;
            }
            let mut out = std::mem::take(&mut self.blocks[b].body);
            let Some(mut v) = self.uni_mark(&mut out, &mut made, operand) else {
                self.blocks[b].body = out;
                continue;
            };
            // (a folded test's value is planted already: once is the wrong form)
            if plant && !repl.contains_key(&c) {
                let before = self.insts.len() as u32;
                v = self.uni_planted(&mut out, v);
                made.extend(before..self.insts.len() as u32);
            }
            self.blocks[b].body = out;
            self.blocks[b].term = Some(Term::CondBr(v, t, e));
            found.branches += 1;
        }
        // every use of a replaced value but the new instructions' own operands
        if !repl.is_empty() {
            let map = |v: V| match v {
                V::Inst(i) => repl.get(&i).copied().unwrap_or(v),
                _ => v,
            };
            for blk in &mut self.blocks {
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(map(c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for blk in blocks {
                for &i in blk.phis.iter().chain(&blk.body) {
                    if !made.contains(&i) {
                        super::opt::map_operands(&mut insts[i as usize].op, map);
                    }
                }
            }
        }
        READS_SEEN.fetch_add(u64::from(found.reads), Relaxed);
        READS_MARKED.fetch_add(u64::from(found.marked), Relaxed);
        BRANCHES_MARKED.fetch_add(u64::from(found.branches), Relaxed);
        WAVE_FOLDED.fetch_add(u64::from(found.folded), Relaxed);
        found
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, pred};
    use super::*;

    struct Built {
        m: Module,
        /// The four read components: SRV at an invariant address, UAV, SRV at the thread
        /// id, SRV at an address made from the first (chained).
        e: [V; 4],
        /// The wave tests: of an invariant compare, of a per-thread compare.
        w: [V; 2],
        stores: usize,
        blocks: [usize; 5],
    }

    fn built() -> Built {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let void = m.void();
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ret_ty = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let decl = |m: &mut Module, name: &str, ret, params: Vec<super::super::Ty>, attr| {
            let f = m.func_ty(ret, params);
            m.ptr(f);
            m.function(name, f, Some(attr), false)
        };
        let heap = decl(&mut m, "dx.op.createHandleFromHeap", i32t, vec![i32t, i32t, i1t, i1t], Attr::ReadNone);
        let annotate = decl(&mut m, "dx.op.annotateHandle", i32t, vec![i32t, i32t, props_ty], Attr::ReadNone);
        let cbuf = decl(&mut m, "dx.op.cbufferLoadLegacy.i32", i32t, vec![i32t, i32t, i32t], Attr::ReadOnly);
        let raw = decl(&mut m, "dx.op.rawBufferLoad.i32", ret_ty, vec![i32t, i32t, i32t, i32t, i32t, i32t], Attr::ReadOnly);
        let tid = decl(&mut m, "dx.op.threadIdInGroup.i32", i32t, vec![i32t, i32t], Attr::ReadNone);
        let all = decl(&mut m, "dx.op.waveAllTrue", i1t, vec![i32t, i1t], Attr::NoUnwind);
        let store = decl(&mut m, "dx.op.bufferStore.i32", void, vec![i32t, i32t], Attr::NoUnwind);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let blocks = [m.new_block(), m.new_block(), m.new_block(), m.new_block(), m.new_block()];
        let b = blocks[0];
        let (k0, k1, k4, k7, k16) = (m.i32(0), m.i32(1), m.i32(4), m.i32(7), m.i32(16));
        let f = m.bool(false);
        let code = |m: &mut Module, k: i64| m.i32(k as u32);
        let (c_heap, c_ann, c_cb, c_raw, c_tid, c_all, c_st) =
            (code(&mut m, HANDLE_FROM_HEAP), code(&mut m, ANNOTATE_HANDLE), code(&mut m, CBUFFER_LOAD_LEGACY), code(&mut m, RAW_BUFFER_LOAD), code(&mut m, 95), code(&mut m, WAVE_ALL_TRUE), code(&mut m, 69));
        let (k11, kuav) = (m.i32(11), m.i32(11 | PROPS_UAV as u32));
        let p_srv = m.aggregate(props_ty, &[k11, k0]);
        let p_uav = m.aggregate(props_ty, &[kuav, k0]);
        let undef = m.undef(i32t);
        let h = m.call(b, heap, vec![c_heap, k1, f, f]);
        let srv = m.call(b, annotate, vec![c_ann, h, p_srv]);
        let uav = m.call(b, annotate, vec![c_ann, h, p_uav]);
        let row = m.call(b, cbuf, vec![c_cb, srv, k0]);
        let addr = m.bin(b, Bin::Add, row, k16);
        let t = m.call(b, tid, vec![c_tid, k0]);
        let read = |m: &mut Module, view, at| {
            let r = m.call(b, raw, vec![c_raw, view, at, undef, k1, k4]);
            m.extract(b, r, 0)
        };
        let e0 = read(&mut m, srv, addr);
        let e1 = read(&mut m, uav, addr);
        let e2 = read(&mut m, srv, t);
        let a2 = m.bin(b, Bin::Add, e0, k4);
        let e3 = read(&mut m, srv, a2);
        let ci = m.cmp(b, pred::EQ, e0, k0);
        let ct = m.cmp(b, pred::EQ, t, k0);
        let w0 = m.call(b, all, vec![c_all, ci]);
        let w1 = m.call(b, all, vec![c_all, ct]);
        let stores = m.blocks[b].body.len();
        for v in [e0, e1, e2, e3] {
            m.call(b, store, vec![c_st, v]);
        }
        let _ = w1;
        m.terminate(b, Term::CondBr(w0, blocks[1], blocks[2]));
        let c2 = m.cmp(blocks[1], pred::EQ, e3, k7);
        m.terminate(blocks[1], Term::CondBr(c2, blocks[3], blocks[3]));
        m.terminate(blocks[2], Term::Br(blocks[3]));
        let p = m.phi(blocks[3], i32t);
        m.set_phi(p, vec![(e0, blocks[1]), (e1, blocks[2])]);
        let c3 = m.cmp(blocks[3], pred::EQ, p, k0);
        m.terminate(blocks[3], Term::CondBr(c3, blocks[4], blocks[4]));
        m.terminate(blocks[4], Term::Ret);
        Built { m, e: [e0, e1, e2, e3], w: [w0, w1], stores, blocks }
    }

    fn stored(m: &Module, b: usize) -> Vec<V> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => Some(args[1]),
                _ => None,
            })
            .collect()
    }

    /// What `v` marks uniform: `WaveReadLaneFirst(x)` gives `x`, a bool's `zext` / read /
    /// `!= 0` gives the bool.
    fn read_first_of(m: &Module, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        match &m.insts[i as usize].op {
            Op::Call(f, args) if m.funcs[*f as usize].name.starts_with("dx.op.waveReadLaneFirst") => Some(args[1]),
            Op::Cmp(pred::NE, r, _) => match read_first_of(m, *r)? {
                V::Inst(z) => match m.insts[z as usize].op {
                    Op::Cast(Cast::ZExt, x) => Some(x),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        }
    }

    #[test]
    fn join_needs_one_invariant_value_even_on_divergent_edges() {
        let mut x = built();
        let p = x.m.blocks[3].phis[0];
        let a = x.m.i32(1);
        let b = x.m.i32(2);
        for (left, right, expected) in [(a, b, false), (x.e[1], x.e[1], false), (a, a, true)] {
            if let Op::Phi(edges) = &mut x.m.insts[p as usize].op {
                edges[0].0 = left;
                edges[1].0 = right;
            }
            assert_eq!(x.m.invariant_with_joins(true)[p as usize], expected);
            assert!(!x.m.invariant_with_joins(false)[p as usize]);
        }
    }

    #[test]
    fn invariant_reads_branches_and_wave_tests_are_recovered_and_the_others_stay() {
        let mut x = built();
        let inv = x.m.invariant_insts();
        let is = |v: V| matches!(v, V::Inst(i) if inv[i as usize]);
        assert_eq!([is(x.e[0]), is(x.e[1]), is(x.e[2]), is(x.e[3])], [true, false, false, true], "invariant reads");
        let _ = x.stores;
        let found = x.m.uniform_recover();
        assert_eq!(found, Recovered { reads: 4, marked: 2, branches: 2, folded: 1 });
        let s = stored(&x.m, x.blocks[0]);
        assert_eq!(read_first_of(&x.m, s[0]), Some(x.e[0]), "the SRV read at an invariant address is marked");
        assert_eq!(s[1], x.e[1], "the UAV read stays");
        assert_eq!(s[2], x.e[2], "the read at the thread id stays");
        assert_eq!(read_first_of(&x.m, s[3]), Some(x.e[3]), "the chained read is marked");
        // the wave test of the invariant compare is the compare, under a uniform branch
        let Some(Term::CondBr(c, ..)) = x.m.blocks[x.blocks[0]].term else { panic!() };
        let folded_to = read_first_of(&x.m, c).expect("the branch is marked uniform");
        assert!(matches!(folded_to, V::Inst(i) if matches!(x.m.insts[i as usize].op, Op::Cmp(..))), "WaveActiveAllTrue of an invariant compare is the compare");
        // the per-thread wave test stays, and the branch on a phi stays
        let V::Inst(w1) = x.w[1] else { panic!() };
        assert!(matches!(x.m.insts[w1 as usize].op, Op::Call(..)));
        let Some(Term::CondBr(c3, ..)) = x.m.blocks[x.blocks[3]].term else { panic!() };
        assert!(read_first_of(&x.m, c3).is_none(), "a branch on a phi is not marked");
        let Some(Term::CondBr(c2, ..)) = x.m.blocks[x.blocks[1]].term else { panic!() };
        assert!(read_first_of(&x.m, c2).is_some(), "a branch on an invariant compare is marked");
    }

    #[test]
    fn planted_sites_are_wrong() {
        let _o = crate::emit::xcost::SpecOverride::set(crate::emit::xcost::SPEC_PLANT | crate::emit::xcost::SPEC_UNIFORM);
        let mut x = built();
        let found = x.m.uniform_recover();
        assert_eq!(found.marked, 2);
        let s = stored(&x.m, x.blocks[0]);
        for k in [0usize, 3] {
            let V::Inst(i) = s[k] else { panic!("read {k}") };
            assert!(matches!(x.m.insts[i as usize].op, Op::Bin(Bin::Xor, ..)), "read {k}: the planted form flips a bit");
        }
        let Some(Term::CondBr(c, ..)) = x.m.blocks[x.blocks[1]].term else { panic!() };
        let V::Inst(i) = c else { panic!() };
        assert!(matches!(x.m.insts[i as usize].op, Op::Bin(Bin::Xor, ..)), "the planted branch is inverted");
    }

    #[test]
    fn nothing_invariant_changes_nothing() {
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        m.terminate(b, Term::Ret);
        let (insts, funcs) = (m.insts.len(), m.funcs.len());
        assert!(!m.uniform_recover().changed());
        assert_eq!((m.insts.len(), m.funcs.len()), (insts, funcs), "a module with nothing invariant gained something");
    }
}
