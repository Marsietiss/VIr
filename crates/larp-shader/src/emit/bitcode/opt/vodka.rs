//! `LARP_VODKA_PASSES` ([`crate::emit::ports::vodka_passes`]): clean-up passes over the
//! finished module from vodka 0.6.1 by skuza-oss (github.com/skuza-oss/vodka, commit a3afc7a,
//! GPL-3.0-or-later), read in the form dilih 1.4.1 gives them (RicerBoy/DropItLikeItsHot
//! b01eee1d2, `crates/larp-shader/src/emit/bitcode/opt/vodka.rs`, GPL-3.0-or-later) and
//! ported by hand. Each is a bit of the switch (dilih's numbers); none runs unless named.
//!
//! Here:
//! - [`VODKA_SELECT_TREES`] (`simplify_select_trees`), in the rounds of
//!   [`Module::optimise`]: `select(c1, select(c2, a, b), b)` is `select(c1 & c2, a, b)`,
//!   `select(c1, a, select(c2, a, b))` is `select(c1 | c2, a, b)`, the i1
//!   `select(c1, c2 | x, x)` is `(c1 & c2) | x`, and what both sides of a select share
//!   comes out of it. The same value for every input: selects, `and` and `or` of bits.
//! - [`VODKA_DIAMONDS`] (`fold_simple_diamonds`, there after OceanDrive 73a5cfdb78), in the
//!   rounds: a branch whose two arms hold four instructions without an effect at most
//!   between them (no division) and lead to one join runs the arms in the branching block,
//!   and the join's values are selects there. Only where an arm takes a value out of an
//!   aggregate or the branch tests a value below 0 (vodka's shapes: a read's component
//!   behind a guard, an in-heap test). None of the instructions moved can fault, and each
//!   join takes what its arm gave.
//! - [`VODKA_NARROW`] (`narrow_raw_loads`), after the dead code is gone: a raw read whose
//!   result is only taken apart, and not up to its last dword, reads up to the last dword
//!   taken. The dwords before it stay, the first with them (vodka's first form moved them
//!   and read the wrong ones, its issue 40; dilih's and this one do not). The dwords kept
//!   are those the wider read gave where the host bounds each dword of a raw read on its
//!   own, which D3D12 does not promise: on NVIDIA hosts only, as `LARP_CUT_SMEM` and
//!   `LARP_SMEM_VEC` are ([`crate::emit::lower::smem_rows_host`]); dilih's acts on every
//!   host.
//!
//! Not here, of dilih's eleven:
//! - `simplify_cfg` and `merge_linear_blocks`: [`Module::simplify_cfg`] does both in every
//!   round already (larpcity/larp#3758).
//! - `coalesce_raw_loads`: `LARP_XLATE_LOADS=wide` ([`super::WIDE`]) is the same pass from
//!   the same pull request (3145); dilih's adds addresses split by `Module::upper_bound`,
//!   its range analysis, which this tree does not have.
//! - `dedup_barriers`: rule 1 of `LARP_CUT_BARRIERS` ([`Module::drop_barriers`]) is the
//!   same rule for the later barrier; the earlier one of two is not dropped here.
//! - `fold_uniform_wave_reads`, `hoist_heap_handles`, `collapse_invariant_wave_waterfalls`
//!   and `rewrite_interval_scan_loops` rest on dilih's `wave_uniform_set` and `places`
//!   (which values every lane holds alike, and where), which this tree has in another form
//!   (`bitcode/uniform.rs`, `LARP_UNIFORM`, which adds first-lane reads where dilih's pass
//!   removes them): not ported, the two would have to be made one first.
//!
//! Tests only ([`crate::emit::ports::vodka_planted`]): each pass has a wrong form (a diamond's
//! selects with their arms swapped, a read narrowed past its last dword taken) its tests must
//! catch, and each of the five rules of the select trees one of its own ([`SELECT_TREE_RULES`]:
//! the conditions joined the wrong way, or the arms swapped): a program the pass changes by one
//! rule says nothing about a fault planted in another.

use super::super::{Bin, Const, Inst, Module, Op, Term, TypeDef, V, for_each_operand, pred, successors};
use super::{map_operands, resolve};
use crate::emit::ports::{SELECT_TREE_RULES, VODKA_DIAMONDS, VODKA_NARROW, VODKA_SELECT_TREES};

/// Tests: whether `pass` runs its planted wrong form.
fn planted(pass: u32) -> bool {
    #[cfg(test)]
    {
        crate::emit::ports::vodka_planted() & pass != 0
    }
    #[cfg(not(test))]
    {
        let _ = pass;
        false
    }
}

impl Module {
    /// The passes of `passes` that join the rounds of [`Module::optimise`]
    /// ([`VODKA_SELECT_TREES`], [`VODKA_DIAMONDS`]): whether one changed anything.
    pub(super) fn vodka_round(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let mut changed = false;
        if passes & VODKA_SELECT_TREES != 0 {
            changed |= self.vodka_select_trees();
        }
        if passes & VODKA_DIAMONDS != 0 {
            changed |= self.vodka_diamonds();
        }
        changed
    }

    /// The pass of `passes` that runs after the dead code is gone ([`VODKA_NARROW`]).
    pub(super) fn vodka_last(&mut self, passes: u32) {
        if passes & VODKA_NARROW != 0 && !self.blocks.is_empty() && crate::emit::lower::smem_rows_host() {
            self.vodka_narrow_raw_loads();
        }
    }

    /// Everything that read a replaced value reads its replacement; replaced joins leave
    /// their blocks.
    fn vodka_rewrite(&mut self, repl: &[Option<V>]) {
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(repl, v));
            }
        }
    }

    /// A raw read by byte address (no place in a record: those have the record's bounds)
    /// of whole dwords: how many it reads.
    fn vodka_raw_read_width(&self, i: u32) -> Option<u32> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !matches!(self.funcs[*f as usize].name.as_str(), "dx.op.rawBufferLoad.i32" | "dx.op.rawBufferLoad.f32") {
            return None;
        }
        let [_, _, at, element, mask, align] = args[..] else {
            return None;
        };
        let undef = |v: V| matches!(v, V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef));
        if !undef(element) || undef(at) || !self.int_k(align).is_some_and(|(bits, k)| bits == 32 && k >= 4) {
            return None;
        }
        match self.int_k(mask) {
            Some((8, 1)) => Some(1),
            Some((8, 3)) => Some(2),
            Some((8, 7)) => Some(3),
            Some((8, 15)) => Some(4),
            _ => None,
        }
    }

    /// [`VODKA_NARROW`]: a raw read whose values are taken only by component, of the
    /// components up to the last one taken: its mask ends there.
    fn vodka_narrow_raw_loads(&mut self) {
        let plant = planted(VODKA_NARROW);
        let reached = self.reached();
        // Per instruction: the components 0-3 taken; 0xFF: a use other than one component
        // (the status, a join, an operand).
        let mut used = vec![0u8; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v {
                        used[src as usize] = 0xFF;
                    }
                });
            }
            for &id in &blk.body {
                if let Op::Extract(V::Inst(src), lane) = self.insts[id as usize].op {
                    if lane <= 3 {
                        if used[src as usize] != 0xFF {
                            used[src as usize] |= 1u8 << lane;
                        }
                    } else {
                        used[src as usize] = 0xFF;
                    }
                    continue;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        used[src as usize] = 0xFF;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term {
                used[src as usize] = 0xFF;
            }
        }
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            for pos in 0..self.blocks[b].body.len() {
                let id = self.blocks[b].body[pos];
                let lanes = used[id as usize];
                if lanes == 0 || lanes == 0xFF {
                    continue;
                }
                let Some(width) = self.vodka_raw_read_width(id) else {
                    continue;
                };
                let mut last = 31 - u32::from(lanes).leading_zeros();
                if plant && last > 0 {
                    last -= 1;
                }
                if last + 1 < width {
                    let mask = self.i8(((1u32 << (last + 1)) - 1) as u8);
                    if let Op::Call(_, ref mut args) = self.insts[id as usize].op {
                        args[4] = mask;
                    }
                }
            }
        }
    }

    /// [`VODKA_DIAMONDS`]: a branch whose two arms hold four instructions without an effect
    /// at most between them (no division), one of them taking a value of an aggregate or
    /// the branch a test of a value below 0, and lead to one join: the arms run in the
    /// branching block and the join's values are selects there.
    fn vodka_diamonds(&mut self) -> bool {
        let plant = planted(VODKA_DIAMONDS);
        let mut any = false;
        for _ in 0..8 {
            if self.blocks.len() < 3 {
                break;
            }
            let reached = self.reached();
            let mut incoming_edges = vec![0usize; self.blocks.len()];
            for (b, block) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &to in successors(block.term).iter() {
                    incoming_edges[to] += 1;
                }
            }
            let mut touched = vec![false; self.blocks.len()];
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut changed = false;

            for entry in 0..self.blocks.len() {
                if !reached[entry] || touched[entry] {
                    continue;
                }
                let Some(Term::CondBr(cond, t, f)) = self.blocks[entry].term else {
                    continue;
                };
                if t == f {
                    continue;
                }
                let Some(Term::Br(m)) = self.blocks[t].term else {
                    continue;
                };
                let is_arm = |b: usize| {
                    b != 0
                        && b != entry
                        && b != m
                        && !touched[b]
                        && incoming_edges[b] == 1
                        && self.blocks[b].phis.is_empty()
                        && matches!(self.blocks[b].term, Some(Term::Br(x)) if x == m)
                };
                if m == 0 || m == entry || touched[m] || !is_arm(t) || !is_arm(f) {
                    continue;
                }
                let pure_inst = |i: u32| match &self.insts[i as usize].op {
                    Op::Extract(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) => true,
                    Op::Bin(op, ..) => !matches!(op, Bin::SDiv | Bin::UDiv | Bin::URem),
                    _ => false,
                };
                let (tb, fb) = (&self.blocks[t].body, &self.blocks[f].body);
                if tb.len() + fb.len() > 4 || !tb.iter().all(|&i| pure_inst(i)) || !fb.iter().all(|&i| pure_inst(i)) {
                    continue;
                }
                let has_extract = tb.iter().chain(fb.iter()).any(|&i| matches!(self.insts[i as usize].op, Op::Extract(..)));
                let below_zero = match cond {
                    V::Inst(c) => matches!(
                        self.insts[c as usize].op,
                        Op::Cmp(pred::SLT, _, zero) if self.int_k(zero) == Some((32, 0))
                    ),
                    _ => false,
                };
                if !has_extract && !below_zero {
                    continue;
                }
                let mut phi_pairs = Vec::with_capacity(self.blocks[m].phis.len());
                let mut phis_ok = true;
                for &p in &self.blocks[m].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        phis_ok = false;
                        break;
                    };
                    let vt = incoming.iter().rfind(|&&(_, from)| from == t).map(|&(v, _)| v);
                    let vf = incoming.iter().rfind(|&&(_, from)| from == f).map(|&(v, _)| v);
                    let (Some(vt), Some(vf)) = (vt, vf) else {
                        phis_ok = false;
                        break;
                    };
                    let ty = self.insts[p as usize].ty;
                    let select_legal = matches!(self.types[ty.0 as usize], TypeDef::Int(_) | TypeDef::Float | TypeDef::Double);
                    if vt != vf && !select_legal {
                        phis_ok = false;
                        break;
                    }
                    phi_pairs.push((p, vt, vf));
                }
                if !phis_ok {
                    continue;
                }
                let arm_t = std::mem::take(&mut self.blocks[t].body);
                self.blocks[t].term = None;
                self.blocks[entry].body.extend(arm_t);
                let arm_f = std::mem::take(&mut self.blocks[f].body);
                self.blocks[f].term = None;
                self.blocks[entry].body.extend(arm_f);
                touched[t] = true;
                touched[f] = true;
                let mut remaining = Vec::new();
                for (p, vt, vf) in phi_pairs {
                    let sel = if vt == vf {
                        vt
                    } else if plant {
                        self.select(entry, cond, vf, vt)
                    } else {
                        self.select(entry, cond, vt, vf)
                    };
                    let Op::Phi(incoming) = &mut self.insts[p as usize].op else {
                        unreachable!("a join")
                    };
                    incoming.retain(|&(_, from)| reached[from] && from != t && from != f);
                    if incoming.is_empty() {
                        repl[p as usize] = Some(sel);
                    } else {
                        incoming.push((sel, entry));
                        remaining.push(p);
                    }
                }
                self.blocks[m].phis = remaining;
                self.blocks[entry].term = Some(Term::Br(m));
                incoming_edges[m] = incoming_edges[m].saturating_sub(1);
                touched[entry] = true;
                touched[m] = true;
                changed = true;
            }
            if !changed {
                break;
            }
            any = true;
            if repl.iter().any(Option::is_some) {
                // (the selects made above are past the end of `repl`: none is replaced)
                repl.resize(self.insts.len(), None);
                self.vodka_rewrite(&repl);
            }
        }
        any
    }

    /// [`VODKA_SELECT_TREES`]: `select(c1, select(c2, a, b), b)` is `select(c1 & c2, a, b)`,
    /// `select(c1, a, select(c2, a, b))` is `select(c1 | c2, a, b)`, the i1
    /// `select(c1, c2 | x, x)` is `(c1 & c2) | x`, and an operation both sides share comes
    /// out of the select (`select(c, k & a, k & b)` is `k & select(c, a, b)`, likewise `|`
    /// and a select of the same condition), where the inner value has no other use.
    fn vodka_select_trees(&mut self) -> bool {
        let wrong = |rule: usize| planted(SELECT_TREE_RULES[rule - 1]);
        let mut any_changed = false;
        let i1_ty = self.int(1);
        for _ in 0..4 {
            let reached = self.reached();
            let mut uses = vec![0u32; self.insts.len()];
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &id in blk.phis.iter().chain(&blk.body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            uses[u as usize] += 1;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                    uses[u as usize] += 1;
                }
            }
            let mut round_changed = false;
            for b in 0..self.blocks.len() {
                if !reached[b] || self.blocks[b].body.is_empty() {
                    continue;
                }
                let old_body = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(old_body.len());
                for i in old_body {
                    let ty = self.insts[i as usize].ty;
                    if let Op::Select(c, t, f) = self.insts[i as usize].op {
                        // 1. `select(c1, select(c2, a, b), b)` -> `select(c1 & c2, a, b)`
                        if let V::Inst(ti) = t
                            && uses[ti as usize] == 1
                            && let Op::Select(c2, a, b_arm) = self.insts[ti as usize].op
                            && b_arm == f
                        {
                            let m_id = self.insts.len() as u32;
                            let both = if wrong(1) { Bin::Or } else { Bin::And };
                            self.insts.push(Inst { ty: i1_ty, op: Op::Bin(both, c, c2) });
                            uses.push(1);
                            uses[ti as usize] = 0;
                            self.insts[i as usize].op = Op::Select(V::Inst(m_id), a, f);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 2. `select(c1, a, select(c2, a, b))` -> `select(c1 | c2, a, b)`
                        if let V::Inst(fi) = f
                            && uses[fi as usize] == 1
                            && let Op::Select(c2, a, b_arm) = self.insts[fi as usize].op
                            && a == t
                        {
                            let m_id = self.insts.len() as u32;
                            let either = if wrong(2) { Bin::And } else { Bin::Or };
                            self.insts.push(Inst { ty: i1_ty, op: Op::Bin(either, c, c2) });
                            uses.push(1);
                            uses[fi as usize] = 0;
                            self.insts[i as usize].op = Op::Select(V::Inst(m_id), t, b_arm);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 3. `select(c1, or(c2, x), x)` (i1) -> `or(c1 & c2, x)`
                        if ty == i1_ty
                            && let V::Inst(ti) = t
                            && uses[ti as usize] == 1
                            && let Op::Bin(Bin::Or, oa, ob) = self.insts[ti as usize].op
                            && (oa == f || ob == f)
                        {
                            let c2 = if oa == f { ob } else { oa };
                            let m_id = self.insts.len() as u32;
                            let both = if wrong(3) { Bin::Or } else { Bin::And };
                            self.insts.push(Inst { ty: i1_ty, op: Op::Bin(both, c, c2) });
                            uses.push(1);
                            uses[ti as usize] = 0;
                            self.insts[i as usize].op = Op::Bin(Bin::Or, V::Inst(m_id), f);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 4. The operation both arms share, out of the select: a select under one
                        // condition (5: an `and` or an `or`).
                        if let (V::Inst(ti), V::Inst(fi)) = (t, f)
                            && ti != fi
                            && (uses[ti as usize] == 1 || uses[fi as usize] == 1)
                        {
                            let factored = match (&self.insts[ti as usize].op, &self.insts[fi as usize].op) {
                                (&Op::Select(d1, a1, b1), &Op::Select(d2, a2, b2)) if d1 == d2 => {
                                    if a1 == a2 {
                                        Some((Op::Select(c, b1, b2), true, d1, a1))
                                    } else if b1 == b2 {
                                        Some((Op::Select(c, a1, a2), false, d1, b1))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some((inner_op, shared_true, d1, k)) = factored {
                                let inner_op = match inner_op {
                                    Op::Select(c, x, y) if wrong(4) => Op::Select(c, y, x),
                                    op => op,
                                };
                                let s_id = self.insts.len() as u32;
                                self.insts.push(Inst { ty, op: inner_op });
                                uses.push(1);
                                uses[ti as usize] = uses[ti as usize].saturating_sub(1);
                                uses[fi as usize] = uses[fi as usize].saturating_sub(1);
                                self.insts[i as usize].op =
                                    if shared_true { Op::Select(d1, k, V::Inst(s_id)) } else { Op::Select(d1, V::Inst(s_id), k) };
                                new_body.push(s_id);
                                new_body.push(i);
                                round_changed = true;
                                continue;
                            }
                            if self.int_bits(ty).is_some()
                                && let (&Op::Bin(bop1, a1, b1), &Op::Bin(bop2, a2, b2)) =
                                    (&self.insts[ti as usize].op, &self.insts[fi as usize].op)
                                && bop1 == bop2
                                && matches!(bop1, Bin::And | Bin::Or)
                            {
                                let shared = if a1 == a2 {
                                    Some((a1, b1, b2))
                                } else if a1 == b2 {
                                    Some((a1, b1, a2))
                                } else if b1 == a2 {
                                    Some((b1, a1, b2))
                                } else if b1 == b2 {
                                    Some((b1, a1, a2))
                                } else {
                                    None
                                };
                                if let Some((k, o1, o2)) = shared {
                                    let s_id = self.insts.len() as u32;
                                    let (o1, o2) = if wrong(5) { (o2, o1) } else { (o1, o2) };
                                    self.insts.push(Inst { ty, op: Op::Select(c, o1, o2) });
                                    uses.push(1);
                                    uses[ti as usize] = uses[ti as usize].saturating_sub(1);
                                    uses[fi as usize] = uses[fi as usize].saturating_sub(1);
                                    self.insts[i as usize].op = Op::Bin(bop1, k, V::Inst(s_id));
                                    new_body.push(s_id);
                                    new_body.push(i);
                                    round_changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                    new_body.push(i);
                }
                self.blocks[b].body = new_body;
            }
            if !round_changed {
                break;
            }
            any_changed = true;
        }
        any_changed
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Attr, Bin, Const, Module, Op, Term, V, pred};
    use super::super::{ALL, mask, signed};
    use crate::emit::ports::{SELECT_TREE_RULES, VODKA_ALL, VODKA_DIAMONDS, VODKA_NARROW, VODKA_SELECT_TREES, with_vodka_passes};

    /// `main` with one block, a function that gives input `a ^ b` and one that stores.
    struct Kit {
        m: Module,
        b: usize,
        input: V,
        store: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let store = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit { m, b, input, store }
    }

    /// Runs `m` on `inputs` (after vodka's interpreter in dilih's `opt/vodka/tests.rs`,
    /// the instructions these tests make): the stores it makes, in order. Reads a value
    /// before its definition ran: a panic.
    fn run(m: &Module, inputs: &[u32]) -> Vec<Vec<u64>> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut trace = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                    (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                    _ => 0,
                },
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..1000 {
            let blk = &m.blocks[b];
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else { panic!("a join") };
                    let v = incoming.iter().find(|x| x.1 == from).expect("a value for the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty).unwrap_or(32);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let r = match op {
                            Bin::Add => x.wrapping_add(y),
                            Bin::Sub => x.wrapping_sub(y),
                            Bin::Mul => x.wrapping_mul(y),
                            Bin::And => x & y,
                            Bin::Or => x | y,
                            Bin::Xor => x ^ y,
                            Bin::UDiv => x / y,
                            _ => panic!("an operation these tests do not make"),
                        };
                        r & mask(bits)
                    }
                    Op::Cmp(p, x, y) => {
                        let wide = m.int_bits(m.type_of(*x)).expect("integers");
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let (sx, sy) = (signed(wide, x), signed(wide, y));
                        u64::from(match *p {
                            pred::EQ => x == y,
                            pred::NE => x != y,
                            pred::IULT => x < y,
                            pred::SLT => sx < sy,
                            _ => panic!("a comparison these tests do not make"),
                        })
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        if m.funcs[*f as usize].name == "dx.op.loadInput.i32" {
                            u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                        } else {
                            trace.push(a);
                            0
                        }
                    }
                    _ => panic!("an instruction these tests do not make"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => return trace,
                Term::Br(t) => t,
                Term::CondBr(c, t, f) => {
                    if eval(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
            };
        }
        panic!("still running");
    }

    /// The instructions of `m`'s reached blocks that `is` holds for.
    fn count(m: &Module, is: impl Fn(&Op) -> bool) -> usize {
        let reached = m.reached();
        (0..m.blocks.len())
            .filter(|&b| reached[b])
            .flat_map(|b| m.blocks[b].body.iter())
            .filter(|&&i| is(&m.insts[i as usize].op))
            .count()
    }

    /// `m` cleaned up with `passes` of vodka's on (`plant`: those that run their wrong form).
    fn cleaned(mut m: Module, passes: u32, plant: u32) -> Module {
        with_vodka_passes(passes, plant, || m.optimise(ALL));
        m
    }

    /// A block of select trees of every shape [`Module::vodka_select_trees`] takes, and
    /// of shapes near them, over six inputs (the fifth: the four conditions' bits).
    fn select_program(seed: u64) -> Module {
        let Kit { mut m, b, input, store } = kit();
        let mut rng = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = |n: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) % n
        };
        let zero = m.i32(0);
        let mut pool: Vec<V> = (0..5)
            .map(|k| {
                let k = m.i32(k);
                m.call(b, input, vec![k, zero])
            })
            .collect();
        let five = m.i32(5);
        let bits = m.call(b, input, vec![five, zero]);
        let conds: Vec<V> = (0..4)
            .map(|k| {
                let bit = m.i32(1 << k);
                let x = m.bin(b, Bin::And, bits, bit);
                m.cmp(b, pred::NE, x, zero)
            })
            .collect();
        for n in 0..14u32 {
            let held = pool.len() as u64;
            let (a, x) = (pool[next(held) as usize], pool[next(held) as usize]);
            let (y, z) = (pool[next(held) as usize], pool[next(held) as usize]);
            let c1 = conds[next(4) as usize];
            let c2 = conds[next(4) as usize];
            let r = match next(7) {
                0 => {
                    let inner = m.select(b, c2, a, x);
                    m.select(b, c1, inner, x)
                }
                1 => {
                    let inner = m.select(b, c2, a, x);
                    m.select(b, c1, a, inner)
                }
                2 => {
                    let c3 = conds[next(4) as usize];
                    let either = m.bin(b, Bin::Or, c2, c3);
                    let bit = m.select(b, c1, either, c3);
                    m.select(b, bit, a, x)
                }
                3 => {
                    let (s, t) = (m.select(b, c2, a, x), m.select(b, c2, a, y));
                    m.select(b, c1, s, t)
                }
                4 => {
                    let (s, t) = (m.select(b, c2, x, a), m.select(b, c2, y, a));
                    m.select(b, c1, s, t)
                }
                5 => {
                    let (s, t) = (m.bin(b, Bin::And, a, x), m.bin(b, Bin::And, y, a));
                    m.select(b, c1, s, t)
                }
                // near the shapes, not one of them: the inner select's other arm differs
                _ => {
                    let inner = m.select(b, c2, a, x);
                    let outer = m.select(b, c1, inner, y);
                    m.bin(b, Bin::Xor, outer, z)
                }
            };
            pool.push(r);
            let at = m.i32(n);
            m.call(b, store, vec![at, r]);
        }
        m.terminate(b, Term::Ret);
        m
    }

    /// `LARP_VODKA_PASSES` select trees: every program stores what it stored without the
    /// pass, for every setting of the conditions; the pass leaves fewer selects; without
    /// the switch the module is the same bytes; each rule's planted form is caught.
    #[test]
    fn vodka_select_trees_store_the_same_values_with_fewer_selects() {
        let is_select = |op: &Op| matches!(op, Op::Select(..));
        let (mut was, mut now, mut caught) = (0, 0, [0; 5]);
        for seed in 0..40u64 {
            let unset = {
                let mut m = select_program(seed);
                m.optimise(ALL);
                m
            };
            let off = cleaned(select_program(seed), 0, 0);
            let other = cleaned(select_program(seed), VODKA_ALL & !VODKA_SELECT_TREES, 0);
            let on = cleaned(select_program(seed), VODKA_SELECT_TREES, 0);
            let wrong = SELECT_TREE_RULES.map(|rule| cleaned(select_program(seed), VODKA_SELECT_TREES, rule));
            assert_eq!(unset.write(), off.write(), "seed {seed}: off is not the module without the switch");
            assert_eq!(other.write(), off.write(), "seed {seed}: another pass's bit changed a block of selects");
            was += count(&off, is_select);
            now += count(&on, is_select);
            let mut differs = [false; 5];
            for bits in 0..16u32 {
                let inputs = [0x1111_0001, 0x2222_0020, 0x4444_0300, 0x8888_4000, 0xffff_0000, bits];
                let want = run(&off, &inputs);
                assert_eq!(want.len(), 14, "seed {seed}: a store was lost before the pass ran");
                assert_eq!(run(&on, &inputs), want, "seed {seed}, conditions {bits:04b}");
                for (d, w) in differs.iter_mut().zip(&wrong) {
                    *d |= run(w, &inputs) != want;
                }
            }
            for (c, d) in caught.iter_mut().zip(differs) {
                *c += usize::from(d);
            }
            let _ = on.write();
        }
        assert!(now < was, "the pass took no select away: {was} -> {now}");
        assert!(caught.iter().all(|&c| c > 0), "a rule's planted form was not caught in any of 40 programs: {caught:?}");
        eprintln!("vodka select trees: {was} -> {now} selects over 40 programs; each rule's planted form caught in {caught:?}");
    }

    /// What a diamond's arms hold.
    #[derive(Clone, Copy, PartialEq)]
    enum Arms {
        /// Three instructions without an effect.
        Small,
        /// Five.
        Large,
        /// A division.
        Divides,
    }

    /// `if (test) { p = (y + z) ^ x; q = y } else { p = y - z; q = z }`, both stored;
    /// `below_zero`: the test is `x < 0` (signed), else `x == 0`.
    fn diamond(below_zero: bool, arms: Arms) -> Module {
        let Kit { mut m, b, input, store } = kit();
        let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
        let x = m.call(b, input, vec![zero, zero]);
        let y = m.call(b, input, vec![one, zero]);
        let z = m.call(b, input, vec![two, zero]);
        let c = m.cmp(b, if below_zero { pred::SLT } else { pred::EQ }, x, zero);
        let (t, f, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(c, t, f));
        let sum = m.bin(t, Bin::Add, y, z);
        let mut p_t = m.bin(t, Bin::Xor, sum, x);
        if arms == Arms::Large {
            p_t = m.bin(t, Bin::Add, p_t, y);
            p_t = m.bin(t, Bin::Xor, p_t, z);
        }
        m.terminate(t, Term::Br(join));
        let p_f = if arms == Arms::Divides {
            let d = m.bin(f, Bin::Or, z, one);
            m.bin(f, Bin::UDiv, y, d)
        } else {
            m.bin(f, Bin::Sub, y, z)
        };
        m.terminate(f, Term::Br(join));
        let i32t = m.int(32);
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(p_t, t), (p_f, f)]);
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(y, t), (z, f)]);
        m.call(join, store, vec![zero, p]);
        m.call(join, store, vec![one, q]);
        m.terminate(join, Term::Ret);
        m
    }

    /// `LARP_VODKA_PASSES` diamonds: the small diamond on a test below 0 is one block of
    /// selects that stores what the branch stored; a larger one, one with a division and
    /// one on another test with no component taken keep their branch; without the switch
    /// the module is the same bytes; the planted form (the selects' arms swapped) is caught.
    #[test]
    fn vodka_diamonds_fold_small_arms_into_selects_and_keep_the_rest() {
        let branches = |m: &Module| {
            let reached = m.reached();
            (0..m.blocks.len()).filter(|&b| reached[b] && matches!(m.blocks[b].term, Some(Term::CondBr(..)))).count()
        };
        let inputs: [[u32; 3]; 5] =
            [[0, 7, 9], [1, 0x1234, 0x77], [0x8000_0000, 5, 3], [0xffff_ffff, 0x10, 0x100], [0x7fff_ffff, 2, 0]];
        for (below_zero, arms, folds) in [
            (true, Arms::Small, true),
            (true, Arms::Large, false),
            (true, Arms::Divides, false),
            (false, Arms::Small, false),
        ] {
            let unset = {
                let mut m = diamond(below_zero, arms);
                m.optimise(ALL);
                m
            };
            let off = cleaned(diamond(below_zero, arms), 0, 0);
            let on = cleaned(diamond(below_zero, arms), VODKA_DIAMONDS, 0);
            assert_eq!(unset.write(), off.write(), "off is not the module without the switch");
            assert_eq!(branches(&off), 1, "the branch is not there off (positive control)");
            assert_eq!(branches(&on), usize::from(!folds), "below zero {below_zero}, folds {folds}");
            if !folds {
                assert_eq!(on.write(), off.write(), "a diamond the pass does not take changed");
            }
            for i in &inputs {
                let want = run(&off, i);
                assert_eq!(want.len(), 2);
                assert_eq!(run(&on, i), want, "below zero {below_zero}, inputs {i:x?}");
            }
        }
        let off = cleaned(diamond(true, Arms::Small), 0, 0);
        let on = cleaned(diamond(true, Arms::Small), VODKA_DIAMONDS, 0);
        assert_eq!(count(&on, |op| matches!(op, Op::Select(..))), 2, "one select for each join");
        assert_eq!(on.reached().iter().filter(|&&r| r).count(), 1, "the join did not continue the block");
        let wrong = cleaned(diamond(true, Arms::Small), VODKA_DIAMONDS, VODKA_DIAMONDS);
        assert_eq!(branches(&wrong), 0);
        assert!(inputs.iter().any(|i| run(&wrong, i) != run(&off, i)), "the planted form was not caught");
    }

    /// Four raw reads of four, four, four and three dwords of which the first two, the
    /// third alone, all four and the first are taken: their masks after the clean-up.
    fn narrowed(passes: u32, plant: u32, nvidia: bool) -> (Vec<u64>, Vec<u8>) {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.bufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);
        let b = m.new_block();
        let (c0, c4) = (m.i32(0), m.i32(4));
        let srv = m.i8(0);
        let bind = m.aggregate(bind_ty, &[c0, c0, c0, srv]);
        let (op_bind, op_load) = (m.i32(217), m.i32(139));
        let no = m.bool(false);
        let h = m.call(b, f_bind, vec![op_bind, bind, c0, no]);
        let undef = m.undef(i32t);
        let mut slot = 0;
        for (at, mask, taken) in [(0u32, 15u8, &[0u32, 1][..]), (16, 15, &[2][..]), (32, 15, &[0, 1, 2, 3][..]), (48, 7, &[0][..])] {
            let (at, mask) = (m.i32(at), m.i8(mask));
            let r = m.call(b, f_load, vec![op_load, h, at, undef, mask, c4]);
            for &lane in taken {
                let x = m.extract(b, r, lane);
                let to = m.i32(slot);
                slot += 1;
                m.call(b, f_store, vec![to, x]);
            }
        }
        m.terminate(b, Term::Ret);
        let was = crate::emit::lower::TEST_HOST_NVIDIA.replace(Some(nvidia));
        let m = cleaned(m, passes, plant);
        crate::emit::lower::TEST_HOST_NVIDIA.set(was);
        let masks = m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32" => {
                    Some(m.int_k(args[4]).expect("a constant mask").1)
                }
                _ => None,
            })
            .collect();
        (masks, m.write())
    }

    /// `LARP_VODKA_PASSES` narrowing: a raw read ends at the last dword taken and keeps the
    /// dwords before it (the leading ones too); a read taken whole stays; off, and on a
    /// host that is not NVIDIA's, the module is the same bytes; the planted form (a read
    /// that ends before its last dword taken) is caught by the masks.
    #[test]
    fn vodka_narrow_ends_a_raw_read_at_its_last_dword_taken() {
        // Whether every dword taken of every read is in its mask.
        let covers = |masks: &[u64]| {
            [&[0u32, 1][..], &[2][..], &[0, 1, 2, 3][..], &[0][..]]
                .iter()
                .zip(masks)
                .all(|(taken, mask)| taken.iter().all(|lane| mask >> lane & 1 != 0))
        };
        let (off, off_bytes) = narrowed(0, 0, true);
        assert_eq!(off, vec![15, 15, 15, 7], "the wide reads are not there off (positive control)");
        let (other, other_bytes) = narrowed(VODKA_ALL & !VODKA_NARROW, 0, true);
        assert_eq!((other, &other_bytes), (off.clone(), &off_bytes), "another pass's bit narrowed a read");
        let (on, on_bytes) = narrowed(VODKA_NARROW, 0, true);
        assert_eq!(on, vec![3, 7, 15, 1]);
        assert!(covers(&on) && covers(&off));
        assert_ne!(on_bytes, off_bytes);
        let (elsewhere, elsewhere_bytes) = narrowed(VODKA_NARROW, 0, false);
        assert_eq!((elsewhere, elsewhere_bytes), (off, off_bytes), "narrowed on a host not known to bound each dword");
        let (wrong, _) = narrowed(VODKA_NARROW, VODKA_NARROW, true);
        assert!(!covers(&wrong), "the planted form was not caught: {wrong:?}");
    }
}
