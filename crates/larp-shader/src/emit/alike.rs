//! What every lane of a console wave holds alike, and where the whole wave stands together.
//!
//! A console wave64 compute program run as two host waves of 32 is exact only if the two
//! halves agree on everything the console has once per wave: its scalar registers, and the way
//! it goes at every branch it takes as one. The halves can only give each other values where
//! both stand (a group barrier must be reached by every thread), so the lowering has to know
//!
//! - which blocks every lane of the console wave runs together ([`Alike::all`]): no branch at
//!   which lanes may part lies between the entry and the block;
//! - which values are the same in every lane of the console wave ([`Alike::holds`]): a scalar
//!   made of such values, a VGPR written lane by lane from them, a load at such an address, a
//!   join of them where the lanes arrive together, a value the halves exchange. The compiler
//!   keeps wave-uniform data in VGPRs and fetches it with `v_readfirstlane`; of such a value
//!   each lane's own copy is the first lane's, and nothing needs exchanging.
//!
//! The two depend on each other (a branch on values alike in every lane is taken by the whole
//! wave; a join is alike only where the lanes arrive together), so they are found together as
//! the greatest fixed point: everything is taken to be alike and the wave to stay together,
//! and whatever a rule does not carry is struck until nothing changes. That is sound because
//! each rule only relies on what happened earlier in the wave's run: the first instruction to
//! make two lanes differ, or the first branch at which lanes part, would have to be one whose
//! rule holds, with everything before it alike.
//!
//! Scalars count too. Structurisation gives every lane its own copy of the scalar registers,
//! and trusts a branch on SCC to go one way for the whole wave. That is not so for a scalar
//! joined behind a branch lanes take differently, or carried out of a loop lanes leave at
//! different rounds, or taken from one host wave only (a wave OR that steers a loop over own
//! bits): a branch on such a scalar counts as one at which lanes may part, so no barrier is
//! put behind it.
//!
//! Only used for the programs `by_hash` names (`by_hash::ALIKE`).

use std::collections::{HashMap, HashSet};

use super::wave::{self, Shape};
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::structure::{Atom, Bool, LaneExit, Structured};

/// A natural loop: its blocks, and its blocks that end in a branch with a way out.
struct Loop {
    header: usize,
    blocks: Vec<bool>,
    exits: Vec<usize>,
}

/// A scalar an instruction reads that a lane may hold from another round of a loop, or from
/// another way to a join, than the console's wave ([`Alike::stale`]).
pub(super) struct Stale {
    /// Code offset of the instruction that reads it.
    pub reader: usize,
    /// The branches (by block) lanes part at before it: taken by the whole wave, the scalar is
    /// the wave's.
    pub around: Vec<usize>,
    /// What it reads is made from a first-lane read of a round of a loop the reader is behind
    /// (the descriptor of one of the values a waterfall loop goes over): the console has the
    /// last round's there, for every lane. A compiler that keeps to the threads of its source
    /// makes no such read, but the title's does where it takes a size from a picked descriptor.
    #[cfg_attr(not(test), allow(dead_code))]
    pub last_round: bool,
}

pub(super) struct Alike {
    /// Values (scalars, SCC, VGPR dwords) alike in every lane of the console wave where they
    /// are written.
    same: HashSet<Value>,
    /// Block writing each value (none: a program input).
    def: HashMap<Value, usize>,
    loops: Vec<Loop>,
    /// Per block: the loops it lies in.
    inside: Vec<Vec<usize>>,
    /// Per loop: every branch out of it is taken by the whole wave.
    left_together: Vec<bool>,
    /// Per block closed by a branch: the whole wave goes one way.
    pub together: Vec<bool>,
    /// Per branch block: the blocks only reached one way from it (its region).
    regions: Vec<(usize, Vec<bool>)>,
    /// Per block: every lane of the console wave that has not ended runs it together.
    pub all: Vec<bool>,
    /// The `v_readfirstlane` results that are the lane's own value (`find`'s `own_reads`).
    own: Vec<Value>,
}

impl Alike {
    /// Whether `v` is the same in every lane of the console wave that reads it in block `at`.
    pub(super) fn holds(&self, v: Value, at: usize) -> bool {
        self.same.contains(&v) && self.one_round(v, at)
    }

    /// Whether the lanes in block `at` all hold `v` from the same round of every loop around
    /// its writer: `at` is in the loop, or the wave leaves the loop together.
    fn one_round(&self, v: Value, at: usize) -> bool {
        match self.def.get(&v) {
            None => true,
            Some(&d) => self.inside[d].iter().all(|&l| self.loops[l].blocks[at] || self.left_together[l]),
        }
    }

    /// The scalars read where lanes may hold another value than the console's wave has in the
    /// register. The console writes a scalar once for the wave, also for lanes that have left
    /// the loop it is written in, or that skip the branch; here each lane is a thread with
    /// scalars of its own, and one that was not there keeps the value it had. Not lane masks
    /// (a lane's own bit stays its own), nor a value every round of the loop makes alike.
    pub(super) fn stale(&self, p: &Program, st: &Structured) -> Vec<Stale> {
        let scalar = |r: Reg, v: Value| match r {
            Reg::S(c) => c != EXEC && c != EXEC + 1 && !st.masks.contains_key(&v) && !st.highs.contains_key(&v),
            Reg::Scc => !st.scc_some.contains_key(&v),
            _ => false,
        };
        let parting = |b: &usize| !self.together[*b];
        // the exits at which lanes leave the loops around `v`'s writer on their own, seen from `at`
        let rounds = |v: Value, at: usize| -> Vec<usize> {
            let Some(&d) = self.def.get(&v) else { return Vec::new() };
            let left = |l: &&usize| !self.loops[**l].blocks[at] && !self.left_together[**l] && !self.every_round(p, v, **l);
            self.inside[d].iter().filter(left).flat_map(|&l| self.loops[l].exits.iter().copied().filter(parting)).collect()
        };
        let mut joins: HashMap<Value, Vec<usize>> = HashMap::new();
        loop {
            let before = joins.len();
            for (b, block) in p.blocks.iter().enumerate() {
                // (a way around the loop `b` heads is no other way to it)
                let back = |q: usize| self.loops.iter().any(|l| l.header == b && l.blocks[q]);
                for phi in block.phis.iter().filter(|f| scalar(f.reg, f.value)) {
                    if joins.contains_key(&phi.value) {
                        continue;
                    }
                    let mut around: Vec<usize> = Vec::new();
                    let differ = phi.args.iter().any(|&a| a != phi.args[0]);
                    for (&q, &arg) in block.preds.iter().zip(&phi.args) {
                        around.extend(joins.get(&arg).into_iter().flatten());
                        around.extend(rounds(arg, q));
                        if differ && !back(q) && !self.holds(phi.value, b) {
                            let parts = |(d, region): &&(usize, Vec<bool>)| parting(d) && region[q] && !region[b];
                            around.extend(self.regions.iter().filter(parts).map(|r| r.0));
                        }
                    }
                    if !around.is_empty() {
                        // (each branch once: a chain of joins would double the list at every step)
                        around.sort_unstable();
                        around.dedup();
                        joins.insert(phi.value, around);
                    }
                }
            }
            if joins.len() == before {
                break;
            }
        }
        let mut out = Vec::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for inst in &block.insts {
                let mut around: Vec<usize> = Vec::new();
                let mut last_round = false;
                for &(_, v) in inst.reads.iter().filter(|&&(r, v)| scalar(r, v)) {
                    around.extend(joins.get(&v).into_iter().flatten());
                    around.extend(rounds(v, b));
                    last_round |= self.of_a_round(p, v, b);
                }
                if !around.is_empty() {
                    around.sort_unstable();
                    around.dedup();
                    out.push(Stale { reader: inst.machine.offset, around, last_round });
                }
            }
        }
        out
    }

    /// [`Stale::last_round`], for `v` read in block `at`.
    fn of_a_round(&self, p: &Program, v: Value, at: usize) -> bool {
        let Some(&d) = self.def.get(&v) else { return false };
        self.inside[d].iter().filter(|&&l| !self.loops[l].blocks[at] && !self.left_together[l]).any(|&l| {
            let (mut seen, mut left) = (HashSet::from([v]), vec![v]);
            while let Some(v) = left.pop() {
                let Some(&d) = self.def.get(&v) else { continue };
                if !self.loops[l].blocks[d] {
                    continue;
                }
                let Some(i) = p.blocks[d].insts.iter().find(|i| i.writes.iter().any(|w| w.1 == v)) else { continue };
                if i.name() == "v_readfirstlane_b32" {
                    return true;
                }
                if matches!(i.fields, Fields::Sop { .. } | Fields::Smem { .. }) {
                    left.extend(i.reads.iter().filter(|r| matches!(r.0, Reg::S(c) if c != EXEC && c != EXEC + 1)).map(|r| r.1).filter(|&v| seen.insert(v)));
                }
            }
            false
        })
    }

    /// Whether every round of loop `l` gives `v` one value: written outside it, or made by a
    /// scalar instruction of such values alone (constants and what the dispatch binds).
    fn every_round(&self, p: &Program, v: Value, l: usize) -> bool {
        let (mut seen, mut left) = (HashSet::from([v]), vec![v]);
        while let Some(v) = left.pop() {
            let Some(&d) = self.def.get(&v) else { continue };
            if !self.loops[l].blocks[d] {
                continue;
            }
            let Some(i) = p.blocks[d].insts.iter().find(|i| i.writes.iter().any(|w| w.1 == v)) else { return false };
            if !matches!(i.fields, Fields::Sop { .. } | Fields::Smem { .. })
                || matches!(i.name(), "s_memtime" | "s_memrealtime" | "s_getreg_b32")
                || i.reads.iter().any(|&(r, _)| r == Reg::S(EXEC) || r == Reg::S(EXEC + 1))
            {
                return false;
            }
            left.extend(i.reads.iter().map(|r| r.1).filter(|&v| seen.insert(v)));
        }
        true
    }

    /// The branches on lane masks (by block) to take by the whole wave next: those at which
    /// lanes may part whose regions hold a block of `needs`, and those whose regions hold a
    /// place where a scalar that such a region's branch goes by is made ([`Alike::makers`]).
    ///
    /// A branch on a scalar the lanes do not hold alike is not one the halves can vote on. It
    /// may only be so because the wave does not stand together where the scalar is made (a
    /// first-lane read behind a branch on a lane mask, a wave OR that steers the loop the
    /// branch closes): the branches on lane masks around those places are taken by the wave
    /// first, and the branch is looked at again.
    pub(super) fn branches_around(
        &self,
        p: &Program,
        st: &Structured,
        needs: &[usize],
    ) -> Option<Vec<usize>> {
        let wave_any = |d: usize| st.wave_any.get(d).copied().flatten().is_some();
        let mut out = Vec::new();
        let mut made = vec![false; p.blocks.len()];
        let mut seen = HashSet::new();
        for (d, region) in &self.regions {
            if self.together[*d]
                || !needs
                    .iter()
                    .any(|&b| region.get(b).copied().unwrap_or(false))
            {
                continue;
            }
            if wave_any(*d) {
                out.push(*d);
            } else if let LaneExit::Branch { when, .. } = st.exits[*d] {
                for atom in st.bools.support(when) {
                    if let Atom::Uniform(v) | Atom::Lane(v) = atom
                        && !self.holds(v, *d)
                    {
                        self.makers(p, st, v, &mut made, &mut seen);
                    }
                }
            }
        }
        for (d, region) in &self.regions {
            if !self.together[*d]
                && wave_any(*d)
                && !out.contains(d)
                && region.iter().zip(&made).any(|(&inside, &m)| inside && m)
            {
                out.push(*d);
            }
        }
        Some(out)
    }

    /// Marks in `made` the blocks not every lane runs where the wave would have to stand
    /// together for `v` to be alike, by the rules [`find`] judges values with: a value a
    /// whole-wave section leaves by its shape (a reduction over the wave: the section's
    /// block), any other by [`rule`]: a first-lane or lane read (the halves give it where both
    /// stand), a mask operation whose SCC or number is read as data, the writer of a lane mask
    /// a ballot reads, and the blocks a join is reached from. Through the values not alike that
    /// `v` is made of: operands, not EXEC (it only masks); for a lane mask as an operand, the
    /// lane bits it stands for. What `rule` takes as alike nowhere ([`alike_nowhere`], and a
    /// lane's own first-lane read: a waterfall loop's) marks nothing and is not followed.
    fn makers(
        &self,
        p: &Program,
        st: &Structured,
        v: Value,
        made: &mut [bool],
        seen: &mut HashSet<Value>,
    ) {
        let is_mask = |x: Value| st.masks.contains_key(&x) || st.highs.contains_key(&x);
        let exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
        let mut mark = |b: usize| {
            if !self.all[b] {
                made[b] = true;
            }
        };
        let mut sections: HashMap<usize, HashMap<usize, wave::Section>> = HashMap::new();
        let mut work = vec![v];
        while let Some(v) = work.pop() {
            // (a value once: SSA values have one writer, and a loop's joins lead back to
            // values already followed)
            if !seen.insert(v) {
                continue;
            }
            let Some(&d) = self.def.get(&v) else { continue };
            let block = &p.blocks[d];
            if let Some(phi) = block.phis.iter().find(|ph| ph.value == v) {
                for (&q, &arg) in block.preds.iter().zip(&phi.args) {
                    mark(q);
                    if !self.holds(arg, q) {
                        work.push(arg);
                    }
                }
                continue;
            }
            let Some(i) = block
                .insts
                .iter()
                .position(|i| i.writes.iter().any(|w| w.1 == v))
            else {
                continue;
            };
            let inst = &block.insts[i];
            let mut from = Vec::new();
            // inside a whole-wave section: by what the simulation found the value to be, as
            // `find` judges it (before any rule)
            let in_block = sections.entry(d).or_insert_with(|| wave::sections(p, d));
            if let Some((_, sec)) = in_block.iter().find(|(s, sec)| i > **s && i < sec.end) {
                match sec.shapes.get(&v) {
                    Some(&Shape::Value(x)) => from.push(x),
                    // a reduction over the wave: the halves exchange it where both stand
                    Some(Shape::Active(..) | Shape::ActiveF64(..)) => mark(d),
                    // a constant is alike, any other shape alike nowhere
                    _ => {}
                }
                work.extend(from.into_iter().filter(|&x| !self.holds(x, d)));
                continue;
            }
            if alike_nowhere(inst) {
                continue;
            }
            match (&inst.fields, inst.name()) {
                (Fields::Valu(_), "v_readfirstlane_b32") => {
                    if !self.own.contains(&v) {
                        mark(d);
                    }
                    continue;
                }
                (Fields::Valu(_), "v_readlane_b32") => {
                    mark(d);
                    continue;
                }
                (Fields::Sop { .. }, _)
                    if inst
                        .writes
                        .iter()
                        .any(|&(r, w)| matches!(r, Reg::S(_)) && (is_mask(w) || exec(r))) =>
                {
                    mark(d);
                    continue;
                }
                (Fields::Sop { .. }, _) if super::lower::reads_mask_as_data(st, inst) => {
                    for &(r, x) in &inst.reads {
                        if exec(r) || is_mask(x) {
                            let lo = st.highs.get(&x).copied().unwrap_or(x);
                            if let Some(&w) = self.def.get(&lo) {
                                mark(w);
                            }
                        } else {
                            from.push(x);
                        }
                    }
                }
                _ => {
                    for &(r, x) in inst.reads.iter().filter(|r| !exec(r.0)) {
                        let lo = st.highs.get(&x).copied().unwrap_or(x);
                        match st.masks.get(&lo) {
                            Some(&m) if matches!(r, Reg::S(_)) && is_mask(x) => {
                                from.extend(st.bools.support(m).into_iter().filter_map(
                                    |a| match a {
                                        Atom::Uniform(u) | Atom::Lane(u) => Some(u),
                                        _ => None,
                                    },
                                ));
                            }
                            _ => from.push(x),
                        }
                    }
                }
            }
            work.extend(from.into_iter().filter(|&x| !self.holds(x, d)));
        }
    }
}

/// For the join at `b` of ways through the blocks `inside`: per block of them, whether lanes that
/// part at its branch arrive at the join by the same edge for all that: at most one of its ways
/// leads to the join, or all that do lead through one block before it, where the lanes are
/// together again.
fn rejoining(n: usize, b: usize, inside: &dyn Fn(usize) -> bool, succ: &dyn Fn(usize) -> Vec<usize>) -> Vec<bool> {
    // the ways backwards from the join, which stands as node `n` (a loop's head is inside too)
    let mut back: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for x in (0..n).filter(|&x| inside(x)) {
        for t in succ(x) {
            if t == b {
                back[n].push(x);
            } else if inside(t) {
                back[t].push(x);
            }
        }
    }
    let next = crate::ir::idoms_from(&back, n);
    (0..n)
        .map(|x| {
            let arrives = |t: &usize| *t == b || inside(*t) && next[*t] != usize::MAX;
            !inside(x) || succ(x).iter().filter(|t| arrives(t)).count() < 2 || next[x] != n
        })
        .collect()
}

thread_local! {
    #[cfg(test)]
    pub(super) static FIND_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Every branch that parts lanes before a join counts, as it did before [`rejoining`].
    #[cfg(test)]
    pub(super) static STRICT_JOINS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// How often [`rejoining`] gave another answer than that.
    #[cfg(test)]
    pub(super) static REJOINED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The analysis of `p` as `st` structures it. `own_reads`: `v_readfirstlane` results that are
/// the lane's own value by another rule (a waterfall loop's descriptor dwords), which differ
/// from lane to lane. `None` with an indirect exit.
pub(super) fn find(p: &Program, st: &Structured, own_reads: &[Value]) -> Option<Alike> {
    #[cfg(test)]
    FIND_HITS.set(FIND_HITS.get() + 1);
    let n = p.blocks.len();
    let regions = super::lower::branch_regions(st, true)?;
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; n];
    for (k, &b) in order.iter().enumerate() {
        index[b] = k;
    }
    let idom = crate::ir::idoms(&p.blocks, &order, &index);
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            break true;
        }
        let d = idom.get(b).copied().unwrap_or(usize::MAX);
        if d == b || d == usize::MAX {
            break false;
        }
        b = d;
    };
    let succ = |b: usize| -> Vec<usize> {
        match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End | LaneExit::Indirect => Vec::new(),
        }
    };
    let reached = |b: usize| index[b] != usize::MAX;
    // ---- loops ----
    let mut loops: Vec<Loop> = Vec::new();
    for &h in &order {
        let mut work: Vec<usize> = p.blocks[h].preds.iter().copied().filter(|&q| reached(q) && dominates(h, q)).collect();
        if work.is_empty() {
            continue;
        }
        let mut blocks = vec![false; n];
        blocks[h] = true;
        while let Some(b) = work.pop() {
            if !blocks[b] {
                blocks[b] = true;
                work.extend(p.blocks[b].preds.iter().copied().filter(|&q| reached(q)));
            }
        }
        let exits = (0..n)
            .filter(|&b| blocks[b] && matches!(st.exits[b], LaneExit::Branch { .. }) && succ(b).iter().any(|&t| !blocks[t]))
            .collect();
        loops.push(Loop { header: h, blocks, exits });
    }
    let inside: Vec<Vec<usize>> = (0..n).map(|b| (0..loops.len()).filter(|&l| loops[l].blocks[b]).collect()).collect();
    // ---- the blocks between a join and its dominator ----
    // (from the dominator on without passing the join, and from which the join is reached
    // without passing the dominator: where the lanes arriving at the join may have parted)
    let between = |b: usize| -> Vec<usize> {
        let d = idom[b];
        if d == usize::MAX || d == b {
            return Vec::new();
        }
        let mut fwd = vec![false; n];
        let mut work = vec![d];
        while let Some(x) = work.pop() {
            if fwd[x] || x == b {
                continue;
            }
            fwd[x] = true;
            work.extend(succ(x));
        }
        let mut back = vec![false; n];
        let mut work: Vec<usize> = p.blocks[b].preds.clone();
        while let Some(x) = work.pop() {
            if back[x] || !reached(x) {
                continue;
            }
            back[x] = true;
            if x != d {
                work.extend(p.blocks[x].preds.iter().copied());
            }
        }
        (0..n).filter(|&x| fwd[x] && back[x]).collect()
    };
    let joins: HashMap<usize, Vec<usize>> =
        (0..n).filter(|&b| reached(b) && !p.blocks[b].phis.is_empty()).map(|b| (b, between(b))).collect();
    // ---- everything alike until a rule says otherwise ----
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let mut def: HashMap<Value, usize> = HashMap::new();
    let mut same: HashSet<Value> = HashSet::new();
    for &(reg, v) in &p.inputs {
        // (the wave's scalars on entry; not the lanes' thread ids)
        if matches!(reg, Reg::S(c) if c != EXEC && c != EXEC + 1) {
            same.insert(v);
        }
    }
    let sections: Vec<HashMap<usize, wave::Section>> = (0..n).map(|b| wave::sections(p, b)).collect();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            def.insert(phi.value, b);
            if reached(b) && !matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) && !is_mask(phi.value) {
                same.insert(phi.value);
            }
        }
        for inst in &block.insts {
            for &(reg, w) in &inst.writes {
                def.insert(w, b);
                // A lane mask is no number. One a compare wrote stands for the lanes' own bits
                // of the compare (`Atom::Lane`), alike when what it compares is.
                let compare = matches!(inst.fields, Fields::Valu(_)) && matches!(reg, Reg::S(_)) && is_mask(w);
                if reached(b) && (compare || !is_mask(w)) && !matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                    same.insert(w);
                }
            }
        }
    }
    let mut a = Alike {
        same,
        def,
        left_together: vec![true; loops.len()],
        loops,
        inside,
        together: vec![true; n],
        regions,
        all: vec![true; n],
        own: own_reads.to_vec(),
    };
    // ([`rejoining`], made when first asked for: by join, and for a loop's head the ways into it
    // and the ways round it)
    let mut rejoin: HashMap<(usize, bool), Vec<bool>> = HashMap::new();
    loop {
        // the branches the whole wave takes one way, and where it stands together
        let bool_alike = |a: &Alike, b: Bool, at: usize| {
            st.bools.support(b).iter().all(|atom| match *atom {
                Atom::Uniform(v) | Atom::Lane(v) => a.holds(v, at),
                _ => false,
            })
        };
        let together: Vec<bool> = (0..n)
            .map(|b| match st.exits[b] {
                LaneExit::Branch { when, .. } => st.wide.contains(&b) || bool_alike(&a, when, b),
                _ => true,
            })
            .collect();
        a.together = together;
        a.left_together = a.loops.iter().map(|l| l.exits.iter().all(|&e| a.together[e])).collect();
        let mut all = vec![true; n];
        for (d, region) in &a.regions {
            if !a.together[*d] {
                for b in (0..n).filter(|&b| region[b]) {
                    all[b] = false;
                }
            }
        }
        a.all = all;
        let mut struck: Vec<Value> = Vec::new();
        for &b in &order {
            let block = &p.blocks[b];
            // joins: every lane arrives by the same edge, with a value alike on it
            if !block.phis.is_empty() {
                let lp = a.loops.iter().position(|l| l.header == b);
                let latches = block.preds.iter().filter(|&&q| reached(q) && dominates(b, q)).count();
                // the lanes that come by the blocks `inside` come by one edge: no branch there
                // parts them, or they are together again before the join
                let mut one_edge = |round: bool, inside: &dyn Fn(usize) -> bool| {
                    let mut parting = (0..n).filter(|&x| inside(x) && !a.together[x]).peekable();
                    if parting.peek().is_none() {
                        return true;
                    }
                    #[cfg(test)]
                    if STRICT_JOINS.get() {
                        return false;
                    }
                    let again = rejoin.entry((b, round)).or_insert_with(|| rejoining(n, b, inside, &succ));
                    let one = parting.all(|x| again[x]);
                    #[cfg(test)]
                    REJOINED.set(REJOINED.get() + usize::from(one));
                    one
                };
                let arrive = match lp {
                    Some(l) => {
                        let lo = &a.loops[l];
                        let entries = block.preds.iter().filter(|&&q| reached(q)).count() - latches;
                        let inner = latches <= 1 || one_edge(true, &|x| lo.blocks[x]);
                        let outer = entries <= 1 || one_edge(false, &|x| !lo.blocks[x] && joins[&b].contains(&x));
                        inner && outer
                    }
                    None => one_edge(false, &|x| joins[&b].contains(&x)),
                };
                for phi in &block.phis {
                    if !a.same.contains(&phi.value) {
                        continue;
                    }
                    let ok = arrive
                        && block.preds.iter().zip(&phi.args).all(|(&q, &arg)| !reached(q) || a.holds(arg, q));
                    if !ok {
                        struck.push(phi.value);
                    }
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                if !inst.writes.iter().any(|w| a.same.contains(&w.1)) {
                    continue;
                }
                // inside a whole-wave section: by what the simulation found the value to be
                if let Some((_, sec)) = sections[b].iter().find(|(s, sec)| i > **s && i < sec.end) {
                    for &(_, w) in &inst.writes {
                        let ok = match sec.shapes.get(&w) {
                            Some(&Shape::K(_)) => true,
                            Some(&Shape::Value(v)) => a.holds(v, b),
                            // a reduction over the wave: the halves exchange it where both stand
                            Some(&Shape::Active(..) | &Shape::ActiveF64(..)) => a.all[b],
                            _ => false,
                        };
                        if !ok && a.same.contains(&w) {
                            struck.push(w);
                        }
                    }
                    continue;
                }
                let (numbers, bits) = rule(p, st, &a, b, i, inst, own_reads, &bool_alike);
                for &(reg, w) in &inst.writes {
                    let compare = matches!(inst.fields, Fields::Valu(_)) && matches!(reg, Reg::S(_)) && is_mask(w);
                    let ok = if compare { bits } else { numbers };
                    if !ok && a.same.contains(&w) {
                        struck.push(w);
                    }
                }
            }
        }
        if struck.is_empty() {
            return Some(a);
        }
        for v in struck {
            a.same.remove(&v);
        }
    }
}

/// Whether instruction `i` of block `b` writes numbers alike in every lane of the console
/// wave, and (a compare, a carry) lane bits alike in every lane, given what is alike so far.
#[allow(clippy::too_many_arguments)]
fn rule(
    p: &Program,
    st: &Structured,
    a: &Alike,
    b: usize,
    i: usize,
    inst: &Inst,
    own_reads: &[Value],
    bool_alike: &dyn Fn(&Alike, Bool, usize) -> bool,
) -> (bool, bool) {
    let name = inst.name();
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
    // a lane mask as an operand: every lane's bit of it alike
    let mask_alike = |v: Value| {
        let lo = st.highs.get(&v).copied().unwrap_or(v);
        st.masks.get(&lo).is_some_and(|&m| bool_alike(a, m, b))
    };
    // every register the instruction reads as an operand (not EXEC, which masks it, nor the
    // old value of a VGPR it writes, which only lanes outside EXEC keep)
    let operands = || {
        let regs = crate::ir::operand_reads(p, inst);
        inst.reads.iter().filter(|r| regs.contains(&r.0) && !exec(r.0)).all(|&(reg, x)| match reg {
            Reg::S(_) if is_mask(x) => mask_alike(x),
            _ => a.holds(x, b),
        })
    };
    // lanes outside EXEC keep the old value: alike only if every lane is outside or none is,
    // and the old value is alike too
    let guard = || match st.guards[b][i] {
        None => true,
        Some(g) => {
            bool_alike(a, g, b)
                && inst.writes.iter().filter(|w| matches!(w.0, Reg::V(_))).all(|w| inst.read(w.0).is_none_or(|old| a.holds(old, b)))
        }
    };
    match &inst.fields {
        Fields::Sop { .. } => {
            let masky = inst.writes.iter().any(|&(r, w)| matches!(r, Reg::S(_)) && (is_mask(w) || exec(r)));
            if masky {
                // SCC of a mask operation as data is "some lane of the wave has it": the halves
                // exchange it where both stand
                (a.all[b], false)
            } else if super::lower::reads_mask_as_data(st, inst) {
                // a ballot: the halves exchange it where the mask is written, if both stand
                // there
                let ok = inst.reads.iter().all(|&(reg, x)| {
                    if exec(reg) || is_mask(x) {
                        let lo = st.highs.get(&x).copied().unwrap_or(x);
                        a.def.get(&lo).is_none_or(|&d| a.all[d])
                    } else {
                        a.holds(x, b)
                    }
                });
                (ok, false)
            } else {
                (inst.reads.iter().all(|&(_, x)| a.holds(x, b)), false)
            }
        }
        Fields::Smem { .. } => (inst.reads.iter().all(|&(_, x)| a.holds(x, b)), false),
        Fields::Valu(v) => {
            match name {
                "v_readfirstlane_b32" => {
                    if inst.writes.iter().any(|w| own_reads.contains(&w.1)) {
                        return (false, false);
                    }
                    // of a value alike in every lane, the lane's own; else the halves
                    // exchange the first lane's where both stand
                    let src = match v.src.first() {
                        Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)),
                        _ => None,
                    };
                    return (src.is_some_and(|x| a.holds(x, b)) || a.all[b], false);
                }
                // the lane that holds it gives it to both halves where both stand
                "v_readlane_b32" => return (a.all[b], false),
                _ => {}
            }
            if alike_nowhere(inst) {
                return (false, false);
            }
            let ops = operands();
            (ops && guard(), ops)
        }
        // a load at an address alike in every lane reads one value
        Fields::Buffer { .. } | Fields::Image { .. } if !alike_nowhere(inst) => {
            (operands() && guard(), false)
        }
        _ => (false, false),
    }
}

/// Whether [`rule`] takes what `inst` writes as alike nowhere, whatever else is alike and
/// wherever the wave stands: the DPP and SDWA forms, `v_mbcnt`, `v_cmpx`, the lane operations
/// but the first-lane and lane reads, a VALU that names EXEC as a source (a lane mask read lane
/// by lane), and the memory instructions but buffer and image loads (LDS loads, stores and
/// atomics). [`Alike::makers`] neither marks nor follows such a value.
fn alike_nowhere(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Sop { .. } | Fields::Smem { .. } => false,
        Fields::Valu(v) => {
            let reads_exec = v.src.iter().any(
                |o| matches!(*o, Operand::Scalar { code, .. } if code == EXEC || code == EXEC + 1),
            );
            !matches!(name, "v_readfirstlane_b32" | "v_readlane_b32")
                && (v.dpp.is_some()
                    || v.sdwa.is_some()
                    || name.starts_with("v_mbcnt")
                    || name.starts_with("v_cmpx")
                    || name.contains("lane")
                    || reads_exec)
        }
        Fields::Buffer { .. } => !name.starts_with("buffer_load_"),
        Fields::Image { .. } => !["image_load", "image_sample", "image_gather"]
            .iter()
            .any(|k| name.starts_with(k)),
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure;

    // Synthetic GFX10 words (SOP1, SOP2, SOPC, SOPP, VOP1, VOPC). Scalar operand codes: s0-s105,
    // vcc 106, exec 126, the integers 0-64 from 128; a VGPR as a VALU source from 256.
    const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | op << 8 | ssrc0
    }
    const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
    }
    const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0xBF00_0000 | op << 16 | ssrc1 << 8 | ssrc0
    }
    /// A branch from `at` to `to` (byte offsets).
    const fn sopp_branch(op: u32, at: u32, to: u32) -> u32 {
        0xBF80_0000 | op << 16 | ((to - at - 4) / 4)
    }
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | vdst << 17 | op << 9 | src0
    }
    const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
        0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
    }
    const VCC: u32 = 106;
    const EXEC_LO: u32 = 126;
    /// src0 of a VOP1 word followed by a DPP word.
    const DPP: u32 = 0xFA;
    const fn int(n: u32) -> u32 {
        128 + n
    }
    const fn v(n: u32) -> u32 {
        256 + n
    }
    const S_MOV_B32: u32 = 0x03;
    const S_BCNT1_I32_B64: u32 = 0x10;
    const S_AND_SAVEEXEC_B64: u32 = 0x24;
    const S_AND_B64: u32 = 0x0f;
    const S_OR_B64: u32 = 0x11;
    const S_CMP_EQ_U32: u32 = 0x06;
    const S_ENDPGM: u32 = 0xBF81_0000;
    const S_CBRANCH_SCC1: u32 = 0x05;
    const S_CBRANCH_EXECZ: u32 = 0x08;
    const V_MOV_B32: u32 = 0x01;
    const V_READFIRSTLANE_B32: u32 = 0x02;
    const V_CMP_EQ_U32: u32 = 0xc2;
    const V_CMP_GT_U32: u32 = 0xc4;

    /// `words` (checked to decode as `listing`) as a wave64 program, structured and analysed.
    fn analysed(
        words: &[u32],
        listing: &[&str],
        own: impl Fn(&Program) -> Vec<Value>,
    ) -> (Program, Structured, Alike) {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let text: Vec<String> = crate::gfx10::decode(&code)
            .unwrap()
            .iter()
            .map(|i| i.text(true))
            .collect();
        assert_eq!(text, listing);
        let p = crate::ir::build(&code, true, 8).unwrap();
        let st = structure::structure(&p).unwrap();
        let a = find(&p, &st, &own(&p)).unwrap();
        (p, st, a)
    }

    fn block_at(p: &Program, offset: usize) -> usize {
        p.blocks.iter().position(|b| b.offset == offset).unwrap()
    }

    /// The value the instruction at `offset` writes to `reg`.
    fn written(p: &Program, offset: usize, reg: Reg) -> Value {
        p.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| i.machine.offset == offset)
            .and_then(|i| i.write(reg))
            .unwrap()
    }

    /// A counted loop the title's compiler enters in its middle: it comes round by two ways, and
    /// a branch in its body parts the lanes, which are together again before either. The count
    /// is the wave's. Where the lanes come round by the way each takes for itself, what the two
    /// ways bring is not.
    #[test]
    fn a_count_is_the_waves_where_the_lanes_meet_before_the_loop_comes_round() {
        const S_ADD_I32: u32 = 0x02;
        const S_BRANCH: u32 = 0x02;
        const S_CBRANCH_SCC0: u32 = 0x04;
        const ROUND: u32 = 0x10;
        // (at 0x14: a test of the count, or each lane's own)
        let program = |test: u32, branch: u32| {
            [
                sop1(S_MOV_B32, 4, int(0)),
                sopc(S_CMP_EQ_U32, 5, int(0)),
                sopp_branch(S_CBRANCH_SCC1, 0x08, 0x20),
                sopp_branch(S_BRANCH, 0x0c, 0x1c),
                sop2(S_ADD_I32, 4, 4, int(1)),
                test,
                sopp_branch(branch, 0x18, 0x20),
                sop1(S_MOV_B32, 6, int(1)),
                vopc(V_CMP_GT_U32, int(4), 0),
                sop1(S_AND_SAVEEXEC_B64, 0, VCC),
                sopp_branch(S_CBRANCH_EXECZ, 0x28, 0x30),
                vop1(V_MOV_B32, 1, 6),
                sop2(S_OR_B64, EXEC_LO, EXEC_LO, 0),
                sopc(S_CMP_EQ_U32, 4, int(3)),
                // (back to 0x10)
                0xBF80_0000 | S_CBRANCH_SCC0 << 16 | (0x1_0000 - (0x38 + 4 - ROUND) / 4),
                S_ENDPGM,
            ]
        };
        let listing = |test: &'static str, branch: &'static str| {
            [
                "s_mov_b32 s4, 0",
                "s_cmp_eq_u32 s5, 0",
                "s_cbranch_scc1 label_0020",
                "s_branch label_001C",
                "s_add_i32 s4, s4, 1",
                test,
                branch,
                "s_mov_b32 s6, 1",
                "v_cmp_gt_u32 vcc, 4, v0",
                "s_and_saveexec_b64 s[0:1], vcc",
                "s_cbranch_execz label_0030",
                "v_mov_b32 v1, s6",
                "s_or_b64 exec, exec, s[0:1]",
                "s_cmp_eq_u32 s4, 3",
                "s_cbranch_scc0 label_0010",
                "s_endpgm",
            ]
        };
        let (p, st, a) = analysed(
            &program(sopc(S_CMP_EQ_U32, 4, int(1)), S_CBRANCH_SCC1),
            &listing("s_cmp_eq_u32 s4, 1", "s_cbranch_scc1 label_0020"),
            |_| Vec::new(),
        );
        // (the shape the test is about: two ways round, and a branch in the body that parts)
        let body = block_at(&p, 0x20);
        assert!(a.loops.iter().any(|l| l.blocks[body] && p.blocks[l.header].preds.iter().filter(|&&q| l.blocks[q]).count() == 2));
        assert!(!a.together[body]);
        for (b, block) in p.blocks.iter().enumerate() {
            for inst in block.insts.iter().filter(|i| i.machine.offset == ROUND as usize) {
                assert!(a.holds(inst.write(Reg::S(4)).unwrap(), b), "the count of block {b}");
            }
        }
        assert!(a.stale(&p, &st).is_empty());

        // each lane its own way round: s6 is written on one of them alone
        let (p, _, a) = analysed(
            &program(sop1(S_AND_SAVEEXEC_B64, 2, VCC), S_CBRANCH_EXECZ),
            &listing("s_and_saveexec_b64 s[2:3], vcc", "s_cbranch_execz label_0020"),
            |_| Vec::new(),
        );
        let reads = |b: usize| p.blocks[b].insts.iter().find(|i| i.machine.offset == 0x2c).map(|i| (i.read(Reg::S(6)).unwrap(), b));
        let read: Vec<(Value, usize)> = (0..p.blocks.len()).filter_map(reads).collect();
        assert!(!read.is_empty() && read.iter().any(|&(v, b)| !a.holds(v, b)), "{read:?}");
    }

    /// A first-lane read behind a branch on a lane mask makes the scalar that a later branch
    /// (around a block where the halves must meet) goes by: the halves cannot vote on that
    /// scalar branch, so the lane-mask branch around the read is the one to take by the whole
    /// wave. Where every lane runs the read, the scalar branch is the wave's already.
    #[test]
    fn branches_around_widen_the_lane_branch_around_a_scalar_branch_maker() {
        let behind = [
            sop1(S_MOV_B32, 4, int(0)),
            vopc(V_CMP_GT_U32, int(4), 0),
            sop1(S_AND_SAVEEXEC_B64, 0, VCC),
            sopp_branch(S_CBRANCH_EXECZ, 0x0c, 0x14),
            vop1(V_READFIRSTLANE_B32, 4, v(0)),
            sop2(S_OR_B64, EXEC_LO, EXEC_LO, 0),
            sopc(S_CMP_EQ_U32, 4, int(0)),
            sopp_branch(S_CBRANCH_SCC1, 0x1c, 0x24),
            vop1(V_MOV_B32, 1, int(0)),
            S_ENDPGM,
        ];
        let (p, st, a) = analysed(
            &behind,
            &[
                "s_mov_b32 s4, 0",
                "v_cmp_gt_u32 vcc, 4, v0",
                "s_and_saveexec_b64 s[0:1], vcc",
                "s_cbranch_execz label_0014",
                "v_readfirstlane_b32 s4, v0",
                "s_or_b64 exec, exec, s[0:1]",
                "s_cmp_eq_u32 s4, 0",
                "s_cbranch_scc1 label_0024",
                "v_mov_b32 v1, 0",
                "s_endpgm",
            ],
            |_| Vec::new(),
        );
        let (lanes, read, scalar, need) = (
            block_at(&p, 0),
            block_at(&p, 0x10),
            block_at(&p, 0x14),
            block_at(&p, 0x20),
        );
        // (the shape the test is about: a lane-mask branch around the read, and a branch on a
        // scalar the lanes do not hold alike around the block of `needs`)
        assert!(st.wave_any[lanes].is_some() && !a.together[lanes] && !a.all[read]);
        assert!(st.wave_any[scalar].is_none() && !a.together[scalar]);
        assert!(!a.holds(written(&p, 0x10, Reg::S(4)), read));
        assert_eq!(a.branches_around(&p, &st, &[need]), Some(vec![lanes]));

        let together = [
            vop1(V_READFIRSTLANE_B32, 4, v(0)),
            vopc(V_CMP_GT_U32, int(4), 0),
            sop1(S_AND_SAVEEXEC_B64, 0, VCC),
            sopp_branch(S_CBRANCH_EXECZ, 0x0c, 0x14),
            vop1(V_MOV_B32, 2, int(1)),
            sop2(S_OR_B64, EXEC_LO, EXEC_LO, 0),
            sopc(S_CMP_EQ_U32, 4, int(0)),
            sopp_branch(S_CBRANCH_SCC1, 0x1c, 0x24),
            vop1(V_MOV_B32, 1, int(0)),
            S_ENDPGM,
        ];
        let (p, st, a) = analysed(
            &together,
            &[
                "v_readfirstlane_b32 s4, v0",
                "v_cmp_gt_u32 vcc, 4, v0",
                "s_and_saveexec_b64 s[0:1], vcc",
                "s_cbranch_execz label_0014",
                "v_mov_b32 v2, 1",
                "s_or_b64 exec, exec, s[0:1]",
                "s_cmp_eq_u32 s4, 0",
                "s_cbranch_scc1 label_0024",
                "v_mov_b32 v1, 0",
                "s_endpgm",
            ],
            |_| Vec::new(),
        );
        assert!(a.together[block_at(&p, 0x14)]);
        assert_eq!(
            a.branches_around(&p, &st, &[block_at(&p, 0x20)]),
            Some(vec![])
        );
    }

    /// The other values [`rule`] takes as alike only where every lane stands: a ballot (at the
    /// writer of the mask it counts) and the SCC of a mask operation; a first-lane read
    /// followed through a plain VALU operation of it, but not through a DPP one, which (as a
    /// lane's own first-lane read) is alike nowhere and marks nothing.
    #[test]
    fn makers_are_where_rule_needs_the_wave_together() {
        let words = [
            vopc(V_CMP_GT_U32, int(4), 0),
            sop1(S_AND_SAVEEXEC_B64, 0, VCC),
            sopp_branch(S_CBRANCH_EXECZ, 0x08, 0x28),
            vopc(V_CMP_EQ_U32, int(0), 1),
            sop1(S_BCNT1_I32_B64, 4, VCC),
            sop2(S_AND_B64, 6, VCC, EXEC_LO),
            vop1(V_READFIRSTLANE_B32, 5, v(0)),
            vop1(V_MOV_B32, 3, 5),
            // (DPP: row_shr:1 of v3, every row and bank)
            vop1(V_MOV_B32, 2, DPP),
            0xFF01_1103,
            sop2(S_OR_B64, EXEC_LO, EXEC_LO, 0),
            S_ENDPGM,
        ];
        let listing = [
            "v_cmp_gt_u32 vcc, 4, v0",
            "s_and_saveexec_b64 s[0:1], vcc",
            "s_cbranch_execz label_0028",
            "v_cmp_eq_u32 vcc, 0, v1",
            "s_bcnt1_i32_b64 s4, vcc",
            "s_and_b64 s[6:7], vcc, exec",
            "v_readfirstlane_b32 s5, v0",
            "v_mov_b32 v3, s5",
            "v_mov_b32 v2, v3 row_shr:1",
            "s_or_b64 exec, exec, s[0:1]",
            "s_endpgm",
        ];
        let makers = |p: &Program, st: &Structured, a: &Alike, v: Value| -> Vec<usize> {
            let mut made = vec![false; p.blocks.len()];
            a.makers(p, st, v, &mut made, &mut HashSet::new());
            (0..made.len()).filter(|&b| made[b]).collect()
        };
        let (p, st, a) = analysed(&words, &listing, |_| Vec::new());
        let inside = block_at(&p, 0x0c);
        assert!(!a.all[inside]);
        let count = written(&p, 0x10, Reg::S(4));
        let scc = written(&p, 0x14, Reg::Scc);
        let first = written(&p, 0x18, Reg::S(5));
        let copy = written(&p, 0x1c, Reg::V(3));
        for v in [count, scc, first, copy] {
            assert!(!a.holds(v, inside));
            assert_eq!(makers(&p, &st, &a, v), vec![inside]);
        }
        let shifted = written(&p, 0x20, Reg::V(2));
        assert!(!a.holds(shifted, inside));
        assert_eq!(makers(&p, &st, &a, shifted), Vec::<usize>::new());
        let (p, st, a) = analysed(&words, &listing, |p| vec![written(p, 0x18, Reg::S(5))]);
        assert_eq!(
            makers(&p, &st, &a, written(&p, 0x18, Reg::S(5))),
            Vec::<usize>::new()
        );
    }
}
