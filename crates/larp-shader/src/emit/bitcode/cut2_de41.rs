//! `LARP_CUT2_DE41` (shader-cut2, pixel program de41d84ca748cc29 only; off by default).
//!
//! The program is a two-layer parallax march: 2 x 16 unrolled steps, each a `sampleGrad`
//! whose result decides (compare, branch) whether the next step runs. The card issues a
//! step's read only once the previous step's branch is resolved, so the 32 reads are one
//! serial latency chain. This pass issues step k's `sampleGrad` in the block of step k-1
//! (one round), round after round while a read stays at most `rounds` blocks (dominator
//! depth) above the block that uses it: up to `rounds + 1` reads of a march in flight. The
//! limit is on that distance, not on the rounds run, so a second `optimise` of the same
//! module (`shader.rs`, after `drop_mul_guards`) moves nothing more.
//!
//! It is `bitcode/latency.rs` `load_spec` cut down to the march: only `sampleGrad` (explicit
//! gradients: no implicit derivative, so helper lanes and quads are untouched), only out of
//! a block whose single predecessor is its immediate dominator and ends in a conditional
//! branch (never a loop header), only a read-only heap view and heap sampler that a block
//! dominating the new place already reads, no write of the program in between, and the
//! address made again from pure instructions only (the same operations on the same values:
//! the same coordinates, the same bits). The moved read is the same read; on a lane that
//! leaves the march earlier its result is unused, and a read of a read-only view changes
//! nothing. So every output is bit-identical.
//!
//! CUT2-MARCH (in game, 18 Dec): distance 3 was SLOWER (0.64/0.74 -> 1.08 ms): a lane that
//! leaves the march at step k still reads steps k+1..k+3 (wasted texture traffic) and the
//! reads in flight hold registers. Two lighter forms: distance 1 (`16`: one read ahead) and
//! pairs (`17`: steps 1, 3, 5, ... read together with the step before, so two reads share one
//! wait and a lane reads at most one step it does not need, half the time).

use std::collections::HashMap;

use super::opt::Effect;
use super::{Inst, Module, Op, Term, V};

/// The one program this pass is for.
pub(crate) const HASH: u64 = 0xde41_d84c_a748_cc29;

/// The pairs form (value `17`): odd steps read in the block of the step before, nothing further.
pub(crate) const PAIRS: u32 = 100;

/// The form for value `v` of `LARP_CUT2_DE41`: unset/`0`/other off; `1` distance 3; `2`..`15`
/// that distance; `16` distance 1; `17` pairs ([`PAIRS`]).
pub(crate) fn parse_rounds(v: Option<&str>) -> u32 {
    match v.map(str::trim).and_then(|s| s.parse::<u32>().ok()) {
        Some(1) => 3,
        Some(n @ 2..=15) => n,
        Some(16) => 1,
        Some(17) => PAIRS,
        _ => 0,
    }
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: the rounds, whatever the environment says.
    pub(crate) static TEST_ROUNDS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

fn env_rounds() -> u32 {
    #[cfg(test)]
    if let Some(r) = TEST_ROUNDS.get() {
        return r;
    }
    static R: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *R.get_or_init(|| parse_rounds(std::env::var("LARP_CUT2_DE41").ok().as_deref()))
}

/// Rounds for the program of hash `h` (0: the pass does not run).
pub(crate) fn rounds_for(h: u64) -> u32 {
    if h == HASH { env_rounds() } else { 0 }
}

/// The translation cache key: changed only for this program with the switch on (the rounds
/// and this file's code), `d` as it was otherwise.
pub(crate) fn keyed(h: u64, d: [u8; 32]) -> [u8; 32] {
    let r = rounds_for(h);
    if r == 0 {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(format!("LARP_CUT2_DE41:{r}").as_bytes());
    let text = crate::key_text(include_str!("cut2_de41.rs"));
    k.update(&(text.len() as u64).to_le_bytes());
    k.update(text.as_bytes());
    k.update(crate::key_text(include_str!("latency.rs")).as_bytes());
    *k.finalize().as_bytes()
}

impl Module {
    /// Runs the pass for the current program; the reads moved.
    pub(super) fn cut2_de41(&mut self) -> u32 {
        let rounds = rounds_for(crate::emit::by_hash::current_hash());
        if rounds == 0 {
            return 0;
        }
        let mut total = 0;
        for _ in 0..16 {
            let m = self.cut2_round(rounds);
            if m == 0 {
                break;
            }
            total += m;
        }
        total
    }

    fn cut2_is_sample_grad(&self, i: u32) -> bool {
        matches!(&self.insts[i as usize].op, Op::Call(f, _) if self.funcs[*f as usize].name.starts_with("dx.op.sampleGrad."))
    }

    /// One level: each march read into the block before it (`form`: the distance, or [`PAIRS`]).
    pub(super) fn cut2_round(&mut self, form: u32) -> u32 {
        let pairs = form == PAIRS;
        let distance = if pairs { 1 } else { form };
        if self.blocks.is_empty() {
            return 0;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let idom = tree.idom.clone();
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom.get(b).is_none_or(|&x| x == usize::MAX || x == b) {
                return false;
            }
            b = idom[b];
        };
        let regions = self.memory_regions(&tree, &effects);
        let exit_region = |m: &Module, b: usize| {
            m.blocks[b].body.iter().rev().find(|&&i| m.class(&effects, i) == Effect::Writes).map_or(regions[b], |&i| n + i as usize)
        };
        let views = self.lat_views_read();
        // dominator depth of each block (preorder: a block's idom comes first)
        let mut depth = vec![0u32; n];
        for &b in &tree.order {
            if b != 0 && idom[b] != usize::MAX && idom[b] != b {
                depth[b] = depth[idom[b]] + 1;
            }
        }
        // per read: the least depth of a block that takes a component of it
        let home = self.lat_homes();
        let mut used_at: HashMap<u32, u32> = HashMap::new();
        for (u, inst) in self.insts.iter().enumerate() {
            if let Op::Extract(V::Inst(r), _) = inst.op
                && let Some(&hb) = home.get(u)
                && hb != usize::MAX
            {
                let e = used_at.entry(r).or_insert(u32::MAX);
                *e = (*e).min(depth[hb]);
            }
        }
        // pairs: a block keeps its own read (used in it) and takes at most the next step's; a
        // block whose read went up takes none (so a second `optimise` moves nothing more)
        let own = |m: &Module, x: usize, ahead: bool| {
            m.blocks[x].body.iter().any(|&j| m.cut2_is_sample_grad(j) && used_at.get(&j).is_some_and(|&u| if ahead { u > depth[x] && u != u32::MAX } else { u == depth[x] }))
        };
        let (mut heads, mut vacated): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        let mut moves: Vec<(u32, usize)> = Vec::new();
        for &b in &tree.order {
            if b == 0 || idom[b] == usize::MAX {
                continue;
            }
            let d = idom[b];
            // a step block: entered only from the step before, which branches to it
            if tree.preds[b].as_slice() != [d] || !matches!(self.blocks[d].term, Some(Term::CondBr(..))) {
                continue;
            }
            for (pos, &i) in self.blocks[b].body.iter().enumerate() {
                if !self.cut2_is_sample_grad(i) {
                    continue;
                }
                // an unused read stays; a used one goes no further than `distance` above its use
                match used_at.get(&i) {
                    Some(&u) if u != u32::MAX && u <= depth[d] + distance => {}
                    _ => continue,
                }
                let Some((h, s)) = self.lat_read(i) else { continue };
                if !self.lat_heap_view(h, false) || s.is_some_and(|s| !self.lat_heap_view(s, true)) {
                    continue;
                }
                let proven = |v: V| (0..n).any(|x| views[x].contains(&v) && x != b && dominates(x, d));
                if !proven(h) || s.is_some_and(|s| !proven(s)) {
                    continue;
                }
                let before = self.blocks[b].body[..pos].iter().any(|&j| self.class(&effects, j) == Effect::Writes);
                if before || regions[b] != exit_region(self, d) {
                    continue;
                }
                if pairs {
                    if !own(self, d, false) || own(self, d, true) || heads.contains(&d) || vacated.contains(&d) {
                        continue;
                    }
                    heads.push(d);
                    vacated.push(b);
                }
                moves.push((i, d));
            }
        }
        let mut moved = 0;
        for (i, d) in moves {
            let home = self.lat_homes();
            let mut made: HashMap<u32, V> = HashMap::new();
            let mut list: Vec<Inst> = Vec::new();
            let base = self.insts.len() as u32;
            let ok = self.lat_copy(&effects, V::Inst(i), &|x: usize| dominates(x, d), &home, &HashMap::new(), &mut made, &mut list, base, true, false, false);
            let Some(V::Inst(new)) = ok else { continue };
            let first = self.insts.len();
            self.insts.extend(list);
            let ids: Vec<u32> = (first as u32..self.insts.len() as u32).collect();
            self.blocks[d].body.extend(&ids);
            for u in 0..first {
                super::opt::map_operands(&mut self.insts[u].op, |v| if v == V::Inst(i) { V::Inst(new) } else { v });
            }
            moved += 1;
        }
        moved
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut2_de41_parse_and_gate() {
        for v in [None, Some(""), Some("0"), Some("x"), Some("99"), Some("-1")] {
            assert_eq!(parse_rounds(v), 0, "{v:?}");
        }
        assert_eq!(parse_rounds(Some("1")), 3);
        assert_eq!(parse_rounds(Some(" 4 ")), 4);
        assert_eq!(parse_rounds(Some("16")), 1);
        assert_eq!(parse_rounds(Some("17")), PAIRS);
        assert_eq!(parse_rounds(Some("18")), 0);
        TEST_ROUNDS.set(Some(3));
        assert_eq!(rounds_for(HASH), 3);
        assert_eq!(rounds_for(HASH ^ 1), 0);
        assert_eq!(rounds_for(0x3b8e20bfbc47af72), 0);
        let d = [7u8; 32];
        assert_ne!(keyed(HASH, d), d, "the switched program's key must change");
        assert_eq!(keyed(HASH ^ 1, d), d, "another program's key changed");
        TEST_ROUNDS.set(Some(0));
        assert_eq!(rounds_for(HASH), 0);
        assert_eq!(keyed(HASH, d), d, "off: the key must be as it was");
        TEST_ROUNDS.set(None);
    }
}
