//! `LARP_CUT2_3B8E=1` (PRO2 shader-cut2, off by default): pixel program 3b8e20bfbc47af72 only.
//!
//! The program reads the same raw-buffer dword, and makes the same heap handle, in sibling
//! branches (about 100 reads and 42 handles): no copy dominates another, so the dominated
//! value numbering keeps them all. Here one copy is made once in the blocks' common
//! dominator `D` and the others read it.
//!
//! Exact, and nothing is speculated:
//! - only `dx.op.rawBufferLoad.*`, `dx.op.createHandleFromHeap` and `dx.op.annotateHandle`,
//!   whose arguments (after the replacements so far) are the same values; no address
//!   arithmetic is moved: every argument is already made in `D` or above it;
//! - only where every path from `D` reaches one of the copies (the CFG has no loop, else
//!   nothing is done), so a lane runs the read in `D` exactly when it ran it before;
//! - only in a program that writes no memory (no store, atomic, discard or barrier: only
//!   `storeOutput`), so a read gives the same value wherever it is made.
//!
//! `LARP_CUT2_3B8E=2` also takes the pure arithmetic (and pure `dx.op` calls) the copies are
//! made from, addresses included, under the same rules (never a sample, wave or quad
//! operation, phi or memory access other than a raw read).
//!
//! Measured 18 Dec (builds\shader-cut2\3b8e): level 1 finds no copy whose arguments are
//! already the same value (the address arithmetic is repeated per branch too). Level 2:
//! 15831 -> 15662 values, 361 -> 349 raw reads, 89 -> 85 handles; the oracle digests equal
//! the switch-off ones on every seed (planted store caught), but CUT_DUEL draws are ~2.5%
//! SLOWER (longer live ranges across the branches). Kept off.
//!
//! Its key: [`keyed`] adds the level and this file's text to the program's translation key
//! when it is on.

use std::sync::OnceLock;

use super::opt::{Effect, effect, map_operands};
use super::{FxHashMap, Module, Op, Term, V};

pub(crate) const HASH: u64 = 0x3b8e_20bf_bc47_af72;

#[cfg(test)]
thread_local! {
    static FORCE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Tests: the switch as if `LARP_CUT2_3B8E` were `level` on this thread (`None`: the variable).
#[cfg(test)]
pub(crate) fn force(level: Option<u8>) {
    FORCE.with(|c| c.set(level));
}

/// `LARP_CUT2_3B8E`: 0 off (unset or any other value), 1 reads and handles whose arguments are
/// ready in the dominator, 2 also the pure arithmetic they are made from (addresses included).
fn switch() -> u8 {
    #[cfg(test)]
    if let Some(v) = FORCE.with(|c| c.get()) {
        return v;
    }
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("LARP_CUT2_3B8E").ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    })
}

/// The hoist's level for program `h` (0: it does not run).
pub(crate) fn level(h: u64) -> u8 {
    if h == HASH { switch() } else { 0 }
}

/// Whether the hoist runs for program `h`.
pub(crate) fn on(h: u64) -> bool {
    level(h) != 0
}

/// The translation key of program `h`: `d` as it was unless the hoist runs for it.
pub(crate) fn keyed(h: u64, d: [u8; 32]) -> [u8; 32] {
    if !on(h) {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(format!("LARP_CUT2_3B8E={}", level(h)).as_bytes());
    k.update(include_str!("cut2_3b8e.rs").as_bytes());
    *k.finalize().as_bytes()
}

impl Module {
    /// Copies made once in their common dominator; returns how many copies now read another.
    /// `level` 1: reads and handles; 2: also pure arithmetic and pure calls (never a sample,
    /// a wave or quad operation, a phi or a memory access other than a raw read).
    pub(crate) fn cut2_3b8e_hoist(&mut self, level: u8) -> usize {
        if self.blocks.is_empty() {
            return 0;
        }
        let effects: Vec<Effect> = self.funcs.iter().map(effect).collect();
        // Memory written anywhere: nothing is done.
        for block in &self.blocks {
            for &i in block.phis.iter().chain(&block.body) {
                match &self.insts[i as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                        #[cfg(test)]
                        eprintln!("cut2_3b8e: memory store, nothing done");
                        return 0;
                    }
                    Op::Call(f, _)
                        if effects[*f as usize] == Effect::Writes
                            && !self.funcs[*f as usize].name.starts_with("dx.op.storeOutput.") =>
                    {
                        #[cfg(test)]
                        eprintln!("cut2_3b8e: writes by {}, nothing done", self.funcs[*f as usize].name);
                        return 0;
                    }
                    _ => {}
                }
            }
        }
        let kinds: Vec<bool> = self
            .funcs
            .iter()
            .zip(&effects)
            .map(|(f, e)| {
                f.name.starts_with("dx.op.rawBufferLoad.")
                    || f.name == "dx.op.createHandleFromHeap"
                    || f.name == "dx.op.annotateHandle"
                    || (level >= 2 && *e == Effect::Pure && f.name.starts_with("dx.op."))
            })
            .collect();
        let mut total = 0;
        for _ in 0..256 {
            let moved = self.cut2_3b8e_round(&kinds, level >= 2);
            if moved == 0 {
                break;
            }
            total += moved;
        }
        total
    }

    fn cut2_3b8e_round(&mut self, kinds: &[bool], arith: bool) -> usize {
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut number = vec![usize::MAX; n];
        for (k, &b) in tree.order.iter().enumerate() {
            number[b] = k;
        }
        let succs = |m: &Module, b: usize| -> Vec<usize> {
            match m.blocks[b].term {
                Some(Term::Br(t)) => vec![t],
                Some(Term::CondBr(_, t, f)) => vec![t, f],
                _ => vec![],
            }
        };
        // A loop: nothing is done (the anticipation below is for acyclic graphs).
        for &b in &tree.order {
            for s in succs(self, b) {
                if number[s] <= number[b] {
                    #[cfg(test)]
                    eprintln!("cut2_3b8e: a loop, nothing done");
                    return 0;
                }
            }
        }
        let mut home = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                home[i as usize] = b;
            }
        }
        let idom = &tree.idom;
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        let common = |mut a: usize, mut b: usize| {
            while a != b {
                while number[a] > number[b] {
                    a = idom[a];
                }
                while number[b] > number[a] {
                    b = idom[b];
                }
            }
            a
        };
        // Copies by (type, operation with its operands), in block order.
        let mut groups: FxHashMap<String, Vec<u32>> = FxHashMap::default();
        let mut keys = Vec::new();
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                let inst = &self.insts[i as usize];
                let take = match &inst.op {
                    Op::Call(f, _) => kinds[*f as usize],
                    Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => arith,
                    _ => false,
                };
                if take {
                    let key = format!("{:?}|{:?}", inst.ty, inst.op);
                    let list = groups.entry(key.clone()).or_default();
                    if list.is_empty() {
                        keys.push(key);
                    }
                    list.push(i);
                }
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut moved = 0;
        let (mut seen, mut unready, mut unmet) = (0, 0, 0);
        for key in keys {
            let list = &groups[&key];
            if list.len() < 2 {
                continue;
            }
            let blocks: Vec<usize> = list.iter().map(|&i| home[i as usize]).collect();
            let d = blocks.iter().copied().reduce(|a, b| common(a, b)).unwrap();
            // every argument made in `d` or above it
            let mut operands = Vec::new();
            map_operands(&mut self.insts[list[0] as usize].op.clone(), |v| {
                operands.push(v);
                v
            });
            let ready = operands.iter().all(|v| match *v {
                V::Inst(j) => home[j as usize] != usize::MAX && dominates(home[j as usize], d),
                _ => true,
            });
            seen += 1;
            if !ready {
                unready += 1;
                continue;
            }
            // every path from `d` meets a copy (acyclic: memoised walk)
            let mut memo = vec![None::<bool>; n];
            for &b in &blocks {
                memo[b] = Some(true);
            }
            if !meets(self, d, &mut memo, &succs) {
                unmet += 1;
                continue;
            }
            // the copy kept: the one in `d` if any, else the first, moved to the end of `d`
            let keep = match list.iter().position(|&i| home[i as usize] == d) {
                Some(k) => list[k],
                None => {
                    let i = list[0];
                    let b = home[i as usize];
                    self.blocks[b].body.retain(|&x| x != i);
                    self.blocks[d].body.push(i);
                    i
                }
            };
            #[cfg(test)]
            if std::env::var_os("CUT2_TRACE").is_some() {
                eprintln!("  merge d={d} keep={keep} list={list:?} blocks={blocks:?} {key}");
            }
            for &i in list {
                if i != keep {
                    repl[i as usize] = Some(V::Inst(keep));
                    moved += 1;
                }
            }
        }
        #[cfg(test)]
        eprintln!("cut2_3b8e round: {seen} groups of 2+, {unready} arguments not ready, {unmet} not on every path, {moved} copies merged");
        let _ = (seen, unready, unmet);
        if moved == 0 {
            return 0;
        }
        let resolve = |mut v: V| {
            while let V::Inst(i) = v {
                match repl[i as usize] {
                    Some(r) => v = r,
                    None => break,
                }
            }
            v
        };
        for b in 0..n {
            let ids: Vec<u32> = self.blocks[b].phis.iter().chain(&self.blocks[b].body).copied().collect();
            for i in ids {
                map_operands(&mut self.insts[i as usize].op, resolve);
            }
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                self.blocks[b].term = Some(Term::CondBr(resolve(c), t, f));
            }
            // the replaced copies are left unread for the dead pass
            let body = std::mem::take(&mut self.blocks[b].body);
            self.blocks[b].body = body.into_iter().filter(|&i| repl[i as usize].is_none()).collect();
        }
        moved
    }
}

/// Whether every path from `b` reaches a block marked `true` in `memo` (acyclic graph).
fn meets(m: &Module, b: usize, memo: &mut Vec<Option<bool>>, succs: &impl Fn(&Module, usize) -> Vec<usize>) -> bool {
    if let Some(v) = memo[b] {
        return v;
    }
    let next = succs(m, b);
    let mut all = !next.is_empty();
    for s in next {
        if !meets(m, s, memo, succs) {
            all = false;
            break;
        }
    }
    memo[b] = Some(all);
    all
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Module, Op, Term, V};

    /// entry -> (left | right) -> join; `reads` in each side: the same read of `addr`
    /// (made in the entry), a read whose address is made in its side, and, with `store`,
    /// a buffer store in the join.
    fn diamond(store: bool, one_side: bool) -> (Module, [usize; 4], Vec<V>) {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let f2 = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f2);
        let f3 = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f3);
        let raw = m.function("dx.op.rawBufferLoad.i32", f2, Some(Attr::ReadOnly), false);
        let input = m.function("dx.op.loadInput.i32", f2, Some(Attr::ReadNone), false);
        let out = m.function("dx.op.storeOutput.i32", f3, Some(Attr::NoUnwind), false);
        let writes = m.function("dx.op.bufferStore.i32", f2, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let [e, l, r, j] = [m.new_block(), m.new_block(), m.new_block(), m.new_block()];
        let (k0, k1, k4, k139) = (m.i32(0), m.i32(1), m.i32(4), m.i32(139));
        let x = m.call(e, input, vec![k0, k0]);
        let addr = m.bin(e, super::super::Bin::Add, x, k4);
        let c = m.cmp(e, super::super::pred::EQ, x, k1);
        m.terminate(e, Term::CondBr(c, l, if one_side { j } else { r }));
        let a = m.call(l, raw, vec![k139, addr]);
        let la = m.bin(l, super::super::Bin::Add, x, k1);
        let b = m.call(l, raw, vec![k139, la]);
        m.terminate(l, Term::Br(j));
        let c2 = m.call(r, raw, vec![k139, addr]);
        let ra = m.bin(r, super::super::Bin::Add, x, k1);
        let d2 = m.call(r, raw, vec![k139, ra]);
        m.terminate(r, Term::Br(j));
        let other = if one_side { e } else { r };
        let p = m.phi(j, i32t);
        m.set_phi(p, vec![(a, l), (if one_side { k0 } else { c2 }, other)]);
        let q = m.phi(j, i32t);
        m.set_phi(q, vec![(b, l), (if one_side { k0 } else { d2 }, other)]);
        m.call(j, out, vec![k0, p, q]);
        if store {
            m.call(j, writes, vec![k0, p]);
        }
        m.terminate(j, Term::Ret);
        (m, [e, l, r, j], vec![a, b, c2, d2, p, q])
    }

    fn phi_in(m: &Module, v: V) -> Vec<V> {
        let V::Inst(i) = v else { panic!() };
        let Op::Phi(inc) = &m.insts[i as usize].op else { panic!() };
        inc.iter().map(|x| x.0).collect()
    }

    #[test]
    fn cut2_3b8e_hoists_only_ready_reads_both_sides_take() {
        let (mut m, [e, l, r, _], v) = diamond(false, false);
        assert_eq!(m.cut2_3b8e_hoist(1), 1);
        // the read of `addr` (made in the entry) is made once, in the entry
        let kept = phi_in(&m, v[4]);
        assert_eq!(kept[0], kept[1]);
        assert!(kept[0] == v[0] || kept[0] == v[2]);
        for v in [v[0], v[2]] {
            let V::Inst(i) = v else { panic!() };
            assert_eq!(m.blocks[e].body.contains(&i), v == kept[0]);
            assert!(!m.blocks[l].body.contains(&i) && !m.blocks[r].body.contains(&i));
        }
        // the reads of side-made addresses stay where they were
        assert_eq!(phi_in(&m, v[5]), vec![v[1], v[3]]);
    }

    #[test]
    fn cut2_3b8e_level_two_also_takes_the_address_both_sides_make() {
        let (mut m, [e, l, r, _], v) = diamond(false, false);
        // the read of `addr`, then `x + 1`, then the read of it (one round later)
        assert_eq!(m.cut2_3b8e_hoist(2), 3);
        let kept = phi_in(&m, v[5]);
        assert_eq!(kept[0], kept[1]);
        let V::Inst(i) = kept[0] else { panic!() };
        assert!(m.blocks[e].body.contains(&i));
        assert!(m.blocks[l].body.is_empty() && m.blocks[r].body.is_empty());
        // the operand order in the entry stays a valid definition order
        let pos = |v: V| {
            let V::Inst(i) = v else { panic!() };
            m.blocks[e].body.iter().position(|&x| x == i).unwrap()
        };
        let Op::Call(_, args) = &m.insts[i as usize].op else { panic!() };
        assert!(pos(args[1]) < pos(kept[0]));
    }

    #[test]
    fn cut2_3b8e_leaves_one_sided_reads_and_writing_programs() {
        let (mut m, _, v) = diamond(false, true);
        assert_eq!(m.cut2_3b8e_hoist(1), 0, "one side only: a read would be speculated");
        assert_eq!(phi_in(&m, v[4])[0], v[0]);
        let (mut m, _, _) = diamond(true, false);
        assert_eq!(m.cut2_3b8e_hoist(1), 0, "a program that writes memory");
    }

    #[test]
    fn cut2_3b8e_switch_is_off_and_keyed_to_its_hash_only() {
        let d = [7u8; 32];
        super::force(Some(0));
        assert!(!super::on(super::HASH));
        assert_eq!(super::keyed(super::HASH, d), d);
        super::force(Some(1));
        assert!(super::on(super::HASH));
        assert!(!super::on(super::HASH ^ 1));
        let one = super::keyed(super::HASH, d);
        assert_ne!(one, d);
        super::force(Some(2));
        assert_ne!(super::keyed(super::HASH, d), one, "the level is in the key");
        assert_eq!(super::keyed(super::HASH ^ 1, d), d);
        assert_eq!(super::keyed(super::HASH ^ 1, d), d);
        super::force(None);
        if std::env::var_os("LARP_CUT2_3B8E").is_none() {
            assert!(!super::on(super::HASH), "off by default");
        }
    }
}
