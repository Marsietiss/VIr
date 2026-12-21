//! `LARP_CUT2_D4FX=1` (shader-cut2, pixel program d4f7cbbbf181e452 only; off by default).
//!
//! d4f7's record loop walks up to 128 records of 144 bytes; each of its 28 record reads takes
//! the address `umin(umax(o, o + b), 2147483584)`, `o = i * 144 + k` (`k` 0..140, `i` the record
//! number) and `b` the record base read once before the loop. The clamp is the translator's
//! guard against a wrapped or out-of-range address. This pass versions such a loop on ONE
//! compare made before it: when `b <= 2147483584 - max(o)` (`max(o)` = 127 * 144 + 140 = 18428
//! in d4f7), no `o + b` wraps and none passes the clamp, so `umax(o, o + b)` is `o + b` and the
//! `umin` gives it back unchanged: the clone reads `(i * 144 + b) + k`, one add per read, with no
//! `umax`/`umin` and the base made once per record. Otherwise the original loop runs, as it was.
//!
//! Why `max(o)` holds: the loop's only exit is `or(.., (n + 1) uge 128)` on its counter `n`
//! (0 on entry, +1 on every back edge, the exit tested on every way back), so a header
//! value is at most 127; the record number is a phi of the same shape (0, +1 on every back
//! edge), so equal to it. Every read is the same read at the same address in both forms: the
//! bits are the same. Off, nothing here runs and nothing in the key changes.

use std::collections::{HashMap, HashSet};

use super::{Bin, Inst, Module, Op, Term, V, map_operands, pred};

// `LARP_PICK_SEEN` (diagnostic): run and keyed from here, so that no file of the translator's
// digest changes and every kept translation stays.
#[path = "pick_store.rs"]
mod pick_store;

/// The one program this pass is for.
pub(crate) const HASH: u64 = 0xd4f7_cbbb_f181_e452;

const UMAX: u64 = 39;
const UMIN: u64 = 40;

/// Forms: 0 off, 1 on; tests only: 2 the planted wrong form (one read of the fast clone 4
/// bytes off), 3 on with the guard never taken (the slow loop always).
pub(crate) const ON: u8 = 1;
pub(crate) const PLANT: u8 = 2;
pub(crate) const SLOW: u8 = 3;

#[cfg(test)]
thread_local! {
    /// For tests on this thread: the form, whatever the environment says.
    pub(crate) static TEST: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

fn form() -> u8 {
    #[cfg(test)]
    if let Some(f) = TEST.get() {
        return f;
    }
    static F: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *F.get_or_init(|| u8::from(std::env::var("LARP_CUT2_D4FX").is_ok_and(|v| v.trim() == "1")))
}

/// The form for the program of hash `h` (0: the pass does not run).
pub(crate) fn form_for(h: u64) -> u8 {
    if h == HASH { form() } else { 0 }
}

/// The translation key: changed only for this program with the switch on (the form and this
/// file's code); `d` as it was otherwise.
pub(crate) fn keyed(h: u64, d: [u8; 32]) -> [u8; 32] {
    let d = pick_store::keyed(h, d);
    let f = form_for(h);
    if f == 0 {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(format!("LARP_CUT2_D4FX:{f}").as_bytes());
    k.update(crate::key_text(include_str!("cut2_d4fx.rs")).as_bytes());
    *k.finalize().as_bytes()
}

/// `LARP_CUT2_D4FX_SAY`: each refused loop and why, on stderr (offline dumps).
fn say(what: &str, h: usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("LARP_CUT2_D4FX_SAY").is_some()) {
        eprintln!("cut2_d4fx: loop at block {h}: {what}");
    }
}

/// A read address `umin(umax(o, o + b), C)` of a loop: the `umin`, the `mul` of `o` (none:
/// `o` is a constant) and `o`'s constant part.
struct Clamp {
    umin: u32,
    mul: Option<u32>,
    k: u64,
}

struct Plan {
    header: usize,
    pre: usize,
    body: Vec<usize>,
    /// Empty blocks on the exit edge (only a branch on), cloned with the loop.
    edges: Vec<usize>,
    base: V,
    bound: u64,
    clamps: Vec<Clamp>,
}

impl Module {
    /// Runs the pass for the current program, then `LARP_PICK_SEEN`'s; the loops versioned and
    /// the stores made.
    pub(super) fn cut2_d4fx(&mut self) -> usize {
        let f = form_for(crate::emit::by_hash::current_hash());
        let loops = if f == 0 { 0 } else { self.version_clamped_loops(f) };
        loops + self.pick_store()
    }

    fn loopv_dx_code(&self, f: u32, args: &[V], name: &str) -> Option<u64> {
        if self.funcs[f as usize].name != name {
            return None;
        }
        Some(self.int_k(*args.first()?)?.1)
    }

    /// Every loop of the pattern versioned in form `form` (any program; [`Module::cut2_d4fx`]
    /// gates it); the loops versioned.
    pub(crate) fn version_clamped_loops(&mut self, form: u8) -> usize {
        let (rpo, preds, idom) = self.analyze();
        let dominates = |a: usize, mut b: usize| loop {
            if b == a {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX || idom[b] == b {
                return false;
            }
            b = idom[b];
        };
        let headers: Vec<usize> = rpo.iter().copied().filter(|&h| preds[h].iter().any(|&p| dominates(h, p))).collect();
        let mut plans = Vec::new();
        let mut used: HashSet<usize> = HashSet::new();
        for h in headers {
            match self.loopv_plan(h, &preds, &dominates) {
                Ok(p) => {
                    if p.body.iter().any(|b| used.contains(b)) {
                        say("shares blocks with another versioned loop", h);
                        continue;
                    }
                    used.extend(p.body.iter().copied());
                    plans.push(p);
                }
                Err(why) => say(why, h),
            }
        }
        let n = plans.len();
        for p in plans {
            self.loopv_apply(p, form);
        }
        n
    }

    fn loopv_plan(&self, h: usize, preds: &[Vec<usize>], dominates: &dyn Fn(usize, usize) -> bool) -> Result<Plan, &'static str> {
        let latches: Vec<usize> = preds[h].iter().copied().filter(|&p| dominates(h, p)).collect();
        // the body: blocks reaching a latch without passing the header
        let mut body: HashSet<usize> = HashSet::from([h]);
        let mut work = latches.clone();
        while let Some(b) = work.pop() {
            if body.insert(b) {
                if !dominates(h, b) {
                    return Err("irreducible");
                }
                work.extend(preds[b].iter().copied());
            }
        }
        for &b in &body {
            if b != h && preds[b].iter().any(|&p| body.contains(&p) && dominates(b, p)) {
                return Err("holds an inner loop");
            }
        }
        let outside: Vec<usize> = preds[h].iter().copied().filter(|p| !body.contains(p)).collect();
        let [pre] = outside[..] else { return Err("not one way in") };
        if !matches!(self.blocks[pre].term, Some(Term::Br(t)) if t == h) {
            return Err("the way in branches");
        }
        let succs = |b: usize| super::successors(self.blocks[b].term);
        let exiting: Vec<usize> = body.iter().copied().filter(|&b| succs(b).iter().any(|s| !body.contains(s))).collect();
        let [t] = exiting[..] else { return Err("not one exiting block") };
        let Some(Term::CondBr(cond, exit, stay)) = self.blocks[t].term else { return Err("the exit is not a branch") };
        if body.contains(&exit) || !body.contains(&stay) {
            return Err("the exit is not the true side");
        }
        let edges: Vec<usize> = {
            let e = &self.blocks[exit];
            if e.phis.is_empty() && e.body.is_empty() && matches!(e.term, Some(Term::Br(_))) && preds[exit] == [t] { vec![exit] } else { vec![] }
        };
        // every way back passes the exit test right before
        let empty_to_h = |b: usize| {
            let blk = &self.blocks[b];
            blk.phis.is_empty() && blk.body.is_empty() && matches!(blk.term, Some(Term::Br(x)) if x == h) && preds[b] == [t]
        };
        if !(stay == h || (latches.contains(&stay) && empty_to_h(stay))) || !latches.iter().all(|&l| l == t || empty_to_h(l)) {
            return Err("a way back skips the exit test");
        }
        // a header phi counting from 0 by 1 on every back edge
        let counts = |phi: u32| -> Option<V> {
            let Op::Phi(inc) = &self.insts[phi as usize].op else { return None };
            let mut step = None;
            for &(v, from) in inc {
                if from == pre {
                    if self.int_k(v).map(|x| x.1) != Some(0) {
                        return None;
                    }
                } else {
                    let V::Inst(a) = v else { return None };
                    let one = match self.insts[a as usize].op {
                        Op::Bin(Bin::Add, x, c) | Op::Bin(Bin::Add, c, x) if x == V::Inst(phi) && self.int_k(c).map(|k| k.1) == Some(1) => true,
                        _ => false,
                    };
                    if !one || !self.block_of(v).is_some_and(|b| body.contains(&b)) || step.is_some_and(|s| s != v) {
                        return None;
                    }
                    step = Some(v);
                }
            }
            step
        };
        let mut tests = vec![cond];
        if let V::Inst(c) = cond
            && let Op::Bin(Bin::Or, a, b) = self.insts[c as usize].op
        {
            tests.extend([a, b]);
        }
        let mut most = None;
        for t in tests {
            let V::Inst(c) = t else { continue };
            let Op::Cmp(pred::IUGE, x, k) = self.insts[c as usize].op else { continue };
            let Some((32, k)) = self.int_k(k) else { continue };
            if self.blocks[h].phis.iter().any(|&p| counts(p) == Some(x)) {
                most = Some(k.max(1) - 1);
                break;
            }
        }
        let Some(most) = most else { return Err("no counter bounds the loop") };
        let ivs: HashSet<u32> = self.blocks[h].phis.iter().copied().filter(|&p| counts(p).is_some()).collect();
        // the clamped reads
        let mut defined: HashSet<u32> = HashSet::new();
        for &b in &body {
            defined.extend(self.blocks[b].phis.iter().chain(&self.blocks[b].body).copied());
        }
        let off = |mut v: V| -> Option<(Option<u32>, u64)> {
            let mut k = 0u64;
            for _ in 0..64 {
                if let Some((32, c)) = self.int_k(v) {
                    return Some((None, k + c));
                }
                let V::Inst(i) = v else { return None };
                match self.insts[i as usize].op {
                    Op::Bin(Bin::Mul, x, s) | Op::Bin(Bin::Mul, s, x) if matches!(x, V::Inst(p) if ivs.contains(&p)) => {
                        let (32, s) = self.int_k(s)? else { return None };
                        return (s * most + k < 1 << 31).then_some((Some(i), k)).filter(|_| s < 1 << 20);
                    }
                    Op::Bin(Bin::Add, x, c) | Op::Bin(Bin::Add, c, x) if matches!(self.int_k(c), Some((32, _))) => {
                        k += self.int_k(c)?.1;
                        if k >= 1 << 20 {
                            return None;
                        }
                        v = x;
                    }
                    _ => return None,
                }
            }
            None
        };
        let mut found: HashMap<V, Vec<(Clamp, u64)>> = HashMap::new();
        let mut order: Vec<V> = Vec::new();
        let mut blocks: Vec<usize> = body.iter().copied().collect();
        blocks.sort_unstable();
        for &b in &blocks {
            for &i in &self.blocks[b].body {
                let Op::Call(f, args) = &self.insts[i as usize].op else { continue };
                if self.loopv_dx_code(*f, args, "dx.op.binary.i32") != Some(UMIN) || args.len() != 3 {
                    continue;
                }
                let (V::Inst(m), Some((32, c))) = (args[1], self.int_k(args[2])) else { continue };
                let Op::Call(g, margs) = &self.insts[m as usize].op else { continue };
                if self.loopv_dx_code(*g, margs, "dx.op.binary.i32") != Some(UMAX) || margs.len() != 3 {
                    continue;
                }
                let (o, s) = (margs[1], margs[2]);
                let V::Inst(si) = s else { continue };
                let base = match self.insts[si as usize].op {
                    Op::Bin(Bin::Add, x, y) if x == o => y,
                    Op::Bin(Bin::Add, y, x) if x == o => y,
                    _ => continue,
                };
                if matches!(base, V::Inst(bi) if defined.contains(&bi)) || !matches!(base, V::Inst(_)) {
                    continue;
                }
                let Some((mul, k)) = off(o) else { continue };
                let top = match mul {
                    Some(mi) => {
                        let Op::Bin(Bin::Mul, x, y) = self.insts[mi as usize].op else { unreachable!() };
                        let s = self.int_k(x).or(self.int_k(y)).map_or(0, |s| s.1);
                        s * most + k
                    }
                    None => k,
                };
                if top > c {
                    continue;
                }
                if !found.contains_key(&base) {
                    order.push(base);
                }
                found.entry(base).or_default().push((Clamp { umin: i, mul, k }, c - top));
            }
        }
        let Some(&base) = order.iter().max_by_key(|b| found[b].len()) else { return Err("no clamped read") };
        let group = found.remove(&base).unwrap();
        if group.len() < 4 {
            return Err("fewer than 4 clamped reads");
        }
        // nothing outside reads the loop's values but the exits' joins, from the loop
        let inside = |b: usize| body.contains(&b) || edges.contains(&b);
        for (b, blk) in self.blocks.iter().enumerate() {
            if inside(b) {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                let mut bad = false;
                match &self.insts[i as usize].op {
                    Op::Phi(inc) => {
                        for &(v, from) in inc {
                            bad |= matches!(v, V::Inst(x) if defined.contains(&x)) && !inside(from);
                        }
                    }
                    op => super::for_each_operand(op, |v| bad |= matches!(v, V::Inst(x) if defined.contains(&x))),
                }
                if bad {
                    return Err("a value of the loop is read outside it");
                }
            }
            if let Some(Term::CondBr(V::Inst(x), _, _)) = blk.term
                && defined.contains(&x)
            {
                return Err("a branch outside reads the loop");
            }
        }
        if self.mds.iter().any(|m| matches!(m, super::MdDef::Value(_, V::Inst(x)) if defined.contains(x))) {
            return Err("metadata names a value of the loop");
        }
        let bound = group.iter().map(|g| g.1).min().unwrap();
        Ok(Plan { header: h, pre, body: blocks, edges, base, bound, clamps: group.into_iter().map(|g| g.0).collect() })
    }

    /// Instruction `op` (of type `ty`) placed at `at` in `block`'s body.
    fn loopv_insert(&mut self, block: usize, at: usize, ty: super::Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        self.blocks[block].body.insert(at, i);
        V::Inst(i)
    }

    fn loopv_apply(&mut self, p: Plan, form: u8) {
        let h = p.header;
        let in_body: HashSet<usize> = p.body.iter().chain(&p.edges).copied().collect();
        // the guard
        let g = self.new_block();
        self.blocks[p.pre].term = Some(Term::Br(g));
        let ok = if form == SLOW {
            let zero = self.i32(0);
            self.cmp(g, pred::IULT, p.base, zero)
        } else {
            let bound = self.i32(p.bound as u32);
            self.cmp(g, pred::IULE, p.base, bound)
        };
        // the clone
        let mut bmap: HashMap<usize, usize> = HashMap::new();
        for &b in p.body.iter().chain(&p.edges) {
            bmap.insert(b, self.new_block());
        }
        let mut imap: HashMap<u32, u32> = HashMap::new();
        for &b in &p.body {
            let nb = bmap[&b];
            let (phis, body) = (self.blocks[b].phis.clone(), self.blocks[b].body.clone());
            for (list, is_phi) in [(phis, true), (body, false)] {
                for i in list {
                    let n = self.insts.len() as u32;
                    let inst = self.insts[i as usize].clone();
                    self.insts.push(inst);
                    if is_phi {
                        self.blocks[nb].phis.push(n);
                    } else {
                        self.blocks[nb].body.push(n);
                    }
                    imap.insert(i, n);
                }
            }
        }
        let new_ids: Vec<u32> = imap.values().copied().collect();
        for n in new_ids {
            let op = &mut self.insts[n as usize].op;
            map_operands(op, |v| {
                if let V::Inst(x) = v
                    && let Some(&y) = imap.get(x)
                {
                    *v = V::Inst(y);
                }
            });
            if let Op::Phi(inc) = op {
                for e in inc.iter_mut() {
                    e.1 = if e.1 == p.pre { g } else { bmap.get(&e.1).copied().unwrap_or(e.1) };
                }
            }
        }
        for &b in p.body.iter().chain(&p.edges) {
            let remap = |t: usize| bmap.get(&t).copied().unwrap_or(t);
            let v = |x: V| match x {
                V::Inst(i) => imap.get(&i).map_or(x, |&j| V::Inst(j)),
                _ => x,
            };
            let term = match self.blocks[b].term {
                Some(Term::Br(t)) => Term::Br(remap(t)),
                Some(Term::CondBr(c, t, f)) => Term::CondBr(v(c), remap(t), remap(f)),
                Some(Term::Ret) => Term::Ret,
                None => panic!("an open block in a loop"),
            };
            self.blocks[bmap[&b]].term = Some(term);
        }
        // the original loop's way in is now the guard
        for &i in &self.blocks[h].phis.clone() {
            if let Op::Phi(inc) = &mut self.insts[i as usize].op {
                for e in inc.iter_mut().filter(|e| e.1 == p.pre) {
                    e.1 = g;
                }
            }
        }
        self.blocks[g].term = Some(Term::CondBr(ok, bmap[&h], h));
        // the exits' joins take the clone's values from the clone's blocks
        for b in 0..self.blocks.len() {
            if in_body.contains(&b) || bmap.values().any(|&x| x == b) {
                continue;
            }
            for &i in &self.blocks[b].phis.clone() {
                if let Op::Phi(inc) = &mut self.insts[i as usize].op {
                    let more: Vec<(V, usize)> = inc
                        .iter()
                        .filter(|e| in_body.contains(&e.1))
                        .map(|&(v, from)| {
                            let v = match v {
                                V::Inst(x) => imap.get(&x).map_or(v, |&y| V::Inst(y)),
                                _ => v,
                            };
                            (v, bmap[&from])
                        })
                        .collect();
                    inc.extend(more);
                }
            }
        }
        let strict: Vec<u32> = self.kept_strict.iter().filter_map(|i| imap.get(i).copied()).collect();
        self.kept_strict.extend(strict);
        // the clone's reads: (i * S + b) + k, no clamp
        let i32t = self.int(32);
        let mut bases: HashMap<Option<u32>, V> = HashMap::new();
        let mut swap: HashMap<u32, V> = HashMap::new();
        for (n, c) in p.clamps.iter().enumerate() {
            let base = match c.mul {
                None => p.base,
                Some(m) => {
                    let m2 = imap[&m];
                    match bases.get(&Some(m)) {
                        Some(&v) => v,
                        None => {
                            let blk = self.block_of(V::Inst(m2)).expect("the mul is placed");
                            let at = self.blocks[blk].body.iter().position(|&x| x == m2).unwrap() + 1;
                            let v = self.loopv_insert(blk, at, i32t, Op::Bin(Bin::Add, V::Inst(m2), p.base));
                            bases.insert(Some(m), v);
                            v
                        }
                    }
                }
            };
            let k = c.k + u64::from(form == PLANT && n == 0) * 4;
            let u2 = imap[&c.umin];
            let addr = if k == 0 {
                base
            } else {
                let kv = self.i32(k as u32);
                let blk = self.block_of(V::Inst(u2)).expect("the read is placed");
                let at = self.blocks[blk].body.iter().position(|&x| x == u2).unwrap();
                self.loopv_insert(blk, at, i32t, Op::Bin(Bin::Add, base, kv))
            };
            swap.insert(u2, addr);
        }
        for inst in &mut self.insts {
            map_operands(&mut inst.op, |v| {
                if let V::Inst(x) = v
                    && let Some(&y) = swap.get(x)
                {
                    *v = y;
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn cut2_d4fx_is_off_by_default_and_only_for_its_hash() {
        super::TEST.set(Some(0));
        let d = [3u8; 32];
        assert_eq!(super::form_for(super::HASH), 0);
        assert_eq!(super::keyed(super::HASH, d), d);
        super::TEST.set(Some(1));
        assert_eq!(super::form_for(super::HASH ^ 1), 0);
        assert_eq!(super::keyed(super::HASH ^ 1, d), d);
        assert_ne!(super::keyed(super::HASH, d), d);
        super::TEST.set(None);
    }
}
