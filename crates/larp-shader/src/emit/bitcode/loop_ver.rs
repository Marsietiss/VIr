//! `LARP_LOOP_VER` (shader-cut, off by default): a loop whose buffer addresses are clamped
//! is cloned with redundant clamps removed. One check before the loop
//! picks the copy.
//!
//! A console buffer read at `a + b` (byte offset `a` made in the loop, base `b` the same for
//! the whole loop) is translated as `UMin(UMax(a, a + b), C)`: the `UMax` gives back `a` when
//! `a + b` wrapped, the `UMin` keeps the read inside D3D12's 2^31-byte view. In d4f7cbbb's
//! per-pixel walk over up to 128 records of 144 bytes that is 29 such pairs per record
//! (with their adds, ~40% of the loop's integer work; the loop is 92% of the program).
//!
//! Exactness: the loop's index phis start at 0 and step by 1 at its one latch, its one exit
//! is that latch, and the exit is taken when `next >= K` (or `next > K`) for an index's
//! `next`: every pass runs with the index in `0..K`. Each clamped `a` is then bounded by
//! interval arithmetic over adds, multiplies and shifts by constants of that index (no
//! wrap below 2^31), `a <= A`. With `b <= C - A` (the check, `b` is loop-invariant):
//! `a + b <= C < 2^32`, so `a + b` does not wrap, `UMax(a, a + b) = a + b` and
//! `UMin(a + b, C) = a + b`. The copy taken under the check reads exactly the same addresses;
//! the other copy is the loop as it was. Only one copy runs per lane, from the same values.
//!
//! Indirect records (64ea0f34): the index loaded from memory has no trip-count bound.
//! Instead version just the address arithmetic at its point of use. Factor a = r + d
//! modulo 2^32, with r the actual runtime offset (even a wrapped multiply is fine).
//! For D = max d <= C, require r <= C-D and b <= (C-D)-r, unsigned. The first
//! test excludes underflow in the second on the fast edge. Hence r+d+b <= C and
//! both clamps are identities. On failure compute both original clamps modulo 2^32.
//! Only integer adds and min/max calls move. Both edges rejoin before any load or
//! lane operation, so early exits and lane convergence are unchanged.
//!
//! Whole-loop versioning refused: loops with wave, quad or derivative operations (implicit-derivative samples,
//! `calculateLOD`, `deriv*`) or barriers (a lane may take the other copy), loops with
//! another loop inside, more than one entry edge, latch or exit edge.

use std::collections::{HashMap, HashSet};

use super::opt::Effect;
use super::{Bin, Inst, Module, Op, Term, V, pred};

/// dx operation codes.
const UMAX: i64 = 39;
const UMIN: i64 = 40;
/// Implicit derivatives (sample, sampleBias, sampleCmp, calculateLOD, deriv*) and
/// barriers: their result or effect depends on the other lanes.
const LANE_CODES: &[i64] = &[60, 61, 64, 80, 81, 83, 84, 85, 86];

#[cfg(test)]
thread_local! {
    /// For tests on this thread: on for every program, whatever the environment says.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the pass runs for the program of hash `h`.
pub(crate) fn on_for(h: u64) -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static NAMES: std::sync::OnceLock<crate::emit::xcost::Names> = std::sync::OnceLock::new();
    NAMES
        .get_or_init(|| {
            crate::emit::xcost::Names::of(std::env::var("LARP_LOOP_VER").ok().as_deref())
        })
        .says(h, None)
}

/// The translation cache key: changed only for a program the switch names.
pub(crate) fn keyed(h: u64, d: [u8; 32]) -> [u8; 32] {
    if !on_for(h) {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_LOOP_VER:1");
    let text = crate::key_text(include_str!("loop_ver.rs"));
    k.update(&(text.len() as u64).to_le_bytes());
    k.update(text.as_bytes());
    *k.finalize().as_bytes()
}

/// `LARP_LOOP_VER_SAY`: each loop and what was done or why not, on stderr.
fn say(s: &str) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("LARP_LOOP_VER_SAY").is_some()) {
        eprintln!("loop_ver: {s}");
    }
}

/// A clamp `UMin(UMax(a, s), C)` with `s = a + b`.
struct Clamp {
    x: u32,
    s: V,
    b: V,
    c: u64,
    max_a: u64,
}

impl Module {
    /// Runs the pass for the current program; the loops given a clamp-free copy.
    pub(super) fn loop_ver(&mut self) -> u32 {
        if !on_for(crate::emit::by_hash::current_hash()) {
            return 0;
        }
        self.loop_ver_all()
    }

    pub(super) fn loop_ver_all(&mut self) -> u32 {
        let mut done = 0;
        let mut ver_made: HashSet<usize> = HashSet::new();
        // one loop a round: the tree and the loops change with each copy
        for _ in 0..16 {
            let tree = self.dominator_tree();
            let loops = self.natural_loops(&tree);
            let mut made = false;
            for (n, l) in loops.iter().enumerate() {
                let inner = loops
                    .iter()
                    .enumerate()
                    .any(|(m, o)| m != n && o.header != l.header && l.in_loop[o.header]);
                if inner {
                    continue;
                }
                let blocks: Vec<usize> = (0..self.blocks.len()).filter(|&b| l.in_loop[b]).collect();
                // a loop made by this pass is not done again
                if blocks.iter().any(|&b| ver_made.contains(&b)) {
                    continue;
                }
                match self.ver_one(l.header, &blocks, &tree.preds, &mut ver_made) {
                    Ok(k) => {
                        say(&format!(
                            "loop at block {}: {k} clamps gone on fast path",
                            l.header
                        ));
                        done += 1;
                        made = true;
                        break;
                    }
                    Err(why) => say(&format!("loop at block {}: {why}", l.header)),
                }
            }
            if !made {
                break;
            }
        }
        done
    }

    fn ver_record(&mut self, b: usize) -> Option<usize> {
        // Group by runtime offset, base and clamp limit in one straight-line block.
        let mut groups = HashMap::<(V, V, u64), Vec<(usize, u32, u64)>>::new();
        let body = &self.blocks[b].body;
        for (pos, &x) in body.iter().enumerate() {
            if self.dx_code(x) != Some(UMIN) {
                continue;
            }
            let Op::Call(_, args) = &self.insts[x as usize].op else {
                continue;
            };
            let [_, V::Inst(y), k] = args[..] else {
                continue;
            };
            let Some((32, c)) = self.int_k(k) else {
                continue;
            };
            if self.dx_code(y) != Some(UMAX) {
                continue;
            }
            let Op::Call(_, args) = &self.insts[y as usize].op else {
                continue;
            };
            let [_, a, V::Inst(sum)] = args[..] else {
                continue;
            };
            let Op::Bin(Bin::Add, l, r) = self.insts[sum as usize].op else {
                continue;
            };
            let base = if l == a {
                r
            } else if r == a {
                l
            } else {
                continue;
            };
            let mut root = a;
            let mut delta = 0;
            while let V::Inst(i) = root {
                let Op::Bin(Bin::Add, l, r) = self.insts[i as usize].op else {
                    break;
                };
                let Some((32, d)) = self.int_k(r) else { break };
                delta += d;
                root = l;
            }
            if delta <= c {
                groups
                    .entry((root, base, c))
                    .or_default()
                    .push((pos, x, delta));
            }
        }
        let Some(((root, base, c), g)) = groups
            .into_iter()
            .max_by_key(|(_, g)| (g.len(), std::cmp::Reverse(g[0].0)))
        else {
            return None;
        };
        // Require a substantial group of actual record reads. A fallback block
        // contains only clamps and must never be versioned again.
        let start = g[0].0;
        let reads = body[start..]
            .iter()
            .filter(|&&i| {
                if self.dx_code(i) != Some(139) {
                    return false;
                }
                let Op::Call(_, args) = &self.insts[i as usize].op else {
                    return false;
                };
                let Some(V::Inst(addr)) = args.get(2) else {
                    return false;
                };
                g.iter().any(|&(_, x, _)| x == *addr)
            })
            .count();
        say(&format!(
            "block {b}: {} same-record clamps, {reads} raw reads",
            g.len()
        ));
        if reads < 8 || g.len() < 8 {
            return None;
        }
        let room = c - g.iter().map(|t| t.2).max().unwrap();
        let ty = self.int(32);
        let limit = self.int_const(ty, room as i32 as i64);
        let slow = self.new_block();
        let join = self.new_block();
        let tail = self.blocks[b].body.split_off(start);
        self.blocks[join].term = self.blocks[b].term;
        for &succ in super::successors(self.blocks[join].term).iter() {
            for p in self.blocks[succ].phis.clone() {
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for (_, from) in inc {
                        if *from == b {
                            *from = join;
                        }
                    }
                }
            }
        }
        let fits = self.cmp(b, pred::IULE, root, limit);
        let left = self.bin(b, Bin::Sub, limit, root);
        let fits_base = self.cmp(b, pred::IULE, base, left);
        let ok = self.bin(b, Bin::And, fits, fits_base);
        self.blocks[b].term = Some(Term::CondBr(ok, join, slow));
        self.blocks[slow].term = Some(Term::Br(join));
        let sum = self.bin(b, Bin::Add, root, base);
        for &(_, x, d) in &g {
            let Op::Call(min, args) = self.insts[x as usize].op.clone() else {
                unreachable!()
            };
            let V::Inst(y) = args[1] else { unreachable!() };
            let Op::Call(max, hi) = self.insts[y as usize].op.clone() else {
                unreachable!()
            };
            let off = self.int_const(ty, d as i32 as i64);
            let fast = self.bin(b, Bin::Add, sum, off);
            let a = self.bin(slow, Bin::Add, root, off);
            let addr = self.bin(slow, Bin::Add, a, base);
            let upper = self.call(slow, V::Func(max), vec![hi[0], a, addr]);
            let fallback = self.call(slow, V::Func(min), vec![args[0], upper, args[2]]);
            self.insts[x as usize].op = Op::Phi(vec![(fast, b), (fallback, slow)]);
            self.blocks[join].phis.push(x);
        }
        self.blocks[join].body = tail
            .into_iter()
            .filter(|i| !matches!(self.insts[*i as usize].op, Op::Phi(_)))
            .collect();
        say(&format!(
            "block {b}: {} clamps gone on record fast path",
            g.len()
        ));
        Some(g.len())
    }

    fn ver_one(
        &mut self,
        header: usize,
        blocks: &[usize],
        preds: &[Vec<usize>],
        ver_made: &mut HashSet<usize>,
    ) -> Result<usize, String> {
        let in_l: HashSet<usize> = blocks.iter().copied().collect();
        let mut block_of: HashMap<u32, usize> = HashMap::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                block_of.insert(i, b);
            }
        }
        let inside =
            |v: V| matches!(v, V::Inst(i) if block_of.get(&i).is_some_and(|b| in_l.contains(b)));

        // one entry edge from a block ending in a plain jump
        let outs: Vec<usize> = preds[header]
            .iter()
            .copied()
            .filter(|p| !in_l.contains(p))
            .collect();
        let [pre] = outs[..] else {
            return Err(format!("{} entry edges", outs.len()));
        };
        if !matches!(self.blocks[pre].term, Some(Term::Br(h)) if h == header) {
            return Err("entry block does not jump to the loop alone".into());
        }
        let latches: Vec<usize> = preds[header]
            .iter()
            .copied()
            .filter(|p| in_l.contains(p))
            .collect();
        let [latch] = latches[..] else {
            return Err(format!("{} latches", latches.len()));
        };
        // one exit edge, from the latch
        let mut exits = Vec::new();
        for &b in blocks {
            for s in super::successors(self.blocks[b].term).iter() {
                if !in_l.contains(s) {
                    exits.push((b, *s));
                }
            }
        }
        // An early exit prevents whole-loop cloning. Try a local guard only
        // here, never inside the fallback copy of an already versioned loop.
        if exits.len() == 2 {
            for &b in blocks {
                if let Some(n) = self.ver_record(b) {
                    ver_made.extend(blocks.iter().copied());
                    return Ok(n);
                }
            }
        }
        let [(from, exit)] = exits[..] else {
            return Err(format!("{} exit edges", exits.len()));
        };
        if from != latch {
            return Err("the exit is not at the latch".into());
        }
        let Some(Term::CondBr(cond, t, f)) = self.blocks[latch].term else {
            return Err("latch has no branch".into());
        };
        if t != exit || f != header {
            return Err("latch branch is not exit-if-true".into());
        }

        // nothing whose result or effect depends on other lanes
        let effects = self.effects();
        for &b in blocks {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                if let Op::Call(fi, _) = &self.insts[i as usize].op {
                    let fi = *fi as usize;
                    let name = &self.funcs[fi].name;
                    if name.starts_with("dx.op.wave")
                        || name.starts_with("dx.op.quad")
                        || name.starts_with("dx.op.barrier")
                        || matches!(effects[fi], Effect::Lanes)
                        || self.funcs[fi].attr == Some(super::Attr::NoDuplicate)
                    {
                        return Err("wave/quad operation or barrier in the loop".into());
                    }
                    if self.dx_code(i).is_some_and(|c| LANE_CODES.contains(&c)) {
                        return Err("derivative operation in the loop".into());
                    }
                }
            }
        }

        // index phis: 0 from the entry, phi + 1 from the latch
        let mut ivs: Vec<(u32, V)> = Vec::new(); // (phi, next)
        for &p in &self.blocks[header].phis {
            let Op::Phi(inc) = &self.insts[p as usize].op else {
                continue;
            };
            let init = inc.iter().find(|(_, b)| *b == pre).map(|(v, _)| *v);
            let back = inc.iter().find(|(_, b)| *b == latch).map(|(v, _)| *v);
            let (Some(init), Some(V::Inst(nx))) = (init, back) else {
                continue;
            };
            if self.int_value(init) != Some(0) || inc.len() != 2 {
                continue;
            }
            if let Op::Bin(Bin::Add, a, c) = self.insts[nx as usize].op {
                let one = |v: V| self.int_value(v) == Some(1);
                if (a == V::Inst(p) && one(c)) || (c == V::Inst(p) && one(a)) {
                    ivs.push((p, V::Inst(nx)));
                }
            }
        }
        if ivs.is_empty() {
            return Err("no index phi".into());
        }
        // the exit's or-leaves: next >= K gives index <= K - 1
        let mut bound: Option<u64> = None;
        let mut work = vec![cond];
        let mut visited = HashSet::new();
        while let Some(c) = work.pop() {
            if !visited.insert(c) {
                continue;
            }
            let V::Inst(ci) = c else { continue };
            match self.insts[ci as usize].op {
                Op::Bin(Bin::Or, a, b) => {
                    work.push(a);
                    work.push(b);
                }
                Op::Cmp(pr, a, k) if ivs.iter().any(|(_, nx)| *nx == a) => {
                    let Some((32, k)) = self.int_k(k) else {
                        continue;
                    };
                    let lim = match pr {
                        pred::IUGE if k >= 1 => k - 1,
                        pred::IUGT => k,
                        _ => continue,
                    };
                    bound = Some(bound.map_or(lim, |b| b.min(lim)));
                }
                _ => {}
            }
        }
        let Some(bound) = bound.filter(|&b| b < 1 << 20) else {
            return Err("no constant bound on the index".into());
        };
        let iv_set: HashSet<u32> = ivs.iter().map(|(p, _)| *p).collect();

        // the clamps
        let (mut mins, mut shapes, mut local, mut unbounded) = (0, 0, 0, 0);
        let mut clamps: Vec<Clamp> = Vec::new();
        for &b in blocks {
            for &x in &self.blocks[b].body {
                if self.dx_code(x) != Some(UMIN) {
                    continue;
                }
                mins += 1;
                let Op::Call(_, args) = &self.insts[x as usize].op else {
                    continue;
                };
                let (V::Inst(y), Some((32, c))) = (args[1], self.int_k(args[2])) else {
                    continue;
                };
                if self.dx_code(y) != Some(UMAX) {
                    continue;
                }
                let Op::Call(_, yargs) = &self.insts[y as usize].op else {
                    continue;
                };
                let (p, q) = (yargs[1], yargs[2]);
                let add_of = |s: V, a: V| -> Option<V> {
                    let V::Inst(si) = s else { return None };
                    match self.insts[si as usize].op {
                        Op::Bin(Bin::Add, l, r) if l == a => Some(r),
                        Op::Bin(Bin::Add, l, r) if r == a => Some(l),
                        _ => None,
                    }
                };
                let (a, s, bb) = if let Some(bb) = add_of(q, p) {
                    (p, q, bb)
                } else if let Some(bb) = add_of(p, q) {
                    (q, p, bb)
                } else {
                    continue;
                };
                shapes += 1;
                if inside(bb) {
                    local += 1;
                    continue;
                }
                let Some(max_a) = self.ver_max(a, &iv_set, bound, &inside, 0) else {
                    unbounded += 1;
                    continue;
                };
                if max_a > c {
                    continue;
                }
                clamps.push(Clamp {
                    x,
                    s,
                    b: bb,
                    c,
                    max_a,
                });
            }
        }
        // the largest group sharing one base and one limit
        let mut groups: HashMap<(V, u64), Vec<usize>> = HashMap::new();
        for (n, cl) in clamps.iter().enumerate() {
            groups.entry((cl.b, cl.c)).or_default().push(n);
        }
        let Some(((base, lim), group)) = groups
            .into_iter()
            .max_by_key(|(_, g)| (g.len(), std::cmp::Reverse(g[0])))
        else {
            return Err(format!(
                "no clamp: {mins} UMin, {shapes} add pairs, {local} local bases, {unbounded} unknown offsets"
            ));
        };
        if group.len() < 4 {
            return Err(format!("only {} clamps", group.len()));
        }
        let max_a = group.iter().map(|&n| clamps[n].max_a).max().unwrap_or(0);
        let swap: HashMap<u32, V> = group.iter().map(|&n| (clamps[n].x, clamps[n].s)).collect();

        // the copy
        let mut bmap: HashMap<usize, usize> = HashMap::new();
        for &b in blocks {
            let nb = self.new_block();
            bmap.insert(b, nb);
        }
        let mut imap: HashMap<u32, u32> = HashMap::new();
        for &b in blocks {
            let nb = bmap[&b];
            for (k, list) in [
                (true, self.blocks[b].phis.clone()),
                (false, self.blocks[b].body.clone()),
            ] {
                for i in list {
                    let ni = self.insts.len() as u32;
                    let inst: Inst = self.insts[i as usize].clone();
                    self.insts.push(inst);
                    imap.insert(i, ni);
                    if k {
                        self.blocks[nb].phis.push(ni)
                    } else {
                        self.blocks[nb].body.push(ni)
                    }
                }
            }
        }
        let remap = |v: V, imap: &HashMap<u32, u32>| -> V {
            match v {
                V::Inst(i) => match swap.get(&i) {
                    // the clamp's value in the copy is its unclamped address
                    Some(&s) => match s {
                        V::Inst(si) => V::Inst(*imap.get(&si).unwrap_or(&si)),
                        s => s,
                    },
                    None => V::Inst(*imap.get(&i).unwrap_or(&i)),
                },
                v => v,
            }
        };
        for &b in blocks {
            let nb = bmap[&b];
            for i in self.blocks[nb]
                .phis
                .clone()
                .into_iter()
                .chain(self.blocks[nb].body.clone())
            {
                let mut op = std::mem::replace(&mut self.insts[i as usize].op, Op::Phi(Vec::new()));
                if let Op::Phi(inc) = &mut op {
                    for (v, from) in inc.iter_mut() {
                        *v = remap(*v, &imap);
                        if let Some(&nf) = bmap.get(from) {
                            *from = nf;
                        }
                    }
                } else {
                    super::opt::map_operands(&mut op, |v| remap(v, &imap));
                }
                self.insts[i as usize].op = op;
            }
            self.blocks[nb].term = self.blocks[b].term.map(|t| {
                let m = |x: usize| *bmap.get(&x).unwrap_or(&x);
                match t {
                    Term::Br(x) => Term::Br(m(x)),
                    Term::CondBr(c, x, y) => Term::CondBr(remap(c, &imap), m(x), m(y)),
                    Term::Ret => Term::Ret,
                }
            });
        }

        // a block of its own on the exit edge, where both copies meet
        let meet = self.new_block();
        self.blocks[meet].term = Some(Term::Br(exit));
        let new_latch = bmap[&latch];
        for b in [latch, new_latch] {
            if let Some(Term::CondBr(c, x, y)) = self.blocks[b].term {
                self.blocks[b].term = Some(Term::CondBr(
                    c,
                    if x == exit { meet } else { x },
                    if y == exit { meet } else { y },
                ));
            }
        }
        for &p in &self.blocks[exit].phis.clone() {
            if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                for (_, from) in inc.iter_mut() {
                    if *from == latch {
                        *from = meet;
                    }
                }
            }
        }
        // values of the loop used after it: a phi of both copies in the meeting block
        let mut merged = HashMap::new();
        let mut joins = Vec::new();
        let first = self.insts.len();
        let mut replace = |v: &mut V| {
            let V::Inst(o) = *v else { return };
            if !imap.contains_key(&o) {
                return;
            }
            *v = V::Inst(*merged.entry(o).or_insert_with(|| {
                let ni = (first + joins.len()) as u32;
                joins.push((o, Op::Phi(vec![(*v, latch), (remap(*v, &imap), new_latch)])));
                ni
            }));
        };
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if in_l.contains(&b) || bmap.values().any(|&nb| nb == b) {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                super::map_operands(&mut self.insts[i as usize].op, &mut replace);
            }
            if let Some(Term::CondBr(c, _, _)) = &mut blk.term {
                replace(c);
            }
        }
        for (o, op) in joins {
            let inst = Inst {
                ty: self.insts[o as usize].ty,
                op,
            };
            self.blocks[meet].phis.push(self.insts.len() as u32);
            self.insts.push(inst);
        }

        // the check, at the end of the entry block
        let i32t = self.int(32);
        let room = self.int_const(i32t, (lim - max_a) as u32 as i32 as i64);
        let ok = self.cmp(pre, pred::IULE, base, room);
        self.blocks[pre].term = Some(Term::CondBr(ok, bmap[&header], header));
        for &b in blocks {
            ver_made.insert(b);
            ver_made.insert(bmap[&b]);
        }
        ver_made.insert(meet);
        Ok(group.len())
    }

    /// The largest value `v` takes in the loop, by intervals over the index (`0..=bound`):
    /// constants, index phis, adds, multiplies and left shifts by constants, below 2^31.
    fn ver_max(
        &self,
        v: V,
        ivs: &HashSet<u32>,
        bound: u64,
        inside: &dyn Fn(V) -> bool,
        depth: u32,
    ) -> Option<u64> {
        const TOP: u64 = 1 << 31;
        if depth > 16 {
            return None;
        }
        if let Some((32, k)) = self.int_k(v) {
            return (k < TOP).then_some(k);
        }
        let V::Inst(i) = v else { return None };
        if ivs.contains(&i) {
            return Some(bound);
        }
        if !inside(v) {
            return None;
        }
        let r = match self.insts[i as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                self.ver_max(a, ivs, bound, inside, depth + 1)?
                    + self.ver_max(b, ivs, bound, inside, depth + 1)?
            }
            Op::Bin(Bin::Mul, a, b) => {
                self.ver_max(a, ivs, bound, inside, depth + 1)?
                    * self.ver_max(b, ivs, bound, inside, depth + 1)?
            }
            Op::Bin(Bin::Shl, a, b) => {
                let (_, s) = self.int_k(b)?;
                if s >= 31 {
                    return None;
                }
                self.ver_max(a, ivs, bound, inside, depth + 1)? << s
            }
            _ => return None,
        };
        (r < TOP).then_some(r)
    }
}

#[cfg(test)]
mod tests {
    use super::super::Attr;
    use super::*;

    #[test]
    fn indirect_record_rejoins_before_reads_and_preserves_exit_phis() {
        let mut m = Module::default();
        let [b, exit] = std::array::from_fn(|_| m.new_block());
        let ty = m.int(32);
        let sig = m.func_ty(ty, vec![ty; 3]);
        let binary = m.function("dx.op.binary.i32", sig, Some(Attr::ReadNone), false);
        let raw = m.function("dx.op.rawBufferLoad.i32", sig, None, false);
        let [root, base, limit, max, min, load] =
            [-4, 12, 1000, UMAX, UMIN, 139].map(|n| m.int_const(ty, n));
        let mut last = root;
        for offset in 0..8 {
            let k = m.int_const(ty, offset * 4);
            let a = m.bin(b, Bin::Add, root, k);
            let sum = m.bin(b, Bin::Add, a, base);
            let hi = m.call(b, binary, vec![max, a, sum]);
            let addr = m.call(b, binary, vec![min, hi, limit]);
            last = m.call(b, raw, vec![load, base, addr]);
        }
        m.terminate(b, Term::Br(exit));
        let out = m.phi(exit, ty);
        m.set_phi(out, vec![(last, b)]);
        m.terminate(exit, Term::Ret);
        assert_eq!(m.ver_record(b), Some(8));
        let Some(Term::CondBr(V::Inst(ok), join, slow)) = m.blocks[b].term else {
            panic!()
        };
        let Op::Bin(Bin::And, V::Inst(left), _) = m.insts[ok as usize].op else {
            panic!()
        };
        let Op::Cmp(pred::IULE, r, room) = m.insts[left as usize].op else {
            panic!()
        };
        assert_eq!(r, root);
        assert_eq!(m.int_value(room), Some(972));
        assert_eq!(m.blocks[join].phis.len(), 8);
        assert_eq!(
            m.blocks[join]
                .body
                .iter()
                .filter(|&&i| m.dx_code(i) == Some(139))
                .count(),
            8
        );
        assert_eq!(m.ver_record(slow), None);
        let V::Inst(i) = out else { panic!() };
        let Op::Phi(inc) = &m.insts[i as usize].op else {
            panic!()
        };
        assert_eq!(inc[0], (last, join));
    }

    #[test]
    fn versioned_loop_joins_live_values_and_conditions() {
        let mut m = Module::default();
        let [pre, header, latch, exit, yes, no] = std::array::from_fn(|_| m.new_block());
        let ty = m.int(32);
        let sig = m.func_ty(ty, vec![ty; 3]);
        let binary = m.function("dx.op.binary.i32", sig, Some(Attr::ReadNone), false);
        let [zero, one, cap, base, limit, max, min] =
            [0, 1, 128, 42, 1000, UMAX, UMIN].map(|n| m.int_const(ty, n));
        m.terminate(pre, Term::Br(header));
        let index = m.phi(header, ty);
        let mut last = zero;
        for offset in 0..4 {
            let k = m.int_const(ty, offset);
            let a = m.bin(header, Bin::Add, index, k);
            let sum = m.bin(header, Bin::Add, a, base);
            let hi = m.call(header, binary, vec![max, a, sum]);
            last = m.call(header, binary, vec![min, hi, limit]);
        }
        m.terminate(header, Term::Br(latch));
        let next = m.bin(latch, Bin::Add, index, one);
        m.set_phi(index, vec![(zero, pre), (next, latch)]);
        let stop = m.cmp(latch, pred::IUGE, next, cap);
        m.terminate(latch, Term::CondBr(stop, exit, header));
        let V::Inst(p) = m.phi(exit, ty) else {
            unreachable!()
        };
        m.set_phi(V::Inst(p), vec![(last, latch)]);
        m.terminate(exit, Term::CondBr(stop, yes, no));
        m.terminate(yes, Term::Ret);
        m.terminate(no, Term::Ret);

        TEST_ON.set(Some(false));
        assert_eq!(m.loop_ver(), 0);
        TEST_ON.set(Some(true));
        let made = m.loop_ver();
        TEST_ON.set(None);
        assert_eq!(made, 1);
        let Some(Term::CondBr(V::Inst(check), fast, slow)) = m.blocks[pre].term else {
            panic!()
        };
        assert_eq!(slow, header);
        let Op::Cmp(pred::IULE, b, room) = m.insts[check as usize].op else {
            panic!()
        };
        assert_eq!(b, base);
        assert_eq!(m.int_value(room), Some(1000 - 127 - 3));
        let Some(Term::Br(fast_latch)) = m.blocks[fast].term else {
            panic!()
        };
        let Op::Phi(inc) = &m.insts[m.blocks[fast].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(inc[0], (zero, pre));
        assert_eq!(inc[1].1, fast_latch);
        assert_ne!(inc[1].0, next);
        let Some(Term::CondBr(_, meet, _)) = m.blocks[latch].term else {
            panic!()
        };
        let Op::Phi(inc) = &m.insts[p as usize].op else {
            panic!()
        };
        assert_eq!(inc[0].1, meet);
        let V::Inst(join) = inc[0].0 else { panic!() };
        let Op::Phi(pair) = &m.insts[join as usize].op else {
            panic!()
        };
        assert_eq!(pair[0], (last, latch));
        assert_eq!(pair[1].1, fast_latch);
        let V::Inst(sum) = pair[1].0 else { panic!() };
        assert!(matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, _, _)));
        let Some(Term::CondBr(V::Inst(cond), _, _)) = m.blocks[exit].term else {
            panic!()
        };
        assert!(m.blocks[meet].phis.contains(&cond));
    }
}
