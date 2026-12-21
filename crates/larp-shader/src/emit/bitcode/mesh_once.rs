//! `LARP_MESH_ONCE` (MESH-1, per program, off by default): what every pass of a looped mesh
//! group does alike is done once, before the loop.
//!
//! `LARP_MESH_LOOP` runs a console group of 128 threads as four passes of one wave of 32. The
//! console did the group's own work (which meshlet, which instance, where their records and
//! streams lie, whether the group is culled) on its scalar unit, once a wave; the looped form
//! does it in every pass, and each pass waits again for the same chain of dependent reads.
//! `LARP_MESH_LOOP_READS` moves only reads that stand in blocks every pass runs, and the
//! group's work is full of branches: in adc5c689 it moves none of 285.
//!
//! This pass makes a PRELUDE before the loop: a copy of the part of the pass whose way and
//! values are the group's, run as thread 0 of pass 0 runs it. Its values are then used in every
//! pass, and their reads are gone from the loop.
//!
//! - A value is SHARED when it is made only of constants, the group id, constant buffers and
//!   reads of views the program cannot write, at shared places; a join is shared where each way
//!   into it is a shared decision. (The program writes nothing but stage outputs, or it is left
//!   alone.) Such a value is the same in every thread and pass that makes it, and the first
//!   lane's value of it is the value.
//! - A block is ADMITTED when every thread of every pass that runs it implies that thread 0 of
//!   pass 0 runs it too. The header is. A branch on a shared value keeps both its ways. A branch
//!   `shared > f(thread)` with `f` 0 for thread 0 of pass 0 (a thread below the group's count)
//!   keeps the way where it holds: who takes it proves the count above 0, and thread 0 takes it.
//!   Any other branch is skipped to where its ways meet again, and so is an inner loop.
//!
//! So the prelude reads nothing that thread 0 does not read itself (no read is speculated: root
//! views have no bound to make one harmless), and a value a pass takes from it was made.
//!
//! Handles, structures and booleans do not cross into the loop: they are made again there from
//! what does (they read no memory).
//!
//! `LARP_MESH_ONCE=<hash prefix of 8 to 16 hex digits>[:<form>][+...]`; the form is a sum:
//! 1 always; 2 past the thread-count test too (per-draw and per-instance data read by the
//! vertex part); 4 constant-buffer rows cross as well (else read again: they cost no wait);
//! 8 only what places other reads or decides a branch crosses, the data itself is read in the
//! pass (fewer registers held across the loop); 16 the loop twice, for the programs that can
//! pack several instances in a group (adc5c689's kind: a shift in the top bits of a constant
//! row, 0: one instance a group). Packed, which instance a thread serves is its own and little
//! is shared; so a copy of the loop for shift 0 is made with the branches on it decided, the
//! prelude goes before that copy, and the loop as it was runs for any other shift. No form: 3.

use std::collections::HashMap;

use super::opt::{Effect, dominates};
use super::{Bin, Module, Op, Term, TypeDef, V, for_each_operand, map_operands, pred, successors};

/// Past the thread-count test.
const DEEP: u8 = 2;
/// Constant-buffer rows cross.
const ROWS: u8 = 4;
/// Only what places a read or decides a branch crosses.
const PLACES: u8 = 8;
/// A copy of the loop for one instance a group, with the prelude before it.
const ONE: u8 = 16;

#[cfg(test)]
thread_local! {
    /// Tests on this thread: the form whatever the environment says (0 off), and whether the
    /// prelude's reads are made 16 bytes off (the must-fail control).
    pub(crate) static TEST: std::cell::Cell<Option<(u8, bool)>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn parse(v: Option<&str>) -> Vec<(String, u8)> {
    let mut out = Vec::new();
    for item in v.unwrap_or("").split(['+', ',']).map(str::trim).filter(|s| !s.is_empty()) {
        let (name, form) = item.split_once(':').unwrap_or((item, "3"));
        let name = name.to_ascii_lowercase();
        if !(8..=16).contains(&name.len()) || !name.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        if let Ok(form) = form.trim().parse::<u8>()
            && form & 1 != 0
            && form < 32
        {
            out.push((name, form));
        }
    }
    out
}

/// The form program `h` takes; 0: none, and nothing of this file runs.
pub(crate) fn form(h: u64) -> u8 {
    static NAMES: std::sync::OnceLock<Vec<(String, u8)>> = std::sync::OnceLock::new();
    if h == 0 {
        return 0;
    }
    #[cfg(test)]
    if let Some((form, _)) = TEST.get() {
        return form;
    }
    let names = NAMES.get_or_init(|| parse(std::env::var("LARP_MESH_ONCE").ok().as_deref()));
    if names.is_empty() {
        return 0;
    }
    let full = format!("{h:016x}");
    names.iter().find(|(n, _)| full.starts_with(n.as_str())).map_or(0, |x| x.1)
}

/// A named program's key takes its form and this file; every other digest is `d` as it was.
pub(crate) fn keyed(h: u64, d: [u8; 32]) -> [u8; 32] {
    let form = form(h);
    if form == 0 {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_MESH_ONCE v2");
    k.update(&[form]);
    k.update(crate::key_text(include_str!("mesh_once.rs")).as_bytes());
    *k.finalize().as_bytes()
}

static MADE: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// (programs given a prelude, reads made in it, named programs left as they were) since the start.
pub fn counts() -> [u64; 3] {
    [0, 1, 2].map(|i| MADE[i].load(std::sync::atomic::Ordering::Relaxed))
}

fn planted() -> bool {
    #[cfg(test)]
    return TEST.get().is_some_and(|t| t.1) || std::env::var("LARP_MESH_ONCE_PLANT").is_ok_and(|v| v == "1");
    #[cfg(not(test))]
    false
}

/// How an admitted block leaves itself in the prelude.
#[derive(Clone, Copy)]
enum Way {
    /// To `to`, always.
    On(usize),
    /// On a shared condition, both ways.
    Both(V, usize, usize),
    /// On a condition thread 0 stands for: `to` where it is as wanted, else on to where the ways meet.
    First(V, bool, usize),
    /// To where the ways meet.
    Past,
}

struct Pass<'a> {
    m: &'a Module,
    effects: &'a [Effect],
    idom: &'a [usize],
    in_loop: &'a [bool],
    header: usize,
    entry: usize,
    /// The block of each instruction.
    home: &'a [usize],
    /// Shared instructions of the loop's admitted blocks.
    shared: Vec<bool>,
    outer: HashMap<u32, bool>,
    zero: HashMap<u32, Option<u32>>,
}

impl Pass<'_> {
    /// Whether instruction `i` gives one value wherever its operands do.
    fn kind(&self, i: u32) -> bool {
        match &self.m.insts[i as usize].op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let name = self.m.funcs[*f as usize].name.as_str();
                match self.effects[*f as usize] {
                    Effect::Pure => super::latency::SAME_IN_LANES.iter().any(|p| name.starts_with(*p)),
                    Effect::Reads => {
                        ["dx.op.rawBufferLoad", "dx.op.bufferLoad", "dx.op.textureLoad"].iter().any(|p| name.starts_with(p))
                            && args.get(1).is_some_and(|&h| self.m.read_only_handle(h))
                    }
                    Effect::Lanes => name.starts_with("dx.op.waveReadLaneFirst"),
                    Effect::Writes => false,
                }
            }
            _ => false,
        }
    }

    fn operands(&self, i: u32) -> Vec<V> {
        let mut ops = Vec::new();
        for_each_operand(&self.m.insts[i as usize].op, |v| ops.push(v));
        ops
    }

    fn same(&mut self, v: V) -> bool {
        let V::Inst(i) = v else { return matches!(v, V::Const(_)) };
        let b = self.home[i as usize];
        if b == usize::MAX {
            return false;
        }
        if self.in_loop[b] {
            return self.shared[i as usize];
        }
        if let Some(&k) = self.outer.get(&i) {
            return k;
        }
        self.outer.insert(i, false);
        let ok = dominates(self.idom, b, self.entry) && self.kind(i) && self.operands(i).into_iter().all(|v| self.same(v));
        self.outer.insert(i, ok);
        ok
    }

    /// The 32-bit (or boolean) value `v` has in thread 0 of pass 0, where the code tells it.
    fn first(&mut self, v: V) -> Option<u32> {
        let i = match v {
            V::Const(_) => return self.m.int_value(v).map(|k| k as u32),
            V::Inst(i) => i,
            _ => return None,
        };
        if let Some(&k) = self.zero.get(&i) {
            return k;
        }
        self.zero.insert(i, None);
        let r = self.first_of(i);
        self.zero.insert(i, r);
        r
    }

    fn first_of(&mut self, i: u32) -> Option<u32> {
        let m = self.m;
        match &m.insts[i as usize].op {
            Op::Phi(inc) if self.home[i as usize] == self.header => {
                let from: Vec<V> = inc.iter().filter(|x| x.1 == self.entry).map(|x| x.0).collect();
                match from[..] {
                    [k @ V::Const(_)] => self.first(k),
                    _ => None,
                }
            }
            Op::Bin(op, a, b) if matches!(m.types[m.insts[i as usize].ty.0 as usize], TypeDef::Int(32)) => {
                match (op, self.first(*a), self.first(*b)) {
                    (Bin::Mul | Bin::And, Some(0), _) | (Bin::Mul | Bin::And, _, Some(0)) => Some(0),
                    (Bin::Add, Some(x), Some(y)) => Some(x.wrapping_add(y)),
                    (Bin::Sub, Some(x), Some(y)) => Some(x.wrapping_sub(y)),
                    (Bin::Mul, Some(x), Some(y)) => Some(x.wrapping_mul(y)),
                    (Bin::And, Some(x), Some(y)) => Some(x & y),
                    (Bin::Or, Some(x), Some(y)) => Some(x | y),
                    (Bin::Xor, Some(x), Some(y)) => Some(x ^ y),
                    (Bin::Shl, Some(x), Some(y)) if y < 32 => Some(x << y),
                    (Bin::LShr, Some(x), Some(y)) if y < 32 => Some(x >> y),
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) => {
                let (x, y) = (self.first(*a)?, self.first(*b)?);
                Some(u32::from(match *p {
                    pred::EQ => x == y,
                    pred::NE => x != y,
                    pred::IUGT => x > y,
                    pred::IUGE => x >= y,
                    pred::IULT => x < y,
                    pred::IULE => x <= y,
                    _ => return None,
                }))
            }
            Op::Select(c, a, b) => {
                let k = self.first(*c)?;
                self.first(if k & 1 != 0 { *a } else { *b })
            }
            Op::Call(f, args) => {
                if m.funcs[*f as usize].name.starts_with("dx.op.flattenedThreadIdInGroup") {
                    return Some(0);
                }
                let op = args.first().and_then(|&a| m.int_value(a))?;
                match (op, &args[1..]) {
                    // Countbits; UMax and UMin; Ubfe (width, offset, value) of 0
                    (31, &[x]) => self.first(x).map(u32::count_ones),
                    (39, &[x, y]) => Some(self.first(x)?.max(self.first(y)?)),
                    (40, &[x, y]) => Some(self.first(x)?.min(self.first(y)?)),
                    (52, &[_, _, x]) => self.first(x).filter(|&x| x == 0),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Whether `c == want` in any thread of any pass proves `c == want` in thread 0 of pass 0
    /// (where the shared parts of `c` are the same).
    fn stands(&mut self, c: V, want: bool) -> bool {
        if self.same(c) {
            return true;
        }
        let V::Inst(i) = c else { return false };
        match self.m.insts[i as usize].op {
            Op::Cmp(p, a, b) => {
                let (x, y) = match shared_side(p, want) {
                    Some(true) => (a, b),
                    Some(false) => (b, a),
                    None => return false,
                };
                self.same(x) && self.first(y) == Some(0)
            }
            Op::Bin(Bin::And, a, b) if want => self.stands(a, true) && self.stands(b, true),
            Op::Bin(Bin::Or, a, b) if !want => self.stands(a, false) && self.stands(b, false),
            _ => false,
        }
    }
}

/// For `a p b` being `want`: whether that reads `a > b` or `a >= b` (`Some(true)`), `b > a` or
/// `b >= a` (`Some(false)`), unsigned; the greater side must be the shared one.
fn shared_side(p: u8, want: bool) -> Option<bool> {
    match p {
        pred::IUGT | pred::IUGE => Some(want),
        pred::IULT | pred::IULE => Some(!want),
        _ => None,
    }
}

impl Module {
    /// Makes the prelude (the module notes); the reads made in it. `Err`: nothing changed.
    pub(super) fn mesh_once(&mut self, form: u8, plant: bool) -> Result<usize, &'static str> {
        if form & ONE == 0 {
            return self.prelude(form, plant, None);
        }
        let (entry, was, header) = self.one_instance_copy()?;
        let r = self.prelude(form, plant, Some(header));
        if r.is_err() {
            // (the copy is then reached by nothing)
            self.blocks[entry].term = was;
        }
        r
    }

    /// [`ONE`]: the copy of the group's loop for shift 0: the block before the loop, its end as
    /// it was, and the copy's header. `Err`: nothing changed.
    fn one_instance_copy(&mut self) -> Result<(usize, Option<Term>, usize), &'static str> {
        let tree = self.dominator_tree();
        let Some(l) = self.natural_loops(&tree).pop() else { return Err("no loop") };
        let header = l.header;
        let mut outside = tree.preds[header].iter().copied().filter(|&p| !l.in_loop[p]);
        let (Some(entry), None) = (outside.next(), outside.next()) else { return Err("a loop with several ways in") };
        let was = self.blocks[entry].term;
        if !matches!(was, Some(Term::Br(_))) {
            return Err("a loop entered by a branch");
        }
        // `shift == 0`, made before the loop, `shift` the top three bits of a dword
        let outer: std::collections::HashSet<u32> = tree
            .order
            .iter()
            .filter(|&&b| !l.in_loop[b] && dominates(&tree.idom, b, entry))
            .flat_map(|&b| self.blocks[b].body.iter().copied())
            .collect();
        let shift_of = |c: V| -> Option<V> {
            let V::Inst(i) = c else { return None };
            let Op::Cmp(pred::EQ, x, z) = self.insts[i as usize].op else { return None };
            let V::Inst(s) = x else { return None };
            let Op::Bin(Bin::LShr, _, by) = self.insts[s as usize].op else { return None };
            (outer.contains(&i) && self.int_value(z) == Some(0) && self.int_value(by) == Some(29)).then_some(x)
        };
        let blocks: Vec<usize> = tree.order.iter().copied().filter(|&b| l.in_loop[b]).collect();
        let asked = blocks.iter().find_map(|&b| match self.blocks[b].term {
            Some(Term::CondBr(c, ..)) => shift_of(c).map(|s| (c, s)),
            _ => None,
        });
        let Some((one, shift)) = asked else { return Err("no instances packed in a group") };
        // nothing of the loop may be used after it (the outputs are written in the passes)
        let mut made = std::collections::HashSet::new();
        for &b in &blocks {
            made.extend(self.blocks[b].phis.iter().chain(&self.blocks[b].body).copied());
        }
        for &b in tree.order.iter().filter(|&&b| !l.in_loop[b]) {
            let mut uses = matches!(self.blocks[b].term, Some(Term::CondBr(V::Inst(c), ..)) if made.contains(&c));
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                for_each_operand(&self.insts[i as usize].op, |v| uses |= matches!(v, V::Inst(o) if made.contains(&o)));
            }
            let joins = !self.blocks[b].phis.is_empty() && tree.preds[b].iter().any(|&p| l.in_loop[p]);
            if uses || joins {
                return Err("the loop's values are used after it");
            }
        }

        let bool_ty = self.type_of(one);
        let (yes, none) = (self.int_const(bool_ty, 1), self.i32(0));
        let mut to: HashMap<V, V> = HashMap::from([(one, yes), (shift, none)]);
        let mut copy: HashMap<usize, usize> = HashMap::new();
        for &b in &blocks {
            copy.insert(b, self.new_block());
        }
        let before = self.new_block();
        for &b in &blocks {
            for (list, phis) in [(self.blocks[b].phis.clone(), true), (self.blocks[b].body.clone(), false)] {
                for i in list {
                    let new = self.insts.len() as u32;
                    let inst = self.insts[i as usize].clone();
                    self.insts.push(inst);
                    to.insert(V::Inst(i), V::Inst(new));
                    let c = &mut self.blocks[copy[&b]];
                    if phis { c.phis.push(new) } else { c.body.push(new) }
                }
            }
        }
        let place = |x: usize| copy.get(&x).copied().unwrap_or(x);
        for &b in &blocks {
            let c = copy[&b];
            for i in self.blocks[c].phis.iter().chain(&self.blocks[c].body).copied().collect::<Vec<_>>() {
                let op = &mut self.insts[i as usize].op;
                map_operands(op, |v| *v = to.get(v).copied().unwrap_or(*v));
                if let Op::Phi(inc) = op {
                    inc.iter_mut().for_each(|x| x.1 = if x.1 == entry { before } else { place(x.1) });
                }
            }
            self.blocks[c].term = self.blocks[b].term.map(|t| match t {
                Term::CondBr(q, t, _) if q == one => Term::Br(place(t)),
                Term::CondBr(q, t, f) => Term::CondBr(to.get(&q).copied().unwrap_or(q), place(t), place(f)),
                Term::Br(t) => Term::Br(place(t)),
                Term::Ret => Term::Ret,
            });
        }
        self.blocks[before].term = Some(Term::Br(copy[&header]));
        self.blocks[entry].term = Some(Term::CondBr(one, before, header));
        // the joins of the copy keep the ways that are left; one way left: its value
        let preds = self.dominator_tree().preds;
        let mut is: HashMap<V, V> = HashMap::new();
        for &b in &blocks {
            let c = copy[&b];
            for p in std::mem::take(&mut self.blocks[c].phis) {
                let Op::Phi(inc) = &mut self.insts[p as usize].op else { unreachable!() };
                inc.retain(|x| preds[c].contains(&x.1));
                match inc[..] {
                    [(v, _)] => {
                        is.insert(V::Inst(p), v);
                    }
                    _ => self.blocks[c].phis.push(p),
                }
            }
        }
        let end = |mut v: V| {
            while let Some(&n) = is.get(&v) {
                v = n;
            }
            v
        };
        for &b in &blocks {
            let c = copy[&b];
            for &i in self.blocks[c].phis.iter().chain(&self.blocks[c].body) {
                map_operands(&mut self.insts[i as usize].op, |v| *v = end(*v));
            }
            if let Some(Term::CondBr(q, ..)) = &mut self.blocks[c].term {
                *q = end(*q);
            }
        }
        Ok((entry, was, copy[&header]))
    }

    /// The prelude of the group's loop (`of`: of the loop with that header).
    fn prelude(&mut self, form: u8, plant: bool, of: Option<usize>) -> Result<usize, &'static str> {
        let tree = self.dominator_tree();
        let mut loops = self.natural_loops(&tree);
        let k = match of {
            Some(h) => loops.iter().position(|l| l.header == h),
            None => loops.len().checked_sub(1),
        };
        let Some(k) = k else { return Err("no loop") };
        let l = loops.remove(k);
        let header = l.header;
        let mut outside = tree.preds[header].iter().copied().filter(|&p| !l.in_loop[p]);
        let (Some(entry), None) = (outside.next(), outside.next()) else { return Err("a loop with several ways in") };
        if !matches!(self.blocks[entry].term, Some(Term::Br(_))) {
            return Err("a loop entered by a branch");
        }
        let blocks: Vec<usize> = tree.order.iter().copied().filter(|&b| l.in_loop[b]).collect();
        let ends: Vec<usize> = blocks
            .iter()
            .copied()
            .filter(|&b| {
                let next = successors(self.blocks[b].term);
                next.is_empty() || next.iter().any(|&s| s == header || !l.in_loop[s])
            })
            .collect();
        let &[latch] = &ends[..] else { return Err("a pass with several ends") };
        if latch == header {
            return Err("a pass of one block");
        }
        let effects = self.effects();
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
                    return Err("a write that is not a stage output");
                }
            }
        }
        let n = self.blocks.len();
        let insts = self.insts.len();
        let mut home = vec![usize::MAX; insts];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                home[i as usize] = b;
            }
        }
        // the blocks of the program's own loops
        let mut inner = vec![false; n];
        for q in &loops {
            if l.in_loop[q.header] {
                (0..n).filter(|&b| q.in_loop[b]).for_each(|b| inner[b] = true);
            }
        }
        // post-dominators within a pass (the latch is its end), as bits by place in `blocks`
        let mut at = vec![usize::MAX; n];
        blocks.iter().enumerate().for_each(|(k, &b)| at[b] = k);
        let words = blocks.len().div_ceil(64);
        let mut after = vec![vec![u64::MAX; words]; blocks.len()];
        after[at[latch]] = vec![0; words];
        after[at[latch]][at[latch] / 64] |= 1 << (at[latch] % 64);
        loop {
            let mut changed = false;
            for &b in blocks.iter().rev().filter(|&&b| b != latch) {
                let mut w = vec![u64::MAX; words];
                for &s in successors(self.blocks[b].term).iter() {
                    w.iter_mut().zip(&after[at[s]]).for_each(|(x, y)| *x &= y);
                }
                w[at[b] / 64] |= 1 << (at[b] % 64);
                if w != after[at[b]] {
                    after[at[b]] = w;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let size = |b: usize| after[at[b]].iter().map(|x| x.count_ones()).sum::<u32>();
        let meets = |a: usize, b: usize| after[at[a]][at[b] / 64] >> (at[b] % 64) & 1 == 1;
        // the nearest block past `b` that every way from it runs, before the latch
        let next_meet = |b: usize| blocks.iter().copied().filter(|&k| k != b && k != latch && meets(b, k)).max_by_key(|&k| size(k));

        let mut s = Pass {
            m: self,
            effects: &effects,
            idom: &tree.idom,
            in_loop: &l.in_loop,
            header,
            entry,
            home: &home,
            shared: vec![false; insts],
            outer: HashMap::new(),
            zero: HashMap::new(),
        };
        let mut ways: Vec<Option<Way>> = vec![None; n];
        // the admitted blocks some way out of which is not followed
        let mut skips: Vec<usize> = Vec::new();
        for &b in &blocks {
            if inner[b] || b == latch {
                continue;
            }
            let follows = |q: usize| match ways[q] {
                Some(Way::On(_) | Way::Both(..)) => true,
                Some(Way::First(_, _, to)) => to == b,
                _ => false,
            };
            let preds = &tree.preds[b];
            let all = b != header && preds.iter().all(|&q| follows(q));
            if b != header && !preds.iter().all(|&q| follows(q) || skips.iter().any(|&x| meets(x, b) && dominates(&tree.idom, x, q))) {
                // an admitted block that goes here leaves the followed way
                for &q in preds {
                    if ways[q].is_some() && !skips.contains(&q) {
                        skips.push(q);
                    }
                }
                continue;
            }
            for &i in &s.m.blocks[b].phis {
                let ok = all && s.operands(i).into_iter().all(|v| s.same(v));
                s.shared[i as usize] = ok;
            }
            for &i in &s.m.blocks[b].body {
                let ok = s.kind(i) && s.operands(i).into_iter().all(|v| s.same(v));
                s.shared[i as usize] = ok;
            }
            let way = match s.m.blocks[b].term {
                Some(Term::Br(to)) => Way::On(to),
                Some(Term::CondBr(_, t, f)) if t == f => Way::On(t),
                Some(Term::CondBr(c, t, f)) if s.same(c) => Way::Both(c, t, f),
                Some(Term::CondBr(c, t, _)) if form & DEEP != 0 && s.stands(c, true) => Way::First(c, true, t),
                Some(Term::CondBr(c, _, f)) if form & DEEP != 0 && s.stands(c, false) => Way::First(c, false, f),
                _ => Way::Past,
            };
            ways[b] = Some(way);
            // (a way into an inner loop is not followed)
            let followed = match way {
                Way::On(to) => !inner[to],
                Way::Both(_, t, f) => !inner[t] && !inner[f],
                Way::First(..) | Way::Past => false,
            };
            if !followed && !skips.contains(&b) {
                skips.push(b);
            }
        }
        let shared = s.shared;
        let is_read = |m: &Module, i: u32| matches!(&m.insts[i as usize].op, Op::Call(f, _) if effects[*f as usize] == Effect::Reads);
        let is_row = |m: &Module, i: u32| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.cbufferLoad"));
        // what places a read or decides a branch
        let mut places = vec![false; insts];
        loop {
            let mut changed = false;
            let mut mark = |v: V| {
                if let V::Inst(o) = v {
                    changed |= !std::mem::replace(&mut places[o as usize], true);
                }
            };
            let mut users: Vec<u32> = Vec::new();
            for &b in blocks.iter().rev() {
                if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                    mark(c);
                }
                users.extend(self.blocks[b].body.iter().rev().chain(&self.blocks[b].phis));
            }
            for i in users {
                let op = &self.insts[i as usize].op;
                let asks = is_read(self, i) || matches!(op, Op::Call(f, _) if self.funcs[*f as usize].name.contains("Handle"));
                if asks || places[i as usize] {
                    for_each_operand(op, |v| {
                        if let V::Inst(o) = v {
                            changed |= !std::mem::replace(&mut places[o as usize], true);
                        }
                    });
                }
            }
            if !changed {
                break;
            }
        }
        // what crosses: scalars that a read (or a shared join) of the prelude went into
        let mut waits = vec![false; insts];
        let mut crosses = vec![false; insts];
        for &b in &blocks {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                let k = i as usize;
                if !shared[k] {
                    continue;
                }
                let op = &self.insts[k].op;
                let wanted = form & PLACES == 0 || places[k];
                let mut w = matches!(op, Op::Phi(_)) || (is_read(self, i) && wanted) || (form & ROWS != 0 && is_row(self, i));
                for_each_operand(op, |v| {
                    if let V::Inst(o) = v {
                        w |= waits[o as usize];
                    }
                });
                waits[k] = w;
                crosses[k] = w && wanted && matches!(self.types[self.insts[k].ty.0 as usize], TypeDef::Int(16 | 32) | TypeDef::Float | TypeDef::Half);
            }
        }
        // the values the loop takes: by what stays there, through what is made again there
        let mut needed: Vec<u32> = Vec::new();
        let mut seen = vec![false; insts];
        let mut work: Vec<V> = Vec::new();
        for &b in &blocks {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                if !shared[i as usize] {
                    for_each_operand(&self.insts[i as usize].op, |v| work.push(v));
                }
            }
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                work.push(c);
            }
        }
        while let Some(v) = work.pop() {
            let V::Inst(i) = v else { continue };
            if !shared[i as usize] || std::mem::replace(&mut seen[i as usize], true) {
                continue;
            }
            if crosses[i as usize] {
                needed.push(i);
            } else {
                for_each_operand(&self.insts[i as usize].op, |v| work.push(v));
            }
        }
        if needed.is_empty() {
            return Err("nothing the passes share");
        }
        needed.sort_unstable();

        // The prelude.
        let admitted: Vec<usize> = blocks.iter().copied().filter(|&b| ways[b].is_some()).collect();
        let mut copy_of = vec![usize::MAX; n];
        for &b in &admitted {
            copy_of[b] = self.new_block();
        }
        let end = self.new_block();
        let mut made: HashMap<u32, V> = HashMap::new();
        let mut reads = 0;
        let mut coming: HashMap<usize, Vec<usize>> = HashMap::new();
        let now = |made: &HashMap<u32, V>, v: V| match v {
            V::Inst(i) => made.get(&i).copied().unwrap_or(v),
            _ => v,
        };
        // where the ways from `x` meet, at a block of the prelude
        let past = |mut x: usize| {
            loop {
                match next_meet(x) {
                    Some(k) if copy_of[k] != usize::MAX => return copy_of[k],
                    Some(k) => x = k,
                    None => return end,
                }
            }
        };
        let goes = |x: usize| match copy_of[x] {
            _ if x == latch => end,
            usize::MAX => past(x),
            c => c,
        };
        for &b in &admitted {
            let to = copy_of[b];
            for i in self.blocks[b].phis.clone() {
                if shared[i as usize] {
                    let Op::Phi(inc) = self.insts[i as usize].op.clone() else { unreachable!() };
                    let phi = self.phi(to, self.insts[i as usize].ty);
                    self.set_phi(phi, inc.into_iter().map(|(v, p)| (now(&made, v), copy_of[p])).collect());
                    made.insert(i, phi);
                }
            }
            for i in self.blocks[b].body.clone() {
                if !shared[i as usize] {
                    continue;
                }
                let mut op = self.insts[i as usize].op.clone();
                map_operands(&mut op, |v| *v = now(&made, *v));
                if let Op::Call(f, args) = &op
                    && effects[*f as usize] == Effect::Lanes
                {
                    made.insert(i, args[1]);
                    continue;
                }
                if is_read(self, i) {
                    reads += 1;
                    if plant && let Op::Call(_, args) = &mut op {
                        let by = self.i32(16);
                        args[2] = self.bin(to, Bin::Add, args[2], by);
                    }
                }
                let v = self.push(to, self.insts[i as usize].ty, op);
                made.insert(i, v);
            }
            let term = match ways[b].expect("admitted") {
                Way::On(x) => Term::Br(goes(x)),
                Way::Past => Term::Br(past(b)),
                Way::Both(c, t, f) => Term::CondBr(now(&made, c), goes(t), goes(f)),
                Way::First(c, want, x) => {
                    let c = self.of_first(to, c, &made, want);
                    let (go, skip) = (goes(x), past(b));
                    if want { Term::CondBr(c, go, skip) } else { Term::CondBr(c, skip, go) }
                }
            };
            let term = match term {
                Term::CondBr(_, t, f) if t == f => Term::Br(t),
                t => t,
            };
            for &x in successors(Some(term)).iter() {
                coming.entry(x).or_default().push(to);
            }
            self.blocks[to].term = Some(term);
        }
        // (a copied join is given a value by exactly the blocks that go to it)
        for &b in &admitted {
            for &p in &self.blocks[copy_of[b]].phis {
                let Op::Phi(inc) = &self.insts[p as usize].op else { unreachable!() };
                let mut a: Vec<usize> = inc.iter().map(|x| x.1).collect();
                let mut c = coming.get(&copy_of[b]).cloned().unwrap_or_default();
                a.sort_unstable();
                c.sort_unstable();
                assert_eq!(a, c, "LARP_MESH_ONCE: a join of the prelude entered otherwise than the pass's");
            }
        }
        self.blocks[entry].term = Some(Term::Br(copy_of[header]));
        self.blocks[end].term = Some(Term::Br(header));
        for i in self.blocks[header].phis.clone() {
            if let Op::Phi(inc) = &mut self.insts[i as usize].op {
                inc.iter_mut().filter(|x| x.1 == entry).for_each(|x| x.1 = end);
            }
        }
        let mut takes: HashMap<u32, V> = HashMap::new();
        for &i in &needed {
            let ty = self.insts[i as usize].ty;
            // (never read: a pass that takes the value had it made)
            let none = match self.types[ty.0 as usize] {
                TypeDef::Float => self.f32(0),
                TypeDef::Half => self.undef(ty),
                _ => self.int_const(ty, 0),
            };
            let v = self.reaching(&[(copy_of[home[i as usize]], made[&i])], none, end);
            takes.insert(i, v);
        }
        for &b in &blocks {
            let all: Vec<u32> = self.blocks[b].phis.iter().chain(&self.blocks[b].body).copied().collect();
            for i in all {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    if let V::Inst(o) = v
                        && let Some(&to) = takes.get(o)
                    {
                        *v = to;
                    }
                });
            }
        }
        Ok(reads)
    }

    /// Condition `c` as thread 0 of pass 0 has it, made in block `to` of the prelude
    /// ([`Pass::stands`] says it can be).
    fn of_first(&mut self, to: usize, c: V, made: &HashMap<u32, V>, want: bool) -> V {
        let V::Inst(i) = c else { return c };
        if let Some(&v) = made.get(&i) {
            return v;
        }
        let now = |v: V| match v {
            V::Inst(o) => made.get(&o).copied().unwrap_or(v),
            _ => v,
        };
        match self.insts[i as usize].op {
            Op::Cmp(p, a, b) => {
                let zero = self.i32(0);
                match shared_side(p, want) {
                    Some(true) => self.cmp(to, p, now(a), zero),
                    Some(false) => self.cmp(to, p, zero, now(b)),
                    // (a shared condition made before the loop)
                    None => c,
                }
            }
            Op::Bin(op @ (Bin::And | Bin::Or), a, b) => {
                let x = self.of_first(to, a, made, want);
                let y = self.of_first(to, b, made, want);
                self.bin(to, op, x, y)
            }
            _ => c,
        }
    }

    /// `LARP_MESH_ONCE` for the program being translated; whether the module changed.
    pub(super) fn mesh_once_now(&mut self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        // (set where the loop over the group was made; the clean-up may run twice)
        if !std::mem::take(&mut self.once) {
            return false;
        }
        let form = form(crate::emit::by_hash::current_hash());
        if form == 0 {
            return false;
        }
        let r = self.mesh_once(form, planted());
        #[cfg(test)]
        eprintln!("LARP_MESH_ONCE {:016x} form {form}: {r:?}", crate::emit::by_hash::current_hash());
        match r {
            Ok(reads) => {
                MADE[0].fetch_add(1, Relaxed);
                MADE[1].fetch_add(reads as u64, Relaxed);
                true
            }
            Err(_) => {
                MADE[2].fetch_add(1, Relaxed);
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Attr;
    use super::*;

    /// A group's loop of the shape the pass is for. Blocks: 0 before, 1 the header (a branch on
    /// `shift == 0`), 2 packed (the place is the thread's), 3 the count's read and the thread's
    /// test against it, 4 the thread's data, placed by that read, and an output, 5 the latch,
    /// 6 the end. With `packed` false the branch is on a shared value that says nothing of it.
    fn group(packed: bool) -> Module {
        let mut m = Module::default();
        (0..7).for_each(|_| {
            m.new_block();
        });
        let (i32t, i8t, void) = (m.int(32), m.int(8), m.void());
        let row = m.named_struct("row", vec![i32t; 4]);
        let props_ty = m.named_struct("props", vec![i32t; 2]);
        let one_in = m.func_ty(i32t, vec![i32t]);
        let two_in = m.func_ty(i32t, vec![i32t; 2]);
        let notes = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let load = m.func_ty(row, vec![i32t; 3]);
        let store = m.func_ty(void, vec![i32t; 3]);
        let lane = m.function("dx.op.flattenedThreadIdInGroup.i32", one_in, Some(Attr::ReadNone), false);
        let gid = m.function("dx.op.groupId.i32", two_in, Some(Attr::ReadNone), false);
        let heap = m.function("dx.op.createHandleFromHeap", two_in, Some(Attr::ReadNone), false);
        let annotate = m.function("dx.op.annotateHandle", notes, Some(Attr::ReadNone), false);
        let read = m.function("dx.op.rawBufferLoad.i32", load, Some(Attr::ReadOnly), false);
        let out = m.function("dx.op.storeVertexOutput.i32", store, None, false);
        let k = |m: &mut Module, v: u32| m.i32(v);
        let [zero, one, five, top, four] = [0, 1, 5, 29, 4].map(|v| k(&mut m, v));
        let [c96, c94, c218, c216, c139, c171, raw] = [96, 94, 218, 216, 139, 171, 11].map(|v| k(&mut m, v));
        let props = m.aggregate(props_ty, &[raw, zero]);
        let _ = i8t;
        let lane = m.call(0, lane, vec![c96]);
        let group = m.call(0, gid, vec![c94, zero]);
        let h = m.call(0, heap, vec![c218, zero]);
        let h = m.call(0, annotate, vec![c216, h, props]);
        let shift = m.bin(0, if packed { Bin::LShr } else { Bin::And }, group, top);
        let single = m.cmp(0, pred::EQ, shift, zero);
        m.terminate(0, Term::Br(1));
        let pass = m.phi(1, i32t);
        let base = m.bin(1, Bin::Shl, pass, five);
        let t = m.bin(1, Bin::Add, base, lane);
        m.terminate(1, Term::CondBr(single, 3, 2));
        let own = m.bin(2, Bin::Add, t, group);
        m.terminate(2, Term::Br(3));
        let at = m.phi(3, i32t);
        m.set_phi(at, vec![(group, 1), (if packed { own } else { group }, 2)]);
        let counts = m.call(3, read, vec![c139, h, at]);
        let count = m.extract(3, counts, 0);
        let asked = m.cmp(3, pred::IULT, t, count);
        m.terminate(3, Term::CondBr(asked, 4, 5));
        let data = m.call(4, read, vec![c139, h, count]);
        let data = m.extract(4, data, 0);
        m.call(4, out, vec![c171, data, t]);
        m.terminate(4, Term::Br(5));
        let next = m.bin(5, Bin::Add, pass, one);
        m.set_phi(pass, vec![(zero, 0), (next, 5)]);
        let more = m.cmp(5, pred::IULT, next, four);
        m.terminate(5, Term::CondBr(more, 1, 6));
        m.terminate(6, Term::Ret);
        m
    }

    /// Reads in each loop of the module, and those reached outside any, after the clean-up that
    /// follows the pass (what the passes no longer use is gone).
    fn reads(m: &mut Module) -> (Vec<usize>, usize) {
        let effects = m.effects();
        m.drop_dead_insts(&effects);
        let tree = m.dominator_tree();
        let count = |on: &dyn Fn(usize) -> bool| {
            tree.order.iter().filter(|&&b| on(b)).flat_map(|&b| &m.blocks[b].body).filter(|&&i| {
                matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad"))
            }).count()
        };
        let loops = m.natural_loops(&tree);
        let outside = count(&|b| loops.iter().all(|l| !l.in_loop[b]));
        let mut inside: Vec<usize> = loops.iter().map(|l| count(&|b| l.in_loop[b])).collect();
        inside.sort_unstable();
        (inside, outside)
    }

    #[test]
    fn the_passes_shared_reads_are_made_once_before_the_loop() {
        let before = reads(&mut group(false));
        assert_eq!(before, (vec![2], 0));
        // the count alone, then the data past the thread's test as well
        let mut m = group(false);
        assert_eq!(m.prelude(1, false, None), Ok(1));
        assert_eq!(reads(&mut m), (vec![1], 1));
        let mut m = group(false);
        assert_eq!(m.mesh_once(3, false), Ok(2));
        assert_eq!(reads(&mut m), (vec![0], 2));
        // the data's read in the prelude is under a test of the count, not made always
        let tree = m.dominator_tree();
        let asks = tree.order.iter().filter(|&&b| b > 6).filter(|&&b| matches!(m.blocks[b].term, Some(Term::CondBr(..)))).count();
        assert_eq!(asks, 2, "the shared branch and thread 0's test of the count");
    }

    #[test]
    fn packed_instances_take_the_loop_as_it_was_and_one_takes_the_copy() {
        // what is shared is not seen while the place may be a thread's own
        let mut m = group(true);
        assert!(m.mesh_once(3, false).is_err());
        assert_eq!(reads(&mut m), (vec![2], 0));
        let mut m = group(true);
        assert_eq!(m.mesh_once(19, false), Ok(2));
        assert_eq!(reads(&mut m), (vec![0, 2], 2));
        // a program without the shift is left as it was
        let mut m = group(false);
        assert!(m.mesh_once(19, false).is_err());
        assert_eq!(reads(&mut m), (vec![2], 0));
    }

    #[test]
    fn the_list_names_programs_and_enters_their_keys_alone() {
        let d = [7; 32];
        assert_eq!(parse(None), []);
        assert_eq!(parse(Some("674e860f+ADC5C689:19,xyz+1234567+89a62261:2+ff2afa5e:32")), [("674e860f".into(), 3), ("adc5c689".into(), 19)]);
        TEST.set(Some((0, false)));
        assert_eq!(keyed(1, d), d, "off: the key as it was");
        TEST.set(Some((3, false)));
        let three = keyed(1, d);
        assert_eq!(keyed(0, d), d, "no program");
        TEST.set(Some((19, false)));
        assert!(three != d && keyed(1, d) != d && keyed(1, d) != three, "each form has its own key");
        TEST.set(None);
        assert!(!crate::SWITCHES.contains(&"LARP_MESH_ONCE"), "the list must not enter every program's key");
    }
}
