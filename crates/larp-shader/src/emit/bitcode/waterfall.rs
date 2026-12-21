//! `LARP_WATERFALL_FLAT` (WATERFALL-FLAT, mesh programs, off by default): a first-lane
//! arbitration loop ("waterfall") around work that is the same in every round is that work, once.
//!
//! 14 mesh programs keep loops of one block around one `sampleLevel` whose texture, sampler and
//! place are all made before the loop:
//!
//! ```text
//! loop:  n = phi [0, pre], [n + 1, loop]
//!        r = phi [old, pre], [r', loop]
//!        a, b = waveReadLaneFirst(w0), waveReadLaneFirst(w1)     ; w0, w1 made before the loop
//!        match = (a | b << 32) == (w0 | w1 << 32)
//!        x = sampleLevel(..)                                     ; made before the loop
//!        r' = select(match, x, r)
//!        br (!match & n + 1 < 256) ? loop : exit
//! ```
//!
//! What is asked of a loop ([`Module::flat_shape`]), all of it:
//! 1. one block that branches to itself and to one exit;
//! 2. its joins are a counter from 0 by 1 and carried results;
//! 3. `match` is made only of integer equality compares between first-lane reads of values made
//!    before the loop (or the same expression of them) and those values themselves: all true in
//!    the first running thread, where `match` must then hold;
//! 4. everything else in it has its operands made before the loop, or by such an instruction,
//!    and is arithmetic or a read of memory the program cannot write, with no implicit derivative;
//! 5. a result takes `x` where `match` holds and keeps its own value elsewhere, and a thread
//!    leaves when `match` holds or the counter comes to a cap of [`LANES`] or more; nothing but
//!    the results and what 4. names is read after the loop.
//!
//! Then `r'` is `x`: the first running thread leaves in each round, so a thread runs at most as
//! many rounds as its wave has lanes and never comes to the cap; it leaves in a round where
//! `match` held; and `x` is the same in every round. No claim that the words are alike is needed.
//!
//! Mesh programs only: in a pixel program the helper lanes take no part in wave operations, and
//! 3. says nothing of them.

use std::collections::{HashMap, HashSet};

use super::opt::{Effect, effect};
use super::{Bin, Cast, Module, Op, Term, TypeDef, V, for_each_operand, map_operands, pred};

/// The lanes of the largest wave.
const LANES: u64 = 128;

/// The truth tables of the loop's conditions: a bit for each outcome of five compares and, the
/// last, of the test of the counter against the cap.
const COLUMNS: [u64; 6] =
    [0xAAAA_AAAA_AAAA_AAAA, 0xCCCC_CCCC_CCCC_CCCC, 0xF0F0_F0F0_F0F0_F0F0, 0xFF00_FF00_FF00_FF00, 0xFFFF_0000_FFFF_0000, 0xFFFF_FFFF_0000_0000];
const CAP: usize = 5;

#[cfg(test)]
thread_local! {
    /// Tests on this thread: whether the pass runs whatever the environment says, and whether
    /// it makes its wrong form (a result keeps the value it had before the loop).
    pub(crate) static TEST: std::cell::Cell<Option<(bool, bool)>> = const { std::cell::Cell::new(None) };
}

/// Whether `LARP_WATERFALL_FLAT` is `v`, an on word (the off words are those
/// [`crate::key_value`] keys as unset).
fn on_word(v: Option<&str>) -> bool {
    v.is_some_and(|v| !["", "0", "off", "false", "no"].iter().any(|w| v.trim().eq_ignore_ascii_case(w)))
}

/// Whether this file's code runs, for [`crate::switched_sources`].
pub fn code_runs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word(std::env::var("LARP_WATERFALL_FLAT").ok().as_deref()))
}

/// (the pass runs, in its planted form)
fn mode() -> (bool, bool) {
    #[cfg(test)]
    if let Some(m) = TEST.get() {
        return m;
    }
    (code_runs(), false)
}

static MADE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// (programs with a loop made straight, loops) since the start.
pub fn counts() -> [u64; 2] {
    [0, 1].map(|i| MADE[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// A loop the pass takes: its block and exit, its results (the select, what it takes, the join
/// it is carried in) and the instructions that stay.
struct Flat {
    block: usize,
    exit: usize,
    results: Vec<(u32, V, u32)>,
    keep: Vec<u32>,
}

/// One loop being looked at.
struct Look<'a> {
    m: &'a Module,
    inside: HashSet<u32>,
    /// The counter's next value.
    next: Option<u32>,
    /// The compares of a first-lane read, in the order of their columns.
    atoms: Vec<u32>,
    tables: HashMap<u32, Option<u64>>,
    still: HashMap<u32, bool>,
    /// What decides the loop and goes with it.
    gone: HashSet<u32>,
}

impl Look<'_> {
    fn within(&self, v: V) -> Option<u32> {
        match v {
            V::Inst(i) if self.inside.contains(&i) => Some(i),
            _ => None,
        }
    }

    fn int(&self, i: u32) -> Option<u32> {
        match self.m.types[self.m.insts[i as usize].ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// Whether `v` is the same in every round (condition 4).
    fn same(&mut self, v: V) -> bool {
        let Some(i) = self.within(v) else { return true };
        if let Some(&k) = self.still.get(&i) {
            return k;
        }
        self.still.insert(i, false);
        let m = self.m;
        let op = &m.insts[i as usize].op;
        let ok = match op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let f = &m.funcs[*f as usize];
                let starts = |names: &[&str]| names.iter().any(|p| f.name.starts_with(p));
                match effect(f) {
                    // (83 to 86: the derivatives)
                    Effect::Pure => {
                        starts(super::latency::SAME_IN_LANES)
                            && !(starts(&["dx.op.unary."]) && args.first().and_then(|&a| m.int_value(a)).is_none_or(|k| (83..=86).contains(&k)))
                    }
                    Effect::Reads => {
                        starts(&["dx.op.sampleLevel."])
                            || starts(&["dx.op.rawBufferLoad", "dx.op.bufferLoad", "dx.op.textureLoad"])
                                && args.get(1).is_some_and(|&h| m.read_only_handle(h))
                    }
                    Effect::Lanes | Effect::Writes => false,
                }
            }
            _ => false,
        };
        let mut operands = Vec::new();
        for_each_operand(op, |v| operands.push(v));
        let ok = ok && operands.into_iter().all(|v| self.same(v));
        self.still.insert(i, ok);
        ok
    }

    /// Whether `read` is `own` with first-lane reads in the place of some of the values it is
    /// made of: the same number in the first running thread. What is inside goes to `parts`.
    fn mirrors(&self, read: V, own: V, parts: &mut Vec<u32>) -> bool {
        if read == own {
            return self.within(read).is_none() && !matches!(read, V::Const(_) if self.m.int_value(read).is_none());
        }
        let (Some(i), V::Inst(o)) = (self.within(read), own) else { return false };
        let (a, b) = (&self.m.insts[i as usize], &self.m.insts[o as usize]);
        if self.int(i).is_none() || a.ty != b.ty {
            return false;
        }
        let ok = match (&a.op, &b.op) {
            (Op::Call(f, args), _) => {
                self.m.funcs[*f as usize].name.starts_with("dx.op.waveReadLaneFirst.i") && args.get(1) == Some(&own) && self.within(own).is_none()
            }
            (&Op::Bin(p, x, y), &Op::Bin(q, z, w)) => p == q && self.mirrors(x, z, parts) && self.mirrors(y, w, parts),
            (&Op::Cast(p @ (Cast::Trunc | Cast::ZExt | Cast::SExt), x), &Op::Cast(q, z)) => p == q && self.mirrors(x, z, parts),
            _ => false,
        };
        if ok {
            parts.push(i);
        }
        ok
    }

    /// The outcomes of the compares in which the condition `c` holds (condition 3 and the cap).
    fn table(&mut self, c: V) -> Option<u64> {
        let Some(i) = self.within(c) else {
            return match self.m.int_k(c) {
                Some((1, k)) => Some(if k != 0 { !0 } else { 0 }),
                _ => None,
            };
        };
        if let Some(&t) = self.tables.get(&i) {
            return t;
        }
        self.tables.insert(i, None);
        let t = match self.m.insts[i as usize].op {
            Op::Cmp(p @ (pred::EQ | pred::NE), a, b) => {
                let mut parts = Vec::new();
                let mut ok = self.mirrors(a, b, &mut parts);
                if !ok {
                    parts.clear();
                    ok = self.mirrors(b, a, &mut parts);
                }
                if ok && self.atoms.len() < CAP {
                    self.gone.extend(parts);
                    let t = COLUMNS[self.atoms.len()];
                    self.atoms.push(i);
                    Some(if p == pred::EQ { t } else { !t })
                } else {
                    None
                }
            }
            Op::Cmp(p @ (pred::IULT | pred::IUGE), V::Inst(n), k) if self.next == Some(n) => match self.m.int_k(k) {
                Some((_, k)) if k >= LANES => Some(if p == pred::IULT { COLUMNS[CAP] } else { !COLUMNS[CAP] }),
                _ => None,
            },
            Op::Bin(p @ (Bin::And | Bin::Or | Bin::Xor), a, b) if self.int(i) == Some(1) => {
                self.table(a).zip(self.table(b)).map(|(a, b)| match p {
                    Bin::And => a & b,
                    Bin::Or => a | b,
                    _ => a ^ b,
                })
            }
            Op::Select(c, a, b) if self.int(i) == Some(1) => {
                self.table(c).zip(self.table(a).zip(self.table(b))).map(|(c, (a, b))| c & a | !c & b)
            }
            _ => None,
        };
        self.tables.insert(i, t);
        if t.is_some() {
            self.gone.insert(i);
        }
        t
    }
}

impl Module {
    /// Block `h` as a loop the pass takes, or what it is not. `away`: the instructions read in
    /// another block than their own.
    fn flat_shape(&self, h: usize, away: &[bool]) -> Result<Flat, &'static str> {
        // 1.
        let Some(Term::CondBr(c, t, f)) = self.blocks[h].term else { return Err("no loop") };
        if (t == h) == (f == h) {
            return Err("no loop of one block");
        }
        let (stays, exit) = (t == h, if t == h { f } else { t });
        let blk = &self.blocks[h];
        let mut look = Look {
            m: self,
            inside: blk.phis.iter().chain(&blk.body).copied().collect(),
            next: None,
            atoms: Vec::new(),
            tables: HashMap::new(),
            still: HashMap::new(),
            gone: HashSet::new(),
        };
        // 2.
        let mut carried = Vec::new();
        for &p in &blk.phis {
            let Op::Phi(inc) = &self.insts[p as usize].op else { return Err("a join that is none") };
            let mut back = inc.iter().filter(|x| x.1 == h).map(|x| x.0);
            let (Some(V::Inst(to)), None) = (back.next(), back.next()) else { return Err("a join of no result") };
            let counts = matches!(self.insts[to as usize].op, Op::Bin(Bin::Add, a, b)
                if a == V::Inst(p) && self.int_k(b) == Some((32, 1)) || b == V::Inst(p) && self.int_k(a) == Some((32, 1)));
            if counts && look.next.is_none() && inc.iter().all(|x| x.1 == h || self.int_k(x.0) == Some((32, 0))) {
                look.next = Some(to);
                look.gone.insert(to);
            } else {
                carried.push((p, to));
            }
        }
        // 3. and 5.
        let table = look.table(c).ok_or("a condition of something else")?;
        let stay = if stays { table } else { !table };
        let (low, high) = (stay & !COLUMNS[CAP], stay >> 32);
        if low != 0 {
            return Err("no cap on the rounds");
        }
        let found = !(high | high << 32);
        let all = (0..look.atoms.len()).fold(!0u64, |t, k| t & COLUMNS[k]);
        if look.atoms.is_empty() || found & all != all {
            return Err("the first thread may stay");
        }
        let mut results = Vec::new();
        for (p, to) in carried {
            if !look.inside.contains(&to) {
                return Err("a result from outside");
            }
            let Op::Select(c, a, b) = self.insts[to as usize].op else { return Err("a result that is no choice") };
            let (x, r) = match look.table(c) {
                Some(t) if t == found => (a, b),
                Some(t) if t == !found => (b, a),
                _ => return Err("a result chosen by something else"),
            };
            if r != V::Inst(p) || !look.same(x) {
                return Err("a result of more than one round");
            }
            results.push((to, x, p));
        }
        // 4. and 5.
        let mut keep = Vec::new();
        for &i in &blk.body {
            if look.same(V::Inst(i)) {
                keep.push(i);
            } else if results.iter().any(|r| r.0 == i) {
                continue;
            } else if !look.gone.contains(&i) {
                return Err("something that may differ from round to round");
            } else if away[i as usize] {
                return Err("the loop's own values read after it");
            }
        }
        if blk.phis.iter().any(|&p| away[p as usize]) {
            return Err("the loop's own values read after it");
        }
        Ok(Flat { block: h, exit, results, keep })
    }

    /// Makes every loop of the shape (the module notes) straight; how many. `plant`: each
    /// result keeps the value it had before the loop (tests).
    pub(crate) fn waterfalls_flat(&mut self, plant: bool) -> usize {
        let mut home = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            blk.phis.iter().chain(&blk.body).for_each(|&i| home[i as usize] = b);
        }
        let mut away = vec![false; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            let mut read = |v: V| {
                if let V::Inst(o) = v
                    && home[o as usize] != b
                {
                    away[o as usize] = true;
                }
            };
            blk.phis.iter().chain(&blk.body).for_each(|&i| for_each_operand(&self.insts[i as usize].op, &mut read));
            if let Some(Term::CondBr(c, ..)) = blk.term {
                read(c);
            }
        }
        let found: Vec<Flat> = (0..self.blocks.len()).filter_map(|h| self.flat_shape(h, &away).ok()).collect();
        if found.is_empty() {
            return 0;
        }
        let mut takes: HashMap<u32, V> = HashMap::new();
        for l in &found {
            for &(to, x, p) in &l.results {
                takes.insert(to, if plant { V::Inst(p) } else { x });
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    inc.retain(|x| x.1 != l.block);
                }
            }
            let blk = &mut self.blocks[l.block];
            blk.phis.retain(|&p| plant && l.results.iter().any(|r| r.2 == p));
            blk.body.clone_from(&l.keep);
            blk.term = Some(Term::Br(l.exit));
        }
        let now = |v: &mut V| {
            while let V::Inst(i) = *v
                && let Some(&to) = takes.get(&i)
            {
                *v = to;
            }
        };
        for blk in &mut self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut self.insts[i as usize].op, now);
            }
            if let Some(Term::CondBr(c, ..)) = &mut blk.term {
                now(c);
            }
        }
        found.len()
    }

    /// `LARP_WATERFALL_FLAT` for the program being translated; whether the module changed.
    pub(super) fn waterfall_flat_now(&mut self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let (on, plant) = mode();
        if !on || crate::emit::ports::current_stage() != Some(crate::HwStage::Ms) {
            return false;
        }
        let made = self.waterfalls_flat(plant);
        if made > 0 {
            MADE[0].fetch_add(1, Relaxed);
            MADE[1].fetch_add(made as u64, Relaxed);
        }
        made > 0
    }
}

#[cfg(test)]
mod tests {
    use super::super::ticket_sim;
    use super::super::{Attr, Ty};
    use super::*;

    /// What differs from the loop the pass is for.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum But {
        Nothing,
        /// The compares in the other shape the lowering writes: `!(a == b) | ..` by select,
        /// the exit first, and the cap as `n >= 256`.
        Turned,
        /// Leaves `x` out of the choice: the result is chosen where the words differ.
        Swapped,
        ImplicitLevel,
        Derivative,
        Stores,
        /// The sample's place is the last round's result.
        PlaceCarried,
        /// The sampler's word is the first thread's.
        PlaceOfFirst,
        /// The compare is against another value than the one read.
        OtherWord,
        /// It leaves after 64 rounds.
        SmallCap,
        /// No test of the counter.
        NoCap,
        /// It leaves on one of the two compares, and chooses by both.
        LeavesEarly,
        CounterReadAfter,
        OldReadAfter,
    }

    /// A wave's thread `t` with two words `w0 = t % 3`, `w1 = t % 2` (six kinds), an old value
    /// `t + 1000` and the place `t * 7`, the loop, and after it `r' + 1`. The module and the last.
    fn program(but: But) -> (Module, V) {
        let mut m = Module::default();
        let (i32t, void, f32t) = (m.int(32), m.void(), m.float());
        let four = m.named_struct("res", vec![i32t; 4]);
        let sig = |m: &mut Module, ret: Ty, args: Vec<Ty>| {
            let t = m.func_ty(ret, args);
            m.ptr(t);
            t
        };
        let s1 = sig(&mut m, i32t, vec![i32t]);
        let s2 = sig(&mut m, i32t, vec![i32t; 2]);
        let s3 = sig(&mut m, four, vec![i32t; 3]);
        let s4 = sig(&mut m, void, vec![i32t; 3]);
        let sf = sig(&mut m, f32t, vec![i32t, f32t]);
        let flat = m.function("dx.op.flattenedThreadIdInGroup.i32", s1, Some(Attr::ReadNone), false);
        let first = m.function("dx.op.waveReadLaneFirst.i32", s2, Some(Attr::NoUnwind), false);
        let name = if but == But::ImplicitLevel { "dx.op.sample.f32" } else { "dx.op.sampleLevel.f32" };
        let sample = m.function(name, s3, Some(Attr::ReadOnly), false);
        let (pre, body, exit) = (m.new_block(), m.new_block(), m.new_block());
        let [k0, k1, k2, k3, k7, k8] = [0, 1, 2, 3, 7, 8].map(|k| m.i32(k));
        let [k62, k96, k118, k1000] = [62, 96, 118, 1000].map(|k| m.i32(k));
        let cap = m.i32(if but == But::SmallCap { 64 } else { 256 });
        let yes = m.bool(true);
        let t = m.call(pre, flat, vec![k96]);
        let w0 = m.bin(pre, Bin::URem, t, k3);
        let w1 = m.bin(pre, Bin::URem, t, k2);
        let old = m.bin(pre, Bin::Add, t, k1000);
        let place = m.bin(pre, Bin::Mul, t, k7);
        let up = m.bin(pre, Bin::Shl, w1, k8);
        let own = m.bin(pre, Bin::Or, w0, up);
        m.terminate(pre, Term::Br(body));
        let n = m.phi(body, i32t);
        let r = m.phi(body, i32t);
        let a = m.call(body, first, vec![k118, w0]);
        let b = m.call(body, first, vec![k118, w1]);
        let b8 = m.bin(body, Bin::Shl, b, k8);
        let ab = m.bin(body, Bin::Or, a, b8);
        let both = m.cmp(body, pred::EQ, ab, if but == But::OtherWord { up } else { own });
        let one = m.cmp(body, pred::EQ, w0, a);
        let found = m.bin(body, Bin::And, one, both);
        if but == But::Derivative {
            let unary = m.function("dx.op.unary.f32", sf, Some(Attr::ReadNone), false);
            let (op, at) = (m.i32(83), m.cast(pre, Cast::Bitcast, place, f32t));
            m.call(body, unary, vec![op, at]);
        }
        if but == But::Stores {
            let store = m.function("dx.op.storeVertexOutput.i32", s4, Some(Attr::NoUnwind), false);
            m.call(body, store, vec![k0, t, k0]);
        }
        let at = match but {
            But::PlaceCarried => r,
            But::PlaceOfFirst => a,
            _ => place,
        };
        let s = m.call(body, sample, vec![k62, at, k0]);
        let x = m.extract(body, s, 1);
        let x = m.bin(body, Bin::Xor, x, k3);
        let next = m.bin(body, Bin::Add, n, k1);
        let to = match but {
            But::Swapped => m.select(body, found, r, x),
            But::Turned => {
                let differ = m.bin(body, Bin::Xor, found, yes);
                m.select(body, differ, r, x)
            }
            _ => m.select(body, found, x, r),
        };
        if but == But::Turned {
            let end = m.cmp(body, pred::IUGE, next, cap);
            let leaves = m.select(body, both, one, end);
            let leaves = m.bin(body, Bin::Or, leaves, end);
            m.terminate(body, Term::CondBr(leaves, exit, body));
        } else {
            let not_one = m.bin(body, Bin::Xor, one, yes);
            let stays = if but == But::LeavesEarly { not_one } else { m.select(body, both, not_one, yes) };
            let more = m.cmp(body, pred::IULT, next, cap);
            let stays = if but == But::NoCap { stays } else { m.bin(body, Bin::And, stays, more) };
            m.terminate(body, Term::CondBr(stays, body, exit));
        }
        m.set_phi(n, vec![(k0, pre), (next, body)]);
        m.set_phi(r, vec![(old, pre), (to, body)]);
        let last = m.bin(exit, Bin::Add, to, k1);
        match but {
            But::CounterReadAfter => {
                m.bin(exit, Bin::Add, next, k1);
            }
            But::OldReadAfter => {
                m.bin(exit, Bin::Add, r, k1);
            }
            _ => {}
        }
        m.terminate(exit, Term::Ret);
        (m, last)
    }

    fn lanes(m: &Module, last: V) -> Vec<(u32, u32)> {
        let some = std::array::from_fn(|l| (l % 5 != 3).then_some(64 + l as u32));
        let full = std::array::from_fn(|l| Some(l as u32));
        ticket_sim::run(m, &[full, some], &[vec![0, 1]], last).expect("runs")
    }

    fn reads(m: &Module) -> usize {
        m.blocks.iter().flat_map(|b| &b.body).filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.contains("ReadLaneFirst"))).count()
    }

    #[test]
    fn a_waterfall_of_still_work_is_the_work_once_and_the_plant_is_caught() {
        for but in [But::Nothing, But::Turned] {
            let (off, last) = program(but);
            let want = lanes(&off, last);
            assert!(want.len() > 32 && want.iter().all(|&(t, v)| v != t + 1001), "the loop gives every thread its sample: {want:?}");
            let (mut on, last) = program(but);
            assert_eq!(on.waterfalls_flat(false), 1, "{but:?}");
            assert_eq!((reads(&off), reads(&on)), (2, 0));
            assert!(on.blocks[1].phis.is_empty() && matches!(on.blocks[1].term, Some(Term::Br(2))));
            assert_eq!(lanes(&on, last), want, "{but:?}");
            assert_eq!(on.waterfalls_flat(false), 0, "nothing is left to do");
            // must fail: the value from before the loop in place of the sample
            let (mut plant, last) = program(but);
            assert_eq!(plant.waterfalls_flat(true), 1);
            let got = lanes(&plant, last);
            assert!(got.iter().zip(&want).all(|(a, b)| a != b), "the planted form was not caught: {but:?}");
        }
    }

    #[test]
    fn any_other_loop_is_left_as_it_was() {
        use But::*;
        for but in [
            Swapped, ImplicitLevel, Derivative, Stores, PlaceCarried, PlaceOfFirst, OtherWord, SmallCap, NoCap, LeavesEarly, CounterReadAfter,
            OldReadAfter,
        ] {
            let (mut m, _) = program(but);
            let text = |m: &Module| format!("{:?} {:?}", m.blocks, m.insts);
            let was = text(&m);
            assert_eq!(m.waterfalls_flat(false), 0, "{but:?}");
            assert_eq!(text(&m), was, "{but:?}");
        }
    }

    #[test]
    fn the_switch_is_off_unset_and_keyed_only_when_on() {
        for off in [None, Some(""), Some("0"), Some(" off "), Some("No"), Some("false")] {
            assert!(!on_word(off), "{off:?}");
            assert_eq!(crate::key_value("LARP_WATERFALL_FLAT", off.map(Into::into)), None, "{off:?}");
        }
        assert!(on_word(Some("1")));
        assert_eq!(crate::key_value("LARP_WATERFALL_FLAT", Some("1".into())), Some("1".into()), "must fail: on is keyed");
        assert!(crate::SWITCHES.contains(&"LARP_WATERFALL_FLAT"));
        assert!(crate::switched_sources().iter().any(|s| s.0 == "LARP_WATERFALL_FLAT"));
        TEST.set(Some((false, false)));
        assert!(!program(But::Nothing).0.waterfall_flat_now());
        // (on, outside a mesh program: nothing)
        TEST.set(Some((true, false)));
        assert!(!program(But::Nothing).0.waterfall_flat_now());
        TEST.set(None);
    }
}
