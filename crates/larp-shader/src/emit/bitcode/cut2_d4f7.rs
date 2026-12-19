//! `LARP_CUT2_D4F7` (shader-cut2, pixel program d4f7cbbbf181e452 only; off by default).
//!
//! The program is a material-blend pass: per pixel it reads material ids (`sampleLevel`),
//! then each material's 128-byte record (`rawBufferLoad`), then the textures the record
//! names. 98 of its 101 texture reads sit 6 to 8 dependent memory reads deep. The guest
//! computes the same reads in both arms of a per-pixel branch (`|x| < 0.7`), so the
//! translation holds them twice, one copy per arm (77 groups, 183 duplicate reads and heap
//! handles in the shipped translation). A warp whose pixels take both arms runs the
//! whole dependent chain twice, one arm after the other.
//!
//! This pass hoists such twins: reads that are the same read (same dx operation on a
//! read-only heap view, same sampler, same address: equal by value numbering over pure
//! instructions) in blocks none of which dominates another are made once at the end of
//! their nearest common dominator, and every twin's uses take that one read. Repeated in
//! rounds: once the material-id reads are one, the record reads after them become twins.
//!
//! Why the bits are the same: it is the same read (same view, same place, the address made
//! again of the same pure operations on the same values), and no write of this program lies
//! between the end of the dominator and any twin (`memory_regions`, as `load_spec`; or the
//! program's only writes are its outputs and stores through UAV views of the heap, which
//! never change what a read-only heap view returns in the same draw: the argument of
//! `latency.rs` LARP_LOOP_PREFETCH=2 (b)). Form 1: every path leaving the dominator reaches
//! a twin before the program ends, so the read is made for exactly the lanes that made it
//! before: nothing speculative. Form 2 also takes a group some path passes by when a block
//! dominating the new place reads the same view and sampler (by value number): the extra
//! read is of a view the program reads on every path anyway, bounded by D3D12 (`load_spec`'s
//! proof); its result is unused on that path. Only reads without
//! implicit derivatives (`lat_read`: sampleLevel, sampleGrad, loads, gathers), and no
//! derivative, wave or quad operation is value-numbered (their value depends on the lanes
//! that run them), so helper lanes and quads are untouched.
//!
//! CUT2-MARCH (in game, 18 Dec): form 1 was much SLOWER (2.84/3.21 -> 5.76 ms). Its three
//! 5-twin record reads (vec4 at +320/+384/+400) went up ~2,100 IR lines, above the material
//! layers' texture reads, so 12 more registers stay live across the heavy part (lower
//! occupancy in a latency-bound program). Forms 3 and 4 are form 1 with that limited, as two
//! separate in-game candidates. 3: only a group with a short region between the new place and
//! its twins (at most [`SHORT_SPAN`] instructions and [`SHORT_READS`] reads; in d4f7: the +320
//! and +384 record reads, 95/100 instructions with 7/10 reads; not +400, 319 with 40, nor
//! +1520, 821 with 35). 4: only a group whose read keeps one component (one register), whatever
//! lies between (in d4f7: +1520). Measured regions with no read at all: none.

use std::collections::{HashMap, HashSet};

use super::opt::Effect;
use super::{Inst, Module, Op, Term, V};

/// The one program this pass is for.
pub(crate) const HASH: u64 = 0xd4f7_cbbb_f181_e452;

/// The form for value `v` of `LARP_CUT2_D4F7`: unset/`0`/other off; `1` twins every path out
/// of their dominator reaches (nothing speculative); `2` also twins some path passes by, when
/// a block dominating theirs reads the same view and sampler (`load_spec`'s proof that the
/// extra read is harmless); `3` form 1 where a short region lies between ([`SHORT_SPAN`],
/// [`SHORT_READS`]); `4` form 1 for one-component reads only, whatever lies between.
pub(crate) fn parse_rounds(v: Option<&str>) -> u32 {
    match v.map(str::trim).and_then(|s| s.parse::<u32>().ok()) {
        Some(f @ 1..=4) => f,
        _ => 0,
    }
}

/// Form 3: the most instructions and reads between the new place and the twins.
const SHORT_SPAN: usize = 128;
const SHORT_READS: usize = 10;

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
    *R.get_or_init(|| parse_rounds(std::env::var("LARP_CUT2_D4F7").ok().as_deref()))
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
    k.update(format!("LARP_CUT2_D4F7:{r}").as_bytes());
    let text = crate::key_text(include_str!("cut2_d4f7.rs"));
    k.update(&(text.len() as u64).to_le_bytes());
    k.update(text.as_bytes());
    k.update(crate::key_text(include_str!("latency.rs")).as_bytes());
    *k.finalize().as_bytes()
}

/// Pure dx operations value-numbered (the same result for the same operands in any lane
/// and any control flow). Derivatives (dx op 83 to 86) share `dx.op.unary.` and are left out.
const NUMBERED: &[&str] = &[
    "dx.op.unary.", "dx.op.binary.", "dx.op.tertiary.", "dx.op.quaternary.", "dx.op.unaryBits.", "dx.op.binaryWithCarryOrBorrow.",
    "dx.op.binaryWithTwoOuts.", "dx.op.dot2.", "dx.op.dot3.", "dx.op.dot4.", "dx.op.legacyF32ToF16", "dx.op.legacyF16ToF32",
    "dx.op.makeDouble.", "dx.op.splitDouble.", "dx.op.isSpecialFloat.", "dx.op.bitcast", "dx.op.cbufferLoad", "dx.op.createHandle",
    "dx.op.annotateHandle", "dx.op.getDimensions", "dx.op.loadInput.",
];

/// `LARP_CUT2_D4F7_SAY`: each refused group and why, on stderr (offline dumps).
fn say(what: &str, r: u32, n: usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("LARP_CUT2_D4F7_SAY").is_some()) {
        eprintln!("cut2_d4f7: group {r} ({n} twins): {what}");
    }
}

impl Module {
    /// Runs the pass for the current program; the reads made once in place of twins.
    pub(super) fn cut2_d4f7(&mut self) -> u32 {
        self.cut2_d4f7_rounds(rounds_for(crate::emit::by_hash::current_hash()))
    }

    /// Up to 256 groups made one (each call of the round makes one), in form `form`.
    pub(super) fn cut2_d4f7_rounds(&mut self, form: u32) -> u32 {
        let mut total = 0;
        for _ in 0..if form == 0 { 0 } else { 256 } {
            let m = self.cut2_twins_round(form);
            if m == 0 {
                break;
            }
            total += m;
        }
        total
    }

    /// Whether `i` is a texture, typed or raw buffer store through a view from the heap
    /// (which a store can only be through as a UAV).
    fn cut2_heap_uav_store(&self, i: u32) -> bool {
        // textureStore, bufferStore, rawBufferStore
        if !matches!(self.lat_dx(i), Some(67 | 69 | 140)) {
            return false;
        }
        let Op::Call(_, args) = &self.insts[i as usize].op else { return false };
        let Some(V::Inst(a)) = args.get(1).copied() else { return false };
        if self.lat_dx(a) != Some(216) {
            return false;
        }
        let Op::Call(_, h) = &self.insts[a as usize].op else { return false };
        matches!(h.get(1).copied(), Some(V::Inst(src)) if self.lat_dx(src) == Some(218))
    }

    fn cut2_numbered_call(&self, f: u32) -> bool {
        let name = &self.funcs[f as usize].name;
        NUMBERED.iter().any(|p| name.starts_with(p))
    }

    /// Whether `i` is a derivative (dx op 81 to 86: LOD and the four derivatives).
    fn cut2_lane_math(&self, i: u32) -> bool {
        matches!(self.lat_dx(i), Some(81..=86))
    }

    /// Value numbers: per instruction its class representative (the first instruction of the
    /// same kind on the same numbered operands), `None` for one not numbered.
    fn cut2_numbers(&self, effects: &[Effect], order: &[usize]) -> Vec<Option<u32>> {
        let mut rep: Vec<Option<u32>> = vec![None; self.insts.len()];
        let mut table: HashMap<String, u32> = HashMap::new();
        for &b in order {
            for &i in &self.blocks[b].body {
                let op = &self.insts[i as usize].op;
                let numbered = match op {
                    Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
                    Op::Call(f, _) => {
                        (self.lat_read(i).is_some() || (effects[*f as usize] == Effect::Pure && self.cut2_numbered_call(*f)))
                            && !self.cut2_lane_math(i)
                    }
                    _ => false,
                };
                if !numbered {
                    continue;
                }
                let mut op = op.clone();
                super::opt::map_operands(&mut op, |v| match v {
                    V::Inst(j) => V::Inst(rep.get(j as usize).copied().flatten().unwrap_or(j)),
                    v => v,
                });
                let key = format!("{:?}|{:?}", self.insts[i as usize].ty, op);
                rep[i as usize] = Some(*table.entry(key).or_insert(i));
            }
        }
        rep
    }

    /// One step: the first group of twin reads (program order) made once in their common dominator.
    pub(super) fn cut2_twins_round(&mut self, form: u32) -> u32 {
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
        let ncd = |mut a: usize, b: usize| {
            while !dominates(a, b) {
                a = idom[a];
            }
            a
        };
        let regions = self.memory_regions(&tree, &effects);
        let exit_region = |m: &Module, b: usize| {
            m.blocks[b].body.iter().rev().find(|&&i| m.class(&effects, i) == Effect::Writes).map_or(regions[b], |&i| n + i as usize)
        };
        let home = self.lat_homes();
        let rep = self.cut2_numbers(&effects, &tree.order);
        // per block, the numbers of the views and samplers its reads take
        let mut views: Vec<HashSet<u32>> = vec![HashSet::new(); n];
        let number = |v: V| match v {
            V::Inst(j) => rep.get(j as usize).copied().flatten().unwrap_or(j),
            _ => u32::MAX,
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in &blk.body {
                if let Some((h, s)) = self.lat_read(i) {
                    views[b].insert(number(h));
                    if let Some(s) = s {
                        views[b].insert(number(s));
                    }
                }
            }
        }
        // the reads still used (a twin made one earlier leaves the others unused until the
        // dead pass)
        let mut used: HashSet<u32> = HashSet::new();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                super::for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        used.insert(j);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                used.insert(c);
            }
        }
        // whether the program's only writes are its outputs and stores through UAV views of the
        // heap: then no write of it changes what a read of a read-only heap view returns (D3D12
        // gives no order between a UAV store and a texture or SRV read in one draw; the views
        // are apart: `latency.rs` LARP_LOOP_PREFETCH=2 (b)), and the memory checks are moot
        let readonly_world = self.blocks.iter().flat_map(|b| &b.body).all(|&i| {
            self.class(&effects, i) != Effect::Writes || matches!(self.lat_dx(i), Some(5)) || self.cut2_heap_uav_store(i)
        });
        let mut groups: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut firsts: Vec<u32> = Vec::new();
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                let Some((h, s)) = self.lat_read(i) else { continue };
                if !self.lat_heap_view(h, false) || s.is_some_and(|s| !self.lat_heap_view(s, true)) {
                    continue;
                }
                let Some(r) = rep[i as usize] else { continue };
                if !used.contains(&i) {
                    continue;
                }
                let g = groups.entry(r).or_default();
                if g.is_empty() {
                    firsts.push(r);
                }
                g.push(i);
            }
        }
        for r in firsts {
            let members = &groups[&r];
            if members.len() < 2 {
                continue;
            }
            let blocks: Vec<usize> = members.iter().map(|&i| home[i as usize]).collect();
            if blocks.iter().any(|&b| b == usize::MAX) {
                continue;
            }
            let d = blocks[1..].iter().fold(blocks[0], |a, &b| ncd(a, b));
            // a twin in the dominator itself: left to the ordinary passes
            if blocks.contains(&d) {
                say("a twin in the dominator", r, members.len());
                continue;
            }
            // no write between the end of `d` and any twin
            let clean = members.iter().zip(&blocks).all(|(&i, &b)| {
                let pos = self.blocks[b].body.iter().position(|&j| j == i).unwrap_or(0);
                !self.blocks[b].body[..pos].iter().any(|&j| self.class(&effects, j) == Effect::Writes) && regions[b] == exit_region(self, d)
            });
            if !clean && !readonly_world {
                say("a write between", r, members.len());
                continue;
            }
            // every path out of `d` reaches a twin before the program ends (nothing speculative)
            let stop: HashSet<usize> = blocks.iter().copied().collect();
            let mut seen = vec![false; n];
            let mut stack: Vec<usize> = Vec::new();
            let succ = |t: Option<Term>| -> Vec<usize> {
                match t {
                    Some(Term::Br(x)) => vec![x],
                    Some(Term::CondBr(_, x, y)) => vec![x, y],
                    _ => Vec::new(),
                }
            };
            stack.extend(succ(self.blocks[d].term));
            let mut escapes = None;
            while let Some(b) = stack.pop() {
                if stop.contains(&b) || seen[b] {
                    continue;
                }
                seen[b] = true;
                let s = succ(self.blocks[b].term);
                if s.is_empty() {
                    escapes = Some(b);
                    break;
                }
                stack.extend(s);
            }
            // form 2: a read some path would not make, of a view and sampler a block above reads
            let proven = |v: V| (0..n).any(|x| views[x].contains(&number(v)) && !stop.contains(&x) && dominates(x, d));
            let (h, s) = self.lat_read(members[0]).expect("a read");
            let speculative_ok = form == 2 && proven(h) && s.is_none_or(|s| proven(s));
            if let Some(e) = escapes.filter(|_| !speculative_ok) {
                say(&format!("a path out of the dominator reaches no twin (d {d} {:?}, twins in {blocks:?}, out at {e} {:?} of {n})", self.blocks[d].term, self.blocks[e].term), r, members.len());
                continue;
            }
            // forms 3 and 4: the one read's live range must not cross a heavy part
            if form >= 3 {
                let (mut span, mut reads) = (0usize, 0usize);
                let mut count = |body: &[u32]| {
                    span += body.len();
                    reads += body.iter().filter(|&&j| self.lat_read(j).is_some()).count();
                };
                for (x, _) in seen.iter().enumerate().filter(|p| *p.1) {
                    count(&self.blocks[x].body);
                }
                for (&i, &b) in members.iter().zip(&blocks) {
                    let pos = self.blocks[b].body.iter().position(|&j| j == i).unwrap_or(0);
                    count(&self.blocks[b].body[..pos]);
                }
                let mut comps: HashSet<u32> = HashSet::new();
                for inst in &self.insts {
                    if let Op::Extract(V::Inst(x), k) = inst.op
                        && members.contains(&x)
                    {
                        comps.insert(k);
                    }
                }
                let ok = if form == 3 { span <= SHORT_SPAN && reads <= SHORT_READS } else { comps.len() <= 1 };
                if !ok {
                    say(&format!("a heavy part between ({span} instructions, {reads} reads, {} components)", comps.len()), r, members.len());
                    continue;
                }
                say(&format!("light enough ({span} instructions, {reads} reads, {} components)", comps.len()), r, members.len());
            }
            // the read made again at the end of `d` from the first twin's address
            let home = self.lat_homes();
            let mut made: HashMap<u32, V> = HashMap::new();
            let mut list: Vec<Inst> = Vec::new();
            let base = self.insts.len() as u32;
            let first = members[0];
            let ok = self.lat_copy(&effects, V::Inst(first), &|x: usize| dominates(x, d), &home, &HashMap::new(), &mut made, &mut list, base, true, false, false);
            let Some(V::Inst(new)) = ok else {
                say("address not made of values above", r, members.len());
                continue;
            };
            // nothing lane-dependent made again (`lat_copy` takes no wave or quad operation)
            if list.iter().any(|x| matches!(&x.op, Op::Call(_, args) if args.first().and_then(|&a| self.int_value(a)).is_some_and(|k| (81..=86).contains(&k)))) {
                continue;
            }
            say("made one", r, members.len());
            let start = self.insts.len();
            self.insts.extend(list);
            let ids: Vec<u32> = (start as u32..self.insts.len() as u32).collect();
            self.blocks[d].body.extend(&ids);
            let olds: HashSet<u32> = members.iter().copied().collect();
            for u in 0..start {
                super::opt::map_operands(&mut self.insts[u].op, |v| match v {
                    V::Inst(x) if olds.contains(&x) => V::Inst(new),
                    v => v,
                });
            }
            // one group a call: the numbers are made again (the next twins may read this one)
            return members.len() as u32;
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut2_d4f7_parse_and_gate() {
        for v in [None, Some(""), Some("0"), Some("x"), Some("16"), Some("-1")] {
            assert_eq!(parse_rounds(v), 0, "{v:?}");
        }
        assert_eq!(parse_rounds(Some("1")), 1);
        assert_eq!(parse_rounds(Some(" 2 ")), 2);
        assert_eq!(parse_rounds(Some("3")), 3);
        assert_eq!(parse_rounds(Some("4")), 4);
        assert_eq!(parse_rounds(Some("5")), 0);
        TEST_ROUNDS.set(Some(2));
        assert_eq!(rounds_for(HASH), 2);
        assert_eq!(rounds_for(HASH ^ 1), 0);
        assert_eq!(rounds_for(0xde41d84ca748cc29), 0);
        let d = [7u8; 32];
        assert_ne!(keyed(HASH, d), d, "the switched program's key must change");
        assert_eq!(keyed(HASH ^ 1, d), d, "another program's key changed");
        TEST_ROUNDS.set(Some(0));
        assert_eq!(rounds_for(HASH), 0);
        assert_eq!(keyed(HASH, d), d, "off: the key must be as it was");
        TEST_ROUNDS.set(None);
    }

    /// The title's programs (not in the repository): `LARP_CUT2_DIR` or the shader-cut folder.
    fn container(name: &str) -> Option<Vec<u8>> {
        let dir = std::env::var("LARP_CUT2_DIR").unwrap_or_else(|_| "builds/shader-cut".into());
        std::fs::read(format!("{dir}/{name}.cdxil")).ok()
    }

    fn translated(c: &[u8], rounds: u32) -> Vec<u8> {
        TEST_ROUNDS.set(Some(rounds));
        let t = crate::emit::translate(c).expect("translate").dxil;
        TEST_ROUNDS.set(None);
        t
    }

    /// Off: the translation is the one without the pass; on: only d4f7cbbb's changes.
    #[test]
    fn cut2_d4f7_changes_only_its_program() {
        let Some(d4f7) = container("d4f7cbbbf181e452") else {
            eprintln!("no d4f7cbbbf181e452.cdxil: skipped");
            return;
        };
        let off = translated(&d4f7, 0);
        assert_eq!(off, translated(&d4f7, 0), "the translation is not deterministic");
        let on = translated(&d4f7, 1);
        assert_ne!(on, off, "form 1 made nothing one in d4f7cbbb");
        let spec = translated(&d4f7, 2);
        assert_ne!(spec, off, "form 2 made nothing one in d4f7cbbb");
        eprintln!("d4f7cbbb: {} bytes off, {} form 1, {} form 2", off.len(), on.len(), spec.len());
        for other in ["de41d84ca748cc29", "3b8e20bfbc47af72", "01444918b01f75f2", "1d4d2029c33ad76f"] {
            if let Some(c) = container(other) {
                assert_eq!(translated(&c, 2), translated(&c, 0), "{other} changed");
            }
        }
    }
}
