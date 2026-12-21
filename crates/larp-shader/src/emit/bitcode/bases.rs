//! `LARP_VIEW_BASES` (DRAW-TIME-1): the place of a buffer view's record is worked out once,
//! and the reads of the record take it plus a constant.
//!
//! The translation reads dword `c` of the record at byte `base` of a view that begins `shift`
//! bytes into its host view at `min(max(base + c, base + c + shift), LAST)`
//! (`Lower::shifted_form`, `Shader::op`): two sums, a maximum and a minimum for every dword.
//! Where the base is known to be small, every dword of the record is read instead at
//! `min(max(base, base + shift), LAST - ROOM) + c`: one place for the record, and a constant
//! the card adds in the read itself. [`same_place`] is that comparison. The two are the same
//! byte, or both lie past every view (which ends by [`CONSTANTS_REACH`]), where a read gives
//! 0, for
//! - every base and offset with `base + c < 2^31` ([`Module::umax`] proves it; a base it
//!   knows no bound for keeps its reads as they were),
//! - every shift the host writes: 0, 4, 8 or 12 for a view of the heap
//!   ([`SLOT_SHIFTS`]), or the offset of a view read in place, 16 times 28 bits, at most
//!   [`CONSTANTS_REACH`] (`shader.rs` `BYTES_IN_HEAP`). The shift must be seen to come from
//!   there ([`Module::host_shift`]); any other value keeps its reads.
//!
//! With the second part ([`crate::emit::xcost::LOADS_BASE_JOINS`]) neighbouring dwords of one
//! record read in one block are then read by one read of up to four ([`Module::coalesce_raw_loads`]).
//! That needs a host that answers each dword past a view's end on its own with 0, as NVIDIA
//! does (`lower/wide.rs`); on any other host the second part does nothing.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::{Bin, Cast, Const, Module, Op, V};
use crate::emit::shader::{CONSTANTS_REACH, ROOT_CBV_SPACE, SLOT_SHIFTS};

/// The clamp of every raw read's place (`Shader::op`).
const LAST: u32 = 0x7fff_ffc0;
/// The bytes of a record its base may be followed by: dwords further on keep their own place.
const ROOM: u32 = 0x2000;
const _: () = assert!((LAST - ROOM) as u64 >= CONSTANTS_REACH);
/// The most a base and its offset may come to.
const TOP: u64 = 0x7fff_ffff;

/// What [`Module::view_bases`] found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Found {
    /// Raw reads of read-only views met.
    pub seen: usize,
    /// Those now read at a record's place plus a constant.
    pub based: usize,
    /// Places made.
    pub bases: usize,
    /// Those kept because no bound of their base is known, or their shift is not the host's.
    pub unproved: usize,
    /// Reads that went into a neighbour's.
    pub joined: usize,
}

struct Read {
    block: usize,
    pos: usize,
    inst: u32,
    offset: u32,
}

impl Module {
    /// The pass. `join`: neighbouring dwords too. `plant`: every place made is one dword too
    /// far (the must-fail control of the tests).
    pub(crate) fn view_bases(&mut self, join: bool, plant: bool) -> Found {
        let mut found = Found::default();
        let Some(binary) = self.funcs.iter().position(|f| f.name == "dx.op.binary.i32").map(|i| i as u32) else { return found };
        let tree = self.dominator_tree();
        let mut memo: HashMap<V, u64> = HashMap::new();
        let mut groups: BTreeMap<(Option<V>, Option<V>), Vec<Read>> = BTreeMap::new();
        for &block in &tree.order {
            for (pos, &inst) in self.blocks[block].body.iter().enumerate() {
                let Some((_, args, _)) = self.raw_srv_load(inst) else { continue };
                let Some(&index) = args.get(2) else { continue };
                found.seen += 1;
                let Some(place) = self.raw_clamp(index) else { continue };
                let (place, shift) = match self.shifted_place(place) {
                    Some((p, s)) => (p, Some(s)),
                    None => (place, None),
                };
                let Some((base, offset)) = self.raw_addr_base_offset(place) else { continue };
                if base.is_none() && shift.is_none() {
                    continue; // a constant place
                }
                let bound = base.map_or(0, |b| self.umax(b, &mut memo, 0)) + u64::from(offset) + 16;
                if bound > TOP || offset + 16 > ROOM || shift.is_some_and(|s| !self.host_shift(s, 0)) {
                    found.unproved += 1;
                    continue;
                }
                groups.entry((base, shift)).or_default().push(Read { block, pos, inst, offset });
            }
        }
        // Nothing to save where the place itself is all that is read.
        groups.retain(|_, reads| reads.iter().any(|r| r.offset != reads[0].offset) || (reads[0].offset != 0 && reads.len() > 1));
        if groups.is_empty() {
            return found;
        }
        let dominators = |mut b: usize| {
            let mut up = vec![b];
            while b != 0 && tree.idom[b] != usize::MAX && tree.idom[b] != b {
                b = tree.idom[b];
                up.push(b);
            }
            up
        };
        let i32_ty = self.int(32);
        let (op_min, op_max, limit) = (self.i32(40), self.i32(39), self.i32(LAST - ROOM));
        let mut before: BTreeMap<(usize, usize), Vec<u32>> = BTreeMap::new();
        let mut places: HashSet<V> = HashSet::new();
        for ((base, shift), reads) in groups {
            // The block every read's way goes through, nearest to them: what the place is made
            // of is above every read, so above (or in) it.
            let mut common = dominators(reads[0].block);
            for r in &reads[1..] {
                let up: HashSet<usize> = dominators(r.block).into_iter().collect();
                common.retain(|b| up.contains(b));
            }
            let Some(&block) = common.first() else { continue };
            let pos = reads.iter().filter(|r| r.block == block).map(|r| r.pos).min().unwrap_or(self.blocks[block].body.len());
            let mut made: Vec<u32> = Vec::new();
            let mut make = |m: &mut Module, op: Op| {
                let id = m.insts.len() as u32;
                m.insts.push(super::Inst { ty: i32_ty, op });
                made.push(id);
                V::Inst(id)
            };
            let start = match (base, shift) {
                (Some(b), Some(s)) => {
                    let sum = make(self, Op::Bin(Bin::Add, b, s));
                    make(self, Op::Call(binary, vec![op_max, b, sum]))
                }
                (Some(x), None) | (None, Some(x)) => x,
                (None, None) => continue,
            };
            let place = make(self, Op::Call(binary, vec![op_min, start, limit]));
            before.entry((block, pos)).or_default().extend(made);
            places.insert(place);
            found.bases += 1;
            for r in reads {
                let offset = if plant { r.offset + 4 } else { r.offset };
                let at = if offset == 0 {
                    place
                } else {
                    let k = self.i32(offset);
                    let id = self.insts.len() as u32;
                    self.insts.push(super::Inst { ty: i32_ty, op: Op::Bin(Bin::Add, place, k) });
                    before.entry((r.block, r.pos)).or_default().push(id);
                    V::Inst(id)
                };
                if let Op::Call(_, args) = &mut self.insts[r.inst as usize].op {
                    args[2] = at;
                }
                found.based += 1;
            }
        }
        let mut blocks: BTreeMap<usize, Vec<(usize, Vec<u32>)>> = BTreeMap::new();
        for ((block, pos), ids) in before {
            blocks.entry(block).or_default().push((pos, ids));
        }
        for (block, added) in blocks {
            let old = std::mem::take(&mut self.blocks[block].body);
            let mut body = Vec::with_capacity(old.len() + added.iter().map(|a| a.1.len()).sum::<usize>());
            let mut added = added.into_iter().peekable();
            for (pos, id) in old.into_iter().enumerate() {
                if let Some((_, ids)) = added.next_if(|a| a.0 == pos) {
                    body.extend(ids);
                }
                body.push(id);
            }
            body.extend(added.flat_map(|a| a.1));
            self.blocks[block].body = body;
        }
        if join {
            let reads = |m: &Module| -> usize {
                m.blocks.iter().flat_map(|b| &b.body).filter(|&&i| m.raw_srv_load(i).is_some()).count()
            };
            let was = reads(self);
            self.coalesce_raw_loads(Some(&places));
            found.joined = was - reads(self);
        }
        found
    }

    /// `v` as `max(p, p + s)`, what `Lower::shifted_form` makes of the place `p` in a view
    /// that begins `s` bytes into its host view.
    pub(super) fn shifted_place(&self, v: V) -> Option<(V, V)> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        if self.funcs[*f as usize].name != "dx.op.binary.i32" {
            return None;
        }
        let [op, a, b] = args.as_slice() else { return None };
        if self.int_k(*op) != Some((32, 39)) {
            return None;
        }
        let of = |p: V, sum: V| -> Option<(V, V)> {
            let V::Inst(j) = sum else { return None };
            let Op::Bin(Bin::Add, x, y) = self.insts[j as usize].op else { return None };
            if x == p {
                return Some((p, y));
            }
            (y == p).then_some((p, x))
        };
        of(*a, *b).or_else(|| of(*b, *a))
    }

    /// Whether `v` is a shift the host wrote: a dword of its table of shifts, a constant below
    /// 16, the offset of a view read in place (16 times a list's dword), or one of two such.
    pub(super) fn host_shift(&self, v: V, depth: u32) -> bool {
        if let Some((32, k)) = self.int_k(v) {
            return k < 16;
        }
        let V::Inst(i) = v else { return false };
        if depth > 4 {
            return false;
        }
        match self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, x) => self.host_shift(x, depth + 1),
            Op::Extract(V::Inst(read), 0) => self.reads_shift_table(read),
            Op::Select(_, t, f) => {
                let in_place = |x: V| {
                    matches!(x, V::Inst(j) if matches!(self.insts[j as usize].op, Op::Bin(Bin::Shl, _, by) if self.int_k(by) == Some((32, 4))))
                };
                (in_place(t) && self.host_shift(f, depth + 1)) || (self.host_shift(t, depth + 1) && self.host_shift(f, depth + 1))
            }
            _ => false,
        }
    }

    /// Whether `read` is a read of the host's table of view shifts ([`SLOT_SHIFTS`]).
    fn reads_shift_table(&self, read: u32) -> bool {
        let named = |v: V, name: &str| -> Option<&[V]> {
            let V::Inst(i) = v else { return None };
            let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
            (self.funcs[*f as usize].name == name).then_some(args.as_slice())
        };
        let slot = || -> Option<bool> {
            let (_, args, _) = self.raw_srv_load(read)?;
            let annotated = named(*args.get(1)?, "dx.op.annotateHandle")?;
            let V::Const(bind) = *named(*annotated.get(1)?, "dx.op.createHandleFromBinding")?.get(1)? else { return None };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else { return None };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            // (first, last, space, class: 0 a read-only view)
            Some(field(0)? == u64::from(SLOT_SHIFTS) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        slot().unwrap_or(false)
    }
}

/// Tests, the model of the two forms: where dword `c` of the record at `base` is read through
/// a view shifted by `shift`, before (`.0`) and by this pass (`.1`), and whether the two are
/// one byte or both past every view.
#[cfg(test)]
fn same_place(base: u32, shift: u32, c: u32) -> (u64, u64, bool) {
    let p = base.wrapping_add(c);
    let own = u64::from(p.max(p.wrapping_add(shift)).min(LAST));
    let shared = u64::from(base.max(base.wrapping_add(shift)).min(LAST - ROOM)) + u64::from(c);
    (own, shared, own == shared || (own >= CONSTANTS_REACH && shared >= CONSTANTS_REACH))
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::{Attr, Term};
    use super::*;

    /// The model over every edge: equal for each base, shift and offset the pass admits, and
    /// not for a base near 2^32 (why the bound is asked for) nor for a shift no host writes.
    #[test]
    fn the_shared_place_is_the_same_byte_for_every_admitted_input() {
        let reach = CONSTANTS_REACH as u32;
        let offsets: Vec<u32> = (0..ROOM - 16).step_by(4).collect();
        let mut near = Vec::new();
        for edge in [0u32, 16, 1580 * 65_535, ROOM, reach - ROOM, reach, LAST - ROOM, LAST, 0x7fff_ffff] {
            for d in (0..64).step_by(4) {
                near.push(edge.saturating_sub(d) & !3);
                near.push(edge.saturating_add(d) & !3);
            }
        }
        let mut shifts = vec![0u32, 4, 8, 12];
        shifts.extend(near.iter().map(|&n| n & !15).filter(|&n| n <= reach));
        let mut tried = 0u64;
        for &base in &near {
            for &shift in &shifts {
                for &c in offsets.iter().step_by(97).chain([4, 8, 12, ROOM - 20].iter()) {
                    if u64::from(base) + u64::from(c) + 16 > TOP {
                        continue;
                    }
                    let (own, shared, same) = same_place(base, shift, c);
                    assert!(same, "base {base:#x} shift {shift:#x} offset {c:#x}: {own:#x} / {shared:#x}");
                    tried += 1;
                }
            }
        }
        assert!(tried > 100_000, "{tried}");
        // Must fail: the inputs the two conditions keep out do differ.
        assert!(!same_place(0xffff_fffc, 0, 8).2, "a base that wraps");
        assert!(!same_place(0x100, 0xffff_fefc, 8).2, "a shift no host writes");
    }

    pub(in super::super) struct Kit {
        pub m: Module,
        read: V,
        binary: V,
        pub table: V,
        pub data: V,
        undef: V,
        sink: V,
    }

    /// A module with the host's table of shifts and a data view, and nothing read yet.
    pub(in super::super) fn kit(slot: u32) -> Kit {
        let mut m = Module::default();
        let void = m.void();
        let (i1t, i8t, i32t) = (m.int(1), m.int(8), m.int(32));
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr]);
        let ret = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let declare = |m: &mut Module, name: &str, ret, params, attr| {
            let ty = m.func_ty(ret, params);
            m.ptr(ty);
            m.function(name, ty, Some(attr), false)
        };
        let bind = declare(&mut m, "dx.op.createHandleFromBinding", handle_ty, vec![i32t, bind_ty, i32t, i1t], Attr::ReadNone);
        let annotate = declare(&mut m, "dx.op.annotateHandle", handle_ty, vec![i32t, handle_ty, props_ty], Attr::ReadNone);
        let read = declare(&mut m, "dx.op.rawBufferLoad.i32", ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t], Attr::ReadOnly);
        let binary = declare(&mut m, "dx.op.binary.i32", i32t, vec![i32t, i32t, i32t], Attr::ReadNone);
        let sink = declare(&mut m, "dx.op.storeOutput.i32", void, vec![i32t, i32t], Attr::NoUnwind);
        let b = m.new_block();
        let (k0, k11, space, srv, no) = (m.i32(0), m.i32(11), m.i32(ROOT_CBV_SPACE), m.i8(0), m.bool(false));
        let (op_bind, op_annotate) = (m.i32(217), m.i32(216));
        let props = m.aggregate(props_ty, &[k11, k0]);
        let view = |m: &mut Module, at: u32| {
            let at = m.i32(at);
            let res = m.aggregate(bind_ty, &[at, at, space, srv]);
            let h = m.call(b, bind, vec![op_bind, res, at, no]);
            m.call(b, annotate, vec![op_annotate, h, props])
        };
        let (table, data) = (view(&mut m, slot), view(&mut m, 7));
        let undef = m.undef(i32t);
        Kit { m, read, binary, table, data, undef, sink }
    }

    impl Kit {
        pub(in super::super) fn dword(&mut self, b: usize, view: V, at: V) -> V {
            let (op, one, align) = (self.m.i32(139), self.m.i8(1), self.m.i32(4));
            let r = self.m.call(b, self.read, vec![op, view, at, self.undef, one, align]);
            self.m.extract(b, r, 0)
        }
        /// Dword `c` of the record at `base`, as the translation reads it.
        pub(in super::super) fn field(&mut self, b: usize, base: V, shift: V, c: u32) -> V {
            let (k, max, min, last) = (self.m.i32(c), self.m.i32(39), self.m.i32(40), self.m.i32(LAST));
            let p = if c == 0 { base } else { self.m.bin(b, Bin::Add, base, k) };
            let sum = self.m.bin(b, Bin::Add, p, shift);
            let at = self.m.call(b, self.binary, vec![max, p, sum]);
            let at = self.m.call(b, self.binary, vec![min, at, last]);
            self.dword(b, self.data, at)
        }
        /// A write of `v`: no read is joined across it.
        pub(in super::super) fn out(&mut self, b: usize, v: V) {
            let op = self.m.i32(5);
            self.m.call(b, self.sink, vec![op, v]);
        }
        /// The masks of the data view's reads, in order.
        pub(in super::super) fn masks(&self) -> Vec<u64> {
            let m = &self.m;
            m.blocks
                .iter()
                .flat_map(|b| &b.body)
                .filter_map(|&i| m.raw_srv_load(i).filter(|r| r.1[1] == self.data).and_then(|r| m.int_k(r.1[4])).map(|k| k.1))
                .collect()
        }
    }

    /// `(module, what the pass found)` for a record whose index is 16 bits wide (`bounded`)
    /// or any dword, its shift from the table at `slot`, its dwords read in two branches.
    fn run(bounded: bool, slot: u32, join: bool) -> (Kit, Found) {
        let mut k = kit(slot);
        let (k0, k4, k16, stride) = (k.m.i32(0), k.m.i32(4), k.m.i32(16), k.m.i32(1580));
        let shift = k.dword(0, k.table, k4);
        let word = k.dword(0, k.data, k0);
        let index = if bounded { k.m.bin(0, Bin::LShr, word, k16) } else { word };
        let base = k.m.bin(0, Bin::Mul, index, stride);
        let (left, right, end) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        let c = k.m.cmp(0, super::super::pred::EQ, word, k0);
        k.m.terminate(0, Term::CondBr(c, left, right));
        let read: Vec<V> = [240, 244, 248, 324].iter().map(|&c| k.field(left, base, shift, c)).collect();
        for v in read {
            k.out(left, v);
        }
        // (328 after a write: not joined to 324)
        let late = k.field(left, base, shift, 328);
        k.out(left, late);
        let v = k.field(right, base, shift, 12);
        k.out(right, v);
        k.m.terminate(left, Term::Br(end));
        k.m.terminate(right, Term::Br(end));
        k.m.terminate(end, Term::Ret);
        let found = k.m.view_bases(join, false);
        (k, found)
    }

    #[test]
    fn a_bounded_record_gets_one_place_and_its_neighbours_one_read() {
        let (k, found) = run(true, u32::from(SLOT_SHIFTS), false);
        assert_eq!((found.based, found.bases, found.unproved, found.joined), (6, 1, 0, 0), "{found:?}");
        assert_eq!(k.masks(), vec![1; 7]);
        k.m.write();
        let (k, found) = run(true, u32::from(SLOT_SHIFTS), true);
        assert_eq!((found.based, found.bases, found.joined), (6, 1, 2), "{found:?}");
        assert_eq!(k.masks(), vec![1, 7, 1, 1, 1], "240, 244 and 248 in one read");
        k.m.write();
    }

    /// Must fail: without a bound of the index, or with a shift of another table, nothing is done.
    #[test]
    fn an_unproved_record_keeps_its_reads() {
        for (bounded, slot) in [(false, u32::from(SLOT_SHIFTS)), (true, u32::from(SLOT_SHIFTS) - 1)] {
            let (k, found) = run(bounded, slot, true);
            assert_eq!((found.based, found.joined, found.unproved), (0, 0, 6), "{found:?}");
            assert_eq!(k.masks(), vec![1; 7]);
        }
    }
}
