//! `LARP_ROW_JOINS` (CARD-NATIVE-1): neighbouring dwords of one buffer record read by one read,
//! where the record's own alignment proves that they stay neighbours.
//!
//! The translation reads a dword at byte `p` of a view that begins `shift` bytes into its host
//! view at `min(max(p, p + shift), LAST)` (`Lower::shifted_form`, `Shader::op`), dword by
//! dword. `LARP_VIEW_BASES` (`bitcode/bases.rs`) joins such reads where the record's place has
//! a proved upper bound; an index read from memory has none, and most records of the mesh and
//! the many-run compute programs are picked by one. Here no bound is asked for. Let `a` be a
//! multiple of `2^k` and `d < 2^k`. Then for EVERY `a`:
//!
//! - `a + d` never carries past 2^32 (the low `k` bits of `a` are 0), so the dwords of one
//!   aligned piece of `2^k` bytes are neighbours whatever the index holds;
//! - where `a + d + shift` does not carry, `a + shift` does not either, and the dword is read
//!   at `a + shift + d`, or past every view (a read there gives 0) in both forms;
//! - where it does carry, `a + d >= 2^32 - shift` and, a host shift being at most
//!   [`CONSTANTS_REACH`] (below 2^31), both forms read past every view: 0.
//!
//! So the piece is read at `min(max(a, a + shift), LAST - ROOM) + d`, one place, and
//! [`Module::coalesce_raw_loads`] makes one read of it. `same_place` is that comparison,
//! tried below over every edge. As there, this needs a host that answers each dword past a
//! view's end on its own with 0 (NVIDIA, `lower/wide.rs`); on any other host nothing is done.
//!
//! Reads of one block only, with no write between them (`coalesce_raw_loads`'s regions).

use std::collections::{BTreeMap, HashSet};

use super::{Bin, Module, Op, V};
use crate::emit::shader::CONSTANTS_REACH;

/// Where a piece past every view is read: below the clamp of every raw read (`Shader::op`), so
/// that a place made here is not taken for one of those, and past every view.
const PAST: u32 = 0x7fff_ffc0 - 0x2000;
const _: () = assert!(PAST as u64 >= CONSTANTS_REACH);
const _: () = assert!(CONSTANTS_REACH < 1 << 31);
/// A read takes four dwords at most: a piece is no larger.
const PIECE_BITS: u32 = 4;
/// Values looked at for one place before its alignment is given up.
const STEPS: u32 = 2048;

/// What [`Module::row_joins`] found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Found {
    /// Raw reads of read-only views met.
    pub seen: usize,
    /// Those that went into a neighbour's.
    pub joined: usize,
    /// Reads made of several.
    pub pieces: usize,
}

struct Read {
    pos: usize,
    inst: u32,
    /// The constant of its place, and its bytes.
    offset: u32,
    bytes: u32,
}

impl Module {
    /// The pass. `plant`: every place made is one dword too far (the tests' must-fail control).
    pub(crate) fn row_joins(&mut self, plant: bool) -> Found {
        let mut found = Found::default();
        let Some(binary) = self.funcs.iter().position(|f| f.name == "dx.op.binary.i32").map(|i| i as u32) else { return found };
        let count = |m: &Module| m.blocks.iter().flat_map(|b| &b.body).filter(|&&i| m.raw_srv_load(i).is_some()).count();
        found.seen = count(self);
        let mut places: HashSet<V> = HashSet::new();
        for block in 0..self.blocks.len() {
            // (handle, base, shift) and the piece of the record: its reads
            type Key = (V, Option<V>, Option<V>, u32, u32);
            let mut groups: BTreeMap<Key, Vec<Read>> = BTreeMap::new();
            for (pos, &inst) in self.blocks[block].body.iter().enumerate() {
                let Some((_, args, _)) = self.raw_srv_load(inst) else { continue };
                let [_, handle, index, _, mask, _] = args else { continue };
                let bytes = match self.int_k(*mask) {
                    Some((8, 1)) => 4,
                    Some((8, 3)) => 8,
                    Some((8, 7)) => 12,
                    _ => continue,
                };
                let Some(place) = self.raw_clamp(*index) else { continue };
                let Some((place, shift)) = self.shifted_place(place) else { continue };
                if !self.host_shift(shift, 0) {
                    continue;
                }
                let Some((mut base, mut offset)) = self.raw_addr_base_offset(place) else { continue };
                // (sums of constants one on another: all modulo 2^32, as the places are)
                for _ in 0..8 {
                    let Some(b) = base else { break };
                    let Some((inner, k)) = self.raw_addr_base_offset(b) else { break };
                    if inner == Some(b) {
                        break;
                    }
                    (base, offset) = (inner, offset.wrapping_add(k));
                }
                let bits = base.map_or(PIECE_BITS, |b| self.place_zeros(b)).min(PIECE_BITS);
                // (a piece of one dword joins nothing; a read over a piece's end is left)
                if bits < 3 || offset % 4 != 0 || (offset & ((1 << bits) - 1)) + bytes > 1 << bits {
                    continue;
                }
                groups.entry((*handle, base, Some(shift), bits, offset >> bits)).or_default().push(Read { pos, inst, offset, bytes });
            }
            let mut before: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
            for ((_, base, shift, bits, _), reads) in groups {
                // Two places at least (the same dword read twice is another pass's).
                if reads.iter().all(|r| r.offset == reads[0].offset) {
                    continue;
                }
                let Some(shift) = shift else { continue };
                // (made only here: a program with nothing to join keeps its bytes)
                let i32_ty = self.int(32);
                let (op_min, op_max, past) = (self.i32(40), self.i32(39), self.i32(PAST));
                // The piece's own first byte, aligned: `a` of the proof.
                let first = reads.iter().map(|r| r.offset).min().unwrap_or(0);
                debug_assert!(reads.iter().all(|r| r.offset - (first >> bits << bits) + r.bytes <= 1 << bits));
                let pos = reads.iter().map(|r| r.pos).min().unwrap_or(0);
                let mut made: Vec<u32> = Vec::new();
                let mut make = |m: &mut Module, op: Op| {
                    let id = m.insts.len() as u32;
                    m.insts.push(super::Inst { ty: i32_ty, op });
                    made.push(id);
                    V::Inst(id)
                };
                // The first read's place, `a + d0`: what is after it in the piece does not carry
                // either, and the proof holds for it as for `a`.
                let start = match (base, first) {
                    (Some(b), 0) => b,
                    (Some(b), k) => {
                        let k = self.i32(k);
                        make(self, Op::Bin(Bin::Add, b, k))
                    }
                    (None, k) => self.i32(k),
                };
                let sum = make(self, Op::Bin(Bin::Add, start, shift));
                let start = make(self, Op::Call(binary, vec![op_max, start, sum]));
                let place = make(self, Op::Call(binary, vec![op_min, start, past]));
                before.entry(pos).or_default().extend(made);
                places.insert(place);
                found.pieces += 1;
                for r in reads {
                    let offset = r.offset - first + if plant { 4 } else { 0 };
                    let at = if offset == 0 {
                        place
                    } else {
                        let k = self.i32(offset);
                        let id = self.insts.len() as u32;
                        self.insts.push(super::Inst { ty: i32_ty, op: Op::Bin(Bin::Add, place, k) });
                        // (at the piece's first read: the joined read stands there)
                        before.entry(pos).or_default().push(id);
                        V::Inst(id)
                    };
                    if let Op::Call(_, args) = &mut self.insts[r.inst as usize].op {
                        args[2] = at;
                    }
                }
            }
            if before.is_empty() {
                continue;
            }
            let old = std::mem::take(&mut self.blocks[block].body);
            let mut body = Vec::with_capacity(old.len() + before.values().map(Vec::len).sum::<usize>());
            for (pos, id) in old.into_iter().enumerate() {
                if let Some(ids) = before.remove(&pos) {
                    body.extend(ids);
                }
                body.push(id);
            }
            self.blocks[block].body = body;
        }
        if !places.is_empty() {
            self.coalesce_raw_loads(Some(&places));
            found.joined = found.seen - count(self);
        }
        found
    }

    /// Low bits of the i32 `v` that are 0 for every input: as [`Module::low_zeros`], and over
    /// joins and the integer multiply-adds. A join met again while its own bits are worked out
    /// (a loop's) bounds nothing: every rule here gives at least the least of its inputs or of
    /// its constants, so the least over the other ways in holds round the loop too.
    fn place_zeros(&self, v: V) -> u32 {
        let mut left = STEPS;
        let bits = self.zeros_under(v, &mut Vec::new(), &mut left);
        if left == 0 { 0 } else { bits }
    }

    fn zeros_under(&self, v: V, joins: &mut Vec<u32>, left: &mut u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return if k as u32 == 0 { 32 } else { (k as u32).trailing_zeros() };
        }
        let V::Inst(i) = v else { return 0 };
        if *left == 0 {
            return 0;
        }
        *left -= 1;
        if joins.len() > 64 {
            *left = 0;
            return 0;
        }
        match &self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                let (op, a, b) = (*op, *a, *b);
                match op {
                    Bin::Shl => match self.int_k(b) {
                        Some((32, k)) if k < 32 => (self.zeros_under(a, joins, left) + k as u32).min(32),
                        _ => 0,
                    },
                    Bin::Mul => (self.zeros_under(a, joins, left) + self.zeros_under(b, joins, left)).min(32),
                    Bin::And => self.zeros_under(a, joins, left).max(self.zeros_under(b, joins, left)),
                    Bin::Add | Bin::Sub | Bin::Or | Bin::Xor => self.zeros_under(a, joins, left).min(self.zeros_under(b, joins, left)),
                    _ => 0,
                }
            }
            Op::Select(_, t, f) => {
                let (t, f) = (*t, *f);
                self.zeros_under(t, joins, left).min(self.zeros_under(f, joins, left))
            }
            Op::Phi(ways) => {
                if joins.contains(&i) {
                    return 32;
                }
                joins.push(i);
                let mut bits = 32;
                for &(x, _) in ways {
                    bits = bits.min(self.zeros_under(x, joins, left));
                    if bits == 0 {
                        break;
                    }
                }
                joins.pop();
                bits
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let op = args.first().and_then(|&o| self.int_k(o)).map(|k| k.1);
                match (name, op, args.as_slice()) {
                    // IMax, IMin, UMax, UMin: one of the two
                    ("dx.op.binary.i32", Some(37..=40), &[_, a, b]) => self.zeros_under(a, joins, left).min(self.zeros_under(b, joins, left)),
                    // IMad, UMad
                    ("dx.op.tertiary.i32", Some(48 | 49), &[_, a, b, c]) => {
                        let product = (self.zeros_under(a, joins, left) + self.zeros_under(b, joins, left)).min(32);
                        product.min(self.zeros_under(c, joins, left))
                    }
                    _ => 0,
                }
            }
            _ => 0,
        }
    }
}

/// Tests, the model of the two forms: where dword `a + d` of a view shifted by `shift` is read
/// before (`.0`) and in the piece that begins at `a` (`.1`), and whether the two are one byte
/// or both past every view.
#[cfg(test)]
fn same_place(a: u32, shift: u32, d: u32) -> (u64, u64, bool) {
    let p = a.wrapping_add(d);
    let own = u64::from(p.max(p.wrapping_add(shift)).min(0x7fff_ffc0));
    let shared = u64::from(a.max(a.wrapping_add(shift)).min(PAST)) + u64::from(d);
    (own, shared, own == shared || (own >= CONSTANTS_REACH && shared >= CONSTANTS_REACH))
}

#[cfg(test)]
mod tests {
    use super::super::bases::tests::{Kit, kit};
    use super::super::{Term, pred};
    use super::*;
    use crate::emit::shader::SLOT_SHIFTS;

    /// The model over every edge of the address range: equal for every first dword `a` and
    /// every later dword of its piece, for every shift a host writes; and not where the piece
    /// is not aligned (why the alignment is asked for) nor for a shift past the views' reach.
    #[test]
    fn a_piece_is_read_at_the_same_bytes_for_every_place() {
        let reach = CONSTANTS_REACH as u32;
        let mut near = Vec::new();
        for edge in [0u32, 1 << 16, reach, PAST, 0x7fff_ffc0, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff - reach, 0xffff_ffff] {
            for n in 0..64u32 {
                near.extend([edge.wrapping_sub(n * 4) & !3, edge.wrapping_add(n * 4) & !3]);
            }
        }
        let mut shifts: Vec<u32> = near.iter().map(|&n| n & !15).filter(|&n| n <= reach).collect();
        shifts.extend([0, 4, 8, 12]);
        let mut tried = 0u64;
        for bits in [3u32, 4] {
            for &a in &near {
                for &shift in &shifts {
                    let mut d = 4;
                    while (a & ((1 << bits) - 1)) + d < 1 << bits {
                        let (own, shared, same) = same_place(a, shift, d);
                        assert!(same, "a {a:#x} shift {shift:#x} dword {d}: {own:#x} / {shared:#x}");
                        tried += 1;
                        d += 4;
                    }
                }
            }
        }
        assert!(tried > 100_000, "{tried}");
        // Must fail: the inputs the two conditions keep out do differ.
        assert!(!same_place(0xffff_fffc, 0, 4).2, "a piece that is not aligned carries");
        assert!(!same_place(0x100, 0xffff_ff00 - 4, 8).2, "a shift no host writes");
    }

    /// How the record's place is made of the index read from memory.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Place {
        /// `index * 48`
        Aligned,
        /// `index * 12`: known to 4 bytes only
        Packed,
        /// A loop's: 32 before it, 16 more every time round
        Loop,
        /// A loop's: 32 before it, 4 more every time round
        Creep,
    }

    /// A record picked by any dword of memory, five of its dwords read, a write, and a sixth.
    fn built(place: Place, slot: u32) -> Kit {
        let mut k = kit(slot);
        let (k0, k4, k32) = (k.m.i32(0), k.m.i32(4), k.m.i32(32));
        let shift = k.dword(0, k.table, k4);
        let word = k.dword(0, k.data, k0);
        let (body, end) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(0, Term::Br(body));
        let i32t = k.m.int(32);
        let base = match place {
            Place::Aligned | Place::Packed => {
                let stride = k.m.i32(if place == Place::Aligned { 48 } else { 12 });
                k.m.bin(body, Bin::Mul, word, stride)
            }
            Place::Loop | Place::Creep => {
                let p = k.m.phi(body, i32t);
                let step = k.m.i32(if place == Place::Loop { 16 } else { 4 });
                let next = k.m.bin(body, Bin::Add, p, step);
                k.m.set_phi(p, vec![(k32, 0), (next, body)]);
                p
            }
        };
        let read: Vec<V> = [4, 0, 12, 16, 24].iter().map(|&c| k.field(body, base, shift, c)).collect();
        for v in read {
            k.out(body, v);
        }
        // (20 after a write: not joined to 16)
        let late = k.field(body, base, shift, 20);
        k.out(body, late);
        if matches!(place, Place::Loop | Place::Creep) {
            let c = k.m.cmp(body, pred::EQ, word, k0);
            k.m.terminate(body, Term::CondBr(c, end, body));
        } else {
            k.m.terminate(body, Term::Br(end));
        }
        k.m.terminate(end, Term::Ret);
        k
    }

    fn run(place: Place, slot: u32, plant: bool) -> (Kit, Found) {
        let mut k = built(place, slot);
        let found = k.m.row_joins(plant);
        (k, found)
    }

    #[test]
    fn an_aligned_record_of_any_index_gets_one_read_a_piece() {
        for place in [Place::Aligned, Place::Loop] {
            let (k, found) = run(place, u32::from(SLOT_SHIFTS), false);
            // 0, 4 and 12 with the dword between; 16 and 24 with the one between; 20 on its own
            assert_eq!((found.joined, found.pieces), (3, 2), "{place:?} {found:?}");
            assert_eq!(k.masks().iter().filter(|&&m| m != 1).copied().collect::<Vec<_>>(), vec![15, 7], "{place:?} {:?}", k.masks());
            k.m.write();
        }
    }

    /// The planted fault moves the reads: the form it writes is not the pass's.
    #[test]
    fn the_planted_form_differs() {
        let table = u32::from(SLOT_SHIFTS);
        assert_eq!(run(Place::Aligned, table, false).0.m.write(), run(Place::Aligned, table, false).0.m.write());
        assert_ne!(run(Place::Aligned, table, false).0.m.write(), run(Place::Aligned, table, true).0.m.write());
    }

    /// Must fail: a place known to four bytes only, or a shift of another table, is left.
    #[test]
    fn an_unaligned_record_keeps_its_reads() {
        let table = u32::from(SLOT_SHIFTS);
        for (place, slot) in [(Place::Packed, table), (Place::Creep, table), (Place::Aligned, table - 1)] {
            let (k, found) = run(place, slot, false);
            assert_eq!((found.joined, found.pieces), (0, 0), "{place:?} {found:?}");
            assert!(k.masks().iter().all(|&m| m == 1));
            assert!(k.m.write() == built(place, slot).m.write(), "a program with nothing to join keeps its bytes");
        }
    }
}
