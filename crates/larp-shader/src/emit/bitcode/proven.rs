//! What `LARP_PROVEN_READS` proves of a module (upstream larpcity/larp #550,
//! ExzoTikStyle, c3b32ce1, GPL-3.0-or-later; [`super::super::ports::proven_reads`]): addresses whose
//! alignment keeps a read inside one 64 KiB page of the title's memory, and writes that cannot
//! reach a raw buffer. Reached only with the switch on.

use super::{Bin, Module, Op, TypeDef, V};

/// The largest alignment told: sixteen dwords, the longest scalar load.
const MOST: u32 = 64;

impl Module {
    /// Whether `words` dwords from byte `lo` (the low word of an address) lie in one 64 KiB page
    /// of the memory directory: a span of up to sixteen dwords aligned to its own size divides
    /// the page, also at the end of the address space.
    pub(crate) fn single_page(&self, lo: V, words: u8) -> bool {
        let bytes = 4 * u32::from(words);
        if let Some((32, address)) = self.int_k(lo) {
            return (address & 0xFFFF) + u64::from(bytes) <= 0x1_0000;
        }
        self.known_align(lo, 12, &mut Vec::new()) >= bytes
    }

    /// A power of two that divides the integer `v` (1 to [`MOST`]), from the operations that
    /// make it, `depth` of them deep. A join that comes back to itself is given up.
    fn known_align(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> u32 {
        if let Some((_, k)) = self.int_k(v) {
            return if k == 0 { MOST } else { 1 << k.trailing_zeros().min(MOST.trailing_zeros()) };
        }
        let V::Inst(i) = v else { return 1 };
        if depth == 0 {
            return 1;
        }
        let next = depth - 1;
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Shl, x, y) => {
                let of = self.known_align(*x, next, visiting);
                let by = self.shift_count(*y).min(6);
                (of << by).min(MOST)
            }
            Op::Bin(Bin::And, x, y) => {
                self.known_align(*x, next, visiting).max(self.known_align(*y, next, visiting))
            }
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, x, y) | Op::Select(_, x, y) => {
                self.known_align(*x, next, visiting).min(self.known_align(*y, next, visiting))
            }
            Op::Bin(Bin::Mul, x, y) => {
                (self.known_align(*x, next, visiting) * self.known_align(*y, next, visiting)).min(MOST)
            }
            Op::Phi(from) if !from.is_empty() && !visiting.contains(&i) => {
                visiting.push(i);
                let of = from.iter().map(|&(x, _)| self.known_align(x, next, visiting)).min().unwrap_or(1);
                visiting.pop();
                of
            }
            // the unsigned maximum and minimum: one of the two
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && matches!(self.int_k(args[0]), Some((_, 39 | 40))) =>
            {
                self.known_align(args[1], next, visiting).min(self.known_align(args[2], next, visiting))
            }
            _ => 1,
        }
    }

    /// A shift's count where it is known, 0 otherwise: the lowering masks each of the console's
    /// with 31 (`And(6, 31)`), which is folded only when the module is cleaned up.
    fn shift_count(&self, v: V) -> u64 {
        if let Some((_, k)) = self.int_k(v) {
            return k;
        }
        let V::Inst(i) = v else { return 0 };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::And, x, y) => match (self.int_k(*x), self.int_k(*y)) {
                (Some((_, x)), Some((_, y))) => x & y,
                _ => 0,
            },
            _ => 0,
        }
    }

    /// Whether instruction `i`, one that writes, cannot change what a raw buffer holds nor order
    /// reads of it: a write of the group's memory, or of an output of the shader. (A barrier, a
    /// discard, a UAV's store and anything else is not told apart.)
    pub(super) fn writes_beside_buffers(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(at, _) | Op::AtomicRmw(_, at, _) | Op::CmpXchg(at, ..) => {
                matches!(self.types[self.type_of(*at).0 as usize], TypeDef::Ptr(_, 3))
            }
            Op::Call(f, _) => {
                let name = &self.funcs[*f as usize].name;
                ["dx.op.storeOutput.", "dx.op.storeVertexOutput.", "dx.op.storePrimitiveOutput."]
                    .iter()
                    .any(|prefix| name.starts_with(prefix))
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::census;
    use super::super::opt::{DEAD, DOM_LOADS, FOLD, REUSE, WIDE};
    use super::super::{Attr, Bin, Rmw, Term, V, pred};
    use super::*;
    use crate::emit::ports::with_proven_reads;
    use crate::emit::shader::Shader;

    const BOTH: u32 = 9;
    const BARRIER: i64 = 80;
    const FLAT_THREAD_ID: i64 = 96;
    const WAVE_LANE_INDEX: i64 = 111;
    const WAVE_READ_FIRST: i64 = 118;

    fn lane(s: &mut Shader) -> V {
        let (e, i32t) = (s.entry, s.t.i32);
        s.op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[])
    }

    #[test]
    fn one_page_is_told_by_the_alignment_alone() {
        let mut s = Shader::new(false);
        let (e, x) = (s.entry, lane(&mut s));
        for words in [2u8, 4, 8, 16] {
            let bytes = 4 * u32::from(words);
            // known addresses: up to the page's last span, and none over its end
            let (last, over) = (s.m.i32(0x1_0000 - bytes), s.m.i32(0x1_0004 - bytes));
            assert!(s.m.single_page(last, words) && !s.m.single_page(over, words), "{words}");
            let top = s.m.i32(0u32.wrapping_sub(bytes));
            assert!(s.m.single_page(top, words), "{words} at the end of the low word");
            // aligned to the span's size: shifted, masked, multiplied, with such a constant added
            let by = s.m.i32(bytes.trailing_zeros());
            let shifted = s.m.bin(e, Bin::Shl, x, by);
            let mask = s.m.i32(!(bytes - 1));
            let masked = s.m.bin(e, Bin::And, x, mask);
            let size = s.m.i32(bytes);
            let times = s.m.bin(e, Bin::Mul, x, size);
            let next = s.m.bin(e, Bin::Add, shifted, size);
            let least = s.op(e, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[shifted, masked]);
            for v in [shifted, masked, times, next, least] {
                assert!(s.m.single_page(v, words), "{words}: {v:?}");
            }
            // half of it, a dword more, and nothing known
            let less = s.m.i32(bytes.trailing_zeros() - 1);
            let half = s.m.bin(e, Bin::Shl, x, less);
            let four = s.m.i32(4);
            let off = s.m.bin(e, Bin::Add, shifted, four);
            let down = s.m.bin(e, Bin::LShr, shifted, four);
            let some = s.op(e, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[shifted, x]);
            for v in [half, off, down, some, x] {
                assert!(!s.m.single_page(v, words), "{words}: {v:?}");
            }
        }
    }

    #[test]
    fn a_loop_s_address_is_not_told_and_a_join_s_is_the_least_of_its_ways() {
        let mut s = Shader::new(false);
        let (e, x, i32t) = (s.entry, lane(&mut s), s.t.i32);
        let (a, b, j) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
        let (zero, four, five) = (s.m.i32(0), s.m.i32(4), s.m.i32(5));
        let c = s.m.cmp(e, pred::EQ, x, zero);
        s.m.terminate(e, Term::CondBr(c, a, b));
        let of16 = s.m.bin(a, Bin::Shl, x, four);
        let of32 = s.m.bin(b, Bin::Shl, x, five);
        s.m.terminate(a, Term::Br(j));
        s.m.terminate(b, Term::Br(j));
        let p = s.m.phi(j, i32t);
        s.m.set_phi(p, vec![(of16, a), (of32, b)]);
        assert!(s.m.single_page(p, 4) && !s.m.single_page(p, 8));
        let q = s.m.phi(j, i32t);
        let k = s.m.i32(64);
        let on = s.m.bin(j, Bin::Add, q, k);
        s.m.set_phi(q, vec![(of32, a), (on, j)]);
        assert!(!s.m.single_page(q, 4), "a value that comes back to itself is given up");
    }

    /// What stands between two reads.
    #[derive(Clone, Copy, Debug)]
    enum Between {
        Nothing,
        LdsStore,
        LdsAtomic,
        Output,
        Barrier,
        UavStore,
        Discard,
    }

    /// Two one-dword reads of a root view at bytes `at` with `between` in the middle, cleaned
    /// up with `passes`: the raw loads left, and their dwords.
    fn reads_over(between: Between, at: [u32; 2], passes: u32) -> (usize, usize) {
        let pixel = matches!(between, Between::Output | Between::Discard);
        let mut s = Shader::new(pixel);
        s.lds_dwords = 4;
        let (e, t) = (s.entry, s.t.i32);
        let h = s.root_srv_handle(1);
        let sink = s.root_uav_handle(2);
        let x = s.m.i32(3);
        let mut got = Vec::new();
        for (n, byte) in at.into_iter().enumerate() {
            if n == 1 {
                match between {
                    Between::Nothing => {}
                    Between::LdsStore | Between::LdsAtomic => {
                        let lds = s.lds();
                        let p = s.m.element(e, lds, x);
                        if matches!(between, Between::LdsStore) {
                            s.m.store(e, p, x);
                        } else {
                            s.m.atomic(e, Rmw::Add, p, x);
                        }
                    }
                    Between::Output => {
                        let (void, zero, column, one) = (s.t.void, s.m.i32(0), s.m.i8(0), s.m.f32(1.0f32.to_bits()));
                        s.op(e, "storeOutput.f32", Attr::NoUnwind, void, 5, &[zero, zero, column, one]);
                    }
                    Between::Barrier => {
                        let (void, mode) = (s.t.void, s.m.i32(BOTH));
                        s.op(e, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
                    }
                    Between::UavStore => store(&mut s, sink, 64, x),
                    Between::Discard => {
                        let (void, yes) = (s.t.void, s.m.bool(true));
                        s.op(e, "discard", Attr::NoUnwind, void, 82, &[yes]);
                    }
                }
            }
            let (byte, iu, one, align) = (s.m.i32(byte), s.m.undef(t), s.m.i8(1), s.m.i32(4));
            let r = s.op(e, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, byte, iu, one, align]);
            let f = s.m.extract(e, r, 0);
            got.push(s.m.cast(e, super::super::Cast::Bitcast, f, t));
        }
        for (n, v) in got.into_iter().enumerate() {
            store(&mut s, sink, 4 * n as u32, v);
        }
        s.m.terminate(e, Term::Ret);
        s.m.optimise(passes);
        let c = census::census(&s.m);
        (c.raw_loads, c.raw_dwords)
    }

    fn store(s: &mut Shader, sink: V, byte: u32, v: V) {
        let (e, t, void) = (s.entry, s.t.i32, s.t.void);
        let (byte, iu, one, align) = (s.m.i32(byte), s.m.undef(t), s.m.i8(1), s.m.i32(4));
        s.op(e, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[sink, byte, iu, v, v, v, v, one, align]);
    }

    /// The switch's on and off path: reads are joined, and made once, over a write of the
    /// group's memory or of an output, and over nothing else that writes.
    #[test]
    fn raw_reads_join_over_writes_beside_buffers_alone() {
        use Between::*;
        const JOIN: u32 = FOLD | REUSE | DEAD | WIDE;
        const ONCE: u32 = FOLD | REUSE | DEAD | DOM_LOADS;
        for on in [false, true] {
            with_proven_reads(on, || {
                for between in [Nothing, LdsStore, LdsAtomic, Output, Barrier, UavStore, Discard] {
                    let over = match between {
                        Nothing => true,
                        LdsStore | LdsAtomic | Output => on,
                        Barrier | UavStore | Discard => false,
                    };
                    let left = if over { (1, 2) } else { (2, 2) };
                    assert_eq!(reads_over(between, [16, 20], JOIN), left, "{between:?}, on {on}: joined");
                    let left = if over { (1, 1) } else { (2, 2) };
                    assert_eq!(reads_over(between, [16, 16], ONCE), left, "{between:?}, on {on}: made once");
                }
            });
        }
    }

    /// A program as `Shader::pair_lanes` hands it over, with its wave counter; `flat`: it asks
    /// for its console thread index.
    fn paired(flat: bool) -> Shader {
        let mut s = Shader::new(false);
        s.lds_dwords = 1;
        let (lds, e, t) = (s.lds(), s.entry, s.t.i32);
        let sink = s.root_uav_handle(2);
        let x = if flat { s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, t, 96, &[]) } else { lane(&mut s) };
        let _ = (sink, s.m.bin(e, Bin::Add, x, x));
        s.m.terminate(e, Term::Ret);
        s.m.pair_lanes(Some((lds, 0, BOTH))).expect("paired");
        s.m.fault().expect("well formed");
        s
    }

    fn counts(m: &Module) -> (usize, usize, usize) {
        let all = || m.blocks.iter().flat_map(|b| &b.body);
        (
            all().filter(|&&i| matches!(m.insts[i as usize].op, Op::Store(..))).count(),
            all().filter(|&&i| matches!(m.insts[i as usize].op, Op::AtomicRmw(..))).count(),
            all().filter(|&&i| m.dx_code(i) == Some(BARRIER)).count(),
        )
    }

    #[test]
    fn a_paired_wave_takes_a_number_only_when_asked_and_by_one_lane() {
        for flat in [false, true] {
            let off = with_proven_reads(false, || paired(flat));
            assert_eq!((off.m.blocks.len(), counts(&off.m)), (1, (1, 1, 1)), "off: every thread zeroes and adds");
        }
        let none = with_proven_reads(true, || paired(false));
        assert_eq!((none.m.blocks.len(), counts(&none.m)), (1, (0, 0, 0)), "no index asked: no counter");
        let s = with_proven_reads(true, || paired(true));
        let m = &s.m;
        assert_eq!(counts(m), (1, 1, 1));
        let Some(Term::CondBr(V::Inst(zeroes), clear, meet)) = m.blocks[s.entry].term else { panic!("no branch around the zeroing") };
        let Op::Cmp(pred::EQ, V::Inst(thread), _) = m.insts[zeroes as usize].op else { panic!("thread 0") };
        assert_eq!(m.dx_code(thread), Some(FLAT_THREAD_ID));
        assert!(m.blocks[clear].body.iter().any(|&i| matches!(m.insts[i as usize].op, Op::Store(..))));
        assert!(m.blocks[meet].body.iter().any(|&i| m.dx_code(i) == Some(BARRIER)));
        let Some(Term::CondBr(V::Inst(adds), add, join)) = m.blocks[meet].term else { panic!("no branch around the add") };
        let Op::Cmp(pred::EQ, V::Inst(first), _) = m.insts[adds as usize].op else { panic!("the first lane") };
        assert_eq!(m.dx_code(first), Some(WAVE_LANE_INDEX));
        assert!(m.blocks[add].body.iter().any(|&i| matches!(m.insts[i as usize].op, Op::AtomicRmw(..))));
        assert!(m.blocks[join].body.iter().any(|&i| m.dx_code(i) == Some(WAVE_READ_FIRST)));
    }
}
