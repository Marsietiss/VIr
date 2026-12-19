//! `LARP_CUT2_0144=1` (PRO2 shader-cut2): for the pixel program `01444918b01f75f2` only.
//!
//! The program ends `discard(xor C, true)` followed by its `storeOutput`s, and the values it
//! stores are built under EXEC-emulating selects on `C` (`select C, x, old`, `and a, C`).
//! A lane that reaches those stores has `C` true (it would be discarded otherwise, and a
//! discarded lane's outputs are never written), so wherever a select or `and` on `C` is read
//! only by lane-local arithmetic that ends in a store placed after that discard in the same
//! block, it is the value it gives for `C` true: `x`, `a` (and `select D, x, y` is `y`). No
//! cross-lane, memory, phi or branch reader is ever crossed, so every written output is bit
//! for bit what it was. The dead pass then drops the `old` chains. Off, nothing here runs.

use super::{Bin, Module, Op, Term, V};

/// The program the switch is for (its own hash, as the logs name it).
pub(crate) const HASH: u64 = 0x0144_4918_b01f_75f2;

const STORE_OUTPUT: i64 = 5;
const DISCARD: i64 = 82;

#[cfg(test)]
thread_local! {
    /// For tests on this thread: the switch, whatever the environment says.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether `LARP_CUT2_0144=1` (read once).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_CUT2_0144").is_ok_and(|v| v.trim() == "1"))
}

/// Whether the switch acts on the program of hash `h`.
pub(crate) fn acts(h: u64) -> bool {
    h == HASH && on()
}

/// The translation key: the program it acts on takes a tag and this file's code in its key;
/// every other digest is `d` as it was.
pub(crate) fn keyed(h: u64, d: [u8; 32]) -> [u8; 32] {
    if !acts(h) {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_CUT2_0144 v1");
    k.update(include_str!("cut2_0144.rs").as_bytes());
    *k.finalize().as_bytes()
}

impl Module {
    fn cut2_dx_op(&self, f: u32, args: &[V]) -> Option<i64> {
        if !self.funcs[f as usize].name.starts_with("dx.op.") {
            return None;
        }
        let V::Const(c) = *args.first()? else { return None };
        match self.consts[c as usize].1 {
            super::Const::Int(k) => Some(k),
            _ => None,
        }
    }

    fn cut2_is_true(&self, v: V) -> bool {
        self.int_k(v) == Some((1, 1))
    }

    /// Runs the pass when the current program is the one; the number of values replaced.
    pub(crate) fn cut2_0144(&mut self) -> usize {
        if !acts(crate::emit::by_hash::current_hash()) {
            return 0;
        }
        self.cut2_fold_after_discard()
    }

    /// The pass itself (any program; [`Module::cut2_0144`] gates it).
    pub(crate) fn cut2_fold_after_discard(&mut self) -> usize {
        let n = self.insts.len();
        // readers of each instruction: Some(i) an instruction, None a terminator
        let mut users: Vec<Vec<Option<u32>>> = vec![Vec::new(); n];
        let mut place = vec![(usize::MAX, usize::MAX); n];
        for (b, block) in self.blocks.iter().enumerate() {
            for (pos, &i) in block.phis.iter().chain(block.body.iter()).enumerate() {
                place[i as usize] = (b, pos);
                super::for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        users[j as usize].push(Some(i));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(j), _, _)) = block.term {
                users[j as usize].push(None);
            }
        }
        let mut replaced = 0;
        for b in 0..self.blocks.len() {
            let phis = self.blocks[b].phis.len();
            let body = self.blocks[b].body.clone();
            for (k, &d) in body.iter().enumerate() {
                let Op::Call(f, args) = &self.insts[d as usize].op else { continue };
                if self.cut2_dx_op(*f, args) != Some(DISCARD) || args.len() != 2 {
                    continue;
                }
                let dead = args[1];
                let V::Inst(x) = dead else { continue };
                let live = match self.insts[x as usize].op {
                    Op::Bin(Bin::Xor, c, t) if self.cut2_is_true(t) => c,
                    Op::Bin(Bin::Xor, t, c) if self.cut2_is_true(t) => c,
                    _ => continue,
                };
                let after = phis + k;
                // 0 unknown, 1 output-only, 2 not
                let mut memo = vec![0u8; n];
                let mut swaps: Vec<(u32, V)> = Vec::new();
                for i in 0..n as u32 {
                    let to = match self.insts[i as usize].op {
                        Op::Select(c, t, _) if c == live => t,
                        Op::Select(c, _, e) if c == dead => e,
                        Op::Bin(Bin::And, a, c) if c == live && self.cut2_i1(a) => a,
                        Op::Bin(Bin::And, c, a) if c == live && self.cut2_i1(a) => a,
                        _ => continue,
                    };
                    if place[i as usize].0 == usize::MAX {
                        continue;
                    }
                    if self.cut2_output_only(i, b, after, &users, &place, &mut memo) {
                        swaps.push((i, to));
                    }
                }
                for (i, to) in swaps {
                    for u in users[i as usize].clone().into_iter().flatten() {
                        self.replace_operand(V::Inst(u), V::Inst(i), to);
                    }
                    replaced += 1;
                }
                if replaced > 0 {
                    return replaced;
                }
            }
        }
        replaced
    }

    fn cut2_i1(&self, v: V) -> bool {
        Some(self.type_of(v)) == self.ty_i1
    }

    /// Whether every reader of instruction `i` (transitively) is lane-local arithmetic ending
    /// in a `storeOutput` of block `b` placed after position `after` (its discard).
    fn cut2_output_only(
        &self,
        i: u32,
        b: usize,
        after: usize,
        users: &[Vec<Option<u32>>],
        place: &[(usize, usize)],
        memo: &mut [u8],
    ) -> bool {
        match memo[i as usize] {
            1 => return true,
            2 => return false,
            _ => {}
        }
        memo[i as usize] = 2; // cycles (phis only) are refused
        let readers = &users[i as usize];
        let mut ok = !readers.is_empty();
        for &u in readers {
            if !ok {
                break;
            }
            let Some(u) = u else {
                ok = false;
                break;
            };
            let (ub, upos) = place[u as usize];
            ok = match &self.insts[u as usize].op {
                Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => {
                    self.cut2_output_only(u, b, after, users, place, memo)
                }
                Op::Call(f, args) => match self.cut2_dx_op(*f, args) {
                    Some(STORE_OUTPUT) => ub == b && upos > after && args.get(4) == Some(&V::Inst(i)),
                    Some(op) if (6..=56).contains(&op) || op == 130 || op == 131 => {
                        self.cut2_output_only(u, b, after, users, place, memo)
                    }
                    _ => false,
                },
                _ => false,
            };
        }
        memo[i as usize] = if ok { 1 } else { 2 };
        ok
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Bin, Module, Op, Term, V, pred};

    /// main: x, y inputs; c = x < y; s = select c, x, y; m = fmad-like (FMax) s;
    /// q = select c, x, y read by a quad op (cross-lane: kept); discard(xor c, true);
    /// storeOutput(s'), storeOutput(m).
    fn program(store_before: bool) -> (Module, V, V, V, V) {
        let mut m = Module::default();
        let b = m.new_block();
        let (f32t, i32t, i8t, i1t, void) = (m.float(), m.int(32), m.int(8), m.int(1), m.void());
        let input_ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        m.ptr(input_ty);
        let input = m.function("dx.op.loadInput.f32", input_ty, Some(Attr::ReadNone), false);
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        m.ptr(bin_ty);
        let fmax = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let quad_ty = m.func_ty(f32t, vec![i32t, f32t, i32t]);
        m.ptr(quad_ty);
        let quad = m.function("dx.op.quadReadLaneAt.f32", quad_ty, Some(Attr::NoUnwind), false);
        let disc_ty = m.func_ty(void, vec![i32t, i1t]);
        m.ptr(disc_ty);
        let discard = m.function("dx.op.discard", disc_ty, Some(Attr::NoUnwind), false);
        let store_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
        m.ptr(store_ty);
        let store = m.function("dx.op.storeOutput.f32", store_ty, Some(Attr::NoUnwind), false);
        let (k4, k0, k5, k35, k82, k122) = (m.i32(4), m.i32(0), m.i32(5), m.i32(35), m.i32(82), m.i32(122));
        let (c0, c1, undef) = (m.i8(0), m.i8(1), m.i32(0));
        let x = m.call(b, input, vec![k4, k0, k0, c0, undef]);
        let y = m.call(b, input, vec![k4, k0, k0, c1, undef]);
        let c = m.cmp(b, pred::OLT, x, y);
        let s = m.select(b, c, x, y);
        let mx = m.call(b, fmax, vec![k35, s, y]);
        let q = m.select(b, c, y, x);
        let qr = m.call(b, quad, vec![k122, q, k0]);
        let t = m.bool(true);
        let dead = m.bin(b, Bin::Xor, c, t);
        if store_before {
            m.call(b, store, vec![k5, k0, k0, c0, s]);
        }
        m.call(b, discard, vec![k82, dead]);
        if !store_before {
            m.call(b, store, vec![k5, k0, k0, c0, s]);
        }
        m.call(b, store, vec![k5, k0, k0, c1, mx]);
        m.call(b, store, vec![k5, k0, k0, c1, qr]);
        m.terminate(b, Term::Ret);
        (m, x, s, mx, q)
    }

    fn store_args(m: &Module) -> Vec<V> {
        m.blocks[0]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, a) if m.funcs[*f as usize].name.starts_with("dx.op.storeOutput") => Some(a[4]),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn cut2_0144_folds_selects_read_only_by_stores_after_the_discard() {
        let (mut m, x, s, mx, q) = program(false);
        assert_eq!(m.cut2_fold_after_discard(), 1);
        let args = store_args(&m);
        assert_eq!(args[0], x, "the stored select is its live value");
        assert_eq!(args[1], mx, "the FMax is kept, now reading x");
        let V::Inst(mi) = mx else { panic!() };
        assert!(matches!(&m.insts[mi as usize].op, Op::Call(_, a) if a[1] == x));
        // the select read by the quad op stays
        let V::Inst(qi) = q else { panic!() };
        assert!(matches!(m.insts[qi as usize].op, Op::Select(..)));
        let _ = s;
    }

    #[test]
    fn cut2_0144_keeps_a_select_stored_before_the_discard() {
        let (mut m, _, s, _, _) = program(true);
        assert_eq!(m.cut2_fold_after_discard(), 0);
        assert_eq!(store_args(&m)[0], s);
    }

    #[test]
    fn cut2_0144_is_off_by_default_and_only_for_its_hash() {
        super::TEST_ON.set(Some(false));
        assert!(!super::acts(super::HASH));
        let d = [7u8; 32];
        assert_eq!(super::keyed(super::HASH, d), d);
        super::TEST_ON.set(Some(true));
        assert!(super::acts(super::HASH));
        assert!(!super::acts(super::HASH ^ 1));
        assert_eq!(super::keyed(super::HASH ^ 1, d), d);
        assert_ne!(super::keyed(super::HASH, d), d);
        let _guard = crate::emit::by_hash::enter_hash(super::HASH ^ 1);
        let (mut m, _, s, _, _) = program(false);
        assert_eq!(m.cut2_0144(), 0, "another program is untouched");
        assert_eq!(store_args(&m)[0], s);
        super::TEST_ON.set(None);
    }
}
