//! `LARP_FAST_FP` ([`crate::emit::ports::fast_fp`]): which f32 binary operations the writer
//! gives LLVM's `fast` flags. Ported by hand from dilih 1.4.1 (RicerBoy/DropItLikeItsHot
//! b01eee1d2, `crates/larp-shader/src/emit/bitcode/fastfp.rs`, GPL-3.0-or-later), which has
//! it from vodka 0.6.1 (skuza-oss/vodka a3afc7a, `emit/bitcode.rs` `strict_fp_insts`,
//! `may_be_non_finite`; GPL-3.0-or-later) with vodka's water foam fix (0.4.0) and its strict
//! position and depth cone (0.4.x, skin Z-fighting under `DepthFunc = EQUAL`). dilih's
//! besides: the clip and cull distances are in the strict cone, and the multiply and add of
//! `LARP_FMA_SPLIT` ([`Module::keep_strict`]) keep no flags.
//!
//! Only the flags are here. dilih's switch also changes seven lowerings (the one-op f16
//! narrowing, max/min without the two-zeros test, `med3` as a clamp, the turns' sine and
//! cosine without their exact tests, the legacy multiply as a plain product): not ported.
//!
//! Not exact, by what it is: `fast` lets the host compiler reassociate, fuse, take a
//! reciprocal and assume no NaN, infinity or signed zero in the operations that carry it.
//! With the switch unset nothing here runs: the module is written as before.
//!
//! Tests only ([`crate::emit::ports::fast_fp_planted`]): the outputs' cone is left out of
//! the strict set, which the tests of the cone must catch.

use super::{Bin, Module, Op, TypeDef, V, for_each_operand, pred};

/// DXIL semantic kinds whose outputs' cones stay strict: position (3), render-target and
/// viewport array index (4, 5; vodka's list), clip and cull distance (6, 7; ours), depth,
/// depth less-equal and greater-equal (17 to 19).
pub(crate) fn strict_kind(kind: u32) -> bool {
    matches!(kind, 3..=7 | 17..=19)
}

impl Module {
    /// `LARP_FAST_FP`: `fast` on the f32 binary operations outside
    /// [`Self::strict_fp_insts`] when the module is written.
    pub fn set_fast_fp(&mut self, on: bool) {
        self.fast_fp = on;
    }

    /// The output signature ids whose backward cone stays strict ([`strict_kind`]).
    pub fn set_strict_outputs(&mut self, ids: Vec<u32>) {
        self.strict_outputs = ids;
    }

    /// Keeps `v`, an instruction, without `fast` (with `LARP_FAST_FP`); a float product it
    /// adds keeps none either.
    pub fn keep_strict(&mut self, v: V) {
        if let V::Inst(i) = v {
            self.kept_strict.push(i);
        }
    }

    /// The value of an f32 constant; `None` for anything else.
    fn fp_f32_const(&self, v: V) -> Option<f32> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                super::Const::Float(bits) if matches!(self.types[self.consts[i as usize].0.0 as usize], TypeDef::Float) => {
                    Some(f32::from_bits(bits))
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn fp_is_f32(&self, i: u32) -> bool {
        matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float)
    }

    /// Whether `v` may be an infinity or NaN by what makes it: a float quotient, `exp2`,
    /// `log2` or `rsqrt` (`dx.op.unary.f32` 21, 23, 25), or a constant that is no finite
    /// number; through `fabs`, negation (`0 - x`), selects, phis and bit casts, `depth` steps
    /// deep. (vodka's water foam fix: `log2(0) * 0.25` into `exp2` is 0 by design.)
    pub(crate) fn may_be_non_finite(&self, v: V, depth: u32) -> bool {
        match v {
            V::Const(_) => self.fp_f32_const(v).is_some_and(|x| !x.is_finite()),
            V::Inst(idx) => {
                let inst = &self.insts[idx as usize];
                match &inst.op {
                    Op::Bin(Bin::SDiv, _, _) => self.fp_is_f32(idx),
                    Op::Call(f, args) => {
                        if self.funcs[*f as usize].name != "dx.op.unary.f32" {
                            return false;
                        }
                        match args.first().and_then(|&op| self.int_value(op)) {
                            Some(21 | 23 | 25) => true,
                            Some(6) if depth > 0 => args.get(1).is_some_and(|&a| self.may_be_non_finite(a, depth - 1)),
                            _ => false,
                        }
                    }
                    Op::Bin(Bin::Sub, a, b) if depth > 0 && self.fp_is_f32(idx) && self.fp_f32_const(*a) == Some(0.0) => {
                        self.may_be_non_finite(*b, depth - 1)
                    }
                    Op::Select(_, t, f) if depth > 0 => {
                        self.may_be_non_finite(*t, depth - 1) || self.may_be_non_finite(*f, depth - 1)
                    }
                    Op::Phi(arms) if depth > 0 => arms.iter().any(|&(a, _)| self.may_be_non_finite(a, depth - 1)),
                    Op::Cast(super::Cast::Bitcast, x) if depth > 0 => self.may_be_non_finite(*x, depth - 1),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// The instructions whose f32 binary operations stay strict (no `fast`), by index:
    /// - the backward cone of every output store to [`Self::set_strict_outputs`]'s ids,
    ///   through groupshared memory (one load in the cone takes every store's value in);
    /// - the backward cone of `isSpecialFloat` and of `fcmp ord`/`uno`, so no NaN or
    ///   infinity test is folded away;
    /// - float quotients, and float sums, differences and products of an operand that
    ///   [`Self::may_be_non_finite`] (three steps);
    /// - [`Self::keep_strict`]'s, and the float products their sums read.
    pub(super) fn strict_fp_insts(&self) -> Vec<bool> {
        let mut strict = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |v: V, strict: &mut [bool], work: &mut Vec<u32>| {
            if let V::Inst(idx) = v
                && !strict[idx as usize]
            {
                strict[idx as usize] = true;
                work.push(idx);
            }
        };
        // (tests: the planted form keeps no output's cone strict)
        #[cfg(test)]
        let outputs: &[u32] = if crate::emit::ports::fast_fp_planted() { &[] } else { &self.strict_outputs };
        #[cfg(not(test))]
        let outputs: &[u32] = &self.strict_outputs;
        let mut has_stores = false;
        for blk in &self.blocks {
            for &i in &blk.body {
                let inst = &self.insts[i as usize];
                match &inst.op {
                    Op::Store(..) => has_stores = true,
                    Op::Bin(Bin::SDiv, _, _) if self.fp_is_f32(i) => strict[i as usize] = true,
                    Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b)
                        if self.fp_is_f32(i) && (self.may_be_non_finite(*a, 2) || self.may_be_non_finite(*b, 2)) =>
                    {
                        strict[i as usize] = true;
                    }
                    Op::Cmp(p, a, b) if matches!(*p, pred::ORD | pred::UNO) => {
                        mark(*a, &mut strict, &mut work);
                        mark(*b, &mut strict, &mut work);
                    }
                    Op::Call(f, args) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        if !outputs.is_empty()
                            && (name.starts_with("dx.op.storeOutput.") || name.starts_with("dx.op.storeVertexOutput."))
                            && let Some(&sig) = args.get(1)
                            && let Some(id) = self.int_value(sig)
                            && u32::try_from(id).is_ok_and(|id| outputs.contains(&id))
                            && let Some(&val) = args.get(4)
                        {
                            mark(val, &mut strict, &mut work);
                        } else if name.starts_with("dx.op.isSpecialFloat.")
                            && let Some(&val) = args.get(1)
                        {
                            mark(val, &mut strict, &mut work);
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut seeded_lds = false;
        while let Some(i) = work.pop() {
            if matches!(self.insts[i as usize].op, Op::Load(..)) && has_stores && !seeded_lds {
                seeded_lds = true;
                for blk in &self.blocks {
                    for &s in &blk.body {
                        if let Op::Store(_, val) = self.insts[s as usize].op {
                            mark(val, &mut strict, &mut work);
                        }
                    }
                }
            }
            for_each_operand(&self.insts[i as usize].op, |v| mark(v, &mut strict, &mut work));
        }
        for &i in &self.kept_strict {
            let Some(s) = strict.get_mut(i as usize) else { continue };
            *s = true;
            if let Op::Bin(Bin::Add | Bin::Sub, a, b) = self.insts[i as usize].op {
                for v in [a, b] {
                    if let V::Inst(j) = v
                        && matches!(self.insts[j as usize].op, Op::Bin(Bin::Mul, ..))
                    {
                        strict[j as usize] = true;
                    }
                }
            }
        }
        strict
    }

    /// Whether instruction `i` (a binary operation) is written with `fast`: an f32 add,
    /// subtraction, product or quotient, not in `strict`, and no negation (`0 - x`, a
    /// sign-bit flip that must stay exact).
    pub(super) fn fast_bin(&self, i: u32, strict: &[bool]) -> bool {
        let Op::Bin(op, a, _) = self.insts[i as usize].op else { return false };
        matches!(op, Bin::Add | Bin::Sub | Bin::Mul | Bin::SDiv)
            && self.fp_is_f32(i)
            && !strict[i as usize]
            && !(op == Bin::Sub && self.fp_f32_const(a) == Some(0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Cast, Module, Op, V, pred};
    use super::Bin;

    /// A module with a float input `x` (a load) in block 0.
    fn module() -> (Module, usize, V) {
        let mut m = Module::default();
        let b = m.new_block();
        let f32t = m.float();
        let g = m.global("x", f32t, 3);
        let x = m.load(b, g);
        (m, b, x)
    }

    fn index(v: V) -> usize {
        match v {
            V::Inst(i) => i as usize,
            _ => panic!("not an instruction"),
        }
    }

    #[test]
    fn plain_arithmetic_is_fast_and_negation_is_not() {
        let (mut m, b, x) = module();
        let two = m.f32(2f32.to_bits());
        let zero = m.f32(0);
        let mul = m.bin(b, Bin::Mul, x, two);
        let add = m.bin(b, Bin::Add, mul, x);
        let neg = m.bin(b, Bin::Sub, zero, add);
        let strict = m.strict_fp_insts();
        assert!(m.fast_bin(index(mul) as u32, &strict));
        assert!(m.fast_bin(index(add) as u32, &strict));
        assert!(!m.fast_bin(index(neg) as u32, &strict));
    }

    /// [`Module::hold_products`]: a product that is a factor goes through the exclusive or,
    /// right after the product; an addend, a sum and a lone product stay as they are.
    #[test]
    fn products_that_are_factors_are_held_and_others_are_not() {
        let (mut m, b, x) = module();
        let (f32t, i32t) = (m.float(), m.int(32));
        let zero = m.i32(0);
        let square = m.bin(b, Bin::Mul, x, x);
        let lone = m.bin(b, Bin::Mul, x, x);
        let sum = m.bin(b, Bin::Add, x, x);
        let fty = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        let fmad = m.function("dx.op.tertiary.f32", fty, Some(Attr::ReadNone), false);
        let op = m.i32(46);
        let r = m.call(b, fmad, vec![op, square, sum, lone]);
        assert_eq!(m.hold_products(zero, false), 1);
        let Op::Call(_, args) = &m.insts[index(r)].op else { panic!("the FMad") };
        assert!(args[2] == sum && args[3] == lone, "a factor that is a sum, and the addend");
        let held = args[1];
        let Op::Cast(Cast::Bitcast, bits) = m.insts[index(held)].op else { panic!("not held: {held:?}") };
        let Op::Bin(Bin::Xor, word, with) = m.insts[index(bits)].op else { panic!("no exclusive or") };
        assert!(with == zero && matches!(m.insts[index(word)].op, Op::Cast(Cast::Bitcast, v) if v == square));
        let place = |v: V| m.blocks[b].body.iter().position(|&i| i as usize == index(v));
        assert!(place(square) < place(word) && place(word) < place(bits) && place(bits) < place(held) && place(held) < place(lone));
        // A product of a product.
        let (mut m, b, x) = module();
        let zero = m.i32(0);
        let square = m.bin(b, Bin::Mul, x, x);
        let cube = m.bin(b, Bin::Mul, square, x);
        assert_eq!(m.hold_products(zero, false), 1);
        let Op::Bin(Bin::Mul, f, _) = m.insts[index(cube)].op else { panic!("the cube") };
        assert!(f != square);
    }

    #[test]
    fn quotients_and_arithmetic_on_possible_infinities_stay_strict() {
        let (mut m, b, x) = module();
        let one = m.f32(1f32.to_bits());
        let div = m.bin(b, Bin::SDiv, one, x);
        let after = m.bin(b, Bin::Mul, div, x);
        let f32t = m.float();
        let i32t = m.int(32);
        let fty = m.func_ty(f32t, vec![i32t, f32t]);
        let log = m.function("dx.op.unary.f32", fty, Some(Attr::ReadNone), false);
        let op = m.i32(23);
        let l = m.call(b, log, vec![op, x]);
        let quarter = m.f32(0.25f32.to_bits());
        let scaled = m.bin(b, Bin::Mul, l, quarter);
        let other = m.bin(b, Bin::Mul, x, quarter);
        let strict = m.strict_fp_insts();
        for v in [div, after, scaled] {
            assert!(strict[index(v)]);
        }
        assert!(!strict[index(other)]);
    }

    #[test]
    fn a_nan_test_keeps_its_cone() {
        let (mut m, b, x) = module();
        let two = m.f32(2f32.to_bits());
        let y = m.bin(b, Bin::Mul, x, two);
        let z = m.bin(b, Bin::Add, y, two);
        let _ = m.cmp(b, pred::UNO, z, z);
        let w = m.bin(b, Bin::Add, x, two);
        let strict = m.strict_fp_insts();
        assert!(strict[index(y)] && strict[index(z)]);
        assert!(!strict[index(w)]);
    }

    #[test]
    fn kept_sums_keep_their_products() {
        let (mut m, b, x) = module();
        let two = m.f32(2f32.to_bits());
        let p = m.bin(b, Bin::Mul, x, two);
        let s = m.bin(b, Bin::Add, p, x);
        m.keep_strict(s);
        let q = m.bin(b, Bin::Mul, x, x);
        let strict = m.strict_fp_insts();
        assert!(strict[index(p)] && strict[index(s)]);
        assert!(!strict[index(q)]);
    }

    #[test]
    fn only_the_strict_outputs_cone_stays_strict() {
        let (mut m, b, x) = module();
        let two = m.f32(2f32.to_bits());
        let pos = m.bin(b, Bin::Mul, x, two);
        let colour = m.bin(b, Bin::Add, x, two);
        let void = m.void();
        let (i32t, i8t, f32t) = (m.int(32), m.int(8), m.float());
        let fty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
        let store = m.function("dx.op.storeOutput.f32", fty, Some(Attr::NoUnwind), false);
        let (op, row, col) = (m.i32(5), m.i32(0), m.i8(0));
        for (sig, v) in [(0, pos), (1, colour)] {
            let sig = m.i32(sig);
            m.call(b, store, vec![op, sig, row, col, v]);
        }
        m.set_strict_outputs(vec![0]);
        let strict = m.strict_fp_insts();
        assert!(strict[index(pos)]);
        assert!(!strict[index(colour)]);
        assert!(!m.fast_bin(index(pos) as u32, &strict) && m.fast_bin(index(colour) as u32, &strict));
        // The planted form (no output's cone kept) gives the position's product `fast`:
        // the assertion above is the one that catches it.
        let planted = crate::emit::ports::with_fast_fp(true, true, || m.strict_fp_insts());
        assert!(!planted[index(pos)], "the planted form kept the position's cone");
        assert!(m.fast_bin(index(pos) as u32, &planted));
    }

    #[test]
    fn the_strict_kinds() {
        let kinds: Vec<u32> = (0..32).filter(|&k| super::strict_kind(k)).collect();
        assert_eq!(kinds, [3, 4, 5, 6, 7, 17, 18, 19]);
    }
}
