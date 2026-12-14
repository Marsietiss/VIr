//! `LARP_LEGACY_MUL_FAST=2` and `3` (Larp-perf): `0 × anything = 0` guards of the legacy
//! multiply that guard nothing.
//!
//! The console's `v_mul_legacy_f32` gives +0 where a factor is 0, also against an infinity
//! or a NaN. The host's product differs from it there only, and in the sign of a zero. So
//! each legacy product is a multiply, a compare and a select, and the select also keeps the
//! driver from fusing the product with the sum after it. On an RTX 4070 SUPER the guards
//! were 4% of all shader samples of a frame, and half of them gone gave most of the gain of
//! all of them gone (a mesh-shader benchmark).
//!
//! This is not exact, unlike `opt.rs`: it takes what a program is given (buffers, textures,
//! interpolants, root constants) as finite. From there on it follows where an infinity or a
//! NaN can be *made*: a division, a root, a logarithm, an exponential, a constant that is
//! one or is near the end of the range, and bits put together with integer operations.
//!
//! - [`Level::Careful`]: a guard goes when neither factor can come from such a place, over
//!   joins, loops and groupshared memory, and nothing reads the result's sign of zero. A
//!   normalized vector's component is a number again (its own guard stays).
//! - [`Level::Bold`]: a guard goes unless a factor is such a result itself.

use super::{Bin, Cast, Const, Module, Op, TypeDef, V, for_each_operand, map_operands, pred};

/// How much is taken on trust.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Level {
    Careful,
    Bold,
}

/// What is known of a value.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Mark {
    /// It may be an infinity or a NaN (or bits of one) made in this program.
    wild: bool,
    /// Integer bits put together by arithmetic: as a float they may be anything.
    built: bool,
}

impl Mark {
    const WILD: Mark = Mark { wild: true, built: false };

    fn or(self, o: Mark) -> Mark {
        Mark { wild: self.wild || o.wild, built: self.built || o.built }
    }
}

/// Constants past this size are taken as able to overflow a product.
const LARGE: f32 = 1e18;

impl Module {
    /// Takes out the legacy multiply guards `level` finds needless; how many went. The
    /// compares and selects left without a use are for the clean-up after it.
    pub(crate) fn drop_mul_guards(&mut self, level: Level) -> usize {
        let marks = self.marks();
        let sign = if level == Level::Careful { self.sign_of_zero_read() } else { Vec::new() };
        let mut to: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut gone = 0;
        for &i in self.blocks.iter().flat_map(|b| &b.body) {
            let Some((m, a, b)) = self.mul_guard(i) else { continue };
            let keep = match level {
                Level::Careful => {
                    self.mark_of(&marks, a).wild || self.mark_of(&marks, b).wild || sign[i as usize]
                }
                Level::Bold => self.makes_wild(a) || self.makes_wild(b),
            };
            if !keep {
                to[i as usize] = Some(m);
                gone += 1;
            }
        }
        if gone != 0 {
            for inst in &mut self.insts {
                map_operands(&mut inst.op, |v| {
                    // A guard's product is no guard: one step is enough.
                    if let V::Inst(g) = *v
                        && let Some(m) = to[g as usize]
                    {
                        *v = m;
                    }
                });
            }
        }
        gone
    }

    /// The legacy multiply guards of the program (for tests and counts).
    #[cfg(test)]
    pub(crate) fn mul_guards(&self) -> usize {
        self.blocks.iter().flat_map(|b| &b.body).filter(|&&i| self.mul_guard(i).is_some()).count()
    }

    /// `(product, a, b)` when `i` is `select(product is 0 or NaN, +0, product)` of
    /// `product = a * b`, or that select with `a` or `b` compared with 0 instead.
    fn mul_guard(&self, i: u32) -> Option<(V, V, V)> {
        let Op::Select(cond, zero, m) = self.insts[i as usize].op else { return None };
        if self.float_k(zero).is_none_or(|z| z.to_bits() != 0) {
            return None;
        }
        let V::Inst(p) = m else { return None };
        if self.types[self.insts[p as usize].ty.0 as usize] != TypeDef::Float {
            return None;
        }
        let Op::Bin(Bin::Mul, a, b) = self.insts[p as usize].op else { return None };
        let asks = |v: V, code: u8| -> Option<V> {
            let V::Inst(c) = v else { return None };
            let Op::Cmp(p, x, y) = self.insts[c as usize].op else { return None };
            let is_zero = |k: V| self.float_k(k).is_some_and(|k| k == 0.0);
            match (p == code, is_zero(x), is_zero(y)) {
                (true, false, true) => Some(x),
                (true, true, false) => Some(y),
                _ => None,
            }
        };
        let factor = |v: V| v == a || v == b;
        if asks(cond, pred::UEQ) == Some(m) || asks(cond, pred::OEQ).is_some_and(factor) {
            return Some((m, a, b));
        }
        let V::Inst(o) = cond else { return None };
        let Op::Bin(Bin::Or, x, y) = self.insts[o as usize].op else { return None };
        (asks(x, pred::OEQ).is_some_and(factor) && asks(y, pred::OEQ).is_some_and(factor)).then_some((m, a, b))
    }

    fn guard_result_is_float(&self, i: u32) -> bool {
        matches!(
            self.types[self.insts[i as usize].ty.0 as usize],
            TypeDef::Float | TypeDef::Half | TypeDef::Double
        )
    }

    /// `dx.op` name without its prefix, and its operation code, of a call.
    fn dx_call(&self, i: u32) -> Option<(&str, u64, &[V])> {
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        let name = self.funcs[*f as usize].name.as_str();
        let code = args.first().and_then(|&c| self.int_k(c)).map_or(u64::MAX, |(_, k)| k);
        Some((name.strip_prefix("dx.op.").unwrap_or(name), code, args))
    }

    /// Whether `i` can give an infinity or a NaN from ordinary numbers.
    fn is_wild_op(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            // `fdiv` and `frem` have the integer forms' codes.
            Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, _, d) if self.guard_result_is_float(i) => {
                !self.float_k(*d).is_some_and(|k| k.is_normal() && k.abs() > 1.0 / LARGE && k.abs() < LARGE)
            }
            Op::Call(..) => self.dx_call(i).is_some_and(|(name, code, _)| {
                // 14-21 tan to exp, 23-25 log, square root and its inverse.
                name.starts_with("unary.f") && matches!(code, 14..=21 | 23..=25)
            }),
            _ => false,
        }
    }

    /// [`Level::Bold`]: whether `v` is the result of such an operation itself, looked at
    /// through what only renames it or changes its sign.
    fn makes_wild(&self, mut v: V) -> bool {
        for _ in 0..8 {
            let V::Inst(i) = v else { return self.const_mark(v).wild };
            if self.is_wild_op(i) {
                return true;
            }
            v = match &self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast | Cast::FpExt | Cast::FpTrunc, x) => *x,
                Op::Bin(Bin::Sub, z, x) if self.guard_result_is_float(i) && self.float_k(*z) == Some(0.0) => *x,
                Op::Bin(Bin::Mul, x, k) if self.guard_result_is_float(i) && self.float_k(*k).is_some() => *x,
                Op::Call(..) => match self.dx_call(i) {
                    Some((n, 6, args)) if n.starts_with("unary.f") => args[1],
                    _ => return false,
                },
                _ => return false,
            };
        }
        true
    }

    fn const_mark(&self, v: V) -> Mark {
        match v {
            V::Const(c) => match self.consts[c as usize].1 {
                Const::Float(bits) => {
                    let k = f32::from_bits(bits);
                    Mark { wild: !(k.abs() < LARGE), built: false }
                }
                _ => Mark::default(),
            },
            _ => Mark::default(),
        }
    }

    fn mark_of(&self, marks: &[Mark], v: V) -> Mark {
        match v {
            V::Inst(i) => marks[i as usize],
            _ => self.const_mark(v),
        }
    }

    /// Per instruction what is known of its value, over every path (the least marks that
    /// hold around the loops).
    fn marks(&self) -> Vec<Mark> {
        let mut marks = vec![Mark::default(); self.insts.len()];
        // Groupshared memory is one place: what any store put there.
        let mut shared = Mark::default();
        loop {
            let mut changed = false;
            for &i in self.blocks.iter().flat_map(|b| b.phis.iter().chain(&b.body)) {
                if let Op::Store(_, v) | Op::AtomicRmw(_, _, v) | Op::CmpXchg(_, _, v) = self.insts[i as usize].op {
                    let s = shared.or(self.mark_of(&marks, v));
                    changed |= s != shared;
                    shared = s;
                }
                let m = marks[i as usize].or(self.mark(&marks, shared, i));
                if m != marks[i as usize] {
                    marks[i as usize] = m;
                    changed = true;
                }
            }
            if !changed {
                return marks;
            }
        }
    }

    fn mark(&self, marks: &[Mark], shared: Mark, i: u32) -> Mark {
        if self.is_wild_op(i) {
            return Mark::WILD;
        }
        let of = |v: V| self.mark_of(marks, v);
        let op = &self.insts[i as usize].op;
        let all = || {
            let mut m = Mark::default();
            for_each_operand(op, |v| m = m.or(of(v)));
            m
        };
        match op {
            Op::Cmp(..) => Mark::default(),
            Op::Select(_, x, y) => {
                if self.normalized(marks, i) { Mark::default() } else { of(*x).or(of(*y)) }
            }
            Op::Phi(_) | Op::Extract(..) => all(),
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => Mark::default(),
            // Bits that become a float are as wild as they may be.
            Op::Cast(Cast::Bitcast, v) if self.guard_result_is_float(i) => {
                let m = of(*v);
                Mark { wild: m.wild || m.built, built: false }
            }
            Op::Cast(..) => all(),
            Op::Bin(..) if self.guard_result_is_float(i) => Mark { wild: all().wild, built: false },
            // A sign set, cleared or turned leaves a float what it was.
            Op::Bin(Bin::And | Bin::Or | Bin::Xor, v, k)
                if matches!(self.int_k(*k), Some((32, 0x8000_0000 | 0x7fff_ffff))) =>
            {
                of(*v)
            }
            Op::Bin(..) => Mark { wild: all().wild, built: true },
            Op::Load(_) | Op::AtomicRmw(..) | Op::CmpXchg(..) => shared,
            Op::Gep(..) | Op::Store(..) => Mark::default(),
            Op::Call(..) => {
                let Some((name, code, args)) = self.dx_call(i) else { return Mark::default() };
                // Saturate: a NaN gives 0, an infinity 1.
                if name.starts_with("unary.f") && code == 7 {
                    return Mark::default();
                }
                // What the program is given.
                let given = ["Load", "load", "sample", "texture", "attribute", "createHandle", "annotateHandle"];
                if given.iter().any(|g| name.contains(g)) {
                    return Mark::default();
                }
                // Another lane's value is as the lane made it.
                if name.starts_with("wave") || name.starts_with("quad") {
                    return args.iter().fold(Mark::default(), |m, &a| m.or(of(a)));
                }
                let wild = args.iter().any(|&a| of(a).wild);
                Mark { wild, built: !self.guard_result_is_float(i) && name != "legacyF32ToF16" }
            }
        }
    }

    /// Whether `i` is the guarded product of an ordinary number and an inverse square root:
    /// a component of a normalized vector. The root is an infinity where the vector is 0,
    /// and so is the component then: the guard, which stays, gives 0.
    fn normalized(&self, marks: &[Mark], i: u32) -> bool {
        let Some((_, a, b)) = self.mul_guard(i) else { return false };
        let root = |v: V| match v {
            V::Inst(r) => matches!(self.dx_call(r), Some((n, 25, args))
                if n.starts_with("unary.f") && !self.mark_of(marks, args[1]).wild),
            _ => false,
        };
        (root(a) && !self.mark_of(marks, b).wild) || (root(b) && !self.mark_of(marks, a).wild)
    }

    /// Per instruction whether something reads the sign of its zero: a division by it, an
    /// inverse root or a logarithm of it, or integer arithmetic on its bits.
    fn sign_of_zero_read(&self) -> Vec<bool> {
        let mut read = vec![false; self.insts.len()];
        let mut mark = |v: V| {
            if let V::Inst(i) = v {
                read[i as usize] = true;
            }
        };
        for &i in self.blocks.iter().flat_map(|b| &b.body) {
            match &self.insts[i as usize].op {
                Op::Bin(Bin::UDiv | Bin::SDiv, _, d) if self.guard_result_is_float(i) => mark(*d),
                Op::Call(..) if self.is_wild_op(i) => {
                    if let Some((_, _, args)) = self.dx_call(i) {
                        args.iter().skip(1).for_each(|&a| mark(a));
                    }
                }
                Op::Bin(_, a, b) if !self.guard_result_is_float(i) => {
                    for v in [*a, *b] {
                        if let V::Inst(c) = v
                            && let Op::Cast(Cast::Bitcast, x) = self.insts[c as usize].op
                        {
                            mark(x);
                        }
                    }
                }
                _ => {}
            }
        }
        read
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Term, opt::MODULE};
    use super::*;
    use crate::emit::shader::Shader;

    /// The guarded product `LARP_LEGACY_MUL_FAST` lowers to.
    fn guarded(s: &mut Shader, b: usize, x: V, y: V) -> V {
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, x, y);
        let z = s.m.cmp(b, pred::UEQ, m, zero);
        s.m.select(b, z, zero, m)
    }

    fn unary(s: &mut Shader, b: usize, code: u32, x: V) -> V {
        let f32t = s.t.f32;
        s.op(b, "unary.f32", Attr::ReadNone, f32t, code, &[x])
    }

    /// Four floats the program is given.
    fn given(s: &mut Shader, b: usize) -> [V; 4] {
        let (i32t, f32t) = (s.t.i32, s.t.f32);
        let (zero, four) = (s.m.i32(0), s.m.i32(4));
        let h = s.root_srv_handle(0);
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(15);
        let ret = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[h, zero, undef, mask, four]);
        [0, 1, 2, 3].map(|k| {
            let x = s.m.extract(b, r, k);
            s.m.cast(b, Cast::Bitcast, x, f32t)
        })
    }

    fn sink(s: &mut Shader, b: usize, v: V) {
        let (i32t, void) = (s.t.i32, s.t.void);
        let (zero, four) = (s.m.i32(0), s.m.i32(4));
        let h = s.root_uav_handle(1);
        let bits = s.m.cast(b, Cast::Bitcast, v, i32t);
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(1);
        let args = [h, zero, undef, bits, undef, undef, undef, mask, four];
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    }

    /// The guards left by the careful and by the bold level in the program `make` writes,
    /// cleaned as a finished shader is.
    fn left(make: impl Fn(&mut Shader, usize)) -> [usize; 2] {
        [Level::Careful, Level::Bold].map(|level| {
            let mut s = Shader::new(false);
            let b = s.entry;
            make(&mut s, b);
            let dropped = s.m.drop_mul_guards(level);
            s.m.optimise(MODULE);
            let left = s.m.mul_guards();
            assert!(dropped + left >= 1, "the program has a guard");
            left
        })
    }

    #[test]
    fn a_product_of_given_numbers_needs_no_guard() {
        let left = left(|s, b| {
            let [x, y, z, _] = given(s, b);
            let sum = s.m.bin(b, Bin::Add, x, z);
            let m = guarded(s, b, sum, y);
            sink(s, b, m);
            s.m.terminate(b, Term::Ret);
        });
        assert_eq!(left, [0, 0]);
    }

    #[test]
    fn a_factor_made_by_a_root_or_a_division_keeps_its_guard() {
        // 25: inverse square root, as `normalize` has it: 0 × Inf for a zero vector.
        let root = left(|s, b| {
            let [x, y, ..] = given(s, b);
            let r = unary(s, b, 25, y);
            let m = guarded(s, b, x, r);
            sink(s, b, m);
            s.m.terminate(b, Term::Ret);
        });
        assert_eq!(root, [1, 1]);
        let quotient = left(|s, b| {
            let [x, y, z, _] = given(s, b);
            let q = s.m.bin(b, Bin::UDiv, y, z);
            let m = guarded(s, b, q, x);
            sink(s, b, m);
            s.m.terminate(b, Term::Ret);
        });
        assert_eq!(quotient, [1, 1]);
        let infinity = left(|s, b| {
            let [x, ..] = given(s, b);
            let k = s.m.f32(f32::INFINITY.to_bits());
            let m = guarded(s, b, x, k);
            sink(s, b, m);
            s.m.terminate(b, Term::Ret);
        });
        assert_eq!(infinity, [1, 1]);
    }

    /// VFRCP-ASYNC-PORT-1 (c): planted factors that can be an infinity or a NaN made in the
    /// program keep their guard at both levels: a NaN constant, a logarithm (23, Inf at 0),
    /// an exponential (21, Inf past ~88), a square root (24, NaN below 0).
    #[test]
    fn a_nan_constant_a_log_an_exp_or_a_sqrt_factor_keeps_its_guard_at_2_and_3() {
        let nan = left(|s, b| {
            let [x, ..] = given(s, b);
            let k = s.m.f32(f32::NAN.to_bits());
            let m = guarded(s, b, x, k);
            sink(s, b, m);
            s.m.terminate(b, Term::Ret);
        });
        assert_eq!(nan, [1, 1], "a NaN constant factor");
        for (code, what) in [(23, "log"), (21, "exp"), (24, "sqrt")] {
            let kept = left(|s, b| {
                let [x, y, ..] = given(s, b);
                let r = unary(s, b, code, y);
                let m = guarded(s, b, r, x);
                sink(s, b, m);
                s.m.terminate(b, Term::Ret);
            });
            assert_eq!(kept, [1, 1], "a factor made by {what}");
        }
    }

    /// VFRCP-ASYNC-PORT-1 (c): the switch's words. Unset, `0` and `1` take no guard out
    /// (`legacy_mul_guards` gives no level: the translation is the one before the port);
    /// `2` is the careful level, `3` the bold one.
    #[test]
    fn only_2_and_3_take_guards_out() {
        use crate::emit::lower;
        let prev = lower::TEST_LEGACY_MUL_FAST.get();
        for (word, level, fast) in [
            (0u8, None, false),
            (1, None, true),
            (2, Some(Level::Careful), true),
            (3, Some(Level::Bold), true),
        ] {
            lower::TEST_LEGACY_MUL_FAST.set(Some(word));
            assert_eq!(lower::legacy_mul_guards(), level, "LARP_LEGACY_MUL_FAST={word}");
            assert_eq!(lower::legacy_mul_fast(), fast, "LARP_LEGACY_MUL_FAST={word}");
        }
        lower::TEST_LEGACY_MUL_FAST.set(prev);
    }

    #[test]
    fn what_follows_from_a_root_keeps_it_only_when_careful() {
        let after = left(|s, b| {
            let [x, y, z, _] = given(s, b);
            let r = unary(s, b, 25, y);
            let sum = s.m.bin(b, Bin::Add, r, z);
            let m = guarded(s, b, x, sum);
            sink(s, b, m);
            s.m.terminate(b, Term::Ret);
        });
        assert_eq!(after, [1, 0]);
        // Saturated (7) it is a number again.
        let saturated = left(|s, b| {
            let [x, y, ..] = given(s, b);
            let r = unary(s, b, 25, y);
            let r = unary(s, b, 7, r);
            let m = guarded(s, b, x, r);
            sink(s, b, m);
            s.m.terminate(b, Term::Ret);
        });
        assert_eq!(saturated, [0, 0]);
    }

    #[test]
    fn a_normalized_component_is_a_number_again() {
        let left = left(|s, b| {
            let [x, y, z, _] = given(s, b);
            let r = unary(s, b, 25, y);
            let n = guarded(s, b, x, r);
            let m = guarded(s, b, n, z);
            sink(s, b, m);
            s.m.terminate(b, Term::Ret);
        });
        // The component's own guard stays; the product made with it has none.
        assert_eq!(left, [1, 1]);
    }

    #[test]
    fn a_root_reaches_a_guard_around_a_loop_when_careful() {
        let left = left(|s, b| {
            let f32t = s.t.f32;
            let [x, y, z, _] = given(s, b);
            let (body, out) = (s.m.new_block(), s.m.new_block());
            s.m.terminate(b, Term::Br(body));
            let at = s.m.phi(body, f32t);
            let m = guarded(s, body, at, x);
            let next = unary(s, body, 25, m);
            let more = s.m.cmp(body, pred::OLT, next, z);
            s.m.terminate(body, Term::CondBr(more, body, out));
            s.m.set_phi(at, vec![(y, b), (next, body)]);
            sink(s, out, m);
            s.m.terminate(out, Term::Ret);
        });
        assert_eq!(left, [1, 0]);
    }

    #[test]
    fn a_read_sign_of_zero_and_built_bits_keep_the_guard_when_careful() {
        let divided = left(|s, b| {
            let [x, y, z, _] = given(s, b);
            let m = guarded(s, b, x, y);
            let q = s.m.bin(b, Bin::UDiv, z, m);
            sink(s, b, q);
            s.m.terminate(b, Term::Ret);
        });
        assert_eq!(divided, [1, 0]);
        let built = left(|s, b| {
            let (i32t, f32t) = (s.t.i32, s.t.f32);
            let [x, y, ..] = given(s, b);
            let bits = s.m.cast(b, Cast::Bitcast, y, i32t);
            let k = s.m.i32(23);
            let bits = s.m.bin(b, Bin::Shl, bits, k);
            let f = s.m.cast(b, Cast::Bitcast, bits, f32t);
            let m = guarded(s, b, x, f);
            sink(s, b, m);
            s.m.terminate(b, Term::Ret);
        });
        assert_eq!(built, [1, 0]);
    }
}
