//! GPU-RECOMPILE-1: two clean-up passes that leave out translation overhead where the
//! program's own values prove it does nothing, so the output is the same bits for every
//! input (exact by construction: each replaces a value by one it is proved equal to).
//!
//! - `LARP_MAXMIN_PROVE=1` ([`Module::prove_maxmin_fixes`]): the lowering writes the
//!   console's `v_max_f32` / `v_min_f32` as DXIL's FMax / FMin plus a fix for two zeros
//!   (`lower.rs` `max_min`): `select((bits(a) | bits(b)) & 0x7FFFFFFF == 0, signed, r)`,
//!   with `signed` the zero RDNA2 gives (-0 below +0) and `r` the host's FMax/FMin. The
//!   select is `r` for every input when the condition never holds: the magnitude of
//!   `bits(a) | bits(b)` is never zero, which holds where either operand is never +-0 (a
//!   constant other than +-0, or a value whose [`Fact`] is `nonzero`). It is also `r`
//!   where neither operand is ever -0: then two zeros are two +0, `signed` is +0 (the
//!   `and` or `or` of two +0) and any host's FMax/FMin of +0 and +0 is +0.
//! - `LARP_CLAMP_PROVE=1` ([`Module::prove_clamps`]): the translation clamps every buffer
//!   offset with `UMin(x, K)` (`shader.rs`: raw views to 0x7FFFFFC0, typed to 0x07FFFFFF,
//!   heap indices to the limit; on NVIDIA an out-of-range offset faults, so the clamp is
//!   a stability fix). `UMin(x, K)` is `x` for every input where `x <= K` for every input:
//!   an unsigned upper bound of `x` from how it is made ([`Module::umax`]: constants,
//!   shifts by a constant, `and` with a mask, sums and products that cannot wrap, `or` /
//!   `xor` below the next power of two, zero extension, selects and joins of bounded values,
//!   `UMin` itself, and the thread's index in its group, at most 1023 by D3D12's group
//!   limit). The clamp's purpose is kept: an offset left unclamped is one proved in range.
//!
//! Tests only (never a switch; the device differential's controls, `xcost::SPEC_*`):
//! `SPEC_PROBE_MAXMIN` leaves out every fix whether proved or not (an upper bound of the
//! pattern's cost, NOT exact), and `SPEC_PLANT` makes each site a pass leaves out wrong
//! (FMax <-> FMin; the clamp's bound 0), the must-fail control that the comparison sees
//! the sites.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::legacy::Fact;
use super::{Bin, Cast, Const, Module, Op, Term, TypeDef, V, pred};

/// Fixes and clamps seen and left out over the process, for the translation listing and
/// the counted tests (a positive control: zero seen means the pass did not run, not that
/// there was nothing to leave out).
static FIX_SEEN: AtomicU64 = AtomicU64::new(0);
static FIX_PROVEN: AtomicU64 = AtomicU64::new(0);
static CLAMP_SEEN: AtomicU64 = AtomicU64::new(0);
static CLAMP_PROVEN: AtomicU64 = AtomicU64::new(0);

/// (max/min fixes seen, left out, clamps seen, left out) since the start.
pub fn counts() -> (u64, u64, u64, u64) {
    (FIX_SEEN.load(Relaxed), FIX_PROVEN.load(Relaxed), CLAMP_SEEN.load(Relaxed), CLAMP_PROVEN.load(Relaxed))
}

/// What one run of a pass found in a module.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Found {
    pub seen: u32,
    pub proven: u32,
}

// dx.op codes.
const FMAX: i64 = 35;
const FMIN: i64 = 36;
const UMIN: i64 = 40;
const UMAX: i64 = 39;
const THREAD_ID_IN_GROUP: i64 = 95;
const FLATTENED_THREAD_ID_IN_GROUP: i64 = 96;
const COUNT_BITS: i64 = 31;

const U32: u64 = 0xFFFF_FFFF;

/// Whether the fix is the identity, from the facts of FMax/FMin's two operands: the
/// module docs. `a_bits` / `b_bits` are the operands' bits where they are constants.
pub(crate) fn fix_is_identity(a: Fact, b: Fact, a_bits: Option<u32>, b_bits: Option<u32>) -> bool {
    let never_zero = |f: Fact, k: Option<u32>| k.map_or(f.nonzero, |k| k & 0x7FFF_FFFF != 0);
    let never_neg_zero = |f: Fact, k: Option<u32>| k.map_or(f.plus_zero, |k| k != 0x8000_0000);
    never_zero(a, a_bits) || never_zero(b, b_bits) || (never_neg_zero(a, a_bits) && never_neg_zero(b, b_bits))
}

impl Module {
    fn spec_dx_op(&self, f: u32, args: &[V]) -> Option<i64> {
        if !self.funcs[f as usize].name.starts_with("dx.op.") {
            return None;
        }
        let V::Const(c) = *args.first()? else { return None };
        match self.consts[c as usize].1 {
            Const::Int(k) => Some(k),
            _ => None,
        }
    }

    fn spec_float_bits(&self, v: V) -> Option<u32> {
        let V::Const(c) = v else { return None };
        match self.consts[c as usize].1 {
            Const::Float(bits) => Some(bits),
            _ => None,
        }
    }

    /// The width of an integer value, if it is one.
    fn spec_width(&self, v: V) -> Option<u32> {
        match self.types[self.type_of(v).0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An unsigned constant of an integer value of at most 32 bits.
    fn spec_int(&self, v: V) -> Option<u64> {
        let V::Const(c) = v else { return None };
        let bits = self.spec_width(v)?;
        if bits > 32 {
            return None;
        }
        match self.consts[c as usize].1 {
            Const::Int(k) => Some(k as u64 & ((1u64 << bits) - 1)),
            _ => None,
        }
    }

    /// The operand `x` of `bitcast float x to i32`, or of a float constant's bits.
    fn spec_float_of_int(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        match self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, x) if matches!(self.types[self.type_of(x).0 as usize], TypeDef::Float) => Some(x),
            _ => None,
        }
    }

    /// Whether `v` (an i32) has a non-zero magnitude (`v & 0x7FFFFFFF != 0`) for every
    /// input: a constant that has, an `or` with such a value, the bits of a float that is
    /// never +-0.
    fn magnitude_nonzero(&self, v: V, memo: &mut HashMap<V, Fact>, depth: u32) -> bool {
        if depth > 16 {
            return false;
        }
        if let Some(k) = self.spec_int(v) {
            return k & 0x7FFF_FFFF != 0;
        }
        if let Some(x) = self.spec_float_of_int(v) {
            return match self.spec_float_bits(x) {
                Some(bits) => bits & 0x7FFF_FFFF != 0,
                None => self.fact(x, memo, 0).nonzero,
            };
        }
        let V::Inst(i) = v else { return false };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Or, a, b) => self.magnitude_nonzero(a, memo, depth + 1) || self.magnitude_nonzero(b, memo, depth + 1),
            _ => false,
        }
    }

    /// The fix a select is, if it is one: `(r, a, b, condition provably false, the other
    /// value +0 where both operands are +0)`, with `r` the FMax/FMin of `a` and `b` the
    /// select gives where its condition does not hold.
    fn maxmin_fix(&self, s: u32, memo: &mut HashMap<V, Fact>) -> Option<(V, V, V, bool, bool)> {
        let Op::Select(c, _, r) = self.insts[s as usize].op else { return None };
        let V::Inst(ri) = r else { return None };
        let Op::Call(f, ref args) = self.insts[ri as usize].op else { return None };
        let op = self.spec_dx_op(f, args)?;
        if op != FMAX && op != FMIN {
            return None;
        }
        let (a, b) = (*args.get(1)?, *args.get(2)?);
        // The condition: `icmp eq (and X, 0x7FFFFFFF), 0` (either order), X the bits of
        // one operand or the `or` of both (the clean-up folds an `or` with +0 away).
        let V::Inst(ci) = c else { return None };
        let Op::Cmp(pred::EQ, p, q) = self.insts[ci as usize].op else { return None };
        let masked = if self.spec_int(q) == Some(0) {
            p
        } else if self.spec_int(p) == Some(0) {
            q
        } else {
            return None;
        };
        let V::Inst(mi) = masked else { return None };
        let Op::Bin(Bin::And, x, m) = self.insts[mi as usize].op else { return None };
        let x = if self.spec_int(m) == Some(0x7FFF_FFFF) {
            x
        } else if self.spec_int(x) == Some(0x7FFF_FFFF) {
            m
        } else {
            return None;
        };
        // X must be made from the operands' bits alone (or with a constant): the shape the
        // lowering writes. Anything else is not the fix.
        // An operand's bits are `bitcast float f to i32` of the operand, or the integer `y`
        // the operand is `bitcast i32 y to float` of (the clean-up folds the round trip).
        let is_bits_of = |v: V, f: V| -> bool {
            if self.spec_float_of_int(v) == Some(f) {
                return true;
            }
            let V::Inst(fi) = f else { return false };
            matches!(self.insts[fi as usize].op, Op::Cast(Cast::Bitcast, y) if y == v)
        };
        let from_operands =
            |v: V| -> bool { is_bits_of(v, a) || is_bits_of(v, b) || self.spec_int(v).is_some() };
        let shaped = match x {
            V::Inst(xi) => match self.insts[xi as usize].op {
                Op::Bin(Bin::Or, p, q) => from_operands(p) && from_operands(q),
                _ => from_operands(x),
            },
            _ => false,
        };
        if !shaped {
            return None;
        }
        // The select's other value, where two +0 operands make the condition hold, must be
        // +0 then: a +0 constant, or the fix's own `and` / `or` of the operands' bits (or of
        // one operand's bits where the other's folded away), reinterpreted.
        let Op::Select(_, signed, _) = self.insts[s as usize].op else { return None };
        let zero_bits = |v: V| from_operands(v) && self.spec_int(v).is_none_or(|k| k == 0);
        let zero_at_plus_zeros = self.spec_float_bits(signed) == Some(0)
            || match signed {
                V::Inst(si) => match self.insts[si as usize].op {
                    Op::Cast(Cast::Bitcast, y) => match y {
                        V::Inst(yi) => match self.insts[yi as usize].op {
                            Op::Bin(Bin::And | Bin::Or, p, q) => zero_bits(p) && zero_bits(q),
                            _ => zero_bits(y),
                        },
                        _ => self.spec_int(y) == Some(0),
                    },
                    _ => false,
                },
                _ => false,
            };
        Some((r, a, b, self.magnitude_nonzero(x, memo, 0), zero_at_plus_zeros))
    }

    /// `LARP_MAXMIN_PROVE`'s pass: every fix proved the identity reads as its FMax/FMin.
    pub(crate) fn prove_maxmin_fixes(&mut self) -> Found {
        let bits = crate::emit::xcost::spec_test_bits();
        let probe = bits & crate::emit::xcost::SPEC_PROBE_MAXMIN != 0;
        let plant = bits & crate::emit::xcost::SPEC_PLANT != 0;
        let reached = self.reached();
        let mut memo = HashMap::new();
        let mut repl: HashMap<u32, V> = HashMap::new();
        let mut planted: Vec<u32> = Vec::new();
        let mut found = Found::default();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &s in &blk.body {
                let Some((r, a, b, cond_false, zero_ok)) = self.maxmin_fix(s, &mut memo) else { continue };
                found.seen += 1;
                let ok = cond_false || zero_ok && {
                    let (fa, fb) = (self.fact(a, &mut memo, 0), self.fact(b, &mut memo, 0));
                    fix_is_identity(fa, fb, self.spec_float_bits(a), self.spec_float_bits(b))
                };
                if ok || probe {
                    found.proven += 1;
                    repl.insert(s, r);
                    if plant && let V::Inst(ri) = r {
                        planted.push(ri);
                    }
                }
            }
        }
        FIX_SEEN.fetch_add(u64::from(found.seen), Relaxed);
        FIX_PROVEN.fetch_add(u64::from(found.proven), Relaxed);
        if !planted.is_empty() {
            // Must-fail control (tests only): the site's FMax becomes FMin and back.
            let (kmax, kmin) = (self.i32(FMAX as u32), self.i32(FMIN as u32));
            for ri in planted {
                let was_max = match self.insts[ri as usize].op {
                    Op::Call(_, ref args) => self.spec_int(args[0]) == Some(FMAX as u64),
                    _ => continue,
                };
                if let Op::Call(_, ref mut args) = self.insts[ri as usize].op {
                    args[0] = if was_max { kmin } else { kmax };
                }
            }
        }
        self.spec_replace(&repl);
        found
    }

    /// Low bits of i32 `v` that are zero for every input (`LARP_CUT_USHORT`, as larpcity
    /// #5517's mod-4 mask): constants, shifts and products by constants, sums, masks, the
    /// arms of a select and unsigned min/max. Anything else (a join, a load) knows none.
    pub(crate) fn low_zeros(&self, v: V, depth: u32) -> u32 {
        if let Some(k) = self.spec_int(v) {
            return if k as u32 == 0 { 32 } else { (k as u32).trailing_zeros() };
        }
        let V::Inst(i) = v else { return 0 };
        if depth > 24 || self.spec_width(v) != Some(32) {
            return 0;
        }
        let z = |x: V| self.low_zeros(x, depth + 1);
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => match op {
                // The lowering has not folded constants yet: `1 & 31` is still an `and`.
                Bin::Shl => match self.folded_int(b, depth + 1) {
                    Some(k) if k < 32 => (z(a) + k as u32).min(32),
                    _ => 0,
                },
                Bin::Mul => (z(a) + z(b)).min(32),
                Bin::And => z(a).max(z(b)),
                Bin::Add | Bin::Sub | Bin::Or | Bin::Xor => z(a).min(z(b)),
                _ => 0,
            },
            Op::Select(_, t, f) => z(t).min(z(f)),
            Op::Call(f, ref args) => match self.spec_dx_op(f, args) {
                Some(UMIN | UMAX) if args.len() >= 3 => z(args[1]).min(z(args[2])),
                _ => 0,
            },
            _ => 0,
        }
    }

    /// A 32-bit integer value made only of constants (`LARP_CUT_USHORT`), folded.
    fn folded_int(&self, v: V, depth: u32) -> Option<u64> {
        if let Some(k) = self.spec_int(v) {
            return Some(k);
        }
        let V::Inst(i) = v else { return None };
        if depth > 24 || self.spec_width(v) != Some(32) {
            return None;
        }
        let Op::Bin(op, a, b) = self.insts[i as usize].op else { return None };
        let (a, b) = (self.folded_int(a, depth + 1)? as u32, self.folded_int(b, depth + 1)? as u32);
        Some(u64::from(match op {
            Bin::And => a & b,
            Bin::Or => a | b,
            Bin::Xor => a ^ b,
            Bin::Add => a.wrapping_add(b),
            Bin::Sub => a.wrapping_sub(b),
            Bin::Shl if b < 32 => a << b,
            Bin::LShr if b < 32 => a >> b,
            _ => return None,
        }))
    }

    /// An unsigned upper bound of integer value `v` for every input ([`U32`] where none is
    /// known); `memo` holds the bounds made, a value met again while its own is made (a
    /// loop's join) is unknown.
    pub(crate) fn umax(&self, v: V, memo: &mut HashMap<V, u64>, depth: u32) -> u64 {
        let Some(width) = self.spec_width(v) else { return U32 };
        if width > 32 {
            return U32;
        }
        let top = (1u64 << width) - 1;
        if let Some(k) = self.spec_int(v) {
            return k;
        }
        let V::Inst(i) = v else { return top };
        if let Some(&b) = memo.get(&v) {
            return b;
        }
        if depth > 64 {
            return top;
        }
        memo.insert(v, top);
        let b = self.umax_of(i, top, memo, depth + 1).min(top);
        memo.insert(v, b);
        b
    }

    fn umax_of(&self, i: u32, top: u64, memo: &mut HashMap<V, u64>, depth: u32) -> u64 {
        let pow2_below = |m: u64| if m == 0 { 0 } else { (1u64 << (64 - m.leading_zeros())) - 1 };
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                let k = self.spec_int(b);
                match op {
                    Bin::LShr => match k {
                        Some(k) if k < 64 => self.umax(a, memo, depth) >> k,
                        _ => self.umax(a, memo, depth),
                    },
                    Bin::Shl => match k {
                        Some(k) if k < 32 => {
                            let m = self.umax(a, memo, depth) << k;
                            if m <= top { m } else { top }
                        }
                        _ => top,
                    },
                    Bin::And => self.umax(a, memo, depth).min(self.umax(b, memo, depth)),
                    Bin::Add => {
                        let s = self.umax(a, memo, depth) + self.umax(b, memo, depth);
                        if s <= top { s } else { top }
                    }
                    Bin::Mul => {
                        let p = self.umax(a, memo, depth).saturating_mul(self.umax(b, memo, depth));
                        if p <= top { p } else { top }
                    }
                    Bin::Or | Bin::Xor => pow2_below(self.umax(a, memo, depth).max(self.umax(b, memo, depth))),
                    // D3D gives 0xFFFFFFFF for a division by zero: only a constant
                    // divisor other than zero bounds the result.
                    Bin::UDiv => match k {
                        Some(d) if d > 0 => self.umax(a, memo, depth) / d,
                        _ => top,
                    },
                    Bin::URem => match k {
                        Some(d) if d > 0 => self.umax(a, memo, depth).min(d - 1),
                        _ => top,
                    },
                    _ => top,
                }
            }
            Op::Cast(Cast::ZExt, x) => match self.spec_width(x) {
                Some(w) if w < 32 => self.umax(x, memo, depth).min((1u64 << w) - 1),
                _ => top,
            },
            Op::Select(_, t, f) => self.umax(t, memo, depth).max(self.umax(f, memo, depth)),
            Op::Phi(ref incoming) => {
                let mut m = 0;
                for &(x, _) in incoming {
                    m = m.max(self.umax(x, memo, depth));
                    if m >= top {
                        return top;
                    }
                }
                m
            }
            Op::Call(f, ref args) => match self.spec_dx_op(f, args) {
                Some(UMIN) if args.len() >= 3 => self.umax(args[1], memo, depth).min(self.umax(args[2], memo, depth)),
                // D3D12: at most 1024 threads in a group, so each index is below 1024.
                Some(THREAD_ID_IN_GROUP | FLATTENED_THREAD_ID_IN_GROUP) => 1023,
                Some(COUNT_BITS) => 64,
                _ => top,
            },
            _ => top,
        }
    }

    // DXIL LegacyF16ToF32 consumes just bits 0..15. Look through low
    // masks and high half writes on this use alone. Other consumers of
    // the packed register still get both halves. No FP operation changes.
    pub(crate) fn strip_half_packing(&mut self) -> usize {
        let mut changed = 0;
        for block in &self.blocks {
            for &i in &block.body {
                let Op::Call(f, args) = &self.insts[i as usize].op else { continue };
                if args.len() != 2 || self.spec_dx_op(*f, args) != Some(131) {
                    continue;
                }
                let mut value = args[1];
                for _ in 0..4 {
                    let V::Inst(j) = value else { break };
                    value = match self.insts[j as usize].op {
                        Op::Bin(Bin::And, a, b) if self.int_k(b) == Some((32, 65535)) => a,
                        Op::Bin(Bin::And, a, b) if self.int_k(a) == Some((32, 65535)) => b,
                        Op::Bin(Bin::Or, a, b) if self.low_zeros(a, 0) >= 16 => b,
                        Op::Bin(Bin::Or, a, b) if self.low_zeros(b, 0) >= 16 => a,
                        _ => break,
                    };
                }
                if value != args[1] {
                    let Op::Call(_, args) = &mut self.insts[i as usize].op else { unreachable!() };
                    args[1] = value;
                    changed += 1;
                }
            }
        }
        changed
    }

    // A repeated EXEC predicate in a chain of intersections or unions is redundant.
    // Never cross a different operator, a phi or a complement.
    pub(crate) fn repeated_masks(&mut self, apply: bool) -> (usize, usize) {
        let mut repl = HashMap::new();
        let mut seen = 0;
        for block in &self.blocks {
            for &i in &block.body {
                let Op::Bin(op @ (Bin::And | Bin::Or), a, b) = self.insts[i as usize].op else { continue };
                seen += 1;
                for (inner, mask) in [(a, b), (b, a)] {
                    let V::Inst(j) = inner else { continue };
                    if let Op::Bin(other, x, y) = self.insts[j as usize].op
                        && op == other && (x == mask || y == mask)
                    {
                        repl.insert(i, inner);
                        break;
                    }
                }
            }
        }
        if apply { self.spec_replace(&repl); }
        (seen, repl.len())
    }

    // Drop a low-bit mask only when the value fits in the retained bits.
    // The upper bound alone cannot justify a mask with a hole.
    pub(crate) fn prove_masks(&mut self) -> bool {
        let mut memo = HashMap::new();
        let mut repl = HashMap::new();
        let zero = self.i32(0);
        for block in &self.blocks {
            for &i in &block.body {
                let Op::Bin(Bin::And, a, b) = self.insts[i as usize].op else { continue };
                let (x, mask) = match (self.int_k(a), self.int_k(b)) {
                    (Some((32, k)), None) => (b, k),
                    (None, Some((32, k))) => (a, k),
                    _ => continue,
                };
                if mask & (mask + 1) == 0 && self.umax(x, &mut memo, 0) <= mask {
                    repl.insert(i, if crate::emit::xcost::wrong_cut() { zero } else { x });
                }
            }
        }
        self.spec_replace(&repl);
        !repl.is_empty()
    }

    /// `LARP_CLAMP_PROVE`'s pass: every `UMin(x, K)` with `x <= K` proved reads as `x`.
    pub(crate) fn prove_clamps(&mut self) -> Found {
        let plant = crate::emit::xcost::spec_test_bits() & crate::emit::xcost::SPEC_PLANT != 0;
        let reached = self.reached();
        let mut memo = HashMap::new();
        let mut repl: HashMap<u32, V> = HashMap::new();
        let mut planted: Vec<u32> = Vec::new();
        let mut found = Found::default();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &s in &blk.body {
                let Op::Call(f, ref args) = self.insts[s as usize].op else { continue };
                if self.spec_dx_op(f, args) != Some(UMIN) || args.len() < 3 {
                    continue;
                }
                let (x, k) = match (self.spec_int(args[1]), self.spec_int(args[2])) {
                    (None, Some(k)) => (args[1], k),
                    (Some(k), None) => (args[2], k),
                    _ => continue,
                };
                if self.spec_width(x) != Some(32) {
                    continue;
                }
                found.seen += 1;
                if self.umax(x, &mut memo, 0) <= k {
                    found.proven += 1;
                    if plant {
                        planted.push(s);
                    } else {
                        repl.insert(s, x);
                    }
                }
            }
        }
        CLAMP_SEEN.fetch_add(u64::from(found.seen), Relaxed);
        CLAMP_PROVEN.fetch_add(u64::from(found.proven), Relaxed);
        if !planted.is_empty() {
            // Must-fail control (tests only): the proved clamp's bound becomes 0, so the
            // access reads or writes offset 0 instead (in range: no fault).
            let zero = self.i32(0);
            for s in planted {
                let at = match self.insts[s as usize].op {
                    Op::Call(_, ref args) => if self.spec_int(args[2]).is_some() { 2 } else { 1 },
                    _ => continue,
                };
                if let Op::Call(_, ref mut args) = self.insts[s as usize].op {
                    args[at] = zero;
                }
            }
        }
        self.spec_replace(&repl);
        found
    }

    /// Every read of instruction `i` in `repl` reads `repl[i]` instead.
    fn spec_replace(&mut self, repl: &HashMap<u32, V>) {
        if repl.is_empty() {
            return;
        }
        let map = |v: V| match v {
            V::Inst(i) => repl.get(&i).copied().unwrap_or(v),
            _ => v,
        };
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(map(c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                super::opt::map_operands(&mut insts[i as usize].op, map);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NEG_ZERO: u32 = 0x8000_0000;

    /// RDNA2's `v_max_f32` / `v_min_f32` on two zeros (-0 below +0) and the lowering's
    /// fix around a host FMax/FMin that gives either zero (`host_neg_first`: the host's
    /// pick of two zeros, both orders tried).
    fn fixed(max: bool, a: u32, b: u32, host_pick_first: bool) -> (u32, u32) {
        let host = |a: u32, b: u32| -> u32 {
            let (x, y) = (f32::from_bits(a), f32::from_bits(b));
            if x.is_nan() {
                return b;
            }
            if y.is_nan() {
                return a;
            }
            if x == y {
                return if host_pick_first { a } else { b };
            }
            if (x > y) == max { a } else { b }
        };
        let r = host(a, b);
        let zeros = (a | b) & 0x7FFF_FFFF == 0;
        let signed = if max { a & b } else { a | b };
        (if zeros { signed } else { r }, r)
    }

    fn patterns() -> Vec<u32> {
        let mut v: Vec<u32> = (0..=u32::MAX).step_by(61 * 65_537).collect();
        for e in [0u32, 1, 126, 127, 254, 255] {
            for m in [0u32, 1, 0x40_0000, 0x7F_FFFF] {
                for s in [0u32, 1] {
                    v.push(s << 31 | e << 23 | m);
                }
            }
        }
        v
    }

    fn admitted(f: Fact) -> Vec<u32> {
        patterns()
            .into_iter()
            .filter(|&x| {
                let v = f32::from_bits(x);
                let exp = x >> 23 & 0xFF;
                (!f.finite || v.is_finite())
                    && (!f.pos || (x >> 31 == 0 && !v.is_nan()))
                    && (!f.no_denorm || exp != 0 || x & 0x7F_FFFF == 0)
                    && (!f.plus_zero || x != NEG_ZERO)
                    && (!f.nonzero || exp != 0)
                    && (!f.finite || f64::from(v.abs()) <= f.max)
            })
            .collect()
    }

    fn facts() -> Vec<(Fact, Option<u32>)> {
        let u = Fact::UNKNOWN;
        let k = |x: u32| (Fact::of_bits(x), Some(x));
        vec![
            (u, None),
            k(1.0f32.to_bits()),
            k((-2.0f32).to_bits()),
            k(0),
            k(NEG_ZERO),
            k(1),
            k(0x7F80_0000),
            k(0x7FC0_0000),
            (Fact { no_denorm: true, plus_zero: true, ..u }, None),
            (Fact { finite: true, pos: true, no_denorm: true, plus_zero: true, nonzero: false, max: 4.3e9 }, None),
            (Fact { finite: true, max: 1.0, ..u }, None),
        ]
    }

    /// Where a rule says the fix is the identity, the fixed and the plain result agree
    /// on every admitted pair, max and min, with the host picking either zero.
    fn check(rule: impl Fn(Fact, Fact, Option<u32>, Option<u32>) -> bool) -> Option<(u32, u32)> {
        for &(fa, ka) in &facts() {
            for &(fb, kb) in &facts() {
                if !rule(fa, fb, ka, kb) {
                    continue;
                }
                let va = ka.map_or_else(|| admitted(fa), |k| vec![k]);
                let vb = kb.map_or_else(|| admitted(fb), |k| vec![k]);
                for &a in &va {
                    for &b in vb.iter().step_by(3).chain(vb.iter().filter(|x| *x & 0x7FFF_FFFF == 0)) {
                        for max in [true, false] {
                            for pick in [true, false] {
                                let (g, p) = fixed(max, a, b, pick);
                                if g != p {
                                    return Some((a, b));
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }

    #[test]
    fn the_fix_rule_is_exact_over_every_class() {
        assert_eq!(check(fix_is_identity), None);
    }

    #[test]
    fn planted_wrong_fix_rules_are_caught() {
        // -0 accepted as never zero.
        let neg = |a: Fact, b: Fact, ka: Option<u32>, kb: Option<u32>| {
            fix_is_identity(a, b, ka, kb) || ka == Some(NEG_ZERO) || kb == Some(NEG_ZERO)
        };
        assert!(check(neg).is_some(), "a -0 operand was not caught");
        // One operand never -0 taken as enough.
        let one = |a: Fact, b: Fact, ka: Option<u32>, kb: Option<u32>| {
            fix_is_identity(a, b, ka, kb) || ka.map_or(a.plus_zero, |k| k != NEG_ZERO)
        };
        assert!(check(one).is_some(), "one operand never -0 was not caught");
    }

    /// A module of four clamped offsets: the thread's index in its group shifted (bounded:
    /// proved), a loaded value (unknown: kept), a loaded value masked and offset (bounded:
    /// proved), the index divided by a loaded value (a division by zero gives 0xFFFFFFFF:
    /// kept, the must-fail case of the division rule); each stored.
    fn clamp_module() -> (Module, usize, [V; 4], [V; 4]) {
        use super::super::Attr;
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let f3 = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f3);
        let f2 = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f2);
        let binary = m.function("dx.op.binary.i32", f3, Some(Attr::ReadNone), false);
        let tid = m.function("dx.op.threadIdInGroup.i32", f2, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", f2, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", f2, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (k0, k2, k255, k448) = (m.i32(0), m.i32(2), m.i32(255), m.i32(448));
        let (kraw, ksmall, kmin, ktid) = (m.i32(0x7FFF_FFC0), m.i32(2_097_151), m.i32(UMIN as u32), m.i32(THREAD_ID_IN_GROUP as u32));
        let x = m.call(b, reads, vec![k0, k0]);
        let t = m.call(b, tid, vec![ktid, k0]);
        let a = m.bin(b, Bin::Shl, t, k2);
        let masked = m.bin(b, Bin::And, x, k255);
        let added = m.bin(b, Bin::Add, masked, k448);
        let divided = m.bin(b, Bin::UDiv, t, x);
        let inputs = [a, x, added, divided];
        let bounds = [kraw, kraw, ksmall, kraw];
        let mut clamps = [k0; 4];
        for k in 0..4 {
            clamps[k] = m.call(b, binary, vec![kmin, inputs[k], bounds[k]]);
            m.call(b, writes, vec![clamps[k], k0]);
        }
        m.terminate(b, Term::Ret);
        (m, b, inputs, clamps)
    }

    /// What each store of the clamp module stores, in order.
    fn stored(m: &Module, b: usize) -> Vec<V> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => Some(args[0]),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn shader_cut_keeps_other_half_users_and_rejects_overlap() {
        let (mut m, b, values, _) = clamp_module();
        let (x, y) = (values[1], values[3]);
        let (lo, hi, overlap) = (m.i32(65535), m.i32(0xffff0000), m.i32(0xffff8000));
        let low = m.bin(b, Bin::And, x, lo);
        let high = m.bin(b, Bin::And, y, hi);
        let extra = m.bin(b, Bin::And, y, overlap);
        let packed = m.bin(b, Bin::Or, high, low);
        let masked = m.bin(b, Bin::And, lo, packed);
        let unsafe_pair = m.bin(b, Bin::Or, low, extra);
        let full = m.bin(b, Bin::Add, packed, y);
        let (i32t, f32t) = (m.int(32), m.float());
        let ty = m.func_ty(f32t, vec![i32t, i32t]);
        m.ptr(ty);
        let convert = m.function("dx.op.legacyF16ToF32", ty, Some(super::super::Attr::ReadNone), false);
        let opcode = m.i32(131);
        let [a, b, c] = [packed, masked, unsafe_pair].map(|v| m.call(b, convert, vec![opcode, v]));
        assert_eq!(m.strip_half_packing(), 2);
        for (result, expected) in [(a, x), (b, x), (c, unsafe_pair)] {
            let V::Inst(i) = result else { panic!() };
            assert!(matches!(&m.insts[i as usize].op, Op::Call(_, args) if args[1] == expected));
        }
        let V::Inst(i) = full else { panic!() };
        assert!(matches!(m.insts[i as usize].op, Op::Bin(_, v, _) if v == packed));
    }

    #[test]
    fn repeated_mask_census_is_read_only_and_mixed_operators_stay() {
        let (mut m, b, values, _) = clamp_module();
        let inner = m.bin(b, Bin::And, values[0], values[1]);
        let redundant = m.bin(b, Bin::And, values[1], inner);
        let mixed = m.bin(b, Bin::Or, inner, values[1]);
        let sink = m.bin(b, Bin::Add, redundant, mixed);
        let V::Inst(i) = sink else { panic!() };
        assert_eq!(m.repeated_masks(false).1, 1);
        assert!(matches!(m.insts[i as usize].op, Op::Bin(_, x, y) if x == redundant && y == mixed));
        assert_eq!(m.repeated_masks(true).1, 1);
        assert!(matches!(m.insts[i as usize].op, Op::Bin(_, x, y) if x == inner && y == mixed));
    }

    #[test]
    fn bounded_clamps_go_and_the_others_stay() {
        let (mut m, b, inputs, clamps) = clamp_module();
        let found = m.prove_clamps();
        assert_eq!(found, Found { seen: 4, proven: 2 }, "seen / proved");
        let s = stored(&m, b);
        assert_eq!(s, vec![inputs[0], clamps[1], inputs[2], clamps[3]], "the proved clamps read as their offsets, the others stay");
    }

    #[test]
    fn planted_clamps_read_offset_zero() {
        let _o = crate::emit::xcost::SpecOverride::set(crate::emit::xcost::SPEC_PLANT);
        let (mut m, b, _, clamps) = clamp_module();
        let found = m.prove_clamps();
        assert_eq!(found.proven, 2);
        // The proved clamps stay, with bound 0 (the must-fail form); the others unchanged.
        assert_eq!(stored(&m, b), clamps.to_vec());
        for (k, &c) in clamps.iter().enumerate() {
            let V::Inst(i) = c else { unreachable!() };
            let Op::Call(_, ref args) = m.insts[i as usize].op else { unreachable!() };
            assert_eq!(m.spec_int(args[2]) == Some(0), k == 0 || k == 2, "clamp {k}");
        }
    }

    /// The bound of each integer form holds for every input, over all 2^16 values of a
    /// 16-bit source widened (the forms are width-independent) and the shift amounts.
    #[test]
    fn umax_bounds_hold_for_every_input() {
        // Forms as functions of x, with the bound the pass gives for x <= xmax.
        let xmax: u64 = 0xFFFF;
        type Form = (&'static str, fn(u64) -> Option<u64>, fn(u64) -> u64);
        let forms: [Form; 6] = [
            ("lshr 5", |x| Some(x >> 5), |m| m >> 5),
            ("shl 4", |x| Some((x << 4) & U32), |m| if m << 4 <= U32 { m << 4 } else { U32 }),
            ("and 0x3F", |x| Some(x & 0x3F), |m| m.min(0x3F)),
            ("add 448", |x| Some((x + 448) & U32), |m| if m + 448 <= U32 { m + 448 } else { U32 }),
            ("or 3", |x| Some(x | 3), |m| { let n = m.max(3); (1u64 << (64 - n.leading_zeros())) - 1 }),
            ("urem 100", |x| Some(x % 100), |m| m.min(99)),
        ];
        for (name, f, bound) in forms {
            let b = bound(xmax);
            for x in 0..=xmax {
                let y = f(x).unwrap();
                assert!(y <= b, "{name}: {x:#x} -> {y:#x} above the bound {b:#x}");
            }
        }
        // Must fail: a wrapping shift taken as bounded.
        let wrong = |m: u64| m << 20;
        let x = 0xFFFFu64;
        assert!(((x << 20) & U32) < wrong(x), "the planted wrapping bound was not caught");
        let wraps = (0..=0xFFFFu64).any(|x| ((x << 20) & U32) < (x << 20));
        assert!(wraps, "a shift past 32 bits did not wrap (the control sees nothing)");
    }
}
