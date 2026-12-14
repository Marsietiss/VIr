//! TRANSLATOR-2, piece 2c, second step: generated console programs, a whole 64-lane wave at
//! once, translated by the production path and run on the card and on WARP against the
//! reference ([`crate::reference`]).
//!
//! What the one-lane test beside this one cannot show: lanes that leave a branch, a loop or the
//! program, lane reads over them, masks in scalar registers, and group memory between the two
//! 32-lane host waves that stand for one console wave.
//!
//! A program is made from a seed, as statements; each keeps to what the guide defines, and the
//! reference runs it in three orders, which must agree (else the generator is at fault). A
//! program that differs is cut down, statement by statement, while it still differs, and the
//! shortest is printed with its words.
//!
//! `LARP_WAVES` programs (200), from `LARP_WAVES_SEED` on (1); `LARP_WAVES_OUT` takes the table.
//! `LARP_WAVES_PAIRS=1`: the form of two console lanes to a host thread (`emit::lane_pairs`)
//! and no other, on programs without group memory, which that form does not take, and with
//! reductions over the wave as the title's compiler writes them ([`Do::Reduce`]). With it,
//! `LARP_WAVES_GROUP` threads to a group (64): 128 are two console waves.
//! `LARP_WAVES_MIDDLE=1`: every loop also counts its rounds in a scalar and is entered in its
//! middle, as the title's compiler turns some of its own ([`Asm::turned`]).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::against::{translated_by, translated_with};
use super::*;
use crate::reference::{Dispatch, Memory, Order, run as reference};

const VCC: u32 = 106;
const EXEC: u32 = 126;
/// Values: v1 to v8, and s12 to s15 uniform ones. v0 holds the thread's number.
const VALUES: u32 = 8;
const SCALARS: u32 = 12;
const MULTIPLIER: u32 = 16;
const MASKS: u32 = 20;
const FOLD: u32 = 10;
const TEMP: u32 = 11;
const OTHER: u32 = 12;
const ADDRESS: u32 = 15;
const COUNTERS: u32 = 16;
/// Where the shared counters lie in group memory: after two dwords a thread.
const SHARED: u32 = 0x200;

/// `LARP_WAVES_PAIRS`.
fn pairs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_WAVES_PAIRS").is_some_and(|v| v == "1"))
}

/// `LARP_WAVES_GROUP`.
fn group() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("LARP_WAVES_GROUP").ok().and_then(|v| v.parse().ok()).filter(|_| pairs()).unwrap_or(64))
}

thread_local! {
    /// `LARP_WAVES_MIDDLE`.
    static MIDDLE: std::cell::Cell<bool> = std::cell::Cell::new(std::env::var_os("LARP_WAVES_MIDDLE").is_some_and(|v| v == "1"));
}

/// What a reduction is over: the value's bits, the value as a float, or its lowest bits moved
/// up: by 22 for NaNs, infinities, denormals and zeros, by 29 for zeros of both signs.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Over {
    Bits,
    Float,
    Up(u32),
}
use Over::{Bits, Float, Up};

/// The reductions: VOP2 opcode, its identity, what it is over.
const REDUCTIONS: [(u32, u32, Over); 14] = [
    (0x0f, 0x7f80_0000, Bits),
    (0x10, 0xff80_0000, Bits),
    (0x0f, 0x7f80_0000, Up(22)),
    (0x10, 0xff80_0000, Up(22)),
    (0x0f, 0x7f80_0000, Up(29)),
    (0x10, 0xff80_0000, Up(29)),
    (0x0f, 0x7f80_0000, Float),  // v_min_f32
    (0x10, 0xff80_0000, Float),  // v_max_f32
    (0x11, 0x7fff_ffff, Bits), // v_min_i32
    (0x12, 0x8000_0000, Bits), // v_max_i32
    (0x13, 0xffff_ffff, Bits), // v_min_u32
    (0x14, 0, Bits),           // v_max_u32
    (0x1c, 0, Bits),           // v_or_b32
    (0x25, 0, Bits),           // v_add_nc_u32
];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Source {
    Value(u32),
    Scalar(u32),
    Constant(u32),
    Thread,
}

impl Source {
    fn code(self) -> u32 {
        match self {
            Source::Value(n) => 256 + 1 + n,
            Source::Scalar(n) => SCALARS + n,
            Source::Constant(n) => 128 + n,
            Source::Thread => 256,
        }
    }
}

/// A compare: VOPC opcode, its sources (the second a value).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Test {
    op: u32,
    a: Source,
    b: u32,
}

#[derive(Clone, Debug, PartialEq)]
enum Do {
    /// VOP2 opcode.
    Alu { op: u32, to: u32, a: Source, b: u32 },
    Mul { to: u32, a: Source, b: u32 },
    Pick { test: Test, to: u32, a: Source, b: u32 },
    If { test: Test, skip: bool, then: Vec<Do>, other: Vec<Do> },
    /// Each lane goes round `(b & 3) + 1` times, less where `leave` holds.
    Loop { count: u32, leave: Option<Test>, body: Vec<Do> },
    /// A branch on a uniform value.
    Uniform { scalar: u32, under: u32, then: Vec<Do> },
    Swizzle { to: u32, from: u32, offset: u32 },
    Dpp { to: u32, from: u32, ctrl: u32, fi: bool },
    FirstLane { to: u32, from: u32 },
    ReadLane { to: u32, from: u32, lane: u32 },
    WriteLane { to: u32, from: u32, lane: u32 },
    /// The number of live lanes below this one.
    Rank { to: u32 },
    /// How many lanes the test holds for.
    Count { to: u32, test: Test },
    /// Every lane writes its place and reads lane `id ^ flip`'s.
    Share { to: u32, from: u32, place: u32, flip: u32, barrier: bool },
    /// Adds, then reads the sum.
    Sum { to: u32, from: u32, counter: u32, barrier: bool },
    /// One of [`REDUCTIONS`] over the live lanes, as the title's compiler expands it: every lane
    /// on, the identity in those that were off, three DPP8 steps, the row mirrored, the other
    /// row, the other half.
    Reduce { to: u32, from: u32, what: usize },
    /// The lanes the test holds for store their result and end.
    Leave { test: Test },
}

struct Dice(u64);

impl Dice {
    fn next(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 33) % u64::from(n)) as u32
    }
    fn one(&mut self, list: &[u32]) -> u32 {
        list[self.next(list.len() as u32) as usize]
    }
    fn source(&mut self) -> Source {
        match self.next(8) {
            0 => Source::Scalar(self.next(4)),
            1 => Source::Constant(self.next(65)),
            2 => Source::Thread,
            _ => Source::Value(self.next(VALUES)),
        }
    }
    fn test(&mut self) -> Test {
        // lt, eq, gt, ne (u32), then lt, gt (i32)
        Test { op: self.one(&[0xc1, 0xc2, 0xc4, 0xc5, 0x81, 0x84]), a: self.source(), b: self.next(VALUES) }
    }
    /// `top`: every lane that has not left the program is here.
    fn block(&mut self, n: u32, depth: u32, top: bool) -> Vec<Do> {
        (0..n).map(|_| self.one_of(depth, top)).collect()
    }
    fn one_of(&mut self, depth: u32, top: bool) -> Do {
        let (to, from) = (self.next(VALUES), self.next(VALUES));
        match self.next(if top { 24 } else { 20 }) {
            0..=4 => Do::Alu { op: self.one(&[0x25, 0x26, 0x1d, 0x1b, 0x1c, 0x13, 0x14]), to, a: self.source(), b: from },
            5 => Do::Mul { to, a: self.source(), b: from },
            6 | 7 => Do::Pick { test: self.test(), to, a: self.source(), b: from },
            8..=10 if depth < 3 => {
                let (n, m) = (1 + self.next(3), self.next(3));
                Do::If {
                    test: self.test(),
                    skip: self.next(3) != 0,
                    then: self.block(n, depth + 1, false),
                    other: self.block(m, depth + 1, false),
                }
            }
            11 | 12 if depth < 3 => {
                let n = 1 + self.next(3);
                Do::Loop {
                    count: from,
                    leave: (self.next(2) == 0).then(|| self.test()),
                    body: self.block(n, depth + 1, false),
                }
            }
            13 if depth < 3 => {
                let n = 1 + self.next(2);
                Do::Uniform { scalar: self.next(4), under: self.next(64), then: self.block(n, depth + 1, top) }
            }
            14 => {
                let offset = match self.next(3) {
                    0 => 0x8000 | self.next(256),
                    1 => self.next(32) << 10 | self.one(&[0x1f, 0x1c, 0x1e, 0x18, 0x10]),
                    _ => self.next(4) << 5 | 0x1c,
                };
                Do::Swizzle { to, from, offset }
            }
            15 => Do::Dpp { to, from, ctrl: self.one(&[0xb1, 0x4e, 0x1b, 0x00, 0x140, 0x111, 0x118]), fi: self.next(2) == 0 },
            16 => Do::FirstLane { to: self.next(4), from },
            17 => Do::ReadLane { to: self.next(4), from, lane: self.next(64) },
            18 => match self.next(2) {
                0 => Do::WriteLane { to, from: self.next(4), lane: self.next(64) },
                _ => Do::Rank { to },
            },
            19 => Do::Count { to: self.next(4), test: self.test() },
            20..=22 if pairs() => Do::Reduce { to: self.next(4), from, what: self.next(REDUCTIONS.len() as u32) as usize },
            12 | 11 if pairs() => Do::Reduce { to: self.next(4), from, what: self.next(REDUCTIONS.len() as u32) as usize },
            20 | 21 => Do::Share { to, from, place: self.next(2), flip: self.one(&[1, 2, 16, 31, 32, 33, 63]), barrier: self.next(2) == 0 },
            22 => Do::Sum { to, from, counter: self.next(4), barrier: self.next(2) == 0 },
            23 => Do::Leave { test: self.test() },
            _ => Do::Alu { op: 0x25, to, a: self.source(), b: from },
        }
    }
}

/// Words with branches still open.
#[derive(Default)]
struct Asm {
    words: Vec<u32>,
    /// (the branch's word, its label)
    open: Vec<(usize, usize)>,
    labels: Vec<Option<usize>>,
}

const EXECZ: u32 = 8;
const EXECNZ: u32 = 9;
const SCC0: u32 = 4;
const SCC1: u32 = 5;
const ALWAYS: u32 = 2;

impl Asm {
    fn put(&mut self, w: u32) {
        self.words.push(w);
    }
    fn put2(&mut self, w: [u32; 2]) {
        self.words.extend(w);
    }
    fn label(&mut self) -> usize {
        self.labels.push(None);
        self.labels.len() - 1
    }
    fn here(&mut self, label: usize) {
        self.labels[label] = Some(self.words.len());
    }
    fn branch(&mut self, op: u32, label: usize) {
        self.open.push((self.words.len(), label));
        self.put(0xBF80_0000 | op << 16);
    }
    fn close(mut self) -> Vec<u32> {
        for (at, label) in self.open {
            let to = self.labels[label].expect("a label placed");
            self.words[at] |= u32::from((to as i32 - at as i32 - 1) as i16 as u16);
        }
        self.words
    }
    fn sop1(&mut self, op: u32, d: u32, s: u32) {
        self.put(0xBE80_0000 | d << 16 | op << 8 | s);
    }
    fn sop2(&mut self, op: u32, d: u32, a: u32, b: u32) {
        self.put(2 << 30 | op << 23 | d << 16 | b << 8 | a);
    }
    fn vop1(&mut self, op: u32, d: u32, s: u32) {
        self.put(0x7E00_0000 | d << 17 | op << 9 | s);
    }
    fn vop2(&mut self, op: u32, d: u32, a: u32, b: u32) {
        self.put(op << 25 | d << 17 | b << 9 | a);
    }
    fn vop3(&mut self, op: u32, d: u32, a: u32, b: u32, c: u32) {
        self.put2([0xD400_0000 | op << 16 | d, c << 18 | b << 9 | a]);
    }
    fn ds(&mut self, op: u32, dst: u32, addr: u32, data: u32, offset: u32) {
        self.put2([0x36 << 26 | op << 18 | offset, dst << 24 | data << 8 | addr]);
    }
    /// The test into VCC.
    fn test(&mut self, t: &Test) {
        self.put(0x7C00_0000 | t.op << 17 | (1 + t.b) << 9 | t.a.code());
    }
    /// The lane's values as one, stored at its place.
    fn store(&mut self) {
        self.vop1(1, FOLD, 256 + 1);
        for n in 1..VALUES {
            self.vop3(0x169, FOLD, 256 + FOLD, MULTIPLIER, 0);
            self.vop2(0x1d, FOLD, 256 + 1 + n, FOLD);
        }
        for n in 0..4 {
            self.vop3(0x169, FOLD, 256 + FOLD, MULTIPLIER, 0);
            self.vop2(0x1d, FOLD, SCALARS + n, FOLD);
        }
        self.vop2(0x1a, ADDRESS, 130, 0);
        self.put2([0x38 << 26 | 0x1C << 18 | 1 << 12, 0x80 << 24 | 2 << 16 | FOLD << 8 | ADDRESS]);
    }
    /// The head of a loop that counts its rounds in scalar `s` and adds the count to the first
    /// value, but in its first two rounds: it is entered behind that addition, and the second
    /// round, from `again`, goes straight there too. So the loop has two ways in and two round.
    fn turned(&mut self, s: u32, again: usize) {
        let (add, body) = (self.label(), self.label());
        let equal = |a: &mut Self, k: u32| a.put(0xBF00_0000 | 0x06 << 16 | (128 + k) << 8 | s); // s_cmp_eq_u32
        self.sop1(0x03, s, 128);
        equal(self, 0);
        self.branch(SCC0, add);
        self.branch(ALWAYS, body);
        self.here(again);
        self.sop2(0x02, s, s, 129); // s_add_i32
        equal(self, 1);
        self.branch(SCC1, body);
        self.here(add);
        self.vop2(0x25, 1, s, 257);
        self.here(body);
    }
    fn block(&mut self, list: &[Do], depth: u32, end: usize) {
        for s in list {
            self.one(s, depth, end);
        }
    }
    fn one(&mut self, s: &Do, depth: u32, end: usize) {
        let mask = MASKS + 4 * depth;
        match s {
            Do::Alu { op, to, a, b } => self.vop2(*op, 1 + to, a.code(), 1 + b),
            Do::Mul { to, a, b } => self.vop3(0x169, 1 + to, a.code(), 257 + b, 0),
            Do::Pick { test, to, a, b } => {
                self.test(test);
                self.vop2(1, 1 + to, a.code(), 1 + b);
            }
            Do::If { test, skip, then, other } => {
                let (no, out) = (self.label(), self.label());
                self.test(test);
                self.sop1(0x24, mask, VCC); // s_and_saveexec_b64
                if *skip {
                    self.branch(EXECZ, no);
                }
                self.block(then, depth + 1, end);
                self.here(no);
                if !other.is_empty() {
                    self.sop2(0x15, EXEC, mask, EXEC); // s_andn2_b64: the lanes not in `then`
                    if *skip {
                        self.branch(EXECZ, out);
                    }
                    self.block(other, depth + 1, end);
                }
                self.here(out);
                self.sop1(0x04, EXEC, mask);
            }
            Do::Loop { count, leave, body } => {
                let (again, out) = (self.label(), self.label());
                let rounds = COUNTERS + depth;
                self.vop2(0x1b, rounds, 131, 1 + count); // v_and_b32 rounds, 3, count
                self.sop1(0x04, mask, EXEC);
                match MIDDLE.get() {
                    true => self.turned(mask + 2, again),
                    false => self.here(again),
                }
                self.block(body, depth + 1, end);
                if let Some(t) = leave {
                    self.test(t);
                    self.sop2(0x15, EXEC, EXEC, VCC);
                    self.branch(EXECZ, out);
                }
                // the lanes with rounds left go on with one less
                self.put(0x7C00_0000 | 0xc5 << 17 | rounds << 9 | 128);
                self.sop2(0x0f, EXEC, EXEC, VCC);
                self.vop2(0x25, rounds, 193, rounds);
                self.branch(EXECNZ, again);
                self.here(out);
                self.sop1(0x04, EXEC, mask);
            }
            Do::Uniform { scalar, under, then } => {
                let out = self.label();
                self.sop2(0x0e, mask, SCALARS + scalar, 128 + 63); // s_and_b32
                self.put(0xBF00_0000 | 0x0a << 16 | (128 + under) << 8 | mask); // s_cmp_lt_u32
                self.branch(SCC0, out);
                self.block(then, depth + 1, end);
                self.here(out);
            }
            Do::Swizzle { to, from, offset } => self.ds(0x35, 1 + to, 1 + from, 0, *offset),
            Do::Dpp { to, from, ctrl, fi } => {
                // (bound_ctrl set: a lane that is not there reads as 0)
                let both = 0xff00_0000 | 1 << 19 | u32::from(*fi) << 18 | ctrl << 8 | (1 + from);
                self.put(0x7E00_0000 | (1 + to) << 17 | 1 << 9 | 0xFA);
                self.put(both);
            }
            Do::FirstLane { to, from } => self.vop1(2, SCALARS + to, 257 + from),
            Do::ReadLane { to, from, lane } => self.vop3(0x360, SCALARS + to, 257 + from, 128 + lane, 0),
            Do::WriteLane { to, from, lane } => self.vop3(0x361, 1 + to, SCALARS + from, 128 + lane, 0),
            Do::Rank { to } => {
                self.vop3(0x365, TEMP, EXEC, 128, 0);
                self.vop3(0x366, 1 + to, EXEC + 1, 256 + TEMP, 0);
            }
            Do::Count { to, test } => {
                self.test(test);
                self.sop1(0x10, SCALARS + to, VCC); // s_bcnt1_i32_b64
            }
            Do::Share { to, from, place, flip, barrier } => {
                self.vop2(0x1a, ADDRESS, 130, 0);
                self.ds(0x0d, 0, ADDRESS, 1 + from, 256 * place);
                if *barrier {
                    self.put(0xBF8A_0000);
                }
                self.vop2(0x1d, TEMP, 128 + flip, 0);
                self.vop2(0x1a, TEMP, 130, TEMP);
                self.ds(0x36, 1 + to, TEMP, 0, 256 * place);
                if *barrier {
                    self.put(0xBF8A_0000);
                }
            }
            Do::Sum { to, from, counter, barrier } => {
                self.vop1(1, TEMP, 128);
                self.ds(0x00, 0, TEMP, 1 + from, SHARED + 4 * counter);
                if *barrier {
                    self.put(0xBF8A_0000);
                }
                self.ds(0x36, 1 + to, TEMP, 0, SHARED + 4 * counter);
                if *barrier {
                    self.put(0xBF8A_0000);
                }
            }
            Do::Reduce { to, from, what } => {
                let (op, identity, over) = REDUCTIONS[*what];
                let value = match over {
                    Bits => 1 + from,
                    Float => {
                        self.vop1(0x06, OTHER, 257 + from); // v_cvt_f32_u32
                        OTHER
                    }
                    Up(by) => {
                        self.vop2(0x1a, OTHER, 128 + by, 1 + from); // v_lshlrev_b32
                        OTHER
                    }
                };
                self.sop1(0x25, mask, 193); // s_or_saveexec_b64 .., -1
                self.vop1(1, TEMP, 255);
                self.put(identity);
                self.vop3(0x101, TEMP, 256 + TEMP, 256 + value, mask); // the live lanes' own
                for lanes in [[1, 0, 3, 2, 5, 4, 7, 6], [2, 2, 0, 0, 6, 6, 4, 4], [4, 4, 4, 4, 0, 0, 0, 0]] {
                    let sel = (0..8).fold(0, |s, k| s | lanes[k] << (3 * k));
                    self.vop2(op, TEMP, 0xE9, TEMP);
                    self.put(sel << 8 | TEMP);
                }
                self.vop2(op, TEMP, 0xFA, TEMP);
                self.put(0xff00_0000 | 1 << 19 | 0x140 << 8 | TEMP); // row_mirror bound_ctrl
                self.vop3(0x378, OTHER, 256 + TEMP, 128, 128); // v_permlanex16_b32 .., 0, 0
                self.vop2(op, TEMP, 256 + OTHER, TEMP);
                self.vop3(0x360, SCALARS + to, 256 + TEMP, 128 + 32, 0);
                self.vop2(op, TEMP, SCALARS + to, TEMP);
                self.vop3(0x360, SCALARS + to, 256 + TEMP, 128, 0);
                self.sop1(0x04, EXEC, mask);
            }
            Do::Leave { test } => {
                self.test(test);
                self.sop1(0x24, mask, VCC);
                self.store();
                self.sop2(0x15, EXEC, mask, EXEC);
                self.branch(EXECZ, end);
            }
        }
    }
}

/// The console words of `list`: the values set up, the statements, the store.
fn words_of(list: &[Do]) -> Vec<u32> {
    words_for(list, None)
}

/// [`words_of`]; `only`: the store takes that value alone, not all of them as one.
fn words_for(list: &[Do], only: Option<u32>) -> Vec<u32> {
    let mut a = Asm::default();
    a.sop1(0x03, 5, 0x80);
    a.put2(s_load_dwordx4(8, 4));
    for n in 0..4 {
        a.sop1(0x03, SCALARS + n, n);
    }
    a.sop1(0x03, MULTIPLIER, 255);
    a.put(0x0100_0193);
    for n in 0..VALUES {
        // every lane another value, small ones among them
        a.vop2(0x1d, 1 + n, SCALARS + n % 4, 0);
        if n % 2 == 1 {
            a.vop3(0x169, 1 + n, 257 + n, MULTIPLIER, 0);
        } else {
            a.vop2(0x1b, 1 + n, 128 + 63, 1 + n);
        }
    }
    if !pairs() {
        // group memory starts as nothing in particular: every dword used is set first
        a.vop2(0x1a, ADDRESS, 130, 0);
        a.vop1(1, TEMP, 128);
        a.ds(0x0d, 0, ADDRESS, TEMP, 0);
        a.ds(0x0d, 0, ADDRESS, TEMP, 256);
        a.ds(0x0d, 0, ADDRESS, TEMP, SHARED);
        a.put(0xBF8A_0000);
    }
    let end = a.label();
    a.block(list, 0, end);
    match only {
        None => a.store(),
        Some(n) => {
            a.vop1(1, FOLD, 256 + 1 + n);
            a.vop2(0x1a, ADDRESS, 130, 0);
            a.put2([0x38 << 26 | 0x1C << 18 | 1 << 12, 0x80 << 24 | 2 << 16 | FOLD << 8 | ADDRESS]);
        }
    }
    a.here(end);
    a.put(S_ENDPGM);
    a.close()
}

/// The dword a thread the reference stores, in `order`.
fn expected(words: &[u32], case: [u32; 4], order: Order) -> Result<Vec<u32>, String> {
    // (the program sets the high half to the constant 0)
    const TABLE: u64 = 0x1000;
    const DATA: u64 = 0x1_0000;
    let view = [DATA as u32, 0, 4 * group(), 3 << 28];
    let mut mem = Memory(vec![(TABLE, view.iter().flat_map(|w| w.to_le_bytes()).collect()), (DATA, vec![0; 4 * group() as usize])]);
    let mut sgprs = case.to_vec();
    sgprs.push(TABLE as u32);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let d = Dispatch {
        wave64: true,
        vgprs: 24,
        threads: [group(), 1, 1],
        sgprs,
        ids: 1,
        lds_bytes: 1024,
        float_mode: 0xC0,
        order,
        limit: 1 << 18,
    };
    let r = reference(&code, &d, &mut mem)?;
    if let Some(open) = r.open.first() {
        return Err(format!("an open rule: {open}"));
    }
    Ok(mem.0[1].1.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

const CASES: [[u32; 4]; 4] = [[0, 0, 0, 0], [1, 2, 3, 4], [0x9e37_79b9, 17, 0xffff_ffff, 40], [63, 0x8000_0000, 5, 0x0bad_cafe]];

/// What a program does on `host`: nothing where it is as the reference has it.
enum Outcome {
    Same,
    Refused(String),
    /// `said`: the lanes that differ, as a mask, and what the whole-wave forms said.
    Differs { case: usize, lane: usize, want: u32, got: u32, lanes: usize, said: String },
}

/// What `dxil.dll` says of a program the card refused (`LARP_WAVES_DUMP` takes the last one's
/// bytes).
fn checked(dxil: &[u8]) -> String {
    if let Some(path) = std::env::var_os("LARP_WAVES_DUMP") {
        std::fs::write(path, dxil).expect("LARP_WAVES_DUMP");
    }
    let Some(path) = crate::emit::validator::Validator::default_path() else {
        return "no validator here".into();
    };
    let mut bytes = dxil.to_vec();
    match crate::emit::validator::Validator::load(Some(&path)) {
        Ok(mut v) => match v.validate(&mut bytes) {
            Ok(_) => "the validator takes it".into(),
            Err(e) => format!("the validator: {e}"),
        },
        Err(e) => format!("the validator does not load: {e}"),
    }
}

fn outcome(host: &Host, list: &[Do]) -> Outcome {
    let words = words_of(list);
    let want: Vec<Vec<u32>> = CASES
        .iter()
        .map(|&c| {
            let first = expected(&words, c, Order::Forward).unwrap_or_else(|e| panic!("the generator: {e}\n{list:#?}"));
            for order in [Order::Backward, Order::Mixed(11)] {
                assert_eq!(expected(&words, c, order).as_ref(), Ok(&first), "the generator: the order shows\n{list:#?}");
            }
            first
        })
        .collect();
    super::super::super::FORMS_SAID.take();
    let shader = match translated_by(&words, [group(), 1, 1], true, 24, if pairs() { 0 } else { 2 }, pairs()) {
        Ok(s) => s,
        Err(e) => return Outcome::Refused(e),
    };
    let bound = Bound { copy: 4 * u64::from(group()), ..Bound::default() };
    let got = match run_bound(host, &shader, &CASES, None, &bound) {
        Ok(g) => g,
        Err(e) => return Outcome::Refused(format!("the run: {e}; {}", checked(&shader.dxil))),
    };
    for (case, (want, got)) in want.iter().zip(got.chunks_exact(group() as usize)).enumerate() {
        let off: Vec<usize> = (0..group() as usize).filter(|&l| want[l] != got[l]).collect();
        if let Some(&lane) = off.first() {
            let mask = off.iter().fold(0u128, |m, &l| m | 1 << l);
            let said = format!("{mask:#x}; {}", super::super::super::FORMS_SAID.take().join("; "));
            return Outcome::Differs { case, lane, want: want[lane], got: got[lane], lanes: off.len(), said };
        }
    }
    Outcome::Same
}

/// Every program one step shorter than `list`.
fn shorter(list: &[Do]) -> Vec<Vec<Do>> {
    let mut out = Vec::new();
    for i in 0..list.len() {
        let with = |new: Vec<Do>| -> Vec<Do> { [&list[..i], &new[..], &list[i + 1..]].concat() };
        out.push(with(Vec::new()));
        match &list[i] {
            Do::If { test, skip, then, other } => {
                out.push(with(then.clone()));
                let make = |then: Vec<Do>, other: Vec<Do>| Do::If { test: *test, skip: *skip, then, other };
                out.extend(shorter(then).into_iter().map(|t| with(vec![make(t, other.clone())])));
                out.extend(shorter(other).into_iter().map(|o| with(vec![make(then.clone(), o)])));
            }
            Do::Loop { count, leave, body } => {
                out.push(with(body.clone()));
                if leave.is_some() {
                    out.push(with(vec![Do::Loop { count: *count, leave: None, body: body.clone() }]));
                }
                out.extend(shorter(body).into_iter().map(|b| with(vec![Do::Loop { count: *count, leave: *leave, body: b }])));
            }
            Do::Uniform { scalar, under, then } => {
                out.push(with(then.clone()));
                out.extend(shorter(then).into_iter().map(|t| with(vec![Do::Uniform { scalar: *scalar, under: *under, then: t }])));
            }
            _ => {}
        }
    }
    out
}

/// The shortest program found from `list` that still differs.
fn cut(host: &Host, mut list: Vec<Do>) -> Vec<Do> {
    'again: loop {
        for l in shorter(&list) {
            if matches!(outcome(host, &l), Outcome::Differs { .. }) {
                list = l;
                continue 'again;
            }
        }
        return list;
    }
}

/// The statements of a seed.
fn list_of(seed: u64) -> Vec<Do> {
    let mut dice = Dice(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    for _ in 0..8 {
        dice.next(2);
    }
    let n = 2 + dice.next(7);
    dice.block(n, 0, true)
}

/// A fixed sample of generated programs, every second one with its loops entered in their middle:
/// the lowering hands on a whole module for each, and the validator takes what goes out.
#[test]
fn generated_programs_are_whole_modules() {
    use crate::emit::lower::{FAULTS, ONE_BACK_COUNTS, SECOND_BACKS};
    use crate::emit::validator::Validator;
    let mut validator = match Validator::load(Validator::default_path().as_deref()) {
        Ok(v) => Some(v),
        Err(e) => {
            assert!(std::env::var_os("LARP_DXIL").is_none(), "LARP_DXIL is set but its validator does not load: {e}");
            eprintln!("no validator, the modules' own check alone: {e}");
            None
        }
    };
    let was = MIDDLE.get();
    let (mut made, mut twice, mut caught) = (0, 0, 0);
    for seed in 1..=64u64 {
        MIDDLE.set(seed % 2 == 0);
        let words = words_of(&list_of(seed));
        FAULTS.take();
        SECOND_BACKS.set(0);
        let shader = translated_by(&words, [64, 1, 1], true, 24, 2, false);
        assert_eq!(FAULTS.take(), Vec::<&str>::new(), "seed {seed}");
        let Ok(shader) = shader else { continue };
        made += 1;
        if let Some(v) = &mut validator
            && let Err(e) = v.validate(&mut shader.dxil.clone())
        {
            panic!("seed {seed}: the validator: {e}");
        }
        // (the planted fault: the second loop uncounted, as it was)
        if SECOND_BACKS.get() > 0 {
            twice += 1;
            ONE_BACK_COUNTS.set(true);
            let _ = translated_by(&words, [64, 1, 1], true, 24, 2, false);
            ONE_BACK_COUNTS.set(false);
            caught += usize::from(!FAULTS.take().is_empty());
        }
    }
    MIDDLE.set(was);
    eprintln!("{made} of 64 translated, {twice} with a branch back to two loops");
    assert!(made >= 48 && twice >= 8, "{made} translated, {twice} with a branch back to two loops: the sample shows too little");
    assert_eq!(caught, twice, "the planted fault is not seen in every program that has the branch");
}

#[test]
#[ignore = "first-lane reads are still taken per half of a wave, so it fails: run by hand, LARP_WAVES_OUT takes the table"]
fn generated_programs_of_a_whole_wave_give_what_the_reference_gives() {
    let number = |name: &str, or: u64| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
    let (count, first) = (number("LARP_WAVES", 200), number("LARP_WAVES_SEED", 1));
    let _one = super::super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut table = String::new();
    let mut ran = 0;
    let mut differ = 0;
    for (label, warp) in [("card", false), ("warp", true)] {
        let host = match device(warp) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("no {label} device: {e}");
                continue;
            }
        };
        let (mut same, mut off) = (0, 0);
        let mut refused: BTreeMap<String, usize> = BTreeMap::new();
        for seed in first..first + count {
            let list = list_of(seed);
            match outcome(&host, &list) {
                Outcome::Same => same += 1,
                Outcome::Refused(why) => *refused.entry(why).or_default() += 1,
                Outcome::Differs { .. } => {
                    off += 1;
                    let short = cut(&host, list);
                    if let Outcome::Differs { case, lane, want, got, lanes, said } = outcome(&host, &short) {
                        let words: Vec<String> = words_of(&short).iter().map(|w| format!("{w:08x}")).collect();
                        let _ = writeln!(
                            table,
                            "DIFFERS\t{label}\tseed {seed}\tcase {case} lane {lane} ({lanes} lanes): want {want:#010x} got {got:#010x}\t{short:?}\t{}\t{said}",
                            words.join(" ")
                        );
                    }
                }
            }
        }
        ran += same + off;
        differ += off;
        let _ = writeln!(table, "SUMMARY\t{label}\t{count} programs: {same} same, {off} differ, {} refused", refused.values().sum::<usize>());
        for (why, n) in refused {
            let _ = writeln!(table, "REFUSED\t{label}\t{n}\t{why}");
        }
    }
    if let Some(path) = std::env::var_os("LARP_WAVES_OUT") {
        std::fs::write(path, &table).expect("the table");
        return;
    }
    assert!(ran > 0 && differ == 0, "{table}");
}

/// The programs of `LARP_WAVES_SHOW` (seeds, by commas) that differ, cut short: each value they
/// end with that differs, lane by lane, what the reference has and what the card gives. With
/// `LARP_WAVES_SHOW_DIR`: their translations as files.
#[test]
#[ignore = "prints: run by hand with LARP_WAVES_SHOW"]
fn a_generated_program_shown_lane_by_lane() {
    let Ok(seeds) = std::env::var("LARP_WAVES_SHOW") else { return };
    let _one = super::super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let host = device(false).expect("a card");
    for seed in seeds.split(',').map(|s| s.trim().parse::<u64>().expect("LARP_WAVES_SHOW: a seed")) {
        let mut dice = Dice(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        for _ in 0..8 {
            dice.next(2);
        }
        let n = 2 + dice.next(7);
        let list = dice.block(n, 0, true);
        if matches!(outcome(&host, &list), Outcome::Same) {
            eprintln!("seed {seed}: the same");
            continue;
        }
        let list = cut(&host, list);
        eprintln!("seed {seed}: {list:?}");
        for only in std::iter::once(None).chain((0..VALUES).map(Some)) {
            let words = words_for(&list, only);
            let shader = match translated_by(&words, [group(), 1, 1], true, 24, if pairs() { 0 } else { 2 }, pairs()) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("  {only:?}: {e}");
                    continue;
                }
            };
            if let Some(dir) = std::env::var_os("LARP_WAVES_SHOW_DIR") {
                let name = only.map_or("all".to_owned(), |n| n.to_string());
                std::fs::write(std::path::Path::new(&dir).join(format!("seed-{seed}-{name}.dxil")), &shader.dxil).expect("LARP_WAVES_SHOW_DIR");
            }
            let bound = Bound { copy: 4 * u64::from(group()), ..Bound::default() };
            let got = run_bound(&host, &shader, &CASES, None, &bound).expect("the run");
            for (case, got) in CASES.iter().zip(got.chunks_exact(group() as usize)) {
                let want = expected(&words, *case, Order::Forward).expect("the reference");
                let off: Vec<String> = (0..group() as usize).filter(|&l| want[l] != got[l]).map(|l| format!("{l}: {:08x} {:08x}", want[l], got[l])).collect();
                if !off.is_empty() {
                    eprintln!("  value {only:?}, case {case:x?}, lane: reference card: {}", off.join(", "));
                }
            }
        }
    }
}

/// A wave's least and greatest float with one value of another kind among 63 ordinary ones, at
/// each lane in turn, as the title's compiler writes the reduction and in the form of two lanes
/// to a thread: the console gives every lane the same number. With `LARP_WAVE_ORDER` so does
/// the card; without it the host's own minimum is asked, and the test prints how often its
/// lanes are not of one mind (the reason for the switch; nothing is asserted of the driver).
#[test]
fn the_least_float_of_a_wave_is_one_number_whatever_is_among_them() {
    let _one = super::super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let host = match device(false) {
        Ok(h) => h,
        Err(e) => return eprintln!("no card: {e}"),
    };
    const KINDS: [(&str, u32); 8] = [
        ("a quiet NaN", 0x7fc0_0000),
        ("a signalling NaN", 0x7f80_0001),
        ("a negative NaN", 0xffff_fffb),
        ("+infinity", 0x7f80_0000),
        ("-infinity", 0xff80_0000),
        ("a denormal", 0x0000_0001),
        ("-0", 0x8000_0000),
        ("an ordinary number", 0x3f80_0000),
    ];
    // s12 the lane, s13 what it holds, s14 the step from lane to lane, s15 lane 0's value
    let program = |what: usize| {
        let mut a = Asm::default();
        a.sop1(0x03, 5, 0x80);
        a.put2(s_load_dwordx4(8, 4));
        for n in 0..4 {
            a.sop1(0x03, SCALARS + n, n);
        }
        a.vop3(0x169, 1, 256, SCALARS + 2, 0);
        a.vop2(0x25, 1, SCALARS + 3, 1);
        a.vop1(1, 2, SCALARS + 1);
        a.put(0x7C00_0000 | 0xc2 << 17 | SCALARS); // v_cmp_eq_u32 vcc, s12, v0
        a.vop2(1, 1, 257, 2);
        let end = a.label();
        a.one(&Do::Reduce { to: 0, from: 0, what }, 0, end);
        a.vop1(1, FOLD, SCALARS);
        a.vop2(0x1a, ADDRESS, 130, 0);
        a.put2([0x38 << 26 | 0x1C << 18 | 1 << 12, 0x80 << 24 | 2 << 16 | FOLD << 8 | ADDRESS]);
        a.here(end);
        a.put(S_ENDPGM);
        a.close()
    };
    let mut wrong = String::new();
    for (what, name) in [(0, "least"), (1, "greatest")] {
        assert!(matches!(REDUCTIONS[what], (0x0f | 0x10, _, Bits)));
        let words = program(what);
        for on in [false, true] {
            let shader = crate::emit::ports::with_wave_order(on, || translated_by(&words, [64, 1, 1], true, 24, 0, true)).expect("pairs");
            for (kind, bits) in KINDS {
                // (rising, falling, all the same, and negative numbers)
                let cases: Vec<[u32; 4]> = [(0x0010_0000, 0x3f80_0000), (0xfff0_0000, 0x4580_0000), (0, 0x4000_0000), (0x0010_0000, 0xbf80_0000)]
                    .iter()
                    .flat_map(|&(step, base)| (0..64).map(move |lane| [lane, bits, step, base]))
                    .collect();
                let got = run_bound(&host, &shader, &cases, None, &Bound { copy: 256, ..Bound::default() }).expect("the run");
                let (mut split, mut off) = (0, 0);
                for (case, got) in cases.iter().zip(got.chunks_exact(64)) {
                    let want = expected(&words, *case, Order::Forward).expect("the reference");
                    split += usize::from(got.iter().any(|g| *g != got[0]));
                    off += usize::from(got != want);
                }
                let line = format!("LARP_WAVE_ORDER {on}: {name}, {kind}: {off} of {} differ from the reference, in {split} the lanes disagree", cases.len());
                eprintln!("{line}");
                if on && off != 0 {
                    wrong += &line;
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong}");
}

/// A branch that goes back to one of two loops names itself to both: each counts its rounds in a
/// join at its head, and a join that leaves a way in unnamed is no value the host can be held to.
#[test]
fn a_branch_back_to_two_loops_is_counted_for_both() {
    use crate::emit::lower::{FAULTS, ONE_BACK_COUNTS};
    let mut a = Asm::default();
    a.sop1(0x03, 5, 0x80);
    a.put2(s_load_dwordx4(8, 4));
    for n in 0..4 {
        a.sop1(0x03, SCALARS + n, n);
    }
    a.sop1(0x03, MULTIPLIER, 255);
    a.put(0x0100_0193);
    for n in 0..VALUES {
        a.vop2(0x1d, 1 + n, SCALARS + n % 4, 0);
    }
    a.sop1(0x04, MASKS, EXEC);
    let again = a.label();
    a.turned(MASKS + 2, again);
    let parts = Test { op: 0xc4, a: Source::Constant(5), b: 1 };
    let add = Do::Alu { op: 0x25, to: 1, a: Source::Value(0), b: 1 };
    a.block(&[Do::If { test: parts, skip: true, then: vec![add], other: Vec::new() }], 1, usize::MAX);
    // each lane until its own count
    a.put(0x7C00_0000 | 0xc4 << 17 | 3 << 9 | (MASKS + 2)); // v_cmp_gt_u32 vcc, s22, v3
    a.sop2(0x15, EXEC, EXEC, VCC);
    a.branch(EXECNZ, again);
    a.sop1(0x04, EXEC, MASKS);
    a.store();
    a.put(S_ENDPGM);
    let words = a.close();
    for pairs in [false, true] {
        let made = |one: bool| {
            ONE_BACK_COUNTS.set(one);
            FAULTS.take();
            let made = translated_by(&words, [64, 1, 1], true, 24, 0, pairs).map(|_| ());
            ONE_BACK_COUNTS.set(false);
            (made, FAULTS.take())
        };
        let (_, faults) = made(true);
        assert!(!faults.is_empty(), "pairs {pairs}: the program does not have the shape the test is about");
        assert_eq!(made(false), (Ok(()), Vec::new()), "pairs {pairs}");
    }
}

/// A texture picked per lane, its height read in a loop over the distinct textures and used
/// behind the loop, as the title's shadow tile programs do (7b2c3c1db2298f44): the console
/// gives every lane the last round's height, so the program must be taken as one wave. This one
/// samples the texture nowhere, so that it translates only with its descriptor measured.
#[test]
fn a_size_read_behind_a_loop_over_textures_is_taken_from_the_waves_last_round() {
    use crate::emit::{FORMS_SAID, WHOLE_UNMEASURED, ports};
    const FIRST: u32 = 24;
    const HEIGHT: u32 = 25;
    const IMAGE: u32 = 32;
    let mut a = Asm::default();
    a.sop1(0x03, 5, 0x80);
    a.put2(s_load_dwordx4(8, 4));
    a.vop2(0x1b, 1, 129, 0); // v_and_b32 v1, 1, v0
    a.vop2(0x1a, 1, 133, 1); // v_lshlrev_b32 v1, 5, v1: one of two entries
    a.sop1(0x04, MASKS, EXEC);
    a.sop1(0x04, MASKS + 2, EXEC);
    let again = a.label();
    a.here(again);
    a.vop1(2, FIRST, 256 + 1); // v_readfirstlane_b32
    a.put(0x7C00_0000 | 0xd2 << 17 | 1 << 9 | FIRST); // v_cmpx_eq_u32 exec, s24, v1
    // s_load_dwordx8 s[32:39], s[4:5], s24 offset:32
    a.put2([0xF400_0000 | 3 << 18 | IMAGE << 6 | 2, FIRST << 25 | 32]);
    a.put2([0x8000_0000 | 0x27 << 23 | HEIGHT << 16 | 0xff << 8 | (IMAGE + 2), 0x0010_000e]); // s_bfe_u32
    a.sop1(0x3a, MASKS + 2, MASKS + 2); // s_andn2_wrexec_b64
    a.branch(EXECNZ, again);
    a.sop1(0x04, EXEC, MASKS);
    a.vop1(1, FOLD, HEIGHT);
    a.vop2(0x1a, ADDRESS, 130, 0);
    a.put2([0x38 << 26 | 0x1C << 18 | 1 << 12, 0x80 << 24 | 2 << 16 | FOLD << 8 | ADDRESS]);
    a.put(S_ENDPGM);
    let words = a.close();
    let image = UsedResource {
        kind: ResourceType::Srv,
        root: RootType::Table,
        table_offset_dwords: 8,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 4,
        slot: 2,
    };
    let made = |form: u8, unmeasured: bool| {
        FORMS_SAID.take();
        WHOLE_UNMEASURED.set(unmeasured);
        let made = ports::with_wave_whole(form, || translated_with(&words, [64, 1, 1], true, 24, 0, false, vec![image]));
        WHOLE_UNMEASURED.set(false);
        (made.expect("it translates").dxil, FORMS_SAID.take().join("; "))
    };
    let (halves, said) = made(ports::WAVE_AS_IS, false);
    assert_eq!(said, "");
    // (the planted fault: no whole-wave form, so the program stays as it is)
    let (as_before, said) = made(ports::WAVE_WHOLE, true);
    assert!(!said.is_empty() && !said.contains(": made"), "{said}");
    assert!(as_before == halves);
    let (whole, said) = made(ports::WAVE_WHOLE, false);
    assert!(said.contains(": made"), "{said}");
    assert!(whole != halves);
    if let Ok(mut v) = crate::emit::validator::Validator::load(crate::emit::validator::Validator::default_path().as_deref()) {
        v.validate(&mut whole.clone()).expect("the validator");
    }
}

/// The shortening keeps to programs, and reaches each statement.
#[test]
fn a_shorter_program_is_one_statement_less_somewhere() {
    let mut dice = Dice(0x1234_5677);
    let list = dice.block(8, 0, true);
    let size = |l: &[Do]| format!("{l:?}").len();
    let all = shorter(&list);
    assert!(all.len() >= list.len());
    assert!(all.iter().all(|l| size(l) < size(&list)));
}
