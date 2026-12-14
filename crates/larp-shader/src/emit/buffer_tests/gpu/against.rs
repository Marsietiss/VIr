//! TRANSLATOR-2, piece 2c: every vector instruction the reference knows, in every form the
//! tables and the modifiers allow, translated by the production path and run on the card and on
//! WARP, its result bit by bit against the reference's ([`crate::reference`]).
//!
//! A check is one instruction between the loads of its operands and the store of its result,
//! one thread wide. [`PACK`] of them go in a program, each with a dword of its own, and the first
//! check of a kind that differs is run again in a program of its own, so that a difference names
//! the instruction and nothing else. What only
//! shows between lanes or in control flow is not covered here.
//!
//! `LARP_AGAINST=<text>` keeps the programs whose name holds the text; `LARP_AGAINST_OUT=<file>`
//! takes the table of results. Without a file the test holds the differences to [`KNOWN`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use super::*;
use crate::gfx10::{Encoding, dwords_of, opcodes_of};
use crate::reference::{Dispatch, Memory, Order, run as reference};

const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;
/// The result's registers.
const OUT: u32 = 6;
/// A register holding 1.
const ONE: u32 = 5;

const fn v(n: u32) -> u32 {
    256 + n
}

/// The modifiers of one program.
#[derive(Clone, Copy, Debug, Default)]
struct Mods {
    neg: u32,
    abs: u32,
    opsel: u32,
    opsel_hi: u32,
    clamp: bool,
    omod: u32,
    /// Source 0 as this operand code instead of a register, with its literal.
    constant: Option<(u32, u32)>,
    /// SDWA: destination select, unused, source selects, sign extension of the sources.
    sdwa: Option<(u32, u32, u32, u32, u32)>,
}

impl Mods {
    fn text(&self) -> String {
        let mut t = String::new();
        for (what, x) in [("neg", self.neg), ("abs", self.abs), ("opsel", self.opsel), ("opsel_hi", self.opsel_hi), ("omod", self.omod)] {
            if x != 0 {
                let _ = write!(t, " {what}={x}");
            }
        }
        if self.clamp {
            t.push_str(" clamp");
        }
        if let Some((code, literal)) = self.constant {
            let _ = write!(t, " src0={}", if code == 255 { format!("{literal:#010x}") } else { format!("code{code}") });
        }
        if let Some((d, u, a, b, s)) = self.sdwa {
            let _ = write!(t, " sdwa(dst={d} unused={u} src={a},{b} sext={s})");
        }
        t
    }
}

/// What is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Take {
    Low,
    High,
    Carry,
}

/// The words of `name` with its operands in v1.. and its result in [`OUT`].
fn encode(encoding: Encoding, op: u32, name: &str, m: &Mods) -> Option<Vec<u32>> {
    let (_, n) = dwords_of(name);
    let mut next = 1;
    let mut at = [0; 3];
    for (a, n) in at.iter_mut().zip(n) {
        // (the registers loaded are v1 to v4: a source past them starts over)
        if next + u32::from(n) > 5 {
            next = 1;
        }
        *a = next;
        next += u32::from(n);
    }
    let [a, b, c] = at;
    let (src0, literal) = match m.constant {
        Some((code, x)) => (code, (code == 255).then_some(x)),
        None => (v(a), None),
    };
    let mask_in = name.ends_with("_co_ci_u32") || name == "v_cndmask_b32";
    let compares = name.starts_with("v_cmp");
    let mut w = match encoding {
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc => {
            let (s0, extra) = match m.sdwa {
                None => (src0, None),
                Some((d, u, x, y, sext)) => {
                    let mut e = a | x << 16 | y << 24 | (sext & 1) << 19 | (sext >> 1 & 1) << 27;
                    e |= (m.neg & 1) << 20 | (m.neg >> 1 & 1) << 28 | (m.abs & 1) << 21 | (m.abs >> 1 & 1) << 29;
                    if !compares {
                        e |= d << 8 | u << 11 | u32::from(m.clamp) << 13 | m.omod << 14;
                    }
                    (0xF9, Some(e))
                }
            };
            let first = match encoding {
                Encoding::Vop1 => 0x7E00_0000 | OUT << 17 | op << 9 | s0,
                Encoding::Vop2 => op << 25 | OUT << 17 | b << 9 | s0,
                _ => 0x7C00_0000 | op << 17 | b << 9 | s0,
            };
            let mut w = vec![first];
            w.extend(extra);
            w
        }
        Encoding::Vop3 => {
            let vop3b = name.contains("_co_") || name.starts_with("v_mad_u64") || name.starts_with("v_mad_i64");
            let dst = if compares { VCC_LO } else { OUT };
            let mid = if vop3b { VCC_LO << 8 } else { m.abs << 8 | m.opsel << 11 };
            let src2 = if mask_in { VCC_LO } else { v(c) };
            vec![
                0xD400_0000 | op << 16 | u32::from(m.clamp) << 15 | mid | dst,
                m.neg << 29 | m.omod << 27 | src2 << 18 | v(b) << 9 | src0,
            ]
        }
        Encoding::Vop3p => vec![
            0xCC00_0000 | op << 16 | u32::from(m.clamp) << 15 | (m.opsel_hi >> 2 & 1) << 14 | m.opsel << 11 | m.abs << 8 | OUT,
            m.neg << 29 | (m.opsel_hi & 3) << 27 | v(c) << 18 | v(b) << 9 | src0,
        ],
        _ => return None,
    };
    if name.contains("ak_f") || name.contains("mk_f") {
        w.push(literal.unwrap_or(0x3fc0_1234));
    } else {
        w.extend(literal);
    }
    Some(w)
}

/// The program's middle: v5 = 1, VCC from v4, the result's registers from v4, the instruction,
/// and what is stored in v0.
fn body(name: &str, words: &[u32], take: Take) -> Vec<u32> {
    let mut w = vec![
        vop1(1, ONE as u8, 129),
        vop1(1, OUT as u8, vgpr(4)),
        vop1(1, OUT as u8 + 1, vgpr(4)),
        // v7 = v4 & 1; v_cmp_ne_u32 vcc_lo, 0, v7
        vop2(0x1b, OUT as u8 + 1, 4, 129),
        0x7C00_0000 | 0xc5 << 17 | (OUT + 1) << 9 | 128,
        vop1(1, OUT as u8 + 1, vgpr(4)),
    ];
    if name.starts_with("v_cmpx") {
        w.push(vop1(1, 0, 128));
        w.extend(words);
        w.push(vop1(1, 0, 129));
        w.push(s_mov_b32(EXEC_LO as u8, 129));
        return w;
    }
    w.extend(words);
    w.push(match take {
        Take::Low => vop1(1, 0, vgpr(OUT as u8)),
        Take::High => vop1(1, 0, vgpr(OUT as u8 + 1)),
        // v_cndmask_b32 v0, 0, v5, vcc
        Take::Carry => vop2(1, 0, ONE as u8, 128),
    });
    w
}

/// The words of a program of these checks (at most 64), each from the case's values on, the
/// results stored one after another. The rest is as [`super::build_cs_full`] puts it.
fn program(checks: &[Vec<u32>]) -> Vec<u32> {
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    for (k, body) in checks.iter().enumerate() {
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, sgpr(i)));
        }
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 4 * k as u16));
    }
    words.push(S_ENDPGM);
    words
}

/// Checks in a program.
const PACK: usize = 32;

/// One check: its name, its words, and per case what the reference has.
struct Check {
    label: String,
    body: Vec<u32>,
    want: Vec<Want>,
}

/// The reference's dword, the bits of it that are known, and whether it is only near.
#[derive(Clone, Copy)]
struct Want {
    dword: u32,
    known: u32,
    near: bool,
}

/// What `checks` in one program give on `host`: per case, a dword each.
fn results(host: &Host, shader: &HostShader, cases: &[[u32; 4]], n: usize) -> Result<Vec<Vec<u32>>, String> {
    let got = run_bound(host, shader, cases, None, &Bound { copy: 256, ..Bound::default() })?;
    Ok(got.chunks_exact(64).map(|c| c[..n].to_vec()).collect())
}

/// `words`, one thread wide, through the production translation, or why it refuses.
fn translated(words: &[u32]) -> Result<HostShader, String> {
    translated_as(words, [1, 1, 1], false, 8, 0)
}

/// [`translated`] for a group of `threads`; `lds`: its memory in granules of 512 bytes.
pub(super) fn translated_as(words: &[u32], threads: [u32; 3], wave64: bool, vgprs: u16, lds: u32) -> Result<HostShader, String> {
    translated_by(words, threads, wave64, vgprs, lds, false)
}

/// [`translated_as`]; `pairs`: in the form of two console lanes to a host thread
/// (`emit::lane_pairs`) and no other, refused where that form refuses the program.
pub(super) fn translated_by(words: &[u32], threads: [u32; 3], wave64: bool, vgprs: u16, lds: u32, pairs: bool) -> Result<HostShader, String> {
    translated_with(words, threads, wave64, vgprs, lds, pairs, Vec::new())
}

/// [`translated_by`], with `more` entries of the table the output view is the first of.
pub(super) fn translated_with(
    words: &[u32],
    threads: [u32; 3],
    wave64: bool,
    vgprs: u16,
    lds: u32,
    pairs: bool,
    more: Vec<UsedResource>,
) -> Result<HostShader, String> {
    let root = |root, sgprs, user_data, slot| RootParam { root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs,
        layout: vec![root(RootType::Constants, 4, 0, 0), root(RootType::Table, 1, 4, 1)],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }]
        .into_iter()
        .chain(more)
        .collect(),
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | lds << 15, threads }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let text = |e: &dyn std::fmt::Debug| format!("{e:?}");
    let p = ir::build(&native.code, native.wave64, native.vgprs).map_err(|e| text(&e))?;
    let st = structure::structure(&p).map_err(|e| text(&e))?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).map_err(|e| text(&e))?;
    let io = io::raise(&p, &native).map_err(|e| text(&e))?;
    let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
    // (for a card of 32-lane waves, as this one is: the forms a game gets here)
    let was = lower::TEST_HOST_WAVE32.replace(Some(true));
    let made = if pairs {
        super::super::super::lane_pairs(&c, &native, &p).map(|(shader, _)| shader)
    } else {
        super::super::super::emit(&c, &native, &p, &st, &io, &res)
    };
    let made = made.map_err(|e| text(&e));
    lower::TEST_HOST_WAVE32.set(was);
    made
}

/// The dword the reference stores for `case`, and what it leaves open.
fn expected(words: &[u32], case: [u32; 4]) -> Result<Want, String> {
    let (dword, near) = stored(words, case)?;
    let (other, _) = crate::reference::num::other_nan(|| stored(words, case))?;
    Ok(Want { dword, known: !(dword ^ other), near })
}

fn stored(words: &[u32], case: [u32; 4]) -> Result<(u32, bool), String> {
    // (the program sets the high half to the constant 0)
    const TABLE: u64 = 0x1000;
    const DATA: u64 = 0x1_0000;
    let view = [DATA as u32, 0, 256, 3 << 28];
    let mut mem = Memory(vec![
        (TABLE, view.iter().flat_map(|w| w.to_le_bytes()).collect()),
        (DATA, vec![0; 256]),
    ]);
    let mut sgprs = case.to_vec();
    sgprs.push(TABLE as u32);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let d = Dispatch {
        wave64: false,
        vgprs: 8,
        threads: [1, 1, 1],
        sgprs,
        ids: 1,
        lds_bytes: 0,
        float_mode: 0xC0,
        order: Order::Forward,
        limit: 1000,
    };
    let r = reference(&code, &d, &mut mem)?;
    Ok((mem.read(DATA, 4)?, !r.open.is_empty()))
}

const SINGLES: [u32; 40] = [
    0, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 0x3f00_0000, 0xbf00_0000, 0x3fc0_0000, 0x4020_0000, 0xc020_0000,
    // The least normal, the greatest and the least denormal.
    0x0080_0000, 0x8080_0000, 0x007f_ffff, 0x0000_0001, 0x8000_0001, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0xffc0_0001,
    0x7f7f_ffff, 0xff7f_ffff, 0x3eaa_aaab, 0x3f80_0001, 0x3f7f_ffff, 0x3f80_0800, 0x4b80_0001, 0x4b00_0001,
    // Around the halves' ends: 65504, 65519.99, 65520, 2^-14, 2^-24, 2^-25 and just over.
    0x477f_e000, 0x477f_efff, 0x477f_f000, 0x3880_0000, 0x3380_0000, 0x3300_0000, 0x3300_0001, 0x387f_f000,
    // Around the whole numbers' ends: 2^31, 2^32, -2^31, 255.5, pi.
    0x4f00_0000, 0x4f80_0000, 0xcf00_0000, 0x437f_8000, 0x4049_0fdb, 0x4effffff,
];
const WHOLES: [u32; 22] = [
    0, 1, 2, 3, 7, 8, 15, 16, 24, 31, 32, 33, 63, 255, 0xffff, 0x1_0000, 0x7f_ffff, 0x80_0000, 0x7fff_ffff, 0x8000_0000, 0xffff_fffe, 0xffff_ffff,
];
const HALVES: [u16; 22] = [
    0, 0x8000, 0x3c00, 0xbc00, 0x3800, 0x3e00, 0x4100, 0xc100, 0x0400, 0x8400, 0x03ff, 0x0001, 0x8001, 0x7c00, 0xfc00, 0x7e00, 0xfe01,
    0x7bff, 0xfbff, 0x3555, 0x3c01, 0x3bff,
];

/// The operand values of one program: every pair of the special values, then mixtures.
fn values(name: &str) -> Vec<[u32; 4]> {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 32) as u32
    };
    let halves: Vec<u32> = HALVES.iter().enumerate().map(|(i, &h)| u32::from(h) | u32::from(HALVES[(i * 7 + 3) % 22]) << 16).collect();
    let last = name.rsplit('_').next().unwrap_or("");
    let special: Vec<u32> = match last {
        "f32" if name.starts_with("v_fma_mix") => SINGLES.iter().copied().step_by(2).chain(halves).collect(),
        "f32" | "f64" => SINGLES.to_vec(),
        _ if name.starts_with("v_fma_mix") => SINGLES.iter().copied().step_by(2).chain(halves).collect(),
        _ if last.ends_with("16") => halves,
        _ => WHOLES.to_vec(),
    };
    let mut out = Vec::new();
    let n = special.len();
    for (i, &a) in special.iter().enumerate() {
        for j in 0..n.min(12) {
            let b = special[(i + j * 5) % n];
            out.push([a, b, special[(i * 3 + j) % n], special[(i + j) % n]]);
        }
    }
    for k in 0..160 {
        let mut x = [0; 4];
        for x in &mut x {
            let r = random();
            *x = match (k % 4, last) {
                (0, _) => special[r as usize % n],
                // (a float between 2^-12 and 2^12, where sums cancel and products round)
                (1 | 2, "f32") => r & 0x807f_ffff | (115 + (r >> 23) % 24) << 23,
                _ => r,
            };
        }
        out.push(x);
    }
    out
}

/// The programs of an instruction: what is read of it, with which modifiers.
fn forms(encoding: Encoding, name: &str) -> Vec<Mods> {
    let plain = Mods::default();
    let mut out = vec![plain];
    let constants = [(242, 0), (248, 0), (192, 0), (193, 0), (255, 0x3f8c_cccd), (255, 0x4248_3555)];
    if encoding == Encoding::Vop3p {
        out.clear();
        // (the usual form of a packed one reads the high halves for the high result)
        let hi = if name.starts_with("v_pk_") { 7 } else { 0 };
        for opsel_hi in [hi, 0, 7, 1, 2, 4] {
            for opsel in [0, 7, 1] {
                out.push(Mods { opsel, opsel_hi, ..plain });
            }
        }
        for (neg, abs) in [(1, 0), (2, 0), (4, 0), (0, 1), (0, 2), (0, 4), (7, 7)] {
            out.push(Mods { neg, abs, opsel_hi: hi, ..plain });
            out.push(Mods { neg, abs, opsel_hi: 7, opsel: 2, ..plain });
        }
        out.push(Mods { clamp: true, opsel_hi: hi, ..plain });
        out.push(Mods { clamp: true, opsel_hi: 7, ..plain });
        return out;
    }
    if name.starts_with("v_cmp") {
        // (some two hundred, all one code path: a few forms each)
        out.push(Mods { constant: Some(constants[0]), ..plain });
        out.push(Mods { constant: Some(constants[5]), ..plain });
        if encoding == Encoding::Vop3 {
            out.extend([(1, 0, 0), (2, 3, 0), (0, 0, 1), (0, 0, 2)].map(|(neg, abs, opsel)| Mods { neg, abs, opsel, ..plain }));
        } else {
            out.extend([(0, 1, 0), (3, 2, 3), (4, 5, 3), (6, 6, 0)].map(|(a, b, sext)| Mods { sdwa: Some((6, 0, a, b, sext)), ..plain }));
        }
        return out;
    }
    out.extend(constants.map(|c| Mods { constant: Some(c), ..plain }));
    if encoding == Encoding::Vop3 {
        for k in [1, 2, 4, 7] {
            out.push(Mods { neg: k, ..plain });
            out.push(Mods { abs: k, ..plain });
            out.push(Mods { neg: k, abs: k, ..plain });
            out.push(Mods { opsel: k, ..plain });
        }
        out.push(Mods { opsel: 8, ..plain });
        out.push(Mods { opsel: 15, ..plain });
        out.push(Mods { clamp: true, ..plain });
        for omod in 1..4 {
            out.push(Mods { omod, ..plain });
            out.push(Mods { omod, clamp: true, ..plain });
        }
    } else if !name.contains("mk_") && !name.contains("ak_") {
        // (those two have their literal where the selects would be)
        for (a, b) in [(0, 1), (1, 0), (2, 3), (3, 2), (4, 5), (5, 4), (6, 6), (6, 4)] {
            for sext in [0, 3] {
                out.push(Mods { sdwa: Some((6, 0, a, b, sext)), ..plain });
            }
        }
        for dst in 0..6 {
            for unused in 0..3 {
                out.push(Mods { sdwa: Some((dst, unused, 6, 6, 0)), ..plain });
            }
        }
        out.push(Mods { sdwa: Some((6, 0, 6, 6, 0)), neg: 3, ..plain });
        out.push(Mods { sdwa: Some((6, 0, 6, 6, 0)), abs: 3, ..plain });
        out.push(Mods { sdwa: Some((6, 0, 6, 6, 0)), clamp: true, ..plain });
    }
    out
}

/// What of `name` a program can store.
fn takes(name: &str) -> &'static [Take] {
    match name {
        n if n.starts_with("v_cmpx") => &[Take::Low],
        n if n.starts_with("v_cmp") => &[Take::Carry],
        n if n.contains("_co_") => &[Take::Low, Take::Carry],
        n if dwords_of(n).0 == 2 => &[Take::Low, Take::High],
        _ => &[Take::Low],
    }
}

/// How `got` misses `want`: nothing where both are NaN of the result's width.
fn miss(name: &str, want: Want, got: u32) -> Option<&'static str> {
    let known = want.known;
    let want = want.dword;
    if (want ^ got) & known == 0 {
        return None;
    }
    let last = name.rsplit('_').next().unwrap_or("");
    let single = !name.starts_with("v_cmp") && (last == "f32" && !name.starts_with("v_cvt_pk") || name.starts_with("v_cvt_f32_"));
    if single {
        let (w, g) = (f32::from_bits(want), f32::from_bits(got));
        let denormal = |x: u32| x & 0x7fff_ffff != 0 && x & 0x7f80_0000 == 0;
        return match () {
            () if w.is_nan() && g.is_nan() => None,
            () if w.is_nan() != g.is_nan() => Some("a NaN"),
            () if w == 0.0 && g == 0.0 => Some("a zero's sign"),
            () if w == 0.0 && denormal(got) => Some("a denormal kept"),
            () if g == 0.0 && denormal(want) => Some("a denormal flushed"),
            () if want.abs_diff(got) == 1 => Some("the last place"),
            () => Some("the value"),
        };
    }
    if last == "f16" || name == "v_cvt_f16_f32" {
        let nan = |h: u32| h & 0x7fff > 0x7c00;
        let same = |at: u32| {
            let (w, g) = (want >> at & 0xffff, got >> at & 0xffff);
            w == g || nan(w) && nan(g)
        };
        if same(0) && same(16) {
            return None;
        }
        return Some(match (same(0), same(16)) {
            (true, _) => "the high half",
            (_, true) => "the low half",
            _ => "both halves",
        });
    }
    Some("the value")
}

/// The comparison of a whole table of instructions, as far as it has come.
struct Tally {
    hosts: Vec<(&'static str, Host)>,
    validator: Option<validator::Validator>,
    table: String,
    /// What the reference does not know, and in how many forms.
    not_known: BTreeMap<String, usize>,
    programs: usize,
    compared: u64,
    /// The differences on the card that [`KNOWN`] does not hold.
    new: Vec<String>,
}

impl Tally {
    fn new() -> Self {
        let hosts: Vec<(&str, Host)> = [("card", false), ("warp", true)]
            .into_iter()
            .filter_map(|(label, warp)| device(warp).map_err(|e| eprintln!("no {label} device: {e}")).ok().map(|h| (label, h)))
            .collect();
        assert!(!hosts.is_empty(), "no SM 6.6 device");
        let validator = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
        let table = if validator.is_none() { "NO VALIDATOR\n".to_owned() } else { String::new() };
        Self { hosts, validator, table, not_known: BTreeMap::new(), programs: 0, compared: 0, new: Vec::new() }
    }

    /// One more check of `name`, where the reference has a result for each case.
    fn check(&mut self, checks: &mut Vec<Check>, name: &str, label: String, body: Vec<u32>, cases: &[[u32; 4]]) {
        let alone = program(std::slice::from_ref(&body));
        match cases.iter().map(|&c| expected(&alone, c)).collect::<Result<Vec<_>, _>>() {
            Ok(want) => checks.push(Check { label, body, want }),
            Err(e) => {
                // (a form no program can have, or an instruction left for later)
                let why = e.rsplit(": ").next().unwrap_or("").to_owned();
                *self.not_known.entry(format!("{name}: {why}")).or_default() += 1;
            }
        }
    }

    /// Translates and runs `checks` of the instruction `name` and writes what differs.
    fn hold(&mut self, name: &str, checks: &[Check], cases: &[[u32; 4]]) {
        // What the translator refuses alone is named; the rest goes together.
        let mut packs: Vec<(Vec<&Check>, HostShader)> = Vec::new();
        for pack in checks.chunks(PACK) {
            let together = |checks: &[&Check]| translated(&program(&checks.iter().map(|c| c.body.clone()).collect::<Vec<_>>()));
            let all: Vec<&Check> = pack.iter().collect();
            if let Ok(s) = together(&all) {
                packs.push((all, s));
                continue;
            }
            let mut left = Vec::new();
            for c in all {
                match together(&[c]) {
                    Ok(_) => left.push(c),
                    Err(e) => {
                        let _ = writeln!(self.table, "REFUSED\t{}\t{e}", c.label);
                    }
                }
            }
            if !left.is_empty() {
                match together(&left) {
                    Ok(s) => packs.push((left, s)),
                    Err(e) => {
                        let _ = writeln!(self.table, "REFUSED\t{} and {} more, only together\t{e}", left[0].label, left.len() - 1);
                        self.new.push(left[0].label.clone());
                    }
                }
            }
        }
        // What Microsoft's validator says of them, where it is here.
        if let Some(v) = &mut self.validator {
            for (pack, shader) in &packs {
                if let Err(e) = v.validate(&mut shader.dxil.clone()) {
                    let _ = writeln!(self.table, "INVALID\t{} and {} more\t{}", pack[0].label, pack.len() - 1, e.replace(['\n', '\r', '\t'], " "));
                    self.new.push(pack[0].label.clone());
                }
            }
        }
        let mut shown: BTreeSet<(&str, &str)> = BTreeSet::new();
        for (pack, shader) in &packs {
            self.programs += pack.len();
            for (device, host) in &self.hosts {
                let got = match results(host, shader, cases, pack.len()) {
                    Ok(got) => got,
                    Err(e) => {
                        let _ = writeln!(self.table, "FAILED\t{} and {} more\t{device}\t{e}", pack[0].label, pack.len() - 1);
                        self.new.push(pack[0].label.clone());
                        continue;
                    }
                };
                for (k, check) in pack.iter().enumerate() {
                    // By kind: how many, the first, and whether the reference is only near.
                    let mut kinds: BTreeMap<&str, (usize, usize, u32, u32, bool)> = BTreeMap::new();
                    for (i, (&want, got)) in check.want.iter().zip(&got).enumerate() {
                        self.compared += 1;
                        if let Some(kind) = miss(name, want, got[k]) {
                            kinds.entry(kind).or_insert((0, i, want.dword, got[k], want.near)).0 += 1;
                        }
                    }
                    for (kind, (n, at, want, got, near)) in kinds {
                        // The first of a kind once more, alone.
                        let alone = if shown.insert((*device, kind)) {
                            match translated(&program(std::slice::from_ref(&check.body))).and_then(|s| results(host, &s, cases, 1)) {
                                Ok(r) if r[at][0] == got => "\talone too".to_owned(),
                                Ok(r) => format!("\tALONE {:#010x}", r[at][0]),
                                Err(e) => format!("\tALONE {e}"),
                            }
                        } else {
                            String::new()
                        };
                        let what = if near { "NEAR" } else { "MISS" };
                        let _ = writeln!(
                            self.table,
                            "{what}\t{}\t{device}\t{kind}\t{n}/{}\t{:08x?}\twant {want:#010x}\tgot {got:#010x}{alone}",
                            check.label,
                            cases.len(),
                            cases[at]
                        );
                        if !near && *device == "card" && !KNOWN.contains(&(name, kind)) {
                            self.new.push(format!("{}: {kind}", check.label));
                        }
                    }
                }
            }
        }
    }

    /// The table to `LARP_AGAINST_OUT`, or the differences held to [`KNOWN`].
    fn end(mut self) {
        for (what, n) in &self.not_known {
            let _ = writeln!(self.table, "REFERENCE\t{what}\t{n} forms");
        }
        let summary = format!("{} checks, {} results compared, {} differ on the card", self.programs, self.compared, self.new.len());
        let _ = writeln!(self.table, "SUMMARY\t{summary}");
        if let Some(path) = std::env::var_os("LARP_AGAINST_OUT") {
            std::fs::write(path, &self.table).expect("the table");
            eprintln!("{summary}");
            return;
        }
        assert!(self.programs > 0 && self.new.is_empty(), "{summary}:\n{}", self.new.join("\n"));
    }
}

/// Differences accepted for now, each with its reason: (instruction, kind).
const KNOWN: &[(&str, &str)] = &[];

#[test]
#[ignore = "lists what still differs from the reference, so it fails until those are mended: run by hand, LARP_AGAINST_OUT takes the table"]
fn every_vector_instruction_gives_what_the_reference_gives() {
    let only = std::env::var("LARP_AGAINST").unwrap_or_default();
    let _one = super::super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut tally = Tally::new();
    for encoding in [Encoding::Vop1, Encoding::Vop2, Encoding::Vopc, Encoding::Vop3, Encoding::Vop3p] {
        for (op, name) in opcodes_of(encoding) {
            if !name.contains(only.as_str()) || matches!(name, "v_nop" | "v_readfirstlane_b32") {
                continue;
            }
            let cases = values(name);
            let mut checks = Vec::new();
            for mods in forms(encoding, name) {
                let Some(words) = encode(encoding, op.into(), name, &mods) else { continue };
                for &take in takes(name) {
                    let body = body(name, &words, take);
                    let label = format!("{encoding:?} {name}{} {take:?}", mods.text());
                    tally.check(&mut checks, name, label, body, &cases);
                }
            }
            tally.hold(name, &checks, &cases);
        }
    }
    tally.end();
}

/// The scalar result's registers, and those holding its old value before the instruction.
const SOUT: u32 = 14;

/// The operation number of `name`.
fn opcode(encoding: Encoding, name: &str) -> u32 {
    opcodes_of(encoding).into_iter().find(|o| o.1 == name).expect("an opcode").0.into()
}

fn sop2(name: &str, dst: u32, a: u32, b: u32) -> u32 {
    2 << 30 | opcode(Encoding::Sop2, name) << 23 | dst << 16 | b << 8 | a
}

/// The program's middle for the scalar instruction `words`: SCC from bit 0 of s3 and the
/// result's registers from s[2:3] before it, and what is stored in v0.
fn scalar_body(words: &[u32], take: Take) -> Vec<u32> {
    let mut w = vec![s_mov_b32(SOUT as u8, 2), s_mov_b32(SOUT as u8 + 1, 3), sop2("s_and_b32", 12, 3, 129)];
    w.extend(words);
    if take == Take::Carry {
        w.push(sop2("s_cselect_b32", SOUT, 129, 128));
    }
    w.push(vop1(1, 0, sgpr(SOUT as u8 + u8::from(take == Take::High))));
    w
}

/// Every form of the scalar instruction `name`: its words, and what is said of its sources. The
/// operands are s[0:3]; each source also as constants, whole, negative, float and literal.
fn scalar_forms(encoding: Encoding, op: u32, name: &str) -> Vec<(Vec<u32>, String)> {
    const CONSTANTS: [(u32, u32); 13] = [
        (128, 0), (129, 0), (133, 0), (192, 0), (193, 0), (200, 0), (208, 0), (242, 0), (243, 0), (248, 0),
        (255, 0x8000_0001), (255, 0x0005_0003), (255, 0x3f8c_cccd),
    ];
    if encoding == Encoding::Sopk {
        return [0u32, 1, 5, 0x7fff, 0x8000, 0xfff8, 0xffff]
            .into_iter()
            .map(|k| (vec![0xB000_0000 | op << 23 | SOUT << 16 | k], format!(" imm={k:#06x}")))
            .collect();
    }
    let (_, first, _) = crate::gfx10::salu_dwords_of(name);
    let second = if first == 2 { 2 } else { 1 };
    let word = |a: u32, b: u32| match encoding {
        Encoding::Sop1 => 0x17D << 23 | SOUT << 16 | op << 8 | a,
        Encoding::Sopc => 0x17E << 23 | op << 16 | b << 8 | a,
        _ => 2 << 30 | op << 23 | SOUT << 16 | b << 8 | a,
    };
    let mut out = vec![(vec![word(0, second)], String::new())];
    for (code, x) in CONSTANTS {
        let said = if code == 255 { format!("{x:#010x}") } else { format!("code{code}") };
        let literal = (code == 255).then_some(x);
        out.push((std::iter::once(word(code, second)).chain(literal).collect(), format!(" src0={said}")));
        if encoding != Encoding::Sop1 {
            out.push((std::iter::once(word(0, code)).chain(literal).collect(), format!(" src1={said}")));
        }
    }
    out
}

/// Scalar instructions that are no arithmetic on two values: program control, EXEC, the mode and
/// the wait counters, and indexed registers.
fn scalar_control(name: &str) -> bool {
    ["saveexec", "wrexec", "pc_b64", "rfe", "movrel", "setreg", "getreg", "waitcnt", "call", "cbranch", "subvector", "version", "s_set_gpr", "clause"]
        .iter()
        .any(|t| name.contains(t))
}

/// [`every_vector_instruction_gives_what_the_reference_gives`] for the scalar instructions: the
/// result's dwords and SCC, with every source as a register and as constants.
#[test]
#[ignore = "lists what differs from the reference: run by hand, LARP_AGAINST_OUT takes the table"]
fn every_scalar_instruction_gives_what_the_reference_gives() {
    let only = std::env::var("LARP_AGAINST").unwrap_or_default();
    let _one = super::super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut tally = Tally::new();
    for encoding in [Encoding::Sop1, Encoding::Sop2, Encoding::Sopc, Encoding::Sopk] {
        for (op, name) in opcodes_of(encoding) {
            if !name.contains(only.as_str()) || scalar_control(name) || name == "s_nop" {
                continue;
            }
            let cases = values(name);
            let wide = crate::gfx10::salu_dwords_of(name).0 == 2;
            let takes: &[Take] = match encoding {
                Encoding::Sopc => &[Take::Carry],
                _ if name.starts_with("s_cmpk") => &[Take::Carry],
                _ if wide => &[Take::Low, Take::High, Take::Carry],
                _ => &[Take::Low, Take::Carry],
            };
            let mut checks = Vec::new();
            for (words, said) in scalar_forms(encoding, op.into(), name) {
                for &take in takes {
                    tally.check(&mut checks, name, format!("{encoding:?} {name}{said} {take:?}"), scalar_body(&words, take), &cases);
                }
            }
            tally.hold(name, &checks, &cases);
        }
    }
    tally.end();
}

/// `LARP_CONST_EXACT` on the card: a float constant in 64-bit whole-number instructions and a
/// denormal constant in legacy multiplies give what the reference gives; off, both differ.
#[test]
fn constants_are_read_as_the_console_reads_them() {
    use super::super::super::ports::with_const_exact;
    let _one = super::super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let host = match device(false) {
        Ok(host) => host,
        Err(e) => return eprintln!("no card: {e}; skipped"),
    };
    let vector = |encoding: Encoding, name: &str, code: u32, take: Take| {
        let m = Mods { constant: Some((code, 0x0000_0123)), ..Mods::default() };
        body(name, &encode(encoding, opcode(encoding, name), name, &m).expect("an encoding"), take)
    };
    let wide = |name: &str, a: u32, b: u32, take: Take| scalar_body(&[sop2(name, SOUT, a, b)], take);
    let mut checks: Vec<(String, Vec<u32>, bool)> = Vec::new();
    for code in 240..=248u32 {
        checks.push((format!("v_cmp_lt_u64 {code}"), vector(Encoding::Vopc, "v_cmp_lt_u64", code, Take::Carry), false));
        checks.push((format!("v_cmp_gt_i64 {code}"), vector(Encoding::Vop3, "v_cmp_gt_i64", code, Take::Carry), false));
        for take in [Take::Low, Take::High] {
            checks.push((format!("s_xor_b64 {code} {take:?}"), wide("s_xor_b64", code, 2, take), true));
            checks.push((format!("s_cselect_b64 {code} {take:?}"), wide("s_cselect_b64", 0, code, take), true));
        }
    }
    for code in [129u32, 192, 255] {
        for name in ["v_mul_legacy_f32", "v_mac_legacy_f32", "v_mad_legacy_f32"] {
            let encoding = if name == "v_mad_legacy_f32" { Encoding::Vop3 } else { Encoding::Vop2 };
            checks.push((format!("{name} {code}"), vector(encoding, name, code, Take::Low), true));
        }
    }
    // an infinity, a NaN and a negative against each constant, then the doubles' neighbours
    let mut cases = values("v_mul_legacy_f32");
    cases.extend((240..=248).flat_map(|c| {
        let x = super::super::super::ports::wide_float(c).expect("a float constant");
        [x - 1, x, x + 1].map(|x| [x as u32, (x >> 32) as u32, x as u32, (x >> 32) as u32])
    }));
    let mut wrong = Vec::new();
    for (label, body, must_differ) in &checks {
        let words = program(std::slice::from_ref(body));
        let want: Vec<Want> = cases.iter().map(|&c| expected(&words, c).expect("the reference")).collect();
        let count = |on: bool| {
            let s = with_const_exact(on, || translated(&words)).expect("a translation");
            let got = results(&host, &s, &cases, 1).expect("a run");
            let name = label.split(' ').next().expect("a name");
            want.iter().zip(&got).filter(|(w, g)| !w.near && miss(name, **w, g[0]).is_some()).count()
        };
        let (off, on) = (count(false), count(true));
        eprintln!("{label}: wrong of {} off {off}, on {on}", cases.len());
        if on != 0 {
            wrong.push(format!("{label}: {on} wrong with the switch on"));
        }
        if *must_differ && off == 0 {
            wrong.push(format!("{label}: must fail with the switch off"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// TRANSLATOR-GAPS: `LARP_HALF_EXACT`'s fused multiply-adds with a half for a result, over every
/// three of the values whose sums and products are special (zeros of both signs, infinities,
/// NaNs, denormals, the ends of both ranges, the halves' middles, products gone to zero): the
/// half each writes is the reference's, to nearest and toward zero, plain and clamped, and with
/// the launch's `LARP_FMA_PRECISE` as well. The step from an infinity, as the switch had it at
/// first, is caught on the input it was found with.
#[test]
fn half_fused_multiply_adds_of_special_values_give_what_the_reference_gives() {
    use super::super::super::ports::{TEST_HALF_EXACT_STEPS_ALL, with_fma_precise, with_half_exact};
    const FOUND: [u32; 4] = [0x3300_0001, 0x03ff_8000, 0x7f80_0000, 0x7f80_0000];
    let _one = super::super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let host = match device(false) {
        Ok(host) => host,
        Err(e) => return eprintln!("no card: {e}; skipped"),
    };
    let singles = [
        0u32, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 0x3fc0_0001, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0x7f80_0001, 0x0000_0001,
        0x807f_ffff, 0x0080_0000, 0x8080_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x3300_0001, 0xb300_0001, 0x03ff_8000, 0x7f00_0000,
        // the halves' middles: past 1, past the largest, half the least denormal; that denormal
        0x3f80_1000, 0xbf80_3000, 0x477f_f000, 0xc77f_f000, 0x477f_e000, 0x3300_0000, 0x3380_0000,
    ];
    let halves = [
        0u32, 0x8000, 0x3c00, 0xbc00, 0x3e01, 0x7c00, 0xfc00, 0x7e00, 0x7d01, 0x0001, 0x8001, 0x03ff, 0x0400, 0x8400, 0x7bff, 0xfbff, 0x3c01,
        0xbbff, 0x1400, 0x0c01,
    ];
    let threes = |list: &[u32]| -> Vec<[u32; 4]> {
        let mut out = vec![];
        for &a in list {
            for &b in list {
                out.extend(list.iter().map(|&c| [a, b, c, c]));
            }
        }
        out
    };
    let (singles, halves) = (threes(&singles), threes(&halves.map(|h| h << 16 | h)));
    assert!(singles.contains(&FOUND));
    let ops: [(Encoding, &str, u32, &[[u32; 4]]); 8] = [
        (Encoding::Vop3p, "v_fma_mixlo_f16", 0, &singles),
        (Encoding::Vop3p, "v_fma_mixhi_f16", 0, &singles),
        (Encoding::Vop3p, "v_fma_mixlo_f16", 7, &halves),
        (Encoding::Vop3p, "v_fma_mixhi_f16", 7, &halves),
        (Encoding::Vop3, "v_fma_f16", 0, &halves),
        (Encoding::Vop3, "v_fmac_f16", 0, &halves),
        (Encoding::Vop2, "v_fmac_f16", 0, &halves),
        (Encoding::Vop3p, "v_pk_fma_f16", 7, &halves),
    ];
    let nan = |h: u32| h & 0x7fff > 0x7c00;
    let mut bad = Vec::new();
    for (encoding, name, opsel_hi, cases) in ops {
        let op = opcodes_of(encoding).into_iter().find(|o| o.1 == name).expect("an opcode").0;
        let high = name == "v_fma_mixhi_f16";
        for (rtz, clamp) in [(false, false), (false, true), (true, false), (true, true)] {
            if clamp && encoding == Encoding::Vop2 {
                continue;
            }
            let words = encode(encoding, op.into(), name, &Mods { opsel_hi, clamp, ..Mods::default() }).expect("an encoding");
            // s_round_mode: halves toward zero
            let mut b = if rtz { vec![0xBFA4_000C] } else { vec![] };
            b.extend(body(name, &words, Take::Low));
            let p = program(std::slice::from_ref(&b));
            let want: Vec<u32> = cases.iter().map(|&c| expected(&p, c).expect("the reference").dword).collect();
            let wrong = |on: bool, precise: bool, old: bool| {
                let was = (TEST_HALF_EXACT_STEPS_ALL.replace(old), lower::TEST_NATIVE_FP16.replace(Some(true)));
                let s = with_fma_precise(precise, false, || with_half_exact(on, false, || translated(&p)));
                TEST_HALF_EXACT_STEPS_ALL.set(was.0);
                lower::TEST_NATIVE_FP16.set(was.1);
                let s = s.expect("a translation");
                let mut n = Vec::new();
                for (cases, want) in cases.chunks(2000).zip(want.chunks(2000)) {
                    let got = results(&host, &s, cases, 1).expect("a run");
                    for ((case, &want), got) in cases.iter().zip(want).zip(got) {
                        let half = |x: u32| if high { x >> 16 } else { x & 0xffff };
                        let (w, g) = (half(want), half(got[0]));
                        if w != g && !(nan(w) && nan(g)) {
                            n.push((*case, w, g));
                        }
                    }
                }
                n
            };
            let (off, on, precise) = (wrong(false, false, false), wrong(true, false, false), wrong(true, true, false));
            let label = format!("{encoding:?} {name} opsel_hi {opsel_hi}, toward zero {rtz}, clamp {clamp}");
            eprintln!("{label}: wrong of {} off {}, on {}, on with LARP_FMA_PRECISE {}", cases.len(), off.len(), on.len(), precise.len());
            for (how, n) in [("on", &on), ("on with LARP_FMA_PRECISE", &precise)] {
                if !n.is_empty() {
                    let first: Vec<String> = n.iter().take(6).map(|(c, w, g)| format!("{:08x?} want {w:04x} got {g:04x}", &c[..3])).collect();
                    bad.push(format!("{label}, {how}: {} wrong: {}", n.len(), first.join("; ")));
                }
            }
            if name.starts_with("v_fma_mix") && opsel_hi == 0 {
                let old = wrong(true, false, true);
                eprintln!("  the step from an infinity: wrong {}, the input it was found with: {:04x?}", old.len(), old.iter().find(|o| o.0 == FOUND));
                assert!(old.iter().any(|o| o.0 == FOUND), "{label}: the planted step from an infinity passed");
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
