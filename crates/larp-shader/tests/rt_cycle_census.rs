//! RT-CYCLE: where a frame counter enters the title's programs, taken modulo a power of two.
//!
//! Over a pipeline book (`created-shaders.bin`), each program's GFX10 code is walked in
//! offset order with a small value tracker: a dword loaded through a constant-buffer or
//! descriptor-table load keeps its origin (`<descriptor>+<byte offset>`) through moves and
//! shifts, and an AND / bit-field extract of such a value with a constant is reported with
//! the mask it leaves of the loaded value (`(v << 14) & 0x1c000` leaves `v & 7`). Control
//! flow is ignored (straight-line view): a finding names an instruction to read, it does not
//! prove a value. Read only; nothing here is part of the translator.
//!
//! - `LARP_CACHE_KEY_BOOK`: the book (as the other book tests). Unset: the test is skipped.
//! - `LARP_CYCLE_OUT`: a file the findings are written to (one line a finding).

use std::collections::{BTreeMap, HashMap};

use larp_shader::gfx10::{self, Fields, Operand};
use larp_shader::{Container, FourCC, native_programs};

fn book(bytes: &[u8]) -> Vec<&[u8]> {
    const TAG: &[u8; 8] = b"VICPSHD1";
    assert!(bytes.starts_with(TAG), "not a pipeline book");
    let mut out = Vec::new();
    let mut at = TAG.len();
    while at + 4 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        let Some(c) = bytes.get(at + 4..at + 4 + len) else { break };
        out.push(c);
        at += 4 + len;
    }
    out
}

fn name_of(container: &[u8]) -> String {
    const END: &[u8] = b"_Wrapped";
    let Some(at) = container.windows(END.len()).position(|w| w == END) else { return "?".into() };
    let start = container[..at]
        .iter()
        .rposition(|&b| !(b.is_ascii_alphanumeric() || b == b'_' || b == b':'))
        .map_or(0, |i| i + 1);
    String::from_utf8_lossy(&container[start..at]).into_owned()
}

/// A tracked value: where it was loaded, and how far it was shifted left since.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Tag {
    origin: String,
    shift: i32,
}

fn konst(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c) - 128),
        Operand::Const(c @ 193..=208) => Some((-(i32::from(c) - 192)) as u32),
        Operand::Literal(v) => Some(v),
        _ => None,
    }
}

/// The registers an operand names: `(vector, index)` per dword.
fn regs(op: &Operand) -> Vec<(bool, u16)> {
    match *op {
        Operand::Scalar { code, dwords } if code < 106 => (0..dwords).map(|i| (false, u16::from(code) + u16::from(i))).collect(),
        Operand::Vector { reg, dwords } => (0..dwords).map(|i| (true, u16::from(reg) + u16::from(i))).collect(),
        _ => Vec::new(),
    }
}

#[derive(Debug)]
struct Finding {
    offset: usize,
    origin: String,
    /// The mask left of the loaded value (bits of the value kept).
    kept: u64,
    text: String,
}

/// The bits of the loaded value an AND with `mask` keeps after a left shift by `shift`.
fn kept_bits(mask: u32, shift: i32) -> u64 {
    if shift >= 0 { u64::from(mask) >> shift } else { u64::from(mask) << (-shift) }
}

fn census(code: &[u8], wave64: bool) -> Vec<Finding> {
    let Ok(list) = gfx10::decode(code) else { return Vec::new() };
    let mut tags: HashMap<(bool, u16), Tag> = HashMap::new();
    let mut out = Vec::new();
    let tag_of = |tags: &HashMap<(bool, u16), Tag>, op: &Operand| regs(op).first().and_then(|r| tags.get(r).cloned());
    for inst in &list {
        let name = inst.name().unwrap_or("?");
        let fields = inst.fields(wave64);
        let mut set: Vec<((bool, u16), Option<Tag>)> = Vec::new();
        let mut report = |tag: &Tag, mask: u32, extra_shift: i32| {
            out.push(Finding { offset: inst.offset, origin: tag.origin.clone(), kept: kept_bits(mask, tag.shift + extra_shift), text: inst.text(wave64) });
        };
        match &fields {
            Fields::Smem { data: Some(data), base, offset, .. } => {
                let base_name = match tag_of(&tags, base) {
                    Some(t) if t.shift == 0 => format!("[{}]", t.origin),
                    _ => regs(base).first().map_or("?".into(), |r| format!("s{}", r.1)),
                };
                for (i, r) in regs(data).into_iter().enumerate() {
                    set.push((r, Some(Tag { origin: format!("{base_name}+{:#x}", *offset as i64 + 4 * i as i64), shift: 0 })));
                }
            }
            Fields::Sop { dst: Some(dst), src, .. } => {
                let d = regs(dst);
                let t0 = src.first().and_then(|s| tag_of(&tags, s));
                let t1 = src.get(1).and_then(|s| tag_of(&tags, s));
                let k0 = src.first().and_then(konst);
                let k1 = src.get(1).and_then(konst);
                let result = match name {
                    "s_mov_b32" | "s_mov_b64" => {
                        for (i, r) in d.iter().enumerate() {
                            let from = src.first().map(regs).and_then(|s| s.get(i).copied());
                            set.push((*r, from.and_then(|f| tags.get(&f).cloned())));
                        }
                        None
                    }
                    "s_lshl_b32" => match (t0, k1) {
                        (Some(t), Some(k)) => Some(Some(Tag { shift: t.shift + k as i32, ..t })),
                        _ => Some(None),
                    },
                    "s_lshr_b32" => match (t0, k1) {
                        (Some(t), Some(k)) => Some(Some(Tag { shift: t.shift - k as i32, ..t })),
                        _ => Some(None),
                    },
                    "s_and_b32" => {
                        match (t0, k1, t1, k0) {
                            (Some(t), Some(m), _, _) | (_, _, Some(t), Some(m)) => {
                                report(&t, m, 0);
                                Some(Some(t))
                            }
                            _ => Some(None),
                        }
                    }
                    "s_bfe_u32" => {
                        if let (Some(t), Some(k)) = (t0, k1) {
                            let (off, width) = (k & 31, (k >> 16) & 127);
                            report(&t, (((1u64 << width) - 1) << off) as u32, 0);
                        }
                        Some(None)
                    }
                    _ => Some(None),
                };
                if let Some(t) = result {
                    for r in d {
                        set.push((r, t.clone()));
                    }
                }
            }
            Fields::Valu(v) => {
                if let Some(dst) = &v.dst {
                    let d = regs(dst);
                    let t = |i: usize| v.src.get(i).and_then(|s| tag_of(&tags, s));
                    let k = |i: usize| v.src.get(i).and_then(konst);
                    let result: Option<Tag> = match name {
                        "v_mov_b32" | "v_readfirstlane_b32" | "v_mov_b32_e64" => t(0),
                        "v_lshlrev_b32" => match (k(0), t(1)) {
                            (Some(s), Some(tg)) => Some(Tag { shift: tg.shift + s as i32, ..tg }),
                            _ => None,
                        },
                        "v_lshrrev_b32" => match (k(0), t(1)) {
                            (Some(s), Some(tg)) => Some(Tag { shift: tg.shift - s as i32, ..tg }),
                            _ => None,
                        },
                        "v_and_b32" => match (t(0), k(1), t(1), k(0)) {
                            (Some(tg), Some(m), _, _) | (_, _, Some(tg), Some(m)) => {
                                report(&tg, m, 0);
                                Some(tg)
                            }
                            _ => None,
                        },
                        "v_and_or_b32" => {
                            match (t(0), k(1), t(1), k(0)) {
                                (Some(tg), Some(m), _, _) | (_, _, Some(tg), Some(m)) => report(&tg, m, 0),
                                _ => {}
                            }
                            None
                        }
                        "v_bfe_u32" => {
                            if let (Some(tg), Some(off), Some(w)) = (t(0), k(1), k(2)) {
                                report(&tg, (((1u64 << (w & 31)) - 1) << (off & 31)) as u32, 0);
                            }
                            None
                        }
                        "v_bfi_b32" => {
                            if let Some(m) = k(0) {
                                if let Some(tg) = t(1) {
                                    report(&tg, m, 0);
                                }
                                if let Some(tg) = t(2) {
                                    report(&tg, !m, 0);
                                }
                            }
                            None
                        }
                        // (a shift into an OR / add, `v_lshl_or_b32` and the like, mixes in another
                        // operand: the result has no single origin and is not tracked)
                        _ => None,
                    };
                    for r in d {
                        set.push((r, result.clone()));
                    }
                }
            }
            Fields::Buffer { data: Some(data), .. } | Fields::Flat { dst: Some(data), .. } => {
                for r in regs(data) {
                    set.push((r, None));
                }
            }
            Fields::Image { data, .. } => {
                for r in regs(data) {
                    set.push((r, None));
                }
            }
            Fields::Ds { dst: Some(data), .. } => {
                for r in regs(data) {
                    set.push((r, None));
                }
            }
            _ => {}
        }
        for (r, t) in set {
            match t {
                Some(t) => {
                    tags.insert(r, t);
                }
                None => {
                    tags.remove(&r);
                }
            }
        }
    }
    out
}

#[test]
fn rt_cycle_census_over_the_book() {
    let Ok(path) = std::env::var("LARP_CACHE_KEY_BOOK") else {
        eprintln!("rt-cycle census: LARP_CACHE_KEY_BOOK unset, skipped");
        return;
    };
    let bytes = std::fs::read(&path).expect("read the book");
    let mut seen = std::collections::HashSet::new();
    let mut lines = Vec::new();
    let mut by_origin: BTreeMap<(u64, String), Vec<String>> = BTreeMap::new();
    let mut programs = 0usize;
    for c in book(&bytes) {
        if !seen.insert(blake3::hash(c)) {
            continue;
        }
        let Ok(container) = Container::parse(c) else { continue };
        let Some(part) = container.part(FourCC::DXIL) else { continue };
        let Ok(natives) = native_programs(part.data) else { continue };
        let hash = &blake3::hash(container.raw).to_hex()[..16];
        let name = name_of(c);
        for p in natives {
            programs += 1;
            let code = p.patched_code();
            let bvh = gfx10::scan_features(&code).bvh;
            for f in census(&code, p.wave64) {
                if f.kept == 7 || f.kept == 31 || f.kept == 15 || f.kept == 63 || f.kept == 0xe || f.kept == 0x1e {
                    lines.push(format!("{hash} {:?} bvh={} {name} @{:#x} kept={:#x} {} :: {}", p.stage, u8::from(bvh), f.offset, f.kept, f.origin, f.text));
                    by_origin.entry((f.kept, f.origin.clone())).or_default().push(format!("{hash} {name}"));
                }
            }
        }
    }
    eprintln!("rt-cycle census: {programs} programs, {} findings", lines.len());
    let mut summary = Vec::new();
    for ((kept, origin), list) in &by_origin {
        let mut uniq = list.clone();
        uniq.sort();
        uniq.dedup();
        summary.push(format!("kept={kept:#x} {origin}: {} programs, e.g. {}", uniq.len(), uniq.iter().take(6).cloned().collect::<Vec<_>>().join(", ")));
    }
    if let Ok(out) = std::env::var("LARP_CYCLE_OUT") {
        std::fs::write(&out, lines.join("\n") + "\n").unwrap();
        std::fs::write(format!("{out}.summary"), summary.join("\n") + "\n").unwrap();
    }
    assert!(programs > 0);
}
