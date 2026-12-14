//! The data share: group memory, and the lane swizzles that go through it.

use super::run::{Machine, R, Wave, atomic};
use super::vector::{put, vgpr};
use crate::gfx10::Operand;

pub(super) fn ds(
    m: &mut Machine,
    w: &mut Wave,
    name: &str,
    dst: Option<Operand>,
    addr: Option<Operand>,
    data: &[Operand],
    offset: [u8; 2],
) -> R<()> {
    let imm = u32::from(offset[0]) | u32::from(offset[1]) << 8;
    let lanes: Vec<usize> = (0..m.lanes).filter(|&l| w.has(l)).collect();
    let at = *w.vreg(vgpr(addr)?.0);
    let reg = |k: usize| vgpr(data.get(k).copied()).map(|r| r.0);
    if name == "ds_swizzle_b32" || name == "ds_bpermute_b32" {
        // (the swizzle's value is the address operand)
        let swizzles = name == "ds_swizzle_b32";
        let from = if swizzles { at } else { *w.vreg(reg(0)?) };
        let to = vgpr(dst)?.0;
        for &l in &lanes {
            let s = if swizzles {
                if imm >> 13 == 6 && imm & 31 != 0 {
                    m.open.insert("ds_swizzle_b32's masked rotation (the guide's examples and formula differ)");
                }
                swizzle(imm, l)
            } else {
                // (the guide takes the lane from all 64; compilers for these cards keep to the
                // half, as the hardware is said to)
                let s = at[l].wrapping_add(imm) as usize / 4;
                if m.wave64 && s % 64 / 32 != l / 32 {
                    m.open.insert("whether ds_bpermute_b32 reaches lanes of the other half");
                }
                l & 32 | s % 32
            };
            let x = if s < m.lanes && w.has(s) { from[s] } else { 0 };
            put(w, to, l, x);
        }
        return Ok(());
    }
    // `read2`, `write2`: two places, each its own offset in elements.
    let pair = ["read2", "write2"].iter().any(|p| name.contains(p));
    let size: u64 = if name.ends_with("b64") {
        8
    } else if name.contains("16") {
        2
    } else if name.contains("_u8") || name.contains("_i8") || name.contains("_b8") {
        1
    } else {
        4
    };
    for &l in &lanes {
        // (32 bits, as a plain sum: a place below 0 and an offset that brings it back is inside. LLVM folds
        // offsets so for every hardware after the first of this line)
        let from = |offset: u64| u64::from(at[l].wrapping_add(offset as u32));
        let places = if pair {
            let unit = size * if name.contains("st64") { 64 } else { 1 };
            offset.iter().map(|&o| from(u64::from(o) * unit)).collect()
        } else {
            vec![from(u64::from(imm))]
        };
        let mut back = Vec::new();
        for (k, place) in places.into_iter().enumerate() {
            for half in 0..size.div_ceil(4) {
                let (p, n) = (place + 4 * half, size.min(4) as usize);
                if p % n as u64 != 0 {
                    return Err(format!("a group memory address off its size ({p:#x})"));
                }
                // (out of range: a read gives 0, a write is dropped)
                let inside = p + n as u64 <= m.lds.len() as u64;
                let mut old = [0; 4];
                if inside {
                    old[..n].copy_from_slice(&m.lds[p as usize..p as usize + n]);
                }
                let old = u32::from_le_bytes(old);
                let new = if name.starts_with("ds_read") {
                    back.push(match name {
                        _ if name.starts_with("ds_read_i16") => old as i16 as u32,
                        _ if name.starts_with("ds_read_i8") => old as i8 as u32,
                        _ => old,
                    });
                    continue;
                } else if name.starts_with("ds_write") {
                    let x = w.vreg(reg(k)? + half as usize)[l];
                    if name.ends_with("d16_hi") { x >> 16 } else { x }
                } else {
                    let x = w.vreg(reg(0)?)[l];
                    back.push(old);
                    let signed = name.ends_with("i32");
                    match name.trim_start_matches("ds_").split('_').next().unwrap_or("") {
                        _ if size != 4 => return Err("not in the reference".to_owned()),
                        "wrxchg" => x,
                        // (the first source is compared, the second written)
                        "cmpst" => if old == x { w.vreg(reg(1)?)[l] } else { old },
                        word @ ("min" | "max") => {
                            atomic(&format!("{}{word}", if signed { "s" } else { "u" }), old, x, 0)?
                        }
                        word => atomic(word, old, x, 0)?,
                    }
                };
                if inside {
                    m.lds[p as usize..p as usize + n].copy_from_slice(&new.to_le_bytes()[..n]);
                }
            }
        }
        let Some(d) = dst else { continue };
        let to = vgpr(Some(d))?.0;
        for (k, x) in back.into_iter().enumerate() {
            let old = w.vreg(to + k)[l];
            let x = match name {
                _ if name.ends_with("d16_hi") => old & 0xffff | x << 16,
                _ if name.ends_with("d16") => old & 0xffff_0000 | x & 0xffff,
                _ => x,
            };
            put(w, to + k, l, x);
        }
    }
    Ok(())
}

/// The lane `ds_swizzle_b32` reads for `lane`.
fn swizzle(offset: u32, lane: usize) -> usize {
    let (i, half) = (lane as u32 & 31, lane as u32 & 32);
    let mask = offset & 31;
    let j = if offset >= 0xe000 {
        // FFT
        i.reverse_bits() >> 27 >> mask.count_ones() | i & mask
    } else if offset >= 0xc000 {
        // rotate
        let by = offset >> 5 & 31;
        let by = if offset >> 10 & 1 == 1 { 32 - by } else { by };
        i & mask | (i + by) & 31 & !mask
    } else if offset >> 15 == 1 {
        // each quad
        i & !3 | offset >> (2 * (i & 3)) & 3
    } else {
        (i & mask | offset >> 5 & 31) ^ offset >> 10 & 31
    };
    (j & 31 | half) as usize
}
