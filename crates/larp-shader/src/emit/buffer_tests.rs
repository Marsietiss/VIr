//! Typed buffer accesses as the console's buffer unit makes them, after
//! cool_fox 9a6c829d6 (whose `valu_tests` these follow):
//!
//! - Normalized buffer codes load as the float nearest their quotient
//!   (`lower.rs` `norm_quotient`, `exact_norm`; VIctory da82e444). The
//!   method itself is checked for every code of every width it takes, on
//!   the CPU, by a model of the emitted arithmetic (`u32` integers,
//!   conversions of integers below 2^24 to `f32`).
//! - d16 data through a typed view of an integer format the program picks
//!   from the view heap keeps its 16 bits (`lower.rs` `integer_view`,
//!   `shader.rs` `VIEW_INTEGER`; VIctory 4243a96a).
//!
//! On Windows, synthetic console programs are translated and run on the
//! host GPU and on WARP, their results compared bit for bit.

/// `(Q, r)`: `Q = floor(a * 2^32 / d)` as the translation computes it in
/// 32 bits, `d = 2^w - 1`, and the remainder of `a * (2^32 mod d)` by `d`.
fn quotient(a: u32, w: u32) -> (u32, u32) {
    let d = (1u64 << w) - 1;
    let (kk, r) = ((1u64 << 32) / d, (1u64 << 32) % d);
    let mut q = a.wrapping_mul(kk as u32);
    let mut rem = a;
    if r != 1 {
        let t = a.wrapping_mul(r as u32);
        q = q.wrapping_add(t / d as u32);
        rem = t % d as u32;
    }
    (q, rem)
}

/// A model of `Lower::norm_quotient` (widths but 11 and 12).
fn model_quotient(a: u32, w: u32) -> u32 {
    let (q, _) = quotient(a, w);
    let top = ((q >> 8) as f32).to_bits();
    let e = top >> 23;
    let shift = if q < 1 << 24 { 0 } else { e.wrapping_sub(127 + 15) };
    let up = (q << 1) >> shift & 1;
    let m = (q >> shift) + up;
    let scale = f32::from_bits((shift + 127 - 32) << 23);
    (m as f32 * scale).to_bits()
}

/// A model of `Lower::exact_norm`.
fn model_exact(a: u32, w: u32) -> u32 {
    let d = (1u64 << w) - 1;
    let kk = (1u64 << 32) / d;
    let (mut q, mut rem) = quotient(a, w);
    let mut bias = 127 + 23 - 32u32;
    if kk < 1 << 24 && q < 1 << 24 {
        let t = rem << 8;
        q = (q << 8) | (t / d as u32);
        rem = t % d as u32;
        bias = 127 + 23 - 40;
    }
    let shift = 1 + (25..32).filter(|&bit| q >= 1 << bit).count() as u32;
    let mant = q >> shift;
    let half = q >> (shift - 1) & 1;
    let rest = (q & ((1 << (shift - 1)) - 1)) | rem;
    let up = half & if rest != 0 { 1 } else { mant & 1 };
    let mant = mant + up;
    let carry = mant >> 24;
    let mant = mant >> carry;
    let bits = (bias + shift + carry) << 23 | (mant & 0x7F_FFFF);
    if a == 0 { 0 } else { bits }
}

/// The bits of the float nearest to `a / d`, ties to even, by exact
/// integer comparison of the candidates around the host's quotient.
fn nearest(a: u32, d: u32) -> u32 {
    if a == 0 {
        return 0;
    }
    let f = (f64::from(a) / f64::from(d)) as f32;
    // |m * 2^e * d - a| as an exact rational over 2^-e: compare
    // |m * d - a * 2^-e| at a common scale (the floats here lie in (0, 1)).
    let error = |bits: u32| -> u128 {
        let (exp, frac) = (bits >> 23 & 0xFF, bits & 0x7F_FFFF);
        let m = u128::from(frac | 0x80_0000);
        let k = 150 - exp; // value = m / 2^k
        let lhs = m * u128::from(d);
        let rhs = u128::from(a) << k;
        lhs.abs_diff(rhs)
    };
    let b = f.to_bits();
    let mut best = b;
    for c in [b - 1, b + 1] {
        let (ec, eb) = (error(c), error(best));
        if ec < eb || (ec == eb && c & 1 == 0) {
            best = c;
        }
    }
    best
}

/// Every code of every width from 2 to 16 gives the nearest float by the
/// method `norm_quotient` takes for its width, and by `exact_norm` for any.
#[test]
fn normalized_quotients_are_nearest_for_every_code() {
    for w in 2..=16u32 {
        let d = (1u32 << w) - 1;
        for a in 0..d {
            let want = nearest(a, d);
            let exact = model_exact(a, w);
            assert_eq!(exact, want, "exact_norm: {w}-bit code {a}: {exact:#010x}, want {want:#010x}");
            if !matches!(w, 11 | 12) {
                let got = model_quotient(a, w);
                assert_eq!(got, want, "norm_quotient: {w}-bit code {a}: {got:#010x}, want {want:#010x}");
            }
        }
    }
}

#[cfg(windows)]
mod gpu {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    use super::super::host::Host;
    use super::super::{HostShader, lower, validator};
    use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    use crate::{io, ir, resource, structure};

    /// `LARP_GLASS_HISTORY`: the replaced stretches of the two glass resolves.
    mod glass_history;
    /// TRANSLATOR-2: every vector instruction on the card and on WARP against the reference.
    mod against;
    /// MODEL-FIX-1: the cases of a real RDNA 2 chip on the card against the chip.
    mod against_chip {
    // (kept inline: a new file of this crate goes into `aux_sources` in lib.rs, which is in the
    // translator's key; inline in an auxiliary file it changes no kept translation)
//! MODEL-FIX-1, the third side: the cases a real RDNA 2 chip ran (`builds\igpu-oracle`, see
//! [`crate::reference`]'s `igpu_tests`), translated by the production path and run on the card, its
//! result bit by bit against the CHIP's. The chip's program is cut to what stands between the loads
//! of a lane's values and the store of its results (`snips.py`); the loads and the store are this
//! test's own, through views.
//!
//! `LARP_CHIP_SNIPS=<file>[;<file>..]`: a line a case, `name|threads|lds bytes|code|values (8 dwords a
//! lane)|results (4 dwords a lane)`, all in hex, and for a buffer's case (`snipsb.py`) `|stride|records|bounds rule|host
//! format (0: raw)|written|memory|memory the chip left|which of the four results count`, its view in s[20:23]; `LARP_CHIP_ONLY=<text>`: whose name holds it;
//! `LARP_CHIP_OUT=<file>` takes the table and `<file>.raw` every result of the card; `LARP_CHIP_PLANT=1` changes one bit of every case's first
//! result, the control: no case may then come out the same. Without the first it says so and passes.

use std::fmt::Write as _;

use super::*;

/// Words before the results in the buffer the program stores to (the first is [`build_cs_full`]'s own).
const HEAD: u32 = 16;

fn words(hex: &str) -> Vec<u32> {
    hex.as_bytes()
        .chunks(8)
        .map(|w| u32::from_str_radix(std::str::from_utf8(w).expect("hex"), 16).expect("hex").swap_bytes())
        .collect()
}

/// The translation of `code` with v1 to v7 loaded by the lane's number, v8 to v11 stored.
fn translated(code: &[u32], threads: u32, lds: u32, view: Option<(ResourceType, u32)>) -> HostShader {
    // s[12:15] = the table's entry 1, the values; v12 = the lane among all groups' (s0: those before)
    let mut body = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec();
    if view.is_some() {
        body.extend(smem(S_LOAD_DWORDX4, 20, 4, 64, NO_SOFFSET));
    }
    let offen = |w: [u32; 2]| [w[0] | 1 << 12, w[1]];
    body.push(vop2(0x25, 12, 0, 128)); // v_add_nc_u32 v12, 0, v0
    body.push(vop2(0x25, 12, 12, 0)); // v_add_nc_u32 v12, s0, v12
    body.push(vop2(0x1a, 13, 12, 128 + 5)); // v_lshlrev_b32 v13, 5, v12
    body.push(vop2(0x1a, 14, 0, 128 + 4)); // v_lshlrev_b32 v14, 4, v0
    body.push(vop2(0x1a, 15, 0, 128 + 4)); // (v15 as the cases have it)
    body.extend(offen(mubuf(0x0e, 1, 13, 12, false, 0)));
    body.extend(offen(mubuf(0x0f, 5, 13, 12, false, 16)));
    body.extend(code);
    body.extend(offen(mubuf(0x1e, 8, 14, 8, false, HEAD as u16)));
    body.push(vop1(1, 0, 128));
    let was = VGPRS.replace(32);
    let was_lds = LDS.replace(lds);
    let was_view = ENTRY_2.replace(view);
    let s = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        build_cs_full(&body, false, [threads, 1, 1], false, true, Some((8, ResourceType::Srv)), |_| {})
    }));
    VGPRS.set(was);
    LDS.set(was_lds);
    ENTRY_2.set(was_view);
    s.unwrap_or_else(|e| std::panic::resume_unwind(e))
}

/// How far two results are from each other.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Off {
    Same,
    /// Both are NaNs, of other bits.
    Nan,
    /// Off by one to four in the last place.
    Near,
    Other,
}

fn off(a: u32, b: u32) -> Off {
    let nan = |x: u32| x & 0x7fff_ffff > 0x7f80_0000;
    if a == b {
        Off::Same
    } else if nan(a) && nan(b) {
        Off::Nan
    } else if a >> 31 == b >> 31 && a.abs_diff(b) <= 4 {
        Off::Near
    } else {
        Off::Other
    }
}

#[test]
#[ignore = "needs the chip's cases and the card"]
fn the_card_gives_what_the_chip_gives() {
    let Ok(files) = std::env::var("LARP_CHIP_SNIPS") else {
        eprintln!("LARP_CHIP_SNIPS not set, nothing to compare (see builds\\igpu-oracle)");
        return;
    };
    let only = std::env::var("LARP_CHIP_ONLY").unwrap_or_default();
    let plant = std::env::var("LARP_CHIP_PLANT").is_ok_and(|v| v == "1");
    let _one = super::super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let host = device(std::env::var("LARP_CHIP_WARP").is_ok_and(|v| v == "1")).expect("a device");
    let (mut table, mut counts, mut raw) = (String::new(), [0usize; 5], String::new());
    for file in files.split(';') {
        for line in std::fs::read_to_string(file).expect("the file of cases").lines() {
            let part: Vec<&str> = line.split('|').collect();
            let [name, threads, lds, code, values, results] = part[..6] else { panic!("a case of {} parts", part.len()) };
            let number = |s: &str| s.parse::<u32>().expect("a number");
            let second = (part.len() > 6).then(|| {
                let (stride, records, format) = (number(part[6]), number(part[7]), number(part[9]));
                let size = if stride == 0 { records } else { stride * records };
                let shape = if format != 0 { 0 } else { stride.max(1) };
                let bytes: Vec<u8> = words(part[11]).iter().flat_map(|w| w.to_le_bytes()).collect();
                let format = (format != 0).then_some((DXGI_FORMAT(format as i32), stride));
                (shape, Second { slot: 6, bytes, size, format, written: part[10] == "1" })
            });
            let view = second.as_ref().map(|(shape, v)| (if v.written { ResourceType::Uav } else { ResourceType::Srv }, *shape));
            let mask = part.get(13).map_or(15, |m| u32::from_str_radix(m, 16).expect("a mask"));
            if !name.contains(&only) {
                continue;
            }
            let threads: u32 = threads.parse().expect("threads");
            let (code, values, mut results) = (words(code), words(values), words(results));
            if plant {
                results[0] ^= 1;
            }
            let shader = match std::panic::catch_unwind(|| translated(&code, threads, lds.parse().expect("lds"), view)) {
                Ok(s) => s,
                Err(e) => {
                    let e = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_owned())).unwrap_or_default();
                    let _ = writeln!(table, "REFUSED  {name}: {}", e.lines().next().unwrap_or_default());
                    counts[4] += 1;
                    continue;
                }
            };
            // (views of halves are bound as 16-bit whole numbers, as `larp-gpu` does it; of another size they are not this test's)
            let mut second = second;
            if !shader.half_views.is_empty()
                && let Some((_, Second { format: Some((f, _)), .. })) = &mut second
            {
                f.0 = match f.0 {
                    54 | 56 | 57 | 58 | 59 => 57,
                    34..=38 => 36,
                    10..=14 => 12,
                    _ => {
                        let _ = writeln!(table, "HALVES   {name}: of a view without 16-bit components");
                        continue;
                    }
                };
            }
            let lanes = results.len() as u32 / 4;
            let groups: Vec<[u32; 4]> = (0..lanes / threads).map(|g| [g * threads, 0, 0, 0]).collect();
            let bytes: Vec<u8> = values.iter().flat_map(|w| w.to_le_bytes()).collect();
            let size = bytes.len() as u32;
            let each = HEAD + 16 * threads;
            let bound = Bound { list: vec![0, 5, 6], raw: Some((5, bytes, size)), copy: each.into(), second: second.map(|s| s.1), ..Default::default() };
            let got = match run_bound(&host, &shader, &groups, None, &bound) {
                Ok(g) => g,
                Err(e) => {
                    let _ = writeln!(table, "FAILED   {name}: {e}");
                    counts[4] += 1;
                    assert!(!e.contains("removed"), "{name}: {e}");
                    continue;
                }
            };
            let _ = write!(raw, "{name}|");
            for lane in 0..lanes {
                let at = (lane / threads * (each / 4) + HEAD / 4 + lane % threads * 4) as usize;
                got[at..at + 4].iter().for_each(|x| raw.push_str(&format!("{x:08x}")));
            }
            raw.push('\n');
            // (what the program left in the view's memory, the rows of 16 bytes that differ)
            let mut memory = 0;
            if let Some(left) = part.get(12).filter(|m| !m.is_empty()) {
                let left = words(left);
                let card = &got[got.len() - left.len()..];
                let _ = writeln!(raw, "{name}#|{}", card.iter().map(|x| format!("{x:08x}")).collect::<String>());
                memory = left.chunks(4).zip(card.chunks(4)).filter(|(a, b)| a != b).count();
            }
            let mut worst = Off::Same;
            let mut by = [0usize; 4];
            let mut show: [Vec<String>; 4] = Default::default();
            for lane in 0..lanes {
                let at = (lane / threads * (each / 4) + HEAD / 4 + lane % threads * 4) as usize;
                let (card, chip) = (&got[at..at + 4], &results[4 * lane as usize..][..4]);
                let o = (0..4).filter(|k| mask >> k & 1 == 1).map(|k| off(card[k], chip[k])).max().unwrap_or(Off::Same);
                by[o as usize] += 1;
                worst = worst.max(o);
                if o != Off::Same && show[o as usize].len() < 6 {
                    let hex = |w: &[u32]| w.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" ");
                    show[o as usize].push(format!("    {o:?} lane {lane}: in {} | chip {} | card {}", hex(&values[8 * lane as usize..][..7]), hex(chip), hex(card)));
                }
            }
            if memory != 0 {
                worst = Off::Other;
            }
            counts[worst as usize] += 1;
            let _ = writeln!(table, "{:8} {name}: {} same, {} other NaN, {} near, {} other, {memory} rows of memory", format!("{worst:?}").to_uppercase(), by[0], by[1], by[2], by[3]);
            for s in show.iter().rev().flatten() {
                let _ = writeln!(table, "{s}");
            }
        }
    }
    let sum = format!("card against chip: {} same, {} only other NaN bits, {} near, {} other, {} refused or failed", counts[0], counts[1], counts[2], counts[3], counts[4]);
    eprintln!("{sum}");
    let _ = writeln!(table, "{sum}");
    if let Ok(out) = std::env::var("LARP_CHIP_OUT") {
        std::fs::write(format!("{out}.raw"), raw).expect("the card's results");
        std::fs::write(out, table).expect("the table");
    }
    if plant {
        assert_eq!(counts[0], 0, "a planted bit was not seen");
    }
}
}
    /// TRANSLATOR-2: generated programs of a whole wave against the reference.
    mod against_waves;
    /// TRANSLATOR-2: the title's own buffer-only compute programs against the reference.
    mod title_programs;
    /// AUTOREWRITE-2: a title mesh program's console code lifted to native HLSL.
    mod lift;

    thread_local! {
        /// The registers [`build_cs_full`]'s program has.
        static VGPRS: std::cell::Cell<u16> = const { std::cell::Cell::new(8) };
        /// Group memory of the programs [`build_cs_full`] makes, in bytes.
        static LDS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// A view at entry 2 of the table of [`build_cs_full`]'s program: its kind and the record's stride
        /// (0: typed, 1: raw).
        static ENTRY_2: std::cell::Cell<Option<(ResourceType, u32)>> = const { std::cell::Cell::new(None) };
    }

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// SOP1 `s_mov_b32 sdst, src0`.
    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0` (soffset = null).
    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25]
    }

    /// VOP1 `op vdst, src0` (`src0`: 0..105 = SGPR, 256..511 = VGPR).
    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    /// VOP2 with a VGPR for source 1.
    const fn vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
        (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1ff)
    }

    /// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
    const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    /// MTBUF `op vdata, off, s[srsrc:srsrc+3], 0 format:format` (at byte 0).
    const fn mtbuf(op: u8, vdata: u8, srsrc: u8, format: u8) -> [u32; 2] {
        [
            0x3A << 26 | (format as u32 & 0x7F) << 19 | (op as u32 & 7) << 16,
            0x80 << 24 | (op as u32 >> 3 & 1) << 21 | (srsrc as u32 >> 2 & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    const fn sgpr(n: u8) -> u16 {
        n as u16
    }

    const fn vgpr(n: u8) -> u16 {
        256 + n as u16
    }

    /// MUBUF `op vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen] offset:byte_off`
    /// (soffset the inline constant 0).
    const fn mubuf(op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | (op as u32 >> 7 & 1) << 25 | (op as u32 & 0x7F) << 18 | (idxen as u32) << 13 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], s<soffset>`.
    const fn s_load_dwordx4_at(dst: u8, base: u8, soffset: u8) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), (soffset as u32) << 25]
    }

    /// A one-thread console compute program: 4 dwords of root constants in
    /// `s0..s3` (copied to `v1..v4`), the descriptor of a raw buffer from a
    /// table (user data `s4`) in `s[8:11]`; runs `body`, then stores `v0` to
    /// byte 0 of the buffer. Translated, and validated where `dxil.dll` is.
    fn build_valu_cs(body: &[u32]) -> HostShader {
        build_cs(body, false)
    }

    /// [`build_valu_cs`], with `heap` the view heap's address in `s6` (a
    /// `ResourceHeap` parameter; the body sets `s7`), for descriptors the
    /// body picks from it.
    fn build_cs(body: &[u32], heap: bool) -> HostShader {
        build_cs_full(body, heap, [1, 1, 1], false, false, None, |_| {})
    }

    // From vfrcp (buffer_tests.rs): the helpers its LARP_FP16_NATIVE_CVT / LARP_LEGACY_MUL_FAST tests use,
    // left out when they were taken into perf/one3.

    /// Validates `dxil` where a validator loads; a validator named by `LARP_DXIL` that
    /// does not load fails the test instead of skipping the check.
    fn validate_dxil(dxil: &[u8], what: &str) {
        match validator::Validator::load(validator::Validator::default_path().as_deref()) {
            Ok(mut v) => {
                let mut copy = dxil.to_vec();
                if let Err(e) = v.validate(&mut copy) {
                    panic!("{what}: DXIL validation failed: {e}");
                }
            }
            Err(e) => assert!(
                std::env::var_os("LARP_DXIL").is_none(),
                "{what}: LARP_DXIL is set but its validator does not load: {e}"
            ),
        }
    }


    /// Reference CPU model of the console's f32 -> f16 conversion (RTZ or RTNE),
    /// as `Lower::f16_bits` emits it.
    fn ref_f16_bits(x: u32, rtz: bool) -> u32 {
        let sign = (x >> 16) & 0x8000;
        let a = x & 0x7FFF_FFFF;
        let infinity = 0x7F80_0000u32;
        if a > infinity {
            return sign | 0x7E00 | ((a >> 13) & 0x3FF);
        }
        if a == infinity {
            return sign | 0x7C00;
        }
        let min_normal = 0x3880_0000u32;
        if a < min_normal {
            let e = a >> 23;
            let s = 126u32.wrapping_sub(e).min(31);
            let mant = if e == 0 { 0 } else { (a & 0x7F_FFFF) | 0x80_0000 };
            let q = mant >> s;
            let den = if rtz {
                q
            } else {
                let s1 = s.wrapping_sub(1);
                let half = (mant >> s1) & 1;
                let below = (1u32 << s1).wrapping_sub(1);
                let rest = u32::from((mant & below) != 0);
                let lsb = q & 1;
                q + (half & (rest | lsb))
            };
            return sign | den;
        }
        let rebased = a.wrapping_sub(0x3800_0000);
        let normal = if rtz {
            rebased >> 13
        } else {
            let lsb = (rebased >> 13) & 1;
            (rebased.wrapping_add(0xFFF).wrapping_add(lsb)) >> 13
        };
        let big = if rtz { 0x7BFF } else { 0x7C00 };
        let r = if normal >= 0x7C00 { big } else { normal };
        sign | r
    }

    /// [`build_cs`] for `threads`, a wave64 program with `wave64`; `emitted`: through
    /// [`super::super::emit`] (its retries included, such as taking per-lane branches
    /// wave-wide), else lowered once.
    fn build_cs_with(body: &[u32], heap: bool, threads: [u32; 3], wave64: bool, emitted: bool) -> HostShader {
        build_cs_full(body, heap, threads, wave64, emitted, None, |_| {})
    }

    fn build_cs_with_table_entry(
        body: &[u32],
        heap: bool,
        extra_view: Option<(u32, ResourceType)>,
        check: impl FnOnce(&lower::Lowered),
    ) -> HostShader {
        build_cs_full(body, heap, [1, 1, 1], false, false, extra_view, check)
    }

    fn build_cs_full(
        body: &[u32],
        heap: bool,
        threads: [u32; 3],
        wave64: bool,
        emitted: bool,
        extra_view: Option<(u32, ResourceType)>,
        check: impl FnOnce(&lower::Lowered),
    ) -> HostShader {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, sgpr(i)));
        }
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);
        let mut native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: VGPRS.get(),
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                // 5 user SGPRs: s0..s4; group memory in blocks of 512 bytes
                rsrc2: 5 << 1 | LDS.get().div_ceil(512) << 15,
                threads,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        if let Some((table_offset_dwords, kind)) = extra_view {
            native.used.push(UsedResource { table_offset_dwords, kind, ..native.used[0] });
        }
        if let Some((kind, stride)) = ENTRY_2.get() {
            native.used.push(UsedResource { table_offset_dwords: 16, kind, stride, ..native.used[0] });
        }
        if heap {
            native.layout.push(RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 6,
                slot: 2,
            });
            native.io = StageIo::Cs(ComputeIo {
                rsrc2: 8 << 1, // 8 user SGPRs: s0..s7
                threads,
            });
        }
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        if emitted {
            let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
            let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
            if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy).expect("DXIL validation failed");
            }
            return shader;
        }
        let l = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        check(&l);
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: l.dxil,
            user_data: l.user_data,
            static_samplers: Vec::new(),
            samplers: l.samplers,
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_indexed_views: res.root_indexed_views.clone(),
            half_views: l.half_views,
            half_accesses: l.half_accesses,
            lds_meetings: l.lds_meetings,
            constant_reads: l.constant_reads,
            slot_views: l.slot_views,
            direct_constants: l.direct_constants,
            static_views: l.static_views,
        };
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// Stores `v1` to the buffer, then reads it back into `v0` with the
    /// tbuffer load `op` in buffer format `format`.
    fn tbuffer_load_of_v1(op: u8, format: u8) -> HostShader {
        let mut body = buffer_store_dword(1, 8, 0).to_vec();
        body.extend(mtbuf(op, 0, 8, format));
        build_valu_cs(&body)
    }

    #[test]
    fn scalar_table_srv_reads_at_computed_offsets_take_a_bounded_view_by_hash() {
        use super::super::by_hash::{Lowering, enter_lowering};

        let mut descriptor = s_load_dwordx4(12, 4);
        descriptor[1] |= 32; // table slot 1, entry 1
        // s_buffer_load_dwordx2 s[16:17], s[12:15], immediate 8 or register s0.
        for listed in [false, true] {
            let _lowering = enter_lowering(Lowering {
                bounded_scalar_reads: listed,
                ..Lowering::default()
            });
            for (offset, computed) in [((125 << 25) | 8, false), (0, true)] {
                let mut body = descriptor.to_vec();
                body.extend([0xf424_0406, offset]);
                body.push(vop1(0x001, 0, sgpr(17)));
                build_cs_with_table_entry(&body, false, Some((8, ResourceType::Srv)), |lowered| {
                    // Only a read the code places may pass the view's end, and only a
                    // program `by_hash` names is bound by it: every other keeps the heap form.
                    assert_eq!(
                        lowered.slot_views.contains(&(1, 1)),
                        listed && computed,
                        "listed {listed}, computed {computed}"
                    );
                });
                build_cs_with_table_entry(&body, false, Some((8, ResourceType::Cbv)), |lowered| {
                    assert!(!lowered.slot_views.contains(&(1, 1)));
                });
            }
        }
    }

    #[test]
    fn scalar_uint_table_uav_emits_integer_load_and_full_mask_store() {
        use super::super::by_hash::{Lowering, enter_lowering};

        let _lowering = enter_lowering(Lowering {
            uint_buffer: Some((4, 480)),
            ..Lowering::default()
        });
        for (dword, format, ty) in [(480, 0x105, "i32"), (484, 0x409, "f32")] {
            let mut body = vec![vop1(0x001, 5, 128)]; // element 0
            let mut descriptor = s_load_dwordx4(12, 4);
            descriptor[1] |= dword * 4;
            body.extend(descriptor);
            body.extend(mubuf(0x07, 1, 5, 12, true, 0));
            body.extend(mubuf(0x00, 0, 5, 12, true, 0));
            // Put the next descriptor inside the same declared UAV range; it is not the UINT view.
            build_cs_with_table_entry(&body, false, Some((480, ResourceType::Uav)), |lowered| {
                assert_eq!(
                    lowered.typed_buffer_accesses,
                    [
                        (format!("dx.op.bufferStore.{ty}"), [0x100a, format], Some(15)),
                        (format!("dx.op.bufferLoad.{ty}"), [0x100a, format], None),
                    ],
                    "table dword {dword}"
                );
            });
        }
    }

    /// One GPU test at a time (several at once on WARP have hung or
    /// crashed the test process in cool_fox's runs).
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn device(warp: bool) -> Result<Host, String> {
        let err = |e: windows::core::Error| e.message().to_string();
        // SAFETY: plain D3D12/DXGI calls with valid out pointers.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
            let mut device: Option<ID3D12Device> = None;
            if warp {
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().map_err(err)?;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
            } else {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                if let Some(made) = &device
                    && let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                    && let Ok(desc) = adapter.GetDesc1()
                    && (desc.Flags & 2 != 0 || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
                {
                    return Err("the default device is the software adapter".to_owned());
                }
            }
            let device = device.ok_or("no device")?;
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
            device
                .CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut sm).cast(), size_of_val(&sm) as u32)
                .map_err(err)?;
            if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                return Err(format!("SM {:#x} only", sm.HighestShaderModel.0));
            }
            Ok(Host { device })
        }
    }

    fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: valid descriptions and out pointer.
        unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }
            .expect("CreateCommittedResource");
        r.expect("a buffer")
    }

    fn transition(r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResource: unsafe { std::mem::transmute_copy(r) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: from,
                    StateAfter: to,
                }),
            },
        }
    }

    /// What the view heap holds besides the raw view of the buffer at slot
    /// 0: at `slot`, a typed view of `format` of 4 elements, and the host's
    /// table of strides by slot ([`super::super::SLOT_STRIDES`]) its
    /// `stride` there. An unordered view of the buffer from byte 64 (for
    /// stores; the translation reads a view the program picks from the heap
    /// and does not write as a shader resource), or with `read` a shader
    /// resource view of other memory whose first two dwords are those.
    thread_local! {
        /// PERF-PORT-1 tests: the bytes [`run`] binds the root views of table constant views
        /// (`SLOT_DIRECT_BASE + k`) at, and the byte of them each view starts at.
        static DIRECT_DATA: std::cell::RefCell<Option<(Vec<u8>, u64)>> = const { std::cell::RefCell::new(None) };
        /// ROOT-VIEWS-50 must-fail plant: a shader with `USER_DIRECT_SHIFT` gets 0 rows (its root
        /// CBV still bound on the 256 bytes below the view, as the card reads one bound off 256).
        static DIRECT_SHIFT_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    #[derive(Clone, Copy)]
    struct Typed {
        slot: u32,
        format: DXGI_FORMAT,
        stride: u32,
        read: Option<[u32; 2]>,
    }

    /// Runs `shader` once per case (the case in its root constants) on
    /// `host`; the dword it stores, per case. The table's list (t252), the
    /// shifts (t253) and every other root view the translation declares
    /// read zeros (the table's descriptor is the raw view at heap slot 0),
    /// but the table of strides, which holds `typed`'s.
    fn run(host: &Host, shader: &HostShader, cases: &[[u32; 4]], typed: Option<Typed>) -> Result<Vec<u32>, String> {
        run_bound(host, shader, cases, typed, &Bound::default())
    }

    /// What [`run_bound`] binds besides [`run`]'s zeros: the table's list (t252) as
    /// these dwords, a raw view in the view heap (slot, bytes, the view's size in bytes),
    /// and root SRVs at these slots on these bytes.
    #[derive(Default)]
    struct Bound {
        list: Vec<u32>,
        raw: Option<(usize, Vec<u8>, u32)>,
        root_srvs: Vec<(u8, Vec<u8>)>,
        /// Dwords of the table of strides by heap slot (slot, dword): a view the program
        /// picks from the heap is a buffer where its dword is not 0.
        strides: Vec<(usize, u32)>,
        /// Bytes of the buffer read back per case; 0: the first dword.
        copy: u64,
        /// A view in the view heap of memory of its own.
        second: Option<Second>,
    }

    /// [`Bound::second`]: what it holds, the view's size, its format (none: raw), and whether it is written
    /// (then its memory comes after the results).
    struct Second {
        slot: usize,
        bytes: Vec<u8>,
        size: u32,
        format: Option<(DXGI_FORMAT, u32)>,
        written: bool,
    }

    /// An upload buffer holding `bytes` (at least 256).
    fn uploaded(device: &ID3D12Device, bytes: &[u8]) -> Result<ID3D12Resource, String> {
        let b = buffer(device, (bytes.len() as u64).max(256), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        let mut p = std::ptr::null_mut();
        // SAFETY: a mapped upload buffer at least `bytes.len()` long.
        unsafe {
            b.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len());
            b.Unmap(0, None);
        }
        Ok(b)
    }

    /// [`run`] with `bound`'s list, heap view and root SRVs.
    fn run_bound(host: &Host, shader: &HostShader, cases: &[[u32; 4]], typed: Option<Typed>, bound: &Bound) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        let n = cases.len() as u64;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the
        // list's resources outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .map_err(|e| e.to_string())?;
            let each = if bound.copy == 0 { 4 } else { bound.copy };
            let size = each.max(256);
            let target = buffer(device, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, each * n.max(1), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: (size / 4) as u32,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateUnorderedAccessView(&target, None, Some(&uav), cpu);
            for k in 1..16 {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k * step };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            let mut kept = Vec::new();
            if let Some((slot, bytes, size)) = &bound.raw {
                let b = uploaded(device, bytes)?;
                let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: size / 4, Flags: D3D12_BUFFER_SRV_FLAG_RAW, ..Default::default() },
                    },
                };
                device.CreateShaderResourceView(&b, Some(&view), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot * step });
                kept.push(b);
            }
            let mut second = None;
            if let Some(v) = &bound.second {
                let up = uploaded(device, &v.bytes)?;
                let b = buffer(device, v.bytes.len() as u64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
                list.CopyBufferRegion(&b, 0, &up, 0, v.bytes.len() as u64);
                let to = if v.written { D3D12_RESOURCE_STATE_UNORDERED_ACCESS } else { D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE };
                list.ResourceBarrier(&[transition(&b, D3D12_RESOURCE_STATE_COPY_DEST, to)]);
                let (format, each) = v.format.unwrap_or((DXGI_FORMAT_R32_TYPELESS, 4));
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + v.slot * step };
                if v.written {
                    let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: format,
                        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_UAV {
                                NumElements: v.size / each,
                                Flags: if v.format.is_none() { D3D12_BUFFER_UAV_FLAG_RAW } else { D3D12_BUFFER_UAV_FLAG_NONE },
                                ..Default::default()
                            },
                        },
                    };
                    device.CreateUnorderedAccessView(&b, None, Some(&view), at);
                } else {
                    let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: format,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV {
                                NumElements: v.size / each,
                                Flags: if v.format.is_none() { D3D12_BUFFER_SRV_FLAG_RAW } else { D3D12_BUFFER_SRV_FLAG_NONE },
                                ..Default::default()
                            },
                        },
                    };
                    device.CreateShaderResourceView(&b, Some(&view), at);
                }
                let back = v.written.then(|| buffer(device, v.bytes.len() as u64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST));
                kept.push(up);
                second = Some((b, back));
            }
            let strides = buffer(device, 1 << 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            strides.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 1 << 16);
            let mut _source = None;
            if let Some(t) = typed {
                p.cast::<u32>().add(t.slot as usize).write(t.stride);
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + t.slot as usize * step };
                match t.read {
                    None => {
                        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_UAV { FirstElement: 8, NumElements: 4, ..Default::default() },
                            },
                        };
                        device.CreateUnorderedAccessView(&target, None, Some(&view), at);
                    }
                    Some(words) => {
                        let b = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                        let mut q = std::ptr::null_mut();
                        b.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
                        std::ptr::write_bytes(q.cast::<u8>(), 0, 256);
                        std::ptr::copy_nonoverlapping(words.as_ptr(), q.cast::<u32>(), 2);
                        b.Unmap(0, None);
                        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 4, ..Default::default() },
                            },
                        };
                        device.CreateShaderResourceView(&b, Some(&view), at);
                        _source = Some(b);
                    }
                }
            }
            for &(slot, stride) in &bound.strides {
                p.cast::<u32>().add(slot).write(stride);
            }
            strides.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            // Root views after the user data, by slot then kind, as
            // `Host::root_signature_for` declares them.
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            // PERF-PORT-1: the bytes a test gives the root views of table constant views
            // ([`DIRECT_DATA`]), bound at their byte `at`; none given: zeros as every other view.
            let mut _direct_bytes = None;
            let direct_va = match DIRECT_DATA.with(|d| d.borrow().clone()) {
                Some((bytes, at)) => {
                    let b = buffer(device, bytes.len() as u64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                    let mut q = std::ptr::null_mut();
                    b.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), q.cast::<u8>(), bytes.len());
                    b.Unmap(0, None);
                    let va = b.GetGPUVirtualAddress() + at;
                    // (alive until the list ran: the function's end)
                    _direct_bytes = Some(b);
                    Some(va)
                }
                None => None,
            };
            // ROOT-VIEWS-50 (`LARP_DIRECT_CBV_SHIFT`): as the host binds them, a shader that asks
            // for its root CBVs' rows has them bound on the 256 bytes below the view and is told
            // the rows between ([`DIRECT_SHIFT_PLANT`]: told none).
            let shifted = shader.user_data.iter().any(|u| u.root == RootType::Other(crate::emit::USER_DIRECT_SHIFT));
            let shift_rows = match direct_va {
                Some(va) if shifted && !DIRECT_SHIFT_PLANT.get() => ((va & 255) >> 4) as u32,
                _ => 0,
            };
            let cbv_va = if shifted { direct_va.map(|va| va & !255) } else { direct_va };
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                let direct = direct_va.filter(|_| super::super::is_direct_constant_slot(slot));
                match kind {
                    0 if direct.is_some() => list.SetComputeRootConstantBufferView(
                        param,
                        cbv_va.filter(|_| super::super::is_direct_constant_slot(slot)).unwrap_or(zero_va),
                    ),
                    1 if direct.is_some() => list.SetComputeRootShaderResourceView(param, direct.unwrap_or(zero_va)),
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::SLOT_STRIDES => {
                        list.SetComputeRootShaderResourceView(param, strides.GetGPUVirtualAddress())
                    }
                    1 if slot == super::super::SLOT_TABLES && !bound.list.is_empty() => {
                        let words: Vec<u8> = bound.list.iter().flat_map(|w| w.to_le_bytes()).collect();
                        let b = uploaded(device, &words)?;
                        list.SetComputeRootShaderResourceView(param, b.GetGPUVirtualAddress());
                        kept.push(b);
                    }
                    1 if let Some((_, bytes)) = bound.root_srvs.iter().find(|r| r.0 == slot) => {
                        let b = uploaded(device, bytes)?;
                        list.SetComputeRootShaderResourceView(param, b.GetGPUVirtualAddress());
                        kept.push(b);
                    }
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            for (i, case) in cases.iter().enumerate() {
                let mut ud = vec![0u32; dwords];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Constants, 0) => case[u.dword as usize],
                        (RootType::Table, 1) | (RootType::ResourceHeap, 2) => 0,
                        (RootType::Other(crate::emit::USER_ZERO), 0) => 0,
                        (RootType::Other(crate::emit::USER_DIRECT_SHIFT), _) => shift_rows,
                        (RootType::Other(crate::emit::USER_TABLE_WORD), 1) => {
                            bound.list.get((u.dword / 8) as usize).copied().unwrap_or(0)
                        }
                        (RootType::Other(crate::emit::USER_TABLE_SHIFT), 1) => {
                            let word = bound.list.get((u.dword / 8) as usize).copied().unwrap_or(0);
                            if word & crate::emit::BYTES_IN_HEAP != 0 {
                                word << 4
                            } else {
                                let at = word as usize * 4;
                                bound.root_srvs.iter().find(|r| r.0 == crate::emit::SLOT_SHIFTS)
                                    .and_then(|r| r.1.get(at..at + 4))
                                    .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()))
                            }
                        }
                        other => return Err(format!("unexpected user data {other:?}")),
                    };
                }
                list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                list.Dispatch(1, 1, 1);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&back, each * i as u64, &target, 0, each);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            if let Some((b, Some(back))) = &second {
                list.ResourceBarrier(&[transition(b, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyResource(back, b);
            }
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatches did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let mut out = std::slice::from_raw_parts(p.cast::<u32>(), cases.len() * (each / 4) as usize).to_vec();
            back.Unmap(0, None);
            if let (Some((_, Some(back))), Some(v)) = (&second, &bound.second) {
                let mut p = std::ptr::null_mut();
                back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
                out.extend_from_slice(std::slice::from_raw_parts(p.cast::<u32>(), v.bytes.len() / 4));
                back.Unmap(0, None);
            }
            Ok(out)
        }
    }

    /// [`run`] on the hardware adapter and WARP (those there are), checking
    /// each result with `check(backend, case, result)`.
    fn run_cases(shader: &HostShader, cases: &[[u32; 4]], check: impl FnMut(&str, [u32; 4], u32)) {
        run_cases_with(shader, cases, None, check);
    }

    /// [`run_cases`] with a typed view in the heap ([`Typed`]).
    fn run_cases_with(
        shader: &HostShader,
        cases: &[[u32; 4]],
        typed: Option<Typed>,
        mut check: impl FnMut(&str, [u32; 4], u32),
    ) {
        let _one = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {label} device ({e}); skipped");
                    continue;
                }
            };
            let got = run(&host, shader, cases, typed).unwrap_or_else(|e| panic!("{label}: {e}"));
            for (case, got) in cases.iter().zip(got) {
                check(label, *case, got);
            }
            ran += 1;
        }
        assert!(ran > 0, "no SM 6.6 device");
    }

    /// Codes of the normalized formats sampled below: every code of up to
    /// 10 bits; for 16 bits a stride, the RX 6700 XT's division misses
    /// (257, 261, ...) and the ends.
    fn normalized_codes(bits: u32) -> Vec<u32> {
        if bits <= 10 {
            return (0..1 << bits).collect();
        }
        let edges = [1, 2, 3, 255, 256, 257, 261, 265, 269, 511, 512, 1000, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF];
        (0..=0xFFFF).step_by(257).chain(edges).collect()
    }

    /// A normalized format's ends load as exactly 1.0 and -1.0, the signed
    /// formats' two lowest codes both -1.0.
    #[test]
    fn normalized_buffer_formats_load_their_ends_exactly() {
        // tbuffer_load_format_x; (format, dword stored, value loaded).
        let cases: &[(u8, u32, f32)] = &[
            (1, 0xFF, 1.0),   // 8_UNORM
            (7, 0xFFFF, 1.0), // 16_UNORM
            (2, 0x7F, 1.0),   // 8_SNORM: the top, the one above the lowest, the lowest
            (2, 0x81, -1.0),
            (2, 0x80, -1.0),
            (8, 0x7FFF, 1.0), // 16_SNORM
            (8, 0x8001, -1.0),
            (8, 0x8000, -1.0),
        ];
        for &(format, stored, want) in cases {
            let shader = tbuffer_load_of_v1(0, format);
            run_cases(&shader, &[[stored, 0, 0, 0]], |backend, _, got| {
                assert_eq!(got, want.to_bits(), "{backend}: format {format} of {stored:#x} = {got:#010x}, want {want}");
            });
        }
    }

    /// `LARP_CUT_USHORT`: a `buffer_load_ushort` at a byte offset known even (v3 << 1)
    /// reads one dword and gives the same 16 bits at every even offset; at an offset not
    /// known even (v3 as is) the cut keeps both dwords; the planted form (the second dword
    /// dropped everywhere) is caught at byte 3, where the value straddles two dwords.
    #[test]
    fn cut_ushort_reads_one_dword_at_even_offsets_and_catches_a_straddle() {
        use super::super::xcost::{CUT_USHORT, SPEC_PLANT, SpecOverride};
        let (lo, hi) = (0x4433_2211u32, 0x8877_6655u32);
        let bytes: Vec<u8> = lo.to_le_bytes().into_iter().chain(hi.to_le_bytes()).collect();
        let want = |b: u32| u32::from(bytes[b as usize]) | u32::from(bytes[b as usize + 1]) << 8;
        let program = |even: bool| {
            let mut body = buffer_store_dword(1, 8, 0).to_vec();
            body.extend(buffer_store_dword(2, 8, 4));
            if even {
                body.push(vop2(0x1a, 3, 3, 128 + 1));
            }
            let mut load = mubuf(0x0a, 0, 3, 8, false, 0);
            load[0] |= 1 << 12;
            body.extend(load);
            build_valu_cs(&body)
        };
        for (bits, even) in [(0, true), (CUT_USHORT, true), (0, false), (CUT_USHORT, false)] {
            let _arm = SpecOverride::set(bits);
            let shader = program(even);
            let cases: Vec<[u32; 4]> = (0..if even { 4 } else { 7 }).map(|k| [lo, hi, k, 0]).collect();
            run_cases(&shader, &cases, |label, case, got| {
                let at = if even { case[2] * 2 } else { case[2] };
                assert_eq!(got, want(at), "{label}: cut {bits:#x}, byte {at}");
            });
        }
        let (off, on) = {
            let _a = SpecOverride::set(0);
            let off = program(true);
            let _b = SpecOverride::set(CUT_USHORT);
            (off, program(true))
        };
        assert_ne!(off.dxil, on.dxil, "the cut does not reach the even program");
        let _wrong = SpecOverride::set(CUT_USHORT | SPEC_PLANT);
        let bad = program(false);
        let mut caught = false;
        run_cases(&bad, &[[lo, hi, 3, 0]], |_, _, got| caught |= got != want(3));
        assert!(caught, "the planted one-dword read was not caught at a straddle");
    }

    /// `LARP_CUT_FENCE` (the exact part of #5513): a barrier after a UAV store keeps its UAV
    /// fence (mode 11); a barrier with no UAV write before it on any path loses only the UAV
    /// fence (mode 9; off it has 11, as every barrier of a program that writes UAVs). The
    /// planted form (the kept and dropped sets swapped) is caught: the barrier after the
    /// store loses its fence.
    #[test]
    fn cut_fence_drops_the_uav_fence_only_where_no_write_comes_before() {
        use super::super::xcost::{CUT_FENCE, SPEC_PLANT, SpecOverride};
        const S_BARRIER: u32 = 0xBF8A_0000;
        let modes = |bits: u32, body: &[u32]| -> Vec<String> {
            let _arm = SpecOverride::set(bits);
            let shader = build_valu_cs(body);
            super::super::xcost_tests::disassemble(&shader.dxil)
                .lines()
                .filter(|l| l.contains("@dx.op.barrier(i32 80"))
                .map(|l| l.split("i32 80, i32 ").nth(1).unwrap_or("").split(|c: char| !c.is_ascii_digit()).next().unwrap_or("").to_owned())
                .collect()
        };
        // A: a store, then the barrier (then the program's own store of v0).
        let mut a = buffer_store_dword(1, 8, 4).to_vec();
        a.push(S_BARRIER);
        // B: the barrier first, a store after it.
        let mut b = vec![S_BARRIER];
        b.extend(buffer_store_dword(1, 8, 4));
        assert_eq!(modes(0, &a), ["11"], "off, store then barrier");
        assert_eq!(modes(0, &b), ["11"], "off, barrier then store");
        assert_eq!(modes(CUT_FENCE, &a), ["11"], "on: a write before the barrier keeps the fence");
        assert_eq!(modes(CUT_FENCE, &b), ["9"], "on: no write before the barrier");
        assert_eq!(modes(CUT_FENCE | SPEC_PLANT, &a), ["9"], "the planted form is not what the test catches");
    }

    #[test]
    fn cut_norm_checks_every_code_and_catches_missing_tail() {
        use super::super::xcost::{CUT_NORM, SPEC_PLANT, SpecOverride};
        let mut missed = 0;
        for w in 2..=16 {
            let (scale, tail) = lower::norm_scale(w);
            let d = (1 << w) - 1;
            for x in 0..d {
                let f = x as f32;
                let want = super::nearest(x, d);
                assert_eq!(f.mul_add(scale, f * tail).to_bits(), want);
                assert_eq!((f * scale + f * tail).to_bits(), want);
                missed += usize::from((f * scale).to_bits() != want);
            }
        }
        assert!(missed > 0);
        let _on = SpecOverride::set(CUT_NORM);
        normalized_buffer_formats_load_correctly_rounded_quotients();
        let _wrong = SpecOverride::set(CUT_NORM | SPEC_PLANT);
        let bad = tbuffer_load_of_v1(0, 1);
        run_cases(&bad, &[[1, 0, 0, 0]], |_, _, got| assert_ne!(got, super::nearest(1, 255)));
    }

    /// Every normalized code loads as the float nearest its exact quotient,
    /// as the console's buffer unit converts it, not as the host divides:
    /// unsigned and signed, 8, 10 (the x channel of 2_10_10_10) and 16
    /// bits, the signed formats' two lowest codes -1.0.
    #[test]
    fn normalized_buffer_formats_load_correctly_rounded_quotients() {
        // (format, bits, signed): 8_UNORM, 16_UNORM, 8_SNORM, 16_SNORM,
        // 2_10_10_10_UNORM and _SNORM.
        for (format, bits, signed) in [(1u8, 8u32, false), (7, 16, false), (2, 8, true), (8, 16, true), (50, 10, false), (51, 10, true)] {
            let shader = tbuffer_load_of_v1(0, format);
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                // The magnitude's nearest quotient, its sign; the ends 1.0
                // and -1.0 (and the lowest code -1.0 too).
                let (m, d, negative) = if signed {
                    let top = (1i32 << (bits - 1)) - 1;
                    let s = (((a << (32 - bits)) as i32) >> (32 - bits)).max(-top);
                    (s.unsigned_abs(), top as u32, s < 0)
                } else {
                    (a, (1u32 << bits) - 1, false)
                };
                let q = if m == d { 1.0f32.to_bits() } else { super::nearest(m, d) };
                let want = if negative { q | 0x8000_0000 } else { q };
                let sign = if signed { "signed" } else { "unsigned" };
                assert_eq!(got, want, "{backend}: {bits}-bit {sign} normalized {a:#x} loads as {got:#010x}, want {want:#010x}");
            });
        }
    }

    /// A title truncates `x * (2^n - 1)` back to the code it stored (a
    /// material index read from a vertex colour's alpha, as
    /// `v_mul_legacy_f32` by 255.0 then `v_cvt_u32_f32`): every code comes
    /// back as itself, which a quotient one ulp low breaks.
    #[test]
    fn normalized_codes_truncate_back_to_themselves() {
        for (format, bits) in [(1u8, 8u32), (7, 16)] {
            let scale = (((1u32 << bits) - 1) as f32).to_bits();
            let mut body = buffer_store_dword(1, 8, 0).to_vec();
            body.extend(mtbuf(0, 0, 8, format));
            // v_mul_legacy_f32 v0, literal, v0; v_cvt_u32_f32 v0, v0.
            body.extend([0x07 << 25 | 0xFF, scale]);
            body.push(vop1(0x07, 0, vgpr(0)));
            let shader = build_valu_cs(&body);
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                assert_eq!(got, a, "{backend}: {bits}-bit code {a} comes back as {got}");
            });
        }
    }

    /// d16 data through a typed view the program picks from the view heap,
    /// as the face network keeps its tensors (`R16G16B16A16_UINT`): stored
    /// (`buffer_store_format_d16_xyzw` at element 0 of the unordered view at
    /// slot 1, then the memory read back raw) and loaded
    /// (`buffer_load_format_d16_xyzw` of the view at slot 2), each channel's
    /// 16 bits through a view of an integer format, unsigned or signed, as
    /// they are; through a float view (`R16G16B16A16_FLOAT`) halves, as
    /// before.
    #[test]
    fn d16_data_of_integer_views_picked_from_the_heap_keeps_its_bits() {
        use super::super::{VIEW_INTEGER, VIEW_SIGNED};
        // s7 = 0, the heap address's high half; v_mov_b32 v5, 0: element 0;
        // s[12:15] the descriptor at byte s3 of the view heap.
        let program = |access: [u32; 2], out: [u32; 2]| {
            let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 128)];
            body.extend(s_load_dwordx4_at(12, 6, 3));
            body.extend(access);
            body.extend(out);
            build_cs(&body, true)
        };
        // buffer_store_format_d16_xyzw v[1:2], v5, s[12:15] idxen, then
        // buffer_load_dword v0, off, s[8:11] offset:64 / 68.
        let store = mubuf(0x87, 1, 5, 12, true, 0);
        let stores = [mubuf(0x0C, 0, 0, 8, false, 64), mubuf(0x0C, 0, 0, 8, false, 68)];
        // buffer_load_format_d16_xyzw v[6:7], v5, s[12:15] idxen, then
        // v_mov_b32 v0, v6 / v7 (and once more, for two words).
        let load = mubuf(0x83, 6, 5, 12, true, 0);
        let loads = [6, 7].map(|r| [vop1(0x001, 0, vgpr(r)), vop1(0x001, 0, vgpr(r))]);
        // (format, the table's dword, two dwords of data)
        let views = [
            (DXGI_FORMAT_R16G16B16A16_UINT, 8 | VIEW_INTEGER, [0xBEEF_1234u32, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_SINT, 8 | VIEW_INTEGER | VIEW_SIGNED, [0xBEEF_1234, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 8, [0x4000_3C00, 0x3555_C200]),
        ];
        let mut wrong = Vec::new();
        for (format, stride, data) in views {
            for k in 0..2 {
                for (what, slot, access, out, read) in [
                    ("stored", 1u32, store, stores[k], None),
                    ("loaded", 2, load, loads[k], Some(data)),
                ] {
                    let typed = Typed { slot, format, stride, read };
                    let case = [data[0], data[1], 0, 32 * slot];
                    run_cases_with(&program(access, out), &[case], Some(typed), |backend, _, got| {
                        let want = data[k];
                        if got != want {
                            wrong.push(format!(
                                "{backend}: {format:?} ({stride:#x}), dword {k} {what}: {got:#010x}, want {want:#010x}"
                            ));
                        }
                    });
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    mod host_float_tests {
        use super::*;

        struct ResetFloatBits(Option<u32>);
        impl Drop for ResetFloatBits {
            fn drop(&mut self) {
                crate::emit::lower::set_test_host_float_bits(self.0);
            }
        }

        fn with_float_bits<R>(bits: u32, f: impl FnOnce() -> R) -> R {
            let prev = crate::emit::lower::set_test_host_float_bits(Some(bits));
            let _guard = ResetFloatBits(prev);
            f()
        }

        pub(super) const fn vop2(op: u32, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
            (op << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | (src0 as u32 & 0x1FF)
        }

        const fn v_mov_lit(vdst: u8, lit: u32) -> [u32; 2] {
            [vop1(0x01, vdst, 0xFF), lit]
        }

        const fn vop3_med3(vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
            [
                (0x35 << 26) | (0x157 << 16) | (vdst as u32),
                ((src2 as u32) << 18) | ((src1 as u32) << 9) | (src0 as u32),
            ]
        }

        fn eval_shader(bits: u32, body: &[u32], cases: &[[u32; 4]]) -> Vec<(&'static str, Vec<u32>)> {
            let shader = with_float_bits(bits, || build_valu_cs(body));
            let mut by_backend: Vec<(&'static str, Vec<u32>)> = Vec::new();
            run_cases(&shader, cases, |label, _, got| {
                let static_label: &'static str = match label {
                    "hardware" => "hardware",
                    "warp" => "warp",
                    other => panic!("unexpected backend {other}"),
                };
                if let Some((_, vec)) = by_backend.iter_mut().find(|(l, _)| *l == static_label) {
                    vec.push(got);
                } else {
                    let mut vec = Vec::with_capacity(cases.len());
                    vec.push(got);
                    by_backend.push((static_label, vec));
                }
            });
            by_backend
        }

        const EDGE_F32: [u32; 13] = [
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x3F80_0000, // 1.0
            0xBF80_0000, // -1.0
            0x3F00_0000, // 0.5
            0x4000_0000, // 2.0
            f32::MIN_POSITIVE.to_bits(),
            0x0000_0001, // +subnormal
            0x8000_0001, // -subnormal
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            0x7FC0_0000, // +qNaN
            0xFFC0_0001, // -qNaN
        ];

        fn bits_match_nan_aware(got: u32, want: u32) -> bool {
            if f32::from_bits(got).is_nan() && f32::from_bits(want).is_nan() {
                true
            } else {
                got == want
            }
        }

        #[test]
        fn bitmask_isolates_each_fast_path_in_emitted_dxil() {
            // 1. FMax/FMin: only bit 0 changes emitted DXIL.
            let max_body = [vop2(0x10, 0, 2, vgpr(1))];
            let dxil_0 = with_float_bits(0, || build_valu_cs(&max_body).dxil);
            let dxil_1 = with_float_bits(1, || build_valu_cs(&max_body).dxil);
            let dxil_2 = with_float_bits(2, || build_valu_cs(&max_body).dxil);
            let dxil_4 = with_float_bits(4, || build_valu_cs(&max_body).dxil);
            assert_ne!(dxil_0, dxil_1, "bit 0 must affect v_max_f32 lowering");
            assert_eq!(dxil_0, dxil_2, "bit 1 must not affect v_max_f32 lowering");
            assert_eq!(dxil_0, dxil_4, "bit 2 must not affect v_max_f32 lowering");

            // 2. legacy_mul (dynamic): bit 1 only optimizes constant factors; two dynamic operands stay unchanged.
            let mul_body = [vop2(0x07, 0, 2, vgpr(1))];
            let m0 = with_float_bits(0, || build_valu_cs(&mul_body).dxil);
            let m1 = with_float_bits(1, || build_valu_cs(&mul_body).dxil);
            let m2 = with_float_bits(2, || build_valu_cs(&mul_body).dxil);
            let m4 = with_float_bits(4, || build_valu_cs(&mul_body).dxil);
            assert_eq!(m0, m1, "bit 0 must not affect v_mul_legacy_f32 lowering");
            assert_eq!(m0, m2, "bit 1 must leave dynamic v_mul_legacy_f32 unchanged");
            assert_eq!(m0, m4, "bit 2 must not affect v_mul_legacy_f32 lowering");

            // 3. legacy_mul with inline normal constant vs subnormal literal:
            // normal constant skips its own zero check; subnormal literal must NOT.
            let sub_const_body = [vop2(0x07, 0, 1, 0xFF), 0x0000_0001];
            let norm_const_body = [vop2(0x07, 0, 1, 244)]; // 2.0 inline float
            let sub_dxil = with_float_bits(2, || build_valu_cs(&sub_const_body).dxil);
            let norm_base = with_float_bits(0, || build_valu_cs(&norm_const_body).dxil);
            let norm_dxil = with_float_bits(2, || build_valu_cs(&norm_const_body).dxil);
            assert_ne!(sub_dxil, norm_dxil, "subnormal constant must not use normal-constant shortcut");
            assert!(norm_dxil.len() <= norm_base.len(), "bit 1 constant shortcut must not bloat DXIL");

            // 4. med3 with two non-NaN inline constants in all 3 permutations: only bit 2 changes emitted DXIL.
            for perm in [
                [vgpr(1), 128u16, 242u16], // (v, 0.0, 1.0)
                [128u16, vgpr(1), 242u16], // (0.0, v, 1.0)
                [128u16, 242u16, vgpr(1)], // (0.0, 1.0, v)
            ] {
                let med_body = vop3_med3(0, perm[0], perm[1], perm[2]);
                let d0 = with_float_bits(0, || build_valu_cs(&med_body).dxil);
                let d1 = with_float_bits(1, || build_valu_cs(&med_body).dxil);
                let d2 = with_float_bits(2, || build_valu_cs(&med_body).dxil);
                let d4 = with_float_bits(4, || build_valu_cs(&med_body).dxil);
                assert_eq!(d0, d1, "bit 0 must not affect med3 lowering");
                assert_eq!(d0, d2, "bit 1 must not affect med3 lowering");
                assert_ne!(d0, d4, "bit 2 must affect two-constant med3 lowering");
            }

            // 5. med3 with a NaN constant or 3 dynamic operands stays byte-identical under bit 2.
            let mut nan_med = v_mov_lit(2, 0x7FC0_0000).to_vec();
            nan_med.extend_from_slice(&v_mov_lit(3, 1.0f32.to_bits()));
            nan_med.extend_from_slice(&vop3_med3(0, vgpr(1), vgpr(2), vgpr(3)));
            assert_eq!(
                with_float_bits(0, || build_valu_cs(&nan_med).dxil),
                with_float_bits(4, || build_valu_cs(&nan_med).dxil),
                "NaN constant in med3 must fall back to baseline lowering"
            );
            let dyn_med = vop3_med3(0, vgpr(1), vgpr(2), vgpr(3));
            assert_eq!(
                with_float_bits(0, || build_valu_cs(&dyn_med).dxil),
                with_float_bits(4, || build_valu_cs(&dyn_med).dxil),
                "dynamic med3 must fall back to baseline lowering"
            );
        }

        /// `LARP_LEGACY_MUL_FAST`: on the hardware, the one-compare legacy product gives the
        /// two-compare one's bits for every pair of the edge values and a sweep, but where
        /// the two-compare one gives a NaN from a NaN factor (+0 here) or a -0 from two
        /// non-zero factors (+0 here). 0 × Inf and 0 × NaN stay +0.
        #[test]
        fn legacy_mul_fast_matches_the_exact_form_but_nan_factors_and_underflow_signs() {
            let body = [vop2(0x07, 0, 2, vgpr(1))];
            let exact = build_valu_cs(&body);
            let prev = lower::TEST_LEGACY_MUL_FAST.replace(Some(1));
            let fast = build_valu_cs(&body);
            lower::TEST_LEGACY_MUL_FAST.set(prev);
            validate_dxil(&fast.dxil, "v_mul_legacy_f32 fast");
            assert!(fast.dxil.len() < exact.dxil.len(), "fast {} vs exact {}", fast.dxil.len(), exact.dxil.len());
            let mut cases = Vec::new();
            for &a in &EDGE_F32 {
                for &b in &EDGE_F32 {
                    cases.push([a, b, 0, 0]);
                }
            }
            let mut x = 0x1234_5678u32;
            for _ in 0..50_000 {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let a = x;
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                cases.push([a, x, 0, 0]);
            }
            let _one = super::super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let Ok(host) = device(false) else {
                eprintln!("no SM 6.6 hardware device; skipped");
                return;
            };
            let want = run(&host, &exact, &cases, None).expect("hardware run, exact");
            let got = run(&host, &fast, &cases, None).expect("hardware run, fast");
            let nan = |v: u32| v & 0x7F80_0000 == 0x7F80_0000 && v & 0x7F_FFFF != 0;
            let mut bad = Vec::new();
            for (([a, b, ..], want), got) in cases.iter().zip(want).zip(got) {
                let allowed = got == want
                    || (nan(want) && (nan(*a) || nan(*b)) && got == 0)
                    || (want == 0x8000_0000 && got == 0);
                if !allowed && bad.len() < 20 {
                    bad.push(format!("{a:#010x} x {b:#010x}: got {got:#010x}, exact {want:#010x}"));
                }
            }
            // The cases the rule exists for: a zero factor against Inf and NaN.
            for (a, b) in [(0u32, 0x7F80_0000u32), (0x8000_0000, 0xFF80_0000), (0, 0x7FC0_0000), (0x7F80_0000, 0)] {
                let got = run(&host, &fast, &[[a, b, 0, 0]], None).expect("hardware run")[0];
                if got != 0 {
                    bad.push(format!("{a:#010x} x {b:#010x}: got {got:#010x}, want +0"));
                }
            }
            assert!(bad.is_empty(), "{} cases:\n{}", cases.len(), bad.join("\n"));
        }

        #[test]
        fn fmax_fmin_bit0_matches_baseline_across_edge_cases() {
            let mut cases = Vec::new();
            for &a in &EDGE_F32 {
                for &b in &EDGE_F32 {
                    cases.push([a, b, 0, 0]);
                }
            }
            for (op, name) in [(0x10u32, "v_max_f32"), (0x0F, "v_min_f32")] {
                let body = [vop2(op, 0, 2, vgpr(1))];
                let base = eval_shader(0, &body, &cases);
                let fast = eval_shader(1, &body, &cases);
                for ((label_b, b_res), (label_f, f_res)) in base.iter().zip(fast.iter()) {
                    assert_eq!(label_b, label_f);
                    for (idx, (&[a, b, ..], (&g0, &g1))) in cases.iter().zip(b_res.iter().zip(f_res.iter())).enumerate() {
                        let both_zero = (a & 0x7FFF_FFFF) == 0 && (b & 0x7FFF_FFFF) == 0;
                        if both_zero && *label_f == "warp" {
                            // DXIL FMax/FMin leaves +0 vs -0 sign unspecified when both inputs are zero;
                            // verify both results are zero.
                            assert_eq!(g1 & 0x7FFF_FFFF, 0, "warp {name} case {idx} ({a:#010x}, {b:#010x}): got {g1:#010x}");
                        } else {
                            assert!(
                                bits_match_nan_aware(g1, g0),
                                "{label_f} {name} mismatch at ({a:#010x}, {b:#010x}): fast={g1:#010x}, base={g0:#010x}"
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn legacy_mul_bit1_matches_baseline_across_edge_cases_and_constants() {
            let mut pair_cases = Vec::new();
            for &a in &EDGE_F32 {
                for &b in &EDGE_F32 {
                    pair_cases.push([a, b, 0, 0]);
                }
            }
            let dyn_body = [vop2(0x07, 0, 2, vgpr(1))];
            let base = eval_shader(0, &dyn_body, &pair_cases);
            let fast = eval_shader(2, &dyn_body, &pair_cases);
            for ((label_b, b_res), (label_f, f_res)) in base.iter().zip(fast.iter()) {
                assert_eq!(label_b, label_f);
                for (&[a, b, ..], (&g0, &g1)) in pair_cases.iter().zip(b_res.iter().zip(f_res.iter())) {
                    assert!(
                        bits_match_nan_aware(g1, g0),
                        "{label_f} dynamic legacy_mul ({a:#010x}, {b:#010x}): fast={g1:#010x}, base={g0:#010x}"
                    );
                }
            }

            let single_cases: Vec<[u32; 4]> = EDGE_F32.iter().map(|&a| [a, 0, 0, 0]).collect();
            for (cname, cbits) in [
                ("normal +2.0", 2.0f32.to_bits()),
                ("normal -0.5", (-0.5f32).to_bits()),
                ("subnormal", 0x0000_0001),
                ("zero", 0.0f32.to_bits()),
                ("inf", f32::INFINITY.to_bits()),
                ("qNaN", 0x7FC0_0000),
            ] {
                let body = [vop2(0x07, 0, 1, 0xFF), cbits];
                let base_c = eval_shader(0, &body, &single_cases);
                let fast_c = eval_shader(2, &body, &single_cases);
                for ((_, b_res), (label_f, f_res)) in base_c.iter().zip(fast_c.iter()) {
                    for (&[a, ..], (&g0, &g1)) in single_cases.iter().zip(b_res.iter().zip(f_res.iter())) {
                        assert!(
                            bits_match_nan_aware(g1, g0),
                            "{label_f} const({cname}) legacy_mul ({a:#010x}): fast={g1:#010x}, base={g0:#010x}"
                        );
                    }
                }
            }
        }

        #[test]
        fn med3_bit2_matches_baseline_for_all_permutations_and_edge_cases() {
            let single_cases: Vec<[u32; 4]> = EDGE_F32.iter().map(|&a| [a, 0, 0, 0]).collect();
            let configs: [(&str, u32, u32, [u32; 2]); 5] = [
                ("perm0 (v, 0, 1)", 0.0f32.to_bits(), 1.0f32.to_bits(), vop3_med3(0, vgpr(1), 128, 242)),
                ("perm1 (0, v, 1)", 0.0f32.to_bits(), 1.0f32.to_bits(), vop3_med3(0, 128, vgpr(1), 242)),
                ("perm2 (0, 1, v)", 0.0f32.to_bits(), 1.0f32.to_bits(), vop3_med3(0, 128, 242, vgpr(1))),
                ("reversed (v, 1, -1)", 1.0f32.to_bits(), (-1.0f32).to_bits(), vop3_med3(0, vgpr(1), 242, 243)),
                ("signed zeros (v, -0, +0)", 0x8000_0000, 0x0000_0000, vop3_med3(0, vgpr(1), 240, 128)),
            ];
            for (label, c1, c2, body) in configs {
                // For the signed-zeros check use v_mov_lit(-0.0) + inline +0.0 (`128`);
                // for the first four inline-constant configs, emit `vop3_med3` directly.
                let body_vec: Vec<u32> = if c1 == 0x8000_0000 {
                    let mut v = v_mov_lit(2, 0x8000_0000).to_vec();
                    v.extend_from_slice(&vop3_med3(0, vgpr(1), vgpr(2), 128));
                    v
                } else {
                    body.to_vec()
                };
                let base = eval_shader(0, &body_vec, &single_cases);
                let fast = eval_shader(4, &body_vec, &single_cases);
                let lo_bits = if f32::from_bits(c1).total_cmp(&f32::from_bits(c2)).is_le() { c1 } else { c2 };
                for ((_, b_res), (backend, f_res)) in base.iter().zip(fast.iter()) {
                    for (&[a, ..], (&g0, &g1)) in single_cases.iter().zip(b_res.iter().zip(f_res.iter())) {
                        if f32::from_bits(a).is_nan() {
                            if (lo_bits & 0x7FFF_FFFF) == 0 && (c2 & 0x7FFF_FFFF) == 0 && *backend == "warp" {
                                assert_eq!(g1 & 0x7FFF_FFFF, 0, "warp med3 {label} NaN input {a:#010x}: got {g1:#010x}");
                            } else {
                                // For med3(NaN, lo, hi), clamp yields lo (the non-NaN minimum), matching RDNA2.
                                assert_eq!(
                                    g1, lo_bits,
                                    "{backend} med3 {label} NaN input {a:#010x}: expected lo={lo_bits:#010x}, got {g1:#010x}"
                                );
                            }
                        } else if (g0 & 0x7FFF_FFFF) == 0
                            && (g1 & 0x7FFF_FFFF) == 0
                            && (*backend == "warp" || ((c1 & 0x7FFF_FFFF) == 0 && (c2 & 0x7FFF_FFFF) == 0))
                        {
                            // WARP's DXIL FMax/FMin and raw hardware FMin(FMax)/FMax(FMin) on (-0.0, +0.0)
                            // may differ in zero sign.
                        } else {
                            assert_eq!(
                                g1, g0,
                                "{backend} med3 {label} input {a:#010x}: fast={g1:#010x}, base={g0:#010x}"
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn all_bitmask_combinations_match_baseline_on_combined_shader() {
            // Exercises v_max_f32, v_min_f32, v_mul_legacy_f32, and med3(x, -1.0, 1.0) together.
            let body = [
                vop2(0x10, 5, 2, vgpr(1)), // v5 = max(v1, v2)
                vop2(0x0F, 6, 2, vgpr(1)), // v6 = min(v1, v2)
                vop2(0x07, 7, 6, vgpr(5)), // v7 = legacy_mul(v5, v6)
                vop3_med3(0, vgpr(7), 243, 242)[0], // v0 = med3(v7, -1.0, 1.0)
                vop3_med3(0, vgpr(7), 243, 242)[1],
            ];

            let mut cases = Vec::new();
            for &a in &EDGE_F32 {
                for &b in &EDGE_F32 {
                    cases.push([a, b, 0, 0]);
                }
            }
            let base = eval_shader(0, &body, &cases);
            for mask in 1..=7u32 {
                let fast = eval_shader(mask, &body, &cases);
                for ((_, b_res), (backend, f_res)) in base.iter().zip(fast.iter()) {
                    for (&[a, b, ..], (&g0, &g1)) in cases.iter().zip(b_res.iter().zip(f_res.iter())) {
                        // When bit 2 is set and v7 is NaN, clamp produces -1.0 while baseline returns min = -1.0 too;
                        // if WARP leaves +/-0 sign unspecified under bit 0, check magnitude for all-zero pairs.
                        let both_zero = (a & 0x7FFF_FFFF) == 0 && (b & 0x7FFF_FFFF) == 0;
                        if both_zero && *backend == "warp" && (mask & 1 != 0) {
                            assert_eq!(g1 & 0x7FFF_FFFF, 0);
                        } else if f32::from_bits(g0).is_nan() && (mask & 4 != 0) {
                            assert_eq!(g1, (-1.0f32).to_bits());
                        } else {
                            assert!(
                                bits_match_nan_aware(g1, g0),
                                "{backend} combined mask={mask} ({a:#010x}, {b:#010x}): fast={g1:#010x}, base={g0:#010x}"
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn wave32_non_nvidia_keeps_host_float_disabled_while_nvidia_enables_it() {
            assert_eq!(crate::emit::lower::resolve_host_float_bits(0b111, false), 0);
            assert_eq!(crate::emit::lower::resolve_host_float_bits(0b111, true), 0b111);
            assert_eq!(crate::emit::lower::resolve_host_float_bits(0b101, true), 0b101);

            let max_body = [vop2(0x10, 0, 2, vgpr(1))];
            let prev_wave = crate::emit::lower::TEST_HOST_WAVE32.replace(Some(true));
            let base_w32 = with_float_bits(0, || build_valu_cs(&max_body).dxil);
            let non_nv_w32 = with_float_bits(
                crate::emit::lower::resolve_host_float_bits(0b111, false),
                || build_valu_cs(&max_body).dxil,
            );
            let nv_w32 = with_float_bits(
                crate::emit::lower::resolve_host_float_bits(0b111, true),
                || build_valu_cs(&max_body).dxil,
            );
            crate::emit::lower::TEST_HOST_WAVE32.set(prev_wave);

            assert_eq!(base_w32, non_nv_w32, "wave32 non-NVIDIA must match baseline DXIL");
            assert_ne!(base_w32, nv_w32, "wave32 NVIDIA with LARP_HOST_FLOAT must emit optimized DXIL");
        }
    }

    const VCC_LO: u32 = 106;
    const EXEC_LO: u32 = 126;
    /// VOPC `v_cmp_eq_u32 vcc_lo, k, v0` (`k` an inline constant 0..=64; v0: the thread's id).
    const fn v_cmp_eq_v0(k: u32) -> u32 {
        0x7C00_0000 | 0xC2 << 17 | (128 + k)
    }
    /// SOP1 `s_and_saveexec_b32 s<sdst>, vcc_lo`.
    const fn s_and_saveexec_vcc(sdst: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x3C << 8 | VCC_LO
    }
    /// SOP2 `s_or_b32 exec_lo, exec_lo, s<s>`.
    const fn s_or_exec(s: u32) -> u32 {
        0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
    }
    /// SOPP `s_cbranch_execz` `skip` dwords ahead of the next instruction.
    const fn s_cbranch_execz(skip: u32) -> u32 {
        0xBF80_0000 | 8 << 16 | skip
    }

    /// SOPP `s_barrier`.
    const S_BARRIER: u32 = 0xBF8A_0000;
    /// SOP1 `s_and_saveexec_b64 s[sdst:sdst+1], vcc`.
    const fn s_and_saveexec_vcc64(sdst: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x24 << 8 | VCC_LO
    }
    /// SOP2 `s_or_b64 exec, exec, s[s:s+1]`.
    const fn s_or_exec64(s: u32) -> u32 {
        0x8000_0000 | 0x11 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
    }

    /// The heap handles (`(sampler, nonuniform)`) that translating `body` (a wave64 program
    /// with `wave64`) in a group of `threads` as `emit` does makes, and how many branches it
    /// took wave-wide. `host_wave32`: on a host whose widest wave is 32 lanes.
    fn translated(body: &[u32], threads: u32, wave64: bool, host_wave32: bool) -> (Vec<(bool, bool)>, usize) {
        super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        super::super::WIDENED.set(0);
        let was = lower::TEST_HOST_WAVE32.replace(Some(host_wave32));
        build_cs_with(body, false, [threads, 1, 1], wave64, true);
        lower::TEST_HOST_WAVE32.set(was);
        let handles = super::super::shader::HEAP_HANDLES.with(|h| h.take());
        assert!(!handles.is_empty(), "no heap handle made");
        (handles, super::super::WIDENED.get())
    }

    /// [`translated`] for a wave32 program in a group of 32 threads.
    fn handles_of(body: &[u32]) -> (Vec<(bool, bool)>, usize) {
        translated(body, 32, false, false)
    }

    fn all_uniform(handles: &[(bool, bool)]) -> bool {
        handles.iter().all(|&(_, nonuniform)| !nonuniform)
    }

    fn all_non_uniform(handles: &[(bool, bool)]) -> bool {
        handles.iter().all(|&(_, nonuniform)| nonuniform)
    }

    /// A descriptor loaded again in a region that lanes skip on their own (`s_and_saveexec`
    /// of a per-lane compare, `s_cbranch_execz`), used after the join: a phi of two edges,
    /// the skip's and the region's.
    fn per_lane_skip() -> Vec<u32> {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec(20));
        body
    }

    /// [`per_lane_skip`] in wave64 form (`s_and_saveexec_b64`, `s_or_b64 exec`).
    fn per_lane_skip64() -> Vec<u32> {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc64(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec64(20));
        body
    }

    /// [`per_lane_skip`]: the descriptor phi joins the skip's edge and the region's. On the
    /// console the region's scalar load runs once for the wave; the lowering asks for the skip
    /// to be the wave's, the retry takes that one branch wave-wide, and the joined descriptor
    /// is the wave's one, a uniform handle.
    #[test]
    fn a_descriptor_joined_from_two_edges_after_a_per_lane_skip_takes_the_skip_wave_wide() {
        let (handles, widened) = handles_of(&per_lane_skip());
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// Per-lane skips one inside the other, each loading the descriptor: both taken
    /// wave-wide, uniform.
    #[test]
    fn a_descriptor_joined_after_nested_per_lane_skips_takes_both_wave_wide() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(8)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([v_cmp_eq_v0(1), s_and_saveexec_vcc(21), s_cbranch_execz(2)]);
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([s_or_exec(21), s_or_exec(20)]);
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 2, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave32 program on a wave32 host in a group of one wave: the console wave is the
    /// host's, the skip is taken wave-wide.
    #[test]
    fn a_wave32_join_on_a_wave32_host_takes_the_skip_wave_wide() {
        let (handles, widened) = translated(&per_lane_skip(), 32, false, true);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave64 program on a host of 64-lane waves in a group of one wave: the console wave is
    /// the host's, the skip is taken wave-wide.
    #[test]
    fn a_wave64_join_on_a_wave64_host_takes_the_skip_wave_wide() {
        let (handles, widened) = translated(&per_lane_skip64(), 64, true, false);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// The same joins in groups of several console waves (four of 32 lanes, on either host;
    /// two of 64 on a wave64 host): each wave would take the skip on its own, so it is not
    /// taken wave-wide. Each lane keeps its own descriptor (non-uniform), nothing is asked of
    /// the retry, and the program is still translated.
    #[test]
    fn a_join_in_a_group_of_several_waves_falls_back_to_non_uniform() {
        for (body, threads, wave64, host_wave32) in [
            (per_lane_skip(), 128, false, true),
            (per_lane_skip(), 128, false, false),
            (per_lane_skip64(), 128, true, false),
        ] {
            let (handles, widened) = translated(&body, threads, wave64, host_wave32);
            let case = format!("{threads} threads, wave64 {wave64}, wave32 host {host_wave32}");
            assert_eq!(widened, 0, "{case}: {handles:?}");
            assert!(all_non_uniform(&handles), "{case}: {handles:?}");
        }
    }

    /// [`per_lane_skip`] with a group barrier (`s_barrier`) in the skipped region, in a group of
    /// four waves: taking the skip wave-wide would leave the barrier to the waves with a lane
    /// in the region, and the group would wait for the others forever. Not widened: each
    /// lane's own descriptor, non-uniform, and still a translation.
    #[test]
    fn a_join_after_a_skip_holding_a_group_barrier_in_several_waves_falls_back_to_non_uniform() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(3)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([S_BARRIER, s_or_exec(20)]);
        for host_wave32 in [true, false] {
            let (handles, widened) = translated(&body, 128, false, host_wave32);
            assert_eq!(widened, 0, "wave32 host {host_wave32}: {handles:?}");
            assert!(all_non_uniform(&handles), "wave32 host {host_wave32}: {handles:?}");
        }
    }

    /// A panic inside [`lower::with_split_joins`] (caught, as a compile worker does) leaves the
    /// setting it found: the next program on the thread is widened again, and inside an outer
    /// `with_split_joins` it stays per-lane.
    #[test]
    fn a_panic_inside_with_split_joins_restores_the_setting_before() {
        let caught = std::panic::catch_unwind(|| lower::with_split_joins(|| panic!("a lowering that panics")));
        assert!(caught.is_err());
        let (handles, widened) = handles_of(&per_lane_skip());
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
        lower::with_split_joins(|| {
            let caught = std::panic::catch_unwind(|| lower::with_split_joins(|| panic!("a lowering that panics")));
            assert!(caught.is_err());
            let (handles, widened) = handles_of(&per_lane_skip());
            assert_eq!(widened, 0, "{handles:?}");
            assert!(all_non_uniform(&handles), "{handles:?}");
        });
    }

    /// A console mesh program of one wave of 32 lanes with a raw buffer view in its table (user
    /// data 0, so `s8` after the 8 system SGPRs: [`HwStage::user_sgpr`]): `s[12:15]` holds the
    /// view's descriptor, the lane's number is in `v0`, then `body` runs and every lane stores
    /// `v0` through `s[12:15]`. It exports nothing. Translated as `emit` does, and validated
    /// where `dxil.dll` is. The heap handles it made.
    fn mesh_handles_of(body: &[u32]) -> Vec<(bool, bool)> {
        let handles = mesh_body_translated(body).1;
        assert!(!handles.is_empty(), "no heap handle made");
        handles
    }

    /// [`mesh_handles_of`]'s program, translated, and the heap handles it made (#3458's helper; ours is [`mesh_translated`]).
    fn mesh_body_translated(body: &[u32]) -> (HostShader, Vec<(bool, bool)>) {
        let mut words = vec![s_mov_b32(9, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(12, 8));
        // v_mbcnt_lo_u32_b32 v0, -1, 0
        words.extend([0xD765_0000, 193 | 128 << 9]);
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 12, 0));
        words.push(S_ENDPGM);
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: Vec::new(),
                clip_cntl: 0,
                threads: 32,
                max_vertices: 3,
                max_primitives: 1,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        super::super::WIDENED.set(0);
        let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        assert_eq!(shader.stage, HwStage::Ms);
        assert_eq!(super::super::WIDENED.get(), 0, "a mesh program is not widened");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let handles = super::super::shader::HEAP_HANDLES.with(|h| h.take());
        (shader, handles)
    }

    /// The console mesh program of [`mesh_handles_of`] in a group of `threads` lanes with
    /// `lds_bytes` of shared memory, `body` before the store, translated with
    /// `LARP_MESH_LOOP` as `form` (`None`: no override, as a launch with it unset).
    fn mesh_with(body: &[u32], threads: u32, lds_bytes: u32, form: Option<u8>) -> HostShader {
        mesh_translated(&mesh_native(body, threads, lds_bytes), form).expect("emit")
    }

    /// [`mesh_with`]'s console program, untranslated.
    fn mesh_native(body: &[u32], threads: u32, lds_bytes: u32) -> NativeProgram {
        let mut words = vec![s_mov_b32(9, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(12, 8));
        words.extend([0xD765_0000, 193 | 128 << 9]);
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 12, 0));
        words.push(S_ENDPGM);
        NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: Vec::new(),
                clip_cntl: 0,
                threads,
                max_vertices: 3,
                max_primitives: 1,
                topology: 2,
                lds_bytes,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    /// `native` translated with `LARP_MESH_LOOP` as `form` (`None`: no override).
    fn mesh_translated(native: &NativeProgram, form: Option<u8>) -> Result<HostShader, String> {
        mesh_translated_in(native, form, Vec::new())
    }

    /// [`mesh_translated`] in a container of the parts `parts`.
    fn mesh_translated_in(native: &NativeProgram, form: Option<u8>, parts: Vec<crate::dxbc::Part<'_>>) -> Result<HostShader, String> {
        let _o = form.map(super::super::xcost::MeshOverride::set);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, native).expect("io::raise");
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts, raw: &[] };
        super::super::emit(&c, native, &p, &st, &io, &res).map_err(|e| e.to_string())
    }

    /// An output signature (`OSG1`) of the position alone: `SV_Position`, 4 floats, register 0.
    fn position_signature() -> Vec<u8> {
        let mut p = Vec::new();
        // count, first element; stream, name, index, system value (position), float, register
        for w in [1u32, 8, 0, 40, 0, 1, 3, 0] {
            p.extend(w.to_le_bytes());
        }
        // mask, written mask, padding; minimum precision none
        p.extend([0x0F, 0x00, 0, 0, 0, 0, 0, 0]);
        p.extend(b"SV_Position\0");
        p
    }

    /// LARP-CACHE-KEY-1 (a): `LARP_MESH_LOOP`'s admission (`xcost::mesh_loop_may_change`,
    /// the test the lowering makes) against the translator: every mesh program it says the
    /// switch cannot change translates to the same bytes off and on, over group sizes on
    /// both sides of the test; and it says "can change" of the one that does change (a
    /// positive control: the comparison sees a difference where there is one).
    #[test]
    fn cache_key_mesh_loop_admission_holds_for_every_group_size() {
        use super::super::xcost::{MESH_LOOP, MESH_OFF, mesh_loop_may_change};
        let (mut left_out, mut changed, mut untranslated) = (0, 0, 0);
        for threads in [1, 16, 31, 32, 33, 48, 63, 64, 96, 100, 128] {
            let native = mesh_native(&[], threads, 0);
            let off = mesh_translated(&native, Some(MESH_OFF));
            let on = mesh_translated(&native, Some(MESH_LOOP));
            if off.is_err() && on.is_err() {
                untranslated += 1;
                continue;
            }
            if !mesh_loop_may_change(&native) {
                assert_eq!(off, on, "{threads} lanes: the admission leaves it out of the key, but the switch changed it");
                left_out += 1;
            } else if off != on {
                changed += 1;
            }
        }
        eprintln!("cache key mesh admission: {left_out} group sizes left out of the key, all the same off and on; {changed} admitted and changed; {untranslated} not translated either way");
        assert!(left_out >= 2, "too few group sizes left out: the negative side is not exercised");
        assert!(changed >= 2, "no admitted program changed: the comparison was never shown to see a difference");
        // A compute program is never a candidate.
        let cs = NativeProgram { stage: HwStage::Cs, io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [128, 1, 1] }), ..mesh_native(&[], 128, 0) };
        assert!(!mesh_loop_may_change(&cs), "a compute program admitted to LARP_MESH_LOOP");
    }

    /// LARP-CACHE-KEY-1 (b), must fail: a planted admission that leaves `LARP_MESH_LOOP` out
    /// of the key of a program it changes (a group of four waves) is caught by the same
    /// comparison (a), and the true admission keeps it in.
    #[test]
    fn cache_key_planted_admission_is_caught() {
        use super::super::xcost::{MESH_LOOP, MESH_OFF, mesh_loop_may_change};
        let native = mesh_native(&[], 128, 0);
        let planted = |_: &NativeProgram| false;
        let violations = |admits: &dyn Fn(&NativeProgram) -> bool| -> usize {
            let off = mesh_translated(&native, Some(MESH_OFF)).expect("off");
            let on = mesh_translated(&native, Some(MESH_LOOP)).expect("on");
            usize::from(!admits(&native) && off != on)
        };
        assert_eq!(violations(&planted), 1, "the planted admission was not caught");
        assert_eq!(violations(&mesh_loop_may_change), 0, "the true admission left a changed program out of the key");
    }

    /// The group width a container declares (`PSV0` runtime info, version 2 on).
    fn mesh_threads(dxil: &[u8]) -> u32 {
        let c = crate::dxbc::Container::parse(dxil).expect("container");
        let psv = c.part(crate::dxbc::FourCC::PSV0).expect("PSV0").data;
        assert!(crate::dxbc::u32_at(psv, 0).expect("size") >= 48, "no thread count in PSV0");
        crate::dxbc::u32_at(psv, 4 + 36).expect("threads")
    }

    /// `LARP_MESH_LOOP` unset and `0` give the same bytes (off is the old translation); on,
    /// a group of four waves becomes one wave that loops: it declares 32 threads, reads the
    /// flat index once, has the pass counter, and validates. A group of one wave is left
    /// as it was (the positive and the negative control of the site).
    #[test]
    fn mesh_loop_off_is_byte_identical_and_on_loops_four_waves() {
        let plain = mesh_with(&[], 128, 0, None);
        let off = mesh_with(&[], 128, 0, Some(super::super::xcost::MESH_OFF));
        assert_eq!(plain.dxil, off.dxil, "LARP_MESH_LOOP=0 changed the translation");
        let (looped_before, _) = super::super::xcost::mesh_counts();
        let on = mesh_with(&[], 128, 0, Some(super::super::xcost::MESH_LOOP));
        let (looped_after, _) = super::super::xcost::mesh_counts();
        assert!(looped_after > looped_before, "the loop was not made (site not reached)");
        assert_ne!(on.dxil, off.dxil, "LARP_MESH_LOOP=1 did not change a group of four waves");
        let (t_off, t_on) = (mesh_threads(&off.dxil), mesh_threads(&on.dxil));
        eprintln!("declared threads: off {t_off}, on {t_on}; DXIL bytes off {}, on {}", off.dxil.len(), on.dxil.len());
        assert_eq!(t_off, 128, "off does not declare 128 threads");
        assert_eq!(t_on, 32, "on does not declare 32 threads");
        let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) else {
            panic!("no DXIL validator: the looped form is not checked");
        };
        for (name, s) in [("off", &off), ("on", &on)] {
            let mut copy = s.dxil.clone();
            v.validate(&mut copy).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
        let one_wave = mesh_with(&[], 32, 0, Some(super::super::xcost::MESH_OFF));
        let one_wave_on = mesh_with(&[], 32, 0, Some(super::super::xcost::MESH_LOOP));
        assert_eq!(one_wave.dxil, one_wave_on.dxil, "a group of one wave was changed");
    }

    /// `LARP_MESH_LOOP_SKIP` (DRAW-TIME-1): unset it changes nothing; a program it names is
    /// the program with the loop off, byte for byte, and is counted; one it does not name is
    /// the looped program, byte for byte. A stage, an item that is no hash or an off word
    /// names nothing; and it never makes a loop where `LARP_MESH_LOOP` is off.
    #[test]
    fn mesh_loop_skip_keeps_the_named_programs_whole_and_no_other() {
        use super::super::xcost::{MESH_LOOP, MESH_OFF, mesh_loop_skipped, with_mesh_loop_skip};
        // The fixture is emitted as the program of an empty container ([`mesh_translated`]).
        let empty = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        let full = format!("{:016x}", super::super::by_hash::hash(&empty));
        let short = &full[..8];
        let made = |skip: Option<&str>, form: u8| with_mesh_loop_skip(skip, || mesh_with(&[], 128, 0, Some(form)).dxil);
        let (whole, looped) = (made(None, MESH_OFF), made(None, MESH_LOOP));
        assert!(whole != looped, "the fixture is not looped: nothing to skip");
        let before = mesh_loop_skipped();
        for list in [short.to_owned(), full.clone(), format!("fd08d25a,{}", short.to_uppercase()), format!("18bb {}", &full[..4])] {
            assert!(made(Some(&list), MESH_LOOP) == whole, "{list}: a named program was looped");
        }
        assert!(mesh_loop_skipped() >= before + 4, "the programs kept whole are not counted");
        for list in ["fd08d25a".to_owned(), String::new(), "0".into(), "off".into(), "mesh".into(), format!("{short},mesh"), format!("{short},carbody"), full[..3].into()] {
            assert!(made(Some(&list), MESH_LOOP) == looped, "must fail: {list:?} names no program here");
        }
        assert!(made(Some(short), MESH_OFF) == whole, "the list changed a program that is not looped");
    }

    /// `LARP_MESH_LOOP_READS` (DRAW-TIME-1): off, the looped program is byte for byte the
    /// loop's. On, a looped program whose descriptor reads are the same in every pass has
    /// them made before the loop (other bytes, counted, the validator passes), and the
    /// planted form is another module again. Left byte for byte as it was: a program that
    /// writes to memory inside the loop, and a program that is not looped.
    #[test]
    fn mesh_loop_reads_off_is_byte_identical_and_on_moves_the_unchanging_reads() {
        use super::super::xcost::{LAST_READS, MESH_LOOP, MESH_OFF, TAP, with_mesh_loop_reads};
        let made = |on: bool, plant: bool, form: u8| with_mesh_loop_reads(on, plant, || mesh_with(&[], 128, 0, Some(form)).dxil);
        let looped = mesh_with(&[], 128, 0, Some(MESH_LOOP)).dxil;
        assert!(made(false, false, MESH_LOOP) == looped, "LARP_MESH_LOOP_READS=0 changed the translation");
        let _ = LAST_READS.take();
        assert!(made(true, false, MESH_LOOP) == looped, "must fail: the fixture stores to a buffer in the loop");
        assert_eq!(LAST_READS.take(), Some(0), "the step was not reached");
        assert!(made(true, false, MESH_OFF) == made(false, false, MESH_OFF), "a program that is not looped was changed");
        assert_eq!(LAST_READS.take(), None, "the step ran on a program that is not looped");
        // With the fixture's own store let through, as the check's record of the outputs is.
        let tap = TAP.replace(Some(900));
        let off = made(false, false, MESH_LOOP);
        let on = made(true, false, MESH_LOOP);
        let moved = LAST_READS.take();
        let planted = made(true, true, MESH_LOOP);
        TAP.set(tap);
        assert!(moved.is_some_and(|n| n > 0), "no read moved: {moved:?}");
        assert!(on != off, "nothing changed");
        assert!(planted != on, "nothing planted");
        let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) else {
            panic!("no DXIL validator: the form is not checked");
        };
        for (name, s) in [("on", &on), ("planted", &planted)] {
            let mut copy = s.clone();
            v.validate(&mut copy).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }

    const S_SENDMSG_ALLOC: u32 = 0xBF90_0009;
    /// SOP1 `s_mov_b32 m0, <literal>` (the literal follows).
    const S_MOV_M0_LITERAL: u32 = 0xBE80_0000 | 124 << 16 | 0x03 << 8 | 255;

    /// AUTOREWRITE-2: the translator's test tap (`Lower::tap`: each mesh output into the
    /// harness's record of 64 dwords a thread) stores one dword a value, with `LARP_MESH_LOOP`
    /// off and on. It gave the value four times (mask 1), and the software device writes every
    /// value given: a record's last dword (a primitive's corner) wrote the next record's x, y
    /// and z, which the loop's pass order let land after them, so every harness check read
    /// vertex 32 wrong with the switch on (the translation was right: tools/same/tap.py's
    /// reading). Here every raw store of the translation, the tap's and the program's own, is
    /// held to it: a value the mask leaves out is undef. (The validator refuses the old form too,
    /// "uav store write mask must match store value mask": the harness ran it unvalidated.)
    #[test]
    fn the_test_tap_stores_one_dword_a_value_with_the_mesh_loop_off_and_on() {
        use super::super::xcost::{MESH_LOOP, MESH_OFF, TAP};
        const SLOT: u32 = 900;
        // a primitive (exp prim v1), then the position (exp pos0 v1, v1, v1, v1 done)
        let body = [S_MOV_M0_LITERAL, 128 | 128 << 12, S_SENDMSG_ALLOC, 0xF800_0141, 0x0000_0001, 0xF800_08CF, 0x0101_0101];
        let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) else {
            panic!("no DXIL validator: the form is not checked");
        };
        let mut forms = Vec::new();
        for form in [MESH_OFF, MESH_LOOP] {
            let was = TAP.replace(Some(SLOT));
            let sig = position_signature();
            let parts = vec![crate::dxbc::Part { fourcc: crate::dxbc::FourCC::OSG1, offset: 0, data: &sig }];
            let made = mesh_translated_in(&mesh_native(&body, 128, 0), Some(form), parts);
            TAP.set(was);
            // (validated, which signs it: dxc reads it then)
            let mut dxil = made.expect("translated").dxil;
            v.validate(&mut dxil).unwrap_or_else(|e| panic!("form {form}: {e}"));
            let text = super::super::xcost_tests::disassemble(&dxil);
            // the tap's handles: made from its heap slot, and their annotations
            let mut tap = std::collections::BTreeSet::new();
            for line in text.lines() {
                let Some((name, call)) = line.trim().split_once(" = call ") else { continue };
                let from_slot = call.contains("@dx.op.createHandleFromHeap(i32 218, i32 900,");
                let annotated = call.contains("@dx.op.annotateHandle(") && tap.iter().any(|h: &String| call.contains(&format!("%dx.types.Handle {h},")));
                if from_slot || annotated {
                    tap.insert(name.to_owned());
                }
            }
            let (mut stores, mut tapped) = (0, 0);
            for line in text.lines().filter(|l| l.contains("call void @dx.op.rawBufferStore.")) {
                let args = line.split_once("rawBufferStore.").and_then(|(_, r)| r.split_once('(')).and_then(|(_, r)| r.split_once(')')).map_or("", |(a, _)| a);
                let a: Vec<&str> = args.split(", ").collect();
                // (the operation, handle, offset, element offset, four values, mask, alignment)
                assert_eq!(a.len(), 10, "a raw store of ten operands: {line}");
                let mask: u8 = a[8].trim_start_matches("i8 ").parse().unwrap_or_else(|_| panic!("the mask: {line}"));
                for (k, v) in a[4..8].iter().enumerate() {
                    if mask >> k & 1 == 0 {
                        assert!(v.ends_with(" undef"), "form {form}: value {k} of a raw store is outside its mask {mask} but given ({v}): the device writes it: {line}");
                    }
                }
                stores += 1;
                if tap.iter().any(|h| a[1].ends_with(&format!(" {h}"))) {
                    assert_eq!(mask, 1, "form {form}: a tap store of one dword: {line}");
                    tapped += 1;
                }
            }
            // (the position's four dwords, the primitive's number and its three corners)
            assert!(tapped >= 8, "form {form}: {tapped} tap stores of {stores}: the tap was not reached");
            forms.push(text);
        }
        assert_ne!(forms[0], forms[1], "LARP_MESH_LOOP made no other program: the loop is not held to it");
    }

    /// `LARP_MESH_PASSES` (TRANSLATOR-GAPS): off, the looped program is byte for byte the
    /// loop's; on, a program that asks for its counts gets the early end (a wave reduction
    /// more, another module, the validator passes) and the planted form is another module
    /// again. Left as it was, and said why: a program with a write that is no output (the
    /// fixture's own store, unless let through), a program that asks for nothing, and a
    /// program that is not looped.
    #[test]
    fn mesh_passes_off_is_byte_identical_and_on_ends_the_loop_at_the_counts() {
        use super::super::ports::{LAST_MESH_PASSES, TEST_MESH_PASSES_STORES, mesh_passes_counts, with_mesh_passes};
        use super::super::xcost::{MESH_LOOP, MESH_OFF};
        // 40 vertices and 70 primitives asked for: three passes of the four.
        let body = [S_MOV_M0_LITERAL, 40 | 70 << 12, S_SENDMSG_ALLOC];
        let looped = mesh_with(&body, 128, 0, Some(MESH_LOOP));
        let off = with_mesh_passes(false, false, || mesh_with(&body, 128, 0, Some(MESH_LOOP)));
        assert_eq!(looped.dxil, off.dxil, "LARP_MESH_PASSES=0 changed the translation");
        let last = || LAST_MESH_PASSES.take();
        let _ = last();
        let left = with_mesh_passes(true, false, || mesh_with(&body, 128, 0, Some(MESH_LOOP)));
        assert_eq!(last(), Some(Err("a write that is not a stage output")), "must fail: the fixture stores to a buffer");
        assert_eq!(left.dxil, off.dxil, "a program with a write that is no output was changed");
        let stores = TEST_MESH_PASSES_STORES.replace(1);
        let made_before = mesh_passes_counts().0;
        let on = with_mesh_passes(true, false, || mesh_with(&body, 128, 0, Some(MESH_LOOP)));
        let on_form = last();
        let planted = with_mesh_passes(true, true, || mesh_with(&body, 128, 0, Some(MESH_LOOP)));
        let none = with_mesh_passes(true, false, || mesh_with(&[], 128, 0, Some(MESH_LOOP)));
        let none_form = last();
        let unlooped = with_mesh_passes(true, false, || mesh_with(&body, 128, 0, Some(MESH_OFF)));
        let unlooped_form = last();
        TEST_MESH_PASSES_STORES.set(stores);
        assert_eq!(on_form, Some(Ok(())), "the early end was not made");
        assert!(mesh_passes_counts().0 > made_before, "the early end was not counted");
        assert_ne!(on.dxil, off.dxil, "LARP_MESH_PASSES=1 left a looped program that asks for its counts");
        assert_ne!(planted.dxil, on.dxil, "nothing planted");
        assert_eq!(mesh_threads(&on.dxil), 32);
        assert_eq!(none_form, Some(Err("no allocation request")), "must fail: nothing asked for");
        assert_eq!(none.dxil, mesh_with(&[], 128, 0, Some(MESH_LOOP)).dxil, "a program that asks for nothing was changed");
        assert_eq!(unlooped_form, None, "the step ran on a program that is not looped");
        assert_eq!(unlooped.dxil, mesh_with(&body, 128, 0, Some(MESH_OFF)).dxil, "a program that is not looped was changed");
        let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) else {
            panic!("no DXIL validator: the early end is not checked");
        };
        for (name, s) in [("on", &on), ("planted", &planted)] {
            let mut copy = s.dxil.clone();
            v.validate(&mut copy).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }

    /// A group whose waves meet at a barrier over shared memory is left as it was (a pass
    /// would run ahead of the others' writes): the must-fail case of the refusal.
    #[test]
    fn mesh_loop_leaves_a_group_with_a_barrier_over_shared_memory() {
        let body = [S_BARRIER];
        let off = mesh_with(&body, 128, 256, Some(super::super::xcost::MESH_OFF));
        assert_eq!(mesh_threads(&off.dxil), 128);
        let (_, left_before) = super::super::xcost::mesh_counts();
        let on = mesh_with(&body, 128, 256, Some(super::super::xcost::MESH_LOOP));
        let (_, left_after) = super::super::xcost::mesh_counts();
        assert_eq!(on.dxil, off.dxil, "a group with a barrier was looped");
        assert!(left_after > left_before, "the refusal was not counted");
        let why = super::super::xcost::LAST_MESH.get();
        assert_eq!(why, Some(Err("a thread id other than the flat index, or a barrier")), "left for another reason");
    }

    /// [`per_lane_skip`] in a mesh program (the descriptor `s[12:15]`, loaded again in the
    /// region from the table at `s[8:9]`): only compute programs take a skip wave-wide, so each
    /// lane keeps its own descriptor (non-uniform) and the mesh program still translates.
    #[test]
    fn a_descriptor_joined_after_a_per_lane_skip_in_a_mesh_program_is_non_uniform() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(12, 8));
        body.push(s_or_exec(20));
        let handles = mesh_handles_of(&body);
        assert!(all_non_uniform(&handles), "{handles:?}");
    }

    /// The control for [`a_descriptor_joined_after_a_per_lane_skip_in_a_mesh_program_is_non_uniform`]:
    /// the same mesh program without the skip makes a uniform handle.
    #[test]
    fn a_descriptor_loaded_once_in_a_mesh_program_is_uniform() {
        let handles = mesh_handles_of(&[]);
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// SMEM `op s[dst..], s[base:base+1], offset` with SGPR `soffset` (125: none).
    const fn smem(op: u8, dst: u8, base: u8, offset: u32, soffset: u8) -> [u32; 2] {
        [0x3D << 26 | (op as u32) << 18 | (dst as u32) << 6 | (base as u32 >> 1), (soffset as u32) << 25 | (offset & 0x1F_FFFF)]
    }
    const S_LOAD_DWORDX4: u8 = 0x02;
    const S_BUFFER_LOAD_DWORD: u8 = 0x08;
    const S_BUFFER_LOAD_DWORDX4: u8 = 0x0A;
    const NO_SOFFSET: u8 = 125;

    /// [`build_cs_full`] (through `emit`) with a constant view at entry 1 of the table: the
    /// translation and how many heap handles it made (the stored-to view's is one).
    /// With `LARP_ROOT_VIEWS` on ([`lower::root_views`], PERF-PORT-1: off by default; the
    /// tests of PR #3458 assume it), unless a test set it itself.
    fn constants_cs(body: &[u32]) -> (HostShader, usize) {
        let on = lower::TEST_ROOT_VIEWS.get().unwrap_or(true);
        let shader = lower::with_root_views(on, || {
            build_cs_full(body, false, [1, 1, 1], false, true, Some((8, ResourceType::Cbv)), |_| {})
        });
        (shader, super::super::shader::HEAP_HANDLES.with(|h| h.take()).len())
    }

    /// PERF-PORT-1, `LARP_ROOT_VIEWS` off (the default): no view is read through a root view of
    /// its own, and each program's DXIL is byte for byte the translation through the lists (the
    /// form every translation had before PR #3458), for views read at fixed offsets, computed
    /// ones, as buffers and picked; `LARP_DIRECT_CBV` / `LARP_DIRECT_BUFFERS` alone change
    /// nothing. On, the fixed-offset one differs (so the comparison can fail).
    #[test]
    fn root_views_off_translate_byte_for_byte_as_the_lists() {
        let fixed = [&smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET)[..], &smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET), &[vop1(0x001, 0, sgpr(17))]].concat();
        let computed = [&smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET)[..], &smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 0, 0), &[vop1(0x001, 0, sgpr(17))]].concat();
        let as_buffer = [&smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET)[..], &smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET), &mubuf(0x0C, 0, 0, 12, false, 0)].concat();
        for (what, body) in [("fixed", &fixed), ("computed", &computed), ("as a buffer", &as_buffer)] {
            for (cbv, buffers) in [(false, false), (true, false), (false, true), (true, true)] {
                let prev = (lower::TEST_DIRECT_CBV.replace(Some(cbv)), lower::TEST_DIRECT_BUFFERS.replace(Some(buffers)));
                let (off, off_handles) = lower::with_root_views(false, || constants_cs(body));
                let (lists, lists_handles) = lower::with_root_views(false, || lower::with_lists(|| constants_cs(body)));
                lower::TEST_DIRECT_CBV.set(prev.0);
                lower::TEST_DIRECT_BUFFERS.set(prev.1);
                assert!(off.direct_constants.is_empty(), "{what} cbv={cbv} buffers={buffers}: {:?}", off.direct_constants);
                assert!(!off.root_srvs.iter().chain(&off.root_cbvs).any(|&s| super::super::is_direct_constant_slot(s)), "{what}");
                assert_eq!(off.dxil, lists.dxil, "{what} cbv={cbv} buffers={buffers}: switch off is not the lists' translation");
                assert_eq!((off.root_srvs.clone(), off.root_cbvs.clone(), off_handles), (lists.root_srvs.clone(), lists.root_cbvs.clone(), lists_handles), "{what}");
            }
        }
        let (on, _) = lower::with_root_views(true, || constants_cs(&fixed));
        let (off, _) = lower::with_root_views(false, || constants_cs(&fixed));
        assert_ne!(on.dxil, off.dxil, "root views on must change the fixed-offset program (else the check above proves nothing)");
    }

    /// PERF-PORT-1 must-fail: the program reading entry 1's bytes 16..32 through its root view
    /// (a root SRV, and with `LARP_DIRECT_CBV` a root CBV) on the card and WARP stores the
    /// dword at byte 20 of where the view is bound; bound one aligned step off (a planted wrong
    /// root-view offset) it stores another, which the check reports.
    #[test]
    fn a_root_view_reads_its_place_and_a_planted_wrong_offset_is_caught() {
        let body = [&smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET)[..], &smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET), &[vop1(0x001, 0, sgpr(17))]].concat();
        // Word k of the bytes is 0x5eed_0000 + k.
        let bytes: Vec<u8> = (0..4096u32).flat_map(|k| (0x5eed_0000 + k).to_le_bytes()).collect();
        let place = 1024u64; // on 256 bytes, as D3D12 wants of a root CBV
        let want = 0x5eed_0000 + (place as u32 + 20) / 4;
        for (form, cbv, buffer) in [
            ("root SRV", false, false), ("root CBV", true, false),
            ("buffer SRV", false, true), ("buffer CBV", true, true),
        ] {
            let prev = lower::TEST_DIRECT_CBV.replace(Some(cbv));
            let old = lower::TEST_DIRECT_BUFFERS.replace(Some(buffer));
            let shader = lower::with_root_views(true, || {
                let ty = if buffer { ResourceType::Srv } else { ResourceType::Cbv };
                build_cs_full(&body, false, [1, 1, 1], false, true, Some((8, ty)), |_| {})
            });
            lower::TEST_DIRECT_BUFFERS.set(old);
            lower::TEST_DIRECT_CBV.set(prev);
            assert_eq!(shader.direct_constants.len(), 1, "{form}");
            let slots = if cbv { &shader.root_cbvs } else { &shader.root_srvs };
            assert!(slots.contains(&super::super::SLOT_DIRECT_BASE), "{form}: {slots:?}");
            let mut caught = 0;
            // Misaligned CBV addresses can round down to the original address.
            let step = if cbv { 256 } else { 16 };
            for (at, planted) in [(place, false), (place + step, true)] {
                DIRECT_DATA.with(|d| *d.borrow_mut() = Some((bytes.clone(), at)));
                let mut got = Vec::new();
                run_cases(&shader, &[[0; 4]], |label, _, v| got.push((label.to_owned(), v)));
                DIRECT_DATA.with(|d| *d.borrow_mut() = None);
                for (label, v) in got {
                    if planted {
                        assert_eq!(v, want + step as u32 / 4, "{form} {label}: wrong shifted dword");
                        assert_ne!(v, want, "{form} {label}: a view bound one aligned step off read the right dword");
                        caught += 1;
                        eprintln!("planted wrong root-view offset CAUGHT ({form}, {label}): {v:#x} != {want:#x}");
                    } else {
                        assert_eq!(v, want, "{form} {label}: the root view read {v:#x}, not the dword at its byte 20");
                    }
                }
            }
            assert!(caught > 0, "{form}: the planted case never ran");
        }
    }

    /// ROOT-VIEWS-50 (`LARP_DIRECT_CBV_SHIFT`): a direct view read through a root CBV (a constant
    /// view's, and a buffer view's with `LARP_DIRECT_BUFFERS`) placed at each of the 16 rows of a
    /// 256-byte step is bound on the 256 bytes below it and told the rows between: the program
    /// stores the dword at byte 20 of its place, on the card and WARP, for every row. Must fail:
    /// told 0 rows (the planted shift, which is what the RTX 5080 reads of a root CBV bound off
    /// 256 without the switch) it stores the dword at byte 20 of the 256 bytes below, caught at
    /// each of the 15 places off 256. Off: byte for byte the translation without the switch.
    #[test]
    fn a_shifted_root_cbv_reads_its_place_at_every_row_and_a_planted_zero_shift_is_caught() {
        let body = [&smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET)[..], &smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET), &[vop1(0x001, 0, sgpr(17))]].concat();
        let bytes: Vec<u8> = (0..4096u32).flat_map(|k| (0x5eed_0000 + k).to_le_bytes()).collect();
        for (form, buffer) in [("constant view", false), ("buffer view", true)] {
            let ty = if buffer { ResourceType::Srv } else { ResourceType::Cbv };
            let build = |shift: Option<bool>| {
                let p = (
                    lower::TEST_DIRECT_CBV.replace(Some(true)),
                    lower::TEST_DIRECT_BUFFERS.replace(Some(buffer)),
                    lower::TEST_DIRECT_CBV_SHIFT.replace(shift),
                );
                let s = lower::with_root_views(true, || build_cs_full(&body, false, [1, 1, 1], false, true, Some((8, ty)), |_| {}));
                lower::TEST_DIRECT_CBV.set(p.0);
                lower::TEST_DIRECT_BUFFERS.set(p.1);
                lower::TEST_DIRECT_CBV_SHIFT.set(p.2);
                s
            };
            let (shader, off, unset) = (build(Some(true)), build(Some(false)), build(None));
            // Off: as without the switch (the variable is unset in tests), and the switch reaches it.
            assert_eq!(off.dxil, unset.dxil, "{form}: LARP_DIRECT_CBV_SHIFT off is not the translation without it");
            assert_eq!(off.user_data, unset.user_data, "{form}");
            assert_ne!(shader.dxil, off.dxil, "{form}: the switch must change the program (else nothing below is proven)");
            assert!(shader.root_cbvs.contains(&super::super::SLOT_DIRECT_BASE), "{form}: {:?}", shader.root_cbvs);
            assert!(
                shader.user_data.iter().any(|u| u.root == RootType::Other(crate::emit::USER_DIRECT_SHIFT) && u.slot == super::super::SLOT_DIRECT_BASE),
                "{form}: no rows dword asked: {:?}",
                shader.user_data
            );
            assert!(!off.user_data.iter().any(|u| u.root == RootType::Other(crate::emit::USER_DIRECT_SHIFT)), "{form}");
            validate_dxil(&shader.dxil, &format!("a shifted root CBV ({form})"));
            let (mut ran, mut caught) = (0, 0);
            for place in (1024u64..1024 + 256).step_by(16) {
                let want = 0x5eed_0000 + (place as u32 + 20) / 4;
                let below = 0x5eed_0000 + ((place & !255) as u32 + 20) / 4;
                for planted in [false, true] {
                    DIRECT_DATA.with(|d| *d.borrow_mut() = Some((bytes.clone(), place)));
                    DIRECT_SHIFT_PLANT.set(planted);
                    let mut got = Vec::new();
                    run_cases(&shader, &[[0; 4]], |label, _, v| got.push((label.to_owned(), v)));
                    DIRECT_SHIFT_PLANT.set(false);
                    DIRECT_DATA.with(|d| *d.borrow_mut() = None);
                    for (label, v) in got {
                        if !planted {
                            assert_eq!(v, want, "{form} {label} at {place}: read {v:#x}, not the dword at its byte 20 ({want:#x})");
                            ran += 1;
                        } else if place % 256 != 0 {
                            assert_eq!(v, below, "{form} {label} at {place}: the planted 0 rows read {v:#x}");
                            assert_ne!(v, want, "{form} {label} at {place}: the planted 0 rows read the right dword");
                            caught += 1;
                        }
                    }
                }
            }
            assert!(ran > 0 && caught > 0, "{form}: ran {ran}, caught {caught}");
            eprintln!("ROOT-VIEWS-50 {form}: shifted root CBV exact at 16 places ({ran} runs); planted 0 rows CAUGHT {caught} times");
        }
    }

    /// The root signature dwords of `s`'s bindings ([`HostShader::root_dwords_bound`]).
    fn root_dwords(s: &HostShader) -> u32 {
        s.root_dwords_bound()
    }

    /// A table's constant view read only at offsets fixed in the code is read through a root
    /// SRV of its own at byte 0: no heap handle (no list word) is made for it.
    #[test]
    fn a_constant_view_read_at_fixed_offsets_is_a_root_srv_of_its_own() {
        use super::super::{DirectConstant, SLOT_DIRECT_BASE};
        // s[12:15] = entry 1's descriptor; s[16:19] = its bytes 16..32; v0 = s17.
        let mut body = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec();
        body.extend(smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET));
        body.push(vop1(0x001, 0, sgpr(17)));
        let (shader, handles) = constants_cs(&body);
        assert_eq!(
            shader.direct_constants,
            [DirectConstant { root_slot: SLOT_DIRECT_BASE, table_param: 1, entry: 1, end: 32 }]
        );
        assert!(shader.root_srvs.contains(&SLOT_DIRECT_BASE), "{:?}", shader.root_srvs);
        assert_eq!(handles, 1, "the stored-to view's heap handle alone");
        // Read through the lists, as a replacement's interface has it.
        let (lists, handles) = lower::with_lists(|| constants_cs(&body));
        assert!(lists.direct_constants.is_empty() && !lists.root_srvs.contains(&SLOT_DIRECT_BASE));
        assert_eq!(handles, 2);
        // The quad mask variant too: its root SRVs must not push a pipeline that fit past 64
        // dwords, and its stage cannot fall back to the lists (`larp-gpu`'s `host::bindings`).
        let (quad, handles) = lower::with_quad_mask(|| constants_cs(&body));
        assert!(quad.direct_constants.is_empty() && !quad.root_srvs.contains(&SLOT_DIRECT_BASE));
        assert_eq!(handles, 2);
    }

    /// `LARP_DIRECT_CBV`: the same view is a root CBV of its own (`b<SLOT_DIRECT_BASE>`), read
    /// by constant rows; the program validates, and the hardware makes its pipeline (a root
    /// signature with that CBV) when there is one.
    #[test]
    fn a_direct_constant_view_is_a_root_cbv_with_direct_cbv() {
        use super::super::{DirectConstant, SLOT_DIRECT_BASE};
        let mut body = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec();
        body.extend(smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET));
        body.push(vop1(0x001, 0, sgpr(17)));
        let (srv, _) = constants_cs(&body);
        let prev = lower::TEST_DIRECT_CBV.replace(Some(true));
        let (cbv, handles) = constants_cs(&body);
        lower::TEST_DIRECT_CBV.set(prev);
        assert_eq!(cbv.direct_constants, [DirectConstant { root_slot: SLOT_DIRECT_BASE, table_param: 1, entry: 1, end: 32 }]);
        assert!(cbv.root_cbvs.contains(&SLOT_DIRECT_BASE), "{:?}", cbv.root_cbvs);
        assert!(!cbv.root_srvs.contains(&SLOT_DIRECT_BASE), "{:?}", cbv.root_srvs);
        assert!(srv.root_srvs.contains(&SLOT_DIRECT_BASE));
        assert_eq!(handles, 1, "the stored-to view's heap handle alone");
        assert_ne!(cbv.dxil, srv.dxil);
        validate_dxil(&cbv.dxil, "a direct constant view as a root CBV");
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(host) = device(false) {
            host.compute_pipeline(&cbv).expect("a pipeline with the direct view's root CBV");
        }
    }

    /// COMPILE-SPEED-1 (`LARP_CACHE_KEY_RV`): a program with a constant view read at fixed
    /// offsets is not free of the root-view switches (its translation differs with them), whatever
    /// they are set to now; one with no view at all is, and translates alike under every setting.
    #[test]
    fn rv_free_follows_the_views_a_program_could_read_directly() {
        let mut body = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec();
        body.extend(smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET));
        body.push(vop1(0x001, 0, sgpr(17)));
        lower::rv_free_begin();
        let (off, _) = constants_cs(&body);
        assert_eq!(lower::rv_free_end(), Some(false), "a constant view the switches would read directly");
        let prev = lower::TEST_DIRECT_CBV.replace(Some(true));
        let (on, _) = constants_cs(&body);
        lower::TEST_DIRECT_CBV.set(prev);
        assert_ne!(off.dxil, on.dxil, "positive control: the switch reaches this program");

        let plain = [vop1(0x001, 0, sgpr(17))];
        lower::rv_free_begin();
        let (off, _) = constants_cs(&plain);
        assert_eq!(lower::rv_free_end(), Some(true), "no view to read directly");
        let prev = (lower::TEST_DIRECT_CBV.replace(Some(true)), lower::TEST_ROOT_VIEWS.replace(Some(true)), lower::TEST_DIRECT_BUFFERS.replace(Some(true)));
        let (on, _) = constants_cs(&plain);
        lower::TEST_DIRECT_CBV.set(prev.0);
        lower::TEST_ROOT_VIEWS.set(prev.1);
        lower::TEST_DIRECT_BUFFERS.set(prev.2);
        assert_eq!(off, on, "a free program translates alike under every setting");
        assert_eq!(lower::rv_free_end(), None, "not asked: nothing said");
    }

    /// `LARP_DIRECT_BUFFERS`: a table's buffer view read only by scalar loads at fixed offsets is
    /// read through a root view of its own as a constant view is (a root CBV with
    /// `LARP_DIRECT_CBV`); without the switch it stays in the lists. Each form validates, and the
    /// hardware makes its pipeline when there is one.
    #[test]
    fn a_buffer_view_read_at_fixed_offsets_is_direct_with_direct_buffers() {
        use super::super::{DirectConstant, SLOT_DIRECT_BASE};
        let mut body = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec();
        body.extend(smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET));
        body.extend(smem(S_BUFFER_LOAD_DWORD, 20, 12, 100, NO_SOFFSET));
        body.push(vop1(0x001, 0, sgpr(17)));
        body.push(vop1(0x001, 1, sgpr(20)));
        let srv_cs = || lower::with_root_views(true, || build_cs_full(&body, false, [1, 1, 1], false, true, Some((8, ResourceType::Srv)), |_| {}));
        let listed = srv_cs();
        let prev = lower::TEST_DIRECT_BUFFERS.replace(Some(true));
        let as_srv = srv_cs();
        let before = lower::TEST_DIRECT_CBV.replace(Some(true));
        let as_cbv = srv_cs();
        lower::TEST_DIRECT_CBV.set(before);
        lower::TEST_DIRECT_BUFFERS.set(prev);
        let direct = [DirectConstant { root_slot: SLOT_DIRECT_BASE, table_param: 1, entry: 1, end: 104 }];
        assert!(listed.direct_constants.is_empty(), "{:?}", listed.direct_constants);
        assert_eq!(as_srv.direct_constants, direct);
        assert!(as_srv.root_srvs.contains(&SLOT_DIRECT_BASE), "{:?}", as_srv.root_srvs);
        assert_eq!(as_cbv.direct_constants, direct);
        assert!(as_cbv.root_cbvs.contains(&SLOT_DIRECT_BASE), "{:?}", as_cbv.root_cbvs);
        for (s, what) in [(&listed, "listed"), (&as_srv, "a root SRV"), (&as_cbv, "a root CBV")] {
            validate_dxil(&s.dxil, &format!("a buffer view read at fixed offsets, {what}"));
        }
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(host) = device(false) {
            host.compute_pipeline(&as_cbv).expect("a pipeline with the buffer view's root CBV");
        }
    }

    /// ROOT-VIEWS-FIX-1, `LARP_DIRECT_BUFFERS_SRV`: with `LARP_DIRECT_CBV` and
    /// `LARP_DIRECT_BUFFERS` on, a buffer view read at fixed offsets is a root SRV of its own (16
    /// bytes' alignment), a constant view still a root CBV; with `LARP_DIRECT_CBV` off the switch
    /// changes nothing (byte for byte). Must fail: without the switch the buffer view is a root
    /// CBV (the 12-12 form whose 256-byte rule copied ~14,400 views a frame), so the two differ.
    #[test]
    fn a_buffer_view_stays_a_root_srv_with_direct_buffers_srv() {
        use super::super::SLOT_DIRECT_BASE;
        let mut body = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec();
        body.extend(smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET));
        body.extend(smem(S_BUFFER_LOAD_DWORD, 20, 12, 100, NO_SOFFSET));
        body.push(vop1(0x001, 0, sgpr(17)));
        body.push(vop1(0x001, 1, sgpr(20)));
        let cs = |ty: ResourceType, cbv: bool, keep_srv: bool| {
            let p = (
                lower::TEST_DIRECT_CBV.replace(Some(cbv)),
                lower::TEST_DIRECT_BUFFERS.replace(Some(true)),
                lower::TEST_DIRECT_BUFFERS_SRV.replace(Some(keep_srv)),
            );
            let s = lower::with_root_views(true, || build_cs_full(&body, false, [1, 1, 1], false, true, Some((8, ty)), |_| {}));
            lower::TEST_DIRECT_CBV.set(p.0);
            lower::TEST_DIRECT_BUFFERS.set(p.1);
            lower::TEST_DIRECT_BUFFERS_SRV.set(p.2);
            s
        };
        let before = cs(ResourceType::Srv, true, false);
        let after = cs(ResourceType::Srv, true, true);
        assert!(before.root_cbvs.contains(&SLOT_DIRECT_BASE), "{:?}", before.root_cbvs);
        assert!(after.root_srvs.contains(&SLOT_DIRECT_BASE), "{:?}", after.root_srvs);
        assert!(!after.root_cbvs.contains(&SLOT_DIRECT_BASE), "{:?}", after.root_cbvs);
        assert_eq!(after.direct_constants, before.direct_constants);
        assert_ne!(before.dxil, after.dxil, "the switch must change the buffer view's root view");
        validate_dxil(&after.dxil, "a buffer view as a root SRV beside root CBVs");
        // Constant views keep their root CBVs.
        let constants = cs(ResourceType::Cbv, true, true);
        assert!(constants.root_cbvs.contains(&SLOT_DIRECT_BASE), "{:?}", constants.root_cbvs);
        assert_eq!(constants.dxil, cs(ResourceType::Cbv, true, false).dxil);
        // `LARP_DIRECT_CBV` off: the switch is idle.
        assert_eq!(cs(ResourceType::Srv, false, true).dxil, cs(ResourceType::Srv, false, false).dxil);
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(host) = device(false) {
            host.compute_pipeline(&after).expect("a pipeline with the buffer view's root SRV");
        }
    }

    /// ROOT-VIEWS-FIX-1, `LARP_DIRECT_SRV_ALIGN=4`'s ground: a root SRV of a direct view (a
    /// constant view's, and a buffer view's with `LARP_DIRECT_BUFFERS_SRV` beside root CBVs)
    /// bound at a dword that is not on 16 bytes reads from that dword: the dword at its byte 20
    /// is the one stored, on the card and WARP. Must fail: a card that took the address down to
    /// 16 bytes (as the RTX 5080 does a root CBV's to 256) reads the dword 1-3 before it, and the
    /// planted expectation (the address taken down) is checked to differ for each place.
    #[test]
    fn a_root_srv_reads_its_place_at_every_dword() {
        let body = [&smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET)[..], &smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET), &[vop1(0x001, 0, sgpr(17))]].concat();
        let bytes: Vec<u8> = (0..4096u32).flat_map(|k| (0x5eed_0000 + k).to_le_bytes()).collect();
        for (form, ty, cbv) in [("constant view root SRV", ResourceType::Cbv, false), ("buffer view root SRV beside CBVs", ResourceType::Srv, true)] {
            let p = (
                lower::TEST_DIRECT_CBV.replace(Some(cbv)),
                lower::TEST_DIRECT_BUFFERS.replace(Some(true)),
                lower::TEST_DIRECT_BUFFERS_SRV.replace(Some(true)),
            );
            let shader = lower::with_root_views(true, || build_cs_full(&body, false, [1, 1, 1], false, true, Some((8, ty)), |_| {}));
            lower::TEST_DIRECT_CBV.set(p.0);
            lower::TEST_DIRECT_BUFFERS.set(p.1);
            lower::TEST_DIRECT_BUFFERS_SRV.set(p.2);
            assert!(shader.root_srvs.contains(&super::super::SLOT_DIRECT_BASE), "{form}: {:?}", shader.root_srvs);
            let mut ran = 0;
            for place in [1024u64 + 4, 1024 + 8, 1024 + 12, 1024 + 16] {
                let want = 0x5eed_0000 + (place as u32 + 20) / 4;
                let rounded = 0x5eed_0000 + ((place & !15) as u32 + 20) / 4;
                assert!(place % 16 == 0 || rounded != want, "the planted expectation must differ");
                DIRECT_DATA.with(|d| *d.borrow_mut() = Some((bytes.clone(), place)));
                let mut got = Vec::new();
                run_cases(&shader, &[[0; 4]], |label, _, v| got.push((label.to_owned(), v)));
                DIRECT_DATA.with(|d| *d.borrow_mut() = None);
                for (label, v) in got {
                    assert_eq!(v, want, "{form} {label} at {place}: read {v:#x}, the address taken down reads {rounded:#x}");
                    ran += 1;
                }
            }
            assert!(ran > 0, "{form}: no device ran the case");
            eprintln!("{form}: a root SRV at every dword read its own place ({ran} runs)");
        }
    }

    /// ROOT-VIEWS-FIX-1, `LARP_DIRECT_ALONE`: without `LARP_ROOT_VIEWS`, `LARP_DIRECT_CBV` alone
    /// reads a table's constant view as a root CBV and leaves its buffer views in the lists, and
    /// `LARP_DIRECT_BUFFERS` alone reads its buffer views through root SRVs and leaves its
    /// constant views in the lists (byte for byte the lists' translation). Must fail: with the
    /// switch off each case is the lists' translation, so the on cases differ from it.
    #[test]
    fn direct_alone_makes_each_form_act_without_root_views() {
        use super::super::{DirectConstant, SLOT_DIRECT_BASE};
        let mut body = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec();
        body.extend(smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET));
        body.push(vop1(0x001, 0, sgpr(17)));
        let direct = [DirectConstant { root_slot: SLOT_DIRECT_BASE, table_param: 1, entry: 1, end: 32 }];
        // (alone, cbv, buffers, kind) -> the shader and its lists' translation, root views off.
        let build = |alone: bool, cbv: bool, buffers: bool, kind: ResourceType| {
            let prev = (
                lower::TEST_DIRECT_ALONE.replace(Some(alone)),
                lower::TEST_DIRECT_CBV.replace(Some(cbv)),
                lower::TEST_DIRECT_BUFFERS.replace(Some(buffers)),
            );
            let cs = || build_cs_full(&body, false, [1, 1, 1], false, true, Some((8, kind)), |_| {});
            let shader = lower::with_root_views(false, cs);
            let lists = lower::with_root_views(false, || lower::with_lists(cs));
            lower::TEST_DIRECT_ALONE.set(prev.0);
            lower::TEST_DIRECT_CBV.set(prev.1);
            lower::TEST_DIRECT_BUFFERS.set(prev.2);
            (shader, lists)
        };
        // Constant view, LARP_DIRECT_CBV alone: a root CBV of its own.
        let (cbv, lists) = build(true, true, false, ResourceType::Cbv);
        assert_eq!(cbv.direct_constants, direct);
        assert!(cbv.root_cbvs.contains(&SLOT_DIRECT_BASE), "{:?}", cbv.root_cbvs);
        assert_ne!(cbv.dxil, lists.dxil, "DIRECT_CBV alone must change the constant view's program");
        validate_dxil(&cbv.dxil, "DIRECT_ALONE: a constant view as a root CBV");
        // Constant view, LARP_DIRECT_BUFFERS alone: stays in the lists.
        let (c_buf, lists) = build(true, false, true, ResourceType::Cbv);
        assert!(c_buf.direct_constants.is_empty(), "{:?}", c_buf.direct_constants);
        assert_eq!(c_buf.dxil, lists.dxil, "DIRECT_BUFFERS alone left a constant view off the lists");
        // Buffer view, LARP_DIRECT_BUFFERS alone: a root SRV of its own.
        let (buf, lists) = build(true, false, true, ResourceType::Srv);
        assert_eq!(buf.direct_constants, direct);
        assert!(buf.root_srvs.contains(&SLOT_DIRECT_BASE), "{:?}", buf.root_srvs);
        assert_ne!(buf.dxil, lists.dxil, "DIRECT_BUFFERS alone must change the buffer view's program");
        validate_dxil(&buf.dxil, "DIRECT_ALONE: a buffer view as a root SRV");
        // Buffer view, LARP_DIRECT_CBV alone: stays in the lists.
        let (b_cbv, lists) = build(true, true, false, ResourceType::Srv);
        assert!(b_cbv.direct_constants.is_empty(), "{:?}", b_cbv.direct_constants);
        assert_eq!(b_cbv.dxil, lists.dxil, "DIRECT_CBV alone made a buffer view direct");
        // Both alone: both kinds direct, each a root CBV (DIRECT_CBV names the binding of all).
        let (both, _) = build(true, true, true, ResourceType::Srv);
        assert_eq!(both.direct_constants, direct);
        assert!(both.root_cbvs.contains(&SLOT_DIRECT_BASE), "{:?}", both.root_cbvs);
        validate_dxil(&both.dxil, "DIRECT_ALONE: a buffer view as a root CBV");
        // LARP_DIRECT_ALONE off: every case the lists' translation, as before the fix.
        for (cbv_on, buffers_on, kind) in [(true, false, ResourceType::Cbv), (false, true, ResourceType::Srv), (true, true, ResourceType::Srv)] {
            let (off, lists) = build(false, cbv_on, buffers_on, kind);
            assert!(off.direct_constants.is_empty(), "alone off cbv={cbv_on} buffers={buffers_on}: {:?}", off.direct_constants);
            assert_eq!(off.dxil, lists.dxil, "alone off cbv={cbv_on} buffers={buffers_on}: not the lists' translation");
        }
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(host) = device(false) {
            host.compute_pipeline(&cbv).expect("a pipeline with DIRECT_CBV alone");
            host.compute_pipeline(&buf).expect("a pipeline with DIRECT_BUFFERS alone");
        }
    }

    /// A constant view read at an offset the code computes, read as a buffer too, or in a
    /// table the code also reads at a place it computes stays in the lists.
    #[test]
    fn a_constant_view_read_otherwise_stays_in_the_lists() {
        let load = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET);
        // At s0, a root constant.
        let computed = [&load[..], &smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 0, 0), &[vop1(0x001, 0, sgpr(17))]].concat();
        // At 16, and as a buffer (`buffer_load_dword v0, off, s[12:15], 0`).
        let as_buffer = [&load[..], &smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET), &mubuf(0x0C, 0, 0, 12, false, 0)].concat();
        // At 16, beside a descriptor of the table at s7 = s0 << 5 (`s_lshl_b32 s7, s0, 5`).
        let picked = [
            &load[..],
            &smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET),
            &[0x8000_0000 | 0x1E << 23 | 7 << 16 | 133 << 8],
            &smem(S_LOAD_DWORDX4, 20, 4, 0, 7),
            &smem(S_BUFFER_LOAD_DWORD, 24, 20, 0, NO_SOFFSET),
            &[vop1(0x001, 0, sgpr(24))],
        ]
        .concat();
        for (what, body) in [("computed", computed), ("as a buffer", as_buffer), ("picked", picked)] {
            let (shader, handles) = constants_cs(&body);
            assert!(shader.direct_constants.is_empty(), "{what}: {:?}", shader.direct_constants);
            assert!(!shader.root_srvs.iter().any(|&s| super::super::is_direct_constant_slot(s)), "{what}");
            assert!(handles >= 2, "{what}: the view's heap handle too");
        }
    }

    /// A view read through a root SRV of its own that the code reads otherwise too (here as a
    /// buffer, which [`lower`]'s own search would not have taken) is read through the lists at
    /// the attempt after: the translation stands, with no root SRV of its own.
    #[test]
    fn a_root_srv_view_found_read_otherwise_goes_back_to_the_lists() {
        let mut body = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec();
        body.extend(smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET));
        body.extend(mubuf(0x0C, 0, 0, 12, false, 0));
        lower::FORCED_DIRECT.set(Some(((1, 1), 32, 1)));
        let (shader, handles) = constants_cs(&body);
        assert_eq!(lower::FORCED_DIRECT.take(), None, "taken");
        assert!(shader.direct_constants.is_empty(), "{:?}", shader.direct_constants);
        assert!(!shader.root_srvs.iter().any(|&s| super::super::is_direct_constant_slot(s)));
        assert!(handles >= 2);
    }

    /// Sixteen constant views, entry 16 read three times and entry 15 twice: a mesh program
    /// reads as many through root SRVs of their own as keep its bindings within 30 dwords,
    /// most read first, then by place; a compute program all sixteen, within 56.
    #[test]
    fn root_srvs_of_constant_views_keep_within_the_stages_budget() {
        let views = |table: u8| {
            let mut body = Vec::new();
            for entry in 1..=16u32 {
                body.extend(smem(S_LOAD_DWORDX4, 16, table, 32 * entry, NO_SOFFSET));
                for k in 0..entry.saturating_sub(13).max(1) {
                    body.extend(smem(S_BUFFER_LOAD_DWORD, 20 + k as u8, 16, 4 * k, NO_SOFFSET));
                }
            }
            body
        };
        let order = |s: &HostShader| s.direct_constants.iter().map(|d| (d.root_slot, d.entry)).collect::<Vec<_>>();
        let (mesh, _) = lower::with_root_views(true, || mesh_body_translated(&views(8)));
        let kept = mesh.direct_constants.len();
        assert!((3..16).contains(&kept), "{:?}", order(&mesh));
        assert!(root_dwords(&mesh) <= super::super::DIRECT_BUDGET_GRAPHICS, "{} dwords: {:?}", root_dwords(&mesh), order(&mesh));
        let want: Vec<(u8, u32)> =
            [16, 15].into_iter().chain(1..).take(kept).enumerate().map(|(k, e)| (128 + k as u8, e)).collect();
        assert_eq!(order(&mesh), want);
        let compute = lower::with_root_views(true, || build_cs_full(&views(4), false, [1, 1, 1], false, true, None, |_| {}));
        assert_eq!(compute.direct_constants.len(), 16, "{:?}", order(&compute));
        assert!(root_dwords(&compute) <= super::super::DIRECT_BUDGET_COMPUTE, "{} dwords", root_dwords(&compute));
    }

    /// The same program translated twice, its constant view through a root SRV of its own
    /// and through the lists, each bound as the host binds it, reads the same dword on the
    /// hardware and on WARP: for loads before, across and past the view's 256-byte rounding,
    /// over views of every size around them. Through the lists: the list's word for entry 1
    /// names heap slot 5, a raw view of the view's size rounded up to 256 bytes (`raw_at`,
    /// zeros past it). Through the root SRV: the bytes `direct_plan` binds, in place or the
    /// view's bytes then zeros. Bound as #3458's head bound them (in place, on to the
    /// buffer's end), some of them read other bytes: the test can fail.
    #[test]
    fn a_root_srv_of_a_constant_view_reads_what_the_lists_read() {
        use super::super::{DirectPlan, DirectSource, direct_plan};
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The buffer the view's bytes lie in, no dword zero (fixed seed).
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let bytes: Vec<u8> = (0..1 << 16)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x as u8) | 1
            })
            .collect();
        let dword = |b: &[u8], at: u32| u32::from_le_bytes(b[at as usize..at as usize + 4].try_into().unwrap());
        let mut ran = 0;
        let mut head_differs = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {label} device ({e}); skipped");
                    continue;
                }
            };
            ran += 1;
            for offset in [0u32, 16, 224, 240, 256, 272, 496, 4080] {
                // s[12:15] = entry 1's descriptor; s[16:19] = its 16 bytes at `offset`; v0 = s19.
                let mut body = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec();
                body.extend(smem(S_BUFFER_LOAD_DWORDX4, 16, 12, offset, NO_SOFFSET));
                body.push(vop1(0x001, 0, sgpr(19)));
                let (direct, _) = constants_cs(&body);
                let d = *direct.direct_constants.first().expect("read through a root SRV of its own");
                let (lists, _) = lower::with_lists(|| constants_cs(&body));
                assert!(lists.direct_constants.is_empty());
                let read = offset + 12;
                let mut sizes = vec![4, 16, 252, 256, 260, 4096];
                sizes.extend([read, read + 4, d.end, d.end + 4].into_iter().map(|s| s.next_multiple_of(4)));
                for size in sizes {
                    let rounded = size.next_multiple_of(256);
                    let through_lists = Bound {
                        list: vec![0, 5],
                        raw: Some((5, bytes.clone(), rounded)),
                        ..Default::default()
                    };
                    let a = run_bound(&host, &lists, &[[0; 4]], None, &through_lists).unwrap_or_else(|e| panic!("{label}: {e}"))[0];
                    // What the list read: the view's dword, or zeros past its rounding.
                    let want = if read + 4 <= rounded { dword(&bytes, read) } else { 0 };
                    assert_eq!(a, want, "{label}: lists, offset {offset}, size {size}");
                    let bound = match direct_plan(DirectSource::Card, bytes.len() as u64, size, d.end) {
                        DirectPlan::InPlace => bytes.clone(),
                        DirectPlan::Padded { copy, .. } => {
                            let mut b = bytes[..copy as usize].to_vec();
                            b.resize(bytes.len(), 0);
                            b
                        }
                    };
                    let through_root = Bound { root_srvs: vec![(d.root_slot, bound)], ..Default::default() };
                    let b = run_bound(&host, &direct, &[[0; 4]], None, &through_root).unwrap_or_else(|e| panic!("{label}: {e}"))[0];
                    assert_eq!(b, a, "{label}: offset {offset}, size {size}, end {}", d.end);
                    // #3458's head: in place on to the buffer's end.
                    let head = Bound { root_srvs: vec![(d.root_slot, bytes.clone())], ..Default::default() };
                    let h = run_bound(&host, &direct, &[[0; 4]], None, &head).unwrap_or_else(|e| panic!("{label}: {e}"))[0];
                    head_differs += usize::from(h != a);
                }
            }
        }
        assert!(ran > 0, "no SM 6.6 device");
        assert!(head_differs > 0, "the test cannot tell #3458's head's binding from the list's");
    }

    /// `LARP_CUT_SMEM`: an `s_buffer_load_dwordx4` at a fixed offset through a table's
    /// buffer view, read as one four-dword raw load instead of four one-dword loads, gives
    /// every dword the per-dword loads give on the hardware (the 5080: each dword past a raw
    /// view's end reads zero on its own), for views that end before, inside and after the
    /// row; the planted form (zeros) is caught. WARP does NOT zero the dwords of a wider load
    /// past the end (D3D12 does not say which): forced on there, the cut is caught, which is
    /// why it acts only on NVIDIA hosts; on a non-NVIDIA host it leaves the program as it was.
    #[test]
    fn cut_smem_reads_every_dword_of_a_row_as_the_single_loads_do() {
        use super::super::xcost::{CUT_SMEM, SPEC_PLANT, SpecOverride};
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let bytes: Vec<u8> = (0..4096u32).map(|i| (i as u8).wrapping_mul(29) | 1).collect();
        let dword = |at: u32| u32::from_le_bytes(bytes[at as usize..at as usize + 4].try_into().unwrap());
        let mut ran = 0;
        let mut caught = false;
        let mut warp_differs = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {label} device ({e}); skipped");
                    continue;
                }
            };
            ran += 1;
            for offset in [0u32, 16, 48] {
                for d in 0..4u8 {
                    let mut body = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec();
                    body.extend(smem(S_BUFFER_LOAD_DWORDX4, 16, 12, offset, NO_SOFFSET));
                    body.push(vop1(0x001, 0, sgpr(16 + d)));
                    let make = |bits, nvidia| {
                        let _arm = SpecOverride::set(bits);
                        let prev = lower::TEST_HOST_NVIDIA.replace(Some(nvidia));
                        let s = lower::with_lists(|| build_cs_full(&body, false, [1, 1, 1], false, true, Some((8, ResourceType::Srv)), |_| {}));
                        lower::TEST_HOST_NVIDIA.set(prev);
                        s
                    };
                    let off = make(0, true);
                    let (on, planted) = (make(CUT_SMEM, true), make(CUT_SMEM | SPEC_PLANT, true));
                    assert_ne!(off.dxil, on.dxil, "the cut does not reach the program");
                    assert_eq!(make(CUT_SMEM, false).dxil, make(0, false).dxil, "the cut acts on a non-NVIDIA host");
                    for size in (offset + 4..=offset + 20).step_by(4) {
                        let bound = Bound { list: vec![0, 5], raw: Some((5, bytes.clone(), size)), ..Default::default() };
                        let at = offset + 4 * u32::from(d);
                        let want = if at + 4 <= size { dword(at) } else { 0 };
                        let a = run_bound(&host, &off, &[[0; 4]], None, &bound).unwrap_or_else(|e| panic!("{label}: {e}"))[0];
                        assert_eq!(a, want, "{label}: off, offset {offset}, dword {d}, size {size}");
                        let b = run_bound(&host, &on, &[[0; 4]], None, &bound).unwrap_or_else(|e| panic!("{label}: {e}"))[0];
                        if warp {
                            warp_differs += usize::from(b != want);
                            continue;
                        }
                        assert_eq!(b, want, "{label}: on, offset {offset}, dword {d}, size {size}");
                        let p = run_bound(&host, &planted, &[[0; 4]], None, &bound).unwrap_or_else(|e| panic!("{label}: {e}"))[0];
                        caught |= p != want;
                    }
                }
            }
        }
        assert!(ran > 0, "no SM 6.6 device");
        assert!(caught, "the planted row read was not caught");
        eprintln!("cut_smem: WARP gives other dwords past the end in {warp_differs} cases (why NVIDIA only)");
    }

    // A fixed descriptor, a varying read inside that view and a second descriptor
    // receiving the result. Inspect the live instructions after optimisation.
    fn promoted_read(cuts: [bool; 2], dynamic: bool) -> (HostShader, usize) {
        let old = lower::TEST_TABLE_CUTS.replace(Some(cuts));
        let mut body = if dynamic {
            s_load_dwordx4_at(12, 4, 3).to_vec()
        } else {
            smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec()
        };
        body.extend(smem(S_BUFFER_LOAD_DWORDX2, 16, 12, 0, 0));
        body.push(vop1(0x001, 0, sgpr(16)));
        let shader = lower::with_root_views(false, || {
            build_cs_with_table_entry(&body, false, Some((8, ResourceType::Srv)), |_| {})
        });
        lower::TEST_TABLE_CUTS.set(old);
        let counts = super::super::bitcode::census::take().unwrap();
        (shader, counts.raw_loads)
    }

    #[test]
    fn promoted_tables_remove_both_reads_independently() {
        let (off, baseline) = promoted_read([false, false], false);
        for bits in [[false, false], [true, false], [false, true], [true, true]] {
            let (shader, loads) = promoted_read(bits, false);
            let (dynamic, _) = promoted_read(bits, true);
            for (i, kind) in [crate::emit::USER_TABLE_WORD, crate::emit::USER_TABLE_SHIFT].into_iter().enumerate() {
                let found = |s: &HostShader| s.user_data.iter().any(|u| {
                    u.root == RootType::Other(kind) && u.slot == 1 && u.dword == 8
                });
                assert_eq!(found(&shader), bits[i], "{bits:?}, kind {kind}");
                assert!(!found(&dynamic), "dynamic descriptor cannot be promoted");
            }
            assert!(shader.root_dwords_bound() <= crate::emit::DIRECT_BUDGET_COMPUTE);
            assert_eq!(shader.dxil == off.dxil, bits == [false, false]);
            assert_eq!(loads < baseline, bits != [false, false], "{bits:?}: {loads} vs {baseline}");
        }
        let (fallback, _) = lower::with_lists(|| promoted_read([true, true], false));
        assert_eq!(fallback.dxil, off.dxil);
        for name in ["LARP_CUT_TABLE_WORDS", "LARP_CUT_VIEW_SHIFTS"] {
            assert!(crate::SWITCHES.contains(&name));
            assert_eq!(crate::key_value(name, Some("0".into())), None);
            assert_eq!(crate::key_value(name, Some("1".into())), Some("1".into()));
        }
    }

    /// `LARP_PICK_SEEN` (PICK-SEEN): `f` with the list `LARP_PICK_SEEN=value` gives, on this thread.
    fn with_pick_seen<R>(value: &str, f: impl FnOnce() -> R) -> R {
        super::super::shader::set_view_heap_limit(super::super::equiv_tests::HEAP - 1);
        super::super::shader::set_view_title_limit(super::super::equiv_tests::TITLE_LIMIT);
        let list = crate::pick_seen::List::parse(Some(value), || unreachable!()).unwrap();
        let old = crate::pick_seen::TEST.replace(list);
        let r = f();
        crate::pick_seen::TEST.replace(old);
        r
    }

    /// A program that picks a view from the heap (and takes one from a table) through the whole
    /// translator: off and not listed, the same bytes; listed, other bytes that validate
    /// (`build_cs` does), as a pixel, mesh and vertex program are asked for; as a compute program
    /// the same bytes.
    #[test]
    fn pick_seen_translations_off_and_on() {
        use super::super::ports::enter_scope;
        // s7 = 0, the heap address's high half; s[12:15] the descriptor at byte s3 of the view
        // heap; buffer_load_dword v0 from it.
        let mut body = vec![s_mov_b32(7, 0x80)];
        body.extend(s_load_dwordx4_at(12, 6, 3));
        body.extend(mubuf(0x0C, 0, 0, 12, false, 0));
        let h = 0xd4f7_cbbb_f181_e452_u64;
        let made = |value: &str, stage| {
            with_pick_seen(value, || {
                let _s = enter_scope(h, stage);
                let _h = super::super::by_hash::enter_hash(h);
                build_cs(&body, true).dxil
            })
        };
        let off = made("0", HwStage::Ps);
        assert!(off == made("0", HwStage::Ps), "the translation repeats");
        assert!(off == made("3b8e20bf", HwStage::Ps), "a program not listed changed");
        assert!(off == made("d4f7cbbb", HwStage::Cs), "a compute program is left as it is");
        for stage in [HwStage::Ps, HwStage::Ms, HwStage::Vs] {
            assert!(off != made("d4f7cbbb", stage), "{stage:?}: must fail: the listed program records nothing");
        }
        // the table's view is in every record by name: a program with no pick stays as it was
        let table = |value: &str| {
            with_pick_seen(value, || {
                let _s = enter_scope(h, HwStage::Ps);
                let _h = super::super::by_hash::enter_hash(h);
                build_valu_cs(&[]).dxil
            })
        };
        assert!(table("0") == table("d4f7cbbb"), "a table read is no pick");
    }

    /// The title's own programs under `LARP_PICK_SEEN`, offline: `LARP_PICK_SEEN_BOOK` is a
    /// `created-shaders.bin`, `LARP_PICK_SEEN_HASHES` the list file. Set the launch's switches
    /// beside them. Every listed program is translated off and on and validated; the rest of the
    /// book's keys must not change.
    #[test]
    #[ignore = "the title's programs: LARP_PICK_SEEN_BOOK and LARP_PICK_SEEN_HASHES, run by hand"]
    fn pick_seen_title_programs() {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        let (Some(book), Some(hashes)) = (std::env::var_os("LARP_PICK_SEEN_BOOK"), std::env::var_os("LARP_PICK_SEEN_HASHES")) else { return };
        super::super::set_host_max_wave(32);
        super::super::set_host_nvidia(true);
        super::super::set_host_native_fp16(true);
        super::super::shader::set_view_heap_limit(super::super::equiv_tests::HEAP - 1);
        super::super::shader::set_view_title_limit(super::super::equiv_tests::TITLE_LIMIT);
        let bytes = std::fs::read(book).expect("the book");
        let list = crate::pick_seen::List::parse(Some("head"), || Ok(std::fs::read_to_string(&hashes).expect("the list"))).unwrap().unwrap();
        let all = super::super::ports_tests::book(&bytes);
        let (next, left, same, refused) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        let done = std::sync::Mutex::new(std::collections::BTreeSet::new());
        let grown = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|s| {
            for _ in 0..8 {
                std::thread::Builder::new().stack_size(64 << 20).spawn_scoped(s, || {
                    let mut v = validator::Validator::load(validator::Validator::default_path().as_deref()).expect("a validator");
                    while let Some(c) = all.get(next.fetch_add(1, Relaxed)) {
                        let Ok(parsed) = crate::dxbc::Container::parse(c) else { continue };
                        let h = super::super::by_hash::hash(&parsed);
                        let listed = list.number(h) != 0;
                        let off_key = super::super::rules_for(c);
                        let off = listed.then(|| super::super::translate(c).map(|t| t.dxil));
                        crate::pick_seen::TEST.replace(Some(list.clone()));
                        let on_key = super::super::rules_for(c);
                        let on = listed.then(|| super::super::translate(c).map(|t| t.dxil));
                        crate::pick_seen::TEST.replace(None);
                        assert_eq!(off_key != on_key, listed, "{h:016x}: the key changes for the listed programs alone");
                        let (Some(off), Some(on)) = (off, on) else {
                            left.fetch_add(1, Relaxed);
                            continue;
                        };
                        if !done.lock().unwrap().insert(h) {
                            continue;
                        }
                        let (Ok(off), Ok(mut on)) = (off, on) else {
                            refused.fetch_add(1, Relaxed);
                            continue;
                        };
                        if off == on {
                            same.fetch_add(1, Relaxed);
                            continue;
                        }
                        v.validate(&mut on).unwrap_or_else(|e| panic!("{h:016x}: {e}"));
                        grown.lock().unwrap().push((on.len() as i64 - off.len() as i64, h));
                    }
                }).unwrap();
            }
        });
        let counts = crate::pick_seen::counts();
        let (done, mut grown) = (done.into_inner().unwrap(), grown.into_inner().unwrap());
        grown.sort();
        println!("pick seen: {} of {} listed programs in the book, {} not listed keep their key; {} changed and valid, {} as they were, {} do not translate", done.len(), list.len(), left.into_inner(), grown.len(), same.into_inner(), refused.into_inner());
        println!("pick seen: {counts:?}; bytes added: least {:?}, most {:?}", grown.first(), grown.last());
        // (the counts are the process's: the other tests' programs are in them)
        assert!(counts.made >= grown.len() && counts.stores >= grown.len(), "every program changed has a store counted");
        assert!(!grown.is_empty(), "nothing was shown");
    }

    /// `LARP_TABLE_WORDS_FOR` gives the programs it names what `LARP_CUT_TABLE_WORDS` gives
    /// every program, and a key of their own; every other program stays as it was.
    #[test]
    fn table_words_for_acts_on_the_named_programs_only() {
        use crate::HwStage::{Cs, Ms, Ps};
        use super::super::ports::enter_scope;
        let (h, other) = (0xef05_293f_6107_fc99_u64, 0x0a2e_a81c_a59d_6510_u64);
        let made = |list: Option<&str>, h: u64, cuts: [bool; 2]| {
            lower::with_table_words_for(list, || {
                let _s = enter_scope(h, Cs);
                let _h = super::super::by_hash::enter_hash(h);
                promoted_read(cuts, false).0
            })
        };
        let list = Some("ef05293f+f0c91b4d");
        let off = made(None, h, [false; 2]);
        assert!(off.dxil == made(None, h, [false; 2]).dxil, "the translation repeats");
        let named = made(list, h, [false; 2]);
        assert!(named.dxil != off.dxil, "must fail: the named program is translated without the cut");
        assert!(named.dxil == made(None, h, [true, false]).dxil, "the list gives another form than the switch");
        assert!(made(list, other, [false; 2]).dxil == made(None, other, [false; 2]).dxil, "a program not named changed");
        for none in [None, Some(""), Some("0"), Some("ef05293f,nonsense")] {
            assert!(!lower::with_table_words_for(none, || lower::table_words_for(h, Some(Cs))), "{none:?}");
        }
        lower::with_table_words_for(Some("pixel"), || {
            assert!(lower::table_words_for(h, Some(Ps)) && !lower::table_words_for(h, Some(Ms)));
        });
        let d = [7u8; 32];
        assert_eq!(lower::table_words_keyed(false, d), d, "a program not named keeps its key");
        assert_ne!(lower::table_words_keyed(true, d), d, "must fail: the changed program has the unchanged one's key");
        assert!(!crate::SWITCHES.contains(&"LARP_TABLE_WORDS_FOR"), "the list must not enter every program's key");
    }

    /// `LARP_VIEW_SHIFTS_FOR` gives the programs it names what `LARP_CUT_VIEW_SHIFTS` gives every program, alone and
    /// beside `LARP_TABLE_WORDS_FOR`, and a key of their own; every other program stays as it was.
    #[test]
    fn view_shifts_for_acts_on_the_named_programs_only() {
        use crate::HwStage::{Cs, Ms, Ps};
        use super::super::ports::enter_scope;
        let (h, other) = (0xd997_8c76_0000_0000_u64, 0x0a2e_a81c_a59d_6510_u64);
        let made = |words: Option<&str>, shifts: Option<&str>, h: u64, cuts: [bool; 2]| {
            lower::with_table_words_for(words, || {
                lower::with_view_shifts_for(shifts, || {
                    let _s = enter_scope(h, Cs);
                    let _h = super::super::by_hash::enter_hash(h);
                    promoted_read(cuts, false).0
                })
            })
        };
        let list = Some("d9978c76+f0c91b4d");
        let off = made(None, None, h, [false; 2]);
        let named = made(None, list, h, [false; 2]);
        assert!(named.dxil != off.dxil, "must fail: the named program is translated without the cut");
        assert!(named.dxil == made(None, None, h, [false, true]).dxil, "the list gives another form than the switch");
        assert!(made(list, list, h, [false; 2]).dxil == made(None, None, h, [true, true]).dxil, "the two lists give another form than the two switches");
        assert!(made(None, list, other, [false; 2]).dxil == made(None, None, other, [false; 2]).dxil, "a program not named changed");
        for none in [None, Some(""), Some("0"), Some("d9978c76,nonsense")] {
            assert!(!lower::with_view_shifts_for(none, || lower::view_shifts_for(h, Some(Cs))), "{none:?}");
        }
        lower::with_view_shifts_for(Some("pixel"), || {
            assert!(lower::view_shifts_for(h, Some(Ps)) && !lower::view_shifts_for(h, Some(Ms)));
        });
        let d = [7u8; 32];
        assert_eq!(lower::view_shifts_keyed(false, d), d, "a program not named keeps its key");
        assert_ne!(lower::view_shifts_keyed(true, d), d, "must fail: the changed program has the unchanged one's key");
        assert_ne!(lower::view_shifts_keyed(true, d), lower::table_words_keyed(true, d), "the two lists give one key");
        assert!(!crate::SWITCHES.contains(&"LARP_VIEW_SHIFTS_FOR"), "the list must not enter every program's key");
    }

    #[test]
    fn promoted_tables_read_the_same_bytes() {
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(host) = device(false).or_else(|_| device(true)) else {
            eprintln!("promoted tables: no SM 6.6 device, not exercised");
            return;
        };
        let cases = [[0, 0, 0, 0], [8, 0, 0, 0], [24, 0, 0, 0]];
        let data: Vec<u8> = (0..64u32).flat_map(|x| (x + 101).to_le_bytes()).collect();
        for bits in [[false, false], [true, false], [false, true], [true, true]] {
            let (shader, _) = promoted_read(bits, false);
            for shift in [0u32, 4, 8, 12] {
                let mut shifts = vec![0u8; 256];
                shifts[20..24].copy_from_slice(&shift.to_le_bytes());
                let bound = Bound {
                    list: vec![0, 5],
                    raw: Some((5, data.clone(), 256)),
                    root_srvs: vec![(crate::emit::SLOT_SHIFTS, shifts)],
                    ..Default::default()
                };
                let got = run_bound(&host, &shader, &cases, None, &bound).unwrap();
                assert_eq!(got, cases.map(|c| 101 + (c[0] + shift) / 4), "{bits:?}, shift {shift}");
            }
        }
    }

    const S_BUFFER_LOAD_DWORDX2: u8 = 0x09;
    const S_BUFFER_LOAD_DWORDX8: u8 = 0x0B;
    const S_BUFFER_LOAD_DWORDX16: u8 = 0x0C;

    /// The programs of the `LARP_SMEM_VEC` tests: an `s_buffer_load_dwordx<count>` (`op`) at
    /// the offset in root constant 0 (`s0`); its dword `d` stored, or (none) the sum of all
    /// `count` of them, so that every one is read. `site` 0: from the buffer view at entry 1
    /// of the table; 1: from the constant view there (through the lists); 2: from the view
    /// the program picks from the view heap at the byte in root constant 3.
    fn smem_vec_program(site: u8, op: u8, count: u8, d: Option<u8>) -> HostShader {
        let mut read = smem(op, 16, 12, 0, 0).to_vec();
        match d {
            Some(d) => read.push(vop1(0x001, 0, sgpr(16 + d))),
            None => {
                // s_add_u32 s16, s16, s<16 + k> (SOP2 op 0), then v_mov_b32 v0, s16.
                read.extend((1..count).map(|k| 0x8000_0000 | 16 << 16 | (16 + u32::from(k)) << 8 | 16));
                read.push(vop1(0x001, 0, sgpr(16)));
            }
        }
        match site {
            0 | 1 => {
                let kind = if site == 0 { ResourceType::Srv } else { ResourceType::Cbv };
                let body = [&smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET)[..], &read[..]].concat();
                lower::with_lists(|| build_cs_full(&body, false, [1, 1, 1], false, true, Some((8, kind)), |_| {}))
            }
            _ => {
                let body = [&[s_mov_b32(7, 0x80)][..], &s_load_dwordx4_at(12, 6, 3)[..], &read[..]].concat();
                build_cs_full(&body, true, [1, 1, 1], false, true, None, |_| {})
            }
        }
    }

    /// [`smem_vec_program`] with the switch as given (`None`: as the environment has it,
    /// unset in a test run; `Some((on, plant))`, `plant` its wrong form), on an NVIDIA host
    /// or not, every cut of `LARP_CUT_*` off: the translation and what its module holds.
    fn smem_vec_cs(site: u8, op: u8, count: u8, d: Option<u8>, switch: Option<(bool, bool)>, nvidia: bool) -> (HostShader, super::super::bitcode::census::Census) {
        let _cuts = super::super::xcost::SpecOverride::set(0);
        let prev = lower::TEST_HOST_NVIDIA.replace(Some(nvidia));
        let s = match switch {
            Some((on, plant)) => super::super::ports::with_smem_vec(on, plant, || smem_vec_program(site, op, count, d)),
            None => {
                let was = super::super::ports::TEST_SMEM_VEC.replace(None);
                let s = smem_vec_program(site, op, count, d);
                super::super::ports::TEST_SMEM_VEC.set(was);
                s
            }
        };
        lower::TEST_HOST_NVIDIA.set(prev);
        (s, super::super::bitcode::census::take().expect("a module was finished"))
    }

    const SMEM_VEC_LOADS: [(u8, u8); 4] = [(S_BUFFER_LOAD_DWORDX2, 2), (S_BUFFER_LOAD_DWORDX4, 4), (S_BUFFER_LOAD_DWORDX8, 8), (S_BUFFER_LOAD_DWORDX16, 16)];

    /// `LARP_SMEM_VEC` off (the default) leaves every program byte for byte as it was, at
    /// each of its three scalar-load sites, and so does the switch on a host that is not
    /// NVIDIA's; on, each site's program differs, asks for the same dwords and reads them
    /// by fewer raw loads and instructions (the positive control: the switch reaches each
    /// site); the planted form is another program again.
    #[test]
    fn smem_vec_off_is_byte_identical_and_on_reads_by_fewer_loads() {
        for site in 0..3u8 {
            for (op, count) in SMEM_VEC_LOADS {
                let what = format!("site {site}, x{count}");
                let (unset, _) = smem_vec_cs(site, op, count, None, None, true);
                let (off, was) = smem_vec_cs(site, op, count, None, Some((false, false)), true);
                assert_eq!(off.dxil, unset.dxil, "{what}: the switch off is not the translation without it");
                let (other_on, _) = smem_vec_cs(site, op, count, None, Some((true, false)), false);
                let (other_off, _) = smem_vec_cs(site, op, count, None, Some((false, false)), false);
                assert_eq!(other_on.dxil, other_off.dxil, "{what}: the switch acts on a non-NVIDIA host");
                let (on, now) = smem_vec_cs(site, op, count, None, Some((true, false)), true);
                assert_ne!(on.dxil, off.dxil, "{what}: the switch does not reach the site");
                assert_eq!(now.raw_dwords, was.raw_dwords, "{what}: other dwords are asked for");
                let fewer = usize::from(count) - usize::from(count).div_ceil(4);
                assert_eq!(was.raw_loads - now.raw_loads, fewer, "{what}: {} raw loads, {} before", now.raw_loads, was.raw_loads);
                assert!(now.insts < was.insts, "{what}: {} instructions, {} before", now.insts, was.insts);
                eprintln!("smem_vec {what}: {} -> {} instructions, {} -> {} raw loads", was.insts, now.insts, was.raw_loads, now.raw_loads);
                let (planted, _) = smem_vec_cs(site, op, count, None, Some((true, true)), true);
                assert_ne!(planted.dxil, on.dxil, "{what}: the planted form is the real one");
            }
        }
    }

    /// `LARP_SMEM_VEC`: an `s_buffer_load_dwordx2` to `x16` at an offset the code computes,
    /// read by raw loads of up to four dwords, gives every dword the per-dword loads give on
    /// the hardware: from a table's buffer view (begun 0, 12 and 16 bytes early by the
    /// host's table of shifts), from a table's constant view and from a view picked from
    /// the heap; at offsets inside the view, across its end, past it, not a dword's
    /// multiple, and near 2^31 and 2^32 (zeros both ways); for views that end before,
    /// inside and after the loads. The per-dword form itself is checked against the bytes.
    /// The planted form (the first dword of each load only) is caught. WARP is run and
    /// counted, not asserted: it does not zero the dwords of a wide load past a view's end
    /// (`cut_smem_reads_every_dword_...`), which is why the switch acts on NVIDIA hosts only.
    #[test]
    fn smem_vec_reads_every_dword_at_a_computed_offset_as_the_single_loads_do() {
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let bytes: Vec<u8> = (0..4096u32).map(|i| (i as u8).wrapping_mul(29) | 1).collect();
        let dword = |at: u64| u32::from_le_bytes(bytes[at as usize..at as usize + 4].try_into().unwrap());
        let offsets: [u32; 11] = [0, 4, 8, 12, 16, 20, 36, 2, 0x7fff_ffa0, 0x8000_0000, 0xffff_ff00];
        let (mut hardware, mut caught, mut warp_differs, mut compared) = (false, false, 0usize, 0usize);
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {label} device ({e}); skipped");
                    continue;
                }
            };
            hardware |= !warp;
            for site in 0..3u8 {
                for (op, count) in SMEM_VEC_LOADS {
                    // (WARP is slow and only counted: one width a site there)
                    if warp && count != 8 {
                        continue;
                    }
                    for d in 0..count {
                        let off = smem_vec_cs(site, op, count, Some(d), Some((false, false)), true).0;
                        let on = smem_vec_cs(site, op, count, Some(d), Some((true, false)), true).0;
                        let planted = smem_vec_cs(site, op, count, Some(d), Some((true, true)), true).0;
                        // The view: at heap slot 5, named by the list's word for entry 1 or
                        // picked by the program at byte 32 * 5 of the heap (a buffer by its
                        // stride).
                        let cases: Vec<[u32; 4]> = offsets.iter().map(|&o| [o, 0, 0, if site == 2 { 32 * 5 } else { 0 }]).collect();
                        let shifts: &[u32] = if site == 1 { &[0] } else { &[0, 12, 16] };
                        for &shift in shifts {
                            let mut table = vec![0u8; 256];
                            table[20..24].copy_from_slice(&shift.to_le_bytes());
                            for size in [24u32, 44, 128] {
                                let bound = Bound {
                                    list: vec![0, 5],
                                    raw: Some((5, bytes.clone(), size)),
                                    root_srvs: vec![(super::super::SLOT_SHIFTS, table.clone())],
                                    strides: if site == 2 { vec![(5, 4)] } else { Vec::new() },
                                    copy: 0,
                                    second: None,
                                };
                                let what = format!("{label}: site {site}, x{count}, dword {d}, shift {shift}, size {size}");
                                let a = run_bound(&host, &off, &cases, None, &bound).unwrap_or_else(|e| panic!("{what}: {e}"));
                                let b = run_bound(&host, &on, &cases, None, &bound).unwrap_or_else(|e| panic!("{what}: {e}"));
                                for (i, &o) in offsets.iter().enumerate() {
                                    // The constant view's dword begins at a dword's multiple.
                                    let first = if site == 1 { o & !3 } else { o };
                                    let at = u64::from(first) + 4 * u64::from(d) + u64::from(shift);
                                    if first % 4 == 0 {
                                        let want = if at + 4 <= u64::from(size) { dword(at) } else { 0 };
                                        assert_eq!(a[i], want, "{what}, offset {o:#x}: the per-dword form");
                                    }
                                    if warp {
                                        warp_differs += usize::from(b[i] != a[i]);
                                        continue;
                                    }
                                    assert_eq!(b[i], a[i], "{what}, offset {o:#x}: the wide form");
                                    compared += 1;
                                }
                                if !warp {
                                    let p = run_bound(&host, &planted, &cases, None, &bound).unwrap_or_else(|e| panic!("{what}: {e}"));
                                    caught |= p != a;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(hardware, "no SM 6.6 hardware device: the wide form was not compared");
        assert!(caught, "the planted wide read was not caught");
        eprintln!("smem_vec: {compared} dwords the same both ways on the hardware; WARP differs in {warp_differs}");
    }

    /// The `LARP_FIRST_LANE_SELECT` programs: a console wave64 group of 64 threads on a host
    /// of 32-lane waves; `v_cmp_<cmp>_u32 vcc, s0, v0` (v0 the thread's id, s0 root constant
    /// 0), `s_and_saveexec_b64 s[20:21], vcc`, `v_readfirstlane_b32 s22, v0`,
    /// `s_or_b64 exec, exec, s[20:21]`, `v_mov_b32 v0, s22`: every thread stores the id of the
    /// console's first lane in EXEC. `switch`: none as the environment has it (unset in a
    /// test run), else (on, its planted wrong form). `emitted`: through `emit` and its forms,
    /// else lowered once.
    fn first_lane_cs(cmp: u32, switch: Option<(bool, bool)>, emitted: bool) -> HostShader {
        use super::super::ports::{TEST_FIRST_LANE_SELECT, with_first_lane_select};
        // (`v_mbcnt_lo_u32_b32 v1, -1, 0` first: a lane count crosses the halves, so the two
        // host waves exchange; a first-lane read alone does not ask for that.)
        let body = [0xD765_0001, 193 | 128 << 9, 0x7C00_0000 | cmp << 17, s_and_saveexec_vcc64(20), vop1(0x002, 22, vgpr(0)), s_or_exec64(20), vop1(0x001, 0, sgpr(22))];
        let wave = lower::TEST_HOST_WAVE32.replace(Some(true));
        let build = || build_cs_with(&body, false, [64, 1, 1], true, emitted);
        let s = match switch {
            Some((on, plant)) => with_first_lane_select(on, plant, build),
            None => {
                let was = TEST_FIRST_LANE_SELECT.replace(None);
                let s = build();
                TEST_FIRST_LANE_SELECT.set(was);
                s
            }
        };
        lower::TEST_HOST_WAVE32.set(wave);
        s
    }
    /// `v_cmp_le_u32` (`s0 <= v0`: lanes s0 to 63 in EXEC) and `v_cmp_gt_u32` (`s0 > v0`:
    /// lanes 0 to s0 - 1).
    const V_CMP_LE_U32: u32 = 0xC3;
    const V_CMP_GT_U32: u32 = 0xC4;

    /// `LARP_FIRST_LANE_SELECT` off (the default) leaves the program byte for byte as it
    /// was; on, the program differs (the switch reaches the pick between the halves); the
    /// one select has the nested form's truth table, and the planted one has not.
    #[test]
    fn first_lane_select_off_is_byte_identical_and_on_is_the_same_table() {
        for cmp in [V_CMP_LE_U32, V_CMP_GT_U32] {
            let unset = first_lane_cs(cmp, None, false);
            let off = first_lane_cs(cmp, Some((false, false)), false);
            assert_eq!(off.dxil, unset.dxil, "the switch off is not the translation without it");
            let on = first_lane_cs(cmp, Some((true, false)), false);
            assert_ne!(on.dxil, off.dxil, "the switch does not reach the first-lane read");
            let planted = first_lane_cs(cmp, Some((true, true)), false);
            assert_ne!(planted.dxil, on.dxil, "the planted select is the real one");
            // Through `emit` and its forms the default stays what it was too.
            assert_eq!(first_lane_cs(cmp, Some((false, false)), true).dxil, first_lane_cs(cmp, None, true).dxil);
        }
        let (lo, hi) = (1u32, 2u32);
        let mut planted_differs = false;
        for (in_lo, in_hi) in [(false, false), (false, true), (true, false), (true, true)] {
            let nested = if in_lo { lo } else if in_hi { hi } else { lo };
            let one = if in_hi && !in_lo { hi } else { lo };
            assert_eq!(one, nested, "lower {in_lo}, upper {in_hi}");
            planted_differs |= (if in_hi { hi } else { lo }) != nested;
        }
        assert!(planted_differs, "the planted table is the nested one");
    }

    /// `LARP_FIRST_LANE_SELECT` on the hardware (a host of 32-lane waves): the first-lane
    /// read gives the console's first lane in EXEC with lanes in both halves, in the upper
    /// half only, in the lower half only and in neither (lane 0, the case upstream #5912
    /// saw read lane 32 from the nested select on an RTX 5070 Ti). The one select must give
    /// them all; the planted select (the upper half's lane whenever it has one) is caught.
    /// What the nested select (the default) gives on this card is printed, not asserted:
    /// it is the driver's compile of correct DXIL that is in question.
    #[test]
    fn first_lane_select_reads_the_first_lane_with_exec_in_both_halves_one_or_neither() {
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let host = device(false).expect("no SM 6.6 hardware device: the first-lane read was not run");
        let mut caught = false;
        let mut nested_wrong = Vec::new();
        // (the compare, s0 values, the first lane each leaves)
        let le: Vec<(u32, u32)> = [0u32, 10, 31, 32, 33, 40, 63, 64].iter().map(|&k| (k, if k < 64 { k } else { 0 })).collect();
        let gt: Vec<(u32, u32)> = [0u32, 1, 20, 32, 33, 64].iter().map(|&k| (k, 0)).collect();
        for emitted in [false, true] {
            for (cmp, table) in [(V_CMP_LE_U32, &le), (V_CMP_GT_U32, &gt)] {
                let cases: Vec<[u32; 4]> = table.iter().map(|&(k, _)| [k, 0, 0, 0]).collect();
                let want: Vec<u32> = table.iter().map(|&(_, first)| first).collect();
                let what = format!("compare {cmp:#x}, emitted {emitted}");
                let on = first_lane_cs(cmp, Some((true, false)), emitted);
                let off = first_lane_cs(cmp, Some((false, false)), emitted);
                if on.dxil == off.dxil {
                    // (this form of the program asks no other half: nothing to compare)
                    eprintln!("first_lane_select: {what}: the form has no pick between halves");
                    continue;
                }
                let got = run(&host, &on, &cases, None).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(got, want, "{what}: the one select");
                let nested = run(&host, &off, &cases, None).unwrap_or_else(|e| panic!("{what}: {e}"));
                if nested != want {
                    nested_wrong.push(format!("{what}: {nested:?}, want {want:?}"));
                }
                let planted = first_lane_cs(cmp, Some((true, true)), emitted);
                let p = run(&host, &planted, &cases, None).unwrap_or_else(|e| panic!("{what}: {e}"));
                caught |= p != want;
            }
        }
        assert!(caught, "the planted select was not caught");
        eprintln!("first_lane_select: the nested select (default) on this card is wrong in {} runs: {nested_wrong:?}", nested_wrong.len());
    }

    /// [`first_lane_cs`] (its own switch off) with `LARP_EXCHANGE_PAIR` as given (`None`: as
    /// the environment has it, unset in a test run; else (on, its planted wrong form)): the
    /// translation and what its module holds.
    fn exchange_pair_cs(cmp: u32, switch: Option<(bool, bool)>, emitted: bool) -> (HostShader, super::super::bitcode::census::Census) {
        use super::super::ports::{TEST_EXCHANGE_PAIR, with_exchange_pair};
        let _ = super::super::bitcode::census::take();
        let build = || first_lane_cs(cmp, Some((false, false)), emitted);
        let s = match switch {
            Some((on, plant)) => with_exchange_pair(on, plant, build),
            None => {
                let was = TEST_EXCHANGE_PAIR.replace(None);
                let s = build();
                TEST_EXCHANGE_PAIR.set(was);
                s
            }
        };
        (s, super::super::bitcode::census::take().expect("a module was finished"))
    }

    /// `LARP_EXCHANGE_PAIR` off (the default) leaves the program byte for byte as it was;
    /// on, the guarded first-lane read's two exchanges are one: two group barriers fewer
    /// and two more dwords of group memory; the planted form is another program.
    #[test]
    fn exchange_pair_off_is_byte_identical_and_on_is_two_group_barriers_fewer() {
        for cmp in [V_CMP_LE_U32, V_CMP_GT_U32] {
            let (unset, _) = exchange_pair_cs(cmp, None, false);
            let (off, was) = exchange_pair_cs(cmp, Some((false, false)), false);
            assert_eq!(off.dxil, unset.dxil, "the switch off is not the translation without it");
            let (on, now) = exchange_pair_cs(cmp, Some((true, false)), false);
            assert_ne!(on.dxil, off.dxil, "the switch does not reach the first-lane read");
            assert!(was.barriers >= 4, "{} group barriers without the switch: the read's two exchanges are not there", was.barriers);
            assert_eq!(now.barriers + 2, was.barriers, "{} group barriers, {} before", now.barriers, was.barriers);
            let (planted, _) = exchange_pair_cs(cmp, Some((true, true)), false);
            assert_ne!(planted.dxil, on.dxil, "the planted form is the real one");
            // Through `emit` and its forms the default stays what it was too.
            assert_eq!(exchange_pair_cs(cmp, Some((false, false)), true).0.dxil, exchange_pair_cs(cmp, None, true).0.dxil);
        }
    }

    /// `LARP_EXCHANGE_PAIR` on the hardware (a host of 32-lane waves): the guarded
    /// first-lane read gives the console's first lane in EXEC with lanes in both halves, in
    /// the upper half only, in the lower half only and in neither, as it does with the two
    /// exchanges; the planted form (the lane read from the dwords of "has a lane") is
    /// caught.
    #[test]
    fn exchange_pair_reads_the_first_lane_as_two_exchanges_do() {
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let host = device(false).expect("no SM 6.6 hardware device: the paired exchange was not run");
        let (mut caught, mut ran) = (false, 0);
        let le: Vec<(u32, u32)> = [0u32, 10, 31, 32, 33, 40, 63, 64].iter().map(|&k| (k, if k < 64 { k } else { 0 })).collect();
        let gt: Vec<(u32, u32)> = [0u32, 1, 20, 32, 33, 64].iter().map(|&k| (k, 0)).collect();
        for emitted in [false, true] {
            for (cmp, table) in [(V_CMP_LE_U32, &le), (V_CMP_GT_U32, &gt)] {
                let cases: Vec<[u32; 4]> = table.iter().map(|&(k, _)| [k, 0, 0, 0]).collect();
                let what = format!("compare {cmp:#x}, emitted {emitted}");
                let (on, _) = exchange_pair_cs(cmp, Some((true, false)), emitted);
                let (off, _) = exchange_pair_cs(cmp, Some((false, false)), emitted);
                if on.dxil == off.dxil {
                    // (this form of the program asks no other half twice: nothing to compare)
                    eprintln!("exchange_pair: {what}: the form has no paired exchange");
                    continue;
                }
                let two = run(&host, &off, &cases, None).unwrap_or_else(|e| panic!("{what}: {e}"));
                let one = run(&host, &on, &cases, None).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(one, two, "{what}: one exchange of two words against two exchanges");
                ran += 1;
                let (planted, _) = exchange_pair_cs(cmp, Some((true, true)), emitted);
                let p = run(&host, &planted, &cases, None).unwrap_or_else(|e| panic!("{what}: {e}"));
                caught |= p != two;
            }
        }
        assert!(ran > 0, "no form with a paired exchange was run");
        assert!(caught, "the planted exchange was not caught");
    }

    /// `v0 = v1 * v2 + v3` fused, as `v_fma_f32 v0, v1, v2, v3` or (`fmac`) as
    /// `v_mov_b32 v0, v3; v_fmac_f32 v0, v1, v2`, with `LARP_FMA_SPLIT` as given (`None`:
    /// as the environment has it, unset in a test run; else (on, its planted wrong form)):
    /// the translation and what its module holds.
    fn fma_cs(fmac: bool, switch: Option<(bool, bool)>) -> (HostShader, super::super::bitcode::census::Census) {
        use super::super::ports::{TEST_FMA_SPLIT, with_fma_split};
        let body: Vec<u32> = if fmac {
            vec![vop1(0x001, 0, vgpr(3)), vop2(0x2b, 0, 2, vgpr(1))]
        } else {
            vec![0x35 << 26 | 0x14b << 16, (vgpr(3) as u32) << 18 | (vgpr(2) as u32) << 9 | vgpr(1) as u32]
        };
        let s = match switch {
            Some((on, plant)) => with_fma_split(on, plant, || build_valu_cs(&body)),
            None => {
                let was = TEST_FMA_SPLIT.replace(None);
                let s = build_valu_cs(&body);
                TEST_FMA_SPLIT.set(was);
                s
            }
        };
        (s, super::super::bitcode::census::take().expect("a module was finished"))
    }

    /// `LARP_FMA_SPLIT` off (the default) leaves both fused multiply-adds byte for byte as
    /// they were; on, each is one instruction more (a multiply and an add for one `FMad`);
    /// the planted form (the product alone) is another program.
    #[test]
    fn fma_split_off_is_byte_identical_and_on_is_a_multiply_and_an_add() {
        for fmac in [false, true] {
            let (unset, _) = fma_cs(fmac, None);
            let (off, was) = fma_cs(fmac, Some((false, false)));
            assert_eq!(off.dxil, unset.dxil, "fmac {fmac}: the switch off is not the translation without it");
            let (on, now) = fma_cs(fmac, Some((true, false)));
            assert_ne!(on.dxil, off.dxil, "fmac {fmac}: the switch does not reach the multiply-add");
            assert_eq!(now.insts, was.insts + 1, "fmac {fmac}: {} instructions, {} before", now.insts, was.insts);
            let (planted, _) = fma_cs(fmac, Some((true, true)));
            assert_ne!(planted.dxil, on.dxil, "fmac {fmac}: the planted form is the real one");
        }
    }

    /// `LARP_FMA_SPLIT` on the devices: with it the sum is the product rounded, then the
    /// sum rounded (IEEE, what the two instructions say: no driver may fuse them), for
    /// operands where one rounding and two differ; the planted form (the addend left out)
    /// is caught. What `FMad` (the default) gives on each device is printed, not asserted:
    /// a driver may fuse it or not.
    #[test]
    fn fma_split_rounds_the_product_before_the_sum() {
        // (a, b, c): a * b + c rounded once is not the product rounded plus c rounded.
        let cases: [[u32; 4]; 4] = [
            // (1 + 2^-13)^2 - (1 + 2^-12): 2^-26 fused, 0 in two steps
            [0x3f80_0400, 0x3f80_0400, 0xbf80_0800, 0],
            // 3 * (1/3 rounded) - 1: 2^-25 fused, 0 in two steps
            [0x4040_0000, 0x3eaa_aaab, 0xbf80_0000, 0],
            // exact either way: 1.5 * 2 + 0.25
            [0x3fc0_0000, 0x4000_0000, 0x3e80_0000, 0],
            // 1e8 * 1.0000001 - 1e8
            [0x4cbe_bc20, 0x3f80_0001, 0xccbe_bc20, 0],
        ];
        let two_steps = |c: [u32; 4]| (f32::from_bits(c[0]) * f32::from_bits(c[1]) + f32::from_bits(c[2])).to_bits();
        let fused = |c: [u32; 4]| f32::from_bits(c[0]).mul_add(f32::from_bits(c[1]), f32::from_bits(c[2])).to_bits();
        assert!(cases.iter().filter(|&&c| two_steps(c) != fused(c)).count() >= 2, "no case tells one rounding from two");
        for fmac in [false, true] {
            let (on, _) = fma_cs(fmac, Some((true, false)));
            run_cases(&on, &cases, |backend, case, got| {
                assert_eq!(got, two_steps(case), "{backend}, fmac {fmac}, {case:08x?}: not the product rounded, then the sum");
            });
            let (planted, _) = fma_cs(fmac, Some((true, true)));
            let mut caught = false;
            run_cases(&planted, &cases, |_, case, got| caught |= got != two_steps(case));
            assert!(caught, "fmac {fmac}: the planted form was not caught");
            let (off, _) = fma_cs(fmac, Some((false, false)));
            let mut seen = Vec::new();
            run_cases(&off, &cases, |backend, case, got| {
                seen.push(format!("{backend} {}", if got == fused(case) && got != two_steps(case) { "fused" } else if got == two_steps(case) { "two steps (or the same)" } else { "neither" }));
            });
            eprintln!("fma_split: FMad (default), fmac {fmac}: {seen:?}");
        }
    }

    /// `v0 = v1 * v2 + v3` as the console's fused `v_fma_f32` (`kind` 0), its fused
    /// `v_mov_b32 v0, v3; v_fmac_f32 v0, v1, v2` (1) or its `v_mad_f32`, which it does not
    /// fuse (2), with `LARP_FMA_PRECISE` as given (`None`: as the environment has it, unset
    /// in a test run; else (on, its planted wrong form)) and `LARP_FAST_FP` on or off;
    /// `LARP_FMA_SPLIT` off.
    fn fma_precise_cs(kind: u8, precise: Option<(bool, bool)>, fast: bool) -> HostShader {
        use super::super::ports::{TEST_FMA_PRECISE, with_fast_fp, with_fma_precise, with_fma_split};
        let vop3 = |op: u32| vec![0x35 << 26 | op << 16, (vgpr(3) as u32) << 18 | (vgpr(2) as u32) << 9 | vgpr(1) as u32];
        let body: Vec<u32> = match kind {
            0 => vop3(0x14b),
            1 => vec![vop1(0x001, 0, vgpr(3)), vop2(0x2b, 0, 2, vgpr(1))],
            _ => vop3(0x141),
        };
        let build = || with_fma_split(false, false, || with_fast_fp(fast, false, || build_valu_cs(&body)));
        match precise {
            Some((on, plant)) => with_fma_precise(on, plant, build),
            None => {
                let was = TEST_FMA_PRECISE.replace(None);
                let s = build();
                TEST_FMA_PRECISE.set(was);
                s
            }
        }
    }

    /// `LARP_FMA_PRECISE` off (the default) leaves the translation byte for byte as it
    /// was. On, every `FMad` of the console's fused multiply-adds carries `!dx.precise`
    /// with the node `!{i32 1}` (as `dxc -dumpbin` lists it), no other instruction does,
    /// the instructions are the same in number and the module validates. The console's
    /// `v_mad_f32` (not fused) is a multiply and an add either way: unchanged without
    /// `LARP_FAST_FP`, and with it the pair loses its `fast` flags only under the switch.
    #[test]
    fn fma_precise_off_is_byte_identical_and_on_marks_the_fused_multiply_adds_alone() {
        let dump = |s: &HostShader| super::super::xcost_tests::disassemble(&s.dxil);
        // (FMad calls, those of them marked, every line with a mark)
        let marks = |text: &str| {
            let fmad = |l: &&str| l.contains("@dx.op.tertiary.f32(i32 46");
            (
                text.lines().filter(fmad).count(),
                text.lines().filter(fmad).filter(|l| l.contains(", !dx.precise !")).count(),
                text.lines().filter(|l| l.contains("!dx.precise")).count(),
            )
        };
        for kind in 0..2 {
            let unset = fma_precise_cs(kind, None, false);
            let off = fma_precise_cs(kind, Some((false, false)), false);
            assert_eq!(off.dxil, unset.dxil, "kind {kind}: the switch off is not the translation without it");
            let on = fma_precise_cs(kind, Some((true, false)), false);
            assert_ne!(on.dxil, off.dxil, "kind {kind}: the switch does not reach the multiply-add");
            validate_dxil(&on.dxil, "LARP_FMA_PRECISE");
            let (was, now) = (dump(&off), dump(&on));
            let (fmads, marked, all) = marks(&was);
            assert!(fmads >= 1 && marked == 0 && all == 0, "kind {kind}: off holds {fmads} FMad, {marked} marked, {all} marks");
            assert_eq!(marks(&now), (fmads, fmads, fmads), "kind {kind}: (FMad, marked FMad, marks) with the switch on");
            // the node the mark names is `!{i32 1}`
            let node = now.split(", !dx.precise !").nth(1).expect("a mark");
            let node: String = node.chars().take_while(char::is_ascii_digit).collect();
            assert!(now.lines().any(|l| l.trim() == format!("!{node} = !{{i32 1}}")), "kind {kind}: the mark's node !{node} is not !{{i32 1}}");
            // the same instructions but for the mark
            let strip = |t: &str| -> Vec<String> {
                t.lines().filter(|l| l.contains(" = ") && !l.starts_with('!')).map(|l| l.replace(&format!(", !dx.precise !{node}"), "")).collect()
            };
            assert_eq!(strip(&now).len(), strip(&was).len(), "kind {kind}: the instructions are not the same in number");
        }
        // The multiply-add the console does not fuse: no FMad, the same bytes without LARP_FAST_FP.
        let (off, on) = (fma_precise_cs(2, Some((false, false)), false), fma_precise_cs(2, Some((true, false)), false));
        assert_eq!(marks(&dump(&off)).0, 0, "v_mad_f32 is an FMad: the wrong kind");
        assert_eq!(on.dxil, off.dxil, "v_mad_f32 changed under the switch without LARP_FAST_FP");
        // With LARP_FAST_FP its product and sum are `fast` (the driver may fuse them); under the switch they are not.
        let fast = |s: &HostShader| dump(s).lines().filter(|l| l.contains(" = fmul fast float ") || l.contains(" = fadd fast float ")).count();
        let (off, on) = (fma_precise_cs(2, Some((false, false)), true), fma_precise_cs(2, Some((true, false)), true));
        assert!(fast(&off) >= 2, "LARP_FAST_FP gives v_mad_f32's pair no flags: nothing to keep ({})", fast(&off));
        assert_eq!(fast(&on), fast(&off) - 2, "the switch does not keep v_mad_f32's product and sum without fast flags");
        validate_dxil(&on.dxil, "LARP_FMA_PRECISE with LARP_FAST_FP");
    }

    /// `LARP_FMA_PRECISE` on the devices: the marked `FMad` of the console's fused
    /// multiply-adds gives one rounding (the console's value) on the card, for operands
    /// where one rounding and two differ, and each device treats every marked one alike
    /// (D3D's rule for a precise `mad`). The planted form (a multiply then an add) is caught
    /// on the card. What the software device does is printed: it may round twice, alike.
    /// What the unmarked `FMad` (the default) gives is in `fma_split`'s test.
    #[test]
    fn fma_precise_is_one_rounding_on_the_card() {
        // (a, b, c) as in `fma_split_rounds_the_product_before_the_sum`.
        let cases: [[u32; 4]; 4] = [
            [0x3f80_0400, 0x3f80_0400, 0xbf80_0800, 0],
            [0x4040_0000, 0x3eaa_aaab, 0xbf80_0000, 0],
            [0x3fc0_0000, 0x4000_0000, 0x3e80_0000, 0],
            [0x4cbe_bc20, 0x3f80_0001, 0xccbe_bc20, 0],
        ];
        let two_steps = |c: [u32; 4]| (f32::from_bits(c[0]) * f32::from_bits(c[1]) + f32::from_bits(c[2])).to_bits();
        let fused = |c: [u32; 4]| f32::from_bits(c[0]).mul_add(f32::from_bits(c[1]), f32::from_bits(c[2])).to_bits();
        let telling = cases.iter().filter(|&&c| two_steps(c) != fused(c)).count();
        assert!(telling >= 2, "no case tells one rounding from two");
        // per device: (cases that came out fused, in two steps, as neither) over both forms
        let mut kinds: std::collections::BTreeMap<String, [usize; 3]> = Default::default();
        for kind in 0..2 {
            let on = fma_precise_cs(kind, Some((true, false)), false);
            run_cases(&on, &cases, |backend, case, got| {
                if fused(case) == two_steps(case) {
                    assert_eq!(got, fused(case), "{backend}, kind {kind}, {case:08x?}: an exact sum is wrong");
                    return;
                }
                let n = kinds.entry(backend.to_owned()).or_default();
                n[if got == fused(case) { 0 } else if got == two_steps(case) { 1 } else { 2 }] += 1;
            });
            let planted = fma_precise_cs(kind, Some((true, true)), false);
            let mut caught = false;
            run_cases(&planted, &cases, |backend, case, got| caught |= backend == "hardware" && got != fused(case));
            assert!(caught || !kinds.contains_key("hardware"), "kind {kind}: the planted two roundings were not caught on the card");
        }
        eprintln!("fma_precise: marked FMad per device (fused, two steps, neither): {kinds:?}");
        for (backend, n) in &kinds {
            assert_eq!(n[2], 0, "{backend}: a marked FMad is neither one rounding nor two");
            assert!(n[0] == 0 || n[1] == 0, "{backend}: marked FMad are not treated alike ({} fused, {} in two steps)", n[0], n[1]);
        }
        if let Some(n) = kinds.get("hardware") {
            assert_eq!(n[0], 2 * telling, "the card does not fuse a marked FMad: LARP_FMA_PRECISE does not give the console's one rounding here");
        }
    }

    /// `v_mul_f32 v0, v1, v2; v_add_f32 v0, v0, v3` (`plain`: `v_mov_b32 v0, v1` alone, no
    /// float arithmetic), with `LARP_FAST_FP` as given (`None`: as the environment has it,
    /// unset in a test run).
    fn fast_fp_cs(plain: bool, switch: Option<bool>) -> HostShader {
        use super::super::ports::{TEST_FAST_FP, with_fast_fp};
        let body: Vec<u32> = if plain { vec![vop1(0x001, 0, vgpr(1))] } else { vec![vop2(0x08, 0, 2, vgpr(1)), vop2(0x03, 0, 3, vgpr(0))] };
        match switch {
            Some(on) => with_fast_fp(on, false, || build_valu_cs(&body)),
            None => {
                let was = TEST_FAST_FP.replace(None);
                let s = build_valu_cs(&body);
                TEST_FAST_FP.set(was);
                s
            }
        }
    }

    /// `LARP_FAST_FP` off (the default) leaves the program byte for byte as it was; on, the
    /// product and the sum carry the flags (another program, which the validator takes
    /// where it loads and both devices run: exact operands give the exact sum), and a
    /// program with no float arithmetic is the same bytes on and off (the negative control:
    /// the switch changes only what it gives flags). The cone the outputs keep strict and
    /// its planted form are `bitcode/fastfp.rs`'s tests.
    #[test]
    fn fast_fp_off_is_byte_identical_and_on_flags_the_product_and_the_sum() {
        let unset = fast_fp_cs(false, None);
        let off = fast_fp_cs(false, Some(false));
        assert_eq!(off.dxil, unset.dxil, "the switch off is not the translation without it");
        let on = fast_fp_cs(false, Some(true));
        assert_ne!(on.dxil, off.dxil, "the switch does not reach the product and the sum");
        assert_eq!(fast_fp_cs(true, Some(true)).dxil, fast_fp_cs(true, Some(false)).dxil, "a program with no float arithmetic changed");
        // 1.5 * 2 + 0.25 and 3 * 0.5 + 1: exact however they are computed.
        let cases = [[0x3fc0_0000, 0x4000_0000, 0x3e80_0000, 0], [0x4040_0000, 0x3f00_0000, 0x3f80_0000, 0]];
        run_cases(&on, &cases, |backend, case, got| {
            let want = (f32::from_bits(case[0]) * f32::from_bits(case[1]) + f32::from_bits(case[2])).to_bits();
            assert_eq!(got, want, "{backend}, {case:08x?}");
        });
    }

    /// A wave64 program on a wave32 host, in a group of one console wave and of two: each
    /// console wave is two host waves, and such programs go through the forms of their own
    /// (`emit_forms`), so the skip is not taken wave-wide. Each lane keeps its own descriptor
    /// (non-uniform), nothing is asked of the retry, and the program is still translated.
    #[test]
    fn a_wave64_join_split_across_wave32_halves_falls_back_to_non_uniform() {
        for threads in [64, 128] {
            let (handles, widened) = translated(&per_lane_skip64(), threads, true, true);
            assert_eq!(widened, 0, "{threads} threads: {handles:?}");
            assert!(all_non_uniform(&handles), "{threads} threads: {handles:?}");
        }
    }

    /// [`per_lane_skip`] where the skip is not taken wave-wide (the form after the retry
    /// failed): each lane's own descriptor, a non-uniform handle, and still a translation.
    #[test]
    fn a_descriptor_joined_after_a_skip_left_per_lane_falls_back_to_non_uniform() {
        let (handles, widened) = lower::with_split_joins(|| handles_of(&per_lane_skip()));
        assert_eq!(widened, 0, "{handles:?}");
        assert!(all_non_uniform(&handles), "{handles:?}");
    }

    /// The same join after a branch on SCC of a scalar compare: the whole wave goes one way;
    /// uniform, nothing asked.
    #[test]
    fn a_descriptor_joined_after_a_scalar_branch_stays_uniform() {
        let mut body = vec![
            // s_cmp_eq_u32 s0, 0
            0xBF00_0000 | 0x06 << 16 | 128 << 8,
            // s_cbranch_scc0 over the load
            0xBF80_0000 | 4 << 16 | 2,
        ];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 0, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// [`per_lane_skip`] with another scalar the region writes (`s12`) read past the join: with
    /// the skip the wave's, every lane holds the wave's `s12` as on the console; uniform.
    #[test]
    fn a_descriptor_joined_beside_another_escaping_scalar_is_uniform_once_the_skip_is_the_waves() {
        let mut body = vec![s_mov_b32(12, 128), v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(3)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([s_mov_b32(12, 133), s_or_exec(20), vop1(0x001, 0, sgpr(12))]);
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// [`per_lane_skip`] taken by `s_cbranch_execnz` (the region runs only when no lane is left
    /// in the mask): wave-wide too, uniform.
    #[test]
    fn a_descriptor_joined_after_an_execnz_skip_is_uniform_once_the_skip_is_the_waves() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), 0xBF80_0000 | 9 << 16 | 2];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec(20));
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A one-group console compute program of 32 threads (wave32) with two raw buffer views in
    /// its table, at table bytes 0 and 32 (`s4` the table, `s0..s3` root constants): `s[8:11]`
    /// holds the first view's descriptor, then `body` runs. Translated as `emit` does, and
    /// validated where `dxil.dll` is.
    fn build_two_view_cs(body: &[u32]) -> HostShader {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(body);
        words.push(S_ENDPGM);
        let used = |at: u32| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: at,
            lower_bound: at / 8,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
            ],
            used: vec![used(0), used(8)],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        // (as `emit` translates it, its retries included)
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// A device as [`device`] makes it, with the debug layer and GPU-based validation on when
    /// `LARP_TEST_GBV` is set: then an error if either cannot be turned on or the device has no
    /// info queue (no debug layer on it), rather than a device without them.
    fn checked_device(warp: bool) -> Result<Host, String> {
        let gbv = std::env::var_os("LARP_TEST_GBV").is_some();
        if gbv {
            // SAFETY: a plain D3D12 call with a valid out pointer, before any device is made.
            unsafe {
                let mut debug: Option<ID3D12Debug1> = None;
                D3D12GetDebugInterface(&mut debug)
                    .map_err(|e| format!("LARP_TEST_GBV: no debug interface: {}", e.message()))?;
                let d = debug.ok_or("LARP_TEST_GBV: no ID3D12Debug1 for GPU-based validation")?;
                d.EnableDebugLayer();
                d.SetEnableGPUBasedValidation(true);
            }
        }
        let host = device(warp)?;
        if gbv {
            host.device
                .cast::<ID3D12InfoQueue>()
                .map_err(|e| format!("LARP_TEST_GBV: the device has no info queue: {}", e.message()))?;
        }
        Ok(host)
    }

    /// Forgets the debug layer's stored messages on `host`'s device.
    fn clear_debug_messages(host: &Host) {
        if let Ok(queue) = host.device.cast::<ID3D12InfoQueue>() {
            // SAFETY: a plain call on a live info queue.
            unsafe { queue.ClearStoredMessages() };
        }
    }

    /// The debug layer's stored messages on `host`'s device (none without it), each with its
    /// severity (`D3D12_MESSAGE_SEVERITY`: 0 corruption, 1 error, 2 warning, 3 info, 4 message).
    /// An error if the device has no info queue (no debug layer).
    fn debug_messages(host: &Host) -> Result<Vec<(i32, String)>, String> {
        let queue = host.device.cast::<ID3D12InfoQueue>().map_err(|e| format!("no info queue: {}", e.message()))?;
        let mut out = Vec::new();
        // SAFETY: the message is read into a buffer of the length the queue reports.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut len = 0usize;
                let _ = queue.GetMessage(i, None, &mut len);
                let mut buffer = vec![0u64; len.div_ceil(8)];
                let m = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(m), &mut len).is_ok() {
                    let m = &*m;
                    let b = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength.saturating_sub(1));
                    out.push((m.Severity.0, String::from_utf8_lossy(b).into_owned()));
                }
            }
        }
        Ok(out)
    }

    /// Runs `shader` (from [`build_two_view_cs`]) as one group of 32 threads on `host`, the
    /// table's first view the raw buffer view of bytes 0..256 of a buffer (heap slot 0), the
    /// second that of bytes 256..512 (slot 1); the table's list (t252) names them. The buffer's
    /// 128 dwords after the run.
    fn run_two_views(host: &Host, shader: &HostShader) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the list's resources
        // outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(|e| e.to_string())?;
            let target = buffer(device, 512, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, 512, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            // (the root signature indexes the sampler heap too: one must be bound)
            let samplers: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            for k in 0..2u64 {
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 64 * k,
                            NumElements: 64,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k as usize * step };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            // the table's list: the descriptor at table byte b is the view at the slot in dword b / 32
            let lists = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            lists.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 256);
            p.cast::<u32>().add(1).write(1);
            lists.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone()), Some(samplers.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::SLOT_TABLES => list.SetComputeRootShaderResourceView(param, lists.GetGPUVirtualAddress()),
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            let mut ud = vec![0u32; dwords];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) | (RootType::Table, 1) => 0,
                    (RootType::Other(crate::emit::USER_ZERO), 0) => 0,
                    other => return Err(format!("unexpected user data {other:?}")),
                };
            }
            list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&back, 0, &target, 0, 512);
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatch did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(p.cast::<u32>(), 128).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// Lanes 0..7 of a wave of 32 load the table's second descriptor in a region the others
    /// skip (`s_and_saveexec` of `v_cmp_gt_u32 8, v0`, `s_cbranch_execz`), and after the join
    /// every lane stores 1 at byte `4 * (lane + 1)` through `s[8:11]`. On the console the
    /// region's scalar load runs once for the wave, so every lane stores through the second
    /// view. Per backend (hardware, WARP): the view each lane stored through. With
    /// `LARP_TEST_GBV` (the debug layer and GPU-based validation) the hardware backend must run
    /// and the debug layer must report no corruption, error or warning; WARP may refuse the
    /// console's wave size.
    #[test]
    fn lanes_that_skipped_a_region_store_through_the_descriptor_it_loaded() {
        let gbv = std::env::var_os("LARP_TEST_GBV").is_some();
        const VCC_LO: u32 = 106;
        const EXEC_LO: u32 = 126;
        let body = [
            // v_cmp_gt_u32 vcc_lo, 8, v0
            0x7C00_0000 | 0xC4 << 17 | (128 + 8),
            // s_mov_b32 s13, 32
            s_mov_b32(13, 128 + 32),
            // s_and_saveexec_b32 s20, vcc_lo
            0xBE80_0000 | 20 << 16 | 0x3C << 8 | VCC_LO,
            // s_cbranch_execz over the load
            0xBF80_0000 | 8 << 16 | 2,
            // s_load_dwordx4 s[8:11], s[4:5], s13 (the table's second descriptor)
            s_load_dwordx4_at(8, 4, 13)[0],
            s_load_dwordx4_at(8, 4, 13)[1],
            // s_or_b32 exec_lo, exec_lo, s20
            0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | 20 << 8 | EXEC_LO,
            // v_lshlrev_b32 v1, 2, v0; v_add_nc_u32 v1, 4, v1; v_mov_b32 v2, 1
            0x1A << 25 | 1 << 17 | (128 + 2), // (vsrc1 v0: 0 in bits 9..17)
            0x25 << 25 | 1 << 17 | 1 << 9 | (128 + 4),
            vop1(0x001, 2, 128 + 1),
            // buffer_store_dword v2, v1, s[8:11], 0 offen
            0x38 << 26 | 0x1C << 18 | 1 << 12,
            0x80 << 24 | (8 >> 2) << 16 | 2 << 8 | 1,
        ];
        let shader = build_two_view_cs(&body);
        let mut wrong = Vec::new();
        let mut ran = Vec::new();
        let mut skipped = Vec::new();
        for (backend, warp) in [("hardware", false), ("WARP", true)] {
            let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
            let host = match checked_device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("{backend}: no device: {e}");
                    skipped.push(format!("{backend}: no device: {e}"));
                    continue;
                }
            };
            // (what the debug layer said of making the device, such as CheckFeatureSupport being
            // superseded under the Agility SDK, is not this program's)
            clear_debug_messages(&host);
            // (WARP's waves are not of 32 lanes: a pipeline that keeps the console's wave of 32
            // is refused there)
            if let Err(e) = host.compute_pipeline(&shader) {
                eprintln!("{backend}: no pipeline: {e}");
                skipped.push(format!("{backend}: no pipeline: {e}"));
                continue;
            }
            let got = run_two_views(&host, &shader);
            let messages = match debug_messages(&host) {
                Ok(messages) => messages,
                Err(e) if gbv => panic!("{backend}: LARP_TEST_GBV: {e}"),
                Err(_) => Vec::new(),
            };
            for (severity, m) in messages {
                eprintln!("{backend} debug layer ({severity}): {m}");
                if gbv && severity <= 2 {
                    wrong.push(format!("{backend}: debug layer message of severity {severity}: {m}"));
                }
            }
            ran.push(backend);
            let words = match got {
                Ok(words) => words,
                Err(e) => panic!("{backend}: {e}"),
            };
            let by: Vec<char> = (0..32)
                .map(|lane| match (words[lane + 1], words[64 + lane + 1]) {
                    (0, 1) => 'B',
                    (1, 0) => 'A',
                    (0, 0) => '-',
                    _ => '?',
                })
                .collect();
            let by: String = by.into_iter().collect();
            eprintln!("{backend}: lanes 0..31 stored through {by}");
            if by != "B".repeat(32) {
                wrong.push(format!("{backend}: a lane that skipped the region stored through another view: {by}"));
            }
        }
        if gbv {
            assert!(ran.contains(&"hardware"), "LARP_TEST_GBV: the hardware backend did not run ({})", skipped.join("; "));
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// MUBUF `buffer_atomic_add` (0x32) or `buffer_atomic_cmpswap` (0x31)
    /// `vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen]`, returning the memory's
    /// value with `glc`.
    const fn buffer_atomic(op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool, glc: bool) -> [u32; 2] {
        let [w0, w1] = mubuf(op, vdata, vaddr, srsrc, idxen, 0);
        [w0 | (glc as u32) << 14, w1]
    }

    /// A buffer atomic (`op`) through a view picked from the heap, at
    /// element 1 of the slot in root constant 3, or at byte 0 of the
    /// table's raw view (`heap` false): the `dx.op` calls and handles it
    /// emits.
    fn atomic_ops(op: u8, heap: bool) -> Vec<String> {
        // s7 = 0 (the heap's high dword), v5 = 1 (the element), v0 = 7, v1 = 3.
        let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 129), vop1(0x001, 0, 135), vop1(0x001, 1, 131)];
        let srsrc = if heap {
            body.extend(s_load_dwordx4_at(12, 6, 3));
            12
        } else {
            8
        };
        body.extend(buffer_atomic(op, 0, 5, srsrc, heap, true));
        let (_, ops) = super::super::shader::recording(|| build_cs(&body, heap));
        ops
    }

    fn after<'a>(ops: &'a [String], handle: &str) -> Vec<&'a str> {
        let at = ops.iter().position(|o| o == handle).unwrap_or_else(|| panic!("no {handle} in {ops:?}"));
        ops[at + 1..].iter().map(String::as_str).collect()
    }

    /// An atomic through a view the program picks from the heap is a typed
    /// one at the element where the host's table marks the slot's view as
    /// one of a 32-bit integer format (a typed view on the host, unsigned
    /// or signed as the table says), raw
    /// elsewhere; one through the table's view stays raw alone.
    #[test]
    fn heap_atomics_go_typed_through_integer_views_and_raw_elsewhere() {
        for (op, name) in [(0x32, "atomicBinOp.i32"), (0x31, "atomicCompareExchange.i32")] {
            let ops = atomic_ops(op, true);
            for handle in ["handle 0x100a 0x105", "handle 0x100a 0x104"] {
                let typed = after(&ops, handle);
                assert_eq!(typed.iter().find(|o| o.starts_with("atomic")), Some(&name), "{handle}: {ops:?}");
            }
            assert_eq!(ops.iter().filter(|o| *o == name).count(), 3, "two typed and a raw {name}: {ops:?}");
            assert!(ops.iter().any(|o| o == "handle 0x100b 0x0"), "the raw handle: {ops:?}");

            let ops = atomic_ops(op, false);
            assert!(!ops.iter().any(|o| o.starts_with("handle 0x100a")), "no typed handle: {ops:?}");
            assert_eq!(ops.iter().filter(|o| *o == name).count(), 1, "{ops:?}");
        }
    }

    #[test]
    fn scoped_reachability_witness() {
        let plain: Vec<u32> = Vec::new();
        let skip32 = per_lane_skip();
        let skip64 = per_lane_skip64();
        // `v_mbcnt_lo_u32_b32 v1, -1, 0`: crosses 32-lane halves so wave64>32 on a
        // wave32 host enters split-wave lowering and calls `own_bits::find`.
        let cross_half = [0xD765_0001u32, 193 | (128 << 9)];
        let mut saw_own_positive = false;
        for wave64 in [false, true] {
            let skip = if wave64 { &skip64 } else { &skip32 };
            let bodies: [(&str, &[u32]); 3] = [
                ("plain", &plain),
                ("per_lane_skip", skip),
                ("cross_half", &cross_half),
            ];
            for threads in [32u32, 64, 128] {
                for host_wave32 in [false, true] {
                    for (label, body) in bodies {
                        super::super::own_bits::FIND_HITS.set(0);
                        super::super::alike::FIND_HITS.set(0);
                        lower::rayquery::SYNTHETIC_HITS.set(0);
                        let was = lower::TEST_HOST_WAVE32.replace(Some(host_wave32));
                        let _ = build_cs_with(body, false, [threads, 1, 1], wave64, true);
                        lower::TEST_HOST_WAVE32.set(was);

                        let program = NativeProgram {
                            stage: HwStage::Cs,
                            wave64,
                            vgprs: 8,
                            layout: Vec::new(),
                            used: Vec::new(),
                            io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [threads, 1, 1] }),
                            code: Vec::new(),
                        };
                        let gate13 = super::super::by_hash::tag13_gate(&program, host_wave32);
                        let own_hits = super::super::own_bits::FIND_HITS.get();
                        let alike_hits = super::super::alike::FIND_HITS.get();
                        let syn_hits = lower::rayquery::SYNTHETIC_HITS.get();
                        assert!(
                            own_hits == 0 || gate13,
                            "own_bits ran without tag 13 gate ({label}, wave64={wave64}, threads={threads}, host32={host_wave32})"
                        );
                        if own_hits > 0 {
                            saw_own_positive = true;
                        }
                        assert_eq!(alike_hits, 0, "alike ran for unlisted shader");
                        assert_eq!(syn_hits, 0, "synthetic ran for unlisted shader");
                    }
                }
            }
        }
        assert!(saw_own_positive, "expected at least one wave64>32 on wave32-host case to run own_bits::find");
    }

    fn build_native_fp16_cs(body: &[u32]) -> HostShader {
        let old = lower::TEST_NATIVE_FP16.replace(Some(true));
        let shader = build_valu_cs(body);
        lower::TEST_NATIVE_FP16.set(old);
        shader
    }

    #[test]
    fn native_fp16_keeps_f32_multiply_add_rounding() {
        // 1.5 x (1 + 2^-10) - 2^-24 lies below a half-precision midpoint.
        // FP32 rounds it to the midpoint, so the second round picks 0x3e02.
        let input = [[0x3e00_3e00, 0x3c01_3c01, 0x8001_8001, 0]];
        let programs: [(&[u32], u32); 3] = [
            // v_mov_b32 v0, v3; v_fmac_f16 v0, v1, v2
            (&[vop1(1, 0, vgpr(3)), vop2(0x36, 0, 2, vgpr(1))], 0x8001_3e02),
            // v_fma_f16 v0, v1, v2, v3
            (&[0xd74b_0000, 0x040e_0501], 0x0000_3e02),
            // v_pk_fma_f16 v0, v1, v2, v3 op_sel_hi:[1,1,1]
            (&[0xcc0e_4000, 0x1c0e_0501], 0x3e02_3e02),
        ];
        for (body, expected) in programs {
            let shader = build_native_fp16_cs(body);
            run_cases(&shader, &input, |backend, _, result| {
                assert_eq!(result, expected, "{backend}, {body:08x?}");
            });
        }
    }

    /// A finite half's value in units of 2^-24; none for an infinity or a NaN.
    fn half_units(h: u16) -> Option<i64> {
        let (e, m) = (i64::from(h >> 10 & 0x1F), i64::from(h & 0x3FF));
        if e == 31 {
            return None;
        }
        let mag = if e == 0 { m } else { (m | 0x400) << (e - 1) };
        Some(if h & 0x8000 != 0 { -mag } else { mag })
    }

    /// `x` rounded to nearest, ties to even, at `bits` significant bits and no finer than
    /// 2^`floor` of its units.
    fn round_units(x: i128, bits: u32, floor: u32) -> i128 {
        let mag = x.unsigned_abs();
        if mag == 0 {
            return 0;
        }
        let msb = 127 - mag.leading_zeros();
        let shift = (msb + 1).saturating_sub(bits).max(floor);
        if shift == 0 {
            return x;
        }
        let (q, rem, half) = (mag >> shift, mag & ((1 << shift) - 1), 1u128 << (shift - 1));
        let q = if rem > half || rem == half && q & 1 == 1 { q + 1 } else { q };
        let r = (q << shift) as i128;
        if x < 0 { -r } else { r }
    }

    /// The bits of the half whose value is `x` units of 2^-48 (`x` a half's value, not
    /// zero); an infinity past the largest half.
    fn half_of_units(x: i128) -> u16 {
        let mag = x.unsigned_abs() >> 24;
        let sign = if x < 0 { 0x8000 } else { 0 };
        let msb = 127 - mag.leading_zeros();
        if msb < 10 {
            return sign | mag as u16;
        }
        let e = msb - 9;
        if e < 31 { sign | (e as u16) << 10 | (mag >> (e - 1)) as u16 & 0x3FF } else { sign | 0x7C00 }
    }

    /// `a * b + c` of three finite halves, exactly, then (rounded once to a half: the
    /// console's fused multiply-add; rounded to an f32 and that to a half: the f32 `FMad`
    /// narrowed), to nearest even as IEEE 754 has it: an infinity past the largest half; a
    /// sum that is exactly zero is +0 unless the product and the addend are both -0, and
    /// one that rounds to zero keeps its sign. None for an operand that is not finite.
    fn half_fma_model(a: u16, b: u16, c: u16) -> Option<(u16, u16)> {
        let exact = i128::from(half_units(a)?) * i128::from(half_units(b)?) + (i128::from(half_units(c)?) << 24);
        let zero = if exact < 0 || exact == 0 && (a ^ b) & c & 0x8000 != 0 { 0x8000 } else { 0 };
        let bits = |r: i128| if r == 0 { zero } else { half_of_units(r) };
        Some((bits(round_units(exact, 11, 24)), bits(round_units(round_units(exact, 24, 0), 11, 24))))
    }

    /// The console's three fused f16 multiply-adds of `v1`, `v2`, `v3` into `v0`, each with
    /// what `v0` holds for a result half `r` and an addend `c`.
    fn half_fma_programs() -> [(&'static str, Vec<u32>, fn(u32, u32) -> u32); 3] {
        [
            // v_mov_b32 v0, v3; v_fmac_f16 v0, v1, v2
            ("v_fmac_f16", vec![vop1(1, 0, vgpr(3)), vop2(0x36, 0, 2, vgpr(1))], |r, c| c << 16 | r),
            // v_fma_f16 v0, v1, v2, v3
            ("v_fma_f16", vec![0xd74b_0000, 0x040e_0501], |r, _| r),
            // v_pk_fma_f16 v0, v1, v2, v3 op_sel_hi:[1,1,1]
            ("v_pk_fma_f16", vec![0xcc0e_4000, 0x1c0e_0501], |r, _| r << 16 | r),
        ]
    }

    /// `body` with native halves and `LARP_FMA_PRECISE` as given.
    fn half_fma_cs(body: &[u32], precise: bool) -> HostShader {
        super::super::ports::with_fma_precise(precise, false, || build_native_fp16_cs(body))
    }

    /// `LARP_FMA_PRECISE` with native halves: the console's fused f16 multiply-adds are a
    /// half `FMad` marked precise (and nothing else is marked), no f32 `FMad` is left, the
    /// module validates; off, the bytes are the translation's without the switch.
    #[test]
    fn fma_precise_makes_the_half_multiply_adds_one_marked_half_fmad() {
        for (name, body, _) in half_fma_programs() {
            let unset = build_native_fp16_cs(&body);
            let off = half_fma_cs(&body, false);
            assert_eq!(off.dxil, unset.dxil, "{name}: the switch off is not the translation without it");
            let on = half_fma_cs(&body, true);
            validate_dxil(&on.dxil, "LARP_FMA_PRECISE with native halves");
            let count = |s: &HostShader| {
                let text = super::super::xcost_tests::disassemble(&s.dxil);
                let n = |what: &str| text.lines().filter(|l| l.contains(what)).count();
                (n("@dx.op.tertiary.f32(i32 46"), n("@dx.op.tertiary.f16(i32 46"), n("!dx.precise !"))
            };
            let (f32s, halves, marks) = count(&off);
            assert!(f32s >= 1 && halves == 0 && marks == 0, "{name}: off holds {f32s} f32 FMad, {halves} half FMad, {marks} marks");
            assert_eq!(count(&on), (0, f32s, f32s), "{name}: (f32 FMad, half FMad, marks) with the switch on");
            // The same where the halves come from `LARP_F16_NATIVE=1` (the play launch's);
            // without native halves the f32 FMad stays, marked.
            use super::super::ports::with_fma_precise;
            use super::super::xcost::{F16_BITS, F16_NATIVE, Override};
            let with_form = |form: u8| {
                let _form = Override::set(form, false, 0);
                let was = lower::TEST_NATIVE_FP16.replace(Some(false));
                let s = with_fma_precise(true, false, || build_valu_cs(&body));
                lower::TEST_NATIVE_FP16.set(was);
                s
            };
            let narrowed = with_form(F16_NATIVE);
            validate_dxil(&narrowed.dxil, "LARP_FMA_PRECISE with LARP_F16_NATIVE=1");
            assert_eq!(count(&narrowed), (0, f32s, f32s), "{name}: (f32 FMad, half FMad, marks) with LARP_F16_NATIVE=1");
            assert_eq!(count(&with_form(F16_BITS)), (f32s, 0, f32s), "{name}: (f32 FMad, half FMad, marks) without native halves");
        }
    }

    /// `LARP_FMA_PRECISE` with native halves on the devices: each of the console's fused
    /// f16 multiply-adds gives the exact sum rounded ONCE to a half on the card, over
    /// operands where one rounding and the translation's two (f32, then f16) differ and
    /// over operands where they agree. The default form gives the two roundings there (the
    /// difference the test can tell; DC-NATIVE-1 measured it as 2 of 16,384 halves). What
    /// the software device gives is printed.
    #[test]
    fn fma_precise_rounds_the_half_multiply_adds_once_on_the_card() {
        // the known case: 1.5 x (1 + 2^-10) - 2^-24, just below a midpoint of two halves
        assert_eq!(half_fma_model(0x3e00, 0x3c01, 0x8001), Some((0x3e01, 0x3e02)), "the model");
        // Cases: operands in [1, 16) with a small addend (a product at a midpoint is then
        // moved off it by less than the f32 keeps), and operands of any size.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        let (mut telling, mut plain): (Vec<[u32; 4]>, Vec<[u32; 4]>) = Default::default();
        let both = |h: u16| u32::from(h) << 16 | u32::from(h);
        for round in 0..40_000_000u32 {
            if telling.len() >= 96 && plain.len() >= 96 {
                break;
            }
            let wide = round % 4 == 3;
            let (a, b, c) = if wide {
                (next() as u16, next() as u16, next() as u16)
            } else {
                (0x3c00 + (next() % 0x1000) as u16, 0x3c00 + (next() % 0x1000) as u16, (next() % 2 << 15) as u16 | (1 + next() % 0x40) as u16)
            };
            let Some((once, twice)) = half_fma_model(a, b, c) else { continue };
            let list = if once != twice { &mut telling } else { &mut plain };
            // (a third of the telling cases from operands of any size, when they turn up)
            if list.len() < 96 && (wide || list.len() < 64) {
                list.push([both(a), both(b), both(c), 0]);
            }
        }
        assert!(telling.len() >= 64, "{} cases tell one rounding from two", telling.len());
        // The edges: sums that are exactly zero (each sign of the product and the addend),
        // sums that round to a zero, to the least halves and at their ties, to the largest
        // half, past it (an infinity) and at the tie below it.
        let edges: [(u16, u16, u16, u16); 17] = [
            (0x3e00, 0x4000, 0xc200, 0x0000), // 1.5 x 2 - 3
            (0xbe00, 0x4000, 0x4200, 0x0000), // -1.5 x 2 + 3
            (0x8000, 0x3c00, 0x8000, 0x8000), // -0 x 1 - 0
            (0x8000, 0x3c00, 0x0000, 0x0000), // -0 x 1 + 0
            (0x0000, 0xbc00, 0x8000, 0x8000), // 0 x -1 - 0
            (0x0001, 0x0001, 0x0000, 0x0000), // 2^-48
            (0x8001, 0x0001, 0x0000, 0x8000), // -2^-48
            (0x0001, 0x3800, 0x0000, 0x0000), // 2^-25: a tie, to the even zero
            (0x8001, 0x3800, 0x8000, 0x8000), // -2^-25
            (0x0001, 0x3a00, 0x0000, 0x0001), // 0.75 x 2^-24
            (0x0003, 0x3800, 0x0000, 0x0002), // 1.5 x 2^-24: a tie, to the even
            (0x0001, 0x3800, 0x0001, 0x0002), // 2^-25 + 2^-24: a tie, to the even
            (0x7bff, 0x3c00, 0x0000, 0x7bff), // the largest half
            (0x7bff, 0x4000, 0x0000, 0x7c00), // twice it
            (0xfbff, 0x3c00, 0xe400, 0xfc00), // -(the largest half) - 1024: past it
            (0x7bff, 0x3c00, 0x4800, 0x7bff), // the largest half + 8: below the tie
            (0x7bff, 0x3c00, 0x4c00, 0x7c00), // the largest half + 16: the tie, to the even infinity
        ];
        for &(a, b, c, want) in &edges {
            assert_eq!(half_fma_model(a, b, c).map(|m| m.0), Some(want), "the model at {a:04x} x {b:04x} + {c:04x}");
            plain.push([both(a), both(b), both(c), 0]);
        }
        let cases: Vec<[u32; 4]> = telling.iter().chain(&plain).copied().collect();
        let model = |case: [u32; 4]| half_fma_model(case[0] as u16, case[1] as u16, case[2] as u16).expect("a case of the model");
        for (name, body, word) in half_fma_programs() {
            // per device: (one rounding, the two of the f32 form, neither) over the telling cases
            let mut kinds: std::collections::BTreeMap<String, [usize; 3]> = Default::default();
            let mut wrong = Vec::new();
            run_cases(&half_fma_cs(&body, true), &cases, |backend, case, got| {
                let (once, twice) = model(case);
                let c = case[2] & 0xFFFF;
                if once != twice {
                    let n = kinds.entry(backend.to_owned()).or_default();
                    n[if got == word(once.into(), c) { 0 } else if got == word(twice.into(), c) { 1 } else { 2 }] += 1;
                }
                if backend == "hardware" && got != word(once.into(), c) {
                    wrong.push(format!("{case:08x?}: {got:08x}, not {:08x}", word(once.into(), c)));
                }
            });
            eprintln!("fma_precise: {name} as a marked half FMad, telling cases per device (one rounding, two, neither): {kinds:?}");
            assert!(wrong.is_empty(), "{name}: the card does not give the exact sum rounded once in {} of {} cases: {:?}", wrong.len(), cases.len(), &wrong[..wrong.len().min(6)]);
            // the default form: two roundings on the card where they differ
            let mut twos = 0;
            run_cases(&half_fma_cs(&body, false), &cases, |backend, case, got| {
                let (once, twice) = model(case);
                twos += usize::from(backend == "hardware" && once != twice && got == word(twice.into(), case[2] & 0xFFFF));
            });
            assert!(twos == telling.len() || !kinds.contains_key("hardware"), "{name}: the default form gives two roundings in {twos} of {} telling cases: the test cannot tell the forms apart", telling.len());
        }
    }

    #[test]
    fn native_fp16_keeps_conversion_rounding_and_nan_bits() {
        let nearest = build_native_fp16_cs(&[vop1(0x00a, 0, vgpr(1))]);
        let toward_zero = build_native_fp16_cs(&[vop2(0x2f, 0, 2, vgpr(1))]);
        // The shaders read the first two words. The last two carry the expected
        // nearest-even result and the expected packed toward-zero result.
        let cases = [
            [0x3f80_1800, 0xbf80_1800, 0x3c01, 0xbc00_3c00],
            [0x3300_d959, 0xb300_d959, 0x0001, 0x8000_0000],
            [0x477f_f000, 0xc77f_f000, 0x7c00, 0xfbff_7bff],
            [0x7f80_0001, 0xffc0_1234, 0x7e00, 0xfe00_7e00],
        ];
        for (shader, expected) in [(&nearest, 2), (&toward_zero, 3)] {
            run_cases(shader, &cases, |backend, case, result| {
                assert_eq!(result, case[expected], "{backend}, {case:08x?}");
            });
        }
    }

    /// `LARP_FP16_NATIVE_CVT`: with native halves on an NVIDIA host, `v_cvt_f16_f32` is the
    /// host's `fptrunc` (no integer rounding left in the program), `v_cvt_pkrtz_f16_f32` that
    /// conversion stepped toward zero, and both give the console's
    /// bits on the hardware for every half's value, every midpoint between two halves and
    /// the f32s either side of it, both signs, the edges of a5 too, NaNs with their sign
    /// and payload. WARP is not run: its `fptrunc` rounds toward
    /// zero, and the switch is NVIDIA's only.
    #[test]
    fn a5b_native_f32_to_f16_rtne_matches_the_console_on_nvidia() {
        let prev = (
            lower::TEST_NATIVE_FP16.replace(Some(true)),
            lower::TEST_FP16_NATIVE_CVT.replace(Some(true)),
            lower::TEST_HOST_NVIDIA.replace(Some(true)),
        );
        let shader = build_valu_cs(&[vop1(0x00A, 0, 256 + 1)]);
        let rtz_shader = build_valu_cs(&[host_float_tests::vop2(0x2F, 0, 1, 256 + 1)]);
        // `LARP_FP16_NATIVE_CVT=fast`: the same, a NaN only a NaN of the host's making.
        let prev_fast = lower::TEST_FP16_FAST_NANS.replace(Some(true));
        let fast_shader = build_valu_cs(&[vop1(0x00A, 0, 256 + 1)]);
        let fast_rtz = build_valu_cs(&[host_float_tests::vop2(0x2F, 0, 1, 256 + 1)]);
        lower::TEST_FP16_FAST_NANS.set(prev_fast);
        lower::TEST_NATIVE_FP16.set(prev.0);
        lower::TEST_FP16_NATIVE_CVT.set(prev.1);
        lower::TEST_HOST_NVIDIA.set(prev.2);
        validate_dxil(&shader.dxil, "v_cvt_f16_f32 native");
        validate_dxil(&rtz_shader.dxil, "v_cvt_pkrtz_f16_f32 native");
        // The native forms are the shorter programs (no integer rounding left in them).
        let plain = build_valu_cs(&[vop1(0x00A, 0, 256 + 1)]);
        let plain_rtz = build_valu_cs(&[host_float_tests::vop2(0x2F, 0, 1, 256 + 1)]);
        assert!(shader.dxil.len() < plain.dxil.len(), "native RTNE {} vs {}", shader.dxil.len(), plain.dxil.len());
        assert!(rtz_shader.dxil.len() < plain_rtz.dxil.len(), "native RTZ {} vs {}", rtz_shader.dxil.len(), plain_rtz.dxil.len());
        // The f32 of half `h`'s value (finite, positive).
        let value = |h: u32| -> f32 {
            let (e, m) = (h >> 10, h & 0x3FF);
            if e == 0 { m as f32 * 2f32.powi(-24) } else { (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15) }
        };
        let mut xs: Vec<u32> = vec![
            0x0000_0000, 0x8000_0000, 0x0000_0001, 0x807F_FFFF, 0x3300_0000, 0x3380_0000, 0x33C0_0000,
            0x387F_E000, 0x3880_0000, 0x3F80_1000, 0x3F80_3000, 0x477F_EF00, 0x477F_F000, 0x4780_0000,
            0x5015_02F9, 0xD015_02F9, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFC0_0001, 0x7F80_0001,
        ];
        for h in 0..0x7BFFu32 {
            let mid = ((f64::from(value(h)) + f64::from(value(h + 1))) / 2.0) as f32;
            for x in [value(h).to_bits(), mid.to_bits() - 1, mid.to_bits(), mid.to_bits() + 1] {
                xs.push(x);
                if h % 5 == 0 {
                    xs.push(x | 0x8000_0000);
                }
            }
        }
        let cases: Vec<[u32; 4]> = xs.iter().map(|&x| [x, 0, 0, 0]).collect();
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(host) = device(false) else {
            eprintln!("no SM 6.6 hardware device; skipped");
            return;
        };
        // SAFETY: plain DXGI calls on the live device's adapter.
        let nvidia = unsafe {
            CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(host.device.GetAdapterLuid()))
                .and_then(|a| a.GetDesc1())
                .is_ok_and(|d| d.VendorId == 0x10de)
        };
        if !nvidia {
            eprintln!("not an NVIDIA card; skipped");
            return;
        }
        let got = run(&host, &shader, &cases, None).expect("hardware run");
        let mut bad = Vec::new();
        for ([x, ..], got) in cases.iter().zip(got) {
            let want = ref_f16_bits(*x, false);
            let same = got == want;
            if !same && bad.len() < 20 {
                bad.push(format!("f16({x:#010x}): got {got:#06x}, want {want:#06x}"));
            }
        }
        // Toward zero, both halves of `v_cvt_pkrtz_f16_f32 v0, v1, v1`.
        let got = run(&host, &rtz_shader, &cases, None).expect("hardware run");
        for ([x, ..], got) in cases.iter().zip(got) {
            let want = ref_f16_bits(*x, true);
            let want = want | want << 16;
            if got != want && bad.len() < 20 {
                bad.push(format!("RTZ pk f16({x:#010x}): got {got:#010x}, want {want:#010x}"));
            }
        }
        // Fast NaNs: every number as before; a NaN a NaN (of whatever sign and payload).
        assert!(fast_shader.dxil.len() < shader.dxil.len() && fast_rtz.dxil.len() < rtz_shader.dxil.len());
        let nan16 = |h: u32| h & 0x7C00 == 0x7C00 && h & 0x3FF != 0;
        let got = run(&host, &fast_shader, &cases, None).expect("hardware run");
        let got_rtz = run(&host, &fast_rtz, &cases, None).expect("hardware run");
        for (([x, ..], got), got_rtz) in cases.iter().zip(got).zip(got_rtz) {
            for (want, got, what) in [
                (ref_f16_bits(*x, false), got, "fast RTNE"),
                (ref_f16_bits(*x, true), got_rtz & 0xFFFF, "fast RTZ lo"),
                (ref_f16_bits(*x, true), got_rtz >> 16, "fast RTZ hi"),
            ] {
                let same = got == want || (nan16(want) && nan16(got));
                if !same && bad.len() < 20 {
                    bad.push(format!("{what} f16({x:#010x}): got {got:#06x}, want {want:#06x}"));
                }
            }
        }
        assert!(bad.is_empty(), "{} cases, mismatches:\n{}", cases.len(), bad.join("\n"));
    }

    #[test]
    fn native_fp16_arithmetic_matches_widened_edge_cases() {
        fn build(body: &[u32], native: bool) -> HostShader {
            let old = lower::TEST_NATIVE_FP16.replace(Some(native));
            let shader = build_valu_cs(body);
            lower::TEST_NATIVE_FP16.set(old);
            shader
        }

        // Edge-case pairs covering smallest subnormal (0x0001), normal/subnormal
        // boundary (0x03ff / 0x0400), signed zeros (+/-0), and halfway ties (RNE)
        // in both normal and subnormal ranges.
        let scalar_pairs: [(u16, u16); 16] = [
            (0x0001, 0x0001), // min subnormal + / - / * min subnormal
            (0x0001, 0x8001), // min subnormal cancellation & sign
            (0x0001, 0x3c00), // min subnormal with 1.0
            (0x0001, 0x4000), // min subnormal with 2.0
            (0x03ff, 0x0001), // max subnormal + min subnormal -> min normal
            (0x0400, 0x0001), // min normal - min subnormal -> max subnormal
            (0x0400, 0x3800), // min normal * 0.5 -> subnormal
            (0x03ff, 0x4000), // max subnormal * 2.0 -> normal
            (0x0000, 0x0000), // +0 and +0
            (0x8000, 0x8000), // -0 and -0
            (0x0000, 0x8000), // +0 and -0
            (0x8000, 0x3c00), // -0 with 1.0
            (0x3c00, 0xbc00), // 1.0 + (-1.0) -> +0
            (0x3c00, 0x1000), // 1.0 + 2^-11 (halfway tie to even -> 0x3c00)
            (0x3c01, 0x1000), // (1 + ulp) + 2^-11 (halfway tie to even -> 0x3c02)
            (0x0003, 0x3800), // 3*min_sub * 0.5 (subnormal halfway tie -> 0x0002)
        ];
        let scalar_cases: Vec<[u32; 4]> = scalar_pairs
            .iter()
            .map(|&(a, b)| [u32::from(a), u32::from(b), 0, 0])
            .collect();
        let packed_cases: Vec<[u32; 4]> = scalar_pairs
            .chunks_exact(2)
            .map(|chunk| {
                let a = u32::from(chunk[0].0) | (u32::from(chunk[1].0) << 16);
                let b = u32::from(chunk[0].1) | (u32::from(chunk[1].1) << 16);
                [a, b, 0, 0]
            })
            .collect();

        // Scalar ops: v_add_f16, v_sub_f16, v_subrev_f16, v_mul_f16
        let scalar_ops: [(&str, [u32; 1]); 4] = [
            ("v_add_f16", [vop2(0x32, 0, 2, vgpr(1))]),
            ("v_sub_f16", [vop2(0x33, 0, 2, vgpr(1))]),
            ("v_subrev_f16", [vop2(0x34, 0, 2, vgpr(1))]),
            ("v_mul_f16", [vop2(0x35, 0, 2, vgpr(1))]),
        ];
        // Packed ops: v_pk_add_f16, v_pk_mul_f16 (op_sel_hi:[1,1])
        let packed_ops: [(&str, [u32; 2]); 2] = [
            ("v_pk_add_f16", [0xcc0f_0000, 0x1802_0501]),
            ("v_pk_mul_f16", [0xcc10_0000, 0x1802_0501]),
        ];

        let programs: Vec<(&str, &[u32], &[[u32; 4]])> = scalar_ops
            .iter()
            .map(|(n, b)| (*n, b.as_slice(), scalar_cases.as_slice()))
            .chain(packed_ops.iter().map(|(n, b)| (*n, b.as_slice(), packed_cases.as_slice())))
            .collect();

        for (name, body, cases) in programs {
            let widened = build(body, false);
            let native = build(body, true);
            let sfi0 = |dxil: &[u8]| {
                let c = crate::dxbc::Container::parse(dxil).unwrap();
                let f = c.part(crate::dxbc::FourCC(*b"SFI0")).unwrap();
                u64::from_le_bytes(f.data.try_into().unwrap())
            };
            assert_eq!(sfi0(&widened.dxil) & 0x4_0000, 0, "{name}: widened must not require native fp16");
            assert_ne!(sfi0(&native.dxil) & 0x4_0000, 0, "{name}: native must require native fp16");

            let mut expected: Vec<(String, [u32; 4], u32)> = Vec::new();
            run_cases(&widened, cases, |backend, case, result| {
                expected.push((backend.to_string(), case, result));
            });
            let mut idx = 0usize;
            run_cases(&native, cases, |backend, case, result| {
                let (ref exp_backend, exp_case, exp_result) = expected[idx];
                idx += 1;
                assert_eq!(backend, exp_backend);
                assert_eq!(case, exp_case);
                assert_eq!(
                    result, exp_result,
                    "{name} on {backend} case={case:08x?}: native={result:#010x} != widened={exp_result:#010x}"
                );
            });
            assert_eq!(idx, expected.len());
        }
    }

    /// WAVE-TICKET on the device: one group of `threads` (x only) of a console wave64 program
    /// whose thread stores its logical id at dword 256 + id and, at dword 512 + id, the id of
    /// the lane one below in its row of 16 (`v_mov_b32_dpp row_shr:1`; -1 in a row's first
    /// lane), translated for waves of 32 with the WAVE-TICKET switches `switches` and the plant
    /// `plant`; run once on `host`: the buffer's dwords 256..768.
    fn wave_ticket_group(host: &Host, threads: u32, switches: (bool, bool, bool), plant: u8) -> Result<Vec<u32>, String> {
        // v5 = id, v6 = 4 * id, v7 = -1, then the lane below's id in the row
        let mut body = vec![vop1(0x01, 5, vgpr(0)), vop2(0x1A, 6, 5, 130), vop1(0x01, 7, 0xC1)];
        body.extend([vop1(0x01, 7, 0xFA), 5 | 0x111 << 8 | 0xF << 24 | 0xF << 28]);
        // buffer_store_dword v5 / v7, v6, s[8:11], 0 offen offset:1024 / 2048
        for (vdata, off) in [(5u8, 1024u16), (7, 2048)] {
            let [w0, w1] = mubuf(0x1C, vdata, 6, 8, false, off);
            body.extend([w0 | 1 << 12, w1]);
        }
        let was = (
            lower::TEST_HOST_WAVE32.replace(Some(true)),
            lower::TEST_WAVE_TICKET.replace(Some(switches)),
            lower::TEST_TICKET_PLANT.replace(plant),
        );
        let shader = build_cs_full(&body, false, [threads, 1, 1], true, false, None, |_| {});
        lower::TEST_HOST_WAVE32.set(was.0);
        lower::TEST_WAVE_TICKET.set(was.1);
        lower::TEST_TICKET_PLANT.set(was.2);
        run_group(host, &shader)
    }

    /// One group of `shader` (a program of [`build_cs_full`] that stores its lanes' results
    /// itself) run on `host`: the buffer's dwords 256..768 (0xA5A5A5A5 where nothing wrote).
    fn run_group(host: &Host, shader: &HostShader) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        const BYTES: u64 = 4096;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the list's resources
        // outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(|e| e.to_string())?;
            let target = buffer(device, BYTES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
            let sentinel = uploaded(device, &[0xA5u8; BYTES as usize])?;
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, BYTES, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: (BYTES / 4) as u32, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                },
            };
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            for k in 0..16 {
                device.CreateUnorderedAccessView(&target, None, Some(&uav), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k * step });
            }
            list.CopyBufferRegion(&target, 0, &sentinel, 0, BYTES);
            list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let mut scratch = Vec::new();
            for (k, &(_, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zeros.GetGPUVirtualAddress()),
                    1 => list.SetComputeRootShaderResourceView(param, zeros.GetGPUVirtualAddress()),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&back, 0, &target, 0, BYTES);
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatch did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(p.cast::<u32>().add(256), 512).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// What [`wave_ticket_group`] must give for a group of `threads`: each id once at its own
    /// dword (none past the group) and, beside it, the id one lane below in its row of 16 (-1
    /// in a row's first lane): `Err` with the first difference.
    fn wave_ticket_right(threads: u32, got: &[u32]) -> Result<(), String> {
        for id in 0..256u32 {
            let want = if id < threads { id } else { 0xA5A5_A5A5 };
            if got[id as usize] != want {
                return Err(format!("dword {id}: {:#x}, want {want:#x}", got[id as usize]));
            }
            let below = if id >= threads { 0xA5A5_A5A5 } else if id % 16 == 0 { u32::MAX } else { id - 1 };
            if got[256 + id as usize] != below {
                return Err(format!("lane below of {id}: {:#x}, want {below:#x}", got[256 + id as usize]));
            }
        }
        Ok(())
    }

    /// WAVE-TICKET on the hardware (the 5080 here; skipped without an SM 6.6 hardware device):
    /// for groups of 32, 48, 64, 96 and 128 threads of a console wave64 program in waves of 32,
    /// every switch combination gives each thread its own id and the lane one below in its row
    /// the id one below (the relabelling holds for the program's lane reads). The planted
    /// duplicate (every wave adds 0) is caught where it can differ (more than one full wave),
    /// and so is the wrong half (48 threads, `short`). One dispatch shows the one order of the
    /// waves this device takes (a missing barrier may not show in it): the orders are the
    /// model host's to try (`lower::wave_ticket_tests`).
    #[test]
    fn wave_ticket_ids_on_the_device() {
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(host) = device(false) else {
            eprintln!("no SM 6.6 hardware device; skipped");
            return;
        };
        let combos = [
            (false, false, false),
            (true, false, false),
            (false, true, false),
            (false, false, true),
            (true, true, true),
        ];
        for threads in [32u32, 48, 64, 96, 128] {
            for switches in combos {
                let got = wave_ticket_group(&host, threads, switches, 0).expect("runs");
                let right = wave_ticket_right(threads, &got);
                eprintln!("wave ticket on the device: {threads} threads, switches {switches:?}: {right:?}");
                // (the old ticket on 48 threads is right in the order this device takes)
                assert_eq!(right, Ok(()), "{threads} threads, {switches:?}");
            }
            // (the plants are in the new forms' code: every switch off lowers as before)
            if threads >= 64 {
                let got = wave_ticket_group(&host, threads, (true, true, true), lower::TICKET_PLANT_DUP).expect("runs");
                assert!(wave_ticket_right(threads, &got).is_err(), "{threads} threads: the planted duplicate passed");
            }
        }
        let got = wave_ticket_group(&host, 48, (true, true, false), lower::TICKET_PLANT_HALF).expect("runs");
        assert!(wave_ticket_right(48, &got).is_err(), "48 threads: the planted wrong half passed");
    }

    /// The exact value of a finite f32 (not a denormal) as an integer times 2^-`unit`.
    fn f32_units(x: u32, unit: i32) -> i128 {
        let (e, m) = ((x >> 23 & 0xFF) as i32, i128::from(x & 0x7F_FFFF | 0x80_0000));
        if x << 1 == 0 {
            return 0;
        }
        assert!(e != 0 && e != 255, "{x:08x}");
        let shift = e - 150 + unit;
        assert!(shift < 104 && (shift >= 0 || m.trailing_zeros() as i32 >= -shift), "{x:08x} in units of 2^-{unit}");
        let mag = if shift < 0 { m >> -shift } else { m << shift };
        if x >> 31 != 0 { -mag } else { mag }
    }

    /// `exact` units of 2^-`unit` rounded ONCE to a half, as the console does: to nearest even,
    /// or `rtz` toward zero (the largest half for what is past it); `zero`: the bits where
    /// `exact` is 0.
    fn half_once(exact: i128, unit: u32, rtz: bool, zero: u16) -> u16 {
        if exact == 0 {
            return zero;
        }
        let sign = if exact < 0 { 0x8000u16 } else { 0 };
        let mag = exact.unsigned_abs();
        let msb = 127 - mag.leading_zeros();
        // (what is kept ends 10 bits below the top one, and never below 2^-24)
        let shift = msb.saturating_sub(10).max(unit - 24);
        let (q, rem, mid) = (mag >> shift, mag & ((1 << shift) - 1), 1u128 << (shift - 1));
        let q = q + u128::from(!rtz && (rem > mid || rem == mid && q & 1 == 1));
        // the value is q * 2^(shift - unit): the exponent field and the mantissa, carries included
        let bits = q + u128::from((shift - (unit - 24)) << 10);
        sign | if bits >= 0x7C00 { if rtz { 0x7BFF } else { 0x7C00 } } else { bits as u16 }
    }

    /// The program of [`half_exact_cases`]'s operation `name` on `v1`, `v2`, `v3`, halves rounding
    /// toward zero with `rtz`, clamped with `clamp`, `LARP_HALF_EXACT` as given.
    fn half_exact_cs(name: &str, rtz: bool, clamp: bool, on: bool, plant: bool) -> HostShader {
        let c = u32::from(clamp) << 15;
        // s_round_mode: halves toward zero (bits 3:2)
        let mut body = if rtz { vec![0xBFA4_000C] } else { vec![] };
        body.extend(match name {
            // each source an f32
            "v_fma_mixlo_f16" => [0xCC21_0000 | c, 0x040E_0501],
            "v_fma_mixhi_f16" => [0xCC22_0000 | c, 0x040E_0501],
            // the addend the constant 0
            "v_fma_mixlo_f16 of a product" => [0xCC21_0000 | c, 0x0202_0501],
            "v_fma_mixhi_f16 of a product" => [0xCC22_0000 | c, 0x0202_0501],
            // each a low half (op_sel_hi)
            "v_fma_mixlo_f16 of halves" => [0xCC21_4000 | c, 0x1C0E_0501],
            "v_fma_f16" => [0xD74B_0000 | c, 0x040E_0501],
            "v_pk_fma_f16" => [0xCC0E_4000 | c, 0x1C0E_0501],
            "v_add_f16" => [0xD532_0000 | c, 0x0002_0501],
            // (an output modifier, mul:2: nothing on a half that keeps its denormals)
            "v_add_f16 mul:2" => [0xD532_0000 | c, 0x0802_0501],
            "v_fma_f16 mul:2" => [0xD74B_0000 | c, 0x0C0E_0501],
            _ => unreachable!("{name}"),
        });
        use super::super::ports::{with_fma_precise, with_half_exact};
        with_fma_precise(false, false, || with_half_exact(on, plant, || build_native_fp16_cs(&body)))
    }

    /// The operands of the f32 multiply-adds: sums a hair from a boundary of the halves (the
    /// middle of two, or a half itself), which an f32 rounds onto it, then sums of any size,
    /// and edges. In units of 2^-100 all of them are exact integers ([`f32_units`]).
    fn half_exact_f32_cases() -> Vec<[u32; 4]> {
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        let mut cases = Vec::new();
        while cases.len() < 1200 {
            // a and b in +-[2^-e, 2^(1-e)); the boundary a half, or a half and half its step
            let f = |r: u32, e: u32| r & 0x807F_FFFF | (127 - e) << 23;
            let (a, b) = (f(next() << 1 ^ next(), next() % 12), f(next() << 1 ^ next(), next() % 12));
            let h = next() as u16 & 0x7FFF;
            if h >= 0x7800 || h < 4 {
                continue;
            }
            let wide = |h: u16| f64::from(half_units(h).unwrap() as i32) / f64::from(1 << 24);
            let at = if next() & 1 == 0 { wide(h) } else { (wide(h) + wide(h + 1)) / 2.0 };
            let at = if next() & 1 == 0 { at } else { -at };
            let c = match cases.len() % 4 {
                3 => next() << 1 ^ next(),
                _ => ((at - f64::from(f32::from_bits(a)) * f64::from(f32::from_bits(b))) as f32).to_bits(),
            };
            let e = c >> 23 & 0xFF;
            if (60..145).contains(&e) {
                cases.push([a, b, c, 0]);
            }
        }
        cases
    }

    /// `LARP_HALF_EXACT` off (the default) leaves the translation byte for byte as it was; on,
    /// it changes the operations it names and no f32 arithmetic.
    #[test]
    fn half_exact_off_is_byte_identical() {
        use super::super::ports::{TEST_HALF_EXACT, with_half_exact};
        for name in ["v_fma_mixlo_f16", "v_fma_mixhi_f16", "v_fma_mixlo_f16 of halves", "v_fma_f16", "v_pk_fma_f16", "v_add_f16 mul:2"] {
            let off = half_exact_cs(name, true, true, false, false);
            let on = half_exact_cs(name, true, true, true, false);
            assert_ne!(on.dxil, off.dxil, "{name}: the switch does not reach it");
            validate_dxil(&on.dxil, "LARP_HALF_EXACT");
            let was = TEST_HALF_EXACT.replace(None);
            // (v_add_f32 v0, v1, v2 clamp; the same program with the switch unset and on)
            let f32s = [0xD503_8000u32, 0x0002_0501];
            let unset = build_native_fp16_cs(&f32s);
            TEST_HALF_EXACT.set(was);
            assert_eq!(unset.dxil, with_half_exact(true, false, || build_native_fp16_cs(&f32s)).dxil, "an f32 sum changed");
        }
    }

    /// `LARP_HALF_EXACT` on the devices: every operation it names gives the exact result
    /// rounded once, to nearest even and toward zero, plain and clamped, over operands a hair
    /// from the halves' boundaries; without the switch the two roundings are told, and the
    /// planted error (two roundings again) is caught.
    #[test]
    fn half_exact_rounds_once_on_the_card() {
        const ONE: u16 = 0x3C00;
        let clamped = |h: u16, clamp: bool| if !clamp { h } else if h > 0x7C00 || h == 0 { 0 } else { h.min(ONE) };
        // f32 operands
        let mut f32s = half_exact_f32_cases();
        // past the largest f32 from finite values, and from an infinity
        for sign in [0, 0x8000_0000u32] {
            f32s.push([0x7F7F_FFFF | sign, 0x4000_0000, 0, 0]);
            f32s.push([0x7F00_0000 | sign, 0x7F00_0000, 0x3F80_0000, 0]);
            f32s.push([0x7F80_0000 | sign, 0x3F80_0000, 0x3F80_0000, 0]);
            // an infinite addend with a product of either sign, gone to zero, tiny and ordinary
            for inf in [0x7F80_0000, 0xFF80_0000] {
                for (a, b) in [(0x3300_0001, 0x03FF_8000), (0x3580_0000, 0x2B80_0000), (0x3F80_0001, 0x3FC0_0000)] {
                    f32s.push([a | sign, b, inf, 0]);
                }
            }
        }
        let mix = |c: [u32; 4], rtz: bool| {
            if c[2] & 0x7FFF_FFFF == 0x7F80_0000 {
                return (c[2] >> 16 & 0x8000) as u16 | 0x7C00;
            }
            if c[0] >> 23 & 0xFF >= 254 {
                let largest = rtz && c[0] & 0x7F80_0000 != 0x7F80_0000;
                return (c[0] >> 16 & 0x8000) as u16 | if largest { 0x7BFF } else { 0x7C00 };
            }
            let exact = f32_units(c[0], 50) * f32_units(c[1], 50) + f32_units(c[2], 100);
            half_once(exact, 100, rtz, if (c[0] ^ c[1]) & c[2] >> 31 << 31 != 0 { 0x8000 } else { 0 })
        };
        // the model on the published hardware cases (RDNA2, to nearest even and toward zero)
        for (c, rtz, want) in [
            ([0x3F80_0000u32, 0x2B80_0000, 0x3F80_1000, 0], false, 0x3C01u16), // 2^-40 past a tie
            ([0x3F80_0000, 0xAB80_0000, 0x3F80_3000, 0], false, 0x3C01),       // 2^-40 short of one
            ([0x3F80_0000, 0xB580_0000, 0x477F_F000, 0], false, 0x7BFF),       // under the overflow tie
            ([0x3F80_0800, 0x3F80_0800, 0x0000_0000, 0], false, 0x3C01),       // the tie from the product
            ([0x3F80_0000, 0xB080_0000, 0x4000_0000, 0], true, 0x3FFF),        // 2 - 2^-30 toward zero
        ] {
            assert_eq!(mix(c, rtz), want, "the model at {c:08x?}, toward zero {rtz}");
        }
        // half operands, each in both halves of its dword: an addend with a product far under
        // its last bit (both signs), and any
        let mut seed = 0x0F1E_2D3C_4B5A_6978u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        let both = |h: u32| h << 16 | h;
        let mut halves = Vec::new();
        while halves.len() < 1200 {
            let [a, b, c] = match halves.len() % 3 {
                0 => [next() & 0x8FFF, next() & 0x8FFF, next() & 0x83FF | (12 + next() % 18) << 10],
                1 => [0x3C00 + next() % 0x1000, 0x3C00 + next() % 0x1000, next() % 2 << 15 | 1 + next() % 0x40],
                _ => [next() & 0xFFFF, next() & 0xFFFF, next() & 0xFFFF],
            };
            if [a, b, c].iter().all(|h| h & 0x7C00 != 0x7C00) {
                halves.push([both(a), both(b), both(c), 0]);
            }
        }
        for (a, b) in [(1, 1), (0x8001, 1), (0x3C01, 0x3E00), (0xBC01, 0x3E00)] {
            halves.extend([0x7C00, 0xFC00].map(|inf| [both(a), both(b), both(inf), 0]));
        }
        let units = |h: u32| i128::from(half_units(h as u16).unwrap());
        // (only an addend is infinite)
        let infinite = |h: u32| h & 0x7FFF == 0x7C00;
        let fma = |c: [u32; 4], rtz: bool| {
            if infinite(c[2]) {
                return c[2] as u16;
            }
            let exact = units(c[0]) * units(c[1]) + (units(c[2]) << 24);
            half_once(exact, 48, rtz, if (c[0] ^ c[1]) & c[2] & 0x8000 != 0 { 0x8000 } else { 0 })
        };
        let add = |c: [u32; 4], rtz: bool| {
            if infinite(c[0]) {
                return c[0] as u16;
            }
            half_once((units(c[0]) + units(c[1])) << 24, 48, rtz, (c[0] & c[1] & 0x8000) as u16)
        };
        let sums: Vec<[u32; 4]> = halves.iter().map(|c| [c[2], c[0], 0, 0]).collect();
        type Model<'a> = &'a dyn Fn([u32; 4], bool) -> u16;
        let ops: [(&str, &[[u32; 4]], Model, fn(u32) -> u32); 8] = [
            ("v_fma_mixlo_f16", &f32s, &mix, |h| h),
            ("v_fma_mixhi_f16", &f32s, &mix, |h| h << 16),
            ("v_fma_mixlo_f16 of halves", &halves, &fma, |h| h),
            ("v_fma_f16", &halves, &fma, |h| h),
            ("v_pk_fma_f16", &halves, &fma, |h| h << 16 | h),
            ("v_add_f16", &sums, &add, |h| h),
            ("v_add_f16 mul:2", &sums, &add, |h| h),
            ("v_fma_f16 mul:2", &halves, &fma, |h| h),
        ];
        let mut bad = Vec::new();
        for (name, cases, model, word) in ops {
            for (rtz, clamp) in [(false, false), (false, true), (true, false), (true, true)] {
                let wrong = |on: bool, plant: bool| {
                    let mut n = std::collections::BTreeMap::<String, (usize, String)>::new();
                    run_cases(&half_exact_cs(name, rtz, clamp, on, plant), cases, |backend, case, got| {
                        let want = word(u32::from(clamped(model(case, rtz), clamp)));
                        let e = n.entry(backend.to_owned()).or_default();
                        if got != want {
                            e.0 += 1;
                            if e.1.is_empty() {
                                e.1 = format!("{case:08x?}: {got:08x}, want {want:08x}");
                            }
                        }
                    });
                    n
                };
                let (off, on) = (wrong(false, false), wrong(true, false));
                eprintln!("{name}, toward zero {rtz}, clamp {clamp}: wrong of {} off {:?}, on {on:?}", cases.len(), off.iter().map(|(k, v)| (k, v.0)).collect::<Vec<_>>());
                if on.get("hardware").is_some_and(|n| n.0 != 0) {
                    bad.push(format!("{name}, toward zero {rtz}, clamp {clamp}: {:?}", on["hardware"]));
                }
                if name == "v_fma_mixlo_f16" && on.contains_key("hardware") {
                    assert!(off["hardware"].0 > 0, "{name}: no case tells two roundings from one");
                    assert!(wrong(true, true)["hardware"].0 > 0, "{name}: the planted error passed");
                }
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    /// `LARP_HALF_TIES` (CARD-NATIVE-1): why the low 12 bits of the f32 sum tell where rounding it
    /// to odd can show. Every f32 in reach of a half's boundaries, both signs: where one of those
    /// bits is set, the value with its last bit moved either way to odd makes the same half, to
    /// nearest even and toward zero. And not where none is set (the branch is needed).
    #[test]
    fn a_half_changes_only_at_twelve_zero_bits() {
        let half = |x: u32, rtz: bool| {
            if x & 0x7FFF_FFFF == 0 { (x >> 16) as u16 } else { half_once(f32_units(x, 100), 100, rtz, 0) }
        };
        let (mut tried, mut needed) = (0u64, 0u64);
        for e in 90..=144u32 {
            // the exponent of 2^-37 (far under the least half) to past the overflow's threshold
            for top in 0..1u32 << 11 {
                for low in [0, 1, 2, 3, 0x7FE, 0x7FF, 0x800, 0x801, 0x802, 0xFFD, 0xFFE, 0xFFF] {
                    let x = e << 23 | top << 12 | low;
                    if x & 1 != 0 {
                        continue; // (an odd one is never moved)
                    }
                    for x in [x, x | 0x8000_0000] {
                        for rtz in [false, true] {
                            let h = half(x, rtz);
                            let same = [x + 1, x - 1].iter().all(|&y| half(y, rtz) == h);
                            if low != 0 {
                                assert!(same, "{x:08x}, toward zero {rtz}");
                                tried += 1;
                            } else if !same {
                                needed += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(tried > 1_000_000 && needed > 10_000, "{tried} tried, {needed} needed");
    }

    /// `LARP_HALF_TIES` on the devices, over [`half_exact_f32_cases`] (most of them a hair from a
    /// tie) and ordinary values: bit for bit what `LARP_HALF_EXACT` alone gives, to nearest even
    /// and toward zero, plain and clamped; the planted error (no tie seen) is caught. Off, the
    /// translation is byte for byte as it was.
    #[test]
    fn half_ties_gives_the_exact_forms_halves_on_the_card() {
        use super::super::xcost::{with_half_lean, with_half_ties};
        let mut cases = half_exact_f32_cases();
        for sign in [0, 0x8000_0000u32] {
            for (a, b, c) in [
                (0x7F7F_FFFF, 0x4000_0000, 0), (0x7F00_0000, 0x7F00_0000, 0x3F80_0000), (0x7F80_0000, 0x3F80_0000, 0x3F80_0000),
                (0x3580_0000, 0x2B80_0000, 0x7F80_0000), (0x3300_0001, 0x03FF_8000, 0xFF80_0000), (0x7FC0_0000, 0x3F80_0000, 0),
                (0, 0, 0), (0, 0x3F80_0000, 0x8000_0000), (0x3F80_0000, 0x3F80_0000, 0xBF80_0000), (0x3F80_0000, 0x2B80_0000, 0x3F80_1000),
                (0x0080_0000, 0x3F00_0000, 0x3F80_1000), (0x0000_0001, 0x3F80_0000, 0x3F80_1000), (0x1F80_0001, 0x1F80_0001, 0x3F80_1000),
            ] {
                cases.push([a | sign, b, c, 0]);
            }
        }
        // the same with the product the other way: a hair under what they were over
        cases.extend(cases.clone().into_iter().map(|[a, b, c, d]| [a ^ 0x8000_0000, b, c, d]));
        // products a hair from a boundary of the halves, or on it, over the halves' whole range
        let mut products = cases.clone();
        let mut seed = 0x0BAD_CAFE_1234_5678u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        for n in 0..6000u32 {
            let a = next() << 1 & 0x8000_0000 | (97 + next() % 60) << 23 | next() & if n % 5 == 0 { 0x7F_0000 } else { 0x7F_FFFF };
            // a number of 12 bits from 2^-27 to 2^16, or the ones beside the least and the last
            let at = match n % 8 {
                0 => [0x3300_0000, 0x3380_0000, 0x33C0_0000, 0x477F_F000, 0x477F_E000, 0x3880_0000][next() as usize % 6],
                _ => (100 + next() % 43) << 23 | (next() & 0x7FF) << 12,
            };
            let b = (f32::from_bits(at) / f32::from_bits(a)).to_bits().wrapping_add(next() % 3).wrapping_sub(1);
            products.push([a, b, 0, 0]);
        }
        for (name, cases) in [
            ("v_fma_mixlo_f16", &cases),
            ("v_fma_mixhi_f16", &cases),
            ("v_fma_mixlo_f16 of a product", &products),
            ("v_fma_mixhi_f16 of a product", &products),
        ] {
            for (rtz, clamp) in [(false, false), (false, true), (true, false), (true, true)] {
                let gives = |list: Option<&str>, missed: bool| {
                    let mut got = std::collections::BTreeMap::<String, Vec<u32>>::new();
                    let cs = with_half_ties(list, missed, || half_exact_cs(name, rtz, clamp, true, false));
                    validate_dxil(&cs.dxil, "LARP_HALF_TIES");
                    run_cases(&cs, cases, |backend, _, v| got.entry(backend.to_owned()).or_default().push(v));
                    (cs.dxil, got)
                };
                let (off, on, missed) = (gives(None, false), gives(Some("1"), false), gives(Some("1"), true));
                // `LARP_HALF_LEAN`: alone and under the branch; toward zero it does nothing
                let lean = with_half_lean(Some("1"), false, || gives(None, false));
                let both = with_half_lean(Some("1"), false, || gives(Some("1"), false));
                let up = with_half_lean(Some("1"), true, || gives(None, false));
                assert_eq!(lean.0 == off.0, rtz, "{name}: LARP_HALF_LEAN acts to nearest alone");
                assert_ne!(off.0, on.0, "{name}: the switch does not reach it");
                for (backend, want) in &off.1 {
                    let wrong = |g: &[u32]| g.iter().zip(want).filter(|(a, b)| a != b).count();
                    assert_eq!(wrong(&on.1[backend]), 0, "{name} on {backend}, toward zero {rtz}, clamp {clamp}");
                    assert_eq!(wrong(&lean.1[backend]), 0, "lean: {name} on {backend}, toward zero {rtz}, clamp {clamp}");
                    assert_eq!(wrong(&both.1[backend]), 0, "both: {name} on {backend}, toward zero {rtz}, clamp {clamp}");
                    if backend == "hardware" && !clamp && !rtz {
                        let n = wrong(&up.1[backend]);
                        eprintln!("{name}: the planted error shows in {n} of {}", cases.len());
                        assert!(n > 0, "lean, {name}: the planted error passed");
                    }
                    if backend == "hardware" && !clamp {
                        assert!(wrong(&missed.1[backend]) > 100, "{name}: the planted error passed");
                    }
                }
            }
        }
        // halves as both factors keep their own short form
        let of = |list: Option<&str>| with_half_ties(list, false, || half_exact_cs("v_fma_mixlo_f16 of halves", false, false, true, false).dxil);
        assert!(of(None) == of(Some("1")), "a product of halves changed");
    }

    /// `LARP_OMOD_ZERO` on the devices: `v_add_f32` and `v_mul_f32` with each output modifier,
    /// plain and clamped, give the product with the modifier's factor, +0 for -0; every other
    /// value as without the switch. Says what the device gives for -0 without it, and what a
    /// clamp alone gives. The planted error (-0 kept) is caught.
    #[test]
    fn omod_zero_on_the_card() {
        use super::super::ports::with_omod_zero;
        let cs = |op: u32, omod: u32, clamp: bool, on: bool, plant: bool| {
            let body = [0xD400_0000 | op << 16 | u32::from(clamp) << 15, 0x0002_0501 | omod << 27];
            with_omod_zero(on, plant, || build_native_fp16_cs(&body))
        };
        const N: u32 = 0x8000_0000;
        // sums and products that are -0, +0, ordinary, infinite, and not a number
        let mut cases: Vec<[u32; 4]> = [
            (N, N), (N, 0), (0, 0), (0xBF80_0000, 0), (0, 0xBF80_0000), (0x3F80_0000, N), (0xBF80_0000, N),
            (0x3F80_0000, 0xBF80_0000), (0x3F00_0000, 0x3E80_0000), (0xC2C8_0000, 0x3F9D_70A4),
            (0x7F80_0000, 0x3F80_0000), (0xFF80_0000, 0x3F80_0000), (0x7F00_0000, 0x7F00_0000), (0x7FC0_0000, 0x3F80_0000),
        ]
        .map(|(a, b)| [a, b, 0, 0])
        .to_vec();
        let mut seed = 0x0123_4567_89AB_CDEFu64;
        while cases.len() < 300 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = |x: u32| x & 0x807F_FFFF | (110 + (x >> 23 & 0xFF) % 34) << 23;
            cases.push([f((seed >> 32) as u32), f((seed >> 13) as u32), 0, 0]);
        }
        // products that leave the range before the modifier: what is lost there stays lost
        for k in 0..64u32 {
            let m = k.wrapping_mul(0x0012_D687) & 0x807F_FFFF;
            let (low, high) = (62 + k % 4, 189 + k % 4);
            cases.extend([[m | low << 23, 0x3F80_0001 - (64 - (k / 4) % 3) * 0x0080_0000, 0, 0], [m | high << 23, 0x5F80_0001, 0, 0]]);
        }
        let flushed = |x: f32| if x.is_subnormal() { 0f32.copysign(x) } else { x };
        let nan = |x: u32| x & 0x7FFF_FFFF > 0x7F80_0000;
        for (name, op) in [("v_add_f32", 0x103u32), ("v_mul_f32", 0x108)] {
            for omod in 0..4u32 {
                for clamp in [false, true] {
                    let count = |on: bool, plant: bool| {
                        let mut n = std::collections::BTreeMap::<String, (usize, usize, String)>::new();
                        run_cases(&cs(op, omod, clamp, on, plant), &cases, |backend, case, got| {
                            let (a, b) = (f32::from_bits(case[0]), f32::from_bits(case[1]));
                            let r = flushed(flushed(if op == 0x103 { a + b } else { a * b }) * [1.0f32, 2.0, 4.0, 0.5][omod as usize]);
                            let r = if clamp { if r > 0.0 { r.min(1.0) } else { 0.0 } } else { r };
                            let want = if r == 0.0 && omod != 0 || clamp && r == 0.0 { 0 } else { r.to_bits() };
                            let e = n.entry(backend.to_owned()).or_default();
                            if got != want && !(nan(got) && nan(want)) {
                                // (the sign of a zero alone, or anything else)
                                if got == N && want == 0 { e.0 += 1 } else { e.1 += 1 }
                                if e.2.is_empty() {
                                    e.2 = format!("{:08x} {:08x}: {got:08x}, want {want:08x}", case[0], case[1]);
                                }
                            }
                        });
                        n
                    };
                    let (off, on) = (count(false, false), count(true, false));
                    eprintln!("{name} omod {omod} clamp {clamp}: (-0 for +0, other) off {off:?}, on {on:?}");
                    if omod != 0 && let Some(h) = on.get("hardware") {
                        // (a product that leaves the range before the modifier: the card takes the two
                        // in one, with the switch and without; which the console does is not known)
                        assert_eq!((h.0, h.1), (0, off["hardware"].1), "{name} omod {omod} clamp {clamp}: {h:?}");
                    }
                    if omod == 1 && !clamp && let Some(h) = count(true, true).get("hardware") {
                        assert!(h.0 > 0, "{name}: the planted -0 passed");
                    }
                    if omod == 0 {
                        assert_eq!(cs(op, omod, clamp, true, false).dxil, cs(op, omod, clamp, false, false).dxil, "{name}: changed without a modifier");
                    }
                }
            }
        }
    }

    /// `LARP_DENORM_EXACT` on the devices: a select and a move with an absolute value and a
    /// negation change the sign bit alone, denormals and NaNs included, and `v_cvt_f32_f64`
    /// flushes a denormal result. The planted error (a bit dropped) is caught.
    #[test]
    fn denorm_exact_on_the_card() {
        use super::super::ports::with_denorm_exact;
        let words = [0u32, 1, 0x1234, 0x007F_FFFF, 0x0080_0000, 0x3F80_0001, 0x7F80_0000, 0x7F80_0001, 0x7FC1_2345];
        let mut cases = Vec::new();
        for a in words.iter().flat_map(|&w| [w, w | 1 << 31]) {
            for b in words.iter().flat_map(|&w| [w, w | 1 << 31]) {
                cases.extend([[a, b, 0, 0], [a, b, 1, 0]]);
            }
        }
        let mut reason = None;
        for abs in 0..4u32 {
            for neg in 0..4u32 {
                let cs = |on: bool, plant: bool| {
                    // v_cmp_ne_u32 vcc, 0, v3; v_cndmask_b32 v0, v1, v2, vcc
                    let body = [0x7C00_0000 | 0xC5 << 17 | 3 << 9 | 128, 0xD501_0000 | abs << 8, 0x0002_0501 | 106 << 18 | neg << 29];
                    with_denorm_exact(on, plant, || build_native_fp16_cs(&body))
                };
                let wrong = |on: bool, plant: bool| {
                    let mut n = std::collections::BTreeMap::<String, (usize, String)>::new();
                    run_cases(&cs(on, plant), &cases, |backend, case, got| {
                        let k = usize::from(case[2] != 0);
                        let x = if abs >> k & 1 != 0 { case[k] & 0x7FFF_FFFF } else { case[k] };
                        let want = x ^ (neg >> k & 1) << 31;
                        let e = n.entry(backend.to_owned()).or_default();
                        if got != want {
                            e.0 += 1;
                            if e.1.is_empty() {
                                e.1 = format!("{case:08x?}: {got:08x}, want {want:08x}");
                            }
                        }
                    });
                    n
                };
                if abs == 0 {
                    assert_eq!(cs(true, false).dxil, cs(false, false).dxil, "changed without an absolute value");
                    continue;
                }
                let (off, on) = (wrong(false, false), wrong(true, false));
                eprintln!("v_cndmask_b32 abs {abs} neg {neg}: wrong of {} off {off:?}, on {on:?}", cases.len());
                assert!(on.values().all(|n| n.0 == 0), "v_cndmask_b32 abs {abs} neg {neg}: {on:?}");
                if let Some(h) = off.get("hardware") {
                    // (an RTX 5080's driver keeps the bits of some of the sixteen by itself)
                    reason = Some(reason.unwrap_or(0) + h.0);
                    assert!(wrong(true, true)["hardware"].0 > 0, "v_cndmask_b32 abs {abs} neg {neg}: the planted error passed");
                }
            }
        }
        assert!(reason != Some(0), "the select without the switch is right, the switch has no reason");
        // v_cvt_f32_f64 v0, v[1:2]
        let doubles = [0.0f64, 1.5, 1.0e-39, 1.2e-38, 7.0e-46, 3.0e-320, 1.0e300, f64::INFINITY, f64::from_bits(0x373B_D9F3_5A10_23AA)];
        let cases: Vec<[u32; 4]> = doubles.iter().flat_map(|&d| [d, -d]).map(|d| [d.to_bits() as u32, (d.to_bits() >> 32) as u32, 0, 0]).collect();
        let wrong = |on: bool| {
            let mut n = 0;
            run_cases(&with_denorm_exact(on, false, || build_native_fp16_cs(&[vop1(0x0F, 0, 256 + 1)])), &cases, |_, case, got| {
                let r = (f64::from_bits(u64::from(case[1]) << 32 | u64::from(case[0])) as f32).to_bits();
                let want = if r & 0x7F80_0000 == 0 { r & 1 << 31 } else { r };
                n += usize::from(got != want);
            });
            n
        };
        let (off, on) = (wrong(false), wrong(true));
        eprintln!("v_cvt_f32_f64: wrong off {off}, on {on}");
        assert!(on == 0 && off > 0, "v_cvt_f32_f64: wrong off {off}, on {on}");
    }

    /// `LARP_MED3_ZERO` on the devices: `v_med3_f32` and `v_med3_f16` of every three of a list of
    /// edges give what the guide's formula gives, the zero's sign included; medians with two
    /// constants other than 0 keep their bytes. The planted error is caught.
    #[test]
    fn med3_zero_on_the_card() {
        use super::super::ports::with_med3_zero;
        // (an f32's bits, a half's bits) of one value
        let edges = [(0u32, 0u32), (1 << 31, 0x8000), (0x3F00_0000, 0x3800), (0xBF00_0000, 0xB800), (0x4000_0000, 0x4000), (0xC000_0000, 0xC000), (0x7F80_0000, 0x7C00), (0xFF80_0000, 0xFC00)];
        let formula = |x: [f32; 3]| {
            let max = |a: f32, b: f32| if a == b { if a.is_sign_negative() { b } else { a } } else { a.max(b) };
            let top = max(max(x[0], x[1]), x[2]);
            if top == x[0] { max(x[1], x[2]) } else if top == x[1] { max(x[0], x[2]) } else { max(x[0], x[1]) }
        };
        for half in [false, true] {
            // the words of the case, and the formula's three
            let mut list = edges.to_vec();
            if !half {
                // (an f32 denormal is a zero of its sign)
                list.extend([(1, 0), (0x007F_FFFF, 0), (0x807F_FFFF, 0)]);
            }
            let word = |e: (u32, u32)| if half { e.1 } else { e.0 };
            let mut cases = Vec::new();
            for &a in &list {
                for &b in &list {
                    cases.extend(list.iter().map(|&c| [word(a), word(b), word(c), 0]));
                }
            }
            let value = |w: u32| {
                let bits = if half { edges.iter().find(|e| e.1 == w).expect("an edge").0 } else { w };
                f32::from_bits(if bits & 0x7F80_0000 == 0 { bits & 1 << 31 } else { bits })
            };
            let op = if half { 0x357u32 } else { 0x157 };
            let wrong = |on: bool, plant: bool| {
                let mut n = std::collections::BTreeMap::<String, (usize, String)>::new();
                let cs = with_med3_zero(on, plant, || build_native_fp16_cs(&[0xD400_0000 | op << 16, 0x040E_0501]));
                run_cases(&cs, &cases, |backend, case, got| {
                    let want = formula([value(case[0]), value(case[1]), value(case[2])]).to_bits();
                    let want = if half { edges.iter().find(|e| e.0 == want).expect("an edge").1 } else { want };
                    let e = n.entry(backend.to_owned()).or_default();
                    if if half { got & 0xFFFF } else { got } != want {
                        e.0 += 1;
                        if e.1.is_empty() {
                            e.1 = format!("{case:08x?}: {got:08x}, want {want:08x}");
                        }
                    }
                });
                n
            };
            let (off, on) = (wrong(false, false), wrong(true, false));
            eprintln!("v_med3 half {half}: wrong of {} off {off:?}, on {on:?}", cases.len());
            if let Some(h) = on.get("hardware") {
                assert_eq!(h.0, 0, "half {half}: {h:?}");
                assert!(off["hardware"].0 > 0, "half {half}: the switch has no reason");
                assert!(wrong(true, true)["hardware"].0 > 0, "half {half}: the planted error passed");
            }
        }
        // v_med3_f32 v0, v1, 0.5, 1.0
        let constants = [0xD557_0000u32, 257 | 240 << 9 | 242 << 18];
        let [off, on] = [false, true].map(|on| with_med3_zero(on, false, || build_native_fp16_cs(&constants)));
        assert_eq!(off.dxil, on.dxil, "a median with two constants other than 0 changed");
    }

    /// `LARP_BVH_BOX_EXACT` on the devices: `image_bvh64_intersect_ray` of box nodes, in 32-bit and
    /// 16-bit floats, with boxes turned inside out (finite and infinite), with a NaN in any place,
    /// around the ray's origin, at one distance and just at the ray's extent, against the rules
    /// written out here. The switch has a reason (the first node is wrong without it), a node of
    /// plain boxes is the same without it, and the planted error is caught.
    #[test]
    fn bvh_box_exact_on_the_card() {
        use super::super::ports::with_bvh_box_exact;
        type Box3 = [f32; 6];
        const NONE: u32 = crate::bvh::NONE;
        const FAR: f32 = 20.0;
        // (65504: the largest half, so a node's halves hold the same boxes)
        let (most, inf, nan) = (65504.0f32, f32::INFINITY, f32::NAN);
        let z = |near: f32, far: f32| -> Box3 { [-1.0, -1.0, near, 1.0, 1.0, far] };
        let out: Box3 = [most, most, most, -most, -most, -most];
        let with = |k: usize, v: f32| -> Box3 { let mut b = z(1.0, 2.0); b[k] = v; b };
        let nodes: Vec<(&str, [u32; 4], [Box3; 4])> = vec![
            ("children that are not there", [0x15, NONE, 0x25, NONE], [z(5.0, 6.0), out, z(1.0, 2.0), [nan; 6]]),
            ("plain boxes", [0x15, 0x1d, 0x25, 0x2d], [z(7.0, 8.0), z(5.0, 6.0), z(3.0, 4.0), z(1.0, 2.0)]),
            ("inside out by infinities", [NONE, 0x1d, NONE, 0x2d], [[inf, inf, inf, -inf, -inf, -inf], z(5.0, 6.0), out, z(1.0, 2.0)]),
            ("inside out on one axis", [0x15, 0x1d, 0x25, 0x2d], [[1.0, -1.0, 1.0, -1.0, 1.0, 2.0], [-1.0, 1.0, 1.0, 1.0, -1.0, 2.0], z(2.0, 1.0), z(3.0, 4.0)]),
            ("a NaN in the minimum", [0x15, 0x1d, 0x25, 0x2d], [with(0, nan), with(1, nan), with(2, nan), z(3.0, 4.0)]),
            ("a NaN in the maximum", [0x15, 0x1d, 0x25, 0x2d], [with(3, nan), with(4, nan), with(5, nan), z(3.0, 4.0)]),
            ("around the origin", [0x15, 0x1d, 0x25, 0x2d], [z(1.0, 2.0), z(-11.0, 9.0), z(-20.0, 1.0), z(-15.0, 3.0)]),
            ("at one distance", [0x15, 0x1d, 0x25, 0x2d], [z(4.0, 5.0), z(4.0, 6.0), z(4.0, 7.0), z(1.0, 9.0)]),
            ("at the extent, behind the ray, beside it", [0x15, 0x1d, 0x25, 0x2d], [z(FAR - 10.0, 12.0), z(FAR - 9.0, 12.0), z(-14.0, -12.0), [2.0, -1.0, 1.0, 3.0, 1.0, 2.0]]),
        ];
        // the ray: from (0, 0, -10) along z, its extent FAR
        let want = |ids: &[u32; 4], boxes: &[Box3; 4]| -> [u32; 4] {
            let mut hits = [(inf, NONE); 4];
            for (h, (id, b)) in hits.iter_mut().zip(ids.iter().zip(boxes)) {
                let box_there = (0..3).all(|a| b[a] <= b[a + 3]);
                let (enter, leave) = ((b[2] + 10.0).max(0.0), b[5] + 10.0);
                if box_there && (0..2).all(|a| b[a] <= 0.0 && 0.0 <= b[a + 3]) && enter <= leave && enter <= FAR {
                    *h = (enter, *id);
                }
            }
            for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
                if hits[b].0 < hits[a].0 {
                    hits.swap(a, b);
                }
            }
            hits.map(|h| h.1)
        };
        // an f32 that a half holds exactly
        let half = |x: f32| -> u32 {
            let b = x.to_bits();
            let sign = b >> 16 & 0x8000;
            sign | match b & 0x7FFF_FFFF {
                0 => 0,
                m if m > 0x7F80_0000 => 0x7E00,
                0x7F80_0000 => 0x7C00,
                m => (m >> 13) - (112 << 10),
            }
        };
        // each node twice, 128 bytes a node: 32-bit floats, then halves
        let mut words = vec![0u32; nodes.len() * 64];
        for (n, (_, ids, boxes)) in nodes.iter().enumerate() {
            let (full, small) = (n * 64, n * 64 + 32);
            for (k, id) in ids.iter().enumerate() {
                words[full + k] = *id;
                words[small + k] = *id;
            }
            for (k, &f) in boxes.iter().flatten().enumerate() {
                words[full + 4 + k] = f.to_bits();
                words[small + 4 + k / 2] |= half(f) << (16 * (k % 2));
            }
        }
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        // (pointer: the node's 64-byte unit, then its kind, 5 of 32-bit floats and 4 of halves)
        let cases: Vec<[u32; 4]> = (0..nodes.len() as u32).flat_map(|n| [[(4 * n) << 3 | 5, 0, 0, 0], [(4 * n + 2) << 3 | 4, 0, 0, 0]]).collect();
        let program = |k: u8, on: bool, plant: bool| {
            // s[12:15] = the table's entry 1, the nodes; v[8:19] = pointer, extent, origin,
            // direction, inverse direction; v[20:23] = the test's result; v0 = dword `k` of it
            let mut body = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec();
            body.push(vop1(0x001, 8, vgpr(1)));
            body.push(vop1(0x001, 9, 128));
            for (n, f) in [FAR, 0.0, 0.0, -10.0, 0.0, 0.0, 1.0, inf, inf, 1.0].into_iter().enumerate() {
                body.extend([vop1(0x001, 10 + n as u8, 255), f.to_bits()]);
            }
            body.extend([0xF000_0000 | 0x67 << 18 | 1 << 15 | 1 << 12 | 0xF << 8 | 1, 3 << 16 | 20 << 8 | 8]);
            body.push(vop1(0x001, 0, vgpr(20 + k)));
            let was = VGPRS.replace(24);
            let s = with_bvh_box_exact(on, plant, || build_cs_full(&body, false, [1, 1, 1], false, true, Some((8, ResourceType::Srv)), |_| {}));
            VGPRS.set(was);
            s
        };
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {label} device ({e}); skipped");
                    continue;
                }
            };
            ran += 1;
            let bound = Bound { list: vec![0, 5], raw: Some((5, bytes.clone(), bytes.len() as u32)), ..Default::default() };
            // the results of every case, by dword
            let run = |on: bool, plant: bool| -> Vec<[u32; 4]> {
                let d: [Vec<u32>; 4] = std::array::from_fn(|k| {
                    run_bound(&host, &program(k as u8, on, plant), &cases, None, &bound).unwrap_or_else(|e| panic!("{label}: {e}"))
                });
                (0..cases.len()).map(|c| std::array::from_fn(|k| d[k][c])).collect()
            };
            let (off, on, planted) = (run(false, false), run(true, false), run(true, true));
            let mut bad = Vec::new();
            for (c, (name, ids, boxes)) in nodes.iter().flat_map(|n| [n, n]).enumerate() {
                let want = want(ids, boxes);
                let floats = if c % 2 == 0 { "32-bit" } else { "16-bit" };
                eprintln!("{label}, {floats}, {name}: want {want:x?}, off {}, on {}, planted {}", off[c] == want, on[c] == want, planted[c] == want);
                if on[c] != want {
                    bad.push(format!("{label}, {floats}, {name}: {:x?}, want {want:x?} (off: {:x?})", on[c], off[c]));
                }
                if *name == "plain boxes" {
                    assert_eq!(off[c], want, "{label}, {floats}, {name}: wrong without the switch too");
                }
                if *name == "children that are not there" {
                    assert_ne!(off[c], want, "{label}, {floats}: the switch has no reason");
                    assert_ne!(planted[c], want, "{label}, {floats}: the planted error passed");
                }
            }
            assert!(bad.is_empty(), "{}", bad.join("\n"));
        }
        assert!(ran > 0, "no device");
    }

    /// A console program of one group of `threads` (x only) whose lanes have their id in `v5`
    /// and -1 in `v7`, run `body`, and store `v7` at dword 256 + id; `wave64` or wave32. Made
    /// for a host of 32-lane waves as `emit` makes it, with `LARP_LANE_EXACT` as given.
    fn lane_cs(body: &[u32], threads: u32, wave64: bool, on: bool, plant: bool) -> HostShader {
        // v5 = id, v6 = 4 * id, v7 = -1
        let mut words = vec![vop1(0x01, 5, vgpr(0)), vop2(0x1A, 6, 5, 130), vop1(0x01, 7, 0xC1)];
        words.extend_from_slice(body);
        // buffer_store_dword v7, v6, s[8:11], 0 offen offset:1024
        let [w0, w1] = mubuf(0x1C, 7, 6, 8, false, 1024);
        words.extend([w0 | 1 << 12, w1]);
        let was = lower::TEST_HOST_WAVE32.replace(Some(true));
        let s = super::super::ports::with_lane_exact(on, plant, || build_cs_full(&words, false, [threads, 1, 1], wave64, true, None, |_| {}));
        lower::TEST_HOST_WAVE32.set(was);
        s
    }

    const FIRST_RUNNING: &str = "a read of the first lane that runs";

    /// [`lane_programs`]: behind two skips, `v_readlane_b32` of the first lane of EXEC (lanes 4
    /// to 7 run it: lane 4), as the title's ray resolves pick a hit:
    /// s_and_b32 s13, exec_lo, s20; s_ff1_i32_b32 s13, s13; v_readlane_b32 s12, v5, s13.
    fn first_running(w64: bool) -> Vec<u32> {
        let save = |s| if w64 { s_and_saveexec_vcc64(s) } else { s_and_saveexec_vcc(s) };
        vec![
            // v_cmp_gt_u32 vcc, 8, v5; v_cmp_lt_u32 vcc, 3, v5
            0x7C00_0000 | 0xC4 << 17 | 5 << 9 | (128 + 8),
            save(20),
            s_cbranch_execz(9),
            0x7C00_0000 | 0xC1 << 17 | 5 << 9 | (128 + 3),
            save(22),
            s_cbranch_execz(5),
            0x8000_0000 | 0x0E << 23 | 13 << 16 | 20 << 8 | EXEC_LO,
            0xBE80_0000 | 13 << 16 | 0x13 << 8 | 13,
            0x35 << 26 | 0x360 << 16 | 12,
            (256 + 5) | 13 << 9,
            vop1(0x01, 7, 12),
            0xBE80_0000 | EXEC_LO << 16 | if w64 { 0x04 } else { 0x03 } << 8 | 22,
            0xBE80_0000 | EXEC_LO << 16 | if w64 { 0x04 } else { 0x03 } << 8 | 20,
        ]
    }

    /// The programs of `LARP_LANE_EXACT`'s tests: a name, the body for a wave of 64 or 32
    /// lanes, and what the console leaves in `v7` of lane `id` (`lanes` in the wave: a group
    /// is one wave), by the ISA's rules. All of them leave EXEC as it was.
    #[allow(clippy::type_complexity)]
    fn lane_programs() -> Vec<(&'static str, fn(bool) -> Vec<u32>, fn(u32, u32) -> u32)> {
        /// VOPC `op` (unsigned) of the inline integer `k` and `v5`.
        const fn vopc(op: u32, k: u32) -> u32 {
            0x7C00_0000 | op << 17 | 5 << 9 | (128 + k)
        }
        /// v_cmp_gt_u32 vcc, k, v5: lanes below `k`.
        const fn below(k: u32) -> u32 {
            vopc(0xC4, k)
        }
        const fn vop3(op: u32, opsel: u32, vdst: u32, s0: u32, s1: u32, s2: u32) -> [u32; 2] {
            [0x35 << 26 | op << 16 | opsel << 11 | vdst, s0 | s1 << 9 | s2 << 18]
        }
        /// s_and_saveexec s20, vcc
        fn save(w64: bool) -> u32 {
            if w64 { s_and_saveexec_vcc64(20) } else { s_and_saveexec_vcc(20) }
        }
        /// s_mov exec, s20
        fn back(w64: bool) -> u32 {
            0xBE80_0000 | EXEC_LO << 16 | if w64 { 0x04 } else { 0x03 } << 8 | 20
        }
        // v_writelane_b32 v7, 9, lane 12 / v_readlane_b32 s12, v5, lane 12
        const WRITE: [u32; 2] = vop3(0x361, 0, 7, 128 + 9, 128 + 12, 0);
        const READ: [u32; 2] = vop3(0x360, 0, 12, 256 + 5, 128 + 12, 0);
        // ds_swizzle_b32 v7, v5, every lane reads lane 2 of its quad
        const SWIZZLE: [u32; 2] = [0x36 << 26 | 0x35 << 18 | 0x80AA, 7 << 24 | 5];
        /// v_mov_b32_dpp v7, v5 row_shr:1 with the lanes of odd ids in EXEC.
        fn odd_dpp(w64: bool, bits: u32) -> Vec<u32> {
            vec![
                // v_and_b32 v4, 1, v5; v_cmp_eq_u32 vcc, 1, v4
                vop2(0x1B, 4, 5, 129),
                0x7C00_0000 | 0xC2 << 17 | 4 << 9 | 129,
                save(w64),
                vop1(0x01, 7, 0xFA),
                5 | 0x111 << 8 | bits | 0xF << 24 | 0xF << 28,
                back(w64),
            ]
        }
        /// v_permlane16_b32 v7, v5, lanes by the nibbles of s13 = 0x76543210 rotated by one
        /// (each reads the lane one above in its row), odd ids in EXEC.
        fn odd_permlane(w64: bool, opsel: u32) -> Vec<u32> {
            let mut b = vec![
                vop2(0x1B, 4, 5, 129),
                0x7C00_0000 | 0xC2 << 17 | 4 << 9 | 129,
                s_mov_b32(13, 255),
                0x8765_4321,
                s_mov_b32(14, 255),
                0x0FED_CBA9,
                save(w64),
            ];
            b.extend(vop3(0x377, opsel, 7, 256 + 5, 13, 14));
            b.push(back(w64));
            b
        }
        vec![
            (
                "a lane write into a lane outside EXEC",
                |w| [vec![below(8), save(w)], WRITE.to_vec(), vec![back(w)]].concat(),
                |id, _| if id == 12 { 9 } else { u32::MAX },
            ),
            (
                "a lane write behind a skip the lane takes",
                |w| [vec![below(8), save(w), s_cbranch_execz(2)], WRITE.to_vec(), vec![back(w)]].concat(),
                |id, _| if id == 12 { 9 } else { u32::MAX },
            ),
            (
                "a lane read behind a skip the lane takes",
                |w| [vec![below(8), save(w), s_cbranch_execz(3)], READ.to_vec(), vec![vop1(0x01, 7, 12), back(w)]].concat(),
                |id, _| if id < 8 { 12 } else { u32::MAX },
            ),
            (
                // v7 = 0, v3 = 0; loop { s12 = v3 of lane 0; v7 += s12; v3 += 1;
                //   leave the lanes whose (id & 3) < v3 } : lane 0 leaves first, its v3 stays 1
                "a lane read of a lane that left the loop",
                |w| {
                    let mut b = vec![
                        vop1(0x01, 7, 128),
                        vop1(0x01, 3, 128),
                        vop2(0x1B, 4, 5, 131),
                        0xBE80_0000 | 20 << 16 | if w { 0x04 } else { 0x03 } << 8 | EXEC_LO,
                    ];
                    b.extend(vop3(0x360, 0, 12, 256 + 3, 128, 0));
                    b.push(vop2(0x25, 7, 7, 12));
                    b.push(vop2(0x25, 3, 3, 129));
                    // v_cmpx_ge_u32 v4, v3 (EXEC keeps the lanes with id & 3 >= v3)
                    b.push(0x7C00_0000 | 0xD6 << 17 | 3 << 9 | (256 + 4));
                    // s_cbranch_execnz to the lane read
                    b.push(0xBF80_0000 | 9 << 16 | 0xFFFA);
                    b.push(back(w));
                    b
                },
                |id, _| id & 3,
            ),
            (FIRST_RUNNING, first_running, |id, _| if (4..8).contains(&id) { 4 } else { u32::MAX }),
            // lanes 0 to 5 run: lane 6, which lanes 4 and 5 ask, does not, and gives 0 (the
            // normals' differences over a quad in the title's ray resolves)
            (
                "ds_swizzle, lane 2 of each quad, source lanes outside EXEC",
                |w| [vec![below(6), save(w)], SWIZZLE.to_vec(), vec![back(w)]].concat(),
                |id, _| if id < 4 { 2 } else if id < 6 { 0 } else { u32::MAX },
            ),
            (
                "ds_swizzle, lane 2 of each quad, behind a skip the lane takes",
                |w| [vec![below(6), save(w), s_cbranch_execz(2)], SWIZZLE.to_vec(), vec![back(w)]].concat(),
                |id, _| if id < 4 { 2 } else if id < 6 { 0 } else { u32::MAX },
            ),
            // s[24:25] = every other lane, a number; v_cndmask_b32 v7, 3, 4, s24
            (
                "a select by a number",
                |_| [vec![s_mov_b32(24, 255), 0x5555_5555, s_mov_b32(25, 255), 0x5555_5555], vop3(0x101, 0, 7, 128 + 3, 128 + 4, 24).to_vec()].concat(),
                |id, _| if id & 1 == 0 { 4 } else { 3 },
            ),
            ("DPP row_shr:1, source lanes outside EXEC", |w| odd_dpp(w, 0), |_, _| u32::MAX),
            ("DPP row_shr:1 bound_ctrl", |w| odd_dpp(w, 1 << 19), |id, _| if id & 1 == 1 { 0 } else { u32::MAX }),
            ("DPP row_shr:1 fi", |w| odd_dpp(w, 1 << 18), |id, _| if id & 1 == 1 { id - 1 } else { u32::MAX }),
            ("v_permlane16, source lanes outside EXEC", |w| odd_permlane(w, 0), |_, _| u32::MAX),
            ("v_permlane16 bound_ctrl", |w| odd_permlane(w, 2), |id, _| if id & 1 == 1 { 0 } else { u32::MAX }),
            ("v_permlane16 fi", |w| odd_permlane(w, 1), |id, _| if id & 1 == 1 { id / 16 * 16 + (id + 1) % 16 } else { u32::MAX }),
        ]
    }

    /// `LARP_LANE_EXACT` on the hardware: the sum of a float over the wave, by the pairs of lanes
    /// a compiler writes it with, rounds where the console's does: lanes 2k and 2k+1 first, then
    /// two such pairs, up to the two halves. The numbers are such that another order gives
    /// another sum (the planted error: the lanes one after the other).
    #[test]
    fn lane_exact_float_sums_on_the_card() {
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(host) = device(false) else {
            eprintln!("no SM 6.6 hardware device; skipped");
            return;
        };
        let op = 0x03u32; // v_add_f32
        let saveexec = |to: u32, op: u32, from: u32| 0xBE80_0000 | to << 16 | op << 8 | from;
        let dpp8 = |select: u32| [op << 25 | 2 << 17 | 2 << 9 | 0xE9, select << 8 | 2];
        let (mut bad, mut off_wrong, mut caught) = (Vec::new(), 0, 0);
        for (threads, wave64) in [(32u32, false), (64, true)] {
            for run in [threads, 37.min(threads), 5] {
                for salt in [0x9E37_79B1u32, 0x7F4A_7C15, 0x2545_F491, 0x6C07_8965] {
                    // v12 = (id * salt & 0x83FF_FFFF) | 0x4800_0000: 2^17 to 2^25, of both signs
                    let mut b = vec![vop1(0x06, 8, 256 + 5), s_mov_b32(24, 255), salt, 0xD569_000C, (256 + 5) | 24 << 9];
                    b.extend([vop2(0x1B, 12, 12, 255), 0x83FF_FFFF, vop2(0x1C, 12, 12, 255), 0x4800_0000]);
                    b.extend([0x7C00_0000 | 0xC4 << 17 | 5 << 9 | (128 + run), if wave64 { s_and_saveexec_vcc64(22) } else { s_and_saveexec_vcc(22) }]);
                    b.extend([saveexec(20, if wave64 { 0x25 } else { 0x3D }, 0xC1), vop1(0x01, 2, 255), 0x8000_0000]);
                    b.extend([0xD501_0002, (256 + 2) | (256 + 12) << 9 | 20 << 18]);
                    for select in [0xDE_54C1, 0x93_6012, 0x00_0924] {
                        b.extend(dpp8(select));
                    }
                    // row_mirror; v_permlanex16_b32 v3, v2, 0, 0
                    b.extend([op << 25 | 2 << 17 | 2 << 9 | 0xFA, 0xFF09_4002, 0xD778_0003, 0x0201_0102, op << 25 | 2 << 17 | 2 << 9 | (256 + 3)]);
                    if wave64 {
                        b.extend([0xD760_000C, 0x0001_4102, op << 25 | 2 << 17 | 2 << 9 | 12]);
                    }
                    b.extend([0xD760_000C, 0x0001_0102]);
                    b.extend([saveexec(EXEC_LO, if wave64 { 4 } else { 3 }, 22), vop1(0x01, 7, 12)]);
                    let mut lanes: Vec<f32> = (0..threads)
                        .map(|id| if id < run { f32::from_bits(id.wrapping_mul(salt) & 0x83FF_FFFF | 0x4800_0000) } else { -0.0 })
                        .collect();
                    let in_turn = lanes.iter().fold(-0.0f32, |a, b| a + b).to_bits();
                    while lanes.len() > 1 {
                        lanes = lanes.chunks(2).map(|p| p[0] + p[1]).collect();
                    }
                    let want = lanes[0].to_bits();
                    let sum = |on: bool| run_group(&host, &lane_cs(&b, threads, wave64, on, false)).map(|got| got[..threads as usize].to_vec());
                    let (off, on) = (sum(false), sum(true));
                    let wrong = |r: &Result<Vec<u32>, String>, want: u32| r.as_ref().map_or(true, |g| g.iter().any(|&x| x != want));
                    eprintln!("{run} of {threads} lanes, salt {salt:#x}: want {want:#010x}, in turn {in_turn:#010x}, off {:x?}, on {:x?}", off.as_ref().map(|g| g[0]), on.as_ref().map(|g| g[0]));
                    off_wrong += u32::from(wrong(&off, want));
                    if wrong(&on, want) {
                        bad.push(format!("{run} of {threads} lanes, salt {salt:#x}: {on:x?}, want {want:#010x}"));
                    }
                    caught += u32::from(wrong(&on, in_turn));
                }
            }
        }
        eprintln!("the host's own sum is another in {off_wrong} of 24 cases; adding in turn gives another in {caught}");
        assert!(bad.is_empty(), "{}", bad.join("\n"));
        assert!(caught > 0, "the numbers do not tell the orders apart");
    }

    /// `LARP_LANE_EXACT` off (the default) leaves each program of [`lane_programs`] as it is
    /// without the switch, and a program that asks no other lane is the same bytes on and off.
    #[test]
    fn lane_exact_off_is_byte_identical() {
        use super::super::ports::TEST_LANE_EXACT;
        for (name, body, _) in lane_programs() {
            for (threads, wave64) in [(32, false), (32, true), (64, true)] {
                let off = lane_cs(&body(wave64), threads, wave64, false, false);
                let was = TEST_LANE_EXACT.replace(None);
                let unset = {
                    let wave = lower::TEST_HOST_WAVE32.replace(Some(true));
                    let mut words = vec![vop1(0x01, 5, vgpr(0)), vop2(0x1A, 6, 5, 130), vop1(0x01, 7, 0xC1)];
                    words.extend(body(wave64));
                    let [w0, w1] = mubuf(0x1C, 7, 6, 8, false, 1024);
                    words.extend([w0 | 1 << 12, w1]);
                    let s = build_cs_full(&words, false, [threads, 1, 1], wave64, true, None, |_| {});
                    lower::TEST_HOST_WAVE32.set(wave);
                    s
                };
                TEST_LANE_EXACT.set(was);
                assert_eq!(off.dxil, unset.dxil, "{name}, {threads} threads, wave64 {wave64}");
            }
        }
        // in a wave of 32 the first lane that runs is there: the same form, the lane number masked
        lane_cs(&first_running(false), 32, false, true, false);
        let asked = lower::take_lane_uses();
        assert!(!asked.is_empty() && asked.iter().all(|u| u.there), "{FIRST_RUNNING}: taken for a lane that may be missing: {asked:?}");
        // v_add_nc_u32 v7, 3, v5 behind a skip: no other lane is asked
        for (threads, wave64) in [(32, false), (32, true), (64, true)] {
            let body = [0x7C00_0000 | 0xC4 << 17 | 5 << 9 | (128 + 8), if wave64 { s_and_saveexec_vcc64(20) } else { s_and_saveexec_vcc(20) }, s_cbranch_execz(1), vop2(0x25, 7, 5, 131)];
            let [off, on] = [false, true].map(|on| lane_cs(&body, threads, wave64, on, false));
            assert_eq!(on.dxil, off.dxil, "{threads} threads, wave64 {wave64}: a program that asks no other lane changed");
        }
    }

    /// The scan of a compute program finds every code that reads another lane: without it the
    /// program asks no wave size and no lane order of the host, and the lanes it reads are the
    /// console's by luck. Each program of [`lane_programs`], both ways of `LARP_LANE_EXACT`.
    #[test]
    fn the_scan_sees_all_code_that_reads_other_lanes() {
        let mut bad = Vec::new();
        for (name, body, _) in lane_programs() {
            for (threads, wave64) in [(32, false), (32, true), (64, true)] {
                for on in [false, true] {
                    lower::take_unseen_lanes();
                    lane_cs(&body(wave64), threads, wave64, on, false);
                    let unseen = lower::take_unseen_lanes();
                    if !unseen.is_empty() {
                        bad.push(format!("{name}, {threads} threads, wave64 {wave64}, lane_exact {on}: lower.rs {unseen:?}"));
                    }
                }
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    /// `LARP_LANE_EXACT`: a set of lanes that began as a number (a walk's lanes still going,
    /// popped from its stack), less a compare's, read as a number again behind a skip that some
    /// lanes take. The whole-wave form takes it where a group is whole waves, and gives the
    /// console's number on the card, bits of lanes outside EXEC included. No other form translates
    /// this program (the title's do not read the number on the paths of their other form), so
    /// without the switch it is refused. A group of 8 is not taken: its missing lanes' bits are in
    /// the console's number and in no ballot.
    #[test]
    fn lane_exact_takes_a_number_that_was_a_mask() {
        let body = [
            // s24 = 0xf0f0f0f7; the lanes with id < 8 go on
            s_mov_b32(24, 255),
            0xF0F0_F0F7,
            0x7C00_0000 | 0xC4 << 17 | 5 << 9 | (128 + 8),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(5),
            // v_writelane_b32 v4, 9, lane 12 (what makes the missing lanes matter)
            0x35 << 26 | 0x361 << 16 | 4,
            (128 + 9) | (128 + 12) << 9,
            // s24 &= ~(v5 == 2)
            0x7C00_0000 | 0xC2 << 17 | 5 << 9 | (128 + 2),
            0xBE80_0000 | 2 << 16 | 0x07 << 8 | 106,
            0x8000_0000 | 0x0E << 23 | 24 << 16 | 2 << 8 | 24,
            // the lanes of the set go on (exec = s20 & s24: v3 = 1), then every lane: v7 = s24
            0x8000_0000 | 0x0E << 23 | EXEC_LO << 16 | 24 << 8 | 20,
            vop1(0x01, 3, 129),
            0xBE80_0000 | EXEC_LO << 16 | 0x03 << 8 | 20,
            vop1(0x01, 7, 24),
        ];
        const WANT: u32 = 0xF0F0_F0F3;
        let made = |threads: u32, on: bool| {
            super::super::WHOLE_FORM.take();
            let alone = super::super::WHOLE_ALONE.replace(true);
            let host = lower::TEST_HOST_WAVE32.get();
            let s = std::panic::catch_unwind(|| lane_cs(&body, threads, false, on, false)).ok();
            super::super::WHOLE_ALONE.set(alone);
            lower::TEST_HOST_WAVE32.set(host);
            (s, super::super::WHOLE_FORM.take())
        };
        let (off, tried) = made(32, false);
        assert!(off.is_none() && tried.is_empty(), "translated without the switch: {tried:?}");
        let (on, tried) = made(32, true);
        assert_eq!(tried, [Ok(())], "a group of 32");
        let on = on.expect("the whole-wave form");
        let (few, tried) = made(8, true);
        assert!(few.is_none() && !tried.contains(&Ok(())), "a group of 8 was taken: {tried:?}");
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(host) = device(false) else {
            eprintln!("no SM 6.6 hardware device; skipped");
            return;
        };
        let wrong = |s: &HostShader| {
            let got = run_group(&host, s).expect("run");
            (0..32usize).filter(|&id| got[id] != WANT).map(|id| format!("lane {id}: {:#x}", got[id])).collect::<Vec<_>>()
        };
        let on = wrong(&on);
        eprintln!("a number that was a mask, want {WANT:#x}: wrong {on:?}");
        assert!(on.is_empty(), "{on:?}");
    }

    /// `LARP_MASK_JOINS`: s16 holds a descriptor's dword; the lanes below 8 write a lane mask over
    /// it, and only they read it later, behind the same test. The whole-wave form is refused
    /// without the switch and right on the card with it, whatever bit the unread edge brings
    /// (the planted form brings the other one). Where every lane reads the mask, the edge is
    /// live, and the form stays refused.
    #[test]
    fn mask_joins_takes_an_unread_descriptor_for_dead() {
        let mov = |to: u32, from: u32| 0xBE80_0000 | to << 16 | 0x03 << 8 | from;
        let body = |all: bool| {
            let [l0, l1] = s_load_dwordx4(16, 4);
            let mut b = vec![l0, l1];
            // s22 = the lanes with id < 8; they go on
            b.extend([0x7C00_0000 | 0xC4 << 17 | 5 << 9 | (128 + 8), mov(22, 106), s_and_saveexec_vcc(20), s_cbranch_execz(4)]);
            // v_writelane_b32 v4, 9, lane 12; s16 = (v5 == 2)
            b.extend([0x35 << 26 | 0x361 << 16 | 4, (128 + 9) | (128 + 12) << 9]);
            b.extend([0x7C00_0000 | 0xC2 << 17 | 5 << 9 | (128 + 2), mov(16, 106), mov(EXEC_LO, 20)]);
            if !all {
                // s_and_saveexec_b32 s20, s22
                b.extend([s_and_saveexec_vcc(20) & !0xFF | 22, s_cbranch_execz(2)]);
            }
            // v7 = the lane's bit of s16 ? 4 : 3
            b.extend([0x35 << 26 | 0x101 << 16 | 7, (128 + 3) | (128 + 4) << 9 | 16 << 18]);
            b.push(mov(EXEC_LO, 20));
            b
        };
        let made = |all: bool, on: bool, plant: bool| {
            super::super::WHOLE_FORM.take();
            let alone = super::super::WHOLE_ALONE.replace(true);
            let host = lower::TEST_HOST_WAVE32.get();
            let s = std::panic::catch_unwind(|| super::super::ports::with_mask_joins(on, plant, || lane_cs(&body(all), 32, false, true, false))).ok();
            super::super::WHOLE_ALONE.set(alone);
            lower::TEST_HOST_WAVE32.set(host);
            (s, super::super::WHOLE_FORM.take())
        };
        let (off, tried) = made(false, false, false);
        eprintln!("without the switch: {tried:?}");
        assert!(off.is_none() && !tried.contains(&Ok(())), "translated without the switch");
        let (live, tried) = made(true, true, false);
        eprintln!("every lane reads the mask: {tried:?}");
        assert!(live.is_none() && !tried.contains(&Ok(())), "an edge that is read was taken for dead");
        let forms = [false, true].map(|plant| {
            let (on, tried) = made(false, true, plant);
            on.unwrap_or_else(|| panic!("refused with the switch: {tried:?}"))
        });
        assert_ne!(forms[0].dxil, forms[1].dxil, "the edge brings nothing: the test shows nothing");
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(host) = device(false) else {
            eprintln!("no SM 6.6 hardware device; skipped");
            return;
        };
        for (s, bit) in forms.iter().zip([0, 1]) {
            let got = run_group(&host, s).expect("run");
            let want = |id: usize| if id == 2 { 4 } else if id < 8 { 3 } else { u32::MAX };
            let wrong: Vec<String> = (0..32usize).filter(|&id| got[id] != want(id)).map(|id| format!("lane {id}: {:#x}", got[id])).collect();
            assert!(wrong.is_empty(), "the unread edge brings {bit}: {wrong:?}");
        }
    }

    /// `LARP_LANE_EXACT` on the hardware: every program of [`lane_programs`] gives what the
    /// console's rules give, in waves of 32 lanes, in a wave64 group that is half a wave, and
    /// in a whole wave64 that is two host waves. Without the switch at least the dropped lane
    /// write and the source lanes outside EXEC are wrong (what the switch is for), and the
    /// planted error (lane writes under EXEC again) is caught.
    #[test]
    fn lane_exact_gives_the_consoles_lanes_on_the_card() {
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(host) = device(false) else {
            eprintln!("no SM 6.6 hardware device; skipped");
            return;
        };
        let mut bad = Vec::new();
        for (name, body, want) in lane_programs() {
            for (threads, wave64) in [(32u32, false), (32, true), (64, true)] {
                let run = |on: bool, plant: bool| -> Result<(), String> {
                    let got = run_group(&host, &lane_cs(&body(wave64), threads, wave64, on, plant))?;
                    match (0..256u32).find(|&id| got[id as usize] != if id < threads { want(id, if wave64 { 64 } else { 32 }) } else { 0xA5A5_A5A5 }) {
                        None => Ok(()),
                        Some(id) => Err(format!("lane {id}: {:#x}", got[id as usize])),
                    }
                };
                let (off, on) = (run(false, false), run(true, false));
                eprintln!("{name}, {threads} threads, wave64 {wave64}: off {off:?}, on {on:?}");
                if on.is_err() {
                    bad.push(format!("{name}, {threads} threads, wave64 {wave64}: {on:?}"));
                }
                if name == "a lane write into a lane outside EXEC" {
                    assert!(off.is_err(), "{name}: the translation without the switch is right, the switch has no reason");
                    assert!(run(true, true).is_err(), "{name}, {threads} threads, wave64 {wave64}: the planted error passed");
                }
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }
}
