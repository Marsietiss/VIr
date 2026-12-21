//! Tests of the translator cost switches (`xcost.rs`, LARP-SHADER-1).
//!
//! `LARP_F16_NATIVE`: models on the CPU of the emitted narrowings (each step as the
//! lowering writes it), compared over every f32; planted wrong rules the sweep must
//! catch; the operation count of each form; and the forms translated and run on the
//! host GPU and WARP, their results compared with the bit form's model.
//!
//! `LARP_LEGACY_MUL_PROVE`: programs whose guards are provably needless or not,
//! translated with the switch off and on: the counts the pass reports, the guard's
//! instructions gone or kept, and the results on the devices the same bit for bit.
//!
//! Off = the translation before the switches, byte for byte: each switch's off form
//! is compared with the translation made with no override at all.

use super::xcost::{F16_ADD, F16_BITS, F16_NATIVE, Override};
use super::HostShader;

// ---- the narrowings on the CPU ----

/// The bit form ([`super::lower`] `f16_bits`, to nearest even), step by step.
pub(crate) fn bits_model(x: u32) -> u32 {
    let t = x >> 16;
    let sign = t & 0x8000;
    let a = x & 0x7FFF_FFFF;
    let rebased = a.wrapping_sub(0x3800_0000);
    let lsb = (rebased >> 13) & 1;
    let up = rebased.wrapping_add(0xFFF).wrapping_add(lsb);
    let normal = up >> 13;
    let normal = if normal >= 0x7C00 { 0x7C00 } else { normal };
    let normal = if a == 0x7F80_0000 { 0x7C00 } else { normal };
    let e = a >> 23;
    let s = 126u32.wrapping_sub(e);
    let s = if s > 31 { 31 } else { s };
    let mant = (a & 0x7F_FFFF) | 0x80_0000;
    let mant = if e == 0 { 0 } else { mant };
    let q = mant >> s;
    let s1 = s.wrapping_sub(1);
    let half = (mant >> (s1 & 31)) & 1;
    let below = (1u32 << (s1 & 31)).wrapping_sub(1);
    let rest = u32::from(mant & below != 0);
    let lsb = q & 1;
    let den = q + (half & (rest | lsb));
    let r = if a < 0x3880_0000 { den } else { normal };
    let nan = ((a >> 13) & 0x3FF) | 0x7E00;
    let r = if a > 0x7F80_0000 { nan } else { r };
    r | sign
}

/// The addition form ([`super::lower`] `f16_by_add`), with the host's f32 addition
/// flushing denormal inputs (`ftz`) or not.
pub(crate) fn add_model(x: u32, ftz: bool) -> u32 {
    let sign = (x >> 16) & 0x8000;
    let a = x & 0x7FFF_FFFF;
    let place = (a & 0x7F80_0000).wrapping_add(13 << 23);
    let place = place.max(0x3F00_0000);
    let fa = if ftz && a < 0x80_0000 { 0.0 } else { f32::from_bits(a) };
    let sum = (fa + f32::from_bits(place)).to_bits();
    let r = sum.wrapping_sub(place).wrapping_add(place >> 13).wrapping_sub(126 << 10);
    let r = if a >= 0x477F_F000 { 0x7C00 } else { r };
    let r = r | sign;
    let nan = ((a >> 13) & 0x3FF) | 0x7E00 | sign;
    if a > 0x7F80_0000 { nan } else { r }
}

/// The first f32 (by bits, from 0) where `f` and `g` differ, over all 2^32, on every
/// core.
fn first_difference(f: impl Fn(u32) -> u32 + Sync, g: impl Fn(u32) -> u32 + Sync) -> Option<u32> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(32) as u64;
    let span = (1u64 << 32) / threads;
    let found = std::sync::Mutex::new(None::<u32>);
    std::thread::scope(|scope| {
        for t in 0..threads {
            let (f, g, found) = (&f, &g, &found);
            scope.spawn(move || {
                let end = if t + 1 == threads { 1u64 << 32 } else { (t + 1) * span };
                for x in t * span..end {
                    let x = x as u32;
                    if f(x) != g(x) {
                        let mut first = found.lock().unwrap();
                        *first = Some(first.map_or(x, |y| y.min(x)));
                        return;
                    }
                }
            });
        }
    });
    found.into_inner().unwrap()
}

/// The addition form is the bit form for every f32, flushing or not.
#[test]
fn add_form_is_the_bit_form_for_every_f32() {
    for ftz in [false, true] {
        let d = first_difference(bits_model, |x| add_model(x, ftz));
        assert_eq!(d, None, "ftz {ftz}: {:#010x}: bits {:#06x}, add {:#06x}", d.unwrap_or(0), bits_model(d.unwrap_or(0)), add_model(d.unwrap_or(0), ftz));
    }
}

/// The bit form's model is the nearest-even half (checked against an exact reference
/// over a stride of patterns and every exponent's edges), so the sweep above compares
/// with the right thing.
#[test]
fn the_bit_model_rounds_to_nearest_even() {
    // Exact: the value as an f64 and the two halves around it, by their f64 values.
    fn reference(x: u32) -> u32 {
        let v = f32::from_bits(x);
        let sign = (x >> 16) & 0x8000;
        if v.is_nan() {
            return ((x & 0x7FFF_FFFF) >> 13 & 0x3FF) | 0x7E00 | sign;
        }
        let a = f64::from(v.abs());
        // f32 denormals read as zero.
        if x & 0x7F80_0000 == 0 {
            return sign;
        }
        let half = |h: u32| -> f64 {
            let (e, m) = (h >> 10, f64::from(h & 0x3FF));
            match e {
                0 => m * 2f64.powi(-24),
                31 => f64::INFINITY,
                _ => (1.0 + m / 1024.0) * 2f64.powi(e as i32 - 15),
            }
        };
        let mut best = 0u32;
        for h in 0..0x7C00u32 {
            if half(h) <= a {
                best = h;
            } else {
                break;
            }
        }
        let (lo, hi) = (best, best + 1);
        let (dl, dh) = (a - half(lo), half(hi) - a);
        let r = if hi == 0x7C00 {
            // above the largest half: 65520 and up round to infinity
            if a >= 65520.0 { 0x7C00 } else { lo }
        } else if dl < dh || (dl == dh && lo & 1 == 0) {
            lo
        } else {
            hi
        };
        r | sign
    }
    let mut xs: Vec<u32> = (0..=u32::MAX).step_by(104_729).collect();
    for e in 0..256u32 {
        for m in [0u32, 1, 0xFFF, 0x1000, 0x1001, 0x1FFF, 0x2000, 0x3000, 0x7F_EFFF, 0x7F_F000, 0x7F_FFFF] {
            xs.push(e << 23 | m);
            xs.push(1 << 31 | e << 23 | m);
        }
        // the denormal halves' rounding places
        for p in 0..24u32 {
            let k = 1u32 << p;
            for m in [k, k - 1, k + 1, 3 * k, (3 * k).wrapping_sub(1)] {
                xs.push(e << 23 | (m & 0x7F_FFFF));
            }
        }
    }
    for x in xs {
        assert_eq!(bits_model(x), reference(x), "{x:#010x}");
    }
}

/// Wrong rules planted in the addition form: the sweep catches each.
#[test]
fn planted_wrong_rules_are_caught_by_the_sweep() {
    // Ties away from zero instead of to even.
    let half_up = |x: u32| {
        let a = x & 0x7FFF_FFFF;
        if (0x3880_0000..0x477F_F000).contains(&a) && a & 0x1FFF == 0x1000 {
            let r = add_model(x, false);
            r | 1
        } else {
            add_model(x, false)
        }
    };
    assert!(first_difference(bits_model, half_up).is_some(), "round half up was not caught");
    // A NaN's payload not kept.
    let canonical_nan = |x: u32| {
        let a = x & 0x7FFF_FFFF;
        if a > 0x7F80_0000 { 0x7E00 | (x >> 16 & 0x8000) } else { add_model(x, false) }
    };
    assert!(first_difference(bits_model, canonical_nan).is_some(), "a changed NaN payload was not caught");
    // Toward zero.
    let rtz = |x: u32| {
        let r = add_model(x, false);
        let a = x & 0x7FFF_FFFF;
        if (0x3880_0000..0x4780_0000).contains(&a) { (a - 0x3800_0000) >> 13 | (x >> 16 & 0x8000) } else { r }
    };
    assert!(first_difference(bits_model, rtz).is_some(), "rounding toward zero was not caught");
}

// ---- translated programs ----

mod programs {
    use super::super::{HostShader, lower};
    use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    use crate::{io, ir, resource, structure};

    pub(super) const S_ENDPGM: u32 = 0xBF81_0000;
    /// VGPR operand of a VOP source.
    pub(super) const fn v(n: u32) -> u32 {
        256 + n
    }
    /// SOP1 `s_mov_b32 sdst, src0`.
    pub(super) const fn s_mov_b32(sdst: u32, src0: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x03 << 8 | src0
    }
    /// VOP1 `op vdst, src0`.
    pub(super) const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | vdst << 17 | op << 9 | (src0 & 0x1FF)
    }
    /// VOP2 `op vdst, src0, vsrc1`.
    pub(super) const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        op << 25 | vdst << 17 | vsrc1 << 9 | (src0 & 0x1FF)
    }
    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0`.
    const fn s_load_dwordx4(dst: u32, base: u32) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | dst << 6 | (base >> 1), 125 << 25]
    }
    /// MUBUF `buffer_store_dword vdata, vaddr, s[srsrc:srsrc+3], 0 offen`.
    const fn store_offen(vdata: u32, vaddr: u32, srsrc: u32) -> [u32; 2] {
        [0x38 << 26 | 0x1C << 18 | 1 << 12, 0x80 << 24 | (srsrc >> 2 & 0x1F) << 16 | vdata << 8 | vaddr]
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], byte`.
    pub(super) const fn s_load_dwordx4_off(dst: u32, base: u32, byte: u32) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | dst << 6 | (base >> 1), 125 << 25 | (byte & 0x1F_FFFF)]
    }
    /// SMEM `s_buffer_load_dword s<dst>, s[sbase:sbase+3], byte`.
    pub(super) const fn s_buffer_load_dword(dst: u32, sbase: u32, byte: u32) -> [u32; 2] {
        [0x3D << 26 | 0x08 << 18 | dst << 6 | (sbase >> 1), 125 << 25 | (byte & 0x1F_FFFF)]
    }
    /// MUBUF `buffer_load_dword vdata, vaddr, s[srsrc:srsrc+3], 0 offen offset:byte`.
    pub(super) const fn load_offen(vdata: u32, vaddr: u32, srsrc: u32, byte: u32) -> [u32; 2] {
        [0x38 << 26 | 0x0C << 18 | 1 << 12 | (byte & 0xFFF), 0x80 << 24 | (srsrc >> 2 & 0x1F) << 16 | vdata << 8 | vaddr]
    }
    /// MUBUF `buffer_store_dword vdata, vaddr, s[srsrc:srsrc+3], 0 offen`.
    pub(super) const fn store_at(vdata: u32, vaddr: u32, srsrc: u32) -> [u32; 2] {
        store_offen(vdata, vaddr, srsrc)
    }
    /// VOPC `v_cmp_gt_u32 vcc, src0, v<vsrc1>` (`vsrc1` the register's number: the field
    /// has 8 bits, and 256 + n there would change the opcode).
    pub(super) const fn v_cmp_gt_u32(src0: u32, vsrc1: u32) -> u32 {
        0x7C00_0000 | 0xC4 << 17 | (vsrc1 & 0xFF) << 9 | (src0 & 0x1FF)
    }
    /// SOP1 `s_and_saveexec_b32 sdst, vcc_lo`.
    pub(super) const fn s_and_saveexec_vcc(sdst: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x3C << 8 | 106
    }
    /// SOPP `s_cbranch_execz` over `words` words.
    pub(super) const fn s_cbranch_execz(words: u32) -> u32 {
        0xBF80_0000 | 0x08 << 16 | (words & 0xFFFF)
    }
    /// SOP2 `s_or_b32 exec_lo, exec_lo, s<saved>`.
    pub(super) const fn s_or_exec(saved: u32) -> u32 {
        0x8000_0000 | 0x10 << 23 | 126 << 16 | saved << 8 | 126
    }

    pub(super) const V_CVT_F16_F32: u32 = 0x0A;
    pub(super) const V_CVT_F32_U32: u32 = 0x06;
    pub(super) const V_LOG_F32: u32 = 0x27;
    pub(super) const V_EXP_F32: u32 = 0x25;
    pub(super) const V_MOV_B32: u32 = 0x01;
    pub(super) const V_ADD_NC_U32: u32 = 0x25;
    pub(super) const V_LSHLREV_B32: u32 = 0x1A;
    pub(super) const V_MUL_LEGACY_F32: u32 = 0x07;
    pub(super) const V_CVT_PKRTZ_F16_F32: u32 = 0x2F;
    /// Inline constants: integers 0..=64 at 128.., floats.
    pub(super) const fn int(n: u32) -> u32 {
        128 + n
    }
    pub(super) const F_2_0: u32 = 244;
    pub(super) const F_0_5: u32 = 240;
    pub(super) const F_NEG_2_0: u32 = 245;

    /// Groups of 1024 threads; thread `t` of group `g` takes `s0 + 1024 g + t` into
    /// `v1` (as an integer: `body` reinterprets or converts it) and the group-wide
    /// index into `v5`; `body` leaves its result in `v2`, stored at dword `1024 g + t`
    /// of the table's raw view.
    pub(super) fn per_thread(body: &[u32]) -> Vec<u32> {
        let mut w = vec![
            s_mov_b32(6, 5), // the group, from s5
            s_mov_b32(5, 0x80),
        ];
        w.extend(s_load_dwordx4(8, 4));
        w.push(vop1(V_MOV_B32, 4, 6)); // v4 = group
        w.push(vop2(V_LSHLREV_B32, 4, int(10), 4)); // v4 = group << 10
        w.push(vop2(V_ADD_NC_U32, 5, v(4), 0)); // v5 = group * 1024 + t
        w.push(vop2(V_ADD_NC_U32, 1, 0, 5)); // v1 = s0 + v5
        w.extend_from_slice(body);
        w.push(vop2(V_LSHLREV_B32, 3, int(2), 5)); // v3 = 4 v5
        w.extend(store_offen(2, 3, 8));
        w.push(S_ENDPGM);
        w
    }

    /// The program of `words` (layout: root constants s0..s3, a table at s4 with a raw
    /// UAV; the group id in s5), lowered once as the runtime lowers it.
    pub(super) fn translate(words: &[u32]) -> HostShader {
        translate_used(words, None)
    }

    /// [`translate`], with `view` a read-only view of that kind at that dword of the
    /// table.
    pub(super) fn translate_used(words: &[u32], view: Option<(u32, ResourceType)>) -> HostShader {
        let mut native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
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
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 7, threads: [1024, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        if let Some((table_offset_dwords, kind)) = view {
            native.used.push(UsedResource { kind, table_offset_dwords, ..native.used[0] });
        }
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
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
        HostShader {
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
        }
    }
}

use programs::*;

/// The narrowing program: `v2 = v_cvt_f16_f32(v1)`.
fn narrow_program() -> Vec<u32> {
    per_thread(&[vop1(V_CVT_F16_F32, 2, v(1))])
}

fn translate_with(words: &[u32], f16: u8, legacy: bool) -> HostShader {
    let _o = Override::set(f16, legacy, 0);
    translate(words)
}

/// The disassembly of a container by the Windows SDK's `dxc -dumpbin` (beside the
/// `dxil.dll` the validator loads, or `DXC`).
pub(super) fn disassemble(dxil: &[u8]) -> String {
    let dxc = std::env::var_os("DXC").map(std::path::PathBuf::from).or_else(|| {
        super::validator::Validator::default_path().and_then(|p| p.parent().map(|d| d.join("dxc.exe")))
    });
    let dxc = dxc.filter(|p| p.exists()).expect("no dxc.exe (set DXC): the count cannot be made");
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("larp-xcost-{}-{n}.dxil", std::process::id()));
    std::fs::write(&path, dxil).expect("write");
    let run = || std::process::Command::new(&dxc).arg("-dumpbin").arg(&path).output().expect("dxc");
    // (on a machine short of memory a dxc now and then ends at its start, with no word, and lists the
    // same file the next time: each such end is said, and a file refused four times is a failure)
    let mut out = run();
    for _ in 0..3 {
        if out.status.success() {
            break;
        }
        eprintln!("dxc -dumpbin {}: {}; once more", path.display(), out.status);
        std::thread::sleep(std::time::Duration::from_secs(2));
        out = run();
    }
    // (the file of a failed run is kept for a look)
    assert!(
        out.status.success(),
        "dxc -dumpbin {} ({} bytes): {}: {}",
        path.display(),
        dxil.len(),
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = std::fs::remove_file(&path);
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// The instructions of a container's code (results, calls, stores).
pub(super) fn instructions(dxil: &[u8]) -> usize {
    disassemble(dxil)
        .lines()
        .map(str::trim)
        .filter(|l| (l.starts_with('%') && l.contains(" = ")) || l.starts_with("call ") || l.starts_with("store "))
        .count()
}

/// Off is the translation with no override, byte for byte; each form differs from it.
#[test]
fn f16_off_is_byte_identical_and_on_differs() {
    let w = narrow_program();
    let plain = translate(&w);
    let off = translate_with(&w, F16_BITS, false);
    assert_eq!(plain.dxil, off.dxil, "LARP_F16_NATIVE=0 changed the translation");
    for form in [F16_NATIVE, F16_ADD] {
        assert_ne!(translate_with(&w, form, false).dxil, off.dxil, "form {form} did not change the translation");
    }
}

/// Toward-zero narrowing (`v_cvt_pkrtz_f16_f32`) stays on the bits in every form.
#[test]
fn f16_toward_zero_stays_on_the_bits() {
    let w = per_thread(&[
        vop1(programs::V_CVT_F32_U32, 6, v(1)),
        vop2(V_CVT_PKRTZ_F16_F32, 2, v(6), 6),
    ]);
    let off = translate_with(&w, F16_BITS, false).dxil;
    for form in [F16_NATIVE, F16_ADD] {
        assert_eq!(translate_with(&w, form, false).dxil, off, "form {form} changed a toward-zero narrowing");
    }
}

/// The forms' instruction counts, the bit form's the positive control that the site
/// is reached: one narrowing in the program, so the difference is the narrowing's.
#[test]
fn f16_forms_cost_what_they_should() {
    let w = narrow_program();
    let empty = per_thread(&[vop1(V_MOV_B32, 2, v(1))]);
    let base = instructions(&translate(&empty).dxil);
    let bits = instructions(&translate_with(&w, F16_BITS, false).dxil) - base;
    let native = instructions(&translate_with(&w, F16_NATIVE, false).dxil) - base;
    let add = instructions(&translate_with(&w, F16_ADD, false).dxil) - base;
    eprintln!("one narrowing: bits {bits}, native {native}, add {add} instructions");
    assert!(bits >= 40, "the bit form is {bits} instructions: the narrowing was not reached");
    assert!(native <= 14, "the native form is {native} instructions");
    assert!(add <= 24, "the addition form is {add} instructions");
}

/// Each form validates (the native one declares native 16-bit types).
#[test]
fn f16_forms_validate() {
    let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) else {
        panic!("no DXIL validator: the forms are not checked");
    };
    for form in [F16_BITS, F16_NATIVE, F16_ADD] {
        let mut dxil = translate_with(&narrow_program(), form, false).dxil;
        v.validate(&mut dxil).unwrap_or_else(|e| panic!("form {form}: {e}"));
    }
}

// ---- LARP_LEGACY_MUL_PROVE ----

/// `v2 = v_mul_legacy_f32(log2(float(v1)), c)`: a `pow` with a constant exponent `c`.
fn pow_program(c: u32) -> Vec<u32> {
    per_thread(&[
        vop1(V_CVT_F32_U32, 6, v(1)),
        vop1(V_LOG_F32, 6, v(6)),
        vop2(V_MUL_LEGACY_F32, 7, c, 6),
        vop1(V_EXP_F32, 2, v(7)),
    ])
}

/// `v2 = v_mul_legacy_f32(v1, v1 >> 8)` reinterpreted: nothing is known of either.
fn unknown_program() -> Vec<u32> {
    per_thread(&[vop2(0x16 /* v_lshrrev_b32 */, 6, int(8), 1), vop2(V_MUL_LEGACY_F32, 2, v(1), 6)])
}

fn guards(dxil: &[u8]) -> usize {
    disassemble(dxil)
        .lines().filter(|l| l.contains("fcmp oeq") && l.contains("0.000000e+00")).count()
}

#[test]
fn legacy_guards_proved_and_kept() {
    // A positive exponent: provable (log2 is +0 alone among its zeros; the constant is
    // positive and finite).
    let w = pow_program(F_2_0);
    let off = translate(&w);
    assert_eq!(off.dxil, translate_with(&w, F16_BITS, false).dxil);
    assert!(guards(&off.dxil) > 0, "the guard is not in the translation (positive control)");
    let before = super::bitcode::legacy::counts();
    let on = translate_with(&w, F16_BITS, true);
    let after = super::bitcode::legacy::counts();
    assert!(after.0 > before.0 && after.1 > before.1, "the pass saw or proved nothing: {before:?} -> {after:?}");
    assert_eq!(guards(&on.dxil), 0, "a provable guard stayed");
    // A negative exponent: +0 x -2 is -0, not the guard's +0: kept.
    for (c, what) in [(F_NEG_2_0, "a negative exponent"), (F_0_5, "")] {
        let w = pow_program(c);
        let on = translate_with(&w, F16_BITS, true);
        if what.is_empty() {
            assert_eq!(guards(&on.dxil), 0);
        } else {
            assert!(guards(&on.dxil) > 0, "the guard of {what} was left out");
        }
    }
    // Nothing known: kept.
    let w = unknown_program();
    assert!(guards(&translate_with(&w, F16_BITS, true).dxil) > 0, "an unknown factor's guard was left out");
}

// ---- LARP_XLATE_LOADS ----

/// The read-only view: table dword 8, in `s[12:15]`.
const SRV_DWORD: u32 = 8;

/// Three scalar reads of a constant view at adjacent dwords (`s_buffer_load_dword` at
/// bytes 0, 4, 8: the form of a program's constants, which the translation reads as the
/// slot from the table's list plus a constant offset, with no view shift), summed into
/// `v2`; with `store`, a
/// store to the written view between the first and the second. (The vector reads of a
/// view with a shift take the shift's wrap test into their address, which the join does
/// not take apart: those stay as they are; so do a shader-resource view's scalar reads,
/// which take the shift too.)
fn three_reads(store: bool) -> Reads {
    let mut b = s_load_dwordx4_off(12, 4, SRV_DWORD * 4).to_vec();
    b.extend(s_buffer_load_dword(20, 12, 0));
    if store {
        b.push(vop2(V_LSHLREV_B32, 6, int(2), 5));
        b.push(vop1(V_MOV_B32, 7, 20));
        b.extend(store_at(7, 6, 8));
    }
    b.extend(s_buffer_load_dword(21, 12, 4));
    b.extend(s_buffer_load_dword(22, 12, 8));
    b.push(vop1(V_MOV_B32, 7, 20));
    b.push(vop2(V_ADD_NC_U32, 2, 21, 7));
    b.push(vop2(V_ADD_NC_U32, 2, 22, 2));
    (per_thread(&b), ResourceType::Cbv)
}

/// One read of the read-only view, then the same read again in a branch (threads
/// below 64); with `store`, a store to the written view between them.
fn dominated_read(store: bool) -> Reads {
    let mut b = s_load_dwordx4_off(12, 4, SRV_DWORD * 4).to_vec();
    b.push(vop2(V_LSHLREV_B32, 6, int(4), 5));
    b.extend(load_offen(7, 6, 12, 0));
    if store {
        b.extend(store_at(7, 6, 8));
    }
    b.push(v_cmp_gt_u32(int(64), 5));
    b.push(s_and_saveexec_vcc(20));
    b.push(s_cbranch_execz(3));
    b.extend(load_offen(8, 6, 12, 0));
    b.push(vop2(V_ADD_NC_U32, 7, v(7), 8));
    b.push(s_or_exec(20));
    b.push(vop1(V_MOV_B32, 2, v(7)));
    (per_thread(&b), ResourceType::Srv)
}

/// A program and the kind of the read-only view at [`SRV_DWORD`] it reads.
type Reads = (Vec<u32>, ResourceType);

fn translate_loads(w: &Reads, loads: u32) -> HostShader {
    let _o = Override::set(F16_BITS, false, loads);
    translate_used(&w.0, Some((SRV_DWORD, w.1)))
}

/// The raw reads in a container's code, and how many dwords each reads (its mask).
fn raw_reads(dxil: &[u8]) -> Vec<u32> {
    disassemble(dxil)
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with('%') && l.contains("@dx.op.rawBufferLoad"))
        // The disassembler's comment after `;` has parentheses of its own.
        .map(|l| l.split(';').next().unwrap_or(l))
        .map(|l| {
            // (..., i32 index, i32 undef, i8 mask, i32 align)
            let args: Vec<&str> = l.rsplit_once('(').map_or("", |(_, a)| a).split(',').collect();
            let mask = args.iter().rev().nth(1).and_then(|a| a.trim().strip_prefix("i8 ")).and_then(|m| m.parse::<u32>().ok());
            mask.map_or(0, u32::count_ones)
        })
        .collect()
}

use super::xcost::{LOADS_DOM, LOADS_WIDE};
use crate::native::ResourceType;

#[test]
fn loads_off_is_byte_identical() {
    for w in [three_reads(false), three_reads(true), dominated_read(false), dominated_read(true)] {
        assert_eq!(translate_used(&w.0, Some((SRV_DWORD, w.1))).dxil, translate_loads(&w, 0).dxil, "LARP_XLATE_LOADS=0 changed the translation");
    }
}

/// A program's three adjacent constant reads: the translation already reads the
/// constant view's 16-byte row at once (one four-dword read for the three), so `wide`
/// finds nothing to join and leaves the program as it was. The pass itself, on reads it
/// can join and across a store it must not join over, is
/// `bitcode::opt::tests::wide_joins_three_adjacent_reads_and_not_across_a_store`; how
/// often it applies to the title's programs is counted in LARP-SHADER-1's note.
#[test]
fn wide_has_nothing_to_join_in_a_row_read_already_whole() {
    for store in [false, true] {
        let off = translate_loads(&three_reads(store), 0);
        let reads = raw_reads(&off.dxil);
        assert!(reads.contains(&4), "the row is not read whole (positive control): {reads:?}");
        assert_eq!(translate_loads(&three_reads(store), LOADS_WIDE).dxil, off.dxil, "wide changed a program it has nothing to join in");
    }
}

/// The same read in a branch the first read dominates is the first's with `dom`; a
/// store between them keeps it (the must-fail case).
#[test]
fn dom_reuses_a_dominating_read_and_not_across_a_store() {
    let off = raw_reads(&translate_loads(&dominated_read(false), 0).dxil);
    let on = raw_reads(&translate_loads(&dominated_read(false), LOADS_DOM).dxil);
    assert!(off.len() >= 2, "the two reads are not in the translation (positive control): {off:?}");
    assert_eq!(on.len(), off.len() - 1, "the dominated read stayed: {off:?} -> {on:?}");
    let off = raw_reads(&translate_loads(&dominated_read(true), 0).dxil);
    let on = raw_reads(&translate_loads(&dominated_read(true), LOADS_DOM).dxil);
    assert_eq!(on.len(), off.len(), "a read was reused across a store: {off:?} -> {on:?}");
}

/// Every form validates.
#[test]
fn loads_forms_validate() {
    let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) else {
        panic!("no DXIL validator: the forms are not checked");
    };
    for w in [three_reads(false), three_reads(true), dominated_read(false), dominated_read(true)] {
        for loads in [0, LOADS_WIDE, LOADS_DOM, LOADS_WIDE | LOADS_DOM] {
            let mut dxil = translate_loads(&w, loads).dxil;
            v.validate(&mut dxil).unwrap_or_else(|e| panic!("loads {loads}: {e}"));
        }
    }
}

// ---- LARP_MAXMIN_PROVE and LARP_CLAMP_PROVE (GPU-RECOMPILE-1) ----

use super::xcost::{SPEC_CLAMP, SPEC_MAXMIN, SPEC_PLANT, SPEC_PROBE_MAXMIN, SpecOverride};
use std::collections::HashMap;

const V_MAX_F32: u32 = 0x10;
const V_MIN_F32: u32 = 0x0F;
const V_AND_B32: u32 = 0x1B;
/// Inline float constants: 1.0, -1.0.
const F_1_0: u32 = 242;
const F_NEG_1_0: u32 = 243;

/// `v2 = v_max_f32(c, v1)` (or min): `v1`'s bits are every pattern a base gives.
fn maxmin_program(max: bool, c: u32) -> Vec<u32> {
    per_thread(&[vop2(if max { V_MAX_F32 } else { V_MIN_F32 }, 2, c, 1)])
}

/// `v2 = v_max_f32(v1, v1 >> 8)`: nothing is known of either.
fn maxmin_unknown() -> Vec<u32> {
    per_thread(&[vop2(0x16 /* v_lshrrev_b32 */, 6, int(8), 1), vop2(V_MAX_F32, 2, v(1), 6)])
}

fn translate_spec(words: &[u32], bits: u32) -> HostShader {
    let _o = SpecOverride::set(bits);
    translate(words)
}

/// The two-zeros fixes in a container's code: the magnitude mask they test.
fn fixes(dxil: &[u8]) -> usize {
    disassemble(dxil).lines().filter(|l| l.contains("and i32") && l.contains("2147483647")).count()
}

#[test]
fn maxmin_off_is_byte_identical() {
    for w in [maxmin_program(true, F_1_0), maxmin_program(false, int(0)), maxmin_unknown()] {
        assert_eq!(translate(&w).dxil, translate_spec(&w, 0).dxil, "LARP_MAXMIN_PROVE=0 changed the translation");
    }
}

#[test]
fn maxmin_fixes_proved_and_kept() {
    // A constant other than +-0: the fix never fires, so it goes.
    for (max, c) in [(true, F_1_0), (false, F_1_0), (true, F_NEG_1_0), (false, F_0_5)] {
        let w = maxmin_program(max, c);
        let off = translate(&w);
        assert!(fixes(&off.dxil) > 0, "the fix is not in the translation (positive control)");
        let before = super::xcost::spec_counts();
        let on = translate_spec(&w, SPEC_MAXMIN);
        let after = super::xcost::spec_counts();
        assert!(after.0 > before.0 && after.1 > before.1, "the pass saw or proved nothing: {before:?} -> {after:?}");
        assert_eq!(fixes(&on.dxil), 0, "a fix proved needless stayed (max {max}, c {c})");
    }
    // +0 against a value that may be -0: kept (max(+0, -0) is +0 on the console, either on
    // the host).
    let w = maxmin_program(true, int(0));
    assert!(fixes(&translate_spec(&w, SPEC_MAXMIN).dxil) > 0, "the fix of max(+0, x) was left out");
    // Nothing known: kept; the probe (tests only) leaves it out all the same.
    let w = maxmin_unknown();
    assert!(fixes(&translate_spec(&w, SPEC_MAXMIN).dxil) > 0, "an unknown pair's fix was left out");
    assert_eq!(fixes(&translate_spec(&w, SPEC_MAXMIN | SPEC_PROBE_MAXMIN).dxil), 0, "the probe kept a fix");
}

/// `v2 = data[(v1 & 63)]` from the read-only view at [`SRV_DWORD`]: an offset of at most
/// 252 bytes, so its clamp is the identity; the store's offset (the thread's index in the
/// dispatch, from the group) is not bounded and keeps its clamp.
fn small_read() -> Reads {
    let mut b = s_load_dwordx4_off(12, 4, SRV_DWORD * 4).to_vec();
    b.push(vop2(V_AND_B32, 6, int(63), 1));
    b.push(vop2(V_LSHLREV_B32, 6, int(2), 6));
    b.extend(load_offen(2, 6, 12, 0));
    (per_thread(&b), ResourceType::Srv)
}

/// The same read at `v1 << 2`: not bounded, kept.
fn wide_read() -> Reads {
    let mut b = s_load_dwordx4_off(12, 4, SRV_DWORD * 4).to_vec();
    b.push(vop2(V_LSHLREV_B32, 6, int(2), 1));
    b.extend(load_offen(2, 6, 12, 0));
    (per_thread(&b), ResourceType::Srv)
}

fn translate_clamp(w: &Reads, bits: u32) -> HostShader {
    let _o = SpecOverride::set(bits);
    translate_used(&w.0, Some((SRV_DWORD, w.1)))
}

/// The buffer clamps in a container's code (`UMin` calls).
fn clamps(dxil: &[u8]) -> usize {
    disassemble(dxil).lines().filter(|l| l.contains("UMin(a,b)")).count()
}

#[test]
fn clamp_off_is_byte_identical() {
    for w in [small_read(), wide_read()] {
        assert_eq!(translate_used(&w.0, Some((SRV_DWORD, w.1))).dxil, translate_clamp(&w, 0).dxil, "LARP_CLAMP_PROVE=0 changed the translation");
    }
}

/// The disassembly's value definitions (`%name` -> right-hand side) and the offset operand
/// of each raw / typed buffer access, in program order.
fn accesses(dxil: &[u8]) -> (HashMap<String, String>, Vec<String>) {
    let text = disassemble(dxil);
    let mut defs = HashMap::new();
    let mut offs = Vec::new();
    for line in text.lines() {
        let code = line.split(';').next().unwrap_or("").trim();
        // A function's declaration names the access too: its operands are types, not offsets.
        if code.starts_with("declare ") {
            continue;
        }
        if let Some((lhs, rhs)) = code.split_once(" = ") {
            if lhs.starts_with('%') {
                defs.insert(lhs.to_string(), rhs.to_string());
            }
        }
        for f in ["@dx.op.rawBufferLoad", "@dx.op.rawBufferStore", "@dx.op.bufferLoad", "@dx.op.bufferStore"] {
            let Some(at) = code.find(f) else { continue };
            let Some(open) = code[at..].find('(') else { continue };
            let inner = &code[at + open + 1..];
            let inner = &inner[..inner.find(')').unwrap_or(inner.len())];
            let args: Vec<&str> = inner.split(", ").collect();
            if let Some(a) = args.get(2) {
                offs.push(a.split_whitespace().last().unwrap_or("").to_string());
            }
        }
    }
    (defs, offs)
}

/// The definitions `v` is built from (for a failure message).
fn chain(defs: &HashMap<String, String>, v: &str) -> String {
    let mut out = String::new();
    let mut todo = vec![v.to_string()];
    let mut seen = std::collections::HashSet::new();
    while let Some(x) = todo.pop() {
        if !seen.insert(x.clone()) || seen.len() > 40 { continue; }
        let Some(d) = defs.get(&x) else { continue };
        out.push_str(&format!("  {x} = {d}
"));
        for w in d.split(|c: char| c == ' ' || c == ',' || c == '(' || c == ')') {
            if w.starts_with('%') { todo.push(w.to_string()); }
        }
    }
    out
}

/// `UMin(x, K)`'s `x`, if `v` is defined by that call (`dx.op.binary` 40).
fn umin_input(defs: &HashMap<String, String>, v: &str) -> Option<String> {
    let d = defs.get(v)?;
    let at = d.find("@dx.op.binary.i32(i32 40, ")?;
    let rest = &d[at + "@dx.op.binary.i32(i32 40, ".len()..];
    Some(rest.split(',').next()?.split_whitespace().last()?.to_string())
}

/// `UMin(x, K)`'s constant `K`, if `v` is defined by that call with a constant bound.
fn umin_k(defs: &HashMap<String, String>, v: &str) -> Option<u64> {
    let d = defs.get(v)?;
    let at = d.find("@dx.op.binary.i32(i32 40, ")?;
    let rest = &d[at + "@dx.op.binary.i32(i32 40, ".len()..];
    let k = rest.split(',').nth(1)?.trim().trim_end_matches(')').split_whitespace().last()?;
    k.parse::<i64>().ok().map(|k| k as u32 as u64)
}

/// The largest unsigned value `v` can take, read from the text (`None`: any 32-bit value).
/// Integer rules only, each sound for every input: a constant; `UMin(x, K)` <= K; `lshr x, c`
/// <= max(x) >> c (max(x) = 2^32 - 1 when unknown); `shl x, c` only when max(x) << c does
/// not wrap; `add` only when the sum does not wrap; `or` <= the next power of two less one;
/// `and` <= the smaller known side; `select` <= the larger arm. A loaded value, an input or
/// the thread's index is unknown. (Replaces a check that took `lshr` of a loaded value as
/// unbounded, although a shift right by a constant bounds any 32-bit value.)
fn umax_text(defs: &HashMap<String, String>, v: &str, depth: u32) -> Option<u64> {
    const ALL: u64 = 0xFFFF_FFFF;
    if let Ok(c) = v.parse::<i64>() {
        return Some(c as u32 as u64);
    }
    if depth > 32 {
        return None;
    }
    let d = defs.get(v)?;
    if let Some(k) = umin_k(defs, v) {
        let x = umin_input(defs, v).and_then(|x| umax_text(defs, &x, depth + 1)).unwrap_or(ALL);
        return Some(k.min(x));
    }
    let mut t = d.split_whitespace();
    let op = t.next().unwrap_or("");
    let rest: Vec<&str> = t.skip_while(|w| matches!(*w, "nuw" | "nsw" | "exact")).collect();
    let rest = rest.join(" ");
    let operands = |s: &str| -> Vec<String> { s.split(", ").map(|a| a.split_whitespace().last().unwrap_or("").to_string()).collect() };
    let o = operands(rest.strip_prefix("i32 ").unwrap_or(&rest));
    let m = |x: &str| umax_text(defs, x, depth + 1);
    let shift = |x: &str| x.parse::<i64>().ok().filter(|c| (0..32).contains(c)).map(|c| c as u32);
    match op {
        "lshr" if o.len() == 2 => shift(&o[1]).map(|c| m(&o[0]).unwrap_or(ALL) >> c),
        "shl" if o.len() == 2 => {
            let c = shift(&o[1])?;
            let x = m(&o[0])? << c;
            (x <= ALL).then_some(x)
        }
        "add" if o.len() == 2 => {
            let x = m(&o[0])? + m(&o[1])?;
            (x <= ALL).then_some(x)
        }
        "or" if o.len() == 2 => {
            let x = m(&o[0])?.max(m(&o[1])?);
            Some((x + 1).next_power_of_two() - 1)
        }
        "and" if o.len() == 2 => match (m(&o[0]), m(&o[1])) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            _ => None,
        },
        "select" => {
            let o = operands(&rest);
            (o.len() == 3).then(|| Some(m(&o[1])?.max(m(&o[2])?))).flatten()
        }
        _ => None,
    }
}


/// The pass runs on the lowering's clamps (positive control: it sees them and leaves some
/// out), every access whose clamp input is not bounded keeps its clamp, and every clamp left
/// out had an input bounded by construction (another clamp shifted, such as the view-shift
/// and stride table reads at `UMin(slot, COUNT - 1) << 2`, `lower.rs` `shift_at`). Checked
/// per access in the disassembly, not by a count: the lowering clamps more than the title's
/// own offsets, so a count of every clamp is the wrong observer (it failed in the conductor's
/// run2 although the pass was right: 8 -> 4, the 4 table reads). A read of a raw view through
/// a table's list adds the view's byte shift, loaded, to its offset (`lower.rs` `shifted`),
/// so even the masked read is not bounded here: the proof itself is
/// `bitcode::spec::tests::bounded_clamps_go_and_the_others_stay`.
#[test]
fn clamps_seen_and_unbounded_kept() {
    let off = clamps(&translate_clamp(&small_read(), 0).dxil);
    assert!(off > 0, "no clamp in the translation (positive control)");
    let before = super::xcost::spec_counts();
    let _ = translate_clamp(&small_read(), SPEC_CLAMP);
    let after = super::xcost::spec_counts();
    assert!(after.2 > before.2, "the pass saw no clamp: {before:?} -> {after:?}");
    for (name, w) in [("small", small_read()), ("wide", wide_read())] {
        let (d0, a0) = accesses(&translate_clamp(&w, 0).dxil);
        let (d1, a1) = accesses(&translate_clamp(&w, SPEC_CLAMP).dxil);
        assert!(!a0.is_empty(), "{name}: no buffer access found in the disassembly (observer)");
        assert_eq!(a0.len(), a1.len(), "{name}: the pass changed the accesses");
        let mut unbounded = 0;
        let mut gone = 0;
        for (k, (o0, o1)) in a0.iter().zip(&a1).enumerate() {
            let Some(x) = umin_input(&d0, o0) else {
                // A constant offset (its clamp folded) is the only unclamped form allowed.
                assert!(o0.parse::<i64>().is_ok(), "{name}: access {k} is not clamped with the switch off ({o0})");
                continue;
            };
            // The clamp's own bound: the offset needs it only when it can exceed it.
            let bound = umin_k(&d0, o0).unwrap_or(0);
            let bounded = |d: &HashMap<String, String>, v: &str| umax_text(d, v, 0).is_some_and(|m| m <= bound);
            if bounded(&d0, &x) {
                // May go; if it went, the offset read instead is bounded.
                if umin_input(&d1, o1).is_none() {
                    gone += 1;
                    assert!(bounded(&d1, o1), "{name}: access {k} lost its clamp, and its offset {o1} is not bounded by {bound:#x}\n{}", chain(&d1, o1));
                }
            } else {
                unbounded += 1;
                assert!(umin_input(&d1, o1).is_some(), "{name}: access {k}'s offset {x} is not bounded and lost its clamp\n{}", chain(&d0, &x));
            }
        }
        assert!(unbounded >= 2, "{name}: fewer than two unbounded accesses (the read and the store): the observer sees nothing to keep");
        if name == "wide" {
            assert!(gone > 0, "wide: no clamp left out: the pass did nothing here (run2 saw 8 -> 4)");
        }
    }
}

#[test]
fn spec_forms_validate() {
    let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) else {
        panic!("no DXIL validator: the forms are not checked");
    };
    for bits in [0, SPEC_MAXMIN, SPEC_MAXMIN | SPEC_PROBE_MAXMIN] {
        for w in [maxmin_program(true, F_1_0), maxmin_program(false, int(0)), maxmin_unknown()] {
            let mut dxil = translate_spec(&w, bits).dxil;
            v.validate(&mut dxil).unwrap_or_else(|e| panic!("maxmin {bits}: {e}"));
        }
    }
    for bits in [0, SPEC_CLAMP] {
        for w in [small_read(), wide_read()] {
            let mut dxil = translate_clamp(&w, bits).dxil;
            v.validate(&mut dxil).unwrap_or_else(|e| panic!("clamp {bits}: {e}"));
        }
    }
    let _ = SPEC_PLANT;
}

// ---- LARP_UNIFORM (GPU-RECOMPILE-1) ----

use super::xcost::SPEC_UNIFORM;

/// A scalar read of the read-only view (`s_buffer_load_dword` at byte 4: one read a wave on
/// the console, a read every lane makes at the same address in the translation) into
/// `v2`, plus a per-lane read at the thread's own offset added to it.
fn scalar_srv_read() -> Reads {
    let mut b = s_load_dwordx4_off(12, 4, SRV_DWORD * 4).to_vec();
    b.extend(s_buffer_load_dword(20, 12, 4));
    b.push(vop1(V_MOV_B32, 2, 20));
    b.push(vop2(V_LSHLREV_B32, 6, int(4), 5));
    b.extend(load_offen(7, 6, 12, 0));
    b.push(vop2(V_ADD_NC_U32, 2, v(7), 2));
    (per_thread(&b), ResourceType::Srv)
}

fn translate_uniform(w: &Reads, bits: u32) -> HostShader {
    let _o = SpecOverride::set(bits);
    translate_used(&w.0, Some((SRV_DWORD, w.1)))
}

/// `WaveReadLaneFirst` calls in a container's code.
fn read_firsts(dxil: &[u8]) -> usize {
    disassemble(dxil).lines().filter(|l| l.contains("@dx.op.waveReadLaneFirst")).count()
}

#[test]
fn uniform_off_is_byte_identical() {
    for w in [scalar_srv_read(), dominated_read(false), three_reads(false)] {
        assert_eq!(translate_used(&w.0, Some((SRV_DWORD, w.1))).dxil, translate_uniform(&w, 0).dxil, "LARP_UNIFORM=0 changed the translation");
    }
}

/// The scalar read is marked uniform (more `WaveReadLaneFirst` than off; the pass counts
/// it: the positive control), the planted form differs from the exact one (the must-fail
/// control the device differential relies on).
#[test]
fn uniform_marks_the_scalar_read() {
    let w = scalar_srv_read();
    let off = translate_uniform(&w, 0);
    let before = super::xcost::uniform_counts();
    let on = translate_uniform(&w, SPEC_UNIFORM);
    let after = super::xcost::uniform_counts();
    assert!(after.0 > before.0, "the pass saw no read: {before:?} -> {after:?}");
    assert!(after.1 > before.1, "the pass marked no read: {before:?} -> {after:?}");
    assert!(read_firsts(&on.dxil) > read_firsts(&off.dxil), "no WaveReadLaneFirst added");
    let planted = translate_uniform(&w, SPEC_UNIFORM | SPEC_PLANT);
    assert_ne!(planted.dxil, on.dxil, "the planted form is the exact one: the control cannot fail");
}

#[test]
fn uniform_forms_validate() {
    let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) else {
        panic!("no DXIL validator: the forms are not checked");
    };
    for w in [scalar_srv_read(), dominated_read(false), three_reads(false)] {
        for bits in [0, SPEC_UNIFORM, SPEC_UNIFORM | SPEC_PLANT, SPEC_UNIFORM | SPEC_MAXMIN | SPEC_CLAMP] {
            let mut dxil = translate_uniform(&w, bits).dxil;
            v.validate(&mut dxil).unwrap_or_else(|e| panic!("uniform {bits}: {e}"));
        }
    }
}

/// `LARP_NATIVE_IR`: the listed program is translated with the exact passes (its fix goes),
/// any other program exactly as before; only the listed program's key changes.
#[test]
fn native_ir_runs_the_exact_passes_for_the_listed_program_only() {
    use super::xcost::NativeIrOverride;
    let w = maxmin_program(true, F_1_0);
    let off = translate(&w);
    assert!(fixes(&off.dxil) > 0, "the fix is not in the translation (positive control)");
    let h: u64 = 0x1234_5678_9ABC_DEF0;
    let listed = {
        let _l = NativeIrOverride::set(h);
        let _e = super::by_hash::enter_hash(h);
        translate(&w)
    };
    assert_eq!(fixes(&listed.dxil), 0, "the listed program kept its fix");
    let other = {
        let _l = NativeIrOverride::set(h);
        let _e = super::by_hash::enter_hash(h ^ 1);
        translate(&w)
    };
    assert_eq!(other.dxil, off.dxil, "an unlisted program changed");
    let d = [7u8; 32];
    let _l = NativeIrOverride::set(h);
    assert_ne!(super::by_hash::native_ir_keyed(h, d), d, "the listed program's key did not change");
    assert_eq!(super::by_hash::native_ir_keyed(h ^ 1, d), d, "an unlisted program's key changed");
    assert!(super::xcost::native_ir_count() > 0, "the positive control did not count the listed program");
}

/// `LARP_RECOMPILE=best`: the listed program is translated with its chosen set, byte for
/// byte as that set given as switches translates it (the set the device differential and
/// timing measured), any other program exactly as before; only the listed key changes.
#[test]
fn best_runs_the_chosen_set_for_the_listed_program_only() {
    use super::xcost::{BestOverride, Override, SpecOverride, parse_set};
    let w = maxmin_program(true, F_1_0);
    let off = translate(&w);
    assert!(fixes(&off.dxil) > 0, "the fix is not in the translation (positive control)");
    let h: u64 = 0x0FED_CBA9_8765_4321;
    let set = parse_set("maxmin,clamp,remat=2", false).unwrap();
    let switched = {
        let _o = Override::set(set.0, set.1, set.2);
        let _s = SpecOverride::set(set.3);
        let _e = super::by_hash::enter_hash(h);
        translate(&w)
    };
    assert_eq!(fixes(&switched.dxil), 0, "the set given as switches kept the fix");
    let before = super::xcost::best_count();
    let listed = {
        let _b = BestOverride::set(h, set);
        let _e = super::by_hash::enter_hash(h);
        translate(&w)
    };
    assert_eq!(listed.dxil, switched.dxil, "best's form is not the measured set's form");
    assert!(super::xcost::best_count() > before || super::xcost::best_count() > 0, "the positive control did not count the listed program");
    let other = {
        let _b = BestOverride::set(h, set);
        let _e = super::by_hash::enter_hash(h ^ 1);
        translate(&w)
    };
    assert_eq!(other.dxil, off.dxil, "an unlisted program changed");
    let d = [9u8; 32];
    let _b = BestOverride::set(h, set);
    assert_ne!(super::by_hash::best_keyed(h, d), d, "the listed program's key did not change");
    assert_eq!(super::by_hash::best_keyed(h ^ 1, d), d, "an unlisted program's key changed");
}

/// The shipped table parses whole (a line left out would silently keep a program's
/// translation), lists no program twice, and holds exact sets only (no probe).
#[test]
fn best_table_parses_whole() {
    let lines = super::xcost::BEST_TABLE.lines().filter(|l| !l.split('#').next().unwrap_or("").trim().is_empty()).count();
    let parsed = super::xcost::parse_best(super::xcost::BEST_TABLE);
    assert_eq!(parsed.len(), lines, "a table line does not parse");
    let mut hashes: Vec<u64> = parsed.iter().map(|e| e.0).collect();
    hashes.sort_unstable();
    hashes.dedup();
    assert_eq!(hashes.len(), parsed.len(), "a program is listed twice");
    for (h, set) in parsed {
        assert_eq!(set.3 & (super::xcost::SPEC_PROBE_LEGACY | super::xcost::SPEC_PROBE_MAXMIN | super::xcost::SPEC_PLANT), 0, "{h:016x}: not exact");
    }
}

/// NATIVE-RECOMP-1: `LARP_RECOMPILE=best:<hex>,...` takes the named rows only, `best` every
/// row, and a value of neither form no row (never every row).
#[test]
fn best_rows_are_their_own_switches() {
    use super::xcost::{BEST_TABLE, best_picks, best_rows_of, parse_best};
    let table: Vec<u64> = parse_best(BEST_TABLE).iter().map(|e| e.0).collect();
    let picked = |v: &str| -> Option<Vec<u64>> {
        let rows = best_rows_of(Some(v))?;
        Some(table.iter().copied().filter(|h| best_picks(&rows, *h)).collect())
    };
    assert!(table.len() >= 5, "the table lost a row");
    assert_eq!(picked("best"), Some(table.clone()));
    assert_eq!(picked(" best "), Some(table.clone()));
    // A row by its first eight digits, as a native's switch names its program.
    assert_eq!(picked("best:c7feccae"), Some(vec![0xC7FE_CCAE_4E01_E454]));
    assert_eq!(picked("best:C7FECCAE4E01E454, 8bbcbda6"), Some(vec![0x8BBC_BDA6_008E_AA37, 0xC7FE_CCAE_4E01_E454]));
    // Must not: the prefix of no row takes no row.
    assert_eq!(picked("best:deadbeef"), Some(Vec::new()));
    // Must not: a misspelt value is off, not every row.
    for off in ["", "1", "all", "bestx", "best:", "best:c7feccae,", "best:xyz", "best:c7feccae4e01e4540", "best c7feccae"] {
        assert_eq!(best_rows_of(Some(off)), None, "{off:?}");
    }
    assert_eq!(best_rows_of(None), None);
}

#[test]
fn parse_set_refuses_unknown_names_and_probes_outside_tests() {
    use super::xcost::parse_set;
    assert!(parse_set("maxmin,bogus", true).is_err());
    assert!(parse_set("probe-maxmin", false).is_err());
    assert!(parse_set("probe-maxmin", true).is_ok());
    assert_eq!(parse_set("", false).unwrap(), (super::xcost::F16_BITS, false, 0, 0));
    assert_eq!(parse_set("ir,loads=wide", false).unwrap().2, super::xcost::LOADS_ALL);
    assert!(!crate::SWITCHES.contains(&"LARP_RECOMPILE"), "best enters the listed programs' keys only");
}

// ---- on the devices ----

#[cfg(windows)]
mod gpu {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    use super::super::HostShader;
    use super::super::host::Host;
    use super::*;
    use crate::native::RootType;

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
        r.expect("resource")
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

    /// Runs a [`per_thread`] program once per base, `groups` groups of 1024 threads a
    /// dispatch; the dwords it stores, base by base.
    pub(super) fn run(host: &Host, shader: &HostShader, bases: &[u32], groups: u32) -> Result<Vec<u32>, String> {
        run_with(host, shader, bases, groups, None)
    }

    /// An upload buffer holding `words`.
    fn upload(device: &ID3D12Device, words: &[u32]) -> ID3D12Resource {
        let r = buffer(device, (words.len().max(1) * 4) as u64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        // SAFETY: a mapped upload buffer of at least `words.len()` dwords.
        unsafe {
            let mut at = std::ptr::null_mut();
            r.Map(0, None, Some(&mut at)).expect("Map");
            std::ptr::copy_nonoverlapping(words.as_ptr(), at.cast::<u32>(), words.len());
            r.Unmap(0, None);
        }
        r
    }

    /// [`run`], with `srv` the bytes of a read-only raw view: the table's list
    /// ([`super::super::shader::SLOT_TABLES`]) names the written view at heap slot 0
    /// for table dword 0 and this one at slot 1 for table dword [`super::SRV_DWORD`].
    pub(super) fn run_with(
        host: &Host,
        shader: &HostShader,
        bases: &[u32],
        groups: u32,
        srv: Option<&[u32]>,
    ) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        let per = u64::from(groups) * 1024 * 4;
        let total = per * bases.len() as u64;
        let e = |e: windows::core::Error| e.to_string();
        // SAFETY: D3D12 calls on live objects with valid descriptions; the list's
        // resources outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(e)?;
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(e)?;
            let target = buffer(device, per, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(e)?;
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: (per / 4) as u32,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            for k in 0..16 {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k * step };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            // The read-only view at slot 1 and the list naming it.
            let mut lists = None;
            let mut data = None;
            if let Some(words) = srv {
                let d = upload(device, words);
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: 0,
                            NumElements: words.len() as u32,
                            StructureByteStride: 0,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        },
                    },
                };
                device.CreateShaderResourceView(&d, Some(&desc), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + step });
                let mut list = vec![0u32; 64];
                list[(super::SRV_DWORD / 8) as usize] = 1;
                lists = Some(upload(device, &list));
                data = Some(d);
            }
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
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(reg, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                if (reg, kind) == (super::super::shader::SLOT_TABLES, 1)
                    && let Some(l) = &lists
                {
                    list.SetComputeRootShaderResourceView(param, l.GetGPUVirtualAddress());
                    continue;
                }
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            scratch.extend(lists.into_iter().chain(data));
            let dwords = shader.user_data_dwords().max(1) as usize;
            for (i, &base) in bases.iter().enumerate() {
                let mut ud = vec![0u32; dwords];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Constants, 0) => [base, 0, 0, 0][u.dword as usize],
                        (RootType::Table, 1) => 0,
                        // The first group of this part of the dispatch: one part.
                        (RootType::Other(super::super::shader::USER_GROUP_BASE), _) => 0,
                        other => return Err(format!("unexpected user data {other:?}")),
                    };
                }
                list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                list.Dispatch(groups, 1, 1);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&back, per * i as u64, &target, 0, per);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            list.Close().map_err(e)?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(e)?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(e)?;
            queue.Signal(&fence, 1).map_err(e)?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(err) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {err}"));
                }
                if start.elapsed().as_secs() > 600 {
                    return Err("the dispatches did not complete".to_owned());
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(e)?;
            let out = std::slice::from_raw_parts(p.cast::<u32>(), (total / 4) as usize).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// Bases of 1024 consecutive f32 patterns each: every exponent and sign with the
    /// last places around the rounding point of a normal half (ties included), the
    /// rounding points of every denormal half, the ends, and a spread elsewhere.
    pub(super) fn covering_bases() -> Vec<u32> {
        let mut b = Vec::new();
        for s in [0u32, 1] {
            for e in 0..256u32 {
                for m in [0u32, 0x1000 - 512, 0x2000 - 512, 0x40_1000 - 512, 0x7F_F000 - 512, 0x80_0000 - 1024] {
                    b.push(s << 31 | e << 23 | m);
                }
            }
            for e in 100..=113u32 {
                for p in 10..=23u32 {
                    let k = 1u32 << p;
                    for m in [k - 512, (3 * k).wrapping_sub(512)] {
                        b.push(s << 31 | e << 23 | (m & 0x7F_FC00));
                    }
                }
            }
        }
        let mut x = 0x9E37_79B9u32;
        for _ in 0..1024 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            b.push(x & !0x3FF);
        }
        b.sort_unstable();
        b.dedup();
        b
    }

    fn check(form: u8, bases: &[u32], groups: u32) {
        check_on(form, bases, groups, false);
    }

    /// [`check`]; with `warp_tiny`, WARP (the software device, not a target of the
    /// switch) may round the other way (one unit in the half's last place: it was seen
    /// to drop the bits below the half's last place, 0x38801001 to 0x0400); those
    /// differences are counted and printed, any other one fails, and the hardware
    /// adapter must still be exact everywhere.
    fn check_on(form: u8, bases: &[u32], groups: u32, warp_tiny: bool) {
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let shader = translate_with(&narrow_program(), form, false);
        let mut ran = 0;
        let mut hardware = false;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let mut tiny = 0u64;
            let mut first_tiny = None;
            let host = match device(warp) {
                Ok(h) => h,
                Err(e) => {
                    eprintln!("no SM 6.6 {label} device ({e}); skipped");
                    continue;
                }
            };
            for chunk in bases.chunks(64) {
                let got = run(&host, &shader, chunk, groups).unwrap_or_else(|e| panic!("{label}: {e}"));
                let per = groups as usize * 1024;
                for (k, &base) in chunk.iter().enumerate() {
                    for t in 0..per {
                        let x = base.wrapping_add(t as u32);
                        let want = bits_model(x);
                        let have = got[k * per + t] & 0xFFFF;
                        if have != want && warp && warp_tiny && have.abs_diff(want) == 1 {
                            tiny += 1;
                            first_tiny.get_or_insert((x, have, want));
                            continue;
                        }
                        assert_eq!(have, want, "{label}, LARP_F16_NATIVE={form}: f32 {x:#010x} narrowed to {have:#06x}, the bit form {want:#06x}");
                    }
                }
            }
            if let Some((x, have, want)) = first_tiny {
                eprintln!("{label}, LARP_F16_NATIVE={form}: {tiny} values rounded the other way (first: f32 {x:#010x} to {have:#06x}, the bit form {want:#06x}): the form is not exact on this device");
            }
            hardware |= !warp;
            ran += 1;
        }
        assert!(ran > 0, "no SM 6.6 device");
        if warp_tiny {
            assert!(hardware, "no hardware adapter: the native form was not checked where it is meant to run");
        }
    }

    #[test]
    fn cut_half_rounding_modes_and_planted_zero() {
        use super::super::xcost::{CUT_HALF, SPEC_PLANT, SpecOverride};
        let _on = SpecOverride::set(CUT_HALF);
        check(F16_BITS, &covering_bases(), 1);
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let host = device(false).expect("SM 6.6 device");
        let w = per_thread(&[vop2(V_CVT_PKRTZ_F16_F32, 2, v(1), 1)]);
        let make = |bits| {
            let _arm = SpecOverride::set(bits);
            translate_with(&w, F16_BITS, false)
        };
        let (off, on, planted) = (make(0), make(CUT_HALF), make(CUT_HALF | SPEC_PLANT));
        assert_ne!(on.dxil, off.dxil);
        let mut caught = false;
        for chunk in covering_bases().chunks(64) {
            let want = run(&host, &off, chunk, 1).unwrap();
            assert_eq!(run(&host, &on, chunk, 1).unwrap(), want);
            if !caught { caught = run(&host, &planted, chunk, 1).unwrap() != want; }
        }
        assert!(caught);
    }

    /// The three arms of a cut over `bases`: off, on, planted. On must equal off for every
    /// lane; the planted form must differ somewhere (the test can fail). Returns whether
    /// the plant was caught.
    fn cut_arms(host: &Host, w: &[u32], bit: u32, bases: &[u32], label: &str) -> bool {
        use super::super::xcost::{SPEC_PLANT, SpecOverride};
        let make = |bits| {
            let _arm = SpecOverride::set(bits);
            translate_with(w, F16_BITS, false)
        };
        let (off, on, planted) = (make(0), make(bit), make(bit | SPEC_PLANT));
        assert_ne!(on.dxil, off.dxil, "{label}: the cut does not reach this program");
        let mut caught = false;
        for chunk in bases.chunks(256) {
            let want = run(host, &off, chunk, 1).unwrap();
            let got = run(host, &on, chunk, 1).unwrap();
            if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
                panic!("{label}: lane {i} (base {:#x}): on {:#x}, off {:#x}", chunk[i / 1024], got[i], want[i]);
            }
            if !caught {
                caught = run(host, &planted, chunk, 1).unwrap() != want;
            }
        }
        caught
    }

    /// `LARP_CUT_CLASS`: `v_cmp_class_f32/f16` with a constant mask as range tests gives
    /// the generic form's answer for every class of input (all f16 values; f32 at every
    /// exponent, both signs, signalling and quiet NaNs) and 34 masks; the planted form
    /// (the signalling-NaN bit dropped) is caught.
    #[test]
    fn cut_class_matches_the_generic_form_and_catches_a_dropped_class() {
        use super::super::xcost::CUT_CLASS;
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let host = device(false).expect("SM 6.6 device");
        let mut masks = vec![0u32, 0x3, 0x1, 0x2, 0x204, 0x60, 0x90, 0x108, 0x3fc, 0x1f8, 0x3ff, 0x21f, 0x3e0, 0x1e, 0x3c3];
        masks.extend((0..10).map(|k| 1u32 << k));
        let mut x = 0x1234_5678u32;
        masks.extend((0..9).map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x & 0x3ff
        }));
        let f32_bases = covering_bases();
        let f16_bases: Vec<u32> = (0..64).map(|i| i << 10).collect();
        let mut caught = 0;
        for (op, bases, label) in [(0x88u32, &f32_bases, "f32"), (0x8f, &f16_bases, "f16")] {
            for &mask in &masks {
                let w = per_thread(&[
                    vop1(V_MOV_B32, 3, 255),
                    mask,
                    vop1(V_MOV_B32, 6, int(1)),
                    0x7C00_0000 | op << 17 | 3 << 9 | v(1),
                    vop2(0x01, 2, int(0), 6),
                ]);
                if mask & 1 == 0 {
                    // Nothing to plant: the planted form only drops bit 0.
                    let make = |bits| {
                        let _arm = super::super::xcost::SpecOverride::set(bits);
                        translate_with(&w, F16_BITS, false)
                    };
                    let (off, on) = (make(0), make(CUT_CLASS));
                    for chunk in bases.chunks(256) {
                        assert_eq!(run(&host, &on, chunk, 1).unwrap(), run(&host, &off, chunk, 1).unwrap(), "{label} mask {mask:#x}");
                    }
                    continue;
                }
                caught += usize::from(cut_arms(&host, &w, CUT_CLASS, bases, &format!("{label} mask {mask:#x}")));
            }
        }
        assert!(caught > 0, "the planted class form was never caught");
    }

    /// `LARP_CUT_UBFE`: `v_bfe_u32/i32` as DXIL Ubfe/Ibfe gives the shifts-and-masks form's
    /// field for every offset and width (0..=31 each) on several values; the planted form
    /// (offsets 16 and up read as 0..15) is caught.
    #[test]
    fn cut_ubfe_matches_every_offset_and_width_and_catches_a_wrong_offset() {
        use super::super::xcost::CUT_UBFE;
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let host = device(false).expect("SM 6.6 device");
        // v1 = base + t: the offset is bits 5..9 of v1, the width bits 10..14.
        let mut bases: Vec<u32> = (0..32).map(|i| i << 10).collect();
        bases.extend((0..32u32).map(|i| 0x8000_0000 | i << 10 | 0x5a5a_0000));
        bases.extend((0..32u32).map(|i| 0xffff_0000 | i << 10));
        for (op, label) in [(0x148u32, "u32"), (0x149, "i32")] {
            let w = per_thread(&[
                vop2(0x16, 3, int(5), 1),
                vop2(0x16, 4, int(10), 1),
                0x35 << 26 | op << 16 | 2,
                v(4) << 18 | v(3) << 9 | v(1),
            ]);
            assert!(cut_arms(&host, &w, CUT_UBFE, &bases, &format!("v_bfe_{label}")), "{label}: planted not caught");
        }
    }

    /// `LARP_CUT_MUL24`: `v_mul_u32_u24` and `v_mad_u32_u24` with the factors masked to 24
    /// bits give the shifted form's product for factors with every high byte; the planted
    /// form (23 bits) is caught.
    #[test]
    fn cut_mul24_matches_and_catches_a_short_mask() {
        use super::super::xcost::CUT_MUL24;
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let host = device(false).expect("SM 6.6 device");
        let bases = covering_bases();
        // v3 = v1 >> 5, v4 = v1 >> 10.
        let pre = [vop2(0x16, 3, int(5), 1), vop2(0x16, 4, int(10), 1)];
        let mut mul = pre.to_vec();
        mul.push(vop2(0x0b, 2, v(1), 3));
        assert!(cut_arms(&host, &per_thread(&mul), CUT_MUL24, &bases, "v_mul_u32_u24"));
        let mut mad = pre.to_vec();
        mad.extend([0x35 << 26 | 0x143 << 16 | 2, v(4) << 18 | v(3) << 9 | v(1)]);
        assert!(cut_arms(&host, &per_thread(&mad), CUT_MUL24, &bases, "v_mad_u32_u24"));
    }

    /// The bit form on the devices is its model (so the model is the reference).
    #[test]
    fn f16_bit_form_on_the_devices_is_its_model() {
        check(F16_BITS, &covering_bases(), 1);
    }

    #[test]
    fn f16_add_form_on_the_devices_is_the_bit_form() {
        check(F16_ADD, &covering_bases(), 1);
    }

    /// The deciding test of `LARP_F16_NATIVE=1`: where the host's narrowing does not
    /// round to nearest even, it fails, and the form must not be used on that host.
    #[test]
    fn f16_native_form_on_the_devices_is_the_bit_form() {
        check_on(F16_NATIVE, &covering_bases(), 1, true);
    }

    /// Every f32 on the hardware adapter (4,096 groups a dispatch); long: run by hand
    /// (`--ignored`) with no game up.
    #[test]
    #[ignore = "every f32 on the device: minutes; run by hand with no game up"]
    fn f16_forms_on_the_hardware_for_every_f32() {
        for form in [F16_ADD, F16_NATIVE] {
            let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let shader = translate_with(&narrow_program(), form, false);
            let host = device(false).expect("hardware device");
            let per = 4096u64 * 1024;
            let bases: Vec<u32> = (0..(1u64 << 32) / per).map(|k| (k * per) as u32).collect();
            for chunk in bases.chunks(4) {
                let got = run(&host, &shader, chunk, 4096).expect("run");
                for (k, &base) in chunk.iter().enumerate() {
                    for t in 0..per as usize {
                        let x = base.wrapping_add(t as u32);
                        assert_eq!(got[k * per as usize + t] & 0xFFFF, bits_model(x), "form {form}: {x:#010x}");
                    }
                }
            }
        }
    }

    /// The pow program's results with the guard proved away are the guarded ones, bit
    /// for bit, on the devices, over every unsigned input pattern class.
    #[test]
    fn legacy_proved_results_are_the_guarded_ones() {
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for c in [F_2_0, F_0_5] {
            let w = pow_program(c);
            let (off, on) = (translate(&w), translate_with(&w, F16_BITS, true));
            assert_ne!(off.dxil, on.dxil);
            let bases: Vec<u32> = (0..64u32).map(|k| k << 26).chain([0, 1024, 0xFFFF_FC00]).collect();
            let mut ran = 0;
            for warp in [false, true] {
                let Ok(host) = device(warp) else { continue };
                let a = run(&host, &off, &bases, 1).expect("off");
                let b = run(&host, &on, &bases, 1).expect("on");
                assert_eq!(a, b, "warp {warp}: the proved program's results differ");
                ran += 1;
            }
            assert!(ran > 0, "no SM 6.6 device");
        }
    }

    /// The joined and reused reads give what the separate reads give, and what the
    /// reads' model gives (the positive control that the data view is the one read),
    /// on the devices.
    #[test]
    fn loads_forms_on_the_devices_are_the_separate_reads() {
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let groups = 2u32;
        let n = (groups * 1024 * 4 + 16) as usize;
        let data: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(0x9E37_79B9) ^ i >> 3).collect();
        let three = |_: usize| data[0].wrapping_add(data[1]).wrapping_add(data[2]);
        let dom = |t: usize| if t < 64 { data[4 * t].wrapping_mul(2) } else { data[4 * t] };
        let cases: [(&str, Reads, &dyn Fn(usize) -> u32); 2] =
            [("three reads", three_reads(false), &three), ("a dominated read", dominated_read(false), &dom)];
        let mut ran = 0;
        for warp in [false, true] {
            let Ok(host) = device(warp) else { continue };
            for (what, w, model) in &cases {
                for loads in [0, LOADS_WIDE, LOADS_DOM, LOADS_WIDE | LOADS_DOM] {
                    let shader = translate_loads(w, loads);
                    let got = run_with(&host, &shader, &[0], groups, Some(&data)).expect("run");
                    for (t, &have) in got.iter().enumerate() {
                        assert_eq!(have, model(t), "warp {warp}, {what}, LARP_XLATE_LOADS={loads}: thread {t}");
                    }
                }
            }
            ran += 1;
        }
        assert!(ran > 0, "no SM 6.6 device");
    }

    /// GPU-RECOMPILE-1: the max/min programs with the fix proved away give the fixed
    /// results, bit for bit, on the devices over every input class; the planted form
    /// (FMax <-> FMin at the sites left out) must differ (the control that the sites are
    /// compared).
    #[test]
    fn maxmin_proved_results_are_the_fixed_ones() {
        let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let bases: Vec<u32> = (0..64u32).map(|k| k << 26).chain([0, 1024, 0x8000_0000, 0xFFFF_FC00]).collect();
        let mut ran = 0;
        for warp in [false, true] {
            let Ok(host) = device(warp) else { continue };
            for (max, c) in [(true, F_1_0), (false, F_1_0), (true, F_NEG_1_0), (false, F_0_5)] {
                let w = maxmin_program(max, c);
                let (off, on) = (translate(&w), translate_spec(&w, SPEC_MAXMIN));
                assert_ne!(off.dxil, on.dxil);
                let a = run(&host, &off, &bases, 1).expect("off");
                let b = run(&host, &on, &bases, 1).expect("on");
                assert_eq!(a, b, "warp {warp}, max {max}, c {c}: the proved program's results differ");
                let p = run(&host, &translate_spec(&w, SPEC_MAXMIN | SPEC_PLANT), &bases, 1).expect("planted");
                assert_ne!(a, p, "warp {warp}, max {max}, c {c}: the planted form was not caught");
            }
            ran += 1;
        }
        assert!(ran > 0, "no SM 6.6 device");
    }

}
