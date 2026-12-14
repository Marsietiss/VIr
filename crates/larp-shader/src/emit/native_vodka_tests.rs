//! VODKA-PORT-1 item2: the four ported VODKA compute replacements (f0c91b4d MaterialMasks,
//! eae3498e raster classify counts, a25ed0e3 Poisson projection, b1317a69 radix scatter) against
//! their translations, on the device, through the DC-NATIVE-1/2 native.rs CHECK-mode framework
//! (`shaders/replace-vodka/<hash>.compute.hlsl` + `shaders/native/native_check.hlsli`).
//!
//! This is the differential the production replace-folder path was merged without: the replacement
//! is compiled -O3 WITHOUT -Gis and is NOT known exact (VODKA-SCOUT-1). Each program is judged here
//! (replacement vs translation on synthetic inputs, a stated tolerance, a planted wrong version that
//! MUST fail, the check-mode record, and card time) BEFORE its LARP_VODKA_* switch may be enabled.
//! The production fused form is unchanged (the NATIVE_CHECK / NATIVE_PLANTED scaffolding is inert
//! without those defines); this module compiles the variants at test time, as DC-NATIVE-2 does.
//!
//! The console containers stay outside the tree: `LARP_NATIVE_DIR=<folder of <hash16>.cdxil>`
//! (staged in builds/larp-vodka-port/cont/), then
//! `cargo test -p larp-shader --lib native_vodka -- --ignored --nocapture --test-threads=1`.
//!
//! The harness binds what the TRANSLATION binds (its own DXIL via `typed_entries`), reusing
//! `native_dc2_tests`'s device run, extended for the gaps these programs need: a 3-D texel UAV
//! (a25ed0e3), a raw byte-address UAV (eae3498e), and a scatter whose atomic order is racy on both
//! sides (b1317a69, compared as per-bucket multisets, not position-wise).

use std::collections::BTreeMap;

use windows::Win32::Graphics::Direct3D12::*;

use super::native_dc2_tests::{
    base_case, compare, coverage, dumpbin, native_from, run, set_raw, set_tex, set_tex3,
    translate_as_launched, typed_entries, Case, Data, Out, Rng, Ty, SENTINEL, SLOT_SCRATCH,
};
use super::host::{Host, GPU_TEST_LOCK};

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn dir() -> std::path::PathBuf {
    std::path::PathBuf::from(env("LARP_NATIVE_DIR").expect("LARP_NATIVE_DIR names the folder of <hash16>.cdxil"))
}

/// The four programs of this task (hash16, switch, free check dword the translation does not read).
const VODKA: [(&str, &str, u32); 4] = [
    ("a25ed0e3d4d521ba", "LARP_VODKA_A25ED0E3", 6),
    ("eae3498e6553afa8", "LARP_VODKA_EAE3498E", 7),
    ("b1317a69b11072be", "LARP_VODKA_B1317A69", 7),
    ("f0c91b4d2578f5bf", "LARP_VODKA_F0C91B4D", 7),
];

fn container(hash: &str) -> Vec<u8> {
    std::fs::read(dir().join(format!("{hash}.cdxil"))).unwrap_or_else(|e| panic!("{hash} container: {e}"))
}

/// Prints each program's translated interface and typed entries (the contract the native code is
/// written against), and writes its DXIL beside the container. Run first to confirm the free check
/// dword is unread and the parser recovers the program's views.
#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR: run by hand"]
fn native_vodka_interfaces() {
    for (hash, switch, check_dword) in VODKA {
        let c = container(hash);
        let t = translate_as_launched(&c);
        let typed = typed_entries(&dumpbin(&t.dxil));
        eprintln!(
            "{hash} ({switch}): dxil {} B; user data {:?}; root cbv {:?} srv {:?} uav {:?}; indexed {}; samplers {:?}; static {:?}; half {:?}",
            t.dxil.len(),
            t.user_data.iter().map(|u| (u.index, u.root, u.slot, u.dword)).collect::<Vec<_>>(),
            t.root_cbvs, t.root_srvs, t.root_uavs, t.root_indexed_views.len(),
            t.samplers, t.static_samplers, t.half_views,
        );
        eprintln!("{hash}: typed entries {typed:?}; constant reads {:?}", t.constant_reads);
        let reads_check = t.user_data.iter().any(|u| u.index == check_dword);
        eprintln!("{hash}: free check dword {check_dword} read by translation: {reads_check} (must be false)");
        std::fs::write(dir().join(format!("{hash}.translated.dxil")), &t.dxil).expect("write");
    }
}

// ---------------------------------------------------------------------------------------------
// a25ed0e3d4d521ba: CS_ProjectionIteration, the 3-D fluid/volumetric Poisson Jacobi step.
// ---------------------------------------------------------------------------------------------

const REL_A25: f32 = 0.0078125; // 2^-7
const ABS_A25: f32 = 0.0078125;

/// A Poisson case: a `g`-group-per-axis grid of 4x4x4 voxel blocks over a (g*4+2)^3 texture (the
/// +1 halo each side). `mode` 0 base, 1 solid voxels (NaN centres skipped), 2 zero divergence.
/// src (tab1+64) carries pressure (.x) + divergence (.y); dst (tab1+32) is the output (.y read back
/// and preserved); the raw param buffer (tab1+0) carries the grid spacing h at +168.
pub(super) fn case_a25(typed: &BTreeMap<(u32, u32), Ty>, g: u32, seed: u64, mode: u32) -> Case {
    let d = g * 4 + 2;
    let mut c = base_case("a25", typed, &[(1, 0)], d, d, seed, &mut |rng, _k, _ty| {
        [rng.f(-1.0, 1.0).to_bits(), rng.f(-0.5, 0.5).to_bits(), 0, 0]
    });
    c.groups = (g, g, g);
    let n = (d * d * d) as usize;
    let mut rng = Rng::new(seed ^ 0xa25e);
    // src: pressure + divergence; a solid (NaN) centre where mode 1 and the voxel is interior-ish.
    let src: Vec<[u32; 4]> = (0..n).map(|i| {
        let solid = mode == 1 && (i % 7 == 3);
        let p = if solid { f32::NAN.to_bits() } else { rng.f(-1.0, 1.0).to_bits() };
        let div = if mode == 2 { 0.0 } else { rng.f(-0.5, 0.5) };
        [p, div.to_bits(), 0, 0]
    }).collect();
    set_tex3(&mut c, (1, 2), d, d, d, src);
    // dst: sentinel output, .y a real value the step reads and preserves.
    let dst: Vec<[u32; 4]> = (0..n).map(|_| [SENTINEL, rng.f(-1.0, 1.0).to_bits(), SENTINEL, SENTINEL]).collect();
    set_tex3(&mut c, (1, 1), d, d, d, dst);
    // param buffer: grid spacing h at byte +168 (dword 42).
    let mut param = vec![0u32; 1024];
    param[42] = 1.0f32.to_bits();
    set_raw(&mut c, (1, 0), param);
    c
}

#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR: run by hand"]
fn native_vodka_a25ed0e3_on_the_device() {
    let _one = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let hash = "a25ed0e3d4d521ba";
    let t = translate_as_launched(&container(hash));
    let typed = typed_entries(&dumpbin(&t.dxil));
    // The parser must recover the two 3-D UAV views (dst tab1+32 -> (1,1), src tab1+64 -> (1,2));
    // a missing one would make the inputs vacuous, so refuse rather than guess.
    assert_eq!(typed.get(&(1, 1)), Some(&Ty::RwTex3F), "{hash}: dst 3-D view not recovered: {typed:?}");
    assert_eq!(typed.get(&(1, 2)), Some(&Ty::RwTex3F), "{hash}: src 3-D view not recovered: {typed:?}");
    let host = Host::new().expect("device");
    let (root, t_pso) = host.compute_pipeline(&t).expect("the translation's pipeline");
    let pso = |defs: &[&str]| host.compute_pipeline_with(&root, &native_from("replace-vodka", hash, defs)).expect("a native pipeline");
    let fused = pso(&[]);
    let exact = pso(&["NATIVE_EXACT"]);
    let planted1 = pso(&["NATIVE_PLANTED=1"]);
    let planted2 = pso(&["NATIVE_PLANTED=2"]);
    let check = pso(&["NATIVE_CHECK"]);
    let check_p1 = pso(&["NATIVE_CHECK", "NATIVE_PLANTED=1"]);
    let check_p2 = pso(&["NATIVE_CHECK", "NATIVE_PLANTED=2"]);
    let (mut p1_caught, mut p2_caught, mut ck1_caught, mut ck2_caught) = (false, false, false, false);
    for mode in 0..3u32 {
        let case = case_a25(&typed, 4, 100 + u64::from(mode), mode);
        let tr = run(&host, &root, &t, &[&t_pso], &case, 1, None);
        let (all, wrote, finite, distinct) = coverage(&tr);
        eprintln!("{hash} case {mode}: {all} values, {wrote} written, {finite} finite, {distinct} distinct");
        assert!(wrote > 0, "{hash} case {mode}: the translation wrote nothing (inputs do not reach its stores)");
        let fu = run(&host, &root, &t, &[&fused], &case, 1, None);
        let cf = compare(&tr, &fu, REL_A25, ABS_A25);
        eprintln!("{hash} case {mode}: fused vs translation: {} equal, {} within, {} beyond, {} classes, max rel {:e}", cf.equal, cf.within, cf.beyond, cf.classes, cf.max_rel);
        assert!(cf.beyond == 0 && cf.classes == 0, "{hash} case {mode}: fused beyond tolerance or class change");
        let ex = run(&host, &root, &t, &[&exact], &case, 1, None);
        let ce = compare(&tr, &ex, REL_A25, ABS_A25);
        assert!(ce.beyond == 0 && ce.classes == 0, "{hash} case {mode}: exact beyond tolerance");
        let p1 = run(&host, &root, &t, &[&planted1], &case, 1, None);
        let c1 = compare(&tr, &p1, REL_A25, ABS_A25);
        eprintln!("{hash} case {mode}: planted 1 (halved pressure): {} beyond, {} classes", c1.beyond, c1.classes);
        p1_caught |= c1.beyond > 0 || c1.classes > 0;
        let p2 = run(&host, &root, &t, &[&planted2], &case, 1, None);
        let c2 = compare(&tr, &p2, REL_A25, ABS_A25);
        eprintln!("{hash} case {mode}: planted 2 (1.5x pressure): {} beyond, {} classes", c2.beyond, c2.classes);
        p2_caught |= c2.beyond > 0 || c2.classes > 0;
        // Check mode as the layer runs it: translation first, then the check variant; the title's
        // texels restored, the record's counts the comparison's.
        let word = SLOT_SCRATCH | 5u32 << 21;
        let ck = run(&host, &root, &t, &[&t_pso, &check], &case, 1, Some((6, word)));
        let cr = compare(&ck, &tr, REL_A25, ABS_A25);
        assert!(cr.beyond == 0 && cr.classes == 0, "{hash} case {mode}: check mode changed the translation's texels");
        eprintln!("{hash} case {mode}: check record {:?}", &ck.record[..10]);
        assert_eq!(ck.record[0], 6, "{hash} case {mode}: record number");
        assert_eq!(ck.record[1], case.groups.0 * case.groups.1 * case.groups.2, "{hash} case {mode}: groups counted");
        assert!(ck.record[2] > 0, "{hash} case {mode}: no values compared (vacuous observer)");
        assert_eq!(ck.record[5], 0, "{hash} case {mode}: check beyond tolerance");
        assert_eq!(ck.record[6], 0, "{hash} case {mode}: check class changes");
        let kp1 = run(&host, &root, &t, &[&t_pso, &check_p1], &case, 1, Some((6, word)));
        ck1_caught |= kp1.record[5] > 0;
        let kp2 = run(&host, &root, &t, &[&t_pso, &check_p2], &case, 1, Some((6, word)));
        ck2_caught |= kp2.record[5] > 0;
    }
    assert!(p1_caught, "{hash}: planted 1 never caught");
    assert!(p2_caught, "{hash}: planted 2 never caught");
    assert!(ck1_caught, "{hash}: check observer never saw planted 1 (vacuous)");
    assert!(ck2_caught, "{hash}: check observer never saw planted 2 (vacuous)");
    // Card time on a larger grid (the title's fluid grid is larger still: the run decides).
    let big = case_a25(&typed, 16, 900, 0);
    let reps: u32 = env("LARP_NATIVE_REPS").map_or(16, |r| r.parse().expect("reps"));
    let med = |p: &ID3D12PipelineState| {
        let mut v: Vec<f64> = (0..5).map(|_| run(&host, &root, &t, &[p], &big, reps, None).us).collect();
        v.sort_by(f64::total_cmp);
        v[2]
    };
    let (tt, te, tf) = (med(&t_pso), med(&exact), med(&fused));
    eprintln!("{hash} card time (16^3 groups = 64^3 voxels), median of 5 x {reps}: translation {tt:.2} us, exact {te:.2} us ({:.2}x), fused {tf:.2} us ({:.2}x)", tt / te, tt / tf);
}

/// Replace a typed-buffer entry's contents (four dwords an element).
fn set_buf(c: &mut Case, k: (u32, u32), elems: Vec<[u32; 4]>) {
    if let Some((_, Data::Buf(v))) = c.views.get_mut(&k) {
        *v = elems;
    }
}

// ---------------------------------------------------------------------------------------------
// eae3498e6553afa8: CS_CalcRasterClassificationListCounts. 25 bin counts per 1024-tile group,
// stored as raw uints (RWByteAddressBuffer). Integer output: tolerance 0 (bit-exact).
// ---------------------------------------------------------------------------------------------

/// A classify case: `total_tiles` tiles in a tiles_x-wide grid, `flags` the dispatch flags.
/// tab1+96 CBV = (flags, totalTiles, tilesX); tab1+0 raw screenSize at +68; tab0+1920 classBuf
/// (RWBuffer<float4> used READ-ONLY) carries the per-tile classification words; tab1+64 outBuf
/// (RWByteAddressBuffer) is the count output.
fn case_eae(typed: &BTreeMap<(u32, u32), Ty>, total_tiles: u32, tiles_x: u32, flags: u32, seed: u64) -> Case {
    let mut c = base_case("eae", typed, &[(1, 0)], 16, 16, seed, &mut |rng, _k, _ty| {
        [rng.u(), 0, 0, 0]
    });
    let groups = (total_tiles + 1023) / 1024;
    c.groups = (groups, 1, 1);
    let mut rng = Rng::new(seed ^ 0xeae3);
    let tiles_y = (total_tiles + tiles_x - 1) / tiles_x;
    // CBV (tab1+96 -> entry (1,3)): flags, totalTiles, tilesX at dwords 0,1,2.
    let mut cbv = vec![0u32; 1024];
    cbv[0] = flags;
    cbv[1] = total_tiles;
    cbv[2] = tiles_x;
    c.heap_consts.insert((1, 3), cbv);
    // raw screenSize (tab1+0) at byte +68 -> dwords 17,18.
    let mut dim = vec![0u32; 1024];
    dim[17] = ((tiles_x * 16) as f32).to_bits();
    dim[18] = ((tiles_y * 16) as f32).to_bits();
    set_raw(&mut c, (1, 0), dim);
    // classBuf (tab0+1920 -> entry (0,60)): read at (totalTiles<<1)+tileIdx, so size 3*totalTiles.
    // Each word: bit0 set (classified) + a spread of the bin-selecting bits.
    let nclass = (total_tiles as usize) * 3 + 16;
    let class: Vec<[u32; 4]> = (0..nclass).map(|_| {
        let v = rng.u() | 1u32;
        [v, 0, 0, 0]
    }).collect();
    set_buf(&mut c, (0, 60), class);
    // outBuf (tab1+64 -> entry (1,2)): sentinel raw output, groups*25 dwords (+ slack).
    if let Some((_, Data::Raw(v))) = c.views.get_mut(&(1, 2)) {
        *v = vec![SENTINEL; (groups as usize) * 25 + 64];
    }
    // count_idx / group base dwords are 0 (the harness sets Other roots to 0).
    c
}

#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR: run by hand"]
fn native_vodka_eae3498e_on_the_device() {
    let _one = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let hash = "eae3498e6553afa8";
    let t = translate_as_launched(&container(hash));
    let typed = typed_entries(&dumpbin(&t.dxil));
    assert_eq!(typed.get(&(0, 60)), Some(&Ty::RwBufF), "{hash}: classBuf view not recovered: {typed:?}");
    assert_eq!(typed.get(&(1, 2)), Some(&Ty::RwRaw), "{hash}: outBuf raw UAV not recovered: {typed:?}");
    let host = Host::new().expect("device");
    let (root, t_pso) = host.compute_pipeline(&t).expect("the translation's pipeline");
    let pso = |defs: &[&str]| host.compute_pipeline_with(&root, &native_from("replace-vodka", hash, defs)).expect("a native pipeline");
    let fused = pso(&[]);
    let exact = pso(&["NATIVE_EXACT"]);
    let planted1 = pso(&["NATIVE_PLANTED=1"]);
    let planted2 = pso(&["NATIVE_PLANTED=2"]);
    let check = pso(&["NATIVE_CHECK"]);
    let check_p1 = pso(&["NATIVE_CHECK", "NATIVE_PLANTED=1"]);
    let check_p2 = pso(&["NATIVE_CHECK", "NATIVE_PLANTED=2"]);
    let (mut p1_caught, mut p2_caught, mut ck1_caught, mut ck2_caught) = (false, false, false, false);
    // Integer counts: tolerance 0 (bit-exact). Cases: base, flags bit8, ragged last group, 1 group.
    let cases = [(2048u32, 64u32, 0u32), (2048, 64, 0x100), (3000, 70, 0), (512, 32, 0x100)];
    for (mode, (tt, tx, fl)) in cases.iter().enumerate() {
        let case = case_eae(&typed, *tt, *tx, *fl, 300 + mode as u64);
        let tr = run(&host, &root, &t, &[&t_pso], &case, 1, None);
        let (all, wrote, finite, distinct) = coverage(&tr);
        eprintln!("{hash} case {mode} (tiles {tt}, x {tx}, flags {fl:#x}): {all} values, {wrote} written, {finite} finite, {distinct} distinct");
        assert!(wrote > 0, "{hash} case {mode}: the translation wrote nothing");
        let fu = run(&host, &root, &t, &[&fused], &case, 1, None);
        let cf = compare(&tr, &fu, 0.0, 0.0);
        eprintln!("{hash} case {mode}: fused vs translation (bit-exact): {} equal, {} beyond, {} classes", cf.equal, cf.beyond, cf.classes);
        assert!(cf.beyond == 0 && cf.classes == 0, "{hash} case {mode}: fused counts differ");
        let ex = run(&host, &root, &t, &[&exact], &case, 1, None);
        let ce = compare(&tr, &ex, 0.0, 0.0);
        assert!(ce.beyond == 0 && ce.classes == 0, "{hash} case {mode}: exact counts differ");
        let p1 = run(&host, &root, &t, &[&planted1], &case, 1, None);
        let c1 = compare(&tr, &p1, 0.0, 0.0);
        eprintln!("{hash} case {mode}: planted 1 (count+1): {} beyond, {} classes", c1.beyond, c1.classes);
        p1_caught |= c1.beyond > 0 || c1.classes > 0;
        let p2 = run(&host, &root, &t, &[&planted2], &case, 1, None);
        let c2 = compare(&tr, &p2, 0.0, 0.0);
        eprintln!("{hash} case {mode}: planted 2 (count=0): {} beyond, {} classes", c2.beyond, c2.classes);
        p2_caught |= c2.beyond > 0 || c2.classes > 0;
        let word = SLOT_SCRATCH | 5u32 << 21;
        let ck = run(&host, &root, &t, &[&t_pso, &check], &case, 1, Some((7, word)));
        let cr = compare(&ck, &tr, 0.0, 0.0);
        assert!(cr.beyond == 0 && cr.classes == 0, "{hash} case {mode}: check mode changed the translation's counts");
        eprintln!("{hash} case {mode}: check record {:?}", &ck.record[..10]);
        assert_eq!(ck.record[0], 6, "{hash} case {mode}: record number");
        assert_eq!(ck.record[1], case.groups.0, "{hash} case {mode}: groups counted");
        assert!(ck.record[2] > 0, "{hash} case {mode}: no values compared (vacuous observer)");
        assert_eq!(ck.record[5], 0, "{hash} case {mode}: check beyond tolerance");
        let kp1 = run(&host, &root, &t, &[&t_pso, &check_p1], &case, 1, Some((7, word)));
        ck1_caught |= kp1.record[5] > 0;
        let kp2 = run(&host, &root, &t, &[&t_pso, &check_p2], &case, 1, Some((7, word)));
        ck2_caught |= kp2.record[5] > 0;
    }
    assert!(p1_caught, "{hash}: planted 1 never caught");
    assert!(p2_caught, "{hash}: planted 2 never caught");
    assert!(ck1_caught, "{hash}: check observer never saw planted 1 (vacuous)");
    assert!(ck2_caught, "{hash}: check observer never saw planted 2 (vacuous)");
    let big = case_eae(&typed, 65536, 256, 0, 900);
    let reps: u32 = env("LARP_NATIVE_REPS").map_or(16, |r| r.parse().expect("reps"));
    let med = |p: &ID3D12PipelineState| {
        let mut v: Vec<f64> = (0..5).map(|_| run(&host, &root, &t, &[p], &big, reps, None).us).collect();
        v.sort_by(f64::total_cmp);
        v[2]
    };
    let (tt, te, tf) = (med(&t_pso), med(&exact), med(&fused));
    eprintln!("{hash} card time (65536 tiles, 64 groups), median of 5 x {reps}: translation {tt:.2} us, exact {te:.2} us ({:.2}x), fused {tf:.2} us ({:.2}x)", tt / te, tt / tf);
}

// ---------------------------------------------------------------------------------------------
// b1317a69b11072be: 256-bucket 8-bit MSB radix histogram + prefix + scatter. HIGH-RISK (VODKA #23:
// an AMD device removal at this dispatch; the pass is load-bearing). The scatter's within-bucket
// order is racy on BOTH sides, so the differential compares per-bucket MULTISETS, not positions.
// ---------------------------------------------------------------------------------------------

/// A radix case: `count` elements (the .x of bufIn), bufCount[0].x = count, bufOut sentinel.
/// Returns the case and the input value bits (the ground-truth multiset).
fn case_b13(typed: &BTreeMap<(u32, u32), Ty>, count: u32, seed: u64) -> (Case, Vec<u32>) {
    let mut c = base_case("b13", typed, &[], 16, 16, seed, &mut |rng, _k, _ty| {
        [rng.u(), 0, 0, 0]
    });
    c.groups = (1, 1, 1);
    let mut rng = Rng::new(seed ^ 0xb131);
    // bufIn (tab0+0 -> (1,0)): count random float values, a spread of top bytes (incl. 0 and 255).
    let vals: Vec<u32> = (0..count).map(|i| {
        if i % 97 == 0 { 0 }                       // bucket 0
        else if i % 89 == 0 { 0xff00_0000 | (rng.u() & 0x00ff_ffff) }  // bucket 255
        else { rng.u() }
    }).collect();
    // A typed SRV needs at least one element (a 0-element view is invalid); count 0 reads none.
    let buf_in: Vec<[u32; 4]> = if vals.is_empty() { vec![[0u32; 4]] } else { vals.iter().map(|v| [*v, 0, 0, 0]).collect() };
    set_buf(&mut c, (1, 0), buf_in);
    // bufCount (tab0+64 -> (1,2)): [0].x = count (asuint), rest 0.
    let mut buf_count = vec![[0u32; 4]; 8];
    buf_count[0] = [count, 0, 0, 0];
    set_buf(&mut c, (1, 2), buf_count);
    // bufOut (tab0+32 -> (1,1)): sentinel, count elements (+ slack).
    set_buf(&mut c, (1, 1), vec![[SENTINEL; 4]; count as usize + 16]);
    (c, vals)
}

/// The per-bucket sorted multiset of a run's bufOut .x values over [0,count).
fn bucket_multiset(o: &Out, k: (u32, u32), count: usize) -> Vec<Vec<u32>> {
    let dwords = &o.written[&k];
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); 256];
    for i in 0..count {
        let v = dwords[i * 4];
        buckets[(v >> 24) as usize].push(v);
    }
    for b in &mut buckets {
        b.sort_unstable();
    }
    buckets
}

/// The ground-truth per-bucket multiset of the input values.
fn input_multiset(vals: &[u32]) -> Vec<Vec<u32>> {
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); 256];
    for &v in vals {
        buckets[(v >> 24) as usize].push(v);
    }
    for b in &mut buckets {
        b.sort_unstable();
    }
    buckets
}

#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR: run by hand"]
fn native_vodka_b1317a69_on_the_device() {
    let _one = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let hash = "b1317a69b11072be";
    let t = translate_as_launched(&container(hash));
    let parsed = typed_entries(&dumpbin(&t.dxil));
    assert_eq!(parsed.get(&(1, 1)), Some(&Ty::RwBufF), "{hash}: bufOut not recovered: {parsed:?}");
    assert_eq!(parsed.get(&(1, 2)), Some(&Ty::RwBufF), "{hash}: bufCount not recovered: {parsed:?}");
    // bufIn (tab0+0) is a typed float4 SRV the parser's handle chain does not recover; bind it
    // explicitly (the coverage + multiset asserts below prove the inputs reach the stores).
    let mut typed = parsed.clone();
    typed.insert((1, 0), Ty::BufF);
    let host = Host::new().expect("device");
    let (root, t_pso) = host.compute_pipeline(&t).expect("the translation's pipeline");
    let pso = |defs: &[&str]| host.compute_pipeline_with(&root, &native_from("replace-vodka", hash, defs)).expect("a native pipeline");
    let fused = pso(&[]);
    let exact = pso(&["NATIVE_EXACT"]);
    let planted1 = pso(&["NATIVE_PLANTED=1"]);
    let planted2 = pso(&["NATIVE_PLANTED=2"]);
    let check = pso(&["NATIVE_CHECK"]);
    let check_p1 = pso(&["NATIVE_CHECK", "NATIVE_PLANTED=1"]);
    let check_p2 = pso(&["NATIVE_CHECK", "NATIVE_PLANTED=2"]);
    let (mut p1_caught, mut p2_caught, mut ck1_caught, mut ck2_caught) = (false, false, false, false);
    for (mode, count) in [1000u32, 65536, 300000].iter().enumerate() {
        let (case, vals) = case_b13(&typed, *count, 400 + mode as u64);
        let want = input_multiset(&vals);
        let tr = run(&host, &root, &t, &[&t_pso], &case, 1, None);
        let trm = bucket_multiset(&tr, (1, 1), *count as usize);
        assert_eq!(trm, want, "{hash} case {mode}: the translation's scatter is not the input's bucket partition");
        let wrote = tr.written[&(1, 1)].iter().take(*count as usize * 4).filter(|&&x| x != SENTINEL).count();
        eprintln!("{hash} case {mode} (count {count}): translation wrote {wrote}/{} dwords", count * 4);
        assert!(wrote > 0, "{hash} case {mode}: the translation wrote nothing");
        let fu = run(&host, &root, &t, &[&fused], &case, 1, None);
        let fum = bucket_multiset(&fu, (1, 1), *count as usize);
        let beyond = trm.iter().zip(&fum).filter(|(a, b)| a != b).count();
        eprintln!("{hash} case {mode}: fused vs translation: {beyond}/256 buckets differ");
        assert_eq!(fum, want, "{hash} case {mode}: fused scatter is not the input's bucket partition");
        let ex = run(&host, &root, &t, &[&exact], &case, 1, None);
        let exm = bucket_multiset(&ex, (1, 1), *count as usize);
        assert_eq!(exm, want, "{hash} case {mode}: exact scatter is not the input's bucket partition");
        let p1 = run(&host, &root, &t, &[&planted1], &case, 1, None);
        let p1m = bucket_multiset(&p1, (1, 1), *count as usize);
        let d1 = trm.iter().zip(&p1m).filter(|(a, b)| a != b).count();
        eprintln!("{hash} case {mode}: planted 1 (wrong bucket): {d1}/256 buckets differ");
        p1_caught |= d1 > 0;
        let p2 = run(&host, &root, &t, &[&planted2], &case, 1, None);
        let p2m = bucket_multiset(&p2, (1, 1), *count as usize);
        let d2 = trm.iter().zip(&p2m).filter(|(a, b)| a != b).count();
        eprintln!("{hash} case {mode}: planted 2 (corrupt value): {d2}/256 buckets differ");
        p2_caught |= d2 > 0;
        // Check mode: translation first, then the bucket-multiset observer; the title's output kept.
        let word = SLOT_SCRATCH | 5u32 << 21;
        let ck = run(&host, &root, &t, &[&t_pso, &check], &case, 1, Some((7, word)));
        let ckm = bucket_multiset(&ck, (1, 1), *count as usize);
        assert_eq!(ckm, want, "{hash} case {mode}: check mode changed the translation's scatter");
        eprintln!("{hash} case {mode}: check record {:?}", &ck.record[..10]);
        assert_eq!(ck.record[0], 6, "{hash} case {mode}: record number");
        assert_eq!(ck.record[1], 1, "{hash} case {mode}: groups counted");
        assert!(ck.record[2] > 0, "{hash} case {mode}: no values compared (vacuous observer)");
        assert_eq!(ck.record[5], 0, "{hash} case {mode}: check beyond tolerance");
        let kp1 = run(&host, &root, &t, &[&t_pso, &check_p1], &case, 1, Some((7, word)));
        ck1_caught |= kp1.record[5] > 0;
        let kp2 = run(&host, &root, &t, &[&t_pso, &check_p2], &case, 1, Some((7, word)));
        ck2_caught |= kp2.record[5] > 0;
    }
    // count == 0: both sides write nothing (the fused early-exit), the observer compares zero stats.
    {
        let (case, _vals) = case_b13(&typed, 0, 999);
        let tr = run(&host, &root, &t, &[&t_pso], &case, 1, None);
        let fu = run(&host, &root, &t, &[&fused], &case, 1, None);
        assert!(tr.written[&(1, 1)].iter().all(|&x| x == SENTINEL), "{hash} count 0: translation wrote");
        assert!(fu.written[&(1, 1)].iter().all(|&x| x == SENTINEL), "{hash} count 0: fused wrote");
        let word = SLOT_SCRATCH | 5u32 << 21;
        let ck = run(&host, &root, &t, &[&t_pso, &check], &case, 1, Some((7, word)));
        assert_eq!(ck.record[5], 0, "{hash} count 0: check beyond");
        eprintln!("{hash} count 0: no writes either side; check record {:?}", &ck.record[..10]);
    }
    assert!(p1_caught, "{hash}: planted 1 never caught");
    assert!(p2_caught, "{hash}: planted 2 never caught");
    assert!(ck1_caught, "{hash}: check observer never saw planted 1 (vacuous)");
    assert!(ck2_caught, "{hash}: check observer never saw planted 2 (vacuous)");
    let (big, _vals) = case_b13(&typed, 300000, 900);
    let reps: u32 = env("LARP_NATIVE_REPS").map_or(16, |r| r.parse().expect("reps"));
    let med = |p: &ID3D12PipelineState| {
        let mut v: Vec<f64> = (0..5).map(|_| run(&host, &root, &t, &[p], &big, reps, None).us).collect();
        v.sort_by(f64::total_cmp);
        v[2]
    };
    let (tt, te, tf) = (med(&t_pso), med(&exact), med(&fused));
    eprintln!("{hash} card time (300000 elements), median of 5 x {reps}: translation {tt:.2} us, exact {te:.2} us ({:.2}x), fused {tf:.2} us ({:.2}x)", tt / te, tt / tf);
}

// ---------------------------------------------------------------------------------------------
// f0c91b4d2578f5bf: CS_GenerateMaterialMasks. 7 RWTexture2D outputs + ~16 input textures + raw/CBV
// buffers. The flag/class/quad outputs are asfloat(uint) bit patterns (bit-exact); the oct-normal
// and roughness channels carry a 2^-7 tolerance (one or two 8-bit codes of -O3 reassociation).
// ---------------------------------------------------------------------------------------------

const REL_F0C: f32 = 0.0078125;
const ABS_F0C: f32 = 0.0078125;
/// The outputs compared bit-exact (packed uint flags / classes / quad mask / clears).
const F0C_BITEXACT: [(u32, u32); 5] = [(1, 1), (1, 2), (1, 4), (1, 6), (1, 7)];

/// Per-view comparison: bit-exact for the flag/class/quad outputs, 2^-7 for the normal/roughness.
fn compare_f0c(a: &Out, b: &Out) -> (u64, u64, u64, f32) {
    let (mut beyond, mut classes, mut equal, mut maxrel) = (0u64, 0u64, 0u64, 0f32);
    for (k, va) in &a.written {
        let vb = &b.written[k];
        let single = |v: &Vec<u32>| Out { written: BTreeMap::from([(*k, v.clone())]), record: [0; 16], us: 0.0 };
        let (rel, abs) = if F0C_BITEXACT.contains(k) { (0.0, 0.0) } else { (REL_F0C, ABS_F0C) };
        let c = compare(&single(va), &single(vb), rel, abs);
        if c.beyond > 0 || c.classes > 0 {
            eprintln!("  view {k:?}: {} values, {} equal, {} within, {} beyond, {} classes, max rel {:e} (tol rel {rel:e} abs {abs:e})", c.values, c.equal, c.within, c.beyond, c.classes, c.max_rel);
            let mut shown = 0;
            for (i, (&x, &y)) in va.iter().zip(vb).enumerate() {
                if x != y && shown < 6 {
                    eprintln!("    dword {i} (texel {}, ch {}): tr {:e} ({:#010x}) vs nat {:e} ({:#010x})", i / 4, i % 4, f32::from_bits(x), x, f32::from_bits(y), y);
                    shown += 1;
                }
            }
        }
        beyond += c.beyond;
        classes += c.classes;
        equal += c.equal;
        maxrel = maxrel.max(c.max_rel);
    }
    (beyond, classes, equal, maxrel)
}

/// oct-encode a unit normal to the 24-bit 12+12 layout the GBuffer carries (RGB8).
pub(super) fn oct24(n: [f32; 3]) -> [u32; 4] {
    let inv = 1.0 / (n[0].abs() + n[1].abs() + n[2].abs());
    let (mut ox, mut oy) = (n[0] * inv, n[1] * inv);
    if n[2] < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let (nx, ny) = ((1.0 - oy.abs()) * sx, (1.0 - ox.abs()) * sy);
        ox = nx; oy = ny;
    }
    let qx = (ox * 2047.5 + 2047.5) as u32;
    let qy = (oy * 2047.5 + 2047.5) as u32;
    let n24 = qx | (qy << 12);
    [(n24 & 255) as f32 / 255.0, ((n24 >> 8) & 255) as f32 / 255.0, ((n24 >> 16) & 255) as f32 / 255.0, 0.0].map(|v| v.to_bits())
}

/// A MaterialMasks case over a w x h screen (8x8 pixel groups). `mode` 0 deterministic (no wet /
/// coat / water / RT stochastic, varied materials), 1 wet+coat+SSS (exercises the stochastic lobe
/// and RT acceptance), 2 sky rows (depth 0 -> the inactive clear path).
pub(super) fn case_f0c(typed: &BTreeMap<(u32, u32), Ty>, w: u32, h: u32, seed: u64, mode: u32) -> Case {
    let raw = [(1, 0), (0, 22), (0, 24), (0, 31), (0, 42), (0, 2), (0, 15)];
    let mut c = base_case("f0c", typed, &raw, w, h, seed, &mut |rng, _k, _ty| {
        [rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 1.0).to_bits()]
    });
    c.groups = (w / 8, h / 8, 1);
    let mut rng = Rng::new(seed ^ 0xf0c9);
    let n = (w * h) as usize;
    // outHalfQuad (1,1) is half-resolution.
    set_tex(&mut c, (1, 1), w / 2, h / 2, vec![[SENTINEL; 4]; (w / 2 * h / 2) as usize]);

    let wet = mode == 1;
    let mut depth = vec![0f32; n];
    let mut matid = vec![0u32; n];
    let mut norm = vec![[0f32; 3]; n];
    let mut rough = vec![0f32; n];
    for i in 0..n {
        depth[i] = if mode == 2 && i / (w as usize) < 2 { 0.0 } else { rng.f(0.1, 0.9) };
        matid[i] = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 13, 16, 17, 18, 20, 21, 29][i % 16];
        let (mut x, mut y, mut z) = (rng.f(-0.6, 0.6), rng.f(-0.6, 0.6), rng.f(0.4, 1.0));
        let l = (x * x + y * y + z * z).sqrt();
        x /= l; y /= l; z /= l;
        norm[i] = [x, y, z];
        rough[i] = rng.f(0.05, 0.9);
    }
    // depthTex (0,110), altDepth (0,124).
    set_tex(&mut c, (0, 110), w, h, depth.iter().map(|d| [d.to_bits(), 0, 0, 0]).collect());
    set_tex(&mut c, (0, 124), w, h, depth.iter().map(|d| [d.to_bits(), 0, 0, 0]).collect());
    // gb0 (0,73): albedo + matId/255 in .w.
    set_tex(&mut c, (0, 73), w, h, (0..n).map(|i| {
        [rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 1.0).to_bits(), (matid[i] as f32 / 255.0).to_bits()]
    }).collect());
    // gb1 (0,109): oct24 wet normal + .w = 1-wetRaw.
    set_tex(&mut c, (0, 109), w, h, (0..n).map(|i| {
        let mut t = oct24(norm[i]);
        t[3] = if wet { rng.f(0.0, 0.6).to_bits() } else { 1.0f32.to_bits() };
        t
    }).collect());
    // gbNorm (0,146): .x = 1-rough, .yzw oct24 normal.
    set_tex(&mut c, (0, 146), w, h, (0..n).map(|i| {
        let t = oct24(norm[i]);
        [(1.0 - rough[i]).to_bits(), t[0], t[1], t[2]]
    }).collect());
    // gbSpec (0,94): specular color + .w coat/sss param.
    set_tex(&mut c, (0, 94), w, h, (0..n).map(|i| {
        let sw = if wet { rng.f(0.0, 1.0) } else { 0.0 };
        [rng.f(0.0, 0.5).to_bits(), rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 1.0).to_bits(), sw.to_bits()]
    }).collect());
    // gbMeta (0,54): .y = gbMetaY (type bits; bit3 = gbufBit3, &7 = gbufType).
    set_tex(&mut c, (0, 54), w, h, (0..n).map(|i| {
        let ty = (i % 7) as u32;
        let meta = ty | (((i % 2) as u32) << 3);
        [0, meta, 0, 0]
    }).collect());
    // gbAux (0,125): .x auxR, .y auxInvY source (1-gbAux.y), .zw aux16.
    set_tex(&mut c, (0, 125), w, h, (0..n).map(|_| {
        [rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 0.3).to_bits(), rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 1.0).to_bits()]
    }).collect());
    // gbExt (0,158).
    set_tex(&mut c, (0, 158), w, h, (0..n).map(|_| {
        [rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 1.0).to_bits()]
    }).collect());
    // waterMask (0,61), waterMask2 (0,127), tileMask (0,52): uint .x = 0 (no water, no tile skip).
    for k in [(0, 61), (0, 127), (0, 52)] {
        set_tex(&mut c, k, w, h, vec![[0, 0, 0, 0]; n]);
    }
    // wD0 (0,164), wD1 (0,83): 0 (no water depth).
    for k in [(0, 164), (0, 83)] {
        set_tex(&mut c, k, w, h, vec![[0, 0, 0, 0]; n]);
    }
    // eyeMicro (0,46) sampled; bitBuf (0,13) uint words.
    set_tex(&mut c, (0, 46), w, h, (0..n).map(|_| [rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 1.0).to_bits(), 0, 0]).collect());
    if let Some((_, Data::Buf(v))) = c.views.get_mut(&(0, 13)) {
        *v = (0..v.len()).map(|_| [rng.u(), 0, 0, 0]).collect();
    }

    // camBuf (1,0) raw: ray basis rows + near/far + viewport.
    let mut cam = vec![0u32; 1024];
    cam[4] = 1f32.to_bits(); cam[7] = 0f32.to_bits();   // cam16
    cam[9] = 1f32.to_bits();                            // cam32
    cam[12] = 1f32.to_bits();                           // cam48.x r2z
    cam[13] = 0.1f32.to_bits();                         // near
    cam[14] = 100f32.to_bits();                         // far
    cam[17] = (w as f32).to_bits(); cam[18] = (h as f32).to_bits();
    cam[19] = (1.0 / w as f32).to_bits(); cam[20] = (1.0 / h as f32).to_bits();
    set_raw(&mut c, (1, 0), cam);
    // matBuf (0,22): wetThresh f16<<16 at +504, sss params.
    let mut mat = vec![0u32; 1024];
    mat[126] = 0x3800u32 << 16;                         // f16(0.5) in high half
    mat[79] = 0.5f32.to_bits();                         // +316 sssRough
    mat[78] = 0.5f32.to_bits();                         // +312
    mat[112] = 0x3c003c00u32;                           // +448 two f16(1.0)
    mat[107] = 0.5f32.to_bits();                        // +428
    mat[80] = 0.5f32.to_bits();                         // +320 desat
    set_raw(&mut c, (0, 22), mat);
    // envBuf (0,24): maskDim +900, env1608 +1608, env1588 +1588, frame1520 +1520, frustum off +352.
    let mut env = vec![0u32; 1024];
    env[225] = w; env[226] = (h / 16).max(1);            // +900 maskDim
    env[402] = 1f32.to_bits();                          // +1608
    env[403] = 0f32.to_bits();                          // +1612
    env[497] = 0f32.to_bits(); env[498] = 0.5f32.to_bits(); env[499] = 0f32.to_bits(); // +1588
    env[380] = 3;                                       // +1520 frame
    env[88] = 0f32.to_bits();                           // +352 planar frustum off
    env[220] = 0f32.to_bits();                          // +880
    set_raw(&mut c, (0, 24), env);
    // eyeBuf (0,31): a valid orthonormal eye basis per eyeIdx (32-byte entries: eye0 tangent at
    // +0, eye1 normal at +12). Zeros here would make normalize(0) NaN in the eye path, a degenerate
    // input the two sides handle differently — not the algorithm under test.
    let mut eye = vec![0u32; 16384];
    for e in 0..2048usize {
        eye[e * 8] = 1f32.to_bits();      // eye0.x = 1 (tangent)
        eye[e * 8 + 4] = 1f32.to_bits();  // eye1.z = 1 (normal)
    }
    set_raw(&mut c, (0, 31), eye);
    // b0/b1 (car aux tables): zeros -> w0 = w1 = 0; b2[13] (+52) = carLerp 0.5.
    set_raw(&mut c, (0, 42), vec![0u32; 4096]);
    set_raw(&mut c, (0, 2), vec![0u32; 4096]);
    let mut b2 = vec![0u32; 4096];
    b2[13] = 0.5f32.to_bits();
    set_raw(&mut c, (0, 15), b2);
    // cbCam (1,8): camNegZ +200.
    let mut cbcam = vec![0u32; 1024];
    cbcam[50] = 10f32.to_bits();
    c.heap_consts.insert((1, 8), cbcam);
    // cb5504 (0,172): frameIdx +384, roughBias +416, rough curve +736, rtCurve +192/+304,
    // rtEnable +508, rtFilterMode +696, cb256 +256.
    let mut cb5504 = vec![0u32; 1024];
    cb5504[96] = 5;                                     // +384 frameIdx
    cb5504[98] = 0;                                     // +392 altDepth enable off
    cb5504[104] = 0f32.to_bits();                       // +416 roughBias
    cb5504[184] = 1f32.to_bits(); cb5504[185] = 0f32.to_bits(); cb5504[186] = 1f32.to_bits(); cb5504[187] = 0f32.to_bits(); // +736
    for j in 0..4 { cb5504[48 + j] = 1f32.to_bits(); cb5504[76 + j] = 1f32.to_bits(); } // rtCurve +192/+304
    cb5504[127] = if wet { 1 } else { 0 };              // +508 rtEnable
    cb5504[174] = 0;                                    // +696 rtFilterMode
    for j in 0..4 { cb5504[64 + j] = 0.5f32.to_bits(); } // cb256 +256
    c.heap_consts.insert((0, 172), cb5504);
    // cb5568 (0,174): eye params +48/+64/+80, c16w +28, c32x +32, cb48y +52.
    let mut cb5568 = vec![0u32; 1024];
    for j in 0..4 { cb5568[12 + j] = 0.5f32.to_bits(); cb5568[16 + j] = 0.3f32.to_bits(); }
    cb5568[20] = 1f32.to_bits(); cb5568[21] = 0.5f32.to_bits(); cb5568[22] = 2f32.to_bits();
    cb5568[7] = 0.5f32.to_bits(); cb5568[8] = 1f32.to_bits(); cb5568[13] = 0.5f32.to_bits();
    c.heap_consts.insert((0, 174), cb5568);
    // cbTile (0,177): tileMaskEnable +2520 = 0, waterPlaneZ +2352 / +1868.
    let mut cbtile = vec![0u32; 1024];
    cbtile[630] = 0; cbtile[588] = (-1f32).to_bits(); cbtile[467] = 0f32.to_bits();
    c.heap_consts.insert((0, 177), cbtile);
    // cb5696 (0,178): flags +60 = 0 (no matClass offset).
    let mut cb5696 = vec![0u32; 1024];
    cb5696[15] = 0;
    c.heap_consts.insert((0, 178), cb5696);
    c
}

#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR: run by hand"]
fn native_vodka_f0c91b4d_on_the_device() {
    let _one = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let hash = "f0c91b4d2578f5bf";
    let t = translate_as_launched(&container(hash));
    let typed = typed_entries(&dumpbin(&t.dxil));
    for k in [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7)] {
        assert_eq!(typed.get(&k), Some(&Ty::RwTexF), "{hash}: output {k:?} not recovered: {typed:?}");
    }
    let host = Host::new().expect("device");
    let (root, t_pso) = host.compute_pipeline(&t).expect("the translation's pipeline");
    let pso = |defs: &[&str]| host.compute_pipeline_with(&root, &native_from("replace-vodka", hash, defs)).expect("a native pipeline");
    let fused = pso(&[]);
    let exact = pso(&["NATIVE_EXACT"]);
    let planted1 = pso(&["NATIVE_PLANTED=1"]);
    let planted2 = pso(&["NATIVE_PLANTED=2"]);
    let check = pso(&["NATIVE_CHECK"]);
    let check_p1 = pso(&["NATIVE_CHECK", "NATIVE_PLANTED=1"]);
    let check_p2 = pso(&["NATIVE_CHECK", "NATIVE_PLANTED=2"]);
    let (mut p1_caught, mut p2_caught, mut ck1_caught, mut ck2_caught) = (false, false, false, false);
    for mode in 0..3u32 {
        let case = case_f0c(&typed, 64, 64, 500 + u64::from(mode), mode);
        let tr = run(&host, &root, &t, &[&t_pso], &case, 1, None);
        let (all, wrote, finite, distinct) = coverage(&tr);
        eprintln!("{hash} case {mode}: {all} values, {wrote} written, {finite} finite, {distinct} distinct");
        assert!(wrote > 0, "{hash} case {mode}: the translation wrote nothing");
        let ex = run(&host, &root, &t, &[&exact], &case, 1, None);
        let (be, cle, eqe, mre) = compare_f0c(&tr, &ex);
        eprintln!("{hash} case {mode}: EXACT(-Gis) vs translation: {eqe} equal, {be} beyond, {cle} classes, max rel {mre:e}");
        let fu = run(&host, &root, &t, &[&fused], &case, 1, None);
        let (b, cl, eq, mr) = compare_f0c(&tr, &fu);
        eprintln!("{hash} case {mode}: fused vs translation: {eq} equal, {b} beyond, {cl} classes, max rel {mr:e}");
        assert!(b == 0 && cl == 0, "{hash} case {mode}: fused beyond tolerance or class change");
        assert!(be == 0 && cle == 0, "{hash} case {mode}: exact beyond tolerance");
        let p1 = run(&host, &root, &t, &[&planted1], &case, 1, None);
        let (b, cl, _, _) = compare_f0c(&tr, &p1);
        eprintln!("{hash} case {mode}: planted 1 (giFlags RT bit): {b} beyond, {cl} classes");
        p1_caught |= b > 0 || cl > 0;
        let p2 = run(&host, &root, &t, &[&planted2], &case, 1, None);
        let (b, cl, _, _) = compare_f0c(&tr, &p2);
        eprintln!("{hash} case {mode}: planted 2 (halved spec rough): {b} beyond, {cl} classes");
        p2_caught |= b > 0 || cl > 0;
        let word = SLOT_SCRATCH | 5u32 << 21;
        let ck = run(&host, &root, &t, &[&t_pso, &check], &case, 1, Some((7, word)));
        let (b, cl, _, _) = compare_f0c(&ck, &tr);
        assert!(b == 0 && cl == 0, "{hash} case {mode}: check mode changed the translation's outputs");
        eprintln!("{hash} case {mode}: check record {:?}", &ck.record[..10]);
        assert_eq!(ck.record[0], 6, "{hash} case {mode}: record number");
        assert_eq!(ck.record[1], case.groups.0 * case.groups.1, "{hash} case {mode}: groups counted");
        assert!(ck.record[2] > 0, "{hash} case {mode}: no values compared (vacuous observer)");
        assert_eq!(ck.record[5], 0, "{hash} case {mode}: check beyond tolerance");
        assert_eq!(ck.record[6], 0, "{hash} case {mode}: check class changes");
        let kp1 = run(&host, &root, &t, &[&t_pso, &check_p1], &case, 1, Some((7, word)));
        ck1_caught |= kp1.record[5] > 0;
        let kp2 = run(&host, &root, &t, &[&t_pso, &check_p2], &case, 1, Some((7, word)));
        ck2_caught |= kp2.record[5] > 0;
    }
    assert!(p1_caught, "{hash}: planted 1 never caught");
    assert!(p2_caught, "{hash}: planted 2 never caught");
    assert!(ck1_caught, "{hash}: check observer never saw planted 1 (vacuous)");
    assert!(ck2_caught, "{hash}: check observer never saw planted 2 (vacuous)");
    let big = case_f0c(&typed, 256, 256, 900, 0);
    let reps: u32 = env("LARP_NATIVE_REPS").map_or(16, |r| r.parse().expect("reps"));
    let med = |p: &ID3D12PipelineState| {
        let mut v: Vec<f64> = (0..5).map(|_| run(&host, &root, &t, &[p], &big, reps, None).us).collect();
        v.sort_by(f64::total_cmp);
        v[2]
    };
    let (tt, te, tf) = (med(&t_pso), med(&exact), med(&fused));
    eprintln!("{hash} card time (256x256), median of 5 x {reps}: translation {tt:.2} us, exact {te:.2} us ({:.2}x), fused {tf:.2} us ({:.2}x)", tt / te, tt / tf);
}
