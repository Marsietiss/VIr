//! `LARP_PROVEN_READS` (upstream #550; [`super::ports::proven_reads`]) in whole translations: what
//! the switch does to a program's reads of the title's memory by address and of group memory, and
//! that it changes nothing while off. (The module passes by themselves: `bitcode/proven.rs`.)

use super::bitcode::census::{self, Census};
use super::ports::{TEST_PROVEN_READS, with_proven_reads};
use super::{lower, validator};
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

const fn s_mov_b32(sdst: u32, src0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | 0x03 << 8 | src0
}

/// `s_lshl_b32 sdst, ssrc, by`.
const fn s_lshl_b32(sdst: u32, ssrc: u32, by: u32) -> u32 {
    2 << 30 | 0x1E << 23 | sdst << 16 | (128 + by) << 8 | ssrc
}

const fn s_load(op: u32, dst: u32, base: u32) -> [u32; 2] {
    [0x3D << 26 | op << 18 | dst << 6 | base >> 1, 125 << 25]
}

const fn v_mov_b32(vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | 1 << 9 | src0
}

/// `v_lshlrev_b32 vdst, by, v[vsrc]`.
const fn v_lshl(vdst: u32, by: u32, vsrc: u32) -> u32 {
    0x1A << 25 | vdst << 17 | vsrc << 9 | (128 + by)
}

/// `global_load_dwordx4 v[vdst..], v[addr:addr+1]`.
const fn global_load_x4(vdst: u32, addr: u32) -> [u32; 2] {
    [0x37 << 26 | 0x0E << 18 | 2 << 14, vdst << 24 | 0x7D << 16 | addr]
}

/// `ds_read2_b32 v[vdst:vdst+1], v[addr] offset0:0 offset1:1`.
const fn ds_read2(vdst: u32, addr: u32) -> [u32; 2] {
    [0x36 << 26 | 0x37 << 18 | 1 << 8, vdst << 24 | addr]
}

const fn store(vdata: u32, offset: u32) -> [u32; 2] {
    [0x38 << 26 | 0x1C << 18 | offset, 0x80 << 24 | 2 << 16 | vdata << 8]
}

/// `body` as a compute program of 32-lane waves (64 threads, 512 bytes of group memory) whose root
/// constants are s[0:3] and whose output buffer is s[8:11], translated; and what its module holds.
fn translate(body: &[u32]) -> (Vec<u8>, Census) {
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend(s_load(2, 8, 4));
    words.extend(body);
    words.push(S_ENDPGM);
    let param = |root, sgprs, user_data, slot| RootParam { root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 24,
        layout: vec![param(RootType::Constants, 4, 0, 0), param(RootType::Table, 1, 4, 1)],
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
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 15, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, false, native.vgprs).expect("ir::build");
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
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut l.dxil.clone()).expect("DXIL validation failed");
    }
    (l.dxil, census::take().expect("a module was finished"))
}

/// `body` translated with the switch unset (as the environment of a test run has it), off and on.
fn three(body: &[u32]) -> [(Vec<u8>, Census); 3] {
    let was = TEST_PROVEN_READS.replace(None);
    let unset = translate(body);
    TEST_PROVEN_READS.set(was);
    [unset, with_proven_reads(false, || translate(body)), with_proven_reads(true, || translate(body))]
}

/// Sixteen dwords from the address s0 << `shift` (and the page of it in s13).
fn scalar_sixteen(shift: u32) -> Vec<u32> {
    let mut body = vec![s_lshl_b32(12, 0, shift), s_mov_b32(13, 128 + 1)];
    body.extend(s_load(4, 16, 12));
    for k in 0..16 {
        body.push(v_mov_b32(1, 16 + k));
        body.extend(store(1, 4 * k));
    }
    body
}

#[test]
fn an_aligned_scalar_load_looks_in_the_directory_once() {
    let [unset, off, on] = three(&scalar_sixteen(6));
    assert_eq!(unset.0, off.0, "off is not the translation without the switch");
    assert_ne!(on.0, off.0, "on does not reach the load");
    assert!(on.1.raw_loads < off.1.raw_loads && on.1.branches < off.1.branches, "{:?}, {:?} before", on.1, off.1);
    // one look in the directory (three reads of four dwords in all, as by address below) and four
    // reads of four dwords
    assert_eq!((on.1.raw_loads, on.1.raw_dwords), (3 + 4, 4 + 16), "{:?}", on.1);
    // aligned to half its size: each four dwords by themselves, none over a page's end
    let [_, off, on] = three(&scalar_sixteen(5));
    assert!(on.1.raw_loads > 5 && on.1.raw_loads < off.1.raw_loads, "{:?}, {:?} before", on.1, off.1);
    // not aligned: as before
    let [_, off, on] = three(&scalar_sixteen(2));
    assert_eq!(on.1.raw_loads, off.1.raw_loads, "an unaligned load lost its second page");
}

#[test]
fn an_aligned_load_by_address_has_no_second_page() {
    let body = |shift| {
        let mut body = vec![v_mov_b32(4, 0), v_lshl(4, shift, 4), v_mov_b32(5, 128 + 1)];
        body.extend(global_load_x4(8, 4));
        for k in 0..4 {
            body.extend(store(8 + k, 4 * k));
        }
        body
    };
    let [unset, off, on] = three(&body(4));
    assert_eq!(unset.0, off.0, "off is not the translation without the switch");
    assert_eq!((on.1.raw_loads, on.1.raw_dwords), (3 + 1, 4 + 4), "the directory's look and the four dwords: {:?}", on.1);
    assert!(off.1.raw_loads > 2 && off.1.branches > on.1.branches, "{:?}", off.1);
    let [_, off, on] = three(&body(3));
    assert_eq!(on.1.raw_loads, off.1.raw_loads, "an unaligned load lost its second page");
}

/// The LDS reads of a program in `by_hash::IDLE_LDS_READS`: with the switch the lanes outside EXEC
/// branch around them, and the program is as before where the list does not name it.
#[test]
fn idle_lanes_make_no_read_of_several_dwords() {
    let mut body = vec![
        v_mov_b32(8, 0x80),
        v_mov_b32(9, 0x80),
        // v_cmp_gt_u32 vcc, 8, v0; s_and_saveexec_b32 s20, vcc_lo
        0x7C00_0000 | 0xC4 << 17 | (128 + 8),
        0xBE80_0000 | 20 << 16 | 0x3C << 8 | 0x6A,
    ];
    body.push(v_lshl(4, 3, 0));
    body.extend(ds_read2(8, 4));
    // s_mov_b32 exec_lo, s20
    body.push(s_mov_b32(0x7E, 20));
    body.extend(store(8, 0));
    body.extend(store(9, 4));
    let [unset, off, on] = lower::with_idle_lds_reads(true, || three(&body));
    assert_eq!(unset.0, off.0, "off is not the translation without the switch");
    assert_eq!(on.1.branches, off.1.branches + 1, "{:?}, {:?} before", on.1, off.1);
    assert_eq!(on.1.phis, off.1.phis + 2, "{:?}, {:?} before", on.1, off.1);
    let [_, off, on] = three(&body);
    assert_eq!(on.0, off.0, "a program the list does not name changed");
}

/// A store to the title's memory by address is a UAV write, for the fences of barriers behind it;
/// a load by address is none.
#[test]
fn a_store_by_address_is_a_uav_write() {
    let writes = |words: &[u32]| {
        let code: Vec<u8> = words.iter().chain(&[S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 8).expect("ir::build");
        p.blocks.iter().flat_map(|b| &b.insts).any(lower::uav_write)
    };
    // global_store_dword v[4:5], v6
    assert!(writes(&[0x37 << 26 | 0x1C << 18 | 2 << 14, 0x7D << 16 | 6 << 8 | 4]));
    assert!(!writes(&global_load_x4(0, 4)));
    assert!(writes(&store(1, 0)));
}
