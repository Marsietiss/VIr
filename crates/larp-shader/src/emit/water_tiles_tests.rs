//! `shaders/replace/1aa247ed3653b616.compute.hlsl` (the two lists of water tiles) against the
//! title's own: the translation of its container and a model of the listing
//! ([`lit`], 0x288-0x694), on the device, over cells made to hold every way through the slice
//! test. The title's container is outside the tree, so the test is ignored and named by the
//! environment:
//!
//! - `LARP_WATER_TILES_CONTAINER`: `1aa247ed3653b616.compute.cdxil`;
//! - `LARP_WATER_TILES_REPLACEMENT`: the file compiled as `apps/larp/build.rs` does;
//! - `LARP_WATER_TILES_PLANTED`: the file before 2026-12-13 (`w == 0u`), which must fail.
//!
//! `cargo test -p larp-shader --lib water_tiles -- --ignored --nocapture`.

use std::collections::BTreeSet;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::HostShader;
use super::equiv_tests::{HEAP, TITLE_LIMIT, buffer, env, footprint, translate_as_launched, transition, upload};
use super::host::Host;
use crate::native::RootType;

/// Tiles inside the live bounds, and the groups dispatched (past the bounds in x and y).
const LIVE: (u32, u32) = (24, 20);
const GROUPS: (u32, u32) = (4, 3);
const SLICES: u32 = 4;
/// Cells in x and y (one a tile, past the live ones too) and the list buffer's elements.
const CELLS: (u32, u32) = (32, 24);
const ENTRIES: u32 = 2048;
/// Where the two counters start: neither list may begin at its end by luck.
const START: (u32, u32) = (5, 9);
const EMPTY: u32 = 0xDEAD_BEEF;

/// What a slice's 14 words hold: every way through 0x298-0x66c.
fn slice_words(case: u32) -> [u32; 14] {
    let mut w = [0u32; 14];
    match case {
        // No bit; a word behind a clear bit does not count.
        0 => {}
        1 => w[1..].fill(0x3F80_0000),
        // One bit, its word zero.
        2..=14 => w[0] = 1 << (case - 2),
        // One bit, its word zero, every other word set.
        15..=27 => {
            w[1..].fill(7);
            w[0] = 1 << (case - 15);
            w[(case - 15) as usize + 1] = 0;
        }
        // One bit, its word set.
        28..=40 => {
            w[0] = 1 << (case - 28);
            w[(case - 28) as usize + 1] = 0x8000_0000 | case;
        }
        // Every bit, every word zero; every bit, every word set.
        41 => w[0] = 0x1FFF,
        42 => {
            w.fill(1);
            w[0] = 0x1FFF;
        }
        // Every bit, only the word of bit `case - 43`.
        43..=55 => {
            w[0] = 0x1FFF;
            w[(case - 43) as usize + 1] = 0xFFFF_FFFF;
        }
        // Bits past 12 alone; every bit but 12 with only 12's word set.
        56 => {
            w[1..].fill(3);
            w[0] = 0xFFFF_E000;
        }
        57 => {
            w[0] = 0x0FFF;
            w[13] = 1;
        }
        _ => unreachable!(),
    }
    w
}
const CASES: u32 = 58;

/// The listing's slice flag, its lane's own walk: 0x298 (0), 0x2bc (a first word of 0 leaves),
/// per bit 0x2cc-0x30c (v11 = the word, or 0; v10 = 1; leaves unless v11 == 0), 0x628-0x664.
fn lit(w: &[u32]) -> bool {
    if w[0] == 0 {
        return false;
    }
    for i in 0..12 {
        let v11 = if w[0] >> i & 1 == 1 { w[i + 1] } else { 0 };
        if v11 != 0 {
            return true;
        }
    }
    let v9 = if w[0] >> 12 & 1 == 1 { w[13] } else { 0 };
    v9 != 0
}

/// The tile depths (times the cell's 10.0), and the last slice each gives: min(3, uint(4 sat(d))).
const REACH: [(f32, u32); 8] =
    [(0.0, 0), (2.4, 0), (2.5, 1), (5.0, 2), (7.6, 3), (10.0, 3), (40.0, 3), (-3.0, 0)];

struct Scene {
    cells: Vec<u32>,
    depth: Vec<f32>,
    mask: Vec<u32>,
    main: BTreeSet<u32>,
    local: BTreeSet<u32>,
    /// Tiles by the number of slices walked past before a lit one.
    later: u32,
}

fn scene(seed: u32) -> Scene {
    let mut s = Scene {
        cells: vec![0; (CELLS.0 * CELLS.1 * SLICES * 13 + 1) as usize],
        depth: vec![0.0; (CELLS.0 * CELLS.1) as usize],
        mask: vec![0; (CELLS.0 / 8 * CELLS.1 / 4) as usize],
        main: BTreeSet::new(),
        local: BTreeSet::new(),
        later: 0,
    };
    let mix = |a: u32| {
        let mut x = a.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B) ^ 0x2545_F491;
        x ^= x >> 15;
        x = x.wrapping_mul(0x2C1B_3C6D);
        x ^ x >> 13
    };
    // Elements of 13 words, 14 read: a slice's last word is the next slice's first, so the words
    // are written from the last slice to the first and the model reads what the buffer holds.
    let unlit: Vec<u32> = (0..CASES).filter(|&c| !lit(&slice_words(c))).collect();
    for cell in (0..CELLS.0 * CELLS.1 * SLICES).rev() {
        let r = mix(cell);
        // Half of the slices are unlit ones: a later slice then decides.
        let case = if r & 1 == 0 { r >> 1 & 0xFFFF } else { unlit[(r >> 1) as usize % unlit.len()] } % CASES;
        let at = cell as usize * 13;
        s.cells[at..at + 13].copy_from_slice(&slice_words(case)[..13]);
        if r >> 24 & 3 == 0 {
            s.cells[at + 13] = slice_words(case)[13];
        }
    }
    for y in 0..CELLS.1 {
        for x in 0..CELLS.0 {
            let r = mix(0x1_0000 + y * CELLS.0 + x);
            let (d, last) = REACH[(r & 7) as usize];
            s.depth[(y * CELLS.0 + x) as usize] = d;
            let inside = x < LIVE.0 && y < LIVE.1;
            let edge = x == 0 || y == 0 || x == LIVE.0 - 1 || y == LIVE.1 - 1;
            // Outside the bounds every bit is set: the bounds alone keep those out.
            if inside && !edge && r >> 8 & 3 == 0 {
                continue;
            }
            s.mask[(y / 4 * (CELLS.0 / 8) + x / 8) as usize] |= 1 << ((y & 3) * 8 + (x & 7));
            if !inside {
                continue;
            }
            // 0x25c-0x290: ((x_cell * s16 + y_cell) * s17 + slice) * 13.
            let column = (x * CELLS.1 + y) * SLICES;
            let first = (0..=last).find(|i| lit(&s.cells[((column + i) * 13) as usize..][..14]));
            s.later += u32::from(first.is_some_and(|i| i > 0));
            let entry = y << 19 | x << 3;
            if first.is_some() { s.local.insert(entry) } else { s.main.insert(entry) };
        }
    }
    s
}

struct Out {
    entries: Vec<u32>,
    counters: Vec<u32>,
    mask: Vec<u32>,
}

fn run(host: &Host, shader: &HostShader, s: &Scene) -> Out {
    let (root, pso) = host.compute_pipeline(shader).expect("pipeline");
    let device = &host.device;
    // SAFETY: D3D12 calls on live objects with valid descriptions; every resource outlives the
    // list's execution, which is waited for.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .expect("queue");
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
        let cl: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: HEAP,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .expect("heap");
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        let at = |slot: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot as usize * step };
        let mut keep: Vec<ID3D12Resource> = Vec::new();
        let mut lists = vec![0u32; 1024];
        // A view of table `t`'s entry at byte `b`, at its own heap slot.
        let mut slot = 16u32;
        let mut place = |t: u32, b: u32| {
            slot += 1;
            lists[(t * 512 + b / 32) as usize] = slot;
            at(slot)
        };
        let buffer_srv = |format: DXGI_FORMAT, n: usize| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: n as u32,
                    StructureByteStride: 0,
                    Flags: if format == DXGI_FORMAT_R32_TYPELESS { D3D12_BUFFER_SRV_FLAG_RAW } else { D3D12_BUFFER_SRV_FLAG_NONE },
                },
            },
        };
        let zeros = buffer(device, 1 << 23, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false);
        for n in [0, HEAP - 1, TITLE_LIMIT + 1] {
            device.CreateShaderResourceView(&zeros, Some(&buffer_srv(DXGI_FORMAT_R32_TYPELESS, 1 << 21)), at(n));
        }
        // The read buffers: the two constant views and the two raw ones, the limits, the cells.
        let words = |pairs: &[(usize, u32)]| {
            let mut v = vec![0u32; 1024];
            for &(b, w) in pairs {
                v[b / 4] = w;
            }
            v
        };
        let one = 1.0f32.to_bits();
        let mut limits = vec![0u32; 1025];
        limits[1024] = 0xABCD_5640; // 100.0 in the low half; the high half is not read (0x23c)
        for (t, b, format, data) in [
            (1, 0xC0, DXGI_FORMAT_R32_TYPELESS, words(&[(0x18, one), (0x1C, one), (0x90, LIVE.0 / 8), (0x94, LIVE.1 / 4), (0xBC, ENTRIES)])),
            (1, 0x0, DXGI_FORMAT_R32_TYPELESS, words(&[(0x34, 0.5f32.to_bits()), (0x44, one), (0x48, one)])),
            (0, 0x1E0, DXGI_FORMAT_R32_TYPELESS, words(&[(0x510, CELLS.1), (0x514, SLICES), (0x518, 8)])),
            (0, 0xC0, DXGI_FORMAT_R32_UINT, limits),
            (0, 0x2C0, DXGI_FORMAT_R32_FLOAT, s.cells.clone()),
        ] {
            let r = upload(device, &data);
            device.CreateShaderResourceView(&r, Some(&buffer_srv(format, data.len())), place(t, b));
            keep.push(r);
        }
        // The textures: the mask in, the cells' depths (10.0 in green, read there alone) and the tiles'.
        let tex = |format: DXGI_FORMAT, w: u32, h: u32, uav: bool| {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(w),
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
                ..Default::default()
            };
            let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut r: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut r)
                .expect("texture");
            r.expect("texture")
        };
        let placed = |r: &ID3D12Resource, fp: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(r),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
        };
        let whole = |r: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(r),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let cells: Vec<u32> = (0..CELLS.0 * CELLS.1).flat_map(|_| [1000.0f32.to_bits(), 10.0f32.to_bits()]).collect();
        let depth: Vec<u32> = s.depth.iter().map(|d| d.to_bits()).collect();
        let (mw, mh) = (CELLS.0 / 8, CELLS.1 / 4);
        let clear = vec![0u32; (mw * mh) as usize];
        let mut out_mask = None;
        for (t, b, format, w, h, data) in [
            (1, 0x20, DXGI_FORMAT_R32_UINT, mw, mh, &s.mask),
            (0, 0x5A0, DXGI_FORMAT_R32G32_FLOAT, CELLS.0, CELLS.1, &cells),
            (1, 0x40, DXGI_FORMAT_R32_FLOAT, CELLS.0, CELLS.1, &depth),
            (1, 0xA0, DXGI_FORMAT_R32_UINT, mw, mh, &clear),
        ] {
            let uav = b == 0xA0;
            let r = tex(format, w, h, uav);
            let (fp, rows, row, total) = footprint(device, &r);
            let mut up = vec![0u32; total as usize / 4];
            for y in 0..rows as usize {
                let n = row as usize / 4;
                up[y * fp.Footprint.RowPitch as usize / 4..][..n].copy_from_slice(&data[y * n..][..n]);
            }
            let up = upload(device, &up);
            cl.CopyTextureRegion(&whole(&r), 0, 0, 0, &placed(&up, fp), None);
            keep.push(up);
            if uav {
                cl.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
                };
                device.CreateUnorderedAccessView(&r, None, Some(&desc), place(t, b));
                out_mask = Some(r);
            } else {
                cl.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
                };
                device.CreateShaderResourceView(&r, Some(&desc), place(t, b));
                keep.push(r);
            }
        }
        let out_mask = out_mask.expect("mask");
        // The written buffers: the counters (raw) and the entries.
        let mut counters = vec![0u32; 64];
        (counters[0], counters[8]) = START;
        let mut written = Vec::new();
        for (b, format, data) in [(0x60, DXGI_FORMAT_R32_TYPELESS, counters), (0x80, DXGI_FORMAT_R32_FLOAT, vec![EMPTY; ENTRIES as usize])] {
            let bytes = data.len() as u64 * 4;
            let r = buffer(device, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
            let up = upload(device, &data);
            cl.CopyBufferRegion(&r, 0, &up, 0, bytes);
            cl.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: data.len() as u32,
                        StructureByteStride: 0,
                        CounterOffsetInBytes: 0,
                        Flags: if format == DXGI_FORMAT_R32_TYPELESS { D3D12_BUFFER_UAV_FLAG_RAW } else { D3D12_BUFFER_UAV_FLAG_NONE },
                    },
                },
            };
            device.CreateUnorderedAccessView(&r, None, Some(&desc), place(1, b));
            keep.push(up);
            written.push((r, bytes));
        }
        let lists = upload(device, &lists);
        cl.SetDescriptorHeaps(&[Some(heap.clone())]);
        cl.SetComputeRootSignature(&root);
        cl.SetPipelineState(&pso);
        assert!(shader.root_cbvs.is_empty() && shader.root_uavs.is_empty(), "root views this test does not make");
        let mut views: Vec<u8> = shader.root_srvs.clone();
        views.sort_unstable();
        views.dedup();
        for (k, &reg) in views.iter().enumerate() {
            let r = if reg == super::shader::SLOT_TABLES { &lists } else { &zeros };
            cl.SetComputeRootShaderResourceView(1 + k as u32, r.GetGPUVirtualAddress());
        }
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            ud[u.index as usize] = match u.root {
                RootType::Table if u.slot <= 1 => u32::from(u.slot) * 512 * 32,
                RootType::Other(super::shader::USER_GROUP_BASE) => 0,
                other => panic!("user data {other:?} not made here"),
            };
        }
        cl.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
        cl.Dispatch(GROUPS.0, GROUPS.1, 1);
        // Read back: the counters, the entries, the mask.
        let mut backs = Vec::new();
        for (r, bytes) in &written {
            cl.ResourceBarrier(&[transition(r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let back = buffer(device, *bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
            cl.CopyBufferRegion(&back, 0, r, 0, *bytes);
            backs.push((back, *bytes));
        }
        cl.ResourceBarrier(&[transition(&out_mask, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let (fp, rows, row, total) = footprint(device, &out_mask);
        let back = buffer(device, total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
        cl.CopyTextureRegion(&placed(&back, fp), 0, 0, 0, &whole(&out_mask), None);
        backs.push((back, total));
        cl.Close().expect("close");
        queue.ExecuteCommandLists(&[Some(cl.cast().expect("list"))]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        queue.Signal(&fence, 1).expect("signal");
        while fence.GetCompletedValue() < 1 {
            device.GetDeviceRemovedReason().expect("device");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        device.GetDeviceRemovedReason().expect("device");
        let read: Vec<Vec<u32>> = backs
            .iter()
            .map(|(b, bytes)| {
                let mut p = std::ptr::null_mut();
                b.Map(0, None, Some(&mut p)).expect("map");
                let v = std::slice::from_raw_parts(p.cast::<u32>(), *bytes as usize / 4).to_vec();
                b.Unmap(0, None);
                v
            })
            .collect();
        drop(keep);
        let (pitch, n) = (fp.Footprint.RowPitch as usize / 4, row as usize / 4);
        Out {
            counters: read[0].clone(),
            entries: read[1].clone(),
            mask: (0..rows as usize).flat_map(|y| read[2][y * pitch..][..n].to_vec()).collect(),
        }
    }
}

/// What is wrong with a run against the model, or nothing. The order inside a list is the
/// lanes' own; its place, its length and its set of tiles are not.
fn faults(o: &Out, s: &Scene) -> Vec<String> {
    let mut v = Vec::new();
    let (m, l) = (o.counters[0].wrapping_sub(START.0) as usize, o.counters[8].wrapping_sub(START.1) as usize);
    if (m, l) != (s.main.len(), s.local.len()) {
        v.push(format!("counts: main {m}, local {l}; the listing's {} and {}", s.main.len(), s.local.len()));
    }
    let n = ENTRIES as usize;
    let (from, end) = (START.0 as usize, n - START.1 as usize);
    let main: BTreeSet<u32> = o.entries[from..(from + m).min(n)].iter().copied().collect();
    let local: BTreeSet<u32> = o.entries[end.saturating_sub(l)..end].iter().copied().collect();
    for (name, got, want) in [("main", &main, &s.main), ("local", &local, &s.local)] {
        if got != want {
            v.push(format!("{name}: {} tiles that are not the listing's, {} missing", got.difference(want).count(), want.difference(got).count()));
        }
    }
    let used = o.entries.iter().filter(|&&e| e != EMPTY).count();
    if used != s.main.len() + s.local.len() {
        v.push(format!("{used} entries written"));
    }
    // 0x79c: the bits of the live tiles; a tile past the bounds sets none.
    let mut mask = vec![0u32; o.mask.len()];
    for e in s.main.iter().chain(&s.local) {
        let (x, y) = ((e & 0xFFFF) / 8, (e >> 16) / 8);
        mask[(y / 4 * (CELLS.0 / 8) + x / 8) as usize] |= 1 << ((y & 3) * 8 + (x & 7));
    }
    if mask != o.mask {
        v.push("the output mask differs".into());
    }
    v
}

#[test]
fn water_tiles_model_takes_every_way() {
    let yes: Vec<u32> = (0..CASES).filter(|&c| lit(&slice_words(c))).collect();
    let want: Vec<u32> = (28..=40).chain([42]).chain(43..=55).collect();
    assert_eq!(yes, want, "lit: a set bit 0 to 12 whose word is not zero, and nothing else");
}

#[test]
#[ignore = "the title's program and two builds of its replacement, named by LARP_WATER_TILES_*: run by hand on the device"]
fn water_tiles_replacement_is_the_listings() {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = |n: &str| env(n).unwrap_or_else(|| panic!("{n} is not set"));
    super::set_host_max_wave(32);
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    let title = translate_as_launched(&path("LARP_WATER_TILES_CONTAINER"));
    let with = |n: &str| HostShader { dxil: std::fs::read(path(n)).expect("replacement"), ..title.clone() };
    let (ours, planted) = (with("LARP_WATER_TILES_REPLACEMENT"), with("LARP_WATER_TILES_PLANTED"));
    let host = Host::new().expect("device");
    for seed in 0..16 {
        let s = scene(seed);
        assert!(s.main.len() > 40 && s.local.len() > 40 && s.later > 20, "the scene does not hold both lists and later slices");
        let (t, o, p) = (faults(&run(&host, &title, &s), &s), faults(&run(&host, &ours, &s), &s), faults(&run(&host, &planted, &s), &s));
        eprintln!(
            "scene {seed}: {} tiles main, {} local ({} by a later slice); translation {t:?}; ours {o:?}; planted {p:?}",
            s.main.len(),
            s.local.len(),
            s.later
        );
        assert!(t.is_empty(), "the translation and the model of the listing part: {t:?}");
        assert!(o.is_empty(), "the replacement is not the listing's: {o:?}");
        assert!(!p.is_empty(), "the planted fault was not seen");
    }
}
