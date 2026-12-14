//! The glass reflections' ray cull, ours against the title's, on the device: 03e3e26783a5799b and
//! 88def822f75bd744 (`CS_RayBudgeting_Cull_RayBinning`, `CS_RayBudgeting_Cull`) drop the rays a tile's
//! budget has no room for by setting bit 29 of the ray word. `tools/glass-rays/build.py` makes three
//! forms of each from the launch's own translation: `same` (nothing changed), `all` (the glass path
//! keeps every ray) and `spread` (the glass path drops as many, never long in a row).
//!
//! - `same` writes what the translation writes, every path;
//! - `all` and `spread` do too on the two other paths, and `all` on glass past its limit of rays;
//! - `all` on glass writes, whatever the budget, what the translation writes with a budget without end;
//! - `spread` on glass keeps as many rays each frame's whole squares and each pixel in 16 frames.
//!
//! `LARP_GLASS_CULL`: the folder with `in/<hash>.compute.cdxil` and `out/<form>/<hash>.compute.dxil`.
//! `cargo test -p larp-shader --lib glass_cull -- --ignored --nocapture`.

use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::HostShader;
use super::equiv_tests::{HEAP, TITLE_LIMIT, buffer, env, footprint, transition, translate_as_launched, upload};
use super::host::Host;
use super::equiv_tests::against_reference::{buffer_words, program};
use crate::native::{NativeProgram, ResourceType, RootType, StageIo};
use crate::reference::{CODE, Dispatch, Memory, Order, run as reference};

/// The rays' image, and the budget's tiles.
const SIDE: u32 = 64;
const TILE: u32 = 16;
const GRID: u32 = SIDE / TILE;
const CULLED: u32 = 1 << 29;

#[derive(Debug, Clone, Copy)]
struct Case {
    path: u32,
    frame: u32,
    /// The rays at the surface's full size (else half of it).
    full: bool,
    /// The budget's two words, the rays wanted, and the limit by the angle.
    budget: (f32, f32),
    wanted: u32,
    angle: u32,
    seed: u32,
}

fn mix(a: u32, seed: u32) -> u32 {
    let mut x = a.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B) ^ 0x2545_F491;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    x = x.wrapping_mul(0x297A_2D39);
    x ^ x >> 15
}

/// A ray word: most are rays (bit 31), some hold the cull's bit already, some are none.
fn ray(i: u32, seed: u32) -> u32 {
    let r = mix(i, seed);
    let word = mix(i, seed ^ 0x55) & 0x1FFF_FFFF;
    match r & 15 {
        0 => u32::MAX,
        1 => word,
        2 => word | 1 << 30,
        3 => word | 3 << 30,
        4 => word | 1 << 31 | CULLED,
        _ => word | 1 << 31,
    }
}
fn is_ray(w: u32) -> bool {
    w != u32::MAX && w >> 31 == 1
}

/// The rays' image after the dispatch and the tiles' counts by direction.
#[derive(PartialEq)]
struct Out {
    rays: Vec<u32>,
    bins: Vec<u32>,
}

/// What a case gives the program: the buffers (table, byte, format, words), then the images (with their side).
struct Inputs {
    buffers: Vec<(u32, u32, DXGI_FORMAT, Vec<u32>)>,
    images: Vec<(u32, u32, DXGI_FORMAT, u32, Vec<u32>)>,
}

fn inputs(c: Case) -> Inputs {
    // The constants (table A +0x1020), the view's (table B +0x60), the groups' places, the counts.
    let f = f32::to_bits;
    let surface = if c.full { SIDE } else { 2 * SIDE };
    let mut k = vec![0u32; 1024];
    for p in 0..3 {
        let row = |v: &mut Vec<u32>, at: usize, s: u32| {
            v[at..at + 4].copy_from_slice(&[f(s as f32), f(s as f32), f(1.0 / s as f32), f(1.0 / s as f32)]);
        };
        row(&mut k, 4 * p, SIDE);
        row(&mut k, 12 + 4 * p, surface);
        (k[4 * (13 + p)], k[4 * (13 + p) + 1]) = (f(0.9), f(0.2));
        (k[4 * (32 + p)], k[4 * (32 + p) + 1]) = (mix(c.frame, 7), mix(c.frame, 8));
        (k[4 * (35 + p)], k[4 * (35 + p) + 1]) = (f(c.budget.0), f(c.budget.1));
        (k[4 * (49 + p)], k[4 * (49 + p) + 1], k[4 * (49 + p) + 2]) = (GRID, GRID, GRID * GRID);
    }
    (k[0xB4 / 4], k[0x180 / 4], k[0x2B8 / 4], k[0x304 / 4]) = (TILE, c.frame, c.angle, f(0.01));
    let mut view: Vec<u32> = (0..1024).map(|i| f((mix(i, 3) >> 8) as f32 / 8_388_608.0 - 1.0)).collect();
    (view[0x4C / 4], view[0x50 / 4]) = (f(1.0 / surface as f32), f(1.0 / surface as f32));
    // (8 x 8 pixels a group; four groups an entry where the rays have the full size)
    let cell = if c.full { 16 } else { 8 };
    let across = SIDE / cell;
    let places: Vec<u32> = (0..across * across).map(|i| i / across * cell << 16 | i % across * cell).collect();
    let tiles: Vec<u32> = (0..GRID * GRID).map(|i| 40 + 14 * i).collect();
    let mut wanted = vec![0u32; 64];
    wanted[0] = c.wanted;
    let floats = |s: u32| (0..surface * surface).map(|i| f((mix(i, s) >> 8) as f32 / 16_777_216.0)).collect::<Vec<u32>>();
    let ints = |s: u32| (0..4 * surface * surface).map(|i| mix(i, s) & 0x77).collect::<Vec<u32>>();
    Inputs {
        buffers: vec![
            (0, 0x1020, DXGI_FORMAT_R32_TYPELESS, k),
            (1, 0x60, DXGI_FORMAT_R32_TYPELESS, view),
            (1, 0x0, DXGI_FORMAT_R32_UINT, places),
            (1, 0x20, DXGI_FORMAT_R32_UINT, wanted),
            (1, 0x40, DXGI_FORMAT_R32_UINT, tiles),
        ],
        images: vec![
            (1, 0x120, DXGI_FORMAT_R32_UINT, SIDE, (0..SIDE * SIDE).map(|i| ray(i, c.seed)).collect::<Vec<u32>>()),
            (1, 0x80, DXGI_FORMAT_R32_FLOAT, surface, floats(11)),
            (1, 0xA0, DXGI_FORMAT_R32G32B32A32_UINT, surface, ints(12)),
            (0, 0x700, DXGI_FORMAT_R32G32B32A32_UINT, surface, ints(13)),
            (0, 0x840, DXGI_FORMAT_R32_FLOAT, surface, floats(14)),
            (1, 0xC0, DXGI_FORMAT_R32_FLOAT, surface, floats(15)),
            (1, 0xE0, DXGI_FORMAT_R32_FLOAT, surface, floats(16)),
        ],
    }
}

fn run(host: &Host, root: &ID3D12RootSignature, pso: &ID3D12PipelineState, shader: &HostShader, c: Case) -> Out {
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
        let given = inputs(c);
        for (t, b, format, data) in given.buffers {
            let r = upload(device, &data);
            device.CreateShaderResourceView(&r, Some(&buffer_srv(format, data.len())), place(t, b));
            keep.push(r);
        }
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
        let mut image = None;
        for (t, b, format, side, data) in given.images {
            let uav = b == 0x120;
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(side),
                Height: side,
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
            let r = r.expect("texture");
            let (fp, rows, row, total) = footprint(device, &r);
            let mut up = vec![0u32; total as usize / 4 + 64];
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
                image = Some(r);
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
        let image = image.expect("the rays' image");
        let bin_bytes = u64::from(GRID * GRID * 8 * 4);
        let bins = buffer(device, bin_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
        let up = upload(device, &vec![0u32; bin_bytes as usize / 4]);
        cl.CopyBufferRegion(&bins, 0, &up, 0, bin_bytes);
        cl.ResourceBarrier(&[transition(&bins, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        keep.push(up);
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: bin_bytes as u32 / 4,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        device.CreateUnorderedAccessView(&bins, None, Some(&desc), place(1, 0x100));
        let lists = upload(device, &lists);
        cl.SetDescriptorHeaps(&[Some(heap.clone())]);
        cl.SetComputeRootSignature(root);
        cl.SetPipelineState(pso);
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
                RootType::Constants => c.path,
                RootType::Other(super::shader::USER_GROUP_BASE) => 0,
                other => panic!("user data {other:?} not made here"),
            };
        }
        cl.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
        cl.Dispatch(SIDE * SIDE / 64, 1, 1);
        cl.ResourceBarrier(&[
            transition(&bins, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&image, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
        ]);
        let bins_back = buffer(device, bin_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
        cl.CopyBufferRegion(&bins_back, 0, &bins, 0, bin_bytes);
        let (fp, rows, row, total) = footprint(device, &image);
        let image_back = buffer(device, total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
        cl.CopyTextureRegion(&placed(&image_back, fp), 0, 0, 0, &whole(&image), None);
        cl.Close().expect("close");
        queue.ExecuteCommandLists(&[Some(cl.cast().expect("list"))]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        queue.Signal(&fence, 1).expect("signal");
        while fence.GetCompletedValue() < 1 {
            device.GetDeviceRemovedReason().expect("device");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        device.GetDeviceRemovedReason().expect("device");
        let read = |b: &ID3D12Resource, bytes: u64| {
            let mut p = std::ptr::null_mut();
            b.Map(0, None, Some(&mut p)).expect("map");
            let v = std::slice::from_raw_parts(p.cast::<u32>(), bytes as usize / 4).to_vec();
            b.Unmap(0, None);
            v
        };
        let (pitch, n) = (fp.Footprint.RowPitch as usize / 4, row as usize / 4);
        let words = read(&image_back, total);
        let out = Out { rays: (0..rows as usize).flat_map(|y| words[y * pitch..][..n].to_vec()).collect(), bins: read(&bins_back, bin_bytes) };
        drop(keep);
        out
    }
}

#[test]
#[ignore = "the title's two cull programs and our forms of them, in LARP_GLASS_CULL: run by hand on the device"]
fn glass_cull_is_the_titles_but_for_the_glass() {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = env("LARP_GLASS_CULL").expect("LARP_GLASS_CULL is not set");
    super::set_host_max_wave(32);
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    let host = Host::new().expect("device");
    for hash in ["03e3e26783a5799b", "88def822f75bd744"] {
        let title = translate_as_launched(&format!("{dir}/in/{hash}.compute.cdxil"));
        let (root, title_pso) = host.compute_pipeline(&title).expect("the translation");
        let form = |n: &str| {
            let dxil = std::fs::read(format!("{dir}/out/{n}/{hash}.compute.dxil")).expect(n);
            host.compute_pipeline_with(&root, &dxil).expect(n)
        };
        let (same, all, spread) = (form("same"), form("all"), form("spread"));
        let go = |pso: &ID3D12PipelineState, c: Case| run(&host, &root, pso, &title, c);
        let (mut cases, mut levels, mut changed) = (0, [0u32; 2], 0);
        for full in [false, true] {
            for angle in [0, 1] {
                for path in 0..3 {
                    let case = |frame| Case { path, frame, full, budget: (2048.0, 220.0), wanted: 3000, angle, seed: 1 + path + 3 * angle };
                    let (mut kept, mut ours): (Vec<Vec<bool>>, Vec<Vec<bool>>) = (vec![], vec![]);
                    for frame in 100..116 {
                        let c = case(frame);
                        let t = go(&title_pso, c);
                        assert!(t == go(&title_pso, c), "the translation itself is not steady");
                        let dropped = (0..SIDE * SIDE).filter(|&i| is_ray(ray(i, c.seed)) && t.rays[i as usize] & CULLED != 0).count() as u32;
                        assert!(dropped > if path == 0 { 20 } else { 100 }, "{hash} path {path}: the budget drops {dropped} rays only");
                        levels[usize::from(path == 1)] += dropped;
                        assert!(t == go(&same, c), "{hash} same, path {path} frame {frame}: not the translation's");
                        let (a, s) = (go(&all, c), go(&spread, c));
                        if path != 1 {
                            assert!(t == a && t == s, "{hash} path {path} frame {frame}: a path that is not glass changed");
                        } else {
                            let free = go(&title_pso, Case { budget: (1e9, 1e9), angle: 0, ..c });
                            assert!(free.rays.iter().all(|&w| !is_ray(w) || w & CULLED == 0), "the endless budget drops rays");
                            assert!(a == free, "{hash} all, frame {frame}: not what the title writes with an endless budget");
                            assert!(a != t, "the planted difference is not seen");
                            let many = Case { wanted: 1_500_001, budget: (1_024_000.0, 220.0), ..c };
                            assert!(go(&title_pso, many) == go(&all, many), "{hash} all, past the limit: not the title's");
                            let most = Case { wanted: 1_500_000, ..many };
                            assert!(go(&all, most) == free, "{hash} all, at the limit");
                            changed += u32::from(s != t);
                            kept.push(t.rays.iter().map(|w| w & CULLED == 0).collect());
                            ours.push(s.rays.iter().map(|w| w & CULLED == 0).collect());
                            let bits = |o: &Out| o.rays.iter().map(|w| w & !CULLED).collect::<Vec<u32>>();
                            assert!(bits(&t) == bits(&s), "spread changed more than the cull's bit");
                            if hash.starts_with("03e3") {
                                assert_eq!(s.bins.iter().sum::<u32>(), s.rays.iter().filter(|&&w| is_ray(w) && w & CULLED == 0).count() as u32);
                            }
                        }
                        cases += 1;
                    }
                    if path == 1 {
                        // Over 16 frames: as many of each pixel's, and how long it misses in a row.
                        let gap = |v: &[Vec<bool>], i: usize| {
                            let (mut most, mut now) = (0, 0);
                            for f in 0..32 {
                                now = if v[f % 16][i] { 0 } else { now + 1 };
                                most = most.max(now);
                            }
                            most
                        };
                        let mut longest = std::collections::BTreeMap::new();
                        for i in (0..(SIDE * SIDE) as usize).filter(|&i| is_ray(ray(i as u32, case(0).seed))) {
                            let count = |v: &[Vec<bool>]| v.iter().filter(|f| f[i]).count();
                            // (the frame's own pick of a pixel of each 2 x 2 moves the angle's limit and the tile asked,
                            // and the level with them; at the full size without that limit it stands)
                            assert!(angle == 1 || !full || count(&kept) == count(&ours), "pixel {i} keeps another share");
                            *longest.entry((count(&ours), gap(&kept, i), gap(&ours, i))).or_insert(0) += 1;
                        }
                        eprintln!("{hash} full {full} angle {angle}: (kept of 16, title's longest gap, ours) -> pixels {longest:?}");
                    }
                }
            }
        }
        assert!(changed > 0, "spread never differed");
        eprintln!("{hash}: {cases} cases; rays dropped by the title, other paths and glass: {levels:?}; same, all and spread as they must be");
    }
}

/// The title's own code on the same inputs ([`crate::reference`]), and what it left open.
fn title(p: &NativeProgram, c: Case, order: Order) -> (Out, std::collections::BTreeSet<&'static str>) {
    let StageIo::Cs(io) = &p.io else { panic!("not a compute program") };
    let bytes = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let table = |t: u32| 0x0010_0000 * u64::from(t + 1);
    let mut tables = [vec![0u32; 0x800], vec![0u32; 0x800]];
    let mut areas: Vec<(u64, Vec<u8>)> = Vec::new();
    let given = inputs(c);
    let mut lay = |t: u32, b: u32, words: &[u32], held: Vec<u8>| {
        tables[t as usize][b as usize / 4..][..words.len()].copy_from_slice(words);
        areas.push((0x1_0000_0000 + ((areas.len() as u64) << 24), held));
    };
    let place = |n: usize| 0x1_0000_0000 + ((n as u64) << 24);
    for (n, (t, b, format, data)) in given.buffers.iter().enumerate() {
        let len = data.len() as u32;
        // (constants count bytes; a typed view, records of its format)
        let words = if *format == DXGI_FORMAT_R32_UINT { buffer_words(place(n), 4, len, 20, 1) } else { buffer_words(place(n), 0, 4 * len, 20, 3) };
        lay(*t, *b, &words, bytes(data));
    }
    let first = given.buffers.len();
    for (n, (t, b, format, side, data)) in given.images.iter().enumerate() {
        let at = place(first + n);
        let own = match *format {
            DXGI_FORMAT_R32_UINT => 20,
            DXGI_FORMAT_R32_FLOAT => 22,
            _ => 75,
        };
        let words = [(at >> 8) as u32, (at >> 40) as u32 | own << 20 | (side - 1 & 3) << 30, side - 1 >> 2 | (side - 1) << 14 | 1 << 31, 0xFAC | 9 << 28, 0, 0, 0, 0];
        lay(*t, *b, &words, bytes(data));
    }
    let bins = first + given.images.len();
    // (88def822 counts nothing)
    let stride = p.used.iter().find(|u| u.user_data == 5 && 4 * u.table_offset_dwords == 0x100 && u.kind == ResourceType::Uav).map_or(4, |u| u.stride);
    let records = GRID * GRID * 8;
    lay(1, 0x100, &buffer_words(place(bins), stride, records, 20, 0), vec![0; records as usize * 4]);
    areas.extend([(table(0), bytes(&tables[0])), (table(1), bytes(&tables[1])), (CODE, p.code.clone())]);
    let mut mem = Memory(areas);
    let mut sgprs = vec![0u32; usize::from(io.initialized_sgprs()).max(16)];
    for u in &p.layout {
        match u.root {
            RootType::Table => sgprs[usize::from(u.user_data)] = table(u32::from(u.user_data) - 4) as u32,
            RootType::Constants => sgprs[usize::from(u.user_data)] = c.path,
            RootType::ImmediateSampler => {}
            other => panic!("a root parameter {other:?}"),
        }
    }
    let (ids, _) = io.system_sgprs();
    let groups = SIDE * SIDE / 64;
    let mut open = std::collections::BTreeSet::new();
    for x in 0..groups {
        let x = if order == Order::Backward { groups - 1 - x } else { x };
        for (id, v) in ids.iter().zip([x, 0, 0]) {
            if let Some(s) = id {
                sgprs[usize::from(*s)] = v;
            }
        }
        let d = Dispatch {
            wave64: p.wave64,
            vgprs: p.vgprs,
            threads: io.threads,
            sgprs: sgprs.clone(),
            ids: io.thread_id_vgprs(),
            lds_bytes: io.lds_bytes(),
            float_mode: 0xC0,
            order,
            limit: 1 << 22,
        };
        open.extend(reference(&p.code, &d, &mut mem).unwrap_or_else(|e| panic!("group {x}: {e}")).open);
    }
    let words = |n: usize| mem.0[n].1.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect::<Vec<u32>>();
    (Out { rays: words(first), bins: words(bins) }, open)
}

/// The shipped forms against the title's machine code, not against our translation of it: what differs besides the rays
/// that ours keeps. `LARP_GLASS_CULL` as above; `LARP_GLASS_FORM`: the form to look at (default `all`).
#[test]
#[ignore = "the title's two cull programs and our forms of them, in LARP_GLASS_CULL: run by hand on the device"]
fn glass_cull_against_the_console_program() {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = env("LARP_GLASS_CULL").expect("LARP_GLASS_CULL is not set");
    let form = env("LARP_GLASS_FORM").unwrap_or_else(|| "all".to_owned());
    super::set_host_max_wave(32);
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    let host = Host::new().expect("device");
    for hash in ["03e3e26783a5799b", "88def822f75bd744"] {
        let container = format!("{dir}/in/{hash}.compute.cdxil");
        let p = program(&container);
        let ours = translate_as_launched(&container);
        let (root, _) = host.compute_pipeline(&ours).expect("the translation");
        let dxil = std::fs::read(format!("{dir}/out/{form}/{hash}.compute.dxil")).expect("the form");
        let pso = host.compute_pipeline_with(&root, &dxil).expect("the form");
        let mut open = std::collections::BTreeSet::new();
        // By path (and the glass past its limit of rays): rays, dropped by the title, by ours, the cull's bit apart each
        // way, another bit apart, cases in which the title's groups backwards give something else, counts apart.
        let mut sums = std::collections::BTreeMap::<&str, [u32; 8]>::new();
        for full in [false, true] {
            for angle in [0, 1] {
                for frame in 100..104 {
                    for (name, path, budget, wanted) in [
                        ("path 0", 0, (2048.0, 220.0), 3000),
                        ("glass", 1, (2048.0, 220.0), 3000),
                        ("glass, endless budget", 1, (1e9, 1e9), 3000),
                        ("glass past the limit", 1, (1_024_000.0, 220.0), 1_500_001),
                        ("path 2", 2, (2048.0, 220.0), 3000),
                    ] {
                        let c = Case { path, frame, full, budget, wanted, angle, seed: 1 + path + 3 * angle };
                        let (t, said) = title(&p, c, Order::Forward);
                        open.extend(said);
                        let back = title(&p, c, Order::Backward).0;
                        let o = run(&host, &root, &pso, &ours, c);
                        let n = sums.entry(name).or_default();
                        for (i, (&a, &b)) in t.rays.iter().zip(&o.rays).enumerate() {
                            let was = ray(i as u32, c.seed);
                            n[0] += u32::from(is_ray(was));
                            n[1] += u32::from(is_ray(was) && a & CULLED != 0);
                            n[2] += u32::from(is_ray(was) && b & CULLED != 0);
                            n[3] += u32::from(a & CULLED != 0 && b & CULLED == 0);
                            n[4] += u32::from(a & CULLED == 0 && b & CULLED != 0);
                            if (a ^ b) & !CULLED != 0 {
                                n[5] += 1;
                                eprintln!("{hash} {c:?} pixel {i}: was {was:08x}, title {a:08x}, ours {b:08x}");
                            }
                        }
                        n[6] += u32::from(t != back);
                        n[7] += t.bins.iter().zip(&o.bins).filter(|(a, b)| a != b).count() as u32;
                        if hash.starts_with("03e3") {
                            let kept = |o: &Out| o.rays.iter().filter(|&&w| is_ray(w) && w & CULLED == 0).count() as u32;
                            assert_eq!(t.bins.iter().sum::<u32>(), kept(&t), "the title's counts are not its rays");
                            assert_eq!(o.bins.iter().sum::<u32>(), kept(&o), "our counts are not our rays");
                        }
                    }
                }
            }
        }
        eprintln!("{hash} {form}: the model leaves open {open:?}");
        for (name, [rays, title, ours, less, more, other, turned, bins]) in sums {
            eprintln!("{hash} {form} {name}: {rays} rays, dropped by the title {title}, by ours {ours}; dropped by the title alone {less}, by ours alone {more}; another bit apart {other}; order apart {turned}; counts apart {bins}");
        }
    }
}
