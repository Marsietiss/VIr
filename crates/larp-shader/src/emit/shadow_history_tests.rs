//! `LARP_SHADOW_HISTORY` on the device: the four whole programs of the distant sun shadow
//! (`shaders/replace-rq` and `shaders/replace`) compiled as `apps/larp/build.rs` does, off, careful and
//! strong, on a made frame of 64 x 32 pixels with empty ray structures (every ray misses: light 1, so a
//! restarted word reads 255 and one that kept a history near the history's value). As the title has it, the
//! previous depth is of HALF the size: one per word, of the nearest or farthest of its four pixels in turn.
//!
//! - twigs one pixel wide before a wall, nothing moving: off restarts their words every frame, careful and
//!   strong keep each surface's own history, and the light does not wander up or down;
//! - a still edge whose place the jitter moved by a pixel: the same;
//! - an uncovered surface (the thing before it moved far, or by one pixel): careful writes what off writes,
//!   strong the uncovered surface's own history or what off writes;
//! - a surface that moved in the world: every mode writes what off writes.
//!
//! `cargo test -p larp-shader --lib shadow_history -- --ignored --nocapture`; `LARP_SHADOW_TEST_SHADERS`
//! names another `shaders` folder (an older include, which must fail).

use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::equiv_tests::{HEAP, buffer, footprint, transition, upload};
use super::host::Host;

const W: usize = 64;
const H: usize = 32;
/// The second table's first entry in the list (its user data dword is 32 times that).
const TABLE: usize = 128;
const NEAR: f32 = 300.0;
const BACK: f32 = 1500.0;
/// The history words' values and count: the near surface's, the back's.
const NEAR_WORD: u32 = 9 << 8 | 200;
const BACK_WORD: u32 = 9 << 8 | 40;

/// One frame's inputs: per pixel the depth now and the motion in pixels (to the last frame's place);
/// per 2 x 2 pixels the last frame's depth and word; and the turn: 0 for the farthest of the four in the
/// words of an even place, 1 for the nearest there, the other way in the odd ones.
struct Frame {
    now: Vec<f32>,
    then: Vec<f32>,
    motion: Vec<[f32; 2]>,
    words: Vec<u32>,
    turn: u32,
}

/// The near surface where `now` / `then` say so (by the pixel's column), the back elsewhere; `motion` is
/// the near one's. The last frame had the other turn, and each word of it is the surface that turn took.
fn frame(now: impl Fn(usize) -> bool, then: impl Fn(usize) -> bool, motion: [f32; 2], turn: u32) -> Frame {
    let mut f = Frame { now: vec![], then: vec![], motion: vec![], words: vec![], turn };
    for i in 0..W * H {
        let x = i % W;
        f.now.push(if now(x) { NEAR } else { BACK });
        f.motion.push(if now(x) { motion } else { [0.0; 2] });
    }
    for i in 0..W * H / 4 {
        let (x, y) = (i % (W / 2), i / (W / 2));
        let pair = [then(2 * x), then(2 * x + 1)];
        let near = if takes_far(x, y, 1 - turn) { pair == [true; 2] } else { pair != [false; 2] };
        f.then.push(if near { NEAR } else { BACK });
        f.words.push(if near { NEAR_WORD } else { BACK_WORD });
    }
    f
}

fn takes_far(x: usize, y: usize, turn: u32) -> bool {
    (x as u32 ^ y as u32 ^ turn) & 1 == 0
}

fn compiled(dir: &str, name: &str, mode: u32) -> Vec<u8> {
    let shaders = match std::env::var_os("LARP_SHADOW_TEST_SHADERS") {
        Some(other) => other.into(),
        None => std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders"),
    };
    let out = std::env::temp_dir().join(format!("shadow-history-{}-{dir}-{name}-{mode}.dxil", std::process::id()));
    let mut cmd = std::process::Command::new(super::card_probe_tests::dxc_path());
    cmd.args(["-nologo", "-T", "cs_6_6", "-E", "main", "-HV", "2021", "-O3", "-Gis", "-Qstrip_reflect", "-Qstrip_debug"]);
    if dir == "replace-rq" {
        cmd.arg("-enable-16bit-types").arg("-I").arg(shaders.join("replace"));
    }
    cmd.arg(format!("-DLARP_VIEW_HEAP_SIZE={HEAP}u"));
    if mode > 0 {
        cmd.arg(format!("-DLARP_SHADOW_HISTORY={mode}"));
    }
    let run = cmd.arg(shaders.join(dir).join(format!("{name}.compute.hlsl"))).arg("-Fo").arg(&out).output().expect("dxc");
    assert!(run.status.success(), "dxc: {}", String::from_utf8_lossy(&run.stderr));
    let bytes = std::fs::read(&out).expect("dxil");
    let _ = std::fs::remove_file(&out);
    bytes
}

/// The programs' bindings: b0 space0 (16 dwords), t248-t250, t252, t253 space1, samplers s0 and s1.
fn root_signature(device: &ID3D12Device) -> Result<ID3D12RootSignature, String> {
    let srv = |register: u32| D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: register, RegisterSpace: 1, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let constants = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 16 },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [constants, srv(248), srv(249), srv(250), srv(252), srv(253)];
    let samplers = [0, 1].map(|register| D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ShaderRegister: register,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        ..Default::default()
    });
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read within its size.
    unsafe {
        let mut blob = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).map_err(|e| e.to_string())?;
        let blob: ID3DBlob = blob.ok_or("no root signature blob")?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes).map_err(|e| e.to_string())
    }
}

/// The words one run of `dxil` writes for the frame `f`, one per 2 x 2 pixels, in so many groups.
fn run(host: &Host, dxil: &[u8], f: &Frame, groups: u32) -> Result<Vec<u32>, String> {
    let device = &host.device;
    let root = root_signature(device)?;
    let pso = host.compute_pipeline_with(&root, dxil)?;
    let e = |e: windows::core::Error| e.to_string();
    // SAFETY: D3D12 calls on live objects with valid descriptions; every resource outlives the
    // list's execution, which is waited for; mapped ranges are read and written within their size.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .map_err(e)?;
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
        let cl: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(e)?;
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: HEAP,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .map_err(e)?;
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        let mut keep: Vec<ID3D12Resource> = Vec::new();
        let mut lists = vec![0u32; 256];
        let mut slot = 0u32;
        let mut next = |entry: Option<usize>| {
            let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot as usize * step };
            if let Some(entry) = entry {
                lists[entry] = slot;
            }
            slot += 1;
            at
        };
        // Raw views: 4096 dwords each, zero but for what is named.
        let raw = |named: &[(usize, u32)]| {
            let mut words = vec![0u32; 4096];
            for &(at, word) in named {
                words[at / 4] = word;
            }
            upload(device, &words)
        };
        let b = f32::to_bits;
        let (w, h) = (W as f32, H as f32);
        let tile_count = (W / 16 * H / 16) as u32;
        let raws: [(Option<usize>, Vec<(usize, u32)>); 10] = [
            // (slot 0: every entry not named)
            (None, vec![]),
            (Some(8), vec![]),
            // the frame's turn of nearest and farthest
            (Some(10), vec![(1520, f.turn)]),
            // the tile list: first tile 0, count
            (Some(TABLE + 2), vec![(0, 0), (4, tile_count)]),
            // the view: pixel size, depth = 1 / z (near is 1, as the title has it: it picks the nearest or
            // farthest by the ratio of the raw depths), the rows, the sizes
            (
                Some(TABLE + 4),
                vec![(4, b(0.01)), (8, b(-1.0)), (12, b(-1.0)), (16, b(1.0)), (32, b(0.5)), (48, b(1.0)), (68, b(w)), (72, b(h)), (76, b(1.0 / w)), (80, b(1.0 / h))],
            ),
            // the sun's direction, along x
            (Some(TABLE), vec![(272, b(1.0))]),
            // the previous view's rows, no move
            (Some(70), vec![(0, b(1.0)), (20, b(0.5)), (40, b(1.0))]),
            (Some(TABLE + 11), vec![]),
            (Some(TABLE + 12), vec![(8, b(1.0))]),
            // the depths over which the most frames go from 4 to 16
            (Some(TABLE + 14), vec![(16 * 16, 0), (16 * 16 + 4, b(100.0))]),
        ];
        for (entry, named) in &raws {
            let r = raw(named);
            device.CreateShaderResourceView(
                &r,
                Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 4096, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
                    },
                }),
                next(*entry),
            );
            keep.push(r);
        }
        // The tiles' words: place, and bit 2 of the high half (trace, no window test).
        {
            let tiles: Vec<u32> = (0..tile_count).map(|t| 4 << 16 | (t / (W as u32 / 16)) << 8 | t % (W as u32 / 16)).collect();
            let up = upload(device, &tiles);
            let r = buffer(device, 4 * u64::from(tile_count), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
            cl.CopyResource(&r, &up);
            cl.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: tile_count, ..Default::default() },
                },
            };
            device.CreateUnorderedAccessView(&r, None, Some(&desc), next(Some(60)));
            keep.extend([up, r]);
        }
        // The textures: entry, format, width, dwords of a texel, data; the last is the one written.
        let normal = [0.0f32, 0.0, 8.0 / 255.0, 128.0 / 255.0].map(b);
        let textures: [(usize, DXGI_FORMAT, usize, usize, Vec<u32>); 8] = [
            (52, DXGI_FORMAT_R32G32B32A32_FLOAT, W, 4, normal.repeat(W * H)),
            (25, DXGI_FORMAT_R32G32_UINT, W, 2, vec![0; 2 * W * H]),
            (30, DXGI_FORMAT_R32G32B32A32_FLOAT, W, 4, vec![0; 4 * W * H]),
            (TABLE + 6, DXGI_FORMAT_R32_UINT, W / 2, 1, f.words.clone()),
            (TABLE + 7, DXGI_FORMAT_R32_FLOAT, W, 1, f.now.iter().map(|d| b(1.0 / d)).collect()),
            (TABLE + 8, DXGI_FORMAT_R32_FLOAT, W / 2, 1, f.then.iter().map(|&d| b(d)).collect()),
            (TABLE + 9, DXGI_FORMAT_R32G32_FLOAT, W, 2, f.motion.iter().flatten().map(|&m| b(m)).collect()),
            (TABLE + 10, DXGI_FORMAT_R32_UINT, W / 2, 1, vec![0xFFFF; W * H / 4]),
        ];
        let mut written = None;
        for (entry, format, width, dwords, data) in &textures {
            let last = *entry == TABLE + 10;
            let height = data.len() / dwords / width;
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: *width as u64,
                Height: height as u32,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: *format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: if last { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
                ..Default::default()
            };
            let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut made: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut made)
                .map_err(e)?;
            let tex = made.ok_or("texture")?;
            let (fp, _, _, total) = footprint(device, &tex);
            let pitch = fp.Footprint.RowPitch as usize / 4;
            let mut padded = vec![0u32; (total as usize).div_ceil(4).max(pitch * height)];
            for (y, row) in data.chunks(width * dwords).enumerate() {
                padded[y * pitch..][..row.len()].copy_from_slice(row);
            }
            let up = upload(device, &padded);
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&tex),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&up),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            cl.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            if last {
                cl.ResourceBarrier(&[transition(&tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                device.CreateUnorderedAccessView(&tex, None, None, next(Some(*entry)));
                written = Some(tex.clone());
            } else {
                cl.ResourceBarrier(&[transition(&tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                device.CreateShaderResourceView(&tex, None, next(Some(*entry)));
            }
            keep.extend([up, tex]);
        }
        let written = written.ok_or("no output")?;
        // An empty top level: every ray misses.
        let scene = {
            let device5: ID3D12Device5 = device.cast().map_err(e)?;
            let l4: ID3D12GraphicsCommandList4 = cl.cast().map_err(e)?;
            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
                NumDescs: 0,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: 0 },
            };
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
            let state = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
            let made = buffer(device, info.ResultDataMaxSizeInBytes.max(256), D3D12_HEAP_TYPE_DEFAULT, state, true);
            let scratch = buffer(device, info.ScratchDataSizeInBytes.max(256), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
            l4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: made.GetGPUVirtualAddress(),
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            cl.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
                },
            }]);
            keep.push(scratch);
            made
        };
        let lists = upload(device, &lists);
        let shifts = upload(device, &vec![0u32; 1024]);
        cl.SetDescriptorHeaps(&[Some(heap.clone())]);
        cl.SetComputeRootSignature(&root);
        cl.SetPipelineState(&pso);
        let mut user = [0u32; 16];
        // (dword 4 the first table's place in the list, 5 the second's, 7 the first group)
        user[5] = TABLE as u32 * 32;
        cl.SetComputeRoot32BitConstants(0, 16, user.as_ptr().cast(), 0);
        for k in 1..4 {
            cl.SetComputeRootShaderResourceView(k, scene.GetGPUVirtualAddress());
        }
        cl.SetComputeRootShaderResourceView(4, lists.GetGPUVirtualAddress());
        cl.SetComputeRootShaderResourceView(5, shifts.GetGPUVirtualAddress());
        cl.Dispatch(groups, 1, 1);
        cl.ResourceBarrier(&[transition(&written, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let (fp, _, _, total) = footprint(device, &written);
        let back = buffer(device, total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&back),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&written),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        cl.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        cl.Close().map_err(e)?;
        queue.ExecuteCommandLists(&[Some(cl.cast().map_err(e)?)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(e)?;
        queue.Signal(&fence, 1).map_err(e)?;
        while fence.GetCompletedValue() < 1 {
            device.GetDeviceRemovedReason().map_err(e)?;
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        device.GetDeviceRemovedReason().map_err(e)?;
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).map_err(e)?;
        let mut out = Vec::new();
        for y in 0..H / 2 {
            let row = p.cast::<u8>().add(y * fp.Footprint.RowPitch as usize).cast::<u32>();
            out.extend_from_slice(std::slice::from_raw_parts(row, W / 2));
        }
        back.Unmap(0, None);
        drop((keep, lists, shifts, scene));
        Ok(out)
    }
}

/// The programs and the pixels a side one lane of each writes words for.
const PROGRAMS: [(&str, usize); 4] = [
    ("a1b20bc47e3c9597", 2),
    ("e8c962358d862e3f", 2),
    ("17829ac71aab4e8d", 4),
    ("afeea48bbb9913ad", 4),
];

#[test]
#[ignore = "needs a ray-tracing device and dxc"]
fn shadow_history_is_kept_on_a_still_edge_only() {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let host = Host::new().expect("device");
    let count = |w: u32| w >> 8 & 15;
    // A word's light without this frame's ray (light 1, the last of `count`), as the root the word holds.
    let root = |w: u32| {
        let l = ((w & 255) as f32 / 255.0).powi(2);
        let l = if count(w) == 10 { (l - 0.1) / 0.9 } else { l };
        l.max(0.0).sqrt() * 255.0
    };
    let is = |w: u32, of: u32| count(w) >= 9 && (root(w) - (of & 255) as f32).abs() < 3.0;
    let words = || (0..W * H / 4).map(|i| (i, i % (W / 2), i / (W / 2)));
    for dir in ["replace-rq", "replace"] {
        for (name, side) in PROGRAMS {
            let groups = (W * H / (32 * side * side)) as u32;
            let builds = [0, 1, 2].map(|mode| compiled(dir, name, mode));
            let all = |f: &Frame| [0, 1, 2].map(|m: usize| run(&host, &builds[m], f, groups).expect("run"));
            let show = |what: &str, out: &[Vec<u32>; 3], x: usize| {
                println!("{dir} {name} {what}, words of column {x} (count:value), off / careful / strong:");
                for o in out {
                    let of = (0..8).map(|y| o[y * W / 2 + x]);
                    println!("  {}", of.map(|w| format!("{}:{}", count(w), w & 255)).collect::<Vec<_>>().join(" "));
                }
            };
            for turn in [0, 1] {
                // The same place in both frames: no mode changes a word, and all of them go on.
                let out = all(&frame(|x| x >= 32, |x| x >= 32, [0.0; 2], turn));
                assert_eq!(out[0], out[1]);
                assert_eq!(out[0], out[2]);
                assert!(out[0].iter().all(|&w| count(w) >= 9), "the frame without a refusal has one");

                // Twigs of one pixel before the wall, nothing moves; the wall's light grows by 6 a row.
                let twig = |x: usize| x % 8 == 1;
                let mut f = frame(twig, twig, [0.0; 2], turn);
                for (i, _, y) in words().filter(|&(i, ..)| f.then[i] == BACK).collect::<Vec<_>>() {
                    f.words[i] = BACK_WORD + 6 * y as u32;
                }
                let out = all(&f);
                show(&format!("twigs, turn {turn}"), &out, 4);
                for (i, x, y) in words().filter(|w| w.1 % 4 == 0) {
                    assert!(count(out[0][i]) <= 1, "off does not restart the twig's word {x}, {y}: {:x}", out[0][i]);
                    // (the first and last rows have no row beyond to balance the mean)
                    if !(1..H / 2 - 1).contains(&y) {
                        continue;
                    }
                    let of = if takes_far(x, y, turn) { BACK_WORD + 6 * y as u32 } else { NEAR_WORD };
                    for (m, kept) in out.iter().enumerate().skip(1) {
                        assert!(is(kept[i], of), "mode {m}, word {x}, {y}: {:x}, not near {of:x}", kept[i]);
                    }
                }
                for (i, x, y) in words().filter(|w| w.1 % 4 != 0) {
                    assert!(out[1][i] == out[0][i] && out[2][i] == out[0][i], "word {x}, {y} was not refused and changed");
                }

                // The edge a pixel further: column 16 is the near surface now and was half the back.
                let out = all(&frame(|x| x >= 32, |x| x >= 33, [0.0; 2], turn));
                show(&format!("still edge, turn {turn}"), &out, 16);
                let refused = words().filter(|w| count(out[0][w.0]) <= 1).count();
                assert!(refused >= H / 4 && words().all(|(i, x, _)| x == 16 || count(out[0][i]) >= 9), "{refused} refused");
                for kept in &out[1..] {
                    assert!(words().filter(|w| w.1 == 16).all(|w| is(kept[w.0], NEAR_WORD)));
                    assert!(words().filter(|w| count(out[0][w.0]) >= 9).all(|w| kept[w.0] == out[0][w.0]));
                }

                // The near thing went 8 pixels, or one, and uncovered the back; the near surface itself
                // moved 8 pixels down (its place in the world is another).
                for (what, f, moved) in [
                    ("uncovered by 8", frame(|x| (40..56).contains(&x), |x| (32..48).contains(&x), [-8.0, 0.0], turn), false),
                    ("uncovered by 1", frame(|x| x >= 33, |x| x >= 32, [-1.0, 0.0], turn), false),
                    ("moved", frame(|x| x >= 32, |x| x >= 32, [0.0, -8.0], turn), true),
                ] {
                    let out = all(&f);
                    show(&format!("{what}, turn {turn}"), &out, 16);
                    assert!(out[0].iter().any(|&w| count(w) <= 1), "{what}: off restarts nothing, so this shows nothing");
                    assert_eq!(out[0], out[1], "{what}: careful kept a history");
                    let changed: Vec<u32> = words().filter(|w| out[2][w.0] != out[0][w.0]).map(|w| out[2][w.0]).collect();
                    assert!(changed.iter().all(|&w| is(w, BACK_WORD)), "{what}: strong kept another surface's history: {changed:x?}");
                    assert_eq!(changed.is_empty(), moved, "{what}: {} words changed by strong", changed.len());
                }
            }
        }
    }
}
