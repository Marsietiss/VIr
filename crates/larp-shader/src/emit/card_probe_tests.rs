//! RT-SHIMMER-2: what this card and driver do with the forms in which a replacement shader
//! (dxc, `-O3`) and a translation differ, measured, not assumed. One small program
//! (`probe/card_probe.hlsl`), compiled as a replacement is and again strict (`-Gis`), run once
//! each on the same inputs; the test prints the facts and asserts only its controls:
//!
//! 1. a multiply-add marked precise, one not marked, a strict multiply then add, and a multiply
//!    then add with fast flags: which of them the card fuses (triples where the fused and the
//!    split result differ decide it);
//! 2. float compares with fast flags on NaN, infinity and zeros against IEEE's ordered compare;
//! 3. the distant shadow upsample's neighbour choice (17829ac71aab4e8d) on equal depths, zero
//!    depths (the sky), infinities and NaN;
//! 4. integer texels (`R16_UINT`, `R32_UINT`, `R8_UINT`) read through a float-typed handle by
//!    `Load` and by `GatherRed`, and the bits of an `R32_FLOAT` texel (denormal and NaN patterns
//!    included), against the same read through an integer-typed handle; `WaveActiveBitOr` of both;
//! 5. `WaveReadLaneAt` of a lane that has returned.
//!
//! `cargo test -p larp-shader --lib card_probe -- --ignored --nocapture`.

use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::host::Host;

/// Threads of the probe's one group, entries of its input and texels of each texture (8 x 8).
const N: usize = 64;
/// Dwords a thread writes (`probe/card_probe.hlsl`).
const OUT: usize = 64;

const QNAN: u32 = 0x7fc0_0000;
const INF: u32 = 0x7f80_0000;

pub(super) fn dxc_path() -> std::path::PathBuf {
    if let Some(d) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return d.into();
    }
    let kits = std::path::Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let mut found: Vec<std::path::PathBuf> = std::fs::read_dir(kits)
        .into_iter()
        .flatten()
        .flatten()
        .map(|v| v.path().join("x64").join("dxc.exe"))
        .filter(|p| p.is_file())
        .collect();
    found.sort();
    found.pop().unwrap_or_else(|| "dxc".into())
}

/// The probe compiled as `apps/larp/build.rs` compiles a `shaders/replace-rq` source, `strict`
/// with `-Gis` added.
fn probe(strict: bool) -> Vec<u8> {
    let src =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/emit/probe/card_probe.hlsl");
    let out = std::env::temp_dir().join(format!(
        "card-probe-{}-{}.dxil",
        std::process::id(),
        u8::from(strict)
    ));
    let mut cmd = std::process::Command::new(dxc_path());
    cmd.args([
        "-nologo",
        "-T",
        "cs_6_6",
        "-E",
        "main",
        "-HV",
        "2021",
        "-enable-16bit-types",
        "-O3",
        "-Qstrip_reflect",
        "-Qstrip_debug",
    ]);
    if strict {
        cmd.arg("-Gis");
    }
    let run = cmd.arg(&src).arg("-Fo").arg(&out).output().expect("dxc");
    assert!(
        run.status.success(),
        "dxc (strict {strict}): {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let bytes = std::fs::read(&out).expect("dxil");
    let _ = std::fs::remove_file(&out);
    bytes
}

fn next(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *seed >> 8
}

/// The input entries (a, b, c, d as bits).
/// 0..24: a, b in [1, 2) and c = -(a * b rounded), d = a: the split result is 0 and the fused
/// one the product's rounding error. 24..40: pairs for the compares. 40..64: depths for the
/// upsample's choice (a the pixel's, c and d two neighbours').
fn entries() -> Vec<[u32; 4]> {
    let mut seed = 0x1357_9bdf_u32;
    let mut v = Vec::with_capacity(N);
    for _ in 0..24 {
        let a = f32::from_bits(0x3f80_0000 | (next(&mut seed) & 0x7f_ffff));
        let b = f32::from_bits(0x3f80_0000 | (next(&mut seed) & 0x7f_ffff));
        let c = -(a * b);
        v.push([a.to_bits(), b.to_bits(), c.to_bits(), a.to_bits()]);
    }
    let one = 1.0f32.to_bits();
    let pairs: [(u32, u32); 16] = [
        (QNAN, one),
        (one, QNAN),
        (QNAN, QNAN),
        (INF, INF),
        (INF, one),
        (0xff80_0000, INF),
        (0, 0x8000_0000),
        (1, 0),
        (1, 2),
        (one, one),
        (one, 2.0f32.to_bits()),
        (2.0f32.to_bits(), one),
        (0xffc0_0000, one),
        (INF, QNAN),
        (0, QNAN),
        (0x7f80_0001, one),
    ];
    for (a, b) in pairs {
        v.push([a, b, one, one]);
    }
    let f = |x: f32| x.to_bits();
    let depths: [(u32, u32, u32); 24] = [
        (f(1.0), f(1.0), f(1.0)),
        (f(1.0), 0, f(1.0)),
        (f(1.0), f(1.0), 0),
        (0, 0, f(1.0)),
        (0, f(1.0), 0),
        (0, 0, 0),
        (f(1000.0), f(1000.0), f(1000.0001)),
        (f(1000.0), f(1000.0001), f(1000.0)),
        (f(1.0), INF, f(1.0)),
        (f(1.0), f(1.0), INF),
        (INF, f(1.0), f(1.0)),
        (INF, INF, f(1.0)),
        (QNAN, f(1.0), f(1.0)),
        (f(1.0), QNAN, f(1.0)),
        (f(1.0), f(1.0), QNAN),
        (f(3.0), f(3.0), f(3.0)),
        (f(1e-30), f(1e-30), f(1.0)),
        (0x0000_1000, 0x0000_1000, f(1.0)),
        (f(1.0), 0x0000_1000, f(1.0)),
        (f(0.5), f(0.5), f(3.0)),
        (f(3.0), f(0.5), f(3.0)),
        (f(7.0), f(7.0), f(7.0)),
        (f(0.1), f(0.1), f(0.1)),
        (f(1.0), 0x8000_0000, f(1.0)),
    ];
    for (a, c, d) in depths {
        v.push([a, one, c, d]);
    }
    assert_eq!(v.len(), N);
    v
}

/// The texels' 32-bit patterns: small integers, denormal bit patterns (1 to 0x7fffff), NaN
/// patterns, infinities, the smallest normal, ordinary floats.
fn texels() -> Vec<u32> {
    let mut v: Vec<u32> = vec![
        0,
        1,
        2,
        3,
        0xff,
        0x100,
        0xfff,
        0x1234,
        0xffff,
        0x1_0000,
        0x7f_ffff,
        0x40_0000,
        0x80_0000,
        0x80_0001,
        INF,
        QNAN,
        0x7f80_0001,
        0xffc0_0001,
        0x7fff_ffff,
        0xffff_ffff,
        0x3f80_0000,
        0x8000_0000,
        0x8000_0001,
        0x807f_ffff,
        0x0f0f,
        0x0f08,
    ];
    let mut seed = 0x2468_ace1_u32;
    while v.len() < N {
        let r = next(&mut seed) ^ (next(&mut seed) << 12);
        v.push(match v.len() % 4 {
            0 => r & 0x7f_ffff,         // a denormal's bits
            1 => INF | (r & 0x7f_ffff), // a NaN's (or infinity's) bits
            2 => r & 0xfff,             // a count and a value, as the upsample packs them
            _ => r,
        });
    }
    v
}

pub(super) fn buffer(
    device: &ID3D12Device,
    bytes: u64,
    heap: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
    uav: bool,
) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES {
        Type: heap,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        },
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: valid descriptions and out pointer.
    unsafe {
        device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r)
    }
    .expect("CreateCommittedResource");
    r.expect("resource")
}

pub(super) fn upload(device: &ID3D12Device, bytes: &[u8], size: u64) -> ID3D12Resource {
    let r = buffer(
        device,
        size.max(bytes.len() as u64).max(4),
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        false,
    );
    // SAFETY: a mapped upload buffer of at least `bytes.len()` bytes.
    unsafe {
        let mut at = std::ptr::null_mut();
        r.Map(0, None, Some(&mut at)).expect("Map");
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at.cast::<u8>(), bytes.len());
        r.Unmap(0, None);
    }
    r
}

pub(super) fn transition(
    r: &ID3D12Resource,
    from: D3D12_RESOURCE_STATES,
    to: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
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

/// The root signature of the probe: `In` (t0 space1), `Out` (u0 space1), a point sampler that
/// clamps (s0 space0), the view heap directly indexed.
fn root_signature(device: &ID3D12Device) -> Result<ID3D12RootSignature, String> {
    let view = |kind: D3D12_ROOT_PARAMETER_TYPE| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: 0,
                RegisterSpace: 1,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        view(D3D12_ROOT_PARAMETER_TYPE_SRV),
        view(D3D12_ROOT_PARAMETER_TYPE_UAV),
    ];
    let samplers = [D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MipLODBias: 0.0,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        BorderColor: D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
        MinLOD: 0.0,
        MaxLOD: 0.0,
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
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
        let mut error = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error))
            .map_err(|e| e.to_string())?;
        let blob: ID3DBlob = blob.ok_or("no root signature blob")?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device
            .CreateRootSignature(0, bytes)
            .map_err(|e| e.to_string())
    }
}

/// One run of `dxil` on the inputs: the dwords every thread wrote.
fn run(
    host: &Host,
    root: &ID3D12RootSignature,
    dxil: &[u8],
    input: &[[u32; 4]],
    pattern: &[u32],
) -> Result<Vec<u32>, String> {
    let pso = host.compute_pipeline_with(root, dxil)?;
    let device = &host.device;
    let e = |e: windows::core::Error| e.to_string();
    let out_bytes = (N * OUT * 4) as u64;
    // SAFETY: D3D12 calls on live objects with valid descriptions; every resource outlives the
    // list's execution, which is waited for; mapped ranges are read and written within their size.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .map_err(e)?;
        let alloc: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .map_err(e)?;
        let cl: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
            .map_err(e)?;
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 13,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .map_err(e)?;
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        let mut keep: Vec<ID3D12Resource> = Vec::new();
        // The textures, 8 x 8: slot 0 R16_UINT, 1 R32_UINT, 2 R8_UINT, 3 R32_FLOAT (the bits),
        // 4 R8G8_UINT (the texel's low byte in the second channel), 5 and 6 the stencil plane of a
        // depth-stencil texture (32-bit and 24-bit depth), viewed as the title views it (plane 1,
        // X32_TYPELESS_G8X24_UINT or X24_TYPELESS_G8_UINT, the default component mapping: the
        // stencil is the second channel), which `descriptor/host.rs` passes on as described.
        // (the resource's format, the view's, bytes of a texel, where the pattern's bytes go, the plane)
        let formats = [
            (
                DXGI_FORMAT_R16_UINT,
                DXGI_FORMAT_R16_UINT,
                2usize,
                0usize,
                0u32,
            ),
            (DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32_UINT, 4, 0, 0),
            (DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R8_UINT, 1, 0, 0),
            (DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_FLOAT, 4, 0, 0),
            (DXGI_FORMAT_R8G8_UINT, DXGI_FORMAT_R8G8_UINT, 1, 1, 0),
            (
                DXGI_FORMAT_R32G8X24_TYPELESS,
                DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
                1,
                0,
                1,
            ),
            (
                DXGI_FORMAT_R24G8_TYPELESS,
                DXGI_FORMAT_X24_TYPELESS_G8_UINT,
                1,
                0,
                1,
            ),
            (DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R16_FLOAT, 2, 0, 0),
        ];
        for (slot, &(format, view_format, width, offset, plane)) in formats.iter().enumerate() {
            let stencil = plane == 1;
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 8,
                Height: 8,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: if stencil {
                    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                } else {
                    D3D12_RESOURCE_FLAG_NONE
                },
                ..Default::default()
            };
            let props = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let mut tex: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut tex,
                )
                .map_err(e)?;
            let tex = tex.ok_or("texture")?;
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut total = 0u64;
            device.GetCopyableFootprints(
                &desc,
                plane,
                1,
                0,
                Some(&mut fp),
                None,
                None,
                Some(&mut total),
            );
            let mut bytes = vec![0u8; total as usize];
            for y in 0..8usize {
                for x in 0..8usize {
                    let texel = fp.Offset as usize
                        + y * fp.Footprint.RowPitch as usize
                        + x * (width + offset);
                    let at = texel + offset;
                    bytes[at..at + width]
                        .copy_from_slice(&pattern[y * 8 + x].to_le_bytes()[..width]);
                }
            }
            let up = upload(device, &bytes, total);
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&tex),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: plane,
                },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&up),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: fp,
                },
            };
            cl.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            cl.ResourceBarrier(&[transition(
                &tex,
                D3D12_RESOURCE_STATE_COPY_DEST,
                if stencil {
                    D3D12_RESOURCE_STATE_DEPTH_READ | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                } else {
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                },
            )]);
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: view_format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        PlaneSlice: plane,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            };
            device.CreateShaderResourceView(
                &tex,
                Some(&view),
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu.ptr + slot * step,
                },
            );
            keep.push(tex);
            keep.push(up);
        }
        // The textures the probe stores into through a float-typed handle: slots 8 to 12.
        let stored = [
            (DXGI_FORMAT_R16_UINT, 2usize),
            (DXGI_FORMAT_R32_UINT, 4),
            (DXGI_FORMAT_R32_FLOAT, 4),
            (DXGI_FORMAT_R8_UINT, 1),
            (DXGI_FORMAT_R16_FLOAT, 2),
        ];
        let mut targets = Vec::new();
        for (k, &(format, width)) in stored.iter().enumerate() {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 8,
                Height: 8,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let props = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let mut tex: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    None,
                    &mut tex,
                )
                .map_err(e)?;
            let tex = tex.ok_or("stored texture")?;
            let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            device.CreateUnorderedAccessView(
                &tex,
                None,
                Some(&view),
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu.ptr + (8 + k) * step,
                },
            );
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut total = 0u64;
            device.GetCopyableFootprints(
                &desc,
                0,
                1,
                0,
                Some(&mut fp),
                None,
                None,
                Some(&mut total),
            );
            let copy = buffer(
                device,
                total,
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
                false,
            );
            targets.push((tex, copy, fp, width));
        }
        let words: Vec<u8> = input
            .iter()
            .flatten()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let inputs = upload(device, &words, words.len() as u64);
        let out = buffer(
            device,
            out_bytes,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            true,
        );
        let back = buffer(
            device,
            out_bytes,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
            false,
        );
        cl.SetDescriptorHeaps(&[Some(heap.clone())]);
        cl.SetComputeRootSignature(root);
        cl.SetPipelineState(&pso);
        cl.SetComputeRootShaderResourceView(0, inputs.GetGPUVirtualAddress());
        cl.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
        cl.Dispatch(1, 1, 1);
        cl.ResourceBarrier(&[transition(
            &out,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        cl.CopyBufferRegion(&back, 0, &out, 0, out_bytes);
        for (tex, copy, fp, _) in &targets {
            cl.ResourceBarrier(&[transition(
                tex,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(tex),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(copy),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: *fp,
                },
            };
            cl.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        }
        cl.Close().map_err(e)?;
        queue.ExecuteCommandLists(&[Some(cl.cast().map_err(e)?)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(e)?;
        queue.Signal(&fence, 1).map_err(e)?;
        while fence.GetCompletedValue() < 1 {
            if device.GetDeviceRemovedReason().is_err() {
                return Err(format!(
                    "device removed: {:?}",
                    device.GetDeviceRemovedReason()
                ));
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).map_err(e)?;
        let mut dwords = std::slice::from_raw_parts(p.cast::<u32>(), N * OUT).to_vec();
        back.Unmap(0, None);
        // After the threads' dwords: the stored textures' texels, 64 each, in the order of `stored`.
        for (_, copy, fp, width) in &targets {
            let mut p = std::ptr::null_mut();
            copy.Map(0, None, Some(&mut p)).map_err(e)?;
            let base = p.cast::<u8>().add(fp.Offset as usize);
            for y in 0..8usize {
                for x in 0..8usize {
                    let mut texel = [0u8; 4];
                    std::ptr::copy_nonoverlapping(
                        base.add(y * fp.Footprint.RowPitch as usize + x * width),
                        texel.as_mut_ptr(),
                        *width,
                    );
                    dwords.push(u32::from_le_bytes(texel));
                }
            }
            copy.Unmap(0, None);
        }
        drop(targets);
        drop(keep);
        Ok(dwords)
    }
}

/// The upsample's distance `|mad(-|a|, 1 / |z|, 1)|`, the multiply-add fused or split.
fn dist(a: f32, z: f32, fused: bool) -> f32 {
    let inv = 1.0 / z.abs();
    let neg = -a.abs();
    (if fused {
        neg.mul_add(inv, 1.0)
    } else {
        neg * inv + 1.0
    })
    .abs()
}

/// IEEE's compares of the probe's dword 4.
fn compares(a: f32, b: f32) -> u32 {
    u32::from(a < b)
        | u32::from(a >= b) << 1
        | u32::from(!(a < b)) << 2
        | u32::from(a == b) << 3
        | u32::from(a != b) << 4
        | u32::from(a > b) << 5
        | u32::from(a <= b) << 6
        | u32::from(!(a >= b)) << 7
}

/// The choice bits of the probe's dword 5 as IEEE gives them.
fn choice(a: f32, c: f32, d: f32, fused: bool) -> u32 {
    let (dc, dd) = (dist(a, c, fused), dist(a, d, fused));
    let both = dc.to_bits() | dd.to_bits();
    // (the console's minimum: of two zeros the bits or-ed, else the lesser, a NaN operand dropped)
    let least = if both & 0x7fff_ffff == 0 {
        f32::from_bits(both)
    } else {
        dc.min(dd)
    };
    u32::from(dc < dd) | u32::from(least < 0.035) << 1
}

/// The four texels `GatherRed` returns at the corner after texel (x, y), in its order (x of the
/// result first): (x, y+1), (x+1, y+1), (x+1, y), (x, y), clamped.
fn gathered(pattern: &[u32], x: usize, y: usize, mask: u32) -> [u32; 4] {
    let (x1, y1) = ((x + 1).min(7), (y + 1).min(7));
    [
        pattern[y1 * 8 + x],
        pattern[y1 * 8 + x1],
        pattern[y * 8 + x1],
        pattern[y * 8 + x],
    ]
    .map(|t| t & mask)
}

fn kind(bits: u32) -> &'static str {
    match bits & 0x7fff_ffff {
        0 => "zero",
        1..=0x7f_ffff => "denormal",
        INF => "infinity",
        b if b > INF => "NaN",
        _ => "normal",
    }
}

/// The value of a half (IEEE binary16), exact in an f32; a NaN keeps its payload's top bits.
fn half_value(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from(h >> 10 & 0x1f);
    let man = u32::from(h & 0x3ff);
    let bits = match (exp, man) {
        (0, 0) => 0,
        (0, m) => {
            // A denormal half: m * 2^-24.
            let top = 31 - m.leading_zeros();
            (top + 127 - 24) << 23 | (m << (23 - top)) & 0x7f_ffff
        }
        (31, m) => 0x7f80_0000 | m << 13,
        (e, m) => (e + 127 - 15) << 23 | m << 13,
    };
    f32::from_bits(sign | bits)
}

/// What one build did, printed, with the controls asserted.
fn report(name: &str, got: &[u32], input: &[[u32; 4]], pattern: &[u32]) {
    let at = |i: usize, k: usize| got[i * OUT + k];
    // 1. The multiply-adds.
    let mut tell = 0;
    let mut tally = [[0u32; 3]; 4]; // per form: fused, split, neither
    for (i, w) in input.iter().enumerate().take(24) {
        let [a, b, c, d] = w.map(f32::from_bits);
        let forms = [(a, b, c), (b, a, c), (a, b, c), (d, b, c)];
        for (k, (x, y, z)) in forms.into_iter().enumerate() {
            let (fused, split) = (x.mul_add(y, z).to_bits(), (x * y + z).to_bits());
            if fused == split {
                continue;
            }
            if k == 0 {
                tell += 1;
            }
            let g = at(i, k);
            tally[k][if g == fused {
                0
            } else if g == split {
                1
            } else {
                2
            }] += 1;
        }
    }
    assert!(
        tell >= 8,
        "{name}: only {tell} triples tell a fused multiply-add from a split one"
    );
    for (k, form) in [
        "marked mad (precise)",
        "unmarked mad",
        "strict multiply then add",
        "multiply then add, not precise",
    ]
    .iter()
    .enumerate()
    {
        let [f, s, n] = tally[k];
        eprintln!(
            "{name}: {form}: fused in {f}, split in {s}, neither in {n} of {} triples that tell",
            f + s + n
        );
    }
    // 2. The compares.
    let mut wrong = 0;
    for (i, w) in input.iter().enumerate() {
        let [a, b, ..] = w.map(f32::from_bits);
        let (want, g) = (compares(a, b), at(i, 4));
        if g != want {
            wrong += 1;
            eprintln!(
                "{name}: compares of {:#010x} ({}) and {:#010x} ({}): card {g:#04x}, IEEE {want:#04x}",
                w[0],
                kind(w[0]),
                w[1],
                kind(w[1])
            );
        }
    }
    eprintln!(
        "{name}: compares (a < b, >=, !(<), ==, !=, >, <=, !(>=)): {wrong} of {N} entries differ from IEEE's ordered compares"
    );
    // 3. The upsample's choice.
    let (mut as_fused, mut as_split, mut neither) = (0, 0, 0);
    for (i, w) in input.iter().enumerate() {
        let [a, _, c, d] = w.map(f32::from_bits);
        let (f, s, g) = (choice(a, c, d, true), choice(a, c, d, false), at(i, 5));
        match (g == f, g == s) {
            (true, true) => {}
            (true, false) => as_fused += 1,
            (false, true) => as_split += 1,
            _ => {
                neither += 1;
                eprintln!(
                    "{name}: choice for depths {:#010x} / {:#010x} / {:#010x}: card {g}, IEEE fused {f}, IEEE split {s}; its mad {:#010x}, |mad| {:#010x}",
                    w[0],
                    w[2],
                    w[3],
                    at(i, 6),
                    at(i, 7)
                );
            }
        }
    }
    eprintln!(
        "{name}: the upsample's choice: {as_fused} entries only as fused, {as_split} only as split, {neither} as neither (the rest agree both ways)"
    );
    // 4. Integer texels through a float handle.
    let masks = [0xffffu32, 0xffff_ffff, 0xff];
    for (t, (format, mask)) in ["R16_UINT", "R32_UINT", "R8_UINT"]
        .iter()
        .zip(masks)
        .enumerate()
    {
        let control = (0..N)
            .filter(|&i| at(i, 12 + t) == pattern[i] & mask)
            .count();
        assert_eq!(
            control, N,
            "{name}: {format} through an integer handle does not give the texels: the textures are not what the test made"
        );
        let load: Vec<usize> = (0..N)
            .filter(|&i| at(i, 8 + t) != pattern[i] & mask)
            .collect();
        eprintln!(
            "{name}: {format} Load through a float handle: {} of {N} texels differ from the texel",
            load.len()
        );
        for &i in load.iter().take(6) {
            eprintln!(
                "{name}:   texel {:#010x} ({}) read as {:#010x}",
                pattern[i] & mask,
                kind(pattern[i] & mask),
                at(i, 8 + t)
            );
        }
        let (mut by_float, mut by_int, mut shown) = (0, 0, 0);
        for i in 0..N {
            let want = gathered(pattern, i % 8, i / 8, mask);
            for k in 0..4 {
                let (f, u) = (at(i, 16 + 4 * t + k), at(i, 32 + 4 * t + k));
                by_int += u32::from(u != want[k]);
                if f != want[k] {
                    by_float += 1;
                    if shown < 6 {
                        shown += 1;
                        eprintln!(
                            "{name}:   gathered texel {:#010x} ({}) read as {f:#010x} (integer handle {u:#010x})",
                            want[k],
                            kind(want[k])
                        );
                    }
                }
            }
        }
        eprintln!(
            "{name}: {format} GatherRed: through a float handle {by_float} of {} values differ from the texel, through an integer handle {by_int}",
            N * 4
        );
    }
    let (mut load, mut gather) = (Vec::new(), 0);
    // By kind of the gathered float texel: how many values, how many changed, how many came as 0.
    let mut by_kind: std::collections::BTreeMap<&'static str, [usize; 3]> = Default::default();
    let mut pairs: std::collections::BTreeSet<(u32, u32)> = Default::default();
    for i in 0..N {
        if at(i, 11) != pattern[i] {
            load.push(i);
        }
        let want = gathered(pattern, i % 8, i / 8, u32::MAX);
        gather += (0..4).filter(|&k| at(i, 28 + k) != want[k]).count();
        for k in 0..4 {
            let got = at(i, 28 + k);
            let n = by_kind.entry(kind(want[k])).or_default();
            n[0] += 1;
            n[1] += usize::from(got != want[k]);
            n[2] += usize::from(got != want[k] && got & 0x7fff_ffff == 0);
            if got != want[k] && got & 0x7fff_ffff != 0 {
                pairs.insert((want[k], got));
            }
        }
    }
    // Every distinct pattern that came back as another value than itself or zero.
    for (want, got) in pairs.iter().take(40) {
        eprintln!(
            "{name}:   R32_FLOAT gathered {want:#010x} ({}) came as {got:#010x}",
            kind(*want)
        );
    }
    for (kind, n) in &by_kind {
        eprintln!(
            "{name}:   R32_FLOAT GatherRed of {kind} patterns: {} of {} values changed, {} of them to zero",
            n[1], n[0], n[2]
        );
    }
    eprintln!(
        "{name}: R32_FLOAT bits: Load differs in {} of {N} texels, GatherRed in {gather} of {} values",
        load.len(),
        N * 4
    );
    for &i in load.iter().take(8) {
        eprintln!(
            "{name}:   float texel {:#010x} ({}) loaded as {:#010x}",
            pattern[i],
            kind(pattern[i]),
            at(i, 11)
        );
    }
    for class in ["zero", "denormal", "normal", "infinity", "NaN"] {
        let of: Vec<usize> = (0..N).filter(|&i| kind(pattern[i]) == class).collect();
        let kept = of.iter().filter(|&&i| at(i, 11) == pattern[i]).count();
        let int_kept = of.iter().filter(|&&i| at(i, 9) == pattern[i]).count();
        let moved = of.iter().filter(|&&i| at(i, 48) == pattern[i]).count();
        eprintln!(
            "{name}:   {class} patterns: {} texels; R32_FLOAT Load keeps {kept}; R32_UINT through a float handle keeps {int_kept}, through a select and a float variable {moved}",
            of.len()
        );
    }
    for (what, k) in [
        ("R8G8_UINT's second channel", 55usize),
        (
            "the stencil plane of D32_S8 (X32_TYPELESS_G8X24_UINT, second channel)",
            53,
        ),
        (
            "the stencil plane of D24_S8 (X24_TYPELESS_G8_UINT, second channel)",
            57,
        ),
    ] {
        let control = (0..N)
            .filter(|&i| at(i, k + 1) == pattern[i] & 0xff)
            .count();
        let float = (0..N).filter(|&i| at(i, k) != pattern[i] & 0xff).count();
        eprintln!(
            "{name}: {what}: Load through a float handle differs in {float} of {N} texels (through an integer handle {} of {N} are the texel)",
            control
        );
        for i in (0..N).filter(|&i| at(i, k) != pattern[i] & 0xff).take(4) {
            eprintln!(
                "{name}:   texel {:#04x} read as {:#010x}",
                pattern[i] & 0xff,
                at(i, k)
            );
        }
    }
    for (k, (what, mask)) in [
        ("R16_UINT", 0xffffu32),
        ("R32_UINT", u32::MAX),
        ("R32_FLOAT", u32::MAX),
        ("R8_UINT", 0xff),
        ("R16_FLOAT (the float converted to a half)", 0xffff),
    ]
    .into_iter()
    .enumerate()
    {
        let stored = |i: usize| got[N * OUT + k * N + i];
        let wrong: Vec<usize> = (0..N).filter(|&i| stored(i) != pattern[i] & mask).collect();
        eprintln!(
            "{name}: bits stored through a float handle into {what}: {} of {N} texels differ from the bits",
            wrong.len()
        );
        for &i in wrong.iter().take(6) {
            eprintln!(
                "{name}:   {:#010x} ({}) stored as {:#010x}",
                pattern[i],
                kind(pattern[i]),
                stored(i)
            );
        }
    }
    // R16_FLOAT: the texel is the pattern's low 16 bits as a half; a float handle gives its value.
    let (mut load, mut gather, mut small, mut small_zero) = (0, 0, 0, 0);
    for i in 0..N {
        load += usize::from(at(i, 59) != half_value(pattern[i] as u16).to_bits());
        let want = gathered(pattern, i % 8, i / 8, 0xffff);
        for k in 0..4 {
            let v = half_value(want[k] as u16).to_bits();
            let got = at(i, 60 + k);
            gather += usize::from(got != v);
            // A half that is itself denormal (exponent 0, a mantissa): a normal float once converted.
            if want[k] & 0x7c00 == 0 && want[k] & 0x3ff != 0 {
                small += 1;
                small_zero += usize::from(got & 0x7fff_ffff == 0);
            }
        }
    }
    eprintln!(
        "{name}: R16_FLOAT: Load differs from the half's value in {load} of {N} texels, GatherRed in {gather} of {} values; denormal halves gathered: {small}, of them as zero {small_zero}",
        N * 4
    );
    let or_all = pattern.iter().fold(0, |a, &p| a | p);
    eprintln!(
        "{name}: WaveActiveBitOr over the wave (the texels' or is {or_all:#010x}): float handle {:#010x}, integer handle {:#010x}; lanes in a wave {}",
        at(0, 44),
        at(0, 45),
        at(0, 46)
    );
    let nan_equal = (0..N)
        .filter(|&i| kind(pattern[i]) == "NaN" && at(i, 49) == 1)
        .count();
    eprintln!(
        "{name}: a NaN pattern loaded through the float handle compares equal to itself in {nan_equal} threads (0 = the card treats the value as a float)"
    );
    // 5. A lane that has returned, read by its neighbour.
    let ran = (0..N).filter(|&i| at(i, 52) == i as u32 + 1).count();
    assert_eq!(ran, N, "{name}: not every thread ran to its end");
    let even: Vec<usize> = (0..N).step_by(2).collect();
    let value = even
        .iter()
        .filter(|&&i| at(i, 50) == pattern[i + 1])
        .count();
    let number = even.iter().filter(|&&i| at(i, 51) == i as u32 + 2).count();
    let zero = even.iter().filter(|&&i| at(i, 51) == 0).count();
    eprintln!(
        "{name}: WaveReadLaneAt of a returned lane: its texel came back in {value} of {} lanes, its thread number in {number}, 0 in {zero} (lane index of thread 0: {}, of thread 1: {})",
        even.len(),
        at(0, 47),
        at(1, 47)
    );
}

#[test]
#[ignore = "runs on the machine's card: by hand, `card_probe -- --ignored --nocapture`"]
fn card_probe_of_replacement_forms() {
    let _gpu = super::host::GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let host = Host::new().expect("device");
    let root = root_signature(&host.device).expect("root signature");
    let (input, pattern) = (entries(), texels());
    let as_replacement = run(&host, &root, &probe(false), &input, &pattern)
        .expect("the probe as a replacement is compiled");
    let strict =
        run(&host, &root, &probe(true), &input, &pattern).expect("the probe compiled strict");
    report("as a replacement (-O3)", &as_replacement, &input, &pattern);
    report("strict (-O3 -Gis)", &strict, &input, &pattern);
    let differ: Vec<(usize, usize)> = (0..N * OUT)
        .filter(|&k| as_replacement[k] != strict[k])
        .map(|k| (k / OUT, k % OUT))
        .collect();
    eprintln!(
        "the two builds differ in {} of {} dwords",
        differ.len(),
        N * OUT
    );
    for (i, k) in differ.iter().take(24) {
        eprintln!(
            "  entry {i} dword {k}: as a replacement {:#010x}, strict {:#010x}",
            as_replacement[i * OUT + k],
            strict[i * OUT + k]
        );
    }
}

#[test]
fn card_probe_inputs_cover_what_they_claim() {
    let (input, pattern) = (entries(), texels());
    // The first 24 triples tell fused from split: split gives 0 by construction.
    let tell = input.iter().take(24).filter(|w| {
        let [a, b, c, _] = w.map(f32::from_bits);
        a * b + c == 0.0 && a.mul_add(b, c) != 0.0
    });
    assert!(tell.count() >= 16);
    for class in ["zero", "denormal", "normal", "infinity", "NaN"] {
        assert!(
            pattern.iter().any(|&p| kind(p) == class),
            "no {class} pattern"
        );
    }
    assert_eq!(pattern.len(), N);
    // IEEE's answers the report compares with: a NaN is less than, equal to and greater than nothing.
    assert_eq!(compares(f32::NAN, 1.0), 0b1001_0100);
    assert_eq!(compares(1.0, 1.0), 0b0100_1110);
    // The sky as a neighbour (depth 0): its distance is infinite and never the lesser.
    assert_eq!(choice(1.0, 0.0, 1.0, true) & 1, 0);
    assert_eq!(choice(1.0, 1.0, 0.0, true) & 1, 1);
    assert_eq!(gathered(&pattern, 7, 7, u32::MAX), [pattern[63]; 4]);
    // Halves: 1.0, the least denormal (2^-24), the greatest denormal, infinity.
    assert_eq!(half_value(0x3c00), 1.0);
    assert_eq!(half_value(0x0001), 2f32.powi(-24));
    assert_eq!(half_value(0x03ff), 1023.0 * 2f32.powi(-24));
    assert_eq!(half_value(0xfc00), f32::NEG_INFINITY);
}
