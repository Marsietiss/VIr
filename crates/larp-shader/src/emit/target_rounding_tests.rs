//! TRANSLATOR-2, plan row A9k: what a render target of fewer bits keeps of a 32-bit colour, against
//! what it keeps of the title's export form for such targets, which rounds toward zero to a half
//! first (`v_cvt_pkrtz_f16_f32`). Every pixel puts out one value a channel, once as it is and once
//! in that form; the stored bits are compared, channel by channel. Measured, not asserted: the
//! asserts are the controls (a half target keeps the form's value as it is; the values drawn are
//! the ones worked out here).
//!
//! `target_rounding -- --ignored --nocapture`; without blending, then with it over a target that
//! holds something, and with the form the translation takes for fixed-point targets, the cut.

use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::host::Host;

const SIDE: u32 = 64;

const SOURCE: &str = r#"
[RootSignature("")]
float4 vs(uint i : SV_VertexID) : SV_Position { return float4(i == 1 ? 3 : -1, i == 2 ? -3 : 1, 0.5, 1); }
float form(float v) {
#if HALF == 2
    return asfloat(asuint(v) & 0xffffe000);
#elif HALF
    if (v >= 65504) return 65504;
    if (v < 6.103515625e-05) return trunc(v * 16777216.0) / 16777216.0;
    return asfloat(asuint(v) & 0xffffe000);
#else
    return v;
#endif
}
[RootSignature("")]
float4 ps(float4 at : SV_Position) : SV_Target {
    uint i = uint(at.y) * 64 + uint(at.x);
    return float4(form(asfloat(0x3f000000 + i * 2047)), form(asfloat(0x3b000000 + i * 16381)),
                  form(asfloat(0x47000000 + i * 5003)), form(asfloat(0x33000000 + i * 22523)));
}
"#;

/// What pixel `i` puts out in channel `c` (the source above).
fn value(i: u32, c: usize) -> f32 {
    let (from, step) = [(0x3f00_0000, 2047), (0x3b00_0000, 16381), (0x4700_0000, 5003), (0x3300_0000, 22523)][c];
    f32::from_bits(from + i * step)
}

/// `v`, not negative, as a half: toward zero, or to the nearest (ties to even).
fn half_of(v: f32, nearest: bool) -> u32 {
    let v = f64::from(v);
    // (the halves' bits count up with their value, the denormal ones from 0)
    let e = (v.log2().floor() as i32).max(-14);
    let units = v * 2f64.powi(10 - e);
    let units = if nearest { units.round_ties_even() } else { units.trunc() };
    let bits = ((e + 14) as u32) * 1024 + units as u32;
    if nearest { bits.min(0x7c00) } else { bits.min(0x7bff) }
}

fn compiled(entry: &str, profile: &str, half: u8) -> Vec<u8> {
    let at = |end: &str| std::env::temp_dir().join(format!("target-rounding-{}-{entry}-{}.{end}", std::process::id(), half));
    let (src, out) = (at("hlsl"), at("dxil"));
    std::fs::write(&src, SOURCE).expect("the source");
    let run = std::process::Command::new(super::card_probe_tests::dxc_path())
        .args(["-nologo", "-T", profile, "-E", entry, "-O3", "-Gis", "-D", &format!("HALF={half}")])
        .arg(&src)
        .arg("-Fo")
        .arg(&out)
        .output()
        .expect("dxc");
    assert!(run.status.success(), "dxc: {}", String::from_utf8_lossy(&run.stderr));
    let bytes = std::fs::read(&out).expect("dxil");
    let _ = (std::fs::remove_file(&src), std::fs::remove_file(&out));
    bytes
}

/// What a blended target holds before the draw.
const HELD: [f32; 4] = [0.3, 0.01, 3000.0, 1e-5];
/// The blend's own factor.
const FACTOR: [f32; 4] = [0.7, 0.3, 0.6, 0.9];

/// The texels of a `format` target (`bytes` each) after `ps` has drawn over it, row behind row;
/// with `blend`, what is drawn and what is held added, each times its factor.
fn drawn(
    host: &Host,
    vs: &[u8],
    ps: &[u8],
    format: DXGI_FORMAT,
    bytes: usize,
    blend: Option<(D3D12_BLEND, D3D12_BLEND)>,
) -> windows::core::Result<Vec<u8>> {
    let device = &host.device;
    // SAFETY: D3D12 calls on live objects with valid descriptions; every resource outlives the
    // list's execution, which is waited for; the mapped range is read within its size.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, vs)?;
        let code = |b: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr().cast(), BytecodeLength: b.len() };
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            VS: code(vs),
            PS: code(ps),
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, ..Default::default() },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        if let Some((drawn, held)) = blend {
            let b = &mut desc.BlendState.RenderTarget[0];
            b.BlendEnable = true.into();
            (b.SrcBlend, b.SrcBlendAlpha, b.DestBlend, b.DestBlendAlpha) = (drawn, drawn, held, held);
            (b.BlendOp, b.BlendOpAlpha) = (D3D12_BLEND_OP_ADD, D3D12_BLEND_OP_ADD);
        }
        desc.RTVFormats[0] = format;
        let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;

        let resource = |kind, desc: &D3D12_RESOURCE_DESC, state| -> windows::core::Result<ID3D12Resource> {
            let props = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
            let mut r: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut r)?;
            Ok(r.expect("a resource"))
        };
        let target = resource(
            D3D12_HEAP_TYPE_DEFAULT,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: SIDE.into(),
                Height: SIDE,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        )?;
        let (mut print, mut total) = (D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(), 0);
        device.GetCopyableFootprints(&target.GetDesc(), 0, 1, 0, Some(&mut print), None, None, Some(&mut total));
        let back = resource(
            D3D12_HEAP_TYPE_READBACK,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: total,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COPY_DEST,
        )?;
        let heap: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })?;
        let view = heap.GetCPUDescriptorHandleForHeapStart();
        device.CreateRenderTargetView(&target, None, view);

        let queue: ID3D12CommandQueue =
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })?;
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, &pso)?;
        list.SetGraphicsRootSignature(&root);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.OMSetRenderTargets(1, Some(&view), false, None);
        list.ClearRenderTargetView(view, &HELD, None);
        list.OMSetBlendFactor(Some(&FACTOR));
        list.RSSetViewports(&[D3D12_VIEWPORT { Width: SIDE as f32, Height: SIDE as f32, MaxDepth: 1.0, ..Default::default() }]);
        list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: SIDE as i32, bottom: SIDE as i32 }]);
        list.DrawInstanced(3, 1, 0, 0);
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::transmute_copy(&target),
                    Subresource: 0,
                    StateBefore: D3D12_RESOURCE_STATE_RENDER_TARGET,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                }),
            },
            ..Default::default()
        }]);
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&target),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&back),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: print },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        list.Close()?;
        queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list)?)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        queue.Signal(&fence, 1)?;
        // (no event: the call returns when the fence is there)
        fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default())?;
        device.GetDeviceRemovedReason()?;
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p))?;
        let all = std::slice::from_raw_parts(p.cast::<u8>(), total as usize);
        let rows = (0..SIDE as usize).flat_map(|y| &all[y * print.Footprint.RowPitch as usize..][..SIDE as usize * bytes]);
        let texels = rows.copied().collect();
        back.Unmap(0, None);
        Ok(texels)
    }
}

/// The table of plan row A9k.
#[test]
#[ignore = "runs on the machine's card: by hand, `target_rounding -- --ignored --nocapture`"]
fn target_rounding_of_a_raw_colour_and_of_the_half_form() {
    let host = Host::new().expect("a device");
    let vs = compiled("vs", "vs_6_0", 0);
    let [raw, form, cut] = [0, 1, 2].map(|half| compiled("ps", "ps_6_0", half));
    // (the format, bytes of a texel, shift and bits of each channel)
    let formats: [(&str, DXGI_FORMAT, usize, &[(u32, u32)]); 9] = [
        ("RGBA32F", DXGI_FORMAT_R32G32B32A32_FLOAT, 16, &[(0, 32), (32, 32), (64, 32), (96, 32)]),
        ("RGBA16F", DXGI_FORMAT_R16G16B16A16_FLOAT, 8, &[(0, 16), (16, 16), (32, 16), (48, 16)]),
        ("RG16F", DXGI_FORMAT_R16G16_FLOAT, 4, &[(0, 16), (16, 16)]),
        ("RG11B10F", DXGI_FORMAT_R11G11B10_FLOAT, 4, &[(0, 11), (11, 11), (22, 10)]),
        ("RGB10A2", DXGI_FORMAT_R10G10B10A2_UNORM, 4, &[(0, 10), (10, 10), (20, 10), (30, 2)]),
        ("RGBA8", DXGI_FORMAT_R8G8B8A8_UNORM, 4, &[(0, 8), (8, 8), (16, 8), (24, 8)]),
        ("RGBA8 sRGB", DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 4, &[(0, 8), (8, 8), (16, 8), (24, 8)]),
        ("RG8", DXGI_FORMAT_R8G8_UNORM, 2, &[(0, 8), (8, 8)]),
        ("R16", DXGI_FORMAT_R16_UNORM, 2, &[(0, 16)]),
    ];
    let n = SIDE * SIDE;
    for (name, format, bytes, channels) in formats {
        let [a, b] = [&raw, &form].map(|ps| drawn(&host, &vs, ps, format, bytes, None).expect(name));
        let texel = |all: &[u8], i: u32| {
            let mut x = [0u8; 16];
            x[..bytes].copy_from_slice(&all[i as usize * bytes..][..bytes]);
            u128::from_le_bytes(x)
        };
        for (c, &(shift, bits)) in channels.iter().enumerate() {
            let kept = |all: &[u8], i: u32| (texel(all, i) >> shift) as u32 & (u32::MAX >> (32 - bits));
            let (mut differ, mut most, mut first, mut zero, mut near) = (0, 0, None, 0, 0);
            for i in 0..n {
                let (x, y) = (kept(&a, i), kept(&b, i));
                if name == "RGBA32F" {
                    assert_eq!(x, value(i, c).to_bits(), "pixel {i} channel {c}: not the value worked out");
                }
                if bits == 16 && name != "R16" {
                    assert_eq!(y, half_of(value(i, c), false), "pixel {i} channel {c} of {name}: the form is not kept as it is");
                    zero += u32::from(x == half_of(value(i, c), false));
                    near += u32::from(x == half_of(value(i, c), true));
                }
                if x != y {
                    differ += 1;
                    most = most.max(x.abs_diff(y));
                    first.get_or_insert((i, value(i, c), x, y));
                }
            }
            let halves = if bits == 16 && name != "R16" { format!("; raw is toward zero in {zero}, nearest in {near}") } else { String::new() };
            println!("{name:10} {}: {differ} of {n} differ, by at most {most}{halves}; first {first:x?}", ["x", "y", "z", "w"][c]);
        }
        // Blended, and the cut in place of the form.
        let blends = [("opaque", None), ("added", Some((D3D12_BLEND_ONE, D3D12_BLEND_ONE))), ("factors", Some((D3D12_BLEND_BLEND_FACTOR, D3D12_BLEND_INV_BLEND_FACTOR)))];
        for (how, blend) in blends {
            let [a, b, k] = [&raw, &form, &cut].map(|ps| drawn(&host, &vs, ps, format, bytes, blend).expect(name));
            for (c, &(shift, bits)) in channels.iter().enumerate() {
                let kept = |all: &[u8], i: u32| (texel(all, i) >> shift) as u32 & (u32::MAX >> (32 - bits));
                let against = |other: &[u8]| {
                    let apart = (0..n).map(|i| kept(other, i).abs_diff(kept(&b, i)));
                    (apart.clone().filter(|&d| d > 0).count(), apart.max().unwrap_or(0))
                };
                let (raw, cut) = (against(&a), against(&k));
                println!("{name:10} {} {how}: from the form, raw {} of {n} (at most {}), cut {} of {n} (at most {})", ["x", "y", "z", "w"][c], raw.0, raw.1, cut.0, cut.1);
                if bits <= 10 && name != "RG11B10F" {
                    assert_eq!(cut.0, 0, "{name} {how} channel {c}: the cut is not kept as the form is");
                }
            }
        }
    }
}

#[test]
fn a_half_is_rounded_as_asked() {
    for (v, zero, nearest) in [
        (1.0f32, 0x3c00, 0x3c00),
        (f32::from_bits(0x3f80_1fff), 0x3c00, 0x3c01),
        (f32::from_bits(0x3f80_1000), 0x3c00, 0x3c00),
        (f32::from_bits(0x3f80_3000), 0x3c01, 0x3c02),
        (65504.0, 0x7bff, 0x7bff),
        (1e6, 0x7bff, 0x7c00),
        (2f32.powi(-14), 0x0400, 0x0400),
        (2f32.powi(-24), 1, 1),
        (2f32.powi(-25), 0, 0),
        (1.5 * 2f32.powi(-24), 1, 2),
    ] {
        assert_eq!((half_of(v, false), half_of(v, true)), (zero, nearest), "{v:e}");
    }
}
