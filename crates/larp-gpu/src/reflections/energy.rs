//! Title reflection brightness for Ray Reconstruction's own samples (`LARP_REFLECTION_QUALITY`,
//! `crate::reflections`): Darner's pass (GPL-3.0, (c) its authors, github.com/tyr0nsur/Darner, mirror of
//! 2026-12-15 c179e25, `darner-gpu/src/dlss/rr/energy.rs`), its shader word for word.
//!
//! In their words: the title's opaque reflection chain compresses samples with `x / (1 + s * Y(x))`, averages
//! them, and expands the mean. That is the weighted mean `sum(w * x) / sum(w)` with `w(x) = 1 / (1 + s * Y(x))`:
//! a bright sample counts less. With the title's filters off the opaque resolve stores each pixel's raw sample,
//! and Ray Reconstruction would converge to the plain mean, about twice as bright on floors that reflect a
//! bright exterior. This pass runs right after the resolve `4031c6c05fa7ec48` and scales each pixel's own
//! sample by `(w1(x) / mean_G(w1)) * (w2(A) / mean_W(w2(A)))`: `G` a few near pixels of the same surface, `A`
//! their weighted mean, `W` the 9x9 pixels around. A pixel whose ray was not traced is 0, and a traced one is
//! divided by the rate of its layer.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT};

use super::SWITCH;
use crate::host::HostList;
use crate::object::This;

pub(super) const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=9, b0), DescriptorTable(SRV(t0, numDescriptors=6), UAV(u0))"
cbuffer Set : register(b0) {
    uint flags;
    float cpu_in_scale;
    float cpu_out_scale;
    float cpu_s1_const;
    float cpu_s2_const;
    float cpu_spatial_taps;
    uint win_radius;
    float max_rough_diff;
    float inv_rate;
};
Texture2D<float4> samples : register(t0);
Texture2D<uint> rays : register(t1);
Texture2D<float4> material : register(t2);
Texture2D<float4> exposure : register(t3);
ByteAddressBuffer scales_buf : register(t4);
ByteAddressBuffer frame_buf : register(t5);
RWTexture2D<uint> lit : register(u0);

static const float3 LUMA = float3(0.2125, 0.7154, 0.0721);

groupshared float2 tile_yr[1024];
groupshared uint tile_n[1024];
groupshared float w2_tile[576];
groupshared float w1m_tile[256];
groupshared uint tile_has_traced;

uint hash_u32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float3 decode_normal(uint p) {
    float2 o = float2(p & 0xfffu, (p >> 12) & 0xfffu) * (2.0 / 4095.0) - 1.0;
    float z = 1.0 - abs(o.x) - abs(o.y);
    float t = saturate(-z);
    o.x += (o.x >= 0.0) ? -t : t;
    o.y += (o.y >= 0.0) ? -t : t;
    return normalize(float3(o.x, o.y, z));
}

// Pack unit normal as 3x10-bit signed [-511..511] in one uint so inner loops compare via integer dot.
uint pack_n10(float3 n) {
    int3 q = int3(round(clamp(n, -1.0, 1.0) * 511.0));
    return (uint(q.x) & 1023u) | ((uint(q.y) & 1023u) << 10) | ((uint(q.z) & 1023u) << 20);
}

int3 unpack_n10(uint p) {
    return int3(int(p << 22) >> 22, int(p << 12) >> 22, int(p << 2) >> 22);
}

// 0.9 * 511 * 511 = 235008.9
static const int NORMAL_DOT_MIN = 235009;

// R9G9B9E5.
uint packed(float3 colour) {
    colour = clamp(colour, 0.0, 65408.0);
    float top = max(colour.r, max(colour.g, colour.b));
    int exponent = max(-16, int(floor(log2(max(top, 1e-30))))) + 16;
    float unit = exp2(float(exponent) - 24.0);
    if (floor(top / unit + 0.5) >= 512.0) {
        exponent += 1;
        unit *= 2.0;
    }
    uint3 mantissa = uint3(floor(colour / unit + 0.5));
    return mantissa.r | (mantissa.g << 9) | (mantissa.b << 18) | (uint(exponent) << 27);
}

[RootSignature(RS)]
[numthreads(16, 16, 1)]
void weight_norm(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    uint width, height;
    lit.GetDimensions(width, height);
    uint rays_w, rays_h;
    rays.GetDimensions(rays_w, rays_h);
    bool half_rays = (rays_w != width || rays_h != height);
    int2 dims = int2(width, height);
    int2 base = int2(gid.xy) * 16 - 8;

    float in_scale = (flags & 1u) != 0u ? asfloat(scales_buf.Load(0u)) : cpu_in_scale;
    float out_scale = (flags & 1u) != 0u ? asfloat(scales_buf.Load(4u)) : cpu_out_scale;
    float s1_const = (flags & 2u) != 0u ? asfloat(frame_buf.Load(0x190u)) : cpu_s1_const;
    float s2_const = (flags & 2u) != 0u ? asfloat(frame_buf.Load(0x90u)) : cpu_s2_const;
    float spatial_taps = (flags & 2u) != 0u ? asfloat(frame_buf.Load(0x74u)) : cpu_spatial_taps;

    float exp_v = exposure[uint2(0, 0)].r;
    bool valid_params = isfinite(exp_v) && exp_v > 0.0
        && isfinite(in_scale) && in_scale > 0.0
        && isfinite(out_scale) && out_scale > 0.0
        && isfinite(s1_const) && s1_const >= 0.0
        && isfinite(s2_const) && s2_const > 0.0;
    float s1 = valid_params ? max(s1_const * in_scale * exp_v, 0.0) : 0.0;
    float s2 = valid_params ? max(s2_const * in_scale * exp_v, 0.0) : 0.0;
    float out_mul = valid_params ? (in_scale * out_scale) : 1.0;
    uint group_size = (isfinite(spatial_taps) && spatial_taps >= 1.0)
        ? (1u + min(uint(round(spatial_taps)), 24u))
        : 3u;

    uint tid = gtid.y * 16u + gtid.x;
    if (tid == 0u) {
        tile_has_traced = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 1: load 32x32 halo of (luma, roughness) and pre-decoded 10-bit unit normal into group
    // memory. Shifting by (8, 8) mod 32 makes (ox=0, oy=0) land on this thread's own output pixel
    // `dtid.xy`, keeping `own_word` and `own_rgb` in registers for Step 3.
    uint own_word = 0xffffffffu;
    float3 own_rgb = 0.0;
    [unroll]
    for (uint oy = 0; oy < 32; oy += 16) {
        [unroll]
        for (uint ox = 0; ox < 32; ox += 16) {
            uint lx = (gtid.x + 8u + ox) & 31u;
            uint ly = (gtid.y + 8u + oy) & 31u;
            int2 coord = base + int2(lx, ly);
            bool inside = coord.x >= 0 && coord.y >= 0 && coord.x < dims.x && coord.y < dims.y;
            float2 yr = float2(0.0, -1.0);
            uint npack = 0u;
            if (inside) {
                uint word = rays[half_rays ? (uint2(coord) >> 1) : uint2(coord)];
                if (ox == 0u && oy == 0u) {
                    own_word = word;
                }
                if (word != 0xffffffffu && (word & 0x20000000u) == 0u) {
                    float3 c = samples[uint2(coord)].rgb;
                    c = isfinite(c) ? max(c, 0.0) : 0.0;
                    if (ox == 0u && oy == 0u) {
                        own_rgb = c;
                        tile_has_traced = 1u;
                    }
                    float4 mat = material[uint2(coord)];
                    uint3 b = uint3(saturate(mat.rgb) * 255.0 + 0.5);
                    yr = float2(dot(c, LUMA), mat.a);
                    npack = pack_n10(decode_normal(b.r | (b.g << 8) | (b.b << 16)));
                }
            }
            tile_yr[ly * 32u + lx] = yr;
            tile_n[ly * 32u + lx] = npack;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Early out when the 16x16 output tile has no traced reflection pixels (sky/matte tiles).
    if (tile_has_traced == 0u) {
        if (dtid.x < width && dtid.y < height && own_word != 0xffffffffu && (own_word & 0x20000000u) != 0u) {
            lit[dtid.xy] = 0u;
        }
        return;
    }

    // Step 2: compute w2(A) for the 24x24 inner region and mean_G(w1) for the 16x16 output tile.
    for (uint idx = tid; idx < 576u; idx += 256u) {
        uint wy = idx / 24u;
        uint wx = idx - wy * 24u;
        uint lx = wx + 4u;
        uint ly = wy + 4u;
        float2 yr0 = tile_yr[ly * 32u + lx];
        if (yr0.y < 0.0) {
            w2_tile[wy * 24u + wx] = -1.0;
            continue;
        }
        float y0 = yr0.x;
        float r0 = yr0.y;
        int3 n0 = unpack_n10(tile_n[ly * 32u + lx]);
        float w1_0 = 1.0 / (1.0 + s1 * y0);
        float sum_wy = w1_0 * y0;
        float sum_w1 = w1_0;
        uint cnt = 1u;

        int2 gpos = base + int2(lx, ly);
        uint h0 = hash_u32(uint(gpos.x) * 1973u ^ uint(gpos.y) * 9277u ^ 17u);
        uint start = h0 % 81u;
        uint stride = 11u + 3u * ((h0 >> 8) & 15u);

        for (uint step = 0u; step < 81u && cnt < group_size; ++step) {
            uint k = (start + step * stride) % 81u;
            if (k == 40u)
                continue;
            int dy = int(k / 9u) - 4;
            int dx = int(k % 9u) - 4;
            uint nx = uint(int(lx) + dx);
            uint ny = uint(int(ly) + dy);
            float2 yrn = tile_yr[ny * 32u + nx];
            if (yrn.y < 0.0 || abs(yrn.y - r0) > max_rough_diff)
                continue;
            if (dot(unpack_n10(tile_n[ny * 32u + nx]), n0) < NORMAL_DOT_MIN)
                continue;
            float w1n = 1.0 / (1.0 + s1 * yrn.x);
            sum_wy += w1n * yrn.x;
            sum_w1 += w1n;
            cnt += 1u;
        }
        float a = sum_wy / sum_w1;
        w2_tile[wy * 24u + wx] = 1.0 / (1.0 + s2 * a);
        if (wx >= 4u && wx < 20u && wy >= 4u && wy < 20u) {
            w1m_tile[(wy - 4u) * 16u + (wx - 4u)] = sum_w1 / float(cnt);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 3: average w2 over the matching window and scale this pixel's own sample.
    // Under fixed-rate sparse sub-sampling, untraced pixels (bit 29) write raw zero with no
    // neighbour copying, and traced pixels scale by `inv_rate = 4 / count` for unbiased energy.
    if (dtid.x >= width || dtid.y >= height)
        return;
    uint lx = gtid.x + 8u;
    uint ly = gtid.y + 8u;
    uint wx = gtid.x + 4u;
    uint wy = gtid.y + 4u;
    float2 yr0 = tile_yr[ly * 32u + lx];
    if (yr0.y < 0.0) {
        if (own_word != 0xffffffffu && (own_word & 0x20000000u) != 0u) {
            lit[dtid.xy] = 0u;
        }
        return;
    }
    // Adaptive tiers pass the 2-bit per-pixel rate tag in `own_word` bits 24..25:
    // - flags bit 2 (`adapt_sub`, codes 5..=6): tag 0..3 -> 16x, 8x, 4x, 2x
    // - flags bit 3 (`adapt_hi`, code 7): tag 0..3 -> 4x, 2x, 4/3x, 1x
    uint tag = (own_word >> 24u) & 3u;
    float rate_scale = (flags & 4u) != 0u
        ? exp2(float(4u - tag))
        : ((flags & 8u) != 0u ? (4.0 / float(tag + 1u)) : inv_rate);
    if (!valid_params) {
        if (rate_scale != 1.0) {
            lit[dtid.xy] = packed(own_rgb * rate_scale);
        }
        return;
    }

    float y0 = yr0.x;
    float r0 = yr0.y;
    int3 n0 = unpack_n10(tile_n[ly * 32u + lx]);
    int wr = int(min(win_radius, 4u));
    float sum_w2 = 0.0;
    float cnt_w2 = 0.0;
    for (int dy = -wr; dy <= wr; ++dy) {
        for (int dx = -wr; dx <= wr; ++dx) {
            float w2n = w2_tile[(uint(int(wy) + dy)) * 24u + (uint(int(wx) + dx))];
            if (w2n <= 0.0)
                continue;
            uint nx = uint(int(lx) + dx);
            uint ny = uint(int(ly) + dy);
            if (abs(tile_yr[ny * 32u + nx].y - r0) > max_rough_diff)
                continue;
            if (dot(unpack_n10(tile_n[ny * 32u + nx]), n0) < NORMAL_DOT_MIN)
                continue;
            sum_w2 += w2n;
            cnt_w2 += 1.0;
        }
    }
    float w1_0 = 1.0 / (1.0 + s1 * y0);
    float w1_m = w1m_tile[gtid.y * 16u + gtid.x];
    float w2_0 = w2_tile[wy * 24u + wx];
    float w2_m = cnt_w2 > 0.0 ? (sum_w2 / cnt_w2) : w2_0;
    float factor = (w1_0 / w1_m) * (w2_0 / w2_m) * out_mul * rate_scale;
    lit[dtid.xy] = packed(own_rgb * factor);
}
"#;

/// Views of a dispatch: samples, ray words, material (normal and roughness), exposure, scales, frame, target.
const RUN: u32 = 7;
const RUNS: u32 = 256;

struct Pass {
    root: ID3D12RootSignature,
    stage: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
}

// SAFETY: immutable, free-threaded D3D12 objects; lists record their uses in the card's order.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

pub(super) fn compiled() -> Result<Vec<u8>, String> {
    crate::host::compile(SOURCE, windows::core::s!("weight_norm"), windows::core::s!("cs_5_1")).map_err(|e| format!("HLSL compile: {e}"))
}

fn make() -> Result<Pass, String> {
    let host = crate::host::host().ok_or("no host device")?;
    let code = compiled()?;
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    // SAFETY: the bytecode outlives both calls; plain creations and queries.
    let made = unsafe {
        (|| -> windows::core::Result<Pass> {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code)?;
            let stage: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })?;
            let views: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: RUN * RUNS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            Ok(Pass {
                root,
                stage,
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
            })
        })()
    };
    made.map_err(|e| e.to_string())
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        make().inspect_err(|why| tracing::warn!("{SWITCH}: the opaque reflections keep their plain samples: the weight pass failed: {why}")).ok()
    })
    .as_ref()
}

/// A range of a host buffer, for a raw view.
pub(crate) struct Slice {
    pub buffer: ID3D12Resource,
    pub offset: u64,
    pub size: u32,
}

/// The title's reflection scales (its scene table's dword 176) and frame constants (1032): on the card, or read.
pub(crate) struct Inputs {
    pub scales: Result<Slice, [f32; 2]>,
    pub frame: Result<Slice, [f32; 3]>,
}

/// The texture of the opaque rays' words, as the last set-up wrote it.
static RAYS: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn note_rays(rays: usize) {
    RAYS.store(rays, Relaxed);
}

fn raw_view(device: &ID3D12Device, slice: Option<&Slice>, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: slice.map_or(0, |s| s.offset / 4),
                NumElements: slice.map_or(1, |s| s.size / 4),
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    match slice {
        Some(s) => crate::byteviews::srv(device, &s.buffer, &desc, 4, at),
        // SAFETY: a null raw buffer view into a slot of a heap of ours.
        None => unsafe { device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at) },
    }
}

/// Runs the pass after the opaque resolve stored to `lit` from `samples`, in place. False: nothing recorded.
pub(crate) fn apply(
    list: &HostList,
    samples: usize,
    material: (usize, Option<D3D12_SHADER_RESOURCE_VIEW_DESC>),
    exposure: (usize, Option<D3D12_SHADER_RESOURCE_VIEW_DESC>),
    lit: usize,
    c: &Inputs,
) -> Result<(), &'static str> {
    let rays = RAYS.load(Relaxed);
    if rays == 0 {
        return Err("no opaque ray set-up was seen");
    }
    if c.scales.as_ref().is_err_and(|s| s.iter().any(|s| !s.is_finite() || *s <= 0.0))
        || c.frame.as_ref().is_err_and(|f| !f[0].is_finite() || !f[1].is_finite() || f[1] <= 0.0)
    {
        return Err("the title's reflection constants are not as expected");
    }
    let [samples, rays, material_at, exposure_at, target] = [samples, rays, material.0, exposure.0, lit].map(|t| t as This);
    let [Some(to), Some(from), Some(words), Some(mat), Some(light)] =
        [target, samples, rays, material_at, exposure_at].map(crate::resource::host_resource)
    else {
        return Err("an image has no host texture");
    };
    // SAFETY: live host resources.
    let [to_desc, from_desc, words_desc, mat_desc] = unsafe { [to.GetDesc(), from.GetDesc(), words.GetDesc(), mat.GetDesc()] };
    let size = |d: &D3D12_RESOURCE_DESC| (d.Width, d.Height);
    let half = (to_desc.Width.div_ceil(2), to_desc.Height.div_ceil(2));
    if !super::word_format(to_desc.Format)
        || from_desc.Format != DXGI_FORMAT_R11G11B10_FLOAT
        || !super::word_format(words_desc.Format)
        || ![size(&to_desc), half].contains(&size(&words_desc))
        || size(&from_desc) != size(&to_desc)
        || size(&mat_desc) != size(&to_desc)
    {
        return Err("an image's size or format is not as expected");
    }
    let (Some(pass), Some(host)) = (pass(), crate::host::host()) else { return Err("the pass was not made") };

    const READ: u32 = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32;
    for this in [samples, rays, material_at, exposure_at] {
        crate::list::uses(list, this, READ);
    }
    crate::list::uses(list, target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32);

    let first = pass.next.fetch_add(1, Relaxed) % RUNS * RUN;
    let cpu = |k: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + ((first + k) * pass.step) as usize };
    let (code, inv_rate) = super::opaque_rate();
    let scales = c.scales.as_ref().err().copied().unwrap_or([1.0; 2]);
    let frame = c.frame.as_ref().err().copied().unwrap_or([0.0, 0.0, 2.0]);
    let flags = u32::from(c.scales.is_ok()) | u32::from(c.frame.is_ok()) << 1 | u32::from(matches!(code, 5 | 6)) << 2 | u32::from(code == 7) << 3;
    let f = f32::to_bits;
    let constants: [u32; 9] = [flags, f(scales[0]), f(scales[1]), f(frame[0]), f(frame[1]), f(frame[2]), 4, f(0.1), f(inv_rate)];
    list.noted(crate::emptylists::WORK);
    let l = &list.list;
    let word = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
    };
    let target_view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    let own = crate::rt::uav_barrier_for(to);
    // SAFETY: an open list; slots of our heap; live resources in the layouts the title's dispatch used them in.
    unsafe {
        host.device.CreateShaderResourceView(from, None, cpu(0));
        host.device.CreateShaderResourceView(words, Some(&word), cpu(1));
        host.device.CreateShaderResourceView(mat, material.1.as_ref().map(std::ptr::from_ref), cpu(2));
        host.device.CreateShaderResourceView(light, exposure.1.as_ref().map(std::ptr::from_ref), cpu(3));
        raw_view(&host.device, c.scales.as_ref().ok(), cpu(4));
        raw_view(&host.device, c.frame.as_ref().ok(), cpu(5));
        host.device.CreateUnorderedAccessView(to, None, Some(&target_view), cpu(6));
        l.ResourceBarrier(std::slice::from_ref(&own));
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.stage);
        l.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(first * pass.step) });
        l.Dispatch((to_desc.Width as u32).div_ceil(16), to_desc.Height.div_ceil(16), 1);
        l.ResourceBarrier(std::slice::from_ref(&own));
    }
    for slice in [c.scales.as_ref().ok(), c.frame.as_ref().ok()].into_iter().flatten() {
        list.keep(&slice.buffer);
    }
    Ok(())
}
