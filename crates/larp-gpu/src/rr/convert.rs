//! Compute pass that converts the title's G-buffer targets into the linear guides
//! expected by DLSS Ray Reconstruction (`NVSDK_NGX_Feature_SuperSamplingDenoising`):
//! - Diffuse albedo (`RGBA16F`, linearized via sRGB SRV when the backing is typeless)
//! - Specular albedo (`RGBA16F`, integrated with `EnvBRDFApprox2` from F0 and N·V)
//! - Normals + packed roughness (`RGBA16F`, `oct24` decoded + normalized, `1 - gloss`)
//! - Optional hit distance (`R16F`, resampled from half-res reflection hit distance; on panes their own,
//!   `LARP_RR_SOURCES=glass`)

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{Map, Normals, Roughness, Specular};
use crate::barriers::{Texture, record_textures, srv_to_uav_around};
use crate::host::HostList;

pub(super) const NOV: f32 = 0.5;
pub(super) const UNWRITTEN: f32 = 0.5;
const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
const HIT_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16_FLOAT;
const REACTIVE_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8_UNORM;
const GROUP: u32 = 8;

/// `LARP_RR_REACTIVE`: whether Ray Reconstruction is given the bias mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reactive {
    On,
    Off,
    /// RT-SHIMMER-2 (diagnostic): [`REACTIVE_SPELL`] presents with the mask, then as many without.
    Alternate,
}

/// Presents of each half of `LARP_RR_REACTIVE=alternate`.
const REACTIVE_SPELL: u64 = 128;

/// `0`, `off` and `false` are off, `alternate` takes turns, anything else (unset included) is on.
fn parse_reactive(value: Option<&str>) -> Reactive {
    match value.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("alternate") => Reactive::Alternate,
        Some(v) if ["0", "off", "false"].iter().any(|w| v.eq_ignore_ascii_case(w)) => Reactive::Off,
        _ => Reactive::On,
    }
}

/// Whether the mask is given at `present`.
fn reactive_at(mode: Reactive, present: u64) -> bool {
    match mode {
        Reactive::On => true,
        Reactive::Off => false,
        Reactive::Alternate => (present / REACTIVE_SPELL).is_multiple_of(2),
    }
}

/// Whether this frame's Ray Reconstruction is given the bias mask (each turn of `alternate` is
/// logged).
pub(super) fn reactive_enabled() -> bool {
    static MODE: OnceLock<Reactive> = OnceLock::new();
    let mode = *MODE.get_or_init(|| {
        let value = std::env::var("LARP_RR_REACTIVE").or_else(|_| std::env::var("DARNER_RR_REACTIVE")).ok();
        parse_reactive(value.as_deref())
    });
    if mode != Reactive::Alternate {
        return reactive_at(mode, 0);
    }
    static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let present = crate::queue::presented();
    let on = reactive_at(mode, present);
    if LAST.swap(1 + u8::from(on), std::sync::atomic::Ordering::Relaxed) != 1 + u8::from(on) {
        let what = if on { "the bias mask" } else { "no bias mask" };
        tracing::info!("LARP_RR_REACTIVE=alternate: from present {present} Ray Reconstruction is given {what}");
    }
    on
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kinds {
    pub oct24: bool,
    pub rough_channel: u32,
    pub gloss: bool,
    pub specular: u32,
    /// `LARP_RR_HIT_FAR`: a ray that met nothing is far, not at 0.
    pub far: bool,
}

impl Kinds {
    pub(super) fn of(map: &Map) -> Kinds {
        Kinds {
            oct24: map.normals_kind == Normals::Oct24,
            rough_channel: if map.roughness == Roughness::Packed { 3 } else { 0 },
            gloss: matches!(map.roughness, Roughness::Gloss(_)),
            specular: match map.specular_kind {
                Specular::Albedo => 0,
                Specular::F0 => 1,
                Specular::F0Squared => 2,
            },
            far: super::sources::far(),
        }
    }

    fn defines(&self) -> String {
        format!(
            "#define OCT24 {}\n#define ROUGH_CHANNEL {}\n#define GLOSS {}\n#define SPECULAR {}\n#define UNWRITTEN {:?}\n#define FAR {}\n",
            u32::from(self.oct24),
            self.rough_channel,
            u32::from(self.gloss),
            self.specular,
            UNWRITTEN,
            u32::from(self.far)
        )
    }
}

const SOURCE: &str = r#"
#if FAR
#define RS "RootConstants(num32BitConstants=16, b0), DescriptorTable(SRV(t0, numDescriptors=8), UAV(u0, numDescriptors=5), SRV(t8))"
#else
#define RS "RootConstants(num32BitConstants=16, b0), DescriptorTable(SRV(t0, numDescriptors=8), UAV(u0, numDescriptors=5))"
#endif
cbuffer Constants : register(b0) {
    uint width;
    uint height;
    float nov;
    uint camera;
    float3 right;
    float scale_x;
    float3 up;
    float scale_y;
    float3 back;
    uint flags;
};
Texture2D<float4> albedo_in : register(t0);
Texture2D<float4> normals_in : register(t1);
Texture2D<float4> rough_in : register(t2);
Texture2D<float4> specular_in : register(t3);
Texture2D<float> hit_in : register(t4);
Texture2D<float4> color_in : register(t5);
Texture2D<float> glass_in : register(t6);
Texture2D<uint> glass_rays_in : register(t7);
RWTexture2D<float4> albedo_out : register(u0);
RWTexture2D<float4> specular_out : register(u1);
RWTexture2D<float4> normals_out : register(u2);
RWTexture2D<float> hit_out : register(u3);
RWTexture2D<unorm float> reactive_out : register(u4);
#if FAR
Texture2D<uint> rays_in : register(t8);
static const float FAR_AWAY = 65504.0;
// LARP_RR_HIT_FAR: whether the trace sent the ray of this word, by its own test: bit 31 and not bit 29.
bool was_sent(uint word) {
    return (word >> 29 & 5u) == 4u;
}
#endif

float3 oct24(float3 gba) {
    uint3 b = (uint3)round(saturate(gba) * 255.0);
    uint p = b.x | (b.y << 8) | (b.z << 16);
    float2 e = float2((float)(p & 0xfff), (float)((p >> 12) & 0xfff)) / 2047.5 - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.x -= n.x >= 0.0 ? t : -t;
    n.y -= n.y >= 0.0 ? t : -t;
    return n;
}

float3 EnvBRDFApprox2(float3 SpecularColor, float alpha, float NoV) {
    NoV = abs(NoV);
    float4 X;
    X.x = 1.f;
    X.y = NoV;
    X.z = NoV * NoV;
    X.w = NoV * X.z;
    float4 Y;
    Y.x = 1.f;
    Y.y = alpha;
    Y.z = alpha * alpha;
    Y.w = alpha * Y.z;
    float2x2 M1 = float2x2(0.99044f, -1.28514f, 1.29678f, -0.755907f);
    float3x3 M2 = float3x3(1.f, 2.92338f, 59.4188f, 20.3225f, -27.0302f, 222.592f, 121.563f, 626.13f, 316.627f);
    float2x2 M3 = float2x2(0.0365463f, 3.32707f, 9.0632f, -9.04756f);
    float3x3 M4 = float3x3(1.f, 3.59685f, -1.36772f, 9.04401f, -16.3174f, 9.22949f, 5.56589f, 19.7886f, -20.2123f);
    float bias = dot(mul(M1, X.xy), Y.xy) * rcp(dot(mul(M2, X.xyw), Y.xyw));
    float scale = dot(mul(M3, X.xy), Y.xy) * rcp(dot(mul(M4, X.xzw), Y.xyw));
    bias *= saturate(SpecularColor.g * 50);
    return mad(SpecularColor, max(0, scale), max(0, bias));
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) {
        return;
    }
    float hit_distance = 0.0;
    if ((flags & 1u) != 0u) {
        uint2 hit_size;
        hit_in.GetDimensions(hit_size.x, hit_size.y);
        hit_distance = hit_in[min(id.xy * hit_size / uint2(width, height), hit_size - 1)];
        // LARP_RR_SOURCES: the trace writes -1 where it traced no ray; 0, as without a hit distance.
        // (chosen, not tested with `!(x > 0.0)`: the compiler makes that `x <= 0.0`, which lets a NaN through)
        if ((flags & 4u) != 0u) {
            hit_distance = hit_distance > 0.0 ? hit_distance : 0.0;
#if FAR
            if (hit_distance == 0.0 && (flags & 16u) != 0u && was_sent(rays_in[min(id.xy * hit_size / uint2(width, height), hit_size - 1)])) {
                hit_distance = FAR_AWAY;
            }
#endif
        }
    }
#if FAR
    bool pane = false;
#endif
    // LARP_RR_SOURCES=glass: a pane's own distance where the pixel holds one, 0 where its ray met nothing
    // or none was sent, never that of the surface behind it.
    if ((flags & 8u) != 0u) {
        uint2 glass_size;
        glass_rays_in.GetDimensions(glass_size.x, glass_size.y);
        uint2 at = min(id.xy * glass_size / uint2(width, height), glass_size - 1);
        if (glass_rays_in[at] != 0xffffffffu) {
            float through = glass_in[at];
            hit_distance = through > 0.0 ? through : 0.0;
#if FAR
            pane = true;
            if (hit_distance == 0.0 && was_sent(glass_rays_in[at])) {
                hit_distance = FAR_AWAY;
            }
#endif
        }
    }
    hit_out[id.xy] = hit_distance;
    if ((flags & 2u) != 0u) {
        float3 c = color_in[id.xy].rgb;
        float3 safe = all(isfinite(c)) ? max(c, 0.0) : float3(0.0, 0.0, 0.0);
        float luma = dot(safe, float3(0.2126, 0.7152, 0.0722));
        reactive_out[id.xy] = saturate((luma - 4.0) / 12.0) * 0.85;
    }
    float4 normal_texel = normals_in[id.xy];
    float3 albedo = albedo_in[id.xy].rgb;
    float3 specular = specular_in[id.xy].rgb;
    if (!any(normal_texel.rgb) && !any(albedo) && !any(specular)) {
#if FAR
        if (!pane && (flags & 9u) != 0u) {
            hit_out[id.xy] = FAR_AWAY;
        }
#endif
        albedo_out[id.xy] = float4(UNWRITTEN, UNWRITTEN, UNWRITTEN, 1.0);
        specular_out[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        normals_out[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
#if OCT24
    float3 n = oct24(normal_texel.gba);
#else
    float3 n = normal_texel.rgb;
#endif
    float length_squared = dot(n, n);
    n = length_squared > 1e-12 ? n * rsqrt(length_squared) : float3(0.0, 0.0, 1.0);
    float roughness = saturate(rough_in[id.xy][ROUGH_CHANNEL]);
#if GLOSS
    roughness = 1.0 - roughness;
#endif
#if SPECULAR == 2
    float3 x2 = specular * specular;
    specular = x2 * (2.0 - x2);
#endif
    float n_dot_v = nov;
    if (camera != 0) {
        float2 ndc = float2(((float)id.x + 0.5) / width * 2.0 - 1.0, 1.0 - ((float)id.y + 0.5) / height * 2.0);
        float3 ray = normalize(ndc.x / scale_x * right + ndc.y / scale_y * up - back);
        n_dot_v = saturate(dot(n, -ray));
    }
#if SPECULAR != 0
    specular = EnvBRDFApprox2(specular, roughness * roughness, n_dot_v);
#endif
    albedo_out[id.xy] = float4(albedo, 1.0);
    specular_out[id.xy] = float4(specular, 1.0);
    normals_out[id.xy] = float4(n, roughness);
}
"#;

pub(super) struct Made {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

unsafe impl Send for Made {}
unsafe impl Sync for Made {}

/// LARP_RR_LEAN: [`SOURCE`] without the writes of a hit distance nobody is given and, where the
/// roughness is in the normals' texture (`one_texture`), without its second fetch. Made from the
/// pass's own source, which stays as it is.
pub(super) fn lean_source(one_texture: bool) -> String {
    const HIT: &str = "    hit_out[id.xy] = hit_distance;\n";
    const ROUGH: &str = "saturate(rough_in[id.xy][ROUGH_CHANNEL])";
    let source = SOURCE.replace("\r\n", "\n");
    let source = source.replacen(HIT, "    if ((flags & 9u) != 0u) {\n        hit_out[id.xy] = hit_distance;\n    }\n", 1);
    if one_texture { source.replacen(ROUGH, "saturate(normal_texel[ROUGH_CHANNEL])", 1) } else { source }
}

impl Made {
    pub(super) fn new(device: &ID3D12Device, kinds: Kinds) -> Result<Made, String> {
        Self::of(device, kinds, SOURCE)
    }

    pub(super) fn of(device: &ID3D12Device, kinds: Kinds, source: &str) -> Result<Made, String> {
        let source = format!("{}{source}", kinds.defines());
        let code = crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .map_err(|e| format!("HLSL compile: {e}"))?;
        // SAFETY: valid compiled DXBC blob containing `[RootSignature(RS)]`.
        unsafe {
            let root: ID3D12RootSignature = device
                .CreateRootSignature(0, &code)
                .map_err(|e| format!("CreateRootSignature: {e}"))?;
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
                .map_err(|e| format!("CreateComputePipelineState: {e}"))?;
            Ok(Made { root, pso })
        }
    }
}

fn made(device: &ID3D12Device, kinds: Kinds) -> Result<&'static Made, String> {
    static MADE: OnceLock<Result<(Kinds, Made), String>> = OnceLock::new();
    let entry = MADE.get_or_init(|| {
        let res = Made::new(device, kinds).map(|m| (kinds, m));
        let reactive_mask = reactive_enabled();
        match &res {
            Ok(_) => tracing::info!(?kinds, reactive_mask, "Ray Reconstruction: G-buffer conversion pass ready"),
            Err(why) => tracing::warn!(reactive_mask, "Ray Reconstruction: conversion pass failed: {why}"),
        }
        res
    });
    match entry {
        Ok((k, m)) if *k == kinds => Ok(m),
        Ok((k, _)) => Err(format!("compiled for {k:?}, asked for {kinds:?}")),
        Err(why) => Err(why.clone()),
    }
}

/// LARP_RR_LEAN: the lean pass, or why there is none (the pass as it was then runs).
fn made_lean(device: &ID3D12Device, kinds: Kinds, one_texture: bool) -> Option<&'static Made> {
    static MADE: OnceLock<Option<(Kinds, bool, Made)>> = OnceLock::new();
    let entry = MADE.get_or_init(|| match Made::of(device, kinds, &lean_source(one_texture)) {
        Ok(made) => {
            tracing::info!(?kinds, one_texture, "LARP_RR_LEAN: the lean conversion pass is ready");
            Some((kinds, one_texture, made))
        }
        Err(why) => {
            tracing::warn!("LARP_RR_LEAN: NOTHING CHANGED on the card: {why}");
            None
        }
    });
    entry.as_ref().filter(|(k, one, _)| *k == kinds && *one == one_texture).map(|(_, _, made)| made)
}

/// LARP_RR_LEAN: descriptor heaps whose lists have run.
static HEAPS: Mutex<Vec<ID3D12DescriptorHeap>> = Mutex::new(Vec::new());

/// A heap of [`HEAPS`] a host list holds until it has run.
struct Lent(Option<ID3D12DescriptorHeap>);

impl Drop for Lent {
    fn drop(&mut self) {
        let mut heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        if heaps.len() < 8 {
            heaps.extend(self.0.take());
        }
    }
}

pub(super) struct Input<'a> {
    pub texture: &'a ID3D12Resource,
    pub view_format: u32,
}

/// Whether the first channel of a texture of `format` is a 16- or 32-bit float: RGBA32F, RGB32F, RGBA16F, RG32F,
/// RG16F, R32F, R16F. The pass reads that channel of the hit distance and no other.
pub(super) fn first_is_float(format: u32) -> bool {
    matches!(format, 2 | 6 | 10 | 16 | 34 | 41 | 54)
}

/// Whether a texture of `format` is one of 32-bit words: R32_UINT, or its typeless form.
pub(super) fn is_word(format: u32) -> bool {
    matches!(format, 39 | 42)
}

pub(super) fn view_format(input: &Input<'_>) -> DXGI_FORMAT {
    // SAFETY: live D3D12 resource.
    let own = unsafe { input.texture.GetDesc() }.Format;
    if super::typeless(own.0 as u32) { DXGI_FORMAT(input.view_format as i32) } else { own }
}

struct Targets {
    size: [u32; 2],
    textures: [ID3D12Resource; 5],
}

unsafe impl Send for Targets {}
static TARGETS: Mutex<Option<Targets>> = Mutex::new(None);

pub(super) fn create_texture(device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> windows::core::Result<ID3D12Resource> {
    let mut texture: Option<ID3D12Resource> = None;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    // SAFETY: committed texture created in `D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE` (`LAYOUT_SHADER_RESOURCE`).
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(size[0]),
                Height: size[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
            None,
            &mut texture,
        )?;
    }
    texture
        .inspect(|t| crate::hostmem::committed(crate::hostmem::Pool::Display, &heap, t))
        .ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))
}

pub(super) fn targets(device: &ID3D12Device, size: [u32; 2]) -> Result<[ID3D12Resource; 5], String> {
    let mut guard = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = guard.as_ref() && t.size == size {
        return Ok(t.textures.clone());
    }
    let made = (|| -> windows::core::Result<[ID3D12Resource; 5]> {
        Ok([
            create_texture(device, size, FORMAT)?,
            create_texture(device, size, FORMAT)?,
            create_texture(device, size, FORMAT)?,
            create_texture(device, size, HIT_FORMAT)?,
            create_texture(device, size, REACTIVE_FORMAT)?,
        ])
    })()
    .map_err(|e| format!("failed creating {}x{} RR guide textures: {e}", size[0], size[1]))?;
    tracing::info!(?size, reactive_mask = reactive_enabled(), "Ray Reconstruction: created 3x RGBA16F + R16F + R8_UNORM guide textures");
    *guard = Some(Targets { size, textures: made.clone() });
    Ok(made)
}

/// A shader-visible heap for the views of one pass.
pub(super) fn make_heap(device: &ID3D12Device) -> windows::core::Result<ID3D12DescriptorHeap> {
    // SAFETY: plain object creation.
    unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 14,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        })
    }
}

/// Writes the pass's views into `heap`, which no list that is still to run names.
pub(super) fn write_views(
    device: &ID3D12Device,
    heap: &ID3D12DescriptorHeap,
    inputs: &[Input<'_>; 4],
    hit: Option<&ID3D12Resource>,
    glass: Option<&[ID3D12Resource; 2]>,
    color: Option<&ID3D12Resource>,
    rays: Option<&ID3D12Resource>,
    outputs: &[ID3D12Resource; 5],
) {
    let srv = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
    };
    // SAFETY: views of live resources, into a heap of ours with room for the 14.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let start = heap.GetCPUDescriptorHandleForHeapStart();
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + i * step };
        for (i, input) in inputs.iter().enumerate() {
            device.CreateShaderResourceView(input.texture, Some(&srv(view_format(input))), at(i));
        }
        let hit_format = hit.map_or(DXGI_FORMAT_R32_FLOAT, |h| h.GetDesc().Format);
        device.CreateShaderResourceView(hit, Some(&srv(hit_format)), at(4));
        let color_format = color.map_or(FORMAT, |c| c.GetDesc().Format);
        device.CreateShaderResourceView(color, Some(&srv(color_format)), at(5));
        let glass_format = glass.map_or(DXGI_FORMAT_R32_FLOAT, |g| g[0].GetDesc().Format);
        device.CreateShaderResourceView(glass.map(|g| &g[0]), Some(&srv(glass_format)), at(6));
        device.CreateShaderResourceView(glass.map(|g| &g[1]), Some(&srv(DXGI_FORMAT_R32_UINT)), at(7));
        for (i, output) in outputs.iter().enumerate() {
            let format = match i {
                3 => HIT_FORMAT,
                4 => REACTIVE_FORMAT,
                _ => FORMAT,
            };
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
            };
            device.CreateUnorderedAccessView(output, None, Some(&desc), at(8 + i));
        }
        // (behind the outputs: the pass without `LARP_RR_HIT_FAR` has no such view)
        device.CreateShaderResourceView(rays, Some(&srv(DXGI_FORMAT_R32_UINT)), at(13));
    }
}

pub(super) fn constants(render: [u32; 2], view: Option<super::View>, hit: bool, reactive: bool) -> [u32; 16] {
    let camera = view.filter(|v| v.scale[0] > 0.0 && v.scale[1] > 0.0);
    let flags = u32::from(hit) | (u32::from(reactive) << 1);
    let mut words = [render[0], render[1], NOV.to_bits(), u32::from(camera.is_some()), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, flags];
    if let Some(v) = camera {
        for (row, axis) in v.view_to_world.iter().take(3).enumerate() {
            words[4 + row * 4..7 + row * 4].copy_from_slice(&[axis[0], axis[1], axis[2]].map(f32::to_bits));
        }
        (words[7], words[11]) = (v.scale[0].to_bits(), v.scale[1].to_bits());
    }
    words
}

pub(super) fn barriers_for(outputs: &[ID3D12Resource; 5]) -> ([Texture; 5], [Texture; 5]) {
    let pairs: [[Texture; 2]; 5] = std::array::from_fn(|i| srv_to_uav_around(&outputs[i]));
    let to_uav = std::array::from_fn(|i| pairs[i][0]);
    let to_srv = std::array::from_fn(|i| pairs[i][1]);
    (to_uav, to_srv)
}

pub(super) fn record(
    list: &HostList,
    render: [u32; 2],
    kinds: Kinds,
    inputs: &[Input<'_>; 4],
    hit: Option<&ID3D12Resource>,
    glass: Option<&[ID3D12Resource; 2]>,
    color: Option<&ID3D12Resource>,
    rays: Option<&ID3D12Resource>,
    view: Option<super::View>,
) -> Result<[ID3D12Resource; 5], String> {
    let Some(host) = crate::host::host() else {
        return Err("host device unavailable".to_owned());
    };
    let one_texture = inputs[1].texture == inputs[2].texture && inputs[1].view_format == inputs[2].view_format;
    let lean = if super::lean::pass() { made_lean(&host.device, kinds, one_texture) } else { None };
    let made = match lean {
        Some(made) => made,
        None => made(&host.device, kinds)?,
    };
    let outputs = targets(&host.device, render)?;
    let spare = if lean.is_some() { HEAPS.lock().unwrap_or_else(|e| e.into_inner()).pop() } else { None };
    let heap = match spare {
        Some(heap) => heap,
        None => make_heap(&host.device).map_err(|e| format!("failed creating RR guide descriptor heap: {e}"))?,
    };
    write_views(&host.device, &heap, inputs, hit, glass, color, rays, &outputs);
    let mut words = constants(render, view, hit.is_some(), color.is_some());
    words[15] |= u32::from(super::sources::from_rays()) << 2 | u32::from(glass.is_some()) << 3 | u32::from(rays.is_some()) << 4;
    for tex in &outputs {
        list.keep(tex);
    }
    list.keep(&heap);
    if lean.is_some() {
        list.hold(Box::new(Lent(Some(heap.clone()))));
    }

    let (to_uav, to_srv) = barriers_for(&outputs);
    if lean.is_some() {
        let written = written(hit.is_some() || glass.is_some(), color.is_some());
        record_textures(&list.list, &picked(&to_uav, written));
        dispatch(&list.list, made, &heap, &words);
        if written[3] {
            read_hit(list, &outputs[3]);
        }
        record_textures(&list.list, &picked(&to_srv, written));
        return Ok(outputs);
    }
    record_textures(&list.list, &to_uav);
    dispatch(&list.list, made, &heap, &words);
    read_hit(list, &outputs[3]);
    record_textures(&list.list, &to_srv);
    Ok(outputs)
}

/// `LARP_READ_PIXELS=rr-hit:0:0@x,y,w,h`: the hit distance as the evaluation is given it, to lay beside the image
/// the trace wrote in the same recorded frame. (Still in the unordered access layout.)
fn read_hit(list: &HostList, hit: &ID3D12Resource) {
    use crate::readpixels::{RR_HIT, What, image, near, of};
    if near() {
        for (i, item) in of(RR_HIT) {
            if let What::Image { part, .. } = &item.what {
                image(list, i, hit, None, None, *part, false);
            }
        }
    }
}

/// LARP_RR_LEAN: which of the five outputs the lean pass writes; the others stay as they rest.
/// `hit`: a distance is handed over, the opaque surfaces' or the panes' (`LARP_RR_SOURCES=glass`).
pub(super) fn written(hit: bool, reactive: bool) -> [bool; 5] {
    [true, true, true, hit, reactive]
}

pub(super) fn picked(barriers: &[Texture; 5], written: [bool; 5]) -> Vec<Texture> {
    barriers.iter().zip(written).filter(|(_, w)| *w).map(|(b, _)| *b).collect()
}

/// The pass over the render size in `words` ([`constants`]), its views in `heap`.
pub(super) fn dispatch(list: &ID3D12GraphicsCommandList, made: &Made, heap: &ID3D12DescriptorHeap, words: &[u32; 16]) {
    // SAFETY: open command list, private shader-visible heap & compiled root signature/PSO.
    unsafe {
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootSignature(&made.root);
        list.SetPipelineState(&made.pso);
        list.SetComputeRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        list.Dispatch(words[0].div_ceil(GROUP), words[1].div_ceil(GROUP), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The switch's values as before, and the turns of `alternate`.
    #[test]
    fn reactive_switch_values_and_turns() {
        for on in [None, Some(""), Some("1"), Some("on"), Some("true"), Some("x")] {
            assert_eq!(parse_reactive(on), Reactive::On, "{on:?}");
        }
        for off in ["0", " off ", "FALSE"] {
            assert_eq!(parse_reactive(Some(off)), Reactive::Off, "{off}");
        }
        assert_eq!(parse_reactive(Some(" Alternate ")), Reactive::Alternate);
        assert!((0..1000u64).all(|p| reactive_at(Reactive::On, p) && !reactive_at(Reactive::Off, p)));
        for p in 0..4 * REACTIVE_SPELL {
            assert_eq!(reactive_at(Reactive::Alternate, p), (p / REACTIVE_SPELL) % 2 == 0, "present {p}");
        }
    }

    #[test]
    fn convert_hlsl_compiles_for_default_kinds() {
        let map = Map::parse(super::super::BUILT_IN).unwrap();
        let source = format!("{}{SOURCE}", Kinds::of(&map).defines());
        let code = crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("RR convert HLSL must compile under FXC cs_5_1");
        assert!(!code.is_empty());
    }

    /// LARP_RR_LEAN: the lean source differs from the pass's by its two edits and nothing else.
    #[test]
    fn the_lean_source_is_the_pass_with_two_edits() {
        let plain = SOURCE.replace("\r\n", "\n");
        let undo_hit = |s: String| {
            let lean = "    if ((flags & 9u) != 0u) {\n        hit_out[id.xy] = hit_distance;\n    }\n";
            assert_eq!(s.matches(lean).count(), 1);
            s.replace(lean, "    hit_out[id.xy] = hit_distance;\n")
        };
        assert_eq!(undo_hit(lean_source(false)), plain);
        let one = undo_hit(lean_source(true));
        assert_eq!(one.matches("normal_texel[ROUGH_CHANNEL]").count(), 1);
        assert_eq!(one.replace("normal_texel[ROUGH_CHANNEL]", "rough_in[id.xy][ROUGH_CHANNEL]"), plain);
        assert_eq!(written(false, true), [true, true, true, false, true]);
    }

    #[test]
    fn oct24_extracts_x_from_low_12_bits_and_y_from_high_12_bits() {
        assert!(SOURCE.contains("float2((float)(p & 0xfff), (float)((p >> 12) & 0xfff))"));
        let decode = |gba: [u8; 3]| -> [f32; 3] {
            let p = u32::from(gba[0]) | (u32::from(gba[1]) << 8) | (u32::from(gba[2]) << 16);
            let ex = (p & 0xfff) as f32 / 2047.5 - 1.0;
            let ey = ((p >> 12) & 0xfff) as f32 / 2047.5 - 1.0;
            let mut n = [ex, ey, 1.0 - ex.abs() - ey.abs()];
            let t = (-n[2]).clamp(0.0, 1.0);
            n[0] -= if n[0] >= 0.0 { t } else { -t };
            n[1] -= if n[1] >= 0.0 { t } else { -t };
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            [n[0] / len, n[1] / len, n[2] / len]
        };
        let xq = 3071u32; // ~+0.5 in [0, 4095]
        let yq = 1024u32; // ~-0.5 in [0, 4095]
        let p = xq | (yq << 12);
        let gba = [(p & 0xff) as u8, ((p >> 8) & 0xff) as u8, ((p >> 16) & 0xff) as u8];
        let n = decode(gba);
        assert!(n[0] > 0.4 && n[1] < -0.4 && n[2] < 0.1);
    }

    /// The pass itself on the software adapter, over 8 x 4 places of hit distance for 16 x 8 pixels: without panes
    /// the distance is the opaque surface's everywhere; with them it is the pane's where the pane's word says there
    /// is one, 0 where that pane's ray met nothing (-1), and the opaque one elsewhere, whatever the panes' image
    /// still holds there. With `LARP_RR_HIT_FAR` what was 0 is 65504 where the trace sent a ray (its own test of the
    /// word) and where there is no surface, and everything else is as without it; the lean pass gives the same.
    #[test]
    fn a_pane_gets_its_own_distance() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
        use windows::core::Interface;

        const SMALL: [u32; 2] = [8, 4];
        const RENDER: [u32; 2] = [16, 8];
        const NONE: u32 = u32::MAX;
        const PITCH: u32 = 256;
        const SENT: u32 = 0x8012_3456;
        // (no ray of the trace's: ended before it, and left to the probes)
        const ENDED: u32 = 0xA000_0000;
        const LEFT: u32 = 0x4000_0000;
        const FAR: u16 = 0x7bff; // 65504
        // (the opaque surface's distance and word, the pane's, and what must come out as R16F bits: without and with
        // panes, then the same two with LARP_RR_HIT_FAR)
        const CASES: [(f32, u32, f32, u32, [u16; 4]); 10] = [
            (3.0, SENT, 7.0, SENT, [0x4200, 0x4700, 0x4200, 0x4700]),
            (3.0, SENT, 7.0, NONE, [0x4200; 4]),
            (3.0, SENT, -1.0, SENT, [0x4200, 0, 0x4200, FAR]),
            (3.0, SENT, f32::NAN, ENDED, [0x4200, 0, 0x4200, 0]),
            (-1.0, SENT, 7.0, 0, [0, 0x4700, FAR, 0x4700]),
            (-1.0, SENT, 7.0, NONE, [0, 0, FAR, FAR]),
            (-1.0, NONE, 7.0, NONE, [0; 4]),
            (-1.0, LEFT, -1.0, LEFT, [0; 4]),
            (f32::NAN, ENDED, -1.0, SENT, [0, 0, 0, FAR]),
            (f32::NAN, SENT, f32::NAN, SENT, [0, 0, FAR, FAR]),
        ];
        // SAFETY: plain DXGI and D3D12 calls with valid out pointers.
        let made = unsafe {
            (|| -> windows::core::Result<ID3D12Device> {
                let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?.EnumWarpAdapter()?;
                let mut device: Option<ID3D12Device> = None;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device)?;
                Ok(device.expect("a device"))
            })()
        };
        let device = match made {
            Ok(device) => device,
            Err(e) => {
                eprintln!("no device on the software adapter ({e}): not checked here");
                return;
            }
        };
        let buffer = |kind: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
            let mut made = None;
            // SAFETY: plain creation of a buffer.
            unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) }.expect("a buffer");
            made.expect("a buffer")
        };
        let barrier = |resource: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: borrowed for the recording; the resource outlives the list.
                    pResource: unsafe { std::mem::transmute_copy(resource) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        };
        let whole = |resource: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let rows = |resource: &ID3D12Resource, offset: u64, format: DXGI_FORMAT, size: [u32; 2]| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: size[0], Height: size[1], Depth: 1, RowPitch: PITCH },
                },
            },
        };
        let case = |x: u32, y: u32| CASES[(x + y * SMALL[0]) as usize % CASES.len()];
        let kinds = Kinds::of(&Map::parse(super::super::BUILT_IN).unwrap());
        assert!(!kinds.far, "off unless asked for");
        let with_far = Kinds { far: true, ..kinds };
        let of = |kinds, source: &str| Made::of(&device, kinds, source).expect("the pass");
        let passes = [of(kinds, SOURCE), of(kinds, &lean_source(false)), of(with_far, SOURCE), of(with_far, &lean_source(false))];
        // The planted fault: every pixel with a surface counts as one whose ray was sent.
        let wrong = SOURCE.replace("(word >> 29 & 5u) == 4u", "word != 0xffffffffu");
        assert_ne!(wrong, SOURCE);
        let wrong = of(with_far, &wrong);
        let texture = |size, format| create_texture(&device, size, format).expect("a texture");
        // (a G-buffer without a surface, and one with)
        let gbuffers = [texture(RENDER, FORMAT), texture(RENDER, FORMAT)];
        let images = [
            texture(SMALL, DXGI_FORMAT_R32_FLOAT),
            texture(SMALL, DXGI_FORMAT_R32_FLOAT),
            texture(SMALL, DXGI_FORMAT_R32_UINT),
            texture(SMALL, DXGI_FORMAT_R32_UINT),
        ];
        let part = u64::from(PITCH * SMALL[1]);
        let filled = buffer(D3D12_HEAP_TYPE_UPLOAD, 4 * part + u64::from(PITCH * RENDER[1]), D3D12_RESOURCE_STATE_GENERIC_READ);
        let read = buffer(D3D12_HEAP_TYPE_READBACK, u64::from(PITCH * RENDER[1]), D3D12_RESOURCE_STATE_COPY_DEST);
        // SAFETY: the buffer's own mapped bytes, written within its size.
        unsafe {
            let mut at = std::ptr::null_mut();
            filled.Map(0, None, Some(&mut at)).expect("mapped");
            for (image, (x, y)) in (0..4).flat_map(|i| (0..SMALL[0] * SMALL[1]).map(move |k| (i, (k % SMALL[0], k / SMALL[0])))) {
                let (opaque, opaque_word, pane, word, _) = case(x, y);
                let value = [opaque.to_bits(), pane.to_bits(), word, opaque_word][image];
                let byte = image * part as usize + (y * PITCH + x * 4) as usize;
                at.cast::<u8>().add(byte).cast::<u32>().write(value);
            }
            // (one half in every channel of the second G-buffer)
            for byte in (0..PITCH * RENDER[1]).step_by(2) {
                at.cast::<u8>().add(4 * part as usize + byte as usize).cast::<u16>().write(0x3800);
            }
            filled.Unmap(0, None);
        }
        let run = |pass: &Made, panes: bool, far: bool, gbuffer: &ID3D12Resource| -> Vec<u16> {
            let outputs = [FORMAT, FORMAT, FORMAT, HIT_FORMAT, REACTIVE_FORMAT].map(|format| texture(RENDER, format));
            let inputs: [Input<'_>; 4] = std::array::from_fn(|_| Input { texture: gbuffer, view_format: FORMAT.0 as u32 });
            let glass = [images[1].clone(), images[2].clone()];
            let heap = make_heap(&device).expect("a heap");
            write_views(&device, &heap, &inputs, Some(&images[0]), panes.then_some(&glass), None, far.then_some(&images[3]), &outputs);
            let mut words = constants(RENDER, None, true, false);
            words[15] |= 1 << 2 | u32::from(panes) << 3 | u32::from(far) << 4;
            // SAFETY: a list, queue and fence of this test's own; everything named in it outlives the wait.
            unsafe {
                let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("a queue");
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("an allocator");
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).expect("a list");
                let rest = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
                for (i, image) in images.iter().enumerate() {
                    list.ResourceBarrier(&[barrier(image, rest, D3D12_RESOURCE_STATE_COPY_DEST)]);
                    let from = rows(&filled, i as u64 * part, image.GetDesc().Format, SMALL);
                    list.CopyTextureRegion(&whole(image), 0, 0, 0, &from, None);
                    list.ResourceBarrier(&[barrier(image, D3D12_RESOURCE_STATE_COPY_DEST, rest)]);
                }
                list.ResourceBarrier(&[barrier(&gbuffers[1], rest, D3D12_RESOURCE_STATE_COPY_DEST)]);
                list.CopyTextureRegion(&whole(&gbuffers[1]), 0, 0, 0, &rows(&filled, 4 * part, FORMAT, RENDER), None);
                list.ResourceBarrier(&[barrier(&gbuffers[1], D3D12_RESOURCE_STATE_COPY_DEST, rest)]);
                for output in &outputs {
                    list.ResourceBarrier(&[barrier(output, rest, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                }
                list.SetDescriptorHeaps(&[Some(heap.clone())]);
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
                list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
                list.Dispatch(RENDER[0].div_ceil(GROUP), RENDER[1].div_ceil(GROUP), 1);
                list.ResourceBarrier(&[barrier(&outputs[3], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyTextureRegion(&rows(&read, 0, HIT_FORMAT, RENDER), 0, 0, 0, &whole(&outputs[3]), None);
                list.Close().expect("the list closes");
                queue.ExecuteCommandLists(&[Some(list.cast().expect("a list"))]);
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence");
                queue.Signal(&fence, 1).expect("a signal");
                // (no event: returns once the value is reached)
                fence.SetEventOnCompletion(1, Default::default()).expect("the wait");
                assert!(device.GetDeviceRemovedReason().is_ok());
                let mut at = std::ptr::null_mut();
                read.Map(0, None, Some(&mut at)).expect("mapped");
                let got = (0..RENDER[0] * RENDER[1])
                    .map(|k| at.cast::<u8>().add((k / RENDER[0] * PITCH + k % RENDER[0] * 2) as usize).cast::<u16>().read())
                    .collect();
                read.Unmap(0, None);
                got
            }
        };
        let want = |panes: bool, far: bool, surface: bool| -> Vec<u16> {
            (0..RENDER[0] * RENDER[1])
                .map(|k| {
                    let (_, _, _, word, out) = case(k % RENDER[0] / 2, k / RENDER[0] / 2);
                    let sky = far && !surface && !(panes && word != NONE);
                    if sky { FAR } else { out[usize::from(panes) + 2 * usize::from(far)] }
                })
                .collect()
        };
        for (panes, surface) in [(false, false), (false, true), (true, false), (true, true)] {
            let gbuffer = &gbuffers[usize::from(surface)];
            for (k, pass) in passes.iter().enumerate() {
                let far = k >= 2;
                assert_eq!(run(pass, panes, far, gbuffer), want(panes, far, surface), "pass {k}, panes {panes}, surface {surface}");
            }
            // Without the rays' words only the sky is told apart.
            let blind = run(&passes[2], false, false, gbuffer);
            assert_eq!(blind, if surface { want(false, false, true) } else { vec![FAR; blind.len()] });
            if surface {
                assert_ne!(run(&wrong, panes, true, gbuffer), want(panes, true, surface), "the comparison sees the planted fault");
            }
        }
    }
}
