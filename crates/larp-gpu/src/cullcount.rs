//! `LARP_MESH_PREPASS_CULL=count` (VFRCP-MESH-PREPASS-1): how many triangles of the draws that
//! run as a mesh prepass (`LARP_MESH_PREPASS`) could never reach a sample. COUNT ONLY: what is
//! drawn does not change. Off by default.
//!
//! After a draw's compute form has written its groups' records, `cullcount.hlsl` runs over the
//! same groups (the same indirect arguments), reads the finished positions and puts each triangle
//! in the first class that fits: dropped by the program itself, the program's own clip distance,
//! backface, off screen, zero area, covers no sample, survives. In doubt it survives (a corner
//! behind the eye, a sliver over 256 pixels, a facing the card's rounding could turn).
//!
//! NOT in the counts: triangles the depth test or the pixel program's alpha test hides.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;

use larp_shader::emit::{PREPASS_GROUPS, PREPASS_PAGE_DWORDS, PREPASS_RECORDS_AT, PREPASS_SLOTS, PREPASS_TABLE_AT, PrepassLayout};

const SOURCE: &str = include_str!("cullcount.hlsl");
/// Programs with counters of their own (the last one takes every further program too).
const PROGRAMS: usize = 16;
/// Dwords of a cell (a program's counters, one-sided and two-sided draws apart).
const CELL: usize = 32;
const LIVE_AT: usize = PROGRAMS * 2 * CELL * 4;
const TRIS_AT: usize = LIVE_AT + PREPASS_SLOTS as usize * 4;
const BYTES: usize = TRIS_AT + PREPASS_SLOTS as usize * 4;

const CULL_FRONT: u32 = 1;
const CULL_BACK: u32 = 2;
const FRONT_CCW: u32 = 4;
const DEPTH_CLIP: u32 = 8;
const EXAMINED: u32 = 16;

/// Whether `LARP_MESH_PREPASS_CULL` asks for the count.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| asked(std::env::var("LARP_MESH_PREPASS_CULL").ok().as_deref()))
}

fn asked(v: Option<&str>) -> bool {
    v.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "count" | "1"))
}

/// `cullcount.hlsl`'s constants.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Params {
    slot: u32,
    vertex_dwords: u32,
    position_at: u32,
    clip_at: u32,
    prim_base: u32,
    prim_dwords: u32,
    max_vertices: u32,
    max_primitives: u32,
    cell: u32,
    flags: u32,
    samples: u32,
    unused: u32,
    view: [f32; 4],
    scissor: [i32; 4],
}
const DWORDS: u32 = (size_of::<Params>() / 4) as u32;

impl Params {
    /// Of a draw with table slot `slot`: its program's counters, its record's layout and the
    /// state its triangles are drawn with. `None` for a layout with no position, or not of
    /// triangles. One viewport and scissor and a standard sample count are looked at; with
    /// anything else (or a viewport index of its own) only what needs no viewport is.
    pub(crate) fn of(
        slot: u32,
        program: usize,
        layout: &PrepassLayout,
        raster: &D3D12_RASTERIZER_DESC,
        samples: u32,
        viewports: &[D3D12_VIEWPORT],
        scissors: &[RECT],
    ) -> Option<Params> {
        let position_at = layout.position_dword()?;
        if !layout.triangles() {
            return None;
        }
        let cull = match raster.CullMode {
            D3D12_CULL_MODE_FRONT => CULL_FRONT,
            D3D12_CULL_MODE_BACK => CULL_BACK,
            _ => 0,
        };
        let mut flags = cull;
        if raster.FrontCounterClockwise.as_bool() {
            flags |= FRONT_CCW;
        }
        if raster.DepthClipEnable.as_bool() {
            flags |= DEPTH_CLIP;
        }
        let view = viewports.first().copied().unwrap_or_default();
        let scissor = scissors.first().copied().unwrap_or_default();
        let plain = viewports.len() == 1
            && scissors.len() == 1
            && view.Width > 0.0
            && view.Height > 0.0
            && matches!(samples, 1 | 2 | 4 | 8)
            && raster.FillMode == D3D12_FILL_MODE_SOLID
            && raster.ConservativeRaster == D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF
            && raster.ForcedSampleCount == 0
            && !layout.picks_viewport();
        if plain {
            flags |= EXAMINED;
        }
        Some(Params {
            slot,
            vertex_dwords: layout.vertex_dwords,
            position_at,
            clip_at: layout.clip_dword().unwrap_or(u32::MAX),
            prim_base: layout.primitive_base,
            prim_dwords: layout.primitive_dwords,
            max_vertices: layout.max_vertices,
            max_primitives: layout.max_primitives,
            cell: ((program.min(PROGRAMS - 1) * 2 + usize::from(cull == 0)) * CELL * 4) as u32,
            flags,
            samples,
            unused: 0,
            view: [view.TopLeftX, view.TopLeftY, view.Width, view.Height],
            scissor: [scissor.left, scissor.top, scissor.right, scissor.bottom],
        })
    }
}

/// The two passes' pipelines and the root signature they share.
struct Kit {
    root: ID3D12RootSignature,
    count: ID3D12PipelineState,
    finish: ID3D12PipelineState,
}

impl Kit {
    /// With `more` defines in front of the source (tests: each triangle's class, the plant).
    fn new(device: &ID3D12Device, more: &str) -> Result<Kit, String> {
        let constants = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: DWORDS },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let view = |kind| D3D12_ROOT_PARAMETER {
            ParameterType: kind,
            Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let params = [constants, view(D3D12_ROOT_PARAMETER_TYPE_SRV), view(D3D12_ROOT_PARAMETER_TYPE_UAV)];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            ..Default::default()
        };
        // SAFETY: the description points at live parameters; the blob's bytes are used before it
        // is dropped.
        let root: ID3D12RootSignature = unsafe {
            let mut blob = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).map_err(|e| format!("root signature: {e}"))?;
            let blob = blob.ok_or("root signature: no blob")?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            device.CreateRootSignature(0, bytes).map_err(|e| format!("root signature: {e}"))?
        };
        let pipeline = |define: &str| -> Result<ID3D12PipelineState, String> {
            let source = format!(
                "#define TABLE_AT {PREPASS_TABLE_AT}\n#define GROUPS {PREPASS_GROUPS}\n#define RECORDS_AT {PREPASS_RECORDS_AT}\n\
                 #define PAGE {}\n#define LIVE_AT {LIVE_AT}\n#define TRIS_AT {TRIS_AT}\n{more}\n{define}\n{SOURCE}",
                PREPASS_PAGE_DWORDS * 4
            );
            let code = crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1")).map_err(|e| format!("compile: {e}"))?;
            // SAFETY: the description points at live code and the live root signature.
            unsafe {
                let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    ..Default::default()
                };
                desc.CS = D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() };
                device.CreateComputePipelineState(&desc).map_err(|e| format!("pipeline: {e}"))
            }
        };
        let (count, finish) = (pipeline("")?, pipeline("#define FINISH 1")?);
        Ok(Kit { root, count, finish })
    }

    /// Records the count of one draw whose records at `records` are written and may be read:
    /// `run` dispatches the draw's groups. The counters at `counts` take unordered writes.
    /// SAFETY: an open list that takes compute work; both buffers live until it has run.
    unsafe fn record(&self, list: &ID3D12GraphicsCommandList, params: &Params, records: u64, counts: u64, run: impl FnOnce()) {
        let wait = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
        // SAFETY: the caller's; `Params` is `DWORDS` plain dwords.
        unsafe {
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.count);
            list.SetComputeRoot32BitConstants(0, DWORDS, std::ptr::from_ref(params).cast(), 0);
            list.SetComputeRootShaderResourceView(1, records);
            list.SetComputeRootUnorderedAccessView(2, counts);
            run();
            list.ResourceBarrier(std::slice::from_ref(&wait));
            list.SetPipelineState(&self.finish);
            list.Dispatch(1, 1, 1);
        }
    }
}

/// The counters: a buffer of the host's the CPU reads while the card adds to it.
struct Counts {
    kit: Kit,
    _buffer: ID3D12Resource,
    gpu: u64,
    cpu: *const AtomicU32,
}
// SAFETY: mapped for as long as the process; read as atomics.
unsafe impl Send for Counts {}
// SAFETY: as above.
unsafe impl Sync for Counts {}

fn counts() -> Option<&'static Counts> {
    static COUNTS: OnceLock<Option<Counts>> = OnceLock::new();
    COUNTS
        .get_or_init(|| {
            let host = crate::host::host()?;
            let kit = match Kit::new(&host.device, "") {
                Ok(kit) => kit,
                Err(e) => {
                    tracing::warn!("mesh prepass cull count: none ({e})");
                    return None;
                }
            };
            let (buffer, cpu) = host.shared_buffer(crate::hostmem::Pool::Copies, BYTES as u64)?;
            // SAFETY: a mapped buffer of `BYTES`, not used by the card yet.
            let gpu = unsafe {
                std::ptr::write_bytes(cpu, 0, BYTES);
                buffer.GetGPUVirtualAddress()
            };
            tracing::info!("mesh prepass cull count (LARP_MESH_PREPASS_CULL=count): on, nothing is culled");
            Some(Counts { kit, _buffer: buffer, gpu, cpu: cpu.cast() })
        })
        .as_ref()
}

/// The programs counted, by hash, in the order of their cells.
static NAMES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The cell of the program `hash`.
pub(crate) fn program(hash: &str) -> usize {
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let at = names.iter().position(|n| n == hash).unwrap_or_else(|| {
        names.push(hash.to_owned());
        names.len() - 1
    });
    at.min(PROGRAMS - 1)
}

/// Records the count of a draw whose compute form is recorded and waited for. The list's compute
/// root signature and its pipeline are ours after it.
pub(crate) fn draw(list: &crate::host::HostList, params: &Params, records: u64, run: impl FnOnce()) {
    if let Some(c) = counts() {
        // SAFETY: an open list of the caller's; both buffers live as long as the process.
        unsafe { c.kit.record(&list.list, params, records, c.gpu, run) };
    }
}

/// One cell's line: `n` is what its counters grew by over `frames`.
fn line(n: &[u32], frames: f64) -> String {
    let written = f64::from(n[0]).max(1.0);
    let of = |k: usize| format!("{} ({:.1} %)", n[k], f64::from(n[k]) * 100.0 / written);
    let gone: u32 = n[3..=6].iter().sum();
    format!(
        "{:.0} draws and {:.0} groups a frame; {} triangles written: backface {}, off screen {}, zero area {}, no sample {}, \
         together {:.1} %; its own clip distance {}; survive {}, of them behind the eye {}, not examined {}; seen from the back \
         in a two-sided draw {}; groups {}: {} empty, {} with no survivor, {} past the table; draws {}: {} empty, {} with no survivor; \
         {} primitives dropped by the program itself",
        f64::from(n[13]) / frames,
        f64::from(n[10]) / frames,
        n[0],
        of(3),
        of(4),
        of(5),
        of(6),
        f64::from(gone) * 100.0 / written,
        of(2),
        n[7] + n[8] + n[9],
        n[8],
        n[9],
        n[16],
        n[10],
        n[11],
        n[12],
        n[17],
        n[13],
        n[14],
        n[15],
        n[1]
    )
}

/// Logs what each program's counters grew by since the last call.
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    if !on() {
        return;
    }
    let names = NAMES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if names.is_empty() {
        return;
    }
    let Some(c) = counts() else { return };
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    last.resize(LIVE_AT / 4, 0);
    for (p, name) in names.iter().enumerate().take(PROGRAMS) {
        for (sides, what) in ["one-sided", "two-sided"].iter().enumerate() {
            let at = (p * 2 + sides) * CELL;
            let grown: Vec<u32> = (at..at + CELL)
                .map(|k| {
                    // SAFETY: inside the mapped buffer.
                    let now = unsafe { &*c.cpu.add(k) }.load(Ordering::Relaxed);
                    now.wrapping_sub(std::mem::replace(&mut last[k], now))
                })
                .collect();
            if grown[10] > 0 {
                tracing::info!("mesh prepass cull count, {name}, {what}: {}", line(&grown, frames.max(1.0)));
            }
        }
    }
}

#[cfg(test)]
#[path = "cullcount_tests.rs"]
mod tests;
