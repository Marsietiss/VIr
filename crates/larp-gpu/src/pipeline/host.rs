//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`larp_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::sync::{Arc, LazyLock, OnceLock, RwLock};

use larp_shader::emit::ports::ExportRounding;
use larp_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::{Shader, Translated};
use crate::host::host;

#[cfg(test)]
#[path = "host/tests.rs"]
mod tests;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
}

// SAFETY: `inputs`'s `SemanticName` pointers reference the `CString` heap buffers owned by
// `names`; after construction the state is only read.
unsafe impl Send for GraphicsState {}
// SAFETY: as above.
unsafe impl Sync for GraphicsState {}

impl GraphicsState {
    /// The rasterizer state and the sample count.
    pub(crate) fn raster(&self) -> (D3D12_RASTERIZER_DESC, u32) {
        (self.rasterizer, self.samples.Count)
    }
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    if !(0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
    }
    for i in 0..count {
        if integer_format(targets.RTFormats[i]) {
            host.RenderTarget[i].BlendEnable = false.into();
        }
    }
    host
}

impl GraphicsState {
    /// Whether a draw can set the quad sample mask with this pipeline (the
    /// title's dithered fade-in, `super::quad_pipeline`): depth-tested,
    /// depth format 20, triangles, one sample. Every quad mask variant seen
    /// in a catalog was of such a pipeline, but most pipelines of that kind
    /// never get one asked for.
    pub(crate) fn takes_quad_mask(&self) -> bool {
        self.depth.DepthEnable.as_bool() && self.depth_format.0 == 20 && self.topology.0 == 3 && self.samples.Count == 1
    }

    /// `LARP_EXPORT_HALF` (TRANSLATOR-2, plan row A9k): which targets' colours the pixel program
    /// rounds as the console's half form of its exports does; none with the switch off.
    pub(crate) fn export_rounding(&self) -> ExportRounding {
        if larp_shader::emit::ports::export_half() { self.half_form_rounding() } else { ExportRounding::default() }
    }

    /// [`GraphicsState::export_rounding`] with the switch on. The console takes the half form for
    /// targets of up to 10 fixed-point or 16 float bits a channel. The float ones are not named:
    /// the host's target rounds toward zero itself, blended or not (the same bits for 4,096
    /// values a channel of three formats, opaque, added and with factors, on the card:
    /// `target_rounding_tests`). Targets of 32-bit floats, 16 fixed-point bits and integers have
    /// forms of their own and are never named.
    fn half_form_rounding(&self) -> ExportRounding {
        let mut out = ExportRounding::default();
        for i in 0..(self.targets.NumRenderTargets as usize).min(8) {
            match self.targets.RTFormats[i] {
                DXGI_FORMAT_R8_UNORM
                | DXGI_FORMAT_R8_SNORM
                | DXGI_FORMAT_A8_UNORM
                | DXGI_FORMAT_R8G8_UNORM
                | DXGI_FORMAT_R8G8_SNORM
                | DXGI_FORMAT_R8G8B8A8_UNORM
                | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
                | DXGI_FORMAT_R8G8B8A8_SNORM
                | DXGI_FORMAT_B8G8R8A8_UNORM
                | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
                | DXGI_FORMAT_B8G8R8X8_UNORM
                | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB
                | DXGI_FORMAT_R10G10B10A2_UNORM
                | DXGI_FORMAT_B5G6R5_UNORM
                | DXGI_FORMAT_B5G5R5A1_UNORM
                | DXGI_FORMAT_B4G4R4A4_UNORM => out.cut |= 1 << i,
                _ => {}
            }
        }
        // (two sources blended into target 0: the second leaves as the first does)
        let second = [D3D12_BLEND_SRC1_COLOR, D3D12_BLEND_INV_SRC1_COLOR, D3D12_BLEND_SRC1_ALPHA, D3D12_BLEND_INV_SRC1_ALPHA];
        let b = &self.blend.RenderTarget[0];
        if b.BlendEnable.as_bool() && [b.SrcBlend, b.DestBlend, b.SrcBlendAlpha, b.DestBlendAlpha].iter().any(|f| second.contains(f)) {
            out.cut |= (out.cut & 1) << 1;
        }
        out
    }

    /// PERF/LOWS-1 (`LARP_PREWARM_EFFECT_QUADS`, `super::make`): whether this is a state an
    /// in-world effect draws with: triangles, blended into the first target (into all of
    /// them unless blends are independent), depth-tested against the world and writing no
    /// depth (particles, explosions, smoke, sparks, debris trails, glass). Read from the
    /// state the title describes only: no program name or hash. Blended full-screen and
    /// interface passes test no depth and are left out; opaque world materials write depth.
    pub(crate) fn effect_like(&self) -> bool {
        self.topology.0 == 3
            && self.blend.RenderTarget[0].BlendEnable.as_bool()
            && self.depth.DepthEnable.as_bool()
            && self.depth.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ZERO
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers). Whether it took anything from it.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) -> bool {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return false;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => return false,
            }
        }
        true
    }

    /// Installs input layout elements directly from owned semantic names and
    /// `[semantic_index, format, input_slot, aligned_byte_offset, input_slot_class, instance_data_step_rate]`
    /// records (matching `read(12, ...)` without an intermediate copy).
    pub(crate) fn set_input_layout(
        &mut self,
        names: Vec<CString>,
        fields: impl IntoIterator<Item = [u32; 6]>,
    ) {
        self.names = names;
        self.inputs = self
            .names
            .iter()
            .zip(fields)
            .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: f[0],
                Format: DXGI_FORMAT(crate::resource::pc_format(f[1]) as i32),
                InputSlot: f[2],
                AlignedByteOffset: f[3],
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
                InstanceDataStepRate: f[5],
            })
            .collect();
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// its blob on disk and of the key a title pipeline has across runs.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                } else {
                    e.AlignedByteOffset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                // Saturating: a catalog record can name an offset near
                // u32::MAX, which wrapped (or panicked in debug) here.
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables.
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// STATICVIEW-1 (`LARP_STATIC_VIEW_PROMO`): its static views, each a one-view table at the
    /// root parameter given (`crate::draw` points it at the slot the stage's list holds for the
    /// view's entry). Empty with the switch off.
    pub(crate) static_views: Vec<(larp_shader::emit::StaticView, u32)>,
    /// The program walks structures by the sites table
    /// (`larp_shader::emit::sites::listed`) and binds no host structure
    /// view: what `crate::rt::walks_bound` is told of at each bind.
    pub(crate) walks_listed: bool,
    /// Its replacement picks structures from the view heap
    /// (`crate::shader_replace::heap_structures`): each bind keeps what the
    /// heap's structure slots show (`crate::rt::heap_structures`).
    pub(crate) heap_structures: bool,
    /// The stage runs its program's quad mask variant (`Shader::quad_translated`).
    pub(crate) quad: bool,
    /// It runs the translation that reads every table constant view through the
    /// lists (`Shader::lists_translated`): its pipeline's root SRVs of them passed 64 dwords.
    pub(crate) lists: bool,
    /// Upstream #6005: it runs its program's translation without the replacement
    /// (`Shader::translate_unreplaced`), the host having refused the pipeline with the
    /// replacement's code.
    pub(crate) fallback: bool,
    /// What a bind reads of the stage's program ([`Plan`]).
    pub(crate) plan: Plan,
    /// GPU-WAITS-1: what the stage may reach that no list's `Touch` holds
    /// (`crate::layerwait::stage_reach`'s bits), once known.
    pub(crate) reach: std::sync::atomic::AtomicU8,
}

/// What a bind of a stage reads of its program alone, laid out once when
/// the host pipeline is made (`crate::draw`'s `bind` and `table_lists`).
pub(crate) struct Plan {
    /// It reads its view tables through lists (`t<SLOT_TABLES>`).
    pub(crate) lists: bool,
    /// It reads title memory by address (`t<SLOT_MEMORY>`); it traces a
    /// host structure (a structure view's root SRV).
    pub(crate) memory: bool,
    pub(crate) structures: bool,
    /// The root SRV slots whose raw view's early bytes the shader adds
    /// (`USER_VIEW_BIAS`), one bit per slot.
    pub(crate) biased: [u64; 4],
    /// The user-data entry that holds structure view k's title address:
    /// (root parameter, dword).
    pub(crate) structure_user: [Option<(u8, u32)>; larp_shader::emit::sites::RTAS_VIEWS as usize],
    /// The used-resource entries read through tables.
    pub(crate) table_used: Vec<larp_shader::UsedResource>,
    /// The tables whose user-data dword the stage reads or whose entries it
    /// names, by root parameter in order.
    pub(crate) tables: Vec<TablePlan>,
    /// The table constant views it reads through root SRVs of their own
    /// (`direct_constants`): their entries are in no list of `tables`.
    pub(crate) direct: Vec<larp_shader::emit::DirectConstant>,
}

/// One table of a [`Plan`].
pub(crate) struct TablePlan {
    pub(crate) slot: u8,
    /// Its used-resource entries.
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// The kind the stage names entry k as (its first used-resource entry
    /// there), for k up to the highest entry it names.
    pub(crate) named: Vec<Option<larp_shader::ResourceType>>,
    /// The entries it names, a bit each (entry k: bit k % 64 of word
    /// k / 64): what a bind tests a list's owed entries against.
    pub(crate) named_bits: Vec<u64>,
    /// The views it picks by a root constant (`root_indexed_views`).
    pub(crate) indexed: Vec<larp_shader::resource::RootIndexedView>,
    /// The entries the shader moves halves through (`half_views`), in order,
    /// each once; and their dwords as the shader gives them.
    pub(crate) halves: Vec<u32>,
    pub(crate) half_dwords: Vec<u32>,
    /// The entries whose dword the shader takes as a view's slot alone
    /// (`slot_views`), as bits (entry k is bit k % 64 of word k / 64);
    /// `every_slot`: every entry of the table. At the others a buffer
    /// view's bytes may be named by their place.
    pub(crate) slot_bits: Vec<u64>,
    pub(crate) every_slot: bool,
    /// The constant views in the table the shader reads (`constant_reads`):
    /// dword of the view, end of its reads at fixed offsets, reads at
    /// computed ones. Diagnostics builds.
    #[cfg(feature = "diagnostics")]
    pub(crate) constant_reads: Vec<(u32, u32, u32)>,
}

impl Plan {
    fn of(t: &Translated) -> Plan {
        use larp_shader::RootType;
        use larp_shader::emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites};
        let host = &t.host;
        let mut biased = [0u64; 4];
        for u in host.user_data.iter().filter(|u| u.root == RootType::Other(USER_VIEW_BIAS)) {
            biased[usize::from(u.slot / 64)] |= 1 << (u.slot % 64);
        }
        let mut structure_user = [None; sites::RTAS_VIEWS as usize];
        for (k, user) in structure_user.iter_mut().enumerate() {
            *user = host
                .user_data
                .iter()
                .find(|u| u.root == RootType::Other(sites::USER_RTAS + k as u32))
                .map(|u| (u.slot, u.dword));
        }
        // (A constant view read through a root SRV of its own is no list's.)
        let direct = |u: &larp_shader::UsedResource| {
            u.kind == larp_shader::ResourceType::Cbv
                && host.direct_constants.iter().any(|d| (d.table_param, d.entry) == (u.slot, u.table_offset_dwords / 8))
        };
        let table_used: Vec<_> = t.used.iter().filter(|u| u.root == RootType::Table && !direct(u)).copied().collect();
        let mut slots: Vec<u8> = host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(table_used.iter().map(|u| u.slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let tables = slots
            .into_iter()
            .map(|slot| {
                let used: Vec<_> = table_used.iter().filter(|u| u.slot == slot).copied().collect();
                let mut named = Vec::new();
                for u in &used {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(u.kind);
                }
                let mut named_bits = vec![0u64; named.len().div_ceil(64)];
                for (k, _) in named.iter().enumerate().filter(|(_, kind)| kind.is_some()) {
                    named_bits[k / 64] |= 1 << (k % 64);
                }
                let half_dwords: Vec<u32> = host.half_views.iter().filter(|h| h.0 == slot).map(|h| h.1).collect();
                let mut halves: Vec<u32> = half_dwords.iter().map(|d| d / 8).collect();
                halves.sort_unstable();
                halves.dedup();
                TablePlan {
                    slot,
                    used,
                    named,
                    named_bits,
                    indexed: host.root_indexed_views.iter().filter(|v| v.table_slot == slot).copied().collect(),
                    halves,
                    half_dwords,
                    slot_bits: {
                        let mut bits = Vec::new();
                        for v in host.slot_views.iter().filter(|v| v.0 == slot && v.1 != larp_shader::emit::EVERY_ENTRY) {
                            let at = v.1 as usize / 64;
                            if bits.len() <= at {
                                bits.resize(at + 1, 0u64);
                            }
                            bits[at] |= 1 << (v.1 % 64);
                        }
                        bits
                    },
                    every_slot: host.slot_views.contains(&(slot, larp_shader::emit::EVERY_ENTRY)),
                    #[cfg(feature = "diagnostics")]
                    constant_reads: host
                        .constant_reads
                        .iter()
                        .filter(|r| r.0 == slot)
                        .map(|&(_, dword, end, computed)| (dword, end, computed))
                        .collect(),
                }
            })
            .collect();
        Plan {
            lists: host.root_srvs.contains(&SLOT_TABLES),
            memory: host.root_srvs.contains(&SLOT_MEMORY),
            structures: host.root_srvs.iter().any(|&s| sites::is_rtas_slot(s)),
            biased,
            structure_user,
            table_used,
            tables,
            direct: host.direct_constants.clone(),
        }
    }

    /// Whether the shader adds the early bytes of root SRV `slot`'s raw view.
    pub(crate) fn biased(&self, slot: u8) -> bool {
        self.biased[usize::from(slot / 64)] & 1 << (slot % 64) != 0
    }
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        translation(&self.shader, self.quad, self.lists, self.fallback).expect("host pipelines are made from translated shaders")
    }
}

/// Upstream #6005: a pipeline the host refused is made again with its replaced stages'
/// own translations only on a working device, and only where a stage was replaced.
fn should_retry_without_replacement(device_healthy: bool, any_replaced: bool) -> bool {
    device_healthy && any_replaced
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`larp_shader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    /// The title's sample count and sample mask for it (1 and all enabled for
    /// compute): what the quad sample mask is compared with
    /// (`crate::draw::State::quad_class`).
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    /// A quad mask variant (`super::quad_pipeline`) of a title pipeline with
    /// no pixel stage, which it was given (`super::quad_mask_stage`).
    pub(crate) quad_stage: bool,
    /// What the card's time spent in it goes under (`crate::cardzones::pipeline`): made at its
    /// first mark and kept for the run.
    pub(crate) card_name: std::sync::OnceLock<&'static str>,
    /// `LARP_PSO_IDENTITY` (`super::identity`): what its first bind says; `None` with the switch off.
    pub(crate) identity: Option<Box<super::identity::Seed>>,
    /// `LARP_STATE_COUNT`: the number of its root signature, code and state, the start of its name
    /// on disk (`super::blobs::name`); 0 with the switch off.
    pub(crate) blob: u64,
}

/// How [`with_rect_fallback`] ended.
#[derive(Debug)]
enum Fallback<T> {
    /// Made, with the rectangle geometry stage if the `bool`.
    Made(T, bool),
    /// Its blob is on disk: not made now (`super::blobs::unless_on_disk`),
    /// and not refused.
    PassedOver,
    /// The host refused it.
    Refused(windows::core::Error),
}

/// A graphics pipeline by `make(with_gs)`: with the rectangle geometry
/// stage if `gs`, once more without it (after `retrying`) if the host
/// refused that. A creation `passed_over` says was passed over, the first
/// or the one without the geometry stage, is neither tried again nor
/// refused.
fn with_rect_fallback<T>(
    gs: bool,
    mut make: impl FnMut(bool) -> windows::core::Result<T>,
    passed_over: impl Fn() -> bool,
    retrying: impl FnOnce(),
) -> Fallback<T> {
    let made = make(gs);
    if made.is_err() && passed_over() {
        return Fallback::PassedOver;
    }
    let (made, gs) = match made {
        Err(ref e) if gs && !super::blobs::device_lost(e.code()) => {
            retrying();
            (make(false), false)
        }
        made => (made, gs),
    };
    match made {
        Ok(pso) => Fallback::Made(pso, gs),
        Err(_) if passed_over() => Fallback::PassedOver,
        Err(e) => Fallback::Refused(e),
    }
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "host pipeline: none for this pipeline, {reason}");
    }
    None
}

/// Tests: a host pipeline made of nothing (`fake`), whose PSO and root signature are one inert
/// object (its reference counting does nothing and it answers no interface), for paths that
/// only hand a made pipeline around.
#[cfg(test)]
impl HostPipeline {
    pub(crate) fn fake(name: &str) -> HostPipeline {
        use std::ffi::c_void;
        #[repr(C)]
        struct Vtbl {
            query: unsafe extern "system" fn(*mut c_void, *const windows::core::GUID, *mut *mut c_void) -> windows::core::HRESULT,
            add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
            release: unsafe extern "system" fn(*mut c_void) -> u32,
        }
        unsafe extern "system" fn query(_: *mut c_void, _: *const windows::core::GUID, out: *mut *mut c_void) -> windows::core::HRESULT {
            // SAFETY: COM's contract: `out` is writable.
            unsafe { *out = std::ptr::null_mut() };
            windows::core::HRESULT(0x8000_4002_u32 as i32)
        }
        unsafe extern "system" fn one(_: *mut c_void) -> u32 {
            1
        }
        static VTBL: Vtbl = Vtbl { query, add_ref: one, release: one };
        #[repr(C)]
        struct Obj(&'static Vtbl);
        static OBJ: Obj = Obj(&VTBL);
        fn object<T: windows::core::Interface>() -> T {
            // SAFETY: a static object with IUnknown's layout; nothing calls past IUnknown.
            unsafe { T::from_raw((&raw const OBJ).cast_mut().cast()) }
        }
        HostPipeline {
            compute: false,
            mesh: true,
            pso: object(),
            root: object(),
            stages: Vec::new(),
            slots: 0,
            inputs: Vec::new(),
            rects: false,
            name: name.to_owned(),
            state: String::new(),
            samples: 1,
            sample_mask: u32::MAX,
            quad_stage: false,
            card_name: std::sync::OnceLock::new(),
            identity: None,
            blob: 0,
        }
    }
}

/// The slowdown watch's count of pipelines alive (`crate::slowdown`).
impl Drop for HostPipeline {
    fn drop(&mut self) {
        crate::slowdown::pipeline_gone(windows::core::Interface::as_raw(&self.pso) as usize);
    }
}

impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader. With `quad`, the quad mask
    /// variant of the graphics one (`super::quad_pipeline`).
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> Option<HostPipeline> {
        Self::make(shaders, g, quad, false)
    }

    /// Upstream #6005: after the host refused the pipeline (not passed over), it is made again
    /// once with each replaced stage's own translation, where the device works and a stage of it
    /// was replaced and translates without the replacement. None otherwise, as before.
    fn after_refusal(
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
        quad: bool,
        fallback: bool,
        stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool)],
    ) -> Option<HostPipeline> {
        if fallback {
            return None;
        }
        let any_replaced = stages.iter().any(|&(s, _, q)| !q && s.translate_unreplaced().is_some());
        // SAFETY: a plain query on a live device.
        let healthy = host().is_some_and(|h| unsafe { h.device.GetDeviceRemovedReason() }.is_ok());
        if !should_retry_without_replacement(healthy, any_replaced) {
            return None;
        }
        tracing::warn!(?shaders, "host pipeline: refused with shader replacement on healthy device, retrying with translated stages");
        Self::make(shaders, g, quad, true)
    }

    /// [`HostPipeline::new`]; with `fallback`, each replaced stage runs its program's own
    /// translation ([`HostPipeline::after_refusal`]).
    fn make(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool, fallback: bool) -> Option<HostPipeline> {
        let _zone = larp_tracy::zone!("host pipeline", "{shaders:?}");
        // The stall-watch: milliseconds of host-side work (shader translation,
        // root signature, description) before the driver's create. Off by default.
        let watch_t0 = crate::stallwatch::on().then(std::time::Instant::now);
        // For the report when the host device is removed: what this thread
        // has on disk from here on.
        super::blobs::label(format!("{shaders:?}"));
        // `LARP_EXPORT_HALF`: the pixel program with its colours rounded for these targets.
        let rounded = g.and_then(|g| {
            let rounding = g.export_rounding();
            shaders.iter().find_map(|s| super::rounded_shader(s, rounding))
        });
        let find = |stage| match &rounded {
            Some(ps) if stage == "pixel" => Some(ps),
            _ => shaders.iter().find(|s| s.stage == stage),
        };
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        if quad && compute.is_some() {
            return refuse("a quad mask variant of a compute pipeline", shaders);
        }
        // The variant's pixel stage where the pipeline has none.
        let quad_stage = match (quad, find("pixel"), mesh.or(find("vertex"))) {
            (true, None, Some(first)) => {
                Some(super::quad_mask_stage(first, fallback && first.translate_unreplaced().is_some())?)
            }
            _ => None,
        };
        // Each stage, and whether it runs its program's quad mask variant.
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL, false)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH, false),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX, false),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, quad)));
            stages.extend(quad_stage.as_ref().map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, false)));
            stages
        };
        if mesh.is_some() && !host()?.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        // Upstream #6005: the stages that run their program's own translation in place of a
        // replacement's (only on the retry; none otherwise).
        let fallbacks: Vec<bool> =
            stages.iter().map(|&(s, _, quad)| fallback && !quad && s.translate_unreplaced().is_some()).collect();
        for (&(s, _, quad), &fallback) in stages.iter().zip(&fallbacks) {
            translation(s, quad, false, fallback)?;
        }
        let host = host()?;
        // The adapter does not change for the process: ask DXGI once, not
        // once per pipeline.
        static IS_AMD: OnceLock<bool> = OnceLock::new();
        let is_amd = *IS_AMD.get_or_init(|| host.is_amd());

        let (params, _ranges, bound) = bindings_falling(&stages, &fallbacks, is_amd)?;
        // The translation each stage runs.
        let translated: Vec<&Translated> = stages
            .iter()
            .zip(&bound)
            .map(|(&(s, _, quad), b)| translation(s, quad, b.lists, b.fallback))
            .collect::<Option<_>>()?;
        // MEMORY-1 (`LARP_SHADER_DXIL_EVICT`, `super::code`): each stage's host code, read again
        // if it was let go; held here while the pipeline is made. Off: borrowed as before.
        let codes: Vec<super::code::CodeRef<'_>> = translated.iter().map(|t| t.dxil()).collect();
        let mut samplers = Vec::new();
        // Where the driver keeps the static samplers (`super::samplers`).
        let mut places = Vec::new();
        for (translated, &(_, visibility, _)) in translated.iter().zip(&stages) {
            let t = &translated.host;
            places.extend(super::samplers::places(&host.device, &t.static_samplers));
            for (n, s) in t.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(s.filter as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: s.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }
        }
        // (Each stage keeps its root SRVs of table constant views within its share,
        // `larp_shader::emit::DirectConstant`; past 64 `bindings` read them through the lists,
        // so only stages that passed 64 before they had them still pass.)
        let dwords = root_dwords(&params);
        if dwords > 64 {
            let direct = bound.iter().map(|s| s.plan.direct.len()).sum::<usize>();
            tracing::warn!(dwords, direct, ?shaders, "host root signature: refused, its stages' bindings pass 64 dwords");
            return Self::after_refusal(shaders, g, quad, fallback, &stages);
        }
        if is_amd {
            note_root_cost(&params);
        }
        let visible: Vec<D3D12_SHADER_VISIBILITY> = stages.iter().map(|&(_, v, _)| v).collect();
        let deny = if compute.is_some() || !deny_unused_stages(is_amd) {
            D3D12_ROOT_SIGNATURE_FLAG_NONE
        } else {
            denied_stages(&visible)
        };
        let (root, mut root_blob) = match root_signature(&host.device, &params, &samplers, compute.is_some(), deny) {
            Ok(root) => root,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                return Self::after_refusal(shaders, g, quad, fallback, &stages);
            }
        };
        // `LARP_PSO_IDENTITY`: the root signature as the driver gets it (off: nothing hashed).
        let root_digest = super::identity::wanted(shaders).then(|| super::identity::sha256(&root_blob));
        // Only names the cached blobs from here on.
        root_blob.extend(places);
        // DC-NATIVE-3: each stage's code, a native graphics program's where one is listed and switched on
        // (`crate::native::graphics_code`); else, and always for compute, the translation's bytes as before.
        // The name on disk below hashes these bytes, so only pipelines with a native stage get new names.
        let picked: Vec<(&[u8], Option<usize>)> = stages
            .iter()
            .zip(&codes)
            .map(|(&(s, _, quad), code)| match Some(&code[..]) {
                Some(code) if compute.is_none() => crate::native::graphics_code(&s.hash, s.stage, quad, code),
                code => (code_slice(code), None),
            })
            .collect();
        let natives: Vec<usize> = picked.iter().filter_map(|p| p.1).collect();
        // `LARP_PSO_IDENTITY`: the stages whose code is a native graphics program's, and its digest.
        let native_digests = || -> Vec<(usize, [u8; 32])> {
            picked.iter().enumerate().filter(|(_, p)| p.1.is_some()).map(|(i, p)| (i, super::identity::sha256(p.0))).collect()
        };
        let code = |i: usize| {
            picked.get(i).map(|p| p.0).filter(|c| !c.is_empty()).map_or(D3D12_SHADER_BYTECODE::default(), |c| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: c.as_ptr().cast(),
                    BytecodeLength: c.len(),
                }
            })
        };
        // The same code as bytes for the pipeline's name on disk, borrowed
        // (a stage's DXIL runs to hundreds of kilobytes).
        let dxil = |i: usize| picked.get(i).map_or(&[][..], |p| p.0);
        if compute.is_some() {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                Flags: D3D12_PIPELINE_STATE_FLAGS(crate::omm::pipeline_flags()),
                ..Default::default()
            };
            let name = super::blobs::name("compute", &root_blob, &[dxil(0)], crate::omm::pipeline_tag());
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            if let Some(t0) = watch_t0 {
                crate::stallwatch::set_translation(t0.elapsed().as_micros() as u64);
            }
            tracing::trace!(?shaders, "host pipeline: creating");
            let made = super::blobs::pipeline(
                &host.device,
                &name,
                "compute",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    host.device.CreateComputePipelineState(&*with_cached(&desc, cached, |d, c| d.CachedPSO = c))
                },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(_) if super::blobs::passed_over() => return None,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                    host.log_messages();
                    return Self::after_refusal(shaders, g, quad, fallback, &stages);
                }
            };
            tracing::trace!(?shaders, "host pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            let from = super::blobs::take_last_outcome();
            return Some(HostPipeline {
                compute: true,
                mesh: false,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                samples: 1,
                sample_mask: u32::MAX,
                quad_stage: false,
                card_name: std::sync::OnceLock::new(),
                identity: root_digest.map(|root| super::identity::Seed::new("compute", &name, root, from, Vec::new(), Vec::new())),
                blob: super::blobs::number(|| name),
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "depth bounds test: a pipeline enables it and the host GPU does not support it, its draws pass \
                         at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        // The variant's sample mask: all enabled, the quad mask in its place.
        let sample_mask = if quad { u32::MAX } else { g.sample_mask };
        let state = if quad { format!("{} quad mask", g.describe()) } else { g.describe() };
        let state = format!("{state}{}", crate::omm::pipeline_tag());
        if mesh.is_some() {
            // "triangles": the stream names its topology (`mesh_pipeline`).
            // GPU-RECOMPILE-3 route 1: the split form's amplification stage (`split_amp`; none
            // for every other mesh program: name and stream as before).
            let amp = mesh.and_then(|m| split_amp(&m.hash));
            let name = match amp {
                Some(a) => super::blobs::name("mesh triangles", &root_blob, &[dxil(0), dxil(1), a], &state),
                None => super::blobs::name("mesh triangles", &root_blob, &[dxil(0), dxil(1)], &state),
            };
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let amp_code = amp.map(|a| D3D12_SHADER_BYTECODE { pShaderBytecode: a.as_ptr().cast(), BytecodeLength: a.len() });
            let pso = match mesh_pipeline(&host.device, &root, amp_code, code(0), code(1), g, sample_mask, depth_bounds, &name) {
                Ok(pso) => pso,
                // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
                Err(_) if super::blobs::passed_over() => return None,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline: refused");
                    host.log_messages();
                    // DC-NATIVE-3: refused with a native stage: made again with the translation's code.
                    if !natives.is_empty() {
                        natives.iter().for_each(|&i| crate::native::graphics_refused(i));
                        return Self::make(shaders, Some(g), quad, fallback);
                    }
                    return Self::after_refusal(shaders, Some(g), quad, fallback, &stages);
                }
            };
            tracing::trace!(?shaders, "host mesh pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            let from = super::blobs::take_last_outcome();
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                samples: g.samples.Count.max(1),
                sample_mask: g.sample_mask,
                quad_stage: quad_stage.is_some(),
                card_name: std::sync::OnceLock::new(),
                identity: root_digest.map(|root| {
                    let extra = amp.map(|a| vec![("amplification", super::identity::sha256(a))]).unwrap_or_default();
                    super::identity::Seed::new("mesh", &name, root, from, extra, native_digests())
                }),
                blob: super::blobs::number(|| name),
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES {
            // (PERF-PORT-1: #3458's `picked` is our `translated`; ours names the code bytes.)
            let ps = codes.get(1);
            let vs = &codes[0][..];
            match larp_shader::emit::rect_list_gs(vs, ps.map(|c| &c[..])) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "rectangle geometry stage: not made, the draws fall back"),
            }
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            Flags: D3D12_PIPELINE_STATE_FLAGS(crate::omm::pipeline_flags()),
            ..Default::default()
        };
        // A pipeline with the geometry stage has a name of its own on
        // disk; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => super::blobs::name("graphics rectangles", &root_blob, &[dxil(0), dxil(1), &gs[..]], &state),
            None => super::blobs::name("graphics", &root_blob, &[dxil(0), dxil(1)], &state),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
            }
            super::blobs::pipeline(
                &host.device,
                name,
                "graphics",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    host.device.CreateGraphicsPipelineState(&*with_cached(desc, cached, |d, c| d.CachedPSO = c))
                },
            )
        };
        // Before the host compiles it: a crash in the driver's compiler
        // leaves this line without the "made" line after it.
        if let Some(t0) = watch_t0 {
            crate::stallwatch::set_translation(t0.elapsed().as_micros() as u64);
        }
        tracing::trace!(?shaders, "host pipeline: creating");
        let made = with_rect_fallback(
            rect_gs.is_some(),
            |with_gs| {
                if !with_gs {
                    desc.GS = D3D12_SHADER_BYTECODE::default();
                }
                make(&desc, &name(rect_gs.as_ref().filter(|_| with_gs)))
            },
            super::blobs::passed_over,
            || {
                tracing::warn!(?shaders, "host pipeline: refused with the rectangle geometry stage, made again without it");
                host.log_messages();
            },
        );
        let pso = match made {
            Fallback::Made(pso, with_gs) => {
                if !with_gs {
                    rect_gs = None;
                }
                pso
            }
            // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
            Fallback::PassedOver => return None,
            Fallback::Refused(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                host.log_messages();
                // DC-NATIVE-3: refused with a native stage: made again with the translation's code.
                if !natives.is_empty() {
                    natives.iter().for_each(|&i| crate::native::graphics_refused(i));
                    return Self::make(shaders, Some(g), quad, fallback);
                }
                return Self::after_refusal(shaders, Some(g), quad, fallback, &stages);
            }
        };
        tracing::trace!(?shaders, "host pipeline: made");
        crate::host::name(&pso, || format!("{shaders:?}"));
        let from = super::blobs::take_last_outcome();
        let identity = root_digest.map(|root| {
            let extra = rect_gs.as_ref().map(|gs| vec![("rectangle geometry", super::identity::sha256(gs))]).unwrap_or_default();
            super::identity::Seed::new("graphics", &name(rect_gs.as_ref()), root, from, extra, native_digests())
        });
        tracing::trace!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host pipeline: graphics state"
        );
        Some(HostPipeline {
            compute: false,
            mesh: false,
            pso,
            root,
            stages: bound,
            name: format!("{shaders:?}"),
            slots: g.slots(),
            inputs: g.elements(),
            rects: rect_gs.is_some(),
            samples: g.samples.Count.max(1),
            sample_mask: g.sample_mask,
            quad_stage: quad_stage.is_some(),
            card_name: std::sync::OnceLock::new(),
            identity,
            blob: super::blobs::number(|| name(rect_gs.as_ref())),
            state: {
                let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                    format!(
                        "fail {} depth-fail {} pass {} func {}",
                        f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                    )
                };
                let bounds = if depth_bounds { " bounds true" } else { "" };
                format!(
                    "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                    d.DepthEnable.as_bool(),
                    d.DepthWriteMask.0,
                    d.DepthFunc.0,
                    d.StencilEnable.as_bool(),
                    d.StencilReadMask,
                    d.StencilWriteMask,
                    face(&d.FrontFace),
                    face(&d.BackFace),
                    r.CullMode.0,
                    r.FrontCounterClockwise.as_bool(),
                    b.BlendEnable.as_bool(),
                    b.SrcBlend.0,
                    b.DestBlend.0,
                    b.BlendOp.0,
                    b.RenderTargetWriteMask
                )
            },
        })
    }
}

/// The host's cached pipeline in `cached` (none: an empty one), as a
/// description or a stream gives it at creation (`pipeline::blobs`).
fn cached_pso(cached: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    cached.map_or(D3D12_CACHED_PIPELINE_STATE::default(), |bytes| D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: bytes.as_ptr().cast(),
        CachedBlobSizeInBytes: bytes.len(),
    })
}

/// A copy of `desc` with `cached` set in it by `set` (`pipeline::blobs`).
/// Bit for bit, and never dropped: the description's root signature is a
/// borrowed pointer that neither copy releases.
fn with_cached<D>(
    desc: &D,
    cached: Option<&[u8]>,
    set: impl FnOnce(&mut D, D3D12_CACHED_PIPELINE_STATE),
) -> std::mem::ManuallyDrop<D> {
    // SAFETY: a plain description; the copy is never dropped (above).
    let mut copy = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(desc) });
    set(&mut copy, cached_pso(cached));
    copy
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
    kind: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    /// The stream with a cached pipeline after its subobjects
    /// (`pipeline::blobs`).
    #[repr(C)]
    struct Cached<S> {
        stream: std::mem::ManuallyDrop<S>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let cast;
    let device2 = match device2(device) {
        Some(device) => device,
        None => {
            cast = device.cast::<ID3D12Device2>()?;
            &cast
        }
    };
    // With opacity micromaps on, every pipeline that can hold a ray query is made with the
    // flag that lets it meet them (`crate::omm`); with them off, none of this runs.
    let omm = crate::omm::pipeline_flags();
    if omm != 0 {
        return omm_stream_pipeline(device2, stream, name, kind, omm);
    }
    super::blobs::pipeline(
        device,
        name,
        kind,
        |cached| match cached {
            // SAFETY: the stream holds whole subobjects pointing at live data.
            None => unsafe { device2.CreatePipelineState(&desc) },
            Some(_) => {
                let mut with = Cached {
                    // SAFETY: subobjects of plain data and borrowed
                    // pointers, copied bit for bit and never dropped.
                    stream: std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*stream) }),
                    cached: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cached_pso(cached)),
                };
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    SizeInBytes: size_of::<Cached<S>>(),
                    pPipelineStateSubobjectStream: std::ptr::from_mut(&mut with).cast(),
                };
                // SAFETY: as above; the cached blob outlives the call.
                unsafe { device2.CreatePipelineState(&desc) }
            }
        },
    )
}

/// [`stream_pipeline`] with a pipeline-flags subobject after the stream's (opacity micromaps
/// on: `flags` is `crate::omm::pipeline_flags()`), and the cached blob after that.
fn omm_stream_pipeline<S>(
    device: &ID3D12Device2,
    stream: &mut S,
    name: &str,
    kind: &str,
    flags: i32,
) -> windows::core::Result<ID3D12PipelineState> {
    #[repr(C)]
    struct Flagged<S> {
        stream: std::mem::ManuallyDrop<S>,
        flags: Sub<D3D12_PIPELINE_STATE_FLAGS>,
    }
    #[repr(C)]
    struct FlaggedCached<S> {
        stream: std::mem::ManuallyDrop<S>,
        flags: Sub<D3D12_PIPELINE_STATE_FLAGS>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }
    let name = format!("{name}+omm");
    super::blobs::pipeline(device, &name, kind, |cached| {
        // SAFETY (both arms): subobjects of plain data and borrowed pointers, copied bit for bit
        // and never dropped; the cached blob outlives the call.
        let copy = || std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*stream) });
        let flags = Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, D3D12_PIPELINE_STATE_FLAGS(flags));
        match cached {
            None => {
                let mut with = Flagged { stream: copy(), flags };
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    SizeInBytes: size_of::<Flagged<S>>(),
                    pPipelineStateSubobjectStream: std::ptr::from_mut(&mut with).cast(),
                };
                unsafe { device.CreatePipelineState(&desc) }
            }
            Some(_) => {
                let mut with =
                    FlaggedCached { stream: copy(), flags, cached: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cached_pso(cached)) };
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    SizeInBytes: size_of::<FlaggedCached<S>>(),
                    pPipelineStateSubobjectStream: std::ptr::from_mut(&mut with).cast(),
                };
                unsafe { device.CreatePipelineState(&desc) }
            }
        }
    })
}

/// The host device's `ID3D12Device2`, asked of it once rather than at each
/// stream pipeline (mesh pipelines and those with the depth bounds test).
/// Shared between threads: D3D12 devices are free-threaded (as `make`'s
/// `Pending` relies on), and the binding marks the interface `Send + Sync`.
struct Device2(ID3D12Device2);

/// The `ID3D12Device2` of `device` if it is the device the first stream
/// pipeline was made on and has one; `None` for any other (a test's second
/// device), whose caller asks it afresh. The kept interface holds a
/// reference on that device, so its address is never reused by another.
fn device2(device: &ID3D12Device) -> Option<&'static ID3D12Device2> {
    use windows::core::Interface;
    static DEVICE2: OnceLock<(usize, Option<Device2>)> = OnceLock::new();
    let raw = device.as_raw() as usize;
    let (saved, device2) = DEVICE2.get_or_init(|| (raw, device.cast::<ID3D12Device2>().ok().map(Device2)));
    if *saved == raw { device2.as_ref().map(|d| &d.0) } else { None }
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name, "graphics")
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name, "graphics")
    }
}

/// The amplification stage of a mesh program in the split form (GPU-RECOMPILE-3 route 1,
/// `LARP_MESH_REPACK=split`): its `Shader` hash ends `-split<K>` or `-splitl<K>`
/// (`crate::pipeline::split_shader`), K the sub-groups a console group runs as. None for any
/// other program.
pub(crate) fn split_amp(hash: &str) -> Option<&'static [u8]> {
    let (_, tail) = hash.rsplit_once("-split")?;
    let tail = tail.strip_prefix('l').unwrap_or(tail);
    let digits = tail.find(|c: char| !c.is_ascii_digit()).unwrap_or(tail.len());
    let k: u32 = tail[..digits].parse().ok()?;
    larp_shader::emit::split_amplification(k)
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader but the debug layer wants to agree with the shader (1323).
/// The translation makes triangle mesh shaders only (`mesh_prologue`
/// refuses others).
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    amp: Option<D3D12_SHADER_BYTECODE>,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    sample_mask: u32,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    /// The stream with an amplification stage before it (the split form).
    #[repr(C)]
    struct WithAmp<S> {
        amp: Sub<D3D12_SHADER_BYTECODE>,
        rest: S,
    }
    fn go<S>(device: &ID3D12Device, amp: Option<D3D12_SHADER_BYTECODE>, stream: S, name: &str) -> windows::core::Result<ID3D12PipelineState> {
        match amp {
            Some(a) => stream_pipeline(device, &mut WithAmp { amp: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, a), rest: stream }, name, "mesh"),
            None => {
                let mut stream = stream;
                stream_pipeline(device, &mut stream, name, "mesh")
            }
        }
    }
    let build = |depth: Sub<_>| {
        let stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        go(device, amp, stream, name)
    };
    if depth_bounds {
        let stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        go(device, amp, stream, name)
    } else {
        build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth))
    }
}

/// The bytes of a stage's shader code, borrowed from its translation (none
/// for an absent stage): what [`HostPipeline::new`]'s `code` points the
/// description at.
fn code_slice(code: Option<&[u8]>) -> &[u8] {
    code.unwrap_or(&[])
}

/// Root-descriptor flags for a non-tabled root parameter:
/// - Provably read-only layer metadata root SRVs (`SLOT_STRIDES`, `SLOT_SHIFTS`)
///   use `DATA_STATIC_WHILE_SET_AT_EXECUTE` (their entries cannot mutate while an
///   executing command list reads them without racing the descriptor heap itself),
///   letting drivers (notably AMD `amdxc64`) cache metadata loads in scalar cache
///   without volatile coherence overhead.
/// - Title root CBVs (`D3D12_ROOT_PARAMETER_TYPE_CBV`) stay `DATA_VOLATILE`
///   because 256B-aligned title CBVs can bind GPU-owned `shadow.buffer` memory
///   written by compute/copies while graphics root CBVs stay bound across `Sent`
///   deduplication.
/// - `SLOT_MEMORY` stays `DATA_VOLATILE` because `memory.rs` mutates the shared
///   CPU-mapped directory buffer concurrently while earlier lists run.
/// - Title root SRVs, ray-tracing TLAS SRVs (`SLOT_RTAS + k`), and all UAVs
///   stay `DATA_VOLATILE`.
fn root_descriptor_flags(
    kind: D3D12_ROOT_PARAMETER_TYPE,
    slot: u8,
) -> D3D12_ROOT_DESCRIPTOR_FLAGS {
    match kind {
        D3D12_ROOT_PARAMETER_TYPE_SRV
            if matches!(
                slot,
                larp_shader::emit::SLOT_STRIDES | larp_shader::emit::SLOT_SHIFTS
            ) =>
        {
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
        }
        _ => D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
    }
}

fn user_data_param(dwords: u32, visibility: D3D12_SHADER_VISIBILITY) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: USER_DATA_SPACE,
                Num32BitValues: dwords,
            },
        },
        ShaderVisibility: visibility,
    }
}

/// Pushes one user-data root constants parameter per stage of `stages`
/// (`(dwords, visibility)`, none where `dwords == 0`) onto `params`, before
/// any root view, and returns each stage's `(root index, dwords)`.
pub(crate) fn hoist_user_data(
    params: &mut Vec<D3D12_ROOT_PARAMETER1>,
    stages: &[(u32, D3D12_SHADER_VISIBILITY)],
) -> Vec<Option<(u32, u32)>> {
    stages
        .iter()
        .map(|&(dwords, visibility)| {
            (dwords > 0).then(|| {
                let at = params.len() as u32;
                params.push(user_data_param(dwords, visibility));
                (at, dwords)
            })
        })
        .collect()
}

/// On AMD (`is_amd()`), place every stage's user-data root constants ahead of
/// any stage's root views. Temporary A/B kill-switch `LARP_ROOT_CONSTANTS_FIRST=0`
/// disables this for comparison; remove the env var once RX 9070 XT A/B confirms
/// the win. Never enabled when `!is_amd`.
fn constants_first(is_amd: bool) -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    is_amd && !*DISABLED.get_or_init(|| std::env::var_os("LARP_ROOT_CONSTANTS_FIRST").is_some_and(|v| v == "0"))
}

/// On AMD (`is_amd()`), set `D3D12_ROOT_SIGNATURE_FLAG_DENY_*_SHADER_ROOT_ACCESS`
/// for graphics stages absent from the pipeline. Temporary A/B kill-switch
/// `LARP_ROOT_DENY_UNUSED=0` disables this for comparison; remove the env var
/// once RX 9070 XT A/B confirms the win. Never enabled when `!is_amd`.
fn deny_unused_stages(is_amd: bool) -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    is_amd && !*DISABLED.get_or_init(|| std::env::var_os("LARP_ROOT_DENY_UNUSED").is_some_and(|v| v == "0"))
}

/// Root dwords one AMD graphics stage can take before the driver spills the
/// rest of its root arguments to memory: an estimate of the user-data SGPRs
/// left after the ones the driver keeps for itself (heap bases, spill table
/// pointer), not a documented limit. It only drives the debug note in
/// `note_root_cost`.
const ROOT_DWORD_BUDGET: u32 = 13;

/// `(total_dwords, max_stage_dwords)` across `params` using D3D12 root cost
/// rules (constants = `Num32BitValues`, descriptor table = 1, root view = 2).
pub(crate) fn root_cost(params: &[D3D12_ROOT_PARAMETER1]) -> (u32, u32) {
    let mut total = 0u32;
    let mut all = 0u32;
    let mut vs = 0u32;
    let mut ms = 0u32;
    let mut ps = 0u32;
    for p in params {
        // SAFETY: `ParameterType` selects the active union field.
        let cost = unsafe {
            match p.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => p.Anonymous.Constants.Num32BitValues,
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => 1,
                _ => 2,
            }
        };
        total += cost;
        match p.ShaderVisibility {
            D3D12_SHADER_VISIBILITY_ALL => all += cost,
            D3D12_SHADER_VISIBILITY_VERTEX => vs += cost,
            D3D12_SHADER_VISIBILITY_MESH => ms += cost,
            D3D12_SHADER_VISIBILITY_PIXEL => ps += cost,
            // Translated pipelines give geometry, hull, domain and
            // amplification no root parameter of their own, so the
            // per-stage maximum leaves them out; they still count in `total`.
            _ => {}
        }
    }
    let most = all + vs.max(ms).max(ps);
    (total, most)
}

fn note_root_cost(params: &[D3D12_ROOT_PARAMETER1]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static PIPELINES: AtomicU64 = AtomicU64::new(0);
    static OVER_BUDGET: AtomicU64 = AtomicU64::new(0);
    let n = PIPELINES.fetch_add(1, Ordering::Relaxed) + 1;
    let (total, most) = root_cost(params);
    if most > ROOT_DWORD_BUDGET {
        let over = OVER_BUDGET.fetch_add(1, Ordering::Relaxed) + 1;
        if over.is_power_of_two() {
            tracing::debug!(
                total_dwords = total,
                max_stage_dwords = most,
                budget = ROOT_DWORD_BUDGET,
                over_budget = over,
                pipelines = n,
                "amd root signature exceeds 13-dword user-data budget"
            );
        }
    }
}

/// The stages a graphics root signature denies root access to: those no
/// translated pipeline runs (hull, domain, amplification), plus any of vertex,
/// mesh, and pixel absent from `visible`. Geometry access is kept because
/// `rect_list_gs` may be attached after the root signature is created.
pub(crate) fn denied_stages(visible: &[D3D12_SHADER_VISIBILITY]) -> D3D12_ROOT_SIGNATURE_FLAGS {
    let mut deny = D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS;
    for (stage, flag) in [
        (D3D12_SHADER_VISIBILITY_VERTEX, D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS),
        (D3D12_SHADER_VISIBILITY_MESH, D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS),
        (D3D12_SHADER_VISIBILITY_PIXEL, D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS),
    ] {
        if !visible.contains(&stage) {
            deny |= flag;
        }
    }
    deny
}

/// A stage's translation: its program's quad mask variant, the one that reads
/// every table constant view through the lists, with `fallback` its own without
/// its replacement (upstream #6005), or its own.
fn translation(s: &Shader, quad: bool, lists: bool, fallback: bool) -> Option<&Translated> {
    if quad {
        s.quad_translated()
    } else if lists {
        s.lists_translated()
    } else if fallback {
        s.translate_unreplaced()
    } else {
        s.translated()
    }
}

/// Binds the descriptor-table parameters to the final range allocation.
/// Table parameters and ranges are appended in the same order; delaying this
/// pass until after range collection keeps every pointer stable without a Box
/// allocation for each one.
fn bind_descriptor_ranges(
    params: &mut [D3D12_ROOT_PARAMETER1],
    ranges: &[D3D12_DESCRIPTOR_RANGE1],
) -> bool {
    let mut remaining = ranges.iter();
    for param in params {
        if param.ParameterType != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE {
            continue;
        }
        let Some(range) = remaining.next() else {
            return false;
        };
        param.Anonymous = D3D12_ROOT_PARAMETER1_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                NumDescriptorRanges: 1,
                pDescriptorRanges: range,
            },
        };
    }
    remaining.next().is_none()
}

/// The root parameters of `stages`' bindings, the ranges their tables point at
/// (alive until the root signature is made) and the stages bound. Past 64 dwords
/// the stages with root SRVs of table constant views read those through the
/// lists instead, as before they had them: a pipeline that fit then still fits.
#[cfg(test)]
fn bindings(
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool)],
    is_amd: bool,
) -> Option<(Vec<D3D12_ROOT_PARAMETER1>, Vec<D3D12_DESCRIPTOR_RANGE1>, Vec<Stage>)> {
    bindings_falling(stages, &[], is_amd)
}

/// [`bindings`] with the stages `fallbacks` names running their program's own translation
/// in place of a replacement's (upstream #6005; missing entries: false).
fn bindings_falling(
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool)],
    fallbacks: &[bool],
    is_amd: bool,
) -> Option<(Vec<D3D12_ROOT_PARAMETER1>, Vec<D3D12_DESCRIPTOR_RANGE1>, Vec<Stage>)> {
    let made = bindings_as_falling(stages, &vec![false; stages.len()], fallbacks, is_amd)?;
    if root_dwords(&made.0) <= 64 || made.2.iter().all(|s| s.plan.direct.is_empty()) {
        return Some(made);
    }
    // PERF-PORT-1: a stage moves to the lists only where it has a translation through them; our
    // mesh variants (64/64, split) have none (`super::decl64_shader`, `super::split_shader`) and
    // keep their root views, so the other stages can still bring the pipeline within 64 dwords.
    let promoted: Vec<bool> = made
        .2
        .iter()
        .zip(stages)
        .map(|(b, &(s, _, quad))| !b.plan.direct.is_empty() && (quad || s.lists_translated().is_some()))
        .collect();
    if !promoted.contains(&true) {
        return Some(made);
    }
    // How often a pipeline gives up its stages' root SRVs of table constant views (the
    // number that says whether a cheaper overflow than the lists is worth having).
    static FALLBACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let direct: usize = made.2.iter().map(|s| s.plan.direct.len()).sum();
    tracing::debug!(dwords = root_dwords(&made.0), direct, pipelines = n, "host root signature: past 64 dwords, constant views read through the lists");
    bindings_as_falling(stages, &promoted, fallbacks, is_amd).or(Some(made))
}

/// [`bindings`] with the stages `lists` names reading through the lists.
#[cfg(test)]
fn bindings_as(
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool)],
    lists: &[bool],
    is_amd: bool,
) -> Option<(Vec<D3D12_ROOT_PARAMETER1>, Vec<D3D12_DESCRIPTOR_RANGE1>, Vec<Stage>)> {
    bindings_as_falling(stages, lists, &[], is_amd)
}

/// [`bindings_as`] with [`bindings_falling`]'s `fallbacks`.
fn bindings_as_falling(
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool)],
    lists: &[bool],
    fallbacks: &[bool],
    is_amd: bool,
) -> Option<(Vec<D3D12_ROOT_PARAMETER1>, Vec<D3D12_DESCRIPTOR_RANGE1>, Vec<Stage>)> {
    let fell = |k: usize| fallbacks.get(k).copied().unwrap_or(false);
    // The root signature the translated shaders' bindings define.
    let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
    let mut ranges: Vec<D3D12_DESCRIPTOR_RANGE1> = Vec::new();
    let mut bound = Vec::new();
    // (perf/one3's, kept by PERF-PORT-1:) on AMD, place every stage's user-data root constants
    // ahead of all root views so hot per-draw constants stay in the first user-data SGPRs
    // instead of spilling behind another stage's descriptors.
    let user_data = if constants_first(is_amd) {
        let wanted = stages
            .iter()
            .zip(lists)
            .enumerate()
            .map(|(k, (&(shader, visibility, quad), &lists))| {
                Some((translation(shader, quad, lists, fell(k))?.host.user_data_dwords(), visibility))
            })
            .collect::<Option<Vec<_>>>()?;
        hoist_user_data(&mut params, &wanted)
    } else {
        vec![None; stages.len()]
    };
    for (k, (&(shader, visibility, quad), &lists)) in stages.iter().zip(lists).enumerate() {
        let fallback = fell(k);
        let translated = translation(shader, quad, lists, fallback)?;
        let t = &translated.host;
        let mut stage = Stage {
            shader: shader.clone(),
            user_data: user_data[k],
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            static_views: Vec::new(),
            walks_listed: !t.root_srvs.iter().any(|&s| larp_shader::emit::sites::is_rtas_slot(s))
                && u64::from_str_radix(&shader.hash, 16).is_ok_and(larp_shader::emit::sites::listed),
            heap_structures: !fallback && crate::shader_replace::heap_structures(&shader.hash),
            quad,
            lists,
            fallback,
            plan: Plan::of(translated),
            reach: std::sync::atomic::AtomicU8::new(0),
        };
        let dwords = t.user_data_dwords();
        if dwords > 0 && stage.user_data.is_none() {
            stage.user_data = Some((params.len() as u32, dwords));
            params.push(user_data_param(dwords, visibility));
        }
        for (slots, kind, out) in [
            (
                &t.root_cbvs,
                D3D12_ROOT_PARAMETER_TYPE_CBV,
                &mut stage.root_cbvs,
            ),
            (
                &t.root_srvs,
                D3D12_ROOT_PARAMETER_TYPE_SRV,
                &mut stage.root_srvs,
            ),
            (
                &t.root_uavs,
                D3D12_ROOT_PARAMETER_TYPE_UAV,
                &mut stage.root_uavs,
            ),
        ] {
            for &slot in slots {
                let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                // A one-view table: the title's root UAVs, a view of
                // the buffer's host copy whose size bounds the shader's
                // writes, and our table lists (`SLOT_TABLES`), which the
                // view of the scratch chunk bounds. Everything else is a
                // root descriptor: the title's root SRVs and constant
                // views, at their bytes in the host copy
                // (`crate::draw`), and ours (the tables of strides and
                // of raw view shifts, the directory of title memory by
                // address and its fault notes, ray tracing's).
                let tabled = if uav {
                    !(slot == larp_shader::emit::SLOT_FAULTS
                        || slot == larp_shader::emit::SLOT_PREPASS
                        || slot == larp_shader::emit::sites::SLOT_RT_COUNTS
                        || crate::rt::is_positions_slot(slot))
                } else {
                    kind == D3D12_ROOT_PARAMETER_TYPE_SRV && slot == larp_shader::emit::SLOT_TABLES
                };
                if tabled {
                    ranges.push(D3D12_DESCRIPTOR_RANGE1 {
                        RangeType: if uav {
                            D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                        } else {
                            D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                        },
                        NumDescriptors: 1,
                        BaseShaderRegister: u32::from(slot),
                        RegisterSpace: ROOT_CBV_SPACE,
                        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                            | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                        OffsetInDescriptorsFromTableStart: 0,
                    });
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                NumDescriptorRanges: 1,
                                pDescriptorRanges: std::ptr::null(),
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                    continue;
                }
                out.push((slot, params.len() as u32));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: kind,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: root_descriptor_flags(kind, slot),
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
        }
        // STATICVIEW-1: a one-view table a static view, `t<reg>` or `u<reg>` in its space (none
        // with the switch off).
        for &sv in &t.static_views {
            ranges.push(D3D12_DESCRIPTOR_RANGE1 {
                RangeType: if sv.uav { D3D12_DESCRIPTOR_RANGE_TYPE_UAV } else { D3D12_DESCRIPTOR_RANGE_TYPE_SRV },
                NumDescriptors: 1,
                BaseShaderRegister: u32::from(sv.reg),
                RegisterSpace: larp_shader::emit::STATIC_VIEW_SPACE,
                Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                OffsetInDescriptorsFromTableStart: 0,
            });
            stage.static_views.push((sv, params.len() as u32));
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 { NumDescriptorRanges: 1, pDescriptorRanges: std::ptr::null() },
                },
                ShaderVisibility: visibility,
            });
        }
        bound.push(stage);
    }
    if !bind_descriptor_ranges(&mut params, &ranges) {
        tracing::warn!("host root signature: descriptor range count mismatch");
        return None;
    }
    Some((params, ranges, bound))
}

/// The dwords `params` take of a root signature (D3D12 allows 64): a table
/// one, a root view two, root constants their count.
fn root_dwords(params: &[D3D12_ROOT_PARAMETER1]) -> u32 {
    params
        .iter()
        .map(|p| match p.ParameterType {
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => 1,
            // SAFETY: the member of the union a parameter of that type has.
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => unsafe { p.Anonymous.Constants.Num32BitValues },
            _ => 2,
        })
        .sum()
}

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
    deny: D3D12_ROOT_SIGNATURE_FLAGS,
) -> windows::core::Result<(ID3D12RootSignature, Vec<u8>)> {
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
                    | deny,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("host root signature: not serialized: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        Ok((cached_root(device, bytes)?, bytes.to_vec()))
    }
}

/// A root signature shared by every host pipeline whose serialized root
/// signature is the same. Made once, never changed after, and only read:
/// D3D12 root signatures are free-threaded immutable objects (as `make`'s
/// `Pending` relies on), and the binding marks the interface `Send + Sync`.
struct SharedRoot(ID3D12RootSignature);

/// The root signature `device` makes of the serialized `bytes`, made once
/// per device and bytes: many title pipelines translate to the same few
/// root signatures, and the host makes each anew otherwise. A failure is
/// not kept. Keyed by the device's address as well, so a second device (a
/// test's) never gets the first one's; the host itself makes one device for
/// the run (`crate::host::host`).
///
/// Keying by the raw address is sound although the map holds no reference
/// to the device itself: every root signature kept under an address is a
/// child of that device, and a D3D12 device child holds a reference on the
/// device that made it (`ID3D12DeviceChild::GetDevice` hands it back). The
/// entries are never removed, so a device with an entry here stays alive
/// for the process, and its address can never be freed and reused by
/// another device that would then be served the first one's root signatures.
fn cached_root(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    use windows::core::Interface;
    type Roots = HashMap<usize, HashMap<Vec<u8>, SharedRoot>>;
    static ROOTS: LazyLock<RwLock<Roots>> = LazyLock::new(Default::default);
    let raw = device.as_raw() as usize;
    if let Some(root) = ROOTS.read().unwrap_or_else(|e| e.into_inner()).get(&raw).and_then(|roots| roots.get(bytes)) {
        return Ok(root.0.clone());
    }
    // Made outside the lock: the driver may take a while.
    // PIPELINE-SPEED-1 (`LARP_PIPELINE_STAGE_TIMES`): off, no clock is read.
    let making = super::make::stagetimes::span(&super::make::stagetimes::ROOT);
    // SAFETY: `bytes` is a whole serialized root signature.
    let made: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, bytes)? };
    drop(making);
    let mut roots = ROOTS.write().unwrap_or_else(|e| e.into_inner());
    // Another thread may have made the same one meanwhile: every caller
    // takes the one kept first.
    let kept = roots.entry(raw).or_default().entry(bytes.to_vec()).or_insert(SharedRoot(made));
    Ok(kept.0.clone())
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn borrowed_code_names_blobs_as_copied_code_did() {
        let vs: Vec<u8> = (0..4096u32).map(|i| (i * 31 % 251) as u8).collect();
        let ps: Vec<u8> = (0..777u32).map(|i| (i * 7 % 13) as u8).collect();
        // The copies the names were made of before: a stage's bytes out of
        // its description, none for an absent stage.
        let copied = |code: Option<&[u8]>| -> Vec<u8> {
            let desc = code.map_or(D3D12_SHADER_BYTECODE::default(), |c| D3D12_SHADER_BYTECODE {
                pShaderBytecode: c.as_ptr().cast(),
                BytecodeLength: c.len(),
            });
            if desc.pShaderBytecode.is_null() {
                return Vec::new();
            }
            // SAFETY: points at `code`, alive here.
            unsafe { std::slice::from_raw_parts(desc.pShaderBytecode.cast::<u8>(), desc.BytecodeLength) }.to_vec()
        };
        let root = [9u8, 8, 7];
        let gs = [5u8; 33];
        for (kind, code, state) in [
            ("compute", vec![Some(&vs[..])], ""),
            ("graphics", vec![Some(&vs[..]), Some(&ps[..])], "state"),
            ("graphics", vec![Some(&vs[..]), None], "state"),
            ("mesh triangles", vec![Some(&ps[..]), Some(&vs[..])], "mesh state"),
        ] {
            let borrowed: Vec<&[u8]> = code.iter().map(|c| c.unwrap_or(&[])).collect();
            let copies: Vec<Vec<u8>> = code.iter().map(|&c| copied(c)).collect();
            let copies: Vec<&[u8]> = copies.iter().map(|c| &c[..]).collect();
            assert_eq!(
                super::super::blobs::name(kind, &root, &borrowed, state),
                super::super::blobs::name(kind, &root, &copies, state),
                "{kind}"
            );
            let mut with_gs = borrowed.clone();
            with_gs.push(&gs);
            let mut copies_gs = copies.clone();
            copies_gs.push(&gs);
            assert_eq!(
                super::super::blobs::name(kind, &root, &with_gs, state),
                super::super::blobs::name(kind, &root, &copies_gs, state),
            );
        }
        assert!(code_slice(None).is_empty());
    }

    /// A serialized root signature with `constants` root constants.
    fn serialized_root(constants: u32) -> Vec<u8> {
        let param = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: constants },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumParameters: 1, pParameters: &param, ..Default::default() },
            },
        };
        let mut blob: Option<ID3DBlob> = None;
        // SAFETY: the description points at `param`, alive here.
        unsafe {
            D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).expect("serialized");
            let blob = blob.expect("blob");
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec()
        }
    }

    #[test]
    #[ignore = "requires a D3D12 hardware adapter and WARP"]
    fn root_signatures_and_device2_are_kept_per_device() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        use windows::core::Interface;
        let device = |adapter: Option<&windows::core::IUnknown>| {
            let mut device: Option<ID3D12Device> = None;
            // SAFETY: a plain device creation.
            unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut device) }.expect("device");
            device.expect("device")
        };
        let hardware = device(None);
        // SAFETY: plain DXGI calls.
        let warp: IDXGIAdapter = unsafe { CreateDXGIFactory1::<IDXGIFactory4>().expect("factory").EnumWarpAdapter() }
            .expect("WARP");
        let warp = device(Some(&warp.cast().expect("IUnknown")));
        // vkd3d-proton (larp under Wine) hands back the hardware device for
        // the WARP adapter, so there is no second device to compare with.
        let two_devices = hardware.as_raw() != warp.as_raw();
        if !two_devices {
            eprintln!("WARP gave the hardware device itself; the cross-device checks are skipped");
        }

        let (four, eight) = (serialized_root(4), serialized_root(8));
        let a = cached_root(&hardware, &four).expect("made");
        let b = cached_root(&hardware, &four).expect("kept");
        assert_eq!(a.as_raw(), b.as_raw(), "one root signature per device and bytes");
        assert_ne!(a.as_raw(), cached_root(&hardware, &eight).expect("made").as_raw());
        if two_devices {
            let w = cached_root(&warp, &four).expect("made on WARP");
            assert_ne!(a.as_raw(), w.as_raw(), "another device makes its own");
            assert_eq!(
                w.as_raw(),
                cached_root(&warp, &four).expect("kept").as_raw()
            );
        }
        assert!(cached_root(&hardware, b"not a root signature").is_err());
        assert!(cached_root(&hardware, b"not a root signature").is_err(), "a failure is not kept");

        let first = device2(&hardware).expect("ID3D12Device2");
        assert!(std::ptr::eq(first, device2(&hardware).expect("kept")));
        if two_devices {
            assert!(device2(&warp).is_none(), "another device asks afresh");
        }
    }
}

#[cfg(test)]
mod quad_mask_tests {
    use super::*;

    /// A state that takes the quad mask: depth test on, depth format 20
    /// (`DXGI_FORMAT_D32_FLOAT_S8X24_UINT`), triangles, one sample.
    fn eligible() -> GraphicsState {
        let mut g = GraphicsState::default();
        g.depth.DepthEnable = true.into();
        g.depth_format = DXGI_FORMAT(20);
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(3);
        g.samples.Count = 1;
        g
    }

    #[test]
    fn takes_quad_mask_accepts_depth_tested_single_sample_triangles() {
        assert!(eligible().takes_quad_mask());
    }

    #[test]
    fn takes_quad_mask_rejects_each_other_case() {
        let mut g = eligible();
        g.depth.DepthEnable = false.into();
        assert!(!g.takes_quad_mask(), "depth test off");

        let mut g = eligible();
        g.depth_format = DXGI_FORMAT(40); // D32_FLOAT
        assert!(!g.takes_quad_mask(), "other depth format");
        g.depth_format = DXGI_FORMAT(0);
        assert!(!g.takes_quad_mask(), "no depth format");

        for topology in [0, 1, 2, 4] {
            let mut g = eligible();
            g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(topology);
            assert!(!g.takes_quad_mask(), "topology type {topology}");
        }

        for count in [2, 4, 8] {
            let mut g = eligible();
            g.samples.Count = count;
            assert!(!g.takes_quad_mask(), "{count} samples");
        }
    }

    /// `LARP_EXPORT_HALF`: the targets the pixel program rounds for: fixed point up to 10 bits
    /// always, floats, 16-bit fixed-point and integer ones never, blended or not; a target past
    /// the pipeline's count is not looked at.
    #[test]
    fn half_form_rounding_follows_the_formats() {
        let of = |formats: &[DXGI_FORMAT], blended: &[usize]| {
            let mut g = GraphicsState::default();
            g.targets.NumRenderTargets = formats.len() as u32;
            g.targets.RTFormats[..formats.len()].copy_from_slice(formats);
            g.blend.IndependentBlendEnable = true.into();
            for &i in blended {
                g.blend.RenderTarget[i].BlendEnable = true.into();
            }
            let r = g.half_form_rounding();
            (r.cut, r.half)
        };
        let (rgba8, rgb10, half, float, r16) = (
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            DXGI_FORMAT_R16_UNORM,
        );
        assert_eq!(of(&[rgba8, half, rgb10, float, r16], &[]), (0b00101, 0));
        assert_eq!(of(&[half, rgba8, DXGI_FORMAT_R11G11B10_FLOAT, rgb10], &[0, 1, 2]), (0b1010, 0));
        assert_eq!(of(&[float, r16, DXGI_FORMAT_R8G8B8A8_UINT, DXGI_FORMAT_R16G16_UNORM], &[0, 1, 2, 3]), (0, 0));
        assert_eq!(of(&[], &[0]), (0, 0));
        // two sources into target 0
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = rgba8;
        g.blend.RenderTarget[0].BlendEnable = true.into();
        g.blend.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC1_COLOR;
        assert_eq!(g.half_form_rounding().cut, 0b11);
        // (off unless set)
        assert!(larp_shader::emit::ports::export_half() || g.export_rounding().is_none());
    }

    /// A pipeline's rounded pixel program: one for a program and rounding, its own translations
    /// not the program's; none for no rounding, another stage or a variant.
    #[test]
    fn a_rounded_shader_is_one_for_its_rounding() {
        let base = |stage, hash: &str| {
            Arc::new(Shader {
                stage,
                hash: hash.to_owned(),
                container: crate::pipeline::bytes::ShaderBytes::from_vec(b"rounded shader test".to_vec()),
                builder: OnceLock::new(),
                translated: OnceLock::from(None),
                quad: OnceLock::new(),
                lists: OnceLock::new(),
                unreplaced: OnceLock::new(),
                rounding: Default::default(),
            })
        };
        let (a, b) = (ExportRounding { cut: 1, half: 0 }, ExportRounding { cut: 0, half: 1 });
        let ps = base("pixel", "0123456789abcdef");
        let one = super::super::rounded_once(&ps, a);
        assert!(Arc::ptr_eq(&one, &super::super::rounded_once(&ps, a)));
        assert!(!Arc::ptr_eq(&one, &super::super::rounded_once(&ps, b)), "must fail: two roundings, one translation");
        assert!(one.hash == ps.hash && one.rounding == a && one.translated.get().is_none());
        assert!(super::super::rounded_shader(&ps, ExportRounding::default()).is_none());
        assert!(super::super::rounded_shader(&one, a).is_none());
        assert!(super::super::rounded_shader(&base("vertex", "0123456789abcdef"), a).is_none());
        assert!(super::super::rounded_shader(&base("pixel", "0123456789abcdef-spec"), a).is_none());
    }

    /// `effect_like`: blended, depth-tested, no depth write, triangles. Each condition
    /// flipped alone leaves it out (the planted must-fails), and the default state (opaque,
    /// writing depth, no topology) is never an effect.
    #[test]
    fn effect_like_needs_blend_depth_test_and_no_depth_write() {
        let effect = || {
            let mut g = eligible();
            g.blend.RenderTarget[0].BlendEnable = true.into();
            g.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
            g
        };
        assert!(effect().effect_like());
        let mut g = effect();
        g.blend.RenderTarget[0].BlendEnable = false.into();
        assert!(!g.effect_like(), "opaque");
        let mut g = effect();
        g.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        assert!(!g.effect_like(), "writes depth");
        let mut g = effect();
        g.depth.DepthEnable = false.into();
        assert!(!g.effect_like(), "no depth test: interface or full-screen pass");
        for topology in [0, 1, 2, 4] {
            let mut g = effect();
            g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(topology);
            assert!(!g.effect_like(), "topology type {topology}");
        }
        assert!(!GraphicsState::default().effect_like());
    }

    #[test]
    fn the_default_state_does_not_take_the_quad_mask() {
        // Topology undefined and no depth format: not prewarmed.
        assert!(!GraphicsState::default().takes_quad_mask());
    }
}

#[cfg(test)]
mod direct_tests {
    use super::*;
    use larp_shader::emit::{DirectConstant, SLOT_DIRECT_BASE, SLOT_TABLES};
    use larp_shader::{ResourceType, UsedResource};

    #[test]
    fn root_dwords_count_constants_tables_and_root_views() {
        let param = |kind, values| D3D12_ROOT_PARAMETER1 {
            ParameterType: kind,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: values },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let params = [
            param(D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, 8),
            param(D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, 0),
            param(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            param(D3D12_ROOT_PARAMETER_TYPE_CBV, 0),
            param(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ];
        assert_eq!(root_dwords(&params), 8 + 1 + 2 + 2 + 2);
    }

    /// A stage's plan keeps its root SRVs of table constant views, and names
    /// their entries in no table's list: a table read only so has none.
    #[test]
    fn a_plan_lists_no_entry_read_through_a_root_srv_of_its_own() {
        let used = |slot, dwords, kind| UsedResource {
            kind,
            root: larp_shader::RootType::Table,
            table_offset_dwords: dwords,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: slot,
            slot,
        };
        let mut host = larp_shader::emit::host::stub_ps();
        let d = DirectConstant { root_slot: SLOT_DIRECT_BASE, table_param: 1, entry: 2, end: 48 };
        host.root_srvs = vec![SLOT_TABLES, SLOT_DIRECT_BASE];
        host.direct_constants = vec![d];
        let t = Translated {
            host,
            used: vec![used(1, 0, ResourceType::Srv), used(1, 16, ResourceType::Cbv), used(2, 16, ResourceType::Cbv)],
            stores: false,
            stores_by_address: false,
            stores_images: false,
            threads: None,
            replaced: false,
            replaced_by: None,
            code: None,
        };
        let plan = Plan::of(&t);
        assert_eq!(plan.direct, [d]);
        assert!(plan.lists);
        assert_eq!(plan.tables.iter().map(|t| t.slot).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(plan.tables[0].named, [Some(ResourceType::Srv)]);
        assert_eq!(plan.tables[1].named, [None, None, Some(ResourceType::Cbv)]);
        // Read through its root SRV alone: no table to list.
        let mut t = t;
        t.used.retain(|u| u.slot == 1 && u.kind == ResourceType::Cbv);
        t.host.root_srvs = vec![SLOT_DIRECT_BASE];
        let plan = Plan::of(&t);
        assert!(!plan.lists && plan.tables.is_empty() && plan.table_used.is_empty());
        assert_eq!(plan.direct, [d]);
    }

    /// A stage of 40 dwords beside one whose root SRVs of table constant views
    /// take 30 passes 64: that one reads them through the lists instead, as
    /// before they had root SRVs, and the pipeline fits. One that fits keeps them.
    #[test]
    fn stages_past_64_dwords_read_their_constant_views_through_the_lists() {
        let translated = |host| {
            let cell = OnceLock::new();
            let _ = cell.set(Some(Translated {
                host,
                used: Vec::new(),
                stores: false,
                stores_by_address: false,
                stores_images: false,
                threads: None,
                replaced: false,
                replaced_by: None,
                code: None,
            }));
            cell
        };
        let shader = |stage, host, lists| {
            Arc::new(Shader {
                stage,
                hash: stage.to_owned(),
                container: crate::pipeline::bytes::ShaderBytes::default(),
                builder: OnceLock::new(),
                translated: translated(host),
                quad: OnceLock::new(),
                lists: translated(lists),
                unreplaced: OnceLock::new(),
                rounding: Default::default(),
            })
        };
        let user_data = |dwords: u32| {
            let mut s = larp_shader::emit::host::stub_ps();
            s.user_data = vec![larp_shader::emit::UserData {
                index: dwords - 1,
                slot: 0,
                root: larp_shader::RootType::Constants,
                dword: dwords - 1,
            }];
            s
        };
        let mut promoted = larp_shader::emit::host::stub_ps();
        promoted.root_srvs = (0..15).map(|k| SLOT_DIRECT_BASE + k).collect();
        promoted.direct_constants = (0..15)
            .map(|k| DirectConstant { root_slot: SLOT_DIRECT_BASE + k, table_param: 0, entry: u32::from(k), end: 16 })
            .collect();
        let mut lists = larp_shader::emit::host::stub_ps();
        lists.root_srvs = vec![SLOT_TABLES];
        let ps = shader("pixel", promoted, lists);

        let vs = shader("vertex", user_data(40), larp_shader::emit::host::stub_ps());
        let (params, _ranges, bound) =
            bindings(&[(&vs, D3D12_SHADER_VISIBILITY_VERTEX, false), (&ps, D3D12_SHADER_VISIBILITY_PIXEL, false)], false).expect("translated");
        assert_eq!(root_dwords(&params), 40 + 1);
        assert_eq!(bound.iter().map(|s| s.lists).collect::<Vec<_>>(), [false, true]);
        assert!(bound[1].plan.direct.is_empty() && bound[1].translated().host.root_srvs == [SLOT_TABLES]);

        let vs = shader("vertex", user_data(32), larp_shader::emit::host::stub_ps());
        let (params, _ranges, bound) =
            bindings(&[(&vs, D3D12_SHADER_VISIBILITY_VERTEX, false), (&ps, D3D12_SHADER_VISIBILITY_PIXEL, false)], false).expect("translated");
        assert_eq!(root_dwords(&params), 32 + 30);
        assert!(!bound[1].lists && bound[1].plan.direct.len() == 15);
    }

    /// A stage as `bindings` takes it, translated as `host` (no lists variant).
    fn stage_of(host: larp_shader::emit::HostShader) -> Arc<Shader> {
        let cell = OnceLock::new();
        let _ = cell.set(Some(Translated {
            host,
            used: Vec::new(),
            stores: false,
            stores_by_address: false,
            stores_images: false,
            threads: None,
            replaced: false,
            replaced_by: None,
            code: None,
        }));
        Arc::new(Shader {
            stage: "stage",
            hash: "stage".to_owned(),
            container: crate::pipeline::bytes::ShaderBytes::default(),
            builder: OnceLock::new(),
            translated: cell,
            quad: OnceLock::new(),
            lists: OnceLock::new(),
            unreplaced: OnceLock::new(),
            rounding: Default::default(),
        })
    }

    /// Upstream #6005 (its test makes pipelines on a device of its own, which our
    /// `HostPipeline::make` does not take): on the retry after a refusal, a replaced stage's
    /// root signature, plan and code come from its program's own translation, an unreplaced
    /// stage's stay, and the first build still takes the replacement.
    #[test]
    fn a_refused_replacement_is_bound_by_its_own_translation() {
        let made = |dxil: u8, dwords: u32, replaced| {
            let mut host = larp_shader::emit::host::stub_ps();
            host.dxil = vec![dxil];
            host.user_data = (0..dwords)
                .map(|i| larp_shader::emit::UserData { index: i, slot: 0, root: larp_shader::RootType::Constants, dword: i })
                .collect();
            Translated {
                host,
                used: Vec::new(),
                stores: false,
                stores_by_address: false,
                stores_images: false,
                threads: None,
                replaced,
                replaced_by: None,
                code: None,
            }
        };
        let vs = Shader::for_test("vertex", "0000000000000001", made(1, 2, false), None);
        let ps = Shader::for_test("pixel", "0000000000000002", made(2, 3, true), Some(made(3, 7, false)));
        // Only a replaced program has a translation to fall back to.
        assert!(vs.translate_unreplaced().is_none() && vs.unreplaced.get().is_none());
        let own = ps.translate_unreplaced().expect("made");

        let stages = [(&vs, D3D12_SHADER_VISIBILITY_VERTEX, false), (&ps, D3D12_SHADER_VISIBILITY_PIXEL, false)];
        let (first, _, bound) = bindings_falling(&stages, &[false, false], false).expect("translated");
        assert!(bound.iter().all(|s| !s.fallback) && bound[1].translated().replaced);
        let (retry, _, bound) = bindings_falling(&stages, &[false, true], false).expect("translated");
        assert!(std::ptr::eq(bound[1].translated(), own) && bound[1].fallback);
        assert_eq!((bound[0].fallback, bound[0].translated().host.dxil[0]), (false, 1));
        assert!(!bound[1].heap_structures);
        assert_eq!(root_dwords(&retry), root_dwords(&first) + 4, "the root signature is the own translation's");

        // The made pixel stage of a quad mask variant takes its inputs from the same translation.
        assert_eq!(super::super::quad_mask_source(&ps, false).expect("made").host.dxil, [2]);
        assert_eq!(super::super::quad_mask_source(&ps, true).expect("made").host.dxil, [3]);

        assert!(should_retry_without_replacement(true, true));
        assert!(!should_retry_without_replacement(false, true) && !should_retry_without_replacement(true, false));
    }

    #[test]
    fn descriptor_ranges_are_bound_after_vector_growth() {
        use windows::Win32::Graphics::Direct3D12::*;

        let range = |slot| D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: slot,
            RegisterSpace: 0,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
            OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
        };
        let table = |visibility| D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: std::ptr::null(),
                },
            },
            ShaderVisibility: visibility,
        };

        // Force a vector reallocation before binding any pointers.
        let mut ranges = Vec::with_capacity(1);
        ranges.push(range(2));
        ranges.push(range(5));
        ranges.push(range(7));
        let mut params = vec![
            table(D3D12_SHADER_VISIBILITY_ALL),
            super::user_data_param(4, D3D12_SHADER_VISIBILITY_VERTEX),
            table(D3D12_SHADER_VISIBILITY_PIXEL),
            table(D3D12_SHADER_VISIBILITY_MESH),
        ];

        assert!(super::bind_descriptor_ranges(&mut params, &ranges));
        for (param_index, range_index, slot) in [(0, 0, 2), (2, 1, 5), (3, 2, 7)] {
            // SAFETY: the parameter type is a descriptor table.
            let table = unsafe { params[param_index].Anonymous.DescriptorTable };
            assert_eq!(table.NumDescriptorRanges, 1);
            assert_eq!(table.pDescriptorRanges, &ranges[range_index] as *const _);
            // SAFETY: the pointer was bound to this live range vector above.
            assert_eq!(
                unsafe { (*table.pDescriptorRanges).BaseShaderRegister },
                slot
            );
        }

        let mut missing = [table(D3D12_SHADER_VISIBILITY_ALL)];
        assert!(!super::bind_descriptor_ranges(&mut missing, &[]));
        let mut extra = [super::user_data_param(4, D3D12_SHADER_VISIBILITY_ALL)];
        assert!(!super::bind_descriptor_ranges(&mut extra, &ranges[..1]));
    }

    /// The host lays out no stage in more dwords than the translator's bound
    /// (`larp_shader::emit::root_dwords_bound`), and any two graphics stages within the
    /// translator's budget fit one root signature with no fallback to the lists: the
    /// translator's rule and budget are pinned to the host's layout and its 64 dwords.
    #[test]
    fn stages_within_the_translators_budget_fit_together() {
        use larp_shader::emit::{DIRECT_BUDGET_GRAPHICS, MAX_DIRECT_SLOTS, ROOT_DWORDS, SLOT_FAULTS, UserData};
        let mut stages = Vec::new();
        for user in (0..=DIRECT_BUDGET_GRAPHICS).step_by(4) {
            for direct in 0..=MAX_DIRECT_SLOTS {
                for lists in [false, true] {
                    for uavs in [&[][..], &[SLOT_FAULTS], &[1], &[1, SLOT_FAULTS]] {
                        let mut s = larp_shader::emit::host::stub_ps();
                        if user > 0 {
                            s.user_data =
                                vec![UserData { index: user - 1, slot: 0, root: larp_shader::RootType::Constants, dword: user - 1 }];
                        }
                        s.root_srvs = lists.then_some(SLOT_TABLES).into_iter().chain((0..direct).map(|k| SLOT_DIRECT_BASE + k)).collect();
                        s.direct_constants = (0..direct)
                            .map(|k| DirectConstant { root_slot: SLOT_DIRECT_BASE + k, table_param: 0, entry: u32::from(k), end: 16 })
                            .collect();
                        s.root_uavs = uavs.to_vec();
                        if s.root_dwords_bound() <= DIRECT_BUDGET_GRAPHICS {
                            stages.push((s.root_dwords_bound(), stage_of(s)));
                        }
                    }
                }
            }
        }
        assert!(stages.len() > 100, "{} stages", stages.len());
        for (bound, s) in &stages {
            let (params, _, _) = bindings_as(&[(s, D3D12_SHADER_VISIBILITY_PIXEL, false)], &[false], false).expect("translated");
            assert!(root_dwords(&params) <= *bound, "host {} > bound {bound}", root_dwords(&params));
        }
        for (_, a) in &stages {
            for (_, b) in &stages {
                let pair = [(a, D3D12_SHADER_VISIBILITY_VERTEX, false), (b, D3D12_SHADER_VISIBILITY_PIXEL, false)];
                let (params, _, bound) = bindings(&pair, false).expect("translated");
                assert!(root_dwords(&params) <= ROOT_DWORDS, "{} dwords", root_dwords(&params));
                assert!(bound.iter().all(|s| !s.lists), "fell back to the lists within the budget");
            }
        }
    }
}
