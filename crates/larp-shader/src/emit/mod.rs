//! DXIL emission (decision 0003, step 3): a console vertex, pixel, compute
//! or mesh shader as a PC DXIL container (SM 6.6) that host D3D12 accepts.
//! Compute shaders keep the console's thread-group size; one that depends
//! on the lane layout (cross-lane operations) declares the console's wave
//! size (`WaveSize`), so the host device must support it.
//!
//! What the host binds for a translated shader ([`HostShader`]):
//!
//! * **User data** at `b0, space 0` (32-bit root constants or a constant
//!   buffer, per stage): dword `index` holds a root parameter's value, as
//!   [`UserData`] lists. A root-constant dword is the constant. A view
//!   table (CBV/SRV/UAV) is the byte offset of its list in
//!   `t<`[`SLOT_TABLES`]`>` times 8 (below); a sampler table is the byte
//!   offset of its first descriptor in its heap, the descriptor index times
//!   16 (the console's descriptor size). The code adds offsets in the
//!   console's units (32 bytes a view descriptor, 16 a sampler). The heap
//!   bases of dynamic resources are 0 and not listed.
//! * **Descriptors** through SM 6.6 `ResourceDescriptorHeap[]` and
//!   `SamplerDescriptorHeap[]`. The root signature needs
//!   `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and `SAMPLER_HEAP_DIRECTLY_INDEXED`.
//!   - A view descriptor loaded through a root parameter of type `Table` is
//!     the view at the heap slot the host wrote in dword (address / 32) of
//!     the raw buffer `t<`[`SLOT_TABLES`]`>` in [`ROOT_CBV_SPACE`] (listed
//!     in [`HostShader::root_srvs`]): the stage's lists of host view slots,
//!     one per view table.
//!   - A table's constant view is no descriptor of its own: the dword of
//!     its list says where its constants lie, in the raw view of the title
//!     memory the card reads in place ([`heap_view_slot`], by offset:
//!     [`CONSTANTS_IN_HEAP`]) or at the start of a raw view the host made
//!     for them, and the scalar loads of the console code read raw bytes
//!     there.
//!   - A sampler descriptor through a table, and any descriptor through the
//!     heap itself (root types `ResourceHeap`, `SamplerHeap`: an index the
//!     program computes), is at the index the console address gives: the
//!     host heaps keep the title's order for the title's own slots. A
//!     computed view index is clamped to [`view_title_limit`], the null
//!     slot that ends the title's slots in the host heap.
//! * **Immediate samplers** as static samplers `s<n>, space 0`, `n` the
//!   position in [`HostShader::samplers`] (the console sampler words) and
//!   [`HostShader::static_samplers`] (the same decoded into a D3D12 static
//!   sampler description). Comparison sampling: an
//!   immediate sampler it uses has a comparison filter there (bit 0x80);
//!   a heap sampler it uses must be a comparison sampler on the host.
//! * **Root CBVs and root SRVs** (raw buffers) as root descriptors
//!   `b<i>` / `t<i>` in [`ROOT_CBV_SPACE`], `i` the title's root parameter
//!   index ([`HostShader::root_cbvs`], [`HostShader::root_srvs`]); the
//!   address the title sets is the buffer's.
//! * **Vertex fetch**. The title's mesh and
//!   vertex programs fetch vertices themselves with typed-format loads
//!   (`tbuffer_load_format_*`): the format (8_8_8_8 unorm, 16_16 snorm,
//!   2_10_10_10 unorm, 8_8_8_8 and 16_16_16_16 uint...) is in the
//!   instruction, so the translation reads raw bytes and converts them
//!   itself. Their descriptors are built around a root SRV (stride 1, no
//!   record limit): the host binds the root SRV `t<slot>` above with the
//!   address the title sets, nothing more. The vertex index, the stride
//!   and the attribute offset are the shader's own arithmetic on data in
//!   that buffer (per-stream headers), not descriptor fields.
//! * **Buffer views in the heap** are declared by how the shader reads
//!   them: raw (ByteAddressBuffer) for dword loads and stores, atomics and
//!   typed-format loads without an index; structured with the used-resource
//!   entry's stride when indexed; typed with four 32-bit float channels for
//!   `buffer_load_format_*` and `buffer_store_format_*`. The host's view at
//!   that index must be of that kind and start at the console descriptor's
//!   base address (raw: `R32_TYPELESS` with the raw flag), whatever kind the
//!   title's view description says. Typed-format loads from heap
//!   descriptors (1,024 world compute programs, ray-tracing material
//!   resolves) read raw views this way.
//!
//! * **Texture atomics** use a scalar integer UAV. The host binds R32_UINT
//!   for 32-bit operations and R32G32_UINT for 64-bit operations. The latter
//!   require SM 6.6 atomic support on typed and descriptor-heap resources.
//!
//! Entry points: [`translate`] (container bytes as the title passes them
//! at pipeline creation → [`HostShader`]), [`emit`] (the same with the
//! earlier stages already run). The root constants of each stage must
//! cover [`HostShader::user_data_dwords`]. Stability: these types and the
//! binding scheme are what pipeline creation builds on; changes are
//! announced.
//! * **Signatures** as the console container has them (same semantics,
//!   registers and masks), so the input layout and stage linking are the
//!   title's; pixel outputs are plain 32-bit values.
//! * **Mesh shaders** ([`HwStage::Ms`], `ms_6_6`): user data and
//!   descriptors as above (the root constants visible to the mesh stage);
//!   the pipeline is a mesh pipeline (pipeline-state stream, no input
//!   layout) with the title's pixel shader. The thread group is the
//!   console's in lanes (`[numthreads]` in the DXIL), the vertex and
//!   primitive maxima its own, triangles only, no wave size required. The
//!   console numbers groups in x only: the draw path passes the title's
//!   count as `DispatchMesh(x, 1, 1)`. Per-primitive outputs (`PSG1`) are
//!   the console's, without `SV_PrimitiveID` and `SV_CullPrimitive` (the
//!   console never exports them).
//! * **Rectangle lists** ([`rect_list_gs`], `gs_6_6`): the console draws a
//!   rectangle from three vertices; the host has no such topology. A
//!   pipeline the title makes for rectangles (topology type 19) gets a
//!   geometry shader of ours between the translated vertex and pixel
//!   shaders and draws triangle lists with the title's own vertex counts.
//!   It binds nothing.

mod alike;
mod bitcode;
/// Typed buffer accesses run on the host GPU (normalized codes, d16 data).
#[cfg(test)]
mod buffer_tests;
pub(crate) mod by_hash;
pub use by_hash::{code_key, glass_history, glass_rays, glass_rays_refused, reflection_program, reflection_quality, reflection_quality_refused, rules_for};
pub mod sites;
mod container;
mod counted;
#[cfg(any(feature = "host", all(test, windows)))]
pub mod host;
mod lower;
mod made;
mod mesh_bounds;
mod mesh_fp16;
pub mod mesh_repack;
mod mesh_split;
mod own_bits;
pub mod ports;
mod rect;
mod sampler;
mod shader;
/// STATICVIEW-1 (`LARP_STATIC_VIEW_PROMO`, `all` by default): reached only under [`static_view_promo`].
mod static_views;
mod threading;
pub mod validator;
mod wave;
pub mod xcost;
#[cfg(test)]
mod xcost_tests;
#[cfg(test)]
mod cache_key_tests;
#[cfg(test)]
mod ports_tests;
#[cfg(test)]
mod proven_tests;
#[cfg(test)]
mod exact_tests;
#[cfg(test)]
mod first_lane_tests;
/// COMPILE-SPEED-1: the root-view switches' neutral cache key over a whole book.
#[cfg(test)]
mod rv_key_tests;
#[cfg(all(test, windows))]
mod equiv_tests;
#[cfg(all(test, windows))]
mod water_tiles_tests;
#[cfg(all(test, windows))]
mod glass_cull_tests;
/// RT-SHIMMER-2: what the card does with the forms a replacement and a translation differ in.
#[cfg(all(test, windows))]
mod card_probe_tests;
/// TRANSLATOR-2: what a render target of fewer bits keeps of a 32-bit colour on this card.
#[cfg(all(test, windows))]
mod target_rounding_tests;
/// `LARP_SHADOW_HISTORY`: the distant sun shadow on the device, its history kept and restarted.
#[cfg(all(test, windows))]
mod shadow_history_tests;
/// DC-NATIVE-1: the native f8425d3c03df62a0 against the translation and the console's arithmetic.
#[cfg(all(test, windows))]
mod native_f8425d3c_tests;
/// DC-NATIVE-2: native GI gathers, probe resolve and tiled cascaded shadows against their translations.
#[cfg(all(test, windows))]
mod native_dc2_tests;
/// EXACT-PORTS: the same natives bit for bit.
#[cfg(all(test, windows))]
mod exact_native_tests;
/// VODKA-PORT-1: the four ported VODKA compute replacements against their translations (check mode).
#[cfg(all(test, windows))]
mod native_vodka_tests;
#[cfg(all(test, windows))]
mod occ_tests;
/// TRANSLATOR-CPU: translation CPU time, and the translations alike over a whole book.
#[cfg(test)]
mod xlate_cpu_tests;

use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootType};
use crate::{ShaderError, io, ir, resource, structure};

pub use sampler::StaticSampler;
pub use static_views::{Counts as StaticViewCounts, REASONS as STATIC_VIEW_REASONS};
pub use lower::{
    direct_alone, direct_buffers, direct_buffers_srv, direct_cbv, direct_cbv_shift, direct_views, host_float_bits, host_nvidia, host_uses_wave32, native_fp16_enabled, root_views, root_views_for_hash, root_views_listed,
    USER_TABLE_WORD, USER_TABLE_SHIFT, table_cuts, table_words_listed, view_shifts_listed,
    rv_free_begin, rv_free_end, rv_note_lowered, set_host_max_wave, set_host_native_fp16, set_host_nvidia,
};
pub use rect::rect_list_gs;
pub use shader::{
    BYTES_IN_HEAP, CONSTANTS_IN_HEAP, CONSTANTS_REACH, MEMORY_FAULTS, MEMORY_PAGES, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_FAULTS, SLOT_MEMORY, SHIFT_STRUCTURE, SLOT_SHIFTS, SLOT_STRIDES,
    SLOT_STRIDES_COUNT, SLOT_TABLES, SLOT_DIRECT_BASE, MAX_DIRECT_SLOTS, is_direct_constant_slot, DirectPlan, DirectSource, direct_plan, USER_DATA_SPACE, USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_REFLECTIONS, REFLECTION_FRAME, REFLECTION_LAYER_SIZE, REFLECTION_OPAQUE_SIZE, REFLECTION_RATES, USER_ZERO,
    SLOT_PREPASS, USER_PREPASS_BASE, USER_PREPASS_LIMIT, USER_DIRECT_SHIFT, PREPASS_TABLE_AT, PREPASS_SLOTS, PREPASS_GROUPS, PREPASS_RECORDS_AT, PREPASS_PAGE_DWORDS, PREPASS_APRON_PAGES, PREPASS_MAX_DWORDS,
    USER_VIEW_ADDRESS, USER_VIEW_BIAS, VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS, heap_view_slot, set_view_heap_limit, set_view_title_limit, view_heap_limit, view_title_limit,
};
pub use shader::{LOOP_REPORT_ENTRIES, loop_report_read, loop_report_slot};

/// The loop limit without an override: 2^20.
pub const DEFAULT_LOOP_LIMIT: u32 = lower::LOOP_LIMIT;

/// The iteration count after which a translated loop is left, per lane and
/// per entry into the loop: [`DEFAULT_LOOP_LIMIT`].
///
/// With the `diagnostics` feature, `LARP_SHADER_LOOP_LIMIT` (decimal or
/// `0x` hex, at least 1) sets it instead. A loop that hits the limit in
/// every lane of a full-screen pass still runs for seconds (2^20 times a
/// 4K screen is about 10^13 iterations); a much lower limit shows whether
/// such loops are what makes a frame slow. The value is part of the
/// translation, so the shader cache must key on it (`larp-gpu`'s does).
pub fn loop_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        if cfg!(feature = "diagnostics") {
            parse_loop_limit(std::env::var("LARP_SHADER_LOOP_LIMIT").ok().as_deref())
        } else {
            lower::LOOP_LIMIT
        }
    })
}

/// Whether a lane stopped by the iteration limit ([`loop_limit`]) says so:
/// with the `diagnostics` feature and `LARP_LOOP_REPORT` set (not `0`),
/// the back edge that stops it stores the program's hash and the loop
/// header's console offset into the host's report buffer
/// ([`loop_report_slot`], `shader::Shader::report_loop`), and the host says
/// each loop once (`larp-gpu`'s `loopreport`). So one run names every
/// program whose loop ends at the limit and not by its own test: a
/// translation that does not end (a value two host waves do not share), or
/// a count read from data the host has not got. The store changes the
/// translation, so the switch is part of the shader cache's key
/// ([`crate::SWITCHES`]); a pixel program with it writes a view, which the
/// card may run without early depth tests.
pub fn loop_report() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("LARP_LOOP_REPORT").is_some_and(|v| v != "0")
    })
}

#[cfg(test)]
thread_local! {
    static TEST_LOOP_EXIT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_JOIN_EDGES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_LOOP_PLANT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Tests only: the planted wrong forms of [`loop_exit`] ([`PLANT_LOOP_EXIT`]: a folded branch
/// goes back while the count allows, whatever its own condition says) and [`join_edges`]
/// ([`PLANT_JOIN_EDGES`]: the first conditional branch whose empty edge block is left out has
/// its two sides swapped), the must-fail forms the device equivalence check must catch
/// (`equiv_tests::equiv_loop_switches_write_what_the_translation_writes`). Always 0 in a build.
pub(crate) fn loop_plant() -> u8 {
    #[cfg(test)]
    return TEST_LOOP_PLANT.get();
    #[cfg(not(test))]
    0
}
pub(crate) const PLANT_LOOP_EXIT: u8 = 1;
pub(crate) const PLANT_JOIN_EDGES: u8 = 2;

/// Tests: runs `f` with [`loop_plant`] = `plant` on this thread.
#[cfg(test)]
pub(crate) fn with_loop_plant<R>(plant: u8, f: impl FnOnce() -> R) -> R {
    let was = TEST_LOOP_PLANT.replace(plant);
    let r = f();
    TEST_LOOP_PLANT.set(was);
    r
}

/// Tests: runs `f` with [`loop_exit`] and [`join_edges`] set as given on this thread.
#[cfg(test)]
pub(crate) fn with_loop_switches<R>(loop_exit: bool, join_edges: bool, f: impl FnOnce() -> R) -> R {
    let was = (TEST_LOOP_EXIT.replace(Some(loop_exit)), TEST_JOIN_EDGES.replace(Some(join_edges)));
    let r = f();
    TEST_LOOP_EXIT.set(was.0);
    TEST_JOIN_EDGES.set(was.1);
    r
}

/// An on word (`1`, `on`, `true`, `yes`, any case) in `name`; unset or anything else is off.
fn switch_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| ["1", "on", "true", "yes"].iter().any(|w| v.trim().eq_ignore_ascii_case(w)))
}

/// [`static_view_promo`]: off.
pub const STATIC_VIEWS_OFF: u8 = 0;
/// [`static_view_promo`]: larp-more-better's floors (a compute program of at least 700
/// instructions with at least 12 views to promote).
pub const STATIC_VIEWS_GATED: u8 = 1;
/// [`static_view_promo`]: every compute program with a view to promote.
pub const STATIC_VIEWS_ALL: u8 = 2;

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`static_view_promo`], whatever the environment says.
    pub(crate) static TEST_STATIC_VIEWS: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// The form `LARP_STATIC_VIEW_PROMO` names: an on word (`1`, `on`, `true`, `yes`) the gated
/// form, `all` every program; none or anything else off (unset is `all`: [`static_view_promo`]).
pub fn static_view_form(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("all") => STATIC_VIEWS_ALL,
        Some(v) if ["1", "on", "true", "yes"].iter().any(|w| v.eq_ignore_ascii_case(w)) => STATIC_VIEWS_GATED,
        _ => STATIC_VIEWS_OFF,
    }
}

/// `LARP_STATIC_VIEW_PROMO` (STATICVIEW-1, launch, read once; `all` unless set since 21 Dec): port of
/// larp-more-better v0.8.0's static view promotion (GPL-3.0-or-later). A compute program's
/// typed views that it loads from one fixed table entry are declared as registers of their
/// own ([`StaticView`]), so the program no longer reads the entry's slot from its list and
/// picks the view from the heap by it. Off: no view is promoted, so every translation, its
/// root signature and its cache entry are as before the port.
pub fn static_view_promo() -> u8 {
    #[cfg(test)]
    if let Some(form) = TEST_STATIC_VIEWS.get() {
        return form;
    }
    static FORM: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *FORM.get_or_init(|| static_view_form(crate::word_or_default("LARP_STATIC_VIEW_PROMO").as_deref()))
}

/// Whether `emit/static_views.rs`'s code runs, for [`crate::switched_sources`].
pub fn static_view_code_runs() -> bool {
    static_view_promo() != STATIC_VIEWS_OFF
}

/// Tests: runs `f` with [`static_view_promo`] = `form` on this thread.
#[cfg(test)]
pub(crate) fn with_static_views<R>(form: u8, f: impl FnOnce() -> R) -> R {
    let was = TEST_STATIC_VIEWS.replace(Some(form));
    let r = f();
    TEST_STATIC_VIEWS.set(was);
    r
}

/// STATICVIEW-1: this run's translations' promotions so far ([`static_views::Counts`]); all
/// zero with the switch off.
pub fn static_view_counts() -> static_views::Counts {
    if static_view_code_runs() { static_views::counts() } else { static_views::Counts::default() }
}

/// `LARP_LOOP_EXIT`: a loop whose back edge is a block of its own (a latch reached from one
/// branch whose other side leaves the loop) meets its iteration limit ([`loop_limit`]) in that
/// branch and leaves through the loop's own exit, as a loop whose branch goes straight back
/// already does, instead of returning from the program at the latch. That return inside each
/// loop made AMD's compiler keep the values of the whole program live through its loops
/// (CS_Gather_Classified_19: 256 VGPRs and spills, 144 without). A lane stopped by the limit
/// then goes on after the loop (a pixel lane is no longer discarded there). PERF-PORT-1
/// (ambrosia-works ca64b8f7, ported from cool_fox 6becc5fc2): upstream had it on by default on
/// Windows and later on AMD only; here it is on by default on every host since 21 Dec (proven in
/// the n98-watch set), and an off word turns it off. Part of the
/// translation: the shader cache keys on it ([`crate::SWITCHES`]).
pub fn loop_exit() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LOOP_EXIT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::on_unless_off("LARP_LOOP_EXIT"))
}

/// `LARP_JOIN_EDGES`: empty edge blocks are left out of the module
/// ([`bitcode::Module::skip_empty_edges`]), so that a loop whose exits all lead to one join
/// has one exit block, as DXC's code has, not one empty block per exit, which the AMD
/// compiler joined behind per-lane flags (CS 8cb27ccf 144 -> 72 VGPRs, 57724872 96 -> 45).
/// Exact: no instruction moves. PERF-PORT-1 (ambrosia-works ca64b8f7, ported from cool_fox
/// 1e316adbe): on by default on every host since 21 Dec, an off word turns it off. Part of the
/// translation: the shader cache keys on it ([`crate::SWITCHES`]).
pub fn join_edges() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_JOIN_EDGES.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::on_unless_off("LARP_JOIN_EDGES"))
}

/// The clean-up passes that run over a translated program before it is
/// written (`bitcode::opt`): a set of that module's pass bits. Every pass
/// is exact, so the switch is for telling a translator fault from a
/// clean-up fault, and for measuring what the clean-up is worth.
/// `LARP_SHADER_OPT`:
/// - unset: every pass.
/// - `0`: none (the module as the lowering made it).
/// - a number (decimal or `0x` hex): those passes; 1 dead code, 2 constants
///   and identities, 4 one instruction for one value, 8 what a branch taken
///   says about its condition, 16 one read for one place within a block,
///   32 a first-lane read of two host waves without the round that asks
///   which half has a lane (where every lane has one).
///   64 one read for one place of a buffer the program cannot change,
///   over the blocks above it.
///
/// Part of the translation: the shader cache keys on it (`larp-gpu`'s
/// does).
pub fn shader_opt() -> u32 {
    static PASSES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PASSES.get_or_init(|| parse_shader_opt(std::env::var("LARP_SHADER_OPT").ok().as_deref()))
}

/// `LARP_SHADER_OPT`'s value; every pass when it is unset or
/// unreadable.
fn parse_shader_opt(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    parsed.map_or(bitcode::opt::ALL, |n| n & bitcode::opt::ALL)
}

/// `LARP_SHADER_LOOP_LIMIT`'s value; the default when it is unset,
/// unreadable or 0.
fn parse_loop_limit(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    match parsed {
        Some(n) if n > 0 => n,
        _ => lower::LOOP_LIMIT,
    }
}

/// The digest D3D12 checks in a DXBC container's header (bytes 4..20): the
/// hash of the container's bytes from 20 on, as translations carry it
/// (`container::hash`). For containers made elsewhere (shader replacement).
pub fn container_digest(container: &[u8]) -> [u8; 16] {
    container::hash(container.get(20..).unwrap_or_default())
}

/// A translated shader and what the host binds for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    pub stage: HwStage,
    /// The DXIL container, hashed as D3D12 expects.
    pub dxil: Vec<u8>,
    /// The user-data dwords the shader reads.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same samplers decoded, `s<n>` at position n: the static sampler
    /// descriptions the host's root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// Root CBVs the shader reads: root parameter indices, each bound as
    /// `b<index>` in [`ROOT_CBV_SPACE`].
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the shader reads: `t<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the shader reads or writes: `u<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_uavs: Vec<u8>,
    /// Heap descriptors that can be selected from root state at bind time.
    pub root_indexed_views: Vec<crate::resource::RootIndexedView>,
    /// Table descriptors (root parameter, dword in the table), in order,
    /// whose buffer the shader moves sixteen bits a channel through as
    /// unsigned integers, through an unsigned handle: every access through
    /// the place is a d16
    /// typed access (`buffer_load_format_d16_*`, `buffer_store_format_d16_*`)
    /// or a format load whose result the code reads only as halves, and the
    /// program picks nothing from that table at run time. On the console
    /// those 16 bits move as they are through a 16-bit integer view (the
    /// title's `R16G16B16A16_UINT` and `R16_UINT` buffers) and a 16-bit
    /// float one alike; an unsigned view carries them unchanged, and the
    /// host shows a 16-bit float or signed buffer view at these places as
    /// the unsigned format of the same layout.
    pub half_views: Vec<(u8, u32)>,
    /// The accesses lowered so, for the log.
    pub half_accesses: u32,
    /// A console wave64 compute program run as two host waves of 32 that meet at a group
    /// barrier around its LDS accesses (`lower::Lower::split_lds`): the meetings made, and
    /// those left out where no LDS write can lie since the halves last met
    /// (`lower::lds_left_out`). Zero for every other program.
    pub lds_meetings: [u32; 2],
    /// The tables' constant views the program reads, each one it loads from
    /// a fixed place in a table ([`SLOT_TABLES`]): root parameter, dword of
    /// the view in its table, the end of the bytes it reads there at
    /// offsets fixed in its code, and the number of its reads at offsets
    /// the code computes. For the host's diagnostics: the reads past a
    /// view's size.
    pub constant_reads: Vec<(u8, u32, u32, u32)>,
    /// The table entries (root parameter, entry) whose dword the program
    /// takes as a view's heap slot alone: it reads the view's descriptor as
    /// numbers (its size), reads or writes the view through a handle that
    /// is no raw shader view's, or (for the programs
    /// `by_hash::BOUNDED_SCALAR_READS` names) needs its bounds for a scalar
    /// buffer read at an offset the code computes. With
    /// [`EVERY_ENTRY`] for the entry: any entry of the table (it reaches
    /// the table for such a use at a place its code does not fix). At
    /// every other entry the host may name a buffer view's bytes where they
    /// lie in place of a view ([`BYTES_IN_HEAP`]): the program makes only
    /// raw handles of it, which take the dword either way, or none.
    pub slot_views: Vec<(u8, u32)>,
    /// The tables' constant views the program reads through a root SRV of
    /// their own ([`SLOT_DIRECT_BASE`]), not through the lists.
    pub direct_constants: Vec<DirectConstant>,
    /// STATICVIEW-1 (`LARP_STATIC_VIEW_PROMO`, [`static_view_promo`]): the tables' typed views
    /// the program reads through registers of their own in [`STATIC_VIEW_SPACE`], each a
    /// one-view table the host points at the heap slot the stage's list holds for the entry.
    /// Empty with the switch off.
    pub static_views: Vec<StaticView>,
}

/// STATICVIEW-1: where the views of [`HostShader::static_views`] are declared: `t<reg>` and
/// `u<reg>` in this space (the space larp-more-better v0.8.0 gives its static views).
pub const STATIC_VIEW_SPACE: u32 = 4;

/// STATICVIEW-1: a view of a table, loaded from one fixed entry, that the program reads
/// through `t<reg>` (or `u<reg>` for an unordered view) in [`STATIC_VIEW_SPACE`] in place of
/// the heap slot it read from its list. The host binds a one-view table there at the slot the
/// stage's list holds for (`table_param`, `entry`): the slot the heap pick would have read.
/// After larp-more-better v0.8.0's `StaticView` (GPL-3.0-or-later).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StaticView {
    /// The register: `t<reg>` for a shader view, `u<reg>` for an unordered one.
    pub reg: u8,
    pub uav: bool,
    /// The table's root parameter.
    pub table_param: u8,
    /// The view's entry in the table (its byte offset over 32).
    pub entry: u32,
    /// The DXIL resource kind (1 Texture1D ... 10 TypedBuffer; never raw, structured or
    /// multisampled).
    pub shape: u8,
    /// The DXIL component type (4 I32, 5 U32, 9 F32) and count (1 to 4) of its elements.
    pub comp_ty: u8,
    pub comp_count: u8,
}

/// A table's constant view the shader reads only at offsets fixed in its
/// code, from one fixed place in its table: as root SRV `t<root_slot>` in
/// [`ROOT_CBV_SPACE`] (no bounds), which the host binds at the view's
/// constants with at least `end` bytes readable there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectConstant {
    /// [`SLOT_DIRECT_BASE`] + k.
    pub root_slot: u8,
    /// The table's root parameter.
    pub table_param: u8,
    /// The view's entry in the table (its byte offset over 32).
    pub entry: u32,
    /// The end of the bytes the shader reads (1..=65536).
    pub end: u32,
}

/// The entry of [`HostShader::slot_views`] that stands for every entry of
/// its table.
pub const EVERY_ENTRY: u32 = u32::MAX;

impl HostShader {
    /// Size of the user-data buffer the shader declares, in dwords (a
    /// multiple of 4; 0 when it reads none). Root constants must cover it.
    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }

    /// The most root signature dwords `larp-gpu`'s host pipeline spends on this
    /// shader's bindings ([`root_dwords_bound`]).
    pub fn root_dwords_bound(&self) -> u32 {
        // (STATICVIEW-1: a one-view table each; none with the switch off)
        root_dwords_bound(&self.user_data, &self.root_srvs, self.root_cbvs.len(), self.root_uavs.len())
            + self.static_views.len() as u32
    }
}

/// The dwords D3D12 allows a root signature.
pub const ROOT_DWORDS: u32 = 64;
/// The most a graphics stage's bindings may reach ([`HostShader::root_dwords_bound`])
/// with views read through root SRVs of their own ([`DirectConstant`]): a pipeline's two
/// stages share [`ROOT_DWORDS`], with room for the quad mask stage's dwords.
pub const DIRECT_BUDGET_GRAPHICS: u32 = 30;
/// [`DIRECT_BUDGET_GRAPHICS`] for a compute stage, which has the root signature alone.
pub const DIRECT_BUDGET_COMPUTE: u32 = 56;
const _: () = assert!(2 * DIRECT_BUDGET_GRAPHICS + 4 <= ROOT_DWORDS && DIRECT_BUDGET_COMPUTE <= ROOT_DWORDS);

/// The root signature dwords `larp-gpu`'s host pipeline spends at most on bindings of
/// these: the user data (a multiple of 4), two a root view, one the lists' table
/// ([`SLOT_TABLES`]), two a root UAV (some are one-view tables, one). One rule for the
/// translator's budget and the tests, which `larp-gpu` checks its layout against.
pub fn root_dwords_bound(user_data: &[UserData], root_srvs: &[u8], root_cbvs: usize, root_uavs: usize) -> u32 {
    let user = user_data.iter().map(|u| u.index + 1).max().unwrap_or(0).next_multiple_of(4);
    let srvs: u32 = root_srvs.iter().map(|&s| if s == SLOT_TABLES { 1 } else { 2 }).sum();
    user + srvs + 2 * (root_cbvs + root_uavs) as u32
}

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer (the console's user-data index).
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants` or `Table` (see the module notes for the value).
    pub root: RootType,
    /// Dword within the parameter.
    pub dword: u32,
}

/// Translates the vertex, pixel, compute or mesh program of a console
/// shader container.
pub fn translate(container: &[u8]) -> Result<HostShader, ShaderError> {
    let _zone = larp_tracy::zone!("shader: translate");
    let c = Container::parse(container)?;
    let native = translated_program(&c)?;
    let p = crate::spill::build(&native)?;
    // Host ray queries in place of listed structure walks ([`sites`]); as before if that
    // form does not translate.
    if let Some(q) = sites::substituted(&c, &native, &p) {
        match translate_built(&c, &native, &q) {
            Ok(shader) => return Ok(shader),
            Err(e) => sites::note(by_hash::hash(&c), &format!("translated with its walks: {e}")),
        }
    }
    translate_built(&c, &native, &p)
}

/// [`translate`] of a pixel program's container, as the variant that takes the
/// quad sample mask: the program begins by killing every pixel whose bit of the
/// [`USER_QUAD_MASK`] dword is clear, and is depth-tested after it runs
/// (`lower::with_quad_mask`). Programs of other stages translate as by [`translate`].
pub fn translate_quad_masked(container: &[u8]) -> Result<HostShader, ShaderError> {
    lower::with_quad_mask(|| translate(container))
}

/// [`translate`] of a program's container as a specialization variant: the
/// user-data dwords in `facts` (`(index, value)`, each proved invariant for the
/// pipeline and binding by `larp_gpu::spec`'s census and guarded every draw)
/// are folded to constants where the program reads them, and the clean-up
/// passes propagate them (`lower::with_spec_facts`). With no facts the result
/// is byte-identical to [`translate`]. The dwords stay in the user-data list,
/// so the variant binds exactly as the general program; a guard on the bound
/// values falls back to the general program when an input changes.
pub fn translate_spec(container: &[u8], facts: &[(u32, u32)]) -> Result<HostShader, ShaderError> {
    lower::with_spec_facts(facts, || translate(container))
}

/// The per-draw 64/64 variant of a mesh program's translation (`LARP_MESH_REPACK=variant`,
/// GPU-RECOMPILE-2 route 1): the declaration lowered to 64 vertices / 64 primitives where
/// `mesh_repack::admits` takes the program (`lower::with_decl64`); any other program, or one
/// it does not admit, translates byte-identical to [`translate`]. Exact only for a draw whose
/// groups all carry <=64 vertices and <=64 primitives: `larp_gpu::mesh_repack` binds it only
/// after checking the draw's meshlet records.
pub fn translate_decl64(container: &[u8]) -> Result<HostShader, ShaderError> {
    lower::with_decl64(|| translate(container))
}

/// The split form of a mesh program's translation (`LARP_MESH_REPACK=split`, GPU-RECOMPILE-3
/// route 1): the 64/64 declaration, 64 threads, and its group read from the payload of the
/// amplification stage [`split_amplification`] (`g * k + j`: console group `g`, sub-group `j` of
/// `k`); `loop_passes` also runs the 64 threads as one wave of 32 looping twice. Exact only for a
/// draw whose meshlet records were cut, in order, into exactly `k` records each of <=64 vertices
/// and <=64 primitives (`larp_gpu::mesh_repack` binds it only then, with that buffer in place of
/// the title's). An error where the program is not one the split admits (group memory, a
/// barrier, a write other than its outputs, not a 128-thread group, the declaration not lowered):
/// the host keeps the program's own.
pub fn translate_split64(container: &[u8], loop_passes: bool) -> Result<HostShader, ShaderError> {
    lower::with_split64(if loop_passes { 2 } else { 1 }, || translate(container))
}

/// [`translate_split64`] for an instance-packed draw: user dword 13's shift field lowered by `d`
/// (K = 2^d sub-groups each draw 2^(s-d) of the console group's 2^s instances; the records are
/// not cut). GPU-RECOMPILE-3 route 1, the form for a6a6 / c894.
pub fn translate_split64_shift(container: &[u8], loop_passes: bool, d: u32) -> Result<HostShader, ShaderError> {
    lower::with_split64_shift(if loop_passes { 2 } else { 1 }, d, || translate(container))
}

/// The wave split of a mesh program (GPU-RECOMPILE-3 route 1, the form for programs that do not
/// pick their record by the group id, e.g. 56a8): K = 2 mesh groups of 64 threads per console
/// group (amplification stage k2), sub-group j being console wave j; records not cut.
pub fn translate_split64_wave(container: &[u8]) -> Result<HostShader, ShaderError> {
    lower::with_split64_wave(|| translate(container))
}

/// Route 2 alone (GPU-RECOMPILE-3, the loop-only family of `LARP_MESH_REPACK=split-loop`: 56a8 /
/// 0a2e, whose records are not group mod count so no split is exact): the program's own
/// translation (its 128/128 declaration, its own group) with `LARP_MESH_LOOP`'s loop forced on,
/// the 128 console threads run as waves of 32 looping (`bitcode::Module::mesh_loop`), fewer live
/// registers. A program the loop pass leaves translates byte-identical to [`translate`] (the
/// caller compares). `planted` (tests): the loop's planted wrong form.
pub fn translate_mesh_loop(container: &[u8], planted: bool) -> Result<HostShader, ShaderError> {
    // the planted form exists in test builds only; elsewhere `planted` asks for nothing more
    #[cfg(test)]
    let form = if planted { xcost::MESH_PLANTED } else { xcost::MESH_LOOP };
    #[cfg(not(test))]
    let form = {
        let _ = planted;
        xcost::MESH_LOOP
    };
    xcost::with_mesh_loop_forced(form, || translate(container))
}

/// `(made, refused)` split forms ([`translate_split64`]) so far.
pub fn split64_counts() -> (u64, u64) {
    lower::split64_counts()
}

/// The amplification program of a split mesh draw (GPU-RECOMPILE-3 route 1): one thread a
/// group, console group `g` launching `k` mesh groups with the payload `{g, k}` (8 bytes, what
/// [`translate_split64`]'s program reads). Built with dxc from `split_as/split_as.hlsl`; `k` 1 to 4.
pub fn split_amplification(k: u32) -> Option<&'static [u8]> {
    match k {
        1 => Some(include_bytes!("split_as/k1.dxil")),
        2 => Some(include_bytes!("split_as/k2.dxil")),
        3 => Some(include_bytes!("split_as/k3.dxil")),
        4 => Some(include_bytes!("split_as/k4.dxil")),
        _ => None,
    }
}

/// [`translate`] with every table's constant view read through the lists
/// ([`SLOT_TABLES`]), none through a root SRV of its own: no
/// [`HostShader::direct_constants`]. The interface a replacement written for
/// the translation's (`larp-gpu`'s `shader_replace`) reads its views by.
pub fn translate_with_lists(container: &[u8]) -> Result<HostShader, ShaderError> {
    lower::with_lists(|| translate(container))
}

/// The pixel stage of the quad mask variant of a pipeline that has none (depth or
/// stencil only): it reads the position the first stage writes (`first`, its
/// translation's container, at the same row of its signature), kills the pixels
/// whose bit of the [`USER_QUAD_MASK`] dword is clear and writes no target.
pub fn quad_mask_ps(first: &[u8]) -> Result<HostShader, ShaderError> {
    let c = Container::parse(first)?;
    let outputs = match c.part(FourCC::OSG1) {
        Some(part) => signature(part.data)?,
        None => Vec::new(),
    };
    let mut position = outputs
        .into_iter()
        .find(|e| e.kind == 3)
        .ok_or(ShaderError::Malformed("a first stage that writes no position"))?;
    position.interp = 4;
    position.usage = 0;
    let mut s = shader::Shader::new(true);
    s.inputs = vec![position];
    let b = s.entry;
    let h = s.user_data_handle();
    s.user_data = 1;
    let row = s.m.i32(0);
    let r = s.op(b, "cbufferLoadLegacy.i32", bitcode::Attr::ReadOnly, s.t.cbuf_ret, 59, &[h, row]);
    let mask = s.m.extract(b, r, 0);
    s.kill_by_quad_mask(b, 0, mask);
    s.m.terminate(b, bitcode::Term::Ret);
    Ok(HostShader {
        stage: HwStage::Ps,
        dxil: s.finish(),
        user_data: vec![UserData { index: 0, slot: 0, root: RootType::Other(USER_QUAD_MASK), dword: 0 }],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        direct_constants: Vec::new(),
        static_views: Vec::new(),
        lds_meetings: [0; 2],
    })
}

/// `LARP_MESH_PREPASS` (ported from `vfrcp/Larp-vfrcp` `d66754e0` and `4dc383f5`,
/// GPL-3.0-or-later): how a mesh program's compute form lays out a group's record in the
/// prepass buffer ([`SLOT_PREPASS`]), in dwords: the output counts at 0 and 1, vertex `v`'s
/// element `e` component `c` at `4 + v * vertex_dwords + 4 e + c`, primitive `p`'s indices
/// (8 bits each) at `primitive_base + p * primitive_dwords` and its element `e` component
/// `c` `1 + 4 e + c` past them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrepassLayout {
    pub group_dwords: u32,
    pub vertex_dwords: u32,
    pub primitive_base: u32,
    pub primitive_dwords: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// Threads of the group (the mesh program's, x only).
    pub threads: u32,
    pub topology: u8,
    pub(crate) outputs: Vec<container::SigElement>,
    pub(crate) prims: Vec<container::SigElement>,
}

impl PrepassLayout {
    /// Bytes of one group's record.
    pub fn group_bytes(&self) -> u64 {
        u64::from(self.group_dwords) * 4
    }

    /// The dword of a vertex that holds `SV_Position`'s x (the other three follow).
    pub fn position_dword(&self) -> Option<u32> {
        self.outputs.iter().position(|e| e.kind == 3).map(|id| 4 * id as u32)
    }

    /// The dword of a vertex that holds its clip or cull distance, for a program with one.
    pub fn clip_dword(&self) -> Option<u32> {
        let mut of = self.outputs.iter().enumerate().filter(|(_, e)| matches!(e.kind, 6 | 7));
        match (of.next(), of.next()) {
            (Some((id, e)), None) if e.cols == 1 && e.comp == 9 => Some(4 * id as u32),
            _ => None,
        }
    }

    /// Whether its primitives are triangles.
    pub fn triangles(&self) -> bool {
        self.topology == 2
    }

    /// Whether the program names a viewport for its triangles.
    pub fn picks_viewport(&self) -> bool {
        self.outputs.iter().chain(&self.prims).any(|e| e.kind == 5)
    }

    /// Pages ([`PREPASS_PAGE_DWORDS`]) of one group's record.
    pub fn group_pages(&self) -> u32 {
        self.group_dwords.div_ceil(PREPASS_PAGE_DWORDS)
    }
}

/// `LARP_MESH_PREPASS` (ported from `vfrcp/Larp-vfrcp` `d66754e0` and `4dc383f5`,
/// GPL-3.0-or-later): a mesh program as two programs. The compute form is the program's own
/// code, lowered with its output counts, outputs and indices stored in the group's record of
/// the prepass buffer (`u<SLOT_PREPASS>`, [`PrepassLayout`]); it binds what the mesh program
/// binds and the buffer, and reads [`USER_PREPASS_BASE`] and [`USER_PREPASS_LIMIT`]. The thin
/// mesh form reads the record (`t<SLOT_PREPASS>`) and writes it out as the program would have:
/// the same signatures (its pixel stage is unchanged), counts, group size and declared maxima.
pub fn translate_mesh_prepass(container: &[u8]) -> Result<(HostShader, HostShader, PrepassLayout), ShaderError> {
    let _ = lower::take_prepass_made();
    let cs = lower::with_mesh_prepass(|| translate(container));
    let made = lower::take_prepass_made();
    let mut cs = cs?;
    let layout = made
        .into_iter()
        .rev()
        .find(|(dxil, _)| *dxil == cs.dxil)
        .map(|(_, l)| l)
        .ok_or(ShaderError::Unsupported { offset: 0, what: "a prepass of a program that is not a mesh program" })?;
    if layout.group_dwords > PREPASS_MAX_DWORDS {
        return Err(ShaderError::Unsupported { offset: 0, what: "a prepass record larger than the ring's records" });
    }
    // (its `u<SLOT_PREPASS>` stays in `root_uavs`, a layer register as `SLOT_SHIFTS` is in
    // `root_srvs`)
    cs.stage = HwStage::Cs;
    let thin = thin_mesh(&layout)?;
    Ok((cs, thin, layout))
}

#[cfg(test)]
thread_local! {
    /// Tests only: a planted fault in the next thin mesh forms made on this thread (0 none, 1 they
    /// read another record, 2 each primitive's second corner is its first).
    pub(crate) static THIN_PLANT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Tests only (`xcost::TAP`): `v` as dword `dword` of mesh thread `lane` of `group`'s record in
/// the tap, where the program's own translation puts the same value (`Lower::tap`).
#[cfg(test)]
fn thin_tap(s: &mut shader::Shader, b: usize, [group, lane]: [bitcode::V; 2], threads: u32, dword: u32, v: bitcode::V) {
    use bitcode::{Attr, Bin};
    let Some(slot) = xcost::TAP.get() else { return };
    let k = s.m.i32(threads);
    let t = s.m.bin(b, Bin::Mul, group, k);
    let t = s.m.bin(b, Bin::Add, t, lane);
    let k = s.m.i32(xcost::TAP_RECORD.get() * 4);
    let at = s.m.bin(b, Bin::Mul, t, k);
    let k = s.m.i32(dword * 4);
    let at = s.m.bin(b, Bin::Add, at, k);
    let (slot, f, n) = (s.m.i32(slot), s.m.bool(false), s.m.bool(false));
    let h = s.op(b, "createHandleFromHeap", Attr::ReadNone, s.t.handle, 218, &[slot, f, n]);
    let h = s.annotate(b, h, 11 | 0x1000, 0);
    s.flags |= shader::flags::RESOURCE_HEAP | shader::flags::RAW_BUFFERS;
    let undef = s.m.undef(s.t.i32);
    let (one, four) = (s.m.i8(1), s.m.i32(4));
    let void = s.t.void;
    // (one dword: `Lower::tap`)
    s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[h, at, undef, v, undef, undef, undef, one, four]);
}

/// The thin mesh form of a prepass ([`translate_mesh_prepass`]; ported from `vfrcp/Larp-vfrcp`
/// `d66754e0` and `4dc383f5`, GPL-3.0-or-later).
pub fn thin_mesh(l: &PrepassLayout) -> Result<HostShader, ShaderError> {
    use bitcode::{Attr, Bin, Cast, Term, pred};
    let mut s = shader::Shader::new(false);
    s.threads = Some([l.threads.max(1), 1, 1]);
    s.mesh = Some(shader::Mesh {
        max_vertices: l.max_vertices,
        max_primitives: l.max_primitives,
        topology: l.topology,
        payload: 0,
        declared: None,
    });
    s.outputs = l.outputs.clone();
    s.prims = l.prims.clone();
    let i32t = s.t.i32;
    let res_ret_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
    let e = s.entry;
    let ud = s.user_data_handle();
    s.user_data = 2;
    let row = s.m.i32(0);
    let r = s.op(e, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[ud, row]);
    let base = s.m.extract(e, r, 0);
    let limit = s.m.extract(e, r, 1);
    let k0 = s.m.i32(0);
    let group = s.op(e, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
    let lane = s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
    let srv = s.root_srv_handle(SLOT_PREPASS);
    // The group's record, from the draw's table ([`PREPASS_TABLE_AT`]); a group past the
    // table's end outputs nothing.
    let most = s.m.i32(PREPASS_GROUPS);
    let inside_limit = s.m.cmp(e, pred::IULT, group, most);
    let entry = s.m.bin(e, Bin::Mul, base, most);
    let entry = s.m.bin(e, Bin::Add, entry, group);
    let two = s.m.i32(2);
    let entry = s.m.bin(e, Bin::Shl, entry, two);
    let table = s.m.i32(PREPASS_TABLE_AT);
    let entry = s.m.bin(e, Bin::Add, entry, table);
    let entry = s.m.select(e, inside_limit, entry, table);
    let undef = s.m.undef(i32t);
    let (one_mask, four) = (s.m.i8(1), s.m.i32(4));
    let r = s.op(e, "rawBufferLoad.i32", Attr::ReadOnly, res_ret_i32, 139, &[srv, entry, undef, one_mask, four]);
    let record = s.m.extract(e, r, 0);
    let record = s.m.select(e, inside_limit, record, limit);
    // Tests only: the planted wrong record, a page past the group's own.
    #[cfg(test)]
    let record = if THIN_PLANT.get() == 1 { s.m.bin(e, Bin::Add, record, two) } else { record };
    let size = s.m.i32(PREPASS_PAGE_DWORDS);
    let start = s.m.bin(e, Bin::Mul, record, size);
    let first = s.m.i32(PREPASS_RECORDS_AT / 4);
    let start = s.m.bin(e, Bin::Add, start, first);
    let load = |s: &mut shader::Shader, b: usize, dword: bitcode::V| -> bitcode::V {
        let at = s.m.bin(b, Bin::Add, start, dword);
        let two = s.m.i32(2);
        let at = s.m.bin(b, Bin::Shl, at, two);
        let undef = s.m.undef(s.t.i32);
        let (mask, align) = (s.m.i8(1), s.m.i32(4));
        let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_ret_i32, 139, &[srv, at, undef, mask, align]);
        s.m.extract(b, r, 0)
    };
    let (k1, k4) = (s.m.i32(1), s.m.i32(4));
    let v = load(&mut s, e, k0);
    let p = load(&mut s, e, k1);
    let v = s.m.select(e, inside_limit, v, k0);
    let p = s.m.select(e, inside_limit, p, k0);
    let void = s.t.void;
    s.op(e, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
    let threads = l.threads.max(1);
    let mut cur = e;
    // Vertices: lane n writes vertices n, n + threads, ... below the count.
    for pass in 0..l.max_vertices.div_ceil(threads) {
        let index = if pass == 0 {
            lane
        } else {
            let k = s.m.i32(pass * threads);
            s.m.bin(cur, Bin::Add, lane, k)
        };
        let inside = s.m.cmp(cur, pred::IULT, index, v);
        let (then, next) = (s.m.new_block(), s.m.new_block());
        s.m.terminate(cur, Term::CondBr(inside, then, next));
        let each = s.m.i32(l.vertex_dwords);
        let at = s.m.bin(then, Bin::Mul, index, each);
        let at = s.m.bin(then, Bin::Add, at, k4);
        for (id, el) in l.outputs.iter().enumerate() {
            for col in 0..el.cols {
                if el.usage >> col & 1 == 0 {
                    continue;
                }
                let k = s.m.i32(4 * id as u32 + u32::from(col));
                let dword = s.m.bin(then, Bin::Add, at, k);
                let x = load(&mut s, then, dword);
                #[cfg(test)]
                if pass == 0 && let Some(first) = xcost::tap_dword(id as u32) {
                    thin_tap(&mut s, then, [group, lane], threads, first + u32::from(col), x);
                }
                let (suffix, x) = if el.comp == 9 { (".f32", s.m.cast(then, Cast::Bitcast, x, s.t.f32)) } else { (".i32", x) };
                let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col), x, index];
                s.op(then, &format!("storeVertexOutput{suffix}"), Attr::NoUnwind, void, 171, &args);
            }
        }
        s.m.terminate(then, Term::Br(next));
        cur = next;
    }
    // Primitives: their indices, then their outputs.
    for pass in 0..l.max_primitives.div_ceil(threads) {
        let index = if pass == 0 {
            lane
        } else {
            let k = s.m.i32(pass * threads);
            s.m.bin(cur, Bin::Add, lane, k)
        };
        let inside = s.m.cmp(cur, pred::IULT, index, p);
        let (then, next) = (s.m.new_block(), s.m.new_block());
        s.m.terminate(cur, Term::CondBr(inside, then, next));
        let (each, first) = (s.m.i32(l.primitive_dwords), s.m.i32(l.primitive_base));
        let at = s.m.bin(then, Bin::Mul, index, each);
        let at = s.m.bin(then, Bin::Add, at, first);
        let packed = load(&mut s, then, at);
        let (mask, k8, k16) = (s.m.i32(255), s.m.i32(8), s.m.i32(16));
        let i0 = s.m.bin(then, Bin::And, packed, mask);
        let i1 = s.m.bin(then, Bin::LShr, packed, k8);
        let i1 = s.m.bin(then, Bin::And, i1, mask);
        let i2 = s.m.bin(then, Bin::LShr, packed, k16);
        let i2 = s.m.bin(then, Bin::And, i2, mask);
        // Tests only: the planted wrong corner, and the tap.
        #[cfg(test)]
        let i1 = if THIN_PLANT.get() == 2 { i0 } else { i1 };
        #[cfg(test)]
        if pass == 0 {
            for (k, v) in [index, i0, i1, i2].into_iter().enumerate() {
                thin_tap(&mut s, then, [group, lane], threads, 60 + k as u32, v);
            }
        }
        s.op(then, "emitIndices", Attr::NoUnwind, void, 169, &[index, i0, i1, i2]);
        for (id, el) in l.prims.iter().enumerate() {
            for col in 0..el.cols {
                if el.usage >> col & 1 == 0 {
                    continue;
                }
                let k = s.m.i32(1 + 4 * id as u32 + u32::from(col));
                let dword = s.m.bin(then, Bin::Add, at, k);
                let x = load(&mut s, then, dword);
                let (suffix, x) = if el.comp == 9 { (".f32", s.m.cast(then, Cast::Bitcast, x, s.t.f32)) } else { (".i32", x) };
                let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col), x, index];
                s.op(then, &format!("storePrimitiveOutput{suffix}"), Attr::NoUnwind, void, 172, &args);
            }
        }
        s.m.terminate(then, Term::Br(next));
        cur = next;
    }
    s.m.terminate(cur, Term::Ret);
    Ok(HostShader {
        stage: HwStage::Ms,
        dxil: s.finish(),
        user_data: vec![
            UserData { index: 0, slot: 0, root: RootType::Other(USER_PREPASS_BASE), dword: 0 },
            UserData { index: 1, slot: 0, root: RootType::Other(USER_PREPASS_LIMIT), dword: 0 },
        ],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: vec![SLOT_PREPASS],
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        direct_constants: Vec::new(),
        static_views: Vec::new(),
        lds_meetings: [0; 2],
    })
}

/// The program of `c` that [`translate`] translates: its vertex, pixel, compute or mesh
/// program.
fn translated_program(c: &Container) -> Result<NativeProgram, ShaderError> {
    let dxil = c
        .part(FourCC::DXIL)
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    crate::native_programs(dxil.data)?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            )
        })
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, pixel, compute or mesh program",
        })
        .map(|p| with_declared_channels(p, c))
}

/// `p`, a program of `c`, with the channels its source declares for each render target in the
/// target's export patch (`LARP_EXPORT_CHANNELS`, [`crate::native::ExportPatch::completed`]).
/// A signature that does not read is the translation's to report.
fn with_declared_channels(mut p: NativeProgram, c: &Container) -> NativeProgram {
    if let crate::native::StageIo::Ps { patches, .. } = &mut p.io
        && let Some(outputs) = c.part(FourCC::OSG1).and_then(|part| signature(part.data).ok())
    {
        for patch in patches {
            let of = outputs.iter().filter(|e| e.kind == 16 && e.row == Some(patch.mrt.into()));
            patch.declared = of.fold(0, |m, e| m | ((1u8 << e.cols) - 1) << e.col);
        }
    }
    p
}

/// For each switch decided per program (`xcost::PER_PROGRAM`), in order, whether it can
/// change the translation of the container's program ([`translate`]'s and
/// [`translate_quad_masked`]'s alike: both translate [`translated_program`]), by the
/// switch's own admission (`xcost::may_change`), before the program is translated. A
/// container whose program is not found gives `None`: undecided, every switch stays in its
/// key. LARP-CACHE-KEY-1: `larp-gpu`'s shader cache keys a program by a switch only where
/// this says `true` or nothing (under `LARP_CACHE_KEY_PER_SHADER`).
pub fn per_program_admissions(container: &[u8]) -> Option<[bool; xcost::PER_PROGRAM.len()]> {
    let c = Container::parse(container).ok()?;
    let native = translated_program(&c).ok()?;
    Some(xcost::may_change(&native))
}

/// Whether [`translate`] of `container` can differ between builds with and without the
/// `diagnostics` feature: in a diagnostics build, for a program with a site with a candidate body
/// in [`sites`]' table, which such a build counts ([`sites::counted`], for no other program).
/// The translation reads the feature nowhere else but in [`loop_limit`], whose value is a setting
/// of its own. The shader cache keys on it.
pub fn differs_by_diagnostics(container: &[u8]) -> bool {
    sites::counted() && Container::parse(container).is_ok_and(|c| sites::has_bodies(by_hash::hash(&c)))
}

/// [`translate`] of the program built. A pixel program whose killed lanes go on with their
/// quad ([`structure::live_quad_sources`]) and does not translate so is translated with them
/// leaving at the kill ([`structure::without_live_quads`]), as before they went on.
fn translate_built(c: &Container, native: &NativeProgram, p: &ir::Program) -> Result<HostShader, ShaderError> {
    FELL_BACK.with(|f| f.set(None));
    if native.stage != HwStage::Ps {
        // Whole-quad mode is a pixel program's: no other stage has a kill that goes on.
        return structure::without_live_quads(|| translate_structured(c, native, p));
    }
    match translate_structured(c, native, p) {
        Err(e) if !structure::live_quad_sources(p).is_empty() => {
            FELL_BACK.with(|f| f.set(Some(e)));
            structure::without_live_quads(|| translate_structured(c, native, p))
        }
        r => r,
    }
}

thread_local! {
    /// Why the last [`translate_built`] on this thread left its killed lanes leaving at the
    /// kill, if it did ([`live_quads_fell_back`]).
    static FELL_BACK: std::cell::Cell<Option<ShaderError>> = const { std::cell::Cell::new(None) };
}

/// Whether the last translation on this thread fell back to killed lanes leaving at the kill,
/// with the error of the attempt that had them go on; taken once.
pub fn live_quads_fell_back() -> Option<ShaderError> {
    FELL_BACK.take()
}

/// The kills of the last emission on this thread ([`emit`]) whose branch a lane takes by its
/// quad ([`structure::live_quad_sources`]): those where a quad with no live lane leaves, and
/// those where every lane goes on (the kill sits where a quad's lanes may be apart).
pub fn live_quads_lowered() -> [u32; 2] {
    lower::take_live_quads()
}

/// The kills of `container`'s pixel program whose killed lanes go on with their quad
/// ([`structure::live_quad_sources`]): mask operations whose result an `s_wqm` reads and whose
/// SCC a branch reads. Zero for any other program, and for one that does not build.
pub fn live_quad_kills(container: &[u8]) -> usize {
    let Ok(c) = Container::parse(container) else { return 0 };
    let Ok(native) = translated_program(&c) else { return 0 };
    if native.stage != HwStage::Ps {
        return 0;
    }
    let Ok(p) = crate::spill::build(&native) else { return 0 };
    let sources = structure::live_quad_sources(&p);
    let read: std::collections::HashSet<_> = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.name().starts_with("s_cbranch_scc"))
        .filter_map(|i| i.read(ir::Reg::Scc))
        .collect();
    p.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.write(ir::Reg::Scc).is_some_and(|s| read.contains(&s)))
        .filter(|i| i.writes.iter().any(|&(r, v)| matches!(r, ir::Reg::S(_)) && sources.contains(&v)))
        .count()
}

/// The instructions of `container`'s program that read other lanes as the console's lanes:
/// [pixel reads within a quad, compute samples with implicit derivatives, `ds_bpermute_b32` in a
/// compute wave of 64] ([`lower::lane_reads`]). Zeros for a program that does not build.
pub fn lane_reads(container: &[u8]) -> [usize; 3] {
    let Ok(c) = Container::parse(container) else { return [0; 3] };
    let Ok(native) = translated_program(&c) else { return [0; 3] };
    let Ok(p) = crate::spill::build(&native) else { return [0; 3] };
    lower::lane_reads(&p, native.stage, native.wave64)
}

/// [`translate_built`] of one structurisation.
fn translate_structured(c: &Container, native: &NativeProgram, p: &ir::Program) -> Result<HostShader, ShaderError> {
    // Structurisation first: tracing per-lane descriptors needs it (its
    // failure is reported after the earlier stages').
    let st = structure::structure(p);
    let res = resource::track(p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(p, native)?;
    let st = st?;
    emit(c, native, p, &st, &io, &res)
}

/// Emits a program whose earlier stages already ran.
pub fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    let reflected = by_hash::lowering(c).reflections.is_some();
    let result = emit_with_forms(c, native, p, st, io, res);
    if reflected && result.is_err() {
        #[cfg(test)] eprintln!("reflection: all modified forms failed {:016x}: {:?}", by_hash::hash(c), result.as_ref().err());
        by_hash::refuse_reflections(by_hash::hash(c));
        return by_hash::without_reflections(|| emit_with_forms(c, native, p, st, io, res));
    }
    result
}

fn emit_with_forms(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    let _zone = larp_tracy::zone!("shader: emit");
    lower::take_absent();
    let made = emit_any(c, native, p, st, io, res);
    let absent = lower::take_absent();
    // (`LARP_WAVE_WHOLE`: the halves of a console wave each with a wave-wide value of its own;
    // never with the switch off; or lanes that read a scalar of the wave as it was before they
    // left a loop)
    if (lower::take_own_halves() || made.is_ok() && old_scalars(c, native, p, st, res))
        && made.is_ok()
        && let Some(whole) = console_wave_form(c, native, p, st, io, res)
    {
        return Ok(whole);
    }
    // (`LARP_LANE_EXACT` off, or a program none of whose lanes can miss another: as it was)
    if absent.is_empty() || native.stage != HwStage::Cs {
        return made;
    }
    let whole = whole_wave_form(c, native, p, st, io, res);
    if lower::take_own_halves()
        && let Some(whole) = console_wave_form(c, native, p, st, io, res)
    {
        return Ok(whole);
    }
    match whole {
        Some(whole) if made.is_ok() => Ok(whole),
        #[cfg(test)]
        Some(whole) if WHOLE_ALONE.get() => Ok(whole),
        _ => {
            ports::lane_exact_made(false);
            made
        }
    }
}

/// `LARP_WAVE_WHOLE`: whether a lane of `p` may read a scalar the console's wave has written
/// since the lane left ([`alike::Alike::stale`]). Every form that gives a lane a thread and
/// takes its branches lane by lane has that fault, with or without a wave-wide value in it.
fn old_scalars(c: &Container, native: &NativeProgram, p: &ir::Program, st: &structure::Structured, res: &resource::Resources) -> bool {
    if native.stage != HwStage::Cs || !native.wave64 || !host_uses_wave32() {
        return false;
    }
    let _hash = by_hash::enter_hash(by_hash::hash(c));
    let _scope = ports::enter_scope(by_hash::hash(c), native.stage);
    ports::wave_whole() != ports::WAVE_AS_IS
        && alike::find(p, st, &res.waterfall.reads).is_some_and(|alike| !alike.stale(p, st).is_empty())
}

#[cfg(test)]
thread_local! {
    /// For the tests: what each whole-wave form tried on this thread said.
    pub(super) static FORMS_SAID: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
fn form_said(form: &str, made: &Result<(HostShader, Option<u32>), ShaderError>) {
    let said = match made {
        Ok((_, wave)) => format!("{form}: made, waves of {wave:?}"),
        Err(e) => format!("{form}: {e}"),
    };
    FORMS_SAID.with_borrow_mut(|f| f.push(said));
}

#[cfg(test)]
thread_local! {
    /// For the tests: the whole-wave forms are not tried again for a descriptor only measured.
    pub(super) static WHOLE_UNMEASURED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A whole-wave form, and where it is refused for a descriptor the program only measures, once
/// more with that taken for a 2D image's ([`lower::with_measured_descriptors`]): as [`emit_any`]
/// does for the other forms. Without it a program whose halves translate that way alone (it
/// reads a texture's size and samples it nowhere) has no whole-wave form.
fn or_measured(f: impl Fn() -> Result<(HostShader, Option<u32>), ShaderError>) -> Result<(HostShader, Option<u32>), ShaderError> {
    match f() {
        #[cfg(test)]
        r if WHOLE_UNMEASURED.get() => r,
        Err(ShaderError::Unsupported { what, .. }) if what == lower::ONLY_DATA => {
            // (what the refused attempt left behind)
            lower::take_needs();
            lower::take_absent();
            lower::take_own_halves();
            lower::with_measured_descriptors(f)
        }
        r => r,
    }
}

/// `LARP_WAVE_WHOLE` ([`ports::wave_whole`]): a console wave64 compute program as the console
/// runs it, on a host of 32-lane waves: two console lanes to a host thread ([`lane_pairs`]),
/// or the two host waves exchanging every wave-wide value, first-lane reads included
/// ([`lower::with_console_first`]), with the per-lane branches around those places taken by
/// the whole wave ([`widen`]). None where neither translates so.
fn console_wave_form(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Option<HostShader> {
    // what the lowering asks for, as `emit_forms` sets it
    let _rules = by_hash::enter(by_hash::rules(c));
    let _hash = by_hash::enter_hash(by_hash::hash(c));
    let _scope = ports::enter_scope(by_hash::hash(c), native.stage);
    let _lowering = by_hash::enter_lowering(by_hash::lowering(c));
    let paired = or_measured(|| lane_pairs(c, native, p));
    #[cfg(test)]
    form_said("two lanes to a thread", &paired);
    lower::take_absent();
    lower::take_own_halves();
    if let Ok((shader, Some(32))) = paired {
        ports::wave_whole_made(0, by_hash::hash(c));
        return Some(shader);
    }
    if ports::wave_whole_exchanges() {
        for per_lane_resources in [false, true] {
            let first = (!per_lane_resources).then_some((st, io, res));
            let whole = or_measured(|| lower::with_console_first(|| lower::with_whole_wave(|| widen(c, native, p, per_lane_resources, first))));
            #[cfg(test)]
            form_said("the console's wave", &whole);
            lower::take_needs();
            lower::take_absent();
            if let Ok((shader, wave)) = whole
                && !lower::take_own_halves()
                && wave != Some(64)
            {
                ports::wave_whole_made(1, by_hash::hash(c));
                return Some(shader);
            }
        }
    }
    lower::take_own_halves();
    ports::wave_whole_made(2, by_hash::hash(c));
    None
}

/// `LARP_LANE_EXACT`: a compute program that reads or writes other lanes where a lane of the
/// wave may be missing (`lower::Lower::lanes_there`), with the per-lane branches around that
/// code taken by the whole wave ([`widen`]), so that every lane is there as on the console.
/// Where the console's wave is the host's (or the code stays in a half that is one) no barrier
/// is added; a console wave that is two host waves meets at each such branch, only where the
/// thread group is that one console wave. None where it does not translate so.
fn whole_wave_form(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Option<HostShader> {
    // what the lowering asks for, as `emit_forms` sets it
    let _rules = by_hash::enter(by_hash::rules(c));
    let _hash = by_hash::enter_hash(by_hash::hash(c));
    let _scope = ports::enter_scope(by_hash::hash(c), native.stage);
    let _lowering = by_hash::enter_lowering(by_hash::lowering(c));
    // (the resources tracked on the widened form; where a waterfall loop's proof is lost there,
    // on the per-lane form: [`widen`])
    for per_lane_resources in [false, true] {
        let first = (!per_lane_resources).then_some((st, io, res));
        let whole = lower::with_whole_wave(|| widen(c, native, p, per_lane_resources, first));
        #[cfg(test)]
        form_said("the whole wave", &whole);
        lower::take_needs();
        lower::take_absent();
        #[cfg(test)]
        WHOLE_FORM.with_borrow_mut(|n| {
            n.push(match &whole {
                Ok((_, Some(64))) if host_uses_wave32() => Err("asks for waves of 64 lanes".to_owned()),
                Ok(_) => Ok(()),
                Err(e) => Err(e.to_string()),
            })
        });
        if let Ok((shader, wave)) = whole
            && !(wave == Some(64) && host_uses_wave32())
        {
            ports::lane_exact_made(true);
            return Some(shader);
        }
    }
    None
}

#[cfg(test)]
thread_local! {
    /// For the tests: what became of each whole-wave form tried on this thread
    /// ([`whole_wave_form`]), with the reason where it was refused.
    pub(crate) static WHOLE_FORM: std::cell::RefCell<Vec<Result<(), String>>> = const { std::cell::RefCell::new(Vec::new()) };
    /// For the tests: the whole-wave form of a program no other form translates is taken.
    pub(crate) static WHOLE_ALONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`emit`], in the forms tried without `LARP_LANE_EXACT`'s.
fn emit_any(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    let all = {
        let _scope = ports::enter_scope(by_hash::hash(c), native.stage);
        ports::gone_all()
    };
    let named = by_hash::stripped_gone(c);
    let made = |marks: bool| {
        ir::with_gone(marks, || {
            match emit_forms(c, native, p, st, io, res) {
                // A descriptor only measured: once more with eight-dword loads taken for 2D
                // images ([`lower::with_measured_descriptors`]).
                Err(ShaderError::Unsupported { what, .. }) if what == lower::ONLY_DATA => {
                    lower::with_measured_descriptors(|| emit_forms(c, native, p, st, io, res))
                }
                r => r,
            }
        })
    };
    if named || !all {
        return made(named);
    }
    // `LARP_GONE_ALL`: where the marks leave a program no form of 32-lane waves, the host refuses
    // its pipeline and the pass is never run (ffa3a7645374474b and 98fef92f7a6d825e on an RTX
    // 5080): it keeps the form it has without them.
    let (marked, wide) = ir::left_wide(|| made(true));
    if (wide || marked.is_err()) && ports::gone_all_falls_back() { made(false) } else { marked }
}

/// [`emit`]: the forms tried.
fn emit_forms(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    // (what an earlier program's lowering on this thread left behind)
    lower::take_needs();
    lower::take_live_quads();
    ports::take_mesh_passes_idle();
    // the rules of this one program, for every form of it tried below
    let _rules = by_hash::enter(by_hash::rules(c));
    let _hash = by_hash::enter_hash(by_hash::hash(c));
    // whether `LARP_XLATE_SCOPE` has the governed switches act on it ([`ports::lets`])
    let _scope = ports::enter_scope(by_hash::hash(c), native.stage);
    // and its lowering details by its own hash ([`by_hash::Lowering`])
    let _lowering = by_hash::enter_lowering(by_hash::lowering(c));
    // A program named in [`by_hash`]: each host wave as a wave of its own, where its wave-wide
    // values are the allocation idiom's ([`lower::wave_local`]), before the form that has the
    // two host waves exchange them.
    if by_hash::rule(c) == Some(by_hash::Rule::LocalWaves)
        && native.stage == HwStage::Cs
        && native.wave64
        && host_uses_wave32()
        && lower::wave_local(p, st).is_ok()
    {
        let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
        if matches!(&local, Ok((_, wave)) if *wave != Some(64)) {
            return local.map(|(shader, _)| shader);
        }
    }
    let mut original = emit_program(c, native, p, st, io, res);
    // `LARP_MESH_PASSES`: a mesh program whose loop was left without the early end is
    // translated again without the switch: the counts noted for it are code for nothing,
    // and a program left as it was is the program with the switch off, byte for byte.
    if ports::take_mesh_passes_idle() {
        original = ports::without_mesh_passes(|| emit_program(c, native, p, st, io, res));
    }
    // A console wave64 compute program on a host of 32-lane waves that
    // still needs 64 lanes, or whose cross-lane code sits where not every
    // lane runs: once more with its early-outs left out
    // ([`ir::without_early_outs`]), which is what usually keeps the whole
    // body from being a block every lane runs.
    let stuck = match &original {
        Ok((_, wave)) => *wave == Some(64),
        Err(ShaderError::Unsupported { what, .. }) => lower::needs_every_lane(what),
        Err(_) => false,
    };
    // (a mask with lanes elsewhere is only helped by the exact forms: not by each half-wave
    // on its own)
    let exact_only = matches!(&original, Err(ShaderError::Unsupported { what, .. }) if *what == lower::MASK_ELSEWHERE);
    if stuck && native.stage == HwStage::Cs && native.wave64 && host_uses_wave32() {
        let done = |r: &Result<(HostShader, Option<u32>), ShaderError>| matches!(r, Ok((_, wave)) if *wave != Some(64));
        // A program named in [`by_hash`]: as the console runs it, two console lanes to a
        // host thread ([`lane_pairs`]).
        if by_hash::rule(c) == Some(by_hash::Rule::LanePairs) {
            let paired = lane_pairs(c, native, p);
            if done(&paired) {
                return paired.map(|(shader, _)| shader);
            }
        }
        // Each host wave as a wave of its own (`lower::with_local_waves`),
        // for programs still stopped where not every lane runs. Where the
        // wave operations are the allocation idiom ([`lower::wave_local`])
        // that is exact. Other programs are taken the same way last of all,
        // each half-wave giving its own results (approximate: a tile-wide
        // result becomes two half-tile ones).
        let idiom = |p: &ir::Program, st: &structure::Structured| {
            #[cfg(test)]
            xlate_cpu_tests::note_idiom();
            match lower::wave_local(p, st) {
                Ok(()) => true,
                Err(_) => false,
            }
        };
        // The program in two other forms: without its early-outs, and
        // without any branch that only skips code no lane is left for.
        let form = |p: Option<ir::Program>| {
            #[cfg(test)]
            xlate_cpu_tests::note_form();
            p.and_then(|p| {
                let st = structure::structure(&p).ok()?;
                let io = io::raise(&p, native).ok()?;
                let res = resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
                Some((p, st, io, res))
            })
        };
        // A program named in [`by_hash`]: as the console runs it. No skip is left out (a
        // lane the console keeps out of a region stays out of it), the per-lane branches
        // around its cross-lane code are the whole wave's ([`widen`]), and the two host
        // waves exchange there.
        if by_hash::rule(c) == Some(by_hash::Rule::WaveWide) {
            let again = widen(c, native, p, false, Some((st, io, res)));
            if done(&again) {
                return again.map(|(shader, _)| shader);
            }
        }
        // A program named in [`by_hash`]: as the console runs it. No skip is left out (a
        // lane the console keeps out of a region stays out of it), the per-lane branches
        // around its cross-lane code are the whole wave's ([`widen`]), the two host waves
        // exchange there, and first-lane reads of values made of scalars need no exchange
        // ([`lower::with_made`]).
        if by_hash::rule(c) == Some(by_hash::Rule::WaveWideMade) {
            let again = lower::with_made(|| widen(c, native, p, false, Some((st, io, res))));
            if done(&again) {
                return again.map(|(shader, _)| shader);
            }
        }
        let forms = [form(ir::without_early_outs(p)), form(ir::without_skips(p, false))];
        for f in &forms {
            if let Some((p, st, io, res)) = f {
                let again = emit_program(c, native, p, st, io, res);
                if done(&again) {
                    return again.map(|(shader, _)| shader);
                }
            }
        }
        // The form with every skip left out that the code after it cannot see
        // ([`ir::without_skips`]): made where it is first tried (below), taken again last.
        let mut deep = None;
        // exact first: each host wave on its own where that is exact (the idiom, every
        // form; no barriers), then the other exact forms; then approximate
        for exact in [true, false] {
            if !exact {
                // Before anything approximate, the exact forms that cost group barriers.
                // Every skip left out that the code after it cannot see
                // ([`ir::without_skips`], `deep`): most of the body is then code every
                // lane runs, where the two host waves can exchange.
                let deep = deep.get_or_insert_with(|| form(ir::without_skips(p, true)));
                if let Some((p, st, io, res)) = &*deep {
                    let again = emit_program(c, native, p, st, io, res);
                    if done(&again) {
                        return again.map(|(shader, _)| shader);
                    }
                }
                // A program named in [`by_hash`]: as the console runs it. The branches around
                // its wave-wide values are taken by the whole console wave ([`widen`], on the
                // program as it is: no skip is left out, so a wave with no lane left for a
                // region stays out of it as on the console), and the two host waves exchange
                // those values there.
                if by_hash::rule(c) == Some(by_hash::Rule::ConsoleBranches) {
                    let again = lower::with_console_branches(|| widen(c, native, p, true, None));
                    if done(&again) {
                        return again.map(|(shader, _)| shader);
                    }
                }
            }
            if exact_only {
                continue;
            }
            // The program as it is before its other forms: a host wave on
            // its own may leave at an early-out as the console's wave does,
            // so nothing is gained by leaving the early-outs out, and
            // without them the lanes and groups the console drops after a
            // few loads walk every loop on whatever their records hold
            // (CS_Prop_BatchCull and CS_Tree_BatchCull: counts and offsets
            // read from the heap, in loops nested three deep).
            if idiom(p, st) == exact {
                let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                if done(&local) {
                    return local.map(|(shader, _)| shader);
                }
            }
            for f in &forms {
                if let Some((p, st, io, res)) = f
                    && idiom(p, st) == exact
                {
                    let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                    if done(&local) {
                        return local.map(|(shader, _)| shader);
                    }
                }
            }
        }
        if !exact_only {
            // Last: every mask and lane read per host wave.
            for f in &forms {
                if let Some((p, st, io, res)) = f {
                    let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                    if done(&local) {
                        return local.map(|(shader, _)| shader);
                    }
                }
            }
            let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
            if done(&local) {
                return local.map(|(shader, _)| shader);
            }
        }
        // Last of all: the per-lane branches around the places still stopped taken as the
        // console takes them, by the whole wave at once ([`widen`]), at two group barriers per
        // such branch, for a program every other form left at 64 lanes. It comes after every
        // other form because it puts group barriers inside branches and loops, and four runs
        // lost the card in a submission of two programs that had just moved to it
        // (`ptfx_CS_lightAtlas_Sprite` and `_Trail`); those programs are taken by an earlier
        // form and never get here. A program left at 64 lanes is refused by a host of 32-lane
        // waves (its pipeline fails, E_INVALIDARG on an RTX 5070), so it never runs either
        // way. On an RTX 5070 this brings `CS_Tiling_Generate_Opaque` and `CS_Visibility` to
        // 32 lanes.
        let deep = deep.get_or_insert_with(|| form(ir::without_skips(p, true)));
        let bases = [
            deep.as_ref().map(|f| &f.0),
            forms[1].as_ref().map(|f| &f.0),
            forms[0].as_ref().map(|f| &f.0),
            Some(p),
        ];
        if let Some(base) = bases.into_iter().flatten().next() {
            let first = std::ptr::eq(base, p).then_some((st, io, res));
            let again = widen(c, native, base, false, first);
            if done(&again) {
                return again.map(|(shader, _)| shader);
            }
        }
        // Still at 64 lanes: the host refuses the pipeline (E_INVALIDARG) and the program
        // never runs. Once more without the cautious half of the stall guard of
        // `ir::without_skips` (a skip kept in front of any region that reads lanes and has a
        // loop; one in front of a loop that provably never ends for an empty wave stays): with
        // it CS_CalcRasterClassificationListCounts (eae3498e6553afa8) and its two variants
        // (67353810417f6c19, 4e9b58cc637d9272) keep the skip in front of the thread-0 prefix sum
        // over the group's waves (0xfb8 in eae3...), whose two loops are bounded by scalar
        // counters and end on any wave, and an RTX 4070 refused all three.
        if matches!(&original, Ok((_, Some(64)))) {
            if ir::stall_guard_off() {
                ir::note_still_wide();
            } else {
                let (again, wide) =
                    ir::without_stall_guard(|| emit_forms(c, native, p, st, io, res));
                if again.is_ok() && !wide {
                    return again;
                }
            }
        }
    }
    // SCC of a mask operation joined with a scalar test behind a per-lane skip (the 32-lane
    // trace programs), or a scalar descriptor joined there (`lower::Lower::split_join`): right
    // once the wave takes that skip together ([`widen`]; the lowering has named the skipped
    // blocks).
    let original = match original {
        Err(ShaderError::Unsupported { what, .. })
            if native.stage == HwStage::Cs && what == lower::LANE_MASK =>
        {
            let initial_needs = lower::take_needs();
            let initial_wide = if initial_needs.is_empty() {
                Vec::new()
            } else {
                lower::branches_around_of(p, st, res, &initial_needs).unwrap_or_default()
            };
            let again = widen_with(c, native, p, false, initial_wide, Some((st, io, res)));
            match again {
                Ok(_) => again,
                // (a descriptor joined after a per-lane skip: each lane's own, non-uniform,
                // rather than no translation)
                Err(_) => lower::with_split_joins(|| emit_program(c, native, p, st, io, res)),
            }
        }
        other => other,
    };
    if host_uses_wave32() && matches!(&original, Ok((_, Some(64)))) {
        ir::note_still_wide();
    }
    let original = original.map(|(shader, _)| shader);
    // Retry unsupported programs only. Threading can separate an unknown
    // register value from its apparent use on a mutually exclusive path.
    if !matches!(original, Err(ShaderError::Unsupported { .. })) {
        return original;
    }
    let edges = threading::constant_edges(p, st);
    if edges.is_empty() {
        return original;
    }
    let p = ir::thread_edges(p, &edges)?;
    let st = structure::structure(&p)?;
    let io = io::raise(&p, native)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    match emit_program(c, native, &p, &st, &io, &res) {
        // (a descriptor joined after a per-lane skip, as above: each lane's own rather than
        // no translation)
        Err(ShaderError::Unsupported { what, .. }) if what == lower::LANE_MASK => {
            lower::with_split_joins(|| emit_program(c, native, &p, &st, &io, &res))
        }
        r => r,
    }
    .map(|(shader, _)| shader)
}

#[cfg(test)]
thread_local! {
    /// How many branches the last [`widen`] on this thread took wave-wide, for tests.
    pub(super) static WIDENED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `p` (a console wave64 compute program on a host of 32-lane waves) with the per-lane
/// branches around its cross-lane code taken wave-wide ([`structure::structure_wide`]): the
/// lowering names the blocks where the two host waves must meet and could not
/// (`lower::take_needs`), the branches whose regions hold them are widened, and so on until
/// it translates or a branch cannot be widened. Only where a thread group is one console
/// wave: with several, the waves of a group would decide differently and a barrier inside
/// such a branch would wait for threads that never come.
///
/// `per_lane_resources`: the resources are tracked on the per-lane form of the program
/// instead of the widened one. A waterfall loop is proven on what a lane knows where it
/// enters the loop ([`resource::track`]); inside a widened branch a lane knows nothing of
/// its own EXEC bit, the proof fails, and the loop's first-lane read would be exchanged
/// between the host waves inside a loop each lane leaves on its own. The loop is the same
/// console code either way: a lane in EXEC is served on the pass that reads its own value,
/// and a lane outside EXEC (which the per-lane form does not bring there) has every
/// instruction of the loop masked off and leaves after one pass.
fn widen(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    per_lane_resources: bool,
    first: Option<(&structure::Structured, &io::Io, &resource::Resources)>,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    widen_with(c, native, p, per_lane_resources, Vec::new(), first)
}

/// [`widen`], with the branches of `initial_wide` wide from the first round on. `first`: the
/// caller's structure, IO and resources of `p` (`structure(p)`, no branch wide), taken for the
/// first round when it has none wide rather than made again.
fn widen_with(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    per_lane_resources: bool,
    initial_wide: Vec<usize>,
    first: Option<(&structure::Structured, &io::Io, &resource::Resources)>,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    const NOT: ShaderError = ShaderError::Unsupported {
        offset: 0,
        what: "wave-wide branches in a thread group of several console waves",
    };
    match native.io {
        // (a program whose waves are the host's meets no one: no barrier, any group)
        crate::native::StageIo::Cs(_) if !(native.wave64 && host_uses_wave32()) => {}
        crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() == 64 => {}
        // (`LARP_LANE_EXACT`: a group of at most half a console wave is one host wave: no other
        // half to ask)
        crate::native::StageIo::Cs(cs) if lower::whole_wave() && cs.threads.iter().product::<u32>() <= 32 => {}
        // (`LARP_LANE_EXACT`: the halves share nothing, each host wave asks itself)
        crate::native::StageIo::Cs(_) if lower::whole_wave() && lower::halves_apart(p) => {}
        _ => return Err(NOT),
    }
    let mut wide: std::collections::HashSet<usize> = initial_wide.into_iter().collect();
    let per_lane = if per_lane_resources {
        let st = structure::structure(p)?;
        Some(resource::track(p, &native.layout, native.stage, Some(&st))?)
    } else {
        None
    };
    // (a first round with no branch wide is `structure(p)`: the caller's, when it has it)
    let mut first = first.filter(|_| !per_lane_resources && wide.is_empty());
    loop {
        let (made_st, made_io, tracked);
        let (st, io, res) = match first.take() {
            Some(f) => f,
            None => {
                made_st = structure::structure_wide(p, &wide)?;
                made_io = io::raise(p, native)?;
                let res = match &per_lane {
                    Some(res) => res,
                    None => {
                        tracked = resource::track(p, &native.layout, native.stage, Some(&made_st))?;
                        &tracked
                    }
                };
                (&made_st, &made_io, res)
            }
        };
        lower::take_needs();
        let r = emit_program(c, native, p, st, io, res);
        let needs = lower::take_needs();
        // (or translated for 64-lane waves still: shared memory read and written where not
        // every lane runs, whose blocks the lowering names too)
        let stuck = matches!(&r, Err(ShaderError::Unsupported { what, .. })
                if lower::needs_every_lane(what) || *what == lower::LANE_MASK && !needs.is_empty())
            || matches!(&r, Ok((_, Some(64)))) && !needs.is_empty();
        if !stuck {
            // The console-wave form ([`lower::with_made`]) gives every thread the console
            // wave's scalars only if none written where some lanes run is read where the
            // others run too (a thread that skipped the writer would hold another value):
            // refused otherwise.
            if lower::made_on() && r.is_ok() {
                let escapes = lower::scalar_escapes(p, st);
                if escapes.is_none_or(|e| !e.is_empty()) {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "a scalar written where some lanes run, read where the others run",
                    });
                }
            }
            // (`LARP_WAVE_WHOLE`: a scalar of the wave that a lane no longer there would hold an
            // older value of: the branches it left by are taken by the whole wave)
            if lower::console_first() && r.is_ok() {
                const STALE: ShaderError = ShaderError::Unsupported {
                    offset: 0,
                    what: "a scalar of the wave read by a lane that was not there when it was written",
                };
                let Some(alike) = alike::find(p, st, &res.waterfall.reads) else { return Err(STALE) };
                let around: Vec<usize> = alike.stale(p, st).into_iter().flat_map(|s| s.around).collect();
                if !around.is_empty() {
                    let before = wide.len();
                    wide.extend(around.into_iter().filter(|&b| st.wave_any[b].is_some()));
                    if wide.len() == before {
                        return Err(STALE);
                    }
                    continue;
                }
            }
            #[cfg(test)]
            WIDENED.set(wide.len());
            return r;
        }
        let mut more: Vec<usize> = lower::branches_around_of(p, st, res, &needs)
            .unwrap_or_default()
            .into_iter()
            .filter(|b| !wide.contains(b))
            .collect();
        // (`LARP_LANE_EXACT`: the test of a loop each lane leaves on its own, which lies in no
        // branch's region but is passed again by the lanes still going around)
        if lower::whole_wave() {
            let tests = lower::own_loop_tests(st).unwrap_or_default();
            more.extend(needs.iter().copied().filter(|&b| {
                tests.get(b).copied().unwrap_or(false) && st.wave_any[b].is_some() && !wide.contains(&b)
            }));
            more.sort_unstable();
            more.dedup();
        }
        if more.is_empty() {
            #[cfg(test)]
            WIDENED.set(wide.len());
            return r;
        }
        wide.extend(more);
    }
}

/// The bits of a corner's vertex index in a mesh primitive export. The hardware's export
/// gives each corner ten bits: a 9-bit index and above it the corner's edge flag (bits 9,
/// 19 and 29), which is no part of the index. `LARP_MESH_EDGE_FLAGS=1` reads it so;
/// without it all ten bits are taken as the index, and a primitive with an edge flag set
/// names a vertex past the declared count and is culled.
fn corner_index_mask() -> u32 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("LARP_MESH_EDGE_FLAGS").is_some_and(|v| v == "1")) {
        0x1FF
    } else {
        0x3FF
    }
}

/// A console wave64 compute program for a host of 32-lane waves, exact and without a group
/// barrier in its body: the program as the console runs it, each host thread running two
/// console lanes.
///
/// Every branch on a lane mask is taken by the whole wave ([`structure::structure_wide`]
/// with all of them), so the lanes of a wave stay together from the first instruction to the
/// last as on the console, EXEC is a guard on each vector instruction, and a scalar register
/// holds the wave's one value. Lowered as for a host of 64-lane waves, that is the console's
/// program lane for lane. [`lower::with_lane_pairs`] then gives each host thread lanes `n` and
/// `n + 32` of a console wave: a host wave of 32 holds all 64, and a ballot, a reduction, a
/// first-lane read is the console wave's without anything crossing between host waves.
///
/// For a thread group of whole console waves that uses no group memory (the console waves of
/// a group then share nothing; each is a host wave of the group's `threads / 2` host
/// threads).
fn lane_pairs(c: &Container, native: &NativeProgram, p: &ir::Program) -> Result<(HostShader, Option<u32>), ShaderError> {
    let per_lane = structure::structure(p)?;
    let wide: std::collections::HashSet<usize> =
        (0..p.blocks.len()).filter(|&b| per_lane.wave_any.get(b).copied().flatten().is_some()).collect();
    let st = structure::structure_wide(p, &wide)?;
    let io = io::raise(p, native)?;
    let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
    lower::take_needs();
    let r = lower::with_lane_pairs(|| emit_program(c, native, p, &st, &io, &res));
    lower::take_needs();
    r
}

/// The translated program, and the wave size it requires of the host.
fn emit_program(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let r = emit_program_once(c, native, p, st, io, res);
    #[cfg(test)]
    {
        xlate_cpu_tests::note_attempt(&r);
        xlate_cpu_tests::say_attempt(p, &r);
    }
    r
}

/// [`emit_program`]: one attempt.
fn emit_program_once(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    #[cfg(test)]
    lower::take_lane_uses();
    lower::take_own_halves();
    let sig = |fourcc| -> Result<Vec<container::SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    let mut outputs = sig(FourCC::OSG1)?;
    // Interpolation as the console container's PSV0 declares it, falling back
    // to DXC's defaults when no PSV0 is present; pixel inputs that are read
    // also get the mode their barycentrics say.
    let psv_modes = c
        .part(FourCC::PSV0)
        .and_then(|p| psv_interps(p.data, pixel));
    let interpolated = if pixel { &mut inputs } else { &mut outputs };
    for e in interpolated {
        let from_psv = psv_modes.as_ref().and_then(|m| {
            let key = match e.row {
                Some(r) => (true, r, e.col, 0),
                None => (false, 0, 0, e.kind),
            };
            m.get(&key).copied().filter(|&mode| mode != 0)
        });
        e.interp = from_psv.unwrap_or(match (e.kind, e.comp) {
            (3, _) => 4,
            // Constant, as DXC declares it (the AMD compiler crashed on a
            // front face without a mode).
            (13, _) => 1,
            // Until a read says which mode (`lower`).
            (28, _) => 2,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        });
    }
    // With a conservative depth output (SV_DepthLessEqual, GreaterEqual) DXIL
    // wants the position centroid (or per sample), as DXC declares it then.
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            if !matches!(e.interp, 5 | 7) {
                e.interp = 5;
            }
        }
    }
    // Per-primitive outputs are constant. The console never exports a
    // primitive id or cull flag a mesh shader writes (it culls with the
    // primitive export), so those rows are left out.
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| !matches!(e.kind, 10 | 30));
    for e in &mut prims {
        e.interp = 1;
    }
    // A mesh group's id arrives multiplied by max(threads, vertices,
    // primitives) (the code divides by that); the thread count is in PSV0
    // from runtime info version 2 on.
    // shortcut: older containers fall back to the group's lane count, right
    // when the HLSL group fills its waves (the title's do).
    let mesh_stride = match &native.io {
        crate::native::StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|p| p.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };
    let parts = lower::Parts {
        native,
        p,
        st,
        io,
        res,
        inputs,
        outputs,
        prims,
        mesh_stride,
    };
    let l = lower::with_idle_lds_reads(by_hash::idle_lds_reads(c), || lower::lower(&parts))?;
    let wave_size = l.wave_size;
    let shader = HostShader {
        stage: native.stage,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: l
            .samplers
            .iter()
            .enumerate()
            .map(|(n, &w)| {
                let mut s = StaticSampler::from_words(w);
                if l.cmp_samplers >> n & 1 != 0 {
                    s.filter |= 0x80;
                }
                s
            })
            .collect(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        half_views: l.half_views,
        half_accesses: l.half_accesses,
        lds_meetings: l.lds_meetings,
        constant_reads: l.constant_reads,
        slot_views: l.slot_views,
        direct_constants: l.direct_constants,
        static_views: l.static_views,
    };
    Ok((shader, wave_size))
}

/// Per-element interpolation modes from a console container's `PSV0` part,
/// keyed by `(allocated, row, col, unallocated_kind)`.
fn psv_interps(
    d: &[u8],
    inputs: bool,
) -> Option<std::collections::HashMap<(bool, u32, u8, u8), u8>> {
    use crate::dxbc::u32_at;
    let info_sz = u32_at(d, 0).ok()? as usize;
    if info_sz < 36 || 4 + info_sz > d.len() {
        return None;
    }
    let in_el = usize::from(*d.get(4 + 28)?);
    let out_el = usize::from(*d.get(4 + 29)?);
    let mut pos = 4 + info_sz;
    let res_cnt = u32_at(d, pos).ok()? as usize;
    pos += 4;
    if res_cnt > 0 {
        let res_sz = u32_at(d, pos).ok()? as usize;
        pos = pos.checked_add(4)?.checked_add(res_cnt.checked_mul(res_sz)?)?;
    }
    let str_len = u32_at(d, pos).ok()? as usize;
    pos = pos.checked_add(4)?.checked_add(str_len)?;
    let idx_cnt = u32_at(d, pos).ok()? as usize;
    pos = pos.checked_add(4)?.checked_add(idx_cnt.checked_mul(4)?)?;
    if pos >= d.len() {
        return Some(std::collections::HashMap::new());
    }
    let el_sz = u32_at(d, pos).ok()? as usize;
    pos += 4;
    if el_sz < 14 {
        return None;
    }
    let (start, count) = if inputs { (0, in_el) } else { (in_el, out_el) };
    let end = start.checked_add(count)?;
    if pos.checked_add(end.checked_mul(el_sz)?)? > d.len() {
        return None;
    }
    let mut out = std::collections::HashMap::with_capacity(count);
    for k in start..end {
        let e = &d[pos + k * el_sz..pos + (k + 1) * el_sz];
        let alloc = e[10] >> 6 & 1 != 0;
        let key = if alloc {
            (true, u32::from(e[9]), (e[10] >> 4) & 3, 0)
        } else {
            (false, 0, 0, e[11])
        };
        out.insert(key, e[13]);
    }
    Some(out)
}

/// The rows of an `ISG1`/`OSG1` part.
fn signature(part: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(part, at + 4)? as usize;
        let name = part
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let mask = *part
            .get(at + 24)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if u32_at(part, at + 28)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a minimum-precision signature element",
            });
        }
        if u32_at(part, at)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a signature element of another stream",
            });
        }
        let kind = match u32_at(part, at + 12)? {
            0 => 0,
            1 => 3,
            2 => 6,
            3 => 7,
            4 => 4,
            5 => 5,
            6 => 1,
            7 => 10,
            8 => 2,
            9 => 13,
            10 => 12,
            64 => 16,
            65 => 17,
            66 => 14,
            67 => 19,
            68 => 18,
            69 => 20,
            70 => 15,
            23 => 28, // barycentrics
            25 => 30, // cull primitive
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a system value in the signature",
                });
            }
        };
        // 16-bit elements are declared 32-bit; reading or writing one
        // converts (16-bit values travel packed on the console).
        let raw = u32_at(part, at + 16)?;
        let comp = match (kind, raw) {
            // DXIL declares the front face a uint (the validator insists).
            (13, _) => 5,
            (_, 1 | 4) => 5,
            (_, 2 | 5) => 4,
            (_, 3 | 6) => 9,
            (_, c) => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: match c {
                        0 => "a signature element of unknown type",
                        _ => "a 64-bit signature element",
                    },
                });
            }
        };
        let register = u32_at(part, at + 20)?;
        out.push(container::SigElement {
            name: String::from_utf8_lossy(name).into_owned(),
            index: u32_at(part, at + 8)?,
            kind,
            comp,
            interp: 0,
            row: (register != u32::MAX).then_some(register),
            col: mask.trailing_zeros().min(3) as u8,
            cols: mask.count_ones().max(1) as u8,
            usage: 0,
            half: (4..=6).contains(&raw),
        });
    }
    Ok(out)
}
