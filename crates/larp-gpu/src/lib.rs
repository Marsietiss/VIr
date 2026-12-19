//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

mod submitzones;
mod submitahead;
pub mod framewaits;
#[cfg(feature = "aftermath")]
mod aftermath;
mod allocators;
mod amortize;
mod askwhy;
/// `LARP_D3D12_BACKGROUND`: the runtime's background shader work switched off.
mod background;
mod compact;
mod texheap;
mod barriers;
mod sched;
mod framegraph;
mod seams;
/// GPU-WAITS-1 (`LARP_LAYER_WAIT_EXACT`): the layer's waits between the host queues, exact.
mod layerwait;
mod sendjoin;
mod copywait;
mod twinskip;
// dl{
#[cfg(feature = "defer-lists")]
mod sendearly;
// }dl
mod dryclock;
mod narrow;
mod uavtarget;
mod drawlean;
mod list7direct;
/// OWN-LEADS-1 (C): `LARP_MESH_BATCH=count`, the mergeable mesh-draw census.
mod mesh_batch;
mod burstlogs;
mod dirtyspans;
mod donorsw;
mod cullfirst;
mod cullcount;
mod byteviews;
mod pix;
mod made;
mod glasshistory;
mod heaps;
mod sparse;
pub mod cardmem;
pub mod cachefill;
mod hostmem;
mod poolheap;
mod ownedslab;
mod copyheaps;
pub mod heapfeed;
mod heapmirror;
/// What ends the host's render passes, counted.
#[cfg(feature = "diagnostics")]
mod passes;
pub mod pager;
pub mod ramcut;
pub mod cardonly;
/// RAM-60: cold title CPU memory out of the working set (`LARP_RAM_COLD`, off by default).
pub mod coldram;
pub mod ramheap;
pub mod pieces;
/// Streamed mip levels on the card, under handles (in the title's memory's place).
pub mod mips;
mod bufobj;
/// The title's freed view slots, held back from its pool while lists in flight can name them.
pub mod slotfree;
/// Diagnostics: what each host descriptor shows, and those that show a destroyed object.
mod shows;
/// Diagnostics: the slots a material's texture-index table names, by what each names.
#[cfg(feature = "diagnostics")]
pub mod tableslots;
pub mod bvh;
pub mod dlss;
pub mod dlssfg;
/// The swap chain's own queue (`LARP_PRESENT_QUEUE=1`, off unless asked).
mod present_queue;
/// The programs of the title's depth of field, listed; nothing acts on them yet.
pub mod dof;
pub mod mfg;
pub mod slfg;
pub mod rr;
pub mod reflections;
pub mod ffx;
pub mod fsr;
mod fsrfg;
mod mvfg;
pub mod capture;
pub mod console;
pub mod control;
pub mod copyback;
#[cfg(feature = "diagnostics")]
mod constcheck;
#[cfg(feature = "diagnostics")]
pub mod passrec;
#[cfg(feature = "diagnostics")]
mod copystat;
/// The diagnostics build's counting allocator, for the binary to wrap its
/// own in.
#[cfg(feature = "diagnostics")]
pub use copystat::Counting;
pub mod descriptor;
pub mod device;
mod draw;
// MESH-ALLOC-2: the repack pass + census infrastructure. Its in-game callers (the meshlet
// buffer repack at piece creation + the dispatch expansion) are wired once the per-program
// meshlet layout is recovered (the census run, U_Lim); until then the declaration is gated
// inert in release, so this is exercised by its unit tests and the shader device test.
#[allow(dead_code)]
mod mesh_repack;
mod memcard;
mod perf_flags;
pub use perf_flags::opt_fence_wait;
pub mod dxgi;
pub mod fence;
pub mod frame;
mod finals;
pub mod cardzones;
mod drawcounts;
mod fillclose;
mod formatviews;
mod halves;
mod native;
mod frameword;
mod jittercycle;
mod logviews;
mod noiselayer;
mod probehistory;
mod probewords;
mod rayhits;
mod readpixels;
pub mod hdr;
pub mod hwinfo;
pub(crate) mod hudless;
mod host;
pub mod nvapi;
mod indirect;
mod prepass_recovery;
pub mod list;
#[cfg(feature = "diagnostics")]
mod loopreport;
pub mod object;
pub mod overlay;
mod output_mode;
pub mod pipeline;
mod primitive;
pub mod query;
pub mod queue;
mod queues;
mod record_stats;
pub mod reflex;
pub mod regions;
mod residency;
mod spec;
pub mod resource;
pub mod root;
pub mod rootsize;
mod omm;
mod rt;
mod sampler;
mod sessionwatch;
mod slowdown;
pub mod shader_cache;
pub mod shader_replace;
pub mod sharpen;
mod memory;
mod shadow;
mod safecopy;
mod staging;
#[cfg(feature = "diagnostics")]
mod nullviews;
#[cfg(feature = "diagnostics")]
mod skinstat;
pub mod signature;
pub mod texevents;
#[cfg(feature = "diagnostics")]
mod pickwatch;
#[cfg(feature = "diagnostics")]
mod texlevels;
mod tdr;
mod texture;
mod titleviews;
mod upscaletimes;
pub mod planes;
mod stall;
pub mod stallwatch;
/// `LARP_CPU_HELP` (CPU-HELP-1): the spare CPU of a card-bound frame on stutter work, under a per-frame budget.
pub mod cpuhelp;
mod drivercache;
mod reuse;
pub mod streamed;
pub mod tablefill;
mod vmcalls;
/// MEM-PRO2 round 8: card memory nothing reads in play, its release and proof lines.
mod vramcut;
mod watch;
pub(crate) mod widen;
pub mod wcheap;
pub mod wcdemand;
#[cfg(feature = "diagnostics")]
mod writers;

pub use host::{
    WindowMessageHandler, alt_enter, configure_frame_ccd, device_removed, dispatch_presenter_message, erase_background,
    forget_title_window, is_noted_title_window, is_title_window, log_removal_context,
    note_title_window, on_alt_enter, on_every_report, on_failure, on_frame_thread, prewarm_depth_planes,
    on_presenter_message, on_report, presentation_hwnd, set_borderless, set_late_most_live, window_destroyed,
};
pub use output_mode::{set_default_present_cap, set_present_size};
pub use hostmem::title_wc_heap;
pub use titleviews::title_memory_view;
/// For the runtime's changes of mapping (`larp-hle` xmem): `f`, a call
/// that maps (`unmap` false) or takes away (true) a view of title memory,
/// timed with our own memory-map calls in diagnostics builds.
pub fn mapping_call<T>(unmap: bool, f: impl FnOnce() -> T) -> T {
    let _zone = if unmap {
        larp_tracy::zone!("title memory: unmap a view")
    } else {
        larp_tracy::zone!("title memory: map a view")
    };
    vmcalls::timed(f, |_| if unmap { vmcalls::Vm::Unmap } else { vmcalls::Vm::Map })
}
/// The runtime's memory-map calls other than mapping a view into a
/// placeholder and taking one away ([`mapping_call`]).
#[derive(Clone, Copy)]
pub enum MappingCall {
    /// Splitting a placeholder around a range before mapping a view there,
    /// or joining the placeholders a range lies over.
    Split,
}
/// For the runtime's other memory-map calls: `f`, a call of kind `kind`,
/// timed with our own memory-map calls in diagnostics builds; `ok` says
/// whether it did what it was asked (a split that failed is counted apart).
pub fn mapping_call_of<T>(kind: MappingCall, f: impl FnOnce() -> T, ok: impl FnOnce(&T) -> bool) -> T {
    let _zone = match kind {
        MappingCall::Split => larp_tracy::zone!("title memory: split a placeholder"),
    };
    vmcalls::timed(f, |r| match kind {
        MappingCall::Split if ok(r) => vmcalls::Vm::Split,
        MappingCall::Split => vmcalls::Vm::SplitFailed,
    })
}
/// Diagnostics, for the runtime's changes of mapping: counts `n` under
/// `what` (0 scattered mappings, 1 their pages, 2 their runs of addresses
/// that follow one another, 3 pages mapped where they are shown already,
/// 4 placeholder splits not made as the range was known to be one
/// placeholder, 5 of those mappings failing all the same).
pub fn mapping_note(what: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    vmcalls::mapping_note(what, n);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (what, n);
}
/// Where a change of title memory's mapping comes from ([`mapping_change`]).
#[derive(Clone, Copy)]
pub enum MappingOrigin {
    /// `XMemMapPhysicalPages` called by `XMemMapPhysicalPagesScatter`, page
    /// by page.
    Scatter,
    /// `XMemMapPhysicalPages` called by the title, returning to `at`; the
    /// title's image is at `image` (0 unknown).
    Title { at: usize, image: usize },
}
/// Diagnostics: one change of title memory's mapping from `origin`, mapping
/// (`map`) or clearing `pages` pages.
pub fn mapping_change(origin: MappingOrigin, map: bool, pages: u64) {
    #[cfg(feature = "diagnostics")]
    vmcalls::mapping_change(origin, map, pages);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (origin, map, pages);
}
pub use watch::{
    ViewShort, kernel_write_begins, kernel_wrote, title_memory_reading, title_memory_remapped,
    title_memory_remapping,
    title_memory_view_again, title_memory_view_call, title_memory_view_cut, title_memory_view_short,
};

pub mod hud_layout;

pub use barriers::set_barrier_probe_live;
pub use host::set_submit_ordered_live;
pub use layerwait::set_exact_live as set_layer_wait_exact_live;
pub use layerwait::set_fresh_live as set_layer_wait_fresh_live;
