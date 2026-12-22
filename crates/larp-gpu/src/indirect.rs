//! Indirect execution's arguments, bounded before the GPU reads them. The
//! title's own compute passes write most of them; a pass we drop or
//! translate wrongly leaves whatever the memory held, and a draw of four
//! billion vertices or a dispatch past the host's limits runs until the
//! host resets the display driver. So active records are copied and clamped
//! on the GPU into a device-local scratch buffer, just before execution, by a
//! compute shader of ours (HLSL compiled by the system's compiler; a 5.1
//! shader with its root signature inside), leaving the title's argument and
//! count buffers untouched.
//!
//! Each clamp of a recording writes a place of the list's scratch buffer
//! of its own (`HostList::indirect_slot`), which stays in the common state
//! as the host copies do: what orders the record's write before the
//! clamp's read is the title's barrier to execute-indirect, widened to the
//! clamp's compute read (`crate::barriers` `Read::widen`), and the clamp's
//! write before the fetch one global barrier after it
//! (`crate::barriers::Wait::ClampAfter`). The budget's words are touched
//! by atomics only (in the source below), between clamps unordered. The
//! executions that read the scratch record no barrier of their own.
//!
//! When a count buffer is given, threads at or past `min(max, count)` return
//! immediately without charging the list's budget or reading uninitialized
//! tail slots. Each list has a budget (2^27 vertex instances or threads,
//! groups counted as 64 threads, mesh groups as 128): active records past it
//! run empty, saturating without 32-bit wraparound so a list of thousands of
//! garbage records cannot run for seconds either.
//!
//! A draw record of 2^23 or more vertices or indices an instance, and a
//! mesh record over 65,535 groups, is a slot the title has not filled (it
//! leaves all ones there): such a record runs empty and charges nothing.
//!
//! The records of every other indirect dispatch are executed as the title
//! made them, unread ([`bounded`]). `LARP_INDIRECT_GUARD` (off by default,
//! [`guard_mode`]) has the five batch cull records the title's processor
//! writes executed from a place of the list's own, which the processor fills
//! when the submission is prepared, with no pass on the card, and says what
//! title memory held of them at the call, at the preparation and at the
//! list's reset.
//!
//! shortcut: the bounds (below 2^23 vertices an instance, 2^26 vertex
//! instances, 65,535 groups per dimension and 2^20 per dispatch,
//! one-dimensional mesh dispatches, the budget) cut legitimate work beyond them; raise them if
//! the title needs more.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use std::sync::atomic::{AtomicU64, Ordering};

use crate::host::{HostList, host};

// Written for both compilers `D3DCompile` may be: Microsoft's and, under
// Wine, vkd3d-shader's, which lacks `ByteAddressBuffer`/`RWByteAddressBuffer`
// methods, `[allow_uav_condition]`, and embedded `[RootSignature(...)]`.
// Root SRVs/UAVs take structured word buffers identically.
const SOURCE: &str = r#"
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    // Bit 0: a count buffer bounds the records. Bit 2: one dispatch,
    // written as SPLIT records of at most 65,535 groups in x each. Bit 3:
    // the check below.
    uint has_count;
    // (In the check: the program's tag.)
    uint count_offset;
};
StructuredBuffer<uint> src_args : register(t0);
StructuredBuffer<uint> count_buf : register(t1);
RWStructuredBuffer<uint> dst_args : register(u0);
// The list's work so far (vertex instances, threads): past the budget,
// records run empty.
RWStructuredBuffer<uint> budget : register(u1);
static const uint BUDGET = 1u << 27;
// The vertices or indices an instance from which a draw record runs empty.
static const uint MOST_DRAW = 1u << 23;
// Groups of one dispatch; more run empty.
static const uint GROUPS = 1u << 20;
static const uint SPLIT = 4;
// Each group charges the budget once: the costs of its records go here,
// one thread charges their sum, saturating as each record would in lane
// order, and every thread then reads whether its own record fitted. A
// compare and swap per record, 64 threads racing for one word, cost a
// round for each record, and in memory the CPU maps (where the
// budget was) every atomic crosses the bus on a card of its own.
groupshared uint costs[64];
groupshared uint fits[64];
groupshared uint group_all_fit;
groupshared uint largest_asked;
groupshared uint all_asked;
groupshared uint changed_count;
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint eff_count = records;
    // Bit 3: the check of one dispatch record executed as made (one group,
    // diagnostics): budget word 7 counts a record that asks more than
    // 65,535 groups in a dimension, word 8 takes the largest x, word 9 the
    // tag of a program whose record did. No record is active then: nothing
    // else is charged or written.
    if ((has_count & 8u) != 0) {
        if (id.x == 0) {
            uint at = args_offset / 4u;
            uint3 given = uint3(src_args[at], src_args[at + 1u], src_args[at + 2u]);
            uint was;
            if (max(given.x, max(given.y, given.z)) > 65535u) {
                InterlockedAdd(budget[7], 1u, was);
                InterlockedMax(budget[9], count_offset, was);
            }
            InterlockedMax(budget[8], given.x, was);
        }
        eff_count = 0;
    }
    bool split = (has_count & 4u) != 0;
    if ((has_count & 1u) != 0) {
        eff_count = min(eff_count, count_buf[count_offset / 4u]);
    }
    // Threads past the records take part in the group's charge (cost 0)
    // and store nothing.
    bool active = id.x < eff_count;
    uint stride_words = stride / 4u;
    uint src_at = (args_offset / 4u) + id.x * stride_words;
    uint dst_at = id.x * stride_words;
    uint rkind = kind;
    uint cost = 0;
    uint asked = 0;
    uint2 draw_counts = uint2(0, 0);
    uint3 groups = uint3(0, 0, 0);
    uint3 orig = uint3(0, 0, 0);
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
        changed_count = 0;
        group_all_fit = 0;
    }
    if (active && rkind <= 1) {
        // Draws: vertex or index count, then instances.
        uint2 want = uint2(src_args[src_at], src_args[src_at + 1u]);
        orig = uint3(want.x, want.y, 0u);
        // A record of MOST_DRAW vertices or indices an instance, or more, is
        // no draw of the title's (a slot it has not filled): it runs empty
        // and charges nothing (a window checker found 90 records of 2^24
        // vertices in one list).
        if (want.x >= MOST_DRAW) {
            want = uint2(0, 0);
        }
        uint count = want.x;
        uint instances = min(want.y, (1u << 26) / max(count, 1u));
        cost = count * instances;
        draw_counts = uint2(count, instances);
    } else if (active && rkind == 2) {
        uint3 given = uint3(src_args[src_at], src_args[src_at + 1u], src_args[src_at + 2u]);
        orig = given;
        uint3 g = min(given, uint3(65535u, 65535u, 65535u));
        // In parts: one dimension, and not the garbage of an argument
        // nothing wrote.
        if (split && g.y <= 1u && g.z <= 1u && given.x <= SPLIT * 65535u) {
            g.x = given.x;
        }
        // x * y fits 32 bits; the whole count may not.
        if (g.z != 0 && g.x * g.y > GROUPS / g.z) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 64u;
        groups = g;
    } else if (active) {
        // Mesh dispatches: the console's are one-dimensional.
        uint3 g = uint3(src_args[src_at], src_args[src_at + 1u], src_args[src_at + 2u]);
        orig = g;
        // A record over the most a dispatch runs is a slot the title has
        // not filled (all ones): empty, and not counted as asked either.
        // As 65,535 groups, its meshlets would read through the garbage
        // beside it, past every buffer.
        if (g.x > 65535u) {
            g = uint3(0, 0, 0);
        }
        asked = g.x;
        // LARP_MESH_SPLIT_GROUPS: one meshlet -> two mesh groups, so the dispatch
        // runs twice the groups (the split shader reads meshlet groupId>>1).
        if ((has_count & 16u) != 0) {
            g.x = min(g.x * 2u, 65535u);
        }
        g = uint3(g.x, min(g.y, 1u), min(g.z, 1u));
        cost = g.x * g.y * g.z * 128u;
        groups = g;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && rkind > 2 && asked != 0) {
        // Diagnostics, in the budget buffer's next words (below): the
        // largest group count a mesh record asked for, and the groups
        // asked in all.
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    // The group's own records: none for a group past a count buffer's
    // count (an execution may ask for thousands and count a few), which
    // touches the budget not at all, as its threads did not before.
    uint first = id.x - gi;
    uint n = eff_count > first ? min(64u, eff_count - first) : 0u;
    if (gi == 0 && n > 0) {
        // Pre-sum the group's cost once, breaking immediately with sticky
        // `BUDGET + 1u` on overflow so `BUDGET - total_cost` can never
        // underflow or wrap 32-bit unsigned arithmetic. When the whole group
        // fits, the CAS retries in O(1) and skips the per-record `fits[]`
        // pass; otherwise we fall back to the exact lane-order saturating walk.
        uint total_cost = 0;
        for (uint j = 0; j < n; j++) {
            uint c = costs[j];
            if (c > BUDGET - total_cost) {
                total_cost = BUDGET + 1u;
                break;
            }
            total_cost += c;
        }
        if (total_cost == 0) {
            group_all_fit = 1u;
        } else {
            uint before;
            InterlockedOr(budget[0], 0, before);
            bool all_fit = false;
            while (before < BUDGET) {
                uint next;
                if (total_cost <= BUDGET - before) {
                    next = before + total_cost;
                    all_fit = true;
                } else {
                    all_fit = false;
                    next = before;
                    for (uint j = 0; j < n; j++) {
                        uint c = costs[j];
                        if (c > 0 && next < BUDGET) {
                            next = (BUDGET - next <= c) ? BUDGET : (next + c);
                        }
                    }
                }
                if (next == before) break;
                uint prev;
                InterlockedCompareExchange(budget[0], before, next, prev);
                if (prev == before) break;
                before = prev;
            }
            if (all_fit && before < BUDGET) {
                group_all_fit = 1u;
            } else {
                uint at = before;
                for (uint k = 0; k < n; k++) {
                    uint c = costs[k];
                    uint fit = 1;
                    if (c > 0) {
                        fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                        at = (at >= BUDGET || BUDGET - at <= c) ? BUDGET : (at + c);
                    }
                    fits[k] = fit;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    bool over = active && group_all_fit == 0u && fits[gi] == 0u;
    if (active) {
        // Diagnostics, budget words 5 and 6: aggregate changed records in
        // group-shared memory instead of issuing per-thread global atomics,
        // reusing the cached original words instead of re-reading src_args.
        bool changed;
        if (rkind <= 1) {
            uint2 out2 = over ? uint2(0, 0) : draw_counts;
            changed = out2.x != orig.x || out2.y != orig.y;
        } else {
            uint3 out3 = over ? uint3(0, 0, 0) : groups;
            changed = out3.x != orig.x || out3.y != orig.y || out3.z != orig.z;
        }
        if (changed) {
            uint was;
            InterlockedAdd(changed_count, 1u, was);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && n > 0) {
        uint was;
        if (rkind > 2 && all_asked != 0) {
            InterlockedMax(budget[1], largest_asked, was);
            InterlockedAdd(budget[2], all_asked, was);
        }
        InterlockedAdd(budget[6], n, was);
        if (changed_count != 0) {
            InterlockedAdd(budget[5], changed_count, was);
        }
    }
    if (!active) {
        return;
    }
    if (rkind <= 1) {
        if (over) {
            draw_counts = uint2(0, 0);
        }
        dst_args[dst_at] = draw_counts.x;
        dst_args[dst_at + 1u] = draw_counts.y;
        for (uint off = 2u; off < stride_words; off += 1u) {
            dst_args[dst_at + off] = src_args[src_at + off];
        }
    } else {
        if (over) {
            groups = uint3(0, 0, 0);
        }
        if (split) {
            for (uint part = 0; part < SPLIT; part++) {
                uint before = part * 65535u;
                uint x = groups.x > before ? min(groups.x - before, 65535u) : 0u;
                dst_args[dst_at + part * 3u] = x;
                dst_args[dst_at + part * 3u + 1u] = groups.y;
                dst_args[dst_at + part * 3u + 2u] = groups.z;
            }
            return;
        }
        dst_args[dst_at] = groups.x;
        dst_args[dst_at + 1u] = groups.y;
        dst_args[dst_at + 2u] = groups.z;
        for (uint off = 3u; off < stride_words; off += 1u) {
            dst_args[dst_at + off] = src_args[src_at + off];
        }
    }
}
"#;

struct Clamp {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Clamp {}
// SAFETY: as above.
unsafe impl Sync for Clamp {}

fn clamp() -> Option<&'static Clamp> {
    static CLAMP: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    CLAMP
        .get_or_init(|| match make() {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(error = %e, "no argument clamp: indirect execution dropped");
                None
            }
        })
        .as_ref()
}

/// The clamp's pipeline: one of our own that any run can make, for what
/// the host says of itself in a pipeline's cached blob
/// (`crate::pipeline::blobs`).
pub(crate) fn own_pipeline() -> Option<&'static ID3D12PipelineState> {
    clamp().map(|c| &c.pso)
}

fn make() -> windows::core::Result<Clamp> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    make_for(device)
}

fn make_for(device: &ID3D12Device) -> windows::core::Result<Clamp> {
    make_from(device, SOURCE)
}

/// The clamp compiled from `source`.
fn make_from(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("clamp"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("argument clamp: its shader did not compile: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    let root = root_signature(device)?;
    // SAFETY: the blob's own bytes.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Clamp { root, pso })
    }
}

/// Constants b0 (six words), SRVs t0..t1, and UAVs u0..u1.
fn root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_constants(0, 6),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        ],
    )
}

/// Minimum record byte stride for a supported PC indirect argument `kind`.
pub(crate) fn min_stride(kind: u32) -> Option<u32> {
    match kind {
        0 => Some(16),
        1 => Some(20),
        2 | 10 => Some(12),
        _ => None,
    }
}

/// Validates record alignment and returns the scratch byte size `stride * records`.
fn validate_layout(
    (kind, stride, records): (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let min = min_stride(kind)?;
    if stride < min || !stride.is_multiple_of(4) || !src_offset.is_multiple_of(4) {
        return None;
    }
    if count_offset.is_some_and(|off| !off.is_multiple_of(4)) {
        return None;
    }
    let bytes = u64::from(stride).checked_mul(u64::from(records))?;
    (bytes <= u64::from(u32::MAX)).then_some(bytes)
}

/// The parts [`bound_split`] makes of a dispatch, the most groups of each,
/// and the bytes between them. Four parts hold the final gather at every
/// render size the layer gives: 8 groups for each 16x16 tile are 153,920 at
/// 2960x1664 and 259,200 at 3840x2160, and a record over what the parts
/// hold runs its first 65,535 groups alone (the clamp), so the tiles after
/// them keep what they showed before.
pub(crate) const SPLIT: u32 = 4;
pub(crate) const PART: u32 = 65_535;
pub(crate) const PART_BYTES: u64 = 12;

/// Records, in `list`, the non-destructive clamp of the record at `src` of
/// one dispatch that a program with a group base runs
/// (`larp_shader::emit::USER_GROUP_BASE`), one of [`OVER`], into a
/// device-local scratch buffer ([`record_clamp_at`]): [`SPLIT`]
/// records follow each
/// other in the scratch buffer, of which the first has the first [`PART`]
/// groups in x and the next the ones after (empty if there are none). The
/// console runs 115,200 groups in one dispatch (the title's final
/// gather of indirect light: 8 for each 16x16 tile of 2560x1440); clamped
/// to what the host runs, the tiles at the bottom of the screen kept what
/// they showed before. The scratch buffer, and where in it the records are.
pub(crate) fn bound_split(list: &HostList, src: (&ID3D12Resource, u64)) -> Option<(ID3D12Resource, u64)> {
    let spec = (2, 12, 1);
    validate_layout(spec, src.1, None)?;
    let (c, budget) = (clamp()?, list.budget()?);
    let bytes = u64::from(SPLIT) * PART_BYTES;
    let (dst, at) = list.indirect_slot(bytes)?;
    clamp_into_at(list, c, (&dst, at), budget, src, None, spec, IN_PARTS).then_some((dst, at))
}

/// Bits of the clamp's `has_count`.
const IN_PARTS: u32 = 4;
/// The check of a record executed as made ([`record_check`]).
#[cfg(feature = "diagnostics")]
const CHECK: u32 = 8;
/// `LARP_MESH_SPLIT_GROUPS`: double a mesh dispatch's group count (one meshlet -> two
/// mesh groups; the split shader reads meshlet `groupId>>1`).
const MESH_DOUBLE: u32 = 16;

/// The doubled mesh-dispatch records for `LARP_MESH_SPLIT_GROUPS`: a clamp pass that
/// copies each mesh record with twice its group count into scratch, for the execution to
/// read. `records` mesh dispatch arguments of 12 bytes at `src`. The split shader emits
/// half the primitives a group, so twice the groups draw the same geometry.
pub(crate) fn mesh_double(list: &HostList, src: (&ID3D12Resource, u64), records: u32) -> Option<(ID3D12Resource, u64)> {
    let spec = (10, 12, records);
    validate_layout(spec, src.1, None)?;
    let (c, budget) = (clamp()?, list.budget()?);
    let bytes = u64::from(records) * 12;
    let (dst, at) = list.indirect_slot(bytes)?;
    clamp_into_at(list, c, (&dst, at), budget, src, None, spec, MESH_DOUBLE).then_some((dst, at))
}

/// Bounded mesh prepass: read the title's GPU-produced argument once, write
/// two immutable scratch records (prepass/thin and unchanged original fallback).
/// Scratch belongs to the recording until its GPU submissions retire.
pub(crate) fn route_mesh(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    group_pages: u32,
    page_budget: u32,
    batch_word: u32,
) -> Option<(ID3D12Resource, u64)> {
    static ROUTE: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    let spec = (10, 12, 1);
    validate_layout(spec, src.1, count.map(|(_, at)| at))?;
    let c = ROUTE.get_or_init(|| {
        let h = host()?;
        make_from(&h.device, include_str!("prepass_admission.hlsl")).ok()
    }).as_ref()?;
    let budget = list.budget()?;
    let (dst, at) = list.indirect_slot(24)?;
    // The title's indirect ordering also orders the SRV read of this kernel.
    // The held run's admission phase has one common after edge, not one
    // global GPU synchronization point per draw. Admissions of a batch run one
    // after another (a UAV wait between them), so the refused ones are its last.
    list.noted(crate::emptylists::WORK);
    let made = record_route_at(c, &list.list, (&dst, at), budget, src, count, group_pages, page_budget, batch_word);
    if made {
        let uav = [D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }];
        // SAFETY: an open list; a UAV barrier on all resources.
        list.noted(crate::emptylists::BARRIER);
        unsafe { list.list.ResourceBarrier(&uav) };
    }
    made.then_some((dst, at))
}

/// Why an indirect dispatch of a program with a group base is executed as
/// the title made it, not in parts ([`bounded`]): what keeps its record at
/// or below [`PART`] groups in x at every render size the layer gives (at
/// most 3840x2160: 240 x 136 tiles of 16 pixels), or that nothing read
/// says it can pass them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Bound {
    /// The CPU writes the count and caps it: the batch cull's blocks
    /// (at most 17 and 1,024).
    Cpu = 0,
    /// The writer adds a fixed amount once per group of a dispatch of its
    /// own (the classified gathers, at most 9,180 at 2160p; the
    /// reconstruction, 1,170 at 1080p; the water simulation, 1,024).
    Writer = 1,
    /// The writer adds once per 16x16 tile of the screen (at most 32,640).
    Screen = 2,
    /// No bound is read for it, and nothing read says its record can pass
    /// the limit (it is not one of [`OVER`]); a diagnostics build checks
    /// every such record ([`record_check`]).
    Unread = 3,
}

/// The programs whose indirect dispatches are executed in parts
/// ([`bound_split`]): by their writer's arithmetic the record can pass
/// [`PART`] groups in x at a render size the layer gives.
/// By hash, in order.
const OVER: &[&str] = &[
    "0ea6fac38d096770", // DenoiseShadowMaskLDSPacked: by content
    "0f303afc7d91c03a", // TrailMapBlitBlurCombineFade_indirect: 65,536 at every size
    "1a90e86251be0059", // IndirectApplyDiffusionInScattering: 130,680 at 2160p
    "1f1fbd86759b3da2", // ProjDecalReduceClassification_Scalarized: 129,600 at 2160p
    "2dc364df5d3278b8", // FinalGather_0_1_1_0: 115,200 at 1440p
    "34992f2b65a789a5", // TemporalResolve1_Alpha: 129,600 at 2160p
    "559d9f0184e15fe3", // TraceShadowRays_Checkerboard: by content
    "71883e40620a567a", // TemporalResolve2_Opaque_FrameStatistics: 129,600 at 2160p
    "731a39171b568298", // IndirectApplyDiffusionInScattering_HeatHaze: 130,680 at 2160p
    "940c2635dc1312f4", // FinalGather_1_1_1_0: 115,200 at 1440p
    "b96880482a17f632", // ProjDecalReduceClassification_Vectorized
    "c4183d3cbee28e8e", // ProjDecalResolve_Vectorized
    "cad2edef5ecea3ba", // Transmission: 129,600 at 2160p
    "e4a9f58e3acfcf7b", // ProjDecalResolve_Scalarized
];

/// `LARP_INDIRECT_SPLIT`: the programs of [`OVER`] whose record follows the
/// screen, each with the most groups it has for a 16x16 tile of the size its
/// pass runs at. Read from the console's programs, the one that runs and,
/// unless said otherwise, the one that writes its count:
/// - the decal passes: their classification adds one group for an 8x8 tile
///   with a pixel inside the screen, to one of the two records;
/// - the reflections' resolves: 4 groups of 8x8 for each entry of a list of
///   16x16 tiles, written by one thread per tile inside the screen;
/// - the transmission: the same 4 groups per entry in the program itself
///   (which list the title binds is not read);
/// - the final gathers: 8 groups per entry in the programs themselves, 4 in
///   their checkerboard form (their count's writer is not read; a frame at
///   2560x1440 had 115,200 in the two records together, 8 for every tile).
///
/// Those of [`OVER`] that are not here have records by content or by a grid
/// that does not follow the output, and always run in [`SPLIT`] parts. By hash, in order.
const OVER_SCREEN: &[(&str, u32)] = &[
    ("1f1fbd86759b3da2", 4), // ProjDecalReduceClassification_Scalarized
    ("2dc364df5d3278b8", 8), // FinalGather_0_1_1_0
    ("34992f2b65a789a5", 4), // TemporalResolve1_Alpha
    ("71883e40620a567a", 4), // TemporalResolve2_Opaque_FrameStatistics
    ("940c2635dc1312f4", 8), // FinalGather_1_1_1_0
    ("b96880482a17f632", 4), // ProjDecalReduceClassification_Vectorized
    ("c4183d3cbee28e8e", 4), // ProjDecalResolve_Vectorized
    ("cad2edef5ecea3ba", 4), // Transmission
    ("e4a9f58e3acfcf7b", 4), // ProjDecalResolve_Scalarized
];

/// The title's screen size as its frame reset set it: of every size told
/// since the reset began the larger of each side (`width << 32 | height`),
/// 0 while none was.
struct TitleSize(AtomicU64);

impl TitleSize {
    const fn unknown() -> Self {
        Self(AtomicU64::new(0))
    }

    fn get(&self) -> (u32, u32) {
        let size = self.0.load(Ordering::Relaxed);
        ((size >> 32) as u32, size as u32)
    }

    /// `sizes` are the title's too; whether that made it larger.
    fn note(&self, sizes: [(i32, i32); 2]) -> bool {
        let width = sizes.iter().map(|s| s.0.max(0) as u32).max().unwrap_or(0);
        let height = sizes.iter().map(|s| s.1.max(0) as u32).max().unwrap_or(0);
        self.0
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |was| {
                let w = ((was >> 32) as u32).max(width);
                let h = (was as u32).max(height);
                let now = (u64::from(w) << 32) | u64::from(h);
                (now != was).then_some(now)
            })
            .is_ok()
    }

    fn forget(&self) {
        self.0.store(0, Ordering::Relaxed);
    }
}

static TITLE_SIZE: TitleSize = TitleSize::unknown();

/// The title renders at `render` for an output of `output`
/// (`crate::dlss::render_size`). Where the title's own upscaler answers it
/// is not asked, and the size stays unknown.
pub(crate) fn note_title_size(render: (i32, i32), output: (i32, i32)) {
    if TITLE_SIZE.note([render, output]) && split_by_screen() {
        let (width, height) = TITLE_SIZE.get();
        tracing::info!(
            width,
            height,
            tiles = parts_for(4, width, height),
            gathers = parts_for(8, width, height),
            "LARP_INDIRECT_SPLIT: the parts executed of {SPLIT} at this screen size"
        );
    }
}

/// The title's frame reset begins: its size is not known until it is told
/// again.
pub(crate) fn forget_title_size() {
    TITLE_SIZE.forget();
}

/// `LARP_INDIRECT_SPLIT` (launch, off by default): a dispatch in parts
/// ([`bound_split`]) of a program that follows the screen ([`OVER_SCREEN`])
/// executes only the parts the title's screen size can fill. The clamp still
/// writes all [`SPLIT`] records; those left out are empty ones, each an
/// indirect execution the card otherwise goes through for nothing. After
/// Atlas 6bb8a64 ("smart split") by way of dilih-stable fc49d612 (GPL-3.0).
fn split_by_screen() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_INDIRECT_SPLIT"))
}

/// How many of the [`SPLIT`] parts of a dispatch of program `hash` are
/// executed, from the first: all of them without `LARP_INDIRECT_SPLIT`.
pub(crate) fn parts_of(hash: &str) -> u32 {
    if split_by_screen() { parts_at(hash, TITLE_SIZE.get()) } else { SPLIT }
}

/// The parts program `hash` can fill on a screen of `width` x `height` (0:
/// not known): all [`SPLIT`] for one that does not follow the screen.
fn parts_at(hash: &str, (width, height): (u32, u32)) -> u32 {
    OVER_SCREEN
        .binary_search_by(|(h, _)| (*h).cmp(hash))
        .map_or(SPLIT, |i| parts_for(OVER_SCREEN[i].1, width, height))
}

/// The parts that hold `per_tile` groups for every 16x16 tile of a screen of
/// `width` x `height`; all [`SPLIT`] where a side is not known.
fn parts_for(per_tile: u32, width: u32, height: u32) -> u32 {
    if width == 0 || height == 0 {
        return SPLIT;
    }
    let tiles = u64::from(width.div_ceil(16)) * u64::from(height.div_ceil(16));
    (tiles * u64::from(per_tile)).div_ceil(u64::from(PART)).clamp(1, u64::from(SPLIT)) as u32
}

/// The programs whose record's bound is read ([`Bound`]), by hash, in
/// order.
const BOUNDED: &[(&str, Bound)] = &[
    ("0184869d6e47e5fa", Bound::Writer), // Gather_Classified_8
    ("037ba4fa5aecbf89", Bound::Writer), // Gather_Classified_15
    ("06796b9a23b4a7b1", Bound::Writer), // GatherRaymarchedLocalLightsClassified13
    ("0a4eca09cad151c0", Bound::Writer), // Gather_Classified_31
    ("0d6e8ac93ccea91b", Bound::Writer), // GatherRaymarchedLocalLightsClassified6
    ("13f18b271bfdaca6", Bound::Writer), // GatherRaymarchedLocalLightsClassified28
    ("1ac5f63486c4698b", Bound::Writer), // GatherRaymarchedLocalLightsClassified30
    ("20ab5ea44cad8dca", Bound::Writer), // GatherRaymarchedLocalLightsClassified3
    ("26cf79a814c4a7c8", Bound::Writer), // Gather_Classified_25
    ("2854b7f2e22168ed", Bound::Screen), // NearPlaneTileClassificationSingleRender_UseEarlyOut
    ("2862e80ae0bfbd1f", Bound::Writer), // Gather_Classified_5
    ("2d1a812e23c2b70f", Bound::Writer), // GatherRaymarchedLocalLightsClassified11
    ("2dc1a06791036e46", Bound::Writer), // GatherRaymarchedLocalLightsClassified8
    ("374e035a642e7955", Bound::Screen), // NearPlaneTileClassificationSingleRender_BoundsCheck_UseEarlyOut
    ("38c735dff962d023", Bound::Writer), // Sweep
    ("3b471c122be79b3e", Bound::Cpu), // BatchCullMeshlets
    ("481d8caa494c661c", Bound::Writer), // Gather_Classified_22
    ("4a88a9732b2f30c4", Bound::Writer), // GatherRaymarchedLocalLightsClassified10
    ("4c97c2ac777ebc3c", Bound::Writer), // GatherRaymarchedLocalLightsClassified5
    ("4c9cd93d98b9347f", Bound::Writer), // GatherRaymarchedLocalLightsClassified15
    ("4fed4bf6248dbea2", Bound::Writer), // GatherRaymarchedLocalLightsClassified29
    ("542917a7b1af4dcd", Bound::Writer), // GatherRaymarchedLocalLightsClassified21
    ("5b919f378a79b1a1", Bound::Writer), // GatherRaymarchedLocalLightsClassified19
    ("5d31643ffcd84085", Bound::Writer), // Gather_Classified_27
    ("5d6ccbb896943e8f", Bound::Screen), // NearPlaneTileClassificationSingleRender
    ("5e197ce95da2d6ad", Bound::Writer), // GatherRaymarchedLocalLightsClassified22
    ("63381c3250b287fa", Bound::Screen), // SpatialFilter_Std
    ("6697dff15287e544", Bound::Writer), // GatherRaymarchedLocalLightsClassified16
    ("6f47c21364591991", Bound::Screen), // NearPlaneTileClassificationSingleRender_BoundsCheck
    ("7398df71d31fc190", Bound::Writer), // GatherRaymarchedLocalLightsClassified4
    ("756fa3f4e4b4e935", Bound::Writer), // Gather_Classified_29
    ("764ca63daec9c616", Bound::Cpu), // BatchCullMeshlets_ParaboloidShadows
    ("776d835da5ffa646", Bound::Writer), // Gather_Classified_18
    ("782e8e19cfa21ce1", Bound::Writer), // GatherRaymarchedLocalLightsClassified12
    ("7a071f906f98311b", Bound::Writer), // GatherRaymarchedLocalLightsClassified20
    ("7c1419b5888b6d38", Bound::Writer), // Gather_Classified_4
    ("7cd148448c6f5f5e", Bound::Screen), // ClearTileSingleRender
    ("84eafa50504bc9ef", Bound::Writer), // Gather_Classified_16
    ("85f8e9aba7fde2a6", Bound::Writer), // Gather_Classified_20
    ("87df99711607dd60", Bound::Writer), // Gather_Classified_19
    ("8a7b68076089f7a8", Bound::Writer), // Gather_Classified_17
    ("8bbcbda6008eaa37", Bound::Writer), // Gather_Classified_2
    ("8d0899ce5fcf72a7", Bound::Writer), // GatherRaymarchedLocalLightsClassified9
    ("90f66a7ce8cd6085", Bound::Writer), // Gather_Classified_7
    ("9146291b38ea9ce1", Bound::Cpu), // BatchCullInitArgs
    ("915ed81ea580a276", Bound::Writer), // Gather_Classified_3
    ("919bafe017d59512", Bound::Writer), // Gather_Classified_11
    ("95233550c259a69e", Bound::Writer), // GatherRaymarchedLocalLightsClassified31
    ("962a7cfc5520cf4f", Bound::Writer), // GatherRaymarchedLocalLightsClassified7
    ("982f3cccd5c04294", Bound::Writer), // ReconstructRaymarchClassifiedNoAlpha
    ("9c15f00bc28065f6", Bound::Writer), // GatherRaymarchedLocalLightsClassified0
    ("9c6637ef8c1f1d96", Bound::Writer), // Gather_Classified_13
    ("a76402b7158613cf", Bound::Writer), // Gather_Classified_23
    ("a9983f75e1e974a1", Bound::Writer), // GatherRaymarchedLocalLightsClassified14
    ("aa1b3f9d32f16240", Bound::Screen), // FillTileSingleRender
    ("ab8bd5a9904baf76", Bound::Writer), // GatherRaymarchedLocalLightsClassified2
    ("b3077d23eaff71b8", Bound::Writer), // Gather_Classified_14
    ("b461734931c923ed", Bound::Writer), // GatherRaymarchedLocalLightsClassified18
    ("b4939788e50c1ed7", Bound::Writer), // Gather_Classified_12
    ("b90ad53ea8b086b0", Bound::Writer), // GatherRaymarchedLocalLightsClassified26
    ("bba90b2f0ff2eada", Bound::Writer), // Gather_Classified_9
    ("bc6ca78d5425c179", Bound::Writer), // Gather_Classified_1
    ("c33149466b5352ed", Bound::Writer), // Gather_Classified_28
    ("c5c4a7e31b5aa399", Bound::Writer), // GatherRaymarchedLocalLightsClassified27
    ("c7feccae4e01e454", Bound::Writer), // Gather_Classified_0
    ("ce30cb330ef34306", Bound::Writer), // Gather_Classified_10
    ("d1934235b4c1a802", Bound::Writer), // GatherRaymarchedLocalLightsClassified17
    ("d6328cc01ebc6026", Bound::Screen), // FillTileSingleRender_BoundsCheck
    ("d650520811a54b13", Bound::Screen), // ClearTileSingleRender_BoundsCheck
    ("d9978c76c746d809", Bound::Writer), // ReconstructRaymarchClassifiedFull
    ("dafaedf3b3cf3c09", Bound::Writer), // GatherRaymarchedLocalLightsClassified1
    ("db18772fff8e2c62", Bound::Writer), // Gather_Classified_21
    ("dd1a1a8167ae636e", Bound::Writer), // Gather_Classified_24
    ("df3aef23e6df0b24", Bound::Writer), // Gather_Classified_6
    ("e1efefa86dc88889", Bound::Writer), // ComputeTimestep
    ("e5008781a83e9e6d", Bound::Writer), // Gather_Classified_26
    ("e510f34f4e2abadb", Bound::Writer), // GatherRaymarchedLocalLightsClassified23
    ("e71c92f2a86c8760", Bound::Writer), // GatherRaymarchedLocalLightsClassified24
    ("e8dae012dd07a9ba", Bound::Cpu), // BatchCullMeshlets_ParaboloidShadows_Prev
    ("ede59e0c382bd4d9", Bound::Writer), // Gather_Classified_30
    ("fb251bdc3c450bd3", Bound::Writer), // GatherRaymarchedLocalLightsClassified25
    ("fc5e66f8f873d3bb", Bound::Cpu), // BatchCullMeshlets_Prev
    ("ff6fdf23ce0b9048", Bound::Screen), // SpatialFilter
];

/// Whether an indirect dispatch of program `hash` is executed as the title
/// made it, and why: every program but those of [`OVER`].
pub(crate) fn bounded(hash: &str) -> Option<Bound> {
    if OVER.binary_search(&hash).is_ok() {
        return None;
    }
    Some(BOUNDED.binary_search_by(|(h, _)| (*h).cmp(hash)).map_or(Bound::Unread, |i| BOUNDED[i].1))
}

/// The most groups one dispatch runs (`SOURCE`'s `GROUPS`).
const GUARD_GROUPS: u64 = 1 << 20;

/// The most groups in x the table says a [`Bound::Cpu`] record asks (the
/// batch cull's blocks).
pub(crate) const CPU_MOST: u32 = 1_024;

/// `LARP_INDIRECT_GUARD`'s forms ([`guard_mode`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Guard {
    /// Nothing: the record is executed from the title's copy, unread.
    Off,
    /// The readings and their lines only: the execution is untouched.
    Watch,
    /// The execution reads a place of the list's own ([`guard`]).
    Place,
}

/// `LARP_INDIRECT_GUARD` (launch, off by default), for the dispatch records
/// the title's processor writes ([`Bound::Cpu`]: the five batch culls). In
/// neither form is a pass or a barrier recorded or any state of the list
/// touched.
///
/// `1`: the execution reads the record from 12 bytes of the list's own
/// upload memory, which the processor fills from title memory when the
/// list's submission is prepared, the moment the title's copy is brought up
/// to date (a part behind a wait of the title's is prepared when the wait
/// has ended). The flight then has a record nothing rewrites while it is in
/// the air, and what the card executes is known here: a record that is
/// nobody's count (a dimension over what the host runs, or over 2^20
/// groups) runs empty and is said.
///
/// `watch`: the same readings and lines; the execution reads the title's
/// copy as before.
///
/// The readings, all of title memory by the processor: when the layer
/// translates the call, when the submission is prepared, and when the list
/// is reset after it ran. The lines say, with program, address and counts:
/// a record changed between the first two (the title filled it after its
/// call), a record another preparation finds at the same address with
/// another count while the earlier list has not been reset (written anew
/// while, by the layer's clock, a list that reads it was not done), and a
/// record title memory holds otherwise at the reset (an upper bound: the
/// reset comes after the card is done with the list).
pub(crate) fn guard_mode() -> Guard {
    static MODE: std::sync::OnceLock<Guard> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = guard_mode_of(larp_core::switch::word("LARP_INDIRECT_GUARD", &["watch", "1", "on", "0", "off"]));
        match mode {
            Guard::Off => {}
            Guard::Watch => tracing::info!(
                "LARP_INDIRECT_GUARD: watch; the batch cull records the processor writes are read in title memory at \
                 the call, at the submission's preparation and at the list's reset, and what changes between is said \
                 here; their execution is untouched"
            ),
            Guard::Place => tracing::info!(
                "LARP_INDIRECT_GUARD: on; the batch cull records the processor writes are executed from a place of \
                 their list's own, filled from title memory when the submission is prepared; no pass on the card. A \
                 record that is no count runs empty, and what changes between the readings is said here"
            ),
        }
        mode
    })
}

/// [`guard_mode`] of the switch's word.
fn guard_mode_of(word: Option<&str>) -> Guard {
    match word {
        Some("watch") => Guard::Watch,
        Some("1" | "on") => Guard::Place,
        _ => Guard::Off,
    }
}

/// What the guard keeps of one record of a recording.
struct GuardRecord {
    id: u64,
    /// Its program: the hash's first eight digits.
    tag: u32,
    /// Its address in title memory.
    address: u64,
    /// The title's copy the execution reads without the guard: its kind,
    /// and the title memory it is of (start, length).
    copy: (crate::shadow::CopyKind, u64, u64),
    /// What title memory held when the call was translated.
    at_call: [u32; 3],
    /// The list's place for it (12 bytes of its upload memory, the list's
    /// until its reset); 0 in the watch form.
    place: usize,
    /// What title memory held when its submission was last prepared, and
    /// when that was.
    prepared: std::sync::Mutex<Option<([u32; 3], std::time::Instant)>>,
}

/// Held by the record's list until its reset (`HostList::hold`): the third
/// reading ([`guard_landed`]).
struct GuardLanding(std::sync::Arc<GuardRecord>);

impl Drop for GuardLanding {
    fn drop(&mut self) {
        guard_landed(&self.0);
    }
}

/// A program's counts since startup.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct GuardCounts {
    /// Records translated.
    records: u64,
    /// Preparations of them.
    prepared: u64,
    /// Preparations that found another count than the translation.
    late: u64,
    /// Preparations that found another count than an earlier list, not yet
    /// reset, was prepared with at the same address.
    again: u64,
    /// Resets at which title memory held another count than at the
    /// preparation.
    landed_other: u64,
    /// Preparations that found nobody's count.
    no_count: u64,
    /// Preparations that found a count over [`CPU_MOST`] groups in x.
    over: u64,
    /// Preparations at which shaders of a list in the air may have been
    /// writing the record's bytes in the title's copy.
    card_writes: u64,
    /// Records the guard left to the title's copy, unread ([`guard_left`]).
    left: u64,
}

/// The kinds of lines, each rate limited by itself ([`GuardProgram::says`]).
const GUARD_LATE: usize = 0;
const GUARD_AGAIN: usize = 1;
const GUARD_LANDED: usize = 2;
const GUARD_NO_COUNT: usize = 3;
const GUARD_OVER: usize = 4;
const GUARD_CARD: usize = 5;
const GUARD_KINDS: usize = 6;

/// The least time between two lines of one kind about one program, after
/// the kind's first sixteen.
const GUARD_EVERY: std::time::Duration = std::time::Duration::from_millis(500);

/// The most records kept as prepared and not reset (`GuardBook::air`).
const GUARD_AIR: usize = 4_096;

struct GuardProgram {
    tag: u32,
    counts: GuardCounts,
    /// Its newest prepared record, in words.
    last: String,
    /// Per kind of line: when one was last said, and how many were not said
    /// since.
    said: [(Option<std::time::Instant>, u64); GUARD_KINDS],
}

impl GuardProgram {
    /// Whether the `so_far`th line of `kind` is said at `now`: the first
    /// sixteen of a kind always, then one in [`GUARD_EVERY`]. With it, how
    /// many of the kind were not said since the last one.
    fn says(&mut self, kind: usize, so_far: u64, now: std::time::Instant) -> Option<u64> {
        let (last, unsaid) = &mut self.said[kind];
        if so_far > 16 && last.is_some_and(|at| now.duration_since(at) < GUARD_EVERY) {
            *unsaid += 1;
            return None;
        }
        *last = Some(now);
        Some(std::mem::take(unsaid))
    }

    /// The program's counts and newest record, in words.
    fn summary(&self) -> String {
        let c = &self.counts;
        format!(
            "program {:08x}: {} records, {} preparations; {} changed between the call and the preparation, {} \
             prepared with another count while an earlier list at the address was not reset, {} held otherwise at \
             the reset, {} no count, {} over {CPU_MOST} groups, {} with shaders writing the bytes; {} more left \
             unread; the newest: {}",
            self.tag,
            c.records,
            c.prepared,
            c.late,
            c.again,
            c.landed_other,
            c.no_count,
            c.over,
            c.card_writes,
            c.left,
            if self.last.is_empty() { "none prepared yet" } else { self.last.as_str() },
        )
    }
}

struct GuardBook {
    programs: Vec<GuardProgram>,
    /// The records prepared and not yet reset: address, record, the count
    /// prepared.
    air: Vec<(u64, u64, [u32; 3])>,
}

impl GuardBook {
    fn program(&mut self, tag: u32) -> &mut GuardProgram {
        let at = match self.programs.iter().position(|p| p.tag == tag) {
            Some(at) => at,
            None => {
                self.programs.push(GuardProgram { tag, counts: GuardCounts::default(), last: String::new(), said: [(None, 0); GUARD_KINDS] });
                self.programs.len() - 1
            }
        };
        &mut self.programs[at]
    }
}

static GUARD: std::sync::Mutex<GuardBook> = std::sync::Mutex::new(GuardBook { programs: Vec::new(), air: Vec::new() });

fn guard_book() -> std::sync::MutexGuard<'static, GuardBook> {
    GUARD.lock().unwrap_or_else(|e| e.into_inner())
}

/// The three counts title memory holds at `address`, if it can be read.
fn guard_read(address: u64) -> Option<[u32; 3]> {
    let mut held = [0u8; 12];
    crate::host::read_title(address as *const u8, &mut held)
        .then(|| [0, 4, 8].map(|i| u32::from_le_bytes([held[i], held[i + 1], held[i + 2], held[i + 3]])))
}

/// What the place holds of a record `given`: itself, or an empty record if
/// it is nobody's count (a dimension over what the host runs, or over
/// [`GUARD_GROUPS`] in all: as 65,535 groups it would run through whatever
/// lies beside it).
fn guard_kept(given: [u32; 3]) -> [u32; 3] {
    if given.iter().any(|&g| g > PART) {
        return [0; 3];
    }
    let all: u64 = given.iter().map(|&g| u64::from(g)).product();
    if all > GUARD_GROUPS { [0; 3] } else { given }
}

fn guard_groups([x, y, z]: [u32; 3]) -> String {
    format!("{x} x {y} x {z} groups")
}

/// [`guard_mode`]'s work when the layer translates an indirect dispatch of
/// the one record at title address `address` (`stride` bytes; program
/// `tag`, one of [`Bound::Cpu`]) into `list`, whose title copy is `copy`:
/// the first reading, the step that makes the second when the list's
/// submission is prepared ([`guard_prepared`]) and the third at the list's
/// reset ([`guard_landed`]). In the `1` form, the buffer and offset of the
/// list's place for the record, which the execution reads. `None` in the
/// watch form, with the guard off, where the copy does not follow title
/// memory or shaders of a list in the air may be writing the record
/// (title memory is not its truth then: counted, [`guard_left`]), and
/// where title memory or the place is not there: the record is then
/// executed from the title's copy, as before.
pub(crate) fn guard(
    list: &HostList,
    tag: u32,
    address: u64,
    stride: u32,
    copy: &std::sync::Arc<crate::shadow::Shadow>,
) -> Option<(ID3D12Resource, u64)> {
    let form = guard_mode();
    if form == Guard::Off {
        return None;
    }
    if !copy.follows_title() || copy.shaders_write(address as usize, 12) {
        guard_left(tag, address, copy.copy_kind(), "its copy does not follow title memory, or shaders of a list in the air may be writing it");
        return None;
    }
    let Some(at_call) = guard_read(address) else {
        guard_left(tag, address, copy.copy_kind(), "title memory is not readable there");
        return None;
    };
    let place = if form == Guard::Place {
        let (buffer, offset, _, data) = list.scratch_view(u64::from(stride.max(12)))?;
        Some((buffer.to_owned(), offset, data as usize))
    } else {
        None
    };
    let (start, bytes) = copy.span();
    let record = guard_begin(tag, address, (copy.copy_kind(), start, bytes), at_call, place.as_ref().map_or(0, |p| p.2));
    {
        let (record, copy) = (record.clone(), copy.clone());
        list.defer_host_read(address as *const u8, 12, move || {
            guard_prepared(&record, copy.shaders_write(address as usize, 12));
        });
    }
    list.hold(Box::new(GuardLanding(record)));
    place.map(|(buffer, offset, _)| (buffer, offset))
}

/// A record the guard leaves to the title's copy, unread (`why`): counted
/// by program, and said as that count doubles, so that a log in which a
/// program has few records says whether the guard saw none or left them.
fn guard_left(tag: u32, address: u64, copy: crate::shadow::CopyKind, why: &str) {
    let said = {
        let mut book = guard_book();
        let program = book.program(tag);
        program.counts.left += 1;
        Some(program.counts.left).filter(|n| n.is_power_of_two())
    };
    if let Some(n) = said {
        tracing::info!(
            "LARP_INDIRECT_GUARD: program {tag:08x}, record at {address:#x}: left to the title's copy ({copy}), unread: \
             {why}; {n} such of this program"
        );
    }
}

/// The first reading of a record (`at_call`), counted; its place, if it has
/// one (`place` not 0), holds it from here on, so that the place is a count
/// or empty whatever becomes of the preparation.
fn guard_begin(
    tag: u32,
    address: u64,
    copy: (crate::shadow::CopyKind, u64, u64),
    at_call: [u32; 3],
    place: usize,
) -> std::sync::Arc<GuardRecord> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    if place != 0 {
        // SAFETY: 12 bytes of the list's upload memory, the list's until its reset.
        unsafe { (place as *mut [u32; 3]).write_unaligned(guard_kept(at_call)) };
    }
    let record = std::sync::Arc::new(GuardRecord {
        id: NEXT.fetch_add(1, Ordering::Relaxed),
        tag,
        address,
        copy,
        at_call,
        place,
        prepared: std::sync::Mutex::new(None),
    });
    // (said as the program's count doubles: early in the log, and proof that the guard sees records)
    let said = {
        let mut book = guard_book();
        let program = book.program(tag);
        program.counts.records += 1;
        program.counts.records.is_power_of_two().then(|| program.summary())
    };
    if let Some(said) = said {
        tracing::info!("LARP_INDIRECT_GUARD: {said}");
    }
    record
}

/// The second reading, a step of the record's list when its submission is
/// prepared (`HostList::defer_host_read`: in order with the list's copies
/// of title memory): what title memory holds now goes into the place, an
/// empty record if it is nobody's count, and what differs from the first
/// reading or from an earlier list's record at the same address is said.
/// `card_writes`: shaders of a list in the air may be writing the record's
/// bytes in the title's copy now (title memory is then not their truth:
/// said, the place holds title memory's all the same).
fn guard_prepared(record: &GuardRecord, card_writes: bool) {
    let now = std::time::Instant::now();
    let Some(held) = guard_read(record.address) else { return };
    let kept = guard_kept(held);
    if record.place != 0 {
        // SAFETY: as in `guard_begin`; a list's steps run before its reset.
        unsafe { (record.place as *mut [u32; 3]).write_unaligned(kept) };
    }
    *record.prepared.lock().unwrap_or_else(|e| e.into_inner()) = Some((held, now));
    let what = format!("program {:08x}, record at {:#x}", record.tag, record.address);
    let mut lines = Vec::new();
    {
        let mut book = guard_book();
        let earlier = book
            .air
            .iter()
            .rev()
            .find(|entry| entry.0 == record.address && entry.1 != record.id && entry.2 != held)
            .map(|entry| entry.2);
        match book.air.iter().position(|entry| entry.1 == record.id) {
            Some(at) => book.air[at].2 = held,
            None => {
                if book.air.len() >= GUARD_AIR {
                    book.air.drain(..GUARD_AIR / 2);
                }
                book.air.push((record.address, record.id, held));
            }
        }
        let program = book.program(record.tag);
        program.counts.prepared += 1;
        let prepared = program.counts.prepared;
        program.last = format!(
            "{what}: {} at the call, {} at the preparation; the title's copy is of {:#x}+{:#x} ({})",
            guard_groups(record.at_call),
            guard_groups(held),
            record.copy.1,
            record.copy.2,
            record.copy.0,
        );
        if held != record.at_call {
            program.counts.late += 1;
            let n = program.counts.late;
            if let Some(unsaid) = program.says(GUARD_LATE, n, now) {
                lines.push(format!(
                    "{what}: {} when the call was translated, {} when its submission was prepared (the title wrote \
                     it between); {n} such of {prepared} preparations of this program, {unsaid} not said since the \
                     last such line",
                    guard_groups(record.at_call),
                    guard_groups(held),
                ));
            }
        }
        if let Some(was) = earlier {
            program.counts.again += 1;
            let n = program.counts.again;
            if let Some(unsaid) = program.says(GUARD_AGAIN, n, now) {
                lines.push(format!(
                    "{what}: prepared with {} while an earlier list prepared with {} at the same address has not \
                     been reset (title memory written anew while, by the layer's clock, that list was not done); \
                     {n} such of {prepared} preparations of this program, {unsaid} not said since the last such line",
                    guard_groups(held),
                    guard_groups(was),
                ));
            }
        }
        if card_writes {
            program.counts.card_writes += 1;
            let n = program.counts.card_writes;
            if let Some(unsaid) = program.says(GUARD_CARD, n, now) {
                lines.push(format!(
                    "{what}: shaders of a list in the air may be writing its bytes in the title's copy as its \
                     submission is prepared, so title memory ({}) is not their truth now; {n} such, {unsaid} not \
                     said since the last such line",
                    guard_groups(held),
                ));
            }
        }
        let done = if record.place != 0 { "run empty" } else { "watch form: executed as it is" };
        if kept != held {
            program.counts.no_count += 1;
            let n = program.counts.no_count;
            if let Some(unsaid) = program.says(GUARD_NO_COUNT, n, now) {
                lines.push(format!(
                    "{what}: {} when its submission was prepared is nobody's count (over {PART} in a dimension or \
                     over 2^20 in all), {done}; {} at the call; the title's copy is of {:#x}+{:#x} ({}); {n} such, \
                     {unsaid} not said since the last such line",
                    guard_groups(held),
                    guard_groups(record.at_call),
                    record.copy.1,
                    record.copy.2,
                    record.copy.0,
                ));
            }
        } else if held[0] > CPU_MOST {
            program.counts.over += 1;
            let n = program.counts.over;
            if let Some(unsaid) = program.says(GUARD_OVER, n, now) {
                lines.push(format!(
                    "{what}: {} when its submission was prepared is over the {CPU_MOST} groups read as this \
                     program's bound, executed as it is; {n} such, {unsaid} not said since the last such line",
                    guard_groups(held),
                ));
            }
        }
    }
    for line in lines {
        tracing::warn!("LARP_INDIRECT_GUARD: {line}");
    }
}

/// The third reading, when the record's list is reset (after it ran, or
/// without running: then nothing was prepared and nothing is read): title
/// memory against what the submission was prepared with. An upper bound
/// for a write while the list was in the air: the reset comes after the
/// card is done with it.
fn guard_landed(record: &GuardRecord) {
    let Some((prepared, when)) = *record.prepared.lock().unwrap_or_else(|e| e.into_inner()) else { return };
    let now = std::time::Instant::now();
    let held = guard_read(record.address);
    let line = {
        let mut book = guard_book();
        book.air.retain(|entry| entry.1 != record.id);
        match held {
            Some(held) if held != prepared => {
                let program = book.program(record.tag);
                program.counts.landed_other += 1;
                let (n, of) = (program.counts.landed_other, program.counts.prepared);
                program.says(GUARD_LANDED, n, now).map(|unsaid| {
                    format!(
                        "program {:08x}, record at {:#x}: {} when its submission was prepared, {} in title memory \
                         when its list was reset after it ran, {:.1} ms later (an upper bound: the reset comes \
                         after the card is done); {n} such of {of} preparations of this program, {unsaid} not said \
                         since the last such line",
                        record.tag,
                        record.address,
                        guard_groups(prepared),
                        guard_groups(held),
                        now.duration_since(when).as_secs_f64() * 1000.0,
                    )
                })
            }
            _ => None,
        }
    };
    if let Some(line) = line {
        tracing::warn!("LARP_INDIRECT_GUARD: {line}");
    }
}

/// All programs' records since the start (`crate::needed`): prepared,
/// nobody's count, written anew while an earlier list was not reset, held
/// otherwise when their list was reset. `None` with the guard off, or while
/// another thread has the book.
pub(crate) fn guard_totals() -> Option<[u64; 4]> {
    if guard_mode() == Guard::Off {
        return None;
    }
    let book = match GUARD.try_lock() {
        Ok(book) => book,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    Some(book.programs.iter().fold([0; 4], |[of, none, anew, other], p| {
        [of + p.counts.prepared, none + p.counts.no_count, anew + p.counts.again, other + p.counts.landed_other]
    }))
}

/// The guard's counts and newest records by program, for the line at a
/// removal of the host device (`crate::host::removal_context`). `None`
/// with the guard off.
pub(crate) fn guard_removal_note() -> Option<String> {
    use std::fmt::Write;
    if guard_mode() == Guard::Off {
        return None;
    }
    let book = match GUARD.try_lock() {
        Ok(book) => book,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            return Some("LARP_INDIRECT_GUARD: its book is in use by another thread, nothing read".to_owned());
        }
    };
    let mut text = format!("LARP_INDIRECT_GUARD ({:?}), by program:", guard_mode());
    if book.programs.is_empty() {
        text.push_str(" no record of the batch culls was translated");
    }
    for program in &book.programs {
        let _ = write!(text, "\n  {}", program.summary());
    }
    Some(text)
}

/// Diagnostics: in `list`, before the execution of the record at `src` of a
/// program [`bounded`] exempts, one group of the clamp's pipeline that reads
/// the record and notes in the list's budget words whether a dimension
/// passes [`PART`] (word 7) and the largest x (word 8). It writes no record
/// and charges no budget: no barrier after it. The title's barrier that
/// orders the clamp's read of a record (`crate::barriers` `Read::widen`)
/// orders it. Replaces the list's compute root signature and pipeline
/// (callers bind theirs after). False, with nothing recorded, if the
/// record or the clamp is not there.
#[cfg(feature = "diagnostics")]
pub(crate) fn record_check(list: &HostList, (src, src_offset): (&ID3D12Resource, u64), tag: u32) -> bool {
    let Some(bytes) = validate_layout((2, 12, 1), src_offset, None) else { return false };
    let (Some(c), Some(budget)) = (clamp(), list.budget()) else { return false };
    // SAFETY: a live D3D12 buffer resource.
    let base = unsafe { src.GetGPUVirtualAddress() };
    let (src_gpu, args_offset) = match src_offset.checked_add(bytes).filter(|&end| end <= u64::from(u32::MAX)) {
        Some(_) => (base, src_offset as u32),
        None => (base + src_offset, 0),
    };
    if !src_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) {
        return false;
    }
    list.note_op(|| "check (ours, the group counts of a record executed as made by its count's bound)".to_owned());
    let constants = [2u32, 12, 1, args_offset, CHECK, tag];
    // SAFETY: an open list; our root signature and pipeline; the record's
    // buffer and the list's budget words, live. Nothing is written but the
    // budget's words 7 and 8, by atomics.
    unsafe {
        list.noted(crate::emptylists::WORK);
        let l = &list.list;
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        l.SetComputeRootUnorderedAccessView(4, budget);
        l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, src_gpu);
        l.SetComputeRootShaderResourceView(2, src_gpu);
        // Not written in the check mode.
        l.SetComputeRootUnorderedAccessView(3, budget);
        l.Dispatch(1, 1, 1);
    }
    true
}

/// Diagnostics, from the budget words of a list's last run (word 7: exempt
/// records that asked more than [`PART`] groups in a dimension; word 8: the
/// largest x one asked; word 9: the tag of a program one of them was of,
/// its hash's first eight digits), since the last report.
#[cfg(feature = "diagnostics")]
pub(crate) static EXEMPT_ASKED: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The clamp into `list`'s scratch buffer `dst` from `at` bytes on, a place
/// no earlier clamp of the recording wrote (`HostList::indirect_slot`):
/// the scratch stays common, nothing orders the clamp's write after earlier
/// work. The widened title barrier orders its read and a global barrier orders the fetch.
#[allow(clippy::too_many_arguments)]
fn clamp_into_at(
    list: &HostList,
    c: &Clamp,
    (dst, at): (&ID3D12Resource, u64),
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    how: u32,
) -> bool {
    list.noted(crate::emptylists::WORK);
    let recorded = record_clamp_at(c, &list.list, (dst, at), budget, src, count, spec, how);
    if recorded {
        crate::barriers::wait(list, crate::barriers::Wait::ClampAfter);
    }
    recorded
}

/// Records the clamp, the records written from `dst_at` bytes into `dst`,
/// with no barrier and no transition ([`record_passes`]). `how`:
/// [`IN_PARTS`], one dispatch in parts ([`bound_split`]); 0, not. False,
/// with nothing recorded, if the layout or the addresses do not fit the
/// clamp.
#[allow(clippy::too_many_arguments)]
fn record_clamp_at(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, dst_at): (&ID3D12Resource, u64),
    budget: u64,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    how: u32,
) -> bool {
    let Some(bytes) = validate_layout(
        (kind, stride, records),
        src_offset,
        count.map(|(_, off)| off),
    ) else {
        return false;
    };
    // SAFETY: live D3D12 buffer resources.
    let (src_base, dst_gpu) = unsafe { (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress() + dst_at) };
    if !src_base.is_multiple_of(4) || !dst_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) {
        return false;
    }
    let (src_gpu, args_offset) = match src_offset
        .checked_add(bytes)
        .filter(|&end| end <= u64::from(u32::MAX))
    {
        Some(_) => (src_base, src_offset as u32),
        None => {
            let Some(rebased) = src_base.checked_add(src_offset) else {
                return false;
            };
            (rebased, 0)
        }
    };
    let (count_gpu, has_count, count_offset) = match count {
        Some((buf, off)) => {
            // SAFETY: a live D3D12 buffer resource.
            let base = unsafe { buf.GetGPUVirtualAddress() };
            if !base.is_multiple_of(4) {
                return false;
            }
            match off.checked_add(4).filter(|&end| end <= u64::from(u32::MAX)) {
                Some(_) => (base, 1u32, off as u32),
                None => {
                    let Some(rebased) = base.checked_add(off) else {
                        return false;
                    };
                    (rebased, 1u32, 0u32)
                }
            }
        }
        None => (src_gpu, 0u32, 0u32),
    };
    let constants = [kind, stride, records, args_offset, has_count | how, count_offset];
    record_passes(c, l, budget, &[(src_gpu, count_gpu, dst_gpu, constants, records)]);
    true
}

/// Records one GPU-budgeted mesh prepass admission dispatch (`prepass_admission.hlsl`).
#[allow(clippy::too_many_arguments)]
fn record_route_at(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, dst_at): (&ID3D12Resource, u64),
    budget: u64,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    group_pages: u32,
    page_budget: u32,
    batch_word: u32,
) -> bool {
    let Some(bytes) = validate_layout((10, 12, 1), src_offset, count.map(|(_, off)| off)) else {
        return false;
    };
    if group_pages == 0
        || group_pages > larp_shader::emit::PREPASS_APRON_PAGES
        || page_budget == 0
        || batch_word & 0xffff < crate::prepass_recovery::BATCH_WORD_FIRST
        || batch_word & 0xffff >= crate::prepass_recovery::BATCH_WORD_FIRST + crate::prepass_recovery::BATCH_WORD_COUNT
    {
        return false;
    }
    // SAFETY: live D3D12 buffer resources.
    let (src_base, dst_gpu) = unsafe { (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress() + dst_at) };
    if !src_base.is_multiple_of(4) || !dst_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) {
        return false;
    }
    let (src_gpu, args_offset) = match src_offset
        .checked_add(bytes)
        .filter(|&end| end <= u64::from(u32::MAX))
    {
        Some(_) => (src_base, src_offset as u32),
        None => {
            let Some(rebased) = src_base.checked_add(src_offset) else { return false };
            (rebased, 0)
        }
    };
    let (count_gpu, has_count, count_offset) = match count {
        Some((buf, off)) => {
            // SAFETY: a live D3D12 buffer resource.
            let base = unsafe { buf.GetGPUVirtualAddress() };
            if !base.is_multiple_of(4) {
                return false;
            }
            match off.checked_add(4).filter(|&end| end <= u64::from(u32::MAX)) {
                Some(_) => (base, 1u32, off as u32),
                None => {
                    let Some(rebased) = base.checked_add(off) else { return false };
                    (rebased, 1u32, 0u32)
                }
            }
        }
        None => (src_gpu, 0u32, 0u32),
    };
    let constants = [group_pages, page_budget, batch_word, args_offset, has_count, count_offset];
    record_passes(c, l, budget, &[(src_gpu, count_gpu, dst_gpu, constants, 1)]);
    true
}

/// One pass of the clamp: the source, count (or table) and destination
/// GPU addresses, its constants, and its records.
type Pass = (u64, u64, u64, [u32; 6], u32);

/// Records `passes` into `l`, the passes alone (the caller orders them,
/// [`clamp_into_at`]).
fn record_passes(c: &Clamp, l: &ID3D12GraphicsCommandList, budget: u64, passes: &[Pass]) {
    // Diagnostics: counted.
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    // SAFETY: an open list; our root signature and pipeline; live source,
    // count, scratch destination, and budget buffers. `src` and `count` stay
    // in `COMMON` / `GENERIC_READ` via implicit buffer promotion, and the
    // scratch destination stays `COMMON`, as the host copies do.
    unsafe {
        let mut bound = false;
        for &(src_gpu, count_gpu, dst_gpu, constants, records) in passes {
            if records == 0 {
                continue;
            }
            if !bound {
                l.SetComputeRootSignature(&c.root);
                l.SetPipelineState(&c.pso);
                l.SetComputeRootUnorderedAccessView(4, budget);
                bound = true;
            }
            l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, src_gpu);
            l.SetComputeRootShaderResourceView(2, count_gpu);
            l.SetComputeRootUnorderedAccessView(3, dst_gpu);
            l.Dispatch(records.div_ceil(64), 1, 1);
        }
    }
}

#[cfg(test)]
mod clamp_shader_tests {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::{Interface, PCSTR, s};

    use super::{IN_PARTS, SOURCE, make_for, record_clamp_at};

    #[test]
    fn clamp_shader_compiles_and_uses_group_aggregated_atomics() {
        assert!(SOURCE.contains("InterlockedAdd(budget[6], n, was)"));
        assert!(SOURCE.contains("InterlockedAdd(budget[5], changed_count, was)"));
        assert!(!SOURCE.contains("InterlockedAdd(budget[6], 1u"));
        assert!(!SOURCE.contains("InterlockedAdd(budget[5], 1u"));
        assert!(SOURCE.contains("if (c > BUDGET - total_cost) {\n                total_cost = BUDGET + 1u;\n                break;\n            }"));

        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: static source string and entry/target literals live for the call.
        let res = unsafe {
            D3DCompile(
                SOURCE.as_ptr().cast(),
                SOURCE.len(),
                PCSTR::null(),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        assert!(res.is_ok(), "indirect clamp shader failed to compile: {res:?}");
        let blob = code.expect("compiled DXBC blob");
        // SAFETY: valid COM blob returned by D3DCompile.
        assert!(unsafe { blob.GetBufferSize() } > 0);
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn clamp_shader_executes_bit_exact_on_hardware() {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }
            .expect("D3D12CreateDevice failed");
        let device = device.expect("D3D12 device");
        let clamp = make_for(&device).expect("compile clamp pipeline");

        // Helper for a mapped shared UAV buffer (CPU write-back + GPU read/write).
        let make_shared = |bytes: u64| -> (ID3D12Resource, *mut u32) {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buf: Option<ID3D12Resource> = None;
            let mut ptr = std::ptr::null_mut();
            // SAFETY: plain creation and mapping of a CPU-accessible UAV buffer.
            unsafe {
                device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buf,
                    )
                    .expect("CreateCommittedResource failed");
                let b = buf.unwrap();
                b.Map(0, None, Some(&mut ptr)).expect("Map failed");
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, bytes as usize);
                (b, ptr.cast::<u32>())
            }
        };

        // 1. Multi-group draw clamping fast path (70 records across 2 groups: 69 valid + 1 sentinel).
        let (src, src_p) = make_shared(4096);
        let (dst, dst_p) = make_shared(4096);
        let (budget, budget_p) = make_shared(256);
        // SAFETY: writing within the 4096-byte mapped src buffer (70 * 16 = 1120 bytes).
        unsafe {
            for i in 0..70u32 {
                let base = (i * 4) as usize;
                if i == 5 {
                    // Unfilled sentinel slot (>= 2^23) -> clamped to (0, 0), changed = true.
                    *src_p.add(base) = 1 << 24;
                    *src_p.add(base + 1) = 1;
                } else {
                    *src_p.add(base) = 100;
                    *src_p.add(base + 1) = 3;
                }
                *src_p.add(base + 2) = 7;
                *src_p.add(base + 3) = 11;
            }
        }

        // 1b. Single-group budget saturation slow path (deterministic lane order).
        let (ov_src, ov_src_p) = make_shared(256);
        let (ov_dst, ov_dst_p) = make_shared(256);
        let (ov_budget, ov_budget_p) = make_shared(256);
        // SAFETY: writing 4 draw records (64 bytes) and pre-seeding budget[0].
        unsafe {
            for i in 0..4u32 {
                let base = (i * 4) as usize;
                *ov_src_p.add(base) = if i == 3 { 0 } else { 500 };
                *ov_src_p.add(base + 1) = if i == 3 { 0 } else { 2 }; // cost = 1000 each
                *ov_src_p.add(base + 2) = i;
                *ov_src_p.add(base + 3) = i + 10;
            }
            // Room for 2,500 -> records 0 & 1 fit (2,000), record 2 overflows (1,000 > 500),
            // record 3 has cost 0 so still passes unchanged.
            *ov_budget_p.add(0) = (1u32 << 27) - 2_500;
        }

        // 2. Test compute split (IN_PARTS) for 115,200 groups in x.
        let (split_src, split_src_p) = make_shared(256);
        let (split_dst, split_dst_p) = make_shared(256);
        let (split_budget, split_budget_p) = make_shared(256);
        // SAFETY: writing 3 dwords into 256-byte buffer.
        unsafe {
            *split_src_p.add(0) = 115_200;
            *split_src_p.add(1) = 1;
            *split_src_p.add(2) = 1;
        }

        // 3. Test mesh indirect (rkind = 10) with 3 records: 2 valid (10, 50) + 1 invalid (0xFFFF_FFFF).
        let (mesh_src, mesh_src_p) = make_shared(256);
        let (mesh_dst, mesh_dst_p) = make_shared(256);
        let (mesh_budget, mesh_budget_p) = make_shared(256);
        // SAFETY: writing 9 dwords into 256-byte buffer.
        unsafe {
            *mesh_src_p.add(0) = 10;
            *mesh_src_p.add(1) = 1;
            *mesh_src_p.add(2) = 1;
            *mesh_src_p.add(3) = 50;
            *mesh_src_p.add(4) = 1;
            *mesh_src_p.add(5) = 1;
            *mesh_src_p.add(6) = u32::MAX;
            *mesh_src_p.add(7) = 1;
            *mesh_src_p.add(8) = 1;
        }

        // 4. Upper-bound saturation stress test: 64 active draw records each at the
        // max per-record draw cost (vertex_count = 1, instance_count = 1 << 26 -> cost = 2^26).
        // Combined with the source invariant check above, verifies that only the first 2
        // records (2 * 2^26 == BUDGET == 2^27) pass and records 2..64 are clamped to 0.
        let (wrap_src, wrap_src_p) = make_shared(4096);
        let (wrap_dst, wrap_dst_p) = make_shared(4096);
        let (wrap_budget, wrap_budget_p) = make_shared(256);
        // SAFETY: writing 64 * 16 = 1024 bytes into 4096-byte buffer.
        unsafe {
            for i in 0..64u32 {
                let base = (i * 4) as usize;
                *wrap_src_p.add(base) = 1;
                *wrap_src_p.add(base + 1) = 1u32 << 26;
                *wrap_src_p.add(base + 2) = i;
                *wrap_src_p.add(base + 3) = i + 1;
            }
        }

        // Bounded prepass: run the actual admission HLSL over offsets, optional
        // count buffers, boundaries up to 4096, and GPU atomic page-budget exhaustion.
        let route = super::make_from(&device, include_str!("prepass_admission.hlsl")).expect("compile admission");
        let (route_src, route_src_p) = make_shared(8192);
        let (route_dst, route_dst_p) = make_shared(16384);
        let (route_count, route_count_p) = make_shared(4096);
        let (route_budget, route_budget_p) = make_shared(256);
        let mut cases = Vec::new();
        for x in [0u32, 1, 63, 64, 65, 314, 1096, 3344, 4096, 4097, 65535] {
            for y in [0u32, 1, 2] {
                for z in [0u32, 1, 2] {
                    for count in [None, Some(0u32), Some(1u32), Some(17u32)] {
                        cases.push(([x,y,z],count));
                    }
                }
            }
        }
        for (i,(a,c)) in cases.iter().enumerate() {
            unsafe {
                std::ptr::copy_nonoverlapping(a.as_ptr(), route_src_p.add(i*3), 3);
                *route_count_p.add(i) = c.unwrap_or(0);
                for j in 0..6 { *route_dst_p.add(i*6+j) = 0xdeadbeef; }
            }
        }
        // Exhaustion batch (budget 1000 pages, 19 a group, word 15): 30 fits (570), the next 30
        // would pass the budget and closes the batch, so everything after it is refused too
        // (the refused are always the batch's last). Its refused records run as the next batch
        // (word 17, round bit): 30 and 20 fit (950), 3 would pass it (1007) and closes it.
        let (exh_src, exh_src_p) = make_shared(256);
        let (exh_dst, exh_dst_p) = make_shared(512);
        let (next_dst, next_dst_p) = make_shared(512);
        let exh_cases: [[u32; 3]; 7] = [
            [30, 1, 1], [30, 1, 1], [0, 1, 1], [20, 1, 1], [3, 1, 1], [2, 1, 1], [1, 1, 1],
        ];
        // Heavy-scene sizes at the real budget (word 16): 314, 4,096 (the table's whole) and
        // 1,000 groups are all admitted, 102,790 pages of 131,008; y = 2 is refused.
        let real_budget = crate::draw::prepass_ring(crate::prepass_recovery::ARENA_BYTES)
            .and_then(crate::prepass_recovery::batch_page_budget).expect("budget");
        let heavy_cases: [[u32; 3]; 4] = [[314, 1, 1], [4096, 1, 1], [1000, 1, 1], [2, 2, 1]];
        let (heavy_src, heavy_src_p) = make_shared(256);
        let (heavy_dst, heavy_dst_p) = make_shared(512);
        // Negative control: the admission with its budget check taken out must be caught
        // overflowing the same exhaustion batch (own budget words).
        let planted = include_str!("prepass_admission.hlsl").replace("if (cur <= page_budget - need) {", "if (true) {");
        assert_ne!(planted, include_str!("prepass_admission.hlsl"), "plant applied");
        let route_bad = super::make_from(&device, &planted).expect("compile planted admission");
        let (bad_dst, bad_dst_p) = make_shared(512);
        let (bad_budget, bad_budget_p) = make_shared(256);
        for (i, a) in exh_cases.iter().enumerate() {
            unsafe {
                std::ptr::copy_nonoverlapping(a.as_ptr(), exh_src_p.add(i * 3), 3);
                for j in 0..6 { *exh_dst_p.add(i * 6 + j) = 0xdeadbeef; *next_dst_p.add(i * 6 + j) = 0xdeadbeef; *bad_dst_p.add(i * 6 + j) = 0xdeadbeef; }
            }
        }
        for (i, a) in heavy_cases.iter().enumerate() {
            unsafe {
                std::ptr::copy_nonoverlapping(a.as_ptr(), heavy_src_p.add(i * 3), 3);
                for j in 0..6 { *heavy_dst_p.add(i * 6 + j) = 0xdeadbeef; }
            }
        }

        // SAFETY: plain D3D12 command queue/list execution and fence sync.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("CreateCommandQueue");
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("CreateCommandAllocator");
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("CreateCommandList");

            assert!(record_clamp_at(
                &clamp,
                &list,
                (&dst, 0),
                budget.GetGPUVirtualAddress(),
                (&src, 0),
                None,
                (0, 16, 70),
                0,
            ));
            assert!(record_clamp_at(
                &clamp,
                &list,
                (&ov_dst, 0),
                ov_budget.GetGPUVirtualAddress(),
                (&ov_src, 0),
                None,
                (0, 16, 4),
                0,
            ));
            assert!(record_clamp_at(
                &clamp,
                &list,
                (&split_dst, 0),
                split_budget.GetGPUVirtualAddress(),
                (&split_src, 0),
                None,
                (2, 12, 1),
                IN_PARTS,
            ));
            assert!(record_clamp_at(
                &clamp,
                &list,
                (&mesh_dst, 0),
                mesh_budget.GetGPUVirtualAddress(),
                (&mesh_src, 0),
                None,
                (10, 12, 3),
                0,
            ));
            assert!(record_clamp_at(
                &clamp,
                &list,
                (&wrap_dst, 0),
                wrap_budget.GetGPUVirtualAddress(),
                (&wrap_src, 0),
                None,
                (0, 16, 64),
                0,
            ));

            // Every admission of a batch after the last (as `route_mesh` records them).
            let uav_barrier = [D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }];
            let large_budget = 10_000_000u32;
            for (i,(_,c)) in cases.iter().enumerate() {
                assert!(super::record_route_at(&route, &list, (&route_dst, (i*24) as u64),
                    route_budget.GetGPUVirtualAddress(), (&route_src,(i*12) as u64),
                    c.map(|_| (&route_count,(i*4) as u64)), 19, large_budget, 14));
                list.ResourceBarrier(&uav_barrier);
            }
            for i in 0..heavy_cases.len() {
                assert!(super::record_route_at(&route, &list, (&heavy_dst, (i*24) as u64),
                    route_budget.GetGPUVirtualAddress(), (&heavy_src, (i*12) as u64), None, 19, real_budget, 16));
                list.ResourceBarrier(&uav_barrier);
            }
            for i in 0..exh_cases.len() {
                assert!(super::record_route_at(&route, &list, (&exh_dst, (i*24) as u64),
                    route_budget.GetGPUVirtualAddress(), (&exh_src, (i*12) as u64), None, 19, 1000, 15));
                list.ResourceBarrier(&uav_barrier);
            }
            // The next batch reads the refused part of each record (+12), round bit set.
            for i in 0..exh_cases.len() {
                assert!(super::record_route_at(&route, &list, (&next_dst, (i*24) as u64),
                    route_budget.GetGPUVirtualAddress(), (&exh_dst, (i*24 + 12) as u64), None, 19, 1000, 17 | 1 << 16));
                list.ResourceBarrier(&uav_barrier);
            }
            for i in 0..exh_cases.len() {
                assert!(super::record_route_at(&route_bad, &list, (&bad_dst, (i*24) as u64),
                    bad_budget.GetGPUVirtualAddress(), (&exh_src, (i*12) as u64), None, 19, 1000, 15));
                list.ResourceBarrier(&uav_barrier);
            }
            list.Close().expect("Close");
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            let event = CreateEventW(None, false, false, None).expect("CreateEventW");
            queue.Signal(&fence, 1).expect("Signal");
            fence.SetEventOnCompletion(1, event).expect("SetEventOnCompletion");
            WaitForSingleObject(event, INFINITE);
            let _ = CloseHandle(event);

            // The admission as written in the shader, one dispatch after another.
            let mut stats = [0u32; 4];
            let mut model = |records: &[[u32; 3]], gp: u32, budget: u32, rescue: bool| {
                let mut word = 0u32;
                let mut out = Vec::new();
                for &original in records {
                    let nonzero = !original.contains(&0);
                    let need = original[0].saturating_mul(gp);
                    let eligible = nonzero && original[1..] == [1, 1] && original[0] <= crate::prepass_recovery::GROUP_CAP;
                    let fits = eligible && need <= budget && word <= budget - need;
                    if fits { word += need; } else if nonzero { word = u32::MAX; }
                    if nonzero {
                        if fits { stats[0] += 1 } else if rescue { stats[1] += 1 }
                        stats[3] = stats[3].max(original[0]);
                    } else if !rescue {
                        stats[2] += 1;
                    }
                    out.push(if fits { [original, [0; 3]].concat() } else { [[0; 3], original].concat() });
                }
                (out, word)
            };
            let originals: Vec<[u32; 3]> = cases.iter().map(|(a, c)| if *c == Some(0) { [0; 3] } else { *a }).collect();
            let (want, word14) = model(&originals, 19, large_budget, false);
            for (i, w) in want.iter().enumerate() {
                assert_eq!(std::slice::from_raw_parts(route_dst_p.add(i*6), 6), &w[..], "routed record {i}: {:?}", cases[i]);
                assert_eq!(std::slice::from_raw_parts(route_src_p.add(i*3), 3), &cases[i].0[..]);
            }
            assert_eq!(*route_budget_p.add(14), word14);
            let (want, word16) = model(&heavy_cases, 19, real_budget, false);
            for (i, w) in want.iter().enumerate() {
                assert_eq!(std::slice::from_raw_parts(heavy_dst_p.add(i*6), 6), &w[..], "heavy record {i}: {:?}", heavy_cases[i]);
            }
            // 314, 4,096 and 1,000 groups admitted, each exactly as the original record.
            for i in 0..3 { assert_eq!(std::slice::from_raw_parts(heavy_dst_p.add(i*6), 3), &heavy_cases[i][..]); }
            assert_eq!(*route_budget_p.add(16), word16);
            let (want, word15) = model(&exh_cases, 19, 1000, false);
            for (i, w) in want.iter().enumerate() {
                assert_eq!(std::slice::from_raw_parts(exh_dst_p.add(i*6), 6), &w[..], "exhaustion record {i}");
            }
            assert_eq!(*route_budget_p.add(15), word15);
            assert_eq!(word15, u32::MAX, "the first refusal closes the batch");
            let refused: Vec<[u32; 3]> = (0..exh_cases.len()).map(|i| [*exh_dst_p.add(i*6+3), *exh_dst_p.add(i*6+4), *exh_dst_p.add(i*6+5)]).collect();
            assert_eq!(refused, vec![[0; 3], [30, 1, 1], [0, 1, 1], [20, 1, 1], [3, 1, 1], [2, 1, 1], [1, 1, 1]]);
            let (want, word17) = model(&refused, 19, 1000, true);
            for (i, w) in want.iter().enumerate() {
                assert_eq!(std::slice::from_raw_parts(next_dst_p.add(i*6), 6), &w[..], "next batch record {i}");
            }
            assert_eq!(*route_budget_p.add(17), word17);
            assert_eq!(std::slice::from_raw_parts(route_budget_p.add(10), 4), &stats[..]);
            // The arena is never passed: what each batch admitted fits its budget.
            let admitted = |p: *mut u32, n: usize| (0..n).map(|i| *p.add(i*6) * 19).sum::<u32>();
            assert_eq!(admitted(exh_dst_p, exh_cases.len()), 570);
            assert_eq!(admitted(next_dst_p, exh_cases.len()), 950);
            assert_eq!(admitted(heavy_dst_p, heavy_cases.len()), (314 + 4096 + 1000) * 19);
            assert!(admitted(heavy_dst_p, heavy_cases.len()) <= real_budget);
            // Negative control caught: without the budget check the same batch takes 1,634 pages of 1,000.
            let bad = admitted(bad_dst_p, exh_cases.len());
            assert!(bad > 1000, "planted overflow not caught: {bad}");
            let _ = bad_budget_p;
            eprintln!("mesh admission hardware: {} + {} + {} + {} cases exact; heavy 314/4096/1000 admitted ({} of {real_budget} pages); full batch 570 + next batch 950 of 1000; planted overflow caught ({bad} of 1000); stats {stats:?}",
                cases.len(), heavy_cases.len(), exh_cases.len(), exh_cases.len(), (314 + 4096 + 1000) * 19);

            // Verify Case 1 (70 draws across 2 groups: record 5 sentinel -> 0, all 69 valid preserved).
            assert_eq!((*dst_p.add(0), *dst_p.add(1), *dst_p.add(2), *dst_p.add(3)), (100, 3, 7, 11));
            assert_eq!((*dst_p.add(5 * 4), *dst_p.add(5 * 4 + 1)), (0, 0));
            assert_eq!((*dst_p.add(69 * 4), *dst_p.add(69 * 4 + 1)), (100, 3));
            assert_eq!(*budget_p.add(0), 69 * 300);
            assert_eq!(*budget_p.add(1), 0, "non-mesh dispatch must not touch largest_asked");
            assert_eq!(*budget_p.add(2), 0, "non-mesh dispatch must not touch all_asked");
            assert_eq!(*budget_p.add(5), 1, "only sentinel draw changed");
            assert_eq!(*budget_p.add(6), 70, "all 70 draw records counted");

            // Verify Case 1b (budget saturation slow path).
            assert_eq!((*ov_dst_p.add(0), *ov_dst_p.add(1)), (500, 2));
            assert_eq!((*ov_dst_p.add(4), *ov_dst_p.add(5)), (500, 2));
            assert_eq!((*ov_dst_p.add(8), *ov_dst_p.add(9)), (0, 0));
            assert_eq!((*ov_dst_p.add(12), *ov_dst_p.add(13)), (0, 0));
            assert_eq!(*ov_budget_p.add(0), 1u32 << 27, "budget should saturate cleanly");
            assert_eq!(*ov_budget_p.add(5), 1, "only record 2 overflowed");
            assert_eq!(*ov_budget_p.add(6), 4, "all 4 records counted");

            // Verify Case 2 (compute split: 65535 + 49665 = 115200).
            assert_eq!((*split_dst_p.add(0), *split_dst_p.add(1), *split_dst_p.add(2)), (65_535, 1, 1));
            assert_eq!((*split_dst_p.add(3), *split_dst_p.add(4), *split_dst_p.add(5)), (49_665, 1, 1));
            assert_eq!(*split_budget_p.add(0), 115_200 * 64);
            assert_eq!(*split_budget_p.add(5), 0);
            assert_eq!(*split_budget_p.add(6), 1);

            // Verify Case 3 (mesh: 10 + 50 valid, u32::MAX clamped to 0).
            assert_eq!((*mesh_dst_p.add(0), *mesh_dst_p.add(1), *mesh_dst_p.add(2)), (10, 1, 1));
            assert_eq!((*mesh_dst_p.add(3), *mesh_dst_p.add(4), *mesh_dst_p.add(5)), (50, 1, 1));
            assert_eq!((*mesh_dst_p.add(6), *mesh_dst_p.add(7), *mesh_dst_p.add(8)), (0, 0, 0));
            assert_eq!(*mesh_budget_p.add(0), 60 * 128);
            assert_eq!(*mesh_budget_p.add(1), 50, "largest_asked = 50");
            assert_eq!(*mesh_budget_p.add(2), 60, "all_asked = 10 + 50");
            assert_eq!(*mesh_budget_p.add(5), 1, "1 mesh sentinel record changed");
            assert_eq!(*mesh_budget_p.add(6), 3, "all 3 mesh records counted");

            // Verify Case 4 (64 * 2^26 upper-bound saturation stress test: only records 0 and 1 fit).
            for i in 0..64usize {
                let expected = if i < 2 { (1, 1u32 << 26) } else { (0, 0) };
                assert_eq!(
                    (*wrap_dst_p.add(i * 4), *wrap_dst_p.add(i * 4 + 1)),
                    expected,
                    "record {i} mismatch in 64x2^26 upper-bound saturation test"
                );
            }
            assert_eq!(*wrap_budget_p.add(0), 1u32 << 27, "budget must saturate at BUDGET");
            assert_eq!(*wrap_budget_p.add(5), 62, "records 2..64 (62 records) must be clamped");
            assert_eq!(*wrap_budget_p.add(6), 64, "all 64 records counted");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The groups in x of the records the clamp writes in parts for a
    /// dispatch of `given` groups (one in y and z), as `SOURCE` makes
    /// them: the request whole while the parts hold it, its first
    /// [`PART`] groups over that.
    fn parts(given: u32) -> [u32; SPLIT as usize] {
        let x = if given <= SPLIT * PART { given } else { given.min(PART) };
        std::array::from_fn(|part| x.saturating_sub(part as u32 * PART).min(PART))
    }

    #[test]
    fn shader_splits_as_the_host_executes() {
        // The shader has the count of parts and the size of one as its own
        // text; the host executes `SPLIT` records of at most `PART` groups.
        assert!(SOURCE.contains(&format!("static const uint SPLIT = {SPLIT};")));
        assert!(SOURCE.contains(&format!("given.x <= SPLIT * {PART}u")));
        assert!(SOURCE.contains(&format!("min(groups.x - before, {PART}u)")));
    }

    #[test]
    fn parts_hold_the_final_gather_at_every_render_size() {
        // 8 groups for each 16x16 tile: 115,200, 153,920 and 259,200, and
        // at the ultrawide outputs the title renders whole, 154,800 and
        // 230,400.
        for (width, height) in [(2560, 1440), (2960, 1664), (3840, 2160), (3440, 1440), (5120, 1440)] {
            let groups = (width / 16) * (height / 16) * 8;
            assert!(groups <= SPLIT * PART, "{width}x{height}: {groups} groups");
        }
    }

    #[test]
    fn every_group_runs_once_while_the_parts_hold_the_dispatch() {
        // Around what two parts held (131,070), the final gather at
        // 2960x1664 and 3840x2160, and the most the parts hold.
        for given in [0, 1, PART, PART + 1, 131_070, 131_071, 153_920, 259_200, SPLIT * PART] {
            let parts = parts(given);
            assert_eq!(parts.iter().sum::<u32>(), given);
            assert!(parts.iter().all(|&x| x <= PART));
            // Each part starts where the one before it ends: none follows
            // a part that is not full.
            assert!(parts.windows(2).all(|pair| pair[1] == 0 || pair[0] == PART), "{given}: {parts:?}");
        }
        // Over what the parts hold, the first runs alone.
        let parts = parts(SPLIT * PART + 1);
        assert_eq!((parts[0], parts[1..].iter().sum::<u32>()), (PART, 0));
    }

    /// The most groups program `hash` has on a screen of `width` x `height`,
    /// as the console's programs count them (not by [`parts_for`]'s sum).
    fn most_groups(hash: &str, width: u32, height: u32) -> u32 {
        match hash {
            // An 8x8 tile each.
            "1f1fbd86759b3da2" | "b96880482a17f632" | "c4183d3cbee28e8e" | "e4a9f58e3acfcf7b" => {
                width.div_ceil(8) * height.div_ceil(8)
            }
            // 8 groups of 8x4 each 16x16 tile.
            "2dc364df5d3278b8" | "940c2635dc1312f4" => width.div_ceil(16) * height.div_ceil(16) * 8,
            // 4 groups of 8x8 each 16x16 tile.
            "34992f2b65a789a5" | "71883e40620a567a" | "cad2edef5ecea3ba" => {
                width.div_ceil(16) * height.div_ceil(16) * 4
            }
            _ => panic!("{hash} does not follow the screen"),
        }
    }

    #[test]
    fn the_programs_that_follow_the_screen_are_executed_in_parts() {
        assert!(OVER_SCREEN.windows(2).all(|pair| pair[0].0 < pair[1].0), "in order");
        assert!(OVER_SCREEN.iter().all(|(hash, _)| OVER.binary_search(hash).is_ok()));
        // By content, whatever the screen: always every part.
        let content: Vec<&str> =
            OVER.iter().copied().filter(|hash| OVER_SCREEN.iter().all(|(h, _)| h != hash)).collect();
        assert_eq!(
            content,
            ["0ea6fac38d096770", "0f303afc7d91c03a", "1a90e86251be0059", "559d9f0184e15fe3", "731a39171b568298"]
        );
        // The trail map's 256 x 256, and the wet in-scattering at native 3840x2160 (484 x 270).
        assert_eq!(parts(256 * 256), [65_535, 1, 0, 0]);
        assert_eq!(parts(484 * 270), [65_535, 65_145, 0, 0]);
        for hash in content {
            for size in [(0, 0), (1280, 720), (3440, 1440), (3840, 2160)] {
                assert_eq!(parts_at(hash, size), SPLIT, "{hash} {size:?}");
            }
        }
    }

    /// `LARP_INDIRECT_SPLIT` at the two sizes it is for, with every tile of
    /// the screen in the record: no group is in a part left out, and one part
    /// fewer would lose some.
    #[test]
    fn the_parts_executed_hold_every_group_at_3440x1440_and_3840x2160() {
        // Size, then the parts at 4 and at 8 groups a tile.
        for (width, height, tiles, gathers) in [(3440, 1440, 2, 3), (3840, 2160, 2, 4)] {
            for &(hash, per_tile) in OVER_SCREEN {
                let given = most_groups(hash, width, height);
                let run = parts_at(hash, (width, height)) as usize;
                let at = format!("{hash} at {width}x{height}: {given} groups in {run} parts");
                assert_eq!(run, if per_tile == 8 { gathers } else { tiles }, "{at}");
                let parts = parts(given);
                assert_eq!(parts[..run].iter().sum::<u32>(), given, "{at}: a needed part is left out");
                assert!(parts[run..].iter().all(|&x| x == 0), "{at}: a needed part is left out");
                assert!(parts[..run - 1].iter().sum::<u32>() < given, "{at}: the last part is needed");
            }
        }
    }

    /// Every output up to 5120x2160 on an 8-line grid (1080 lines are no
    /// whole 16x16 tiles): what all [`SPLIT`] parts run, the parts executed
    /// run.
    #[test]
    fn no_screen_size_loses_a_group() {
        for width in (640..=5120).step_by(8) {
            for height in (360..=2160).step_by(8) {
                for &(hash, _) in OVER_SCREEN {
                    let run = parts_at(hash, (width, height)) as usize;
                    let parts = parts(most_groups(hash, width, height));
                    assert!(parts[run..].iter().all(|&x| x == 0), "{hash} at {width}x{height}: {parts:?}, {run} run");
                }
            }
        }
    }

    #[test]
    fn an_unknown_screen_size_runs_every_part() {
        for &(hash, _) in OVER_SCREEN {
            for size in [(0, 0), (0, 1440), (3440, 0)] {
                assert_eq!(parts_at(hash, size), SPLIT, "{hash} {size:?}");
            }
        }
        // No program of these: never fewer.
        assert_eq!(parts_at("", (1280, 720)), SPLIT);
    }

    #[test]
    fn the_title_size_is_the_largest_since_the_reset() {
        let size = TitleSize::unknown();
        assert_eq!(size.get(), (0, 0));
        // DLSS Quality of 3840x2160: the output, whose tiles are the most.
        assert!(size.note([(2560, 1440), (3840, 2160)]));
        assert_eq!(size.get(), (3840, 2160));
        // A smaller output asked after it takes nothing away.
        assert!(!size.note([(1280, 720), (1920, 1080)]));
        assert_eq!(size.get(), (3840, 2160));
        // Each side by itself.
        assert!(size.note([(5120, 1440), (5120, 1440)]));
        assert_eq!(size.get(), (5120, 2160));
        size.forget();
        assert_eq!(size.get(), (0, 0));
        assert!(size.note([(3440, 1440), (3440, 1440)]));
        assert_eq!(size.get(), (3440, 1440));
        // A size that is none leaves it unknown.
        size.forget();
        assert!(!size.note([(0, 0), (-1, 0)]));
        assert_eq!(size.get(), (0, 0));
    }

    /// The records [`bound_split`] has the card write for a dispatch of
    /// `given` groups in x (one in y and z): recorded into a host list as
    /// a title's dispatch is, run, and copied back.
    fn records_on_the_card(host: &crate::host::Host, given: u32) -> [[u32; 3]; SPLIT as usize] {
        const BYTES: u64 = SPLIT as u64 * PART_BYTES;
        let (src, data) = host.upload_buffer(crate::hostmem::Pool::Upload, PART_BYTES).expect("upload buffer");
        // SAFETY: the upload buffer is mapped and holds one record.
        unsafe { data.cast::<[u32; 3]>().write_unaligned([given, 1, 1]) };
        let clamp = host.new_list().unwrap();
        let (dst, at) = bound_split(&clamp, (&src, 0)).expect("the clamp was recorded");
        clamp.close();
        host.execute(&[&clamp]);
        let mut back: Option<ID3D12Resource> = None;
        // SAFETY: a readback buffer of the records' size on the live device.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: BYTES,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut back,
                )
                .unwrap();
        }
        let back = back.unwrap();
        // A list of its own: the clamp's has run, and the scratch buffer
        // is in the common state again.
        let copy = host.new_list().unwrap();
        // SAFETY: an open list; both buffers live and hold `BYTES` there.
        copy.noted(crate::emptylists::WORK);
        unsafe { copy.list.CopyBufferRegion(&back, 0, &dst, at, BYTES) };
        copy.close();
        host.execute(&[&copy]);
        let mut records = [[0u32; 3]; SPLIT as usize];
        // SAFETY: the copy has run; the mapping holds `BYTES` bytes, as
        // `records` does.
        unsafe {
            let mut mapped = std::ptr::null_mut();
            back.Map(0, None, Some(&mut mapped)).unwrap();
            std::ptr::copy_nonoverlapping(mapped.cast::<u8>(), records.as_mut_ptr().cast::<u8>(), BYTES as usize);
            back.Unmap(0, None);
        }
        clamp.release();
        copy.release();
        records
    }

    #[test]
    #[ignore = "requires D3D12: the card runs the clamp"]
    fn the_card_writes_every_group_into_one_part() {
        let host = crate::host::host().expect("a D3D12 host");
        // Around what two parts held, the final gather at 2960x1664 and
        // 3840x2160, the most the parts hold, and one group over it.
        for given in [131_070, 131_071, 153_920, 259_200, SPLIT * PART, SPLIT * PART + 1] {
            let records = records_on_the_card(host, given);
            assert_eq!(records.map(|record| record[0]), parts(given), "{given} groups: {records:?}");
            assert!(records.iter().all(|record| record[1..] == [1, 1]), "{given} groups: {records:?}");
        }
    }

    /// A kind of copy for the guard's tests.
    const PCB: crate::shadow::CopyKind =
        crate::shadow::CopyKind { place: "pcb", pooled: false, slab: false, tight: false, taken: false };

    fn guard_counts(tag: u32) -> GuardCounts {
        guard_book().program(tag).counts
    }

    /// The three words at `at`, read as the card or the processor finds them.
    fn words_at(at: usize) -> [u32; 3] {
        // SAFETY: 12 bytes a test holds.
        unsafe { (at as *const [u32; 3]).read_volatile() }
    }

    /// `given` written where a test's title memory is.
    fn title_writes(address: u64, given: [u32; 3]) {
        // SAFETY: 12 bytes a test holds.
        unsafe { (address as *mut [u32; 3]).write_volatile(given) };
    }

    #[test]
    fn the_guards_place_holds_a_count_or_nothing() {
        for given in [[0, 0, 0], [3, 1, 1], [CPU_MOST, 1, 1], [40_000, 1, 1], [PART, 1, 1], [1_024, 1_024, 1], [0, 9, 9]] {
            assert_eq!(guard_kept(given), given, "{given:?}");
        }
        // Must fail without the bounds: the bits of the float 1.0 are over a
        // billion groups, and 65,535 a dimension is over the groups of a dispatch.
        for given in [
            [0x3f80_0000, 1, 1],
            [PART + 1, 1, 1],
            [1, PART + 1, 1],
            [1, 1, u32::MAX],
            [u32::MAX; 3],
            [1_024, 1_025, 1],
            [PART, PART, PART],
        ] {
            assert_eq!(guard_kept(given), [0; 3], "{given:?}");
        }
    }

    #[test]
    fn the_guards_forms_are_its_words() {
        assert_eq!(guard_mode_of(None), Guard::Off);
        assert_eq!(guard_mode_of(Some("0")), Guard::Off);
        assert_eq!(guard_mode_of(Some("off")), Guard::Off);
        assert_eq!(guard_mode_of(Some("1")), Guard::Place);
        assert_eq!(guard_mode_of(Some("on")), Guard::Place);
        assert_eq!(guard_mode_of(Some("watch")), Guard::Watch);
    }

    #[test]
    fn the_guard_fills_the_place_at_the_preparation_and_says_what_changed() {
        const TAG: u32 = 0x7e57_0001;
        let mut title = Box::new([3u32, 1, 1]);
        let address = title.as_mut_ptr() as u64;
        let mut place = Box::new([0xdead_beefu32; 3]);
        let at = place.as_mut_ptr() as usize;
        let record = guard_begin(TAG, address, (PCB, address, 12), guard_read(address).expect("readable"), at);
        // The place holds the call's count before any preparation.
        assert_eq!(words_at(at), [3, 1, 1]);
        // The title fills the record after its call: the preparation takes the new count.
        title_writes(address, [5, 1, 1]);
        guard_prepared(&record, false);
        assert_eq!(words_at(at), [5, 1, 1]);
        let c = guard_counts(TAG);
        assert_eq!((c.records, c.prepared, c.late, c.no_count, c.again, c.landed_other), (1, 1, 1, 0, 0, 0));
        // Written while the list is in the air: the place keeps what was
        // prepared (the title's copy would not), and the reset says it.
        title_writes(address, [7, 1, 1]);
        assert_eq!(words_at(at), [5, 1, 1]);
        drop(GuardLanding(record));
        assert_eq!(guard_counts(TAG).landed_other, 1);
        assert!(guard_book().air.iter().all(|entry| entry.0 != address), "a reset record is not in the air");
        // Control: a list reset without a preparation reads and says nothing.
        let unsent = guard_begin(TAG, address, (PCB, address, 12), [7, 1, 1], at);
        title_writes(address, [8, 1, 1]);
        drop(GuardLanding(unsent));
        assert_eq!(guard_counts(TAG).landed_other, 1);
        drop((title, place));
    }

    #[test]
    fn the_guard_runs_what_is_no_count_empty_and_the_watch_form_writes_nothing() {
        const TAG: u32 = 0x7e57_0002;
        let mut title = Box::new([4u32, 1, 1]);
        let address = title.as_mut_ptr() as u64;
        let mut place = Box::new([0xdead_beefu32; 3]);
        let at = place.as_mut_ptr() as usize;
        let record = guard_begin(TAG, address, (PCB, address, 12), [4, 1, 1], at);
        // The bits of the float 1.0 where the count was: over a billion groups.
        title_writes(address, [0x3f80_0000, 1, 1]);
        guard_prepared(&record, false);
        assert_eq!(words_at(at), [0; 3], "run empty");
        // The watch form has no place: counted and said, nothing written.
        let watched = guard_begin(TAG, address, (PCB, address, 12), [4, 1, 1], 0);
        guard_prepared(&watched, false);
        assert_eq!(words_at(at), [0; 3]);
        let c = guard_counts(TAG);
        assert_eq!((c.records, c.prepared, c.no_count, c.late, c.over), (2, 2, 2, 2, 0));
        // A count over the table's bound is a count: executed as it is, and counted.
        title_writes(address, [CPU_MOST + 1, 1, 1]);
        guard_prepared(&record, false);
        assert_eq!(words_at(at), [CPU_MOST + 1, 1, 1]);
        assert_eq!(guard_counts(TAG).over, 1);
        // The card's shaders writing the bytes in the title's copy is counted apart.
        guard_prepared(&record, true);
        assert_eq!(guard_counts(TAG).card_writes, 1);
        drop((GuardLanding(record), GuardLanding(watched), title, place));
    }

    #[test]
    fn the_guard_says_a_record_written_anew_while_an_earlier_list_is_not_reset() {
        const TAG: u32 = 0x7e57_0003;
        let mut title = Box::new([2u32, 1, 1]);
        let address = title.as_mut_ptr() as u64;
        let first = guard_begin(TAG, address, (PCB, address, 12), [2, 1, 1], 0);
        guard_prepared(&first, false);
        // The same count again at the address: nothing to say.
        let same = guard_begin(TAG, address, (PCB, address, 12), [2, 1, 1], 0);
        guard_prepared(&same, false);
        assert_eq!(guard_counts(TAG).again, 0);
        // The next frame's record at the same address, the first list not reset.
        title_writes(address, [9, 1, 1]);
        let next = guard_begin(TAG, address, (PCB, address, 12), [9, 1, 1], 0);
        guard_prepared(&next, false);
        assert_eq!(guard_counts(TAG).again, 1);
        // Control: once the earlier lists are reset, a new count at the address is no such case.
        drop((GuardLanding(first), GuardLanding(same), GuardLanding(next)));
        title_writes(address, [11, 1, 1]);
        let after = guard_begin(TAG, address, (PCB, address, 12), [11, 1, 1], 0);
        guard_prepared(&after, false);
        assert_eq!(guard_counts(TAG).again, 1);
        drop((GuardLanding(after), title));
    }

    #[test]
    fn the_guards_lines_are_rate_limited_by_kind() {
        let mut program = GuardProgram { tag: 1, counts: GuardCounts::default(), last: String::new(), said: [(None, 0); GUARD_KINDS] };
        let start = std::time::Instant::now();
        // The first sixteen of a kind are always said.
        assert!((1..=16).all(|n| program.says(GUARD_LATE, n, start) == Some(0)));
        // Then one in GUARD_EVERY, which says how many it stands for.
        assert_eq!(program.says(GUARD_LATE, 17, start), None);
        assert_eq!(program.says(GUARD_LATE, 18, start + GUARD_EVERY / 2), None);
        assert_eq!(program.says(GUARD_LATE, 19, start + GUARD_EVERY), Some(2));
        // Another kind has its own clock.
        assert_eq!(program.says(GUARD_AGAIN, 1, start), Some(0));
        assert!(program.summary().contains("program 00000001: 0 records"));
    }

    /// A program of the test's own under the clamp's root signature: every
    /// group adds one to word 0 of u0, and word 1 takes the largest group
    /// number in x plus one.
    const COUNTS_GROUPS: &str = r#"
RWStructuredBuffer<uint> words : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint was;
    InterlockedAdd(words[0], 1u, was);
    InterlockedMax(words[1], id.x + 1u, was);
}
"#;

    /// `LARP_INDIRECT_GUARD` on the card: an indirect dispatch runs the same
    /// groups from the guard's place as from the title's copy, on a host
    /// list submitted several times (the title writing the record between)
    /// and on a compute queue's list executed several times; a record that
    /// is no count at a preparation runs empty from the place.
    #[test]
    #[ignore = "requires D3D12: the card runs an indirect dispatch from the guard's place"]
    fn the_card_runs_the_same_groups_from_the_guards_place_as_from_the_titles_copy() {
        use crate::hostmem::Pool;
        use windows::core::Interface;
        const TAG: u32 = 0x7e57_0004;
        let host = crate::host::host().expect("a D3D12 host");
        let program = make_from(&host.device, COUNTS_GROUPS).expect("the counting program");
        let signature = crate::draw::host_signature(2, 12).expect("the dispatch signature");
        // Title memory's record, and the title's copy of it.
        let mut title = Box::new([0u32; 3]);
        let address = title.as_mut_ptr() as u64;
        let (copy, copy_data) = host.upload_buffer(Pool::Upload, 256).expect("the title's copy");
        let write = |given: [u32; 3]| {
            title_writes(address, given);
            // SAFETY: the copy's mapping holds 256 bytes.
            unsafe { copy_data.cast::<[u32; 3]>().write_unaligned(given) };
        };
        let (out, words) = host.shared_buffer(Pool::Bind, 256).expect("the program's output");
        let words = words.cast::<u32>();
        // What the program left of its last run: the groups run, the largest x plus one.
        let take = || {
            // SAFETY: the output's mapping holds 256 bytes; the run is over.
            unsafe {
                let got = [words.read_volatile(), words.add(1).read_volatile()];
                words.write_volatile(0);
                words.add(1).write_volatile(0);
                got
            }
        };
        let bind = |l: &ID3D12GraphicsCommandList| {
            // SAFETY: an open list; the program's root signature and pipeline, live buffers.
            unsafe {
                l.SetComputeRootSignature(&program.root);
                l.SetPipelineState(&program.pso);
                l.SetComputeRootShaderResourceView(1, copy.GetGPUVirtualAddress());
                l.SetComputeRootShaderResourceView(2, copy.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(3, out.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(4, out.GetGPUVirtualAddress());
            }
        };

        // 1. A host list on the graphics queue, as a title's dispatch is
        // recorded: its place is the list's own memory, filled by the list's
        // step at each submission.
        let through_list = |from_place: bool, runs: &[[u32; 3]]| -> Vec<[u32; 2]> {
            write(runs[0]);
            let list = host.new_list().unwrap();
            let (buffer, at) = if from_place {
                let (buffer, offset, _, place) = list.scratch_view(12).expect("the place");
                let buffer = buffer.to_owned();
                let record = guard_begin(TAG, address, (PCB, address, 12), runs[0], place as usize);
                {
                    let record = record.clone();
                    list.defer_host_read(address as *const u8, 12, move || guard_prepared(&record, false));
                }
                list.hold(Box::new(GuardLanding(record)));
                (buffer, offset)
            } else {
                (copy.clone(), 0)
            };
            list.noted(crate::emptylists::WORK);
            bind(&list.list);
            // SAFETY: an open list with the program's state set; the record's buffer lives until the list is released.
            unsafe { list.list.ExecuteIndirect(&signature, 1, &buffer, at, None, 0) };
            list.close();
            let got = runs
                .iter()
                .map(|&given| {
                    // What the title writes before each submission of the list.
                    write(given);
                    host.execute(&[&list]);
                    take()
                })
                .collect();
            list.release();
            got
        };
        let counts = [[5, 1, 1], [9, 1, 1], [1, 1, 1], [640, 1, 1]];
        let want: Vec<[u32; 2]> = counts.iter().map(|c| [c[0], c[0]]).collect();
        // The control: the title's copy, as without the guard.
        assert_eq!(through_list(false, &counts), want, "from the title's copy");
        assert_eq!(through_list(true, &counts), want, "from the place");
        // A record that is no count when the submission is prepared runs empty
        // from the place (from the title's copy it would take the card: not run).
        let emptied: Vec<[u32; 2]> = vec![[3, 3], [0, 0], [4, 4]];
        assert_eq!(through_list(true, &[[3, 1, 1], [0x3f80_0000, 1, 1], [4, 1, 1]]), emptied, "no count runs empty");

        // 2. A compute queue of the test's own: a list executed three times,
        // from the title's copy and from a place the same code fills.
        let (place, place_data) = host.upload_buffer(Pool::Upload, 256).expect("a place");
        // SAFETY: plain creation on the live device.
        let (queue, fence) = unsafe {
            let queue: ID3D12CommandQueue = host
                .device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() })
                .expect("a compute queue");
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence");
            (queue, fence)
        };
        let compute_list = |record: &ID3D12Resource| {
            // SAFETY: plain creation and recording on the live device.
            unsafe {
                let allocator: ID3D12CommandAllocator =
                    host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).expect("an allocator");
                let list: ID3D12GraphicsCommandList =
                    host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None).expect("a compute list");
                bind(&list);
                list.ExecuteIndirect(&signature, 1, record, 0, None, 0);
                list.Close().expect("closed");
                (allocator, list)
            }
        };
        let mut signalled = 0u64;
        let mut run = |list: &ID3D12GraphicsCommandList| {
            signalled += 1;
            // SAFETY: a closed list of the queue's kind; the fence is the test's.
            unsafe {
                queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
                queue.Signal(&fence, signalled).expect("signalled");
                while fence.GetCompletedValue() < signalled {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        };
        let record = guard_begin(TAG, address, (PCB, address, 12), [6, 1, 1], place_data as usize);
        for (from_place, (_allocator, list)) in [(false, compute_list(&copy)), (true, compute_list(&place))] {
            let mut got: Vec<[u32; 2]> = Vec::new();
            for given in [[6u32, 1, 1], [6, 1, 1], [12, 1, 1]] {
                write(given);
                if from_place {
                    guard_prepared(&record, false);
                }
                run(&list);
                got.push(take());
            }
            assert_eq!(got, vec![[6u32, 6], [6, 6], [12, 12]], "a compute list executed three times, from the place: {from_place}");
        }
        drop((GuardLanding(record), title));
    }
}
