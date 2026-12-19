//! Larp-perf ASYNC-WIDEN: the title's graphics-queue dispatches beside its draws.
//!
//! `LARP_ASYNC_WIDEN=1` (off unless asked; needs `LARP_ASYNC_COMPUTE=1`): dispatches of a title
//! **graphics** list that no draw recorded beside them waits for are recorded into a compute list
//! of their own (a **side** list) and run on the host's compute queue while the graphics queue runs
//! the draws recorded after them. The title keeps them on its graphics queue; on the host a
//! dispatch between draws costs the graphics queue its whole time, plus the switch between the
//! graphics and the compute work on one queue.
//!
//! What orders a dispatch for the work after it is the title's own barriers (`crate::barriers`, the
//! module header and Loom's "Links between calls"): a later call waits for a dispatch only where
//! its SyncBefore names the compute stage (compute shading, non-pixel shading, all shading, all),
//! and nothing waits for it before such a call; the list's end, a value write a queue may wait for,
//! a value wait, the layer's work in the middle of the list and the title's legacy barriers (whose
//! states name no stages) count as such calls too. So (the rule kept, never an access set guessed):
//!
//! - **Fork.** The first dispatch moved cuts the title list's host list (`crate::list`, as a cut
//!   at a wait does, without the wait): the side list takes the dispatch and stands in the list's
//!   parts right after the part before the cut. At its submission the graphics queue signals a fence
//!   of ours behind that part, and a compute queue of ours (made for the side lists alone, so the
//!   title's own compute queue never stands behind a fork) waits for it before the side list runs: the
//!   side's dispatches start once everything recorded before them has run (more than the title
//!   asks: work of the part before that its barriers did not order for them waits too).
//! - **Beside.** The title's calls after it record into a new host list of the graphics queue; the
//!   lists recorded so are noted ([`concurrent`]) and run beside the side list. Later dispatches go
//!   on into the side list while no barrier since its fork ordered graphics work for them
//!   (a SyncBefore naming a graphics stage with a SyncAfter naming compute, with graphics work
//!   recorded beside): such a dispatch opens a new side list at a new fork, behind the first on the
//!   compute queue.
//! - **Barriers while a side is open** ([`classify`], on the title's call as it is, before any
//!   narrowing): one whose entries' SyncBefore names no compute stage stays on the graphics list
//!   alone; if one of them orders graphics work for later compute (`Act::Main { feeds }`) and
//!   work was recorded beside the side since its fork, or changes a texture's layout for later
//!   compute (`moves`), the next dispatch to move opens a new side behind it. One whose entries order compute for compute only (SyncAfter compute shading or none,
//!   global and buffer entries) goes to both lists: on the side it orders the side's dispatches, on
//!   the graphics list the graphics list's own; a dispatch left on the graphics list after it would
//!   need the side's, so it joins first, and a dispatch to move after it that would need a dispatch
//!   left on the graphics list before it (or graphics work, for a SyncBefore naming more than compute)
//!   opens a new side. With `LARP_ASYNC_WIDEN_TEX=1` a call of texture entries
//!   alone, each compute for compute in layouts a compute queue takes, goes to the side alone.
//!   Anything else (a SyncAfter naming a graphics stage, a split barrier, an unread group) joins.
//! - **Join.** The graphics list is cut again before the call that joins; the host list after the
//!   cut is not noted. At submission ([`send`]) the graphics queue waits for the side's fence before
//!   the first list that is not noted (that list, a prelude of the layer's, a list of another
//!   submission) and at the end of every `ExecuteCommandLists` call: nothing of the graphics queue
//!   after the join point, no signal of its fence and no landing of its flight, comes before the
//!   side's dispatches have run.
//!
//! The side list is a host list of the title list like its other parts (`crate::host::HostList`,
//! a compute list): its fills, card copies, kept objects, writes to land and its prelude are those
//! of any part, and its prelude (a compute list) runs on the compute queue in front of it. Its
//! timestamps for `LARP_CARD_TIMES` land as the compute queue's (`crate::cardzones::landed`).
//!
//! Which dispatches start a side ([`starts`]): a direct dispatch of a compute pipeline with no work
//! of the layer's in the dispatch (no native-check reads, pixel reads, opacity bake, reflection
//! weights, title memory by address, structures; `crate::draw::State::widen_class`), at least
//! `LARP_ASYNC_WIDEN_MIN_GROUPS` groups (default 128), its program in `LARP_ASYNC_WIDEN_FOR`
//! (hash prefixes joined by `+`, any group count) if set and not in `LARP_ASYNC_WIDEN_EXCEPT`.
//! Once a side is open every such dispatch goes into it whatever its size (a chain of small ones
//! between compute barriers costs the graphics queue nothing then). With `LARP_ASYNC_WIDEN_LEARN`
//! (on unless `=0`) a program whose sides had no graphics work beside them three times in four
//! (after 12) starts no more sides: those only cost the fork and the join.
//!
//! `LARP_ASYNC_WIDEN_PRELUDES` (on unless `=0`): the preludes of noted lists (the fills of the
//! list's own scratch from host copies, done on the card, for that list's draws) run beside the
//! side too: what they read the noted list's draws read, which no dispatch of the side wrote for
//! them (that would have taken a barrier, a join). With `=0` the graphics queue joins before such a
//! prelude, and the list after it runs behind the side.
//!
//! `LARP_DISPATCH_GROUP=1` (off unless asked; [`grouping`], `crate::list`): in a stretch of a title
//! graphics list between two calls that are neither draws nor dispatches (a barrier, a copy, a
//! clear, a query, a value write or wait, the layer's work, the close), no draw waits for a
//! dispatch nor a dispatch for a draw. At the first dispatch after a draw in such a stretch the host
//! list is cut, as at a wait without one, and a **group** list (a graphics host list of the title
//! list's, a part between the two) takes that dispatch and every later direct dispatch of the
//! stretch, while the draws go on in the part after it: the card switches between draws and
//! dispatches twice in the stretch, not at every dispatch. The group list is closed at the
//! stretch's end; the calls after that are recorded after the stretch's draws, behind the group
//! list in the queue. The draw state's host side (pipeline, root signatures, heaps, root
//! arguments sent) is kept per host list across the two (`crate::draw::State::widen_swap`).
//!
//! ## `LARP_ASYNC_WIDEN=2`
//!
//! `=1` measured (pc5-rv49w): 31 side lists a frame with 1.1 dispatches and 1.3 graphics calls
//! beside each, 28 of 31 runs ended by a barrier: the fork and the join cost, nothing overlapped.
//! `=2` keeps every rule of `=1` and adds four (`=1` unchanged):
//!
//! - **The side's resources.** Each dispatch moved names what it reads and writes
//!   (`crate::draw::State::widen_keys`: root views, table views, as `crate::framegraph::key_of`
//!   names resources; complete only when `crate::pipeline::views_named` says every view the
//!   program reaches is named at the bind, made on a worker thread). A barrier call is read entry
//!   by entry ([`classify2`]): an entry whose resource the side does not touch orders only the
//!   graphics list's own work and stays there (**carried**: the side runs on across it); an entry
//!   on a resource of the side's that orders compute for compute goes to the side (a buffer's to
//!   both lists, a texture's to the side alone in layouts a compute queue takes); a global entry
//!   for compute only goes to both. The call is split ([`pick`]) when its entries go different
//!   ways. Only an entry that makes later graphics work wait for the side's resource (the **first
//!   real consumer**), a global entry naming a graphics stage after compute, a layout change or
//!   aliasing of the side's resource, or a call not read, joins: the join's wait stands right
//!   before that call, as late as the title's own order allows. A side whose dispatches' views
//!   were not all seen touches every resource (the rules of `=1`). The title's legacy barriers
//!   (transitions and unordered-access barriers of one resource, not split) are carried the same
//!   way when the side does not touch their resource.
//! - **Batches.** A later dispatch goes into the open side unless it touches a resource a barrier
//!   since the side's fork ordered graphics work (beside the side) for (`Run::fed`); only then
//!   does it open a new side behind that work. A dispatch left on the graphics list after a
//!   compute barrier went to the side joins only if it touches the side's resources.
//! - **The bar.** Each side takes four timestamps of its own (a query heap of ours, not
//!   `LARP_CARD_TIMES`): its start and end on the compute queue, and the start and end of the
//!   graphics work beside it. When the frame line is printed the landed ones are read: the
//!   overlap a side had is the shorter of the two. Per program that opens sides, the overlap is
//!   averaged (a quarter for each new one); after four measured sides a program whose average is
//!   below `LARP_ASYNC_WIDEN_MIN_US` (default 50 microseconds) opens no side, but one in 64 of its
//!   dispatches still does, to measure again. A side with no graphics call beside it is a
//!   measure of 0 at once. A program with 16 sides tried and no measure landed counts as below.
//! - **The line.** A second line per frame: graphics calls beside per side list, dispatches per
//!   side list, the barrier entries carried and the calls split, the joins by their reason, the
//!   legacy barriers carried, the side's views not all seen, the sides measured with their mean
//!   side, beside and overlap times, and the dispatches the bar held back.
//!
//! `LARP_ASYNC_WIDEN_TEX=0` keeps `=2` from giving a texture entry to the side alone (then it
//! joins); with `=2` it is on unless `=0`.
//!
//! All runtime-only (`crate::pipeline::manifest`): no shader or pipeline changes; no rekey.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC, D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
    D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12CommandList, ID3D12CommandQueue, ID3D12Fence, ID3D12GraphicsCommandList,
    ID3D12QueryHeap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

use crate::barriers::{
    LAYOUT_COMMON, LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE, LAYOUT_GENERIC_READ, LAYOUT_SHADER_RESOURCE,
    LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, SYNC_ALL, SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, SYNC_NON_PIXEL_SHADING,
};

/// `D3D12_BARRIER_SYNC_SPLIT`.
const SYNC_SPLIT: u32 = 0x8000_0000;

/// The switches, read once.
struct Switches {
    on: bool,
    min_groups: u64,
    for_list: Vec<String>,
    except: Vec<String>,
    preludes: bool,
    tex: bool,
    learn: bool,
    /// `LARP_ASYNC_WIDEN=2` (module header).
    two: bool,
    /// `LARP_ASYNC_WIDEN_MIN_US` (default 50): the overlap a program's sides must have had.
    min_us: f64,
}

fn hashes(name: &str) -> Vec<String> {
    std::env::var(name)
        .ok()
        .map(|v| {
            v.split(['+', ',', ' '])
                .map(|h| h.trim().to_ascii_lowercase())
                .filter(|h| !h.is_empty() && h.chars().all(|c| c.is_ascii_hexdigit()))
                .collect()
        })
        .unwrap_or_default()
}

fn switches() -> &'static Switches {
    static S: OnceLock<Switches> = OnceLock::new();
    S.get_or_init(|| {
        // (`=2` is read here: the switch reader takes it for an unknown word)
        let two = std::env::var("LARP_ASYNC_WIDEN").is_ok_and(|v| larp_core::switch::unquoted(&v).trim() == "2");
        let asked = two || larp_core::switch::on("LARP_ASYNC_WIDEN");
        let compute = crate::queues::async_compute();
        let s = Switches {
            on: asked && compute,
            min_groups: std::env::var("LARP_ASYNC_WIDEN_MIN_GROUPS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(128),
            for_list: hashes("LARP_ASYNC_WIDEN_FOR"),
            except: hashes("LARP_ASYNC_WIDEN_EXCEPT"),
            preludes: std::env::var("LARP_ASYNC_WIDEN_PRELUDES").map_or(true, |v| v.trim() != "0"),
            tex: if two {
                std::env::var("LARP_ASYNC_WIDEN_TEX").map_or(true, |v| larp_core::switch::unquoted(&v).trim() != "0")
            } else {
                larp_core::switch::on("LARP_ASYNC_WIDEN_TEX")
            },
            learn: std::env::var("LARP_ASYNC_WIDEN_LEARN").map_or(true, |v| v.trim() != "0"),
            two,
            min_us: std::env::var("LARP_ASYNC_WIDEN_MIN_US")
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(50.0),
        };
        if asked && !compute {
            tracing::warn!(
                "async widen: LARP_ASYNC_WIDEN=1 does nothing without a compute queue of the host's (LARP_ASYNC_COMPUTE=1, \
                 not LARP_ONE_QUEUE=1)"
            );
        }
        if s.on {
            tracing::info!(
                min_groups = s.min_groups,
                only = ?s.for_list,
                except = ?s.except,
                preludes = s.preludes,
                tex = s.tex,
                learn = s.learn,
                "async widen: ON (LARP_ASYNC_WIDEN=1): the title's graphics-queue dispatches that no draw recorded beside them \
                 waits for run on the compute queue beside those draws (side lists, fork and join fences); host-only, \
                 runtime-only: no cache rekey"
            );
            if s.two {
                tracing::info!(
                    min_us = s.min_us,
                    tex = s.tex,
                    "async widen: LARP_ASYNC_WIDEN=2: barriers on resources the side does not touch are carried (the side runs on), \
                     calls split by entry, the join at the first real consumer, dispatches batched into the open side, and a \
                     program opens sides only while their measured overlap with graphics work (timestamps of ours) is at least \
                     LARP_ASYNC_WIDEN_MIN_US"
                );
            }
        }
        s
    })
}

/// `LARP_ASYNC_WIDEN=2` (module header), with the switch on.
pub(crate) fn two() -> bool {
    let s = switches();
    s.on && s.two
}

/// The fork and join fences, and the compute queue the side lists run on ([`send`]).
struct Fences {
    fork: ID3D12Fence,
    join: ID3D12Fence,
    queue: ID3D12CommandQueue,
}
// SAFETY: D3D12 fences are free-threaded.
unsafe impl Send for Fences {}
// SAFETY: as above.
unsafe impl Sync for Fences {}

fn fences() -> Option<&'static Fences> {
    static F: OnceLock<Option<Fences>> = OnceLock::new();
    F.get_or_init(|| {
        let device = &crate::host::host()?.device;
        // SAFETY: plain fences on our device.
        let make = || unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) };
        // SAFETY: a plain compute queue on our device.
        let queue = unsafe {
            device.CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })
        };
        match (make(), make(), queue) {
            (Ok(fork), Ok(join), Ok(queue)) => Some(Fences { fork, join, queue }),
            (Err(e), ..) | (_, Err(e), _) | (.., Err(e)) => {
                tracing::warn!(error = %e, "async widen: no fences or queue for the side lists; LARP_ASYNC_WIDEN stays off");
                None
            }
        }
    })
    .as_ref()
}

/// `LARP_ASYNC_WIDEN=1` with a compute queue of the host's, its fences made, and no frame-graph
/// record (which models the lists in their order on one queue).
pub(crate) fn on() -> bool {
    switches().on && !crate::framegraph::armed() && fences().is_some()
}

/// The sends look for side lists ([`send`]): once a side was recorded.
pub(crate) fn sending() -> bool {
    SIDES_MADE.load(Relaxed)
}
static SIDES_MADE: AtomicBool = AtomicBool::new(false);

/// Whether either switch was asked (`crate::list` runs its hooks then: a side or group list
/// opened before the frame-graph record armed is still closed and joined).
pub(crate) fn asked() -> bool {
    switches().on || grouping_asked()
}

/// `LARP_DISPATCH_GROUP=1`, and no frame-graph record.
pub(crate) fn grouping() -> bool {
    grouping_asked() && !crate::framegraph::armed()
}

fn grouping_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_DISPATCH_GROUP");
        if on {
            tracing::info!(
                "dispatch group: ON (LARP_DISPATCH_GROUP=1): a graphics list's dispatches are held past the draws after them \
                 and recorded together at the next barrier, copy, clear, query, value write or wait, layer work or close \
                 (one switch between draws and dispatches per stretch); host-only, runtime-only: no cache rekey"
            );
        }
        on
    })
}

/// What a title barrier call does to an open side ([`classify`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Act {
    /// The graphics list alone takes it; `feeds`: an entry orders work before it (of the graphics
    /// list's) for later compute work; `moves`: an entry changes a texture's layout for later
    /// compute work (the change itself is work of the graphics list's, after the fork).
    Main { feeds: bool, moves: bool },
    /// Both lists take it (a dispatch left on the graphics list after it joins first); `graphics`:
    /// it also orders graphics work before it for later compute work.
    Both { graphics: bool },
    /// The side alone takes it (`LARP_ASYNC_WIDEN_TEX`).
    Side,
    /// The side joins before it.
    Join,
}

/// Whether sync `s` names the compute stage.
fn names_compute(s: u32) -> bool {
    s & (SYNC_ALL | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING | SYNC_COMPUTE_SHADING) != 0
}

/// Whether sync `s` names a stage other than compute shading (all and all shading do).
fn names_other(s: u32) -> bool {
    s & !SYNC_COMPUTE_SHADING != 0
}

/// A texture layout a compute queue's list takes.
fn compute_layout(l: u32, before: bool) -> bool {
    matches!(l, LAYOUT_COMMON | LAYOUT_GENERIC_READ | LAYOUT_UNORDERED_ACCESS | LAYOUT_SHADER_RESOURCE | LAYOUT_COPY_SOURCE | LAYOUT_COPY_DEST)
        || (before && l == LAYOUT_UNDEFINED)
}

/// One title barrier call's group, as the title passes it (`crate::list` `barrier_groups`).
#[repr(C)]
struct BarrierGroup {
    kind: u32,
    count: u32,
    records: *const u8,
}

/// What the title's enhanced barrier call `(count, groups)` does to an open side: by its entries'
/// syncs as the title gave them. `tex_ok(resource)`: the texture may go to the side alone
/// (`LARP_ASYNC_WIDEN_TEX`: not a depth texture).
pub(crate) fn classify(count: u32, groups: *const u8, tex_ok: impl Fn(usize) -> bool) -> Act {
    if count == 0 {
        return Act::Main { feeds: false, moves: false };
    }
    if groups.is_null() {
        return Act::Join;
    }
    // SAFETY: the title passes `count` groups (carried whole by `crate::list::thin`).
    let gs = unsafe { std::slice::from_raw_parts(groups.cast::<BarrierGroup>(), count as usize) };
    let (mut waits, mut buffers, mut textures, mut graphics, mut feeds, mut moves) = (false, false, false, false, false, false);
    let mut side_only = switches().tex;
    let mut all_compute = true;
    for g in gs {
        let size = match g.kind {
            0 => 16,
            1 => 64,
            2 => 40,
            _ => return Act::Join,
        };
        if g.count == 0 {
            continue;
        }
        if g.records.is_null() {
            return Act::Join;
        }
        for k in 0..g.count as usize {
            // SAFETY: the group's `count` records of `size` bytes, each beginning with its syncs.
            let r = unsafe { std::slice::from_raw_parts(g.records.add(k * size).cast::<u32>(), size / 4) };
            let (before, after) = (r[0], r[1]);
            if (before | after) & SYNC_SPLIT != 0 {
                return Act::Join;
            }
            if !names_compute(before) {
                // Waits for nothing of the side's; orders the graphics list's work for compute.
                feeds |= before != 0 && names_compute(after);
                all_compute = false;
                if g.kind == 1 {
                    side_only = false;
                    moves |= names_compute(after) && r[4] != r[5];
                }
                continue;
            }
            if names_other(after) {
                return Act::Join;
            }
            waits = true;
            graphics |= names_other(before);
            match g.kind {
                1 => {
                    textures = true;
                    // SAFETY: a texture record: the resource at byte 24.
                    let resource = unsafe { g.records.add(k * size + 24).cast::<usize>().read_unaligned() };
                    side_only &= !names_other(before) && compute_layout(r[4], true) && compute_layout(r[5], false) && tex_ok(resource);
                }
                _ => {
                    buffers = true;
                    side_only = false;
                }
            }
        }
    }
    if !waits {
        return Act::Main { feeds, moves };
    }
    if textures {
        return if side_only && all_compute && !buffers { Act::Side } else { Act::Join };
    }
    Act::Both { graphics }
}

/// `D3D12_TEXTURE_BARRIER_FLAG_DISCARD`.
const TEXTURE_DISCARD: u32 = 1;

/// Why `=2` joined at a barrier call ([`classify2`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Why {
    /// A global entry orders compute work for a graphics stage (it may be the side's).
    Global = 0,
    /// An entry makes later graphics work wait for a resource the side touches.
    Consumer = 1,
    /// As `Consumer`, with the side's views not all seen (it touches every resource).
    Unseen = 2,
    /// A layout change of a resource the side touches that the side cannot take.
    Layout = 3,
    /// Aliasing (a texture's discard or undefined layout) over what the side touches.
    Alias = 4,
    /// A call or group not read, a split barrier.
    Unread = 5,
    /// A legacy barrier call ([`legacy_carried`]) that could not be carried.
    Legacy = 6,
}

const WHYS: usize = 7;

/// What `=2` does with a title barrier call while a side is open ([`classify2`]).
#[derive(Debug, Default)]
pub(crate) struct Plan {
    /// The side joins before the call.
    pub(crate) join: Option<Why>,
    /// The call's entries, `(group, record)`, for the side list and for the graphics list.
    pub(crate) side: Vec<(u32, u32)>,
    pub(crate) main: Vec<(u32, u32)>,
    /// Entries in the call.
    pub(crate) total: u32,
    /// Entries waiting for compute work left to the graphics list alone: the side's resources
    /// untouched (where `=1` joined or sent them to both).
    pub(crate) carried: u32,
}

fn record_size(kind: u32) -> Option<usize> {
    match kind {
        0 => Some(16),
        1 => Some(64),
        2 => Some(40),
        _ => None,
    }
}

/// The resource of a title barrier record of group kind `kind` (1 texture, 2 buffer), as
/// `crate::framegraph::key_of` names it (a buffer entry by its whole buffer).
pub(crate) fn entry_key(kind: u32, record: *const u8) -> Key {
    let at = match kind {
        1 => 24,
        2 => 16,
        _ => return (0, 0),
    };
    // SAFETY: a record of the title's call of that kind, its resource at that offset.
    let resource = unsafe { record.add(at).cast::<usize>().read_unaligned() };
    crate::framegraph::key_of(resource as crate::object::This)
}

/// `=2`: the title's enhanced barrier call `(count, groups)` while a side of `run` is open, entry
/// by entry (module header); `key_of(kind, record)` names an entry's resource ([`entry_key`]).
/// Updates what `run` needs for later dispatches (fed resources, `ordered`, `graphics_first`).
pub(crate) fn classify2(count: u32, groups: *const u8, run: &mut Run, key_of: impl Fn(u32, *const u8) -> Key) -> Plan {
    let mut plan = Plan::default();
    let join = |mut plan: Plan, why: Why| {
        plan.join = Some(why);
        plan
    };
    if count == 0 {
        return plan;
    }
    if groups.is_null() {
        return join(plan, Why::Unread);
    }
    // SAFETY: the title passes `count` groups (carried whole by `crate::list::thin`).
    let gs = unsafe { std::slice::from_raw_parts(groups.cast::<BarrierGroup>(), count as usize) };
    let (mut ordered, mut graphics, mut side_texture) = (false, false, false);
    let ptr_keys = run.keys.iter().any(|k| k.1 == 0);
    for (gi, g) in gs.iter().enumerate() {
        let Some(size) = record_size(g.kind) else { return join(plan, Why::Unread) };
        if g.count == 0 {
            continue;
        }
        if g.records.is_null() {
            return join(plan, Why::Unread);
        }
        for k in 0..g.count as usize {
            plan.total += 1;
            let at = (gi as u32, k as u32);
            // SAFETY: the group's `count` records of `size` bytes, each beginning with its syncs.
            let record = unsafe { g.records.add(k * size) };
            // SAFETY: as above.
            let r = unsafe { std::slice::from_raw_parts(record.cast::<u32>(), size / 4) };
            let (before, after) = (r[0], r[1]);
            if (before | after) & SYNC_SPLIT != 0 {
                return join(plan, Why::Unread);
            }
            let key = (g.kind != 0).then(|| key_of(g.kind, record));
            let layout_change = g.kind == 1 && r[4] != r[5];
            let discard = g.kind == 1 && (r[4] == LAYOUT_UNDEFINED || r[14] & TEXTURE_DISCARD != 0);
            let touch = key.is_some_and(|k| run.touches(k));
            if !names_compute(before) {
                // Waits for nothing of the side's: the graphics list's.
                if touch && (layout_change || discard) {
                    return join(plan, Why::Layout);
                }
                if names_compute(after) && (layout_change || (before != 0 && run.beside_now > 0)) {
                    match key {
                        Some(k) => run.feed(k),
                        None => run.fed_all = true,
                    }
                }
                plan.main.push(at);
                continue;
            }
            let Some(k) = key else {
                // A global entry for compute work: maybe the side's.
                if names_other(after) {
                    return join(plan, Why::Global);
                }
                ordered = true;
                graphics |= names_other(before);
                plan.side.push(at);
                plan.main.push(at);
                continue;
            };
            if discard && (touch || ptr_keys) {
                return join(plan, Why::Alias);
            }
            if !touch {
                // The graphics list's own compute work: carried.
                if names_compute(after) && (layout_change || run.beside_now > 0) {
                    run.feed(k);
                }
                plan.main.push(at);
                plan.carried += 1;
                continue;
            }
            if names_other(after) {
                return join(plan, if run.keys_unseen { Why::Unseen } else { Why::Consumer });
            }
            // Compute for compute on a resource of the side's.
            ordered = true;
            graphics |= names_other(before);
            if g.kind == 1 {
                if !switches().tex || names_other(before) || !compute_layout(r[4], true) || !compute_layout(r[5], false) {
                    return join(plan, Why::Layout);
                }
                side_texture = true;
                plan.side.push(at);
            } else {
                plan.side.push(at);
                plan.main.push(at);
            }
        }
    }
    if side_texture && run.beside_compute_now > 0 {
        // (a dispatch left on the graphics list beside the side may use the texture)
        return join(plan, Why::Layout);
    }
    if ordered {
        run.ordered = true;
        run.graphics_first |= if graphics { run.beside_now > 0 } else { run.beside_compute_now > 0 };
    }
    plan
}

/// Entries of a title barrier call picked out ([`pick`]), as groups the title's call passes.
pub(crate) struct Picked {
    groups: Vec<BarrierGroup>,
    _records: Vec<Vec<u64>>,
}

impl Picked {
    pub(crate) fn count(&self) -> u32 {
        self.groups.len() as u32
    }

    pub(crate) fn groups(&self) -> *const u8 {
        self.groups.as_ptr().cast()
    }
}

/// The entries `at` ([`Plan`]) of the title's call `(count, groups)`, in their order, as groups
/// of their kinds (records copied; empty groups left out).
pub(crate) fn pick(count: u32, groups: *const u8, at: &[(u32, u32)]) -> Picked {
    let mut records: Vec<Vec<u64>> = Vec::new();
    let mut kinds: Vec<(u32, u32)> = Vec::new();
    if !groups.is_null() {
        // SAFETY: the title passes `count` groups ([`classify2`] read them all).
        let gs = unsafe { std::slice::from_raw_parts(groups.cast::<BarrierGroup>(), count as usize) };
        for (gi, g) in gs.iter().enumerate() {
            let Some(size) = record_size(g.kind) else { continue };
            let mut words: Vec<u64> = Vec::new();
            let mut n = 0u32;
            for &(_, k) in at.iter().filter(|e| e.0 as usize == gi && e.1 < g.count) {
                let from = words.len();
                words.resize(from + size / 8, 0);
                // SAFETY: record `k` of the group, `size` bytes (a multiple of 8), into our words.
                unsafe {
                    std::ptr::copy_nonoverlapping(g.records.add(k as usize * size), words.as_mut_ptr().add(from).cast::<u8>(), size);
                }
                n += 1;
            }
            if n > 0 {
                records.push(words);
                kinds.push((g.kind, n));
            }
        }
    }
    let groups = records
        .iter()
        .zip(&kinds)
        .map(|(words, &(kind, count))| BarrierGroup { kind, count, records: words.as_ptr().cast() })
        .collect();
    Picked { groups, _records: records }
}

/// `=2`: whether a legacy barrier call's entries `(kind, flags, resource)` may be carried past
/// the open side of `run`: each a transition (0) or unordered-access barrier (2) of one resource
/// (not null, not split), none touching the side's resources. Every such resource is fed
/// (legacy states name no stages: a later dispatch touching it opens a new side).
pub(crate) fn legacy_carried(run: &mut Run, entries: impl Iterator<Item = (u32, u32, usize)> + Clone) -> bool {
    let ok = entries.clone().all(|(kind, flags, resource)| {
        (kind == 0 || kind == 2) && flags == 0 && resource != 0 && !run.touches(crate::framegraph::key_of(resource as crate::object::This))
    });
    if ok {
        for (_, _, resource) in entries {
            run.feed(crate::framegraph::key_of(resource as crate::object::This));
        }
    }
    ok
}

/// A title graphics list's side, while it records (`crate::list`).
#[derive(Default)]
pub(crate) struct Run {
    /// A side is open: forked and not joined.
    pub(crate) open: bool,
    /// Where the side being recorded stands in the list's parts.
    pub(crate) side_at: usize,
    /// A barrier since the side's fork ordered graphics work recorded beside it before later
    /// compute: the next dispatch to move opens a new side.
    pub(crate) graphics_first: bool,
    /// A compute-for-compute barrier went to the side since its fork: a dispatch left on the
    /// graphics list joins first.
    pub(crate) ordered: bool,
    /// Work recorded on the graphics list since the side's fork (all sides of the run, and the
    /// last side's; of that, compute work: dispatches left there, indirect executions).
    pub(crate) beside: u32,
    pub(crate) beside_now: u32,
    pub(crate) beside_compute_now: u32,
    pub(crate) dispatches: u32,
    pub(crate) sides: u32,
    /// The program that started the run ([`key`]).
    pub(crate) starter: u64,
    /// `=2`: what the dispatches moved in all sides of the run read and write
    /// (`crate::draw::State::widen_keys`), and whether one of them was not all seen (then the
    /// run touches every resource).
    pub(crate) keys: Vec<Key>,
    pub(crate) keys_unseen: bool,
    /// `=2`: resources a barrier since the last fork ordered graphics-list work (recorded beside
    /// the side) for later compute work, or every resource: a dispatch that touches one opens a
    /// new side behind that work.
    pub(crate) fed: Vec<Key>,
    pub(crate) fed_all: bool,
    /// `=2`: the open side's timestamps ([`stamp_side_start`]) and the program that opened it.
    pub(crate) slot: Option<u64>,
    pub(crate) side_key: u64,
}

/// A resource as `crate::framegraph::key_of` names it: a title memory range `(start, end)`, or
/// `(resource, 0)` for one with no memory of its own known.
pub(crate) type Key = (u64, u64);

/// Whether two keys name overlapping memory or the same resource.
pub(crate) fn meets(a: Key, b: Key) -> bool {
    match (a.1 == 0, b.1 == 0) {
        (true, true) => a.0 == b.0,
        (false, false) => a.0 < b.1 && b.0 < a.1,
        _ => false,
    }
}

/// Keys a run keeps; past them it counts as touching everything.
const KEYS_MAX: usize = 512;

impl Run {
    pub(crate) fn clear(&mut self) {
        *self = Run::default();
    }

    /// `=2`: whether the run's sides touch `k` (every resource when their views were not all seen).
    pub(crate) fn touches(&self, k: Key) -> bool {
        self.keys_unseen || self.keys.iter().any(|&s| meets(s, k))
    }

    /// `=2`: whether the run's sides touch any of `keys` (all of a dispatch's if `complete`).
    pub(crate) fn touches_any(&self, keys: &[Key], complete: bool) -> bool {
        !complete || keys.iter().any(|&k| self.touches(k))
    }

    /// `=2`: a dispatch moved into the side reads and writes `keys` (all it touches if `complete`).
    pub(crate) fn add_keys(&mut self, keys: &[Key], complete: bool) {
        self.keys_unseen |= !complete;
        for &k in keys {
            if !self.keys.contains(&k) {
                self.keys.push(k);
            }
        }
        if self.keys.len() > KEYS_MAX {
            self.keys_unseen = true;
            self.keys.clear();
        }
    }

    /// `=2`: whether a dispatch touching `keys` needs graphics work ordered for it since the fork.
    pub(crate) fn fed_hit(&self, keys: &[Key], complete: bool) -> bool {
        self.fed_all || (!self.fed.is_empty() && (!complete || keys.iter().any(|&k| self.fed.iter().any(|&f| meets(f, k)))))
    }

    fn feed(&mut self, k: Key) {
        if self.fed.len() >= KEYS_MAX {
            self.fed_all = true;
        } else if !self.fed.contains(&k) {
            self.fed.push(k);
        }
    }

    /// Work recorded on the graphics list beside the open side; `compute`: a dispatch or an
    /// indirect execution.
    pub(crate) fn beside(&mut self, compute: bool) {
        if self.open {
            self.beside += 1;
            self.beside_now += 1;
            self.beside_compute_now += u32::from(compute);
        }
    }

    /// The side was forked (again): nothing beside it yet.
    pub(crate) fn forked(&mut self) {
        self.open = true;
        self.graphics_first = false;
        self.beside_now = 0;
        self.beside_compute_now = 0;
        self.sides += 1;
        // (the new side's fork orders every graphics work recorded so far)
        self.fed.clear();
        self.fed_all = false;
    }

    /// A barrier call that stays on the graphics list or goes to both ([`classify`]) while open:
    /// whether the next dispatch to move needs a new side behind the work beside the last.
    pub(crate) fn barrier(&mut self, act: Act) {
        match act {
            Act::Main { feeds, moves } => self.graphics_first |= moves || (feeds && self.beside_now > 0),
            Act::Both { graphics } => {
                self.ordered = true;
                self.graphics_first |= if graphics { self.beside_now > 0 } else { self.beside_compute_now > 0 };
            }
            Act::Side => self.ordered = true,
            Act::Join => {}
        }
    }
}

/// `LARP_DISPATCH_GROUP`: a title graphics list's group list, while it records (`crate::list`).
#[derive(Default)]
pub(crate) struct Group {
    /// A group list is open, at `at` in the list's parts.
    pub(crate) open: bool,
    pub(crate) at: usize,
    /// Draws recorded since the stretch began.
    pub(crate) draws: u32,
    /// Dispatches in the open group list, and draws recorded after its first.
    pub(crate) held: u32,
    pub(crate) past: u64,
}

impl Group {
    pub(crate) fn clear(&mut self) {
        *self = Group::default();
    }
}

/// The address the submission's lists name host list `list` by (an `ID3D12CommandList`), as
/// [`concurrent`] and [`send`] know it.
pub(crate) fn raw_of(list: &ID3D12GraphicsCommandList) -> usize {
    list.cast::<ID3D12CommandList>().map_or(list.as_raw() as usize, |l| l.as_raw() as usize)
}

/// A program's key: the first 16 hex digits of its hash.
pub(crate) fn key(hash: &str) -> u64 {
    let h = hash.get(..16).unwrap_or(hash);
    u64::from_str_radix(h, 16).unwrap_or(0)
}

/// Per program that started sides: runs, runs with nothing beside them, retired.
static LEARNED: Mutex<Option<HashMap<u64, (u32, u32, bool)>>> = Mutex::new(None);

fn listed(list: &[String], hash: &str) -> bool {
    list.iter().any(|h| hash.starts_with(h.as_str()))
}

/// Whether a dispatch of the program `hash` with `groups` groups starts a side.
pub(crate) fn starts(hash: &str, groups: u64) -> bool {
    let s = switches();
    if listed(&s.except, hash) {
        return false;
    }
    let only = !s.for_list.is_empty();
    if only && !listed(&s.for_list, hash) {
        return false;
    }
    if !only && groups < s.min_groups {
        return false;
    }
    if s.two && !only && stamps().is_some() {
        return measured_enough(key(hash), s.min_us);
    }
    if s.learn && !only {
        let learned = LEARNED.lock().unwrap_or_else(|e| e.into_inner());
        if learned.as_ref().and_then(|m| m.get(&key(hash))).is_some_and(|e| e.2) {
            return false;
        }
    }
    true
}

/// `=2`: per program that opens sides, what its sides' timestamps said ([`learn_landed`]).
#[derive(Default)]
struct Measured {
    /// Sides opened with a slot, and sides measured.
    tried: u32,
    measured: u32,
    /// The overlap averaged (a quarter for each new one), microseconds.
    overlap_us: f64,
    /// Dispatches the bar held back since the last that went to measure again.
    held: u32,
}

static MEASURED: Mutex<Option<HashMap<u64, Measured>>> = Mutex::new(None);

/// Measured sides a program needs before the bar holds it back; tries with nothing landed.
const MEASURE_FIRST: u32 = 4;
const TRIES_UNMEASURED: u32 = 16;
/// One in this many held-back dispatches still opens a side, to measure again.
const MEASURE_AGAIN: u32 = 64;

/// `=2`: whether a dispatch of program `key` that may start a side does (the bar, module header).
fn measured_enough(key: u64, min_us: f64) -> bool {
    let mut m = MEASURED.lock().unwrap_or_else(|e| e.into_inner());
    let e = m.get_or_insert_with(HashMap::new).entry(key).or_default();
    let low = if e.measured >= MEASURE_FIRST {
        e.overlap_us < min_us
    } else {
        e.tried >= TRIES_UNMEASURED
    };
    if !low {
        return true;
    }
    e.held += 1;
    if e.held >= MEASURE_AGAIN {
        e.held = 0;
        AGAIN.fetch_add(1, Relaxed);
        return true;
    }
    HELD_BACK.fetch_add(1, Relaxed);
    false
}

/// `=2`: the side timestamps: a heap of [`SLOTS`] groups of four (side start, side end, beside
/// start, beside end), resolved into a read-back buffer that stays mapped.
struct Stamps {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    at: usize,
    /// The compute queue's timestamp frequency (the graphics queue's: [`GRAPHICS_HZ`]).
    compute_hz: u64,
}
// SAFETY: D3D12 query heaps and resources are free-threaded; `at` is a mapping of ours that
// stays mapped, each slot written by one thread.
unsafe impl Send for Stamps {}
// SAFETY: as above.
unsafe impl Sync for Stamps {}

const SLOTS: u64 = 16384;
static NEXT_SLOT: AtomicU64 = AtomicU64::new(0);
static GRAPHICS_HZ: AtomicU64 = AtomicU64::new(0);

fn stamps() -> Option<&'static Stamps> {
    static S: OnceLock<Option<Stamps>> = OnceLock::new();
    S.get_or_init(|| {
        if !switches().two {
            return None;
        }
        let f = fences()?;
        let device = &crate::host::host()?.device;
        let mut heap: Option<ID3D12QueryHeap> = None;
        let mut back: Option<ID3D12Resource> = None;
        let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: SLOTS * 4 * 8,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut at = std::ptr::null_mut();
        // SAFETY: plain object creation; a read-back buffer may stay mapped.
        let made = unsafe {
            device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: (SLOTS * 4) as u32, NodeMask: 0 },
                    &mut heap,
                )
                .and_then(|()| {
                    device.CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
                })
                .and_then(|()| back.as_ref().map_or(Ok(()), |b| b.Map(0, None, Some(&mut at))))
        };
        // SAFETY: a plain query of our queue.
        let compute_hz = unsafe { f.queue.GetTimestampFrequency() }.unwrap_or(0);
        match (made, heap, back) {
            (Ok(()), Some(heap), Some(back)) if !at.is_null() && compute_hz > 0 => {
                crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &readback, &back);
                Some(Stamps { heap, back, at: at as usize, compute_hz })
            }
            (made, ..) => {
                tracing::warn!(
                    error = ?made.err(),
                    "async widen: no timestamps for the side lists; LARP_ASYNC_WIDEN=2 learns from sides with nothing beside \
                     them (LARP_ASYNC_WIDEN_LEARN) instead"
                );
                None
            }
        }
    })
    .as_ref()
}

/// A side's four timestamps, read once landed ([`learn_landed`]).
struct Pending {
    slot: u64,
    key: u64,
    at: std::time::Instant,
}

static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());

fn slot_words(s: &Stamps, slot: u64) -> *mut u64 {
    (s.at as *mut u64).wrapping_add(((slot % SLOTS) * 4) as usize)
}

/// `=2`: side list `side` was opened: its first timestamp (nothing without timestamps). The slot.
pub(crate) fn stamp_side_start(side: &ID3D12GraphicsCommandList) -> Option<u64> {
    if !two() {
        return None;
    }
    let s = stamps()?;
    let slot = NEXT_SLOT.fetch_add(1, Relaxed);
    // SAFETY: our mapped read-back words of this slot (none of the card's writes to them is
    // pending: the slot was last used `SLOTS` sides ago); an open list and our heap.
    unsafe {
        std::ptr::write_bytes(slot_words(s, slot), 0, 4);
        side.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, ((slot % SLOTS) * 4) as u32);
    }
    Some(slot)
}

/// `=2`: the side list of `slot` is about to close: its last timestamp, and both resolved.
pub(crate) fn stamp_side_end(side: &ID3D12GraphicsCommandList, slot: u64) {
    let Some(s) = stamps() else { return };
    let first = ((slot % SLOTS) * 4) as u32;
    // SAFETY: an open list, our heap and read-back buffer.
    unsafe {
        side.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, first + 1);
        side.ResolveQueryData(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, first, 2, &s.back, u64::from(first) * 8);
    }
}

/// `=2`: graphics work recorded into `list` from here runs beside the side of `slot`.
pub(crate) fn stamp_beside_start(list: &ID3D12GraphicsCommandList, slot: Option<u64>) {
    let (Some(s), Some(slot)) = (stamps(), slot) else { return };
    // SAFETY: an open list and our heap.
    unsafe { list.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, ((slot % SLOTS) * 4 + 2) as u32) };
}

/// `=2`: the graphics work beside the side of `slot` (opened by program `key`, `beside` calls)
/// ends here in `list`: its last timestamp, both resolved, and the side waits to be learned
/// from. With nothing beside it the side's overlap is 0 at once.
pub(crate) fn stamp_beside_end(list: &ID3D12GraphicsCommandList, slot: Option<u64>, key: u64, beside: u32) {
    let (Some(s), Some(slot)) = (stamps(), slot) else { return };
    tried(key);
    if beside == 0 {
        learn_program(key, 0.0);
        return;
    }
    let first = ((slot % SLOTS) * 4 + 2) as u32;
    // SAFETY: an open list, our heap and read-back buffer.
    unsafe {
        list.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, first + 1);
        list.ResolveQueryData(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, first, 2, &s.back, u64::from(first) * 8);
    }
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if p.len() < SLOTS as usize / 2 {
        p.push(Pending { slot, key, at: std::time::Instant::now() });
    }
}

fn tried(key: u64) {
    let mut m = MEASURED.lock().unwrap_or_else(|e| e.into_inner());
    let e = m.get_or_insert_with(HashMap::new).entry(key).or_default();
    e.tried = e.tried.saturating_add(1);
}

/// One side measured: `side_us` on the compute queue, `beside_us` of graphics work beside it.
fn learn(key: u64, side_us: f64, beside_us: f64, overlap_us: f64) {
    MEASURED_SIDES.fetch_add(1, Relaxed);
    SIDE_NS.fetch_add((side_us * 1000.0) as u64, Relaxed);
    BESIDE_NS.fetch_add((beside_us * 1000.0) as u64, Relaxed);
    OVERLAP_NS.fetch_add((overlap_us * 1000.0) as u64, Relaxed);
    learn_program(key, overlap_us);
}

/// A side of program `key` overlapped graphics work for `overlap_us`.
fn learn_program(key: u64, overlap_us: f64) {
    let mut m = MEASURED.lock().unwrap_or_else(|e| e.into_inner());
    let e = m.get_or_insert_with(HashMap::new).entry(key).or_default();
    e.overlap_us = if e.measured == 0 { overlap_us } else { e.overlap_us * 0.75 + overlap_us * 0.25 };
    e.measured = e.measured.saturating_add(1);
}

/// `=2`, with the frame line: the sides whose timestamps landed (a quarter second after their
/// beside work was recorded, and no later than [`SLOTS`] sides after) are learned from.
fn learn_landed() {
    let Some(s) = stamps() else { return };
    let graphics_hz = GRAPHICS_HZ.load(Relaxed);
    if graphics_hz == 0 {
        return;
    }
    let now = std::time::Instant::now();
    let next = NEXT_SLOT.load(Relaxed);
    let ready: Vec<Pending> = {
        let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let (ready, wait): (Vec<Pending>, Vec<Pending>) =
            p.drain(..).partition(|e| now.duration_since(e.at) >= std::time::Duration::from_millis(250));
        *p = wait;
        ready
    };
    let us = |ticks: u64, hz: u64| ticks as f64 * 1e6 / hz as f64;
    for e in ready {
        if next.saturating_sub(e.slot) >= SLOTS {
            UNLANDED.fetch_add(1, Relaxed);
            continue;
        }
        // SAFETY: our mapped read-back words of the slot; the card wrote them a quarter second ago.
        let w = unsafe { std::ptr::read_volatile(slot_words(s, e.slot).cast::<[u64; 4]>()) };
        let ok = w.iter().all(|&t| t != 0) && w[1] > w[0] && w[3] > w[2];
        let (side_us, beside_us) = (us(w[1].wrapping_sub(w[0]), s.compute_hz), us(w[3].wrapping_sub(w[2]), graphics_hz));
        if !ok || side_us > 500_000.0 || beside_us > 500_000.0 {
            UNLANDED.fetch_add(1, Relaxed);
            continue;
        }
        learn(e.key, side_us, beside_us, side_us.min(beside_us));
    }
}

/// Why a run ended.
#[derive(Clone, Copy)]
pub(crate) enum End {
    Barrier = 0,
    Layer = 1,
    Write = 2,
    Close = 3,
    Dispatch = 4,
    Legacy = 5,
    Other = 6,
}

const ENDS: usize = 7;

/// Counts since the last report.
static SIDES: AtomicU64 = AtomicU64::new(0);
static MOVED: AtomicU64 = AtomicU64::new(0);
static GROUPS: AtomicU64 = AtomicU64::new(0);
static BESIDE: AtomicU64 = AtomicU64::new(0);
static EMPTY: AtomicU64 = AtomicU64::new(0);
static ENDED: [AtomicU64; ENDS] = [const { AtomicU64::new(0) }; ENDS];
static SENT: AtomicU64 = AtomicU64::new(0);
static JOIN_UNNOTED: AtomicU64 = AtomicU64::new(0);
static JOIN_END: AtomicU64 = AtomicU64::new(0);
static RETIRED: AtomicU64 = AtomicU64::new(0);
static HELD: AtomicU64 = AtomicU64::new(0);
static HELD_PAST: AtomicU64 = AtomicU64::new(0);
static HELD_STRETCHES: AtomicU64 = AtomicU64::new(0);
// `=2`.
static CARRIED: AtomicU64 = AtomicU64::new(0);
static CARRIED_CALLS: AtomicU64 = AtomicU64::new(0);
static SPLIT_CALLS: AtomicU64 = AtomicU64::new(0);
static JOINS: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];
static LEGACY_CARRIED: AtomicU64 = AtomicU64::new(0);
static LEFT_BESIDE: AtomicU64 = AtomicU64::new(0);
static FED_FORKS: AtomicU64 = AtomicU64::new(0);
static UNSEEN_RUNS: AtomicU64 = AtomicU64::new(0);
static HELD_BACK: AtomicU64 = AtomicU64::new(0);
static AGAIN: AtomicU64 = AtomicU64::new(0);
static MEASURED_SIDES: AtomicU64 = AtomicU64::new(0);
static SIDE_NS: AtomicU64 = AtomicU64::new(0);
static BESIDE_NS: AtomicU64 = AtomicU64::new(0);
static OVERLAP_NS: AtomicU64 = AtomicU64::new(0);
static UNLANDED: AtomicU64 = AtomicU64::new(0);

/// `=2`: a barrier call went on past the open side ([`classify2`]): carried entries, split.
pub(crate) fn planned(plan: &Plan) {
    if plan.carried > 0 {
        CARRIED.fetch_add(u64::from(plan.carried), Relaxed);
        CARRIED_CALLS.fetch_add(1, Relaxed);
    }
    if !plan.side.is_empty() && plan.main.len() as u32 != plan.total {
        SPLIT_CALLS.fetch_add(1, Relaxed);
    }
}

/// `=2`: the side joined at a barrier call for `why`.
pub(crate) fn joined(why: Why) {
    JOINS[why as usize].fetch_add(1, Relaxed);
}

/// `=2`: a legacy barrier call was carried past the open side ([`legacy_carried`]).
pub(crate) fn legacy_kept() {
    LEGACY_CARRIED.fetch_add(1, Relaxed);
}

/// `=2`: a dispatch left on the graphics list after a compute barrier went to the side ran on
/// beside it: it touches none of the side's resources.
pub(crate) fn left_beside() {
    LEFT_BESIDE.fetch_add(1, Relaxed);
}

/// `=2`: a dispatch touching a resource fed since the fork opened a new side ([`Run::fed_hit`]).
pub(crate) fn fed_fork() {
    FED_FORKS.fetch_add(1, Relaxed);
}

/// `=2`: the graphics queue's timestamp frequency, from the queue the side lists are sent beside.
fn graphics_hz(graphics: &ID3D12CommandQueue) {
    if GRAPHICS_HZ.load(Relaxed) == 0 {
        // SAFETY: a plain query of the host's graphics queue.
        if let Ok(hz) = unsafe { graphics.GetTimestampFrequency() } {
            GRAPHICS_HZ.store(hz, Relaxed);
        }
    }
}

/// A side list was opened (its fork).
pub(crate) fn forked() {
    SIDES_MADE.store(true, Relaxed);
    SIDES.fetch_add(1, Relaxed);
}

/// A dispatch of `groups` groups went into a side.
pub(crate) fn moved(groups: u64) {
    MOVED.fetch_add(1, Relaxed);
    GROUPS.fetch_add(groups, Relaxed);
}

/// A run ended (its join) for `why`: learned from.
pub(crate) fn ended(run: &Run, why: End) {
    ENDED[why as usize].fetch_add(1, Relaxed);
    BESIDE.fetch_add(u64::from(run.beside), Relaxed);
    let empty = run.beside == 0;
    if empty {
        EMPTY.fetch_add(1, Relaxed);
    }
    if run.keys_unseen {
        UNSEEN_RUNS.fetch_add(1, Relaxed);
    }
    if !switches().learn || run.starter == 0 || (switches().two && stamps().is_some()) {
        return;
    }
    let mut learned = LEARNED.lock().unwrap_or_else(|e| e.into_inner());
    let e = learned.get_or_insert_with(HashMap::new).entry(run.starter).or_insert((0, 0, false));
    e.0 = e.0.saturating_add(1);
    e.1 = e.1.saturating_add(u32::from(empty));
    if !e.2 && e.0 >= 12 && e.1 * 4 >= e.0 * 3 {
        e.2 = true;
        RETIRED.fetch_add(1, Relaxed);
        tracing::info!(
            program = format_args!("{:016x}", run.starter),
            runs = e.0,
            empty = e.1,
            "async widen: a program starts no more sides: three in four of its sides had no graphics work beside them"
        );
    }
}

/// `LARP_DISPATCH_GROUP`: a stretch's held dispatches were recorded, `past` draws after the first.
pub(crate) fn held_out(dispatches: usize, past: u64) {
    HELD.fetch_add(dispatches as u64, Relaxed);
    HELD_PAST.fetch_add(past, Relaxed);
    HELD_STRETCHES.fetch_add(1, Relaxed);
}

/// A noted list ([`NOTED`]), held: its address names no other list while it is noted.
struct Noted(#[allow(dead_code)] ID3D12CommandList, u64);
// SAFETY: D3D12 command lists are free-threaded objects; the reference is only held.
unsafe impl Send for Noted {}

/// The graphics host lists recorded beside an open side, by their D3D12 list ([`concurrent`]), with
/// the report period they were noted in. One never sent (a recording reset, a list skipped) is let
/// go two report periods later ([`report`]): a list sent after that joins first.
static NOTED: Mutex<Option<HashMap<usize, Noted>>> = Mutex::new(None);
static PERIOD: AtomicU64 = AtomicU64::new(0);

/// `list` (a graphics host list's D3D12 list, or a prelude of one) runs beside the side before it.
pub(crate) fn concurrent(list: &ID3D12GraphicsCommandList) {
    let Ok(l) = list.cast::<ID3D12CommandList>() else { return };
    let raw = l.as_raw() as usize;
    NOTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(raw, Noted(l, PERIOD.load(Relaxed)));
}

/// Whether `raw` was noted ([`concurrent`]).
pub(crate) fn is_concurrent(raw: usize) -> bool {
    NOTED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|s| s.contains_key(&raw))
}

/// A host list `raw` opened or given back: it runs beside nothing any more.
pub(crate) fn forget(raw: usize) {
    if !SIDES_MADE.load(Relaxed) {
        return;
    }
    if let Some(s) = NOTED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        s.remove(&raw);
    }
}

/// `LARP_ASYNC_WIDEN_PRELUDES` (on unless `=0`): the prelude `prelude` of host list `of` runs beside
/// the side if `of` does.
pub(crate) fn prelude(of: usize, prelude: &ID3D12GraphicsCommandList) {
    if switches().preludes && SIDES_MADE.load(Relaxed) && is_concurrent(of) {
        concurrent(prelude);
    }
}

/// One `ExecuteCommandLists` call of `lists` for the host's graphics queue `graphics` (under its
/// turn, which also keeps the side lists' queue to one sender), with side lists among them: each
/// run of compute lists goes to the side lists' compute queue behind a fork signal of the graphics
/// queue's, and the graphics queue waits for its join signal before the first list after it that
/// was not noted ([`concurrent`]) and at the end of the call.
pub(crate) fn send(graphics: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>]) {
    let side = |l: &Option<ID3D12CommandList>| {
        // SAFETY: a plain query of a live list.
        l.as_ref().is_some_and(|l| unsafe { l.GetType() } == D3D12_COMMAND_LIST_TYPE_COMPUTE)
    };
    let exec = |part: &[Option<ID3D12CommandList>]| {
        if !part.is_empty() {
            // SAFETY: closed lists for our graphics queue.
            unsafe { graphics.ExecuteCommandLists(part) };
        }
    };
    let Some(f) = fences().filter(|_| lists.iter().any(side)) else {
        if SIDES_MADE.load(Relaxed) {
            let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(s) = noted.as_mut().filter(|s| !s.is_empty()) {
                for l in lists.iter().flatten() {
                    s.remove(&(l.as_raw() as usize));
                }
            }
        }
        exec(lists);
        return;
    };
    static NEXT: AtomicU64 = AtomicU64::new(0);
    if switches().two {
        graphics_hz(graphics);
    }
    let compute = &f.queue;
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let (mut start, mut i, mut owed) = (0, 0, None::<u64>);
    let wait = |v: u64| {
        // SAFETY: our graphics queue and our fence, signalled by a send already on the compute queue.
        if let Err(e) = unsafe { graphics.Wait(&f.join, v) } {
            tracing::error!(error = %e, "async widen: the graphics queue could not be told to wait for a side list");
        }
    };
    while i < lists.len() {
        if side(&lists[i]) {
            let mut j = i + 1;
            while j < lists.len() && side(&lists[j]) {
                j += 1;
            }
            exec(&lists[start..i]);
            let v = NEXT.fetch_add(1, Relaxed) + 1;
            // SAFETY: our queues and fences; the fork is signalled on the graphics queue before the
            // compute queue is told to wait for it, the join after the side lists (compute lists).
            let sent = unsafe {
                graphics
                    .Signal(&f.fork, v)
                    .and_then(|()| compute.Wait(&f.fork, v))
                    .map(|()| compute.ExecuteCommandLists(&lists[i..j]))
                    .and_then(|()| compute.Signal(&f.join, v))
            };
            if let Err(e) = sent {
                tracing::error!(error = %e, "async widen: a side list could not be sent to the compute queue");
            }
            SENT.fetch_add((j - i) as u64, Relaxed);
            owed = Some(v);
            (start, i) = (j, j);
            continue;
        }
        let raw = lists[i].as_ref().map_or(0, |l| l.as_raw() as usize);
        let beside = noted.as_mut().is_some_and(|s| s.remove(&raw).is_some());
        if let Some(v) = owed
            && !beside
        {
            exec(&lists[start..i]);
            start = i;
            wait(v);
            owed = None;
            JOIN_UNNOTED.fetch_add(1, Relaxed);
        }
        i += 1;
    }
    drop(noted);
    exec(&lists[start..]);
    if let Some(v) = owed {
        wait(v);
        JOIN_END.fetch_add(1, Relaxed);
    }
}

/// The report line, with the frame-rate line (`crate::host`): per frame since the last one.
pub(crate) fn report(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let take = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / frames;
    if SIDES_MADE.load(Relaxed) {
        let now = PERIOD.fetch_add(1, Relaxed) + 1;
        if let Some(s) = NOTED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            s.retain(|_, n| n.1 + 2 >= now);
        }
    }
    if switches().on && SIDES_MADE.load(Relaxed) {
        let ended: Vec<f64> = ENDED.iter().map(take).collect();
        let (sides, moved, beside) = (take(&SIDES), take(&MOVED), take(&BESIDE));
        if switches().two {
            learn_landed();
            let joins: Vec<f64> = JOINS.iter().map(take).collect();
            let measured = MEASURED_SIDES.swap(0, Relaxed);
            let mean = |a: &AtomicU64| {
                let ns = a.swap(0, Relaxed);
                if measured == 0 { 0.0 } else { ns as f64 / 1000.0 / measured as f64 }
            };
            let per_side = |v: f64| if sides > 0.0 { v / sides } else { 0.0 };
            tracing::info!(
                "async widen 2: per side list {:.1} graphics calls beside, {:.1} dispatches; per frame {:.1} side lists; barrier \
                 entries carried past the side {:.1} (in {:.1} calls), calls split {:.1}; joins at a barrier: a global entry {:.1}, \
                 a consumer of the side's resource {:.1}, of views not all seen {:.1}, a layout {:.1}, aliasing {:.1}, unread {:.1}, \
                 a legacy barrier {:.1}; legacy calls carried {:.1}; dispatches left beside after a side barrier {:.1}; dispatches \
                 needing a new side for a fed resource {:.1}; runs with views not all seen {:.1}; sides measured {} (mean \
                 side {:.0} us, beside {:.0} us, overlap {:.0} us), not landed {}; dispatches held back by the bar ({} us) \
                 {:.1}, sent to measure again {:.1}",
                per_side(beside),
                per_side(moved),
                sides,
                take(&CARRIED),
                take(&CARRIED_CALLS),
                take(&SPLIT_CALLS),
                joins[Why::Global as usize],
                joins[Why::Consumer as usize],
                joins[Why::Unseen as usize],
                joins[Why::Layout as usize],
                joins[Why::Alias as usize],
                joins[Why::Unread as usize],
                joins[Why::Legacy as usize],
                take(&LEGACY_CARRIED),
                take(&LEFT_BESIDE),
                take(&FED_FORKS),
                take(&UNSEEN_RUNS),
                measured,
                mean(&SIDE_NS),
                mean(&BESIDE_NS),
                mean(&OVERLAP_NS),
                UNLANDED.swap(0, Relaxed),
                switches().min_us,
                take(&HELD_BACK),
                take(&AGAIN),
            );
        }
        tracing::info!(
            "async widen: per frame {:.1} side lists, {:.1} dispatches ({:.0} groups) moved to the compute queue, {:.1} graphics \
             calls beside them; runs ended by a barrier {:.1}, layer work {:.1}, a value write or wait {:.1}, the close {:.1}, \
             a dispatch left on the graphics list {:.1}, a legacy barrier {:.1}, other {:.1}; runs with nothing beside {:.1}; \
             lists sent to the compute queue {:.1}; joined at the send before a list not noted {:.1}, at a call's end {:.1}; \
             programs retired so far {}",
            sides,
            moved,
            take(&GROUPS),
            beside,
            ended[0],
            ended[1],
            ended[2],
            ended[3],
            ended[4],
            ended[5],
            ended[6],
            take(&EMPTY),
            take(&SENT),
            take(&JOIN_UNNOTED),
            take(&JOIN_END),
            RETIRED.load(Relaxed),
        );
    }
    if grouping() {
        let stretches = take(&HELD_STRETCHES);
        if stretches > 0.0 {
            tracing::info!(
                "dispatch group: per frame {:.1} dispatches held in {:.1} stretches, recorded past {:.1} draws",
                take(&HELD),
                stretches,
                take(&HELD_PAST),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn global(before: u32, after: u32) -> [u32; 4] {
        [before, after, 0, 0]
    }

    fn call(globals: &[[u32; 4]]) -> Act {
        let g = BarrierGroup { kind: 0, count: globals.len() as u32, records: globals.as_ptr().cast() };
        classify(1, std::ptr::from_ref(&g).cast(), |_| true)
    }

    /// The rule on single global entries, with planted entries that must join.
    #[test]
    fn barriers_order_the_side_only_through_compute() {
        const PIXEL: u32 = 0x10;
        const DRAW: u32 = 0x2;
        const COPY: u32 = 0x200;
        // Waits for no compute: the graphics list alone.
        assert_eq!(call(&[global(PIXEL, COPY)]), Act::Main { feeds: false, moves: false });
        assert_eq!(call(&[global(DRAW, SYNC_COMPUTE_SHADING)]), Act::Main { feeds: true, moves: false });
        assert_eq!(call(&[global(PIXEL, SYNC_ALL_SHADING)]), Act::Main { feeds: true, moves: false });
        assert_eq!(call(&[global(0, SYNC_COMPUTE_SHADING)]), Act::Main { feeds: false, moves: false });
        assert_eq!(call(&[global(0, 0)]), Act::Main { feeds: false, moves: false });
        // Compute for compute: both lists.
        assert_eq!(call(&[global(SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING)]), Act::Both { graphics: false });
        assert_eq!(call(&[global(SYNC_ALL, SYNC_COMPUTE_SHADING)]), Act::Both { graphics: true });
        assert_eq!(call(&[global(SYNC_ALL_SHADING, 0)]), Act::Both { graphics: true });
        // Anything after that is not compute: join (planted: each must be caught).
        for after in [PIXEL, DRAW, COPY, SYNC_ALL, SYNC_ALL_SHADING, SYNC_NON_PIXEL_SHADING, 0x800, 0x4] {
            assert_eq!(call(&[global(SYNC_COMPUTE_SHADING, after)]), Act::Join, "after {after:#x}");
            assert_eq!(call(&[global(SYNC_NON_PIXEL_SHADING, after)]), Act::Join, "after {after:#x}");
        }
        // One joining entry joins the call.
        assert_eq!(call(&[global(PIXEL, COPY), global(SYNC_COMPUTE_SHADING, PIXEL)]), Act::Join);
        // Split barriers join.
        assert_eq!(call(&[global(SYNC_COMPUTE_SHADING | SYNC_SPLIT, SYNC_COMPUTE_SHADING)]), Act::Join);
    }

    #[test]
    fn unread_groups_join() {
        assert_eq!(classify(1, std::ptr::null(), |_| true), Act::Join);
        assert_eq!(classify(0, std::ptr::null(), |_| true), Act::Main { feeds: false, moves: false });
        let g = BarrierGroup { kind: 7, count: 1, records: std::ptr::null() };
        assert_eq!(classify(1, std::ptr::from_ref(&g).cast(), |_| true), Act::Join);
    }

    #[test]
    fn texture_entries_join_unless_side_alone() {
        // A texture entry compute for compute, UAV to SRV.
        let mut t = [0u32; 16];
        t[0] = SYNC_COMPUTE_SHADING;
        t[1] = SYNC_COMPUTE_SHADING;
        t[4] = LAYOUT_UNORDERED_ACCESS;
        t[5] = LAYOUT_SHADER_RESOURCE;
        let g = BarrierGroup { kind: 1, count: 1, records: t.as_ptr().cast() };
        // (LARP_ASYNC_WIDEN_TEX is not set in tests: join.)
        assert_eq!(classify(1, std::ptr::from_ref(&g).cast(), |_| true), Act::Join);
        // A texture entry that waits for no compute stays on the graphics list; changing the
        // layout for compute work after it, it moves the texture under the side's feet.
        t[0] = 0x10;
        assert_eq!(classify(1, std::ptr::from_ref(&g).cast(), |_| true), Act::Main { feeds: true, moves: true });
        t[0] = 0;
        assert_eq!(classify(1, std::ptr::from_ref(&g).cast(), |_| true), Act::Main { feeds: false, moves: true });
        t[5] = LAYOUT_UNORDERED_ACCESS;
        assert_eq!(classify(1, std::ptr::from_ref(&g).cast(), |_| true), Act::Main { feeds: false, moves: false });
        t[1] = 0x10;
        t[5] = LAYOUT_SHADER_RESOURCE;
        assert_eq!(classify(1, std::ptr::from_ref(&g).cast(), |_| true), Act::Main { feeds: false, moves: false });
    }

    /// A barrier orders later moved dispatches behind the work beside the side: a new side.
    #[test]
    fn work_beside_then_a_barrier_for_compute_opens_a_new_side() {
        let mut run = Run::default();
        run.forked();
        run.barrier(Act::Main { feeds: true, moves: false });
        assert!(!run.graphics_first, "nothing beside yet: the side's fork orders it");
        run.barrier(Act::Main { feeds: false, moves: true });
        assert!(run.graphics_first, "a layout change after the fork, nothing beside: still a new side");
        run.forked();
        run.beside(false);
        run.barrier(Act::Both { graphics: false });
        assert!(!run.graphics_first, "compute for compute with only graphics work beside");
        assert!(run.ordered);
        run.barrier(Act::Main { feeds: true, moves: false });
        assert!(run.graphics_first);
        run.forked();
        assert!(!run.graphics_first && run.ordered, "a new side keeps the order of the run");
        run.beside(true);
        run.barrier(Act::Both { graphics: false });
        assert!(run.graphics_first, "a dispatch left beside, then compute for compute");
        // Nothing counted with no side open.
        let mut closed = Run::default();
        closed.beside(true);
        assert_eq!(closed.beside, 0);
    }

    /// `=2`'s key overlap: ranges meet, resources by themselves meet only themselves.
    #[test]
    fn keys_meet_by_memory_or_resource() {
        assert!(meets((0x1000, 0x2000), (0x1fff, 0x3000)));
        assert!(!meets((0x1000, 0x2000), (0x2000, 0x3000)), "half open");
        assert!(meets((0xabc, 0), (0xabc, 0)));
        assert!(!meets((0xabc, 0), (0xabd, 0)));
        assert!(!meets((0xabc, 0), (0, 0x10000)), "a resource by itself is not a range");
    }

    /// Buffer entries for `classify2` (key: the resource field read back as a range of 0x100).
    fn buffer(before: u32, after: u32, resource: usize) -> [u64; 5] {
        [u64::from(before) | u64::from(after) << 32, 0, resource as u64, 0, 0]
    }

    fn texture(before: u32, after: u32, layouts: [u32; 2], resource: usize, flags: u32) -> [u64; 8] {
        let mut t = [0u64; 8];
        t[0] = u64::from(before) | u64::from(after) << 32;
        t[2] = u64::from(layouts[0]) | u64::from(layouts[1]) << 32;
        t[3] = resource as u64;
        t[7] = u64::from(flags);
        t
    }

    fn by_field(kind: u32, record: *const u8) -> Key {
        let at = if kind == 1 { 24 } else { 16 };
        // SAFETY: the test's records.
        let r = unsafe { record.add(at).cast::<u64>().read_unaligned() };
        (r, r + 0x100)
    }

    fn range_of(resource: usize) -> Key {
        (resource as u64, resource as u64 + 0x100)
    }

    fn side_run(keys: &[Key]) -> Run {
        let mut run = Run::default();
        run.forked();
        run.add_keys(keys, true);
        run
    }

    /// `=2`: an entry on a resource the side does not touch is carried; on the side's resource
    /// compute for compute goes to the side (a buffer's to both), a graphics consumer joins.
    #[test]
    fn two_carries_untouched_entries_and_joins_at_the_consumer() {
        const PIXEL: u32 = 0x10;
        let side: usize = 0x10_000;
        let other: usize = 0x20_000;
        let mut run = side_run(&[range_of(side)]);
        // Untouched buffer, compute -> pixel: carried (=1 joined here).
        let b = [buffer(SYNC_COMPUTE_SHADING, PIXEL, other)];
        let g = BarrierGroup { kind: 2, count: 1, records: b.as_ptr().cast() };
        let plan = classify2(1, std::ptr::from_ref(&g).cast(), &mut run, by_field);
        assert_eq!(plan.join, None);
        assert_eq!((plan.carried, plan.main.len(), plan.side.len()), (1, 1, 0));
        // The side's buffer, compute -> pixel: the first real consumer joins (planted: caught).
        let b = [buffer(SYNC_COMPUTE_SHADING, PIXEL, side)];
        let g = BarrierGroup { kind: 2, count: 1, records: b.as_ptr().cast() };
        assert_eq!(classify2(1, std::ptr::from_ref(&g).cast(), &mut run, by_field).join, Some(Why::Consumer));
        // The side's buffer, compute -> compute: both lists, the run ordered.
        let b = [buffer(SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING, side)];
        let g = BarrierGroup { kind: 2, count: 1, records: b.as_ptr().cast() };
        let plan = classify2(1, std::ptr::from_ref(&g).cast(), &mut run, by_field);
        assert_eq!((plan.join, plan.main.len(), plan.side.len()), (None, 1, 1));
        assert!(run.ordered);
        // A global entry compute -> pixel joins; compute -> compute goes to both.
        let gl = [[SYNC_COMPUTE_SHADING, PIXEL, 0, 0]];
        let g = BarrierGroup { kind: 0, count: 1, records: gl.as_ptr().cast() };
        assert_eq!(classify2(1, std::ptr::from_ref(&g).cast(), &mut run, by_field).join, Some(Why::Global));
        let gl = [[SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING, 0, 0]];
        let g = BarrierGroup { kind: 0, count: 1, records: gl.as_ptr().cast() };
        let plan = classify2(1, std::ptr::from_ref(&g).cast(), &mut run, by_field);
        assert_eq!((plan.join, plan.main.len(), plan.side.len()), (None, 1, 1));
        // Views not all seen: every resource is the side's (=1's rule).
        let mut unseen = side_run(&[]);
        unseen.add_keys(&[], false);
        let b = [buffer(SYNC_COMPUTE_SHADING, PIXEL, other)];
        let g = BarrierGroup { kind: 2, count: 1, records: b.as_ptr().cast() };
        assert_eq!(classify2(1, std::ptr::from_ref(&g).cast(), &mut unseen, by_field).join, Some(Why::Unseen));
    }

    /// `=2` textures: the side's texture compute for compute in compute layouts goes to the side
    /// alone, a layout the compute queue cannot take or aliasing over the side's joins, an
    /// untouched layout change for compute feeds the resource; a mixed call is split.
    #[test]
    fn two_textures_and_split_calls() {
        const PIXEL: u32 = 0x10;
        const RENDER_TARGET: u32 = 2;
        const DEPTH_WRITE: u32 = 4;
        let side: usize = 0x10_000;
        let other: usize = 0x20_000;
        let mut run = side_run(&[range_of(side)]);
        let t = [
            texture(SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING, [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE], side, 0),
            texture(PIXEL, SYNC_COMPUTE_SHADING, [RENDER_TARGET, LAYOUT_SHADER_RESOURCE], other, 0),
        ];
        let g = BarrierGroup { kind: 1, count: 2, records: t.as_ptr().cast() };
        let plan = classify2(1, std::ptr::from_ref(&g).cast(), &mut run, by_field);
        if switches().tex {
            assert_eq!(plan.join, None);
            assert_eq!(plan.side, vec![(0, 0)]);
            assert_eq!(plan.main, vec![(0, 1)]);
            assert!(run.fed_hit(&[range_of(other)], true), "the layout change feeds later compute");
            assert!(!run.fed_hit(&[range_of(side)], true));
            let picked = pick(1, std::ptr::from_ref(&g).cast(), &plan.main);
            assert_eq!(picked.count(), 1);
            // SAFETY: the picked group and its copied record.
            let (kind, count, resource) = unsafe {
                let pg = &*picked.groups().cast::<BarrierGroup>();
                (pg.kind, pg.count, pg.records.add(24).cast::<u64>().read())
            };
            assert_eq!((kind, count, resource), (1, 1, other as u64));
        } else {
            assert_eq!(plan.join, Some(Why::Layout));
        }
        // A layout the compute queue does not take, on the side's texture.
        let t = [texture(SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING, [LAYOUT_UNORDERED_ACCESS, DEPTH_WRITE], side, 0)];
        let g = BarrierGroup { kind: 1, count: 1, records: t.as_ptr().cast() };
        assert_eq!(classify2(1, std::ptr::from_ref(&g).cast(), &mut run, by_field).join, Some(Why::Layout));
        // Aliasing over the side's memory.
        let t = [texture(SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING, [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS], side, TEXTURE_DISCARD)];
        let g = BarrierGroup { kind: 1, count: 1, records: t.as_ptr().cast() };
        assert_eq!(classify2(1, std::ptr::from_ref(&g).cast(), &mut run, by_field).join, Some(Why::Alias));
        // A split barrier is not read.
        let b = [buffer(SYNC_COMPUTE_SHADING | SYNC_SPLIT, SYNC_COMPUTE_SHADING, other)];
        let g = BarrierGroup { kind: 2, count: 1, records: b.as_ptr().cast() };
        assert_eq!(classify2(1, std::ptr::from_ref(&g).cast(), &mut run, by_field).join, Some(Why::Unread));
    }

    /// `=2`: a fork orders everything before it: nothing fed after it.
    #[test]
    fn two_fed_resources_clear_at_a_fork() {
        let mut run = side_run(&[(0x10_000, 0x10_100)]);
        run.beside(false);
        let gl = [[0x10u32, SYNC_COMPUTE_SHADING, 0, 0]];
        let g = BarrierGroup { kind: 0, count: 1, records: gl.as_ptr().cast() };
        assert_eq!(classify2(1, std::ptr::from_ref(&g).cast(), &mut run, by_field).join, None);
        assert!(run.fed_hit(&[(0x30_000, 0x30_100)], true), "graphics beside, then graphics -> compute: every resource");
        run.forked();
        assert!(!run.fed_hit(&[(0x30_000, 0x30_100)], true));
        assert!(run.touches((0x10_080, 0x10_090)), "the run's resources stay across its sides");
    }

    #[test]
    fn starters_follow_the_lists_and_the_group_floor() {
        assert!(!starts("00", 0));
        assert_eq!(key("2dc364df5d3278b8"), 0x2dc364df5d3278b8);
        assert_eq!(key("2dc364df5d3278b8-spec"), 0x2dc364df5d3278b8);
    }
}
