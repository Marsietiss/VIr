//! The title's barrier groups and the layer's own waits on host lists.
//!
//! The title records its orderings as barrier groups only (`BarrierX`,
//! `crate::list` `barrier_groups`): PC `D3D12_BARRIER_GROUP`s of buffer and
//! texture barriers, the values PC sync, access and layout constants.
//! Each call goes to the host as one `Barrier` call: its buffer
//! entries as global barriers, one per entry with its four values
//! unchanged (those that order nothing on the host, SyncBefore or
//! SyncAfter NONE, are dropped), and its texture entries as texture
//! barriers on the host textures ([`Read::texture`]). A buffer barrier's
//! resource has no host counterpart: a title buffer's bytes are served by
//! whichever host buffer holds their address (its host copy,
//! `crate::shadow`; the graphics heap's one buffer, `crate::heapfeed`; a
//! piece's buffer, `crate::pieces`), so no one host
//! resource stands for it. The layer's own waits become global barriers
//! that name what follows them ([`Wait`]).
//!
//! # Textures
//!
//! A title texture's host texture is in the layout the title's records
//! state, subresource by subresource, at every point of the order in which
//! the lists are submitted. The title makes that true by itself: it creates
//! the texture with its initial layout (the host texture is made in it,
//! `crate::resource` `hosted`, at its first use or at the first barrier
//! that names it, so that none is recorded without it), records a barrier
//! wherever a use needs another layout, and states a list's first use of a
//! texture in a list of its own that it submits ahead.
//! The layer changes no title texture's
//! layout for a use that mirrors a title command (a draw's targets, a
//! table's views, a copy, a clear, a resolve): the title recorded the
//! layout each needs. A host texture named by enhanced barriers is named by
//! no legacy `ResourceBarrier` (the specification allows the two on one
//! texture only through the common state): a legacy transition of the
//! title's is recorded as the texture barrier it stands for
//! ([`title_transition`]), its other legacy barriers of a texture name no
//! resource (`crate::list` `host_barrier`). The layer's own textures (a
//! depth texture's twins, an object at a loaded handle,
//! `crate::resource::HostTexture::rest`) keep legacy states, and an entry
//! of the title's that names one is not passed.
//!
//! An entry is translated by itself, so the layout before one entry is the
//! layout after the entry before it without the layer keeping any
//! ([`side`]):
//! - Layout 31, the back buffer handed to the display (state 22), becomes
//!   the common layout with any access: the layer reads the frame from it
//!   there (`crate::host` `present`).
//! - UNORDERED_ACCESS on a depth texture becomes the common layout with
//!   any access. The host gives a depth texture no unordered access: the
//!   shaders write its colour twin (`crate::resource::Twin`), and the
//!   common layout holds the reads and writes of the copies between the
//!   two, which stand at these entries: behind one that enters the layout
//!   the depth texture is copied to the twin, ahead of one that leaves it
//!   the twin to the depth texture ([`Read::twins`]). The entry's sync
//!   and access are also passed as a global barrier, which orders the
//!   twin's writes and reads: the texture barrier does not name the twin.
//! - A texture in the alias pool's heap (`crate::poolheap`) that an entry
//!   takes out of the undefined layout with the discard flag, for shaders,
//!   is given zeros at that entry ([`taken`]): the host's discard leaves in
//!   it what the last member to use that memory wrote.
//! - Everything else, the subresource range and the flags, is the title's.
//!
//! What the layer records of its own on a title texture outside these: at
//! a submission, ahead of or behind its lists (uploads, the copy back of
//! written textures, the capture, the present), bracketed from and to the
//! layout each subresource has there ([`bracket`]), which each list's
//! entries are applied to when the list is submitted
//! (`crate::host::HostList::layouts_submitted`).
//!
//! An indirect record is ordered before its fetch by the title's barriers
//! alone, passed through, wherever they stand on the one host queue, and by
//! its waits for memory values, which need no barrier: the write a queue
//! waits for ends its `ExecuteCommandLists` call
//! (`crate::host::Host::send_groups`), the waiter's list is sent after it,
//! and D3D12 finishes and flushes a call's work at its completion
//! (DirectX-Specs `D3D12EnhancedBarriers.md`). The layer orders only what it
//! writes itself, the clamp's scratch ([`Wait::ClampAfter`]).
//!
//! With diagnostics each call and each wait of the layer's own is a line of
//! the frame dump's ops file, and the diagnostics report counts them.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_TYPE_BUFFER, D3D12_BARRIER_TYPE_GLOBAL,
    D3D12_BARRIER_TYPE_TEXTURE, D3D12_BUFFER_BARRIER, D3D12_GLOBAL_BARRIER, D3D12_TEXTURE_BARRIER,
    D3D12_RESOURCE_DIMENSION, ID3D12DescriptorHeap, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
};
use windows::core::Interface;

use crate::host::HostList;

mod deep;
mod loom;
pub(crate) use loom::ListState as LoomState;
pub(crate) use loom::{
    dispatch as loom_dispatch, flush as loom_flush, on as loom_on, opened as loom_opened, second as loom_second,
};

#[inline]
pub(crate) fn loom_work(list: &HostList) {
    list.invalidate_twin();
    loom::work(list);
}

// D3D12_BARRIER_SYNC bits.
pub(crate) const SYNC_NONE: u32 = 0;
pub(crate) const SYNC_ALL: u32 = 0x1;
pub(crate) const SYNC_INDEX_INPUT: u32 = 0x4;
const SYNC_DEPTH_STENCIL: u32 = 0x20;
pub(crate) const SYNC_COMPUTE_SHADING: u32 = 0x80;
pub(crate) const SYNC_RAYTRACING: u32 = 0x100;
pub(crate) const SYNC_COPY: u32 = 0x200;
pub(crate) const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
pub(crate) const SYNC_ALL_SHADING: u32 = 0x1000;
pub(crate) const SYNC_NON_PIXEL_SHADING: u32 = 0x2000;
pub(crate) const SYNC_CLEAR_UAV: u32 = 0x8000;
pub(crate) const SYNC_BUILD_RTAS: u32 = 0x80_0000;
pub(crate) const SYNC_COPY_RTAS: u32 = 0x100_0000;
// D3D12_BARRIER_ACCESS bits.
pub(crate) const ACCESS_COMMON: u32 = 0;
pub(crate) const ACCESS_CONSTANT_BUFFER: u32 = 0x2;
pub(crate) const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
const ACCESS_DEPTH_STENCIL_WRITE: u32 = 0x20;
pub(crate) const ACCESS_SHADER_RESOURCE: u32 = 0x80;
pub(crate) const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
pub(crate) const ACCESS_COPY_DEST: u32 = 0x400;
pub(crate) const ACCESS_COPY_SOURCE: u32 = 0x800;
pub(crate) const ACCESS_RTAS_READ: u32 = 0x4000;
pub(crate) const ACCESS_RTAS_WRITE: u32 = 0x8000;
const ACCESS_NO_ACCESS: u32 = 0x8000_0000;
// D3D12_BARRIER_LAYOUT values; 31 is the console's for a back buffer handed
// to the display.
pub(crate) const LAYOUT_UNDEFINED: u32 = u32::MAX;
pub(crate) const LAYOUT_COMMON: u32 = 0;
pub(crate) const LAYOUT_GENERIC_READ: u32 = 1;
const LAYOUT_RENDER_TARGET: u32 = 2;
pub(crate) const LAYOUT_UNORDERED_ACCESS: u32 = 3;
pub(crate) const LAYOUT_DEPTH_STENCIL_WRITE: u32 = 4;
const LAYOUT_DEPTH_STENCIL_READ: u32 = 5;
pub(crate) const LAYOUT_SHADER_RESOURCE: u32 = 6;
pub(crate) const LAYOUT_COPY_SOURCE: u32 = 7;
pub(crate) const LAYOUT_COPY_DEST: u32 = 8;
const LAYOUT_RESOLVE_SOURCE: u32 = 9;
const LAYOUT_RESOLVE_DEST: u32 = 10;
const LAYOUT_SHADING_RATE_SOURCE: u32 = 11;
pub(crate) const LAYOUT_DIRECT_GENERIC_READ: u32 = 19;
const LAYOUT_DIRECT_UNORDERED_ACCESS: u32 = 20;
const LAYOUT_DISPLAYED: u32 = 31;

/// The sync bits the title's sync mapping gives (`gctx_state_code_to_barrier_sync`
/// 0x144E3A780; the title's global barrier ORs pending ones): ALL,
/// INDEX_INPUT, VERTEX_SHADING, PIXEL_SHADING, DEPTH_STENCIL, RENDER_TARGET,
/// COMPUTE_SHADING, COPY, RESOLVE, EXECUTE_INDIRECT, ALL_SHADING.
const SYNC_IMAGE: u32 = 0x1 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000;
/// The access bits its access mapping gives (`gctx_state_code_to_barrier_access`
/// 0x144E3A820); NO_ACCESS only alone.
const ACCESS_IMAGE: u32 =
    0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x10000;

/// The accesses each texture layout allows, for the layouts no other
/// contains (the specification's "Layout Access Compatibility", a direct
/// queue's): COMMON (SHADER_RESOURCE, COPY_DEST, COPY_SOURCE,
/// UNORDERED_ACCESS), GENERIC_READ (SHADER_RESOURCE, COPY_SOURCE,
/// DEPTH_STENCIL_READ, RESOLVE_SOURCE, SHADING_RATE_SOURCE), RENDER_TARGET,
/// DEPTH_STENCIL_WRITE (with DEPTH_STENCIL_READ), RESOLVE_DEST. The other
/// access bits are a buffer's, which has no layout.
const LAYOUTS: [u32; 5] = [0x80 | 0x400 | 0x800 | 0x10, 0x80 | 0x800 | 0x40 | 0x2000 | 0x10000, 0x8, 0x20 | 0x40, 0x1000];

/// The most groups a title call has (its batch holds 256), and records of
/// one kind (1,024).
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

const GROUP_TEXTURE: u32 = 1;
const GROUP_BUFFER: u32 = 2;

/// `D3D12_BARRIER_GROUP` as the title builds it.
#[repr(C)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}

/// `D3D12_BUFFER_BARRIER`.
#[repr(C)]
struct BufferRecord {
    sync: [u32; 2],
    access: [u32; 2],
    resource: usize,
    offset: u64,
    size: u64,
}

/// `D3D12_TEXTURE_BARRIER`, with its `D3D12_BARRIER_SUBRESOURCE_RANGE`
/// (first mip, mips, first slice, slices, first plane, planes).
#[repr(C)]
struct TextureRecord {
    sync: [u32; 2],
    access: [u32; 2],
    layout: [u32; 2],
    resource: usize,
    sub: [u32; 6],
    flags: u32,
    _pad: u32,
}
/// A texture barrier's first mip level when it names every subresource.
const ALL_SUBRESOURCES: u32 = u32::MAX;
const _: () = assert!(size_of::<Group>() == 16);
const _: () = assert!(size_of::<BufferRecord>() == 40);
const _: () = assert!(size_of::<TextureRecord>() == 64);
const _: () = assert!(size_of::<Global>() == size_of::<D3D12_GLOBAL_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<D3D12_TEXTURE_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<TextureRecord>());

/// A texture barrier on a host texture (`D3D12_TEXTURE_BARRIER`'s layout):
/// sync, access and layout before and after, the texture (borrowed: whoever
/// records the barrier holds it), the subresource range (an index with no
/// mip count, all of them for `u32::MAX`; or first mip, mips, first slice,
/// slices, first plane, planes) and the flags (1: discard).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Texture {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    pub(crate) layout: [u32; 2],
    resource: *mut core::ffi::c_void,
    pub(crate) sub: [u32; 6],
    flags: u32,
}

impl Texture {
    /// What was in the range before is not kept.
    pub(crate) fn from_nothing(&self) -> bool {
        self.layout[0] == LAYOUT_UNDEFINED || self.flags & 1 != 0
    }
}

/// A buffer barrier on a host buffer (`D3D12_BUFFER_BARRIER`'s layout): sync
/// and access before and after, the host card resource (borrowed: the fed
/// heap holds it for the run), the byte offset and size of the range. The
/// narrowing (`LARP_SCHED_NARROW`) names a title buffer's host card resource
/// instead of a global barrier, so the title's own access pair is kept (a
/// buffer barrier takes any access; a global one cannot, [`Read::host_access`])
/// and the cache scope is the range, not every resource. The sync — the
/// ordering edge the title relies on (GX-A5) — is unchanged.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Buffer {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    resource: *mut core::ffi::c_void,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}
const _: () = assert!(size_of::<Buffer>() == size_of::<D3D12_BUFFER_BARRIER>());

/// Both layouts allow shader reads, but only the direct one allows depth reads.
/// They are distinct even when the title mentions only the shared access.
pub(crate) fn generic_read(layout: u32) -> bool {
    matches!(layout, LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ)
}

/// Move one plane/mip/slice to the incoming layout named by a title barrier.
/// `(sync, access)` is the consumer barrier's before-side so sequential
/// barriers stay compatible (`SYNC_NONE` is widened to `SYNC_ALL`/`ACCESS_COMMON`).
/// The recording list holds the texture through submission.
pub(crate) fn read_bridge(
    texture: &ID3D12Resource,
    index: u32,
    actual: u32,
    expected: u32,
    (sync, access): (u32, u32),
) -> Option<Texture> {
    // NONE starts a new execution scope, or is widened on the consumer too.
    let (sync, access) = if sync == SYNC_NONE { (SYNC_ALL, ACCESS_COMMON) } else { (sync, access) };
    (actual != expected && generic_read(actual) && generic_read(expected)).then(|| Texture {
        sync: [SYNC_ALL, sync],
        access: [ACCESS_COMMON, access],
        layout: [actual, expected],
        resource: texture.as_raw(),
        sub: [index, 0, 0, 0, 0, 0],
        flags: 0,
    })
}

/// Visit just the flattened indices covered by a host barrier in plane order.
pub(crate) fn for_subresources(shape: [u32; 3], sub: [u32; 6], mut visit: impl FnMut(u32)) {
    let [mips, slices, planes] = shape;
    let Some(total) = mips.checked_mul(slices).and_then(|n| n.checked_mul(planes)) else {
        return;
    };
    if sub[1] == 0 {
        if sub[0] == u32::MAX {
            (0..total).for_each(visit);
        } else if sub[0] < total {
            visit(sub[0]);
        }
        return;
    }
    let range = |at: usize, limit| sub[at]..sub[at].saturating_add(sub[at + 1]).min(limit);
    for plane in range(4, planes) {
        for slice in range(2, slices) {
            for mip in range(0, mips) {
                visit((plane * slices + slice) * mips + mip);
            }
        }
    }
}

/// Every subresource of a texture, as a barrier's range.
pub(crate) const WHOLE: [u32; 6] = [ALL_SUBRESOURCES, 0, 0, 0, 0, 0];

/// The title layouts in which the title writes a texture (target,
/// unordered access, depth write, copy and resolve destination, the direct
/// queue's of these): a list whose entry takes a texture to one names it
/// as written for the order between the host queues
/// (`crate::host::HostList::stated_batch`).
fn written_layout(layout: u32) -> bool {
    matches!(layout, 2 | 3 | 4 | 8 | 10 | 20 | 23)
}

/// Whether `layout` is a read-only (or common) host layout, used when checking
/// if a texture's last submitted layout already reflects a read state.
pub(crate) fn is_read_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_COMMON
            | LAYOUT_GENERIC_READ
            | LAYOUT_DEPTH_STENCIL_READ
            | LAYOUT_SHADER_RESOURCE
            | LAYOUT_COPY_SOURCE
            | LAYOUT_RESOLVE_SOURCE
            | LAYOUT_SHADING_RATE_SOURCE
            | 18
            | LAYOUT_DIRECT_GENERIC_READ
            | 21
            | 22
    )
}

/// One side of a title texture entry on the host: the layout, access and
/// sync of the title's `(layout, access, sync)` (the module's notes say why
/// each). `depth_unordered`: the texture is a depth texture the title also
/// asks unordered access for.
fn side(layout: u32, access: u32, sync: u32, depth_unordered: bool) -> (u32, u32, u32) {
    // (ALL names every stage: no other bit goes with it. NONE goes with no
    // access.)
    let with_copy = |sync: u32| if sync & SYNC_ALL != 0 || sync == SYNC_NONE { sync } else { sync | SYNC_COPY };
    let (layout, access, sync) = match layout {
        LAYOUT_DISPLAYED => (LAYOUT_COMMON, ACCESS_COMMON, SYNC_ALL),
        LAYOUT_UNORDERED_ACCESS if depth_unordered => {
            if access == ACCESS_NO_ACCESS {
                (LAYOUT_COMMON, access, sync)
            } else {
                (LAYOUT_COMMON, ACCESS_COMMON, with_copy(sync))
            }
        }
        LAYOUT_SHADER_RESOURCE | LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => {
            let layout = if layout == LAYOUT_SHADER_RESOURCE { LAYOUT_GENERIC_READ } else { layout };
            if access != ACCESS_NO_ACCESS && access & ACCESS_SHADER_RESOURCE != 0 {
                (layout, access | ACCESS_COPY_SOURCE, with_copy(sync))
            } else {
                (layout, access, sync)
            }
        }
        _ => (layout, access, sync),
    };
    // The enhanced-barrier spec requires NONE to pair with NO_ACCESS and
    // ALL to stand alone. Widen malformed title scopes conservatively.
    let sync = if sync & SYNC_ALL != 0 || (sync == SYNC_NONE && access != ACCESS_NO_ACCESS) {
        SYNC_ALL
    } else {
        sync
    };
    (layout, access, sync)
}

/// The after-side of a title texture entry on the host.
///
/// `SyncAfter = NONE` forbids even a copy of the subresource later in the
/// same `ExecuteCommandLists` call (Debug Layer ID 1417). Submission cuts can
/// separate lists, not commands already recorded in one list: for example,
/// [`title_groups`] records a depth-to-UAV twin copy *after* the title's
/// barrier, reading the original depth texture. Keep a defined destination
/// accessible to such work. Do not turn an UNDEFINED discard into an access.
/// Return the terminal bit separately: allowing an in-list copy must not
/// allow a later list to reuse this texture in the same execution scope.
fn after_side(layout: u32, access: u32, sync: u32, depth_unordered: bool) -> ((u32, u32, u32), bool) {
    let (layout, access, sync) = side(layout, access, sync, depth_unordered);
    let terminal = sync == SYNC_NONE;
    let native = if layout != LAYOUT_UNDEFINED && terminal {
        (layout, ACCESS_COMMON, SYNC_ALL)
    } else {
        (layout, access, sync)
    };
    (native, terminal)
}

/// Whether the next list must start a new `ExecuteCommandLists` call (Debug
/// Layer ID 1417). Each entry names a host copy and its before/after NONE
/// sides; an ordinary access has neither. Compare the whole list against
/// the *previous* lists before adding any of its own accesses. Texture uses
/// need not specify a subresource, so the cut is conservative per host copy.
/// The new scope remembers every access, including a read with no barrier.
pub(crate) fn scope_cut(
    scope: &mut std::collections::HashMap<usize, bool, impl std::hash::BuildHasher>,
    named: impl IntoIterator<Item = (usize, bool, bool), IntoIter: Clone>,
) -> bool {
    let named = named.into_iter();
    let cut = named.clone().any(|(t, before_none, _)| scope.get(&t).is_some_and(|after_none| *after_none || before_none));
    if cut {
        scope.clear();
    }
    for (t, _, after_none) in named {
        *scope.entry(t).or_insert(false) |= after_none;
    }
    cut
}

/// The layout a title texture's host texture is made in for the layout the
/// title creates it with ([`side`]'s; a texture the title creates in no
/// layout, a member of its alias pool, in the common one: the first
/// barrier that names it leaves UNDEFINED, which any layout may be left
/// as).
pub(crate) fn made_in(layout: u32, depth_unordered: bool) -> u32 {
    match side(layout, ACCESS_COMMON, SYNC_ALL, depth_unordered).0 {
        LAYOUT_UNDEFINED => LAYOUT_COMMON,
        layout => layout,
    }
}

/// Whether shaders may write a texture in `layout` as unordered access: the
/// unordered access layouts (any queue's, the direct and the compute
/// queue's) and the two queues' common ones.
pub(crate) fn writes_unordered(layout: u32) -> bool {
    const DIRECT_COMMON: u32 = 18;
    const COMPUTE_COMMON: u32 = 24;
    const COMPUTE_UNORDERED_ACCESS: u32 = 26;
    matches!(
        layout,
        LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS | DIRECT_COMMON | COMPUTE_COMMON | COMPUTE_UNORDERED_ACCESS
    )
}

/// A legacy resource state the title creates a texture in, as the layout
/// the enhanced barriers specification gives a texture created in it.
pub(crate) fn state_layout(state: u32) -> u32 {
    match crate::host::texture_state(state) {
        0 => LAYOUT_COMMON,
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        0x20 => LAYOUT_DEPTH_STENCIL_READ,
        0x40 | 0x80 | 0xc0 => LAYOUT_SHADER_RESOURCE,
        0x400 => LAYOUT_COPY_DEST,
        0x800 => LAYOUT_COPY_SOURCE,
        0x1000 => LAYOUT_RESOLVE_DEST,
        0x2000 => LAYOUT_RESOLVE_SOURCE,
        0x100_0000 => LAYOUT_SHADING_RATE_SOURCE,
        // Several read states together: with the depth read, the direct
        // queue's (every host queue is one), which holds it.
        state if state & 0x20 != 0 => LAYOUT_DIRECT_GENERIC_READ,
        _ => LAYOUT_GENERIC_READ,
    }
}

/// Whether a texture in host layout `layout` may be used with `access`
/// (one of COPY_SOURCE, COPY_DEST, SHADER_RESOURCE) with no change of
/// layout, by the specification's table of the accesses each layout is
/// compatible with.
fn holds(layout: u32, access: u32) -> bool {
    match access {
        ACCESS_SHADER_RESOURCE => matches!(layout, 0 | 1 | 6 | 18 | 19 | 21),
        ACCESS_COPY_SOURCE => matches!(layout, 0 | 1 | 7 | 18 | 19 | 22),
        ACCESS_COPY_DEST => matches!(layout, 0 | 8 | 18 | 23),
        _ => false,
    }
}

/// The texture barriers that take host texture `texture` of a title
/// texture, at a submission (ahead of or behind its lists: the layouts it
/// has are those of the lists submitted, `HostTexture::layouts`), to a
/// layout in which a list of the layer's may use it with `access`
/// ([`ACCESS_COPY_SOURCE`], [`ACCESS_COPY_DEST`] or, for a shader of the
/// layer's that reads it, [`ACCESS_SHADER_RESOURCE`]), and those that take
/// it back: none for a subresource whose layout holds the access. One in
/// no layout (the title's last barrier left it UNDEFINED) is taken from
/// and back to UNDEFINED with no access, as the specification asks.
pub(crate) fn bracket(texture: &crate::resource::HostTexture, access: u32) -> (Vec<Texture>, Vec<Texture>) {
    let (there, back, _) = bracket_for_queue(texture, access);
    (there, back)
}

/// [`bracket`], and whether a compute list can use the texture in the layouts it has, those that
/// need no barrier too (`crate::queues::native`).
pub(crate) fn bracket_for_queue(texture: &crate::resource::HostTexture, access: u32) -> (Vec<Texture>, Vec<Texture>, bool) {
    let mut there = Vec::new();
    let mut back = Vec::new();
    let mut on_compute = true;
    for (sub, layout) in texture.layouts() {
        on_compute &= compute::every_queue(layout);
        if holds(layout, access) {
            continue;
        }
        let [to, from] = around(&texture.texture, sub, layout, access);
        there.push(to);
        back.push(from);
    }
    #[cfg(feature = "diagnostics")]
    stats::add(stats::BRACKETS, there.len() as u64);
    (there, back, on_compute)
}

/// Whether the barriers `back` of a [`bracket`] of a texture with `ranges` ranges of layouts put
/// every range's writes behind a barrier that lets later work of the same `ExecuteCommandLists`
/// call use it (`crate::sendjoin::Leaves`): not where a range needed no barrier (its layout held the
/// access), nor where one goes back to UNDEFINED, which ends with no sync.
pub(crate) fn bracket_settles(ranges: usize, back: &[Texture]) -> bool {
    ranges != 0 && back.len() == ranges && back.iter().all(|b| b.sync[1] != SYNC_NONE)
}

/// [`bracket`]'s barriers for a texture whose subresource ranges are in `layouts`.
pub(crate) fn bracket_known(texture: &ID3D12Resource, layouts: &[([u32; 6], u32)], access: u32) -> (Vec<Texture>, Vec<Texture>) {
    let away = layouts.iter().filter(|(_, layout)| !holds(*layout, access));
    away.map(|(sub, layout)| <(Texture, Texture)>::from(around(texture, *sub, *layout, access))).unzip()
}

/// The two barriers that take the subresources `sub` of `texture` from
/// `layout` to the layout of `access` ([`ACCESS_COPY_SOURCE`],
/// [`ACCESS_COPY_DEST`] or [`ACCESS_SHADER_RESOURCE`]) and back.
pub(crate) fn around(texture: &ID3D12Resource, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    use windows::core::Interface;
    let (to, used) = match access {
        ACCESS_COPY_DEST => (LAYOUT_COPY_DEST, SYNC_COPY),
        ACCESS_SHADER_RESOURCE => (LAYOUT_SHADER_RESOURCE, SYNC_ALL_SHADING),
        _ => (LAYOUT_COPY_SOURCE, SYNC_COPY),
    };
    let resource = texture.as_raw();
    // (UNDEFINED holds no access, and is left and entered with no sync.
    // SHADER_RESOURCE / DIRECT_QUEUE_SHADER_RESOURCE only allow shader reads,
    // so narrow both sync and access.)
    let (sync, held) = match layout {
        LAYOUT_UNDEFINED => (SYNC_NONE, ACCESS_NO_ACCESS),
        _ => (SYNC_ALL, ACCESS_COMMON),
    };
    [
        Texture { sync: [sync, used], access: [held, access], layout: [layout, to], resource, sub, flags: 0 },
        Texture { sync: [used, sync], access: [access, held], layout: [to, layout], resource, sub, flags: 0 },
    ]
}

/// The two barriers that take the subresources `sub` of `texture` from `layout`, one of the direct
/// queue's own, to the layout of every queue in which a compute shader reads it (or with `write`
/// writes it), and back (`crate::rr::queue`).
pub(crate) fn to_every_queue(texture: &ID3D12Resource, sub: [u32; 6], layout: u32, write: bool) -> [Texture; 2] {
    use windows::core::Interface;
    let (to, access) =
        if write { (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS) } else { (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE) };
    let resource = texture.as_raw();
    let (here, there) = ((SYNC_ALL, ACCESS_COMMON, layout), (SYNC_COMPUTE_SHADING, access, to));
    [(here, there), (there, here)].map(|(a, b)| Texture {
        sync: [a.0, b.0],
        access: [a.1, b.1],
        layout: [a.2, b.2],
        resource,
        sub,
        flags: 0,
    })
}

/// Transitions all subresources of a `LAYOUT_SHADER_RESOURCE` texture into
/// `LAYOUT_UNORDERED_ACCESS` for compute writes and back to `LAYOUT_SHADER_RESOURCE`.
pub(crate) fn srv_to_uav_around(texture: &ID3D12Resource) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.as_raw();
    let sub = [u32::MAX, 0, 0, 0, 0, 0];
    [
        Texture {
            sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
            resource,
            sub,
            flags: 0,
        },
        Texture {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            resource,
            sub,
            flags: 0,
        },
    ]
}
/// Diagnostics (the pass recorder's and the capture's copies inside a
/// title list): the two barriers around a copy out of the first
/// subresource of title texture `texture` where a command of the title's
/// in the list just used it with legacy state `last`
/// (`crate::host::HostList::last_use`), by the layout that use needs: a
/// target's, an unordered access view's, a written depth plane's, or a
/// shader resource.
#[cfg(feature = "diagnostics")]
pub(crate) fn read_first(texture: &ID3D12Resource, last: u32, depth: bool) -> Option<[Texture; 2]> {
    let layout = match last {
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 if !depth => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        _ => return None,
    };
    Some(around(texture, [0, 0, 0, 0, 0, 0], layout, ACCESS_COPY_SOURCE))
}

/// One `Barrier` call of the texture barriers `barriers` into `list`, a
/// list of the layer's own (nothing for none).
pub(crate) fn record_textures(list: &ID3D12GraphicsCommandList, barriers: &[Texture]) {
    if barriers.is_empty() {
        return;
    }
    match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => record(&list7, &[], &[], barriers),
        Err(e) => crate::host::fail(format_args!("a host list is no ID3D12GraphicsCommandList7 ({e})")),
    }
}

/// The stores after this point of `list`, a list of the layer's own, wait for the copies before it
/// (`crate::readpixels`: a copy out of a buffer shaders go on writing).
pub(crate) fn copies_before_stores(list: &ID3D12GraphicsCommandList) {
    let global = Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_SOURCE, ACCESS_COMMON] };
    match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => record(&list7, &[global], &[], &[]),
        Err(e) => crate::host::fail(format_args!("a host list is no ID3D12GraphicsCommandList7 ({e})")),
    }
}

/// DC-NATIVE-3: a native program's prepass wrote a region of the constants ring `buffer` as
/// unordered access (compute); the program that follows reads it as constants (compute). One
/// buffer barrier: the order and the visibility of the prepass's writes to the constant reads.
/// It names the WHOLE buffer: a buffer barrier's `Offset` must be 0 and its `Size` the buffer's
/// or `UINT64_MAX` (D3D12_BUFFER_BARRIER). The first form named the region alone (offset = the
/// region's, size 4096 of a 16 MiB ring): a list with it does not close (E_INVALIDARG; the
/// `LARP_NATIVE_8BBCBDA6=1` launches of 12-12; `constants_tests` plants that form on the card).
/// So the access it leaves is the whole ring's, and [`constants_read`] takes it back after the
/// program's last dispatch, before another prepass of the list writes another region.
pub(crate) fn written_for_constants(list: &crate::host::HostList, buffer: &ID3D12Resource) {
    list.noted(crate::emptylists::BARRIER);
    record(&list.list7, &[], &[constants(buffer.as_raw(), None, false)], &[]);
}

/// The program that read the constants of [`written_for_constants`] has been recorded: the ring is
/// unordered access again (what the next prepass writes it as).
pub(crate) fn constants_read(list: &crate::host::HostList, buffer: &ID3D12Resource) {
    list.noted(crate::emptylists::BARRIER);
    record(&list.list7, &[], &[constants(buffer.as_raw(), None, true)], &[]);
}

/// The constants ring's barrier: written (unordered access) to read (constants), or `back`.
/// `region`: `None` the whole buffer (what is recorded); `Some((offset, size))` the first form,
/// kept for the test that plants it.
fn constants(resource: *mut core::ffi::c_void, region: Option<(u64, u64)>, back: bool) -> Buffer {
    let (offset, size) = region.unwrap_or((0, u64::MAX));
    let access = if back { [ACCESS_CONSTANT_BUFFER, ACCESS_UNORDERED_ACCESS] } else { [ACCESS_UNORDERED_ACCESS, ACCESS_CONSTANT_BUFFER] };
    Buffer { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access, resource, offset, size }
}

/// The barriers that take the whole of a depth texture from the common
/// layout to DEPTH_STENCIL_WRITE and back: around the pass that draws a
/// depth plane's twin into the plane (`crate::host::HostList::twin_out`),
/// where an entry takes the whole texture out of UNORDERED_ACCESS.
pub(crate) fn depth_written(texture: &crate::resource::HostTexture) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.texture.as_raw();
    let (common, write) = (LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE);
    [
        Texture {
            sync: [SYNC_ALL, SYNC_DEPTH_STENCIL],
            access: [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_WRITE],
            layout: [common, write],
            resource,
            sub: WHOLE,
            flags: 0,
        },
        Texture {
            sync: [SYNC_DEPTH_STENCIL, SYNC_ALL],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
            layout: [write, common],
            resource,
            sub: WHOLE,
            flags: 0,
        },
    ]
}

/// A global barrier: sync before and after, access before and after
/// (`D3D12_GLOBAL_BARRIER`'s layout).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Global {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
}

/// What a group of an unknown type or an entry with a value outside the
/// title's mappings becomes: everything before, everything after.
pub(crate) const FULL: Global = Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] };

impl Global {
    /// Whether what follows it reads indirect arguments behind it: SyncAfter
    /// covers execute-indirect and AccessAfter names indirect arguments or
    /// any access (the test vkd3d-proton makes,
    /// `d3d12_barrier_invalidates_indirect_arguments`).
    pub(crate) fn orders_indirect(&self) -> bool {
        self.sync[1] & (SYNC_ALL | SYNC_EXECUTE_INDIRECT) != 0
            && (self.access[1] == ACCESS_COMMON || self.access[1] & ACCESS_INDIRECT_ARGUMENT != 0)
    }

    /// Whether D3D12 takes its access pair in a global barrier. A global
    /// barrier changes no texture's layout, so it "may not be used in
    /// transitions that otherwise would require a layout change"
    /// (Microsoft's D3D12EnhancedBarriers.md, "Global Barriers"; the debug
    /// layer's id 1331, and the list does not close): the accesses a
    /// texture can be given, before and after together, must be ones a
    /// single layout allows ([`LAYOUTS`]; that this is the runtime's test
    /// is read from its two refusals, DEPTH_STENCIL_WRITE to
    /// SHADER_RESOURCE and the rule for COMMON, not from the
    /// specification). Any access before (COMMON) goes with any after
    /// alone, and NO_ACCESS is no global barrier's.
    pub(crate) fn global_takes(&self) -> bool {
        let [before, after] = self.access;
        if before == ACCESS_NO_ACCESS || after == ACCESS_NO_ACCESS {
            return false;
        }
        // NO_ACCESS joined with other bits is no valid access (debug layer id 1332).
        if (before | after) & ACCESS_NO_ACCESS != 0 {
            return false;
        }
        if before == ACCESS_COMMON {
            return after == ACCESS_COMMON;
        }
        let all_textures = LAYOUTS.iter().fold(0, |all, l| all | l);
        if after == ACCESS_COMMON {
            return (before & all_textures) & !LAYOUTS[0] == 0;
        }
        let textures = (before | after) & all_textures;
        LAYOUTS.iter().any(|layout| textures & !layout == 0)
    }

    /// Whether its values are in the image of the title's mappings.
    fn known(&self) -> bool {
        let access = |a: u32| a == ACCESS_NO_ACCESS || a & !ACCESS_IMAGE == 0;
        self.sync.iter().all(|&s| s & !SYNC_IMAGE == 0) && self.access.iter().all(|&a| access(a))
    }

    /// Whether `self` orders every stage and access `other` does, as a
    /// global barrier of the same `Barrier` call (
    /// DropItLikeItsHot after uwutaube's PR #272): its syncs cover `other`'s
    /// (ALL covers any; DRAW and ALL_SHADING their stages; NONE is covered
    /// by any) and its accesses `other`'s (NO_ACCESS is covered by any;
    /// COMMON covers the accesses of the common layout and of buffers, not
    /// render-target, depth, resolve or acceleration structure accesses;
    /// others by their bits). NON_PIXEL_SHADING is covered only by itself
    /// or ALL (kept: the stricter reading).
    pub(crate) fn subsumes(&self, other: &Self) -> bool {
        const SYNC_DRAW: u32 = 0x2;
        const SYNC_VERTEX_SHADING: u32 = 0x8;
        const SYNC_PIXEL_SHADING: u32 = 0x10;
        const SYNC_RENDER_TARGET: u32 = 0x40;
        fn expand(s: u32) -> u32 {
            let mut out = s;
            if out & SYNC_DRAW != 0 {
                out |= SYNC_INDEX_INPUT | SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_DEPTH_STENCIL | SYNC_RENDER_TARGET;
            }
            if out & SYNC_ALL_SHADING != 0 {
                out |= SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
            }
            out
        }
        fn sync_covers(a: u32, b: u32) -> bool {
            if a & SYNC_ALL != 0 || b == SYNC_NONE {
                return true;
            }
            let (ea, eb) = (expand(a), expand(b));
            ea & eb == eb
        }
        fn access_covers(a: u32, b: u32) -> bool {
            if b == ACCESS_NO_ACCESS {
                return true;
            }
            if a == ACCESS_NO_ACCESS {
                return false;
            }
            if a == ACCESS_COMMON {
                // (the texture accesses of layouts other than the common one, and the
                // acceleration structures', which COMMON does not name)
                const ALL_TEX: u32 = LAYOUTS[0] | LAYOUTS[1] | LAYOUTS[2] | LAYOUTS[3] | LAYOUTS[4];
                const NOT_COMMON: u32 = (ALL_TEX & !LAYOUTS[0]) | ACCESS_RTAS_READ | ACCESS_RTAS_WRITE;
                return b & NOT_COMMON == 0;
            }
            if b == ACCESS_COMMON {
                return false;
            }
            a & b == b
        }
        sync_covers(self.sync[0], other.sync[0])
            && sync_covers(self.sync[1], other.sync[1])
            && access_covers(self.access[0], other.access[0])
            && access_covers(self.access[1], other.access[1])
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn text(&self) -> String {
        format!(
            "sync {}>{} access {}>{}",
            sync_name(self.sync[0]),
            sync_name(self.sync[1]),
            access_name(self.access[0]),
            access_name(self.access[1])
        )
    }
}

#[cfg(feature = "diagnostics")]
const SYNC_NAMES: [(u32, &str); 19] = [
    (0x1, "ALL"),
    (0x2, "DRAW"),
    (0x4, "INDEX_INPUT"),
    (0x8, "VERTEX_SHADING"),
    (0x10, "PIXEL_SHADING"),
    (0x20, "DEPTH_STENCIL"),
    (0x40, "RENDER_TARGET"),
    (0x80, "COMPUTE_SHADING"),
    (0x100, "RAYTRACING"),
    (0x200, "COPY"),
    (0x400, "RESOLVE"),
    (0x800, "EXECUTE_INDIRECT"),
    (0x1000, "ALL_SHADING"),
    (0x2000, "NON_PIXEL_SHADING"),
    (0x4000, "EMIT_RTAS_POSTBUILD_INFO"),
    (0x8000, "CLEAR_UAV"),
    (0x80_0000, "BUILD_RTAS"),
    (0x100_0000, "COPY_RTAS"),
    (0x8000_0000, "SPLIT"),
];

#[cfg(feature = "diagnostics")]
const ACCESS_NAMES: [(u32, &str); 18] = [
    (0x1, "VERTEX_BUFFER"),
    (0x2, "CONSTANT_BUFFER"),
    (0x4, "INDEX_BUFFER"),
    (0x8, "RENDER_TARGET"),
    (0x10, "UNORDERED_ACCESS"),
    (0x20, "DEPTH_STENCIL_WRITE"),
    (0x40, "DEPTH_STENCIL_READ"),
    (0x80, "SHADER_RESOURCE"),
    (0x100, "STREAM_OUTPUT"),
    (0x200, "INDIRECT_ARGUMENT"),
    (0x400, "COPY_DEST"),
    (0x800, "COPY_SOURCE"),
    (0x1000, "RESOLVE_DEST"),
    (0x2000, "RESOLVE_SOURCE"),
    (0x4000, "RTAS_READ"),
    (0x8000, "RTAS_WRITE"),
    (0x1_0000, "SHADING_RATE_SOURCE"),
    (0x8000_0000, "NO_ACCESS"),
];

/// The names of the bits of `value`, joined by `|`; bits without a name in
/// hex; `zero` for none.
#[cfg(feature = "diagnostics")]
fn bit_names(value: u32, names: &[(u32, &str)], zero: &str) -> String {
    if value == 0 {
        return zero.to_owned();
    }
    let mut text = String::new();
    let mut left = value;
    for &(bit, name) in names {
        if value & bit != 0 {
            if !text.is_empty() {
                text.push('|');
            }
            text.push_str(name);
            left &= !bit;
        }
    }
    if left != 0 {
        if !text.is_empty() {
            text.push('|');
        }
        text.push_str(&format!("{left:#x}"));
    }
    text
}

#[cfg(feature = "diagnostics")]
fn sync_name(sync: u32) -> String {
    bit_names(sync, &SYNC_NAMES, "NONE")
}

#[cfg(feature = "diagnostics")]
fn access_name(access: u32) -> String {
    bit_names(access, &ACCESS_NAMES, "COMMON")
}

#[cfg(feature = "diagnostics")]
fn layout_name(layout: u32) -> String {
    if layout == u32::MAX { "UNDEFINED".to_owned() } else { layout.to_string() }
}

/// What a title call states, read.
#[derive(Default)]
pub(crate) struct Read {
    /// Entries kept, as global barriers, in the title's order.
    pub(crate) kept: Vec<Global>,
    /// Entries dropped: SyncBefore NONE; SyncAfter NONE (SyncBefore not).
    pub(crate) dropped: [u32; 2],
    /// Buffer entries left out because they order nothing
    /// (`LARP_NARROW_BARRIERS=groups`, [`crate::narrow`]).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) narrowed: u32,
    /// Whether a kept entry orders execute-indirect after it
    /// ([`Global::orders_indirect`]).
    pub(crate) orders_indirect: bool,
    /// Kept entries given the clamp's read ([`Read::widen`]).
    widened: u32,
    /// Kept entries given any access ([`Read::host_access`]).
    any_access: u32,
    /// The call's texture entries as barriers on the host textures, in the
    /// title's order ([`Read::texture`]), and the host textures they
    /// borrow.
    textures: Vec<Texture>,
    /// Depth read layouts bridged ahead of the entry at each place
    /// ([`read_bridge`], `HostList::stated_batch`).
    repairs: Vec<(usize, Texture)>,
    copies: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    /// Per texture barrier: its copy, whether the title may write it in
    /// the new layout (or the layer gives it zeros there), and whether a
    /// later list must start a new scope before naming it again
    /// ([`crate::host::HostList::stated_batch`]).
    says: Vec<(usize, bool, bool)>,
    /// The entries that take a depth texture with a colour twin into
    /// UNORDERED_ACCESS (true) or out of it: the texture's place in
    /// `copies`, its twin and the entry's subresource range. The twin is
    /// given what the depth texture holds behind the first kind, the depth
    /// texture what the twin holds ahead of the second (not where the
    /// other layout is UNDEFINED: nothing is held).
    invalidates_twin: bool,
    twins: Vec<(bool, usize, std::sync::Arc<crate::resource::Twin>, [u32; 6])>,
    /// Texture entries whose texture has no host texture (the host refused
    /// it): not passed.
    refused: u32,
    /// Buffer entries named as host buffer barriers by the narrowing
    /// (`LARP_SCHED_NARROW`, [`name_buffer`]), in the title's order. Empty
    /// when the narrowing is off: every kept buffer entry is a global barrier.
    buffers: Vec<Buffer>,
    /// Census (`LARP_SCHED_CENSUS`): the title-address range each buffer entry
    /// names, for the per-resource dependency reconstruction
    /// (`crate::sched::classify_buffer_barriers`). Empty when the census is off.
    dep_buffers: Vec<(u64, u64)>,
    /// Census: the title texture resource each texture entry names
    /// (`crate::sched::classify_texture_barrier`). Empty when the census is off.
    dep_textures: Vec<u64>,
    /// Census tally (`LARP_SCHED_CENSUS`): buffer and texture entries read,
    /// and entries made [`FULL`] (an unknown group or value).
    buffer_entries: u32,
    texture_entries: u32,
    full: u32,
    /// The places in `textures` of the entries whose texture is
    /// [`Taken::Cleared`]: each is recorded first as a barrier to
    /// RENDER_TARGET, its subresources cleared to zero, then taken on to the
    /// layout the title named ([`title_groups`]).
    zeroed: Vec<usize>,
    /// As `zeroed`, of those that are [`Taken::Copied`]: recorded as the
    /// title states them, the zeros copied in behind ([`copied_batch`]).
    copied: Vec<usize>,
    /// The call is on a direct list, the only kind a target can be cleared
    /// on.
    direct: bool,
    /// Diagnostics: what the call's texture entries that name a whole
    /// texture state of its layout, one entry a texture in the title's
    /// order: the resource and the layout its last entry goes to; and the
    /// textures of the entries that name a range ([`stated`]).
    #[cfg(feature = "diagnostics")]
    told: Vec<(usize, u32)>,
    #[cfg(feature = "diagnostics")]
    ranged_named: Vec<usize>,
}

/// The host buffer barrier a title buffer entry names when the narrowing is
/// on (`LARP_SCHED_NARROW`): the fed graphics heap's one card buffer holds
/// every title buffer inside it (`crate::heapfeed`, "another title buffer
/// inside the heap shares its copy"), so a buffer whose whole range lies in
/// the fed heap is named on that card resource at its translated offset, with
/// the title's sync and access unchanged. `None` when the buffer is not in the
/// fed heap (its bytes may live in several host copies: the global barrier
/// stays), the card buffer is not made, or the range escapes the buffer. The
/// ordering edge (sync) is never narrowed; only the access scope is, from
/// every resource to this range (GX-A5 kept). A fed-heap buffer with a second
/// host alias outside the fed copy is not audited here (U_Lim): the differential
/// test, the planted uncovered case and the default-off switch are the observers.
fn name_buffer(r: &BufferRecord) -> Option<Buffer> {
    use windows::core::Interface;
    let title = r.resource as crate::object::This;
    if title.is_null() {
        return None;
    }
    let (data, size) = crate::resource::buffer_bytes(title)?;
    let data = data as u64;
    // The whole title buffer lies in the fed heap: one host card buffer holds it.
    crate::heapfeed::copy_holding(data, size)?;
    let (card, start, len) = crate::heapfeed::card_buffer()?;
    if data < start || data.saturating_add(size) > start.saturating_add(len) {
        return None;
    }
    let eff = if r.size == 0 { size.saturating_sub(r.offset) } else { r.size };
    if r.offset.saturating_add(eff) > size {
        return None;
    }
    Some(Buffer {
        sync: r.sync,
        access: r.access,
        resource: card.as_raw(),
        offset: (data - start) + r.offset,
        size: eff,
    })
}

/// The groups of a title call `(count, groups)`, read into `read` (emptied
/// first). A group of an unknown type or with a record count outside
/// 1..=1024, a call of more than 256 groups, and an entry with a value
/// outside the title's mappings, become [`FULL`] (counted).
pub(crate) fn read(count: u32, groups: *const u8, read: &mut Read) {
    read.kept.clear();
    read.dropped = [0; 2];
    read.narrowed = 0;
    read.orders_indirect = false;
    read.widened = 0;
    read.any_access = 0;
    read.textures.clear();
    read.copies.clear();
    read.repairs.clear();
    read.says.clear();
    read.invalidates_twin = false;
    read.twins.clear();
    read.refused = 0;
    read.buffers.clear();
    read.dep_buffers.clear();
    read.dep_textures.clear();
    read.buffer_entries = 0;
    read.texture_entries = 0;
    read.full = 0;
    read.zeroed.clear();
    read.copied.clear();
    #[cfg(feature = "diagnostics")]
    {
        read.told.clear();
        read.ranged_named.clear();
    }
    if groups.is_null() || count > MOST_GROUPS {
        #[cfg(feature = "diagnostics")]
        stats::add(stats::UNKNOWN_GROUPS, 1);
        read.full += 1;
        read.keep(FULL);
    } else {
        // SAFETY: the title passes `count` groups.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        #[cfg(feature = "diagnostics")]
        let track_layouts = crate::copystat::deep_checks();
        #[cfg(feature = "diagnostics")]
        let mut details = track_layouts.then(|| {
            // Lock order: pairs before objects.
            let pairs = stats::PAIRS.lock().unwrap_or_else(|e| e.into_inner());
            let objects = stats::OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
            (pairs, objects)
        });
        #[cfg(feature = "diagnostics")]
        let mut details = details.as_mut().map(|(pairs, objects)| {
            (pairs.get_or_insert_with(Default::default), objects.get_or_insert_with(Default::default))
        });
        for group in groups {
            if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS {
                #[cfg(feature = "diagnostics")]
                stats::add(stats::UNKNOWN_GROUPS, 1);
                read.full += 1;
                read.keep(FULL);
                continue;
            }
            match group.kind {
                GROUP_BUFFER => {
                    // SAFETY: the group holds `count` buffer barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::BUFFER_ENTRIES, u64::from(group.count));
                    read.buffer_entries += group.count;
                    for r in records {
                        let g = Global { sync: r.sync, access: r.access };
                        #[cfg(feature = "diagnostics")]
                        if let Some((pairs, objects)) = &mut details {
                            *pairs.entry(g).or_insert(0) += 1;
                            *objects.entry(r.resource).or_insert(0) += 1;
                        }
                        if crate::sched::census_on() {
                            crate::sched::note_pair(r.sync, r.access);
                            // The title-address range this entry names, for the
                            // per-resource dependency reconstruction (the same
                            // `buffer_bytes` base `crate::draw` census keys use).
                            let title = r.resource as crate::object::This;
                            if !title.is_null()
                                && let Some((data, size)) = crate::resource::buffer_bytes(title)
                            {
                                let data = data as u64;
                                let eff = if r.size == 0 { size.saturating_sub(r.offset) } else { r.size };
                                let start = data.saturating_add(r.offset);
                                let end = start.saturating_add(eff);
                                if end > start {
                                    read.dep_buffers.push((start, end));
                                }
                            }
                        }
                        // `LARP_NARROW_BARRIERS=groups`: an entry between two reads orders nothing.
                        if g.known() && crate::narrow::skip_buffer_entry(g.sync, g.access) {
                            read.narrowed += 1;
                            continue;
                        }
                        // The narrowing: a kept entry whose buffer the fed heap's
                        // one card resource holds becomes a resource barrier with the
                        // title's sync/access; everything else stays a global barrier.
                        if crate::sched::narrow_on()
                            && g.known()
                            && g.sync[0] != SYNC_NONE
                            && g.sync[1] != SYNC_NONE
                            && let Some(b) = name_buffer(r)
                        {
                            read.orders_indirect |= g.orders_indirect();
                            read.buffers.push(b);
                            continue;
                        }
                        read.take(g);
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: the group holds `count` texture barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::TEXTURE_ENTRIES, u64::from(group.count));
                    read.texture_entries += group.count;
                    for r in records {
                        if crate::sched::census_on() {
                            crate::sched::note_pair(r.sync, r.access);
                            read.dep_textures.push(r.resource as u64);
                        }
                        #[cfg(feature = "diagnostics")]
                        if let Some((pairs, _)) = &mut details {
                            *pairs.entry(Global { sync: r.sync, access: r.access }).or_insert(0) += 1;
                            if r.sub[1] != 0 || r.sub[0] != ALL_SUBRESOURCES {
                                read.ranged_named.push(r.resource);
                            } else if let Some(t) = read.told.iter_mut().find(|t| t.0 == r.resource) {
                                t.1 = r.layout[1];
                            } else {
                                read.told.push((r.resource, r.layout[1]));
                            }
                        }
                        read.invalidates_twin |= r.flags & 1 != 0 || r.layout.contains(&LAYOUT_UNDEFINED);
                        read.texture(r);
                    }
                }
                _ => {
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::UNKNOWN_GROUPS, 1);
                    read.full += 1;
                    read.keep(FULL);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        stats::add(stats::PASSED, read.kept.len() as u64);
        stats::add(stats::DROPPED_BEFORE, u64::from(read.dropped[0]));
        stats::add(stats::DROPPED_AFTER, u64::from(read.dropped[1]));
        stats::add(stats::CALLS, 1);
        stats::add(stats::TEXTURES_PASSED, read.textures.len() as u64);
        stats::add(stats::TEXTURES_REFUSED, u64::from(read.refused));
        if read.kept.is_empty() && read.textures.is_empty() {
            stats::add(stats::EMPTY_CALLS, 1);
        }
        if read.orders_indirect {
            stats::add(stats::CALLS_ORDERING_INDIRECT, 1);
        }
    }
}

impl Read {
    /// The kept entries that order execute-indirect after them also order
    /// the clamp's read of the record, a compute shader's (`crate::indirect`)
    /// that stands between them and the fetch: SyncAfter EXECUTE_INDIRECT gets
    /// COMPUTE_SHADING, AccessAfter INDIRECT_ARGUMENT gets SHADER_RESOURCE.
    /// (vkd3d-proton's mapping of the two has both already; D3D12 does not
    /// promise it.)
    fn widen(&mut self) {
        for g in &mut self.kept {
            let before = *g;
            if g.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
                g.sync[1] |= SYNC_COMPUTE_SHADING;
            }
            if g.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                g.access[1] |= ACCESS_SHADER_RESOURCE;
            }
            self.widened += u32::from(*g != before);
        }
        // The narrowing's buffer barriers order the clamp's read the same way.
        for b in &mut self.buffers {
            if b.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
                b.sync[1] |= SYNC_COMPUTE_SHADING;
            }
            if b.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                b.access[1] |= ACCESS_SHADER_RESOURCE;
            }
        }
    }

    /// The kept entries whose access pair D3D12 refuses in a global barrier
    /// ([`Global::global_takes`]: the title states them of one buffer)
    /// keep their syncs, which order, and name any access before and
    /// after.
    fn host_access(&mut self) {
        for g in &mut self.kept {
            if !g.global_takes() {
                g.access = [ACCESS_COMMON, ACCESS_COMMON];
                self.any_access += 1;
            }
        }
        #[cfg(feature = "diagnostics")]
        stats::add(stats::ANY_ACCESS, u64::from(self.any_access));
    }

    /// One texture entry of a group, as a barrier on the texture's host
    /// texture (made now if it is not: the module's notes), with what it
    /// says to the list and to the texture's twin.
    fn texture(&mut self, r: &TextureRecord) {
        use windows::core::Interface;
        let resource = r.resource as crate::object::This;
        if crate::resource::depth_and_unordered(resource) {
            // (Before its twins are asked for below.)
            crate::resource::twin_barrier(resource, r.layout, r.sub);
        }
        // (`LARP_RAM_TWIN_LAZY`: an entry into or out of unordered access makes a depth texture's twins; with `=2` one only
        // out of it does not. Called in place, not through a pointer: the twins' line names the callers.)
        let made = if resource.is_null() {
            None
        } else if r.layout.contains(&LAYOUT_UNORDERED_ACCESS) {
            crate::resource::host_side_at_barrier(resource, r.layout[1] == LAYOUT_UNORDERED_ACCESS)
        } else {
            let made = crate::resource::host_side(resource);
            if writes_unordered(r.layout[1]) && crate::resource::twin_left(resource) {
                // (Into another layout shaders may write it in: the view slots must be there.)
                crate::resource::host_side_twinned(resource)
            } else {
                made
            }
        };
        let Some((copy, twin)) = made else {
            self.refused += 1;
            return;
        };
        // A texture of the layer's own (an object at a loaded handle,
        // `crate::resource::HostTexture::rest`): its uses move it.
        if copy.rest().is_some() {
            return;
        }
        let depth_unordered = crate::resource::depth_and_unordered(resource);
        let before = side(r.layout[0], r.access[0], r.sync[0], depth_unordered);
        let (after, terminal) = after_side(r.layout[1], r.access[1], r.sync[1], depth_unordered);
        let at = match self.copies.iter().position(|c| std::sync::Arc::ptr_eq(c, &copy)) {
            Some(at) => at,
            None => {
                self.copies.push(copy.clone());
                self.copies.len() - 1
            }
        };
        if let Some(twin) = twin {
            // The twin has its own transitions around the generated copy. A
            // global barrier cannot express a depth-to-colour layout change.
            self.take(Global { sync: r.sync, access: r.access });
            let [from, to] = r.layout;
            if to == LAYOUT_UNORDERED_ACCESS && !matches!(from, LAYOUT_UNORDERED_ACCESS | LAYOUT_UNDEFINED) {
                self.twins.push((true, at, twin, r.sub));
            } else if from == LAYOUT_UNORDERED_ACCESS && !matches!(to, LAYOUT_UNORDERED_ACCESS | LAYOUT_UNDEFINED) {
                self.twins.push((false, at, twin, r.sub));
            }
        }
        let mut zeros = false;
        // (Only an entry out of the undefined layout takes a texture into
        // use: the others cost no query of the resource.)
        if self.direct && r.layout[0] == LAYOUT_UNDEFINED && r.layout[1] != LAYOUT_UNDEFINED && copy.pooled() {
            // SAFETY: a plain query on a live resource.
            let desc = unsafe { copy.texture.GetDesc() };
            if let Some(taken) = taken(r.layout, r.flags, desc.Flags, desc.Format.0 as u32, desc.SampleDesc.Count) {
                note_taken(taken);
                let list = match taken {
                    Taken::Cleared => Some(&mut self.zeroed),
                    Taken::Copied => Some(&mut self.copied),
                    _ => None,
                };
                zeros = list.is_some();
                list.into_iter().for_each(|list| list.push(self.textures.len()));
            }
        }
        self.textures.push(Texture {
            sync: [before.2, after.2],
            access: [before.1, after.1],
            layout: [before.0, after.0],
            resource: copy.texture.as_raw(),
            sub: r.sub,
            flags: r.flags,
        });
        self.says.push((at, zeros || written_layout(r.layout[1]), terminal));
    }

    fn keep(&mut self, g: Global) {
        self.orders_indirect |= g.orders_indirect();
        self.kept.push(g);
    }

    /// One entry of a group: kept, dropped, or made [`FULL`].
    fn take(&mut self, g: Global) {
        if !g.known() {
            #[cfg(feature = "diagnostics")]
            stats::add(stats::UNKNOWN_VALUES, 1);
            self.full += 1;
            self.keep(FULL);
        } else if g.sync[0] == SYNC_NONE {
            self.dropped[0] += 1;
        } else if g.sync[1] == SYNC_NONE {
            self.dropped[1] += 1;
        } else {
            self.keep(g);
        }
    }
}

/// The ops line of a title call `(count, groups)` that [`read`] read into
/// `read`: each entry in the title's order, then what was kept, and what the
/// host was given (`recorded`).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(count: u32, groups: *const u8, read: &Read, recorded: &str) -> String {
    let mut text = String::from("title barriers:");
    if groups.is_null() || count > MOST_GROUPS {
        text.push_str(&format!(" {count} groups at {groups:?}: not read"));
    } else {
        // SAFETY: as in `read`.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        let mut first = true;
        for group in groups {
            let mut entry = |s: String| {
                text.push_str(if first { " " } else { "; " });
                text.push_str(&s);
                first = false;
            };
            match group.kind {
                _ if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS => {
                    entry(format!("group of type {} with {} records: not read", group.kind, group.count))
                }
                GROUP_BUFFER => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    for r in records {
                        let range = if (r.offset, r.size) == (0, u64::MAX) {
                            String::new()
                        } else {
                            format!(" range {:#x}+{:#x}", r.offset, r.size)
                        };
                        entry(format!(
                            "buffer {:#x}{range} {}",
                            r.resource,
                            Global { sync: r.sync, access: r.access }.text()
                        ));
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    for r in records {
                        let s = r.sub;
                        entry(format!(
                            "texture {:#x} sub {}+{} {}+{} plane {}+{} {} layout {}>{} flags {:#x}",
                            r.resource,
                            s[0],
                            s[1],
                            s[2],
                            s[3],
                            s[4],
                            s[5],
                            Global { sync: r.sync, access: r.access }.text(),
                            layout_name(r.layout[0]),
                            layout_name(r.layout[1]),
                            r.flags
                        ));
                    }
                }
                kind => entry(format!("group of unknown type {kind} with {} records", group.count)),
            }
        }
    }
    let widened = if read.widened > 0 {
        format!(" ({} given COMPUTE_SHADING / SHADER_RESOURCE for the clamp's read)", read.widened)
    } else {
        String::new()
    };
    let widened = if read.any_access > 0 {
        format!("{widened} ({} given any access: pairs no global barrier takes)", read.any_access)
    } else {
        widened
    };
    text.push_str(&format!(
        " -> {} global{widened}, {} dropped (SyncBefore NONE {}, SyncAfter NONE {}), {} left out (LARP_NARROW_BARRIERS=groups){}; {recorded}",
        read.kept.len(),
        read.dropped[0] + read.dropped[1],
        read.dropped[0],
        read.dropped[1],
        read.narrowed,
        if read.orders_indirect { ", orders execute-indirect" } else { "" },
    ));
    text
}

/// A wait of the layer's own: what follows it, and why.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    /// After the clamp's dispatch, before the executions read its scratch
    /// (`crate::indirect`).
    ClampAfter,
    /// Before a copy on the card (`crate::list` `copy_owned`, the texture
    /// and buffer copies of memory the GPU owns).
    CopyBefore,
    /// Between the two copies through a list buffer of `copy_owned`.
    CopyBetween,
    /// After a copy on the card.
    CopyAfter,
    /// As CopyBefore for a buffer copy.
    BufferCopyBefore,
    /// As CopyAfter for a buffer copy.
    BufferCopyAfter,
    /// Before the byte dump's copies (`LARP_DUMP_DRAW_BYTES`).
    #[cfg(feature = "diagnostics")]
    Dump,
    /// Before a mesh program's prepass dispatch (`LARP_MESH_PREPASS`, `crate::draw`; ported
    /// from `vfrcp/Larp-vfrcp` `d66754e0`, GPL-3.0-or-later): what the title ordered before the
    /// draw and the last draw's reads of the prepass buffer.
    PrepassBefore,
    /// After it, before its thin mesh draw reads the buffer.
    PrepassAfter,
}

/// What a [`port_switch`] is set to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Port {
    Off,
    On,
    /// Measuring: off and on in turn, [`alt_phase`].
    Alt,
}

fn port_of(value: Option<&str>) -> Port {
    match value {
        Some(v) if v.trim().eq_ignore_ascii_case("alt") => Port::Alt,
        Some(v) if parse_on(v) => Port::On,
        _ => Port::Off,
    }
}

/// Seconds a switch set to `alt` stays off, then on (`LARP_SWITCH_PHASES`; 12 when it is unset
/// or no number above 0).
fn alt_period(value: Option<&str>) -> f64 {
    value.and_then(|v| v.trim().parse::<f64>().ok()).filter(|t| t.is_finite() && *t > 0.0).unwrap_or(12.0)
}

/// Whether the switches set to `alt` are on now: all of them change together, off first, counted
/// from the first time one is asked for. Each change is logged (builds\phase.py reads the line).
pub(crate) fn alt_phase() -> bool {
    use std::sync::atomic::{AtomicBool, Ordering};
    static CLOCK: std::sync::OnceLock<(std::time::Instant, f64)> = std::sync::OnceLock::new();
    static LAST: AtomicBool = AtomicBool::new(false);
    let (start, period) = CLOCK.get_or_init(|| (std::time::Instant::now(), alt_period(std::env::var("LARP_SWITCH_PHASES").ok().as_deref())));
    let at = start.elapsed().as_secs_f64();
    let on = crate::amortize::phase_at(at, Some(*period));
    if LAST.load(Ordering::Relaxed) != on && LAST.swap(on, Ordering::Relaxed) != on {
        tracing::info!("switches: phase {} at {at:.1} s", if on { "on" } else { "off" });
    }
    on
}

/// A switch read once from the environment (`larp_core::switch` words:
/// `1`, `on`, `true`, `yes` on; `alt` off and on in turn, for measuring; anything else off
/// here), logged when on.
/// Launch-only: larp has no channel that changes an environment switch in a
/// running game (I_Lim). In tests a thread's override
/// (`larp_core::switch::set_override`) is read first.
pub(crate) fn port_switch(name: &str, at: &std::sync::OnceLock<Port>) -> bool {
    #[cfg(test)]
    if let Some(v) = larp_core::switch::override_raw(name) {
        return v.as_deref().is_some_and(parse_on);
    }
    let port = *at.get_or_init(|| {
        let port = port_of(std::env::var(name).ok().as_deref());
        match port {
            Port::Off => {}
            Port::On => tracing::info!("barriers: {name} on (LOOM-PORT-1, DropItLikeItsHot's barrier work; default off)"),
            Port::Alt => tracing::info!("barriers: {name} off and on in turn (LARP_SWITCH_PHASES; measuring)"),
        }
        port
    });
    match port {
        Port::Off => false,
        Port::On => true,
        Port::Alt => alt_phase(),
    }
}

/// [`port_switch`] for a switch that is on when unset (default since 2026-12-13, user
/// decision: `LARP_COMPUTE_CHAIN`, `LARP_COMPUTE_CHAIN_TEX`, `LARP_SYNC_AFTER_COMPUTE`). Set,
/// it reads as [`port_switch`] does: on for `1`, `on`, `true`, `yes`, off for anything else
/// (`0` the documented off), so a launcher that sets `1` sees what it saw before.
pub(crate) fn port_switch_default_on(name: &str, at: &std::sync::OnceLock<bool>) -> bool {
    #[cfg(test)]
    if let Some(v) = larp_core::switch::override_raw(name) {
        return default_on_value(v.as_deref());
    }
    *at.get_or_init(|| {
        let raw = match std::env::var(name) {
            Ok(v) => Some(v),
            Err(std::env::VarError::NotPresent) => None,
            // Set, but no text: no on word, off as [`port_switch`] reads it.
            Err(std::env::VarError::NotUnicode(_)) => Some(String::new()),
        };
        let on = default_on_value(raw.as_deref());
        if on {
            let how = if raw.is_some() { "set" } else { "unset, the default" };
            tracing::info!("barriers: {name} on ({how}; LOOM-PORT-1, DropItLikeItsHot's barrier work; default on since 2026-12-13, {name}=0 for off)");
        } else {
            tracing::info!("barriers: {name} off (set to {raw:?}; default on since 2026-12-13)");
        }
        on
    })
}

/// [`port_switch_default_on`]'s value: unset on, else [`parse_on`]. Pure, for testing.
fn default_on_value(raw: Option<&str>) -> bool {
    raw.is_none_or(parse_on)
}

fn parse_on(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
}

impl Wait {
    /// The global barrier it is: from the accesses that may have written
    /// what follows reads, to the access that follows.
    /// - After the clamp: its compute writes before; the fetch after.
    /// - Before a copy: earlier accesses, including copies and uploads
    ///   recorded outside this helper; the copy after, named by its sync.
    /// - Between the two copies through a list buffer: the first copy's
    ///   read of a range the second writes.
    /// - After a copy: its reads and writes before; anything after.
    /// - Before the dump's copies: anything before; the copies after.
    ///
    /// A global barrier whose access before is any (COMMON) has any after:
    /// D3D12 refuses another (the list does not close; vkd3d-proton takes
    /// it), so such a wait names what follows by its sync.
    fn global(self) -> Global {
        match self {
            Wait::ClampAfter => Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
            },
            Wait::CopyBefore | Wait::BufferCopyBefore => {
                Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] }
            }
            Wait::CopyBetween => Global { sync: [SYNC_COPY, SYNC_COPY], access: [ACCESS_COPY_SOURCE, ACCESS_COPY_DEST] },
            Wait::CopyAfter | Wait::BufferCopyAfter => {
                Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON] }
            }
            #[cfg(feature = "diagnostics")]
            Wait::Dump => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
            Wait::PrepassBefore => Global { sync: [SYNC_ALL, SYNC_COMPUTE_SHADING], access: [ACCESS_COMMON, ACCESS_COMMON] },
            Wait::PrepassAfter => Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            },
        }
    }

    #[cfg(feature = "diagnostics")]
    fn name(self) -> &'static str {
        match self {
            Wait::ClampAfter => "after a clamp",
            Wait::CopyBefore => "before a copy on the card",
            Wait::BufferCopyBefore => "before a buffer copy on the card",
            Wait::BufferCopyAfter => "after a buffer copy on the card",
            Wait::CopyBetween => "between the copies through a list buffer",
            Wait::CopyAfter => "after a copy on the card",
            Wait::Dump => "before the dump's copies of the draw above",
            Wait::PrepassBefore => "before a mesh prepass",
            Wait::PrepassAfter => "after a mesh prepass",
        }
    }

    #[cfg(feature = "diagnostics")]
    fn site(self) -> usize {
        match self {
            Wait::ClampAfter => stats::SITE_CLAMP_AFTER,
            Wait::CopyBefore | Wait::BufferCopyBefore => stats::SITE_COPY_BEFORE,
            Wait::CopyBetween => stats::SITE_COPY_BETWEEN,
            Wait::CopyAfter | Wait::BufferCopyAfter => stats::SITE_COPY_AFTER,
            Wait::Dump => stats::SITE_DUMP,
            // (counted with the clamp's: ours, around a dispatch of ours)
            Wait::PrepassBefore | Wait::PrepassAfter => stats::SITE_CLAMP_AFTER,
        }
    }
}

/// Records the wait `wait` of the layer's own into `list`: its global
/// barrier ([`Wait::global`]).
pub(crate) fn wait(list: &HostList, wait: Wait) {
    // (Loom: buffered title barriers and an owed graphics wait go first; the chain ends)
    loom::work(list);
    list.noted_barrier();
    #[cfg(feature = "diagnostics")]
    {
        let line = || format!("wait (ours, {}): global {}", wait.name(), wait.global().text());
        if wait == Wait::Dump {
            // (Not the dump's draw's number for what follows.)
            crate::capture::keep_last_op(|| list.note_op(line));
        } else {
            list.note_op(line);
        }
        recorded(list, wait.site());
    }
    #[cfg(feature = "diagnostics")]
    crate::passes::by(wait.site());
    if crate::sched::census_on() {
        let site = match wait {
            Wait::ClampAfter => 24,
            Wait::CopyBefore | Wait::BufferCopyBefore => 16,
            Wait::CopyBetween => 17,
            Wait::CopyAfter | Wait::BufferCopyAfter => 18,
            #[cfg(feature = "diagnostics")]
            Wait::Dump => 19,
            Wait::PrepassBefore | Wait::PrepassAfter => 24,
        };
        crate::sched::layer_wait(site);
        crate::sched::barrier_in(list.id());
    }
    if crate::framegraph::armed() {
        let g = wait.global();
        crate::framegraph::barrier(list, "layer", true, vec![crate::framegraph::Entry::global(b'G', g.sync, g.access)]);
    }
    list.noted(crate::emptylists::BARRIER);
    record(&list.list7, &[wait.global()], &[], &[]);
}

/// What a list of a compute queue of the host's takes (`crate::queues::async_compute`): the
/// title's and the layer's barriers name stages, accesses and layouts of the graphics stages
/// too, which `Barrier` refuses on a compute list (the device is removed). After VODKA's
/// sanitizing of them (skuza-oss/vodka, `LARP_ASYNC_COMPUTE`), with D3D12's own values.
pub(crate) mod compute {
    use super::*;

    /// The syncs a compute list names: all, compute shading, ray tracing, copies, indirect
    /// execution, the structures' builds, copies and sizes, a view's clear, a split.
    const SYNCS: u32 = SYNC_ALL | SYNC_COMPUTE_SHADING | 0x100 | SYNC_COPY | SYNC_EXECUTE_INDIRECT | 0x4000 | 0x8000
        | 0x80_0000 | 0x100_0000 | 0x8000_0000;
    /// The accesses: constants, unordered access, shader reads, indirect arguments, copies,
    /// a structure's read and write.
    const ACCESSES: u32 = 0x2 | ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE | ACCESS_INDIRECT_ARGUMENT
        | ACCESS_COPY_DEST | ACCESS_COPY_SOURCE | 0x4000 | 0x8000;
    /// `D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON` .. `_COPY_DEST`, and the compute queue's.
    const DIRECT_QUEUE: std::ops::RangeInclusive<u32> = 18..=23;
    const COMPUTE_QUEUE: std::ops::RangeInclusive<u32> = 24..=29;

    /// Whether `list7` is such a list.
    pub(crate) fn list(list7: &ID3D12GraphicsCommandList7) -> bool {
        crate::queues::async_compute()
            // SAFETY: a live list.
            && unsafe { list7.GetType() } == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE
    }

    /// A layout every queue has: what a compute list names as it is.
    pub(crate) fn every_queue(layout: u32) -> bool {
        matches!(
            layout,
            LAYOUT_UNDEFINED
                | LAYOUT_COMMON
                | LAYOUT_GENERIC_READ
                | LAYOUT_UNORDERED_ACCESS
                | LAYOUT_SHADER_RESOURCE
                | LAYOUT_COPY_SOURCE
                | LAYOUT_COPY_DEST
        )
    }

    /// Whether a compute list can record barrier `b` of a [`super::bracket`] for a copy as it is
    /// (`crate::queues::native`, `crate::copyback`).
    pub(crate) fn copy(b: &Texture) -> bool {
        b.layout.into_iter().all(every_queue)
            && b.sync.iter().all(|&s| matches!(s, SYNC_NONE | SYNC_ALL | SYNC_COPY | SYNC_ALL_SHADING))
            && b.access.iter().all(|&a| {
                matches!(a, ACCESS_NO_ACCESS | ACCESS_COMMON | ACCESS_COPY_SOURCE | ACCESS_COPY_DEST | ACCESS_SHADER_RESOURCE)
            })
    }

    /// Whether a compute list can record a title barrier as it is (`crate::queues::native`): one
    /// record of a group of `kind`, as the words `crate::list`'s `thin` keeps. A texture taken from
    /// or to no layout may need a clear on the graphics queue, and one with a twin a draw.
    #[cfg_attr(not(feature = "defer-lists"), allow(dead_code))]
    pub(crate) fn title_record(kind: u32, words: &[u64]) -> bool {
        let pair = |v: u64| [v as u32, (v >> 32) as u32];
        let [sync, access, tail @ ..] = words else { return false };
        if !title_scope(&Global { sync: pair(*sync), access: pair(*access) }) {
            return false;
        }
        match (kind, tail) {
            (0 | GROUP_BUFFER, _) => true,
            (GROUP_TEXTURE, [layout, resource, ..]) => {
                let layout = pair(*layout);
                !layout.contains(&LAYOUT_UNDEFINED)
                    && layout.into_iter().all(every_queue)
                    && !crate::resource::depth_and_unordered(*resource as crate::object::This)
            }
            _ => false,
        }
    }

    /// Whether a scope names nothing of the graphics stages: what a compute list would have to
    /// leave out may be what the title waits for.
    #[cfg_attr(not(feature = "defer-lists"), allow(dead_code))]
    fn title_scope(g: &Global) -> bool {
        const SYNC: u32 = SYNC_ALL | SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING | SYNC_COPY | SYNC_EXECUTE_INDIRECT;
        const ACCESS: u32 =
            ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE | ACCESS_INDIRECT_ARGUMENT | ACCESS_COPY_DEST | ACCESS_COPY_SOURCE;
        g.sync.iter().all(|s| s & !SYNC == 0) && g.access.iter().all(|&a| a == ACCESS_NO_ACCESS || a & !ACCESS == 0)
    }

    #[test]
    fn title_records_keep_copies_and_reject_graphics_dependencies() {
        let g = Global {
            sync: [SYNC_ALL_SHADING | SYNC_COPY, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        };
        assert!(title_scope(&g));
        assert!(!title_scope(&Global { sync: [SYNC_RENDER_TARGET, SYNC_ALL], ..g }));
        assert!(!title_scope(&Global { access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON], ..g }));
        // No layout before or after.
        for layout in [u64::from(LAYOUT_UNDEFINED) << 32, u64::from(LAYOUT_UNDEFINED)] {
            assert!(!title_record(GROUP_TEXTURE, &[0, 0, layout, 0]));
        }
        assert!(title_record(GROUP_TEXTURE, &[0, 0, 0, 0]));
        assert!(title_record(GROUP_BUFFER, &[0x80_0000_0080, 0, 0, 0, 0]));
        assert!(!title_record(GROUP_BUFFER, &[0x40_0000_0080, 0, 0, 0, 0]));
        assert!(!title_record(3, &[0, 0]));
    }

    #[test]
    fn copies_back_need_layouts_of_every_queue() {
        let around = |layout| {
            use windows::core::Interface;
            // (Only its pointer is named.)
            let texture = crate::resource::host_texture_test_support::host_texture([4, 4, 1], 0);
            let _ = texture.texture.as_raw();
            super::around(&texture.texture, WHOLE, layout, ACCESS_COPY_SOURCE)
        };
        for layout in [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS, LAYOUT_COPY_DEST] {
            assert!(around(layout).iter().all(copy), "layout {layout}");
        }
        for layout in [LAYOUT_RENDER_TARGET, LAYOUT_DEPTH_STENCIL_READ, 18, 21] {
            assert!(!around(layout).iter().any(copy), "layout {layout}");
        }
    }

    /// All shading, on a compute list chosen by what it holds, is the compute stage (upstream
    /// #530); with `LARP_ASYNC_COMPUTE` alone it stays all.
    #[test]
    fn all_shading_is_the_compute_stage_with_native_alone() {
        let prev = crate::queues::TEST_NATIVE.get();
        crate::queues::TEST_NATIVE.set(Some(false));
        assert_eq!(sync(SYNC_ALL_SHADING | SYNC_COPY), SYNC_ALL);
        crate::queues::TEST_NATIVE.set(Some(true));
        assert_eq!(sync(SYNC_ALL_SHADING | SYNC_COPY), SYNC_COMPUTE_SHADING | SYNC_COPY);
        assert_eq!(sync(SYNC_RENDER_TARGET), SYNC_ALL);
        crate::queues::TEST_NATIVE.set(prev);
    }

    /// A sync as a compute list names it: itself where it names nothing else; else all (which
    /// every access goes with, and which waits for no less).
    fn sync(sync: u32) -> u32 {
        // (Its compute stage is all the shading such a list has; the rest of what a title's
        // barrier named was looked at before: [`title_scope`].)
        let sync = if sync & SYNC_ALL_SHADING != 0 && crate::queues::native() {
            (sync & !SYNC_ALL_SHADING) | SYNC_COMPUTE_SHADING
        } else {
            sync
        };
        if sync & !SYNCS == 0 { sync } else { SYNC_ALL }
    }

    /// One side of a global or buffer barrier.
    pub(super) fn global_side(sync_in: u32, access: u32) -> (u32, u32) {
        if sync_in == SYNC_NONE || access == ACCESS_NO_ACCESS {
            return (SYNC_NONE, ACCESS_NO_ACCESS);
        }
        if access == ACCESS_COMMON {
            return (sync(sync_in), ACCESS_COMMON);
        }
        match access & ACCESSES {
            // An access of the graphics stages alone (a target, depth): nothing a compute
            // list's work does, and never "any access" in its place.
            0 => (SYNC_NONE, ACCESS_NO_ACCESS),
            kept if kept == access => (sync(sync_in), kept),
            kept => (SYNC_ALL, kept),
        }
    }

    /// A layout as a compute list names it: the layouts of every queue and the compute
    /// queue's own as they are; the direct queue's as the layout of every queue it is a part
    /// of; a layout of the graphics stages (a target, depth, a resolve) as the common one.
    fn layout(layout: u32) -> u32 {
        match layout {
            LAYOUT_UNDEFINED | LAYOUT_COMMON | LAYOUT_GENERIC_READ | LAYOUT_UNORDERED_ACCESS | LAYOUT_SHADER_RESOURCE
            | LAYOUT_COPY_SOURCE | LAYOUT_COPY_DEST => layout,
            l if COMPUTE_QUEUE.contains(&l) => l,
            l if DIRECT_QUEUE.contains(&l) => {
                [LAYOUT_COMMON, LAYOUT_GENERIC_READ, LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, LAYOUT_COPY_DEST]
                    [(l - 18) as usize]
            }
            _ => LAYOUT_COMMON,
        }
    }

    /// The accesses a compute list's work has to a texture in `layout` (one [`layout`] gives).
    fn accesses_in(layout: u32) -> u32 {
        match layout {
            LAYOUT_COMMON => ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE | ACCESS_COPY_DEST,
            24 => ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE | ACCESS_COPY_DEST | ACCESS_UNORDERED_ACCESS,
            LAYOUT_GENERIC_READ | 25 => ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
            LAYOUT_UNORDERED_ACCESS | 26 => ACCESS_UNORDERED_ACCESS,
            LAYOUT_SHADER_RESOURCE | 27 => ACCESS_SHADER_RESOURCE,
            LAYOUT_COPY_SOURCE | 28 => ACCESS_COPY_SOURCE,
            LAYOUT_COPY_DEST | 29 => ACCESS_COPY_DEST,
            _ => 0,
        }
    }

    /// One side of a texture barrier: sync, access, layout.
    pub(super) fn texture_side(sync_in: u32, access: u32, layout_in: u32) -> (u32, u32, u32) {
        let layout = layout(layout_in);
        if layout == LAYOUT_UNDEFINED || sync_in == SYNC_NONE || access == ACCESS_NO_ACCESS {
            return (SYNC_NONE, ACCESS_NO_ACCESS, layout);
        }
        let common = matches!(layout, LAYOUT_COMMON | 24);
        let allowed = accesses_in(layout);
        let kept = if access == ACCESS_COMMON { if common { ACCESS_COMMON } else { allowed } } else { access & allowed };
        if access != ACCESS_COMMON && kept == 0 {
            // No access of the side goes with its layout on a compute list: any access in a
            // common layout, none in another (never "any access" with another layout).
            return if common { (SYNC_ALL, ACCESS_COMMON, layout) } else { (SYNC_NONE, ACCESS_NO_ACCESS, layout) };
        }
        let unchanged = kept == access && layout == layout_in;
        (if unchanged { sync(sync_in) } else { SYNC_ALL }, kept, layout)
    }

    pub(super) fn global(b: &Global) -> Global {
        let (before, after) = (global_side(b.sync[0], b.access[0]), global_side(b.sync[1], b.access[1]));
        Global { sync: [before.0, after.0], access: [before.1, after.1] }
    }

    /// A buffer barrier as a compute list names it: each side as a global one's
    /// ([`global_side`]; a buffer has no layout). (Our line's buffer group: the narrowed
    /// title buffer barriers, `LARP_SCHED_NARROW`, and the layer's constants writes.)
    pub(super) fn buffer(b: &Buffer) -> Buffer {
        let (before, after) = (global_side(b.sync[0], b.access[0]), global_side(b.sync[1], b.access[1]));
        Buffer { sync: [before.0, after.0], access: [before.1, after.1], ..*b }
    }

    pub(super) fn texture(b: &Texture) -> Texture {
        let before = texture_side(b.sync[0], b.access[0], b.layout[0]);
        let after = texture_side(b.sync[1], b.access[1], b.layout[1]);
        Texture { sync: [before.0, after.0], access: [before.1, after.1], layout: [before.2, after.2], ..*b }
    }

    /// The states of the legacy `ResourceBarrier` a compute list names: common, constants
    /// (with the vertex buffers' bit, one state), unordered access, the non-pixel shader
    /// read, indirect arguments, the copies and a ray-tracing structure.
    pub(crate) const STATES: u32 = 0x1 | 0x8 | 0x40 | 0x200 | 0x400 | 0x800 | 0x40_0000;

    #[test]
    fn a_compute_list_names_only_what_compute_work_does() {
        // As `LARP_ASYNC_COMPUTE` alone names it; with the native compute queue all shading is the
        // compute stage: [`all_shading_is_the_compute_stage_with_native_alone`].
        let native_was = crate::queues::TEST_NATIVE.replace(Some(false));
        // What a compute list's own barriers name stays as it is.
        assert_eq!(global_side(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS), (SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS));
        assert_eq!(global_side(SYNC_ALL, ACCESS_COMMON), (SYNC_ALL, ACCESS_COMMON));
        assert_eq!(global_side(SYNC_COPY, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST), (SYNC_COPY, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST));
        assert_eq!(global_side(SYNC_NONE, ACCESS_NO_ACCESS), (SYNC_NONE, ACCESS_NO_ACCESS));
        // All shading, pixel shading or a draw: all; a target or depth alone: no access.
        assert_eq!(global_side(SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE), (SYNC_ALL, ACCESS_SHADER_RESOURCE));
        assert_eq!(global_side(0x10, ACCESS_SHADER_RESOURCE), (SYNC_ALL, ACCESS_SHADER_RESOURCE));
        assert_eq!(global_side(0x40, 0x8), (SYNC_NONE, ACCESS_NO_ACCESS));
        assert_eq!(global_side(SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE), (SYNC_NONE, ACCESS_NO_ACCESS));
        // A depth read with a shader read keeps the shader read.
        assert_eq!(global_side(SYNC_COMPUTE_SHADING, 0x40 | ACCESS_SHADER_RESOURCE), (SYNC_ALL, ACCESS_SHADER_RESOURCE));
        // Textures: layouts of every queue and the compute queue's stay.
        let stays = (SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS);
        assert_eq!(texture_side(stays.0, stays.1, stays.2), stays);
        assert_eq!(texture_side(SYNC_COMPUTE_SHADING, ACCESS_SHADER_RESOURCE, 27), (SYNC_COMPUTE_SHADING, ACCESS_SHADER_RESOURCE, 27));
        // The direct queue's become those of every queue; a target becomes the common layout.
        assert_eq!(texture_side(SYNC_COMPUTE_SHADING, ACCESS_SHADER_RESOURCE, 21), (SYNC_ALL, ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE));
        assert_eq!(texture_side(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS, 20), (SYNC_ALL, ACCESS_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS));
        assert_eq!(texture_side(SYNC_COPY, ACCESS_COPY_DEST, 23), (SYNC_ALL, ACCESS_COPY_DEST, LAYOUT_COPY_DEST));
        assert_eq!(texture_side(0x40, 0x8, LAYOUT_RENDER_TARGET), (SYNC_ALL, ACCESS_COMMON, LAYOUT_COMMON));
        assert_eq!(texture_side(SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_WRITE), (SYNC_ALL, ACCESS_COMMON, LAYOUT_COMMON));
        // Any access outside a common layout is the layout's accesses; none where no access fits.
        assert_eq!(texture_side(SYNC_ALL, ACCESS_COMMON, LAYOUT_GENERIC_READ), (SYNC_ALL, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, LAYOUT_GENERIC_READ));
        assert_eq!(texture_side(SYNC_ALL, ACCESS_COPY_DEST, LAYOUT_SHADER_RESOURCE), (SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_SHADER_RESOURCE));
        assert_eq!(texture_side(SYNC_ALL, ACCESS_SHADER_RESOURCE, LAYOUT_UNDEFINED), (SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED));
        // Whole barriers, both sides.
        let g = global(&Global { sync: [0x10, SYNC_COMPUTE_SHADING], access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS] });
        assert_eq!((g.sync, g.access), ([SYNC_ALL, SYNC_COMPUTE_SHADING], [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS]));
        crate::queues::TEST_NATIVE.set(native_was);
    }

    // ---- VFRCP-ASYNC-PORT-1 (b): planted graphics-only barriers on a compute list ----

    /// Syncs of the graphics stages (D3D12 enhanced barriers): draw, index input, vertex,
    /// pixel, depth, render target, resolve, all shading, non-pixel shading.
    #[cfg(test)]
    const GRAPHICS_SYNCS: [u32; 9] = [0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x400, 0x1000, 0x2000];
    /// Accesses of the graphics stages: vertex buffer, index buffer, render target, depth
    /// write, depth read, stream output, resolve destination and source, shading rate.
    #[cfg(test)]
    const GRAPHICS_ACCESSES: [u32; 9] = [0x1, 0x4, 0x8, 0x20, 0x40, 0x100, 0x1000, 0x2000, 0x10000];

    /// What a compute list may be given for one side (the checker the planted cases must
    /// fail): syncs and accesses of compute work only, no sync with an access, no layout of
    /// the graphics stages or of the direct queue.
    #[cfg(test)]
    fn legal_side(sync: u32, access: u32) -> bool {
        let sync_ok = sync & !SYNCS == 0;
        let access_ok = access == ACCESS_NO_ACCESS || access & !ACCESSES == 0;
        let pair_ok = (sync == SYNC_NONE) == (access == ACCESS_NO_ACCESS);
        sync_ok && access_ok && pair_ok
    }
    #[cfg(test)]
    fn legal_layout(l: u32) -> bool {
        matches!(
            l,
            LAYOUT_UNDEFINED | LAYOUT_COMMON | LAYOUT_GENERIC_READ | LAYOUT_UNORDERED_ACCESS | LAYOUT_SHADER_RESOURCE
                | LAYOUT_COPY_SOURCE | LAYOUT_COPY_DEST
        ) || COMPUTE_QUEUE.contains(&l)
    }

    #[test]
    fn planted_graphics_states_are_caught_and_converted_for_every_kind_of_barrier() {
        let readable = [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, ACCESS_COMMON];
        for &gs in &GRAPHICS_SYNCS {
            for &access in GRAPHICS_ACCESSES.iter().chain(&readable) {
                for sync in [gs, gs | SYNC_COMPUTE_SHADING] {
                    // The planted side is one a compute list may not take ...
                    assert!(!legal_side(sync, access), "checker missed planted sync {sync:#x} access {access:#x}");
                    // ... and what record() gives a compute list for it is one it may.
                    let (s, a) = global_side(sync, access);
                    assert!(legal_side(s, a), "global {sync:#x}/{access:#x} -> {s:#x}/{a:#x}");
                    let b = buffer(&Buffer {
                        sync: [sync, SYNC_COMPUTE_SHADING],
                        access: [access, ACCESS_UNORDERED_ACCESS],
                        resource: std::ptr::null_mut(),
                        offset: 0,
                        size: u64::MAX,
                    });
                    assert!(legal_side(b.sync[0], b.access[0]) && legal_side(b.sync[1], b.access[1]), "buffer {sync:#x}/{access:#x}");
                    assert_eq!((b.offset, b.size), (0, u64::MAX), "a buffer barrier keeps its range");
                }
            }
        }
        // Textures: every layout there is, with graphics and compute accesses on both sides.
        let layouts: Vec<u32> = (0..=31).chain([LAYOUT_UNDEFINED]).collect();
        for &l in &layouts {
            for &access in GRAPHICS_ACCESSES.iter().chain(&readable) {
                for sync in [SYNC_COMPUTE_SHADING, 0x40, SYNC_ALL] {
                    let (s, a, out) = texture_side(sync, access, l);
                    assert!(legal_layout(out), "layout {l} -> {out} on a compute list");
                    assert!(legal_side(s, a), "texture {sync:#x}/{access:#x}/{l} -> {s:#x}/{a:#x}/{out}");
                }
            }
        }
        for planted in [LAYOUT_RENDER_TARGET, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_READ, LAYOUT_RESOLVE_SOURCE, LAYOUT_RESOLVE_DEST, LAYOUT_SHADING_RATE_SOURCE, 18, 21, 23] {
            assert!(!legal_layout(planted), "checker missed planted layout {planted}");
        }
        // What is a compute list's already is left exactly as it was.
        for (s, a) in [(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS), (SYNC_COPY, ACCESS_COPY_DEST), (SYNC_BUILD_RTAS, ACCESS_RTAS_WRITE)] {
            assert_eq!(global_side(s, a), (s, a));
        }
    }

    /// The planted barriers recorded through [`super::record`] on a real D3D12 COMPUTE list
    /// with `LARP_ASYNC_COMPUTE` on: the list closes, runs on a compute queue, and the device
    /// is not removed (with the debug layer on, it says no error either).
    #[test]
    fn planted_graphics_barriers_run_on_a_real_compute_list() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::core::Interface;
        let prev = crate::queues::TEST_ASYNC_COMPUTE.get();
        crate::queues::TEST_ASYNC_COMPUTE.set(Some(true));
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("D3D12CreateDevice");
        let device = device.expect("device");
        // SAFETY: plain creation and recording on objects made here; the barriers name live resources.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() })
                .expect("compute queue");
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).expect("allocator");
            let gl: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None).expect("compute list");
            let list7: ID3D12GraphicsCommandList7 = gl.cast().expect("list 7");
            assert!(list(&list7), "a COMPUTE list with the switch on is seen as one");
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let buf_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 4096,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let (mut tex, mut buf): (Option<ID3D12Resource>, Option<ID3D12Resource>) = (None, None);
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &tex_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut tex)
                .expect("texture");
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buf)
                .expect("buffer");
            let (tex, buf) = (tex.expect("texture"), buf.expect("buffer"));
            // Planted: a pixel-to-target global, a draw/vertex-buffer buffer side, a texture
            // from the render-target layout with the target's access.
            let globals = [Global { sync: [0x10, 0x40], access: [ACCESS_SHADER_RESOURCE, 0x8] }];
            let buffers = [Buffer {
                sync: [0x2, SYNC_COMPUTE_SHADING],
                access: [0x1, ACCESS_UNORDERED_ACCESS],
                resource: buf.as_raw(),
                offset: 0,
                size: u64::MAX,
            }];
            let textures = [Texture {
                sync: [0x40, SYNC_COMPUTE_SHADING],
                access: [0x8, ACCESS_SHADER_RESOURCE],
                layout: [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                resource: tex.as_raw(),
                sub: WHOLE,
                flags: 0,
            }];
            assert!(!legal_side(globals[0].sync[0], globals[0].access[0]) || !legal_side(globals[0].sync[1], globals[0].access[1]));
            assert!(!legal_layout(textures[0].layout[0]), "the planted texture barrier is a graphics one");
            super::record(&list7, &globals, &buffers, &textures);
            gl.Close().expect("the compute list closes");
            queue.ExecuteCommandLists(&[Some(gl.cast().expect("list"))]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            queue.Signal(&fence, 1).expect("signal");
            let started = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 && started.elapsed() < std::time::Duration::from_secs(10) {
                std::thread::yield_now();
            }
            assert!(fence.GetCompletedValue() >= 1 && fence.GetCompletedValue() != u64::MAX, "the compute list ran");
            assert!(device.GetDeviceRemovedReason().is_ok(), "the device was not removed");
            if let Ok(info) = device.cast::<ID3D12InfoQueue>() {
                let errors = (0..info.GetNumStoredMessages())
                    .filter(|&i| {
                        let mut len = 0usize;
                        let _ = info.GetMessage(i, None, &mut len);
                        let mut bytes = vec![0u8; len];
                        let m = bytes.as_mut_ptr().cast::<D3D12_MESSAGE>();
                        info.GetMessage(i, Some(m), &mut len).is_ok()
                            && matches!((*m).Severity, D3D12_MESSAGE_SEVERITY_ERROR | D3D12_MESSAGE_SEVERITY_CORRUPTION)
                    })
                    .count();
                assert_eq!(errors, 0, "the debug layer reported errors");
            }
        }
        crate::queues::TEST_ASYNC_COMPUTE.set(prev);
    }
}

/// One `Barrier` call of the global barriers `globals`, the buffer barriers `buffers` and
/// the texture barriers `textures` (not all empty), a group of each kind there is. On a list
/// of a compute queue of the host's (`LARP_ASYNC_COMPUTE=1`) each is first as such a list
/// names it ([`compute`]); off, as given.
fn record(list7: &ID3D12GraphicsCommandList7, globals: &[Global], buffers: &[Buffer], textures: &[Texture]) {
    if compute::list(list7) {
        let globals: Vec<Global> = globals.iter().map(compute::global).collect();
        let buffers: Vec<Buffer> = buffers.iter().map(compute::buffer).collect();
        let textures: Vec<Texture> = textures.iter().map(compute::texture).collect();
        return record_as_given(list7, &globals, &buffers, &textures);
    }
    record_as_given(list7, globals, buffers, textures)
}

/// `LARP_BARRIER_PROBE` (diagnostic, UNSAFE: may race and show artefacts; live by the control
/// port's `barrier_probe`): how much the global barriers between shading work cost. 0 off;
/// 1 drops global barriers ordering shading UAV writes before shading UAV access (UAV>UAV);
/// 2 drops every global barrier between shading stages. Barriers touching execute-indirect,
/// copies, ray tracing builds, clears or SYNC_ALL always stay.
static PROBE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
/// Global barriers the probe dropped (since the start).
pub(crate) static PROBE_DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn barrier_probe() -> u32 {
    use std::sync::atomic::Ordering::Relaxed;
    let v = PROBE.load(Relaxed);
    if v != u32::MAX {
        return v;
    }
    let e = std::env::var("LARP_BARRIER_PROBE").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0);
    PROBE.store(e, Relaxed);
    e
}

/// Sets [`barrier_probe`] live; returns the level before.
pub fn set_barrier_probe_live(level: u32) -> Result<u32, String> {
    if level > 2 {
        return Err("barrier_probe: 0 off, 1 UAV>UAV shading globals, 2 all shading globals".to_owned());
    }
    let was = barrier_probe();
    PROBE.store(level, std::sync::atomic::Ordering::Relaxed);
    tracing::info!(
        level,
        dropped_so_far = PROBE_DROPPED.load(std::sync::atomic::Ordering::Relaxed),
        "LARP_BARRIER_PROBE: global barriers between shading work dropped (diagnostic)"
    );
    Ok(was)
}

fn probe_drops(g: &Global, level: u32) -> bool {
    const KEEP: u32 = SYNC_ALL | SYNC_EXECUTE_INDIRECT | SYNC_COPY | SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_RAYTRACING | SYNC_CLEAR_UAV;
    if (g.sync[0] | g.sync[1]) & KEEP != 0 {
        return false;
    }
    match level {
        1 => g.access[0] & ACCESS_UNORDERED_ACCESS != 0 && g.access[1] & ACCESS_UNORDERED_ACCESS != 0,
        2 => true,
        _ => false,
    }
}

/// [`record`], the barriers as they are.
fn record_as_given(list7: &ID3D12GraphicsCommandList7, globals: &[Global], buffers: &[Buffer], textures: &[Texture]) {
    let kept: Vec<Global>;
    let level = barrier_probe();
    let globals = if level != 0 && !globals.is_empty() {
        kept = globals.iter().filter(|g| !probe_drops(g, level)).copied().collect();
        PROBE_DROPPED.fetch_add((globals.len() - kept.len()) as u64, std::sync::atomic::Ordering::Relaxed);
        if kept.is_empty() && buffers.is_empty() && textures.is_empty() {
            return;
        }
        &kept[..]
    } else {
        globals
    };
    let mut groups = [D3D12_BARRIER_GROUP::default(), D3D12_BARRIER_GROUP::default(), D3D12_BARRIER_GROUP::default()];
    let mut count = 0;
    if !globals.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: globals.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: globals.as_ptr().cast() },
        };
        count += 1;
    }
    if !buffers.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: buffers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: buffers.as_ptr().cast() },
        };
        count += 1;
    }
    if !textures.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: textures.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr().cast() },
        };
        count += 1;
    }
    // SAFETY: an open list; `Global` has `D3D12_GLOBAL_BARRIER`'s layout,
    // `Buffer` `D3D12_BUFFER_BARRIER`'s and `Texture` `D3D12_TEXTURE_BARRIER`'s,
    // the barriers outlive the call, and the resources they borrow are held by
    // the caller (the fed heap holds its card buffer for the run).
    unsafe { list7.Barrier(&groups[..count]) };
}

/// FRAME-GRAPH-1 (`crate::framegraph`, armed only): the title call's entries
/// as the frame graph names them, read from the call itself (not from what
/// the narrowing and the dedup left): a buffer entry by the title memory range
/// it names, a texture entry by its texture's memory range, an unknown group
/// as one entry that orders everything.
fn framegraph_entries(count: u32, groups: *const u8) -> Vec<crate::framegraph::Entry> {
    use crate::framegraph::{Entry, buffer_key, key_of};
    let mut out = Vec::new();
    if groups.is_null() || count > MOST_GROUPS {
        out.push(Entry::global(b'F', [SYNC_ALL; 2], [0; 2]));
        return out;
    }
    // SAFETY: the title passes `count` groups (as `read` reads them).
    let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    for group in groups {
        if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS {
            out.push(Entry::global(b'F', [SYNC_ALL; 2], [0; 2]));
            continue;
        }
        match group.kind {
            GROUP_BUFFER => {
                // SAFETY: the group holds `count` buffer barriers.
                let records = unsafe { std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize) };
                for r in records {
                    let mut e = Entry::global(b'B', r.sync, r.access);
                    e.key = buffer_key(r.resource as crate::object::This, r.offset, r.size);
                    out.push(e);
                }
            }
            GROUP_TEXTURE => {
                // SAFETY: the group holds `count` texture barriers.
                let records = unsafe { std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize) };
                for r in records {
                    let mut e = Entry::global(b'T', r.sync, r.access);
                    e.key = key_of(r.resource as crate::object::This);
                    e.layout = r.layout;
                    e.sub = r.sub[0];
                    e.flags = r.flags;
                    out.push(e);
                }
            }
            _ => out.push(Entry::global(b'F', [SYNC_ALL; 2], [0; 2])),
        }
    }
    out
}

/// A title call `(count, groups)` on `list`: read, and recorded as one
/// `Barrier` call of its buffer entries as global barriers (those
/// ordering execute-indirect widened for the clamp's read,
/// [`Read::widen`]) and its texture entries as texture barriers (nothing
/// when no entry is left), with the copies of depth textures' twins ahead
/// of and behind it ([`Read::twins`]). The list is told what the entries
/// say of each texture (`HostList::stated_batch`). Whether an entry orders
/// execute-indirect after it.
pub(crate) fn title_groups(list: &HostList, count: u32, groups: *const u8) -> bool {
    thread_local! {
        static READ: std::cell::RefCell<Read> = Default::default();
    }
    READ.with_borrow_mut(|read| {
        // SAFETY: a plain query on a live list.
        read.direct = unsafe { list.list7.GetType() } == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_DIRECT;
        self::read(count, groups, read);
        read.widen();
        read.host_access();
        if crate::sched::census_on() {
            crate::sched::enhanced_call(
                u64::from(read.buffer_entries),
                u64::from(read.texture_entries),
                read.kept.len() as u64,
                u64::from(read.dropped[0]),
                u64::from(read.dropped[1]),
                u64::from(read.full),
                u64::from(read.any_access),
                u64::from(read.refused),
            );
            crate::sched::narrow(read.buffers.len() as u64, u64::from(read.buffer_entries));
            crate::sched::classify_buffer_barriers(list.id(), &read.dep_buffers);
            for &t in &read.dep_textures {
                crate::sched::classify_texture_barrier(list.id(), t);
            }
            // Each kept global barrier orders every resource (REQUIRED if a write
            // is pending, else no hazard seen).
            for _ in 0..read.kept.len() {
                crate::sched::classify_global_barrier(list.id());
            }
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            let recorded = if read.kept.is_empty() && read.textures.is_empty() {
                "nothing recorded".to_owned()
            } else {
                format!(
                    "one Barrier call of {} global and {} texture barriers ({} twins given their depth textures, {} depth textures their twins)",
                    read.kept.len(),
                    read.textures.len(),
                    read.twins.iter().filter(|t| t.0).count(),
                    read.twins.iter().filter(|t| !t.0).count(),
                )
            };
            describe(count, groups, read, &recorded)
        });
        #[cfg(feature = "diagnostics")]
        stated(list, read);
        list.stated_batch(&read.copies, &mut read.textures, &read.says, &mut read.repairs);
        let bridged = !read.repairs.is_empty();
        // Insert backwards so the original batch indices remain valid.
        for (at, bridge) in read.repairs.drain(..).rev() {
            read.textures.insert(at, bridge);
            for index in read.zeroed.iter_mut().chain(&mut read.copied) {
                if *index >= at {
                    *index += 1;
                }
            }
        }
        let invalidates = read.invalidates_twin || !read.zeroed.is_empty() || !read.copied.is_empty();
        if invalidates {
            list.invalidate_twin();
        }
        if !read.twins.is_empty() {
            // (copies of depth twins are recorded around the call: Loom's buffer first)
            loom::work(list);
        }
        for (_, at, twin, sub) in read.twins.iter().filter(|t| !t.0) {
            list.twin_out(&read.copies[*at], twin, *sub);
        }
        if !read.textures.is_empty() && read.zeroed.is_empty() && read.copied.is_empty() && deep::on() {
            // (`LARP_DEEP_BARRIERS`: read-to-read entries left out, target and depth waits
            // narrowed; the list was told every entry's layout above; not a call with textures
            // to zero, which names its entries by their places)
            deep::refine_textures(&mut read.textures);
        }
        if crate::framegraph::armed() {
            let recorded = !(read.kept.is_empty() && read.buffers.is_empty() && read.textures.is_empty());
            crate::framegraph::barrier(list, "title", recorded, framegraph_entries(count, groups));
        }
        if !(read.kept.is_empty() && read.buffers.is_empty() && read.textures.is_empty()) {
            if !read.kept.is_empty() || !read.buffers.is_empty() {
                list.noted_barrier();
            }
            if crate::sched::census_on() {
                crate::sched::barrier_in(list.id());
            }
            #[cfg(feature = "diagnostics")]
            crate::passes::by(stats::SITE_TITLE);
            // (`LARP_COMPUTE_CHAIN*`, `LARP_BARRIER_COALESCE`, `LARP_SYNC_AFTER_COMPUTE`: narrowed, or buffered)
            if !read.zeroed.is_empty() || !read.copied.is_empty() {
                // (zeros go in behind this call's barriers: what Loom holds back first)
                loom::work(list);
                zero_textures(list, read);
            } else if !loom::title(
                list,
                &mut read.kept,
                &mut read.buffers,
                &mut read.textures,
                // (a bridge and the entry behind it keep the scopes that chain them, and
                // their order: neither narrowed nor held back)
                !read.twins.is_empty() || bridged,
            ) {
                list.noted(crate::emptylists::BARRIER);
                record(&list.list7, &read.kept, &read.buffers, &read.textures);
            }
            #[cfg(feature = "diagnostics")]
            recorded(list, stats::SITE_TITLE);
        }
        if invalidates {
            list.invalidate_twin();
        }
        for (_, at, twin, sub) in read.twins.iter().filter(|t| t.0) {
            list.twin_in(&read.copies[*at], twin, *sub);
        }
        // (The list holds the textures from here: `HostList::stated_batch`.)
        read.textures.clear();
        read.copies.clear();
        read.twins.clear();
        read.buffers.clear();
        read.dep_buffers.clear();
        read.dep_textures.clear();
        read.orders_indirect
    })
}

const SYNC_RENDER_TARGET: u32 = 0x40;
const ACCESS_RENDER_TARGET: u32 = 0x8;

/// What becomes of a texture in the alias pool's heap
/// (`crate::poolheap::pooled`) at a title entry that takes it into use out
/// of the undefined layout ([`taken`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Taken {
    /// Given zeros, by a clear of it as a render target.
    Cleared,
    /// Given zeros, by a copy: one that shaders write and that is no render
    /// target.
    Copied,
    // Left as it is, holding what shares its memory, and counted
    // ([`note_taken`]).
    /// Discarded into a layout only draws, clears, copies or resolves
    /// write it in.
    Written,
    /// With no discard flag.
    Kept,
    /// Of several samples.
    Samples,
    /// A depth texture, a render target of a typeless format (no view of it
    /// clears it, and D3D12 takes only a copy of a whole subresource as a
    /// target's initialisation, not [`copy_zeros`]' parts), or one that
    /// neither draws nor shaders write.
    Other,
}

/// What becomes of a pooled texture of resource flags `made`, `format` and
/// `samples` at a title entry of `layout` (before and after) and `flags`;
/// `None` where the entry does not take it into use.
///
/// The title discards textures straight into a layout its shaders read,
/// or read and write, and then reads texels it has not written (the Series
/// S profile's focus view samples two 1920x1080 targets so every frame; its
/// water reads a target a compute shader wrote part of): the console's
/// discard of a compressed target leaves its metadata saying cleared, and
/// the reads give zero. The host's discard leaves the memory as it is, here
/// other members' last writes: the focus view drew them as green and yellow
/// blocks, the water as fringes. A texture of memory of its own came out
/// right only because nothing else wrote that memory. So such a texture is
/// given zeros on the host instead.
fn taken(
    layout: [u32; 2],
    flags: u32,
    made: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
    format: u32,
    samples: u32,
) -> Option<Taken> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
    if layout[0] != LAYOUT_UNDEFINED || layout[1] == LAYOUT_UNDEFINED {
        return None;
    }
    let unordered = matches!(layout[1], LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS);
    let target = made.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    Some(if flags & 1 == 0 {
        Taken::Kept
    } else if written_layout(layout[1]) && !unordered {
        Taken::Written
    } else if samples > 1 {
        Taken::Samples
    } else if target && !typeless(format) {
        Taken::Cleared
    } else if !target && made.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
        Taken::Copied
    } else {
        Taken::Other
    })
}

/// Counts what became of pooled textures taken into use, and says the
/// counts once, some way into play: what is left as it is then names what a
/// picture still wrong with the pool shared may come from. Once the line is
/// said nothing is counted: a load, and no write to the shared counters.
fn note_taken(taken: Taken) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    /// A few hundred a frame: about half a minute.
    const SAID_AT: u64 = 1 << 17;
    static SEEN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    static ALL: AtomicU64 = AtomicU64::new(0);
    if ALL.load(Relaxed) >= SAID_AT {
        return;
    }
    SEEN[taken as usize].fetch_add(1, Relaxed);
    if ALL.fetch_add(1, Relaxed) + 1 == SAID_AT {
        let n = |taken: Taken| SEEN[taken as usize].load(Relaxed);
        tracing::info!(
            "alias pool: of the first {SAID_AT} times the title took a texture that shares memory into use, {} were given \
             zeros by a clear and {} by a copy; left holding what shares their memory: {} discarded to be drawn, cleared or \
             copied into, {} with no discard, {} of several samples, {} depth textures, typeless targets and others (said once)",
            n(Taken::Cleared),
            n(Taken::Copied),
            n(Taken::Written),
            n(Taken::Kept),
            n(Taken::Samples),
            n(Taken::Other),
        );
    }
}

/// A typeless format (`DXGI_FORMAT_*_TYPELESS`), which a render target view
/// cannot be made in.
fn typeless(format: u32) -> bool {
    matches!(format, 1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90 | 92 | 94 | 97)
}

/// Whether a pooled texture of host resource `flags` (the title's `0x1`
/// render target, `0x2` depth, `0x4` unordered access), host `format` and
/// `samples` is made with the render target flag added, so that
/// [`taken`] gives it zeros by a clear ([`Taken::Cleared`]) and not by a copy
/// of zeros ([`Taken::Copied`]): it has unordered access and no render
/// target or depth flag, one sample, a format that is not typeless (a view
/// of it as a render target needs its own format), and `renders` says the
/// host can render to the format.
///
/// A 3D texture qualifies: [`clear_range`] clears it through a view of all
/// its depth slices, one mip at a time.
fn clearable_with(flags: u32, format: u32, samples: u32, renders: impl Fn(u32) -> bool) -> bool {
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    flags & UNORDERED != 0 && flags & (TARGET | DEPTH) == 0 && samples == 1 && !typeless(format) && renders(format)
}

/// [`clearable_with`] for the host in use: false while there is none.
pub(crate) fn clearable(flags: u32, format: u32, samples: u32) -> bool {
    clearable_with(flags, format, samples, renders_to)
}

/// Whether the host can render to `format` (`D3D12_FORMAT_SUPPORT1_RENDER_TARGET`),
/// asked once a format. False while there is no host device, and for a
/// format number the table does not hold.
fn renders_to(format: u32) -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_DATA_FORMAT_SUPPORT, D3D12_FEATURE_FORMAT_SUPPORT, D3D12_FORMAT_SUPPORT1_RENDER_TARGET,
    };
    const YES: u8 = 1;
    const NO: u8 = 2;
    // Indexed by format number (DXGI's are all under 256); 0: not asked yet.
    static ANSWERS: [AtomicU8; 256] = [const { AtomicU8::new(0) }; 256];
    let Some(answer) = ANSWERS.get(format as usize) else { return false };
    match answer.load(Relaxed) {
        YES => return true,
        NO => return false,
        _ => {}
    }
    let Some(host) = crate::host::host() else { return false };
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    // SAFETY: a plain query into our own structure.
    let asked = unsafe {
        host.device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(), size_of_val(&support) as u32)
    };
    let renders = asked.is_ok() && support.Support1.0 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0 != 0;
    answer.store(if renders { YES } else { NO }, Relaxed);
    renders
}

/// The batches [`zero_textures`] records: the call's entries with each
/// picked entry (one per resource and subresource range) sent to
/// RENDER_TARGET in place, the clears' entries, and the transitions back.
///
/// A picked entry's own later entries in the same call naming the same
/// resource and range are dropped from the first batch: the resource is
/// in RENDER_TARGET then, not in the layout the picked entry named, so
/// recording them there would transition it out of RENDER_TARGET before
/// the clear (and from a layout it is not in). They collapse into the
/// picked entry: cleared once in RENDER_TARGET, then restored straight
/// to the last such entry's layout — the layout the title's chain ends
/// in.
///
/// An entry of the same resource, earlier or later, whose range overlaps
/// the picked entry's without being equal to it leaves the batch as the
/// title stated, with no clear ([`ranges_overlap`]): recording it against
/// the resource the clear has put in RENDER_TARGET would name a state it
/// is no longer in, and its own after layout could move the overlapping
/// part out of RENDER_TARGET before the clear. The check is symmetric, so
/// when both overlapping entries are picked neither is injected and the
/// whole conflicting set stands as the title stated it.
fn zeroed_batch(textures: &[Texture], zeroed: &[usize], scratch: &mut BatchScratch) {
    scratch.split(textures.len(), zeroed.len());
    for &i in zeroed {
        let t = textures[i];
        if scratch.cleared.iter().any(|&c| textures[c].resource == t.resource && textures[c].sub == t.sub) {
            continue;
        }
        // Where the chain ends is where the restore lands.
        let Some(last) = chain_end(textures, i) else { continue };
        scratch.cleared.push(i);
        let fin = textures[last];
        scratch.then.push(Texture {
            sync: [SYNC_RENDER_TARGET, fin.sync[1]],
            access: [ACCESS_RENDER_TARGET, fin.access[1]],
            layout: [LAYOUT_RENDER_TARGET, fin.layout[1]],
            resource: t.resource,
            sub: t.sub,
            flags: 0,
        });
        for j in i + 1..=last {
            if textures[j].resource == t.resource && textures[j].sub == t.sub {
                scratch.dropped[j] = true;
            }
        }
    }
    for (idx, t) in textures.iter().enumerate() {
        if scratch.dropped[idx] {
            continue;
        }
        let mut e = *t;
        if scratch.cleared.contains(&idx) {
            e.layout[1] = LAYOUT_RENDER_TARGET;
            e.access[1] = ACCESS_RENDER_TARGET;
            e.sync[1] = SYNC_RENDER_TARGET;
        }
        scratch.first.push(e);
    }
}

/// [`zeroed_batch`]'s working storage, kept per thread across calls
/// ([`BatchScratch`]): each call clears what the last left and reuses the
/// capacity, so no call allocates.
struct BatchScratch {
    cleared: Vec<usize>,
    dropped: Vec<bool>,
    then: Vec<Texture>,
    first: Vec<Texture>,
}

impl BatchScratch {
    fn new() -> Self {
        BatchScratch { cleared: Vec::new(), dropped: Vec::new(), then: Vec::new(), first: Vec::new() }
    }

    /// Clears the buffers and sizes them for this call: `dropped` one flag
    /// per entry, `then` room for the `zeroed` picks, `cleared` and `first`
    /// empty. [`zeroed_batch`] fills them through `scratch`.
    fn split(&mut self, textures: usize, zeroed: usize) {
        self.cleared.clear();
        self.dropped.clear();
        self.dropped.resize(textures, false);
        self.then.clear();
        self.then.reserve(zeroed);
        self.first.clear();
        self.first.reserve(textures);
    }
}

/// The last of the call's entries of picked entry `i`'s resource and range:
/// its layout is the one the title's chain ends in, so the one zeros given
/// at `i` must leave the texture in. `None` where the texture is given none
/// and the entries stand as the title stated them: another entry's range
/// overlaps the picked one without being equal to it ([`zeroed_batch`]), or
/// the chain ends in the undefined layout. There the call has let the
/// texture go, and may have taken another that shares its memory into use:
/// zeros written behind the call would land in that one.
fn chain_end(textures: &[Texture], i: usize) -> Option<usize> {
    let t = textures[i];
    let of = |e: &Texture| e.resource == t.resource;
    if textures.iter().any(|e| of(e) && e.sub != t.sub && ranges_overlap(t.sub, e.sub)) {
        return None;
    }
    let last = textures.iter().rposition(|e| of(e) && e.sub == t.sub)?;
    (textures[last].layout[1] != LAYOUT_UNDEFINED).then_some(last)
}

/// The barriers around the copies of zeros into the entries `copied`,
/// recorded behind the title's own batch: out of the layout that batch
/// leaves each texture in ([`chain_end`]) to where a copy writes it, and
/// back, one pair per resource and range. The title's entry stands as it
/// is, so its discard has made the texture's metadata valid before copies
/// that each write a part of it ([`zero_boxes`]). The first waits for
/// everything: what used the memory last may be any member of the pool.
fn copied_batch(textures: &[Texture], copied: &[usize]) -> (Vec<Texture>, Vec<Texture>) {
    let (mut there, mut back) = (Vec::<Texture>::new(), Vec::new());
    for &i in copied {
        let Some(last) = chain_end(textures, i) else { continue };
        let t = textures[last];
        if there.iter().any(|e| e.resource == t.resource && e.sub == t.sub) {
            continue;
        }
        there.push(Texture {
            sync: [SYNC_ALL, SYNC_COPY],
            access: [t.access[1], ACCESS_COPY_DEST],
            layout: [t.layout[1], LAYOUT_COPY_DEST],
            flags: 0,
            ..t
        });
        back.push(Texture {
            sync: [SYNC_COPY, t.sync[1]],
            access: [ACCESS_COPY_DEST, t.access[1]],
            layout: [LAYOUT_COPY_DEST, t.layout[1]],
            flags: 0,
            ..t
        });
    }
    (there, back)
}

/// A picked entry that waits for nothing (the title waits for the memory's
/// last use elsewhere, or not at all) waits for everything ahead of it:
/// the zeros are a write the title does not know of, and must not run
/// before the member that had the memory is done with it.
fn wait_for_the_memory(entry: &mut Texture) {
    if entry.sync[0] == SYNC_NONE {
        entry.sync[0] = SYNC_ALL;
    }
}

/// Whether two entries' subresource ranges of one resource can name a
/// subresource in common: the whole range meets every range; the single
/// form names one index and ignores the rest of its array
/// ([`subresource_in_range`]), so two singles meet when their indices are
/// equal; a single index cannot be placed against a range of mips and
/// slices without the texture's mip count, so it is always taken to meet
/// it; two ranges meet where their mip spans and slice spans cross.
/// Planes are not told apart (a clear takes plane 0 of each mip and slice
/// it names), so ranges differing only in planes are taken to meet.
fn ranges_overlap(a: [u32; 6], b: [u32; 6]) -> bool {
    if a == b {
        return true;
    }
    if a[0] == ALL_SUBRESOURCES || b[0] == ALL_SUBRESOURCES {
        return true;
    }
    let a_single = a[1] == 0;
    let b_single = b[1] == 0;
    if a_single && b_single {
        return a[0] == b[0];
    }
    if a_single || b_single {
        return true;
    }
    a[0] < b[0].saturating_add(b[1])
        && b[0] < a[0].saturating_add(a[1])
        && a[2] < b[2].saturating_add(b[3].max(1))
        && b[2] < a[2].saturating_add(a[3].max(1))
}

/// Records the call's barriers with the entries to clear ([`taken`]) sent to
/// RENDER_TARGET, clears what those name to zero, and takes them on to the
/// layout the title named (see [`zeroed_batch`] for a resource the call
/// names again after a picked entry); and behind them copies zeros into the
/// textures that cannot be cleared so ([`copied_batch`]). The clears' view slots are reserved
/// before any barrier is recorded: when they cannot be, the title's own
/// batch is recorded with nothing cleared and nothing restored, never a
/// transition through RENDER_TARGET as though the clear had happened
/// ([`zero_plan`]).
fn zero_textures(list: &HostList, read: &mut Read) {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    // One-time notices. Each flag is read before it is taken, so once set the
    // steady path only reads the flag — no shared cache-line write per call —
    // and the first event takes it, so each line is said exactly once.
    static SAID: AtomicBool = AtomicBool::new(false);
    static SKIPPED: AtomicBool = AtomicBool::new(false);
    for &i in read.zeroed.iter().chain(&read.copied) {
        wait_for_the_memory(&mut read.textures[i]);
    }
    // The most one clear of the picked entries takes, from each one's
    // texture: one reservation of this thread's view heap covers every
    // clear of the call ([`reserve_views`], [`clear_range`]).
    let needed = cleared_slots(&read.textures, &read.zeroed);
    // The batches live in this thread's scratch across calls: no call
    // allocates for its clears, the largest a call has needed is kept
    // ([`BatchScratch`]). A call that copies zeros makes those two batches
    // anew ([`copied_batch`]).
    SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let scratch = scratch.get_or_insert_with(BatchScratch::new);
        let planned = zero_plan(&read.textures, &read.zeroed, needed, reserve_views, scratch);
        // Said once, and the flag is only read on the steady path: once it
        // is set, no write touches the shared cache line per call.
        if planned.is_none() && !SKIPPED.load(Relaxed) {
            SKIPPED.store(true, Relaxed);
            tracing::warn!("alias pool: render target clears skipped, the view heap could not be grown (said once)");
        }
        // A failed plan leaves the title's own batch standing (nothing
        // cleared, nothing restored): `read.textures` is recorded as it is,
        // no clone. A planned one records the scratch's rewritten entries.
        let first: &[Texture] = if planned.is_some() { &scratch.first } else { &read.textures };
        list.noted(crate::emptylists::BARRIER);
        record(&list.list7, &read.kept, &read.buffers, first);
        for &i in &scratch.cleared {
            let t = &read.textures[i];
            // SAFETY: the texture is borrowed from `read.copies`, live for the call.
            let Some(texture) = (unsafe { ID3D12Resource::from_raw_borrowed(&t.resource) }) else { continue };
            clear_range(&list.list7, texture, t.sub);
        }
        // (Behind the title's batch and the clears, whose textures are others.)
        if !read.copied.is_empty()
            && let Some(zeros) = zero_texels()
        {
            let (there, back) = copied_batch(&read.textures, &read.copied);
            if !there.is_empty() {
                list.noted(crate::emptylists::BARRIER);
                record(&list.list7, &[], &[], &there);
                for t in &there {
                    // SAFETY: as above.
                    let Some(texture) = (unsafe { ID3D12Resource::from_raw_borrowed(&t.resource) }) else { continue };
                    copy_zeros(&list.list7, texture, t.sub, zeros);
                }
                scratch.then.extend(back);
            }
        }
        if !scratch.then.is_empty() {
            list.noted(crate::emptylists::BARRIER);
            record(&list.list7, &[], &[], &scratch.then);
        }
        // Said once, and only when a clear was really recorded: a plan
        // with nothing picked (every candidate rejected) clears nothing.
        // The flag is only read on the steady path: once set, no write
        // touches the shared cache line per call.
        if !scratch.cleared.is_empty() && !SAID.load(Relaxed) {
            SAID.store(true, Relaxed);
            tracing::info!(
                "alias pool: a render target the title takes into use for its shaders with discard is cleared to zero, as the \
                 console's discard leaves it (said once)"
            );
        }
    });
}

// This thread's scratch for [`zeroed_batch`], kept across calls and grown
// to the largest a call has needed: the batches are cleared and reused, so
// a call on the recording thread's barrier path allocates nothing.
thread_local! {
    static SCRATCH: std::cell::RefCell<Option<BatchScratch>> = const { std::cell::RefCell::new(None) };
}

/// The bytes of [`zero_texels`].
const ZERO_TEXELS: u64 = 8 << 20;

/// [`ZERO_TEXELS`] bytes of zeros in the card's memory, the source of
/// [`copy_zeros`]: a committed buffer as the system made it, which nothing
/// writes. Made at the first call, for the run.
fn zero_texels() -> Option<&'static ID3D12Resource> {
    static ZEROS: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();
    ZEROS
        .get_or_init(|| {
            let zeros = crate::host::host()?.uav_buffer(crate::hostmem::Pool::Copies, ZERO_TEXELS)?;
            crate::host::name(&zeros, || "zeros for the alias pool's textures".to_owned());
            Some(zeros)
        })
        .as_ref()
}

/// The boxes `[y, z, height, depth]` in which a subresource of `height`
/// rows of `pitch` bytes and `depth` slices is filled from a buffer of
/// [`ZERO_TEXELS`] bytes: whole slices, as many as it holds, or rows of one
/// slice. (A 3840x2160 texture of 8 bytes a texel is 63 MB: a buffer as
/// large would take memory from the card the pool is shared to save.)
fn zero_boxes(height: u32, depth: u32, pitch: u32) -> impl Iterator<Item = [u32; 4]> {
    let slice = u64::from(height) * u64::from(pitch);
    let (rows, slices) = if slice <= ZERO_TEXELS {
        (height, ZERO_TEXELS / slice.max(1))
    } else {
        ((ZERO_TEXELS / u64::from(pitch)) as u32, 1)
    };
    (0..depth)
        .step_by(slices as usize)
        .flat_map(move |z| (0..height).step_by(rows as usize).map(move |y| [y, z, rows.min(height - y), depth.min(z + slices as u32) - z]))
}

/// Copies zeros from `zeros` ([`zero_texels`]) into subresource range `sub`
/// (a [`Texture::sub`]) of colour texture `texture`, in COPY_DEST.
fn copy_zeros(list: &ID3D12GraphicsCommandList7, texture: &ID3D12Resource, sub: [u32; 6], zeros: &ID3D12Resource) {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else { return };
    // SAFETY: a plain query on a live resource.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels).max(1);
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize).max(1) };
    let (mip_range, slice_range) = clear_ranges(mips, slices, sub);
    for index in slice_range.flat_map(|slice| mip_range.clone().map(move |mip| mip + slice * mips)) {
        let mut whole = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query of the device for one subresource.
        unsafe { host.device.GetCopyableFootprints(&desc, index, 1, 0, Some(&mut whole), None, None, None) };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
        };
        for [y, z, height, depth] in zero_boxes(whole.Footprint.Height, whole.Footprint.Depth, whole.Footprint.RowPitch) {
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(zeros) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Height: height, Depth: depth, ..whole.Footprint },
                    },
                },
            };
            // SAFETY: an open list, a live texture the list holds
            // (`HostList::stated_batch`) and a buffer that is never let go.
            unsafe { list.CopyTextureRegion(&to, 0, y, z, &from, None) };
        }
    }
}

/// The batches [`zero_textures`] records: [`zeroed_batch`] of the call's
/// entries when the clears' `needed` view slots can be reserved, or `None`
/// when they cannot — then the title's own batch is recorded with nothing
/// cleared and nothing restored, never a transition through RENDER_TARGET
/// as though the clear had happened. Nothing to reserve (`needed` zero):
/// the injection stands without a reservation. The batches live in
/// `scratch`, reused across calls.
fn zero_plan(
    textures: &[Texture],
    zeroed: &[usize],
    needed: usize,
    reserve: impl FnOnce(usize) -> Result<(), ()>,
    scratch: &mut BatchScratch,
) -> Option<()> {
    if needed > 0 && reserve(needed).is_err() {
        // The caller records the title's own batch; the scratch's buffers
        // must not carry the last call's clears or restores into it.
        scratch.cleared.clear();
        scratch.then.clear();
        scratch.first.clear();
        return None;
    }
    zeroed_batch(textures, zeroed, scratch);
    Some(())
}

/// The render target view slots the most one of the clears of `zeroed`
/// takes: each picked entry's range cut to its texture's mips and slices,
/// as [`clear_range`] clears it. Entries the batch leaves (deduped, or
/// left as the title stated) are counted as well: the reservation is the
/// most a clear of the call could take.
fn cleared_slots(textures: &[Texture], zeroed: &[usize]) -> usize {
    use windows::Win32::Graphics::Direct3D12::*;
    let mut needed = 0usize;
    for &i in zeroed {
        // SAFETY: the texture is borrowed from `read.copies`, live for the call.
        let Some(texture) = (unsafe { ID3D12Resource::from_raw_borrowed(&textures[i].resource) }) else { continue };
        // SAFETY: a plain query on a live resource.
        let desc = unsafe { texture.GetDesc() };
        let mips = u32::from(desc.MipLevels).max(1);
        let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            1
        } else {
            u32::from(desc.DepthOrArraySize).max(1)
        };
        let (mip_range, slice_range) = clear_ranges(mips, slices, textures[i].sub);
        needed = needed.max(mip_range.len() * slice_range.len());
    }
    needed
}

/// Grows this thread's render target view heap to `capacity` slots, as the
/// clears of a call take them ([`RTV_VIEWS`], [`clear_range`]). Fails when
/// the host has no device or the heap cannot be made.
fn reserve_views(capacity: usize) -> Result<(), ()> {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else { return Err(()) };
    RTV_VIEWS.with(|views| {
        let mut views = views.borrow_mut();
        if views.as_ref().is_none_or(|(_, held)| *held < capacity as u32) {
            // SAFETY: a plain creation on our device.
            let made = unsafe {
                host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: capacity.max(16) as u32,
                    ..Default::default()
                })
            };
            let Ok(made) = made else { return Err(()) };
            *views = Some((made, capacity.max(16) as u32));
        }
        Ok(())
    })
}

// This thread's render target view heap for the clears of a call
// ([`clear_range`]), grown to the most a call has needed
// ([`reserve_views`]). (A clear's view is read when the clear is
// recorded, as for every non-shader-visible view, so the slots are free
// again once the call returns.)
thread_local! {
    static RTV_VIEWS: std::cell::RefCell<Option<(ID3D12DescriptorHeap, u32)>> = const { std::cell::RefCell::new(None) };
}

/// The kind of render target view a clear's view of a texture takes:
/// every texture dimension the allocator places a render target in (its
/// `d3d12ma` resource classes) has one, so no pooled target's clear is
/// silently skipped. `array`: more than one array slice.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RtvKind {
    Texture1D,
    Texture1DArray,
    Texture2D,
    Texture2DArray,
    Texture3D,
}

/// The [`RtvKind`] of a texture of `dimension`, which has more than one
/// array slice: none for a buffer, which is no render target.
fn rtv_kind(dimension: D3D12_RESOURCE_DIMENSION, array: bool) -> Option<RtvKind> {
    use windows::Win32::Graphics::Direct3D12::*;
    match dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => Some(if array { RtvKind::Texture1DArray } else { RtvKind::Texture1D }),
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => Some(if array { RtvKind::Texture2DArray } else { RtvKind::Texture2D }),
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => Some(RtvKind::Texture3D),
        _ => None,
    }
}

/// Clears subresource range `sub` (a [`Texture::sub`]) of render target
/// `texture`, in RENDER_TARGET, to zero.
fn clear_range(list: &ID3D12GraphicsCommandList7, texture: &ID3D12Resource, sub: [u32; 6]) {
    use windows::Win32::Graphics::Direct3D12::*;
    // SAFETY: a plain query on a live resource.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels).max(1);
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize).max(1) };
    let (mip_range, slice_range) = clear_ranges(mips, slices, sub);
    let count = mip_range.len() as u32 * slice_range.len() as u32;
    if count == 0 {
        return;
    }
    let Some(host) = crate::host::host() else { return };
    RTV_VIEWS.with(|views| {
        let held = views.borrow();
        let Some((heap, _)) = held.as_ref() else { return };
        // SAFETY: plain queries of a live heap and device.
        let (start, step) = unsafe {
            (heap.GetCPUDescriptorHandleForHeapStart(), host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV))
        };
        let mut slot = 0usize;
        for mip in mip_range {
            for slice in slice_range.clone() {
                let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + slot * step as usize };
                slot += 1;
                let mut view = D3D12_RENDER_TARGET_VIEW_DESC { Format: desc.Format, ..Default::default() };
                match rtv_kind(desc.Dimension, desc.DepthOrArraySize > 1) {
                    Some(RtvKind::Texture3D) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
                        view.Anonymous.Texture3D = D3D12_TEX3D_RTV { MipSlice: mip, FirstWSlice: 0, WSize: u32::MAX };
                    }
                    Some(RtvKind::Texture2DArray) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                        view.Anonymous.Texture2DArray =
                            D3D12_TEX2D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1, PlaneSlice: 0 };
                    }
                    Some(RtvKind::Texture2D) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
                        view.Anonymous.Texture2D = D3D12_TEX2D_RTV { MipSlice: mip, PlaneSlice: 0 };
                    }
                    Some(RtvKind::Texture1DArray) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1DARRAY;
                        view.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1 };
                    }
                    Some(RtvKind::Texture1D) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1D;
                        view.Anonymous.Texture1D = D3D12_TEX1D_RTV { MipSlice: mip };
                    }
                    None => return,
                }
                // SAFETY: a slot of our heap no other clear of this call
                // uses, a live resource and a view of a subresource it has.
                unsafe {
                    host.device.CreateRenderTargetView(texture, Some(&view), handle);
                    list.ClearRenderTargetView(handle, &[0.0; 4], None);
                }
            }
        }
    });
}

/// The mips and slices [`clear_range`] clears for a barrier's subresource
/// range `sub` of a texture of `mips` levels and `slices` slices: all, one
/// subresource by index (`sub[1] == 0`), or a range of each, cut to the
/// texture's.
fn clear_ranges(mips: u32, slices: u32, sub: [u32; 6]) -> (std::ops::Range<u32>, std::ops::Range<u32>) {
    if sub[0] == ALL_SUBRESOURCES {
        (0..mips, 0..slices)
    } else if sub[1] == 0 {
        let (mip, slice) = (sub[0] % mips, (sub[0] / mips) % slices);
        (mip..mip + 1, slice..slice + 1)
    } else {
        // (A count may be `u32::MAX`, all that remain: as `twin_copy_indices`.)
        (sub[0]..sub[0].saturating_add(sub[1]).min(mips), sub[2]..sub[2].saturating_add(sub[3].max(1)).min(slices))
    }
}

/// A legacy transition of the title's (`ResourceBarrier`) of title texture
/// `resource` from state `before` to `after`, of one subresource or all
/// (`u32::MAX`): the texture barrier between the layouts the specification
/// gives the two states, with every access either holds, recorded as a
/// title entry is ([`title_groups`]). A title texture is driven by
/// enhanced barriers alone.
pub(crate) fn title_transition(list: &HostList, resource: usize, subresource: u32, before: u32, after: u32) {
    let record = TextureRecord {
        sync: [SYNC_ALL, SYNC_ALL],
        access: [ACCESS_COMMON, ACCESS_COMMON],
        layout: [state_layout(before), state_layout(after)],
        resource,
        sub: [subresource, 0, 0, 0, 0, 0],
        flags: 0,
        _pad: 0,
    };
    let group = Group { kind: GROUP_TEXTURE, count: 1, records: std::ptr::from_ref(&record).cast() };
    title_groups(list, 1, std::ptr::from_ref(&group).cast());
}

/// The title's wait for earlier work (pipeline sync 0x420) on `list`: a
/// global barrier ALL / COMMON to ALL / COMMON.
pub(crate) fn sync_wait(list: &HostList) {
    loom::work(list);
    list.noted_barrier();
    if crate::sched::census_on() {
        crate::sched::title_sync(false);
        crate::sched::barrier_in(list.id());
        crate::sched::classify_flush(list.id());
    }
    if crate::framegraph::armed() {
        crate::framegraph::barrier(list, "sync", true, vec![crate::framegraph::Entry::global(b'F', FULL.sync, FULL.access)]);
    }
    #[cfg(feature = "diagnostics")]
    crate::passes::by(stats::SITE_SYNC);
    list.noted(crate::emptylists::BARRIER);
    record(&list.list7, &[FULL], &[], &[]);
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_SYNC);
}

/// The title's wait for earlier work as [`sync_wait`] records it, into
/// `list`, a list of ours; the error of its cast to
/// `ID3D12GraphicsCommandList7` if that fails (the host device's lists
/// have the interface, `crate::host` `enhanced_barriers`).
pub(crate) fn sync_on(list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
    record(&list.cast()?, &[FULL], &[], &[]);
    Ok(())
}

/// What `crate::barriers` keeps of a host list's draws and barrier calls
/// (`crate::host::HostList::barrier_marks`), for the list numbered `id`
/// ([`HostList::id`]): taken anew when the number is not the list's now.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Marks {
    id: u64,
    /// A key of the target set of the list's last draw, and the barrier
    /// calls recorded since ([`drawn`]).
    targets: u64,
    since_draw: u32,
    /// Barrier calls of any kind recorded into the list ([`recorded`],
    /// [`other_barrier`]).
    calls: u64,
    /// The title's barrier calls ordering execute-indirect after them, and
    /// its syncs 0x420 ([`title_ordered_indirect`]).
    ordering: u64,
    /// The layout the title's barriers in this list last stated of each
    /// texture they named ([`stated`]): of the whole texture, or none where
    /// its last entry named a range of subresources.
    stated: std::collections::HashMap<usize, Option<u32>>,
    /// The uses in this list of textures no barrier of the list had named,
    /// each its texture, the host state the use needs and the use's place
    /// in the code: counted when the list is submitted ([`submitted`]).
    pending: Vec<(usize, u32, (&'static str, u32))>,
}

#[cfg(feature = "diagnostics")]
fn marks(list: &HostList) -> Option<std::sync::MutexGuard<'_, Marks>> {
    // Gate both sides here so no list queues uses that submission won't drain.
    if !crate::copystat::deep_checks() {
        return None;
    }
    let mut marks = list.barrier_marks();
    let id = list.id();
    if marks.id != id {
        *marks = Marks { id, ..Default::default() };
    }
    Some(marks)
}

/// Diagnostics: the layouts a title call states of its textures are kept
/// for the list ([`Marks::stated`]), for [`used`] and
/// [`submitted`]. (A texture a call names both whole and by a range counts
/// as named by the range: the call's order between the two is not kept.)
#[cfg(feature = "diagnostics")]
fn stated(list: &HostList, read: &Read) {
    if read.told.is_empty() && read.ranged_named.is_empty() {
        return;
    }
    let Some(mut marks) = marks(list) else { return };
    for &(resource, after) in &read.told {
        marks.stated.insert(resource, Some(after));
    }
    for &resource in &read.ranged_named {
        marks.stated.insert(resource, None);
    }
}

/// The host states a texture in layout `layout` (a `D3D12_BARRIER_LAYOUT`)
/// may be used in, by the enhanced barriers specification's table of the
/// accesses each layout is compatible with: shader reads 0x40 | 0x80, depth
/// read 0x20 and write 0x10, render target 0x4, unordered access 0x8, copy
/// destination 0x400 and source 0x800, resolve destination 0x1000 and
/// source 0x2000; as the host has the title's layout ([`side`]). A layout
/// not in the table holds none.
#[cfg(feature = "diagnostics")]
fn layout_holds(layout: u32) -> u32 {
    const SHADER: u32 = 0x40 | 0x80;
    match layout {
        // COMMON; GENERIC_READ.
        0 => SHADER | 0x400 | 0x800,
        1 => SHADER | 0x800,
        // RENDER_TARGET, UNORDERED_ACCESS, DEPTH_STENCIL_WRITE and _READ,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST, RESOLVE_SOURCE and _DEST.
        2 => 0x4,
        3 => 0x8,
        4 => 0x10 | 0x20,
        5 => 0x20,
        6 => SHADER | 0x800,
        7 => 0x800,
        8 => 0x400,
        9 => 0x2000,
        10 => 0x1000,
        // The back buffer handed to the display: the common layout on the
        // host ([`side`]).
        31 => SHADER | 0x400 | 0x800,
        // The direct queue's COMMON, GENERIC_READ, UNORDERED_ACCESS,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST.
        18 => SHADER | 0x400 | 0x800 | 0x8,
        19 => SHADER | 0x800 | 0x20 | 0x2000,
        20 => 0x8,
        21 => SHADER,
        22 => 0x800,
        23 => 0x400,
        _ => 0,
    }
}

/// Diagnostics: a command of the title's in `list` uses title texture
/// `resource` in a way that needs host state `wanted` (the legacy state of
/// the use: a target, a depth target read or written, a shader's read or
/// unordered access, a copy's or resolve's side), at `at` in the code.
/// Counted by what the title's own barriers said of the texture
/// ([`stats::Moved`]): the layer records no layout change for the use, so
/// the layout the title states must hold it. With a barrier of the texture
/// in the list already, by that; else when the list is submitted
/// ([`submitted`]), by the barriers of the lists submitted before it: the
/// title states a list's first use of a texture in a list of its own,
/// recorded when the lists are submitted and submitted ahead of them
/// (`gctx_barrier_record_transition`'s first uses).
#[cfg(feature = "diagnostics")]
pub(crate) fn used(list: &HostList, resource: usize, wanted: u32, at: &'static std::panic::Location<'static>) {
    use stats::Moved;
    let site = (at.file(), at.line());
    let said = {
        let Some(mut marks) = marks(list) else { return };
        let Some(&said) = marks.stated.get(&resource) else {
            marks.pending.push((resource, wanted, site));
            return;
        };
        said
    };
    count_move(said, wanted, site, [Moved::Stated, Moved::Other, Moved::Ranged]);
}

/// Diagnostics: `list` is submitted, in the title's order. Its uses of
/// textures no barrier of its own had named ([`used`]) are counted
/// by what the lists submitted before it said, and what its own barriers
/// say is kept for the lists after it ([`stats::NAMED`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn submitted(list: &HostList) {
    use stats::Moved;
    let (pending, stated) = {
        let Some(mut marks) = marks(list) else { return };
        let stated: Vec<(usize, Option<u32>)> = marks.stated.iter().map(|(&r, &s)| (r, s)).collect();
        (std::mem::take(&mut marks.pending), stated)
    };
    if pending.is_empty() && stated.is_empty() {
        return;
    }
    let said: Vec<Option<Option<u32>>> = {
        let mut named = stats::NAMED.lock().unwrap_or_else(|e| e.into_inner());
        let named = named.get_or_insert_with(Default::default);
        let said = pending.iter().map(|p| named.get(&p.0).copied()).collect();
        named.extend(stated);
        said
    };
    for (&(_, wanted, site), said) in pending.iter().zip(said) {
        match said {
            Some(said) => count_move(said, wanted, site, [Moved::EarlierStated, Moved::EarlierOther, Moved::EarlierRanged]),
            None => count_move(None, wanted, site, [Moved::Never; 3]),
        }
    }
}

/// One use counted ([`stats::MOVED`]): `said`, the layout
/// the title's last barrier left the whole texture in (none: it named a
/// range), holds host state `wanted`, does not, or is none, as `classes`.
#[cfg(feature = "diagnostics")]
fn count_move(said: Option<u32>, wanted: u32, site: (&'static str, u32), classes: [stats::Moved; 3]) {
    // (The common state, no bit: held by the common layouts alone.)
    let holds = |layout: u32| {
        if wanted == 0 { matches!(layout, 0 | 18) } else { layout_holds(layout) & wanted == wanted }
    };
    let class = match said {
        Some(layout) if holds(layout) => classes[0],
        Some(layout) => {
            let mut other = stats::MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner());
            *other.get_or_insert_with(Default::default).entry((layout, wanted)).or_insert(0) += 1;
            classes[1]
        }
        None => classes[2],
    };
    let mut moved = stats::MOVED.lock().unwrap_or_else(|e| e.into_inner());
    moved.get_or_insert_with(Default::default).entry(site).or_insert([0; 7])[class as usize] += 1;
}

/// A host barrier call of site `site` was recorded into `list`.
#[cfg(feature = "diagnostics")]
pub(crate) fn recorded(list: &HostList, site: usize) {
    stats::add(site, 1);
    let Some(mut marks) = marks(list) else { return };
    marks.since_draw += 1;
    marks.calls += 1;
}

/// A barrier call of no site above was recorded into `list` (the title's
/// legacy barriers): for [`epochs`] only.
#[cfg(feature = "diagnostics")]
pub(crate) fn other_barrier(list: &HostList) {
    if let Some(mut marks) = marks(list) {
        marks.calls += 1;
    }
}

/// A title barrier call with an entry ordering execute-indirect after it,
/// or a sync 0x420, was recorded into `list`: for [`epochs`].
#[cfg(feature = "diagnostics")]
pub(crate) fn title_ordered_indirect(list: &HostList) {
    if let Some(mut marks) = marks(list) {
        marks.ordering += 1;
    }
}

/// The barrier calls of any kind recorded into `list` so far, and the
/// title's calls ordering execute-indirect ([`Marks`]): what
/// `crate::draw::State`'s count of unordered views compares. Absent when
/// the checks are disabled.
#[cfg(feature = "diagnostics")]
pub(crate) fn epochs(list: &HostList) -> Option<(u64, u64)> {
    let marks = marks(list)?;
    Some((marks.calls, marks.ordering))
}

/// A draw into the target set `targets` (a key of its handles) is
/// recorded into `list`: the barrier calls recorded since the list's last
/// draw into the same set are counted (each may end a render pass that
/// the draws could have shared).
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn(list: &HostList, targets: u64) {
    let Some(mut marks) = marks(list) else { return };
    if marks.targets == targets {
        stats::add(stats::BETWEEN_DRAWS, u64::from(marks.since_draw));
    }
    marks.targets = targets;
    marks.since_draw = 0;
}

/// What orders the record of an indirect execution of the title's own
/// record on the host (counted).
#[cfg(feature = "diagnostics")]
pub(crate) enum Execution {
    /// Unclamped, the record in an unordered access range bound earlier in
    /// its host list; whether a title barrier ordering execute-indirect
    /// stands after the last such bind.
    Bound(bool),
    /// Unclamped, the record bound as a UAV nowhere earlier in its host
    /// list (written in another list, or not by a shader).
    Elsewhere,
    /// Clamped (the clamp reads the record in a shader).
    Clamped,
}

/// An indirect execution of the title's record, `first` of its host list.
#[cfg(feature = "diagnostics")]
pub(crate) fn execution(e: Execution, first: bool) {
    stats::add(
        match e {
            Execution::Bound(true) => stats::INDIRECT_BOUND_ORDERED,
            Execution::Bound(false) => stats::INDIRECT_BOUND_OPEN,
            Execution::Elsewhere => stats::INDIRECT_ELSEWHERE,
            Execution::Clamped => stats::INDIRECT_CLAMPED,
        },
        1,
    );
    if first {
        stats::add(stats::INDIRECT_FIRST, 1);
    }
}

/// A command binding an unordered access view that a command which may
/// store bound earlier in its host list, with no barrier call between
/// (`indirect`: an indirect execution), counted.
#[cfg(feature = "diagnostics")]
pub(crate) fn unordered(indirect: bool) {
    stats::add(if indirect { stats::UNORDERED_INDIRECT } else { stats::UNORDERED_OTHER }, 1);
}

/// A pipeline sync of the title's: vt+0x418 (`cache`, a cache write-back
/// or invalidate) or vt+0x420 (a wait for earlier work), counted and noted.
#[cfg(feature = "diagnostics")]
pub(crate) fn sync_seen(list: &HostList, cache: bool, flags: u32, control: u32, recorded: &str) {
    stats::add(if cache { stats::SYNC_418 } else { stats::SYNC_420 }, 1);
    list.note_op(|| {
        format!(
            "pipeline sync {} flags {flags:#x} control {control:#x}: {recorded}",
            if cache { "0x418 (caches)" } else { "0x420 (wait for earlier work)" }
        )
    });
}

#[cfg(feature = "diagnostics")]
pub(crate) mod stats {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::Global;

    pub(crate) const CALLS: usize = 0;
    pub(crate) const BUFFER_ENTRIES: usize = 1;
    pub(crate) const TEXTURE_ENTRIES: usize = 2;
    pub(crate) const PASSED: usize = 3;
    pub(crate) const DROPPED_BEFORE: usize = 4;
    pub(crate) const DROPPED_AFTER: usize = 5;
    pub(crate) const EMPTY_CALLS: usize = 6;
    pub(crate) const UNKNOWN_GROUPS: usize = 7;
    pub(crate) const UNKNOWN_VALUES: usize = 8;
    pub(crate) const CALLS_ORDERING_INDIRECT: usize = 9;
    pub(crate) const INDIRECT_FIRST: usize = 10;
    pub(crate) const INDIRECT_BOUND_ORDERED: usize = 11;
    pub(crate) const INDIRECT_BOUND_OPEN: usize = 12;
    pub(crate) const INDIRECT_ELSEWHERE: usize = 13;
    pub(crate) const INDIRECT_CLAMPED: usize = 14;
    pub(crate) const SITE_TITLE: usize = 15;
    pub(crate) const SITE_COPY_BEFORE: usize = 16;
    pub(crate) const SITE_COPY_BETWEEN: usize = 17;
    pub(crate) const SITE_COPY_AFTER: usize = 18;
    pub(crate) const SITE_DUMP: usize = 19;
    pub(crate) const SITE_SYNC: usize = 20;
    pub(crate) const BETWEEN_DRAWS: usize = 21;
    pub(crate) const SYNC_418: usize = 22;
    pub(crate) const SYNC_420: usize = 23;
    pub(crate) const SITE_CLAMP_AFTER: usize = 24;
    pub(crate) const UNORDERED_INDIRECT: usize = 25;
    pub(crate) const UNORDERED_OTHER: usize = 26;
    pub(crate) const ANY_ACCESS: usize = 27;
    pub(crate) const TEXTURES_PASSED: usize = 28;
    pub(crate) const TEXTURES_REFUSED: usize = 29;
    pub(crate) const BRACKETS: usize = 30;
    pub(crate) const TWINS_IN: usize = 31;
    pub(crate) const TWINS_OUT: usize = 32;
    pub(crate) const TWINS_NOT: usize = 33;
    const COUNTERS: usize = 34;

    static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
    /// Entries by their four values (all read, kept or not).
    pub(crate) static PAIRS: Mutex<Option<HashMap<Global, u64>>> = Mutex::new(None);
    /// Buffer entries by the object they name.
    pub(crate) static OBJECTS: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

    pub(crate) fn add(c: usize, n: u64) {
        COUNT[c].fetch_add(n, Relaxed);
    }

    /// What the title's barriers said of a texture a command of the
    /// title's uses (`super::used`). The last one in the same list: left the
    /// whole texture in a layout that holds the use; in one that does not;
    /// named a range of its subresources. With none in the list yet, the
    /// last one of the lists submitted before it (`super::submitted`), the
    /// same three. Or no barrier of the title's in a list submitted before
    /// named the texture.
    #[derive(Clone, Copy)]
    pub(crate) enum Moved {
        Stated = 0,
        Other = 1,
        Ranged = 2,
        EarlierStated = 3,
        EarlierOther = 4,
        EarlierRanged = 5,
        Never = 6,
    }
    /// The uses by their place in the code and [`Moved`].
    pub(crate) static MOVED: Mutex<Option<HashMap<(&'static str, u32), [u64; 7]>>> = Mutex::new(None);
    /// Those of [`Moved::Other`] and [`Moved::EarlierOther`] by the
    /// title's layout and the host state the use needs.
    pub(crate) static MOVED_OTHER: Mutex<Option<HashMap<(u32, u32), u64>>> = Mutex::new(None);
    /// The textures a title barrier named in a list submitted so far, each
    /// with the layout the last one left the whole of it in (none: it named
    /// a range), in the order of submission. By the resource object's
    /// address: one made again at an address has what was said of the one
    /// before.
    pub(crate) static NAMED: Mutex<Option<HashMap<usize, Option<u32>>>> = Mutex::new(None);

    /// The barrier lines of the diagnostics report, per frame.
    pub(crate) fn report(frames: f64) {
        let c: Vec<f64> = COUNT.iter().map(|a| a.swap(0, Relaxed) as f64 / frames).collect();
        let pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let objects = OBJECTS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut objects: Vec<(usize, u64)> = objects.into_iter().collect();
        objects.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let most = objects.first().map_or_else(
            || "none".to_owned(),
            |&(object, n)| {
                let size = crate::resource::buffer_bytes(object as crate::object::This)
                    .map_or_else(|| "not a title buffer now".to_owned(), |(_, size)| format!("{size:#x} bytes"));
                format!("{:.1} name the most-named object {object:#x} ({size})", n as f64 / frames)
            },
        );
        let others: u64 = objects.iter().skip(1).map(|&(_, n)| n).sum();
        tracing::debug!(
            "  title barriers per frame: {:.1} calls ({:.1} with nothing passed to the host, {:.1} with an entry \
             ordering execute-indirect after it); entries {:.1} buffer, {:.1} texture; of the buffer entries {:.1} \
             kept as global barriers ({:.1} of them given any access, their pair being none a global barrier takes), \
             dropped {:.1} with SyncBefore NONE and {:.1} with SyncAfter NONE; of the texture entries {:.1} passed as \
             texture barriers on their host textures and {:.1} not (the host refused the texture; must be 0); {:.1} \
             groups of an unknown type or count and {:.1} entries with a value outside the title's mappings, each \
             made a full barrier; of the buffer entries {most}, {:.1} name {} other objects",
            c[CALLS],
            c[EMPTY_CALLS],
            c[CALLS_ORDERING_INDIRECT],
            c[BUFFER_ENTRIES],
            c[TEXTURE_ENTRIES],
            c[PASSED],
            c[ANY_ACCESS],
            c[DROPPED_BEFORE],
            c[DROPPED_AFTER],
            c[TEXTURES_PASSED],
            c[TEXTURES_REFUSED],
            c[UNKNOWN_GROUPS],
            c[UNKNOWN_VALUES],
            others as f64 / frames,
            objects.len().saturating_sub(1),
        );
        tracing::debug!(
            "  the layer's own on title textures per frame: {:.1} subresource ranges taken to a copy layout and back at \
             a submission (uploads, the copy back, the capture, the present); at the title's barriers of depth \
             textures with a colour twin, {:.1} twins given what the depth texture holds (entering UNORDERED_ACCESS) \
             and {:.1} depth textures what the twin holds (leaving it), {:.1} not given (a range of a depth texture \
             with a stencil plane; must be 0)",
            c[BRACKETS],
            c[TWINS_IN],
            c[TWINS_OUT],
            c[TWINS_NOT],
        );
        {
            let moved = MOVED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let other = MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let mut sites: Vec<((&'static str, u32), [u64; 7])> = moved.into_iter().collect();
            sites.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
            let mut all = [0u64; 7];
            for (_, n) in &sites {
                for (a, n) in all.iter_mut().zip(n) {
                    *a += n;
                }
            }
            let per = |n: u64| n as f64 / frames;
            let row = |n: &[u64; 7]| {
                let n: Vec<String> = n.iter().map(|&n| format!("{:.1}", per(n))).collect();
                n.join(" / ")
            };
            let by_site: Vec<String> = sites
                .iter()
                .take(16)
                .map(|((file, line), n)| format!("{}:{line} {}", file.rsplit(['/', '\\']).next().unwrap_or(file), row(n)))
                .collect();
            let mut other: Vec<((u32, u32), u64)> = other.into_iter().collect();
            other.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
            let other: Vec<String> = other
                .iter()
                .take(8)
                .map(|((layout, wanted), n)| {
                    format!("layout {} for state {wanted:#x} {:.1}", super::layout_name(*layout), per(*n))
                })
                .collect();
            tracing::debug!(
                "  uses of title textures by the title's commands per frame (once a list and texture and kind of use), by \
                 what the title's barriers said of the texture (its last one in the same list left the whole texture \
                 in a layout that holds the use / in one that does not / named a range of it / none in the list yet, \
                 and the last one of the lists submitted before it left it in a layout that holds the use / in one \
                 that does not / named a range of it / no title barrier submitted before named it: a texture the \
                 title does not track, in the common layout): {} in all; by the use's place in the code: {}; those \
                 in a layout that does not hold the use (must be none): {}",
                row(&all),
                by_site.join("; "),
                if other.is_empty() { "none".to_owned() } else { other.join(", ") },
            );
        }
        let mut pairs: Vec<(Global, u64)> = pairs.into_iter().collect();
        pairs.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let all = pairs.len();
        let top: Vec<String> =
            pairs.iter().take(10).map(|(g, n)| format!("{} {:.1}", g.text(), *n as f64 / frames)).collect();
        tracing::debug!(
            "  title barrier entries per frame by their values, the ten most frequent of {all}: {}",
            top.join(", ")
        );
        tracing::debug!(
            "  indirect executions of the title's own record per frame, by what orders the record: {:.1} unclamped \
             with the record in a UAV range bound earlier in its host list, {:.1} of them with a title barrier \
             ordering execute-indirect after the last such bind and {:.1} with none; {:.1} unclamped with the record \
             bound as a UAV nowhere earlier in its host list (written in another list or not by a shader: the dump's \
             scan places them); {:.1} clamped; {:.1} the first of their host list",
            c[INDIRECT_BOUND_ORDERED] + c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_BOUND_ORDERED],
            c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_ELSEWHERE],
            c[INDIRECT_CLAMPED],
            c[INDIRECT_FIRST],
        );
        tracing::debug!(
            "  commands per frame binding an unordered access view that a command which may store bound earlier in \
             the same host list, with no barrier call between: {:.1} indirect executions, {:.1} draws and dispatches \
             (views: textures by resource, buffers by title range, root views by address and set size, a table \
             entry's first view; views a program picks from the heap by index are not seen)",
            c[UNORDERED_INDIRECT],
            c[UNORDERED_OTHER],
        );
        tracing::debug!(
            "  host barrier calls per frame by site: {:.1} for the title's groups, {:.1} before, {:.1} between and \
             {:.1} after copies on the card, {:.1} before the dump's copies, {:.1} for pipeline syncs, {:.1} after a \
             clamp; {:.1} of these between \
             two draws of one target set in a host list (an upper bound on the render passes they end); pipeline \
             syncs seen: {:.1} 0x420, {:.1} 0x418",
            c[SITE_TITLE],
            c[SITE_COPY_BEFORE],
            c[SITE_COPY_BETWEEN],
            c[SITE_COPY_AFTER],
            c[SITE_DUMP],
            c[SITE_SYNC],
            c[SITE_CLAMP_AFTER],
            c[BETWEEN_DRAWS],
            c[SYNC_420],
            c[SYNC_418],
        );
    }
}

#[cfg(test)]
mod scope_hardware_test;

#[cfg(test)]
mod tests {
    use super::*;

    /// `LARP_RAM_TWIN_LAZY=2`, and 3 for one the title created in that layout: the title's entry that
    /// takes a depth texture with no twin out of unordered access is the texture's barrier alone: no
    /// twin is made for it and none copied back.
    #[test]
    fn out_of_unordered_access_with_no_twin_is_a_plain_barrier() {
        let level = crate::resource::TwinLevel::new(2);
        plain_out_of_unordered_access(LAYOUT_COMMON);
        level.set(3);
        plain_out_of_unordered_access(LAYOUT_COMMON);
        plain_out_of_unordered_access(LAYOUT_UNORDERED_ACCESS);
    }

    fn plain_out_of_unordered_access(created_in: u32) {
        let Some(depth) = crate::resource::Twinless::new(created_in) else {
            eprintln!("no WARP device: skipped");
            return;
        };
        let mut read = Read::default();
        read.texture(&TextureRecord {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            resource: depth.0 as usize,
            sub: WHOLE,
            flags: 0,
            _pad: 0,
        });
        assert_eq!((read.textures.len(), read.twins.len(), read.refused), (1, 0, 0));
        assert!(crate::resource::twin_left(depth.0));
    }

    #[test]
    fn the_layouts_shaders_write_in_are_told_apart() {
        for layout in [LAYOUT_UNORDERED_ACCESS, LAYOUT_DIRECT_UNORDERED_ACCESS, 18, 24, 26] {
            assert!(writes_unordered(layout), "{layout}");
        }
        for layout in [LAYOUT_UNDEFINED, LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_SHADER_RESOURCE, 19, 25] {
            assert!(!writes_unordered(layout), "{layout}");
        }
    }

    #[test]
    fn a_port_switch_reads_off_on_and_alt() {
        use super::{Port, alt_period, port_of};
        for off in [None, Some(""), Some("0"), Some("off"), Some("x"), Some("alternate")] {
            assert_eq!(port_of(off), Port::Off, "{off:?}");
        }
        for on in ["1", "on", " TRUE ", "yes"] {
            assert_eq!(port_of(Some(on)), Port::On, "{on:?}");
        }
        assert_eq!((port_of(Some("alt")), port_of(Some(" ALT "))), (Port::Alt, Port::Alt));
        for bad in [None, Some("0"), Some("-3"), Some("x"), Some("inf"), Some("NaN")] {
            assert_eq!(alt_period(bad), 12.0, "{bad:?}");
        }
        assert_eq!(alt_period(Some("8")), 8.0);
        // off first, then on
        let at = |t| crate::amortize::phase_at(t, Some(alt_period(Some("8"))));
        assert_eq!([at(0.0), at(7.9), at(8.1), at(16.1)], [false, false, true, false]);
    }

    /// The clears of a barrier's range: each named subresource once (each
    /// takes its own view slot in [`clear_range`], in this order), for all, one
    /// by index, and a range of mips and slices of an array.
    #[test]
    fn each_subresource_of_a_range_is_cleared_once() {
        let pairs = |(m, s): (std::ops::Range<u32>, std::ops::Range<u32>)| {
            m.flat_map(move |mip| s.clone().map(move |slice| (mip, slice))).collect::<Vec<_>>()
        };
        let all = pairs(clear_ranges(4, 3, [ALL_SUBRESOURCES, 0, 0, 0, 0, 0]));
        assert_eq!(all.len(), 12);
        let mut unique = all.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 12, "a subresource cleared twice: {all:?}");
        // Subresource 5 of 4 mips: mip 1 of slice 1.
        assert_eq!(pairs(clear_ranges(4, 3, [5, 0, 0, 0, 0, 0])), [(1, 1)]);
        // Mips 1-2 of slices 0-2, and a range cut to the texture's.
        assert_eq!(pairs(clear_ranges(4, 3, [1, 2, 0, 3, 0, 0])), [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]);
        assert_eq!(pairs(clear_ranges(4, 3, [3, 5, 2, 9, 0, 0])), [(3, 2)]);
    }

    /// A range's counts may name all that remain: neither runs past its
    /// type nor names nothing.
    #[test]
    fn a_range_of_all_that_remains_is_cut_to_the_texture() {
        assert_eq!(clear_ranges(4, 3, [1, u32::MAX, 2, u32::MAX, 0, 1]), (1..4, 2..3));
    }

    #[test]
    fn a_three_dimensional_clear_visits_each_mip_once() {
        // A 3D resource has one array slice; clear_range uses WSize=u32::MAX
        // for its Texture3D view so that each mip clears the full volume.
        assert_eq!(
            clear_ranges(4, 1, [ALL_SUBRESOURCES, 0, 0, 0, 0, 0]),
            (0..4, 0..1)
        );
    }

    /// Which entries give a pooled texture zeros, and how: those that
    /// discard it into a layout its shaders read it in, or read and write
    /// it in. The others are told apart for the count.
    #[test]
    fn a_pooled_texture_discarded_for_shaders_is_given_zeros() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL as DEPTH, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET as TARGET,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS as UNORDERED, D3D12_RESOURCE_FLAG_NONE as NONE,
        };
        const R11G11B10: u32 = 26;
        const RGBA8_TYPELESS: u32 = 27;
        let u = LAYOUT_UNDEFINED;
        for to in [
            LAYOUT_UNORDERED_ACCESS,
            LAYOUT_DIRECT_UNORDERED_ACCESS,
            LAYOUT_SHADER_RESOURCE,
            LAYOUT_COPY_SOURCE,
            LAYOUT_DIRECT_GENERIC_READ,
        ] {
            let taken = |flags, made, format, samples| taken([u, to], flags, made, format, samples);
            assert_eq!(taken(1, TARGET | UNORDERED, R11G11B10, 1), Some(Taken::Cleared), "layout {to}");
            assert_eq!(taken(1, UNORDERED, R11G11B10, 1), Some(Taken::Copied), "layout {to}");
            assert_eq!(taken(1, UNORDERED, RGBA8_TYPELESS, 1), Some(Taken::Copied), "layout {to}");
            assert_eq!(taken(1, TARGET | UNORDERED, RGBA8_TYPELESS, 1), Some(Taken::Other), "layout {to}");
            assert_eq!(taken(0, TARGET | UNORDERED, R11G11B10, 1), Some(Taken::Kept), "layout {to}");
            assert_eq!(taken(1, TARGET, R11G11B10, 4), Some(Taken::Samples), "layout {to}");
            assert_eq!(taken(1, DEPTH, 40, 1), Some(Taken::Other), "layout {to}");
            assert_eq!(taken(1, NONE, R11G11B10, 1), Some(Taken::Other), "layout {to}");
        }
        for to in [LAYOUT_RENDER_TARGET, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_COPY_DEST, LAYOUT_RESOLVE_DEST] {
            assert_eq!(taken([u, to], 1, TARGET | UNORDERED, R11G11B10, 1), Some(Taken::Written), "layout {to}");
        }
        // Not taken into use: it was before, or is let go.
        assert_eq!(taken([LAYOUT_RENDER_TARGET, LAYOUT_UNORDERED_ACCESS], 1, TARGET, R11G11B10, 1), None);
        assert_eq!(taken([LAYOUT_SHADER_RESOURCE, u], 1, TARGET, R11G11B10, 1), None);
        // The host's own constants for the clear's barriers (D3D12's).
        assert_eq!((SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET), (0x40, 0x8));
    }

    /// Which pooled textures are made with the render target flag added:
    /// those with unordered access and nothing else the flag would change
    /// the clear route for ([`clearable_with`]).
    #[test]
    fn a_pooled_texture_with_unordered_access_alone_is_made_clearable() {
        const TARGET: u32 = 1;
        const DEPTH: u32 = 2;
        const UNORDERED: u32 = 4;
        const DENY_SHADER_RESOURCE: u32 = 8;
        const R11G11B10: u32 = 26;
        const RGBA8_TYPELESS: u32 = 27;
        let any = |_: u32| true;
        assert!(clearable_with(UNORDERED, R11G11B10, 1, any));
        assert!(clearable_with(UNORDERED | DENY_SHADER_RESOURCE, R11G11B10, 1, any));
        // Already a target, or a depth texture: nothing to add.
        assert!(!clearable_with(TARGET | UNORDERED, R11G11B10, 1, any));
        assert!(!clearable_with(DEPTH | UNORDERED, 40, 1, any));
        // No unordered access: it is not copied into either.
        assert!(!clearable_with(0, R11G11B10, 1, any));
        assert!(!clearable_with(TARGET, R11G11B10, 1, any));
        // Several samples, a typeless format, and a format the host does not render to.
        assert!(!clearable_with(UNORDERED, R11G11B10, 4, any));
        assert!(!clearable_with(UNORDERED, RGBA8_TYPELESS, 1, any));
        assert!(!clearable_with(UNORDERED, R11G11B10, 1, |_| false));
        // The host is asked about the texture's own format.
        assert!(clearable_with(UNORDERED, R11G11B10, 1, |format| format == R11G11B10));
        assert!(!clearable_with(UNORDERED, 28, 1, |format| format == R11G11B10));
    }

    /// With the flag a texture the rule takes is given zeros by a clear; a
    /// texture the rule leaves stays on the route it had.
    #[test]
    fn the_flag_the_rule_adds_moves_a_texture_from_the_copy_to_the_clear() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET as TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS as UNORDERED,
        };
        const R11G11B10: u32 = 26;
        const RGBA8_TYPELESS: u32 = 27;
        let layout = [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS];
        assert!(clearable_with(4, R11G11B10, 1, |_| true));
        assert_eq!(taken(layout, 1, UNORDERED, R11G11B10, 1), Some(Taken::Copied));
        assert_eq!(taken(layout, 1, TARGET | UNORDERED, R11G11B10, 1), Some(Taken::Cleared));
        assert!(!clearable_with(4, RGBA8_TYPELESS, 1, |_| true));
        assert_eq!(taken(layout, 1, UNORDERED, RGBA8_TYPELESS, 1), Some(Taken::Copied));
    }

    #[test]
    fn sync_none_is_kept_only_with_no_access() {
        let cases = [
            (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, false),
            (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, true),
            (LAYOUT_COPY_DEST, ACCESS_COPY_DEST, false),
            (LAYOUT_RENDER_TARGET, ACCESS_COMMON, false),
        ];
        for (layout, access, depth_unordered) in cases {
            let (_, actual_access, sync) = side(layout, access, SYNC_NONE, depth_unordered);
            assert_ne!(actual_access, ACCESS_NO_ACCESS);
            assert_eq!(sync, SYNC_ALL);
        }

        assert_eq!(
            side(LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_GENERIC_READ, ACCESS_NO_ACCESS, SYNC_NONE),
        );
        assert_eq!(
            side(LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE),
        );
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn only_deep_checks_collect_marks_and_submission_drains_uses() {
        let enabled = larp_core::switch::on("LARP_DIAG_CHECKS");
        let (list, _log) = crate::host::pix_test_support::mock_host_list();
        let mut batch = Read::default();
        batch.told.push((11, 0));
        batch.ranged_named.push(12);
        stated(&list, &batch);
        used(&list, 13, 0, std::panic::Location::caller());
        recorded(&list, stats::SITE_TITLE);
        other_barrier(&list);
        title_ordered_indirect(&list);
        drawn(&list, 42);
        assert_eq!(epochs(&list), enabled.then_some((2, 1)));
        {
            let marks = list.barrier_marks();
            assert_eq!(marks.stated.len(), if enabled { 2 } else { 0 });
            assert_eq!(marks.pending.len(), usize::from(enabled));
            assert_eq!(marks.targets, if enabled { 42 } else { 0 });
        }
        submitted(&list);
        assert!(list.barrier_marks().pending.is_empty());
    }

    #[test]
    fn sync_all_is_never_combined_with_other_scopes() {
        let (_, _, sync) = side(
            LAYOUT_SHADER_RESOURCE,
            ACCESS_SHADER_RESOURCE,
            SYNC_ALL | SYNC_COPY,
            false,
        );
        assert_eq!(sync, SYNC_ALL);
    }

    // ---- DC-SCHED-1 narrowing tests ----

    fn buffer_group(records: &[BufferRecord]) -> Group {
        Group { kind: GROUP_BUFFER, count: records.len() as u32, records: records.as_ptr().cast() }
    }

    /// Default off (`LARP_SCHED_NARROW` unset in tests): every kept buffer
    /// entry stays a global barrier, none is named — the old path.
    #[test]
    fn narrow_off_keeps_buffer_entries_as_globals() {
        let recs = [
            BufferRecord {
                sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
                resource: 0x1000,
                offset: 0,
                size: 64,
            },
            BufferRecord {
                sync: [SYNC_ALL, SYNC_ALL],
                access: [ACCESS_COMMON, ACCESS_COMMON],
                resource: 0x2000,
                offset: 0,
                size: 0,
            },
        ];
        let g = buffer_group(&recs);
        let mut read = Read::default();
        super::read(1, std::ptr::from_ref(&g).cast(), &mut read);
        assert!(read.buffers.is_empty(), "default off names no buffer");
        assert_eq!(read.kept.len(), 2, "both kept entries are global barriers");
        assert_eq!(read.kept[0].sync, [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING]);
        assert_eq!(read.kept[0].access, [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS]);
    }

    /// A dropped entry (SyncBefore NONE) is dropped on either path: the
    /// narrowing never resurrects an entry the old path drops.
    #[test]
    fn narrow_keeps_the_drop_decision() {
        let recs = [BufferRecord {
            sync: [SYNC_NONE, SYNC_COMPUTE_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
            resource: 0x1000,
            offset: 0,
            size: 64,
        }];
        let g = buffer_group(&recs);
        // `LARP_NARROW_BARRIERS` at `0` (its default before 2026-12-13): the old path's drop.
        crate::narrow::TEST_MASK.set(Some(0));
        let mut read = Read::default();
        super::read(1, std::ptr::from_ref(&g).cast(), &mut read);
        assert_eq!(read.dropped[0], 1);
        assert!(read.kept.is_empty() && read.buffers.is_empty());
        // At its default (`all`): `groups` leaves the entry out first (it orders nothing, SyncBefore
        // NONE), counted as narrowed instead of dropped; still no barrier.
        crate::narrow::TEST_MASK.set(Some(crate::narrow::parse(None)));
        let mut read = Read::default();
        super::read(1, std::ptr::from_ref(&g).cast(), &mut read);
        assert_eq!((read.dropped[0], read.narrowed), (0, 1));
        assert!(read.kept.is_empty() && read.buffers.is_empty());
        crate::narrow::TEST_MASK.set(None);
    }

    /// The planted uncovered case at the unit level: a buffer the host cannot
    /// name (null resource) is refused by `name_buffer`, so the entry stays a
    /// global barrier — a missing name never becomes a missing barrier.
    #[test]
    fn name_buffer_refuses_an_unnameable_resource() {
        let null = BufferRecord {
            sync: [SYNC_ALL, SYNC_ALL],
            access: [ACCESS_COMMON, ACCESS_COMMON],
            resource: 0,
            offset: 0,
            size: 0,
        };
        assert!(name_buffer(&null).is_none(), "a null resource is not nameable: the global barrier stays");
    }

    /// The narrowed form is a `D3D12_BUFFER_BARRIER` and keeps the title's
    /// sync (the ordering edge, GX-A5) and access unchanged.
    #[test]
    fn buffer_barrier_keeps_the_title_sync_and_access() {
        assert_eq!(size_of::<Buffer>(), size_of::<D3D12_BUFFER_BARRIER>());
        let b = Buffer {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            resource: std::ptr::null_mut(),
            offset: 128,
            size: 64,
        };
        assert_eq!(b.sync, [SYNC_COMPUTE_SHADING, SYNC_ALL]);
        assert_eq!(b.access, [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]);
        assert_eq!((b.offset, b.size), (128, 64));
    }

    /// The native differential test on the card (RTX 5080; run by name, no
    /// game): a write-then-read dispatch pair ordered by a resource-named UAV
    /// barrier (the narrowed form) gives the SAME output as one ordered by a
    /// global UAV barrier (the old form), and a PLANTED missing barrier gives
    /// a wrong output (the test must catch it). Proves the narrowing keeps the
    /// read-after-write ordering edge while naming the resource.
    ///
    /// The writer spins ~1M dependent iterations (ms-scale, `ctl[0]`) before
    /// its stores, so the reader dispatch OVERLAPS it when no barrier orders
    /// them. A microsecond writer would finish before the reader launches and
    /// the reader would see every write through the coherent L2 even with the
    /// barrier planted missing (measured on the 5080: the first form of this
    /// test could not catch it). `ctl[1]` is a runtime mask of 0: the stored
    /// value is exactly `id.x+1`, but the compiler cannot fold `acc & mask`
    /// away, so the delay loop stays.
    #[test]
    #[ignore = "requires a D3D12 device; run by name on the card"]
    fn narrow_resource_barrier_matches_global_and_planted_missing_fails() {
        use windows::core::{s, Interface, PCSTR};
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

        const N: u32 = 4096; // elements; 64 groups of 64 threads
        const GROUPS: u32 = N / 64;
        let writer_src = "RWByteAddressBuffer data : register(u0);\n\
            RWByteAddressBuffer ctl : register(u2);\n\
            [numthreads(64,1,1)] void main(uint3 id : SV_DispatchThreadID) {\n\
                uint n = ctl.Load(0); uint mask = ctl.Load(4); uint acc = id.x;\n\
                for (uint k = 0; k < n; k++) { acc = acc * 1664525u + 1013904223u; }\n\
                data.Store(id.x*4, id.x + 1 + (acc & mask));\n\
            }\n";
        let reader_src = "RWByteAddressBuffer data : register(u0);\n\
            RWByteAddressBuffer dst : register(u1);\n\
            [numthreads(64,1,1)] void main(uint3 id : SV_DispatchThreadID) { dst.Store(id.x*4, data.Load(id.x*4)); }\n";

        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("D3D12CreateDevice");
        let device = device.expect("device");

        let compile = |src: &str| -> ID3DBlob {
            let mut code: Option<ID3DBlob> = None;
            let mut errors: Option<ID3DBlob> = None;
            // SAFETY: static source and entry/target literals live for the call.
            let res = unsafe {
                D3DCompile(src.as_ptr().cast(), src.len(), PCSTR::null(), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, Some(&mut errors))
            };
            if res.is_err() {
                if let Some(e) = &errors {
                    // SAFETY: the error blob's own bytes.
                    let text = unsafe { std::slice::from_raw_parts(e.GetBufferPointer().cast::<u8>(), e.GetBufferSize()) };
                    panic!("shader compile failed: {}\nsource:\n{src}", String::from_utf8_lossy(text));
                }
            }
            assert!(res.is_ok(), "shader compile failed: {res:?}");
            code.expect("blob")
        };

        // A mapped CPU-accessible UAV buffer, cleared to zero.
        let make_buf = || -> (ID3D12Resource, *mut u32) {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: (N * 4) as u64,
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
                device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buf).expect("CreateCommittedResource");
                let b = buf.unwrap();
                b.Map(0, None, Some(&mut ptr)).expect("Map");
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, (N * 4) as usize);
                (b, ptr.cast::<u32>())
            }
        };

        // Root signature: three UAV root descriptors (u0 data, u1 out, u2 ctl).
        let root = crate::host::root_signature_from_params(
            &device,
            &[
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 2),
            ],
        )
        .expect("root signature");

        let pso = |blob: &ID3DBlob| -> ID3D12PipelineState {
            // SAFETY: the blob's own bytes; a valid compute PSO description.
            unsafe {
                let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
                device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                        ..Default::default()
                    })
                    .expect("PSO")
            }
        };
        let writer_blob = compile(writer_src);
        let reader_blob = compile(reader_src);
        let writer_pso = pso(&writer_blob);
        let reader_pso = pso(&reader_blob);

        // SAFETY: plain D3D12 command queue/list/fence creation and execution.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("CreateCommandQueue");
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("CreateCommandAllocator");
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("CreateCommandList");
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            // CreateCommandList leaves the list open; close it so the allocator can be reset.
            list.Close().expect("initial close");

            // barrier kind: 0 = none (planted), 1 = global UAV, 2 = resource UAV.
            // fv: an increasing fence value per run (a reused value would fire at once).
            let run = |barrier_kind: u32, fv: u64| -> Vec<u32> {
                let (data, _data_p) = make_buf();
                let (out, out_p) = make_buf();
                let (ctl, ctl_p) = make_buf();
                // The writer's delay: ~1M dependent iterations before its
                // stores; mask 0 keeps the stored value exactly id.x+1.
                *ctl_p = 1 << 20;
                *ctl_p.add(1) = 0;
                alloc.Reset().expect("alloc reset");
                list.Reset(&alloc, &writer_pso).expect("list reset");
                list.SetComputeRootSignature(&root);
                list.SetComputeRootUnorderedAccessView(0, data.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(2, ctl.GetGPUVirtualAddress());
                list.Dispatch(GROUPS, 1, 1); // writer: data[i] = i+1, after the delay
                if barrier_kind != 0 {
                    let b = D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(if barrier_kind == 1 { None } else { Some(data.clone()) }),
                            }),
                        },
                    };
                    list.ResourceBarrier(&[b]);
                }
                list.SetPipelineState(&reader_pso);
                list.SetComputeRootUnorderedAccessView(0, data.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
                list.Dispatch(GROUPS, 1, 1); // reader: out[i] = data[i]
                list.Close().expect("close");
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                queue.Signal(&fence, fv).expect("signal");
                let event = CreateEventW(None, false, false, None).expect("CreateEventW");
                fence.SetEventOnCompletion(fv, event).expect("SetEventOnCompletion");
                WaitForSingleObject(event, INFINITE);
                let _ = CloseHandle(event);
                std::slice::from_raw_parts(out_p, N as usize).to_vec()
            };

            let global = run(1, 1);
            let resource = run(2, 2);
            let missing = run(0, 3);

            // With either barrier the read sees the write: out[i] == i+1.
            for i in 0..N as usize {
                assert_eq!(global[i], (i + 1) as u32, "global UAV barrier: element {i}");
                assert_eq!(resource[i], (i + 1) as u32, "resource UAV barrier: element {i}");
            }
            // The differential: the narrowed (resource) form matches the global form.
            assert_eq!(global, resource, "the narrowed resource barrier gives the same output as the global one");
            // The planted missing barrier MUST fail: the reader sees stale zeros.
            let stale = missing.iter().enumerate().filter(|&(i, &v)| v != (i + 1) as u32).count();
            assert!(stale > 0, "the planted missing barrier was not caught: the reader still saw every write");
        }
    }

    #[test]
    fn global_takes_rejects_non_common_layout_transitions_to_common() {
        const ACCESS_RENDER_TARGET: u32 = 0x8;
        const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
        const ACCESS_RESOLVE_DEST: u32 = 0x1000;
        let g = |access| Global { sync: [SYNC_ALL, SYNC_ALL], access };

        assert!(!g([ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_DEPTH_STENCIL_READ, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_RENDER_TARGET, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_RESOLVE_DEST, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_COMMON, ACCESS_COPY_SOURCE]).global_takes());

        assert!(g([ACCESS_COMMON, ACCESS_COMMON]).global_takes());
        assert!(g([ACCESS_UNORDERED_ACCESS, ACCESS_COMMON]).global_takes());
        assert!(g([ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON]).global_takes());
        assert!(g([0x2, ACCESS_COMMON]).global_takes());
    }

    #[test]
    fn host_access_rewrites_depth_stencil_write_to_common_global_barrier() {
        let mut r = Read::default();
        r.take(Global {
            sync: [SYNC_DEPTH_STENCIL, SYNC_ALL],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
        });
        r.host_access();
        assert_eq!(r.kept.len(), 1);
        assert_eq!(r.kept[0].sync, [SYNC_DEPTH_STENCIL, SYNC_ALL]);
        assert_eq!(r.kept[0].access, [ACCESS_COMMON, ACCESS_COMMON]);
        assert_eq!(r.any_access, 1);
    }

    #[test]
    fn depth_ranges_visit_only_covered_mips_slices_and_planes() {
        let indices = |sub| {
            let mut out = Vec::new();
            for_subresources([3, 2, 2], sub, |i| out.push(i));
            out
        };
        assert_eq!(indices(WHOLE), (0..12).collect::<Vec<_>>());
        assert_eq!(indices([8, 0, 0, 0, 0, 0]), [8]);
        assert_eq!(indices([1, u32::MAX, 1, 1, 0, 2]), [4, 5, 10, 11]);
        assert_eq!(indices([0, 1, 0, 2, 1, 1]), [6, 9]);
        assert!(indices([12, 0, 0, 0, 0, 0]).is_empty());
    }

    #[test]
    fn depth_shader_reads_bridge_only_distinct_generic_layouts_per_plane() {
        let copy = crate::resource::host_texture_test_support::host_texture([1; 3], 0);
        let direct = made_in(state_layout(0x20 | 0x80), false);
        let shader = made_in(state_layout(0x80), false);
        assert_eq!((direct, shader), (LAYOUT_DIRECT_GENERIC_READ, LAYOUT_GENERIC_READ));
        for (index, (from, to)) in [(0, (direct, shader)), (1, (shader, direct))] {
            let b = read_bridge(&copy.texture, index, from, to, (SYNC_NONE, ACCESS_NO_ACCESS)).expect("distinct read layouts");
            assert_eq!(b.layout, [from, to]);
            assert_eq!(b.sub, [index, 0, 0, 0, 0, 0]);
            assert_eq!(b.sync, [SYNC_ALL; 2]);
            assert_eq!(b.access, [ACCESS_COMMON; 2]);
            let narrow = (SYNC_COMPUTE_SHADING | SYNC_COPY, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE);
            let b = read_bridge(&copy.texture, index, from, to, narrow).unwrap();
            assert_eq!((b.sync[1], b.access[1]), narrow);
            assert!(read_bridge(&copy.texture, index, from, from, (SYNC_NONE, ACCESS_NO_ACCESS)).is_none());
            assert!(read_bridge(&copy.texture, index, LAYOUT_UNDEFINED, to, (SYNC_NONE, ACCESS_NO_ACCESS)).is_none());
        }
    }

    /// What a list says of a depth texture's read layouts: a barrier that
    /// leaves one generic read layout while the list's last one left the
    /// other is bridged per plane, and a list's first one waits for submission.
    #[test]
    fn a_depth_read_layout_other_than_the_last_stated_is_bridged_per_plane() {
        use crate::host::pix_test_support::mock_host_list;
        use crate::resource::host_texture_test_support::host_texture;
        const DEPTH: u32 = 0x2;
        let (direct, shader) = (LAYOUT_DIRECT_GENERIC_READ, LAYOUT_GENERIC_READ);
        let entry = |from: u32, to: u32, sub: [u32; 6], sync: u32| Texture {
            sync: [sync, SYNC_ALL],
            access: [if sync == SYNC_NONE { ACCESS_NO_ACCESS } else { ACCESS_COMMON }, ACCESS_COMMON],
            layout: [from, to],
            resource: std::ptr::null_mut(),
            sub,
            flags: 0,
        };
        let (list, _log) = mock_host_list();
        let copies = [host_texture([1, 1, 2], DEPTH)];
        let mut repairs = Vec::new();
        // Whole to the direct layout, then out of the shader one: both planes bridged.
        let mut batch = [entry(LAYOUT_COMMON, direct, WHOLE, SYNC_ALL), entry(shader, LAYOUT_COPY_SOURCE, WHOLE, SYNC_NONE)];
        list.stated_batch(&copies, &mut batch, &[(0, false, false); 2], &mut repairs);
        let said: Vec<_> = repairs.iter().map(|(at, t)| (*at, t.layout, t.sub[0])).collect();
        assert_eq!(said, [(1, [direct, shader], 0), (1, [direct, shader], 1)]);
        assert_eq!((batch[1].sync[0], batch[1].access[0]), (SYNC_ALL, ACCESS_COMMON), "NONE is widened behind a bridge");
        assert_eq!(list.incoming_reads(), []);
        // One plane stated apart since: only the other plane is bridged.
        repairs.clear();
        let mut batch = [
            entry(LAYOUT_COPY_SOURCE, direct, WHOLE, SYNC_ALL),
            entry(direct, shader, [0, 0, 0, 0, 0, 0], SYNC_ALL),
            entry(shader, LAYOUT_COMMON, WHOLE, SYNC_ALL),
        ];
        list.stated_batch(&copies, &mut batch, &[(0, false, false); 3], &mut repairs);
        assert_eq!(repairs.iter().map(|(at, t)| (*at, t.sub[0])).collect::<Vec<_>>(), [(2, 1)]);
        // The same layout needs none, and another texture's flags ask for none.
        repairs.clear();
        let mut batch = [entry(LAYOUT_COMMON, shader, WHOLE, SYNC_ALL), entry(shader, LAYOUT_COMMON, WHOLE, SYNC_ALL)];
        list.stated_batch(&copies, &mut batch, &[(0, false, false); 2], &mut repairs);
        assert!(repairs.is_empty());
        let colour = [host_texture([1, 1, 1], 0)];
        let mut batch = [entry(LAYOUT_COMMON, direct, WHOLE, SYNC_ALL), entry(shader, LAYOUT_COMMON, WHOLE, SYNC_ALL)];
        list.stated_batch(&colour, &mut batch, &[(0, false, false); 2], &mut repairs);
        assert!(repairs.is_empty() && list.incoming_reads().is_empty());

        // A list's first read waits for the layout earlier lists leave.
        let (list, _log) = mock_host_list();
        let mut batch = [entry(shader, LAYOUT_COPY_SOURCE, WHOLE, SYNC_COPY)];
        list.stated_batch(&copies, &mut batch, &[(0, false, false)], &mut repairs);
        assert!(repairs.is_empty());
        assert_eq!(list.incoming_reads(), [(0, shader), (1, shader)]);
        copies[0].stated(WHOLE, shader);
        assert!(list.read_bridges(&mut Default::default()).is_empty(), "the layouts agree");
        copies[0].stated([1, 0, 0, 0, 0, 0], direct);
        let mut keys = Default::default();
        let bridges = list.read_bridges(&mut keys);
        assert_eq!(bridges.iter().map(|t| (t.layout, t.sub[0], t.sync[1])).collect::<Vec<_>>(), [([direct, shader], 1, SYNC_COPY)]);
        assert_eq!(keys.len(), 1);
        list.clear();
        assert!(list.incoming_reads().is_empty() && list.read_bridges(&mut Default::default()).is_empty());

        // A depth read used before the list says anything keeps the layout that allows it.
        let (list, _log) = mock_host_list();
        list.uses(std::ptr::null(), &copies[0], 0x20);
        let mut batch = [entry(shader, LAYOUT_COPY_SOURCE, WHOLE, SYNC_COPY)];
        list.stated_batch(&copies, &mut batch, &[(0, false, false)], &mut repairs);
        assert_eq!((batch[0].layout[0], batch[0].sync[0]), (direct, SYNC_ALL));
        assert_eq!(list.incoming_reads(), [(0, direct), (1, direct)]);
    }
}

#[cfg(test)]
mod narrow_tests {
    use super::*;
    use crate::narrow::{GROUPS, PLACE, TEST_MASK};

    /// A title call of one buffer group with these entries (sync, access), read.
    fn read_entries(entries: &[([u32; 2], [u32; 2])]) -> Read {
        let records: Vec<BufferRecord> = entries
            .iter()
            .map(|&(sync, access)| BufferRecord { sync, access, resource: 0, offset: 0, size: u64::MAX })
            .collect();
        let group = Group { kind: GROUP_BUFFER, count: records.len() as u32, records: records.as_ptr().cast() };
        let mut out = Read::default();
        read(1, std::ptr::from_ref(&group).cast(), &mut out);
        out
    }

    const COMPUTE: u32 = SYNC_COMPUTE_SHADING;
    const PIXEL: u32 = 0x10;

    /// A UAV-to-read entry and a read-to-read entry: with `groups` on only the first is kept;
    /// off (and with only `place` on), both are, as before.
    #[test]
    fn groups_leaves_out_the_entry_between_reads_and_only_then() {
        let entries = [
            ([COMPUTE, PIXEL], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]),
            ([COMPUTE, PIXEL], [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE]),
        ];
        TEST_MASK.set(Some(GROUPS));
        let on = read_entries(&entries);
        assert_eq!((on.kept.len(), on.narrowed), (1, 1));
        assert_eq!(on.kept[0].access[0], ACCESS_UNORDERED_ACCESS);
        for off in [0, PLACE] {
            TEST_MASK.set(Some(off));
            let off = read_entries(&entries);
            assert_eq!((off.kept.len(), off.narrowed), (2, 0), "must keep both with the switch off");
        }
        TEST_MASK.set(None);
    }

    /// An entry with a value outside the title's mappings is kept whole (`FULL`), not left out.
    #[test]
    fn an_unknown_entry_is_never_left_out() {
        TEST_MASK.set(Some(GROUPS));
        let unknown = read_entries(&[([COMPUTE, PIXEL], [0x4000_0000, 0x4000_0000])]);
        assert_eq!((unknown.kept.len(), unknown.narrowed), (1, 0));
        TEST_MASK.set(None);
    }
}

#[cfg(test)]
mod port_tests {
    use super::*;

    #[test]
    fn switch_values() {
        for off in ["", "0", "off", "FALSE", " no ", "invalid"] {
            assert!(!parse_on(off), "{off:?}");
        }
        for on in ["1", "on", "TRUE", " yes "] {
            assert!(parse_on(on), "{on:?}");
        }
    }

    #[test]
    fn shader_reads_allow_copy_source() {
        const SYNC_PIXEL_SHADING: u32 = 0x10;
        let widened = side(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING, false);
        assert_eq!(widened, (LAYOUT_GENERIC_READ, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, SYNC_PIXEL_SHADING | SYNC_COPY));
        assert!(!holds(LAYOUT_SHADER_RESOURCE, ACCESS_COPY_SOURCE));
        assert!(holds(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE));
        assert!(holds(LAYOUT_GENERIC_READ, ACCESS_COPY_SOURCE));
        assert!(holds(LAYOUT_DIRECT_GENERIC_READ, ACCESS_COPY_SOURCE));
        assert!(holds(LAYOUT_COMMON, ACCESS_COPY_SOURCE));
        assert!(holds(LAYOUT_COPY_SOURCE, ACCESS_COPY_SOURCE));

        // `is_read_layout()` accepts read/common layouts and rejects write layouts.
        for l in [
            LAYOUT_COMMON,
            LAYOUT_GENERIC_READ,
            LAYOUT_DEPTH_STENCIL_READ,
            LAYOUT_SHADER_RESOURCE,
            LAYOUT_COPY_SOURCE,
            LAYOUT_DIRECT_GENERIC_READ,
            21,
            22,
        ] {
            assert!(is_read_layout(l), "expected layout {l} to be a read layout");
        }
        for l in [
            LAYOUT_UNDEFINED,
            LAYOUT_RENDER_TARGET,
            LAYOUT_UNORDERED_ACCESS,
            LAYOUT_DEPTH_STENCIL_WRITE,
            LAYOUT_COPY_DEST,
            LAYOUT_RESOLVE_DEST,
            20,
            23,
        ] {
            assert!(!is_read_layout(l), "expected layout {l} not to be a read layout");
        }
    }
}

#[cfg(test)]
mod constants_tests {
    //! The constants ring's barrier (`written_for_constants` / `constants_read`) on the card.
    use super::*;

    /// `LARP_JOIN_SENDS_CLOCK`: a texture lets another list follow in the same call only if every
    /// range of it was taken to the copy layout and back, to a layout with a sync behind it.
    #[test]
    fn only_a_whole_bracket_settles() {
        let resource = std::ptr::NonNull::<core::ffi::c_void>::dangling().as_ptr();
        let back = |sync: u32, layout: u32| Texture {
            sync: [SYNC_COPY, sync],
            access: [ACCESS_COPY_DEST, ACCESS_COMMON],
            layout: [LAYOUT_COPY_DEST, layout],
            resource,
            sub: [u32::MAX, 0, 0, 0, 0, 0],
            flags: 0,
        };
        assert!(bracket_settles(1, &[back(SYNC_ALL, 0)]));
        assert!(bracket_settles(2, &[back(SYNC_ALL, 0), back(SYNC_ALL_SHADING, LAYOUT_SHADER_RESOURCE)]));
        // A range whose layout held the copy has no barrier; no range at all; UNDEFINED.
        assert!(!bracket_settles(2, &[back(SYNC_ALL, 0)]));
        assert!(!bracket_settles(0, &[]));
        assert!(!bracket_settles(1, &[back(SYNC_NONE, LAYOUT_UNDEFINED)]));
    }

    /// What is recorded names the whole buffer (a buffer barrier takes no other range), written
    /// to constants and back; the planted first form is seen as a range of its own.
    #[test]
    fn constants_barrier_names_the_whole_buffer() {
        let ring = std::ptr::NonNull::<core::ffi::c_void>::dangling().as_ptr();
        let (there, back) = (constants(ring, None, false), constants(ring, None, true));
        assert_eq!((there.offset, there.size), (0, u64::MAX));
        assert_eq!((back.offset, back.size), (0, u64::MAX));
        assert_eq!(there.access, [ACCESS_UNORDERED_ACCESS, ACCESS_CONSTANT_BUFFER]);
        assert_eq!(back.access, [ACCESS_CONSTANT_BUFFER, ACCESS_UNORDERED_ACCESS]);
        assert_eq!((there.sync, back.sync), ([SYNC_COMPUTE_SHADING; 2], [SYNC_COMPUTE_SHADING; 2]));
        let planted = constants(ring, Some((4096, 4096)), false);
        assert_ne!((planted.offset, planted.size), (0, u64::MAX), "the planted region range is not the whole buffer");
        // A compute list's form (`LARP_ASYNC_COMPUTE=1`) keeps both sides: compute work reads constants.
        let on_compute = compute::buffer(&there);
        assert_eq!((on_compute.sync, on_compute.access, on_compute.offset, on_compute.size), (there.sync, there.access, 0, u64::MAX));
    }

    /// A prepass writes a region of a ring, the barrier, a program reads the region as a
    /// constant buffer, the ring given back; four regions in ONE list (what a list with
    /// several native dispatches records). The list closes, runs, and every read is the
    /// prepass's write. The planted form is the first one: the barrier naming the region alone
    /// (region 0 of a larger ring, as the first native dispatch of a launch had it, and
    /// region 1): that list MUST NOT close, which is the fault this form removes.
    #[test]
    #[ignore = "requires a D3D12 device; run by name on the card"]
    fn constants_barrier_closes_on_the_card_and_the_planted_region_range_does_not() {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
        use windows::core::{Interface, PCSTR, s};

        const REGION: u64 = 4096;
        const REGIONS: u64 = 4;
        // The prepass: three dwords of its region (first, second, last) from its seed.
        let writer_src = "RWByteAddressBuffer k : register(u0);\n\
            RWByteAddressBuffer ctl : register(u2);\n\
            [numthreads(1,1,1)] void main() {\n\
                uint s = ctl.Load(0);\n\
                k.Store(0, s); k.Store(4, s * 2654435761u + 1u); k.Store(4092, ~s);\n\
            }\n";
        // The program: the same three dwords read as constants, stored at its place of `dst`.
        let reader_src = "cbuffer K : register(b0) { uint4 v[256]; };\n\
            RWByteAddressBuffer dst : register(u1);\n\
            RWByteAddressBuffer ctl : register(u2);\n\
            [numthreads(1,1,1)] void main() {\n\
                uint at = ctl.Load(4);\n\
                dst.Store(at, v[0].x); dst.Store(at + 4, v[0].y); dst.Store(at + 8, v[255].w);\n\
            }\n";

        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("D3D12CreateDevice");
        let device = device.expect("device");

        let compile = |src: &str| -> ID3DBlob {
            let mut code: Option<ID3DBlob> = None;
            let mut errors: Option<ID3DBlob> = None;
            // SAFETY: static source and entry/target literals live for the call.
            let res = unsafe {
                D3DCompile(src.as_ptr().cast(), src.len(), PCSTR::null(), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, Some(&mut errors))
            };
            if res.is_err()
                && let Some(e) = &errors
            {
                // SAFETY: the error blob's own bytes.
                let text = unsafe { std::slice::from_raw_parts(e.GetBufferPointer().cast::<u8>(), e.GetBufferSize()) };
                panic!("shader compile failed: {}\nsource:\n{src}", String::from_utf8_lossy(text));
            }
            assert!(res.is_ok(), "shader compile failed: {res:?}");
            code.expect("blob")
        };
        let buffer = |bytes: u64, mapped: bool| -> (ID3D12Resource, *mut u32) {
            let heap = if mapped {
                D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_CUSTOM,
                    CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                    MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                    ..Default::default()
                }
            } else {
                // The ring as `Host::uav_buffer` makes it: a card buffer, unordered access allowed.
                D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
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
            let mut made: Option<ID3D12Resource> = None;
            let mut ptr = std::ptr::null_mut();
            // SAFETY: plain creation, and mapping of the CPU-visible ones.
            unsafe {
                device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made).expect("buffer");
                let b = made.expect("buffer");
                if mapped {
                    b.Map(0, None, Some(&mut ptr)).expect("Map");
                    std::ptr::write_bytes(ptr.cast::<u8>(), 0, bytes as usize);
                }
                (b, ptr.cast::<u32>())
            }
        };

        // Root signature: u0 the ring's region, u1 the results, u2 the control words, b0 the region.
        let root = crate::host::root_signature_from_params(
            &device,
            &[
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 2),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 0),
            ],
        )
        .expect("root signature");
        let pso = |blob: &ID3DBlob| -> ID3D12PipelineState {
            // SAFETY: the blob's own bytes; a valid compute PSO description.
            unsafe {
                let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
                device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                        ..Default::default()
                    })
                    .expect("PSO")
            }
        };
        let (writer_blob, reader_blob) = (compile(writer_src), compile(reader_src));
        let (writer, reader) = (pso(&writer_blob), pso(&reader_blob));

        let (ring, _) = buffer(REGION * REGIONS, false);
        let (out, out_p) = buffer(4096, true);
        let (ctl, ctl_p) = buffer(4096, true);
        let seed = |k: u64| 0x9e37_79b9u32.wrapping_mul(k as u32 + 1) ^ 0x5bd1_e995;
        for k in 0..REGIONS {
            // SAFETY: the control buffer's mapping, 16 bytes a region.
            unsafe {
                *ctl_p.add(k as usize * 4) = seed(k);
                *ctl_p.add(k as usize * 4 + 1) = k as u32 * 16;
            }
        }

        // One list: for each region the prepass, `between` (the barrier under test), the
        // program, `after`. Returns whether the list closed; when it did, it has run.
        let record_and_run = |between: &dyn Fn(&ID3D12GraphicsCommandList7, u64), after: &dyn Fn(&ID3D12GraphicsCommandList7), regions: u64, fence_value: u64| -> windows::core::Result<()> {
            // SAFETY: plain D3D12 queue/list/fence creation, recording and execution on objects made here.
            unsafe {
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                    .expect("queue");
                let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, &writer).expect("list");
                let list7: ID3D12GraphicsCommandList7 = list.cast().expect("list 7");
                list.SetComputeRootSignature(&root);
                list.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
                for k in 0..regions {
                    let at = ring.GetGPUVirtualAddress() + k * REGION;
                    list.SetComputeRootUnorderedAccessView(0, at);
                    list.SetComputeRootUnorderedAccessView(2, ctl.GetGPUVirtualAddress() + k * 16);
                    list.SetPipelineState(&writer);
                    list.Dispatch(1, 1, 1);
                    between(&list7, k);
                    list.SetComputeRootConstantBufferView(3, at);
                    list.SetPipelineState(&reader);
                    list.Dispatch(1, 1, 1);
                    after(&list7);
                }
                list.Close()?;
                queue.ExecuteCommandLists(&[Some(list.cast().expect("list"))]);
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
                queue.Signal(&fence, fence_value).expect("signal");
                let event = CreateEventW(None, false, false, None).expect("event");
                fence.SetEventOnCompletion(fence_value, event).expect("SetEventOnCompletion");
                WaitForSingleObject(event, INFINITE);
                let _ = CloseHandle(event);
                Ok(())
            }
        };

        // The form recorded: the whole ring, there and back.
        record_and_run(
            &|l, _| record(l, &[], &[constants(ring.as_raw(), None, false)], &[]),
            &|l| record(l, &[], &[constants(ring.as_raw(), None, true)], &[]),
            REGIONS,
            1,
        )
        .expect("a list with the whole-ring constants barriers closes");
        // SAFETY: plain query.
        assert!(unsafe { device.GetDeviceRemovedReason() }.is_ok(), "the device was not removed");
        for k in 0..REGIONS {
            let s = seed(k);
            // SAFETY: the results' mapping, 16 bytes a region; the list has run.
            let got = unsafe { [*out_p.add(k as usize * 4), *out_p.add(k as usize * 4 + 1), *out_p.add(k as usize * 4 + 2)] };
            assert_eq!(got, [s, s.wrapping_mul(2654435761).wrapping_add(1), !s], "region {k}: the program read what its prepass wrote");
        }

        // Planted: the first form, the region's own range. Region 0 (offset 0, size 4096 of
        // 16384: what the first native dispatch of a launch recorded) and region 1.
        for (regions, name) in [(1, "region 0"), (2, "region 1")] {
            let closed = record_and_run(&|l, k| record(l, &[], &[constants(ring.as_raw(), Some((k * REGION, REGION)), false)], &[]), &|_| {}, regions, 2 + regions);
            eprintln!("planted {name} range: close = {closed:?}");
            assert!(closed.is_err(), "the planted region range ({name}) closed: a region-range buffer barrier is not the fault");
        }
    }

    #[test]
    fn defined_terminal_after_side_still_cuts_the_next_list() {
        let cases = [
            (LAYOUT_DEPTH_STENCIL_WRITE, false, LAYOUT_DEPTH_STENCIL_WRITE),
            (LAYOUT_DEPTH_STENCIL_READ, false, LAYOUT_DEPTH_STENCIL_READ),
            (LAYOUT_COMMON, false, LAYOUT_COMMON),
            (LAYOUT_SHADER_RESOURCE, false, LAYOUT_GENERIC_READ),
            (LAYOUT_UNORDERED_ACCESS, true, LAYOUT_COMMON),
            (LAYOUT_RENDER_TARGET, false, LAYOUT_RENDER_TARGET),
        ];
        for (layout, depth_unordered, expected_layout) in cases {
            let (native, terminal) = after_side(layout, ACCESS_NO_ACCESS, SYNC_NONE, depth_unordered);
            assert_eq!(native, (expected_layout, ACCESS_COMMON, SYNC_ALL));
            let mut scope = std::collections::HashMap::new();
            assert!(!scope_cut(&mut scope, [(1, false, terminal)]));
            assert!(!scope_cut(&mut scope, [(2, false, false)]));
            assert!(scope_cut(&mut scope, [(1, false, false)]), "in-list work must not erase the title's scope end");
        }
    }

    #[test]
    fn undefined_discard_and_nonterminal_after_sides_stay_intact() {
        assert_eq!(
            after_side(LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, false),
            ((LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE), true),
        );
        assert_eq!(
            after_side(LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_WRITE, SYNC_DEPTH_STENCIL, false),
            ((LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_WRITE, SYNC_DEPTH_STENCIL), false),
        );
        // A malformed NONE with a real access was already normalized by `side`.
        assert_eq!(
            after_side(LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS, SYNC_NONE, false),
            ((LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS, SYNC_ALL), false),
        );
    }

    #[test]
    fn scope_ends_between_a_discard_and_the_next_use_of_the_texture() {
        use std::collections::HashMap;
        let mut scope = HashMap::new();
        // A list that takes texture 1 out of UNDEFINED and leaves it
        // UNDEFINED again (before and after SyncNONE) opens the scope.
        assert!(!scope_cut(&mut scope, [(1, true, true)]));
        // Another texture shares the scope.
        assert!(!scope_cut(&mut scope, [(2, false, false)]));
        // Texture 1 again: left with SyncAfter NONE, so a new scope.
        assert!(scope_cut(&mut scope, [(1, true, true)]));
        // The new scope holds only that list's textures.
        assert_eq!(scope.len(), 1);
        assert!(!scope_cut(&mut scope, [(3, true, false)]));
    }

    #[test]
    fn scope_ends_before_sync_before_none_on_a_named_texture() {
        use std::collections::HashMap;
        let mut scope = HashMap::new();
        assert!(!scope_cut(&mut scope, [(1, false, false)]));
        // A barrier from UNDEFINED (SyncBefore NONE) on a texture the scope
        // already named.
        assert!(scope_cut(&mut scope, [(1, true, false)]));
        // Plain uses of a named texture never end the scope.
        assert!(!scope_cut(&mut scope, [(1, false, false)]));
        assert!(!scope_cut(&mut scope, [(1, false, false), (2, false, false)]));
        // But a use after a SyncAfter NONE does.
        assert!(!scope_cut(&mut scope, [(2, false, true)]));
        assert!(scope_cut(&mut scope, [(2, false, false)]));
    }

    fn tex(resource: usize, sub: u32, from: u32, to: u32, flags: u32) -> Texture {
        Texture {
            sync: [from, to],
            access: [from, to],
            layout: [from, to],
            resource: resource as *mut core::ffi::c_void,
            sub: [sub, 0, 0, 0, 0, 0],
            flags,
        }
    }

    /// [`tex`] with a whole subresource range of its own.
    fn ranged(resource: usize, sub: [u32; 6], from: u32, to: u32, flags: u32) -> Texture {
        Texture {
            sync: [from, to],
            access: [from, to],
            layout: [from, to],
            resource: resource as *mut core::ffi::c_void,
            sub,
            flags,
        }
    }

    /// Runs [`zeroed_batch`] on a fresh scratch and hands out copies of its
    /// three outputs, so the assertions read typed values.
    fn batch(textures: &[Texture], zeroed: &[usize]) -> (Vec<Texture>, Vec<Texture>, Vec<usize>) {
        let mut scratch = BatchScratch::new();
        zeroed_batch(textures, zeroed, &mut scratch);
        (scratch.first.clone(), scratch.then.clone(), scratch.cleared.clone())
    }

    /// A resource named again after its discard-into-read entry: cleared
    /// once in RENDER_TARGET, the intermediate entries dropped (they would
    /// transition it out of RENDER_TARGET, from a layout it is not in),
    /// and restored straight to the layout its last entry names.
    /// Unrelated entries pass through untouched; a different subresource
    /// range of the same resource never collapses.
    #[test]
    fn a_resource_named_twice_is_cleared_once_and_restored_to_its_final_layout() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x1000, 0, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
            tex(0x2000, 0, LAYOUT_UNDEFINED, 4, 0),
            tex(0x1000, 0, LAYOUT_COPY_SOURCE, LAYOUT_GENERIC_READ, 0),
            tex(0x1000, 1, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert_eq!(cleared, [0], "one clear, at the picked entry");
        assert_eq!(first.len(), 3, "both later same-range entries dropped, the rest kept");
        assert_eq!(first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        assert_eq!(first[0].access[1], ACCESS_RENDER_TARGET);
        assert_eq!(first[0].sync[1], SYNC_RENDER_TARGET);
        assert_eq!(first[1].resource as usize, 0x2000, "the unrelated entry passes through");
        assert_eq!(first[1].layout, textures[2].layout);
        assert_eq!(first[2].sub, textures[4].sub, "another subresource range is not collapsed");
        assert_eq!(first[2].layout, textures[4].layout);
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ], "restored to the final layout");
        assert_eq!(then[0].sync[1], textures[3].sync[1]);
        assert_eq!(then[0].access[1], textures[3].access[1]);
    }

    /// The common case is unchanged: a picked entry named nowhere else is
    /// retargeted, cleared, and restored to its own layout.
    #[test]
    fn a_resource_named_once_keeps_its_whole_batch() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert_eq!(cleared, [0]);
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        assert_eq!(first[1].layout, textures[1].layout);
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);
    }

    /// The overlap predicate: the whole meets every range; two singles meet
    /// only at the same index; a single meets a range without the mip count;
    /// two ranges meet where their mip and slice spans cross.
    #[test]
    fn ranges_overlap_is_whole_and_index_and_span() {
        let whole = WHOLE;
        let s0 = [0, 0, 0, 0, 0, 0];
        let s1 = [1, 0, 0, 0, 0, 0];
        let r12 = [1, 2, 0, 2, 0, 1];
        assert!(ranges_overlap(whole, s1));
        assert!(ranges_overlap(s1, whole));
        assert!(!ranges_overlap(s0, s1), "two different singles are different subresources");
        assert!(ranges_overlap([0, 0, 0, 1, 0, 1], s0), "singles of one index meet whatever the rest of their arrays carry");
        assert!(!ranges_overlap(s0, [1, 0, 0, 1, 0, 1]), "singles of distinct indices do not meet");
        assert!(ranges_overlap(s1, s1));
        assert!(ranges_overlap(s1, r12), "a single cannot be placed against a range without the mip count");
        assert!(ranges_overlap(r12, [2, 2, 1, 2, 0, 1]), "mips 1-2 slices 0-1 meet mips 2-3 slices 1-2");
        assert!(!ranges_overlap(r12, [3, 1, 2, 1, 0, 1]), "mips 1-2 slices 0-1 meet neither mip 3 slice 2");
        assert!(ranges_overlap(r12, r12));
    }

    /// A whole range picked, named again later by a single subresource: the
    /// ranges overlap without being equal, so the batch stays as the title
    /// stated it — no clear, no rewrite, no restore ([`zeroed_batch`]).
    #[test]
    fn an_overlapping_later_range_leaves_the_batch_as_the_title_stated() {
        let textures = [
            ranged(0x1000, WHOLE, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x1000, 0, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert!(cleared.is_empty(), "the overlap leaves no clear");
        assert!(then.is_empty(), "the overlap leaves no restore");
        assert_eq!(first.len(), 3);
        for (kept, stated) in first.iter().zip(&textures) {
            assert_eq!(kept.layout, stated.layout, "the batch is as the title stated it");
            assert_eq!(kept.access, stated.access);
            assert_eq!(kept.sync, stated.sync);
            assert_eq!(kept.resource, stated.resource);
            assert_eq!(kept.sub, stated.sub);
        }
    }

    /// Two ranges of one resource that cross — mips 1-2 of slices 0-1 and
    /// mips 2-3 of slices 1-2 meet at mip 2, slice 1 — leave the batch as
    /// the title stated it; ranges that do not cross still collapse into
    /// the picked entry.
    #[test]
    fn crossing_ranges_leave_the_batch_and_disjoint_ones_collapse() {
        let crossing = [2, 2, 1, 2, 0, 1];
        let apart = [3, 1, 2, 1, 0, 1];
        let picked = [1, 2, 0, 2, 0, 1];
        let textures = [
            ranged(0x1000, picked, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, crossing, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert!(cleared.is_empty(), "the crossing leaves no clear");
        assert!(then.is_empty(), "the crossing leaves no restore");
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].layout, textures[0].layout);
        assert_eq!(first[1].layout, textures[1].layout);
        let textures = [
            ranged(0x1000, picked, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, apart, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
            ranged(0x1000, picked, LAYOUT_COPY_SOURCE, LAYOUT_GENERIC_READ, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert_eq!(cleared, vec![0], "the disjoint range does not leave the batch");
        assert_eq!(first.len(), 2, "the equal later entry dropped, the disjoint one kept");
        assert_eq!(first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        assert_eq!(first[1].sub, apart, "the disjoint range passes through");
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ]);
    }

    /// A single subresource against a later range of mips and slices: the
    /// index cannot be placed against the range without the texture's mip
    /// count, so it is taken to meet it and the batch stays as stated.
    #[test]
    fn a_single_subresource_against_a_later_range_is_taken_to_meet_it() {
        let textures = [
            tex(0x1000, 5, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, [1, 2, 0, 2, 0, 1], LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert!(cleared.is_empty());
        assert!(then.is_empty());
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].layout, textures[0].layout);
        assert_eq!(first[1].layout, textures[1].layout);
    }

    /// The single form names one index and ignores the rest of its array
    /// ([`subresource_in_range`]), so two singles of one resource with
    /// different arrays but the same index meet: the pick is not injected,
    /// the batch stands as the title stated it — no clear, no restore, and
    /// the later entry's shader-read-to-copy-source stands against the
    /// layout the resource is actually in ([`zeroed_batch`]).
    #[test]
    fn two_singles_of_one_index_leave_the_batch_as_the_title_stated() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, [0, 0, 0, 1, 0, 1], LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert!(cleared.is_empty(), "the same-index single leaves no clear");
        assert!(then.is_empty(), "the same-index single leaves no restore");
        assert_eq!(first.len(), 2);
        for (kept, stated) in first.iter().zip(&textures) {
            assert_eq!(kept.layout, stated.layout, "the batch is as the title stated it");
            assert_eq!(kept.access, stated.access);
            assert_eq!(kept.sync, stated.sync);
            assert_eq!(kept.resource, stated.resource);
            assert_eq!(kept.sub, stated.sub);
        }
    }

    /// The boundary: singles of distinct indices are different
    /// subresources, so the pick still collapses — index 0 cleared in
    /// RENDER_TARGET and restored to its own layout, index 1's entry
    /// passing through as stated ([`zeroed_batch`]).
    #[test]
    fn singles_of_distinct_indices_still_collapse() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, [1, 0, 0, 1, 0, 1], LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert_eq!(cleared, [0], "distinct indices do not meet: the pick stands");
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        assert_eq!(first[1].layout, textures[1].layout);
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);
    }

    /// Both overlapping entries picked: a whole range and a single
    /// subresource of one resource, both discarded into a read layout.
    /// The first sees the later overlap and the second sees the earlier
    /// one, so neither is injected — no clear, no restore, and every
    /// barrier stands as the title stated it ([`zeroed_batch`]).
    #[test]
    fn both_overlapping_entries_in_the_set_leave_the_batch_as_the_title_stated() {
        let textures = [
            ranged(0x1000, WHOLE, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
        ];
        let (first, then, cleared) = batch(&textures, &[0, 1]);
        assert!(cleared.is_empty(), "the overlap leaves no clear");
        assert!(then.is_empty(), "the overlap leaves no restore");
        assert_eq!(first.len(), 2);
        for (kept, stated) in first.iter().zip(&textures) {
            assert_eq!(kept.layout, stated.layout, "the batch is as the title stated it");
            assert_eq!(kept.access, stated.access);
            assert_eq!(kept.sync, stated.sync);
            assert_eq!(kept.resource, stated.resource);
            assert_eq!(kept.sub, stated.sub);
        }
    }

    /// A picked entry whose overlapping range comes first and is no
    /// candidate itself: the symmetric check still sees it, so the batch
    /// stays as the title stated it.
    #[test]
    fn an_overlapping_earlier_range_leaves_the_batch_as_the_title_stated() {
        let textures = [
            ranged(0x1000, WHOLE, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0),
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
        ];
        let (first, then, cleared) = batch(&textures, &[1]);
        assert!(cleared.is_empty(), "the earlier overlap leaves no clear");
        assert!(then.is_empty(), "the earlier overlap leaves no restore");
        assert_eq!(first.len(), 2);
        for (kept, stated) in first.iter().zip(&textures) {
            assert_eq!(kept.layout, stated.layout, "the batch is as the title stated it");
            assert_eq!(kept.access, stated.access);
            assert_eq!(kept.sync, stated.sync);
            assert_eq!(kept.resource, stated.resource);
            assert_eq!(kept.sub, stated.sub);
        }
    }

    /// When the clears' view slots cannot be reserved, the injection drops:
    /// the title's own batch stands with nothing cleared and nothing
    /// restored, never a transition through RENDER_TARGET as though the
    /// clear had happened ([`zero_plan`]). Nothing to reserve: the
    /// injection stands without a reservation.
    #[test]
    fn a_failed_view_reserve_leaves_the_batch_as_the_title_stated() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0),
        ];
        let mut scratch = BatchScratch::new();
        assert!(
            zero_plan(&textures, &[0], 16, |_| Err(()), &mut scratch).is_none(),
            "the reserve failure drops the injection"
        );
        assert!(zero_plan(&textures, &[0], 16, |_| Ok(()), &mut scratch).is_some());
        assert_eq!(scratch.cleared, vec![0]);
        assert_eq!(scratch.then.len(), 1);
        assert_eq!(scratch.first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        let calls = std::cell::Cell::new(0);
        zero_plan(&textures, &[0], 0, |_| {
            calls.set(calls.get() + 1);
            Ok(())
        }, &mut scratch)
        .unwrap();
        assert_eq!(calls.get(), 0, "nothing to reserve: no reservation is made");
    }

    /// A failed plan after a planned one carries no stale state: the failure
    /// empties the scratch's clears and restores, so the caller's "nothing
    /// cleared, nothing restored" does not pick up the last call's
    /// ([`zero_plan`]). Without that emptying the next call would clear the
    /// last call's picks a second time and record its restores.
    #[test]
    fn a_failed_plan_after_a_planned_one_carries_no_stale_state() {
        let planned = [tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1)];
        let failed = [tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0)];
        let mut scratch = BatchScratch::new();
        assert!(zero_plan(&planned, &[0], 0, |_| Ok(()), &mut scratch).is_some());
        assert_eq!(scratch.cleared, vec![0], "the planned call clears its pick");
        assert!(zero_plan(&failed, &[0], 16, |_| Err(()), &mut scratch).is_none());
        assert!(scratch.cleared.is_empty(), "the failure leaves no clear behind");
        assert!(scratch.then.is_empty(), "the failure leaves no restore behind");
        assert!(scratch.first.is_empty(), "the failure leaves no rewritten entries behind");
    }

    /// A call that takes a texture into use and lets it go again may take
    /// another of the same memory into use behind it: the first is given no
    /// zeros, which would land in the second.
    #[test]
    fn a_texture_the_call_lets_go_again_is_given_no_zeros() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x1000, 0, LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED, 0),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
        ];
        let (first, then, cleared) = batch(&textures, &[0, 2]);
        assert_eq!(cleared, [2]);
        assert_eq!(first.iter().map(|t| t.layout).collect::<Vec<_>>(), [
            [LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED],
            [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
        ]);
        assert_eq!(then.iter().map(|t| t.resource as usize).collect::<Vec<_>>(), [0x2000]);
        let (there, back) = copied_batch(&textures, &[0, 2]);
        assert_eq!(there.iter().map(|t| t.resource as usize).collect::<Vec<_>>(), [0x2000]);
        assert_eq!(back.len(), 1);
    }

    /// The copies' barriers leave from and return to where the title's
    /// chain of the texture ends, once for a texture named twice, and wait
    /// for all work ahead; a range that overlaps another gets none.
    #[test]
    fn zeros_are_copied_in_behind_the_titles_batch() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
            tex(0x1000, 0, LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ, 0),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
            ranged(0x2000, WHOLE, LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ, 0),
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_GENERIC_READ, 1),
        ];
        let (there, back) = copied_batch(&textures, &[0, 2, 4]);
        assert_eq!((there.len(), back.len()), (1, 1));
        let (there, back) = (there[0], back[0]);
        assert_eq!((there.resource as usize, back.resource as usize), (0x1000, 0x1000));
        assert_eq!((there.layout, back.layout), ([LAYOUT_GENERIC_READ, LAYOUT_COPY_DEST], [LAYOUT_COPY_DEST, LAYOUT_GENERIC_READ]));
        assert_eq!((there.sync, back.sync), ([SYNC_ALL, SYNC_COPY], [SYNC_COPY, textures[4].sync[1]]));
        assert_eq!((there.access[1], back.access), (ACCESS_COPY_DEST, [ACCESS_COPY_DEST, textures[4].access[1]]));
        assert_eq!((there.flags, back.flags), (0, 0), "the zeros are not discarded");
    }

    /// Zeros wait for the memory's last use where the title's entry waits
    /// for nothing; a wait the title states stays as it is.
    #[test]
    fn zeros_wait_for_what_used_the_memory_before() {
        let mut entry = tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1);
        for (stated, waits) in [(SYNC_NONE, SYNC_ALL), (SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING)] {
            entry.sync = [stated, SYNC_COMPUTE_SHADING];
            entry.access[0] = ACCESS_NO_ACCESS;
            wait_for_the_memory(&mut entry);
            assert_eq!((entry.sync, entry.access[0]), ([waits, SYNC_COMPUTE_SHADING], ACCESS_NO_ACCESS));
        }
    }

    /// The boxes of a subresource cover each row of each slice once, none
    /// taking more than the buffer of zeros holds.
    #[test]
    fn boxes_of_zeros_cover_a_subresource_once() {
        // 3840x2160 and 160x90x128 of 8 bytes a texel, one row past a
        // buffer, slices larger than it, and a single texel.
        for (height, depth, pitch) in [(2160, 1, 30720), (90, 128, 1280), (1025, 1, 8192), (1100, 3, 8192), (1, 1, 256)] {
            let mut seen = vec![0u8; (height * depth) as usize];
            for [y, z, rows, slices] in zero_boxes(height, depth, pitch) {
                assert!(u64::from(rows) * u64::from(slices) * u64::from(pitch) <= ZERO_TEXELS);
                for z in z..z + slices {
                    for y in y..y + rows {
                        seen[(z * height + y) as usize] += 1;
                    }
                }
            }
            assert!(seen.iter().all(|&n| n == 1), "{height} rows, {depth} slices of {pitch} bytes a row");
        }
        assert_eq!(zero_boxes(2160, 1, 30720).count(), 8);
        assert_eq!(zero_boxes(90, 128, 1280).count(), 2);
    }

    /// Every texture dimension the allocator places a render target in has
    /// a view kind, so no pooled target's clear is silently skipped; a
    /// buffer is no render target.
    #[test]
    fn every_texture_dimension_has_a_render_target_view_kind() {
        use windows::Win32::Graphics::Direct3D12::*;
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE1D, false), Some(RtvKind::Texture1D));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE1D, true), Some(RtvKind::Texture1DArray));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE2D, false), Some(RtvKind::Texture2D));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE2D, true), Some(RtvKind::Texture2DArray));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE3D, true), Some(RtvKind::Texture3D));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_BUFFER, false), None);
    }
}
