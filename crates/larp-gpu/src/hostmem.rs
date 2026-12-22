//! The memory the layer takes on the host device, by pool: what each pool
//! holds now, in every build, for a log line ([`second`]) and the
//! performance panel (`crate::overlay::perf`).
//!
//! A pool is a purpose, as one tuning memory names it ([`Pool`]); the
//! maker of a resource names the pool, as a parameter of the function that
//! makes it (`Host::uav_buffer` and its kin, `crate::heaps::buffer`). Each
//! count says where the memory lies ([`Place`], from the heap's
//! properties): the card's own memory (heap types DEFAULT and GPU_UPLOAD,
//! a custom heap in pool L1) or the PC's (UPLOAD, READBACK, the custom
//! write-back heap of `Host::shared_buffer`).
//!
//! What is counted, and its bytes:
//! - A committed resource ([`committed`]): a buffer's width on 64 KiB (the
//!   step D3D12 places a buffer on), a texture's `GetResourceAllocationInfo`
//!   size.
//! - A heap used whole by one maker ([`heap`]): its size. A resource placed
//!   in it takes nothing more (`Host::uav_buffer_from`).
//! - A piece of a heap of `crate::heaps`' ([`piece`]): the piece's length,
//!   in the maker's pool; the heaps themselves ([`heap_of_pieces`]) are
//!   counted apart, and what pieces do not take of them is their free
//!   space.
//! - The textures the title places (`crate::texheap`): D3D12 Memory
//!   Allocator's own counts of its heaps and of the pieces taken, read when
//!   the account is read; the pieces are [`Pool::Streamed`], the rest of
//!   those heaps is free space.
//! - A query heap ([`query_heap`]): the bytes of its answers, the least it
//!   takes (the host does not say what it does take).
//!
//! What is done with the account, the card's budget and what each pool
//! gives up for it, is `crate::cardmem`; its figures end the line.
//!
//! So the pools on the card and the free space of the layer's heaps there
//! are the card's memory the layer took. The system's count of the card's
//! memory in use (`Host::video_memory_groups`) less that is memory nothing
//! here names: the runtime's and the driver's own, DLSS's, the swap chain,
//! pipelines, descriptor heaps (not counted: small, and their
//! memory is the host's to lay out).
//!
//! A count ends when the host destroys the object: a private-data object of
//! the resource's or the heap's ([`Tag`]), which the host releases then, as
//! `crate::host`'s `Gone` and `crate::heaps`' pieces are; no release path
//! has to know of the account. A piece of `crate::heaps` is taken out by
//! that module's own private data, so a piece costs two atomic adds and
//! nothing else. The counts are atomics, read without a lock of the
//! layer's by the panel four times a second ([`now`]).

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// What memory is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Pool {
    /// The textures the title places in its memory and streams: pieces of
    /// D3D12 Memory Allocator's heaps (`crate::texheap`), the kept mip
    /// textures among them (`crate::mips`).
    Streamed = 0,
    /// The title's texture objects (its render targets and the other
    /// textures it makes as objects, `crate::resource` `host_texture`),
    /// their depth twins and the buffers copies between twins and aliased
    /// textures go through.
    Textures,
    /// Host copies of title memory (`crate::shadow`): buffers on the card,
    /// windows mapped on the card or in the PC's memory, buffer objects'
    /// copies, the hashes of copies' pieces on the card.
    Copies,
    /// The title's graphics heap fed on the card (`crate::heapfeed`,
    /// `Host::uav_buffer_in_heap`).
    FedHeap,
    /// The buffers streamed geometry is cut from (`crate::pieces`).
    Geometry,
    /// Ray tracing (`crate::rt`): structures, scratch, the positions' pool,
    /// decoded inputs, instance arrays, counts.
    RayTracing,
    /// What binding takes: the lists' scratch chunks and constants on the
    /// card, indirect work's budget and arguments, the shift table
    /// (`crate::descriptor::host`), the walks' directory and tables
    /// (`crate::memory`), buffers a list's copy goes through.
    Bind,
    /// Frame generation's own textures (`crate::dlssfg`).
    FrameGen,
    /// The sharpening pass's copy of the upscaled picture (`crate::sharpen`).
    Sharpen,
    /// Upload and staging memory the CPU fills for the card to read.
    Upload,
    /// Memory the card writes for the CPU to read: read-back buffers,
    /// textures' read-back buffers (`crate::copyback`), what shaders wrote
    /// to copies fetched back, occlusion query results.
    ReadBack,
    /// Diagnostics and timing: time stamps, the pass recorder, captures.
    Diagnostics,
    /// The heaps the title's alias pool's host copies share
    /// (`crate::poolheap`); without sharing those copies are with the
    /// texture objects and the title memory copies.
    AliasPool,
    /// The layer's own textures between the title's picture and the screen:
    /// the guides Ray Reconstruction reads (`crate::rr` `convert`) and the
    /// picture the title's present is drawn into on a present queue of its
    /// own (`crate::present_queue`).
    Display,
}

/// Every pool, in [`Pool`]'s order.
pub(crate) const POOLS: [Pool; 14] = [
    Pool::Streamed,
    Pool::Textures,
    Pool::Copies,
    Pool::FedHeap,
    Pool::Geometry,
    Pool::RayTracing,
    Pool::Bind,
    Pool::FrameGen,
    Pool::Sharpen,
    Pool::Upload,
    Pool::ReadBack,
    Pool::Diagnostics,
    Pool::AliasPool,
    Pool::Display,
];
const N: usize = POOLS.len();

impl Pool {
    /// Its name in the log line and on the panel (20 characters at most).
    pub(crate) fn name(self) -> &'static str {
        let (key, fallback) = match self {
            Pool::Streamed => ("pool.streamed", "streamed textures"),
            Pool::Textures => ("pool.textures", "texture objects"),
            Pool::Copies => ("pool.copies", "title memory copies"),
            Pool::FedHeap => ("pool.fed_heap", "fed graphics heap"),
            Pool::Geometry => ("pool.geometry", "geometry pieces"),
            Pool::RayTracing => ("pool.ray_tracing", "ray tracing"),
            Pool::Bind => ("pool.bind", "bind scratch, tables"),
            Pool::FrameGen => ("pool.frame_gen", "frame generation"),
            Pool::Sharpen => ("pool.sharpen", "sharpening"),
            Pool::Upload => ("pool.upload", "upload, staging"),
            Pool::ReadBack => ("pool.read_back", "read-backs"),
            Pool::Diagnostics => ("pool.diagnostics", "diagnostics"),
            Pool::AliasPool => ("pool.alias_pool", "alias pool, shared"),
            Pool::Display => ("pool.display", "upscaler, present"),
        };
        larp_core::i18n::lookup(key).unwrap_or(fallback)
    }
}

/// Where memory lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Place {
    /// The card's own memory.
    Card = 0,
    /// The PC's memory.
    Pc = 1,
}

/// D3D12 heap type classification for unique backing attribution (MEMORY-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum HeapKind {
    Default = 0,
    GpuUpload = 1,
    Upload = 2,
    ReadBack = 3,
    CustomL1 = 4,
    CustomL0 = 5,
}

const HEAP_KINDS: [(HeapKind, &str); 6] = [
    (HeapKind::Default, "DEFAULT"),
    (HeapKind::GpuUpload, "GPU_UPLOAD"),
    (HeapKind::Upload, "UPLOAD"),
    (HeapKind::ReadBack, "READBACK"),
    (HeapKind::CustomL1, "CUSTOM_L1"),
    (HeapKind::CustomL0, "CUSTOM_L0"),
];

pub(crate) fn heap_kind_of(heap: &D3D12_HEAP_PROPERTIES) -> HeapKind {
    match heap.Type {
        D3D12_HEAP_TYPE_DEFAULT => HeapKind::Default,
        D3D12_HEAP_TYPE_GPU_UPLOAD => HeapKind::GpuUpload,
        D3D12_HEAP_TYPE_UPLOAD => HeapKind::Upload,
        D3D12_HEAP_TYPE_READBACK => HeapKind::ReadBack,
        D3D12_HEAP_TYPE_CUSTOM if heap.MemoryPoolPreference == D3D12_MEMORY_POOL_L1 => HeapKind::CustomL1,
        _ => HeapKind::CustomL0,
    }
}

/// Backing route: 0 = committed resource, 1 = standalone/pool heap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum Route {
    Committed = 0,
    Heap = 1,
}

/// Unique D3D12 backing telemetry per `(HeapKind, Route)`: `[live_bytes, live_objs, created, released]`.
static BACKING: [[[AtomicU64; 4]; 2]; 6] = [const { [const { [const { AtomicU64::new(0) }; 4] }; 2] }; 6];

fn backing_born(kind: HeapKind, route: Route, bytes: u64) {
    let slot = &BACKING[kind as usize][route as usize];
    slot[0].fetch_add(bytes, Ordering::Relaxed);
    slot[1].fetch_add(1, Ordering::Relaxed);
    slot[2].fetch_add(1, Ordering::Relaxed);
}

fn backing_gone(kind: HeapKind, route: Route, bytes: u64) {
    let slot = &BACKING[kind as usize][route as usize];
    slot[0].fetch_sub(bytes, Ordering::Relaxed);
    slot[1].fetch_sub(1, Ordering::Relaxed);
    slot[3].fetch_add(1, Ordering::Relaxed);
}

/// One-line summary of unique live D3D12 backing by heap type and route
/// (committed vs standalone heap, plus D3D12MA texheap and placed-buffer heaps).
pub(crate) fn backing_summary() -> String {
    use std::fmt::Write;
    let mut s = String::from("; d3d12 unique backing (MB [live, made/freed]):");
    let mut total_live = 0u64;
    for (kind, name) in HEAP_KINDS {
        for (route, rname) in [(Route::Committed, "com"), (Route::Heap, "heap")] {
            let slot = &BACKING[kind as usize][route as usize];
            let bytes = slot[0].load(Ordering::Relaxed);
            let live = slot[1].load(Ordering::Relaxed);
            let made = slot[2].load(Ordering::Relaxed);
            let freed = slot[3].load(Ordering::Relaxed);
            if bytes != 0 || made != 0 {
                total_live += bytes;
                let _ = write!(s, " {name}/{rname} {} [{live}, {made}/{freed}],", bytes >> 20);
            }
        }
    }
    let [tex_heaps, tex_taken] = crate::texheap::bytes().unwrap_or_default();
    total_live += tex_heaps;
    let _ = write!(
        s,
        " texheap_d3d12ma {} (taken {}), heaps_pieces_card {}, heaps_pieces_pc {}, total_unique_backing {} MB",
        tex_heaps >> 20,
        tex_taken >> 20,
        HEAPS[0].load(Ordering::Relaxed) >> 20,
        HEAPS[1].load(Ordering::Relaxed) >> 20,
        (total_live + HEAPS[0].load(Ordering::Relaxed) + HEAPS[1].load(Ordering::Relaxed)) >> 20,
    );
    s
}

/// Where a heap of `heap`'s properties lies.
pub(crate) fn place_of(heap: &D3D12_HEAP_PROPERTIES) -> Place {
    match heap.Type {
        D3D12_HEAP_TYPE_DEFAULT | D3D12_HEAP_TYPE_GPU_UPLOAD => Place::Card,
        D3D12_HEAP_TYPE_CUSTOM if heap.MemoryPoolPreference == D3D12_MEMORY_POOL_L1 => Place::Card,
        _ => Place::Pc,
    }
}

/// Bytes alive by pool and place: committed resources, heaps used whole,
/// pieces of `crate::heaps`' heaps (not `crate::texheap`'s, read at
/// [`now`]).
static BYTES: [[AtomicU64; 2]; N] = [const { [const { AtomicU64::new(0) }; 2] }; N];
/// `crate::heaps`' heaps by place, and the bytes of their pieces taken.
static HEAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static IN_HEAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Objects that took no private data, so are not counted (said once).
static UNTAGGED: AtomicU64 = AtomicU64::new(0);

fn add(pool: Pool, place: Place, bytes: u64) {
    BYTES[pool as usize][place as usize].fetch_add(bytes, Ordering::Relaxed);
}

fn sub(pool: usize, place: usize, bytes: u64) {
    BYTES[pool][place].fetch_sub(bytes, Ordering::Relaxed);
}

/// `resource`, made committed in a heap of `heap`'s properties, is counted
/// into `pool` until the host destroys it.
pub(crate) fn committed(pool: Pool, heap: &D3D12_HEAP_PROPERTIES, resource: &ID3D12Resource) {
    // SAFETY: a plain query of a live resource.
    let desc = unsafe { resource.GetDesc() };
    let bytes = if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        desc.Width.next_multiple_of(64 << 10)
    } else {
        let Some(host) = crate::host::host() else { return };
        // SAFETY: a plain query on a live device.
        unsafe { host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes }
    };
    let shape = crate::vramaccount::shape_of(&desc, pool, SUB_NOW.with(std::cell::Cell::get));
    let census = if pool == Pool::Textures && desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && crate::vramcut::census::on() {
        let key = windows::core::Interface::as_raw(resource) as usize;
        let shape = crate::vramaccount::Shape::of(&desc, pool, SUB_NOW.with(std::cell::Cell::get));
        // (Ahead of the tag, whose release takes the record out.)
        crate::vramcut::census::born(key, shape, bytes);
        key
    } else {
        0
    };
    tag(resource, pool, place_of(heap), heap_kind_of(heap), Route::Committed, bytes, shape, census);
}

/// `heap`, made for `pool` and used whole by it, is counted into it until
/// the host destroys it.
pub(crate) fn heap(pool: Pool, heap: &ID3D12Heap) {
    // SAFETY: a plain query of a live heap.
    let desc = unsafe { heap.GetDesc() };
    tag(heap, pool, place_of(&desc.Properties), heap_kind_of(&desc.Properties), Route::Heap, desc.SizeInBytes, None, 0);
}

/// The bytes of one answer in a query heap of kind `kind`.
fn answer_bytes(kind: D3D12_QUERY_HEAP_TYPE) -> u64 {
    match kind {
        D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS => size_of::<D3D12_QUERY_DATA_PIPELINE_STATISTICS>() as u64,
        D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1 => size_of::<D3D12_QUERY_DATA_PIPELINE_STATISTICS1>() as u64,
        D3D12_QUERY_HEAP_TYPE_SO_STATISTICS => size_of::<D3D12_QUERY_DATA_SO_STATISTICS>() as u64,
        // Occlusion and time stamps: a 64-bit word.
        _ => 8,
    }
}

/// `heap`, a query heap of `count` queries of kind `kind` made for `pool`,
/// is counted into it until the host destroys it: its answers' bytes, on
/// the card (the least it takes: the host does not say).
pub(crate) fn query_heap(pool: Pool, kind: D3D12_QUERY_HEAP_TYPE, count: u32, heap: &ID3D12QueryHeap) {
    tag(heap, pool, Place::Card, HeapKind::Default, Route::Heap, u64::from(count) * answer_bytes(kind), None, 0);
}

/// A heap of `crate::heaps`' of `bytes` was made at `place`;
/// [`heap_of_pieces_gone`] when it is released.
pub(crate) fn heap_of_pieces(place: Place, bytes: u64) {
    HEAPS[place as usize].fetch_add(bytes, Ordering::Relaxed);
}

/// A heap [`heap_of_pieces`] counted was released.
pub(crate) fn heap_of_pieces_gone(place: Place, bytes: u64) {
    HEAPS[place as usize].fetch_sub(bytes, Ordering::Relaxed);
}

/// A piece of `bytes` of a heap of `crate::heaps`' at `place` was taken for
/// `pool`; [`piece_back`] when it is given back.
pub(crate) fn piece(pool: Pool, place: Place, bytes: u64) {
    add(pool, place, bytes);
    IN_HEAPS[place as usize].fetch_add(bytes, Ordering::Relaxed);
}

/// A piece [`piece`] counted was given back.
pub(crate) fn piece_back(pool: Pool, place: Place, bytes: u64) {
    sub(pool as usize, place as usize, bytes);
    IN_HEAPS[place as usize].fetch_sub(bytes, Ordering::Relaxed);
}

/// Counts `bytes` at `place` into `pool` until the host destroys `object`,
/// a texture of kind `shape` where `LARP_RT_ACCOUNT` asks; `census`: its key in `crate::vramcut::census`,
/// 0 for none.
#[allow(clippy::too_many_arguments)]
fn tag(
    object: &ID3D12Object,
    pool: Pool,
    place: Place,
    kind: HeapKind,
    route: Route,
    bytes: u64,
    shape: Option<crate::vramaccount::Shape>,
    census: usize,
) {
    let sub = SUB_NOW.with(std::cell::Cell::get);
    let tag = Box::into_raw(Box::new(Tag { methods: &METHODS, refs: AtomicU32::new(1), pool, place, kind, route, bytes, sub, shape, census }));
    if sub != 0 {
        SUB_BYTES[usize::from(sub) % SUBS].fetch_add(bytes, Ordering::Relaxed);
    }
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(tag.cast()) };
    // Counted first: the host may release the tag at once on a refusal.
    add(pool, place, bytes);
    backing_born(kind, route, bytes);
    if let Some(shape) = shape {
        crate::vramaccount::shape_born(shape, bytes);
    }
    crate::slowdown::born(tag as usize, pool.name(), place as usize, bytes);
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own and releases it when it destroys the object.
    if let Err(e) = unsafe { object.SetPrivateDataInterface(&KEY, &unknown) } {
        // `unknown` goes here and takes the bytes out again.
        if UNTAGGED.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(error = %e, pool = pool.name(), bytes, "memory account: a host object takes no private data and is not counted (said once; counted)");
        }
    }
}

/// A counted object's pool, place and bytes: private data of the object, a
/// minimal COM object (its first field the table of `IUnknown`'s three
/// methods) whose last release takes the bytes out.
#[repr(C)]
struct Tag {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: Pool,
    place: Place,
    kind: HeapKind,
    route: Route,
    bytes: u64,
    /// The part of its pool it is counted in apart ([`Sub`]; 0: none).
    sub: u8,
    /// Its kind in the textures' account (`crate::vramaccount`), if it is in it.
    shape: Option<crate::vramaccount::Shape>,
    /// Its key in the texture census (`crate::vramcut::census`); 0: not in it.
    census: usize,
}

/// MEM-PRO2 round 8 (`LARP_RAM_VRAM_HOLDERS`): parts of a pool counted apart, so the holders'
/// line can say what of the texture objects is the layer's own (depth twins, the buffers alias
/// and stencil copies go through) and not the title's. The maker names the part around its
/// call ([`with_sub`]); every build counts it (two atomic adds per object made and gone).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Sub {
    /// Not counted apart.
    None = 0,
    /// A depth texture's colour twin and its depth plane's twin (`crate::resource`).
    DepthTwin,
    /// The buffer a stencil plane and its twin are copied through (`crate::resource`).
    StencilThrough,
    /// The buffer an alias copy goes through (`crate::texture` `THROUGH`).
    AliasThrough,
}

const SUBS: usize = 4;

/// Bytes alive by [`Sub`].
static SUB_BYTES: [AtomicU64; SUBS] = [const { AtomicU64::new(0) }; SUBS];

thread_local! {
    /// The part the objects this thread counts now are of ([`with_sub`]).
    static SUB_NOW: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Runs `f` with what it counts (committed resources, heaps) in part `sub` of its pool.
pub(crate) fn with_sub<R>(sub: Sub, f: impl FnOnce() -> R) -> R {
    let was = SUB_NOW.with(|s| s.replace(sub as u8));
    let r = f();
    SUB_NOW.with(|s| s.set(was));
    r
}

/// The pool, part and bytes [`tag`] counted `object` in; `None` for an object not counted.
/// (`GetPrivateData` of interface data hands out a reference, released here.)
pub(crate) fn tagged(object: &ID3D12Object) -> Option<(Pool, u8, u64)> {
    let mut size = std::mem::size_of::<*mut c_void>() as u32;
    let mut ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: a plain query of a live object into a pointer-sized buffer of ours.
    unsafe { object.GetPrivateData(&KEY, &mut size, Some((&raw mut ptr).cast())) }.ok()?;
    if ptr.is_null() || size as usize != std::mem::size_of::<*mut c_void>() {
        return None;
    }
    // SAFETY: the interface set under `KEY` is always a `Tag` of ours; the reference the query
    // took is released when `unknown` goes.
    let unknown = unsafe { IUnknown::from_raw(ptr) };
    // SAFETY: as above, alive while `unknown` holds it.
    let tag = unsafe { &*ptr.cast::<Tag>() };
    let out = (tag.pool, tag.sub, tag.bytes);
    drop(unknown);
    Some(out)
}

/// The bytes alive in part `sub`.
pub(crate) fn sub_bytes(sub: Sub) -> u64 {
    SUB_BYTES[sub as usize].load(Ordering::Relaxed)
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Tag::query, add_ref: Tag::add_ref, release: Tag::release };

/// The key of a [`Tag`] in an object's private data.
const KEY: GUID = GUID::from_u128(0x2b7e_41c9_d305_4a86_b1f2_6c0e_93a5_d71b);

impl Tag {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Tag`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Tag::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Tag`.
        unsafe { &*this.cast::<Tag>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Tag`.
        let left = unsafe { &*this.cast::<Tag>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `tag`.
            let tag = unsafe { Box::from_raw(this.cast::<Tag>()) };
            sub(tag.pool as usize, tag.place as usize, tag.bytes);
            if tag.sub != 0 {
                SUB_BYTES[usize::from(tag.sub) % SUBS].fetch_sub(tag.bytes, Ordering::Relaxed);
            }
            backing_gone(tag.kind, tag.route, tag.bytes);
            if let Some(shape) = tag.shape {
                crate::vramaccount::shape_gone(shape, tag.bytes);
            }
            if tag.census != 0 {
                crate::vramcut::census::gone(tag.census);
            }
            crate::slowdown::gone(this as usize);
        }
        left
    }
}

/// The account as it stands.
pub(crate) struct Account {
    /// Bytes by pool and place.
    pub(crate) pools: [[u64; 2]; N],
    /// The free space of the layer's heaps by place, and of it what is in
    /// the streamed textures' heaps (on the card).
    pub(crate) free: [u64; 2],
    pub(crate) streamed_free: u64,
}

impl Account {
    /// What the layer took at `place`: its pools and its heaps' free space.
    pub(crate) fn total(&self, place: Place) -> u64 {
        self.pools.iter().map(|p| p[place as usize]).sum::<u64>() + self.free[place as usize]
    }

    /// The pools at `place` with bytes, largest first.
    pub(crate) fn largest(&self, place: Place) -> Vec<(Pool, u64)> {
        let mut pools: Vec<(Pool, u64)> =
            POOLS.iter().map(|&p| (p, self.pools[p as usize][place as usize])).filter(|&(_, b)| b > 0).collect();
        pools.sort_by_key(|&(_, b)| std::cmp::Reverse(b));
        pools
    }
}

/// Reads the account: atomics, and D3D12 Memory Allocator's own counts
/// (`crate::texheap::bytes`, under the allocator's budget lock, which it
/// writes only when it asks the system for the budget; no lock of the
/// layer's).
pub(crate) fn now() -> Account {
    let mut pools = [[0u64; 2]; N];
    for (p, bytes) in pools.iter_mut().zip(&BYTES) {
        *p = [0, 1].map(|i| bytes[i].load(Ordering::Relaxed));
    }
    let free_of = |i: usize| HEAPS[i].load(Ordering::Relaxed).saturating_sub(IN_HEAPS[i].load(Ordering::Relaxed));
    let mut free = [free_of(0), free_of(1)];
    let [heaps, taken] = crate::texheap::bytes().unwrap_or_default();
    let streamed_free = heaps.saturating_sub(taken);
    pools[Pool::Streamed as usize][Place::Card as usize] += taken;
    free[Place::Card as usize] += streamed_free;
    Account { pools, free, streamed_free }
}

/// The title's write-combined heap's allocator object, 0 until named
/// ([`title_wc_heap`]).
static TITLE_WC_HEAP: AtomicU64 = AtomicU64::new(0);

/// Names the title's write-combined heap's allocator (the object's address;
/// `larp_game::hooks::Capacities::wc_heap_allocator`), for the line's
/// reading of how full that heap is: the title stops at a break when an
/// allocation finds no room in it.
pub fn title_wc_heap(allocator: usize) {
    TITLE_WC_HEAP.store(allocator as u64, Ordering::Relaxed);
}

/// The title's write-combined heap as its allocator counts it: bytes
/// handed out, the heap's size, and the largest allocation made so far.
/// Zeros before the title made the heap.
pub(crate) fn title_wc_heap_use() -> Option<[u64; 3]> {
    let allocator = TITLE_WC_HEAP.load(Ordering::Relaxed) as usize;
    if allocator == 0 {
        return None;
    }
    // SAFETY: a static object of the title's image, named by the build's
    // table; three aligned u64 fields the title writes under its own lock,
    // read here as figures for a log line.
    Some([88, 48, 128].map(|at| unsafe { ((allocator + at) as *const u64).read_volatile() }))
}

/// How often the line is written.
const EVERY: Duration = Duration::from_secs(30);

/// When the line was last written, in milliseconds from [`START`]; whether
/// the card's use was above its budget at the last look.
static START: OnceLock<Instant> = OnceLock::new();
static WRITTEN: AtomicU64 = AtomicU64::new(0);
static OVER: AtomicBool = AtomicBool::new(false);

/// Once a second (the frame line's): writes the account's line every
/// [`EVERY`], and at once when the card's use first passes its budget.
///
/// (upstream 64e95367, 7a579be6) Whether the use is over the budget is read
/// from the figures `crate::cardmem` asks the system for once a frame anyway
/// (no call into the system here), against cardmem's budget (the system's,
/// or `--card-budget`'s where lower); the system's two counts the line shows
/// are asked only when it is written.
/// MEM-PRO2: `LARP_HOSTMEM_INFO=1` (unset: off): the account's line is
/// written at INFO, so a release build (which compiles DEBUG out) shows the
/// card's memory by pool, the PC's by pool and the system's count every 30 s
/// and when the card's use passes its budget. For the VRAM hunt: pc5-rv43
/// had the card's own 12.1 of 13.9 GB in use with no line naming the pools.
fn info_of(v: Option<&str>) -> bool {
    v.is_some_and(|v| v.trim() == "1")
}

fn info_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = info_of(std::env::var("LARP_HOSTMEM_INFO").ok().as_deref());
        if on {
            tracing::info!("MEM-PRO2 LARP_HOSTMEM_INFO on: the layer's memory by pool (card and PC) at INFO every 30 s");
        }
        on
    })
}

pub(crate) fn second() {
    if !tracing::enabled!(tracing::Level::DEBUG) && !info_on() && !crate::vramaccount::on() { return; }
    let start = *START.get_or_init(Instant::now);
    let now = start.elapsed().as_millis() as u64;
    let over = crate::cardmem::figures().is_some_and(|f| f.used > f.budget);
    let was_over = OVER.swap(over, Ordering::Relaxed);
    let passed = over && !was_over;
    if !passed && now < WRITTEN.load(Ordering::Relaxed) + EVERY.as_millis() as u64 {
        return;
    }
    WRITTEN.store(now, Ordering::Relaxed);
    let groups = crate::host::host_if_initialized().and_then(|h| h.video_memory_groups());
    line(groups, passed);
}

/// The account's line. The kept mip textures' bytes in it are read under
/// the mip handles' lock (`crate::mips::kept_bytes`): once a line, not by
/// the panel.
fn line(groups: Option<[[u64; 4]; 2]>, passed: bool) {
    let mb = |b: u64| b >> 20;
    let a = now();
    let kept = crate::mips::kept_bytes();
    let list = |place: Place| {
        a.largest(place)
            .iter()
            .map(|&(p, b)| {
                if p == Pool::Streamed {
                    format!("{} {} (kept mip textures {})", p.name(), mb(b), mb(kept))
                } else {
                    format!("{} {}", p.name(), mb(b))
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let card = a.total(Place::Card);
    let system = groups.map_or_else(
        || "the system reports no figures".to_owned(),
        |[own, shared]| {
            format!(
                "the system's count: the card's own memory in use {} of a budget of {}, the PC's shared with the card in \
                 use {} of {}; on the card and in no pool (the runtime's and the driver's, DLSS's, the swap chain, \
                 pipelines, descriptor heaps): {}",
                mb(own[1]),
                mb(own[0]),
                mb(shared[1]),
                mb(shared[0]),
                (own[1] as i64 - card as i64) / (1 << 20)
            )
        },
    );
    let text = continued(&format!(
        "the layer's memory on the host device, MB{}: on the card {}: {}; free in the layer's heaps there {} (of it in the \
         streamed textures' heaps {}); in the PC's memory {}: {}; free in the layer's heaps there {}; {}{}{}{}{}",
        if passed { ", as the card's use passes its budget" } else { "" },
        mb(card),
        list(Place::Card),
        mb(a.free[0]),
        mb(a.streamed_free),
        mb(a.total(Place::Pc)),
        list(Place::Pc),
        mb(a.free[1]),
        system,
        match title_wc_heap_use() {
            Some([used, size, largest]) if size > 0 => format!(
                "; the title's write-combined heap: {} of {} handed out, its largest allocation {}{}",
                mb(used),
                mb(size),
                mb(largest),
                match crate::wcdemand::figures() {
                    Some((
                        [now, most, outside, refused],
                        [commits, commit_ms, decommits, decommit_ms],
                    )) => format!(
                        ", live-range eager-commit credit {} (peak {}); shared pages can be credited once per overlapping \
                         allocation, {outside} pages committed for an access outside an allocation, {refused} \
                         commits refused, {commits:.1} commits ({commit_ms:.3} ms) and \
                         {decommits:.1} decommits ({decommit_ms:.3} ms) a frame",
                        mb(now),
                        mb(most)
                    ),
                    None => ", committed whole".to_owned(),
                }
            ),
            _ => String::new(),
        },
        match UNTAGGED.load(Ordering::Relaxed) {
            0 => String::new(),
            n => format!("; {n} objects not counted (they took no private data)"),
        },
        crate::cardmem::line(&a, kept),
        crate::vramaccount::text()
    ));
    if info_on() || crate::vramaccount::on() {
        tracing::info!("{text}");
    } else {
        tracing::debug!("{text}");
    }
}

#[cfg(test)]
#[test]
fn hostmem_info_is_off_unless_asked() {
    assert!(!info_of(None));
    assert!(!info_of(Some("0")));
    assert!(!info_of(Some("yes")));
    assert!(info_of(Some(" 1 ")));
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    /// The account's arrays are indexed by the pool and listed by [`POOLS`].
    #[test]
    fn every_pool_is_at_its_own_place_with_its_own_name() {
        let mut names = std::collections::BTreeSet::new();
        for (i, &pool) in POOLS.iter().enumerate() {
            assert_eq!(pool as usize, i);
            assert!(names.insert(pool.name()), "{}", pool.name());
        }
        assert_eq!(POOLS.last(), Some(&Pool::Display));
    }

    #[test]
    fn a_query_heaps_answers_are_counted_by_their_kind() {
        assert_eq!(answer_bytes(D3D12_QUERY_HEAP_TYPE_OCCLUSION), 8);
        assert_eq!(answer_bytes(D3D12_QUERY_HEAP_TYPE_TIMESTAMP), 8);
        assert_eq!(answer_bytes(D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS), 11 * 8);
        assert_eq!(answer_bytes(D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1), 14 * 8);
    }
}

/// The longest line of a report ([`continued`]), as the logging rule has
/// it (`larp_core::logging`). (upstream d36d11e7)
const MOST: usize = 200;

/// `text` laid out as the logging rule wants a long report: its first
/// `; `-separated part on the first line, every further part on a line of
/// its own indented two spaces, and a part that would pass [`MOST`]
/// continued, after the `, ` where it would, on a further indented line.
fn continued(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + text.len() / 32);
    for (i, part) in text.split("; ").enumerate() {
        let mut width = 0;
        if i > 0 {
            out.push_str(";\n  ");
            width = 2;
        }
        for (j, piece) in part.split(", ").enumerate() {
            // The `, ` before the piece and the `,` a later break leaves.
            if j > 0 && width + 3 + piece.len() > MOST {
                out.push_str(",\n  ");
                width = 2;
            } else if j > 0 {
                out.push_str(", ");
                width += 2;
            }
            out.push_str(piece);
            width += piece.len();
        }
    }
    out
}

#[cfg(test)]
mod continued_tests {
    use super::{MOST, continued};

    /// Must fail without the fix: the account was one line of 900 to 1,300 characters.
    #[test]
    fn a_long_report_continues_on_indented_lines_none_past_the_most() {
        let pools = (0..40).map(|i| format!("pool number {i} {}", i * 37)).collect::<Vec<_>>().join(", ");
        let text = format!("the layer's memory, MB: on the card 9000: {pools}; free there 12; the system's count: 3 of 4");
        let laid = continued(&text);
        let lines = laid.lines().collect::<Vec<_>>();
        assert!(lines.len() > 3);
        assert!(lines.iter().all(|l| l.len() <= MOST), "{laid}");
        assert!(lines[1..].iter().all(|l| l.starts_with("  ") && !l.starts_with("   ")));
        assert!(lines.iter().any(|l| l == &"  free there 12;"));
        let back = laid.replace(";\n  ", "; ").replace(",\n  ", ", ");
        assert_eq!(back, text);
    }

    #[test]
    fn a_short_report_stays_on_one_line_per_part() {
        assert_eq!(continued("memory: a 1, b 2"), "memory: a 1, b 2");
        assert_eq!(continued("memory: a 1; b 2"), "memory: a 1;\n  b 2");
    }
}
