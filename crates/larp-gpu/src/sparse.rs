//! Buffers whose card memory follows their use: ray tracing's structure memory and positions'
//! pool (`crate::rt`) and the buffers of streamed geometry's pieces (`crate::pieces`), named by
//! addresses that must not change but used in a part of their size.
//!
//! A [`Sparse`] is a D3D12 reserved buffer (`CreateReservedResource`): its address range is its
//! whole size, and card memory is mapped into it chunk by chunk, a chunk a whole number of
//! 64 KiB tiles (`ID3D12CommandQueue::UpdateTileMappings`, whose ranges count "in tiles (not
//! bytes)"; a reserved resource may "have tiles from multiple heaps"). The memory of a chunk is
//! a piece of a heap of `crate::heaps` (kind `Card`, [`crate::heaps::Tiles`]), counted in the
//! memory account (`crate::hostmem`, the pool of the buffer's [`Class`]) while the chunk holds
//! it and back in the heaps when it does not. A buffer's layout is row-major, reserved or not, so its bytes
//! are where a whole buffer's are.
//!
//! Reserved resources need tiled resources tier 1 (`D3D12_FEATURE_D3D12_OPTIONS`); below it
//! they "cannot be used, not even for buffers". There, or where the creation fails,
//! [`Sparse::new`] makes nothing and the caller makes the buffer whole.
//!
//! "Mappings start off all NULL when a resource is initially created", and on tier 1 "GPU
//! reads or writes to NULL mappings are undefined": nothing may touch a chunk that is not
//! mapped. So what uses bytes of a buffer holds a [`Span`] of them ([`Sparse::span`]): each
//! chunk it touches counts one more user, and a chunk with no memory takes its piece then, at
//! the call, so that a want of heap memory is known where the work can still be refused. The
//! span's drop counts the users down. A chunk is unmapped (no memory), taken (its piece, the
//! mapping not yet on a queue) or mapped. A taken chunk whose users go to none gives its piece
//! back at once: nothing on a queue maps it. A mapped chunk with no user for [`IDLE_US`] is
//! unmapped: a structure freed and another built in its place a frame later costs no queue
//! operation.
//!
//! Acceleration structures (the ray-tracing specification, "Acceleration structure memory
//! restrictions"): "if a tile is ever mapped into an ASB and a non-ASB simultaneously ... this
//! is an error", so a piece is in one buffer at a time: it goes back to the heaps only after
//! its mapping to NULL has run ([`send`]), and a buffer that ends maps its chunks to NULL
//! before its pieces go. "Mapping a tile into or out of an acceleration structure invalidates
//! that tile's contents": a chunk is mapped before the first build into it, and unmapped only
//! with no user, so with no structure that lies in it.
//!
//! The queue operations ([`send`], from `Host::submit` beside the layer's other sends, ahead of
//! the submission's lists and under the submission lock): every taken chunk is mapped, on the
//! graphics queue, the send marked so that every compute submission from here on goes behind
//! it; every chunk to be unmapped is mapped to NULL there, behind every compute flight in the
//! air, and its piece goes back once the submission has finished (`crate::host::retire`). All
//! of a buffer's mappings go to the one queue, so they run in the order they were decided. A
//! span taken while a list is recorded has its chunks mapped at the start of the next
//! submission, whichever it is, ahead of that submission's lists; the list is submitted then or
//! later, behind the mapping in the graphics queue's order or by the compute queue's wait for
//! the sends.
//!
//! The pieces' buffers ([`Class::Geometry`]) are written from the copy queue (a piece's bytes
//! going up, `Host::pieces_send`), which nothing above orders against the graphics queue. So
//! every send that maps a chunk of theirs is followed by a signal of a fence of its own on the
//! graphics queue (`Host::geometry_tiles_sent`), and the copy queue waits for it before the
//! copies of that submission or any later one (`Host::copies_behind_tiles`): a copy into a
//! piece runs with the piece's chunks mapped. An unmapping needs no such wait: a chunk is
//! unmapped only when no piece holds it, and one a piece takes after that is mapped anew, behind
//! the unmapping on the same queue. A copy queued for a piece released since
//! may run with its chunk unmapped, and is dropped there: such a buffer is reserved only from
//! tier 2, where "writes to NULL mappings are discarded" and reads of them give zeros (a read
//! rounded up past a piece's end may reach a chunk with no memory).
//!
//! Lock order: [`SPARSE`] is taken under any of `crate::rt`'s locks (a span dropped with a
//! structure's record, a range of the positions' pool, what a top level holds or what a heap
//! slot shows, under the lock of what held it) and under `crate::pieces`' state (a piece's
//! span taken and dropped), never before one; under it only the heaps'
//! lock is taken (a chunk's piece taken or given back), and under that the list of what was
//! made (`crate::made`, a new heap). The submission lock is held around
//! [`send`] and never taken under [`SPARSE`]; nothing is retired under it.
//!
//! SPARSE-OFFLOCK (`LARP_SPARSE_OFFLOCK`, off by default; upstream larpcity/larp #306, hand-ported
//! onto our heap kinds, memory switches and RT/geometry isolation). `1` (or `on`, `all`): both
//! parts; `alloc` or `coalesce`: that part alone, to qualify them apart.
//! - `alloc`: a span takes the pieces of its chunks with no memory with [`SPARSE`] let go
//!   ([`span_in`]), so the heaps' lock and a new heap's making no longer stand inside it, nor
//!   [`send`] behind them under the submission lock. Under the lock again it reconciles: a chunk
//!   another span gave memory in the meantime keeps that one (the piece taken for it goes back
//!   off the lock); a failed take is retried only when something moved forward (a duplicate let
//!   go, the chunk filled by another), at most once a chunk of the span, else the span is refused
//!   with nothing taken. A span dropped gives the pieces of its chunks that were never mapped
//!   back off the lock ([`release_in`]).
//! - `coalesce`: [`update`] merges a call's ranges that follow one another in the buffer and in
//!   the heap (or both to NULL) into one range ([`coalesce_ops`]): the same calls, fewer ranges
//!   for the driver to walk on the graphics queue, which the copy queue waits behind
//!   (`Host::copies_behind_tiles`).
//! The per-frame count is on the copy queue's report line ([`tile_line`]).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// D3D12's tile.
const TILE: u64 = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64;

/// How long a mapped chunk stands with no user before it is unmapped, in microseconds.
const IDLE_US: u64 = 2_000_000;
/// The same while the card's use is past its target (`crate::cardmem`): an empty chunk's
/// memory is what the card lacks then, and a quarter of a second still spares the chunks a
/// structure freed and built again a frame later.
const IDLE_TIGHT_US: u64 = 250_000;

/// How long a chunk with no user stands mapped, by whether the card's use is past its target.
fn idle_us(tight: bool) -> u64 {
    if tight { IDLE_TIGHT_US } else { IDLE_US }
}

/// Paging gives idle chunks back at once (`LARP_STREAM_TRIM` with `chunks`,
/// `crate::cpuhelp::stream`): while set, a mapped chunk with no user is
/// unmapped at the next [`send`] whatever its idle time. Off (the default):
/// [`IDLE_US`] as before.
static HURRY: AtomicBool = AtomicBool::new(false);

/// Chunks unmapped before [`IDLE_US`] because of [`HURRY`], and their bytes,
/// since the start.
static EARLY: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`offlock`]'s part: pieces taken with [`SPARSE`] let go.
const OFFLOCK_ALLOC: u8 = 1;
/// [`offlock`]'s part: a call's following ranges merged.
const OFFLOCK_COALESCE: u8 = 2;

/// `LARP_SPARSE_OFFLOCK`'s parts (module comment): unset, `0` or a word not known: none.
fn offlock_of(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        // Unset: both, the default since 21 Dec (SWITCH-CLEANUP-2); `0` turns it off.
        None | Some("1" | "on" | "all") => OFFLOCK_ALLOC | OFFLOCK_COALESCE,
        Some("alloc") => OFFLOCK_ALLOC,
        Some("coalesce") => OFFLOCK_COALESCE,
        _ => 0,
    }
}

/// `LARP_SPARSE_OFFLOCK`, read once; an INFO line the first time when on.
fn offlock() -> u8 {
    static PARTS: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *PARTS.get_or_init(|| {
        let parts = offlock_of(std::env::var("LARP_SPARSE_OFFLOCK").ok().as_deref());
        if parts != 0 {
            tracing::info!(
                alloc = parts & OFFLOCK_ALLOC != 0,
                coalesce = parts & OFFLOCK_COALESCE != 0,
                "LARP_SPARSE_OFFLOCK active: reserved buffers' chunk pieces taken with the buffers' lock let go \
                 (alloc), following tile ranges of one UpdateTileMappings merged (coalesce); upstream #306"
            );
        }
        parts
    })
}

/// Since the last report: `UpdateTileMappings` calls, their ranges before and after [`coalesce_ops`].
static TILE_CALLS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The copy queue report's part for the tile mappings over `frames` frames (`Host` `copy_line`):
/// `None` with `LARP_SPARSE_OFFLOCK` off or no call made.
pub(crate) fn tile_line(frames: f64) -> Option<String> {
    let parts = offlock();
    if parts == 0 {
        return None;
    }
    let [calls, before, after] = TILE_CALLS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if calls == 0 || frames <= 0.0 {
        return None;
    }
    let n = |v: u64| v as f64 / frames;
    Some(format!(
        "tile mappings of reserved buffers (LARP_SPARSE_OFFLOCK alloc {}, coalesce {}) per frame: UpdateTileMappings \
         calls {:.2} (calls before coalescing {:.2}, after {:.2}: merging is within a call), ranges before coalescing \
         {:.2}, after {:.2}",
        parts & OFFLOCK_ALLOC != 0,
        parts & OFFLOCK_COALESCE != 0,
        n(calls),
        n(calls),
        n(calls),
        n(before),
        n(after),
    ))
}

/// Whether an idle chunk whose last user went at `at` is unmapped at `now`
/// after standing idle for `idle` (pure: the decision [`send`] makes).
fn expired(at: u64, now: u64, idle: u64, hurry: bool) -> bool {
    hurry || at + idle <= now
}

/// Sets or clears [`HURRY`]; set, the chunks idle now are unmapped at the
/// next submission ([`send`] runs: they are pending). Returns the chunks idle
/// and their bytes when it was set.
pub(crate) fn hurry(on: bool) -> (u64, u64) {
    HURRY.store(on, Ordering::Relaxed);
    if !on {
        return (0, 0);
    }
    let idle = idle_now();
    PENDING.store(true, Ordering::Release);
    idle
}

/// The mapped chunks with no user now, and their bytes (every class).
pub(crate) fn idle_now() -> (u64, u64) {
    let r = registry();
    let (mut n, mut bytes) = (0, 0);
    for e in r.buffers.values().filter(|e| !e.dead) {
        for k in e.chunks.values() {
            if k.mapped && k.users == 0 {
                n += 1;
                bytes += e.chunk;
            }
        }
    }
    (n, bytes)
}

/// Chunks unmapped early ([`HURRY`]) and their bytes, since the start.
pub(crate) fn early() -> (u64, u64) {
    (EARLY[0].load(Ordering::Relaxed), EARLY[1].load(Ordering::Relaxed))
}

/// Bytes of chunks with memory of `class` (`LARP_RAM_VRAM_HOLDERS`).
pub(crate) fn held_of(class: Class) -> u64 {
    HELD[class as usize].load(Ordering::Relaxed)
}

/// Bytes of chunks with memory, every class (the memory line).
pub(crate) fn held_bytes() -> u64 {
    HELD.iter().map(|h| h.load(Ordering::Relaxed)).sum()
}

/// What a buffer is for, for the counts.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// The positions' pool.
    Positions = 0,
    /// The title's structure memory.
    Structures = 1,
    /// The buffers of streamed geometry's pieces.
    Geometry = 2,
}

/// How many [`Class`]es there are.
const CLASSES: usize = 3;

impl Class {
    /// The pool of the memory account its chunks' memory is counted in.
    fn pool(self) -> crate::hostmem::Pool {
        match self {
            Class::Positions | Class::Structures => crate::hostmem::Pool::RayTracing,
            Class::Geometry => crate::hostmem::Pool::Geometry,
        }
    }

    /// The kind of heap its chunks lie in: chunks that move ([`moves`]) apart
    /// from those that never do, which kept heaps from emptying among them.
    fn heaps(self) -> crate::heaps::Kind {
        match self {
            Class::Positions | Class::Structures => crate::heaps::Kind::CardTilesFixed,
            Class::Geometry => crate::heaps::Kind::CardTiles,
        }
    }

    /// The least tiled resources tier a buffer of it is reserved at: where nothing touches a
    /// chunk that is not mapped, the first; where a read or a late write may (module comment,
    /// the pieces' buffers), the second.
    fn tier(self) -> i32 {
        match self {
            Class::Positions | Class::Structures => D3D12_TILED_RESOURCES_TIER_1.0,
            Class::Geometry => D3D12_TILED_RESOURCES_TIER_2.0,
        }
    }
}

/// A reserved buffer, mapped where it is used. Its memory is let go when the last holder drops
/// it: the owner and every [`Span`] of it.
pub(crate) struct Sparse {
    id: u64,
    resource: ID3D12Resource,
    width: u64,
    /// A chunk's bytes: whole tiles.
    chunk: u64,
    class: Class,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Sparse {}
// SAFETY: as above.
unsafe impl Sync for Sparse {}

/// Chunks `first` to `last` of a [`Sparse`] in use: mapped from the next submission on, and not
/// unmapped while the span is held.
pub(crate) struct Span {
    sparse: Arc<Sparse>,
    first: u32,
    last: u32,
}

/// A chunk with memory: its users, its piece, whether its mapping was sent, and since when it
/// has had no user (the time its last user went, in [`crate::host::now_us`]'s microseconds).
struct Chunk<T = crate::heaps::Tiles> {
    users: u32,
    tiles: T,
    mapped: bool,
    idle_at: Option<u64>,
}

/// A free-threaded D3D12 object held as `Send`, so a [`Registry`] of the tests' doubles is `Send`
/// of itself.
struct Free<T>(T);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Free<ID3D12Resource> {}

/// A buffer alive, by its id: its chunks with memory, by index. `dead`: its owner and spans are
/// gone; its mapped chunks are mapped to NULL at the next [`send`], then it goes.
struct Entry<T = crate::heaps::Tiles, R = Free<ID3D12Resource>> {
    resource: R,
    chunk: u64,
    width: u64,
    class: Class,
    chunks: BTreeMap<u32, Chunk<T>>,
    dead: bool,
}

/// The buffers alive and the work for the next [`send`]: chunks taken (to be mapped), chunks
/// whose last user went (by that time, oldest first; one used again since is passed over), and
/// buffers ended with chunks mapped.
struct Registry<T = crate::heaps::Tiles, R = Free<ID3D12Resource>> {
    buffers: BTreeMap<u64, Entry<T, R>>,
    next: u64,
    to_map: BTreeSet<(u64, u32)>,
    idle: VecDeque<(u64, u64, u32)>,
    dead: Vec<u64>,
}

static SPARSE: Mutex<Registry> =
    Mutex::new(Registry { buffers: BTreeMap::new(), next: 0, to_map: BTreeSet::new(), idle: VecDeque::new(), dead: Vec::new() });

fn registry() -> std::sync::MutexGuard<'static, Registry> {
    SPARSE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether [`send`] has work: set under [`SPARSE`]'s lock, read without it.
static PENDING: AtomicBool = AtomicBool::new(false);

/// The device's tiled resources tier, asked once (-1: not yet).
static TIER: AtomicI32 = AtomicI32::new(-1);

/// Per [`Class`]: reserved buffers alive, their bytes, bytes of chunks with memory, chunks
/// mapped; buffers made whole in place of reserved ones and spans refused for want of heap
/// memory, since the start; chunks mapped and unmapped since the last report.
static BUFFERS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static RESERVED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static HELD: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static MAPPED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static WHOLE: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static REFUSED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static MAPS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static UNMAPS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];

/// The device's tiled resources tier (0 where it is not known).
fn tier(device: &ID3D12Device) -> i32 {
    let known = TIER.load(Ordering::Relaxed);
    if known >= 0 {
        return known;
    }
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32)
    };
    let mut tier = if asked.is_ok() { options.TiledResourcesTier.0 } else { 0 };
    // `LARP_RT_WHOLE`: the buffers are made whole whatever the device has, for a frame
    // capture: a replay builds the structures again in buffers it maps itself, and one of a
    // capture with reserved buffers stopped the card in a structure build (NVIDIA Nsight
    // Graphics 2026.4 under Proton; whether the mappings are why is not shown).
    // `LARP_WINE_NO_SPARSE` (on by default under Wine; `=0` turns it off): no reserved
    // buffers. A session on an RTX 5070 Ti (driver 620.73, Proton + vkd3d) ended with the
    // whole PC down, the kernel saying `intermapRegisterDmaMapping: Failed to insert new
    // mapping node` and `gpu_vaspace.c:1846/4155` asserts: the GPU virtual address space
    // map/unmap paths that vkd3d's sparse binding (UpdateTileMappings -> vkQueueBindSparse)
    // drives at every chunk map/unmap. Whole buffers take no such path.
    let no_sparse = match std::env::var("LARP_WINE_NO_SPARSE") {
        Ok(v) => v != "0",
        Err(_) => crate::host::on_wine(),
    };
    // Read `LARP_RT_WHOLE` before either early return below: behind them
    // it was never read (and never warned on an unknown word) when the
    // tier was below 1.0 or `no_sparse` already made the buffers whole.
    let rt_whole = larp_core::switch::on("LARP_RT_WHOLE");
    if tier >= D3D12_TILED_RESOURCES_TIER_1.0 && no_sparse {
        tracing::warn!(
            tier,
            "LARP_WINE_NO_SPARSE: no reserved buffers (NVIDIA GPU VA mapping crash under Wine); ray tracing's \
             structure memory, positions' pool and streamed geometry's buffers are made whole (LARP_WINE_NO_SPARSE=0 to undo)"
        );
        tier = 0;
        TIER.store(tier, Ordering::Relaxed);
        return tier;
    }
    if tier >= D3D12_TILED_RESOURCES_TIER_1.0 && rt_whole {
        tracing::info!(
            tier,
            "LARP_RT_WHOLE: ray tracing's structure memory and positions' pool are made whole although the host \
             device has tiled resources"
        );
        tier = 0;
        TIER.store(tier, Ordering::Relaxed);
        return tier;
    }
    TIER.store(tier, Ordering::Relaxed);
    if tier < D3D12_TILED_RESOURCES_TIER_1.0 {
        tracing::warn!(
            tier,
            "no tiled resources on the host device: ray tracing's structure memory and positions' pool and the buffers of \
             streamed geometry are made whole"
        );
    } else {
        tracing::info!(
            tier,
            "tiled resources on the host device: ray tracing's structure memory and positions' pool are reserved buffers, \
             mapped where they are used; the buffers of streamed geometry too from tier 2"
        );
    }
    tier
}

/// A buffer of `class` was made whole where a reserved one was asked for (counted).
pub(crate) fn whole(class: Class) {
    WHOLE[class as usize].fetch_add(1, Ordering::Relaxed);
}

/// Round a non-empty byte width up to whole chunks without overflowing.
fn round_up_to_chunk(size: u64, chunk: u64) -> Option<u64> {
    if chunk == 0 {
        return None;
    }
    let size = size.max(1);
    let remainder = size % chunk;
    if remainder == 0 {
        Some(size)
    } else {
        size.checked_add(chunk - remainder)
    }
}

/// The inclusive chunk range touched by a byte span, clamped to the buffer.
fn span_chunks(width: u64, chunk: u64, at: u64, len: u64) -> Option<(u32, u32)> {
    if chunk == 0 || at >= width {
        return None;
    }
    // A zero-length use still holds the byte at `at`. Saturation makes an
    // oversized range cover the remaining buffer instead of wrapping back
    // to an earlier chunk.
    let end = at.saturating_add(len.max(1)).min(width);
    Some(((at / chunk) as u32, ((end - 1) / chunk) as u32))
}

/// Dedicated VRAM threshold for committing streamed geometry buffers whole:
/// 14 GiB.
///
/// Using 14 GiB instead of an exact `16 << 30` includes 16 GB GPUs whose
/// driver/OS reserves a few dozen MiB (for example, cards reporting ~16,064 to
/// 16,338 MiB instead of 16,384 MiB), while keeping 8–12 GB GPUs on sparse
/// tile-mapped buffers.
const GEOMETRY_WHOLE_VRAM: u64 = 14 << 30;

/// Physical system RAM threshold for committing streamed geometry buffers
/// whole: 20 GiB.
///
/// Under WDDM a committed `D3D12_HEAP_TYPE_DEFAULT` buffer is charged 1:1 to
/// Windows commit (so it can be paged out on eviction), even while it is
/// resident in VRAM: `Evict` does not lower the charge, only releasing the
/// resource does. A whole buffer therefore charges every byte of its width,
/// where a tile-mapped one charges only the chunks that hold live pieces.
/// 20 GiB includes 24 GB and larger systems (firmware and integrated GPU
/// reserve keep the reported size below 24 GiB, as `GEOMETRY_WHOLE_VRAM` sits
/// below 16 GiB) and keeps 16 GB systems, and an unknown size (0), on
/// tile-mapped buffers.
const GEOMETRY_WHOLE_RAM: u64 = 20 << 30;

/// Whether a host with `dedicated_vram` bytes of dedicated VRAM and
/// `physical_ram` bytes of physical system RAM commits streamed geometry
/// buffers whole instead of tile-mapping them.
#[inline]
fn geometry_whole_fits(dedicated_vram: u64, physical_ram: u64) -> bool {
    dedicated_vram >= GEOMETRY_WHOLE_VRAM && physical_ram >= GEOMETRY_WHOLE_RAM
}

/// MEM-PRO6 (`LARP_RAM_GEOMETRY_TILED=1`, off by default): streamed geometry stays tile-mapped
/// even where [`geometry_whole_fits`] would commit it whole, so its buffers charge VRAM and
/// Windows commit only for the chunks that hold live pieces. The tiled path is the one smaller
/// hosts run (same pieces, same bytes); the price is `UpdateTileMappings` work on the queue.
fn geometry_tiled_of(v: Option<&str>) -> bool {
    v.is_some_and(|s| matches!(s.trim(), "1" | "on"))
}
fn geometry_tiled_forced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = geometry_tiled_of(std::env::var("LARP_RAM_GEOMETRY_TILED").ok().as_deref());
        if on {
            tracing::info!("streamed geometry (LARP_RAM_GEOMETRY_TILED): tile-mapped on every host");
        }
        on
    })
}

impl Sparse {
    /// A reserved buffer of `size` bytes (on `chunk`, whole tiles) starting in `state`, with
    /// unordered access, nothing mapped. `None` below the tiled resources tier its class needs
    /// ([`Class::tier`]), for streamed geometry on hosts with at least 14 GiB dedicated VRAM and
    /// 20 GiB physical RAM, or where it cannot be made (said once): the caller makes the buffer
    /// whole.
    pub(crate) fn new(size: u64, chunk: u64, state: D3D12_RESOURCE_STATES, class: Class) -> Option<Arc<Sparse>> {
        let host = crate::host::host()?;
        // Streamed geometry on a host with >= 14 GiB dedicated VRAM and >= 20 GiB
        // physical RAM: commit whole instead of tile-mapping. Each
        // `UpdateTileMappings` on the graphics queue stalls the copy queue
        // (`Host::copies_behind_tiles`), causing streaming hitches. `pieces` commits
        // a DEFAULT buffer whole when `None` is returned, and WDDM charges all of it
        // to Windows commit although it lies in VRAM (`GEOMETRY_WHOLE_RAM`), so with
        // less RAM the buffers stay tile-mapped and charge only their mapped chunks.
        let (vram, ram) = if class == Class::Geometry {
            (host.adapter_memory(), crate::hwinfo::ram_bytes())
        } else {
            (0, 0)
        };
        if class == Class::Geometry && !geometry_tiled_forced() && geometry_whole_fits(vram, ram) {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::info!(
                    vram_mb = vram >> 20,
                    ram_mb = ram >> 20,
                    "streamed geometry: buffers committed whole, not tile-mapped \
                     (dedicated VRAM >= 14 GiB and physical RAM >= 20 GiB)"
                );
            });
            return None;
        }
        Sparse::tiled(size, chunk, state, class)
    }

    /// [`Sparse::new`] whatever the card's memory (its tests, on a large card).
    pub(crate) fn tiled(size: u64, chunk: u64, state: D3D12_RESOURCE_STATES, class: Class) -> Option<Arc<Sparse>> {
        let host = crate::host::host()?;
        if tier(&host.device) < class.tier() || chunk == 0 || !chunk.is_multiple_of(TILE) {
            return None;
        }
        let width = round_up_to_chunk(size, chunk)?;
        if width / chunk > u64::from(u32::MAX) {
            return None;
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        let r = unsafe { host.device.CreateReservedResource(&desc, state, None, &mut made) };
        let Some(resource) = r.as_ref().ok().and(made) else {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(error = ?r.err(), size, "a reserved buffer could not be made: made whole instead (said once)");
            });
            return None;
        };
        // Said only once a reserved buffer exists, so it never contradicts a
        // whole buffer made for another reason (tier, `LARP_WINE_NO_SPARSE`,
        // `LARP_RT_WHOLE`, a failed creation). `tiled` is also called directly
        // (tests, on a large card), so the RAM bound is checked here again.
        if class == Class::Geometry {
            let (vram, ram) = (host.adapter_memory(), crate::hwinfo::ram_bytes());
            if vram >= GEOMETRY_WHOLE_VRAM && (geometry_tiled_forced() || !geometry_whole_fits(vram, ram)) {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::info!(
                        vram_mb = vram >> 20,
                        ram_mb = ram >> 20,
                        "streamed geometry: buffers tile-mapped, not committed whole \
                         (dedicated VRAM >= 14 GiB but physical RAM < 20 GiB)"
                    );
                });
            }
        }
        let id = {
            let mut r = registry();
            let id = r.next;
            r.next += 1;
            r.buffers.insert(
                id,
                Entry { resource: Free(resource.clone()), chunk, width, class, chunks: BTreeMap::new(), dead: false },
            );
            id
        };
        BUFFERS[class as usize].fetch_add(1, Ordering::Relaxed);
        RESERVED[class as usize].fetch_add(width, Ordering::Relaxed);
        Some(Arc::new(Sparse { id, resource, width, chunk, class }))
    }

    /// The buffer (its width the size asked for, on its chunk).
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        &self.resource
    }

    /// The first of `ranges` (bytes at, length) whose every chunk has memory now (taken or
    /// mapped): a span of it maps nothing new. One look under the lock for all of them.
    pub(crate) fn first_held(&self, ranges: &[(u64, u64)]) -> Option<usize> {
        let r = registry();
        let entry = r.buffers.get(&self.id)?;
        ranges.iter().position(|&(at, len)| {
            span_chunks(self.width, self.chunk, at, len).is_some_and(|(first, last)| (first..=last).all(|c| entry.chunks.contains_key(&c)))
        })
    }

    /// A span of the `len` bytes at `at` (from its start): every chunk they touch counts a user
    /// more, and one with no memory takes a piece of a heap now. `None` (counted, said once)
    /// where a piece cannot be had: nothing is taken. `None` too for bytes past its end (not
    /// reached: its users' ranges lie in it).
    pub(crate) fn span(self: &Arc<Self>, at: u64, len: u64) -> Option<Span> {
        let (first, last) = span_chunks(self.width, self.chunk, at, len)?;
        let host = crate::host::host()?;
        if offlock() & OFFLOCK_ALLOC != 0 {
            let sync = SpanSync { held: &HELD[self.class as usize], refused: &REFUSED[self.class as usize], pending: &PENDING };
            let taken = span_in(&SPARSE, self.id, first, last, self.chunk, &sync, |_| {
                crate::heaps::tiles(&host.device, self.class.heaps(), self.class.pool(), self.chunk)
            });
            if taken.is_none() {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        bytes = self.chunk,
                        "no heap memory for a chunk of a reserved buffer: what would use it is refused (said once, \
                         counted)"
                    );
                });
                return None;
            }
            return Some(Span { sparse: self.clone(), first, last });
        }
        let mut r = registry();
        let Registry { buffers, to_map, .. } = &mut *r;
        let entry = buffers.get_mut(&self.id)?;
        for c in first..=last {
            if let Some(k) = entry.chunks.get_mut(&c) {
                k.users += 1;
                k.idle_at = None;
                continue;
            }
            match crate::heaps::tiles(&host.device, self.class.heaps(), self.class.pool(), self.chunk) {
                Some(tiles) => {
                    entry.chunks.insert(c, Chunk { users: 1, tiles, mapped: false, idle_at: None });
                    to_map.insert((self.id, c));
                    HELD[self.class as usize].fetch_add(self.chunk, Ordering::Relaxed);
                }
                None => {
                    if c > first {
                        release(&mut r, self.id, first, c - 1);
                    }
                    REFUSED[self.class as usize].fetch_add(1, Ordering::Relaxed);
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            bytes = self.chunk,
                            "no heap memory for a chunk of a reserved buffer: what would use it is refused (said once, \
                             counted)"
                        );
                    });
                    return None;
                }
            }
        }
        if !r.to_map.is_empty() {
            PENDING.store(true, Ordering::Release);
        }
        Some(Span { sparse: self.clone(), first, last })
    }
}

/// The counters [`span_in`] moves: the class's bytes with memory and spans refused, and
/// [`PENDING`].
#[derive(Clone, Copy)]
struct SpanSync<'a> {
    held: &'a AtomicU64,
    refused: &'a AtomicU64,
    pending: &'a AtomicBool,
}

/// Chunks `first..=last` of buffer `id` count a user more (`LARP_SPARSE_OFFLOCK` alloc): the
/// pieces of those with no memory are taken (`alloc`) with `mutex` let go, and the chunks counted
/// under it once all have one. A piece taken for a chunk another span gave memory in the
/// meantime, and every piece taken when the span is refused, goes back with `mutex` let go. A
/// failed take is looked at against the registry as it is now before the span is refused: it is
/// tried again only where something moved forward (a duplicate let go, the failed chunk filled
/// by another), at most once a chunk of the span. `None`: refused (counted) or the buffer ended.
fn span_in<T, R>(
    mutex: &Mutex<Registry<T, R>>,
    id: u64,
    first: u32,
    last: u32,
    chunk: u64,
    sync: &SpanSync<'_>,
    mut alloc: impl FnMut(u32) -> Option<T>,
) -> Option<()> {
    enum Step {
        Done,
        Alloc(Vec<u32>),
        Dead,
        Refused,
    }

    let span_len = usize::try_from(last.saturating_sub(first)).unwrap_or(usize::MAX).saturating_add(1);
    let mut allocated: BTreeMap<u32, T> = BTreeMap::new();
    let mut discard: Vec<T> = Vec::new();
    let mut failed_chunk: Option<u32> = None;
    let mut failure_retries = 0usize;

    loop {
        let step = {
            let mut r = mutex.lock().unwrap_or_else(|e| e.into_inner());
            let Registry { buffers, to_map, .. } = &mut *r;
            if let Some(entry) = buffers.get_mut(&id).filter(|e| !e.dead) {
                if !allocated.is_empty() {
                    let raced: Vec<u32> = allocated.keys().copied().filter(|c| entry.chunks.contains_key(c)).collect();
                    for c in raced {
                        if let Some(dup) = allocated.remove(&c) {
                            discard.push(dup);
                        }
                    }
                }
                let missing: Vec<u32> =
                    (first..=last).filter(|c| !entry.chunks.contains_key(c) && !allocated.contains_key(c)).collect();
                if missing.is_empty() {
                    for c in first..=last {
                        if let Some(k) = entry.chunks.get_mut(&c) {
                            k.users += 1;
                            k.idle_at = None;
                        } else {
                            let tiles = allocated.remove(&c).expect("missing checked empty");
                            entry.chunks.insert(c, Chunk { users: 1, tiles, mapped: false, idle_at: None });
                            to_map.insert((id, c));
                            sync.held.fetch_add(chunk, Ordering::Relaxed);
                        }
                    }
                    if !to_map.is_empty() {
                        // Release: pairs with the Acquire load in `send`, publishing `to_map`.
                        sync.pending.store(true, Ordering::Release);
                    }
                    Step::Done
                } else if let Some(c_fail) = failed_chunk.take() {
                    // A take failed: tried again only if something moved forward. Where another
                    // span took the last piece and has not yet come back under `mutex` to publish
                    // it, nothing did, and the span is refused rather than spinning.
                    let progressed = !discard.is_empty() || entry.chunks.contains_key(&c_fail);
                    if progressed && failure_retries < span_len {
                        failure_retries += 1;
                        Step::Alloc(missing)
                    } else {
                        Step::Refused
                    }
                } else {
                    Step::Alloc(missing)
                }
            } else {
                Step::Dead
            }
        };
        // Duplicates go back with `mutex` let go, before a retry or the return.
        discard.clear();
        match step {
            Step::Done => return Some(()),
            Step::Dead => {
                drop(allocated);
                return None;
            }
            Step::Refused => {
                drop(allocated);
                sync.refused.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            Step::Alloc(missing) => {
                for c in missing {
                    match alloc(c) {
                        Some(tiles) => {
                            allocated.insert(c, tiles);
                        }
                        None => {
                            failed_chunk = Some(c);
                            break;
                        }
                    }
                }
            }
        }
    }
}

impl Drop for Sparse {
    /// Its chunks that are not mapped give their pieces back now; those mapped are mapped to
    /// NULL at the next [`send`], and the buffer goes then. (No span of it is left: each holds
    /// it.)
    fn drop(&mut self) {
        let ended = {
            let mut r = registry();
            let Some(entry) = r.buffers.get_mut(&self.id) else { return };
            let before = entry.chunks.len() as u64;
            entry.chunks.retain(|_, k| k.mapped);
            let freed = before - entry.chunks.len() as u64;
            HELD[self.class as usize].fetch_sub(freed * self.chunk, Ordering::Relaxed);
            if entry.chunks.is_empty() {
                RESERVED[self.class as usize].fetch_sub(self.width, Ordering::Relaxed);
                BUFFERS[self.class as usize].fetch_sub(1, Ordering::Relaxed);
                r.buffers.remove(&self.id).map(|e| e.resource.0)
            } else {
                entry.dead = true;
                r.dead.push(self.id);
                PENDING.store(true, Ordering::Release);
                None
            }
        };
        // (a submission running now may have used it)
        if let Some(resource) = ended {
            crate::host::retire(resource);
        }
    }
}

impl Span {
    /// Its chunks: the buffer's id, the first and the last.
    pub(crate) fn chunks(&self) -> (u64, u32, u32) {
        (self.sparse.id, self.first, self.last)
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        if offlock() & OFFLOCK_ALLOC != 0 {
            let held = &HELD[self.sparse.class as usize];
            let freed = release_in(&SPARSE, self.sparse.id, self.first, self.last, crate::host::now_us, held, &PENDING);
            // The pieces of chunks never mapped go back with the lock let go.
            drop(freed);
            return;
        }
        release(&mut registry(), self.sparse.id, self.first, self.last);
    }
}

/// Chunks `first` to `last` of buffer `id` count a user less (under [`SPARSE`]'s lock). One
/// left with none gives its piece back if it is not mapped (nothing on a queue maps it), else
/// stands idle from now.
fn release(r: &mut Registry, id: u64, first: u32, last: u32) {
    let Registry { buffers, to_map, idle, .. } = r;
    let Some(entry) = buffers.get_mut(&id) else { return };
    let now = crate::host::now_us();
    for c in first..=last {
        let Some(k) = entry.chunks.get_mut(&c) else { continue };
        k.users = k.users.saturating_sub(1);
        if k.users > 0 {
            continue;
        }
        if k.mapped {
            k.idle_at = Some(now);
            idle.push_back((now, id, c));
            PENDING.store(true, Ordering::Release);
        } else {
            entry.chunks.remove(&c);
            to_map.remove(&(id, c));
            HELD[entry.class as usize].fetch_sub(entry.chunk, Ordering::Relaxed);
        }
    }
}

/// [`release`] for `LARP_SPARSE_OFFLOCK` alloc: the pieces of chunks never mapped that go back
/// are returned, for the caller to drop with `mutex` let go. The clock is read under `mutex`,
/// and only when a mapped chunk is left with no user, so the idle times stay in order.
fn release_in<T, R>(
    mutex: &Mutex<Registry<T, R>>,
    id: u64,
    first: u32,
    last: u32,
    mut now: impl FnMut() -> u64,
    held: &AtomicU64,
    pending: &AtomicBool,
) -> Vec<T> {
    let mut freed = Vec::new();
    let mut r = mutex.lock().unwrap_or_else(|e| e.into_inner());
    let Registry { buffers, to_map, idle, .. } = &mut *r;
    let Some(entry) = buffers.get_mut(&id) else { return freed };
    let mut stamp = None;
    for c in first..=last {
        let Some(k) = entry.chunks.get_mut(&c) else { continue };
        k.users = k.users.saturating_sub(1);
        if k.users > 0 {
            continue;
        }
        if k.mapped {
            let at = *stamp.get_or_insert_with(&mut now);
            k.idle_at = Some(at);
            idle.push_back((at, id, c));
            // Release: pairs with the Acquire load in `send`, publishing `idle`.
            pending.store(true, Ordering::Release);
        } else if let Some(removed) = entry.chunks.remove(&c) {
            to_map.remove(&(id, c));
            held.fetch_sub(entry.chunk, Ordering::Relaxed);
            freed.push(removed.tiles);
        }
    }
    freed
}

/// What [`coalesce_ops`] tells buffers and heaps apart by.
trait RawKey {
    fn raw_key(&self) -> usize;
}

impl RawKey for ID3D12Resource {
    #[inline]
    fn raw_key(&self) -> usize {
        self.as_raw() as usize
    }
}

impl RawKey for ID3D12Heap {
    #[inline]
    fn raw_key(&self) -> usize {
        self.as_raw() as usize
    }
}

/// A mapping to send: tiles of `resource` from `tile`, `tiles` of them, to a heap's tiles from
/// the second of `heap`, or to NULL.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Op<R = ID3D12Resource, H = ID3D12Heap> {
    resource: R,
    tile: u32,
    tiles: u32,
    heap: Option<(H, u32)>,
}

/// MEM-PRO2 round 8 (`LARP_RAM_TILES_ON_COPY=1`, off by default): chunks of streamed geometry
/// unmapped on the graphics queue whose unmapping the card may not have run yet, by (buffer,
/// chunk), with the value of the unmappings' fence signalled behind them
/// (`Host::tiles_unmapped_signal`). A chunk mapped again on the copy queue goes behind that
/// value only (`Host::tiles_map_on_copy`), so the NULL mapping cannot land after the new one.
static UNMAP_PENDING: Mutex<BTreeMap<(u64, u32), u64>> = Mutex::new(BTreeMap::new());

/// The buffers' queue operations, ahead of the lists of the submission being prepared
/// (`Host::submit`, under the submission lock): every taken chunk mapped; every chunk idle for
/// [`IDLE_US`], and every mapped chunk of a buffer that ended, mapped to NULL, its piece going
/// back once this submission has finished (and an ended buffer with it).
pub(crate) fn send(host: &crate::host::Host) {
    if !PENDING.load(Ordering::Acquire) {
        return;
    }
    let now = crate::host::now_us();
    let tight = crate::compact::chunks() && crate::cardmem::figures().is_some_and(|f| f.used > f.target());
    static PRESSURE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let over = !tight && *PRESSURE.get_or_init(|| larp_core::switch::on_unless_off("LARP_SPARSE_PRESSURE"))
        && crate::cardmem::figures().is_some_and(|f| f.budget != 0 && f.used > f.budget);
    // Keep the existing faster 250 ms path for chunk compaction.
    let idle_for = if over { 500_000 } else { idle_us(tight) };
    let (mut maps, mut unmaps) = (Vec::new(), Vec::new());
    // Whether a chunk of the pieces' buffers is among those mapped (module comment).
    let mut geometry = false;
    // `LARP_RAM_TILES_ON_COPY`: streamed geometry's new mappings go to the copy queue, ahead of the
    // copies that fill them, not to the graphics queue (which the copy queue then waited behind,
    // `Host::copies_behind_tiles`); its unmappings stay on the graphics queue, behind the lists that
    // may still read them, and are fenced for a later mapping of the same chunk.
    let on_copy = crate::vramcut::tiles_on_copy() && !crate::donorsw::copy_on_graphics() && host.tiles_on_copy_ready();
    let (mut copy_maps, mut copy_wait, mut geometry_unmapped) = (Vec::new(), 0u64, Vec::new());
    let pending = if on_copy {
        let done = host.tiles_unmapped_done();
        let mut p = UNMAP_PENDING.lock().unwrap_or_else(|e| e.into_inner());
        p.retain(|_, v| *v > done);
        Some(p)
    } else {
        None
    };
    let mut back: Vec<crate::heaps::Tiles> = Vec::new();
    let mut ended: Vec<ID3D12Resource> = Vec::new();
    {
        let mut r = registry();
        let Registry { buffers, to_map, idle, dead, .. } = &mut *r;
        for (id, c) in std::mem::take(to_map) {
            let Some(e) = buffers.get_mut(&id) else { continue };
            let Some(k) = e.chunks.get_mut(&c) else { continue };
            if k.mapped {
                continue;
            }
            k.mapped = true;
            let tiles = (e.chunk / TILE) as u32;
            let op = Op {
                resource: e.resource.0.clone(),
                tile: c * tiles,
                tiles,
                heap: Some((k.tiles.heap().clone(), (k.tiles.at() / TILE) as u32)),
            };
            if let (Some(p), Class::Geometry) = (pending.as_ref(), e.class) {
                copy_wait = copy_wait.max(p.get(&(id, c)).copied().unwrap_or(0));
                copy_maps.push(op);
                crate::vramcut::TILES.released(e.chunk);
            } else {
                geometry |= e.class == Class::Geometry;
                maps.push(op);
            }
            MAPPED[e.class as usize].fetch_add(1, Ordering::Relaxed);
            MAPS[e.class as usize].fetch_add(1, Ordering::Relaxed);
        }
        let hurry = HURRY.load(Ordering::Relaxed);
        while let Some(&(at, id, c)) = idle.front() {
            if !expired(at, now, idle_for, hurry) {
                break;
            }
            idle.pop_front();
            let Some(e) = buffers.get_mut(&id).filter(|e| !e.dead) else { continue };
            if !e.chunks.get(&c).is_some_and(|k| k.mapped && k.users == 0 && k.idle_at == Some(at)) {
                continue;
            }
            let Some(k) = e.chunks.remove(&c) else { continue };
            let tiles = (e.chunk / TILE) as u32;
            unmaps.push(Op { resource: e.resource.0.clone(), tile: c * tiles, tiles, heap: None });
            if on_copy && e.class == Class::Geometry {
                geometry_unmapped.push((id, c));
            }
            back.push(k.tiles);
            let class = e.class as usize;
            MAPPED[class].fetch_sub(1, Ordering::Relaxed);
            UNMAPS[class].fetch_add(1, Ordering::Relaxed);
            HELD[class].fetch_sub(e.chunk, Ordering::Relaxed);
            if hurry && at + idle_for > now {
                EARLY[0].fetch_add(1, Ordering::Relaxed);
                EARLY[1].fetch_add(e.chunk, Ordering::Relaxed);
            }
        }
        for id in std::mem::take(dead) {
            let Some(e) = buffers.remove(&id) else { continue };
            let (tiles, class) = ((e.chunk / TILE) as u32, e.class as usize);
            for (c, k) in e.chunks {
                unmaps.push(Op { resource: e.resource.0.clone(), tile: c * tiles, tiles, heap: None });
                back.push(k.tiles);
                MAPPED[class].fetch_sub(1, Ordering::Relaxed);
                UNMAPS[class].fetch_add(1, Ordering::Relaxed);
                HELD[class].fetch_sub(e.chunk, Ordering::Relaxed);
            }
            RESERVED[class].fetch_sub(e.width, Ordering::Relaxed);
            BUFFERS[class].fetch_sub(1, Ordering::Relaxed);
            ended.push(e.resource.0);
        }
        PENDING.store(!to_map.is_empty() || !idle.is_empty() || !dead.is_empty(), Ordering::Release);
    }
    if !unmaps.is_empty() {
        host.tiles_send(true, |queue| update(queue, &mut unmaps));
        // A dead buffer's chunks are not mapped again (its id is not used again): only idle ones.
        if let Some(mut p) = pending
            && !geometry_unmapped.is_empty()
        {
            let value = host.tiles_unmapped_signal();
            for key in geometry_unmapped {
                p.insert(key, value);
            }
        }
    }
    if !copy_maps.is_empty() {
        host.tiles_map_on_copy(copy_wait, |queue| update(queue, &mut copy_maps));
    }
    if !maps.is_empty() {
        host.tiles_send(false, |queue| update(queue, &mut maps));
    }
    if geometry {
        host.geometry_tiles_sent();
    }
    // The buffers before their pieces: no buffer left maps a piece given back.
    if !back.is_empty() || !ended.is_empty() {
        crate::host::retire((ended, back));
    }
}

// Moving chunks (the pieces' buffers only). A chunk heap goes back only
// once its last chunk does (`crate::heaps` `TILE_HEAP`), and chunks are let
// go in no order a heap can follow: a 6 GB card held 360-540 MB free in
// its chunk heaps, none empty. A chunk of the pieces' buffers can move,
// as nothing holds its memory but its mapping: its bytes are copied to a
// piece of a fuller heap and the chunk mapped there, on the graphics queue
// behind every copy-queue write and compute flight sent so far, as an
// unmapping goes ([`Host::tiles_send`]): a write sent before the move is in
// the bytes copied, one sent after it lands in the new piece (the copy
// queue goes behind the move's fence, `Host::geometry_tiles_sent`, compute
// submissions behind the send). The copy goes into a scratch reserved
// buffer mapped to the new pieces for it, and unmapped behind it. The old
// piece goes back once the submission has finished. Structures' chunks do
// not move ("mapping a tile into or out of an acceleration structure
// invalidates that tile's contents"); the positions' pool is left as it is.

/// The most chunk bytes moved for one submission: the scratch buffer's size.
const MOVE_MOST: u64 = 16 << 20;
/// Chunks move while the chunk heaps hold at least this much free and a
/// quarter of their bytes is free; out of heaps at most three quarters taken
/// (at half, a run kept 240-290 MB free in some 55 heaps).
const MOVE_SLACK: u64 = 48 << 20;
const MOVE_SPARSE_MILLI: u64 = 750;
/// Submissions between two looks for chunks to move.
const MOVE_EVERY: u64 = 2;
/// Heaps whose chunks find no room in a fuller one a look passes over before it ends. (By chunk, as it
/// was, the dozen chunks of the fullest sparse heaps ended every look.)
const MOVE_MOST_REFUSED: usize = 16;

/// How long the looks rest after one that moved nothing, in microseconds.
const MOVE_REST_US: u64 = 5_000_000;

/// Chunks moved since the start, and their bytes.
static MOVED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the card memory summary: [`MOVED`].
pub(crate) fn moved() -> [u64; 2] {
    [MOVED[0].load(Ordering::Relaxed), MOVED[1].load(Ordering::Relaxed)]
}

/// Whether the chunk heaps (each: free bytes, size) are worth moving chunks
/// in ([`MOVE_SLACK`]), and if so the heaps to empty: their numbers, each
/// with its free bytes.
fn move_from(heaps: &[(usize, u64, u64)], card_over: bool) -> Option<Vec<(usize, u64)>> {
    let (free, size) = heaps.iter().fold((0, 0), |(f, s), &(_, free, size)| (f + free, s + size));
    if free < MOVE_SLACK || (!card_over && free * 4 < size) {
        return None;
    }
    let from: Vec<(usize, u64)> = heaps
        .iter()
        .filter(|&&(_, free, size)| free < size && (size - free) * 1000 <= size * MOVE_SPARSE_MILLI)
        .map(|&(i, free, _)| (i, free))
        .collect();
    (!from.is_empty()).then_some(from)
}

/// The scratch buffer moves copy through: reserved, [`MOVE_MOST`] bytes,
/// made once (`None` where it cannot be).
struct Scratch(Option<ID3D12Resource>);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Scratch {}
// SAFETY: as above.
unsafe impl Sync for Scratch {}

fn scratch() -> Option<ID3D12Resource> {
    static SCRATCH: std::sync::OnceLock<Scratch> = std::sync::OnceLock::new();
    SCRATCH
        .get_or_init(|| {
            let made = (|| {
                let host = crate::host::host()?;
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: MOVE_MOST,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                let mut made: Option<ID3D12Resource> = None;
                // SAFETY: plain creation of a buffer.
                unsafe { host.device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made) }.ok()?;
                made
            })();
            Scratch(made)
        })
        .0
        .clone()
}

/// Chunks to move for one submission ([`moves`]): each chunk's buffer, first
/// tile and tiles, and the heap and its first tile it goes to; the pieces
/// they leave (to go back once the submission has finished); the scratch
/// buffer.
pub(crate) struct Moves {
    moves: Vec<Op>,
    pub(crate) old: Vec<crate::heaps::Tiles>,
    scratch: ID3D12Resource,
}

/// For the tests' control: the moves' copies are not sent.
#[cfg(test)]
pub(crate) static LEAVE_OUT_COPIES: AtomicBool = AtomicBool::new(false);

impl Moves {
    /// The copies into the scratch buffer, recorded on `list`: each chunk
    /// in turn from the scratch's start.
    ///
    /// # Safety
    /// `list` is open; the buffers are live.
    pub(crate) unsafe fn record(&self, list: &ID3D12GraphicsCommandList) {
        let mut at = 0;
        for m in &self.moves {
            let bytes = u64::from(m.tiles) * TILE;
            // SAFETY: the caller's; both ranges lie in their buffers.
            unsafe { list.CopyBufferRegion(&self.scratch, at, &m.resource, u64::from(m.tile) * TILE, bytes) };
            at += bytes;
        }
        // The scratch's tiles are read next through another buffer (the chunks mapped to them,
        // [`Moves::send`]): what is written by one mapping is seen by another of the same tiles
        // only behind an aliasing barrier.
        let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING, ..Default::default() };
        // SAFETY: the caller's open list; both resources null: any.
        unsafe { list.ResourceBarrier(&[barrier]) };
    }

    /// On `queue`, in order: the scratch mapped to the new pieces, `list`
    /// (the copies, [`Moves::record`]), the chunks mapped to the new
    /// pieces, the scratch mapped to NULL.
    pub(crate) fn send(&self, queue: &ID3D12CommandQueue, list: &ID3D12CommandList) {
        let mut scratch_maps = Vec::with_capacity(self.moves.len());
        let mut at = 0;
        for m in &self.moves {
            scratch_maps.push(Op { resource: self.scratch.clone(), tile: at, tiles: m.tiles, heap: m.heap.clone() });
            at += m.tiles;
        }
        update(queue, &mut scratch_maps);
        #[cfg(test)]
        let left_out = LEAVE_OUT_COPIES.load(Ordering::Relaxed);
        #[cfg(not(test))]
        let left_out = false;
        if !left_out {
            // SAFETY: a closed list of ours.
            unsafe { queue.ExecuteCommandLists(&[Some(list.clone())]) };
        }
        let mut chunks: Vec<Op> = self.moves.iter().map(|m| Op { resource: m.resource.clone(), tile: m.tile, tiles: m.tiles, heap: m.heap.clone() }).collect();
        update(queue, &mut chunks);
        update(queue, &mut vec![Op { resource: self.scratch.clone(), tile: 0, tiles: at, heap: None }]);
    }
}

/// Chunks of the pieces' buffers to move out of the emptiest chunk heaps
/// into fuller ones (comment above), [`MOVE_MOST`] bytes at most, each
/// already counted as lying where it goes; `None` with nothing to move.
/// Under the submission lock, after [`send`], every [`MOVE_EVERY`]
/// submissions.
pub(crate) fn moves() -> Option<Moves> {
    if !crate::compact::chunks() {
        return None;
    }
    static LOOKS: AtomicU64 = AtomicU64::new(0);
    if !LOOKS.fetch_add(1, Ordering::Relaxed).is_multiple_of(MOVE_EVERY) {
        return None;
    }
    // Near the card's target the quarter is not waited for (as the texture
    // heaps' compaction, `crate::texheap::compaction_wanted`): 32 heaps held
    // 97 MB free (19%) with the card at its target and no chunk moving.
    let card_over = crate::cardmem::last_figures().is_some_and(|f| f.used + f.reserve() / 2 > f.target());
    // A look goes through every chunk under the buffers' lock: after one that moved nothing the looks
    // rest, as the textures' do (`crate::mips` `COMPACT_IDLE`).
    static RESUME_US: AtomicU64 = AtomicU64::new(0);
    if crate::host::now_us() < RESUME_US.load(Ordering::Relaxed) {
        return None;
    }
    let started = std::time::Instant::now();
    let from = move_from(&crate::heaps::tile_heaps(), card_over);
    let picked = from.and_then(pick);
    crate::compact::CHUNKS.looked(started, picked.is_some());
    if matches!(picked, Some(None)) {
        RESUME_US.store(crate::host::now_us() + MOVE_REST_US, Ordering::Relaxed);
    }
    picked.flatten()
}

/// The part of [`moves`] past the cheap tests, with the heaps to empty: `Some(None)` where no chunk
/// of theirs finds a place.
fn pick(from: Vec<(usize, u64)>) -> Option<Option<Moves>> {
    let scratch = scratch()?;
    let mut r = registry();
    let (mut moves, mut old, mut bytes) = (Vec::new(), Vec::new(), 0);
    let mut refused: Vec<usize> = Vec::new();
    'buffers: for e in r.buffers.values_mut().filter(|e| e.class == Class::Geometry && !e.dead) {
        let tiles = (e.chunk / TILE) as u32;
        for (&c, k) in &mut e.chunks {
            if bytes + e.chunk > MOVE_MOST {
                break 'buffers;
            }
            // Mapped and held: a chunk waiting for its mapping is mapped
            // where it is, an idle one goes by itself.
            if !k.mapped || k.users == 0 {
                continue;
            }
            let number = k.tiles.number();
            let Some(&(_, free)) = from.iter().find(|&&(i, _)| i == number) else { continue };
            // (Every chunk of these heaps is of one size: what one was refused the next is too.)
            if refused.contains(&number) {
                continue;
            }
            // No fuller heap with room for this chunk: others (of another
            // size, out of an emptier heap) may still have one. Ending the
            // look here had the same first chunk end every look, the moves
            // stopped with 311 MB free in 48 chunk heaps.
            let Some(new) = crate::heaps::tiles_fuller(e.class.pool(), e.chunk, (number, free)) else {
                refused.push(number);
                if refused.len() >= MOVE_MOST_REFUSED {
                    break 'buffers;
                }
                continue;
            };
            moves.push(Op {
                resource: e.resource.0.clone(),
                tile: c * tiles,
                tiles,
                heap: Some((new.heap().clone(), (new.at() / TILE) as u32)),
            });
            old.push(std::mem::replace(&mut k.tiles, new));
            bytes += e.chunk;
        }
    }
    drop(r);
    if moves.is_empty() {
        return Some(None);
    }
    MOVED[0].fetch_add(moves.len() as u64, Ordering::Relaxed);
    MOVED[1].fetch_add(bytes, Ordering::Relaxed);
    Some(Some(Moves { moves, old, scratch }))
}

/// A call's buffer and heap (`None`: to NULL).
#[inline]
fn op_group_key<R: RawKey, H: RawKey>(o: &Op<R, H>) -> (usize, Option<usize>) {
    (o.resource.raw_key(), o.heap.as_ref().map(|h| h.0.raw_key()))
}

/// Whether `next` maps the tiles right after `prev`'s, of the same buffer, to the heap tiles right
/// after `prev`'s of the same heap (or both to NULL), with no count past `u32`.
fn can_coalesce<R: RawKey, H: RawKey>(prev: &Op<R, H>, next: &Op<R, H>) -> bool {
    if prev.resource.raw_key() != next.resource.raw_key() {
        return false;
    }
    if prev.tile.checked_add(prev.tiles) != Some(next.tile) {
        return false;
    }
    if prev.tiles.checked_add(next.tiles).is_none() {
        return false;
    }
    match (&prev.heap, &next.heap) {
        (None, None) => true,
        (Some((ph, p_off)), Some((nh, n_off))) => ph.raw_key() == nh.raw_key() && p_off.checked_add(prev.tiles) == Some(*n_off),
        _ => false,
    }
}

/// `ops` sorted by buffer, heap and tile, the following ranges of one buffer and heap (or NULL)
/// merged (`LARP_SPARSE_OFFLOCK` coalesce).
fn coalesce_ops<R: RawKey, H: RawKey>(ops: &mut Vec<Op<R, H>>) {
    if ops.is_empty() {
        return;
    }
    ops.sort_by_key(|o| (o.resource.raw_key(), o.heap.as_ref().map(|h| h.0.raw_key()), o.tile));
    let mut write = 0;
    for read in 1..ops.len() {
        if can_coalesce(&ops[write], &ops[read]) {
            ops[write].tiles += ops[read].tiles;
        } else {
            write += 1;
            if write != read {
                ops.swap(write, read);
            }
        }
    }
    ops.truncate(write + 1);
}

/// `ops` on `queue`: one `UpdateTileMappings` a buffer and heap (to NULL: a buffer); with
/// `LARP_SPARSE_OFFLOCK` coalesce a call's following ranges merged ([`coalesce_ops`]). Off, the
/// order is the old one: by buffer and heap, as given within each (a stable sort; `None` sorts
/// where the old key's 0 did, below every heap).
fn update(queue: &ID3D12CommandQueue, ops: &mut Vec<Op>) {
    let before = ops.len() as u64;
    if offlock() & OFFLOCK_COALESCE != 0 {
        coalesce_ops(ops);
    } else {
        ops.sort_by_key(op_group_key);
    }
    let began = std::time::Instant::now();
    let mut calls = 0u64;
    for group in ops.chunk_by(|a, b| op_group_key(a) == op_group_key(b)) {
        calls += 1;
        let coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> =
            group.iter().map(|o| D3D12_TILED_RESOURCE_COORDINATE { X: o.tile, Y: 0, Z: 0, Subresource: 0 }).collect();
        let sizes: Vec<D3D12_TILE_REGION_SIZE> =
            group.iter().map(|o| D3D12_TILE_REGION_SIZE { NumTiles: o.tiles, UseBox: false.into(), ..Default::default() }).collect();
        let flags: Vec<D3D12_TILE_RANGE_FLAGS> = group
            .iter()
            .map(|o| if o.heap.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL })
            .collect();
        let offsets: Vec<u32> = group.iter().map(|o| o.heap.as_ref().map_or(0, |h| h.1)).collect();
        let counts: Vec<u32> = group.iter().map(|o| o.tiles).collect();
        let n = group.len() as u32;
        let mut slow = crate::slowcalls::within("UpdateTileMappings");
        // SAFETY: our queue, a live reserved buffer and heap; arrays of `n` each; the regions lie
        // in the buffer and the heap ranges in the heap (pieces of it).
        unsafe {
            queue.UpdateTileMappings(
                &group[0].resource,
                n,
                Some(coords.as_ptr()),
                Some(sizes.as_ptr()),
                group[0].heap.as_ref().map(|h| &h.0),
                n,
                Some(flags.as_ptr()),
                Some(offsets.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        slow.ended(|| {
            let tiles = counts.iter().map(|&c| u64::from(c)).sum::<u64>();
            let unmapped = group.iter().filter(|o| o.heap.is_none()).count();
            format!("{n} ranges, {tiles} tiles, {unmapped} ranges unmapped")
        });
    }
    crate::hitchline::waited_n(crate::hitchline::Wait::Tiles, began.elapsed().as_micros() as u64, calls);
    TILE_CALLS[0].fetch_add(calls, Ordering::Relaxed);
    TILE_CALLS[1].fetch_add(before, Ordering::Relaxed);
    TILE_CALLS[2].fetch_add(ops.len() as u64, Ordering::Relaxed);
}

/// A class's counts for the ray-tracing report.
#[cfg(feature = "diagnostics")]
pub(crate) struct Counts {
    /// The device's tiled resources tier (0: none, or not asked yet).
    pub(crate) tier: i32,
    /// Reserved buffers alive, their bytes, bytes with memory (chunks taken or mapped), chunks
    /// mapped.
    pub(crate) buffers: u64,
    pub(crate) reserved: u64,
    pub(crate) held: u64,
    pub(crate) mapped: u64,
    /// Since the start: buffers made whole in place of reserved ones, spans refused for want
    /// of heap memory.
    pub(crate) whole: u64,
    pub(crate) refused: u64,
    /// Since the last report: chunks mapped, unmapped.
    pub(crate) maps: u64,
    pub(crate) unmaps: u64,
}

/// [`Counts`] of `class` (the report takes those since the last).
#[cfg(feature = "diagnostics")]
pub(crate) fn counts(class: Class) -> Counts {
    let i = class as usize;
    let get = |a: &[AtomicU64; CLASSES]| a[i].load(Ordering::Relaxed);
    Counts {
        tier: TIER.load(Ordering::Relaxed).max(0),
        buffers: get(&BUFFERS),
        reserved: get(&RESERVED),
        held: get(&HELD),
        mapped: get(&MAPPED),
        whole: get(&WHOLE),
        refused: get(&REFUSED),
        maps: MAPS[i].swap(0, Ordering::Relaxed),
        unmaps: UNMAPS[i].swap(0, Ordering::Relaxed),
    }
}

#[cfg(test)]
mod span_tests {
    use super::{IDLE_US, expired, geometry_tiled_of, geometry_whole_fits, round_up_to_chunk, span_chunks};

    #[test]
    fn an_idle_chunk_goes_at_once_only_while_paging_hurries_it() {
        // Off: a chunk idle for less than IDLE_US stays mapped (F: the hurry
        // must not leak into the default), one idle that long goes.
        assert!(!expired(1_000, 1_000 + IDLE_US - 1, IDLE_US, false));
        assert!(expired(1_000, 1_000 + IDLE_US, IDLE_US, false));
        // On: the chunk that went idle this microsecond goes too.
        assert!(expired(1_000, 1_000, IDLE_US, true));
    }

    /// Ample system RAM, so only the VRAM side decides.
    const RAM_32GB: u64 = 32 << 30;

    #[test]
    fn geometry_whole_threshold_includes_16gb_cards_with_os_reserve_and_excludes_12gb() {
        // Unknown (0), 8 GB, and 12 GB cards stay sparse/tiled.
        assert!(!geometry_whole_fits(0, RAM_32GB));
        assert!(!geometry_whole_fits(8 << 30, RAM_32GB));
        assert!(!geometry_whole_fits(12 << 30, RAM_32GB));
        assert!(!geometry_whole_fits((14 << 30) - 1, RAM_32GB));
        // 14 GiB boundary and 16 GB cards with slightly < 16,384 MiB reported VRAM.
        assert!(geometry_whole_fits(14 << 30, RAM_32GB));
        assert!(geometry_whole_fits(16_064 << 20, RAM_32GB));
        assert!(geometry_whole_fits(16_338 << 20, RAM_32GB));
        assert!(geometry_whole_fits(24 << 30, RAM_32GB));
    }

    #[test]
    fn geometry_whole_needs_20gib_ram_so_16gb_systems_stay_tiled() {
        // A whole DEFAULT buffer is charged to Windows commit in full, so a
        // 16 GB system keeps tile-mapped buffers whatever its card has.
        for vram in [16_338u64 << 20, 24 << 30] {
            // Unknown (0), 16 GB as installed, 16 GB as Windows reports it, and the boundary.
            assert!(!geometry_whole_fits(vram, 0), "vram {vram}: unknown RAM");
            assert!(
                !geometry_whole_fits(vram, 15_900 << 20),
                "vram {vram}: 16 GB reported"
            );
            assert!(!geometry_whole_fits(vram, 16 << 30), "vram {vram}: 16 GiB");
            assert!(
                !geometry_whole_fits(vram, (20 << 30) - 1),
                "vram {vram}: 20 GiB - 1"
            );
            // The boundary, 24 GB as Windows reports it, and 32 GB.
            assert!(geometry_whole_fits(vram, 20 << 30), "vram {vram}: 20 GiB");
            assert!(
                geometry_whole_fits(vram, 23_800 << 20),
                "vram {vram}: 24 GB reported"
            );
            assert!(geometry_whole_fits(vram, 32 << 30), "vram {vram}: 32 GiB");
        }
        // The failing configuration: a 16 GB card in a 16 GB PC stays tiled;
        // the same card with 24 or 32 GB of RAM commits whole.
        assert!(!geometry_whole_fits(16_338 << 20, 15_900 << 20));
        assert!(!geometry_whole_fits(16_338 << 20, 16 << 30));
        assert!(geometry_whole_fits(16_338 << 20, 24 << 30));
        assert!(geometry_whole_fits(16_338 << 20, 32 << 30));
        // Ample RAM does not lift a 12 GB card (control for the VRAM side).
        assert!(!geometry_whole_fits(12 << 30, 32 << 30));
    }

    #[test]
    fn geometry_tiled_switch_is_off_unless_set() {
        assert!(!geometry_tiled_of(None));
        assert!(!geometry_tiled_of(Some("0")));
        assert!(!geometry_tiled_of(Some("")));
        assert!(geometry_tiled_of(Some("1")));
        assert!(geometry_tiled_of(Some(" on ")));
    }

    #[test]
    fn rounds_nonempty_width_without_overflow() {
        assert_eq!(round_up_to_chunk(0, 4), Some(4));
        assert_eq!(round_up_to_chunk(4, 4), Some(4));
        assert_eq!(round_up_to_chunk(5, 4), Some(8));
        assert_eq!(round_up_to_chunk(u64::MAX, 4), None);
        assert_eq!(round_up_to_chunk(1, 0), None);
    }

    #[test]
    fn span_uses_one_byte_for_zero_length_and_clamps_to_width() {
        assert_eq!(span_chunks(16, 4, 3, 0), Some((0, 0)));
        assert_eq!(span_chunks(16, 4, 3, 2), Some((0, 1)));
        assert_eq!(span_chunks(16, 4, 12, 100), Some((3, 3)));
        assert_eq!(span_chunks(16, 4, 16, 1), None);
    }

    #[test]
    fn chunks_move_only_out_of_emptier_heaps_while_the_chunk_heaps_hold_much_free() {
        use super::move_from;
        const M: u64 = 1 << 20;
        // Too little free in all: nothing moves.
        assert_eq!(move_from(&[(0, 8 * M, 16 * M), (1, 2 * M, 16 * M)], false), None);
        // Enough free: the heaps at most half taken, not an empty one.
        let heaps = [(0, 14 * M, 16 * M), (1, 2 * M, 16 * M), (2, 16 * M, 16 * M), (3, 8 * M, 16 * M), (4, 12 * M, 16 * M)];
        assert_eq!(move_from(&heaps, false), Some(vec![(0, 14 * M), (3, 8 * M), (4, 12 * M)]));
        // A quarter free at least, whatever the bytes.
        let full: Vec<_> = (0..40).map(|i| (i, M, 16 * M)).chain([(40, 12 * M, 16 * M)]).collect();
        assert_eq!(move_from(&full, false), None);
        // Near the card's target the slack alone decides: 32 heaps, 97 MB free.
        let near: Vec<_> = (0..32).map(|i| (i, if i < 8 { 9 * M } else { M + M / 32 }, 16 * M)).collect();
        assert_eq!(move_from(&near, false), None);
        assert_eq!(move_from(&near, true).map(|from| from.len()), Some(8));
    }

    #[test]
    fn empty_chunks_go_sooner_while_the_card_is_past_its_target() {
        use super::{IDLE_TIGHT_US, IDLE_US, idle_us};
        assert_eq!(idle_us(false), IDLE_US);
        assert_eq!(idle_us(true), IDLE_TIGHT_US);
        assert!(IDLE_TIGHT_US < IDLE_US && IDLE_TIGHT_US >= 100_000);
    }

    #[test]
    fn overflowing_span_end_saturates_at_buffer_end() {
        assert_eq!(span_chunks(16, 4, 15, u64::MAX), Some((3, 3)));
        assert_eq!(span_chunks(16, 4, 8, u64::MAX), Some((2, 3)));
    }

    #[test]
    fn sparse_offlock_switch_is_off_unless_set_and_names_its_parts() {
        use super::{OFFLOCK_ALLOC, OFFLOCK_COALESCE, offlock_of};
        // Unset: both (the default since 21 Dec).
        assert_eq!(offlock_of(None), OFFLOCK_ALLOC | OFFLOCK_COALESCE);
        // Off: 0, empty, a word not known.
        for v in [Some("0"), Some(""), Some("off"), Some("yes")] {
            assert_eq!(offlock_of(v), 0, "{v:?}");
        }
        for v in ["1", "on", "all", " 1 "] {
            assert_eq!(offlock_of(Some(v)), OFFLOCK_ALLOC | OFFLOCK_COALESCE, "{v}");
        }
        assert_eq!(offlock_of(Some("alloc")), OFFLOCK_ALLOC);
        assert_eq!(offlock_of(Some("coalesce")), OFFLOCK_COALESCE);
    }
}

#[cfg(test)]
mod sparse_ops_tests {
    use std::collections::{BTreeMap, BTreeSet, VecDeque};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use super::{Chunk, Class, Entry, Op, RawKey, Registry, SpanSync, coalesce_ops, op_group_key, release_in, span_in};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct TestKey(usize);

    impl RawKey for TestKey {
        fn raw_key(&self) -> usize {
            self.0
        }
    }

    struct TestTiles {
        id: u64,
        registry: Arc<Mutex<Registry<TestTiles, ()>>>,
        dropped: Arc<AtomicUsize>,
        dropped_off_lock: Arc<AtomicBool>,
        budget: Option<Arc<AtomicUsize>>,
    }

    impl Drop for TestTiles {
        fn drop(&mut self) {
            if self.registry.try_lock().is_err() {
                self.dropped_off_lock.store(false, Ordering::SeqCst);
            }
            if let Some(budget) = &self.budget {
                budget.fetch_add(1, Ordering::Release);
            }
            self.dropped.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn make_tile(
        id: u64,
        registry: &Arc<Mutex<Registry<TestTiles, ()>>>,
        dropped: &Arc<AtomicUsize>,
        dropped_off_lock: &Arc<AtomicBool>,
        budget: Option<Arc<AtomicUsize>>,
    ) -> TestTiles {
        TestTiles {
            id,
            registry: Arc::clone(registry),
            dropped: Arc::clone(dropped),
            dropped_off_lock: Arc::clone(dropped_off_lock),
            budget,
        }
    }

    fn make_registry() -> Arc<Mutex<Registry<TestTiles, ()>>> {
        let mut reg = Registry {
            buffers: BTreeMap::new(),
            next: 1,
            to_map: BTreeSet::new(),
            idle: VecDeque::new(),
            dead: Vec::new(),
        };
        reg.buffers.insert(
            0,
            Entry {
                resource: (),
                chunk: 65536,
                width: 65536 * 8,
                class: Class::Positions,
                chunks: BTreeMap::new(),
                dead: false,
            },
        );
        Arc::new(Mutex::new(reg))
    }

    fn try_take_budget(budget: &AtomicUsize) -> bool {
        budget
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
            .is_ok()
    }

    fn alloc_budget_tile(
        id: u64,
        reg: &Arc<Mutex<Registry<TestTiles, ()>>>,
        budget: &Arc<AtomicUsize>,
        dropped: &Arc<AtomicUsize>,
        dropped_off_lock: &Arc<AtomicBool>,
    ) -> Option<TestTiles> {
        if !try_take_budget(budget) {
            return None;
        }
        Some(make_tile(
            id,
            reg,
            dropped,
            dropped_off_lock,
            Some(Arc::clone(budget)),
        ))
    }

    #[test]
    fn coalesce_ops_merges_contiguous_heap_runs_and_splits_non_contiguous_heap_offsets() {
        let mut ops = vec![
            // Resource 1, Heap 10: tiles 12..16 at heap 100..104 (non-contiguous heap offset vs 10..18)
            Op { resource: TestKey(1), tile: 12, tiles: 4, heap: Some((TestKey(10), 100)) },
            // Resource 2, Heap 10: 4..8 at heap 24..28 and 0..4 at heap 20..24 (arriving reversed)
            Op { resource: TestKey(2), tile: 4, tiles: 4, heap: Some((TestKey(10), 24)) },
            Op { resource: TestKey(2), tile: 0, tiles: 4, heap: Some((TestKey(10), 20)) },
            // Resource 1, Heap 0 (must not collide with None!): 0..4
            Op { resource: TestKey(1), tile: 0, tiles: 4, heap: Some((TestKey(0), 50)) },
            // Resource 1, Heap 10: 8..12 at heap 14..18 and 4..8 at heap 10..14 -> merges to 4..12 at heap 10
            Op { resource: TestKey(1), tile: 8, tiles: 4, heap: Some((TestKey(10), 14)) },
            Op { resource: TestKey(1), tile: 4, tiles: 4, heap: Some((TestKey(10), 10)) },
            // Resource 1, Heap 20: 16..20 at heap 0..4
            Op { resource: TestKey(1), tile: 16, tiles: 4, heap: Some((TestKey(20), 0)) },
        ];
        coalesce_ops(&mut ops);
        let groups: Vec<Vec<(usize, Option<usize>, u32, u32, Option<u32>)>> = ops
            .chunk_by(|a, b| op_group_key(a) == op_group_key(b))
            .map(|g| {
                g.iter()
                    .map(|o| (o.resource.0, o.heap.map(|h| h.0.0), o.tile, o.tiles, o.heap.map(|h| h.1)))
                    .collect()
            })
            .collect();
        assert_eq!(
            groups,
            vec![
                vec![(1, Some(0), 0, 4, Some(50))],
                vec![
                    (1, Some(10), 4, 8, Some(10)),
                    (1, Some(10), 12, 4, Some(100)),
                ],
                vec![(1, Some(20), 16, 4, Some(0))],
                vec![(2, Some(10), 0, 8, Some(20))],
            ]
        );
    }

    #[test]
    fn coalesce_ops_merges_contiguous_null_unmaps_across_out_of_order_chunks() {
        type NullOp = Op<TestKey, TestKey>;
        let mut ops = vec![
            NullOp { resource: TestKey(1), tile: 8, tiles: 4, heap: None },
            NullOp { resource: TestKey(2), tile: 4, tiles: 4, heap: None },
            NullOp { resource: TestKey(1), tile: 0, tiles: 4, heap: None },
            NullOp { resource: TestKey(1), tile: 16, tiles: 4, heap: None },
            NullOp { resource: TestKey(1), tile: 4, tiles: 4, heap: None },
            NullOp { resource: TestKey(2), tile: 0, tiles: 4, heap: None },
        ];
        coalesce_ops(&mut ops);
        assert_eq!(
            ops,
            vec![
                NullOp { resource: TestKey(1), tile: 0, tiles: 12, heap: None },
                NullOp { resource: TestKey(1), tile: 16, tiles: 4, heap: None },
                NullOp { resource: TestKey(2), tile: 0, tiles: 8, heap: None },
            ]
        );
    }

    #[test]
    fn coalesce_ops_respects_u32_tile_overflow_guard() {
        type NullOp = Op<TestKey, TestKey>;
        let mut ops = vec![
            NullOp { resource: TestKey(1), tile: 0, tiles: u32::MAX - 2, heap: None },
            NullOp { resource: TestKey(1), tile: u32::MAX - 2, tiles: 4, heap: None },
        ];
        coalesce_ops(&mut ops);
        assert_eq!(ops.len(), 2);
    }

    #[test]
    fn span_in_allocates_and_drops_duplicates_off_lock_on_concurrent_race() {
        let reg = make_registry();
        let held = AtomicU64::new(0);
        let refused = AtomicU64::new(0);
        let pending = AtomicBool::new(false);
        let sync = SpanSync { held: &held, refused: &refused, pending: &pending };

        let dropped = Arc::new(AtomicUsize::new(0));
        let dropped_off_lock = Arc::new(AtomicBool::new(true));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (raced_tx, raced_rx) = std::sync::mpsc::channel();
        let wait = Duration::from_secs(5);

        let (final_held, final_refused, final_pending) = std::thread::scope(|s| {
            let reg_a = Arc::clone(&reg);
            let dropped_a = Arc::clone(&dropped);
            let off_lock_a = Arc::clone(&dropped_off_lock);
            let t_a = s.spawn(move || {
                let mut next_id = 100u64;
                let res = span_in(&reg_a, 0, 0, 2, 65536, &sync, |c| {
                    // Mutex MUST NOT be held while allocating tiles.
                    assert!(reg_a.try_lock().is_ok(), "registry mutex held during alloc({c})");
                    if c == 0 {
                        entered_tx.send(()).expect("signal main");
                        assert_eq!(raced_rx.recv_timeout(wait), Ok(()));
                    }
                    next_id += 1;
                    Some(make_tile(next_id, &reg_a, &dropped_a, &off_lock_a, None))
                });
                assert_eq!(res, Some(()));
                (
                    sync.held.load(Ordering::Relaxed),
                    sync.refused.load(Ordering::Relaxed),
                    sync.pending.load(Ordering::Acquire),
                )
            });

            assert_eq!(entered_rx.recv_timeout(wait), Ok(()));
            // While thread A is off-lock allocating, thread B inserts chunk 1 cleanly.
            {
                let mut g = reg.lock().unwrap();
                let entry = g.buffers.get_mut(&0).unwrap();
                entry.chunks.insert(
                    1,
                    Chunk {
                        users: 1,
                        tiles: make_tile(777, &reg, &dropped, &dropped_off_lock, None),
                        mapped: false,
                        idle_at: None,
                    },
                );
                g.to_map.insert((0, 1));
            }
            held.fetch_add(65536, Ordering::Relaxed);
            raced_tx.send(()).expect("resume thread A");
            t_a.join().expect("thread A finished")
        });

        assert_eq!(final_held, 3 * 65536);
        assert_eq!(final_refused, 0);
        assert!(final_pending);
        assert_eq!(dropped.load(Ordering::SeqCst), 1, "raced duplicate tile dropped once");
        assert!(dropped_off_lock.load(Ordering::SeqCst), "duplicate tile dropped off-lock");

        let g = reg.lock().unwrap();
        let entry = &g.buffers[&0];
        assert_eq!(entry.chunks[&0].users, 1);
        assert_eq!(entry.chunks[&1].users, 2);
        assert_eq!(entry.chunks[&1].tiles.id, 777);
        assert_eq!(entry.chunks[&2].users, 1);
        assert_eq!(g.to_map.len(), 3);
    }

    #[test]
    fn span_in_retries_when_present_chunk_is_idle_unmapped_off_lock() {
        let reg = make_registry();
        let held = AtomicU64::new(65536);
        let refused = AtomicU64::new(0);
        let pending = AtomicBool::new(false);
        let sync = SpanSync { held: &held, refused: &refused, pending: &pending };
        let dropped = Arc::new(AtomicUsize::new(0));
        let dropped_off_lock = Arc::new(AtomicBool::new(true));

        // Seed chunk 0 as mapped and idle (users = 0).
        {
            let mut g = reg.lock().unwrap();
            let entry = g.buffers.get_mut(&0).unwrap();
            entry.chunks.insert(
                0,
                Chunk {
                    users: 0,
                    tiles: make_tile(50, &reg, &dropped, &dropped_off_lock, None),
                    mapped: true,
                    idle_at: Some(123),
                },
            );
        }

        let mut alloc_calls = Vec::new();
        let mut next_id = 200u64;
        let res = span_in(&reg, 0, 0, 1, 65536, &sync, |c| {
            assert!(reg.try_lock().is_ok());
            alloc_calls.push(c);
            if c == 1 {
                // Simulate `send()` idle-unmapping chunk 0 while we are off-lock.
                let removed = {
                    let mut g = reg.lock().unwrap();
                    g.buffers.get_mut(&0).unwrap().chunks.remove(&0).unwrap()
                };
                held.fetch_sub(65536, Ordering::Relaxed);
                drop(removed);
            }
            next_id += 1;
            Some(make_tile(next_id, &reg, &dropped, &dropped_off_lock, None))
        });
        assert_eq!(res, Some(()));
        // First pass allocated missing chunk 1; retry pass allocated unmapped chunk 0.
        assert_eq!(alloc_calls, vec![1, 0]);
        assert_eq!(held.load(Ordering::Relaxed), 2 * 65536);
        assert_eq!(refused.load(Ordering::Relaxed), 0);
        assert!(pending.load(Ordering::Acquire));

        let g = reg.lock().unwrap();
        let entry = &g.buffers[&0];
        assert_eq!(entry.chunks[&0].users, 1);
        assert_eq!(entry.chunks[&1].users, 1);
        assert!(g.to_map.contains(&(0, 0)));
        assert!(g.to_map.contains(&(0, 1)));
    }

    #[test]
    fn span_in_rolls_back_cleanly_on_alloc_failure_without_leaking_users_or_holding_lock() {
        let reg = make_registry();
        let held = AtomicU64::new(2 * 65536);
        let refused = AtomicU64::new(0);
        let pending = AtomicBool::new(false);
        let sync = SpanSync { held: &held, refused: &refused, pending: &pending };
        let dropped = Arc::new(AtomicUsize::new(0));
        let dropped_off_lock = Arc::new(AtomicBool::new(true));

        {
            let mut g = reg.lock().unwrap();
            let entry = g.buffers.get_mut(&0).unwrap();
            entry.chunks.insert(
                0,
                Chunk {
                    users: 1,
                    tiles: make_tile(1, &reg, &dropped, &dropped_off_lock, None),
                    mapped: true,
                    idle_at: None,
                },
            );
            entry.chunks.insert(
                1,
                Chunk {
                    users: 0,
                    tiles: make_tile(2, &reg, &dropped, &dropped_off_lock, None),
                    mapped: true,
                    idle_at: Some(555),
                },
            );
        }

        // Chunks 2 and 3 are missing; chunk 2 succeeds and chunk 3 fails (OOM).
        let res = span_in(&reg, 0, 0, 3, 65536, &sync, |c| {
            assert!(reg.try_lock().is_ok());
            if c == 2 {
                Some(make_tile(3, &reg, &dropped, &dropped_off_lock, None))
            } else {
                None
            }
        });
        assert_eq!(res, None);
        assert_eq!(refused.load(Ordering::Relaxed), 1);
        assert_eq!(held.load(Ordering::Relaxed), 2 * 65536);
        assert!(!pending.load(Ordering::Acquire));
        assert_eq!(dropped.load(Ordering::SeqCst), 1, "chunk 2 rolled back off-lock");
        assert!(dropped_off_lock.load(Ordering::SeqCst));

        // Existing chunks 0 and 1 retain exact users and idle_at counts (no leaked users).
        let freed = release_in(&reg, 0, 0, 0, || 999, &held, &pending);
        assert!(freed.is_empty());
        let g = reg.lock().unwrap();
        let entry = &g.buffers[&0];
        assert_eq!(entry.chunks[&0].users, 0);
        assert_eq!(entry.chunks[&1].users, 0);
        assert_eq!(entry.chunks[&1].idle_at, Some(555));
        assert!(!entry.chunks.contains_key(&2));
        assert!(g.to_map.is_empty());
    }

    #[test]
    fn release_in_samples_clock_lazily_under_mutex_only_for_mapped_zero_user_chunks() {
        let reg = make_registry();
        let held = AtomicU64::new(2 * 65536);
        let pending = AtomicBool::new(false);
        let dropped = Arc::new(AtomicUsize::new(0));
        let dropped_off_lock = Arc::new(AtomicBool::new(true));

        {
            let mut g = reg.lock().unwrap();
            let entry = g.buffers.get_mut(&0).unwrap();
            // Chunk 0: mapped, 2 users -> first release leaves users=1 (clock not read).
            entry.chunks.insert(
                0,
                Chunk {
                    users: 2,
                    tiles: make_tile(10, &reg, &dropped, &dropped_off_lock, None),
                    mapped: true,
                    idle_at: None,
                },
            );
            // Chunk 1: unmapped, 1 user -> release removes chunk off-lock (clock not read).
            entry.chunks.insert(
                1,
                Chunk {
                    users: 1,
                    tiles: make_tile(11, &reg, &dropped, &dropped_off_lock, None),
                    mapped: false,
                    idle_at: None,
                },
            );
        }

        let mut clock_calls = 0usize;
        let freed_unmapped = release_in(
            &reg,
            0,
            0,
            1,
            || {
                clock_calls += 1;
                1000
            },
            &held,
            &pending,
        );
        assert_eq!(clock_calls, 0);
        assert!(!pending.load(Ordering::Acquire));
        assert_eq!(freed_unmapped.len(), 1);
        drop(freed_unmapped);
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
        assert!(dropped_off_lock.load(Ordering::SeqCst));

        // Second release on chunk 0 drops mapped users to 0 -> samples clock once under mutex.
        let freed_mapped = release_in(
            &reg,
            0,
            0,
            0,
            || {
                assert!(reg.try_lock().is_err(), "clock sampled while registry mutex is held");
                clock_calls += 1;
                4242
            },
            &held,
            &pending,
        );
        assert!(freed_mapped.is_empty());
        assert_eq!(clock_calls, 1);
        assert!(pending.load(Ordering::Acquire));
        let g = reg.lock().unwrap();
        assert_eq!(g.buffers[&0].chunks[&0].idle_at, Some(4242));
        assert_eq!(g.idle.back().copied(), Some((4242, 0, 0)));
    }

    #[test]
    fn span_in_two_producers_one_chunk_budget_reconciles_and_shares() {
        let reg = make_registry();
        let held = AtomicU64::new(0);
        let refused = AtomicU64::new(0);
        let pending = AtomicBool::new(false);
        let sync = SpanSync {
            held: &held,
            refused: &refused,
            pending: &pending,
        };

        let budget = Arc::new(AtomicUsize::new(1));
        let dropped = Arc::new(AtomicUsize::new(0));
        let dropped_off_lock = Arc::new(AtomicBool::new(true));
        let wait = Duration::from_secs(5);
        let (b_entered_tx, b_entered_rx) = std::sync::mpsc::channel();
        let (a_done_tx, a_done_rx) = std::sync::mpsc::channel();

        let (res_a, res_b) = std::thread::scope(|s| {
            let reg_b = Arc::clone(&reg);
            let budget_b = Arc::clone(&budget);
            let dropped_b = Arc::clone(&dropped);
            let off_lock_b = Arc::clone(&dropped_off_lock);
            let t_b = s.spawn(move || {
                span_in(&reg_b, 0, 0, 0, 65536, &sync, |c| {
                    assert!(
                        reg_b.try_lock().is_ok(),
                        "registry mutex held during alloc({c})"
                    );
                    b_entered_tx.send(()).expect("signal main");
                    assert_eq!(a_done_rx.recv_timeout(wait), Ok(()));
                    alloc_budget_tile(
                        200 + u64::from(c),
                        &reg_b,
                        &budget_b,
                        &dropped_b,
                        &off_lock_b,
                    )
                })
            });

            // Wait until B has observed chunk 0 missing and released the registry mutex.
            assert_eq!(b_entered_rx.recv_timeout(wait), Ok(()));

            let reg_a = Arc::clone(&reg);
            let budget_a = Arc::clone(&budget);
            let dropped_a = Arc::clone(&dropped);
            let off_lock_a = Arc::clone(&dropped_off_lock);
            let t_a = s.spawn(move || {
                span_in(&reg_a, 0, 0, 0, 65536, &sync, |c| {
                    assert!(
                        reg_a.try_lock().is_ok(),
                        "registry mutex held during alloc({c})"
                    );
                    alloc_budget_tile(
                        100 + u64::from(c),
                        &reg_a,
                        &budget_a,
                        &dropped_a,
                        &off_lock_a,
                    )
                })
            });

            let res_a = t_a.join().expect("producer A finished");
            assert_eq!(res_a, Some(()));
            a_done_tx.send(()).expect("resume producer B");
            let res_b = t_b.join().expect("producer B finished");
            (res_a, res_b)
        });

        assert_eq!(res_a, Some(()));
        assert_eq!(res_b, Some(()));
        assert_eq!(refused.load(Ordering::Relaxed), 0);
        assert_eq!(held.load(Ordering::Relaxed), 65536);
        assert!(pending.load(Ordering::Acquire));
        assert_eq!(budget.load(Ordering::Acquire), 0);
        assert_eq!(dropped.load(Ordering::SeqCst), 0);
        assert!(dropped_off_lock.load(Ordering::SeqCst));

        let g = reg.lock().unwrap();
        let entry = &g.buffers[&0];
        assert_eq!(entry.chunks[&0].users, 2);
        assert_eq!(entry.chunks[&0].tiles.id, 100);
        assert_eq!(g.to_map, BTreeSet::from([(0, 0)]));
    }

    #[test]
    fn span_in_multi_chunk_overlap_drops_duplicate_and_rolls_back_tight_budget() {
        let wait = Duration::from_secs(5);

        // Part 1: 2-chunk budget. B spans 0..=1 and allocates chunk 0 off-lock. A spans 0..=0,
        // allocates the remaining chunk, and publishes chunk 0. B's alloc(1) sees OOM while B
        // holds duplicate chunk 0; B reconciles, drops duplicate chunk 0 off-lock, retries
        // alloc(1) using the freed budget, and both producers succeed.
        {
            let reg = make_registry();
            let held = AtomicU64::new(0);
            let refused = AtomicU64::new(0);
            let pending = AtomicBool::new(false);
            let sync = SpanSync {
                held: &held,
                refused: &refused,
                pending: &pending,
            };

            let budget = Arc::new(AtomicUsize::new(2));
            let dropped = Arc::new(AtomicUsize::new(0));
            let dropped_off_lock = Arc::new(AtomicBool::new(true));
            let (b_pause_tx, b_pause_rx) = std::sync::mpsc::channel();
            let (a_done_tx, a_done_rx) = std::sync::mpsc::channel();

            let (res_a, res_b) = std::thread::scope(|s| {
                let reg_b = Arc::clone(&reg);
                let budget_b = Arc::clone(&budget);
                let dropped_b = Arc::clone(&dropped);
                let off_lock_b = Arc::clone(&dropped_off_lock);
                let t_b = s.spawn(move || {
                    let mut paused_once = false;
                    span_in(&reg_b, 0, 0, 1, 65536, &sync, |c| {
                        assert!(
                            reg_b.try_lock().is_ok(),
                            "registry mutex held during alloc({c})"
                        );
                        if c == 1 && !paused_once {
                            paused_once = true;
                            b_pause_tx.send(()).expect("signal main");
                            assert_eq!(a_done_rx.recv_timeout(wait), Ok(()));
                        }
                        alloc_budget_tile(
                            200 + u64::from(c),
                            &reg_b,
                            &budget_b,
                            &dropped_b,
                            &off_lock_b,
                        )
                    })
                });

                assert_eq!(b_pause_rx.recv_timeout(wait), Ok(()));

                let reg_a = Arc::clone(&reg);
                let budget_a = Arc::clone(&budget);
                let dropped_a = Arc::clone(&dropped);
                let off_lock_a = Arc::clone(&dropped_off_lock);
                let t_a = s.spawn(move || {
                    span_in(&reg_a, 0, 0, 0, 65536, &sync, |c| {
                        assert!(
                            reg_a.try_lock().is_ok(),
                            "registry mutex held during alloc({c})"
                        );
                        alloc_budget_tile(
                            100 + u64::from(c),
                            &reg_a,
                            &budget_a,
                            &dropped_a,
                            &off_lock_a,
                        )
                    })
                });

                let res_a = t_a.join().expect("producer A finished");
                assert_eq!(res_a, Some(()));
                a_done_tx.send(()).expect("resume producer B");
                let res_b = t_b.join().expect("producer B finished");
                (res_a, res_b)
            });

            assert_eq!(res_a, Some(()));
            assert_eq!(res_b, Some(()));
            assert_eq!(refused.load(Ordering::Relaxed), 0);
            assert_eq!(held.load(Ordering::Relaxed), 2 * 65536);
            assert!(pending.load(Ordering::Acquire));
            assert_eq!(budget.load(Ordering::Acquire), 0);
            assert_eq!(
                dropped.load(Ordering::SeqCst),
                1,
                "private duplicate chunk 0 dropped"
            );
            assert!(dropped_off_lock.load(Ordering::SeqCst));

            let g = reg.lock().unwrap();
            let entry = &g.buffers[&0];
            assert_eq!(entry.chunks[&0].users, 2);
            assert_eq!(entry.chunks[&1].users, 1);
            assert_eq!(g.to_map, BTreeSet::from([(0, 0), (0, 1)]));
        }

        // Part 2: 2-chunk budget, B spans 0..=2 (needs 3 chunks) while A takes 0..=0. B frees
        // duplicate chunk 0, allocates sibling chunk 1, fails on chunk 2, and cleanly rolls
        // back chunk 1 off-lock without incrementing chunk 0's users.
        {
            let reg = make_registry();
            let held = AtomicU64::new(0);
            let refused = AtomicU64::new(0);
            let pending = AtomicBool::new(false);
            let sync = SpanSync {
                held: &held,
                refused: &refused,
                pending: &pending,
            };

            let budget = Arc::new(AtomicUsize::new(2));
            let dropped = Arc::new(AtomicUsize::new(0));
            let dropped_off_lock = Arc::new(AtomicBool::new(true));
            let (b_pause_tx, b_pause_rx) = std::sync::mpsc::channel();
            let (a_done_tx, a_done_rx) = std::sync::mpsc::channel();

            let (res_a, res_b) = std::thread::scope(|s| {
                let reg_b = Arc::clone(&reg);
                let budget_b = Arc::clone(&budget);
                let dropped_b = Arc::clone(&dropped);
                let off_lock_b = Arc::clone(&dropped_off_lock);
                let t_b = s.spawn(move || {
                    let mut paused_once = false;
                    span_in(&reg_b, 0, 0, 2, 65536, &sync, |c| {
                        assert!(
                            reg_b.try_lock().is_ok(),
                            "registry mutex held during alloc({c})"
                        );
                        if c == 1 && !paused_once {
                            paused_once = true;
                            b_pause_tx.send(()).expect("signal main");
                            assert_eq!(a_done_rx.recv_timeout(wait), Ok(()));
                        }
                        alloc_budget_tile(
                            400 + u64::from(c),
                            &reg_b,
                            &budget_b,
                            &dropped_b,
                            &off_lock_b,
                        )
                    })
                });

                assert_eq!(b_pause_rx.recv_timeout(wait), Ok(()));

                let reg_a = Arc::clone(&reg);
                let budget_a = Arc::clone(&budget);
                let dropped_a = Arc::clone(&dropped);
                let off_lock_a = Arc::clone(&dropped_off_lock);
                let t_a = s.spawn(move || {
                    span_in(&reg_a, 0, 0, 0, 65536, &sync, |c| {
                        assert!(
                            reg_a.try_lock().is_ok(),
                            "registry mutex held during alloc({c})"
                        );
                        alloc_budget_tile(
                            300 + u64::from(c),
                            &reg_a,
                            &budget_a,
                            &dropped_a,
                            &off_lock_a,
                        )
                    })
                });

                let res_a = t_a.join().expect("producer A finished");
                assert_eq!(res_a, Some(()));
                a_done_tx.send(()).expect("resume producer B");
                let res_b = t_b.join().expect("producer B finished");
                (res_a, res_b)
            });

            assert_eq!(res_a, Some(()));
            assert_eq!(res_b, None);
            assert_eq!(refused.load(Ordering::Relaxed), 1);
            assert_eq!(held.load(Ordering::Relaxed), 65536);
            assert!(pending.load(Ordering::Acquire));
            assert_eq!(
                budget.load(Ordering::Acquire),
                1,
                "rolled-back sibling tile restored budget"
            );
            assert_eq!(
                dropped.load(Ordering::SeqCst),
                2,
                "duplicate 0 and partial 1 dropped"
            );
            assert!(dropped_off_lock.load(Ordering::SeqCst));

            let g = reg.lock().unwrap();
            let entry = &g.buffers[&0];
            assert_eq!(entry.chunks.len(), 1);
            assert_eq!(entry.chunks[&0].users, 1);
            assert!(!entry.chunks.contains_key(&1));
            assert!(!entry.chunks.contains_key(&2));
            assert_eq!(g.to_map, BTreeSet::from([(0, 0)]));
        }
    }

    #[test]
    fn span_in_true_alloc_failure_under_exhausted_budget_refuses_cleanly() {
        let reg = make_registry();
        let held = AtomicU64::new(65536);
        let refused = AtomicU64::new(0);
        let pending = AtomicBool::new(false);
        let sync = SpanSync {
            held: &held,
            refused: &refused,
            pending: &pending,
        };
        let budget = Arc::new(AtomicUsize::new(1));
        let dropped = Arc::new(AtomicUsize::new(0));
        let dropped_off_lock = Arc::new(AtomicBool::new(true));

        {
            let mut g = reg.lock().unwrap();
            let entry = g.buffers.get_mut(&0).unwrap();
            entry.chunks.insert(
                0,
                Chunk {
                    users: 1,
                    tiles: make_tile(
                        1,
                        &reg,
                        &dropped,
                        &dropped_off_lock,
                        Some(Arc::clone(&budget)),
                    ),
                    mapped: true,
                    idle_at: None,
                },
            );
        }

        // Budget has 1 free chunk, but span 0..=2 needs 2 missing chunks (1 and 2).
        let mut alloc_calls = 0usize;
        let res = span_in(&reg, 0, 0, 2, 65536, &sync, |c| {
            assert!(reg.try_lock().is_ok());
            alloc_calls += 1;
            alloc_budget_tile(
                10 + u64::from(c),
                &reg,
                &budget,
                &dropped,
                &dropped_off_lock,
            )
        });
        assert_eq!(res, None);
        assert_eq!(
            alloc_calls, 2,
            "stops after failing chunk 2 without unbounded retries"
        );
        assert_eq!(refused.load(Ordering::Relaxed), 1);
        assert_eq!(held.load(Ordering::Relaxed), 65536);
        assert!(!pending.load(Ordering::Acquire));
        assert_eq!(
            budget.load(Ordering::Acquire),
            1,
            "partial chunk 1 returned off-lock"
        );
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
        assert!(dropped_off_lock.load(Ordering::SeqCst));

        // Exhausted 0-chunk budget on a single missing chunk also refuses once without touching state.
        let zero_budget = Arc::new(AtomicUsize::new(0));
        let mut zero_calls = 0usize;
        let res_zero = span_in(&reg, 0, 1, 1, 65536, &sync, |c| {
            assert!(reg.try_lock().is_ok());
            zero_calls += 1;
            alloc_budget_tile(
                20 + u64::from(c),
                &reg,
                &zero_budget,
                &dropped,
                &dropped_off_lock,
            )
        });
        assert_eq!(res_zero, None);
        assert_eq!(zero_calls, 1);
        assert_eq!(refused.load(Ordering::Relaxed), 2);
        assert_eq!(held.load(Ordering::Relaxed), 65536);
        assert!(!pending.load(Ordering::Acquire));

        let g = reg.lock().unwrap();
        let entry = &g.buffers[&0];
        assert_eq!(entry.chunks[&0].users, 1);
        assert!(!entry.chunks.contains_key(&1));
        assert!(!entry.chunks.contains_key(&2));
        assert!(g.to_map.is_empty());
    }

    /// Benchmark for [`coalesce_ops`] reduction of `UpdateTileMappings` region ops across
    /// realistic multi-buffer, multi-heap spans and out-of-order NULL unmaps:
    /// `cargo test --locked --release -p larp-gpu --lib coalesce_ops_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn coalesce_ops_throughput() {
        type TestOp = Op<TestKey, TestKey>;

        let tiles_per_chunk = 4u32;
        let mut raw_maps = Vec::new();
        // 16 contiguous multi-chunk spans across 4 resources and 3 heaps, interleaved in
        // non-sorted buffer/heap/tile arrival order (with gaps and heap switches).
        let mut heap_cursor = [0u32, 0u32, 0u32];
        for span_idx in 0..16u32 {
            let res = TestKey((span_idx as usize % 4) + 1);
            let heap_idx = (span_idx as usize * 3 + (span_idx as usize / 4)) % 3;
            let heap = TestKey(10 + heap_idx);
            let chunks = 8 + (span_idx % 3) * 4;
            let base_chunk = (span_idx / 4) * 32 + 2;
            let heap_base = heap_cursor[heap_idx];
            heap_cursor[heap_idx] += chunks * tiles_per_chunk + tiles_per_chunk;
            for k in 0..chunks {
                raw_maps.push(TestOp {
                    resource: res,
                    tile: (base_chunk + k) * tiles_per_chunk,
                    tiles: tiles_per_chunk,
                    heap: Some((heap, heap_base + k * tiles_per_chunk)),
                });
            }
        }
        // Interleave arrival order so `coalesce_ops` exercises both sorting and run merging.
        let mut interleaved_maps = Vec::with_capacity(raw_maps.len());
        for stride in 0..7 {
            for (i, op) in raw_maps.iter().enumerate() {
                if i % 7 == stride {
                    interleaved_maps.push(op.clone());
                }
            }
        }

        let mut raw_unmaps = Vec::new();
        // 16 out-of-order idle unmap runs (8 chunks each) across 4 resources.
        for run in 0..16u32 {
            let res = TestKey((run as usize % 4) + 1);
            let base_chunk = (run / 4) * 20;
            for k in (0..8u32).rev() {
                raw_unmaps.push(TestOp {
                    resource: res,
                    tile: (base_chunk + k) * tiles_per_chunk,
                    tiles: tiles_per_chunk,
                    heap: None,
                });
            }
        }

        let mut check_maps = interleaved_maps.clone();
        coalesce_ops(&mut check_maps);
        let map_groups = check_maps
            .chunk_by(|a, b| op_group_key(a) == op_group_key(b))
            .count();
        assert!(check_maps.len() < interleaved_maps.len());

        let mut check_unmaps = raw_unmaps.clone();
        coalesce_ops(&mut check_unmaps);
        let unmap_groups = check_unmaps
            .chunk_by(|a, b| op_group_key(a) == op_group_key(b))
            .count();
        assert!(check_unmaps.len() < raw_unmaps.len());

        let rounds = 2_000usize;
        let raw_total = interleaved_maps.len() + raw_unmaps.len();
        let coal_total = check_maps.len() + check_unmaps.len();
        let mut maps_buf = Vec::with_capacity(interleaved_maps.len());
        let mut unmaps_buf = Vec::with_capacity(raw_unmaps.len());
        let mut best_ns = f64::MAX;

        for _ in 0..5 {
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                maps_buf.clear();
                maps_buf.extend_from_slice(&interleaved_maps);
                coalesce_ops(&mut maps_buf);
                std::hint::black_box(&maps_buf);

                unmaps_buf.clear();
                unmaps_buf.extend_from_slice(&raw_unmaps);
                coalesce_ops(&mut unmaps_buf);
                std::hint::black_box(&unmaps_buf);
            }
            best_ns = best_ns.min(started.elapsed().as_secs_f64() * 1e9 / rounds as f64);
        }

        println!(
            "sparse: coalesce_ops maps {} -> {} ops ({map_groups} UpdateTileMappings calls) | unmaps {} -> {} ops ({unmap_groups} UpdateTileMappings calls) | total {raw_total} -> {coal_total} ops ({:.2}x) | {:.2} us/batch ({:.2} ns/raw_op)",
            interleaved_maps.len(),
            check_maps.len(),
            raw_unmaps.len(),
            check_unmaps.len(),
            raw_total as f64 / coal_total as f64,
            best_ns / 1e3,
            best_ns / raw_total as f64,
        );
    }
}
