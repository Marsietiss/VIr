//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`), behind the functions here: heaps of [`BLOCK`]
//! bytes in two pools of the layer's, by what they may hold
//! (`d3d12ma/shim.cpp` has why the pools are the layer's and their heaps of
//! one size), and a piece taken back when the host destroys the texture
//! placed in it (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(device: *mut c_void, adapter: *mut c_void, block: u64, heaps: *mut *mut c_void) -> HRESULT;
    fn larp_d3d12ma_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        grow: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64);
    fn larp_d3d12ma_where(heaps: *mut c_void, texture: *mut c_void, heap: *mut u64, taken: *mut u64, size: *mut u64);
    fn larp_d3d12ma_sparse(heaps: *mut c_void, most: u64, sparse: *mut u64, cap: u64, count: *mut u64, free: *mut u64);
    fn larp_d3d12ma_relocate(
        heaps: *mut c_void,
        device: *mut c_void,
        old: *mut c_void,
        state: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
    ) -> HRESULT;
}

/// The size of a heap of the pools' on a card of 10 GiB or more: textures of
/// up to this are cut from such heaps (the allocator's own default size for
/// its heaps).
pub(crate) const BLOCK: u64 = 64 << 20;
/// The size of a heap on a smaller card. A heap goes back only when it is
/// empty, and the title's streamed textures come and go in pieces of a few
/// megabytes: on a 6 GB card in a drive, 20 heaps of 64 MB held 506 MB of
/// textures and 773 MB of free space, with the card past its budget by
/// 820 MB. Half the size leaves half as much stranded in a heap with one
/// texture left, and lets a heap empty twice as soon.
pub(crate) const SMALL_CARD_BLOCK: u64 = 32 << 20;
/// Cards under this have heaps of [`SMALL_CARD_BLOCK`].
const SMALL_CARD: u64 = 10 << 30;

/// The heap size for a card of `dedicated` bytes of its own memory (0:
/// unknown, the default).
pub(crate) fn block_for(dedicated: u64) -> u64 {
    if dedicated != 0 && dedicated < SMALL_CARD { SMALL_CARD_BLOCK } else { BLOCK }
}

/// The heap size chosen by the card at the allocator's making ([`block_for`], upstream f5fb9e26).
static BY_CARD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(BLOCK);

/// The size of a heap of the pools' for this run: `LARP_TEX_BLOCK_MB`'s where it says `32` or
/// `64` ([`block_from`]), else the card's ([`block_for`]: [`BLOCK`], or [`SMALL_CARD_BLOCK`] on a
/// card under 10 GiB).
pub(crate) fn block() -> u64 {
    asked_block().unwrap_or_else(|| BY_CARD.load(std::sync::atomic::Ordering::Relaxed))
}

/// `LARP_TEX_BLOCK_MB` for this run ([`block_from`]). Read once; said once at start when it is set.
fn asked_block() -> Option<u64> {
    static CHOSEN: OnceLock<Option<u64>> = OnceLock::new();
    *CHOSEN.get_or_init(|| {
        let raw = std::env::var("LARP_TEX_BLOCK_MB").ok();
        let chosen = block_from(raw.as_deref());
        match &chosen {
            Ok(Some(bytes)) => tracing::info!(
                "texture heaps: {} MB each, whatever the card (LARP_TEX_BLOCK_MB; default {} MB)",
                *bytes >> 20,
                BLOCK >> 20
            ),
            Ok(None) => {}
            Err(value) => tracing::warn!(
                "LARP_TEX_BLOCK_MB: {value:?} is not 32 or 64; texture heaps of {} MB (the default)",
                BLOCK >> 20
            ),
        }
        chosen.ok().flatten()
    })
}

/// Larp-perf, `LARP_TEX_BLOCK_MB=32` or `64` (`value`): the texture heaps'
/// size in bytes whatever the card's memory. A heap goes back only when it
/// is empty, so a smaller heap strands less free space with one texture left
/// in it (on a 12 GB card about 2 GB after an hour of play), and the card
/// makes more heaps for the same textures. `Ok(None)` unset or empty (the
/// default, [`BLOCK`]); `Err` with the value for any other value. Ported
/// from vfrcp's fork, 8899ac7.
fn block_from(value: Option<&str>) -> Result<Option<u64>, String> {
    let Some(value) = value else { return Ok(None) };
    match value.trim() {
        "" => Ok(None),
        "32" => Ok(Some(32 << 20)),
        "64" => Ok(Some(64 << 20)),
        _ => Err(value.to_owned()),
    }
}

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator(*mut c_void);
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

/// Whether the current run of failed makes has already been logged at
/// error level: retries log at debug instead, and a successful make resets
/// this so the next failure is loud again.
static MAKE_FAILURE_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The base rest after a failed allocator make. Repeated failures back off
/// exponentially, so a permanent failure cannot make the render thread
/// contend on the allocator's lock every second.
const RETRY_AFTER_MS: u64 = 1000;
/// Stop increasing the rest after one minute.
const MAX_RETRY_AFTER_MS: u64 = 60_000;

/// The delay after consecutive failed makes.
fn retry_delay_ms(failures: u32) -> u64 {
    let shift = failures.saturating_sub(1).min(6);
    RETRY_AFTER_MS.saturating_mul(1u64 << shift).min(MAX_RETRY_AFTER_MS)
}

/// Whether a make may be tried at now_ms, the last failure at last_fail_ms
/// (0: never failed).
fn retry_due(last_fail_ms: u64, failures: u32, now_ms: u64) -> bool {
    last_fail_ms == 0 || now_ms.saturating_sub(last_fail_ms) >= retry_delay_ms(failures)
}

/// The allocator cell (upstream #4950): a made allocator is kept for the
/// run; a failed make is not kept, but tried again after a rest of one
/// second, doubling up to one minute for failures in a row.
///
/// Port note: one make at a time, and a placement that finds a make in
/// progress waits for it, as ours did with `OnceLock::get_or_init`
/// (upstream's cell returns `None` to it instead, so that placement falls
/// back; not taken, to keep the normal path as it was).
struct AllocatorCell {
    allocator: OnceLock<Allocator>,
    making: std::sync::Mutex<()>,
    last_fail_ms: std::sync::atomic::AtomicU64,
    failures: std::sync::atomic::AtomicU32,
}

impl AllocatorCell {
    const fn new() -> Self {
        Self {
            allocator: OnceLock::new(),
            making: std::sync::Mutex::new(()),
            last_fail_ms: std::sync::atomic::AtomicU64::new(0),
            failures: std::sync::atomic::AtomicU32::new(0),
        }
    }

    fn get(&self) -> Option<&Allocator> {
        self.allocator.get()
    }

    /// The allocator, made now if none is and no failed make is resting.
    /// `now` is asked again after a failed make, so the rest runs from the
    /// failure, not from the start of a slow make.
    fn get_or_make(&self, now: impl Fn() -> u64, make: impl FnOnce() -> Option<Allocator>) -> Option<&Allocator> {
        use std::sync::atomic::Ordering;
        if let Some(a) = self.get() {
            return Some(a);
        }
        // A make that panicked poisons the lock; the next one may still try.
        let _making = self.making.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(a) = self.get() {
            return Some(a);
        }
        if !retry_due(self.last_fail_ms.load(Ordering::Acquire), self.failures.load(Ordering::Relaxed), now()) {
            return None;
        }
        match make() {
            Some(a) => {
                self.failures.store(0, Ordering::Relaxed);
                self.last_fail_ms.store(0, Ordering::Release);
                let _ = self.allocator.set(a);
                self.get()
            }
            None => {
                let _ = self
                    .failures
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |failures| Some(failures.saturating_add(1)));
                self.last_fail_ms.store(now().max(1), Ordering::Release);
                None
            }
        }
    }
}

static ALLOCATOR: AllocatorCell = AllocatorCell::new();

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    ALLOCATOR.get_or_make(crate::host::now_ms, || make_allocator(host))
}

/// Whether the run's allocator has been made. False before the first make
/// and while a failed make rests.
pub(crate) fn allocator_ready() -> bool {
    ALLOCATOR.get().is_some()
}

fn make_allocator(host: &crate::host::Host) -> Option<Allocator> {
    // SAFETY: plain queries and object creation; the allocator
    // holds the device and the adapter it is given.
    let made = unsafe {
        (|| -> windows::core::Result<Allocator> {
            let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
            let dedicated = adapter.GetDesc().map_or(0, |d| d.DedicatedVideoMemory as u64);
            BY_CARD.store(block_for(dedicated), std::sync::atomic::Ordering::Relaxed);
            let mut allocator = std::ptr::null_mut();
            larp_d3d12ma_create(host.device.as_raw(), adapter.as_raw(), block(), &mut allocator).ok()?;
            Ok(Allocator(allocator))
        })()
    };
    match made {
        Ok(allocator) => {
            MAKE_FAILURE_LOGGED.store(false, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(
                "placed textures: host textures cut from D3D12 Memory Allocator's heaps of {} MB in the \
                 layer's pools, a heap made while the card's budget allows",
                block() >> 20
            );
            Some(allocator)
        }
        Err(e) => {
            if MAKE_FAILURE_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::debug!(error = %e, "placed textures: no allocator for their host textures: none is made");
            } else {
                tracing::error!(error = %e, "placed textures: no allocator for their host textures: none is made");
            }
            None
        }
    }
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `None`, said once, if the allocator or the host refuses
/// it.
#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let allocator = allocator(host)?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
    let grow = crate::cardmem::may_grow(block());
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours.
    let made = unsafe {
        larp_d3d12ma_texture(
            allocator.0,
            host.device.as_raw(),
            desc,
            state.0,
            grow.into(),
            &mut texture,
            &mut bytes,
            &mut how,
            &mut saved,
        )
    };
    if made.is_err() || texture.is_null() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    match how & 3 {
        1 => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
    // SAFETY: a reference the call gave us.
    Some(unsafe { ID3D12Resource::from_raw(texture) })
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.0, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

/// The pools' heaps, their count and bytes, and the bytes of all the
/// allocator's heaps (the rest are heaps of one texture); `None` before
/// the first texture. A pass over the heaps: for a line, not a frame.
pub(crate) fn blocks() -> Option<[u64; 3]> {
    let allocator = ALLOCATOR.get()?;
    let (mut count, mut pooled, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe {
        larp_d3d12ma_blocks(allocator.0, &mut count, &mut pooled);
        larp_d3d12ma_bytes(allocator.0, &mut all, &mut taken);
    }
    Some([count, pooled, all])
}

/// The heap `texture` was placed in, as a number (never 0); `None` for a
/// texture with a heap of its own, or one not placed here.
pub(crate) fn heap_of(texture: &ID3D12Resource) -> Option<u64> {
    let allocator = ALLOCATOR.get()?;
    let (mut heap, mut taken, mut size) = (0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run, the texture is the caller's
    // live reference; the out pointers are ours.
    unsafe { larp_d3d12ma_where(allocator.0, texture.as_raw(), &mut heap, &mut taken, &mut size) };
    (heap != 0).then_some(heap)
}

/// The heaps of the pools for textures that are no targets that hold at
/// most `most_milli` thousandths of their size, those that hold least first
/// (at most `cap`), and the free bytes of the other heaps of those pools.
pub(crate) fn sparse(most_milli: u64, cap: usize) -> Option<(Vec<u64>, u64)> {
    let allocator = ALLOCATOR.get()?;
    let mut heaps = vec![0u64; cap];
    let (mut count, mut free) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; `heaps` has room for `cap`
    // numbers; the out pointers are ours.
    unsafe { larp_d3d12ma_sparse(allocator.0, most_milli, heaps.as_mut_ptr(), cap as u64, &mut count, &mut free) };
    heaps.truncate(count as usize);
    Some((heaps, free))
}

/// A texture like `old` (its description, in the copy-destination state),
/// placed in the free space of a heap that holds more than `old`'s heap: no
/// heap is made for it. `None` where there is no such room, or `old` was not
/// placed in a pool's heap. `old` is left as it is: the caller copies it into
/// the new texture and lets it go, and its heap empties with the last.
pub(crate) fn relocate(host: &crate::host::Host, old: &ID3D12Resource) -> Option<(ID3D12Resource, u64)> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COPY_DEST;
    let allocator = ALLOCATOR.get()?;
    let mut texture = std::ptr::null_mut();
    let mut bytes = 0u64;
    // SAFETY: the allocator, the device and `old` are live; the out pointers
    // are ours.
    let made = unsafe {
        larp_d3d12ma_relocate(
            allocator.0,
            host.device.as_raw(),
            old.as_raw(),
            D3D12_RESOURCE_STATE_COPY_DEST.0,
            &mut texture,
            &mut bytes,
        )
    };
    if made.is_err() || texture.is_null() {
        return None;
    }
    crate::made::at("texture moved to a fuller heap", bytes);
    // SAFETY: a reference the call gave us.
    Some((unsafe { ID3D12Resource::from_raw(texture) }, bytes))
}

/// The heaps textures were moved out of since the start and not seen gone
/// yet, and how many were.
static LEFT: std::sync::Mutex<Option<std::collections::HashSet<u64>>> = std::sync::Mutex::new(None);
static GONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A texture was moved out of `heap`: [`heaps_gone`] asks after it.
pub(crate) fn moved_out_of(heap: u64) {
    LEFT.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().insert(heap);
}

/// The heaps the moves have emptied since the start: those textures were
/// moved out of ([`moved_out_of`]) in which no piece is taken any more. (The
/// allocator gives such a heap back, all but one it keeps empty.) A pass
/// over the heaps: for a line.
pub(crate) fn heaps_gone() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    let mut left = LEFT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(left) = left.as_mut().filter(|l| !l.is_empty())
        && let Some((there, _)) = sparse(1000, 1 << 14)
    {
        let before = left.len();
        left.retain(|heap| there.contains(heap));
        GONE.fetch_add((before - left.len()) as u64, Relaxed);
    }
    GONE.load(Relaxed)
}

/// Whether the pools' heaps hold enough free space for their textures to be
/// moved together ([`sparse`], `crate::mips` `compact`): `heaps` bytes of
/// heaps of `block` bytes, `taken` of them in pieces. A heap's worth of free
/// space is the allocator's own slack (it keeps one empty heap); past
/// [`COMPACT_SLACK_BLOCKS`] heaps' worth and a quarter of the heaps, the
/// free space is stranded in heaps that hold a few textures each. With the
/// card past its target (`card_over`) the quarter is not waited for: the
/// streaming pressure thins textures then, and on a 6 GB card in a drive
/// 31 heaps held 182 MB free (18%) while it did.
pub(crate) fn compaction_wanted(heaps: u64, taken: u64, block: u64, card_over: bool) -> bool {
    let free = heaps.saturating_sub(taken);
    block != 0 && free >= block * COMPACT_SLACK_BLOCKS && (card_over || free * 4 >= heaps)
}

/// [`compaction_wanted`]'s free space, in heaps.
const COMPACT_SLACK_BLOCKS: u64 = 3;

/// MEM-CUT-1, `LARP_MEM_TEX_COMPACT=<percent>` (opt-in, read once): the
/// compaction's trigger lowered. Unset, `0` or `off`: [`compaction_wanted`]
/// as before (3 heaps' worth and a quarter of the heaps free). `1` or `on`:
/// [`MEM_COMPACT_DEFAULT_PCT`]; a number of 2 to 24: that share. With it,
/// two heaps' worth free and that share of the heaps start the moves (the
/// allocator's own slack, one heap, is still never moved for).
///
/// Why: on the 16 GB card the streamed textures' heaps held 431 MB free of
/// 1,919 MB (22 %, pc5-rcb minute 4) and never compacted: under the quarter,
/// with the card under its target. That free space is VRAM (and, as the
/// graphics kernel charges a card allocation to the process's commit, private
/// commit too) held for nothing.
pub(crate) fn mem_compact_pct() -> Option<u64> {
    static PCT: OnceLock<Option<u64>> = OnceLock::new();
    *PCT.get_or_init(|| {
        let pct = mem_compact_pct_of(std::env::var("LARP_MEM_TEX_COMPACT").ok().as_deref());
        match pct {
            Some(p) => tracing::info!(
                "texture heaps (LARP_MEM_TEX_COMPACT): compaction starts at {p}% of the heaps and {} heaps' worth free \
                 (default: 25% and {COMPACT_SLACK_BLOCKS})",
                MEM_COMPACT_SLACK_BLOCKS
            ),
            None => tracing::info!("texture heaps (LARP_MEM_TEX_COMPACT): off, compaction at 25% and {COMPACT_SLACK_BLOCKS} heaps' worth free"),
        }
        pct
    })
}

/// `LARP_MEM_TEX_COMPACT`'s parse ([`mem_compact_pct`]).
fn mem_compact_pct_of(v: Option<&str>) -> Option<u64> {
    let v = v?.trim();
    match v.to_ascii_lowercase().as_str() {
        "" | "0" | "off" | "false" | "no" => None,
        "1" | "on" | "true" | "yes" => Some(MEM_COMPACT_DEFAULT_PCT),
        _ => v.parse::<u64>().ok().filter(|p| (2..=24).contains(p)),
    }
}

/// `LARP_MEM_TEX_COMPACT=1`'s share of the heaps, in percent.
const MEM_COMPACT_DEFAULT_PCT: u64 = 10;
/// With `LARP_MEM_TEX_COMPACT`: the free space, in heaps, under which nothing
/// is moved (one heap is the allocator's own slack).
const MEM_COMPACT_SLACK_BLOCKS: u64 = 2;

/// [`compaction_wanted`], or with `pct` (`LARP_MEM_TEX_COMPACT`) its lowered
/// trigger: [`MEM_COMPACT_SLACK_BLOCKS`] heaps' worth free and `pct` percent of
/// the heaps (or the card past its target). Never stricter than the stock rule.
pub(crate) fn compaction_wanted_at(heaps: u64, taken: u64, block: u64, card_over: bool, pct: Option<u64>) -> bool {
    if compaction_wanted(heaps, taken, block, card_over) {
        return true;
    }
    let Some(pct) = pct else { return false };
    let free = heaps.saturating_sub(taken);
    block != 0 && free >= block * MEM_COMPACT_SLACK_BLOCKS && (card_over || free * 100 >= heaps * pct)
}

#[cfg(test)]
mod search_tests {
    //! The allocator's search of one heap (`BlockMetadata_TLSF::
    //! CreateAllocationRequest`), on virtual blocks: no device.
    use std::ffi::c_void;
    use std::time::{Duration, Instant};

    unsafe extern "C" {
        fn larp_d3d12ma_test_heap(pieces: u32, piece: u64) -> *mut c_void;
        fn larp_d3d12ma_test_ask(heap: *mut c_void, bytes: u64, align: u64, rounds: u32) -> u32;
        fn larp_d3d12ma_test_heap_of(sizes: *const u64, count: u32, holes: u32) -> *mut c_void;
        fn larp_d3d12ma_test_place(heap: *mut c_void, bytes: u64, align: u64, flags: u32) -> u64;
        fn larp_d3d12ma_test_heap_free(heap: *mut c_void);
    }

    /// `ALLOCATION_FLAG_STRATEGY_MIN_MEMORY` and `_MIN_TIME`.
    const MIN_MEMORY: u32 = 0x0001_0000;
    const MIN_TIME: u32 = 0x0002_0000;

    const PIECE: u64 = 64 << 10;

    /// A heap of `pieces` 64 KiB pieces with every other one free.
    struct Fragmented(*mut c_void);

    impl Fragmented {
        fn new(pieces: u32) -> Self {
            // SAFETY: a plain function of the shim's; no device is used.
            let heap = unsafe { larp_d3d12ma_test_heap(pieces, PIECE) };
            assert!(!heap.is_null());
            Self(heap)
        }

        /// How many of `rounds` requests for `bytes` the heap refuses.
        fn refused(&self, bytes: u64, rounds: u32) -> u32 {
            // SAFETY: the heap is live until drop.
            unsafe { larp_d3d12ma_test_ask(self.0, bytes, PIECE, rounds) }
        }

        /// What one refusal of two pieces' bytes takes: the least of
        /// several timed runs.
        fn refusal(&self, rounds: u32) -> Duration {
            let run = || {
                let from = Instant::now();
                assert_eq!(self.refused(2 * PIECE, rounds), rounds);
                from.elapsed() / rounds
            };
            (0..7).map(|_| run()).min().unwrap()
        }
    }

    impl Drop for Fragmented {
        fn drop(&mut self) {
            // SAFETY: made by `new`, freed once.
            unsafe { larp_d3d12ma_test_heap_free(self.0) }
        }
    }

    #[test]
    fn a_fragmented_heap_places_what_fits_and_refuses_what_does_not() {
        let heap = Fragmented::new(1024);
        assert_eq!(heap.refused(PIECE / 4, 64), 0);
        assert_eq!(heap.refused(PIECE, 64), 0);
        assert_eq!(heap.refused(PIECE + 1, 64), 64);
        assert_eq!(heap.refused(2 * PIECE, 64), 64);
        assert_eq!(heap.refused(PIECE, 64), 0, "a refusal leaves the heap as it was");
    }

    /// The search still goes on to the lists of larger pieces when the
    /// first one it finds does not fit: a 96 KiB hole at 64 KiB cannot
    /// hold 64 KiB on 256 KiB, the 128 KiB hole at 256 KiB can, and it is
    /// in a later list.
    #[test]
    fn a_piece_in_a_later_list_is_found_when_the_first_fails_alignment() {
        const K: u64 = 1 << 10;
        let sizes = [64 * K, 96 * K, 96 * K, 128 * K, 128 * K];
        // SAFETY: plain functions of the shim's; no device is used.
        let heap = Fragmented(unsafe { larp_d3d12ma_test_heap_of(sizes.as_ptr(), 5, 0b01010) });
        assert!(!heap.0.is_null());
        // SAFETY: the heap is live until drop.
        let place = |bytes, align, flags| unsafe { larp_d3d12ma_test_place(heap.0, bytes, align, flags) };
        assert_eq!(place(96 * K, 1, MIN_MEMORY), 64 * K, "the first hole is where the test means it to be");
        assert_eq!(place(128 * K, 1, MIN_MEMORY), 256 * K, "and the second");
        for (flags, name) in [(0, "default"), (MIN_TIME, "MIN_TIME"), (MIN_MEMORY, "MIN_MEMORY")] {
            assert_eq!(place(64 * K, 256 * K, flags), 256 * K, "{name}");
        }
        assert_eq!(place(64 * K, 512 * K, 0), u64::MAX, "no hole starts on 512 KiB");
    }

    /// The search gives the same answers as the released file's, so
    /// only its cost can be told apart: it must not walk every free
    /// piece of a heap to refuse. The assertion is on the ratio of two
    /// times measured here, each the least of seven runs: about 1 now,
    /// about 300 with the released file (113 us against 0.36 us).
    #[test]
    fn a_refusal_does_not_walk_the_free_pieces() {
        let (few, many) = (Fragmented::new(16), Fragmented::new(64 << 10));
        let (few, many) = (few.refusal(20_000), many.refusal(200));
        println!("a refusal by a heap of 8 free pieces {few:?}, of 32,768 free pieces {many:?}");
        assert!(many < few * 32, "8 free pieces {few:?}, 32,768 free pieces {many:?}");
    }
}

/// The allocator cell's retry (upstream #4950), ported with ours waiting
/// for a make in progress.
#[cfg(test)]
mod allocator_cell_tests {
    use super::{Allocator, AllocatorCell, MAX_RETRY_AFTER_MS, retry_delay_ms, retry_due};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn fake() -> Allocator {
        Allocator(std::ptr::null_mut())
    }

    #[test]
    fn a_failed_make_rests_before_the_next_try() {
        assert!(retry_due(0, 0, 0));
        assert!(!retry_due(100, 1, 1099));
        assert!(retry_due(100, 1, 1100));
        assert!(!retry_due(1100, 2, 3099));
        assert!(retry_due(1100, 2, 3100));
        assert_eq!(retry_delay_ms(1), 1000);
        assert_eq!(retry_delay_ms(2), 2000);
        assert_eq!(retry_delay_ms(3), 4000);
        assert_eq!(retry_delay_ms(7), MAX_RETRY_AFTER_MS);
        assert_eq!(retry_delay_ms(u32::MAX), MAX_RETRY_AFTER_MS);
    }

    /// Must fail with the old cache: there a failed make was kept for the
    /// run, and no later try was ever made.
    #[test]
    fn a_failed_make_is_retried_after_the_rest_and_a_made_one_is_kept() {
        let cell = AllocatorCell::new();
        let tries = AtomicUsize::new(0);
        let now = Cell::new(10);
        let try_with = |made: Option<Allocator>| {
            cell.get_or_make(
                || now.get(),
                || {
                    tries.fetch_add(1, Ordering::Relaxed);
                    made
                },
            )
            .is_some()
        };
        assert!(!try_with(None));
        assert_eq!(tries.load(Ordering::Relaxed), 1);
        // Still resting: no new try is made.
        now.set(500);
        assert!(!try_with(None));
        assert_eq!(tries.load(Ordering::Relaxed), 1);
        // Rested: tried again, and this make succeeds and is kept.
        now.set(1010);
        assert!(try_with(Some(fake())));
        assert_eq!(tries.load(Ordering::Relaxed), 2);
        now.set(2000);
        assert!(try_with(None));
        assert_eq!(tries.load(Ordering::Relaxed), 2);
        assert!(cell.get().is_some());
    }

    /// A make that takes longer than the rest and then fails: the rest
    /// runs from the failure, not from when the make started.
    #[test]
    fn a_slow_failed_make_rests_a_full_rest_from_its_failure() {
        let cell = AllocatorCell::new();
        let tries = AtomicUsize::new(0);
        let now = Cell::new(10);
        assert!(cell
            .get_or_make(|| now.get(), || {
                tries.fetch_add(1, Ordering::Relaxed);
                now.set(now.get() + 1500);
                None
            })
            .is_none());
        for (at, made) in [(2000, false), (2509, false), (2510, true)] {
            now.set(at);
            let got = cell
                .get_or_make(|| now.get(), || {
                    tries.fetch_add(1, Ordering::Relaxed);
                    Some(fake())
                })
                .is_some();
            assert_eq!(got, made, "at {at}");
        }
        assert_eq!(tries.load(Ordering::Relaxed), 2);
    }

    /// A failure at t=0 still rests: the stored stamp is `max(1)`.
    #[test]
    fn a_failure_at_zero_rests_before_the_next_try() {
        let cell = AllocatorCell::new();
        let now = Cell::new(0);
        assert!(cell.get_or_make(|| now.get(), || None).is_none());
        now.set(1000);
        assert!(cell.get_or_make(|| now.get(), || Some(fake())).is_none());
        now.set(1001);
        assert!(cell.get_or_make(|| now.get(), || Some(fake())).is_some());
    }

    /// Placements that arrive while the first make is in progress wait for
    /// it (as ours did) and take its allocator: one make, one allocator.
    #[test]
    fn concurrent_arrivals_wait_for_the_one_make() {
        use std::sync::{Arc, Barrier};
        let cell = Arc::new(AllocatorCell::new());
        let makes = Arc::new(AtomicUsize::new(0));
        let start = Arc::new(Barrier::new(8));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let (cell, makes, start) = (Arc::clone(&cell), Arc::clone(&makes), Arc::clone(&start));
                std::thread::spawn(move || {
                    start.wait();
                    cell.get_or_make(
                        || 10,
                        || {
                            makes.fetch_add(1, Ordering::Relaxed);
                            std::thread::sleep(std::time::Duration::from_millis(50));
                            Some(fake())
                        },
                    )
                    .map(|a| a as *const Allocator as usize)
                })
            })
            .collect();
        let got: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
        assert_eq!(makes.load(Ordering::Relaxed), 1);
        let made = cell.get().map(|a| a as *const Allocator as usize);
        assert!(made.is_some());
        assert!(got.iter().all(|g| *g == made), "{got:?}");
    }

    /// A panicking make leaves the cell usable for a later try.
    #[test]
    fn a_panicking_make_releases_the_making_lock() {
        let cell = AllocatorCell::new();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = cell.get_or_make(|| 10, || panic!("injected allocator make panic"));
        }));
        assert!(panic.is_err());
        assert!(cell.get_or_make(|| 10, || Some(fake())).is_some());
    }
}

#[cfg(test)]
mod tests {
    /// `LARP_TEX_BLOCK_MB` unset or empty: the heaps of today (64 MB);
    /// `32` and `64` (spaces around them too) are taken; any other value is
    /// refused, for the caller to warn and keep the default. Must fail: a
    /// value it refuses is not taken as a size, and the default is not 32.
    #[test]
    fn tex_block_mb_parses_and_falls_back() {
        assert_eq!(BLOCK, 64 << 20, "unset must stay as today");
        for unset in [None, Some(""), Some("  ")] {
            assert_eq!(block_from(unset), Ok(None), "{unset:?}");
        }
        assert_eq!(block_from(Some("32")), Ok(Some(32 << 20)));
        assert_eq!(block_from(Some(" 32\r")), Ok(Some(32 << 20)));
        assert_eq!(block_from(Some("64")), Ok(Some(64 << 20)));
        for bad in ["16", "48", "128", "0", "-32", "32MB", "0x20", "abc"] {
            assert_eq!(block_from(Some(bad)), Err(bad.to_owned()), "{bad}");
        }
        let size = |v: Option<&str>| block_from(v).ok().flatten().unwrap_or(BLOCK);
        assert_eq!((size(None), size(Some("48")), size(Some("32"))), (64 << 20, 64 << 20, 32 << 20));
        assert_ne!(size(Some("32")), size(None));
    }

    #[test]
    fn compaction_waits_for_stranded_space() {
        const B: u64 = 32 << 20;
        // Full heaps, or one heap's worth free: nothing to gain.
        assert!(!compaction_wanted(20 * B, 20 * B, B, false));
        assert!(!compaction_wanted(20 * B, 19 * B, B, false));
        // A drive on a 6 GB card: 37 heaps holding 16 heaps' worth.
        assert!(compaction_wanted(37 * B, 16 * B, B, false));
        // Three heaps free of forty: under a quarter.
        assert!(!compaction_wanted(40 * B, 37 * B, B, false));
        // No heaps, or an allocator not made.
        assert!(!compaction_wanted(0, 0, B, false));
        assert!(!compaction_wanted(10 * B, 0, 0, false));
    }

    #[test]
    fn mem_tex_compact_lowers_the_trigger_only_when_asked() {
        const B: u64 = 64 << 20;
        // pc5-rcb minute 4: 1,919 MB of heaps, 431 MB free (22 %).
        let (heaps, taken) = (1919u64 << 20, 1488u64 << 20);
        assert!(!compaction_wanted_at(heaps, taken, B, false, None), "off: as before");
        assert!(compaction_wanted_at(heaps, taken, B, false, Some(10)));
        assert!(!compaction_wanted_at(heaps, taken, B, false, Some(24)), "22 % is under 24 %");
        // One heap's worth free is the allocator's slack: never moved for.
        assert!(!compaction_wanted_at(40 * B, 39 * B, B, true, Some(2)));
        // Under two heaps' worth: nothing, whatever the share.
        assert!(!compaction_wanted_at(10 * B, 8 * B + 1, B, false, Some(2)));
        assert!(compaction_wanted_at(10 * B, 8 * B, B, false, Some(2)));
        // What the stock rule takes it takes too.
        assert!(compaction_wanted_at(37 * B, 16 * B, B, false, Some(24)));
        assert!(!compaction_wanted_at(10 * B, 0, 0, true, Some(10)));
    }

    #[test]
    fn mem_tex_compact_parses_its_value() {
        assert_eq!(mem_compact_pct_of(None), None);
        for off in ["", "0", "off", "no", "false", "25", "1.5", "abc", "-5", "100"] {
            assert_eq!(mem_compact_pct_of(Some(off)), None, "{off}");
        }
        assert_eq!(mem_compact_pct_of(Some("1")), Some(MEM_COMPACT_DEFAULT_PCT));
        assert_eq!(mem_compact_pct_of(Some("on")), Some(MEM_COMPACT_DEFAULT_PCT));
        assert_eq!(mem_compact_pct_of(Some(" 12 ")), Some(12));
        assert_eq!(mem_compact_pct_of(Some("2")), Some(2));
        assert_eq!(mem_compact_pct_of(Some("24")), Some(24));
    }

    #[test]
    fn past_the_cards_target_the_slack_alone_decides() {
        const B: u64 = 32 << 20;
        // 31 heaps with 182 MB free: under a quarter, taken only when the card is over.
        let (heaps, taken) = (31 * B, 31 * B - (182 << 20));
        assert!(!compaction_wanted(heaps, taken, B, false));
        assert!(compaction_wanted(heaps, taken, B, true));
        // The allocator's own slack is never moved for.
        assert!(!compaction_wanted(40 * B, 38 * B, B, true));
        assert!(!compaction_wanted(10 * B, 0, 0, true));
    }

    #[test]
    fn small_cards_get_smaller_heaps() {
        assert_eq!(block_for(6 << 30), SMALL_CARD_BLOCK);
        assert_eq!(block_for(8 << 30), SMALL_CARD_BLOCK);
        assert_eq!(block_for(12 << 30), BLOCK);
        assert_eq!(block_for(0), BLOCK);
        assert_eq!(SMALL_CARD_BLOCK & 0xFFFF, 0);
    }

    use super::*;

    unsafe extern "C" {
        fn larp_d3d12ma_fail_growths(count: i32);
    }

    /// [`larp_d3d12ma_fail_growths`] counts for the whole process: the tests that use it one at a time.
    static GROWTHS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The shim's counts of its heaps grow a map and a list, which throw where
    /// memory is short: the shim answers a failure and gives the allocator's
    /// piece back, and nothing is thrown across to Rust (which would end the
    /// process). On WARP, which every Windows has.
    #[test]
    fn a_failed_growth_of_the_shims_counts_is_an_answer_and_gives_the_piece_back() {
        use windows::Win32::Foundation::E_OUTOFMEMORY;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::Graphics::Dxgi::CreateDXGIFactory1;
        let _one = GROWTHS.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: plain DXGI and D3D12 calls; the shim's on a device and
        // allocator made here, with pointers to live locals.
        unsafe {
            let Ok(adapter) = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) else {
                eprintln!("no WARP adapter: skipped");
                return;
            };
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).is_err() {
                eprintln!("no WARP device: skipped");
                return;
            }
            let device = device.expect("device");
            let mut heaps = std::ptr::null_mut();
            larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), SMALL_CARD_BLOCK, &mut heaps).ok().expect("allocator");
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let place = |texture: &mut *mut c_void| {
                let (mut bytes, mut how, mut saved) = (0, 0, 0);
                larp_d3d12ma_texture(heaps, device.as_raw(), &desc, D3D12_RESOURCE_STATE_COMMON.0, 1, texture, &mut bytes, &mut how, &mut saved)
            };
            let taken = || {
                let (mut all, mut taken) = (0, 0);
                larp_d3d12ma_bytes(heaps, &mut all, &mut taken);
                taken
            };

            // Both tries (on 4 KiB, then at the default alignment) fail to count their piece.
            larp_d3d12ma_fail_growths(2);
            let mut texture = std::ptr::null_mut();
            assert_eq!(place(&mut texture), E_OUTOFMEMORY);
            assert!(texture.is_null());
            assert_eq!(taken(), 0, "the allocator's piece is given back");

            // And the shim works on: no lock is left taken, nothing is counted twice.
            larp_d3d12ma_fail_growths(0);
            place(&mut texture).ok().expect("placed once memory is there");
            let texture = ID3D12Resource::from_raw(texture);
            assert!(taken() > 0);

            // The sparse heaps' list cannot grow: none is found, nothing is free.
            let (mut sparse, mut count, mut free) = ([0u64; 4], 7, 7);
            larp_d3d12ma_fail_growths(1);
            larp_d3d12ma_sparse(heaps, 1000, sparse.as_mut_ptr(), 4, &mut count, &mut free);
            assert_eq!((count, free), (0, 0));
            larp_d3d12ma_sparse(heaps, 1000, sparse.as_mut_ptr(), 4, &mut count, &mut free);
            assert_eq!(count, 1, "the heap the texture is in, once the list can grow");

            drop(texture);
            assert_eq!(taken(), 0);
        }
    }

    /// A move of a texture into a fuller heap, on WARP, in all its stages: where the new piece cannot
    /// be counted the move fails, the old texture stands and nothing stays taken; while old and new both
    /// live the pieces hold one texture more and the heaps not a byte (the peak of a move); the old one's
    /// end gives its piece back. Must fail: a move that makes a heap, or one that leaves a piece taken.
    #[test]
    fn a_move_holds_both_pieces_in_the_heaps_there_are_and_a_failed_one_leaves_the_old_texture() {
        use windows::Win32::Foundation::E_OUTOFMEMORY;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::Graphics::Dxgi::CreateDXGIFactory1;
        let _one = GROWTHS.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: plain DXGI and D3D12 calls; the shim's on a device and allocator made here, with
        // pointers to live locals.
        unsafe {
            let Ok(adapter) = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) else {
                eprintln!("no WARP adapter: skipped");
                return;
            };
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).is_err() {
                eprintln!("no WARP device: skipped");
                return;
            }
            let device = device.expect("device");
            let mut heaps = std::ptr::null_mut();
            larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), SMALL_CARD_BLOCK, &mut heaps).ok().expect("allocator");
            // 4 MiB each: eight to a heap of 32.
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 1024,
                Height: 1024,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let place = || {
                let (mut texture, mut bytes, mut how, mut saved) = (std::ptr::null_mut(), 0, 0, 0);
                larp_d3d12ma_texture(
                    heaps, device.as_raw(), &desc, D3D12_RESOURCE_STATE_COMMON.0, 1, &mut texture, &mut bytes, &mut how, &mut saved,
                )
                .ok()
                .expect("placed");
                (ID3D12Resource::from_raw(texture), bytes)
            };
            let sizes = || {
                let (mut all, mut taken) = (0, 0);
                larp_d3d12ma_bytes(heaps, &mut all, &mut taken);
                (all, taken)
            };
            let heap = |t: &ID3D12Resource| {
                let (mut heap, mut taken, mut size) = (0, 0, 0);
                larp_d3d12ma_where(heaps, t.as_raw(), &mut heap, &mut taken, &mut size);
                heap
            };
            let relocate = |old: &ID3D12Resource| {
                let (mut texture, mut bytes) = (std::ptr::null_mut(), 7);
                let made = larp_d3d12ma_relocate(heaps, device.as_raw(), old.as_raw(), D3D12_RESOURCE_STATE_COPY_DEST.0, &mut texture, &mut bytes);
                (made, texture, bytes)
            };
            let (first, size) = place();
            let mut full = vec![first];
            while heap(&full[full.len() - 1]) == heap(&full[0]) {
                full.push(place().0);
            }
            let lone = full.pop().expect("the second heap's first");
            assert_ne!(heap(&lone), heap(&full[0]));

            // No room in a fuller heap: refused, no heap made.
            let before = sizes();
            assert!(relocate(&lone).0.is_err());
            assert_eq!(sizes(), before);

            // Room for one: the count of the new piece fails.
            full.pop();
            let before = sizes();
            larp_d3d12ma_fail_growths(1);
            let (made, texture, bytes) = relocate(&lone);
            larp_d3d12ma_fail_growths(0);
            assert_eq!((made, texture.is_null(), bytes), (E_OUTOFMEMORY, true, 0));
            assert_eq!(sizes(), before, "nothing stays taken");
            assert_eq!(lone.GetDesc().Width, 1024, "the old texture stands");

            // And then it works: both live, the peak.
            let (made, texture, bytes) = relocate(&lone);
            made.ok().expect("moved");
            let moved = ID3D12Resource::from_raw(texture);
            assert_eq!((heap(&moved), bytes), (heap(&full[0]), size));
            assert_eq!(sizes(), (before.0, before.1 + size), "one piece more in the same heaps");
            drop(lone);
            assert_eq!(sizes().1, before.1, "the old piece is back");
            let (mut sparse, mut count, mut free) = ([0u64; 4], 0, 0);
            larp_d3d12ma_sparse(heaps, 1000, sparse.as_mut_ptr(), 4, &mut count, &mut free);
            assert_eq!((count, sparse[0]), (1, heap(&moved)), "the heap it left holds nothing");
        }
    }
}
