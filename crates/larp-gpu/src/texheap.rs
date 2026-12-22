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
    fn larp_d3d12ma_held(heaps: *mut c_void, heap: *mut u64, pool: *mut u32, taken: *mut u64, cap: u64, count: *mut u64);
    fn larp_d3d12ma_relocate(
        heaps: *mut c_void,
        device: *mut c_void,
        old: *mut c_void,
        holds: u64,
        state: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_pack(on: i32);
    fn larp_d3d12ma_release_idle(heaps: *mut c_void, idle_ms: u64) -> u64;
    fn larp_d3d12ma_heap_counts(counts: *mut u64);
    fn larp_d3d12ma_fill(heaps: *mut c_void, pool: u32, count: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_make_ahead(on: i32);
    fn larp_d3d12ma_heaps_made(made: *mut u32, microseconds: *mut u64, spares: *mut u32);
    fn larp_d3d12ma_spare(heaps: *mut c_void, pool: u32, keep: i32) -> HRESULT;
    fn larp_d3d12ma_spare_bytes(heaps: *mut c_void) -> u64;
}

/// The pools of the shim's (`d3d12ma/shim.cpp` `Heaps`).
const POOLS: u32 = 3;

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
            // (The launch's order of the heaps is in force from the first texture: [`asked`].)
            let _ = asked();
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
    let ahead = crate::texdrain::make_ahead();
    let mut slow = crate::slowcalls::within("CreatePlacedResource (texture allocator)");
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours.
    let made = unsafe {
        larp_d3d12ma_make_ahead(ahead.into());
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
    let heaps_before = HEAPS_HERE.get();
    note_heaps(allocator, ahead);
    slow.ended(|| {
        let (n, us) = HEAPS_HERE.get();
        // SAFETY: the caller's description, as above.
        let what = crate::slowcalls::resource(unsafe { &*desc }, "placed");
        let heaps = n.wrapping_sub(heaps_before.0);
        format!("{what}, {}, {heaps} heaps of {} made for it in {:.1} ms", crate::slowcalls::size(bytes), crate::slowcalls::size(block()), us.wrapping_sub(heaps_before.1) as f64 / 1e3)
    });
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

/// VRAM2, `LARP_RAM_TEX_HEAP_IDLE=<1..3600>` (seconds, off by default; live: the control port's
/// `tex_heap_idle`): a heap that has held no texture for that long goes back to the card.
///
/// What the allocator does by itself: a heap whose last piece is given back stays if its pool has no
/// other empty one, and goes at once if it has (`BlockVector::Free`). So never more than one empty
/// heap a pool waits, [`POOLS`] in all, and it waits until the next piece is given back: for good
/// where the title has stopped streaming. That one is the reserve a burst of streaming finds, and
/// with the switch it is kept while its pool is busy: it goes only once the pool has made no heap for
/// the same time (`Pool::LarpReleaseIdle`). The cost is one heap made again at the next burst, on the
/// thread that places the texture; [`text`] says what makings take. The spare heap a pool has with
/// `LARP_TEX_MAKE_AHEAD` goes by the same rule, and none is made in its place ([`spares`]) until the
/// pool takes a heap again.
///
/// Nothing on the card reads such a heap: a piece is given back by the end of the texture placed in
/// it, which comes once the submissions that name it have finished (module comment).
fn idle_secs_of(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse::<u64>().ok()).filter(|s| (1..=3600).contains(s)).unwrap_or(0)
}

/// `LARP_RAM_TEX_HEAP_PACK`: `1` or `on`.
fn pack_of(v: Option<&str>) -> bool {
    v.is_some_and(|v| matches!(v.trim(), "1" | "on"))
}

/// [`idle_secs_of`] and [`pack_of`] in force: the launch's at first, then the control port's.
struct Asked {
    idle_s: std::sync::atomic::AtomicU64,
    pack: std::sync::atomic::AtomicBool,
}

fn asked() -> &'static Asked {
    static ASKED: OnceLock<Asked> = OnceLock::new();
    ASKED.get_or_init(|| {
        let idle = idle_secs_of(std::env::var("LARP_RAM_TEX_HEAP_IDLE").ok().as_deref());
        let pack = pack_of(std::env::var("LARP_RAM_TEX_HEAP_PACK").ok().as_deref());
        if idle > 0 {
            tracing::info!(seconds = idle, "LARP_RAM_TEX_HEAP_IDLE: a texture heap empty this long goes back to the card");
        }
        if pack {
            tracing::info!("LARP_RAM_TEX_HEAP_PACK=1: streamed textures go to the fullest heap with room, where they leave the least free");
        }
        // SAFETY: a plain store of the shim's.
        unsafe { larp_d3d12ma_pack(pack.into()) };
        Asked { idle_s: std::sync::atomic::AtomicU64::new(idle), pack: std::sync::atomic::AtomicBool::new(pack) }
    })
}

/// The control port's `tex_heap_idle` (seconds, at most 3600; 0: off), for one-launch rotation
/// benches: the seconds before. From the next second.
pub fn set_tex_heap_idle_live(secs: u64) -> u64 {
    let was = asked().idle_s.swap(secs.min(3600), std::sync::atomic::Ordering::Relaxed);
    idle_thread();
    was
}

/// VRAM2, `LARP_RAM_TEX_HEAP_PACK=1` (off by default; live: the control port's `tex_heap_pack`): a
/// pool's heaps are looked at in the order of their free bytes, all of them sorted at each release
/// (the allocator sorts one step), and a piece is taken where it leaves the least free beside it.
///
/// (A heap is made only where no heap of the pool has room, with the switch and without: the
/// allocator looks at every one first.) What it changes is which heap drains: the sparse ones get no
/// new texture while a fuller one has room, so they empty sooner, and a compaction's move finds its
/// place in the fullest. On a made-up stream (`search_tests`) the heaps hold 2 to 3 % less.
///
/// What it was before.
pub fn set_tex_heap_pack_live(on: bool) -> bool {
    let was = asked().pack.swap(on, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: a plain store of the shim's.
    unsafe { larp_d3d12ma_pack(on.into()) };
    was
}

/// Bytes of empty heaps given back by [`idle_secs_of`]'s switch since the start, and how many times.
static IDLE_GIVEN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that gives the empty heaps back, started once the switch is found on: a release of a
/// heap is the graphics kernel's work, and no thread of a frame waits for it. It looks once a second
/// while the switch is on and ten times less often while it is off.
fn idle_thread() {
    use std::sync::atomic::Ordering::Relaxed;
    static STARTED: std::sync::Once = std::sync::Once::new();
    if asked().idle_s.load(Relaxed) == 0 {
        return;
    }
    STARTED.call_once(|| {
        let looks = || loop {
            let secs = asked().idle_s.load(Relaxed);
            if secs > 0
                && let Some(allocator) = ALLOCATOR.get()
            {
                // SAFETY: the allocator is live for the run.
                let bytes = unsafe { larp_d3d12ma_release_idle(allocator.0, secs * 1000) };
                if bytes > 0 {
                    IDLE_GIVEN[0].fetch_add(bytes, Relaxed);
                    IDLE_GIVEN[1].fetch_add(1, Relaxed);
                }
            }
            std::thread::sleep(std::time::Duration::from_secs(if secs > 0 { 1 } else { 10 }));
        };
        if let Err(e) = std::thread::Builder::new().name("larp-tex-idle".into()).spawn(looks) {
            tracing::warn!("LARP_RAM_TEX_HEAP_IDLE: no thread to give heaps back, they stay: {e}");
        }
    });
}

/// `LARP_VRAM_GOV` over the target: gives back the heaps that have held nothing for `idle_ms`, as
/// [`idle_secs_of`]'s switch does, on the calling thread (no frame's): their bytes.
pub(crate) fn give_back_empty(idle_ms: u64) -> u64 {
    // SAFETY: the allocator is live for the run.
    ALLOCATOR.get().map_or(0, |allocator| unsafe { larp_d3d12ma_release_idle(allocator.0, idle_ms) })
}

/// What a heap is counted under by the share of it taken (`larp_d3d12ma_fill`).
const FILL: [&str; 7] = ["empty", "to 10%", "to 25%", "to 50%", "to 75%", "to 90%", "over 90%"];

/// How full the pools' heaps are: for each the heaps and the bytes taken in them by [`FILL`].
type Fill = [([u64; FILL.len()], [u64; FILL.len()]); POOLS as usize];

/// The figures [`text`] says of a [`Fill`]: the heaps by [`FILL`] over the pools; the free bytes,
/// and those of them in heaps at most half full that hold something (a texture left in each keeps
/// them); and the fewest heaps that could hold the same, pool by pool.
fn fill_figures(fill: &Fill, block: u64) -> ([u64; FILL.len()], u64, u64, u64) {
    let (mut heaps, mut free, mut stranded, mut least) = ([0u64; FILL.len()], 0u64, 0u64, 0u64);
    for (count, taken) in fill {
        for i in 0..FILL.len() {
            heaps[i] += count[i];
            let left = (count[i] * block).saturating_sub(taken[i]);
            free += left;
            if (1..=3).contains(&i) {
                stranded += left;
            }
        }
        least += taken.iter().sum::<u64>().div_ceil(block.max(1));
    }
    (heaps, free, stranded, least)
}

/// For the card memory lines (`crate::vramcut::line`), in every build: how full the streamed
/// textures' heaps are, what could go, and what making and releasing heaps costs. Empty before the
/// first texture. A pass over the heaps.
pub(crate) fn text() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(allocator) = ALLOCATOR.get() else { return String::new() };
    let switches = asked();
    idle_thread();
    let mut fill: Fill = Default::default();
    let mut made = [0u64; 6];
    // SAFETY: the allocator is live for the run; the out pointers have the room the shim fills.
    let spare = unsafe {
        for (pool, (count, taken)) in fill.iter_mut().enumerate() {
            larp_d3d12ma_fill(allocator.0, pool as u32, count.as_mut_ptr(), taken.as_mut_ptr());
        }
        larp_d3d12ma_heap_counts(made.as_mut_ptr());
        larp_d3d12ma_spare_bytes(allocator.0)
    };
    let (heaps, free, stranded, least) = fill_figures(&fill, block());
    let all: u64 = heaps.iter().sum();
    let by: Vec<String> = FILL.iter().zip(heaps).filter(|(_, n)| *n > 0).map(|(name, n)| format!("{name} {n}")).collect();
    let ms = |us: u64| us as f64 / 1000.0;
    format!(
        "streamed textures' heaps {all} of {} MB ({}), {} MB of them free, {} MB of that in heaps at most half full; {least} \
         would hold the same ({} MB fewer); beside them {} MB spare (LARP_TEX_MAKE_AHEAD); made {} in {:.1} ms (slowest {:.1}), given back {} in {:.1} ms (slowest {:.1}); \
         empty ones given back idle {} MB in {} goes (LARP_RAM_TEX_HEAP_IDLE={}), fullest first {} (LARP_RAM_TEX_HEAP_PACK); {}",
        block() >> 20,
        by.join(", "),
        free >> 20,
        stranded >> 20,
        (all.saturating_sub(least) * block()) >> 20,
        spare >> 20,
        made[0],
        ms(made[1]),
        ms(made[2]),
        made[3],
        ms(made[4]),
        ms(made[5]),
        IDLE_GIVEN[0].load(Relaxed) >> 20,
        IDLE_GIVEN[1].load(Relaxed),
        switches.idle_s.load(Relaxed),
        if switches.pack.load(Relaxed) { "on" } else { "off" },
        crate::compact::drain_text(),
    )
}

thread_local! {
    /// The heaps this thread's textures had made for them, and the microseconds that took, since
    /// [`heaps_made_here`] asked last.
    static HEAPS_HERE: std::cell::Cell<(u32, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// The heaps made for this thread's textures since it asked last, and the microseconds that took.
pub(crate) fn heaps_made_here() -> (u32, u64) {
    HEAPS_HERE.take()
}

/// Counts what the texture this thread just placed did to the pools; with `ahead`
/// (`LARP_TEX_MAKE_AHEAD`) a pool that took a heap has its next one made by [`spares`]' thread.
fn note_heaps(allocator: &'static Allocator, ahead: bool) {
    let (mut made, mut us, mut spare) = (0u32, 0u64, 0u32);
    // SAFETY: the out pointers are ours.
    unsafe { larp_d3d12ma_heaps_made(&mut made, &mut us, &mut spare) };
    if made > 0 {
        let (n, before) = HEAPS_HERE.get();
        HEAPS_HERE.set((n + made, before + us));
        crate::texdrain::heaps_made(u64::from(made), us);
        crate::cardmem::governor::made(crate::cardmem::governor::Origin::Heaps, u64::from(made) * block());
    }
    if spare > 0 {
        crate::texdrain::spares_taken(u64::from(spare));
    }
    // (Told when the switch comes on too: a heap that empties is kept as a spare from then on, and
    // the thread gives it back when the card has no room.)
    static AHEAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let came_on = AHEAD.swap(ahead, std::sync::atomic::Ordering::Relaxed) != ahead;
    if ahead && (came_on || made + spare > 0) {
        spares(allocator);
    }
}

/// `LARP_TEX_MAKE_AHEAD`: has the thread `larp-tex-heaps` make the next heap of the pools that just
/// took one, while the card's budget allows a heap ([`crate::cardmem::may_grow`]). It looks again
/// each second, and gives the spare heaps back once the budget does not or the switch is off. Never
/// blocks.
fn spares(allocator: &'static Allocator) {
    use std::sync::mpsc::{RecvTimeoutError, SyncSender, sync_channel};
    static THREAD: OnceLock<Option<SyncSender<()>>> = OnceLock::new();
    let thread = THREAD.get_or_init(|| {
        let (send, receive) = sync_channel::<()>(1);
        let work = move || {
            crate::host::frame_thread();
            let mut holds = false;
            loop {
                if holds {
                    match receive.recv_timeout(std::time::Duration::from_secs(1)) {
                        Ok(()) | Err(RecvTimeoutError::Timeout) => {}
                        Err(RecvTimeoutError::Disconnected) => return,
                    }
                } else if receive.recv().is_err() {
                    return;
                }
                holds = false;
                for pool in 0..POOLS {
                    let keep = crate::texdrain::make_ahead() && crate::cardmem::may_grow(block());
                    let began = std::time::Instant::now();
                    // SAFETY: the allocator is live for the run.
                    let made = unsafe { larp_d3d12ma_spare(allocator.0, pool, keep.into()) };
                    // (S_FALSE: none wanted.)
                    if keep && made.0 == 0 {
                        crate::texdrain::spare_made(began.elapsed().as_micros() as u64);
                    }
                    holds |= keep;
                }
                // (None kept for want of room on the card: asked after again while the switch is on.)
                holds |= crate::texdrain::make_ahead();
            }
        };
        match std::thread::Builder::new().name("larp-tex-heaps".into()).spawn(work) {
            Ok(_) => Some(send),
            Err(e) => {
                tracing::warn!("placed textures: no thread to make heaps ahead, the textures' makers make them: {e}");
                None
            }
        }
    });
    if let Some(send) = thread {
        // (Full: it was told and has not looked yet.)
        let _ = send.try_send(());
    }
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
/// allocator's heaps (the rest are heaps of one texture; the spare ones of
/// `LARP_TEX_MAKE_AHEAD`, empty, are left out); `None` before the first
/// texture. A pass over the heaps: for a line, not a frame.
pub(crate) fn blocks() -> Option<[u64; 3]> {
    let allocator = ALLOCATOR.get()?;
    let (mut count, mut pooled, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe {
        larp_d3d12ma_blocks(allocator.0, &mut count, &mut pooled);
        larp_d3d12ma_bytes(allocator.0, &mut all, &mut taken);
        all = all.saturating_sub(larp_d3d12ma_spare_bytes(allocator.0));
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

/// A heap of the pools whose textures may be moved, and the bytes of the
/// pieces in it ([`held`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Held {
    pub(crate) heap: u64,
    pub(crate) pool: u32,
    pub(crate) taken: u64,
}

/// The heaps of the pools for textures that are no targets that hold
/// something, in no order; `None` before the first texture. Empty where the
/// pools have more than [`HELD_MOST`]. A pass over the heaps.
pub(crate) fn held() -> Option<Vec<Held>> {
    Some(held_of(ALLOCATOR.get()?.0))
}

/// The most heaps [`held`] tells of: 64 GB of them at 64 MB.
const HELD_MOST: usize = 1024;

fn held_of(allocator: *mut c_void) -> Vec<Held> {
    let (mut heaps, mut pools, mut taken) = ([0u64; HELD_MOST], [0u32; HELD_MOST], [0u64; HELD_MOST]);
    let mut count = 0u64;
    // SAFETY: the allocator is live; the arrays have room for the number
    // given, and the count is ours.
    unsafe {
        larp_d3d12ma_held(allocator, heaps.as_mut_ptr(), pools.as_mut_ptr(), taken.as_mut_ptr(), HELD_MOST as u64, &mut count)
    };
    (0..count as usize).map(|i| Held { heap: heaps[i], pool: pools[i], taken: taken[i] }).collect()
}

/// A texture like `old` (its description, in the copy-destination state),
/// placed in the free space of a heap that holds more than `old`'s heap: no
/// heap is made for it. (`old`'s heap counts as holding `holds` bytes at most:
/// what has left it already is counted there for a while.) `None` where there is no such room, or `old` was not
/// placed in a pool's heap. `old` is left as it is: the caller copies it into
/// the new texture and lets it go, and its heap empties with the last.
pub(crate) fn relocate(host: &crate::host::Host, old: &ID3D12Resource, holds: u64) -> Option<(ID3D12Resource, u64)> {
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
            holds,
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

/// The pools' heaps that hold nothing: the one each keeps for its next
/// textures. A pass over the heaps: for a line.
pub(crate) fn empty_heaps() -> u64 {
    let Some(allocator) = ALLOCATOR.get() else { return 0 };
    let (mut count, mut taken) = ([0u64; FILL.len()], [0u64; FILL.len()]);
    (0..POOLS)
        .map(|pool| {
            // SAFETY: the allocator is live for the run; the arrays have the room the shim fills.
            unsafe { larp_d3d12ma_fill(allocator.0, pool, count.as_mut_ptr(), taken.as_mut_ptr()) };
            count[0]
        })
        .sum()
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
        fn larp_d3d12ma_test_stream(
            block: u64,
            seed: u64,
            steps: u32,
            low: u64,
            high: u64,
            fullest: i32,
            strategy: u32,
            heaps: *mut u64,
            taken: *mut u64,
            made: *mut u64,
        );
    }

    /// A pool's heaps under a stream of textures (`test_shim.cpp`): the MB of its heaps and of the
    /// textures in them on average, and the heaps made.
    fn stream(seed: u64, fullest: bool, strategy: u32) -> (u64, u64, u64) {
        const STEPS: u32 = 60_000;
        let (mut heaps, mut taken, mut made) = (0, 0, 0);
        // SAFETY: a plain function of the shim's; no device is used; the out pointers are ours.
        unsafe {
            larp_d3d12ma_test_stream(
                64 << 20, seed, STEPS, 800 << 20, 1200 << 20, fullest.into(), strategy, &mut heaps, &mut taken, &mut made,
            );
        }
        let half = u64::from(STEPS / 2);
        (heaps * 64 / half, (taken / half) >> 20, made)
    }

    /// `LARP_RAM_TEX_HEAP_PACK` against the allocator's own order and fit, over the same streams of
    /// textures: as many bytes in heaps of fewer MB. Must fail where the two are the same (a switch
    /// that changes nothing).
    #[test]
    fn packed_heaps_hold_the_same_textures_in_fewer_megabytes() {
        let (mut stock, mut packed) = (0, 0);
        for seed in 1..=6u64 {
            let (heaps, taken, _) = stream(seed * 7919, false, 0);
            let (heaps_packed, taken_packed, _) = stream(seed * 7919, true, MIN_MEMORY);
            assert_eq!(taken, taken_packed, "the same stream");
            assert!(heaps_packed >= taken_packed);
            (stock, packed) = (stock + heaps, packed + heaps_packed);
        }
        println!("heaps on average: {} MB stock, {} MB packed", stock / 6, packed / 6);
        assert!(packed + 6 * 16 < stock, "{packed} against {stock}");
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

/// `LARP_SMALL_PRESCREEN` (upstream #527; off): whether a texture is asked of the device on 4 KiB
/// only where its largest level takes at most sixteen tiles of 4 KiB by the host's own rule,
/// instead of asking for every small texture and looking at the answer.
pub(crate) fn small_prescreen() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_SMALL_PRESCREEN"))
}

/// The textures the prescreen kept from being asked on 4 KiB (running total).
static NOT_ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `d3d12ma/shim.cpp` `on_4k`: whether the device is asked to place `desc` on 4 KiB. Always, with
/// [`small_prescreen`] off.
///
/// # Safety
/// A non-null pointer must reference a live, immutable descriptor for this call.
#[unsafe(no_mangle)]
unsafe extern "C" fn larp_mip0_fits_small(desc: *const D3D12_RESOURCE_DESC) -> i32 {
    // SAFETY: shim.cpp borrows the caller's descriptor for this synchronous call.
    let desc = unsafe { desc.as_ref() };
    let ask = asks_small(desc, small_prescreen());
    if !ask {
        let n = NOT_ASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n == 1 || n.is_power_of_two() && n >= 256 {
            tracing::info!(textures = n, "LARP_SMALL_PRESCREEN: small textures not asked on 4 KiB (running total)");
        }
    }
    i32::from(ask)
}

/// [`larp_mip0_fits_small`] with the switch as `on`.
fn asks_small(desc: Option<&D3D12_RESOURCE_DESC>, on: bool) -> bool {
    !on || desc.is_some_and(|d| mip0_fits_small(d) != 0)
}

fn mip0_fits_small(desc: &D3D12_RESOURCE_DESC) -> i32 {
    use windows::Win32::Graphics::Direct3D12::*;
    if desc.Alignment != 0
        || desc.SampleDesc.Count != 1
        || desc.Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN
        || (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 != 0
        || desc.Width == 0
        || desc.Height == 0
        || desc.DepthOrArraySize == 0
    {
        return 0;
    }
    let format = desc.Format.0 as u32;
    // Single-plane DXGI formats only. Exclude packed pairs, video and
    // console-only formats even where the copy path knows their byte size.
    if !matches!(format, 1..=4 | 9..=18 | 23..=39 | 41..=43 | 48..=54 | 56..=65 | 67 | 70..=99 | 115) {
        return 0;
    }
    let Some((bytes, block)) = crate::resource::element(format) else { return 0 };
    // D3D12MA GetSmallAlignmentTileShape, in storage units (4x4 blocks
    // for BC). Array slices have independent mip0 tiles; only volume
    // textures contribute depth. 1D block-compressed formats and
    // non-unit 1D heights are not eligible.
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && (block != 1 || desc.Height != 1) {
        return 0;
    }
    let (w, h, d) = match (desc.Dimension, bytes) {
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 1) => (4096, 1, 1),
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 2) => (2048, 1, 1),
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 4) => (1024, 1, 1),
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 8) => (512, 1, 1),
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 16) => (256, 1, 1),
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1) => (64, 64, 1),
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 2) => (64, 32, 1),
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 4) => (32, 32, 1),
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 8) => (32, 16, 1),
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 16) => (16, 16, 1),
        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, 1) => (16, 16, 16),
        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, 2) => (16, 16, 8),
        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, 4) => (16, 8, 8),
        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, 8) => (8, 8, 8),
        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, 16) => (8, 8, 4),
        _ => return 0,
    };
    let depth = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u64::from(desc.DepthOrArraySize)
    } else {
        1
    };
    let tiles = desc.Width.div_ceil(w * block)
        .checked_mul(u64::from(desc.Height).div_ceil(h * block))
        .and_then(|xy| xy.checked_mul(depth.div_ceil(d)));
    i32::from(tiles.is_some_and(|count| count <= 16))
}

#[cfg(test)]
mod tests {
    fn small_cases() -> impl Iterator<Item = (D3D12_RESOURCE_DESC, bool)> {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let base = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 128,
            Height: 128,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let volume = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            Format: DXGI_FORMAT_R10G10B10A2_UNORM,
            Width: 32,
            Height: 32,
            DepthOrArraySize: 32,
            ..base
        };
        let one_d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 2,
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            ..base
        };
        let mut cases = vec![
            (base, true),
            (D3D12_RESOURCE_DESC { Width: 32, Height: 32, ..base }, true),
            (D3D12_RESOURCE_DESC { Width: 129, ..base }, false),
            (D3D12_RESOURCE_DESC { Width: 64, Height: 64, DepthOrArraySize: 2, ..base }, true),
            (D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..base }, true),
            (D3D12_RESOURCE_DESC { Width: 129, DepthOrArraySize: 2, ..base }, false),
            (volume, false),
            (D3D12_RESOURCE_DESC { DepthOrArraySize: 16, ..volume }, true),
            (one_d, true),
            (D3D12_RESOURCE_DESC { Width: 4097, ..one_d }, false),
        ];
        for (format, width) in [
            (DXGI_FORMAT_BC1_UNORM, 512), (DXGI_FORMAT_BC4_UNORM, 512),
            (DXGI_FORMAT_BC2_UNORM, 256), (DXGI_FORMAT_BC3_UNORM, 256),
            (DXGI_FORMAT_BC5_UNORM, 256), (DXGI_FORMAT_BC6H_UF16, 256), (DXGI_FORMAT_BC7_UNORM, 256),
        ] {
            // Four tile rows. One more block starts a fifth column.
            let bc = D3D12_RESOURCE_DESC { Format: format, Width: width, Height: 256, ..base };
            cases.push((bc, true));
            cases.push((D3D12_RESOURCE_DESC { Width: width + 4, ..bc }, false));
        }
        cases.into_iter()
    }

    /// The switch's on path (and, where said, its off path): which textures are asked on 4 KiB.
    #[test]
    fn small_alignment_counts_whole_tiles() {
        assert!(!asks_small(None, true) && asks_small(None, false));
        for (desc, accepted) in small_cases() {
            assert_eq!(asks_small(Some(&desc), true), accepted, "{desc:?}");
            assert!(asks_small(Some(&desc), false), "off: every one is asked, as before");
            assert_eq!(mip0_fits_small(&desc) != 0, accepted, "{desc:?}");
        }
        let (mut desc, _) = small_cases().next().expect("RGBA control");
        desc.SampleDesc.Count = 4;
        assert_eq!(mip0_fits_small(&desc), 0);
        desc.SampleDesc.Count = 1;
        desc.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN;
        assert_eq!(mip0_fits_small(&desc), 0);
        {
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            };
            use windows::Win32::Graphics::Dxgi::Common::{
                DXGI_FORMAT_BC3_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
            };
            let valid_1d = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                MipLevels: 1,
                ..Default::default()
            };
            assert_eq!(mip0_fits_small(&valid_1d), 1);
            let bc_1d = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_BC3_UNORM, ..valid_1d };
            assert_eq!(mip0_fits_small(&bc_1d), 0);
            let bad_height_1d = D3D12_RESOURCE_DESC { Height: 2, ..valid_1d };
            assert_eq!(mip0_fits_small(&bad_height_1d), 0);
        }
    }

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

    #[test]
    fn the_heap_switches_are_off_unless_asked() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("-3"), Some("4000"), Some("x")] {
            assert_eq!(idle_secs_of(off), 0, "{off:?}");
            assert!(!pack_of(off), "{off:?}");
        }
        assert_eq!(idle_secs_of(Some(" 10 ")), 10);
        assert_eq!(idle_secs_of(Some("3600")), 3600);
        assert!(pack_of(Some("1")) && pack_of(Some(" on ")));
    }

    /// The line's figures of how full the heaps are. Must fail: free space of an empty heap counted
    /// with what single textures hold back, or the pools' textures put in one heap together.
    #[test]
    fn the_fill_says_what_is_free_what_is_stranded_and_how_few_heaps_would_do() {
        const B: u64 = 64 << 20;
        let mut fill: Fill = Default::default();
        // Pool 0: one empty, two with 4 MB each, one with 30 MB, two with 60 MB each.
        fill[0] = ([1, 2, 0, 1, 0, 0, 2], [0, 8 << 20, 0, 30 << 20, 0, 0, 120 << 20]);
        // Pool 2: one with 10 MB.
        fill[2] = ([0, 0, 1, 0, 0, 0, 0], [0, 0, 10 << 20, 0, 0, 0, 0]);
        let (heaps, free, stranded, least) = fill_figures(&fill, B);
        assert_eq!(heaps, [1, 2, 1, 1, 0, 0, 2]);
        assert_eq!(free >> 20, 7 * 64 - 168);
        assert_eq!(stranded >> 20, (2 * 64 - 8) + (64 - 30) + (64 - 10));
        // 158 MB in three heaps, 10 MB of another pool in one of its own.
        assert_eq!(least, 4);
        assert_eq!(fill_figures(&Default::default(), B), ([0; 7], 0, 0, 0));
    }

    /// A device on WARP, which every Windows has, the shim's allocator on it with heaps of
    /// [`SMALL_CARD_BLOCK`], and what the tests below ask of them.
    struct Warp {
        device: windows::Win32::Graphics::Direct3D12::ID3D12Device,
        heaps: *mut c_void,
    }

    impl Warp {
        fn new() -> Option<Self> {
            use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
            use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device};
            // SAFETY: plain DXGI and D3D12 calls; the out pointers are ours.
            unsafe {
                let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                    .and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>())
                    .ok()?;
                let mut device: Option<ID3D12Device> = None;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
                let device = device?;
                let mut heaps = std::ptr::null_mut();
                larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), SMALL_CARD_BLOCK, &mut heaps).ok().expect("allocator");
                Some(Self { device, heaps })
            }
        }

        /// A texture of `mb` MiB (4 or 16).
        fn place(&self, mb: u64) -> ID3D12Resource {
            use windows::Win32::Graphics::Direct3D12::*;
            use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
            let side = if mb == 16 { 2048 } else { 1024 };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: side,
                Height: side as u32,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let (mut texture, mut bytes, mut how, mut saved) = (std::ptr::null_mut(), 0, 0, 0);
            // SAFETY: live objects and locals; the reference the call gives is taken.
            unsafe {
                larp_d3d12ma_texture(
                    self.heaps,
                    self.device.as_raw(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON.0,
                    1,
                    &mut texture,
                    &mut bytes,
                    &mut how,
                    &mut saved,
                )
                .ok()
                .expect("placed");
                assert_eq!(bytes, mb << 20);
                ID3D12Resource::from_raw(texture)
            }
        }

        fn heap(&self, texture: &ID3D12Resource) -> u64 {
            let (mut heap, mut taken, mut size) = (0, 0, 0);
            // SAFETY: live objects; the out pointers are ours.
            unsafe { larp_d3d12ma_where(self.heaps, texture.as_raw(), &mut heap, &mut taken, &mut size) };
            heap
        }

        /// The pool of textures that are no targets: its heaps by [`FILL`].
        fn fill(&self) -> [u64; 7] {
            let (mut count, mut taken) = ([0; 7], [0; 7]);
            // SAFETY: live objects; the arrays have the shim's seven places.
            unsafe { larp_d3d12ma_fill(self.heaps, 0, count.as_mut_ptr(), taken.as_mut_ptr()) };
            count
        }

        fn release_idle(&self, ms: u64) -> u64 {
            // SAFETY: live objects.
            unsafe { larp_d3d12ma_release_idle(self.heaps, ms) }
        }
    }

    /// What [`held`] tells of the heaps: each one that holds something, with the bytes in it, as the
    /// pieces come and go. Must fail: the empty heap the allocator keeps told of too.
    #[test]
    fn each_heap_is_told_of_with_what_it_holds() {
        let _one = GROWTHS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(warp) = Warp::new() else {
            eprintln!("no WARP device: skipped");
            return;
        };
        let told = || {
            let mut heaps = held_of(warp.heaps);
            heaps.sort_unstable_by_key(|h| h.taken);
            heaps
        };
        assert_eq!(told(), []);
        let large = [warp.place(16), warp.place(16)];
        let small = warp.place(4);
        let [one, other] = [warp.heap(&small), warp.heap(&large[0])];
        assert_ne!(one, other);
        assert_eq!(told(), [Held { heap: one, pool: 0, taken: 4 << 20 }, Held { heap: other, pool: 0, taken: 32 << 20 }]);
        drop(small);
        assert_eq!(told(), [Held { heap: other, pool: 0, taken: 32 << 20 }]);
        drop(large);
        assert_eq!(told(), []);
    }

    /// `LARP_RAM_TEX_HEAP_IDLE`: the empty heap the allocator keeps (without the switch, for good)
    /// goes once it has been empty for the time asked, not before; one that holds a texture never
    /// goes; and the next texture has a heap made for it. Must fail: a release that looks at no time,
    /// or at no texture.
    #[test]
    fn an_empty_heap_goes_back_after_its_time_and_one_in_use_never() {
        let _one = GROWTHS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(warp) = Warp::new() else {
            eprintln!("no WARP device: skipped");
            return;
        };
        let texture = warp.place(4);
        assert_eq!(warp.fill(), [0, 0, 1, 0, 0, 0, 0], "4 of 32 MB");
        assert_eq!(warp.release_idle(0), 0, "a heap with a texture stays");
        assert_eq!(warp.heap(&texture), warp.heap(&warp.place(4)), "and serves the next");
        drop(texture);
        assert_eq!(warp.fill(), [1, 0, 0, 0, 0, 0, 0], "the allocator keeps it");
        assert_eq!(warp.release_idle(60_000), 0, "empty, and made, a moment ago");
        assert_eq!(warp.fill()[0], 1);
        assert_eq!(warp.release_idle(0), SMALL_CARD_BLOCK);
        assert_eq!(warp.fill(), [0; 7]);
        assert_eq!(warp.release_idle(0), 0, "once");
        let mut counts = [0u64; 6];
        // SAFETY: the array has the shim's six places.
        unsafe { larp_d3d12ma_heap_counts(counts.as_mut_ptr()) };
        assert!(counts[0] >= 1 && counts[3] >= 1 && counts[1] >= counts[2] && counts[4] >= counts[5], "{counts:?}");
        let again = warp.place(4);
        assert_eq!(warp.fill(), [0, 0, 1, 0, 0, 0, 0]);
        // Two emptied: the allocator lets the second go itself, and the one left is counted right.
        let full: Vec<_> = (0..8).map(|_| warp.place(4)).collect();
        assert_eq!(warp.fill().iter().sum::<u64>(), 2);
        drop((again, full));
        assert_eq!(warp.fill(), [1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(warp.release_idle(0), SMALL_CARD_BLOCK);
    }

    /// `LARP_RAM_TEX_HEAP_IDLE` beside `LARP_TEX_MAKE_AHEAD`: the spare heap is an empty one too. It
    /// goes after its time, and none is made in its place until the pool takes a heap again. Must
    /// fail: a release that leaves the spare, and one after which its thread makes the next at once.
    #[test]
    fn the_spare_heap_goes_back_idle_and_is_not_made_again_until_the_pool_grows() {
        struct Off;
        impl Drop for Off {
            fn drop(&mut self) {
                // SAFETY: a plain store of the shim's.
                unsafe { larp_d3d12ma_make_ahead(0) };
            }
        }
        // (`S_OK`, `S_FALSE`)
        let (made, none_wanted) = (0, 1);
        let _one = GROWTHS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(warp) = Warp::new() else {
            eprintln!("no WARP device: skipped");
            return;
        };
        let _off = Off;
        // SAFETY: a plain store of the shim's.
        unsafe { larp_d3d12ma_make_ahead(1) };
        // SAFETY: live objects.
        let keep_spare = || unsafe { larp_d3d12ma_spare(warp.heaps, 0, 1) }.0;
        // SAFETY: live objects.
        let spare = || unsafe { larp_d3d12ma_spare_bytes(warp.heaps) };
        let mut held: Vec<_> = (0..8).map(|_| warp.place(4)).collect();
        assert_eq!((keep_spare(), spare()), (made, SMALL_CARD_BLOCK));
        assert_eq!(warp.release_idle(60_000), 0, "made a moment ago");
        assert_eq!(spare(), SMALL_CARD_BLOCK);
        held.push(warp.place(4));
        assert_eq!(spare(), 0, "taken: the first heap is full");
        assert_eq!(keep_spare(), made);
        assert_eq!(warp.release_idle(0), SMALL_CARD_BLOCK, "the spare; both heaps hold textures");
        assert_eq!((keep_spare(), spare()), (none_wanted, 0), "no other in its place");
        held.extend((0..8).map(|_| warp.place(4)));
        assert_eq!((keep_spare(), spare()), (made, SMALL_CARD_BLOCK), "the pool took a third heap");
        drop(held);
        assert_eq!((warp.fill(), spare()), ([1, 0, 0, 0, 0, 0, 0], SMALL_CARD_BLOCK));
        assert_eq!(warp.release_idle(0), 2 * SMALL_CARD_BLOCK, "the empty one and the spare");
        assert_eq!((warp.fill(), spare(), keep_spare()), ([0; 7], 0, none_wanted));
    }

    /// `LARP_RAM_TEX_HEAP_PACK` on the allocator itself: a heap that lets a large texture go is behind
    /// all the fuller ones at once, so the next textures go to those. Off, as released: it moves one
    /// place and takes the second texture, though two fuller heaps have room. Both ways must differ.
    #[test]
    fn with_the_switch_the_fullest_heap_with_room_takes_the_next_texture() {
        let _one = GROWTHS.lock().unwrap_or_else(|e| e.into_inner());
        let run = |pack: bool| {
            let warp = Warp::new()?;
            // SAFETY: a plain store of the shim's, put back below.
            unsafe { larp_d3d12ma_pack(pack.into()) };
            // One heap of a 16 MB texture and four of 4 MB, three of eight of 4 MB with one let go.
            let large = warp.place(16);
            let mut rest: Vec<_> = (0..4).map(|_| warp.place(4)).collect();
            let sparse = warp.heap(&large);
            let mut holes = Vec::new();
            for _ in 0..3 {
                holes.push(warp.place(4));
                rest.extend((0..7).map(|_| warp.place(4)));
            }
            drop(holes);
            drop(large);
            let next: Vec<_> = (0..4).map(|_| warp.place(4)).collect();
            let into: Vec<bool> = next.iter().map(|t| warp.heap(t) == sparse).collect();
            // SAFETY: as above.
            unsafe { larp_d3d12ma_pack(0) };
            Some(into)
        };
        let (Some(off), Some(on)) = (run(false), run(true)) else {
            eprintln!("no WARP device: skipped");
            return;
        };
        assert_eq!(on, [false, false, false, true], "the three holes first, then the sparse heap");
        assert_eq!(off, [false, true, true, true], "as released: one step of the sort");
    }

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
            let relocate_of = |old: &ID3D12Resource, holds: u64| {
                let (mut texture, mut bytes) = (std::ptr::null_mut(), 7);
                let made = larp_d3d12ma_relocate(heaps, device.as_raw(), old.as_raw(), holds, D3D12_RESOURCE_STATE_COPY_DEST.0, &mut texture, &mut bytes);
                (made, texture, bytes)
            };
            let relocate = |old: &ID3D12Resource| relocate_of(old, u64::MAX);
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

            // Out of a full heap into one with three: refused, but not once the others have left the full
            // one for all it is counted with.
            let three = [place().0, place().0, place().0];
            assert!(three.iter().all(|t| heap(t) != heap(&full[0])));
            for holds in [u64::MAX, 4 * size] {
                assert!(relocate_of(&full[0], holds).0.is_err());
            }
            let (made, texture, _) = relocate_of(&full[0], 3 * size);
            made.ok().expect("moved");
            assert_eq!(heap(&ID3D12Resource::from_raw(texture)), heap(&three[0]));
        }
    }
}
