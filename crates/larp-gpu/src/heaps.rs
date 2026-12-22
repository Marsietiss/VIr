//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), a list's indirect arguments, and buffer objects'
//! uploaded copies, whose every byte of the object goes up before their
//! first use (`crate::shadow`'s `Shadow::uploaded_copy`). Other host copies
//! of title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers: made and let go every frame, they would
//! otherwise make and release a heap at the boundary, also while the card's
//! use is past the layer's target, where it stays on a small card. So
//! memory the reserved buffers give back is the card's again, but for one
//! heap. A heap's number stays its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;

/// The piece a buffer of `size` bytes of `kind` takes (whole 64 KiB
/// steps); `None` where it is larger than [`most`] (the caller commits it).
fn piece_len(kind: Kind, size: u64) -> Option<u64> {
    let len = size.max(1).next_multiple_of(STEP);
    (len <= most(kind)).then_some(len)
}

/// LARP-RAM-CUT-1 (D87): `LARP_RAM_PC_HEAP_MB=<n>` makes the heaps of the
/// kinds in the PC's memory (upload, read-back, shared) `n` MiB (4..=128)
/// instead of [`HEAP`]. Each such heap is a graphics kernel allocation the
/// runtime maps into the process (the count's "D3D12Core mapped" row); its
/// pages stay resident while it lives, whatever its pieces use: the 12-11
/// ram-cap walk named 128 MB rows made by the mip level read-back
/// (`Host::read_now`) and by ray tracing's compacted sizes (a few KB used).
/// Smaller heaps empty and go back sooner. Unset: [`HEAP`], the old path.
fn pc_heap_of(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&n| n != 0)
        .map_or(HEAP, |n| n.clamp(4, HEAP >> 20) << 20)
}

fn pc_heap() -> u64 {
    static LEN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LEN.get_or_init(|| pc_heap_of(std::env::var("LARP_RAM_PC_HEAP_MB").ok().as_deref()))
}

/// The least `LARP_CARD_HEAP_MB` takes; under it, clamped (the most is [`HEAP`]).
const CARD_HEAP_MIN_MB: u64 = 16;

/// FORK-PORTS-2 (vfrcp 68f8ea3, larpcity/larp#5100, Koscheiles' review):
/// `LARP_CARD_HEAP_MB=<n>` makes the card's buffer heaps ([`Kind::Card`])
/// `n` MiB (16..=128, clamped with a warning) instead of [`HEAP`], and their
/// largest piece `min(MOST, heap / 2)`, so that two of the largest fit one
/// heap; larger buffers are committed, as before. The other kinds keep
/// theirs ([`pc_heap`]). Smaller heaps leave less of the card's memory in a
/// last heap mostly empty. Returns the heap and largest piece, `None` unset
/// or empty (the old path), and a warning to say: `None` for a value that is
/// not a whole number of MiB above 0, the sizes clamped for one out of range.
fn card_heap_of(v: Option<&str>) -> (Option<(u64, u64)>, Option<String>) {
    let Some(v) = v.map(str::trim).filter(|v| !v.is_empty()) else {
        return (None, None);
    };
    let mb = match v.parse::<u64>() {
        Ok(mb) if mb != 0 => mb,
        _ => {
            let why = format!("LARP_CARD_HEAP_MB: {v:?} is not a whole number of MiB above 0; the card's heaps keep {} MiB (the default)", HEAP >> 20);
            return (None, Some(why));
        }
    };
    let clamped = mb.clamp(CARD_HEAP_MIN_MB, HEAP >> 20);
    let why = (clamped != mb).then(|| {
        format!("LARP_CARD_HEAP_MB: {mb} is out of {CARD_HEAP_MIN_MB}..={} MiB; {clamped} MiB taken", HEAP >> 20)
    });
    let heap = clamped << 20;
    (Some((heap, MOST.min(heap / 2))), why)
}

/// [`card_heap_of`] of `LARP_CARD_HEAP_MB`, read once; what is in force said once.
fn card_heap() -> Option<(u64, u64)> {
    static SIZES: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    *SIZES.get_or_init(|| {
        let (sizes, why) = card_heap_of(std::env::var("LARP_CARD_HEAP_MB").ok().as_deref());
        if let Some(why) = why {
            tracing::warn!("{why}");
        }
        if let Some((heap, most)) = sizes {
            tracing::info!(
                "placed buffers: the card's heaps {} MiB each, the largest piece {} MiB (LARP_CARD_HEAP_MB; default {} and {} MiB)",
                heap >> 20,
                most as f64 / f64::from(1u32 << 20),
                HEAP >> 20,
                MOST >> 20
            );
        }
        sizes
    })
}

/// A heap's size for `kind`: on the card [`HEAP`] (or `LARP_CARD_HEAP_MB`'s,
/// [`card_heap`]), [`pc_heap`] in the PC.
pub(crate) fn heap_len(kind: Kind) -> u64 {
    heap_len_with(kind, card_heap().or_else(small_card_heap), pc_heap())
}

/// [`heap_len`] with the switches' sizes given (`card`: [`card_heap`]'s).
fn heap_len_with(kind: Kind, card: Option<(u64, u64)>, pc: u64) -> u64 {
    match kind {
        Kind::Card => card.map_or(HEAP, |(heap, _)| heap),
        Kind::CardTilesFixed => FIXED_TILE_HEAP,
        _ if kind.tiles() => TILE_HEAP,
        _ => pc,
    }
}

/// The largest piece of a heap of `kind`: [`MOST`], or the whole heap where
/// that is smaller; on the card with `LARP_CARD_HEAP_MB`, [`card_heap`]'s.
pub(crate) fn most(kind: Kind) -> u64 {
    most_with(kind, card_heap().or_else(small_card_heap), pc_heap())
}

/// [`most`] with the switches' sizes given.
fn most_with(kind: Kind, card: Option<(u64, u64)>, pc: u64) -> u64 {
    match card {
        Some((_, most)) if kind == Kind::Card => most,
        _ => MOST.min(heap_len_with(kind, card, pc)),
    }
}

/// LARP-RAM-CUT-1 (D87): `LARP_RAM_PC_SPARE=0`: the kinds in the PC's memory
/// keep no spare empty heap (the card's keeps its own); an empty one goes
/// back at once. Unset or any other value: one spare each, the old path.
fn pc_no_spare_of(v: Option<&str>) -> bool {
    v.is_some_and(|v| v.trim() == "0")
}

fn pc_no_spare() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pc_no_spare_of(std::env::var("LARP_RAM_PC_SPARE").ok().as_deref()))
}

/// The most empty heaps `LARP_PC_HEAP_KEEP` keeps of one PC kind.
const PC_KEEP_MOST: usize = 16;

/// MEM-PRO2: `LARP_PC_HEAP_KEEP=<n>` (1..=16; unset or 0: off, the old
/// path): each of the PC's kinds (upload, read-back, shared) keeps up to
/// `n` empty heaps for its next pieces instead of one (or none with
/// `LARP_RAM_PC_SPARE=0`), also through a trim on paging; an empty heap
/// past `n` goes as before. pc5-rvt (int40, PC heaps of 16 MiB, no spare)
/// released 19,339 upload heaps in 4 minutes (309 GB made and freed), and
/// the count's "D3D12Core mapped" row held 2.2-3.4 GB resident from the
/// texture feed's `make_upload` with 320 MB of upload heaps alive: memory
/// the system keeps for allocations made and freed at that rate. Heaps
/// kept are taken again before a new one is made (the fullest first, an
/// empty one last), so the kind stops making and freeing them. Takes
/// precedence over `LARP_RAM_PC_SPARE=0`; the card's kinds keep their rule.
fn pc_keep_of(v: Option<&str>) -> usize {
    v.and_then(|v| v.trim().parse::<usize>().ok()).map_or(0, |n| n.min(PC_KEEP_MOST))
}

pub(crate) fn pc_keep() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let n = pc_keep_of(std::env::var("LARP_PC_HEAP_KEEP").ok().as_deref());
        if n != 0 {
            tracing::info!(keep = n, heap_mb = pc_heap() >> 20, "MEM-PRO2 LARP_PC_HEAP_KEEP on: each PC heap kind keeps up to {n} empty heaps for reuse");
        }
        n
    })
}

/// [`releases`] under `LARP_PC_HEAP_KEEP` (pure): an emptied heap goes only
/// when `keep` other empty heaps of its kind stay.
fn releases_keep(empty: bool, others_empty: usize, keep: usize) -> bool {
    empty && others_empty >= keep
}

/// A heap's size on a card with under [`SMALL_CARD`] of its own memory. A
/// heap goes back only when every piece of it is free, and the buffers a
/// frame makes come and go a few megabytes at a time: on a 6 GB card in a
/// drive the card's heaps of placed buffers held 380 MB free, with the card
/// past its budget. Half the size lets a heap empty sooner, and the spare
/// kept empty is half as large. Still twice [`MOST`].
const SMALL_CARD_HEAP: u64 = 64 << 20;
const SMALL_CARD: u64 = 10 << 30;

/// The heap size for a card of `dedicated` bytes of its own memory (0:
/// unknown).
fn heap_size_for(dedicated: u64) -> u64 {
    if dedicated != 0 && dedicated < SMALL_CARD { SMALL_CARD_HEAP } else { HEAP }
}

/// The card's heaps' size on this card ([`heap_size_for`]) with
/// `LARP_CHUNK_COMPACT`, by the adapter's memory once the host is made;
/// `None` without the switch, or where it is [`HEAP`] anyway.
fn small_card_heap() -> Option<(u64, u64)> {
    static SMALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since 21 Dec, `0` turns it off. (Unit tests: asked for only, as their piece
    // sizes were written for the large heaps.)
    #[cfg(test)]
    let asked = || larp_core::switch::on("LARP_CARD_HEAP_32");
    #[cfg(not(test))]
    let asked = || larp_core::switch::on_unless_off("LARP_CARD_HEAP_32");
    if *SMALL.get_or_init(asked) {
        return Some((32 << 20, MOST.min(16 << 20)));
    }
    if !crate::compact::chunks() {
        return None;
    }
    static SIZE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    // Before the host is made the default, not kept (no heap is made without one).
    let size = match SIZE.get() {
        Some(&size) => size,
        None => {
            let host = crate::host::host_if_initialized()?;
            *SIZE.get_or_init(|| heap_size_for(host.adapter_memory()))
        }
    };
    (size != HEAP).then_some((size, MOST.min(size / 2)))
}

/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
    /// The card's memory for [`Tiles`] only: chunks of reserved buffers
    /// (`crate::sparse`), apart from the buffers a frame makes and lets go.
    /// In the card's heaps with them, a 6 GB card's chunks given back sat
    /// among frame buffers that kept every heap in use: 730-830 MB free in
    /// the layer's heaps with the card past its budget. Chunks of one size
    /// in heaps of their own fill the fullest first and empty the rest.
    CardTiles = 4,
    /// [`Kind::CardTiles`] for chunks that never move (`crate::sparse`: the
    /// structures' and the positions' pool's). Among the chunks that move,
    /// they kept the heaps they lay in from emptying: the moves stopped with
    /// 248 MB free in 43 chunk heaps on a 6 GB card.
    CardTilesFixed = 5,
}

/// A heap's size for [`Kind::CardTiles`]. Chunks are let go in no order a
/// heap can follow and none can move (their buffers' addresses are the
/// title's), so a heap goes back only once its last chunk does: at 64 MiB
/// a 6 GB card held 17 such heaps with 360-540 MB of them free. Sixteen
/// chunks of 1 MiB (`crate::pieces`, ray tracing's positions' pool) a heap
/// empty far sooner; a creation of one is a small driver call, and the
/// spare kept empty is 16 MiB.
const TILE_HEAP: u64 = 16 << 20;

/// A heap's size for [`Kind::CardTilesFixed`]. Their chunks are the structures' single tiles
/// (`crate::rt` `BLOCK_CHUNK`) and the positions' pool's 1 MiB, let go in no order and never
/// moved: a heap of [`TILE_HEAP`] held 256 such tiles and seldom emptied, and a 6 GB card kept
/// 13 of them with 125-145 MB free after the world loaded. Heaps of a quarter the size empty
/// four times as often for the same spread of chunks.
const FIXED_TILE_HEAP: u64 = 4 << 20;

/// How many [`Kind`]s there are.
const KINDS: usize = 6;

/// [`Kind::on_card`] of a kind's number.
fn number_on_card(kind: usize) -> bool {
    kind == Kind::Card as usize || kind == Kind::CardTiles as usize || kind == Kind::CardTilesFixed as usize
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self.on_card() { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }

    /// Whether its heaps are in the card's own memory.
    fn on_card(self) -> bool {
        matches!(self, Kind::Card | Kind::CardTiles | Kind::CardTilesFixed)
    }

    /// Whether its heaps are chunk heaps ([`TILE_HEAP`], [`FIXED_TILE_HEAP`]).
    fn tiles(self) -> bool {
        matches!(self, Kind::CardTiles | Kind::CardTilesFixed)
    }
}

struct Heap<T = ID3D12Heap> {
    heap: T,
    free: Free,
    /// Its size ([`heap_len`] when it was made).
    size: u64,
    /// When a piece was last taken from it (or it was made): a trim on
    /// paging releases a spare only once it has stood unused
    /// [`SPARE_IDLE`] (STREAM-HELP-2).
    taken_at: Instant,
}

impl<T> Heap<T> {
    fn empty(&self) -> bool {
        self.free.empty(self.size)
    }
}

/// A heap's free pieces, apart from the heap (no device needed to test them).
struct Free {
    /// Offset to length, none touching another.
    pieces: BTreeMap<u64, u64>,
    /// Their bytes.
    bytes: u64,
}

impl Free {
    /// A new heap of `size` bytes whose first piece, `len` bytes at 0, is taken.
    fn first_taken(size: u64, len: u64) -> Free {
        let mut pieces = BTreeMap::new();
        if size > len {
            pieces.insert(len, size - len);
        }
        Free {
            pieces,
            bytes: size - len,
        }
    }

    /// The first free piece at least `len` long: its offset and length.
    fn fit(&self, len: u64) -> Option<(u64, u64)> {
        self.pieces
            .iter()
            .find(|&(_, &n)| n >= len)
            .map(|(&at, &n)| (at, n))
    }

    /// `len` bytes taken from the front of the free piece of `n` at `at` ([`Free::fit`]'s).
    fn take(&mut self, at: u64, n: u64, len: u64) {
        self.pieces.remove(&at);
        if n > len {
            self.pieces.insert(at + len, n - len);
        }
        self.bytes -= len;
    }

    /// A piece free again: joined with the free pieces beside it.
    fn give_back(&mut self, mut at: u64, mut len: u64) {
        self.bytes += len;
        if let Some((&before, &n)) = self.pieces.range(..at).next_back()
            && before + n == at
        {
            self.pieces.remove(&before);
            at = before;
            len += n;
        }
        if let Some(&n) = self.pieces.get(&(at + len)) {
            self.pieces.remove(&(at + len));
            len += n;
        }
        self.pieces.insert(at, len);
    }

    /// Every piece of a heap of `size` bytes is free.
    fn empty(&self, size: u64) -> bool {
        self.bytes == size
    }
}

/// Give memory pressure time to ease before another 128 MiB allocation.
const HEAP_RETRY_DELAY: Duration = Duration::from_secs(1);

enum HeapCreation {
    Ready(u64),
    Cooling(u64, Instant),
    Retrying(u64),
    Refused,
}

#[derive(Debug, PartialEq, Eq)]
enum CreationNotice {
    OutOfMemory,
    Refused,
}

impl HeapCreation {
    /// Open one retry after the cooldown. The caller holds the pool lock.
    fn begin(&mut self, now: impl FnOnce() -> Instant) -> Option<u64> {
        match *self {
            Self::Ready(epoch) => Some(epoch),
            Self::Cooling(epoch, until) if now() >= until => {
                *self = Self::Retrying(epoch);
                Some(epoch)
            }
            _ => None,
        }
    }

    fn failed(
        &mut self,
        attempt: u64,
        error: Option<HRESULT>,
        now: impl FnOnce() -> Instant,
    ) -> Option<CreationNotice> {
        if matches!(self, Self::Refused) {
            return None;
        }
        if error != Some(HRESULT(crate::object::E_OUTOFMEMORY)) {
            *self = Self::Refused;
            return Some(CreationNotice::Refused);
        }
        let notice = match *self {
            Self::Ready(epoch) if epoch == attempt => Some(CreationNotice::OutOfMemory),
            Self::Retrying(epoch) if epoch == attempt => None,
            _ => return None,
        };
        // A new epoch leaves outstanding allocations unable to move the
        // deadline or reopen creation, whichever order they finish in.
        *self = Self::Cooling(attempt.wrapping_add(1), now() + HEAP_RETRY_DELAY);
        notice
    }

    fn succeeded(&mut self, attempt: u64) -> bool {
        if matches!(*self, Self::Retrying(epoch) if epoch == attempt) {
            *self = Self::Ready(attempt);
            true
        } else {
            false
        }
    }
}

struct Pool<T = ID3D12Heap> {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap<T>>>,
    creation: HeapCreation,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
enum HeapRequest<T> {
    Existing(T, usize, u64),
    Grow(u64),
}

impl<T: Clone> Pool<T> {
    /// Take an existing fit before consulting the growth cooldown.
    fn request(&mut self, len: u64, now: impl FnOnce() -> Instant) -> Option<HeapRequest<T>> {
        if let Some((heap, i, at)) = self.cut(len) {
            return Some(HeapRequest::Existing(heap, i, at));
        }
        self.creation.begin(now).map(HeapRequest::Grow)
    }

    /// A piece of `len` bytes from the fullest heap that has room; no heap is made.
    fn cut(&mut self, len: u64) -> Option<(T, usize, u64)> {
        let fullest = self
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| {
                let h = h.as_ref()?;
                let (at, n) = h.free.fit(len)?;
                Some((h.free.bytes, i, at, n))
            })
            .min_by_key(|&(free, ..)| free);
        if let Some((_, i, at, n)) = fullest
            && let Some(h) = self.heaps[i].as_mut()
        {
            h.free.take(at, n, len);
            h.taken_at = Instant::now();
            return Some((h.heap.clone(), i, at));
        }
        None
    }
}

static POOLS: Mutex<[Pool; KINDS]> = Mutex::new(
    [const { Pool { heaps: Vec::new(), creation: HeapCreation::Ready(0) } }; KINDS],
);

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn pools() -> std::sync::MutexGuard<'static, [Pool; KINDS]> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// [`Pool::cut`] of a card heap that is there, without a wait for the lock.
fn try_cut_card<T: Clone>(pools: &Mutex<[Pool<T>; KINDS]>, len: u64) -> Option<(T, usize, u64)> {
    let mut pools = match pools.try_lock() {
        Ok(pools) => pools,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    pools[Kind::Card as usize].cut(len)
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room.
///
/// `POOLS` protects the table only: the heap is made with no lock held, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before. Two takes short of room at once can make a heap each.
/// Out of memory pauses growth of that kind and admits one retry at a time.
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let attempt = match pools()[kind as usize].request(len, Instant::now)? {
        HeapRequest::Existing(heap, number, at) => return Some((heap, number, at)),
        HeapRequest::Grow(attempt) => attempt,
    };
    let size = heap_len(kind);
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: match kind {
            Kind::Card | Kind::CardTiles | Kind::CardTilesFixed => {
                D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
            }
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = crate::slowcalls::named("CreateHeap", || crate::slowcalls::size(desc.SizeInBytes) + " of placed buffers", || unsafe { device.CreateHeap(&desc, &mut heap) });
    let Some(heap) = made.as_ref().ok().and(heap) else {
        let error = made.err().map(|err| err.code());
        let notice = pools()[kind as usize].creation.failed(attempt, error, Instant::now);
        match notice {
            Some(CreationNotice::OutOfMemory) => tracing::warn!(
                kind = kind as usize,
                cooldown = ?HEAP_RETRY_DELAY,
                "out of memory creating a heap for placed buffers; pausing heap creation of this kind"
            ),
            Some(CreationNotice::Refused) => tracing::warn!(
                kind = kind as usize,
                ?error,
                "no heap for placed buffers; disabling heap creation of this kind"
            ),
            None => (),
        }
        return None;
    };
    crate::made::at("heap of placed buffers", size);
    HEAPS_MADE.fetch_add(1, Ordering::Relaxed);
    crate::hostmem::heap_of_pieces(kind.place(), size);
    crate::residency::set_heap(
        device,
        &heap,
        if kind.on_card() { crate::residency::Priority::Critical } else { crate::residency::Priority::Low },
    );
    crate::host::name(&heap, || "a heap of placed buffers".into());
    let made = Heap {
        heap: heap.clone(),
        free: Free::first_taken(size, len),
        size,
        taken_at: Instant::now(),
    };
    let mut pools = pools();
    let pool = &mut pools[kind as usize];
    let number = match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(made);
            i
        }
        None => {
            pool.heaps.push(Some(made));
            pool.heaps.len() - 1
        }
    };
    let recovered = pool.creation.succeeded(attempt);
    drop(pools);
    if recovered {
        tracing::info!(kind = kind as usize, "heap creation for placed buffers resumed");
    }
    Some((heap, number, 0))
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: usize, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// How long a spare must have stood unused before a trim on paging
/// releases it (`LARP_STREAM_TRIM` with `spares`). STREAM-HELP-2: the
/// first form released every spare and kept none while paging lasted; the
/// buffers made and let go every frame then made and released a 128 MiB
/// heap at the boundary ("Heaps go back" above): play-stream2 released 173
/// heaps in one minute (play-stream, without it: 4 in 11 min), with the
/// helper's makings up to 611 ms and frames up to 2.4 s in that minute. A
/// spare in use is the boundary's heap, not memory held for nothing.
const SPARE_IDLE: Duration = Duration::from_secs(2);

/// Heaps made since the start (each a 128 MiB driver allocation), for the
/// stream memory line: made and released counts side by side show churn.
static HEAPS_MADE: AtomicU64 = AtomicU64::new(0);

/// Spare heaps released at a trim ([`give_back_spares`]), and their bytes,
/// by place (card, PC), since the start.
static SPARES_GONE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Whether an emptied heap goes when its piece comes back (pure:
/// [`put_back`]'s decision): with another empty one of its kind, so one
/// spare stays, paging or not (STREAM-HELP-2); or where the kind keeps no
/// spare at all (`no_spare`: LARP-RAM-CUT-1's `LARP_RAM_PC_SPARE=0`, the
/// PC's kinds only; never set by paging).
fn releases(empty: bool, other_empty: bool, no_spare: bool) -> bool {
    empty && (other_empty || no_spare)
}

/// Whether a trim releases a heap (pure: [`give_back_spares`]' decision):
/// empty, and no piece taken from it for [`SPARE_IDLE`] or longer.
fn idle_spare(empty: bool, idle_for: Duration) -> bool {
    empty && idle_for >= SPARE_IDLE
}

/// The empty heaps now (every kind), split card / PC: count and bytes.
pub(crate) fn spares_now() -> [u64; 4] {
    let pools = pools();
    let mut v = [0u64; 4];
    for (kind, pool) in pools.iter().enumerate() {
        let at = if number_on_card(kind) { 0 } else { 2 };
        for h in pool.heaps.iter().flatten().filter(|h| h.empty()) {
            v[at] += 1;
            v[at + 1] += h.size;
        }
    }
    v
}

/// At a trim on paging: releases every empty heap that has stood unused
/// [`SPARE_IDLE`] or longer (a spare in use stays: STREAM-HELP-2), counted.
/// Holds nothing afterwards: the one-spare rule of [`put_back`] stays.
/// Returns what went: card heaps, bytes, PC heaps, bytes.
pub(crate) fn give_back_spares() -> [u64; 4] {
    let mut gone: Vec<(usize, Heap)> = Vec::new();
    {
        let mut pools = pools();
        for (kind, pool) in pools.iter_mut().enumerate() {
            // LARP_PC_HEAP_KEEP: the PC's kinds keep up to n empty heaps, the
            // ones in use since the last SPARE_IDLE counted first.
            let keep = if number_on_card(kind) { 0 } else { pc_keep() };
            let busy = pool.heaps.iter().flatten().filter(|h| h.empty() && !idle_spare(true, h.taken_at.elapsed())).count();
            let mut spared = keep.saturating_sub(busy);
            for slot in pool.heaps.iter_mut() {
                if slot.as_ref().is_some_and(|h| idle_spare(h.empty(), h.taken_at.elapsed())) {
                    if spared > 0 {
                        spared -= 1;
                        continue;
                    }
                    gone.extend(slot.take().map(|h| (kind, h)));
                }
            }
        }
    }
    let mut v = [0u64; 4];
    // Dropped outside the lock: the host's release of the heaps.
    for (kind, h) in gone {
        let place = if number_on_card(kind) { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc };
        let at = if number_on_card(kind) { 0 } else { 2 };
        crate::hostmem::heap_of_pieces_gone(place, h.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        GONE_BY_KIND[kind].fetch_add(1, Ordering::Relaxed);
        v[at] += 1;
        v[at + 1] += h.size;
        drop(h);
    }
    for (i, n) in v.iter().enumerate() {
        SPARES_GONE[i].fetch_add(*n, Ordering::Relaxed);
    }
    v
}

/// MEM-PRO2 round 7: `LARP_RAM_PLAY_HEAP_KEEP=<n>` (0..=16; unset or not a number: off). Once
/// the world is in play the count's thread (`crate::ramcut`, every walk: never the thread that
/// lands submissions, where a heap's free ran before) releases the empty PC heaps (upload,
/// read-back, shared) that stood unused [`SPARE_IDLE`] or longer past `n` of each kind;
/// `LARP_PC_HEAP_KEEP`'s keep (4 in the int45 arm) was sized for the load's churn. rv50f:
/// "upload 15 480 363 3 0": 3 empty upload heaps of 32 MB kept through play, none released.
/// Off: nothing is called.
pub(crate) fn play_keep_of(v: Option<&str>) -> Option<usize> {
    v.and_then(|v| v.trim().parse::<usize>().ok()).map(|n| n.min(PC_KEEP_MOST))
}

/// The decision of [`give_back_play`] for one kind (pure): of `idle_empty` empty idle heaps,
/// how many go when `busy_empty` empty ones were used lately and `keep` stay.
pub(crate) fn play_gone(idle_empty: usize, busy_empty: usize, keep: usize) -> usize {
    idle_empty.saturating_sub(keep.saturating_sub(busy_empty))
}

/// [`play_keep_of`]: releases past `keep` the empty PC heaps idle for [`SPARE_IDLE`] (the
/// caller's thread; the heaps are dropped outside the lock). Returns (heaps, bytes).
pub(crate) fn give_back_play(keep: usize) -> (u64, u64) {
    let mut gone: Vec<(usize, Heap)> = Vec::new();
    {
        let mut pools = pools();
        for (kind, pool) in pools.iter_mut().enumerate() {
            if number_on_card(kind) {
                continue;
            }
            let busy = pool.heaps.iter().flatten().filter(|h| h.empty() && !idle_spare(true, h.taken_at.elapsed())).count();
            let idle = pool.heaps.iter().flatten().filter(|h| idle_spare(h.empty(), h.taken_at.elapsed())).count();
            let mut n = play_gone(idle, busy, keep);
            for slot in pool.heaps.iter_mut() {
                if n == 0 {
                    break;
                }
                if slot.as_ref().is_some_and(|h| idle_spare(h.empty(), h.taken_at.elapsed())) {
                    gone.extend(slot.take().map(|h| (kind, h)));
                    n -= 1;
                }
            }
        }
    }
    let (mut heaps, mut bytes) = (0u64, 0u64);
    for (kind, h) in gone {
        crate::hostmem::heap_of_pieces_gone(crate::hostmem::Place::Pc, h.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        GONE_BY_KIND[kind].fetch_add(1, Ordering::Relaxed);
        heaps += 1;
        bytes += h.size;
        drop(h);
    }
    (heaps, bytes)
}

/// Heaps made and released since the start (the released count is
/// [`counts`]' last).
pub(crate) fn made_and_released() -> (u64, u64) {
    (HEAPS_MADE.load(Ordering::Relaxed), COUNT[3].load(Ordering::Relaxed))
}

/// [`SPARES_GONE`]: card heaps, bytes, PC heaps, bytes since the start.
pub(crate) fn spares_gone() -> [u64; 4] {
    std::array::from_fn(|i| SPARES_GONE[i].load(Ordering::Relaxed))
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its kind's spare (module comment,
/// "Heaps go back"); paging keeps the rule (STREAM-HELP-2, [`SPARE_IDLE`]);
/// `LARP_RAM_PC_SPARE=0` keeps no spare in the PC's kinds (LARP-RAM-CUT-1).
fn put_back(kind: usize, heap: usize, at: u64, len: u64) {
    let released = {
        let mut pools = pools();
        let pool = &mut pools[kind];
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.free.give_back(at, len);
        let empty = pool.heaps[heap].as_ref().is_some_and(Heap::empty);
        let keep = if number_on_card(kind) { 0 } else { pc_keep() };
        let others = if empty {
            pool.heaps.iter().enumerate().filter(|(i, h)| *i != heap && h.as_ref().is_some_and(Heap::empty)).count()
        } else {
            0
        };
        let other = others != 0;
        let no_spare = !number_on_card(kind) && pc_no_spare();
        if keep != 0 {
            // LARP_PC_HEAP_KEEP: goes only past the n kept (not a spare).
            if releases_keep(empty, others, keep) { pool.heaps[heap].take().map(|h| (h, false)) } else { None }
        } else if releases(empty, other, no_spare) {
            // (a spare: it went only because LARP_RAM_PC_SPARE=0 keeps none)
            pool.heaps[heap].take().map(|h| (h, !other))
        } else {
            None
        }
    };
    // Dropped outside the lock: the host's release of the heap.
    if let Some((h, spare)) = released {
        let place = if number_on_card(kind) { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc };
        crate::hostmem::heap_of_pieces_gone(place, h.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        GONE_BY_KIND[kind].fetch_add(1, Ordering::Relaxed);
        if spare {
            let at = if number_on_card(kind) { 0 } else { 2 };
            SPARES_GONE[at].fetch_add(1, Ordering::Relaxed);
            SPARES_GONE[at + 1].fetch_add(h.size, Ordering::Relaxed);
        }
        drop(h);
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind as usize, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// Of each buffer, the free bytes of the heap it is placed in and the heap's
/// number: by these, the larger the sooner its heap empties once it goes. A
/// committed buffer (in no heap of ours) is all its own: the largest.
pub(crate) fn emptiness<'a>(buffers: impl Iterator<Item = &'a ID3D12Resource>) -> Vec<(u64, usize)> {
    let at: Vec<Option<(usize, usize)>> = buffers.map(place_of).collect();
    let pools = pools();
    at.into_iter()
        .map(|at| {
            at.and_then(|(kind, heap)| Some((pools[kind].heaps.get(heap)?.as_ref()?.free.bytes, heap)))
                .unwrap_or((u64::MAX, usize::MAX))
        })
        .collect()
}

/// The kind and the number of the heap `buffer` is placed in, by its
/// [`Piece`]; none for a committed one.
fn place_of(buffer: &ID3D12Resource) -> Option<(usize, usize)> {
    let mut raw: *mut c_void = std::ptr::null_mut();
    let mut size = size_of::<*mut c_void>() as u32;
    // SAFETY: the key's data is a `Piece`, set by `buffer` below; the call
    // hands out a reference to it.
    unsafe { buffer.GetPrivateData(&KEY, &mut size, Some((&raw mut raw).cast())) }.ok()?;
    if raw.is_null() {
        return None;
    }
    // SAFETY: a live `Piece`: the buffer keeps its own reference, so this
    // one's release never gives the piece back.
    unsafe {
        let piece = &*raw.cast::<Piece>();
        let at = (piece.kind as usize, piece.heap);
        Piece::release(raw);
        Some(at)
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    place_buffer(device, kind, pool, size, state, flags, |len| take(device, kind, len))
}

/// A buffer as [`buffer`]'s in a card heap that is there (upstream #404): no wait for the pools' lock
/// and no heap made. `None`: the caller makes a committed one.
#[track_caller]
pub(crate) fn card_buffer_if_available(
    device: &ID3D12Device,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    place_buffer(device, Kind::Card, pool, size, state, flags, |len| try_cut_card(&POOLS, len))
}

#[track_caller]
fn place_buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
    reserve: impl FnOnce(u64) -> Option<(ID3D12Heap, usize, u64)>,
) -> Option<ID3D12Resource> {
    let len = piece_len(kind, size)?;
    let (heap, number, at) = reserve(len)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = crate::slowcalls::named("CreatePlacedResource", || crate::slowcalls::resource(&desc, "in a heap of ours"), || unsafe {
        device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made)
    });
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind as usize, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
    }
    // Counted while taken; a lost piece stays counted, as it stays taken.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }

    /// The number of the heap it lies in, among its kind's.
    pub(crate) fn number(&self) -> usize {
        self.number
    }
}

/// The card's chunk heaps ([`Kind::CardTiles`]): each one's number, free
/// bytes and size.
pub(crate) fn tile_heaps() -> Vec<(usize, u64, u64)> {
    pools()[Kind::CardTiles as usize]
        .heaps
        .iter()
        .enumerate()
        .filter_map(|(i, h)| h.as_ref().map(|h| (i, h.free.bytes, h.size)))
        .collect()
}

/// Whether heap `a` (its number and free bytes) is the fuller of two, as the moves order them
/// ([`tiles_fuller`]): never both ways, so nothing moves to and fro.
fn fuller(a: (usize, u64), b: (usize, u64)) -> bool {
    (a.1, a.0) < (b.1, b.0)
}

/// A piece of `len` bytes of a chunk heap of the card's ([`Kind::CardTiles`])
/// fuller than `than` (a heap's number and free bytes), the fullest such heap;
/// no heap is made. Of two equally full the one of the lower number counts as
/// the fuller, or heaps that all hold the same would never empty (on the card:
/// 192 chunks let go to four a heap, and the moves stopped with six such heaps
/// left). For a chunk moved out of an emptier heap (`crate::sparse`
/// `moves`): each move leaves the heaps fuller where they were fuller, so
/// the emptiest ones go back.
pub(crate) fn tiles_fuller(pool: crate::hostmem::Pool, len: u64, than: (usize, u64)) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) {
        return None;
    }
    let kind = Kind::CardTiles;
    let (heap, number, at) = {
        let mut pools = pools();
        let p = &mut pools[kind as usize];
        let (_, i, at, n) = p
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| {
                let h = h.as_ref().filter(|h| fuller((i, h.free.bytes), than))?;
                let (at, n) = h.free.fit(len)?;
                Some((h.free.bytes, i, at, n))
            })
            .min_by_key(|&(free, ..)| free)?;
        let h = p.heaps[i].as_mut()?;
        h.free.take(at, n, len);
        h.taken_at = Instant::now();
        (h.heap.clone(), i, at)
    };
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind as usize, self.number, self.at, self.len);
    }
}

/// The kind of heap a chunk of `len` bytes asked for as `kind` lies in: with `own`
/// (`LARP_CHUNK_COMPACT`) a chunk of the card's memory in heaps of chunks only
/// ([`Kind::CardTiles`], [`Kind::CardTilesFixed`]), a larger one in the card's buffer heaps;
/// without, always in those, as before.
fn tile_kind(kind: Kind, len: u64, own: bool) -> Kind {
    match kind {
        Kind::Card | Kind::CardTiles if own && len <= TILE_HEAP => Kind::CardTiles,
        Kind::CardTilesFixed if own && len <= FIXED_TILE_HEAP => Kind::CardTilesFixed,
        Kind::Card | Kind::CardTiles | Kind::CardTilesFixed => Kind::Card,
        kind => kind,
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    static ISOLATE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let own = crate::compact::chunks() || *ISOLATE.get_or_init(||
        larp_core::switch::on_unless_off("LARP_RT_TILE_ISOLATION"));
    let kind = tile_kind(kind, len, own);
    if len == 0 || !len.is_multiple_of(STEP) || len > most(kind) {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// Heaps released since the start, by kind (the RAM count's line).
static GONE_BY_KIND: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

/// LARP-RAM-CUT-1 (D87), for the RAM count's line: per kind (card, upload,
/// read-back, shared) the heaps alive, their bytes, the bytes their pieces
/// take, the empty heaps among them and the heaps released since the start.
/// The card's chunk heaps ([`Kind::CardTiles`]) are in the card's.
pub(crate) fn by_kind() -> [[u64; 5]; 4] {
    let pools = pools();
    let mut out = [[0u64; 5]; 4];
    for (k, pool) in pools.iter().enumerate() {
        let v = &mut out[if number_on_card(k) { Kind::Card as usize } else { k }];
        for h in pool.heaps.iter().flatten() {
            v[0] += 1;
            v[1] += h.size;
            v[2] += h.size - h.free.bytes;
            v[3] += u64::from(h.empty());
        }
        v[4] += GONE_BY_KIND[k].load(Ordering::Relaxed);
    }
    out
}

/// The card's chunk heaps ([`Kind::CardTiles`]) given back since the start.
pub(crate) fn tile_heaps_gone() -> u64 {
    GONE_BY_KIND[Kind::CardTiles as usize].load(Ordering::Relaxed)
}

/// For the card memory summary (`crate::cardmem`): of the card's buffer
/// heaps, of its chunk heaps whose chunks move ([`Kind::CardTiles`]) and of
/// those whose chunks do not ([`Kind::CardTilesFixed`]): the heaps, their
/// free bytes, and the largest free piece among them.
pub(crate) fn card_census() -> [[u64; 3]; 3] {
    let pools = pools();
    [Kind::Card, Kind::CardTiles, Kind::CardTilesFixed].map(|kind| {
        let heaps = pools[kind as usize].heaps.iter().flatten();
        let mut out = [0u64; 3];
        for h in heaps {
            out[0] += 1;
            out[1] += h.free.bytes;
            out[2] = out[2].max(h.free.pieces.values().copied().max().unwrap_or(0));
        }
        out
    })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = pools().iter().map(|p| p.heaps.iter().flatten().count() as u64).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const OOM: Option<HRESULT> = Some(HRESULT(crate::object::E_OUTOFMEMORY));

    fn unexpected_clock() -> Instant {
        panic!("this creation state should not need the clock");
    }

    #[test]
    fn play_keep_is_off_unless_set_and_keeps_n() {
        assert_eq!(super::play_keep_of(None), None);
        assert_eq!(super::play_keep_of(Some("x")), None);
        assert_eq!(super::play_keep_of(Some("1")), Some(1));
        assert_eq!(super::play_keep_of(Some("99")), Some(super::PC_KEEP_MOST));
        assert_eq!(super::play_gone(3, 0, 1), 2);
        assert_eq!(super::play_gone(3, 1, 1), 3, "a heap used lately is the one kept");
        assert_eq!(super::play_gone(0, 2, 1), 0);
        assert_eq!(super::play_gone(2, 0, 4), 0);
    }

    /// Upstream #404: a copy's buffer takes a piece of a card heap that is there, and nothing else.
    #[test]
    fn a_copy_buffer_cuts_card_heaps_that_are_there_alone() {
        const SIZE: u64 = 1 << 20;
        const LEN: u64 = 1 << 16;
        let pools: Mutex<[Pool<u8>; KINDS]> =
            Mutex::new([const { Pool { heaps: Vec::new(), creation: HeapCreation::Ready(0) } }; KINDS]);
        let heap = |heap: u8, free: u64| {
            let mut f = Free { pieces: std::collections::BTreeMap::new(), bytes: 0 };
            f.give_back(SIZE - free, free);
            Some(Heap { heap, free: f, size: SIZE, taken_at: Instant::now() })
        };
        pools.lock().unwrap()[Kind::Upload as usize].heaps.push(heap(7, SIZE));
        assert_eq!(try_cut_card(&pools, LEN), None, "another kind's heap, or a new one");
        pools.lock().unwrap()[Kind::Card as usize].heaps.push(heap(9, LEN));
        {
            let _held = pools.lock().unwrap();
            assert_eq!(try_cut_card(&pools, LEN), None, "it waited for the lock");
        }
        assert_eq!(try_cut_card(&pools, LEN), Some((9, 0, SIZE - LEN)));
        assert_eq!(try_cut_card(&pools, LEN), None, "the heap is full");
        let table = pools.lock().unwrap();
        assert_eq!(table[Kind::Card as usize].heaps.len(), 1);
        assert!(table[Kind::Upload as usize].heaps[0].as_ref().unwrap().empty());
    }

    #[test]
    fn out_of_memory_allows_one_retry_per_cooldown_until_recovered() {
        let start = Instant::now();
        let mut creation = HeapCreation::Ready(0);
        let attempt = creation.begin(unexpected_clock).unwrap();
        assert_eq!(creation.begin(unexpected_clock), Some(attempt));
        assert_eq!(
            creation.failed(attempt, OOM, || start),
            Some(CreationNotice::OutOfMemory)
        );

        let due = start + HEAP_RETRY_DELAY;
        assert_eq!(creation.begin(|| due - Duration::from_millis(1)), None);
        let retry = creation.begin(|| due).unwrap();
        assert_eq!(creation.begin(unexpected_clock), None);

        let failed_at = due + HEAP_RETRY_DELAY;
        assert_eq!(creation.failed(retry, OOM, || failed_at), None);
        let next_due = failed_at + HEAP_RETRY_DELAY;
        assert_eq!(creation.begin(|| next_due - Duration::from_millis(1)), None);
        let retry = creation.begin(|| next_due).unwrap();
        assert_eq!(creation.begin(unexpected_clock), None);
        assert!(creation.succeeded(retry));

        let successful = creation.begin(unexpected_clock).unwrap();
        let attempt = creation.begin(unexpected_clock).unwrap();
        assert_eq!(successful, attempt);
        assert!(!creation.succeeded(successful));
        assert_eq!(
            creation.failed(attempt, OOM, || next_due),
            Some(CreationNotice::OutOfMemory)
        );
    }

    #[test]
    fn outstanding_creations_cannot_change_a_newer_retry_epoch() {
        let start = Instant::now();
        let mut creation = HeapCreation::Ready(0);
        let attempt = creation.begin(unexpected_clock).unwrap();
        let early_oom = creation.begin(unexpected_clock).unwrap();
        let early_ok = creation.begin(unexpected_clock).unwrap();
        let late_ok = creation.begin(unexpected_clock).unwrap();
        let late_oom = creation.begin(unexpected_clock).unwrap();
        let after_recovery_oom = creation.begin(unexpected_clock).unwrap();
        assert_eq!(
            creation.failed(attempt, OOM, || start),
            Some(CreationNotice::OutOfMemory)
        );
        assert_eq!(creation.failed(early_oom, OOM, unexpected_clock), None);
        assert!(!creation.succeeded(early_ok));

        let retry = creation.begin(|| start + HEAP_RETRY_DELAY).unwrap();
        assert!(!creation.succeeded(late_ok));
        assert_eq!(creation.failed(late_oom, OOM, unexpected_clock), None);
        assert_eq!(creation.begin(unexpected_clock), None);
        assert!(creation.succeeded(retry));
        assert_eq!(creation.failed(after_recovery_oom, OOM, unexpected_clock), None);
        assert_eq!(creation.begin(unexpected_clock), Some(retry));
    }

    #[test]
    fn a_freed_range_bypasses_growth_during_cooldown_and_retry() {
        let start = Instant::now();
        let mut pool = Pool {
            heaps: vec![Some(Heap { heap: 17u8, free: Free::first_taken(HEAP, HEAP), size: HEAP, taken_at: start })],
            creation: HeapCreation::Ready(0),
        };
        let growth = |pool: &mut Pool<u8>, now| match pool.request(STEP, || now) {
            Some(HeapRequest::Grow(epoch)) => epoch,
            _ => panic!("expected to begin a heap creation"),
        };
        let initial_oom = growth(&mut pool, start);
        let old_oom = growth(&mut pool, start);
        let old_success = growth(&mut pool, start);
        assert_eq!(pool.creation.failed(initial_oom, OOM, || start), Some(CreationNotice::OutOfMemory));

        let first_due = start + HEAP_RETRY_DELAY;
        let failed_retry = growth(&mut pool, first_due);
        assert_eq!(pool.creation.failed(failed_retry, OOM, || first_due), None);
        assert_eq!(pool.creation.failed(old_oom, OOM, unexpected_clock), None);

        let reuse = |pool: &mut Pool<u8>| {
            pool.heaps[0].as_mut().unwrap().free.give_back(STEP, STEP);
            assert_eq!(pool.request(STEP, unexpected_clock), Some(HeapRequest::Existing(17, 0, STEP)));
        };
        reuse(&mut pool);
        let next_due = first_due + HEAP_RETRY_DELAY;
        assert_eq!(pool.request(STEP, || next_due - Duration::from_millis(1)), None);
        let active = growth(&mut pool, next_due);
        assert!(!pool.creation.succeeded(old_success));
        reuse(&mut pool);
        assert_eq!(pool.request(STEP, unexpected_clock), None);
        assert!(pool.creation.succeeded(active));
        assert_eq!(pool.request(STEP, unexpected_clock), Some(HeapRequest::Grow(active)));
    }

    #[test]
    fn a_permanent_failure_wins_over_an_outstanding_retry_for_its_kind() {
        let start = Instant::now();
        let invalid = Some(HRESULT(crate::object::E_INVALIDARG));
        for failure in [invalid, None] {
            let [mut creation, mut other_kind] = [HeapCreation::Ready(0), HeapCreation::Ready(0)];
            let attempt = creation.begin(unexpected_clock).unwrap();
            let will_refuse = creation.begin(unexpected_clock).unwrap();
            let second_refusal = creation.begin(unexpected_clock).unwrap();
            assert_eq!(
                creation.failed(attempt, OOM, || start),
                Some(CreationNotice::OutOfMemory)
            );
            let retry = creation.begin(|| start + HEAP_RETRY_DELAY).unwrap();
            assert_eq!(
                creation.failed(will_refuse, failure, unexpected_clock),
                Some(CreationNotice::Refused)
            );
            assert!(!creation.succeeded(retry));
            assert_eq!(creation.failed(second_refusal, failure, unexpected_clock), None);
            assert_eq!(creation.begin(unexpected_clock), None);
            assert_eq!(other_kind.begin(unexpected_clock), Some(0));
        }
    }

    #[test]
    fn the_only_empty_heap_stays_the_spare_also_while_paging_and_a_trim_takes_only_an_idle_one() {
        // put_back: the only empty heap of its kind stays (STREAM-HELP-2: no
        // hold releases it while paging); with another empty one it goes.
        assert!(!releases(true, false, false));
        assert!(releases(true, true, false));
        // (F) a heap with pieces taken never goes.
        assert!(!releases(false, true, false));
        // LARP-RAM-CUT-1: only LARP_RAM_PC_SPARE=0 (no_spare) releases the
        // lone empty heap; even then a heap with pieces taken stays.
        assert!(releases(true, false, true));
        assert!(!releases(false, false, true));
        // A trim: an empty heap unused for SPARE_IDLE goes.
        assert!(idle_spare(true, SPARE_IDLE));
        assert!(idle_spare(true, Duration::from_secs(60)));
        // (F) the boundary's spare (taken from within SPARE_IDLE) stays, and
        // a heap in use stays however long.
        assert!(!idle_spare(true, Duration::from_millis(16)));
        assert!(!idle_spare(true, SPARE_IDLE - Duration::from_millis(1)));
        assert!(!idle_spare(false, Duration::from_secs(60)));
    }

    /// LARP-RAM-CUT-1 (D87): the PC heap size and the PC spare switches
    /// are off unless set; set, the size is clamped and pieces never
    /// outgrow the heap (must-fail half: a 32 MiB piece in a 16 MiB heap).
    #[test]
    fn pc_heap_size_and_spare_are_off_by_default_and_bounded() {
        assert_eq!(pc_heap_of(None), HEAP);
        assert_eq!(pc_heap_of(Some("0")), HEAP);
        assert_eq!(pc_heap_of(Some("junk")), HEAP);
        assert_eq!(pc_heap_of(Some("16")), 16 << 20);
        assert_eq!(pc_heap_of(Some("1")), 4 << 20);
        assert_eq!(pc_heap_of(Some("4096")), HEAP);
        assert!(!pc_no_spare_of(None));
        assert!(!pc_no_spare_of(Some("1")));
        assert!(pc_no_spare_of(Some("0")));
        // MEM-PRO2 LARP_PC_HEAP_KEEP: off unless set, bounded.
        assert_eq!(pc_keep_of(None), 0);
        assert_eq!(pc_keep_of(Some("0")), 0);
        assert_eq!(pc_keep_of(Some("junk")), 0);
        assert_eq!(pc_keep_of(Some("4")), 4);
        assert_eq!(pc_keep_of(Some("999")), PC_KEEP_MOST);
        // Set: an emptied heap stays until n others are empty; (F) one with
        // pieces taken never goes; the old rule would release it with one other.
        assert!(!releases_keep(true, 3, 4));
        assert!(releases_keep(true, 4, 4));
        assert!(!releases_keep(false, 9, 4));
        assert!(releases(true, true, false) && !releases_keep(true, 1, 4));
        // A piece fits its heap: MOST where the heap is larger, the heap
        // where it is smaller.
        let small = pc_heap_of(Some("16"));
        assert!(MOST.min(small) <= small);
        assert_ne!(MOST.min(small), MOST);
        // The card's heap is never the switch's.
        assert_eq!(heap_len_with(Kind::Card, None, small), HEAP);
    }

    /// FORK-PORTS-2 (vfrcp 68f8ea3): `LARP_CARD_HEAP_MB` unset or empty is
    /// the old path (128 MiB heaps, 32 MiB pieces on the card); a value that is
    /// not a whole number above 0 warns and keeps it; one out of 16..=128 is
    /// clamped with a warning; set, only the card's heaps change, and their
    /// largest piece is half a heap at most. Must fail: a set size is not the
    /// default, and the PC's kinds do not take the card's size.
    #[test]
    fn card_heap_mb_is_off_by_default_clamped_and_card_only() {
        for unset in [None, Some(""), Some("   ")] {
            assert_eq!(card_heap_of(unset), (None, None), "{unset:?}");
        }
        for bad in ["0", "bogus", "-32", "32MB", "1.5"] {
            let (sizes, why) = card_heap_of(Some(bad));
            assert_eq!(sizes, None, "{bad}");
            assert!(why.is_some_and(|w| w.contains("128 MiB (the default)")), "{bad}");
        }
        assert_eq!(card_heap_of(Some(" 32 ")), (Some((32 << 20, 16 << 20)), None));
        assert_eq!(card_heap_of(Some("64")), (Some((64 << 20, 32 << 20)), None));
        assert_eq!(card_heap_of(Some("128")), (Some((128 << 20, 32 << 20)), None));
        assert_eq!(card_heap_of(Some("16")), (Some((16 << 20, 8 << 20)), None));
        assert_eq!(card_heap_of(Some("17")).0, Some((17 << 20, (17 << 20) / 2)));
        assert_eq!(card_heap_of(Some("8")).0, Some((16 << 20, 8 << 20)));
        assert!(card_heap_of(Some("8")).1.is_some(), "a clamp is said");
        assert_eq!(card_heap_of(Some("4096")).0, Some((HEAP, MOST)));
        // Unset: the sizes of today, every kind.
        for kind in [Kind::Card, Kind::Upload, Kind::ReadBack, Kind::Shared] {
            assert_eq!(heap_len_with(kind, None, HEAP), HEAP);
            assert_eq!(most_with(kind, None, HEAP), MOST);
        }
        // Set: the card's heaps and pieces only; a piece is whole steps and
        // fits its heap twice; the PC's kinds keep theirs (with or without
        // LARP_RAM_PC_HEAP_MB).
        let card = card_heap_of(Some("32")).0;
        assert_eq!(heap_len_with(Kind::Card, card, HEAP), 32 << 20);
        assert_eq!(most_with(Kind::Card, card, HEAP), 16 << 20);
        assert_ne!(heap_len_with(Kind::Card, card, HEAP), heap_len_with(Kind::Card, None, HEAP));
        for kind in [Kind::Upload, Kind::ReadBack, Kind::Shared] {
            assert_eq!(heap_len_with(kind, card, HEAP), HEAP);
            assert_eq!(most_with(kind, card, HEAP), MOST);
            assert_eq!(heap_len_with(kind, card, 8 << 20), 8 << 20);
            assert_eq!(most_with(kind, card, 8 << 20), 8 << 20);
        }
        for mb in 16..=128u64 {
            let (heap, most) = card_heap_of(Some(mb.to_string().as_str())).0.expect("in range");
            assert!(most.is_multiple_of(STEP) && 2 * most <= heap && most <= MOST, "{mb}");
        }
    }

    /// A buffer object's uploaded copy (`crate::shadow`'s
    /// `Shadow::uploaded_copy`) as it asks for it: a card-heap piece in the
    /// copies' pool with unordered access, of the asked width, given back
    /// when the host destroys it and then taken by the next one; a copy past
    /// the largest piece is left to the caller, which commits it. Skipped
    /// without a D3D12 device.
    #[test]
    fn uploaded_copies_are_card_heap_pieces_up_to_the_largest() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, D3D12CreateDevice,
        };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            eprintln!("no D3D12 device: skipped");
            return;
        }
        let device = device.expect("a device");
        let copy = |size| {
            buffer(
                &device,
                Kind::Card,
                crate::hostmem::Pool::Copies,
                size,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            )
        };
        for size in [STEP, 3 * STEP, most(Kind::Card)] {
            let placed = copy(size).expect("placed in a card heap");
            // SAFETY: a live buffer.
            let desc = unsafe { placed.GetDesc() };
            assert_eq!(desc.Width, size);
            assert!(desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
            // SAFETY: as above.
            let at = unsafe { placed.GetGPUVirtualAddress() };
            drop(placed);
            let again = copy(size).expect("placed again");
            // SAFETY: as above.
            assert_eq!(unsafe { again.GetGPUVirtualAddress() }, at, "the piece given back is taken again");
        }
        assert!(copy(most(Kind::Card) + STEP).is_none(), "past the largest piece: committed by the caller");
    }

    #[test]
    fn small_cards_get_smaller_buffer_heaps_that_still_hold_the_largest_buffer() {
        assert_eq!(heap_size_for(6 << 30), SMALL_CARD_HEAP);
        assert_eq!(heap_size_for(12 << 30), HEAP);
        assert_eq!(heap_size_for(0), HEAP);
        assert!(SMALL_CARD_HEAP >= 2 * MOST);
        assert_eq!(SMALL_CARD_HEAP % STEP, 0);
    }

    #[test]
    fn of_two_heaps_one_is_the_fuller_and_never_both() {
        let heaps = [(0, 12), (1, 12), (2, 4), (3, 16)];
        for a in heaps {
            for b in heaps {
                assert_eq!(fuller(a, b) ^ fuller(b, a), a != b, "{a:?} {b:?}");
            }
        }
        assert!(fuller((2, 4), (0, 12)) && fuller((0, 12), (1, 12)));
    }

    /// `LARP_CHUNK_COMPACT` off: every chunk lies where it did, in the card's buffer heaps of the
    /// size they had. Must fail: with it on it does not.
    #[test]
    fn chunks_stay_in_the_buffer_heaps_without_the_switch() {
        for kind in [Kind::Card, Kind::CardTiles, Kind::CardTilesFixed] {
            assert!(tile_kind(kind, 4 << 20, false) == Kind::Card);
            assert!(tile_kind(kind, 1 << 20, true) != Kind::Card);
            assert!(tile_kind(kind, MOST, true) == Kind::Card, "larger than a chunk heap");
        }
        assert!(tile_kind(Kind::Upload, 1 << 20, true) == Kind::Upload);
        assert_eq!(heap_len_with(Kind::Card, None, HEAP), HEAP);
        assert_eq!(heap_len_with(Kind::CardTiles, Some((32 << 20, 16 << 20)), HEAP), TILE_HEAP);
        for k in 0..KINDS {
            assert_eq!(number_on_card(k), k != 1 && k != 2 && k != 3, "{k}");
        }
    }

    #[test]
    fn reserved_buffers_chunks_have_card_heaps_of_their_own() {
        assert!(Kind::CardTiles.on_card() && Kind::Card.on_card() && Kind::CardTilesFixed.on_card());
        assert!(!Kind::Upload.on_card() && !Kind::Shared.on_card());
        assert!(matches!(Kind::CardTiles.place(), crate::hostmem::Place::Card));
        assert!(matches!(Kind::CardTilesFixed.place(), crate::hostmem::Place::Card));
        assert!(Kind::CardTiles.tiles() && Kind::CardTilesFixed.tiles() && !Kind::Card.tiles());
        assert_eq!(Kind::CardTilesFixed as usize, KINDS - 1);
        // Every chunk the reserved buffers take fits, many to a heap.
        assert!(TILE_HEAP >= 16 * (1 << 20) && TILE_HEAP.is_multiple_of(STEP));
        // The fixed chunks (a structure's tile, the positions' pool's 1 MiB) get heaps of a
        // quarter the size, which still hold several of the largest.
        assert_eq!(heap_len_with(Kind::CardTilesFixed, None, HEAP), FIXED_TILE_HEAP);
        assert_eq!(heap_len_with(Kind::CardTiles, None, HEAP), TILE_HEAP);
        assert!(FIXED_TILE_HEAP < TILE_HEAP && FIXED_TILE_HEAP.is_multiple_of(STEP));
        assert!(FIXED_TILE_HEAP >= 4 * (1 << 20));
    }

    #[test]
    fn a_piece_is_whole_steps_up_to_the_largest() {
        assert_eq!(piece_len(Kind::Card, 0), Some(STEP));
        assert_eq!(piece_len(Kind::Card, STEP + 1), Some(2 * STEP));
        assert_eq!(piece_len(Kind::Card, MOST - 1), Some(MOST));
        assert_eq!(piece_len(Kind::Card, MOST), Some(MOST));
        // Larger buffers are committed, not placed.
        assert_eq!(piece_len(Kind::Card, MOST + 1), None);
    }

    /// A heap as large as its largest piece: that piece fills it and
    /// leaves no free piece behind.
    #[test]
    fn a_heap_filled_by_one_piece_is_empty_once_it_is_back() {
        let mut free = Free::first_taken(MOST, MOST);
        assert!(free.pieces.is_empty());
        assert!(!free.empty(MOST));
        assert_eq!(free.fit(STEP), None);
        free.give_back(0, MOST);
        assert!(free.empty(MOST));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &MOST)]);
    }

    #[test]
    fn a_heap_is_empty_only_after_its_last_piece_is_back() {
        let mut free = Free::first_taken(HEAP, STEP);
        let mut taken = vec![(0, STEP)];
        for len in [3 * STEP, 8 * STEP, 100 * STEP] {
            let (at, n) = free.fit(len).expect("room");
            free.take(at, n, len);
            taken.push((at, len));
        }
        // The rest of the heap, so that no byte is free.
        let (at, n) = free.fit(STEP).expect("room");
        free.take(at, n, n);
        taken.push((at, n));
        assert_eq!(free.bytes, 0);
        // Back out of order, the last one between two free pieces.
        for &i in &[0, 2, 4, 1] {
            let (at, len) = taken[i];
            free.give_back(at, len);
            assert!(!free.empty(HEAP));
        }
        let (at, len) = taken[3];
        free.give_back(at, len);
        assert!(free.empty(HEAP));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &HEAP)]);
    }
}
