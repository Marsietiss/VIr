//! The bottom levels' twins: what a bottom level offers, which instance contribution is baked
//! for it, the card's bake, the micromap array and the twin bottom level built from the same
//! geometry with the micromaps linked.
//!
//! Flow (every step counted, [`stats`]):
//! 1. [`offer`], where the layer records a bottom level's build: each geometry the title marks
//!    non-opaque is offered; a private copy of the build's vertex, index and transform bytes (the
//!    "kit") is made on the card by a pass of ours, because the twin is built later and the title
//!    reuses its own buffers;
//! 2. [`seen_top`], where a top level is built: the (bottom level, instance contribution) pairs of
//!    its instances; the first contribution seen for a bottom level is the one baked;
//! 3. [`service`], in a dispatch of the tracer whose candidate body the bake reproduces: up to
//!    `LARP_RT_OMM_BAKE_PRIMS` triangles of the wanted bottom levels are baked on the card by that
//!    tracer's own program in its bake mode (`shaders/omm/bake.hlsl`), copied into an input buffer,
//!    built into a micromap array, and a twin bottom level is built from the kit with the array
//!    linked;
//! 4. [`twin_of`]: a top level built later names the twin, through the instance pass, for the
//!    instances whose contribution is the baked one.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::time::{Duration, Instant};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::{abi, config, stats};
use crate::host::{HostList, transition};
use crate::rt::{self, Pass, RootShape};

/// One geometry of an offered bottom level, as the twin builds it.
struct KitGeom {
    /// The title's geometry description with the addresses of the kit's copies.
    desc: D3D12_RAYTRACING_GEOMETRY_DESC,
    prims: u32,
    /// Offered to the baker (a non-opaque triangle geometry); the others are built as they were.
    bake: bool,
}

/// The private copy of a bottom level's build inputs.
struct Kit {
    /// The kit's buffer (`None` only in tests, which build entries without a device).
    resource: Option<ID3D12Resource>,
    geoms: Vec<KitGeom>,
    /// The title's build flags.
    flags: u32,
    bytes: u64,
    /// The geometries offered to the baker, in order: (index in `geoms`, triangles). An entry is
    /// baked in ranges of this list (one batch takes at most [`MAX_ITEMS`] of them).
    bakes: Vec<(u32, u32)>,
    /// The list that recorded the copy of the build inputs was reset (its submission finished):
    /// until then the copy may not be in the buffer, and a twin would be built from nothing.
    ready: AtomicBool,
}

/// Held by the list that records a kit's copy: the kit may be baked from once the list is reset.
struct KitReady(Arc<Kit>);

impl Drop for KitReady {
    fn drop(&mut self) {
        self.0.ready.store(true, Ordering::Release);
    }
}

/// A twin bottom level and the array it links.
///
/// A twin is recorded in a list of the title's and is not built until that list has run: it is
/// handed to top levels ([`twin_of`]) only once `ready`, that is once the list was reset (its
/// last submission finished) with every result of its bake read and adding up. Top levels that
/// name it hold the whole `Twin` (`rt::Holds`), not only its buffer: the micromap arrays the
/// twin links, and the kit it was built from, are the structure's inputs for as long as anything
/// traces it.
pub(crate) struct Twin {
    /// `None` only in tests, which build entries without a device.
    pub(crate) resource: Option<ID3D12Resource>,
    pub(crate) gpu: u64,
    pub(crate) contribution: u32,
    _arrays: Vec<ID3D12Resource>,
    _kit: Arc<Kit>,
    /// Its own bytes and its share of the arrays'.
    bytes: u64,
    /// Built and checked: set when the list that records its build has finished
    /// ([`Flight`]), never before.
    ready: AtomicBool,
}

impl Twin {
    /// Whether top levels may name it.
    fn published(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }
}

// SAFETY: D3D12 objects are free-threaded; the rest is plain data.
unsafe impl Send for Kit {}
// SAFETY: as above.
unsafe impl Sync for Kit {}
// SAFETY: as above.
unsafe impl Send for Twin {}
// SAFETY: as above.
unsafe impl Sync for Twin {}

enum Stage {
    /// Offered, no instance seen yet.
    Kitted,
    /// An instance with this contribution was seen: baked next (in one or several batches:
    /// [`Progress`] says how far it is).
    Wanted(u32),
    /// Refused after the offer (every baked geometry of it was counted).
    Refused,
    /// A bake is recorded and its twin is made.
    Done(Arc<Twin>),
}

struct Entry {
    kit: Arc<Kit>,
    stage: Stage,
    progress: Progress,
    /// The order in which entries were offered ([`next_born`]): a read of a top level's
    /// instances that was asked for before the entry was offered says nothing of it (the name
    /// may be another structure's by then).
    born: u64,
}

/// A number for each offer, in order.
fn next_born() -> u64 {
    static BORN: AtomicU64 = AtomicU64::new(1);
    BORN.fetch_add(1, Ordering::Relaxed)
}

/// The number the next offer will not have: reads asked for now apply to entries born before it.
fn born_now() -> u64 {
    next_born()
}

/// A range of an entry's bake items that one batch baked into one micromap array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    /// The items `from..to` of the kit's `bakes`.
    from: usize,
    to: usize,
    /// The array entry of the span's first triangle.
    first_prim: u32,
    /// The array's address.
    array_gpu: u64,
}

/// A baked part of an entry: its span, the array that holds it, its share of the array's bytes,
/// and how its batch ended ([`Flight`]).
struct Part {
    span: Span,
    /// `None` only in tests.
    array: Option<ID3D12Resource>,
    #[allow(dead_code)]
    share: u64,
    done: Outcome,
}

/// How a recorded batch ended for one entry, set when the batch's list was reset ([`Flight`]).
type Outcome = Arc<AtomicU8>;
/// The list has not been reset yet: nothing is known of what the card did.
const PENDING: u8 = 0;
/// The list finished and every result of the entry's items in it added up.
const SOUND: u8 = 1;
/// The list finished (or was reset without running) and a result was short or over.
const UNSOUND: u8 = 2;

fn outcome() -> Outcome {
    Arc::new(AtomicU8::new(PENDING))
}

// SAFETY: as `Kit`.
unsafe impl Send for Part {}

/// How far an entry's bake is: the items `0..next` are in batches already recorded; the entry is
/// done when `next` reaches the end of its items and its twin is built from every part.
#[derive(Default)]
struct Progress {
    next: usize,
    parts: Vec<Part>,
    /// The bytes of the parts' arrays counted so far (against the budget).
    shares: u64,
}

static REG: Mutex<BTreeMap<u64, Entry>> = Mutex::new(BTreeMap::new());

/// Bytes held by kits, arrays and twins (against `LARP_RT_OMM_MB`).
static BYTES: AtomicU64 = AtomicU64::new(0);

fn reg() -> std::sync::MutexGuard<'static, BTreeMap<u64, Entry>> {
    REG.lock().unwrap_or_else(|e| e.into_inner())
}

fn sub_bytes(n: u64) {
    let _ = BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| Some(v.saturating_sub(n)));
}

// ---- who records, how often, and where the results go ----

/// One thread at a time picks and records a batch. The title records on several threads and each
/// of them reaches [`service`] from its own dispatch of the tracer: at 800b0d9 two threads that
/// both saw "nothing in flight" picked the same batch (the registry moved only when the first
/// had recorded it), baked it twice into the same result slots (their sums are then twice what
/// the bake found, so no result ever added up and "bake in flight" stayed true for 17,293
/// dispatches), and counted its geometries out of the queue twice (`unexplained -13`).
static RECORDING: AtomicBool = AtomicBool::new(false);

struct Exclusive;

impl Exclusive {
    fn take() -> Option<Exclusive> {
        RECORDING.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).ok().map(|_| Exclusive)
    }
}

impl Drop for Exclusive {
    fn drop(&mut self) {
        RECORDING.store(false, Ordering::Release);
    }
}

/// The frame budget of the bake: one batch (at most `LARP_RT_OMM_BAKE_PRIMS` triangles, default
/// 8192) in a frame. Where the frame number does not advance, one in this time.
const BATCH_SPACING: Duration = Duration::from_millis(20);

/// Whether a batch may be recorded in `frame` at `now`, `last` being the frame and time of the
/// last one.
fn budget_open(last: Option<(u64, Instant)>, frame: u64, now: Instant) -> bool {
    match last {
        None => true,
        Some((f, t)) => frame != f || now.saturating_duration_since(t) >= BATCH_SPACING,
    }
}

static LAST_BATCH: Mutex<Option<(u64, Instant)>> = Mutex::new(None);

fn last_batch() -> std::sync::MutexGuard<'static, Option<(u64, Instant)>> {
    LAST_BATCH.lock().unwrap_or_else(|e| e.into_inner())
}

/// The slots of the bake's results in the counts buffer, one for each item of a batch in flight
/// (16 bytes, from byte 128 of the micromap region). A batch takes a run of them
/// (`mailbox` dword 7 says where it starts), so batches do not wait for each other's results;
/// a slot is free again when its result was read; one whose result never landed is never used
/// again (a late write of the card could reach another batch's bytes).
pub(crate) const RESULT_SLOTS: usize = crate::rt::OMM_RESULT_SLOTS as usize;

struct Slots {
    used: [bool; RESULT_SLOTS],
}

impl Slots {
    const fn new() -> Slots {
        Slots { used: [false; RESULT_SLOTS] }
    }

    /// The first longest run of free slots: (start, length).
    fn longest_run(&self) -> (usize, usize) {
        let (mut best, mut at) = ((0, 0), 0);
        while at < RESULT_SLOTS {
            if self.used[at] {
                at += 1;
                continue;
            }
            let from = at;
            while at < RESULT_SLOTS && !self.used[at] {
                at += 1;
            }
            if at - from > best.1 {
                best = (from, at - from);
            }
        }
        best
    }

    fn take(&mut self, from: usize, n: usize) {
        for u in &mut self.used[from..from + n] {
            debug_assert!(!*u, "a result slot taken twice");
            *u = true;
        }
    }

    fn free(&mut self, at: usize) {
        self.used[at] = false;
    }

    #[cfg(test)]
    fn in_use(&self) -> usize {
        self.used.iter().filter(|u| **u).count()
    }
}

static SLOTS: Mutex<Slots> = Mutex::new(Slots::new());

fn slots() -> std::sync::MutexGuard<'static, Slots> {
    SLOTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the card's read of top levels' instances costs: the asks of a frame, and how often one
/// top level is asked again. A top level is rebuilt every frame (28,835 builds in 3 minutes at
/// 800b0d9, each with a pass over its instances, 34.7M instances in all) and its instances move
/// slowly: a top level asked within the last [`ASK_EVERY_FRAMES`] frames (or [`ASK_EVERY`]) is
/// not asked again, and no more than [`ASKS_PER_FRAME`] are asked in a frame. A top level of more
/// instances than a slot holds is read in windows, one a time, round and round.
const ASK_EVERY_FRAMES: u64 = 24;
const ASK_EVERY: Duration = Duration::from_millis(500);
const ASKS_PER_FRAME: u32 = 2;

#[derive(Clone, Copy)]
struct TopAsk {
    frame: u64,
    at: Instant,
    /// The first instance of its next window.
    cursor: u32,
}

struct AskBook {
    tops: BTreeMap<u64, TopAsk>,
    frame: u64,
    window: Option<Instant>,
    this_frame: u32,
}

/// What [`AskBook::due`] says of a top level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ask {
    /// Read its instances from this one on (a slot's worth).
    Now(u32),
    /// Asked within the last frames and time.
    Lately,
    /// This frame's asks are all used.
    FrameFull,
}

impl AskBook {
    const fn new() -> AskBook {
        AskBook { tops: BTreeMap::new(), frame: 0, window: None, this_frame: 0 }
    }

    fn due(&mut self, dest: u64, count: u32, frame: u64, now: Instant) -> Ask {
        // (the frame's count restarts with the frame, or after the spacing where the frame
        // number does not advance)
        if self.frame != frame || self.window.is_none_or(|w| now.saturating_duration_since(w) >= BATCH_SPACING) {
            (self.frame, self.window, self.this_frame) = (frame, Some(now), 0);
        }
        let cursor = match self.tops.get(&dest) {
            Some(t) if frame.saturating_sub(t.frame) < ASK_EVERY_FRAMES && now.saturating_duration_since(t.at) < ASK_EVERY => {
                return Ask::Lately;
            }
            Some(t) if t.cursor < count => t.cursor,
            _ => 0,
        };
        if self.this_frame >= ASKS_PER_FRAME {
            return Ask::FrameFull;
        }
        self.this_frame += 1;
        if self.tops.len() > 256 {
            // (top levels come and go by name: the book does not grow for ever)
            self.tops.clear();
        }
        let next = cursor.saturating_add(SLOT_CAP);
        self.tops.insert(dest, TopAsk { frame, at: now, cursor: if next >= count { 0 } else { next } });
        Ask::Now(cursor)
    }
}

static ASKS: Mutex<AskBook> = Mutex::new(AskBook::new());

/// Our passes (made once, with the device).
struct Passes {
    /// Bytes from a view (root SRV, t0) into a buffer (root UAV, u0): `dwords`, `dst_at`.
    up: Pass,
    /// Bytes from one buffer (root UAV, u0) into another (u1).
    out: Pass,
    /// The mailbox: twelve constants stored into the counts buffer (u0).
    mailbox: Pass,
    /// The instance descriptions' (contribution word, bottom level address) into the ring's slot
    /// ([`PAIRS`]).
    pairs: Pass,
}

const UP: &str = r"
cbuffer C : register(b0) { uint dwords; uint dst_at; uint unused0; uint unused1; };
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dwords) return;
    dst.Store(dst_at + 4u * id.x, src.Load(4u * id.x));
}
";

const OUT: &str = r"
cbuffer C : register(b0) { uint dwords; uint src_at; uint dst_at; uint unused; };
RWByteAddressBuffer src : register(u0);
RWByteAddressBuffer dst : register(u1);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dwords) return;
    dst.Store(dst_at + 4u * id.x, src.Load(src_at + 4u * id.x));
}
";

const MAILBOX: &str = r"
cbuffer C : register(b0) { uint4 a; uint4 b; uint at; uint3 unused; };
RWByteAddressBuffer counts : register(u0);
[numthreads(1, 1, 1)]
void main() {
    counts.Store4(at, a);
    counts.Store4(at + 16u, b);
}
";

/// Three dwords of each of `count` instance descriptions (dword 13, which holds the contribution
/// in its low 24 bits, then the bottom level's address, dwords 14 and 15) from the card's own
/// bytes of the array (t0, `bias` bytes in) into 12 bytes an instance at `dst_at` of the ring (u0).
const PAIRS: &str = r"
cbuffer C : register(b0) { uint count; uint bias; uint dst_at; uint unused; };
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= count) return;
    uint at = bias + 64u * i;
    dst.Store3(dst_at + 12u * i, uint3(src.Load(at + 52u), src.Load(at + 56u), src.Load(at + 60u)));
}
";

fn passes() -> Option<&'static Passes> {
    static PASSES: std::sync::OnceLock<Option<Passes>> = std::sync::OnceLock::new();
    PASSES
        .get_or_init(|| {
            let host = crate::host::host()?;
            Some(Passes {
                up: rt::pass(&host.device, "micromap copy in", UP, &RootShape { constants: 4, srvs: 1, uavs: 1 })?,
                out: rt::pass(&host.device, "micromap copy out", OUT, &RootShape { constants: 4, srvs: 0, uavs: 2 })?,
                mailbox: rt::pass(&host.device, "micromap mailbox", MAILBOX, &RootShape { constants: 12, srvs: 0, uavs: 1 })?,
                pairs: rt::pass(&host.device, "micromap instance pairs", PAIRS, &RootShape { constants: 4, srvs: 1, uavs: 1 })?,
            })
        })
        .as_ref()
}

fn align(n: u64, to: u64) -> u64 {
    n.next_multiple_of(to)
}

/// The bytes of a geometry's triangle inputs the build reads: (vertex bytes, index bytes).
fn input_bytes(t: &D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC) -> (u64, u64) {
    let vertices = if t.VertexCount > 0 && t.VertexBuffer.StartAddress != 0 {
        u64::from(t.VertexCount - 1) * t.VertexBuffer.StrideInBytes + rt::vertex_bytes(t.VertexFormat.0 as u32)
    } else {
        0
    };
    let size = match t.IndexFormat {
        DXGI_FORMAT_R16_UINT => 2,
        DXGI_FORMAT_R32_UINT => 4,
        _ => 0,
    };
    (vertices, u64::from(t.IndexCount) * size)
}

/// Why a geometry is not offered to the baker, from what the build says of it.
fn offer_refusal(d: &D3D12_RAYTRACING_GEOMETRY_DESC, dynamic: bool) -> Option<stats::Refusal> {
    if d.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
        Some(stats::Refusal::NoTriangles)
    } else if d.Flags.0 & 1 != 0 {
        Some(stats::Refusal::OpaqueGeometry)
    } else if dynamic {
        Some(stats::Refusal::Dynamic)
    } else if rt::triangles_of(d) == 0 {
        Some(stats::Refusal::NoTriangles)
    } else {
        None
    }
}

/// A bottom level is being built at `dest` (title name) from `geometries` with the title's build
/// `flags`: every geometry is offered; the triangles of those the title marks non-opaque are
/// copied into a kit if the bottom level can be given micromaps. Returns whether a pass of ours
/// was recorded on `l` (the caller's compute state is then ours).
pub(crate) fn offer(l: &HostList, dest: u64, flags: u32, updating: bool, geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> bool {
    if !super::on() {
        return false;
    }
    // A bottom level built again at its name: the old one ends.
    let old = reg().remove(&dest);
    if let Some(old) = old {
        end(old);
    }
    let dynamic = updating || flags & 0x1 != 0;
    let mut refuse: Vec<Option<stats::Refusal>> = Vec::with_capacity(geometries.len());
    let mut total = 0u64;
    for d in geometries {
        stats::offered();
        let why = offer_refusal(d, dynamic);
        if why.is_none() {
            // SAFETY: triangle descriptions (checked by `offer_refusal`).
            let t = unsafe { d.Anonymous.Triangles };
            let (v, i) = input_bytes(&t);
            // Room for the 16-byte alignment's shift of each region, and the transform.
            total += align(v + 16, 16) + align(i + 16, 16) + if t.Transform3x4 != 0 { 64 } else { 0 };
        }
        refuse.push(why);
    }
    if total == 0 {
        for why in refuse.into_iter().flatten() {
            stats::refused(why);
        }
        return false;
    }
    let fail = |refuse: Vec<Option<stats::Refusal>>, all: stats::Refusal| {
        for why in refuse {
            stats::refused(why.unwrap_or(all));
        }
    };
    if BYTES.load(Ordering::Relaxed) + total > config().budget_bytes {
        fail(refuse, stats::Refusal::Budget);
        return false;
    }
    let Some(passes) = passes() else {
        fail(refuse, stats::Refusal::NoBakeContext);
        return false;
    };
    let Some(resource) = rt::buffer(total, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "opacity micromap kit") else {
        fail(refuse, stats::Refusal::BuildFailed);
        return false;
    };
    // SAFETY: a live buffer.
    let kit_gpu = unsafe { resource.GetGPUVirtualAddress() };
    passes.up.bind(l);
    let mut at = 0u64;
    let mut geoms = Vec::with_capacity(geometries.len());
    // SAFETY: an open list; the sources are the build's own inputs, readable at this point of the
    // list as the build reads them; the kit is a live buffer.
    unsafe {
        let copy = |src: u64, len: u64, at: &mut u64| -> u64 {
            let bias = src & 15;
            let dwords = ((bias + len).div_ceil(4)) as u32;
            let constants = [dwords, *at as u32, 0, 0];
            l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            l.list.SetComputeRootShaderResourceView(1, src & !15);
            l.list.SetComputeRootUnorderedAccessView(2, kit_gpu);
            l.noted(crate::emptylists::WORK);
            l.list.Dispatch(dwords.div_ceil(64).max(1), 1, 1);
            let new = kit_gpu + *at + bias;
            *at += align(bias + len, 16);
            new
        };
        for (g, d) in geometries.iter().enumerate() {
            let mut desc = *d;
            let bake = refuse[g].is_none();
            if bake {
                let t = &mut desc.Anonymous.Triangles;
                let (v, i) = input_bytes(t);
                if v > 0 {
                    t.VertexBuffer.StartAddress = copy(t.VertexBuffer.StartAddress, v, &mut at);
                }
                if i > 0 {
                    t.IndexBuffer = copy(t.IndexBuffer, i, &mut at);
                }
                if t.Transform3x4 != 0 {
                    t.Transform3x4 = copy(t.Transform3x4, 48, &mut at);
                }
            }
            geoms.push(KitGeom { desc, prims: rt::triangles_of(d), bake });
        }
        l.noted(crate::emptylists::BARRIER);
        l.list.ResourceBarrier(&[rt::uav_barrier()]);
        l.list.ResourceBarrier(&[transition(
            &resource,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )]);
    }
    l.keep(&resource);
    for why in refuse.iter().flatten() {
        stats::refused(*why);
    }
    BYTES.fetch_add(total, Ordering::Relaxed);
    let bakes = geoms.iter().enumerate().filter(|(_, g)| g.bake).map(|(i, g)| (i as u32, g.prims)).collect();
    let kit = Arc::new(Kit { resource: Some(resource), geoms, flags, bytes: total, bakes, ready: AtomicBool::new(false) });
    // (ready once this list's submission has finished and it is reset)
    l.hold(Box::new(KitReady(kit.clone())));
    reg().insert(dest, Entry { kit, stage: Stage::Kitted, progress: Progress::default(), born: next_born() });
    true
}

/// Geometries of `e` that are still queued (not in a recorded batch, not refused).
fn queued_of(e: &Entry) -> usize {
    match e.stage {
        Stage::Kitted | Stage::Wanted(_) => e.kit.bakes.len().saturating_sub(e.progress.next),
        Stage::Refused | Stage::Done(_) => 0,
    }
}

/// An entry ends (its bottom level was built again or freed): queued geometries are refused as
/// gone, the bytes go back.
fn end(e: Entry) {
    for _ in 0..queued_of(&e) {
        stats::refused(stats::Refusal::Gone);
    }
    sub_bytes(e.kit.bytes);
    if let Stage::Done(t) = &e.stage {
        sub_bytes(t.bytes);
        rt::bottoms_changed();
    } else {
        // (the arrays of parts baked so far)
        sub_bytes(e.progress.shares);
    }
}

/// The bottom level named `dest` ended.
pub(crate) fn ended(dest: u64) {
    if !super::on() {
        return;
    }
    // (taken out of the registry first: no lock is held while the counts move)
    let old = reg().remove(&dest);
    if let Some(e) = old {
        end(e);
    }
}

/// The (bottom level, instance contribution) pair of each of the first `count` instance
/// descriptions at `source`, in the title's own memory; and whether a description could not be
/// read (the pairs before it are returned). The description is 64 bytes: a 3x4 transform (12
/// dwords), the instance id and mask, the contribution and flags (dword 13), the bottom level's
/// address (dwords 14 and 15).
///
/// Only for memory the title's bytes are the card's bytes of ([`source_of`] says `Title`): a
/// read inside a buffer the GPU owns reads bytes the GPU does not keep there (the 12-09 12:35
/// run's 37 ERROR lines of `larp_gpu::regions`).
fn read_pairs(source: u64, count: u32) -> (Vec<(u64, u32)>, bool) {
    let mut pairs = Vec::new();
    for i in 0..u64::from(count.min(1 << 18)) {
        let Some(d) = rt::read::<[u32; 16]>(source + 64 * i) else { return (pairs, true) };
        pairs.push(pair_of(&d[13..16]));
    }
    (pairs, false)
}

/// The pair of one description's dwords 13, 14, 15.
fn pair_of(d: &[u32]) -> (u64, u32) {
    (u64::from(d[1]) | (u64::from(d[2]) << 32), d[0] & 0x00FF_FFFF)
}

/// Where the descriptions of a top level's instances are read from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Source {
    /// Title memory: nothing of the GPU's owns it, so the bytes there are the ones the card's
    /// copy was made from.
    Title,
    /// The card's own bytes of the array (the title's buffer is one the GPU owns: its shaders
    /// rewrite it, and its bytes in title memory are not what the GPU holds), read back by a pass
    /// of ours a frame or more late.
    Card,
}

/// The source for an array that `gpu_owned` says the GPU owns (any byte of it): the cheapest
/// correct one. Title memory is a CPU read at once; the card's bytes cost a pass over the array
/// and a readback; a stale read is not an option.
pub(crate) fn source_of(gpu_owned: bool) -> Source {
    if gpu_owned { Source::Card } else { Source::Title }
}

/// Whether any byte of the `count` descriptions at `at` (title memory) is memory the GPU owns.
fn instances_owned(at: u64, count: u32) -> bool {
    let len = (count as usize).saturating_mul(64);
    crate::regions::touches_owned(at as usize, len) || crate::regions::touches_taken(at as usize, len)
}

/// The pairs of a top level's descriptions from [`source_of`] the array at `at`: read through
/// `read` when the source is the title's memory, never when it is the card's.
fn pairs_of_top(
    at: u64,
    count: u32,
    gpu_owned: bool,
    read: &dyn Fn(u64, u32) -> (Vec<(u64, u32)>, bool),
) -> Option<(Vec<(u64, u32)>, bool)> {
    match source_of(gpu_owned) {
        Source::Title => Some(read(at, count)),
        Source::Card => None,
    }
}

/// Wanted contributions from `pairs` (of a top level seen after the entries born before
/// `born_before` were offered): each offered bottom level with no wanted contribution yet gets the
/// first it is seen with.
fn want_from(r: &mut BTreeMap<u64, Entry>, pairs: &[(u64, u32)], born_before: u64) {
    use stats::Admit;
    for &(blas, contribution) in pairs {
        let Some(e) = r.get_mut(&blas) else { continue };
        if !matches!(e.stage, Stage::Kitted) || !applies_to(e.born, born_before) {
            continue;
        }
        if !e.kit.ready.load(Ordering::Acquire) {
            // (the list that copies the build's inputs has not finished: a later sighting of the
            // bottom level wakes it)
            stats::admit(Admit::KitNotReady);
            continue;
        }
        if contribution > 16383 {
            // (the record index the body reads has 14 bits of it)
            for _ in 0..queued_of(e) {
                stats::refused(stats::Refusal::ContributionTooLarge);
            }
            e.stage = Stage::Refused;
        } else {
            stats::admit(Admit::EntryWanted);
            e.stage = Stage::Wanted(contribution);
        }
    }
}

/// A top level named `dest` is built over `count` instance descriptions the title wrote at
/// `title` (its own memory), which the host's copy `card` holds at the card's address (`source -
/// bias`, `bias` bytes in): the bottom levels they name that are offered and have no wanted
/// contribution yet get the first they are seen with. Not every build: a top level is read at
/// most once in [`ASK_EVERY_FRAMES`] frames and [`ASKS_PER_FRAME`] in a frame ([`AskBook`]; the
/// others are counted as paced). From title memory when nothing of the GPU's owns the array;
/// else a pass recorded on `l` reads the card's own bytes (a window of the array when it is
/// larger than a slot), and what it returns is applied when it has landed (`collect_pairs`).
/// Counted (admission breakdown): tops seen with offers waiting, tops paced, instances read,
/// reads that failed, tops read on the card, instances landed, outside the window or unreadable,
/// bottom levels woken. Returns whether a pass of ours was recorded on `l`.
pub(crate) fn seen_top(l: &HostList, dest: u64, title: u64, count: u32, card: (u64, u32)) -> bool {
    use stats::Admit;
    if !super::on() || count == 0 {
        return false;
    }
    let mut r = reg();
    if r.values().all(|e| !matches!(e.stage, Stage::Kitted)) {
        return false;
    }
    stats::admit(Admit::TopSeen);
    let first = match ASKS.lock().unwrap_or_else(|e| e.into_inner()).due(dest, count, crate::frame::current(), Instant::now()) {
        Ask::Now(first) => first,
        Ask::Lately | Ask::FrameFull => {
            stats::admit(Admit::TopPaced);
            return false;
        }
    };
    match pairs_of_top(title, count, instances_owned(title, count), &read_pairs) {
        Some((pairs, failed)) => {
            stats::admit_n(Admit::InstanceRead, pairs.len() as u64);
            if failed {
                stats::admit(Admit::TopReadFailed);
            }
            want_from(&mut r, &pairs, u64::MAX);
            false
        }
        None => {
            drop(r);
            stats::admit(Admit::TopOnCard);
            ask_card(l, count, first, card)
        }
    }
}

// ---- the card's read of a top level's instances ----

/// The ring the card's read lands in: slots of a CPU-visible buffer the card writes (the counts
/// buffer's kind), each with a 32-byte header the card writes last ([`MAGIC_PAIRS`], the
/// request's number, the instances it holds), then 12 bytes an instance ([`PAIRS`]).
struct Ring {
    resource: ID3D12Resource,
    gpu: u64,
    /// The mapping.
    data: usize,
    /// Requests in flight or lost, by slot.
    asked: Mutex<Vec<Asked>>,
    next: AtomicU64,
}

// SAFETY: D3D12 objects are free-threaded; `data` is a persistent mapping the card writes and
// the CPU reads with volatile reads.
unsafe impl Send for Ring {}
// SAFETY: as above.
unsafe impl Sync for Ring {}

/// One request of the card's read.
struct Asked {
    slot: usize,
    seq: u32,
    count: u32,
    /// Entries born before this are named by what comes back ([`want_from`]).
    born_before: u64,
    at: std::time::Instant,
    /// Not landed in [`LOST_AFTER`]: its slot is never used again (a late write of the card could
    /// land in a new request's bytes).
    lost: bool,
}

/// What the card writes first dword of a slot's header when its bytes are complete.
const MAGIC_PAIRS: u32 = 0x4F50_5231;
/// Slots of the ring and instances a slot holds (an array with more is read to the capacity; the
/// rest is counted unreadable).
const RING_SLOTS: usize = 8;
const SLOT_CAP: u32 = 16384;
const SLOT_HEADER: u64 = 32;
const SLOT_BYTES: u64 = (SLOT_HEADER + 12 * SLOT_CAP as u64).next_multiple_of(256);
/// A request that has not landed by then is lost.
const LOST_AFTER: std::time::Duration = std::time::Duration::from_secs(10);

static RING: std::sync::OnceLock<Option<Ring>> = std::sync::OnceLock::new();

/// The ring, made at the first ask.
fn ring() -> Option<&'static Ring> {
    RING.get_or_init(|| {
        let host = crate::host::host()?;
        let (resource, data) = host.shared_buffer(crate::hostmem::Pool::RayTracing, SLOT_BYTES * RING_SLOTS as u64)?;
        // SAFETY: a live buffer.
        let gpu = unsafe { resource.GetGPUVirtualAddress() };
        crate::host::name(&resource, || "opacity micromap instance pairs".into());
        Some(Ring { resource, gpu, data: data as usize, asked: Mutex::new(Vec::new()), next: AtomicU64::new(1) })
    })
    .as_ref()
}

/// Whether a slot's header (magic, request number, instances) says request `seq` of `count`
/// instances has landed: a header of an older request, or one the card has not written, does not.
fn has_landed(header: [u32; 3], seq: u32, count: u32) -> bool {
    header == [MAGIC_PAIRS, seq, count]
}

/// Whether what comes back of a read asked for when entries up to `born_before` existed names
/// an entry born at `born`: not one offered since (a name may be another structure's by then).
fn applies_to(born: u64, born_before: u64) -> bool {
    born < born_before
}

impl Ring {
    fn header(&self, slot: usize, word: usize) -> *mut u32 {
        (self.data + slot * SLOT_BYTES as usize + 4 * word) as *mut u32
    }
}

/// Records, on `l`, a pass that copies the pairs of the window of a slot's worth of the `count`
/// descriptions of the card's own array (`source - bias` and `bias` bytes in), from the
/// description `first`, into a free slot of the ring, then the slot's header. The descriptions
/// outside the window are counted (a later ask reads them). False (counted, the window
/// unreadable) where nothing could be recorded.
fn ask_card(l: &HostList, count: u32, first: u32, (source, bias): (u64, u32)) -> bool {
    use stats::Admit;
    let first = if first < count { first } else { 0 };
    let n = (count - first).min(SLOT_CAP);
    let outside = u64::from(count - n);
    let (Some(passes), Some(ring)) = (passes(), ring()) else {
        stats::admit_n(Admit::InstancesUnreadable, u64::from(n));
        return false;
    };
    let (slot, seq) = {
        let mut asked = ring.asked.lock().unwrap_or_else(|e| e.into_inner());
        let Some(slot) = (0..RING_SLOTS).find(|s| asked.iter().all(|a| a.slot != *s)) else {
            // (every slot holds a read in flight, or one that never landed)
            stats::admit_n(Admit::InstancesUnreadable, u64::from(n));
            return false;
        };
        let seq = ring.next.fetch_add(1, Ordering::Relaxed) as u32;
        // SAFETY: the mapping of the ring, a slot's header in range; nothing of the card writes
        // this slot (it is in no request).
        unsafe { std::ptr::write_volatile(ring.header(slot, 0), 0) };
        asked.push(Asked { slot, seq, count: n, born_before: born_now(), at: std::time::Instant::now(), lost: false });
        (slot, seq)
    };
    stats::admit(Admit::AsksRecorded);
    stats::admit_n(Admit::InstancesOnCard, u64::from(n));
    if outside > 0 {
        stats::admit_n(Admit::InstancesOutsideWindow, outside);
    }
    let at = slot as u64 * SLOT_BYTES;
    // (its own kind of the card's time: `LARP_CARD_TIMES`)
    crate::cardzones::own(l, ASK_ZONE);
    // SAFETY: an open list; live buffers (the ring is held by the process, the array by the
    // title's copy and the list that records the build); the same bytes the instance pass reads,
    // at the same place of the list.
    unsafe {
        let list = &l.list;
        passes.pairs.bind(l);
        // (the window starts `first` descriptions of 64 bytes into the array)
        let constants = [n, bias.wrapping_add(64u32.wrapping_mul(first)), (at + SLOT_HEADER) as u32, 0];
        list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
        list.SetComputeRootShaderResourceView(1, source - u64::from(bias));
        list.SetComputeRootUnorderedAccessView(2, ring.gpu);
        list.Dispatch(n.div_ceil(64).max(1), 1, 1);
        list.ResourceBarrier(&[rt::uav_barrier_for(&ring.resource)]);
        // The header, after the pairs are all stored (the barrier above).
        let words: [u32; 12] = [MAGIC_PAIRS, seq, n, 0, 0, 0, 0, 0, at as u32, 0, 0, 0];
        passes.mailbox.bind(l);
        list.SetComputeRoot32BitConstants(0, 12, words.as_ptr().cast(), 0);
        list.SetComputeRootUnorderedAccessView(1, ring.gpu);
        list.Dispatch(1, 1, 1);
        list.ResourceBarrier(&[rt::uav_barrier_for(&ring.resource)]);
    }
    l.keep(&ring.resource);
    // (what is recorded next is the instance passes' again)
    crate::cardzones::own(l, crate::rt::INSTANCES_ZONE);
    true
}

/// The card's time of the asks (the pairs pass and the header's), by kind under `LARP_CARD_TIMES`.
pub(crate) const ASK_ZONE: &str = "layer: opacity micromaps, top levels' instance pairs read back";
/// The card's time of the bake, the micromap arrays and the twins, by kind under `LARP_CARD_TIMES`.
pub(crate) const BAKE_ZONE: &str = "layer: opacity micromaps, bake, arrays and twins";

/// The requests of the card's read that have landed: their pairs are applied; those that did
/// not land in [`LOST_AFTER`] are lost for good.
fn collect_pairs() {
    use stats::Admit;
    // (a ring never asked of has nothing to collect: none is made here)
    let Some(ring) = RING.get().and_then(Option::as_ref) else { return };
    let mut done: Vec<(Vec<(u64, u32)>, u64)> = Vec::new();
    {
        let mut asked = ring.asked.lock().unwrap_or_else(|e| e.into_inner());
        asked.retain_mut(|a| {
            if a.lost {
                return true;
            }
            // SAFETY: the mapping of the ring; the card writes the header last (a barrier
            // between the pairs and it) and the CPU reads it with volatile reads.
            let [magic, seq, n] = unsafe { [0, 1, 2].map(|w| std::ptr::read_volatile(ring.header(a.slot, w))) };
            if has_landed([magic, seq, n], a.seq, a.count) {
                // SAFETY: the slot's pairs, `n` of them, complete as the header says.
                let words = unsafe {
                    std::slice::from_raw_parts((ring.data + a.slot * SLOT_BYTES as usize + SLOT_HEADER as usize) as *const u32, n as usize * 3)
                };
                done.push((words.chunks_exact(3).map(pair_of).collect(), a.born_before));
                // SAFETY: as above: the slot is free from here.
                unsafe { std::ptr::write_volatile(ring.header(a.slot, 0), 0) };
                stats::admit_n(Admit::InstancesLanded, u64::from(n));
                return false;
            }
            if a.at.elapsed() > LOST_AFTER {
                a.lost = true;
                stats::admit(Admit::CardReadLost);
                stats::admit_n(Admit::InstancesUnreadable, u64::from(a.count));
            }
            true
        });
    }
    if done.is_empty() {
        return;
    }
    let mut r = reg();
    for (pairs, born_before) in done {
        want_from(&mut r, &pairs, born_before);
    }
}

/// The twin of the bottom level named `dest`, if it has one that is **published**: built (the
/// list that records its build was reset, so its submission finished), its micromap arrays
/// built, and every result of its bake read and adding up ([`Flight`]). A twin recorded and not
/// yet through that is not named: a top level built meanwhile (in a list of another thread, which
/// the title may submit before the one that builds the twin, or which never runs) would trace a
/// structure the card has not built. At a0cc3b0 this answered as soon as the build was recorded.
/// The caller keeps the `Arc` as long as anything traces what it names (`rt::Holds`).
pub(crate) fn twin_of(dest: u64) -> Option<Arc<Twin>> {
    match &reg().get(&dest)?.stage {
        Stage::Done(t) if t.published() => Some(t.clone()),
        _ => None,
    }
}

/// Whether a bake could be recorded now: micromaps on, something wanted, this frame's batch not
/// yet recorded, a free run of result slots. A batch does not wait for the results of the one
/// before (the 12-09 12:53 run: one result that never added up held "bake in flight" for 17,293
/// dispatches); every "no" while geometries are queued is counted by its reason (the admission
/// breakdown).
pub(crate) fn wants() -> bool {
    if !super::on() {
        return false;
    }
    // (the card's read of top levels' instances that has landed makes entries wanted; the results
    // that have landed free their slots)
    collect_pairs();
    let queued = stats::queued() > 0;
    if !budget_open(*last_batch(), crate::frame::current(), Instant::now()) {
        if queued {
            stats::admit(stats::Admit::FrameBudget);
        }
        return false;
    }
    if slots().longest_run().1 == 0 {
        if queued {
            stats::admit(stats::Admit::PendingBusy);
        }
        return false;
    }
    let (mut any, mut waiting) = (false, false);
    for e in reg().values() {
        if matches!(e.stage, Stage::Wanted(_)) && queued_of(e) > 0 {
            if waits_for_parts(e) {
                waiting = true;
            } else {
                any = true;
            }
        }
    }
    if any {
        true
    } else {
        if queued {
            stats::admit(if waiting { stats::Admit::PartsPending } else { stats::Admit::NoneWantedYet });
        }
        false
    }
}

/// An entry baked in parts does not record its next part until the lists of the parts before it
/// were reset: the twin is built in the list of the last part, from the arrays of every part, and
/// the title submits the lists of its threads in an order of its own, not the order they were
/// recorded in. At a0cc3b0 the last part's list could be submitted ahead of an earlier part's
/// (20 partial parts in 5 s of the b1709-5ommon run), and its twin build then read an array not
/// yet built.
fn waits_for_parts(e: &Entry) -> bool {
    e.progress.parts.iter().any(|p| p.done.load(Ordering::Acquire) == PENDING)
}

/// A part whose list finished with a result that did not add up: the entry is not baked on.
fn has_unsound_part(e: &Entry) -> bool {
    e.progress.parts.iter().any(|p| p.done.load(Ordering::Acquire) == UNSOUND)
}

/// A compute dispatch of the layer, with `bake_program` whether it is the program that holds the
/// bake: counts the dispatch (the observer of the admission breakdown) and says whether a bake
/// should be recorded in it now.
pub(crate) fn dispatched(bake_program: bool, path: Path) -> bool {
    if !super::on() {
        return false;
    }
    count_dispatch(bake_program, path) && wants()
}

/// [`dispatched`]'s counts: the dispatch by path (the observer of the admission breakdown), or
/// another program's while geometries are queued. True for the program that holds the bake.
fn count_dispatch(bake_program: bool, path: Path) -> bool {
    if !bake_program {
        if stats::queued() > 0 {
            stats::admit(stats::Admit::OtherProgramDispatch);
        }
        return false;
    }
    stats::admit(stats::Admit::BakeProgramDispatch);
    stats::admit(match path {
        Path::Direct => stats::Admit::BakeDispatchDirect,
        Path::Indirect => stats::Admit::BakeDispatchIndirect,
    });
    true
}

/// The way a dispatch of a compute program reaches the host's list.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Path {
    /// `Dispatch` and `DispatchX` (`State::dispatch`).
    Direct,
    /// `ExecuteIndirect` with a dispatch argument, the console's single-pass type 105 included
    /// (`State::execute_indirect`).
    Indirect,
}

/// The program that holds the bake was bound for a dispatch that was not recorded before the
/// hook could run (skipped, amortized on purpose, or its pipeline could not be bound).
pub(crate) fn dispatch_not_recorded() {
    if super::on() {
        stats::admit(stats::Admit::BakeDispatchNotRecorded);
    }
}

/// One wanted entry as the planner sees it.
struct Want<'a> {
    contribution: u32,
    /// The entry's bake items: (geometry index, triangles).
    items: &'a [(u32, u32)],
    /// The items before this are in batches already.
    next: usize,
}

/// A range of one wanted entry's items in a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Slice {
    /// Which of the wanted entries.
    who: usize,
    from: usize,
    to: usize,
    /// The batch's item index of the slice's first item.
    first: usize,
}

/// Why a plan stopped taking items.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stop {
    /// Everything wanted is in the plan.
    Taken,
    /// The batch's item slots are full.
    ItemSlots,
    /// The next item would pass the primitive cap.
    PrimsCap,
}

/// One batch of the bake.
struct Plan {
    /// (geometry, contribution, primitives, first primitive in the batch)
    items: Vec<[u32; 4]>,
    slices: Vec<Slice>,
    prims: u32,
    stop: Stop,
}

/// The batch to bake next, from the wanted entries in order: up to `max_items` items and
/// `prims_cap` primitives (the first item is always taken, however many triangles it has). An
/// entry with more items than are left is taken in a range of them, and the rest follows in the
/// next batches (the entry's `next` moves on); it is never skipped.
fn plan(wanted: &[Want], max_items: usize, prims_cap: u32) -> Plan {
    let mut p = Plan { items: Vec::new(), slices: Vec::new(), prims: 0, stop: Stop::Taken };
    for (who, w) in wanted.iter().enumerate() {
        let from = w.next.min(w.items.len());
        let mut at = from;
        let first = p.items.len();
        while at < w.items.len() {
            let (g, prims) = w.items[at];
            if p.items.len() >= max_items {
                p.stop = Stop::ItemSlots;
                break;
            }
            if !p.items.is_empty() && p.prims.saturating_add(prims) > prims_cap {
                p.stop = Stop::PrimsCap;
                break;
            }
            p.items.push([g, w.contribution, prims, p.prims]);
            p.prims += prims;
            at += 1;
        }
        if at > from {
            p.slices.push(Slice { who, from, to: at, first });
        }
        if p.stop != Stop::Taken {
            break;
        }
    }
    p
}

/// One batch of the bake as `service` records it.
struct Batch {
    items: Vec<[u32; 4]>,
    owners: Vec<Owner>,
    prims: u32,
    /// The first of the result slots of the batch's items (one each, in order).
    slot0: usize,
}

/// An entry's range of a batch.
struct Owner {
    dest: u64,
    kit: Arc<Kit>,
    contribution: u32,
    /// The batch's items of this owner.
    items: std::ops::Range<usize>,
    /// The range of the kit's bake items.
    from: usize,
    to: usize,
}

impl Owner {
    /// The batch ends the entry's items.
    fn last(&self) -> bool {
        self.to == self.kit.bakes.len()
    }
}

/// Items one bake dispatch takes (the card's results area has this many slots).
pub(crate) const MAX_ITEMS: usize = 64;

/// The batch to bake next, **reserved**: the entries' progress moves on and the geometries leave
/// the queue (in flight) here, under the registry's lock, so that nothing else can take them
/// again, nor count them out of the queue a second time when their structure ends meanwhile
/// (`end` counts what is still queued, which is then exactly what is left).
fn pick() -> Batch {
    let c = config();
    let mut r = reg();
    // (an entry that was wanted but has nothing to bake cannot wait for ever: refused, counted)
    let empty: Vec<u64> = r
        .iter()
        .filter(|(_, e)| matches!(e.stage, Stage::Wanted(_)) && e.kit.bakes.is_empty())
        .map(|(d, _)| *d)
        .collect();
    for d in empty {
        stats::admit(stats::Admit::EntryWithoutItems);
        if let Some(e) = r.get_mut(&d) {
            e.stage = Stage::Refused;
        }
    }
    // (an entry one of whose parts finished unsound is not baked on: the twin would link an array
    // that is not whole)
    let unsound: Vec<u64> =
        r.iter().filter(|(_, e)| matches!(e.stage, Stage::Wanted(_)) && has_unsound_part(e)).map(|(d, _)| *d).collect();
    for d in unsound {
        stats::admit(stats::Admit::PartUnsound);
        if let Some(e) = r.get_mut(&d) {
            for _ in 0..queued_of(e) {
                stats::refused(stats::Refusal::BuildFailed);
            }
            e.progress.next = e.kit.bakes.len();
            sub_bytes(e.progress.shares);
            e.progress.shares = 0;
            e.progress.parts.clear();
            e.stage = Stage::Refused;
        }
    }
    let (start, run) = slots().longest_run();
    // (entries that wait for the lists of their earlier parts are not taken: [`waits_for_parts`])
    let wanted: Vec<(u64, u32)> = r
        .iter()
        .filter_map(|(&d, e)| match e.stage {
            Stage::Wanted(c) if !waits_for_parts(e) => Some((d, c)),
            _ => None,
        })
        .collect();
    let p = {
        let views: Vec<Want> = wanted
            .iter()
            .filter_map(|(d, c)| {
                let e = r.get(d)?;
                Some(Want { contribution: *c, items: &e.kit.bakes, next: e.progress.next })
            })
            .collect();
        plan(&views, run.min(MAX_ITEMS), c.prims_per_frame)
    };
    let mut b = Batch { items: Vec::new(), owners: Vec::new(), prims: p.prims, slot0: start };
    if p.items.is_empty() {
        return b;
    }
    match p.stop {
        Stop::Taken => {}
        Stop::ItemSlots => stats::admit(stats::Admit::StoppedItemSlots),
        Stop::PrimsCap => stats::admit(stats::Admit::StoppedPrimsCap),
    }
    slots().take(start, p.items.len());
    for s in &p.slices {
        let (dest, contribution) = wanted[s.who];
        let Some(e) = r.get_mut(&dest) else { continue };
        let n = s.to - s.from;
        if s.from == 0 && e.kit.bakes.len() > MAX_ITEMS {
            stats::admit(stats::Admit::EntrySplit);
        }
        // (reserved)
        e.progress.next = s.to;
        for _ in 0..n {
            stats::submitted(0);
        }
        b.owners.push(Owner { dest, kit: e.kit.clone(), contribution, items: s.first..s.first + n, from: s.from, to: s.to });
    }
    b.items = p.items;
    b
}

/// The magic the card's bake looks for in the mailbox (`shaders/omm/bake.hlsl`).
pub(crate) const MAGIC: u32 = 0x4F4D_4D31;

/// Where the queued geometries are, from the registry (the count line's explanation of `queued`).
pub(crate) fn queue_split() -> stats::QueueSplit {
    let mut q = stats::QueueSplit::default();
    for e in reg().values() {
        let n = e.kit.bakes.len() as u64;
        match e.stage {
            Stage::Kitted => {
                q.kitted[0] += n;
                q.kitted[1] += 1;
            }
            Stage::Wanted(_) if e.progress.next == 0 => {
                q.wanted[0] += n;
                q.wanted[1] += 1;
                if e.kit.bakes.len() > MAX_ITEMS {
                    q.over_batch[0] += n;
                    q.over_batch[1] += 1;
                }
            }
            Stage::Wanted(_) => {
                q.partial[0] += n.saturating_sub(e.progress.next as u64);
                q.partial[1] += 1;
            }
            Stage::Refused | Stage::Done(_) => {}
        }
        q.largest = q.largest.max(n);
    }
    q
}

/// A reserved batch ([`pick`]) that could not be recorded: its geometries (in flight since the
/// reservation) are refused with `why`, so are those that follow them in each entry, the entries
/// are not tried again, its result slots are free (nothing was left to write them).
fn fail_batch(b: &Batch, why: stats::Refusal) {
    for _ in &b.items {
        stats::in_flight_refused(why);
    }
    {
        let mut r = reg();
        for o in &b.owners {
            let Some(e) = r.get_mut(&o.dest) else { continue };
            if !Arc::ptr_eq(&e.kit, &o.kit) {
                // (built again since: the old entry's end counted what was queued of it)
                continue;
            }
            for _ in 0..e.kit.bakes.len().saturating_sub(e.progress.next) {
                stats::refused(why);
            }
            e.progress.next = e.kit.bakes.len();
            e.stage = Stage::Refused;
        }
    }
    let mut s = slots();
    for k in 0..b.items.len() {
        s.free(b.slot0 + k);
    }
}

/// In a dispatch of the tracer: records, on `l`, the bake of the wanted bottom levels, the
/// micromap array and the twins. `dispatch(groups)` records the bake dispatch itself: it sets the
/// tracer's own state again (the mailbox pass changed the compute state), then dispatches.
/// Returns whether anything was recorded (the caller sets the tracer's state again).
pub(crate) fn service(l: &HostList, dispatch: &mut dyn FnMut(u32) -> bool) -> bool {
    use stats::Admit;
    // One recorder at a time (see [`RECORDING`]): another thread's dispatch of the tracer that
    // arrives while a batch is being recorded takes none.
    let Some(_one) = Exclusive::take() else {
        if stats::queued() > 0 {
            stats::admit(Admit::ServiceBusy);
        }
        return false;
    };
    if !wants() {
        return false;
    }
    stats::admit(Admit::ServiceCalled);
    let batch = pick();
    if batch.items.is_empty() {
        stats::admit(Admit::PickEmpty);
        return false;
    }
    let (Some(passes), Some(pool), Some(counts)) = (passes(), rt::pool(), rt::counters()) else {
        stats::admit(Admit::NoContextPasses);
        fail_batch(&batch, stats::Refusal::NoBakeContext);
        return false;
    };
    let (Ok(l4), Some(device)) = (
        l.list.cast::<ID3D12GraphicsCommandList4>(),
        crate::host::host().and_then(|h| h.device.cast::<ID3D12Device5>().ok()),
    ) else {
        stats::admit(Admit::NoContextList);
        fail_batch(&batch, stats::Refusal::NoBakeContext);
        return false;
    };
    let c = config();
    let level = c.level;
    let micro = 1u64 << (2 * level);
    let per = u64::from(abi::micromap_bytes(level, abi::FORMAT_OC1_4_STATE));
    let data_bytes = u64::from(batch.prims) * per;
    let items_bytes = align(batch.items.len() as u64 * 16, 256);
    // Memory: the array (about its data) and a twin (about the kit) for each entry this batch ends.
    let want = data_bytes * 2 + batch.owners.iter().filter(|o| o.last()).map(|o| o.kit.bytes).sum::<u64>();
    if BYTES.load(Ordering::Relaxed) + want > c.budget_bytes {
        stats::admit(Admit::OverBudget);
        fail_batch(&batch, stats::Refusal::Budget);
        return false;
    }
    let Some(range) = rt::allocate(items_bytes + align(data_bytes, 128) + 256, 0, true) else {
        stats::admit(Admit::NoContextPool);
        fail_batch(&batch, stats::Refusal::NoBakeContext);
        return false;
    };
    let items_at = align(range.at, 128);
    let out_at = align(items_at + items_bytes, 128);
    let total = u64::from(batch.prims);
    let (Some((up_gpu, up_data)), Some((descs_gpu, descs_data)), Some(input)) = (
        l.scratch(items_bytes),
        l.scratch(align(total * 8, 256)),
        rt::buffer(align(data_bytes, 256), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "opacity micromap input"),
    ) else {
        stats::admit(Admit::BuildSetupFailed);
        fail_batch(&batch, stats::Refusal::BuildFailed);
        return false;
    };
    let hist = abi::HistogramEntry { count: batch.prims, subdivision_level: level, format: abi::FORMAT_OC1_4_STATE };
    // SAFETY: upload memory of that many bytes, 256-aligned, held by the list.
    unsafe {
        let items = std::slice::from_raw_parts_mut(up_data.cast::<[u32; 4]>(), batch.items.len());
        items.copy_from_slice(&batch.items);
        let descs = std::slice::from_raw_parts_mut(descs_data.cast::<abi::MicromapDesc>(), batch.prims as usize);
        for (i, d) in descs.iter_mut().enumerate() {
            *d = abi::MicromapDesc::new((i as u64 * per) as u32, level, abi::FORMAT_OC1_4_STATE);
        }
    }
    // SAFETY: a live buffer.
    let input_gpu = unsafe { input.GetGPUVirtualAddress() };
    let sizing = abi::ArrayDesc {
        histogram_entries: 1,
        histogram: std::ptr::from_ref(&hist) as u64,
        input_buffer: input_gpu,
        per_micromap_descs: abi::AddressAndStride { start: descs_gpu, stride: 8 },
    };
    let array_inputs = omm_array_inputs(&sizing);
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: plain inputs pointing at live structures.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&array_inputs, &mut info) };
    if info.ResultDataMaxSizeInBytes == 0 {
        stats::admit(Admit::BuildSetupFailed);
        fail_batch(&batch, stats::Refusal::BuildFailed);
        return false;
    }
    let (Some(array), Some(scratch)) = (
        rt::buffer(
            info.ResultDataMaxSizeInBytes,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            "opacity micromap array",
        ),
        rt::buffer(info.ScratchDataSizeInBytes.max(256), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "opacity micromap scratch"),
    ) else {
        stats::admit(Admit::BuildSetupFailed);
        fail_batch(&batch, stats::Refusal::BuildFailed);
        return false;
    };
    // SAFETY: live buffers.
    let (array_gpu, scratch_gpu) = unsafe { (array.GetGPUVirtualAddress(), scratch.GetGPUVirtualAddress()) };
    // From here the bake is recorded (its geometries have been in flight since `pick`).
    let started = Instant::now();
    *last_batch() = Some((crate::frame::current(), started));
    stats::admit(Admit::BatchRecorded);
    stats::admit_n(Admit::ItemsRecorded, batch.items.len() as u64);
    // (its own kind of the card's time: `LARP_CARD_TIMES`)
    crate::cardzones::own(l, BAKE_ZONE);
    // SAFETY: an open list; every address is of a live buffer the list holds; the descriptions
    // outlive the calls that read them.
    let ran = unsafe {
        let list = &l.list;
        // 1. the items into the pool, the mailbox into the counts buffer.
        passes.up.bind(l);
        let constants = [(batch.items.len() * 4) as u32, items_at as u32, 0, 0];
        list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
        list.SetComputeRootShaderResourceView(1, up_gpu);
        list.SetComputeRootUnorderedAccessView(2, pool);
        list.Dispatch(((batch.items.len() * 4) as u32).div_ceil(64).max(1), 1, 1);
        let mailbox = |magic: u32| {
            let words: [u32; 12] = [
                magic,
                items_at as u32,
                batch.items.len() as u32,
                batch.prims,
                out_at as u32,
                level,
                u32::from(c.mode.allows_transparent()),
                // (where this batch's results start: [`Slots`])
                batch.slot0 as u32,
                rt::OMM_AT_BYTES as u32,
                0,
                0,
                0,
            ];
            passes.mailbox.bind(l);
            list.SetComputeRoot32BitConstants(0, 12, words.as_ptr().cast(), 0);
            list.SetComputeRootUnorderedAccessView(1, counts);
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[rt::uav_barrier()]);
        };
        list.ResourceBarrier(&[rt::uav_barrier()]);
        mailbox(MAGIC);
        // 2. the bake, in the tracer's pipeline.
        let ok = dispatch(batch.prims.div_ceil(32).max(1));
        // (the tracer's own kind of the card's time was marked for its dispatch: back to ours)
        crate::cardzones::own(l, BAKE_ZONE);
        list.ResourceBarrier(&[rt::uav_barrier()]);
        mailbox(0);
        ok
    };
    if !ran {
        stats::admit(Admit::DispatchNotRecorded);
        // (nothing was left to write the batch's results: its slots are free again)
        fail_batch(&batch, stats::Refusal::NoBakeContext);
        l.hold(Box::new(range));
        l.keep(&input);
        return true;
    }
    // SAFETY: as above.
    unsafe {
        let list = &l.list;
        // 3. the micromaps out of the pool, into the array's input.
        passes.out.bind(l);
        let constants = [(data_bytes / 4) as u32, out_at as u32, 0, 0];
        list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
        list.SetComputeRootUnorderedAccessView(1, pool);
        list.SetComputeRootUnorderedAccessView(2, input_gpu);
        list.Dispatch(((data_bytes / 4) as u32).div_ceil(64).max(1), 1, 1);
        list.ResourceBarrier(&[rt::uav_barrier_for(&input)]);
        list.ResourceBarrier(&[transition(
            &input,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )]);
        // 4. the array.
        l4.BuildRaytracingAccelerationStructure(
            &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: array_gpu,
                Inputs: omm_array_inputs(&sizing),
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch_gpu,
            },
            None,
        );
        list.ResourceBarrier(&[rt::uav_barrier_for(&array)]);
    }
    l.keep(&array);
    l.keep(&scratch);
    l.keep(&input);
    l.hold(Box::new(range));
    let ns = started.elapsed().as_nanos() as u64;
    let share = info.ResultDataMaxSizeInBytes.div_ceil(batch.owners.len() as u64);
    let mut flight = Flight::new(&batch, micro, ns, array_gpu, info.ResultDataMaxSizeInBytes);
    // 5. each entry's part: kept with the entry; an entry whose last part this is gets its twin,
    // built from every part (the parts of earlier batches name their own arrays, and their lists
    // were reset before this batch was picked: [`waits_for_parts`]).
    for (n, o) in batch.owners.iter().enumerate() {
        let span = Span { from: o.from, to: o.to, first_prim: batch.items[o.items.start][3], array_gpu };
        enum Next {
            /// The bottom level was built again or freed since the batch was picked.
            Gone,
            More,
            Finish(Vec<(Span, Option<ID3D12Resource>)>, u64),
        }
        let done = outcome();
        let next = {
            let mut r = reg();
            match r.get_mut(&o.dest) {
                Some(e) if Arc::ptr_eq(&e.kit, &o.kit) => {
                    e.progress.shares += share;
                    BYTES.fetch_add(share, Ordering::Relaxed);
                    e.progress.parts.push(Part { span, array: Some(array.clone()), share, done: done.clone() });
                    if o.last() {
                        Next::Finish(e.progress.parts.iter().map(|p| (p.span, p.array.clone())).collect(), e.progress.shares)
                    } else {
                        Next::More
                    }
                }
                _ => Next::Gone,
            }
        };
        let (parts, shares) = match next {
            Next::Gone => (None, 0),
            Next::More => {
                stats::admit(Admit::PartRecorded);
                (None, 0)
            }
            Next::Finish(parts, shares) => (Some(parts), shares),
        };
        let mut twin_of_flight = None;
        if let Some(parts) = parts {
            let spans: Vec<Span> = parts.iter().map(|p| p.0).collect();
            let arrays: Vec<ID3D12Resource> = parts.into_iter().filter_map(|p| p.1).collect();
            let Some((twin, twin_bytes)) = build_twin(l, &l4, &device, &arrays, &spans, shares, &o.kit, o.contribution) else {
                for _ in o.items.clone() {
                    stats::in_flight_refused(stats::Refusal::BuildFailed);
                }
                if let Some(e) = reg().get_mut(&o.dest) {
                    e.stage = Stage::Refused;
                }
                // (the bake ran: its results still come, into slots that must be read and freed)
                flight.add(n, o, done, None, false);
                continue;
            };
            stats::twin_built(shares, twin_bytes);
            BYTES.fetch_add(twin_bytes, Ordering::Relaxed);
            let twin = Arc::new(twin);
            let mut r = reg();
            match r.get_mut(&o.dest) {
                Some(e) if Arc::ptr_eq(&e.kit, &o.kit) => {
                    // (the twin holds the arrays and their bytes from here; it is NOT offered to
                    // top levels until its list was reset: [`twin_of`])
                    e.progress.parts.clear();
                    e.progress.shares = 0;
                    e.stage = Stage::Done(twin.clone());
                    flight.note_twin(o.dest, twin.gpu, twin_bytes);
                    twin_of_flight = Some(twin);
                }
                _ => sub_bytes(twin.bytes),
            }
        }
        flight.add(n, o, done, twin_of_flight, true);
    }
    // The list holds the flight: when it is reset (its submission finished, or it never ran) the
    // results are read once, the slots freed, the parts and the twin told.
    l.hold(Box::new(flight));
    rt::bottoms_changed();
    true
}

// ---- a recorded batch, until its list is reset ----

/// A batch's result slot.
struct ResultSlot {
    prims: u64,
    micro: u64,
    /// Byte of the counts buffer where the slot starts.
    at: u64,
    /// The slot's number ([`Slots`]).
    slot: usize,
    /// The CPU time the batch took to record (on its first item only: a sum over items adds it
    /// once).
    ns: u64,
    /// Whether the geometry is still counted in flight (else its end was counted already).
    counted: bool,
}

/// One entry's range of a batch's items, how that part ended, and the twin made in the batch.
struct FlightOwner {
    items: std::ops::Range<usize>,
    done: Outcome,
    twin: Option<Arc<Twin>>,
}

/// What the layer knows of a recorded batch for the removal report ([`removal_state`]).
struct Note {
    frame: u64,
    since: Instant,
    slot0: usize,
    items: usize,
    array: (u64, u64),
    /// (the bottom level's name, the twin's address and bytes)
    twins: Vec<(u64, u64, u64)>,
}

static FLIGHTS: Mutex<BTreeMap<u64, Note>> = Mutex::new(BTreeMap::new());

fn next_flight() -> u64 {
    static N: AtomicU64 = AtomicU64::new(1);
    N.fetch_add(1, Ordering::Relaxed)
}

/// A batch recorded in a list of the title's, held by that list. **When the list is reset** (its
/// last submission finished, or it was reset without running: [`HostList::hold`]) nothing of the
/// card writes the batch's slots any more: each result is read once, and what it says is final
/// ([`finished_state`]); the slot is cleared and free again, whatever it said (a slot is never
/// kept out of use: at a0cc3b0 the 239 results that had not landed after 10 s were counted lost
/// and their slots dropped from use, and the 256 slots were gone 15 s into the run); every part
/// of the batch is marked sound or unsound for the entries that wait on it; and a twin built in
/// the batch is published only if every result of its batch was sound.
struct Flight {
    id: u64,
    items: Vec<ResultSlot>,
    owners: Vec<FlightOwner>,
    finished: bool,
}

impl Flight {
    fn new(b: &Batch, micro: u64, ns: u64, array_gpu: u64, array_bytes: u64) -> Flight {
        let id = next_flight();
        let items = (0..b.items.len())
            .map(|k| ResultSlot {
                prims: u64::from(b.items[k][2]),
                micro,
                at: rt::OMM_AT_BYTES + rt::OMM_RESULTS_AT + 16 * (b.slot0 + k) as u64,
                slot: b.slot0 + k,
                ns: if k == 0 { ns } else { 0 },
                counted: true,
            })
            .collect();
        FLIGHTS.lock().unwrap_or_else(|e| e.into_inner()).insert(
            id,
            Note {
                frame: crate::frame::current(),
                since: Instant::now(),
                slot0: b.slot0,
                items: b.items.len(),
                array: (array_gpu, array_bytes),
                twins: Vec::new(),
            },
        );
        Flight { id, items, owners: Vec::new(), finished: false }
    }

    fn note_twin(&self, dest: u64, gpu: u64, bytes: u64) {
        if let Some(n) = FLIGHTS.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&self.id) {
            n.twins.push((dest, gpu, bytes));
        }
    }

    /// `o`'s items of the batch: `counted` is false when their geometries' ends were counted
    /// already (the twin's build failed).
    fn add(&mut self, _n: usize, o: &Owner, done: Outcome, twin: Option<Arc<Twin>>, counted: bool) {
        for k in o.items.clone() {
            self.items[k].counted = counted;
        }
        self.owners.push(FlightOwner { items: o.items.clone(), done, twin });
    }

    /// The list was reset: reads each result through `read` (the counts buffer's dword at a
    /// byte), settles the slots, the parts and the twins.
    fn finish_with(&mut self, read: &dyn Fn(u64) -> Option<u32>) {
        if std::mem::replace(&mut self.finished, true) {
            return;
        }
        let mut states = Vec::with_capacity(self.items.len());
        for r in &self.items {
            let sums = match (read(r.at + 4), read(r.at + 8), read(r.at + 12)) {
                (Some(o), Some(t), Some(u)) => Some((u64::from(o), u64::from(t), u64::from(u))),
                _ => None,
            };
            let state = match sums {
                Some((o, t, u)) => finished_state(r.prims * r.micro, o + t + u),
                None => ResultState::Short,
            };
            if r.counted {
                match (state, sums) {
                    // (`baked` counts a result that does not add up as bad, and takes nothing from it)
                    (ResultState::Landed | ResultState::Over, Some((o, t, u))) => stats::baked(r.prims, r.micro, o, t, u, r.ns),
                    _ => stats::result_lost(),
                }
            }
            rt::counts_clear(r.at + 4, 3);
            slots().free(r.slot);
            states.push(state);
        }
        for o in &self.owners {
            let sound = o.items.clone().all(|k| states[k] == ResultState::Landed);
            o.done.store(if sound { SOUND } else { UNSOUND }, Ordering::Release);
            if let Some(t) = &o.twin {
                if sound {
                    t.ready.store(true, Ordering::Release);
                    stats::twin_ready();
                    rt::bottoms_changed();
                } else {
                    stats::twin_withheld();
                    say_unsound(self.id, o, &states);
                }
            }
        }
        FLIGHTS.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.id);
    }
}

impl Drop for Flight {
    fn drop(&mut self) {
        self.finish_with(&rt::counts_dword);
    }
}

/// The first few batches whose results did not add up say so (batch number, items, what each
/// said), so that a run's log tells a list that never ran (every result 0) from one that ran twice
/// (over) or in part.
fn say_unsound(id: u64, o: &FlightOwner, states: &[ResultState]) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 24 {
        let (landed, over, short) = o.items.clone().fold((0, 0, 0), |(l, v, s), k| match states[k] {
            ResultState::Landed => (l + 1, v, s),
            ResultState::Over => (l, v + 1, s),
            ResultState::Short => (l, v, s + 1),
        });
        tracing::warn!(
            "opacity micromaps: the list of batch {id} was reset and its twin is withheld: {landed} results added up, {over} over (written twice), {short} short or never written"
        );
    }
}

/// What the card's result of a bake item says once nothing writes it any more (its list was
/// reset): `expected` is the triangles of the item times the micro-triangles of one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResultState {
    /// Adds up: the bake of the item ran whole, once.
    Landed,
    /// More than the item has: written twice, or by a bake that was not this item's.
    Over,
    /// Less than the item has: the bake ran in part, or its list never ran.
    Short,
}

fn finished_state(expected: u64, found: u64) -> ResultState {
    match found.cmp(&expected) {
        std::cmp::Ordering::Equal => ResultState::Landed,
        std::cmp::Ordering::Greater => ResultState::Over,
        std::cmp::Ordering::Less => ResultState::Short,
    }
}

/// With `LARP_D3D12_DRED=1`: what the micromap path had in the air when the device was removed,
/// for the removal line (so that the page fault's address, or the allocation a list stopped in,
/// is told against ours): the batches recorded whose lists were not reset (frame, age, result
/// slots, the micromap array's address and size, the twins made in it), the twins published and
/// withheld so far, the result slots in use.
pub(crate) fn removal_state() -> String {
    if !super::on() {
        return String::new();
    }
    let Ok(f) = FLIGHTS.try_lock() else {
        return "; opacity micromaps: state busy".to_owned();
    };
    removal_text(&f, &stats::snapshot(), crate::frame::current())
}

fn removal_text(f: &BTreeMap<u64, Note>, s: &stats::Snapshot, frame: u64) -> String {
    let mut text = format!(
        "; opacity micromaps at the removal: {} batches recorded whose lists were not reset (frame now {frame}), twins built {} published {} withheld {}",
        f.len(),
        s.twins,
        s.twins_ready,
        s.twins_withheld
    );
    for (id, n) in f.iter().take(12) {
        text.push_str(&format!(
            " [batch {id}: frame {}, {} ms ago, {} items in slots {}.., array {:#x} ({} bytes)",
            n.frame,
            n.since.elapsed().as_millis(),
            n.items,
            n.slot0,
            n.array.0,
            n.array.1
        ));
        for (dest, gpu, bytes) in &n.twins {
            text.push_str(&format!(", twin of {dest:#x} at {gpu:#x} ({bytes} bytes)"));
        }
        text.push(']');
    }
    text
}

/// The inputs of the micromap array build for `desc` (`NumDescs` is 1 for an array: the one
/// description holds the array).
fn omm_array_inputs(desc: &abi::ArrayDesc) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE(abi::STRUCTURE_TYPE_OMM_ARRAY),
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            pGeometryDescs: std::ptr::from_ref(desc).cast(),
        },
    }
}

/// The geometry descriptions of a twin: the baked ones as OMM triangles (the two lists hold what
/// their pointers name and must outlive the build call), the others as they were.
fn twin_descs(
    kit: &Kit,
    triangles: &[D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC],
    linkages: &[abi::LinkageDesc],
) -> Vec<D3D12_RAYTRACING_GEOMETRY_DESC> {
    let mut out = Vec::with_capacity(kit.geoms.len());
    for (i, g) in kit.geoms.iter().enumerate() {
        let mut d = g.desc;
        if g.bake {
            d.Type = D3D12_RAYTRACING_GEOMETRY_TYPE(abi::GEOMETRY_TYPE_OMM_TRIANGLES);
            let omm = abi::OmmTrianglesDesc {
                triangles: std::ptr::from_ref(&triangles[i]) as u64,
                linkage: std::ptr::from_ref(&linkages[i]) as u64,
            };
            // SAFETY: the union holds 16 bytes at least (checked by a test of `abi`).
            unsafe { std::ptr::write(std::ptr::addr_of_mut!(d.Anonymous).cast::<abi::OmmTrianglesDesc>(), omm) };
        }
        out.push(d);
    }
    out
}

/// Which array and which entry of it each geometry of a twin links, from `(baked, triangles)` of
/// each geometry and the spans the parts of its entry were baked in: a baked geometry takes the
/// next entries of the span its item falls in (one micromap a triangle, so the next one starts
/// after this one's triangles); the others link nothing (array 0, entry 0). `None` when a baked
/// geometry falls in no span: the entry is not whole yet, no twin may be built.
fn link_geometries(geoms: impl Iterator<Item = (bool, u32)>, spans: &[Span]) -> Option<Vec<(u64, u32)>> {
    let mut next: Vec<u32> = spans.iter().map(|s| s.first_prim).collect();
    let mut item = 0usize;
    let mut out = Vec::new();
    for (bake, prims) in geoms {
        if !bake {
            out.push((0, 0));
            continue;
        }
        let i = spans.iter().position(|s| s.from <= item && item < s.to)?;
        out.push((spans[i].array_gpu, next[i]));
        next[i] += prims;
        item += 1;
    }
    Some(out)
}

/// Builds the twin of a bottom level from its kit with its arrays linked (one per part: `arrays`
/// and `spans` run alike), on `l`; with its own bytes. `array_bytes`: the arrays' share of memory.
#[allow(clippy::too_many_arguments)]
fn build_twin(
    l: &HostList,
    l4: &ID3D12GraphicsCommandList4,
    device: &ID3D12Device5,
    arrays: &[ID3D12Resource],
    spans: &[Span],
    array_bytes: u64,
    kit: &Arc<Kit>,
    contribution: u32,
) -> Option<(Twin, u64)> {
    let triangles: Vec<D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC> = kit
        .geoms
        .iter()
        // SAFETY: triangle descriptions (the kit holds only those).
        .map(|g| unsafe { g.desc.Anonymous.Triangles })
        .collect();
    let linkages: Vec<abi::LinkageDesc> = link_geometries(kit.geoms.iter().map(|g| (g.bake, g.prims)), spans)?
        .into_iter()
        .map(|(array, base_location)| abi::LinkageDesc {
            index_buffer: abi::AddressAndStride { start: 0, stride: 0 },
            index_format: 0,
            base_location,
            array,
        })
        .collect();
    let descs = twin_descs(kit, &triangles, &linkages);
    let flags = kit.flags & 0x1C;
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags as i32),
        NumDescs: descs.len() as u32,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: descs.as_ptr() },
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: plain inputs pointing at live descriptions.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
    if info.ResultDataMaxSizeInBytes == 0 {
        return None;
    }
    let resource = rt::buffer(
        info.ResultDataMaxSizeInBytes,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        "opacity micromap twin",
    )?;
    let scratch = rt::buffer(info.ScratchDataSizeInBytes.max(256), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "opacity micromap scratch")?;
    // SAFETY: live buffers.
    let (gpu, scratch_gpu) = unsafe { (resource.GetGPUVirtualAddress(), scratch.GetGPUVirtualAddress()) };
    // SAFETY: an open list; the descriptions (and what they point at) live through the call; the
    // kit's buffer was left readable by the offer.
    unsafe {
        l4.BuildRaytracingAccelerationStructure(
            &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: gpu,
                Inputs: inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch_gpu,
            },
            None,
        );
        l4.ResourceBarrier(&[rt::uav_barrier_for(&resource)]);
    }
    l.keep(&resource);
    l.keep(&scratch);
    if let Some(r) = &kit.resource {
        l.keep(r);
    }
    // The arrays the build reads (the earlier parts' were made in lists of their own, which keep
    // them only until they are reset: the registry's entry, which holds them otherwise, can end
    // while this list still runs): this list holds them too.
    for a in arrays {
        l.keep(a);
    }
    let own = info.ResultDataMaxSizeInBytes;
    Some((
        Twin {
            resource: Some(resource),
            gpu,
            contribution,
            _arrays: arrays.to_vec(),
            _kit: kit.clone(),
            bytes: own + array_bytes,
            ready: AtomicBool::new(false),
        },
        own,
    ))
}

/// The card's counters of the instance pass (from [`rt::OMM_AT_BYTES`] + 64, four dwords):
/// instances of structures that have a twin, of them given it, disabled for another
/// contribution, and disabled for an InstanceID with bit 23 clear.
const INSTANCE_COUNTERS_AT: u64 = 64;

/// What the card has written of the instance pass's counters (the change since the last look),
/// and of the read-back of top levels' instances. (The bakes' results are read once, when the list
/// of each batch is reset: [`Flight`].)
fn collect() {
    collect_instances();
    collect_pairs();
}

/// The change of the instance pass's counters since the last look.
fn collect_instances() {
    static LAST: Mutex<[u32; 4]> = Mutex::new([0; 4]);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now: Vec<Option<u32>> = (0..4).map(|i| rt::counts_dword(rt::OMM_AT_BYTES + INSTANCE_COUNTERS_AT + 4 * i)).collect();
    if let [Some(seen), Some(kept), Some(other), Some(flag)] = now[..] {
        let d = |n: u32, l: u32| u64::from(n.wrapping_sub(l));
        stats::instances(d(seen, last[0]), d(kept, last[1]), [d(other, last[2]), d(flag, last[3])]);
        *last = [seen, kept, other, flag];
    }
}

/// The count line, at most every five seconds while micromaps are on; called from the layer's
/// recording paths (no diagnostics build needed).
pub(crate) fn tick() {
    if !super::on() {
        return;
    }
    static AT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    {
        let mut at = AT.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        match *at {
            Some(t) if now.duration_since(t) < std::time::Duration::from_secs(5) => return,
            _ => *at = Some(now),
        }
    }
    collect();
    if let Some(line) = stats::report(rt::counters().is_some(), queue_split()) {
        tracing::info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `source` through the same compiler and profile as [`rt::pass`] (no device needed).
    fn compiles(source: &str) -> Result<(), String> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::core::{PCSTR, s};
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: the source lives through the call; out pointers ours.
        let r = unsafe {
            D3DCompile(source.as_ptr().cast(), source.len(), PCSTR::null(), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, Some(&mut errors))
        };
        r.map_err(|_| {
            errors
                .map(|e| {
                    // SAFETY: the blob's own bytes.
                    let b = unsafe { std::slice::from_raw_parts(e.GetBufferPointer().cast::<u8>(), e.GetBufferSize()) };
                    String::from_utf8_lossy(b).into_owned()
                })
                .unwrap_or_default()
        })
    }

    #[test]
    fn our_passes_compile_and_a_broken_one_does_not() {
        for (what, source) in [
            ("copy in", UP.to_owned()),
            ("copy out", OUT.to_owned()),
            ("mailbox", MAILBOX.to_owned()),
            ("instance pairs", PAIRS.to_owned()),
        ] {
            compiles(&source).unwrap_or_else(|e| panic!("{what}: {e}"));
        }
        // The instance pass as it is (the control) and with the twins' redirect.
        compiles(rt::INSTANCES).unwrap_or_else(|e| panic!("instances: {e}"));
        let omm = rt::instances_omm_source();
        assert_ne!(omm, rt::INSTANCES, "the redirect text was not inserted (an anchor of the plain pass changed)");
        assert!(omm.contains("twins.Load4") && omm.contains("ommc.InterlockedAdd(8"), "{omm}");
        compiles(&omm).unwrap_or_else(|e| panic!("instances with twins: {e}"));
        // The must-fail control: a pass that is not HLSL.
        assert!(compiles("this is not a shader").is_err());
    }

    #[test]
    fn micromap_entries_follow_the_baked_geometries_in_order() {
        let geoms = [(true, 10), (false, 7), (true, 5), (true, 1)];
        let one = [Span { from: 0, to: 3, first_prim: 100, array_gpu: 0xA000 }];
        let links = link_geometries(geoms.into_iter(), &one).expect("one span covers all three baked items");
        assert_eq!(links, vec![(0xA000, 100), (0, 0), (0xA000, 110), (0xA000, 115)]);
        // The must-fail control: a geometry that is not baked takes no entries, so the next one
        // does not start 7 later.
        assert_ne!(links[2].1, 100 + 10 + 7);
    }

    #[test]
    fn parts_in_different_arrays_each_link_their_own_array_and_base() {
        // Five baked geometries (3 triangles each) baked in two batches: items 0..2 into one
        // array (first entry 0), items 2..5 into another (first entry 40 of ITS batch).
        let geoms = [(true, 3), (true, 3), (false, 9), (true, 3), (true, 3), (true, 3)];
        let spans = [
            Span { from: 0, to: 2, first_prim: 0, array_gpu: 0xA000 },
            Span { from: 2, to: 5, first_prim: 40, array_gpu: 0xB000 },
        ];
        let links = link_geometries(geoms.into_iter(), &spans).unwrap();
        assert_eq!(links, vec![(0xA000, 0), (0xA000, 3), (0, 0), (0xB000, 40), (0xB000, 43), (0xB000, 46)]);
        // The must-fail control: with the later part missing the twin may not be built.
        assert_eq!(link_geometries(geoms.into_iter(), &spans[..1]), None);
    }

    #[test]
    fn the_array_build_is_one_description_of_the_array_type() {
        let desc = abi::ArrayDesc {
            histogram_entries: 1,
            histogram: 0,
            input_buffer: 0,
            per_micromap_descs: abi::AddressAndStride { start: 0, stride: 8 },
        };
        let i = omm_array_inputs(&desc);
        assert_eq!(i.NumDescs, 1, "the spec: NumDescs must be 1 for an array build");
        assert_eq!(i.Type.0, abi::STRUCTURE_TYPE_OMM_ARRAY);
    }

    #[test]
    fn a_geometry_the_title_marks_opaque_is_never_offered() {
        let mut d = D3D12_RAYTRACING_GEOMETRY_DESC { Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, ..Default::default() };
        d.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
        assert_eq!(offer_refusal(&d, false), Some(stats::Refusal::OpaqueGeometry));
        // The must-fail control: the same geometry non-opaque is not refused for that reason
        // (here for having no triangles in the description, which is the next check).
        d.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
        assert_ne!(offer_refusal(&d, false), Some(stats::Refusal::OpaqueGeometry));
        assert_eq!(offer_refusal(&d, true), Some(stats::Refusal::Dynamic));
    }

    #[test]
    fn the_contributions_are_read_from_the_titles_own_memory() {
        // Two instance descriptions as the title writes them: blas at dwords 14, 15, contribution
        // in the low 24 bits of dword 13 (flags above it).
        let mut descs = vec![[0u32; 16]; 2];
        descs[0][12] = 0xFF00_0005; // instance id 5, mask 0xFF
        descs[0][13] = 0x0300_0123; // flags 3, contribution 0x123
        descs[0][14] = 0xAABB_CCDD;
        descs[0][15] = 0x1;
        descs[1][13] = 77;
        descs[1][14] = 0x1000;
        let (pairs, failed) = read_pairs(descs.as_ptr() as u64, 2);
        assert!(!failed);
        assert_eq!(pairs, vec![(0x1_AABB_CCDD, 0x123), (0x1000, 77)]);
    }

    #[test]
    fn an_address_the_cpu_cannot_read_gives_no_pairs_and_says_so() {
        // The must-fail control of the 12-09 bug: `rt` handed `seen_top` the host copy's GPU
        // address, which is not process memory; the read failed on the first description, so no
        // bottom level was ever wanted. Here: an address no process memory has (the low page).
        let (pairs, failed) = read_pairs(0x40, 3);
        assert!(failed && pairs.is_empty());
    }

    // ---- the hook on every dispatch path; the instances' source (device free) ----

    /// The body of the method `sig` opens in `src`: up to the next line that closes a method (four
    /// spaces and a brace).
    fn body<'a>(src: &'a str, sig: &str) -> &'a str {
        let from = src.find(sig).unwrap_or_else(|| panic!("no `{sig}` in the source"));
        let rest = &src[from..];
        &rest[..rest.find("\n    }\n").map_or(rest.len(), |e| e + 7)]
    }

    /// The paths of the hook a method body has: `Some(path)` for each `omm_bake(..., Path::X)` call.
    fn hooked(body: &str) -> Vec<&'static str> {
        let mut paths = Vec::new();
        for (name, text) in [("Direct", "omm_bake(list, p, crate::omm::link::Path::Direct)"), ("Indirect", "omm_bake(list, p, crate::omm::link::Path::Indirect)")] {
            if body.contains(text) {
                paths.push(name);
            }
        }
        paths
    }

    #[test]
    fn every_path_a_title_program_is_dispatched_through_has_the_bake_hook() {
        // The 12-09 12:35 run: `State::dispatch` had the hook and `State::execute_indirect` did
        // not, so the program that holds the bake (dispatched indirectly) counted 0 dispatches.
        // (the file has CRLF line ends)
        let draw = include_str!("../draw.rs").replace("\r\n", "\n");
        let draw = &draw[..draw.find("#[cfg(test)]\nmod fixed_state_tests").expect("the first test module")];
        assert_eq!(hooked(body(draw, "pub(crate) fn dispatch(&mut self")), vec!["Direct"], "State::dispatch");
        assert_eq!(hooked(body(draw, "pub(crate) fn execute_indirect(")), vec!["Indirect"], "State::execute_indirect");
        // Every place of the file that records a compute dispatch or an indirect execution is in
        // one of those two (or is the hook's own bake dispatch): a third path must be hooked, so
        // this fails until it is.
        let mut sites = Vec::new();
        for needle in ["list.list.Dispatch(", "list.list.ExecuteIndirect("] {
            for (at, _) in draw.match_indices(needle) {
                let from = draw[..at].rfind("\n    pub(crate) fn ").max(draw[..at].rfind("\n    fn ")).expect("inside a method");
                sites.push(draw[from + 1..].lines().next().unwrap_or("").trim().to_owned());
            }
        }
        for site in &sites {
            assert!(
                site.starts_with("pub(crate) fn dispatch(")
                    || site.starts_with("pub(crate) fn execute_indirect(")
                    || site.starts_with("fn omm_bake(")
                    || site.starts_with("fn native_dispatch(")
                    || site.starts_with("fn native_konst_record(")
                    || site.starts_with("fn bounded_mesh_compute("),
                "a dispatch is recorded in `{site}`, which has no bake hook"
            );
        }
        // `bounded_mesh_compute` (the bounded mesh prepass) executes the compute form of a MESH
        // draw from a record of the layer's own: no compute program of the title's goes through
        // it, so the bake's program cannot. Its one caller is `State::execute_indirect`'s MESH arm.
        let mesh = "self.bounded_mesh_compute(";
        assert_eq!(draw.matches(mesh).count(), 1, "bounded_mesh_compute has one caller");
        let indirect = body(draw, "pub(crate) fn execute_indirect(");
        let call = indirect.find(mesh).expect("bounded_mesh_compute is called from State::execute_indirect");
        let arm = indirect[..call].rfind("MESH if bounded_serial.is_some() =>").expect("in the MESH arm");
        assert!(!indirect[arm..call].contains("DISPATCH"), "no compute kind between the MESH arm and the call");
        // `native_dispatch` (`crate::native`) records its own Dispatch, but only as a step of
        // `State::dispatch` after that path's hook: its one caller must be there, after the hook.
        let direct = body(draw, "pub(crate) fn dispatch(&mut self");
        let calls = draw.matches("self.native_dispatch(").count();
        assert_eq!(calls, 1, "native_dispatch has one caller");
        let hook = direct.find("omm_bake(list, p, crate::omm::link::Path::Direct)").expect("the direct hook");
        let call = direct.find("self.native_dispatch(").expect("native_dispatch is called from State::dispatch");
        assert!(hook < call, "native_dispatch runs after the direct bake hook");
        // The constants prepass is reached through either native path, after its bake hook.
        let indirect = body(draw, "pub(crate) fn execute_indirect(");
        assert_eq!(draw.matches("self.native_indirect(").count(), 1);
        let hook = indirect.find("omm_bake(list, p, crate::omm::link::Path::Indirect)").unwrap();
        assert!(hook < indirect.find("self.native_indirect(").unwrap());
        let prepass = "self.native_konst_record(";
        let callers = ["fn native_dispatch(", "fn native_indirect("]
            .map(|name| body(draw, name).matches(prepass).count());
        assert!(callers.iter().all(|&count| count > 0));
        assert_eq!(draw.matches(prepass).count(), callers.iter().sum::<usize>());
        assert!(sites.len() >= 4, "the scan found {} sites (the control that it looks at all)", sites.len());
    }

    #[test]
    fn the_old_indirect_path_without_the_hook_is_what_the_check_rejects() {
        // The must-fail control: `execute_indirect` as it was at 712df10 (no call) and the
        // direct path with the call inline.
        let old = "    pub(crate) fn execute_indirect(\n        &mut self,\n    ) -> bool {\n        if kind == DISPATCH {\n            self.observe_rr_dispatch(p);\n        }\n        true\n    }\n";
        assert!(hooked(body(old, "pub(crate) fn execute_indirect(")).is_empty());
        let new = old.replace("self.observe_rr_dispatch(p);", "self.observe_rr_dispatch(p);\n            if !self.omm_bake(list, p, crate::omm::link::Path::Indirect) { return false; }");
        assert_eq!(hooked(body(&new, "pub(crate) fn execute_indirect(")), vec!["Indirect"]);
    }

    #[test]
    fn an_indirect_dispatch_of_the_bake_program_is_counted_by_its_path() {
        let at = |a: stats::Admit| stats::snapshot().admission[a as usize];
        let (total, direct, indirect, other) = (
            at(stats::Admit::BakeProgramDispatch),
            at(stats::Admit::BakeDispatchDirect),
            at(stats::Admit::BakeDispatchIndirect),
            at(stats::Admit::OtherProgramDispatch),
        );
        assert!(count_dispatch(true, Path::Indirect));
        assert_eq!(at(stats::Admit::BakeProgramDispatch) - total, 1);
        assert_eq!(at(stats::Admit::BakeDispatchIndirect) - indirect, 1);
        assert_eq!(at(stats::Admit::BakeDispatchDirect) - direct, 0, "an indirect dispatch is not a direct one");
        assert!(count_dispatch(true, Path::Direct));
        assert_eq!(at(stats::Admit::BakeDispatchDirect) - direct, 1);
        // Another program is no bake dispatch (and counts only while geometries are queued).
        assert!(!count_dispatch(false, Path::Indirect));
        assert_eq!(at(stats::Admit::BakeProgramDispatch) - total, 2);
        assert!(at(stats::Admit::OtherProgramDispatch) >= other);
    }

    #[test]
    fn the_source_is_the_titles_memory_only_where_nothing_of_the_gpus_owns_the_array() {
        assert_eq!(source_of(false), Source::Title);
        assert_eq!(source_of(true), Source::Card);
    }

    /// The readings of the stale-read counter by `rt::read` (the reader of [`read_pairs`]).
    fn stale_reads_by_rt_read() -> u64 {
        crate::regions::stale_readers().iter().filter(|(at, ..)| at.contains("rt.rs")).map(|(_, n, _)| *n).sum()
    }

    #[test]
    fn a_gpu_owned_instance_array_is_never_read_for_contributions() {
        // A buffer of the write-combined heap the GPU owns (`crate::regions::take`), as the
        // ray-tracing scene objects' instance rings are: the title's bytes there are not the GPU's.
        let at = 0x6A6A_0000_0000u64;
        let count = 4u32;
        assert!(crate::regions::take(at as usize, 0x1000));
        assert!(instances_owned(at, count), "the array lies in a taken buffer");
        let reads = std::cell::Cell::new(0u32);
        let before = stale_reads_by_rt_read();
        let out = pairs_of_top(at, count, instances_owned(at, count), &|a, c| {
            reads.set(reads.get() + 1);
            read_pairs(a, c)
        });
        assert!(out.is_none(), "no pairs from title memory: the card's read is the source");
        assert_eq!(reads.get(), 0, "the title's bytes were not read");
        assert_eq!(stale_reads_by_rt_read(), before, "no read of a buffer the GPU owns was made");
        // The must-fail control: 712df10 read the same array with the same reader and the
        // counter said so (the 37 ERROR lines of the 12-09 12:35 run).
        let (_, failed) = read_pairs(at, count);
        assert!(failed, "(the address is not process memory)");
        assert!(stale_reads_by_rt_read() > before, "the old read of the array is a stale read the counter sees");
        // An array the GPU does not own is read from title memory, once.
        let free = pairs_of_top(0x6B6B_0000_0000, count, instances_owned(0x6B6B_0000_0000, count), &|a, c| {
            reads.set(reads.get() + 1);
            read_pairs(a, c)
        });
        assert!(free.is_some());
        assert_eq!(reads.get(), 1);
        crate::regions::untake(at as usize);
    }

    #[test]
    fn a_read_of_the_card_counts_only_what_landed_and_only_for_entries_that_existed() {
        // The header the card writes last says the request landed: an older request's header, an
        // unwritten one and one of another size do not.
        assert!(has_landed([MAGIC_PAIRS, 7, 120], 7, 120));
        assert!(!has_landed([MAGIC_PAIRS, 6, 120], 7, 120), "a header of the slot's last request");
        assert!(!has_landed([0, 7, 120], 7, 120), "not written yet");
        assert!(!has_landed([MAGIC_PAIRS, 7, 119], 7, 120));
        // An entry offered after the read was asked for is not named by it.
        assert!(applies_to(5, 6));
        assert!(!applies_to(6, 6));
        // The slots hold every pair the capacity says and start 256-aligned.
        assert!(SLOT_BYTES >= SLOT_HEADER + 12 * u64::from(SLOT_CAP));
        assert_eq!(SLOT_BYTES % 256, 0);
        assert_eq!(pair_of(&[0x0300_0123, 0xAABB_CCDD, 0x1]), (0x1_AABB_CCDD, 0x123));
    }

    // ---- the planner (device free) ----

    /// The wanted entries of a model, each `(items, next)`.
    fn model(entries: &[(usize, u32)]) -> Vec<(Vec<(u32, u32)>, usize)> {
        entries.iter().map(|&(n, prims)| ((0..n as u32).map(|g| (g, prims)).collect(), 0)).collect()
    }

    /// Runs the planner over the model as `service` does: a batch, then every slice's entry moves
    /// to the end of its slice, until a plan is empty. Returns the batch sizes in items.
    fn drive(m: &mut [(Vec<(u32, u32)>, usize)], max_items: usize, cap: u32) -> Vec<usize> {
        let mut sizes = Vec::new();
        for _ in 0..1000 {
            let p = {
                let w: Vec<Want> = m.iter().map(|(i, n)| Want { contribution: 7, items: i, next: *n }).collect();
                plan(&w, max_items, cap)
            };
            if p.items.is_empty() {
                break;
            }
            sizes.push(p.items.len());
            for s in &p.slices {
                m[s.who].1 = s.to;
            }
        }
        sizes
    }

    /// The batch the old `pick()` made: an entry whose items do not fit in the batch is skipped,
    /// never taken, never refused (the 12-09 11:35 run: 698 queued, 0 baked). Kept here as the
    /// must-fail control of the tests below.
    fn old_pick_sizes(m: &mut [(Vec<(u32, u32)>, usize)], max_items: usize, cap: u32) -> Vec<usize> {
        let mut sizes = Vec::new();
        for _ in 0..1000 {
            let (mut taken, mut prims) = (0usize, 0u32);
            let mut ends = Vec::new();
            for (k, (items, next)) in m.iter().enumerate() {
                if *next > 0 || items.is_empty() {
                    continue;
                }
                let p: u32 = items.iter().map(|i| i.1).sum();
                if taken + items.len() > max_items || (prims > 0 && prims + p > cap) {
                    continue;
                }
                taken += items.len();
                prims += p;
                ends.push((k, items.len()));
            }
            if taken == 0 {
                break;
            }
            sizes.push(taken);
            for (k, n) in ends {
                m[k].1 = n;
            }
        }
        sizes
    }

    #[test]
    fn an_entry_of_200_items_bakes_over_four_batches_and_ends_done() {
        let mut m = model(&[(200, 10)]);
        let sizes = drive(&mut m, MAX_ITEMS, 8192);
        assert_eq!(sizes, vec![64, 64, 64, 8], "four batches, none over {MAX_ITEMS} items");
        assert_eq!(m[0].1, m[0].0.len(), "the entry's items are all in batches: it is Done");
    }

    #[test]
    fn the_old_pick_leaves_an_entry_of_200_items_wanted_for_ever() {
        // The must-fail control: the same entry through the old rule is never taken.
        let mut m = model(&[(200, 10)]);
        let sizes = old_pick_sizes(&mut m, MAX_ITEMS, 8192);
        assert!(sizes.is_empty(), "the old rule took {sizes:?}");
        assert_eq!(m[0].1, 0, "nothing of it was baked: it stays Wanted");
        // ... and the control is not vacuous: an entry that fits is taken by the old rule too.
        let mut small = model(&[(60, 10)]);
        assert_eq!(old_pick_sizes(&mut small, MAX_ITEMS, 8192), vec![60]);
    }

    #[test]
    fn parts_of_one_entry_are_contiguous_and_cover_its_items_once() {
        let mut m = model(&[(200, 10)]);
        let mut seen = Vec::new();
        for _ in 0..4 {
            let p = {
                let w: Vec<Want> = m.iter().map(|(i, n)| Want { contribution: 7, items: i, next: *n }).collect();
                plan(&w, MAX_ITEMS, 8192)
            };
            assert_eq!(p.slices.len(), 1);
            let s = p.slices[0];
            assert_eq!(s.from, m[0].1, "a part starts where the last ended");
            assert_eq!(s.first, 0);
            // The items carry the geometry, the contribution, the triangles and the offset in the batch.
            for (k, it) in p.items.iter().enumerate() {
                assert_eq!(it[0] as usize, s.from + k);
                assert_eq!(it[1], 7);
                assert_eq!(it[2], 10);
                assert_eq!(it[3], 10 * k as u32);
                seen.push(it[0]);
            }
            m[0].1 = s.to;
        }
        assert_eq!(seen, (0..200).collect::<Vec<u32>>());
    }

    #[test]
    fn a_batch_takes_the_end_of_one_entry_and_the_start_of_the_next() {
        // 100 items + 100 items: batches of 64 do not line up with the entries.
        let mut m = model(&[(100, 4), (100, 4)]);
        let p = {
            let w: Vec<Want> = m.iter().map(|(i, n)| Want { contribution: 1, items: i, next: *n }).collect();
            plan(&w, MAX_ITEMS, 8192)
        };
        assert_eq!(p.slices, vec![Slice { who: 0, from: 0, to: 64, first: 0 }]);
        assert_eq!(p.stop, Stop::ItemSlots);
        m[0].1 = 64;
        let sizes = drive(&mut m, MAX_ITEMS, 8192);
        assert_eq!(sizes.iter().sum::<usize>(), 136, "36 left of the first, 100 of the second");
        assert!(m.iter().all(|(i, n)| *n == i.len()));
        assert!(sizes.iter().all(|n| *n <= MAX_ITEMS));
    }

    #[test]
    fn the_primitive_cap_ends_a_batch_but_one_item_is_always_taken() {
        // Items of 3000 triangles under a cap of 8192: two fit, the third waits.
        let mut m = model(&[(5, 3000)]);
        let p = {
            let w: Vec<Want> = m.iter().map(|(i, n)| Want { contribution: 1, items: i, next: *n }).collect();
            plan(&w, MAX_ITEMS, 8192)
        };
        assert_eq!((p.items.len(), p.prims, p.stop), (2, 6000, Stop::PrimsCap));
        assert_eq!(drive(&mut m, MAX_ITEMS, 8192), vec![2, 2, 1]);
        // One item over the cap alone is taken (it cannot be split: a triangle range of a
        // geometry is one item), so it is never starved.
        let mut big = model(&[(1, 20_000)]);
        assert_eq!(drive(&mut big, MAX_ITEMS, 8192), vec![1]);
    }

    #[test]
    fn an_entry_with_nothing_left_or_nothing_to_bake_takes_no_slot() {
        let items: Vec<(u32, u32)> = vec![(0, 5), (1, 5)];
        let w = [
            Want { contribution: 1, items: &items, next: 2 },
            Want { contribution: 1, items: &[], next: 0 },
        ];
        let p = plan(&w, MAX_ITEMS, 8192);
        assert!(p.items.is_empty() && p.slices.is_empty());
        assert_eq!(p.stop, Stop::Taken);
    }

    // ---- LARP-OMM-4: one recorder, reserved batches, result slots, paced asks (device free) ----

    use stats::TEST_TURN as TURN;

    /// A kit without a device (the registry's accounting does not need one).
    fn kit_of(bakes: &[(u32, u32)]) -> Arc<Kit> {
        Arc::new(Kit { resource: None, geoms: Vec::new(), flags: 0, bytes: 0, bakes: bakes.to_vec(), ready: AtomicBool::new(true) })
    }

    /// What `offer` does for an entry, without the card: every geometry counted offered (queued),
    /// the entry kitted.
    fn offer_for_test(dest: u64, bakes: &[(u32, u32)]) {
        for _ in bakes {
            stats::offered();
        }
        reg().insert(dest, Entry { kit: kit_of(bakes), stage: Stage::Kitted, progress: Progress::default(), born: next_born() });
    }

    fn want_for_test(dest: u64, contribution: u32) {
        want_from(&mut reg(), &[(dest, contribution)], u64::MAX);
    }

    /// The entry leaves the registry as `ended` does (that needs the switch on).
    fn end_for_test(dest: u64) {
        let old = reg().remove(&dest);
        if let Some(e) = old {
            end(e);
        }
    }

    /// The gauge of queued geometries against the registry's own count of what is queued: both
    /// as the change since `(q0, total0)`.
    fn unexplained(q0: u64, total0: u64) -> i64 {
        (stats::queued() as i64 - q0 as i64) - (queue_split().total() as i64 - total0 as i64)
    }

    /// The batch's items as (entry, geometry) and its result slots.
    fn taken(b: &Batch) -> Vec<(u64, u32)> {
        b.owners.iter().flat_map(|o| o.items.clone().map(|k| (o.dest, b.items[k][0]))).collect()
    }

    /// Lets the card's results of `b` be read: each item counted done, its slot free.
    fn settle(b: &Batch) {
        for (k, it) in b.items.iter().enumerate() {
            let sum = u64::from(it[2]) * 64;
            stats::baked(u64::from(it[2]), 64, sum / 2, sum / 4, sum / 4, 0);
            slots().free(b.slot0 + k);
        }
    }

    const A: u64 = 0xA11C_0001_0000;
    const B: u64 = 0xA11C_0002_0000;
    const C: u64 = 0xA11C_0003_0000;

    #[test]
    fn two_picks_never_take_the_same_geometry_and_the_queue_stays_explained() {
        let _t = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let before = stats::snapshot();
        let (q0, total0) = (before.queued, queue_split().total());
        let slots0 = slots().in_use();
        // A: five items of 3000 triangles (two fit a batch of 8192), B: four small ones.
        let five: Vec<(u32, u32)> = (0..5).map(|g| (g, 3000)).collect();
        offer_for_test(A, &five);
        offer_for_test(B, &[(0, 10), (1, 10), (2, 10), (3, 10)]);
        want_for_test(A, 7);
        want_for_test(B, 9);
        assert_eq!(unexplained(q0, total0), 0, "offered and wanted");
        // Two threads that reach `service` one after the other (the second before the first has
        // recorded anything: the title records on several threads) pick again and again.
        let (b1, b2, b3) = (pick(), pick(), pick());
        let (t1, t2, t3) = (taken(&b1), taken(&b2), taken(&b3));
        let all: Vec<(u64, u32)> = t1.iter().chain(&t2).chain(&t3).copied().collect();
        let mut unique = all.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), all.len(), "a geometry was picked twice: {all:?}");
        assert!(!t1.is_empty() && !t2.is_empty() && !t3.is_empty());
        // Their result slots do not overlap either.
        let ranges: Vec<std::ops::Range<usize>> = [&b1, &b2, &b3].iter().map(|b| b.slot0..b.slot0 + b.items.len()).collect();
        assert!(ranges[0].end <= ranges[1].start && ranges[1].end <= ranges[2].start, "{ranges:?}");
        // What was taken is in flight; the gauge says what the registry says.
        assert_eq!(stats::snapshot().in_flight - before.in_flight, all.len() as u64);
        assert_eq!(unexplained(q0, total0), 0, "reserved geometries left the queue once");
        // A's structure is built again while its first batch is in flight: what `end` counts is
        // what is still queued of it, and that is all.
        end_for_test(A);
        assert_eq!(unexplained(q0, total0), 0, "the end of an entry with a batch in flight");
        for b in [&b1, &b2, &b3] {
            settle(b);
        }
        end_for_test(B);
        let after = stats::snapshot();
        assert_eq!(after.unaccounted(), before.unaccounted(), "every geometry ended in one place");
        assert_eq!((after.queued, after.in_flight), (before.queued, before.in_flight));
        assert_eq!(slots().in_use(), slots0, "every slot is free again");
    }

    /// `pick` as 800b0d9 had it for the entries' progress: nothing moved until the batch was
    /// recorded, so a second pick before that planned from the same `next`.
    fn old_pick_view(items: &[(u32, u32)], next: usize) -> Vec<[u32; 4]> {
        let w = [Want { contribution: 7, items, next }];
        plan(&w, MAX_ITEMS, 8192).items
    }

    #[test]
    fn the_old_pick_takes_the_same_items_for_two_threads_and_counts_them_out_twice() {
        // The must-fail control of the 12-09 12:53 run (batches recorded 5, items 68, 26 unread
        // results = 2 x 13, `unexplained -13`).
        let items = vec![(0u32, 3000u32); 5];
        let first = old_pick_view(&items, 0);
        let second = old_pick_view(&items, 0);
        assert_eq!(first, second, "both threads were given the same two items");
        assert!(!first.is_empty());
        // The old gauge: `end` counts what the entry has queued, which still included the
        // batch (the entry's progress had not moved), then `submitted` counts the batch out of
        // the queue again: the gauge falls below what the registry holds (here, another entry's
        // three geometries, of which the gauge keeps one).
        let (mut gauge, registry_other) = (2 + 3i64, 3i64);
        gauge -= 2; // `end` of the 2 geometries queued of the ended entry
        gauge = (gauge - 2).max(0); // `submitted` for the 2 items of its batch
        assert_eq!(gauge - registry_other, -2, "unexplained went negative");
    }

    #[test]
    fn a_batch_that_could_not_be_recorded_is_refused_whole_and_its_slots_are_free() {
        let _t = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let before = stats::snapshot();
        let (q0, total0) = (before.queued, queue_split().total());
        let slots0 = slots().in_use();
        let five: Vec<(u32, u32)> = (0..5).map(|g| (g, 3000)).collect();
        offer_for_test(C, &five);
        want_for_test(C, 3);
        let b = pick();
        assert_eq!(b.items.len(), 2, "two items of 3000 under the cap of 8192");
        assert_eq!(slots().in_use(), slots0 + 2);
        fail_batch(&b, stats::Refusal::NoBakeContext);
        let after = stats::snapshot();
        assert_eq!(unexplained(q0, total0), 0);
        assert_eq!(after.unaccounted(), before.unaccounted());
        assert_eq!(after.refused[stats::Refusal::NoBakeContext as usize] - before.refused[stats::Refusal::NoBakeContext as usize], 5);
        assert_eq!((after.queued, after.in_flight), (before.queued, before.in_flight));
        assert_eq!(slots().in_use(), slots0, "the slots of a batch that never ran are free");
        assert!(matches!(reg().get(&C).map(|e| &e.stage), Some(Stage::Refused)), "not tried again");
        end_for_test(C);
    }

    #[test]
    fn a_result_that_does_not_add_up_does_not_block_the_next_batch() {
        let expected = 100 * 64;
        assert_eq!(finished_state(expected, expected), ResultState::Landed);
        assert_eq!(finished_state(expected, expected / 2), ResultState::Short);
        // Written twice (two batches picked the same items): more than the item has.
        assert_eq!(finished_state(expected, 2 * expected), ResultState::Over);
        // Never written (its list never ran): short, and final once the list is reset.
        assert_eq!(finished_state(expected, 0), ResultState::Short);
        // The must-fail control: 800b0d9 read a result only when it added up exactly and held
        // the next batch while any result was unread: a doubled result was never read.
        let old_reads = |expected: u64, found: u64| found == expected;
        assert!(!old_reads(expected, 2 * expected), "a doubled result stayed unread for ever");
        let old_wants = |unread: usize| unread == 0;
        assert!(!old_wants(26), "26 unread results held every later batch (bake in flight 17,293)");
        // Now: 26 slots held by results that never come leave the rest free for the next batch.
        let mut s = Slots::new();
        s.take(0, 26);
        assert_eq!(s.longest_run(), (26, RESULT_SLOTS - 26));
    }

    #[test]
    fn result_slots_are_runs_that_come_back_when_the_batch_is_settled() {
        let mut s = Slots::new();
        assert_eq!(s.longest_run(), (0, RESULT_SLOTS));
        s.take(0, 10);
        s.take(10, 20);
        assert_eq!(s.longest_run(), (30, RESULT_SLOTS - 30));
        // The first batch's results are read: its slots are free; the second's are not.
        for k in 0..10 {
            s.free(k);
        }
        assert_eq!(s.longest_run(), (30, RESULT_SLOTS - 30), "the run behind is the longest");
        assert_eq!(s.in_use(), 20);
        // A full area has no run.
        let mut full = Slots::new();
        full.take(0, RESULT_SLOTS);
        assert_eq!(full.longest_run().1, 0);
    }

    #[test]
    fn a_batch_is_recorded_once_a_frame_and_again_when_the_frame_does_not_advance() {
        let t0 = Instant::now();
        assert!(budget_open(None, 5, t0));
        assert!(!budget_open(Some((5, t0)), 5, t0 + Duration::from_millis(3)), "the frame's batch is recorded");
        assert!(budget_open(Some((5, t0)), 6, t0 + Duration::from_millis(3)), "the next frame");
        assert!(budget_open(Some((5, t0)), 5, t0 + BATCH_SPACING), "a frame number that stands still does not stop the bake");
        // Over 100 frames of 2.3 dispatches of the tracer each (17,301 in the 12-09 run's 3
        // minutes): at most one batch a frame; without the budget every dispatch could record.
        let (mut last, mut batches, mut dispatches) = (None, 0u32, 0u32);
        for frame in 0..100u64 {
            for d in 0..3u64 {
                let now = t0 + Duration::from_micros(frame * 22_000 + d * 7_000);
                dispatches += 1;
                if budget_open(last, frame, now) {
                    last = Some((frame, now));
                    batches += 1;
                }
            }
        }
        assert_eq!(batches, 100);
        assert!(dispatches > batches, "the control: {dispatches} dispatches would each have recorded one");
    }

    #[test]
    fn one_recorder_at_a_time() {
        use std::sync::Barrier;
        // Two threads each try to take the recorder and hold it past a barrier: one gets it.
        let barrier = Barrier::new(2);
        let got = AtomicU64::new(0);
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    let mine = Exclusive::take();
                    barrier.wait();
                    if mine.is_some() {
                        got.fetch_add(1, Ordering::Relaxed);
                    }
                    barrier.wait();
                });
            }
        });
        assert_eq!(got.load(Ordering::Relaxed), 1, "exactly one thread records");
        assert!(Exclusive::take().is_some(), "released when it is dropped");
        // The must-fail control: 800b0d9 looked ("is anything in flight?") and then recorded; two
        // threads that both looked before either recorded both went in.
        let flag = AtomicBool::new(false);
        let barrier = Barrier::new(2);
        let both = AtomicU64::new(0);
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    let free = !flag.load(Ordering::Acquire);
                    barrier.wait();
                    if free {
                        flag.store(true, Ordering::Release);
                        both.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        assert_eq!(both.load(Ordering::Relaxed), 2, "check-then-act lets both in");
    }

    #[test]
    fn the_card_read_back_is_paced_and_costs_a_fraction_of_a_pass_a_build() {
        let t0 = Instant::now();
        // Four top levels rebuilt every frame (28,835 builds in 3 minutes at 800b0d9: about 4 a
        // frame), 240 frames of 22 ms.
        let (mut book, mut asked, mut max_in_frame) = (AskBook::new(), 0u32, 0u32);
        for frame in 1..=240u64 {
            let mut this = 0;
            for top in 0..4u64 {
                let now = t0 + Duration::from_micros(frame * 22_000 + top * 100);
                if let Ask::Now(0) = book.due(0x70_0000 + top, 1200, frame, now) {
                    asked += 1;
                    this += 1;
                }
            }
            max_in_frame = max_in_frame.max(this);
        }
        assert!(max_in_frame <= ASKS_PER_FRAME, "{max_in_frame} asks in one frame");
        assert!(asked <= 4 * 240 / ASK_EVERY_FRAMES as u32 + 4, "{asked} asks in 240 frames");
        assert!(asked >= 4 * 240 / 30, "every top is still asked now and then: {asked}");
        // The must-fail control: 800b0d9 asked for every build.
        assert_eq!(4 * 240, 960);
        assert!(960 > 10 * asked, "paced {asked} against 960");
    }

    #[test]
    fn a_top_level_larger_than_a_slot_is_read_in_windows_that_cover_it() {
        let t0 = Instant::now();
        let count = 34_439u32;
        let (mut book, mut covered) = (AskBook::new(), Vec::new());
        let mut frame = 1u64;
        for _ in 0..4 {
            let now = t0 + Duration::from_millis(frame * 22);
            let Ask::Now(first) = book.due(0xB16, count, frame, now) else { panic!("due") };
            covered.push((first, (count - first).min(SLOT_CAP)));
            frame += ASK_EVERY_FRAMES;
        }
        assert_eq!(covered, vec![(0, 16384), (16384, 16384), (32768, 1671), (0, 16384)]);
        let once: u32 = covered[..3].iter().map(|w| w.1).sum();
        assert_eq!(once, count, "the first three windows cover the top level once");
        // The must-fail control: 800b0d9 read the first slot's worth only, every time: the
        // 18,055 instances over it were never read.
        assert_eq!(count - SLOT_CAP, 18_055);
    }

    #[test]
    fn a_top_level_asked_lately_or_a_frame_that_is_full_is_not_asked() {
        let t0 = Instant::now();
        let mut book = AskBook::new();
        assert_eq!(book.due(1, 100, 10, t0), Ask::Now(0));
        assert_eq!(book.due(2, 100, 10, t0), Ask::Now(0));
        assert_eq!(book.due(3, 100, 10, t0), Ask::FrameFull, "two asks a frame");
        assert_eq!(book.due(1, 100, 11, t0 + Duration::from_millis(22)), Ask::Lately);
        assert_eq!(book.due(3, 100, 11, t0 + Duration::from_millis(22)), Ask::Now(0), "the next frame's");
        // By time too where the frame number stands still.
        assert_eq!(book.due(1, 100, 10, t0 + ASK_EVERY), Ask::Now(0));
        // A top level asked 24 frames ago is due though little time passed.
        assert_eq!(book.due(2, 100, 10 + ASK_EVERY_FRAMES, t0 + Duration::from_millis(100)), Ask::Now(0));
    }

    // ---- the hang and the flicker of the 12-09 17:43 run (a0cc3b0, b1709-5ommon) ----

    /// A free function of this file, from its signature to the closing brace at column 0.
    fn fn_body<'a>(src: &'a str, sig: &str) -> &'a str {
        let from = src.find(sig).unwrap_or_else(|| panic!("no `{sig}` in the source"));
        let rest = &src[from..];
        &rest[..rest.find("
}
").map_or(rest.len(), |e| e + 3)]
    }

    fn twin_for_test(contribution: u32) -> Arc<Twin> {
        Arc::new(Twin {
            resource: None,
            gpu: 0x7000_0000,
            contribution,
            _arrays: Vec::new(),
            _kit: kit_of(&[(0, 10)]),
            bytes: 0,
            ready: AtomicBool::new(false),
        })
    }

    /// A batch of `prims` items, in the slots from `slot0` (taken), as a list holds it.
    fn flight_for_test(slot0: usize, prims: &[u32]) -> Flight {
        slots().take(slot0, prims.len());
        // (each geometry leaves the queue for the card, as `pick` does, and ends when its result is read)
        for _ in prims {
            stats::submitted(0);
        }
        let items = prims
            .iter()
            .enumerate()
            .map(|(k, p)| ResultSlot { prims: u64::from(*p), micro: 64, at: 4096 + 16 * (slot0 + k) as u64, slot: slot0 + k, ns: 0, counted: true })
            .collect();
        Flight { id: next_flight(), items, owners: Vec::new(), finished: false }
    }

    /// What a card that ran `ran` of the items whole, `twice` of them twice and the rest not at all
    /// wrote: the reader `finish_with` takes.
    fn card_wrote(f: &Flight, whole: usize, twice: usize) -> impl Fn(u64) -> Option<u32> + use<> {
        let results: Vec<(u64, u64)> = f
            .items
            .iter()
            .enumerate()
            .map(|(k, r)| {
                let n = r.prims * r.micro;
                (r.at, if k < whole { n } else if k < whole + twice { 2 * n } else { 0 })
            })
            .collect();
        // (all of a result in its first of three dwords: only the sum is read)
        move |at| results.iter().find(|(a, _)| at == a + 4).map(|(_, n)| *n as u32).or(Some(0))
    }

    /// 0 of the three dwords, as an item's slot reads before the card writes it.
    fn old_twin_of(stage: &Stage) -> bool {
        matches!(stage, Stage::Done(_))
    }

    #[test]
    fn a_twin_whose_list_has_not_finished_is_not_named_by_a_top_level() {
        let _t = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let dest = 0xA11C_0010_0000u64;
        offer_for_test(dest, &[(0, 10)]);
        let twin = twin_for_test(5);
        reg().get_mut(&dest).expect("offered").stage = Stage::Done(twin.clone());
        // The twin is recorded (the stage is Done, as `service` sets it) and its list has not been
        // reset: no top level names it. At a0cc3b0 `twin_of` answered at once: a top level built in
        // a list the title submitted ahead of the twin's (or one whose twin list never ran) traced a
        // structure the card had not built.
        assert!(old_twin_of(&reg().get(&dest).expect("there").stage), "the control: a0cc3b0 named it");
        assert!(twin_of(dest).is_none(), "recorded is not built");
        // Its list is reset with the result of its one item adding up: it is named.
        let mut f = flight_for_test(40, &[10]);
        f.owners.push(FlightOwner { items: 0..1, done: outcome(), twin: Some(twin.clone()) });
        let read = card_wrote(&f, 1, 0);
        f.finish_with(&read);
        let named = twin_of(dest).expect("published once its list finished sound");
        assert_eq!((named.gpu, named.contribution), (0x7000_0000, 5));
        end_for_test(dest);
    }

    #[test]
    fn a_list_reset_with_results_short_or_over_withholds_the_twin_and_frees_every_slot() {
        let _t = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let slots0 = slots().in_use();
        let before = stats::snapshot();
        let dest = 0xA11C_0011_0000u64;
        offer_for_test(dest, &[(0, 10), (1, 10), (2, 10)]);
        let twin = twin_for_test(3);
        reg().get_mut(&dest).expect("offered").stage = Stage::Done(twin.clone());
        // Three items: the first ran whole, the second twice, the third never ran (the batches of
        // b1709-5ommon: 95 over, 255 never landed).
        let mut f = flight_for_test(100, &[10, 10, 10]);
        let done = outcome();
        f.owners.push(FlightOwner { items: 0..3, done: done.clone(), twin: Some(twin.clone()) });
        assert_eq!(slots().in_use(), slots0 + 3);
        let read = card_wrote(&f, 1, 1);
        f.finish_with(&read);
        assert_eq!(done.load(Ordering::Acquire), UNSOUND);
        assert!(twin_of(dest).is_none(), "a twin whose bake did not add up is never named");
        assert_eq!(slots().in_use(), slots0, "every slot is free again, whatever its result said");
        assert_eq!(stats::snapshot().twins_withheld - before.twins_withheld, 1);
        // The control: a0cc3b0 kept the slot of a result that never came out of use for ever
        // (`Lost`), and exhausted all 256 slots that way within 15 s.
        let old_frees = |s: ResultState| matches!(s, ResultState::Landed | ResultState::Over);
        assert!(!old_frees(ResultState::Short), "the old rule leaves the slot used");
        let mut leaked = Slots::new();
        for k in 0..RESULT_SLOTS {
            leaked.take(k, 1);
            if old_frees(finished_state(64, 0)) {
                leaked.free(k);
            }
        }
        assert_eq!(leaked.longest_run().1, 0, "the old rule: every result that never landed took its slot for good");
        end_for_test(dest);
    }

    #[test]
    fn a_list_dropped_without_the_card_settles_its_batch() {
        let _t = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let slots0 = slots().in_use();
        let f = flight_for_test(150, &[7, 7]);
        let done = outcome();
        let mut f = f;
        f.owners.push(FlightOwner { items: 0..2, done: done.clone(), twin: None });
        assert_eq!(slots().in_use(), slots0 + 2);
        // (the list is reset: nothing of the card can be read here, which is short)
        drop(f);
        assert_eq!(slots().in_use(), slots0);
        assert_eq!(done.load(Ordering::Acquire), UNSOUND);
    }

    #[test]
    fn the_last_part_of_an_entry_waits_for_the_lists_of_the_parts_before_it() {
        let _t = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let before = stats::snapshot();
        let (q0, total0) = (before.queued, queue_split().total());
        let slots0 = slots().in_use();
        let dest = 0xA11C_0012_0000u64;
        // Three items of 3000 triangles: two fit a batch of 8192 and the third is the last part.
        offer_for_test(dest, &[(0, 3000), (1, 3000), (2, 3000)]);
        want_for_test(dest, 9);
        let b1 = pick();
        assert_eq!(b1.items.len(), 2);
        let part1 = outcome();
        // (what `service` pushes for the part it recorded)
        reg().get_mut(&dest).expect("wanted").progress.parts.push(Part {
            span: Span { from: 0, to: 2, first_prim: 0, array_gpu: 0xA000 },
            array: None,
            share: 0,
            done: part1.clone(),
        });
        // The control: a0cc3b0's plan took the last part at once, whatever the list of the part
        // before it did.
        let items = [(0u32, 3000u32), (1, 3000), (2, 3000)];
        assert_eq!(plan(&[Want { contribution: 9, items: &items, next: 2 }], MAX_ITEMS, 8192).items.len(), 1);
        {
            let r = reg();
            assert!(waits_for_parts(r.get(&dest).expect("there")), "the list of part 1 is not reset");
        }
        let held = pick();
        assert!(held.items.is_empty(), "the last part is not recorded while an earlier part's list is not reset");
        // Its list is reset sound: the last part is taken.
        part1.store(SOUND, Ordering::Release);
        let b2 = pick();
        assert_eq!(b2.items.len(), 1, "the last part follows");
        settle(&b1);
        settle(&b2);
        end_for_test(dest);
        assert_eq!(unexplained(q0, total0), 0);
        assert_eq!(slots().in_use(), slots0);
    }

    #[test]
    fn an_entry_with_an_unsound_part_is_refused_and_not_baked_on() {
        let _t = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let before = stats::snapshot();
        let (q0, total0) = (before.queued, queue_split().total());
        let slots0 = slots().in_use();
        let dest = 0xA11C_0013_0000u64;
        offer_for_test(dest, &[(0, 3000), (1, 3000), (2, 3000)]);
        want_for_test(dest, 9);
        let b1 = pick();
        assert_eq!(b1.items.len(), 2);
        reg().get_mut(&dest).expect("wanted").progress.parts.push(Part {
            span: Span { from: 0, to: 2, first_prim: 0, array_gpu: 0xA000 },
            array: None,
            share: 0,
            done: Arc::new(AtomicU8::new(UNSOUND)),
        });
        let held = pick();
        assert!(held.items.is_empty(), "nothing is baked on an array that is not whole");
        let after = stats::snapshot();
        assert_eq!(after.refused[stats::Refusal::BuildFailed as usize] - before.refused[stats::Refusal::BuildFailed as usize], 1, "its last item is refused");
        assert!(matches!(reg().get(&dest).map(|e| &e.stage), Some(Stage::Refused)));
        settle(&b1);
        end_for_test(dest);
        assert_eq!(unexplained(q0, total0), 0);
        assert_eq!(slots().in_use(), slots0);
    }

    #[test]
    fn a_bottom_level_whose_kit_copy_has_not_run_is_not_wanted_yet() {
        let _t = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let dest = 0xA11C_0014_0000u64;
        stats::offered();
        let kit = Arc::new(Kit { resource: None, geoms: Vec::new(), flags: 0, bytes: 0, bakes: vec![(0, 10)], ready: AtomicBool::new(false) });
        reg().insert(dest, Entry { kit: kit.clone(), stage: Stage::Kitted, progress: Progress::default(), born: next_born() });
        want_from(&mut reg(), &[(dest, 4)], u64::MAX);
        assert!(matches!(reg().get(&dest).map(|e| &e.stage), Some(Stage::Kitted)), "the copy of its inputs is not through its list");
        // (the control: a0cc3b0 made it wanted at the first sighting, and baked a twin from it)
        // Its list is reset: the next sighting wants it.
        drop(KitReady(kit));
        want_from(&mut reg(), &[(dest, 4)], u64::MAX);
        assert!(matches!(reg().get(&dest).map(|e| &e.stage), Some(Stage::Wanted(4))));
        end_for_test(dest);
    }

    #[test]
    fn a_top_level_holds_the_whole_twin_and_a_twin_build_holds_its_arrays() {
        // (CRLF-safe: the files may have either)
        let rt = include_str!("../rt.rs").replace("\r\n", "\n");
        let rt = &rt[..rt.find("#[cfg(test)]").unwrap_or(rt.len())];
        assert!(rt.contains("twins: Vec<Arc<crate::omm::link::Twin>>"), "Holds carries the twins");
        assert!(rt.contains("twin_holds.push(t);"), "live() puts the twin it names in the holds");
        // The control: a0cc3b0 pushed the twin's buffer only; the arrays and the kit lived in the
        // registry's entry, which ends when the bottom level is built again.
        assert!(!rt.contains("buffers.push(resource);"), "the buffer alone is what a0cc3b0 held");
        let me = include_str!("link.rs").replace("\r\n", "\n");
        let build = fn_body(&me, "fn build_twin(");
        assert!(build.contains("for a in arrays") && build.contains("l.keep(a);"), "the twin's list keeps the arrays it reads");
        let service = fn_body(&me, "pub(crate) fn service(");
        assert!(service.contains("l.hold(Box::new(flight));"), "the batch is held by its list");
        let twin_of_fn = fn_body(&me, "pub(crate) fn twin_of(");
        assert!(twin_of_fn.contains("t.published()"), "a twin is named only once published");
    }

    #[test]
    fn the_removal_line_names_the_batches_in_the_air_and_the_twins() {
        let _t = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let b = Batch { items: vec![[0, 1, 10, 0]], owners: Vec::new(), prims: 10, slot0: 200 };
        let f = Flight::new(&b, 64, 0, 0xABC000, 8192);
        f.note_twin(0xA11C_0015_0000, 0xDEF000, 4096);
        let text = {
            let g = FLIGHTS.lock().unwrap_or_else(|e| e.into_inner());
            removal_text(&g, &stats::snapshot(), 77)
        };
        assert!(text.contains("array 0xabc000 (8192 bytes)"), "{text}");
        assert!(text.contains("twin of 0xa11c00150000 at 0xdef000 (4096 bytes)"), "{text}");
        assert!(text.contains("frame now 77"), "{text}");
        drop(f);
        assert!(!FLIGHTS.lock().unwrap_or_else(|e| e.into_inner()).values().any(|n| n.array.0 == 0xABC000), "gone when its list was reset");
    }
}
