//! RR-COMPUTE (`LARP_RR_QUEUE`, unset: nothing changes): Ray Reconstruction's evaluation on the
//! host's own compute queue.
//!
//! - `compute`: the title's list is cut where its upscaler dispatch stands (`crate::list::rr_cut`).
//!   The evaluation is recorded into a compute list of its own between the two parts, and the
//!   submission ([`steps`], `crate::host`) gives the queues, in this order: the part before and a
//!   signal (the fork) to the graphics queue; a wait for it, the evaluation and a signal (the join)
//!   to the compute queue; a wait for the join, then everything else, to the graphics queue.
//! - `alt`: `graphics` and `compute` in turn, in the blocks of `LARP_SWITCH_PHASES` (`builds\phase.py`).
//! - The control port's `rr_queue` sets it in a running game ([`set_live`]).
//!
//! Why the picture is the same: the feature, its history and its parameters are the ones the
//! graphics path has; its inputs are written by graphics work ahead of the fork alone, and nothing
//! writes them before the join, as the graphics queue stands there (the next frame's first lists
//! clear and write the depth it reads) and later compute work is behind it on its own queue; and
//! nothing reads its output before the join. What is left to overlap with it is therefore nothing:
//! the line counts what ran in its window, and how long the next frame's first lists stood ready.
//!
//! A frame that cannot go this way is evaluated on the graphics queue as before, with the reason
//! counted ([`Refusal`]).

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::*};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, Interface};

use crate::barriers::Texture;
use crate::host::{Host, HostList};
use crate::object::This;
use crate::queues::{COMPUTE, GRAPHICS};

const SWITCH: &str = "LARP_RR_QUEUE";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Ask {
    Graphics = 1,
    Compute = 2,
    Alt = 3,
}

impl Ask {
    fn name(self) -> &'static str {
        match self {
            Ask::Graphics => "graphics",
            Ask::Compute => "compute",
            Ask::Alt => "alt",
        }
    }
}

fn parse(value: &str) -> Option<Ask> {
    match value.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "off" | "graphics" => Some(Ask::Graphics),
        "1" | "on" | "compute" => Some(Ask::Compute),
        "alt" => Some(Ask::Alt),
        _ => None,
    }
}

/// What is asked ([`Ask`] as its number; 0: the environment was not read yet).
static ASKED: AtomicU8 = AtomicU8::new(0);

fn asked() -> Ask {
    match ASKED.load(Relaxed) {
        1 => return Ask::Graphics,
        2 => return Ask::Compute,
        3 => return Ask::Alt,
        _ => {}
    }
    let value = std::env::var(SWITCH).unwrap_or_default();
    let ask = parse(&value).unwrap_or_else(|| {
        tracing::warn!("{SWITCH}=\"{value}\" is none of graphics, compute, alt: NOTHING CHANGED");
        Ask::Graphics
    });
    if ASKED.compare_exchange(0, ask as u8, Relaxed, Relaxed).is_ok() && ask != Ask::Graphics {
        tracing::info!("{SWITCH}={}: Ray Reconstruction is evaluated on the host's compute queue{}", ask.name(), if ask == Ask::Alt {
            " and on the graphics queue in turn (LARP_SWITCH_PHASES; measuring)"
        } else {
            ""
        });
    }
    asked()
}

/// The control port's `rr_queue`: from the next evaluation on. What was asked before, and now.
pub fn set_live(value: &str) -> Result<(&'static str, &'static str), String> {
    let ask = parse(value).ok_or("rr_queue: graphics, compute or alt")?;
    if ask != Ask::Graphics && !crate::queues::async_compute() {
        return Err("rr_queue: the host has no compute queue (LARP_ASYNC_COMPUTE=1 at the start)".into());
    }
    let was = asked();
    ASKED.store(ask as u8, Relaxed);
    Ok((was.name(), ask.name()))
}

/// Why an evaluation stays on the graphics queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum Refusal {
    /// It is asked for there (`alt`'s turn).
    Turn,
    /// The host has no compute queue of its own (`LARP_ASYNC_COMPUTE`, `LARP_ONE_QUEUE`).
    NoQueue,
    /// The device was removed, or a send of one failed.
    Lost,
    /// NVIDIA refused an evaluation on a compute list: none is tried again.
    Refused,
    /// The feature was made at this dispatch, on the title's list: the first one, another size
    /// (the window, the quality), other settings.
    Made,
    /// Frames are generated: they read the title's inputs on queues and at times of their own.
    FrameGeneration,
    /// `LARP_CAPTURE`: pictures and passes are read back in the order of one queue.
    Capture,
    /// The frame graph records (`LARP_FRAME_GRAPH`), which models one queue.
    FrameGraph,
    /// The title's list is none of its graphics queue's, or no list could be made.
    List,
    /// An input or the output rests in a state a compute list does not take.
    State,
}

const REFUSALS: [(Refusal, &str); 10] = [
    (Refusal::Turn, "asked for there"),
    (Refusal::NoQueue, "no compute queue"),
    (Refusal::Lost, "device lost"),
    (Refusal::Refused, "refused by NVIDIA"),
    (Refusal::Made, "feature just made"),
    (Refusal::FrameGeneration, "frame generation"),
    (Refusal::Capture, "capture"),
    (Refusal::FrameGraph, "frame graph"),
    (Refusal::List, "no list"),
    (Refusal::State, "an input's state"),
];

/// What [`refusal`] goes by.
#[derive(Clone, Copy, Debug)]
struct Now {
    turn: bool,
    queue: bool,
    lost: bool,
    refused: bool,
    made: bool,
    generating: bool,
    capture: bool,
    frame_graph: bool,
    graphics_list: bool,
}

fn refusal(now: Now) -> Option<Refusal> {
    [
        (!now.turn, Refusal::Turn),
        (!now.queue, Refusal::NoQueue),
        (now.lost, Refusal::Lost),
        (now.refused, Refusal::Refused),
        (now.made, Refusal::Made),
        (now.generating, Refusal::FrameGeneration),
        (now.capture, Refusal::Capture),
        (now.frame_graph, Refusal::FrameGraph),
        (!now.graphics_list, Refusal::List),
    ]
    .into_iter()
    .find_map(|(no, why)| no.then_some(why))
}

static LOST: AtomicBool = AtomicBool::new(false);
static REFUSED: AtomicBool = AtomicBool::new(false);
/// A list of ours was made: the sends look for them ([`sending`]).
static SENDING: AtomicBool = AtomicBool::new(false);

static ON_COMPUTE: AtomicU64 = AtomicU64::new(0);
static KEPT: [AtomicU64; REFUSALS.len()] = [const { AtomicU64::new(0) }; REFUSALS.len()];
static INSTEAD: AtomicU64 = AtomicU64::new(0);
static MOVED: AtomicU64 = AtomicU64::new(0);
static UNKNOWN: AtomicU64 = AtomicU64::new(0);
static BEHIND: AtomicU64 = AtomicU64::new(0);

fn keep(why: Refusal) {
    KEPT[why as usize].fetch_add(1, Relaxed);
}

fn held<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(|e| e.into_inner())
}

/// Super Resolution upscaled a frame in Ray Reconstruction's place: on the graphics queue.
pub(crate) fn instead() {
    INSTEAD.fetch_add(1, Relaxed);
}

/// NVIDIA refused an evaluation on a compute list.
pub(crate) fn refused_by_nvidia(result: u32) {
    if !REFUSED.swap(true, Relaxed) {
        tracing::warn!("{SWITCH}: Ray Reconstruction refused a compute list ({result:#x}); it stays on the graphics queue");
    }
}

// Layouts.

/// A layout nothing has: what a texture's is answered with where it is not known.
const NOT_KNOWN: u32 = 0x7fff_fff0;

/// Whether a texture in host layout `layout` is taken to one of every queue before a compute list
/// uses it: the direct queue's own layouts (`D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_*`, 18 to 23), and
/// the depth read's.
fn direct_only(layout: u32) -> bool {
    matches!(layout, 5 | 18..=23)
}

/// The barriers that bring what the evaluation reads (`inputs`) and writes (`out`) to layouts a
/// compute list takes, for the list before it, and back, for the one after; none where one rests
/// in a state of the layer's that a compute list does not read or write it in.
fn passage(list: &HostList, inputs: &[This], out: This) -> Option<(Vec<Texture>, Vec<Texture>)> {
    const READ: u32 = 0x40;
    const WRITE: u32 = 0x8;
    let (mut there, mut back) = (Vec::new(), Vec::new());
    for (this, write) in inputs.iter().map(|&i| (i, false)).chain([(out, true)]) {
        if this.is_null() {
            continue;
        }
        let (copy, _) = crate::resource::host_side(this)?;
        if let Some(rest) = copy.rest() {
            // (One of the layer's own goes back to its rest at the list's end.)
            if rest & if write { WRITE } else { READ } == 0 {
                return None;
            }
            continue;
        }
        for (sub, layout) in list.layouts_for_read_copy(&copy, NOT_KNOWN) {
            if layout == NOT_KNOWN {
                // (The output's is answered only if it is one that reads.)
                UNKNOWN.fetch_add(u64::from(!write), Relaxed);
            } else if direct_only(layout) {
                let [to, from] = crate::barriers::to_every_queue(&copy.texture, sub, layout, write);
                there.push(to);
                back.push(from);
            }
        }
    }
    MOVED.fetch_add(there.len() as u64, Relaxed);
    Some((there, back))
}

// Recording.

/// An evaluation's compute list, open, with what the title's list goes on in behind it.
pub(crate) struct Side {
    pub(crate) list: HostList,
    pub(crate) fresh: HostList,
    pub(crate) after: After,
}

/// What the part of the title's list behind the evaluation begins with.
pub(crate) struct After {
    back: Vec<Texture>,
    slot: Option<u64>,
}

/// Where this evaluation goes: a compute list for it, or none, and then it is recorded into the
/// title's host list `list` as ever. `made`: the feature was made at this dispatch. `inputs`: the
/// title's textures it reads (the guides of our own conversion rest in a state of every queue);
/// `out`: the one it writes.
pub(crate) fn open(list: &HostList, made: bool, inputs: impl FnOnce() -> Vec<This>, out: This) -> Option<Side> {
    let ask = asked();
    if ask == Ask::Graphics && !SENDING.load(Relaxed) {
        return None;
    }
    let host = crate::host::host()?;
    let now = Now {
        turn: match ask {
            Ask::Graphics => false,
            Ask::Compute => true,
            Ask::Alt => crate::barriers::alt_phase(),
        },
        queue: crate::queues::async_compute(),
        // SAFETY: a plain query.
        lost: LOST.load(Relaxed) || unsafe { host.device.GetDeviceRemovedReason() }.is_err(),
        refused: REFUSED.load(Relaxed),
        made,
        generating: crate::dlssfg::generated_each() != 0 || (crate::slfg::live() && crate::dlssfg::asked_count() != 0),
        capture: crate::capture::on(),
        frame_graph: crate::framegraph::armed(),
        graphics_list: !list.compute(),
    };
    if let Some(why) = refusal(now) {
        keep(why);
        return None;
    }
    if fences(host).is_none() {
        keep(Refusal::Lost);
        return None;
    }
    let Some((side, fresh)) = crate::list::rr_lists() else {
        keep(Refusal::List);
        return None;
    };
    let Some((there, back)) = passage(list, &inputs(), out) else {
        side.close();
        fresh.close();
        keep(Refusal::State);
        return None;
    };
    let slot = begin_slot();
    if !note(&side.list, slot.unwrap_or(u64::MAX)) {
        side.close();
        fresh.close();
        keep(Refusal::List);
        return None;
    }
    SENDING.store(true, Release);
    crate::barriers::record_textures(&list.list, &there);
    stamp(&list.list, slot, Mark::GraphicsEnds);
    stamp(&side.list, slot, Mark::Starts);
    Some(Side { list: side, fresh, after: After { back, slot } })
}

impl Side {
    /// The evaluation was recorded: its list ends.
    pub(crate) fn recorded(&self) {
        stamp(&self.list.list, self.after.slot, Mark::Ends);
        self.list.close();
        ON_COMPUTE.fetch_add(1, Relaxed);
    }

    /// It was not: neither list is used.
    pub(crate) fn dropped(self) {
        self.list.close();
        self.fresh.close();
    }
}

impl After {
    /// `list`, the part of the title's list behind the evaluation, begins.
    pub(crate) fn begin(&self, list: &HostList) {
        stamp(&list.list, self.slot, Mark::GraphicsGoesOn);
        crate::barriers::record_textures(&list.list, &self.back);
        // (What it begins with is in none of the list's own notes: with nothing of the title's
        // behind it, it would be left out of its submission.)
        list.noted_barrier();
    }
}

// Sending.

const KEY: GUID = GUID::from_u128(0x5d0c_2f0e_77a1_4b53_9a41_8e0d_35c6_1b7a);

/// Marks `list` as an evaluation's, with its slot.
fn note(list: &ID3D12GraphicsCommandList, slot: u64) -> bool {
    // SAFETY: a live list; the runtime copies the 8 bytes.
    unsafe { list.SetPrivateData(&KEY, 8, Some((&raw const slot).cast())) }.is_ok()
}

/// The slot of `list`, if it is an evaluation's.
fn slot_of(list: &ID3D12CommandList) -> Option<u64> {
    let (mut bytes, mut slot) = (8u32, 0u64);
    // SAFETY: a live list; at most 8 bytes are written to `slot`.
    unsafe {
        (list.GetType() == D3D12_COMMAND_LIST_TYPE_COMPUTE
            && list.GetPrivateData(&KEY, &mut bytes, Some((&raw mut slot).cast())).is_ok()
            && bytes == 8)
            .then_some(slot)
    }
}

/// Whether host list `list` is an evaluation's.
pub(crate) fn is_ours(list: &ID3D12GraphicsCommandList) -> bool {
    sending() && list.cast::<ID3D12CommandList>().is_ok_and(|l| slot_of(&l).is_some())
}

/// Whether the graphics queue's sends may have an evaluation's list among them.
pub(crate) fn sending() -> bool {
    SENDING.load(Acquire)
}

/// One step of a graphics send with evaluations' lists in it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// These lists go to the graphics queue.
    Graphics(Range<usize>),
    /// The graphics queue signals the fork; the compute queue waits for it, runs these lists and
    /// signals the join; the graphics queue waits for that. Nothing sent to the graphics queue
    /// later starts before the evaluation has ended: no reader of its output, no writer of its
    /// inputs, and no signal another queue, the processor or a present goes by.
    Evaluate(Range<usize>),
}

/// The steps of a send whose list `i` is an evaluation's where `ours[i]`.
pub(crate) fn steps(ours: &[bool]) -> Vec<Step> {
    let mut steps = Vec::new();
    let mut from = 0;
    while from < ours.len() {
        let to = from + ours[from..].iter().take_while(|&&o| o == ours[from]).count();
        steps.push(if ours[from] { Step::Evaluate(from..to) } else { Step::Graphics(from..to) });
        from = to;
    }
    steps
}

/// The steps of a send of `lists` to the graphics queue, if one of them is an evaluation's.
pub(crate) fn steps_of(lists: &[Option<ID3D12CommandList>]) -> Option<Vec<Step>> {
    if !sending() {
        return None;
    }
    let ours: Vec<bool> = lists.iter().map(|l| l.as_ref().is_some_and(|l| slot_of(l).is_some())).collect();
    ours.contains(&true).then(|| steps(&ours))
}

/// The calls of a [`Step::Evaluate`], each made by `call` on its queue, in order. The join is
/// waited for only once its signal is on the compute queue: a call that fails leaves the graphics
/// queue waiting for nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Call {
    SignalFork,
    WaitForkRunSignalJoin,
    WaitJoin,
}

pub(crate) fn calls<E>(mut call: impl FnMut(Call) -> Result<(), E>) -> Result<(), E> {
    call(Call::SignalFork)?;
    call(Call::WaitForkRunSignalJoin)?;
    call(Call::WaitJoin)
}

pub(crate) struct Fences {
    pub(crate) fork: ID3D12Fence,
    pub(crate) join: ID3D12Fence,
}

pub(crate) fn fences(host: &Host) -> Option<&'static Fences> {
    static FENCES: OnceLock<Option<Fences>> = OnceLock::new();
    FENCES
        .get_or_init(|| {
            // SAFETY: plain object creation.
            let make = || unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok();
            let made = make().zip(make()).map(|(fork, join)| Fences { fork, join });
            if made.is_none() {
                tracing::warn!("{SWITCH}: no fences for the compute queue; Ray Reconstruction stays on the graphics queue");
            }
            made
        })
        .as_ref()
}

/// The value the next evaluation's fences are signalled with.
static VALUE: AtomicU64 = AtomicU64::new(0);

/// The value for an evaluation that goes to the queues now, in the order of the graphics queue.
pub(crate) fn next_value() -> u64 {
    VALUE.fetch_add(1, AcqRel) + 1
}

/// `lists`, evaluations', are on their way with the fences at `value`.
pub(crate) fn sent(lists: &[Option<ID3D12CommandList>], value: u64) {
    let now = crate::queue::system_timestamp();
    let frame = PRESENTS.load(Relaxed);
    let mut pending = held(&PENDING);
    for slot in lists.iter().flatten().filter_map(slot_of) {
        if let Some(p) = pending.iter_mut().find(|p| p.slot == slot) {
            (p.value, p.sent, p.frame) = (value, now, frame);
            NEXT.store(slot + 1, Relaxed);
        }
    }
}

/// A send could not be made: the evaluations stay on the graphics queue from here on.
pub(crate) fn failed(error: &windows::core::Error) {
    LOST.store(true, Relaxed);
    tracing::error!(%error, "{SWITCH}: Ray Reconstruction's list could not be sent to the compute queue; it stays on the graphics queue");
}

/// Presents made behind the corresponding frame submissions.
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// A present was made: the submissions from here on are the next frame's.
pub(crate) fn present_made() {
    PRESENTS.fetch_add(1, Relaxed);
}

/// The slot and one whose next frame has sent nothing to the graphics queue yet (0: none).
static NEXT: AtomicU64 = AtomicU64::new(0);

/// A submission of the title's is about to go to host queue `queue`: how early the next frame's
/// first one stood ready, and the compute queue's that stand behind a running evaluation.
pub(crate) fn submission(queue: usize) {
    if !sending() {
        return;
    }
    if queue == COMPUTE {
        let latest = VALUE.load(Acquire);
        // SAFETY: a plain query.
        let running = crate::host::host().and_then(fences).is_some_and(|f| unsafe { f.join.GetCompletedValue() } < latest);
        BEHIND.fetch_add(u64::from(running), Relaxed);
        return;
    }
    let next = NEXT.load(Relaxed);
    if next == 0 {
        return;
    }
    let mut pending = held(&PENDING);
    match pending.iter_mut().find(|p| p.slot + 1 == next) {
        Some(p) if PRESENTS.load(Relaxed) > p.frame => p.next = crate::queue::system_timestamp(),
        Some(_) => return,
        None => {}
    }
    NEXT.store(0, Relaxed);
}

// The card's time.

/// The four timestamps of an evaluation, each resolved by the list that takes it.
#[derive(Clone, Copy)]
#[repr(u64)]
enum Mark {
    GraphicsEnds = 0,
    Starts = 1,
    Ends = 2,
    GraphicsGoesOn = 3,
}

const MARKS: u64 = 4;
/// More evaluations than run in the second between two reports and the flights in the air.
const SLOTS: u64 = 512;

struct Stamps {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// `back`, mapped for good.
    at: usize,
}

// SAFETY: free-threaded D3D12 objects, and a mapping whose slots are one evaluation's each.
unsafe impl Send for Stamps {}
// SAFETY: as above.
unsafe impl Sync for Stamps {}

impl Stamps {
    fn new(device: &ID3D12Device) -> Option<Stamps> {
        let count = (SLOTS * MARKS) as u32;
        let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(count) * 8,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let (mut heap, mut back) = (None::<ID3D12QueryHeap>, None::<ID3D12Resource>);
        let mut at = std::ptr::null_mut();
        // SAFETY: plain object creation; a read-back buffer may stay mapped.
        unsafe {
            device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 },
                    &mut heap,
                )
                .ok()?;
            device
                .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
                .ok()?;
            back.as_ref()?.Map(0, None, Some(&mut at)).ok()?;
        }
        crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &readback, back.as_ref()?);
        crate::hostmem::query_heap(crate::hostmem::Pool::Diagnostics, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, count, heap.as_ref()?);
        Some(Stamps { heap: heap?, back: back?, at: at as usize })
    }

    fn words(&self, slot: u64) -> *mut u64 {
        (self.at as *mut u64).wrapping_add(((slot % SLOTS) * MARKS) as usize)
    }
}

fn stamps() -> Option<&'static Stamps> {
    static STAMPS: OnceLock<Option<Stamps>> = OnceLock::new();
    STAMPS.get_or_init(|| Stamps::new(&crate::host::host()?.device)).as_ref()
}

/// An evaluation whose timestamps are not read yet; `value` 0: not sent yet.
struct Pending {
    slot: u64,
    made: Instant,
    value: u64,
    /// The processor's clock at its send and at the next frame's first graphics submission (0: none).
    sent: u64,
    next: u64,
    /// The presents made at its send ([`PRESENTS`]).
    frame: u64,
}

static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());

fn begin_slot() -> Option<u64> {
    static NEXT_SLOT: AtomicU64 = AtomicU64::new(0);
    let stamps = stamps()?;
    let mut pending = held(&PENDING);
    if pending.len() >= SLOTS as usize / 2 {
        return None;
    }
    let slot = NEXT_SLOT.fetch_add(1, Relaxed);
    // SAFETY: this slot's words of our mapping: its last use is `SLOTS / 2` evaluations or more ago.
    unsafe { std::ptr::write_bytes(stamps.words(slot), 0, MARKS as usize) };
    pending.push(Pending { slot, made: Instant::now(), value: 0, sent: 0, next: 0, frame: 0 });
    Some(slot)
}

fn stamp(list: &ID3D12GraphicsCommandList, slot: Option<u64>, mark: Mark) {
    let (Some(slot), Some(stamps)) = (slot, stamps()) else { return };
    let at = (slot % SLOTS) * MARKS + mark as u64;
    // SAFETY: an open list, our heap and our read-back buffer, which has room for every slot.
    unsafe {
        list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, at as u32);
        list.ResolveQueryData(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, at as u32, 1, &stamps.back, at * 8);
    }
}

/// One evaluation's times, in ms.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Times {
    /// From its send to its fence.
    sent_to_fence: f64,
    /// From the end of the graphics work before it to its start, and from its end to the graphics
    /// queue's next work: the two crossings, and what the compute queue still had to run.
    to_start: f64,
    to_graphics: f64,
    own: f64,
    /// Of its own time, with graphics-queue work running beside it.
    beside: f64,
    /// Of its own time, with the next frame's first graphics submission ready and waiting.
    ready: f64,
}

/// `marks` in ms of one clock, in the order of [`Mark`]; `sent`, and `next` if there was one, too.
fn times(marks: [f64; 4], sent: f64, next: Option<f64>) -> Times {
    let [before, start, end, after] = marks;
    let own = (end - start).max(0.0);
    Times {
        sent_to_fence: end - sent,
        to_start: start - before,
        to_graphics: after - end,
        own,
        beside: ((before - start).max(0.0) + (end - after).max(0.0)).min(own),
        ready: next.map_or(0.0, |n| (end - n.max(start)).clamp(0.0, own)),
    }
}

#[derive(Default)]
struct Landed {
    n: u64,
    sum: Times,
    ready_in: u64,
    lost: u64,
}

fn processor_hz() -> f64 {
    static HZ: OnceLock<f64> = OnceLock::new();
    *HZ.get_or_init(|| {
        let mut hz = 0i64;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut hz) };
        hz.max(1) as f64
    })
}

/// Reads the evaluations that have run.
fn land(host: &Host) -> Landed {
    let mut landed = Landed::default();
    let (Some(stamps), Some(fences)) = (stamps(), fences(host)) else { return landed };
    let (Some(graphics), Some(compute)) = (host.queue_calibration(GRAPHICS), host.queue_calibration(COMPUTE)) else { return landed };
    // SAFETY: a plain query.
    let done = unsafe { fences.join.GetCompletedValue() };
    // The processor's clock in ms from the graphics queue's calibration, and a card's on it.
    let base = graphics[1];
    let processor = |t: u64| (t as i64).wrapping_sub(base as i64) as f64 / processor_hz() * 1e3;
    let card = |[at, then, hz]: [u64; 3], t: u64| processor(then) + (t as i64).wrapping_sub(at as i64) as f64 / hz.max(1) as f64 * 1e3;
    held(&PENDING).retain(|p| {
        let old = p.made.elapsed() > Duration::from_secs(5);
        if p.value == 0 || p.value > done {
            landed.lost += u64::from(old);
            return !old;
        }
        // SAFETY: this slot's words of our mapping, written by the card before the fences and the
        // submission's end; one not written yet is 0.
        let marks: [u64; 4] = std::array::from_fn(|i| unsafe { stamps.words(p.slot).add(i).read_volatile() });
        if marks.contains(&0) {
            landed.lost += u64::from(old);
            return !old;
        }
        let on = [graphics, compute, compute, graphics];
        let t = times(
            std::array::from_fn(|i| card(on[i], marks[i])),
            processor(p.sent),
            (p.next != 0).then(|| processor(p.next)),
        );
        landed.n += 1;
        landed.ready_in += u64::from(t.ready > 0.0);
        let s = &mut landed.sum;
        s.sent_to_fence += t.sent_to_fence;
        s.to_start += t.to_start;
        s.to_graphics += t.to_graphics;
        s.own += t.own;
        s.beside += t.beside;
        s.ready += t.ready;
        false
    });
    landed
}

/// The report line, with the frame-rate line (`crate::host`); none while the switch is off and was
/// off since the start.
pub(crate) fn report() {
    let ask = ASKED.load(Relaxed);
    if ask <= Ask::Graphics as u8 && !sending() {
        return;
    }
    let Some(host) = crate::host::host() else { return };
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let on = take(&ON_COMPUTE);
    let kept: Vec<(u64, &str)> = REFUSALS.iter().map(|&(why, name)| (take(&KEPT[why as usize]), name)).collect();
    tracing::info!("{}", line(asked(), on, &kept, take(&INSTEAD), &land(host), [take(&BEHIND), take(&MOVED), take(&UNKNOWN)]));
}

fn line(ask: Ask, on: u64, kept: &[(u64, &str)], instead: u64, landed: &Landed, [behind, moved, unknown]: [u64; 3]) -> String {
    let reasons: Vec<String> = kept.iter().filter(|(n, _)| *n > 0).map(|(n, name)| format!("{name} {n}")).collect();
    let n = landed.n.max(1) as f64;
    let s = &landed.sum;
    format!(
        "RR queue ({SWITCH}={}): {on} evaluations on the compute queue, {} on the graphics queue ({}), {instead} frames by Super \
         Resolution; of {} timed, ms each: own {:.3}, from its send to its fence {:.3}, graphics end to its start {:.3}, its end to \
         graphics again {:.3}, graphics-queue work inside its window {:.3}; the next frame's first graphics submission stood ready \
         {:.3} ms of it (in {}); compute submissions behind an unfinished one {behind}; textures moved to a layout of every queue \
         {moved}, layouts not known {unknown}, not timed {}",
        ask.name(),
        kept.iter().map(|(n, _)| n).sum::<u64>(),
        if reasons.is_empty() { "-".to_owned() } else { reasons.join(", ") },
        landed.n,
        s.own / n,
        s.sent_to_fence / n,
        s.to_start / n,
        s.to_graphics / n,
        s.beside / n,
        s.ready / n,
        landed.ready_in,
        landed.lost,
    )
}

#[cfg(test)]
mod tests;
