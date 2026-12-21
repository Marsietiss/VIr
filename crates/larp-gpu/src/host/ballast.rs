//! Larp-perf, `LARP_LANE_BALLAST`: a made-up compute load of a known size on the host's compute
//! queue, started with a named part of the title's frame, to measure how many ms of compute the
//! card takes beside that part and what they cost the frame. A fake: nothing of the title's
//! moves or is touched, the picture is the same, and the frame can only get longer.
//!
//! `<kind>:<ms>@<where>`, up to [`MOST`] joined by `;`:
//! - kind `t`: one large dispatch; `s`: a chain of small ones with a barrier behind each;
//! - ms: what it takes on the card by itself (0: the cuts and marks alone);
//! - where: `first` (the frame's first graphics lists), 8 to 16 digits of a compute program's
//!   hash (the list with its first dispatch of the frame), `rr` (Ray Reconstruction's list);
//! - `+serial` behind it: the graphics queue waits for the load. The control: all of the load
//!   must then show in the frame.
//!
//! `live` arms the switch with nothing on until the control port's `lane_ballast` gives such a
//! text (or `off`). `LARP_LANE_BALLAST_ALT=1`: off and on in turn (`LARP_SWITCH_PHASES`).
//!
//! Order. The processor sends up to a frame ahead of the card, so a load merely handed to the
//! compute queue would run before the part it is to run beside. The graphics queue therefore
//! signals [`Rig::began`] right before the named list, the compute queue waits for that, runs the
//! load and signals [`Rig::ended`]; nobody waits for the end but a `+serial` load and one being
//! sized ([`calls`]). Both go to the queues under the submission lock, the signal first, so no
//! queue can wait for something that is still to be sent.
//!
//! The title's own compute lists sent later stand behind the load on the compute queue: counted,
//! with the most it can have held them up ([`Landed::held_up`]).
//!
//! Needs a second lane (`LARP_ASYNC_COMPUTE=1`, not `LARP_ONE_QUEUE=1`): without one it refuses
//! and says so, as two direct queues run one after the other and would show the plain sum.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, s};

use super::{Host, HostList};
use crate::queues::{COMPUTE, GRAPHICS};

const SWITCH: &str = "LARP_LANE_BALLAST";
const ALT: &str = "LARP_LANE_BALLAST_ALT";

/// Loads at once; the bits of [`HostList`]'s tag below [`RR`].
pub(crate) const MOST: usize = 4;
/// The tag's bit of a list Ray Reconstruction was recorded into.
const RR: u32 = 1 << MOST;
/// The most ms asked of one load: far below the card's time limit for a list (2 s), and more than
/// any part of a frame has room for.
const MOST_MS: f64 = 20.0;
/// Runs of one load that may be on their way at once. One more is left out and counted.
const SLOTS: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    /// One large dispatch; its size is each thread's turns.
    One,
    /// Dispatches one behind the other; its size is how many.
    Chain,
}

#[derive(Clone, Debug, PartialEq)]
enum Where {
    First,
    /// The start of a compute program's hash, as the logs write it.
    Program(String),
    Rr,
}

#[derive(Clone, Debug, PartialEq)]
struct Spec {
    kind: Kind,
    ms: f64,
    at: Where,
    serial: bool,
}

impl std::fmt::Display for Spec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match self.kind {
            Kind::One => 't',
            Kind::Chain => 's',
        };
        let at = match &self.at {
            Where::First => "first",
            Where::Program(hash) => hash,
            Where::Rr => "rr",
        };
        write!(f, "{kind}:{}@{at}{}", self.ms, if self.serial { "+serial" } else { "" })
    }
}

fn said(specs: &[Spec]) -> String {
    if specs.is_empty() { "off".to_owned() } else { specs.iter().map(Spec::to_string).collect::<Vec<_>>().join(";") }
}

/// The loads a value names; none for `off`, `0` and nothing at all.
fn parse(text: &str) -> Result<Vec<Spec>, String> {
    let text = text.trim().to_ascii_lowercase();
    if matches!(text.as_str(), "" | "0" | "off" | "false" | "no") {
        return Ok(Vec::new());
    }
    let specs = text.split(';').map(|one| spec(one.trim())).collect::<Result<Vec<_>, _>>()?;
    if specs.len() > MOST {
        return Err(format!("{} loads, {MOST} at most", specs.len()));
    }
    Ok(specs)
}

fn spec(text: &str) -> Result<Spec, String> {
    let bad = |why: &str| format!("'{text}': {why}; <t|s>:<ms>@<first|rr|program hash>[+serial]");
    let (load, at) = text.split_once('@').ok_or_else(|| bad("no '@'"))?;
    let (kind, ms) = load.split_once(':').ok_or_else(|| bad("no ':'"))?;
    let kind = match kind.trim() {
        "t" => Kind::One,
        "s" => Kind::Chain,
        _ => return Err(bad("the kind is t or s")),
    };
    let ms: f64 = ms.trim().parse().map_err(|_| bad("no number of ms"))?;
    if !(0.0..=MOST_MS).contains(&ms) {
        return Err(bad(&format!("0 to {MOST_MS} ms")));
    }
    let (at, serial) = match at.trim().strip_suffix("+serial") {
        Some(at) => (at.trim(), true),
        None => (at.trim(), false),
    };
    let at = match at {
        "first" => Where::First,
        "rr" => Where::Rr,
        hash if (8..=16).contains(&hash.len()) && hash.bytes().all(|b| b.is_ascii_hexdigit()) => Where::Program(hash.to_owned()),
        _ => return Err(bad("where is first, rr or 8 to 16 digits of a program's hash")),
    };
    Ok(Spec { kind, ms, at, serial })
}

/// Why no load can run here.
fn refusal(second_lane: bool) -> Option<&'static str> {
    (!second_lane).then_some(
        "no second lane: it needs LARP_ASYNC_COMPUTE=1 and not LARP_ONE_QUEUE=1 (two direct queues run one after the other \
         and would show the plain sum)",
    )
}

/// What a load's size has to be for its ms: run by itself, a few runs at one size, the size moved
/// in proportion until their middle one is right.
#[derive(Clone, Debug, PartialEq)]
struct Sizer {
    asked: f64,
    most: u32,
    size: u32,
    /// The runs landed at `size`.
    runs: Vec<f64>,
    tries: u32,
    state: Sized,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Sized {
    Not,
    /// With its ms alone.
    Done(f64),
    /// With the ms it got to.
    Failed(f64),
}

/// Runs at a size before it is judged, and sizes tried.
const RUNS: usize = 3;
const TRIES: u32 = 14;
/// How near is right, and how near is good enough when the tries are used up (the brief's).
const NEAR: f64 = 0.05;
const ENOUGH: f64 = 0.15;

impl Sizer {
    fn new(kind: Kind, asked: f64, size: Option<u32>) -> Sizer {
        // (the most: 20 ms of it many times over on a fast card; the chain's is commands to record)
        let (first, most) = match kind {
            Kind::One => (400, 400_000),
            Kind::Chain => (200, 20_000),
        };
        let state = if asked == 0.0 { Sized::Done(0.0) } else { Sized::Not };
        let size = if asked == 0.0 { 0 } else { size.unwrap_or(first) };
        Sizer { asked, most, size, runs: Vec::new(), tries: 0, state }
    }

    /// A run of `size` took `ms` by itself. Runs of a size tried before are nothing to this one.
    fn landed(&mut self, size: u32, ms: f64) {
        if self.state != Sized::Not || size != self.size {
            return;
        }
        self.runs.push(ms);
        if self.runs.len() < RUNS {
            return;
        }
        self.runs.sort_by(f64::total_cmp);
        let middle = self.runs[RUNS / 2];
        self.runs.clear();
        self.tries += 1;
        let off = (middle / self.asked - 1.0).abs();
        if off <= NEAR {
            self.state = Sized::Done(middle);
            return;
        }
        let by = (self.asked / middle.max(1e-3)).clamp(0.125, 8.0);
        let next = ((f64::from(self.size) * by).round() as u32).clamp(1, self.most);
        if self.tries >= TRIES || next == self.size {
            self.state = if off <= ENOUGH { Sized::Done(middle) } else { Sized::Failed(middle) };
            return;
        }
        self.size = next;
    }
}

/// The calls that put a load beside the graphics queue's next list, in order.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Call {
    /// The graphics queue: its time, then the signal that everything before has run.
    GraphicsMarksAndSignals,
    /// The compute queue: waits for that signal, runs the load, signals its end.
    ComputeWaitsRunsAndSignals,
    /// The graphics queue waits for the load's end.
    GraphicsWaits,
}

/// Nothing is made to wait for a call that failed.
fn calls<E>(serial: bool, mut make: impl FnMut(Call) -> Result<(), E>) -> Result<(), E> {
    make(Call::GraphicsMarksAndSignals)?;
    make(Call::ComputeWaitsRunsAndSignals)?;
    if serial { make(Call::GraphicsWaits) } else { Ok(()) }
}

/// What a frame has had so far.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Frame {
    /// Its first graphics lists went.
    begun: bool,
    /// By load.
    fired: [bool; MOST],
}

/// The loads that start in a graphics submission of lists tagged `tags`: before which list, and
/// which. Each once a frame.
fn points(specs: &[Spec], frame: &mut Frame, tags: &[u32]) -> Vec<(usize, usize)> {
    let mut points = Vec::new();
    if tags.is_empty() {
        return points;
    }
    let first = !std::mem::replace(&mut frame.begun, true);
    for (run, &tag) in tags.iter().enumerate() {
        for (i, spec) in specs.iter().enumerate() {
            let here = match spec.at {
                Where::First => first && run == 0,
                Where::Program(_) => tag & 1 << i != 0,
                Where::Rr => tag & RR != 0,
            };
            if here && !std::mem::replace(&mut frame.fired[i], true) {
                points.push((run, i));
            }
        }
    }
    points
}

/// A run the card has done, in its clock's ticks.
#[derive(Clone, Debug, Default)]
struct Landed {
    /// The graphics queue got to the part; the load's start and end.
    marked: u64,
    began: u64,
    ended: u64,
    /// When each submission of the title's that went to the compute queue behind the load was sent.
    behind: Vec<u64>,
}

impl Landed {
    /// The longest the load can have held up a list of the title's: from the first one's sending
    /// to the load's end. At most, as the list may have had to wait for something else.
    fn held_up(&self) -> u64 {
        self.behind.iter().map(|&sent| self.ended.saturating_sub(sent)).max().unwrap_or(0)
    }
}

/// The counts since the start, for the control port's `get_stats` and the line of each second
/// (the difference of two). Sums, so that a bench takes the difference over its block.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Counts {
    /// Presents with a load asked for.
    pub frames: u64,
    /// Runs of sized loads the card has done, and the same with the graphics queue waiting.
    pub acted: u64,
    pub serial: u64,
    /// Their ms: alone (as sized), beside the title's work, and from the part's start to the
    /// load's.
    pub alone_ms: f64,
    pub beside_ms: f64,
    pub lag_ms: f64,
    /// Runs to find a size.
    pub sizing: u64,
    /// Left out: [`SLOTS`] of the load were still on their way.
    pub skipped: u64,
    /// Runs that ended after the same part of the next frame had begun.
    pub spilled: u64,
    /// Loads a frame had no part for (its program or Ray Reconstruction not seen).
    pub unseen: u64,
    /// Of those, with Ray Reconstruction on the compute queue itself.
    pub aside: u64,
    /// Submissions of the title's compute queues behind a load, and the ms it can have held up the
    /// first of each, at most.
    pub behind: u64,
    pub held_up_ms: f64,
    /// Loads that could not be sent or given a size.
    pub failed: u64,
}

impl Counts {
    fn since(&self, before: &Counts) -> Counts {
        Counts {
            frames: self.frames - before.frames,
            acted: self.acted - before.acted,
            serial: self.serial - before.serial,
            alone_ms: self.alone_ms - before.alone_ms,
            beside_ms: self.beside_ms - before.beside_ms,
            lag_ms: self.lag_ms - before.lag_ms,
            sizing: self.sizing - before.sizing,
            skipped: self.skipped - before.skipped,
            spilled: self.spilled - before.spilled,
            unseen: self.unseen - before.unseen,
            aside: self.aside - before.aside,
            behind: self.behind - before.behind,
            held_up_ms: self.held_up_ms - before.held_up_ms,
            failed: self.failed - before.failed,
        }
    }
}

/// A load asked for now.
struct Load {
    spec: Spec,
    sizer: Sizer,
    /// The end of its last run landed, in ticks.
    last_end: u64,
    /// Counted alone for the line that says a part was never seen.
    counts: Counts,
    slots: Vec<Slot>,
}

impl Load {
    fn new(spec: Spec, size: Option<u32>) -> Load {
        Load { sizer: Sizer::new(spec.kind, spec.ms, size), spec, last_end: 0, counts: Counts::default(), slots: Vec::new() }
    }

    /// The graphics queue waits for its next run.
    fn alone(&self) -> bool {
        self.spec.serial || self.sizer.state == Sized::Not
    }

    /// Takes in a run of `size` at `hz` ticks a second, sent while the load was (or was not) sized.
    /// Both what this load counts and `all`.
    fn landed(&mut self, run: &Landed, size: u32, sized: bool, hz: u64, all: &mut Counts) {
        let ms = |ticks: u64| ticks as f64 * 1000.0 / hz.max(1) as f64;
        let took = ms(run.ended.saturating_sub(run.began));
        let spilled = self.last_end > run.marked;
        self.last_end = run.ended;
        if !sized {
            self.sizer.landed(size, took);
        }
        let alone = match self.sizer.state {
            Sized::Done(ms) => ms,
            _ => 0.0,
        };
        for c in [&mut self.counts, all] {
            c.behind += run.behind.len() as u64;
            c.held_up_ms += ms(run.held_up());
            c.spilled += u64::from(spilled);
            if sized {
                c.acted += 1;
                c.serial += u64::from(self.spec.serial);
                c.alone_ms += alone;
                c.beside_ms += took;
                c.lag_ms += ms(run.began.saturating_sub(run.marked));
            } else {
                c.sizing += 1;
            }
        }
    }
}

/// What the loads share on the card; made at the first run.
struct Rig {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    /// The one thing a load writes.
    words: ID3D12Resource,
    /// The graphics queue got to the part; the load has run.
    began: ID3D12Fence,
    ended: ID3D12Fence,
    value: u64,
    hz: u64,
}

/// The bytes a load writes (the shader's mask).
const WORDS: u64 = 1 << 20;

// `dlss/overlap_bench.rs`'s `jobs`, whose chain was the bench's positive control: 5.4 of 5.7 ms
// hidden beside geometry. Arithmetic with one load and one store a thread: little traffic to
// memory, so it says what the shader cores have room for, not what the memory has.
const SHADER: &str = "
cbuffer C : register(b0) { uint work; };
RWByteAddressBuffer Out : register(u0);
float spin(float x, uint n) { [loop] for (uint i = 0; i < n; i++) x = mad(x, 1.0001f, frac(x) * 0.37f + 0.11f) - floor(x); return x; }
[numthreads(64, 1, 1)] void jobs(uint3 id : SV_DispatchThreadID) {
    uint at = (id.x * 4) & 0xfffff;
    Out.Store(at, asuint(spin(asfloat(Out.Load(at)) + id.x, work)));
}";
/// A chain's dispatches: groups, and each thread's turns (the bench's).
const LINK: (u32, u32) = (256, 60);

impl Rig {
    fn new(device: &ID3D12Device, words: ID3D12Resource, hz: u64) -> windows::core::Result<Rig> {
        let root = super::root_signature_from_params(
            device,
            &[super::root_param_constants(0, 1), super::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)],
        )?;
        let code = super::compile(SHADER, s!("jobs"), s!("cs_5_1"))?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        };
        // SAFETY: the code and the root signature live through the call; plain fences.
        unsafe {
            let pipeline = device.CreateComputePipelineState(&desc);
            drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
            Ok(Rig {
                root,
                pipeline: pipeline?,
                words,
                began: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                ended: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                value: 0,
                hz,
            })
        }
    }

    /// Records a load of `size` into `list`, open, of a compute or direct queue.
    fn record(&self, list: &ID3D12GraphicsCommandList, kind: Kind, size: u32) {
        let (groups, work, times) = match kind {
            Kind::One => (D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION, size, 1),
            Kind::Chain => (LINK.0, LINK.1, size),
        };
        if size == 0 {
            return;
        }
        let between = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
        // SAFETY: an open list; the pipeline, its root signature and the buffer live as long as
        // the switch does. (The buffer goes from the common state to unordered access by its use.)
        unsafe {
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pipeline);
            list.SetComputeRoot32BitConstants(0, 1, std::ptr::from_ref(&work).cast(), 0);
            list.SetComputeRootUnorderedAccessView(1, self.words.GetGPUVirtualAddress());
            for _ in 0..times {
                list.Dispatch(groups, 1, 1);
                list.ResourceBarrier(std::slice::from_ref(&between));
            }
        }
    }
}

/// One run's lists and times.
struct Slot {
    _mark_allocator: ID3D12CommandAllocator,
    mark: ID3D12GraphicsCommandList,
    load_allocator: ID3D12CommandAllocator,
    load: ID3D12GraphicsCommandList,
    /// The graphics queue's time, and the load's two: a heap each, as two queues write them.
    stamps: [ID3D12QueryHeap; 2],
    _back: ID3D12Resource,
    at: *const [u64; 3],
    /// What `load` holds.
    recorded: Option<(Kind, u32)>,
    /// The value both fences get, while it is on its way; whether the load was sized then.
    sent: Option<(u64, bool)>,
    behind: Vec<u64>,
}

// SAFETY: `at` is the mapped read-back buffer the slot holds; used under the state's lock.
unsafe impl Send for Slot {}

impl Slot {
    fn new(device: &ID3D12Device, back: ID3D12Resource) -> windows::core::Result<Slot> {
        let stamps = |count| {
            let mut heap = None;
            let desc = D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 };
            // SAFETY: plain creation.
            unsafe { device.CreateQueryHeap(&desc, &mut heap)? };
            heap.ok_or_else(windows::core::Error::empty)
        };
        let of = |kind| -> windows::core::Result<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
            // SAFETY: plain creation; the list is recorded on its allocator alone.
            unsafe {
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None)?;
                Ok((allocator, list))
            }
        };
        let heaps = [stamps(1)?, stamps(2)?];
        let (mark_allocator, mark) = of(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let (load_allocator, load) = of(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
        let mut at = std::ptr::null_mut();
        // SAFETY: open lists of ours; a read-back buffer of three times may stay mapped.
        unsafe {
            mark.EndQuery(&heaps[0], D3D12_QUERY_TYPE_TIMESTAMP, 0);
            mark.ResolveQueryData(&heaps[0], D3D12_QUERY_TYPE_TIMESTAMP, 0, 1, &back, 0);
            mark.Close()?;
            load.Close()?;
            back.Map(0, None, Some(&mut at))?;
        }
        Ok(Slot {
            _mark_allocator: mark_allocator,
            mark,
            load_allocator,
            load,
            stamps: heaps,
            _back: back,
            at: at.cast(),
            recorded: None,
            sent: None,
            behind: Vec::new(),
        })
    }

    /// The load's list holds `size` of `kind`. Only while the slot is not on its way.
    fn record(&mut self, rig: &Rig, kind: Kind, size: u32) -> windows::core::Result<()> {
        if self.recorded == Some((kind, size)) {
            return Ok(());
        }
        self.recorded = None;
        // SAFETY: the list's last run is over; our heap and buffer.
        unsafe {
            self.load_allocator.Reset()?;
            self.load.Reset(&self.load_allocator, None)?;
            self.load.EndQuery(&self.stamps[1], D3D12_QUERY_TYPE_TIMESTAMP, 0);
            rig.record(&self.load, kind, size);
            self.load.EndQuery(&self.stamps[1], D3D12_QUERY_TYPE_TIMESTAMP, 1);
            self.load.ResolveQueryData(&self.stamps[1], D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &self._back, 8);
            self.load.Close()?;
        }
        self.recorded = Some((kind, size));
        Ok(())
    }

    /// The times of its run, if it was sent and is over, with whether the load was sized then.
    fn over(&mut self, ended: u64) -> Option<(Landed, bool)> {
        let (_, sized) = self.sent.take_if(|sent| sent.0 <= ended)?;
        // SAFETY: the mapped buffer of three times; the run that wrote them is over.
        let [marked, began, end] = unsafe { self.at.read_volatile() };
        Some((Landed { marked, began, ended: end, behind: std::mem::take(&mut self.behind) }, sized))
    }
}

#[derive(Default)]
struct State {
    asked: Vec<Spec>,
    loads: Vec<Load>,
    /// Loads no longer asked for with runs still on their way: kept until those are over.
    leaving: Vec<Load>,
    frame: Frame,
    /// The sizes found, by kind and ms asked (its bits): where the next of the same starts.
    sizes: std::collections::HashMap<(Kind, u64), u32>,
    rig: Option<Rig>,
    counts: Counts,
    /// The rig could not be made.
    broken: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Loads are asked for, and it is their turn: what the paths of a submission and of a recording
/// look at.
static LIVE: AtomicBool = AtomicBool::new(false);
static PROGRAMS: AtomicBool = AtomicBool::new(false);
/// Changes with the loads asked for: a list's tag counts for the loads it was recorded under.
static TURN: AtomicU64 = AtomicU64::new(0);

fn state() -> MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The switch is there: loads are on, or can be asked for over the control port.
pub(crate) fn armed() -> bool {
    static ARMED: OnceLock<bool> = OnceLock::new();
    *ARMED.get_or_init(|| {
        let Some(value) = std::env::var(SWITCH).ok().filter(|v| !v.trim().is_empty()) else {
            return false;
        };
        let live = value.trim().eq_ignore_ascii_case("live");
        let specs = match parse(if live { "off" } else { &value }) {
            Ok(specs) if specs.is_empty() && !live => return false,
            Ok(specs) => specs,
            Err(e) => {
                tracing::warn!("lane ballast ({SWITCH}): {e}; NOTHING RUNS");
                return false;
            }
        };
        if let Some(why) = refusal(crate::queues::async_compute()) {
            tracing::warn!("lane ballast ({SWITCH}={}): REFUSED, {why}", value.trim());
            return false;
        }
        tracing::info!(
            "lane ballast ({SWITCH}={}{}): a made-up load on the compute queue beside the named part of each frame, to \
             measure the room there; nothing of the title's moves, the frame can only get longer; the control port's \
             lane_ballast changes it",
            value.trim(),
            if alt() { ", off and on in turn" } else { "" }
        );
        ask(&mut state(), specs, !alt());
        true
    })
}

/// `LARP_LANE_BALLAST_ALT`.
fn alt() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on(ALT))
}

/// `specs` are the loads from now on; `turn`: they may run now.
fn ask(state: &mut Option<State>, specs: Vec<Spec>, turn: bool) {
    let s = state.get_or_insert_default();
    let loads = specs.iter().map(|spec| Load::new(spec.clone(), s.sizes.get(&(spec.kind, spec.ms.to_bits())).copied())).collect();
    let old = std::mem::replace(&mut s.loads, loads);
    s.leaving.extend(old.into_iter().filter(|l| l.slots.iter().any(|slot| slot.sent.is_some())));
    s.asked = specs;
    s.frame = Frame { begun: true, fired: [true; MOST] };
    TURN.fetch_add(1, Relaxed);
    run(s, turn);
}

/// The loads may run, or not.
fn run(s: &State, turn: bool) {
    let live = turn && !s.loads.is_empty() && !s.broken;
    PROGRAMS.store(live && s.loads.iter().any(|l| matches!(l.spec.at, Where::Program(_))), Relaxed);
    // (What lists were tagged with before the loads were off does not count: no reset cleared it.)
    if live && !LIVE.load(Relaxed) {
        TURN.fetch_add(1, Relaxed);
    }
    LIVE.store(live, Relaxed);
}

/// The loads from the next frame on (the control port). What they were.
pub fn set_live(text: &str) -> Result<(String, String), String> {
    if !armed() {
        let why = refusal(crate::queues::async_compute()).map_or(String::new(), |why| format!("; {why}"));
        return Err(format!("lane_ballast needs {SWITCH}=live (or loads) at the start{why}"));
    }
    let specs = parse(text)?;
    let mut state = state();
    let was = said(state.as_ref().map_or(&[], |s| &s.asked));
    let now = said(&specs);
    if was != now {
        ask(&mut state, specs, !alt());
    }
    Ok((was, now))
}

/// Loads run now: one look, nothing with the switch unset.
#[inline]
pub(crate) fn live() -> bool {
    LIVE.load(Relaxed)
}

/// A program's dispatch is looked for.
#[inline]
pub(crate) fn programs() -> bool {
    PROGRAMS.load(Relaxed)
}

/// A list's tag: the turn it was recorded under above, the bits below.
const BITS: u32 = 8;

fn tagged(had: u64, turn: u64, bits: u32) -> u64 {
    let kept = if had >> BITS == turn { had & ((1 << BITS) - 1) } else { 0 };
    turn << BITS | kept | u64::from(bits)
}

fn tag_of(tag: u64, turn: u64) -> u32 {
    if tag >> BITS == turn { (tag & ((1 << BITS) - 1)) as u32 } else { 0 }
}

/// One thread records a list at a time, so this takes no care of two.
fn tag(list: &HostList, bits: u32) {
    list.ballast.store(tagged(list.ballast.load(Relaxed), TURN.load(Relaxed), bits), Relaxed);
}

/// A dispatch of the compute program with `hash` goes into `list` ([`programs`] is on).
pub(crate) fn dispatched(list: &HostList, hash: &str) {
    let bits = state().as_ref().map_or(0, |s| of_program(&s.asked, hash));
    if bits != 0 {
        tag(list, bits);
    }
}

fn of_program(specs: &[Spec], hash: &str) -> u32 {
    specs.iter().enumerate().fold(0, |bits, (i, spec)| match &spec.at {
        Where::Program(start) if hash.starts_with(start.as_str()) => bits | 1 << i,
        _ => bits,
    })
}

/// Ray Reconstruction is recorded into `list`; `aside`: into a list of its own for the compute queue
/// instead (`LARP_RR_QUEUE`), where a load would only stand ahead of it: none starts.
pub(crate) fn rr(list: &HostList, aside: bool) {
    if !live() {
        return;
    }
    if !aside {
        tag(list, RR);
    } else if let Some(s) = state().as_mut() {
        s.rr_aside();
    }
}

/// A list is opened for another recording.
#[inline]
pub(crate) fn reset(list: &HostList) {
    if live() {
        list.ballast.store(0, Relaxed);
    }
}

/// The submission of `runs` to the graphics queue ([`live`]): the loads that start in it, before
/// which of them.
pub(super) fn of_submission(runs: &[&HostList]) -> Vec<(usize, usize)> {
    let turn = TURN.load(Relaxed);
    let tags: Vec<u32> = runs.iter().map(|l| tag_of(l.ballast.load(Relaxed), turn)).collect();
    let mut state = state();
    let Some(s) = state.as_mut() else { return Vec::new() };
    points(&s.asked, &mut s.frame, &tags)
}

/// The title's submission goes to the compute queue ([`live`]): it stands behind every load on its
/// way there.
pub(super) fn title_compute(host: &Host) {
    let mut state = state();
    let Some(s) = state.as_mut() else { return };
    let Some(rig) = &s.rig else { return };
    // SAFETY: a plain query.
    let ended = unsafe { rig.ended.GetCompletedValue() };
    let slots = s.loads.iter_mut().chain(&mut s.leaving).flat_map(|l| &mut l.slots);
    // (behind the newest: what that one is behind is its own matter)
    let newest = slots.filter(|slot| slot.sent.is_some_and(|sent| sent.0 > ended)).max_by_key(|slot| slot.sent.map(|sent| sent.0));
    if let Some(slot) = newest
        && let Some(now) = host.queue_timestamp(COMPUTE)
    {
        slot.behind.push(now);
    }
}

/// Load `i` starts here: between the graphics queue's lists sent so far and the next. Under the
/// submission lock.
pub(super) fn fire(host: &Host, i: usize) {
    let mut state = state();
    let Some(s) = state.as_mut() else { return };
    if let Err(e) = s.fire(host, i) {
        // (Said once: the device is gone, or it has no room for a few small objects.)
        s.counts.failed += 1;
        s.broken = true;
        run(s, false);
        tracing::warn!("lane ballast: STOPPED, a load could not be made or sent ({e})");
    }
}

impl State {
    fn fire(&mut self, host: &Host, i: usize) -> windows::core::Result<()> {
        use crate::hostmem::Pool;
        let Some(load) = self.loads.get_mut(i) else { return Ok(()) };
        if matches!(load.sizer.state, Sized::Failed(_)) {
            return Ok(());
        }
        let none = windows::core::Error::empty;
        if self.rig.is_none() {
            let words = host.uav_buffer(Pool::Diagnostics, WORDS).ok_or_else(none)?;
            let (_, hz) = host.queue_clock(COMPUTE).ok_or_else(none)?;
            self.rig = Some(Rig::new(&host.device, words, hz)?);
        }
        let Some(rig) = self.rig.as_mut() else { return Ok(()) };
        // SAFETY: a plain query.
        let ended = unsafe { rig.ended.GetCompletedValue() };
        land(load, ended, rig.hz, &mut self.counts, &mut self.sizes);
        let at = match load.slots.iter().position(|slot| slot.sent.is_none()) {
            Some(at) => at,
            None if load.slots.len() < SLOTS => {
                let back = host.read_back_buffer(Pool::Diagnostics, 24).ok_or_else(none)?;
                load.slots.push(Slot::new(&host.device, back)?);
                load.slots.len() - 1
            }
            None => {
                load.counts.skipped += 1;
                self.counts.skipped += 1;
                return Ok(());
            }
        };
        let (alone, sized, size) = (load.alone(), load.sizer.state != Sized::Not, load.sizer.size);
        let slot = &mut load.slots[at];
        slot.record(rig, load.spec.kind, size)?;
        let (mark, work) = (slot.mark.cast::<ID3D12CommandList>()?, slot.load.cast::<ID3D12CommandList>()?);
        let value = rig.value + 1;
        host.queue_op(GRAPHICS);
        host.queue_op(COMPUTE);
        // SAFETY: closed lists of the queues' kinds, none on its way, and our fences.
        calls(alone, |call| unsafe {
            match call {
                Call::GraphicsMarksAndSignals => host.with_queue(GRAPHICS, |q| {
                    q.ExecuteCommandLists(&[Some(mark.clone())]);
                    q.Signal(&rig.began, value)
                }),
                Call::ComputeWaitsRunsAndSignals => host.fold.work(|| {
                    host.with_queue(COMPUTE, |q| {
                        q.Wait(&rig.began, value)?;
                        q.ExecuteCommandLists(&[Some(work.clone())]);
                        q.Signal(&rig.ended, value)
                    })
                }),
                Call::GraphicsWaits => host.with_queue(GRAPHICS, |q| q.Wait(&rig.ended, value)),
            }
        })?;
        rig.value = value;
        slot.behind.clear();
        slot.sent = Some((value, sized));
        Ok(())
    }
}

/// Takes in the runs of `load` the card has done, oldest first.
fn land(load: &mut Load, ended: u64, hz: u64, all: &mut Counts, sizes: &mut std::collections::HashMap<(Kind, u64), u32>) {
    let mut over: Vec<(u64, Landed, u32, bool)> = Vec::new();
    for slot in &mut load.slots {
        let value = slot.sent.map_or(0, |sent| sent.0);
        if let Some((run, sized)) = slot.over(ended) {
            over.push((value, run, slot.recorded.map_or(0, |r| r.1), sized));
        }
    }
    over.sort_by_key(|o| o.0);
    for (_, run, size, sized) in over {
        let had = load.sizer.state;
        load.landed(&run, size, sized, hz, all);
        if had != Sized::Not {
            continue;
        }
        match load.sizer.state {
            Sized::Not => {}
            Sized::Done(ms) => {
                sizes.insert((load.spec.kind, load.spec.ms.to_bits()), load.sizer.size);
                tracing::info!(
                    "lane ballast: {} sized: {ms:.2} ms alone on the card, size {}, after {} runs",
                    load.spec,
                    load.sizer.size,
                    load.counts.sizing
                );
            }
            Sized::Failed(ms) => {
                (load.counts.failed, all.failed) = (load.counts.failed + 1, all.failed + 1);
                tracing::warn!(
                    "lane ballast: {} NOT SIZED, {ms:.2} ms at size {} after {} runs: it does not run",
                    load.spec,
                    load.sizer.size,
                    load.counts.sizing
                );
            }
        }
    }
}

/// A frame was presented.
pub(super) fn frame() {
    if !armed() {
        return;
    }
    let turn = !alt() || crate::barriers::alt_phase();
    let mut state = state();
    let Some(s) = state.as_mut() else { return };
    s.frame(live());
    run(s, turn);
}

impl State {
    fn rr_aside(&mut self) {
        for load in self.loads.iter_mut().filter(|l| l.spec.at == Where::Rr) {
            load.counts.aside += 1;
            self.counts.aside += 1;
        }
    }

    /// Closes a frame; `live`: loads could run in it.
    fn frame(&mut self, live: bool) {
        let had = std::mem::take(&mut self.frame);
        if live && had.begun {
            let all = &mut self.counts;
            all.frames += 1;
            for (load, fired) in self.loads.iter_mut().zip(had.fired) {
                load.counts.frames += 1;
                load.counts.unseen += u64::from(!fired);
                all.unseen += u64::from(!fired);
            }
        }
        let Some(rig) = &self.rig else { return };
        // SAFETY: a plain query.
        let ended = unsafe { rig.ended.GetCompletedValue() };
        for load in self.loads.iter_mut().chain(&mut self.leaving) {
            land(load, ended, rig.hz, &mut self.counts, &mut self.sizes);
        }
        self.leaving.retain(|l| l.slots.iter().any(|slot| slot.sent.is_some()));
    }
}

/// For the control port's `get_stats`; none without the switch.
#[derive(Clone, Debug, Default)]
pub struct Figures {
    pub on: bool,
    /// The loads asked for, and each one's size, its ms alone (none: not sized) and its counts
    /// since it was asked for.
    pub asked: String,
    pub loads: Vec<(String, u32, Option<f64>, Counts)>,
    pub counts: Counts,
}

pub(crate) fn figures() -> Option<Figures> {
    if !armed() {
        return None;
    }
    state().as_ref().map(|s| s.figures(live()))
}

impl State {
    fn figures(&self, on: bool) -> Figures {
        let alone = |l: &Load| match l.sizer.state {
            Sized::Done(ms) => Some(ms),
            _ => None,
        };
        Figures {
            on,
            asked: said(&self.asked),
            loads: self.loads.iter().map(|l| (l.spec.to_string(), l.sizer.size, alone(l), l.counts)).collect(),
            counts: self.counts,
        }
    }
}

/// The lines of each second, beside the frame line: one for each load asked for.
pub(super) fn line() {
    static LAST: Mutex<Vec<(String, Counts)>> = Mutex::new(Vec::new());
    let Some(now) = figures() else { return };
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    for (spec, _, alone, counts) in &now.loads {
        let before = last.iter().find(|l| l.0 == *spec && l.1.frames <= counts.frames).map(|l| l.1).unwrap_or_default();
        if now.on || counts.since(&before).frames > 0 {
            tracing::info!("{}", report(spec, *alone, &counts.since(&before)));
        }
    }
    *last = now.loads.into_iter().map(|l| (l.0, l.3)).collect();
}

/// What a load did in the time `c` was counted.
fn report(spec: &str, alone: Option<f64>, c: &Counts) -> String {
    let each = |sum: f64| sum / c.acted.max(1) as f64;
    let mut text = format!("lane ballast: {spec} acted {} of {} frames", c.acted, c.frames);
    if c.acted > 0 {
        text += &format!(
            ", {:.2} ms alone, {:.2} ms beside{}, began {:.2} ms after its part; {} ran on into the next frame's",
            each(c.alone_ms),
            each(c.beside_ms),
            if c.serial > 0 { " (the graphics queue waited for it)" } else { "" },
            each(c.lag_ms),
            c.spilled
        );
    }
    if c.behind > 0 {
        text += &format!(
            "; {} compute submissions of the title's stood behind it, held up {:.2} ms a frame at most",
            c.behind,
            c.held_up_ms / c.frames.max(1) as f64
        );
    }
    for (n, what) in [(c.sizing, "runs alone to find its size"), (c.skipped, "left out, the last ones still on their way"), (c.failed, "FAILED")] {
        if n > 0 {
            text += &format!("; {n} {what}");
        }
    }
    if c.unseen > 0 {
        text += &format!("; its part was NOT SEEN in {} frames", c.unseen);
        if c.aside > 0 {
            text += &format!(" ({} with Ray Reconstruction on the compute queue itself, LARP_RR_QUEUE)", c.aside);
        }
    } else if c.acted == 0 && alone.is_none() && c.sizing == 0 {
        text += "; not sized yet";
    }
    text
}

#[cfg(test)]
mod tests;
