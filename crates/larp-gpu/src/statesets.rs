//! What a title list's host list was last given, set by set ([`OnHost`], one in each draw state).
//!
//! - `LARP_STATE_COUNT=1` (off; measuring): how many sets of each kind of state a frame records
//!   into the host lists, and of those how many the list had already, how many only bring back what
//!   it had before a loss, how many root arguments stand in a bind behind another root signature,
//!   and how many pipelines have the code and state of the one before under another host object;
//!   and the indirect draws by kind ([`line`]: with `LARP_ABLATE` one report a phase, so the groups
//!   can be told apart; else with the frame lines).
//! - `LARP_STATE_DEDUP=1` (off; `alt`: off and on in turn, `LARP_SWITCH_PHASES`): a set of what the
//!   host list has already is left out, for the kinds no filter by value stands before: the targets
//!   (every title call made its views anew and set them) and the vertex and index buffers (each of
//!   the title's calls had them recorded again at the next draw, the same views or not).
//!
//! Filtered before this file, always, in `crate::draw`, and counted only: the pipeline
//! (`State::host_pipeline`), the root signatures (`host_roots`), the heaps (`host_heaps`), every
//! root argument (`Sent`), topology, viewports, scissors, blend factor, stencil reference and depth
//! bounds (`State::cache_*`).
//!
//! What ends a value's standing: another recording of the list, a cut or a side list (each has an
//! [`HostList::id`] of its own, looked at before every set), the layer's pass that draws a depth
//! twin ([`HostList::pass_state_pending`]), and whatever `crate::draw` already takes as the loss of
//! what it set: `State::set_again` (NGX, FidelityFX, NIS, our weights pass: everything),
//! `State::host_compute_lost` (our compute passes: pipeline, compute root signature). Indirect
//! executions carry one draw or dispatch and no state, and no bundle, `ClearState` or state object
//! is recorded on a title's list.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;

use crate::host::HostList;

/// The kinds of state, in the report's order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Pipeline,
    Root,
    Table,
    View,
    Constants,
    Heaps,
    Vertex,
    Index,
    Topology,
    Viewport,
    Scissor,
    Targets,
    Blend,
    Stencil,
    Bounds,
}

const KINDS: usize = 15;
const NAMES: [&str; KINDS] = [
    "pipelines",
    "root signatures",
    "root tables",
    "root views",
    "root constants",
    "heaps",
    "vertex buffers",
    "index buffers",
    "topologies",
    "viewports",
    "scissors",
    "targets",
    "blend factors",
    "stencil references",
    "depth bounds",
];

/// How a set's value stands to what the host list has.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Seen {
    /// Another value, or none known.
    New,
    /// The value it has: the set changes nothing.
    Repeat,
    /// The value it last had, set over or lost since (another root signature, a pass of the
    /// layer's): the set is needed.
    Again,
}

/// What is counted of a kind: sets recorded; of those repeats, those set again after a loss, and
/// those [`Kind::apart`] tells; and repeats left out.
const FIGURES: usize = 5;
const SENT: usize = 0;
const REPEATS: usize = 1;
const AGAIN: usize = 2;
const APART: usize = 3;
const LEFT_OUT: usize = 4;

impl Kind {
    /// What the sets of the kind counted at [`APART`] are.
    fn apart(kind: usize) -> &'static str {
        if kind == Kind::Pipeline as usize { "the code and state of the one before, another object" } else { "behind another root signature" }
    }
}

/// What else is counted of a list.
#[derive(Clone, Copy)]
pub(crate) enum Event {
    /// Indirect draws recorded, by kind.
    IndirectMesh,
    IndirectPlain,
    IndirectIndexed,
    /// Of those: with more than one record at most, and with a count buffer.
    Several,
    Counted,
    /// All of the title's state was set again (`State::set_again`).
    SetAgain,
}

const EVENTS: usize = 6;
const EVENT_NAMES: [&str; EVENTS] = [
    "indirect mesh draws",
    "indirect draws",
    "indirect indexed draws",
    "indirect draws of several records",
    "indirect draws with a count buffer",
    "times all state set again",
];

const SETS: usize = 2 * KINDS * FIGURES;
const CELLS: usize = SETS + EVENTS;

/// A list's counts. Only the thread that records the list writes them, so a count is a load and a
/// store (as `crate::draw::ListDrawCounts`); they reach the totals when the list is closed.
#[repr(align(64))]
pub(crate) struct Counts([AtomicU32; CELLS]);

impl Counts {
    pub(crate) const fn new() -> Self {
        Self([const { AtomicU32::new(0) }; CELLS])
    }

    fn bump(&self, cell: usize) {
        let n = &self.0[cell];
        n.store(n.load(Relaxed) + 1, Relaxed);
    }

    fn add(&self, kind: Kind, compute: bool, seen: Seen, left_out: bool) {
        if left_out {
            return self.bump(cell(kind, compute, LEFT_OUT));
        }
        self.bump(cell(kind, compute, SENT));
        match seen {
            Seen::New => {}
            Seen::Repeat => self.bump(cell(kind, compute, REPEATS)),
            Seen::Again => self.bump(cell(kind, compute, AGAIN)),
        }
    }

    /// At the list's close.
    pub(crate) fn flush(&self) {
        if counting() {
            self.flush_into(&TOTAL);
        }
    }

    fn flush_into(&self, totals: &[AtomicU64; CELLS]) {
        for (n, total) in self.0.iter().zip(totals) {
            let n = n.swap(0, Relaxed);
            if n != 0 {
                total.fetch_add(u64::from(n), Relaxed);
            }
        }
    }
}

const fn cell(kind: Kind, compute: bool, figure: usize) -> usize {
    (compute as usize * KINDS + kind as usize) * FIGURES + figure
}

static TOTAL: [AtomicU64; CELLS] = [const { AtomicU64::new(0) }; CELLS];

/// `LARP_STATE_COUNT=1`.
#[inline]
pub(crate) fn counting() -> bool {
    #[cfg(test)]
    if let Some(v) = larp_core::switch::override_raw("LARP_STATE_COUNT") {
        return v.as_deref() == Some("1");
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_STATE_COUNT").as_deref() == Ok("1"))
}

/// `LARP_STATE_DEDUP`, now.
#[inline]
fn dedup_on() -> bool {
    static ON: OnceLock<crate::barriers::Port> = OnceLock::new();
    crate::barriers::port_switch("LARP_STATE_DEDUP", &ON)
}

/// A set on `list` is counted.
#[inline]
pub(crate) fn count(list: &HostList, kind: Kind, compute: bool, seen: Seen) {
    if counting() {
        list.state_counts.add(kind, compute, seen, false);
    }
}

/// `event` happened on `list`.
#[inline]
pub(crate) fn event(list: &HostList, event: Event) {
    if counting() {
        list.state_counts.bump(SETS + event as usize);
    }
}

/// An indirect draw of `kind` (PC numbering: 0 draw, 1 indexed, else mesh), of `max` records at
/// most and with a count buffer if `counted`, is recorded on `list`.
pub(crate) fn indirect(list: &HostList, kind: u32, max: u32, counted: bool) {
    if counting() {
        event(list, [Event::IndirectPlain, Event::IndirectIndexed, Event::IndirectMesh][kind.min(2) as usize]);
        if max > 1 {
            event(list, Event::Several);
        }
        if counted {
            event(list, Event::Counted);
        }
    }
}

/// The sets since the last call, over `frames` frames, said as those of `of`.
pub(crate) fn line(of: &str, frames: f64) {
    if !counting() || frames <= 0.0 {
        return;
    }
    let counts: [u64; CELLS] = std::array::from_fn(|i| TOTAL[i].swap(0, Relaxed));
    for (side, text) in [("draws", sets(&counts, false, frames)), ("dispatches", sets(&counts, true, frames)), ("lists", events(&counts, frames))] {
        if let Some(text) = text {
            tracing::info!("state sets a frame of [{of}], {side}: {text}");
        }
    }
}

/// With the frame lines: `LARP_ABLATE` says its phases instead ([`line`]).
pub(crate) fn report(frames: f64) {
    if !crate::ablate::on() {
        line("all", frames);
    }
}

/// `name sent (figure n, ...)` for each kind that was set; the figures that are not zero.
fn sets(counts: &[u64; CELLS], compute: bool, frames: f64) -> Option<String> {
    let kinds = NAMES.iter().enumerate().filter_map(|(k, name)| {
        let at = (usize::from(compute) * KINDS + k) * FIGURES;
        let n: [f64; FIGURES] = std::array::from_fn(|f| counts[at + f] as f64 / frames);
        (n[SENT] + n[LEFT_OUT] > 0.0).then(|| {
            let parts: Vec<String> = [(REPEATS, "already there"), (AGAIN, "there before a loss"), (APART, Kind::apart(k)), (LEFT_OUT, "more left out")]
                .iter()
                .filter(|(f, _)| n[*f] > 0.0)
                .map(|(f, what)| format!("{what} {:.1}", n[*f]))
                .collect();
            let parts = if parts.is_empty() { String::new() } else { format!(" ({})", parts.join(", ")) };
            format!("{name} {:.1}{parts}", n[SENT])
        })
    });
    joined(kinds)
}

fn events(counts: &[u64; CELLS], frames: f64) -> Option<String> {
    joined(EVENT_NAMES.iter().zip(&counts[SETS..]).filter(|(_, n)| **n > 0).map(|(name, n)| format!("{name} {:.1}", *n as f64 / frames)))
}

fn joined(parts: impl Iterator<Item = String>) -> Option<String> {
    let parts: Vec<String> = parts.collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

/// A single value the host list has.
#[derive(Default)]
struct Last<T> {
    value: Option<T>,
    stands: bool,
}

impl<T: PartialEq> Last<T> {
    fn see(&mut self, value: T) -> Seen {
        let seen = seen(self.value.as_ref() == Some(&value), self.stands);
        (self.value, self.stands) = (Some(value), true);
        seen
    }
}

/// A run of values the host list has, set whole.
#[derive(Default)]
struct LastRun<T> {
    values: Vec<T>,
    known: bool,
    stands: bool,
}

impl<T: PartialEq> LastRun<T> {
    /// (The room is kept.)
    fn forget(&mut self) {
        (self.known, self.stands) = (false, false);
    }

    fn see(&mut self, values: impl ExactSizeIterator<Item = T> + Clone) -> Seen {
        let same = self.known && self.values.len() == values.len() && self.values.iter().zip(values.clone()).all(|(a, b)| *a == b);
        let seen = seen(same, self.stands);
        if !same {
            self.values.clear();
            self.values.extend(values);
        }
        (self.known, self.stands) = (true, true);
        seen
    }
}

fn seen(same: bool, stands: bool) -> Seen {
    match (same, stands) {
        (false, _) => Seen::New,
        (true, true) => Seen::Repeat,
        (true, false) => Seen::Again,
    }
}

/// A vertex buffer view: place, bytes, stride.
type VertexSlot = (u64, u32, u32);

/// A target as set: its host texture (0: a typed null view) and its description (none: the
/// texture's own).
type Target = (usize, Option<[u32; 6]>);

/// A view of a target or depth texture to set ([`OnHost::targets`]): the host texture (none: a
/// typed null view) and the description.
pub(crate) type Wanted<'a, D> = (Option<&'a ID3D12Resource>, Option<D>);

const _: () = assert!(size_of::<D3D12_RENDER_TARGET_VIEW_DESC>() == 24 && size_of::<D3D12_DEPTH_STENCIL_VIEW_DESC>() == 24);

fn target<D>(&(texture, ref desc): &Wanted<'_, D>) -> Target {
    use windows::core::Interface;
    (
        texture.map_or(0, |t| t.as_raw() as usize),
        desc.as_ref().map(|d| {
            let words = crate::descriptor::host::view_words(d);
            std::array::from_fn(|i| words[i])
        }),
    )
}

/// How a set of a root signature stands to what the list had ([`OnHost::root`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Root {
    /// The list has it there: its root arguments stand but for the tables (the heaps changed, and
    /// D3D12 keeps the bindings of a signature set over itself).
    pub(crate) stands: bool,
    /// Another one was there before, on this list.
    pub(crate) changed: bool,
}

/// What the host list of a draw state was last given. Nothing is kept, and nothing compared, with
/// both switches off.
#[derive(Default)]
pub(crate) struct OnHost {
    /// The recording all of it is of ([`HostList::id`]).
    list: u64,
    /// Something is kept.
    live: bool,
    /// Repeats are left out (as last read, [`OnHost::follow`]).
    dedup: bool,
    pipeline: Last<usize>,
    /// The number of that pipeline's code and state (`HostPipeline::blob`; 0: not known).
    blob: u64,
    /// Graphics, compute: the root signature, and whether the heaps changed since it was set.
    roots: [Last<usize>; 2],
    behind_heaps: [bool; 2],
    heaps: Last<[usize; 2]>,
    vertex: [VertexSlot; 32],
    /// Slots of `vertex` ever set, and those of them that stand.
    vertex_known: u32,
    vertex_stands: u32,
    index: Last<(u64, u32, i32)>,
    topology: Last<i32>,
    viewports: LastRun<[u32; 6]>,
    scissors: LastRun<[i32; 4]>,
    /// The render targets, then the depth view if there is one.
    targets: LastRun<Target>,
    depth: bool,
    /// Holds the textures of `targets`: an address there names the same texture for as long as it
    /// is compared. Let go with the rest when the list has run (`State::tables_done`).
    held: Vec<ID3D12Resource>,
    blend: Last<[u32; 4]>,
    stencil: Last<u32>,
    bounds: Last<[u32; 2]>,
}

impl OnHost {
    /// Before a set on `list`: whether sets are followed. What was kept of another recording goes,
    /// and all of it while nothing is followed (a set goes by unseen then).
    fn follow(&mut self, list: &HostList) -> bool {
        self.dedup = dedup_on();
        if !self.dedup && !counting() {
            if self.live {
                self.forget();
            }
            return false;
        }
        if self.list != list.id() {
            self.forget();
            self.list = list.id();
        }
        if list.pass_state_pending() {
            self.lost();
        }
        self.live = true;
        true
    }

    /// Nothing is known of the host list.
    pub(crate) fn forget(&mut self) {
        (self.list, self.live) = (0, false);
        (self.pipeline, self.blob) = (Last::default(), 0);
        self.roots = Default::default();
        self.behind_heaps = [false; 2];
        self.heaps = Last::default();
        (self.vertex_known, self.vertex_stands) = (0, 0);
        self.index = Last::default();
        self.topology = Last::default();
        self.viewports.forget();
        self.scissors.forget();
        self.targets.forget();
        self.held.clear();
        self.blend = Last::default();
        self.stencil = Last::default();
        self.bounds = Last::default();
    }

    /// The list was left in a state of another's: nothing that was set stands.
    pub(crate) fn lost(&mut self) {
        self.compute_lost();
        self.roots[0].stands = false;
        self.heaps.stands = false;
        self.vertex_stands = 0;
        self.index.stands = false;
        self.topology.stands = false;
        self.viewports.stands = false;
        self.scissors.stands = false;
        self.targets.stands = false;
        self.blend.stands = false;
        self.stencil.stands = false;
        self.bounds.stands = false;
    }

    /// A compute pass of the layer's set its own compute root signature and pipeline.
    pub(crate) fn compute_lost(&mut self) {
        self.pipeline.stands = false;
        self.roots[1].stands = false;
    }

    /// Counts a set of `kind` for a draw; whether it is to be recorded.
    fn sends(&self, list: &HostList, kind: Kind, seen: Seen) -> bool {
        let left_out = self.dedup && seen == Seen::Repeat;
        if counting() {
            list.state_counts.add(kind, false, seen, left_out);
        }
        !left_out
    }

    /// `pipeline`, whose code and state have the number `blob` (0: not known), is set on `list` by
    /// the caller.
    pub(crate) fn pipeline(&mut self, list: &HostList, compute: bool, pipeline: usize, blob: u64) {
        if counting() && self.follow(list) {
            let twin = blob != 0 && self.blob == blob && self.pipeline.stands && self.pipeline.value != Some(pipeline);
            self.blob = blob;
            let seen = self.pipeline.see(pipeline);
            count(list, Kind::Pipeline, compute, seen);
            if twin {
                list.state_counts.bump(cell(Kind::Pipeline, compute, APART));
            }
        }
    }

    /// The host heaps `heaps` (views, samplers; 0: none) are set on `list` by the caller: the root
    /// signatures are set again behind them.
    pub(crate) fn heaps(&mut self, list: &HostList, compute: bool, heaps: [usize; 2]) {
        if counting() && self.follow(list) {
            let seen = self.heaps.see(heaps);
            count(list, Kind::Heaps, compute, seen);
            self.behind_heaps = [true; 2];
        }
    }

    /// Root signature `root` is set on `list` by the caller.
    pub(crate) fn root(&mut self, list: &HostList, compute: bool, root: usize) -> Root {
        if !counting() || !self.follow(list) {
            return Root { stands: false, changed: false };
        }
        let i = usize::from(compute);
        let behind_heaps = std::mem::take(&mut self.behind_heaps[i]);
        let changed = self.roots[i].value.is_some_and(|had| had != root);
        let seen = self.roots[i].see(root);
        let stands = seen == Seen::Repeat;
        // (needed behind the heaps, though the same)
        let seen = if stands && behind_heaps { Seen::Again } else { seen };
        count(list, Kind::Root, compute, seen);
        Root { stands, changed }
    }

    /// Sets the vertex buffers `views` from slot `start` on.
    ///
    /// # Safety
    /// An open list; the views name live host buffers.
    pub(crate) unsafe fn vertex_buffers(&mut self, list: &HostList, start: u32, views: &[D3D12_VERTEX_BUFFER_VIEW]) {
        if self.follow(list) {
            let seen = self.vertex_seen(start as usize, views);
            if !self.sends(list, Kind::Vertex, seen) {
                return;
            }
        }
        // SAFETY: the caller's.
        unsafe { list.list.IASetVertexBuffers(start, Some(views)) };
    }

    fn vertex_seen(&mut self, start: usize, views: &[D3D12_VERTEX_BUFFER_VIEW]) -> Seen {
        let (mut same, mut stands) = (true, true);
        for (i, v) in views.iter().enumerate() {
            let Some(had) = self.vertex.get_mut(start + i) else {
                return Seen::New;
            };
            let (bit, value) = (1u32 << (start + i), (v.BufferLocation, v.SizeInBytes, v.StrideInBytes));
            same &= self.vertex_known & bit != 0 && *had == value;
            stands &= self.vertex_stands & bit != 0;
            *had = value;
            self.vertex_known |= bit;
            self.vertex_stands |= bit;
        }
        seen(same, stands)
    }

    /// Sets the index buffer.
    ///
    /// # Safety
    /// An open list; the view names a live host buffer.
    pub(crate) unsafe fn index_buffer(&mut self, list: &HostList, view: &D3D12_INDEX_BUFFER_VIEW) {
        if self.follow(list) {
            let seen = self.index.see((view.BufferLocation, view.SizeInBytes, view.Format.0));
            if !self.sends(list, Kind::Index, seen) {
                return;
            }
        }
        // SAFETY: the caller's.
        unsafe { list.list.IASetIndexBuffer(Some(view)) };
    }

    /// The host's topology is set on `list` by the caller.
    pub(crate) fn topology(&mut self, list: &HostList, topology: i32) {
        if counting() && self.follow(list) {
            let seen = self.topology.see(topology);
            count(list, Kind::Topology, false, seen);
        }
    }

    /// The blend factor (none: 1 in each channel, as D3D12 reads it) is set on `list` by the caller.
    pub(crate) fn blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        if counting() && self.follow(list) {
            let seen = self.blend.see(factor.unwrap_or(&[1.0; 4]).map(f32::to_bits));
            count(list, Kind::Blend, false, seen);
        }
    }

    /// Whether the targets `targets` with depth view `depth` are to be set on `list`, which the
    /// caller does then. (Their views are descriptors of the recording thread's, made for the
    /// call: what they show is compared, not where they are.)
    pub(crate) fn targets(
        &mut self,
        list: &HostList,
        targets: &[Wanted<'_, D3D12_RENDER_TARGET_VIEW_DESC>],
        depth: Option<&Wanted<'_, D3D12_DEPTH_STENCIL_VIEW_DESC>>,
    ) -> bool {
        if !self.follow(list) {
            return true;
        }
        let n = targets.len() + usize::from(depth.is_some());
        let all = (0..n).map(|i| targets.get(i).map_or_else(|| depth.map_or((0, None), target), target));
        let seen = self.targets_seen(all, depth.is_some());
        if seen == Seen::New {
            self.held.clear();
            self.held.extend(targets.iter().filter_map(|t| t.0).chain(depth.and_then(|d| d.0)).cloned());
        }
        self.sends(list, Kind::Targets, seen)
    }

    fn targets_seen(&mut self, all: impl ExactSizeIterator<Item = Target> + Clone, depth: bool) -> Seen {
        // (a depth view is told from a last render target)
        let same_shape = std::mem::replace(&mut self.depth, depth) == depth;
        self.targets.known &= same_shape;
        self.targets.see(all)
    }

    /// The viewports are set on `list` by the caller.
    pub(crate) fn viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        if counting() && self.follow(list) {
            let seen = self.viewports.see(
                viewports.iter().map(|v| [v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth].map(f32::to_bits)),
            );
            count(list, Kind::Viewport, false, seen);
        }
    }

    /// The clip rectangles are set on `list` by the caller.
    pub(crate) fn scissors(&mut self, list: &HostList, rects: &[RECT]) {
        if counting() && self.follow(list) {
            let seen = self.scissors.see(rects.iter().map(|r| [r.left, r.top, r.right, r.bottom]));
            count(list, Kind::Scissor, false, seen);
        }
    }

    /// The stencil reference is set on `list` by the caller.
    pub(crate) fn stencil(&mut self, list: &HostList, reference: u32) {
        if counting() && self.follow(list) {
            let seen = self.stencil.see(reference);
            count(list, Kind::Stencil, false, seen);
        }
    }

    /// The depth bounds are set on `list` by the caller.
    pub(crate) fn bounds(&mut self, list: &HostList, min: f32, max: f32) {
        if counting() && self.follow(list) {
            let seen = self.bounds.see([min.to_bits(), max.to_bits()]);
            count(list, Kind::Bounds, false, seen);
        }
    }
}

/// The root arguments a host list was sent, for the counts alone (`LARP_STATE_COUNT`): what
/// `crate::draw`'s `Sent` leaves out is never seen here.
#[derive(Default)]
pub(crate) struct Arguments {
    list: u64,
    /// Graphics, compute: the bind under way set another root signature than the list had.
    behind: [bool; 2],
    /// Graphics, compute; by root parameter.
    had: [Vec<Argument>; 2],
}

#[derive(Default)]
struct Argument {
    /// A view or table: its kind (0: none) and place.
    view: (u8, u64),
    words: Option<Vec<u32>>,
    stands: bool,
}

impl Arguments {
    fn at(&mut self, list: u64, compute: bool, param: u32) -> &mut Argument {
        if self.list != list {
            self.had.iter_mut().for_each(Vec::clear);
            self.list = list;
        }
        let had = &mut self.had[usize::from(compute)];
        if had.len() <= param as usize {
            had.resize_with(param as usize + 1, Argument::default);
        }
        &mut had[param as usize]
    }

    fn sent(&self, list: &HostList, kind: Kind, compute: bool, seen: Seen) {
        list.state_counts.add(kind, compute, seen, false);
        if self.behind[usize::from(compute)] {
            list.state_counts.bump(cell(kind, compute, APART));
        }
    }

    /// A bind begins to send its arguments, having set the root signature as `root` says, if it did.
    pub(crate) fn bind(&mut self, compute: bool, root: Option<Root>) {
        self.behind[usize::from(compute)] = root.is_some_and(|r| r.changed);
    }

    /// The view or table (`kind`, not 0) at `value` is sent.
    pub(crate) fn view(&mut self, list: &HostList, compute: bool, param: u32, kind: u8, table: bool, value: u64) {
        if counting() {
            let seen = self.view_seen(list.id(), compute, param, (kind, value));
            self.sent(list, if table { Kind::Table } else { Kind::View }, compute, seen);
        }
    }

    fn view_seen(&mut self, list: u64, compute: bool, param: u32, view: (u8, u64)) -> Seen {
        let had = self.at(list, compute, param);
        let seen = seen(had.view == view, had.stands);
        *had = Argument { view, words: None, stands: true };
        seen
    }

    /// Constants are sent, after which the parameter holds `values`.
    pub(crate) fn constants(&mut self, list: &HostList, compute: bool, param: u32, values: &[u32]) {
        if counting() {
            let seen = self.constants_seen(list.id(), compute, param, values);
            self.sent(list, Kind::Constants, compute, seen);
        }
    }

    fn constants_seen(&mut self, list: u64, compute: bool, param: u32, values: &[u32]) -> Seen {
        let had = self.at(list, compute, param);
        let same = had.words.as_deref() == Some(values);
        let seen = seen(same, had.stands);
        if !same {
            let words = had.words.get_or_insert_default();
            words.clear();
            words.extend_from_slice(values);
        }
        (had.view, had.stands) = ((0, 0), true);
        seen
    }

    /// A root signature was set at the bind point: with `kept` the one it had, behind a change of
    /// heaps (the tables, `table`, do not stand), else another or after a loss.
    pub(crate) fn begin(&mut self, compute: bool, kept: bool, table: u8) {
        if counting() {
            for had in &mut self.had[usize::from(compute)] {
                had.stands &= kept && had.view.0 != table;
            }
        }
    }

    /// A dword was written alone into the parameter's constants.
    pub(crate) fn forget(&mut self, compute: bool, param: u32) {
        if counting()
            && let Some(had) = self.had[usize::from(compute)].get_mut(param as usize)
        {
            *had = Argument::default();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::pix_test_support::{MockListLog, mock_host_list};

    /// Both switches of this thread for the length of a test.
    struct Switches;
    impl Switches {
        fn new(count: bool, dedup: bool) -> Self {
            let word = |on: bool| Some(if on { "1" } else { "0" });
            larp_core::switch::set_override("LARP_STATE_COUNT", word(count));
            larp_core::switch::set_override("LARP_STATE_DEDUP", word(dedup));
            Self
        }
    }
    impl Drop for Switches {
        fn drop(&mut self) {
            larp_core::switch::set_override("LARP_STATE_COUNT", None);
            larp_core::switch::set_override("LARP_STATE_DEDUP", None);
        }
    }

    fn view(at: u64) -> D3D12_VERTEX_BUFFER_VIEW {
        D3D12_VERTEX_BUFFER_VIEW { BufferLocation: at, SizeInBytes: 64, StrideInBytes: 16 }
    }

    fn vertex(on: &mut OnHost, list: &HostList, start: u32, places: &[u64]) {
        let views: Vec<_> = places.iter().map(|&at| view(at)).collect();
        // SAFETY: the mock list reads no view.
        unsafe { on.vertex_buffers(list, start, &views) };
    }

    fn index(on: &mut OnHost, list: &HostList, at: u64, format: i32) {
        let format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(format);
        // SAFETY: the mock list reads no view.
        unsafe { on.index_buffer(list, &D3D12_INDEX_BUFFER_VIEW { BufferLocation: at, SizeInBytes: 12, Format: format }) };
    }

    /// The sets the list was given since the last ask.
    fn given(log: &MockListLog) -> Vec<&'static str> {
        log.assert_no_failures();
        std::mem::take(&mut log.sets.lock().unwrap())
    }

    fn figures(list: &HostList, kind: Kind, compute: bool) -> [u32; FIGURES] {
        std::array::from_fn(|f| list.state_counts.0[cell(kind, compute, f)].load(Relaxed))
    }

    /// The targets none, as at a draw behind the title's call: the caller makes the call.
    fn no_targets(on: &mut OnHost, list: &HostList) {
        if on.targets(list, &[], None) {
            // SAFETY: the mock list.
            unsafe { list.list.OMSetRenderTargets(0, None, false, None) };
        }
    }

    #[test]
    fn off_every_set_goes_out_and_nothing_is_kept_or_counted() {
        let _s = Switches::new(false, false);
        let (list, log) = mock_host_list();
        let mut on = OnHost::default();
        for _ in 0..2 {
            vertex(&mut on, &list, 0, &[0x100]);
            index(&mut on, &list, 0x200, 57);
            no_targets(&mut on, &list);
            on.topology(&list, 4);
            on.pipeline(&list, false, 1, 2);
        }
        assert_eq!(given(&log), ["vertex", "index", "targets", "vertex", "index", "targets"]);
        assert!(!on.live && on.vertex_known == 0 && on.index.value.is_none() && on.pipeline.value.is_none());
        assert!(list.state_counts.0.iter().all(|n| n.load(Relaxed) == 0));
    }

    #[test]
    fn on_only_true_repeats_are_left_out() {
        let _s = Switches::new(true, true);
        let (list, log) = mock_host_list();
        let mut on = OnHost::default();
        vertex(&mut on, &list, 0, &[0x100, 0x200]);
        vertex(&mut on, &list, 0, &[0x100, 0x200]);
        vertex(&mut on, &list, 0, &[0x100]); // (what the list has there too)
        assert_eq!(given(&log), ["vertex"]);
        vertex(&mut on, &list, 0, &[0x100, 0x300]);
        vertex(&mut on, &list, 0, &[0x100, 0x200]); // back again: a change each time
        vertex(&mut on, &list, 0, &[0x100, 0x200, 0]); // a slot never set
        vertex(&mut on, &list, 1, &[0x100]);
        vertex(&mut on, &list, 0, &[0x100, 0x200]);
        assert_eq!(given(&log), ["vertex"; 5]);
        assert_eq!(figures(&list, Kind::Vertex, false), [6, 0, 0, 0, 2]);

        index(&mut on, &list, 0x200, 57);
        index(&mut on, &list, 0x200, 57);
        index(&mut on, &list, 0x200, 42); // another format at the same place
        assert_eq!(given(&log), ["index"; 2]);
        no_targets(&mut on, &list);
        no_targets(&mut on, &list);
        assert_eq!(given(&log), ["targets"]);
    }

    /// Nothing is left out behind an event that ends what stood, and the count tells such a set
    /// from a repeat.
    #[test]
    fn no_set_is_left_out_across_an_event_that_ends_what_stood() {
        let _s = Switches::new(true, true);
        let sets = |on: &mut OnHost, list: &HostList| {
            no_targets(on, list);
            vertex(on, list, 0, &[0x100]);
            index(on, list, 0x200, 57);
        };
        let all = ["targets", "vertex", "index"];
        let (list, log) = mock_host_list();
        let mut on = OnHost::default();
        sets(&mut on, &list);
        assert_eq!(given(&log), all);
        sets(&mut on, &list);
        assert!(given(&log).is_empty(), "repeats");
        // Another's work on the list.
        on.lost();
        sets(&mut on, &list);
        assert_eq!(given(&log), all);
        assert_eq!(figures(&list, Kind::Index, false), [2, 0, 1, 0, 1], "set again after a loss, not a repeat");
        // The list's own state gone with a recording: cleared as at a reset.
        on.forget();
        sets(&mut on, &list);
        assert_eq!(given(&log), all);
        // Another host list (a cut, a side list), though nobody said so; and back.
        let (other, other_log) = mock_host_list();
        sets(&mut on, &other);
        assert_eq!(given(&other_log), all);
        sets(&mut on, &list);
        assert_eq!(given(&log), all);
        // The pass that draws a depth twin left its state on the list: no set is left out until
        // the title's is set again.
        list.leave_pass_state_for_test();
        for _ in 0..2 {
            sets(&mut on, &list);
            assert_eq!(given(&log), all);
        }
        // (as a bind does then: `State::set_again`)
        assert!(list.pass_state_left());
        on.lost();
        sets(&mut on, &list);
        assert_eq!(given(&log), all);
        sets(&mut on, &list);
        assert!(given(&log).is_empty());
        // Our compute passes touch none of these.
        on.compute_lost();
        sets(&mut on, &list);
        assert!(given(&log).is_empty());
    }

    /// `alt`: a set made while the switch was off is not taken for what stood before it.
    #[test]
    fn a_phase_off_forgets_what_stood() {
        let (list, log) = mock_host_list();
        let mut on = OnHost::default();
        {
            let _s = Switches::new(false, true);
            vertex(&mut on, &list, 0, &[0x100]);
        }
        {
            let _s = Switches::new(false, false);
            vertex(&mut on, &list, 0, &[0x900]);
        }
        let _s = Switches::new(false, true);
        vertex(&mut on, &list, 0, &[0x100]);
        vertex(&mut on, &list, 0, &[0x100]);
        assert_eq!(given(&log), ["vertex"; 3]);
    }

    /// Counting alone changes nothing that is sent.
    #[test]
    fn counting_alone_sends_the_repeats_and_counts_them() {
        let _s = Switches::new(true, false);
        let (list, log) = mock_host_list();
        let mut on = OnHost::default();
        for _ in 0..3 {
            vertex(&mut on, &list, 0, &[0x100]);
        }
        assert_eq!(given(&log), ["vertex"; 3]);
        assert_eq!(figures(&list, Kind::Vertex, false), [3, 2, 0, 0, 0]);
        let rect = |right| RECT { left: 0, top: 0, right, bottom: 4 };
        on.scissors(&list, &[rect(4)]);
        on.scissors(&list, &[rect(4)]);
        on.scissors(&list, &[rect(4), rect(8)]);
        assert_eq!(figures(&list, Kind::Scissor, false), [3, 1, 0, 0, 0]);
        on.blend_factor(&list, None);
        on.blend_factor(&list, Some(&[1.0; 4])); // what none stands for
        assert_eq!(figures(&list, Kind::Blend, false), [2, 1, 0, 0, 0]);
    }

    #[test]
    fn a_pipeline_like_the_one_before_under_another_object_is_told_apart() {
        let _s = Switches::new(true, false);
        let (list, _log) = mock_host_list();
        let mut on = OnHost::default();
        on.pipeline(&list, false, 1, 0xa);
        on.pipeline(&list, false, 2, 0xa); // the same code and state, another object
        on.pipeline(&list, false, 3, 0xb);
        on.pipeline(&list, false, 4, 0); // (not known: like no other)
        on.pipeline(&list, false, 5, 0);
        assert_eq!(figures(&list, Kind::Pipeline, false), [5, 0, 0, 1, 0]);
        on.compute_lost(); // (a clamp's pipeline was set between)
        on.pipeline(&list, false, 5, 0);
        assert_eq!(figures(&list, Kind::Pipeline, false), [6, 0, 1, 1, 0]);
        on.pipeline(&list, false, 6, 0xc);
        on.compute_lost();
        on.pipeline(&list, false, 7, 0xc);
        on.pipeline(&list, true, 8, 0xd);
        assert_eq!(figures(&list, Kind::Pipeline, false), [8, 0, 1, 1, 0]);
        assert_eq!(figures(&list, Kind::Pipeline, true), [1, 0, 0, 0, 0]);
    }

    /// The sends a bind makes behind another root signature are told from those behind the first
    /// one of a list, a loss and a change of heaps.
    #[test]
    fn root_arguments_behind_another_signature_are_told_apart() {
        let _s = Switches::new(true, false);
        let (list, _log) = mock_host_list();
        let (mut on, mut had) = (OnHost::default(), Arguments::default());
        let (srv, table) = (1, 4);
        let mut bind = |on: &mut OnHost, heaps: usize, root: Option<usize>| {
            if heaps != 0 {
                on.heaps(&list, false, [heaps, 0]);
            }
            let root = root.map(|root| on.root(&list, false, root));
            if let Some(r) = root {
                had.begin(false, r.stands, table);
            }
            had.bind(false, root);
            had.view(&list, false, 2, srv, false, 0x100);
            figures(&list, Kind::View, false)
        };
        assert_eq!(bind(&mut on, 1, Some(10)), [1, 0, 0, 0, 0], "a list's first");
        assert_eq!(bind(&mut on, 0, Some(11)), [2, 0, 1, 1, 0], "another signature");
        assert_eq!(bind(&mut on, 0, None), [3, 1, 1, 1, 0], "the same: a repeat");
        assert_eq!(bind(&mut on, 2, Some(11)), [4, 2, 1, 1, 0], "the same behind other heaps: a repeat");
        on.lost();
        assert_eq!(bind(&mut on, 0, Some(11)), [5, 2, 2, 1, 0], "after another's work");
        assert_eq!(figures(&list, Kind::Root, false), [4, 0, 2, 0, 0]);
        assert_eq!(figures(&list, Kind::Heaps, false), [2, 0, 0, 0, 0]);
    }

    #[test]
    fn targets_are_the_same_by_texture_description_and_depth() {
        let mut on = OnHost::default();
        let a: Target = (0x10, Some([28, 4, 0, 0, 0, 0]));
        let mip: Target = (0x10, Some([28, 4, 1, 0, 0, 0]));
        let whole: Target = (0x10, None);
        let b: Target = (0x20, Some([28, 4, 0, 0, 0, 0]));
        let mut set = |targets: &[Target], depth| on.targets_seen(targets.iter().copied(), depth);
        assert_eq!(set(&[a], false), Seen::New);
        assert_eq!(set(&[a], false), Seen::Repeat);
        for other in [&[mip][..], &[whole], &[b], &[a, b], &[b, a], &[]] {
            assert_eq!(set(other, false), Seen::New, "{other:x?}");
        }
        assert_eq!(set(&[a], false), Seen::New);
        // (as a depth view it is another)
        assert_eq!(set(&[a], true), Seen::New);
        assert_eq!(set(&[a], true), Seen::Repeat);
        on.lost();
        assert_eq!(on.targets_seen([a].into_iter(), true), Seen::Again);
    }

    #[test]
    fn root_arguments_are_counted_by_value_and_loss() {
        let _s = Switches::new(true, false);
        let mut had = Arguments::default();
        let (srv, table) = (1, 4);
        assert_eq!(had.view_seen(7, false, 2, (srv, 0x100)), Seen::New);
        assert_eq!(had.view_seen(7, false, 3, (table, 0x100)), Seen::New);
        assert_eq!(had.constants_seen(7, false, 0, &[1, 2]), Seen::New);
        assert_eq!(had.constants_seen(7, false, 0, &[1, 3]), Seen::New);
        // The signature set over itself behind other heaps: a resend is a repeat, but a table's.
        had.begin(false, true, table);
        assert_eq!(had.view_seen(7, false, 2, (srv, 0x100)), Seen::Repeat);
        assert_eq!(had.view_seen(7, false, 3, (table, 0x100)), Seen::Again);
        assert_eq!(had.constants_seen(7, false, 0, &[1, 3]), Seen::Repeat);
        // Another signature: needed, the same value.
        had.begin(false, false, table);
        assert_eq!(had.view_seen(7, false, 2, (srv, 0x100)), Seen::Again);
        assert_eq!(had.constants_seen(7, false, 0, &[1, 3]), Seen::Again);
        had.forget(false, 0);
        assert_eq!(had.constants_seen(7, false, 0, &[1, 3]), Seen::New);
        // The compute side and another list have their own.
        assert_eq!(had.view_seen(7, true, 2, (srv, 0x100)), Seen::New);
        assert_eq!(had.view_seen(8, false, 2, (srv, 0x100)), Seen::New);
    }

    #[test]
    fn a_lists_counts_reach_the_report_once() {
        let _s = Switches::new(true, false);
        let totals = [const { AtomicU64::new(0) }; CELLS];
        let (list, _log) = mock_host_list();
        let counts = &list.state_counts;
        for seen in [Seen::New, Seen::Repeat, Seen::Again, Seen::Again] {
            counts.add(Kind::Vertex, false, seen, false);
        }
        counts.add(Kind::Vertex, false, Seen::Repeat, true);
        counts.add(Kind::Root, true, Seen::New, false);
        counts.bump(cell(Kind::Pipeline, false, SENT));
        counts.bump(cell(Kind::Pipeline, false, APART));
        for (kind, max, counted) in [(10, 1, false), (10, 4, true), (0, 1, false), (1, 1, false)] {
            indirect(&list, kind, max, counted);
        }
        event(&list, Event::SetAgain);
        counts.flush_into(&totals);
        counts.flush_into(&totals);
        let totals = totals.map(AtomicU64::into_inner);
        assert_eq!(
            sets(&totals, false, 2.0).as_deref(),
            Some("pipelines 0.5 (the code and state of the one before, another object 0.5); \
                  vertex buffers 2.0 (already there 0.5, there before a loss 1.0, more left out 0.5)")
        );
        assert_eq!(sets(&totals, true, 1.0).as_deref(), Some("root signatures 1.0"));
        assert_eq!(
            events(&totals, 1.0).as_deref(),
            Some("indirect mesh draws 2.0; indirect draws 1.0; indirect indexed draws 1.0; indirect draws of several records 1.0; \
                  indirect draws with a count buffer 1.0; times all state set again 1.0")
        );
        assert!(sets(&[0; CELLS], false, 1.0).is_none() && events(&[0; CELLS], 1.0).is_none());
    }
}
