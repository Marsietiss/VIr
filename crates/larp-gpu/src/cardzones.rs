//! Where the card's time goes: as zones in the profiler (builds that are
//! its client, `larp_tracy::ON`), and in any build with
//! `LARP_CARD_TIMES` set as sums by what ran, printed with the frame
//! line ([`report`]). Nothing otherwise.
//!
//! A host list recorded while a profiler is connected, or with the sums
//! on, takes a timestamp
//! of the card's clock at its start ([`START`]) and wherever the work
//! recorded into it becomes another kind ([`mark`]): draws into another set of targets, dispatches of
//! another program, work of the layer's own, the title's next render
//! phase ([`title_records`]). Each of these places ends the host's render
//! pass anyway, or follows a call that did. The list's close takes the last
//! one and copies them all into a buffer of the list's that stays mapped.
//!
//! Nothing waits for them. When the list's flight lands
//! ([`landed`], the thread that lands flights) the values are there, and
//! each stretch between two of them goes to the profiler as a zone on the
//! row of the host queue that ran the list, inside a zone for the title's
//! phase where one was named.
//!
//! What a zone's length is: the time between two timestamps on one queue.
//! The card runs both queues at once, so a zone holds whatever the other
//! queue's work took from it.
//! A list holds at most [`limit`] marks; what it records past them is in
//! the last zone.
//!
//! The layer's own lists, those no title list is recorded into, take
//! timestamps the same way ([`layer`]): each is one kind of work under a
//! name of its own, its first timestamp at its start, the last at its
//! close ([`layer_close`]). They are the sends ahead of a submission's
//! lists on the graphics queue (uploads into texture objects, the texture
//! events' uploads, readback objects' bytes,
//! card copies brought up to date, copies between card copies), and among
//! its lists on its queue the title's waits recorded again, the state
//! preludes, the copies back behind the lists, the compare of card copies,
//! and the present's copy. Their marks are kept on the thread that
//! prepares the submission ([`LAYERS`]) and go with its flight
//! ([`layers_sent`]), whose landing lands them in the order the queues ran
//! them ([`layers_landed`]). The time between two lists' zones on a queue
//! is the card idle, or lists that take no timestamps: the copy queue's
//! (below), the relay's fetch of card copies' pieces, which is no flight's,
//! and every list of a submission that was waited for at once, which lands
//! nothing.
//!
//! Frame generation's lists are no flight's either: with the sums on they
//! keep their marks themselves ([`OwnerLanded`]), and their owner lands each
//! once its fence says the list has run, when it next looks: at the title's
//! next present, before the next list it records, where its pacer wakes,
//! and when frame generation goes off. That is later than the flights
//! around it land, so a list that ran right before a report is summed in
//! the next one, and its time is in the time between lists of the first as
//! well: at most the lists of one of the title's frames.
//!
//! The copy queue's lists take none. Its timestamps are a query heap of
//! their own kind, and under vkd3d-proton the copy queue is the card's
//! transfer-only queue family where it has one (`device.c`,
//! `VKD3D_QUEUE_FAMILY_TRANSFER`), while the runtime resets and reads a
//! timestamp heap with `vkCmdResetQueryPool` and
//! `vkCmdCopyQueryPoolResults` in the list's own command buffer
//! (`command.c`, `d3d12_command_list_EndQuery`, `_ResolveQueryData`),
//! commands Vulkan allows on graphics and compute queues only. With them
//! on the copy queue's lists the card stopped at the third frame on the
//! NVIDIA driver. What the copy queue costs the host queues is in the time
//! their submissions stand behind a wait for it ([`behind`]).
//!
//! The sums (`LARP_CARD_TIMES`, [`times`]): each stretch between two
//! timestamps is added to its mark's name when the list lands, by queue, and
//! the frame line is followed by the heaviest forty. Dispatches go under
//! their program, and with the sums on so do draws, under their pipeline's
//! programs (not their set of targets, the profiler's coarser zones): a
//! timestamp wherever the draws change pipeline. Under vkd3d-proton that
//! does not end its render pass: a timestamp whose index the list has not
//! used yet is written inside the open pass, its reset moved to the list's
//! start (`d3d12_command_list_EndQuery`). A stretch runs to the
//! next mark, so it holds what the title recorded after the work it is
//! named for (clears, copies, barriers) and the layer's own work there.
//! The layer's upscaler is the exception: a mark behind it
//! ([`AFTER_UPSCALER`]) ends its stretch where its work ends.
//! Marks a full list could not take are counted ([`FULL`]): their work is
//! in the stretch of the list's last mark. With the sums on, the time
//! between the end of one list and the start of the next on a queue goes
//! there too ([`BETWEEN`], [`between`]): what no timestamp accounts for.
//! It is told apart by how the next list came to the queue ([`sending`]):
//! between two lists of one actual ExecuteCommandLists call (a submission here);
//! before a submission's first list, the part before the submission was
//! sent, where the queue had nothing to run, and the part after, where it
//! had the list and did not begin it, by the waits the queue was told to
//! make ahead of the submission ([`behind`]: for the copy queue's fence,
//! the other queue's, the relay's fetch), with how long the submission
//! had been sent when the list ahead of it ended: one sent long before
//! did not stand for work that was sent just ahead of it. What else stands where the queue
//! had the list: lists that take no timestamps, the host's own step from
//! one list to the next, and the read-back of the list before, which is
//! behind its last timestamp. That last is measured: one
//! close in [`PROBE_EVERY`] reads its timestamps back twice with a
//! timestamp between, and the report scales what the first took.

use crate::host::HostList;
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12GraphicsCommandList, ID3D12QueryHeap,
    ID3D12CommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// The mark at the start of a list ([`own`]): what the title records before
/// its first draw or dispatch there (clears, copies, barriers).
pub(crate) const START: &str = "list start, before a draw or dispatch";

/// The mark behind the layer's answer to the title's upscaler dispatch
/// ([`own`]; `crate::dlss`, `crate::fsr`): what the title records from
/// there to its next draw or dispatch (copies, clears, barriers), which
/// the stretches of the upscaler and of the layer's work with it would
/// hold otherwise.
pub(crate) const AFTER_UPSCALER: &str = "the title's work behind its upscaler dispatch";

/// Whether the card's time is summed by what ran (`LARP_CARD_TIMES` on, in
/// the switch words of `larp_core::switch`: `set LARP_CARD_TIMES=0 && ...`
/// stores `"0 "`, which is off). With `LARP_CARD_TIMES=live` it starts off and
/// the control port's `card_times` turns it on and off ([`set_times_live`]).
#[inline(always)]
pub fn times() -> bool {
    armed() && TIMES.load(Ordering::Relaxed)
}

/// Whether [`times`] is on now; read only where [`armed`].
static TIMES: AtomicBool = AtomicBool::new(false);

/// Whether [`times`] is on or may be turned on in this run.
pub fn armed() -> bool {
    static ARMED: OnceLock<bool> = OnceLock::new();
    *ARMED.get_or_init(|| {
        let live = std::env::var("LARP_CARD_TIMES").is_ok_and(|v| v.trim().eq_ignore_ascii_case("live"));
        let on = !live && larp_core::switch::on("LARP_CARD_TIMES");
        TIMES.store(on, Ordering::Relaxed);
        if live {
            tracing::info!("LARP_CARD_TIMES=live: the card's time is summed once the control port's card_times is on");
        }
        on || live
    })
}

/// The control port's `card_times`: turns the sums on or off; the state before. A list takes it at
/// its next recording, so the first report after a change holds what was left from before it.
/// Refused unless the start armed it (`LARP_CARD_TIMES=live` or on).
pub fn set_times_live(on: bool) -> Result<bool, String> {
    if !armed() {
        return Err("card_times: start with LARP_CARD_TIMES=live (or 1) to switch it live".into());
    }
    Ok(TIMES.swap(on, Ordering::Relaxed))
}

/// Whether lists take timestamps at all in this run.
#[inline(always)]
pub(crate) fn on() -> bool {
    (larp_tracy::ON && tracy_card()) || armed()
}

/// Whether a Tracy build takes the card's timestamps for the profiler: yes, unless
/// `LARP_CARD_TIMES_TRACY=0` (PRO6 CPU-SPIKES; read once; runtime-only by the
/// `LARP_CARD_TIMES_` prefix). Seen (pc5-st-tracy, 18 Dec): in the >50 ms frames the list
/// resets on every list-translating thread stood ~9 ms (up to 18), 98% of it outside every
/// zone of the reset, i.e. in [`own`] (this module's marks lock and timestamps), work a build
/// without Tracy never does; `0` leaves the CPU's timeline as the scored exe runs it.
fn tracy_card() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_CARD_TIMES_TRACY").map_or(true, |v| v.trim() != "0"))
}

/// `LARP_CARD_TIMES_EVENTS=1` (off; read once; runtime-only by the `LARP_CARD_TIMES_` prefix, so
/// the warm manifest is the same with it): each mark a list takes also opens a host PIX event of
/// the mark's name, the one before it closed, and the list's close closes the last. A GPU Trace of
/// Nsight Graphics (builds\r141.sh) then names its ranges as the profiler's card zones and the
/// sums are named. Marks are taken only with the sums on (`LARP_CARD_TIMES`) or a profiler
/// connected, so it needs one of them; nothing without them. Not with `LARP_PIX_MARKERS` on: the
/// title's forwarded events would nest across these.
fn events() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_CARD_TIMES_EVENTS");
        if on {
            tracing::info!("LARP_CARD_TIMES_EVENTS=1: card time marks are host PIX events too (for Nsight)");
        }
        on
    })
}

/// Whether a mark that finds `taken` marks on its list closes the event of the one before it.
#[inline(always)]
fn event_ends_before(taken: usize) -> bool {
    taken > 0
}

/// Whether a close of a list that took `taken` marks closes the event of the last.
#[inline(always)]
fn event_ends_at_close(taken: usize) -> bool {
    taken > 0
}

/// [`events`]: the host event for a mark named `name` that finds `taken` marks on `list`.
fn event_at_mark(list: &ID3D12GraphicsCommandList, taken: usize, name: &str) {
    // SAFETY: an open list; the runtime copies the UTF-16LE text on record. Each mark's event
    // is closed by the next mark or the list's close ([`event_ends_before`], [`close_on`]).
    unsafe {
        if event_ends_before(taken) {
            list.EndEvent();
        }
        crate::pix::with_utf16_nul(name, |wide| {
            list.BeginEvent(crate::pix::METADATA_UNICODE, Some(wide.as_ptr().cast()), (wide.len() * 2) as u32);
        });
    }
}

/// Whether a draw is marked by its pipeline and not by its targets.
#[inline(always)]
pub(crate) fn draws_by_pipeline() -> bool {
    times()
}

/// Marks a list keeps: one timestamp each and one at the close. By
/// pipeline a list marks far more often than for the profiler's zones.
fn limit() -> usize {
    // (armed, not on now: a list keeps its heap over a change)
    if armed() { 4095 } else { 255 }
}

/// Marks not taken since the last report because their list was full.
static FULL: AtomicU64 = AtomicU64::new(0);
static SPARE_DROPPED: AtomicU64 = AtomicU64::new(0);

/// Frames presented since the last report: what the sums are divided by.
/// (The frame line's own count is of its last second only, and the line
/// and the report come every five.)
static FRAMES: AtomicU64 = AtomicU64::new(0);
/// Present index at submission, independent of report windows.
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// At each frame presented.
#[inline(always)]
pub(crate) fn frame() {
    if times() {
        PRESENTS.fetch_add(1, Ordering::Relaxed);
        FRAMES.fetch_add(1, Ordering::Relaxed);
    }
}

thread_local! {
    /// What the title is recording on this thread ([`title_records`]).
    static SCOPE: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// Says what the title records on this thread from here on (`None`:
/// nothing named), and what was said before: the name of a zone around
/// the work recorded meanwhile. For a hook around a stretch of the
/// title's recording, which puts back what it got.
pub fn title_records(what: Option<&'static str>) -> Option<&'static str> {
    SCOPE.replace(what)
}

/// The timestamps of a list and where they are read.
struct Stamps {
    heap: ID3D12QueryHeap,
    /// Room for the heap's timestamps twice: a close reads them back into
    /// the first half, and a close that measures the read-back
    /// ([`PROBE_EVERY`]) into the second half first.
    back: ID3D12Resource,
    /// `back`, mapped for as long as it lives.
    at: *const u64,
    /// The heap's timestamps: the bytes of half of `back`, over 8.
    count: u32,
}

/// A place in a list where its work became another kind.
struct Mark {
    scope: Option<&'static str>,
    name: Cow<'static, str>,
}

#[derive(Default)]
struct Marks {
    stamps: Option<Stamps>,
    /// Mark `i` is at timestamp `i`.
    marks: Vec<Mark>,
    /// Whether this recording takes timestamps: a profiler was connected
    /// at its first mark.
    on: bool,
    /// Timestamps the close copied out (0: none): one for each mark and
    /// the close's.
    closed: usize,
    /// The close measured its read-back ([`PROBE_EVERY`]): one more
    /// timestamp is behind those, taken after a read-back.
    probed: bool,
}

// SAFETY: the pointer is into a mapped buffer the struct owns.
unsafe impl Send for Marks {}

/// A host list's marks.
#[derive(Default)]
pub(crate) struct OnList {
    /// What the last mark was for (0: none since the reset).
    key: AtomicU64,
    marks: Mutex<Marks>,
}

fn warm_before_attach(enabled: bool, connected: bool, card_times: bool) -> bool {
    enabled && !connected && !card_times
}

#[test]
fn warm_before_attach_preserves_active_capture_and_disabled_paths() {
    assert!(warm_before_attach(true, false, false));
    assert!(!warm_before_attach(false, false, false));
    assert!(!warm_before_attach(true, true, false));
    assert!(!warm_before_attach(true, false, true));
}

impl OnList {
    fn marks(&self) -> std::sync::MutexGuard<'_, Marks> {
        self.marks.lock().unwrap_or_else(|e| e.into_inner())
    }

    // Connecting Tracy makes the first mark on every live list allocate a query
    // heap and mapped readback. Spread those allocations over list creation
    // before attachment. Never enable timestamps or change which marks are taken.
    pub(crate) fn warm_title(&mut self) {
        static WARM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !larp_tracy::ON {
            return;
        }
        let enabled = *WARM.get_or_init(|| larp_core::switch::on_unless_off("LARP_LIST_STAMP_WARM"));
        if !enabled || !warm_before_attach(enabled, larp_tracy::connected(), times()) {
            return;
        }
        let m = self.marks.get_mut().unwrap_or_else(|e| e.into_inner());
        if m.stamps.is_none() {
            m.stamps = stamps(limit() as u32 + 2);
            if m.stamps.is_some() {
                static ACTIVE: std::sync::Once = std::sync::Once::new();
                ACTIVE.call_once(|| tracing::info!("LARP_LIST_STAMP_WARM=1 active: prepared title list timestamp storage before Tracy attachment"));
            }
        }
    }

    fn clear_marks(&self) {
        self.key.store(0, Ordering::Relaxed);
        let mut m = self.marks();
        m.marks.clear();
        (m.on, m.closed, m.probed) = (false, 0, false);
    }

    /// For a list taken into use again.
    pub(crate) fn reset(&self) {
        if !on() {
            return;
        }
        self.clear_marks();
    }
}

/// Discards any recorded marks on a list that is skipped without submission,
/// so `landed` does not read stale or unpopulated GPU timestamps for it.
pub(crate) fn discard(list: &HostList) {
    list.zones.reset();
}

/// A heap of `count` timestamps for a list and its read-back buffer: one
/// for each mark the list may take, the close's, and the one a close that
/// measures its read-back takes.
fn stamps(count: u32) -> Option<Stamps> {
    let device = &crate::host::host()?.device;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(count) * 8 * 2,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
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
    Some(Stamps { heap: heap?, back: back?, at: at.cast(), count })
}

/// Before work of kind `what` (not 0) is recorded into `list`: a mark
/// named by `name` if the last one was for another kind or under another
/// phase of the title's.
#[inline(always)]
pub(crate) fn mark(list: &HostList, what: u64, name: impl FnOnce() -> Cow<'static, str>) {
    // (armed or a Tracy build, but nothing gathers now: no name is made and no lock taken)
    if !on() || !(times() || larp_tracy::connected()) {
        return;
    }
    let scope = SCOPE.get();
    let key = (what ^ scope.map_or(0, |s| (s.as_ptr() as u64).rotate_left(32))) | 1;
    if list.zones.key.load(Ordering::Relaxed) != key {
        marked(&list.list, &list.zones, key, scope, name());
    }
}

/// [`mark`] for work of the layer's own, by its name.
#[inline(always)]
pub(crate) fn own(list: &HostList, name: &'static str) {
    mark(list, name.as_ptr() as u64, || Cow::Borrowed(name));
}

/// A mark of `zones`, the marks of `list`, open.
fn marked(
    list: &ID3D12GraphicsCommandList,
    zones: &OnList,
    key: u64,
    scope: Option<&'static str>,
    name: Cow<'static, str>,
) {
    zones.key.store(key, Ordering::Relaxed);
    let mut m = zones.marks();
    if m.marks.is_empty() {
        m.on = times() || larp_tracy::connected();
        if m.on && m.stamps.is_none() {
            m.stamps = stamps(limit() as u32 + 2);
            m.on = m.stamps.is_some();
        }
    }
    if !m.on {
        return;
    }
    if m.marks.len() == limit() {
        FULL.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let at = m.marks.len() as u32;
    if events() && m.stamps.is_some() {
        event_at_mark(list, at as usize, &name);
    }
    if let Some(stamps) = &m.stamps {
        // SAFETY: an open list and its own heap.
        unsafe { list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
    }
    m.marks.push(Mark { scope, name });
}

/// At the close of `list`, behind everything recorded into it: the last
/// timestamp, and all of them into the list's buffer.
pub(crate) fn close(list: &HostList) {
    if !on() {
        return;
    }
    close_on(&list.list, &list.zones);
}

/// [`close`] of `list`, whose marks are `zones`.
fn close_on(list: &ID3D12GraphicsCommandList, zones: &OnList) {
    let mut m = zones.marks();
    let count = m.marks.len() as u32;
    if !m.on || count == 0 {
        return;
    }
    let Some(stamps) = &m.stamps else {
        return;
    };
    // One close in so many measures what the read-back takes: the same
    // read-back first, into the buffer's second half, and a timestamp
    // behind it. The read-back that counts then takes that timestamp too.
    let probed = times() && PROBES.fetch_add(1, Ordering::Relaxed) % PROBE_EVERY == 0;
    // SAFETY: an open list, its own heap and read-back buffer; the event closed is the last
    // mark's ([`event_at_mark`]).
    unsafe {
        if events() && event_ends_at_close(count as usize) {
            list.EndEvent();
        }
        list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
        if probed {
            let half = u64::from(stamps.count) * 8;
            list.ResolveQueryData(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, &stamps.back, half);
            list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, count + 1);
        }
        list.ResolveQueryData(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1 + u32::from(probed), &stamps.back, 0);
    }
    (m.closed, m.probed) = (count as usize + 1, probed);
}

/// A list's read-back of its timestamps is on the card behind its last
/// timestamp, in the time before the next list ([`between`]). One close in
/// this many measures it, on lists as they come.
const PROBE_EVERY: u64 = 8;

/// The closes since the start, for [`PROBE_EVERY`].
static PROBES: AtomicU64 = AtomicU64::new(0);

/// What the measured read-backs took since the last report, per host queue.
static READ_BACKS: [Mutex<Sum>; 2] = [const { Mutex::new(Sum { stretches: 0, ticks: 0, longest: 0 }) }; 2];

/// A list of the layer's own ([`layer`]), one recording of it: its one
/// mark, the host queue that runs it, and where among its submission's
/// lists it runs.
pub(crate) struct Layer {
    /// The list, for [`layer_close`] to find it by.
    list: usize,
    zones: OnList,
    queue: usize,
    /// Sent to the graphics queue at once, ahead of its submission's
    /// lists; else among them, on the submission's queue.
    ahead: bool,
    /// Among them: before the submission's title list of this place in
    /// the order they run (their number: behind all of them). Set by
    /// [`layers_before`].
    at: Option<usize>,
}

thread_local! {
    /// The layer's own lists recorded on this thread for the submission
    /// it prepares, in the order they were closed ([`layers_sent`] takes
    /// them).
    static LAYERS: RefCell<Vec<Layer>> = const { RefCell::new(Vec::new()) };
}

/// Layers whose runs were read, or will not be: their timestamps are
/// used again by the next [`layer`].
static SPARE: Mutex<SpareLayers> = Mutex::new(SpareLayers::new());
/// Maximum number of spare [`Layer`] objects retained for reuse.
const MAX_SPARE_LAYERS: usize = 256;
/// Maximum retained byte footprint across spare [`Layer`] entries in [`SPARE`].
const MAX_SPARE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Default)]
struct SpareLayers {
    layers: Vec<Layer>,
    bytes: usize,
}

fn layer_retained_bytes(layer: &Layer) -> usize {
    let m = layer.zones.marks();
    let marks_bytes = m.marks.capacity() * std::mem::size_of::<Mark>()
        + m.marks
            .iter()
            .map(|mark| match &mark.name {
                Cow::Owned(name) => name.capacity(),
                Cow::Borrowed(_) => 0,
            })
            .sum::<usize>();
    let stamps_bytes = m.stamps.as_ref().map_or(0, |s| {
        (usize::try_from(s.count).unwrap_or(0) * std::mem::size_of::<u64>() * 2)
            .next_multiple_of(64 << 10)
    });
    std::mem::size_of::<Layer>() + marks_bytes + stamps_bytes
}

impl SpareLayers {
    const fn new() -> Self {
        Self {
            layers: Vec::new(),
            bytes: 0,
        }
    }

    fn pop(&mut self) -> Option<Layer> {
        let layer = self.layers.pop()?;
        self.bytes = self.bytes.saturating_sub(layer_retained_bytes(&layer));
        Some(layer)
    }

    fn extend(&mut self, incoming: Vec<Layer>) -> Vec<Layer> {
        let mut excess = Vec::new();
        for layer in incoming {
            if self.layers.len() >= MAX_SPARE_LAYERS {
                excess.push(layer);
                continue;
            }
            let bytes = layer_retained_bytes(&layer);
            if self.bytes.saturating_add(bytes) <= MAX_SPARE_BYTES {
                self.bytes += bytes;
                self.layers.push(layer);
            } else {
                excess.push(layer);
            }
        }
        excess
    }
}

fn return_spare(layers: Vec<Layer>) {
    if layers.is_empty() {
        return;
    }
    for layer in &layers {
        layer.zones.clear_marks();
    }
    let excess = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.extend(layers)
    };
    if !excess.is_empty() {
        SPARE_DROPPED.fetch_add(excess.len() as u64, Ordering::Relaxed);
    }
    drop(excess);
}

/// At the start of `list`, a list of the layer's own, open and recorded
/// while a submission is prepared on this thread (or, the present's copy,
/// right before it): its first timestamp, under `name`. `ahead`: the list
/// goes to the graphics queue at once, ahead of the submission's lists;
/// else it runs among them. [`layer_close`] takes its last.
pub(crate) fn layer(list: &ID3D12GraphicsCommandList, ahead: bool, name: &'static str) {
    if !on() || !(times() || larp_tracy::connected()) {
        return;
    }
    let spare = SPARE.lock().unwrap_or_else(|e| e.into_inner()).pop();
    let mut layer = match spare {
        Some(layer) => layer,
        None => {
            // One mark, the close's, and a measured read-back's.
            let Some(stamps) = stamps(3) else {
                return;
            };
            let zones = OnList::default();
            zones.marks().stamps = Some(stamps);
            Layer { list: 0, zones, queue: 0, ahead: false, at: None }
        }
    };
    layer.zones.reset();
    (layer.list, layer.queue, layer.ahead, layer.at) = (list.as_raw() as usize, crate::queues::GRAPHICS, ahead, None);
    marked(list, &layer.zones, key(name), None, Cow::Borrowed(name));
    LAYERS.with(|l| l.borrow_mut().push(layer));
}

/// `list`, a list of the layer's own that [`layer`] began and that is not sent yet, goes to its
/// queue behind every one begun since (`crate::host` `front`).
pub(crate) fn layer_last(list: &ID3D12GraphicsCommandList) {
    if !on() {
        return;
    }
    let at = list.as_raw() as usize;
    LAYERS.with(|layers| {
        let mut layers = layers.borrow_mut();
        if let Some(i) = layers.iter().rposition(|x| x.list == at) {
            layers[i..].rotate_left(1);
        }
    });
}

/// Before `list`, a list of the layer's own that [`layer`] began, is
/// closed: [`close`] for it.
pub(crate) fn layer_close(list: &ID3D12GraphicsCommandList) {
    if !on() {
        return;
    }
    let at = list.as_raw() as usize;
    LAYERS.with(|layers| {
        if let Some(layer) = layers.borrow_mut().iter_mut().rev().find(|x| x.list == at && x.zones.marks().closed == 0) {
            close_on(list, &layer.zones);
        }
    });
}

/// What a mark of the layer's own work under `name` is told from the one
/// before it by ([`OnList::key`]).
fn key(name: &'static str) -> u64 {
    name.as_ptr() as u64 | 1
}

/// Marks a list its owner lands keeps ([`OwnerLanded`]): frame generation's
/// take two.
const OWNER_LANDED_MARKS: usize = 2;

/// The marks of a list of the layer's own that is no flight's (frame
/// generation's, `crate::dlssfg`): its owner sends it to the graphics
/// queue itself, and lands it once it knows the list has run. With the
/// sums on only; nothing otherwise.
#[derive(Default)]
pub(crate) struct OwnerLanded {
    zones: OnList,
}

impl OwnerLanded {
    /// At the start of `list`, open: its first timestamp, under `name`.
    /// The marks of a run before it that did not land ([`Self::landed`])
    /// are dropped.
    pub(crate) fn begin(&mut self, list: &ID3D12GraphicsCommandList, name: &'static str) {
        if !times() {
            return;
        }
        self.zones.reset();
        {
            let mut m = self.zones.marks();
            if m.stamps.is_none() {
                // Its marks, the close's, and a measured read-back's.
                m.stamps = stamps(OWNER_LANDED_MARKS as u32 + 2);
            }
            if m.stamps.is_none() {
                return;
            }
        }
        marked(list, &self.zones, key(name), None, Cow::Borrowed(name));
    }

    /// Before work of another kind is recorded into `list`: a mark under
    /// `name`, if the last one was under another. Nothing if [`Self::begin`]
    /// took no timestamp; a mark past [`OWNER_LANDED_MARKS`] is not taken
    /// but counted ([`FULL`]).
    pub(crate) fn mark(&self, list: &ID3D12GraphicsCommandList, name: &'static str) {
        if !times() {
            return;
        }
        let key = key(name);
        if self.zones.key.load(Ordering::Relaxed) == key {
            return;
        }
        let taken = self.zones.marks().marks.len();
        if taken == 0 {
            return;
        }
        if taken == OWNER_LANDED_MARKS {
            FULL.fetch_add(1, Ordering::Relaxed);
            return;
        }
        marked(list, &self.zones, key, None, Cow::Borrowed(name));
    }

    /// Before `list` is closed and sent to the graphics queue, behind
    /// everything recorded into it. Its owner submits outside Host::ecl.
    pub(crate) fn close(&mut self, _host: &crate::host::Host, list: &ID3D12GraphicsCommandList) {
        if !times() {
            return;
        }
        close_on(list, &self.zones);
    }

    /// The list was closed and not sent after all: nothing of it lands.
    pub(crate) fn not_sent(&mut self) {
        if times() {
            self.zones.reset();
        }
    }

    /// The card has run the list, which the caller knows by the fence it
    /// signalled behind it: [`landed`] for it, once for each run. Lists of
    /// one owner land in the order they ran.
    pub(crate) fn landed(&mut self) {
        if !times() {
            return;
        }
        // Closing is not submission. No measured ExecuteCommandLists time here.
        landed_on(crate::queues::GRAPHICS, &self.zones, Sending::default(), "owner");
        self.zones.reset();
    }
}

/// A wait a host queue was told to make before it runs what is sent to it
/// from then on ([`behind`]): for the copy queue's fence.
pub(crate) const WAIT_COPY: u8 = 1;
/// For the other host queue's fence, by a wait of the title's.
pub(crate) const WAIT_OTHER: u8 = 2;
/// The compute queue's, for the relay's fetch of card copies.
pub(crate) const WAIT_FETCH: u8 = 4;
/// For the other host queue's fence, for something both queues' lists touch
/// (`crate::queues::WHY_SHARED`).
pub(crate) const WAIT_SHARED: u8 = 8;
/// The same, for the layer's sends and what it cannot tell (`WHY_SEND`, `WHY_UNTOLD`).
pub(crate) const WAIT_LAYER: u8 = 16;
/// The same, for a title list with a wait for earlier work (`WHY_SETUP`).
pub(crate) const WAIT_SETUP: u8 = 32;
/// The sets of waits there are.
const WAIT_SETS: usize = 64;

/// The `WAIT_` of a wait for the other host queue put there for `why` (a `WHY_` of
/// `crate::queues`).
pub(crate) fn wait_for(why: usize) -> u8 {
    match why {
        crate::queues::WHY_SHARED => WAIT_SHARED,
        crate::queues::WHY_SEND | crate::queues::WHY_UNTOLD => WAIT_LAYER,
        crate::queues::WHY_SETUP => WAIT_SETUP,
        _ => WAIT_OTHER,
    }
}

/// The waits (`WAIT_`) put on each host queue since a submission's first
/// lists were last sent to it.
static WAITS: [AtomicU8; 2] = [const { AtomicU8::new(0) }; 2];
/// GPU-WAITS-1: of them, the layer's own by site (`crate::layerwait`'s
/// `SITE_`, a bit each).
static LAYER_SITES: [std::sync::atomic::AtomicU16; 2] = [const { std::sync::atomic::AtomicU16::new(0) }; 2];

/// Host queue `queue` was told to make a wait of the layer's own at `site`
/// (a `SITE_` of `crate::layerwait`), besides its [`WAIT_LAYER`] or other
/// bit. With the sums on only.
pub(crate) fn behind_layer(queue: usize, site: usize) {
    if times() {
        LAYER_SITES[queue].fetch_or(1 << site, Ordering::Relaxed);
    }
}

/// Host queue `queue` was told to make the wait `what` (a `WAIT_`): the
/// next submission sent to it stands behind it. With the sums on only.
pub(crate) fn behind(queue: usize, what: u8) {
    if times() {
        WAITS[queue].fetch_or(what, Ordering::Relaxed);
    }
}

/// What a submission stood behind, for the report: the waits `behind`
/// (`WAIT_` bits) put on its queue ahead of it.
fn behind_name(behind: u8) -> Cow<'static, str> {
    const NAMES: [(u8, &str); 6] = [
        (WAIT_COPY, "the copy queue"),
        (WAIT_OTHER, "the other queue by the title"),
        (WAIT_FETCH, "the relay's fetch"),
        (WAIT_SHARED, "the other queue over what both touch"),
        (WAIT_LAYER, "the other queue for the layer"),
        (WAIT_SETUP, "the other queue for a setup list"),
    ];
    if behind == 0 {
        return Cow::Borrowed("no wait put on the queue");
    }
    let of: Vec<&str> = NAMES.iter().filter(|n| behind & n.0 != 0).map(|n| n.1).collect();
    Cow::Owned(format!("behind a wait for {}", of.join(" and ")))
}

/// One actual ExecuteCommandLists call. The calibration and list timestamps
/// use the same GPU clock. A zero clock is unknown, never evidence of lateness.
#[derive(Clone, Copy, Default)]
pub(crate) struct Sending {
    submission: u64,
    frame: u64,
    clock: u64,
    behind: u8,
    layer: u16,
}

/// One submission lock holder at a time. A different thread can flush the
/// joiner, so the executing thread's TLS cannot identify the flight. Store
/// only pointer identities, never dereference them. Take the batch at the
/// flight boundary so recycled lists in subsequent flights cannot alias.
#[derive(Default)]
pub(crate) struct Calls(Vec<(usize, Sending)>);
static CALLS: Mutex<Option<Calls>> = Mutex::new(None);

impl Calls {
    fn lookup(&self, list: usize) -> Sending {
        let mut found = self.0.iter().filter(|(id, _)| *id == list);
        match (found.next(), found.next()) {
            (Some((_, sent)), None) => *sent,
            // A missing list or a repeated recording cannot be distinguished
            // by its single read-back buffer.
            _ => Sending::default(),
        }
    }
}

pub(crate) fn begin_calls() {
    if times() {
        *CALLS.lock().unwrap_or_else(|e| e.into_inner()) = Some(Calls::default());
    }
}

pub(crate) fn sending(host: &crate::host::Host, queue: usize) -> Option<Sending> {
    static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
    times().then(|| Sending {
        submission: SUBMISSIONS.fetch_add(1, Ordering::Relaxed) + 1,
        frame: PRESENTS.load(Ordering::Relaxed),
        behind: WAITS[queue].swap(0, Ordering::Relaxed),
        layer: LAYER_SITES[queue].swap(0, Ordering::Relaxed),
        clock: host.queue_timestamp(queue).unwrap_or(0),
    })
}

pub(crate) fn executed(lists: &[Option<ID3D12CommandList>], sent: Sending) {
    if let Some(calls) = CALLS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        for list in lists.iter().flatten() {
            if let Ok(graphics) = list.cast::<ID3D12GraphicsCommandList>() {
                calls.0.push((graphics.as_raw() as usize, sent));
            }
        }
    }
}

pub(crate) fn sent_at() -> Calls {
    if !times() {
        return Calls::default();
    }
    CALLS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default()
}

/// In a submission's preparing on host queue `queue`, once the lists of
/// the layer's own that run before its title list of place `run` (in the
/// order they run) are recorded: those not placed yet are placed there.
pub(crate) fn layers_before(run: usize, queue: usize) {
    if !on() {
        return;
    }
    LAYERS.with(|layers| {
        for layer in layers.borrow_mut().iter_mut().filter(|x| !x.ahead && x.at.is_none()) {
            (layer.at, layer.queue) = (Some(run), queue);
        }
    });
}

/// At the end of a submission's preparing on host queue `queue`, with
/// `runs` title lists: the lists of the layer's own it recorded, those not
/// placed yet behind every title list, in the order the queues run them
/// (the sends ahead first). For its flight, which lands them
/// ([`layers_landed`]).
pub(crate) fn layers_sent(runs: usize, queue: usize) -> Vec<Layer> {
    if !on() {
        return Vec::new();
    }
    layers_before(runs, queue);
    let mut layers = LAYERS.with(|l| std::mem::take(&mut *l.borrow_mut()));
    layers.sort_by_key(|l| (l.at.unwrap_or(0), !l.ahead));
    layers
}

/// At the end of a submission waited for at once, once it has run: the
/// lists of the layer's own it recorded are not read, as its title lists
/// are not.
pub(crate) fn layers_unread() {
    if !on() {
        return;
    }
    let _ = sent_at();
    let layers = LAYERS.with(|l| std::mem::take(&mut *l.borrow_mut()));
    return_spare(layers);
}

/// As a flight lands, before its title list of place `run` in the order
/// they ran (`usize::MAX`: behind the last): its lists of the layer's own
/// that ran before it ([`layers_sent`]), each as [`landed`] lands a list.
/// `sent`: the flight's [`sent_at`].
pub(crate) fn layers_landed(layers: &mut Vec<Layer>, run: usize, sent: &Calls, next: Option<&HostList>) {
    if layers.is_empty() {
        return;
    }
    let n = layers.iter().take_while(|l| l.at.unwrap_or(0) <= run).count();
    let done: Vec<Layer> = layers.drain(..n).collect();
    for layer in &done {
        // An in-line prelude belongs to its next title list. Uploads sent
        // ahead of a whole submission cannot be assigned to one phase.
        let phase = if times() && !layer.ahead {
            next.and_then(|list| list.zones.marks().marks.iter().find_map(|m| m.scope))
        } else {
            None
        };
        landed_on(layer.queue, &layer.zones, sent.lookup(layer.list), phase.unwrap_or("layer"));
    }
    return_spare(done);
}

/// A host queue's row in the profiler, and when the profiler was last told
/// what the queue's clock reads.
struct Row {
    row: larp_tracy::CardRow,
    synced: Mutex<std::time::Instant>,
}

/// Host queue `queue`'s row, made at its first use; the profiler is told
/// the clock's reading again every second.
fn row(queue: usize) -> Option<&'static larp_tracy::CardRow> {
    static ROWS: [OnceLock<Option<Row>>; 2] = [const { OnceLock::new() }; 2];
    let host = crate::host::host()?;
    let row = ROWS[queue]
        .get_or_init(|| {
            let made = host.queue_clock(queue).and_then(|(now, hz)| {
                let name = ["card: graphics queue", "card: compute queue"][queue];
                larp_tracy::CardRow::new(name, now as i64, (1e9 / hz.max(1) as f64) as f32)
            });
            if made.is_none() {
                tracing::warn!(queue, "card time zones: none for this queue; its clock could not be read against ours");
            }
            made.map(|row| Row { row, synced: Mutex::new(std::time::Instant::now()) })
        })
        .as_ref()?;
    let mut synced = row.synced.lock().unwrap_or_else(|e| e.into_inner());
    if synced.elapsed().as_secs() >= 1
        && let Some((now, _)) = host.queue_clock(queue)
    {
        row.row.sync(now as i64);
        *synced = std::time::Instant::now();
    }
    Some(&row.row)
}

/// After the card ran `list` on host queue `queue`, lists in the order it
/// ran them: the list's zones, to the profiler. `sent`: how the list's
/// submission was sent ([`sent_at`]).
pub(crate) fn landed(queue: usize, list: &HostList, sent: &Calls) {
    if !on() {
        return;
    }
    landed_on(queue, &list.zones, sent.lookup(list.list.as_raw() as usize), "unscoped");
}

/// Larp-perf (`crate::host::overlap`): the timestamps of `list`'s first mark and of its close,
/// the clock's ticks a second, and its marks as runs of one kind with the run's marks and
/// ticks: `d` draws, `c.<program>` a compute program's dispatches, `l.<name>` the layer's own
/// work, `o.<name>` anything else. None for a list whose run left no timestamps.
pub(crate) fn span_of(list: &HostList) -> Option<(u64, u64, u64, String)> {
    let m = list.zones.marks();
    let stamps = m.stamps.as_ref().filter(|_| m.closed == m.marks.len() + 1 && !m.marks.is_empty())?;
    // SAFETY: as in `landed_on`.
    let t = unsafe { std::slice::from_raw_parts(stamps.at, m.closed) };
    let hz = crate::host::host_if_initialized().and_then(|h| h.queue_clock(crate::queues::GRAPHICS)).map_or(0, |(_, hz)| hz);
    let kind = |name: &str| -> String {
        let short = |s: &str, n: usize| s.chars().take(n).map(|c| if c == ' ' || c == ',' || c == ':' { '_' } else { c }).collect::<String>();
        if name.starts_with("draws:") {
            "d".to_owned()
        } else if let Some(program) = name.strip_prefix("compute ") {
            format!("c.{}", short(program, 8))
        } else if let Some(rest) = name.strip_prefix("layer: ") {
            format!("l.{}", short(rest, 28))
        } else {
            format!("o.{}", short(name, 28))
        }
    };
    let mut runs: Vec<(String, u32, u64)> = Vec::new();
    for (i, mark) in m.marks.iter().enumerate() {
        let (kind, ticks) = (kind(&mark.name), t[i + 1].saturating_sub(t[i]));
        match runs.last_mut() {
            Some(last) if last.0 == kind => {
                last.1 += 1;
                last.2 += ticks;
            }
            _ => runs.push((kind, 1, ticks)),
        }
    }
    let text: Vec<String> = runs.iter().map(|(kind, marks, ticks)| format!("{kind}*{marks}:{ticks}")).collect();
    Some((t[0], t[m.closed - 1], hz, text.join(",")))
}

/// [`landed`] for a list whose marks are `zones`.
fn landed_on(queue: usize, zones: &OnList, sent: Sending, fallback: &'static str) {
    let m = zones.marks();
    let Some(stamps) = m.stamps.as_ref().filter(|_| m.closed == m.marks.len() + 1) else {
        return;
    };
    // SAFETY: the mapped buffer the list's run copied `closed` timestamps
    // into; the run is over.
    let t = unsafe { std::slice::from_raw_parts(stamps.at, m.closed + usize::from(m.probed)) };
    if times() {
        sum(queue, &m.marks, t);
        // The list's end: its close, or behind the read-back a close that
        // measured it took first, so that the time to the next list holds
        // one read-back as any list's does.
        let mut end = t[m.closed - 1];
        if m.probed {
            READ_BACKS[queue].lock().unwrap_or_else(|e| e.into_inner()).add(t[m.closed].saturating_sub(end));
            end = end.max(t[m.closed]);
        }
        SPANS[queue].lock().unwrap_or_else(|e| e.into_inner()).spans.push(Span {
            start: t[0],
            end,
            sent,
            phase: m.marks.iter().find_map(|m| m.scope).unwrap_or(fallback),
            last: m.marks[m.marks.len() - 1].name.clone(),
        });
    }
    if !larp_tracy::ON || !larp_tracy::connected() {
        return;
    }
    let Some(row) = row(queue) else {
        return;
    };
    let same = |a: Option<&str>, b: Option<&str>| a.map(str::as_ptr) == b.map(str::as_ptr);
    let mut i = 0;
    while i < m.marks.len() {
        let scope = m.marks[i].scope;
        let end = (i + 1..m.marks.len()).find(|&j| !same(m.marks[j].scope, scope)).unwrap_or(m.marks.len());
        if let Some(scope) = scope {
            row.begin(scope, t[i] as i64);
        }
        for k in i..end {
            row.begin(&m.marks[k].name, t[k] as i64);
            row.end(t[k + 1] as i64);
        }
        if scope.is_some() {
            row.end(t[end] as i64);
        }
        i = end;
    }
}

/// What the card's time by what ran holds of one kind of work on one queue
/// since the last report: its stretches, their ticks, the longest one's.
#[derive(Default, Clone, Copy)]
struct Sum {
    stretches: u64,
    ticks: u64,
    longest: u64,
}

/// [`Sum`]s by mark name, per host queue.
static SUMS: [Mutex<Option<std::collections::HashMap<String, Sum>>>; 2] = [const { Mutex::new(None) }; 2];

/// Adds a landed list's stretches to the sums of `queue`.
fn sum(queue: usize, marks: &[Mark], t: &[u64]) {
    let mut sums = SUMS[queue].lock().unwrap_or_else(|e| e.into_inner());
    let sums = sums.get_or_insert_with(Default::default);
    for (k, mark) in marks.iter().enumerate() {
        let ticks = t[k + 1].saturating_sub(t[k]);
        let s = match sums.get_mut(mark.name.as_ref()) {
            Some(s) => s,
            None => sums.entry(mark.name.as_ref().to_owned()).or_default(),
        };
        s.stretches += 1;
        s.ticks += ticks;
        s.longest = s.longest.max(ticks);
    }
}

/// The name of the time on a queue between its lists ([`between`]).
const BETWEEN: &str = "between lists";

/// A list landed on a host queue: its first and last timestamp, how it was
/// sent, and the name of its last mark.
struct Span {
    start: u64,
    end: u64,
    sent: Sending,
    phase: &'static str,
    last: Cow<'static, str>,
}

/// A host queue's lists landed since the last report, and of those before
/// the one that reached furthest: its last timestamp, its last mark and
/// its submission.
struct Spans {
    spans: Vec<Span>,
    reach: u64,
    last: Cow<'static, str>,
    submission: u64,
}

/// [`Spans`] per host queue.
static SPANS: [Mutex<Spans>; 2] =
    [const { Mutex::new(Spans { spans: Vec::new(), reach: 0, last: Cow::Borrowed(""), submission: 0 }) }; 2];

/// Disjoint parts of the uncovered interval. For a late call, only the
/// prefix before ExecuteCommandLists is CPU lateness. Its remaining tail
/// is queued time, just like the entire gap of an on-time call.
#[derive(Default)]
struct Readiness {
    inside: Sum,
    unknown: Sum,
    cpu: Sum,
    tail: Sum,
    on_time: Sum,
    // Subsets of the same three parts, with all six wait bits clear.
    free_cpu: Sum,
    free_tail: Sum,
    free_on_time: Sum,
}

#[derive(Clone, Copy)]
enum Arrival {
    SameCall,
    Unknown,
    Measured { cpu: u64, queued: u64 },
}

impl Span {
    fn arrival(&self, previous: u64, call: u64) -> Arrival {
        if self.sent.submission == 0 {
            Arrival::Unknown
        } else if self.sent.submission == call {
            Arrival::SameCall
        } else if self.sent.clock == 0 || self.sent.clock > self.start {
            Arrival::Unknown
        } else {
            // Submitted exactly at the previous end counts as on time.
            let cut = self.sent.clock.max(previous);
            Arrival::Measured { cpu: cut - previous, queued: self.start - cut }
        }
    }
}

impl Readiness {
    fn observe(&mut self, arrival: Arrival, gap: u64, behind: u8) {
        match arrival {
            Arrival::SameCall => self.inside.add(gap),
            Arrival::Unknown => self.unknown.add(gap),
            Arrival::Measured { cpu: 0, queued } => {
                self.on_time.add(queued);
                if behind == 0 {
                    self.free_on_time.add(queued);
                }
            }
            Arrival::Measured { cpu, queued } => {
                self.cpu.add(cpu);
                self.tail.add(queued);
                if behind == 0 {
                    self.free_cpu.add(cpu);
                    self.free_tail.add(queued);
                }
            }
        }
    }

    fn line(&self, hz: u64, frames: f64) -> String {
        let ms = |s: Sum| s.ticks as f64 * 1000.0 / hz as f64 / frames;
        let n = |s: Sum| s.stretches as f64 / frames;
        format!(
            "late_n={:.3} cpu_ms={:.4} late_queued_ms={:.4} on_time_n={:.3} on_time_ms={:.4} \
             no_wait_late_n={:.3} no_wait_cpu_ms={:.4} no_wait_late_queued_ms={:.4} \
             no_wait_on_time_n={:.3} no_wait_on_time_ms={:.4} same_call_ms={:.4} unknown_ms={:.4}",
            n(self.cpu), ms(self.cpu), ms(self.tail), n(self.on_time), ms(self.on_time),
            n(self.free_cpu), ms(self.free_cpu), ms(self.free_tail), n(self.free_on_time), ms(self.free_on_time),
            ms(self.inside), ms(self.unknown),
        )
    }
}

/// The time on a host queue that no landed list's timestamps cover
/// ([`between`]).
struct Gaps {
    readiness: Readiness,
    phases: std::collections::BTreeMap<&'static str, Readiness>,
    frames: std::collections::BTreeMap<u64, Readiness>,
    all: Sum,
    /// Before a submission's first list, from when it was sent; and by the
    /// waits put on the queue ahead of the submission (`WAIT_` bits).
    sent: Sum,
    sent_behind: [Sum; WAIT_SETS],
    /// Of `sent_behind`, the stretches before a submission sent less than
    /// [`SENT_LATE_MS`] before the list ahead of it ended, or after: what
    /// the queue was told to wait for may still have been running.
    sent_late: [Sum; WAIT_SETS],
    /// By the same waits: how long a submission had been sent when the
    /// list ahead of it ended, of those sent before that.
    sent_lead: [Sum; WAIT_SETS],
    /// GPU-WAITS-1: of `sent`, behind each site of the layer's own waits
    /// (a stretch behind several counts for each).
    sent_layer: [Sum; crate::layerwait::SITES],
    /// `inside` and `sent`, by the last kind of work before the stretch.
    after: std::collections::HashMap<String, Sum>,
}

impl Default for Gaps {
    fn default() -> Self {
        let none = [Sum::default(); WAIT_SETS];
        Gaps {
            readiness: Default::default(),
            phases: Default::default(),
            frames: Default::default(),
            all: Sum::default(),
            sent: Sum::default(),
            sent_behind: none,
            sent_late: none,
            sent_lead: none,
            sent_layer: [Sum::default(); crate::layerwait::SITES],
            after: Default::default(),
        }
    }
}

impl Sum {
    fn add(&mut self, ticks: u64) {
        if ticks > 0 {
            self.stretches += 1;
            self.ticks += ticks;
            self.longest = self.longest.max(ticks);
        }
    }
}

/// A submission sent less than this before the list ahead of it ended is
/// counted apart ([`Gaps`]): the copies and the other queue's work it was
/// put behind are sent just ahead of it, and take about this long or less.
const SENT_LATE_MS: u64 = 1;

/// The time on host queue `queue` since the last report that no landed
/// list's timestamps cover: each stretch from the end of one list to the
/// start of the next, in the order of their timestamps, by how the next
/// came to the queue ([`Gaps`]). The clock at a send is read on the
/// sending thread before the call that sends, so what the host's own
/// queueing of the call takes counts as time the queue had the list.
/// `late`: [`SENT_LATE_MS`] in the queue's ticks.
fn between(queue: usize, late: u64) -> Gaps {
    let mut spans = SPANS[queue].lock().unwrap_or_else(|e| e.into_inner());
    let by_frame = queue == crate::queues::GRAPHICS && larp_core::switch::on("LARP_CARD_TIMES_GAP_FRAMES");
    collect_gaps(&mut spans, late, by_frame)
}

fn collect_gaps(spans: &mut Spans, late: u64, by_frame: bool) -> Gaps {
    let mut landed = std::mem::take(&mut spans.spans);
    landed.sort_unstable_by_key(|s| s.start);
    let mut gaps = Gaps::default();
    for s in landed {
        if spans.reach != 0 && s.start > spans.reach {
            let gap = s.start - spans.reach;
            gaps.all.add(gap);
            let arrival = s.arrival(spans.reach, spans.submission);
            gaps.readiness.observe(arrival, gap, s.sent.behind);
            gaps.phases.entry(s.phase).or_default().observe(arrival, gap, s.sent.behind);
            // A present index is captured on the submitting thread. Do
            // not assign a missing call to frame 0 or the landing frame.
            if by_frame && s.sent.submission != 0 {
                gaps.frames.entry(s.sent.frame).or_default().observe(arrival, gap, s.sent.behind);
            }
            let had = match arrival {
                Arrival::SameCall => gap,
                Arrival::Unknown => 0,
                Arrival::Measured { queued, .. } => {
                    gaps.sent.add(queued);
                    let behind = usize::from(s.sent.behind) % WAIT_SETS;
                    gaps.sent_behind[behind].add(queued);
                    let lead = spans.reach.saturating_sub(s.sent.clock);
                    gaps.sent_lead[behind].add(lead);
                    if lead < late {
                        gaps.sent_late[behind].add(queued);
                    }
                    for (site, sum) in gaps.sent_layer.iter_mut().enumerate() {
                        if s.sent.layer & 1 << site != 0 {
                            sum.add(queued);
                        }
                    }
                    queued
                }
            };
            if had > 0 {
                match gaps.after.get_mut(spans.last.as_ref()) {
                    Some(sum) => sum.add(had),
                    None => gaps.after.entry(spans.last.as_ref().to_owned()).or_default().add(had),
                }
            }
        }
        if s.end >= spans.reach {
            (spans.reach, spans.last, spans.submission) = (s.end, s.last, s.sent.submission);
        }
    }
    gaps
}

/// With `LARP_CARD_TIMES`, behind the frame line: the card's time since
/// the last report by what ran, over the frames presented since. Per queue the sum of all
/// stretches a frame and the marks full lists did not take; then the
/// heaviest forty kinds of both queues with their milliseconds a frame,
/// stretches a frame and longest stretch, the time between lists
/// ([`between`]) among them but not in the queue's sum (all of it, its
/// parts, what the lists' read-backs took by those measured, and on the
/// graphics queue the three heaviest kinds of work that the time a list
/// was the queue's and not begun followed); then the draws
/// summed over all pipelines by the program of their last stage, the
/// heaviest thirty.
pub(crate) fn report() {
    if !times() {
        // `LARP_AMORTIZE`'s counters, without the card's time (off: nothing).
        crate::amortize::report(None);
        return;
    }
    let mut amortized = crate::amortize::card_ms();
    let frames = FRAMES.swap(0, Ordering::Relaxed).max(1) as f64;
    let mut all: Vec<(f64, f64, f64, String)> = Vec::new();
    let mut queues = [(0.0, 0); 2];
    // The draws again by the program of their last stage: one pixel
    // program is in many pipelines, each too light for the forty.
    let mut last_stage: std::collections::HashMap<String, f64> = Default::default();
    // Per queue, by the waits put on it: how its submissions stood.
    let mut stood: Vec<String> = Vec::new();
    for queue in 0..2 {
        let hz = crate::host::host_if_initialized()
            .and_then(|h| h.queue_clock(queue))
            .map(|(_, hz)| hz)
            .filter(|&hz| hz != 0);
        let gaps = between(queue, hz.map_or(0, |hz| hz * SENT_LATE_MS / 1000));
        let Some(sums) = SUMS[queue].lock().unwrap_or_else(|e| e.into_inner()).take() else {
            continue;
        };
        let Some(hz) = hz else {
            continue;
        };
        let ms = |ticks: u64| ticks as f64 * 1e3 / hz as f64;
        queues[queue] = (sums.values().map(|s| ms(s.ticks)).sum::<f64>() / frames, sums.len());
        let tag = ["", " (compute queue)"][queue];
        let q = ["graphics", "compute"][queue];
        tracing::info!("card readiness {q} per frame over {frames:.0} frames: {}", gaps.readiness.line(hz, frames));
        for (phase, row) in &gaps.phases {
            tracing::info!("card readiness {q} per frame incoming [{phase}]: {}", row.line(hz, frames));
        }
        // Split windows can contain different calls from the same frame.
        // Sum rows by submit_frame when combining adjacent reports.
        for (frame, row) in &gaps.frames {
            tracing::info!("card readiness {q} submit_frame={frame} {}", row.line(hz, 1.0));
        }
        for (name, s) in &sums {
            // The whole group's card time (`LARP_AMORTIZE`), before the cut to the heaviest kinds.
            if let Some(group) = amortized.as_mut() {
                group.add(name, ms(s.ticks) / frames);
            }
            if let Some(programs) = name.strip_prefix(DRAWS) {
                let last = programs.rsplit(" + ").next().unwrap_or(programs);
                *last_stage.entry(last.to_owned()).or_default() += ms(s.ticks) / frames;
            }
        }
        all.extend(
            sums.into_iter()
                .map(|(name, s)| (ms(s.ticks) / frames, s.stretches as f64 / frames, ms(s.longest), format!("{name}{tag}"))),
        );
        let mut gap = |s: Sum, name: String| {
            if s.stretches > 0 {
                all.push((ms(s.ticks) / frames, s.stretches as f64 / frames, ms(s.longest), name));
            }
        };
        gap(gaps.all, format!("{BETWEEN}{tag}"));
        gap(gaps.readiness.inside, format!("{BETWEEN}: lists of one submission{tag}"));
        gap(gaps.readiness.cpu, format!("{BETWEEN}: a submission not yet sent{tag}"));
        gap(gaps.sent, format!("{BETWEEN}: a submission sent and not begun{tag}"));
        for (behind, s) in gaps.sent_behind.into_iter().enumerate() {
            if s.stretches > 0 {
                let (late, lead) = (gaps.sent_late[behind], gaps.sent_lead[behind]);
                stood.push(format!(
                    "{}{tag} {:.3} ms in {:.1} stretches, of them {:.3} ms in {:.1} before a submission sent under \
                     {SENT_LATE_MS} ms before the list ahead of it ended or after; {:.1} were sent before that, by {:.2} \
                     ms on average and {:.2} at most",
                    behind_name(behind as u8),
                    ms(s.ticks) / frames,
                    s.stretches as f64 / frames,
                    ms(late.ticks) / frames,
                    late.stretches as f64 / frames,
                    lead.stretches as f64 / frames,
                    ms(lead.ticks) / lead.stretches.max(1) as f64,
                    ms(lead.longest),
                ));
            }
            gap(s, format!("{BETWEEN}: a submission sent and not begun, {}{tag}", behind_name(behind as u8)));
        }
        gap(gaps.readiness.unknown, format!("{BETWEEN}: when a submission was sent not read{tag}"));
        // GPU-WAITS-1: the layer's own waits by site, for its census line.
        crate::layerwait::stood(
            queue,
            gaps.sent_layer.map(|s| (ms(s.ticks) / frames, s.stretches as f64 / frames)),
        );
        // What the read-backs of all the lists took, by those measured.
        let mut read = std::mem::take(&mut *READ_BACKS[queue].lock().unwrap_or_else(|e| e.into_inner()));
        (read.ticks, read.stretches) = (read.ticks * PROBE_EVERY, read.stretches * PROBE_EVERY);
        gap(read, format!("{BETWEEN}: the lists' read-backs of their timestamps, by one in {PROBE_EVERY} measured{tag}"));
        // CARD-SEAMS: the graphics queue's figures for `crate::seams`'s line.
        if queue == crate::queues::GRAPHICS {
            crate::seams::between(
                ms(gaps.all.ticks) / frames,
                ms(gaps.sent.ticks) / frames,
                ms(gaps.readiness.inside.ticks) / frames,
                ms(read.ticks) / frames,
                gaps.all.stretches as f64 / frames,
            );
        }
        if queue == crate::queues::GRAPHICS {
            let mut after: Vec<(String, Sum)> = gaps.after.into_iter().collect();
            after.sort_by_key(|(_, s)| std::cmp::Reverse(s.ticks));
            for (name, s) in after.into_iter().take(3) {
                gap(s, format!("{BETWEEN}: a list the queue had and not begun, after {name}"));
            }
        }
    }
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    // (`LARP_TWIN_SKIP`: its proof line names the twins' copies' ms on the graphics queue)
    crate::twinskip::card_report(all.iter().map(|(ms, _, _, name)| (*ms, name.as_str())));
    let heaviest = heaviest_kinds(&all, kinds_printed());
    let classes = classes_on().then(|| classes_line(&all));
    let mut last_stage: Vec<(String, f64)> = last_stage.into_iter().collect();
    last_stage.sort_by(|a, b| b.1.total_cmp(&a.1));
    let draws: Vec<String> = last_stage.iter().take(draws_printed()).map(|(name, ms)| format!("{name} {ms:.3}")).collect();
    tracing::info!(
        "the card's time by what ran (LARP_CARD_TIMES), per frame over {frames:.0} frames: graphics queue {:.2} ms in {} kinds, compute \
         queue {:.2} ms in {} kinds, {:.1} marks not taken (list full), {} spare layers dropped by the retention cap since the last report; the heaviest as ms a frame (stretches a \
         frame, the longest stretch in ms): {}; the draws of all pipelines by their last stage's program (the pixel \
         program where there is one), the heaviest thirty of {} as ms a frame: {}",
        queues[0].0,
        queues[0].1,
        queues[1].0,
        queues[1].1,
        FULL.swap(0, Ordering::Relaxed) as f64 / frames,
        SPARE_DROPPED.swap(0, Ordering::Relaxed),
        heaviest.join("; "),
        last_stage.len(),
        draws.join("; ")
    );
    if let Some(classes) = classes {
        tracing::info!("the card's time by class (LARP_CARD_TIMES_CLASSES), per frame over {frames:.0} frames: {classes}");
    }
    crate::amortize::report(amortized.as_ref());
    crate::framewaits::report(frames);
    crate::tablefill::report(frames);
    crate::descriptor::stage::ways::report(frames);
    if !stood.is_empty() {
        tracing::info!(
            "the time submissions stood sent and not begun (LARP_CARD_TIMES), per frame over {frames:.0} frames, by the \
             waits put on their queue ahead of them: {}",
            stood.join("; ")
        );
    }
}

/// `LARP_CARD_TIMES_CLASSES` (off unless on in the switch words; with `LARP_CARD_TIMES` only):
/// one line behind the report with every kind's time summed by class, not by name, so a run
/// without `LARP_CARD_TIMES_ALL` (a line of about 115 KB every five seconds) still tells where the
/// long tail of some 1,500 kinds goes. A class is the queue, what ran ([`class_of`]: draws by
/// their stages, dispatches, the prepass forms, the layer's own work, the list starts) and how
/// long its stretches are on average (under 5 us, under 20, under 100, longer): the short ones
/// are the cost of the call and what stands around it (barriers, a change of pipeline, the
/// timestamps themselves), the long ones the programs. The time between lists is in the report
/// already and is left out here. Nothing is recorded for it: it reads the report's own sums.
fn classes_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = times() && larp_core::switch::on("LARP_CARD_TIMES_CLASSES");
        if on {
            tracing::info!(
                "LARP_CARD_TIMES_CLASSES: the card report is followed by the kinds' time summed by queue, by what ran and \
                 by the average length of their stretches"
            );
        }
        on
    })
}

/// What a kind's name in the sums ran, as a class ([`classes_on`]); `None` for the time between
/// lists, which the report gives apart.
fn class_of(name: &str) -> Option<&'static str> {
    let name = name.strip_suffix(" (compute queue)").unwrap_or(name);
    if name.starts_with(BETWEEN) {
        return None;
    }
    if name == START {
        return Some("list starts");
    }
    if name == AFTER_UPSCALER {
        return Some("behind the upscaler");
    }
    if name.starts_with("layer: ") {
        return Some(if name == crate::dlss::CARD_UPSCALING { "upscaler" } else { "layer's own" });
    }
    if let Some(programs) = name.strip_prefix(DRAWS) {
        let prepass = programs.contains("-prepass");
        let mesh = programs.contains("mesh ");
        let pixel = programs.contains("pixel ");
        return Some(match (prepass, mesh, pixel) {
            (true, _, _) => "draws, prepass",
            (false, true, true) => "draws, mesh + pixel",
            (false, true, false) => "draws, mesh, no pixel",
            (false, false, true) => "draws, vertex + pixel",
            (false, false, false) => "draws, vertex, no pixel",
        });
    }
    if name.starts_with("compute ") || name.contains("[compute ") || name == "dispatches" {
        return Some(if name.contains("-prepass") { "dispatches, prepass" } else { "dispatches" });
    }
    if name == "draws" {
        return Some("draws, vertex, no pixel");
    }
    Some("other")
}

/// The length classes of [`classes_line`], by a stretch's average in microseconds.
const CLASS_LENGTHS: [(f64, &str); 4] = [(5.0, "<5us"), (20.0, "<20us"), (100.0, "<100us"), (f64::INFINITY, ">=100us")];

/// [`classes_on`]'s line from the report's kinds (milliseconds a frame, stretches a frame,
/// longest, name): per queue its sum, then each class's milliseconds and stretches a frame and
/// the kinds in it, heaviest first, each split by [`CLASS_LENGTHS`].
fn classes_line(all: &[(f64, f64, f64, String)]) -> String {
    #[derive(Default)]
    struct Class {
        ms: f64,
        stretches: f64,
        kinds: usize,
        by_length: [(f64, f64, usize); CLASS_LENGTHS.len()],
    }
    let mut queues: [std::collections::BTreeMap<&'static str, Class>; 2] = Default::default();
    for (ms, stretches, _, name) in all {
        let Some(class) = class_of(name) else {
            continue;
        };
        let queue = usize::from(name.ends_with(" (compute queue)"));
        let c = queues[queue].entry(class).or_default();
        c.ms += ms;
        c.stretches += stretches;
        c.kinds += 1;
        let us = if *stretches > 0.0 { ms * 1e3 / stretches } else { f64::INFINITY };
        let at = CLASS_LENGTHS.iter().position(|(below, _)| us < *below).unwrap_or(CLASS_LENGTHS.len() - 1);
        let b = &mut c.by_length[at];
        (b.0, b.1, b.2) = (b.0 + ms, b.1 + stretches, b.2 + 1);
    }
    let mut out = Vec::new();
    for (queue, classes) in queues.iter().enumerate() {
        let mut classes: Vec<(&&str, &Class)> = classes.iter().collect();
        classes.sort_by(|a, b| b.1.ms.total_cmp(&a.1.ms));
        let sum: f64 = classes.iter().map(|(_, c)| c.ms).sum();
        let rows: Vec<String> = classes
            .iter()
            .map(|(name, c)| {
                let parts: Vec<String> = c
                    .by_length
                    .iter()
                    .zip(CLASS_LENGTHS)
                    .filter(|((_, _, kinds), _)| *kinds > 0)
                    .map(|((ms, stretches, kinds), (_, label))| format!("{label} {ms:.3} ms in {stretches:.1} of {kinds}"))
                    .collect();
                format!("{name} {:.3} ms ({:.1} stretches, {} kinds: {})", c.ms, c.stretches, c.kinds, parts.join(", "))
            })
            .collect();
        out.push(format!("{} {sum:.2} ms: {}", ["graphics queue", "compute queue"][queue], rows.join("; ")));
    }
    out.join(" | ")
}

/// How many kinds the report prints: the heaviest forty, as it always did,
/// unless `LARP_CARD_TIMES_ALL` is set (every kind) or `LARP_CARD_TIMES_TOP`
/// names a number (all wins when both are set). The sums themselves are the
/// same either way: this only decides how much of them is printed.
pub(crate) fn kinds_printed() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let all = std::env::var("LARP_CARD_TIMES_ALL").ok();
        let top = std::env::var("LARP_CARD_TIMES_TOP").ok();
        let (n, warning) = parse_kinds_printed(all.as_deref(), top.as_deref());
        if let Some(warning) = warning {
            tracing::warn!("{warning}");
        }
        if n != DEFAULT_KINDS {
            tracing::info!(kinds = ?n, "LARP_CARD_TIMES_ALL / LARP_CARD_TIMES_TOP: the card report prints {} kinds", if n == usize::MAX { "every".to_owned() } else { n.to_string() });
        }
        n
    })
}

/// The report's default: the heaviest forty kinds.
const DEFAULT_KINDS: usize = 40;

/// [`kinds_printed`] from the two variables' values, and a warning for a
/// `LARP_CARD_TIMES_TOP` that is not a whole number above 0.
fn parse_kinds_printed(all: Option<&str>, top: Option<&str>) -> (usize, Option<String>) {
    if all.is_some_and(|v| !v.trim().is_empty() && v.trim() != "0") {
        return (usize::MAX, None);
    }
    match top.map(str::trim).filter(|v| !v.is_empty()) {
        None => (DEFAULT_KINDS, None),
        Some(v) => match v.parse::<usize>() {
            Ok(n) if n > 0 => (n, None),
            _ => (DEFAULT_KINDS, Some(format!("LARP_CARD_TIMES_TOP: expects a whole number above 0, not {v:?}; the heaviest {DEFAULT_KINDS} are printed"))),
        },
    }
}

/// The draws-by-last-stage list: the heaviest thirty, every one with
/// `LARP_CARD_TIMES_ALL`.
fn draws_printed() -> usize {
    if kinds_printed() == usize::MAX { usize::MAX } else { 30 }
}

/// The `n` heaviest kinds as the report prints them (`all` sorted heaviest
/// first: milliseconds a frame, stretches a frame, longest stretch, name).
fn heaviest_kinds(all: &[(f64, f64, f64, String)], n: usize) -> Vec<String> {
    all.iter().take(n).map(|(ms, n, longest, name)| format!("{name} {ms:.3} ({n:.1}, {longest:.3})")).collect()
}

/// What the name of a graphics pipeline's work starts with ([`pipeline`];
/// [`report`] finds the draws by it).
const DRAWS: &str = "draws: ";

/// What a pipeline's work goes under: its programs, each by [`program`]
/// and joined by " + ". Made once per pipeline and kept.
pub(crate) fn pipeline(p: &crate::pipeline::host::HostPipeline) -> Cow<'static, str> {
    Cow::Borrowed(p.card_name.get_or_init(|| {
        let programs: Vec<Cow<'static, str>> = p.stages.iter().map(|s| program(s.shader.stage, &s.shader.hash)).collect();
        let text = match (p.compute, programs.is_empty()) {
            (true, true) => "dispatches".to_owned(),
            (true, false) => programs.join(" + "),
            (false, true) => "draws".to_owned(),
            (false, false) => format!("{DRAWS}{}", programs.join(" + ")),
        };
        Box::leak(text.into_boxed_str())
    }))
}

/// A program's name in a mark: the name the names file gives its hash
/// (`LARP_SHADER_NAMES`: a file of lines `hash<TAB>name`, read once),
/// else its stage and hash. With the sums on, the stage and hash follow a
/// name: the sums are read to find a program by.
pub(crate) fn program(stage: &str, hash: &str) -> Cow<'static, str> {
    static NAMES: OnceLock<std::collections::HashMap<String, String>> = OnceLock::new();
    let names = NAMES.get_or_init(|| {
        let text = std::env::var_os("LARP_SHADER_NAMES").and_then(|path| std::fs::read_to_string(path).ok());
        text.iter()
            .flat_map(|t| t.lines())
            .filter_map(|line| {
                let mut columns = line.split('\t');
                let (hash, name) = (columns.next()?, columns.next()?);
                (!name.is_empty()).then(|| (hash.to_owned(), name.to_owned()))
            })
            .collect()
    });
    match names.get(hash) {
        Some(name) if times() => Cow::Owned(format!("{name} [{stage} {hash}]")),
        Some(name) => Cow::Owned(name.clone()),
        None => Cow::Owned(format!("{stage} {hash}")),
    }
}

#[cfg(test)]
mod census_tests {
    use super::*;

    #[test]
    fn readiness_uses_the_actual_call_for_joins_cuts_and_reused_lists() {
        let first = Sending { submission: 1, clock: 10, ..Default::default() };
        let later = Sending { submission: 2, clock: 50, ..Default::default() };
        let mut calls = Calls(vec![(11, first), (12, first), (13, later)]);
        assert_eq!(calls.lookup(11).submission, calls.lookup(12).submission);
        assert_eq!(calls.lookup(13).clock, 50);
        assert_eq!(calls.lookup(14).clock, 0);
        calls.0.push((11, later));
        assert_eq!(calls.lookup(11).clock, 0);
        let another = Calls(vec![(11, later)]);
        assert_eq!(another.lookup(11).clock, 50);
    }

    #[test]
    fn readiness_excludes_every_wait_mask_from_both_no_wait_buckets() {
        for mask in 0..WAIT_SETS {
            let mut r = Readiness::default();
            r.observe(Arrival::Measured { cpu: 2, queued: 3 }, 5, mask as u8);
            r.observe(Arrival::Measured { cpu: 0, queued: 7 }, 7, mask as u8);
            let free = (r.free_cpu.ticks, r.free_tail.ticks, r.free_on_time.ticks);
            assert_eq!(free, if mask == 0 { (2, 3, 7) } else { (0, 0, 0) });
            assert_eq!((r.cpu.ticks, r.tail.ticks, r.on_time.ticks), (2, 3, 7));
        }
    }

    #[test]
    fn readiness_splits_cpu_and_queued_time_by_incoming_phase_and_frame() {
        let span = |start, submission, clock, behind, frame, phase| Span {
            start,
            end: start + 10,
            sent: Sending { submission, clock, behind, frame, layer: 0 },
            phase,
            last: Cow::Borrowed("test"),
        };
        let mut spans = Spans {
            reach: 100,
            last: Cow::Borrowed("previous window"),
            submission: 1,
            spans: vec![
                span(150, 3, 130, 0, 7, "phase 30"), // exactly on time
                span(120, 2, 112, 0, 7, "phase 64"), // 12 CPU + 8 queued
                span(170, 3, 130, 0, 7, "phase 30"), // same actual call
                span(210, 4, 201, WAIT_LAYER | WAIT_SHARED, 8, "phase 64"),
                span(230, 5, 1, WAIT_SETUP, 8, "phase 78"),
                span(250, 6, 251, 0, 8, "unscoped"), // impossible calibration
                span(270, 0, 0, 0, 0, "owner"), // no stamp
            ],
        };
        let gaps = collect_gaps(&mut spans, 1000, true);
        let r = &gaps.readiness;
        assert_eq!((r.cpu.ticks, r.tail.ticks, r.on_time.ticks), (33, 17, 30));
        assert_eq!((r.free_cpu.ticks, r.free_tail.ticks, r.free_on_time.ticks), (12, 8, 20));
        assert_eq!((r.inside.ticks, r.unknown.ticks), (10, 20));
        assert_eq!(r.cpu.ticks + r.tail.ticks + r.on_time.ticks + r.inside.ticks + r.unknown.ticks, gaps.all.ticks);
        assert_eq!(gaps.sent_behind[0].ticks, r.free_tail.ticks + r.free_on_time.ticks);
        assert_eq!(gaps.sent_behind[usize::from(WAIT_LAYER | WAIT_SHARED)].ticks, 9);
        assert_eq!(gaps.phases["phase 64"].cpu.stretches, 2);
        assert_eq!(gaps.phases["phase 30"].on_time.ticks, 20);
        assert_eq!(gaps.frames[&7].cpu.ticks, 12);
        assert_eq!(gaps.frames[&8].cpu.ticks, 21);
        assert!(!gaps.frames.contains_key(&0));
        assert!(r.line(1000, 2.0).contains("cpu_ms=16.5000"));
        spans.spans.push(span(290, 7, 290, 0, 9, "phase 78"));
        let next = collect_gaps(&mut spans, 1000, false);
        assert_eq!(next.readiness.cpu.ticks, 10);
        assert!(next.frames.is_empty());
    }

    /// `LARP_CARD_TIMES_CLASSES`: each kind's name goes to its class, the time between lists to
    /// none; must fail: a planted rule that puts depth-only mesh draws with the pixel ones.
    #[test]
    fn card_classes_sort_each_kind_by_what_ran_and_its_stretch_length() {
        assert_eq!(class_of("draws: mesh 674e860f9713b8ce + pixel 3b8e20bfbc47af72"), Some("draws, mesh + pixel"));
        assert_eq!(class_of("draws: mesh 9b330a4c15bc3e97"), Some("draws, mesh, no pixel"));
        assert_eq!(class_of("draws: vertex 7affbd5bbaa830f3 + pixel 6318f669e4f17d65"), Some("draws, vertex + pixel"));
        assert_eq!(class_of("draws: mesh df4b2c7798c14c90-prepass-ms + pixel d9fcb8a4425fc59b"), Some("draws, prepass"));
        assert_eq!(class_of("compute 2dc364df5d3278b8"), Some("dispatches"));
        assert_eq!(class_of("compute 91b10a73e48b2192 (compute queue)"), Some("dispatches"));
        assert_eq!(class_of("compute df4b2c7798c14c90-prepass-cs"), Some("dispatches, prepass"));
        assert_eq!(class_of("layer: DLSS upscaling"), Some("upscaler"));
        assert_eq!(class_of("layer: depth textures and their twins"), Some("layer's own"));
        assert_eq!(class_of(START), Some("list starts"));
        assert_eq!(class_of("between lists: lists of one submission"), None);
        assert_eq!(class_of("between lists (compute queue)"), None);
        let all = vec![
            (1.0, 1000.0, 0.01, "draws: mesh a + pixel b".to_owned()),
            (2.0, 10.0, 0.3, "draws: mesh c + pixel d".to_owned()),
            (0.5, 100.0, 0.01, "draws: mesh e".to_owned()),
            (0.3, 1.0, 0.3, "compute f (compute queue)".to_owned()),
            (9.0, 9.0, 9.0, "between lists".to_owned()),
        ];
        let line = classes_line(&all);
        assert!(line.starts_with("graphics queue 3.50 ms: draws, mesh + pixel 3.000 ms (1010.0 stretches, 2 kinds: <5us 1.000 ms in 1000.0 of 1, >=100us 2.000 ms in 10.0 of 1)"), "{line}");
        assert!(line.contains("draws, mesh, no pixel 0.500 ms (100.0 stretches, 1 kinds: <20us 0.500 ms in 100.0 of 1)"), "{line}");
        assert!(line.ends_with("compute queue 0.30 ms: dispatches 0.300 ms (1.0 stretches, 1 kinds: >=100us 0.300 ms in 1.0 of 1)"), "{line}");
        let planted = |name: &str| class_of(name).map(|c| c.replace(", no pixel", " + pixel"));
        assert_ne!(planted("draws: mesh 9b330a4c15bc3e97").as_deref(), class_of("draws: mesh 9b330a4c15bc3e97"), "the planted rule was not caught");
    }

    fn kinds(count: usize) -> Vec<(f64, f64, f64, String)> {
        (0..count).map(|i| (100.0 - i as f64 * 0.01, 1.5, 0.25, format!("kind {i}"))).collect()
    }

    /// The report line the code printed before `LARP_CARD_TIMES_ALL`.
    fn forty_as_it_was(all: &[(f64, f64, f64, String)]) -> Vec<String> {
        all.iter().take(40).map(|(ms, n, longest, name)| format!("{name} {ms:.3} ({n:.1}, {longest:.3})")).collect()
    }

    #[test]
    fn default_output_is_the_heaviest_forty_as_before() {
        let all = kinds(1555);
        let (n, warning) = parse_kinds_printed(None, None);
        assert_eq!((n, warning), (40, None));
        assert_eq!(heaviest_kinds(&all, n), forty_as_it_was(&all));
        assert_eq!(heaviest_kinds(&all, n).len(), 40);
        // the same with the variables present and off
        for (a, t) in [(Some(""), None), (Some("0"), None), (None, Some("")), (Some("0"), Some(" "))] {
            assert_eq!(parse_kinds_printed(a, t), (40, None), "{a:?} {t:?}");
        }
        // fewer kinds than forty: all of them, as before
        let few = kinds(7);
        assert_eq!(heaviest_kinds(&few, 40), forty_as_it_was(&few));
    }

    #[test]
    fn all_prints_every_kind_and_top_prints_n() {
        let all = kinds(1555);
        let (n, _) = parse_kinds_printed(Some("1"), None);
        assert_eq!(heaviest_kinds(&all, n).len(), 1555);
        assert_eq!(heaviest_kinds(&all, n)[..40], forty_as_it_was(&all)[..], "the heaviest forty come first and read the same");
        let (n, _) = parse_kinds_printed(None, Some("200"));
        assert_eq!(heaviest_kinds(&all, n).len(), 200);
        // all wins over top
        assert_eq!(parse_kinds_printed(Some("1"), Some("5")).0, usize::MAX);
        // a bad top is refused with a warning and leaves the default
        for bad in ["0", "-3", "many", "1.5"] {
            let (n, warning) = parse_kinds_printed(None, Some(bad));
            assert_eq!(n, 40, "{bad}");
            assert!(warning.is_some(), "{bad}");
        }
        // must fail: a default that prints everything is not "unchanged"
        let planted = parse_kinds_printed(Some("1"), None).0;
        assert_ne!(heaviest_kinds(&all, planted), forty_as_it_was(&all), "the planted default was not caught");
    }
}

#[cfg(test)]
mod name_tests {
    use super::{AFTER_UPSCALER, START};
    use crate::ffx::Library;

    /// The card's time is summed by a mark's name: two kinds of work under
    /// one name are one row, and a name changed changes the rows a report
    /// is read by.
    #[test]
    fn the_upscalers_and_the_work_around_them_have_card_names_of_their_own() {
        let names = [
            START,
            crate::dlss::CARD_UPSCALING,
            crate::fsr::card_name(Library::Amd),
            crate::fsr::card_name(Library::Ditto),
            crate::dlssfg::CARD_INPUTS,
            AFTER_UPSCALER,
            crate::hudless::CARD_COPY,
        ];
        let wanted = [
            "list start, before a draw or dispatch",
            "layer: DLSS upscaling",
            "layer: FSR upscaling",
            "layer: DittoSR upscaling",
            "layer: frame generation's copies of depth and motion vectors",
            "the title's work behind its upscaler dispatch",
            "layer: frame generation's copy of the colour without the interface",
        ];
        assert_eq!(names, wanted);
    }
}

#[cfg(test)]
mod owner_landed_tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_COMMON, ID3D12CommandAllocator, ID3D12Fence,
    };

    const NOTHING: &str = "test: nothing recorded";
    const FIRST: &str = "test: the first copies";
    const SECOND: &str = "test: the second copies";
    const REFUSED: &str = "test: a mark past the list's two";
    const UNSENT: &str = "test: a list not sent";
    const UNLANDED: &str = "test: a run not landed";

    /// The bytes of each buffer the copies read and write.
    const BYTES: u64 = 256 << 20;

    /// A buffer of [`BYTES`] on the card.
    fn buffer(host: &crate::host::Host) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: BYTES,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        let state = D3D12_RESOURCE_STATE_COMMON;
        // SAFETY: plain object creation.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut made,
            )
        }
        .expect("a buffer on the card");
        made.expect("a buffer on the card")
    }

    /// The sum under `name` on the graphics queue, if a list landed one.
    fn summed(name: &str) -> Option<Sum> {
        let sums = SUMS[crate::queues::GRAPHICS].lock().unwrap();
        sums.as_ref().and_then(|sums| sums.get(name).copied())
    }

    /// With a D3D12 device and the sums on (the switch is read once, so it
    /// is set for the whole process):
    /// `LARP_CARD_TIMES=1 <larp-gpu test binary> --ignored owner_landed`.
    /// Without the switch nothing is taken and there is nothing to check.
    #[test]
    #[ignore = "requires a D3D12 device and LARP_CARD_TIMES=1"]
    fn a_list_its_owner_lands_is_summed_stretch_by_stretch_under_its_names() {
        if !times() {
            eprintln!("skipped: LARP_CARD_TIMES is not set, so no list takes timestamps");
            return;
        }
        let host = crate::host::host().expect("a D3D12 device");
        // SAFETY: plain object creation.
        let (allocator, list, fence) = unsafe {
            let allocator: ID3D12CommandAllocator = host
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = host
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .unwrap();
            crate::cpuhelp::seal_list(&list);
            list.Close().unwrap();
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            (allocator, list, fence)
        };
        let (from, to) = (buffer(host), buffer(host));
        let copies = || {
            for _ in 0..4 {
                // SAFETY: an open list and two live buffers of this size.
                unsafe { list.CopyBufferRegion(&to, 0, &from, 0, BYTES) };
            }
        };
        let open = || {
            // SAFETY: the list's last run is over, or it never ran.
            unsafe {
                allocator.Reset().unwrap();
                list.Reset(&allocator, None).unwrap();
            }
        };
        let run = |value: u64| {
            // SAFETY: an open list, closed before it runs; our fence.
            unsafe { list.Close().unwrap() };
            host.run_own(&list, &fence, value).unwrap();
            let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
            // SAFETY: our fence.
            while unsafe { fence.GetCompletedValue() } < value {
                assert!(std::time::Instant::now() < until, "the list did not run");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        let mut marks = OwnerLanded::default();

        // Work behind the second mark only; a third mark is not taken but
        // counted (other tests' lists may count theirs meanwhile).
        open();
        marks.begin(&list, NOTHING);
        marks.mark(&list, FIRST);
        copies();
        let full = FULL.load(Ordering::Relaxed);
        marks.mark(&list, REFUSED);
        assert!(FULL.load(Ordering::Relaxed) > full);
        marks.close(host, &list);
        run(1);
        marks.landed();

        // A run that is not landed: the list's next run drops its marks.
        open();
        marks.begin(&list, UNLANDED);
        marks.close(host, &list);
        run(2);

        // Work behind the first mark; the same name again is no mark; a
        // second landing of one run adds nothing.
        open();
        marks.begin(&list, SECOND);
        copies();
        marks.mark(&list, SECOND);
        marks.close(host, &list);
        run(3);
        marks.landed();
        marks.landed();

        // A list closed and not sent lands nothing.
        open();
        marks.begin(&list, UNSENT);
        marks.close(host, &list);
        // SAFETY: an open list.
        unsafe { list.Close().unwrap() };
        marks.not_sent();
        marks.landed();

        let (first, second) = (summed(FIRST).expect(FIRST), summed(SECOND).expect(SECOND));
        let nothing = summed(NOTHING).expect(NOTHING);
        eprintln!(
            "ticks: {NOTHING} {}, {FIRST} {}, {SECOND} {}",
            nothing.ticks, first.ticks, second.ticks
        );
        assert_eq!(
            (first.stretches, second.stretches, nothing.stretches),
            (1, 1, 1)
        );
        assert!(first.ticks > 0 && second.ticks > 0);
        // The control: a stretch holds the work behind its own mark only.
        assert!(nothing.ticks < first.ticks / 100);
        for name in [REFUSED, UNSENT, UNLANDED] {
            assert!(summed(name).is_none(), "{name}");
        }
    }
}

#[cfg(test)]
mod spare_cache_tests {
    use super::*;

    fn test_layer_with_marks_capacity(cap: usize) -> Layer {
        let zones = OnList::default();
        zones.marks().marks.reserve_exact(cap);
        Layer {
            list: 0,
            zones,
            queue: 0,
            ahead: false,
            at: None,
        }
    }

    #[test]
    fn return_spare_caps_retained_layers_at_max() {
        let mut spare = SpareLayers::new();
        let incoming = (0..MAX_SPARE_LAYERS + 12)
            .map(|_| test_layer_with_marks_capacity(0))
            .collect();
        let excess = spare.extend(incoming);
        assert_eq!(spare.layers.len(), MAX_SPARE_LAYERS);
        assert_eq!(excess.len(), 12);
        let more_excess = spare.extend(vec![
            test_layer_with_marks_capacity(0),
            test_layer_with_marks_capacity(0),
        ]);
        assert_eq!(spare.layers.len(), MAX_SPARE_LAYERS);
        assert_eq!(more_excess.len(), 2);
        while spare.pop().is_some() {}
        assert_eq!(spare.bytes, 0);
    }

    #[test]
    fn return_spare_bounds_retained_bytes_under_high_water_frame() {
        let mut spare = SpareLayers::new();
        let mark_size = std::mem::size_of::<Mark>();
        let marks_per_layer = (1024 * 1024) / mark_size;
        let high_water: Vec<Layer> = (0..24)
            .map(|_| test_layer_with_marks_capacity(marks_per_layer))
            .collect();

        let excess = spare.extend(high_water);
        assert!(!excess.is_empty());
        assert!(spare.layers.len() < MAX_SPARE_LAYERS);
        assert!(spare.bytes <= MAX_SPARE_BYTES);

        let actual_marks_bytes: usize = spare
            .layers
            .iter()
            .map(|l| l.zones.marks().marks.capacity() * mark_size)
            .sum();
        assert!(actual_marks_bytes <= MAX_SPARE_BYTES);
        assert_eq!(
            spare.bytes,
            spare.layers.iter().map(layer_retained_bytes).sum::<usize>()
        );

        let oversized = test_layer_with_marks_capacity((MAX_SPARE_BYTES / mark_size) + 1024);
        let small = test_layer_with_marks_capacity(4);
        let mixed_excess = spare.extend(vec![oversized, small]);
        assert_eq!(mixed_excess.len(), 1);
        assert!(spare.bytes <= MAX_SPARE_BYTES);

        while spare.pop().is_some() {}
        assert!(spare.layers.is_empty());
        assert_eq!(spare.bytes, 0);
    }
}

#[cfg(test)]
mod event_tests {
    use super::{event_ends_at_close, event_ends_before};

    /// `LARP_CARD_TIMES_EVENTS`: whatever number of marks a list takes, every host event a mark
    /// opens is closed once, by the next mark or by the close; a list without marks has none.
    #[test]
    fn card_events_open_and_close_in_pairs() {
        for marks in 0..6usize {
            let (mut open, mut ends) = (0usize, 0usize);
            for taken in 0..marks {
                if event_ends_before(taken) {
                    assert_eq!(open, 1, "a mark closes only an open event");
                    open -= 1;
                    ends += 1;
                }
                open += 1;
                assert_eq!(open, 1, "never two of a list's mark events open");
            }
            if event_ends_at_close(marks) {
                open -= 1;
                ends += 1;
            }
            assert_eq!((open, ends), (0, marks));
        }
    }
}
