//! The host's two queues. The title has one graphics queue and four
//! compute queues, ordered against each other only by its own fences (its
//! value waits and bottom-of-pipe writes, and its queue fences). Its
//! graphics queue's submissions run on host queue [`GRAPHICS`], those of
//! its compute queues on [`COMPUTE`], one host queue for the four, in the
//! order they are submitted.
//!
//! The copies into buffers in the card's memory that a title event says
//! are final and that no list still to run depends on as they were (the
//! fed graphics heap, buffer objects, taken buffers, the pieces' bytes)
//! go to the copy queue (`crate::host::Host::copy_send`, `pieces_send`);
//! every submission's
//! queue goes behind its fence, and neither host queue waits for the other
//! on their account. Everything else of the layer's own that goes to the
//! card ahead of a submission's lists (the readback objects' bytes,
//! textures, the sends to copies in the card's memory, the card copies
//! between host copies) goes to [`GRAPHICS`],
//! whichever queue the lists run on: those sends are numbered and ordered
//! on one queue (`crate::shadow`'s notes on the relay, `QUEUE_ORDER` in `crate::host`),
//! and the relay's fetch of card copies' pieces is ordered among them
//! there. A submission's lists run on its own host queue with their
//! preludes (the fills on the card), the copies behind them and the compare
//! of copies in the card's memory.
//!
//! The two queues are ordered against each other by host fence waits
//! (`ID3D12CommandQueue::Wait` on the other queue's fence, at a value
//! already signalled), each placed by `crate::host::Host::order`, only
//! where something asks ([`WHY_TITLE`] to [`WHY_FETCH`]), the same way
//! round for both queues where the reason is what both lists touch:
//! - a value wait of the title's that a flight's bottom-of-pipe write
//!   meets;
//! - a title list with a wait for earlier work: behind everything sent to
//!   the other queue before it;
//! - a texture or a range of a host copy both touch, one writing it, or
//!   what the layer's copies on the card, its compare or its fills read
//!   and the other writes, or two compares;
//! - a texture a submission does not write that the layer's copy of a
//!   texture read back takes to the copy layout and back: behind a flight
//!   of the other queue that names it, and, as a flight may read it
//!   through a view picked from a heap (not tracked), behind every flight
//!   of the other queue unless the newest names it (`crate::host`
//!   `untold`);
//! - the other way round, a flight of the other queue whose copy back
//!   takes a texture to the copy layout and back, which the submission
//!   does not name and may reach through a view picked from a heap: behind
//!   the whole flight, where the title's waits put the submission behind a
//!   mark inside it (the copy back follows the flight's marks) or the
//!   flight does not write the texture (`crate::host` `bracketed`). The
//!   layout changes the title's barriers state order nothing here: they
//!   stand where they stand on the console (`crate::barriers`), and the
//!   title orders them by its fences;
//! - the layer's sends to the graphics queue: one goes behind every
//!   compute flight the card may still run (what their shaders read
//!   through views picked from a heap is not tracked); compute lists go
//!   behind every send before them (the graphics queue's fence is
//!   signalled behind a submission's sends), so a compute submission with
//!   sends of its own goes behind everything sent to the graphics queue
//!   before it;
//! - the relay's fetch of card copies' pieces (on the graphics queue,
//!   behind every compute flight sent before it): compute lists sent after
//!   it go behind it, so that it never reads a piece a later flight is
//!   writing.
//!
//! Settles and the title's fence waits order the queues on the CPU: what
//! they wait for has run.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT,
};

/// The host queue of the title's graphics queue, of the layer's own sends,
/// presents and synchronous submissions.
pub(crate) const GRAPHICS: usize = 0;
/// The host queue of the title's compute queues.
pub(crate) const COMPUTE: usize = 1;

/// The type of host queue [`COMPUTE`]. A second direct queue takes the
/// host lists as they are made (all direct) and every resource state the
/// layer moves textures to. A compute queue (`D3D12_COMMAND_LIST_TYPE_COMPUTE`)
/// would need the compute queues' host lists and their preludes made of
/// that type, and no move to or from a state of the graphics stages
/// (targets, depth, pixel-shader reads) on them. The waits between the
/// queues are fence waits, which a compute queue takes as they are.
///
/// Larp-perf, `LARP_ASYNC_COMPUTE` (on by default since 21 Dec, `0` turns it off; after VODKA's switch of that name,
/// skuza-oss/vodka `fb9c548d` and its later fixes): the compute queue it is. A card runs two
/// direct queues strictly one after the other (measured on an RTX 4070 Super: together they
/// take the sum, always); work of a compute queue it runs at the same time as the graphics
/// queue's. The compute queues' host lists, the lists sent beside them and their barriers are
/// then a compute list's ([`allocator_kind`], `crate::barriers`). Not with `LARP_ONE_QUEUE=1`.
pub(crate) fn async_compute() -> bool {
    if native() {
        return true;
    }
    #[cfg(test)]
    if let Some(on) = TEST_ASYNC_COMPUTE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !one() && larp_core::switch::on_unless_off("LARP_ASYNC_COMPUTE");
        if on {
            tracing::info!(
                "host queues: the title's compute queues run on a compute queue of the host's (LARP_ASYNC_COMPUTE=1), \
                 their lists are compute lists"
            );
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    /// [`async_compute`] for this test thread (`None`: the switch as read).
    pub(crate) static TEST_ASYNC_COMPUTE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// [`native`] for this test thread (`None`: the switch as read).
    pub(crate) static TEST_NATIVE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `LARP_NATIVE_COMPUTE_QUEUE` (on by default since 21 Dec, measured with `LARP_NATIVE_COMPUTE_RT`,
/// `LARP_STATIC_VIEW_PROMO=all` and no mesh prepass; `0` turns it off; upstream #530, #531, #532): the host's second
/// queue is a compute queue, as with `LARP_ASYNC_COMPUTE=1`, but each title compute list is looked
/// at whole before its host list is made (`crate::list`'s `thin`). One that holds nothing a compute
/// list may not do is recorded on one; any other is recorded on a direct list as without the
/// switch and runs on the graphics queue, between fence waits that keep the submission's order
/// ([`physical`], [`handoff`]). So no state or barrier of the title's is converted or left out, as
/// `LARP_ASYNC_COMPUTE=1` does; with this one on `LARP_ASYNC_COMPUTE` decides nothing. It needs the written-down lists
/// (feature `defer-lists`); not with `LARP_ONE_QUEUE=1`.
pub(crate) fn native() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NATIVE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if !larp_core::switch::on_unless_off(NATIVE) {
            return false;
        }
        let by = larp_core::switch::default_note(NATIVE);
        let on = native_chosen(one(), cfg!(feature = "defer-lists"));
        if on {
            tracing::info!(
                "host queues: LARP_NATIVE_COMPUTE_QUEUE=1 active: compute uses a COMPUTE queue with DIRECT fallback, \
                 each compute list by what it holds{by}"
            );
        } else if by.is_empty() {
            tracing::warn!(
                "host queues: LARP_NATIVE_COMPUTE_QUEUE=1 does nothing with LARP_ONE_QUEUE=1 or in a build without \
                 defer-lists"
            );
        } else {
            tracing::info!("host queues: LARP_NATIVE_COMPUTE_QUEUE{by} is inert with LARP_ONE_QUEUE=1 or without defer-lists");
        }
        on
    })
}

const NATIVE: &str = "LARP_NATIVE_COMPUTE_QUEUE";

fn native_chosen(shared: bool, written_down: bool) -> bool {
    !shared && written_down
}

/// The host queue that can run a closed host list of a submission to `logical`: with [`native`] a
/// compute list's is the compute queue, a direct list's the graphics queue.
pub(crate) fn physical(logical: usize, compute: bool, native: bool) -> usize {
    if !native { logical } else if compute { COMPUTE } else { GRAPHICS }
}

/// A submission's work goes on on host queue `next`: if that is another than `current`, `signal`
/// is made behind what `current` has and `next` waits for it.
pub(crate) fn handoff(
    current: &mut usize,
    next: usize,
    signal: impl FnOnce(usize) -> u64,
    wait: impl FnOnce(usize, u64),
) {
    if *current != next {
        wait(next, signal(*current));
        *current = next;
    }
}

/// The allocator kind of the host list a title list of `kind` gets where nothing looked at what it
/// holds: a direct one with [`native`].
pub(crate) fn title_kind(kind: u32) -> usize {
    if native() { crate::allocators::DIRECT } else { allocator_kind(for_kind(kind)) }
}

/// The type of host queue [`COMPUTE`].
pub(crate) fn compute_type() -> D3D12_COMMAND_LIST_TYPE {
    if async_compute() { D3D12_COMMAND_LIST_TYPE_COMPUTE } else { D3D12_COMMAND_LIST_TYPE_DIRECT }
}

/// The `crate::allocators` kind of a list that runs on host queue `queue`.
pub(crate) fn allocator_kind(queue: usize) -> usize {
    if queue == COMPUTE && async_compute() { crate::allocators::COMPUTE } else { crate::allocators::DIRECT }
}

/// The title's queue kind (`D3D12_COMMAND_LIST_TYPE`: 2 compute) as the
/// host queue its submissions run on.
pub(crate) fn for_kind(kind: u32) -> usize {
    if kind == 2 && !one() { COMPUTE } else { GRAPHICS }
}

/// `LARP_ONE_QUEUE=1`: the title's compute queues' submissions run on
/// the graphics host queue too, in the order they are submitted, to tell
/// whether a fault needs the two queues.
fn parse_one_queue(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim() == "1")
}

fn one() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_one_queue(std::env::var("LARP_ONE_QUEUE").ok().as_deref());
        if on {
            tracing::info!("host queues: one (LARP_ONE_QUEUE=1); the title's compute queues' submissions run on the graphics host queue");
        }
        on
    })
}

/// The other host queue.
pub(crate) const fn other(queue: usize) -> usize {
    1 - queue
}

/// A host queue's name for the log.
pub(crate) fn name(queue: usize) -> &'static str {
    if queue == COMPUTE { "compute" } else { "graphics" }
}

/// Why a host queue was told to wait for the other ([`waited`]): a value
/// wait of the title's met by a flight's bottom-of-pipe write.
pub(crate) const WHY_TITLE: usize = 0;
/// Its lists, or the layer's work in them (copies on the card, the
/// compare of copies in the card's memory, fills on the card), touch a
/// texture or a range of a host copy that a flight of the other queue
/// touches, one of the two writing it (a texture: or taking it to a copy
/// layout and back for a copy back).
pub(crate) const WHY_SHARED: usize = 1;
/// The layer's sends to the graphics queue: there, a send ahead of its
/// lists (readback objects' bytes and textures up, card copies, the
/// relay's fetch, tile mappings) touching what a compute
/// flight names; on
/// the compute queue, the lists behind the sends before them. (The copy
/// queue's are not waits for the other queue.)
pub(crate) const WHY_SEND: usize = 2;
/// A send on the graphics queue, or a texture a submission does not write
/// that the layer takes to a copy layout and back, where the layer cannot
/// tell whether a flight of the other queue
/// reads it (views picked from a heap by a computed index are not
/// tracked): behind every flight of the other queue. Or a texture a flight
/// of the other queue takes to a copy layout and back that the
/// submission may reach so: behind that flight.
pub(crate) const WHY_UNTOLD: usize = 3;
/// A title list with a wait for earlier work (its setup lists, run before
/// a list that reuses a transient page another queue released): behind
/// everything submitted before it on the other host queue.
pub(crate) const WHY_SETUP: usize = 4;
/// On the compute queue: behind the relay's fetch of card copies' pieces
/// on the graphics queue (a wait on the relay's own fence).
pub(crate) const WHY_FETCH: usize = 5;
/// A submission goes on on the other host queue ([`native`]): behind its own lists before.
pub(crate) const WHY_HANDOFF: usize = 6;
/// The reasons counted.
#[cfg(feature = "diagnostics")]
const WHYS: usize = WHY_HANDOFF + 1;

/// With [`native`], since the last report: submissions gone on on the graphics queue and on the
/// compute queue, compute submissions whose lists all were direct ones, and execution groups with
/// lists of both types.
static RUNS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A submission went on on host queue `to`, the wait put or (its fence reached already) not.
pub(crate) fn switched(to: usize) {
    RUNS[to].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// A submission to `logical` was sent: the list types it had (by the queue that runs them), and
/// its groups with both.
pub(crate) fn submitted_types(logical: usize, seen: [bool; 2], mixed_groups: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if logical == COMPUTE && seen[GRAPHICS] && !seen[COMPUTE] {
        RUNS[2].fetch_add(1, Relaxed);
    }
    RUNS[3].fetch_add(mixed_groups, Relaxed);
}

/// The report's line of [`native`]'s queue changes, per frame (nothing with it off).
pub(crate) fn native_line(frames: f64) {
    if !native() {
        return;
    }
    let runs = RUNS.each_ref().map(|n| n.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "native compute queue per frame: handoffs to the compute queue {:.1}, to the graphics queue {:.1}; compute \
         submissions of direct lists alone {:.1}; groups with both list types {:.1}",
        runs[COMPUTE],
        runs[GRAPHICS],
        runs[2],
        runs[3]
    );
    #[cfg(feature = "defer-lists")]
    crate::list::report_routes(frames);
}

/// Diagnostics, since the last report, per host queue: the title's
/// submissions prepared for it, the `ExecuteCommandLists` of their lists,
/// of them those sent with work of the other queue the card may still run
/// that the queue was not told to wait for, the waits for the other queue
/// it was told by reason.
#[cfg(feature = "diagnostics")]
static COUNTS: [[std::sync::atomic::AtomicU64; 3 + WHYS]; 2] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3 + WHYS] }; 2];
/// Diagnostics, since the last report, per host queue: of the submissions
/// that were told to wait for [`WHY_UNTOLD`] by them, the textures
/// `crate::host`'s `untold` found in the submissions, and those its
/// `bracketed` found in the other queue's flights.
#[cfg(feature = "diagnostics")]
static UNTOLD: [[std::sync::atomic::AtomicU64; 2]; 2] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 2];
/// Diagnostics, since the last report: the graphics queue's waits for
/// [`WHY_UNTOLD`] asked by a send of the layer's, by the send's kind (the
/// `SEND_` places).
#[cfg(feature = "diagnostics")]
static UNTOLD_SENDS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The kinds of the layer's sends to the graphics queue that go behind the
/// compute flights (`crate::host::Host::graphics_send`): the readback
/// objects' bytes, the texture events' uploads, the mip handles' copies,
/// the uploads into title texture objects, the sends to copies in the
/// card's memory with the card copies between host copies, and the tile
/// mappings of reserved buffers taken out (`crate::sparse`).
pub(crate) const SEND_READBACK: usize = 0;
pub(crate) const SEND_EVENT_TEXTURES: usize = 1;
pub(crate) const SEND_MIP_HANDLES: usize = 2;
pub(crate) const SEND_OBJECT_TEXTURES: usize = 3;
pub(crate) const SEND_COPIES: usize = 4;
pub(crate) const SEND_TILES: usize = 5;

/// Diagnostics, since the last report, per host queue: of its
/// submissions against the flights of the other queue the card may still
/// run that the title's waits leave unordered, the pairs where one writes
/// a texture the other touches, a range of a host copy the other touches,
/// and the pairs that both name a copy of memory the GPU owns or a buffer
/// object.
#[cfg(feature = "diagnostics")]
static UNORDERED: [[std::sync::atomic::AtomicU64; 3]; 2] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 2];
/// Diagnostics, since the last report: settles that waited for compute
/// flights.
#[cfg(feature = "diagnostics")]
static SETTLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Diagnostics, since the last report, per host queue: title lists
/// submitted again with no reset since their last submission; of them,
/// those with a wait for earlier work; and those whose first submission
/// did work besides (not run again).
#[cfg(feature = "diagnostics")]
static REPEATS: [[std::sync::atomic::AtomicU64; 3]; 2] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 2];

/// A title list is submitted to host queue `queue` again with no reset
/// since; whether it holds a wait for earlier work, and whether its first
/// submission did other work (diagnostics).
pub(crate) fn repeated(queue: usize, syncs: bool, worked: bool) {
    #[cfg(feature = "diagnostics")]
    for (i, on) in [true, syncs, worked].into_iter().enumerate() {
        if on {
            REPEATS[queue][i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, syncs, worked);
}

#[cfg(feature = "diagnostics")]
fn count(queue: usize, at: usize) {
    COUNTS[queue][at].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// A submission is prepared for host queue `queue` (diagnostics).
pub(crate) fn submitted(queue: usize) {
    #[cfg(feature = "diagnostics")]
    count(queue, 0);
    #[cfg(not(feature = "diagnostics"))]
    let _ = queue;
}

/// A submission's lists went to host queue `queue`; `beside`: the other
/// queue had work the card may still run that this one was not told to
/// wait for (diagnostics).
pub(crate) fn sent(queue: usize, beside: bool) {
    #[cfg(feature = "diagnostics")]
    {
        count(queue, 1);
        if beside {
            count(queue, 2);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, beside);
}

/// Host queue `queue` was told to wait for the other, for `why`
/// (diagnostics).
pub(crate) fn waited(queue: usize, why: usize) {
    #[cfg(feature = "diagnostics")]
    count(queue, 3 + why);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, why);
}

/// The textures `crate::host`'s `untold` and `bracketed` found for a
/// submission to host queue `queue`; `waited`: the queue was told to wait
/// for [`WHY_UNTOLD`] by them (diagnostics).
pub(crate) fn untold_textures(queue: usize, found: [u32; 2], waited: bool) {
    #[cfg(feature = "diagnostics")]
    if waited {
        for (c, n) in UNTOLD[queue].iter().zip(found) {
            c.fetch_add(u64::from(n), std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, found, waited);
}

/// The graphics queue was told to wait for [`WHY_UNTOLD`] by a send of the
/// layer's of `kind` (a `SEND_` place; diagnostics).
pub(crate) fn untold_send(kind: usize) {
    #[cfg(feature = "diagnostics")]
    UNTOLD_SENDS[kind].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = kind;
}

/// A settle waited while compute flights were in the air (diagnostics).
pub(crate) fn settled() {
    #[cfg(feature = "diagnostics")]
    SETTLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Pairs of a submission to host queue `queue` and flights of the other
/// queue that the title's waits leave unordered: one writing a texture the
/// other touches, one writing a range of a host copy the other touches,
/// both naming a copy of memory the GPU owns or a buffer object
/// (diagnostics).
pub(crate) fn unordered(queue: usize, pairs: [u64; 3]) {
    #[cfg(feature = "diagnostics")]
    for (c, n) in UNORDERED[queue].iter().zip(pairs) {
        c.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, pairs);
}

/// Kinds of the title's bottom-of-pipe writes ([`write`]): a value of 32
/// or 64 bits, the GPU clock, the system clock.
pub(crate) const WRITE_VALUE32: usize = 0;
pub(crate) const WRITE_VALUE64: usize = 1;
pub(crate) const WRITE_GPU_CLOCK: usize = 2;
pub(crate) const WRITE_SYSTEM_CLOCK: usize = 3;
/// What became of a value write ([`write`]): at memory a value wait has
/// named; of those, the host list ended at it, the write joined to the
/// host list before (nothing recorded between), left to its flight's end
/// for want of a host list.
pub(crate) const WRITE_WAITED: usize = 4;
pub(crate) const WRITE_ENDED: usize = 5;
pub(crate) const WRITE_JOINED: usize = 6;
pub(crate) const WRITE_NO_LIST: usize = 7;

/// Diagnostics, since the last report: the title's bottom-of-pipe writes by
/// kind and what became of them (the `WRITE_` places); per host queue, the
/// groups its submissions were sent in beyond one each (each an
/// `ExecuteCommandLists` and a fence signal: a list ending at a value
/// write); waits for memory values met by a flight's write at a mark
/// before the flight's end, and at its end.
#[cfg(feature = "diagnostics")]
static WRITES: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];

/// A bottom-of-pipe write of the title's, or what became of one (a
/// `WRITE_` place; diagnostics).
pub(crate) fn write(what: usize) {
    #[cfg(feature = "diagnostics")]
    WRITES[what].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = what;
}

/// A submission to host queue `queue` was sent in one more group
/// (diagnostics).
pub(crate) fn marked(queue: usize) {
    #[cfg(feature = "diagnostics")]
    WRITES[8 + queue].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = queue;
}

/// A wait for a memory value was met by the write of a flight in the air;
/// `early`: from a mark before the flight's end (diagnostics).
pub(crate) fn met_at(early: bool) {
    #[cfg(feature = "diagnostics")]
    WRITES[if early { 10 } else { 11 }].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = early;
}

/// The diagnostics report's line of the bottom-of-pipe writes, per frame.
#[cfg(feature = "diagnostics")]
fn writes_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let w = WRITES.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    tracing::debug!(
        "  bottom-of-pipe writes of the title per frame: values of 32 bits {:.1}, of 64 bits {:.1}, the GPU clock \
         {:.1}, the system clock {:.1}; of the values, {:.1} at memory a value wait has named: their host list \
         ended there {:.1}, joined to the host list before with nothing between {:.1}, left to their flight's end \
         for want of a host list {:.1}; groups the submissions were sent in beyond one each (an \
         ExecuteCommandLists and a fence signal each): graphics {:.1}, compute {:.1}; waits for memory values met \
         by a flight's write: from a mark before the flight's end {:.1}, from its end {:.1}",
        w[WRITE_VALUE32],
        w[WRITE_VALUE64],
        w[WRITE_GPU_CLOCK],
        w[WRITE_SYSTEM_CLOCK],
        w[WRITE_WAITED],
        w[WRITE_ENDED],
        w[WRITE_JOINED],
        w[WRITE_NO_LIST],
        w[8 + GRAPHICS],
        w[8 + COMPUTE],
        w[10],
        w[11],
    );
}

/// The diagnostics report's line, per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    writes_line(frames);
    use std::sync::atomic::Ordering::Relaxed;
    let c = COUNTS.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames));
    let u = UNORDERED.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames));
    let settled = SETTLED.swap(0, Relaxed) as f64 / frames;
    let r = REPEATS.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames));
    let (g, k) = (&c[GRAPHICS], &c[COMPUTE]);
    let why = |q: &[f64; 3 + WHYS], why: usize| q[3 + why];
    let t = UNTOLD.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames));
    let sends = UNTOLD_SENDS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    let untold = |q: usize| {
        format!(
            "{:.1} textures of the submissions told to wait by theirs, taken to a copy layout for a copy back and not \
             written, {:.1} of the flights they were told to wait for, taken to a copy layout for a copy back behind \
             the flight and not named by the submission",
            t[q][0], t[q][1]
        )
    };
    let (untold_g, untold_k) = (untold(GRAPHICS), untold(COMPUTE));
    tracing::debug!(
        "  host queues per frame: graphics {:.1} submissions prepared, {:.1} sent with their lists, {:.1} of them \
         with compute work on the card they were not told to wait for; {:.1} waits for compute flights (the title's \
         value waits {:.1}, a texture or range both touch {:.1}, a send touching what a flight names {:.1}, could \
         not tell {:.1} ({untold_g}; of the waits, asked by the layer's sends: {:.1} readback objects' bytes, {:.1} \
         the texture events' uploads, {:.1} the mip handles' copies, {:.1} uploads into texture objects, {:.1} sends \
         to copies in the card's memory and card copies, {:.1} tile mappings taken out), a title list's wait for \
         earlier work {:.1}, a submission going on there {:.1}); {settled:.1} settles with compute flights in the air; compute {:.1} prepared, {:.1} \
         sent, {:.1} of them with graphics work on the card they were not told to wait for; {:.1} waits for the \
         graphics queue, each by what asked the furthest (the title's value waits {:.1}, the sends ahead of them \
         {:.1}, a texture or range both touch {:.1}, could not tell {:.1} ({untold_k}), a title list's wait for earlier work {:.1}, the relay's fetch of card \
         copies' pieces {:.1}, a submission going on there {:.1}); title lists submitted again with no reset since: graphics {:.1} ({:.1} with a wait \
         for earlier work, {:.1} whose first submission did other work, not run again), compute {:.1} ({:.1}, \
         {:.1}); pairs the title's waits leave unordered, one writing what the other touches (0 if the title's \
         fences order all it shares between its queues; the layer orders those it sees): a graphics submission \
         against compute flights {:.1} by textures, {:.1} by ranges of host copies, a compute submission against \
         graphics flights {:.1}, {:.1}; such pairs that both name a copy of memory the GPU owns or a buffer object \
         (reads and writes not told apart; the layer does nothing to those in a list and leaves them to the \
         title's fences): {:.1}, {:.1}",
        g[0],
        g[1],
        g[2],
        g[3..].iter().sum::<f64>(),
        why(g, WHY_TITLE),
        why(g, WHY_SHARED),
        why(g, WHY_SEND),
        why(g, WHY_UNTOLD),
        sends[SEND_READBACK],
        sends[SEND_EVENT_TEXTURES],
        sends[SEND_MIP_HANDLES],
        sends[SEND_OBJECT_TEXTURES],
        sends[SEND_COPIES],
        sends[SEND_TILES],
        why(g, WHY_SETUP),
        why(g, WHY_HANDOFF),
        k[0],
        k[1],
        k[2],
        k[3..].iter().sum::<f64>(),
        why(k, WHY_TITLE),
        why(k, WHY_SEND),
        why(k, WHY_SHARED),
        why(k, WHY_UNTOLD),
        why(k, WHY_SETUP),
        why(k, WHY_FETCH),
        why(k, WHY_HANDOFF),
        r[GRAPHICS][0],
        r[GRAPHICS][1],
        r[GRAPHICS][2],
        r[COMPUTE][0],
        r[COMPUTE][1],
        r[COMPUTE][2],
        u[GRAPHICS][0],
        u[GRAPHICS][1],
        u[COMPUTE][0],
        u[COMPUTE][1],
        u[GRAPHICS][2],
        u[COMPUTE][2],
    );
}

#[cfg(test)]
mod tests {
    use super::parse_one_queue;

    /// VFRCP-ASYNC-PORT-1 (a): with `LARP_ASYNC_COMPUTE` off the host queues and the lists
    /// are as before the port: both host queues DIRECT, every list kind DIRECT, the title's
    /// queue kinds on the same host queues, and the submit filter passes lists as given. The
    /// same checks with the switch on must differ (the planted "on" case), else the test could
    /// not tell the two apart.
    #[test]
    fn async_compute_off_keeps_queue_types_and_list_kinds() {
        use super::*;
        use windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE;
        // Unset in the environment, the switch is on (the code's default since 21 Dec).
        if std::env::var_os("LARP_ASYNC_COMPUTE").is_none() && std::env::var_os("LARP_ONE_QUEUE").is_none() {
            assert!(async_compute() || native(), "LARP_ASYNC_COMPUTE unset reads as on");
        }
        let prev = TEST_ASYNC_COMPUTE.get();
        // (`LARP_NATIVE_COMPUTE_QUEUE=0`: on, the default, it decides and this switch does nothing.)
        let native_was = TEST_NATIVE.replace(Some(false));
        TEST_ASYNC_COMPUTE.set(Some(false));
        assert_eq!(compute_type(), D3D12_COMMAND_LIST_TYPE_DIRECT, "off: the COMPUTE host queue is a DIRECT queue");
        for queue in [GRAPHICS, COMPUTE] {
            assert_eq!(allocator_kind(queue), crate::allocators::DIRECT, "off: host queue {queue}'s lists are DIRECT");
        }
        if !one() {
            assert_eq!((for_kind(0), for_kind(2), for_kind(3)), (GRAPHICS, COMPUTE, GRAPHICS), "title kinds -> host queues");
        }
        assert!(crate::host::lists_of_the_queue(COMPUTE, &[None, None]).is_none(), "off: no list is filtered");
        assert!(crate::host::lists_of_the_queue(GRAPHICS, &[None]).is_none(), "off: no list is filtered");
        // Planted: on, the same questions get the other answers.
        TEST_ASYNC_COMPUTE.set(Some(true));
        assert_eq!(compute_type(), D3D12_COMMAND_LIST_TYPE_COMPUTE);
        assert_eq!(allocator_kind(COMPUTE), crate::allocators::COMPUTE);
        assert_eq!(allocator_kind(GRAPHICS), crate::allocators::DIRECT, "the graphics queue's lists stay DIRECT");
        TEST_NATIVE.set(Some(true));
        TEST_ASYNC_COMPUTE.set(Some(false));
        assert_eq!(compute_type(), D3D12_COMMAND_LIST_TYPE_COMPUTE, "the native compute queue decides over LARP_ASYNC_COMPUTE=0");
        TEST_NATIVE.set(native_was);
        TEST_ASYNC_COMPUTE.set(prev);
    }

    /// Off and on, `LARP_NATIVE_COMPUTE_QUEUE`: the queue type, which queue runs a list, and what a
    /// title list nobody looked at gets.
    #[test]
    fn native_route_and_graphics_fallback() {
        use super::*;
        if std::env::var_os("LARP_NATIVE_COMPUTE_QUEUE").is_none() && TEST_NATIVE.get().is_none() {
            assert_eq!(native(), native_chosen(one(), cfg!(feature = "defer-lists")), "unset reads as on");
        }
        let on = |v: Option<&str>| larp_core::switch::on_unless_off_value(NATIVE, v);
        assert!(on(None) && on(Some("1")) && on(Some("")));
        assert!(!on(Some("0")) && !on(Some("off")), "an explicit off word is the old behaviour");
        assert!(native_chosen(false, true));
        assert!(!native_chosen(true, true), "LARP_ONE_QUEUE=1");
        assert!(!native_chosen(false, false), "a build without written-down lists");
        let prev = (TEST_NATIVE.get(), TEST_ASYNC_COMPUTE.get());
        TEST_ASYNC_COMPUTE.set(Some(false));
        TEST_NATIVE.set(Some(false));
        assert_eq!(compute_type(), D3D12_COMMAND_LIST_TYPE_DIRECT);
        assert_eq!(title_kind(2), crate::allocators::DIRECT);
        TEST_NATIVE.set(Some(true));
        assert_eq!(compute_type(), D3D12_COMMAND_LIST_TYPE_COMPUTE);
        assert_eq!(title_kind(2), crate::allocators::DIRECT, "not looked at: direct");
        assert_eq!(allocator_kind(COMPUTE), crate::allocators::COMPUTE, "the layer's own lists there are compute lists");
        TEST_NATIVE.set(Some(false));
        TEST_ASYNC_COMPUTE.set(Some(true));
        if !one() {
            assert_eq!(title_kind(2), crate::allocators::COMPUTE, "LARP_ASYNC_COMPUTE=1 alone: every compute list");
        }
        TEST_NATIVE.set(prev.0);
        TEST_ASYNC_COMPUTE.set(prev.1);
        assert_eq!(physical(COMPUTE, false, true), GRAPHICS);
        assert_eq!(physical(COMPUTE, true, true), COMPUTE);
        assert_eq!(physical(COMPUTE, false, false), COMPUTE);
        assert_eq!(physical(GRAPHICS, false, false), GRAPHICS);
    }

    #[test]
    fn mixed_lists_return_to_the_logical_fence() {
        use super::*;
        for (native, expected) in [(false, vec![]), (true, vec![(GRAPHICS, 11), (COMPUTE, 10)])] {
            let mut current = COMPUTE;
            let mut waits = Vec::new();
            for next in [physical(COMPUTE, true, native), physical(COMPUTE, false, native), COMPUTE] {
                handoff(&mut current, next, |q| 10 + q as u64, |q, value| waits.push((q, value)));
            }
            assert_eq!(waits, expected);
            assert_eq!(current, COMPUTE);
        }
    }

    #[test]
    fn one_queue_flag_trims_environment_whitespace() {
        assert!(parse_one_queue(Some("1")));
        assert!(parse_one_queue(Some(" 1 \r\n")));
        assert!(!parse_one_queue(None));
        assert!(!parse_one_queue(Some("0 ")));
        assert!(!parse_one_queue(Some("true")));
    }
}
