//! MEM-PRO2 round 3, `LARP_RAM_PIPELINE_IDLE=<frames>` (opt-in, read once; unset, `0`, `off` or
//! not a number: off) and `LARP_RAM_PIPELINE_IDLE_COMPUTE=<frames>` (the same for compute
//! pipelines; off unless set): a host pipeline that draws (dispatches) asked for, and then none
//! asked for in the last `<frames>` frames, is released; the next ask makes it again from its
//! blob on disk, and the pipelines last used beside it are queued on the workers at that moment.
//!
//! Why: every pipeline a draw asked for stays resident for the run (`Pending::made` was set
//! once). Each holds the driver's code and state in the process, about 0.28 MB a pipeline
//! (`super::slow`'s measure): with 8,841 graphics and 2,684 compute pipelines alive, some 3.2 GB
//! in the `nvwgf2umx.dll` rows of the `LARP_RAM=count` census. A drive through the city uses a
//! few thousand of them in any minute. `LARP_PIPELINE_STREAM` only lets go of pipelines no draw
//! of this session used; this is the other part.
//!
//! The lifecycle (read before changing it):
//! - `made` is a [`MadeSlot`], set once per making like the `OnceLock` it replaces; [`retire`]
//!   takes the pipeline out of it under the queue's lock, where it also marks the pending not
//!   queued (and `warmed`, as a pipeline made for its blob and released is): an ask that finds
//!   the slot empty queues it ([`super::start`]) and waits for it as for any pipeline not made.
//! - References handed out before ([`super::ready`] returns `&HostPipeline` for the draw that
//!   asked) stay valid: the host pipeline taken out goes to a grave ([`GRAVE`]) and is dropped
//!   only after [`GRACE_FRAMES`] frames and [`GRACE`] have passed, on the progress thread. A
//!   reference lives for one draw or dispatch being recorded.
//! - The card: a list keeps a reference of its own to every pipeline it binds until it is reset
//!   after the card ran it (`HostList::keep`, `keep_pipeline`), so the driver's object outlives
//!   every list that uses it whatever happens here.
//! - Memos keyed by a pipeline's address: a list's own bound-pipeline memo is reset with the list
//!   (`draw::State`), and the list holds the old object so its address cannot be reused while it
//!   records. The native compute memos (`crate::native`) outlive lists: the grave forgets a
//!   compute pipeline's entries there before it drops it ([`crate::native::forget`]).
//!
//! Which: only pipelines asked for through [`super::ready`] (and its variant and prepass forms),
//! stamped with the frame of each ask ([`asked`], one compare and at most one store a frame per
//! pipeline). Never during the hold or the first [`WORLD_GRACE`] of the world (round 4: the world
//! as `super::world_in_play` counts it; round 3 took `world_loaded`, whose frames only
//! `LARP_ASYNC_PIPELINES` feeds, so nothing was ever released); never one whose
//! blob is not there to make it from (`Pending::blob_to_make_it_from`); never one that came back
//! twice ([`PINNED`]: a pipeline that keeps coming back is in use, its wait is the cost); at
//! most [`PER_TICK`] a look (four looks a second). With `LARP_RAM_PIPELINE_IDLE_LOW_MB=<mb>`,
//! only while free physical memory is under that.
//!
//! Back without a hitch where it can be foreseen: a released pipeline is filed by the frame it
//! was last used in ([`COHORTS`], buckets of [`BUCKET`] frames). The first ask of one released
//! queues every released pipeline of its bucket and the [`SPAN`] buckets beside it on the
//! workers (background priority): a place in the city drawn again brings back what was drawn
//! with it, off the drawing threads. The ask itself waits (compute: always in full, as a
//! lasting pipeline) unless a worker made it already; those waits are counted with their time.
//!
//! Off: `made` behaves as the `OnceLock` did (one acquire load per read), each ask costs one load
//! of the switch, nothing is stamped, filed, released or dropped.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed}};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::{HostPipeline, Pending};

/// No pipeline is released before this many idle frames, whatever the switch says.
pub(super) const MIN_FRAMES: u64 = 120;
/// A released host pipeline is dropped no sooner than this many frames after its release...
pub(super) const GRACE_FRAMES: u64 = 240;
/// ...and this long after it.
pub(super) const GRACE: Duration = Duration::from_secs(5);
/// Released at most this many a look (the progress thread looks every 250 ms).
pub(super) const PER_TICK: usize = 256;
/// No release in the first seconds of the world.
pub(super) const WORLD_GRACE: Duration = Duration::from_secs(20);
/// The frames of one bucket of [`COHORTS`].
pub(super) const BUCKET: u64 = 30;
/// Buckets on each side of a returning pipeline's own that are queued with it.
pub(super) const SPAN: u64 = 2;
/// The summary line this often (round 4: every 5 s whatever changed, with the gate's state:
/// round 3 said it only on a change, so a release that never started left one line at frame 1).
const SAY_EVERY: Duration = Duration::from_secs(5);

/// [`Pending::idle_bits`]: it is in [`WATCH`].
pub(super) const WATCHED: u8 = 1;
/// It was released and has not been asked for since.
pub(super) const GONE: u8 = 2;
/// It came back once.
pub(super) const BACK_ONCE: u8 = 4;
/// It came back twice: never released again.
pub(super) const PINNED: u8 = 8;

/// A host pipeline once made (or the answer that there is none), set by its making and taken
/// out only by [`retire`]. `get` is one acquire load, as `OnceLock::get` was.
pub(crate) struct MadeSlot(AtomicPtr<Option<HostPipeline>>);

impl MadeSlot {
    pub(crate) const fn new() -> MadeSlot {
        MadeSlot(AtomicPtr::new(std::ptr::null_mut()))
    }

    /// The answer, if its making ended (and it was not released since).
    #[inline]
    pub(crate) fn get(&self) -> Option<&Option<HostPipeline>> {
        let p = self.0.load(Acquire);
        // SAFETY: a non-null pointer came from `Box::into_raw` in `set`; the box is freed only by
        // `Drop` (no reference outlives `&self`) or, after `take`, by the grave once no reference
        // handed out before can still be in use (see the module's lifecycle).
        (!p.is_null()).then(|| unsafe { &*p })
    }

    /// Sets the answer if there is none; else hands `value` back (as `OnceLock::set`).
    pub(crate) fn set(&self, value: Option<HostPipeline>) -> Result<(), Option<HostPipeline>> {
        let boxed = Box::into_raw(Box::new(value));
        match self.0.compare_exchange(std::ptr::null_mut(), boxed, AcqRel, Acquire) {
            Ok(_) => Ok(()),
            // SAFETY: `boxed` was never published.
            Err(_) => Err(*unsafe { Box::from_raw(boxed) }),
        }
    }

    /// Takes a made host pipeline out (not the answer that there is none). The caller keeps the
    /// box alive until no reference handed out before can be in use ([`GRAVE`]).
    fn take(&self) -> Option<Box<Option<HostPipeline>>> {
        let p = self.0.load(Acquire);
        // SAFETY: as in `get`.
        if p.is_null() || unsafe { (*p).is_none() } {
            return None;
        }
        self.0
            .compare_exchange(p, std::ptr::null_mut(), AcqRel, Acquire)
            .ok()
            // SAFETY: unpublished by the exchange; the only owner now.
            .map(|p| unsafe { Box::from_raw(p) })
    }
}

impl Drop for MadeSlot {
    fn drop(&mut self) {
        let p = *self.0.get_mut();
        if !p.is_null() {
            // SAFETY: from `Box::into_raw`, still published, and `&mut self` excludes readers.
            drop(unsafe { Box::from_raw(p) });
        }
    }
}

/// `<frames>` of a value: off (0) unset, for `0`, `off` and anything not a number; else at least
/// [`MIN_FRAMES`].
pub(super) fn frames_of(value: Option<&str>) -> u64 {
    match value.map(str::trim) {
        None | Some("" | "0" | "off") => 0,
        Some(v) => v.parse::<u64>().map_or(0, |n| if n == 0 { 0 } else { n.max(MIN_FRAMES) }),
    }
}

/// `LARP_RAM_PIPELINE_IDLE_LOW_MB`: 0 (release whatever the free memory) unset or not a number.
pub(super) fn low_mb_of(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0)
}

struct Switch {
    graphics: u64,
    compute: u64,
    low_mb: u64,
}

fn switch() -> &'static Switch {
    static S: OnceLock<Switch> = OnceLock::new();
    S.get_or_init(|| {
        let graphics = frames_of(std::env::var("LARP_RAM_PIPELINE_IDLE").ok().as_deref());
        let compute = frames_of(std::env::var("LARP_RAM_PIPELINE_IDLE_COMPUTE").ok().as_deref());
        let low_mb = low_mb_of(std::env::var("LARP_RAM_PIPELINE_IDLE_LOW_MB").ok().as_deref());
        if graphics != 0 || compute != 0 {
            tracing::info!(
                graphics_frames = graphics,
                compute_frames = compute,
                low_mb,
                grace_frames = GRACE_FRAMES,
                per_second = PER_TICK * 4,
                "MEM-PRO2 LARP_RAM_PIPELINE_IDLE on: pipelines drawn and then idle for the frames given are released \
                 (driver memory), made again from their blobs at the next ask; the pipelines used beside one are queued \
                 on the workers when it comes back (0 frames: that kind is never released)"
            );
        }
        Switch { graphics, compute, low_mb }
    })
}

static ON: OnceLock<bool> = OnceLock::new();

/// Whether either switch is on (read once).
#[inline]
pub(super) fn on() -> bool {
    *ON.get_or_init(|| {
        let s = switch();
        s.graphics != 0 || s.compute != 0
    })
}

/// The idle frames after which a pipeline of its kind is released; 0: never.
fn frames_for(compute: bool) -> u64 {
    let s = switch();
    if compute { s.compute } else { s.graphics }
}

/// Pipelines asked for and not released, to look at.
static WATCH: Mutex<Vec<Arc<Pending>>> = Mutex::new(Vec::new());
/// A host pipeline released, until it may drop.
struct Buried(Box<Option<HostPipeline>>);

// SAFETY: D3D12 objects are free-threaded (as `Pending`'s); nothing but the grave reads it.
unsafe impl Send for Buried {}

/// Host pipelines released, with the frame and time of their release, until they may drop.
static GRAVE: Mutex<VecDeque<(u64, Instant, Buried)>> = Mutex::new(VecDeque::new());
/// Released pipelines not asked for since, by the bucket of the frame they were last used in.
static COHORTS: Mutex<Option<HashMap<u64, Vec<Arc<Pending>>>>> = Mutex::new(None);

static RELEASED: AtomicU64 = AtomicU64::new(0);
static RELEASED_COMPUTE: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static FREED_KB: AtomicU64 = AtomicU64::new(0);
static GREW_KB: AtomicU64 = AtomicU64::new(0);
static CAME_BACK: AtomicU64 = AtomicU64::new(0);
static PREFETCHED: AtomicU64 = AtomicU64::new(0);
static WAITED: AtomicU64 = AtomicU64::new(0);
static WAITED_US: AtomicU64 = AtomicU64::new(0);
static WAITED_MAX_US: AtomicU64 = AtomicU64::new(0);
static PINNED_N: AtomicU64 = AtomicU64::new(0);
static WORLD_SINCE: Mutex<Option<Instant>> = Mutex::new(None);
static SAID: Mutex<Option<Instant>> = Mutex::new(None);
/// The watched pipelines idle past their frames at the last look (released or not).
static IDLE_READY: AtomicU64 = AtomicU64::new(0);
static LOW_SAID: AtomicBool = AtomicBool::new(false);

/// A draw or dispatch asks for `p` in `frame` (switch on). The first ask of the frame stamps it;
/// its first ask ever puts it in [`WATCH`]; the first since its release counts its return,
/// queues the pipelines used beside it, and answers a guard that counts the ask's wait.
pub(super) fn asked(p: &Arc<Pending>, frame: u64) -> Option<Wait> {
    if p.idle_used.load(Relaxed) == frame {
        return None;
    }
    p.idle_used.store(frame, Relaxed);
    let bits = p.idle_bits.load(Relaxed);
    if bits & WATCHED != 0 && bits & GONE == 0 {
        return None;
    }
    let before = p.idle_bits.fetch_or(WATCHED, AcqRel);
    if before & WATCHED == 0 {
        WATCH.lock().unwrap_or_else(|e| e.into_inner()).push(p.clone());
    }
    if before & GONE == 0 || p.idle_bits.fetch_and(!GONE, AcqRel) & GONE == 0 {
        return None;
    }
    CAME_BACK.fetch_add(1, Relaxed);
    let again = p.idle_bits.fetch_or(BACK_ONCE, AcqRel) & BACK_ONCE != 0;
    if again && p.idle_bits.fetch_or(PINNED, AcqRel) & PINNED == 0 {
        PINNED_N.fetch_add(1, Relaxed);
    }
    bring_back_beside(p, frame);
    (!p.is_made()).then(|| Wait { since: Instant::now() })
}

/// The wait of the first ask of a released pipeline, counted when the ask returns.
pub(super) struct Wait {
    since: Instant,
}

impl Drop for Wait {
    fn drop(&mut self) {
        let us = self.since.elapsed().as_micros() as u64;
        WAITED.fetch_add(1, Relaxed);
        WAITED_US.fetch_add(us, Relaxed);
        WAITED_MAX_US.fetch_max(us, Relaxed);
    }
}

/// Queues on the workers the released pipelines last used within [`SPAN`] buckets of the one
/// `p` was last used in (its own bucket's entry is where [`retire`] filed it), each watched
/// again from `frame` on.
fn bring_back_beside(p: &Arc<Pending>, frame: u64) {
    let Some(bucket) = p.idle_bucket() else { return };
    let mut queue = Vec::new();
    {
        let mut cohorts = COHORTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(cohorts) = cohorts.as_mut() else { return };
        for b in bucket.saturating_sub(SPAN)..=bucket + SPAN {
            if let Some(list) = cohorts.remove(&b) {
                queue.extend(list);
            }
        }
    }
    let mut watch_again = Vec::new();
    for q in queue {
        if Arc::ptr_eq(&q, p) {
            continue;
        }
        // One asked for meanwhile came back by itself (and filed its return).
        if q.idle_bits.fetch_and(!GONE, AcqRel) & GONE == 0 {
            continue;
        }
        q.idle_used.store(frame, Relaxed);
        if q.idle_bits.fetch_or(WATCHED, AcqRel) & WATCHED == 0 {
            watch_again.push(q.clone());
        }
        super::start(&q, super::QUEUED);
        PREFETCHED.fetch_add(1, Relaxed);
    }
    if !watch_again.is_empty() {
        WATCH.lock().unwrap_or_else(|e| e.into_inner()).extend(watch_again);
    }
}

impl Pending {
    /// [`idle`](self): the bucket a released pipeline was filed under, if it was released.
    fn idle_bucket(&self) -> Option<u64> {
        Some(self.idle_used_at_release.load(Relaxed)).filter(|&f| f != u64::MAX).map(|f| f / BUCKET)
    }
}

/// Takes `p`'s host pipeline out if no ask came in the `n` frames before `frame`, for the grave.
/// Under the queue's lock: an ask that finds the slot empty from now on queues it again.
fn retire(p: &Arc<Pending>, frame: u64, n: u64) -> Option<Box<Option<HostPipeline>>> {
    if p.idle_bits.load(Relaxed) & PINNED != 0 || !p.blob_to_make_it_from() {
        return None;
    }
    let taken = {
        let _queue = super::QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let used = p.idle_used.load(Relaxed);
        if frame.saturating_sub(used) < n {
            return None;
        }
        let taken = p.made.take()?;
        p.warmed.store(true, Relaxed);
        p.queue_state.store(super::NOT_QUEUED, Relaxed);
        p.idle_used_at_release.store(used, Relaxed);
        p.idle_bits.fetch_update(AcqRel, Acquire, |b| Some((b & !WATCHED) | GONE)).ok();
        taken
    };
    let compute = p.computes();
    let less = |n: u64| Some(n.saturating_sub(1));
    if compute {
        let _ = super::KEPT_COMPUTE.fetch_update(Relaxed, Relaxed, less);
        RELEASED_COMPUTE.fetch_add(1, Relaxed);
    } else {
        let _ = super::KEPT_FOR_DRAWS.fetch_update(Relaxed, Relaxed, less);
    }
    super::admit::refund();
    RELEASED.fetch_add(1, Relaxed);
    Some(taken)
}

/// Called by the progress thread at each look (every 250 ms). Off: nothing.
pub(super) fn tick(hold: bool, world: bool) {
    if !on() {
        return;
    }
    let now = Instant::now();
    let frame = crate::frame::current();
    let world_for = {
        let mut since = WORLD_SINCE.lock().unwrap_or_else(|e| e.into_inner());
        if world && since.is_none() {
            *since = Some(now);
        }
        since.map(|at| now - at)
    };
    let low_mb = switch().low_mb;
    let free_mb = if low_mb != 0 { super::stream::free_mb() } else { 0 };
    let memory_low = low_mb == 0 || free_mb < low_mb;
    if low_mb != 0 && LOW_SAID.swap(memory_low, Relaxed) != memory_low {
        tracing::info!(free_mb, low_mb, "LARP_RAM_PIPELINE_IDLE: free memory is {} the low mark: idle pipelines {}released", if memory_low { "under" } else { "over" }, if memory_low { "" } else { "not " });
    }
    let releasing = !hold && memory_low && world_for.is_some_and(|d| d >= WORLD_GRACE);
    if releasing {
        release(frame);
    }
    bury(frame, now);
    say(now, frame, Gate { hold, world, world_s: world_for.map_or(0, |d| d.as_secs()), memory_low, releasing });
}

/// What [`tick`] saw, for the line: why a release runs or not.
struct Gate {
    hold: bool,
    world: bool,
    world_s: u64,
    memory_low: bool,
    releasing: bool,
}

/// Releases at most [`PER_TICK`] idle pipelines of [`WATCH`] into the grave.
fn release(frame: u64) {
    let watched = std::mem::take(&mut *WATCH.lock().unwrap_or_else(|e| e.into_inner()));
    let mut kept = Vec::with_capacity(watched.len());
    let mut released = Vec::new();
    let mut filed = Vec::new();
    let mut tried = 0usize;
    let mut ready = 0u64;
    for p in watched {
        // The answer that there is none stays (nothing to give back): no longer looked at. Its
        // `WATCHED` mark stays, so its asks put it back in no list.
        if matches!(p.made.get(), Some(None)) {
            continue;
        }
        let n = frames_for(p.computes());
        if n != 0 && frame.saturating_sub(p.idle_used.load(Relaxed)) >= n {
            ready += 1;
        }
        if released.len() >= PER_TICK
            || tried >= 4 * PER_TICK
            || n == 0
            || frame.saturating_sub(p.idle_used.load(Relaxed)) < n
        {
            kept.push(p);
            continue;
        }
        tried += 1;
        match retire(&p, frame, n) {
            Some(taken) => {
                released.push((frame, Instant::now(), Buried(taken)));
                filed.push(p);
            }
            // Pinned: no longer looked at (its `WATCHED` mark stays, as above).
            None if p.idle_bits.load(Relaxed) & PINNED != 0 => {}
            // Not made now (being made again), no blob, or asked meanwhile.
            None => kept.push(p),
        }
    }
    IDLE_READY.store(ready, Relaxed);
    // Asked for while this look ran: they were pushed onto the emptied list.
    {
        let mut watch = WATCH.lock().unwrap_or_else(|e| e.into_inner());
        kept.append(&mut watch);
        *watch = kept;
    }
    if !filed.is_empty() {
        let mut cohorts = COHORTS.lock().unwrap_or_else(|e| e.into_inner());
        let cohorts = cohorts.get_or_insert_with(HashMap::new);
        for p in filed {
            if let Some(b) = p.idle_bucket() {
                cohorts.entry(b).or_default().push(p);
            }
        }
    }
    if !released.is_empty() {
        GRAVE.lock().unwrap_or_else(|e| e.into_inner()).extend(released);
    }
}

/// Drops the host pipelines released [`GRACE_FRAMES`] frames and [`GRACE`] ago, counting what
/// the process's private memory did around it.
fn bury(frame: u64, now: Instant) {
    let due: Vec<Buried> = {
        let mut grave = GRAVE.lock().unwrap_or_else(|e| e.into_inner());
        let mut due = Vec::new();
        while grave.front().is_some_and(|(f, at, _)| frame >= f + GRACE_FRAMES && now.duration_since(*at) >= GRACE) {
            if let Some((_, _, p)) = grave.pop_front() {
                due.push(p);
            }
        }
        due
    };
    if due.is_empty() {
        return;
    }
    let before = super::stream::private_bytes();
    let n = due.len() as u64;
    for Buried(p) in due {
        if let Some(h) = &*p {
            if h.compute {
                crate::native::forget(windows::core::Interface::as_raw(&h.pso) as usize);
            }
        }
        drop(p);
    }
    let after = super::stream::private_bytes();
    DROPPED.fetch_add(n, Relaxed);
    if after <= before {
        FREED_KB.fetch_add((before - after) >> 10, Relaxed);
    } else {
        GREW_KB.fetch_add((after - before) >> 10, Relaxed);
    }
}

fn say(now: Instant, frame: u64, gate: Gate) {
    let counts = [RELEASED.load(Relaxed), DROPPED.load(Relaxed), CAME_BACK.load(Relaxed), WAITED.load(Relaxed)];
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.is_some_and(|at| now.duration_since(at) < SAY_EVERY) {
        return;
    }
    *said = Some(now);
    drop(said);
    let watched = WATCH.lock().unwrap_or_else(|e| e.into_inner()).len();
    let in_grave = GRAVE.lock().unwrap_or_else(|e| e.into_inner()).len();
    tracing::info!(
        frame,
        released = counts[0],
        of_them_compute = RELEASED_COMPUTE.load(Relaxed),
        dropped = counts[1],
        in_grave,
        freed_mb = FREED_KB.load(Relaxed) >> 10,
        private_grew_meanwhile_mb = GREW_KB.load(Relaxed) >> 10,
        came_back = counts[2],
        queued_beside = PREFETCHED.load(Relaxed),
        asks_waited = counts[3],
        waited_ms = format_args!("{:.1}", WAITED_US.load(Relaxed) as f64 / 1000.0),
        longest_wait_ms = format_args!("{:.1}", WAITED_MAX_US.load(Relaxed) as f64 / 1000.0),
        pinned = PINNED_N.load(Relaxed),
        watched,
        idle_past_frames = IDLE_READY.load(Relaxed),
        hold = gate.hold,
        world_in_play = gate.world,
        world_s = gate.world_s,
        memory_low = gate.memory_low,
        releasing = gate.releasing,
        "LARP_RAM_PIPELINE_IDLE: idle pipelines released and back (freed_mb: the process's private memory measured around each drop)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_are_off_unless_a_number_and_never_under_the_floor() {
        assert_eq!(frames_of(None), 0);
        assert_eq!(frames_of(Some("0")), 0);
        assert_eq!(frames_of(Some("off")), 0);
        assert_eq!(frames_of(Some("yes")), 0);
        assert_eq!(frames_of(Some("10")), MIN_FRAMES);
        assert_eq!(frames_of(Some(" 1800 ")), 1800);
        assert_eq!(low_mb_of(None), 0);
        assert_eq!(low_mb_of(Some("6144")), 6144);
    }

    #[test]
    fn the_slot_sets_once_and_takes_only_a_made_pipeline() {
        let slot = MadeSlot::new();
        assert!(slot.get().is_none());
        assert!(slot.set(None).is_ok());
        assert!(matches!(slot.get(), Some(None)));
        assert!(slot.set(None).is_err(), "a second answer is handed back");
        assert!(slot.take().is_none(), "the answer that there is none is never taken");
        assert!(matches!(slot.get(), Some(None)));
    }
}
