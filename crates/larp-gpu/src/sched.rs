//! DC-SCHED-1: the GPU scheduling census (`LARP_SCHED_CENSUS=1`) and the
//! buffer-barrier narrowing switch (`LARP_SCHED_NARROW=1`).
//!
//! Both switches are read once at launch and default OFF. With the census
//! off every hook below is one relaxed load and a branch: no counter moves,
//! no line is printed and the recorded command stream is the old one
//! byte-for-byte. The census only counts and prints; it changes no barrier,
//! no dispatch and no list. The narrowing (in `crate::barriers`) is a
//! separate switch and is the only thing here that can change the stream.
//!
//! The census answers, per frame, the questions the scheduling track ranks
//! by (DECONSOLE-USER-1210 sec. 3, LARP-RQ-CARD-1 C7):
//! - barriers by kind: the legacy `ResourceBarrier` split (transition,
//!   aliasing, resource UAV, global UAV, and the one global UAV pushed for a
//!   buffer), the enhanced `Barrier` groups (buffer entries kept as global
//!   barriers, texture entries, dropped, made-full, given-any-access), the
//!   title's own cache-flush / wait syncs against the layer's own waits, and
//!   the sync/access distribution of the title's entries;
//! - command-list boundaries and why each list ended;
//! - dispatches by size (thread groups and waves) and how many are tiny
//!   (fewer waves than the card has SMs, so less than one wave per SM);
//! - adjacent compute passes with no consumer between them (fusion
//!   candidates): consecutive compute dispatches in one host list with no
//!   barrier and no draw between, whose bound unordered-access views do not
//!   intersect the previous dispatch's.
//!
//! Every counter that can read zero says whether zero means no events or no
//! observer: the report prints `census on` only when the switch is on, and
//! the fusion / tiny counts are labelled upper bounds where the release
//! build cannot see the full dependency (the diagnostics `note_views`
//! machinery sees the heap-indexed views this census does not).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// The RTX 5080 (GB203) has 84 SMs; a dispatch with fewer waves than this
/// puts less than one wave on each SM. `LARP_SCHED_SMS` overrides it for
/// another card. A wave is 32 lanes (the host's warp).
const SM_COUNT: u64 = 84;
const WAVE: u64 = 32;

fn env_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !v.is_empty() && v != "0")
}

/// Whether the census counts and prints (`LARP_SCHED_CENSUS=1`).
pub(crate) fn census_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("LARP_SCHED_CENSUS"))
}

/// Whether the buffer-barrier narrowing is on (`LARP_SCHED_NARROW=1`).
/// Read by `crate::barriers`; kept here so both switches live in one place.
pub(crate) fn narrow_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("LARP_SCHED_NARROW"))
}

fn sms() -> u64 {
    static SMS: OnceLock<u64> = OnceLock::new();
    *SMS.get_or_init(|| {
        std::env::var("LARP_SCHED_SMS").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0).unwrap_or(SM_COUNT)
    })
}

// ---- counters (index into COUNT) ----
const LEGACY_TRANSITION: usize = 0;
const LEGACY_ALIASING: usize = 1;
const LEGACY_UAV_RESOURCE: usize = 2;
const LEGACY_UAV_GLOBAL: usize = 3;
const LEGACY_PUSHED_FOR_BUFFER: usize = 4;
const LEGACY_CALLS: usize = 5;
const ENH_CALLS: usize = 6;
const ENH_BUFFER_ENTRIES: usize = 7;
const ENH_TEXTURE_ENTRIES: usize = 8;
const ENH_GLOBAL_KEPT: usize = 9;
const ENH_DROPPED_BEFORE: usize = 10;
const ENH_DROPPED_AFTER: usize = 11;
const ENH_FULL: usize = 12;
const ENH_ANY_ACCESS: usize = 13;
const ENH_TEXTURE_REFUSED: usize = 14;
const TITLE_SYNC_CACHE: usize = 15;
const TITLE_SYNC_WAIT: usize = 16;
const LAYER_WAIT_COPY_BEFORE: usize = 17;
const LAYER_WAIT_COPY_BETWEEN: usize = 18;
const LAYER_WAIT_COPY_AFTER: usize = 19;
const LAYER_WAIT_DUMP: usize = 20;
const LAYER_WAIT_CLAMP: usize = 21;
const LIST_END_CLOSE: usize = 22;
const LIST_END_WRITE: usize = 23;
const LIST_END_RESET: usize = 24;
const DISPATCHES: usize = 25;
const DISPATCH_GROUPS: usize = 26;
const DISPATCH_WAVES: usize = 27;
const DISPATCH_TINY: usize = 28;
const DISPATCH_MESH: usize = 29;
const FUSION_ADJACENT: usize = 30;
const FUSION_CANDIDATES: usize = 31;
const FUSION_CONSUMER: usize = 32;
const NARROW_BUFFER_BARRIERS: usize = 33;
const NARROW_KEPT_GLOBAL: usize = 34;
// Per-resource dependency reconstruction (DC-SCHED-1 resume): each buffer
// barrier classified by the hazard it orders.
const DEP_BARRIERS: usize = 35;
const DEP_REQUIRED_HAZARD: usize = 36;
const DEP_REQUIRED_FLUSH: usize = 37;
const DEP_NARROWABLE: usize = 38;
const DEP_NO_WRITER: usize = 39;
const DEP_CONSUMER_READ: usize = 40;
const DEP_CONSUMER_WRITE: usize = 41;
// Completeness-gated proofs (DC-SCHED-1 restart 2): a REMOVABLE / mergeable /
// fusion-candidate verdict is proven only when the observer saw every view.
const FUSION_UNPROVEN: usize = 42;
const DISPATCH_TINY_COMPLETE: usize = 43;
const DEP_INCOMPLETE_WRITES: usize = 44;
const DEP_TEXTURE: usize = 45;
const DEP_GLOBAL_REQUIRED: usize = 46;
const DEP_GLOBAL_NARROWABLE: usize = 47;
const COUNTERS: usize = 48;

static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

/// Dispatch thread-group count buckets: 1, 2-8, 9-64, 65-512, 513-4096, >4096.
const BUCKETS: usize = 6;
static GROUP_BUCKET: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];

fn add(c: usize, n: u64) {
    COUNT[c].fetch_add(n, Relaxed);
}

/// The title's barrier entries by their four values (sync/access), so the
/// report can say how many order everything (SYNC_ALL) against a narrow
/// scope. Release-available while the census is on.
static PAIRS: Mutex<Option<HashMap<[u32; 4], u64>>> = Mutex::new(None);
/// Per program (first 16 hex digits of its hash): dispatches, tiny ones, waves,
/// and ones that consume the adjacent dispatch before them (a dependent chain).
static BY_HASH: Mutex<Option<HashMap<u64, [u64; 4]>>> = Mutex::new(None);

pub(crate) fn note_pair(sync: [u32; 2], access: [u32; 2]) {
    let mut pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner());
    *pairs.get_or_insert_with(Default::default).entry([sync[0], sync[1], access[0], access[1]]).or_insert(0) += 1;
}

// ---- per-list fusion tracking ----
/// The previous compute dispatch of a host list: its bound unordered-access
/// view keys and whether it may store, and whether a barrier or a draw has
/// come since (which breaks adjacency). Keyed by the host list's id; lists
/// record in parallel under defer-lists, so this is shared, not thread-local.
#[derive(Default)]
struct Last {
    /// The UAV view keys the previous dispatch bound (ranges and textures).
    keys: Vec<(u64, u64)>,
    stores: bool,
    /// Whether the observer saw every view the previous dispatch touches.
    complete: bool,
    /// A barrier or draw since the previous dispatch breaks adjacency.
    broken: bool,
    seen: bool,
}

static LAST: Mutex<Option<HashMap<u64, Last>>> = Mutex::new(None);

fn with_last(list: u64, f: impl FnOnce(&mut Last)) {
    let mut map = LAST.lock().unwrap_or_else(|e| e.into_inner());
    f(map.get_or_insert_with(Default::default).entry(list).or_default());
}

/// A barrier was recorded into host list `list`: breaks compute adjacency.
pub(crate) fn barrier_in(list: u64) {
    if !census_on() {
        return;
    }
    with_last(list, |l| l.broken = true);
}

/// A draw was recorded into host list `list`: breaks compute adjacency.
pub(crate) fn draw_in(list: u64) {
    if !census_on() {
        return;
    }
    with_last(list, |l| l.broken = true);
}

/// A host list ended (closed, cut at a write, or reset): drop its adjacency.
pub(crate) fn list_ended(list: u64) {
    if !census_on() {
        return;
    }
    if let Some(map) = LAST.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        map.remove(&list);
    }
}

// ---- per-resource dependency reconstruction ----
// A write to a title-address range by a host list, at a global sequence number,
// and whether a barrier has ordered it yet. A barrier naming a range that
// overlaps an UNORDERED write orders a real read-after-write / write-after-write
// hazard (REQUIRED); a barrier with no such write orders nothing this observer
// can see (NARROWABLE). The keys are the title-address ranges `crate::draw`
// `census_uav_keys` and `crate::barriers` `name_buffer` both derive from
// `resource::buffer_bytes`, so a dispatch's bound buffer and a barrier naming
// that buffer meet in the same namespace. Host-range and heap-indexed views are
// not seen (the same upper-bound caveat as the fusion count): NARROWABLE means
// "no hazard SEEN by this observer", not "proven safe" — the narrowing change is
// gated by the fed-heap uniqueness proof, the differential test and MAX's sheet,
// not by this tally alone. `DEP_NO_WRITER` is the reachability diagnostic: how
// many barriers had no tracked writer at all (a vacuous tracker would show all).
struct WriteEv {
    start: u64,
    end: u64,
    list: u64,
    seq: u64,
    ordered: bool,
    /// Whether the writing dispatch's views were fully seen (a complete write
    /// proves the hazard; an incomplete one may hide writes the observer missed).
    complete: bool,
}
/// A classified barrier awaiting its next consumer (the reader/writer that
/// follows it on the same range), for the per-barrier sample lines.
struct BarrierEv {
    start: u64,
    end: u64,
    list: u64,
    seq: u64,
    /// 0 NARROWABLE, 1 REQUIRED (hazard), 2 REQUIRED (console flush).
    class: u8,
    writer: Option<(u64, u64)>,
    consumer: Option<(u64, u64, bool)>,
}
static SEQ: AtomicU64 = AtomicU64::new(0);
static WRITES: Mutex<Option<Vec<WriteEv>>> = Mutex::new(None);
static BARRIERS: Mutex<Option<Vec<BarrierEv>>> = Mutex::new(None);
/// Bounded per-period logs (census only); oldest dropped past the cap.
const DEP_CAP: usize = 8192;

fn ranges_meet(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// Record a dispatch's writes (buffer ranges and texture keys) and resolve the
/// next consumer of any pending barrier on the same resource. `complete` says
/// whether the observer saw every view the dispatch touches; an incomplete
/// storing dispatch is counted so a no-hazard verdict is never read as proven
/// while writes may be hidden. Called from `dispatch_counted` (census on).
fn note_dispatch_writes(list: u64, keys: &[(u64, u64)], stores: bool, complete: bool) {
    let seq = SEQ.fetch_add(1, Relaxed) + 1;
    if stores {
        if !complete {
            add(DEP_INCOMPLETE_WRITES, 1);
        }
        let mut w = WRITES.lock().unwrap_or_else(|e| e.into_inner());
        let v = w.get_or_insert_with(Vec::new);
        for &(start, end) in keys {
            // end > start: a buffer range; end == 0: a texture key (start = resource).
            if v.len() >= DEP_CAP {
                v.remove(0);
            }
            v.push(WriteEv { start, end, list, seq, ordered: false, complete });
        }
    }
    // The first dispatch touching a pending barrier's resource is its consumer.
    let mut b = BARRIERS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(v) = b.as_mut() {
        for bev in v.iter_mut() {
            if bev.consumer.is_none() && keys.iter().any(|&k| meets((bev.start, bev.end), k)) {
                bev.consumer = Some((list, seq, stores));
                add(if stores { DEP_CONSUMER_WRITE } else { DEP_CONSUMER_READ }, 1);
            }
        }
    }
}

/// Classify one buffer barrier naming title-address range `[start, end)`:
/// REQUIRED if it overlaps an unordered write (a RAW/WAW was seen), else
/// NARROWABLE (no hazard seen). The core, without the switch gate (the test
/// exercises it); marks the writes it orders.
fn classify_buffer_range(list: u64, start: u64, end: u64) {
    if end <= start {
        return;
    }
    let seq = SEQ.fetch_add(1, Relaxed) + 1;
    let mut writer: Option<(u64, u64)> = None;
    let mut hazard = false;
    {
        let mut w = WRITES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = w.as_mut() {
            for we in v.iter_mut() {
                if !we.ordered && ranges_meet((start, end), (we.start, we.end)) {
                    hazard = true;
                    if writer.map_or(true, |(_, s)| we.seq > s) {
                        writer = Some((we.list, we.seq));
                    }
                    we.ordered = true;
                }
            }
        }
    }
    add(DEP_BARRIERS, 1);
    if hazard {
        add(DEP_REQUIRED_HAZARD, 1);
    } else {
        add(DEP_NARROWABLE, 1);
        if writer.is_none() {
            add(DEP_NO_WRITER, 1);
        }
    }
    let mut b = BARRIERS.lock().unwrap_or_else(|e| e.into_inner());
    let v = b.get_or_insert_with(Vec::new);
    if v.len() >= DEP_CAP {
        v.remove(0);
    }
    v.push(BarrierEv { start, end, list, seq, class: u8::from(hazard), writer, consumer: None });
}

/// Buffer barriers of a title call, by the title-address ranges they name
/// (`crate::barriers` `title_groups`). Census only.
pub(crate) fn classify_buffer_barriers(list: u64, ranges: &[(u64, u64)]) {
    if !census_on() {
        return;
    }
    for &(start, end) in ranges {
        classify_buffer_range(list, start, end);
    }
}

/// A console flush the title relies on (cache-flush 0x418 / wait 0x420): a
/// global ordering point, REQUIRED by its KIT rule (GX-A5), orders every
/// pending write. Census only.
pub(crate) fn classify_flush(list: u64) {
    if !census_on() {
        return;
    }
    add(DEP_BARRIERS, 1);
    add(DEP_REQUIRED_FLUSH, 1);
    let mut w = WRITES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(v) = w.as_mut() {
        for we in v.iter_mut() {
            we.ordered = true;
        }
    }
    let _ = list;
}

/// A texture barrier naming host texture `resource`: REQUIRED — it transitions
/// the texture's layout, a resource-state change the next pass's access relies
/// on (KIT resource-state contract), independent of any access hazard. The
/// texture's last writer and next consumer are still reconstructed (the access
/// edge). Covers the enhanced TEXTURE entries and the legacy transitions mapped
/// to them (`crate::barriers` `title_transition`). Census only.
pub(crate) fn classify_texture_barrier(list: u64, resource: u64) {
    if !census_on() {
        return;
    }
    classify_texture_counted(list, resource);
}

fn classify_texture_counted(list: u64, resource: u64) {
    let seq = SEQ.fetch_add(1, Relaxed) + 1;
    let mut writer: Option<(u64, u64)> = None;
    {
        let mut w = WRITES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = w.as_mut() {
            for we in v.iter_mut() {
                if !we.ordered && we.end == 0 && we.start == resource {
                    if writer.map_or(true, |(_, s)| we.seq > s) {
                        writer = Some((we.list, we.seq));
                    }
                    we.ordered = true;
                }
            }
        }
    }
    add(DEP_BARRIERS, 1);
    add(DEP_TEXTURE, 1);
    let mut b = BARRIERS.lock().unwrap_or_else(|e| e.into_inner());
    let v = b.get_or_insert_with(Vec::new);
    if v.len() >= DEP_CAP {
        v.remove(0);
    }
    v.push(BarrierEv { start: resource, end: 0, list, seq, class: 1, writer, consumer: None });
}

/// A global barrier (a kept buffer entry that stayed global, a FULL, or a legacy
/// global UAV): orders EVERY resource. REQUIRED if any unordered write is
/// pending (a hazard on some resource), else NARROWABLE (no hazard seen). Marks
/// every pending write ordered. Not logged as a range edge (its consumer is
/// everything). Census only.
pub(crate) fn classify_global_barrier(list: u64) {
    if !census_on() {
        return;
    }
    classify_global_counted(list);
}

fn classify_global_counted(list: u64) {
    let seq = SEQ.fetch_add(1, Relaxed) + 1;
    let mut hazard = false;
    {
        let mut w = WRITES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = w.as_mut() {
            for we in v.iter_mut() {
                if !we.ordered {
                    hazard = true;
                    we.ordered = true;
                }
            }
        }
    }
    add(DEP_BARRIERS, 1);
    add(if hazard { DEP_GLOBAL_REQUIRED } else { DEP_GLOBAL_NARROWABLE }, 1);
    let _ = (list, seq);
}

// ---- hooks (each one relaxed load + branch when the census is off) ----

/// One legacy `ResourceBarrier` entry by its kind (0 transition, 1 aliasing,
/// 2 UAV), and whether a UAV entry names no resource (a global UAV).
pub(crate) fn legacy_barrier(kind: u32, uav_global: bool) {
    if !census_on() {
        return;
    }
    match kind {
        0 => add(LEGACY_TRANSITION, 1),
        1 => add(LEGACY_ALIASING, 1),
        2 => add(if uav_global { LEGACY_UAV_GLOBAL } else { LEGACY_UAV_RESOURCE }, 1),
        _ => {}
    }
}

/// A legacy `ResourceBarrier` call, and the one global UAV barrier it pushed
/// because an entry named a buffer (`crate::list` `barrier`).
pub(crate) fn legacy_call(pushed_for_buffer: bool) {
    if !census_on() {
        return;
    }
    add(LEGACY_CALLS, 1);
    if pushed_for_buffer {
        add(LEGACY_PUSHED_FOR_BUFFER, 1);
    }
}

/// One enhanced `Barrier` call's tally (`crate::barriers` `read`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn enhanced_call(
    buffer_entries: u64,
    texture_entries: u64,
    global_kept: u64,
    dropped_before: u64,
    dropped_after: u64,
    full: u64,
    any_access: u64,
    texture_refused: u64,
) {
    if !census_on() {
        return;
    }
    add(ENH_CALLS, 1);
    add(ENH_BUFFER_ENTRIES, buffer_entries);
    add(ENH_TEXTURE_ENTRIES, texture_entries);
    add(ENH_GLOBAL_KEPT, global_kept);
    add(ENH_DROPPED_BEFORE, dropped_before);
    add(ENH_DROPPED_AFTER, dropped_after);
    add(ENH_FULL, full);
    add(ENH_ANY_ACCESS, any_access);
    add(ENH_TEXTURE_REFUSED, texture_refused);
}

/// The title's own cache-flush (`cache`, pipeline sync 0x418) or wait for
/// earlier work (`!cache`, 0x420).
pub(crate) fn title_sync(cache: bool) {
    if !census_on() {
        return;
    }
    add(if cache { TITLE_SYNC_CACHE } else { TITLE_SYNC_WAIT }, 1);
}

/// One of the layer's own waits (`crate::barriers` `Wait`), by site.
pub(crate) fn layer_wait(site: usize) {
    if !census_on() {
        return;
    }
    let c = match site {
        16 => LAYER_WAIT_COPY_BEFORE,
        17 => LAYER_WAIT_COPY_BETWEEN,
        18 => LAYER_WAIT_COPY_AFTER,
        19 => LAYER_WAIT_DUMP,
        24 => LAYER_WAIT_CLAMP,
        _ => return,
    };
    add(c, 1);
}

/// A command list ended, by why: an explicit `Close`, a cut at a
/// bottom-of-pipe value write a queue waits for, or a `Reset`.
pub(crate) fn list_end(reason: ListEnd) {
    if !census_on() {
        return;
    }
    add(
        match reason {
            ListEnd::Close => LIST_END_CLOSE,
            ListEnd::Write => LIST_END_WRITE,
            ListEnd::Reset => LIST_END_RESET,
        },
        1,
    );
}

#[derive(Clone, Copy)]
pub(crate) enum ListEnd {
    Close,
    Write,
    Reset,
}

/// One compute dispatch of `groups` thread groups, each of `group_threads`
/// threads, into host list `list`, binding the unordered-access view `keys`
/// (each `(start, end)` range or `(texture, 0)`), possibly storing (`stores`),
/// and whether the observer saw every view (`complete`). Counts the size
/// histogram, the tiny dispatches (and the complete, mergeable-visible ones),
/// and the fusion verdicts: a consumer (a seen UAV overlap = REQUIRED ordering)
/// or, when disjoint, a PROVEN removable candidate (both complete) vs an
/// unproven upper bound (either incomplete).
pub(crate) fn dispatch(list: u64, hash: u64, groups: u64, group_threads: u64, keys: &[(u64, u64)], stores: bool, complete: bool) {
    if !census_on() {
        return;
    }
    let chained = dispatch_counted(list, groups, group_threads, keys, stores, complete);
    let waves = groups.saturating_mul(group_threads.div_ceil(WAVE).max(1));
    let mut by = BY_HASH.lock().unwrap_or_else(|e| e.into_inner());
    let e = by.get_or_insert_with(HashMap::new).entry(hash).or_insert([0; 4]);
    e[0] += 1;
    e[1] += u64::from(waves < sms());
    e[2] += waves;
    e[3] += u64::from(chained);
}

/// The dispatch counting core, without the switch gate (the test exercises it).
fn dispatch_counted(list: u64, groups: u64, group_threads: u64, keys: &[(u64, u64)], stores: bool, complete: bool) -> bool {
    add(DISPATCHES, 1);
    add(DISPATCH_GROUPS, groups);
    let waves_per_group = group_threads.div_ceil(WAVE).max(1);
    let waves = groups.saturating_mul(waves_per_group);
    add(DISPATCH_WAVES, waves);
    if waves < sms() {
        add(DISPATCH_TINY, 1);
        if complete {
            add(DISPATCH_TINY_COMPLETE, 1);
        }
    }
    let bucket = match groups {
        0 | 1 => 0,
        2..=8 => 1,
        9..=64 => 2,
        65..=512 => 3,
        513..=4096 => 4,
        _ => 5,
    };
    GROUP_BUCKET[bucket].fetch_add(1, Relaxed);

    // Fusion: adjacent compute dispatches in this list with no barrier or draw
    // between. A seen UAV overlap is a consumer (REQUIRED ordering, sound even
    // if the observer is incomplete — a hazard seen is a hazard). Disjoint is a
    // removable candidate ONLY when both dispatches' views were fully seen
    // (complete); otherwise it is an unproven upper bound (a hidden view may be
    // the consumer).
    let mut chained = false;
    with_last(list, |l| {
        if l.seen && !l.broken {
            add(FUSION_ADJACENT, 1);
            let consumer = l.stores && keys.iter().any(|k| l.keys.iter().any(|b| meets(*b, *k)));
            chained = consumer;
            if consumer {
                add(FUSION_CONSUMER, 1);
            } else if l.complete && complete {
                add(FUSION_CANDIDATES, 1);
            } else {
                add(FUSION_UNPROVEN, 1);
            }
        }
        l.keys.clear();
        l.keys.extend_from_slice(keys);
        l.stores = stores;
        l.complete = complete;
        l.broken = false;
        l.seen = true;
    });

    // Per-resource dependency reconstruction: log this dispatch's writes and
    // resolve the next consumer of any pending barrier on the same resource.
    note_dispatch_writes(list, keys, stores, complete);
    chained
}

/// A mesh dispatch (counted apart; its groups are mesh groups, not compute).
pub(crate) fn mesh_dispatch() {
    if !census_on() {
        return;
    }
    add(DISPATCH_MESH, 1);
}

/// Whether two view keys overlap (a range meets a range, or the same
/// texture). Mirrors `crate::draw` `ViewKey::meets` for the census's keys.
fn meets(a: (u64, u64), b: (u64, u64)) -> bool {
    // A texture key is (resource, 0); a range is (start, end) with end>start.
    // The two namespaces never meet (mirrors `crate::draw` `ViewKey::meets`).
    match (a.1 == 0, b.1 == 0) {
        (true, true) => a.0 == b.0,
        (false, false) => a.0 < b.1 && b.0 < a.1,
        _ => false,
    }
}

/// The narrowing tally (`crate::barriers`): buffer entries named as resource
/// barriers against those kept global.
pub(crate) fn narrow(named: u64, buffer_entries: u64) {
    if !census_on() {
        return;
    }
    add(NARROW_BUFFER_BARRIERS, named);
    add(NARROW_KEPT_GLOBAL, buffer_entries.saturating_sub(named));
}

fn sync_name(v: u32) -> String {
    const NAMES: [(u32, &str); 12] = [
        (0x1, "ALL"), (0x4, "INDEX_INPUT"), (0x8, "VERTEX"), (0x10, "PIXEL"),
        (0x20, "DEPTH"), (0x40, "RT"), (0x80, "COMPUTE"), (0x100, "RAYTRACING"),
        (0x200, "COPY"), (0x400, "RESOLVE"), (0x800, "EXEC_INDIRECT"), (0x1000, "ALL_SHADING"),
    ];
    if v == 0 {
        return "NONE".to_owned();
    }
    let mut parts: Vec<&str> = NAMES.iter().filter(|(b, _)| v & b != 0).map(|(_, n)| *n).collect();
    let known: u32 = NAMES.iter().map(|(b, _)| b).fold(0, |a, b| a | b);
    if v & !known != 0 {
        parts.push("other");
    }
    if parts.is_empty() { format!("{v:#x}") } else { parts.join("|") }
}

fn access_name(v: u32) -> String {
    const NAMES: [(u32, &str); 8] = [
        (0x10, "UAV"), (0x80, "SRV"), (0x200, "INDIRECT"), (0x400, "COPY_DEST"),
        (0x800, "COPY_SOURCE"), (0x20, "DS_WRITE"), (0x40, "DS_READ"), (0x8, "RT"),
    ];
    if v == 0 {
        return "COMMON".to_owned();
    }
    if v == 0x8000_0000 {
        return "NO_ACCESS".to_owned();
    }
    let parts: Vec<&str> = NAMES.iter().filter(|(b, _)| v & b != 0).map(|(_, n)| *n).collect();
    if parts.is_empty() { format!("{v:#x}") } else { parts.join("|") }
}

/// The per-frame census lines (INFO, so a release build prints them). Called
/// from the frame report (`crate::host`) with the frames of the period.
pub(crate) fn report(frames: f64) {
    if !census_on() || frames <= 0.0 {
        return;
    }
    let c: Vec<f64> = COUNT.iter().map(|a| a.swap(0, Relaxed) as f64 / frames).collect();
    let buckets: Vec<f64> = GROUP_BUCKET.iter().map(|a| a.swap(0, Relaxed) as f64 / frames).collect();
    let pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let per = |n: usize| c[n];
    if let Some(by) = BY_HASH.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let mut rows: Vec<_> = by.into_iter().collect();
        rows.sort_by(|a, b| b.1[1].cmp(&a.1[1]).then(b.1[0].cmp(&a.1[0])));
        let total_tiny: u64 = rows.iter().map(|r| r.1[1]).sum();
        let top: Vec<String> = rows
            .iter()
            .take(30)
            .map(|(h, v)| {
                format!(
                    "{h:016x} {:.1}/{:.1} tiny, {:.0} waves avg, {:.1} chained",
                    v[1] as f64 / frames,
                    v[0] as f64 / frames,
                    v[2] as f64 / v[0].max(1) as f64,
                    v[3] as f64 / frames
                )
            })
            .collect();
        tracing::info!(
            "SCHED CENSUS tiny dispatches by program (per frame; tiny/all, average waves, consuming the dispatch \
             before): {} programs, {:.1} tiny in all; most: {}",
            rows.len(),
            total_tiny as f64 / frames,
            top.join("; ")
        );
    }

    tracing::info!(
        "SCHED CENSUS on (per frame): legacy ResourceBarrier {:.1} calls [transition {:.1}, aliasing {:.1}, \
         resource-UAV {:.1}, global-UAV {:.1}, pushed-global-for-buffer {:.1}]; enhanced Barrier {:.1} calls \
         [buffer entries {:.1}, texture entries {:.1}, global kept {:.1}, dropped SyncBefore NONE {:.1} / \
         SyncAfter NONE {:.1}, made-full {:.1}, given-any-access {:.1}, texture refused {:.1}]",
        per(LEGACY_CALLS), per(LEGACY_TRANSITION), per(LEGACY_ALIASING), per(LEGACY_UAV_RESOURCE),
        per(LEGACY_UAV_GLOBAL), per(LEGACY_PUSHED_FOR_BUFFER), per(ENH_CALLS), per(ENH_BUFFER_ENTRIES),
        per(ENH_TEXTURE_ENTRIES), per(ENH_GLOBAL_KEPT), per(ENH_DROPPED_BEFORE), per(ENH_DROPPED_AFTER),
        per(ENH_FULL), per(ENH_ANY_ACCESS), per(ENH_TEXTURE_REFUSED),
    );
    tracing::info!(
        "SCHED CENSUS syncs (per frame): title cache-flush 0x418 {:.1}, title wait 0x420 {:.1}; layer's own waits: \
         copy-before {:.1}, copy-between {:.1}, copy-after {:.1}, dump {:.1}, clamp-after {:.1}",
        per(TITLE_SYNC_CACHE), per(TITLE_SYNC_WAIT), per(LAYER_WAIT_COPY_BEFORE), per(LAYER_WAIT_COPY_BETWEEN),
        per(LAYER_WAIT_COPY_AFTER), per(LAYER_WAIT_DUMP), per(LAYER_WAIT_CLAMP),
    );
    tracing::info!(
        "SCHED CENSUS list ends (per frame): Close {:.1}, cut-at-value-write {:.1}, Reset {:.1}",
        per(LIST_END_CLOSE), per(LIST_END_WRITE), per(LIST_END_RESET),
    );
    tracing::info!(
        "SCHED CENSUS dispatches (per frame): {:.1} compute ({:.1} groups, {:.1} waves), {:.1} tiny (< {} waves = \
         one wave/SM over {} SMs) of which {:.1} complete-visible (mergeable population), {:.1} mesh; groups by bucket \
         [1: {:.1}, 2-8: {:.1}, 9-64: {:.1}, 65-512: {:.1}, 513-4096: {:.1}, >4096: {:.1}]",
        per(DISPATCHES), per(DISPATCH_GROUPS), per(DISPATCH_WAVES), per(DISPATCH_TINY), sms(), sms(),
        per(DISPATCH_TINY_COMPLETE), per(DISPATCH_MESH), buckets[0], buckets[1], buckets[2], buckets[3], buckets[4], buckets[5],
    );
    tracing::info!(
        "SCHED CENSUS fusion (per frame): {:.1} adjacent compute pairs (no barrier/draw between), {:.1} REQUIRED \
         consumer (a seen UAV overlap = RAW/WAW), {:.1} PROVEN removable candidates (disjoint UAV, both complete), \
         {:.1} unproven (disjoint but observer incomplete: upper bound)",
        per(FUSION_ADJACENT), per(FUSION_CONSUMER), per(FUSION_CANDIDATES), per(FUSION_UNPROVEN),
    );
    let barriers = per(DEP_BARRIERS);
    let no_consumer = (barriers - per(DEP_CONSUMER_READ) - per(DEP_CONSUMER_WRITE)).max(0.0);
    tracing::info!(
        "SCHED CENSUS deps (per frame): {:.1} barriers classified: buffer {:.1} REQUIRED (RAW/WAW seen) / {:.1} \
         NARROWABLE (no hazard seen); texture {:.1} REQUIRED (layout transition KIT); global {:.1} REQUIRED (pending \
         write) / {:.1} NARROWABLE; console flush {:.1} REQUIRED (GX-A5). Observer: {:.1} incomplete storing dispatches \
         (a NARROWABLE/no-hazard verdict is proven only when this is 0), {:.1} barriers had no tracked writer; \
         next consumer: {:.1} read, {:.1} write, {:.1} none seen",
        barriers, per(DEP_REQUIRED_HAZARD), per(DEP_NARROWABLE), per(DEP_TEXTURE),
        per(DEP_GLOBAL_REQUIRED), per(DEP_GLOBAL_NARROWABLE), per(DEP_REQUIRED_FLUSH),
        per(DEP_INCOMPLETE_WRITES), per(DEP_NO_WRITER), per(DEP_CONSUMER_READ), per(DEP_CONSUMER_WRITE), no_consumer,
    );
    // A few per-resource edges (range, last writer list@seq, next consumer
    // list@seq kind, class) so the reconstruction is inspectable, not just counted.
    {
        let b = BARRIERS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = b.as_ref() {
            let samples: Vec<String> = v
                .iter()
                .filter(|e| e.class == 1)
                .take(6)
                .map(|e| {
                    let w = e.writer.map_or("none".to_owned(), |(l, s)| format!("list{l}@{s}"));
                    let c = e.consumer.map_or("none".to_owned(), |(l, s, wr)| {
                        format!("list{l}@{s} {}", if wr { "write" } else { "read" })
                    });
                    format!("barrier list{}@{} [{:#x},{:#x}) writer {w} -> consumer {c}", e.list, e.seq, e.start, e.end)
                })
                .collect();
            if !samples.is_empty() {
                tracing::info!("SCHED CENSUS deps sample REQUIRED edges: {}", samples.join("; "));
            }
        }
    }
    // Per-period logs reset with the counters.
    WRITES.lock().unwrap_or_else(|e| e.into_inner()).take();
    BARRIERS.lock().unwrap_or_else(|e| e.into_inner()).take();
    if per(NARROW_BUFFER_BARRIERS) + per(NARROW_KEPT_GLOBAL) > 0.0 {
        tracing::info!(
            "SCHED CENSUS narrow (per frame): {:.1} buffer entries named as resource barriers, {:.1} stayed global \
             or dropped (not fed-heap / not uniquely nameable / SyncBefore-After NONE)",
            per(NARROW_BUFFER_BARRIERS), per(NARROW_KEPT_GLOBAL),
        );
    }
    let mut pairs: Vec<([u32; 4], u64)> = pairs.into_iter().collect();
    pairs.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    let all = pairs.len();
    let top: Vec<String> = pairs
        .iter()
        .take(10)
        .map(|(v, n)| {
            format!("sync {}>{} access {}>{} {:.1}", sync_name(v[0]), sync_name(v[1]), access_name(v[2]), access_name(v[3]), *n as f64 / frames)
        })
        .collect();
    tracing::info!(
        "SCHED CENSUS title barrier entries by values, ten most frequent of {all}: {}",
        top.join(", ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_dispatch_is_below_one_wave_per_sm() {
        // 84 SMs: a dispatch of 1 group of 32 threads is 1 wave -> tiny.
        // 84 groups of 32 threads is 84 waves -> not tiny.
        assert!(1 * 32u64.div_ceil(WAVE) < SM_COUNT);
        assert!(84 * 32u64.div_ceil(WAVE) >= SM_COUNT);
        // A group of 64 threads is 2 waves; 42 groups = 84 waves -> not tiny.
        assert_eq!(64u64.div_ceil(WAVE), 2);
        assert!(42 * 2 >= SM_COUNT);
        assert!(41 * 2 < SM_COUNT);
    }

    #[test]
    fn view_keys_meet_by_range_and_texture() {
        assert!(meets((100, 200), (150, 250)));
        assert!(!meets((100, 200), (200, 300)));
        assert!(meets((0x1234, 0), (0x1234, 0)));
        assert!(!meets((0x1234, 0), (0x5678, 0)));
        // A texture key never overlaps a range.
        assert!(!meets((0x1234, 0), (0x1234, 0x1300)));
    }

    #[test]
    fn fusion_candidate_needs_disjoint_uav_and_no_break() {
        // Two adjacent dispatches with disjoint UAVs and no barrier between
        // are a fusion candidate; a shared UAV is a consumer; a barrier
        // between breaks adjacency. Counters are global, so read deltas.
        let list = 0xF00Du64;
        if let Some(m) = LAST.lock().unwrap().as_mut() {
            m.remove(&list);
        }
        let cand0 = COUNT[FUSION_CANDIDATES].load(Relaxed);
        let cons0 = COUNT[FUSION_CONSUMER].load(Relaxed);
        let adj0 = COUNT[FUSION_ADJACENT].load(Relaxed);
        let unp0 = COUNT[FUSION_UNPROVEN].load(Relaxed);
        dispatch_counted(list, 4, 64, &[(100, 200)], true, true);
        dispatch_counted(list, 4, 64, &[(300, 400)], true, true); // disjoint + complete -> proven candidate
        assert_eq!(COUNT[FUSION_CANDIDATES].load(Relaxed) - cand0, 1);
        with_last(list, |l| l.broken = true); // a barrier between
        dispatch_counted(list, 4, 64, &[(500, 600)], true, true); // broken -> not adjacent
        assert_eq!(COUNT[FUSION_ADJACENT].load(Relaxed) - adj0, 1);
        dispatch_counted(list, 4, 64, &[(500, 600)], true, true); // shared with previous -> consumer
        assert_eq!(COUNT[FUSION_CONSUMER].load(Relaxed) - cons0, 1);
        assert_eq!(COUNT[FUSION_ADJACENT].load(Relaxed) - adj0, 2);
        // Completeness gate: disjoint but the second dispatch's views incomplete
        // -> UNPROVEN (upper bound), never a proven removable candidate.
        with_last(list, |l| l.broken = true);
        dispatch_counted(list, 4, 64, &[(700, 800)], true, true);
        dispatch_counted(list, 4, 64, &[(900, 1000)], true, false); // disjoint, incomplete
        assert_eq!(COUNT[FUSION_UNPROVEN].load(Relaxed) - unp0, 1, "incomplete observer must not prove removable");
        assert_eq!(COUNT[FUSION_CANDIDATES].load(Relaxed) - cand0, 1, "no extra proven candidate from the incomplete pair");
        if let Some(m) = LAST.lock().unwrap().as_mut() {
            m.remove(&list);
        }
    }

    #[test]
    fn planted_raw_is_required_and_no_hazard_is_narrowable() {
        // Per-resource dependency reconstruction across barrier kinds. Uses the
        // hazard cores directly (NOT `dispatch_counted`) so it never touches the
        // global fusion counters the fusion test asserts deltas on; unique
        // ranges/resources so parallel tests never meet them; counter deltas.
        // One sequential test for buffer + texture + global so the shared DEP
        // counters are not raced by a second classifying test.
        let list = 0x00DE_9000u64;
        let r = (0x9000_0000u64, 0x9000_0100u64);
        let req0 = COUNT[DEP_REQUIRED_HAZARD].load(Relaxed);
        let nar0 = COUNT[DEP_NARROWABLE].load(Relaxed);
        let nw0 = COUNT[DEP_NO_WRITER].load(Relaxed);
        let cr0 = COUNT[DEP_CONSUMER_READ].load(Relaxed);
        // Plant a write to r, then a buffer barrier naming r: RAW seen -> REQUIRED.
        note_dispatch_writes(list, &[r], true, true);
        classify_buffer_range(list, r.0, r.1);
        assert_eq!(COUNT[DEP_REQUIRED_HAZARD].load(Relaxed) - req0, 1, "planted RAW must be REQUIRED");
        assert_eq!(COUNT[DEP_NO_WRITER].load(Relaxed) - nw0, 0, "the tracker saw the planted write (reachability)");
        // The next reader of r is the barrier's consumer.
        note_dispatch_writes(list, &[r], false, true);
        assert_eq!(COUNT[DEP_CONSUMER_READ].load(Relaxed) - cr0, 1, "the next reader is the consumer");
        // Negative control: a buffer barrier on a range with no write -> NARROWABLE.
        let empty = (0x9000_2000u64, 0x9000_2100u64);
        classify_buffer_range(list, empty.0, empty.1);
        assert_eq!(COUNT[DEP_NARROWABLE].load(Relaxed) - nar0, 1, "no hazard seen -> NARROWABLE");
        assert_eq!(COUNT[DEP_NO_WRITER].load(Relaxed) - nw0, 1, "no tracked writer counted");

        // Texture barrier: REQUIRED (layout transition, KIT) and its texture's
        // write->read edge reconstructed. Unique texture resource.
        let tex = 0x00DE_7000u64;
        let tex0 = COUNT[DEP_TEXTURE].load(Relaxed);
        let tcr0 = COUNT[DEP_CONSUMER_READ].load(Relaxed);
        note_dispatch_writes(list, &[(tex, 0)], true, true); // a write to the texture
        classify_texture_counted(list, tex);
        assert_eq!(COUNT[DEP_TEXTURE].load(Relaxed) - tex0, 1, "texture barrier classified REQUIRED");
        note_dispatch_writes(list, &[(tex, 0)], false, true); // the next reader
        assert_eq!(COUNT[DEP_CONSUMER_READ].load(Relaxed) - tcr0, 1, "texture's next reader is its consumer");

        // Global barrier: REQUIRED when a write is pending, NARROWABLE when none.
        let greq0 = COUNT[DEP_GLOBAL_REQUIRED].load(Relaxed);
        let gnar0 = COUNT[DEP_GLOBAL_NARROWABLE].load(Relaxed);
        note_dispatch_writes(list, &[(0x9000_3000u64, 0x9000_3100u64)], true, true);
        classify_global_counted(list); // a pending write exists -> REQUIRED
        assert_eq!(COUNT[DEP_GLOBAL_REQUIRED].load(Relaxed) - greq0, 1, "global barrier with a pending write is REQUIRED");
        classify_global_counted(list); // the write was ordered -> no hazard -> NARROWABLE
        assert_eq!(COUNT[DEP_GLOBAL_NARROWABLE].load(Relaxed) - gnar0, 1, "global barrier with no pending write is NARROWABLE");
    }
}