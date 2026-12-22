//! STREAM-HELP-1: the helper keeps up with streaming while driving.
//!
//! The user's driving run 12-11 14:1x (rc.4 + CPU-HELP-2, `LARP_CPU_HELP=1`,
//! budget auto) measured: stream ahead 314,697 candidates, of them 13,159
//! made ahead (4%), 100,080 refused by the 4,096-item queue and 78,056 by the
//! 2 s back-off after a frame over 100 ms; 23,745 title textures got their
//! host copy at first use on a title thread without ever being named ahead
//! (14.5 s of title-thread time, ~65 a second from the first minutes of
//! driving on); a >1 s freeze at 14:13 (a list worker waited in `hosted` for
//! the texture lock the helper's texture thread held, at lowest priority,
//! inside the driver's create, while the title's submit waited for that
//! worker), and two at 14:17 (a list worker inside a synchronous write of
//! the log to its file under paging, holding stderr's lock; the title's
//! present thread waiting for it: `larp_core::logging`, `LARP_LOG_ASYNC`).
//!
//! Each change has its own switch, all default off (the old path), all under
//! the master `LARP_CPU_HELP=1`:
//!
//! - `LARP_STREAM_QUEUE=1`: the stream class runs on a thread of its own
//!   (`larp-cpu-help-stream`), not inside the shared per-frame budget (0-5 ms
//!   with auto, 0 after every frame over 100 ms), from a queue without an
//!   item cap but with a byte cap (`LARP_STREAM_QUEUE_MB`, default 1024, an
//!   upper estimate of the textures' bytes), and a texture already queued is
//!   not queued again. The queue's items and estimated MB now and at their
//!   peak are on the summary line.
//! - `LARP_STREAM_BACKOFF=floor`: the stream class no longer backs off after
//!   a frame over 100 ms (the streaming bursts are those frames); it stops
//!   only under the RAM floor `LARP_STREAM_FLOOR_MB` (default the memory
//!   class's mark) and goes again over the floor plus 1024 MB, each change a
//!   line with the available MB. The speculative classes (pipelines ahead,
//!   the driver cache) keep the auto budget's back-off.
//! - `LARP_STREAM_NAME=create,view,map` (any of them; `1` = all three;
//!   `count` = measured, nothing queued): a title texture is named to the
//!   texture class (CPU-HELP-2's thread) at its creation, at the first view
//!   the title writes of it while it has no host copy, or at its first Map,
//!   not only at a list call. The clock of each signal, of the list call and
//!   of the last DirectStorage read that landed in its memory is kept per
//!   texture and at its first use the margin of each is counted (count,
//!   average, shortest, by size class), with the first uses no signal came
//!   before; the title-thread first uses are counted by their call site.
//! - `LARP_STREAM_BOOST=1`: the helper's texture and stream threads make a
//!   copy at normal priority (raised for the making, lowered after): a
//!   first use waiting for a copy the helper is making is not left behind a
//!   lowest-priority thread (14:13).
//! - `LARP_STREAM_MEM=count|1`: a line every 5 s of what grows while
//!   driving: available RAM, system hard reads/s, the process's private and
//!   working set, the layer's pools in the PC's memory and on the card, the
//!   kept mip textures, host copies of title textures, graphics pipelines
//!   kept, the helper's queues, each with its change over 5 s and over the
//!   last minute (the largest growers named). With `1`, paging (system hard
//!   reads/s over `LARP_STREAM_MEM_READS`, default 10000, with available RAM
//!   under `LARP_STREAM_MEM_MB`, default 1024; 4096 before STREAM-HELP-2,
//!   which on a PC whose other programs leave 2-5 GB available held the
//!   relief through most of play-stream2's driving on other programs' reads)
//!   gives back what the memory
//!   class gives back (kept arena pages, pipeline retention paused, the
//!   driver-cache touch stopped) without waiting for the low mark, held until
//!   paging stays under half the threshold for 10 s.
//! - `LARP_STREAM_TRIM=mips,chunks,spares` (any of them; `1` = all three;
//!   `count` = measured, nothing given back): at the same paging (reads over
//!   `LARP_STREAM_MEM_READS` with available RAM under `LARP_STREAM_MEM_MB`)
//!   gives back sooner what of ours is held for reuse and not in use:
//!   `mips` the kept mip textures (`crate::mips`' store, least recently kept
//!   first, down to `LARP_STREAM_TRIM_MIPS_MB`, default 0, and held under it
//!   while paging lasts), `chunks` the mapped chunks of ray tracing's
//!   structure memory, positions' pool and streamed geometry's buffers that
//!   no structure or piece uses (`crate::sparse`: unmapped at the next
//!   submission instead of after 2 s idle, and at once while paging lasts),
//!   `spares` the empty heaps kept as each kind's spare (`crate::heaps`:
//!   those unused for 2 s are released now; the one-spare rule stays while
//!   paging lasts, STREAM-HELP-2: keeping none made a 128 MiB heap at the
//!   boundary of the buffers made every frame, 173 heaps released in one
//!   minute of play-stream2; three of the four kinds lie in the PC's memory). Each trim is a line with what each gave back; the
//!   5 s line carries their totals. Lifted when paging stays under half its
//!   threshold for 10 s.

use super::*;
use std::collections::BTreeSet;

// ---------------------------------------------------------------------------
// Switches.
// ---------------------------------------------------------------------------

/// What `LARP_STREAM_NAME` asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NameMode {
    Off,
    Count,
    Ahead,
}

/// What `LARP_STREAM_MEM` asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemMode {
    Off,
    Count,
    Relieve,
}

/// The signals a title texture's first use may follow.
pub(crate) const S_CREATE: usize = 0;
pub(crate) const S_VIEW: usize = 1;
pub(crate) const S_MAP: usize = 2;
pub(crate) const S_LIST: usize = 3;
pub(crate) const S_LANDED: usize = 4;
pub(crate) const SIGNALS: usize = 5;
const SIGNAL_NAMES: [&str; SIGNALS] = [
    "its creation",
    "a view written while it had no copy",
    "its first Map",
    "a list call naming it",
    "a DirectStorage read landing in its memory",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Help {
    pub queue: bool,
    pub queue_bytes: u64,
    pub floor: bool,
    pub floor_mb: u64,
    pub name: NameMode,
    /// Bits of the signals that queue (`1 << S_*`; create, view, map).
    pub name_signals: u8,
    pub boost: bool,
    pub mem: MemMode,
    pub mem_reads: u64,
    pub mem_mb: u64,
    /// Bits of what paging gives back (`T_*`), and whether it does (`count`:
    /// measured only).
    pub trim: u8,
    pub trim_give: bool,
    pub trim_mips_mb: u64,
}

/// `LARP_STREAM_MEM_MB`'s default: paging relief and the trim act only with
/// available RAM under it. STREAM-HELP-2: 4096 (STREAM-HELP-1) held the
/// relief in most of play-stream2's in-world windows (available 2-5 GB on a
/// PC whose other programs hold ~15 GB; the reads/s were the system's, the
/// process's own hard faults 0 before and after every relief), with the
/// texture class stopped, the driver-cache touch stopped and the spare heaps
/// released under it; play-stream at the 512 MB mark had none of it.
pub(crate) const MEM_MB_DEFAULT: u64 = 1024;

pub(crate) const T_MIPS: u8 = 1;
pub(crate) const T_CHUNKS: u8 = 2;
pub(crate) const T_SPARES: u8 = 4;
const T_ALL: u8 = T_MIPS | T_CHUNKS | T_SPARES;

fn parse_trim(v: Option<&str>) -> (u8, bool) {
    let Some(v) = v.map(|v| v.trim().to_ascii_lowercase()) else {
        return (0, false);
    };
    match v.as_str() {
        "" | "0" | "off" | "false" | "no" => (0, false),
        "count" => (T_ALL, false),
        "1" | "all" | "on" => (T_ALL, true),
        list => {
            let mut bits = 0u8;
            for part in list.split([',', '+', ' ']).filter(|p| !p.is_empty()) {
                bits |= match part {
                    "mips" => T_MIPS,
                    "chunks" => T_CHUNKS,
                    "spares" => T_SPARES,
                    _ => 0,
                };
            }
            (bits, bits != 0)
        }
    }
}

impl Help {
    const OFF: Help = Help {
        queue: false,
        queue_bytes: 0,
        floor: false,
        floor_mb: 0,
        name: NameMode::Off,
        name_signals: 0,
        boost: false,
        mem: MemMode::Off,
        mem_reads: 0,
        mem_mb: 0,
        trim: 0,
        trim_give: false,
        trim_mips_mb: 0,
    };
}

fn parse_name(v: Option<&str>) -> (NameMode, u8) {
    let Some(v) = v.map(|v| v.trim().to_ascii_lowercase()) else {
        return (NameMode::Off, 0);
    };
    match v.as_str() {
        "" | "0" | "off" | "false" | "no" => (NameMode::Off, 0),
        "count" => (NameMode::Count, 0),
        "1" | "all" | "on" => (NameMode::Ahead, (1 << S_CREATE) | (1 << S_VIEW) | (1 << S_MAP)),
        list => {
            let mut bits = 0u8;
            for part in list.split([',', '+', ' ']).filter(|p| !p.is_empty()) {
                bits |= match part {
                    "create" => 1 << S_CREATE,
                    "view" => 1 << S_VIEW,
                    "map" => 1 << S_MAP,
                    _ => 0,
                };
            }
            if bits == 0 { (NameMode::Off, 0) } else { (NameMode::Ahead, bits) }
        }
    }
}

fn parse_mem(v: Option<&str>) -> MemMode {
    match v.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1") => MemMode::Relieve,
        Some("count") => MemMode::Count,
        _ => MemMode::Off,
    }
}

pub(crate) fn help_from(get: impl Fn(&str) -> Option<String>, on: bool, mem_low_mb: u64) -> Help {
    if !on {
        return Help::OFF;
    }
    let one = |k: &str| parse_master(get(k).as_deref());
    let (name, name_signals) = parse_name(get("LARP_STREAM_NAME").as_deref());
    let (trim, trim_give) = parse_trim(get("LARP_STREAM_TRIM").as_deref());
    Help {
        queue: one("LARP_STREAM_QUEUE"),
        queue_bytes: parse_mb(get("LARP_STREAM_QUEUE_MB").as_deref(), 1024).max(1) << 20,
        floor: get("LARP_STREAM_BACKOFF").is_some_and(|v| v.trim().eq_ignore_ascii_case("floor")),
        floor_mb: parse_mb(get("LARP_STREAM_FLOOR_MB").as_deref(), mem_low_mb),
        name,
        name_signals,
        boost: one("LARP_STREAM_BOOST"),
        mem: parse_mem(get("LARP_STREAM_MEM").as_deref()),
        mem_reads: parse_mb(get("LARP_STREAM_MEM_READS").as_deref(), 10_000),
        mem_mb: parse_mb(get("LARP_STREAM_MEM_MB").as_deref(), MEM_MB_DEFAULT),
        trim,
        trim_give,
        trim_mips_mb: parse_mb(get("LARP_STREAM_TRIM_MIPS_MB").as_deref(), 0),
    }
}

#[cfg(test)]
static TEST_HELP: Mutex<Option<Help>> = Mutex::new(None);

#[cfg(test)]
pub(crate) fn set_help_for_test(h: Option<Help>) {
    *TEST_HELP.lock().unwrap_or_else(|e| e.into_inner()) = h;
}

pub(crate) fn help() -> Help {
    #[cfg(test)]
    if let Some(h) = TEST_HELP.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        return h;
    }
    static H: OnceLock<Help> = OnceLock::new();
    H.get_or_init(|| {
        let s = switches();
        // (unit tests: the bare environment, as `switches` reads it there)
        #[cfg(test)]
        let read = |k: &str| std::env::var(k).ok();
        #[cfg(not(test))]
        let read = super::env_or_default;
        help_from(read, s.on, s.mem_low_mb)
    })
    .clone()
}

/// Whether the stream class runs on its own thread from the byte-capped
/// queue (`LARP_STREAM_QUEUE=1`, with the stream class on).
pub(crate) fn queue_on() -> bool {
    stream_on() && help().queue
}

/// Whether a frame over 100 ms still backs the stream class off (the old
/// path), or only the RAM floor does (`LARP_STREAM_BACKOFF=floor`).
pub(crate) fn big_frames_back_off() -> bool {
    !help().floor
}

/// The RAM mark the stream class stops under: the floor with
/// `LARP_STREAM_BACKOFF=floor`, else the memory class's mark (old path).
pub(crate) fn stream_mark_mb(mem_low_mb: u64) -> u64 {
    let h = help();
    if h.floor { h.floor_mb } else { mem_low_mb }
}

/// The start line of what this task's switches ask.
fn trim_list(bits: u8) -> String {
    let v: Vec<&str> = [(T_MIPS, "kept mip textures"), (T_CHUNKS, "idle chunks"), (T_SPARES, "spare heaps")]
        .iter()
        .filter(|(b, _)| bits & b != 0)
        .map(|&(_, n)| n)
        .collect();
    if v.is_empty() { "nothing".into() } else { v.join(", ") }
}

pub(super) fn start_line() {
    let h = help();
    if h == Help::OFF {
        return;
    }
    tracing::info!(
        "stream help (STREAM-HELP-1): LARP_STREAM_QUEUE={} (cap {} MB) LARP_STREAM_BACKOFF={} (floor {} MB) \
         LARP_STREAM_NAME={:?} (queue at: {}) LARP_STREAM_BOOST={} LARP_STREAM_MEM={:?} (paging {} hard reads/s under \
         {} MB) LARP_STREAM_TRIM={} (gives back: {}; kept mips down to {} MB); the stream class {}, the texture class {:?}",
        u8::from(h.queue),
        h.queue_bytes >> 20,
        if h.floor { "floor" } else { "old (2 s after a frame over 100 ms, and the memory mark)" },
        h.floor_mb,
        h.name,
        signal_list(h.name_signals),
        u8::from(h.boost),
        h.mem,
        h.mem_reads,
        h.mem_mb,
        if h.trim == 0 { "0" } else if h.trim_give { "on" } else { "count" },
        trim_list(h.trim),
        h.trim_mips_mb,
        if stream_on() { "on" } else { "off" },
        tex_mode(),
    );
    if h.name == NameMode::Ahead && tex_mode() != TexMode::Ahead {
        tracing::warn!(
            "stream help: LARP_STREAM_NAME queues to the texture class, which is {:?} (LARP_CPU_HELP_TEXTURES): the \
             signals are measured, nothing is queued",
            tex_mode()
        );
    }
}

fn signal_list(bits: u8) -> String {
    let names = ["create", "view", "map"];
    let v: Vec<&str> = (0..3).filter(|&i| bits & (1 << i) != 0).map(|i| names[i]).collect();
    if v.is_empty() { "none".into() } else { v.join(",") }
}

// ---------------------------------------------------------------------------
// Task 1: the stream queue without an item cap, with a byte cap, on its own
// thread.
// ---------------------------------------------------------------------------

/// Slots of the stream class (`NAMES[STREAM]`) this task adds.
pub(super) const S_DUP: usize = 8;
pub(super) const S_CAP: usize = 9;
pub(super) const S_WAIT: usize = 10;

struct Queue {
    jobs: VecDeque<(StreamJob, u64)>,
    keys: BTreeSet<usize>,
    bytes: u64,
    peak_items: usize,
    peak_bytes: u64,
}

static QUEUE: Mutex<Queue> =
    Mutex::new(Queue { jobs: VecDeque::new(), keys: BTreeSet::new(), bytes: 0, peak_items: 0, peak_bytes: 0 });
static WAKE: Condvar = Condvar::new();
static STREAM_SPENT_US: AtomicU64 = AtomicU64::new(0);
static STREAM_DEAD: AtomicBool = AtomicBool::new(false);

fn job_key(job: &StreamJob) -> (usize, u64) {
    match job {
        StreamJob::Hosted(h) => (Arc::as_ptr(h) as usize, h.estimate_bytes()),
        StreamJob::Plant => (0, 0),
    }
}

/// Queues a stream job (`LARP_STREAM_QUEUE=1`): refused only when the same
/// texture is queued already or its bytes would pass the byte cap (each
/// counted a candidate with its outcome; the jobs queued count theirs when
/// the thread takes them).
pub(super) fn push(job: StreamJob) {
    push_with(job, help().queue_bytes);
}

/// Why the queue refuses a job of texture `key` (0: a planted job) and
/// `bytes`, if it does: the same texture queued already, or the byte cap (a
/// job alone in the queue goes whatever its size).
fn refusal(q: &Queue, key: usize, bytes: u64, cap: u64) -> Option<usize> {
    if key != 0 && q.keys.contains(&key) {
        Some(S_DUP)
    } else if !q.jobs.is_empty() && q.bytes.saturating_add(bytes) > cap {
        Some(S_CAP)
    } else {
        None
    }
}

fn push_with(job: StreamJob, cap: u64) {
    let (key, bytes) = job_key(&job);
    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(slot) = refusal(&q, key, bytes, cap) {
        drop(q);
        candidate(STREAM, 1);
        outcome(STREAM, slot, 1);
        return;
    }
    if key != 0 {
        q.keys.insert(key);
    }
    q.bytes += bytes;
    q.jobs.push_back((job, bytes));
    q.peak_items = q.peak_items.max(q.jobs.len());
    q.peak_bytes = q.peak_bytes.max(q.bytes);
    drop(q);
    WAKE.notify_one();
}

fn pop() -> Option<StreamJob> {
    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let (job, bytes) = q.jobs.pop_front()?;
    let (key, _) = job_key(&job);
    q.keys.remove(&key);
    q.bytes = q.bytes.saturating_sub(bytes);
    Some(job)
}

/// The queue now: items, estimated bytes; and at its peak.
pub(super) fn queue_now() -> (usize, u64, usize, u64) {
    let q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    (q.jobs.len(), q.bytes, q.peak_items, q.peak_bytes)
}

/// The stream class's thread: woken by each queued job (or every 50 ms),
/// it backs off only as `stream_backoff` says (the floor with
/// `LARP_STREAM_BACKOFF=floor`), otherwise makes every queued texture.
fn stream_run(mem_low_mb: u64) {
    IS_HELPER.with(|h| h.set(true));
    loop {
        {
            let q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            if q.jobs.is_empty() {
                let _ = WAKE.wait_timeout(q, IDLE_WINDOW).unwrap_or_else(|e| e.into_inner());
            }
        }
        if let Some(slot) = stream_backoff(mem_low_mb) {
            while let Some(job) = pop() {
                match job {
                    StreamJob::Plant => stream_job(StreamJob::Plant),
                    StreamJob::Hosted(_) => {
                        candidate(STREAM, 1);
                        outcome(STREAM, slot, 1);
                    }
                }
            }
            continue;
        }
        while let Some(job) = pop() {
            let t = Instant::now();
            boosted(|| stream_job(job));
            STREAM_SPENT_US.fetch_add(micros(t.elapsed()), Relaxed);
            if stream_backoff(mem_low_mb).is_some() {
                break;
            }
        }
    }
}

/// Starts the stream class's thread (with `LARP_STREAM_QUEUE=1`).
pub(super) fn start(s: &Switches) {
    if !(s.stream && help().queue) {
        return;
    }
    let mem_low_mb = s.mem_low_mb;
    let spawned = std::thread::Builder::new().name("larp-cpu-help-stream".into()).spawn(move || {
        let (lowered, mask) = place_this_thread();
        tracing::info!(
            lowest_priority = lowered,
            processors = format_args!("{mask:#x}"),
            cap_mb = help().queue_bytes >> 20,
            "cpu-help stream ahead: the class's thread starts (LARP_STREAM_QUEUE=1: no item cap, a byte cap, not \
             under the shared budget)"
        );
        stream_run(mem_low_mb);
    });
    if let Err(e) = spawned {
        STREAM_DEAD.store(true, Relaxed);
        tracing::warn!(error = %e, "cpu-help stream ahead: the class's thread did not start; the queue is not worked");
    }
}

/// The window's count of items still queued (from the helper's loop).
pub(super) fn window_still_queued() {
    let (n, ..) = queue_now();
    still_queued(STREAM, S_WAIT, n as u64);
}

/// The summary's part of this task's queue.
pub(super) fn queue_part() -> String {
    let (n, bytes, peak_n, peak_bytes) = queue_now();
    format!(
        "stream queue (LARP_STREAM_QUEUE): {n} queued now ({:.1} MB estimated), peak {peak_n} ({:.1} MB), cap {} MB, \
         the class's thread worked {:.1} ms{}",
        mb(bytes),
        mb(peak_bytes),
        help().queue_bytes >> 20,
        STREAM_SPENT_US.load(Relaxed) as f64 / 1000.0,
        if STREAM_DEAD.load(Relaxed) { ", THE THREAD DID NOT START" } else { "" }
    )
}

// ---------------------------------------------------------------------------
// LARP_STREAM_BOOST: the making at normal priority.
// ---------------------------------------------------------------------------

static BOOSTS: AtomicU64 = AtomicU64::new(0);
static BOOST_LONGEST_US: AtomicU64 = AtomicU64::new(0);

/// Runs `f` (one making of the helper's) at normal priority with
/// `LARP_STREAM_BOOST=1`, lowered again after; as it is without.
pub(super) fn boosted<R>(f: impl FnOnce() -> R) -> R {
    if !help().boost {
        return f();
    }
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_NORMAL,
    };
    // SAFETY: the pseudo-handle of this thread.
    let before = unsafe { GetThreadPriority(GetCurrentThread()) };
    // SAFETY: as above.
    let raised = before < THREAD_PRIORITY_NORMAL && unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL) } != 0;
    let _ = crate::texheap::heaps_made_here();
    let t = Instant::now();
    let r = f();
    let (heaps, heaps_us) = crate::texheap::heaps_made_here();
    if raised {
        // SAFETY: as above.
        unsafe { SetThreadPriority(GetCurrentThread(), before) };
        BOOSTS.fetch_add(1, Relaxed);
        let us = micros(t.elapsed());
        BOOST_LONGEST_US.fetch_max(us, Relaxed);
        if boost_slow(us) {
            let n = BOOST_SLOW.fetch_add(1, Relaxed) + 1;
            tracing::warn!(
                ms = us as f64 / 1000.0,
                over_50_ms = n,
                heaps_made = heaps,
                heaps_ms = heaps_us as f64 / 1000.0,
                paging_holds = PAGING_HOLDS.load(Relaxed),
                "stream help: a boosted making took {:.1} ms, {:.1} of them in {heaps} texture heaps made for it \
                 (LARP_STREAM_BOOST=1, the {n}th over {} ms; match its time to PresentMon's frames: STREAM-HELP-2)",
                us as f64 / 1000.0,
                heaps_us as f64 / 1000.0,
                BOOST_SLOW_US / 1000
            );
        }
    }
    r
}

/// A boosted making this long gets its own line (STREAM-HELP-2: the
/// longest, 611.5 ms in play-stream2 and 813.2 ms in ram-trim, were known
/// only as a maximum per 5 s, not as times to set beside the frames).
const BOOST_SLOW_US: u64 = 50_000;
static BOOST_SLOW: AtomicU64 = AtomicU64::new(0);

fn boost_slow(us: u64) -> bool {
    us >= BOOST_SLOW_US
}

// ---------------------------------------------------------------------------
// Task 3: name title textures earlier; the margin of each signal.
// ---------------------------------------------------------------------------

/// Per signal: textures it was seen for, textures it queued; at first uses,
/// margins counted (count, µs summed, shortest µs) and first uses it did
/// not come before.
static SEEN: [AtomicU64; SIGNALS] = [const { AtomicU64::new(0) }; SIGNALS];
static QUEUED_BY: [AtomicU64; SIGNALS] = [const { AtomicU64::new(0) }; SIGNALS];
static MARGIN_N: [AtomicU64; SIGNALS] = [const { AtomicU64::new(0) }; SIGNALS];
static MARGIN_US: [AtomicU64; SIGNALS] = [const { AtomicU64::new(0) }; SIGNALS];
static MARGIN_MIN: [AtomicU64; SIGNALS] = [const { AtomicU64::new(u64::MAX) }; SIGNALS];
/// Margin buckets per signal: under 1 ms, 1-16, 16-100, 100-1000, 1 s and over.
static MARGIN_B: [[AtomicU64; 5]; SIGNALS] = [const { [const { AtomicU64::new(0) }; 5] }; SIGNALS];
static NOT_BEFORE: [AtomicU64; SIGNALS] = [const { AtomicU64::new(0) }; SIGNALS];
/// First uses measured, and of them those no signal came before.
static FIRST_USES: AtomicU64 = AtomicU64::new(0);
static NO_SIGNAL: AtomicU64 = AtomicU64::new(0);

fn bucket(us: u64) -> usize {
    match us {
        0..1_000 => 0,
        1_000..16_000 => 1,
        16_000..100_000 => 2,
        100_000..1_000_000 => 3,
        _ => 4,
    }
}

/// Signal `sig` for title texture `this` (alive: the title names it in the
/// call that signals): its clock is kept (the first of each signal), and
/// with `LARP_STREAM_NAME` asking for it the texture is named to the
/// texture class as a list call names it ([`texture_named`]).
pub(crate) fn signal(this: crate::object::This, sig: usize) {
    let h = help();
    if h.name == NameMode::Off || this.is_null() {
        return;
    }
    let Some(cells) = crate::resource::signal_cells(this) else {
        return;
    };
    if !note(&cells[sig], sig) {
        return;
    }
    if sig == S_CREATE
        && let Some((at, desc)) = crate::resource::texture_memory(this)
    {
        let len = crate::resource::footprint_size(&desc);
        if let Some(t) = landed_in(at as usize, len) {
            let _ = cells[S_LANDED].compare_exchange(0, t, Relaxed, Relaxed);
            SEEN[S_LANDED].fetch_add(1, Relaxed);
        }
    }
    if h.name == NameMode::Ahead && h.name_signals & (1 << sig) != 0 && tex_mode() == TexMode::Ahead {
        if crate::resource::texture_memory(this)
            .is_some_and(|(at, desc)| left_to_its_use(at as usize, desc.flags(), pool_ahead(), crate::cardmem::pool_may_share))
        {
            // (A texture has several signals: counted at its first.)
            if sig == S_CREATE {
                LEFT_TO_USE.fetch_add(1, Relaxed);
            }
            return;
        }
        let Some((state, _)) = crate::resource::ahead_cell(this) else {
            return;
        };
        let before = state.load(Relaxed);
        texture_name(this);
        if queued_now(before, state.load(Relaxed)) {
            QUEUED_BY[sig].fetch_add(1, Relaxed);
        }
    }
}

/// Textures the title's passes write not queued at their creation ([`left_to_its_use`]).
pub(crate) static LEFT_TO_USE: AtomicU64 = AtomicU64::new(0);

/// Whether the texture at title memory `at` gets its host copy at a first use and is not queued for the
/// helper by a signal: it lies in the title's alias pool, whose host copies share memory, or may come to
/// (`may_share`; asked only for an address in the pool). The pool's layout is made at the first host copy
/// asked for in it and takes the members there are then (`crate::poolheap`), and the title creates all of
/// them before it uses one. A copy made at a creation laid the pool out in the middle of that: 30 members of
/// 10 MB shared, and every later one got memory of its own (21 Dec, a native drive). A list call names the
/// texture to the helper as before ([`texture_named`]): by then the pool is whole.
///
/// With [`PoolAhead::Never`] so does every texture the title's passes write (of resource `flags` render
/// target, depth or unordered access), shared or not. The title makes them all at its start and many are
/// never used: in a native drive (21 Dec, `LARP_TEX_CENSUS=1`) no command used 2,487 of 5,027 MB of texture
/// objects, 2,422 MB of that made here ahead of a use that did not come. What the title streams has none of
/// these flags and is used within milliseconds, so it is still made ahead.
fn left_to_its_use(at: usize, flags: u32, ahead: PoolAhead, may_share: impl Fn() -> bool) -> bool {
    /// Render target, depth, unordered access.
    const WRITTEN: u32 = 0x7;
    match ahead {
        PoolAhead::Always => false,
        PoolAhead::Never if flags & WRITTEN != 0 => true,
        PoolAhead::Never | PoolAhead::Unshared => crate::regions::pool_range_of(at).is_some() && may_share(),
    }
}

/// What `LARP_ALIAS_POOL_AHEAD` asks: which textures the title's passes write are queued at their signals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PoolAhead {
    /// Unset: all but those of a pool that shares, or may.
    Unshared,
    /// `0`: none.
    Never,
    /// `1`: all, as before 21 Dec.
    Always,
}

fn pool_ahead() -> PoolAhead {
    static ASKED: OnceLock<PoolAhead> = OnceLock::new();
    *ASKED.get_or_init(|| pool_ahead_of(larp_core::switch::asked("LARP_ALIAS_POOL_AHEAD")))
}

fn pool_ahead_of(asked: Option<bool>) -> PoolAhead {
    match asked {
        None => PoolAhead::Unshared,
        Some(false) => PoolAhead::Never,
        Some(true) => PoolAhead::Always,
    }
}

/// Keeps the clock of a signal's first time (true if this was it).
fn note(cell: &AtomicU64, sig: usize) -> bool {
    if cell.compare_exchange(0, clock_us(), Relaxed, Relaxed).is_err() {
        return false;
    }
    SEEN[sig].fetch_add(1, Relaxed);
    true
}

/// Whether a naming moved a texture's class state into the queue (or on:
/// the helper may have taken it at once).
fn queued_now(before: u8, after: u8) -> bool {
    !matches!(before, A_QUEUED | A_MAKING | A_AHEAD | A_USED | A_FIRST | A_REFUSED)
        && matches!(after, A_QUEUED | A_MAKING | A_AHEAD | A_USED)
}

/// The list call of CPU-HELP-2 named the texture (its clock, for the margins).
pub(crate) fn list_named(this: crate::object::This) {
    if help().name == NameMode::Off || this.is_null() {
        return;
    }
    if let Some(cells) = crate::resource::signal_cells(this) {
        note(&cells[S_LIST], S_LIST);
    }
}

/// A title texture's first use (its copy made at the use, or the first use
/// of the helper's copy): the margin of every signal seen before it.
pub(crate) fn first_use(cells: &[AtomicU64; SIGNALS]) {
    if help().name == NameMode::Off {
        return;
    }
    first_use_at(cells, clock_us());
}

fn first_use_at(cells: &[AtomicU64; SIGNALS], now: u64) {
    FIRST_USES.fetch_add(1, Relaxed);
    let mut any = false;
    for (sig, cell) in cells.iter().enumerate() {
        let t = cell.load(Relaxed);
        if t == 0 || t > now {
            NOT_BEFORE[sig].fetch_add(1, Relaxed);
            continue;
        }
        any = true;
        let m = now - t;
        MARGIN_N[sig].fetch_add(1, Relaxed);
        MARGIN_US[sig].fetch_add(m, Relaxed);
        MARGIN_MIN[sig].fetch_min(m, Relaxed);
        MARGIN_B[sig][bucket(m)].fetch_add(1, Relaxed);
    }
    if !any {
        NO_SIGNAL.fetch_add(1, Relaxed);
    }
}

/// Title-thread first uses by call site (file:line of the caller of
/// `crate::resource`'s host-copy function): count, µs.
static SITES: Mutex<BTreeMap<(&'static str, u32), (u64, u64)>> = Mutex::new(BTreeMap::new());

/// A copy made at first use on a title thread, by `site`, in `us`.
pub(crate) fn title_site(site: &'static std::panic::Location<'static>, us: u64) {
    if help().name == NameMode::Off {
        return;
    }
    let mut s = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let e = s.entry((site.file(), site.line())).or_insert((0, 0));
    e.0 += 1;
    e.1 += us;
}

fn sites_part() -> String {
    let s = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let mut v: Vec<_> = s.iter().map(|(&(f, l), &(n, us))| (n, us, f, l)).collect();
    v.sort_by_key(|&(n, ..)| std::cmp::Reverse(n));
    let parts: Vec<String> = v
        .iter()
        .take(8)
        .map(|&(n, us, f, l)| format!("{}:{l} {n} ({:.1} ms)", f.rsplit(['/', '\\']).next().unwrap_or(f), us as f64 / 1000.0))
        .collect();
    if parts.is_empty() { "none".into() } else { parts.join(", ") }
}

/// The naming's summary line (with `LARP_STREAM_NAME` on).
pub(super) fn name_summary() {
    let h = help();
    if h.name == NameMode::Off {
        return;
    }
    let per: Vec<String> = (0..SIGNALS)
        .map(|s| {
            let n = MARGIN_N[s].load(Relaxed);
            let min = MARGIN_MIN[s].load(Relaxed);
            let b: Vec<u64> = MARGIN_B[s].iter().map(|c| c.load(Relaxed)).collect();
            format!(
                "{}: seen {}, queued {}, before a first use {} (margin {:.1} ms on average, shortest {:.1} ms; under 1 ms {}, \
                 1-16 ms {}, 16-100 ms {}, 0.1-1 s {}, 1 s or more {}), not before {}",
                SIGNAL_NAMES[s],
                SEEN[s].load(Relaxed),
                QUEUED_BY[s].load(Relaxed),
                n,
                MARGIN_US[s].load(Relaxed) as f64 / 1000.0 / n.max(1) as f64,
                if min == u64::MAX { 0.0 } else { min as f64 / 1000.0 },
                b[0],
                b[1],
                b[2],
                b[3],
                b[4],
                NOT_BEFORE[s].load(Relaxed),
            )
        })
        .collect();
    tracing::info!(
        "stream help: naming textures earlier (LARP_STREAM_NAME={:?}, queue at {}): first uses measured {}, no signal \
         before {}; {}; title-thread first uses by site: {}; boosted makings {} (longest {:.1} ms, over 50 ms {})",
        h.name,
        signal_list(h.name_signals),
        FIRST_USES.load(Relaxed),
        NO_SIGNAL.load(Relaxed),
        per.join("; "),
        sites_part(),
        BOOSTS.load(Relaxed),
        BOOST_LONGEST_US.load(Relaxed) as f64 / 1000.0,
        BOOST_SLOW.load(Relaxed),
    );
}

// DirectStorage reads that landed, by their range of title memory: the
// clock of the last landing that covered each start (a bounded map; the
// oldest go first).

const LANDED_MAX: usize = 1 << 16;

struct Landed {
    by_start: BTreeMap<usize, (usize, u64)>,
    order: VecDeque<usize>,
}

static LANDED: Mutex<Landed> = Mutex::new(Landed { by_start: BTreeMap::new(), order: VecDeque::new() });

/// A DirectStorage read landed `len` bytes at title address `at`
/// (`larp_hle` `dstorage`): kept for the creation signal's lookup, with
/// `LARP_STREAM_NAME` on.
pub fn read_landed(at: usize, len: usize) {
    if at == 0 || len == 0 || help().name == NameMode::Off {
        return;
    }
    landed_at(at, len, clock_us());
}

fn landed_at(at: usize, len: usize, now: u64) {
    let mut l = LANDED.lock().unwrap_or_else(|e| e.into_inner());
    if l.by_start.insert(at, (at + len, now)).is_none() {
        l.order.push_back(at);
    }
    while l.order.len() > LANDED_MAX {
        if let Some(old) = l.order.pop_front() {
            l.by_start.remove(&old);
        }
    }
}

/// The clock of the landing whose range covers `[at, at + len)`, if one does.
fn landed_in(at: usize, len: usize) -> Option<u64> {
    let l = LANDED.lock().unwrap_or_else(|e| e.into_inner());
    let (_, &(end, t)) = l.by_start.range(..=at).next_back()?;
    (end >= at + len.max(1)).then_some(t)
}

// ---------------------------------------------------------------------------
// Task 4: what grows while driving, and paging relief.
// ---------------------------------------------------------------------------

/// The figures of one look (MB), by name, in a fixed order.
fn figures() -> Vec<(&'static str, i64)> {
    use crate::hostmem::Place;
    let a = crate::hostmem::now();
    let mut v = Vec::with_capacity(16);
    let (ws, private) = process_mb();
    v.push(("process private", private as i64));
    v.push(("process working set", ws as i64));
    v.push(("the layer's in the PC's memory", (a.total(Place::Pc) >> 20) as i64));
    for (pool, bytes) in a.largest(Place::Pc).into_iter().take(4) {
        v.push((pool.name(), (bytes >> 20) as i64));
    }
    v.push(("the layer's pools on the card", (a.total(Place::Card) >> 20) as i64));
    v.push(("kept mip textures", (crate::mips::kept_bytes() >> 20) as i64));
    v.push(("host copies of title textures", (crate::resource::HOST_TEXTURES[1].load(Relaxed) >> 20) as i64));
    let (_, qbytes, ..) = queue_now();
    v.push(("stream queue (estimated)", (qbytes >> 20) as i64));
    v.push(("made ahead and freed unused", (UNUSED[1].load(Relaxed) >> 20) as i64));
    v.push(("ray tracing and geometry chunks with memory", (crate::sparse::held_bytes() >> 20) as i64));
    v.push(("of them idle (no structure or piece in them)", (crate::sparse::idle_now().1 >> 20) as i64));
    let spares = crate::heaps::spares_now();
    v.push(("empty heaps kept (card)", (spares[1] >> 20) as i64));
    v.push(("empty heaps kept (PC)", (spares[3] >> 20) as i64));
    v
}

fn process_mb() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: the current process pseudo-handle and a correctly sized struct.
    unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        if GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32) != 0 {
            ((c.WorkingSetSize >> 20) as u64, (c.PrivateUsage >> 20) as u64)
        } else {
            (0, 0)
        }
    }
}

/// A figure's change from its value in `from` (0 if it was not there).
fn change_of(from: &[(&'static str, i64)], name: &str, v: i64) -> i64 {
    from.iter().find(|(n, _)| *n == name).map_or(0, |(_, b)| v - b)
}

/// The paging decision, pure: relieve when the system reads `reads` pages a
/// second or more against the threshold with available RAM under the mark.
pub(super) fn paging_relieves(reads: f64, avail_mb: u64, h: &Help) -> bool {
    h.mem == MemMode::Relieve && paging_seen(reads, avail_mb, h)
}

/// Paging seen (pure): reads at or over the threshold with available RAM
/// under the mark, whatever `LARP_STREAM_MEM` says (the trim's trigger).
pub(super) fn paging_seen(reads: f64, avail_mb: u64, h: &Help) -> bool {
    reads >= h.mem_reads as f64 && avail_mb < h.mem_mb
}

/// A trim gave back and holds its ceilings (`LARP_STREAM_TRIM`), lifted
/// with the paging hold.
static TRIM_HOLDS: AtomicBool = AtomicBool::new(false);

/// Trims on paging, and of them those that found nothing to give back.
static TRIMS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Paging holds the low mark set (pipeline retention paused) until paging
/// stays under half the threshold for 10 s.
static PAGING_HOLDS: AtomicBool = AtomicBool::new(false);

/// Whether a paging relief holds the memory class's low mark.
pub(crate) fn paging_holds() -> bool {
    PAGING_HOLDS.load(Relaxed)
}

pub(super) struct Watch {
    last: Option<Instant>,
    prev: Vec<(&'static str, i64)>,
    minute: VecDeque<(Instant, Vec<(&'static str, i64)>)>,
    last_relief: Option<Instant>,
    calm_since: Option<Instant>,
    lines: u64,
    pub(super) reliefs: u64,
}

impl Watch {
    pub(super) fn new() -> Self {
        Watch { last: None, prev: Vec::new(), minute: VecDeque::new(), last_relief: None, calm_since: None, lines: 0, reliefs: 0 }
    }

    /// The system's hard reads a second: the stall watch's last sample when
    /// it runs, else one taken here.
    fn reads() -> f64 {
        if !crate::stallwatch::on() {
            crate::stallwatch::sample_mem_now();
        }
        crate::stallwatch::last_sample().map_or(0.0, |s| s.pages_input.max(s.page_reads))
    }

    /// Once every 5 s from the helper's loop.
    pub(super) fn step(&mut self, memory: &mut Memory) {
        let h = help();
        if h.mem == MemMode::Off && h.trim == 0 {
            return;
        }
        if self.last.is_some_and(|t| t.elapsed() < Duration::from_secs(1)) {
            return;
        }
        let now = Instant::now();
        let reads = Self::reads();
        let avail = available_mb().unwrap_or(0);
        self.paging(reads, avail, &h, memory);
        if self.last.is_some_and(|t| t.elapsed() < SUMMARY_EVERY) {
            return;
        }
        self.last = Some(now);
        let figs = figures();
        self.minute.push_back((now, figs.clone()));
        while self.minute.front().is_some_and(|(t, _)| now.duration_since(*t) > Duration::from_secs(60)) {
            self.minute.pop_front();
        }
        let base = self.minute.front().map(|(_, f)| f.clone()).unwrap_or_default();
        let parts: Vec<String> =
            figs.iter().map(|&(n, v)| format!("{n} {v} ({:+} in 5 s)", change_of(&self.prev, n, v))).collect();
        let mut growers: Vec<(i64, &str)> =
            figs.iter().map(|&(n, v)| (change_of(&base, n, v), n)).filter(|&(d, _)| d > 0).collect();
        growers.sort_by_key(|&(d, _)| std::cmp::Reverse(d));
        let grew: Vec<String> = growers.iter().take(3).map(|&(d, n)| format!("{n} +{d}")).collect();
        let (heaps_made, heaps_released) = crate::heaps::made_and_released();
        self.lines += 1;
        tracing::info!(
            "stream memory {} (LARP_STREAM_MEM={:?}), MB: available {avail}, system hard reads/s {reads:.0}, low mark {}, \
             paging holds {}, reliefs on paging {}; {}; heaps of placed buffers made {heaps_made}, released \
             {heaps_released} since the start; {}; grew most over the last minute: {}",
            self.lines,
            h.mem,
            RAM_LOW.load(Relaxed),
            PAGING_HOLDS.load(Relaxed),
            self.reliefs,
            parts.join(", "),
            trim_totals(&h),
            if grew.is_empty() { "nothing".into() } else { grew.join(", ") }
        );
        self.prev = figs;
    }

    fn paging(&mut self, reads: f64, avail: u64, h: &Help, memory: &mut Memory) {
        if PAGING_HOLDS.load(Relaxed) || TRIM_HOLDS.load(Relaxed) {
            if reads < h.mem_reads as f64 / 2.0 {
                let calm = *self.calm_since.get_or_insert_with(Instant::now);
                if calm.elapsed() >= Duration::from_secs(10) {
                    PAGING_HOLDS.store(false, Relaxed);
                    let trimmed = TRIM_HOLDS.swap(false, Relaxed);
                    if trimmed {
                        trim_lift();
                    }
                    self.calm_since = None;
                    tracing::info!(
                        available_mb = avail,
                        trim_lifted = trimmed,
                        "stream memory: paging under half its threshold for 10 s: the low mark is the memory class's again \
                         and the trim's ceilings are lifted (kept mips, idle chunks, spare heaps as before)"
                    );
                }
            } else {
                self.calm_since = None;
            }
        }
        if !paging_seen(reads, avail, h) {
            return;
        }
        if self.last_relief.is_some_and(|t| t.elapsed() < RELIEF_COOLDOWN) {
            return;
        }
        if h.mem != MemMode::Relieve && h.trim == 0 {
            return;
        }
        self.last_relief = Some(Instant::now());
        self.calm_since = None;
        if h.trim != 0 {
            trim(reads, avail, h);
        }
        if !paging_relieves(reads, avail, h) {
            return;
        }
        PAGING_HOLDS.store(true, Relaxed);
        candidate(MEMORY, 1);
        let newly_low = set_low(true, avail, h.mem_mb, "paging (LARP_STREAM_MEM=1)");
        let given = crate::pager::give_back_kept();
        self.reliefs += 1;
        memory.relieve(newly_low, given, format!("paging: system hard reads/s {reads:.0} with available {avail} MB < {} MB", h.mem_mb));
    }
}

/// One trim on paging (`LARP_STREAM_TRIM`): each population asked gives back
/// (or, with `count`, says what it would), in one line.
fn trim(reads: f64, avail: u64, h: &Help) {
    let n = TRIMS[0].fetch_add(1, Relaxed) + 1;
    let mut parts = Vec::new();
    let mut total = 0u64;
    if h.trim & T_MIPS != 0 {
        let to = h.trim_mips_mb << 20;
        if h.trim_give {
            let (count, bytes) = crate::mips::give_back_kept(Some(to));
            total += bytes;
            parts.push(format!("kept mip textures dropped {count} ({} MB), held under {} MB", bytes >> 20, to >> 20));
        } else {
            let would = crate::mips::kept_bytes().saturating_sub(to);
            total += would;
            parts.push(format!("kept mip textures would drop {} MB (to {} MB)", would >> 20, to >> 20));
        }
    }
    if h.trim & T_CHUNKS != 0 {
        let (count, bytes) = if h.trim_give { crate::sparse::hurry(true) } else { crate::sparse::idle_now() };
        total += bytes;
        parts.push(format!(
            "idle chunks {} {count} ({} MB){}",
            if h.trim_give { "unmapped at the next submission" } else { "would be unmapped" },
            bytes >> 20,
            if h.trim_give { ", and at once while paging lasts" } else { "" }
        ));
    }
    if h.trim & T_SPARES != 0 {
        let v = if h.trim_give { crate::heaps::give_back_spares() } else { crate::heaps::spares_now() };
        total += v[1] + v[3];
        parts.push(format!(
            "spare heaps {} card {} ({} MB), PC {} ({} MB){}",
            if h.trim_give { "released" } else { "would be released" },
            v[0],
            v[1] >> 20,
            v[2],
            v[3] >> 20,
            if h.trim_give { " (unused 2 s or more; the one-spare rule stays)" } else { "" }
        ));
    }
    if total == 0 {
        TRIMS[1].fetch_add(1, Relaxed);
    }
    if h.trim_give {
        TRIM_HOLDS.store(true, Relaxed);
    }
    tracing::info!(
        "stream trim {n} on paging (LARP_STREAM_TRIM={}): system hard reads/s {reads:.0}, available {avail} MB < {} MB: \
         {}; {} MB in all",
        if h.trim_give { "on" } else { "count" },
        h.mem_mb,
        parts.join(", "),
        total >> 20
    );
}

/// Paging over: the trim's ceilings lifted (the kept side's limit, the idle
/// time, the spare heap are the defaults again).
fn trim_lift() {
    crate::mips::give_back_kept(None);
    crate::sparse::hurry(false);
}

/// The trim's totals for the 5 s line: trims, those with nothing to give,
/// and what each population gave back since the start (`count`: nothing).
fn trim_totals(h: &Help) -> String {
    if h.trim == 0 {
        return "trim off".into();
    }
    let (mips, mips_bytes) = crate::mips::paging_given();
    let (early, early_bytes) = crate::sparse::early();
    let spares = crate::heaps::spares_gone();
    format!(
        "trims on paging {} (with nothing to give {}), holds {}: kept mip textures given back {mips} ({} MB), idle \
         chunks unmapped early {early} ({} MB), spare heaps released card {} ({} MB) PC {} ({} MB)",
        TRIMS[0].load(Relaxed),
        TRIMS[1].load(Relaxed),
        TRIM_HOLDS.load(Relaxed),
        mips_bytes >> 20,
        early_bytes >> 20,
        spares[0],
        spares[1] >> 20,
        spares[2],
        spares[3] >> 20
    )
}

// ---------------------------------------------------------------------------
// Plant (LARP_CPU_HELP_PLANT=1): one planted texture through the signals,
// one planted job through this task's queue.
// ---------------------------------------------------------------------------

pub(super) fn plant() {
    let h = help();
    if h == Help::OFF {
        return;
    }
    if h.trim != 0 {
        // The trim's give-back paths run with nothing asked of them (a
        // ceiling of everything drops nothing; lifted again at once), and
        // what each population holds now is read: the observers are armed.
        let mips = crate::mips::give_back_kept(Some(u64::MAX));
        crate::mips::give_back_kept(None);
        let idle = crate::sparse::idle_now();
        let spares = crate::heaps::spares_now();
        tracing::info!(
            kept_mips_mb = crate::mips::kept_bytes() >> 20,
            dropped_by_a_ceiling_of_everything = mips.0,
            chunks_with_memory_mb = crate::sparse::held_bytes() >> 20,
            idle_chunks = idle.0,
            empty_heaps_card = spares[0],
            empty_heaps_pc = spares[2],
            "stream trim plant: the give-back paths ran with nothing to give (dropped 0 expected) and the populations \
             were read"
        );
    }
    if h.name != NameMode::Off {
        let before = (SEEN[S_CREATE].load(Relaxed), FIRST_USES.load(Relaxed));
        let t = crate::resource::plant_texture();
        signal(t, S_CREATE);
        let made = crate::resource::host_side(t).is_some();
        let left = crate::resource::release_title_object(t);
        tracing::info!(
            seen = SEEN[S_CREATE].load(Relaxed) - before.0,
            first_uses = FIRST_USES.load(Relaxed) - before.1,
            made,
            references_left = left,
            "stream help plant: a planted texture's creation signalled and the texture used (with LARP_STREAM_NAME on: \
             seen 1, first uses 1, references left 0)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let v: Vec<(String, String)> = pairs.iter().map(|(k, v)| ((*k).into(), (*v).into())).collect();
        move |k| v.iter().find(|(kk, _)| kk == k).map(|(_, vv)| vv.clone())
    }

    /// A texture of a pool that shares, or may, waits for its use; one elsewhere, one of a pool whose
    /// members have memory of their own, and all of them with `LARP_ALIAS_POOL_AHEAD=1` are queued as before.
    /// With `0` what the title's passes write waits wherever it lies, and what it streams is still queued.
    #[test]
    fn a_texture_of_a_pool_that_shares_is_left_to_its_first_use() {
        let (base, len) = (0x7300_0000_0000usize, 0x1000_0000usize);
        let _pool = crate::regions::pool_for_test(base, len);
        let [unset, never, always] = [None, Some(false), Some(true)].map(pool_ahead_of);
        for flags in [0, 1, 2, 4, 5] {
            for at in [base, base + 0x123_0000, base + len - 0x1_0000] {
                assert!(left_to_its_use(at, flags, unset, || true));
                assert!(!left_to_its_use(at, flags, unset, || false));
                assert!(!left_to_its_use(at, flags, always, || true));
                assert_eq!(left_to_its_use(at, flags, never, || false), flags != 0, "{flags}");
            }
            for at in [base - 0x1_0000, base + len] {
                let outside = || -> bool { panic!("asked for an address outside the pool") };
                assert!(!left_to_its_use(at, flags, unset, outside));
                assert_eq!(left_to_its_use(at, flags, never, outside), flags != 0, "{flags}");
            }
        }
        // (No shader access alone, the console's own flags: not written by a pass.)
        assert!(!left_to_its_use(base, 8 | 0x100, never, || false));
    }

    #[test]
    fn every_switch_is_off_unless_asked_and_all_need_the_master() {
        assert_eq!(help_from(env(&[]), true, 4096), Help { floor_mb: 4096, queue_bytes: 1024 << 20, mem_reads: 10_000, mem_mb: MEM_MB_DEFAULT, ..Help::OFF });
        let all = env(&[
            ("LARP_STREAM_QUEUE", "1"),
            ("LARP_STREAM_BACKOFF", "floor"),
            ("LARP_STREAM_NAME", "1"),
            ("LARP_STREAM_BOOST", "1"),
            ("LARP_STREAM_MEM", "1"),
        ]);
        // (F) without the master nothing is on, whatever the switches say.
        assert_eq!(help_from(&all, false, 4096), Help::OFF);
        let h = help_from(&all, true, 512);
        assert!(h.queue && h.floor && h.boost);
        assert_eq!((h.name, h.name_signals, h.mem, h.floor_mb), (NameMode::Ahead, 0b111, MemMode::Relieve, 512));
        assert_eq!(parse_name(Some("view,map")), (NameMode::Ahead, 0b110));
        assert_eq!(parse_name(Some("count")), (NameMode::Count, 0));
        assert_eq!(parse_name(Some("nonsense")), (NameMode::Off, 0));
        assert_eq!(parse_mem(Some("count")), MemMode::Count);
    }

    fn reset_queue() {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        q.jobs.clear();
        q.keys.clear();
        q.bytes = 0;
    }

    fn totals_stream() -> [u64; SLOTS] {
        take(&TOTAL, false)[STREAM]
    }

    #[test]
    fn the_queue_has_no_item_cap_refuses_a_repeat_and_bytes_over_its_cap_and_accounts_for_each() {
        let _g = super::super::tests::serial();
        reset_queue();
        let before = totals_stream();
        // 10,000 planted jobs (more than the old 4,096-item cap) all queue: no item cap.
        for _ in 0..10_000 {
            push_with(StreamJob::Plant, 1 << 20);
        }
        assert_eq!(queue_now().0, 10_000, "(F) the old cap of 4,096 items would refuse 5,904 of these");
        // A planted repeat of a texture key and a byte cap: the pure decision on the queue's state.
        {
            let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            q.keys.insert(0xabc);
            q.bytes = 1000;
        }
        let refused = |key: usize, bytes: u64, cap: u64| refusal(&QUEUE.lock().unwrap_or_else(|e| e.into_inner()), key, bytes, cap);
        assert_eq!(refused(0xabc, 1, u64::MAX), Some(S_DUP));
        assert_eq!(refused(0xdef, 2000, 2500), Some(S_CAP));
        assert_eq!(refused(0xdef, 1000, 2500), None);
        // Every job taken is counted with its outcome (planted: done).
        let mut n = 0;
        while let Some(job) = pop() {
            stream_job(job);
            n += 1;
        }
        assert_eq!(n, 10_000);
        let after = totals_stream();
        assert_eq!(after[0] - before[0], 10_000);
        assert_eq!(after[1] - before[1], 10_000);
        let d: Vec<u64> = after.iter().zip(before.iter()).map(|(a, b)| a - b).collect();
        check_accounted(&d);
        reset_queue();
    }

    #[test]
    fn a_frame_over_100_ms_backs_off_only_on_the_old_path_and_the_floor_always_does() {
        let _g = super::super::tests::serial();
        let now = 10_000_000;
        let big = now - 500_000;
        // Old path (switch off): a frame over 100 ms 0.5 s ago backs off.
        set_help_for_test(Some(Help::OFF));
        assert_eq!(stream_slot(false, big, now), Some(S_BIG));
        // (F) with LARP_STREAM_BACKOFF=floor the same frame must not back it off ...
        set_help_for_test(Some(Help { floor: true, floor_mb: 1024, ..Help::OFF }));
        assert_eq!(stream_slot(false, big, now), None);
        // ... and RAM under the floor still does.
        assert_eq!(stream_slot(true, big, now), Some(S_LOW));
        assert_eq!(stream_mark_mb(4096), 1024);
        set_help_for_test(None);
    }

    #[test]
    fn margins_count_every_signal_before_a_first_use_and_a_use_with_none_is_counted_so() {
        let cells: [AtomicU64; SIGNALS] = [const { AtomicU64::new(0) }; SIGNALS];
        let none_before = NO_SIGNAL.load(Relaxed);
        let not_before = NOT_BEFORE[S_MAP].load(Relaxed);
        first_use_at(&cells, 5_000_000);
        assert_eq!(NO_SIGNAL.load(Relaxed) - none_before, 1, "(F) a first use with no signal before it must be counted so");
        let n_create = MARGIN_N[S_CREATE].load(Relaxed);
        let b_create = MARGIN_B[S_CREATE][3].load(Relaxed);
        cells[S_CREATE].store(4_800_000, Relaxed);
        cells[S_VIEW].store(4_999_500, Relaxed);
        cells[S_MAP].store(6_000_000, Relaxed); // after the use: not before it
        first_use_at(&cells, 5_000_000);
        assert_eq!(MARGIN_N[S_CREATE].load(Relaxed) - n_create, 1);
        assert_eq!(MARGIN_B[S_CREATE][3].load(Relaxed) - b_create, 1, "200 ms is in the 0.1-1 s bucket");
        assert_eq!(NOT_BEFORE[S_MAP].load(Relaxed) - not_before, 2);
        assert_eq!(bucket(500), 0);
        assert_eq!(bucket(15_999), 1);
        assert_eq!(bucket(2_000_000), 4);
    }

    #[test]
    fn a_naming_counts_as_queued_only_when_it_moved_the_texture_into_the_queue() {
        assert!(queued_now(A_NONE, A_QUEUED));
        assert!(queued_now(A_FULL, A_MAKING));
        // (F) a texture queued already, or made at a first use, was not queued by this signal.
        assert!(!queued_now(A_QUEUED, A_QUEUED));
        assert!(!queued_now(A_NONE, A_FIRST));
        assert!(!queued_now(A_NONE, A_COUNT));
    }

    #[test]
    fn a_landing_is_found_for_memory_it_covers_only() {
        landed_at(0x7000_0000, 0x10000, 42);
        assert_eq!(landed_in(0x7000_0000, 0x10000), Some(42));
        assert_eq!(landed_in(0x7000_8000, 0x100), Some(42));
        // (F) memory past the landing's end, or before its start, is not covered.
        assert_eq!(landed_in(0x7000_8000, 0x10000), None);
        assert_eq!(landed_in(0x6fff_f000, 0x100), None);
    }

    #[test]
    fn the_trim_is_off_unless_asked_and_count_gives_nothing_back() {
        assert_eq!(parse_trim(None), (0, false));
        assert_eq!(parse_trim(Some("0")), (0, false));
        assert_eq!(parse_trim(Some("count")), (T_ALL, false));
        assert_eq!(parse_trim(Some("1")), (T_ALL, true));
        assert_eq!(parse_trim(Some("mips,spares")), (T_MIPS | T_SPARES, true));
        // (F) an unknown word asks nothing and gives nothing.
        assert_eq!(parse_trim(Some("everything")), (0, false));
        let all = env(&[("LARP_STREAM_TRIM", "1"), ("LARP_STREAM_TRIM_MIPS_MB", "64")]);
        assert_eq!(help_from(&all, false, 4096).trim, 0);
        let h = help_from(&all, true, 4096);
        assert_eq!((h.trim, h.trim_give, h.trim_mips_mb), (T_ALL, true, 64));
        assert_eq!(help_from(env(&[]), true, 4096).trim, 0);
    }

    #[test]
    fn a_boosted_making_of_50_ms_or_more_gets_its_own_line() {
        // STREAM-HELP-2: play-stream2 611.5 ms, ram-trim 813.2 ms (each its own line).
        assert!(boost_slow(611_500) && boost_slow(813_200) && boost_slow(BOOST_SLOW_US));
        // (F) an ordinary making (2.5 ms in play-stream2) stays silent.
        assert!(!boost_slow(2_500) && !boost_slow(BOOST_SLOW_US - 1));
    }

    #[test]
    fn the_paging_mark_defaults_to_1024_mb_not_4096() {
        // STREAM-HELP-2: play-stream2 sat at 2-5 GB available in the world
        // and the 4096 default held the relief nearly throughout.
        let h = help_from(env(&[("LARP_STREAM_MEM", "1"), ("LARP_STREAM_TRIM", "1")]), true, 512);
        assert_eq!(h.mem_mb, 1024);
        // (F) play-stream2's in-world reading (reads 25555/s, 3863 MB
        // available) must not count as paging at the default.
        assert!(!paging_seen(25_555.0, 3863, &h));
        assert!(!paging_relieves(25_555.0, 3863, &h));
        // Under the mark it still does; an explicit mark still wins.
        assert!(paging_relieves(25_555.0, 900, &h));
        let h = help_from(env(&[("LARP_STREAM_MEM", "1"), ("LARP_STREAM_MEM_MB", "4096")]), true, 512);
        assert!(paging_relieves(25_555.0, 3863, &h));
    }

    #[test]
    fn paging_is_seen_from_the_reads_and_the_mark_whatever_the_mem_switch() {
        let h = Help { mem_reads: 10_000, mem_mb: 4096, ..Help::OFF };
        assert!(paging_seen(20_000.0, 2000, &h));
        // (F) reads under the threshold, or RAM over the mark: no paging.
        assert!(!paging_seen(9_999.0, 2000, &h));
        assert!(!paging_seen(20_000.0, 4096, &h));
        // The memory class's relief still needs LARP_STREAM_MEM=1.
        assert!(!paging_relieves(20_000.0, 2000, &h));
    }

    #[test]
    fn paging_relieves_only_with_the_switch_reads_over_the_threshold_and_ram_under_the_mark() {
        let h = Help { mem: MemMode::Relieve, mem_reads: 10_000, mem_mb: 4096, ..Help::OFF };
        assert!(paging_relieves(20_000.0, 2000, &h));
        // (F) each condition alone must not relieve.
        assert!(!paging_relieves(9_000.0, 2000, &h));
        assert!(!paging_relieves(20_000.0, 5000, &h));
        assert!(!paging_relieves(20_000.0, 2000, &Help { mem: MemMode::Count, ..h.clone() }));
    }

    #[test]
    fn a_boosted_making_runs_at_normal_priority_and_the_thread_goes_back_after() {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_NORMAL,
        };
        let _g = super::super::tests::serial();
        let seen = std::thread::spawn(|| {
            // SAFETY: this thread's pseudo-handle.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };
            set_help_for_test(Some(Help { boost: true, ..Help::OFF }));
            // SAFETY: as above.
            let inside = boosted(|| unsafe { GetThreadPriority(GetCurrentThread()) });
            set_help_for_test(Some(Help::OFF));
            // SAFETY: as above.
            let off = boosted(|| unsafe { GetThreadPriority(GetCurrentThread()) });
            set_help_for_test(None);
            // SAFETY: as above.
            (inside, off, unsafe { GetThreadPriority(GetCurrentThread()) })
        })
        .join()
        .unwrap();
        assert_eq!(seen.0, THREAD_PRIORITY_NORMAL);
        // (F) without the switch the making stays at the lowest priority.
        assert_eq!(seen.1, THREAD_PRIORITY_LOWEST);
        assert_eq!(seen.2, THREAD_PRIORITY_LOWEST);
    }
}
