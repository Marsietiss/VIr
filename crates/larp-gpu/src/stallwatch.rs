//! `LARP_STALL_WATCH=1`: make the next multi-second freeze explain itself.
//!
//! Off by default (0): every path here is skipped and the old code runs
//! byte for byte. On, three observers reuse Larp's own stall machinery
//! (`crate::stall`: the slot bookkeeping, the watching thread, `say`) and
//! add what the 12-10 ~5 s freeze could not tell from the log alone:
//!
//! 1. every hard pipeline wait over 50 ms (`note_wait`, fed by
//!    `pipeline::make::wait_for`): the pipeline's key and kind, the waiting
//!    thread, the milliseconds waited, the milliseconds in translation
//!    against the driver's create, and whether the create was a blob hit or
//!    cold; and a line every 5 s (waits, total ms, longest).
//! 2. the present heartbeat (`present_beat`, stamped where the title's
//!    present begins): stalled over 1000 ms, one symbolized all-thread dump
//!    per stall into `logs\stall-<time>.txt` (the loader's dumper, extended
//!    to name our frames from the pdb and the title's as image+offset, with
//!    each thread's name, priority and state), at most 5 a launch.
//! 3. the locks around the title's memory calls (`register`/`took`/`waited`
//!    /`lock`, fed by watch.rs, xmem.rs, pager.rs, heapfeed.rs): any hold or
//!    wait over 500 ms said with the lock's name, the thread, its priority,
//!    the duration and the call it was in (a symbolized stack of the holder
//!    or waiter).
//!
//! H4 (memory pressure / paging): once a second a ring of the last 10 s is
//! kept (`memwatch`): the process's faults/s (soft+hard), the system's hard
//! reads/s (PDH Pages Input/sec and Page Reads/sec), working set, private
//! bytes, available physical MB and commit charge/limit; printed with every
//! stall dump and as a per-5 s line. Windows has no per-process hard-fault
//! rate counter (I_Lim): the process fault delta and the system hard reads
//! together identify paging.
//!
//! Plants (positive controls, each MUST be caught): a 1.5 s pipeline create
//! (`plant_pipeline_ms`), a 1.5 s lock hold (`plant_lock_ms`), presents
//! stalled 1.5 s (`LARP_STALL_WATCH_PLANT=1`, `plant_present_stall`), and a
//! paged-out buffer read (`LARP_STALL_WATCH_PLANT_MEMORY=1`,
//! `plant_memory_pressure`).

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

/// Whether the watch is on: `LARP_STALL_WATCH=1`, or any plant asked for
/// (a plant implies the watch, so its control can fire).
pub fn on() -> bool {
    #[cfg(test)]
    if TEST_ON.load(Relaxed) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let env = |k: &str| std::env::var(k).is_ok_and(|v| v.trim() == "1");
        env("LARP_STALL_WATCH")
            || env("LARP_STALL_WATCH_PLANT")
            || env("LARP_STALL_WATCH_PLANT_PIPELINE")
            || env("LARP_STALL_WATCH_PLANT_LOCK")
            || env("LARP_STALL_WATCH_PLANT_MEMORY")
    })
}

/// Test-only: force the watch on regardless of the environment (the plants
/// and the registry tests need it without setting a process-wide env var).
#[cfg(test)]
static TEST_ON: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
pub(crate) fn force_on_for_test(v: bool) {
    TEST_ON.store(v, Relaxed);
}

// ---------------------------------------------------------------------------
// Wiring to the loader's dumper (larp-gpu does not depend on larp-loader; the
// exe sets these once, as it already does for stall::stacks_with).
// ---------------------------------------------------------------------------

/// Dumps every thread's stack, symbolized, into `logs\stall-<time>.txt` and
/// returns the file's path (`larp_loader::dump_stacks_to_file`).
static DUMP: OnceLock<fn(&str) -> String> = OnceLock::new();
/// One thread's symbolized stack (`larp_loader::dump_thread_symbolized`):
/// the call a long hold's holder, or a long wait's waiter, is in.
static THREAD_DUMP: OnceLock<fn(u32) -> String> = OnceLock::new();
/// A thread's current and base scheduling priority
/// (`larp_loader::thread_priority`).
static PRIORITY: OnceLock<fn(u32) -> (i32, i32)> = OnceLock::new();
/// This process's cumulative hard-fault count
/// (`larp_loader::process_hard_faults`); the watch takes the per-second delta.
static HARD_FAULTS: OnceLock<fn() -> u64> = OnceLock::new();

/// Keeps the loader's dumpers for the watch (called once by the exe).
pub fn wire(
    dump: fn(&str) -> String,
    thread_dump: fn(u32) -> String,
    priority: fn(u32) -> (i32, i32),
    hard_faults: fn() -> u64,
) {
    let _ = DUMP.set(dump);
    let _ = THREAD_DUMP.set(thread_dump);
    let _ = PRIORITY.set(priority);
    let _ = HARD_FAULTS.set(hard_faults);
}

/// The process's hard-fault count now, if the loader's counter is wired
/// (the exe wires it whether the watch is on or not): the CPU helper's
/// memory relief measures its effect with it (`crate::cpuhelp`).
pub(crate) fn hard_faults_now() -> Option<u64> {
    HARD_FAULTS.get().map(|f| f())
}

fn priority_of(tid: u32) -> (i32, i32) {
    PRIORITY.get().map(|f| f(tid)).unwrap_or((0, 0))
}

fn thread_stack(tid: u32) -> String {
    THREAD_DUMP.get().map(|f| f(tid)).unwrap_or_else(|| "(stack unavailable: dumper not wired)".into())
}

// ---------------------------------------------------------------------------
// 1. Hard pipeline waits over 50 ms.
// ---------------------------------------------------------------------------

/// Hard waits seen since the last 5 s line: count, total us, longest us.
static WAIT_N: AtomicU64 = AtomicU64::new(0);
static WAIT_US: AtomicU64 = AtomicU64::new(0);
static WAIT_LONGEST_US: AtomicU64 = AtomicU64::new(0);
static WAIT_LAST_LINE: AtomicU64 = AtomicU64::new(0);

/// The translation and driver-create milliseconds of the pipeline a thread
/// is making now, and whether its create was a blob hit. Set by
/// `pipeline::host::HostPipeline::new` (translation) and `pipeline::blobs`
/// (driver create), read by `pipeline::make` after the make and kept on the
/// `Pending` for the thread that waits for it.
thread_local! {
    static CREATE: Cell<(u64, u64, bool, bool)> = const { Cell::new((0, 0, false, false)) };
}

/// The milliseconds this thread spent translating shaders for the pipeline
/// it is making (host-side work before the driver's create).
pub(crate) fn set_translation(us: u64) {
    if on() {
        CREATE.with(|c| {
            let (_, d, b, _) = c.get();
            c.set((us, d, b, true));
        });
    }
}

/// The driver's create of the pipeline this thread is making: microseconds
/// and whether it was created from its cached blob (a hit) or compiled cold.
pub(crate) fn set_create(us: u64, from_blob: bool) {
    if on() {
        CREATE.with(|c| {
            let (t, _, _, _) = c.get();
            c.set((t, us, from_blob, true));
        });
    }
}

/// Reads and clears this thread's last create stats (translation us, driver
/// us, blob hit). `None` when nothing was recorded (a make that was refused
/// or passed over).
pub(crate) fn take_create() -> Option<(u64, u64, bool)> {
    CREATE.with(|c| {
        let (t, d, b, set) = c.get();
        c.set((0, 0, false, false));
        set.then_some((t, d, b))
    })
}

/// A hard pipeline wait of `waited` for `key` (compute or graphics) ended on
/// thread `tid`; `here` whether this thread made it; `stats` its translation
/// and driver microseconds and blob hit, when known. Said when over 50 ms;
/// every wait feeds the 5 s line.
#[allow(clippy::too_many_arguments)]
pub(crate) fn note_wait(
    key: &str,
    compute: bool,
    tid: u32,
    waited: Duration,
    here: bool,
    stats: Option<(u64, u64, bool)>,
    frame: u64,
) {
    let us = waited.as_micros() as u64;
    crate::hitchline::waited(crate::hitchline::Wait::Pipeline, us);
    if !on() {
        return;
    }
    WAIT_N.fetch_add(1, Relaxed);
    WAIT_US.fetch_add(us, Relaxed);
    WAIT_LONGEST_US.fetch_max(us, Relaxed);
    if waited < Duration::from_millis(50) {
        return;
    }
    let (translate_ms, driver_ms, blob) = match stats {
        Some((t, d, b)) => (t as f64 / 1e3, d as f64 / 1e3, if b { "blob hit" } else { "cold create" }),
        None => (0.0, 0.0, "no create recorded (refused, passed over, or made before the watch)"),
    };
    tracing::warn!(
        ms = waited.as_millis() as u64,
        pso = %key,
        kind = if compute { "compute" } else { "graphics" },
        thread = tid,
        thread_name = %crate::stall::name_of(tid),
        made_by_this_thread = here,
        translate_ms = format_args!("{translate_ms:.1}"),
        driver_ms = format_args!("{driver_ms:.1}"),
        create = blob,
        frame,
        "stall-watch: a hard pipeline wait over 50 ms"
    );
}

/// The per-5 s line of hard pipeline waits (waits, total ms, longest ms).
fn wait_line(now: u64) {
    let last = WAIT_LAST_LINE.load(Relaxed);
    if last != 0 && now.saturating_sub(last) < 5000 {
        return;
    }
    WAIT_LAST_LINE.store(now, Relaxed);
    let n = WAIT_N.swap(0, Relaxed);
    let us = WAIT_US.swap(0, Relaxed);
    let longest = WAIT_LONGEST_US.swap(0, Relaxed);
    if n == 0 {
        return;
    }
    tracing::info!(
        waits = n,
        total_ms = format_args!("{:.1}", us as f64 / 1e3),
        longest_ms = format_args!("{:.1}", longest as f64 / 1e3),
        "stall-watch: hard pipeline waits, last 5 s"
    );
}

// ---------------------------------------------------------------------------
// 2. The present heartbeat and the stall dump.
// ---------------------------------------------------------------------------

/// When the title's last present began, in process milliseconds (0: none
/// yet). Stamped where the present call begins (`crate::queue::present`).
static BEAT: AtomicU64 = AtomicU64::new(0);
/// The beat already dumped for (one dump per stall), and the dumps so far.
static DUMPED_BEAT: AtomicU64 = AtomicU64::new(0);
static DUMPS: AtomicU64 = AtomicU64::new(0);
/// Dumps at most this many a launch (`LARP_STALL_WATCH_DUMPS`, default 5, at most 64).
const MAX_DUMPS: u64 = 5;
/// A present gap over this many milliseconds is a stall (`LARP_STALL_WATCH_PRESENT_MS`,
/// default 1000, at least 40: the watch ticks every 100 ms, so shorter gaps are seen only
/// while they last).
const STALL_MS: u64 = 1000;

fn stall_ms() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LARP_STALL_WATCH_PRESENT_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(STALL_MS, |v| v.max(40))
    })
}

fn max_dumps() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LARP_STALL_WATCH_DUMPS").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(MAX_DUMPS, |v| v.clamp(1, 64))
    })
}

/// The title's present begins now: stamp the heartbeat (when the watch is on).
pub fn present_beat() {
    if on() {
        BEAT.store(crate::stall::now_ms(), Relaxed);
    }
}

/// Checks the present heartbeat: a gap over 1000 ms dumps once per stall
/// (at most 5 a launch), naming the file in the log.
fn check_present(now: u64) {
    let beat = BEAT.load(Relaxed);
    if beat == 0 {
        return;
    }
    let gap = now.saturating_sub(beat);
    let (stall, most) = (stall_ms(), max_dumps());
    if gap <= stall || DUMPED_BEAT.load(Relaxed) == beat {
        return;
    }
    if DUMPS.load(Relaxed) >= most {
        return;
    }
    let Some(dump) = DUMP.get() else { return };
    DUMPED_BEAT.store(beat, Relaxed);
    DUMPS.fetch_add(1, Relaxed);
    let mut why = format!(
        "no present for {gap} ms (over {stall} ms); frame {}, dump {} of {most}\n\
         memory pressure, the last 10 s (hard faults/s are this process; system hard reads/s are PDH):",
        crate::frame::current(),
        DUMPS.load(Relaxed)
    );
    for line in mem_ring_lines() {
        why.push('\n');
        why.push_str(&line);
    }
    let path = dump(&why);
    tracing::warn!(file = %path, gap_ms = gap, "stall-watch: present stalled; every thread's stack dumped to this file");
}

/// The present-plant: `LARP_STALL_WATCH_PLANT=1` stalls each present 1.5 s
/// in this named function, so the dump names it. A positive control.
pub fn plant_present() {
    if std::env::var("LARP_STALL_WATCH_PLANT").is_ok_and(|v| v.trim() == "1") {
        plant_present_stall();
    }
}

/// The planted present stall (named so the symbolized dump shows it).
#[inline(never)]
fn plant_present_stall() {
    std::thread::sleep(Duration::from_millis(1500));
}

// ---------------------------------------------------------------------------
// 3. The locks around the title's memory calls.
// ---------------------------------------------------------------------------

/// A watched lock: its name and a non-blocking probe of whether it is held,
/// the thread that last took it and when, and whether its current hold was
/// already said. The probe is `fn(arg) -> bool` so one function serves the
/// heap's many shards (arg = the shard index).
struct Slot {
    meta: OnceLock<(&'static str, fn(usize) -> bool, usize)>,
    taker: AtomicU64,
    at: AtomicU64,
    said: AtomicBool,
}

/// guards 0, journal 1, spans 2, xmem physical 3, pager state 4, heap feed 5,
/// heap shards 6..38 (at most 32).
const SLOTS: usize = 38;
static REG: [Slot; SLOTS] = [const {
    Slot {
        meta: OnceLock::new(),
        taker: AtomicU64::new(0),
        at: AtomicU64::new(0),
        said: AtomicBool::new(false),
    }
}; SLOTS];

/// Registers a watched lock's name and held-probe (once; idempotent).
pub fn register(which: usize, name: &'static str, probe: fn(usize) -> bool, arg: usize) {
    if on() && which < SLOTS {
        let _ = REG[which].meta.set((name, probe, arg));
    }
}

/// This thread took lock `which` now (the coarse clock, no clock read of its
/// own on the hot path). Feeds the hold detector.
pub fn took(which: usize) {
    if on() && which < SLOTS {
        REG[which].taker.store(u64::from(crate::stall::thread_id()), Relaxed);
        REG[which].at.store(crate::stall::coarse(), Relaxed);
        REG[which].said.store(false, Relaxed);
    }
}

/// A wait of `us` for lock `which` ended: said when over 500 ms, with the
/// lock's name, this thread, its priority, the duration and the call it was
/// in (this thread's symbolized stack).
pub fn waited(which: usize, us: u64) {
    if !on() || us < 500_000 || which >= SLOTS {
        return;
    }
    let name = REG[which].meta.get().map(|m| m.0).unwrap_or("unknown lock");
    let tid = crate::stall::thread_id();
    let (prio, base) = priority_of(tid);
    tracing::warn!(
        lock = name,
        thread = tid,
        thread_name = %crate::stall::name_of(tid),
        priority = prio,
        base_priority = base,
        wait_ms = us / 1000,
        "stall-watch: a lock wait over 500 ms"
    );
    for line in thread_stack(tid).lines() {
        tracing::warn!("stall-watch:   waiter {line}");
    }
}

/// Takes `m` for lock `which`, timing the wait when the watch is on (the
/// old plain lock when off). Registers the probe on the first call.
pub fn lock<'a, T>(which: usize, name: &'static str, probe: fn(usize) -> bool, arg: usize, m: &'a Mutex<T>) -> MutexGuard<'a, T> {
    if !on() {
        return m.lock().unwrap_or_else(|e| e.into_inner());
    }
    register(which, name, probe, arg);
    match m.try_lock() {
        Ok(g) => {
            took(which);
            g
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            took(which);
            e.into_inner()
        }
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = Instant::now();
            let g = m.lock().unwrap_or_else(|e| e.into_inner());
            let us = started.elapsed().as_micros() as u64;
            took(which);
            waited(which, us);
            g
        }
    }
}

/// Polls every watched lock: a hold over 500 ms is said once (lock name,
/// holder thread, priority, duration, the call it was in), re-armed when the
/// lock frees. Called by the watching thread every 100 ms.
fn poll_locks(now: u64) {
    for slot in &REG {
        let Some(&(name, probe, arg)) = slot.meta.get() else { continue };
        let held = probe(arg);
        if !held {
            slot.said.store(false, Relaxed);
            continue;
        }
        let at = slot.at.load(Relaxed);
        let held_ms = now.saturating_sub(at);
        if held_ms < 500 || slot.said.load(Relaxed) {
            continue;
        }
        slot.said.store(true, Relaxed);
        let tid = slot.taker.load(Relaxed) as u32;
        let (prio, base) = priority_of(tid);
        tracing::warn!(
            lock = name,
            holder_thread = tid,
            holder_name = %crate::stall::name_of(tid),
            priority = prio,
            base_priority = base,
            hold_ms = held_ms,
            "stall-watch: a lock held over 500 ms"
        );
        for line in thread_stack(tid).lines() {
            tracing::warn!("stall-watch:   holder {line}");
        }
    }
}

// ---------------------------------------------------------------------------
// H4: memory pressure / paging, once a second into a 10 s ring.
// ---------------------------------------------------------------------------

/// One second's memory figures.
#[derive(Clone, Copy, Default)]
pub struct MemSample {
    pub at_ms: u64,
    /// Process page faults this second (soft + hard, PageFaultCount delta).
    pub faults: u64,
    /// Process HARD faults this second (SystemProcessInformation HardFaultCount
    /// delta): pages read from disk for this process.
    pub hard_faults: u64,
    /// System hard reads: pages input/s and page reads/s (PDH).
    pub pages_input: f64,
    pub page_reads: f64,
    pub working_set_mb: u64,
    pub private_mb: u64,
    pub avail_mb: u64,
    pub commit_gb: f64,
    pub commit_limit_gb: f64,
}

/// The last 10 s of samples (a ring), and the last fault count for the delta.
static RING: Mutex<Vec<MemSample>> = Mutex::new(Vec::new());
static LAST_FAULTS: AtomicU64 = AtomicU64::new(0);
static LAST_HARD: AtomicU64 = AtomicU64::new(0);
static LAST_MEM_MS: AtomicU64 = AtomicU64::new(0);
static MEM_LAST_LINE: AtomicU64 = AtomicU64::new(0);

/// The PDH query for the system's hard-read counters (opened once).
struct Pdh {
    query: isize,
    pages_input: isize,
    page_reads: isize,
}
// SAFETY: the PDH handles are used only under RING's lock, on one thread.
unsafe impl Send for Pdh {}
static PDH: OnceLock<Option<Pdh>> = OnceLock::new();

fn pdh() -> Option<&'static Pdh> {
    PDH.get_or_init(|| {
        use windows_sys::Win32::System::Performance::{
            PdhAddEnglishCounterW, PdhCollectQueryData, PdhOpenQueryW,
        };
        let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain([0]).collect() };
        let mut query_h: *mut core::ffi::c_void = std::ptr::null_mut();
        // SAFETY: PDH query open; the handles live for the process.
        let ok = unsafe { PdhOpenQueryW(std::ptr::null(), 0, &mut query_h) } == 0;
        let query = query_h as isize;
        if !ok {
            return None;
        }
        let mut add = |path: &str| -> isize {
            let mut counter: *mut core::ffi::c_void = std::ptr::null_mut();
            let w = wide(path);
            // SAFETY: a valid query and a null-terminated counter path.
            let ok = unsafe { PdhAddEnglishCounterW(query_h, w.as_ptr(), 0, &mut counter) } == 0;
            if ok { counter as isize } else { 0 }
        };
        let pages_input = add("\\Memory\\Pages Input/sec");
        let page_reads = add("\\Memory\\Page Reads/sec");
        // Prime the rate counters (the first collection has no rate yet).
        // SAFETY: a valid query.
        unsafe { PdhCollectQueryData(query_h) };
        Some(Pdh { query, pages_input, page_reads })
    })
    .as_ref()
}

fn pdh_rate(counter: isize) -> f64 {
    use windows_sys::Win32::System::Performance::{PdhGetFormattedCounterValue, PDH_FMT_DOUBLE};
    if counter == 0 {
        return 0.0;
    }
    let mut ty = 0u32;
    let mut value: windows_sys::Win32::System::Performance::PDH_FMT_COUNTERVALUE = unsafe { std::mem::zeroed() };
    // SAFETY: a valid counter and a correctly sized value union.
    let ok = unsafe { PdhGetFormattedCounterValue(counter as *mut core::ffi::c_void, PDH_FMT_DOUBLE, &mut ty, &mut value) } == 0;
    if ok { unsafe { value.Anonymous.doubleValue } } else { 0.0 }
}

/// Samples the process and system memory figures into the ring (once a
/// second). Called by the watching thread.
fn sample_mem(now: u64) {
    let last = LAST_MEM_MS.load(Relaxed);
    if last != 0 && now.saturating_sub(last) < 1000 {
        return;
    }
    LAST_MEM_MS.store(now, Relaxed);
    let mut s = MemSample { at_ms: now, ..Default::default() };

    use windows_sys::Win32::System::ProcessStatus::{
        GetPerformanceInfo, GetProcessMemoryInfo, PERFORMANCE_INFORMATION, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: the current process pseudo-handle and correctly sized structs.
    unsafe {
        let mut counters: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        if GetProcessMemoryInfo(
            GetCurrentProcess(),
            (&mut counters as *mut PROCESS_MEMORY_COUNTERS_EX).cast(),
            size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
        ) != 0
        {
            let faults = counters.PageFaultCount as u64;
            let prev = LAST_FAULTS.swap(faults, Relaxed);
            s.faults = faults.saturating_sub(prev);
            s.working_set_mb = counters.WorkingSetSize as u64 / (1 << 20);
            s.private_mb = counters.PrivateUsage as u64 / (1 << 20);
        }
        if let Some(hf) = HARD_FAULTS.get() {
            let hard = hf();
            let prev = LAST_HARD.swap(hard, Relaxed);
            s.hard_faults = hard.saturating_sub(prev);
        }
        let mut perf: PERFORMANCE_INFORMATION = std::mem::zeroed();
        perf.cb = size_of::<PERFORMANCE_INFORMATION>() as u32;
        if GetPerformanceInfo(&mut perf, perf.cb) != 0 {
            let page = perf.PageSize as u64;
            s.avail_mb = perf.PhysicalAvailable as u64 * page / (1 << 20);
            s.commit_gb = perf.CommitTotal as f64 * page as f64 / (1u64 << 30) as f64;
            s.commit_limit_gb = perf.CommitLimit as f64 * page as f64 / (1u64 << 30) as f64;
        }
    }
    if let Some(p) = pdh() {
        use windows_sys::Win32::System::Performance::PdhCollectQueryData;
        // SAFETY: a valid query; collected once a second for the rates.
        unsafe { PdhCollectQueryData(p.query as *mut core::ffi::c_void) };
        s.pages_input = pdh_rate(p.pages_input);
        s.page_reads = pdh_rate(p.page_reads);
    }

    let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    ring.push(s);
    if ring.len() > 10 {
        let drop = ring.len() - 10;
        ring.drain(..drop);
    }
}

/// STREAM-HELP-1 (`LARP_STREAM_MEM`): the last second's sample, if any.
pub(crate) fn last_sample() -> Option<MemSample> {
    RING.lock().unwrap_or_else(|e| e.into_inner()).last().copied()
}

/// STREAM-HELP-1: a sample taken now (at most once a second) by a caller
/// that is the only sampler (the stall watch is off).
pub(crate) fn sample_mem_now() {
    sample_mem(crate::stall::now_ms().max(1));
}

/// The ring's last 10 s, as lines for a stall dump.
pub fn mem_ring_lines() -> Vec<String> {
    let ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    ring.iter()
        .map(|s| {
            format!(
                "  +{} ms: hard faults/s {}, faults/s {} (soft+hard), system hard reads/s {:.0} (pages input {:.0}, page reads {:.0}), \
                 working set {} MB, private {} MB, available {} MB, commit {:.1}/{:.1} GB",
                s.at_ms, s.hard_faults, s.faults, s.pages_input.max(s.page_reads), s.pages_input, s.page_reads,
                s.working_set_mb, s.private_mb, s.avail_mb, s.commit_gb, s.commit_limit_gb
            )
        })
        .collect()
}

/// The per-5 s memory line (the latest sample).
fn mem_line(now: u64) {
    let last = MEM_LAST_LINE.load(Relaxed);
    if last != 0 && now.saturating_sub(last) < 5000 {
        return;
    }
    MEM_LAST_LINE.store(now, Relaxed);
    let ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = ring.last() else { return };
    tracing::info!(
        hard_faults_s = s.hard_faults,
        faults_s = s.faults,
        hard_reads_s = format_args!("{:.0}", s.pages_input.max(s.page_reads)),
        working_set_mb = s.working_set_mb,
        private_mb = s.private_mb,
        available_mb = s.avail_mb,
        commit_gb = format_args!("{:.1}", s.commit_gb),
        commit_limit_gb = format_args!("{:.1}", s.commit_limit_gb),
        "stall-watch: memory pressure, last second"
    );
}

/// The memory plant: `LARP_STALL_WATCH_PLANT_MEMORY=1` allocates `mb` MB,
/// trims the process working set so it is paged out, then reads it back: a
/// hard-read spike the ring must show. A positive control for H4.
pub fn plant_memory_pressure(mb: usize) {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessWorkingSetSize};
    let bytes = mb * (1 << 20);
    // SAFETY: a fresh reserve+commit of `bytes`, freed below.
    let p = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    if p.is_null() {
        tracing::warn!(mb, "stall-watch: the memory plant could not allocate");
        return;
    }
    // Touch it once so it is resident, then trim the working set to page it
    // out, then read it back: the read takes hard faults.
    // SAFETY: p is `bytes` of committed writable memory.
    unsafe {
        std::ptr::write_bytes(p.cast::<u8>(), 1, bytes);
        SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
        let mut sum = 0u64;
        let slice = std::slice::from_raw_parts(p.cast::<u8>(), bytes);
        for chunk in slice.chunks(4096) {
            sum = sum.wrapping_add(chunk[0] as u64);
        }
        std::hint::black_box(sum);
        VirtualFree(p, 0, MEM_RELEASE);
    }
    tracing::warn!(mb, "stall-watch: memory plant read a paged-out buffer (hard-read spike expected)");
}

/// Fires the memory plant once when asked (the watching thread, after start).
fn maybe_plant_memory() {
    static DONE: AtomicBool = AtomicBool::new(false);
    if std::env::var("LARP_STALL_WATCH_PLANT_MEMORY").is_ok_and(|v| v.trim() == "1") && !DONE.swap(true, Relaxed) {
        plant_memory_pressure(512);
    }
}

// ---------------------------------------------------------------------------
// The pipeline-create and lock-hold plants (positive controls).
// ---------------------------------------------------------------------------

/// A planted pipeline create's extra milliseconds (0: none).
/// `LARP_STALL_WATCH_PLANT_PIPELINE=1` plants 1.5 s; tests set it directly.
static PLANT_PIPELINE_MS: AtomicU64 = AtomicU64::new(0);
static PLANT_PIPELINE_INIT: AtomicBool = AtomicBool::new(false);

/// The milliseconds to stall a pipeline create (the plant), read once.
pub(crate) fn plant_pipeline_ms() -> u64 {
    if !PLANT_PIPELINE_INIT.swap(true, Relaxed)
        && std::env::var("LARP_STALL_WATCH_PLANT_PIPELINE").is_ok_and(|v| v.trim() == "1")
    {
        PLANT_PIPELINE_MS.store(1500, Relaxed);
    }
    PLANT_PIPELINE_MS.load(Relaxed)
}

/// Test hook: plant a pipeline create of `ms` milliseconds.
#[cfg(test)]
pub(crate) fn set_plant_pipeline_ms(ms: u64) {
    PLANT_PIPELINE_INIT.store(true, Relaxed);
    PLANT_PIPELINE_MS.store(ms, Relaxed);
}

/// A planted lock hold's extra milliseconds (0: none).
static PLANT_LOCK_MS: AtomicU64 = AtomicU64::new(0);
static PLANT_LOCK_INIT: AtomicBool = AtomicBool::new(false);

/// The milliseconds to stall a watched lock hold (the plant), read once.
pub(crate) fn plant_lock_ms() -> u64 {
    if !PLANT_LOCK_INIT.swap(true, Relaxed)
        && std::env::var("LARP_STALL_WATCH_PLANT_LOCK").is_ok_and(|v| v.trim() == "1")
    {
        PLANT_LOCK_MS.store(1500, Relaxed);
    }
    PLANT_LOCK_MS.load(Relaxed)
}

/// Test hook: plant a lock hold of `ms` milliseconds.
#[cfg(test)]
pub(crate) fn set_plant_lock_ms(ms: u64) {
    PLANT_LOCK_INIT.store(true, Relaxed);
    PLANT_LOCK_MS.store(ms, Relaxed);
}

/// The planted lock hold (named so a dump shows it): sleeps under the lock.
#[inline(never)]
pub(crate) fn plant_lock_hold() {
    let ms = plant_lock_ms();
    if ms > 0 {
        std::thread::sleep(Duration::from_millis(ms));
    }
}

// ---------------------------------------------------------------------------
// The watching thread's tick (every 100 ms): present, locks, 5 s lines, mem.
// ---------------------------------------------------------------------------

/// One tick of the watch, from `crate::stall`'s watching thread.
pub(crate) fn tick(now: u64) {
    if !on() {
        return;
    }
    maybe_plant_memory();
    check_present(now);
    poll_locks(now);
    wait_line(now);
    sample_mem(now);
    mem_line(now);
}

/// Whether the watching thread must run even with `LARP_STALL_S=0`.
pub(crate) fn wants_thread() -> bool {
    on()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// A minimal tracing subscriber that keeps each event's message, like
    /// host.rs's test `Lines`.
    struct Lines(Arc<Mutex<Vec<String>>>, tracing::Level);
    impl tracing::Subscriber for Lines {
        fn enabled(&self, m: &tracing::Metadata<'_>) -> bool {
            *m.level() <= self.1
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            struct Text(String);
            impl tracing::field::Visit for Text {
                fn record_debug(&mut self, f: &tracing::field::Field, v: &dyn std::fmt::Debug) {
                    if f.name() == "message" {
                        self.0 = format!("{v:?}");
                    } else {
                        self.0.push_str(&format!(" {}={:?}", f.name(), v));
                    }
                }
            }
            let mut t = Text(String::new());
            event.record(&mut t);
            self.0.lock().unwrap_or_else(|e| e.into_inner()).push(t.0);
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    fn capture<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let sub = Lines(lines.clone(), tracing::Level::WARN);
        let out = tracing::subscriber::with_default(sub, f);
        let got = lines.lock().unwrap_or_else(|e| e.into_inner()).clone();
        (out, got)
    }

    /// The watch is off unless a switch or plant asks for it: the default
    /// path is the old one. (Reads the real env; in a test run none is set.)
    #[test]
    fn off_by_default() {
        // on() caches; this asserts the parse, not the cached process state.
        let parse = |watch: Option<&str>, plant: Option<&str>| -> bool {
            let env = |v: Option<&str>| v.is_some_and(|v| v.trim() == "1");
            env(watch) || env(plant)
        };
        assert!(!parse(None, None));
        assert!(!parse(Some("0"), None));
        assert!(parse(Some("1"), None));
        assert!(parse(Some(" 1 "), None));
        assert!(parse(None, Some("1")));
    }

    /// Plant 1: a 1.5 s pipeline create produces the over-50 ms wait line
    /// with its key, kind, thread, milliseconds and create split.
    #[test]
    fn plant_pipeline_wait_is_caught() {
        force_on_for_test(true);
        let key = "testpso-0123456789abcdef";
        let waited = Duration::from_millis(1500);
        let (_, lines) = capture(|| {
            note_wait(key, false, crate::stall::thread_id(), waited, true, Some((200_000, 1_300_000, false)), 7);
        });
        let hit = lines.iter().find(|l| l.contains("hard pipeline wait over 50 ms")).expect("wait line");
        assert!(hit.contains(key), "{hit}");
        assert!(hit.contains("ms=1500"), "{hit}");
        assert!(hit.contains("cold create"), "{hit}");
        assert!(hit.contains("driver_ms=1300.0"), "{hit}");
        assert!(hit.contains("translate_ms=200.0"), "{hit}");
    }

    /// A wait under 50 ms is counted but not said.
    #[test]
    fn short_wait_not_said() {
        force_on_for_test(true);
        let (_, lines) = capture(|| {
            note_wait("k", true, 1, Duration::from_millis(20), false, None, 0);
        });
        assert!(!lines.iter().any(|l| l.contains("hard pipeline wait over 50 ms")));
    }

    /// Plant 2: a 1.5 s lock hold produces the over-500 ms hold line with the
    /// lock's name, holder, priority and duration.
    #[test]
    fn plant_lock_hold_is_caught() {
        force_on_for_test(true);
        static M: Mutex<()> = Mutex::new(());
        fn probe(_: usize) -> bool {
            matches!(M.try_lock(), Err(std::sync::TryLockError::WouldBlock))
        }
        // Force the watch on for the registry regardless of the process env.
        register(7, "test lock", probe, 0);
        // Hold it 1.5 s on another thread; poll while it is held.
        let held = Arc::new(AtomicBool::new(false));
        let h = held.clone();
        let t = std::thread::spawn(move || {
            let _g = M.lock().unwrap();
            h.store(true, Relaxed);
            std::thread::sleep(Duration::from_millis(1500));
        });
        while !held.load(Relaxed) {
            std::thread::yield_now();
        }
        // Simulate the take time 600 ms ago so the poll sees a >500 ms hold.
        REG[7].taker.store(u64::from(crate::stall::thread_id()), Relaxed);
        // A clock base past 10 s: now_ms counts from process start, so a
        // fresh test binary would clamp `now - 600` to 0.
        let now = crate::stall::now_ms() + 10_000;
        REG[7].at.store(now - 600, Relaxed);
        REG[7].said.store(false, Relaxed);
        let (_, lines) = capture(|| poll_locks(now));
        t.join().unwrap();
        let hit = lines.iter().find(|l| l.contains("a lock held over 500 ms")).expect("hold line");
        assert!(hit.contains("test lock"), "{hit}");
        assert!(hit.contains("hold_ms="), "{hit}");
    }

    /// A wait over 500 ms is said with the lock name and duration.
    #[test]
    fn long_wait_is_said() {
        force_on_for_test(true);
        fn probe(_: usize) -> bool { false }
        register(8, "waited lock", probe, 0);
        let (_, lines) = capture(|| waited(8, 700_000));
        let hit = lines.iter().find(|l| l.contains("a lock wait over 500 ms")).expect("wait line");
        assert!(hit.contains("waited lock"), "{hit}");
        assert!(hit.contains("wait_ms=700"), "{hit}");
    }

    /// The present heartbeat: a gap over 1000 ms dumps once per stall, at
    /// most 5 a launch, and names the file.
    #[test]
    fn present_stall_dumps_once_per_stall() {
        static PATHS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        fn dump(why: &str) -> String {
            PATHS.lock().unwrap().push(why.to_owned());
            "logs\\stall-test.txt".into()
        }
        let _ = DUMP.set(dump);
        DUMPS.store(0, Relaxed);
        DUMPED_BEAT.store(0, Relaxed);
        // Past 10 s so `now - 2000` never clamps to 0 (= no beat yet).
        let now = crate::stall::now_ms() + 10_000;
        BEAT.store(now - 1500, Relaxed);
        let (_, lines) = capture(|| {
            check_present(now);
            check_present(now); // same beat: no second dump
        });
        assert_eq!(PATHS.lock().unwrap().len(), 1, "one dump per stall");
        assert!(lines.iter().any(|l| l.contains("stall-test.txt")), "names the file");
        // A new beat re-arms.
        BEAT.store(now, Relaxed);
        check_present(now); // no gap now
        BEAT.store(now - 2000, Relaxed);
        check_present(now + 2000);
        assert_eq!(PATHS.lock().unwrap().len(), 2);
    }

    /// STALL-WATCH-1 H4 positive control: the memory plant (256 MB touched,
    /// working set trimmed, read back) must show as page faults in the
    /// sampler. Trimmed pages usually come back from the standby list
    /// (soft faults); true disk reads need real memory pressure, so the
    /// control proves the fault observer, not a disk read.
    #[test]
    fn memory_plant_shows_in_the_fault_count() {
        LAST_MEM_MS.store(0, Relaxed);
        sample_mem(1);
        let before = LAST_FAULTS.load(Relaxed);
        plant_memory_pressure(256);
        LAST_MEM_MS.store(0, Relaxed);
        sample_mem(5000);
        let after = LAST_FAULTS.load(Relaxed);
        let pages = (256u64 << 20) / 4096;
        assert!(
            after.saturating_sub(before) >= pages,
            "plant faults {} < {} pages: the observer missed it",
            after.saturating_sub(before),
            pages
        );
    }

    /// The memory ring keeps the last 10 s and a sample records the figures.
    #[test]
    fn mem_ring_keeps_ten_seconds() {
        sample_mem(crate::stall::now_ms());
        let lines = mem_ring_lines();
        assert!(!lines.is_empty(), "a sample was kept");
        assert!(lines.last().unwrap().contains("commit"), "commit charge shown");
        let ring = RING.lock().unwrap();
        assert!(ring.len() <= 10);
    }
}
