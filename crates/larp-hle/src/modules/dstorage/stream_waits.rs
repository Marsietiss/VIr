//! LARP_STREAM_WAITS=1. All durations are elapsed, including scheduling.
//! Request rows overlap. Only title.* rows measure time spent in blocking
//! calls. A poll loop contributes once, summing just its Sleep calls.
//! The queue exposes status arrays only (no fence/event implementation).
use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicI32, AtomicU8, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use super::{E_PENDING, MEMORY_SOURCE, Served};
use windows_sys::Win32::System::Threading::{WaitOnAddress, WakeByAddressAll};

fn switch(value: Option<&str>) -> bool {
    value == Some("1")
}

static COUNT: LazyLock<bool> =
    LazyLock::new(|| switch(std::env::var("LARP_STREAM_WAITS").ok().as_deref()));
static WAKE: LazyLock<bool> =
    LazyLock::new(|| switch(std::env::var("LARP_STREAM_WAKE").ok().as_deref()));

pub(crate) fn enabled() -> bool {
    *COUNT
}

pub(crate) fn start() -> Option<Instant> {
    enabled().then(Instant::now)
}

const SOURCES: [&str; 6] = ["store", "file", "decompress", "memory", "failed", "empty"];
const EMPTY: usize = 5;

fn source(served: Served, options: u64) -> usize {
    match served {
        Served::Stored => 0,
        Served::Plain if options & MEMORY_SOURCE == 0 => 1,
        Served::Decoded => 2,
        Served::Plain => 3,
        Served::Failed => 4,
    }
}

fn bucket(ns: u64) -> usize {
    match ns {
        ..1_000_000 => 0,
        ..16_000_000 => 1,
        ..50_000_000 => 2,
        ..=150_000_000 => 3,
        _ => 4,
    }
}

#[repr(align(64))]
pub(crate) struct Row {
    // Low bit selects the active window. Each writer holds two units
    // until all three counters are in. Rotate only between whole samples.
    active: AtomicU64,
    windows: [Window; 2],
}

struct Window {
    bins: [AtomicU64; 5],
    total_ns: AtomicU64,
    // Keep the frame of the longest sample indivisible from its duration.
    peak: AtomicU64,
}

impl Row {
    const fn new() -> Self {
        Self {
            active: AtomicU64::new(0),
            windows: [const { Window::new() }; 2],
        }
    }

    fn add(&self, elapsed: Duration, frame: u64) {
        let index = self.active.fetch_add(2, Acquire) & 1;
        self.windows[index as usize].add(elapsed, frame);
        self.active.fetch_sub(2, Release);
    }

    fn append(&self, line: &mut String, name: &str, kind: &str) {
        let index = self.active.load(Relaxed) & 1;
        // Never block a frame on a descheduled writer. A busy row carries
        // into the next report if it cannot be rotated here.
        for _ in 0..16 {
            if self
                .active
                .compare_exchange(index, index ^ 1, AcqRel, Relaxed)
                .is_ok()
            {
                self.windows[index as usize].append(line, name, kind);
                return;
            }
            std::hint::spin_loop();
        }
    }
}

impl Window {
    const fn new() -> Self {
        Self {
            bins: [const { AtomicU64::new(0) }; 5],
            total_ns: AtomicU64::new(0),
            peak: AtomicU64::new(0),
        }
    }

    fn add(&self, elapsed: Duration, frame: u64) {
        let ns = elapsed.as_nanos() as u64;
        let us = (ns / 1000).min(u32::MAX as u64);
        self.total_ns.fetch_add(ns, Relaxed);
        self.peak
            .fetch_max((us << 32) | (frame & 0xffff_ffff), Relaxed);
        self.bins[bucket(ns)].fetch_add(1, Relaxed);
    }

    fn append(&self, line: &mut String, name: &str, kind: &str) {
        use std::fmt::Write;
        let bins = self.bins.each_ref().map(|n| n.swap(0, Relaxed));
        let n = bins.iter().sum::<u64>();
        let total = self.total_ns.swap(0, Relaxed);
        let peak = self.peak.swap(0, Relaxed);
        if n != 0 {
            let _ = write!(
                line,
                " {name}.{kind} n={n} total_ms={:.3} max_ms={:.3} max_frame={} hist={bins:?};",
                total as f64 / 1e6,
                (peak >> 32) as f64 / 1e3,
                peak as u32
            );
        }
    }
}

const N: usize = SOURCES.len();
static LAND: [Row; N] = [const { Row::new() }; N];
static SIGNAL: [Row; N] = [const { Row::new() }; N];
static STATUS: [Row; N] = [const { Row::new() }; N];
static WAIT: [Row; N] = [const { Row::new() }; N];
pub(crate) static READ_FILE: Row = Row::new();
pub(crate) static FREAD: Row = Row::new();
pub(super) static FULL: Row = Row::new();
pub(super) static CLOSE: Row = Row::new();

pub(crate) fn finish(row: &Row, start: Option<Instant>) {
    if let Some(start) = start {
        row.add(start.elapsed(), larp_gpu::frame::current());
    }
}

pub(super) fn report() {
    let frame = larp_gpu::frame::current();
    let mut line = String::new();
    for (name, rows) in [
        ("submit-land", &LAND),
        ("enqueue-signal", &SIGNAL),
        ("submit-status-last", &STATUS),
        ("title.poll-last", &WAIT),
    ] {
        for (row, kind) in rows.iter().zip(SOURCES) {
            row.append(&mut line, name, kind);
        }
    }
    for (kind, row) in [
        ("ReadFile", &READ_FILE),
        ("fread", &FREAD),
        ("queue-full", &FULL),
        ("close", &CLOSE),
    ] {
        row.append(&mut line, "title", kind);
    }
    tracing::info!(
        "stream-waits frame={frame} wake={} hist_ms=[<1,1-16,16-50,50-150,>150]{line}",
        *WAKE
    );
}

// A request belongs to the next status, including across Submit calls.
// Jobs finish out of order. Keep the enqueue time and actual source until
// publication, then reuse the buffer. No new lock or per-request allocation.
#[derive(Default)]
pub(super) struct Batches {
    published: usize,
    groups: VecDeque<Vec<(Instant, usize)>>,
    spare: Vec<(Instant, usize)>,
}

impl Batches {
    pub(super) fn ticket(&self, pending: usize) -> usize {
        self.published + pending
    }

    pub(super) fn landed(
        &mut self,
        ticket: usize,
        enqueue: Instant,
        submit: Instant,
        served: Served,
        options: u64,
    ) {
        let kind = source(served, options);
        LAND[kind].add(submit.elapsed(), larp_gpu::frame::current());
        let index = ticket - self.published;
        while self.groups.len() <= index {
            self.groups.push_back(std::mem::take(&mut self.spare));
        }
        self.groups[index].push((enqueue, kind));
    }

    pub(super) fn publish(&mut self, entry: &Entry, result: i32, submit: Option<Instant>) {
        let Some(submit) = submit else {
            entry.signal(result, EMPTY);
            return;
        };
        self.published += 1;
        let mut group = self.groups.pop_front().unwrap_or_default();
        let last = group.last().map_or(EMPTY, |r| r.1);
        entry.signal(result, last);
        let now = Instant::now();
        let frame = larp_gpu::frame::current();
        STATUS[last].add(now.duration_since(submit), frame);
        for (enqueue, kind) in group.drain(..) {
            SIGNAL[kind].add(now.duration_since(enqueue), frame);
        }
        if group.capacity() > self.spare.capacity() {
            self.spare = group;
        }
    }
}

#[derive(Default)]
pub(super) struct Entry {
    result: AtomicI32,
    generation: AtomicU32,
    last: AtomicU8,
}

impl Entry {
    pub(super) fn pending(&self) {
        if enabled() || *WAKE {
            self.generation.fetch_add(1, Relaxed);
        }
        self.result.store(E_PENDING, Release);
    }

    fn signal(&self, result: i32, last: usize) {
        if enabled() {
            self.last.store(last as u8, Relaxed);
        }
        self.result.store(result, Release);
        if *WAKE {
            // SAFETY: the aligned atomic lives through this call. Waiters
            // hold their own Arc and check E_PENDING before sleeping.
            unsafe { WakeByAddressAll(self.result.as_ptr().cast()) };
        }
    }
}

struct Poll {
    entries: Arc<[Entry]>,
    index: usize,
    generation: u32,
    polled: Instant,
    slept: Duration,
    site: Option<usize>,
    confirmed: Option<usize>,
}

thread_local! {
    static POLL: Cell<Option<Poll>> = const { Cell::new(None) };
}

pub(super) fn poll(entries: &Arc<[Entry]>, index: usize) -> i32 {
    let entry = &entries[index];
    let result = entry.result.load(Acquire);
    if !enabled() && !*WAKE {
        return result;
    }
    let generation = entry.generation.load(Relaxed);
    let previous = POLL.take().filter(|p| {
        Arc::ptr_eq(&p.entries, entries) && p.index == index && p.generation == generation
    });
    if result == E_PENDING {
        let now = Instant::now();
        let mut p = previous.unwrap_or_else(|| Poll {
            entries: entries.clone(),
            index,
            generation,
            polled: now,
            slept: Duration::ZERO,
            site: None,
            confirmed: None,
        });
        // Only shorten sleeps at a site already seen between two pending
        // polls of this same entry in this same generation on this thread.
        p.confirmed = p.site.take();
        p.polled = now;
        POLL.set(Some(p));
    } else if enabled()
        && let Some(p) = previous
        && !p.slept.is_zero()
    {
        WAIT[entry.last.load(Relaxed) as usize].add(p.slept, larp_gpu::frame::current());
    }
    result
}

pub(crate) fn sleep(site: usize, ms: u32, host: impl FnOnce()) {
    if !enabled() && !*WAKE {
        return host();
    }
    let Some(mut p) = POLL.take() else {
        return host();
    };
    let start = Instant::now();
    if ms != 1 || p.site.is_some() {
        return host();
    }
    if *WAKE
        && site != 0
        && p.confirmed == Some(site)
        && start.duration_since(p.polled) <= Duration::from_millis(1)
    {
        let entry = &p.entries[p.index];
        let pending = E_PENDING;
        // SAFETY: both 32-bit words stay alive. An early signal makes
        // comparison fail immediately. A timeout or spurious wake goes
        // back to the title's own IsComplete test, never a fake success.
        unsafe {
            use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
            let error = GetLastError();
            WaitOnAddress(
                entry.result.as_ptr().cast(),
                (&raw const pending).cast(),
                4,
                ms,
            );
            SetLastError(error);
        }
    } else {
        host();
    }
    p.slept += start.elapsed();
    p.site = Some(site);
    POLL.set(Some(p));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::dstorage::{E_INVALIDARG, S_OK};

    #[test]
    fn switch_defaults_off_and_histogram_keeps_the_longest_frame() {
        for v in [None, Some("0"), Some("yes"), Some("11")] {
            assert!(!switch(v));
        }
        assert!(switch(Some("1")));
        let row = Row::new();
        for (frame, ns) in [
            999_999,
            1_000_000,
            16_000_000,
            50_000_000,
            150_000_000,
            150_001_000,
        ]
        .into_iter()
        .enumerate()
        {
            row.add(Duration::from_nanos(ns), frame as u64);
        }
        let mut line = String::new();
        row.append(&mut line, "test", "file");
        assert!(
            line.contains("n=6 total_ms=368.001 max_ms=150.001 max_frame=5 hist=[1, 1, 1, 2, 1]"),
            "{line}"
        );
        line.clear();
        row.append(&mut line, "test", "file");
        assert!(line.is_empty());
    }

    #[test]
    fn out_of_order_batches_keep_sources_and_status_results() {
        let mut batches = Batches::default();
        let now = Instant::now();
        let entry = Entry::default();
        assert_eq!(source(Served::Plain, MEMORY_SOURCE), 3);
        assert_eq!(source(Served::Failed, 0), 4);
        let first = batches.ticket(0);
        let second = batches.ticket(1);
        batches.landed(second, now, now, Served::Stored, 0);
        batches.landed(first, now, now, Served::Plain, 0);
        batches.landed(first, now, now, Served::Decoded, 0);
        assert_eq!(batches.groups[0].len(), 2);
        entry.pending();
        batches.publish(&entry, E_INVALIDARG, Some(now));
        assert_eq!(entry.result.load(Acquire), E_INVALIDARG);
        if enabled() {
            assert_eq!(entry.last.load(Relaxed), 2);
        }
        assert_eq!(batches.ticket(0), second);
        assert_eq!(batches.groups[0].len(), 1);
        entry.pending();
        batches.publish(&entry, S_OK, Some(now));
        assert_eq!(entry.result.load(Acquire), S_OK);
        if enabled() {
            assert_eq!(entry.last.load(Relaxed), 0);
        }
        assert!(batches.groups.is_empty());
    }

    #[test]
    fn poll_wait_matches_only_same_generation_and_site() {
        let entries: Arc<[Entry]> = Arc::new([Entry::default()]);
        let e = &entries[0];
        let calls = Cell::new(0);
        let host = || {
            calls.set(calls.get() + 1);
            std::thread::sleep(Duration::from_millis(1));
        };
        e.pending();
        assert_eq!(poll(&entries, 0), E_PENDING);
        sleep(42, 1, host);
        assert_eq!(calls.get(), 1);
        assert_eq!(poll(&entries, 0), E_PENDING);
        e.signal(S_OK, 1);
        sleep(42, 1, host);
        assert_eq!(calls.get(), if *WAKE { 1 } else { 2 });
        assert_eq!(poll(&entries, 0), S_OK);
        assert!(POLL.take().is_none());
        let mut line = String::new();
        WAIT[1].append(&mut line, "title.poll-last", "file");
        assert_eq!(
            line.contains("title.poll-last.file n=1"),
            enabled(),
            "{line}"
        );
        e.pending();
        assert_eq!(poll(&entries, 0), E_PENDING);
        sleep(42, 1, host);
        e.pending();
        assert_eq!(poll(&entries, 0), E_PENDING);
        let before = calls.get();
        sleep(42, 1, host);
        assert_eq!(calls.get(), before + 1);
        assert_eq!(poll(&entries, 0), E_PENDING);
        sleep(99, 1, host);
        assert_eq!(calls.get(), before + 2);
        sleep(42, 2, host);
        assert_eq!(calls.get(), before + 3);
        e.signal(S_OK, 1);
        assert_eq!(poll(&entries, 0), S_OK);
    }
}
