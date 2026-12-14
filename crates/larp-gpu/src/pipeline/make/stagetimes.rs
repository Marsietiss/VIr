//! PIPELINE-SPEED-1, `LARP_PIPELINE_STAGE_TIMES=1` (opt-in, read once): where the time of
//! making pipelines goes, by stage. One log line every [`EVERY`] while the workers make any
//! (the interval's numbers), and one for everything since the start at the hold's end and
//! whenever the workers run out of work.
//!
//! Before it a rebuild's log said how many pipelines were made and two sums (translation,
//! workers making); the driver's times by kind were counted but said only at debug level,
//! and nothing said how busy the processors were. Which stage bounds a stretch (our
//! translator, the store of a translation, the driver's compile, the driver's load of a
//! blob, a worker waiting for work or for memory) had to be read from stack samples.
//!
//! Every time is summed over the threads that spent it (thread-milliseconds), so with 16
//! workers side by side an interval of 10 s holds up to 160,000 ms of `workers_making_ms`.
//! `cores_busy` is the process's processor time over the interval's wall time, title threads
//! included: workers making for 160,000 ms with 9 cores busy are waiting inside the driver
//! or for the disk, not computing.
//!
//! Off (unset, the default): no clock is read for the stages this module adds
//! ([`span`], `larp_pipeline::cache_stage`), no line is said and no lock is taken. The
//! counts the blob store and the workers kept before are kept as before. Runtime-only for
//! the warm manifest: nothing a pipeline is made from changes.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::pipeline::blobs;

/// How often the interval's line is said while pipelines are made.
const EVERY: Duration = Duration::from_secs(10);

/// One stage this module times: how many times, and their time in ns, over every thread.
pub(crate) struct Stage([AtomicU64; 2]);

impl Stage {
    const fn new() -> Stage {
        Stage([const { AtomicU64::new(0) }; 2])
    }

    fn read(&self) -> (u64, u64) {
        (self.0[0].load(Relaxed), self.0[1].load(Relaxed))
    }
}

/// Root signatures made by the host (`host::cached_root`'s misses).
pub(crate) static ROOT: Stage = Stage::new();
/// Looks for a blob's file on disk (`blobs::Store::on_disk`'s `fs::metadata`).
pub(crate) static STAT: Stage = Stage::new();

/// Set by [`on`]: what [`span`] reads, without the environment.
static TIMED: AtomicBool = AtomicBool::new(false);

/// Whether `LARP_PIPELINE_STAGE_TIMES` asks for the lines (one start line when set).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var_os("LARP_PIPELINE_STAGE_TIMES");
        let on = super::lows_opt_in("LARP_PIPELINE_STAGE_TIMES", raw.as_deref());
        if on {
            larp_pipeline::cache_stage::enable();
            TIMED.store(true, Relaxed);
        }
        if raw.is_some() {
            tracing::info!(
                on,
                every_s = EVERY.as_secs(),
                "pipelines (LARP_PIPELINE_STAGE_TIMES): the time of making pipelines by stage, a line per interval \
                 while any are made and one since the start at the hold's end (times are thread-ms)"
            );
        }
        on
    })
}

/// The time from its making to its drop, added to `stage`; nothing with the switch off.
pub(crate) struct Span(Option<(&'static Stage, Instant)>);

pub(crate) fn span(stage: &'static Stage) -> Span {
    Span(TIMED.load(Relaxed).then(|| (stage, Instant::now())))
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some((stage, began)) = self.0.take() {
            stage.0[0].fetch_add(1, Relaxed);
            stage.0[1].fetch_add(
                u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Relaxed,
            );
        }
    }
}

/// Every count the lines are made from, as it stood at one moment. A pair is (times, time).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Snap {
    /// The process's processor time (user and kernel), µs.
    pub(super) cpu_us: u64,
    /// Pipelines the workers finished, of them created without a blob and with one, passed
    /// over for a blob on disk, and of those by the warm manifest without a description.
    pub(super) finished: u64,
    pub(super) compiled: u64,
    pub(super) loaded: u64,
    pub(super) passed: u64,
    pub(super) skipped: u64,
    /// Workers waiting for a pipeline to take, and making one, ns.
    pub(super) worker_ns: [u64; 2],
    /// Translations had by the thread that made them, and waited for, ns.
    pub(super) translation_ns: [u64; 2],
    /// The shader cache's hits and misses.
    pub(super) cache: (u64, u64),
    /// `larp_pipeline::cache_stage` (ns): every look-up whole, the conversions, the stores.
    pub(super) lookup: (u64, u64),
    pub(super) convert: (u64, u64),
    pub(super) store: (u64, u64),
    pub(super) stored_bytes: u64,
    /// [`ROOT`] and [`STAT`], ns.
    pub(super) root: (u64, u64),
    pub(super) stat: (u64, u64),
    /// The blob store's own counts, µs.
    pub(super) blobs: blobs::Stages,
}

impl Snap {
    fn read() -> Snap {
        use larp_pipeline::cache_stage as cache;
        let load = |a: &[AtomicU64; 2]| [a[0].load(Relaxed), a[1].load(Relaxed)];
        Snap {
            cpu_us: process_cpu_us(),
            finished: super::FINISHED.load(Relaxed),
            compiled: blobs::MADE.load(Relaxed),
            loaded: blobs::LOADED.load(Relaxed),
            passed: blobs::PASSED_OVER.load(Relaxed),
            skipped: crate::pipeline::manifest::SKIPPED.load(Relaxed),
            worker_ns: load(&super::WORKER_NS),
            translation_ns: load(&crate::pipeline::TRANSLATION_NS),
            cache: crate::shader_cache::counts(),
            lookup: cache::LOOKUP.read(),
            convert: cache::CONVERT.read(),
            store: cache::STORE.read(),
            stored_bytes: cache::STORED_BYTES.load(Relaxed),
            root: ROOT.read(),
            stat: STAT.read(),
            blobs: blobs::stages(),
        }
    }
}

/// The process's processor time so far, user and kernel, in µs.
pub(super) fn process_cpu_us() -> u64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: our own process and four valid out pointers.
    if unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    } == 0
    {
        return 0;
    }
    // (100 ns units)
    let us = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)) / 10;
    us(kernel) + us(user)
}

/// What the workers do at the moment of a line.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Now {
    pub(super) hold: bool,
    /// Pipelines queued or being made.
    pub(super) left: u64,
    pub(super) workers: u64,
    /// How many of them may start a pipeline (`LARP_PSO_MEMORY_LIMIT`; all with it off).
    pub(super) may_start: u64,
    pub(super) busy: u64,
    /// The queue's lanes in the order taken: asked for by a draw or dispatch, compute, the
    /// first set's graphics, later compute, the rest.
    pub(super) lanes: [usize; 5],
}

impl Now {
    fn read() -> Now {
        let workers = super::WORKERS.load(Relaxed);
        let may_start = if super::memlimit::on() {
            super::memlimit::may_start(workers as usize) as u64
        } else {
            workers
        };
        let lanes = {
            let q = super::QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            [
                q.requested.len(),
                q.compute_queued.len(),
                q.first_queued.len(),
                q.later_compute.len(),
                q.queued.len(),
            ]
        };
        Now {
            hold: super::HOLD.load(Relaxed),
            left: super::WAITING.load(Relaxed),
            workers,
            may_start,
            busy: super::BUSY.load(Relaxed),
            lanes,
        }
    }
}

/// The numbers of a line: what changed from `from` to `to` over `wall`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Line {
    pub(super) seconds: f64,
    pub(super) finished: u64,
    pub(super) per_s: f64,
    pub(super) cores_busy: f64,
    pub(super) compiled: u64,
    pub(super) loaded: u64,
    pub(super) passed: u64,
    pub(super) skipped: u64,
    pub(super) waiting_ms: f64,
    pub(super) making_ms: f64,
    pub(super) translating_ms: f64,
    pub(super) translation_waits_ms: f64,
    pub(super) cache_hits: u64,
    pub(super) cache_misses: u64,
    pub(super) lookups: String,
    pub(super) conversions: String,
    pub(super) stores: String,
    pub(super) stored_mb: f64,
    pub(super) roots: String,
    pub(super) stats: String,
    pub(super) blob_reads: String,
    pub(super) with_blob: String,
    pub(super) without_blob: String,
    pub(super) get_cached_blob: String,
    pub(super) blob_writes: String,
    pub(super) blob_written_mb: f64,
    /// `workers_making_ms` less every stage named above that a worker spends inside it
    /// (translations made and waited for, root signatures, blob reads, the driver's
    /// creations and `GetCachedBlob`, the look for a blob's file): describing the pipeline,
    /// binding, keying, locks. Title threads' creations are in the stages and not in the
    /// workers' time, so a small negative value is theirs.
    pub(super) other_ms: f64,
}

/// "<n> in <ms> ms" for a pair counted in units of `per_ms` to a millisecond.
fn pair(from: (u64, u64), to: (u64, u64), per_ms: f64) -> (u64, f64) {
    (
        to.0.saturating_sub(from.0),
        to.1.saturating_sub(from.1) as f64 / per_ms,
    )
}

fn text((n, ms): (u64, f64)) -> String {
    format!("{n} in {ms:.0} ms")
}

pub(super) fn line(from: &Snap, to: &Snap, wall: Duration) -> Line {
    const NS: f64 = 1e6;
    const US: f64 = 1e3;
    let d = |a: u64, b: u64| b.saturating_sub(a);
    let seconds = wall.as_secs_f64();
    let per = |n: f64| if seconds > 0.0 { n / seconds } else { 0.0 };
    let finished = d(from.finished, to.finished);
    let by_kind = |a: &[(u64, u64); 3], b: &[(u64, u64); 3]| {
        let each: Vec<(u64, f64)> = (0..3).map(|i| pair(a[i], b[i], US)).collect();
        let said = blobs::KINDS
            .iter()
            .zip(&each)
            .map(|(kind, p)| format!("{kind} {}", text(*p)))
            .collect::<Vec<_>>();
        (said.join("; "), each.iter().map(|p| p.1).sum::<f64>())
    };
    let (with_blob, with_ms) = by_kind(&from.blobs.with_blob, &to.blobs.with_blob);
    let (without_blob, without_ms) = by_kind(&from.blobs.without, &to.blobs.without);
    let making_ms = d(from.worker_ns[1], to.worker_ns[1]) as f64 / NS;
    let translating_ms = d(from.translation_ns[0], to.translation_ns[0]) as f64 / NS;
    let translation_waits_ms = d(from.translation_ns[1], to.translation_ns[1]) as f64 / NS;
    let roots = pair(from.root, to.root, NS);
    let stats = pair(from.stat, to.stat, NS);
    let reads = pair(from.blobs.read, to.blobs.read, US);
    let get = pair(from.blobs.get_blob, to.blobs.get_blob, US);
    let other_ms = making_ms
        - translating_ms
        - translation_waits_ms
        - roots.1
        - stats.1
        - reads.1
        - get.1
        - with_ms
        - without_ms;
    Line {
        seconds,
        finished,
        per_s: per(finished as f64),
        cores_busy: per(d(from.cpu_us, to.cpu_us) as f64 / 1e6),
        compiled: d(from.compiled, to.compiled),
        loaded: d(from.loaded, to.loaded),
        passed: d(from.passed, to.passed),
        skipped: d(from.skipped, to.skipped),
        waiting_ms: d(from.worker_ns[0], to.worker_ns[0]) as f64 / NS,
        making_ms,
        translating_ms,
        translation_waits_ms,
        cache_hits: d(from.cache.0, to.cache.0),
        cache_misses: d(from.cache.1, to.cache.1),
        lookups: text(pair(from.lookup, to.lookup, NS)),
        conversions: text(pair(from.convert, to.convert, NS)),
        stores: text(pair(from.store, to.store, NS)),
        stored_mb: d(from.stored_bytes, to.stored_bytes) as f64 / 1e6,
        roots: text(roots),
        stats: text(stats),
        blob_reads: text(reads),
        with_blob,
        without_blob,
        get_cached_blob: text(get),
        blob_writes: text(pair(from.blobs.write, to.blobs.write, US)),
        blob_written_mb: d(from.blobs.written_bytes, to.blobs.written_bytes) as f64 / 1e6,
        other_ms,
    }
}

fn say(what: &'static str, from: &Snap, to: &Snap, wall: Duration) {
    let l = line(from, to, wall);
    let now = Now::read();
    tracing::info!(
        what,
        s = format_args!("{:.1}", l.seconds),
        hold = now.hold,
        finished = l.finished,
        per_s = format_args!("{:.1}", l.per_s),
        left = now.left,
        cores_busy = format_args!("{:.1}", l.cores_busy),
        workers = now.workers,
        may_start = now.may_start,
        busy_now = now.busy,
        lanes_asked_compute_first_later_rest = ?now.lanes,
        created_without_blob = l.compiled,
        created_with_blob = l.loaded,
        passed_over_for_blob = l.passed,
        manifest_skipped = l.skipped,
        workers_waiting_ms = format_args!("{:.0}", l.waiting_ms),
        workers_making_ms = format_args!("{:.0}", l.making_ms),
        translating_ms = format_args!("{:.0}", l.translating_ms),
        waiting_for_translations_ms = format_args!("{:.0}", l.translation_waits_ms),
        shader_cache_hits = l.cache_hits,
        shader_cache_misses = l.cache_misses,
        cache_lookups = %l.lookups,
        of_them_translations = %l.conversions,
        of_them_stores = %l.stores,
        stored_mb = format_args!("{:.1}", l.stored_mb),
        root_signatures = %l.roots,
        blob_file_looks = %l.stats,
        blob_reads = %l.blob_reads,
        driver_with_blob = %l.with_blob,
        driver_without_blob = %l.without_blob,
        get_cached_blob = %l.get_cached_blob,
        other_ms = format_args!("{:.0}", l.other_ms),
        writer_thread_writes = %l.blob_writes,
        writer_thread_mb = format_args!("{:.1}", l.blob_written_mb),
        "pipelines (LARP_PIPELINE_STAGE_TIMES): by stage"
    );
}

struct State {
    began: Instant,
    zero: Snap,
    last_at: Instant,
    last: Snap,
    active: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with_state(f: impl FnOnce(&mut State, Instant)) {
    let now = Instant::now();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_with(|| {
        // Counts start at 0 with the process; its processor time before the workers is not theirs.
        let zero = Snap {
            cpu_us: process_cpu_us(),
            ..Snap::default()
        };
        State {
            began: now,
            zero,
            last_at: now,
            last: Snap::read(),
            active: false,
        }
    });
    f(state, now);
}

/// Whether an interval made anything: a pipeline finished, or a worker is at one now.
pub(super) fn active(from: &Snap, to: &Snap, busy: u64) -> bool {
    to.finished != from.finished || busy > 0
}

/// Called by the progress thread at each of its looks (every 250 ms): the interval's line
/// once [`EVERY`] has passed and something was made, and the line since the start when the
/// workers have run out of work after such an interval.
pub(super) fn tick() {
    if !on() {
        return;
    }
    kept_and_drawn();
    with_state(|state, now| {
        let wall = now - state.last_at;
        if wall < EVERY {
            return;
        }
        let snap = Snap::read();
        let was = state.active;
        state.active = active(&state.last, &snap, super::BUSY.load(Relaxed));
        if state.active {
            say("the last interval", &state.last, &snap, wall);
        } else if was {
            say(
                "since the start, the workers out of work",
                &state.zero,
                &snap,
                now - state.began,
            );
        }
        state.last_at = now;
        state.last = snap;
    });
}

/// Graphics pipelines a draw asked for in this run (`created::note_drawn`, once a pipeline).
static DRAWN: AtomicU64 = AtomicU64::new(0);
/// The kept-and-drawn line is said at most this often.
const KEPT_EVERY: Duration = Duration::from_secs(60);

/// A draw asked for a graphics pipeline for the first time in this run. Off: nothing.
pub(crate) fn drawn() {
    if TIMED.load(Relaxed) {
        DRAWN.fetch_add(1, Relaxed);
    }
}

/// Whether the kept-and-drawn line is due: [`KEPT_EVERY`] since the last, and another
/// pipeline drawn since.
fn kept_line_due(since: Duration, drawn: u64, said: u64) -> bool {
    since >= KEPT_EVERY && drawn != said
}

/// How many graphics pipelines are resident, and how many of them a draw of this run has
/// asked for: every drawn one is resident, so the difference is kept and so far unused.
fn kept_and_drawn() {
    static SAID: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    let drawn = DRAWN.load(Relaxed);
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    let (at, last) = *said.get_or_insert_with(|| (Instant::now(), 0));
    if !kept_line_due(at.elapsed(), drawn, last) {
        return;
    }
    *said = Some((Instant::now(), drawn));
    let [resident_graphics, resident_compute, released, keep_cap] = super::ram_counts();
    tracing::info!(
        resident_graphics,
        drawn_this_run = drawn,
        resident_not_drawn_this_run = resident_graphics.saturating_sub(drawn),
        resident_compute,
        released,
        keep_cap,
        "pipelines (LARP_PIPELINE_STAGE_TIMES): kept and drawn"
    );
}

/// The line since the start at the hold's end.
pub(super) fn hold_ended() {
    if !on() {
        return;
    }
    with_state(|state, now| {
        say(
            "since the start, at the hold's end",
            &state.zero,
            &Snap::read(),
            now - state.began,
        )
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A line holds what changed between two readings: counts, rates over the wall time,
    /// processors busy, each stage's times in ms, and the workers' time no stage names.
    #[test]
    fn a_line_is_the_change_between_two_readings() {
        let from = Snap {
            cpu_us: 1_000_000,
            finished: 100,
            compiled: 10,
            loaded: 50,
            ..Snap::default()
        };
        let mut to = from;
        to.cpu_us += 90_000_000; // 90 s of processor time
        to.finished += 250;
        to.compiled += 40;
        to.loaded += 200;
        to.passed += 10;
        to.skipped += 4;
        to.worker_ns = [2_000_000_000, 150_000_000_000];
        to.translation_ns = [30_000_000_000, 5_000_000_000];
        to.cache = (300, 60);
        to.lookup = (360, 28_000_000_000);
        to.convert = (60, 20_000_000_000);
        to.store = (60, 6_000_000_000);
        to.stored_bytes = 3_000_000;
        to.root = (5, 50_000_000);
        to.stat = (14, 70_000_000);
        to.blobs.read = (200, 400_000);
        to.blobs.with_blob = [(20, 1_000_000), (150, 9_000_000), (30, 2_000_000)];
        to.blobs.without = [(5, 20_000_000), (25, 30_000_000), (10, 40_000_000)];
        to.blobs.get_blob = (40, 800_000);
        to.blobs.write = (40, 120_000);
        to.blobs.written_bytes = 2_500_000;
        let l = line(&from, &to, Duration::from_secs(10));
        assert_eq!(
            (l.finished, l.compiled, l.loaded, l.passed, l.skipped),
            (250, 40, 200, 10, 4)
        );
        assert_eq!(l.per_s, 25.0);
        assert_eq!(l.cores_busy, 9.0);
        assert_eq!((l.waiting_ms, l.making_ms), (2_000.0, 150_000.0));
        assert_eq!(
            (l.translating_ms, l.translation_waits_ms),
            (30_000.0, 5_000.0)
        );
        assert_eq!((l.cache_hits, l.cache_misses), (300, 60));
        assert_eq!(l.lookups, "360 in 28000 ms");
        assert_eq!(l.conversions, "60 in 20000 ms");
        assert_eq!(l.stores, "60 in 6000 ms");
        assert_eq!(l.stored_mb, 3.0);
        assert_eq!(l.roots, "5 in 50 ms");
        assert_eq!(l.stats, "14 in 70 ms");
        assert_eq!(l.blob_reads, "200 in 400 ms");
        assert_eq!(
            l.with_blob,
            "compute 20 in 1000 ms; graphics 150 in 9000 ms; mesh 30 in 2000 ms"
        );
        assert_eq!(
            l.without_blob,
            "compute 5 in 20000 ms; graphics 25 in 30000 ms; mesh 10 in 40000 ms"
        );
        assert_eq!(l.get_cached_blob, "40 in 800 ms");
        assert_eq!(l.blob_writes, "40 in 120 ms");
        assert_eq!(l.blob_written_mb, 2.5);
        // 150,000 making less 30,000 + 5,000 translation, 50 roots, 70 looks, 400 reads,
        // 800 GetCachedBlob, 12,000 with a blob and 90,000 without.
        assert_eq!(
            l.other_ms,
            150_000.0 - 35_000.0 - 50.0 - 70.0 - 400.0 - 800.0 - 12_000.0 - 90_000.0
        );
        // Must fail: the same reading twice is no change, and no wall time no rate.
        let none = line(&to, &to, Duration::ZERO);
        assert_eq!(
            (none.finished, none.per_s, none.cores_busy, none.making_ms),
            (0, 0.0, 0.0, 0.0)
        );
        assert_eq!(none.lookups, "0 in 0 ms");
    }

    /// An interval is said only if a pipeline finished in it or a worker is at one.
    #[test]
    fn an_idle_interval_is_not_said() {
        let a = Snap {
            finished: 7,
            ..Snap::default()
        };
        let b = Snap {
            finished: 8,
            ..Snap::default()
        };
        assert!(!active(&a, &a, 0));
        assert!(active(&a, &b, 0));
        assert!(active(&a, &a, 1), "a compile longer than the interval");
    }

    /// `LARP_PIPELINE_STAGE_TIMES` unset: off, no stage is timed (a span holds no clock and
    /// adds nothing), and a tick reads and says nothing (no state is made).
    /// The kept-and-drawn line: only after its interval and only when another pipeline was
    /// drawn; must fail: neither alone.
    #[test]
    fn the_kept_line_needs_time_and_a_new_draw() {
        assert!(kept_line_due(KEPT_EVERY, 5, 4));
        assert!(!kept_line_due(KEPT_EVERY - Duration::from_millis(1), 5, 4));
        assert!(!kept_line_due(KEPT_EVERY * 3, 5, 5));
    }

    #[test]
    fn unset_times_nothing() {
        if std::env::var_os("LARP_PIPELINE_STAGE_TIMES").is_some() {
            return;
        }
        assert!(!on());
        let before = (ROOT.read(), STAT.read());
        {
            let span = span(&ROOT);
            assert!(span.0.is_none());
            let _stat = super::span(&STAT);
        }
        tick();
        hold_ended();
        assert_eq!((ROOT.read(), STAT.read()), before);
        assert!(STATE.lock().unwrap_or_else(|e| e.into_inner()).is_none());
        let (lookups, _) = larp_pipeline::cache_stage::LOOKUP.read();
        assert_eq!(lookups, 0, "the conversion cache timed a look-up unasked");
    }
}
