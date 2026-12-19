//! One tracing setup for every binary.
//!
//! Filter with `LARP_LOG` (falls back to `RUST_LOG`), e.g.
//! `LARP_LOG=larp_loader=trace,info`. A plain release build logs info
//! and above whatever the filter asks for; a build with the `diagnostics`
//! feature can log every level and by default logs the layer's own debug
//! lines too.
//!
//! # Levels
//!
//! - `error`: something failed and has consequences the layer cannot
//!   cover (the device is removed, a call with no fallback fails).
//! - `warn`: something went wrong or is not supported and the layer fell
//!   back in a way that may show (a feature refused, a file missing, a view
//!   left null). Once per kind, with a count if it repeats; never for an
//!   expected event.
//! - `info`, what a release build shows: what is running (build, console,
//!   title, device, the settings and switches in effect, the upscaler),
//!   milestones (the world is running, the title exited), and the periodic
//!   frame line with the presents' timing. A few dozen lines at the start,
//!   then a few lines each report.
//! - `debug`, what a diagnostics build shows: the periodic reports of
//!   counters, once-per-kind notes, the debugging switches' states, and
//!   events that come at most a few hundred times a run.
//! - `trace`: one line per object, call or frame beyond that; shown only
//!   when `LARP_LOG` asks for it.
//!
//! # Form
//!
//! - A message starts with its subject and a colon (`copy queue: ...`,
//!   `pipelines: ...`): the thing it is about, in plain words, not the
//!   module, which the target already names.
//! - Then what happened, in plain words. A report says what it counts and
//!   over what (`per frame`, `since the last line`).
//! - Every number has a label and a unit (`sent 12.3 MB/frame`,
//!   `waited 0.4 ms`); identifiers are fields (`hash=...`).
//! - No history and no commentary: no "as before", run names, or why the
//!   code is as it is. That is for comments.
//! - A count that shows a wrong premise when it is not 0 says `expected 0`.
//! - A long report continues on lines indented two spaces; no line much
//!   past 200 characters.

use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// The filter without `LARP_LOG`: info, and in a diagnostics build the
/// debug lines of the layer's own crates (every target starting `larp`).
const DEFAULT: &str = if cfg!(feature = "diagnostics") {
    "info,larp=debug"
} else {
    "info"
};

pub fn init() {
    let filter = filter(
        std::env::var("LARP_LOG").ok(),
        std::env::var("RUST_LOG").ok(),
    );
    let cap = async_cap(std::env::var("LARP_LOG_ASYNC").ok().as_deref(), std::env::var("LARP_LOG_ASYNC_MB").ok().as_deref());
    let writer = match cap {
        Some(bytes) => {
            let shared = start_async(bytes);
            BoxMakeWriter::new(move || Line(shared))
        }
        None => BoxMakeWriter::new(std::io::stderr),
    };
    let _ = tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(tracing_subscriber::fmt::layer().with_target(true).with_writer(writer))
        .try_init();
    if let Some(bytes) = cap {
        tracing::info!(
            cap_mb = bytes >> 20,
            "log: lines go to a buffer of {} MB written by a thread of its own (LARP_LOG_ASYNC=1): a write to the log \
             file that waits for the disk no longer holds the thread that logs; a full buffer drops lines, counted",
            bytes >> 20
        );
    }
}

// ---------------------------------------------------------------------------
// LARP_LOG_ASYNC=1 (STREAM-HELP-1): the log written by a thread of its own.
// ---------------------------------------------------------------------------
//
// With the default writer every line is a synchronous write to stderr under
// std's stderr lock. The launcher sends stderr to a file; under heavy paging
// that write waited over a second (user streaming run 12-11, stall dumps at
// 14:17: a list worker inside `NtWriteFile` holding the lock, the title's
// present thread and two list workers waiting for it in `write_all`, no
// present for over 1 s). Here a line is copied into a buffer under a short
// lock and a thread of ours writes the buffer out; nothing that logs waits
// for the disk. A line that does not fit the buffer (`LARP_LOG_ASYNC_MB`,
// default 64) is dropped and counted, and the writer says how many once it
// has room. At process exit and before a panic's message the buffer is
// written out by the thread that ends the process (the writer thread may
// have been ended by then).

use std::collections::VecDeque;
use std::io::Write;
use std::sync::{Condvar, Mutex};
use tracing_subscriber::fmt::writer::BoxMakeWriter;

/// The buffer of lines not yet written, and the counts of the lines that
/// did not fit.
#[derive(Default)]
struct Pending {
    lines: VecDeque<Vec<u8>>,
    bytes: usize,
    dropped_lines: u64,
    dropped_bytes: u64,
    /// Lines that went through, the most bytes waiting at once.
    taken: u64,
    peak_bytes: usize,
}

pub(crate) struct Shared {
    pending: Mutex<Pending>,
    ready: Condvar,
    cap: usize,
}

/// The cap (bytes) `LARP_LOG_ASYNC` and `LARP_LOG_ASYNC_MB` ask for: `None`
/// unless `LARP_LOG_ASYNC=1` (the old writer).
fn async_cap(on: Option<&str>, mb: Option<&str>) -> Option<usize> {
    on.is_some_and(|v| v.trim() == "1").then(|| {
        let mb = mb.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(64).clamp(1, 4096);
        mb << 20
    })
}

static SHARED: std::sync::OnceLock<&'static Shared> = std::sync::OnceLock::new();

static WRITER_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A logging worker that must survive title detach to drain the queue.
pub fn writer_id() -> u32 {
    WRITER_ID.load(std::sync::atomic::Ordering::Acquire)
}

fn start_async(cap: usize) -> &'static Shared {
    let shared: &'static Shared =
        SHARED.get_or_init(|| Box::leak(Box::new(Shared { pending: Mutex::new(Pending::default()), ready: Condvar::new(), cap })));
    let spawned = std::thread::Builder::new().name("larp-log".into()).spawn(move || {
        #[cfg(windows)]
        if std::env::var("LARP_LOG_DETACH_DRAIN").as_deref() == Ok("1") {
            #[link(name = "kernel32")]
            unsafe extern "system" { fn GetCurrentThreadId() -> u32; }
            // SAFETY: no arguments or preconditions.
            WRITER_ID.store(unsafe { GetCurrentThreadId() }, std::sync::atomic::Ordering::Release);
        }
        loop {
            let (lines, dropped) = shared.wait_take();
            write_out(&mut std::io::stderr().lock(), &lines, dropped);
        }
    });
    if spawned.is_err() {
        // No writer thread: every line is written by the thread that logs
        // (as without the switch), through the same buffer.
        shared.pending.lock().unwrap_or_else(|e| e.into_inner()).taken = u64::MAX;
    }
    unsafe extern "C" {
        fn atexit(f: extern "C" fn()) -> i32;
    }
    extern "C" fn at_exit() {
        flush();
    }
    // SAFETY: registers a plain function with the CRT's exit table.
    unsafe {
        atexit(at_exit);
    }
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        flush();
        previous(info);
    }));
    shared
}

impl Shared {
    /// Queues one line (one event's text): never waits for the disk. A
    /// line over the buffer's room is dropped and counted.
    fn push(&self, line: &[u8]) {
        let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if p.bytes + line.len() > self.cap && !p.lines.is_empty() {
            p.dropped_lines += 1;
            p.dropped_bytes += line.len() as u64;
            return;
        }
        p.bytes += line.len();
        p.peak_bytes = p.peak_bytes.max(p.bytes);
        p.lines.push_back(line.to_vec());
        let inline = p.taken == u64::MAX;
        drop(p);
        if inline {
            let (lines, dropped) = self.take();
            write_out(&mut std::io::stderr().lock(), &lines, dropped);
        } else {
            self.ready.notify_one();
        }
    }

    /// Everything waiting, and the drops since the last take.
    fn take(&self) -> (Vec<Vec<u8>>, (u64, u64)) {
        let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        Self::take_locked(&mut p)
    }

    fn take_locked(p: &mut Pending) -> (Vec<Vec<u8>>, (u64, u64)) {
        let lines: Vec<Vec<u8>> = p.lines.drain(..).collect();
        p.bytes = 0;
        if p.taken != u64::MAX {
            p.taken += lines.len() as u64;
        }
        let dropped = (std::mem::take(&mut p.dropped_lines), std::mem::take(&mut p.dropped_bytes));
        (lines, dropped)
    }

    fn wait_take(&self) -> (Vec<Vec<u8>>, (u64, u64)) {
        let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        while p.lines.is_empty() && p.dropped_lines == 0 {
            p = self.ready.wait(p).unwrap_or_else(|e| e.into_inner());
        }
        Self::take_locked(&mut p)
    }
}

fn write_out(out: &mut dyn Write, lines: &[Vec<u8>], (dropped, dropped_bytes): (u64, u64)) {
    for l in lines {
        let _ = out.write_all(l);
    }
    if dropped > 0 {
        let _ = writeln!(
            out,
            "log: {dropped} lines ({dropped_bytes} bytes) dropped: the buffer of LARP_LOG_ASYNC_MB was full while the \
             writer waited for the file"
        );
    }
    let _ = out.flush();
}

/// Writes out every buffered line on this thread (process exit, a panic).
/// Nothing without `LARP_LOG_ASYNC=1`.
pub fn flush() {
    if let Some(shared) = SHARED.get() {
        let (lines, dropped) = shared.take();
        write_out(&mut std::io::stderr().lock(), &lines, dropped);
    }
}

/// The buffer's counts for a report: lines written through it, lines and
/// bytes dropped (since the last take), the most bytes waiting at once.
pub fn async_counts() -> Option<(u64, u64, usize)> {
    SHARED.get().map(|s| {
        let p = s.pending.lock().unwrap_or_else(|e| e.into_inner());
        (p.taken, p.dropped_lines, p.peak_bytes)
    })
}

/// One event's writer: its text goes into the buffer.
struct Line(&'static Shared);

impl Write for Line {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.push(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The filter `LARP_LOG`'s value asks for, else `RUST_LOG`'s, else
/// [`DEFAULT`]. Whitespace goes, as cmd keeps it (`set LARP_LOG=info && ...`
/// stores `"info "`, which the filter would read as a target named `info `)
/// and as a user writes it after commas or around `=`; an empty value, or
/// one with only commas and spaces, is as unset (the filter reads it as no
/// level at all, not even errors). A value that is set but does not parse
/// is reported on stderr (tracing is not installed yet) before [`DEFAULT`]
/// is used.
fn filter(larp: Option<String>, rust: Option<String>) -> EnvFilter {
    filter_to(larp, rust, &mut std::io::stderr())
}

/// [`filter`], with the warning for an unparseable value going to `warn`.
/// Write errors are ignored so a closed or detached stderr (a GUI launch
/// without a console) never turns a bad env value into a panic.
fn filter_to(larp: Option<String>, rust: Option<String>, warn: &mut impl Write) -> EnvFilter {
    let Some((source, v)) = [("LARP_LOG", larp), ("RUST_LOG", rust)]
        .into_iter()
        .filter_map(|(source, value)| normalize_filter_value(&value?).map(|v| (source, v)))
        .next()
    else {
        return EnvFilter::new(DEFAULT);
    };
    let parsed = if v.split(',').any(is_invalid_bare_numeric_level) {
        Err("invalid bare numeric level".to_owned())
    } else {
        EnvFilter::try_new(&v).map_err(|error| error.to_string())
    };
    match parsed {
        Ok(filter) => filter,
        Err(error) => {
            let shown = truncated_filter_value(&v);
            let _ = writeln!(
                warn,
                "larp: {source} value {shown:?} could not be parsed ({error}); \
                 using the default filter"
            );
            EnvFilter::new(DEFAULT)
        }
    }
}

/// Each comma-separated directive trimmed, empty ones dropped, rejoined with
/// `,`, or `None` when nothing remains. Trimming before `try_new` matters:
/// upstream splits on `,` and `Directive::parse` slices its input by offsets
/// from the trimmed string, so a leading space after a comma can slice
/// inside a multibyte character and panic. For a directive without `[`,
/// spaces around the first `=` go too; span/field directives upstream
/// already split naively on `,` and are not rescued here.
fn normalize_filter_value(value: &str) -> Option<String> {
    let chunks: Vec<String> = value
        .split(',')
        .map(|chunk| {
            let chunk = chunk.trim();
            if chunk.contains('[') {
                chunk.to_owned()
            } else if let Some(eq) = chunk.find('=') {
                let (target, level) = chunk.split_at(eq);
                format!("{}={}", target.trim_end(), level[1..].trim_start())
            } else {
                chunk.to_owned()
            }
        })
        .filter(|chunk| !chunk.is_empty())
        .collect();
    (!chunks.is_empty()).then(|| chunks.join(","))
}

/// A bare chunk of digits (optionally `-`-led) outside `0`..=`5`, the levels
/// `LevelFilter` parses. Upstream would read it as a dead target at `TRACE`
/// with no warning, unlike `larp=6`, which fails to parse.
fn is_invalid_bare_numeric_level(chunk: &str) -> bool {
    let digits = chunk.strip_prefix('-').unwrap_or(chunk);
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return false;
    }
    if chunk.starts_with('-') {
        return true;
    }
    let digits = digits.trim_start_matches('0');
    match digits.as_bytes() {
        [] => false,
        [digit] => *digit > b'5',
        _ => true,
    }
}

fn truncated_filter_value(value: &str) -> String {
    const MAX_CHARS: usize = 200;
    if value.chars().count() <= MAX_CHARS {
        value.to_owned()
    } else {
        let truncated: String = value.chars().take(MAX_CHARS).collect();
        format!("{truncated}…")
    }
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT, filter, filter_to};
    use std::io::Write;
    use tracing_subscriber::filter::LevelFilter;

    fn read(larp: Option<&str>, rust: Option<&str>) -> String {
        filter(larp.map(str::to_owned), rust.map(str::to_owned)).to_string()
    }

    #[test]
    fn an_empty_value_is_as_unset() {
        assert_eq!(read(Some(""), None), DEFAULT);
        assert_eq!(read(Some("  "), None), DEFAULT);
        assert_eq!(read(Some(""), Some("warn")), "warn");
        let off = filter(Some(String::new()), None).max_level_hint();
        assert_ne!(
            off,
            Some(LevelFilter::OFF),
            "an empty LARP_LOG must not silence every line"
        );
    }

    #[test]
    fn the_spaces_cmd_keeps_are_not_part_of_the_filter() {
        assert_eq!(read(Some("info "), None), "info");
        assert_eq!(
            read(Some("larp_loader=trace,info "), None),
            "larp_loader=trace,info"
        );
        assert_eq!(read(None, Some(" debug\r")), "debug");
    }

    #[test]
    fn the_async_writer_is_off_unless_one_and_its_cap_is_megabytes() {
        use super::async_cap;
        assert_eq!(async_cap(None, None), None);
        assert_eq!(async_cap(Some("0"), Some("8")), None);
        assert_eq!(async_cap(Some("yes"), None), None);
        assert_eq!(async_cap(Some(" 1 "), None), Some(64 << 20));
        assert_eq!(async_cap(Some("1"), Some("8")), Some(8 << 20));
        assert_eq!(async_cap(Some("1"), Some("0")), Some(1 << 20));
    }

    #[test]
    fn a_line_is_queued_without_writing_and_a_full_buffer_drops_and_counts() {
        use super::{Pending, Shared, write_out};
        let shared = Shared { pending: std::sync::Mutex::new(Pending::default()), ready: std::sync::Condvar::new(), cap: 16 };
        shared.push(b"first line\n");
        // (F) the buffer holds 11 of 16 bytes: a 10-byte line does not fit and must be dropped, not written.
        shared.push(b"second ..\n");
        shared.push(b"x\n");
        let (lines, dropped) = shared.take();
        assert_eq!(lines, vec![b"first line\n".to_vec(), b"x\n".to_vec()]);
        assert_eq!(dropped, (1, 10));
        let mut out = Vec::new();
        write_out(&mut out, &lines, dropped);
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("first line\nx\n"));
        assert!(text.contains("log: 1 lines (10 bytes) dropped"));
        // A line larger than the whole buffer still goes when nothing waits (never lost for size alone).
        shared.push(&[b'y'; 40]);
        assert_eq!(shared.take().0.len(), 1);
    }

    #[test]
    fn larp_log_wins_over_rust_log() {
        assert_eq!(read(Some("warn"), Some("trace")), "warn");
        assert_eq!(read(None, Some("trace")), "trace");
        assert_eq!(read(None, None), DEFAULT);
    }

    fn read_warning(larp: Option<&str>, rust: Option<&str>) -> (String, String) {
        let mut buf = Vec::new();
        let f = filter_to(larp.map(str::to_owned), rust.map(str::to_owned), &mut buf);
        (f.to_string(), String::from_utf8(buf).expect("UTF-8 warning"))
    }

    #[test]
    fn an_unparseable_value_warns_and_falls_back_to_default() {
        let (filter, warning) = read_warning(Some("larp_gpu=trac"), None);
        assert_eq!(filter, DEFAULT);
        assert!(warning.contains("\"larp_gpu=trac\""));
        assert!(warning.contains("default filter"));
    }

    #[test]
    fn the_selected_value_is_the_one_reported() {
        // LARP_LOG wins, so a good RUST_LOG does not rescue a bad LARP_LOG.
        let (filter, warning) = read_warning(Some("larp_gpu=trac"), Some("warn"));
        assert_eq!(filter, DEFAULT);
        assert!(warning.contains("larp_gpu=trac"));
        // A bad RUST_LOG behind an unset LARP_LOG is reported too.
        let (_, warning) = read_warning(Some(" "), Some("larp_gpu=trac"));
        assert!(warning.contains("larp_gpu=trac"));
    }

    #[test]
    fn unset_empty_and_valid_values_do_not_warn() {
        for (larp, rust) in [
            (None, None),
            (Some(""), None),
            (Some("  "), Some("")),
            (Some("info "), None),
            (None, Some("warn")),
        ] {
            let (_, warning) = read_warning(larp, rust);
            assert!(warning.is_empty(), "{larp:?}/{rust:?} warned: {warning}");
        }
    }

    #[test]
    fn the_warning_survives_a_broken_stderr() {
        struct Broken;
        impl Write for Broken {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        // Must not panic when stderr is closed.
        let f = filter_to(Some("larp_gpu=trac".into()), None, &mut Broken);
        assert_eq!(f.to_string(), DEFAULT);
    }

    #[test]
    fn spaces_after_commas_do_not_panic_or_discard_a_directive() {
        let (filter, warning) = read_warning(Some("info, larp=debug"), None);
        assert!(warning.is_empty(), "valid value warned: {warning}");
        assert_eq!(filter, "larp=debug,info");
        // A leading space before a multibyte character used to slice inside
        // it and panic in upstream parsing; it must simply parse now.
        let (filter, warning) = read_warning(Some("info, é=info"), None);
        assert!(warning.is_empty(), "valid value warned: {warning}");
        assert_eq!(filter, "é=info,info");
    }

    #[test]
    fn spaces_around_equals_are_not_part_of_the_filter() {
        for value in ["larp =trace", "larp= trace", "larp = trace", "larp=trace ,info"] {
            let (filter, warning) = read_warning(Some(value), None);
            assert!(warning.is_empty(), "{value:?} warned: {warning}");
            if value == "larp=trace ,info" {
                assert_eq!(filter, "larp=trace,info", "{value:?}");
            } else {
                assert_eq!(filter, "larp=trace", "{value:?}");
            }
        }
        let (shown, warning) = read_warning(Some("info, debug"), None);
        assert!(warning.is_empty(), "valid value warned: {warning}");
        assert_eq!(shown, "debug");
        let level = filter(Some("info, debug".into()), None).max_level_hint();
        assert_eq!(level, Some(LevelFilter::DEBUG));
    }

    #[test]
    fn a_comma_only_value_is_as_unset() {
        for value in [",", ",,", " , "] {
            let (filter, warning) = read_warning(Some(value), None);
            assert_eq!(filter, DEFAULT, "{value:?}");
            assert!(warning.is_empty(), "{value:?} warned: {warning}");
        }
        assert_eq!(read(Some(","), Some("warn")), "warn");
        assert_eq!(read(Some("info,"), None), "info");
        let level = filter(Some(",".into()), None).max_level_hint();
        assert_ne!(
            level,
            Some(LevelFilter::OFF),
            "a comma-only LARP_LOG must not silence every line"
        );
    }

    #[test]
    fn bare_numeric_levels_outside_0_to_5_warn_and_fall_back_to_default() {
        for value in ["6", "99", "-1", "info,6"] {
            let (filter, warning) = read_warning(Some(value), None);
            assert_eq!(filter, DEFAULT, "{value:?}");
            assert!(warning.contains("default filter"), "{value:?}: {warning}");
        }
        // Within 0..=5 the numbers are levels themselves: 5 is trace, 0 off.
        assert_eq!(read(Some("5"), None), "trace");
        assert_eq!(read(Some("0"), None), "off");
        let (_, warning) = read_warning(Some("5"), None);
        assert!(warning.is_empty(), "valid value warned: {warning}");
    }

    #[test]
    fn a_bare_typo_word_stays_a_dead_target_at_trace() {
        // Pinned: upstream reads a bare word it does not know as a target at
        // trace, silently. Only the level after `=` (or a bare number) warns.
        let (filter, warning) = read_warning(Some("trac"), None);
        assert!(warning.is_empty(), "pinned behaviour warned: {warning}");
        assert_eq!(filter, "trac=trace");
    }

    #[test]
    fn an_empty_level_stays_trace() {
        // Pinned: upstream reads `a=` as target `a` at trace.
        let (filter, warning) = read_warning(Some("a="), None);
        assert!(warning.is_empty(), "pinned behaviour warned: {warning}");
        assert_eq!(filter, "a=trace");
    }

    #[test]
    fn the_warning_names_the_variable_and_truncates_the_value() {
        let (_, warning) = read_warning(Some("larp_gpu=trac"), None);
        assert!(warning.contains("LARP_LOG"), "{warning}");
        assert!(warning.contains("error parsing"), "{warning}");
        let (_, warning) = read_warning(None, Some("larp_gpu=trac"));
        assert!(warning.contains("RUST_LOG"), "{warning}");

        let long = format!("{}=trac", "x".repeat(300));
        let (_, warning) = read_warning(Some(&long), None);
        assert!(!warning.contains(&"x".repeat(201)), "value not truncated");
        assert!(warning.contains('…'), "{warning}");
    }
}
