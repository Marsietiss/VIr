//! Opt-in CPU witness for SUBMIT_AHEAD's exact FIFO and LINE publication (Dot, C7C0A19F):
//! `LARP_SUBMIT_INDEX_QPC=1` lets the control port's `capture_submit_index` record 1.25 s, once.
//! Compiled in every build: the `diagnostics` feature hashes up to 64 MiB of textures a frame on
//! the submitting thread (`crate::texevents` `check`), which would be in what this measures.
//! Until that command, a call costs one load and one branch per hook.
use std::cell::Cell;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

const CAP: usize = 32768;
const SEALED: usize = 1 << (usize::BITS - 1);
const WINDOW_MS: u64 = 1250;
static CAPTURE: OnceLock<Capture> = OnceLock::new();
thread_local! { static WORK: Cell<(u64, u64)> = const { Cell::new((0, 0)) }; }

struct Capture {
    paired: bool,
    lo: u64,
    hi: u64,
    cursor: AtomicUsize,
    rows: Box<[OnceLock<Row>]>,
}

#[derive(Clone, Copy)]
pub(crate) struct Stamp {
    capture: &'static Capture,
    pub(crate) at: u64,
}

struct Row {
    tid: u32,
    kind: char,
    ticket: u64,
    aux: u64,
    qpc: [u64; 4],
    count: u64,
}

impl Stamp {
    pub(crate) fn tick(self) -> u64 {
        crate::queue::system_timestamp()
    }

    /// The caller stamps inside stock locks; commits happen after unlocking.
    /// Window-crossing rows are omitted. The validator rejects incomplete joins.
    pub(crate) fn row(self, kind: char, ticket: u64, aux: u64, tail: [u64; 3], count: u64) {
        let qpc = [self.at, tail[0], tail[1], tail[2]];
        if qpc.iter().any(|&t| t < self.capture.lo || t > self.capture.hi) {
            return;
        }
        let Ok(seq) = self.capture.cursor.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
            (n & SEALED == 0 && n <= CAP).then_some(n + 1)
        }) else { return };
        // One sentinel reservation above CAP permanently invalidates the attempt.
        if let Some(slot) = self.capture.rows.get(seq) {
            // Source-thread sample; it is not taken by the output/control thread.
            let tid = if self.capture.paired {
                // SAFETY: asks Windows only for the calling thread ID.
                unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
            } else { 0 };
            let _ = slot.set(Row { tid, kind, ticket, aux, qpc, count });
        }
    }
}

/// Whether the one capture has begun (recording or done).
pub(crate) fn began() -> bool {
    CAPTURE.get().is_some()
}

/// Whether the one capture is recording.
pub(crate) fn open() -> bool {
    CAPTURE.get().is_some_and(|c| c.cursor.load(Ordering::Acquire) & SEALED == 0)
}

pub(crate) fn stamp() -> Option<Stamp> {
    let capture = CAPTURE.get()?;
    if !open() {
        return None;
    }
    let at = crate::queue::system_timestamp();
    (capture.lo <= at && at <= capture.hi).then_some(Stamp { capture, at })
}

/// A distinct prelude marker. Does not increment the stock I count.
pub(crate) fn prelude() -> Option<(u64, Stamp)> {
    let capture = CAPTURE.get()?;
    if !capture.paired { return None; }
    let (ticket, _) = WORK.get();
    if ticket == 0 { return None; }
    stamp().map(|trace| (ticket, trace))
}

pub(crate) fn set_worker(ticket: u64) {
    WORK.set((ticket, 0));
}

pub(crate) fn finish_worker() -> u64 {
    WORK.with(|w| w.replace((0, 0))).1
}

pub(crate) fn index() -> Option<(u64, Stamp)> {
    if CAPTURE.get().is_none() {
        return None;
    }
    let (ticket, seen) = WORK.get();
    if ticket == 0 { return None; }
    WORK.set((ticket, seen + 1));
    stamp().map(|trace| (ticket, trace))
}

/// Called only on the already-existing loopback control client, not the game thread.
/// The caller has to arrange a known warmed-motion window and verify the receipt.
pub(crate) fn capture(folder: &Path) -> Result<PathBuf, String> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Performance::QueryPerformanceFrequency;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    if !larp_core::switch::on("LARP_SUBMIT_INDEX_QPC") || !crate::submitahead::on() {
        return Err("diagnostic requires LARP_SUBMIT_INDEX_QPC=1 and active SUBMIT_AHEAD".into());
    }
    let [_, _, making, queued] = crate::pipeline::host_counts();
    if crate::capture::world_entered().is_none() || making != 0 || queued != 0 || crate::pipeline::holding_input() {
        return Err("diagnostic needs the world with pipeline queues empty".into());
    }
    if CAPTURE.get().is_some() {
        return Err("submit index diagnostic is one-shot".into());
    }
    let mut hz = 0i64;
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: our process, valid out pointers.
    if unsafe { QueryPerformanceFrequency(&mut hz) == 0
        || GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) == 0 } || hz <= 0
    {
        return Err("could not identify the process/QPC clock".into());
    }
    let hz = hz as u64;
    let born = (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime);
    let pid = std::process::id();
    std::fs::create_dir_all(folder).map_err(|e| e.to_string())?;
    let path = folder.join(format!("submit-index-qpc-{pid}-{born}.tsv"));
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&path).map_err(|e| e.to_string())?;
    let rows = (0..CAP).map(|_| OnceLock::new()).collect::<Vec<_>>().into_boxed_slice();
    let lo = crate::queue::system_timestamp();
    let hi = hz.checked_mul(WINDOW_MS).and_then(|n| lo.checked_add(n / 1000)).ok_or("QPC window overflow")?;
    if lo == 0 || hi <= lo {
        return Err("invalid QPC window".into());
    }
    let paired = larp_tracy::ON && larp_core::switch::on("LARP_TEX_DRAIN_TRACE");
    CAPTURE.set(Capture { paired, lo, hi, cursor: AtomicUsize::new(0), rows }).map_err(|_| "already armed")?;
    let cap = CAPTURE.get().ok_or("capture not installed")?;
    std::thread::sleep(Duration::from_millis(WINDOW_MS + 20));
    if crate::queue::system_timestamp() < hi {
        cap.cursor.fetch_or(SEALED, Ordering::AcqRel);
        return Err("observer returned before the QPC deadline".into());
    }
    // Reserve-and-seal are ordered on the same atomic: no writer can reserve
    // after the snapshot. An unpublished slot invalidates the whole file.
    let n = cap.cursor.fetch_or(SEALED, Ordering::AcqRel);
    if n > CAP || n == 0 || cap.rows[..n].iter().any(|s| s.get().is_none()) {
        return Err("empty, overflowed, or unpublished diagnostic rows; no sealed receipt".into());
    }
    let mut out = BufWriter::new(file);
    (|| -> std::io::Result<()> {
        let schema = if cap.paired { "S0J" } else { "S0" };
        writeln!(out, "{schema}\t{pid}\t{born}\t{hz}\t{lo}\t{hi}")?;
        for (i, slot) in cap.rows[..n].iter().enumerate() {
            let Row { tid, kind, ticket, aux, qpc: [a, b, c, d], count } = slot.get().unwrap();
            if cap.paired {
                writeln!(out, "{i}\t{kind}\t{ticket}\t{aux}\t{a}\t{b}\t{c}\t{d}\t{count}\t{tid}")?;
            } else {
                writeln!(out, "{i}\t{kind}\t{ticket}\t{aux}\t{a}\t{b}\t{c}\t{d}\t{count}")?;
            }
        }
        writeln!(out, "S1\t{n}")?;
        out.flush()
    })().map_err(|e| e.to_string())?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(capture: &'static Capture, at: u64) -> Stamp {
        Stamp { capture, at }
    }

    #[test]
    fn submit_index_hooks_do_nothing_without_a_capture() {
        // (No test opens the process's one capture.)
        assert!(!open());
        assert!(stamp().is_none());
        set_worker(7);
        assert!(index().is_none());
        assert!(prelude().is_none());
        assert_eq!(finish_worker(), 0, "nothing counted");
    }

    #[test]
    fn submit_index_rows_keep_to_the_window_and_stop_at_the_seal() {
        let rows = (0..CAP).map(|_| OnceLock::new()).collect::<Vec<_>>().into_boxed_slice();
        let c: &'static Capture = Box::leak(Box::new(Capture { paired: true, lo: 100, hi: 200, cursor: AtomicUsize::new(0), rows }));
        at(c, 110).row('E', 1, 1, [120, 130, 140], 0);
        at(c, 99).row('E', 2, 1, [120, 130, 140], 0);
        at(c, 110).row('E', 3, 1, [120, 130, 201], 0);
        assert_eq!(c.cursor.load(Ordering::Acquire), 1, "a row across the window's edge is left out");
        let row = c.rows[0].get().unwrap();
        assert_eq!((row.kind, row.ticket, row.qpc), ('E', 1, [110, 120, 130, 140]));
        assert_ne!(row.tid, 0, "a paired capture names the row's thread");
        for i in 1..CAP as u64 + 5 {
            at(c, 110).row('W', i, 0, [120, 130, 140], 0);
        }
        assert_eq!(c.cursor.load(Ordering::Acquire), CAP + 1, "over the cap once: the capture is refused, not cut");
        c.cursor.fetch_or(SEALED, Ordering::AcqRel);
        at(c, 110).row('W', 9, 0, [120, 130, 140], 0);
        assert_eq!(c.cursor.load(Ordering::Acquire), SEALED | (CAP + 1), "none after the seal");
    }
}
