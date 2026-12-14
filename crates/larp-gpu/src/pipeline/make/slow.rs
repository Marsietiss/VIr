//! PIPELINE-SPEED-1, `LARP_KEEP_SLOW` (opt-in, read once): the listed graphics pipelines no
//! draw of an earlier run asked for whose creation by the driver took longest are made right
//! after the first set and kept resident, under the drawn pipelines' commit guard.
//!
//! Why: a listed pipeline no draw asked for is made only for its blob and released (or
//! passed over by the warm manifest). Its first draw in play then waits for the driver to
//! load it on the drawing thread: 22 such waits in one run, 8.2 s in all, the longest 2.4 s,
//! every one a mesh pipeline. `LARP_RAM_KEEP_CAP` does not help there: its count is used up
//! by the first set, which the drawn rule keeps anyway.
//!
//! What is recorded: with the switch on, the driver's time for every graphics pipeline a
//! thread of ours creates (from its blob or compiled), when it is [`MIN_US`] or more, the
//! longest per key, in `slow-pipelines.txt` beside the blobs (`<microseconds> <key>` a line,
//! slowest first, at most [`FILE_MAX`] lines). A first run with the switch only records; from
//! the second, the [`count`] slowest keys no earlier draw asked for are the kept list.
//!
//! What it costs: each resident pipeline holds the driver's code and state in the process
//! (about 0.28 MB each in one run's hold: 3.5 GB for 12,689), so the default of [`DEFAULT`]
//! is some 140 MB. A recorded time is the time of one creation on a worker, beside 15 others;
//! it orders the keys, it does not predict the wait of a first use. Off: nothing is read,
//! recorded, written, reordered or kept.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const FILE: &str = "slow-pipelines.txt";
/// How many are kept with `1` or `on`.
pub(super) const DEFAULT: usize = 512;
/// The most a number can ask for.
const MOST: usize = 8000;
/// A creation under this is not recorded.
const MIN_US: u64 = 20_000;
/// The most keys the file holds.
const FILE_MAX: usize = 20_000;
/// The file is written at most this often.
const SAVE_EVERY: Duration = Duration::from_secs(30);

static ON: AtomicBool = AtomicBool::new(false);
static DIRTY: AtomicBool = AtomicBool::new(false);
static KEPT: AtomicU64 = AtomicU64::new(0);
/// The kept list; set once by [`begin`] with the switch on.
static SLOW: OnceLock<HashSet<String>> = OnceLock::new();
/// The longest recorded driver time per key, read and of this run.
static TIMES: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);
static SAVED: Mutex<Option<Instant>> = Mutex::new(None);

thread_local! {
    /// The driver's time of this thread's last pipeline creation, in microseconds.
    static LAST: Cell<u64> = const { Cell::new(0) };
}

/// How many the value asks to keep: 0 (off) unset, for `0`, `off` and anything not understood;
/// [`DEFAULT`] for `1` and `on`; else the number, at most [`MOST`].
pub(super) fn count_of(value: Option<&str>) -> usize {
    match value.map(str::trim) {
        None | Some("" | "0" | "off") => 0,
        Some("1" | "on") => DEFAULT,
        Some(v) => v.parse::<usize>().map_or(0, |n| n.min(MOST)),
    }
}

/// `LARP_KEEP_SLOW`, read once.
pub(super) fn count() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| count_of(std::env::var("LARP_KEEP_SLOW").ok().as_deref()))
}

/// `<microseconds> <key>` lines; a line not of that form is left out.
fn parse(text: &str) -> Vec<(u64, String)> {
    text.lines()
        .filter_map(|line| {
            let (us, key) = line.split_once(' ')?;
            Some((us.parse().ok()?, key.to_owned())).filter(|(_, key)| !key.is_empty())
        })
        .collect()
}

/// The file's text: slowest first, at most [`FILE_MAX`] lines; equal times by key, so the
/// same records always give the same file.
fn text_of(times: &HashMap<String, u64>) -> String {
    let mut rows: Vec<(&u64, &String)> = times.iter().map(|(key, us)| (us, key)).collect();
    rows.sort_by(|a, b| b.0.cmp(a.0).then_with(|| a.1.cmp(b.1)));
    rows.iter()
        .take(FILE_MAX)
        .map(|(us, key)| format!("{us} {key}\n"))
        .collect()
}

/// The `n` slowest recorded keys no earlier draw asked for.
fn select(times: &HashMap<String, u64>, n: usize, drawn: &HashSet<String>) -> HashSet<String> {
    let mut rows: Vec<(&u64, &String)> = times
        .iter()
        .filter(|(key, _)| !drawn.contains(*key))
        .map(|(key, us)| (us, key))
        .collect();
    rows.sort_by(|a, b| b.0.cmp(a.0).then_with(|| a.1.cmp(b.1)));
    rows.into_iter()
        .take(n)
        .map(|(_, key)| key.clone())
        .collect()
}

/// Before the listed pipelines are queued: reads the record and chooses the kept list.
/// Off: nothing.
pub(super) fn begin(drawn: &HashSet<String>) {
    let n = count();
    if n == 0 {
        return;
    }
    let read =
        super::super::blobs::dir().and_then(|dir| std::fs::read_to_string(dir.join(FILE)).ok());
    let mut times = HashMap::new();
    for (us, key) in read.as_deref().map(parse).unwrap_or_default() {
        let slot = times.entry(key).or_insert(0);
        *slot = (*slot).max(us);
    }
    let kept = select(&times, n, drawn);
    let of_kept = || kept.iter().filter_map(|key| times.get(key).copied());
    let slowest = of_kept().max().unwrap_or(0) as f64 / 1000.0;
    let least = of_kept().min().unwrap_or(0) as f64 / 1000.0;
    tracing::info!(
        asked = n,
        recorded = times.len(),
        kept_list = kept.len(),
        slowest_ms = format_args!("{slowest:.1}"),
        least_ms = format_args!("{least:.1}"),
        "pipelines (LARP_KEEP_SLOW): the slowest listed pipelines no draw asked for are made after the first set \
         and kept under the commit guard (kept_list=0: a first run with the switch only records, \
         slow-pipelines.txt beside the blobs)"
    );
    *TIMES.lock().unwrap_or_else(|e| e.into_inner()) = Some(times);
    let _ = SLOW.set(kept);
    ON.store(true, Relaxed);
}

/// Whether `key` is on the kept list. Off: false.
pub(super) fn keeps(key: &str) -> bool {
    ON.load(Relaxed) && SLOW.get().is_some_and(|slow| slow.contains(key))
}

/// The driver created a pipeline on this thread in `us` microseconds (`super::super::blobs`).
pub(crate) fn set_create(us: u64) {
    if ON.load(Relaxed) {
        LAST.with(|last| last.set(us));
    }
}

/// After a make on this thread: records the driver's time for `key` if one was taken and
/// it is long enough. Off: one load.
pub(super) fn made(key: &str, compute: bool) {
    if !ON.load(Relaxed) {
        return;
    }
    let us = LAST.with(|last| last.replace(0));
    if compute || us < MIN_US {
        return;
    }
    let mut times = TIMES.lock().unwrap_or_else(|e| e.into_inner());
    let slot = times
        .get_or_insert_with(HashMap::new)
        .entry(key.to_owned())
        .or_insert(0);
    if us > *slot {
        *slot = us;
        DIRTY.store(true, Relaxed);
    }
}

/// One on the kept list was made and kept.
pub(super) fn kept() {
    KEPT.fetch_add(1, Relaxed);
}

/// Writes the record if it changed: at the hold's end (`now`), else at most every
/// [`SAVE_EVERY`]. Off: one load.
pub(super) fn save(now: bool) {
    if !ON.load(Relaxed) || !DIRTY.load(Relaxed) {
        return;
    }
    {
        let mut saved = SAVED.lock().unwrap_or_else(|e| e.into_inner());
        if !now && saved.is_some_and(|at| at.elapsed() < SAVE_EVERY) {
            return;
        }
        *saved = Some(Instant::now());
    }
    let Some(dir) = super::super::blobs::dir() else {
        return;
    };
    DIRTY.store(false, Relaxed);
    let (text, recorded) = {
        let times = TIMES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(times) = times.as_ref() else { return };
        (text_of(times), times.len())
    };
    let part = dir.join(format!("{FILE}.{}.part", std::process::id()));
    let written = std::fs::write(&part, text).and_then(|()| std::fs::rename(&part, dir.join(FILE)));
    match written {
        Ok(()) => tracing::info!(
            recorded,
            kept_list = SLOW.get().map_or(0, HashSet::len),
            kept_resident = KEPT.load(Relaxed),
            "pipelines (LARP_KEEP_SLOW): the driver's creation times are written (slow-pipelines.txt)"
        ),
        Err(e) => {
            let _ = std::fs::remove_file(&part);
            DIRTY.store(true, Relaxed);
            tracing::warn!(error = %e, "pipelines (LARP_KEEP_SLOW): slow-pipelines.txt could not be written");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_count_is_off_unless_asked() {
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("off"),
            Some("yes"),
            Some("-3"),
        ] {
            assert_eq!(count_of(off), 0, "{off:?}");
        }
        assert_eq!(count_of(Some("1")), DEFAULT);
        assert_eq!(count_of(Some(" on ")), DEFAULT);
        assert_eq!(count_of(Some("200")), 200);
        assert_eq!(count_of(Some("900000")), MOST);
    }

    /// Off (never begun): no key is kept, a creation time is not taken, nothing is recorded
    /// or marked for writing.
    #[test]
    fn off_keeps_and_records_nothing() {
        if std::env::var_os("LARP_KEEP_SLOW").is_some() {
            return;
        }
        assert!(!keeps("a"));
        set_create(900_000);
        assert_eq!(LAST.with(Cell::get), 0);
        made("a", false);
        save(true);
        assert!(!DIRTY.load(Relaxed));
        assert!(TIMES.lock().unwrap_or_else(|e| e.into_inner()).is_none());
    }

    #[test]
    fn the_file_round_trips_slowest_first() {
        let times: HashMap<String, u64> = [
            ("k a".to_owned(), 30_000),
            ("b".to_owned(), 2_400_000),
            ("c".to_owned(), 30_000),
        ]
        .into();
        let text = text_of(&times);
        assert_eq!(text, "2400000 b\n30000 c\n30000 k a\n");
        let back: HashMap<String, u64> = parse(&text)
            .into_iter()
            .map(|(us, key)| (key, us))
            .collect();
        assert_eq!(back, times);
        // Lines not of the form are left out, the others kept.
        assert_eq!(parse("x y\n7\n12 \n15 key\n"), vec![(15, "key".to_owned())]);
    }

    /// The slowest `n` not drawn before. Must fail: a drawn one is never chosen however slow
    /// (the drawn rule keeps it), and no more than `n` are.
    #[test]
    fn the_kept_list_is_the_slowest_undrawn() {
        let times: HashMap<String, u64> = [
            ("drawn-slowest".to_owned(), 9_000_000),
            ("slow".to_owned(), 2_400_000),
            ("middle".to_owned(), 300_000),
            ("quick".to_owned(), 21_000),
        ]
        .into();
        let drawn: HashSet<String> = ["drawn-slowest".to_owned()].into();
        let want: HashSet<String> = ["slow".to_owned(), "middle".to_owned()].into();
        assert_eq!(select(&times, 2, &drawn), want);
        assert!(select(&times, 0, &drawn).is_empty());
        assert_eq!(select(&times, 10, &drawn).len(), 3);
        assert!(
            select(&times, 10, &HashSet::new()).contains("drawn-slowest"),
            "the control: undrawn, it is chosen"
        );
    }
}
