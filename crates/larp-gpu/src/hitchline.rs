//! The hitch line: when the time between two presents passes 50 ms, one line with all that the layer
//! made a thread wait for, or made in a thread's way, in that frame.
//!
//! The reports the layer writes every few seconds say a frame's average, and most of what they count
//! is in diagnostics builds only: of 27 frames over 50 ms in five drives' logs 13 had nothing near
//! them that could have been the cause. These counters are in every build. They are fed where a wait
//! or a slow making ends (never on the way that did not wait), by whatever thread had it, and read at
//! each present: so a figure may pass the frame's time (several threads waited at once), and a wait
//! that began in the frame before counts in the one it ended in.
//!
//! "Submit thread late" is a sum over calls that waited beside each other: one stop of the thread counts
//! once for each call behind it. What that thread did with the frame's time, adding up to the frame, and
//! what the calls' lateness was made of, stand at the end of the line (`crate::latesplit`). The host's
//! own calls that took 1 ms or more, on whatever thread, are named behind it (`crate::slowcalls`).
//!
//! `LARP_HITCH_LINE_MS`: a second threshold, in milliseconds (a frame of that long is told too, so a
//! number under 50 gives more lines); `0` for no line. At most four lines a second: a frame that had
//! none is counted in the next line.

use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock, TryLockError};
use std::time::{Duration, Instant};

/// What a thread waited for, or made in its way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wait {
    /// A drain of the queued texture uploads, on the thread that submits (`crate::texdrain`).
    Drain,
    /// A host texture made by a drain.
    TextureHere,
    /// A host texture made by another thread.
    Texture,
    /// A heap textures are placed in, made for a texture that needed it (`crate::texheap`).
    Heap,
    /// A pipeline that was not made yet (`crate::stallwatch::note_wait`).
    Pipeline,
    /// The title's `ReadFile` (`larp_hle`).
    ReadFile,
    /// A change of title memory's mapping, for reads of it in place.
    Remap,
    /// A read of title memory in place, for a change of its mapping.
    ReadInPlace,
    /// The write guards' lock, the write-watch journal's, the mip handles'.
    Guards,
    Journal,
    Mips,
    /// Polls of the copy queue's fence (`crate::copywait`).
    CopyPoll,
    /// `UpdateTileMappings` (`crate::sparse`).
    Tiles,
    /// The thread that submits: how long after a call was queued it began it, and its calls.
    Late,
    Run,
    /// The title's thread at present, for the thread that submits; elsewhere (a fence, a queue's
    /// release, room in the line).
    Present,
    Line,
    /// Parts of the drain's call: the textures' compaction (`crate::mips` `compact`), and the slots made
    /// again or null after the uploads.
    Compact,
    Slots,
    /// The registry of textures' lock (`crate::texevents`).
    Registry,
    /// The RAM count's thread (`crate::ramcut`, `crate::cardonly`) asking the system for the process's
    /// working set (nobody waits for that), and giving pages back to it. That takes the process's address
    /// space, which whoever reserves, frees or maps memory waits for: 256 MB given back in one go (38 ms)
    /// held the thread that submits, the read-backs' and the title's recording threads to its end (the one
    /// 36 ms `texture_send` of the r66nat capture). Counted by slice; `LARP_RAM_GIVE_SPREAD` puts sleeps
    /// between short runs of them.
    WorkingSet,
    GivenBack,
    /// A present that reads its picture back (`LARP_CAPTURE`, the control port): from its sending, through
    /// the wait for all the card has to do, to the picture taken. A measuring tool's frame, not a hitch.
    Picture,
}

const WAITS: usize = 23;

const NAMES: [(Wait, &str); WAITS] = [
    (Wait::Drain, "texture drains"),
    (Wait::TextureHere, "textures made by them"),
    (Wait::Texture, "textures made by other threads"),
    (Wait::Heap, "texture heaps made"),
    (Wait::Pipeline, "pipeline waits"),
    (Wait::ReadFile, "ReadFile"),
    (Wait::Remap, "remaps waiting for reads in place"),
    (Wait::ReadInPlace, "reads in place waiting for remaps"),
    (Wait::Guards, "guards lock"),
    (Wait::Journal, "journal lock"),
    (Wait::Mips, "mip handles' lock"),
    (Wait::CopyPoll, "copy queue polls"),
    (Wait::Tiles, "tile mappings"),
    (Wait::Late, "submit thread late"),
    (Wait::Run, "submit thread's calls"),
    (Wait::Present, "title's wait at present"),
    (Wait::Line, "title's waits for the submit thread elsewhere"),
    (Wait::Compact, "texture compaction"),
    (Wait::Slots, "slots made again or null"),
    (Wait::Registry, "texture registry's lock"),
    (Wait::WorkingSet, "working set asked for by the RAM thread"),
    (Wait::GivenBack, "RAM given back by it"),
    (Wait::Picture, "pictures read back at present"),
];

/// Since the start: microseconds and how many, by [`Wait`].
static US: [AtomicU64; WAITS] = [const { AtomicU64::new(0) }; WAITS];
static COUNT: [AtomicU64; WAITS] = [const { AtomicU64::new(0) }; WAITS];
/// Since the last present: the longest, in microseconds.
static LONGEST: [AtomicU64; WAITS] = [const { AtomicU64::new(0) }; WAITS];
/// Since the start: mip levels recorded into the drains' lists; polls of the copy queue that ran out.
static MIP_LEVELS: AtomicU64 = AtomicU64::new(0);
static POLLS_OUT: AtomicU64 = AtomicU64::new(0);

/// A thread waited `us` microseconds for `what`.
pub(crate) fn waited(what: Wait, us: u64) {
    waited_n(what, us, 1);
}

/// `n` of `what` took `us` microseconds together.
pub(crate) fn waited_n(what: Wait, us: u64, n: u64) {
    let i = what as usize;
    US[i].fetch_add(us, Relaxed);
    COUNT[i].fetch_add(n, Relaxed);
    LONGEST[i].fetch_max(us, Relaxed);
}

/// The slices given back since the start.
#[cfg(test)]
pub(crate) fn given_back() -> u64 {
    COUNT[Wait::GivenBack as usize].load(Relaxed)
}

/// A host texture was made in `us`: by a drain (`here`) or by another thread.
pub(crate) fn texture_made(us: u64, here: bool) {
    waited(if here { Wait::TextureHere } else { Wait::Texture }, us);
}

/// A drain recorded `n` mip levels.
pub(crate) fn mip_levels(n: u64) {
    MIP_LEVELS.fetch_add(n, Relaxed);
}

/// A poll of the copy queue's fence took `us`; whether the fence was reached in it.
pub(crate) fn copy_polled(us: u64, reached: bool) {
    waited(Wait::CopyPoll, us);
    POLLS_OUT.fetch_add(u64::from(!reached), Relaxed);
}

/// The title's `ReadFile` (or the C library's read) held its thread for `took`.
pub fn read_file_waited(took: Duration) {
    waited(Wait::ReadFile, took.as_micros() as u64);
}

/// `lock`'s guard; the time is counted as `what` where it was not free at once.
pub(crate) fn lock<T>(lock: &'static Mutex<T>, what: Wait) -> MutexGuard<'static, T> {
    match lock.try_lock() {
        Ok(g) => return g,
        Err(TryLockError::Poisoned(e)) => return e.into_inner(),
        Err(TryLockError::WouldBlock) => {}
    }
    let _split = crate::latesplit::within(crate::latesplit::Cause::TextureLocks);
    let began = Instant::now();
    let g = lock.lock().unwrap_or_else(|e| e.into_inner());
    waited(what, began.elapsed().as_micros() as u64);
    g
}

/// The frame time a line is written at, in any case.
const HITCH_US: u64 = 50_000;
/// The time between two lines at least.
const APART: Duration = Duration::from_millis(250);

/// The frame time a line is written from, in microseconds, with `value` of `LARP_HITCH_LINE_MS`;
/// `None`: no line.
fn threshold(value: Option<&str>) -> Result<Option<u64>, String> {
    let value = value.unwrap_or("").trim();
    if value.is_empty() {
        return Ok(Some(HITCH_US));
    }
    match value.parse::<f64>() {
        Ok(ms) if ms == 0.0 => Ok(None),
        Ok(ms) if ms > 0.0 && ms.is_finite() => Ok(Some(((ms * 1e3) as u64).min(HITCH_US))),
        _ => Err(value.to_owned()),
    }
}

fn threshold_us() -> Option<u64> {
    static AT: OnceLock<Option<u64>> = OnceLock::new();
    *AT.get_or_init(|| {
        let value = std::env::var("LARP_HITCH_LINE_MS").ok();
        threshold(value.as_deref()).unwrap_or_else(|value| {
            tracing::warn!("LARP_HITCH_LINE_MS: {value:?} is no number of milliseconds: hitch lines from 50 ms on");
            Some(HITCH_US)
        })
    })
}

/// Whether any frame has a line.
pub(crate) fn on() -> bool {
    threshold_us().is_some()
}

/// The frames over the threshold that had no line, and when the last line was.
#[derive(Default)]
struct Limiter {
    last: Option<Instant>,
    skipped: u64,
    longest: u64,
}

impl Limiter {
    /// Whether a frame of `us` at `now` has a line; with it the frames that had none since the last,
    /// and the longest of them.
    fn line(&mut self, now: Instant, us: u64) -> Option<(u64, u64)> {
        if self.last.is_some_and(|last| now.saturating_duration_since(last) < APART) {
            self.skipped += 1;
            self.longest = self.longest.max(us);
            return None;
        }
        self.last = Some(now);
        Some((std::mem::take(&mut self.skipped), std::mem::take(&mut self.longest)))
    }
}

/// What the counters were at the last present.
#[derive(Clone, Copy, Default)]
struct Seen {
    us: [u64; WAITS],
    count: [u64; WAITS],
    levels: u64,
    polls_out: u64,
    /// `crate::texdrain::totals`: the handles' ops, the placed textures' uploads, the ops put off.
    drains: [u64; 3],
    /// The process's page faults, soft and hard.
    faults: u64,
    /// The thread that submits, if there is one.
    split: Option<crate::latesplit::Figures>,
}

impl Seen {
    fn now() -> Seen {
        Seen {
            us: std::array::from_fn(|i| US[i].load(Relaxed)),
            count: std::array::from_fn(|i| COUNT[i].load(Relaxed)),
            levels: MIP_LEVELS.load(Relaxed),
            polls_out: POLLS_OUT.load(Relaxed),
            drains: crate::texdrain::totals(),
            faults: crate::ramcut::page_faults(),
            split: crate::latesplit::Figures::frame(),
        }
    }

    /// What was added since `before`.
    fn since(&self, before: &Seen) -> Seen {
        let less = |now: &[u64; WAITS], was: &[u64; WAITS]| std::array::from_fn(|i| now[i].saturating_sub(was[i]));
        Seen {
            us: less(&self.us, &before.us),
            count: less(&self.count, &before.count),
            levels: self.levels.saturating_sub(before.levels),
            polls_out: self.polls_out.saturating_sub(before.polls_out),
            drains: std::array::from_fn(|i| self.drains[i].saturating_sub(before.drains[i])),
            // (The system's count has 32 bits.)
            faults: u64::from((self.faults as u32).wrapping_sub(before.faults as u32)),
            split: self.split.zip(before.split).map(|(now, was)| now.since(&was)),
        }
    }
}

#[derive(Default)]
struct State {
    before: Seen,
    limiter: Limiter,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// A frame was presented `between` after the one before it.
pub(crate) fn frame(between: Duration) {
    let Some(from) = threshold_us() else { return };
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_default();
    let now = Seen::now();
    let seen = now.since(&state.before);
    state.before = now;
    let longest: [u64; WAITS] = std::array::from_fn(|i| LONGEST[i].swap(0, Relaxed));
    let slow = crate::slowcalls::take();
    let made = crate::pipeline::make::firstdraw::frame_text();
    let us = between.as_micros() as u64;
    if us < from {
        return;
    }
    let Some(skipped) = state.limiter.line(Instant::now(), us) else { return };
    let free = crate::cpuhelp::available_mb();
    let card = crate::cardmem::last_figures().map(|f| [f.used >> 20, f.budget >> 20]);
    let line = text(us, crate::frame::current(), &seen, &longest, skipped, free, card);
    let made = made.unwrap_or_default();
    tracing::info!("{line}{made}{}", crate::slowcalls::say(slow.as_ref(), Instant::now().checked_sub(between)));
}

/// The line: every count each time, so that a search finds each in each.
fn text(
    us: u64,
    frame: u64,
    seen: &Seen,
    longest: &[u64; WAITS],
    (skipped, skipped_longest): (u64, u64),
    free_mb: Option<u64>,
    card_mb: Option<[u64; 2]>,
) -> String {
    let ms = |us: u64| us as f64 / 1e3;
    let mut t = format!("hitch line: {:.1} ms between presents, frame {frame}", ms(us));
    if skipped > 0 {
        let _ = write!(t, " ({skipped} more since the last line, the longest {:.1} ms)", ms(skipped_longest));
    }
    for (i, (_, name)) in NAMES.iter().enumerate() {
        let _ = write!(t, "{} {name} {:.1} ms/{}", if i == 0 { ":" } else { "," }, ms(seen.us[i]), seen.count[i]);
        if seen.count[i] > 1 {
            let _ = write!(t, " (longest {:.1})", ms(longest[i]));
        }
    }
    let [ops, placed, put_off] = seen.drains;
    let _ = write!(
        t,
        ", copy queue polls run out {}, mip levels recorded {}, mip ops sent {ops} and put off {put_off}, placed \
         uploads {placed}, page faults {}",
        seen.polls_out, seen.levels, seen.faults
    );
    match free_mb {
        Some(mb) => drop(write!(t, "; PC memory available {mb} MB")),
        None => t.push_str("; PC memory available ?"),
    }
    match card_mb {
        Some([used, budget]) => drop(write!(t, ", card memory {used} of {budget} MB")),
        None => t.push_str(", card memory ?"),
    }
    if let Some(split) = &seen.split {
        let _ = write!(t, "; {}", split.say(1.0));
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_names_are_in_the_order_of_the_counters() {
        for (i, (wait, name)) in NAMES.iter().enumerate() {
            assert_eq!(*wait as usize, i, "{name}");
        }
    }

    #[test]
    fn a_line_is_from_50_ms_on_or_from_the_lower_number_set() {
        assert_eq!(threshold(None), Ok(Some(50_000)));
        assert_eq!(threshold(Some(" ")), Ok(Some(50_000)));
        assert_eq!(threshold(Some("33.4")), Ok(Some(33_400)));
        assert_eq!(threshold(Some("80")), Ok(Some(50_000)), "50 ms is told in any case");
        assert_eq!(threshold(Some("0")), Ok(None));
        assert!(threshold(Some("off")).is_err());
        assert!(threshold(Some("-1")).is_err());
        assert!(threshold(Some("inf")).is_err());
    }

    #[test]
    fn a_few_lines_a_second_and_what_had_none_is_told_by_the_next() {
        let t = Instant::now();
        let ms = Duration::from_millis;
        let mut l = Limiter::default();
        assert_eq!(l.line(t, 60_000), Some((0, 0)));
        assert_eq!(l.line(t + ms(60), 60_000), None);
        assert_eq!(l.line(t + ms(140), 80_000), None);
        assert_eq!(l.line(t + ms(249), 55_000), None);
        assert_eq!(l.line(t + ms(250), 51_000), Some((3, 80_000)));
        assert_eq!(l.line(t + ms(600), 51_000), Some((0, 0)));
    }

    /// A frame's line has that frame's counts, whatever was counted before it, and every name.
    #[test]
    fn a_line_has_the_frames_own_counts() {
        waited(Wait::Guards, 7_000);
        let before = Seen::now();
        waited(Wait::Guards, 1_500);
        waited(Wait::Guards, 2_500);
        waited_n(Wait::Tiles, 900, 3);
        copy_polled(200, false);
        mip_levels(12);
        let seen = Seen::now().since(&before);
        assert_eq!((seen.us[Wait::Guards as usize], seen.count[Wait::Guards as usize]), (4_000, 2));
        assert_eq!((seen.us[Wait::Tiles as usize], seen.count[Wait::Tiles as usize]), (900, 3));
        assert_eq!((seen.levels, seen.polls_out), (12, 1));
        let mut longest = [0; WAITS];
        longest[Wait::Guards as usize] = 2_500;
        let line = text(63_250, 99, &seen, &longest, (2, 70_000), Some(2048), Some([9000, 11000]));
        for (_, name) in NAMES {
            assert!(line.contains(name), "{name} is not in {line}");
        }
        assert!(line.starts_with("hitch line: 63.2 ms between presents, frame 99 (2 more since"), "{line}");
        assert!(line.contains("guards lock 4.0 ms/2 (longest 2.5)"), "{line}");
        assert!(line.contains("mip levels recorded 12"), "{line}");
        assert!(line.contains("PC memory available 2048 MB, card memory 9000 of 11000 MB"), "{line}");
        assert!(!line.contains('\n'));
        // Without a thread that submits nothing is said of one; with it, behind all the rest.
        let seen = Seen { split: None, ..seen };
        assert!(!text(63_250, 99, &seen, &longest, (0, 0), None, None).contains("submit thread's time"));
        let seen = Seen { split: Some(Default::default()), ..seen };
        let line = text(63_250, 99, &seen, &longest, (0, 0), None, None);
        assert!(line.contains(", card memory ?; the submit thread's time by the clock: "), "{line}");
    }

    /// A lock that is free costs no count; one that is held counts its wait.
    #[test]
    fn only_a_lock_that_was_held_is_counted() {
        static LOCK: Mutex<u32> = Mutex::new(0);
        let count = || COUNT[Wait::Mips as usize].load(Relaxed);
        let before = count();
        *lock(&LOCK, Wait::Mips) += 1;
        assert_eq!(count(), before);
        let held = LOCK.lock().unwrap();
        let waiter = std::thread::spawn(|| *lock(&LOCK, Wait::Mips));
        std::thread::sleep(Duration::from_millis(30));
        drop(held);
        assert_eq!(waiter.join().unwrap(), 1);
        assert_eq!(count(), before + 1);
    }
}
