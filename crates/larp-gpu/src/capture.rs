//! Presented frames written to PNG files, to see what reaches the screen:
//! with `LARP_CAPTURE=<folder>`, every frame whose number is a power of
//! two (the frames the log reports) is saved as `frame-<n>.png`, at half
//! size (`LARP_CAPTURE_SIZE` for every pixel or parts, [`Size`]). Diagnostics builds also log
//! operations for listed frames and dump targets, cells and bytes on demand
//! ([`key`], F7; or a file named `now` in the folder). `LARP_DUMP_TARGETS=1`
//! extends dumps to all listed frames; `0` keeps just the pictures.

use std::path::PathBuf;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// The folder frames go to, if capturing.
pub(crate) fn folder() -> Option<&'static PathBuf> {
    static FOLDER: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    FOLDER
        .get_or_init(|| larp_core::config::env_path("LARP_CAPTURE"))
        .as_ref()
}

/// Whether frames are captured (`LARP_CAPTURE` names a folder): without
/// it the capture key has nothing to do, so input leaves the key alone.
pub fn on() -> bool {
    folder().is_some()
}

/// The frame asked for on demand ([`listed`]), `u64::MAX` for none.
static NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Whether `frame` is one asked for on demand: the frame of [`NOW`] and,
/// with `LARP_CAPTURE_FRAMES=<n>`, the `n - 1` after it. For an event
/// no key press can be timed to (the first frames after a screen closes):
/// the key is pressed ahead of it and the event falls inside the run of
/// frames.
fn on_demand(frame: u64) -> bool {
    run_near(frame, 0)
}

/// Whether `frame` is in the run asked for on demand or at most `ahead` frames before it: what
/// the run's first frames show is recorded before them ([`key`]).
pub(crate) fn run_near(frame: u64, ahead: u64) -> bool {
    static FRAMES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let frames = *FRAMES.get_or_init(|| {
        parse_capture_frames(std::env::var("LARP_CAPTURE_FRAMES").ok().as_deref())
    });
    let now = NOW.load(std::sync::atomic::Ordering::Relaxed);
    now != u64::MAX && frame.saturating_add(ahead) >= now && frame.saturating_sub(now) < frames
}

/// `LARP_CAPTURE_FRAMES` as the run of frames asked for on demand ([`on_demand`]),
/// 1 when unset, not a number or 0. Trimmed like the other env numbers:
/// `set LARP_CAPTURE_FRAMES=8 ` in cmd keeps the space, and a padded number
/// must still be read.
fn parse_capture_frames(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n != 0).unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::parse_capture_frames;

    #[cfg(feature = "diagnostics")]
    #[test]
    fn target_dumps_follow_demand_only_when_unset() {
        use super::dump_requested;
        assert!(!dump_requested(None, false));
        assert!(dump_requested(None, true));
        assert!(!dump_requested(Some(false), false));
        assert!(!dump_requested(Some(false), true));
        assert!(dump_requested(Some(true), false));
        assert!(dump_requested(Some(true), true));
    }

    /// `LARP_DUMP_TARGETS=0` keeps the pictures asked for by the file `now` and
    /// writes no operations; each setting in a process of its own (read once).
    #[cfg(feature = "diagnostics")]
    #[test]
    fn picture_only_keeps_now_and_skips_operation_text() {
        const CHILD: &str = "TEST_LARP_PICTURE_ONLY";
        if let Ok(mode) = std::env::var(CHILD) {
            // Frame 1 is listed. Its poll consumes 'now' and requests frame 3.
            assert!(super::listed(1));
            assert!(super::listed(3));
            assert_eq!(super::dumped(1), mode == "all");
            assert_eq!(super::dumped(3), mode != "off");
            let mut formatted = false;
            super::op(0, || {
                formatted = true;
                "draw".to_owned()
            });
            assert_eq!(formatted, mode != "off");
            return;
        }
        let dir = std::env::temp_dir().join(format!("larp-picture-only-{}", std::process::id()));
        std::fs::create_dir(&dir).expect("fresh capture folder");
        for (value, mode) in
            [(None, "default"), (Some("0"), "off"), (Some("off"), "off"), (Some("false"), "off"), (Some("1"), "all")]
        {
            std::fs::write(dir.join("now"), []).expect("request capture");
            let mut cmd = std::process::Command::new(std::env::current_exe().expect("this test binary"));
            cmd.args(["--exact", "capture::tests::picture_only_keeps_now_and_skips_operation_text", "--test-threads=1"])
                .env(CHILD, mode)
                .env("LARP_CAPTURE", &dir)
                .env("LARP_CAPTURE_FRAMES", "1")
                .env_remove("LARP_DUMP_TARGETS");
            if let Some(value) = value {
                cmd.env("LARP_DUMP_TARGETS", value);
            }
            let output = cmd.output().expect("run the child");
            assert!(output.status.success(), "{value:?}: {output:?}");
            assert!(!dir.join("now").exists());
            let ops = dir.join("frame-1-ops.txt");
            assert_eq!(ops.exists(), mode != "off");
            if ops.exists() {
                std::fs::remove_file(ops).expect("remove test operations");
            }
        }
        std::fs::remove_dir(dir).expect("empty capture folder");
    }

    #[test]
    fn parse_capture_frames_reads_a_padded_number_and_defaults_to_1() {
        assert_eq!(parse_capture_frames(None), 1);
        assert_eq!(parse_capture_frames(Some("8")), 8);
        assert_eq!(parse_capture_frames(Some(" 8 ")), 8);
        assert_eq!(parse_capture_frames(Some("8 ")), 8);
        assert_eq!(parse_capture_frames(Some("0")), 1);
        assert_eq!(parse_capture_frames(Some("0 ")), 1);
        assert_eq!(parse_capture_frames(Some("soon")), 1);
        assert_eq!(parse_capture_frames(Some("-1")), 1);
    }
}

/// The capture key was pressed (`larp_hle`'s input: F7, in builds with
/// diagnostics): capture the picture and, unless explicitly disabled,
/// its operations and every target it writes ([`dump_targets`]).
///
/// The capture is of two presents' stretches, dumped at the second
/// ([`recorded`]): the title records a frame's lists up to a whole present
/// ahead of the one that shows them (of the 142 lists a world frame sent
/// between two presents, 93 were recorded before the first), so one
/// stretch holds from a tenth of a frame's operations to nearly all. The
/// stretch in hand is not taken: part of it is over.
pub fn key() {
    if folder().is_none() {
        tracing::warn!("capture key: no capture folder (LARP_CAPTURE; CAPTURE=1 at the launch); nothing captured");
        return;
    }
    let frame = crate::queue::presented() + 3;
    NOW.store(frame, std::sync::atomic::Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    if dump_setting() == Some(false) {
        tracing::debug!(frame, "capture key: picture only");
        return;
    }
    tracing::debug!(frame, "capture key: this frame is captured with its targets");
}

/// The capture that what is recorded now belongs to, `window` being the
/// frame the next present shows: that frame if it is captured
/// ([`listed`]), or the one after it when that one was asked for on demand
/// ([`key`]: its capture begins a present early).
#[cfg(feature = "diagnostics")]
fn recorded(window: u64) -> Option<u64> {
    if listed(window) {
        Some(window)
    } else {
        (NOW.load(std::sync::atomic::Ordering::Relaxed) == window + 1).then_some(window + 1)
    }
}

/// Test only: the lines `op` was given while the sink was set.
#[cfg(all(test, feature = "diagnostics"))]
pub(crate) static TEST_OPS: std::sync::Mutex<Option<Vec<String>>> = std::sync::Mutex::new(None);

/// Frames listed in `LARP_CAPTURE_FRAMES` (comma-separated): saved
/// too, and their draws traced at debug level.
pub(crate) fn listed(n: u64) -> bool {
    static LIST: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let named = LIST
        .get_or_init(|| {
            let list = std::env::var("LARP_CAPTURE_FRAMES").unwrap_or_default();
            list.split(',')
                .filter_map(|f| f.trim().parse().ok())
                .collect()
        })
        .contains(&n);
    // `LARP_CAPTURE_WORLD`: also the 2nd and the 6th frame after the first
    // one that ran 500 draws or more (a title's first 3D frames: their
    // numbers depend on how long the menus were shown), and the 30th and
    // the 80th (the title opens with a cutscene made in the
    // engine: later shots of it, in case the first is dark by design).
    // A file named `now` in the capture folder: a frame is captured (and
    // the file removed), as at the capture key ([`key`]).
    static CHECKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    use std::sync::atomic::Ordering::Relaxed;
    if CHECKED.swap(n, Relaxed) != n
        && let Some(f) = folder()
        && std::fs::remove_file(f.join("now")).is_ok()
    {
        NOW.store(n + 2, Relaxed);
    }
    let on_demand = on_demand(n);
    let first = WORLD.load(std::sync::atomic::Ordering::Relaxed);
    let after = n.wrapping_sub(first);
    named || on_demand || first != u64::MAX && [2, 6, 30, 80].contains(&after)
}

/// With a capture folder, for the frames [`listed`]: `what` is added to
/// the frame's `frame-<n>-ops.txt`, one line per draw, dispatch, copy,
/// clear or drop in the order recorded (the title records on several threads, so
/// lines of different lists interleave; each names its list). The file
/// says which pass writes which target, to find the pass whose output
/// stays empty.
#[cfg(feature = "diagnostics")]
pub(crate) fn op(list: usize, what: impl FnOnce() -> String) {
    use std::io::Write;
    // Test only: a sink for the listing, in place of the capture folder.
    #[cfg(test)]
    if let Some(lines) = TEST_OPS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        lines.push(what());
        return;
    }
    if dump_setting() == Some(false) {
        return;
    }
    let window = crate::queue::presented() + 1;
    let Some(frame) = recorded(window) else {
        let frame = window;
        // Before the world: the last lines are kept, and written out when
        // it starts (`before-world-ops.txt`): what the title drew just
        // before (the title shows a title card there, whose text
        // did not show).
        if world_on() && WORLD.load(std::sync::atomic::Ordering::Relaxed) == u64::MAX {
            // At most 300 lines of a frame: the world's first frame alone
            // (thousands of operations, recorded before it is known to be
            // the world's) pushed everything before it out.
            static IN_FRAME: std::sync::Mutex<(u64, u32)> = std::sync::Mutex::new((0, 0));
            {
                let mut in_frame = IN_FRAME.lock().unwrap_or_else(|e| e.into_inner());
                if in_frame.0 != frame {
                    *in_frame = (frame, 0);
                }
                in_frame.1 += 1;
                if in_frame.1 > 300 {
                    return;
                }
            }
            let what = what();
            let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
            if ring.len() >= RING_LINES {
                ring.pop_front();
            }
            ring.push_back(format!("frame {frame} list {list:#x} {what}"));
        }
        return;
    };
    let Some(folder) = folder() else {
        return;
    };
    // The newest frames' files, each with its count of lines. More than one
    // stays open: the title records on several threads, and one that took
    // its frame before a present adds its line after another has begun the
    // next frame's file. With one file, made anew whenever the frame
    // changed, that late line emptied the file of the frame before: of
    // frames captured in a row, every one but the first and the last kept
    // a dozen lines.
    static FILES: std::sync::Mutex<Vec<(u64, u64, std::fs::File)>> = std::sync::Mutex::new(Vec::new());
    const OPEN: usize = 3;
    let what = what();
    let mut files = FILES.lock().unwrap_or_else(|e| e.into_inner());
    let at = match files.iter().position(|f| f.0 == frame) {
        Some(at) => at,
        // A frame older than every open one: its file is closed and is not made anew.
        None if files.iter().any(|f| f.0 > frame) => return,
        None => {
            let Ok(made) = std::fs::File::create(folder.join(format!("frame-{frame}-ops.txt"))) else {
                return;
            };
            if files.len() == OPEN {
                files.remove(0);
            }
            files.push((frame, 0, made));
            files.len() - 1
        }
    };
    let (_, n, f) = &mut files[at];
    *n += 1;
    let _ = writeln!(f, "{n} list {list:#x} {what}");
    LAST_OP.with(|l| l.set(*n));
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// The number of the last line this thread added with [`op`].
    static LAST_OP: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The number, in the frame's `frame-<n>-ops.txt`, of the last line this
/// thread added.
#[cfg(feature = "diagnostics")]
pub(crate) fn last_op() -> u64 {
    LAST_OP.with(std::cell::Cell::get)
}

/// Runs `f`, whose lines [`last_op`] does not name: the number stays the
/// line before them (a wait recorded for a draw already noted).
#[cfg(feature = "diagnostics")]
pub(crate) fn keep_last_op<R>(f: impl FnOnce() -> R) -> R {
    let last = last_op();
    let r = f();
    LAST_OP.with(|l| l.set(last));
    r
}

/// The last lines of [`op`] before the world.
#[cfg(feature = "diagnostics")]
static RING: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
#[cfg(feature = "diagnostics")]
const RING_LINES: usize = 6000;

/// Whether `LARP_CAPTURE_WORLD` is on.
fn world_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_CAPTURE_WORLD"))
}

/// The first frame that ran 500 draws or more (`LARP_CAPTURE_WORLD`).
static WORLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// At the present of `frame`: the draws run on the host so far.
pub(crate) fn frame_drew(frame: u64, drawn: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let before = LAST.swap(drawn, Relaxed);
    world_frame_drew(frame, drawn.saturating_sub(before));
    if world_on()
        && drawn.saturating_sub(before) >= 500
        && WORLD.compare_exchange(u64::MAX, frame, Relaxed, Relaxed).is_ok()
    {
        tracing::debug!(frame, "capture: the first frame of 500 draws or more; frames {} and {} are captured", frame + 2, frame + 6);
        #[cfg(feature = "diagnostics")]
        if dump_setting() != Some(false) && let Some(folder) = folder() {
            let lines: Vec<String> = std::mem::take(&mut *RING.lock().unwrap_or_else(|e| e.into_inner())).into();
            let _ = std::fs::write(folder.join("before-world-ops.txt"), lines.join("
"));
        }
    }
}

/// Draws a frame runs on the host from which it counts as the world: the
/// figure the run's frame line and the test driver's "gameplay" use.
const WORLD_DRAWS: u64 = 1000;
/// Frames in a row of [`WORLD_DRAWS`] or more that make the world: a single
/// heavy frame of a menu or a load does not.
const WORLD_RUN: u32 = 30;

/// A run of world frames in the making: its first frame and when it was
/// presented, and its length.
#[derive(Default)]
struct WorldRun {
    from: Option<(u64, std::time::Instant)>,
    frames: u32,
}

impl WorldRun {
    /// A frame that ran `ran` draws, presented at `at`: the run's first
    /// frame and its time once the run is [`WORLD_RUN`] frames long.
    fn feed(&mut self, frame: u64, ran: u64, at: std::time::Instant) -> Option<(u64, std::time::Instant)> {
        if ran < WORLD_DRAWS {
            *self = Self::default();
            return None;
        }
        let from = *self.from.get_or_insert((frame, at));
        self.frames += 1;
        (self.frames >= WORLD_RUN).then_some(from)
    }
}

/// The world's first frame and when it was presented, once known.
static WORLD_ENTERED: std::sync::OnceLock<(u64, std::time::Instant)> = std::sync::OnceLock::new();

fn world_frame_drew(frame: u64, ran: u64) {
    if WORLD_ENTERED.get().is_some() {
        return;
    }
    static RUN: std::sync::Mutex<WorldRun> = std::sync::Mutex::new(WorldRun { from: None, frames: 0 });
    let mut run = RUN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entered) = run.feed(frame, ran, std::time::Instant::now()) {
        let _ = WORLD_ENTERED.set(entered);
        tracing::debug!(frame = entered.0, "the world: {WORLD_RUN} frames in a row of {WORLD_DRAWS} draws or more from this one");
    }
}

/// The world's first frame and when it was presented: the first of
/// [`WORLD_RUN`] frames in a row that each ran [`WORLD_DRAWS`] draws or more
/// on the host, known [`WORLD_RUN`] frames after it. The clock of the input
/// script's and the input recorder's `w<seconds>s` steps
/// (`larp_hle::modules::gameinput`), which then line up however long the
/// menus and the load took.
pub fn world_entered() -> Option<(u64, std::time::Instant)> {
    WORLD_ENTERED.get().copied()
}

#[cfg(test)]
mod world_tests {
    use super::{WORLD_DRAWS, WORLD_RUN, WorldRun};
    use std::time::{Duration, Instant};

    #[test]
    fn the_world_is_the_first_of_a_long_enough_run_of_heavy_frames() {
        let t0 = Instant::now();
        let at = |frame: u64| t0 + Duration::from_millis(frame * 16);
        let mut run = WorldRun::default();
        // A heavy menu frame alone, then a run one frame too short: no world.
        assert_eq!(run.feed(10, 5000, at(10)), None);
        assert_eq!(run.feed(11, 20, at(11)), None);
        for f in 100..100 + u64::from(WORLD_RUN) - 1 {
            assert_eq!(run.feed(f, WORLD_DRAWS, at(f)), None, "frame {f}");
        }
        assert_eq!(run.feed(200, WORLD_DRAWS - 1, at(200)), None);
        // A full run: its first frame and that frame's time.
        let first = 300;
        let mut found = None;
        for f in first..first + u64::from(WORLD_RUN) {
            found = run.feed(f, 9000, at(f));
        }
        assert_eq!(found, Some((first, at(first))));
    }
}

/// Whether frame `n` is saved.
pub(crate) fn wanted(n: u64) -> bool {
    // Before the world, with `LARP_CAPTURE_WORLD`: every 16th frame too
    // (small pictures of menus, loading screens and title cards).
    let before_world = world_on() && n.is_multiple_of(16) && WORLD.load(std::sync::atomic::Ordering::Relaxed) == u64::MAX;
    // In the world: every 8th frame's picture, a timeline of the opening
    // cutscene (its shots do not fall on the same frame numbers from run to
    // run, so single frames cannot be compared between runs).
    // `LARP_CAPTURE_WORLD_EVERY=<n>`: every nth instead (a fault that
    // shows for a few frames).
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        let n = std::env::var("LARP_CAPTURE_WORLD_EVERY").ok().and_then(|v| v.trim().parse().ok());
        n.filter(|&n| n != 0).unwrap_or(8)
    });
    let first = WORLD.load(std::sync::atomic::Ordering::Relaxed);
    let in_world = world_on() && first != u64::MAX && n > first && (n - first).is_multiple_of(every);
    folder().is_some() && (n.is_power_of_two() || listed(n) || before_world || in_world)
}

/// Saves 8-bit RGBA or BGRA rows (`pitch` bytes apart) as frame `n`.
pub(crate) fn save(n: u64, width: u32, height: u32, pitch: usize, pixels: Pixels, rows: &[u8]) {
    let size = Size::get();
    if *size == Size::Half {
        save_as(&format!("frame-{n}"), width, height, pitch, pixels, rows);
    } else {
        save_sized(size, n, width, height, pitch, pixels, rows);
    }
}

/// `LARP_CAPTURE_SIZE`: what is saved of a presented frame. Half size takes every
/// other pixel of every other row as it is: fine detail that moves over that grid
/// blinks in the pictures and not on the screen (a pan of the sky shot: roofs moving
/// 0.34 pixels a frame blinked every 2.9 frames), so shimmer under a moving camera is
/// judged from the other sizes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum Size {
    /// `half`, the default: every other pixel of every other row.
    Half,
    /// `average`: half size, each pixel the mean of 2 x 2 (of the coded values).
    Average,
    /// `full`: every pixel.
    Full,
    /// `x,y,w,h`, or several with `;` between: every pixel of these parts, each a
    /// picture of its own (`frame-<n>-c1.png`, ...).
    Parts(Vec<[u32; 4]>),
}

impl Size {
    /// `None` for a value that says nothing known.
    pub(crate) fn of(value: &str) -> Option<Self> {
        let value = value.trim();
        match value.to_ascii_lowercase().as_str() {
            "" | "half" => return Some(Self::Half),
            "average" => return Some(Self::Average),
            "full" => return Some(Self::Full),
            _ => {}
        }
        let part = |part: &str| -> Option<[u32; 4]> {
            let numbers: Option<Vec<u32>> = part.split(',').map(|v| v.trim().parse().ok()).collect();
            let part: [u32; 4] = numbers?.try_into().ok()?;
            (part[2] != 0 && part[3] != 0).then_some(part)
        };
        value.split(';').map(part).collect::<Option<Vec<_>>>().map(Self::Parts)
    }

    fn get() -> &'static Self {
        static SIZE: std::sync::OnceLock<Size> = std::sync::OnceLock::new();
        SIZE.get_or_init(|| {
            let value = std::env::var("LARP_CAPTURE_SIZE").unwrap_or_default();
            let size = Self::of(&value).unwrap_or_else(|| {
                tracing::warn!(value, "LARP_CAPTURE_SIZE: not `half`, `average`, `full` or `x,y,w,h[;x,y,w,h]`");
                Self::Half
            });
            if size == Self::Half {
                tracing::info!("LARP_CAPTURE_SIZE: NOTHING CHANGED: half size, every other pixel of every other row");
            } else {
                tracing::info!(memory_mb = held_limit() >> 20, "LARP_CAPTURE_SIZE: CHANGED: {size:?}; frames.txt lists them");
            }
            size
        })
    }

    /// The pictures of a frame of `width` x `height`: each one's name ending and part
    /// (left, top, width, height). A part ends at the frame's edge; one outside is none.
    fn pictures(&self, width: u32, height: u32) -> Vec<(String, [u32; 4])> {
        match self {
            Self::Half | Self::Average | Self::Full => vec![(String::new(), [0, 0, width, height])],
            Self::Parts(parts) => (1..)
                .zip(parts)
                .filter(|(_, [x, y, ..])| *x < width && *y < height)
                .map(|(k, &[x, y, w, h])| (format!("-c{k}"), [x, y, w.min(width - x), h.min(height - y)]))
                .collect(),
        }
    }
}

/// Bytes of pictures taken and not yet written, [`Size::Half`]'s left out.
static HELD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The most [`HELD`] may be: `LARP_CAPTURE_MEM_MB`, 768 without it.
fn held_limit() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let mb = std::env::var("LARP_CAPTURE_MEM_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.filter(|&mb| mb != 0).unwrap_or(768) << 20
    })
}

/// A picture's share of [`HELD`], given back when it is written.
struct Held(&'static std::sync::atomic::AtomicU64, u64);

impl Held {
    /// `bytes` of `held`, unless that passes `limit`.
    fn take(held: &'static std::sync::atomic::AtomicU64, bytes: u64, limit: u64) -> Option<Self> {
        use std::sync::atomic::Ordering::Relaxed;
        held.fetch_update(Relaxed, Relaxed, |now| now.checked_add(bytes).filter(|&sum| sum <= limit))
            .is_ok()
            .then(|| Self(held, bytes))
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.0.fetch_sub(self.1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The jitter of the upscaler's last dispatch, as the bits of two floats.
static JITTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The upscaler is dispatched with `jitter`: `frames.txt` has it beside the present.
pub(crate) fn note_jitter(jitter: [f32; 2]) {
    let bits = u64::from(jitter[0].to_bits()) << 32 | u64::from(jitter[1].to_bits());
    JITTER.store(bits, std::sync::atomic::Ordering::Relaxed);
}

/// As [`save_as`], in another size than half, with the memory held for it bounded:
/// a frame that would pass the bound is dropped, said in the log and in `frames.txt`.
fn save_sized(size: &Size, n: u64, width: u32, height: u32, pitch: usize, pixels: Pixels, rows: &[u8]) {
    static DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let Some(folder) = folder() else { return };
    let pictures = size.pictures(width, height);
    // The rows taken and, at worst, as much again while they are compressed.
    let bytes = |&[_, _, w, h]: &[u32; 4]| 2 * (u64::from(w) * 3 + 1) * u64::from(h);
    let held = Held::take(&HELD, pictures.iter().map(|(_, part)| bytes(part)).sum(), held_limit());
    let ms = START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64() * 1000.0;
    let jitter = JITTER.load(std::sync::atomic::Ordering::Relaxed);
    let (jx, jy) = (f32::from_bits((jitter >> 32) as u32), f32::from_bits(jitter as u32));
    let word = if held.is_some() { "saved" } else { "dropped" };
    let line = format!("{n} {ms:.2} {jx} {jy} {word}\n");
    let list = std::fs::OpenOptions::new().create(true).append(true).open(folder.join("frames.txt"));
    let _ = list.and_then(|mut list| std::io::Write::write_all(&mut list, line.as_bytes()));
    let Some(held) = held else {
        let dropped = DROPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if dropped.is_power_of_two() {
            tracing::warn!(frame = n, dropped, "capture: FRAME DROPPED, the pictures not yet written hold LARP_CAPTURE_MEM_MB");
        }
        return;
    };
    let held = std::sync::Arc::new(held);
    for (ending, part) in pictures {
        let [_, _, w, h] = part;
        let name = format!("frame-{n}{ending}");
        let (w, h, raw) = if *size == Size::Average {
            ((w / 2).max(1), (h / 2).max(1), average_rgb(width, height, pitch, pixels, rows))
        } else {
            (w, h, full_rgb(part, pitch, pixels, rows))
        };
        write_png(folder, &name, w, h, raw, Some(held.clone()));
    }
}

/// What the four bytes of a pixel of the rows hold.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Pixels {
    /// Red, green, blue, alpha: a byte each.
    Rgba,
    /// Blue, green, red, alpha: a byte each.
    Bgra,
    /// The HDR10 back buffer (`DXGI_FORMAT_R10G10B10A2_UNORM`): ten bits of
    /// red, green and blue from the low bit up, in PQ over BT.2020
    /// ([`Hdr10`] makes the picture's sRGB bytes of it).
    Hdr10,
}

impl Pixels {
    /// The pixels of a back buffer's format; its number for one no picture is made of.
    fn of(format: DXGI_FORMAT) -> Result<Self, i32> {
        match format {
            DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => Ok(Self::Rgba),
            DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => Ok(Self::Bgra),
            DXGI_FORMAT_R10G10B10A2_UNORM => Ok(Self::Hdr10),
            other => Err(other.0),
        }
    }

    /// What the control port calls them.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Rgba => "RGBA8",
            Self::Bgra => "BGRA8",
            Self::Hdr10 => "RGB10A2",
        }
    }
}

/// HDR10 pixels as sRGB bytes, for a picture any viewer shows: light up to
/// [`Hdr10::WHITE`] nits keeps its place (a white of that many nits is
/// 255), brighter light is cut there. The picture is for looking at what
/// the frame holds and for comparing frames, not a tone-mapped rendition.
pub(crate) struct Hdr10 {
    /// A 10-bit PQ code as linear light, 1.0 at [`Hdr10::WHITE`] nits.
    linear: [f32; 1024],
    /// Linear light (0 to 1 in 4095 steps) as an sRGB byte.
    srgb: [u8; 4096],
}

impl Hdr10 {
    /// The nits that become white in the picture: BT.2408's reference
    /// white (the settings' paper white is near it: 150 to 200).
    const WHITE: f32 = 203.0;

    pub(crate) fn new() -> Self {
        // SMPTE ST 2084 (PQ), code to nits.
        const M1: f64 = 0.159_301_757_812_5;
        const M2: f64 = 78.843_75;
        const C1: f64 = 0.835_937_5;
        const C2: f64 = 18.851_562_5;
        const C3: f64 = 18.687_5;
        let mut linear = [0.0; 1024];
        for (code, l) in linear.iter_mut().enumerate() {
            let e = (code as f64 / 1023.0).powf(1.0 / M2);
            let nits = 10_000.0 * ((e - C1).max(0.0) / (C2 - C3 * e)).powf(1.0 / M1);
            *l = (nits / Self::WHITE as f64) as f32;
        }
        let mut srgb = [0; 4096];
        for (i, b) in srgb.iter_mut().enumerate() {
            let l = i as f64 / 4095.0;
            let v = if l <= 0.003_130_8 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
            *b = (v * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        Self { linear, srgb }
    }

    /// The sRGB bytes of one pixel (its four bytes, the low byte first).
    pub(crate) fn rgb(&self, p: [u8; 4]) -> [u8; 3] {
        let v = u32::from_le_bytes(p);
        let at = |shift: u32| self.linear[((v >> shift) & 0x3ff) as usize];
        let (r, g, b) = (at(0), at(10), at(20));
        // BT.2020 to BT.709 primaries (BT.2087).
        let to = |x: f32| self.srgb[(x.clamp(0.0, 1.0) * 4095.0 + 0.5) as usize];
        [
            to(1.6605 * r - 0.5876 * g - 0.0728 * b),
            to(-0.1246 * r + 1.1329 * g - 0.0083 * b),
            to(-0.0182 * r - 0.1006 * g + 1.1187 * b),
        ]
    }
}

/// Saves rows of four-byte pixels ([`Pixels`]) as `<name>.png`, at half size. The rows
/// are taken here; the picture is compressed and written by a thread of
/// its own (on the submitting thread that was 18% of its time with every
/// 8th frame saved: a run's profile).
fn save_as(name: &str, width: u32, height: u32, pitch: usize, pixels: Pixels, rows: &[u8]) {
    let Some(folder) = folder() else { return };
    let (w, h) = ((width / 2).max(1), (height / 2).max(1));
    // Filter byte 0 per row, then RGB of every other pixel of every other row.
    let raw = half_rgb(width, height, pitch, pixels, rows);
    write_png(folder, name, w, h, raw, None);
}

/// Compresses and writes the scan lines `raw` of a picture of `w` x `h` as
/// `<name>.png`, on a thread of its own; `held` is let go after it.
fn write_png(folder: &std::path::Path, name: &str, w: u32, h: u32, raw: Vec<u8>, held: Option<std::sync::Arc<Held>>) {
    let path = folder.join(format!("{name}.png"));
    let write = move || {
        let _held = held;
        match store_png(&path, w, h, &raw) {
            Ok(()) => tracing::trace!(path = %path.display(), "capture: picture saved"),
            Err(e) => tracing::warn!(error = %e, path = %path.display(), "capture: picture not saved"),
        }
    };
    if let Err(e) = std::thread::Builder::new().name("capture".into()).spawn(write) {
        tracing::warn!(error = %e, "capture: picture not saved; no thread for it");
    }
}

/// Compresses the scan lines `raw` of a picture of `w` x `h` and writes them as the PNG file `path`.
pub(crate) fn store_png(path: &std::path::Path, w: u32, h: u32, raw: &[u8]) -> Result<(), String> {
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend(w.to_be_bytes());
    header.extend(h.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]); // 8-bit RGB
    chunk(&mut png, b"IHDR", &header);
    // vfrcp-larp #4239 (LARP_LIBDEFLATE, on unless 0): the picture's IDAT by libdeflate at level 3 (another
    // valid zlib stream of the same pixels); off, zlib-rs as before.
    if std::env::var("LARP_LIBDEFLATE").map_or(true, |v| v.trim() != "0") {
        let mut compressor = libdeflater::Compressor::new(libdeflater::CompressionLvl::new(3).unwrap_or_default());
        let mut compressed = vec![0u8; compressor.zlib_compress_bound(raw.len())];
        let idat_len = compressor.zlib_compress(raw, &mut compressed).map_err(|_| "compression failed")?;
        chunk(&mut png, b"IDAT", &compressed[..idat_len]);
    } else {
        let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
        let (idat, rc) = zlib_rs::compress_slice(&mut compressed, raw, zlib_rs::DeflateConfig::new(3));
        debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        chunk(&mut png, b"IDAT", idat);
    }
    chunk(&mut png, b"IEND", &[]);
    std::fs::write(path, png).map_err(|e| e.to_string())
}

/// The pictures `size` makes of a frame's rows: each one's name ending, its size and its scan lines.
pub(crate) fn pictures_of(
    size: &Size,
    width: u32,
    height: u32,
    pitch: usize,
    pixels: Pixels,
    rows: &[u8],
) -> Vec<(String, u32, u32, Vec<u8>)> {
    let half = ((width / 2).max(1), (height / 2).max(1));
    let picture = |(ending, part): (String, [u32; 4])| match size {
        Size::Half => (ending, half.0, half.1, half_rgb(width, height, pitch, pixels, rows)),
        Size::Average => (ending, half.0, half.1, average_rgb(width, height, pitch, pixels, rows)),
        Size::Full | Size::Parts(_) => (ending, part[2], part[3], full_rgb(part, pitch, pixels, rows)),
    };
    size.pictures(width, height).into_iter().map(picture).collect()
}

/// The picture's PNG scan lines: per row of the half-size picture the
/// filter byte 0, then the RGB of every other pixel of every other row.
fn half_rgb(width: u32, height: u32, pitch: usize, pixels: Pixels, rows: &[u8]) -> Vec<u8> {
    let (w, h) = ((width / 2).max(1), (height / 2).max(1));
    let hdr10 = (pixels == Pixels::Hdr10).then(Hdr10::new);
    let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0);
        let row = &rows[(2 * y).min(height as usize - 1) * pitch..];
        for x in 0..w as usize {
            let p = &row[(2 * x).min(width as usize - 1) * 4..][..4];
            match &hdr10 {
                Some(hdr10) => raw.extend(hdr10.rgb([p[0], p[1], p[2], p[3]])),
                None if pixels == Pixels::Bgra => raw.extend([p[2], p[1], p[0]]),
                None => raw.extend_from_slice(&p[..3]),
            }
        }
    }
    raw
}

/// As [`half_rgb`], of every pixel of a part (left, top, width, height) that lies
/// inside the picture.
fn full_rgb([x, y, w, h]: [u32; 4], pitch: usize, pixels: Pixels, rows: &[u8]) -> Vec<u8> {
    let hdr10 = (pixels == Pixels::Hdr10).then(Hdr10::new);
    let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
    for row in y as usize..(y + h) as usize {
        raw.push(0);
        let row = &rows[row * pitch + x as usize * 4..][..w as usize * 4];
        for p in row.chunks_exact(4) {
            match &hdr10 {
                Some(hdr10) => raw.extend(hdr10.rgb([p[0], p[1], p[2], p[3]])),
                None if pixels == Pixels::Bgra => raw.extend([p[2], p[1], p[0]]),
                None => raw.extend_from_slice(&p[..3]),
            }
        }
    }
    raw
}

/// As [`half_rgb`], each pixel the rounded mean of the 2 x 2 it stands for.
fn average_rgb(width: u32, height: u32, pitch: usize, pixels: Pixels, rows: &[u8]) -> Vec<u8> {
    let full = full_rgb([0, 0, width, height], pitch, pixels, rows);
    let (w, h, line) = (width as usize, height as usize, width as usize * 3 + 1);
    let mut raw = Vec::with_capacity((w / 2 * 3 + 1) * (h / 2));
    for y in 0..(h / 2).max(1) {
        raw.push(0);
        let (a, b) = (&full[2 * y * line + 1..][..w * 3], &full[(2 * y + 1).min(h - 1) * line + 1..][..w * 3]);
        for x in 0..(w / 2).max(1) {
            let (l, r) = (6 * x, (2 * x + 1).min(w - 1) * 3);
            raw.extend((0..3).map(|c| {
                let sum: u16 = [a[l + c], a[r + c], b[l + c], b[r + c]].into_iter().map(u16::from).sum();
                ((sum + 2) / 4) as u8
            }));
        }
    }
    raw
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(kind);
    png.extend(data);
    let crc = crc32(&png[start..]);
    png.extend(crc.to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// Records a copy of `texture` (in the copy-source state) into a
/// readback buffer.
pub(crate) fn read_back(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
) -> Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    read_back_of(device, list, texture, 0)
}

/// As [`read_back`], of subresource `sub` (the stencil plane of a
/// one-level, one-slice depth-stencil texture is subresource 1).
fn read_back_of(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    sub: u32,
) -> Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0;
    // SAFETY: a live texture; outputs for one subresource.
    unsafe {
        let desc = texture.GetDesc();
        device.GetCopyableFootprints(
            &desc,
            sub,
            1,
            0,
            Some(&mut footprint),
            None,
            None,
            Some(&mut total),
        );
    }
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: total,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; an open list; locations naming live resources.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .ok()?;
        let buffer = buffer?;
        crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, &buffer);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: footprint,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: sub,
            },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        Some((buffer, footprint))
    }
}

/// Saves a frame read back by [`read_back`]: 8-bit colour, or the HDR10
/// back buffer ([`Pixels::Hdr10`]).
pub(crate) fn save_read_back(
    frame: u64,
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    with_rows(buffer, footprint, |[width, height], pitch, pixels, rows| match pixels {
        Ok(pixels) => save(frame, width, height, pitch, pixels, rows),
        Err(format) => tracing::warn!(format, "capture: picture not saved; neither 8-bit colour nor HDR10"),
    });
}

/// Gives `with` the rows of a read-back the card has finished: the picture's size, the bytes from
/// one row to the next, what its pixels are (its format's number where no picture is made of them)
/// and the rows. Not called where the buffer cannot be mapped.
pub(crate) fn with_rows(
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    with: impl FnOnce([u32; 2], usize, Result<Pixels, i32>, &[u8]),
) {
    let f = footprint.Footprint;
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished (every submission is waited for); the
    // mapping spans the footprint's rows.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let len = f.RowPitch as usize * f.Height as usize;
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), len);
        with([f.Width, f.Height], f.RowPitch as usize, Pixels::of(f.Format), rows);
        buffer.Unmap(0, None);
    }
}

#[cfg(feature = "diagnostics")]
/// Title textures a dumped frame ([`dumped`]) renders to or writes, in
/// first-use order, saved
/// at that frame's present as `frame-<n>-<i>-<resource>-<w>x<h>-f<format>.png`
/// (what each holds at the end of the frame; formats normalized to show
/// structure: floats scaled by their largest value, depth by its range).
/// The host copies are held: the title may release a target before the
/// frame is presented.
static TARGETS: std::sync::Mutex<Vec<(usize, std::sync::Arc<crate::resource::HostTexture>)>> =
    std::sync::Mutex::new(Vec::new());

#[cfg(feature = "diagnostics")]
fn dump_setting() -> Option<bool> {
    static SETTING: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *SETTING.get_or_init(|| larp_core::switch::asked("LARP_DUMP_TARGETS"))
}

#[cfg(feature = "diagnostics")]
fn dump_requested(setting: Option<bool>, on_demand: bool) -> bool {
    setting.unwrap_or(on_demand)
}

/// Whether to dump targets, cells and bytes for the current recording window.
#[cfg(feature = "diagnostics")]
fn dumped(window: u64) -> bool {
    let setting = dump_setting();
    // Keep polling for the 'now' file via listed() even for picture-only captures.
    recorded(window).is_some_and(|frame| folder().is_some() && dump_requested(setting, on_demand(frame)))
}

#[cfg(feature = "diagnostics")]
/// Notes a title texture the frame being built renders to or writes.
pub(crate) fn note_target(resource: crate::object::This) {
    if resource.is_null() || !dumped(crate::queue::presented() + 1) {
        return;
    }
    let mut targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    if !targets.iter().any(|&(r, _)| r == resource as usize)
        && let Some(copy) = crate::resource::host_copy(resource)
    {
        targets.push((resource as usize, copy));
    }
}

#[cfg(feature = "diagnostics")]
/// At the present of frame `frame`: saves the noted targets.
pub(crate) fn dump_targets(frame: u64) {
    if dump_setting() == Some(false) {
        return;
    }
    let targets = std::mem::take(&mut *TARGETS.lock().unwrap_or_else(|e| e.into_inner()));
    let Some(host) = crate::host::host() else { return };
    for (i, (resource, copy)) in targets.iter().enumerate() {
        let texture = &copy.texture;
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        if d.SampleDesc.Count > 1 || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
            continue;
        }
        dump_one(host, copy, frame, i, *resource as crate::object::This, &d);
    }
    #[cfg(feature = "diagnostics")]
    dump_cells(frame);
    #[cfg(feature = "diagnostics")]
    dump_bytes(frame);
}

/// One entry of `LARP_DUMP_DRAW_BYTES`: a shader hash (a prefix of it)
/// and the views to read at an offset another view's word gives.
#[cfg(feature = "diagnostics")]
pub(crate) struct BytesWanted {
    pub(crate) hash: String,
    pub(crate) follows: Vec<Follow>,
}

/// `target@source.word[>>shift][&mask][*scale][#len][^count/stride]`: `len`
/// bytes (64 unless given) of view `target` from byte `((value >> shift) &
/// mask) * scale`, `value` being the 32-bit word number `word` of view
/// `source` in title memory when the draw is recorded. Views are named as
/// in the op record (`s1+8`, `root3`, `u8`). With `^count/stride`, the same
/// for each of `count` elements of `source`, `stride` bytes apart (element
/// `e`'s word at byte `e * stride + word * 4`).
///
/// Target `slot` (`slot@source.word...`, `#len` unused): instead of bytes,
/// what the view heap's slot at that index holds on the host
/// (`HostHeap::describe_pick`), each distinct index once with the elements
/// that name it.
///
/// With `pick`, written `heap@u<index>&<slot mask>>><shift>&<element
/// mask>*scale#len`: the buffer view at the view heap's slot `value & slot
/// mask`, `value` being user data `index`, from byte `((value >> shift) &
/// element mask) * scale` (a list a program picks from the heap by a
/// packed word).
#[cfg(feature = "diagnostics")]
pub(crate) struct Follow {
    pub(crate) target: String,
    pub(crate) source: String,
    pub(crate) word: u64,
    pub(crate) shift: u32,
    pub(crate) mask: u64,
    pub(crate) scale: u64,
    pub(crate) len: u64,
    /// Elements of `source` and the bytes between them (1, 0 unless given).
    pub(crate) count: u64,
    pub(crate) stride: u64,
    pub(crate) pick: Option<Pick>,
}

/// The most elements one follow repeats over.
#[cfg(feature = "diagnostics")]
pub(crate) const FOLLOW_ELEMENTS: u64 = 1 << 16;

/// The heap pick of a [`Follow`]: the user data's index, the mask that
/// gives the heap slot, and the shift and mask that give the element.
#[cfg(feature = "diagnostics")]
pub(crate) struct Pick {
    pub(crate) user: u32,
    pub(crate) slot_mask: u64,
    pub(crate) shift: u32,
    pub(crate) element_mask: u64,
}

/// The most bytes one follow reads, over all its elements (a ring of
/// records: the sea's patch records are 361,200 bytes, its 496-byte
/// entries at s1+32 719,200).
#[cfg(feature = "diagnostics")]
pub(crate) const FOLLOW_MOST: u64 = 1 << 20;

/// `LARP_DUMP_DRAW_BYTES=<hash>[:<follow>...][,...]`, parsed once.
#[cfg(feature = "diagnostics")]
fn bytes_switch() -> &'static [BytesWanted] {
    static WANTED: std::sync::OnceLock<Vec<BytesWanted>> = std::sync::OnceLock::new();
    WANTED.get_or_init(|| {
        let text = std::env::var("LARP_DUMP_DRAW_BYTES").unwrap_or_default();
        let view = |v: &str| {
            let number = |n: &str| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
            v.strip_prefix("root").is_some_and(number)
                || v.strip_prefix('u').is_some_and(number)
                || v.strip_prefix('s').and_then(|r| r.split_once('+')).is_some_and(|(a, b)| number(a) && number(b))
        };
        let follow = |f: &str| -> Option<Follow> {
            let (f, count, stride) = match f.split_once('^') {
                Some((f, repeat)) => {
                    let (count, stride) = repeat.split_once('/')?;
                    let count = count.parse::<u64>().ok().filter(|&c| c != 0)?.min(FOLLOW_ELEMENTS);
                    (f, count, stride.parse::<u64>().ok()?)
                }
                None => (f, 1, 0),
            };
            let (f, len) = match f.split_once('#') {
                Some((f, len)) => (f, len.parse::<u64>().ok().filter(|&l| l != 0)?.min(FOLLOW_MOST)),
                None => (f, 64),
            };
            let (target, rest) = f.split_once('@')?;
            if target == "heap" {
                let (rest, scale) = rest.split_once('*').unwrap_or((rest, "1"));
                let (user, rest) = rest.strip_prefix('u')?.split_once('&')?;
                let (slot_mask, rest) = rest.split_once(">>")?;
                let (shift, element_mask) = rest.split_once('&')?;
                if count != 1 {
                    return None;
                }
                return Some(Follow {
                    target: target.to_owned(),
                    source: format!("u{user}"),
                    word: 0,
                    shift: 0,
                    mask: u64::from(u32::MAX),
                    scale: scale.parse().ok()?,
                    len,
                    count,
                    stride,
                    pick: Some(Pick {
                        user: user.parse().ok()?,
                        slot_mask: slot_mask.parse().ok()?,
                        shift: shift.parse().ok().filter(|&s| s < 32)?,
                        element_mask: element_mask.parse().ok()?,
                    }),
                });
            }
            let (source, rest) = rest.rsplit_once('.')?;
            let (rest, scale) = rest.split_once('*').unwrap_or((rest, "1"));
            let (rest, mask) = match rest.split_once('&') {
                Some((rest, mask)) => (rest, mask.parse().ok()?),
                None => (rest, u64::from(u32::MAX)),
            };
            let (word, shift) = match rest.split_once(">>") {
                Some((word, shift)) => (word, shift.parse().ok().filter(|&s| s < 32)?),
                None => (rest, 0),
            };
            let follow = Follow {
                target: target.to_owned(),
                source: source.to_owned(),
                word: word.parse().ok()?,
                shift,
                mask,
                scale: scale.parse().ok()?,
                len,
                count,
                stride,
                pick: None,
            };
            ((target == "slot" || view(target)) && view(source)).then_some(follow)
        };
        let mut out = Vec::new();
        for entry in text.split(',').map(str::trim).filter(|e| !e.is_empty()) {
            let mut parts = entry.split(':');
            let hash = parts.next().unwrap_or_default().to_ascii_lowercase();
            let mut follows = Vec::new();
            for f in parts {
                match follow(f) {
                    Some(f) => follows.push(f),
                    None => tracing::warn!(
                        entry,
                        follow = f,
                        "LARP_DUMP_DRAW_BYTES: a follow is \
                         <view or slot>@<view>.<word>[>><shift>][&<mask>][*<scale>][#<bytes>][^<count>/<stride>], \
                         views s<slot>+<dword>, root<slot> or u<index>, or \
                         heap@u<index>&<slot mask>>><shift>&<element mask>[*<scale>][#<bytes>] (numbers decimal); \
                         this one is left out"
                    ),
                }
            }
            out.push(BytesWanted { hash, follows });
        }
        if !out.is_empty() {
            tracing::debug!(
                programs = out.len(),
                "LARP_DUMP_DRAW_BYTES: in dumped frames, the draws of these programs get the first bytes of each \
                 buffer they read, host copy and title memory, in frame-<n>-bytes.txt"
            );
        }
        out
    })
}

/// The entries of `LARP_DUMP_DRAW_BYTES`, in a frame whose targets are
/// dumped; `None` otherwise (and always with the switch unset).
#[cfg(feature = "diagnostics")]
pub(crate) fn bytes_wanted() -> Option<&'static [BytesWanted]> {
    let wanted = bytes_switch();
    (!wanted.is_empty() && dumped(crate::queue::presented() + 1)).then_some(wanted)
}

/// Bytes read of a view, at most: a pass's whole block of constants (the
/// exposure programs' is 1392 bytes, its switches from byte 0x3f0 on).
#[cfg(feature = "diagnostics")]
pub(crate) const BYTES_SLOT: u64 = 2048;
/// Slots of the readback buffer of [`draw_bytes`] (8 MiB).
#[cfg(feature = "diagnostics")]
const BYTES_SLOTS: u64 = 1 << 12;

/// A view [`draw_bytes`] is to read: its name and kind (`s1+8 srv`), the
/// title address and the bytes to read there (at most [`BYTES_SLOT`]),
/// what else to say of it, and where the host holds the bytes (buffer,
/// offset, what the buffer is, the bytes of the view's memory it holds
/// from there) or why that is not read.
#[cfg(feature = "diagnostics")]
pub(crate) struct ByteView {
    pub(crate) label: String,
    pub(crate) address: u64,
    pub(crate) len: u64,
    pub(crate) note: String,
    pub(crate) host: Result<(ID3D12Resource, u64, String, u64), String>,
}

/// A view as read: the title's bytes (none: unreadable), and the host's
/// slot and bytes copied there with what the buffer is, or why not.
#[cfg(feature = "diagnostics")]
struct ByteRead {
    label: String,
    address: u64,
    len: u64,
    note: String,
    title: Option<Vec<u8>>,
    host: Result<(u64, u64, String), String>,
}

/// The draws of the named programs in the dumped frames.
#[cfg(feature = "diagnostics")]
struct Bytes {
    buffer: ID3D12Resource,
    /// Slots handed out.
    next: u64,
    /// Per draw: frame, its line in the frame's operations, the stage,
    /// lines that are not views, its views.
    draws: Vec<(u64, u64, String, Vec<String>, Vec<ByteRead>)>,
    /// Views whose host bytes were not read for want of slots.
    full: u64,
}

#[cfg(feature = "diagnostics")]
static BYTE_READS: std::sync::Mutex<Option<Bytes>> = std::sync::Mutex::new(None);

/// With `LARP_DUMP_DRAW_BYTES`, before a draw (line `op` of the frame's
/// operations) of `stage`: reads each of `views` in title memory now, and
/// records on `list` copies of the host's bytes into the readback buffer,
/// for `frame-<n>-bytes.txt` ([`dump_bytes`]). `notes`: lines to print
/// with the draw.
#[cfg(feature = "diagnostics")]
pub(crate) fn draw_bytes(
    list: &crate::host::HostList,
    op: u64,
    stage: String,
    notes: Vec<String>,
    views: Vec<ByteView>,
) {
    let window = crate::queue::presented() + 1;
    let frame = recorded(window).unwrap_or(window);
    let mut guard = BYTE_READS.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: BYTES_SLOT * BYTES_SLOTS,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let mut buffer: Option<ID3D12Resource> = None;
        let Some(host) = crate::host::host() else { return };
        // SAFETY: plain creation.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        let Some(buffer) = buffer.filter(|_| made.is_ok()) else {
            tracing::warn!("LARP_DUMP_DRAW_BYTES: the readback buffer could not be made");
            return;
        };
        crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, &buffer);
        *guard = Some(Bytes { buffer, next: 0, draws: Vec::new(), full: 0 });
    }
    let Some(bytes) = guard.as_mut() else { return };
    let mut barrier = false;
    let mut reads = Vec::with_capacity(views.len());
    for v in views {
        let len = v.len.min(BYTES_SLOT);
        let mut title = vec![0u8; len as usize];
        let title = (v.address != 0 && crate::host::read_title(v.address as *const u8, &mut title)).then_some(title);
        let host = v.host.and_then(|(buffer, offset, what, held)| {
            // SAFETY: a live resource.
            let width = unsafe { buffer.GetDesc() }.Width;
            // No further than the buffer, nor than what it holds of the
            // view's memory (past that are another copy's bytes).
            let n = len.min(width.saturating_sub(offset)).min(held);
            if n == 0 {
                return Err(format!("{what}: offset {offset:#x} past its end ({width:#x}), or nothing held there"));
            }
            if bytes.next >= BYTES_SLOTS {
                bytes.full += 1;
                return Err(format!("{what}: no room left in the readback buffer"));
            }
            let slot = bytes.next;
            bytes.next += 1;
            // What shaders of the list wrote before, first.
            if !barrier {
                crate::barriers::wait(list, crate::barriers::Wait::Dump);
                barrier = true;
            }
            // SAFETY: an open list; both buffers live, the ranges inside
            // them (cut above).
            list.noted(crate::emptylists::WORK);
            unsafe { list.list.CopyBufferRegion(&bytes.buffer, slot * BYTES_SLOT, &buffer, offset, n) };
            Ok((slot, n, format!("{what}+{offset:#x}")))
        });
        reads.push(ByteRead { label: v.label, address: v.address, len, note: v.note, title, host });
    }
    bytes.draws.push((frame, op, stage, notes, reads));
}

/// At the present of frame `frame`, every submission having run: writes
/// `frame-<n>-bytes.txt`, per draw [`draw_bytes`] noted (by its line in
/// `frame-<n>-ops.txt`) each view's bytes in title memory and in the host's
/// copy, marked where the two differ, and logs the counts.
#[cfg(feature = "diagnostics")]
fn dump_bytes(frame: u64) {
    use std::fmt::Write as _;
    use std::io::Write as _;
    let mut guard = BYTE_READS.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(bytes), Some(folder)) = (guard.as_mut(), folder()) else { return };
    let (mut mine, later): (Vec<_>, Vec<_>) = bytes.draws.drain(..).partition(|d| d.0 <= frame);
    bytes.draws = later;
    let full = std::mem::take(&mut bytes.full);
    let used = bytes.next;
    if bytes.draws.is_empty() {
        bytes.next = 0;
    }
    if mine.is_empty() {
        return;
    }
    mine.sort_by_key(|d| d.1);
    let mut data = std::ptr::null_mut();
    // SAFETY: the copies finished; the mapping spans the slots handed out.
    let host: &[u8] = unsafe {
        if bytes.buffer.Map(0, None, Some(&mut data)).is_err() {
            tracing::warn!(frame, "LARP_DUMP_DRAW_BYTES: the readback buffer could not be mapped");
            return;
        }
        std::slice::from_raw_parts(data.cast::<u8>(), (BYTES_SLOT * used) as usize)
    };
    let words = |b: &[u8]| {
        let mut s = String::new();
        for w in b.chunks(4) {
            match <[u8; 4]>::try_from(w) {
                Ok(w) => {
                    let _ = write!(s, " {:08x}", u32::from_le_bytes(w));
                }
                Err(_) => {
                    s.push(' ');
                    for byte in w {
                        let _ = write!(s, "{byte:02x}");
                    }
                }
            }
        }
        s
    };
    let (mut views, mut unread, mut untitled, mut differ) = (0u64, 0u64, 0u64, 0u64);
    let mut text = String::new();
    for (_, op, stage, notes, reads) in &mine {
        let _ = writeln!(text, "op {op} stage {stage}");
        for n in notes {
            let _ = writeln!(text, "  {n}");
        }
        for r in reads {
            views += 1;
            let ours = r.host.as_ref().ok().map(|&(slot, n, _)| {
                let at = (slot * BYTES_SLOT) as usize;
                &host[at..at + n as usize]
            });
            let _ = write!(text, "  {} {:#x} {} bytes", r.label, r.address, r.len);
            if !r.note.is_empty() {
                let _ = write!(text, " ({})", r.note);
            }
            match (&r.title, ours, &r.host) {
                (Some(title), Some(ours), Ok((_, _, what))) => {
                    let common = title.len().min(ours.len());
                    let different = (0..common).filter(|&i| title[i] != ours[i]).count();
                    if different == 0 {
                        let cut = if ours.len() < title.len() { " (host cut at the end of what it holds)" } else { "" };
                        let _ = writeln!(text, " host {what}: same{cut}\n    both {}", words(title));
                    } else {
                        differ += 1;
                        let _ = writeln!(
                            text,
                            " host {what}: DIFFERS ({different} of {common} bytes)\n    title{}\n    host {}",
                            words(title),
                            words(ours)
                        );
                    }
                }
                (title, ours, host) => {
                    let host_what = match host {
                        Ok((_, _, what)) => format!("host {what}"),
                        Err(why) => {
                            unread += 1;
                            format!("host not read: {why}")
                        }
                    };
                    if title.is_none() {
                        untitled += 1;
                    }
                    let _ = writeln!(text, " {host_what}; title {}", if title.is_some() { "read" } else { "unreadable" });
                    if let Some(title) = title {
                        let _ = writeln!(text, "    title{}", words(title));
                    }
                    if let Some(ours) = ours {
                        let _ = writeln!(text, "    host {}", words(ours));
                    }
                }
            }
        }
    }
    // SAFETY: mapped above.
    unsafe { bytes.buffer.Unmap(0, None) };
    let draws = mine.len();
    tracing::debug!(
        frame,
        draws,
        views,
        host_not_read = unread,
        title_unreadable = untitled,
        differ,
        no_room = full,
        "draw bytes (LARP_DUMP_DRAW_BYTES): draws and views recorded, views whose host bytes could not be read, \
         whose title bytes could not, and whose two copies differ"
    );
    let Ok(mut file) = std::fs::File::create(folder.join(format!("frame-{frame}-bytes.txt"))) else { return };
    let _ = writeln!(
        file,
        "draw bytes (LARP_DUMP_DRAW_BYTES): per draw (its line in frame-{frame}-ops.txt), the first bytes of each \
         buffer its program reads: title memory when the draw was recorded, the host copy read back on the draw's \
         list before it; words are 32-bit little-endian. The host copy is the one the layer's lookup gives now: a \
         host slot made earlier from another copy, or left null, is not seen here. A `slot@` line says what the host's \
         view heap slot at an index the title's words give holds when the draw is recorded (NULL: no resource, reads \
         zeros); slots waiting for a texture's host copy are made later, at submission\n{draws} draws, {views} views, {unread} host not read, \
         {untitled} title unreadable, {differ} differ, {full} not read for want of room"
    );
    let _ = file.write_all(text.as_bytes());
}

/// The grid [`probe_cells`] reads: cells across and down. Cell `i` is the
/// pixel at ((2 (i mod 8) + 1) width / 16, (2 (i / 8) + 1) height / 12).
#[cfg(feature = "diagnostics")]
const CELLS: (u32, u32) = (8, 6);
/// Pixels the readback buffer of [`probe_cells`] holds (512 bytes each).
#[cfg(feature = "diagnostics")]
const CELL_SLOTS: u64 = 1 << 20;

/// What the draws of the dumped frames did to a grid of pixels of their
/// first target.
#[cfg(feature = "diagnostics")]
struct Cells {
    buffer: ID3D12Resource,
    /// Slots handed out.
    next: u64,
    /// Per draw: frame, its line in the frame's operations, the target,
    /// the grid's first slot before the draw and after it.
    draws: Vec<(u64, u64, usize, u64, u64)>,
    /// Draws not read for want of slots.
    full: u64,
}

#[cfg(feature = "diagnostics")]
static CELL_READS: std::sync::Mutex<Option<Cells>> = std::sync::Mutex::new(None);

/// With `LARP_DUMP_TARGETS`, in a listed frame: records copies of a grid
/// of pixels of `texture` (a bound render target of 8-bit colour, level 0)
/// into the readback buffer, and gives the grid's first slot. Called before
/// and after a draw, the two say which of the grid's pixels the draw
/// changed ([`cells_of_draw`]): the draw that put something where nothing
/// should be is then named in `frame-<n>-cells.txt`.
#[cfg(feature = "diagnostics")]
pub(crate) fn probe_cells(list: &ID3D12GraphicsCommandList, texture: &ID3D12Resource) -> Option<u64> {
    if !dumped(crate::queue::presented() + 1) {
        return None;
    }
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if !matches!(d.Format.0, 27..=29 | 87 | 90 | 91)
        || d.SampleDesc.Count != 1
        || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || d.Width < 64
        || d.Height < 64
    {
        return None;
    }
    let n = u64::from(CELLS.0 * CELLS.1);
    let (buffer, base) = {
        let mut cells = CELL_READS.lock().unwrap_or_else(|e| e.into_inner());
        if cells.is_none() {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: SLOT * CELL_SLOTS,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe {
                crate::host::host()?
                    .device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut buffer,
                    )
                    .ok()?;
            }
            crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, buffer.as_ref()?);
            *cells = Some(Cells { buffer: buffer?, next: 0, draws: Vec::new(), full: 0 });
        }
        let cells = cells.as_mut()?;
        if cells.next + n > CELL_SLOTS {
            cells.full += 1;
            return None;
        }
        cells.next += n;
        (cells.buffer.clone(), cells.next - n)
    };
    const RENDER_TARGET: u32 = 0x4;
    // The target is bound, so in the render target layout.
    let [read, back] = crate::barriers::read_first(texture, RENDER_TARGET, false)?;
    // SAFETY: an open list; locations naming live resources.
    unsafe {
        crate::barriers::record_textures(list, &[read]);
        for i in 0..CELLS.0 * CELLS.1 {
            let (x, y) = (
                (2 * (i % CELLS.0) + 1) * d.Width as u32 / (2 * CELLS.0),
                (2 * (i / CELLS.0) + 1) * d.Height / (2 * CELLS.1),
            );
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: SLOT * (base + u64::from(i)),
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: d.Format,
                            Width: 1,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let pixel = D3D12_BOX { left: x, top: y, front: 0, right: x + 1, bottom: y + 1, back: 1 };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&pixel));
        }
        crate::barriers::record_textures(list, &[back]);
    }
    Some(base)
}

/// Notes a draw (line `op` of the frame's operations) into `target` whose
/// grid was read into the slots from `before` and, after it, from `after`.
#[cfg(feature = "diagnostics")]
pub(crate) fn cells_of_draw(op: u64, target: usize, before: u64, after: u64) {
    let window = crate::queue::presented() + 1;
    let frame = recorded(window).unwrap_or(window);
    if let Some(cells) = CELL_READS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        cells.draws.push((frame, op, target, before, after));
    }
}

/// At the present of frame `frame`, every submission having run: writes
/// `frame-<n>-cells.txt`, one line per draw that changed a pixel of the
/// grid (its line in `frame-<n>-ops.txt`, the target, each changed cell as
/// `cell:before>after`, bytes in memory order).
#[cfg(feature = "diagnostics")]
fn dump_cells(frame: u64) {
    use std::io::Write;
    let mut guard = CELL_READS.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(cells), Some(folder)) = (guard.as_mut(), folder()) else { return };
    let (mine, later): (Vec<_>, Vec<_>) = cells.draws.drain(..).partition(|d| d.0 <= frame);
    cells.draws = later;
    let full = std::mem::take(&mut cells.full);
    let used = cells.next;
    if cells.draws.is_empty() {
        cells.next = 0;
    }
    if mine.is_empty() {
        return;
    }
    let Ok(mut file) = std::fs::File::create(folder.join(format!("frame-{frame}-cells.txt"))) else { return };
    let mut data = std::ptr::null_mut();
    // SAFETY: the copies finished; the mapping spans the slots handed out.
    unsafe {
        if cells.buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let bytes = std::slice::from_raw_parts(data.cast::<u8>(), (SLOT * used) as usize);
        let at = |slot: u64| {
            let o = (SLOT * slot) as usize;
            u32::from_be_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        };
        let _ = writeln!(
            file,
            "grid {}x{} of each draw's first target; {} draws read, {} not for want of slots",
            CELLS.0,
            CELLS.1,
            mine.len(),
            full
        );
        for &(_, op, target, before, after) in &mine {
            let changed: Vec<String> = (0..u64::from(CELLS.0 * CELLS.1))
                .filter(|&i| at(before + i) != at(after + i))
                .map(|i| format!("{i}:{:08x}>{:08x}", at(before + i), at(after + i)))
                .collect();
            if !changed.is_empty() {
                let _ = writeln!(file, "{op} {target:#x} {}", changed.join(" "));
            }
        }
        cells.buffer.Unmap(0, None);
    }
}

#[cfg(feature = "diagnostics")]
fn dump_one(
    host: &crate::host::Host,
    copy: &crate::resource::HostTexture,
    frame: u64,
    i: usize,
    resource: crate::object::This,
    d: &D3D12_RESOURCE_DESC,
) {
    let Ok(list) = host.new_list() else { return };
    let texture = &copy.texture;
    // Every submission has run: the texture is in the layouts they left,
    // and the dump's list takes it to where a copy reads it and back.
    let (there, back) = crate::barriers::bracket(copy, crate::barriers::ACCESS_COPY_SOURCE);
    let read = {
        list.noted(crate::emptylists::WORK);
        crate::barriers::record_textures(&list.list, &there);
        let read = read_back(&host.device, &list.list, texture);
        // The stencil plane of a depth-stencil target, which the title's
        // lighting reads (material class in the low bits; 0x08 "inside a
        // room", which the lamps of a room are multiplied by): the plane
        // after the depth plane of a one-level, one-slice texture.
        let stencil = (matches!(d.Format.0, 19..=22 | 44..=47)
            && d.MipLevels == 1
            && d.DepthOrArraySize == 1)
            .then(|| read_back_of(&host.device, &list.list, texture, 1))
            .flatten();
        crate::barriers::record_textures(&list.list, &back);
        (read, stencil)
    };
    let (read, stencil) = read;
    list.close();
    host.execute(&[&list]);
    if let Some((buffer, footprint)) = stencil {
        stencil_values(&buffer, &footprint, frame, resource);
    }
    let Some((buffer, footprint)) = read else { return };
    let f = footprint.Footprint;
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished; the mapping spans the footprint's rows.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let pitch = f.RowPitch as usize;
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * f.Height as usize);
        // A 24-bit depth plane comes back as 32-bit words: which depth values
        // (low 24 bits) and which top bytes it holds, the most common first.
        if matches!(d.Format.0, 44..=47) {
            let mut depths = std::collections::HashMap::<u32, u32>::new();
            let mut tops = std::collections::HashMap::<u32, u32>::new();
            for y in 0..f.Height as usize {
                for x in 0..f.Width as usize {
                    let at = y * pitch + x * 4;
                    let w = u32::from_le_bytes(rows[at..at + 4].try_into().unwrap_or([0; 4]));
                    *depths.entry(w & 0xff_ffff).or_default() += 1;
                    *tops.entry(w >> 24).or_default() += 1;
                }
            }
            let most = |m: std::collections::HashMap<u32, u32>| {
                let mut v: Vec<(u32, u32)> = m.into_iter().collect();
                v.sort_by_key(|e| std::cmp::Reverse(e.1));
                (v.len(), v.into_iter().take(12).collect::<Vec<_>>())
            };
            tracing::debug!(?resource, depths = ?most(depths), top_bytes = ?most(tops), "capture: a 24-bit depth plane's values (value, texels)");
        }
        if let Some(rgba) = to_rgba(f.Format.0 as u32, f.Width as usize, f.Height as usize, pitch, rows) {
            let name = format!(
                "frame-{frame}-{i:02}-{resource:?}-{}x{}-f{}",
                d.Width, d.Height, d.Format.0
            );
            save_as(&name, f.Width, f.Height, f.Width as usize * 4, Pixels::Rgba, &rgba);
        } else {
            tracing::debug!(format = f.Format.0, ?resource, "capture: a target not dumped, for its format");
        }
        buffer.Unmap(0, None);
    }
}

#[cfg(feature = "diagnostics")]
/// Logs which values a stencil plane read back by [`read_back_of`] holds
/// (the most common first), how many texels have each of its bits, and the
/// box of the texels with bit 3 (0x08).
fn stencil_values(
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    frame: u64,
    resource: crate::object::This,
) {
    let f = footprint.Footprint;
    let (w, h, pitch) = (f.Width as usize, f.Height as usize, f.RowPitch as usize);
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished; the mapping spans the footprint's rows of
    // one byte a texel, the last row without its padding.
    unsafe {
        if h == 0 || w == 0 || buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * (h - 1) + w);
        let mut values = [0u32; 256];
        let mut bits = [0u32; 8];
        // Left, top, right, bottom of the texels with bit 3.
        let mut inside = [u32::MAX, u32::MAX, 0, 0];
        for y in 0..h {
            for (x, &v) in rows[y * pitch..y * pitch + w].iter().enumerate() {
                values[usize::from(v)] += 1;
                for (bit, count) in bits.iter_mut().enumerate() {
                    *count += u32::from(v >> bit & 1);
                }
                if v & 8 != 0 {
                    inside = [
                        inside[0].min(x as u32),
                        inside[1].min(y as u32),
                        inside[2].max(x as u32),
                        inside[3].max(y as u32),
                    ];
                }
            }
        }
        let mut most: Vec<(usize, u32)> = values
            .iter()
            .copied()
            .enumerate()
            .filter(|v| v.1 != 0)
            .collect();
        most.sort_by_key(|v| std::cmp::Reverse(v.1));
        most.truncate(16);
        tracing::debug!(
            frame,
            ?resource,
            width = w,
            height = h,
            values = ?most,
            texels_with_bit = ?bits,
            bit3_box = ?inside,
            "capture: a stencil plane's values (value, texels)"
        );
        buffer.Unmap(0, None);
    }
}

#[cfg(feature = "diagnostics")]
fn half(h: u16) -> f32 {
    let (sign, exp, man) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    let v = match exp {
        0 => man * 2f32.powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    };
    if sign == 1 { -v } else { v }
}

#[cfg(feature = "diagnostics")]
/// A float packed in `bits` with a 5-bit exponent and `man` mantissa bits
/// (the 11- and 10-bit floats of R11G11B10).
fn small_float(bits: u32, man: u32) -> f32 {
    let (exp, m) = ((bits >> man) & 0x1f, (bits & ((1 << man) - 1)) as f32);
    match exp {
        0 => m / (1 << man) as f32 * 2f32.powi(-14),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + m / (1 << man) as f32) * 2f32.powi(e as i32 - 15),
    }
}

#[cfg(feature = "diagnostics")]
/// Rows of a host format as 8-bit RGBA: 8-bit color as is, everything else
/// as channel values scaled so the largest finite one is white (single
/// channels: lowest black, highest white, as grey). `None` for formats not
/// handled.
fn to_rgba(format: u32, w: usize, h: usize, pitch: usize, rows: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(w * h * 4);
    let px = |x: usize, y: usize, n: usize| &rows[y * pitch + x * n..][..n];
    let u16_at = |b: &[u8], i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
    let u32_at = |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap_or([0; 4]));
    // Channel values as floats, then scaled.
    type Decode = Box<dyn Fn(&[u8]) -> [f32; 3]>;
    let (n, decode): (usize, Decode) = match format {
        27..=32 => {
            for y in 0..h {
                for x in 0..w {
                    let p = px(x, y, 4);
                    out.extend([p[0], p[1], p[2], 255]);
                }
            }
            return Some(out);
        }
        // B8G8R8A8 and B8G8R8X8 (89 is R10G10B10_XR_BIAS_A2, below).
        87 | 88 | 90..=93 => {
            for y in 0..h {
                for x in 0..w {
                    let p = px(x, y, 4);
                    out.extend([p[2], p[1], p[0], 255]);
                }
            }
            return Some(out);
        }
        // B5G6R5, B5G5R5A1 and B4G4R4A4 store blue in the low bits.
        85 | 86 | 115 => {
            let (rb_bits, green_bits) = match format {
                85 => (5, 6),
                86 => (5, 5),
                _ => (4, 4),
            };
            let unorm8 = |value: u16, bits: u32| {
                let max = (1u16 << bits) - 1;
                (((value & max) * 255 + max / 2) / max) as u8
            };
            for y in 0..h {
                for x in 0..w {
                    let word = u16_at(px(x, y, 2), 0);
                    out.extend([
                        unorm8(word >> (rb_bits + green_bits), rb_bits),
                        unorm8(word >> rb_bits, green_bits),
                        unorm8(word, rb_bits),
                        255,
                    ]);
                }
            }
            return Some(out);
        }
        23..=25 | 89 => (4, Box::new(move |b| {
            let v = u32_at(b, 0);
            [(v & 0x3ff) as f32, (v >> 10 & 0x3ff) as f32, (v >> 20 & 0x3ff) as f32]
        })),
        26 => (4, Box::new(move |b| {
            let v = u32_at(b, 0);
            [small_float(v & 0x7ff, 6), small_float(v >> 11 & 0x7ff, 6), small_float(v >> 22, 5)]
        })),
        9..=10 => (8, Box::new(move |b| [half(u16_at(b, 0)), half(u16_at(b, 1)), half(u16_at(b, 2))])),
        11..=14 => (8, Box::new(move |b| [0, 1, 2].map(|i| f32::from(u16_at(b, i))))),
        33..=34 => (4, Box::new(move |b| [half(u16_at(b, 0)), half(u16_at(b, 1)), 0.0])),
        1..=2 => (16, Box::new(move |b| {
            [0, 1, 2].map(|i| f32::from_bits(u32_at(b, i)))
        })),
        15..=16 => (8, Box::new(move |b| [f32::from_bits(u32_at(b, 0)), f32::from_bits(u32_at(b, 1)), 0.0])),
        35..=38 => (4, Box::new(move |b| [f32::from(u16_at(b, 0)), f32::from(u16_at(b, 1)), 0.0])),
        48..=52 => (2, Box::new(move |b| [f32::from(b[0]), f32::from(b[1]), 0.0])),
        // Single channels (and depth planes): shown as grey.
        39..=43 => (4, Box::new(move |b| [f32::from_bits(u32_at(b, 0)); 3])),
        19..=22 => (8, Box::new(move |b| [f32::from_bits(u32_at(b, 0)); 3])),
        44..=47 => (4, Box::new(move |b| [(u32_at(b, 0) & 0xff_ffff) as f32; 3])),
        53..=54 => (2, Box::new(move |b| [half(u16_at(b, 0)); 3])),
        55..=59 => (2, Box::new(move |b| [f32::from(u16_at(b, 0)); 3])),
        60..=65 => (1, Box::new(move |b| [f32::from(b[0]); 3])),
        _ => return None,
    };
    let values: Vec<[f32; 3]> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| decode(px(x, y, n)))
        .collect();
    let grey = matches!(format, 19..=22 | 39..=47 | 53..=65);
    let finite = values.iter().flatten().copied().filter(|v| v.is_finite());
    let (low, high) = if grey {
        finite.fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v), h.max(v)))
    } else {
        (0.0, finite.fold(0.0f32, f32::max))
    };
    let range = (high - low).max(1e-20);
    // How much of the target holds anything: a lit scene and one bright
    // lamp on black have the same highest value.
    let above = values.iter().filter(|v| v.iter().any(|c| c.is_finite() && *c > low)).count();
    let nonzero_percent = above as f32 * 100.0 / values.len().max(1) as f32;
    // Texels with a channel that is no number, and with an infinite one:
    // the range and the share above leave them out, and the picture shows
    // them white.
    let share = |of: fn(&f32) -> bool| {
        values.iter().filter(|v| v.iter().any(of)).count() as f32 * 100.0 / values.len().max(1) as f32
    };
    let (nan_percent, infinite_percent) = (share(|c| c.is_nan()), share(|c| c.is_infinite()));
    tracing::debug!(format, low, high, nonzero_percent, nan_percent, infinite_percent, "capture: a target's values");
    // Small float colour targets (the 1x1 luminance and exposure targets):
    // every texel's four channels as numbers. The picture has no alpha and
    // eight bits a channel.
    if matches!(format, 1..=2 | 9..=10) && w * h <= 16 {
        for y in 0..h {
            for x in 0..w {
                let b = px(x, y, n);
                let texel: [f32; 4] = if n == 16 {
                    [0, 1, 2, 3].map(|i| f32::from_bits(u32_at(b, i)))
                } else {
                    [0, 1, 2, 3].map(|i| half(u16_at(b, i)))
                };
                tracing::debug!(format, x, y, ?texel, "capture: a target's texel");
            }
        }
    }
    // R32_UINT targets hold packed light (the title reads them back as
    // R9G9B9E5): as floats their low, high and share above the lowest say
    // nothing. How many texels hold any bit, and the highest channel value
    // of the packed reading.
    if format == 42 {
        let (mut set, mut packed_high) = (0usize, 0f32);
        for y in 0..h {
            for x in 0..w {
                let v = u32_at(px(x, y, 4), 0);
                set += usize::from(v != 0);
                let scale = 2f32.powi((v >> 27) as i32 - 24);
                for k in 0..3 {
                    packed_high = packed_high.max((v >> (9 * k) & 0x1ff) as f32 * scale);
                }
            }
        }
        let nonzero_bits_percent = set as f32 * 100.0 / (w * h).max(1) as f32;
        tracing::debug!(format, nonzero_bits_percent, packed_high, "capture: a target's values as packed light");
        // The same words as plain numbers, by class. Tables of indices and
        // masks say nothing as floats or as packed light: in the title's
        // shadow-mask table 0 is a block in full shadow, a word up to 255
        // one value for the block, above that a block of the atlas, and all
        // ones a texel never written.
        let mut classes = [0usize; 6];
        let mut highest_below_ones = 0u32;
        for y in 0..h {
            for x in 0..w {
                let v = u32_at(px(x, y, 4), 0);
                classes[match v {
                    0 => 0,
                    1..=15 => 1,
                    16..=255 => 2,
                    256..=0x00ff_ffff => 3,
                    u32::MAX => 5,
                    _ => 4,
                }] += 1;
                if v != u32::MAX {
                    highest_below_ones = highest_below_ones.max(v);
                }
            }
        }
        tracing::debug!(
            format,
            width = w,
            height = h,
            zero = classes[0],
            one_to_15 = classes[1],
            to_255 = classes[2],
            to_24_bits = classes[3],
            larger = classes[4],
            all_ones = classes[5],
            highest_below_ones,
            "capture: a target's values as words"
        );
    }
    // Float colours (scene light) go through a cube root: scaled linearly,
    // a night scene under one lamp of 50 units came out all black.
    let curved = matches!(format, 1..=2 | 9..=10 | 26);
    for v in values {
        // What is no number is shown in a colour no scaled value takes
        // beside its neighbours: magenta for a texel with a NaN, cyan for
        // one with an infinity.
        if v.iter().any(|c| c.is_nan()) {
            out.extend([255, 0, 255, 255]);
            continue;
        }
        if v.iter().any(|c| c.is_infinite()) {
            out.extend([0, 255, 255, 255]);
            continue;
        }
        let c = v.map(|c| {
            let t = ((c - low) / range).clamp(0.0, 1.0);
            ((if curved { t.cbrt() } else { t }) * 255.0) as u8
        });
        out.extend([c[0], c[1], c[2], 255]);
    }
    Some(out)
}

#[cfg(feature = "diagnostics")]
/// Pixels per side of the grid [`probe`] reads.
const GRID: u32 = 4;
#[cfg(feature = "diagnostics")]
/// Bytes between the grid's pixels in the readback buffer (placement
/// alignment).
const SLOT: u64 = 512;

#[cfg(feature = "diagnostics")]
/// Whether [`probe`] may copy from a resource: a single-sampled,
/// non-degenerate TEXTURE2D of one of the 8-bit colour formats the grid's
/// 256-byte footprints name. The guards [`probe_cells`] applies before it
/// copies a pixel box: a multisampled, 3D or volume resource, or one under
/// 64 pixels on a side, is a validation error (device removal on strict
/// drivers) at `CopyTextureRegion`.
fn probeable(format: i32, samples: u32, dimension: i32, width: u64, height: u64) -> bool {
    matches!(format, 27..=29 | 87 | 90 | 91)
        && samples == 1
        && dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D.0
        && width >= 64
        && height >= 64
}

#[cfg(feature = "diagnostics")]
/// Records copies of a grid of pixels of `texture` (8-bit color, in the
/// copy-source state) into a readback buffer, to tell black frames.
pub(crate) fn probe(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
) -> Option<ID3D12Resource> {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if !probeable(d.Format.0, d.SampleDesc.Count, d.Dimension.0, d.Width, d.Height as u64) {
        return None;
    }
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: SLOT * u64::from(GRID * GRID),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; an open list; locations naming live resources.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .ok()?;
        let buffer = buffer?;
        crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, &buffer);
        for i in 0..GRID * GRID {
            let (x, y) = (
                (2 * (i % GRID) + 1) * d.Width as u32 / (2 * GRID),
                (2 * (i / GRID) + 1) * d.Height / (2 * GRID),
            );
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: SLOT * u64::from(i),
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: d.Format,
                            Width: 1,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let pixel = D3D12_BOX {
                left: x,
                top: y,
                front: 0,
                right: x + 1,
                bottom: y + 1,
                back: 1,
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&pixel));
        }
        Some(buffer)
    }
}

#[cfg(feature = "diagnostics")]
/// Whether every pixel [`probe`] read is (near) black.
pub(crate) fn black(buffer: &ID3D12Resource) -> bool {
    let mut data = std::ptr::null_mut();
    // SAFETY: the copies finished (every submission is waited for).
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return false;
        }
        let bytes =
            std::slice::from_raw_parts(data.cast::<u8>(), (SLOT * u64::from(GRID * GRID)) as usize);
        let level = bytes
            .chunks(SLOT as usize)
            .flat_map(|pixel| pixel[..3].iter().copied())
            .max()
            .unwrap_or(0);
        buffer.Unmap(0, None);
        let mut levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
        if levels.len() == 12 {
            levels.pop_front();
        }
        levels.push_back(level);
        level < 8
    }
}

#[cfg(feature = "diagnostics")]
/// The brightest probed channel of the last frames, oldest first: a fade
/// darkens over several, a glitch drops at once.
static LEVELS: std::sync::Mutex<std::collections::VecDeque<u8>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

#[cfg(feature = "diagnostics")]
pub(crate) fn recent_levels() -> Vec<u8> {
    let levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
    levels.iter().copied().collect()
}

#[cfg(all(test, feature = "diagnostics"))]
mod packed_bgr_tests {
    #[test]
    fn packed_bgr_targets_preserve_color_and_skip_row_padding() {
        // Each 2x2 target has red, green, blue and a mixed color. The first
        // row has a padding word, and alpha bits do not affect the RGB dump.
        for (format, words, mixed) in [
            (85, [0xf800u16, 0x07e0, 0x001f, 0x8408], [132, 130, 66, 255]),
            (86, [0x7c00, 0x03e0, 0x801f, 0xc208], [132, 132, 66, 255]),
            (115, [0x0f00, 0x00f0, 0xf00f, 0xf841], [136, 68, 17, 255]),
        ] {
            let [red, green, blue, blend] = words;
            let rows = [red, green, 0xcafe, blue, blend]
                .map(u16::to_le_bytes)
                .concat();
            let expected = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], mixed].concat();
            assert_eq!(
                super::to_rgba(format, 2, 2, 6, &rows),
                Some(expected),
                "format {format}"
            );
        }
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod probe_shape_tests {
    use super::probeable;

    const TEXTURE2D: i32 = 3;
    const TEXTURE1D: i32 = 2;
    const TEXTURE3D: i32 = 4;

    #[test]
    fn probe_rejects_shapes_copy_texture_region_cannot_read() {
        // Multisampled (SampleDesc.Count > 1).
        assert!(!probeable(27, 2, TEXTURE2D, 1920, 1080), "2x MSAA target");
        assert!(!probeable(27, 4, TEXTURE2D, 1920, 1080), "4x MSAA target");
        // Non-TEXTURE2D.
        assert!(!probeable(27, 1, TEXTURE1D, 1920, 1080), "1D texture");
        assert!(!probeable(27, 1, TEXTURE3D, 1920, 1080), "3D texture");
        assert!(!probeable(27, 1, 0, 1920, 1080), "buffer");
        // Degenerate extents (the pixel box would fall outside).
        assert!(!probeable(27, 1, TEXTURE2D, 63, 1080), "width 63");
        assert!(!probeable(27, 1, TEXTURE2D, 1920, 0), "height 0");
        assert!(!probeable(27, 1, TEXTURE2D, 0, 0), "zero-sized");
        // Formats outside the 8-bit colour set the footprints name.
        assert!(!probeable(0, 1, TEXTURE2D, 1920, 1080), "R32G32B32A32_FLOAT");
    }

    #[test]
    fn probe_still_accepts_single_sampled_texture2d_targets() {
        // The formats the pre-fix check accepted, single-sampled and at
        // least 64 on a side: still probed.
        for format in [27i32, 28, 29, 87, 90, 91] {
            assert!(probeable(format, 1, TEXTURE2D, 1920, 1080), "format {format}");
            assert!(probeable(format, 1, TEXTURE2D, 64, 64), "format {format} at 64x64");
        }
    }
}

#[cfg(test)]
mod hdr10_tests {
    use super::{Hdr10, Pixels, half_rgb};

    /// The 10-bit PQ code of `nits` (ST 2084, the inverse of what [`Hdr10`] holds).
    fn code(nits: f64) -> u32 {
        let y = (nits / 10_000.0).powf(0.159_301_757_812_5);
        (((0.835_937_5 + 18.851_562_5 * y) / (1.0 + 18.687_5 * y)).powf(78.843_75) * 1023.0).round() as u32
    }

    fn pixel(r: u32, g: u32, b: u32) -> [u8; 4] {
        (r | g << 10 | b << 20 | 3 << 30).to_le_bytes()
    }

    #[test]
    fn greys_keep_their_place_up_to_white() {
        let hdr10 = Hdr10::new();
        assert_eq!(hdr10.rgb(pixel(0, 0, 0)), [0, 0, 0]);
        // Reference white, and everything brighter, is white.
        let white = code(203.0);
        assert!(hdr10.rgb(pixel(white, white, white)).iter().all(|&v| v >= 254), "white, within its code's step");
        assert_eq!(hdr10.rgb(pixel(1023, 1023, 1023)), [255, 255, 255]);
        // 18% of white is sRGB's middle grey (118), within a step of the 10-bit code.
        let mid = code(203.0 * 0.18);
        let [r, g, b] = hdr10.rgb(pixel(mid, mid, mid));
        assert!(r.abs_diff(g) <= 1 && g.abs_diff(b) <= 1, "a grey stays grey: {r} {g} {b}");
        assert!((116..=120).contains(&r), "middle grey: {r}");
        // Brighter in, never darker out.
        let mut last = 0;
        for c in 0..1024 {
            let [r, ..] = hdr10.rgb(pixel(c, c, c));
            assert!(r >= last, "code {c}");
            last = r;
        }
    }

    #[test]
    fn a_colour_is_read_from_its_own_bits() {
        let hdr10 = Hdr10::new();
        let c = code(100.0);
        // BT.2020 red alone is redder than sRGB can show: red high, the others cut at 0.
        let [r, g, b] = hdr10.rgb(pixel(c, 0, 0));
        assert!(r > 150 && g == 0 && b == 0, "red: {r} {g} {b}");
        let [r, g, b] = hdr10.rgb(pixel(0, 0, c));
        assert!(b > 150 && r == 0 && g == 0, "blue: {r} {g} {b}");
    }

    #[test]
    fn the_picture_is_every_other_pixel_in_each_layout() {
        // 4x2 pixels, pitch of 5 pixels (a padded row).
        let grey = code(203.0 * 0.18);
        let mut rows = vec![0u8; 5 * 4 * 2];
        rows[8..12].copy_from_slice(&pixel(grey, grey, grey));
        let raw = half_rgb(4, 2, 20, Pixels::Hdr10, &rows);
        assert_eq!(raw.len(), 1 + 2 * 3);
        assert_eq!(&raw[..4], &[0, 0, 0, 0]);
        assert!(raw[4] > 100 && raw[4].abs_diff(raw[5]) <= 1 && raw[5].abs_diff(raw[6]) <= 1);
        let rows: Vec<u8> = (0..40).collect();
        assert_eq!(half_rgb(4, 2, 20, Pixels::Rgba, &rows), [0, 0, 1, 2, 8, 9, 10]);
        assert_eq!(half_rgb(4, 2, 20, Pixels::Bgra, &rows), [0, 2, 1, 0, 10, 9, 8]);
    }
}

#[cfg(test)]
mod size_tests {
    use super::{Held, Pixels, Size, average_rgb, full_rgb, half_rgb};

    /// `w` x `h` pixels in rows of `pitch` bytes, each (x, y, 7, 255), the rest 0xee.
    fn picture(w: u8, h: u8, pitch: usize) -> Vec<u8> {
        let mut rows = vec![0xee; pitch * usize::from(h)];
        for y in 0..h {
            for x in 0..w {
                rows[usize::from(y) * pitch + usize::from(x) * 4..][..4].copy_from_slice(&[x, y, 7, 255]);
            }
        }
        rows
    }

    #[test]
    fn the_sizes_are_read_and_the_default_is_half() {
        for half in ["", "half", " Half "] {
            assert_eq!(Size::of(half), Some(Size::Half), "{half}");
        }
        assert_eq!(Size::of("average"), Some(Size::Average));
        assert_eq!(Size::of("full"), Some(Size::Full));
        assert_eq!(Size::of(" 8, 4,1600,900 "), Some(Size::Parts(vec![[8, 4, 1600, 900]])));
        assert_eq!(Size::of("0,0,2,2;4,4,1,1"), Some(Size::Parts(vec![[0, 0, 2, 2], [4, 4, 1, 1]])));
        for wrong in ["1", "1,2,3", "1,2,0,4", "1,2,3,4;", "a,b,c,d"] {
            assert_eq!(Size::of(wrong), None, "{wrong}");
        }
    }

    #[test]
    fn a_part_ends_at_the_frames_edge_and_keeps_its_number() {
        let parts = Size::Parts(vec![[4000, 0, 10, 10], [3000, 1400, 1600, 900]]);
        assert_eq!(parts.pictures(3440, 1440), [("-c2".to_owned(), [3000, 1400, 440, 40])]);
        assert_eq!(Size::Full.pictures(3440, 1440), [(String::new(), [0, 0, 3440, 1440])]);
    }

    #[test]
    fn a_part_holds_every_pixel_in_the_order_of_the_rows() {
        let rows = picture(4, 3, 20);
        assert_eq!(full_rgb([1, 1, 2, 2], 20, Pixels::Rgba, &rows), [0, 1, 1, 7, 2, 1, 7, 0, 1, 2, 7, 2, 2, 7]);
        assert_eq!(full_rgb([3, 2, 1, 1], 20, Pixels::Bgra, &rows), [0, 7, 2, 3]);
        // Half size has none of the odd columns and rows: what `average` is for.
        assert_eq!(half_rgb(4, 2, 20, Pixels::Rgba, &rows), [0, 0, 0, 7, 2, 0, 7]);
        // Means of x 0,1 | 2,3 and y 0,1, a half rounded up.
        assert_eq!(average_rgb(4, 2, 20, Pixels::Rgba, &rows), [0, 1, 1, 7, 3, 1, 7]);
    }

    #[test]
    fn the_memory_held_is_bounded_and_given_back() {
        static HELD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let first = Held::take(&HELD, 60, 100);
        assert!(first.is_some());
        assert!(Held::take(&HELD, 50, 100).is_none(), "past the bound");
        let second = Held::take(&HELD, 40, 100);
        assert!(second.is_some());
        drop(first);
        assert!(Held::take(&HELD, 60, 100).is_some());
        drop(second);
        assert_eq!(HELD.load(std::sync::atomic::Ordering::Relaxed), 0);
    }
}
