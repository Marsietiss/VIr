//! A run's report: what its log, and its frame capture when there is one, say about how the run
//! went. Both are read as streams, off the window's thread; what is kept of them is small and is
//! cached beside the launcher's own data, never in the package's logs folder.
//!
//! The log's lines read here, with the module that writes them:
//! - `larp_gpu::host`: every 5 s "times between presents over N frames: …" then "X fps, Y
//!   ms/frame (…), N draws/frame; …", and "card memory, the system's count: …";
//! - `larp_gpu::stallwatch`: "stall-watch: memory pressure, last second …", and as warnings "a hard
//!   pipeline wait over 50 ms …", "a lock held over 500 ms …", "present stalled; every thread's
//!   stack dumped to this file …";
//! - `larp_gpu::pipeline::make`: "pipeline: a draw or dispatch waited for its pipeline in play …";
//! - `larp_gpu::cpuhelp::stream`: "stream help: a boosted making took … ms";
//! - `larp_hle::modules::lifecycle`: "title: ending (…)", the mark of a run that closed itself.
//!
//! The capture is PresentMon's CSV, one row a frame: its time column counts from PresentMon's
//! start, not the game's, so the two clocks are matched by the long frames both recorded.
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    time::SystemTime,
};

/// Changed whenever the parsing or the kept numbers change: a cached report of another version
/// is made again.
const VERSION: u32 = 4;
/// Draws a frame from which a 5 s window counts as the world rather than a menu or a load (the
/// engine's session watch takes under 500 for "a load, a menu or a cut to black").
const WORLD_DRAWS: u32 = 1500;
/// The windows after the world first shows that still count as its load-in.
const LOAD_IN_WINDOWS: usize = 2;
/// A frame from which the list names it.
const HITCH_MS: f32 = 100.;
/// The most points the graph is given.
const POINTS: usize = 1200;

/// One 5 s line pair of the engine.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Window {
    /// Seconds from the log's first timed line to the window's end.
    pub end: f32,
    pub frames: u32,
    pub mean_ms: f32,
    pub median_ms: f32,
    pub p99_ms: f32,
    pub longest_ms: f32,
    pub draws: u32,
}
impl Window {
    fn world(&self) -> bool {
        self.draws >= WORLD_DRAWS
    }
}

/// Something the log names that holds frames up.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Hitch {
    /// Seconds from the log's first timed line.
    pub at: f32,
    pub ms: f32,
    pub cause: String,
    /// In the world, past its load-in.
    pub in_play: bool,
}

/// One point of the graph: an interval's frames.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Point {
    /// Seconds from the log's first timed line, the interval's middle.
    pub at: f32,
    /// The median frame time of the interval, ms.
    pub typical: f32,
    /// Its longest frame, ms.
    pub longest: f32,
}

/// The headline numbers. From a capture they are counted frame by frame; from the log's 5 s
/// lines they are put together from each window's own numbers, and `exact` is false.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stats {
    pub exact: bool,
    /// Whether they are of the world alone (menus, loads and the load-in left out) or, in a run
    /// that never got there, of everything.
    pub of_play: bool,
    pub frames: u64,
    pub seconds: f32,
    pub average_fps: f32,
    pub median_ms: f32,
    pub p99_ms: f32,
    /// The mean rate of the slowest hundredth of the frames; only from a capture.
    pub low_1_fps: Option<f32>,
    pub longest_ms: f32,
    /// Frames over 33.3, 50 and 100 ms. Without a capture: the windows that had one, so at
    /// least that many frames.
    pub over: [u32; 3],
}

/// How the run ended, as far as its log tells.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum End {
    /// "title: ending (…)": the game closed.
    Closed(String),
    /// The log stops without it.
    Stopped,
    /// The log is still being written.
    Running,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
pub struct Header {
    /// "0.1.0-dev.1 · e5054003c51f".
    pub build: String,
    pub console: String,
    pub gpu: String,
    pub resolution: String,
    /// The launcher's name for the settings the run started with, when it started the run.
    pub profile: String,
    /// How many engine switches the launch set.
    pub switches: u32,
    /// The game settings the file held, "key=value" each.
    pub settings: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Report {
    version: u32,
    pub header: Header,
    /// The log's first timed line, seconds since 1970 (UTC).
    pub started: Option<f64>,
    /// From the first timed line to the last.
    pub seconds: f32,
    pub end: End,
    /// Whether a frame capture was read, and how many frames it had.
    pub captured: Option<u64>,
    /// With a capture: whether its clock could be matched to the log's by frames both name. If
    /// not, the two are lined up at their ends and the list's times may be off by seconds.
    pub clocks_matched: bool,
    pub points: Vec<Point>,
    /// Seconds a point of the graph stands for.
    pub point_seconds: f32,
    pub stats: Option<Stats>,
    /// The longest first.
    pub hitches: Vec<Hitch>,
    /// How many more the log names than the list keeps.
    pub hitches_more: u32,
    /// Seconds to the first 5 s line with frames in it (the menus), to within those 5 s.
    pub first_frames: Option<f32>,
    /// Seconds to the first window in the world, to within 5 s.
    pub world: Option<f32>,
    /// The median of the world's windows.
    pub draws: Option<u32>,
    /// The most draws a frame any window had.
    pub draws_most: Option<u32>,
    /// Draws a frame over the run: one value for each 5 s line, at the window's middle (seconds
    /// from the log's first timed line).
    pub draws_over_time: Vec<(f32, u32)>,
    /// The most of the card's own memory in use, and its budget then, MB.
    pub card_mb: Option<(u32, u32)>,
    /// The least RAM free, MB.
    pub free_ram_mb: Option<u32>,
    pub warnings: u32,
    pub errors: u32,
    /// The first error line's text.
    pub first_error: Option<String>,
}

impl Report {
    /// One or two words on how the run felt, from its numbers; `None` without frames.
    pub fn verdict(&self) -> Option<&'static str> {
        let s = self.stats.as_ref()?;
        let per_minute = |n: u32| n as f32 / (s.seconds / 60.).max(0.5);
        Some(if !s.of_play {
            "Never left the menus"
        } else if per_minute(s.over[2]) > 2. || s.p99_ms > 66.7 {
            "Rough"
        } else if per_minute(s.over[2]) > 0.5 || per_minute(s.over[1]) > 4. {
            "Hitchy"
        } else if s.over[2] > 0 || per_minute(s.over[1]) > 1. {
            "Mostly smooth"
        } else {
            "Smooth"
        })
    }
    /// The verdict in a sentence, for the head of the report.
    pub fn remark(&self) -> Option<&'static str> {
        Some(match self.verdict()? {
            "Smooth" => "Nothing held the picture up.",
            "Mostly smooth" => "A long frame here and there, nothing you would call a stutter.",
            "Hitchy" => "Stutters you will have felt. The list below says where.",
            "Rough" => "A hard run: long frames all the way through.",
            _ => "No play to judge: the run stayed in menus and loads.",
        })
    }
}

/// The log's side of a report, before the capture is joined.
#[derive(Default, Debug)]
struct Log {
    header: Header,
    started: Option<f64>,
    last: Option<f64>,
    windows: Vec<Window>,
    /// The "times between presents" line waiting for its "fps" line.
    pending: Option<(u32, f32, f32, f32)>,
    events: Vec<(f32, f32, String)>,
    card_mb: Option<(u32, u32)>,
    free_ram_mb: Option<u32>,
    warnings: u32,
    errors: u32,
    first_error: Option<String>,
    ended: Option<String>,
    /// The last pipeline a hard wait named: two threads waiting for one give two lines.
    last_pso: String,
}

/// Seconds since 1970 of a line that starts `2026-12-13T12:08:03.158662Z`.
fn stamp(line: &str) -> Option<f64> {
    let b = line.as_bytes();
    if b.len() < 20 || b[4] != b'-' || b[7] != b'-' || b[10] != b'T' || b[13] != b':' {
        return None;
    }
    let n = |r: std::ops::Range<usize>| line.get(r)?.parse::<u32>().ok();
    let day = chrono::NaiveDate::from_ymd_opt(n(0..4)? as i32, n(5..7)?, n(8..10)?)?;
    let days = day.signed_duration_since(chrono::NaiveDate::from_ymd_opt(1970, 1, 1)?);
    let end = line[17..]
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .map_or(line.len(), |i| 17 + i);
    let seconds: f64 = line.get(17..end)?.parse().ok()?;
    Some(days.num_seconds() as f64 + (n(11..13)? * 3600 + n(14..16)? * 60) as f64 + seconds)
}
/// The number that follows `key` in `text`.
fn number(text: &str, key: &str) -> Option<f32> {
    let rest = &text[text.find(key)? + key.len()..];
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(rest.len());
    rest[..end].trim_end_matches('.').parse().ok()
}
/// The value of `key=value` or `key="value"` in a log line's fields.
fn field<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let rest = &text[text.find(key)? + key.len()..];
    if let Some(quoted) = rest.strip_prefix('"') {
        return quoted.split('"').next();
    }
    rest.split(' ').next()
}
fn file_name(path: &str) -> &str {
    path.rsplit(['\\', '/']).next().unwrap_or(path)
}

impl Log {
    fn line(&mut self, raw: &str) {
        // The engine colours its lines when it thinks it writes to a console.
        let clean;
        let line = if raw.contains('\u{1b}') {
            clean = strip_colour(raw);
            clean.as_str()
        } else {
            raw
        };
        let line = line.trim_end();
        let Some(at) = stamp(line) else {
            self.head(line);
            return;
        };
        let start = *self.started.get_or_insert(at);
        self.last = Some(at);
        let at = (at - start) as f32;
        let Some(rest) = line.get(27..).map(str::trim_start) else {
            return;
        };
        let Some((level, rest)) = rest.split_once(' ') else {
            return;
        };
        let Some((target, text)) = rest.split_once(": ") else {
            return;
        };
        match level {
            "WARN" => self.warnings += 1,
            "ERROR" => {
                self.errors += 1;
                if self.first_error.is_none() {
                    self.first_error = Some(short(text, 160));
                }
            }
            _ => {}
        }
        match target {
            "larp_gpu::host" => self.host(at, text),
            "larp_gpu::stallwatch" => self.stall_watch(at, text),
            "larp_gpu::pipeline::make" => {
                if text.starts_with("pipeline: a draw or dispatch waited for its pipeline in play")
                {
                    if let Some(ms) = number(text, " ms=") {
                        self.events
                            .push((at, ms, "waited for a pipeline that was not made yet".into()));
                    }
                }
            }
            "larp_gpu::cpuhelp::stream" => {
                if text.starts_with("stream help: a boosted making took") {
                    if let Some(ms) = number(text, " ms=") {
                        self.events.push((at, ms, "streaming: one making took long".into()));
                    }
                }
            }
            "larp_hle::modules::lifecycle" => {
                if let Some(how) = text.strip_prefix("title: ending") {
                    self.ended = Some(how.trim().trim_matches(['(', ')']).to_owned());
                }
            }
            _ => {}
        }
    }
    fn host(&mut self, at: f32, text: &str) {
        if text.starts_with("times between presents over ") {
            if let (Some(n), Some(median), Some(p99), Some(longest)) = (
                number(text, "over "),
                number(text, "median "),
                number(text, "99th "),
                number(text, "longest "),
            ) {
                self.pending = Some((n as u32, median, p99, longest));
            }
        } else if let Some(i) = text.find(" ms/frame") {
            // "40.2 fps, 24.9 ms/frame (…), 9347 draws/frame; …"
            let mean = text[..i].rsplit(' ').next().and_then(|v| v.parse().ok());
            let draws = text.find(" draws/frame").and_then(|j| {
                text[..j].rsplit(' ').next().and_then(|v| v.parse().ok())
            });
            if let (Some(mean_ms), Some(draws), Some((frames, median_ms, p99_ms, longest_ms))) =
                (mean, draws, self.pending.take())
            {
                self.windows.push(Window {
                    end: at,
                    frames,
                    mean_ms,
                    median_ms,
                    p99_ms,
                    longest_ms,
                    draws,
                });
            }
        } else if text.starts_with("card memory, the system's count") {
            if let (Some(used), Some(budget)) =
                (number(text, "own in use "), number(text, "budget of "))
            {
                if self.card_mb.is_none_or(|(most, _)| used as u32 > most) {
                    self.card_mb = Some((used as u32, budget as u32));
                }
            }
        }
    }
    fn stall_watch(&mut self, at: f32, text: &str) {
        let Some(text) = text.strip_prefix("stall-watch: ") else {
            return;
        };
        if text.starts_with("memory pressure") {
            if let Some(free) = number(text, "available_mb=") {
                if self.free_ram_mb.is_none_or(|least| (free as u32) < least) {
                    self.free_ram_mb = Some(free as u32);
                }
            }
        } else if text.starts_with("a hard pipeline wait over") {
            let pso = field(text, "pso=").unwrap_or("");
            if pso != self.last_pso {
                self.last_pso = pso.to_owned();
                if let Some(ms) = number(text, " ms=") {
                    let kind = field(text, "kind=").unwrap_or("a");
                    let driver = number(text, "driver_ms=").unwrap_or(0.);
                    let whose = if driver >= ms * 0.5 {
                        ", most of it in the graphics driver"
                    } else {
                        ""
                    };
                    self.events
                        .push((at, ms, format!("waited for a {kind} pipeline{whose}")));
                }
            }
        } else if text.starts_with("a lock held over") {
            if let Some(ms) = number(text, "hold_ms=") {
                let lock = field(text, "lock=").unwrap_or("?");
                self.events
                    .push((at, ms, format!("a lock was held long ({lock})")));
            }
        } else if text.starts_with("present stalled") {
            if let Some(ms) = number(text, "gap_ms=") {
                let dump = field(text, "file=").map(file_name).unwrap_or("");
                self.events
                    .push((at, ms, format!("no frame at all; stacks in {dump}")));
            }
        }
    }
    /// The lines the engine prints before its timed ones, and the launcher's own.
    fn head(&mut self, line: &str) {
        if let Some(name) = line.strip_prefix("VIr native launch profile: ") {
            self.header.profile = name.to_owned();
            return;
        }
        let Some((key, value)) = line.split_once(' ') else {
            return;
        };
        let value = value.trim_start();
        match key {
            "VIr" | "Larp" => {
                if let Some(build) = value.strip_prefix("build ") {
                    let version = build.split(' ').next().unwrap_or("").trim_end_matches(',');
                    self.header.build = match build.split("commit ").nth(1) {
                        Some(commit) => format!("{version} · {}", commit.trim()),
                        None => version.to_owned(),
                    };
                }
            }
            "launch" => {
                self.header.switches = value
                    .split(' ')
                    .filter(|word| word.starts_with("LARP_") && word.contains('='))
                    .count() as u32;
            }
            "console" => self.header.console = value.to_owned(),
            "gpu" => {
                self.header.gpu = value.split(" (vendor").next().unwrap_or(value).to_owned();
            }
            "resolution" => {
                if let Some(size) = value.strip_prefix("the title's output size this run: ") {
                    self.header.resolution = size.split(' ').next().unwrap_or("").to_owned();
                }
            }
            "settings" => {
                if let Some(list) = value.split(" options set: ").nth(1) {
                    self.header.settings = list.split(", ").map(str::to_owned).collect();
                }
            }
            _ => {}
        }
    }
}

fn strip_colour(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            // "ESC [ … m"
            for c in chars.by_ref() {
                if c.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}
fn short(text: &str, most: usize) -> String {
    if text.chars().count() <= most {
        return text.to_owned();
    }
    let cut: String = text.chars().take(most).collect();
    format!("{cut}…")
}

fn read_log(log: &mut Log, from: impl BufRead) -> Result<()> {
    let mut from = from;
    let mut bytes = Vec::with_capacity(1024);
    loop {
        bytes.clear();
        if from.read_until(b'\n', &mut bytes)? == 0 {
            return Ok(());
        }
        // A log is cut anywhere when the game dies: a line that is not text is skipped.
        if let Ok(line) = std::str::from_utf8(&bytes) {
            log.line(line);
        }
    }
}

/// A capture's frames: when each was shown (ms on PresentMon's clock) and how long after the one
/// before. A row that does not parse (the last one of a capture that was cut off) is left out.
fn read_capture(from: impl BufRead) -> Result<Vec<(f64, f32)>> {
    let mut lines = from.lines();
    let head = lines.next().context("The capture is empty")??;
    let head = head.trim_start_matches('\u{feff}');
    let column = |names: &[&str]| {
        head.split(',')
            .position(|c| names.iter().any(|n| c.trim().eq_ignore_ascii_case(n)))
    };
    let time_ms = column(&["TimeInMs", "CPUStartTimeInMs"]);
    let time_s = column(&["TimeInSeconds", "CPUStartTime"]);
    let between = column(&["MsBetweenPresents", "FrameTime"])
        .context("The capture has no column of times between frames")?;
    let (time, scale) = match (time_ms, time_s) {
        (Some(i), _) => (i, 1.),
        (None, Some(i)) => (i, 1000.),
        (None, None) => anyhow::bail!("The capture has no time column"),
    };
    let columns = head.split(',').count();
    let mut frames = Vec::new();
    for line in lines {
        let Ok(line) = line else {
            break;
        };
        let mut at = None;
        let mut ms = None;
        let mut count = 0;
        for (i, cell) in line.split(',').enumerate() {
            count += 1;
            if i == time {
                at = cell.parse::<f64>().ok();
            } else if i == between {
                ms = cell.parse::<f32>().ok();
            }
        }
        if let (Some(at), Some(ms), true) = (at, ms, count == columns) {
            frames.push((at * scale, ms));
        }
    }
    Ok(frames)
}

/// How many ms to add to a capture's times to get the log's (ms from its first timed line), and
/// whether that is known. Each 5 s line of the log says how many frames its window had: the shift
/// is the one at which the capture's frames fall into the windows in those numbers. (On two
/// real runs of 35 000 and 154 000 frames the best shift left 17 and 15 frames out of place.)
/// When no shift fits, with frame generation for one, the capture's last frame is put at the
/// log's end.
fn clock_shift(windows: &[Window], frames: &[(f64, f32)], log_seconds: f32) -> (f64, bool) {
    let (Some(first), Some(last)) = (frames.first(), frames.last()) else {
        return (0., false);
    };
    let at_ends = log_seconds as f64 * 1000. - last.0;
    let counted: u64 = windows.iter().map(|w| w.frames as u64).sum();
    // No frame is from before the log begins, none from long after it ends.
    let (low, high) = (-first.0 - 500., at_ends + 2000.);
    if counted == 0 || high <= low {
        return (at_ends, false);
    }
    let misplaced = |shift: f64| -> u64 {
        let mut from = 0;
        let mut total = 0;
        for w in windows {
            let to = frames.partition_point(|f| f.0 + shift <= w.end as f64 * 1000.);
            total += (to.saturating_sub(from) as i64 - w.frames as i64).unsigned_abs();
            from = to.max(from);
        }
        total
    };
    let best = |low: f64, high: f64, step: f64| {
        let steps = ((high - low) / step) as u64;
        (0..=steps)
            .map(|i| low + i as f64 * step)
            .map(|shift| (misplaced(shift), shift))
            .min_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)))
            .unwrap_or((u64::MAX, low))
    };
    let step = ((high - low) / 20_000.).max(50.);
    let (_, coarse) = best(low, high, step);
    let (wrong, shift) = best(coarse - step, coarse + step, 5.);
    if wrong * 50 <= counted {
        (shift, true)
    } else {
        (at_ends, false)
    }
}

fn median(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.;
    }
    let mid = values.len() / 2;
    *values.select_nth_unstable_by(mid, f32::total_cmp).1
}

/// The numbers of the frames given (ms each), counted one by one.
fn exact_stats(frames: &mut [f32], of_play: bool) -> Option<Stats> {
    if frames.is_empty() {
        return None;
    }
    let total: f64 = frames.iter().map(|&ms| ms as f64).sum();
    let over = |limit: f32| frames.iter().filter(|&&ms| ms > limit).count() as u32;
    let over = [over(33.34), over(50.), over(100.)];
    frames.sort_unstable_by(f32::total_cmp);
    let n = frames.len();
    let slowest = &frames[n - (n / 100).max(1)..];
    let slow_mean = slowest.iter().map(|&ms| ms as f64).sum::<f64>() / slowest.len() as f64;
    Some(Stats {
        exact: true,
        of_play,
        frames: n as u64,
        seconds: (total / 1000.) as f32,
        average_fps: (n as f64 * 1000. / total) as f32,
        median_ms: frames[n / 2],
        p99_ms: frames[(n * 99 / 100).min(n - 1)],
        low_1_fps: Some((1000. / slow_mean) as f32),
        longest_ms: frames[n - 1],
        over,
    })
}
/// The numbers as the 5 s windows allow them.
fn window_stats(windows: &[&Window], of_play: bool) -> Option<Stats> {
    let frames: u64 = windows.iter().map(|w| w.frames as u64).sum();
    if frames == 0 {
        return None;
    }
    let total_ms: f64 = windows
        .iter()
        .map(|w| w.frames as f64 * w.mean_ms as f64)
        .sum();
    // The median of the windows' medians, each window weighing as many frames as it had.
    let mut by_median: Vec<_> = windows.iter().map(|w| (w.median_ms, w.frames as u64)).collect();
    by_median.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut seen = 0;
    let median_ms = by_median
        .iter()
        .find(|(_, n)| {
            seen += n;
            seen * 2 >= frames
        })
        .map_or(0., |w| w.0);
    let mut p99: Vec<f32> = windows.iter().map(|w| w.p99_ms).collect();
    let over = |limit: f32| windows.iter().filter(|w| w.longest_ms > limit).count() as u32;
    Some(Stats {
        exact: false,
        of_play,
        frames,
        seconds: (total_ms / 1000.) as f32,
        average_fps: (frames as f64 * 1000. / total_ms.max(1.)) as f32,
        median_ms,
        p99_ms: median(&mut p99),
        low_1_fps: None,
        longest_ms: windows.iter().map(|w| w.longest_ms).fold(0., f32::max),
        over: [over(33.34), over(50.), over(100.)],
    })
}

/// Events close together are one hitch: its length the longest of them, its cause that one's.
fn join_events(mut events: Vec<(f32, f32, String)>) -> Vec<(f32, f32, String)> {
    events.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut joined: Vec<(f32, f32, String, u32)> = Vec::new();
    for (at, ms, cause) in events {
        match joined.last_mut() {
            Some(last) if at - last.0 <= 1.5 => {
                last.3 += 1;
                if ms > last.1 {
                    (last.1, last.2) = (ms, cause);
                }
            }
            _ => joined.push((at, ms, cause, 1)),
        }
    }
    joined
        .into_iter()
        .map(|(at, ms, cause, n)| match n {
            1 => (at, ms, cause),
            n => (at, ms, format!("{cause} (and {} more then)", n - 1)),
        })
        .collect()
}

fn build(log: Log, frames: Option<Vec<(f64, f32)>>, running: bool) -> Report {
    let seconds = match (log.started, log.last) {
        (Some(a), Some(b)) => (b - a) as f32,
        _ => 0.,
    };
    let windows = &log.windows;
    let first_world = windows.iter().position(Window::world);
    // The spans of time that count as play: the world's windows past the load-in.
    let play: Vec<(f32, f32)> = match first_world {
        Some(first) => (first + LOAD_IN_WINDOWS..windows.len())
            .filter(|&i| windows[i].world())
            .map(|i| (windows[i - 1].end, windows[i].end))
            .collect(),
        None => Vec::new(),
    };
    let in_play = |at: f32| play.iter().any(|&(from, to)| at > from && at <= to);
    let events = join_events(log.events);
    let mut hitches: Vec<Hitch> = Vec::new();
    let mut points = Vec::new();
    let mut point_seconds = 5.;
    let mut stats;
    let mut clocks_matched = false;
    let captured = frames.as_ref().map(|f| f.len() as u64);
    match frames.filter(|f| !f.is_empty()) {
        Some(frames) => {
            let (shift, matched) = clock_shift(windows, &frames, seconds);
            clocks_matched = matched;
            let at = |f: &(f64, f32)| ((f.0 + shift) / 1000.) as f32;
            let first = at(&frames[0]);
            let span = (at(&frames[frames.len() - 1]) - first).max(1.);
            point_seconds = (span / POINTS as f32).max(0.5);
            let mut bucket: Vec<f32> = Vec::new();
            let mut index = 0usize;
            let flush = |bucket: &mut Vec<f32>, index: usize, points: &mut Vec<Point>| {
                if !bucket.is_empty() {
                    let longest = bucket.iter().copied().fold(0., f32::max);
                    points.push(Point {
                        at: first + (index as f32 + 0.5) * point_seconds,
                        typical: median(bucket),
                        longest,
                    });
                    bucket.clear();
                }
            };
            let mut played: Vec<f32> = Vec::new();
            for f in &frames {
                let t = at(f);
                let i = ((t - first) / point_seconds) as usize;
                if i != index {
                    flush(&mut bucket, index, &mut points);
                    index = i;
                }
                bucket.push(f.1);
                if in_play(t) {
                    played.push(f.1);
                }
                if f.1 >= HITCH_MS {
                    // The frame ends at `t`: what held it up is logged within it or just after.
                    let from = t - f.1 / 1000. - 1.;
                    let cause = events
                        .iter()
                        .filter(|e| e.0 >= from && e.0 <= t + 1.5)
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .map_or(String::new(), |e| e.2.clone());
                    hitches.push(Hitch {
                        at: t - f.1 / 1000.,
                        ms: f.1,
                        cause,
                        in_play: in_play(t),
                    });
                }
            }
            flush(&mut bucket, index, &mut points);
            stats = exact_stats(&mut played, true);
            if stats.is_none() {
                let mut all: Vec<f32> = frames.iter().map(|f| f.1).collect();
                stats = exact_stats(&mut all, false);
            }
        }
        None => {
            let mut before = 0.;
            for w in windows {
                points.push(Point {
                    at: (before + w.end) / 2.,
                    typical: w.median_ms,
                    longest: w.longest_ms,
                });
                // A window with a long frame that nothing in the log explains is in the list
                // too, at the window's time: more is not known without a capture.
                let named = events.iter().any(|e| e.0 > before - 1. && e.0 <= w.end + 1.);
                if w.longest_ms >= HITCH_MS && !named {
                    hitches.push(Hitch {
                        at: before,
                        ms: w.longest_ms,
                        cause: String::new(),
                        in_play: in_play(w.end),
                    });
                }
                before = w.end;
            }
            for (at, ms, cause) in &events {
                hitches.push(Hitch {
                    at: *at,
                    ms: *ms,
                    cause: cause.clone(),
                    in_play: in_play(*at),
                });
            }
            let played: Vec<&Window> = windows.iter().filter(|w| in_play(w.end)).collect();
            stats = window_stats(&played, true);
            if stats.is_none() {
                stats = window_stats(&windows.iter().collect::<Vec<_>>(), false);
            }
        }
    }
    // What happened in play first, the longest first; a load's long frames are no news.
    hitches.sort_by(|a, b| b.in_play.cmp(&a.in_play).then(b.ms.total_cmp(&a.ms)));
    let keep = 40;
    let hitches_more = hitches.len().saturating_sub(keep) as u32;
    hitches.truncate(keep);
    let mut draws: Vec<f32> = windows
        .iter()
        .filter(|w| w.world())
        .map(|w| w.draws as f32)
        .collect();
    Report {
        version: VERSION,
        header: log.header,
        started: log.started,
        seconds,
        end: match log.ended {
            Some(how) => End::Closed(how),
            None if running => End::Running,
            None => End::Stopped,
        },
        captured,
        clocks_matched,
        points,
        point_seconds,
        stats,
        hitches,
        hitches_more,
        first_frames: windows
            .iter()
            .position(|w| w.frames > 0)
            .map(|i| if i == 0 { 0. } else { windows[i - 1].end }),
        world: first_world.map(|i| if i == 0 { 0. } else { windows[i - 1].end }),
        draws: (!draws.is_empty()).then(|| median(&mut draws) as u32),
        draws_most: windows.iter().map(|w| w.draws).max().filter(|most| *most > 0),
        draws_over_time: windows
            .iter()
            .scan(0., |before, w| {
                let at = (*before + w.end) / 2.;
                *before = w.end;
                Some((at, w.draws))
            })
            .collect(),
        card_mb: log.card_mb,
        free_ram_mb: log.free_ram_mb,
        warnings: log.warnings,
        errors: log.errors,
        first_error: log.first_error,
    }
}

/// The capture that belongs to a log: `<name>.presentmon.csv` beside `<name>.log`.
pub fn capture_of(log: &Path) -> PathBuf {
    log.with_extension("presentmon.csv")
}
/// What the engine wrote to its second stream when a script kept the two apart: `<log>.err`.
fn second_stream(log: &Path) -> PathBuf {
    let mut name = log.as_os_str().to_owned();
    name.push(".err");
    PathBuf::from(name)
}

fn state(path: &Path) -> (u64, u128) {
    path.metadata()
        .map(|m| {
            let modified = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_millis());
            (m.len(), modified)
        })
        .unwrap_or((0, 0))
}
/// Where the report of these files, as they are now, is kept: under the launcher's own folder
/// (`%LOCALAPPDATA%\VIr\reports`), named by what was read.
fn cache_file(log: &Path) -> Option<PathBuf> {
    let mut key = blake3::Hasher::new();
    key.update(&VERSION.to_le_bytes());
    for path in [log.to_owned(), second_stream(log), capture_of(log)] {
        let (bytes, modified) = state(&path);
        key.update(path.to_string_lossy().as_bytes());
        key.update(&bytes.to_le_bytes());
        key.update(&modified.to_le_bytes());
    }
    let name = format!("{}.json", &key.finalize().to_hex()[..32]);
    Some(
        PathBuf::from(std::env::var_os("LOCALAPPDATA")?)
            .join("VIr")
            .join("reports")
            .join(name),
    )
}

/// Reads a run. `running`: the game that writes the log has not ended, so nothing is kept.
pub fn load(log: &Path, running: bool) -> Result<Report> {
    let cache = if running { None } else { cache_file(log) };
    if let Some(kept) = cache.as_ref().and_then(|p| std::fs::read(p).ok()) {
        if let Ok(report) = serde_json::from_slice::<Report>(&kept) {
            if report.version == VERSION {
                return Ok(report);
            }
        }
    }
    let mut data = Log::default();
    let file = File::open(log).with_context(|| format!("Could not open {}", log.display()))?;
    read_log(&mut data, BufReader::with_capacity(1 << 20, file))?;
    if let Ok(file) = File::open(second_stream(log)) {
        read_log(&mut data, BufReader::with_capacity(1 << 20, file))?;
    }
    // A capture that cannot be read does not take the log's report with it.
    let frames = File::open(capture_of(log))
        .ok()
        .and_then(|file| read_capture(BufReader::with_capacity(1 << 20, file)).ok());
    let report = build(data, frames, running);
    if let Some(path) = cache {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
            prune(dir);
        }
        if let Ok(bytes) = serde_json::to_vec(&report) {
            let _ = std::fs::write(path, bytes);
        }
    }
    Ok(report)
}
/// Keeps the folder of kept reports small: the oldest go once there are over 300.
fn prune(dir: &Path) {
    let mut kept: Vec<_> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    if kept.len() > 300 {
        kept.sort();
        for (_, path) in &kept[..kept.len() - 300] {
            let _ = std::fs::remove_file(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Lines of real runs of 13 December (int3 and int1 builds), cut to the fields read here;
    // folders are replaced by C:\VIr.
    const HEAD: &str = "VIr            build 0.1.0-dev.1 (release line not named by the build), commit e5054003c51f
exe            vir.exe 29576704 bytes, SHA-256 468a562274269a4544411df7515530b4ace55b8daad59ca5c6eb6d37acd0b23f
launch         no --console (the settings menu's choice, else Series X) --execute 1 arguments for the title; LARP_ARENA_KEEP=64 LARP_ASYNC_COMPUTE=1 LARP_CACHE_DIR=<path>
console        Xbox Series X
settings       C:\\VIr\\data\\7952987A\\settings.ini: 3 of 115 options set: resolution=3440x1440, upscaler=dlss, upscaler_mode=quality
resolution     the title's output size this run: 3440x1440 from C:\\VIr\\data\\7952987A\\settings.ini
gpu            NVIDIA GeForce RTX 5080 (vendor 0x10de, device 0x2c02), driver 32.0.16.2147 (NVIDIA 621.47), 15977 MB of its own memory
2026-12-13T14:05:33.158662Z  INFO larp_core::logging: log: lines go to a buffer of 64 MB
";
    const MENU: &str = "2026-12-13T14:05:33.912000Z  WARN larp_gpu::stallwatch: stall-watch: a hard pipeline wait over 50 ms ms=299 pso=1b1a66a9f74087d3e80be848d64cb94e kind=\"graphics\" thread=31396 thread_name=larp-list-5 made_by_this_thread=true translate_ms=2.4 driver_ms=296.7 create=\"blob hit\" frame=3
2026-12-13T14:05:33.912100Z  WARN larp_gpu::stallwatch: stall-watch: a hard pipeline wait over 50 ms ms=299 pso=1b1a66a9f74087d3e80be848d64cb94e kind=\"graphics\" thread=14916 thread_name=larp-list-0 made_by_this_thread=false translate_ms=2.4 driver_ms=296.7 create=\"blob hit\" frame=3
2026-12-13T14:05:34.414000Z  WARN larp_gpu::stallwatch: stall-watch: a lock held over 500 ms lock=\"pager state\" holder_thread=31880 holder_name= priority=10 base_priority=2 hold_ms=998
2026-12-13T14:05:38.336000Z  INFO larp_gpu::host: times between presents over 2730 frames: shortest 0.5 ms, median 1.3, 95th percentile 2.6, 99th 4.9, longest 600.5; change from one to the next: median 0.3 ms, 95th percentile 1.7, largest 593.4
2026-12-13T14:05:38.336100Z  INFO larp_gpu::host: 545.6 fps, 1.8 ms/frame (0.1 ms preparing: copies 0.0 ms 0.0 MB; 0.0 ms on the GPU; 0.0 ms copying back 0.0 MB), 2 draws/frame; dropped per frame: 0 without a host pipeline (99180 being made), 0 indirect executions; the card about 3% busy
2026-12-13T14:05:38.445000Z  INFO larp_gpu::stallwatch: stall-watch: hard pipeline waits, last 5 s waits=4 total_ms=615.3 longest_ms=299.7
2026-12-13T14:05:43.340000Z  INFO larp_gpu::host: times between presents over 2529 frames: shortest 0.6 ms, median 1.6, 95th percentile 2.6, 99th 2.9, longest 864.6; change from one to the next: median 0.4 ms, 95th percentile 1.5, largest 863.8
2026-12-13T14:05:43.340100Z  INFO larp_gpu::host: 505.5 fps, 2.0 ms/frame (0.1 ms preparing: copies 0.0 ms 0.0 MB; 0.0 ms on the GPU; 0.0 ms copying back 0.0 MB), 6 draws/frame; dropped per frame: 0 without a host pipeline (94511 being made), 0 indirect executions; the card about 3% busy
";
    const WORLD: &str = "2026-12-13T14:05:48.493000Z  INFO larp_gpu::host: times between presents over 263 frames: shortest 0.6 ms, median 18.7, 95th percentile 21.9, 99th 43.7, longest 144.5; change from one to the next: median 1.6 ms, 95th percentile 11.8, largest 143.9
2026-12-13T14:05:48.493100Z  INFO larp_gpu::host: 52.0 fps, 19.2 ms/frame (5.2 ms preparing: copies 0.0 ms 0.2 MB; 0.4 ms on the GPU; 0.1 ms copying back 0.0 MB), 6663 draws/frame; dropped per frame: 0 without a host pipeline (0 being made), 0 indirect executions; the card about 96% busy
2026-12-13T14:05:53.575000Z  INFO larp_gpu::host: times between presents over 222 frames: shortest 10.2 ms, median 22.3, 95th percentile 25.8, 99th 29.1, longest 70.4; change from one to the next: median 2.1 ms, 95th percentile 7.0, largest 60.2
2026-12-13T14:05:53.575100Z  INFO larp_gpu::host: 44.0 fps, 22.7 ms/frame (7.4 ms preparing: copies 0.0 ms 0.3 MB; 0.4 ms on the GPU; 0.0 ms copying back 0.0 MB), 10197 draws/frame; dropped per frame: 0 without a host pipeline (0 being made), 0 indirect executions; the card about 97% busy
2026-12-13T14:05:58.629000Z  INFO larp_gpu::host: times between presents over 212 frames: shortest 17.4 ms, median 23.7, 95th percentile 27.2, 99th 31.6, longest 47.5; change from one to the next: median 2.0 ms, 95th percentile 7.6, largest 28.5
2026-12-13T14:05:58.629100Z  INFO larp_gpu::host: 42.0 fps, 23.8 ms/frame (7.7 ms preparing: copies 0.1 ms 0.3 MB; 0.1 ms on the GPU; 0.1 ms copying back 0.0 MB), 9347 draws/frame; dropped per frame: 0 without a host pipeline (0 being made), 0 indirect executions; the card about 97% busy
2026-12-13T14:05:59.100000Z  INFO larp_gpu::host: card memory, the system's count: the card's own in use 10727 MB of a budget of 15209 MB, the PC's shared with the card in use 875 MB of 15058 MB
2026-12-13T14:05:59.200000Z  INFO larp_gpu::stallwatch: stall-watch: memory pressure, last second hard_faults_s=0 faults_s=68097 hard_reads_s=15561 working_set_mb=16108 private_mb=27435 available_mb=1291 commit_gb=48.8 commit_limit_gb=94.9
2026-12-13T14:06:01.450427Z  INFO larp_gpu::pipeline::make: pipeline: a draw or dispatch waited for its pipeline in play ms=2444 made_by_this_thread=false compute=false lasting=false nth=1 frame=33349 pso=f570e016ecb26cdc97ce11b3e0e4e7cd
2026-12-13T14:06:01.541514Z  WARN larp_gpu::stallwatch: stall-watch: present stalled; every thread's stack dumped to this file file=C:\\VIr\\logs\\stall-1797169803.txt gap_ms=1029
2026-12-13T14:06:03.700000Z  INFO larp_gpu::host: times between presents over 150 frames: shortest 17.0 ms, median 24.0, 95th percentile 30.2, 99th 60.1, longest 2450.3; change from one to the next: median 2.0 ms, 95th percentile 7.6, largest 2430.5
2026-12-13T14:06:03.700100Z  INFO larp_gpu::host: 29.6 fps, 33.8 ms/frame (7.7 ms preparing: copies 0.1 ms 0.3 MB; 0.1 ms on the GPU; 0.1 ms copying back 0.0 MB), 9400 draws/frame; dropped per frame: 0 without a host pipeline (0 being made), 0 indirect executions; the card about 90% busy
";
    const CLOSE: &str =
        "2026-12-13T14:06:04.499371Z  INFO larp_hle::modules::lifecycle: title: ending (suspended)\n";
    const CRASH: &str = "2026-12-13T14:06:04.100000Z ERROR larp_gpu::host: landing at the removal: 64 flights, oldest first (the order they land in): submissions [203015, 203016]
2026-12-13T14:06:04.100100Z ERROR larp_gpu::host: landing at the removal, submission 203015 (compute queue, fence 9369), list 0 (1 of 2 as they run): pipe";

    fn parsed(text: &str) -> Log {
        let mut log = Log::default();
        read_log(&mut log, text.as_bytes()).unwrap();
        log
    }

    #[test]
    fn reads_the_head_and_the_five_second_lines() {
        let log = parsed(&[HEAD, MENU, WORLD, CLOSE].concat());
        assert_eq!(log.header.build, "0.1.0-dev.1 · e5054003c51f");
        assert_eq!(log.header.console, "Xbox Series X");
        assert_eq!(log.header.gpu, "NVIDIA GeForce RTX 5080");
        assert_eq!(log.header.resolution, "3440x1440");
        assert_eq!(log.header.switches, 3);
        assert_eq!(log.header.settings.len(), 3);
        assert_eq!(log.windows.len(), 6);
        assert_eq!(
            log.windows[2],
            Window {
                end: log.windows[2].end,
                frames: 263,
                mean_ms: 19.2,
                median_ms: 18.7,
                p99_ms: 43.7,
                longest_ms: 144.5,
                draws: 6663,
            }
        );
        assert!((log.windows[0].end - 5.177).abs() < 0.01, "{}", log.windows[0].end);
        assert_eq!(log.card_mb, Some((10727, 15209)));
        assert_eq!(log.free_ram_mb, Some(1291));
        assert_eq!(log.warnings, 4);
        assert_eq!(log.ended.as_deref(), Some("suspended"));
        // Two threads waiting for one pipeline are one event.
        let causes: Vec<_> = log.events.iter().map(|e| (e.1, e.2.as_str())).collect();
        assert_eq!(
            causes,
            [
                (299., "waited for a graphics pipeline, most of it in the graphics driver"),
                (998., "a lock was held long (pager state)"),
                (2444., "waited for a pipeline that was not made yet"),
                (1029., "no frame at all; stacks in stall-1797169803.txt"),
            ]
        );
    }

    #[test]
    fn a_report_from_the_log_alone() {
        let report = build(parsed(&[HEAD, MENU, WORLD, CLOSE].concat()), None, false);
        assert_eq!(report.end, End::Closed("suspended".into()));
        assert_eq!(report.captured, None);
        assert_eq!(report.points.len(), 6);
        assert_eq!(report.point_seconds, 5.);
        assert!((report.first_frames.unwrap() - 0.).abs() < 0.01);
        assert!((report.world.unwrap() - 10.18).abs() < 0.01, "{:?}", report.world);
        assert_eq!(report.draws, Some(9400));
        assert_eq!(report.draws_most, Some(10197));
        let draws: Vec<u32> = report.draws_over_time.iter().map(|d| d.1).collect();
        assert_eq!(draws, [2, 6, 6663, 10197, 9347, 9400]);
        assert!((report.draws_over_time[1].0 - 7.68).abs() < 0.01);
        // Play is the world past its first two windows: the last two here.
        let stats = report.stats.as_ref().unwrap();
        assert!(!stats.exact && stats.of_play);
        assert_eq!(stats.frames, 362);
        assert_eq!(stats.longest_ms, 2450.3);
        assert_eq!(stats.median_ms, 23.7);
        assert_eq!(stats.over, [2, 1, 1]);
        assert!((stats.average_fps - 35.8).abs() < 0.1, "{}", stats.average_fps);
        // In play first: the pipeline wait and the stall it caused are one hitch.
        let first = &report.hitches[0];
        assert!(first.in_play);
        assert_eq!(first.ms, 2444.);
        assert_eq!(
            first.cause,
            "waited for a pipeline that was not made yet (and 1 more then)"
        );
        // The load's waits follow, and the first world window's long frame nothing explains.
        assert!(report.hitches[1..].iter().all(|h| !h.in_play));
        assert!(report.hitches.iter().any(|h| h.ms == 144.5 && h.cause.is_empty()));
        assert_eq!(report.verdict(), Some("Hitchy"));
    }

    #[test]
    fn a_run_without_gameplay() {
        let report = build(parsed(&[HEAD, MENU].concat()), None, false);
        assert_eq!(report.end, End::Stopped);
        assert_eq!(report.world, None);
        assert_eq!(report.draws, None);
        assert_eq!(report.draws_most, Some(6));
        let stats = report.stats.as_ref().unwrap();
        assert!(!stats.of_play);
        assert_eq!(stats.frames, 2730 + 2529);
        assert_eq!(report.verdict(), Some("Never left the menus"));
        // Only the head: no frames, no numbers, nothing drawn.
        let report = build(parsed(HEAD), None, false);
        assert!(report.stats.is_none() && report.points.is_empty());
        assert_eq!(report.verdict(), None);
        assert_eq!(report.seconds, 0.);
    }

    #[test]
    fn a_crash_and_a_run_still_going() {
        // The log stops in the middle of a line.
        let text = [HEAD, MENU, WORLD, CRASH].concat();
        let report = build(parsed(&text), None, false);
        assert_eq!(report.end, End::Stopped);
        assert_eq!(report.errors, 2);
        assert!(report.first_error.as_deref().unwrap().starts_with("landing at the removal: 64"));
        let report = build(parsed(&[HEAD, MENU, WORLD].concat()), None, true);
        assert_eq!(report.end, End::Running);
    }

    #[test]
    fn coloured_lines_read_the_same() {
        let coloured = "\u{1b}[2m2026-12-13T14:05:58.629000Z\u{1b}[0m \u{1b}[32m INFO\u{1b}[0m \u{1b}[2mlarp_gpu::host\u{1b}[0m\u{1b}[2m:\u{1b}[0m card memory, the system's count: the card's own in use 10727 MB of a budget of 15209 MB";
        assert_eq!(parsed(coloured).card_mb, Some((10727, 15209)));
    }

    // A real capture's head and first rows (PresentMon 2), then rows made to the log above.
    const CAPTURE_HEAD: &str = "\u{feff}Application,ProcessID,SwapChainAddress,PresentRuntime,SyncInterval,PresentFlags,AllowsTearing,PresentMode,TimeInMs,MsBetweenSimulationStart,MsBetweenPresents,MsBetweenDisplayChange,MsInPresentAPI\n";
    fn row(at: f64, ms: f32) -> String {
        format!("vir.exe,38476,0x1C2C26F78D0,DXGI,0,512,0,Composed: Flip,{at:.4},NA,{ms:.14},NA,1.24780000000000\n")
    }

    #[test]
    fn reads_a_capture_and_one_that_was_cut_off() {
        let mut text = CAPTURE_HEAD.to_owned();
        text.push_str("vir.exe,38476,0x1C2C26F78D0,DXGI,0,512,0,Composed: Flip,5186.0148,NA,211.71830000000000,NA,1.24780000000000\n");
        text.push_str("vir.exe,38476,0x1C2C26F78D0,DXGI,0,512,0,Composed: Flip,5418.4192,NA,232.40440000000001,NA,1.30680000000000\n");
        // The first frame of a capture has no frame before it.
        text.push_str("vir.exe,38476,0x1C2C26F78D0,DXGI,0,512,0,Composed: Flip,5420.0000,NA,NA,NA,1.3\n");
        // Cut off in the middle of a row, as a capture is when PresentMon is stopped hard.
        text.push_str("vir.exe,38476,0x1C2C26F78D0,DXGI,0,512,0,Composed: Flip,5650.1,NA,16.7");
        let frames = read_capture(text.as_bytes()).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0], (5186.0148, 211.7183));
        assert!(read_capture("".as_bytes()).is_err());
        assert!(read_capture("a,b,c\n1,2,3\n".as_bytes()).is_err());
        // Only the head: a capture of a game that never showed a frame.
        assert!(read_capture(CAPTURE_HEAD.as_bytes()).unwrap().is_empty());
    }

    #[test]
    fn a_capture_is_matched_to_the_log_by_the_frames_in_each_window() {
        // PresentMon started 3 s before the log's first line: a capture with each window's
        // frames, its longest among them, 3000 ms later on its own clock.
        let log = parsed(&[HEAD, MENU, WORLD, CLOSE].concat());
        let mut text = CAPTURE_HEAD.to_owned();
        let mut before = 177.;
        for w in &log.windows {
            let end = w.end as f64 * 1000.;
            let usual = (end - before - w.longest_ms as f64) / (w.frames - 1) as f64;
            let mut at = before;
            for i in 0..w.frames {
                let ms = if i == w.frames / 2 { w.longest_ms as f64 } else { usual };
                at += ms;
                text.push_str(&row(at + 3000., ms as f32));
            }
            before = end;
        }
        let read = read_capture(text.as_bytes()).unwrap();
        assert_eq!(read.len(), 2730 + 2529 + 263 + 222 + 212 + 150);
        let (shift, matched) = clock_shift(&log.windows, &read, 31.34);
        assert!(matched);
        assert!((shift + 3000.).abs() < 30., "{shift}");
        let report = build(log, Some(read), false);
        assert!(report.clocks_matched);
        assert_eq!(report.captured, Some(6106));
        let stats = report.stats.as_ref().unwrap();
        assert!(stats.exact && stats.of_play);
        assert_eq!(stats.longest_ms, 2450.3);
        assert_eq!(stats.over[2], 1);
        assert!(stats.low_1_fps.is_some());
        assert!((stats.median_ms - 23.7).abs() < 0.5, "{}", stats.median_ms);
        // The long frame carries the cause the log names at that time.
        let first = &report.hitches[0];
        assert_eq!(first.ms, 2450.3);
        assert!(first.in_play);
        assert!(first.cause.starts_with("waited for a pipeline that was not made yet"));
        assert!(report.points.len() > 20 && report.point_seconds == 0.5);
        // Frames that fit no window: the ends are lined up, and the report says so.
        let (shift, matched) = clock_shift(&log_windows_of(2), &[(100., 16.7), (116.7, 16.7)], 10.);
        assert!(!matched);
        assert_eq!(shift, 10_000. - 116.7);
    }
    fn log_windows_of(n: usize) -> Vec<Window> {
        parsed(&[HEAD, MENU].concat()).windows[..n].to_vec()
    }
}
