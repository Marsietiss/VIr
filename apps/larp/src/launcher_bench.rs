//! Native, unattended benchmark. No keyboard injection or window activation.
//! The existing engine logs identify active gameplay. A new engine can emit
//! exact present-return intervals for each complete five-second window.
use anyhow::{Context, Result, bail, ensure};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::Path,
    process::Child,
    time::{Duration, Instant},
};
const MIN_DRAWS: f64 = 1000.;
const SETTLE: Duration = Duration::from_secs(60);
const RECORD: Duration = Duration::from_secs(240);
const GIVE_UP: Duration = Duration::from_secs(15 * 60);

#[derive(Clone, Debug)]
struct Window {
    fps: f64,
    draws: f64,
    median: Option<f64>,
    p95: Option<f64>,
    p99: Option<f64>,
    longest: Option<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Report {
    pub windows: usize,
    pub median_fps: f64,
    pub min_fps: f64,
    pub median_draws: f64,
    pub median_ms: Option<f64>,
    pub p95: Option<f64>,
    pub p99: Option<f64>,
    pub longest: Option<f64>,
    pub frames: Option<usize>,
    pub over50: Option<usize>,
    pub exact_present_intervals: bool,
}
fn percentile(xs: &mut [f64], p: f64) -> Option<f64> {
    if xs.is_empty() {
        return None;
    }
    xs.sort_by(f64::total_cmp);
    Some(xs[((xs.len() - 1) as f64 * p).round() as usize])
}
fn median(xs: &mut [f64]) -> Option<f64> {
    if xs.is_empty() {
        return None;
    }
    xs.sort_by(f64::total_cmp);
    let n = xs.len();
    Some(if n % 2 == 0 {
        (xs[n / 2 - 1] + xs[n / 2]) / 2.
    } else {
        xs[n / 2]
    })
}
struct Parser {
    fps: Regex,
    present: Regex,
    pending: Option<[f64; 4]>,
}
impl Parser {
    fn new() -> Result<Self> {
        Ok(Self {
            fps: Regex::new(r"([0-9.]+) fps, [0-9.]+ ms/frame.*?([0-9.]+) draws/frame")?,
            present: Regex::new(
                r"times between presents over [0-9]+ frames: shortest [0-9.]+ ms, median ([0-9.]+), 95th percentile ([0-9.]+), 99th ([0-9.]+), longest ([0-9.]+)",
            )?,
            pending: None,
        })
    }
    fn line(&mut self, line: &str) -> Option<Window> {
        if let Some(c) = self.present.captures(line) {
            let vals: Option<Vec<f64>> = (1..=4).map(|i| c[i].parse().ok()).collect();
            self.pending = vals.and_then(|v| v.try_into().ok());
        }
        let c = self.fps.captures(line)?;
        let fps: f64 = c[1].parse().ok()?;
        let draws: f64 = c[2].parse().ok()?;
        let p = self.pending.take();
        if !fps.is_finite() || fps <= 0. || !draws.is_finite() {
            return None;
        }
        Some(Window {
            fps,
            draws,
            median: p.map(|v| v[0]),
            p95: p.map(|v| v[1]),
            p99: p.map(|v| v[2]),
            longest: p.map(|v| v[3]),
        })
    }
}
fn summarize(windows: &[Window], mut frames: Vec<f64>) -> Result<Report> {
    ensure!(!windows.is_empty(), "No gameplay windows were measured");
    let mut fps: Vec<_> = windows.iter().map(|w| w.fps).collect();
    let mut draws: Vec<_> = windows.iter().map(|w| w.draws).collect();
    let exact = !frames.is_empty();
    let max = |get: fn(&Window) -> Option<f64>| windows.iter().filter_map(get).reduce(f64::max);
    let median_ms = if exact {
        percentile(&mut frames, 0.5)
    } else {
        median(&mut windows.iter().filter_map(|w| w.median).collect::<Vec<_>>())
    };
    let p95 = if exact {
        percentile(&mut frames, 0.95)
    } else {
        max(|w| w.p95)
    };
    let p99 = if exact {
        percentile(&mut frames, 0.99)
    } else {
        max(|w| w.p99)
    };
    let longest = if exact {
        frames.last().copied()
    } else {
        max(|w| w.longest)
    };
    Ok(Report {
        windows: windows.len(),
        median_fps: median(&mut fps).unwrap_or(0.),
        min_fps: fps[0],
        median_draws: median(&mut draws).unwrap_or(0.),
        median_ms,
        p95,
        p99,
        longest,
        frames: exact.then_some(frames.len()),
        over50: exact.then(|| frames.iter().filter(|v| **v > 50.).count()),
        exact_present_intervals: exact,
    })
}
pub fn script(path: &Path) -> Result<()> {
    let mut text =
        String::from("# Start-menu input through the engine, never host keyboard focus.\n");
    for sec in (15..=900).step_by(15) {
        text.push_str(&format!("{sec}s press A 150\n"));
    }
    fs::write(path, text)?;
    Ok(())
}

/// Only kills the process that this benchmark started, including on an error.
struct OwnChild<'a>(&'a mut Child);
impl Drop for OwnChild<'_> {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub fn run(
    child: &mut Child,
    log: &Path,
    intervals: &Path,
    report: &Path,
    mut progress: impl FnMut(&str),
) -> Result<Report> {
    let guard = OwnChild(child);
    let start = Instant::now();
    let mut gameplay = None;
    let mut record_start = None;
    let mut consecutive = 0;
    let mut parser = Parser::new()?;
    let mut offset = 0;
    let mut pending = Vec::new();
    let mut windows = Vec::new();
    let mut interval_start = 0u64;
    let mut interval_end = 0u64;
    let mut last_time = start;
    let mut all_recorded_gameplay = true;
    progress("Waiting for gameplay");
    loop {
        if guard.0.try_wait()?.is_some() {
            bail!("Game exited before benchmark completed");
        }
        let mut f = File::open(log)?;
        f.seek(SeekFrom::Start(offset))?;
        let n = f.take(4 * 1024 * 1024).read_to_end(&mut pending)?;
        offset += n as u64;
        let mut consumed = 0;
        for line in pending.split_inclusive(|b| *b == b'\n') {
            if !line.ends_with(b"\n") {
                break;
            }
            consumed += line.len();
            let text = String::from_utf8_lossy(line);
            if let Some(w) = parser.line(&text) {
                if w.draws >= MIN_DRAWS {
                    consecutive += 1;
                    if gameplay.is_none() && consecutive >= 3 {
                        gameplay = Some(Instant::now());
                        progress("Gameplay detected · settling");
                    }
                    if record_start.is_some() {
                        windows.push(w);
                    }
                } else {
                    consecutive = 0;
                    if record_start.is_some() {
                        all_recorded_gameplay = false;
                    } else {
                        gameplay = None;
                    }
                }
                last_time = Instant::now();
            }
        }
        drop(pending.drain(..consumed));
        ensure!(
            pending.len() < 4 * 1024 * 1024,
            "Unexpectedly long engine log line"
        );
        let now = Instant::now();
        if record_start.is_none() {
            if let Some(g) = gameplay {
                if now.duration_since(g) >= SETTLE
                    && now.duration_since(last_time) < Duration::from_secs(12)
                {
                    // Skip the partly completed interval window at the start.
                    interval_start = fs::metadata(intervals).map(|m| m.len()).unwrap_or(0);
                    record_start = Some(now);
                    progress("Benchmark recording");
                }
            }
            ensure!(
                now.duration_since(start) < GIVE_UP,
                "No sustained gameplay within 15 minutes"
            );
        }
        if let Some(r) = record_start {
            if now.duration_since(r) >= RECORD {
                interval_end = fs::metadata(intervals).map(|m| m.len()).unwrap_or(0);
                break;
            }
        }
        std::thread::sleep(Duration::from_secs(2));
    }
    // A native engine emits a complete line of microsecond intervals per
    // window. Skip the first recorded batch at the boundary, and do not
    // claim exact stats when menus were seen during the measured period.
    let mut frames = Vec::new();
    if all_recorded_gameplay && interval_end > interval_start {
        let mut f = File::open(intervals)?;
        f.seek(SeekFrom::Start(interval_start))?;
        let reader = BufReader::new(f.take(interval_end - interval_start));
        for line in reader.lines().skip(1) {
            let line = line?;
            if !line.starts_with("P ") {
                continue;
            }
            for value in line[2..].split_whitespace() {
                if let Ok(us) = value.parse::<u32>() {
                    frames.push(f64::from(us) / 1000.);
                }
            }
        }
    }
    ensure!(
        windows.len() >= 3,
        "Too few gameplay samples; benchmark invalid"
    );
    let result = summarize(&windows, frames)?;
    serde_json::to_writer_pretty(File::create(report)?, &result)
        .context("Writing benchmark result")?;
    Ok(result)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parsed_windows_and_exact_intervals_are_not_conflated() {
        let mut p = Parser::new().unwrap();
        assert!(p.line("times between presents over 300 frames: shortest 11.2 ms, median 16.8, 95th percentile 20.0, 99th 29.0, longest 52.0;").is_none());
        let w=p.line("59.4 fps, 16.8 ms/frame (3.2 ms preparing: copies 0.1 ms 0.3 MB), 1407 draws/frame;").unwrap();
        assert_eq!(w.draws, 1407.);
        let approx = summarize(std::slice::from_ref(&w), vec![]).unwrap();
        assert_eq!(approx.p99, Some(29.));
        assert_eq!(approx.over50, None);
        let exact = summarize(&[w], vec![16., 17., 60., 20.]).unwrap();
        assert_eq!(exact.over50, Some(1));
        assert_eq!(exact.longest, Some(60.));
    }
}
