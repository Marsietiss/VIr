//! The painted performance panels: the new panel's three forms (`forms`: minimal, standard and
//! details, in the launcher's look) and the classic small one (`small`), and the card at the top
//! that says why the game is slow (`card`). The frame thread only records frame times
//! ([`frame`]); a thread of its own paints the panel twice a second (GDI, Windows' own fonts) into
//! a picture the overlay blends over the output, gathering then what else it shows (`gather`).
//! The classic small panel's drawing is the author's own, ported from his panels for VIctory and
//! Darner (`canvas`, `paint`, `small`).

mod board;
mod canvas;
pub(crate) mod card;
mod forms;
mod gather;
mod look;
mod paint;
#[cfg(test)]
mod pictures;
mod small;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use paint::Snapshot;

/// How often the panel is painted anew.
const EVERY: Duration = Duration::from_millis(500);
/// What the 1 % low is of.
const MINUTE_MS: f64 = 60_000.0;
/// After the panel opens, frames are not counted for this long (the first frames after a load or
/// a switch are not the game's usual ones).
const WARM_MS: f64 = 2000.0;
/// The shortest while a rate is figured over.
const MIN_RATE_MS: f64 = 100.0;

/// The output's size the panel was last asked for, as `width << 32 | height` (0: not yet).
static OUTPUT: AtomicU64 = AtomicU64::new(0);

/// The frames recorded while the panel shows.
struct Recorder {
    start: Instant,
    /// The last minute's counted frames: when each ended (ms since `start`) and its time.
    minute: VecDeque<(f64, f32)>,
    /// The presents' count and the time at the last paint, and the title's frames since.
    counts: (u64, f64, u32),
    last_paint: f64,
    /// When the last frame was noted.
    last_frame: Option<Instant>,
    /// The graph's slices, and the counted frames of each [`board::HITCH_MS`] and more.
    slices: board::Slices,
    hitches: [u32; 2],
    to_paint: Sender<Shot>,
}

/// What the presenting thread hands the painting thread: the classic small panel's figures and
/// the new panel's frames.
struct Shot {
    small: Snapshot,
    frames: board::Frames,
}

static RECORDER: Mutex<Option<Recorder>> = Mutex::new(None);

/// Whether the painted panels draw at `size` in the style asked: every size of the new panel,
/// and the classic small one.
fn painted_at(size: super::perf::Size) -> bool {
    size != super::perf::Size::Off && (!super::panels::classic() || size == super::perf::Size::Small)
}

/// One of the title's frames reached the host's present, while a painted panel shows.
pub(super) fn frame(presents: u64) {
    let mut held = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    // The size is read again under the lock that hiding the panel takes: a present that read it
    // before F9 turned the panel off must not make a record (and a thread) anew.
    if !painted_at(super::perf::size()) {
        return;
    }
    let r = held.get_or_insert_with(|| Recorder {
        start: Instant::now(),
        minute: VecDeque::new(),
        counts: (presents, 0.0, 0),
        last_paint: -1e9,
        last_frame: None,
        slices: board::Slices::default(),
        hitches: [0; 2],
        to_paint: painter(),
    });
    let at = Instant::now();
    let now = at.duration_since(r.start).as_secs_f64() * 1000.0;
    // (The time since the last frame: none at the first.)
    let ms = r
        .last_frame
        .replace(at)
        .map_or(0.0, |last| at.duration_since(last).as_secs_f32() * 1000.0);
    r.counts.2 += 1;
    if ms > 0.0 {
        r.slices.note(now, ms);
    }
    if ms > 0.0 && now >= WARM_MS {
        r.minute.push_back((now, ms));
        while r.minute.front().is_some_and(|f| now - f.0 > MINUTE_MS) {
            r.minute.pop_front();
        }
        for (n, &limit) in r.hitches.iter_mut().zip(&board::HITCH_MS) {
            *n += u32::from(ms >= limit);
        }
    }
    // (Not at the first frames: a rate over a few milliseconds is not one.)
    if now - r.last_paint < EVERY.as_secs_f64() * 1000.0 || now - r.counts.1 < MIN_RATE_MS {
        return;
    }
    r.last_paint = now;
    let shot = r.snapshot(now, presents);
    let _ = r.to_paint.send(shot);
}

/// F9 or the menu changed the panel's size to `size`: the record goes with the panel when the
/// panel goes off (or, classic, leaves the small size); from form to form of the new panel it
/// stays, and so do its graph and hitches.
pub(super) fn sized(size: super::perf::Size) {
    // Under the record's lock, with the painting thread's showing the picture: what it paints for
    // the size left is not shown after.
    let mut held = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    if !painted_at(size) {
        *held = None;
    }
    if size == super::perf::Size::Off {
        super::hide_corner();
    }
}

impl Recorder {
    fn snapshot(&mut self, now: f64, presents: u64) -> Shot {
        // Rates over the last paint's while.
        let (presents0, at0, frames) = self.counts;
        let secs = ((now - at0) / 1000.0).max(0.001);
        let title = f64::from(frames) / secs;
        let screen = (presents - presents0) as f64 / secs;
        self.counts = (presents, now, 0);
        let lows = super::perf::frame_lows(self.minute.iter().map(|f| f.1));
        let (times, name, amd, streamline) = super::perf::generation();
        let (_, height) = output();
        // (Through Streamline our presents are the title's: the generated ones are its own.)
        let screen_fps = if times > 1 && streamline {
            title * f64::from(times)
        } else if times > 1 {
            screen
        } else {
            title
        };
        let small = Snapshot {
            fps: title,
            frame_ms: if title > 0.0 { 1000.0 / title } else { 0.0 },
            low1_fps: lows.map_or(0.0, |[ms, _, _]| 1000.0 / f64::from(ms)),
            generation: (times, amd),
            screen_fps,
            counted: lows.is_some(),

            height,
        };
        let frames = board::Frames {
            fps: small.fps,
            frame_ms: small.frame_ms,
            screen_fps,
            generated: (times, name),
            lows,
            hitches: self.hitches,
            graph: self.slices.oldest_first(now),
        };
        Shot { small, frames }
    }
}

fn output() -> (u32, u32) {
    match OUTPUT.load(Ordering::Relaxed) {
        0 => (1920, 1080),
        v => ((v >> 32) as u32, v as u32),
    }
}

/// A painted picture: its size and straight-alpha pixels.
type Strip = Arc<(u32, u32, Vec<[u8; 4]>)>;

/// Starts the painting thread; it ends when the recorder (the sender) goes.
fn painter() -> Sender<Shot> {
    let (to, from) = std::sync::mpsc::channel::<Shot>();
    let _ = std::thread::Builder::new()
        .name("larp-perf-panel".into())
        .spawn(move || paint_loop(from));
    to
}

fn paint_loop(from: Receiver<Shot>) {
    let mut looker = gather::Looker::new();
    while let Ok(mut s) = from.recv() {
        // Only the newest.
        while let Ok(newer) = from.try_recv() {
            s = newer;
        }
        if RECORDER.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
            continue;
        }
        let size = super::perf::size();
        let canvas = if super::panels::classic() {
            let mut canvas = small::paint(&s.small, s.small.height);
            shade(&mut canvas.px, canvas.w, |_| 0.9 * super::panels::opacity());
            canvas
        } else {
            let form = match size {
                super::perf::Size::Small => forms::Form::Minimal,
                super::perf::Size::Details => forms::Form::Details,
                _ => forms::Form::Standard,
            };
            let (width, height) = output();
            let board = if form == forms::Form::Minimal {
                board::Board { frames: s.frames, ..board::Board::default() }
            } else {
                let look = looker.look((width, height), form == forms::Form::Details);
                board::Board {
                    frames: s.frames,
                    facts: look.facts,
                    work: look.work,
                    memory: look.memory,
                    pipelines: look.pipelines,
                    identity: looker.identity(),
                }
            };
            forms::paint(form, &board, height)
        };
        let strip = Arc::new((canvas.w, canvas.h, straight(&canvas.px)));
        // Under the record's lock, which a change of size takes: a picture made as the panel is
        // hidden is not shown after.
        let held = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
        if held.is_some() && super::perf::size() == size && painted_at(size) {
            super::show_painted_in_corner(shows(strip, &OUTPUT));
        }
    }
}

/// The background's colour gradient under a premultiplied picture `w` wide, `strength(row)` (0 to
/// 1) at each row.
fn shade(px: &mut [u8], w: u32, strength: impl Fn(usize) -> f32) {
    // The colour chosen in the menu, at the picture's corners (top left, top right, bottom left,
    // bottom right).
    let colour = super::panels::background();
    let rows = px.len() / (w as usize * 4).max(1);
    for (y, row) in px.chunks_exact_mut((w * 4) as usize).enumerate() {
        let s = strength(y).clamp(0.0, 1.0);
        if s <= 0.0 {
            continue;
        }
        let fy = y as f32 / rows.max(2).saturating_sub(1) as f32;
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            let fx = x as f32 / w.max(2).saturating_sub(1) as f32;
            let a = f32::from(p[3]) / 255.0;
            let under = s * (1.0 - a);
            for i in 0..3 {
                let top = colour[0][i] + (colour[1][i] - colour[0][i]) * fx;
                let bottom = colour[2][i] + (colour[3][i] - colour[2][i]) * fx;
                let at = top + (bottom - top) * fy;
                p[i] = (f32::from(p[i]) + under * at).round().min(255.0) as u8;
            }
            p[3] = ((a + under) * 255.0).round() as u8;
        }
    }
}

/// Premultiplied RGBA bytes as straight-alpha pixels.
fn straight(px: &[u8]) -> Vec<[u8; 4]> {
    px.chunks_exact(4)
        .map(|p| {
            let a = p[3];
            if a == 0 {
                [0, 0, 0, 0]
            } else {
                let un =
                    |c: u8| ((u32::from(c) * 255 + u32::from(a) / 2) / u32::from(a)).min(255) as u8;
                [un(p[0]), un(p[1]), un(p[2]), a]
            }
        })
        .collect()
}

/// A painter for the overlay giving `strip`, if it was painted for that output; the output it is
/// asked for is kept in `asked`.
fn shows(strip: Strip, asked: &'static AtomicU64) -> super::Painter {
    let painted_for = match asked.load(Ordering::Relaxed) {
        0 => (1920, 1080),
        v => ((v >> 32) as u32, v as u32),
    };
    Arc::new(move |w, h| {
        asked.store((u64::from(w) << 32) | u64::from(h), Ordering::Relaxed);
        // (Whether it fits is the overlay's to say, once squeezed as the picture is.)
        ((w, h) == painted_for && strip.1 > 0).then(|| (strip.0, strip.1, strip.2.clone()))
    })
}

/// The card's thread: started at the first present ([`start_card`]), it looks twice a second for
/// as long as the process runs. Its output size, as the overlay last asked the card for it (the
/// panel's until then).
static CARD_OUTPUT: AtomicU64 = AtomicU64::new(0);

/// Starts the card's thread, once.
pub(super) fn start_card() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("larp-slowdown-card".into()).spawn(card_loop);
    });
}

fn card_loop() {
    let begun = Instant::now();
    let mut looker = gather::Looker::new();
    let mut state = card::Card::default();
    // What is shown: the view and the output it was painted for.
    let mut shown: Option<(card::View, u64)> = None;
    // Whether the card looked the last time: when it did not (its mode off, or F9's panel off with
    // the card going with the panel), it resumes, telling what holds at once.
    let mut looking = false;
    loop {
        std::thread::sleep(EVERY);
        if !card::wanted() {
            // Nothing gathered: a look costs nothing while the card may not show.
            looking = false;
            if shown.take().is_some() {
                super::hide_card();
            }
            continue;
        }
        if card::DISMISS.swap(false, Ordering::Relaxed) {
            state.dismiss();
        }
        if CARD_OUTPUT.load(Ordering::Relaxed) == 0 {
            CARD_OUTPUT.store(OUTPUT.load(Ordering::Relaxed), Ordering::Relaxed);
        }
        let out = CARD_OUTPUT.load(Ordering::Relaxed);
        let (width, height) = match out {
            0 => (1920, 1080),
            v => ((v >> 32) as u32, v as u32),
        };
        let look = looker.look((width, height), false);
        let mut reasons = board::reasons(&look.facts);
        if super::top_shown() {
            // The pipelines' progress bar at the top says it already.
            reasons.retain(|w| !matches!(w, board::Why::Building { .. }));
        }
        let now = begun.elapsed().as_secs_f64();
        let view = if looking { state.step(now, &reasons, &look.facts) } else { state.resume(now, &reasons, &look.facts) };
        looking = true;
        match view {
            None => {
                if shown.take().is_some() {
                    super::hide_card();
                }
            }
            Some(view) => {
                let same = shown.as_ref().is_some_and(|(v, o)| {
                    *o == out
                        && (v.text.as_str(), v.help, v.severe, v.more) == (view.text.as_str(), view.help, view.severe, view.more)
                        && match (v.share, view.share) {
                            (Some(a), Some(b)) => (a - b).abs() < 0.005,
                            (a, b) => a.is_none() && b.is_none(),
                        }
                });
                if !same {
                    let canvas = card::paint(&view, height);
                    let strip = Arc::new((canvas.w, canvas.h, straight(&canvas.px)));
                    super::show_painted_card(shows(strip, &CARD_OUTPUT));
                    shown = Some((view, out));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A recorder with `frames` counted frames in its last minute, as 10 ms ones.
    fn recorder_with(frames: usize) -> Recorder {
        let (to_paint, _) = std::sync::mpsc::channel();
        Recorder {
            start: Instant::now(),
            minute: (0..frames).map(|i| (i as f64, 10.0)).collect(),
            counts: (0, 0.0, 0),
            last_paint: -1e9,
            last_frame: None,
            slices: board::Slices::default(),
            hitches: [0; 2],
            to_paint,
        }
    }

    /// The 1 % low is shown from 100 frames and includes the whole slow tail.
    #[test]
    fn low_needs_enough_frames() {
        assert!(!recorder_with(0).snapshot(1000.0, 0).small.counted);
        assert!(!recorder_with(1).snapshot(1000.0, 0).small.counted);
        assert!(!recorder_with(99).snapshot(1000.0, 0).small.counted);
        assert!(recorder_with(100).snapshot(1000.0, 0).small.counted);
        let mut r = recorder_with(200);
        r.minute[0].1 = 90.0;
        assert_eq!(r.snapshot(2000.0, 0).small.low1_fps, 20.0);
        // The new panel's lows are the same figures.
        let mut r = recorder_with(200);
        r.minute[0].1 = 90.0;
        assert_eq!(r.snapshot(2000.0, 0).frames.lows.map(|l| l[0]), Some(50.0));
    }

    /// The panel over a grey picture, at several screens' sizes, written where
    /// `LARP_PANEL_PICTURES` says (nothing is written without it).
    #[test]
    fn pictures() {
        let Some(dir) = std::env::var_os("LARP_PANEL_PICTURES") else {
            return;
        };
        for (w, h) in [
            (1280u32, 720u32),
            (1920, 1080),
            (2560, 1440),
            (3840, 2160),
            (2560, 1600),
        ] {
            let s = Snapshot {
                fps: 60.0,
                frame_ms: 16.7,
                low1_fps: 56.0,
                generation: (2, false),
                screen_fps: 120.0,
                counted: true,
                height: h,
            };
            let mut canvas = small::paint(&s, h);
            shade(&mut canvas.px, canvas.w, |_| {
                0.9 * super::super::panels::opacity()
            });
            let shown = straight(&canvas.px);
            let mut px = vec![[70u8, 80, 90]; (w * h) as usize];
            let (x0, y0) =
                super::super::panels::place((canvas.w, canvas.h), (w, h), (14 * h).div_ceil(941));
            for y in 0..canvas.h.min(h.saturating_sub(y0)) {
                for x in 0..canvas.w.min(w.saturating_sub(x0)) {
                    let [r, g, b, a] = shown[(y * canvas.w + x) as usize];
                    let d = &mut px[((y0 + y) * w + x0 + x) as usize];
                    let mix = |o: u8, c: u8| {
                        ((u32::from(c) * u32::from(a) + u32::from(o) * (255 - u32::from(a))) / 255)
                            as u8
                    };
                    *d = [mix(d[0], r), mix(d[1], g), mix(d[2], b)];
                }
            }
            let mut out = format!("P6 {w} {h} 255\n").into_bytes();
            out.extend(px.iter().flatten());
            std::fs::write(
                std::path::Path::new(&dir).join(format!("small-{w}x{h}.ppm")),
                out,
            )
            .expect("written");
        }
    }
}
