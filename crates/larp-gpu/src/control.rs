//! What the control port inside the program (`larp_hle::control`, `LARP_CONTROL=1`) takes from the
//! presenting and recording threads: a run's live figures, pictures of the next frames, the bytes of
//! a part of the presented picture, and the read-backs of `crate::readpixels` and `crate::logviews`
//! for programs named while the title runs.
//!
//! Until [`turn_on`] nothing here does anything: each hook is one relaxed load of a flag that is
//! false. One job of pictures runs at a time. A frame it takes is read back at once, so its present
//! waits for the card: a run says nothing about speed while a job is open.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{D3D12_PLACED_SUBRESOURCE_FOOTPRINT, ID3D12Resource};

use crate::capture::{Pixels, Size};

/// The port is on ([`turn_on`]).
static ON: AtomicBool = AtomicBool::new(false);
/// A job is open ([`ask`]).
static OPEN: AtomicBool = AtomicBool::new(false);

/// The port is on from here: figures are kept and jobs are taken. Called before the title runs.
pub fn turn_on() {
    ON.store(true, Relaxed);
}

pub(crate) fn on() -> bool {
    ON.load(Relaxed)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The frames whose times are kept.
const KEPT: usize = 2048;

/// What is kept of the presents.
#[derive(Default)]
struct Figures {
    frame: u64,
    drawn: u64,
    last: Option<Instant>,
    /// Of each frame: its time in ms and the draws it ran on the host.
    frames: VecDeque<(f32, u32)>,
    /// The frame line's last second.
    second: Option<Second>,
}

/// The frame line's figures of a second, each a frame's.
#[derive(Clone, Copy, Debug, Default)]
pub struct Second {
    pub fps: f64,
    pub ms: f64,
    pub draws: f64,
    /// The submission thread's ms preparing, and waiting for the card.
    pub submit_ms: f64,
    pub card_wait_ms: f64,
    /// Megabytes of title memory copied.
    pub copied_mb: f64,
    /// Draws and dispatches dropped for want of a host pipeline.
    pub dropped: f64,
    /// The card's busy share in percent, while it is known.
    pub busy: Option<f64>,
}

static FIGURES: Mutex<Figures> = Mutex::new(Figures { frame: 0, drawn: 0, last: None, frames: VecDeque::new(), second: None });

/// Disabled by default; the exact phase CCD experiment registers its own local observer.
type LightingPresent = fn(Instant, u64, bool);
static LIGHTING_PRESENT: std::sync::OnceLock<LightingPresent> = std::sync::OnceLock::new();
pub fn on_lighting_title_present(observer: LightingPresent) -> bool {
    // ON is set only after the actual loopback listener bound and its thread spawned.
    on() && LIGHTING_PRESENT.get().is_none()
        && crate::dlssfg::reserve_lighting_bench_fg_off()
        && LIGHTING_PRESENT.set(observer).is_ok()
}

/// At the present of `frame`: the draws run on the host so far.
pub(crate) fn presented(frame: u64, drawn: u64) {
    if !on() {
        return;
    }
    let now = Instant::now();
    let mut f = lock(&FIGURES);
    if let Some(last) = f.last {
        if f.frames.len() == KEPT {
            f.frames.pop_front();
        }
        let ran = drawn.saturating_sub(f.drawn).min(u64::from(u32::MAX)) as u32;
        f.frames.push_back(((now - last).as_secs_f32() * 1000.0, ran));
    }
    let ran = drawn.saturating_sub(f.drawn);
    (f.frame, f.drawn, f.last) = (frame, drawn, Some(now));
    drop(f);
    if let Some(observer) = LIGHTING_PRESENT.get() {
        let [_, _, making, queued] = crate::pipeline::host_counts();
        let qualified = ran >= 500
            && crate::capture::world_entered().is_some()
            && !crate::pipeline::holding_input() && making == 0 && queued == 0
            && !OPEN.load(Relaxed)
            && crate::dlssfg::asked_count() == 0 && crate::dlssfg::generated_each() == 0 && !crate::slfg::live();
        observer(now, frame, qualified);
    }
}

/// The frame line's figures of the second just counted.
pub(crate) fn second(s: Second) {
    if on() {
        lock(&FIGURES).second = Some(s);
    }
}

/// One-shot CPU queue witness, invoked only on the local control client.
pub fn capture_submit_index(folder: &Path) -> Result<PathBuf, String> {
    crate::submitidx::capture(folder)
}

/// The build's name, as the window's title has it.
pub fn build() -> &'static str {
    crate::host::build_name()
}

/// How the run stands ([`stats`]).
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// The last frame presented, and how long ago.
    pub frame: u64,
    pub since_present_ms: Option<f64>,
    /// The output's size, 0 before the swap chain is made.
    pub output: [u32; 2],
    /// The times in ms and the draws of the last frames, oldest first.
    pub frames: Vec<(f32, u32)>,
    pub second: Option<Second>,
    /// Pipelines made by the driver and loaded since the start, being made now, and queued.
    pub pipelines: [u64; 4],
    /// The world's first frame, and the seconds since it.
    pub world: Option<(u64, f64)>,
    /// The card's memory in use and the system's budget for it, in bytes.
    pub card_memory: Option<[u64; 2]>,
    /// The loads beside the frame, since the start (`LARP_LANE_BALLAST`; none without it).
    pub lane_ballast: Option<crate::LaneBallast>,
}

/// The run's figures with the last `frames` frame times.
pub fn stats(frames: usize) -> Stats {
    let mut s = {
        let f = lock(&FIGURES);
        Stats {
            frame: f.frame,
            since_present_ms: f.last.map(|at| at.elapsed().as_secs_f64() * 1000.0),
            frames: f.frames.iter().skip(f.frames.len().saturating_sub(frames)).copied().collect(),
            second: f.second,
            ..Stats::default()
        }
    };
    let size = crate::host::output_size_bits();
    s.output = [(size >> 32) as u32, size as u32];
    s.pipelines = crate::pipeline::host_counts();
    s.world = crate::capture::world_entered().map(|(frame, at)| (frame, at.elapsed().as_secs_f64()));
    s.card_memory = crate::cardmem::last_figures().map(|f| [f.used, f.system]);
    s.lane_ballast = crate::host::ballast::figures();
    s
}

/// What a job takes.
#[derive(Clone, Debug, Default)]
pub struct Ask {
    /// The frames, 1 to [`MOST`].
    pub frames: u32,
    /// Every n-th frame (1: frames in a row).
    pub every: u32,
    /// Where the files go.
    pub folder: Option<PathBuf>,
    /// Pictures are written there, named `control-<process>-<job>-f<frame>.png`.
    pub pictures: bool,
    /// As `LARP_CAPTURE_SIZE` takes it: `full`, `average`, `half` or `x,y,w,h[;x,y,w,h]`.
    pub size: String,
    /// A part of the presented picture whose bytes are wanted, at most [`BYTES`] pixels.
    pub bytes: Option<[u32; 4]>,
    /// Views to read back, as `LARP_READ_PIXELS` takes them; needs `folder`.
    pub views: String,
}

/// The most frames of a job.
pub const MOST: u32 = 240;
/// The most pixels of [`Ask::bytes`].
pub const BYTES: u32 = 64 * 64;
/// Bytes of rows taken and not yet written that a job may hold; a present waits for room.
const HOLD: u64 = 768 << 20;
/// How long it waits.
const ROOM: Duration = Duration::from_secs(5);

/// A frame a job took.
#[derive(Clone, Debug, Default)]
pub struct Taken {
    pub frame: u64,
    /// Since the job's first frame.
    pub ms: f64,
    /// The pictures written.
    pub files: Vec<PathBuf>,
    /// The part asked for: its pixels' format, its size, and four bytes a pixel.
    pub bytes: Option<(&'static str, [u32; 2], Vec<u8>)>,
}

/// What became of a job.
#[derive(Clone, Debug, Default)]
pub struct Done {
    pub frames: Vec<Taken>,
    /// The picture's whole size.
    pub picture: [u32; 2],
    /// The lines of the views read back, as `pixels.txt` has them.
    pub lines: String,
    pub errors: Vec<String>,
    /// Every frame was taken and every picture written.
    pub complete: bool,
}

struct Job {
    number: u64,
    ask: Ask,
    size: Size,
    /// The next frame to take, at the earliest.
    next: u64,
    /// Frames still to take; with views the first is taken for nothing but its wait, for what lands
    /// at it may be older (`crate::readpixels`).
    left: u32,
    lead: bool,
    started: Option<Instant>,
    /// Frames whose pictures a thread is still writing.
    writing: u32,
    done: Done,
}

impl Job {
    fn wants(&self, frame: u64) -> bool {
        self.left > 0 && frame >= self.next
    }

    /// `frame` was read back: whether its picture is kept, and what is next.
    fn took(&mut self, frame: u64) -> bool {
        self.left -= 1;
        self.next = frame + u64::from(self.ask.every.max(1));
        !std::mem::take(&mut self.lead)
    }
}

static JOB: Mutex<Option<Job>> = Mutex::new(None);
/// Held while a job is opened or closed. The read-backs' own lock is taken under it and never under
/// [`JOB`], which they take under theirs ([`views_lines`]).
static TURN: Mutex<()> = Mutex::new(());
static JOBS: AtomicU64 = AtomicU64::new(0);
/// The bytes of [`HOLD`] in use.
static HELD: AtomicU64 = AtomicU64::new(0);

/// Opens a job. It starts some frames after the one presented now: the title records lists up to a
/// whole present ahead of the one that shows them.
pub fn ask(ask: Ask) -> Result<u64, String> {
    if !on() {
        return Err("the control port is off".into());
    }
    if !(1..=MOST).contains(&ask.frames) {
        return Err(format!("frames: 1 to {MOST}"));
    }
    if !(1..=600).contains(&ask.every) {
        return Err("every: 1 to 600".into());
    }
    let size = Size::of(&ask.size).ok_or("size: `full`, `average`, `half` or `x,y,w,h[;x,y,w,h]`")?;
    if ask.bytes.is_some_and(|[.., w, h]| w == 0 || h == 0 || w.saturating_mul(h) > BYTES) {
        return Err(format!("the part: 1 to {BYTES} pixels"));
    }
    let views = !ask.views.trim().is_empty();
    if views && (ask.every != 1 || ask.folder.is_none()) {
        return Err("views are read on frames in a row, into a folder".into());
    }
    let _turn = lock(&TURN);
    if lock(&JOB).is_some() {
        return Err("another picture job is still running".into());
    }
    if views {
        crate::readpixels::ask(&ask.views)?;
    }
    let number = JOBS.fetch_add(1, Relaxed) + 1;
    let left = ask.frames + u32::from(views);
    *lock(&JOB) = Some(Job {
        number,
        size,
        next: crate::queue::presented() + 4,
        left,
        lead: views,
        started: None,
        writing: 0,
        done: Done::default(),
        ask,
    });
    OPEN.store(true, Relaxed);
    tracing::info!("control port: picture job {number} opened; its frames wait for the card");
    Ok(number)
}

/// The open job's frames taken so far, and the result once it is complete (which closes it).
pub fn poll() -> (usize, Option<Done>) {
    let _turn = lock(&TURN);
    let taken = {
        let mut job = lock(&JOB);
        let Some(j) = job.as_mut() else { return (0, None) };
        if j.left > 0 || j.writing > 0 {
            return (j.done.frames.len(), None);
        }
        j.done.complete = j.done.errors.is_empty();
        j.done.frames.len()
    };
    (taken, close())
}

/// Ends the open job as it is: what it took so far.
pub fn give_up() -> Option<Done> {
    let _turn = lock(&TURN);
    close()
}

/// The caller holds [`TURN`].
fn close() -> Option<Done> {
    OPEN.store(false, Relaxed);
    let j = lock(&JOB).take()?;
    if !j.ask.views.trim().is_empty() {
        crate::readpixels::unask();
    }
    Some(j.done)
}

/// Whether the open job takes `frame` (asked more than once for a frame).
pub(crate) fn wanted(frame: u64) -> bool {
    OPEN.load(Relaxed) && lock(&JOB).as_ref().is_some_and(|j| j.wants(frame))
}

/// Whether what is recorded now may be of a frame whose views the open job reads.
pub(crate) fn views_near() -> bool {
    OPEN.load(Relaxed)
        && lock(&JOB).as_ref().is_some_and(|j| {
            !j.ask.views.trim().is_empty() && j.left > 0 && crate::queue::presented() + 3 >= j.next
        })
}

/// Where the views' files go while the open job reads any.
pub(crate) fn views_folder() -> Option<PathBuf> {
    if !OPEN.load(Relaxed) {
        return None;
    }
    lock(&JOB).as_ref().filter(|j| !j.ask.views.trim().is_empty()).and_then(|j| j.ask.folder.clone())
}

/// Lines of the views read back.
pub(crate) fn views_lines(text: &str) {
    if let Some(j) = lock(&JOB).as_mut()
        && j.done.lines.len() + text.len() < 1 << 20
    {
        j.done.lines.push_str(text);
    }
}

/// The part of `w` x `h` four-byte pixels at `x`, `y`, cut at the picture's edge; none outside it.
fn cut([x, y, w, h]: [u32; 4], [width, height]: [u32; 2], pitch: usize, rows: &[u8]) -> Option<([u32; 2], Vec<u8>)> {
    if x >= width || y >= height {
        return None;
    }
    let (w, h) = (w.min(width - x), h.min(height - y));
    let row = |y: u32| &rows[y as usize * pitch + x as usize * 4..][..w as usize * 4];
    Some(([w, h], (y..y + h).flat_map(row).copied().collect()))
}

/// The read-back of `frame`, which [`wanted`] named; the card has run the copy.
pub(crate) fn taken(frame: u64, buffer: &ID3D12Resource, footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT) {
    crate::capture::with_rows(buffer, footprint, |size, pitch, pixels, rows| keep(frame, size, pitch, pixels, rows));
}

/// A frame's rows, or why there are none.
fn keep(frame: u64, size: [u32; 2], pitch: usize, pixels: Result<Pixels, i32>, rows: &[u8]) {
    let mut job = lock(&JOB);
    let Some(j) = job.as_mut().filter(|j| j.wants(frame)) else { return };
    if !j.took(frame) {
        return;
    }
    let pixels = match pixels {
        Ok(pixels) => pixels,
        Err(format) => {
            j.done.errors.push(format!("frame {frame}: the picture's format {format} is neither 8-bit colour nor HDR10"));
            return;
        }
    };
    j.done.picture = size;
    let ms = j.started.get_or_insert_with(Instant::now).elapsed().as_secs_f64() * 1000.0;
    let bytes = j.ask.bytes.and_then(|part| cut(part, size, pitch, rows)).map(|(size, b)| (pixels.name(), size, b));
    if j.ask.bytes.is_some() && bytes.is_none() {
        j.done.errors.push(format!("the part lies outside the picture, {}x{}", size[0], size[1]));
    }
    j.done.frames.push(Taken { frame, ms, files: Vec::new(), bytes });
    let Some(folder) = j.ask.folder.clone().filter(|_| j.ask.pictures) else { return };
    let (number, what) = (j.number, j.size.clone());
    j.writing += 1;
    drop(job);
    let written = write(&folder, number, frame, what, size, pitch, pixels, rows);
    if let Err(why) = written {
        finished(number, frame, Err(why));
    }
}

/// Copies the rows and gives them to a thread that writes the pictures of them.
#[allow(clippy::too_many_arguments)]
fn write(
    folder: &Path,
    number: u64,
    frame: u64,
    what: Size,
    [width, height]: [u32; 2],
    pitch: usize,
    pixels: Pixels,
    rows: &[u8],
) -> Result<(), String> {
    // The rows, and at worst as much again for the picture and its file.
    let bytes = 3 * rows.len() as u64;
    let until = Instant::now() + ROOM;
    while HELD.load(Relaxed) + bytes > HOLD.max(bytes) {
        if Instant::now() > until {
            return Err("no room: the pictures before it are still being written".into());
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    HELD.fetch_add(bytes, Relaxed);
    let (folder, rows): (PathBuf, Arc<[u8]>) = (folder.to_owned(), rows.into());
    let work = move || {
        let made = crate::capture::pictures_of(&what, width, height, pitch, pixels, &rows)
            .into_iter()
            .map(|(ending, w, h, raw)| {
                let path = folder.join(format!("control-{}-{number}-f{frame}{ending}.png", std::process::id()));
                crate::capture::store_png(&path, w, h, &raw).map(|()| path)
            })
            .collect::<Result<Vec<_>, _>>();
        HELD.fetch_sub(bytes, Relaxed);
        finished(number, frame, made);
    };
    std::thread::Builder::new().name("control picture".into()).spawn(work).map(drop).map_err(|e| {
        HELD.fetch_sub(bytes, Relaxed);
        format!("no thread to write it: {e}")
    })
}

/// The pictures of `frame` of job `number` are written, or why not.
fn finished(number: u64, frame: u64, made: Result<Vec<PathBuf>, String>) {
    let mut job = lock(&JOB);
    let Some(j) = job.as_mut().filter(|j| j.number == number) else { return };
    j.writing -= 1;
    match made {
        Ok(files) if files.is_empty() => {
            j.done.errors.push(format!("the part lies outside the picture, {}x{}", j.done.picture[0], j.done.picture[1]));
        }
        Ok(files) => {
            if let Some(t) = j.done.frames.iter_mut().find(|t| t.frame == frame) {
                t.files = files;
            }
        }
        Err(why) => j.done.errors.push(format!("frame {frame}: {why}")),
    }
}

/// Names compute programs whose textures are to be logged (`crate::logviews`), in place of the
/// switch's; returns how many were taken.
pub fn watch_views(programs: &str) -> Result<usize, String> {
    crate::logviews::ask(programs)
}

/// The lines said so far for the programs [`watch_views`] named, and for each its compute binds.
pub fn watched_views() -> (Vec<String>, Vec<(String, u32)>) {
    crate::logviews::asked()
}

/// Ends [`watch_views`].
pub fn unwatch_views() {
    crate::logviews::unask();
}

/// The panel's size in the corner, at once and not kept: 0 off to 3 details.
pub fn set_panel(size: u32) {
    crate::overlay::perf::set_size(crate::overlay::perf::Size::of(size));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests that open the one job.
    static ONE: Mutex<()> = Mutex::new(());

    fn folder(name: &str) -> PathBuf {
        let f = std::env::temp_dir().join(format!("larp-control-test-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&f).expect("a temp folder");
        f
    }

    fn wait() -> Done {
        for _ in 0..1000 {
            if let (_, Some(done)) = poll() {
                return done;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("the job did not end");
    }

    /// 4 x 2 pixels, 20 bytes a row: red is x, green is y.
    fn rows() -> Vec<u8> {
        (0..2u8).flat_map(|y| (0..5u8).flat_map(move |x| [x, y, 7, 255])).collect()
    }

    #[test]
    fn a_job_takes_its_frames_and_writes_their_pictures() {
        let _one = lock(&ONE);
        turn_on();
        let f = folder("job");
        let wish = Ask { frames: 2, every: 2, pictures: true, folder: Some(f.clone()), size: "full".into(), bytes: Some([1, 1, 9, 9]), ..Ask::default() };
        ask(wish.clone()).expect("taken");
        assert!(ask(wish).is_err(), "one job at a time");
        let first = crate::queue::presented() + 4;
        assert!(!wanted(first - 1));
        assert!(wanted(first) && wanted(first), "asking changes nothing");
        keep(first, [4, 2], 20, Ok(Pixels::Rgba), &rows());
        assert!(!wanted(first + 1), "every second frame");
        assert!(poll().1.is_none());
        // A frame that was never presented does not lose the job its count.
        keep(first + 3, [4, 2], 20, Ok(Pixels::Rgba), &rows());
        assert!(!wanted(first + 5));
        let done = wait();
        assert!(done.complete, "{:?}", done.errors);
        assert_eq!(done.picture, [4, 2]);
        assert_eq!(done.frames.iter().map(|t| t.frame).collect::<Vec<_>>(), [first, first + 3]);
        for t in &done.frames {
            assert_eq!(t.files.len(), 1);
            assert!(std::fs::read(&t.files[0]).expect("written").starts_with(b"\x89PNG"));
            let (format, size, bytes) = t.bytes.as_ref().expect("the part");
            assert_eq!((*format, *size), ("RGBA8", [3, 1]), "cut at the edge");
            assert_eq!(bytes, &[1, 1, 7, 255, 2, 1, 7, 255, 3, 1, 7, 255]);
        }
        assert!(!wanted(first + 9) && give_up().is_none(), "closed");
        let _ = std::fs::remove_dir_all(f);
    }

    #[test]
    fn a_job_says_what_went_wrong() {
        let _one = lock(&ONE);
        turn_on();
        let f = folder("wrong");
        for bad in [
            Ask { frames: 0, every: 1, size: "full".into(), ..Ask::default() },
            Ask { frames: 1, every: 0, size: "full".into(), ..Ask::default() },
            Ask { frames: 1, every: 1, size: "big".into(), ..Ask::default() },
            Ask { frames: 1, every: 1, bytes: Some([0, 0, 65, 64]), ..Ask::default() },
            Ask { frames: 1, every: 1, views: "12345678:0:0@0,0,1,1".into(), ..Ask::default() },
            Ask { frames: 1, every: 1, views: "nonsense".into(), folder: Some(f.clone()), ..Ask::default() },
        ] {
            assert!(ask(bad.clone()).is_err(), "{bad:?}");
        }
        assert!(!OPEN.load(Relaxed));
        // A part outside the picture, and a format no picture is made of.
        ask(Ask { frames: 1, every: 1, pictures: true, folder: Some(f.clone()), size: "9,9,2,2".into(), ..Ask::default() }).expect("taken");
        keep(u64::MAX / 2, [4, 2], 20, Ok(Pixels::Bgra), &rows());
        let done = wait();
        assert!(!done.complete && done.errors[0].contains("outside"), "{:?}", done.errors);
        ask(Ask { frames: 1, every: 1, size: "full".into(), ..Ask::default() }).expect("taken");
        keep(u64::MAX / 2, [4, 2], 20, Err(77), &rows());
        assert!(wait().errors[0].contains("77"));
        let _ = std::fs::remove_dir_all(f);
    }

    /// With views the first frame of the run is read for its wait alone.
    #[test]
    fn a_job_with_views_leads_with_a_frame_it_does_not_keep() {
        let _one = lock(&ONE);
        turn_on();
        let f = folder("views");
        let views = "12345678:0:0x20@0,0,4,4".to_owned();
        ask(Ask { frames: 1, every: 1, views, folder: Some(f.clone()), size: "full".into(), ..Ask::default() }).expect("taken");
        let first = crate::queue::presented() + 4;
        assert_eq!(views_folder().as_deref(), Some(f.as_path()));
        keep(first, [4, 2], 20, Ok(Pixels::Rgba), &rows());
        assert!(wanted(first + 1));
        views_lines("a line\n");
        keep(first + 1, [4, 2], 20, Ok(Pixels::Rgba), &rows());
        let done = wait();
        assert_eq!(done.frames.iter().map(|t| t.frame).collect::<Vec<_>>(), [first + 1]);
        assert_eq!(done.lines, "a line\n");
        assert!(views_folder().is_none());
        let _ = std::fs::remove_dir_all(f);
    }
}
