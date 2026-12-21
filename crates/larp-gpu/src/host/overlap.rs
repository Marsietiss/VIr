//! Larp-perf, with `LARP_OVERLAP_PROBE=1` and `LARP_CARD_TIMES=1`: what each host list of a few
//! frames touches and what earlier lists it meets, with the card's time for it, into the log.
//!
//! A card runs the work of a compute queue at the same time as the graphics queue's
//! (`crate::queues::async_compute`), and the title sends most of its compute work to its
//! graphics queue, where it runs in line with everything else. Whether lists of that work could
//! run beside their neighbours is a question of what they read and write, which the layer
//! tracks for the order between the host queues ([`Touch`], [`meet`]): the textures a list
//! names, the ranges of host copies it reads and writes, the copies of memory the GPU owns it
//! names, its ray-tracing reads and writes. What a shader reads through a view it picks from a
//! heap by a computed index is not in it; a list with such a stage says so.
//!
//! Every three seconds, for 150 ms, each list of each submission is given a number and one
//! line when the card has run it (`overlap list:`): its queue, submission and place, what it
//! touches as counts, the earlier lists of the window it meets (each with why: `T` a texture
//! one of the two writes, `R` a range one writes and the other touches, `H` a copy both name,
//! `O` another order the layer keeps), the stages' flags, the timestamps of its first mark
//! and its close, and its marks as runs of one kind with their ticks. A schedule of the same
//! lists on two queues is worked out from the lines outside the run.
//!
//! When the card has run all of a window, one line (`overlap forward:`) and one for each list of a
//! frame's lighting block (`overlap forward list:`) say what of it could run beside the next
//! frame's first lists ([`forward`]).

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{FastMap, HostList, PreludeNotes, Touch, meet, now_ms};

mod forward;

/// How long a window is and how long until the next, in ms.
const WINDOW_MS: u64 = 150;
const EVERY_MS: u64 = 3000;
/// The lists of a window kept to meet later ones against.
const MOST: usize = 700;

/// [`HostList::picks`]: a stage reads title memory by address; picks buffers from the view
/// heap by an index it computes; stores through views or addresses; stores by address.
pub(crate) const MEMORY: u8 = 1;
pub(crate) const HEAP: u8 = 2;
pub(crate) const STORES: u8 = 4;
pub(crate) const STORES_BY_ADDRESS: u8 = 8;

/// [`Noted::views`]: a stage picks a view (a texture's or a buffer's) from the heap by a value that
/// is one for the whole draw; by one that differs by lane, or it is not known which.
const DRAW_PICKS: u8 = 1;
const LANE_PICKS: u8 = 2;

/// `LARP_OVERLAP_PROBE` (read once), while the card's times are on (with `LARP_CARD_TIMES=live`, the
/// control port's `card_times`).
pub(crate) fn on() -> bool {
    static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let armed = *ARMED.get_or_init(|| {
        let on = larp_core::switch::on("LARP_OVERLAP_PROBE") && crate::cardzones::armed();
        if on {
            tracing::info!(
                "overlap probe (LARP_OVERLAP_PROBE=1): every {EVERY_MS} ms, for {WINDOW_MS} ms, a line for each host list \
                 with what it touches, the earlier lists it meets and the card's time for it"
            );
        }
        on
    });
    armed && crate::cardzones::times()
}

/// When the window now open, or the next one, began (ms of [`now_ms`]).
static WINDOW: AtomicU64 = AtomicU64::new(2000);
static NUMBER: AtomicU64 = AtomicU64::new(0);

/// The presents so far.
static FRAME: AtomicU64 = AtomicU64::new(0);

/// What a list does first with a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum First {
    /// New contents for all of it: a clear, or a barrier from nothing.
    Whole,
    /// The same for a part; or any other use.
    Other,
}

/// What a list keeps for the probe.
#[derive(Default)]
pub(super) struct Noted {
    /// Its number and line, from its submission to its landing.
    line: Option<(u64, String)>,
    /// By host texture, since the list's reset.
    first: FastMap<usize, First>,
    views: u8,
}

/// What the card said of a list's run.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ran {
    NotYet,
    Untimed,
    Ms { ms: f64, draws: bool, upscaler: bool },
}

struct Kept {
    number: u64,
    touch: Box<Touch>,
    frame: u64,
    queue: usize,
    picks: u8,
    views: u8,
    first: FastMap<usize, First>,
    /// The size of each texture it names.
    bytes: FastMap<usize, u64>,
    ran: Ran,
}

static RECENT: Mutex<VecDeque<Kept>> = Mutex::new(VecDeque::new());
/// The last window's lists, until the card has run them all.
static CLOSED: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A frame was presented.
pub(super) fn frame() {
    if on() {
        FRAME.fetch_add(1, Ordering::Relaxed);
    }
}

/// `list` is opened for another recording.
pub(super) fn reset(list: &HostList) {
    if on() {
        let mut noted = lock(&list.overlap);
        noted.first.clear();
        noted.views = 0;
    }
}

/// `list` uses the host texture `key`; `first`, if it has not before.
pub(crate) fn used(list: &HostList, key: usize, first: First) {
    if on() {
        lock(&list.overlap).first.entry(key).or_insert(first);
    }
}

/// Program `shader` is bound on `list`, with the probe on.
pub(crate) fn bound(list: &HostList, shader: &std::sync::Arc<crate::pipeline::Shader>) {
    let picks = class_of(&shader.hash).unwrap_or_else(|| match crate::pipeline::views_named(shader) {
        Some(true) => 0,
        _ => LANE_PICKS,
    });
    if picks != 0 {
        lock(&list.overlap).views |= picks;
    }
}

/// What the file `LARP_OVERLAP_PICKS` names says of a program's picks: the layer itself knows only
/// whether it has any, not whether one value serves a draw.
fn class_of(hash: &str) -> Option<u8> {
    static CLASSES: std::sync::OnceLock<FastMap<u64, u8>> = std::sync::OnceLock::new();
    let classes = CLASSES.get_or_init(|| {
        let Some(path) = std::env::var_os("LARP_OVERLAP_PICKS") else { return FastMap::default() };
        match std::fs::read_to_string(&path) {
            Ok(text) => {
                let classes = classes(&text);
                tracing::info!("overlap probe: the picks of {} programs from {}", classes.len(), path.to_string_lossy());
                classes
            }
            Err(e) => {
                tracing::warn!("overlap probe: LARP_OVERLAP_PICKS={}: {e}; every pick counts as one a lane", path.to_string_lossy());
                FastMap::default()
            }
        }
    });
    classes.get(&key_of(hash)?).copied()
}

/// The first 16 digits of a program's hash (a variant's name goes on behind them).
fn key_of(hash: &str) -> Option<u64> {
    u64::from_str_radix(hash.get(..16)?, 16).ok()
}

/// Lines of a hash and `none`, `draw` or `lane`; any other is left out.
fn classes(text: &str) -> FastMap<u64, u8> {
    let line = |line: &str| {
        let (hash, class) = line.trim().split_once(' ')?;
        let class = match class.trim() {
            "none" => 0,
            "draw" => DRAW_PICKS,
            "lane" => LANE_PICKS,
            _ => return None,
        };
        Some((key_of(hash)?, class))
    };
    text.lines().filter_map(line).collect()
}

/// Whether a barrier's range `sub` (first mip, mips, first slice, slices, first plane, planes; no
/// mips: an index, all with `u32::MAX`) is all of a texture of `shape`.
pub(super) fn all_of(sub: [u32; 6], shape: [u32; 3]) -> bool {
    if sub[1] == 0 {
        return sub[0] == u32::MAX || sub[0] == 0 && shape == [1; 3];
    }
    (0..3).all(|i| sub[2 * i] == 0 && sub[2 * i + 1] >= shape[i])
}

/// Says what of the closed window the next head leaves free, once no list of it is under way (or
/// `now`); on a thread of its own, as it meets some thousand pairs.
fn look(now: bool) {
    let mut closed = lock(&CLOSED);
    if closed.is_empty() || !now && closed.iter().any(|l| l.ran == Ran::NotYet) {
        return;
    }
    let lists = std::mem::take(&mut *closed);
    drop(closed);
    let said = std::thread::Builder::new().name("larp-overlap".into()).spawn(move || match forward::forward(&lists) {
        Some(f) => {
            tracing::info!("overlap forward: {f}");
            f.lines.iter().for_each(|line| tracing::info!("overlap forward list: {line}"));
        }
        None => tracing::info!("overlap forward: no whole frame with a lighting block and the next head in this window ({} lists)", lists.len()),
    });
    if let Err(e) = said {
        tracing::warn!("overlap forward: no thread for it ({e})");
    }
}

/// Whether a window is open; one that has ended sets the next.
fn sampling() -> bool {
    let (now, start) = (now_ms(), WINDOW.load(Ordering::Relaxed));
    if now < start {
        return false;
    }
    if now < start + WINDOW_MS {
        return true;
    }
    WINDOW.store(now + EVERY_MS, Ordering::Relaxed);
    look(true);
    *lock(&CLOSED) = std::mem::take(&mut *lock(&RECENT)).into();
    look(false);
    false
}

/// The lists `runs` of submission `submission` go to host queue `queue`: in a window, each
/// keeps the line it is logged with when it has run ([`landed`]).
pub(super) fn submitted(queue: usize, submission: u64, runs: &[&HostList]) {
    if !on() || !sampling() {
        return;
    }
    let none = PreludeNotes::default();
    let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    for (place, list) in runs.iter().enumerate() {
        let number = NUMBER.fetch_add(1, Ordering::Relaxed);
        let touch = Box::new(Touch::of(&[*list], None, &none, 0));
        let mut meets = String::new();
        for kept in recent.iter() {
            let s = meet(&kept.touch, &touch);
            if !(s.order || s.held) {
                continue;
            }
            let other = s.order && !s.textures && !s.ranges;
            let why: String =
                [(s.textures, 'T'), (s.ranges, 'R'), (s.held, 'H'), (other, 'O')].iter().filter(|w| w.0).map(|w| w.1).collect();
            if !meets.is_empty() {
                meets.push(',');
            }
            meets.push_str(&format!("{}{why}", kept.number));
        }
        let ranges = |m: &super::FastMap<usize, Vec<(usize, usize)>>| m.values().map(Vec::len).sum::<usize>();
        let text = format!(
            "n={number} q={queue} sub={submission} at={place} title={} tex={} texw={} reads={} writes={} held={} rt={}{} \
             flags={} meets=[{meets}]",
            u8::from(list.is_title()),
            touch.textures.len(),
            touch.textures.values().filter(|u| u.write).count(),
            ranges(&touch.reads),
            ranges(&touch.writes),
            touch.held.len(),
            u8::from(touch.rt_read),
            u8::from(touch.rt_write),
            list.picks.load(Ordering::Relaxed),
        );
        let (first, views) = {
            let mut noted = lock(&list.overlap);
            noted.line = Some((number, text));
            (noted.first.clone(), noted.views)
        };
        let bytes = lock(&list.named).iter().map(|(&key, n)| (key, n._copy.host_bytes())).collect();
        if recent.len() >= MOST {
            recent.pop_front();
        }
        let (frame, picks) = (FRAME.load(Ordering::Relaxed), list.picks.load(Ordering::Relaxed));
        recent.push_back(Kept { number, touch, frame, queue, picks, views, first, bytes, ran: Ran::NotYet });
    }
}

/// The card has run `list`: its line, if it was given one.
pub(super) fn landed(list: &HostList) {
    if !on() {
        return;
    }
    let Some((number, text)) = lock(&list.overlap).line.take() else {
        return;
    };
    let ran = match crate::cardzones::span_of(list) {
        Some((first, last, hz, marks)) => {
            tracing::info!("overlap list: {text} t0={first} t1={last} hz={hz} marks=[{marks}]");
            ran(last.saturating_sub(first), hz, &marks)
        }
        None => {
            tracing::info!("overlap list: {text} no-times");
            Ran::Untimed
        }
    };
    if let Some(list) = lock(&RECENT).iter_mut().find(|l| l.number == number) {
        list.ran = ran;
        return;
    }
    if let Some(list) = lock(&CLOSED).iter_mut().find(|l| l.number == number) {
        list.ran = ran;
    }
    look(false);
}

/// Of `ticks` at `hz` a second with `marks` as [`crate::cardzones::span_of`] writes them.
fn ran(ticks: u64, hz: u64, marks: &str) -> Ran {
    let has = |what: &str| marks.split(',').any(|mark| mark.starts_with(what));
    Ran::Ms { ms: ticks as f64 * 1000.0 / hz.max(1) as f64, draws: has("d*") || has("o.draws"), upscaler: has("l.DLSS_upscaling*") }
}
