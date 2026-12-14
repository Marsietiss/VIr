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

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{HostList, PreludeNotes, Touch, meet, now_ms};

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

/// `LARP_OVERLAP_PROBE`, with the card's times on: read once.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_OVERLAP_PROBE") && crate::cardzones::times();
        if on {
            tracing::info!(
                "overlap probe (LARP_OVERLAP_PROBE=1): every {EVERY_MS} ms, for {WINDOW_MS} ms, a line for each host list \
                 with what it touches, the earlier lists it meets and the card's time for it"
            );
        }
        on
    })
}

/// When the window now open, or the next one, began (ms of [`now_ms`]).
static WINDOW: AtomicU64 = AtomicU64::new(2000);
static NUMBER: AtomicU64 = AtomicU64::new(0);

struct Kept {
    number: u64,
    touch: Box<Touch>,
}

static RECENT: Mutex<VecDeque<Kept>> = Mutex::new(VecDeque::new());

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
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).clear();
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
        *list.overlap.lock().unwrap_or_else(|e| e.into_inner()) = Some(text);
        if recent.len() >= MOST {
            recent.pop_front();
        }
        recent.push_back(Kept { number, touch });
    }
}

/// The card has run `list`: its line, if it was given one.
pub(super) fn landed(list: &HostList) {
    if !on() {
        return;
    }
    let Some(text) = list.overlap.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    match crate::cardzones::span_of(list) {
        Some((first, last, hz, marks)) => tracing::info!("overlap list: {text} t0={first} t1={last} hz={hz} marks=[{marks}]"),
        None => tracing::info!("overlap list: {text} no-times"),
    }
}
