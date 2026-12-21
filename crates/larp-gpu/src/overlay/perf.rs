//! The performance panel, in a corner of the output: the title's frame rate and frame time over
//! the last second (with the rate frame generation presents at, while it runs, in brackets after
//! the title's) and a graph of the last frames' times, the same pair for the slowest hundredth and
//! thousandth of the last minute's frames and for its longest frame, how busy the card is and what
//! a frame copies, the process's and the card's memory (the card's as use / the limit of the kept
//! textures / budget), what of the card's memory each of the layer's pools holds
//! (`crate::hostmem`), and the host pipelines made and being made. F9 (`larp_hle`'s gameinput)
//! goes through its sizes: small, medium, details (the new panel's three forms, painted by
//! [`super::painted::board`]) and off. Shown from the start with `LARP_PERF_OVERLAY` (`mini`, `1`
//! or `medium`, `full` or `details`). The settings menu, in the middle, shows beside it.
//!
//! `LARP_PANEL_STYLE=classic` (the menu's "Panel style") gives back the panels before: small (one
//! line painted by [`super::painted`]: the rate, the frame time and the 1 % low) and medium (this
//! module's panel, as text); F9 then goes through small, medium and off, and details shows the
//! medium one.
//!
//! Hidden, a present reads one atomic here (and, at most every 50 ms, F9: [`poll_key`]). Shown, each of the title's frames at the host's present
//! notes its time ([`frame`]), and four times a second the panel is made anew from counts kept
//! elsewhere: atomics, the frame line's per-second figures ([`second`]) and the system's memory
//! queries; no lock of the submission path is taken.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// The panel's size: off, small, medium or details (the menu's values, in its order). In the new
/// style these are the panel's minimal, standard and details forms.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Size {
    Off = 0,
    Small = 1,
    Medium = 2,
    Details = 3,
}

impl Size {
    /// The size of the menu's value `n` (its index); any other is off.
    pub fn of(n: u32) -> Size {
        match n {
            1 => Size::Small,
            2 => Size::Medium,
            3 => Size::Details,
            _ => Size::Off,
        }
    }

    /// The size F9 shows after this one: small, medium, details and off in the new style; the
    /// classic one has no details, and goes from medium (or details, set in the menu) to off.
    pub fn next(self, classic: bool) -> Size {
        match self {
            Size::Off => Size::Small,
            Size::Small => Size::Medium,
            Size::Medium if !classic => Size::Details,
            Size::Medium | Size::Details => Size::Off,
        }
    }

    /// The start size `LARP_PERF_OVERLAY` asks for.
    fn asked(value: &str) -> Size {
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" => Size::Off,
            "mini" | "small" => Size::Small,
            "full" | "details" | "2" => Size::Details,
            _ => Size::Medium,
        }
    }
}

/// The size now and the panel's session, as `session << 2 | size`: a session is one more each
/// time the panel shows after being off, so that its history starts anew then but not from size
/// to size. [`UNREAD`] until the environment was read.
static STATE: AtomicU32 = AtomicU32::new(UNREAD);
const UNREAD: u32 = u32::MAX;

/// [`STATE`], read from the environment the first time.
fn state() -> u32 {
    let t = STATE.load(Ordering::Acquire);
    if t != UNREAD {
        return t;
    }
    let start = Size::asked(&std::env::var("LARP_PERF_OVERLAY").unwrap_or_default());
    let _ = STATE.compare_exchange(UNREAD, start as u32, Ordering::AcqRel, Ordering::Acquire);
    STATE.load(Ordering::Acquire)
}

fn size_of_state(t: u32) -> Size {
    Size::of(t & 3)
}

/// The state that shows `to` after `t`: a new session when the panel was off.
fn moved(t: u32, to: Size) -> u32 {
    let session = (t >> 2) + u32::from(size_of_state(t) == Size::Off && to != Size::Off);
    session << 2 | to as u32
}

/// The panel's size now.
pub fn size() -> Size {
    size_of_state(state())
}

/// Whether F9 is held, as last seen.
static HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// F9 seen held or not (by the title's input or by [`poll_key`]): a press shows the next size;
/// with Shift held, it dismisses the slowdown card at the top instead (until another cause comes).
pub fn key(held: bool) {
    if HELD.swap(held, Ordering::AcqRel) != held && held {
        use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
        // SAFETY: a plain query of a key's state.
        if unsafe { GetAsyncKeyState(0x10) } as u16 & 0x8000 != 0 {
            super::painted::card::DISMISS.store(true, Ordering::Relaxed);
            return;
        }
        toggle();
    }
}

/// F9 read while the game's window has the focus, at most every [`POLL_EVERY_MS`]: the title does not
/// poll its input at every moment (at the start, while it loads), and a press then was lost. (A
/// press is held for longer than that, and the queries are system calls: not made at each present.)
fn poll_key() {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1;
    let last = LAST.load(Ordering::Relaxed);
    if last != 0 && now - last < POLL_EVERY_MS {
        return;
    }
    LAST.store(now, Ordering::Relaxed);
    use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};
    let mut pid = 0u32;
    // SAFETY: plain queries of the foreground window and the key's state.
    let ours = unsafe {
        let window = GetForegroundWindow();
        !window.is_invalid() && GetWindowThreadProcessId(window, Some(&mut pid)) != 0 && pid == std::process::id()
    };
    if ours {
        // SAFETY: as above.
        key(unsafe { GetAsyncKeyState(0x78) } as u16 & 0x8000 != 0);
    }
}

/// The time between two readings of F9 by [`poll_key`].
const POLL_EVERY_MS: u64 = 50;

/// The next size ([`Size::next`]): small, medium, details, off, and small again.
pub fn toggle() {
    state();
    // Under the sampler's lock, so that a panel being made as it is hidden
    // is not shown after.
    let _sampler = sampler::lock();
    let t = STATE.load(Ordering::Acquire);
    let now = size_of_state(t).next(super::panels::classic());
    STATE.store(moved(t, now), Ordering::Release);
    if now == Size::Off {
        super::hide_corner();
    }
    super::painted::sized(now);
}

/// Shows the panel at `size` from now on (the settings menu).
pub fn set_size(size: Size) {
    let t = state();
    let _sampler = sampler::lock();
    if size_of_state(t) == size {
        return;
    }
    STATE.store(moved(t, size), Ordering::Release);
    if size == Size::Off {
        super::hide_corner();
    }
    super::painted::sized(size);
}

/// The panel's style changed (the menu): what was drawn in the style left goes, and the next
/// present draws the panel anew in the other, its history started anew.
pub(super) fn restyled() {
    let t = state();
    let mut sampler = sampler::lock();
    *sampler = None;
    super::painted::sized(Size::Off);
    let now = size_of_state(t);
    if now != Size::Off {
        // A new session, at the same size.
        STATE.store(((t >> 2) + 1) << 2 | now as u32, Ordering::Release);
    }
}

/// The panel's session in the state `t` ([`STATE`]).
fn session(t: u32) -> u32 {
    t >> 2
}

/// Frame generation now: frames shown for each of the title's (0: off), its name, and whether it
/// is AMD's (one added to each).
pub(super) fn generation() -> (u32, &'static str, bool) {
    if crate::slfg::live() {
        let n = crate::slfg::shown_per_frame();
        return if n > 1 { (n, "DLSS", false) } else { (0, "", false) };
    }
    match crate::dlssfg::running() {
        Some(g) => (
            crate::dlssfg::generated_each() + 1,
            g.name(),
            matches!(g, crate::dlssfg::Generator::Fsr | crate::dlssfg::Generator::Ditto),
        ),
        None => (0, "", false),
    }
}

/// Swap chain presents so far, on either path (the title's frames, and
/// frame generation's own with them).
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// A swap chain present was made.
pub(crate) fn presented() {
    PRESENTS.fetch_add(1, Ordering::Relaxed);
}

/// Additional swap chain presents made by a frame generator (such as
/// Streamline DLSS-G) on top of the title's own present.
pub(crate) fn presented_more(count: u64) {
    add_generated(&PRESENTS, count);
}

fn add_generated(counter: &AtomicU64, count: u64) {
    if count > 0 {
        counter.fetch_add(count, Ordering::Relaxed);
    }
}

/// The presents counted so far.
#[cfg(test)]
pub(crate) fn presents() -> u64 {
    PRESENTS.load(Ordering::Relaxed)
}

/// The frame line's figures of its last second, as f32 bits (NaN before
/// the first): the card's busy share in percent (NaN too while it is not
/// known), and the megabytes of title memory a frame copied.
static BUSY: AtomicU32 = AtomicU32::new(u32::MAX);
static COPIED: AtomicU32 = AtomicU32::new(u32::MAX);
/// The same second's draws and dispatches a frame, the submission thread's ms a frame preparing
/// and waiting for the card, and the draws a frame dropped for want of a host pipeline (f32 bits,
/// NaN before the first).
static DRAWS: AtomicU32 = AtomicU32::new(u32::MAX);
static SUBMIT_MS: AtomicU32 = AtomicU32::new(u32::MAX);
static CARD_WAIT_MS: AtomicU32 = AtomicU32::new(u32::MAX);
static DROPPED: AtomicU32 = AtomicU32::new(u32::MAX);

/// What the frame line counted of its last second (`host`'s meter), each a frame's.
pub(crate) struct Second {
    /// The card's busy share in percent, while it is known.
    pub(crate) busy: Option<f64>,
    /// Megabytes of title memory copied.
    pub(crate) copied_mb: f64,
    /// Draws and dispatches.
    pub(crate) draws: f64,
    /// The submission thread's ms preparing, and waiting for the card.
    pub(crate) submit_ms: f64,
    pub(crate) card_wait_ms: f64,
    /// Draws and dispatches dropped for want of a host pipeline.
    pub(crate) dropped: f64,
}

/// The frame line's figures of the second just counted: six atomic stores, whether a panel shows
/// or not.
pub(crate) fn second(s: Second) {
    let put = |at: &AtomicU32, v: f64| at.store((v as f32).to_bits(), Ordering::Relaxed);
    put(&BUSY, s.busy.unwrap_or(f64::NAN));
    put(&COPIED, s.copied_mb);
    put(&DRAWS, s.draws);
    put(&SUBMIT_MS, s.submit_ms);
    put(&CARD_WAIT_MS, s.card_wait_ms);
    put(&DROPPED, s.dropped);
}

/// The frame line's last second as [`Second`] gives it (NaN for what is not known yet): busy %,
/// copied MB, draws, submission ms preparing and waiting, dropped draws.
pub(super) fn last_second() -> [f32; 6] {
    [&BUSY, &COPIED, &DRAWS, &SUBMIT_MS, &CARD_WAIT_MS, &DROPPED].map(|v| f32::from_bits(v.load(Ordering::Relaxed)))
}

pub(crate) use sampler::frame;

/// Frame times (ms) for the 1% low, 0.1% low, and longest frame. Both F9
/// panels use the mean duration of the slowest fraction of title frames.
pub(super) fn frame_lows(times: impl ExactSizeIterator<Item = f32>) -> Option<[f32; 3]> {
    let count = times.len();
    if count < 100 {
        return None;
    }
    let mut samples: Vec<_> = times.collect();
    let one = count.div_ceil(100);
    let tenth = count.div_ceil(1000);
    let descending = |a: &f32, b: &f32| b.total_cmp(a);
    samples.select_nth_unstable_by(one - 1, descending);
    let tail = &mut samples[..one];
    tail.sort_unstable_by(descending);
    Some([tail.iter().sum::<f32>() / one as f32, tail[..tenth].iter().sum::<f32>() / tenth as f32, tail[0]])
}

#[cfg(test)]
#[test]
fn f9_goes_through_the_sizes_of_its_style() {
    let cycle = |classic: bool| {
        let mut s = Size::Off;
        (0..8)
            .map(|_| {
                s = s.next(classic);
                s
            })
            .collect::<Vec<_>>()
    };
    use Size::*;
    assert_eq!(cycle(false), [Small, Medium, Details, Off, Small, Medium, Details, Off]);
    assert_eq!(cycle(true), [Small, Medium, Off, Small, Medium, Off, Small, Medium]);
    // Details set in the menu in the classic style: the next press hides it.
    assert_eq!(Details.next(true), Off);
    // The menu's values are the sizes' indexes.
    for n in 0..4 {
        assert_eq!(Size::of(n) as u32, n);
    }
    assert_eq!(Size::of(7), Off);
    for (asked, size) in [("", Off), ("0", Off), (" OFF ", Off), ("mini", Small), ("1", Medium), ("medium", Medium), ("full", Details), ("details", Details), ("yes", Medium)] {
        assert_eq!(Size::asked(asked), size, "{asked:?}");
    }
}

#[cfg(test)]
#[test]
fn a_session_begins_only_when_the_panel_shows_after_being_off() {
    let start = Size::Off as u32;
    let small = moved(start, Size::Small);
    assert_eq!((size_of_state(small), session(small)), (Size::Small, 1));
    let medium = moved(small, Size::Medium);
    assert_eq!((size_of_state(medium), session(medium)), (Size::Medium, 1), "same session from size to size");
    let off = moved(medium, Size::Off);
    assert_eq!((size_of_state(off), session(off)), (Size::Off, 1));
    let again = moved(off, Size::Details);
    assert_eq!((size_of_state(again), session(again)), (Size::Details, 2));
}

#[cfg(test)]
#[test]
fn frame_lows_match_the_sorted_tail_across_cutoffs_and_ties() {
    for n in [0usize, 99, 100, 101, 200, 999, 1000, 1001, 3600] {
        let mut times: Vec<_> = (0..n).map(|i| (i * 37 % 53 + 5) as f32).collect();
        let got = frame_lows(times.iter().copied());
        if n < 100 {
            assert_eq!(got, None);
            continue;
        }
        times.sort_by(|a, b| b.total_cmp(a));
        let mean = |k: usize| times[..k].iter().sum::<f32>() / k as f32;
        assert_eq!(got, Some([mean(n.div_ceil(100)), mean(n.div_ceil(1000)), times[0]]));
    }
}

mod sampler {
    use std::collections::VecDeque;
    use std::sync::{Mutex, MutexGuard};
    use std::time::{Duration, Instant};

    use super::super::{Band, Panel, Row, Span, Tone};
    use crate::hostmem::{Place, Pool};
    use super::{BUSY, COPIED, Ordering, PRESENTS, STATE, Size, session, size_of_state, state};

    /// The panel's width in characters with English labels: its values are
    /// laid against it, and [`Panel::fit`] widens the panel when a
    /// translated label needs more. The graph has a bar for each three
    /// pixels of the width before scaling ([`graph`] frames).
    const COLUMNS: u16 = 30;
    /// The frames the graph has bars for at a panel `columns` wide.
    fn graph(columns: u16) -> usize {
        usize::from(columns) * 4
    }
    /// How often the panel is made anew.
    const REFRESH: Duration = Duration::from_millis(250);
    /// The frames the rate and the time are of: the last second's.
    const RATE_OVER_MS: f32 = 1000.0;
    /// The frames the lows and the longest frame are of: the last minute's.
    const LOWS_OVER_MS: f32 = 60_000.0;
    /// The samples of the presents' count the presented rate is over (the
    /// last second's, at [`REFRESH`]).
    const PRESENT_SAMPLES: usize = 5;

    /// What the panel is made from, kept while it shows.
    pub(super) struct Sampler {
        /// The [`session`] it was started in: shown again, it starts anew.
        session: u32,
        last: Instant,
        /// The last frames' times, milliseconds, oldest first.
        times: VecDeque<f32>,
        /// The times of the last [`LOWS_OVER_MS`] of frames, oldest first,
        /// and their sum.
        minute: VecDeque<f32>,
        minute_ms: f32,
        refreshed: Option<Instant>,
        /// The presents' count at the last refreshes, oldest first.
        presents: VecDeque<(Instant, u64)>,
        /// The widest the panel was made while it shows: it does not
        /// narrow again as a row comes and goes or a figure loses a digit,
        /// which would move every value at the refresh.
        columns: u16,
    }

    static SAMPLER: Mutex<Option<Sampler>> = Mutex::new(None);

    pub(super) fn lock() -> MutexGuard<'static, Option<Sampler>> {
        SAMPLER.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// One of the title's frames reached the host's present (on either
    /// path).
    pub(crate) fn frame() {
        super::poll_key();
        // The card at the top looks on a thread of its own (one atomic load after the first).
        super::super::painted::start_card();
        let t = state();
        let size = size_of_state(t);
        if size == Size::Off {
            return;
        }
        let classic = super::super::panels::classic();
        if !classic || size == Size::Small {
            // (The new panel's forms and the classic small one are painted: their record is
            // `painted`'s.)
            super::super::painted::frame(PRESENTS.load(Ordering::Relaxed));
            return;
        }
        let mut held = lock();
        let t = STATE.load(Ordering::Acquire);
        if !matches!(size_of_state(t), Size::Medium | Size::Details) || !super::super::panels::classic() {
            return;
        }
        let now = Instant::now();
        if held.as_ref().is_none_or(|s| s.session != session(t)) {
            *held = Some(Sampler {
                session: session(t),
                last: now,
                times: VecDeque::with_capacity(graph(COLUMNS) + 1),
                minute: VecDeque::new(),
                minute_ms: 0.0,
                refreshed: None,
                presents: VecDeque::with_capacity(PRESENT_SAMPLES + 1),
                columns: COLUMNS,
            });
        }
        let s = held.as_mut().expect("made above");
        if s.refreshed.is_some() {
            let ms = now.duration_since(s.last).as_secs_f32() * 1000.0;
            s.times.push_back(ms);
            while s.times.len() > graph(s.columns) {
                s.times.pop_front();
            }
            s.minute.push_back(ms);
            s.minute_ms += ms;
            while s.minute.len() > 1 && s.minute_ms - s.minute[0] >= LOWS_OVER_MS {
                s.minute_ms -= s.minute.pop_front().unwrap_or(0.0);
            }
        }
        s.last = now;
        if s.refreshed.is_some_and(|at| now.duration_since(at) < REFRESH) {
            return;
        }
        s.refreshed = Some(now);
        s.presents.push_back((now, PRESENTS.load(Ordering::Relaxed)));
        if s.presents.len() > PRESENT_SAMPLES {
            s.presents.pop_front();
        }
        let panel = s.panel().fit(s.columns);
        s.columns = panel.columns;
        super::super::show_in_corner(panel);
    }

    fn span(column: u16, text: impl Into<String>, tone: Tone) -> Span {
        Span {
            column,
            text: text.into(),
            tone,
        }
    }

    /// A span that ends at the panel's right edge.
    fn right(text: impl Into<String>, tone: Tone) -> Span {
        let text = text.into();
        span(COLUMNS.saturating_sub(larp_core::i18n::display_width(&text) as u16), text, tone)
    }

    /// A row of a label at the left and its value at the right.
    fn line(label: &str, value: impl Into<String>, tone: Tone) -> Row {
        Row {
            band: Band::Plain,
            spans: vec![span(0, label, Tone::Dim), right(value, tone)],
        }
    }

    /// A frame time as the rate it makes and itself, in the columns every
    /// such row shares: "<rate> fps  <time> ms", the time with a decimal
    /// under 100 ms.
    fn rate_and_time(ms: f32) -> String {
        let time = if ms < 99.95 { format!("{ms:.1}") } else { format!("{ms:.0}") };
        format!("{:>3.0} fps {time:>6} ms", 1000.0 / ms.max(0.001))
    }

    fn gb(bytes: u64) -> f64 {
        bytes as f64 / f64::from(1u32 << 30)
    }

    /// A size as the pools' rows give it: GB with a decimal from 1 GB on,
    /// else MB.
    fn size(bytes: u64) -> String {
        if bytes >= 1 << 30 { format!("{:.1} GB", gb(bytes)) } else { format!("{} MB", bytes >> 20) }
    }

    /// A pool's colour, distinct from the others' on the panel's dark
    /// ground.
    fn colour(pool: Pool) -> [u8; 3] {
        match pool {
            Pool::Streamed => [86, 156, 255],
            Pool::Textures => [255, 146, 72],
            Pool::Copies => [96, 206, 124],
            Pool::FedHeap => [236, 206, 76],
            Pool::Geometry => [184, 124, 255],
            Pool::RayTracing => [255, 98, 124],
            Pool::Bind => [80, 214, 214],
            Pool::FrameGen => [244, 124, 206],
            Pool::Sharpen => [140, 232, 176],
            Pool::Upload => [168, 196, 92],
            Pool::ReadBack => [204, 164, 126],
            Pool::Diagnostics => [164, 164, 196],
            Pool::AliasPool => [226, 232, 120],
            Pool::Display => [196, 92, 88],
        }
    }

    /// The rate frame generation presents at, in the head.
    const GENERATED: [u8; 3] = [132, 204, 148];

    /// The free space of the layer's heaps, what is under [`ROW_LEAST`]
    /// together, and the card's memory no pool names.
    const FREE: [u8; 3] = [112, 132, 162];
    const OTHER: [u8; 3] = [136, 140, 150];
    const UNNAMED: [u8; 3] = [84, 92, 110];

    /// A pool with less than this on the card has no row of its own.
    const ROW_LEAST: u64 = 64 << 20;

    /// The card's memory by the layer's pools, under the `VRAM` row: a bar
    /// of the pools and the free space of the layer's heaps stacked,
    /// largest first, and the memory no pool names after them, on a scale
    /// whose whole width is the larger of `budget` and `used` (or of what
    /// the pools hold), with a mark at the budget; then, largest first, a
    /// row for each of these of [`ROW_LEAST`] or more, its name in its
    /// colour and its size, with a bar of its share of the same scale
    /// under it; the smaller ones, whatever they are, in one row.
    fn memory(rows: &mut Vec<Row>, budget: u64, used: u64) {
        let a = crate::hostmem::now();
        let mut parts: Vec<(&str, u64, [u8; 3])> =
            a.largest(Place::Card).into_iter().map(|(p, bytes)| (p.name(), bytes, colour(p))).collect();
        if a.free[Place::Card as usize] > 0 {
            parts.push((larp_core::i18n::text("perf.heaps_free"), a.free[Place::Card as usize], FREE));
        }
        parts.sort_by_key(|&(_, bytes, _)| std::cmp::Reverse(bytes));
        let named = a.total(Place::Card);
        let unnamed = used.saturating_sub(named);
        let scale = budget.max(used).max(named).max(1);
        let share = |bytes: u64| (u128::from(bytes) * u128::from(u16::MAX) / u128::from(scale)) as u16;
        let meter = |parts: Vec<(u16, [u8; 3])>, mark: Option<u16>, thick: u8| Row {
            band: Band::Meter { parts, mark, thick },
            spans: Vec::new(),
        };
        let stacked = parts.iter().map(|&(_, bytes, c)| (share(bytes), c)).chain([(share(unnamed), UNNAMED)]).collect();
        rows.push(meter(stacked, Some(share(budget)), 4));
        if unnamed > 0 {
            let at = parts.iter().position(|p| p.1 < unnamed).unwrap_or(parts.len());
            parts.insert(at, (larp_core::i18n::text("perf.unnamed_vram"), unnamed, UNNAMED));
        }
        let small: u64 = parts.iter().filter(|p| p.1 < ROW_LEAST).map(|p| p.1).sum();
        parts.retain(|p| p.1 >= ROW_LEAST);
        if small > 0 {
            parts.push((larp_core::i18n::text("perf.smaller_pools"), small, OTHER));
        }
        for (name, bytes, c) in parts {
            // The remainder's name in the panel's dim tone: its colour is
            // dimmer, as its bar's place is.
            let tone = if c == UNNAMED { Tone::Dim } else { Tone::Rgb(c) };
            let spans = vec![span(0, name, tone), right(size(bytes), Tone::Text)];
            rows.push(Row { band: Band::Plain, spans });
            rows.push(meter(vec![(share(bytes), c)], None, 2));
        }
    }

    impl Sampler {
        fn panel(&self) -> Panel {
            // The title's frames: the last second's rate, large, and its
            // frame time; after the rate, in brackets, what the swap chain
            // was given while frame generation runs.
            let (mut n, mut sum) = (0u32, 0.0f32);
            for &ms in self.times.iter().rev() {
                if sum >= RATE_OVER_MS {
                    break;
                }
                (n, sum) = (n + 1, sum + ms);
            }
            let (each, _, _) = super::generation();
            let shown = match (self.presents.front(), self.presents.back()) {
                (Some(&(t0, c0)), Some(&(t1, c1))) if each > 1 && t1 > t0 => {
                    Some((c1 - c0) as f64 / t1.duration_since(t0).as_secs_f64())
                }
                _ => None,
            };
            let longest = self.times.iter().copied().fold(0.0f32, f32::max);
            let mut head = Vec::new();
            if n > 0 {
                let rate = format!("{:.0}", n as f32 * 1000.0 / sum);
                let mut after = rate.chars().count() as u16 * 2 + 1;
                head.push(span(0, rate, Tone::Heading));
                if let Some(shown) = shown {
                    let shown = format!("({shown:.0})");
                    let width = shown.chars().count() as u16;
                    head.push(span(after, shown, Tone::Rgb(GENERATED)));
                    after += width + 1;
                }
                head.push(span(after, "fps", Tone::Dim));
                head.push(right(format!("{:.1} ms", sum / n as f32), Tone::Value));
            } else {
                head.push(span(0, "-", Tone::Dim));
                head.push(span(3, "fps", Tone::Dim));
            }
            let mut rows = vec![Row { band: Band::Head, spans: head }];
            // The frames' times, a bar each, the top of the graph the
            // longest (at least 33.3 ms, a frame at 30 fps); one more than
            // half again as long as the median is a hitch.
            let mut sorted: Vec<f32> = self.times.iter().copied().collect();
            sorted.sort_by(f32::total_cmp);
            let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
            let top = longest.max(1000.0 / 30.0);
            let bars = self
                .times
                .iter()
                .map(|&ms| {
                    let tone = if ms > 1.5 * median { Tone::Fixed } else { Tone::Value };
                    ((ms / top * 255.0).clamp(0.0, 255.0) as u8, tone)
                })
                .collect();
            rows.push(Row {
                band: Band::Bars(bars),
                spans: Vec::new(),
            });
            // The last minute's frames: the slowest hundredth and the
            // slowest thousandth of them, each as the mean of those
            // frames' times (at least one frame), and the longest.
            if let Some([one, tenth, longest]) = super::frame_lows(self.minute.iter().copied()) {
                rows.push(line(larp_core::i18n::text("perf.1pct_low"), rate_and_time(one), Tone::Value));
                rows.push(line(larp_core::i18n::text("perf.01pct_low"), rate_and_time(tenth), Tone::Value));
                rows.push(line(larp_core::i18n::text("perf.longest"), rate_and_time(longest), Tone::Dim));
            } else {
                for key in ["perf.1pct_low", "perf.01pct_low", "perf.longest"] {
                    rows.push(line(larp_core::i18n::text(key), "-", Tone::Dim));
                }
            }
            // The card's last second, from the frame line.
            let [busy, copied] =
                [&BUSY, &COPIED].map(|v| f32::from_bits(v.load(Ordering::Relaxed)));
            if !copied.is_nan() {
                let busy = if busy.is_nan() {
                    "-".to_owned()
                } else {
                    format!("{busy:.0}%")
                };
                rows.push(line(
                    "GPU",
                    format!("{busy}  {copied:.0} MB/frame"),
                    Tone::Value,
                ));
            }
            // Memory: the process's committed private memory, labelled
            // Commit, not RAM: it counts pages committed whether in the PC's
            // physical memory or not, so it reads above the resident figure
            // (`crate::host::private_bytes`: one counter, no walk of the
            // working set on the present thread); the card's own memory in
            // use, the target the layer aims to stay under
            // (`crate::cardmem`) and the budget, then that memory by the
            // layer's pools ([`memory`]); and the PC's memory shared with
            // the card once it is used.
            rows.push(line("Commit", format!("{:.1} GB", gb(crate::host::private_bytes())), Tone::Value));
            if let Some(g) = crate::host::host().and_then(|h| h.video_memory_groups()) {
                let over = |group: [u64; 4]| if group[1] > group[0] { Tone::Fixed } else { Tone::Value };
                let target = crate::cardmem::figures().map_or(g[0][0], |f| f.target());
                rows.push(line("VRAM", format!("{:.1} / {:.1} / {:.1} GB", gb(g[0][1]), gb(target), gb(g[0][0])), over(g[0])));
                memory(&mut rows, g[0][0], g[0][1]);
                if g[1][1] >= 1 << 29 {
                    rows.push(line(
                        larp_core::i18n::text("perf.shared"),
                        format!("{:.1} / {:.1} GB", gb(g[1][1]), gb(g[1][0])),
                        over(g[1]),
                    ));
                }
            }
            // Host pipelines made and loaded so far; and, while any is being
            // made, those being made now and those queued behind them (the
            // queue's count holds both).
            let [made, loaded, making, waiting] = crate::pipeline::host_counts();
            rows.push(line(larp_core::i18n::text("perf.pipelines"), format!("{}", made + loaded), Tone::Value));
            if waiting > 0 {
                let queued = waiting.saturating_sub(making);
                rows.push(line(
                    larp_core::i18n::text("perf.compiling"),
                    larp_core::i18n::format("perf.compiling_detail", &[&making, &queued]),
                    Tone::Fixed,
                ));
            }
            Panel { columns: COLUMNS, rows }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presented_more_tracks_generated_swapchain_presents() {
        let counter = AtomicU64::new(1);
        add_generated(&counter, 0);
        assert_eq!(counter.load(Ordering::Relaxed), 1);
        add_generated(&counter, 2);
        assert_eq!(counter.load(Ordering::Relaxed), 1 + 2);
    }
}
