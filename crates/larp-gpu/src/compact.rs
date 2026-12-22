//! The switches of the video-memory heap compaction (port of
//! larpcity/larp#5691 and #5692 and of vfrcp's fixes to them), and its one
//! line every few seconds.
//!
//! Each part has a switch of its own, off unless set, read once; with it off
//! the part's path is the one there was:
//!
//! * `LARP_TEX_COMPACT`: the streamed textures' heaps (`crate::mips`
//!   `compact`), and their smaller heaps on a card under 10 GiB
//!   (`crate::texheap::block_for`; `LARP_TEX_BLOCK_MB` still wins).
//! * `LARP_CHUNK_COMPACT`: the buffers' heaps: the chunks of streamed
//!   geometry (`crate::sparse`), and the smaller buffer heaps on a card under
//!   10 GiB (`crate::heaps`; `LARP_CARD_HEAP_MB` still wins).
//! * `LARP_ELASTIC_BUDGET`: the title's pool budget set for a card under
//!   10 GiB has a floor and follows the demand (`crate::pager`).
//!
//! * `LARP_TEX_COMPACT_BUDGET_US` (off unless set; live, `tex_compact_budget_us`):
//!   how long the streamed textures' looks may keep the thread that submits a
//!   title frame ([`time_for_a_look`]).
//! * `LARP_RAM_TEX_HEAP_COMPACT` (off unless set; live, `tex_heap_compact`): the streamed textures'
//!   heaps are emptied whole instead, within its own time a frame (`crate::mips` `drain`); with or
//!   without `LARP_TEX_COMPACT`.
//!
//! None changes a picture by design: what is moved is copied whole before
//! anything reads it at its new place. The streaming pressure, which thins
//! textures, is apart (`LARP_STREAM_PRESSURE`, `crate::cardmem`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

fn read(cell: &'static OnceLock<bool>, name: &str) -> bool {
    *cell.get_or_init(|| larp_core::switch::on(name))
}

/// `LARP_TEX_COMPACT` (read once).
pub(crate) fn textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read(&ON, "LARP_TEX_COMPACT")
}

/// `LARP_CHUNK_COMPACT` (read once).
pub(crate) fn chunks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read(&ON, "LARP_CHUNK_COMPACT")
}

/// `LARP_ELASTIC_BUDGET` (read once).
pub(crate) fn elastic() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read(&ON, "LARP_ELASTIC_BUDGET")
}

const BUDGET: &str = "LARP_TEX_COMPACT_BUDGET_US";
static BUDGET_US: crate::texdrain::Live = crate::texdrain::Live::new();

fn budget_at_launch() -> u64 {
    match crate::texdrain::budget_of(std::env::var(BUDGET).ok().as_deref()) {
        Ok(0) => 0,
        Ok(us) => {
            tracing::info!(
                "{BUDGET}={us}: a look of the textures' compaction stops past {us} us a frame and goes on in the next \
                 ({NEAR_BUDGET} times that while the card is past its target)"
            );
            us
        }
        Err(wants) => {
            tracing::warn!("{BUDGET} wants {wants}: no budget");
            0
        }
    }
}

/// `LARP_TEX_COMPACT_BUDGET_US` in force, in microseconds (0, the default: no budget). A test override
/// is per thread.
fn budget_us() -> u64 {
    #[cfg(test)]
    if let Some(value) = larp_core::switch::override_raw(BUDGET) {
        return crate::texdrain::budget_of(value.as_deref()).unwrap_or(0);
    }
    BUDGET_US.get(budget_at_launch)
}

/// The control port's `tex_compact_budget_us`: the budget from the next look on, 0 for none; the one
/// before.
pub fn set_tex_compact_budget_live(us: u64) -> Result<u64, String> {
    if us > crate::texdrain::MOST_US {
        return Err(format!("tex_compact_budget_us: at most {}", crate::texdrain::MOST_US));
    }
    Ok(BUDGET_US.set(us, budget_at_launch))
}

/// The budget is this many times as long while the card is past its target (`crate::cardmem`): what is
/// stranded in sparse heaps is then what the streaming has to thin textures for.
const NEAR_BUDGET: u64 = 4;

/// What the looks took in the title frame under way.
#[derive(Clone, Copy, Debug, Default)]
struct Frame {
    number: u64,
    began: Option<Instant>,
    used_ns: u64,
}

impl Frame {
    /// A frame is over after this long with no present (a load's submissions must not wait for one).
    const LONGEST: Duration = Duration::from_millis(100);

    /// What is left of `budget_ns` for a look at `now`, in title frame `number`. (A frame's first look
    /// has all of it.)
    fn left(&mut self, number: u64, now: Instant, budget_ns: u64) -> Option<Duration> {
        let over = self.began.is_none_or(|b| now.saturating_duration_since(b) >= Self::LONGEST);
        if self.number != number || over {
            *self = Frame { number, began: Some(now), used_ns: 0 };
        }
        (self.used_ns < budget_ns).then(|| Duration::from_nanos(budget_ns - self.used_ns))
    }
}

static FRAME: Mutex<Frame> = Mutex::new(Frame { number: 0, began: None, used_ns: 0 });

/// How long a look may take.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Time {
    /// No budget: a whole look.
    All,
    /// Until it is used; the next look goes on.
    Within(Duration),
}

/// The time for a look of the textures' compaction now; `None`: the frame's is used.
pub(crate) fn time_for_a_look() -> Option<Time> {
    let budget = budget_us();
    if budget == 0 {
        return Some(Time::All);
    }
    let over = crate::cardmem::last_figures().is_some_and(|f| f.used > f.target());
    let ns = budget * 1_000 * if over { NEAR_BUDGET } else { 1 };
    let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
    frame.left(crate::frame::current(), Instant::now(), ns).map(Time::Within)
}

const DRAIN: &str = "LARP_RAM_TEX_HEAP_COMPACT";
static DRAIN_US: crate::texdrain::Live = crate::texdrain::Live::new();
/// `LARP_RAM_TEX_HEAP_COMPACT=1`: the microseconds a frame.
const DRAIN_STOCK_US: u64 = 200;

/// What a value of `LARP_RAM_TEX_HEAP_COMPACT` says, in microseconds a frame (0: off).
fn drain_of(value: Option<&str>) -> Result<u64, String> {
    match value.map(str::trim) {
        Some("1" | "on") => Ok(DRAIN_STOCK_US),
        Some("off") => Ok(0),
        value => crate::texdrain::budget_of(value),
    }
}

fn drain_at_launch() -> u64 {
    match drain_of(std::env::var(DRAIN).ok().as_deref()) {
        Ok(0) => 0,
        Ok(us) => {
            tracing::info!("{DRAIN}: the streamed textures' heaps a pool could do without are emptied whole, {us} us a frame");
            us
        }
        Err(wants) => {
            tracing::warn!("{DRAIN} wants 1 ({DRAIN_STOCK_US} us) or {wants}: off");
            0
        }
    }
}

/// `LARP_RAM_TEX_HEAP_COMPACT` in force, in microseconds a frame (0, the default: off); with
/// `LARP_VRAM_GOV` at least what the card memory's tier gives it (`crate::cardmem::governor`).
fn drain_us() -> u64 {
    crate::cardmem::governor::compact_us(DRAIN_US.get(drain_at_launch))
}

/// Whether they are emptied by the switch itself, whatever the card memory's tier.
pub(crate) fn drain_own() -> bool {
    DRAIN_US.get(drain_at_launch) != 0
}

/// Whether the textures' heaps are emptied whole (`crate::mips` `drain`).
pub(crate) fn drain_on() -> bool {
    drain_us() != 0
}

/// The control port's `tex_heap_compact`: the microseconds a frame from the next submission on, 1 for
/// [`DRAIN_STOCK_US`], 0 for off; what it was and what it is.
pub fn set_tex_heap_compact_live(us: u64) -> Result<(u64, u64), String> {
    if us > crate::texdrain::MOST_US {
        return Err(format!("tex_heap_compact: at most {}", crate::texdrain::MOST_US));
    }
    let now = if us == 1 { DRAIN_STOCK_US } else { us };
    let was = DRAIN_US.set(now, drain_at_launch);
    if now == 0 && was != 0 {
        crate::mips::drain_off();
    }
    Ok((was, now))
}

static DRAIN_FRAME: Mutex<Frame> = Mutex::new(Frame { number: 0, began: None, used_ns: 0 });
/// The steps since the start: how many, and their time; the frames' longest sum is the switch's, but for
/// one piece of the work.
static DRAIN_STEPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The longest step: its time, the cycles its thread was on a core in it (the rest it waited or was set
/// aside), and the longest piece of its work.
#[derive(Clone, Copy, Debug, Default)]
struct Longest {
    took: Duration,
    cycles: u64,
    piece: (Duration, &'static str),
}

impl Longest {
    const NEW: Longest = Longest { took: Duration::ZERO, cycles: 0, piece: (Duration::ZERO, "") };

    fn text(&self) -> String {
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        if self.took.is_zero() {
            return "0.00 ms".into();
        }
        let on_core = ms(crate::coretime::time(self.cycles));
        format!("{:.2} ms ({on_core:.2} on a core; {:.2} of it {})", ms(self.took), ms(self.piece.0), self.piece.1)
    }
}

/// Since the start, and since the last line.
static DRAIN_LONGEST: Mutex<[Longest; 2]> = Mutex::new([Longest::NEW; 2]);

/// The time a step has now; `None`: the frame's is used.
pub(crate) fn drain_time() -> Option<Duration> {
    let mut frame = DRAIN_FRAME.lock().unwrap_or_else(|e| e.into_inner());
    frame.left(crate::frame::current(), Instant::now(), drain_us() * 1_000)
}

/// A step took `took`; `worked`: it did more than look at the pools. For the line: the cycles of it on a
/// core, and its longest piece.
pub(crate) fn drain_spent(took: Duration, worked: bool, cycles: u64, piece: (Duration, &'static str)) {
    let ns = took.as_nanos() as u64;
    DRAIN_FRAME.lock().unwrap_or_else(|e| e.into_inner()).used_ns += ns;
    if !worked {
        return;
    }
    DRAIN_STEPS[0].fetch_add(1, Relaxed);
    DRAIN_STEPS[1].fetch_add(ns, Relaxed);
    for longest in &mut *DRAIN_LONGEST.lock().unwrap_or_else(|e| e.into_inner()) {
        if took > longest.took {
            *longest = Longest { took, cycles, piece };
        }
    }
    crate::cardmem::governor::compacted(ns);
}

/// What `LARP_RAM_TEX_HEAP_COMPACT` did since the start, for its line and the card memory lines; empty
/// if it never did anything and is off. Passes over the heaps.
pub(crate) fn drain_text() -> String {
    let [moved, bytes, dropped, emptied, refused, blocked, blocked_bytes] = crate::mips::drained();
    let [places, place_us, unused] = crate::mips::beside();
    let [steps, ns] = DRAIN_STEPS.each_ref().map(|c| c.load(Relaxed));
    let [longest, _] = *DRAIN_LONGEST.lock().unwrap_or_else(|e| e.into_inner());
    let us = drain_us();
    if us == 0 && steps == 0 {
        return format!("heaps emptied whole: off ({DRAIN})");
    }
    let (mb, ms) = (|b: u64| b >> 20, |ns: u64| ns as f64 / 1e6);
    let (gone, kept) = (crate::texheap::heaps_gone(), crate::texheap::empty_heaps());
    format!(
        "heaps emptied whole ({DRAIN}={us} us a frame): {} MB given back ({gone} heaps gone empty, {kept} of them or as many wait \
         empty for the next textures), the longest step {} ({steps} steps, {:.1} ms in all); beside them {places} places made, the \
         longest {:.2} ms, {unused} not used; {moved} textures moved ({} MB), \
         {dropped} kept ones dropped, {emptied} heaps gone through, {refused} given up for want of room; at the last walk \
         {blocked} passed over for {} MB that could not be moved",
        mb(gone.saturating_sub(kept) * crate::texheap::block()),
        longest.text(),
        ms(ns),
        place_us as f64 / 1e3,
        mb(bytes),
        mb(blocked_bytes),
    )
}

/// Its own line: every [`DRAIN_EVERY`] at most, and only where textures were moved since the last.
fn drain_line(now: Instant) {
    const DRAIN_EVERY: Duration = Duration::from_secs(10);
    static LAST: Mutex<(Option<Instant>, u64)> = Mutex::new((None, 0));
    let Ok(mut last) = LAST.try_lock() else { return };
    let moved = crate::mips::drained()[0];
    if moved == last.1 || last.0.is_some_and(|at| now.duration_since(at) < DRAIN_EVERY) {
        return;
    }
    *last = (Some(now), moved);
    let since = std::mem::replace(&mut DRAIN_LONGEST.lock().unwrap_or_else(|e| e.into_inner())[1], Longest::NEW);
    tracing::info!("streamed textures' {}; the longest step since the last line {}", drain_text(), since.text());
}

/// Since the start: looks cut short by the frame's time, and those gone through to their end.
static CUT: AtomicU64 = AtomicU64::new(0);
static THROUGH: AtomicU64 = AtomicU64::new(0);

/// A look within a time took `took`; `cut`: it stopped for the time, `through`: at the end of what it
/// had found.
pub(crate) fn spent(took: Duration, cut: bool, through: bool) {
    FRAME.lock().unwrap_or_else(|e| e.into_inner()).used_ns += took.as_nanos() as u64;
    CUT.fetch_add(u64::from(cut && !through), Relaxed);
    THROUGH.fetch_add(u64::from(through), Relaxed);
}

/// One part's figures since the start.
pub(crate) struct Part {
    /// Looks that went past the cheap tests; the time of every look, in all
    /// and the longest since the last line.
    looks: AtomicU64,
    ns: AtomicU64,
    worst_ns: AtomicU64,
}

impl Part {
    const fn new() -> Part {
        Part { looks: AtomicU64::new(0), ns: AtomicU64::new(0), worst_ns: AtomicU64::new(0) }
    }

    /// A look that began at `from` has ended; `whole`: past the cheap tests.
    pub(crate) fn looked(&self, from: Instant, whole: bool) {
        let ns = from.elapsed().as_nanos() as u64;
        self.looks.fetch_add(u64::from(whole), Relaxed);
        self.ns.fetch_add(ns, Relaxed);
        self.worst_ns.fetch_max(ns, Relaxed);
    }

    /// Looks past the cheap tests and the milliseconds of all, since the start.
    pub(crate) fn cost(&self) -> (u64, f64) {
        (self.looks.load(Relaxed), self.ns.load(Relaxed) as f64 / 1e6)
    }

    /// Looks and milliseconds since the start, the longest look since the
    /// last line.
    fn words(&self) -> String {
        let ms = |ns: u64| ns as f64 / 1e6;
        format!(
            "{} looks, {:.1} ms in all, the longest {:.2} ms",
            self.looks.load(Relaxed),
            ms(self.ns.load(Relaxed)),
            ms(self.worst_ns.swap(0, Relaxed))
        )
    }
}

pub(crate) static TEXTURES: Part = Part::new();
pub(crate) static CHUNKS: Part = Part::new();

/// How far apart two lines are.
const EVERY: Duration = Duration::from_secs(5);

/// Whether a line is due at `now`, and then remembers it.
fn due(last: &mut Option<Instant>, now: Instant) -> bool {
    if last.is_some_and(|at| now.duration_since(at) < EVERY) {
        return false;
    }
    *last = Some(now);
    true
}

/// Once a title frame (`crate::frame`): the elastic budget's step and, every
/// [`EVERY`], the line. Nothing with every switch off.
pub(crate) fn tick(frame: u64) {
    let drains = drain_on();
    if !(textures() || chunks() || elastic() || drains) {
        return;
    }
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    if FRAME.swap(frame, Relaxed) == frame {
        return;
    }
    if drains {
        drain_line(Instant::now());
        if !(textures() || chunks() || elastic()) {
            return;
        }
    }
    if elastic()
        && let Some(f) = crate::cardmem::figures()
    {
        crate::pager::elastic_tick(f.used, crate::cardmem::texture_heap_room(), f.target());
    }
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let Ok(mut last) = LAST.try_lock() else { return };
    if due(&mut last, Instant::now()) {
        line();
    }
}

fn line() {
    let mb = |b: u64| b >> 20;
    let card = crate::cardmem::last_figures()
        .map_or(String::from("card use not known"), |f| format!("card {} of {} MB (target {})", mb(f.used), mb(f.budget), mb(f.target())));
    let textures = if textures() {
        let [moved, bytes, dropped, refused] = crate::mips::compacted();
        let heaps = crate::texheap::blocks().zip(crate::texheap::bytes()).map_or(String::from("no heaps yet"), |([count, pooled, all], [_, taken])| {
            format!("{count} heaps of {} MB hold {} MB", mb(pooled), mb(taken.saturating_sub(all.saturating_sub(pooled))))
        });
        format!(
            "{} ({BUDGET}={}: {} cut short, {} gone through); {moved} textures moved ({} MB), {dropped} kept ones dropped, \
             {refused} moves without room, {} heaps given back; {heaps}",
            TEXTURES.words(),
            budget_us(),
            CUT.load(Relaxed),
            THROUGH.load(Relaxed),
            mb(bytes),
            crate::texheap::heaps_gone(),
        )
    } else {
        "off".to_owned()
    };
    let chunks = if chunks() {
        let [moved, bytes] = crate::sparse::moved();
        let [_, movable, fixed] = crate::heaps::card_census();
        format!(
            "{}; {moved} chunks moved ({} MB), {} heaps given back; {} movable heaps with {} MB free, {} fixed with {} MB free",
            CHUNKS.words(),
            mb(bytes),
            crate::heaps::tile_heaps_gone(),
            movable[0],
            mb(movable[1]),
            fixed[0],
            mb(fixed[1]),
        )
    } else {
        "off".to_owned()
    };
    let budget = if elastic() { crate::pager::elastic_words() } else { "off".to_owned() };
    tracing::info!(%card, %textures, %chunks, elastic_budget = %budget, "heap compaction");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Must fail: a line for every look (the fault of the line of 310 MB).
    #[test]
    fn the_line_is_said_every_few_seconds_not_every_frame() {
        let start = Instant::now();
        let mut last = None;
        // Ten seconds at 60 frames a second.
        let said = (0..600).filter(|i| due(&mut last, start + Duration::from_micros(16_667) * *i)).count();
        assert_eq!(said, 2);
    }

    /// The time is a frame's: its looks add up, the next frame has it anew, and so has a load with no
    /// present. Near the card's budget it is longer, never none.
    #[test]
    fn the_looks_of_a_frame_share_its_time() {
        let (t, ms, us) = (Instant::now(), Duration::from_millis, Duration::from_micros);
        let mut f = Frame::default();
        assert_eq!(f.left(7, t, 300_000), Some(us(300)));
        f.used_ns += 120_000;
        assert_eq!(f.left(7, t + ms(1), 300_000), Some(us(180)));
        f.used_ns += 400_000;
        assert_eq!(f.left(7, t + ms(2), 300_000), None);
        assert_eq!(f.left(7, t + ms(2), 4 * 300_000), Some(us(680)), "the card past its target");
        assert_eq!(f.left(8, t + ms(3), 300_000), Some(us(300)));
        f.used_ns += 300_000;
        assert_eq!(f.left(8, t + ms(50), 300_000), None);
        assert_eq!(f.left(8, t + ms(103), 300_000), Some(us(300)), "no present for 100 ms");
    }

    #[test]
    fn without_a_budget_a_look_is_whole_and_always_due() {
        larp_core::switch::set_override(BUDGET, None);
        assert_eq!(budget_us(), 0);
        for _ in 0..3 {
            assert_eq!(time_for_a_look(), Some(Time::All));
        }
        larp_core::switch::set_override(BUDGET, Some("300"));
        assert!(matches!(time_for_a_look(), Some(Time::Within(_)) | None));
        larp_core::switch::set_override(BUDGET, None);
        assert!(set_tex_compact_budget_live(crate::texdrain::MOST_US + 1).is_err());
    }

    #[test]
    fn the_emptying_of_heaps_is_off_unless_asked_and_one_is_its_stock_time() {
        for off in [None, Some(""), Some("0"), Some("off")] {
            assert_eq!(drain_of(off), Ok(0), "{off:?}");
        }
        assert_eq!([Some("1"), Some("on"), Some(" 350 ")].map(drain_of), [Ok(200), Ok(200), Ok(350)]);
        assert!(drain_of(Some("x")).is_err() && drain_of(Some("-1")).is_err());
        if std::env::var_os(DRAIN).is_none() {
            assert!(!drain_on());
            assert!(drain_text().contains("off"));
        }
        assert!(set_tex_heap_compact_live(crate::texdrain::MOST_US + 1).is_err());
    }

    /// Nothing is on unless it is asked for (no switch set in a test run).
    #[test]
    fn every_part_is_off_unless_set() {
        for (name, on) in
            [("LARP_TEX_COMPACT", textures()), ("LARP_CHUNK_COMPACT", chunks()), ("LARP_ELASTIC_BUDGET", elastic())]
        {
            if std::env::var_os(name).is_none() {
                assert!(!on, "{name}");
            }
        }
    }
}
