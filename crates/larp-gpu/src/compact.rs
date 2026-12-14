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
    if !(textures() || chunks() || elastic()) {
        return;
    }
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    if FRAME.swap(frame, Relaxed) == frame {
        return;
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
            "{}; {moved} textures moved ({} MB), {dropped} kept ones dropped, {refused} moves without room, {} heaps given back; {heaps}",
            TEXTURES.words(),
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
