//! `LARP_SCRATCH_COUNT=1` (off; measuring): the bytes a frame of the lists' scratch memory
//! (`HostList::scratch`, `scratch_view`), by the line that asks. The processor writes that memory
//! where it lies, on the card where it can, so these bytes cross the bus and no copy counts them.

use std::panic::Location;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering::Relaxed};

const PLACES: usize = 64;

/// A line's place, its asks and their bytes since the last line said.
struct Row {
    place: AtomicPtr<Location<'static>>,
    asks: AtomicU64,
    bytes: AtomicU64,
}

struct Table([Row; PLACES]);

impl Table {
    const fn new() -> Self {
        Self([const { Row { place: AtomicPtr::new(std::ptr::null_mut()), asks: AtomicU64::new(0), bytes: AtomicU64::new(0) } }; PLACES])
    }

    /// No lock: a row is taken once by a place and kept for the run. False with no row left.
    fn add(&self, place: &'static Location<'static>, bytes: u64) -> bool {
        let at = std::ptr::from_ref(place).cast_mut();
        for row in &self.0 {
            let mut is = row.place.load(Relaxed);
            if is.is_null() {
                is = match row.place.compare_exchange(is, at, Relaxed, Relaxed) {
                    Ok(_) => at,
                    Err(other) => other,
                };
            }
            if is == at {
                row.asks.fetch_add(1, Relaxed);
                row.bytes.fetch_add(bytes, Relaxed);
                return true;
            }
        }
        false
    }

    /// The rows since the last call, the most bytes first; emptied.
    fn take(&self) -> Vec<(String, u64, u64)> {
        let mut rows: Vec<(String, u64, u64)> = Vec::new();
        for row in &self.0 {
            // SAFETY: null, or a `&'static Location` put there by `add`.
            let Some(place) = (unsafe { row.place.load(Relaxed).as_ref() }) else { break };
            let (asks, bytes) = (row.asks.swap(0, Relaxed), row.bytes.swap(0, Relaxed));
            if asks == 0 {
                continue;
            }
            let file = place.file().rsplit(['/', '\\']).next().unwrap_or_default();
            let name = format!("{file}:{}", place.line());
            // (One line may have several places, one for each unit compiled.)
            match rows.iter_mut().find(|r| r.0 == name) {
                Some(r) => (r.1, r.2) = (r.1 + asks, r.2 + bytes),
                None => rows.push((name, asks, bytes)),
            }
        }
        rows.sort_by(|a, b| b.2.cmp(&a.2));
        rows
    }
}

static TABLE: Table = Table::new();
static PAST: AtomicU64 = AtomicU64::new(0);

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_SCRATCH_COUNT").as_deref() == Ok("1"))
}

/// `bytes` asked for by the caller's caller.
#[track_caller]
#[inline]
pub(crate) fn note(bytes: u64) {
    if on() && !TABLE.add(Location::caller(), bytes) {
        PAST.fetch_add(bytes, Relaxed);
    }
}

/// The line of the report, over `frames` frames.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let rows = TABLE.take();
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let all: u64 = rows.iter().map(|r| r.2).sum();
    let mut s = String::new();
    for (name, asks, bytes) in rows.iter().take(14) {
        use std::fmt::Write;
        let _ = write!(s, " {name} {:.2} ({:.0});", mb(*bytes), *asks as f64 / frames);
    }
    tracing::info!("scratch per frame, MB (asks): all {:.2}, past the table {:.2};{s}", mb(all), mb(PAST.swap(0, Relaxed)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[track_caller]
    fn ask(table: &Table, bytes: u64) -> bool {
        table.add(Location::caller(), bytes)
    }

    #[test]
    fn bytes_are_kept_by_the_line_that_asks_and_emptied_when_said() {
        let table = Table::new();
        for _ in 0..3 {
            assert!(ask(&table, 100));
        }
        assert!(ask(&table, 1000));
        let rows = table.take();
        assert_eq!(rows.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>(), [(1, 1000), (3, 300)]);
        assert!(rows[0].0.starts_with("scratchcount.rs:") && rows[0].0 != rows[1].0);
        assert!(table.take().is_empty());
    }

    #[test]
    fn threads_lose_no_byte() {
        let table = Table::new();
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| (0..10_000).for_each(|_| assert!(table.add(Location::caller(), 3))));
            }
        });
        assert_eq!(table.take().iter().map(|r| (r.1, r.2)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1)), (80_000, 240_000));
    }
}
