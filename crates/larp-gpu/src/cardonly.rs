//! RAM-TWIN-1: no PC-side twin for title GPU memory only the card uses,
//! decided per range by what the CPU does with it. `LARP_RAM_CARD_ONLY`:
//! unset or `0` off (one env read, nothing else); `2` measure only; `1`
//! measure and give back. Needs `LARP_RAM=count` (the count's thread runs
//! it, `crate::ramcut`); with `LARP_RAM=trim` the old blind trim already
//! takes these pages, so the switch says so and stays off.
//!
//! **The ranges.** The pager arena's GPU chunks (`crate::pager::census_ranges`
//! slot 0: blocks, small GPU pages, blocks resting for a storage read). Each
//! is a ledger entry keyed by its exact `[start, end)`: a chunk released and
//! handed out again in another shape is a new entry; one gone from the list
//! is forgotten.
//!
//! **What the CPU does with each, measured every walk (5 s):**
//! - a WRITE: the write-watch journal's highest asking over the range moved
//!   (`crate::watch::last_writes`), or the kernel holds MORE dirty pages there
//!   than at the last walk (`crate::watch::dirty_pages`, read without reset).
//!   RAM-60: until then any dirty page counted as a write, but one that no
//!   asking takes stays dirty for ever, so whatever was written once at load
//!   counted as written at every walk and nothing was ever card-only
//!   (pc5-r59-fill: 44 MB "written" for a minute over 32 unchanged ranges,
//!   812-1,028 of ~1,200 MB in play). A rewrite of a page already dirty is not
//!   seen here: it shows as came back, once, and the range is hot for life;
//! - a READ (or write) after a give-back: pages of a range given back are
//!   resident again at the next walk. The range is HOT for the rest of its
//!   life (never given back again); with no write it counts as read.
//! A range is CARD-ONLY when it is older than `LARP_RAM_CARD_ONLY_AGE_S`
//! (default 20), had no write for as long, and never came back.
//!
//! **The give-back (`1`, once in play).** A card-only range leaves the
//! working set with `VirtualUnlock` (as `crate::ramcut`'s trim: bytes kept,
//! committed, same address and protection; the page goes to the modified
//! then standby list, available to every process). A CPU access is the
//! system's own soft fault returning the same bytes on the touching thread:
//! no handler, no read-back from the card, no wait of ours on any thread.
//! Unlike `LARP_RAM_TRIM_CARD_HELD` (MEM-PRO2 r7), which took every resident
//! card-held page (hosted textures too) in 128 MB calls and stopped the whole
//! holder once a tenth came back:
//! - only ranges proven card-only by the above; a range that came back is
//!   never taken again, the others keep being taken;
//! - in `LARP_RAM_CARD_ONLY_SLICE_KB` (default 1024) calls with a yield
//!   between, so the process working-set lock is held briefly (a long
//!   unlock holds every faulting thread of the process, the render thread
//!   included);
//! - at most `LARP_RAM_CARD_ONLY_MB` (default 256) a walk;
//! - a fuse: more than `LARP_RAM_CARD_ONLY_FUSE_MB` (default 32) came back
//!   in one walk pauses the give-back 30 s (a scene change touching what was
//!   cold).
//!
//! One line a walk: the card-only share, written/young/out/hot bytes, what
//! was given back and came back, the slowest slice.

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// What `LARP_RAM_CARD_ONLY` asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    /// Classify and give back.
    Give,
    /// Classify only (no read measure: nothing goes out).
    Measure,
}

pub(crate) fn mode_of(v: Option<&str>) -> Mode {
    match v.map(str::trim) {
        Some("1") => Mode::Give,
        Some("2") => Mode::Measure,
        _ => Mode::Off,
    }
}

/// `LARP_RAM_CARD_ONLY`, read once; off unless `LARP_RAM=count`.
pub fn mode() -> Mode {
    static M: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        let m = mode_of(std::env::var("LARP_RAM_CARD_ONLY").ok().as_deref());
        if m != Mode::Off && crate::ramcut::mode() != crate::ramcut::Mode::Count {
            tracing::warn!(
                ram = ?crate::ramcut::mode(),
                "RAM-TWIN LARP_RAM_CARD_ONLY needs LARP_RAM=count (trim already takes these pages; off does no walk): off"
            );
            return Mode::Off;
        }
        m
    })
}

fn num(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// The settings.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Knobs {
    pub age: Duration,
    pub cap: usize,
    pub slice: usize,
    pub fuse: u64,
    pub pause: Duration,
}

impl Knobs {
    pub(crate) fn from_env() -> Knobs {
        Knobs {
            age: Duration::from_secs(num("LARP_RAM_CARD_ONLY_AGE_S", 20)),
            cap: (num("LARP_RAM_CARD_ONLY_MB", 256).min(8192) as usize) << 20,
            slice: (num("LARP_RAM_CARD_ONLY_SLICE_KB", 1024).clamp(64, 1 << 20) as usize) << 10,
            fuse: num("LARP_RAM_CARD_ONLY_FUSE_MB", 32) << 20,
            pause: Duration::from_secs(30),
        }
    }
}

impl Default for Knobs {
    fn default() -> Knobs {
        Knobs { age: Duration::from_secs(20), cap: 256 << 20, slice: 1 << 20, fuse: 32 << 20, pause: Duration::from_secs(30) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Resident (as made) or not yet proven card-only.
    Kept,
    /// Given back at a walk; not seen back since.
    Out,
    /// Came back after a give-back: the CPU uses it. `wrote`: a write was seen.
    Hot { wrote: bool },
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    seen: Instant,
    wrote_at: Instant,
    asking: u64,
    /// Dirty pages at the last walk.
    dirty: usize,
    state: State,
}

/// What one walk found of one range.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Look {
    /// The journal's highest asking over the range.
    pub asking: u64,
    /// Dirty pages no asking took yet (`None`: not write-watched: never given back).
    pub dirty: Option<usize>,
    /// Resident 4 KiB pages now.
    pub resident: usize,
}

/// A walk's figures (bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Figures {
    pub ranges: u64,
    pub total: u64,
    pub resident: u64,
    /// Written within the age.
    pub written: u64,
    /// Younger than the age, not written.
    pub young: u64,
    /// Card-only now (proven, still resident: to give back).
    pub card_only: u64,
    /// Given back and not seen back.
    pub out: u64,
    /// Came back with no write seen: CPU reads.
    pub hot_read: u64,
    /// Came back written.
    pub hot_write: u64,
    /// Not write-watched (never given back).
    pub unwatched: u64,
    /// Came back at this walk.
    pub back: u64,
    /// Resident pages of ranges given back earlier that came back at this walk.
    pub back_resident: u64,
}

/// The ledger of the arena's GPU chunks.
#[derive(Default)]
pub(crate) struct Ledger {
    entries: HashMap<(usize, usize), Entry>,
    paused_until: Option<Instant>,
    pub totals: [u64; 2],
}

const PAGE: u64 = 4096;

impl Ledger {
    /// One walk: notes what each range of `ranges` (with its `looks`) did and
    /// returns the figures and, when `giving`, the ranges to give back now
    /// (in address order, at most `k.cap` bytes; a range is never split).
    pub(crate) fn step(&mut self, now: Instant, ranges: &[(usize, usize)], looks: &[Look], giving: bool, k: &Knobs) -> (Figures, Vec<(usize, usize)>) {
        let mut f = Figures::default();
        let mut live: HashMap<(usize, usize), Entry> = HashMap::with_capacity(ranges.len());
        let mut give = Vec::new();
        let mut left = k.cap;
        // First pass: states; the fuse needs this walk's came-back bytes first.
        let mut decided: Vec<(usize, usize, Entry, bool)> = Vec::with_capacity(ranges.len());
        for (&(a, b), look) in ranges.iter().zip(looks) {
            let len = (b - a) as u64;
            let mut e = self.entries.get(&(a, b)).copied().unwrap_or(Entry {
                seen: now,
                wrote_at: now,
                asking: look.asking,
                dirty: look.dirty.unwrap_or(0),
                state: State::Kept,
            });
            let dirty = look.dirty.unwrap_or(0);
            let wrote = look.asking > e.asking || dirty > e.dirty;
            e.dirty = dirty;
            if wrote {
                e.wrote_at = now;
                e.asking = e.asking.max(look.asking);
            }
            // Only resident pages say a range came back: an asking may take
            // what was dirty before it went out, with nothing touched since.
            if e.state == State::Out && look.resident != 0 {
                e.state = State::Hot { wrote };
                f.back += len;
                f.back_resident += look.resident as u64 * PAGE;
            } else if let State::Hot { wrote: false } = e.state
                && wrote
            {
                e.state = State::Hot { wrote: true };
            }
            let card_only = e.state == State::Kept
                && look.dirty.is_some()
                && now.duration_since(e.seen) >= k.age
                && now.duration_since(e.wrote_at) >= k.age;
            decided.push((a, b, e, card_only && look.resident != 0));
            f.ranges += 1;
            f.total += len;
            f.resident += look.resident as u64 * PAGE;
            match e.state {
                State::Out => f.out += len,
                State::Hot { wrote: true } => f.hot_write += len,
                State::Hot { wrote: false } => f.hot_read += len,
                State::Kept if look.dirty.is_none() => f.unwatched += len,
                State::Kept if now.duration_since(e.wrote_at) < k.age && e.wrote_at > e.seen => f.written += len,
                State::Kept if !card_only => f.young += len,
                State::Kept => f.card_only += look.resident as u64 * PAGE,
            }
        }
        self.totals[1] += f.back;
        if f.back > k.fuse {
            self.paused_until = Some(now + k.pause);
        }
        let paused = self.paused_until.is_some_and(|t| now < t);
        for (a, b, mut e, take) in decided {
            if giving && !paused && take && left >= b - a {
                left -= b - a;
                e.state = State::Out;
                give.push((a, b));
            }
            live.insert((a, b), e);
        }
        self.entries = live;
        give.sort_unstable();
        self.totals[0] += give.iter().map(|r| (r.1 - r.0) as u64).sum::<u64>();
        (f, give)
    }

    /// Whether `range` is followed (seen at the last walk).
    pub(crate) fn has(&self, range: (usize, usize)) -> bool {
        self.entries.contains_key(&range)
    }

    pub(crate) fn paused(&self, now: Instant) -> bool {
        self.paused_until.is_some_and(|t| now < t)
    }
}

/// Gives `ranges` back in slices of `slice` bytes, yielding between; returns
/// (bytes, slowest slice in microseconds).
pub(crate) fn give_back(ranges: &[(usize, usize)], slice: usize) -> (u64, u64) {
    use windows_sys::Win32::System::Memory::VirtualUnlock;
    let mut bytes = 0u64;
    let mut slowest = 0u64;
    for &(a, b) in ranges {
        let mut at = a;
        while at < b {
            let to = (at + slice).min(b);
            let t = Instant::now();
            {
                let _zone = larp_tracy::zone!("ram card-only: give back slice");
                // SAFETY: committed pages of the arena; unlocking pages that are not
                // locked only takes them out of the working set (bytes, commit,
                // protection and address unchanged), as `crate::ramcut::trim_runs`.
                unsafe { VirtualUnlock(at as *const _, to - at) };
            }
            slowest = slowest.max(t.elapsed().as_micros() as u64);
            bytes += (to - at) as u64;
            at = to;
            std::thread::yield_now();
        }
    }
    (bytes, slowest)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: usize = 1 << 20;

    fn look(asking: u64, dirty: bool, resident_mb: usize) -> Look {
        Look { asking, dirty: Some(dirty as usize), resident: resident_mb * MB / 4096 }
    }

    #[test]
    fn off_unless_one_or_two() {
        assert_eq!(mode_of(None), Mode::Off);
        assert_eq!(mode_of(Some("0")), Mode::Off);
        assert_eq!(mode_of(Some("yes")), Mode::Off);
        assert_eq!(mode_of(Some(" 1 ")), Mode::Give);
        assert_eq!(mode_of(Some("2")), Mode::Measure);
    }

    #[test]
    fn a_quiet_old_range_is_given_back_and_a_young_one_is_not() {
        let k = Knobs::default();
        let mut l = Ledger::default();
        let t0 = Instant::now();
        let r = [(0x10_0000, 0x10_0000 + 4 * MB)];
        let (f, g) = l.step(t0, &r, &[look(5, false, 4)], true, &k);
        assert!(g.is_empty(), "young");
        assert_eq!(f.young, 4 * MB as u64);
        let (f, g) = l.step(t0 + Duration::from_secs(25), &r, &[look(5, false, 4)], true, &k);
        assert_eq!(g, r.to_vec());
        assert_eq!(f.card_only, 4 * MB as u64);
        let (f, g) = l.step(t0 + Duration::from_secs(30), &r, &[look(5, false, 0)], true, &k);
        assert!(g.is_empty());
        assert_eq!(f.out, 4 * MB as u64);
        assert_eq!(f.back, 0);
    }

    #[test]
    fn a_written_range_waits_and_measure_never_gives() {
        let k = Knobs::default();
        let mut l = Ledger::default();
        let t0 = Instant::now();
        let r = [(0x20_0000, 0x20_0000 + MB)];
        l.step(t0, &r, &[look(1, false, 1)], true, &k);
        // Written at 15 s (journal asking moved), then again by a dirty page at 30 s.
        let (f, _) = l.step(t0 + Duration::from_secs(15), &r, &[look(2, false, 1)], true, &k);
        assert_eq!(f.written, MB as u64);
        let (_, g) = l.step(t0 + Duration::from_secs(30), &r, &[look(2, true, 1)], true, &k);
        assert!(g.is_empty(), "written 0 s ago");
        let (_, g) = l.step(t0 + Duration::from_secs(45), &r, &[look(2, false, 1)], true, &k);
        assert!(g.is_empty(), "written 15 s ago");
        let (_, g) = l.step(t0 + Duration::from_secs(55), &r, &[look(2, false, 1)], false, &k);
        assert!(g.is_empty(), "measure only");
        let (_, g) = l.step(t0 + Duration::from_secs(60), &r, &[look(2, false, 1)], true, &k);
        assert_eq!(g, r.to_vec());
    }

    /// RAM-60: pages written at load that no asking ever takes stay dirty; the
    /// range must still go cold, a growing count must still hold it, and an
    /// asking that takes old dirty pages while it is out is not a come-back.
    #[test]
    fn pages_left_dirty_since_load_do_not_hold_a_range_for_ever() {
        let k = Knobs::default();
        let mut l = Ledger::default();
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let r = [(0x80_0000, 0x80_0000 + MB)];
        let d = |dirty: usize, asking: u64, resident: usize| [Look { asking, dirty: Some(dirty), resident }];
        l.step(at(0), &r, &d(256, 0, 256), true, &k);
        let (f, g) = l.step(at(20), &r, &d(256, 0, 256), true, &k);
        assert_eq!((g, f.card_only), (r.to_vec(), MB as u64), "dirty since load, not written since");
        // The layer asks: the old dirty pages move to the journal, nothing is resident.
        let (f, _) = l.step(at(25), &r, &d(0, 7, 0), true, &k);
        assert_eq!((f.back, f.out), (0, MB as u64));
        // Must fail otherwise: a count that grows is a write.
        let mut l = Ledger::default();
        l.step(at(0), &r, &d(10, 0, 256), true, &k);
        l.step(at(15), &r, &d(11, 0, 256), true, &k);
        let (_, g) = l.step(at(30), &r, &d(11, 0, 256), true, &k);
        assert!(g.is_empty(), "written 15 s ago");
        let (_, g) = l.step(at(35), &r, &d(11, 0, 256), true, &k);
        assert_eq!(g, r.to_vec());
    }

    #[test]
    fn a_range_that_came_back_is_hot_for_life_and_a_new_shape_starts_over() {
        let k = Knobs::default();
        let mut l = Ledger::default();
        let t0 = Instant::now();
        let r = [(0x40_0000, 0x40_0000 + 2 * MB)];
        l.step(t0, &r, &[look(0, false, 2)], true, &k);
        let (_, g) = l.step(t0 + Duration::from_secs(20), &r, &[look(0, false, 2)], true, &k);
        assert_eq!(g.len(), 1);
        // A read brought one page back.
        let (f, _) = l.step(t0 + Duration::from_secs(25), &r, &[Look { asking: 0, dirty: Some(0), resident: 1 }], true, &k);
        assert_eq!(f.back, 2 * MB as u64);
        assert_eq!(f.hot_read, 2 * MB as u64);
        for s in [60, 600, 6000] {
            let (f, g) = l.step(t0 + Duration::from_secs(s), &r, &[look(0, false, 2)], true, &k);
            assert!(g.is_empty(), "hot ranges stay");
            assert_eq!(f.hot_read, 2 * MB as u64);
        }
        // Then written: counted as written hot.
        let (f, _) = l.step(t0 + Duration::from_secs(6005), &r, &[look(9, false, 2)], true, &k);
        assert_eq!(f.hot_write, 2 * MB as u64);
        // The chunk is released and the address handed out in another shape: a new entry.
        let r2 = [(0x40_0000, 0x40_0000 + MB)];
        let (f, g) = l.step(t0 + Duration::from_secs(6010), &r2, &[look(9, false, 1)], true, &k);
        assert!(g.is_empty());
        assert_eq!(f.young, MB as u64);
        assert_eq!(f.hot_read + f.hot_write, 0);
    }

    #[test]
    fn the_cap_the_fuse_and_unwatched_memory() {
        let k = Knobs { cap: 3 * MB, fuse: MB as u64, ..Knobs::default() };
        let mut l = Ledger::default();
        let t0 = Instant::now();
        let r: Vec<(usize, usize)> = (0..4).map(|i| (0x100_0000 + i * 2 * MB, 0x100_0000 + i * 2 * MB + 2 * MB)).collect();
        let mut looks = vec![look(0, false, 2); 4];
        looks[3].dirty = None;
        l.step(t0, &r, &looks, true, &k);
        let (f, g) = l.step(t0 + Duration::from_secs(20), &r, &looks, true, &k);
        assert_eq!(g, vec![r[0]], "3 MB cap: one 2 MB range, never split");
        assert_eq!(f.unwatched, 2 * MB as u64);
        let (_, g) = l.step(t0 + Duration::from_secs(25), &r, &[look(0, false, 0), looks[1], looks[2], looks[3]], true, &k);
        assert_eq!(g, vec![r[1]]);
        // r[1] comes back (2 MB > 1 MB fuse): the give-back pauses 30 s.
        let (f, g) = l.step(t0 + Duration::from_secs(30), &r, &[look(0, false, 0), look(0, false, 2), looks[2], looks[3]], true, &k);
        assert_eq!(f.back, 2 * MB as u64);
        assert!(g.is_empty(), "fused");
        assert!(l.paused(t0 + Duration::from_secs(30)));
        let (_, g) = l.step(t0 + Duration::from_secs(61), &r, &[look(0, false, 0), look(0, false, 2), looks[2], looks[3]], true, &k);
        assert_eq!(g, vec![r[2]], "the hot one and the unwatched one stay");
    }

    #[test]
    fn the_give_back_keeps_the_bytes() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const LEN: usize = 4 << 20;
        // SAFETY: a fresh allocation of ours, freed at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        // SAFETY: LEN bytes committed at `at`.
        let s = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
        for (i, b) in s.iter_mut().enumerate() {
            *b = (i * 7 + 3) as u8;
        }
        let (bytes, _) = give_back(&[(at, at + LEN)], 1 << 20);
        assert_eq!(bytes, LEN as u64);
        assert!(s.iter().enumerate().all(|(i, &b)| b == (i * 7 + 3) as u8));
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}
