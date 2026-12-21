//! RAM-60: the title's CPU-side memory that play leaves cold, out of the
//! working set. `LARP_RAM_COLD`: unset or `0` off (one env read, nothing
//! else); `2` count only; `1` count and give back. Needs `LARP_RAM=count`
//! (the count's thread runs it, `crate::ramcut`), as `LARP_RAM_CARD_ONLY`.
//!
//! **Why.** Resident by owner in play (pc5-rv57d, 19 Dec): the pager arena's
//! CPU chunks 958 MB, title coherent memory 1145 MB, the title's
//! write-combined heap 314 MB, its 32-bit memory 184 MB, more title classes
//! under 100 MB each. RAM-TWIN-1 (`crate::cardonly`) covers the arena's GPU
//! chunks only. How much of this is cold is NOT known, and the one earlier
//! measurement is against it: with the system's own trimmer working hard
//! (LARP-RAM-CUT-1 sec. 7, 12-11, static scene) coherent memory lost ~140 of
//! ~1,000 MB and the CPU chunks nothing. So this is a probe first: small
//! steps, and what comes back is never tried again.
//!
//! **The ranges (two kinds, one ledger each, `crate::cardonly::Ledger`):**
//! - the arena's CPU chunks (`crate::pager::census_ranges` slot 1), keyed by
//!   exact shape as RAM-TWIN keys the GPU chunks;
//! - every other title reservation (`crate::regions::census_classes`, but not
//!   the arena's) by its committed runs (`VirtualQuery`), cut into aligned
//!   blocks of `LARP_RAM_COLD_BLOCK_KB` (default 256); one ledger per class.
//!   A block meeting a title texture whose host copy is made is left out (that
//!   was the old card-held trim's, rejected).
//!
//! **Cold** is RAM-TWIN's card-only rule: older than `LARP_RAM_COLD_AGE_S`
//! (default 30), no write for as long (write watch journal and the kernel's
//! dirty page count, `crate::watch`), never came back after a give-back. Memory that
//! is not write-watched is never given back. A READ shows only as pages
//! resident again after a give-back: such a range is HOT for life.
//!
//! **The give-back (`1`, once in play)** is RAM-TWIN's: `VirtualUnlock` in
//! `LARP_RAM_COLD_SLICE_KB` (default 1024) calls with a yield between, bytes
//! kept, committed, same address and protection; a later CPU access is the
//! system's own soft fault on the touching thread (no handler, no read-back,
//! no wait of ours, nothing on the card's side or any pipeline). At most
//! `LARP_RAM_COLD_MB` (default 32) a walk over all ledgers; a ledger whose
//! came-back bytes pass `LARP_RAM_COLD_FUSE_MB` (default 8) in one walk
//! pauses 30 s. `LARP_RAM_COLD_LOW_MB` (default 0: always): give back only
//! while the system's available memory is under it.
//!
//! One line a walk (5 s): totals of cold/out/written/young/hot bytes, given
//! back and came back (this walk and since the start), the slowest slice, and
//! per ledger `name cold/out/hot/back MB`.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use crate::cardonly::{Figures, Knobs, Ledger, Look};

/// What `LARP_RAM_COLD` asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    /// Classify and give back.
    Give,
    /// Classify only (nothing goes out, so no read is seen).
    Count,
}

pub(crate) fn mode_of(v: Option<&str>) -> Mode {
    match v.map(str::trim) {
        Some("1") => Mode::Give,
        Some("2") => Mode::Count,
        _ => Mode::Off,
    }
}

/// `LARP_RAM_COLD`, read once; off unless `LARP_RAM=count`.
pub fn mode() -> Mode {
    static M: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        let m = mode_of(std::env::var("LARP_RAM_COLD").ok().as_deref());
        if m != Mode::Off && crate::ramcut::mode() != crate::ramcut::Mode::Count {
            tracing::warn!(ram = ?crate::ramcut::mode(), "RAM-60 LARP_RAM_COLD needs LARP_RAM=count: off");
            return Mode::Off;
        }
        m
    })
}

fn num(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// The settings: RAM-TWIN's knobs (cap is the walk's total) plus the block
/// size and the low-memory gate.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Settings {
    pub knobs: Knobs,
    pub block: usize,
    pub low: u64,
}

impl Settings {
    pub(crate) fn from_env() -> Settings {
        Settings {
            knobs: Knobs {
                age: Duration::from_secs(num("LARP_RAM_COLD_AGE_S", 30)),
                cap: (num("LARP_RAM_COLD_MB", 32).min(8192) as usize) << 20,
                slice: (num("LARP_RAM_COLD_SLICE_KB", 1024).clamp(64, 1 << 20) as usize) << 10,
                fuse: num("LARP_RAM_COLD_FUSE_MB", 8) << 20,
                pause: Duration::from_secs(30),
            },
            block: block_of(num("LARP_RAM_COLD_BLOCK_KB", 256)),
            low: num("LARP_RAM_COLD_LOW_MB", 0) << 20,
        }
    }
}

/// A block size in bytes: a power of two from 64 KiB to 64 MiB.
fn block_of(kb: u64) -> usize {
    ((kb.clamp(64, 65536) as usize) << 10).next_power_of_two().min(64 << 20)
}

/// The ledger name of the arena's CPU chunks.
const ARENA_CPU: &str = "arena CPU chunks";

/// `[a, b)` cut at multiples of `block`, each piece left out where it meets
/// `skip` (sorted by start, apart).
pub(crate) fn blocks_of(a: usize, b: usize, block: usize, skip: &[(usize, usize)], out: &mut Vec<(usize, usize)>) {
    let mut at = a;
    while at < b {
        let to = ((at / block + 1) * block).min(b);
        let i = skip.partition_point(|r| r.1 <= at);
        if skip.get(i).is_none_or(|r| r.0 >= to) {
            out.push((at, to));
        }
        at = to;
    }
}

/// The committed runs of `[base, base + len)` that are ordinary read/write
/// memory (no guard, not no-access), merged where adjacent.
pub(crate) fn committed_runs(base: usize, len: usize, out: &mut Vec<(usize, usize)>) {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    let end = base.saturating_add(len);
    let mut at = base;
    while at < end {
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own process's address space into `m`.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let (rb, re) = (m.BaseAddress as usize, (m.BaseAddress as usize).saturating_add(m.RegionSize));
        if re <= at {
            break;
        }
        let usable = m.State == MEM_COMMIT && m.Protect & (PAGE_GUARD | PAGE_NOACCESS) == 0 && m.Protect != 0;
        if usable {
            let (a, b) = (rb.max(at), re.min(end));
            match out.last_mut() {
                Some(last) if last.1 == a => last.1 = b,
                _ => out.push((a, b)),
            }
        }
        at = re;
    }
}

/// The ranges of a walk by ledger name: the arena's CPU chunks as they are,
/// each title class's committed runs (but the arena's reservation) in blocks.
fn ranges_now(arena_cpu: &[(usize, usize)], classes: &[(usize, usize, &'static str)], hosted: &[(usize, usize)], block: usize) -> BTreeMap<&'static str, Vec<(usize, usize)>> {
    let mut by: BTreeMap<&'static str, Vec<(usize, usize)>> = BTreeMap::new();
    by.insert(ARENA_CPU, arena_cpu.to_vec());
    let mut runs = Vec::new();
    for &(base, len, class) in classes {
        if crate::pager::meets_window(base as u64, len as u64) {
            continue;
        }
        runs.clear();
        committed_runs(base, len, &mut runs);
        let v = by.entry(class).or_default();
        for &(a, b) in &runs {
            blocks_of(a, b, block, hosted, v);
        }
    }
    for v in by.values_mut() {
        v.sort_unstable();
    }
    by
}

/// One ledger's walk figures, summed into the line.
fn add(t: &mut Figures, f: &Figures) {
    t.ranges += f.ranges;
    t.total += f.total;
    t.resident += f.resident;
    t.written += f.written;
    t.young += f.young;
    t.card_only += f.card_only;
    t.out += f.out;
    t.hot_read += f.hot_read;
    t.hot_write += f.hot_write;
    t.unwatched += f.unwatched;
    t.back += f.back;
    t.back_resident += f.back_resident;
}

/// The count's state across walks.
pub(crate) struct Cold {
    pub mode: Mode,
    pub s: Settings,
    ledgers: BTreeMap<&'static str, Ledger>,
    askings: Vec<u64>,
    found: Vec<usize>,
    looks: Vec<Look>,
    given: u64,
    back: u64,
}

impl Cold {
    pub(crate) fn new(mode: Mode) -> Cold {
        let s = Settings::from_env();
        tracing::info!(
            mode = ?mode,
            age_s = s.knobs.age.as_secs(),
            cap_mb = s.knobs.cap >> 20,
            slice_kb = s.knobs.slice >> 10,
            fuse_mb = s.knobs.fuse >> 20,
            block_kb = s.block >> 10,
            low_mb = s.low >> 20,
            "RAM-60 LARP_RAM_COLD on: the arena's CPU chunks and the title's other memory (by class, in blocks), per \
             range what the CPU writes (write watch) and reads (came back after a give-back); ranges cold for the age \
             leave the working set (Give, in play)"
        );
        Cold { mode, s, ledgers: BTreeMap::new(), askings: Vec::new(), found: Vec::new(), looks: Vec::new(), given: 0, back: 0 }
    }

    /// One walk (the count's thread, every 5 s): classify, give back, say.
    /// `resident(a, b)`: resident 4 KiB pages in `[a, b)` from the walk's
    /// working set; `available`: the system's available bytes. What goes
    /// back goes through `round` (spread: behind the walk).
    pub(crate) fn walk(
        &mut self,
        arena_cpu: &[(usize, usize)],
        classes: &[(usize, usize, &'static str)],
        hosted: &[(usize, usize)],
        resident: &dyn Fn(usize, usize) -> usize,
        in_play: bool,
        available: u64,
        faults: u64,
        round: &mut crate::cardonly::Round,
    ) {
        let now = Instant::now();
        let mut hosted = hosted.to_vec();
        hosted.sort_unstable();
        let mut by = ranges_now(arena_cpu, classes, &hosted, self.s.block);
        // Committed blocks nothing ever touched are not looked at.
        for (name, ranges) in &mut by {
            let ledger = self.ledgers.get(name);
            ranges.retain(|&(a, b)| ledger.is_some_and(|l| l.has((a, b))) || resident(a, b) != 0);
        }
        let giving = self.mode == Mode::Give && in_play && (self.s.low == 0 || available < self.s.low);
        let mut left = self.s.knobs.cap;
        let mut total = Figures::default();
        let mut give_all: Vec<(usize, usize)> = Vec::new();
        let mut per = String::new();
        let mut ledgers = std::mem::take(&mut self.ledgers);
        for (&name, ranges) in &by {
            crate::watch::last_writes(ranges, &mut self.askings);
            self.looks.clear();
            let found = &mut self.found;
            self.looks.extend(ranges.iter().zip(&self.askings).map(|(&(a, b), &asking)| Look {
                asking,
                dirty: crate::watch::dirty_pages(a, b, found),
                resident: resident(a, b),
            }));
            let k = Knobs { cap: left, ..self.s.knobs };
            let ledger = ledgers.entry(name).or_default();
            let (f, give) = ledger.step(now, ranges, &self.looks, giving, &k);
            let g: usize = give.iter().map(|r| r.1 - r.0).sum();
            left = left.saturating_sub(g);
            add(&mut total, &f);
            if f.resident >= 1 << 20 || f.out != 0 || f.back != 0 {
                use std::fmt::Write;
                let m = |b: u64| b >> 20;
                let _ = write!(
                    per,
                    "{name} {}/{}/{}/{}/{}{}; ",
                    m(f.card_only),
                    m(f.out),
                    m(f.hot_read + f.hot_write),
                    m(f.back),
                    m(f.resident),
                    if ledger.paused(now) { " (paused)" } else { "" }
                );
            }
            give_all.extend(give);
        }
        // Ledgers of classes gone this walk are forgotten with them.
        ledgers.retain(|name, _| by.contains_key(name));
        self.ledgers = ledgers;
        give_all.sort_unstable();
        let crate::cardonly::Given { bytes: given, slowest_us, .. } = round.give(&give_all, self.s.knobs.slice);
        self.given += given;
        self.back += total.back;
        let m = |b: u64| b >> 20;
        tracing::info!(
            giving,
            ranges = total.ranges,
            resident_mb = m(total.resident),
            cold_mb = m(total.card_only),
            out_mb = m(total.out),
            written_mb = m(total.written),
            young_mb = m(total.young),
            hot_read_mb = m(total.hot_read),
            hot_write_mb = m(total.hot_write),
            unwatched_mb = m(total.unwatched),
            given_mb_5s = m(given),
            came_back_mb_5s = m(total.back),
            came_back_resident_mb_5s = m(total.back_resident),
            given_mb = m(self.given),
            came_back_mb = m(self.back),
            slowest_slice_us = slowest_us,
            look_ms = now.elapsed().as_millis() as u64,
            all_faults_5s = faults,
            available_mb = m(available),
            "RAM-60 cold title memory (cold = no write for the age, never came back, still resident: to give back; out = \
             given back and untouched; hot = came back after a give-back, read or written); per ledger \
             cold/out/hot/came back 5s/resident MB: {per}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KB: usize = 1 << 10;
    const MB: usize = 1 << 20;

    #[test]
    fn off_unless_one_or_two() {
        assert_eq!(mode_of(None), Mode::Off);
        assert_eq!(mode_of(Some("0")), Mode::Off);
        assert_eq!(mode_of(Some("on")), Mode::Off);
        assert_eq!(mode_of(Some(" 1 ")), Mode::Give);
        assert_eq!(mode_of(Some("2")), Mode::Count);
    }

    #[test]
    fn block_sizes_are_powers_of_two_in_bounds() {
        assert_eq!(block_of(2048), 2 * MB);
        assert_eq!(block_of(1), 64 * KB);
        assert_eq!(block_of(1000), MB);
        assert_eq!(block_of(1 << 30), 64 * MB);
    }

    #[test]
    fn blocks_are_aligned_cut_and_skip_hosted_textures() {
        let mut out = Vec::new();
        // 0x10_0000..0x50_8000 in 1 MiB blocks: a head, whole blocks, a tail.
        blocks_of(0x18_0000, 0x50_8000, MB, &[], &mut out);
        assert_eq!(out, vec![(0x18_0000, 0x20_0000), (0x20_0000, 0x30_0000), (0x30_0000, 0x40_0000), (0x40_0000, 0x50_0000), (0x50_0000, 0x50_8000)]);
        out.clear();
        // A hosted texture over part of the second block drops that block only.
        blocks_of(0x20_0000, 0x50_0000, MB, &[(0x10_0000, 0x10_1000), (0x30_8000, 0x30_9000)], &mut out);
        assert_eq!(out, vec![(0x20_0000, 0x30_0000), (0x40_0000, 0x50_0000)]);
    }

    #[test]
    fn committed_runs_follow_the_commit_and_leave_guard_pages_out() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: a fresh reservation of ours, freed at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 8 * MB, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        // SAFETY: commits inside our reservation.
        unsafe {
            VirtualAlloc((at + MB) as *const _, 2 * MB, MEM_COMMIT, PAGE_READWRITE);
            VirtualAlloc((at + 3 * MB) as *const _, MB, MEM_COMMIT, PAGE_READWRITE);
            VirtualAlloc((at + 6 * MB) as *const _, 64 * KB, MEM_COMMIT, PAGE_READWRITE | PAGE_GUARD);
        }
        let mut runs = Vec::new();
        committed_runs(at, 8 * MB, &mut runs);
        assert_eq!(runs, vec![(at + MB, at + 4 * MB)], "adjacent commits merge; the guard page is left out");
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn a_cold_block_goes_out_and_a_read_one_comes_back_hot_through_the_shared_ledger() {
        let k = Knobs { age: Duration::from_secs(30), ..Knobs::default() };
        let mut l = Ledger::default();
        let t0 = Instant::now();
        let r = [(0x100_0000, 0x120_0000), (0x120_0000, 0x140_0000)];
        let look = |res: usize| Look { asking: 3, dirty: Some(0), resident: res };
        l.step(t0, &r, &[look(512), look(512)], true, &k);
        let (_, g) = l.step(t0 + Duration::from_secs(20), &r, &[look(512), look(512)], true, &k);
        assert!(g.is_empty(), "younger than the 30 s age");
        let (f, g) = l.step(t0 + Duration::from_secs(35), &r, &[look(512), look(512)], true, &k);
        assert_eq!(g, r.to_vec());
        assert_eq!(f.card_only, 4 * MB as u64);
        // The second block is read again: hot for life; the first stays out.
        let (f, g) = l.step(t0 + Duration::from_secs(40), &r, &[look(0), look(3)], true, &k);
        assert!(g.is_empty());
        assert_eq!((f.out, f.hot_read, f.back), (2 * MB as u64, 2 * MB as u64, 2 * MB as u64));
        let (_, g) = l.step(t0 + Duration::from_secs(400), &r, &[look(0), look(512)], true, &k);
        assert!(g.is_empty(), "hot never goes again");
    }
}
