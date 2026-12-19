//! Experimental bounded mesh prepass recovery. Off by default.
//! No global record ring: one arena lease per live recording, returned only
//! when HostList::clear has established that every submission has retired.
//! Inside one recording, a batch must fit at most RUN_PAGES and the previous
//! batch's consumers must be ordered before reuse.
use crate::host::host;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
pub(crate) static ROUTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Held indirect mesh draws not admitted because their list had no batch page counter left
/// ([`BATCH_WORD_COUNT`]): drawn whole by the original program.
pub(crate) static UNROUTED: AtomicU64 = AtomicU64::new(0);

pub(crate) const GROUP_CAP: u32 = larp_shader::emit::PREPASS_GROUPS;
pub(crate) const MAX_BATCH_DRAWS: u32 = 128;
/// A ring of 131,072 pages: one dispatch of the table's 4,096 groups of up to 31 pages
/// fits a batch alone, so a dispatch refused by a full batch always fits the next one.
pub(crate) const ARENA_BYTES: u64 = 164 << 20;
pub(crate) const BATCH_WORD_FIRST: u32 = 14;
pub(crate) const BATCH_WORD_COUNT: u32 = 50;
const ARENAS: usize = 4;
static ALLOCATED: AtomicUsize = AtomicUsize::new(0);
/// Retired arenas, oldest first, each with the time it came back.
static FREE: Mutex<Vec<(ID3D12Resource, std::time::Instant)>> = Mutex::new(Vec::new());
static RELEASED: AtomicUsize = AtomicUsize::new(0);

/// MEM-PRO6 (`LARP_RAM_PREPASS_IDLE=<seconds>`, off by default): an arena retired for at least
/// this long is given back to the card, keeping one alive. Arenas in [`FREE`] have retired
/// (their list's submissions finished, see the module note), so nothing on the GPU reads one.
/// The next lease makes a new one as before (the [`ARENAS`] cap counts live ones), so no draw
/// loses its route; the cost is a 164 MB buffer made again after an idle spell.
fn idle_secs_of(v: Option<&str>) -> Option<u64> {
    v.and_then(|s| s.trim().parse::<u64>().ok()).filter(|&n| n > 0)
}
fn idle_after() -> Option<std::time::Duration> {
    static AFTER: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    AFTER
        .get_or_init(|| {
            let n = idle_secs_of(std::env::var("LARP_RAM_PREPASS_IDLE").ok().as_deref());
            if let Some(n) = n {
                tracing::info!(seconds = n, "bounded mesh prepass arenas (LARP_RAM_PREPASS_IDLE): idle ones given back, one kept");
            }
            n
        })
        .map(std::time::Duration::from_secs)
}

/// How many arenas of `free` (ages, oldest first) to give back: those idle at least `after`,
/// oldest first, while more than one arena (`allocated`) would stay alive.
fn releasable(ages: &[std::time::Duration], allocated: usize, after: std::time::Duration) -> usize {
    let idle = ages.iter().take_while(|&&a| a >= after).count();
    idle.min(allocated.saturating_sub(1))
}

fn say_alive(why: &str) {
    let free = FREE.lock().unwrap_or_else(|e| e.into_inner()).len();
    tracing::info!(
        alive = ALLOCATED.load(Ordering::Acquire),
        free,
        released = RELEASED.load(Ordering::Relaxed),
        mb_each = ARENA_BYTES >> 20,
        "bounded mesh prepass arenas alive: {why}"
    );
}

/// Gives back arenas idle past `LARP_RAM_PREPASS_IDLE` (off: nothing). Called at each return.
fn release_idle() {
    let Some(after) = idle_after() else { return };
    let gone: Vec<ID3D12Resource> = {
        let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        let ages: Vec<_> = free.iter().map(|(_, at)| now.saturating_duration_since(*at)).collect();
        let n = releasable(&ages, ALLOCATED.load(Ordering::Acquire), after);
        if n == 0 {
            return;
        }
        ALLOCATED.fetch_sub(n, Ordering::AcqRel);
        RELEASED.fetch_add(n, Ordering::Relaxed);
        free.drain(..n).map(|(b, _)| b).collect()
    };
    drop(gone);
    say_alive("idle ones given back");
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_MESH_PREPASS_BOUNDED").is_ok_and(|s| s == "1"))
}

/// Page budget for one bounded batch inside an arena whose ring has `ring`
/// pages: leaves a full apron of margin so no group in the batch can ever
/// overlap another group's pages after wrap.
pub(crate) fn batch_page_budget(ring: u32) -> Option<u32> {
    ring.checked_sub(larp_shader::emit::PREPASS_APRON_PAGES).filter(|&b| b > 0)
}

/// Whether a program whose per-group record takes `group_pages` pages can
/// participate in bounded GPU-budgeted admission (fits the apron and at least
/// one group fits the batch budget).
pub(crate) fn group_pages_valid(group_pages: u32) -> bool {
    group_pages > 0
        && group_pages <= larp_shader::emit::PREPASS_APRON_PAGES
        && crate::draw::prepass_ring(ARENA_BYTES)
            .and_then(batch_page_budget)
            .is_some_and(|budget| u64::from(group_pages) * u64::from(GROUP_CAP) <= u64::from(budget))
}

pub(crate) struct Arena(Option<ID3D12Resource>);
impl Arena {
    pub(crate) fn take() -> Option<Self> {
        release_idle();
        if let Some((b, _)) = FREE.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            return Some(Self(Some(b)));
        }
        ALLOCATED.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| (n < ARENAS).then_some(n + 1)).ok()?;
        let buffer = host().and_then(|h| h.uav_buffer(crate::hostmem::Pool::Copies, ARENA_BYTES));
        if buffer.is_none() {
            ALLOCATED.fetch_sub(1, Ordering::AcqRel);
        }
        let lease = buffer.map(|b| {
            crate::host::name(&b, || "bounded mesh prepass arena".into());
            Self(Some(b))
        });
        if lease.is_some() {
            say_alive("one made");
        }
        lease
    }
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        self.0.as_ref().expect("live arena lease")
    }
}
impl Drop for Arena {
    fn drop(&mut self) {
        if let Some(b) = self.0.take() {
            FREE.lock().unwrap_or_else(|e| e.into_inner()).push((b, std::time::Instant::now()));
            release_idle();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_batch_reservation_covers_every_admitted_group() {
        let ring = crate::draw::prepass_ring(ARENA_BYTES).unwrap();
        assert_eq!(ring, 131_072);
        let budget = batch_page_budget(ring).unwrap();
        assert_eq!(budget, 131_072 - larp_shader::emit::PREPASS_APRON_PAGES);
        assert!(budget < ring);
        assert!(MAX_BATCH_DRAWS <= crate::draw::PREPASS_RUN_DRAWS);
        assert!(MAX_BATCH_DRAWS <= larp_shader::emit::PREPASS_SLOTS);
        assert_eq!(BATCH_WORD_FIRST + BATCH_WORD_COUNT, 64);
        // Heavy-scene draws up to the largest observed (3344 groups @ 19 pages)
        // fit cleanly in one batch with room to spare.
        assert!(3344u32 * 19 <= budget);
        // A whole table (4,096 groups) of the two prepassed programs (19 pages) fits one batch.
        assert!(GROUP_CAP * 19 <= budget);
        assert!(group_pages_valid(19));
        assert!(group_pages_valid(31));
        assert!(!group_pages_valid(32));
        // Negative controls: 0 pages or pages exceeding apron are refused.
        assert!(!group_pages_valid(0));
        assert!(!group_pages_valid(larp_shader::emit::PREPASS_APRON_PAGES + 1));
        assert!(!group_pages_valid(u32::MAX));
    }

    #[test]
    fn idle_arenas_go_oldest_first_and_one_stays() {
        use std::time::Duration as D;
        let s = D::from_secs;
        assert_eq!(idle_secs_of(None), None);
        assert_eq!(idle_secs_of(Some("0")), None);
        assert_eq!(idle_secs_of(Some("x")), None);
        assert_eq!(idle_secs_of(Some(" 5 ")), Some(5));
        // 4 alive, 3 retired (oldest first): the two past 5 s go.
        assert_eq!(releasable(&[s(9), s(6), s(1)], 4, s(5)), 2);
        // All alive ones retired and idle: one is kept.
        assert_eq!(releasable(&[s(9), s(8), s(7), s(6)], 4, s(5)), 3);
        assert_eq!(releasable(&[s(9)], 1, s(5)), 0);
        // None idle long enough, or nothing retired.
        assert_eq!(releasable(&[s(4), s(1)], 4, s(5)), 0);
        assert_eq!(releasable(&[], 4, s(5)), 0);
        // Must fail: a newer arena ahead of an older one is not passed over (oldest first only).
        assert_eq!(releasable(&[s(1), s(9)], 4, s(5)), 0);
    }
}
