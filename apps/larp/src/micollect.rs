//! LARP_MI_COLLECT. Workers drain their own pages. This sleeper also forces
//! arena purges during quiet periods, independently of rendering and RAM walks.
use std::time::{Duration, Instant};

use larp_core::mipurge;
use larp_gpu::ramheap;

const REPORT: Duration = Duration::from_secs(30);

pub fn start(period: Duration) {
    ramheap::count_live();
    let result = std::thread::Builder::new().name("larp-mi-collect".into()).spawn(move || {
        unsafe extern "C" {
            fn mi_thread_init();
        }
        // SAFETY: initialize this thread explicitly. mi_collect is a no-op on
        // threads with no initialized default heap, even for arena purges.
        unsafe { mi_thread_init() };
        let mut purge = Instant::now() + period;
        let mut report = Instant::now() + REPORT;
        loop {
            std::thread::sleep(purge.min(report).saturating_duration_since(Instant::now()));
            let now = Instant::now();
            if now >= purge {
                mipurge::idle_collect();
                purge = now + period;
            }
            if now >= report {
                let live = ramheap::live_bytes();
                if let Some(committed) = committed_bytes() {
                    tracing::info!(
                        "LARP_MI_COLLECT heap committed {} MB, live {} MB, gap {} MB, collects {}",
                        committed >> 20,
                        live >> 20,
                        committed.saturating_sub(live) >> 20,
                        mipurge::collects()
                    );
                } else {
                    tracing::warn!("LARP_MI_COLLECT allocator stats unavailable, live {} MB", live >> 20);
                }
                report = now + REPORT;
            }
        }
    });
    if let Err(error) = result {
        tracing::warn!(%error, "LARP_MI_COLLECT could not start the arena collector");
    }
}

/// mimalloc v3's top-level committed.current is allocator commit. The
/// process.commit_current field on Windows includes the driver and title.
/// Use the public JSON interface to avoid depending on the C struct layout.
fn committed_bytes() -> Option<u64> {
    unsafe extern "C" {
        fn mi_stats_get_json(size: usize, buf: *mut std::ffi::c_char) -> *mut std::ffi::c_char;
    }
    let mut buffer = [0u8; 64 * 1024];
    // SAFETY: a writable buffer of the supplied size. mimalloc retains no pointer.
    if unsafe { mi_stats_get_json(buffer.len(), buffer.as_mut_ptr().cast()) }.is_null() {
        return None;
    }
    let stats = std::str::from_utf8(&buffer).ok()?;
    let (_, committed) = stats.split_once("\"committed\"")?;
    let (object, _) = committed.split_once('}')?;
    let (_, current) = object.split_once("\"current\"")?;
    current.trim().strip_prefix(':')?.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run alone because this exercises process-wide allocator options and counters.
    #[test]
    #[ignore = "run in an isolated test process with LARP_MI_COLLECT=1"]
    fn remote_frees_after_first_idle_pass() {
        mipurge::install(crate::mi_collect_entry, crate::mi_option_set_entry);
        assert_eq!(mipurge::interval(), Some(Duration::from_secs(1)));
        ramheap::count_live();
        let initial = ramheap::live_bytes();
        let mut idle = mipurge::Idle::pipeline();
        let blocks: Vec<_> = (0..4096).map(|_| vec![17u8; 12 * 1024]).collect();
        idle.collect();
        let held = committed_bytes().unwrap();
        assert!(ramheap::live_bytes() >= initial + (47 << 20));
        std::thread::spawn(move || drop(blocks)).join().unwrap();
        assert!(ramheap::live_bytes() < initial + (1 << 20));
        let freed = committed_bytes().unwrap();
        std::thread::sleep(idle.remaining().unwrap());
        assert_eq!(idle.remaining(), Some(Duration::ZERO));
        idle.collect();
        let after = committed_bytes().unwrap();
        eprintln!("mimalloc committed MB held={} freed={} after={}", held >> 20, freed >> 20, after >> 20);
        assert!(after + (40 << 20) < held);
        assert!(idle.remaining().is_some_and(|d| !d.is_zero()));
    }
}
