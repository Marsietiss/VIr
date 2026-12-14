//! The figures the panel and the card are made from, gathered on their own threads (never on the
//! presenting one) each time they look, twice a second: atomics of the layer (the pipelines'
//! counts and waits, the shaders translated, the frame line's last second, ray reconstruction's
//! uses, the last upscaling's sizes), one `GlobalMemoryStatusEx` and one process-counters call,
//! and the card's two memory groups (two `QueryVideoMemoryInfo`), only once the host exists. The
//! details also read the layer's memory pools (atomics and D3D12 Memory Allocator's count, as the
//! classic panel did four times a second on the presenting thread). The identity is read once.

use std::collections::VecDeque;
use std::time::Instant;

use super::board::{Facts, Identity, Memory, Pool, TRANSLATE_WINDOW_S, WAIT_WINDOW_S, Work};

/// Counters taken at a look: seconds since the looker began, pipeline waits (µs, all title
/// threads), shaders translated, ray reconstruction's upscalings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Sample {
    pub(crate) at: f64,
    pub(crate) blocked_us: u64,
    pub(crate) translated: u64,
    pub(crate) rr_used: u64,
}

/// How much `of` rose over the last `window` seconds of `samples` (oldest first): from the oldest
/// sample inside the window, or 0 with one sample only.
pub(crate) fn rise(samples: &VecDeque<Sample>, window: f64, of: impl Fn(&Sample) -> u64) -> u64 {
    let Some(last) = samples.back() else { return 0 };
    let first = samples.iter().find(|s| last.at - s.at <= window + 0.05).unwrap_or(last);
    of(last).saturating_sub(of(first))
}

/// A looker: what it saw before, for the rises, and the identity once read.
pub(crate) struct Looker {
    start: Instant,
    samples: VecDeque<Sample>,
    identity: Option<Identity>,
}

/// What a look gives.
pub(crate) struct Look {
    pub(crate) facts: Facts,
    pub(crate) work: Work,
    pub(crate) memory: Memory,
    pub(crate) pipelines: [u64; 3],
}

impl Looker {
    pub(crate) fn new() -> Looker {
        Looker { start: Instant::now(), samples: VecDeque::with_capacity(32), identity: None }
    }

    /// The figures now; the pools of the card's memory with `pools`. `output` is the size the
    /// overlay draws at.
    pub(crate) fn look(&mut self, output: (u32, u32), pools: bool) -> Look {
        let at = self.start.elapsed().as_secs_f64();
        self.samples.push_back(Sample {
            at,
            blocked_us: crate::pipeline::make::blocked_us(),
            translated: crate::shader_cache::counts().1,
            rr_used: crate::rr::used(),
        });
        while self.samples.front().is_some_and(|s| at - s.at > f64::from(WAIT_WINDOW_S) + 1.0) {
            self.samples.pop_front();
        }
        let [made, loaded, making, waiting] = crate::pipeline::host_counts();
        let [busy, copied, draws, submit, card_wait, dropped] = super::super::perf::last_second();
        let known = |v: f32| v.is_finite().then_some(v);
        let groups = crate::host::host_if_initialized().and_then(|h| h.video_memory_groups());
        let system = system_memory();
        let card = groups.map(|g| (g[0][1], g[0][0]));
        let facts = Facts {
            making,
            queued: waiting.saturating_sub(making),
            waited_ms: rise(&self.samples, f64::from(WAIT_WINDOW_S), |s| s.blocked_us) as f32 / 1000.0,
            translated: rise(&self.samples, f64::from(TRANSLATE_WINDOW_S), |s| s.translated),
            dropped: known(dropped).unwrap_or(0.0),
            card,
            ram_free: system.map(|s| s.0),
            commit_left: system.map(|s| s.2),
            ram_total: system.map(|s| s.1),
            commit_limit: system.map(|s| s.3),
        };
        let sizes = crate::dlss::last_sizes();
        let upscaler = crate::dlss::upscaler();
        let work = Work {
            busy: known(busy),
            draws: known(draws),
            submit_ms: known(submit),
            card_wait_ms: known(card_wait),
            copied_mb: known(copied),
            upscaler: (upscaler != crate::dlss::OWN).then(|| crate::dlss::name(upscaler)),
            render: (upscaler != crate::dlss::OWN && sizes[0] > 0).then_some((sizes[0], sizes[1])),
            output,
            rr: rise(&self.samples, f64::from(TRANSLATE_WINDOW_S), |s| s.rr_used) > 0,
            hdr: crate::hdr::hdr_active(),
        };
        let memory = Memory {
            card,
            target: crate::cardmem::last_figures().map(|f| f.target()),
            shared: groups.map(|g| (g[1][1], g[1][0])),
            ram: system.map(|s| (s.0, s.1)),
            commit: crate::host::private_bytes(),
            system_commit: system.map(|s| (s.3.saturating_sub(s.2), s.3)),
            pools: if pools { pools_of(card.map_or(0, |c| c.0)) } else { Vec::new() },
        };
        Look { facts, work, memory, pipelines: [made + loaded, making, waiting.saturating_sub(making)] }
    }

    /// What was running: the build, the commit once the start said it, the switches set.
    pub(crate) fn identity(&mut self) -> Identity {
        let id = self.identity.get_or_insert_with(|| Identity {
            build: format!("{} {}", larp_core::PRODUCT, crate::host::build_name()),
            commit: None,
            switches: super::board::switches(std::env::vars()),
        });
        if id.commit.is_none() {
            // "build X (flavor), commit Y", once the start's header was written.
            id.commit = larp_core::runinfo::get("larp").and_then(|l| commit_of(&l));
        }
        id.clone()
    }
}

/// The commit in the start's line "build X (flavor), commit Y": its first 12 characters (and
/// "-dirty").
pub(crate) fn commit_of(line: &str) -> Option<String> {
    let (_, after) = line.split_once("commit ")?;
    let commit = after.split_whitespace().next()?.trim_end_matches(',');
    if commit.is_empty() || commit == "unknown" {
        return None;
    }
    let (hash, dirty) = commit.split_once("-dirty").map_or((commit, ""), |(h, _)| (h, "-dirty"));
    Some(format!("{}{dirty}", &hash[..hash.len().min(12)]))
}

/// The PC's memory: available and total physical, what can still be committed and the commit
/// limit (bytes); one `GlobalMemoryStatusEx`.
fn system_memory() -> Option<(u64, u64, u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some((m.ullAvailPhys, m.ullTotalPhys, m.ullAvailPageFile, m.ullTotalPageFile))
}

/// The card's memory by the layer's pools, largest first, with its heaps' free space and what no
/// pool names (of `used`), as the classic panel's rows have them.
fn pools_of(used: u64) -> Vec<Pool> {
    use crate::hostmem::Place;
    let a = crate::hostmem::now();
    let mut pools: Vec<Pool> =
        a.largest(Place::Card).into_iter().map(|(p, bytes)| Pool { name: p.name(), bytes }).collect();
    if a.free[Place::Card as usize] > 0 {
        pools.push(Pool { name: larp_core::i18n::text("perf.heaps_free"), bytes: a.free[Place::Card as usize] });
    }
    let unnamed = used.saturating_sub(a.total(Place::Card));
    if unnamed > 0 {
        pools.push(Pool { name: larp_core::i18n::text("perf.unnamed_vram"), bytes: unnamed });
    }
    pools.sort_by_key(|p| std::cmp::Reverse(p.bytes));
    pools.retain(|p| p.bytes >= 64 << 20);
    pools
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(at: f64, blocked_us: u64) -> Sample {
        Sample { at, blocked_us, translated: 0, rr_used: 0 }
    }

    /// The panel's first line names the product as the build does: "VIr 0.1.0-dev.1" in a build
    /// with the `vir` feature (`larp_core`'s test checks the feature gives VIr).
    #[test]
    fn the_identity_names_the_product_and_its_version() {
        let build = Looker::new().identity().build;
        assert_eq!(build, format!("{} {}", larp_core::PRODUCT, crate::host::build_name()));
        if larp_core::VIR {
            assert_eq!(build, format!("VIr {}", larp_core::VIR_VERSION));
        } else {
            assert!(build.starts_with("LarpCity "), "{build}");
        }
    }

    #[test]
    fn a_rise_is_over_its_window_only() {
        let mut s = VecDeque::new();
        assert_eq!(rise(&s, 10.0, |s| s.blocked_us), 0);
        s.push_back(sample(0.0, 1_000));
        assert_eq!(rise(&s, 10.0, |s| s.blocked_us), 0, "one sample: no rise");
        s.push_back(sample(0.5, 5_000));
        s.push_back(sample(10.5, 2_405_000));
        // From the sample at 0.5 s (10 s before the last), not from the one at 0.
        assert_eq!(rise(&s, 10.0, |s| s.blocked_us), 2_400_000);
        assert_eq!(rise(&s, 2.0, |s| s.blocked_us), 0, "nothing else inside two seconds");
    }

    #[test]
    fn the_commit_is_read_from_the_starts_line() {
        assert_eq!(commit_of("build 0.1.0-dev.1 (VIr), commit 7a4555ea12abcdef"), Some("7a4555ea12ab".into()));
        assert_eq!(commit_of("build dev (dev), commit 7a4555ea12ab-dirty"), Some("7a4555ea12ab-dirty".into()));
        assert_eq!(commit_of("build dev (dev), commit unknown"), None);
        assert_eq!(commit_of("build dev (dev)"), None);
    }
}
