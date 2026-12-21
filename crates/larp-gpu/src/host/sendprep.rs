//! Group-wise submission pipelining (`sendprep`, port of upstream #3326
//! behind `LARP_SENDPREP`): splits a large late title submission's command
//! lists at safe closed prefix boundaries so each group goes to the host GPU
//! queue as soon as it is prepared while the CPU prepares the next group in
//! parallel. Off (the default): today's single `execute_late` submission.
//!
//! Lock order is TODAY'S (`sweep` -> `enter_submit_guard` -> `submitted`),
//! not the upstream PR's swapped order. The group guards (at most `PARTS`)
//! are acquired BEFORE `submitted`, and `submitted` is held across all groups
//! so no other submission path (`drain_held`, `execute_own`, `watch_values`,
//! the other queue) can interleave between groups or invalidate the `LINE`
//! snapshot. Each group consumes one guard (`advance_started`); an unused
//! guard drops via `ActiveGuard`'s abort path. `sweep` runs once before the
//! guards (the upstream head dropped it on the late path entirely).
//!
//! A cut between `lists[..j]` and `lists[j..]` is taken only when the suffix
//! cannot invalidate or depend on the prefix's preparation:
//! - No `Step::Run` (arbitrary title memory write) in the suffix;
//! - No title buffer copy (`Step::Copy`) in the suffix overlapping any
//!   `watch::PAGE`-aligned range read by the prefix;
//! - No read in the suffix overlapping any `watch::PAGE`-aligned write (GPU
//!   write, readback, or in-flight card copy) produced by the prefix (with
//!   same-copy refreshes distinguished via `touches_other`);
//! - No non-carded `Shadow` refreshed in both the prefix and the suffix.

use crate::object::This;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Number of target groups for a large submission (2 groups -> a single cut
/// at 50% weight, balancing CPU/GPU overlap against per-group overhead).
const PARTS: usize = 2;

fn should_split(sent: u64, max: u64, completed: impl FnOnce() -> u64) -> bool {
    max == 0 || sent < max || sent.saturating_sub(completed()) < max
}

#[test]
fn adaptive_depth_and_disabled_path() {
    assert!(should_split(22, 0, || unreachable!()));
    assert!(!should_split(22, 2, || 20));
    assert!(should_split(22, 2, || 23));
}
/// Minimum total submission weight before splitting is worthwhile.
const MIN_WEIGHT: u64 = 96;
/// Maximum failed cut checks before sending the remainder as one group.
const MAX_TRIES: usize = 4;

const K_REFRESH: u8 = 0;
const K_COPY: u8 = 1;
const K_FILL: u8 = 2;
const K_HOST: u8 = 3;

/// `LARP_SENDPREP`: latched at the first late submission; a test override is
/// per thread (checked before the latch).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(v) = larp_core::switch::override_raw("LARP_SENDPREP") {
        return larp_core::switch::on_value("LARP_SENDPREP", v.as_deref());
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_SENDPREP");
        if on {
            tracing::info!("queues: large late submissions split into closed groups (LARP_SENDPREP)");
        }
        on
    })
}

/// Aligns `[from, to)` outward to `crate::watch::PAGE` (64 KiB) boundaries so
/// overlap checks match the page granularity of `watch` / `Shadow::copy_stale`.
#[inline]
fn page_align(from: usize, to: usize) -> (usize, usize) {
    let page = crate::watch::PAGE;
    let mask = page - 1;
    let a = from & !mask;
    let b = to.saturating_add(mask) & !mask;
    (a, b.max(a))
}

#[derive(Default)]
struct Summary {
    weight: u64,
    /// A step that may write title memory anywhere (`Step::Run`).
    run: bool,
    /// What its steps read: `(copy_ptr for Refresh/Exact else 0, from, to, kind)` (page-aligned).
    reads: Vec<(usize, usize, usize, u8)>,
    /// What it writes for later preparation to see: `(owner_copy_ptr else 0, from, to)` (page-aligned).
    writes: Vec<(usize, usize, usize)>,
    /// Title memory ranges its buffer copies write: `(from, to)` (page-aligned).
    title_writes: Vec<(usize, usize)>,
    /// Non-carded `Shadow` pointers refreshed in this list.
    non_carded_refreshes: Vec<usize>,
}

fn summary(
    hosts: &[&super::HostList],
    line: Option<(&[(usize, usize)], &[(usize, usize, usize)])>,
) -> Summary {
    use super::Step;
    let mut s = Summary::default();
    for h in hosts {
        let d = h.deferred();
        s.weight += 1;
        for step in &d.copies {
            s.weight += 1;
            match step {
                &Step::Copy(dst, src, len, _) => {
                    s.weight += (len >> 16) as u64;
                    let src_end = src.saturating_add(len);
                    let dst_end = dst.saturating_add(len);
                    let (sa, sb) = page_align(src, src_end);
                    let (da, db) = page_align(dst, dst_end);
                    s.reads.push((0, sa, sb, K_COPY));
                    s.reads.push((0, da, db, K_COPY));
                    s.title_writes.push((da, db));
                    if let Some((w, _)) = line
                        && (super::touches(w, src, src_end) || super::touches(w, dst, dst_end))
                    {
                        s.writes.push((0, da, db));
                    }
                }
                &Step::Fill(_, src, len, _) => {
                    s.weight += (len >> 16) as u64;
                    let (sa, sb) = page_align(src, src.saturating_add(len));
                    s.reads.push((0, sa, sb, K_FILL));
                }
                &Step::HostRead(src, len, _) => {
                    let (sa, sb) = page_align(src, src.saturating_add(len));
                    s.reads.push((0, sa, sb, K_HOST));
                }
                Step::Refresh(copy, address, len, _) | Step::Exact(copy, address, len, _) => {
                    let (from, to) = (*address, address.saturating_add(*len));
                    let (pa, pb) = page_align(from, to);
                    let mine = std::sync::Arc::as_ptr(copy) as usize;
                    s.reads.push((mine, pa, pb, K_REFRESH));
                    if !copy.carded() && !s.non_carded_refreshes.contains(&mine) {
                        s.non_carded_refreshes.push(mine);
                    }
                    if matches!(step, Step::Refresh(..))
                        && let Some((w, by)) = line
                        && super::touches_other(w, by, mine, from, to)
                    {
                        for &(o, a, b) in by.iter().filter(|&&(o, a, b)| o != mine && a < to && from < b) {
                            let (oa, ob) = page_align(a.max(from), b.min(to));
                            s.writes.push((o, oa, ob));
                        }
                    }
                }
                Step::GpuWrite(copy, address, len) => {
                    let (wa, wb) = page_align(*address, address.saturating_add(*len));
                    s.writes.push((std::sync::Arc::as_ptr(copy) as usize, wa, wb));
                }
                Step::Run(_) => s.run = true,
                Step::Host(_) => {}
            }
        }
        for &(_, at, [row, rows, pitch]) in d.backs.iter() {
            if row > 0 && rows > 0 {
                let span = rows.saturating_sub(1).saturating_mul(pitch).saturating_add(row);
                let (ba, bb) = page_align(at, at.saturating_add(span));
                s.writes.push((0, ba, bb));
            }
        }
    }
    s
}

#[derive(Default)]
struct Prefix {
    written: Vec<(usize, usize)>,
    by_copy: Vec<(usize, usize, usize)>,
    read: Vec<(usize, usize)>,
    non_carded_refreshes: Vec<usize>,
}

impl Prefix {
    fn take(&mut self, s: &Summary) {
        super::join_ranges(&mut self.written, s.writes.iter().map(|&(_, a, b)| (a, b)));
        super::join_copy_ranges(&mut self.by_copy, s.writes.iter().copied());
        super::join_ranges(&mut self.read, s.reads.iter().map(|&(_, a, b, _)| (a, b)));
        for &copy in &s.non_carded_refreshes {
            if !self.non_carded_refreshes.contains(&copy) {
                self.non_carded_refreshes.push(copy);
            }
        }
    }
}

/// Whether `[from, to)` of `copy` overlaps a prefix write belonging to `copy`
/// itself.
fn touches_same(by_copy: &[(usize, usize, usize)], copy: usize, from: usize, to: usize) -> bool {
    copy != 0
        && from < to
        && by_copy
            .iter()
            .any(|&(owner, a, b)| owner == copy && a < to && b > from)
}

/// Why a cut was refused (for the admission line).
const REFUSE_RUN: usize = 0;
const REFUSE_REFRESH: usize = 1;
const REFUSE_TITLE_WRITE: usize = 2;
const REFUSE_ENV_CROSS: usize = 3;
const REFUSE_ENV_SAME: usize = 4;
const REFUSE_READ_OVER_WRITE: usize = 5;

/// Returns `true` if `rest` is closed against `p` (safe to cut before `rest`).
/// Counts each attempt and its refusal kind for the admission line.
fn is_cut_safe(p: &Prefix, rest: &[Summary]) -> bool {
    CUT_TRIES.fetch_add(1, Relaxed);
    if rest.iter().any(|s| s.run) {
        CUT_REFUSED[REFUSE_RUN].fetch_add(1, Relaxed);
        return false;
    }
    if !p.non_carded_refreshes.is_empty()
        && rest
            .iter()
            .flat_map(|s| s.non_carded_refreshes.iter())
            .any(|copy| p.non_carded_refreshes.contains(copy))
    {
        CUT_REFUSED[REFUSE_REFRESH].fetch_add(1, Relaxed);
        return false;
    }
    if rest.iter().flat_map(|s| s.title_writes.iter()).any(|&(a, b)| super::touches(&p.read, a, b)) {
        CUT_REFUSED[REFUSE_TITLE_WRITE].fetch_add(1, Relaxed);
        return false;
    }
    if p.written.is_empty() {
        CUT_ACCEPTED.fetch_add(1, Relaxed);
        return true;
    }
    // Page-aligned per-shadow refresh envelopes across the suffix
    // (`(copy, min, max, count)`), matching `Batch::add`'s widening.
    let mut envelopes: Vec<(usize, usize, usize, usize)> = Vec::new();
    for s in rest {
        for &(copy, a, b, kind) in &s.reads {
            if kind == K_REFRESH {
                if let Some(entry) = envelopes.iter_mut().find(|e| e.0 == copy) {
                    entry.1 = entry.1.min(a);
                    entry.2 = entry.2.max(b);
                    entry.3 += 1;
                } else {
                    envelopes.push((copy, a, b, 1));
                }
            }
        }
    }
    for &(copy, ea, eb, count) in &envelopes {
        if super::touches_other(&p.written, &p.by_copy, copy, ea, eb) {
            CUT_REFUSED[REFUSE_ENV_CROSS].fetch_add(1, Relaxed);
            return false;
        }
        if count > 1 && touches_same(&p.by_copy, copy, ea, eb) {
            CUT_REFUSED[REFUSE_ENV_SAME].fetch_add(1, Relaxed);
            return false;
        }
    }
    for s in rest {
        for &(_, a, b, kind) in &s.reads {
            if kind != K_REFRESH && super::touches(&p.written, a, b) {
                CUT_REFUSED[REFUSE_READ_OVER_WRITE].fetch_add(1, Relaxed);
                return false;
            }
        }
    }
    CUT_ACCEPTED.fetch_add(1, Relaxed);
    true
}

/// Computes group boundaries `[0, ..., sums.len()]` for `sums`.
fn plan_bounds(sums: &[Summary]) -> Vec<usize> {
    let n = sums.len();
    if n < 2 {
        return vec![0, n];
    }
    let total: u64 = sums.iter().map(|s| s.weight).sum();
    if total < MIN_WEIGHT {
        return vec![0, n];
    }
    let targets: [u64; PARTS - 1] = [total >> 1];
    let mut bounds = vec![0];
    let mut t = 0;
    let mut weight = 0u64;
    let mut prefix = Prefix::default();
    let mut tries = 0;
    for j in 1..n {
        weight += sums[j - 1].weight;
        prefix.take(&sums[j - 1]);
        if t >= targets.len() || weight < targets[t] {
            continue;
        }
        if is_cut_safe(&prefix, &sums[j..]) {
            bounds.push(j);
            while t < targets.len() && weight >= targets[t] {
                t += 1;
            }
        } else {
            tries += 1;
            if tries >= MAX_TRIES {
                break;
            }
        }
    }
    bounds.push(n);
    bounds
}

/// Cheap zero-allocation weight pre-check: `true` only if `hosts` reaches
/// `MIN_WEIGHT`, stopping as soon as the threshold is crossed so small
/// submissions skip cloning `line` and allocating per-list `Summary` vectors.
fn reaches_min_weight(hosts: &[Vec<&super::HostList>]) -> bool {
    let mut weight = 0u64;
    for group in hosts {
        for h in group {
            let d = h.deferred();
            weight += 1 + d.copies.len() as u64;
            if weight >= MIN_WEIGHT {
                return true;
            }
            for step in &d.copies {
                match step {
                    &super::Step::Copy(_, _, len, _) | &super::Step::Fill(_, _, len, _) => {
                        weight += (len >> 16) as u64;
                        if weight >= MIN_WEIGHT {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

/// Splits `lists` into safe closed groups when worthwhile and sends each
/// group atomically under a single `host.submitted` hold via
/// `execute_late_locked`, keeping today's guard-before-lock order.
pub(crate) fn execute(host: &super::Host, lists: &[This], queue: usize) {
    CONSIDERED.fetch_add(1, Relaxed);
    static MAX: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let max = *MAX.get_or_init(|| std::env::var("LARP_SEND_AS_PREPARED_MAX_INFLIGHT")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    if max != 0 && !should_split(host.signalled[queue].load(std::sync::atomic::Ordering::Acquire), max,
        || unsafe { host.fences[queue].GetCompletedValue() }) {
        single(host, lists, queue);
        return;
    }
    let n = lists.len();
    if n < 2 || (1..n).any(|i| !lists[i].is_null() && lists[..i].contains(&lists[i])) {
        WHOLE_SMALL_DUP.fetch_add(1, Relaxed);
        single(host, lists, queue);
        return;
    }
    let hosts: Vec<Vec<&super::HostList>> = lists.iter().map(|&l| crate::list::host_lists_of(l)).collect();
    if !reaches_min_weight(&hosts) {
        WHOLE_BELOW_WEIGHT.fetch_add(1, Relaxed);
        single(host, lists, queue);
        return;
    }
    // Today's order: sweep outside the lock, then the guards, then submitted.
    host.sweep(true);
    // Drop after both the stock submission lock and the ActiveGuards.
    let mut trace = crate::texevents::DrainTraceBatch::default();
    let mut guards = [Some(super::enter_submit_guard()), Some(super::enter_submit_guard())];
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    let (written, by_copy) = {
        let line = super::line();
        (line.written.clone(), line.by_copy.clone())
    };
    let sums: Vec<Summary> = hosts.iter().map(|h| summary(h, Some((&written, &by_copy)))).collect();
    let bounds = plan_bounds(&sums);
    if bounds.len() - 1 >= PARTS {
        SPLIT.fetch_add(1, Relaxed);
    } else {
        WHOLE_NO_CUT.fetch_add(1, Relaxed);
    }
    for (gi, pair) in bounds.windows(2).enumerate() {
        let active = guards[gi].take().expect("one guard per group");
        let (taken, order) = crate::list::detach(&lists[pair[0]..pair[1]]);
        host.execute_late_locked(
            &mut submitted,
            taken,
            order,
            queue,
            [0; 2],
            active,
            std::time::Instant::now(),
            &mut trace,
        );
    }
    // An unused guard (a single group) drops here: ActiveGuard's abort path.
}

/// Today's path: one `execute_late` submission for the whole prefix.
fn single(host: &super::Host, lists: &[This], queue: usize) {
    let (taken, order) = crate::list::detach(lists);
    host.execute_late(taken, order, queue, [0; 2]);
}

/// Admission of the split mechanism (only while the switch is on):
/// considered = split + whole(small/dup) + whole(below weight) + whole(no
/// safe cut), unaccounted 0; cut tries = accepted + refused by kind.
static CONSIDERED: AtomicU64 = AtomicU64::new(0);
static SPLIT: AtomicU64 = AtomicU64::new(0);
static WHOLE_SMALL_DUP: AtomicU64 = AtomicU64::new(0);
static WHOLE_BELOW_WEIGHT: AtomicU64 = AtomicU64::new(0);
static WHOLE_NO_CUT: AtomicU64 = AtomicU64::new(0);
static CUT_TRIES: AtomicU64 = AtomicU64::new(0);
static CUT_ACCEPTED: AtomicU64 = AtomicU64::new(0);
static CUT_REFUSED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(crate) fn report(frames: f64) {
    if !on() {
        return;
    }
    let considered = CONSIDERED.load(Relaxed);
    let split = SPLIT.load(Relaxed);
    let small = WHOLE_SMALL_DUP.load(Relaxed);
    let below = WHOLE_BELOW_WEIGHT.load(Relaxed);
    let nocut = WHOLE_NO_CUT.load(Relaxed);
    let unaccounted = considered - split - small - below - nocut;
    let tries = CUT_TRIES.load(Relaxed);
    let accepted = CUT_ACCEPTED.load(Relaxed);
    let r: Vec<u64> = CUT_REFUSED.iter().map(|c| c.load(Relaxed)).collect();
    let per = |v: u64| v as f64 / frames;
    tracing::debug!(
        "sendprep (LARP_SENDPREP): {:.2} considered/frame = {:.2} split + {:.2} small/dup + {:.2} below-weight \
         + {:.2} no-safe-cut (unaccounted {unaccounted}); cut tries {tries} = accepted {accepted} + refused \
         run/refresh/title-write/env-cross/env-same-widened/read-over-write {}/{}/{}/{}/{}/{}",
        per(considered),
        per(split),
        per(small),
        per(below),
        per(nocut),
        r[0], r[1], r[2], r[3], r[4], r[5],
    );
    debug_assert_eq!(unaccounted, 0, "sendprep admission unaccounted");
    debug_assert_eq!(tries, accepted + r.iter().sum::<u64>(), "sendprep cut tries unaccounted");
}

/// Test accessors for the admission counters.
#[cfg(test)]
pub(crate) fn split_count() -> u64 {
    SPLIT.load(Relaxed)
}

#[cfg(test)]
mod tests {
    use super::{K_COPY, K_REFRESH, Prefix, Summary, is_cut_safe, page_align, plan_bounds};

    #[test]
    fn splits_independent_heavy_lists_into_groups() {
        let sums: Vec<Summary> = (0..8)
            .map(|_| Summary { weight: 20, ..Default::default() })
            .collect();
        let bounds = plan_bounds(&sums);
        assert_eq!(bounds, vec![0, 4, 8]);
    }

    #[test]
    fn refuses_cut_when_suffix_has_run_or_overlapping_write() {
        // Suffix with `Step::Run` blocks all cuts before it.
        let mut sums: Vec<Summary> = (0..8)
            .map(|_| Summary { weight: 20, ..Default::default() })
            .collect();
        sums[7].run = true;
        assert_eq!(plan_bounds(&sums), vec![0, 8]);

        // Suffix title write overlapping prefix read (even on different bytes
        // within the same 64 KiB watch::PAGE) blocks the cut.
        let mut sums2: Vec<Summary> = (0..4)
            .map(|_| Summary { weight: 32, ..Default::default() })
            .collect();
        let (ra, rb) = page_align(0x10_0000, 0x10_0100);
        let (wa, wb) = page_align(0x10_8000, 0x10_8100);
        sums2[0].reads.push((0, ra, rb, K_COPY));
        sums2[3].title_writes.push((wa, wb));
        assert_eq!(plan_bounds(&sums2), vec![0, 4]);

        // Suffix refresh of another copy overlapping prefix GPU write blocks cut,
        // while same-copy refresh (carded) allows cut.
        let mut sums3: Vec<Summary> = (0..4)
            .map(|_| Summary { weight: 32, ..Default::default() })
            .collect();
        sums3[0].writes.push((0xAAA, 0x40000, 0x50000));
        sums3[3].reads.push((0xBBB, 0x40000, 0x50000, K_REFRESH));
        assert_eq!(plan_bounds(&sums3), vec![0, 4]);

        sums3[3].reads[0].0 = 0xAAA;
        assert!(plan_bounds(&sums3).len() > 2);

        // Non-carded shadow refreshed in both prefix and suffix blocks the cut.
        let mut sums4: Vec<Summary> = (0..4)
            .map(|_| Summary { weight: 32, ..Default::default() })
            .collect();
        sums4[0].non_carded_refreshes.push(0xCCC);
        sums4[3].non_carded_refreshes.push(0xCCC);
        assert_eq!(plan_bounds(&sums4), vec![0, 4]);
    }

    #[test]
    fn refuses_cut_when_disjoint_suffix_refreshes_envelope_covers_prefix_write() {
        // Same-copy envelope case: prefix GpuWrite(S, 0x40000..0x50000);
        // suffix Refresh(S, 0x30000..0x31000) and Refresh(S, 0x60000..0x61000).
        // Neither touches the prefix write alone, but Batch::add widens S's
        // refresh to [0x30000..0x61000), covering it. Both cuts refused.
        let mut sums: Vec<Summary> = (0..3)
            .map(|_| Summary { weight: 32, ..Default::default() })
            .collect();
        sums[0].writes.push((0xAAA, 0x40000, 0x50000));
        sums[1].reads.push((0xAAA, 0x30000, 0x31000, K_REFRESH));
        sums[2].reads.push((0xAAA, 0x30000, 0x31000, K_REFRESH));
        sums[2].reads.push((0xAAA, 0x60000, 0x61000, K_REFRESH));

        let mut p1 = Prefix::default();
        p1.take(&sums[0]);
        assert!(!is_cut_safe(&p1, &sums[1..]));

        p1.take(&sums[1]);
        assert!(!is_cut_safe(&p1, &sums[2..]));
        assert_eq!(plan_bounds(&sums), vec![0, 3]);

        // Cross-copy envelope case.
        let mut cross: Vec<Summary> = (0..2)
            .map(|_| Summary { weight: 64, ..Default::default() })
            .collect();
        cross[0].writes.push((0xAAA, 0x40000, 0x50000));
        cross[1].reads.push((0xBBB, 0x30000, 0x31000, K_REFRESH));
        cross[1].reads.push((0xBBB, 0x60000, 0x61000, K_REFRESH));
        assert_eq!(plan_bounds(&cross), vec![0, 2]);
    }
}