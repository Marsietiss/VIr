//! OWN-LEADS-1 (C), `LARP_MESH_BATCH=count` (launch, read once; default off: nothing here runs).
//!
//! Lead: NSIGHT-TRACE-2 (MEASURED, frame 1): ~1,985 mesh dispatches a frame launch 102,550 mesh
//! warps, <= 52 warps a dispatch against ~670 the card holds; 80% of mesh time at SM < 10%.
//! Raising warps per launch means merging consecutive compatible mesh draws into one launch.
//!
//! This step is the census of the population such a merge can act on, from the title's own
//! command stream: a RUN is consecutive mesh draws on one list with the same pipeline and nothing
//! between them that orders or changes the output (any other draw or dispatch, a barrier, a
//! render-target change, a pipeline change). Per 5 s: mesh draws, runs, the run-length histogram,
//! how many draws in runs changed their root arguments between draws (a merge must give each
//! draw its own: per-draw root data indexed by draw), and direct vs indirect.
//!
//! Why a census before the merge (the merge's own limits, labelled):
//! - the title's mesh programs read their user data through descriptor TABLES (root tables 4/5,
//!   `native.rs` contracts); a D3D12 indirect command can change root constants and root
//!   descriptors per command, never a descriptor table: one host ExecuteIndirect over draws whose
//!   tables differ needs the translated program to read its table base from a per-draw record
//!   (a translator + root-signature change). **I_Lim** (our root layout), not H_Lim.
//! - a merged launch renumbers groups (the second draw's groups see ids after the first's): exact
//!   only with the per-draw group base given to the program (as `USER_GROUP_BASE` does for compute
//!   parts, `indirect.rs`). **I_Lim**.
//! - whether consecutive small mesh launches already overlap on the card (no barrier between) is
//!   not shown by the trace (draws have no hardware range in GPU Trace: H_Lim of the tool); the
//!   run lengths here bound what a merge could change. **U_Lim** until measured.
//!
//! Log line (target `larp_gpu::mesh_batch`): `mesh batch census (LARP_MESH_BATCH=count): ...`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = matches!(
            std::env::var("LARP_MESH_BATCH").ok().map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("count" | "1" | "on")
        );
        if on {
            tracing::info!(target: "larp_gpu::mesh_batch", "mesh batch census (LARP_MESH_BATCH=count): on (counts only; no draw changes)");
        }
        on
    })
}

/// The open run of one list.
#[derive(Clone, Copy, Default)]
pub(crate) struct Run {
    pipeline: usize,
    roots: u64,
    len: u32,
    roots_changed: u32,
}

thread_local! {
    static RUNS: RefCell<HashMap<usize, Run>> = RefCell::new(HashMap::new());
}

/// Run lengths: 1, 2-3, 4-7, 8-15, 16-31, 32+.
const BINS: usize = 6;
static HIST: [AtomicU64; BINS] = [const { AtomicU64::new(0) }; BINS];
/// Draws in runs of 2 or more (the mergeable draws) and, of them, those whose roots changed.
static CLOSED: AtomicU64 = AtomicU64::new(0);
static IN_RUNS: AtomicU64 = AtomicU64::new(0);
static ROOTS_CHANGED: AtomicU64 = AtomicU64::new(0);
static MESH: AtomicU64 = AtomicU64::new(0);
static DIRECT_GROUPS: AtomicU64 = AtomicU64::new(0);
static WARPS: AtomicU64 = AtomicU64::new(0);
static SAMPLED: AtomicU64 = AtomicU64::new(0);

// PSVRuntimeInfo2 NumThreadsX/Y/Z. Reject older layouts and invalid dimensions.
pub(crate) fn threads(data: &[u8]) -> Option<u32> {
    let at = |i: usize| Some(u32::from_le_bytes(data.get(i..i + 4)?.try_into().ok()?));
    if at(0)? < 48 { return None; }
    let n = at(40)?.checked_mul(at(44)?)?.checked_mul(at(48)?)?;
    (1..=128).contains(&n).then_some(n)
}

#[test]
fn mesh_threads_require_complete_runtime_info() {
    let mut d = [0u8; 52];
    d[40] = 32;
    d[44] = 2;
    d[48] = 1;
    assert_eq!(threads(&d), None);
    d[0] = 48;
    assert_eq!(threads(&d), Some(64));
    assert_eq!(threads(&d[..51]), None);
    d[48] = 3;
    assert_eq!(threads(&d), None);
}

static DIRECT: AtomicU64 = AtomicU64::new(0);
static INDIRECT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn bin(len: u32) -> usize {
    match len {
        0 | 1 => 0,
        2..=3 => 1,
        4..=7 => 2,
        8..=15 => 3,
        16..=31 => 4,
        _ => 5,
    }
}

fn close(run: Run) {
    if run.len == 0 {
        return;
    }
    CLOSED.fetch_add(u64::from(run.len), Relaxed);
    HIST[bin(run.len)].fetch_add(1, Relaxed);
    if run.len >= 2 {
        IN_RUNS.fetch_add(u64::from(run.len), Relaxed);
        ROOTS_CHANGED.fetch_add(u64::from(run.roots_changed), Relaxed);
    }
}

/// Pure: the run after a mesh draw of `pipeline` with root arguments `roots` (a digest) on a list
/// whose open run is `run`; returns the run to close, if one ends.
pub(crate) fn step(run: &mut Run, pipeline: usize, roots: u64) -> Option<Run> {
    if run.len > 0 && run.pipeline == pipeline {
        if run.roots != roots {
            run.roots_changed += 1;
            run.roots = roots;
        }
        run.len += 1;
        return None;
    }
    let old = *run;
    *run = Run { pipeline, roots, len: 1, roots_changed: 0 };
    (old.len > 0).then_some(old)
}

/// A mesh draw recorded on `list` (`groups`: a direct dispatch's groups; `None`: indirect).
pub(crate) fn mesh(list: usize, pipeline: usize, roots: u64, groups: Option<u32>, threads: Option<u32>) {
    MESH.fetch_add(1, Relaxed);
    match groups {
        Some(g) => {
            if let Some(t) = threads {
                WARPS.fetch_add(u64::from(g) * u64::from(t.div_ceil(32)), Relaxed);
                SAMPLED.fetch_add(1, Relaxed);
            }
            DIRECT.fetch_add(1, Relaxed);
            DIRECT_GROUPS.fetch_add(u64::from(g), Relaxed);
        }
        None => {
            INDIRECT.fetch_add(1, Relaxed);
        }
    }
    let closed = RUNS.with(|r| step(r.borrow_mut().entry(list).or_default(), pipeline, roots));
    if let Some(c) = closed {
        close(c);
    }
    report_maybe();
}

/// Anything on `list` that ends a run (another draw or dispatch, a barrier, new targets, close).
pub(crate) fn other(list: usize) {
    let closed = RUNS.with(|r| r.borrow_mut().remove(&list));
    if let Some(c) = closed {
        close(c);
    }
}

fn report_maybe() {
    static LAST: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    let Ok(mut last) = LAST.try_lock() else { return };
    let now = Instant::now();
    if last.is_some_and(|t| now.duration_since(t).as_secs() < 5) {
        return;
    }
    let secs = last.map_or(5.0, |t| now.duration_since(t).as_secs_f64());
    *last = Some(now);
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let h: Vec<u64> = HIST.iter().map(take).collect();
    let (mesh, inr, rc, d, dg, ind) = (take(&MESH), take(&IN_RUNS), take(&ROOTS_CHANGED), take(&DIRECT), take(&DIRECT_GROUPS), take(&INDIRECT));
    let runs: u64 = h.iter().sum();
    let closed = take(&CLOSED);
    let (warps, samples) = (take(&WARPS), take(&SAMPLED));
    let mean_warps = warps as f64 / samples.max(1) as f64;
    tracing::info!(
        target: "larp_gpu::mesh_batch",
        "mesh batch census (LARP_MESH_BATCH=count) over {secs:.1} s: mesh draws {mesh} (direct {d}, mean groups {:.1}, estimated warps/direct dispatch {mean_warps:.2} over {samples} known; indirect {ind} unsampled), \
         closed runs {runs} ({closed} draws, mean length {:.2}); run lengths 1:{} 2-3:{} 4-7:{} 8-15:{} 16-31:{} 32+:{}; draws in runs >= 2: {inr} \
         ({:.1}%), of which root arguments changed from the draw before: {rc}",
        if d == 0 { 0.0 } else { dg as f64 / d as f64 },
        if runs == 0 { 0.0 } else { closed as f64 / runs as f64 },
        h[0], h[1], h[2], h[3], h[4], h[5],
        if closed == 0 { 0.0 } else { 100.0 * inr as f64 / closed as f64 },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_end_at_a_pipeline_change_and_count_root_changes() {
        let mut r = Run::default();
        assert!(step(&mut r, 1, 10).is_none());
        assert!(step(&mut r, 1, 10).is_none());
        assert!(step(&mut r, 1, 11).is_none());
        assert_eq!((r.len, r.roots_changed), (3, 1));
        let closed = step(&mut r, 2, 11).expect("a pipeline change closes the run");
        assert_eq!((closed.len, closed.roots_changed), (3, 1));
        assert_eq!(r.len, 1);
        // must fail: a run that never closes would count one draw per run
        assert_ne!(bin(closed.len), bin(1));
    }

    #[test]
    fn bins() {
        assert_eq!([1, 2, 3, 4, 8, 16, 32, 999].map(bin), [0, 1, 1, 2, 3, 4, 5, 5]);
    }
}
