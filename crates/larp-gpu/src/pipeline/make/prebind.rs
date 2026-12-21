//! PERF/LOWS-1, `LARP_PIPELINE_PREBIND` (on by default since 21 Dec, `0` turns it off; read once): once the menu's hold ends
//! ("pipelines: every queued one is made, the title gets its input"), a thread of ours binds
//! each resident host pipeline once (`SetPipelineState`) on a direct command list that is
//! closed and never executed, so that whatever the driver does at a pipeline's first bind on
//! the CPU is paid at the menu rather than at its first draw in play.
//!
//! What is known (the D3D12 documentation): recording into a command list that is closed and
//! never submitted is valid; `ID3D12CommandAllocator::Reset` needs only that no list recorded
//! with it is still executing on the GPU (none ever is here) and that none is recording (each
//! is closed first). `SetPipelineState` takes graphics and compute pipelines on a direct list,
//! and needs no root signature or other state. Pipelines are free-threaded and immutable, so
//! binding them here beside the title's own use is safe.
//!
//! What is a guess (labelled U_Lim): that the driver does any lasting per-pipeline work at a
//! bind while recording. The documentation says pipeline state objects exist so that the
//! driver can do its work when they are created; work a driver defers to the first execution
//! of a list, or redoes per list, is not paid by this. Only a run shows it: first-draw waits
//! and hitch counts with and without the switch, the same scene.
//!
//! Bounded: lists of [`CHUNK`] binds, each closed and its allocator reset before the next
//! (the recording memory of one chunk at a time), and at most [`BUDGET`] of wall time; below
//! normal priority, never on the presenting thread. One log line: how many were bound, of
//! how many, in how many milliseconds.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

/// Binds recorded per list before it is closed and its allocator reset.
pub(super) const CHUNK: usize = 1024;

/// The most wall time the binding takes; the rest are left unbound (and said so).
pub(super) const BUDGET: Duration = Duration::from_secs(20);

/// Whether `LARP_PIPELINE_PREBIND` asks for the binding (one start line when set).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var_os("LARP_PIPELINE_PREBIND");
        let on = super::lows_on_unless_off("LARP_PIPELINE_PREBIND", raw.as_deref());
        if raw.is_some() {
            tracing::info!(
                on,
                "pipelines (LARP_PIPELINE_PREBIND): the resident pipelines are bound once on a list never executed \
                 when the menu's hold ends"
            );
        }
        on
    })
}

/// Whether the binding goes on after `bound` of `total` in `elapsed`.
pub(super) fn goes_on(bound: usize, total: usize, elapsed: Duration) -> bool {
    bound < total && elapsed < BUDGET
}

/// The hold ended: with the switch on, starts the binding on a thread of its own; whether it
/// started. Off: nothing, and nothing is read but the switch.
pub(super) fn start() -> bool {
    if !on() {
        return false;
    }
    std::thread::Builder::new()
        .name("larp-pipelines-prebind".into())
        .spawn(run)
        .map_err(|e| tracing::warn!(error = %e, "pipelines (LARP_PIPELINE_PREBIND): no thread to bind on"))
        .is_ok()
}

/// The resident host pipelines: those made and kept (`Pending::made`), graphics and compute.
fn resident() -> Vec<ID3D12PipelineState> {
    let shared = super::SHARED.lock().unwrap_or_else(|e| e.into_inner());
    shared
        .as_ref()
        .map(|all| {
            all.values()
                // (`LARP_PIPELINE_STREAM`: a held one too, by a reference of its own. Off: none.)
                .filter_map(|p| p.made.get().and_then(Option::as_ref).map(|h| h.pso.clone()).or_else(|| p.held_pso()))
                .collect()
        })
        .unwrap_or_default()
}

fn run() {
    use windows::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
    };
    // SAFETY: this thread's pseudo-handle.
    let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    let began = Instant::now();
    let psos = resident();
    let total = psos.len();
    let Some(host) = crate::host::host() else {
        tracing::warn!("pipelines (LARP_PIPELINE_PREBIND): no host device; nothing bound");
        return;
    };
    let device = &host.device;
    // SAFETY: plain creations on the host's device.
    let allocator: ID3D12CommandAllocator = match unsafe {
        device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
    } {
        Ok(a) => a,
        Err(e) => {
            tracing::warn!(error = %e, "pipelines (LARP_PIPELINE_PREBIND): no command allocator; nothing bound");
            return;
        }
    };
    // SAFETY: as above; the list starts recording with no pipeline.
    let list: ID3D12GraphicsCommandList = match unsafe {
        device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
    } {
        Ok(l) => l,
        Err(e) => {
            tracing::warn!(error = %e, "pipelines (LARP_PIPELINE_PREBIND): no command list; nothing bound");
            return;
        }
    };
    let (mut bound, mut lists, mut failed) = (0usize, 1usize, false);
    // Whether the list is recording (it is from its creation).
    let mut recording = true;
    for pso in &psos {
        if !goes_on(bound, total, began.elapsed()) {
            break;
        }
        if !recording {
            // SAFETY: the list was closed and never executed: nothing recorded with the
            // allocator is recording or in flight.
            if unsafe { allocator.Reset() }.is_err()
                || unsafe { list.Reset(&allocator, None) }.is_err()
            {
                failed = true;
                break;
            }
            recording = true;
            lists += 1;
        }
        // SAFETY: a pipeline of the host's device, alive (cloned) for the call.
        unsafe { list.SetPipelineState(pso) };
        bound += 1;
        if bound % CHUNK == 0 {
            // SAFETY: the list is recording; closed, it is never executed.
            failed = unsafe { list.Close() }.is_err();
            recording = false;
            if failed {
                break;
            }
        }
    }
    if recording {
        // SAFETY: as above.
        failed |= unsafe { list.Close() }.is_err();
    }
    drop(list);
    drop(allocator);
    tracing::info!(
        bound,
        resident = total,
        lists,
        chunk = CHUNK,
        ms = began.elapsed().as_millis() as u64,
        stopped_by_budget = bound < total && !failed,
        failed,
        "pipelines (LARP_PIPELINE_PREBIND): resident pipelines bound once on a list never executed"
    );
}
