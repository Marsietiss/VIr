//! An optional variant's pipeline (the 64/64 mesh form, the mesh split, `LARP_SPEC`), as its
//! callers keep it per title pipeline: a [`Slot`].
//!
//! Off (`LARP_VARIANT_NO_WAIT=0`; unset is on since 2026-12-13): the variant's shader is
//! translated and its pending made by the draw that first asks, with its caller's map locked
//! ([`Slot::now`]), as before.
//!
//! With `LARP_VARIANT_NO_WAIT` unset or `1` ([`super::make::variant_no_wait`]) no drawing thread
//! translates one or waits for one: the first ask hands the translation to one thread of its own
//! (`larp-variants`, below normal priority; [`Slot::later`]) and the draw goes on with the
//! program's own pipeline. A later draw finds the slot preparing, rejected (the variant does not
//! translate, or equals the program's own) or prepared; a prepared one is asked for without a
//! wait (`super::make::ready_variant`) and bound once the workers have made it. Every draw until
//! then has the program's own pipeline, so none loses its geometry.
//! performance audit 4.2 / NVIDIA-AUDIT hand-off 2: one cold `-ms64` create held a frame 44.3 s; the
//! translation also ran under the global variant map's lock, so draws of other keys queued.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use super::make::Pending;

/// Where an optional variant stands.
pub(crate) enum State<'a> {
    /// Being translated on the variants' thread ([`Slot::later`] only).
    Preparing,
    /// None: the program's own pipeline is used, for good.
    Rejected,
    /// Its pending: asked for and made by the workers, bound once made.
    Prepared(&'a Arc<Pending>),
}

/// One optional variant of a title pipeline's stage.
pub(crate) struct Slot {
    pending: OnceLock<Option<Arc<Pending>>>,
    /// [`Slot::later`]: what it is (for its lines), when it was asked, how long its preparation
    /// took (ms), and whether a draw has bound it yet.
    what: String,
    asked: Option<Instant>,
    prepared_ms: AtomicU64,
    adopted: AtomicBool,
}

impl Slot {
    /// A slot prepared already (by the asking draw: the switch off).
    pub(crate) fn now(prepared: Option<Arc<Pending>>) -> Arc<Slot> {
        Arc::new(Slot {
            pending: OnceLock::from(prepared),
            what: String::new(),
            asked: None,
            prepared_ms: AtomicU64::new(0),
            adopted: AtomicBool::new(false),
        })
    }

    /// A slot `prepare` fills on the variants' thread; [`State::Preparing`] until then. A thread
    /// that cannot be had, or a `prepare` that panics, leaves it rejected.
    pub(crate) fn later(what: String, prepare: impl FnOnce() -> Option<Arc<Pending>> + Send + 'static) -> Arc<Slot> {
        let slot = Arc::new(Slot {
            pending: OnceLock::new(),
            what,
            asked: Some(Instant::now()),
            prepared_ms: AtomicU64::new(0),
            adopted: AtomicBool::new(false),
        });
        let filled = slot.clone();
        let job: Job = Box::new(move || {
            let began = Instant::now();
            let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(prepare)).unwrap_or_else(|_| {
                tracing::warn!(variant = %filled.what, "optional variant: its preparation panicked, the program's own is used");
                None
            });
            filled.prepared_ms.store(began.elapsed().as_millis() as u64, Ordering::Relaxed);
            let _ = filled.pending.set(made);
        });
        if !send(job) {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!("optional variants: no thread to prepare them, the programs' own are used"));
            let _ = slot.pending.set(None);
        }
        slot
    }

    pub(crate) fn state(&self) -> State<'_> {
        match self.pending.get() {
            None => State::Preparing,
            Some(None) => State::Rejected,
            Some(Some(p)) => State::Prepared(p),
        }
    }

    /// A draw bound the variant: the first bind of a [`Slot::later`] one is said, with the time
    /// from the first ask and its preparation's part.
    pub(crate) fn adopted(&self) {
        let Some(asked) = self.asked else { return };
        if !self.adopted.load(Ordering::Relaxed) && !self.adopted.swap(true, Ordering::Relaxed) {
            ADOPTED.fetch_add(1, Ordering::Relaxed);
            tracing::info!(
                variant = %self.what,
                ms_since_asked = asked.elapsed().as_millis() as u64,
                ms_translating = self.prepared_ms.load(Ordering::Relaxed),
                "optional variant: bound, its program's own pipeline drawn until now (LARP_VARIANT_NO_WAIT)"
            );
        }
    }
}

/// Variants bound since the start ([`Slot::adopted`]).
static ADOPTED: AtomicU64 = AtomicU64::new(0);

type Job = Box<dyn FnOnce() + Send>;

/// Gives `job` to the variants' thread, started on first use; whether it went.
fn send(job: Job) -> bool {
    static RUNNER: OnceLock<Option<Mutex<Sender<Job>>>> = OnceLock::new();
    let runner = RUNNER.get_or_init(|| {
        let (sender, jobs) = channel::<Job>();
        let mut builder = std::thread::Builder::new().name("larp-variants".into());
        // The translator's recursion needs what a pipeline worker has.
        if let Some(stack) = super::make::worker_stack() {
            builder = builder.stack_size(stack);
        }
        let spawned = builder.spawn(move || {
            // Below the title's threads, as a pipeline worker in play.
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }
            for job in jobs {
                job();
            }
        });
        match spawned {
            Ok(_) => Some(Mutex::new(sender)),
            Err(e) => {
                tracing::warn!(error = %e, "optional variants: no thread to prepare them");
                None
            }
        }
    });
    runner.as_ref().is_some_and(|s| s.lock().unwrap_or_else(|e| e.into_inner()).send(job).is_ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn pending(name: &str) -> Arc<Pending> {
        let shader = Arc::new(super::super::Shader {
            stage: "mesh",
            hash: name.to_owned(),
            container: crate::pipeline::bytes::ShaderBytes::default(),
            builder: OnceLock::new(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            lists: OnceLock::new(),
            unreplaced: OnceLock::new(),
            rounding: Default::default(),
        });
        Arc::new(Pending::new(vec![shader], None))
    }

    /// `later`: the asking thread returns at once while a slow translation runs elsewhere, and
    /// sees it preparing, then prepared; a rejection and a panic leave it rejected. `now`: the
    /// answer given, never preparing (the switch off, as before). Must fail: the slow
    /// preparation run on the asking thread.
    #[test]
    fn a_slot_is_prepared_off_the_asking_thread() {
        let began = Instant::now();
        let p = pending("v-ms64");
        let given = p.clone();
        let slot = Slot::later("v-ms64".into(), move || {
            std::thread::sleep(Duration::from_millis(300));
            Some(given)
        });
        assert!(began.elapsed() < Duration::from_millis(150), "asked on this thread: {:?}", began.elapsed());
        assert!(matches!(slot.state(), State::Preparing));
        let deadline = Instant::now() + Duration::from_secs(30);
        while matches!(slot.state(), State::Preparing) {
            assert!(Instant::now() < deadline, "never prepared");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(matches!(slot.state(), State::Prepared(q) if Arc::ptr_eq(q, &p)));
        assert!(slot.prepared_ms.load(Ordering::Relaxed) >= 250);

        let wait = |s: &Slot| {
            let deadline = Instant::now() + Duration::from_secs(30);
            while matches!(s.state(), State::Preparing) {
                assert!(Instant::now() < deadline, "never prepared");
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        let rejected = Slot::later("none".into(), || None);
        wait(&rejected);
        assert!(matches!(rejected.state(), State::Rejected));
        let panicked = Slot::later("panics".into(), || panic!("planted"));
        wait(&panicked);
        assert!(matches!(panicked.state(), State::Rejected));
        // The thread survives a panicked job.
        let after = Slot::later("after".into(), || None);
        wait(&after);

        assert!(matches!(Slot::now(None).state(), State::Rejected));
        assert!(matches!(Slot::now(Some(p.clone())).state(), State::Prepared(_)));
    }
}
