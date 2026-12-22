//! How long a thread was on a core, from the cycles the system counts for it. Time by the clock less
//! this is time the thread waited or had been set aside for another, whatever it says it was doing.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

type Handle = *mut core::ffi::c_void;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryThreadCycleTime(thread: Handle, cycles: *mut u64) -> i32;
}

fn cycles(thread: Handle) -> u64 {
    let mut cycles = 0;
    // SAFETY: a thread's handle, and a value of our own to write to (left alone on a failure).
    unsafe { QueryThreadCycleTime(thread, &mut cycles) };
    cycles
}

fn counter() -> u64 {
    // SAFETY: a plain read of the time stamp counter, which the system counts threads' cycles in.
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// Cycles the calling thread has run.
pub(crate) fn mine() -> u64 {
    // (So that a later [`time`] has the rate without a wait.)
    began();
    // SAFETY: the pseudo handle of this thread.
    cycles(unsafe { windows_sys::Win32::System::Threading::GetCurrentThread() })
}

/// A thread whose cycles any thread may ask for.
pub(crate) struct Thread(Handle);

// SAFETY: a handle is the process's, not a thread's; it is only asked with, and never closed.
unsafe impl Send for Thread {}
// SAFETY: as above.
unsafe impl Sync for Thread {}

impl Thread {
    /// The calling thread.
    pub(crate) fn current() -> Option<Thread> {
        use windows_sys::Win32::System::Threading::{GetCurrentThreadId, OpenThread, THREAD_QUERY_LIMITED_INFORMATION};
        began();
        // SAFETY: plain calls.
        let handle = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, GetCurrentThreadId()) };
        (!handle.is_null()).then_some(Thread(handle))
    }

    pub(crate) fn cycles(&self) -> u64 {
        cycles(self.0)
    }
}

/// When the counter was first looked at: the rate is taken from there.
fn began() -> &'static (u64, Instant) {
    static BEGAN: OnceLock<(u64, Instant)> = OnceLock::new();
    BEGAN.get_or_init(|| (counter(), Instant::now()))
}

/// `cycles` as time.
pub(crate) fn time(cycles: u64) -> Duration {
    /// Less than this and the rate is not known well enough: a first call waits for it, once.
    const LEAST: Duration = Duration::from_millis(5);
    let &(counted, at) = began();
    if at.elapsed() < LEAST {
        std::thread::sleep(LEAST);
    }
    let ns = at.elapsed().as_nanos() as f64 / counter().saturating_sub(counted).max(1) as f64;
    Duration::from_nanos((cycles as f64 * ns) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thread that works is on a core for that long (never longer than the clock says), one that sleeps
    /// is not; and another thread can ask.
    #[test]
    fn work_is_on_a_core_and_sleep_is_not() {
        let (tell, told) = std::sync::mpsc::channel();
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            tell.send(Thread::current().expect("a handle of its own")).unwrap();
            let (from, began) = (mine(), Instant::now());
            while began.elapsed() < Duration::from_millis(40) {
                std::hint::spin_loop();
            }
            let worked = (time(mine() - from), began.elapsed());
            let from = mine();
            std::thread::sleep(Duration::from_millis(40));
            let slept = time(mine() - from);
            wait.recv().unwrap();
            (worked, slept)
        });
        let thread = told.recv().unwrap();
        std::thread::sleep(Duration::from_millis(60));
        let seen = time(thread.cycles());
        go.send(()).unwrap();
        let ((worked, by_clock), slept) = worker.join().unwrap();
        println!("40 ms of work: {worked:?} on a core in {by_clock:?}; 40 ms of sleep: {slept:?}; asked from outside {seen:?}");
        assert!(worked > Duration::from_millis(20) && worked < by_clock + Duration::from_millis(2), "{worked:?} of {by_clock:?}");
        assert!(slept < Duration::from_millis(4), "{slept:?}");
        assert!(seen > Duration::from_millis(20), "{seen:?}");
    }
}
