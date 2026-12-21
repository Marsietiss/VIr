//! Independent, opt-in WDDM process class experiment; no focus, CPU class, or driver changes.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mode {
    Observe,
    RequestHigh,
}

fn mode(value: Option<&std::ffi::OsStr>) -> Option<Mode> {
    use std::ffi::OsStr;
    match value {
        Some(value) if value == OsStr::new("0") => Some(Mode::Observe),
        Some(value) if value == OsStr::new("1") => Some(Mode::RequestHigh),
        _ => None,
    }
}

#[derive(Debug, Eq, PartialEq)]
enum Outcome {
    Observed(Result<i32, u32>),
    Preserved(Result<i32, u32>),
    Attempted {
        set: Result<(), u32>,
        after: Result<i32, u32>,
        restored_after_unknown: Option<Result<(), u32>>,
    },
}

fn attempt(
    mode: Mode,
    normal: i32,
    high: i32,
    mut get: impl FnMut() -> Result<i32, u32>,
    mut set: impl FnMut(i32) -> Result<(), u32>,
) -> Outcome {
    let before = get();
    if mode == Mode::Observe {
        return Outcome::Observed(before);
    }
    // Never override a user/OS-supplied non-Normal class, or guess an
    // unobservable default. A return to stock is a fresh launch without 1.
    if before != Ok(normal) {
        return Outcome::Preserved(before);
    }
    let status = set(high);
    let after = get();
    // A successful set but failed verification leaves the change unknown.
    // Once, at startup before queues, try restoring our captured Normal value.
    let restored_after_unknown = if status.is_ok() && after.is_err() {
        Some(set(normal))
    } else {
        None
    };
    Outcome::Attempted { set: status, after, restored_after_unknown }
}

/// Run once during application startup, before creating graphics work.
/// Unset is silent and makes no WDDM call. 0 observes; 1 requests High only
/// from an observed Normal. This setting does not affect the HighQoS experiment.
pub fn startup() {
    use windows_sys::Wdk::Graphics::Direct3D::{
        D3DKMT_SCHEDULINGPRIORITYCLASS_HIGH, D3DKMT_SCHEDULINGPRIORITYCLASS_NORMAL,
        D3DKMTGetProcessSchedulingPriorityClass, D3DKMTSetProcessSchedulingPriorityClass,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let Some(mode) = mode(std::env::var_os("LARP_UNFOCUSED_WDDM_HIGH").as_deref()) else { return };
    // SAFETY: pseudo-handle for our own process; never passed another PID.
    let own = unsafe { GetCurrentProcess() };
    let get = || {
        let mut class = -1;
        // SAFETY: class is a writable WDK enum backing slot, valid through this call.
        let status = unsafe { D3DKMTGetProcessSchedulingPriorityClass(own, &raw mut class) };
        if status == 0 { Ok(class) } else { Err(status as u32) }
    };
    let set = |class| {
        // SAFETY: call on the current process with either Normal or High WDK class.
        let status = unsafe { D3DKMTSetProcessSchedulingPriorityClass(own, class) };
        if status == 0 { Ok(()) } else { Err(status as u32) }
    };
    let normal = D3DKMT_SCHEDULINGPRIORITYCLASS_NORMAL;
    let high = D3DKMT_SCHEDULINGPRIORITYCLASS_HIGH;
    let outcome = attempt(mode, normal, high, get, set);
    let override_verified = matches!(
        outcome,
        Outcome::Attempted { set: Ok(()), after: Ok(class), restored_after_unknown: None }
            if class == high
    );
    tracing::info!(
        pid = std::process::id(),
        ?mode,
        ?outcome,
        override_verified,
        "Windows WDDM process scheduling experiment (numeric NTSTATUS on error)",
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::ffi::OsStr;

    #[test]
    fn exact_opt_in_and_explicit_read_only_arm() {
        for other in [None, Some(""), Some("on"), Some("01"), Some(" 1"), Some("2")] {
            assert_eq!(mode(other.map(OsStr::new)), None);
        }
        assert_eq!(mode(Some(OsStr::new("0"))), Some(Mode::Observe));
        assert_eq!(mode(Some(OsStr::new("1"))), Some(Mode::RequestHigh));
        let result = attempt(Mode::Observe, 2, 4, || Ok(2), |_| panic!("OFF must not set"));
        assert_eq!(result, Outcome::Observed(Ok(2)));
    }

    #[test]
    fn preserve_explicit_other_classes_and_unknown_class() {
        for before in [Ok(0), Ok(1), Ok(3), Ok(4), Ok(5), Err(0xc0000022)] {
            let got = attempt(Mode::RequestHigh, 2, 4, || before, |_| panic!("must preserve"));
            assert_eq!(got, Outcome::Preserved(before));
        }
    }

    #[test]
    fn requests_high_only_from_normal_and_reads_back_actual_class() {
        let steps = RefCell::new(Vec::new());
        let mut classes = [Ok(2), Ok(4)].into_iter();
        let got = attempt(
            Mode::RequestHigh, 2, 4,
            || { steps.borrow_mut().push(0); classes.next().unwrap() },
            |class| { steps.borrow_mut().push(class); Ok(()) },
        );
        assert_eq!(steps.into_inner(), [0,4,0]);
        assert_eq!(got, Outcome::Attempted { set: Ok(()), after: Ok(4), restored_after_unknown: None });
    }

    #[test]
    fn ntstatus_refusal_or_unexpected_class_cannot_be_a_measured_high_arm() {
        for (request, readback) in [(Err(0xc0000022), Ok(2)), (Ok(()), Ok(2)), (Ok(()), Ok(3))] {
            let mut observed = [Ok(2), readback].into_iter();
            let got = attempt(Mode::RequestHigh, 2, 4, || observed.next().unwrap(), |_| request);
            assert_eq!(got, Outcome::Attempted { set: request, after: readback, restored_after_unknown: None });
        }
    }

    #[test]
    fn an_unknown_post_set_class_has_one_startup_restore_attempt() {
        let mut observed = [Ok(2), Err(0xc0000022)].into_iter();
        let mut writes = Vec::new();
        let out = attempt(Mode::RequestHigh, 2, 4, || observed.next().unwrap(),
            |class| { writes.push(class); if class == 4 { Ok(()) } else { Err(0xc0000022) } });
        assert_eq!(writes, [4,2]);
        assert_eq!(out, Outcome::Attempted { set: Ok(()), after: Err(0xc0000022),
            restored_after_unknown: Some(Err(0xc0000022)) });
    }
}
