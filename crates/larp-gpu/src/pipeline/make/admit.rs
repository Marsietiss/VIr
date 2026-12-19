//! MEMORY-1, `LARP_PIPELINE_ADMIT_MB=<n>` (opt-in, read once; off unset, `0` or `off`): a byte
//! budget for the driver memory of resident pipelines, checked BEFORE a speculative one is
//! made resident.
//!
//! Why before, not after: on the 5080 (NVIDIA 621.47) `ID3D12PipelineState::Release` gives the
//! driver's private memory back to Windows hardly at all (`blobs::hardware_test`
//! `nvidia_pso_retention_probe`: +260 MB stay after all 300 cold pipelines are gone, 1.5 MB
//! freed at 0 alive), and the stream's eviction of 9,528 pipelines kept `nvwgf2umx.dll` at
//! 2.9-3.2 GB. A pipeline never made resident costs nothing there; one made and let go costs
//! nearly as much as one kept.
//!
//! What counts: every pipeline that ends resident (`Pending::make_with`, any class) is charged
//! [`each_bytes`] (`LARP_PIPELINE_ADMIT_KB`, default [`EACH_KB_DEFAULT`]: `nvwgf2umx.dll`
//! 3,996 MB resident over 13,877 live pipelines in mem1-diag2). Nothing is refunded when one
//! is let go: the driver keeps that memory (above).
//!
//! What is refused: only a SPECULATIVE keep (an effect pipeline, a quad mask variant, a
//! slowest-listed one or the keep-all rule, none of them drawn in an earlier run, nor its
//! base) once the charge would pass the budget. It is then made only for its blob, or passed
//! over for it, exactly as with those switches off: its first draw makes it from the blob.
//! Never refused: one a draw or dispatch asked for, compute, one an earlier run drew (and
//! quad variants of those), the world load's and the CPU helper's ahead ones. Up to one
//! pipeline per worker can pass the budget (the check and the charge are not one step).
//! Off: one load per pipeline, nothing else.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The default estimate of one resident pipeline's driver memory, in KiB.
pub(super) const EACH_KB_DEFAULT: u64 = 300;

static CHARGED: AtomicU64 = AtomicU64::new(0);
static KEPT: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

/// The budget in bytes from the value of `LARP_PIPELINE_ADMIT_MB`: 0 (off) unset, empty, `0`,
/// `off` or not a number.
pub(super) fn budget_of(value: Option<&str>) -> u64 {
    match value.map(str::trim) {
        None | Some("" | "0" | "off") => 0,
        Some(n) => n.parse::<u64>().map_or(0, |mb| mb.saturating_mul(1 << 20)),
    }
}

/// One pipeline's estimate in bytes from the value of `LARP_PIPELINE_ADMIT_KB`: the default
/// unset or not a positive number.
pub(super) fn each_of(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&kb| kb > 0)
        .unwrap_or(EACH_KB_DEFAULT)
        .saturating_mul(1024)
}

fn budget() -> u64 {
    static B: OnceLock<u64> = OnceLock::new();
    *B.get_or_init(|| {
        let raw = std::env::var("LARP_PIPELINE_ADMIT_MB").ok();
        let b = budget_of(raw.as_deref());
        if raw.is_some() {
            tracing::info!(
                budget_mb = b >> 20,
                each_kb = each_bytes() >> 10,
                "pipelines (LARP_PIPELINE_ADMIT_MB): speculative resident pipelines (effect, quad, slow, keep-all; \
                 none drawn before) are refused past this driver-memory budget and made only for their blob"
            );
        }
        b
    })
}

pub(super) fn each_bytes() -> u64 {
    static E: OnceLock<u64> = OnceLock::new();
    *E.get_or_init(|| each_of(std::env::var("LARP_PIPELINE_ADMIT_KB").ok().as_deref()))
}

/// `LARP_PIPELINE_ADMIT_DRAWN=1` (with the budget): the keeps of pipelines drawn in an
/// earlier run (and their quad variants) are refusable too, past the same budget: then made
/// only for their blob and made again at their first draw. Off: never refused.
pub(super) fn drawn_refusable() -> bool {
    static D: OnceLock<bool> = OnceLock::new();
    *D.get_or_init(|| on() && matches!(std::env::var("LARP_PIPELINE_ADMIT_DRAWN").ok().as_deref().map(str::trim), Some("1" | "on")))
}

/// Whether the switch is on.
pub(super) fn on() -> bool {
    budget() != 0
}

/// Whether a speculative keep fits: `charged + each <= budget`. Off (`budget == 0`): yes.
pub(super) fn fits(budget: u64, charged: u64, each: u64) -> bool {
    budget == 0 || charged.saturating_add(each) <= budget
}

/// Before a pipeline is made: whether a keep that is only `speculative` may stand. A refusal
/// is counted. Off, or not speculative: true, one load.
pub(super) fn admits(speculative: bool) -> bool {
    if !speculative || !on() {
        return true;
    }
    if fits(budget(), CHARGED.load(Relaxed), each_bytes()) {
        return true;
    }
    let n = REFUSED.fetch_add(1, Relaxed) + 1;
    if n == 1 || n % 1000 == 0 {
        tracing::info!(
            refused = n,
            kept = KEPT.load(Relaxed),
            charged_mb = CHARGED.load(Relaxed) >> 20,
            budget_mb = budget() >> 20,
            "pipelines (LARP_PIPELINE_ADMIT_MB): speculative pipeline made only for its blob (budget reached)"
        );
    }
    false
}

/// A pipeline ended resident. Off: nothing.
pub(super) fn charge() {
    if on() {
        CHARGED.fetch_add(each_bytes(), Relaxed);
        KEPT.fetch_add(1, Relaxed);
    }
}

/// MEM-PRO2 round 3 (`LARP_RAM_PIPELINE_IDLE`): a pipeline charged by [`charge`] was released
/// for being idle; its making again charges it again. Off: nothing.
pub(super) fn refund() {
    if on() {
        let each = each_bytes();
        let _ = CHARGED.fetch_update(Relaxed, Relaxed, |c| Some(c.saturating_sub(each)));
        let _ = KEPT.fetch_update(Relaxed, Relaxed, |k| Some(k.saturating_sub(1)));
    }
}

/// (kept, refused, charged MB, budget MB), for the hold's end line. Off: `None`.
pub(super) fn summary() -> Option<(u64, u64, u64, u64)> {
    on().then(|| (KEPT.load(Relaxed), REFUSED.load(Relaxed), CHARGED.load(Relaxed) >> 20, budget() >> 20))
}

/// Which keeps of one pipeline are speculative: given each class's flag, whether the keep
/// rests ONLY on speculative classes (`effect`, `quad` of an undrawn base, `slow`, `keep_all`)
/// and on none of the never-refused ones (`compute`, `drawn`, `world`, `ahead`).
pub(super) fn only_speculative(firm: bool, effect: bool, quad: bool, slow: bool, keep_all: bool) -> bool {
    !firm && (effect || quad || slow || keep_all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_values() {
        assert_eq!(budget_of(None), 0);
        assert_eq!(budget_of(Some("")), 0);
        assert_eq!(budget_of(Some("0")), 0);
        assert_eq!(budget_of(Some("off")), 0);
        assert_eq!(budget_of(Some("x")), 0);
        assert_eq!(budget_of(Some(" 2048 ")), 2048 << 20);
        assert_eq!(each_of(None), EACH_KB_DEFAULT * 1024);
        assert_eq!(each_of(Some("0")), EACH_KB_DEFAULT * 1024);
        assert_eq!(each_of(Some("200")), 200 * 1024);
    }

    #[test]
    fn budget_refuses_past_it_and_off_never_refuses() {
        let each = 300 * 1024;
        // Off: always fits (negative control).
        assert!(fits(0, u64::MAX / 2, each));
        // On: fits up to the budget exactly, refused one past it (positive control).
        let budget = 10 * each;
        assert!(fits(budget, 9 * each, each));
        assert!(!fits(budget, 9 * each + 1, each));
        assert!(!fits(budget, budget, each));
    }

    #[test]
    fn only_speculative_keeps_are_refusable() {
        // Firm classes are never refused, whatever speculative flag rides along.
        assert!(!only_speculative(true, true, true, true, true));
        // No keep at all: nothing to refuse.
        assert!(!only_speculative(false, false, false, false, false));
        for (e, q, s, k) in [(true, false, false, false), (false, true, false, false), (false, false, true, false), (false, false, false, true)] {
            assert!(only_speculative(false, e, q, s, k));
        }
    }
}
