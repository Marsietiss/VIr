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
//!
//! FIRSTDRAW-1 (22 Dec): the budget was spent on whichever speculative ones were compiled first
//! (some 4,000 of 110,700 on a new install, a matter of chance). Those known to be drawn
//! ([`super::drawn_before`]: the PC's own list and the shipped one) have their part of it held
//! back until they are made ([`reserve`]), so that they fill it first and pass it less. And `fit`
//! sizes it by the PC's memory ([`fit_mb`]).
//!
//! FIRSTDRAW-2 (22 Dec, REVIEW-111 A): a listed key this PC never creates (another version of the
//! title, another card) holds its part back all the same, and on a PC where none matches some
//! 6,200 speculative ones were refused for nobody. Those refused for the held back part alone
//! ([`Admission::HeldBack`]) are remembered, and what nobody took is given to them before the
//! menu's hold ends ([`take_back`]).

use std::sync::{Mutex, OnceLock};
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
        Some("auto") => AUTO,
        Some("fit") => fit_mb(super::total_ram_gib()) << 20,
        Some(n) => n.parse::<u64>().map_or(0, |mb| mb.saturating_mul(1 << 20)),
    }
}

/// `LARP_PIPELINE_ADMIT_MB=fit` (FIRSTDRAW-1): the budget in MiB for a PC with `ram_gib` of memory.
/// Up to 32 GB the 2,048 of the releases before: with the game, such a PC had 6.9 GB free at
/// the least (r062-cold), less than `auto`'s floor. From 48 GB on twice that.
pub(super) fn fit_mb(ram_gib: Option<u64>) -> u64 {
    if ram_gib.is_some_and(|g| g >= 47) { 4096 } else { 2048 }
}

/// Drawn-listed pipelines not made resident yet, whose part of the budget is held back.
static RESERVED: AtomicU64 = AtomicU64::new(0);

/// Holds back the budget's part for `n` pipelines known to be drawn. Off: nothing reads it.
pub(super) fn reserve(n: u64) {
    RESERVED.store(n, Relaxed);
}

/// The keys of those refused for the held back part alone, in the order they were refused.
static HELD_BACK: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// `key` was refused with [`Admission::HeldBack`]: remembered, no more of them than a budget holds.
pub(super) fn held_back(key: &str) {
    let mut keys = HELD_BACK.lock().unwrap_or_else(|e| e.into_inner());
    if (keys.len() as u64) < budget() / each_bytes() {
        keys.push(key.to_owned());
    }
}

/// Every listed pipeline that exists is made: nothing is held back any more. How many of the
/// listed were not made (another version's, another card's), and the keys refused for them alone,
/// as many as the budget still has room for.
pub(super) fn take_back() -> (u64, Vec<String>) {
    let not_made = RESERVED.swap(0, Relaxed);
    let mut keys = std::mem::take(&mut *HELD_BACK.lock().unwrap_or_else(|e| e.into_inner()));
    keys.truncate(usize::try_from(places_left()).unwrap_or(usize::MAX));
    (not_made, keys)
}

/// How many more pipelines a fixed budget holds; 0 with none (off, `auto`).
fn places_left() -> u64 {
    let budget = budget();
    if budget == 0 || budget == AUTO { 0 } else { budget.saturating_sub(CHARGED.load(Relaxed)) / each_bytes() }
}

/// Whether the budget has room for one more; false with the switch off.
pub(super) fn has_room() -> bool {
    match budget() {
        0 => false,
        AUTO => fits_auto(free_mb(), floor_mb()),
        _ => places_left() > 0,
    }
}

/// `reserved` after one more pipeline was made resident, `listed` or not.
fn reserved_after(reserved: u64, listed: bool) -> u64 {
    reserved.saturating_sub(u64::from(listed))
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
                budget_mb = if b == AUTO { 0 } else { b >> 20 },
                auto = b == AUTO,
                floor_mb = if b == AUTO { floor_mb() } else { 0 },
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

/// `LARP_PIPELINE_ADMIT_MB=auto` (USER 21 Dec: "ram is less of an issue right now, we could have it
/// adaptive?"): no fixed budget. A speculative keep stands while the PC's free physical memory is
/// above [`floor_mb`] (`LARP_PIPELINE_ADMIT_FLOOR_MB`, default [`FLOOR_MB_DEFAULT`]); below it the
/// keep is refused as a fixed budget would. So a PC with spare RAM keeps every pipeline resident
/// (no wait at a first draw) and a small one behaves as with a budget. The driver gives a
/// pipeline's memory back hardly at all (module text), so the floor is the only brake: it is
/// generous on purpose.
pub(super) const AUTO: u64 = u64::MAX;

/// The default floor of free physical memory for `auto`, in MiB.
pub(super) const FLOOR_MB_DEFAULT: u64 = 8192;

/// The floor in MiB from the value of `LARP_PIPELINE_ADMIT_FLOOR_MB`: the default unset or not a
/// positive number.
pub(super) fn floor_of(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&mb| mb > 0).unwrap_or(FLOOR_MB_DEFAULT)
}

fn floor_mb() -> u64 {
    static F: OnceLock<u64> = OnceLock::new();
    *F.get_or_init(|| floor_of(std::env::var("LARP_PIPELINE_ADMIT_FLOOR_MB").ok().as_deref()))
}

/// Free physical memory in MiB, read at most every 200 ms (the workers ask per pipeline).
fn free_mb() -> u64 {
    static AT: AtomicU64 = AtomicU64::new(0);
    static MB: AtomicU64 = AtomicU64::new(u64::MAX);
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    let now = T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1;
    let at = AT.load(Relaxed);
    if at == 0 || now.saturating_sub(at) >= 200 {
        AT.store(now, Relaxed);
        MB.store(crate::cpuhelp::available_mb().unwrap_or(u64::MAX), Relaxed);
    }
    MB.load(Relaxed)
}

/// `auto`'s rule: the keep stands while free memory is above the floor.
pub(super) fn fits_auto(free_mb: u64, floor_mb: u64) -> bool {
    free_mb > floor_mb
}

/// Whether a speculative keep fits: `charged + each <= budget`. Off (`budget == 0`): yes.
pub(super) fn fits(budget: u64, charged: u64, each: u64) -> bool {
    budget == 0 || charged.saturating_add(each) <= budget
}

/// The bytes a budget has given out: those `charged`, and `each` for the `reserved` ones to come.
fn held(charged: u64, reserved: u64, each: u64) -> u64 {
    charged.saturating_add(reserved.saturating_mul(each))
}

/// Whether a keep that is only speculative may stand ([`admits`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Admission {
    Stands,
    /// Refused, and it would stand if nothing were held back for the listed ones.
    HeldBack,
    /// Refused: the budget is spent.
    Spent,
}

/// The rule of a fixed budget, with `reserved` listed pipelines still to come.
fn admission(budget: u64, charged: u64, reserved: u64, each: u64) -> Admission {
    if fits(budget, held(charged, reserved, each), each) {
        Admission::Stands
    } else if fits(budget, charged, each) {
        Admission::HeldBack
    } else {
        Admission::Spent
    }
}

/// Before a pipeline is made: whether a keep that is only `speculative` may stand. `listed`: it is
/// one the budget's part is held back for (`LARP_PIPELINE_ADMIT_DRAWN=1` alone makes those
/// refusable), so that part does not count against it. A refusal is counted. Off, or not
/// speculative: it stands, one load.
pub(super) fn admits(speculative: bool, listed: bool) -> Admission {
    if !speculative || !on() {
        return Admission::Stands;
    }
    let auto = budget() == AUTO;
    let said = if auto {
        if fits_auto(free_mb(), floor_mb()) { Admission::Stands } else { Admission::Spent }
    } else {
        let reserved = if listed { 0 } else { RESERVED.load(Relaxed) };
        admission(budget(), CHARGED.load(Relaxed), reserved, each_bytes())
    };
    if said == Admission::Stands {
        return said;
    }
    let n = REFUSED.fetch_add(1, Relaxed) + 1;
    if n == 1 || n % 1000 == 0 {
        tracing::info!(
            refused = n,
            kept = KEPT.load(Relaxed),
            charged_mb = CHARGED.load(Relaxed) >> 20,
            held_back_mb = held(0, RESERVED.load(Relaxed), each_bytes()) >> 20,
            budget_mb = if auto { 0 } else { budget() >> 20 },
            auto,
            free_mb = if auto { free_mb() } else { 0 },
            floor_mb = if auto { floor_mb() } else { 0 },
            "pipelines (LARP_PIPELINE_ADMIT_MB): speculative pipeline made only for its blob (budget reached)"
        );
    }
    said
}

/// A pipeline ended resident, `listed` one known to be drawn ([`reserve`]). Off: nothing.
pub(super) fn charge(listed: bool) {
    if on() {
        let _ = RESERVED.fetch_update(Relaxed, Relaxed, |r| Some(reserved_after(r, listed)));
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
    on().then(|| (KEPT.load(Relaxed), REFUSED.load(Relaxed), CHARGED.load(Relaxed) >> 20, if budget() == AUTO { 0 } else { budget() >> 20 }))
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
        assert_eq!(budget_of(Some("auto")), AUTO);
        assert_eq!(floor_of(None), FLOOR_MB_DEFAULT);
        assert_eq!(floor_of(Some("0")), FLOOR_MB_DEFAULT);
        assert_eq!(floor_of(Some(" 4096 ")), 4096);
        // auto: kept above the floor, refused at it and below (positive control).
        assert!(fits_auto(8193, 8192));
        assert!(!fits_auto(8192, 8192));
        assert!(!fits_auto(100, 8192));
        assert_eq!(each_of(None), EACH_KB_DEFAULT * 1024);
        assert_eq!(each_of(Some("0")), EACH_KB_DEFAULT * 1024);
        assert_eq!(each_of(Some("200")), 200 * 1024);
    }

    #[test]
    fn fit_is_sized_by_the_pcs_memory() {
        assert_eq!(fit_mb(Some(15)), 2048);
        assert_eq!(fit_mb(Some(31)), 2048, "32 GB");
        assert_eq!(fit_mb(None), 2048);
        assert_eq!(fit_mb(Some(47)), 4096, "48 GB");
        assert_eq!(fit_mb(Some(63)), 4096);
        assert!([2048 << 20, 4096 << 20].contains(&budget_of(Some(" fit "))));
    }

    /// The part of the listed ones is not given to speculative ones, and goes over to them as they
    /// are made.
    #[test]
    fn listed_pipelines_hold_their_part_of_the_budget_until_made() {
        let each = 300 * 1024;
        let budget = 10 * each;
        assert!(fits(budget, held(0, 9, each), each), "one speculative beside nine listed to come");
        assert!(!fits(budget, held(each, 9, each), each), "and no second");
        assert!(!fits(budget, held(2 * each, reserved_after(9, true), each), each), "a listed one made: the same sum");
        assert!(fits(budget, held(4 * each, 0, each), each), "none to come: as before");
        assert_eq!(reserved_after(3, false), 3, "one not listed gives nothing back");
        assert_eq!(reserved_after(0, true), 0);
    }

    /// The menu's hold of a new install as the workers see it: every third pipeline a listed one
    /// while there are `matching`, the rest speculative. How many speculative ones stand, and how
    /// many are taken back at its end and then stand too.
    fn hold(listed: u64, matching: u64, speculative: u64) -> (u64, u64, u64) {
        reserve(listed);
        let (mut stand, mut to_come) = (0, matching);
        for i in 0..speculative {
            if i % 2 == 0 && to_come > 0 {
                to_come -= 1;
                charge(true);
            }
            match admits(true, false) {
                Admission::Stands => {
                    charge(false);
                    stand += 1;
                }
                Admission::HeldBack => held_back(&format!("{i}")),
                Admission::Spent => {}
            }
        }
        assert_eq!(to_come, 0);
        let (not_made, keys) = take_back();
        let again = keys.iter().filter(|_| admits(true, false) == Admission::Stands).map(|_| charge(false)).count() as u64;
        assert_eq!(again, keys.len() as u64, "none taken back is refused a second time");
        assert_eq!(keys.first().map(String::as_str), (again > 0).then_some(stand.to_string()).as_deref(), "the first refused first");
        (stand, again, not_made)
    }

    const PLACES: u64 = 2048 * 1024 / 300;

    /// REVIEW-111 A: on a PC none of whose keys is listed, as many speculative ones are resident at
    /// the hold's end as with no list.
    #[test]
    fn listed_keys_that_match_nothing_cost_no_place_at_the_holds_end() {
        crate::pipeline::isolated_pipeline_test(&[("LARP_PIPELINE_ADMIT_MB", "2048")], || {
            assert_eq!(hold(6191, 0, 20_000), (PLACES - 6191, 6191, 6191));
            assert_eq!(places_left(), 0);
            assert!(!has_room());
            assert_eq!(take_back(), (0, Vec::new()), "once");
        });
    }

    /// And where every key matches, nothing is taken back: the listed ones have their part.
    #[test]
    fn listed_keys_that_all_match_keep_their_part() {
        crate::pipeline::isolated_pipeline_test(&[("LARP_PIPELINE_ADMIT_MB", "2048")], || {
            assert_eq!(hold(6191, 6191, 20_000), (PLACES - 6191, 0, 0));
        });
    }

    /// Without a list (`LARP_DRAWN_SHIPPED=0`) the budget is as before, and off nothing is refused.
    #[test]
    fn nothing_listed_nothing_held_back() {
        crate::pipeline::isolated_pipeline_test(&[("LARP_PIPELINE_ADMIT_MB", "2048")], || {
            assert_eq!(hold(0, 0, 20_000), (PLACES, 0, 0));
        });
    }

    #[test]
    fn off_nothing_is_refused_nor_taken_back() {
        crate::pipeline::isolated_pipeline_test(&[("LARP_PIPELINE_ADMIT_MB", "0")], || {
            assert_eq!(hold(6191, 0, 20_000), (20_000, 0, 6191));
            assert!(!has_room());
        });
    }

    #[test]
    fn a_refusal_says_whether_the_held_back_part_is_why() {
        let each = 300 * 1024;
        assert_eq!(admission(10 * each, 0, 9, each), Admission::Stands);
        assert_eq!(admission(10 * each, 0, 10, each), Admission::HeldBack);
        assert_eq!(admission(10 * each, 9 * each, 5, each), Admission::HeldBack);
        assert_eq!(admission(10 * each, 10 * each, 0, each), Admission::Spent);
        assert_eq!(admission(10 * each, 10 * each, 5, each), Admission::Spent);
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
