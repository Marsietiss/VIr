//! `LARP_EMPTY_LIST_SKIP` (off; `count`, `1`, `alt`): title lists that reach the card with no card
//! command in them (FUSE-1 brief 2: 93 of 180 graphics lists a frame carry no draw, dispatch or
//! layer work and still go, each with a list start and a gap).
//!
//! `LARP_OPT_SKIP_UNTOUCHED_LISTS` already leaves out a title list with no deferred step, no named
//! texture, no barrier and no query. A list whose deferred steps ran on the processor
//! (`had_deferred`) is sent even when the steps recorded nothing onto it. Every card command on a
//! host list is recorded by our code (the title only ever calls our list methods, `crate::list`,
//! and its streams are translated by them before a submission): each place that records one notes
//! its kind on the list ([`crate::host::HostList::noted`]): work (draw, dispatch, copy, clear,
//! resolve, ray tracing, ...), barrier, or query. Our own timestamps and markers are not commands
//! here. Clearing the list (its reset) clears the kinds. The title's list calls that may record are
//! noted where they arrive, before what they turn into is known, so a list is never judged empty
//! when it is not; copies of title memory are noted only where they reach the card (not when they
//! become steps on the processor).
//!
//! (An earlier form replaced the host lists' method-table entries instead; under the D3D12 runtime
//! each list object has a table of its own, so it watched 4 lists of ~1000 and judged none.)
//!
//! - `count`: one line a report, nothing sent changes: `empty lists per frame ...`.
//! - `1`: a title list with no card command, no barrier, no named texture and no query is not sent
//!   (the untouched skip's branch: its card zones discarded, its allocator kept in `runs`). The card
//!   gets the same commands in the same order.
//! - `alt`: `1` off and on in turn (`LARP_SWITCH_PHASES`), the census throughout.
//!
//! Not the same as `LARP_EMPTY_FLIGHT_SKIP` (the index of what flights may write, rebuilt on the
//! processor), `LARP_THIN_EMPTY` (no translation of a state-only stream) or `LARP_SKIP_EMPTY_WORK`
//! (zero-count draws and dispatches).
//!
//! Off: nothing is counted and the submit loop takes its old branches (the notes are a load and,
//! once per kind and list, an or).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) const NAME: &str = "LARP_EMPTY_LIST_SKIP";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    Count,
    Skip,
    Alt,
}

/// The switch's value: unset, `0`, `off` off; `count` the census; `1` (`on`, `true`, `yes`) the
/// skip; `alt` the skip off and on in turn. Anything else off.
pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) if v == "count" => Mode::Count,
        Some(v) if v == "alt" => Mode::Alt,
        Some(v) if matches!(v.as_str(), "1" | "on" | "true" | "yes") => Mode::Skip,
        _ => Mode::Off,
    }
}

static MODE: OnceLock<Mode> = OnceLock::new();

pub(crate) fn mode() -> Mode {
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var(NAME).ok().as_deref());
        match mode {
            Mode::Off => {}
            Mode::Count => tracing::info!("empty lists: {NAME}=count, census only (nothing sent changes)"),
            Mode::Skip => tracing::info!("empty lists: {NAME}=1, title lists with no card command are not sent"),
            Mode::Alt => tracing::info!("empty lists: {NAME}=alt, the skip off and on in turn (LARP_SWITCH_PHASES; measuring)"),
        }
        mode
    })
}

/// Whether the switch is on at all (census or skip).
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// Whether lists with no card command are left out now.
fn skipping(mode: Mode) -> bool {
    match mode {
        Mode::Skip => true,
        Mode::Alt => crate::barriers::alt_phase(),
        Mode::Off | Mode::Count => false,
    }
}

/// What a list had recorded on it, by kind.
pub(crate) const WORK: u8 = 1;
pub(crate) const BARRIER: u8 = 2;
pub(crate) const QUERY: u8 = 4;

/// What the submit site knows of one title list it is about to send.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Seen {
    /// The kinds of card command our code recorded on it since it was cleared.
    pub bits: u8,
    /// Its deferred steps ran ([`crate::host::HostList`]'s `run_deferred`).
    pub had_deferred: bool,
    /// A buffer or global barrier noted, a texture named, a query open or touched.
    pub barrier: bool,
    pub named: bool,
    pub queries: bool,
}

const SENT: usize = 0;
const NO_CARD: usize = 1;
const DEFERRED_ONLY: usize = 2;
const STATE_ONLY: usize = 3;
const NAMED_ONLY: usize = 4;
const BARRIERS_ONLY: usize = 5;
const QUERIES_ONLY: usize = 6;
const LEFT_OUT: usize = 7;
const COUNTS: usize = 8;
static CENSUS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `seen` and says whether it is left out, the switch in `mode` (and `capturing` a PIX
/// capture, which keeps every list).
pub(crate) fn judge(seen: &Seen, mode: Mode, capturing: bool) -> bool {
    let add = |i: usize| CENSUS[i].fetch_add(1, Relaxed);
    add(SENT);
    let bits = seen.bits;
    if bits == 0 {
        add(NO_CARD);
        add(if seen.named {
            NAMED_ONLY
        } else if seen.had_deferred {
            DEFERRED_ONLY
        } else {
            STATE_ONLY
        });
    } else if bits == BARRIER {
        add(BARRIERS_ONLY);
    } else if bits & WORK == 0 && bits & QUERY != 0 {
        add(QUERIES_ONLY);
    }
    let out = leave_out(seen, mode, capturing);
    if out {
        add(LEFT_OUT);
    }
    out
}

/// Whether `seen` is left out (no counting): no card command, no barrier, no named texture, no
/// query, no PIX capture, and the skip on now.
pub(crate) fn leave_out(seen: &Seen, mode: Mode, capturing: bool) -> bool {
    seen.bits == 0 && !seen.barrier && !seen.named && !seen.queries && !capturing && skipping(mode)
}

/// The census line, per frame (`crate::allocators::log`'s report).
pub(crate) fn log(frames: f64) {
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    tracing::info!("{}", line(mode, frames));
}

/// The census line, the counters taken.
fn line(mode: Mode, frames: f64) -> String {
    let [sent, no_card, deferred, state, named, barriers, queries, left] =
        std::array::from_fn::<f64, COUNTS, _>(|i| CENSUS[i].swap(0, Relaxed) as f64 / frames.max(1e-9));
    let value = match mode {
        Mode::Count => "count",
        Mode::Skip => "1",
        Mode::Alt => "alt",
        Mode::Off => "0",
    };
    format!(
        "empty lists per frame ({NAME}={value}): sent {sent:.1}, of them no card command {no_card:.1} (deferred steps \
         only {deferred:.1}, state only {state:.1}), barriers only {barriers:.1}, named only {named:.1}, queries only \
         {queries:.1}; left out {left:.1}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("off")), Mode::Off);
        assert_eq!(parse(Some("junk")), Mode::Off);
        assert_eq!(parse(Some("count")), Mode::Count);
        assert_eq!(parse(Some(" COUNT ")), Mode::Count);
        assert_eq!(parse(Some("1")), Mode::Skip);
        assert_eq!(parse(Some("on")), Mode::Skip);
        assert_eq!(parse(Some("alt")), Mode::Alt);
    }

    /// One test for the census counters (they are process-wide).
    #[test]
    fn judge_counts_and_leaves_out_only_lists_with_nothing() {
        for c in &CENSUS {
            c.store(0, Relaxed);
        }
        let steps_only = Seen { bits: 0, had_deferred: true, ..Seen::default() };
        let state_only = Seen { bits: 0, ..Seen::default() };
        let named = Seen { bits: 0, named: true, ..Seen::default() };
        let barrier_only = Seen { bits: BARRIER, barrier: true, ..Seen::default() };
        let query_only = Seen { bits: QUERY, queries: true, ..Seen::default() };
        let draws = Seen { bits: WORK | BARRIER, had_deferred: true, ..Seen::default() };
        let open_query = Seen { bits: 0, queries: true, ..Seen::default() };
        let all = [steps_only, state_only, named, barrier_only, query_only, draws, open_query];
        // count: nothing left out.
        assert!(all.iter().all(|s| !judge(s, Mode::Count, false)));
        // off (never reached in the loop, but safe): nothing left out.
        assert!(all.iter().all(|s| !judge(s, Mode::Off, false)));
        // skip: only the lists with no command, no barrier, no name, no query.
        let out: Vec<bool> = all.iter().map(|s| judge(s, Mode::Skip, false)).collect();
        assert_eq!(out, [true, true, false, false, false, false, false]);
        // a PIX capture keeps every list.
        assert!(!judge(&steps_only, Mode::Skip, true));
        let c = |i: usize| CENSUS[i].load(Relaxed);
        assert_eq!(c(SENT), 7 * 3 + 1);
        assert_eq!(c(NO_CARD), 4 * 3 + 1);
        assert_eq!(c(DEFERRED_ONLY), 3 + 1);
        assert_eq!(c(STATE_ONLY), 2 * 3);
        assert_eq!(c(NAMED_ONLY), 3);
        assert_eq!(c(BARRIERS_ONLY), 3);
        assert_eq!(c(QUERIES_ONLY), 3);
        assert_eq!(c(LEFT_OUT), 2);
        // The proof line, over one "frame": lists left out above zero.
        let said = line(Mode::Skip, 1.0);
        assert!(said.starts_with("empty lists per frame (LARP_EMPTY_LIST_SKIP=1): sent 22.0, of them no card command 13.0"), "{said}");
        assert!(said.ends_with("; left out 2.0"), "{said}");
        assert!(line(Mode::Skip, 1.0).ends_with("; left out 0.0"), "taken");
    }
}
