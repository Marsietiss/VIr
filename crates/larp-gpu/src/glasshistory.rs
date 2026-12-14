//! RT-SHIMMER-3 (`LARP_GLASS_HISTORY`): says whether the glass resolves the switch changes ran.
//!
//! The change itself is the translator's (`larp_shader`, `by_hash/glass_history.rs`): the two
//! programs that resolve the reflections on glass over time hold this frame's sample in the range
//! of its neighbours and keep more of a still surface's history. Which of the two the title runs
//! is its own setting, so a run that tests the switch has to show that one of them did.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

pub(crate) const SWITCH: &str = "LARP_GLASS_HISTORY";

/// The programs, by the hash a pipeline's shader carries, and what each does with the history.
const PROGRAMS: [(&str, &str); 2] = [
    ("34992f2b65a789a5", "the resolve that counts its frames"),
    ("1069ceb574bc92ca", "the resolve of a constant weight"),
];

/// Presents without a dispatch of either after which that is said.
const WAIT: u64 = 1200;

/// Programs logged, a bit each.
static SEEN: AtomicU8 = AtomicU8::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);
static TOLD: AtomicBool = AtomicBool::new(false);

/// What the log says of a dispatch of `hash`, once a program: `None` when it is neither, or said.
fn line(seen: &AtomicU8, mode: &str, hash: &str, replaced: bool) -> Option<(bool, String)> {
    let i = PROGRAMS.iter().position(|p| p.0 == hash)?;
    if seen.fetch_or(1 << i, Ordering::Relaxed) >> i & 1 == 1 {
        return None;
    }
    let (hash, what) = PROGRAMS[i];
    Some(if replaced {
        (false, format!("{SWITCH}={mode}: NOTHING CHANGED in {hash}, {what}: a replacement of the folder runs in its place"))
    } else {
        (true, format!("{SWITCH}={mode}: CHANGED: {hash}, {what}, ran with its new blend"))
    })
}

/// A compute dispatch of a program; `replaced` is asked only for the two.
pub(crate) fn dispatched(hash: &str, replaced: impl FnOnce() -> bool) {
    let Some(mode) = larp_shader::emit::glass_history() else { return };
    // (Both hashes are told apart from almost every other by their first byte.)
    if !PROGRAMS.iter().any(|p| p.0 == hash) {
        return;
    }
    if let Some((changed, text)) = line(&SEEN, mode, hash, replaced()) {
        if changed {
            tracing::info!("{text}");
        } else {
            tracing::warn!("{text}");
        }
    }
}

/// Once a present.
pub(crate) fn tick() {
    if TOLD.load(Ordering::Relaxed) {
        return;
    }
    let Some(mode) = larp_shader::emit::glass_history() else {
        TOLD.store(true, Ordering::Relaxed);
        if let Some(v) = std::env::var_os(SWITCH)
            && !["", "0", "off"].iter().any(|w| v.eq_ignore_ascii_case(w))
        {
            tracing::warn!("{SWITCH}={v:?} is none of careful, strong: NOTHING CHANGED");
        }
        return;
    };
    let n = PRESENTS.fetch_add(1, Ordering::Relaxed) + 1;
    if SEEN.load(Ordering::Relaxed) != 0 {
        TOLD.store(true, Ordering::Relaxed);
    } else if n == WAIT {
        TOLD.store(true, Ordering::Relaxed);
        tracing::warn!("{SWITCH}={mode}: NOTHING CHANGED so far: in {WAIT} presents neither glass resolve ran (menus and loading have none)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_program_is_said_once() {
        let seen = AtomicU8::new(0);
        assert!(line(&seen, "careful", "63381c3250b287fa", false).is_none(), "another program");
        let (changed, text) = line(&seen, "careful", PROGRAMS[0].0, false).unwrap();
        assert!(changed && text.contains(": CHANGED: 34992f2b65a789a5"));
        assert!(line(&seen, "careful", PROGRAMS[0].0, false).is_none());
        let (changed, text) = line(&seen, "strong", PROGRAMS[1].0, true).unwrap();
        assert!(!changed && text.contains("NOTHING CHANGED in 1069ceb574bc92ca"));
        assert!(line(&seen, "strong", PROGRAMS[1].0, true).is_none());
    }
}
