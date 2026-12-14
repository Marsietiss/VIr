//! `LARP_NARROW_INDIRECT=1` (launch, off by default): the title's barriers
//! that order execute-indirect keep their own scopes (`Read::widen` is
//! skipped). Widened, SyncAfter COMPUTE_SHADING makes every compute dispatch
//! after such a barrier wait for it too, though the clamp it is widened for
//! runs only for some executions; with the switch the clamp orders its own
//! read of the record with [`Wait::ClampBefore`] (`crate::indirect`
//! `clamp_into_at`, the one place a clamp is recorded with barriers).
//!
//! Ported by hand from RicerBoy/DropItLikeItsHot b01eee1d2 (dilih-stable
//! 1.4.1, `crates/larp-gpu/src/barriers/clampwait.rs`, GPL-3.0; CREDITS.md),
//! which has it from the Atlas package's Loom C24 and C15 G1
//! (GPL-3.0-or-later) and on by default; here it starts off. Its two
//! companions there, `LARP_CLAMP_WAIT_NARROW` and `LARP_SYNC_AFTER_COPY`
//! (both off by default there), are not ported.
//!
//! The price: one more global barrier per clamp, all work before for the
//! clamp's compute read. Whether that is fewer waits than the widening costs
//! depends on how many clamps a frame has beside how many dispatches follow
//! a widened barrier; the 30-s Loom line counts the clamp waits.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{ACCESS_COMMON, Global, SYNC_ALL, SYNC_COMPUTE_SHADING};
#[cfg(doc)]
use super::Wait;

/// Whether `LARP_NARROW_INDIRECT` is on (read once; a test's override first).
pub(crate) fn narrow_indirect() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    super::port_switch("LARP_NARROW_INDIRECT", &ON)
}

/// [`Wait::ClampBefore`]'s barrier: all work before, the clamp's compute
/// read after (any access before, so any after: `Wait::global`).
pub(super) fn clamp_before() -> Global {
    Global { sync: [SYNC_ALL, SYNC_COMPUTE_SHADING], access: [ACCESS_COMMON, ACCESS_COMMON] }
}

static WAITS: AtomicU64 = AtomicU64::new(0);

/// One [`Wait::ClampBefore`] was recorded.
pub(super) fn waited() {
    WAITS.fetch_add(1, Relaxed);
}

/// Its part of Loom's 30-s line (taken: the count restarts at 0).
pub(super) fn take_line(frames: f64) -> String {
    let waits = WAITS.swap(0, Relaxed) as f64 / frames.max(1.0);
    format!("; LARP_NARROW_INDIRECT per frame: waits before a clamp {waits:.1}")
}

#[cfg(test)]
mod tests {
    use super::super::{ACCESS_INDIRECT_ARGUMENT, ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, Read, SYNC_EXECUTE_INDIRECT};
    use super::*;

    /// The clamp's own wait orders its compute read after everything before.
    #[test]
    fn the_clamp_wait_orders_its_compute_read_after_all_work() {
        let g = clamp_before();
        assert_eq!(g.sync, [SYNC_ALL, SYNC_COMPUTE_SHADING]);
        assert!(g.global_takes(), "D3D12 must take the pair in a global barrier");
    }

    /// What the switch leaves out: the widening of an entry that orders
    /// execute-indirect. Off (the default) the entry is widened as before;
    /// the widening itself is unchanged (fails if `widen` did nothing, or
    /// if the switch read as on without being set).
    #[test]
    fn off_by_default_and_the_widening_is_what_it_skips() {
        assert!(!narrow_indirect(), "off unless set");
        let entry = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        };
        let mut read = Read { kept: vec![entry], ..Read::default() };
        read.widen();
        assert_eq!(read.kept[0].sync[1], SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING);
        assert_eq!(read.kept[0].access[1], ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE);
        larp_core::switch::set_override("LARP_NARROW_INDIRECT", Some("1"));
        assert!(narrow_indirect());
        larp_core::switch::set_override("LARP_NARROW_INDIRECT", Some("0"));
        assert!(!narrow_indirect());
        larp_core::switch::set_override("LARP_NARROW_INDIRECT", None);
    }
}
