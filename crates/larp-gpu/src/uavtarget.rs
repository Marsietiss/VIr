//! `LARP_TARGETED_UAV` (launch; on by default since 21 Dec, `0` turns it off): the UAV barrier before the
//! layer's own buffer copies names the copies' buffers instead of every UAV write on the card.
//!
//! Port of larpcity #3569 (vfrcp's fork, GPL-3.0; "replace global UAV and copy barriers with
//! targeted per-resource barriers"). Only the part Larp does not have already is here: its
//! copy waits (`list.rs` `copy_owned`) are in ours as `LARP_NARROW_BARRIERS=place`
//! (`crate::narrow`), and its per-submission dedup is `crate::barriers`' `dedup`. What is left
//! are the five global `D3D12_RESOURCE_BARRIER_TYPE_UAV` barriers with no resource that order
//! "what shaders wrote before" ahead of a copy of the layer's own:
//!
//! | site | copy |
//! |---|---|
//! | `host.rs` readback objects' bytes up (two) | upload -> the object's card copy |
//! | `host.rs` `HostList` preludes | the card copy -> a list's scratch |
//! | `host.rs` card constants | the card copy -> a constant buffer |
//! | `copyback/readbacks.rs` `record` | the card copy -> a read-back buffer |
//!
//! Exactness: the copy touches only its card copies, so the only earlier writes it must wait for
//! are UAV writes to those copies' memory. A UAV barrier on a resource orders every UAV access
//! to that resource (through any view of it), but not one through another resource placed over
//! the same memory. So a copy is narrowed only when none of its card copies is aliased
//! ([`crate::shadow::Shadow::aliased`]: the alias pool's shared heap, the fed heap, element grid
//! lines) and each was made for unordered access (a UAV barrier names only such a resource);
//! otherwise the global barrier is kept, as before. Writes to other host copies of the same
//! title range are other memory: the copy neither reads nor writes them.
//!
//! The fork's own number: none (EXA, no measurement in the PR or the clone).

use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ID3D12Resource,
};

use crate::shadow::Shadow;

#[cfg(test)]
thread_local! {
    /// A test's choice for [`on`], for its thread only.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the switch is on (read once; `larp_core::switch` words).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on_unless_off("LARP_TARGETED_UAV");
        if on {
            tracing::info!("LARP_TARGETED_UAV: the UAV barrier before the layer's own copies names their buffers when none is aliased (#3569)");
        }
        on
    })
}

/// Copies narrowed / kept global since the start.
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// What a copy's buffers allow, by key (`ID3D12Resource` pointer): `None` means one
/// global barrier (switch off, nothing named, or any buffer aliased or not made for unordered
/// access); `Some(keys)` the buffers to name, each once, in first-seen order. Pure, for testing.
pub(crate) fn targets(on: bool, items: &[(usize, bool, bool)]) -> Option<Vec<usize>> {
    if !on || items.is_empty() {
        return None;
    }
    let mut keys: Vec<usize> = Vec::with_capacity(items.len());
    for &(key, aliased, uav) in items {
        if aliased || !uav {
            return None;
        }
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    Some(keys)
}

/// The UAV barriers to record ahead of a copy of the layer's own that reads or writes the card
/// copies `shadows`: one global UAV barrier (as before) or one per buffer ([`targets`]).
pub(crate) fn barriers<'a>(shadows: impl IntoIterator<Item = &'a Shadow>) -> Vec<D3D12_RESOURCE_BARRIER> {
    let global = || vec![crate::rt::uav_barrier()];
    if !on() {
        return global();
    }
    let shadows: Vec<&Shadow> = shadows.into_iter().collect();
    let items: Vec<(usize, bool, bool)> = shadows
        .iter()
        .map(|s| {
            // SAFETY: a live buffer; a plain description query.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            (
                windows::core::Interface::as_raw(&s.buffer) as usize,
                s.aliased(),
                flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0,
            )
        })
        .collect();
    let Some(keys) = targets(true, &items) else {
        COUNTS[1].fetch_add(1, Ordering::Relaxed);
        return global();
    };
    let n = COUNTS[0].fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_power_of_two() && n >= 1024 {
        tracing::info!(narrowed = n, kept = COUNTS[1].load(Ordering::Relaxed), "LARP_TARGETED_UAV: copies whose UAV barrier names their buffers (running total)");
    }
    keys.iter()
        .map(|&k| {
            let buffer: &ID3D12Resource = &shadows
                .iter()
                .find(|s| windows::core::Interface::as_raw(&s.buffer) as usize == k)
                .expect("a key from these shadows")
                .buffer;
            crate::rt::uav_barrier_for(buffer)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Must fail without the switch: off gives the global barrier.
    #[test]
    fn targeted_uav_names_only_unaliased_uav_buffers_once() {
        let a = (0x1000, false, true);
        let b = (0x2000, false, true);
        // Off: global, whatever the buffers.
        assert_eq!(targets(false, &[a, b]), None);
        // On: each buffer once, in order.
        assert_eq!(targets(true, &[a, b, a]), Some(vec![0x1000, 0x2000]));
        // Any aliased buffer, or one not made for unordered access: global (a barrier on it
        // would not order writes through the resources over its memory).
        assert_eq!(targets(true, &[a, (0x3000, true, true)]), None);
        assert_eq!(targets(true, &[(0x3000, false, false), b]), None);
        // Nothing named: global (as before; never an empty barrier call).
        assert_eq!(targets(true, &[]), None);
        // The planted wrong rule (alias ignored) is caught.
        let planted = |items: &[(usize, bool, bool)]| -> Option<Vec<usize>> {
            Some(items.iter().map(|i| i.0).collect())
        };
        assert_ne!(planted(&[a, (0x3000, true, true)]), targets(true, &[a, (0x3000, true, true)]));
    }

    #[test]
    fn targeted_uav_switch_is_on_by_default() {
        TEST_ON.set(Some(false));
        assert!(!on());
        TEST_ON.set(None);
        if std::env::var_os("LARP_TARGETED_UAV").is_none() {
            assert!(on());
        }
    }
}
