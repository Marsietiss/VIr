//! `LARP_NARROW_BARRIERS` (launch; default `all` since 2026-12-13, user decision; `0` everything
//! as before): waits for less than every earlier write where the title's own records say less
//! is meant.
//!
//! Port from VIctory/Mangrove (GPL-3.0), `VICTORY_NARROW_BARRIERS` (commits 27890f9d1,
//! 329267636), which is a port of Darner's `DARNER_NARROW_BARRIERS` (GPL-3.0-or-later, the
//! tyr0nsur Darner tree) and trustno1-coder/VIctory-NVIDIA #799. Only what Larp does not do
//! already is here: Larp passes each of the title's buffer entries as a global barrier with the
//! entry's own sync scope and access (`crate::barriers`), where VIctory's `groups` first had
//! a barrier on every resource; so the part of `groups` that matters on Larp is the entries that
//! order nothing, and the part of `place` that matters is the wait Larp records around a title
//! copy on the card (`crate::list` `copy_owned`: [`crate::barriers::Wait::CopyBefore`] and
//! `CopyAfter`, global barriers on all earlier work).
//!
//! | value | site | what it does |
//! |---|---|---|
//! | `groups` | `crate::barriers::read` | a buffer entry of the title's `Barrier` call whose access pair holds no write (and no COMMON or NO_ACCESS) is not passed to the host |
//! | `place` | `crate::list` `copy_owned` | the waits before and after a copy on the card are buffer barriers on the copy's source and destination buffers instead of global barriers on all earlier work |
//!
//! Not ported (the original's `groups` also named the host copies of a title buffer in a
//! buffer barrier of their own; `legacy` and `sync` sub-modes): Larp has no function that gives
//! every host copy holding a range of title memory (its copies are in `crate::shadow`'s tables,
//! `crate::pieces`, `crate::heapfeed`, `crate::bufobj` and `crate::memory`, which the original's
//! `shadow::holders` had one table for), so a barrier narrowed to one copy could miss another
//! that shaders wrote.
//!
//! `place` keeps the global waits for a copy of a buffer within itself (through a list buffer in
//! the legacy copy state), and for a copy with a side that other resources alias: a member of the
//! alias pool placed in a shared heap, or the fed heap ([`crate::shadow::Shadow::aliased`]).

use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS, D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_SYNC, D3D12_BARRIER_TYPE_BUFFER,
    D3D12_BUFFER_BARRIER, ID3D12Resource,
};

use crate::barriers::{ACCESS_COMMON, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, SYNC_ALL, SYNC_COPY};
use crate::host::HostList;
use crate::shadow::Shadow;

/// The copies' waits.
pub(crate) const PLACE: u8 = 1 << 0;
/// The entries that order nothing.
pub(crate) const GROUPS: u8 = 1 << 1;
/// Every sub-mode.
pub(crate) const ALL: u8 = PLACE | GROUPS;

/// `LARP_NARROW_BARRIERS`' value: unset every sub-mode (`all`, the default since 2026-12-13, user
/// decision); `0`, `off`, `false`, `none` or empty none; `1`, `all`, `on`, `true` every
/// sub-mode; else `place` and `groups` separated by `,` or `+` (case and surrounding space
/// ignored; a word that is neither adds nothing). Pure, for testing.
pub(crate) fn parse(raw: Option<&str>) -> u8 {
    let Some(raw) = raw.map(str::trim) else {
        return ALL;
    };
    let mut mask = 0;
    for word in raw.split([',', '+']).map(str::trim) {
        match word.to_ascii_lowercase().as_str() {
            "place" => mask |= PLACE,
            "groups" => mask |= GROUPS,
            "1" | "all" | "on" | "true" => mask |= ALL,
            _ => {}
        }
    }
    mask
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`mask`], for its thread only.
    pub(crate) static TEST_MASK: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// The sub-modes that are on (read once).
fn mask() -> u8 {
    #[cfg(test)]
    if let Some(mask) = TEST_MASK.get() {
        return mask;
    }
    static MASK: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| {
        let raw = match std::env::var("LARP_NARROW_BARRIERS") {
            Ok(v) => Some(v),
            Err(std::env::VarError::NotPresent) => None,
            // Set, but no text: none of the words, nothing on (as before the default changed).
            Err(std::env::VarError::NotUnicode(_)) => Some(String::new()),
        };
        let mask = parse(raw.as_deref());
        if mask != 0 {
            tracing::info!(
                groups = mask & GROUPS != 0,
                place = mask & PLACE != 0,
                unset = raw.is_none(),
                "LARP_NARROW_BARRIERS: the title's barriers are narrowed (after Darner's DARNER_NARROW_BARRIERS, trustno1 #799, VIctory's VICTORY_NARROW_BARRIERS; default all since 2026-12-13, =0 for off)"
            );
        } else {
            tracing::info!("LARP_NARROW_BARRIERS off (set to {raw:?}; default all since 2026-12-13)");
        }
        mask
    })
}

/// Whether `groups` is on.
pub(crate) fn groups() -> bool {
    mask() & GROUPS != 0
}

/// Whether `place` is on.
pub(crate) fn place() -> bool {
    mask() & PLACE != 0
}

/// What the sites did since the start: buffer entries looked at, left out; copies' waits
/// narrowed, kept as global barriers.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const SEEN: usize = 0;
const SKIPPED: usize = 1;
const NARROWED: usize = 2;
const KEPT: usize = 3;

fn count(which: usize) -> u64 {
    COUNTS[which].fetch_add(1, Ordering::Relaxed) + 1
}

/// The accesses that write a buffer: render target, unordered access, depth-stencil write,
/// stream output, copy destination, resolve destination, acceleration structure write.
const WRITES: u32 = 0x8 | 0x10 | 0x20 | 0x100 | 0x400 | 0x1000 | 0x8000;
const NO_ACCESS: u32 = 0x8000_0000;

/// Whether a buffer entry of the title's `Barrier` call orders anything on the host: not one
/// with SyncBefore or SyncAfter NONE, nor one between two reads. COMMON (any access) and
/// NO_ACCESS (execution or flush only) and any write on either side keep it. Pure, for testing.
pub(crate) fn buffer_needs_host(sync: [u32; 2], access: [u32; 2]) -> bool {
    if sync[0] == 0 || sync[1] == 0 {
        return false;
    }
    let [before, after] = access;
    before == ACCESS_COMMON || after == ACCESS_COMMON || before == NO_ACCESS || after == NO_ACCESS || (before | after) & WRITES != 0
}

/// `crate::barriers::read` asks, for a buffer entry (`sync`, `access` as the title states them)
/// of a call: whether to leave it out (`groups` on and it orders nothing).
pub(crate) fn skip_buffer_entry(sync: [u32; 2], access: [u32; 2]) -> bool {
    if !groups() {
        return false;
    }
    let seen = count(SEEN);
    if buffer_needs_host(sync, access) {
        return false;
    }
    let skipped = count(SKIPPED);
    if skipped == 1 || skipped.is_power_of_two() && skipped >= 4096 {
        tracing::info!(
            seen,
            skipped,
            "LARP_NARROW_BARRIERS=groups: buffer entries of the title's barriers that order nothing are left out (running totals)"
        );
    }
    true
}

/// Which buffer of a title copy a wait names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Side {
    Source,
    Dest,
}

/// The buffer barriers of the wait before (`after` false) or after a copy between two buffers:
/// for each side, its sync and its access, before and after. Before: everything earlier on
/// either buffer is done (ALL to COPY, any access to the copy's). After: later work on either
/// sees the copy (COPY to ALL, the copy's access to any). Pure, for testing.
pub(crate) fn copy_edges(after: bool) -> [(Side, [u32; 2], [u32; 2]); 2] {
    if after {
        [
            (Side::Dest, [SYNC_COPY, SYNC_ALL], [ACCESS_COPY_DEST, ACCESS_COMMON]),
            (Side::Source, [SYNC_COPY, SYNC_ALL], [ACCESS_COPY_SOURCE, ACCESS_COMMON]),
        ]
    } else {
        [
            (Side::Source, [SYNC_ALL, SYNC_COPY], [ACCESS_COMMON, ACCESS_COPY_SOURCE]),
            (Side::Dest, [SYNC_ALL, SYNC_COPY], [ACCESS_COMMON, ACCESS_COPY_DEST]),
        ]
    }
}

/// Whether the waits of a copy of `from` into `to` may name the two buffers: `place` on, two
/// buffers, neither one other resources alias ([`Shadow::aliased`]).
pub(crate) fn place_ok(from: &Shadow, to: &Shadow) -> bool {
    place() && !std::ptr::eq(from, to) && !from.aliased() && !to.aliased()
}

/// The wait before (`after` false) or after a copy of `from` into `to` as buffer barriers on the
/// two buffers, if `ok` ([`place_ok`], asked once for the copy). False: the caller records the
/// global wait it did before.
pub(crate) fn copy_wait(list: &HostList, from: &Shadow, to: &Shadow, ok: bool, after: bool) -> bool {
    if !place() {
        return false;
    }
    if !ok {
        let kept = count(KEPT);
        if kept == 1 || kept.is_power_of_two() && kept >= 1024 {
            tracing::info!(kept, "LARP_NARROW_BARRIERS=place: a copy on the card keeps its global waits (same buffer, or a buffer other resources alias) (running total)");
        }
        return false;
    }
    let mut barriers: Vec<D3D12_BUFFER_BARRIER> = copy_edges(after)
        .into_iter()
        .map(|(side, sync, access)| {
            let buffer = match side {
                Side::Source => &from.buffer,
                Side::Dest => &to.buffer,
            };
            buffer_barrier(buffer, sync, access)
        })
        .collect();
    let group = [D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: barriers.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: barriers.as_ptr() },
    }];
    // SAFETY: an open list; both buffers are held by the copy the list records around, and by
    // the barriers' own references until they are released below.
    list.noted(crate::emptylists::BARRIER);
    unsafe { list.list7.Barrier(&group) };
    for b in &mut barriers {
        // SAFETY: made by `buffer_barrier`, released once.
        unsafe { std::mem::ManuallyDrop::drop(&mut b.pResource) };
    }
    let narrowed = count(NARROWED);
    if narrowed == 1 || narrowed.is_power_of_two() && narrowed >= 1024 {
        tracing::info!(narrowed, "LARP_NARROW_BARRIERS=place: the waits around copies on the card name the copy's two buffers (running total)");
    }
    true
}

/// A buffer barrier on the whole of `resource`.
fn buffer_barrier(resource: &ID3D12Resource, sync: [u32; 2], access: [u32; 2]) -> D3D12_BUFFER_BARRIER {
    D3D12_BUFFER_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(sync[0] as i32),
        SyncAfter: D3D12_BARRIER_SYNC(sync[1] as i32),
        AccessBefore: D3D12_BARRIER_ACCESS(access[0] as i32),
        AccessAfter: D3D12_BARRIER_ACCESS(access[1] as i32),
        pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
        Offset: 0,
        Size: u64::MAX,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_its_words() {
        // Unset: every sub-mode (default since 2026-12-13, user decision).
        assert_eq!(parse(None), ALL);
        for off in ["", " ", "0", "off", "false", "none", "bogus"] {
            assert_eq!(parse(Some(off)), 0, "{off:?}");
        }
        assert_eq!(parse(Some("groups")), GROUPS);
        assert_eq!(parse(Some("place")), PLACE);
        assert_eq!(parse(Some("groups,place")), ALL);
        assert_eq!(parse(Some(" Place + GROUPS ")), ALL);
        for on in ["1", "all", "on", "true", "ALL"] {
            assert_eq!(parse(Some(on)), ALL, "{on:?}");
        }
        // The original's other sub-modes are not here: they add nothing.
        assert_eq!(parse(Some("legacy,sync")), 0);
        assert_eq!(parse(Some("legacy,place")), PLACE);
    }

    /// The default since 2026-12-13: unset is `all`, `1` and `all` are `all` as they were, `0` is
    /// nothing, the old default (each site's own off test: `with_groups_off_no_entry_is_left_out`,
    /// `with_place_off_the_copy_keeps_its_global_waits`). Must fail with the old default (unset
    /// nothing) and with a default that turned `0` on.
    #[test]
    fn unset_is_all_and_zero_is_the_old_default() {
        assert_eq!(parse(None), ALL, "unset");
        assert_eq!(parse(None), parse(Some("all")), "unset reads as `all`");
        assert_eq!(parse(Some("1")), ALL, "`1`, the user's launcher");
        assert_eq!(parse(Some("all")), ALL);
        assert_eq!(parse(Some("0")), 0, "`0`: nothing, as unset was before");
        // `0` gives the sites the path they had with nothing set.
        TEST_MASK.set(Some(parse(Some("0"))));
        assert!(!groups() && !place());
        assert!(!skip_buffer_entry([CS, PS], [SRV, SRV]), "`0`: the entry between reads is passed as before");
        TEST_MASK.set(Some(parse(None)));
        assert!(groups() && place());
        assert!(skip_buffer_entry([CS, PS], [SRV, SRV]), "unset: the entry between reads is left out");
        TEST_MASK.set(None);
    }

    const SRV: u32 = 0x80;
    const UAV: u32 = 0x10;
    const INDIRECT: u32 = 0x200;
    const CS: u32 = 0x80;
    const PS: u32 = 0x10;

    #[test]
    fn only_entries_between_reads_order_nothing() {
        // Reads on both sides: nothing to order.
        assert!(!buffer_needs_host([CS, PS], [SRV, SRV]));
        assert!(!buffer_needs_host([CS, 0x800], [SRV, INDIRECT]));
        // A write on either side, any access, or no access: kept.
        assert!(buffer_needs_host([CS, CS], [UAV, UAV]));
        assert!(buffer_needs_host([CS, PS], [UAV, SRV]));
        assert!(buffer_needs_host([CS, PS], [SRV, 0x400]));
        assert!(buffer_needs_host([CS, PS], [ACCESS_COMMON, SRV]));
        assert!(buffer_needs_host([CS, PS], [SRV, ACCESS_COMMON]));
        assert!(buffer_needs_host([CS, PS], [NO_ACCESS, SRV]));
        // Sync NONE on a side orders nothing whatever the accesses.
        assert!(!buffer_needs_host([0, PS], [UAV, UAV]));
        assert!(!buffer_needs_host([CS, 0], [UAV, UAV]));
    }

    /// Must fail with the switch off: no entry is left out.
    #[test]
    fn with_groups_off_no_entry_is_left_out() {
        TEST_MASK.set(Some(0));
        assert!(!skip_buffer_entry([CS, PS], [SRV, SRV]));
        TEST_MASK.set(Some(PLACE));
        assert!(!skip_buffer_entry([CS, PS], [SRV, SRV]));
        TEST_MASK.set(Some(GROUPS));
        assert!(skip_buffer_entry([CS, PS], [SRV, SRV]));
        assert!(!skip_buffer_entry([CS, PS], [UAV, SRV]));
        TEST_MASK.set(None);
    }

    #[test]
    fn a_copys_waits_name_its_two_buffers_and_close_what_they_open() {
        let before = copy_edges(false);
        let after = copy_edges(true);
        // Before: everything earlier (ALL, any access) to the copy's own scope and access.
        for (side, sync, access) in before {
            assert_eq!(sync, [SYNC_ALL, SYNC_COPY]);
            assert_eq!(access[0], ACCESS_COMMON);
            assert_eq!(access[1], if side == Side::Source { ACCESS_COPY_SOURCE } else { ACCESS_COPY_DEST });
        }
        // After: the copy's scope and access to everything later.
        for (side, sync, access) in after {
            assert_eq!(sync, [SYNC_COPY, SYNC_ALL]);
            assert_eq!(access[1], ACCESS_COMMON);
            assert_eq!(access[0], if side == Side::Source { ACCESS_COPY_SOURCE } else { ACCESS_COPY_DEST });
        }
        // Each side is named once on each side of the copy.
        for edges in [before, after] {
            assert_ne!(edges[0].0, edges[1].0);
        }
    }

    /// Must fail with the switch off: the waits stay the global ones.
    #[test]
    fn with_place_off_the_copy_keeps_its_global_waits() {
        TEST_MASK.set(Some(GROUPS));
        assert!(!place());
        assert!(groups());
        TEST_MASK.set(Some(PLACE));
        assert!(place());
        TEST_MASK.set(None);
    }
}
