//! `LARP_DEEP_BARRIERS=1` (launch, off by default): three narrowings of the
//! title's barriers on top of Loom (`super::loom`).
//!
//! - Subsumption: a global entry Loom buffers that a buffered one covers in
//!   both syncs and both accesses is left out, and a buffered one the new
//!   one covers goes, where Loom kept every entry not identical ([`push`],
//!   [`subsume`]). Only with `LARP_BARRIER_COALESCE` or
//!   `LARP_SYNC_AFTER_COMPUTE` (Loom buffers nothing without them).
//! - Before a dispatch, with `LARP_SYNC_AFTER_COMPUTE`: a texture entry into
//!   GENERIC_READ whose SyncAfter names shading stages and the copy stage
//!   the host adds there (`super::side`, with COPY_SOURCE beside
//!   compute's accesses) gets SyncAfter COMPUTE_SHADING with the copy stage
//!   kept, its graphics read owed to the next work that is not a dispatch as
//!   Loom's own narrowing does ([`narrow_generic_read`]). Loom's own rule
//!   never takes these entries: every title transition to a shader-resource
//!   layout carries the added copy stage.
//! - A title call's texture entries, with or without Loom
//!   ([`refine_textures`]): one from a read-only access to a read-only
//!   access in the same host layout (no write, no discard) is left out;
//!   SyncBefore of one leaving a render target or a depth write that names
//!   more than the render-target or depth stage is narrowed to that stage.
//!
//! Ported by hand from RicerBoy/DropItLikeItsHot b01eee1d2 (dilih-stable
//! 1.4.1, `crates/larp-gpu/src/barriers/deep.rs`, GPL-3.0; CREDITS.md), which
//! has them from the Atlas package's Loom C46 (after VIKit d50d6df8) and
//! C51A/C51B (GPL-3.0-or-later). It is on by default there; here it starts
//! off, and off nothing below runs (each hook is behind [`on`]).
//!
//! Where ours differs from theirs:
//! 1. An entry covers another only when both their rule and ours
//!    (`Global::subsumes`) say so: theirs lets
//!    COMMON cover every access and ALL_SHADING cover NON_PIXEL_SHADING,
//!    ours does not; ours lets anything cover NO_ACCESS, theirs keeps
//!    NO_ACCESS and SPLIT exact.
//! 2. The GENERIC_READ narrowing is refused when the entry's AccessAfter is
//!    COPY_SOURCE alone: no shader read would be owed, and our owed wait
//!    reads an empty access as "any" (`super::loom`, difference 2 there).
//! 3. The owed wait names the entry's own SyncBefore and AccessBefore, as
//!    every wait Loom owes here does.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{
    ACCESS_COMMON, ACCESS_COPY_SOURCE, ACCESS_DEPTH_STENCIL_WRITE, ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE, Global,
    LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_GENERIC_READ, LAYOUT_RENDER_TARGET, LAYOUT_UNDEFINED, SYNC_ALL,
    SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_DEPTH_STENCIL, Texture,
};

const SYNC_RENDER_TARGET: u32 = 0x40;
const SYNC_SPLIT: u32 = 0x8000_0000;
const ACCESS_RENDER_TARGET: u32 = 0x8;
const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
const ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
/// Accesses a texture is only read through.
const READ_ONLY: u32 = ACCESS_SHADER_RESOURCE | ACCESS_DEPTH_STENCIL_READ | ACCESS_COPY_SOURCE | ACCESS_RESOLVE_SOURCE;

const _: () = {
    use windows::Win32::Graphics::Direct3D12::*;
    assert!(SYNC_RENDER_TARGET == D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32);
    assert!(SYNC_SPLIT == D3D12_BARRIER_SYNC_SPLIT.0 as u32);
    assert!(ACCESS_RENDER_TARGET == D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32);
    assert!(ACCESS_DEPTH_STENCIL_READ == D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 as u32);
    assert!(ACCESS_RESOLVE_SOURCE == D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0 as u32);
};

/// Whether `LARP_DEEP_BARRIERS` is on (on by default since 21 Dec, `0` turns it off;
/// read once; a test's override first).
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    super::port_switch_default_on("LARP_DEEP_BARRIERS", &ON)
}

// What it did since the last 30-s line.
const C_SUBSUMED: usize = 0;
const C_GENERIC_READ: usize = 1;
const C_READ_TO_READ: usize = 2;
const C_TARGET_DEPTH: usize = 3;
static C: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Its part of Loom's 30-s line (taken: the counts restart at 0).
pub(super) fn take_line(frames: f64) -> String {
    let [subsumed, generic_read, read_to_read, target_depth] =
        std::array::from_fn(|i| C[i].swap(0, Relaxed) as f64 / frames.max(1.0));
    format!(
        "; LARP_DEEP_BARRIERS per frame: buffered globals left out {subsumed:.1}, GENERIC_READ SyncAfter narrowed {generic_read:.1}, read-to-read texture entries left out {read_to_read:.1}, target/depth SyncBefore narrowed {target_depth:.1}"
    )
}

/// Whether `big` covers every stage and access of `small`: by our rule and
/// by theirs (SPLIT and NO_ACCESS only by themselves).
fn covers(big: &Global, small: &Global) -> bool {
    let exact = |a: u32, b: u32, bit: u32| (a | b) & bit == 0 || a == b;
    big.subsumes(small)
        && (0..2).all(|i| {
            exact(big.sync[i], small.sync[i], SYNC_SPLIT) && exact(big.access[i], small.access[i], ACCESS_NO_ACCESS)
        })
}

/// `g` into `globals`: left out if one there covers it; those it covers go.
pub(super) fn push(globals: &mut Vec<Global>, g: Global) {
    if globals.iter().any(|p| covers(p, &g)) {
        if !globals.contains(&g) {
            C[C_SUBSUMED].fetch_add(1, Relaxed);
        }
        return;
    }
    let before = globals.len();
    globals.retain(|p| !covers(&g, p));
    C[C_SUBSUMED].fetch_add((before - globals.len()) as u64, Relaxed);
    globals.push(g);
}

/// `globals` without the entries another of them covers (after the owed
/// wait was added or a SyncAfter narrowed, which can make one cover another).
pub(super) fn subsume(globals: &mut Vec<Global>) {
    if globals.len() > 1 {
        let all = std::mem::take(globals);
        for g in all {
            push(globals, g);
        }
    }
}

/// Before a dispatch, for a texture entry Loom's own narrowing leaves (it
/// names SYNC_COPY and COPY_SOURCE after): into GENERIC_READ, after shading
/// stages and the copy stage only, graphics stages among them, with
/// compute's accesses and COPY_SOURCE: SyncAfter becomes COMPUTE_SHADING
/// with the copy stage kept. The access after owed to graphics (never
/// empty), if narrowed. `shading`, `has_compute`, `compute`: Loom's sets.
pub(super) fn narrow_generic_read(t: &mut Texture, shading: u32, has_compute: u32, compute: u32) -> Option<u32> {
    let after = t.sync[1];
    let owed = t.access[1] & !ACCESS_COPY_SOURCE;
    let narrows = t.layout[1] == LAYOUT_GENERIC_READ
        && after & has_compute != 0
        && after & !(shading | SYNC_COPY) == 0
        && after & shading & !SYNC_COMPUTE_SHADING != 0
        && t.access[1] != ACCESS_COMMON
        && t.access[1] & !(compute | ACCESS_COPY_SOURCE) == 0
        && owed != 0;
    if !narrows {
        return None;
    }
    t.sync[1] = SYNC_COMPUTE_SHADING | (after & SYNC_COPY);
    C[C_GENERIC_READ].fetch_add(1, Relaxed);
    Some(owed)
}

/// A title call's texture entries: read-to-read ones in one layout left out,
/// SyncBefore of a render target's or depth write's narrowed. How many
/// entries were left out or changed.
pub(super) fn refine_textures(textures: &mut Vec<Texture>) -> u32 {
    let mut changed = 0;
    textures.retain_mut(|t| {
        if t.layout[0] == t.layout[1]
            && t.layout[0] != LAYOUT_UNDEFINED
            && t.flags == 0
            && t.access.iter().all(|&a| a != ACCESS_COMMON && a & !READ_ONLY == 0)
        {
            changed += 1;
            C[C_READ_TO_READ].fetch_add(1, Relaxed);
            return false;
        }
        let wide = |own: u32| t.sync[0] != own && t.sync[0] & (SYNC_ALL | SYNC_ALL_SHADING | own) != 0;
        if t.layout[0] == LAYOUT_RENDER_TARGET && t.access[0] == ACCESS_RENDER_TARGET && wide(SYNC_RENDER_TARGET) {
            t.sync[0] = SYNC_RENDER_TARGET;
            changed += 1;
            C[C_TARGET_DEPTH].fetch_add(1, Relaxed);
        } else if t.layout[0] == LAYOUT_DEPTH_STENCIL_WRITE
            && t.access[0] == ACCESS_DEPTH_STENCIL_WRITE
            && wide(SYNC_DEPTH_STENCIL)
        {
            t.sync[0] = SYNC_DEPTH_STENCIL;
            changed += 1;
            C[C_TARGET_DEPTH].fetch_add(1, Relaxed);
        }
        true
    });
    changed
}

#[cfg(test)]
mod tests {
    use super::super::{ACCESS_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS, SYNC_NON_PIXEL_SHADING, WHOLE};
    use super::*;

    const PIXEL: u32 = 0x10;

    fn tex(sync: [u32; 2], access: [u32; 2], layout: [u32; 2]) -> Texture {
        Texture { sync, access, layout, resource: std::ptr::null_mut(), sub: WHOLE, flags: 0 }
    }

    /// A wider buffered global stands for a narrower one, in either order of
    /// arrival; SPLIT and NO_ACCESS are covered only by themselves. Fails if
    /// `covers` were always true (the SPLIT and NO_ACCESS entries would go)
    /// or always false (the narrow entry would stay).
    #[test]
    fn a_wider_global_covers_a_narrower_one_and_split_or_no_access_stay_exact() {
        let wide = Global { sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING], access: [ACCESS_COMMON, ACCESS_COMMON] };
        let narrow = Global {
            sync: [SYNC_COMPUTE_SHADING, PIXEL],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let mut g = vec![narrow];
        push(&mut g, wide);
        assert_eq!(g, [wide]);
        push(&mut g, narrow);
        assert_eq!(g, [wide]);
        let split = Global { sync: [SYNC_SPLIT, SYNC_COMPUTE_SHADING], access: [ACCESS_COMMON, ACCESS_COMMON] };
        push(&mut g, split);
        assert_eq!(g.len(), 2);
        let none =
            Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS] };
        push(&mut g, none);
        assert_eq!(g.len(), 3, "NO_ACCESS is not covered by COMMON here (their rule)");
        // Negative control: an entry the wide one does not cover stays beside it.
        let copy = Global { sync: [SYNC_COPY, SYNC_COPY], access: [ACCESS_COPY_SOURCE, ACCESS_COPY_SOURCE] };
        push(&mut g, copy);
        assert_eq!(g.len(), 4);
        // Our rule is the stricter one for NON_PIXEL_SHADING: ALL_SHADING does not cover it.
        let mut g = vec![wide];
        push(&mut g, Global { sync: [SYNC_NON_PIXEL_SHADING, SYNC_NON_PIXEL_SHADING], ..wide });
        assert_eq!(g.len(), 2);
    }

    /// After a narrowing two buffered entries can be the same or cover each
    /// other: one stays, never neither.
    #[test]
    fn subsume_keeps_one_of_two_that_cover_each_other() {
        let a = Global { sync: [SYNC_ALL, SYNC_COMPUTE_SHADING], access: [ACCESS_COMMON, ACCESS_COMMON] };
        let mut g = vec![a, a, Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], ..a }];
        subsume(&mut g);
        assert_eq!(g, [a]);
        let mut one = vec![a];
        subsume(&mut one);
        assert_eq!(one, [a]);
    }

    #[test]
    fn generic_read_keeps_the_copy_stage_and_owes_the_shader_read() {
        let shading = 0x8 | 0x10 | SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING | 0x2000;
        let has_compute = SYNC_ALL | SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING | 0x2000;
        let compute = 0x2 | ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE;
        let mut t = tex(
            [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ],
        );
        assert_eq!(narrow_generic_read(&mut t, shading, has_compute, compute), Some(ACCESS_SHADER_RESOURCE));
        assert_eq!(t.sync[1], SYNC_COMPUTE_SHADING | SYNC_COPY, "the copy stage the host added stays");
        assert_eq!(t.access[1], ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, "the accesses are the entry's own");
        // Narrowed once: compute and copy alone name no graphics stage to owe.
        assert_eq!(narrow_generic_read(&mut t, shading, has_compute, compute), None);
        // Into another layout: left as it is.
        let wide = [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY];
        let mut u = tex(wide, t.access, [LAYOUT_UNORDERED_ACCESS, LAYOUT_RENDER_TARGET]);
        assert_eq!(narrow_generic_read(&mut u, shading, has_compute, compute), None);
        assert_eq!(u.sync, wide);
        // A stage after that is neither shading nor copy (the target stage): left.
        let mut u = tex([SYNC_COMPUTE_SHADING, wide[1] | SYNC_RENDER_TARGET], t.access, t.layout);
        assert_eq!(narrow_generic_read(&mut u, shading, has_compute, compute), None);
        // COPY_SOURCE alone after: no shader read to owe, left (difference 2).
        let mut u = tex(wide, [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE], t.layout);
        assert_eq!(narrow_generic_read(&mut u, shading, has_compute, compute), None);
        assert_eq!(u.sync, wide);
        // Any access after: left (the graphics side could be anything).
        let mut u = tex(wide, [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON], t.layout);
        assert_eq!(narrow_generic_read(&mut u, shading, has_compute, compute), None);
    }

    #[test]
    fn read_to_read_goes_and_target_and_depth_waits_narrow() {
        let mut list = vec![
            tex([SYNC_ALL_SHADING; 2], [ACCESS_SHADER_RESOURCE; 2], [LAYOUT_GENERIC_READ; 2]),
            tex(
                [SYNC_ALL_SHADING; 2],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ],
            ),
            tex(
                [SYNC_ALL, SYNC_ALL_SHADING],
                [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_SHADER_RESOURCE],
                [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_GENERIC_READ],
            ),
            // A write in the same layout stays as it is.
            tex([SYNC_ALL_SHADING; 2], [ACCESS_UNORDERED_ACCESS; 2], [LAYOUT_UNORDERED_ACCESS; 2]),
        ];
        assert_eq!(refine_textures(&mut list), 3);
        assert_eq!(list.len(), 3);
        assert_eq!(list[0].sync, [SYNC_RENDER_TARGET, SYNC_ALL_SHADING]);
        assert_eq!(list[1].sync, [SYNC_DEPTH_STENCIL, SYNC_ALL_SHADING]);
        assert_eq!(list[2].sync, [SYNC_ALL_SHADING; 2]);
    }

    /// What must stay: a read-to-read entry that discards, one between two
    /// layouts, one with any access, one from UNDEFINED; a target entry whose
    /// access before is not the target's alone, or whose SyncBefore is the
    /// target stage already or a split. Fails if the rule dropped or narrowed
    /// more than it says.
    #[test]
    fn what_is_not_a_plain_read_or_a_plain_target_stays() {
        let read = tex([SYNC_ALL_SHADING; 2], [ACCESS_SHADER_RESOURCE; 2], [LAYOUT_GENERIC_READ; 2]);
        let mut list = vec![
            Texture { flags: 1, ..read },
            Texture { layout: [LAYOUT_GENERIC_READ, 5], ..read },
            Texture { access: [ACCESS_COMMON, ACCESS_SHADER_RESOURCE], ..read },
            Texture { layout: [LAYOUT_UNDEFINED; 2], ..read },
            tex([SYNC_ALL, SYNC_ALL], [ACCESS_RENDER_TARGET | ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE], [
                LAYOUT_RENDER_TARGET,
                LAYOUT_GENERIC_READ,
            ]),
            tex([SYNC_RENDER_TARGET, SYNC_ALL], [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE], [
                LAYOUT_RENDER_TARGET,
                LAYOUT_GENERIC_READ,
            ]),
            tex([SYNC_SPLIT, SYNC_ALL], [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE], [
                LAYOUT_RENDER_TARGET,
                LAYOUT_GENERIC_READ,
            ]),
        ];
        let before: Vec<_> = list.iter().map(|t| (t.sync, t.access, t.layout, t.flags)).collect();
        assert_eq!(refine_textures(&mut list), 0);
        let after: Vec<_> = list.iter().map(|t| (t.sync, t.access, t.layout, t.flags)).collect();
        assert_eq!(before, after);
    }
}
