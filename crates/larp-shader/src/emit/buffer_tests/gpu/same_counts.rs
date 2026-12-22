//! Whose counts cut the translator's tap (RECOMP-1, compute-4: four mesh programs DIFFERENT on real draws).
//!
//! The translator's own test tap keeps every lane's triangle; the group's counts say which are drawn. They were
//! the reference's (the console's code run on the CPU). Where the captured images or the typed views' formats are
//! in place (`real_bindings`), the reference runs on made-up ones and is left out of the verdict, but its counts
//! still cut the translation's triangles: 30332cf8 read the game's R32_UINT view, drew 128 triangles in group 0,
//! the reference 87, and the translation "drew nothing" past 87 while the native form drew them (SAME with
//! `LARP_SAME_REAL=0`). There the counts are the translation's own, read from its tap.py tap (`--retap`), whose
//! group begins with them as the native form's does.

use std::collections::BTreeMap;

/// Each group's vertex and primitive counts in a tap.py tap of `group` dwords a group (`Layout::group`): its
/// first two dwords; a group that set none is left out (then no count cuts it).
pub(super) fn of(tap: &[u32], group: usize, groups: u32) -> BTreeMap<u32, (u32, u32)> {
    let mut out = BTreeMap::new();
    for g in 0..groups {
        let d = |i: usize| tap.get(g as usize * group + i).copied().filter(|&x| x != super::NOTHING);
        if let (Some(v), Some(p)) = (d(0), d(1)) {
            out.insert(g, (v, p));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_counts_are_each_group_s_first_two_dwords() {
        let n = super::super::NOTHING;
        // (group 0: 108 vertices, 128 triangles; group 1 set none; group 2: 53 and 64)
        let tap = [108, 128, 7, 7, n, n, 7, 7, 53, 64, 7, 7];
        let got = of(&tap, 4, 3);
        assert_eq!(got, BTreeMap::from([(0, (108, 128)), (2, (53, 64))]));
        // (must fail: a group past the tap, or another stride, does not read the counts)
        assert_eq!(of(&tap, 4, 4).len(), 2);
        assert_ne!(of(&tap, 3, 3), got);
    }
}
