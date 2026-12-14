//! `LARP_SMEM_VEC` ([`super::super::ports::smem_vec`]): the dwords of one scalar load of
//! several, read by raw loads of up to four dwords.
//!
//! Ported by hand from sozialamt's `raw_load_dwords` (dilih PR #354, head 0923a611, in
//! RicerBoy/DropItLikeItsHot fc49d612, GPL-3.0-or-later). There it acts on every host and
//! is called exact because "D3D12 `rawBufferLoad` bounds-checks per 32-bit component";
//! D3D12 does not say so, and WARP returns the bytes past a view's end where the RTX 5080
//! zeroes each dword on its own (`buffer_tests`, `cut_smem_reads_every_dword_...`), so here
//! it acts on NVIDIA hosts only ([`super::smem_rows_host`]), as `LARP_CUT_SMEM` does.
//!
//! Dword `k` of the load was read at `min(shifted(addr + 4 k), LAST)`; it is now read at
//! `min(shifted(addr + 4 k0), LAST) + 4 (k - k0)`, `k0` the first dword of its load of four
//! (`shifted`: [`Lower::shifted`], `LAST`: the clamp every raw load takes in
//! `Shader::op`, 0x7fff_ffc0). [`same_read`] is that comparison; the two are the same byte,
//! or both at or past `LAST` (past every view, which ends by
//! `super::super::shader::CONSTANTS_REACH`), for every `addr` whose load does not itself
//! pass 2^32 and every shift a view can have (at most `CONSTANTS_REACH`). Not the same:
//! - a load whose own bytes pass 2^32 (`addr` of -4 to -60 as the code computes it): the
//!   dwords past the wrap were read from the view's first bytes, and now read zero as the
//!   dwords before the wrap did and do. The console adds the offset to the buffer's 64-bit
//!   address, which does not wrap (read in the ISA's description, not run on a console);
//! - a shift no list entry can hold (past `CONSTANTS_REACH`: a stray word). `LARP_CUT_SMEM`
//!   keeps its rows inside 16 bytes for that case; an offset the code computes has no such
//!   alignment to keep.

use super::{Attr, Bin, Lower, V};

impl Lower<'_> {
    /// `count` dwords from byte `addr` of the raw view `h`, which begins `shift` bytes
    /// early ([`Lower::view_shift`]; none: a view that begins where the console's does), in
    /// the current block: loads of up to four dwords, each at its first dword's place.
    pub(super) fn wide_dwords(&mut self, h: V, addr: V, shift: Option<V>, count: u32) -> Vec<V> {
        let c = self.cur;
        let mut out = Vec::with_capacity(count as usize);
        let mut k = 0;
        while k < count {
            let len = (count - k).min(4);
            let at = if k == 0 {
                addr
            } else {
                let off = self.s.m.i32(4 * k);
                self.s.m.bin(c, Bin::Add, addr, off)
            };
            let at = match shift {
                Some(shift) => self.shifted(at, shift),
                None => at,
            };
            let mask = self.s.m.i8((1u8 << len) - 1);
            let (u, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
            let r = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, self.s.t.res_ret, 139, &[h, at, u, mask, al]);
            for lane in 0..len {
                #[cfg(test)]
                if lane > 0 && super::super::ports::smem_vec_planted() {
                    out.push(self.s.m.i32(0));
                    continue;
                }
                let x = self.s.m.extract(c, r, lane);
                out.push(self.as_int(x));
            }
            k += len;
        }
        out
    }
}

/// Whether `LARP_SMEM_VEC` acts on a scalar load of `count` dwords: with the switch on, on
/// a host that bounds each dword of a raw load on its own, for a load of several.
pub(super) fn wide(count: u32) -> bool {
    count > 1 && super::super::ports::smem_vec() && super::smem_rows_host()
}

/// The clamp of a raw load's byte offset (`Shader::op`).
#[cfg(test)]
const LAST: u32 = 0x7fff_ffc0;

/// Tests, the model of the two forms: whether dword `k` of a load at `addr` through a view
/// shifted by `shift` is read at the same byte by its own load (`.0`) and by the load of
/// four it is in (`.1`), or by both past every view.
#[cfg(test)]
fn same_read(addr: u32, shift: u32, k: u32) -> (u64, u64, bool) {
    let shifted = |p: u32| {
        let sum = p.wrapping_add(shift);
        (if sum < shift { p } else { sum }).min(LAST)
    };
    let k0 = k & !3;
    let own = u64::from(shifted(addr.wrapping_add(4 * k)));
    let wide = u64::from(shifted(addr.wrapping_add(4 * k0))) + u64::from(4 * (k - k0));
    (own, wide, own == wide || (own >= u64::from(LAST) && wide >= u64::from(LAST)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every dword of every load whose bytes do not pass 2^32, through every shift a view
    /// can have, is the same read both ways; the two cases the file's head names are not
    /// (the comparison can tell: the negative controls).
    #[test]
    fn smem_vec_reads_each_dword_where_its_own_load_did() {
        let reach = crate::emit::shader::CONSTANTS_REACH as u32;
        let mut addrs: Vec<u32> = Vec::new();
        for base in [0u32, 0x100, reach - 0x40, reach, LAST - 0x40, LAST, 0x8000_0000, 0x8001_0000, 0xffff_ff00] {
            for d in 0..0x48u32 {
                addrs.push(base.wrapping_add(d));
                addrs.push(base.wrapping_sub(d));
            }
        }
        let mut shifts: Vec<u32> = vec![0, 4, 8, 12, 16, 0x80, 0x100, reach - 16, reach];
        shifts.extend((0..64).map(|i| (i * 0x01ff_fff0u32) & !15).filter(|&s| s <= reach));
        let (mut checked, mut clamped) = (0u64, 0u64);
        for count in [2u32, 3, 4, 8, 16] {
            for &addr in &addrs {
                if u64::from(addr) + 4 * u64::from(count) > 1 << 32 {
                    continue;
                }
                for &shift in &shifts {
                    for k in 0..count {
                        let (own, wide, same) = same_read(addr, shift, k);
                        assert!(same, "dword {k} of {count} at {addr:#x} through {shift:#x}: {own:#x} or {wide:#x}");
                        checked += 1;
                        clamped += u64::from(own != wide);
                    }
                }
            }
        }
        assert!(checked > 100_000 && clamped > 0, "{checked} reads, {clamped} past every view: the edges were not reached");
        // Must fail: a load whose bytes pass 2^32. Its second dword was read from the
        // view's first bytes; the wide load reads past every view.
        let (own, wide, same) = same_read(0xffff_fffc, 16, 1);
        assert!(!same && own == 16 && wide == u64::from(LAST) + 4);
        // Must fail: a shift no list entry holds.
        let (own, wide, same) = same_read(12, 0xffff_fff0, 1);
        assert!(!same && own == 16 && wide == u64::from(LAST) + 4);
        // Must fail: a model whose wide load skipped the shift would read other bytes.
        assert_ne!(same_read(64, 16, 1).1, 64 + 4);
    }
}
