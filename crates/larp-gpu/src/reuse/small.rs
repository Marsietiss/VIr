//! `LARP_COPY_SLAB` (on, `0` turns it off, read once): the small host copies on the card alone (buffer
//! objects' copies and copies of memory the GPU owns, `crate::shadow`) of up to 16 KB lie on 512
//! bytes of shared heaps instead of taking 64 KiB each. A larger number is the longest copy taken
//! in KB, up to [`MOST_KB`].
//!
//! Each copy is still a buffer of its own, placed with D3D12's tight alignment (a buffer on 256
//! bytes instead of 64 KiB), so views, barriers, descriptors and retirement see nothing new. On 512
//! bytes, not 256: a texture upload reads its buffer at multiples of 512, and a copy's bytes must lie
//! there as they do on 64 KiB. A buffer ends in at least 256 bytes of zeros past the title's last,
//! which a constant view rounded up to 256 bytes reads into.
//!
//! What the 64 KiB buffer gave and this does not: a view the host does not bound (a root view) that
//! runs past the copy's end reads, or writes, the next copy's bytes where it met zeros of its own.
//!
//! A host without tight alignment, or the first buffer it refuses, turns this off for the run and the
//! copies are made as before. The proof line: `small copies (LARP_COPY_SLAB)` in `card memory, of the
//! layer's own`.

use super::*;
use windows::Win32::Graphics::Direct3D12::{D3D12_FEATURE, D3D12_RESOURCE_FLAGS};

use crate::host::BufferFit;

/// What a copy lies on.
const STEP: u64 = 512;
/// The size of a heap of small copies.
const HEAP: u64 = 2 << 20;
/// What the heaps kept may hold past twice the copies alive.
const SPARE: u64 = 8 << 20;
/// The longest copy a number may ask for: with its zeros it still takes less than 64 KiB.
const MOST_KB: u64 = 56;
/// The longest copy taken with nothing asked.
const MOST: u64 = 16 << 10;
/// `D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT` (Agility 1.618): one word, the tier, 0 for none.
const TIGHT_ALIGNMENT: D3D12_FEATURE = D3D12_FEATURE(54);
/// `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT`.
const USE_TIGHT_ALIGNMENT: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAGS(0x400);

static SMALL_COUNTS: Counts = Counts::new();
static SMALL: ReuseSlabs<ID3D12Heap> = ReuseSlabs::stepped(&SMALL_COUNTS, tight_over_budget, STEP, ALIGN, SPARE);
/// Small copies made on 64 KiB after all.
static MISSED: AtomicU64 = AtomicU64::new(0);
/// The host refused a buffer.
static REFUSED: AtomicBool = AtomicBool::new(false);

/// The longest copy `LARP_COPY_SLAB` asks for, in bytes: [`MOST`] with nothing asked; 0: off.
fn most_of(v: Option<&str>) -> u64 {
    match v.map(str::trim) {
        None | Some("" | "1" | "on") => MOST,
        Some(n) => n.parse::<u64>().map_or(0, |kb| kb.min(MOST_KB) << 10),
    }
}

fn most() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| {
        let most = most_of(std::env::var("LARP_COPY_SLAB").ok().as_deref());
        if most != 0 {
            tracing::info!("LARP_COPY_SLAB on: host copies on the card of up to {} KB lie on {STEP} bytes of shared heaps", most >> 10);
        }
        most
    })
}

/// Whether a copy of `len` bytes is one of these, with `most` the longest ([`most_of`]; 0: none is).
fn takes(len: u64, most: u64) -> bool {
    len != 0 && len <= most
}

/// The width of the buffer of a copy of `len` bytes.
fn width(len: u64) -> u64 {
    len.next_multiple_of(256) + 256
}

/// How the host takes a buffer on less than 64 KiB, asked once; `None`: it does not.
fn fit(host: &crate::host::Host) -> Option<BufferFit> {
    static FIT: OnceLock<Option<BufferFit>> = OnceLock::new();
    *FIT.get_or_init(|| {
        let mut tier = 0i32;
        // SAFETY: writes `tier` of the given size.
        let asked = unsafe { host.device.CheckFeatureSupport(TIGHT_ALIGNMENT, (&raw mut tier).cast(), size_of_val(&tier) as u32) };
        // The answer must fit the steps: a buffer the host makes larger than its slot would lie over the next.
        let fits = |fit: &BufferFit| {
            [1, 4 << 10, 16 << 10, MOST_KB << 10].into_iter().map(width).all(|w| {
                // SAFETY: a plain query.
                let info = unsafe { host.device.GetResourceAllocationInfo(0, &[fit.desc(w)]) };
                info.SizeInBytes <= w.next_multiple_of(STEP) && info.Alignment <= STEP
            })
        };
        let fit = (asked.is_ok() && tier >= 1)
            .then(|| [256, 0].map(|alignment| BufferFit { alignment, flags: USE_TIGHT_ALIGNMENT }).into_iter().find(fits))
            .flatten();
        match fit {
            Some(fit) => tracing::info!(tier, alignment = fit.alignment, "LARP_COPY_SLAB: the host places buffers on {STEP} bytes"),
            None => tracing::info!(tier, asked = ?asked.err(), "LARP_COPY_SLAB: the host has no tight alignment, copies stay on 64 KiB"),
        }
        fit
    })
}

/// A zeroed buffer for a copy of `len` bytes, with its width; `None`: make it as before (the switch
/// is off, the copy is too long, or the host cannot).
pub(crate) fn buffer(len: u64, uploaded: bool) -> Option<(ID3D12Resource, u64)> {
    if !takes(len, most()) || REFUSED.load(Relaxed) {
        return None;
    }
    let host = crate::host::host()?;
    let fit = fit(host)?;
    let width = width(len);
    let pool = if uploaded { PoolKind::Uploaded } else { PoolKind::Owned };
    let made = SMALL
        .allocate(
            pool, width, HEAP, !matches!(ZERO_SOURCE.get(), Some(None)),
            |_| true,
            |cap| host.buffer_heap(crate::hostmem::Pool::Copies, cap),
        )
        .and_then(|slot| {
            placed(slot, width, |slot| {
                let buffer = match pool {
                    PoolKind::Owned => host.owned_title_buffer_fit(width, Some((&slot.heap, slot.offset)), fit),
                    PoolKind::Uploaded => host.uav_buffer_from_fit(&slot.heap, slot.offset, width, fit),
                };
                if buffer.is_none() && !REFUSED.swap(true, Relaxed) {
                    tracing::warn!(width, offset = slot.offset, "LARP_COPY_SLAB: the host refused a small buffer, off for this run");
                }
                buffer
            })
        });
    if made.is_none() {
        MISSED.fetch_add(1, Relaxed);
    }
    made.map(|buffer| (buffer, width))
}

pub(super) fn sweep() {
    SMALL.sweep(|stamp| crate::host::long_ago(stamp, 2000, 60));
}

/// The proof line's part; empty with the switch off.
pub(crate) fn text() -> String {
    if most() == 0 {
        return String::new();
    }
    let [slots, live, kept] = [&SMALL_COUNTS.slots, &SMALL_COUNTS.live, &SMALL_COUNTS.kept].map(|n| n.load(Relaxed));
    words(slots, live, kept, MISSED.load(Relaxed))
}

fn words(slots: u64, live: u64, kept: u64, missed: u64) -> String {
    let mb = |b: u64| b as f64 / f64::from(1u32 << 20);
    let before = slots * ALIGN;
    format!(
        "small copies (LARP_COPY_SLAB) {slots} of {:.1} MB in {:.1} MB of shared heaps instead of {:.1} MB on 64 KiB: {:.1} MB \
         saved, {missed} made on 64 KiB after all",
        mb(live),
        mb(kept),
        mb(before),
        mb(before) - mb(kept),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_small_copy_slab_is_on_unless_turned_off_and_a_number_is_its_longest_copy() {
        assert_eq!((most_of(None), most_of(Some(""))), (MOST, MOST));
        for off in [Some("0"), Some("off"), Some("-1"), Some("no")] {
            assert_eq!(most_of(off), 0, "{off:?}");
        }
        assert_eq!(most_of(Some("1")), 16 << 10);
        assert_eq!(most_of(Some(" on ")), 16 << 10);
        assert_eq!(most_of(Some("32")), 32 << 10);
        assert_eq!(most_of(Some("4096")), MOST_KB << 10);
        // Off, no copy is taken, so nothing is asked of the host; on, those up to the longest.
        for len in [0, 1, 256, 16 << 10] {
            assert!(!takes(len, most_of(Some("0"))), "{len}");
        }
        assert!(!takes(0, MOST) && takes(1, MOST) && takes(MOST, MOST) && !takes(MOST + 1, MOST));
    }

    /// Must fail: a width without the zeros a constant view's rounding reads, or a longest copy that
    /// takes a whole 64 KiB.
    #[test]
    fn a_small_copy_ends_in_zeros_and_takes_less_than_64_kib() {
        for len in [1, 255, 256, 257, 4096, 16 << 10, MOST_KB << 10] {
            let w = width(len);
            assert!(w % 256 == 0 && w >= len.next_multiple_of(256) + 256 && w - len <= 511, "{len} in {w}");
            assert!(w.next_multiple_of(STEP) < ALIGN);
        }
    }

    #[test]
    fn small_copies_share_a_heap_on_512_bytes_and_a_place_used_again_is_cleared() {
        let slabs: &'static ReuseSlabs<u64> =
            Box::leak(Box::new(ReuseSlabs::stepped(Box::leak(Box::new(Counts::new())), || false, STEP, ALIGN, SPARE)));
        let take = |len: u64| slabs.allocate(PoolKind::Uploaded, width(len), HEAP, true, |_| true, |_| Some(crate::host::fresh_id()));
        let slots: Vec<_> = [1, 256, 300, 16 << 10].into_iter().map(|len| take(len).unwrap()).collect();
        assert!(slots.iter().all(|s| s.heap_id == slots[0].heap_id && s.offset % STEP == 0 && !s.needs_zero));
        assert!(slots.windows(2).all(|s| s[0].offset + s[0].bytes == s[1].offset));
        assert_eq!(slots.iter().map(|s| s.bytes).collect::<Vec<_>>(), [512, 512, 1024, 16896]);
        let read = |n: &AtomicU64| n.load(Relaxed);
        assert_eq!((read(&slabs.counts.slots), read(&slabs.counts.live), read(&slabs.counts.kept)), (4, 18944, HEAP));
        // Too long for it: not taken.
        assert!(take(ALIGN).is_none());
        drop(slots);
        assert_eq!((read(&slabs.counts.slots), read(&slabs.counts.live)), (0, 0));
        // The rest of the heap that no copy lay in goes first, then the freed places, cleared.
        let fill: Vec<_> = (0..35).map(|_| MOST_KB << 10).chain([50 << 10, 1 << 10]).map(|len| take(len).unwrap()).collect();
        assert!(fill.iter().all(|s| s.offset >= 18944 && !s.needs_zero));
        assert_eq!(fill.last().map(|s| s.offset + s.bytes), Some(HEAP));
        let again = take(1).unwrap();
        assert_eq!((again.heap_id, again.offset, again.needs_zero), (fill[0].heap_id, 0, true));
    }

    #[test]
    fn the_proof_line_says_what_is_saved() {
        assert_eq!(
            words(160, 1 << 20, 2 << 20, 3),
            "small copies (LARP_COPY_SLAB) 160 of 1.0 MB in 2.0 MB of shared heaps instead of 10.0 MB on 64 KiB: 8.0 MB saved, 3 \
             made on 64 KiB after all"
        );
        // Few copies in a new heap cost more than they save, and the line says so.
        assert!(words(1, 512, 2 << 20, 0).contains(": -1.9 MB saved"));
    }
}
