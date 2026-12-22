//! A captured draw's big read views at their own size in the replay (RECOMP-1, TRAIN 21 Dec 20:50).
//!
//! The replay gives every view one size, the largest captured one's ([`bytes`]). A capture's big read views
//! (larp-gpu `shaderprofile/drawinputs.rs`, up to 256 MiB, given as areas by `same_inputs::blobs`) at that
//! size would make every view of the draw that big. With `LARP_SAME_SHARED_MB` = n (0, the default: off,
//! one size as before), a view whose captured bytes pass n MiB has a size of its own (its bytes, to 64 KiB):
//! its buffer, its records on the card and in the console's descriptor. The others share the largest of
//! theirs. Views lie apart by the largest ([`super::area_step`]).
//!
//! Either way the replay's view is longer than the game's. The game's descriptor bounds a read: past the
//! view's end it gives 0. So a view the capture holds whole holds 0 past its end here ([`whole`], [`ended`]),
//! not made-up values (compute-5: 30332cf8 read past its 0x590-byte list in groups its draw does not have,
//! and its buffer counted as made up). A root view has no end to know: made up past its window.

use super::{MADE_BYTES, Place, Set, View, What, bytes, with_view_bytes};
use std::cell::RefCell;

thread_local! {
    /// The views of a size of their own on this thread, by where the program finds them.
    static OWN: RefCell<Vec<(Place, usize)>> = const { RefCell::new(Vec::new()) };
    /// The views the capture holds to their end, with their bytes ([`whole`]).
    static WHOLE: RefCell<Vec<(Place, usize)>> = const { RefCell::new(Vec::new()) };
}

/// The views of a captured draw's `sets` past `shared` bytes (0: none), each with its bytes to 64 KiB, and
/// the size the others share: `most` when none is past it, else the largest of theirs as `captured` gives it.
pub(super) fn split(sets: &[Set], most: usize, shared: usize) -> (usize, Vec<(Place, usize)>) {
    let mut own: Vec<(Place, usize)> = Vec::new();
    if shared == 0 {
        return (most, own);
    }
    let mut rest = 0usize;
    for s in sets.iter().filter(|s| !s.constant) {
        let What::Values(w) = &s.what else { continue };
        let n = s.byte + w.len() * 4;
        if n <= shared {
            rest = rest.max(n);
            continue;
        }
        let n = n.next_multiple_of(1 << 16);
        match own.iter_mut().find(|o| o.0 == s.place) {
            Some(o) => o.1 = o.1.max(n),
            None => own.push((s.place, n)),
        }
    }
    if own.is_empty() {
        return (most, own);
    }
    (if rest > MADE_BYTES { rest.next_multiple_of(1 << 16) } else { MADE_BYTES }, own)
}

/// `all` with each entry once, in the order they first come. A program's record lists a root parameter once
/// for every resource found by it, and a capture's views were taken once for each (374cff5e: 678 values for
/// 11 views; with a 182 MiB view past 4 GB before anything ran: 867e5203, e59d263e).
pub(super) fn once<T: PartialEq>(all: impl Iterator<Item = T>) -> Vec<T> {
    all.fold(Vec::new(), |mut out, x| {
        if !out.contains(&x) {
            out.push(x);
        }
        out
    })
}

/// This thread's views of a captured draw that `sets` holds to their end: `lens` has each view's place, address
/// and bytes in the draw (root views, of no known size, are left out). How many.
pub(super) fn whole(sets: &[Set], lens: &[(Place, u64, u64)]) -> usize {
    let mut all: Vec<(Place, usize)> = Vec::new();
    for s in sets.iter().filter(|s| !s.constant && s.byte == 0 && !matches!(s.place, Place::Root(_))) {
        let What::Values(w) = &s.what else { continue };
        let Some(len) = lens.iter().find(|l| l.0 == s.place).map(|l| l.2 as usize) else { continue };
        // (a view of no whole dwords: its last bytes are not in the values)
        // (another record of the same place with more bytes: its bytes are not cut)
        let longer = |o: &&Set| !o.constant && o.place == s.place && matches!(&o.what, What::Values(v) if o.byte + v.len() * 4 > len);
        if len % 4 == 0 && w.len() * 4 == len && !sets.iter().any(|o| longer(&o)) && !all.iter().any(|a| a.0 == s.place) {
            all.push((s.place, len));
        }
    }
    let n = all.len();
    WHOLE.set(all);
    n
}

/// 0 past the end of each view the capture holds whole, in what the views hold (`super::contents`).
pub(super) fn ended(views: &[View], all: &mut [Vec<u32>]) {
    WHOLE.with_borrow(|w| {
        for (v, held) in views.iter().zip(all).filter(|(v, _)| !v.shape.image()) {
            if let Some(&(_, len)) = w.iter().find(|w| w.0 == v.place)
                && let Some(past) = held.get_mut(len / 4..)
            {
                past.fill(0);
            }
        }
    });
}

/// This thread's views of a size of their own (none: every view of one size).
pub(super) fn set(own: Vec<(Place, usize)>) {
    OWN.set(own);
}

/// The bytes of the view at `place`: its own, or what every view has.
pub(super) fn of(place: Place) -> usize {
    OWN.with_borrow(|o| o.iter().find(|o| o.0 == place).map(|o| o.1)).map_or_else(bytes, |n| n.max(bytes()))
}

/// How long [`super::same_inputs`]'s probe holds a root view, bytes (`LARP_SAME_ROOT_MB`, 40). A root view
/// has no size: the capture keeps a window of it (4 MiB at most, larp-gpu `shaderprofile.rs` `RANGE_CAP`), and
/// the replay binds it by address, so a read past the replay's buffer is undefined and no seed shows it. The
/// title's mesh programs find a vertex at `base + index * stride` from a header at the view's start, base
/// masked with 0x1fffffc and stride with 0x3c: a 16-bit index reaches 36 MiB. A read past this is not seen.
pub(super) const ROOT_REACH_MB: u32 = 40;

/// This thread's root views of `views` made at least `reach` bytes long (what lies past the captured bytes is
/// made up from the seed, as any view's), the others as they are; the sizes before it, for [`set`].
pub(super) fn reaching(views: &[View], reach: usize) -> Vec<(Place, usize)> {
    let was = OWN.with_borrow(Clone::clone);
    let mut own = was.clone();
    for v in views.iter().filter(|v| matches!(v.place, Place::Root(_))) {
        let n = of(v.place).max(reach.next_multiple_of(1 << 16));
        match own.iter_mut().find(|o| o.0 == v.place) {
            Some(o) => o.1 = n,
            None => own.push((v.place, n)),
        }
    }
    set(own);
    was
}

/// The bytes of the largest view.
pub(super) fn largest() -> usize {
    OWN.with_borrow(|o| o.iter().map(|o| o.1).max()).unwrap_or(0).max(bytes())
}

/// The bytes a buffer view's records cover, at its size.
pub(super) fn records(v: &View) -> u32 {
    with_view_bytes(of(v.place), || v.shape.bytes())
}

/// What a table holds of view `k` at `at`, at its size.
pub(super) fn words(v: &View, k: usize, at: u64) -> Vec<u32> {
    with_view_bytes(of(v.place), || v.shape.words(k, at))
}

#[cfg(test)]
mod tests {
    use super::super::{Bindings, Shape, area_step, contents};
    use super::*;

    fn values(place: Place, dwords: usize) -> Set {
        Set { place, constant: false, byte: 0, times: 1, apart: 0, what: What::Values(vec![7; dwords]) }
    }

    #[test]
    fn a_view_past_the_shared_size_has_its_own_and_the_rest_share_theirs() {
        let sets = vec![
            values(Place::Table(0, 40), 0x28f_ff20 / 4),
            values(Place::Table(0, 8), 0x2_1000 / 4),
            Set { place: Place::Root(0), constant: true, byte: 0, times: 1, apart: 0, what: What::Values(vec![1; 1 << 22]) },
        ];
        assert_eq!(split(&sets, 0x290_0000, 0), (0x290_0000, Vec::new()), "off: one size, as captured gives it");
        let (most, own) = split(&sets, 0x290_0000, 4 << 20);
        assert_eq!(own, vec![(Place::Table(0, 40), 0x290_0000)]);
        assert_eq!(most, 0x3_0000, "the others' largest, to 64 KiB; root constants are no view");
        assert_eq!(split(&sets[1..], 0x3_0000, 4 << 20), (0x3_0000, Vec::new()), "none past it: as before");
        // must fail: an own size not to 64 KiB, or the big view counted among the rest
        assert_ne!(most, 0x290_0000);
    }

    #[test]
    fn a_root_parameter_listed_for_every_resource_is_taken_once() {
        let listed = [(0, 'a'), (1, 'b'), (0, 'a'), (0, 'c'), (1, 'b'), (0, 'a')];
        assert_eq!(once(listed.into_iter()), [(0, 'a'), (1, 'b'), (0, 'c')], "in the order they come");
        assert!(once(std::iter::empty::<u8>()).is_empty());
    }

    #[test]
    fn a_view_captured_whole_gives_0_past_its_end_and_one_cut_does_not() {
        with_view_bytes(0x1_0000, || {
            let places = [Place::Table(1, 16), Place::Table(1, 32), Place::Root(3)];
            let sets = vec![values(places[0], 0x590 / 4), values(places[1], 0x400 / 4), values(places[2], 0x400 / 4)];
            // (the second view has 0x800 bytes in the draw, half of them captured; the root view no known size)
            let lens = [(places[0], 0x1000, 0x590), (places[1], 0x9000, 0x800), (places[2], 0x2_0000, 4 << 20)];
            let b = Bindings { views: places.map(|place| View { place, shape: Shape::Raw, written: false }).to_vec(), tables: vec![1] };
            // must fail before: the first view's bytes past its end move with the seed
            assert_ne!(contents(&b, 1, &sets)[0], contents(&b, 2, &sets)[0]);
            assert_eq!(whole(&sets, &lens), 1);
            let (one, two) = (contents(&b, 1, &sets), contents(&b, 2, &sets));
            assert_eq!(one[0], two[0], "real to its end and past it");
            assert!(one[0][..0x590 / 4].iter().all(|&x| x == 7) && one[0][0x590 / 4..].iter().all(|&x| x == 0));
            assert_ne!(one[1], two[1], "cut: made up past the captured bytes");
            assert_ne!(one[2], two[2], "a root view: no end known");
            let twice = [sets, vec![values(places[0], 0x800 / 4)]].concat();
            assert_eq!(whole(&twice, &lens), 0, "a second record of the place holds more: not cut");
            let sets = twice;
            assert_eq!(whole(&[], &[]), 0);
            assert_ne!(contents(&b, 1, &sets)[0], contents(&b, 2, &sets)[0], "no capture: as before");
        });
    }

    #[test]
    fn a_root_view_held_past_its_window_is_made_up_there_and_nowhere_else() {
        with_view_bytes(0x1_0000, || {
            set(vec![(Place::Table(0, 40), 0x2_0000)]);
            let places = [Place::Root(3), Place::Table(0, 40), Place::Table(0, 8)];
            // (the whole 64 KiB of the root view's window captured)
            let sets = vec![values(Place::Root(3), 0x1_0000 / 4)];
            let b = Bindings { views: places.map(|place| View { place, shape: Shape::Raw, written: false }).to_vec(), tables: vec![0] };
            // must fail without the reach: the window fills the replay's view, and no seed moves it
            assert_eq!(contents(&b, 1, &sets)[0], contents(&b, 2, &sets)[0], "a read past it would go unseen");
            let was = reaching(&b.views, 0x3_0000);
            assert_eq!((of(places[0]), of(places[1]), of(places[2])), (0x3_0000, 0x2_0000, 0x1_0000));
            let (one, two) = (contents(&b, 1, &sets), contents(&b, 2, &sets));
            assert_eq!(one[0].len(), 0x3_0000 / 4);
            assert_eq!(one[0][..0x1_0000 / 4], two[0][..0x1_0000 / 4], "the captured window stays");
            assert_ne!(one[0][0x1_0000 / 4..], two[0][0x1_0000 / 4..], "past it: the seed's");
            set(was);
            assert_eq!((of(places[0]), of(places[1])), (0x1_0000, 0x2_0000), "as before the probe");
            set(Vec::new());
        });
    }

    #[test]
    fn a_view_of_its_own_size_has_its_records_and_the_views_lie_apart_by_it() {
        with_view_bytes(0x3_0000, || {
            set(vec![(Place::Table(0, 40), 0x290_0000)]);
            let big = View { place: Place::Table(0, 40), shape: Shape::Raw, written: false };
            let small = View { place: Place::Table(0, 8), shape: Shape::Raw, written: false };
            assert_eq!((of(big.place), of(small.place)), (0x290_0000, 0x3_0000));
            assert_eq!((records(&big), records(&small)), (0x290_0000, 0x3_0000));
            assert_eq!(words(&big, 1, 0x1000_0000)[2], 0x290_0000, "the console's descriptor: its records");
            assert_eq!(largest(), 0x290_0000);
            assert_eq!(area_step(), 0x400_0000, "the next power of two of the largest");
            assert_eq!(bytes(), 0x3_0000, "every other view as before");
            set(Vec::new());
            assert_eq!((records(&big), area_step()), (0x3_0000, 0x4_0000), "none of its own: one size");
        });
    }
}
