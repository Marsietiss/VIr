//! VRAM3, `LARP_RAM_TEX_HEAP_COMPACT` (off unless set; live: the control port's `tex_heap_compact`):
//! the streamed textures' heaps are emptied whole, one after the other, within a time a frame.
//!
//! What the looks of the compaction above this module ([`super::compact`]) leave: in r132 they moved
//! 13,566 textures (899 MB) and 64 to 256 MB still stood in more heaps than the textures need. They
//! take the heaps at most half full, whichever they are; the free space of that run lay for the most
//! part in heaps 50 to 90 % full. They begin to move before they know that a heap can be emptied (one
//! texture that cannot be moved keeps all of it), they end at the fourth texture no fuller heap has
//! room for (928 in that run) and then rest for five seconds, and they start only at two heaps' worth
//! of free space and a tenth of the heaps.
//!
//! So here a heap is the unit. A pool that could do with fewer heaps ([`spare_heaps`]) has its
//! emptiest ones looked at; one is emptied only if all that lies in it can be moved now
//! ([`victims`]), its largest texture first: the first that finds no room ends it, before the many
//! small ones were copied for nothing, and the heap is left alone for a while ([`REFUSED_REST_MS`]).
//! What is moved and how is the compaction's ([`super::move_group`], asked again by
//! [`super::Group::stands`] just before), and so is what an emptied heap does: it goes back to the
//! card, but for one a pool keeps for its next textures (`LARP_RAM_TEX_HEAP_IDLE` lets that one go).
//!
//! The time (`crate::compact::drain_time`) is a frame's: every piece of the work, the walk over the
//! handles included, looks at the clock when it is done, and the next submission with time left goes
//! on from there. With the switch on the compaction's own looks are not made.

use super::*;
use crate::texheap::Held;

/// Heaps looked at beyond those a pool could do without: some hold what cannot be moved now.
const MORE: usize = 4;
/// How full, in thousandths, the heaps a pool is left with may be: past this the holes are too small.
const FULL_MILLI: u64 = 970;
/// The most bytes moved at one step: the card's copies of a frame.
const STEP_BYTES: u64 = 16 << 20;
/// A heap with a texture no other heap had room for is not tried again for this long.
const REFUSED_REST_MS: u64 = 20_000;
/// Between two walks over the handles: after one that moved textures (those left are still held by the
/// submissions that show them, so their heap is not empty yet), and after one that moved none.
const MOVED_REST_MS: u64 = 250;
const NONE_REST_MS: u64 = 2_000;
/// Between two looks at the pools while they have no heap too many.
const FEW_REST_MS: u64 = 100;
/// How long what a walk found is moved from.
const DRAIN_MS: u64 = 4_000;

/// Since the start: textures moved and their bytes, kept ones dropped, heaps emptied of all that was
/// found in them, heaps given up for want of room; and of the last walk: the heaps passed over
/// because something in them could not be moved, and the bytes of that.
static DRAINED: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const TEXTURES: usize = 0;
const BYTES: usize = 1;
const DROPPED: usize = 2;
const EMPTIED: usize = 3;
const REFUSED: usize = 4;
const BLOCKED: usize = 5;
const BLOCKED_BYTES: usize = 6;

/// When the next look may be, on [`compact_clock`].
static RESUME_MS: AtomicU64 = AtomicU64::new(0);

/// How many heaps of `block` bytes a pool of `heaps` heaps could do without, with `taken` bytes in
/// them.
fn spare_heaps(heaps: u64, taken: u64, block: u64) -> u64 {
    heaps.saturating_sub((taken * 1000).div_ceil((block * FULL_MILLI).max(1)).max(u64::from(taken > 0)))
}

/// The heaps of `held` by pool, the emptiest first, with how many of them are [`spare_heaps`].
fn by_pool(held: &[Held], block: u64) -> Vec<(Vec<Held>, u64)> {
    let mut pools: BTreeMap<u32, Vec<Held>> = BTreeMap::new();
    for &h in held {
        pools.entry(h.pool).or_default().push(h);
    }
    pools
        .into_values()
        .map(|mut heaps| {
            heaps.sort_unstable_by_key(|h| (h.taken, h.heap));
            let spare = spare_heaps(heaps.len() as u64, heaps.iter().map(|h| h.taken).sum(), block);
            (heaps, spare)
        })
        .collect()
}

/// The heaps worth looking at: of each pool with a heap too many the emptiest, those in `rests` left
/// out.
fn candidates(held: &[Held], block: u64, rests: impl Fn(u64) -> bool) -> Vec<u64> {
    by_pool(held, block)
        .into_iter()
        .filter(|(_, spare)| *spare > 0)
        .flat_map(|(heaps, spare)| {
            heaps.into_iter().map(|h| h.heap).filter(|&h| !rests(h)).take(spare as usize + MORE).collect::<Vec<_>>()
        })
        .collect()
}

/// Which heaps of `found` (what can be moved out of each, in bytes) are emptied: of each pool the
/// emptiest of which all can be moved, as many as it has too many. And the heaps passed over with the
/// bytes in them that cannot be moved.
fn victims(held: &[Held], block: u64, found: &HashMap<u64, u64>) -> (Vec<u64>, u64, u64) {
    let (mut picked, mut blocked, mut blocked_bytes) = (Vec::new(), 0, 0);
    for (heaps, spare) in by_pool(held, block) {
        let mut left = spare;
        for h in heaps {
            let Some(&movable) = found.get(&h.heap).filter(|_| left > 0) else { continue };
            if movable >= h.taken {
                picked.push(h.heap);
                left -= 1;
            } else {
                blocked += 1;
                blocked_bytes += h.taken - movable;
            }
        }
    }
    (picked, blocked, blocked_bytes)
}

/// The emptying under way.
pub(super) struct Drain {
    /// The heaps looked at, by their places.
    heaps: HashMap<u64, usize>,
    /// What can be moved out of each, as far as found.
    found: HashMap<u64, u64>,
    at: At,
    moved: usize,
    /// When its moves end, on [`compact_clock`].
    until: u64,
}

enum At {
    /// The kept textures of the heaps are counted, from this one on.
    Kept(u64),
    /// The handles are looked through, from this slot on.
    Handles(usize, Found),
    /// What was found is moved, heap by heap.
    Moves(std::vec::IntoIter<Victim>, Option<Victim>),
}

/// A heap that is emptied.
struct Victim {
    heap: u64,
    /// Its kept textures are still to be dropped, from this one on.
    kept: Option<u64>,
    /// Its shown ones, the largest first.
    groups: std::vec::IntoIter<Group>,
}

/// What a step ended with.
#[derive(Debug, PartialEq)]
pub(super) enum Step {
    /// No pool has a heap too many (or none that may be tried).
    Few,
    /// The time is used, or the step's bytes: more to do.
    Left,
    /// All that was found was gone through: the textures moved.
    Through(usize),
}

/// What the steps ask of the pools and the host, so that tests need neither.
pub(super) struct Pools<'a> {
    /// The heaps that hold something ([`crate::texheap::held`]), and their size.
    pub(super) held: &'a dyn Fn() -> Option<(Vec<Held>, u64)>,
    /// Moves one texture ([`move_group`]).
    pub(super) shift: &'a mut dyn FnMut(&mut Mips, &Group) -> Moved,
    /// The bytes of a texture on the card; `None`: it is none that can be moved.
    pub(super) bytes: &'a dyn Fn(&Hosted) -> Option<u64>,
    /// On [`compact_clock`].
    pub(super) now: &'a dyn Fn() -> u64,
}

/// A step of the emptying, until `over` says the time is used; a piece of the work at least is done.
pub(super) fn step(m: &mut Mips, pools: Pools<'_>, mut over: impl FnMut() -> bool) -> Step {
    let Pools { held, shift, bytes, now } = pools;
    m.drain_rests.retain(|_, until| *until > now());
    let mut job = match m.draining.take() {
        Some(job) => job,
        None => {
            let Some((held, block)) = held() else { return Step::Few };
            let heaps = candidates(&held, block, |h| m.drain_rests.contains_key(&h));
            if heaps.is_empty() {
                return Step::Few;
            }
            Drain { heaps: ranks(&heaps), found: HashMap::new(), at: At::Kept(0), moved: 0, until: 0 }
        }
    };
    let mut bytes_moved = 0;
    loop {
        job.at = match job.at {
            At::Kept(from) => {
                let (mut looked, mut last) = (0, from);
                for (&since, name) in m.store.kept.range(from..).take(KEPT_AT_ONCE) {
                    (looked, last) = (looked + 1, since);
                    let Some(s) = m.store.by_name.get(name) else { continue };
                    let heap = s.hosted.heap();
                    if job.heaps.contains_key(&heap) {
                        *job.found.entry(heap).or_default() += s.hosted.bytes().unwrap_or(s.bytes);
                    }
                }
                if looked == KEPT_AT_ONCE { At::Kept(last + 1) } else { At::Handles(0, Found::default()) }
            }
            At::Handles(from, mut found) => {
                let to = (from + SLOTS_AT_ONCE).min(m.slots.len());
                found.look(&m.slots, from.min(to)..to, &job.heaps);
                if to < m.slots.len() {
                    At::Handles(to, found)
                } else {
                    let mut groups: HashMap<usize, Vec<(u64, Group)>> = HashMap::new();
                    for g in found.order(&m.store) {
                        let Some(size) = g.hosted.upgrade().and_then(|h| bytes(&h)) else { continue };
                        groups.entry(g.rank).or_default().push((size, g));
                    }
                    for (&heap, rank) in &job.heaps {
                        let shown: u64 = groups.get(rank).map_or(0, |g| g.iter().map(|(size, _)| size).sum());
                        *job.found.entry(heap).or_default() += shown;
                    }
                    let (picked, blocked, blocked_bytes) =
                        held().map_or_else(Default::default, |(held, block)| victims(&held, block, &job.found));
                    DRAINED[BLOCKED].store(blocked, Relaxed);
                    DRAINED[BLOCKED_BYTES].store(blocked_bytes, Relaxed);
                    let picked: Vec<Victim> = picked
                        .into_iter()
                        .map(|heap| {
                            let mut groups = groups.remove(&job.heaps[&heap]).unwrap_or_default();
                            groups.sort_by_key(|(size, _)| std::cmp::Reverse(*size));
                            let groups: Vec<Group> = groups.into_iter().map(|(_, g)| g).collect();
                            Victim { heap, kept: Some(0), groups: groups.into_iter() }
                        })
                        .collect();
                    job.until = now() + DRAIN_MS;
                    At::Moves(picked.into_iter(), None)
                }
            }
            At::Moves(mut next, victim) => {
                let Some(mut v) = victim.or_else(|| next.next()) else { return Step::Through(job.moved) };
                let mut done = false;
                if let Some(g) = v.groups.next() {
                    if g.stands(m) {
                        match shift(m, &g) {
                            // (What was movable at the walk: it goes by itself, or the next walk sees it.)
                            Moved::Skipped => {}
                            Moved::Refused => {
                                m.drain_rests.insert(v.heap, now() + REFUSED_REST_MS);
                                DRAINED[REFUSED].fetch_add(1, Relaxed);
                                done = true;
                            }
                            Moved::To(size) => {
                                bytes_moved += size;
                                job.moved += 1;
                                DRAINED[TEXTURES].fetch_add(1, Relaxed);
                                DRAINED[BYTES].fetch_add(size, Relaxed);
                            }
                        }
                    }
                } else if let Some(from) = v.kept {
                    // Last, once the shown ones found room: nothing shows these, but a handle may want
                    // one again, and then it is read again.
                    let (dropped, next) =
                        m.store.drop_where_from(crate::frame::current(), from, KEPT_AT_ONCE, |s| s.hosted.heap() == v.heap);
                    DRAINED[DROPPED].fetch_add(dropped, Relaxed);
                    v.kept = next;
                } else {
                    DRAINED[EMPTIED].fetch_add(1, Relaxed);
                    crate::texheap::moved_out_of(v.heap);
                    done = true;
                }
                if now() >= job.until {
                    return Step::Through(job.moved);
                }
                At::Moves(next, (!done).then_some(v))
            }
        };
        if bytes_moved >= STEP_BYTES || over() {
            m.draining = Some(job);
            return Step::Left;
        }
    }
}

/// When the next look may be after a step at `now` (ms); `None`: at the next submission.
fn resume(now: u64, ended: &Step) -> Option<u64> {
    match ended {
        Step::Left => None,
        Step::Few => Some(now + FEW_REST_MS),
        Step::Through(0) => Some(now + NONE_REST_MS),
        Step::Through(_) => Some(now + MOVED_REST_MS),
    }
}

/// With the switch on, at a submission: a step, if one is due and the frame has time for it.
pub(super) fn submission() {
    if compact_clock() < RESUME_MS.load(Relaxed) {
        return;
    }
    let Some(within) = crate::compact::drain_time() else { return };
    let Some(host) = crate::host::host() else { return };
    let _zone = larp_tracy::zone!("mips: texture heaps emptied");
    with_mips(|m| {
        // (From here: another thread may have had the handles' lock.)
        let started = std::time::Instant::now();
        #[cfg(test)]
        let before = DRAINED[TEXTURES].load(Relaxed);
        let pools = Pools {
            held: &|| crate::texheap::held().map(|held| (held, crate::texheap::block())),
            shift: &mut |m, g| move_group(m, host, g),
            bytes: &|h| single_plane_subresources(h.desc()).and_then(|_| h.bytes()),
            now: &compact_clock,
        };
        let ended = step(m, pools, || started.elapsed() >= within);
        #[cfg(test)]
        if DRAINED[TEXTURES].load(Relaxed) > before {
            crate::host::compaction_tests::between_places();
        }
        let took = started.elapsed();
        crate::compact::drain_spent(took, ended != Step::Few);
        if ended != Step::Few {
            crate::hitchline::waited(crate::hitchline::Wait::Compact, took.as_micros() as u64);
        }
        if let Some(at) = resume(compact_clock(), &ended) {
            RESUME_MS.store(at, Relaxed);
        }
    });
}

/// The switch was set live to off: what was found is let go.
pub(crate) fn drain_off() {
    with_mips(|m| {
        m.draining = None;
        m.drain_rests.clear();
    });
    RESUME_MS.store(0, Relaxed);
}

/// For the switch's line ([`crate::compact::drain_text`]): the figures above, in their order.
pub(crate) fn drained() -> [u64; 7] {
    DRAINED.each_ref().map(|c| c.load(Relaxed))
}

/// With no device: a texture is moved by making its handles show one of another heap.
#[cfg(test)]
mod tests {
    use super::super::compact_step_tests::{shape, show, texture};
    use super::*;
    use std::cell::{Cell, RefCell};

    const MB: u64 = 1 << 20;
    const BLOCK: u64 = 64 * MB;

    /// One at a time: the figures are the process's.
    fn one() -> std::sync::MutexGuard<'static, ()> {
        static ONE: Mutex<()> = Mutex::new(());
        ONE.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn held(heaps: &[(u64, u32, u64)]) -> Vec<Held> {
        heaps.iter().map(|&(heap, pool, mb)| Held { heap, pool, taken: mb * MB }).collect()
    }

    /// Must fail: one heap too many counted where the others could hold all only without a hole.
    #[test]
    fn a_pool_has_a_heap_too_many_once_the_others_could_hold_all() {
        assert_eq!(spare_heaps(0, 0, BLOCK), 0);
        assert_eq!(spare_heaps(1, 1, BLOCK), 0);
        assert_eq!(spare_heaps(2, BLOCK, BLOCK), 0, "a heap filled to the last byte is no plan");
        assert_eq!(spare_heaps(2, 62 * MB, BLOCK), 1);
        // r132: 20 heaps of 64 MB with 1,120 MB in them, and 16 of 20 that would do.
        assert_eq!(spare_heaps(20, 1120 * MB, BLOCK), 1);
        assert_eq!(spare_heaps(20, 977 * MB, BLOCK), 4);
    }

    /// Each pool for itself, the emptiest first, as many as it has too many and only such as can be
    /// emptied. Must fail: a heap begun that holds a texture which cannot be moved, and one pool's free
    /// space counted for another's textures.
    #[test]
    fn the_emptiest_heaps_that_can_be_emptied_are_picked() {
        let heaps = held(&[(1, 0, 60), (2, 0, 30), (3, 0, 10), (4, 0, 50), (5, 2, 40), (6, 2, 41)]);
        // Pool 0 holds 150 MB in 4 heaps: 3 would do. Pool 2 holds 81 MB in 2: none too many.
        assert_eq!(candidates(&heaps, BLOCK, |_| false), [3, 2, 4, 1]);
        assert_eq!(candidates(&heaps, BLOCK, |h| h == 3), [2, 4, 1]);
        let found = |mb: &[(u64, u64)]| mb.iter().map(|&(h, mb)| (h, mb * MB)).collect::<HashMap<_, _>>();
        let all = [(1, 60), (2, 30), (3, 10), (4, 50)];
        assert_eq!(victims(&heaps, BLOCK, &found(&all)), (vec![3], 0, 0));
        assert_eq!(victims(&heaps, BLOCK, &found(&[(1, 60), (2, 30), (3, 4), (4, 50)])), (vec![2], 1, 6 * MB));
        assert_eq!(victims(&heaps, BLOCK, &found(&[(2, 30)])).0, [2], "one not looked at is none");
        assert_eq!(victims(&heaps, BLOCK, &HashMap::new()), (vec![], 0, 0));
        // One heap fewer by the time the walk is over: nothing to do.
        assert_eq!(victims(&heaps[..3], BLOCK, &found(&[(1, 60), (2, 30), (3, 10)])).0, [3]);
        assert!(victims(&heaps[..2], BLOCK, &found(&all)).0.is_empty());
        assert!(candidates(&heaps[4..], BLOCK, |_| false).is_empty());
    }

    /// Heaps of textures of 1 MB shown by a handle each (some by two, some in the store), and what a
    /// step finds of them.
    struct World {
        m: Mips,
        block: u64,
        /// A heap nothing moves into.
        full: RefCell<HashSet<u64>>,
        now: Cell<u64>,
        /// (The moved, by the heaps they left.)
        moved: RefCell<Vec<u64>>,
    }

    impl World {
        /// `heaps`: each one's number and textures.
        fn new(heaps: &[(u64, u32)]) -> Self {
            let shape = shape();
            let mut m = Mips::default();
            let mut path = 0;
            for &(heap, textures) in heaps {
                for i in 0..textures {
                    let t = texture(heap);
                    path += 1;
                    let name = (i % 3 == 0).then_some(path);
                    show(&mut m, &shape, &t, name);
                    if i % 6 == 0 {
                        show(&mut m, &shape, &t, name);
                    }
                }
            }
            World { m, block: 16 * MB, full: Default::default(), now: Cell::new(1), moved: Default::default() }
        }

        /// The heaps as the textures shown and kept now fill them.
        fn held(m: &Mips) -> Vec<Held> {
            let mut textures = HashMap::new();
            for (_, _, t) in m.slots.iter().filter_map(|s| s.record.as_ref()?.shown.as_ref()) {
                textures.insert(Arc::as_ptr(t), t.heap());
            }
            for s in m.store.by_name.values() {
                textures.insert(Arc::as_ptr(&s.hosted), s.hosted.heap());
            }
            let mut heaps = BTreeMap::new();
            textures.values().for_each(|&h| *heaps.entry(h).or_insert(0) += MB);
            heaps.into_iter().map(|(heap, taken)| Held { heap, pool: 0, taken }).collect()
        }

        /// One step that may take `pieces` of the work. A moved texture goes to the fullest other heap
        /// with room, if that holds as much as its own (`crate::texheap::relocate`).
        fn step(&mut self, pieces: usize) -> Step {
            let (block, full, now, moved) = (self.block, &self.full, &self.now, &self.moved);
            // (The heaps as before the step, then as each move leaves them: what the shim counts.)
            let heaps = RefCell::new(Self::held(&self.m));
            let mut left = pieces;
            step(
                &mut self.m,
                Pools {
                    held: &|| Some((heaps.borrow().iter().copied().filter(|h| h.taken > 0).collect(), block)),
                    shift: &mut |m, g| {
                        let from = g.hosted.upgrade().expect("it stands").heap();
                        let mut heaps = heaps.borrow_mut();
                        let here = heaps.iter().find(|h| h.heap == from).expect("there").taken;
                        let Some(into) = heaps
                            .iter_mut()
                            .filter(|h| h.heap != from && h.taken + MB <= block && !full.borrow().contains(&h.heap))
                            .max_by_key(|h| h.taken)
                            .filter(|h| h.taken >= here)
                        else {
                            return Moved::Refused;
                        };
                        into.taken += MB;
                        let new = texture(into.heap);
                        heaps.iter_mut().find(|h| h.heap == from).expect("there").taken -= MB;
                        for &h in &g.handles {
                            record_in(&mut m.slots, h).unwrap().shown.as_mut().unwrap().2 = new.clone();
                        }
                        if let Some(s) = g.name.and_then(|n| m.store.by_name.get_mut(&n)) {
                            s.hosted = new;
                        }
                        moved.borrow_mut().push(from);
                        Moved::To(MB)
                    },
                    bytes: &|_| Some(MB),
                    now: &|| now.get(),
                },
                || {
                    left -= 1;
                    left == 0
                },
            )
        }

        fn heaps(&self) -> Vec<(u64, u64)> {
            Self::held(&self.m).into_iter().map(|h| (h.heap, h.taken / MB)).collect()
        }

        /// Steps until one ends; what it ended with.
        fn through(&mut self, pieces: usize) -> Step {
            for _ in 0..1_000 {
                let ended = self.step(pieces);
                if ended != Step::Left {
                    return ended;
                }
            }
            panic!("it ends");
        }
    }

    /// However little time each step has, a pool ends with the heaps its textures need, though every
    /// heap was over half full. Must fail: the rule of the half-full heaps, which finds none here.
    #[test]
    fn heaps_more_than_half_full_are_emptied_in_steps_of_any_length() {
        let _one = one();
        for pieces in [1, 3, usize::MAX] {
            // 50 MB in five heaps of 16: four hold it.
            let mut w = World::new(&[(1, 9), (2, 9), (3, 10), (4, 11), (5, 11)]);
            assert_eq!(w.through(pieces), Step::Through(9), "{pieces} pieces a step");
            assert_eq!(w.heaps().iter().map(|h| h.1).sum::<u64>(), 50, "nothing is lost");
            assert_eq!(w.heaps().len(), 4);
            assert!(w.moved.borrow().iter().all(|&from| from == 1), "one heap's alone");
            assert!(w.m.draining.is_none());
            assert_eq!(w.step(usize::MAX), Step::Few, "and then there is none too many");
        }
    }

    /// A heap with a texture that cannot be moved is not begun: the next one is emptied. Must fail: the
    /// moves that went out of it for nothing.
    #[test]
    fn a_heap_that_cannot_be_emptied_is_passed_over() {
        let _one = one();
        let mut w = World::new(&[(1, 4), (2, 6), (3, 14)]);
        // (A texture whose first copy has not gone yet.)
        let t = Hosted::in_heap_for_test([0; 14], 1);
        show(&mut w.m, &shape(), &t, None);
        assert_eq!(w.through(2), Step::Through(6));
        assert!(w.moved.borrow().iter().all(|&from| from == 2));
        assert_eq!(drained()[BLOCKED], 1);
        assert_eq!(drained()[BLOCKED_BYTES], MB);
        // Nothing can be moved at all: a walk, and a rest after it.
        let mut w = World::new(&[]);
        for heap in [1, 2, 3] {
            show(&mut w.m, &shape(), &Hosted::in_heap_for_test([0; 14], heap), None);
        }
        let none = w.through(2);
        assert_eq!((&none, resume(1_000, &none)), (&Step::Through(0), Some(1_000 + NONE_REST_MS)));
    }

    /// No other heap has room: the heap is given up at the first texture, left alone for a while, and
    /// the next one is tried meanwhile. Must fail: the same heap tried at every walk.
    #[test]
    fn a_heap_whose_textures_find_no_room_rests() {
        let _one = one();
        let mut w = World::new(&[(1, 5), (2, 5), (3, 15), (4, 15)]);
        *w.full.borrow_mut() = HashSet::from([2, 3, 4]);
        let refused = drained()[REFUSED];
        assert_eq!(w.through(usize::MAX), Step::Through(0));
        assert!(w.m.drain_rests.contains_key(&1) && drained()[REFUSED] > refused);
        *w.full.borrow_mut() = HashSet::from([3, 4]);
        assert_eq!(w.through(usize::MAX), Step::Through(5), "the other, into the first");
        assert!(w.heaps().contains(&(1, 10)));
        w.full.borrow_mut().clear();
        w.now.set(2 + REFUSED_REST_MS);
        assert_eq!(w.step(usize::MAX), Step::Few);
        assert!(w.m.drain_rests.is_empty(), "its rest is over");
    }

    /// The kept textures of a heap go once its shown ones have moved, and no others; and the rests
    /// between two walks.
    #[test]
    fn the_kept_textures_of_an_emptied_heap_are_dropped_last() {
        let _one = one();
        let mut w = World::new(&[(1, 2), (2, 8), (3, 8)]);
        for i in 0..12u32 {
            let name = Name { path: 5_000 + i, index: 0, first: 0 };
            let heap = [1, 2, 3, 3][i as usize % 4];
            let since = u64::from(i) + 1;
            w.m.store.by_name.insert(
                name,
                Stored { hosted: texture(heap), key: [0; 14], users: 0, since, bytes: MB, kept_ms: 0, hashes: None },
            );
            w.m.store.kept.insert(since, name);
            w.m.store.kept_bytes += MB;
        }
        assert_eq!(w.heaps(), [(1, 5), (2, 11), (3, 14)]);
        // 30 MB: two heaps would be 94 % full.
        let before = w.m.store.kept.len();
        assert_eq!(w.through(1), Step::Through(2));
        assert_eq!(before - w.m.store.kept.len(), 3);
        assert!(!w.heaps().iter().any(|h| h.0 == 1) && w.m.store.kept.len() == 9);
        assert_eq!(
            [Step::Left, Step::Few, Step::Through(2)].map(|s| resume(10, &s)),
            [None, Some(10 + FEW_REST_MS), Some(10 + MOVED_REST_MS)]
        );
    }

    /// What was found and changed since is not moved; what takes too long is found anew.
    #[test]
    fn a_texture_changed_since_the_walk_is_not_moved() {
        let _one = one();
        let mut w = World::new(&[(1, 4), (2, 8), (3, 8)]);
        while !matches!(&w.m.draining, Some(Drain { at: At::Moves(..), .. })) {
            assert_eq!(w.step(1), Step::Left);
        }
        assert!(w.moved.borrow().is_empty());
        // One of its handles shows another texture by now.
        let mut records = w.m.slots.iter_mut().filter_map(|s| s.record.as_mut());
        let changed = records.find(|r| r.shown_name.is_none() && r.shown.as_ref().unwrap().2.heap() == 1);
        changed.expect("one in no store").shown.as_mut().unwrap().2 = texture(2);
        assert_eq!(w.through(1), Step::Through(3));
        // Past its time the list is let go.
        let mut w = World::new(&[(1, 4), (2, 8), (3, 8)]);
        while w.moved.borrow().is_empty() {
            assert_eq!(w.step(1), Step::Left);
        }
        w.now.set(1 + DRAIN_MS);
        assert_eq!(w.step(1), Step::Through(2));
        assert!(w.m.draining.is_none());
    }
}
