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
//!
//! So a step is as long as its time and one piece, and every piece has to be short: it is the thread
//! that submits, with the handles' lock held. In r144 (int100) steps of a time of 0.2 ms took up to 10.2,
//! and two of the pieces had no bound. A new place for a texture is a call of the allocator's and of the
//! device's: both wait while a streaming thread makes a heap (up to 49 ms there) or creates something
//! large. And the end of a walk sorted, sized and freed all it had found at once. The first is made by a
//! thread beside ([`Ask`]), some places at a time, while submissions go by; what a step does then is to
//! ask again whether the texture stands as it was found, and to have its handles show the new place. A
//! place whose texture changed meanwhile is let go unused. The second is done some textures at a time, and
//! what needs no handle (the choice of the heaps, the sorting, the freeing) by that thread too.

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
/// Textures found that one piece of the work sizes.
const SIZED_AT_ONCE: usize = 64;
/// Places asked for at once (or [`STEP_BYTES`] of them), and the textures one piece asks after for them.
const PLACES_AT_ONCE: usize = 16;
const ASKED_AFTER_AT_ONCE: usize = 64;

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

/// Of the thread beside: the places it made, and the longest it took for one, in microseconds; and those
/// that were let go unused, their texture having changed meanwhile.
static BESIDE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const PLACES: usize = 0;
const LONGEST_US: usize = 1;
const UNUSED: usize = 2;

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
    /// What was found is sized.
    Sizes(Sizes),
    /// The heaps to empty are being picked ([`Ask::Pick`]).
    Pick,
    /// What was found is moved, heap by heap.
    Moves(std::vec::IntoIter<Victim>, Option<Victim>),
}

/// What a walk found, while it is sized.
pub(super) struct Sizes {
    left: std::iter::Flatten<std::array::IntoIter<HashMap<usize, Group>, 32>>,
    blocked: HashSet<usize>,
    /// What can be moved, by its heap's place.
    groups: HashMap<usize, Vec<(u64, Group)>>,
}

/// What the thread beside the submitting one is asked for: all that needs neither the handles nor their
/// lock.
pub(super) enum Ask {
    /// Which of the heaps looked at (by their places) are emptied, by what was found in each. The rest of
    /// what was found is let go there.
    Pick { heaps: HashMap<u64, usize>, found: HashMap<u64, u64>, sizes: Sizes },
    /// A place in a fuller heap for each of these, in their order, up to the first there is no room for;
    /// and what their heap holds beside those that have a place already.
    Places(Vec<Arc<Hosted>>, u64),
    /// What is not needed any more is let go there. No answer.
    Gone(Gone),
}

/// See [`Ask::Gone`].
#[expect(dead_code, reason = "held only to be dropped by the thread beside")]
pub(super) enum Gone {
    Place(Arc<Hosted>),
    Moves(std::vec::IntoIter<Victim>, Option<Victim>),
}

/// Its answer to the last [`Ask`].
pub(super) enum Answer {
    Picked(Vec<Victim>),
    /// `None`: a texture that is not moved at all. Fewer than were asked for: the next had no room.
    Places(Vec<Option<(Arc<Hosted>, u64)>>),
}

/// A heap that is emptied.
pub(super) struct Victim {
    heap: u64,
    /// Its kept textures are still to be dropped, from this one on.
    kept: Option<u64>,
    /// What it holds beside those that have a place elsewhere.
    holds: u64,
    /// Its shown ones, the largest first, with their bytes.
    groups: std::vec::IntoIter<(u64, Group)>,
    /// Those a place was asked for, and then those that have one.
    asked: Vec<Group>,
    placed: std::vec::IntoIter<(Group, Option<(Arc<Hosted>, u64)>)>,
    /// The next one after them had no room.
    refused: bool,
}

/// What [`Ask`] asks for, done on the calling thread: `held` as [`Pools::held`], `place` as
/// [`super::place_for`].
fn work(ask: Ask, held: &dyn Fn() -> Option<(Vec<Held>, u64)>, place: &mut dyn FnMut(&Hosted, u64) -> Place) -> Option<Answer> {
    match ask {
        Ask::Pick { heaps, mut found, sizes: Sizes { mut groups, .. } } => {
            // (One with nothing in it that can be moved was looked at as well.)
            heaps.keys().for_each(|&heap| _ = found.entry(heap).or_default());
            let (picked, blocked, blocked_bytes) =
                held().map_or_else(Default::default, |(held, block)| victims(&held, block, &found));
            DRAINED[BLOCKED].store(blocked, Relaxed);
            DRAINED[BLOCKED_BYTES].store(blocked_bytes, Relaxed);
            let picked = picked.into_iter().map(|heap| {
                let mut groups = groups.remove(&heaps[&heap]).unwrap_or_default();
                groups.sort_by_key(|(size, _)| std::cmp::Reverse(*size));
                Victim {
                    heap,
                    kept: Some(0),
                    holds: found[&heap],
                    groups: groups.into_iter(),
                    asked: Vec::new(),
                    placed: Vec::new().into_iter(),
                    refused: false,
                }
            });
            Some(Answer::Picked(picked.collect()))
        }
        Ask::Places(textures, mut holds) => {
            let mut places = Vec::with_capacity(textures.len());
            for t in &textures {
                let from = std::time::Instant::now();
                let place = place(t, holds);
                BESIDE[LONGEST_US].fetch_max(from.elapsed().as_micros() as u64, Relaxed);
                places.push(match place {
                    Place::Skipped => None,
                    Place::At(new, size) => {
                        BESIDE[PLACES].fetch_add(1, Relaxed);
                        holds = holds.saturating_sub(size);
                        Some((new, size))
                    }
                    Place::Refused => break,
                });
            }
            Some(Answer::Places(places))
        }
        Ask::Gone(gone) => {
            drop(gone);
            None
        }
    }
}

/// What a step ended with.
#[derive(Debug, PartialEq)]
pub(super) enum Step {
    /// No pool has a heap too many (or none that may be tried).
    Few,
    /// The time is used, or the step's bytes: more to do.
    Left,
    /// The thread beside has not answered yet.
    Waits,
    /// All that was found was gone through: the textures moved.
    Through(usize),
}

/// What the steps ask of the pools and the host, so that tests need neither.
pub(super) struct Pools<'a> {
    /// The heaps that hold something ([`crate::texheap::held`]), and their size.
    pub(super) held: &'a dyn Fn() -> Option<(Vec<Held>, u64)>,
    /// Has the handles of a group show the texture's new place ([`super::show_moved`]).
    pub(super) show: &'a mut dyn FnMut(&mut Mips, &Group, Arc<Hosted>),
    /// Asks the thread beside, which has answered what it was asked before; and its answer, if it is there.
    pub(super) ask: &'a mut dyn FnMut(Ask),
    pub(super) answer: &'a mut dyn FnMut() -> Option<Answer>,
    /// The bytes of a texture on the card; `None`: it is none that can be moved.
    pub(super) bytes: &'a dyn Fn(&Hosted) -> Option<u64>,
    /// On [`compact_clock`].
    pub(super) now: &'a dyn Fn() -> u64,
}

/// A step of the emptying, until `over` (told which piece of the work was done) says the time is used; a
/// piece at least is done.
pub(super) fn step(m: &mut Mips, pools: Pools<'_>, mut over: impl FnMut(&'static str) -> bool) -> Step {
    let Pools { held, show, ask, answer, bytes, now } = pools;
    m.drain_rests.retain(|_, until| *until > now());
    let mut job = match m.draining.take() {
        Some(job) => job,
        None => {
            let Some((held, block)) = held() else { return Step::Few };
            let heaps = candidates(&held, block, |h| m.drain_rests.contains_key(&h));
            if heaps.is_empty() {
                return Step::Few;
            }
            let job = Drain { heaps: ranks(&heaps), found: HashMap::new(), at: At::Kept(0), moved: 0, until: 0 };
            if over("the pools looked at") {
                m.draining = Some(job);
                return Step::Left;
            }
            job
        }
    };
    let mut bytes_moved = 0;
    loop {
        let piece;
        job.at = match job.at {
            At::Kept(from) => {
                piece = "kept textures counted";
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
                piece = "handles looked through";
                let to = (from + SLOTS_AT_ONCE).min(m.slots.len());
                found.look(&m.slots, from.min(to)..to, &job.heaps);
                if to < m.slots.len() {
                    At::Handles(to, found)
                } else {
                    let Found { groups, blocked } = found;
                    At::Sizes(Sizes { left: groups.into_iter().flatten(), blocked, groups: HashMap::new() })
                }
            }
            At::Sizes(mut sizes) => {
                piece = "textures sized";
                let mut looked = 0;
                for (key, g) in sizes.left.by_ref().take(SIZED_AT_ONCE) {
                    looked += 1;
                    if sizes.blocked.contains(&key) || !g.whole(&m.store) {
                        continue;
                    }
                    let Some(hosted) = g.hosted.upgrade() else { continue };
                    let Some(size) = bytes(&hosted) else { continue };
                    *job.found.entry(hosted.heap()).or_default() += size;
                    sizes.groups.entry(g.rank).or_default().push((size, g));
                }
                if looked == SIZED_AT_ONCE {
                    At::Sizes(sizes)
                } else {
                    ask(Ask::Pick { heaps: std::mem::take(&mut job.heaps), found: std::mem::take(&mut job.found), sizes });
                    At::Pick
                }
            }
            At::Pick => {
                piece = "the heaps picked";
                match answer() {
                    None => {
                        m.draining = Some(job);
                        return Step::Waits;
                    }
                    Some(Answer::Picked(picked)) => {
                        job.until = now() + DRAIN_MS;
                        At::Moves(picked.into_iter(), None)
                    }
                    // (Not what was asked for: found anew.)
                    Some(Answer::Places(_)) => return Step::Through(job.moved),
                }
            }
            At::Moves(mut next, victim) => {
                let Some(mut v) = victim.or_else(|| next.next()) else { return Step::Through(job.moved) };
                let mut done = false;
                if let Some((g, place)) = v.placed.next() {
                    piece = "a texture shown at its new place";
                    // (Changed since, or none that is moved: it goes by itself, or the next walk sees it.)
                    if let Some((new, size)) = place {
                        if g.stands(m) {
                            show(m, &g, new);
                            bytes_moved += size;
                            job.moved += 1;
                            DRAINED[TEXTURES].fetch_add(1, Relaxed);
                            DRAINED[BYTES].fetch_add(size, Relaxed);
                        } else {
                            BESIDE[UNUSED].fetch_add(1, Relaxed);
                            ask(Ask::Gone(Gone::Place(new)));
                        }
                    }
                } else if !v.asked.is_empty() {
                    piece = "the places taken over";
                    let Some(answer) = answer() else {
                        job.at = At::Moves(next, Some(v));
                        m.draining = Some(job);
                        return Step::Waits;
                    };
                    let Answer::Places(places) = answer else { return Step::Through(job.moved) };
                    v.refused = places.len() < v.asked.len();
                    v.holds = v.holds.saturating_sub(places.iter().flatten().map(|(_, size)| size).sum());
                    v.placed = std::mem::take(&mut v.asked).into_iter().zip(places).collect::<Vec<_>>().into_iter();
                } else if v.refused {
                    piece = "a heap given up";
                    m.drain_rests.insert(v.heap, now() + REFUSED_REST_MS);
                    DRAINED[REFUSED].fetch_add(1, Relaxed);
                    done = true;
                } else if now() >= job.until {
                    ask(Ask::Gone(Gone::Moves(next, Some(v))));
                    return Step::Through(job.moved);
                } else if v.groups.len() > 0 {
                    piece = "places asked for";
                    let (mut textures, mut all) = (Vec::new(), 0);
                    for (size, g) in v.groups.by_ref().take(ASKED_AFTER_AT_ONCE) {
                        if g.stands(m)
                            && let Some(hosted) = g.hosted.upgrade()
                        {
                            textures.push(hosted);
                            v.asked.push(g);
                            all += size;
                            if textures.len() == PLACES_AT_ONCE || all >= STEP_BYTES {
                                break;
                            }
                        }
                    }
                    if !textures.is_empty() {
                        ask(Ask::Places(textures, v.holds));
                    }
                } else if let Some(from) = v.kept {
                    piece = "kept textures dropped";
                    // Last, once the shown ones found room: nothing shows these, but a handle may want
                    // one again, and then it is read again.
                    let (dropped, next) =
                        m.store.drop_where_from(crate::frame::current(), from, KEPT_AT_ONCE, |s| s.hosted.heap() == v.heap);
                    DRAINED[DROPPED].fetch_add(dropped, Relaxed);
                    v.kept = next;
                } else {
                    piece = "a heap done";
                    DRAINED[EMPTIED].fetch_add(1, Relaxed);
                    crate::texheap::moved_out_of(v.heap);
                    done = true;
                }
                At::Moves(next, (!done).then_some(v))
            }
        };
        if over(piece) || bytes_moved >= STEP_BYTES {
            m.draining = Some(job);
            return Step::Left;
        }
    }
}

/// When the next look may be after a step at `now` (ms); `None`: at the next submission.
fn resume(now: u64, ended: &Step) -> Option<u64> {
    match ended {
        // (`Waits`: the next submission asks for the answer alone, without the handles' lock.)
        Step::Left | Step::Waits => None,
        Step::Few => Some(now + FEW_REST_MS),
        Step::Through(0) => Some(now + NONE_REST_MS),
        Step::Through(_) => Some(now + MOVED_REST_MS),
    }
}

/// The thread beside: what it was asked, each with its number, and its last answer with the number of what
/// it answers.
type Asks = std::sync::mpsc::Sender<(u64, Ask)>;
static ANSWER: Mutex<Option<(u64, Answer)>> = Mutex::new(None);
/// The number of what was asked last: an answer to anything before it (the emptying was let go meanwhile,
/// [`drain_off`]) is let go too.
static ASKED: AtomicU64 = AtomicU64::new(0);
/// An answer is waited for.
static OWED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Does what was asked with `number`, for the running host.
fn answer_for(number: u64, asked: Ask) {
    let held = || crate::texheap::held().map(|held| (held, crate::texheap::block()));
    let Some(answer) = work(asked, &held, &mut |t, holds| crate::host::host().map_or(Place::Refused, |host| place_for(host, t, holds))) else {
        return;
    };
    // (What was there, if anything: let go here.)
    let _was = {
        let mut slot = ANSWER.lock().unwrap_or_else(|e| e.into_inner());
        if number == ASKED.load(Relaxed) { slot.replace((number, answer)) } else { Some((number, answer)) }
    };
    OWED.store(false, std::sync::atomic::Ordering::Release);
}

/// [`Pools::ask`]. (With no thread it is done here and now, as before there was one.)
fn ask(asked: Ask) {
    static THREAD: std::sync::OnceLock<Option<Asks>> = std::sync::OnceLock::new();
    let thread = THREAD.get_or_init(|| {
        let (asks, asked) = std::sync::mpsc::channel();
        let run = move || asked.into_iter().for_each(|(number, asked)| answer_for(number, asked));
        match std::thread::Builder::new().name("larp-tex-places".into()).spawn(run) {
            Ok(_) => Some(asks),
            Err(e) => {
                tracing::warn!("the textures' heaps are emptied with no thread beside, the submitting one makes the places: {e}");
                None
            }
        }
    });
    let answers = !matches!(asked, Ask::Gone(_));
    let number = if answers { ASKED.fetch_add(1, Relaxed) + 1 } else { 0 };
    if answers {
        OWED.store(true, Relaxed);
    }
    let left = match thread {
        Some(asks) => asks.send((number, asked)).err().map(|e| e.0),
        None => Some((number, asked)),
    };
    if let Some((number, asked)) = left {
        answer_for(number, asked);
    }
}

/// [`Pools::answer`].
fn answer() -> Option<Answer> {
    let mut slot = ANSWER.lock().unwrap_or_else(|e| e.into_inner());
    let there = slot.as_ref().is_some_and(|(number, _)| *number == ASKED.load(Relaxed));
    slot.take_if(|_| there).map(|(_, answer)| answer)
}

/// With the switch on, at a submission: a step, if one is due and the frame has time for it.
pub(super) fn submission() {
    if OWED.load(std::sync::atomic::Ordering::Acquire) || compact_clock() < RESUME_MS.load(Relaxed) {
        return;
    }
    let Some(within) = crate::compact::drain_time() else { return };
    if crate::host::host().is_none() {
        return;
    }
    let _zone = larp_tracy::zone!("mips: texture heaps emptied");
    with_mips(|m| {
        // (From here: another thread may have had the handles' lock.)
        let (started, cycles) = (std::time::Instant::now(), crate::coretime::mine());
        #[cfg(test)]
        let before = DRAINED[TEXTURES].load(Relaxed);
        let pools = Pools {
            held: &|| crate::texheap::held().map(|held| (held, crate::texheap::block())),
            show: &mut |m, g, new| {
                if let Some(hosted) = g.hosted.upgrade() {
                    show_moved(m, g, &hosted, new);
                }
            },
            ask: &mut ask,
            answer: &mut answer,
            bytes: &|h| single_plane_subresources(h.desc()).and_then(|_| h.bytes()),
            now: &compact_clock,
        };
        // The longest piece, and when the last one ended.
        let (mut longest, mut ended_at) = ((std::time::Duration::ZERO, ""), started);
        let ended = step(m, pools, |piece| {
            let now = std::time::Instant::now();
            longest = longest.max((now - ended_at, piece));
            ended_at = now;
            now - started >= within
        });
        #[cfg(test)]
        if DRAINED[TEXTURES].load(Relaxed) > before {
            crate::host::compaction_tests::between_places();
        }
        let took = started.elapsed();
        let on_core = crate::coretime::mine().saturating_sub(cycles);
        crate::compact::drain_spent(took, ended != Step::Few, on_core, longest);
        if ended != Step::Few {
            crate::hitchline::waited(crate::hitchline::Wait::Compact, took.as_micros() as u64);
        }
        if let Some(at) = resume(compact_clock(), &ended) {
            RESUME_MS.store(at, Relaxed);
        }
    });
}

/// The switch was set live to off: what was found is let go, but not with the handles' lock held (it can
/// be thousands of textures).
pub(crate) fn drain_off() {
    let _found = with_mips(|m| {
        // (An answer on its way is to nothing any more.)
        ASKED.fetch_add(1, Relaxed);
        m.drain_rests.clear();
        m.draining.take()
    });
    let _answer = ANSWER.lock().unwrap_or_else(|e| e.into_inner()).take();
    RESUME_MS.store(0, Relaxed);
}

/// For the switch's line: [`BESIDE`], in its order.
pub(crate) fn beside() -> [u64; 3] {
    BESIDE.each_ref().map(|c| c.load(Relaxed))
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
        /// What the thread beside was asked and has not answered; how many looks for an answer it takes
        /// for one, and those left of them.
        asked: RefCell<VecDeque<Ask>>,
        slow: usize,
        left: Cell<usize>,
        /// The places it made.
        places: RefCell<Vec<Weak<Hosted>>>,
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
            World {
                m,
                block: 16 * MB,
                full: Default::default(),
                now: Cell::new(1),
                moved: Default::default(),
                asked: Default::default(),
                slow: 0,
                left: Cell::new(0),
                places: Default::default(),
            }
        }

        /// The heaps as the textures shown and kept now fill them, and the places made for some.
        fn held(m: &Mips, places: &[Weak<Hosted>]) -> Vec<Held> {
            let mut textures = HashMap::new();
            for place in places.iter().filter_map(Weak::upgrade) {
                textures.insert(Arc::as_ptr(&place), place.heap());
            }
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

        /// One step that may take `pieces` of the work. A place is made in the fullest other heap with
        /// room, if that holds as much as the texture's own (`crate::texheap::relocate`); the answer to
        /// what is asked is there after `slow` looks for it.
        fn step(&mut self, pieces: usize) -> Step {
            let (block, full, now, moved) = (self.block, &self.full, &self.now, &self.moved);
            let (asked, slow, wait, places) = (&self.asked, self.slow, &self.left, &self.places);
            // (The heaps as before the step, then as each place and move leaves them: what the shim counts.)
            let heaps = RefCell::new(Self::held(&self.m, &places.borrow()));
            let held = || Some((heaps.borrow().iter().copied().filter(|h| h.taken > 0).collect::<Vec<_>>(), block));
            let mut place = |t: &Hosted, holds: u64| {
                let mut heaps = heaps.borrow_mut();
                let here = heaps.iter().find(|h| h.heap == t.heap()).expect("there").taken.min(holds);
                let into = heaps
                    .iter_mut()
                    .filter(|h| h.heap != t.heap() && h.taken + MB <= block && !full.borrow().contains(&h.heap))
                    .max_by_key(|h| h.taken)
                    .filter(|h| h.taken >= here);
                let Some(into) = into else { return Place::Refused };
                into.taken += MB;
                let new = texture(into.heap);
                places.borrow_mut().push(Arc::downgrade(&new));
                Place::At(new, MB)
            };
            let mut left = pieces;
            step(
                &mut self.m,
                Pools {
                    held: &held,
                    show: &mut |m, g, new| {
                        let from = g.hosted.upgrade().expect("it stands").heap();
                        heaps.borrow_mut().iter_mut().find(|h| h.heap == from).expect("there").taken -= MB;
                        for &h in &g.handles {
                            record_in(&mut m.slots, h).unwrap().shown.as_mut().unwrap().2 = new.clone();
                        }
                        if let Some(s) = g.name.and_then(|n| m.store.by_name.get_mut(&n)) {
                            s.hosted = new;
                        }
                        moved.borrow_mut().push(from);
                    },
                    ask: &mut |ask| {
                        if !matches!(ask, Ask::Gone(_)) {
                            assert!(asked.borrow().is_empty(), "one thing at a time");
                            wait.set(slow);
                            asked.borrow_mut().push_back(ask);
                        }
                    },
                    answer: &mut || {
                        if wait.get() > 0 {
                            wait.set(wait.get() - 1);
                            return None;
                        }
                        let ask = asked.borrow_mut().pop_front().expect("asked before it is waited for");
                        work(ask, &held, &mut place)
                    },
                    bytes: &|_| Some(MB),
                    now: &|| now.get(),
                },
                |_| {
                    left -= 1;
                    left == 0
                },
            )
        }

        fn heaps(&self) -> Vec<(u64, u64)> {
            Self::held(&self.m, &self.places.borrow()).into_iter().map(|h| (h.heap, h.taken / MB)).collect()
        }

        /// Steps until one ends; what it ended with.
        fn through(&mut self, pieces: usize) -> Step {
            for _ in 0..1_000 {
                let ended = self.step(pieces);
                if !matches!(ended, Step::Left | Step::Waits) {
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
        for (pieces, slow) in [(1, 0), (3, 0), (usize::MAX, 0), (1, 5), (usize::MAX, 5)] {
            // 50 MB in five heaps of 16: four hold it.
            let mut w = World::new(&[(1, 9), (2, 9), (3, 10), (4, 11), (5, 11)]);
            w.slow = slow;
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
        // (As the places were made, before the first is shown.)
        while w.places.borrow().is_empty() {
            assert_eq!(w.step(1), Step::Left);
        }
        assert!(w.moved.borrow().is_empty());
        let unused = beside()[UNUSED];
        // One of its handles shows another texture by now.
        let mut records = w.m.slots.iter_mut().filter_map(|s| s.record.as_mut());
        let changed = records.find(|r| r.shown_name.is_none() && r.shown.as_ref().unwrap().2.heap() == 1);
        changed.expect("one in no store").shown.as_mut().unwrap().2 = texture(2);
        assert_eq!(w.through(1), Step::Through(3));
        assert_eq!(beside()[UNUSED] - unused, 1);
        assert_eq!(w.places.borrow().iter().filter(|p| p.strong_count() > 0).count(), 3, "the place it got is let go");
        // Past its time the list is let go, but for the textures that have their places.
        let mut w = World::new(&[(1, 4), (2, 8), (3, 8)]);
        while w.moved.borrow().is_empty() {
            assert_eq!(w.step(1), Step::Left);
        }
        w.now.set(1 + DRAIN_MS);
        assert_eq!(w.through(1), Step::Through(4));
        assert!(w.m.draining.is_none());
        let mut w = World::new(&[(1, 40), (2, 60), (3, 60)]);
        w.block = 128 * MB;
        while w.moved.borrow().is_empty() {
            assert_eq!(w.step(1), Step::Left);
        }
        w.now.set(1 + DRAIN_MS);
        assert_eq!(w.through(1), Step::Through(PLACES_AT_ONCE));
    }

    /// Submissions go by while the places are made: a step does nothing then, and asks for nothing twice.
    /// Must fail: a step that waits for the answer, or lets the emptying go for want of one.
    #[test]
    fn a_step_does_not_wait_for_the_places() {
        let _one = one();
        let mut w = World::new(&[(1, 4), (2, 8), (3, 8)]);
        w.slow = 7;
        let (mut waited, mut after) = (0, 0);
        let ended = loop {
            match w.step(usize::MAX) {
                Step::Waits => waited += 1,
                Step::Left => after += 1,
                ended => break ended,
            }
        };
        // The pick and the four places: each asked for once, and seven looks for its answer.
        assert_eq!((ended, waited, after), (Step::Through(4), 14, 0));
        assert_eq!(w.heaps(), [(2, 8), (3, 12)]);
        assert_eq!(resume(10, &Step::Waits), None);
    }

    /// A heap some of whose textures find room, and then one does not: those that have a place are shown
    /// there, the heap rests, and the places asked for after it were never made.
    #[test]
    fn the_first_texture_without_room_ends_the_places() {
        let _one = one();
        let mut w = World::new(&[(1, 9), (2, 13), (3, 13)]);
        w.block = 32 * MB;
        w.full.borrow_mut().insert(3);
        // The other heap takes three more: 51 MB, which two heaps hold.
        for _ in 0..16 {
            show(&mut w.m, &shape(), &texture(2), None);
        }
        let refused = drained()[REFUSED];
        let ended = w.through(3);
        assert_eq!((ended, w.places.borrow().len()), (Step::Through(3), 3));
        assert_eq!(w.moved.borrow().len(), 3);
        assert!(w.m.drain_rests.contains_key(&1) && drained()[REFUSED] == refused + 1);
    }

    /// The thread itself: it answers what was asked last, once; an answer to what was let go meanwhile is
    /// none, and is let go as well.
    #[test]
    fn the_thread_answers_what_was_asked_last() {
        let _one = one();
        let wait = || {
            let from = std::time::Instant::now();
            while OWED.load(std::sync::atomic::Ordering::Acquire) {
                assert!(from.elapsed().as_secs() < 20, "it answers");
                std::thread::yield_now();
            }
        };
        // (Its texture was never made: none that is moved, and with no host no place.)
        let t = texture(1);
        ask(Ask::Places(vec![t.clone()], MB));
        wait();
        assert!(matches!(answer(), Some(Answer::Places(places)) if places.iter().all(Option::is_none)));
        assert!(answer().is_none(), "once");
        ask(Ask::Places(vec![t.clone()], MB));
        drain_off();
        wait();
        assert!(answer().is_none(), "of an emptying that is no more");
        let gone = Arc::downgrade(&t);
        ask(Ask::Gone(Gone::Place(t)));
        let from = std::time::Instant::now();
        while gone.strong_count() > 0 {
            assert!(from.elapsed().as_secs() < 20, "it lets go");
            std::thread::yield_now();
        }
        assert!(!OWED.load(Relaxed), "nothing is owed for that");
    }

    /// The thing itself, on this PC (a measurement: run by hand): the pieces of the work with 12,000
    /// textures found in heaps that could be emptied, and the end of the walk as it was, all at once.
    #[test]
    #[ignore = "a measurement of this PC's own times"]
    fn no_piece_of_the_work_is_long_with_many_textures() {
        use std::time::{Duration, Instant};
        let _one = one();
        const EACH: u32 = 1_000;
        let world = || {
            let mut w = World::new(&(1..=12).map(|heap| (heap, EACH)).collect::<Vec<_>>());
            w.block = 1_600 * MB;
            w
        };
        // As it was, up to the first move.
        let w = world();
        let heaps = ranks(&(1..=12).collect::<Vec<_>>());
        let mut found = Found::default();
        found.look(&w.m.slots, 0..w.m.slots.len(), &heaps);
        let from = Instant::now();
        let mut groups: HashMap<usize, Vec<(u64, Group)>> = HashMap::new();
        for g in found.order(&w.m.store) {
            if g.hosted.upgrade().is_some() {
                groups.entry(g.rank).or_default().push((MB, g));
            }
        }
        let mut one = groups.remove(&0).expect("the first heap's");
        one.sort_by_key(|(size, _)| std::cmp::Reverse(*size));
        drop(groups);
        let was = from.elapsed();
        // Now: every piece by itself, by the clock and on a core (by the clock it may have been set aside
        // for whatever else the PC does).
        let mut rounds: Vec<BTreeMap<&'static str, [Duration; 2]>> = Vec::new();
        for _ in 0..6 {
            let mut w = world();
            let mut most: BTreeMap<&'static str, [Duration; 2]> = BTreeMap::new();
            loop {
                let mut asks = VecDeque::new();
                let heaps: Vec<Held> = (1..=12).map(|heap| Held { heap, pool: 0, taken: u64::from(EACH) * MB }).collect();
                let mut from = (Instant::now(), crate::coretime::mine());
                let ended = step(
                    &mut w.m,
                    Pools {
                        held: &|| Some((heaps.clone(), 1_600 * MB)),
                        show: &mut |_, _, _| {},
                        ask: &mut |ask| asks.push_back(ask),
                        answer: &mut || None,
                        bytes: &|_| Some(MB),
                        now: &|| 1,
                    },
                    |piece| {
                        let took = [from.0.elapsed(), crate::coretime::time(crate::coretime::mine() - from.1)];
                        let longest = most.entry(piece).or_default();
                        *longest = [took[0].max(longest[0]), took[1].max(longest[1])];
                        from = (Instant::now(), crate::coretime::mine());
                        true
                    },
                );
                // (Up to where the heaps are picked, by the thread beside.)
                if ended != Step::Left || !asks.is_empty() {
                    break;
                }
            }
            rounds.push(most);
        }
        eprintln!("the end of the walk at once: {was:?}; now the longest of each piece, by the clock and on a core, a line a round:");
        rounds.iter().for_each(|most| eprintln!("  {most:?}"));
        // (The first round is the code's own first use: its pages are read in.)
        for most in &rounds[1..] {
            assert!(most.contains_key("textures sized"));
            assert!(most.values().all(|&[_, on_core]| on_core < Duration::from_millis(1)), "{most:?}");
        }
    }
}
