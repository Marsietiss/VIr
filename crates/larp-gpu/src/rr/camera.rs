//! `LARP_RR_CAMERA_NOW`: the camera of the frame Ray Reconstruction is called for.
//!
//! The camera is read from the constants of the title's reflection resolve as that program is
//! translated. The title's call of its upscaler is mostly translated before the resolve of the same
//! frame (the card runs them the other way round), so the camera handed over is the one of the frame
//! before: 492 to 590 of 600 calls in n109, told by the jitter it holds
//! (`projection::handed` counts it). With a moving camera the reflections are then
//! reprojected from a place the camera has left.
//!
//! The title binds the same camera to many programs of a frame, each time in constants of their own, and
//! several of those programs are translated before the call ([`SOURCES`], found in n113 with the search
//! below). So with the switch the camera is also taken from the constants those bind, at the dispatch that
//! names them. The call takes the one that holds its own jitter and whose lens ([`Lens`]: field of view,
//! planes, the way the depth runs) is the one the title names in the call. (The jitter alone is not enough:
//! in n116 the sky's program bound the same view with the depth the other way round, and in one frame of the
//! 18 of a cycle the jitter is 0, as it is in every camera that is not jittered.) A program whose camera was
//! not the resolve's several times is not asked again. Where no camera is left, it stays as
//! it was without the switch. Two counts are said every [`COUNTED`] calls: how often each happened, and, as
//! the resolve comes by later in the frame, whether the camera taken was the one the resolve itself reads.
//!
//! (Before, the places the resolve's constants had lain at in the last frames were read again at the call: in
//! n113 that gave this frame's camera in 2 to 38 of 600 calls. How often the resolve comes back to such a
//! place is counted still.)
//!
//! `LARP_RR_CAMERA_FIND=1`, a diagnostic: in [`LOOKS`] frames every constant view of every draw
//! and dispatch is searched for such a camera, and the call says which programs, translated before
//! it, held this frame's.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};

use super::View;
use super::projection::{Matrix, choose, same_jitter};

const SWITCH: &str = "LARP_RR_CAMERA_NOW";
const FIND: &str = "LARP_RR_CAMERA_FIND";
const COUNTED: u32 = 600;
/// Places of the resolve's constants remembered, the newest first.
const PLACES: usize = 8;
/// Cameras held, the newest first, and the presents after which one is too old: the jitter comes round again
/// after some more frames than these.
const HELD: usize = 8;
const FRESH: u64 = 4;
/// Compute programs whose constants hold the frame's camera from their first word, by the root parameter of the
/// table and the byte of the entry: all were translated before the call at 1800 and at 4800 of n113. Left out, for
/// in n116 their camera was not the resolve's: 26b8bbb2e7ae4dc6 (CS_SkyView), 5fae02b711504eee (CS_LightMap_NoAmbient).
const SOURCES: [(&str, u8, u32); 15] = [
    ("17af15c4015cb4b6", 1, 0xa0),  // CS_Prop_BatchCull
    ("1c4b3c0547e3e6fa", 1, 0xa0),  // CS_Slod_BatchCull
    ("42f717f1b4d18e94", 1, 0xa0),  // CS_Simple_BatchCull
    ("55679a0547649d0b", 1, 0xa0),  // CS_Tree_BatchCull
    ("89d08e561897d4e5", 1, 0xa0),  // CS_Tree_BatchCull_ImposterOnly
    ("9209777e8face9dd", 1, 0xa0),  // CS_Grass_BatchCull
    ("4fb416369fc50b6e", 0, 0xc0),  // CS_BatchCullBatchCSMeshlets
    ("9938c251a313fe28", 1, 0xa0),  // CS_SkyRadianceCache
    ("a4b6503d37087340", 1, 0x160), // CS_AerialPerspectiveVolumes
    ("98888f39b68dbfde", 1, 0xa0),  // CS_AmbientMap
    ("81e79f687ae84943", 1, 0x40),  // CS_AmbientMapClassify16_32
    ("78c04f8d197a2904", 1, 0x40),  // CS_AmbientMapSkyClassified32
    ("e24dff38794241ab", 1, 0x40),  // CS_AmbientMapSkyClassified16
    ("f7f9f22551967b84", 1, 0xe0),  // CS_LightMap
    ("6a62009bc6a4146e", 1, 0x100), // CS_LightMixOutput_Scene_Emitters
];
/// Dwords of the constants a [`View`] is read from.
const WORDS: usize = 51;

fn parse(value: Option<&str>) -> Result<bool, &str> {
    match value.unwrap_or("").trim() {
        "" | "0" | "off" => Ok(false),
        "1" | "on" => Ok(true),
        other => Err(other),
    }
}

fn switch(name: &str, on: &OnceLock<bool>) -> bool {
    *on.get_or_init(|| {
        let value = std::env::var(name).ok();
        parse(value.as_deref()).unwrap_or_else(|v| {
            tracing::warn!("{name}: \"{v}\" is none of 1, 0: NOTHING CHANGED");
            false
        })
    })
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    switch(SWITCH, &ON)
}

fn held<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Times a program's camera may differ from the resolve's, and the part of its times it was the same: past both it
/// is not asked again.
const STRIKES: u32 = 3;
const STRIKES_IN: u32 = 50;

/// What the title names in its call: our matrix of its field of view, planes and aspect, and whether its depth is
/// reversed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lens {
    pub ours: Option<Matrix>,
    pub reversed: bool,
}

impl Lens {
    /// Whether `title` has this lens' planes, whatever its field of view.
    fn planes(&self, title: &Matrix) -> bool {
        let near = |a: f32, b: f32| (a - b).abs() <= 0.005 * b.abs();
        (title[3][2] > 0.0) == self.reversed && self.ours.is_none_or(|o| near(title[3][2], o[3][2]))
    }

    fn fits(&self, view: &View) -> bool {
        view.projection.is_some_and(|m| self.planes(&m) && choose(Some(m), self.ours, self.reversed).is_ok())
    }
}

/// A camera a program of the frame was bound, which of [`SOURCES`] that was, and the presents before it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Bound {
    view: View,
    by: usize,
    present: u64,
}

#[derive(Default)]
struct State {
    bound: VecDeque<Bound>,
    /// The lens of the last call.
    lens: Option<Lens>,
    /// Where the resolve's constants lay last.
    places: VecDeque<u64>,
    /// Of the resolve's reads: at one of those places, all; a camera held was the same, was another.
    resolve: [u32; 4],
    /// Of the calls: noted, taken from a program, neither; and those of the last whose jitter is 0.
    calls: [u32; 4],
    /// Of the calls that took one, by [`SOURCES`].
    by: [u32; SOURCES.len()],
    /// The camera the last call took, until the resolve of its frame comes by; and how often that read the same, another.
    taken: Option<Bound>,
    proved: [u32; 2],
    /// By [`SOURCES`], since the start: the resolve's camera, another.
    told: [[u32; 2]; SOURCES.len()],
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

impl State {
    fn struck(&self, by: usize) -> bool {
        let [same, another] = self.told[by];
        another >= STRIKES && another * STRIKES_IN > same
    }

    /// The cameras held with `jitter`, the newest first, but none of an earlier round of the jitter.
    fn of(&self, jitter: [f32; 2], present: u64) -> impl Iterator<Item = &Bound> {
        self.bound.iter().filter(move |b| present.saturating_sub(b.present) <= FRESH && same_jitter(b.view.jitter, jitter))
    }

    fn hold(&mut self, new: Bound) {
        // (a camera with other planes than the last call's is no picture's that is upscaled: a shadow's, the sky's)
        let picture = new.view.projection.is_some_and(|m| self.lens.is_none_or(|l| l.planes(&m)));
        if !picture || self.struck(new.by) {
            return;
        }
        // (the same camera again, of a program that stands still or of another one: the newest time counts)
        self.bound.retain(|b| b.view != new.view);
        self.bound.push_front(new);
        self.bound.truncate(HELD);
    }

    /// The resolve read `view` at `at`: the cameras held of the same frame that are another.
    fn resolved(&mut self, at: u64, view: &View, present: u64) -> Option<Bound> {
        self.resolve[0] += u32::from(self.places.contains(&at));
        self.resolve[1] += 1;
        self.places.retain(|p| *p != at);
        self.places.push_front(at);
        self.places.truncate(PLACES);
        let mut other = None;
        if let Some(b) = self.taken.take_if(|b| same_jitter(b.view.jitter, view.jitter) && present.saturating_sub(b.present) <= FRESH) {
            let same = b.view == *view;
            self.proved[usize::from(!same)] += 1;
            other = (!same).then_some(b);
        }
        // (a jitter of 0 is every camera's that has none: it names no frame)
        if view.jitter == [0.0; 2] {
            return other;
        }
        let held: Vec<Bound> = self.of(view.jitter, present).copied().collect();
        for b in held {
            let same = b.view == *view;
            self.resolve[if same { 2 } else { 3 }] += 1;
            self.told[b.by][usize::from(!same)] += 1;
            if !same {
                other = Some(b);
            }
        }
        other
    }

    /// This frame's camera by the jitter of the call, in clip space, and its lens.
    fn call(&mut self, given: View, jitter: [f32; 2], lens: Lens, present: u64) -> View {
        self.lens = Some(lens);
        if same_jitter(given.jitter, jitter) {
            self.calls[0] += 1;
            return given;
        }
        let found = self.of(jitter, present).find(|b| !self.struck(b.by) && lens.fits(&b.view)).copied();
        let Some(b) = found else {
            self.calls[2] += 1;
            self.calls[3] += u32::from(same_jitter(jitter, [0.0; 2]));
            return given;
        };
        self.calls[1] += 1;
        self.by[b.by] += 1;
        self.taken = Some(b);
        b.view
    }
}

/// Where a dispatch of the program `hash` finds the frame's camera: which of [`SOURCES`] it is, the root
/// parameter and the byte.
pub(crate) fn source(hash: &str) -> Option<(usize, u8, u32)> {
    SOURCES.iter().position(|s| s.0 == hash).map(|k| (k, SOURCES[k].1, SOURCES[k].2))
}

/// The words at `at`, or none where they cannot be read or the card holds others.
fn words_at(at: u64, bytes: &mut [u8]) -> Option<Vec<u32>> {
    if crate::regions::touches_taken(at as usize, bytes.len()) || !crate::host::read_into(at as *const u8, bytes) {
        return None;
    }
    Some(bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect())
}

/// The program `by` of [`SOURCES`] is dispatched with its camera at `at`.
pub(crate) fn bound(by: usize, at: u64) {
    static LAST: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    let Some(words) = words_at(at, &mut [0; WORDS * 4]) else {
        return;
    };
    // (most of these dispatches name the camera the one before named)
    let mut last = held(&LAST);
    if *last == words {
        return;
    }
    let view = View::of_constants(&words);
    *last = words;
    drop(last);
    if let Some(view) = view {
        held(&STATE).get_or_insert_with(State::default).hold(Bound { view, by, present: crate::queue::presented() });
    }
}

/// The resolve read its camera at `at`.
pub(crate) fn noted(at: u64, words: &[u32]) {
    if !on() {
        return;
    }
    let Some(view) = View::of_constants(words) else {
        return;
    };
    let another = held(&STATE).get_or_insert_with(State::default).resolved(at, &view, crate::queue::presented());
    static SAID: AtomicU32 = AtomicU32::new(0);
    if let Some(b) = another
        && SAID.fetch_add(1, Relaxed) < 8
    {
        tracing::warn!(
            program = SOURCES[b.by].0, held = ?b.view, resolve = ?view,
            "{SWITCH}: the camera of a program is not the one the resolve of the same frame reads"
        );
    }
}

/// The camera to hand over at a call with `jitter` (in clip space), where without the switch it is `given`.
pub(super) fn now(given: Option<View>, jitter: [f32; 2], lens: Lens) -> Option<View> {
    looked(jitter);
    let given = given?;
    if !on() {
        return Some(given);
    }
    let mut state = held(&STATE);
    let state = state.get_or_insert_with(State::default);
    let view = state.call(given, jitter, lens, crate::queue::presented());
    static CHANGED: AtomicBool = AtomicBool::new(false);
    if state.calls[1] > 0 && !CHANGED.swap(true, Relaxed) {
        tracing::info!("{SWITCH}: CHANGED: Ray Reconstruction is given this frame's camera, from the constants of a program translated before the call");
    }
    if state.calls[..3].iter().sum::<u32>() >= COUNTED {
        let [noted, taken, none, unjittered] = state.calls;
        let [back, read, same, another] = state.resolve;
        let [right, wrong] = state.proved;
        let by: Vec<String> =
            SOURCES.iter().zip(state.by).filter(|(_, n)| *n > 0).map(|(s, n)| format!("{} {n}", s.0)).collect();
        let struck: Vec<&str> = (0..SOURCES.len()).filter(|&k| state.struck(k)).map(|k| SOURCES[k].0).collect();
        let nothing = if CHANGED.load(Relaxed) { "" } else { "; NOTHING CHANGED so far" };
        tracing::info!(
            "{SWITCH}: of {COUNTED} calls the camera noted last was this frame's in {noted}, taken from a program translated before in \
             {taken} ({}); not found in {none}, {unjittered} of them with a jitter of 0{nothing}. Of those taken {right} were the camera the resolve of the frame read \
             after the call, {wrong} WERE NOT. Of {read} resolves {back} read at one of the last \
             {PLACES} places; of the cameras held with the jitter of a resolve {same} were its own, {another} another; programs not \
             asked again: {struck:?}",
            if by.is_empty() { "none".to_owned() } else { by.join(", ") }
        );
        (state.calls, state.resolve, state.by, state.proved) = Default::default();
    }
    Some(view)
}

/// The frames searched, by the calls since the start: the first two that follow each other show both
/// orders, the later ones a scene that has stood a while.
const LOOKS: [u32; 4] = [1800, 1801, 4800, 4801];
/// Bytes of a constant view searched.
const SEARCHED: usize = 4096;

static CALLS: AtomicU32 = AtomicU32::new(0);

/// `LARP_RR_CAMERA_FIND`, in a frame to be searched.
pub(crate) fn finding() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    switch(FIND, &ON) && LOOKS.contains(&(CALLS.load(Relaxed) + 1))
}

#[derive(Default)]
struct Look {
    /// The places searched in this frame, and what was found there.
    searched: HashSet<u64>,
    found: BTreeMap<u64, Vec<(u32, View)>>,
    /// By program, table and entry and the place a camera was seen at through it: how many binds.
    by: BTreeMap<(String, u64), u32>,
}

static LOOK: Mutex<Option<Look>> = Mutex::new(None);

/// The cameras among `words`, by their dword.
fn cameras(words: &[u32]) -> Vec<(u32, View)> {
    (0..words.len().saturating_sub(WORDS - 1))
        .step_by(4)
        .filter_map(|k| View::of_constants(&words[k..k + WORDS]).filter(|v| v.projection.is_some()).map(|v| (k as u32, v)))
        .collect()
}

/// A draw's or dispatch's constant view of `size` bytes at `at`, read by `program` through `entry` (32 bytes each)
/// of the table at root parameter `slot`.
pub(crate) fn look(program: impl FnOnce() -> Option<String>, slot: u8, entry: u32, at: u64, size: u32) {
    let mut look = held(&LOOK);
    let look = look.get_or_insert_with(Look::default);
    if look.searched.insert(at) {
        let mut bytes = vec![0u8; (size as usize).min(SEARCHED) & !3];
        if let Some(words) = words_at(at, &mut bytes) {
            let there = cameras(&words);
            if !there.is_empty() {
                look.found.insert(at, there);
            }
        }
    }
    if look.found.contains_key(&at) {
        *look.by.entry((format!("{} {slot}:{:#x}", program().unwrap_or_default(), entry * 32), at)).or_default() += 1;
    }
}

/// The call after a searched frame: what was found in it.
fn looked(jitter: [f32; 2]) {
    CALLS.fetch_add(1, Relaxed);
    let Some(look) = held(&LOOK).take() else {
        return;
    };
    let current = |at: &u64| look.found[at].iter().find(|(_, v)| same_jitter(v.jitter, jitter)).map(|f| f.0);
    let (mut now, mut held, mut then) = (Vec::new(), 0, 0);
    for ((by, at), binds) in &look.by {
        match current(at) {
            Some(dword) => {
                held += binds;
                let line = format!("{by}+{:#x}", dword * 4);
                if !now.contains(&line) {
                    now.push(line);
                }
            }
            None => then += binds,
        }
    }
    tracing::info!(
        "{FIND}: call {}: {} constant places searched, {} with a camera; of the binds before this call {held} held this frame's, {then} \
         another: {}",
        CALLS.load(Relaxed),
        look.searched.len(),
        look.found.len(),
        if now.is_empty() { "none".to_owned() } else { now[..now.len().min(80)].join(", ") }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Constants as the title lays them out: a camera at `x` with the jitter.
    fn words(x: f32, jitter: [f32; 2]) -> Vec<u32> {
        let mut m = [0.0f32; WORDS];
        for k in [0, 5, 10, 15, 32, 37, 42, 47] {
            m[k] = 1.0;
        }
        (m[16], m[21], m[26], m[27], m[30]) = (0.9, 2.1, 1.5e-5, -1.0, 0.15);
        (m[24], m[25], m[48]) = (jitter[0], jitter[1], x);
        m.map(f32::to_bits).to_vec()
    }

    fn view(x: f32, jitter: [f32; 2]) -> View {
        View::of_constants(&words(x, jitter)).expect("a camera")
    }

    const THEN: [f32; 2] = [0.0002, -0.0004];
    const NOW: [f32; 2] = [-0.0003, 0.0001];

    fn bound(x: f32, jitter: [f32; 2], present: u64) -> Bound {
        Bound { view: view(x, jitter), by: 3, present }
    }

    /// The lens of the cameras above.
    fn lens() -> Lens {
        Lens { ours: view(0.0, NOW).projection, reversed: true }
    }

    /// `view` with one number of its projection multiplied by `by`.
    fn with(view: View, at: (usize, usize), by: f32) -> View {
        let mut m = view.projection.expect("a projection");
        m[at.0][at.1] *= by;
        View { projection: Some(m), ..view }
    }

    #[test]
    fn this_frames_camera_is_the_one_with_its_jitter() {
        let given = view(8.0, THEN);
        let mut s = State::default();
        // no program came by: as without the switch
        assert_eq!(s.call(given, NOW, lens(), 50), given);
        // the frame before's, and this one's, whichever came last
        s.hold(bound(9.0, NOW, 50));
        s.hold(bound(8.0, THEN, 50));
        assert_eq!(s.call(given, NOW, lens(), 50), view(9.0, NOW));
        // noted in time: what was noted
        assert_eq!(s.call(view(7.0, NOW), NOW, lens(), 50), view(7.0, NOW));
        // another frame's only
        assert_eq!(s.call(given, [0.0009, 0.0009], lens(), 50), given);
        assert_eq!((s.calls, s.by[3]), ([1, 1, 2, 0], 1));
    }

    #[test]
    fn a_camera_of_an_earlier_round_of_the_jitter_is_not_taken() {
        let given = view(8.0, THEN);
        let mut s = State::default();
        s.hold(bound(1.0, NOW, 50));
        assert_eq!(s.call(given, NOW, lens(), 50 + FRESH), view(1.0, NOW));
        assert_eq!(s.call(given, NOW, lens(), 51 + FRESH), given);
        // and gives way to the new one
        s.hold(bound(2.0, NOW, 51 + FRESH));
        assert_eq!(s.call(given, NOW, lens(), 51 + FRESH), view(2.0, NOW));
    }

    /// n116: the sky's program bound the view with the depth the other way round, before the others.
    #[test]
    fn a_camera_of_another_lens_is_not_taken_though_the_jitter_is_the_same() {
        let given = view(8.0, THEN);
        let right = view(9.0, NOW);
        for (at, by) in [((3, 2), -1.0), ((3, 2), 2.0), ((0, 0), 1.1), ((1, 1), 0.9)] {
            let wrong = Bound { view: with(right, at, by), by: 2, present: 50 };
            for known in [false, true] {
                let mut s = State { lens: known.then(lens), ..State::default() };
                s.hold(wrong);
                assert_eq!(s.call(given, NOW, lens(), 50), given, "{at:?} {by} alone");
                s.hold(Bound { view: right, by: 3, present: 50 });
                s.hold(wrong);
                assert_eq!(s.call(given, NOW, lens(), 50), right, "{at:?} {by} beside the right one");
            }
        }
        // the aspect of the render size is not quite the title's
        let ours = with(right, (0, 0), 1.0023).projection;
        let mut s = State::default();
        s.hold(Bound { view: right, by: 3, present: 50 });
        assert_eq!(s.call(given, NOW, Lens { ours, reversed: true }, 50), right);
    }

    /// One frame of each cycle has no jitter: its camera is the newest with the lens of the call.
    #[test]
    fn the_frame_without_jitter_has_its_camera_too() {
        let given = view(8.0, THEN);
        let mut s = State { lens: Some(lens()), ..State::default() };
        assert_eq!(s.call(given, [0.0; 2], lens(), 50), given);
        s.hold(bound(5.0, [0.0; 2], 49));
        s.hold(bound(6.0, [0.0; 2], 50));
        s.hold(Bound { view: with(view(7.0, [0.0; 2]), (3, 2), 0.1), by: 1, present: 50 });
        assert_eq!(s.call(given, [0.0; 2], lens(), 50), view(6.0, [0.0; 2]));
        assert_eq!(s.calls, [0, 1, 1, 1]);
        s.hold(Bound { view: View { projection: None, ..view(1.0, NOW) }, by: 0, present: 50 });
        assert_eq!(s.bound.len(), 2);
        for k in 0..20 {
            s.hold(bound(k as f32, [0.001 * (k + 1) as f32, 0.0], 50));
        }
        assert_eq!((s.bound.len(), s.bound[0].view.position[0]), (HELD, 19.0));
    }

    /// The count that tells a wrong camera in a run: the resolve of the same frame reads another.
    #[test]
    fn the_resolve_tells_whether_the_camera_held_was_its_own() {
        let mut s = State::default();
        s.hold(bound(9.0, NOW, 50));
        assert_eq!(s.resolved(0x100, &view(9.0, NOW), 50), None);
        assert_eq!(s.resolved(0x100, &view(9.5, NOW), 50), Some(bound(9.0, NOW, 50)));
        assert_eq!(s.resolved(0x200, &view(8.0, THEN), 50), None);
        assert_eq!((s.resolve, s.told[3]), ([1, 3, 1, 1], [1, 1]));
        assert_eq!(s.proved, [0, 0], "no call took one");
        // a jitter of 0 names no frame: only the camera a call took is compared
        s.hold(bound(3.0, [0.0; 2], 50));
        assert_eq!(s.resolved(0x300, &view(4.0, [0.0; 2]), 50), None);
        assert_eq!(s.told[3], [1, 1]);
        for (read, proved) in [(3.0, [1, 0]), (4.0, [1, 1])] {
            assert_eq!(s.call(view(8.0, THEN), [0.0; 2], lens(), 50), view(3.0, [0.0; 2]));
            let other = s.resolved(0x300, &view(read, [0.0; 2]), 50);
            assert_eq!((s.proved, other.is_some()), (proved, read != 3.0));
            assert_eq!(s.resolved(0x300, &view(read, [0.0; 2]), 50), None, "once for each call");
        }
    }

    #[test]
    fn a_program_with_another_camera_is_not_asked_again() {
        let given = view(8.0, THEN);
        let mut s = State::default();
        s.hold(bound(9.0, NOW, 50));
        for k in 0..STRIKES {
            assert_eq!(s.call(given, NOW, lens(), 50), view(9.0, NOW), "{k}");
            s.resolved(0x100, &view(9.5, NOW), 50);
        }
        assert_eq!(s.call(given, NOW, lens(), 50), given);
        s.bound.clear();
        s.hold(bound(9.5, NOW, 50));
        assert!(s.bound.is_empty());
        // the others still are, and so is one that was right hundreds of times
        s.hold(Bound { by: 4, ..bound(9.5, NOW, 50) });
        assert_eq!(s.call(given, NOW, lens(), 50), view(9.5, NOW));
        s.told[4] = [STRIKES * STRIKES_IN, STRIKES];
        assert!(!s.struck(4));
    }

    #[test]
    fn the_programs_are_told_by_their_hash() {
        assert_eq!(source("a4b6503d37087340"), Some((8, 1, 0x160)));
        assert_eq!(["71883e40620a567a", "26b8bbb2e7ae4dc6", "5fae02b711504eee"].map(source), [None; 3]);
        assert!(SOURCES.iter().all(|s| s.0.len() == 16 && s.2 % 32 == 0));
    }

    #[test]
    fn a_camera_is_found_among_other_constants() {
        let mut there = vec![7u32; 12];
        there.extend(words(3.0, NOW));
        there.extend([0; 9]);
        assert_eq!(cameras(&there), [(12, view(3.0, NOW))]);
        there[12] = 0;
        assert!(cameras(&there).is_empty());
        assert!(cameras(&[0; 8]).is_empty());
    }

    #[test]
    fn off_unless_asked_for() {
        assert_eq!([parse(None), parse(Some(" 0 ")), parse(Some("1")), parse(Some("no"))], [Ok(false), Ok(false), Ok(true), Err("no")]);
    }
}
