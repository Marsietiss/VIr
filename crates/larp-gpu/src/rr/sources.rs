//! RT-SHIMMER-3 (`LARP_RR_SOURCES`): where Ray Reconstruction's camera and hit distance come from
//! when the title's reflection filters do not run.
//!
//! `crate::rr` notes the camera at the dispatch of one program, the reflections' resolve
//! 71883e40, and the hit distance at that of another, their spatial filter 63381c32. With
//! `LARP_TITLE_DENOISERS=auto` the filters are patched out: the logs of both such runs never say
//! that the camera was captured, and every run with the filters does. Ray Reconstruction then has
//! no world-to-view matrix, and the specular guide is made for one fixed viewing angle.
//!
//! On, two programs that run in either case stand in, each only while the first source has not
//! been noted for [`super::FRESH_FRAMES`] frames:
//!
//! - the camera: the screen probes' temporal resolve 34fb51b8 binds constants at +0x360 of its own
//!   table and reads the last frame's projection at +0x1a0 of them, as 71883e40 does of its own
//!   at +0x260. That they hold the same camera at their start is not taken for granted:
//!   `View::of_constants` refuses what is no rotation beside its own inverse, and while both
//!   programs run the first pair is compared in the log;
//! - the hit distance: the image the trace 6d7fe774 writes, +0x240 of its own table. Unfiltered.
//!   Its first channel is the distance (the program keeps the other three as they are), -1 where no
//!   ray was sent or the ray met nothing, which the conversion pass makes 0 (see `LARP_RR_HIT_FAR`).
//!
//! `glass` adds a third, which the title's filters never had a say in: the trace runs once for the
//! opaque surfaces and once for the panes (user-data dword 6, the path: 0 and 1), into two images,
//! and what is given above is the opaque surface's even where a pane lies in front of it. With
//! `glass` the pixels that hold a pane get the distance of the pane's own ray. Which those are
//! say the pane rays' words (+0x280 of the same table): 0xFFFFFFFF where the ray set-up d2b169b8
//! found no pane, or the tiling a14c1da4 left the whole tile out. A pane whose ray met nothing,
//! or that sent none, gets 0 and not the distance of what lies behind it. The depth and the
//! normals given beside it stay the G-buffer's: those of the opaque surface.
//!
//! `LARP_RR_HIT_FAR` (a switch of its own): what a pixel without a distance gets. The trace's -1 is
//! two things. It writes -1 where a ray it sent met nothing, and the set-up d2b169b8 writes -1 before
//! it where no ray is to be sent. The rays' words tell them apart, as the trace itself does at its
//! start: it sends a ray where bit 31 is set and bit 29 is not (all ones: no surface at all). NVIDIA's
//! guide for Ray Reconstruction (3.4.9) asks for 65504, the farthest of a 16-bit float, on sky pixels;
//! 0 says the reflected thing touches the surface. On, 65504 stands where a ray met nothing and where
//! the G-buffer holds no surface; 0 stays where no ray was sent, whose distance nobody knows.
//!
//! `LARP_RR_HIT_RAY` (a switch of its own): which of the filter's inputs is the hit distance. Without
//! it the image at +0xe0 of 63381c32's table is handed over, and that is no hit distance. The filter
//! makes a point of two of its inputs (its 0x7b0 to 0x940): the pixel's view vector times the image at
//! +0xe0, plus the reflected direction times the one at +0x40, 10,000 where that is negative. So +0xe0
//! is how deep the surface lies, and +0x40 how far its reflection ray went. The bindings of a recorded
//! run say the same: the filter's +0x40 is the image the trace writes at +0x240, its +0xe0 one that the
//! trace reads, at +0x140. On, +0x40 is handed over, as without the filters, whose trace was noted
//! rightly.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{FRESH_FRAMES, View};

const SWITCH: &str = "LARP_RR_SOURCES";

/// The screen probes' temporal resolve, and the byte of its table that holds the camera.
pub(crate) const PROBES: &str = "34fb51b8a0312e82";
pub(crate) const PROBES_VIEW: u32 = 0x360;
/// The reflections' trace, and the byte of its table that holds the hit distance it writes.
pub(crate) const TRACE: &str = "6d7fe7745ab9c6d8";
pub(crate) const TRACE_HIT: u32 = 0x240;
/// The byte of that table that holds the words of the rays it traces, and the user-data dword that
/// holds the path: 0 the opaque surfaces, 1 the panes.
pub(crate) const TRACE_RAYS: u32 = 0x280;
pub(crate) const TRACE_PATH: u32 = 6;

/// The bytes of the filter's table that hold the surface's depth and the rays' hit distance.
const FILTER_DEPTH: u32 = 0xe0;
const FILTER_HIT: u32 = 0x40;

const CAMERA: u8 = 1;
const HIT: u8 = 2;
const GLASS: u8 = 4;

/// Evaluations that may lie between a frame's rays and the one that reads them, beside its own: they say
/// where the panes and the rays of their own frame are. Counted in evaluations, one a frame, and not in
/// presents: those are counted as the queue gets to them, two at once now and then, and the panes lost
/// their distances for that frame.
const GLASS_FRAMES: u64 = 1;

/// Off, or the parts named, between commas.
/// Unset is `1,glass`, the code's default since 21 Dec (int26 n115 against n110: a third less leaf
/// flutter, sharper textures, same speed).
fn parse(value: Option<&str>) -> Result<u8, &str> {
    let value = value.unwrap_or("1,glass").trim();
    if matches!(value, "" | "0" | "off") {
        return Ok(0);
    }
    value.split(',').map(str::trim).try_fold(0, |parts, part| {
        Ok(parts
            | match part {
                "1" | "on" => CAMERA | HIT,
                "camera" => CAMERA,
                "hit" => HIT,
                "glass" => HIT | GLASS,
                other => return Err(other),
            })
    })
}

const RAY: &str = "LARP_RR_HIT_RAY";

/// `LARP_RR_HIT_RAY`: the rays' hit distance and not the surface's depth, where the filter runs.
pub(super) fn ray() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var(RAY).ok();
        parse_far(value.as_deref()).unwrap_or_else(|v| {
            tracing::warn!("{RAY}: \"{v}\" is none of 1, 0: NOTHING CHANGED");
            false
        })
    })
}

/// What is handed over comes from the rays' own images, where a negative value is no distance.
pub(super) fn from_rays() -> bool {
    hits() || ray()
}

fn filter_byte(ray: bool) -> u32 {
    if ray { FILTER_HIT } else { FILTER_DEPTH }
}

/// The byte of the filter's table whose image is handed over as the hit distance.
pub(crate) fn filter_image() -> u32 {
    filter_byte(ray())
}

const FAR: &str = "LARP_RR_HIT_FAR";

fn parse_far(value: Option<&str>) -> Result<bool, &str> {
    match value.unwrap_or("").trim() {
        "" | "0" | "off" => Ok(false),
        "1" | "on" => Ok(true),
        other => Err(other),
    }
}

/// `LARP_RR_HIT_FAR`, which needs the trace's images and so a hit distance of [`SWITCH`].
pub(crate) fn far() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var(FAR).ok();
        match parse_far(value.as_deref()) {
            Ok(true) if !hits() => {
                tracing::warn!("{FAR}: NOTHING CHANGED: {SWITCH} gives no hit distance");
                false
            }
            Ok(on) => on,
            Err(v) => {
                tracing::warn!("{FAR}: \"{v}\" is none of 1, 0: NOTHING CHANGED");
                false
            }
        }
    })
}

fn parts() -> u8 {
    static PARTS: OnceLock<u8> = OnceLock::new();
    *PARTS.get_or_init(|| {
        let value = std::env::var(SWITCH).ok();
        parse(value.as_deref()).unwrap_or_else(|v| {
            tracing::warn!("{SWITCH}: \"{v}\" is none of 1, camera, hit, glass: NOTHING CHANGED");
            0
        })
    })
}

pub(crate) fn camera() -> bool {
    parts() & CAMERA != 0
}

pub(crate) fn hits() -> bool {
    parts() & HIT != 0
}

pub(crate) fn glass() -> bool {
    parts() & GLASS != 0
}

/// Something noted at a frame.
type Noted<T> = Option<(T, u64)>;

#[derive(Default)]
struct Seen {
    resolve: Noted<View>,
    probes: Noted<View>,
    filter: Noted<usize>,
    trace: Noted<usize>,
    /// The panes' hit distance and the words of their rays, noted by [`Seen::evaluations`].
    glass: Noted<[usize; 2]>,
    /// With [`far`]: the opaque surfaces' hit distance and the words of their rays, noted likewise.
    opaque: Noted<[usize; 2]>,
    /// Evaluations begun.
    evaluations: u64,
    /// The present the panes' images were noted for.
    glass_present: u64,
}

static SEEN: Mutex<Seen> =
    Mutex::new(Seen { resolve: None, probes: None, filter: None, trace: None, glass: None, opaque: None, evaluations: 0, glass_present: 0 });

/// Evaluations after which [`count`] says what it counted.
const COUNTED: u32 = 600;

/// Counts the evaluations that got the panes' distances and the opaque surfaces' rays, and those that would have
/// lost the panes' by the rule before (no older than one present), and says it every [`COUNTED`].
pub(super) fn count(panes: bool, opaque: bool, now: u64) {
    // Evaluations, without the panes, by the rule before, without the opaque surfaces' rays; then since the start.
    static COUNTS: Mutex<([u32; 4], [u64; 4])> = Mutex::new(([0; 4], [0; 4]));
    if !glass() && !far() {
        return;
    }
    let before = {
        let s = seen();
        s.glass.is_some() && lost_by_presents(s.glass_present, now)
    };
    let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let (last, all) = &mut *counts;
    for (k, one) in [true, glass() && !panes, glass() && before, far() && !opaque].into_iter().enumerate() {
        last[k] += u32::from(one);
        all[k] += u64::from(one);
    }
    if last[0] >= COUNTED {
        tracing::info!(
            since_the_start = ?all,
            "Ray Reconstruction: of {} evaluations {} had no distances of the panes ({} by the rule that counted presents), {} no rays of the opaque surfaces",
            last[0], last[1], last[2], last[3]
        );
        *last = [0; 4];
    }
}

fn lost_by_presents(noted: u64, now: u64) -> bool {
    now.saturating_sub(noted) > 1
}

/// An evaluation begins to gather what it is given.
pub(super) fn evaluation() {
    seen().evaluations += 1;
}

fn seen() -> std::sync::MutexGuard<'static, Seen> {
    SEEN.lock().unwrap_or_else(|e| e.into_inner())
}

fn now() -> u64 {
    crate::queue::presented() + 1
}

fn fresh<T: Copy>(noted: Noted<T>, now: u64) -> Noted<T> {
    noted.filter(|n| now.saturating_sub(n.1) <= FRESH_FRAMES)
}

/// `first` while it was noted lately, else `second` if that was, else what there is without the
/// switch.
fn choose<T: Copy>(on: bool, first: Noted<T>, second: Noted<T>, now: u64) -> Noted<T> {
    if !on || fresh(first, now).is_some() { first } else { fresh(second, now).or(first) }
}

pub(super) fn resolve_view(view: View) {
    if camera() {
        seen().resolve = Some((view, now()));
        compare();
    }
}

pub(crate) fn probes_view(words: &[u32]) {
    static SAID: AtomicBool = AtomicBool::new(false);
    match View::of_constants(words) {
        Some(view) => {
            seen().probes = Some((view, now()));
            compare();
        }
        None if !SAID.swap(true, Relaxed) => {
            tracing::warn!("{SWITCH}: NOTHING CHANGED for the camera: what {PROBES} binds at +{PROBES_VIEW:#x} is no camera");
        }
        None => {}
    }
}

pub(super) fn filter_hit(resource: usize) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if ray() && !SAID.swap(true, Relaxed) {
        tracing::info!("{RAY}: CHANGED: the hit distance is the image the filter reads at +{FILTER_HIT:#x}, how far the rays went, and not the one at +{FILTER_DEPTH:#x}, how deep the surface lies");
    }
    if hits() {
        seen().filter = Some((resource, now()));
        compare();
    }
}

pub(crate) fn trace_hit(resource: usize) {
    if !hits() {
        return;
    }
    let now = now();
    let mut s = seen();
    // The first of a frame, should it trace into several.
    if let Some((other, frame)) = s.trace
        && frame == now
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if other != resource && !SAID.swap(true, Relaxed) {
            tracing::info!("{SWITCH}: {TRACE} writes more than one hit distance image a frame; the first is taken");
        }
        return;
    }
    s.trace = Some((resource, now));
    drop(s);
    compare();
}

/// What a dispatch of the trace writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Traced {
    Opaque,
    Glass,
    Other,
}

/// By its path. Where no path is found the dispatch counts as the opaque surfaces', as without `glass`.
fn traced(path: Option<u32>) -> Traced {
    match path {
        None | Some(0) => Traced::Opaque,
        Some(1) => Traced::Glass,
        Some(_) => Traced::Other,
    }
}

/// With `glass` or [`far`], in place of [`trace_hit`]: the image the dispatch on `path` writes its distances to, and
/// the one that holds its rays' words.
pub(crate) fn trace_path(path: Option<u32>, hit: usize, rays: Option<usize>) {
    if path.is_none() && glass() {
        glass_refused("the trace's path is not among its user data");
    }
    match (traced(path), rays) {
        (Traced::Opaque, rays) => {
            if let (true, Some(rays)) = (far(), rays) {
                let mut s = seen();
                // (the first of a frame, as the distance)
                if s.opaque.is_none_or(|o| o.1 != s.evaluations) {
                    s.opaque = Some(([hit, rays], s.evaluations));
                }
            }
            trace_hit(hit);
        }
        (Traced::Glass, Some(rays)) => {
            let mut s = seen();
            s.glass = Some(([hit, rays], s.evaluations));
            s.glass_present = now();
        }
        (Traced::Glass, None) if !glass() => {}
        (Traced::Glass, None) => glass_refused("the words of its rays were not found"),
        (Traced::Other, _) => {}
    }
}

/// The panes' two images, with `glass` and only from the frame they are read in (or the one before: its lists may
/// be recorded in another order).
pub(super) fn glass_images() -> Option<[usize; 2]> {
    let s = seen();
    if glass() { of_this_frame(s.glass, s.evaluations) } else { None }
}

/// With [`far`]: the words of the rays whose distances `hit` holds, of the frame itself.
pub(super) fn opaque_rays(hit: usize) -> Result<usize, &'static str> {
    let s = seen();
    words_of(s.opaque, hit, s.evaluations)
}

fn words_of(noted: Noted<[usize; 2]>, hit: usize, evaluations: u64) -> Result<usize, &'static str> {
    let [distance, rays] = of_this_frame(noted, evaluations).ok_or("the words of its rays were not found")?;
    if distance != hit {
        return Err("what is given as the hit distance is not the image the trace writes (see LARP_RR_HIT_RAY)");
    }
    Ok(rays)
}

/// Says once for each answer whether the rays that met nothing are told apart.
pub(super) fn far_given(refused: Option<&str>) {
    match refused {
        None => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::info!("{FAR}: CHANGED: a ray that met nothing, and a pixel without a surface, has the distance 65504 and not 0");
            }
        }
        Some(why) => once(format!("{FAR}: NOTHING CHANGED for the opaque surfaces' rays: {why}")),
    }
}

/// What was noted after the evaluation before the last had begun. (The one of the frame itself has begun when it
/// asks: a note of its own frame is one behind.)
fn of_this_frame<T: Copy>(noted: Noted<T>, evaluations: u64) -> Option<T> {
    noted.filter(|n| evaluations.saturating_sub(n.1) <= 1 + GLASS_FRAMES).map(|n| n.0)
}

/// Why the panes' two images, of these sizes and formats, cannot be read together.
pub(super) fn glass_unfit(hit: ([u64; 2], u32), rays: ([u64; 2], u32)) -> Option<String> {
    if hit.0 != rays.0 {
        Some(format!("its distances are {:?}, its rays' words {:?}", hit.0, rays.0))
    } else if !super::convert::first_is_float(hit.1) {
        Some(format!("its format {} holds no distance the pass can read", hit.1))
    } else if !super::convert::is_word(rays.1) {
        Some(format!("its rays' format {} is no 32-bit word", rays.1))
    } else {
        None
    }
}

/// Says `line` once, up to a few of them.
fn once(line: String) {
    static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() < 16 && !said.contains(&line) {
        tracing::warn!("{line}");
        said.push(line);
    }
}

/// The noted hit distance could not be given: why.
pub(super) fn refused(why: &str) {
    once(format!("Ray Reconstruction: the hit distance is not given: {why}"));
}

/// The panes' could not: why.
pub(super) fn glass_refused(why: &str) {
    once(format!("{SWITCH}=glass: NOTHING CHANGED for the panes: {why}"));
}

/// Whether two cameras are one, to what a position's float holds.
fn same(a: &View, b: &View) -> bool {
    let near = |a: f32, b: f32, by: f32| (a - b).abs() <= by;
    a.view_to_world.iter().flatten().zip(b.view_to_world.iter().flatten()).all(|(a, b)| near(*a, *b, 1e-3))
        && a.position.iter().zip(&b.position).all(|(a, b)| near(*a, *b, 0.05))
        && a.scale.iter().zip(&b.scale).all(|(a, b)| near(*a, *b, 1e-3))
}

/// Once each, where the sources of a kind were noted in one frame: whether they agree.
fn compare() {
    static SAID: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
    let s = seen();
    if let (Some((a, at)), Some((b, bt))) = (s.resolve, s.probes)
        && at == bt
        && !SAID[0].swap(true, Relaxed)
    {
        let what = if same(&a, &b) { "the same" } else { "NOT the same" };
        tracing::info!(resolve = ?a.position, probes = ?b.position, "{SWITCH}: the camera of {PROBES} is {what} as the resolve's");
    }
    if let (Some((a, at)), Some((b, bt))) = (s.filter, s.trace)
        && at == bt
        && !SAID[1].swap(true, Relaxed)
    {
        let what = if a == b { "the image" } else { "NOT the image" };
        tracing::info!("{SWITCH}: the hit distance {TRACE} writes is {what} the filter reads");
    }
}

/// The camera to give: `today`'s, or the probes' where the resolve has not run lately.
pub(super) fn view(today: Option<View>) -> Option<View> {
    if !camera() {
        return today;
    }
    let s = seen();
    choose(true, s.resolve, s.probes, now()).map(|n| n.0).or(today)
}

/// The hit distance to give: `today`'s, or the trace's where the filter has not run lately.
pub(super) fn hit(today: Noted<usize>, now: u64) -> Noted<usize> {
    if hits() { choose(true, today, seen().trace, now) } else { today }
}

/// With the switch on or off: says what the evaluation is given when that changes.
pub(super) fn given(hit: Option<&ID3D12Resource>, panes: bool, camera_given: bool, now: u64) {
    static LAST: AtomicU32 = AtomicU32::new(u32::MAX);
    static LINES: AtomicU32 = AtomicU32::new(0);
    let (by_probes, by_trace) = {
        let s = seen();
        (
            camera() && fresh(s.resolve, now).is_none() && fresh(s.probes, now).is_some(),
            hits() && fresh(s.filter, now).is_none() && fresh(s.trace, now).is_some(),
        )
    };
    let word = |given: bool, stands_in: bool| if !given { 0 } else { 1 + u32::from(stands_in) };
    let state = word(camera_given, by_probes) | word(hit.is_some(), by_trace) << 2 | u32::from(panes) << 4;
    if LAST.swap(state, Relaxed) == state || LINES.fetch_add(1, Relaxed) >= 12 {
        return;
    }
    let size = hit.map(|t| {
        // SAFETY: a live texture.
        let d = unsafe { t.GetDesc() };
        (d.Width, d.Height, d.Format.0)
    });
    let name = |word: u32, first: &'static str, second: &'static str| match word {
        0 => "NONE",
        1 => first,
        _ => second,
    };
    tracing::info!(
        present = now,
        ?size,
        "Ray Reconstruction: given the camera of {}, the hit distance of {}{}{}",
        name(state & 3, "the reflections' resolve", "the screen probes' resolve"),
        name(state >> 2 & 3, "the reflections' filter", "the trace"),
        match (glass(), panes) {
            (_, true) => ", on panes their own",
            (true, false) => ", on panes NOT their own",
            (false, false) => "",
        },
        if by_probes || by_trace || panes { " (LARP_RR_SOURCES: CHANGED)" } else { "" }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_values() {
        assert_eq!(parse(None), Ok(CAMERA | HIT | GLASS), "unset: the default since 21 Dec");
        for off in [Some(""), Some("0"), Some(" off ")] {
            assert_eq!(parse(off), Ok(0));
        }
        assert_eq!(parse(Some("1")), Ok(CAMERA | HIT));
        assert_eq!((parse(Some(" camera")), parse(Some("hit"))), (Ok(CAMERA), Ok(HIT)));
        assert_eq!(parse(Some("both")), Err("both"));
        // `glass` is in none of the values from before it, and brings the hit distance it is laid over.
        for before in ["1", "on", "camera", "hit", "camera,hit"] {
            assert_eq!(parse(Some(before)).map(|p| p & GLASS), Ok(0), "{before}");
        }
        assert_eq!(parse(Some("glass")), Ok(HIT | GLASS));
        assert_eq!(parse(Some("1, glass")), Ok(CAMERA | HIT | GLASS));
        assert_eq!(parse(Some("camera,glass")), Ok(CAMERA | HIT | GLASS));
        for bad in ["glass,", "glass,0", "1,panes"] {
            assert!(parse(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_trace_is_the_panes_by_its_path_alone() {
        assert_eq!([None, Some(0), Some(1), Some(2)].map(traced), [Traced::Opaque, Traced::Opaque, Traced::Glass, Traced::Other]);
    }

    #[test]
    fn the_far_distance_is_off_unless_asked_for() {
        assert_eq!([None, Some(""), Some("0"), Some(" off ")].map(parse_far), [Ok(false); 4]);
        assert_eq!([Some("1"), Some(" on")].map(parse_far), [Ok(true); 2]);
        assert_eq!(parse_far(Some("65504")), Err("65504"));
    }

    /// The words go with their own image and their own frame, else there are none.
    #[test]
    fn the_rays_words_belong_to_the_distance_given() {
        let noted = Some(([1, 2], 100));
        assert_eq!([words_of(noted, 1, 101), words_of(noted, 1, 102)], [Ok(2), Ok(2)]);
        assert!([words_of(noted, 3, 101), words_of(noted, 1, 103), words_of(None, 1, 101)].iter().all(Result::is_err));
    }

    /// The words say nothing about another image's pixels, however fresh they are: the depth the filter reads at
    /// its +0xe0, say. And the log then names that, not words that were not found.
    #[test]
    fn the_rays_words_are_not_laid_over_another_image() {
        let (trace, depth, rays) = (1, 3, 2);
        let noted = Some(([trace, rays], 100));
        assert_eq!(words_of(noted, trace, 101), Ok(rays));
        let refused = words_of(noted, depth, 101).expect_err("words of another image");
        assert_ne!(Err(refused), words_of(None, depth, 101));
    }

    /// The filter's two images: without the switch today's, with it the one the trace writes.
    #[test]
    fn the_filters_hit_distance_is_the_rays() {
        assert_eq!([filter_byte(false), filter_byte(true)], [224, 64]);
        assert!(!ray(), "off unless asked for");
    }

    /// An older image says where the panes were: not given.
    #[test]
    fn the_panes_images_are_of_the_frame() {
        let noted = Some(([1, 2], 100));
        assert_eq!([100, 101, 102, 103, 105].map(|n| of_this_frame(noted, n)), [Some([1, 2]), Some([1, 2]), Some([1, 2]), None, None]);
        assert_eq!(of_this_frame::<[usize; 2]>(None, 100), None);
    }

    /// A trace a frame and an evaluation a frame, in either order: never without its panes, however the
    /// presents are counted.
    #[test]
    fn the_panes_are_never_lost_for_a_frame() {
        // (the rule before, where two presents are counted between the trace and its evaluation)
        assert!(lost_by_presents(100, 102) && !lost_by_presents(100, 101));
        for traced_first in [true, false] {
            let mut evaluations = 0;
            let mut glass = Some(([1, 2], 0));
            for _ in 0..8 {
                if traced_first {
                    glass = Some(([1, 2], evaluations));
                }
                evaluations += 1;
                assert!(of_this_frame(glass, evaluations).is_some(), "{traced_first} {evaluations}");
                if !traced_first {
                    glass = Some(([1, 2], evaluations));
                }
            }
            // The panes' trace stops: one more frame, and where it was recorded behind the evaluation, whose notes
            // are then always the last frame's, two.
            let last = evaluations + if traced_first { 1 } else { 2 };
            assert!(of_this_frame(glass, last).is_some() && of_this_frame(glass, last + 1).is_none(), "{traced_first}");
        }
    }

    #[test]
    fn the_panes_images_must_fit() {
        let size = [1144, 480];
        assert_eq!(glass_unfit((size, 34), (size, 42)), None);
        assert_eq!(glass_unfit((size, 34), (size, 39)), None, "its typeless form");
        for (hit, rays) in [((size, 34), ([2288, 960], 42)), ((size, 28), (size, 42)), ((size, 34), (size, 34)), ((size, 34), (size, 41))] {
            assert!(glass_unfit(hit, rays).is_some(), "{hit:?} {rays:?}");
        }
    }

    /// Off, and while the first source runs, the first is given whatever its age or the second's.
    #[test]
    fn the_second_stands_in_only_where_the_first_is_gone() {
        let (first, second) = (Some((1, 100)), Some((2, 110)));
        assert_eq!(choose(false, first, second, 110), first, "off");
        assert_eq!(choose(false, None, second, 110), None, "off");
        assert_eq!(choose(true, first, second, 100 + FRESH_FRAMES), first, "the first still runs");
        assert_eq!(choose(true, first, second, 101 + FRESH_FRAMES), second);
        assert_eq!(choose(true, None, second, 110), second, "the first never ran");
        assert_eq!(choose(true, first, second, 111 + FRESH_FRAMES), first, "neither runs: as without the switch");
    }

    /// The bytes named here are those the port of the resolve and the trace's replacement bind.
    #[test]
    fn the_programs_bind_them_there() {
        let probes = include_str!("../../../../shaders/native/34fb51b8a0312e82.compute.hlsl");
        assert!(probes.contains("+864 cbPrevVP") && PROBES_VIEW == 864);
        assert!(probes.contains("cbPrevVP.Load4(min(cbPrevVPBase + 416u, RAW_MAX_OFFSET))"));
        let trace = include_str!("../../../../shaders/replace/6d7fe7745ab9c6d8.compute.hlsl");
        assert!(trace.contains(&format!("_{TRACE_HIT}[uint2(")), "an image written at +{TRACE_HIT}");
        assert!(trace.contains(&format!("_{TRACE_RAYS}[uint2(")), "the rays' words at +{TRACE_RAYS}");
        assert!(trace.contains("if (4294967295u != _266)"), "no ray where the word is all ones");
        assert!(
            trace.contains("uint _527 = _266 >> 30u;") && trace.contains("if ((1u == (1u & (_266 >> 29u))) || (0u == (2u & _527)))"),
            "nor where bit 29 is set or bit 31 is not"
        );
    }
}
