//! `LARP_RR_PROJECTION`: the title's own view-to-clip matrix for Ray Reconstruction.
//!
//! The matrix it is given without the switch is made from the field of view and the planes of the
//! title's upscaler dispatch and the aspect of the render size. The title's aspect is the
//! output's: at 2288 x 960 for 3440 x 1440 the horizontal scale comes out 0.23 % too large. The
//! constants the camera is read from hold the title's matrix (words 16 to 31, row vectors), with
//! the frame's jitter in its third row. NVIDIA wants its matrices without the jitter
//! (`sl_consts.h`: "must NOT contain temporal AA jitter offset"), so those two words are made 0.
//!
//! It is handed on only where it is the same camera as the dispatch's: the constants may be a few
//! frames old (`FRESH_FRAMES`), and while the field of view changes the dispatch is right. Ours then
//! takes the aspect of the title's, which no zoom changes: else the horizontal scale would jump by
//! those 0.23 % at the start and the end of each zoom.
//!
//! How old the constants are is counted: the jitter they hold is that of one frame, and the dispatch
//! names its own.

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering::Relaxed};

use super::View;

const SWITCH: &str = "LARP_RR_PROJECTION";

pub(crate) type Matrix = [[f32; 4]; 4];

/// A dispatch's jitter, in pixels of `render`, as the third row of a projection holds it.
pub(super) fn in_clip_space(jitter: [f32; 2], render: [u32; 2]) -> [f32; 2] {
    std::array::from_fn(|k| 2.0 * jitter[k] / render[k].max(1) as f32)
}

/// Whether two jitters in clip space are one frame's. Their signs are left out: the two need not count their axes
/// the same way.
pub(super) fn same_jitter(a: [f32; 2], b: [f32; 2]) -> bool {
    (0..2).all(|k| (a[k].abs() - b[k].abs()).abs() <= 2e-6)
}

/// How far, in parts of it, a scale of the title's may lie from ours: more than the two aspects
/// differ by, less than a change of the field of view that could be seen.
const APART: f32 = 0.005;

fn parse(value: Option<&str>) -> Result<bool, &str> {
    match value.unwrap_or("").trim() {
        "" | "0" | "off" => Ok(false),
        "1" | "on" | "title" => Ok(true),
        other => Err(other),
    }
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var(SWITCH).ok();
        parse(value.as_deref()).unwrap_or_else(|v| {
            tracing::warn!("{SWITCH}: \"{v}\" is none of title, 1, 0: NOTHING CHANGED");
            false
        })
    })
}

/// The matrix without its jitter, or `None` where it is no perspective one of row vectors.
pub(super) fn unjittered(mut m: Matrix) -> Option<Matrix> {
    (m[2][0], m[2][1]) = (0.0, 0.0);
    let zero = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 2), (1, 3), (3, 0), (3, 1), (3, 3)];
    let fits = m.iter().flatten().all(|v| v.is_finite())
        && zero.iter().all(|&(r, c)| m[r][c] == 0.0)
        && m[0][0] > 0.0
        && m[1][1] > 0.0
        && m[2][3] == -1.0
        && m[3][2] != 0.0;
    fits.then_some(m)
}

/// The near and the far plane of a matrix [`unjittered`] took.
fn planes_of(m: &Matrix) -> [f32; 2] {
    let (a, b) = (m[2][2], m[3][2]);
    let (p, q) = (b / a, b / (1.0 + a));
    [p.min(q), p.max(q)]
}

/// The title's matrix where it can stand in for `ours`, or why not.
pub(super) fn choose(title: Option<Matrix>, ours: Option<Matrix>, depth_inverted: bool) -> Result<Matrix, &'static str> {
    let title = title.ok_or("the camera's constants hold no projection, or there is no camera")?;
    if (title[3][2] > 0.0) != depth_inverted {
        return Err("its depth runs the other way than the dispatch's");
    }
    if let Some(ours) = ours {
        let near = |k: usize| (title[k][k] / ours[k][k] - 1.0).abs() <= APART;
        if !(near(0) && near(1)) {
            return Err("its field of view is not the dispatch's");
        }
    }
    Ok(title)
}

/// `ours` with the aspect of the title's, where the title's itself is of another field of view.
fn with_aspect_of(title: Option<Matrix>, ours: Option<Matrix>) -> Option<Matrix> {
    let (mut m, title) = (ours?, title?);
    let wide = m[1][1] * (title[0][0] / title[1][1]);
    // (the two aspects differ by less: what differs by more is another picture's)
    if (wide / m[0][0] - 1.0).abs() <= APART {
        m[0][0] = wide;
    }
    Some(m)
}

/// How many dispatches ago the jitter was the one of the constants, by the places in clip space of the last few
/// dispatches, the newest first.
fn frames_old(held: [f32; 2], dispatches: &[[f32; 2]]) -> Option<usize> {
    dispatches.iter().position(|d| same_jitter(*d, held))
}

const REMEMBERED: usize = 4;
/// Dispatches after which the count is said.
const COUNTED: u32 = 600;

/// Counts how old the constants are, and says it now and then.
fn count_age(held: Option<[f32; 2]>, jitter: [f32; 2], render: [u32; 2]) {
    static AGES: Mutex<([[f32; 2]; REMEMBERED], [u32; REMEMBERED + 1], u32)> = Mutex::new(([[f32::NAN; 2]; REMEMBERED], [0; REMEMBERED + 1], 0));
    let mut ages = AGES.lock().unwrap_or_else(|e| e.into_inner());
    let (last, counts, said) = &mut *ages;
    last.rotate_right(1);
    last[0] = in_clip_space(jitter, render);
    counts[held.and_then(|h| frames_old(h, last)).unwrap_or(REMEMBERED)] += 1;
    if counts.iter().sum::<u32>() >= COUNTED {
        if *said < 8 {
            tracing::info!(
                by_frames = ?&counts[..REMEMBERED],
                no_such_jitter = counts[REMEMBERED],
                "{SWITCH}: how many frames old the camera was that Ray Reconstruction got, 0 first, of {COUNTED} dispatches"
            );
        }
        *said += 1;
        *counts = [0; REMEMBERED + 1];
    }
}

/// The matrix to give: `ours`, or with the switch the title's. `jitter` is the dispatch's, in pixels of `render`.
pub(crate) fn handed(
    view: Option<View>,
    ours: Option<Matrix>,
    planes: [f32; 2],
    depth_inverted: bool,
    jitter: [f32; 2],
    render: [u32; 2],
) -> Option<Matrix> {
    if !on() {
        return ours;
    }
    count_age(view.map(|v| v.jitter), jitter, render);
    let title = view.and_then(|v| v.projection);
    let chosen = choose(title, ours, depth_inverted);
    static LAST: AtomicU8 = AtomicU8::new(0);
    static LINES: AtomicU32 = AtomicU32::new(0);
    let state = 1 + u8::from(chosen.is_ok());
    if LAST.swap(state, Relaxed) != state && LINES.fetch_add(1, Relaxed) < 12 {
        let title_planes = title.as_ref().map(planes_of);
        match &chosen {
            Ok(m) => tracing::info!(
                title = ?[m[0][0], m[1][1], m[2][2], m[3][2]],
                ours = ?ours.map(|o| [o[0][0], o[1][1], o[2][2], o[3][2]]),
                ?title_planes,
                dispatch_planes = ?planes,
                "{SWITCH}: CHANGED: Ray Reconstruction is given the title's own view-to-clip matrix"
            ),
            Err(why) => tracing::warn!(
                title = ?title.map(|m| [m[0][0], m[1][1]]),
                ours = ?ours.map(|o| [o[0][0], o[1][1]]),
                ?title_planes,
                dispatch_planes = ?planes,
                "{SWITCH}: NOTHING CHANGED but the aspect: {why}"
            ),
        }
    }
    chosen.map_or_else(|_| with_aspect_of(title, ours).or(ours), Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dlss::view_to_clip;

    /// As a run recorded them at 2288 x 960 for 3440 x 1440, jitter and all.
    const TITLE: Matrix =
        [[0.976741, 0.0, 0.0, 0.0], [0.0, 2.33333, 0.0, 0.0], [-0.000214, 0.000896, 5.00002e-6, -1.0], [0.0, 0.0, 0.05, 0.0]];

    fn ours() -> Matrix {
        view_to_clip([10_000.0, 0.05], 2.0 * (1.0f32 / 2.33333).atan(), 2288.0 / 960.0, true).unwrap()
    }

    #[test]
    fn switch_values() {
        assert_eq!([None, Some(""), Some("0"), Some("off")].map(parse), [Ok(false); 4]);
        assert_eq!([Some("title"), Some("1"), Some(" on ")].map(parse), [Ok(true); 3]);
        assert_eq!(parse(Some("ours")), Err("ours"));
        assert!(!on(), "off unless asked for");
        assert_eq!(handed(None, Some(ours()), [0.05, 10_000.0], true, [0.0; 2], [2288, 960]), Some(ours()), "and then ours goes as it is");
    }

    #[test]
    fn the_titles_matrix_goes_without_its_jitter() {
        let m = unjittered(TITLE).expect("a projection");
        assert_eq!(m[2], [0.0, 0.0, 5.00002e-6, -1.0]);
        assert_eq!((m[0], m[1], m[3]), (TITLE[0], TITLE[1], TITLE[3]));
        assert_eq!(choose(Some(m), Some(ours()), true), Ok(m));
        assert_eq!(choose(Some(m), None, true), Ok(m), "where the dispatch's planes make none");
        let off = ours()[0][0] / m[0][0] - 1.0;
        assert!((0.0020..0.0026).contains(&off), "the two aspects, {off}");
        let [near, far] = planes_of(&m);
        assert!((near - 0.05).abs() < 1e-4 && (far - 10_000.0).abs() < 5.0, "{near} {far}");
        let [near, far] = planes_of(&view_to_clip([0.1, 100.0], 1.0, 1.5, false).unwrap());
        assert!((near - 0.1).abs() < 1e-4 && (far - 100.0).abs() < 0.1, "{near} {far}");
    }

    /// Through a zoom the horizontal scale stays the title's: no step where its matrix is refused.
    #[test]
    fn a_zoom_does_not_change_the_aspect() {
        let title = unjittered(TITLE).unwrap();
        let aspect = |m: Matrix| m[1][1] / m[0][0];
        let mut zoomed = ours();
        zoomed[0][0] *= 1.3;
        zoomed[1][1] *= 1.3;
        assert!(choose(Some(title), Some(zoomed), true).is_err());
        let given = with_aspect_of(Some(title), Some(zoomed)).unwrap();
        assert!((aspect(given) / aspect(title) - 1.0).abs() < 1e-6, "{}", aspect(given));
        assert!((aspect(zoomed) / aspect(title) - 1.0).abs() > 0.002, "and without it there was one");
        assert_eq!((given[1], given[2], given[3]), (zoomed[1], zoomed[2], zoomed[3]), "the field of view stays the dispatch's");
        // Another picture's camera lends nothing.
        let mut square = title;
        square[0][0] = square[1][1];
        assert_eq!(with_aspect_of(Some(square), Some(zoomed)), Some(zoomed));
        assert_eq!(with_aspect_of(None, Some(zoomed)), None);
    }

    /// The jitter names the frame the constants are of, whichever way the axes run.
    #[test]
    fn the_jitter_tells_the_constants_age() {
        let dispatches = [[0.000214, -0.000896], [0.0004, 0.0002], [-0.0001, 0.00033]];
        assert_eq!(frames_old([TITLE[2][0], TITLE[2][1]], &dispatches), Some(0));
        assert_eq!(frames_old([0.0004, -0.0002], &dispatches), Some(1));
        assert_eq!(frames_old([0.0002, 0.0004], &dispatches), None, "the axes changed over");
        assert_eq!(frames_old([0.0004, 0.0002], &[[f32::NAN; 2]]), None);
    }

    /// What must not be handed on.
    #[test]
    fn another_camera_or_another_matrix_is_refused() {
        let m = unjittered(TITLE).unwrap();
        let turned: Matrix = std::array::from_fn(|r| std::array::from_fn(|c| TITLE[c][r]));
        assert_eq!(unjittered(turned), None, "column vectors");
        assert_eq!(unjittered([[0.0; 4]; 4]), None);
        let mut nan = TITLE;
        nan[0][0] = f32::NAN;
        assert_eq!(unjittered(nan), None);
        assert!(choose(Some(m), Some(ours()), false).is_err(), "depth the other way");
        let mut zoomed = ours();
        zoomed[1][1] *= 1.02;
        assert!(choose(Some(m), Some(zoomed), true).is_err(), "a field of view 2 % off");
        assert!(choose(None, Some(ours()), true).is_err());
    }
}
