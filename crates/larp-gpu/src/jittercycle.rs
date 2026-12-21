//! RT-SHIMMER-2 (`LARP_JITTER_CYCLE`): the count of jitter places the title is told a cycle has,
//! where DLSS answers its FidelityFX queries (`crate::dlss::query`), and the watch of the jitter the
//! upscaler's dispatch then has.
//!
//! FidelityFX's count is 8 times the ratio of pixel areas: 18 at quality. The title's own sampling
//! runs on orders of 8, 16 and 32 frames (the blue-noise layers of its final gather and ambient
//! occlusion, `crate::noiselayer`; its screen probes, `crate::frameword`). 18 shares only 2 with
//! them, so a pixel's pair of jitter place and noise layer comes back every 72 frames (288 with the
//! probes' 32), and the difference lies at 72 and 36 frames, slower than any history averages
//! (measured in n36, n39 and n23). A cycle of 8 or 16 places comes back with those orders every 8 or
//! 16 frames.
//!
//! - `<n>` (1 to [`MOST`]): the title is told `n` places, whatever the sizes.
//! - `watch`: the title is told what it is told without the switch; only the log below.
//!
//! The title asks the count once, at its start (n43: at present 1620; n46: at 2446, never again),
//! and it does not ask each frame's place (n46: no such query in a minute of play): it makes its
//! places itself. So the count acts for a whole run and only if the title makes its places by it,
//! and there are no turns within a run: the place is not ours to give, and a jitter put into the
//! dispatch alone would not be the one the frame was drawn with.
//!
//! The proof is therefore the jitter in the upscaler's dispatch. With the switch on, the log says
//! after [`REPORTS`] dispatches (and again from the start after the last of them) after how many
//! dispatches that jitter repeats: `CHANGED` when that is the count the title was told or when it
//! does not repeat at all in more than twice the count without the switch (n49: told 1024, the
//! title's own series, steps of about +0.2451 and -0.5698 a frame, did not come back in 2304),
//! `NOTHING CHANGED` when it is the count without the switch, with the last jitter, its present and
//! which of Halton's places it is, and once the cycle's places in order (a recording's frames are
//! laid against the places by these). It also says if the title does ask a place. Off, every answer
//! is as it was and nothing is kept. No shader changes.
//!
//! The series may break once (the title starts it anew, as at a load). The repeat is therefore that
//! of the dispatches since the last break, if those are at least half of the ones counted, and the
//! log says from which on. (pc5-r111vram, true native, told 32: a break within the first 40 of 2304
//! dispatches, and every report of that count said "does not repeat", though dispatches 64, 512 and
//! 2304 had the same jitter to the bit: the title did keep the 32 places.)

use std::sync::atomic::{AtomicI32, Ordering::Relaxed};
use std::sync::{Mutex, Once, OnceLock};

/// The switch's name.
pub(crate) const SWITCH: &str = "LARP_JITTER_CYCLE";

/// The most places taken (as `LARP_RR_JITTER_PHASES`).
const MOST: i32 = 1024;

/// The counts of dispatches after which the repeat is said; after the last the count starts again.
/// The last holds a cycle of [`MOST`] places twice.
const REPORTS: [usize; 3] = [64, 512, 2304];

/// The longest cycle whose places are written out.
const WRITTEN: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    Watch,
    Exact(i32),
}

/// Unset, blank, `0` and `off` are off; another value is refused (its trimmed text).
fn parse(value: Option<&str>) -> Result<Mode, &str> {
    let v = value.unwrap_or("").trim();
    match v {
        "" | "0" | "off" => Ok(Mode::Off),
        "watch" => Ok(Mode::Watch),
        _ => v
            .parse()
            .ok()
            .filter(|n| (1..=MOST).contains(n))
            .map(Mode::Exact)
            .ok_or(v),
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var(SWITCH).ok();
        parse(value.as_deref()).unwrap_or_else(|v| {
            tracing::warn!(
                "{SWITCH}=\"{v}\" is no count from 1 to {MOST} and not \"watch\" (there are no turns within a run: the \
                 title asks the count once): the jitter cycle stays as it is and is not watched"
            );
            Mode::Off
        })
    })
}

/// The count the title is told, `own` being the count without the switch.
fn told(mode: Mode, own: i32) -> i32 {
    match mode {
        Mode::Exact(n) => n,
        Mode::Off | Mode::Watch => own,
    }
}

/// The count last told, and the count without the switch then.
static TOLD: AtomicI32 = AtomicI32::new(0);
static OWN: AtomicI32 = AtomicI32::new(0);

/// The count of places to answer the title's query with, `own` being the answer without the switch.
pub(crate) fn answer(own: i32) -> i32 {
    let mode = mode();
    if mode == Mode::Off {
        return own;
    }
    let present = crate::queue::presented();
    let count = told(mode, own);
    OWN.store(own, Relaxed);
    if TOLD.swap(count, Relaxed) != count {
        tracing::info!(
            "{SWITCH}: from present {present} the title is told a jitter cycle of {count} places (without the switch: {own})"
        );
    }
    if mode == Mode::Exact(own) {
        static SAME: Once = Once::new();
        SAME.call_once(|| {
            tracing::warn!("{SWITCH}: {count} places is the count without the switch: NOTHING CHANGED by it, the watch runs");
        });
    }
    count
}

/// The title asks a frame's jitter place: its `index` of a cycle of `count` (n46 had no such query).
pub(crate) fn asked(index: i32, count: i32) {
    if mode() == Mode::Off {
        return;
    }
    static SAID: Once = Once::new();
    SAID.call_once(|| {
        let present = crate::queue::presented();
        tracing::info!(
            "{SWITCH}: at present {present} the title asks a jitter place: its index {index} of a cycle of {count} \
             places (said once)"
        );
    });
}

fn same(a: [f32; 2], b: [f32; 2]) -> bool {
    (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6
}

/// After how many dispatches the jitters come back, and from which of them on: the least count by
/// which every one from there equals the one that many later, seen at least twice over and in at
/// least half of the dispatches; none if there is no such count.
fn repeat(jitters: &[[f32; 2]]) -> Option<(usize, usize)> {
    let count = jitters.len();
    (1..=count / 2).find_map(|by| {
        let from = (0..count - by)
            .rev()
            .find(|&at| !same(jitters[at], jitters[at + by]))
            .map_or(0, |broken| broken + 1);
        let steady = count - from;
        (steady >= 2 * by && 2 * steady >= count).then_some((by, from))
    })
}

/// Which of Halton's first places (bases 2 and 3, less a half: FidelityFX's) has this jitter.
fn halton_place(jitter: [f32; 2]) -> Option<i32> {
    (0..=4096).find(|&i| {
        same(
            [
                crate::dlss::halton(i, 2) - 0.5,
                crate::dlss::halton(i, 3) - 0.5,
            ],
            jitter,
        )
    })
}

/// What a count of dispatches says of the switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    /// The switch changes nothing by itself (`watch`, or the count without it).
    Watched,
    /// The jitter repeats after the count the title was told.
    Changed,
    /// No repeat in more dispatches than twice the count without the switch: not that cycle, and
    /// longer than half of what was seen, or no cycle at all.
    Longer,
    /// The jitter repeats after the count without the switch.
    Unchanged,
    /// Another repeat, or none where a told count below the one without the switch had shown.
    Other,
    /// Too few dispatches to tell.
    Open,
}

fn verdict(mode: Mode, own: i32, repeat: Option<usize>, seen: usize) -> Verdict {
    let Mode::Exact(n) = mode else {
        return Verdict::Watched;
    };
    if n == own {
        return Verdict::Watched;
    }
    let (n, own) = (
        usize::try_from(n).unwrap_or(0),
        usize::try_from(own).unwrap_or(0),
    );
    match repeat {
        Some(by) if by == n => Verdict::Changed,
        Some(by) if by == own => Verdict::Unchanged,
        Some(_) => Verdict::Other,
        // A shorter cycle than without the switch was told and neither shows.
        None if n < own && seen >= 2 * own => Verdict::Other,
        // Not the cycle without the switch; the title's series need not come back after the count
        // told (n49: told 1024, no repeat in 2304 dispatches).
        None if seen >= 2 * own => Verdict::Longer,
        None => Verdict::Open,
    }
}

/// The jitters of the dispatches since the count began, and its first present.
struct Seen {
    jitters: Vec<[f32; 2]>,
    from: u64,
    cycle_said: bool,
}

static SEEN: Mutex<Seen> = Mutex::new(Seen {
    jitters: Vec::new(),
    from: 0,
    cycle_said: false,
});

fn written(jitters: &[[f32; 2]]) -> String {
    jitters
        .iter()
        .map(|j| format!("({:.4} {:.4})", j[0], j[1]))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The upscaler's dispatch has `jitter`, as the title wrote it.
pub(crate) fn dispatched(jitter: [f32; 2]) {
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    let present = crate::queue::presented();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.jitters.is_empty() {
        seen.from = present;
    }
    seen.jitters.push(jitter);
    let count = seen.jitters.len();
    if !REPORTS.contains(&count) {
        return;
    }
    let (told, own, from) = (TOLD.load(Relaxed), OWN.load(Relaxed), seen.from);
    let repeat = repeat(&seen.jitters);
    let how = match repeat {
        Some((by, 0)) => format!("repeats after {by} dispatches"),
        Some((by, from)) => format!(
            "repeats after {by} dispatches since dispatch {} of these, where the series broke",
            from + 1
        ),
        None => format!(
            "does not repeat within {count} dispatches (a cycle is longer than {}, or the series broke on the way)",
            count / 2
        ),
    };
    let repeat = repeat.map(|(by, _)| by);
    let place = match halton_place(jitter) {
        Some(i) => format!("Halton's place {i} (bases 2 and 3, less a half)"),
        None => "none of Halton's first 4096 places (bases 2 and 3, less a half)".to_owned(),
    };
    let rest = format!(
        "the jitter in the upscaler's dispatch {how} (presents {from} to {present}, {count} dispatches; the title was \
         told {told} places, without the switch {own}); the last, at present {present}, is {} {} = {place}",
        jitter[0], jitter[1]
    );
    match verdict(mode, own, repeat, count) {
        Verdict::Watched => tracing::info!("{SWITCH}: watched, the switch changes nothing: {rest}"),
        Verdict::Changed => tracing::info!("{SWITCH}: CHANGED: {rest}"),
        Verdict::Longer => {
            tracing::info!(
                "{SWITCH}: CHANGED (not the cycle without the switch; no repeat in what was seen): {rest}"
            )
        }
        Verdict::Unchanged => {
            tracing::error!(
                "{SWITCH}: NOTHING CHANGED: {rest}: the title makes its places without the count it was told, this run does not test the switch"
            );
        }
        Verdict::Other => tracing::warn!(
            "{SWITCH}: NEITHER the count told nor the count without the switch: {rest}"
        ),
        Verdict::Open => tracing::info!("{SWITCH}: not yet told apart: {rest}"),
    }
    if !seen.cycle_said {
        let places = match repeat {
            Some(by) if by <= WRITTEN => Some((
                "the cycle's places in order, the last being that of the last dispatch",
                by,
            )),
            None if count == REPORTS[0] => Some(("the last places in order", 24)),
            _ => None,
        };
        if let Some((what, last)) = places {
            seen.cycle_said = repeat.is_some();
            tracing::info!(
                "{SWITCH}: {what} (present {present}): {}",
                written(&seen.jitters[count - last..])
            );
        }
    }
    if count == REPORTS[REPORTS.len() - 1] {
        seen.jitters.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_values() {
        for off in [None, Some(""), Some(" 0 "), Some("off")] {
            assert_eq!(parse(off), Ok(Mode::Off));
        }
        assert_eq!(parse(Some("8")), Ok(Mode::Exact(8)));
        assert_eq!(parse(Some(" 16 \r\n")), Ok(Mode::Exact(16)));
        assert_eq!(parse(Some("1024")), Ok(Mode::Exact(MOST)));
        assert_eq!(parse(Some(" watch ")), Ok(Mode::Watch));
        for refused in ["1025", "-8", "on", "alternate", "alternate-8", "8.0"] {
            assert_eq!(parse(Some(refused)), Err(refused));
        }
    }

    /// Off, every answer is the title's own (the test process has the switch unset), and nothing is
    /// kept; a count is told whatever the sizes, the watch tells the title's own.
    #[test]
    fn off_answers_as_before() {
        for own in [8, 18, 23, 32, 71] {
            assert_eq!(
                [
                    told(Mode::Off, own),
                    told(Mode::Watch, own),
                    told(Mode::Exact(16), own)
                ],
                [own, own, 16]
            );
        }
        if std::env::var_os(SWITCH).is_none() {
            assert!([8, 18, 23, 32].iter().all(|&own| answer(own) == own));
            asked(5, 18);
            dispatched([0.125, 0.25]);
            assert_eq!((TOLD.load(Relaxed), OWN.load(Relaxed)), (0, 0));
            assert!(SEEN.lock().unwrap().jitters.is_empty());
        }
    }

    /// The pair of jitter place and noise layer comes back with the title's orders of 8, 16 and 32
    /// frames as soon as these do, with 8 or 16 places; with FidelityFX's 18 only after 72, 144 and
    /// 288 frames.
    #[test]
    fn a_cycle_of_8_or_16_fits_the_titles_orders() {
        let back = |places: u64, order: u64| {
            (1..=4096u64)
                .find(|p| p % places == 0 && p % order == 0)
                .unwrap()
        };
        assert_eq!([8, 16, 32].map(|order| back(18, order)), [72, 144, 288]);
        assert_eq!([8, 16, 32].map(|order| back(16, order)), [16, 16, 32]);
        assert_eq!([8, 16, 32].map(|order| back(8, order)), [8, 16, 32]);
    }

    /// FidelityFX's places of a cycle of `count`, `dispatches` of them from the index `from`.
    fn places(count: i32, from: i32, dispatches: i32) -> Vec<[f32; 2]> {
        (from..from + dispatches)
            .map(|index| index.rem_euclid(count) + 1)
            .map(|i| {
                [
                    crate::dlss::halton(i, 2) - 0.5,
                    crate::dlss::halton(i, 3) - 0.5,
                ]
            })
            .collect()
    }

    /// The repeat of a run of jitters is the cycle's count once the cycle is in it twice, wherever
    /// the run begins; a run within one cycle has none; a jitter that stands still repeats after one.
    #[test]
    fn the_repeat_is_the_cycles_count() {
        for (count, from) in [(18, 0), (18, 7), (8, 3), (16, 0), (32, 31)] {
            let by = usize::try_from(count).unwrap();
            assert_eq!(
                repeat(&places(count, from, 64)),
                Some((by, 0)),
                "{count} from {from}"
            );
            assert_eq!(
                repeat(&places(count, from, 2 * count)),
                Some((by, 0)),
                "{count} from {from}, twice"
            );
            assert_eq!(
                repeat(&places(count, from, 2 * count - 1)),
                None,
                "{count} from {from}, short of twice"
            );
        }
        assert_eq!(repeat(&places(1024, 5, 512)), None);
        assert_eq!(repeat(&places(1024, 5, 2304)), Some((1024, 0)));
        assert_eq!(repeat(&[[0.25, -0.125]; 64]), Some((1, 0)));
        assert_eq!(repeat(&[]), None);
        // One place of a cycle that goes wrong breaks the repeat: it is not taken for the cycle.
        let mut wrong = places(18, 0, 64);
        wrong[40] = [0.0, 0.0];
        assert_eq!(repeat(&wrong), None);
    }

    /// pc5-r111vram at true native: told 32 (without the switch 8), the series broke within the first
    /// dispatches and kept its 32 places from there. That is the cycle told, not "no repeat".
    #[test]
    fn a_break_at_the_start_does_not_hide_the_cycle() {
        let whole = |j: &[[f32; 2]]| {
            (1..=j.len() / 2).find(|&by| (0..j.len() - by).all(|at| same(j[at], j[at + by])))
        };
        let own = crate::dlss::native_phase_count();
        assert_eq!((own, told(Mode::Exact(32), own)), (8, 32), "the count told at native is the switch's");
        for seen in [512i32, 2304] {
            let mut run = places(32, 5, 37);
            run.extend(places(32, 0, seen - 37));
            assert_eq!(whole(&run), None, "the rule before: one break hides the cycle for the whole count");
            let (by, from) = repeat(&run).expect("the cycle since the break");
            assert_eq!((by, from), (32, 37), "{seen}");
            let seen = usize::try_from(seen).unwrap();
            assert_eq!(verdict(Mode::Exact(32), own, Some(by), seen), Verdict::Changed);
        }
        // A break in the last half leaves too little to say it.
        let mut late = places(32, 0, 300);
        late.extend(places(32, 9, 212));
        assert_eq!(repeat(&late), None);
        // And a series with no cycle has none.
        let free: Vec<[f32; 2]> = places(1024, 0, 512);
        assert_eq!(repeat(&free), None);
    }

    /// A jitter is known as Halton's place, from the index 0 FidelityFX never gives.
    #[test]
    fn a_jitter_is_halton_s_place() {
        assert_eq!(halton_place([-0.5, -0.5]), Some(0));
        assert_eq!(halton_place([0.0, 1.0 / 3.0 - 0.5]), Some(1));
        for i in [2, 9, 16, 18, 19, 1024] {
            assert_eq!(
                halton_place([
                    crate::dlss::halton(i, 2) - 0.5,
                    crate::dlss::halton(i, 3) - 0.5
                ]),
                Some(i)
            );
        }
        assert_eq!(halton_place([0.3, 0.3]), None);
        assert!(!same([f32::NAN; 2], [f32::NAN; 2]));
    }

    /// What the log is to say of a run.
    #[test]
    fn a_run_is_told_apart() {
        let exact = Mode::Exact(1024);
        assert_eq!(verdict(Mode::Watch, 18, Some(18), 64), Verdict::Watched);
        assert_eq!(verdict(Mode::Exact(18), 18, Some(18), 64), Verdict::Watched);
        assert_eq!(verdict(exact, 18, Some(18), 64), Verdict::Unchanged);
        assert_eq!(verdict(exact, 18, None, 64), Verdict::Longer);
        assert_eq!(verdict(exact, 18, None, 512), Verdict::Longer);
        assert_eq!(verdict(exact, 18, Some(1024), 2304), Verdict::Changed);
        assert_eq!(verdict(exact, 18, None, 2304), Verdict::Longer);
        assert_eq!(verdict(exact, 18, None, 35), Verdict::Open);
        assert_eq!(verdict(exact, 18, Some(16), 64), Verdict::Other);
        assert_eq!(verdict(Mode::Exact(8), 18, Some(8), 64), Verdict::Changed);
        assert_eq!(
            verdict(Mode::Exact(8), 18, Some(18), 64),
            Verdict::Unchanged
        );
        assert_eq!(verdict(Mode::Exact(8), 18, None, 64), Verdict::Other);
        assert_eq!(verdict(Mode::Exact(32), 18, None, 35), Verdict::Open);
    }
}
