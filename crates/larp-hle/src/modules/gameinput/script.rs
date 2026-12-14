//! Scripted gamepad input, `LARP_INPUT_SCRIPT=<path>`: timed steps that
//! press host pad slot 0's buttons, sticks and triggers, for runs nobody
//! plays. Slot 0 is then always connected: the script's state on top of the
//! host pad there (buttons added, a stick or trigger the script sets taking
//! its value), or the script's alone with none there. The steps run in the
//! poll thread, so a reading is made per change of the merged state.
//!
//! One step a line, `#` starts a comment:
//!
//! ```text
//! <when> <what>
//! <when>: <seconds>s since the process started | f<frame> (frames begun)
//!         | w<seconds>s since the world's first frame (below)
//! <what>: press <button> [<ms>]   down, held <ms> (150), up
//!         down <button> | up <button>
//!         stick <l|r> <x> <y>     -1 to 1, up positive; held until the
//!                                 next; 0 0 hands it back to the host
//!         trigger <l|r> <v>       0 to 1; 0 hands it back to the host
//!         mark <n>                no input: logs `input script: mark <n>`
//!                                 with the time and the player's seat (a
//!                                 point a run's numbers are cut at)
//! ```
//!
//! Buttons: A, B, X, Y, MENU, VIEW, UP, DOWN, LEFT, RIGHT, LEFT_SHOULDER,
//! RIGHT_SHOULDER, LEFT_STICK, RIGHT_STICK (any case). Each step happens
//! once, at the first poll at or after its moment; steps due at the same
//! poll happen in file order. A bad line refuses the whole script.
//!
//! The clocks: `<seconds>s` counts from the creation of the process (its
//! time from the kernel, so the time before the poll thread starts counts
//! too), `f<frame>` from the title's first frame wait; both run through the
//! menus, their input hold while pipelines are made and the load, which
//! take from 40 s to minutes from run to run. `w<seconds>s` counts from the
//! world's first frame (`larp_gpu::capture::world_entered`: the first of 30
//! frames in a row that each ran 1,000 draws or more on the host, known
//! when the 30th is presented). In a script with a `w` step, the world's
//! coming ends the steps before it: those still to happen are dropped and
//! what the script holds is let go, so the `w` steps play from a pad at
//! rest as recorded (`LARP_INPUT_RECORD`, `record`). A script without one
//! plays as before.

use std::fmt;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, Source, UP, VIEW, X, Y,
};

pub(super) const BUTTONS: [(&str, u32); 14] = [
    ("A", A),
    ("B", B),
    ("X", X),
    ("Y", Y),
    ("MENU", MENU),
    ("VIEW", VIEW),
    ("UP", UP),
    ("DOWN", DOWN),
    ("LEFT", LEFT),
    ("RIGHT", RIGHT),
    ("LEFT_SHOULDER", LEFT_SHOULDER),
    ("RIGHT_SHOULDER", RIGHT_SHOULDER),
    ("LEFT_STICK", LEFT_STICK),
    ("RIGHT_STICK", RIGHT_STICK),
];

const PRESS: Duration = Duration::from_millis(150);

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum When {
    Seconds(Duration),
    Frame(u64),
    /// Since the world's first frame.
    World(Duration),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum What {
    Press(u32, Duration),
    Down(u32),
    Up(u32),
    /// Left (0) or right (1), x, y.
    Stick(usize, f32, f32),
    Trigger(usize, f32),
    Mark(u32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Step {
    pub(super) when: When,
    pub(super) what: What,
}

fn button_name(bit: u32) -> &'static str {
    BUTTONS.iter().find(|b| b.1 == bit).map_or("?", |b| b.0)
}

fn side_name(side: usize) -> &'static str {
    if side == 0 { "l" } else { "r" }
}

impl fmt::Display for What {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            What::Press(b, held) => write!(f, "press {} {} ms", button_name(b), held.as_millis()),
            What::Down(b) => write!(f, "down {}", button_name(b)),
            What::Up(b) => write!(f, "up {}", button_name(b)),
            What::Stick(s, x, y) => write!(f, "stick {} {x} {y}", side_name(s)),
            What::Trigger(s, v) => write!(f, "trigger {} {v}", side_name(s)),
            What::Mark(n) => write!(f, "mark {n}"),
        }
    }
}

fn when(word: &str) -> Result<When, String> {
    let seconds = |s: &str| {
        s.parse::<f64>()
            .ok()
            .filter(|s| *s >= 0.0)
            .and_then(|s| Duration::try_from_secs_f64(s).ok())
            .ok_or_else(|| format!("bad time `{word}`"))
    };
    if let Some(frame) = word.strip_prefix('f') {
        frame
            .parse()
            .map(When::Frame)
            .map_err(|_| format!("bad frame `{word}`"))
    } else if let Some(s) = word.strip_prefix('w').and_then(|w| w.strip_suffix('s')) {
        seconds(s).map(When::World)
    } else if let Some(s) = word.strip_suffix('s') {
        seconds(s).map(When::Seconds)
    } else {
        Err(format!("`{word}` is no time (`<seconds>s`, `f<frame>` or `w<seconds>s`)"))
    }
}

fn button(word: &str) -> Result<u32, String> {
    BUTTONS
        .iter()
        .find(|b| b.0.eq_ignore_ascii_case(word))
        .map(|b| b.1)
        .ok_or_else(|| format!("unknown button `{word}`"))
}

fn side(word: &str) -> Result<usize, String> {
    match word {
        "l" | "L" => Ok(0),
        "r" | "R" => Ok(1),
        _ => Err(format!("`{word}` is neither l nor r")),
    }
}

fn level(word: &str, low: f32) -> Result<f32, String> {
    word.parse::<f32>()
        .ok()
        .filter(|v| (low..=1.0).contains(v))
        .ok_or_else(|| format!("`{word}` is not a number from {low} to 1"))
}

fn what(words: &[&str]) -> Result<What, String> {
    Ok(match words {
        ["press", b] => What::Press(button(b)?, PRESS),
        ["press", b, ms] => {
            let ms = ms
                .parse::<u64>()
                .ok()
                .filter(|&ms| ms > 0)
                .ok_or_else(|| format!("`{ms}` is no hold in milliseconds"))?;
            What::Press(button(b)?, Duration::from_millis(ms))
        }
        ["down", b] => What::Down(button(b)?),
        ["up", b] => What::Up(button(b)?),
        ["stick", s, x, y] => What::Stick(side(s)?, level(x, -1.0)?, level(y, -1.0)?),
        ["trigger", s, v] => What::Trigger(side(s)?, level(v, 0.0)?),
        ["mark", n] => What::Mark(n.parse().map_err(|_| format!("`{n}` is no mark number"))?),
        _ => return Err("not a step (press, down, up, stick, trigger, mark)".into()),
    })
}

/// The steps of a script, or the first bad line (from 1) and what is wrong.
/// A UTF-8 byte order mark before the first line is skipped.
pub(super) fn parse(text: &str) -> Result<Vec<Step>, (usize, String)> {
    let mut steps = Vec::new();
    for (i, line) in text.trim_start_matches('\u{FEFF}').lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default();
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some((first, rest)) = words.split_first() else {
            continue;
        };
        let step = when(first).and_then(|when| what(rest).map(|what| Step { when, what }));
        steps.push(step.map_err(|e| (i + 1, e))?);
    }
    Ok(steps)
}

#[cfg(test)]
mod parse_tests {
    use super::{What, When, X, parse};
    use std::time::Duration;

    /// PowerShell 5's `-Encoding UTF8` and Notepad's "UTF-8 with BOM" start the file
    /// with a byte order mark; the first step is still read.
    #[test]
    fn a_byte_order_mark_does_not_refuse_the_script() {
        let steps = parse("\u{FEFF}1s press X\r\nf10 down X\r\n").expect("the script is read");
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].when, When::Seconds(Duration::from_secs(1)));
        assert_eq!(steps[0].what, What::Press(X, Duration::from_millis(150)));
        assert_eq!(steps[1].when, When::Frame(10));
        // A bad line is still named by its number.
        assert_eq!(parse("\u{FEFF}1s press X\nnope\n").unwrap_err().0, 2);
    }

    /// `mark <n>` is a step of its own; a mark without a number refuses the script.
    #[test]
    fn a_mark_is_read_with_its_number() {
        let steps = parse("w12s mark 1\n3s mark 40\n").expect("read");
        assert_eq!(steps[0].what, What::Mark(1));
        assert_eq!(steps[1].what, What::Mark(40));
        assert_eq!(steps[0].what.to_string(), "mark 1");
        assert!(parse("w1s mark\n").is_err());
        assert!(parse("w1s mark one\n").is_err());
    }

    /// `w<seconds>s` counts from the world; the two older clocks read as before.
    #[test]
    fn world_steps_are_read_and_old_times_keep_their_meaning() {
        let steps = parse("w2.5s down X\n2.5s down X\nf7 up X\nw0s up X\n").expect("read");
        let whens: Vec<When> = steps.iter().map(|s| s.when).collect();
        assert_eq!(
            whens,
            [
                When::World(Duration::from_millis(2500)),
                When::Seconds(Duration::from_millis(2500)),
                When::Frame(7),
                When::World(Duration::ZERO),
            ]
        );
        for bad in ["ws", "w-1s", "w2", "wxs", "w2ss"] {
            assert!(parse(&format!("{bad} down X")).is_err(), "`{bad}` was read");
        }
    }
}

/// The host's input with the script's pad on host slot 0.
pub(super) struct Scripted {
    pub(super) host: Box<dyn Source>,
    started: Instant,
    /// Steps still to happen, in file order.
    pending: Vec<Step>,
    buttons: u32,
    /// A press's release: when, and the button.
    releases: Vec<(Instant, u32)>,
    sticks: [Option<(f32, f32)>; 2],
    triggers: [Option<f32>; 2],
    /// The script has `w` steps: the world's coming ends the steps before it.
    world_steps: bool,
    /// When the world's first frame was presented, once this script has
    /// seen it (only for a script with `w` steps).
    world: Option<Instant>,
}

impl Scripted {
    pub(super) fn new(host: Box<dyn Source>, started: Instant, steps: Vec<Step>) -> Self {
        Scripted {
            host,
            started,
            world_steps: steps.iter().any(|s| matches!(s.when, When::World(_))),
            pending: steps,
            buttons: 0,
            releases: Vec::new(),
            sticks: [None; 2],
            triggers: [None; 2],
            world: None,
        }
    }

    /// More steps, their seconds counted from `now`, beside those still to happen.
    pub(super) fn add(&mut self, steps: Vec<Step>, now: Instant) {
        let since = now.saturating_duration_since(self.started);
        self.pending.extend(steps.into_iter().map(|s| match s.when {
            When::Seconds(at) => Step { when: When::Seconds(since + at), ..s },
            _ => s,
        }));
    }

    /// Drops the steps still to happen and lets go of what the script holds.
    pub(super) fn rest(&mut self) {
        self.pending.clear();
        self.releases.clear();
        self.buttons = 0;
        self.sticks = [None; 2];
        self.triggers = [None; 2];
    }

    /// Brings the script up to now.
    fn advance(&mut self) {
        self.advance_at(Instant::now(), larp_gpu::frame::current(), world());
    }

    /// Brings the script up to `now`, in frame `frame`, with the world's
    /// first frame presented at `world` (if yet): releases first, so a press
    /// made in this poll is seen down by at least one reading.
    fn advance_at(&mut self, now: Instant, frame: u64, world: Option<Instant>) {
        if self.world_steps
            && self.world.is_none()
            && let Some(world) = world
        {
            self.world = Some(world);
            let before = self.pending.len();
            self.pending.retain(|s| matches!(s.when, When::World(_)));
            self.buttons = 0;
            self.releases.clear();
            self.sticks = [None; 2];
            self.triggers = [None; 2];
            tracing::info!(
                process_age_s = format_args!("{:.1}", now.saturating_duration_since(self.started).as_secs_f64()),
                since_world_s = format_args!("{:.2}", now.saturating_duration_since(world).as_secs_f64()),
                dropped = before - self.pending.len(),
                "input script: the world; its `w` steps play from here, from a pad at rest, and the steps before it \
                 still to happen are dropped"
            );
        }
        let buttons = &mut self.buttons;
        self.releases.retain(|&(at, bit)| {
            let due = at <= now;
            if due {
                *buttons &= !bit;
            }
            !due
        });
        if self.pending.is_empty() {
            return;
        }
        let elapsed = now.saturating_duration_since(self.started);
        let since_world = self.world.map(|w| now.saturating_duration_since(w));
        let due = |s: &Step| match s.when {
            When::Seconds(at) => elapsed >= at,
            When::Frame(at) => frame >= at,
            When::World(at) => since_world.is_some_and(|since| since >= at),
        };
        let (due, left): (Vec<Step>, Vec<Step>) =
            std::mem::take(&mut self.pending).into_iter().partition(due);
        self.pending = left;
        for step in due {
            tracing::debug!(
                "input script: frame {frame}, {:.1} s: {}",
                elapsed.as_secs_f64(),
                step.what
            );
            // A button's latest step decides when it goes up: a release an
            // earlier press left pending is dropped.
            match step.what {
                What::Press(bit, held) => {
                    self.buttons |= bit;
                    self.releases.retain(|&(_, b)| b != bit);
                    self.releases.push((now + held, bit));
                }
                What::Down(bit) => {
                    self.buttons |= bit;
                    self.releases.retain(|&(_, b)| b != bit);
                }
                What::Up(bit) => {
                    self.buttons &= !bit;
                    self.releases.retain(|&(_, b)| b != bit);
                }
                What::Stick(s, x, y) => self.sticks[s] = (x != 0.0 || y != 0.0).then_some((x, y)),
                What::Trigger(s, v) => self.triggers[s] = (v != 0.0).then_some(v),
                What::Mark(n) => tracing::info!(
                    "input script: mark {n} at frame {frame}, {:.2} s after the process started{}; seat {:?}{}",
                    elapsed.as_secs_f64(),
                    since_world.map_or(String::new(), |w| format!(", {:.2} s after the world", w.as_secs_f64())),
                    crate::vehicle::seat(),
                    crate::vehicle::pose().map_or(String::new(), |p| format!(
                        "; at x {:.2} y {:.2} z {:.2} m, heading {:.1}",
                        p.x, p.y, p.z, p.heading
                    ))
                ),
            }
        }
    }

    /// The host pad with the script's state on top.
    fn over(&self, pad: PadState) -> PadState {
        let [(left_x, left_y), (right_x, right_y)] = [
            self.sticks[0].unwrap_or((pad.left_x, pad.left_y)),
            self.sticks[1].unwrap_or((pad.right_x, pad.right_y)),
        ];
        PadState {
            buttons: pad.buttons | self.buttons,
            left_trigger: self.triggers[0].unwrap_or(pad.left_trigger),
            right_trigger: self.triggers[1].unwrap_or(pad.right_trigger),
            left_x,
            left_y,
            right_x,
            right_y,
        }
    }
}

impl Source for Scripted {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        let host = self.host.pad(slot);
        if slot != 0 {
            return host;
        }
        self.advance();
        Some(self.over(host.unwrap_or_default()))
    }
    fn keys(&mut self) -> Vec<super::KeyState> {
        self.host.keys()
    }
    fn rumbler(&self) -> super::Rumbler {
        self.host.rumbler()
    }
}

/// When the process was created; the script's and the recorder's seconds
/// count from it. Read once: both clocks are the same instant.
pub(super) fn process_start() -> Instant {
    static START: OnceLock<Instant> = OnceLock::new();
    *START.get_or_init(read_process_start)
}

/// When the world's first frame was presented, once it has been.
pub(super) fn world() -> Option<Instant> {
    larp_gpu::capture::world_entered().map(|(_, at)| at)
}

fn read_process_start() -> Instant {
    use std::time::{SystemTime, UNIX_EPOCH};
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: our own process and four valid out pointers.
    let ok = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    };
    let now = Instant::now();
    // FILETIME: 100 ns units since 1601, 11,644,473,600 s before 1970.
    let created = (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime);
    let created = Duration::from_nanos(created.saturating_mul(100));
    let since_1601 = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        + Duration::from_secs(11_644_473_600);
    let start = since_1601
        .checked_sub(created)
        .filter(|_| ok != 0 && created != Duration::ZERO)
        .and_then(|age| now.checked_sub(age));
    match start {
        Some(start) => start,
        None => {
            tracing::warn!("input script: no process start time; seconds count from now");
            now
        }
    }
}

/// The host's input, with the script `LARP_INPUT_SCRIPT` names played on
/// slot 0; the host's alone when it is unset, unreadable or has a bad line.
pub(super) fn wrap(host: Box<dyn Source>) -> Box<dyn Source> {
    let Some(path) = std::env::var_os("LARP_INPUT_SCRIPT").filter(|p| !p.is_empty()) else {
        return host;
    };
    let path = std::path::PathBuf::from(path);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) => {
            tracing::warn!(path = %path.display(), %e, "input script: not read, none is played");
            return host;
        }
    };
    match parse(&text) {
        Ok(steps) => {
            let started = process_start();
            tracing::info!(
                path = %path.display(),
                steps = steps.len(),
                process_age_s = format_args!("{:.1}", started.elapsed().as_secs_f64()),
                "input script: played on pad slot 0, which is connected from now on"
            );
            Box::new(Scripted::new(host, started, steps))
        }
        Err((line, e)) => {
            tracing::warn!(path = %path.display(), line, "input script: refused, none is played: {e}");
            host
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoPad;

    impl Source for NoPad {
        fn pad(&mut self, _: usize) -> Option<PadState> {
            None
        }
        fn keys(&mut self) -> Vec<super::super::KeyState> {
            Vec::new()
        }
        fn rumbler(&self) -> super::super::Rumbler {
            Box::new(|_, _, _| {})
        }
    }

    fn scripted(text: &str) -> Scripted {
        Scripted::new(Box::new(NoPad), Instant::now(), parse(text).unwrap())
    }

    #[test]
    fn a_held_button_outlasts_an_earlier_press_of_it() {
        // `down` holds the button until an `up`: the release a `press` of the
        // same button left pending must not let it go.
        let mut s = scripted("0s press A 1\n0s down A\n");
        s.advance();
        std::thread::sleep(Duration::from_millis(20));
        s.advance();
        assert_eq!(s.buttons & A, A);

        // A second press holds the button for its own time from when it is made.
        let mut s = scripted("0s press B 1\n0s press B 10000\n");
        s.advance();
        std::thread::sleep(Duration::from_millis(20));
        s.advance();
        assert_eq!(s.buttons & B, B);
    }

    use super::super::record::{Changes, STEP, Stamp};

    const POLL_MS: u64 = 8;

    /// A played pad, polled every 8 ms from `from_ms` for `polls` polls: a
    /// held button (A, 0.1 s to 1.0 s, with X tapped for one poll), a sweep
    /// of the left stick from -1 to 1 (0.5 s to 1.5 s, then let go), a ramp
    /// of the right trigger (1.0 s to 1.8 s, held, let go at 2.0 s), and
    /// mouse look on the right stick (a turn that wobbles, then stops).
    fn played(t_ms: u64) -> PadState {
        let t = t_ms as f32 / 1000.0;
        let mut pad = PadState::default();
        if (0.1..1.0).contains(&t) {
            pad.buttons |= A;
        }
        if t_ms == 400 {
            pad.buttons |= X;
        }
        if (0.5..1.5).contains(&t) {
            pad.left_x = -1.0 + 2.0 * (t - 0.5);
            pad.left_y = 0.25 * (t - 0.5);
        }
        if (1.0..2.0).contains(&t) {
            pad.right_trigger = ((t - 1.0) / 0.8).min(1.0);
        }
        if (2.2..2.6).contains(&t) {
            let wobble = if (t_ms / POLL_MS) % 2 == 0 { 0.02 } else { -0.02 };
            pad.right_x = 0.6 + wobble;
            pad.right_y = -0.2;
        }
        pad
    }

    /// Records `pad` at the polls of `times`, each on the clock `stamp` gives.
    fn record(times: impl Iterator<Item = u64>, stamp: impl Fn(u64) -> Stamp, pad: impl Fn(u64) -> PadState) -> String {
        let mut changes = Changes::new();
        let mut out = String::new();
        for t in times {
            changes.feed(stamp(t), &pad(t), &mut out);
        }
        out
    }

    fn close(replayed: &PadState, played: &PadState) -> Result<(), String> {
        let slack = STEP + 0.0005;
        let pairs = [
            (replayed.left_x, played.left_x),
            (replayed.left_y, played.left_y),
            (replayed.right_x, played.right_x),
            (replayed.right_y, played.right_y),
            (replayed.left_trigger, played.left_trigger),
            (replayed.right_trigger, played.right_trigger),
        ];
        if replayed.buttons != played.buttons || pairs.iter().any(|(r, p)| (r - p).abs() > slack) {
            return Err(format!("replayed {replayed:?}, played {played:?}"));
        }
        Ok(())
    }

    /// Replays `text` at the polls of `times` (process clock from `base`),
    /// with the world presented at `world_ms` and seen from `seen_ms`;
    /// the first poll whose state is not close to `expected`.
    fn replay(
        text: &str,
        times: impl Iterator<Item = u64>,
        world: Option<(u64, u64)>,
        expected: impl Fn(u64) -> Option<PadState>,
    ) -> Result<(), String> {
        let base = Instant::now();
        let mut s = Scripted::new(Box::new(NoPad), base, parse(text).map_err(|e| format!("{e:?}"))?);
        for t in times {
            let world = world.filter(|&(_, seen)| t >= seen).map(|(at, _)| base + Duration::from_millis(at));
            s.advance_at(base + Duration::from_millis(t), 0, world);
            if let Some(expected) = expected(t) {
                close(&s.over(PadState::default()), &expected).map_err(|e| format!("at {t} ms: {e}"))?;
            }
        }
        Ok(())
    }

    /// A recording parses with the script's own parser and replays to the
    /// same pad at the same polls. Negative control: the recording with one
    /// line taken out (A's `up`) does not.
    #[test]
    fn a_recording_replays_to_the_same_pad_at_the_same_times() {
        let polls = || (0..400u64).map(|i| i * POLL_MS);
        let text = record(polls(), |t| Stamp::Start(Duration::from_millis(t)), played);
        // The wobble of the mouse look does not write a line a poll.
        let look = text.lines().filter(|l| l.contains("stick r")).count();
        assert!(look <= 3, "{look} lines for the mouse look:\n{text}");
        assert!(text.contains("0.400s down X") && text.contains("0.408s up X"), "{text}");
        replay(&text, polls(), None, |t| Some(played(t))).unwrap();

        let up_a = text.lines().find(|l| l.ends_with("up A")).expect("A goes up").to_owned();
        let planted = text.replace(&format!("{up_a}\n"), "");
        assert!(replay(&planted, polls(), None, |t| Some(played(t))).is_err(), "the planted fault was not caught");
    }

    /// A drive recorded after a 100 s load replays after a 40 s one: the
    /// world's steps line up with the world, the steps before it that the
    /// shorter load leaves unplayed are dropped, and what was held as the
    /// world came is held again.
    #[test]
    fn world_steps_line_up_with_the_world_however_long_the_load() {
        // Recorded: B pressed at 10 s and at 60 s; the world presented at
        // 100 s and seen 30 frames later; the right trigger held from 99 s.
        let (world, seen) = (100_000u64, 100_400u64);
        let recorded = |t: u64| {
            let mut pad = if t >= world { played(t - world) } else { PadState::default() };
            if (10_000..10_200).contains(&t) || (60_000..60_200).contains(&t) {
                pad.buttons |= B;
            }
            if (99_000..world + 1000).contains(&t) {
                pad.right_trigger = 1.0;
            }
            pad
        };
        let polls = |from: u64, to: u64| (from / POLL_MS..to / POLL_MS).map(|i| i * POLL_MS);
        let text = record(
            polls(0, world + 3200),
            |t| if t >= seen { Stamp::World(Duration::from_millis(t - world)) } else { Stamp::Start(Duration::from_millis(t)) },
            recorded,
        );
        assert!(text.contains("w0.400s trigger r 1"), "{text}");
        // Replayed: the world presented at 40 s, seen at 40.4 s.
        let (world2, seen2) = (40_000u64, 40_400u64);
        replay(&text, polls(0, world2 + 3200), Some((world2, seen2)), |t| {
            if t < 9_000 {
                Some(PadState::default())
            } else if (10_008..10_200).contains(&t) {
                Some(PadState { buttons: B, ..Default::default() })
            } else if (10_200..seen2).contains(&t) {
                Some(PadState::default())
            } else if (seen2..world2 + 3200).contains(&t) {
                Some(recorded(t - world2 + world))
            } else {
                None
            }
        })
        .unwrap();
        // The same recording on the process clock alone would be off by 60 s.
        let off = text.lines().filter(|l| !l.starts_with('#')).map(|l| l.trim_start_matches('w')).collect::<Vec<_>>().join("\n");
        assert!(
            replay(&off, polls(0, world2 + 3200), Some((world2, seen2)), |t| (seen2..world2 + 3200).contains(&t).then(|| recorded(t - world2 + world))).is_err(),
            "the control replayed too"
        );
    }
}
