//! The bench camera's keys and its menu, with `LARP_BENCH_CAM=1` only: F3 begins and ends the free
//! flight, F2 shows the menu ([`PAGES`]: the camera and the clock, the teleport, the live switches).
//!
//! Our older tree had one key for it, F5, and a menu window beside the game. F5 is taken here (it
//! switches the forced on-foot controls), as are F6 to F10. The rows ask the control port's own
//! commands (`crate::control::from_menu`), on a thread of their own, for some wait for the title; the
//! port itself need not be on. Drawn in the middle by `larp_gpu::overlay`, where the settings menu
//! (F10) is drawn too: that one comes first, and ours goes when it opens.
//!
//! While the menu shows the title is given no pad and no keys. The flight's keys and the mouse go on
//! moving the camera, so the picture can be looked at with the menu open.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use larp_gpu::overlay::{self, Band, Panel, Row, Span, Tone};

use super::{Wanted, fly, follow, nocine};
use crate::control::LiveSwitch;
use crate::settings::{BACK, CONFIRM, DOWN, LEFT, NEXT_PAGE, PREV_PAGE, RIGHT, Swallow, UP};
use crate::{benchworld, teleport, vehicle};

/// F3: the free flight; F2: the menu. No control of ours is on F1 to F4 unless `controls.ini` puts one
/// there, and F4 is half of Alt+F4.
const FLY_KEY: u8 = 0x72;
const MENU_KEY: u8 = 0x71;

const DIRECTIONS: u32 = UP | DOWN | LEFT | RIGHT;
/// A direction held repeats after this, then this often.
const REPEAT_AFTER: Duration = Duration::from_millis(350);
const REPEAT_EVERY: Duration = Duration::from_millis(90);
/// How often the open menu looks at the world again.
const LOOK_EVERY: Duration = Duration::from_millis(250);
/// How long a key's notice stands where the menu does not show.
const NOTICE: Duration = Duration::from_millis(2000);

const COLUMNS: u16 = 76;
const VISIBLE: usize = 14;
const LABEL_AT: u16 = 2;
const VALUE_AT: u16 = 40;
const ABOUT_ROWS: usize = 2;
const PAGES: [&str; 3] = ["Camera", "Teleport", "Switches"];
const CAMERA: usize = 0;
const TELEPORT: usize = 1;

/// The old menu's places, west of the city.
const PLACES: [[f32; 3]; 4] = [[-115.0, 3460.0, 4.2], [-74.0, 3598.0, 4.5], [102.0, 3568.0, 4.5], [152.0, 3382.0, 4.5]];
/// Its nudges, in metres.
const NUDGES: [(&str, [f32; 3]); 5] = [
    ("50 m north", [0.0, 50.0, 0.0]),
    ("50 m south", [0.0, -50.0, 0.0]),
    ("50 m east", [50.0, 0.0, 0.0]),
    ("50 m west", [-50.0, 0.0, 0.0]),
    ("25 m up", [0.0, 0.0, 25.0]),
];
const SCALES: [f64; 6] = [0.1, 0.25, 0.5, 0.75, 1.0, 2.0];

/// What a row asks for.
#[derive(Clone, Debug, PartialEq)]
enum Do {
    /// A line for the control port. A later one of the same kind takes the place of one that still
    /// waits; of no kind (empty) each is carried out.
    Port(&'static str, String),
    /// The player moved from where it stands when its turn comes.
    Nudge([f32; 3]),
    /// The player to the coordinates in the clipboard.
    Clipboard,
    /// Remember where the player stands.
    Save,
}

/// What the menu shows of the world; a page looks only at what it has rows for.
#[derive(Clone, Debug, PartialEq)]
struct Seen {
    mode: &'static str,
    follow: follow::Mode,
    consistent: fly::ConsistentMode,
    nocine: bool,
    /// The control port is on: the keep-alive's input goes through its pad.
    port: bool,
    /// Hour, minute, whether the clock stands.
    clock: Option<(u32, u32, bool)>,
    /// The weather as `crate::benchworld` says it, whether it is forced, and how many types there are.
    weather: Option<(String, bool)>,
    weathers: usize,
    scale: Option<f32>,
    /// Place and heading in degrees.
    player: Option<[f32; 4]>,
    camera: Option<[f64; 3]>,
    switches: Vec<LiveSwitch>,
}

impl Seen {
    const fn none() -> Seen {
        Seen {
            mode: "off",
            follow: follow::Mode::Off,
            consistent: fly::ConsistentMode::Off,
            nocine: false,
            port: false,
            clock: None,
            weather: None,
            weathers: 0,
            scale: None,
            player: None,
            camera: None,
            switches: Vec::new(),
        }
    }

    fn look(page: usize) -> Seen {
        let mut s = Seen { mode: super::mode(), ..Seen::none() };
        match page {
            CAMERA => {
                s.follow = follow::snapshot().config.mode;
                s.consistent = fly::consistent_mode();
                s.nocine = nocine::snapshot().0.on;
                s.port = super::ported::is_on();
                if let Some(w) = benchworld::state() {
                    s.clock = time_of(&w.clock).map(|(h, m)| (h, m, w.clock_stands));
                    s.weather = Some((w.weather, w.weather_forced));
                    s.weathers = benchworld::weathers();
                }
                s.scale = super::time_scale();
            }
            TELEPORT => {
                s.player = vehicle::pose().map(|p| [p.x, p.y, p.z, p.heading]);
                s.camera = fly::flying().then(fly::pose).flatten().map(|p| [p.x, p.y, p.z]);
            }
            _ => s.switches = crate::control::live_switches(),
        }
        s
    }
}

/// The hour and minute of the title's clock (`year-month-day HH:MM:SS`).
fn time_of(clock: &str) -> Option<(u32, u32)> {
    let (_, time) = clock.split_once(' ')?;
    let mut parts = time.split(':').map(|p| p.parse::<u32>().ok());
    Some((parts.next()??, parts.next()??))
}

/// A row: what it says, and what left, right and Enter ask for.
#[derive(Clone, Debug, Default, PartialEq)]
struct Line {
    label: String,
    value: String,
    left: Option<Do>,
    right: Option<Do>,
    enter: Option<Do>,
    about: String,
}

impl Line {
    /// A row of values that stand in a ring: left and right step, Enter steps on. `now`: where it
    /// stands; none: right begins with the first, left with the last.
    fn ring(label: &str, value: String, count: usize, now: Option<usize>, ask: impl Fn(usize) -> Do, about: &str) -> Line {
        if count == 0 {
            return Line { label: label.to_owned(), value, about: about.to_owned(), ..Line::default() };
        }
        let (before, after) = now.map_or((count - 1, 0), |at| ((at + count - 1) % count, (at + 1) % count));
        Line {
            label: label.to_owned(),
            value,
            left: Some(ask(before)),
            right: Some(ask(after)),
            enter: Some(ask(after)),
            about: about.to_owned(),
        }
    }

    fn act(label: String, value: String, act: Option<Do>, about: &str) -> Line {
        Line { label, value, enter: act, about: about.to_owned(), ..Line::default() }
    }
}

fn port(kind: &'static str, line: String) -> Do {
    Do::Port(kind, line)
}

fn camera_lines(s: &Seen) -> Vec<Line> {
    const MODES: [&str; 3] = ["off", "camhold", "freecam"];
    const FOLLOWS: [follow::Mode; 3] = [follow::Mode::Off, follow::Mode::Behind, follow::Mode::Ground];
    const FRAMES: [fly::ConsistentMode; 3] =
        [fly::ConsistentMode::Off, fly::ConsistentMode::On, fly::ConsistentMode::Near];
    let mut lines = vec![
        Line::ring(
            "Free camera (F3)",
            s.mode.to_owned(),
            MODES.len(),
            MODES.iter().position(|m| *m == s.mode),
            |i| match MODES[i] {
                "off" => port("", r#"{"cmd":"freecam","on":false}"#.to_owned()),
                mode => port("", format!(r#"{{"cmd":"{mode}","on":true}}"#)),
            },
            "freecam: W A S D, Space up, Ctrl down, Shift fast, the mouse looks. camhold: it stands still and the \
             keys move the player.",
        ),
        Line::ring(
            "Player follows the camera",
            s.follow.name().to_owned(),
            FOLLOWS.len(),
            FOLLOWS.iter().position(|m| *m == s.follow),
            |i| port("", format!(r#"{{"cmd":"follow","mode":"{}"}}"#, FOLLOWS[i].name())),
            "The title streams the world around the player: behind the camera, or on the ground below it.",
        ),
        Line::ring(
            "The title's camera goes with it",
            s.consistent.name().to_owned(),
            FRAMES.len(),
            FRAMES.iter().position(|m| *m == s.consistent),
            |i| port("", format!(r#"{{"cmd":"consistent","mode":"{}"}}"#, FRAMES[i].name())),
            "Culling, shadows and the field of view go by the free camera. near: not within 3.5 m of the player.",
        ),
        Line::ring(
            "Keep the idle camera away",
            match (s.nocine, s.port) {
                (true, false) => "on (needs LARP_CONTROL=1)",
                (true, true) => "on",
                (false, _) => "off",
            }
            .to_owned(),
            2,
            Some(usize::from(s.nocine)),
            |i| port("", format!(r#"{{"cmd":"nocine","on":{}}}"#, i == 1)),
            "A small pad input now and then while a camera is held.",
        ),
    ];
    const NO_CLOCK: &str = "The in-game clock is not known: not in play yet, or the log says why.";
    let Some((hour, minute, stands)) = s.clock else {
        lines.push(Line::act("Clock and weather".to_owned(), "-".to_owned(), None, NO_CLOCK));
        lines.extend(scale_line(s));
        return lines;
    };
    lines.push(Line::ring(
        "Clock",
        format!("{} {hour:02}:{minute:02}", if stands { "frozen at" } else { "runs," }),
        2,
        Some(usize::from(stands)),
        |i| port("time", format!(r#"{{"cmd":"clock","freeze":{}}}"#, i == 1)),
        "Frozen is the clock alone: clouds, wind, traffic and pedestrians go on.",
    ));
    let set = |minutes: u32| {
        let (h, m) = (minutes / 60 % 24, minutes % 60);
        port("time", format!(r#"{{"cmd":"clock","time":"{h:02}:{m:02}","freeze":{stands}}}"#))
    };
    let now = hour * 60 + minute;
    for (label, step) in [("Set the time by an hour", 60), ("Set the time by ten minutes", 10)] {
        // To the next whole step, so that the same presses lead to the same time.
        let after = (now / step + 1) * step;
        let before = now.div_ceil(step) * step + 24 * 60 - step;
        lines.push(Line {
            label: label.to_owned(),
            value: format!("{hour:02}:{minute:02}"),
            left: Some(set(before)),
            right: Some(set(after)),
            enter: Some(set(after)),
            about: "A frozen clock stays frozen there, a running one runs on from there.".to_owned(),
        });
    }
    for (label, at) in [("Early morning", 6), ("Noon", 12), ("Evening", 18), ("Night", 22)] {
        let about = "A frozen clock stays frozen there, a running one runs on from there.";
        lines.push(Line::act(label.to_owned(), format!("{at:02}:00"), Some(set(at * 60)), about));
    }
    if let Some((weather, forced)) = &s.weather {
        // `3 CLOUDS`, or `3 CLOUDS > 7 RAIN 40%`: the number of the one it goes to.
        let to = weather.split(" > ").last().and_then(|w| w.split(' ').next()).and_then(|n| n.parse::<usize>().ok());
        let at = if *forced { to.map(|n| n + 1) } else { Some(0) };
        lines.push(Line::ring(
            "Weather",
            format!("{weather}{}", if *forced { ", forced" } else { "" }),
            s.weathers + 1,
            at.filter(|at| *at <= s.weathers),
            |i| match i.checked_sub(1) {
                None => port("weather", r#"{"cmd":"clock","weather":"off"}"#.to_owned()),
                Some(n) => port("weather", format!(r#"{{"cmd":"clock","weather":"{n}"}}"#)),
            },
            "One type forced, or the title's own by date and time (the step before the first).",
        ));
    }
    lines.extend(scale_line(s));
    lines
}

fn scale_line(s: &Seen) -> Option<Line> {
    let scale = s.scale?;
    let near = |v: &f64| (f64::from(scale) - v).abs() < 1e-3;
    Some(Line::ring(
        "Time scale",
        format!("{scale:.2}"),
        SCALES.len(),
        SCALES.iter().position(near).or(Some(4)),
        |i| port("scale", format!(r#"{{"cmd":"time_scale","scale":{}}}"#, SCALES[i])),
        "The title's own time scale; 1 is as it is.",
    ))
}

/// The port's line that puts the player at a place.
fn go_line([x, y]: [f32; 2], z: Option<f32>, heading: f32) -> String {
    let z = z.map_or(String::new(), |z| format!(r#","z":{z}"#));
    format!(r#"{{"cmd":"teleport","x":{x},"y":{y}{z},"heading":{heading}}}"#)
}

fn go(to: [f32; 2], z: Option<f32>, heading: f32) -> Do {
    port("", go_line(to, z, heading))
}

fn teleport_lines(s: &Seen, saved: Option<[f32; 4]>) -> Vec<Line> {
    let heading = s.player.map_or(0.0, |p| p[3]);
    let place = |p: [f32; 3]| format!("{:.1}, {:.1}, {:.1}", p[0], p[1], p[2]);
    const ON_FOOT: &str = "The player must be on foot and in the world. The title saves its place: use a copy of a save.";
    let mut lines = vec![
        Line::act(
            "Remember this place".to_owned(),
            s.player.map_or("no player yet".to_owned(), |[x, y, z, _]| place([x, y, z])),
            s.player.map(|_| Do::Save),
            "Where the player stands now, for this run.",
        ),
        Line::act(
            "To the remembered place".to_owned(),
            saved.map_or("none yet".to_owned(), |[x, y, z, _]| place([x, y, z])),
            saved.map(|[x, y, z, h]| go([x, y], Some(z), h)),
            ON_FOOT,
        ),
        Line::act(
            "To the free camera".to_owned(),
            s.camera.map_or("no camera is held".to_owned(), |[x, y, z]| format!("{x:.1}, {y:.1}, {z:.1}")),
            s.camera.map(|[x, y, _]| go([x as f32, y as f32], None, heading)),
            "On the ground below it.",
        ),
        Line::act(
            "To the clipboard's place".to_owned(),
            "x, y or x, y, z".to_owned(),
            Some(Do::Clipboard),
            "Coordinates in metres copied as text. Without z: on the ground there.",
        ),
    ];
    lines.extend(
        PLACES.iter().enumerate().map(|(i, p)| {
            Line::act(format!("To place {}", i + 1), place(*p), Some(go([p[0], p[1]], Some(p[2]), heading)), ON_FOOT)
        }),
    );
    lines.extend(
        NUDGES.iter().map(|(way, by)| Line::act(format!("Move {way}"), String::new(), Some(Do::Nudge(*by)), ON_FOOT)),
    );
    lines
}

/// `set`: what this menu gave the switches that do not say what they are.
fn switch_lines(s: &Seen, set: &[(String, String)]) -> Vec<Line> {
    let line = |w: &LiveSwitch| {
        let value = w.value.clone().or_else(|| set.iter().find(|(n, _)| *n == w.name).map(|(_, v)| v.clone()));
        let at = value.as_ref().map(|v| w.choices.iter().position(|c| c == v).unwrap_or(0));
        Line::ring(
            &w.name,
            value.unwrap_or_else(|| "as launched".to_owned()),
            w.choices.len(),
            at,
            |i| port("", format!(r#"{{"cmd":"set_switch","name":"{}","value":"{}"}}"#, w.name, w.choices[i])),
            &w.about,
        )
    };
    s.switches.iter().map(line).collect()
}

/// What a poll brought.
struct Polled<'a> {
    fly_key: bool,
    menu_key: bool,
    /// The actions, pad buttons and keys held (`crate::modules::gameinput`).
    held: u32,
    buttons: u32,
    keys: &'a [u8],
    /// The settings menu is open.
    settings: bool,
    /// The pipelines' screen holds the input.
    held_back: bool,
    now: Instant,
}

/// What to do with the place in the middle of the picture.
#[derive(Clone, Debug, PartialEq)]
enum Screen {
    Keep,
    Show(Panel),
    Hide,
}

/// What comes of a poll.
struct Step {
    /// The title gets nothing of this poll.
    ours: bool,
    /// The flight is to begin or end.
    fly: bool,
    todo: Option<Do>,
}

struct Menu {
    open: bool,
    page: usize,
    at: [usize; PAGES.len()],
    was_fly: bool,
    was_menu: bool,
    held: u32,
    repeat: Option<Instant>,
    swallow: Option<Swallow>,
    seen: Seen,
    looked: Option<Instant>,
    saved: Option<[f32; 4]>,
    /// The switches this menu set, with the value it gave them.
    set: Vec<(String, String)>,
    /// What was last said, and until when it stands without the menu.
    note: String,
    notice: Option<Instant>,
    /// What stands in the middle of the picture, if it is ours.
    shown: Option<Panel>,
}

impl Menu {
    const fn new() -> Menu {
        Menu {
            open: false,
            page: CAMERA,
            at: [0; PAGES.len()],
            was_fly: false,
            was_menu: false,
            held: 0,
            repeat: None,
            swallow: None,
            seen: Seen::none(),
            looked: None,
            saved: None,
            set: Vec::new(),
            note: String::new(),
            notice: None,
            shown: None,
        }
    }

    fn lines(&self) -> Vec<Line> {
        match self.page {
            CAMERA => camera_lines(&self.seen),
            TELEPORT => teleport_lines(&self.seen, self.saved),
            _ => switch_lines(&self.seen, &self.set),
        }
    }

    /// The actions that act at this poll: those pressed since the last, and a direction held long.
    fn pressed(&mut self, held: u32, now: Instant) -> u32 {
        let new = held & !std::mem::replace(&mut self.held, held);
        if new & DIRECTIONS != 0 {
            self.repeat = Some(now + REPEAT_AFTER);
        } else if held & DIRECTIONS == 0 {
            self.repeat = None;
        } else if self.repeat.is_some_and(|at| now >= at) {
            self.repeat = Some(now + REPEAT_EVERY);
            return new | held & DIRECTIONS;
        }
        new
    }

    /// Says something: in the menu's note, or for [`NOTICE`] by itself.
    fn say(&mut self, note: String, now: Instant) {
        self.note = note;
        if !self.open {
            self.notice = Some(now + NOTICE);
        }
    }

    fn step(&mut self, p: &Polled, look: impl FnOnce(usize) -> Seen) -> Step {
        let fly = !std::mem::replace(&mut self.was_fly, p.fly_key) && p.fly_key;
        let menu = !std::mem::replace(&mut self.was_menu, p.menu_key) && p.menu_key;
        if p.settings || p.held_back {
            if p.settings {
                // It draws at the same place: what stands there is no longer ours to take away.
                self.shown = None;
            }
            (self.notice, self.swallow) = (None, None);
            return Step { ours: std::mem::take(&mut self.open), fly: false, todo: None };
        }
        let mut closed = false;
        if menu {
            self.open = !self.open;
            closed = !self.open;
            if self.open {
                (self.held, self.repeat, self.looked, self.notice) = (p.held, None, None, None);
                self.note.clear();
            }
        } else if self.open {
            let pressed = self.pressed(p.held, p.now);
            if pressed != 0 {
                self.looked = None;
            }
            if pressed & BACK != 0 {
                (self.open, closed) = (false, true);
            } else if pressed & (PREV_PAGE | NEXT_PAGE) != 0 {
                let on = if pressed & NEXT_PAGE != 0 { 1 } else { PAGES.len() - 1 };
                self.page = (self.page + on) % PAGES.len();
                self.note.clear();
            } else if pressed & (DIRECTIONS | CONFIRM) != 0 {
                // What is asked goes by the world as it is now, not as it was last drawn.
                (self.seen, self.looked) = (look(self.page), Some(p.now));
                return Step { ours: true, fly, todo: self.press(pressed) };
            }
        }
        if closed {
            self.notice = None;
            self.swallow = Some(Swallow::start(p.held, p.buttons, p.keys, p.now));
        }
        let swallowed = self.swallow.as_ref().is_some_and(|s| s.active(p.held, p.buttons, p.keys, p.now));
        if !swallowed {
            self.swallow = None;
        }
        if self.open && self.looked.is_none_or(|at| p.now.duration_since(at) >= LOOK_EVERY) {
            (self.seen, self.looked) = (look(self.page), Some(p.now));
        }
        Step { ours: self.open || swallowed, fly, todo: None }
    }

    /// A direction or Enter on the rows.
    fn press(&mut self, pressed: u32) -> Option<Do> {
        let lines = self.lines();
        let count = lines.len();
        let at = self.at[self.page].min(count.checked_sub(1)?);
        self.at[self.page] = match pressed {
            p if p & UP != 0 => (at + count - 1) % count,
            p if p & DOWN != 0 => (at + 1) % count,
            _ => at,
        };
        if pressed & (UP | DOWN) != 0 {
            return None;
        }
        let Line { left, right, enter, .. } = lines.into_iter().nth(at)?;
        let act = match pressed {
            p if p & LEFT != 0 => left,
            p if p & RIGHT != 0 => right,
            _ => enter,
        }?;
        if act == Do::Save {
            self.saved = self.seen.player;
            self.note = "remembered for this run".to_owned();
            return None;
        }
        Some(act)
    }

    /// What is to stand in the middle of the picture now, if that changes.
    fn draw(&mut self, now: Instant) -> Screen {
        if self.notice.is_some_and(|until| now >= until) {
            self.notice = None;
        }
        let panel = match (self.open, self.notice) {
            (true, _) => Some(self.panel()),
            (false, Some(_)) => Some(notice(&self.note)),
            (false, None) => None,
        };
        if panel == self.shown {
            return Screen::Keep;
        }
        self.shown.clone_from(&panel);
        panel.map_or(Screen::Hide, Screen::Show)
    }

    fn panel(&self) -> Panel {
        let lines = self.lines();
        let at = self.at[self.page].min(lines.len().saturating_sub(1));
        let top = at.saturating_sub(VISIBLE / 2).min(lines.len().saturating_sub(VISIBLE));
        let mut title = vec![span(1, "BENCH", Tone::Heading)];
        let mut column = 10;
        for (i, page) in PAGES.iter().enumerate() {
            title.push(span(column, *page, if i == self.page { Tone::Heading } else { Tone::Dim }));
            column += page.len() as u16 + 3;
        }
        title.push(span(COLUMNS - 8, format!("{}/{}", (at + 1).min(lines.len()), lines.len()), Tone::Dim));
        let mut rows = vec![Row { band: Band::Title, spans: title }, rule()];
        for slot in 0..VISIBLE {
            let Some(line) = lines.get(top + slot) else {
                rows.push(plain(Vec::new()));
                continue;
            };
            let acts = line.enter.is_some();
            let selected = top + slot == at;
            let label = match (selected, acts) {
                (true, _) => Tone::Heading,
                (false, true) => Tone::Text,
                (false, false) => Tone::Dim,
            };
            let value = if acts { Tone::Value } else { Tone::Dim };
            rows.push(Row {
                band: if selected { Band::Selected } else { Band::Plain },
                spans: vec![
                    span(LABEL_AT, cut(&line.label, usize::from(VALUE_AT - LABEL_AT) - 1), label),
                    span(VALUE_AT, cut(&line.value, usize::from(COLUMNS - VALUE_AT) - 1), value),
                ],
            });
        }
        rows.push(rule());
        let about = wrap(lines.get(at).map_or("", |l| &l.about), usize::from(COLUMNS) - 2);
        rows.extend((0..ABOUT_ROWS).map(|i| plain(about.get(i).map(|t| span(1, t, Tone::Dim)).into_iter().collect())));
        let note = wrap(&self.note, usize::from(COLUMNS) - 2);
        rows.extend((0..ABOUT_ROWS).map(|i| plain(note.get(i).map(|t| span(1, t, Tone::Now)).into_iter().collect())));
        rows.push(rule());
        let keys = "Up Down: row   Left Right: change   Enter: do   Tab: page   Esc or F2: close";
        rows.push(plain(vec![span(1, cut(keys, usize::from(COLUMNS) - 2), Tone::Dim)]));
        Panel { columns: COLUMNS, rows }
    }
}

fn span(column: u16, text: impl Into<String>, tone: Tone) -> Span {
    Span { column, text: text.into(), tone }
}

fn plain(spans: Vec<Span>) -> Row {
    Row { band: Band::Plain, spans }
}

fn rule() -> Row {
    Row { band: Band::Rule, spans: Vec::new() }
}

fn cut(text: &str, most: usize) -> String {
    text.chars().take(most).collect()
}

/// `text` in lines of at most `width` characters, broken between words.
fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        match lines.last_mut() {
            Some(l) if l.chars().count() + 1 + word.chars().count() <= width => {
                l.push(' ');
                l.push_str(word);
            }
            _ => lines.push(cut(word, width)),
        }
    }
    lines
}

/// A key's notice by itself.
fn notice(text: &str) -> Panel {
    let rows = wrap(text, usize::from(COLUMNS) - 2).iter().map(|t| plain(vec![span(1, t, Tone::Text)])).collect();
    Panel { columns: COLUMNS, rows }
}

static MENU: Mutex<Menu> = Mutex::new(Menu::new());
/// Whether the menu shows, for the keep-alive: its input would not reach the title.
static OPEN: AtomicBool = AtomicBool::new(false);

fn menu() -> MutexGuard<'static, Menu> {
    MENU.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn is_open() -> bool {
    OPEN.load(Relaxed)
}

/// The bench keys' share of a poll of the input, before the settings menu's: takes F3 and F2 out of
/// `keys` and does what they and the menu ask. `held` gives the menu actions, pad buttons and keys
/// held. Returns whether the title is to get nothing of this poll. Without the bench camera's hook
/// (`LARP_BENCH_CAM`) nothing is looked at.
pub(crate) fn poll<K>(
    keys: &mut Vec<K>,
    virtual_key: impl Fn(&K) -> u8,
    held: impl FnOnce(&[K]) -> (u32, u32, Vec<u8>),
) -> bool {
    if !super::on() {
        return false;
    }
    let [fly_key, menu_key] = [FLY_KEY, MENU_KEY].map(|key| keys.iter().any(|k| virtual_key(k) == key));
    keys.retain(|k| !matches!(virtual_key(k), FLY_KEY | MENU_KEY));
    let mut m = menu();
    // (Most polls: nothing pressed, nothing shown.)
    let idle = !m.open && m.swallow.is_none();
    let (held, buttons, vks) = if idle && !menu_key { (0, 0, Vec::new()) } else { held(keys) };
    let (settings, held_back) = (crate::settings::menu_open(), larp_gpu::pipeline::holding_input());
    let now = Instant::now();
    let step = m.step(&Polled { fly_key, menu_key, held, buttons, keys: &vks, settings, held_back, now }, Seen::look);
    OPEN.store(m.open, Relaxed);
    if step.fly {
        m.say(toggle(), now);
        m.seen.mode = super::mode();
    }
    match m.draw(now) {
        Screen::Keep => {}
        Screen::Show(panel) => overlay::show(panel),
        Screen::Hide => overlay::hide(),
    }
    drop(m);
    if let Some(act) = step.todo {
        hand_on(act);
    }
    step.ours
}

/// The key's work: the flight begins where the camera is (one that is held flies on from there), or
/// ends. What to say of it.
fn toggle() -> String {
    if fly::by_keys() {
        super::end();
        return "free camera off".to_owned();
    }
    match super::begin(Wanted::default(), true) {
        Ok(()) => "free camera: W A S D, Space up, Ctrl down, Shift fast, the mouse looks; F3 ends it, F2 is the menu".to_owned(),
        Err(why) => format!("no free camera: {why}"),
    }
}

/// What waits for the menu's thread, and whether that runs.
static TODO: (Mutex<(Vec<Do>, bool)>, Condvar) = (Mutex::new((Vec::new(), false)), Condvar::new());
/// The most that waits: more presses than that are dropped.
const MOST: usize = 32;

/// `act` behind what waits; it takes the place of one of its kind.
fn queue(waiting: &mut Vec<Do>, act: Do) {
    if let Do::Port(kind, _) = &act
        && !kind.is_empty()
        && let Some(old) = waiting.iter_mut().find(|w| matches!(w, Do::Port(k, _) if k == kind))
    {
        *old = act;
    } else if waiting.len() < MOST {
        waiting.push(act);
    }
}

/// Gives `act` to the menu's thread, started at the first one.
fn hand_on(act: Do) {
    let mut todo = TODO.0.lock().unwrap_or_else(|e| e.into_inner());
    queue(&mut todo.0, act);
    if !todo.1 {
        match std::thread::Builder::new().name("bench menu".into()).spawn(work) {
            Ok(_) => todo.1 = true,
            Err(e) => tracing::warn!("bench camera menu: no thread: {e}"),
        }
    }
    TODO.1.notify_all();
}

fn work() {
    loop {
        let act = {
            let todo = TODO.0.lock().unwrap_or_else(|e| e.into_inner());
            let mut todo = TODO.1.wait_while(todo, |t| t.0.is_empty()).unwrap_or_else(|e| e.into_inner());
            todo.0.remove(0)
        };
        let done = carry_out(&act, || vehicle::pose().map(|p| [p.x, p.y, p.z, p.heading]));
        tracing::info!(?act, ?done, "bench camera menu");
        let mut m = menu();
        if let (Do::Port(_, line), true) = (&act, done.is_ok())
            && let Some(given) = switch_of(line)
        {
            m.set.retain(|(n, _)| *n != given.0);
            m.set.push(given);
        }
        // (A menu closed since says nothing any more.)
        if m.open {
            m.note = done.unwrap_or_else(|why| format!("not done: {why}"));
            m.looked = None;
        }
    }
}

/// The name and value of a line of [`switch_lines`].
fn switch_of(line: &str) -> Option<(String, String)> {
    let rest = line.strip_prefix(r#"{"cmd":"set_switch","name":""#)?.strip_suffix(r#""}"#)?;
    let (name, value) = rest.split_once(r#"","value":""#)?;
    Some((name.to_owned(), value.to_owned()))
}

/// Does what a row asked for; waits for the title where the port's command does.
fn carry_out(act: &Do, player: impl FnOnce() -> Option<[f32; 4]>) -> Result<String, String> {
    let line = match act {
        Do::Port(_, line) => line.clone(),
        Do::Save => return Ok(String::new()),
        Do::Nudge([dx, dy, dz]) => {
            let [x, y, z, heading] = player().ok_or("no player in the world, or the title is paused")?;
            go_line([x + dx, y + dy], Some(z + dz), heading)
        }
        Do::Clipboard => {
            let ([x, y], z) = place_in(&clipboard()?)?;
            go_line([x, y], z, player().map_or(0.0, |p| p[3]))
        }
    };
    crate::control::from_menu(&line)
}

/// `x, y` or `x, y, z` in metres, in parentheses or not.
fn place_in(text: &str) -> Result<([f32; 2], Option<f32>), String> {
    let text = text.trim();
    let inner = text.strip_prefix('(').and_then(|t| t.strip_suffix(')')).unwrap_or(text);
    let numbers = inner
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|p| !p.is_empty())
        .map(|p| p.parse::<f64>().ok().filter(|v| v.is_finite()))
        .collect::<Option<Vec<f64>>>()
        .filter(|n| (2..=3).contains(&n.len()))
        .ok_or("the clipboard holds no `x, y` or `x, y, z`")?;
    if numbers[..2].iter().any(|v| v.abs() > teleport::FARTHEST) {
        return Err(format!("x and y lie within {} m", teleport::FARTHEST));
    }
    if numbers.get(2).is_some_and(|z| !(teleport::HEIGHTS.0..=teleport::HEIGHTS.1).contains(z)) {
        return Err(format!("z is from {} to {}", teleport::HEIGHTS.0, teleport::HEIGHTS.1));
    }
    Ok(([numbers[0] as f32, numbers[1] as f32], numbers.get(2).map(|z| *z as f32)))
}

/// The clipboard's text, at most 1024 characters of it.
#[cfg(windows)]
fn clipboard() -> Result<String, String> {
    use windows_sys::Win32::System::Memory::{GlobalLock, GlobalSize, GlobalUnlock};
    #[link(name = "user32")]
    unsafe extern "system" {
        fn OpenClipboard(owner: *mut std::ffi::c_void) -> i32;
        fn CloseClipboard() -> i32;
        fn GetClipboardData(format: u32) -> *mut std::ffi::c_void;
    }
    const UNICODE_TEXT: u32 = 13;
    // SAFETY: the clipboard is read between its open and its close; its memory is locked while it is
    // read, and no more than its size is.
    unsafe {
        if OpenClipboard(std::ptr::null_mut()) == 0 {
            return Err("the clipboard is busy".into());
        }
        let handle = GetClipboardData(UNICODE_TEXT);
        let text = if handle.is_null() { std::ptr::null() } else { GlobalLock(handle).cast::<u16>().cast_const() };
        let read = if text.is_null() {
            Err("the clipboard holds no text".to_owned())
        } else {
            let all = std::slice::from_raw_parts(text, (GlobalSize(handle) / 2).min(1024));
            let end = all.iter().position(|c| *c == 0).unwrap_or(all.len());
            let read = String::from_utf16_lossy(&all[..end]);
            GlobalUnlock(handle);
            Ok(read)
        };
        CloseClipboard();
        read
    }
}

#[cfg(not(windows))]
fn clipboard() -> Result<String, String> {
    Err("no clipboard here".into())
}

#[cfg(test)]
mod tests;
