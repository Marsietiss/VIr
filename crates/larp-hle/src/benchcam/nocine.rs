//! The title's idle / cinematic camera kept off while the bench camera is held. Ported from our older
//! tree (`victory-core/src/freecam_nocine.rs`, GPL-3.0).
//!
//! With the camera held the player stands still, and after about 44 s without input on foot the title
//! starts its idle camera (measured there; never in a vehicle). The hook replaces what the viewport is
//! handed, so the picture stays ours, but the black bars of that camera are drawn all the same. So a
//! control is pressed for the player at a fixed cadence, and at once when a camera that is not the
//! gameplay one renders ([`crate::vehicle::is_cinematic_camera_active`]), at most every 2 s.
//!
//! `look` presses the camera stick left then right, 100 ms each: the player does not move, and the two
//! are equal and opposite. `jump` is pad A, which jumps the player. Which input resets the title's idle
//! timer is NOT known: the old notes disagree on `look`. The cinematic count of [`Tally`] on observed
//! ticks says whether it was enough.
//!
//! Every tick lands in exactly one class of [`Tally`]; `unaccounted` must be 0.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::PlayerRead;
use crate::vehicle::Seat;

/// A camera that is not the title's gameplay one is answered at once, at most this often.
const HAND_BACK_GAP_MS: u64 = 2000;
/// The cadence's limits and its default, ms. The idle camera starts after about 44 s.
pub const PERIOD_MS: (u64, u64) = (2000, 30_000);
const PERIOD_DEFAULT_MS: u64 = 8000;

/// What is pressed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Press {
    /// The camera stick left, then right.
    Look,
    /// Pad A.
    Jump,
}

impl Press {
    pub fn name(self) -> &'static str {
        match self {
            Press::Look => "look",
            Press::Jump => "jump",
        }
    }

    pub fn parse(v: &str) -> Option<Press> {
        match v.trim().to_ascii_lowercase().as_str() {
            "look" => Some(Press::Look),
            "jump" => Some(Press::Jump),
            _ => None,
        }
    }

    /// The pad steps, as `LARP_INPUT_SCRIPT` has them.
    pub fn steps(self) -> &'static str {
        match self {
            Press::Look => "0s stick r -1 0\n0.1s stick r 1 0\n0.2s stick r 0 0",
            Press::Jump => "0s press A 100",
        }
    }
}

/// What was asked for (the control port).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub on: bool,
    /// Also with no camera held: the title's own camera stays the gameplay one.
    pub always: bool,
    pub press: Press,
    pub period_ms: u64,
}

impl Config {
    pub const fn new() -> Config {
        Config { on: true, always: false, press: Press::Look, period_ms: PERIOD_DEFAULT_MS }
    }
}

/// The cadence: a press every period, at once when a cinematic camera shows; from either the period
/// counts anew.
#[derive(Clone, Debug, Default)]
struct Holder {
    last_keep: Option<u64>,
    last_hand: Option<u64>,
}

impl Holder {
    /// `Some(true)`: a press because a cinematic camera shows; `Some(false)`: the cadence's.
    fn step(&mut self, now: u64, period_ms: u64, cinematic: bool) -> Option<bool> {
        if cinematic && self.last_hand.is_none_or(|t| now.saturating_sub(t) >= HAND_BACK_GAP_MS) {
            (self.last_hand, self.last_keep) = (Some(now), Some(now));
            return Some(true);
        }
        if self.last_keep.is_none_or(|t| now.saturating_sub(t) >= period_ms) {
            self.last_keep = Some(now);
            return Some(false);
        }
        None
    }
}

/// What a tick sees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inputs {
    pub now_ms: u64,
    pub on: bool,
    /// A camera is held, or the keep-alive was asked for always.
    pub held: bool,
    /// The player (`None`: not readable).
    pub player: Option<PlayerRead>,
    /// The title has the input: the settings menu is closed.
    pub title_input: bool,
    /// Other steps or keys of the control port are still to come: they are not disturbed.
    pub other_input: bool,
    /// Whether a camera that is not the gameplay one renders (`None`: not observed).
    pub cinematic: Option<bool>,
}

/// Why a tick pressed nothing (each its own counter).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    Off,
    NotHeld,
    OtherInput,
    Paused,
    NoInput,
    Vehicle,
    Unread,
}

/// What a tick decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Press now: `hand_back` = because a cinematic camera showed.
    Pressed { hand_back: bool },
    /// Held, allowed, not due yet.
    Waiting,
    Refused(Why),
}

/// Counters; every tick adds to `ticks` and to exactly one of the ten classes. `observed` and
/// `cinematic` are sub-counts of the allowed ticks (pressed + waiting).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub ticks: u64,
    pub keepalive: u64,
    pub hand_back: u64,
    pub waiting: u64,
    pub off: u64,
    pub not_held: u64,
    pub other_input: u64,
    pub paused: u64,
    pub no_input: u64,
    pub vehicle: u64,
    pub unread: u64,
    pub observed: u64,
    pub cinematic: u64,
}

impl Tally {
    /// Ticks that fell in no class: must be 0.
    pub fn unaccounted(&self) -> i64 {
        let classes = self.keepalive
            + self.hand_back
            + self.waiting
            + self.off
            + self.not_held
            + self.other_input
            + self.paused
            + self.no_input
            + self.vehicle
            + self.unread;
        self.ticks as i64 - classes as i64
    }

    pub fn pressed(&self) -> u64 {
        self.keepalive + self.hand_back
    }

    /// The counts since `before`.
    pub fn since(self, before: Tally) -> Tally {
        let d = |a: u64, b: u64| a.saturating_sub(b);
        Tally {
            ticks: d(self.ticks, before.ticks),
            keepalive: d(self.keepalive, before.keepalive),
            hand_back: d(self.hand_back, before.hand_back),
            waiting: d(self.waiting, before.waiting),
            off: d(self.off, before.off),
            not_held: d(self.not_held, before.not_held),
            other_input: d(self.other_input, before.other_input),
            paused: d(self.paused, before.paused),
            no_input: d(self.no_input, before.no_input),
            vehicle: d(self.vehicle, before.vehicle),
            unread: d(self.unread, before.unread),
            observed: d(self.observed, before.observed),
            cinematic: d(self.cinematic, before.cinematic),
        }
    }
}

/// The keep-alive (no globals; the driver holds one).
#[derive(Clone, Debug, Default)]
pub struct Machine {
    holder: Holder,
    pub tally: Tally,
}

impl Machine {
    /// The first reason nothing may be pressed now.
    fn refusal(inp: &Inputs) -> Option<Why> {
        if !inp.on {
            return Some(Why::Off);
        }
        if !inp.held {
            return Some(Why::NotHeld);
        }
        if inp.other_input {
            return Some(Why::OtherInput);
        }
        match inp.player {
            None => return Some(Why::Unread),
            Some(r) if r.paused => return Some(Why::Paused),
            Some(r) if r.seat != Seat::None => return Some(Why::Vehicle),
            Some(_) => {}
        }
        (!inp.title_input).then_some(Why::NoInput)
    }

    /// One tick, counted into exactly one class.
    pub fn tick(&mut self, period_ms: u64, inp: &Inputs) -> Outcome {
        self.tally.ticks += 1;
        let t = &mut self.tally;
        if let Some(why) = Self::refusal(inp) {
            match why {
                Why::Off => t.off += 1,
                Why::NotHeld => t.not_held += 1,
                Why::OtherInput => t.other_input += 1,
                Why::Paused => t.paused += 1,
                Why::NoInput => t.no_input += 1,
                Why::Vehicle => t.vehicle += 1,
                Why::Unread => t.unread += 1,
            }
            return Outcome::Refused(why);
        }
        if let Some(cinematic) = inp.cinematic {
            t.observed += 1;
            t.cinematic += u64::from(cinematic);
        }
        match self.holder.step(inp.now_ms, period_ms, inp.cinematic == Some(true)) {
            Some(hand_back) => {
                *(if hand_back { &mut t.hand_back } else { &mut t.keepalive }) += 1;
                Outcome::Pressed { hand_back }
            }
            None => {
                t.waiting += 1;
                Outcome::Waiting
            }
        }
    }
}

/// The line of a second: `d` its counts, `presses` all so far.
pub fn report_line(press: Press, d: Tally, presses: u64) -> String {
    let allowed = d.keepalive + d.hand_back + d.waiting;
    let seen = if d.observed == 0 {
        "cinematic camera NOT observed".to_owned()
    } else {
        format!("cinematic camera seen on {} of {} observed ticks (of {allowed} allowed)", d.cinematic, d.observed)
    };
    format!(
        "bench camera nocine ({}): 1 s: ticks {} = pressed {} (keep-alive {} + hand-back {}) + waiting {} + not held {} + off {} + refused (paused {}, menu open {}, vehicle {}, player unread {}, other input {}); unaccounted {}; {seen}; presses so far {presses}",
        press.name(),
        d.ticks,
        d.pressed(),
        d.keepalive,
        d.hand_back,
        d.waiting,
        d.not_held,
        d.off,
        d.paused,
        d.no_input,
        d.vehicle,
        d.unread,
        d.other_input,
        d.unaccounted(),
    )
}

/// The live one.
struct Driver {
    config: Config,
    machine: Option<Machine>,
    /// The last line: when, the counts then, whether a camera was held.
    report: Option<(Instant, Tally, bool)>,
}

static DRIVER: Mutex<Driver> = Mutex::new(Driver { config: Config::new(), machine: None, report: None });

fn driver() -> std::sync::MutexGuard<'static, Driver> {
    DRIVER.lock().unwrap_or_else(|e| e.into_inner())
}

/// Changes what is asked for (the control port).
pub fn set(change: impl FnOnce(&mut Config)) {
    change(&mut driver().config);
}

/// What is asked for, and the counts so far.
pub fn snapshot() -> (Config, Tally) {
    let d = driver();
    (d.config, d.machine.as_ref().map_or(Tally::default(), |m| m.tally))
}

/// One tick of the bench camera's thread: the line to log once a second while a camera is held, and
/// what to press now. `inputs` gets the config, for what depends on it.
pub fn tick(now: Instant, inputs: impl FnOnce(&Config) -> Inputs) -> (Option<String>, Option<Press>) {
    let mut d = driver();
    let config = d.config;
    let inp = inputs(&config);
    let machine = d.machine.get_or_insert_default();
    let outcome = machine.tick(config.period_ms, &inp);
    let press = matches!(outcome, Outcome::Pressed { .. }).then_some(config.press);
    let tally = machine.tally;
    let mut line = None;
    match d.report {
        Some((at, _, _)) if now.duration_since(at) < Duration::from_secs(1) => {}
        before => {
            if let Some((_, before, was)) = before
                && config.on
                && (inp.held || was)
            {
                line = Some(report_line(config.press, tally.since(before), tally.pressed()));
            }
            d.report = Some((now, tally, inp.held));
        }
    }
    (line, press)
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::*;

    const FOOT: PlayerRead = PlayerRead { paused: false, seat: Seat::None };
    const STEP_MS: u64 = 35;
    const PERIOD: u64 = 8000;

    fn ok(now_ms: u64) -> Inputs {
        Inputs { now_ms, on: true, held: true, player: Some(FOOT), title_input: true, other_input: false, cinematic: None }
    }

    type TickFn = dyn Fn(&mut Machine, &Inputs) -> Outcome;

    fn real(m: &mut Machine, i: &Inputs) -> Outcome {
        m.tick(PERIOD, i)
    }

    /// Runs `scenario` and says whether it held (a panic = it did not).
    fn holds(scenario: impl FnOnce()) -> bool {
        catch_unwind(AssertUnwindSafe(scenario)).is_ok()
    }

    fn is_pressed(o: Outcome) -> bool {
        matches!(o, Outcome::Pressed { .. })
    }

    /// Ticks of 35 ms from 0 to `ms` over `inp`; the outcomes.
    fn run(f: &TickFn, m: &mut Machine, ms: u64, inp: impl Fn(u64) -> Inputs) -> Vec<(u64, Outcome)> {
        (0..=ms / STEP_MS).map(|i| i * STEP_MS).map(|t| (t, f(m, &inp(t)))).collect()
    }

    #[test]
    fn it_presses_on_the_first_held_tick_and_then_at_the_cadence() {
        let mut m = Machine::default();
        let all = run(&real, &mut m, 30_000, ok);
        let presses: Vec<u64> = all.iter().filter(|(_, o)| is_pressed(*o)).map(|(t, _)| *t).collect();
        assert_eq!(presses, [0, 8015, 16030, 24045]);
        assert_eq!((m.tally.keepalive, m.tally.hand_back, m.tally.unaccounted()), (4, 0, 0));
        assert_eq!(m.tally.waiting, m.tally.ticks - 4, "the rest waited");
    }

    /// The inputs that must press nothing.
    fn forbidden(t: u64) -> Vec<(&'static str, Inputs)> {
        let seat = |seat| Some(PlayerRead { paused: false, seat });
        vec![
            ("off", Inputs { on: false, ..ok(t) }),
            ("not held", Inputs { held: false, ..ok(t) }),
            ("other input", Inputs { other_input: true, ..ok(t) }),
            ("paused", Inputs { player: Some(PlayerRead { paused: true, seat: Seat::None }), ..ok(t) }),
            ("menu open", Inputs { title_input: false, ..ok(t) }),
            ("driver", Inputs { player: seat(Seat::Driver), ..ok(t) }),
            ("passenger", Inputs { player: seat(Seat::Passenger), ..ok(t) }),
            ("pilot", Inputs { player: seat(Seat::AircraftPilot), ..ok(t) }),
            ("unread", Inputs { player: None, ..ok(t) }),
        ]
    }

    /// Two minutes on each forbidden input, a cinematic camera showing too: nothing is pressed.
    fn never_presses(f: &TickFn) {
        for case in 0..forbidden(0).len() {
            let mut m = Machine::default();
            let name = forbidden(0)[case].0;
            let all = run(f, &mut m, 120_000, |t| Inputs { cinematic: Some(true), ..forbidden(t)[case].1 });
            assert!(all.iter().all(|(_, o)| !is_pressed(*o)), "{name}: pressed");
            assert_eq!((m.tally.pressed(), m.tally.unaccounted()), (0, 0), "{name}");
        }
    }

    #[test]
    fn each_refusal_presses_nothing_and_has_its_own_class() {
        never_presses(&real);
        let mut m = Machine::default();
        for (_, inp) in forbidden(0) {
            assert!(matches!(m.tick(PERIOD, &inp), Outcome::Refused(_)));
        }
        let t = m.tally;
        assert_eq!((t.off, t.not_held, t.other_input, t.paused, t.no_input, t.vehicle, t.unread), (1, 1, 1, 1, 1, 3, 1));
        assert_eq!((t.ticks, t.unaccounted()), (9, 0));
    }

    fn ignoring(change: fn(&mut Inputs)) -> impl Fn(&mut Machine, &Inputs) -> Outcome {
        move |m, i| {
            let mut i = *i;
            change(&mut i);
            m.tick(PERIOD, &i)
        }
    }

    /// Must fail: a keep-alive that ignores one condition, and one that never presses.
    #[test]
    fn mutants_are_caught() {
        let mutants: Vec<(&str, Box<TickFn>)> = vec![
            ("off", Box::new(ignoring(|i| i.on = true))),
            ("not held", Box::new(ignoring(|i| i.held = true))),
            ("other input", Box::new(ignoring(|i| i.other_input = false))),
            ("pause", Box::new(ignoring(|i| i.player = i.player.map(|r| PlayerRead { paused: false, ..r })))),
            ("menu", Box::new(ignoring(|i| i.title_input = true))),
            ("vehicle", Box::new(ignoring(|i| i.player = i.player.map(|r| PlayerRead { seat: Seat::None, ..r })))),
            ("unread", Box::new(ignoring(|i| i.player = i.player.or(Some(FOOT))))),
        ];
        for (name, f) in &mutants {
            assert!(!holds(|| never_presses(f.as_ref())), "not caught: ignores {name}");
        }
        assert!(holds(|| never_presses(&real)));
        let cadence = |f: &TickFn| {
            let all = run(f, &mut Machine::default(), 30_000, ok);
            assert_eq!(all.iter().filter(|(_, o)| is_pressed(*o)).count(), 4);
        };
        assert!(holds(|| cadence(&real)));
        assert!(!holds(|| cadence(&|_, _| Outcome::Waiting)), "never pressing must be caught");
    }

    #[test]
    fn a_cinematic_camera_is_answered_at_once_and_at_most_every_two_seconds() {
        let mut m = Machine::default();
        assert_eq!(real(&mut m, &ok(0)), Outcome::Pressed { hand_back: false });
        let cin = |t: u64| Inputs { cinematic: Some(true), ..ok(t) };
        assert_eq!(real(&mut m, &cin(1000)), Outcome::Pressed { hand_back: true });
        assert_eq!(real(&mut m, &cin(1500)), Outcome::Waiting);
        assert_eq!(real(&mut m, &cin(3000)), Outcome::Pressed { hand_back: true });
        // The cadence counts from the last press of either kind.
        assert_eq!(real(&mut m, &ok(10_900)), Outcome::Waiting);
        assert_eq!(real(&mut m, &ok(11_000)), Outcome::Pressed { hand_back: false });
        assert_eq!((m.tally.hand_back, m.tally.keepalive, m.tally.cinematic, m.tally.observed), (2, 2, 3, 3));
        assert_eq!(m.tally.unaccounted(), 0);
    }

    /// No cinematic tick is a finding only where the camera was looked at.
    #[test]
    fn a_zero_counts_only_when_observed() {
        let line = |cinematic| {
            let mut m = Machine::default();
            run(&real, &mut m, 5000, |t| Inputs { cinematic, ..ok(t) });
            report_line(Press::Look, m.tally, m.tally.pressed())
        };
        let blind = line(None);
        assert!(blind.contains("NOT observed") && !blind.contains("seen on 0 of"), "{blind}");
        let seen = line(Some(false));
        assert!(seen.contains("seen on 0 of") && !seen.contains("NOT observed"), "{seen}");
        assert!(seen.contains("unaccounted 0"), "{seen}");
    }

    /// The control: a tick that fell in no class is seen.
    #[test]
    fn a_tick_in_no_class_shows_as_unaccounted() {
        let mut m = Machine::default();
        run(&real, &mut m, 1000, ok);
        m.tally.ticks += 1;
        assert_eq!(m.tally.unaccounted(), 1);
        assert!(report_line(Press::Look, m.tally, 0).contains("unaccounted 1"));
    }

    /// Look is the right stick alone and ends at rest; both are steps the control port plays.
    #[test]
    fn the_presses_are_pad_steps() {
        assert!(Press::Look.steps().lines().all(|l| l.contains(" stick r ")));
        assert!(Press::Look.steps().ends_with("stick r 0 0"));
        for p in [Press::Look, Press::Jump] {
            assert!(crate::modules::gameinput::ported::readable(p.steps()), "{p:?}");
            assert_eq!(Press::parse(p.name()), Some(p));
        }
        assert!(!crate::modules::gameinput::ported::readable("0s wiggle"), "the control: no step");
        assert_eq!(Press::parse("W"), None, "no other control can be asked for");
    }
}
