//! The player kept near the flying camera. Ported from our older tree
//! (`victory-core/src/freecam_follow.rs`, GPL-3.0).
//!
//! The title streams the world around the PLAYER, not around the camera (measured there: 2,011 draws
//! with the player 6.4 km away, 5,100 to 5,500 with the player at the camera). So the player is moved
//! with the camera, by the port's own teleport (`crate::teleport`, the title's main thread):
//! - `behind`: a few metres behind the camera at its height, pinned there, never in the picture.
//! - `ground`: on the ground under the camera (the title's coarse height map, its cell's highest
//!   point), pinned too.
//!
//! Off until the control port's `follow` asks. The rules, each with a test:
//! 1. Nothing is done unless a flight is on and the mode is not off.
//! 2. Refused and counted, never guessed: no teleport; the player in a vehicle or not readable; the
//!    title paused; a place out of range. Another request's teleport is never replaced (`deferred`).
//! 3. Moved only when farther than the threshold from the camera (3D for `behind`, level for
//!    `ground`), so a player already near a bench pose stays where the bench put it.
//! 4. A pin that ran out while the flight goes on is renewed at the same point.
//! 5. When the flight ends, a player that was moved is let down to the ground under the camera in
//!    short drops, or put back where the flight began ([`End`]); never left in the air.
//! 6. Every tick lands in exactly one class of [`Tally`]; `unaccounted` must be 0.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::PlayerRead;
use super::fly::Pose;
use crate::vehicle::Seat;

/// Frames a `behind` pin holds (the teleport request's own maximum).
pub const HOLD_BEHIND: u32 = 600;
/// Frames a `ground` move (and a release) holds so the collision under it
/// can stream in (the old tree's figure for a place with no height).
pub const HOLD_GROUND: u32 = 45;
/// The landing after a release on the ground (the heightmap figure is the
/// cell's MAXIMUM, so the ped can be far above the real ground): a fall
/// deeper than this is stopped by a teleport to where the ped is now, so it
/// comes down in short drops and never at a speed that hurts it.
pub const LAND_DROP_M: f32 = 2.5;
/// Frames a landing catch holds (enough to take the fall speed away).
pub const LAND_HOLD: u32 = 2;
/// The ped stands: its height moved less than this ...
pub const LAND_STILL_M: f32 = 0.05;
/// ... for this many ticks in a row (35 ms each).
pub const LAND_STILL_TICKS: u32 = 12;
/// The landing gives up after this many ticks (about 90 s).
pub const LAND_TICKS_MAX: u32 = 2600;
const Z_MIN: f64 = crate::teleport::HEIGHTS.0;
const Z_MAX: f64 = crate::teleport::HEIGHTS.1;

/// How the ped follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    /// A few metres behind the camera, at its height, pinned.
    Behind,
    /// On the ground under the camera.
    Ground,
}

impl Mode {
    /// From the port's word.
    pub fn parse(v: &str) -> Option<Mode> {
        match v.trim().to_ascii_lowercase().as_str() {
            "off" => Some(Mode::Off),
            "behind" => Some(Mode::Behind),
            "ground" => Some(Mode::Ground),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::Behind => "behind",
            Mode::Ground => "ground",
        }
    }
}

/// What a flight that moved the ped leaves behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// On the ground under the camera.
    Ground,
    /// Back at the position it had when the flight began.
    Start,
}

impl End {
    pub fn parse(v: &str) -> Option<End> {
        match v.trim().to_ascii_lowercase().as_str() {
            "ground" => Some(End::Ground),
            "start" => Some(End::Start),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            End::Ground => "ground",
            End::Start => "start",
        }
    }
}

/// What was asked for (the control port).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub mode: Mode,
    pub end: End,
    /// The move threshold, metres.
    pub threshold_m: f64,
    /// The `behind` distance, metres.
    pub behind_m: f64,
}

impl Config {
    pub const fn new() -> Config {
        Config { mode: Mode::Off, end: End::Ground, threshold_m: 25.0, behind_m: 4.0 }
    }
}

// ---- the pure parts ----

/// The point `dist` metres BEHIND the camera at its height: the horizontal
/// view direction is `(-sin yaw, cos yaw)` (the flight's convention, see
/// [`super::fly`]), so the point is `camera - dist * that`. Horizontal on
/// purpose: a camera looking steeply down must not put the ped above it.
pub fn behind_point(cam: (f64, f64, f64), yaw: f32, dist: f64) -> (f64, f64, f64) {
    let (s, c) = f64::from(yaw).sin_cos();
    (cam.0 + dist * s, cam.1 - dist * c, cam.2)
}

/// A teleport request to make.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cmd {
    pub x: f32,
    pub y: f32,
    /// `None`: the title's height map (+3 m: the ped lands).
    pub z: Option<f32>,
    pub heading: f32,
    pub hold: u32,
}

fn in_range(x: f64, y: f64) -> bool {
    x.is_finite() && y.is_finite() && x.abs() <= crate::teleport::FARTHEST && y.abs() <= crate::teleport::FARTHEST
}

/// Where the ped goes for `mode` with the camera at `pose`; `None` for off
/// or a pose the teleport would refuse.
pub fn place(mode: Mode, pose: Pose, behind_m: f64) -> Option<Cmd> {
    if !(pose.z.is_finite() && pose.yaw.is_finite()) {
        return None;
    }
    match mode {
        Mode::Off => None,
        Mode::Behind => {
            let (x, y, z) = behind_point((pose.x, pose.y, pose.z), pose.yaw, behind_m);
            in_range(x, y).then(|| Cmd {
                x: x as f32,
                y: y as f32,
                z: Some(z.clamp(Z_MIN, Z_MAX) as f32),
                heading: pose.yaw,
                hold: HOLD_BEHIND,
            })
        }
        Mode::Ground => in_range(pose.x, pose.y).then(|| Cmd {
            x: pose.x as f32,
            y: pose.y as f32,
            z: None,
            heading: pose.yaw,
            // Pinned like `behind` while the camera flies: the height with no z
            // is the heightmap's MAXIMUM of the cell (+3 m), often a roof or a
            // treetop, so a 45-frame hold let the ped drop from there.
            hold: HOLD_BEHIND,
        }),
    }
}

/// The camera-ped distance in metres: 3D for `behind` (the ped sits at the
/// camera's height), horizontal for `ground` (the ped stands on the ground,
/// the camera may be far above it).
pub fn distance(mode: Mode, cam: (f64, f64, f64), ped: (f32, f32, f32)) -> f64 {
    let dx = cam.0 - f64::from(ped.0);
    let dy = cam.1 - f64::from(ped.1);
    let dz = if mode == Mode::Behind { cam.2 - f64::from(ped.2) } else { 0.0 };
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Whether the ped is farther than `n` metres from the camera.
pub fn needs_move(mode: Mode, cam: (f64, f64, f64), ped: (f32, f32, f32), n: f64) -> bool {
    mode != Mode::Off && distance(mode, cam, ped) > n
}

// ---- the state machine ----

/// What a tick sees (the driver gathers it; tests hand it in).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inputs {
    pub flying: bool,
    pub mode: Mode,
    pub pose: Option<Pose>,
    /// The live ped position (`None`: no player yet).
    pub ped: Option<(f32, f32, f32)>,
    /// `None`: the player cannot be read.
    pub seat: Option<PlayerRead>,
    /// The teleport is placed.
    pub hook: bool,
    /// The queued or held teleport request's number, if any.
    pub pending: Option<u64>,
}

/// Why a tick did nothing (each its own counter).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refusal {
    Hook,
    Vehicle,
    Other,
}

/// Counters; every active tick adds to `ticks` and to exactly one of the
/// seven classes. `releases` and `release_refused` count flight ends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub ticks: u64,
    pub moved: u64,
    pub within: u64,
    pub repinned: u64,
    pub deferred: u64,
    pub vehicle: u64,
    pub hook: u64,
    pub other: u64,
    pub releases: u64,
    pub release_refused: u64,
}

impl Tally {
    /// Ticks that fell in no class: must be 0.
    pub fn unaccounted(&self) -> i64 {
        let classes = self.moved + self.within + self.repinned + self.deferred + self.vehicle + self.hook + self.other;
        self.ticks as i64 - classes as i64
    }

    /// The counts since `before`.
    pub fn since(self, before: Tally) -> Tally {
        let d = |a: u64, b: u64| a.saturating_sub(b);
        Tally {
            ticks: d(self.ticks, before.ticks),
            moved: d(self.moved, before.moved),
            within: d(self.within, before.within),
            repinned: d(self.repinned, before.repinned),
            deferred: d(self.deferred, before.deferred),
            vehicle: d(self.vehicle, before.vehicle),
            hook: d(self.hook, before.hook),
            other: d(self.other, before.other),
            releases: d(self.releases, before.releases),
            release_refused: d(self.release_refused, before.release_refused),
        }
    }
}

/// What a tick asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Step {
    pub cmd: Option<Cmd>,
    /// Drop our held teleport (the pin) without a replacement.
    pub cancel_pin: bool,
}

/// The follow machine (no globals; the driver holds one).
#[derive(Clone, Debug, Default)]
pub struct Follow {
    engaged: bool,
    /// Where the ped stood when the flight began.
    start: Option<(f32, f32, f32)>,
    /// The last point we commanded.
    last: Option<Cmd>,
    /// The request number of our newest submit.
    ours: Option<u64>,
    /// A `behind` pin is (or may be) running.
    pinned: bool,
    /// Moves made since the flight began.
    moves: u64,
    pub tally: Tally,
    /// The last camera-ped distance, and the worst since [`Follow::take_worst`].
    pub dist: Option<f64>,
    worst: f64,
    /// The ped was released above the ground and is being let down.
    landing: Option<Landing>,
    /// Lines for the log (the driver takes them).
    pub events: Vec<String>,
}

/// The landing after a release on the ground.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Landing {
    heading: f32,
    /// The height the current drop began at (`None`: read it next tick).
    anchor: Option<f32>,
    prev: f32,
    still: u32,
    ticks: u32,
    catches: u32,
    /// The height the first drop began at.
    top: Option<f32>,
}

fn gate(inp: &Inputs, need_ped_and_pose: bool) -> Result<(), Refusal> {
    if !inp.hook {
        return Err(Refusal::Hook);
    }
    match inp.seat {
        None => return Err(Refusal::Other),
        Some(r) if r.paused => return Err(Refusal::Other),
        Some(r) if r.seat != Seat::None => return Err(Refusal::Vehicle),
        Some(_) => {}
    }
    if need_ped_and_pose && (inp.pose.is_none() || inp.ped.is_none()) {
        return Err(Refusal::Other);
    }
    Ok(())
}

impl Follow {
    /// Whether the machine is inside a flight.
    pub fn engaged(&self) -> bool {
        self.engaged
    }

    /// The moves made since the flight began.
    pub fn moves(&self) -> u64 {
        self.moves
    }

    /// The submit's request number (the driver, after it queued `cmd`).
    pub fn sent(&mut self, seq: u64) {
        self.ours = Some(seq);
    }

    /// The worst distance seen since the last call.
    pub fn take_worst(&mut self) -> f64 {
        std::mem::take(&mut self.worst)
    }

    fn count(&mut self, why: Refusal) {
        match why {
            Refusal::Hook => self.tally.hook += 1,
            Refusal::Vehicle => self.tally.vehicle += 1,
            Refusal::Other => self.tally.other += 1,
        }
    }

    fn issue(&mut self, cmd: Cmd) -> Step {
        self.last = Some(cmd);
        self.pinned = cmd.hold == HOLD_BEHIND;
        Step { cmd: Some(cmd), cancel_pin: false }
    }

    /// One tick of the bench camera's thread.
    pub fn tick(&mut self, cfg: &Config, inp: &Inputs) -> Step {
        if !(inp.flying && inp.mode != Mode::Off) {
            if self.engaged {
                return self.release(cfg, inp);
            }
            return self.land(inp);
        }
        // A new flight: a landing still running is over.
        self.landing = None;
        if !self.engaged {
            self.engaged = true;
            self.start = None;
            self.last = None;
            self.ours = None;
            self.pinned = false;
            self.moves = 0;
        }
        self.tally.ticks += 1;
        if let Err(why) = gate(inp, true) {
            self.count(why);
            return Step::default();
        }
        // (`gate` saw both.)
        let (Some(pose), Some(ped)) = (inp.pose, inp.ped) else {
            self.tally.other += 1;
            return Step::default();
        };
        if self.start.is_none() {
            self.start = Some(ped);
        }
        let cam = (pose.x, pose.y, pose.z);
        let d = distance(inp.mode, cam, ped);
        if !d.is_finite() {
            // A pose or ped that is not a place: not "within N" by luck.
            self.tally.other += 1;
            return Step::default();
        }
        self.dist = Some(d);
        self.worst = self.worst.max(d);
        // Another request's teleport is queued or held: it is not replaced.
        if inp.pending.is_some() && inp.pending != self.ours {
            self.tally.deferred += 1;
            // Whatever was ours is gone (the slot holds a single request).
            self.pinned = false;
            return Step::default();
        }
        let ours_pending = inp.pending.is_some();
        // The pin outlives its mode: `behind` left for `ground` drops the
        // ped to the ground under the camera now.
        let leaving_pin = self.pinned && self.last.is_some_and(|l| l.z.is_some() != (inp.mode == Mode::Behind));
        if leaving_pin || needs_move(inp.mode, cam, ped, cfg.threshold_m) {
            return match place(inp.mode, pose, cfg.behind_m) {
                Some(cmd) => {
                    self.tally.moved += 1;
                    self.moves += 1;
                    self.issue(cmd)
                }
                None => {
                    self.tally.other += 1;
                    Step::default()
                }
            };
        }
        if self.pinned && !ours_pending {
            // The hold ran out: renew it at the same point.
            if let Some(last) = self.last {
                self.tally.repinned += 1;
                return self.issue(last);
            }
        }
        self.tally.within += 1;
        Step::default()
    }

    /// The flight ended (or the mode went off): leave the ped as `cfg.end`
    /// says if it was moved; never leave it pinned.
    fn release(&mut self, cfg: &Config, inp: &Inputs) -> Step {
        if !self.engaged {
            return Step::default();
        }
        self.engaged = false;
        let pinned = std::mem::take(&mut self.pinned);
        let moved = self.moves > 0;
        let start = self.start.take();
        let last = self.last.take();
        let ours = self.ours.take();
        self.dist = None;
        if !moved {
            return Step::default();
        }
        // The teleport slot holds one request: if it is someone else's, ours
        // is already gone and theirs is not touched.
        let foreign = inp.pending.is_some() && inp.pending != ours;
        // Refused: no request, and a pin of ours is dropped, not left running.
        let refused = Step { cmd: None, cancel_pin: pinned && !foreign };
        if gate(inp, false).is_err() || foreign {
            self.tally.release_refused += 1;
            return refused;
        }
        let under_camera = inp
            .pose
            .and_then(|p| place(Mode::Ground, p, cfg.behind_m))
            .map(|c| Cmd { hold: HOLD_GROUND, ..c })
            .or(last.map(|l| Cmd { z: None, hold: HOLD_GROUND, ..l }));
        let cmd = match (cfg.end, start) {
            (End::Start, Some((x, y, z))) if in_range(f64::from(x), f64::from(y)) => Some(Cmd {
                x,
                y,
                z: Some(z.clamp(Z_MIN as f32, Z_MAX as f32)),
                heading: under_camera.map_or(0.0, |c| c.heading),
                hold: HOLD_GROUND,
            }),
            _ => under_camera,
        };
        match cmd {
            Some(cmd) => {
                self.tally.releases += 1;
                if cmd.z.is_none() {
                    // Put at the heightmap's height: let it down from there.
                    self.landing = Some(Landing { heading: cmd.heading, anchor: None, prev: 0.0, still: 0, ticks: 0, catches: 0, top: None });
                }
                Step { cmd: Some(cmd), cancel_pin: false }
            }
            None => {
                self.tally.release_refused += 1;
                refused
            }
        }
    }
}

impl Follow {
    /// Whether a landing is running.
    pub fn landing(&self) -> bool {
        self.landing.is_some()
    }

    /// One tick of the landing: the ped falls from where the release put it;
    /// every `LAND_DROP_M` of fall it is stopped where it is, until its
    /// height stays still (it stands). Never moves it sideways or up.
    fn land(&mut self, inp: &Inputs) -> Step {
        let Some(mut l) = self.landing else {
            return Step::default();
        };
        if inp.pending.is_some() {
            if inp.pending != self.ours {
                self.landing = None;
                self.events.push("bench camera follow: landing left to another teleport request".into());
            }
            // Ours: the hold still runs.
            return Step::default();
        }
        if gate(inp, false).is_err() {
            return Step::default();
        }
        let Some((x, y, z)) = inp.ped else {
            return Step::default();
        };
        l.ticks += 1;
        let mut step = Step::default();
        let mut done = None;
        if !z.is_finite() || l.ticks > LAND_TICKS_MAX {
            done = Some("gave up (no still ground found)");
        } else if let Some(a) = l.anchor {
            if (z - l.prev).abs() < LAND_STILL_M {
                l.still += 1;
            } else {
                l.still = 0;
            }
            l.prev = z;
            if l.still >= LAND_STILL_TICKS {
                done = Some("the player stands");
            } else if a - z > LAND_DROP_M && in_range(f64::from(x), f64::from(y)) {
                l.catches += 1;
                l.anchor = None;
                l.still = 0;
                step.cmd = Some(Cmd { x, y, z: Some(z.clamp(Z_MIN as f32, Z_MAX as f32)), heading: l.heading, hold: LAND_HOLD });
            }
        } else {
            l.anchor = Some(z);
            l.top.get_or_insert(z);
            l.prev = z;
            l.still = 0;
        }
        match done {
            Some(what) => {
                self.landing = None;
                self.events.push(format!(
                    "bench camera follow: landing: {what} at z {z:.1} after {} catches, {:.1} m below the release height, {:.1} s",
                    l.catches,
                    l.top.map_or(0.0, |t| t - z),
                    f64::from(l.ticks) * 0.035,
                ));
            }
            None => self.landing = Some(l),
        }
        step
    }
}

// ---- the report ----

/// The per-second log line: `d` the counts of the second, `frames` the
/// frames flown (hook frames written), `dist` the last camera-ped distance,
/// `worst` the worst of the second.
pub fn report_line(mode: Mode, d: Tally, frames: u64, dist: Option<f64>, worst: f64, error: Option<&str>) -> String {
    let dist_text = dist.map_or("n/a".to_string(), |v| format!("{v:.1} m"));
    let mut line = format!(
        "bench camera follow ({}): 1 s: flying frames {frames}, ticks {} = moved {} + within {} + re-pinned {} + deferred {} + refused (vehicle {}, hook {}, other {}); unaccounted {}; camera-ped {dist_text} (worst {worst:.1} m); releases {} (refused {})",
        mode.name(),
        d.ticks,
        d.moved,
        d.within,
        d.repinned,
        d.deferred,
        d.vehicle,
        d.hook,
        d.other,
        d.unaccounted(),
        d.releases,
        d.release_refused,
    );
    if let Some(e) = error {
        line.push_str(&format!("; last teleport: {e}"));
    }
    line
}

// ---- the live driver ----

struct Driver {
    config: Config,
    follow: Option<Follow>,
    /// The last line: when, the counts then, frames written then, whether a flight was on.
    report: Option<(Instant, Tally, u64, bool)>,
    /// The newest request, until its outcome was read.
    watch: Option<u64>,
    last_error: Option<String>,
}

static DRIVER: Mutex<Driver> =
    Mutex::new(Driver { config: Config::new(), follow: None, report: None, watch: None, last_error: None });

fn driver() -> std::sync::MutexGuard<'static, Driver> {
    DRIVER.lock().unwrap_or_else(|e| e.into_inner())
}

/// Changes what is asked for (the control port).
pub fn set(change: impl FnOnce(&mut Config)) {
    change(&mut driver().config);
}

fn live_inputs(config: &Config, flying: bool) -> Inputs {
    Inputs {
        flying,
        mode: config.mode,
        pose: super::fly::pose(),
        ped: crate::vehicle::pose().map(|p| (p.x, p.y, p.z)),
        seat: super::player_read(),
        hook: crate::teleport::placed(),
        pending: crate::teleport::pending(),
    }
}

/// One step of the machine, and what it asks for handed to the title's main thread.
fn advance(d: &mut Driver, inp: &Inputs) -> Step {
    let config = d.config;
    let follow = d.follow.get_or_insert_default();
    let step = follow.tick(&config, inp);
    if let Some(c) = step.cmd {
        let seq = crate::teleport::submit([c.x, c.y], c.z, c.heading, c.hold);
        follow.sent(seq);
        d.watch = Some(seq);
    } else if step.cancel_pin {
        crate::teleport::cancel();
    }
    step
}

/// One tick of the bench camera's thread; the lines to log (usually none). Off and nothing moved:
/// nothing is read.
pub fn tick(now: Instant) -> Vec<String> {
    let mut d = driver();
    let idle = d.follow.as_ref().is_none_or(|f| !f.engaged() && !f.landing());
    if d.config.mode == Mode::Off && idle {
        d.report = None;
        return Vec::new();
    }
    let inp = live_inputs(&d.config, super::fly::flying());
    advance(&mut d, &inp);
    if let Some(done) = d.watch.and_then(crate::teleport::outcome) {
        d.watch = None;
        d.last_error = done.err().map(str::to_owned);
    }
    let flying = inp.flying && inp.mode != Mode::Off;
    let frames = super::fly::counts().1;
    let error = d.last_error.clone();
    let Driver { follow, report, .. } = &mut *d;
    let follow = follow.get_or_insert_default();
    let mut out = std::mem::take(&mut follow.events);
    match *report {
        Some((at, ..)) if now.duration_since(at) < Duration::from_secs(1) => {}
        before => {
            if let Some((_, before, frames_before, was)) = before
                && (flying || was)
            {
                let worst = follow.take_worst();
                let counts = follow.tally.since(before);
                out.push(report_line(inp.mode, counts, frames.saturating_sub(frames_before), follow.dist, worst, error.as_deref()));
            }
            *report = Some((now, follow.tally, frames, flying));
        }
    }
    out
}

/// The flight was ended by the port: the player is let go now, before the port's reply, so a run that
/// teleports the player next always comes later.
pub fn on_end() -> Option<String> {
    let mut d = driver();
    if !d.follow.as_ref().is_some_and(Follow::engaged) {
        return None;
    }
    let refused = |d: &Driver| d.follow.as_ref().map_or(0, |f| f.tally.release_refused);
    let before = refused(&d);
    let inp = live_inputs(&d.config, false);
    let step = advance(&mut d, &inp);
    let what = match step.cmd {
        Some(c) => format!(
            "the player is left at ({:.1}, {:.1}, {})",
            c.x,
            c.y,
            c.z.map_or("the ground".to_owned(), |z| format!("{z:.1}"))
        ),
        None if refused(&d) > before => format!("letting the player down was refused{}", if step.cancel_pin { ", its pin dropped" } else { "" }),
        None => "the player was not moved".to_owned(),
    };
    Some(format!("bench camera follow: flight ended: {what}"))
}

/// What the port's `follow` says.
pub struct Snapshot {
    pub config: Config,
    pub engaged: bool,
    pub landing: bool,
    pub moves: u64,
    pub tally: Tally,
    pub dist: Option<f64>,
    pub last_error: Option<String>,
}

pub fn snapshot() -> Snapshot {
    let d = driver();
    let f = d.follow.as_ref();
    Snapshot {
        config: d.config,
        engaged: f.is_some_and(Follow::engaged),
        landing: f.is_some_and(Follow::landing),
        moves: f.map_or(0, Follow::moves),
        tally: f.map_or(Tally::default(), |f| f.tally),
        dist: f.and_then(|f| f.dist),
        last_error: d.last_error.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    const OK_SEAT: PlayerRead = PlayerRead { paused: false, seat: Seat::None };

    fn pose(x: f64, y: f64, z: f64, yaw: f32) -> Pose {
        Pose { x, y, z, yaw, pitch: 0.0 }
    }

    fn inp(mode: Mode, pose: Pose, ped: (f32, f32, f32)) -> Inputs {
        Inputs { flying: true, mode, pose: Some(pose), ped: Some(ped), seat: Some(OK_SEAT), hook: true, pending: None }
    }

    fn cfg() -> Config {
        Config { mode: Mode::Behind, ..Config::new() }
    }

    type TickFn = dyn Fn(&mut Follow, &Config, &Inputs) -> Step;

    fn real(f: &mut Follow, c: &Config, i: &Inputs) -> Step {
        f.tick(c, i)
    }

    /// Runs `scenario` and says whether it held (a panic = it did not).
    fn holds(scenario: fn(&TickFn), tick: &TickFn) -> bool {
        catch_unwind(AssertUnwindSafe(|| scenario(tick))).is_ok()
    }

    // ---- placement behind the camera ----

    #[test]
    fn behind_is_behind_at_the_cameras_height() {
        for yaw_deg in [-170.0f32, -90.0, -30.0, 0.0, 45.0, 90.0, 135.0, 180.0] {
            let yaw = yaw_deg.to_radians();
            for pitch_deg in [-80.0f32, -30.0, 0.0, 30.0, 80.0] {
                let p = Pose { x: 100.0, y: -200.0, z: 55.0, yaw, pitch: pitch_deg.to_radians() };
                let cmd = place(Mode::Behind, p, 4.0).unwrap();
                // The title's forward row (fly::rows).
                let fwd = (f64::from(-yaw.sin() * p.pitch.cos()), f64::from(yaw.cos() * p.pitch.cos()), f64::from(p.pitch.sin()));
                let rel = (f64::from(cmd.x) - p.x, f64::from(cmd.y) - p.y);
                let along = rel.0 * fwd.0 + rel.1 * fwd.1;
                assert!(along < 0.0, "behind the camera, not in front: yaw {yaw_deg} pitch {pitch_deg}: {along}");
                assert!(((rel.0 * rel.0 + rel.1 * rel.1).sqrt() - 4.0).abs() < 1e-3, "4 m away horizontally");
                assert_eq!(cmd.z, Some(55.0), "at the camera's height whatever the pitch");
                assert_eq!(cmd.hold, HOLD_BEHIND);
            }
        }
        // Spelled out: yaw 0 looks along +Y, so behind is -Y; yaw 90 deg looks along -X.
        let c = place(Mode::Behind, pose(0.0, 0.0, 10.0, 0.0), 4.0).unwrap();
        assert!((c.x - 0.0).abs() < 1e-4 && (c.y + 4.0).abs() < 1e-4, "{c:?}");
        let c = place(Mode::Behind, pose(0.0, 0.0, 10.0, std::f32::consts::FRAC_PI_2), 4.0).unwrap();
        assert!((c.x - 4.0).abs() < 1e-4 && c.y.abs() < 1e-4, "{c:?}");
    }

    /// Must fail: the point in FRONT of the camera, and the 3D version that
    /// follows the pitch up or down, are not "behind at the camera's height".
    #[test]
    fn a_front_point_and_a_pitched_point_are_not_behind() {
        fn front(cam: (f64, f64, f64), yaw: f32, d: f64) -> (f64, f64, f64) {
            behind_point(cam, yaw, -d)
        }
        fn pitched(cam: (f64, f64, f64), yaw: f32, d: f64) -> (f64, f64, f64) {
            let (s, c) = f64::from(yaw).sin_cos();
            let pitch = -1.2f64; // looking steeply down: behind along the view is UP
            (cam.0 + d * s * pitch.cos(), cam.1 - d * c * pitch.cos(), cam.2 + d * pitch.sin().abs())
        }
        let cam = (10.0, 20.0, 30.0);
        let yaw = 0.7f32;
        let ok = behind_point(cam, yaw, 4.0);
        let (s, c) = f64::from(yaw).sin_cos();
        let fwd = (-s, c);
        let along = |p: (f64, f64, f64)| (p.0 - cam.0) * fwd.0 + (p.1 - cam.1) * fwd.1;
        assert!(along(ok) < 0.0 && ok.2 == cam.2);
        assert!(along(front(cam, yaw, 4.0)) > 0.0, "the front mutant is caught by the along check");
        assert!(pitched(cam, yaw, 4.0).2 != cam.2, "the pitched mutant is caught by the height check");
    }

    #[test]
    fn out_of_range_places_are_refused() {
        assert!(place(Mode::Behind, pose(f64::NAN, 0.0, 0.0, 0.0), 4.0).is_none());
        assert!(place(Mode::Behind, pose(200_000.0, 0.0, 0.0, 0.0), 4.0).is_none());
        assert!(place(Mode::Ground, pose(0.0, -130_001.0, 0.0, 0.0), 4.0).is_none());
        assert!(place(Mode::Off, pose(0.0, 0.0, 0.0, 0.0), 4.0).is_none());
        // z is clamped into the teleport's range, not refused.
        assert_eq!(place(Mode::Behind, pose(0.0, 0.0, 50_000.0, 0.0), 4.0).unwrap().z, Some(10_000.0));
        assert_eq!(place(Mode::Behind, pose(0.0, 0.0, -9_000.0, 0.0), 4.0).unwrap().z, Some(-500.0));
        // Ground: no z, the loader's heightmap.
        let g = place(Mode::Ground, pose(5.0, 6.0, 300.0, 1.0), 4.0).unwrap();
        assert_eq!((g.x, g.y, g.z, g.hold), (5.0, 6.0, None, HOLD_BEHIND));
    }

    // ---- the threshold ----

    #[test]
    fn the_threshold_is_3d_behind_and_horizontal_on_the_ground() {
        let cam = (0.0, 0.0, 300.0);
        let ped = (0.0f32, 3.0f32, 0.0f32);
        // Behind: 300 m up is far; on the ground the same camera is 3 m away.
        assert!(needs_move(Mode::Behind, cam, ped, 25.0));
        assert!(!needs_move(Mode::Ground, cam, ped, 25.0));
        // Exactly N is not past N.
        assert!(!needs_move(Mode::Ground, (25.0, 0.0, 0.0), (0.0, 0.0, 0.0), 25.0));
        assert!(needs_move(Mode::Ground, (25.01, 0.0, 0.0), (0.0, 0.0, 0.0), 25.0));
        assert!(!needs_move(Mode::Off, cam, ped, 1.0), "off never moves");
    }

    // ---- the machine ----

    fn scenario_engage_move_hold_repin(t: &TickFn) {
        let c = cfg();
        let mut f = Follow::default();
        let far = pose(1000.0, 2000.0, 80.0, 0.0);
        // Engage far from the ped: one move to the point behind, pinned.
        let s = t(&mut f, &c, &inp(Mode::Behind, far, (0.0, 0.0, 10.0)));
        let cmd = s.cmd.expect("engaging far from the ped moves it once");
        assert_eq!((cmd.x, cmd.y, cmd.z, cmd.hold), (1000.0, 1996.0, Some(80.0), HOLD_BEHIND));
        f.sent(7);
        // The ped is there now and our hold runs: nothing to do.
        let mut i = inp(Mode::Behind, far, (1000.0, 1996.0, 80.0));
        i.pending = Some(7);
        assert_eq!(t(&mut f, &c, &i).cmd, None);
        // A small drift of the camera (10 m): still within N, nothing.
        let mut i = inp(Mode::Behind, pose(1010.0, 2000.0, 80.0, 0.0), (1000.0, 1996.0, 80.0));
        i.pending = Some(7);
        assert_eq!(t(&mut f, &c, &i).cmd, None);
        // The hold ran out while the flight goes on: renewed at the same point.
        let mut i = inp(Mode::Behind, pose(1010.0, 2000.0, 80.0, 0.0), (1000.0, 1996.0, 80.0));
        i.pending = None;
        let s = t(&mut f, &c, &i);
        let again = s.cmd.expect("a hold that ran out is renewed");
        assert_eq!((again.x, again.y, again.z, again.hold), (1000.0, 1996.0, Some(80.0), HOLD_BEHIND));
        f.sent(8);
        // The camera flew 60 m on: the ped follows to the new point behind.
        let mut i = inp(Mode::Behind, pose(1060.0, 2000.0, 80.0, 0.0), (1000.0, 1996.0, 80.0));
        i.pending = Some(8);
        let s = t(&mut f, &c, &i);
        assert_eq!(s.cmd.map(|c| (c.x, c.y)), Some((1060.0, 1996.0)));
    }

    #[test]
    fn engage_move_hold_and_renew() {
        scenario_engage_move_hold_repin(&real);
    }

    /// Must fail: a machine that never moves, one that moves every tick (ignores
    /// the threshold), and one that never renews the pin.
    #[test]
    fn mutants_of_the_move_logic_are_caught() {
        let never: &TickFn = &|f, c, i| Step { cmd: None, ..f.tick(c, i) };
        assert!(!holds(scenario_engage_move_hold_repin, never), "never moving must be caught");
        let always: &TickFn = &|f, c, i| {
            let mut zero = *c;
            zero.threshold_m = 0.0;
            f.tick(&zero, i)
        };
        assert!(!holds(scenario_engage_move_hold_repin, always), "ignoring the threshold must be caught");
        let no_renew: &TickFn = &|f, c, i| {
            let mut i2 = *i;
            // Pretends the hold is still running, so nothing renews it.
            if i2.pending.is_none() && f.moves() > 0 {
                i2.pending = Some(7);
            }
            f.tick(c, &i2)
        };
        assert!(!holds(scenario_engage_move_hold_repin, no_renew), "never renewing must be caught");
        assert!(holds(scenario_engage_move_hold_repin, &real));
    }

    #[test]
    fn a_ped_already_near_the_camera_is_not_moved() {
        // A bench pose beside the spot the player was put on: switch on or not, nothing moves, nothing is
        // released, so the experiment's player stays on its spot.
        fn scenario(t: &TickFn) {
            for mode in [Mode::Behind, Mode::Ground] {
                let c = cfg();
                let mut f = Follow::default();
                let cam = Pose { x: -860.467, y: 157.195, z: 60.399, yaw: 1.168, pitch: -0.348 };
                for _ in 0..50 {
                    let s = t(&mut f, &c, &inp(mode, cam, (-870.149, 153.0, 64.04)));
                    assert_eq!(s, Step::default(), "{mode:?}: the player stays on the spot");
                }
                // The harness ends the flight (`freecam off`): nothing to release.
                let mut off = inp(mode, cam, (-870.149, 153.0, 64.04));
                off.flying = false;
                assert_eq!(t(&mut f, &c, &off), Step::default(), "{mode:?}: a flight that moved nothing releases nothing");
                assert_eq!(f.moves(), 0);
            }
        }
        scenario(&real);
        // Must fail: a machine that always moves once at engage (the brief's
        // plain reading) or always releases at the end disturbs the benchmark.
        let eager: &TickFn = &|f, c, i| {
            let s = f.tick(c, i);
            if s.cmd.is_none() && i.flying && f.moves() == 0 {
                return Step { cmd: place(i.mode, i.pose.unwrap(), c.behind_m), cancel_pin: false };
            }
            s
        };
        assert!(!holds(scenario, eager), "an unconditional move at engage must be caught");
    }

    #[test]
    fn another_requests_teleport_is_never_replaced() {
        let c = cfg();
        let mut f = Follow::default();
        let far = pose(1000.0, 2000.0, 80.0, 0.0);
        f.tick(&c, &inp(Mode::Behind, far, (0.0, 0.0, 10.0)));
        f.sent(7);
        // Someone else's request (8) is in the slot, the ped is far: deferred.
        let mut i = inp(Mode::Behind, far, (0.0, 0.0, 10.0));
        i.pending = Some(8);
        assert_eq!(f.tick(&c, &i), Step::default());
        assert_eq!(f.tick(&c, &i), Step::default());
        assert_eq!(f.tally.deferred, 2);
        // Theirs is done: we move again.
        i.pending = None;
        assert!(f.tick(&c, &i).cmd.is_some());
    }

    #[test]
    fn leaving_behind_for_ground_drops_the_pin() {
        let c = cfg();
        let mut f = Follow::default();
        let cam = pose(0.0, 500.0, 120.0, 0.0);
        assert!(f.tick(&c, &inp(Mode::Behind, cam, (0.0, 0.0, 10.0))).cmd.is_some());
        f.sent(1);
        // The user sets ground while the pin runs: the ped is within N (3D is
        // gone), yet it must come down to the ground under the camera now.
        let mut i = inp(Mode::Ground, cam, (0.0, 496.0, 120.0));
        i.pending = Some(1);
        let cmd = f.tick(&c, &i).cmd.expect("the pin is dropped");
        assert_eq!((cmd.z, cmd.hold), (None, HOLD_BEHIND));
        // The ground point is pinned too (the height with no z is the cell's
        // maximum: released, the ped fell from it): its hold is renewed.
        f.sent(2);
        let mut i = inp(Mode::Ground, cam, (0.0, 500.0, 12.0));
        i.pending = None;
        let again = f.tick(&c, &i).cmd.expect("the ground pin is renewed");
        assert_eq!((again.z, again.hold), (None, HOLD_BEHIND));
    }

    // ---- release ----

    fn scenario_release_leaves_the_ped_on_the_ground(t: &TickFn) {
        let c = Config { end: End::Ground, ..cfg() };
        let mut f = Follow::default();
        let start = (-870.0f32, 153.0f32, 64.0f32);
        assert!(t(&mut f, &c, &inp(Mode::Behind, pose(300.0, 400.0, 90.0, 0.5), start)).cmd.is_some());
        f.sent(3);
        // The flight ends (flying false), the pin is ours and running.
        let mut end = inp(Mode::Behind, pose(300.0, 400.0, 90.0, 0.5), (300.0, 400.0, 90.0));
        end.flying = false;
        end.pending = Some(3);
        let s = t(&mut f, &c, &end);
        let cmd = s.cmd.expect("a moved ped is released");
        assert_eq!((cmd.x, cmd.y, cmd.z, cmd.hold), (300.0, 400.0, None, HOLD_GROUND), "on the ground under the camera, not in the air");
        assert!(!s.cancel_pin);
        // Once: a second tick after the end does nothing.
        assert_eq!(t(&mut f, &c, &end), Step::default());
        assert!(!f.engaged());
    }

    #[test]
    fn release_leaves_the_ped_on_the_ground_under_the_camera() {
        scenario_release_leaves_the_ped_on_the_ground(&real);
        // Must fail: a machine that never releases leaves the ped pinned in the air.
        let never: &TickFn = &|f, c, i| if i.flying { f.tick(c, i) } else { Step { cmd: None, ..f.tick(c, i) } };
        assert!(!holds(scenario_release_leaves_the_ped_on_the_ground, never));
        // ... and one that releases at the camera's height (z kept) too.
        let in_air: &TickFn = &|f, c, i| {
            let mut s = f.tick(c, i);
            if let (false, Some(cmd)) = (i.flying, s.cmd.as_mut()) {
                cmd.z = Some(90.0);
            }
            s
        };
        assert!(!holds(scenario_release_leaves_the_ped_on_the_ground, in_air));
    }

    #[test]
    fn end_start_returns_the_ped_to_where_it_stood() {
        let c = Config { end: End::Start, ..cfg() };
        let mut f = Follow::default();
        let start = (-870.0f32, 153.0f32, 64.0f32);
        f.tick(&c, &inp(Mode::Ground, pose(300.0, 400.0, 90.0, 0.5), start));
        f.sent(1);
        let mut end = inp(Mode::Ground, pose(300.0, 400.0, 90.0, 0.5), (300.0, 400.0, 12.0));
        end.flying = false;
        end.pending = Some(1);
        let cmd = f.tick(&c, &end).cmd.unwrap();
        assert_eq!((cmd.x, cmd.y, cmd.z, cmd.hold), (-870.0, 153.0, Some(64.0), HOLD_GROUND));
    }

    #[test]
    fn the_mode_going_off_mid_flight_releases() {
        let c = Config { end: End::Ground, ..cfg() };
        let mut f = Follow::default();
        f.tick(&c, &inp(Mode::Behind, pose(300.0, 400.0, 90.0, 0.5), (0.0, 0.0, 10.0)));
        f.sent(1);
        // Flying still, the mode set off: released like a flight end.
        let mut i = inp(Mode::Off, pose(300.0, 400.0, 90.0, 0.5), (300.0, 396.0, 90.0));
        i.pending = Some(1);
        let cmd = f.tick(&c, &i).cmd.expect("off releases a moved ped");
        assert_eq!((cmd.x, cmd.y, cmd.z), (300.0, 400.0, None));
    }

    // ---- refusals: vehicle, hook, other ----

    fn scenario_vehicle_refused(t: &TickFn) {
        let c = cfg();
        for seat in [Seat::Driver, Seat::Passenger, Seat::AircraftPilot] {
            let mut f = Follow::default();
            let mut i = inp(Mode::Behind, pose(1000.0, 2000.0, 80.0, 0.0), (0.0, 0.0, 10.0));
            i.seat = Some(PlayerRead { paused: false, seat });
            for _ in 0..3 {
                assert_eq!(t(&mut f, &c, &i), Step::default(), "{seat:?}: nothing is done in a vehicle");
            }
            assert_eq!(f.tally.vehicle, 3, "{seat:?}: counted as refused");
            assert_eq!(f.tally.moved, 0);
            assert_eq!(f.tally.unaccounted(), 0);
        }
    }

    #[test]
    fn a_ped_in_a_vehicle_is_never_moved() {
        scenario_vehicle_refused(&real);
        // Must fail: a machine that ignores the seat moves the ped out of the car.
        let blind: &TickFn = &|f, c, i| {
            let mut i2 = *i;
            i2.seat = Some(OK_SEAT);
            f.tick(c, &i2)
        };
        assert!(!holds(scenario_vehicle_refused, blind));
    }

    #[test]
    fn hook_unknown_seat_pause_and_missing_data_are_refused_and_counted() {
        let c = cfg();
        let base = inp(Mode::Behind, pose(1000.0, 2000.0, 80.0, 0.0), (0.0, 0.0, 10.0));
        let mut f = Follow::default();
        let mut i = base;
        i.hook = false;
        assert_eq!(f.tick(&c, &i), Step::default());
        assert_eq!(f.tally.hook, 1);
        i = base;
        i.seat = None; // no reader: unknown seat, fail closed
        assert_eq!(f.tick(&c, &i), Step::default());
        i.seat = Some(PlayerRead { paused: true, seat: Seat::None });
        assert_eq!(f.tick(&c, &i), Step::default());
        i = base;
        i.ped = None;
        assert_eq!(f.tick(&c, &i), Step::default());
        i = base;
        i.pose = None;
        assert_eq!(f.tick(&c, &i), Step::default());
        i = base;
        i.pose = Some(pose(f64::NAN, 0.0, 0.0, 0.0));
        assert_eq!(f.tick(&c, &i), Step::default());
        assert_eq!((f.tally.hook, f.tally.other, f.tally.moved), (1, 5, 0));
        assert_eq!(f.tally.unaccounted(), 0);
    }

    #[test]
    fn a_refused_release_never_leaves_the_pin_running() {
        let c = cfg();
        for refuse in ["hook", "vehicle"] {
            let mut f = Follow::default();
            f.tick(&c, &inp(Mode::Behind, pose(300.0, 400.0, 90.0, 0.5), (0.0, 0.0, 10.0)));
            f.sent(5);
            let mut end = inp(Mode::Behind, pose(300.0, 400.0, 90.0, 0.5), (300.0, 396.0, 90.0));
            end.flying = false;
            end.pending = Some(5);
            match refuse {
                "hook" => end.hook = false,
                _ => end.seat = Some(PlayerRead { paused: false, seat: Seat::Driver }),
            }
            let s = f.tick(&c, &end);
            assert_eq!(s.cmd, None, "{refuse}: nothing to queue");
            assert!(s.cancel_pin, "{refuse}: our pin is cancelled, not left in the air");
            assert_eq!(f.tally.release_refused, 1);
        }
        // Someone else's request is in the slot: it is not cancelled.
        let mut f = Follow::default();
        f.tick(&c, &inp(Mode::Behind, pose(300.0, 400.0, 90.0, 0.5), (0.0, 0.0, 10.0)));
        f.sent(5);
        let mut end = inp(Mode::Behind, pose(300.0, 400.0, 90.0, 0.5), (300.0, 396.0, 90.0));
        end.flying = false;
        end.pending = Some(9);
        assert_eq!(f.tick(&c, &end), Step::default());
    }

    // ---- the counters ----

    /// Every active tick is in exactly one class, over a long scripted run that
    /// touches every branch. (A small deterministic generator; no randomness.)
    #[test]
    fn unaccounted_is_zero_over_a_scripted_run() {
        let c = cfg();
        let mut f = Follow::default();
        let mut s = 12345u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as u32
        };
        let mut seq = 0u64;
        for _ in 0..4000 {
            let r = next();
            let mode = [Mode::Behind, Mode::Ground, Mode::Off][(r % 3) as usize];
            let mut i = inp(
                mode,
                pose(f64::from(next() % 400) - 200.0, f64::from(next() % 400) - 200.0, f64::from(next() % 200), (next() % 7) as f32 - 3.0),
                ((next() % 300) as f32 - 150.0, (next() % 300) as f32 - 150.0, (next() % 100) as f32),
            );
            i.flying = next() % 11 != 0;
            i.hook = next() % 13 != 0;
            i.seat = match next() % 9 {
                0 => Some(PlayerRead { paused: false, seat: Seat::Driver }),
                1 => None,
                2 => Some(PlayerRead { paused: true, seat: Seat::None }),
                _ => Some(OK_SEAT),
            };
            if next() % 5 == 0 {
                i.ped = None;
            }
            i.pending = match next() % 4 {
                0 => Some(seq),
                1 => Some(seq + 100),
                _ => None,
            };
            if let Some(cmd) = f.tick(&c, &i).cmd {
                let _ = cmd;
                seq += 1;
                f.sent(seq);
            }
            assert_eq!(f.tally.unaccounted(), 0, "after {:?}", f.tally);
        }
        assert!(f.tally.ticks > 1000 && f.tally.moved > 10 && f.tally.vehicle > 10 && f.tally.deferred > 10, "{:?}", f.tally);
        assert!(f.tally.releases > 0 && f.tally.hook > 10 && f.tally.other > 10 && f.tally.within > 0, "{:?}", f.tally);
    }

    /// Must fail: a tally with a tick that fell in no class reads unaccounted.
    #[test]
    fn a_tick_in_no_class_is_unaccounted() {
        let t = Tally { ticks: 10, moved: 2, within: 3, repinned: 1, deferred: 1, vehicle: 1, hook: 1, other: 0, ..Tally::default() };
        assert_eq!(t.unaccounted(), 1);
        assert_eq!(Tally { other: 1, ..t }.unaccounted(), 0);
    }

    #[test]
    fn the_report_line_names_every_class_and_the_distance() {
        let t = Tally { ticks: 29, moved: 1, within: 25, repinned: 1, deferred: 0, vehicle: 2, hook: 0, other: 0, releases: 0, release_refused: 0 };
        let line = report_line(Mode::Behind, t, 58, Some(3.21), 24.06, None);
        for part in [
            "bench camera follow (behind)",
            "flying frames 58",
            "ticks 29",
            "moved 1",
            "within 25",
            "re-pinned 1",
            "vehicle 2",
            "unaccounted 0",
            "camera-ped 3.2 m",
            "worst 24.1 m",
        ] {
            assert!(line.contains(part), "{part:?} in {line}");
        }
        assert!(report_line(Mode::Ground, t, 0, None, 0.0, Some("no local player")).ends_with("last teleport: no local player"));
        // Must fail: an unaccounted tick shows in the line.
        let bad = Tally { ticks: 30, ..t };
        assert!(report_line(Mode::Behind, bad, 1, None, 0.0, None).contains("unaccounted 1"));
    }

    // ---- what is asked for ----

    #[test]
    fn off_is_the_default_and_does_nothing_whatever_it_sees() {
        let c = Config::new();
        assert_eq!((c.mode, c.end, c.threshold_m, c.behind_m), (Mode::Off, End::Ground, 25.0, 4.0));
        let mut f = Follow::default();
        let i = inp(Mode::Off, pose(1000.0, 2000.0, 80.0, 0.0), (0.0, 0.0, 10.0));
        for _ in 0..10 {
            assert_eq!(f.tick(&c, &i), Step::default());
        }
        assert_eq!(f.tally, Tally::default(), "not even a counted tick");
        // The live one: no flight, the mode off: no line, nothing asked of the title.
        assert!(tick(Instant::now()).is_empty() && on_end().is_none());
        assert_eq!(crate::teleport::pending(), None);
    }

    #[test]
    fn the_ports_words_are_read_and_others_refused() {
        for m in [Mode::Off, Mode::Behind, Mode::Ground] {
            assert_eq!(Mode::parse(m.name()), Some(m));
        }
        for e in [End::Ground, End::Start] {
            assert_eq!(End::parse(e.name()), Some(e));
        }
        for bad in ["", "maybe", "1"] {
            assert!(Mode::parse(bad).is_none() && End::parse(bad).is_none(), "{bad:?}");
        }
    }

    // ---- the landing after a release on the ground ----

    /// Flies, is moved, the flight ends: the release puts the ped at the
    /// heightmap's height. Then the ped "falls" at `fall` m a tick to `ground`.
    /// Returns the deepest single drop between two catches and the machine.
    fn land_run(t: &TickFn, fall: f32, ground: f32) -> (f32, Follow, u32) {
        let c = Config { mode: Mode::Ground, ..Config::new() };
        assert_eq!(c.end, End::Ground, "the default end is the ground under the camera, not the start spot");
        let mut f = Follow::default();
        let p = pose(500.0, 500.0, 300.0, 0.0);
        let s = t(&mut f, &c, &inp(Mode::Ground, p, (0.0, 0.0, 10.0)));
        assert!(s.cmd.is_some(), "moved under the camera");
        f.sent(1);
        let mut end = inp(Mode::Ground, p, (500.0, 500.0, 200.0));
        end.flying = false;
        let s = t(&mut f, &c, &end);
        let cmd = s.cmd.expect("released under the camera");
        assert_eq!((cmd.z, cmd.hold), (None, HOLD_GROUND));
        assert!((cmd.x - 500.0).abs() < 1e-3 && (cmd.y - 500.0).abs() < 1e-3, "not at the start spot");
        f.sent(2);
        let (mut z, mut from, mut worst, mut cmds) = (200.0f32, 200.0f32, 0.0f32, 0u32);
        for _ in 0..4000 {
            let mut i = end;
            i.ped = Some((500.0, 500.0, z));
            let s = t(&mut f, &c, &i);
            if let Some(cmd) = s.cmd {
                cmds += 1;
                assert_eq!(cmd.z, Some(z), "caught where it is, never lifted or moved sideways");
                assert_eq!((cmd.x, cmd.y, cmd.hold), (500.0, 500.0, LAND_HOLD));
                f.sent(u64::from(cmds) + 2);
                from = z;
            }
            worst = worst.max(from - z);
            z = (z - fall).max(ground);
        }
        (worst, f, cmds)
    }

    fn scenario_landing_in_short_drops(t: &TickFn) {
        let (worst, f, cmds) = land_run(t, 0.4, 120.0);
        assert!(worst <= LAND_DROP_M + 0.4 + 1e-3, "no drop deeper than the limit plus one tick: {worst}");
        assert!(cmds >= 25, "80 m came down in many catches: {cmds}");
        assert!(!f.landing(), "it stands: the landing is over");
        assert!(f.events.iter().any(|e| e.contains("the player stands")), "{:?}", f.events);
    }

    #[test]
    fn a_released_ped_comes_down_in_short_drops_and_then_is_left_alone() {
        scenario_landing_in_short_drops(&real);
        // MUTANT: the old release (no landing): one 80 m fall.
        let no_landing: &TickFn = &|f, c, i| if !i.flying && !f.engaged() { Step::default() } else { f.tick(c, i) };
        assert!(!holds(scenario_landing_in_short_drops, no_landing));
    }

    #[test]
    fn a_ped_that_already_stands_is_not_touched() {
        let (worst, f, cmds) = land_run(&real, 0.4, 200.0);
        assert_eq!((worst, cmds), (0.0, 0));
        assert!(!f.landing());
    }

    #[test]
    fn the_landing_yields_to_another_teleport_and_to_a_new_flight() {
        let c = Config { mode: Mode::Ground, ..Config::new() };
        let p = pose(500.0, 500.0, 300.0, 0.0);
        let mut f = Follow::default();
        f.tick(&c, &inp(Mode::Ground, p, (0.0, 0.0, 10.0)));
        f.sent(1);
        let mut end = inp(Mode::Ground, p, (500.0, 500.0, 200.0));
        end.flying = false;
        f.tick(&c, &end);
        f.sent(2);
        assert!(f.landing());
        // Our own hold runs: nothing.
        let mut i = end;
        i.pending = Some(2);
        assert_eq!(f.tick(&c, &i), Step::default());
        assert!(f.landing());
        // Someone else's request: the landing is theirs now.
        i.pending = Some(9);
        assert_eq!(f.tick(&c, &i), Step::default());
        assert!(!f.landing());
        // In a vehicle: no catch.
        let mut g = Follow::default();
        g.tick(&c, &inp(Mode::Ground, p, (0.0, 0.0, 10.0)));
        g.sent(1);
        g.tick(&c, &end);
        g.sent(2);
        g.tick(&c, &end);
        let mut v = end;
        v.ped = Some((500.0, 500.0, 100.0));
        v.seat = Some(PlayerRead { paused: false, seat: Seat::Driver });
        assert_eq!(g.tick(&c, &v).cmd, None);
        // A new flight ends the landing.
        g.tick(&c, &inp(Mode::Ground, p, (500.0, 500.0, 100.0)));
        assert!(!g.landing());
    }
}
