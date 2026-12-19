//! A bench drive along a recorded path, for runs nobody plays. Two
//! switches, both off by default:
//!
//! - `LARP_BENCH_PATH_RECORD=<file>`: writes where the player is (or the
//!   vehicle the player sits in) 20 times a second from the world's first
//!   frame on, one line a sample (the path file, below). Run it beside
//!   `LARP_INPUT_RECORD` while somebody drives the route once.
//! - `LARP_BENCH_FOLLOW=<file>`: drives pad slot 0 along such a path:
//!   steers with the left stick toward a point ahead on the path (pure
//!   pursuit, the point further ahead the faster the car goes), holds the
//!   recorded speed with the right trigger (throttle) and the left trigger
//!   (brake), and logs the cross-track error once a second. It starts at
//!   `w` + 12 s (the fade after the world's first frame; the save puts the
//!   player in the driver's seat), logs `bench follow: mark 1` once the car
//!   moves and `bench follow: mark 2` at the path's end, then brakes to a
//!   stop and lets go of the pad. It gives up (logs `bench follow: VOID`
//!   with the reason, lets go of the pad at once and drives no more) when
//!   the car is more than `LARP_BENCH_FOLLOW_LIMIT` metres (8) off the path,
//!   stands still for 5 s once it moved, has not moved 30 s after the start,
//!   the player is not in a vehicle, or no position can be read for 2 s. A
//!   void run has no `mark 2`, so it is never taken for a measurement.
//!
//! The path file (`#` starts a comment, a UTF-8 byte order mark is skipped):
//!
//! ```text
//! w<seconds>s <x> <y> <z> <heading> <speed> <v|f>
//! ```
//!
//! seconds since the world's first frame (`script::world`), position in
//! metres, heading in degrees (0 north, counter-clockwise, as the title has
//! it), speed in metres a second over the last quarter second, and `v` in a
//! vehicle or `f` on foot. Times never go back. The follower uses the
//! samples in a vehicle, drops those within half a metre of the one before
//! (a stop is not held: the car drives on), and needs 20 m of path at least.
//! A bad line refuses the whole file and nothing is driven.
//!
//! The follower runs in the poll thread, over the script (`script`), so a
//! script can still press through the menus before the world; while it
//! drives, its stick and triggers replace the script's and the host's.
//! Positions come from `crate::vehicle::pose` (the title's own entity
//! decode). Speed is measured from the positions over the last quarter
//! second.
//!
//! Units: what the pad does to the car (how far full stick turns the
//! wheels, how hard a full trigger pulls) is the title's and not known
//! here; the gains assume a car turning its wheels ~35 degrees at full
//! stick on a 2.8 m wheelbase. Pure pursuit corrects a wrong guess by
//! itself (the error grows the angle to the point ahead); the tests drive a
//! model car whose steering lock is from 25 to 45 degrees.

use std::collections::VecDeque;
use std::io::Write as _;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use super::{PadState, Source};

/// How often the path is sampled.
const RECORD_EVERY: Duration = Duration::from_millis(50);
/// Over how long speed is measured.
const SPEED_SPAN: f64 = 0.25;

/// One sample of a path file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Sample {
    /// Seconds since the world's first frame.
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub heading: f64,
    pub speed: f64,
    pub in_vehicle: bool,
}

/// A sample as a path file line (no line end).
pub(super) fn format_sample(s: &Sample) -> String {
    let ms = (s.w.max(0.0) * 1000.0) as u64;
    format!(
        "w{}.{:03}s {:.2} {:.2} {:.2} {:.1} {:.2} {}",
        ms / 1000,
        ms % 1000,
        s.x,
        s.y,
        s.z,
        s.heading,
        s.speed,
        if s.in_vehicle { 'v' } else { 'f' }
    )
}

/// The samples of a path file, or the first bad line (from 1) and what is wrong.
pub(super) fn parse_path(text: &str) -> Result<Vec<Sample>, (usize, String)> {
    let mut out: Vec<Sample> = Vec::new();
    for (i, line) in text.trim_start_matches('\u{FEFF}').lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default();
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.is_empty() {
            continue;
        }
        let bad = |e: String| (i + 1, e);
        let [when, x, y, z, heading, speed, seat] = words[..] else {
            return Err(bad(format!(
                "{} words; a sample is `w<seconds>s x y z heading speed v|f`",
                words.len()
            )));
        };
        let w = when
            .strip_prefix('w')
            .and_then(|w| w.strip_suffix('s'))
            .and_then(|w| w.parse::<f64>().ok())
            .filter(|w| w.is_finite() && *w >= 0.0)
            .ok_or_else(|| bad(format!("bad time `{when}` (`w<seconds>s`)")))?;
        let number = |word: &str| {
            word.parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| bad(format!("`{word}` is not a number")))
        };
        let in_vehicle = match seat {
            "v" => true,
            "f" => false,
            _ => return Err(bad(format!("`{seat}` is neither v nor f"))),
        };
        let s = Sample {
            w,
            x: number(x)?,
            y: number(y)?,
            z: number(z)?,
            heading: number(heading)?,
            speed: number(speed)?,
            in_vehicle,
        };
        if s.speed < 0.0 {
            return Err(bad(format!("speed `{speed}` is below 0")));
        }
        if out.last().is_some_and(|p| s.w < p.w) {
            return Err(bad(format!("time `{when}` goes back")));
        }
        out.push(s);
    }
    Ok(out)
}

/// Samples closer than this to the point before are dropped.
const MIN_STEP: f64 = 0.5;
/// The shortest path driven.
const MIN_LENGTH: f64 = 20.0;

/// The path to follow: points in a vehicle, with their distance along the
/// path and the recorded speed there.
#[derive(Clone, Debug)]
pub(super) struct Path {
    x: Vec<f64>,
    y: Vec<f64>,
    /// Distance along the path from its first point.
    s: Vec<f64>,
    /// Recorded speed, averaged over a second around the point.
    v: Vec<f64>,
}

impl Path {
    pub(super) fn new(samples: &[Sample]) -> Result<Path, String> {
        let driven: Vec<&Sample> = samples.iter().filter(|s| s.in_vehicle).collect();
        let mut path = Path {
            x: Vec::new(),
            y: Vec::new(),
            s: Vec::new(),
            v: Vec::new(),
        };
        for p in &driven {
            let step = match (path.x.last(), path.y.last()) {
                (Some(&x), Some(&y)) => (p.x - x).hypot(p.y - y),
                _ => f64::INFINITY,
            };
            if step < MIN_STEP {
                continue;
            }
            let s = path.s.last().map_or(0.0, |s| s + step);
            // The recorded speed around this moment: a second's average.
            let near: Vec<f64> = driven.iter().filter(|q| (q.w - p.w).abs() <= 0.5).map(|q| q.speed).collect();
            path.x.push(p.x);
            path.y.push(p.y);
            path.s.push(s);
            path.v.push(near.iter().sum::<f64>() / near.len().max(1) as f64);
        }
        if path.x.len() < 2 || path.len() < MIN_LENGTH {
            return Err(format!(
                "{} m of path in a vehicle ({} samples of {}); {MIN_LENGTH} m are needed",
                path.len().round(),
                driven.len(),
                samples.len()
            ));
        }
        Ok(path)
    }

    pub(super) fn len(&self) -> f64 {
        self.s.last().copied().unwrap_or(0.0)
    }

    /// The point `s` along the path (clamped to it) and the speed there.
    fn at(&self, s: f64) -> (f64, f64, f64) {
        let s = s.clamp(0.0, self.len());
        let i = self.s.partition_point(|&q| q <= s).clamp(1, self.s.len() - 1);
        let (a, b) = (i - 1, i);
        let span = self.s[b] - self.s[a];
        let t = if span > 0.0 { (s - self.s[a]) / span } else { 0.0 };
        let mix = |v: &[f64]| v[a] + (v[b] - v[a]) * t;
        (mix(&self.x), mix(&self.y), mix(&self.v))
    }

    /// The point on the path nearest `(x, y)`, looking at the segments from
    /// `from` (less two) to `ahead` metres past it: (its segment, its
    /// distance along the path, the signed distance to it, positive with the
    /// car right of the path).
    fn project(&self, x: f64, y: f64, from: usize, ahead: f64) -> (usize, f64, f64) {
        let start = from.saturating_sub(2).min(self.x.len() - 2);
        let limit = self.s[start.min(self.s.len() - 1)] + ahead;
        let mut best = (start, 0.0, f64::INFINITY, 0.0);
        for i in start..self.x.len() - 1 {
            if self.s[i] > limit {
                break;
            }
            let (ax, ay, bx, by) = (self.x[i], self.y[i], self.x[i + 1], self.y[i + 1]);
            let (dx, dy) = (bx - ax, by - ay);
            let len2 = dx * dx + dy * dy;
            let t = if len2 > 0.0 { (((x - ax) * dx + (y - ay) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
            let (px, py) = (ax + dx * t, ay + dy * t);
            let d = (x - px).hypot(y - py);
            if d < best.2 {
                let len = len2.sqrt();
                // z of (path direction x (car - point)): positive with the car to the left.
                let cross = if len > 0.0 { (dx * (y - py) - dy * (x - px)) / len } else { 0.0 };
                best = (i, self.s[i] + len * t, d, -cross);
            }
        }
        (best.0, best.1, best.3)
    }
}

/// Where the car is, as the follower is told.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Where {
    pub x: f64,
    pub y: f64,
    /// Degrees, 0 north, counter-clockwise.
    pub heading: f64,
    pub in_vehicle: bool,
}

/// What the follower holds on the pad: steer -1 (left) to 1 (right),
/// throttle and brake 0 to 1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Drive {
    pub steer: f64,
    pub throttle: f64,
    pub brake: f64,
}

impl Drive {
    /// `pad` with the drive's stick and triggers in place of its own.
    fn over(self, pad: PadState) -> PadState {
        PadState {
            left_x: self.steer as f32,
            left_y: 0.0,
            right_trigger: self.throttle as f32,
            left_trigger: self.brake as f32,
            ..pad
        }
    }
}

/// The follower's limits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Limits {
    /// Seconds after the world's first frame the drive starts.
    pub start_w: f64,
    /// Metres off the path that void the run.
    pub off_path: f64,
    /// Stick per m/s on top of what the assumed car needs: the title's car
    /// turns less the faster it goes.
    pub steer_gain: f64,
    /// Seconds standing still, once moved, that void the run.
    pub still: f64,
    /// Seconds from the start the car has to begin moving in.
    pub first_move: f64,
    /// Seconds without a position that void the run.
    pub lost: f64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            start_w: 12.0,
            off_path: 8.0,
            steer_gain: 0.0,
            still: 5.0,
            first_move: 30.0,
            lost: 2.0,
        }
    }
}

/// What the follower has to say, for the log.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Event {
    /// It started driving, `off` metres from the path.
    Started { w: f64, off: f64 },
    /// A mark: 1 the car moves, 2 the path's end.
    Mark { n: u32, w: f64, s: f64 },
    /// Once a second while driving.
    Second {
        w: f64,
        cross: f64,
        largest: f64,
        speed: f64,
        target: f64,
        s: f64,
        drive: Drive,
    },
    /// The path's end: the error over the drive.
    End { w: f64, largest: f64, mean: f64, seconds: f64 },
    /// The run is void.
    Void { w: f64, why: String, s: f64, largest: f64 },
    /// Stopped at the end and let go of the pad.
    Stopped { w: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    Waiting,
    Driving,
    Stopping,
    Done,
    Void,
}

// The controller's constants.
/// Look-ahead: metres plus metres per m/s, within these bounds.
const LOOK_BASE: f64 = 3.0;
const LOOK_PER_SPEED: f64 = 0.4;
const LOOK_MIN: f64 = 4.0;
const LOOK_MAX: f64 = 28.0;
/// The car assumed: wheelbase (m) and wheel angle at full stick (degrees).
const WHEELBASE: f64 = 2.8;
const FULL_LOCK_DEG: f64 = 35.0;
/// How fast the stick moves, full travel a second.
const STEER_RATE: f64 = 5.0;
/// Speed: target looked up this many seconds ahead, never under the floor
/// (but for the end), the end reached at this deceleration.
const SPEED_AHEAD_S: f64 = 1.0;
const SPEED_FLOOR: f64 = 3.0;
const END_DECEL: f64 = 3.0;
/// Throttle and brake: feed forward per m/s of target, gains.
const FEED: f64 = 0.02;
const KP: f64 = 0.12;
const KI: f64 = 0.04;
const BRAKE_GAIN: f64 = 1.5;
/// The end: this close to the path's last point.
const END_M: f64 = 3.0;
/// Moving: faster than this, or this far along.
const MOVING: f64 = 0.5;
const MOVED_M: f64 = 2.0;

/// The controller: given the time and where the car is, the pad to hold.
pub(super) struct Follower {
    path: Path,
    limits: Limits,
    phase: Phase,
    /// The segment of the last projection, its distance along the path.
    seg: usize,
    s: f64,
    started_at: f64,
    /// Where along the path it started.
    start_s: f64,
    /// Positions when they changed, for speed: (w, x, y).
    track: VecDeque<(f64, f64, f64)>,
    speed: f64,
    steer: f64,
    integral: f64,
    last_w: Option<f64>,
    moved_at: Option<f64>,
    still_since: Option<f64>,
    lost_since: Option<f64>,
    largest: f64,
    sum: f64,
    count: u64,
    next_second: f64,
}

impl Follower {
    pub(super) fn new(path: Path, limits: Limits) -> Self {
        Follower {
            path,
            limits,
            phase: Phase::Waiting,
            seg: 0,
            s: 0.0,
            started_at: 0.0,
            start_s: 0.0,
            track: VecDeque::new(),
            speed: 0.0,
            steer: 0.0,
            integral: 0.0,
            last_w: None,
            moved_at: None,
            still_since: None,
            lost_since: None,
            largest: 0.0,
            sum: 0.0,
            count: 0,
            next_second: 0.0,
        }
    }

    /// Whether it is done driving (at the end or given up): no position is needed.
    fn idle(&self) -> bool {
        matches!(self.phase, Phase::Done | Phase::Void)
    }

    /// Whether it has given up.
    #[cfg(test)]
    fn void(&self) -> bool {
        self.phase == Phase::Void
    }

    /// Whether it reached the end.
    #[cfg(test)]
    fn finished(&self) -> bool {
        matches!(self.phase, Phase::Stopping | Phase::Done)
    }

    fn give_up(&mut self, w: f64, why: String, events: &mut Vec<Event>) -> Option<Drive> {
        self.phase = Phase::Void;
        events.push(Event::Void {
            w,
            why,
            s: self.s,
            largest: self.largest,
        });
        None
    }

    /// Speed from the positions over the last [`SPEED_SPAN`]; 0 when they
    /// stopped changing half a second ago.
    fn measure(&mut self, w: f64, x: f64, y: f64) {
        if self.track.back().is_none_or(|&(_, px, py)| px != x || py != y) {
            self.track.push_back((w, x, y));
        }
        while self.track.len() > 2 && self.track.get(1).is_some_and(|&(t, _, _)| w - t >= SPEED_SPAN) {
            self.track.pop_front();
        }
        let (Some(&(t0, x0, y0)), Some(&(t1, x1, y1))) = (self.track.front(), self.track.back()) else {
            return;
        };
        self.speed = if w - t1 > 0.5 {
            0.0
        } else if t1 - t0 >= 0.05 {
            (x1 - x0).hypot(y1 - y0) / (t1 - t0)
        } else {
            self.speed
        };
    }

    /// One poll at `w` seconds after the world's first frame (none before
    /// it) with the car at `at` (none when not readable): the pad to hold,
    /// none to let go of it.
    pub(super) fn step(&mut self, w: Option<f64>, at: Option<Where>, events: &mut Vec<Event>) -> Option<Drive> {
        let w = w?;
        let dt = self.last_w.map_or(0.0, |l| (w - l).clamp(0.0, 0.1));
        self.last_w = Some(w);
        match self.phase {
            Phase::Done | Phase::Void => None,
            Phase::Waiting => {
                if w < self.limits.start_w {
                    return None;
                }
                let Some(at) = at else {
                    if w - self.limits.start_w > self.limits.lost {
                        return self.give_up(w, "no position to start from".into(), events);
                    }
                    return None;
                };
                if !at.in_vehicle {
                    return self.give_up(w, "the player is not in a vehicle at the start".into(), events);
                }
                let (seg, s, cross) = self.path.project(at.x, at.y, 0, 50.0);
                if cross.abs() > self.limits.off_path {
                    return self.give_up(w, format!("the car is {:.1} m from the path's start", cross.abs()), events);
                }
                (self.seg, self.s, self.start_s) = (seg, s, s);
                self.phase = Phase::Driving;
                self.started_at = w;
                self.next_second = w + 1.0;
                self.track.clear();
                self.measure(w, at.x, at.y);
                events.push(Event::Started { w, off: cross.abs() });
                Some(Drive::default())
            }
            Phase::Driving => {
                let Some(at) = at else {
                    let since = *self.lost_since.get_or_insert(w);
                    if w - since > self.limits.lost {
                        return self.give_up(w, format!("no position for {:.1} s", w - since), events);
                    }
                    return Some(Drive::default());
                };
                self.lost_since = None;
                if !at.in_vehicle {
                    return self.give_up(w, "the player left the vehicle".into(), events);
                }
                self.measure(w, at.x, at.y);
                let v = self.speed;
                let (seg, s, cross) = self.path.project(at.x, at.y, self.seg, 25.0 + 2.0 * v);
                (self.seg, self.s) = (seg, s);
                if self.moved_at.is_none() && (v > MOVING || s - self.start_s > MOVED_M) {
                    self.moved_at = Some(w);
                    events.push(Event::Mark { n: 1, w, s });
                }
                if self.moved_at.is_some() {
                    self.largest = self.largest.max(cross.abs());
                    self.sum += cross.abs();
                    self.count += 1;
                }
                if cross.abs() > self.limits.off_path {
                    return self.give_up(w, format!("{:.1} m off the path", cross.abs()), events);
                }
                match self.moved_at {
                    None if w - self.started_at > self.limits.first_move => {
                        return self.give_up(
                            w,
                            format!("the car has not moved {:.0} s after the start", w - self.started_at),
                            events,
                        );
                    }
                    Some(_) if v < MOVING => {
                        let since = *self.still_since.get_or_insert(w);
                        if w - since >= self.limits.still {
                            return self.give_up(w, format!("the car stood still for {:.1} s", w - since), events);
                        }
                    }
                    _ => self.still_since = None,
                }
                let remaining = self.path.len() - s;
                if remaining <= END_M {
                    self.phase = Phase::Stopping;
                    events.push(Event::Mark { n: 2, w, s });
                    events.push(Event::End {
                        w,
                        largest: self.largest,
                        mean: self.sum / self.count.max(1) as f64,
                        seconds: w - self.moved_at.unwrap_or(self.started_at),
                    });
                    return Some(Drive {
                        steer: self.steer,
                        throttle: 0.0,
                        brake: 0.7,
                    });
                }
                let (drive, target) = self.control(at, v, s, cross, dt, remaining);
                if w >= self.next_second {
                    self.next_second = w + 1.0;
                    events.push(Event::Second {
                        w,
                        cross,
                        largest: self.largest,
                        speed: v,
                        target,
                        s,
                        drive,
                    });
                }
                Some(drive)
            }
            Phase::Stopping => {
                if let Some(at) = at {
                    self.measure(w, at.x, at.y);
                }
                if self.speed < MOVING {
                    self.phase = Phase::Done;
                    events.push(Event::Stopped { w });
                    return None;
                }
                Some(Drive {
                    steer: self.steer,
                    throttle: 0.0,
                    brake: 0.7,
                })
            }
        }
    }

    /// Pure pursuit for the stick, a PI loop on the recorded speed for the
    /// triggers: the drive and the target speed.
    fn control(&mut self, at: Where, v: f64, s: f64, cross: f64, dt: f64, remaining: f64) -> (Drive, f64) {
        let look = (LOOK_BASE + LOOK_PER_SPEED * v).clamp(LOOK_MIN, LOOK_MAX);
        let (tx, ty, _) = self.path.at(s + look);
        let h = at.heading.to_radians();
        // Heading 0 faces north (+y) and grows counter-clockwise.
        let (fx, fy) = (-h.sin(), h.cos());
        let (rx, ry) = (fy, -fx);
        let (dx, dy) = (tx - at.x, ty - at.y);
        let alpha = (dx * rx + dy * ry).atan2(dx * fx + dy * fy);
        // Over the chord to the point (not the arc to it): on a circle the car
        // then runs the path's own radius.
        let curvature = 2.0 * alpha.sin() / (dx * dx + dy * dy).sqrt().max(1.0);
        // Facing away: full lock toward the point.
        let want = if alpha.abs() > std::f64::consts::FRAC_PI_2 {
            alpha.signum()
        } else {
            ((curvature * WHEELBASE).atan() / FULL_LOCK_DEG.to_radians()
                * (1.0 + self.limits.steer_gain * v))
            .clamp(-1.0, 1.0)
        };
        let room = STEER_RATE * dt.max(0.004);
        self.steer = (self.steer + (want - self.steer).clamp(-room, room)).clamp(-1.0, 1.0);

        let (_, _, here) = self.path.at(s);
        let (_, _, ahead) = self.path.at(s + 2.0 + SPEED_AHEAD_S * v);
        let mut target = here.min(ahead).max(SPEED_FLOOR);
        if cross.abs() > self.limits.off_path / 2.0 {
            target = target.min(8.0);
        }
        // Over 2 m off the line: slower, down to half, so the correction bites.
        if self.limits.steer_gain > 0.0 && cross.abs() > 2.0 {
            target = (target * (1.0 - 0.1 * (cross.abs() - 2.0)).max(0.5)).max(SPEED_FLOOR);
        }
        target = target.min((2.0 * END_DECEL * (remaining - END_M).max(0.0)).sqrt().max(1.5));
        let e = target - v;
        // Not before the car moves: the title may not take the pad yet (the
        // fade), and a wound-up integral would launch it when it does.
        if self.moved_at.is_some() {
            self.integral = (self.integral + e * dt).clamp(-10.0, 10.0);
        }
        let u = FEED * target + KP * e + KI * self.integral;
        let drive = if u >= 0.0 {
            Drive {
                steer: self.steer,
                throttle: u.min(1.0),
                brake: 0.0,
            }
        } else {
            self.integral = self.integral.min(0.0);
            Drive {
                steer: self.steer,
                throttle: 0.0,
                // No brake near a stop: held, it reverses.
                brake: if v > 1.0 { (-u * BRAKE_GAIN).min(1.0) } else { 0.0 },
            }
        };
        (drive, target)
    }
}

/// `LARP_BENCH_FOLLOW_LIMIT`: metres from 1 to 100; `None` for a bad value.
fn off_path_limit(value: Option<&str>) -> Option<f64> {
    match value.map(str::trim).filter(|v| !v.is_empty()) {
        None => Some(Limits::default().off_path),
        Some(v) => v.parse::<f64>().ok().filter(|m| (1.0..=100.0).contains(m)),
    }
}

/// `LARP_BENCH_FOLLOW_STEER`: stick gain per m/s, 0 to 2; unset or bad is 0.
fn steer_gain(value: Option<&str>) -> f64 {
    value
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|g| (0.0..=2.0).contains(g))
        .unwrap_or(0.0)
}

/// The host's input (with the script) and the follower driving slot 0.
struct Following {
    inner: Box<dyn Source>,
    follower: Follower,
}

fn where_now() -> Option<Where> {
    crate::vehicle::pose().map(|p| Where {
        x: f64::from(p.x),
        y: f64::from(p.y),
        heading: f64::from(p.heading),
        in_vehicle: p.in_vehicle,
    })
}

fn since_world(now: Instant) -> Option<f64> {
    super::script::world().map(|at| now.saturating_duration_since(at).as_secs_f64())
}

fn log(event: &Event) {
    match event {
        Event::Started { w, off } => {
            tracing::info!("bench follow: driving from w {w:.2} s, {off:.2} m from the path")
        }
        Event::Mark { n, w, s } => tracing::info!(
            "bench follow: mark {n} at w {w:.2} s, {s:.1} m along the path ({}){}",
            if *n == 1 { "the car moves" } else { "the path's end" },
            crate::vehicle::pose().map_or(String::new(), |p| format!(
                "; at x {:.2} y {:.2} z {:.2} m, heading {:.1}",
                p.x, p.y, p.z, p.heading
            ))
        ),
        Event::Second {
            w,
            cross,
            largest,
            speed,
            target,
            s,
            drive,
        } => tracing::info!(
            "bench follow: w {w:.2} s, cross-track {cross:+.2} m (largest {largest:.2}), speed {speed:.2} m/s \
             (target {target:.2}), {s:.1} m along, steer {:+.2} throttle {:.2} brake {:.2}",
            drive.steer,
            drive.throttle,
            drive.brake
        ),
        Event::End {
            w,
            largest,
            mean,
            seconds,
        } => tracing::info!(
            "bench follow: the path's end at w {w:.2} s after {seconds:.1} s of driving; cross-track largest \
             {largest:.2} m, mean {mean:.2} m; braking to a stop"
        ),
        Event::Void { w, why, s, largest } => tracing::warn!(
            "bench follow: VOID at w {w:.2} s, {s:.1} m along the path: {why}; cross-track largest {largest:.2} m; \
             the pad is let go and this run is no measurement"
        ),
        Event::Stopped { w } => tracing::info!("bench follow: stopped at w {w:.2} s; the pad is let go"),
    }
}

impl Source for Following {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        let pad = self.inner.pad(slot);
        if slot != 0 {
            return pad;
        }
        let mut events = Vec::new();
        let at = if self.follower.idle() { None } else { where_now() };
        let drive = self.follower.step(since_world(Instant::now()), at, &mut events);
        events.iter().for_each(log);
        // Slot 0 stays connected, so letting go is no disconnect.
        let pad = pad.unwrap_or_default();
        Some(drive.map_or(pad, |d| d.over(pad)))
    }
    fn keys(&mut self) -> Vec<super::KeyState> {
        self.inner.keys()
    }
    fn rumbler(&self) -> super::Rumbler {
        self.inner.rumbler()
    }
}

/// Whether `LARP_BENCH_FOLLOW` names a path (read or not).
pub(super) fn asked() -> bool {
    std::env::var_os("LARP_BENCH_FOLLOW").is_some_and(|v| !v.is_empty())
}

/// `inner` with the follower `LARP_BENCH_FOLLOW` asks for on slot 0;
/// `inner` alone when it is unset or its path is refused. Starts the path
/// recording `LARP_BENCH_PATH_RECORD` asks for.
pub(super) fn wrap(inner: Box<dyn Source>) -> Box<dyn Source> {
    start_recording(std::env::var_os("LARP_BENCH_PATH_RECORD"));
    let Some(path) = std::env::var_os("LARP_BENCH_FOLLOW").filter(|p| !p.is_empty()) else {
        return inner;
    };
    let path = PathBuf::from(path);
    let limit = std::env::var("LARP_BENCH_FOLLOW_LIMIT").ok();
    let Some(off_path) = off_path_limit(limit.as_deref()) else {
        tracing::warn!(
            "bench follow: LARP_BENCH_FOLLOW_LIMIT={} is no metres from 1 to 100; nothing is driven",
            limit.unwrap_or_default()
        );
        return inner;
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) => {
            tracing::warn!(path = %path.display(), %e, "bench follow: the path was not read; nothing is driven");
            return inner;
        }
    };
    let built = parse_path(&text)
        .map_err(|(line, e)| format!("line {line}: {e}"))
        .and_then(|samples| Path::new(&samples));
    match built {
        Ok(p) => {
            let limits = Limits {
                off_path,
                steer_gain: steer_gain(std::env::var("LARP_BENCH_FOLLOW_STEER").ok().as_deref()),
                ..Limits::default()
            };
            tracing::info!(
                path = %path.display(),
                steer_gain = limits.steer_gain,
                "bench follow: {:.0} m of path; driving from w {:.0} s, void past {off_path} m off it, {} s still, \
                 or no move {} s after the start",
                p.len(),
                limits.start_w,
                limits.still,
                limits.first_move
            );
            Box::new(Following {
                inner,
                follower: Follower::new(p, limits),
            })
        }
        Err(e) => {
            tracing::warn!(path = %path.display(), "bench follow: the path is refused, nothing is driven: {e}");
            inner
        }
    }
}

/// The recording `value` (`LARP_BENCH_PATH_RECORD`'s) asks for, on a thread
/// of its own: nothing when it is unset or empty.
fn start_recording(value: Option<std::ffi::OsString>) {
    let Some(path) = value.filter(|v| !v.is_empty()).map(PathBuf::from) else {
        return;
    };
    let spawned = std::thread::Builder::new()
        .name("larp-bench-path".into())
        .spawn(move || record(&path));
    if let Err(e) = spawned {
        tracing::warn!(%e, "bench path: no thread to record with; no path is written");
    }
}

/// Speed over the samples kept: from the oldest to the newest.
fn speed_over(kept: &VecDeque<Sample>) -> f64 {
    match (kept.front(), kept.back()) {
        (Some(a), Some(b)) if b.w > a.w => (b.x - a.x).hypot(b.y - a.y).hypot(b.z - a.z) / (b.w - a.w),
        _ => 0.0,
    }
}

fn record(path: &std::path::Path) {
    let mut file = match std::fs::File::create(path) {
        Ok(file) => file,
        Err(e) => {
            tracing::warn!(path = %path.display(), %e, "bench path: the file was not made; no path is written");
            return;
        }
    };
    tracing::info!(path = %path.display(), "bench path: where the player is is written 20 times a second from the world on");
    let header = "# LARP_BENCH_PATH_RECORD: the player's path; drive it with LARP_BENCH_FOLLOW=<this file>\r\n\
                  # w<seconds since the world's first frame>s x y z (m) heading (degrees, 0 north, counter-clockwise) speed (m/s) v|f (in a vehicle, on foot)\r\n";
    if let Err(e) = file.write_all(header.as_bytes()) {
        tracing::warn!(path = %path.display(), %e, "bench path: writing failed; no path is written");
        return;
    }
    let mut kept: VecDeque<Sample> = VecDeque::new();
    let mut next = Instant::now();
    loop {
        next += RECORD_EVERY;
        let now = Instant::now();
        if next > now {
            std::thread::sleep(next - now);
        } else {
            next = now;
        }
        let now = Instant::now();
        let (Some(w), Some(p)) = (since_world(now), crate::vehicle::pose()) else {
            kept.clear();
            continue;
        };
        let mut s = Sample {
            w,
            x: f64::from(p.x),
            y: f64::from(p.y),
            z: f64::from(p.z),
            heading: f64::from(p.heading),
            speed: 0.0,
            in_vehicle: p.in_vehicle,
        };
        kept.push_back(s);
        while kept.len() > 2 && kept.get(1).is_some_and(|k| w - k.w >= SPEED_SPAN) {
            kept.pop_front();
        }
        s.speed = speed_over(&kept);
        // Written as it comes: 20 short writes a second, nothing lost at exit.
        let line = format!("{}\r\n", format_sample(&s));
        if let Err(e) = file.write_all(line.as_bytes()) {
            tracing::warn!(path = %path.display(), %e, "bench path: writing failed; the path stops here");
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sample_line_reads_back_as_written() {
        let s = Sample {
            w: 12.3456,
            x: -563.67,
            y: 410.92,
            z: 2.5,
            heading: 271.8,
            speed: 12.2,
            in_vehicle: true,
        };
        let line = format_sample(&s);
        assert_eq!(line, "w12.345s -563.67 410.92 2.50 271.8 12.20 v");
        let back = parse_path(&format!("\u{FEFF}# a comment\r\n{line}\r\n\r\nw13s 1 2 3 4 0 f # on foot\r\n")).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].w, 12.345);
        assert_eq!((back[0].x, back[0].y, back[0].heading, back[0].in_vehicle), (-563.67, 410.92, 271.8, true));
        assert!(!back[1].in_vehicle);
    }

    #[test]
    fn a_bad_path_line_is_named_with_its_number() {
        let good = "w1s 0 0 0 0 0 v\n";
        for (bad, why) in [
            ("1s 0 0 0 0 0 v", "time"),
            ("w1 0 0 0 0 0 v", "time"),
            ("w-1s 0 0 0 0 0 v", "time"),
            ("w2s 0 0 0 0 0", "words"),
            ("w2s 0 0 0 0 0 v extra", "words"),
            ("w2s x 0 0 0 0 v", "number"),
            ("w2s 0 0 0 0 NaN v", "number"),
            ("w2s 0 0 0 0 -1 v", "below 0"),
            ("w2s 0 0 0 0 0 car", "neither"),
            ("w0.5s 0 0 0 0 0 v", "goes back"),
        ] {
            let (line, e) = parse_path(&format!("{good}{bad}\n")).unwrap_err();
            assert_eq!(line, 2, "`{bad}`");
            assert!(e.contains(why), "`{bad}`: {e}");
        }
        assert_eq!(parse_path(good).unwrap().len(), 1);
    }

    #[test]
    fn a_path_needs_twenty_metres_in_a_vehicle_and_drops_stops() {
        let at = |w: f64, x: f64, v: bool| Sample {
            w,
            x,
            y: 0.0,
            z: 0.0,
            heading: 270.0,
            speed: 5.0,
            in_vehicle: v,
        };
        // 30 m on foot and 10 m driven: refused.
        let mut samples: Vec<Sample> = (0..=30).map(|i| at(f64::from(i), f64::from(i), false)).collect();
        samples.extend((31..=41).map(|i| at(f64::from(i), f64::from(i), true)));
        assert!(Path::new(&samples).unwrap_err().contains("20 m"));
        // 40 m driven, with a stop of 50 samples in the middle: the stop's points are dropped.
        let mut samples: Vec<Sample> = (0..=20).map(|i| at(f64::from(i), f64::from(i), true)).collect();
        samples.extend((0..50).map(|i| at(21.0 + f64::from(i) * 0.05, 20.0, true)));
        samples.extend((21..=40).map(|i| at(30.0 + f64::from(i), f64::from(i), true)));
        let p = Path::new(&samples).unwrap();
        assert_eq!(p.len(), 40.0);
        assert_eq!(p.x.len(), 41);
        // Projection: 3 m left of the path (north of an eastward path) is negative.
        let (_, s, cross) = p.project(10.5, 3.0, 0, 50.0);
        assert!((s - 10.5).abs() < 1e-9 && (cross + 3.0).abs() < 1e-9, "{s} {cross}");
        let (_, _, cross) = p.project(10.5, -2.0, 0, 50.0);
        assert!((cross - 2.0).abs() < 1e-9);
    }

    #[test]
    fn the_off_path_limit_is_metres_from_1_to_100() {
        assert_eq!(off_path_limit(None), Some(8.0));
        assert_eq!(off_path_limit(Some(" ")), Some(8.0));
        assert_eq!(off_path_limit(Some("12.5")), Some(12.5));
        for bad in ["0", "0.5", "101", "far", "-3"] {
            assert_eq!(off_path_limit(Some(bad)), None, "{bad}");
        }
    }

    /// A small pseudo-random sequence, the same every run.
    struct Lcg(u64);
    impl Lcg {
        fn unit(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// A kinematic bicycle: the title's car as far as the tests know it.
    #[derive(Clone, Copy)]
    struct Car {
        x: f64,
        y: f64,
        /// Degrees, 0 north, counter-clockwise.
        heading: f64,
        v: f64,
        /// Wheel angle now (degrees, positive left), lagging the stick.
        wheel: f64,
        lock_deg: f64,
        /// How slowly the wheels follow the stick (s).
        lag: f64,
    }

    impl Car {
        fn at_rest(lock_deg: f64) -> Self {
            Self::slow(lock_deg, 0.12)
        }

        fn slow(lock_deg: f64, lag: f64) -> Self {
            Car {
                x: 0.0,
                y: 0.0,
                heading: 0.0,
                v: 0.0,
                wheel: 0.0,
                lock_deg,
                lag,
            }
        }

        /// One frame of `dt` seconds holding `d` (stick right turns right).
        fn advance(&mut self, d: Drive, dt: f64) {
            let want = -d.steer.clamp(-1.0, 1.0) * self.lock_deg;
            self.wheel += (want - self.wheel) * (dt / self.lag).min(1.0);
            let accel = 7.0 * d.throttle - 9.0 * d.brake * self.v.signum() - 0.15 * self.v.signum() - 0.0012 * self.v * self.v;
            self.v = (self.v + accel * dt).max(0.0);
            let yaw = self.v / WHEELBASE * self.wheel.to_radians().tan();
            self.heading = (self.heading + yaw.to_degrees() * dt).rem_euclid(360.0);
            let h = self.heading.to_radians();
            self.x += -h.sin() * self.v * dt;
            self.y += h.cos() * self.v * dt;
        }

        fn at(&self) -> Where {
            Where {
                x: self.x,
                y: self.y,
                heading: self.heading,
                in_vehicle: true,
            }
        }
    }

    /// A drive somebody made: straight, a left turn, an S bend, a right
    /// turn, slowing for the turns as a driver does; sampled at 20 Hz on the
    /// world clock from w 10 s.
    fn recorded() -> Vec<Sample> {
        let mut car = Car::at_rest(35.0);
        let mut out = Vec::new();
        let dt = 0.01;
        let mut w = 10.0;
        let mut next = 10.0;
        let mut last = car;
        // (until w, steer, throttle, brake)
        let plan = [
            (12.0, 0.0, 0.0, 0.0),
            (17.0, 0.0, 0.45, 0.0),
            (18.5, 0.0, 0.0, 0.35),
            (21.0, -0.35, 0.08, 0.0),
            (24.0, 0.0, 0.35, 0.0),
            (25.0, 0.0, 0.0, 0.3),
            (27.0, 0.15, 0.1, 0.0),
            (29.0, -0.15, 0.1, 0.0),
            (31.0, 0.0, 0.0, 0.3),
            (34.0, 0.5, 0.15, 0.0),
            (40.0, 0.0, 0.35, 0.0),
        ];
        for (until, steer, throttle, brake) in plan {
            while w < until {
                car.advance(Drive { steer, throttle, brake }, dt);
                w += dt;
                if w >= next {
                    let speed = (car.x - last.x).hypot(car.y - last.y) / 0.05;
                    last = car;
                    out.push(Sample {
                        w,
                        x: car.x,
                        y: car.y,
                        z: 0.0,
                        heading: car.heading,
                        speed,
                        in_vehicle: true,
                    });
                    next += 0.05;
                }
            }
        }
        out
    }

    struct Run {
        events: Vec<Event>,
        largest: f64,
        finished: bool,
        void: bool,
    }

    /// The follower driving `car` with frames of jittered length (10 to 45
    /// ms, a 150 ms stutter every ~2 s), polled every 8 ms between frames
    /// (it sees the position the last frame left); `wrong` turns the stick
    /// around; the car takes no pad before `deaf_until` (the title's fade).
    fn follow(mut car: Car, limits: Limits, wrong: bool, seed: u64, deaf_until: f64) -> Run {
        let path = Path::new(&recorded()).unwrap();
        let mut f = Follower::new(path, limits);
        let mut rng = Lcg(seed);
        let mut events = Vec::new();
        let mut w = 0.0;
        let mut seen = car.at();
        let mut drive = Drive::default();
        let mut next_frame = 0.0;
        let mut next_poll = 0.0;
        while w < 120.0 && !f.void() && f.phase != Phase::Done {
            if next_poll <= next_frame {
                w = next_poll;
                next_poll += 0.008;
                drive = f.step(Some(w), Some(seen), &mut events).unwrap_or_default();
                if wrong {
                    drive.steer = -drive.steer;
                }
            } else {
                let dt = if rng.unit() < 0.01 { 0.15 } else { 0.01 + 0.035 * rng.unit() };
                car.advance(if w < deaf_until { Drive::default() } else { drive }, dt);
                seen = car.at();
                w = next_frame;
                next_frame += dt;
            }
        }
        let largest = events
            .iter()
            .find_map(|e| match e {
                Event::End { largest, .. } | Event::Void { largest, .. } => Some(*largest),
                _ => None,
            })
            .unwrap_or(f64::NAN);
        Run {
            finished: f.finished() || f.phase == Phase::Done,
            void: f.void(),
            largest,
            events,
        }
    }

    #[test]
    fn the_follower_drives_the_recorded_path_through_frame_time_jitter() {
        // Steering lock (degrees) and lag (s) of the model car: the title's are not known.
        for (lock, lag, seed) in [(35.0, 0.12, 1), (25.0, 0.12, 2), (45.0, 0.25, 3), (35.0, 0.4, 4)] {
            let run = follow(Car::slow(lock, lag), Limits::default(), false, seed, 0.0);
            assert!(run.finished && !run.void, "lock {lock}, lag {lag}: {:?}", run.events.last());
            assert!(run.largest < 2.0, "lock {lock}, lag {lag}: largest cross-track {:.2} m", run.largest);
            let marks: Vec<u32> = run
                .events
                .iter()
                .filter_map(|e| if let Event::Mark { n, .. } = e { Some(*n) } else { None })
                .collect();
            assert_eq!(marks, [1, 2]);
            assert!(run.events.iter().any(|e| matches!(e, Event::Stopped { .. })));
            // Once a second, nothing before the start.
            let seconds: Vec<f64> =
                run.events.iter().filter_map(|e| if let Event::Second { w, .. } = e { Some(*w) } else { None }).collect();
            assert!(seconds.len() > 20 && seconds[0] >= 12.0);
            assert!(seconds.windows(2).all(|p| p[1] - p[0] >= 1.0 && p[1] - p[0] < 1.05));
        }
    }

    #[test]
    fn a_wrong_way_stick_voids_the_run() {
        let run = follow(Car::at_rest(35.0), Limits::default(), true, 1, 0.0);
        assert!(run.void && !run.finished);
        let Some(Event::Void { why, .. }) = run.events.last() else { panic!("{:?}", run.events.last()) };
        assert!(why.contains("off the path"), "{why}");
        assert!(!run.events.iter().any(|e| matches!(e, Event::Mark { n: 2, .. })));
    }

    /// The title took the pad only 15 s after the drive began in the replays:
    /// the follower holds on (no wound-up throttle) and still drives the path.
    #[test]
    fn the_follower_waits_out_a_title_that_takes_the_pad_late() {
        let run = follow(Car::at_rest(35.0), Limits::default(), false, 5, 27.0);
        assert!(run.finished && !run.void, "{:?}", run.events.last());
        assert!(run.largest < 2.0, "largest cross-track {:.2} m", run.largest);
        let moved = run.events.iter().find_map(|e| match e {
            Event::Mark { n: 1, w, .. } => Some(*w),
            _ => None,
        });
        assert!(moved.is_some_and(|w| w >= 27.0), "{moved:?}");
        // Too late is void: the car has to move within 30 s of the start.
        let run = follow(Car::at_rest(35.0), Limits::default(), false, 5, 43.0);
        assert!(run.void, "{:?}", run.events.last());
    }

    fn follower() -> Follower {
        Follower::new(Path::new(&recorded()).unwrap(), Limits::default())
    }

    fn void_why(events: &[Event]) -> &str {
        events
            .iter()
            .find_map(|e| if let Event::Void { why, .. } = e { Some(why.as_str()) } else { None })
            .unwrap_or("")
    }

    #[test]
    fn nothing_is_driven_before_the_world_and_the_start() {
        let mut f = follower();
        let mut ev = Vec::new();
        assert_eq!(f.step(None, Some(Car::at_rest(35.0).at()), &mut ev), None);
        assert_eq!(f.step(Some(11.9), Some(Car::at_rest(35.0).at()), &mut ev), None);
        assert!(ev.is_empty());
        assert!(f.step(Some(12.0), Some(Car::at_rest(35.0).at()), &mut ev).is_some());
        assert!(matches!(ev[0], Event::Started { .. }));
    }

    #[test]
    fn a_car_away_from_the_start_or_on_foot_is_void_at_once() {
        let mut f = follower();
        let mut ev = Vec::new();
        let far = Where {
            x: 30.0,
            ..Car::at_rest(35.0).at()
        };
        assert_eq!(f.step(Some(12.0), Some(far), &mut ev), None);
        assert!(f.void() && void_why(&ev).contains("from the path's start"), "{ev:?}");
        // And it stays let go.
        assert_eq!(f.step(Some(13.0), Some(Car::at_rest(35.0).at()), &mut ev), None);

        let mut f = follower();
        let mut ev = Vec::new();
        let walking = Where {
            in_vehicle: false,
            ..Car::at_rest(35.0).at()
        };
        assert_eq!(f.step(Some(12.0), Some(walking), &mut ev), None);
        assert!(void_why(&ev).contains("not in a vehicle"));
    }

    #[test]
    fn a_car_that_never_moves_or_stops_moving_is_void() {
        // Never moves: void 30 s after the start, not before.
        let mut f = follower();
        let mut ev = Vec::new();
        let rest = Car::at_rest(35.0).at();
        let mut w = 12.0;
        while w < 41.9 {
            assert!(f.step(Some(w), Some(rest), &mut ev).is_some(), "w {w}");
            w += 0.1;
        }
        let mut w2 = w;
        while !f.void() && w2 < 43.0 {
            f.step(Some(w2), Some(rest), &mut ev);
            w2 += 0.1;
        }
        assert!(void_why(&ev).contains("has not moved"), "{ev:?}");

        // Moves, then stands: void after 5 s still (a positive control: 4 s is not).
        let mut f = follower();
        let mut ev = Vec::new();
        let mut car = Car::at_rest(35.0);
        let mut w = 12.0;
        while w < 20.0 {
            let d = f.step(Some(w), Some(car.at()), &mut ev).unwrap_or_default();
            car.advance(d, 0.02);
            w += 0.02;
        }
        assert!(ev.iter().any(|e| matches!(e, Event::Mark { n: 1, .. })));
        car.v = 0.0;
        let stopped = w;
        while w < stopped + 4.5 {
            f.step(Some(w), Some(car.at()), &mut ev);
            w += 0.02;
        }
        assert!(!f.void(), "void after {:.1} s: {}", w - stopped, void_why(&ev));
        while w < stopped + 6.0 && !f.void() {
            f.step(Some(w), Some(car.at()), &mut ev);
            w += 0.02;
        }
        assert!(void_why(&ev).contains("stood still"), "{ev:?}");
    }

    #[test]
    fn a_lost_position_or_leaving_the_car_voids_the_run() {
        let mut f = follower();
        let mut ev = Vec::new();
        let rest = Car::at_rest(35.0).at();
        f.step(Some(12.0), Some(rest), &mut ev);
        // 2 s without a position is still driving (held at rest), past it void.
        assert_eq!(f.step(Some(13.0), None, &mut ev), Some(Drive::default()));
        assert_eq!(f.step(Some(15.0), None, &mut ev), Some(Drive::default()));
        assert_eq!(f.step(Some(15.1), None, &mut ev), None);
        assert!(void_why(&ev).contains("no position"));

        let mut f = follower();
        let mut ev = Vec::new();
        f.step(Some(12.0), Some(rest), &mut ev);
        let walking = Where { in_vehicle: false, ..rest };
        assert_eq!(f.step(Some(12.1), Some(walking), &mut ev), None);
        assert!(void_why(&ev).contains("left the vehicle"));
    }

    #[test]
    fn the_drive_replaces_the_stick_and_triggers_and_keeps_the_buttons() {
        let pad = PadState {
            buttons: super::super::A,
            left_x: -1.0,
            left_y: 1.0,
            right_trigger: 1.0,
            left_trigger: 1.0,
            right_x: 0.5,
            right_y: -0.5,
        };
        let out = Drive {
            steer: 0.25,
            throttle: 0.5,
            brake: 0.0,
        }
        .over(pad);
        assert_eq!(
            out,
            PadState {
                buttons: super::super::A,
                left_x: 0.25,
                left_y: 0.0,
                right_trigger: 0.5,
                left_trigger: 0.0,
                right_x: 0.5,
                right_y: -0.5,
            }
        );
    }
}
