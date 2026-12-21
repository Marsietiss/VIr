//! The bench camera's commands (`crate::benchcam`, `LARP_BENCH_CAM=1`), the in-game clock's and
//! `teleport`. Angles are radians, or degrees with `"degrees": true`; yaw 0 looks along +Y and grows
//! counter-clockwise seen from above. `docs/control-port.md` has them all.

use std::time::{Duration, Instant};

use super::json::{Json, map};
use super::{number, rounded, whole, word};
use crate::benchcam::{self, Wanted, fly, follow, hold, nocine};
use crate::{benchworld, teleport};

pub(super) const COMMANDS: [&str; 9] =
    ["get_camera", "set_camera", "camhold", "freecam", "consistent", "nocine", "follow", "clock", "time_scale"];

/// Carries out one of [`COMMANDS`].
pub(super) fn run(cmd: &str, asked: &Json) -> Result<Json, String> {
    match cmd {
        "get_camera" => Ok(camera()),
        "clock" => clock(asked),
        _ if !benchcam::on() => Err("no bench camera: start with LARP_BENCH_CAM=1 (build 1.0.2.1)".into()),
        "set_camera" => set_camera(asked),
        "camhold" => camhold(asked),
        "freecam" => freecam(asked),
        "consistent" => consistent(asked),
        "nocine" => keep_off_idle(asked),
        "follow" => player_follow(asked),
        "time_scale" => {
            if let Some(scale) = number(asked, "scale")? {
                let now = benchcam::set_time_scale(scale)?;
                tracing::info!(now, "control: the title's time scale set");
            }
            Ok(map([("scale", benchcam::time_scale().map(f64::from).into())]))
        }
        _ => Err(format!("no command `{cmd}`")),
    }
}

fn flag(asked: &Json, key: &str) -> Result<Option<bool>, String> {
    match asked.get(key) {
        None => Ok(None),
        Some(Json::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("{key}: true or false is wanted")),
    }
}

/// `"on": true` or `"on": false`; one is wanted.
fn on_or_off(asked: &Json) -> Result<bool, String> {
    flag(asked, "on")?.ok_or_else(|| "`on` is wanted: true or false".into())
}

/// A finite number from `least` to `most`.
fn within(asked: &Json, key: &str, least: f64, most: f64) -> Result<Option<f64>, String> {
    match number(asked, key)? {
        Some(v) if !(least..=most).contains(&v) => Err(format!("{key}: a number from {least} to {most} is wanted")),
        v => Ok(v),
    }
}

/// `yaw` and `pitch`, in radians.
fn angles(asked: &Json) -> Result<(Option<f32>, Option<f32>), String> {
    let degrees = flag(asked, "degrees")? == Some(true);
    let turn = if degrees { 360.0 } else { std::f64::consts::TAU };
    let radians = |v: Option<f64>| v.map(|v| if degrees { v.to_radians() } else { v } as f32);
    let yaw = within(asked, "yaw", -turn, turn)?;
    let pitch = within(asked, "pitch", -turn / 4.0, turn / 4.0)?;
    Ok((radians(yaw), radians(pitch)))
}

fn place(asked: &Json) -> Result<Wanted, String> {
    let far = teleport::FARTHEST;
    let (yaw, pitch) = angles(asked)?;
    Ok(Wanted {
        x: within(asked, "x", -far, far)?,
        y: within(asked, "y", -far, far)?,
        z: within(asked, "z", -10_000.0, 100_000.0)?,
        yaw,
        pitch,
        fov: within(asked, "fov", 2.0, 160.0)?.map(|f| f as f32),
    })
}

fn six(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

/// A pose under `at`: its place in metres, its angles in radians and degrees, its field of view.
fn pose(p: Option<fly::Pose>, fov: Option<f32>) -> Json {
    p.map(|p| {
        // (An `f32` of radians is good to about 1e-5 degrees.)
        let degrees = |v: f32| (f64::from(v).to_degrees() * 1e4).round() / 1e4;
        let angle = |v: f32| (six(f64::from(v)).into(), degrees(v).into());
        let ((yaw, yaw_deg), (pitch, pitch_deg)) = (angle(p.yaw), angle(p.pitch));
        map([
            ("x", six(p.x).into()),
            ("y", six(p.y).into()),
            ("z", six(p.z).into()),
            ("yaw", yaw),
            ("pitch", pitch),
            ("yaw_deg", yaw_deg),
            ("pitch_deg", pitch_deg),
            ("fov", fov.map(|f| six(f64::from(f))).into()),
        ])
    })
    .into()
}

/// Whether the camera the viewport was handed is the one wanted: 5 cm, 0.06 degrees, 0.01 degrees
/// of the field of view.
fn same(wanted: fly::Pose, fov: Option<f32>, given: (fly::Pose, f32)) -> bool {
    let (g, given_fov) = given;
    [(wanted.x, g.x), (wanted.y, g.y), (wanted.z, g.z)].iter().all(|(a, b)| (a - b).abs() < 0.05)
        && fly::wrap(wanted.yaw - g.yaw).abs() < 1e-3
        && (wanted.pitch - g.pitch).abs() < 1e-3
        && fov.is_none_or(|f| (f - given_fov).abs() < 0.01)
}

/// `get_camera`, and the answer of every command that moves the camera.
///
/// A still number is no proof by itself: `rendered.seq` grows with every camera the title hands its
/// viewport, `follow_camera.observations` and `looks` with every update of its follow camera. One that
/// does not grow saw nothing.
fn camera() -> Json {
    let seen = fly::seen();
    let rendered = fly::rendered();
    let wanted = fly::flying().then(fly::pose).flatten();
    let fov = fly::consistent().then(fly::pinned_fov).flatten();
    let follow_camera = hold::observed();
    let (calls, written) = fly::counts();
    let (flown, moves, starts) = fly::observed_fly();
    let angle = |v: Option<f32>| v.map(|v| six(f64::from(v)));
    map([
        ("mode", benchcam::mode().into()),
        ("hook_placed", benchcam::on().into()),
        ("holds", wanted.zip(rendered).map(|(w, (p, f, _))| same(w, fov, (p, f))).into()),
        ("wanted", pose(wanted, fov)),
        ("rendered_valid", rendered.is_some().into()),
        ("rendered_seq", rendered.map_or(0, |r| r.2).into()),
        ("rendered", pose(rendered.map(|r| r.0), rendered.map(|r| r.1))),
        // The title's own camera, as last seen with none of ours on.
        ("title_valid", seen.is_some().into()),
        ("title", pose(seen.map(|s| s.0), fly::seen_fov())),
        // The title's own camera below a flight of ours.
        ("title_below", pose(fly::title_camera_while_flying().map(|t| t.0), None)),
        ("hook_calls", calls.into()),
        ("frames_written", written.into()),
        ("flown_since_start", flown.into()),
        ("moves_since_set", moves.into()),
        ("starts", starts.into()),
        (
            "follow_camera",
            map([
                ("valid", follow_camera.angles.is_some().into()),
                ("yaw", angle(follow_camera.angles.map(|a| a.0)).into()),
                ("pitch", angle(follow_camera.angles.map(|a| a.1)).into()),
                ("turned_yaw", angle(Some(follow_camera.accum.0)).into()),
                ("turned_pitch", angle(Some(follow_camera.accum.1)).into()),
                ("observations", follow_camera.seq.into()),
                ("looks", follow_camera.looks.into()),
                ("locked", hold::is_locked().into()),
                ("persist", hold::persist_on().into()),
                ("relearns", hold::hold_relearns().into()),
            ]),
        ),
        ("cinematic_camera", crate::vehicle::playing().then(crate::vehicle::is_cinematic_camera_active).into()),
    ])
}

/// [`camera`] once the title handed its viewport two more cameras, or half a second later.
fn camera_after() -> Json {
    let seq = || fly::rendered().map_or(0, |r| r.2);
    let (before, until) = (seq(), Instant::now() + Duration::from_millis(500));
    while seq() < before + 2 && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(2));
    }
    camera()
}

fn camhold(asked: &Json) -> Result<Json, String> {
    if !on_or_off(asked)? {
        benchcam::end();
        return Ok(camera_after());
    }
    if flag(asked, "angles")? == Some(true) {
        if ["x", "y", "z", "fov"].iter().any(|k| asked.get(k).is_some()) {
            return Err("with `angles` the camera goes on following the player: no x, y, z or fov".into());
        }
        let (yaw, pitch) = angles(asked)?;
        benchcam::hold_angles(yaw, pitch)?;
    } else {
        benchcam::begin(place(asked)?, false)?;
    }
    Ok(camera_after())
}

fn freecam(asked: &Json) -> Result<Json, String> {
    if on_or_off(asked)? {
        benchcam::begin(place(asked)?, true)?;
    } else {
        benchcam::end();
    }
    Ok(camera_after())
}

/// Turns the title's follow camera once, or for `hold_ms`.
fn set_camera(asked: &Json) -> Result<Json, String> {
    if benchcam::mode() != "off" {
        return Err("a camera is held: `camhold` or `freecam` with \"on\": false first".into());
    }
    if flag(asked, "clear")? == Some(true) {
        hold::clear();
        return Ok(camera());
    }
    let (yaw, pitch) = angles(asked)?;
    if yaw.is_none() && pitch.is_none() {
        return Err("`yaw` or `pitch` is wanted, or `clear`".into());
    }
    let hold_ms = whole(asked, "hold_ms", 0, 0, 60_000)?;
    let (h, p) = hold::observed().angles.ok_or("the follow camera's angles were not seen yet")?;
    hold::set(yaw.unwrap_or(h), pitch.unwrap_or(p), hold_ms, None);
    Ok(camera_after())
}

fn consistent(asked: &Json) -> Result<Json, String> {
    let mode = word(asked, "mode")?
        .map(|m| fly::ConsistentMode::from_name(m).ok_or("mode: off, on or near"))
        .transpose()?;
    if let Some(m) = within(asked, "near_m", 0.5, 50.0)? {
        fly::set_near_m(m as f32);
    }
    if let Some(m) = mode {
        fly::set_consistent_mode(m)?;
        tracing::info!("control: the bench camera's consistent frame is {}", m.name());
    }
    let t = fly::tally();
    Ok(map([
        ("mode", fly::consistent_mode().name().into()),
        ("near_m", f64::from(fly::near_m()).into()),
        ("title_copy_found", (fly::global_address() != 0).into()),
        ("pinned_fov", fly::pinned_fov().map(|f| six(f64::from(f))).into()),
        ("hook_calls", t.calls.into()),
        ("flying_frames", t.flying.into()),
        ("copy_written", t.global_writes.into()),
        ("copy_kept", t.kept.into()),
        ("copy_rewritten_by_title", t.rewrote.into()),
        ("fov_replaced", t.fov_replaced.into()),
        ("no_fov_to_hold", t.no_pin.into()),
        ("player_known", t.ped_known.into()),
        ("player_unknown", t.ped_unknown.into()),
        ("player_within_3_5m", t.ped_within.into()),
        ("left_to_title_near_player", t.guarded.into()),
        ("title_camera_seen", t.title_seen.into()),
        ("title_camera_missed", t.title_missed.into()),
        ("unaccounted", (t.unaccounted() as f64).into()),
    ]))
}

fn keep_off_idle(asked: &Json) -> Result<Json, String> {
    let (on, always) = (flag(asked, "on")?, flag(asked, "always")?);
    let press = word(asked, "press")?.map(|p| nocine::Press::parse(p).ok_or("press: look or jump")).transpose()?;
    let (least, most) = nocine::PERIOD_MS;
    let period = within(asked, "period_s", least as f64 / 1000.0, most as f64 / 1000.0)?;
    nocine::set(|c| {
        c.on = on.unwrap_or(c.on);
        c.always = always.unwrap_or(c.always);
        c.press = press.unwrap_or(c.press);
        c.period_ms = period.map_or(c.period_ms, |s| (s * 1000.0) as u64);
    });
    let (c, t) = nocine::snapshot();
    Ok(map([
        ("on", c.on.into()),
        ("always", c.always.into()),
        ("press", c.press.name().into()),
        ("period_s", (c.period_ms as f64 / 1000.0).into()),
        ("ticks", t.ticks.into()),
        ("pressed", t.pressed().into()),
        ("keepalive_presses", t.keepalive.into()),
        ("hand_backs", t.hand_back.into()),
        ("waiting", t.waiting.into()),
        ("off", t.off.into()),
        ("not_held", t.not_held.into()),
        ("refused_paused", t.paused.into()),
        ("refused_menu_open", t.no_input.into()),
        ("refused_vehicle", t.vehicle.into()),
        ("refused_unread", t.unread.into()),
        ("refused_other_input", t.other_input.into()),
        ("observed_ticks", t.observed.into()),
        ("cinematic_ticks", t.cinematic.into()),
        ("unaccounted", (t.unaccounted() as f64).into()),
    ]))
}

fn player_follow(asked: &Json) -> Result<Json, String> {
    let mode = word(asked, "mode")?.map(|m| follow::Mode::parse(m).ok_or("mode: off, behind or ground")).transpose()?;
    let end = word(asked, "end")?.map(|e| follow::End::parse(e).ok_or("end: ground or start")).transpose()?;
    let threshold = within(asked, "threshold_m", 1.0, 2000.0)?;
    let behind = within(asked, "behind_m", 1.0, 50.0)?;
    if mode.is_some_and(|m| m != follow::Mode::Off) && !teleport::placed() {
        return Err("the player cannot be moved: the teleport was not placed (the log says why)".into());
    }
    follow::set(|c| {
        c.mode = mode.unwrap_or(c.mode);
        c.end = end.unwrap_or(c.end);
        c.threshold_m = threshold.unwrap_or(c.threshold_m);
        c.behind_m = behind.unwrap_or(c.behind_m);
    });
    let s = follow::snapshot();
    let (c, t) = (s.config, s.tally);
    Ok(map([
        ("mode", c.mode.name().into()),
        ("end", c.end.name().into()),
        ("threshold_m", c.threshold_m.into()),
        ("behind_m", c.behind_m.into()),
        ("engaged", s.engaged.into()),
        ("landing", s.landing.into()),
        ("moves", s.moves.into()),
        ("camera_player_m", s.dist.map(rounded).into()),
        ("ticks", t.ticks.into()),
        ("moved", t.moved.into()),
        ("within", t.within.into()),
        ("repinned", t.repinned.into()),
        ("deferred", t.deferred.into()),
        ("refused_vehicle", t.vehicle.into()),
        ("refused_no_teleport", t.hook.into()),
        ("refused_other", t.other.into()),
        ("releases", t.releases.into()),
        ("release_refused", t.release_refused.into()),
        ("unaccounted", (t.unaccounted() as f64).into()),
        ("last_error", s.last_error.into()),
    ]))
}

/// What the clock is asked to do.
#[derive(Clone, Debug, PartialEq)]
enum Ask {
    /// Nothing: only say.
    Look,
    Run,
    /// To stand as it is.
    Freeze,
    /// To stand at `HH:MM`, or to be set there and run.
    At { time: String, freeze: bool },
}

fn clock_ask(asked: &Json) -> Result<Ask, String> {
    let freeze = flag(asked, "freeze")?;
    let time = match (word(asked, "time")?, asked.get("hour").is_some()) {
        (Some(t), false) => {
            let bad = || format!("time: `{t}` is no HH:MM");
            let (h, m) = t.split_once(':').ok_or_else(bad)?;
            let (h, m): (u8, u8) = (h.trim().parse().map_err(|_| bad())?, m.trim().parse().map_err(|_| bad())?);
            if h > 23 || m > 59 {
                return Err(bad());
            }
            Some((u32::from(h), u32::from(m)))
        }
        (None, true) => Some((whole(asked, "hour", 0, 0, 23)?, whole(asked, "minute", 0, 0, 59)?)),
        (None, false) if asked.get("minute").is_some() => return Err("`minute` needs `hour`".into()),
        (None, false) => None,
        (Some(_), true) => return Err("`time` or `hour`, not both".into()),
    };
    Ok(match (time, freeze) {
        (Some((h, m)), freeze) => Ask::At { time: format!("{h:02}:{m:02}"), freeze: freeze == Some(true) },
        (None, Some(true)) => Ask::Freeze,
        (None, Some(false)) => Ask::Run,
        (None, None) => Ask::Look,
    })
}

/// Whether the title's clock (`year-month-day HH:MM:SS`) shows `time`.
fn shows(clock: &str, time: &str) -> bool {
    clock.split_once(' ').is_some_and(|(_, t)| t.starts_with(time))
}

/// The in-game clock and weather: looked at, set, held still, let go.
fn clock(asked: &Json) -> Result<Json, String> {
    let ask = clock_ask(asked)?;
    let weather = word(asked, "weather")?;
    let wait = |done: &dyn Fn(&benchworld::State) -> bool| {
        let until = Instant::now() + Duration::from_secs(4);
        loop {
            if benchworld::state().as_ref().is_some_and(done) {
                return true;
            }
            if Instant::now() >= until {
                return false;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    if let Some(weather) = weather {
        benchworld::set_weather(weather)?;
    }
    let applied = match &ask {
        Ask::Look => true,
        Ask::Run => {
            benchworld::set_clock("off")?;
            wait(&|s| !s.clock_stands)
        }
        Ask::Freeze => {
            benchworld::set_clock("hold")?;
            wait(&|s| s.clock_stands)
        }
        Ask::At { time, freeze } => {
            benchworld::set_clock(time)?;
            let there = wait(&|s| s.clock_stands && shows(&s.clock, time));
            if !freeze {
                benchworld::set_clock("off")?;
                wait(&|s| !s.clock_stands);
            }
            there
        }
    };
    if ask != Ask::Look || weather.is_some() {
        tracing::info!(?ask, weather, applied, "control: the in-game clock");
    }
    let s = benchworld::state().ok_or("the in-game clock is not known: start with LARP_BENCH_CAM=1 (build 1.0.2.1)")?;
    let [vehicles, peds, objects] = s.counts.map(|n| n.map(f64::from));
    Ok(map([
        ("applied", applied.into()),
        ("clock", s.clock.into()),
        ("frozen", s.clock_stands.into()),
        ("time_set_again", s.time_set_again.into()),
        ("weather", s.weather.into()),
        ("weather_forced", s.weather_forced.into()),
        ("vehicles", vehicles.into()),
        ("peds", peds.into()),
        ("objects", objects.into()),
        (
            "note",
            if applied {
                "Frozen is the clock alone. The weather follows the date and time, so it stays with them, or is forced \
                 with `weather`. Clouds, wind, puddles, traffic and pedestrians go on (LARP_BENCH_NO_TRAFFIC)."
            } else {
                "Not done yet: the title is not in play (loading, a menu or a pause). What stays held takes hold in play."
            }
            .into(),
        ),
    ]))
}

/// The player put at a place (`crate::teleport`).
pub(super) fn teleported(asked: &Json) -> Result<Json, String> {
    let far = teleport::FARTHEST;
    let wanted = |key: &str| within(asked, key, -far, far)?.ok_or_else(|| format!("`{key}` is wanted, in metres"));
    let (x, y) = (wanted("x")?, wanted("y")?);
    let z = within(asked, "z", teleport::HEIGHTS.0, teleport::HEIGHTS.1)?;
    let heading = within(asked, "heading", -360.0, 360.0)?.unwrap_or(0.0);
    let hold = match asked.get("hold_frames") {
        None => None,
        Some(_) => Some(whole(asked, "hold_frames", 0, 0, teleport::HOLD_MOST)?),
    };
    let ([x, y, z], hold) = teleport::to([x as f32, y as f32], z.map(|z| z as f32), heading as f32, hold)?;
    tracing::info!(x, y, z, heading, hold, "control: the player was teleported");
    let at = |v: f32| Json::from(rounded(f64::from(v)));
    Ok(map([("x", at(x)), ("y", at(y)), ("z", at(z)), ("hold_frames", hold.into())]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(line: &str) -> Json {
        Json::read(line).expect("JSON")
    }

    /// Without the switch every command that would do something is refused, and `get_camera` says so.
    #[test]
    fn without_the_bench_camera_nothing_is_done() {
        let _one = fly::GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        for cmd in COMMANDS {
            let r = run(cmd, &ask(r#"{"on":true,"mode":"on","scale":0.5,"yaw":0.1,"freeze":true}"#));
            if cmd == "get_camera" {
                let r = r.expect("it only looks");
                assert_eq!((r.get("mode"), r.get("hook_placed")), (Some(&"off".into()), Some(&false.into())));
            } else {
                assert!(r.unwrap_err().contains("LARP_BENCH_CAM=1"), "{cmd}");
            }
        }
        assert!(!fly::flying() && !hold::engaged() && !hold::is_locked());
    }

    /// The hook is taken as placed, and a camera handed to it as the title does.
    #[test]
    fn a_held_camera_is_said_to_hold_only_where_it_is_rendered() {
        let _one = fly::GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        let hand = |yaw: f32| {
            let at = fly::Pose { x: 100.0, y: 200.0, z: 30.0, yaw, pitch: 0.0 };
            let mut frame = [0u8; fly::WIDE];
            frame[..0x40].copy_from_slice(&fly::frame_bytes(at, false).unwrap());
            frame[fly::FOV_AT..fly::FOV_AT + 4].copy_from_slice(&50f32.to_le_bytes());
            frame
        };
        let push = |yaw: f32| {
            let mut frame = hand(yaw);
            fly::on_frame_consistent(&mut frame, None);
            fly::note_rendered(&frame);
        };
        fly::install_consistent(fly::ConsistentMode::On, 0);
        fly::set_flying(false);
        fly::set_hooked(true);
        push(0.5);
        let said = run("camhold", &ask(r#"{"on":true,"z":900,"pitch":-30,"degrees":true,"fov":60}"#)).expect("held");
        let wanted = said.get("wanted").expect("a place");
        assert_eq!(said.get("mode"), Some(&"camhold".into()));
        assert_eq!((wanted.get("x"), wanted.get("z")), (Some(&100.0.into()), Some(&900.0.into())), "x from the title's");
        assert_eq!((wanted.get("pitch_deg"), wanted.get("fov")), (Some(&(-30.0).into()), Some(&60.0.into())));
        assert_eq!(said.get("holds"), Some(&false.into()), "no camera of ours was handed on yet");
        push(0.7);
        assert_eq!(camera().get("holds"), Some(&true.into()));
        // Must fail: the title's own camera reaches the viewport.
        fly::note_rendered(&hand(0.7));
        assert_eq!(camera().get("holds"), Some(&false.into()));
        // A refused change leaves the flight as it was.
        for bad in [r#"{"on":true,"z":"high"}"#, r#"{"on":true,"fov":500}"#, r#"{"on":true,"pitch":3}"#, "{}", r#"{"on":1}"#] {
            assert!(run("camhold", &ask(bad)).is_err(), "{bad}");
        }
        assert_eq!(fly::pose().map(|p| p.z), Some(900.0));
        assert!(run("set_camera", &ask(r#"{"yaw":0.1}"#)).unwrap_err().contains("held"));
        let said = run("camhold", &ask(r#"{"on":false}"#)).expect("let go");
        assert_eq!((said.get("mode"), said.get("holds")), (Some(&"off".into()), None));
        assert!(run("camhold", &ask(r#"{"on":true,"angles":true,"z":1}"#)).is_err());
        let said = run("freecam", &ask(r#"{"on":true}"#)).expect("flies");
        assert_eq!(said.get("mode"), Some(&"freecam".into()));
        run("freecam", &ask(r#"{"on":false}"#)).expect("ends");
        fly::set_hooked(false);
        fly::install_consistent(fly::ConsistentMode::Off, 0);
    }

    #[test]
    fn the_clocks_words_are_read() {
        let at = |time: &str, freeze| Ask::At { time: time.into(), freeze };
        for (line, want) in [
            ("{}", Ask::Look),
            (r#"{"freeze":true}"#, Ask::Freeze),
            (r#"{"freeze":false}"#, Ask::Run),
            (r#"{"time":"7:05","freeze":true}"#, at("07:05", true)),
            (r#"{"hour":22}"#, at("22:00", false)),
            (r#"{"hour":0,"minute":30,"freeze":false}"#, at("00:30", false)),
        ] {
            assert_eq!(clock_ask(&ask(line)), Ok(want), "{line}");
        }
        for bad in [
            r#"{"time":"24:00"}"#,
            r#"{"time":"noon"}"#,
            r#"{"time":"hold"}"#,
            r#"{"hour":24}"#,
            r#"{"minute":5}"#,
            r#"{"time":"7:05","hour":7}"#,
            r#"{"freeze":"yes"}"#,
        ] {
            assert!(clock_ask(&ask(bad)).is_err(), "{bad}");
        }
        assert!(shows("2026-12-20 07:05:33", "07:05") && !shows("2026-12-20 17:05:07", "07:05"));
    }

    #[test]
    fn a_teleport_needs_a_place() {
        for bad in [r#"{"x":1}"#, r#"{"x":1,"y":1e9}"#, r#"{"x":1,"y":1,"z":20000}"#, r#"{"x":1,"y":1,"hold_frames":601}"#] {
            let why = teleported(&ask(bad)).unwrap_err();
            assert!(!why.contains("LARP_TELEPORT"), "{bad}: refused before the title is asked: {why}");
        }
        assert!(teleported(&ask(r#"{"x":1,"y":2}"#)).unwrap_err().contains("LARP_TELEPORT=1"));
    }

    #[test]
    fn angles_are_radians_unless_degrees_are_said() {
        assert_eq!(angles(&ask(r#"{"yaw":1}"#)), Ok((Some(1.0), None)));
        let (yaw, pitch) = angles(&ask(r#"{"yaw":180,"pitch":-90,"degrees":true}"#)).expect("degrees");
        assert!((yaw.unwrap() - std::f32::consts::PI).abs() < 1e-6 && (pitch.unwrap() + std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        assert!(angles(&ask(r#"{"yaw":180}"#)).is_err(), "the control: 180 radians are no angle");
    }
}
