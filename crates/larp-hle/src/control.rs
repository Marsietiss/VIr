//! The control port (`LARP_CONTROL=1`, off without it): a test tool on this PC asks the running
//! title for its figures, pictures and read-backs, and gives it pad input and the settings menu's
//! options (`docs/control-port.md`).
//!
//! It listens on 127.0.0.1 only, on `LARP_CONTROL_PORT` ([`DEFAULT`]). One JSON object a line:
//! `{"id": 1, "cmd": "hello"}` is answered by `{"id":1,"ok":true,"result":{..}}` or
//! `{"id":1,"ok":false,"error":".."}`. A line that does not begin with `{` ends the connection, so
//! a web page's request to the port does nothing.
//!
//! Only the bench commands reach into the title (`LARP_BENCH_CAM=1`): its camera and clock
//! ([`bench`]), its memory ([`memory`]; writes need an allow-list too) and the player's place
//! (`teleport`, also `LARP_TELEPORT=1`; [`crate::teleport`]). Files are written only as pictures and
//! read-backs with names of ours, into the folder the start names ([`folder`]).

mod bench;
mod json;
mod memory;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::modules::gameinput::ported;
use crate::settings;
use json::{Json, map};

/// The port without `LARP_CONTROL_PORT`.
const DEFAULT: u16 = 47810;
/// The protocol's number: raised when a command's meaning changes.
const PROTOCOL: u32 = 1;
/// The longest line read.
const LINE: u64 = 64 << 10;
/// A connection that says nothing for this long is closed.
const IDLE: Duration = Duration::from_secs(60);
/// The most connections at a time.
const CLIENTS: u32 = 4;
/// A picture job that takes no frame for this long is given up.
const NO_FRAME: Duration = Duration::from_secs(15);

const COMMANDS: [&str; 13] = [
    "hello",
    "get_stats",
    "capture_submit_index",
    "list_switches",
    "set_switch",
    "input",
    "keys",
    "release_input",
    "capture_frames",
    "read_pixels",
    "read_views",
    "log_views",
    "teleport",
];

/// The port's number from `LARP_CONTROL_PORT`'s value.
fn port_of(value: Option<&str>) -> Result<u16, String> {
    let Some(v) = value.map(str::trim).filter(|v| !v.is_empty()) else { return Ok(DEFAULT) };
    v.parse::<u16>().ok().filter(|&p| p >= 1024).ok_or_else(|| format!("LARP_CONTROL_PORT={v} is no port from 1024 to 65535"))
}

/// Where pictures and read-backs go: `LARP_CONTROL_DIR`, or `vir-control` in the temp folder.
fn folder() -> PathBuf {
    larp_core::config::env_path("LARP_CONTROL_DIR").unwrap_or_else(|| std::env::temp_dir().join("vir-control"))
}

/// Opens the port if `LARP_CONTROL` is on; called once, after the settings are read and before the
/// title starts.
pub fn start() {
    if !larp_core::switch::on("LARP_CONTROL") {
        return;
    }
    let opened = port_of(std::env::var("LARP_CONTROL_PORT").ok().as_deref())
        .and_then(|port| TcpListener::bind((Ipv4Addr::LOCALHOST, port)).map_err(|e| format!("127.0.0.1:{port} not opened: {e}")));
    let listener = match opened {
        Ok(listener) => listener,
        Err(why) => {
            tracing::warn!("LARP_CONTROL: NOTHING CHANGED: {why}");
            return;
        }
    };
    let at = listener.local_addr().map(|a| a.to_string()).unwrap_or_default();
    let run = std::thread::Builder::new().name("control port".into()).spawn(move || listen(&listener));
    match run {
        Ok(_) => {
            larp_gpu::control::turn_on();
            ported::turn_on();
            println!("control port   {at}, this PC only (LARP_CONTROL); pictures go to {}", folder().display());
            tracing::info!("LARP_CONTROL: CHANGED: the control port is open on {at}");
        }
        Err(e) => tracing::warn!("LARP_CONTROL: NOTHING CHANGED: no thread for the port: {e}"),
    }
}

fn listen(listener: &TcpListener) {
    static OPEN: AtomicU32 = AtomicU32::new(0);
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else {
            std::thread::sleep(Duration::from_millis(100));
            continue;
        };
        if OPEN.fetch_add(1, Relaxed) >= CLIENTS {
            OPEN.fetch_sub(1, Relaxed);
            let _ = stream.write_all(b"{\"id\":null,\"ok\":false,\"error\":\"too many connections\"}\n");
            continue;
        }
        let client = std::thread::Builder::new().name("control client".into()).spawn(move || {
            let _ = client(stream);
            OPEN.fetch_sub(1, Relaxed);
        });
        if client.is_err() {
            OPEN.fetch_sub(1, Relaxed);
        }
    }
}

fn client(stream: TcpStream) -> std::io::Result<()> {
    stream.set_read_timeout(Some(IDLE))?;
    stream.set_write_timeout(Some(IDLE))?;
    stream.set_nodelay(true)?;
    let mut out = stream.try_clone()?;
    let mut lines = BufReader::new(stream);
    loop {
        // (A web page's request begins with a method, never with `{`.)
        match lines.fill_buf()?.first() {
            Some(b'{') => {}
            Some(b'\r' | b'\n') => {
                lines.consume(1);
                continue;
            }
            _ => return Ok(()),
        }
        let mut line = Vec::new();
        (&mut lines).take(LINE).read_until(b'\n', &mut line)?;
        let whole = line.ends_with(b"\n");
        let reply = if whole { answer(&line) } else { refusal(Json::Null, "a line of at most 64 KiB, with its end, is wanted") };
        out.write_all(format!("{reply}\n").as_bytes())?;
        if !whole {
            return Ok(());
        }
    }
}

fn refusal(id: Json, why: &str) -> Json {
    map([("id", id), ("ok", false.into()), ("error", why.into())])
}

/// The reply to one line. A command that panics is answered too: the title runs on.
fn answer(line: &[u8]) -> Json {
    let asked = std::str::from_utf8(line).map_err(|e| e.to_string()).and_then(Json::read);
    let asked = match asked {
        Ok(asked) => asked,
        Err(why) => return refusal(Json::Null, &format!("no JSON: {why}")),
    };
    let id = asked.get("id").cloned().unwrap_or(Json::Null);
    let Some(Json::Text(cmd)) = asked.get("cmd") else { return refusal(id, "no `cmd`") };
    match std::panic::catch_unwind(|| run(cmd, &asked)) {
        Ok(Ok(result)) => map([("id", id), ("ok", true.into()), ("result", result)]),
        Ok(Err(why)) => refusal(id, &why),
        Err(_) => refusal(id, "the command failed inside the program; its log has the panic"),
    }
}

fn commands() -> impl Iterator<Item = &'static str> {
    COMMANDS.into_iter().chain(bench::COMMANDS).chain(memory::COMMANDS)
}

fn number(asked: &Json, key: &str) -> Result<Option<f64>, String> {
    match asked.get(key) {
        None => Ok(None),
        Some(Json::Number(n)) => Ok(Some(*n)),
        Some(_) => Err(format!("{key}: a number is wanted")),
    }
}

/// A whole number from `least` to `most`, or `without` where none is given.
fn whole(asked: &Json, key: &str, without: u32, least: u32, most: u32) -> Result<u32, String> {
    match number(asked, key)? {
        None => Ok(without),
        Some(n) if n.fract() == 0.0 && (f64::from(least)..=f64::from(most)).contains(&n) => Ok(n as u32),
        Some(n) => Err(format!("{key}: {n} is no whole number from {least} to {most}")),
    }
}

fn word<'a>(asked: &'a Json, key: &str) -> Result<Option<&'a str>, String> {
    match asked.get(key) {
        None => Ok(None),
        Some(Json::Text(t)) => Ok(Some(t)),
        Some(_) => Err(format!("{key}: a text is wanted")),
    }
}

/// `x`, `y`, `w` and `h`: all of them or none.
fn part(asked: &Json) -> Result<Option<[u32; 4]>, String> {
    if ["x", "y", "w", "h"].iter().all(|k| asked.get(k).is_none()) {
        return Ok(None);
    }
    let one = |key: &str, least: u32| match asked.get(key) {
        Some(_) => whole(asked, key, 0, least, 1 << 16),
        None => Err("a part needs x, y, w and h".to_owned()),
    };
    Ok(Some([one("x", 0)?, one("y", 0)?, one("w", 1)?, one("h", 1)?]))
}

fn run(cmd: &str, asked: &Json) -> Result<Json, String> {
    match cmd {
        _ if bench::COMMANDS.contains(&cmd) => bench::run(cmd, asked),
        _ if memory::COMMANDS.contains(&cmd) => memory::run(cmd, asked),
        "hello" => Ok(hello()),
        "get_stats" => Ok(stats(whole(asked, "frames", 120, 1, 2000)? as usize)),
        "capture_submit_index" => {
            let path = larp_gpu::control::capture_submit_index(&folder())?;
            Ok(map([("file", path.to_string_lossy().into_owned().into())]))
        }
        "list_switches" => Ok(switches()),
        "set_switch" => {
            let name = word(asked, "name")?.ok_or("`name` is wanted (list_switches)")?;
            let value = match asked.get("value") {
                Some(Json::Text(t)) => t.clone(),
                Some(Json::Number(n)) => n.to_string(),
                Some(Json::Bool(b)) => if *b { "on" } else { "off" }.to_owned(),
                _ => return Err("`value` is wanted (list_switches has the choices)".into()),
            };
            set_switch(name, &value)
        }
        "input" => {
            let steps = match asked.get("steps") {
                Some(Json::Text(t)) => t.clone(),
                Some(Json::List(l)) => {
                    let line = |v: &Json| match v {
                        Json::Text(t) => Ok(t.clone()),
                        _ => Err("steps: a list of texts".to_owned()),
                    };
                    l.iter().map(line).collect::<Result<Vec<_>, _>>()?.join("\n")
                }
                _ => return Err("`steps` is wanted: `<seconds>s <what>`, one a line, as LARP_INPUT_SCRIPT has them, from now".into()),
            };
            let (steps, seconds) = ported::play(&steps)?;
            Ok(map([("steps", (steps as u64).into()), ("seconds", rounded(seconds).into())]))
        }
        "keys" => {
            let Some(Json::List(keys)) = asked.get("keys") else { return Err("`keys` is wanted: a list of key names".into()) };
            let key = |v: &Json| match v {
                Json::Text(t) => ported::key(t).ok_or_else(|| format!("no key `{t}`")),
                _ => Err("keys: a list of key names".to_owned()),
            };
            let keys = keys.iter().map(key).collect::<Result<Vec<u8>, _>>()?;
            let ms = whole(asked, "ms", 150, 20, 60_000)?;
            ported::hold(&keys, Duration::from_millis(u64::from(ms)))?;
            Ok(map([("keys", (keys.len() as u64).into()), ("ms", ms.into())]))
        }
        "release_input" => {
            ported::release();
            Ok(Json::Map(Vec::new()))
        }
        "capture_frames" => {
            let size = match part(asked)? {
                Some([x, y, w, h]) => format!("{x},{y},{w},{h}"),
                None => word(asked, "size")?.unwrap_or("full").to_owned(),
            };
            job(larp_gpu::control::Ask {
                frames: whole(asked, "count", 1, 1, larp_gpu::control::MOST)?,
                every: whole(asked, "every", 1, 1, 600)?,
                folder: Some(made_folder()?),
                pictures: true,
                size,
                ..Default::default()
            })
        }
        "read_pixels" => job(larp_gpu::control::Ask {
            frames: whole(asked, "count", 1, 1, 60)?,
            every: whole(asked, "every", 1, 1, 600)?,
            size: "full".into(),
            bytes: Some(part(asked)?.ok_or("a part is wanted: x, y, w and h")?),
            ..Default::default()
        }),
        "read_views" => {
            let views = word(asked, "views")?.ok_or("`views` is wanted, as LARP_READ_PIXELS takes them")?.to_owned();
            let picture = matches!(asked.get("picture"), Some(Json::Bool(true)));
            job(larp_gpu::control::Ask {
                frames: whole(asked, "count", 1, 1, 30)?,
                every: 1,
                folder: Some(made_folder()?),
                pictures: picture,
                size: "full".into(),
                views,
                ..Default::default()
            })
        }
        "log_views" => {
            let programs = word(asked, "programs")?.ok_or("`programs` is wanted: hash prefixes, separated by `,`")?;
            let seconds = number(asked, "seconds")?.unwrap_or(5.0).clamp(0.1, 30.0);
            log_views(programs, Duration::from_secs_f64(seconds))
        }
        "teleport" => bench::teleported(asked),
        _ => Err(format!("no command `{cmd}`; there are {}", commands().collect::<Vec<_>>().join(", "))),
    }
}

fn made_folder() -> Result<PathBuf, String> {
    let folder = folder();
    std::fs::create_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    Ok(folder)
}

fn hello() -> Json {
    let s = larp_gpu::control::stats(0);
    map([
        ("name", "VIr control port".into()),
        ("protocol", PROTOCOL.into()),
        ("build", larp_gpu::control::build().into()),
        ("pid", std::process::id().into()),
        ("frame", s.frame.into()),
        ("in_world", s.world.is_some().into()),
        ("folder", folder().display().to_string().into()),
        ("commands", commands().collect::<Vec<_>>().into()),
    ])
}

fn rounded(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// The value below which `share` of the sorted `times` lie.
fn share(times: &[f32], share: f64) -> f64 {
    let at = ((times.len() as f64 * share) as usize).min(times.len().saturating_sub(1));
    times.get(at).map_or(0.0, |&v| rounded(f64::from(v)))
}

/// `LARP_LANE_BALLAST`'s counts since the start, sums, for a bench to take the difference of; `loads`
/// are those asked for now, each with its own since it was.
fn lane_ballast(f: larp_gpu::LaneBallast) -> Json {
    let counts = |c: &larp_gpu::LaneBallastCounts| {
        map([
            ("frames", c.frames.into()),
            ("acted", c.acted.into()),
            ("serial", c.serial.into()),
            ("alone_ms", rounded(c.alone_ms).into()),
            ("beside_ms", rounded(c.beside_ms).into()),
            ("lag_ms", rounded(c.lag_ms).into()),
            ("sizing", c.sizing.into()),
            ("skipped", c.skipped.into()),
            ("spilled", c.spilled.into()),
            ("unseen", c.unseen.into()),
            ("aside", c.aside.into()),
            ("behind", c.behind.into()),
            ("held_up_ms", rounded(c.held_up_ms).into()),
            ("failed", c.failed.into()),
        ])
    };
    let joined = |a: Json, b: Json| match (a, b) {
        (Json::Map(mut a), Json::Map(b)) => {
            a.extend(b);
            Json::Map(a)
        }
        (a, _) => a,
    };
    let load = |(spec, size, alone, c): (String, u32, Option<f64>, larp_gpu::LaneBallastCounts)| {
        joined(map([("spec", spec.into()), ("size", size.into()), ("sized_ms", alone.map(rounded).into())]), counts(&c))
    };
    let loads: Vec<Json> = f.loads.into_iter().map(load).collect();
    joined(map([("on", f.on.into()), ("asked", f.asked.into()), ("loads", loads.into())]), counts(&f.counts))
}

fn stats(frames: usize) -> Json {
    let s = larp_gpu::control::stats(frames);
    let mut sorted: Vec<f32> = s.frames.iter().map(|f| f.0).collect();
    sorted.sort_unstable_by(f32::total_cmp);
    let n = sorted.len().max(1) as f64;
    let mean = f64::from(sorted.iter().sum::<f32>()) / n;
    let times = map([
        ("frames", (sorted.len() as u64).into()),
        ("fps", rounded(if mean > 0.0 { 1000.0 / mean } else { 0.0 }).into()),
        ("mean_ms", rounded(mean).into()),
        ("median_ms", share(&sorted, 0.5).into()),
        ("p95_ms", share(&sorted, 0.95).into()),
        ("p99_ms", share(&sorted, 0.99).into()),
        ("longest_ms", share(&sorted, 1.0).into()),
        ("draws", rounded(s.frames.iter().map(|f| f64::from(f.1)).sum::<f64>() / n).into()),
    ]);
    let second = s.second.map(|x| {
        map([
            ("fps", rounded(x.fps).into()),
            ("ms", rounded(x.ms).into()),
            ("draws", rounded(x.draws).into()),
            ("submit_ms", rounded(x.submit_ms).into()),
            ("card_wait_ms", rounded(x.card_wait_ms).into()),
            ("copied_mb", rounded(x.copied_mb).into()),
            ("dropped", rounded(x.dropped).into()),
            ("card_busy_percent", x.busy.map(rounded).into()),
        ])
    });
    let [made, loaded, making, queued] = s.pipelines;
    let pose = crate::vehicle::pose().map(|p| {
        let v = |v: f32| Json::from(rounded(f64::from(v)));
        map([("x", v(p.x)), ("y", v(p.y)), ("z", v(p.z)), ("heading", v(p.heading)), ("in_vehicle", p.in_vehicle.into())])
    });
    let world = crate::benchworld::state().map(|w| {
        let [vehicles, peds, objects] = w.counts.map(|n| n.map(f64::from));
        map([
            ("clock", w.clock.into()),
            ("clock_stands", w.clock_stands.into()),
            ("time_set_again", w.time_set_again.into()),
            ("weather", w.weather.into()),
            ("weather_forced", w.weather_forced.into()),
            ("vehicles", vehicles.into()),
            ("peds", peds.into()),
            ("objects", objects.into()),
        ])
    });
    let lighting_ccd = crate::modules::placement::lighting_ccd_control_snapshot().map(|(mode, state)| {
        map([("mode", mode.into()), ("state", state.into())])
    });
    map([
        ("frame", s.frame.into()),
        ("lighting_phase_ccd", lighting_ccd.into()),
        ("since_present_ms", s.since_present_ms.map(rounded).into()),
        ("output", s.output.to_vec().into()),
        ("last_frames", times),
        ("last_second", second.into()),
        ("pipelines", map([("made", made.into()), ("loaded", loaded.into()), ("making", making.into()), ("queued", queued.into())])),
        ("in_world", s.world.is_some().into()),
        ("world_frame", s.world.map(|w| w.0).into()),
        ("seconds_in_world", s.world.map(|w| rounded(w.1)).into()),
        ("card_memory_mb", s.card_memory.map(|[used, _]| used >> 20).into()),
        ("card_budget_mb", s.card_memory.map(|[_, budget]| budget >> 20).into()),
        ("seat", format!("{:?}", crate::vehicle::seat()).into()),
        ("player", pose.into()),
        ("world", world.into()),
        ("input_left", ported::left().map(rounded).into()),
        ("lane_ballast", s.lane_ballast.map(lane_ballast).into()),
    ])
}

/// The performance panel's sizes: the one thing to set that is no option of the settings file.
const PANEL: [&str; 4] = ["off", "small", "medium", "details"];

fn switches() -> Json {
    let mut list: Vec<Json> = settings::port_list()
        .into_iter()
        .map(|o| {
            map([
                ("name", o.key.into()),
                ("value", o.value.into()),
                ("choices", o.choices.into()),
                ("about", o.about.into()),
                ("live", o.refused.is_none().into()),
                ("when", o.when.into()),
                ("not_now_because", o.refused.into()),
                ("environment", o.env.into()),
            ])
        })
        .collect();
    list.push(map([
        ("name", "panel_shown".into()),
        ("choices", PANEL.to_vec().into()),
        ("about", "The performance panel in the corner.".into()),
        ("live", true.into()),
        ("when", "at once".into()),
    ]));
    if let Some((mode, state)) = crate::modules::placement::lighting_ccd_control_snapshot() {
        list.push(map([
            ("name", "lighting_phase_ccd".into()),
            ("value", mode.into()),
            ("choices", crate::modules::placement::LIGHTING_BENCH_CHOICES.to_vec().into()),
            ("about", "Applies only to the exact Lighting phase in this explicitly armed run.".into()),
            ("live", true.into()),
            ("when", state.into()),
        ]));
    }
    let bench = crate::benchcam::on();
    list.push(map([
        ("name", "bench_cam".into()),
        ("value", if bench { "on" } else { "off" }.into()),
        ("about", "The bench camera: camhold, freecam, follow, nocine, clock, time_scale, teleport.".into()),
        ("live", false.into()),
        ("when", "the next start".into()),
        ("not_now_because", "it is read once, at the start".into()),
        ("environment", "LARP_BENCH_CAM".into()),
    ]));
    let note = "A change lasts for this run; settings.ini is not written. The LARP_ switches that are not named here \
                are read once, at the start: give them to the next start.";
    map([("switches", list.into()), ("note", note.into())])
}

/// A switch that can change now, as the bench camera's menu lists it (`crate::benchcam::menu`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LiveSwitch {
    pub name: String,
    /// None where nothing says what it is now.
    pub value: Option<String>,
    pub choices: Vec<String>,
    pub about: String,
}

/// What [`set_switch`] takes beside the list of [`switches`] and has few values: the measuring
/// switches, refused where the start did not make them live. The ones with numbers are left to the port.
const MEASURING: [(&str, &[&str], &str); 14] = [
    ("layer_wait_exact", &["on", "off"], "The layer's waits between the host queues, exact. Needs LARP_LAYER_WAIT_EXACT=live or 1."),
    ("layer_wait_fresh", &["0", "1", "2"], "The exact rule's level for textures never shown (LARP_LAYER_WAIT_FRESH)."),
    ("card_times", &["on", "off"], "GPU times by kind of work in the log; costs frame time. Needs LARP_CARD_TIMES=live or 1."),
    ("card_copy_join", &["on", "off"], "Copies between host copies ride in one list (LARP_CARD_COPY_JOIN)."),
    ("mi_collect", &["on", "off"], "The allocator's idle collects. Needs LARP_MI_COLLECT."),
    ("mi_force", &["on", "off"], "The allocator's collects are forced ones."),
    ("pieces_let_go", &["on", "off"], "Idle pieces of upload buffers are let go (LARP_RAM_PIECES_LET_GO)."),
    ("twin_lazy", &["on", "off", "2", "3"], "A texture's twin is made at its first ask, at 2 its first use, at 3 given back at rest (LARP_RAM_TWIN_LAZY)."),
    ("tex_heap_compact", &["on", "off"], "The textures' heaps are emptied whole, a little a frame (LARP_RAM_TEX_HEAP_COMPACT)."),
    ("vram_gov", &["on", "off"], "The layer's card memory releases run by how full the card is (LARP_VRAM_GOV)."),
    ("lighting_ccd_plain", &["on", "off"], "The Lighting phase on the smaller L3 at every call. Needs LARP_LIGHTING_PHASE_CCD_BENCH=1."),
    ("list_worker_ccd", &["small", "launch"], "The list workers on the smaller L3, or as launched."),
    ("rr_queue", &["graphics", "compute", "alt"], "Where Ray Reconstruction is evaluated. Needs LARP_ASYNC_COMPUTE=1."),
    ("form_alt", &["off", "prepare", "state", "own"], "Second forms of shader programs; a set of the plan by its name. Needs LARP_FORM_ALT=<plan file>."),
];

/// The switches that can change now: those of `list_switches`, then [`MEASURING`].
pub(crate) fn live_switches() -> Vec<LiveSwitch> {
    let Json::Map(reply) = switches() else { return Vec::new() };
    let Some((_, Json::List(list))) = reply.into_iter().find(|(k, _)| k == "switches") else { return Vec::new() };
    let said = |s: &Json, key: &str| match s.get(key) {
        Some(Json::Text(t)) => Some(t.clone()),
        _ => None,
    };
    let listed = list.iter().filter(|s| s.get("live") == Some(&Json::Bool(true))).filter_map(|s| {
        let choices = match s.get("choices") {
            Some(Json::List(c)) => c.iter().filter_map(|c| if let Json::Text(t) = c { Some(t.clone()) } else { None }).collect(),
            _ => Vec::new(),
        };
        let about = said(s, "about").unwrap_or_default();
        Some(LiveSwitch { name: said(s, "name")?, value: said(s, "value"), choices, about })
    });
    let measuring = MEASURING.iter().map(|(name, choices, about)| LiveSwitch {
        name: (*name).to_owned(),
        value: None,
        choices: choices.iter().map(|c| (*c).to_owned()).collect(),
        about: (*about).to_owned(),
    });
    listed.chain(measuring).filter(|s| !s.choices.is_empty()).collect()
}

/// Carries out a line as the port would, for the bench camera's menu: what to say of it in a few words.
pub(crate) fn from_menu(line: &str) -> Result<String, String> {
    let reply = answer(line.as_bytes());
    if reply.get("ok") != Some(&Json::Bool(true)) {
        return Err(match reply.get("error") {
            Some(Json::Text(why)) => why.clone(),
            _ => "no answer".to_owned(),
        });
    }
    let result = reply.get("result");
    let of = |key: &str| result.and_then(|r| r.get(key));
    let word = |key: &str| match of(key) {
        Some(Json::Text(t)) => Some(t.clone()),
        Some(Json::Bool(b)) => Some(if *b { "on" } else { "off" }.to_owned()),
        Some(Json::Number(n)) => Some(n.to_string()),
        _ => None,
    };
    if of("applied") == Some(&Json::Bool(false)) {
        return Ok(word("note").unwrap_or_else(|| "not done yet".to_owned()));
    }
    Ok(match (word("name"), word("now"), word("when")) {
        (Some(name), Some(now), Some(when)) => format!("{name}: {now}, {when}"),
        _ => "done".to_owned(),
    })
}

fn set_switch(name: &str, value: &str) -> Result<Json, String> {
    if name.eq_ignore_ascii_case("lighting_phase_ccd") {
        let was = crate::modules::placement::lighting_ccd_control_set(value)?;
        let (now, state) = crate::modules::placement::lighting_ccd_control_snapshot()
            .ok_or("Lighting CCD benchmark observer is not active")?;
        return Ok(map([
            ("name", "lighting_phase_ccd".into()),
            ("was", was.into()),
            ("now", now.into()),
            ("requested", value.to_owned().into()),
            ("when", state.into()),
        ]));
    }
    if name.eq_ignore_ascii_case("list_worker_ccd") {
        let small = match value.to_ascii_lowercase().as_str() {
            "small" | "on" => true,
            "launch" | "off" => false,
            _ => return Err("list_worker_ccd: small, launch".into()),
        };
        let was = larp_gpu::list::deferred_translation_live(small)?;
        tracing::info!(small, "control: list_worker_ccd set live");
        return Ok(map([
            ("name", "list_worker_ccd".into()),
            ("was", if was { "small" } else { "launch" }.into()),
            ("now", if small { "small" } else { "launch" }.into()),
            ("when", "each worker's next list".into()),
        ]));
    }
    if name.eq_ignore_ascii_case("lighting_ccd_plain") {
        let on = matches!(value.to_ascii_lowercase().as_str(), "on" | "1" | "true");
        let was = crate::modules::placement::lighting_plain_set(on)?;
        tracing::info!(on, "control: lighting_ccd_plain set live");
        return Ok(map([("name", "lighting_ccd_plain".into()), ("was", was.into()), ("now", on.into()), ("when", "the next Lighting phase".into())]));
    }
    if name.eq_ignore_ascii_case("barrier_probe") {
        let level: u32 = value.trim().parse().map_err(|_| "barrier_probe: 0, 1 or 2".to_owned())?;
        let was = larp_gpu::set_barrier_probe_live(level)?;
        tracing::info!(level, "control: barrier_probe set live (diagnostic, unsafe)");
        return Ok(map([("name", "barrier_probe".into()), ("was", u64::from(was).into()), ("now", u64::from(level).into()), ("when", "the next barrier".into())]));
    }
    if name.eq_ignore_ascii_case("late_most") {
        let most: usize = value.trim().parse().map_err(|_| "late_most: a number, 64..=4096, or 0 for the launch value".to_owned())?;
        let was = larp_gpu::set_late_most_live(most)?;
        tracing::info!(most, "control: late_most set live");
        return Ok(map([("name", "late_most".into()), ("was", (was as u64).into()), ("now", (most as u64).into()), ("when", "at once".into())]));
    }
    type Set = fn(&str) -> Result<String, String>;
    let bench: [(&str, Set); 2] = [("bench_clock", crate::benchworld::set_clock), ("bench_weather", crate::benchworld::set_weather)];
    if let Some((name, set)) = bench.into_iter().find(|(n, _)| name.eq_ignore_ascii_case(n)) {
        let now = set(value)?;
        tracing::info!(now, "control: {name} set live");
        return Ok(map([("name", name.into()), ("now", now.into()), ("when", "the clock's next update in play".into())]));
    }
    if name.eq_ignore_ascii_case("card_times") {
        let on = matches!(value.to_ascii_lowercase().as_str(), "on" | "1" | "true");
        let was = larp_gpu::cardzones::set_times_live(on)?;
        tracing::info!(on, was, "control: card_times set live");
        return Ok(map([("name", "card_times".into()), ("was", was.into()), ("now", on.into()), ("when", "each list's next recording".into())]));
    }
    if name.eq_ignore_ascii_case("lane_ballast") {
        let (was, now) = larp_gpu::set_lane_ballast_live(value)?;
        tracing::info!(was, now, "control: lane_ballast set live");
        return Ok(map([("name", "lane_ballast".into()), ("was", was.into()), ("now", now.into()), ("when", "the next frame".into())]));
    }
    if name.eq_ignore_ascii_case("layer_wait_exact") {
        let on = matches!(value.to_ascii_lowercase().as_str(), "on" | "1" | "true");
        let was = larp_gpu::set_layer_wait_exact_live(on)?;
        return Ok(map([("name", "layer_wait_exact".into()), ("was", was.into()), ("now", on.into()), ("when", "the next wait decided".into())]));
    }
    if name.eq_ignore_ascii_case("layer_wait_fresh") {
        let level: u8 = value.trim().parse().map_err(|_| "layer_wait_fresh: 0, 1 or 2".to_owned())?;
        let was = larp_gpu::set_layer_wait_fresh_live(level)?;
        return Ok(map([("name", "layer_wait_fresh".into()), ("was", u64::from(was).into()), ("now", u64::from(level).into()), ("when", "the next send".into())]));
    }
    if name.eq_ignore_ascii_case("mi_collect") {
        let on = matches!(value.to_ascii_lowercase().as_str(), "on" | "1" | "true");
        let was = larp_core::mipurge::set_collect_live(on)?;
        tracing::info!(on, "control: mi_collect set live");
        return Ok(map([("name", "mi_collect".into()), ("was", was.into()), ("now", on.into()), ("when", "the next idle collect".into())]));
    }
    if name.eq_ignore_ascii_case("card_copy_join") {
        let on = matches!(value.to_ascii_lowercase().as_str(), "on" | "1" | "true");
        let (was, joined) = larp_gpu::set_card_copy_join_live(on);
        let [only_dirty, only_copies, apart, shared] = larp_gpu::card_copy_meets();
        tracing::info!(on, joined, only_dirty, only_copies, apart, shared, "control: card_copy_join set live");
        return Ok(map([("name", "card_copy_join".into()), ("was", was.into()), ("now", on.into()), ("joined", joined.into()), ("when", "the next submission".into())]));
    }
    if name.eq_ignore_ascii_case("mi_purge_ms") {
        let (was, now) = larp_core::mipurge::set_delay_live(value)?;
        tracing::info!(now, "control: mi_purge_ms set live");
        return Ok(map([("name", "mi_purge_ms".into()), ("was", (was as u64).into()), ("now", (now as u64).into()), ("when", "each free from now".into())]));
    }
    if name.eq_ignore_ascii_case("mi_force") {
        let on = matches!(value.to_ascii_lowercase().as_str(), "on" | "1" | "true");
        let was = larp_core::mipurge::set_force_live(on)?;
        tracing::info!(on, "control: mi_force set live");
        return Ok(map([("name", "mi_force".into()), ("was", was.into()), ("now", on.into()), ("when", "each thread's next collect".into())]));
    }
    if name.eq_ignore_ascii_case("dstorage_workers") {
        let n: usize = value.trim().parse().map_err(|_| "dstorage_workers: a number, 0 = all started".to_owned())?;
        let was = crate::modules::dstorage::set_workers_live(n);
        tracing::info!(n, "control: dstorage_workers set live");
        return Ok(map([("name", "dstorage_workers".into()), ("was", (was as u64).into()), ("now", (n as u64).into()), ("when", "each worker's next job".into())]));
    }
    if name.eq_ignore_ascii_case("inflate_pool_mb") {
        let was = crate::modules::dstorage::set_inflate_pool_live(value)?;
        tracing::info!(value, "control: inflate_pool_mb set live");
        return Ok(map([("name", "inflate_pool_mb".into()), ("was", (was as u64).into()), ("now", value.trim().to_owned().into()), ("when", "each worker's next chunk".into())]));
    }
    if name.eq_ignore_ascii_case("alloc_idle") {
        let frames: u64 = value.trim().parse().map_err(|_| "alloc_idle: frames, or 0 for the launch value".to_owned())?;
        let was = larp_gpu::set_alloc_idle_live(frames)?;
        tracing::info!(frames, "control: alloc_idle set live");
        return Ok(map([("name", "alloc_idle".into()), ("was", was.into()), ("now", frames.into()), ("when", "the next sweep".into())]));
    }
    if name.eq_ignore_ascii_case("tex_drain_budget_us") {
        let us: u64 = value.trim().parse().map_err(|_| "tex_drain_budget_us: microseconds a frame, or 0 for no budget".to_owned())?;
        let was = larp_gpu::set_tex_drain_budget_live(us)?;
        tracing::info!(us, "control: tex_drain_budget_us set live");
        return Ok(map([("name", "tex_drain_budget_us".into()), ("was", was.into()), ("now", us.into()), ("when", "the next drain".into())]));
    }
    if name.eq_ignore_ascii_case("tex_compact_budget_us") {
        let us: u64 = value.trim().parse().map_err(|_| "tex_compact_budget_us: microseconds a frame, or 0 for no budget".to_owned())?;
        let was = larp_gpu::set_tex_compact_budget_live(us)?;
        tracing::info!(us, "control: tex_compact_budget_us set live");
        return Ok(map([("name", "tex_compact_budget_us".into()), ("was", was.into()), ("now", us.into()), ("when", "the next look".into())]));
    }
    if name.eq_ignore_ascii_case("tex_drain_offthread") {
        let on = matches!(value.to_ascii_lowercase().as_str(), "on" | "1" | "true");
        let was = larp_gpu::set_tex_drain_offthread_live(on);
        tracing::info!(on, "control: tex_drain_offthread set live");
        return Ok(map([("name", "tex_drain_offthread".into()), ("was", was.into()), ("now", on.into()), ("when", "the next drain".into())]));
    }
    if name.eq_ignore_ascii_case("tex_drain_in_prelude") {
        let on = matches!(value.to_ascii_lowercase().as_str(), "on" | "1" | "true");
        let was = larp_gpu::set_tex_drain_in_prelude_live(on);
        tracing::info!(on, "control: tex_drain_in_prelude set live");
        return Ok(map([("name", "tex_drain_in_prelude".into()), ("was", was.into()), ("now", on.into()), ("when", "the next submission".into())]));
    }
    if name.eq_ignore_ascii_case("upload_when_idle") {
        let (was, now) = larp_gpu::set_upload_when_idle_live(value)?;
        tracing::info!(was, now, "control: upload_when_idle set live (us)");
        return Ok(map([("name", "upload_when_idle".into()), ("was", was.into()), ("now", now.into()), ("when", "the title's next queue call".into())]));
    }
    if name.eq_ignore_ascii_case("upload_prelude") {
        let (was, now) = larp_gpu::set_upload_prelude_live(value)?;
        tracing::info!(was, now, "control: upload_prelude set live (KB a submission)");
        return Ok(map([("name", "upload_prelude".into()), ("was", was.into()), ("now", now.into()), ("when", "the next submission".into())]));
    }
    if name.eq_ignore_ascii_case("ram_give_spread") {
        let on = matches!(value.to_ascii_lowercase().as_str(), "on" | "1" | "true");
        let was = larp_gpu::set_ram_give_spread_live(on);
        tracing::info!(on, "control: ram_give_spread set live");
        return Ok(map([("name", "ram_give_spread".into()), ("was", was.into()), ("now", on.into()), ("when", "the RAM count's next walk".into())]));
    }
    if name.eq_ignore_ascii_case("tex_make_ahead") {
        let on = matches!(value.to_ascii_lowercase().as_str(), "on" | "1" | "true");
        let was = larp_gpu::set_tex_make_ahead_live(on);
        tracing::info!(on, "control: tex_make_ahead set live");
        return Ok(map([("name", "tex_make_ahead".into()), ("was", was.into()), ("now", on.into()), ("when", "the next texture".into())]));
    }
    if name.eq_ignore_ascii_case("staging_share_mb") {
        let (was, now) = larp_gpu::set_staging_share_live(value)?;
        tracing::info!(was, now, "control: staging_share_mb set live");
        return Ok(map([("name", "staging_share_mb".into()), ("was", was.into()), ("now", now.into()), ("when", "each arena's next start; the rest within two seconds".into())]));
    }
    if name.eq_ignore_ascii_case("pieces_let_go") {
        let on = matches!(value.to_ascii_lowercase().as_str(), "on" | "1" | "true");
        let was = larp_gpu::set_pieces_let_go_live(on);
        tracing::info!(on, "control: pieces_let_go set live");
        return Ok(map([("name", "pieces_let_go".into()), ("was", was.into()), ("now", on.into()), ("when", "the next upload buffer; idle ones within two seconds".into())]));
    }
    if name.eq_ignore_ascii_case("prepass_idle") {
        let secs: u64 = value.trim().parse().map_err(|_| "prepass_idle: seconds, or 0 for off".to_owned())?;
        let was = larp_gpu::set_prepass_idle_live(secs);
        tracing::info!(secs, "control: prepass_idle set live");
        return Ok(map([("name", "prepass_idle".into()), ("was", was.into()), ("now", secs.into()), ("when", "the next lease, return or card memory line".into())]));
    }
    if name.eq_ignore_ascii_case("form_alt") {
        let (was, now, when) = larp_gpu::formalt::set_live(value)?;
        if !value.trim().eq_ignore_ascii_case("state") {
            tracing::info!(was, now, "control: form_alt set live");
        }
        return Ok(map([("name", "form_alt".into()), ("was", was.into()), ("now", now.into()), ("when", when.into())]));
    }
    if name.eq_ignore_ascii_case("rr_queue") {
        let (was, now) = larp_gpu::set_rr_queue_live(value)?;
        tracing::info!(now, "control: rr_queue set live");
        return Ok(map([("name", "rr_queue".into()), ("was", was.into()), ("now", now.into()), ("when", "the next evaluation".into())]));
    }
    if name.eq_ignore_ascii_case("twin_lazy") {
        let level: u8 = match value.trim() {
            "3" => 3,
            "2" | "views" => 2,
            "1" | "on" => 1,
            "0" | "off" => 0,
            _ => {
                return Err("twin_lazy: off, on (made at the first ask), 2 (at the first use: view slots wait) or 3 (those of textures \
                            created in unordered access too, and given back at rest)"
                    .to_owned());
            }
        };
        let (was, gone, bytes) = larp_gpu::set_twin_lazy_live(level);
        tracing::info!(level, gone, mb = bytes >> 20, "control: twin_lazy set live");
        return Ok(map([
            ("name", "twin_lazy".into()),
            ("was", u64::from(was).into()),
            ("now", u64::from(level).into()),
            ("let_go", gone.into()),
            ("let_go_mb", (bytes >> 20).into()),
            ("when", "at once; a twin let go is made again at its first ask".into()),
        ]));
    }
    if name.eq_ignore_ascii_case("tex_heap_idle") {
        let secs: u64 = value.trim().parse().map_err(|_| "tex_heap_idle: seconds (at most 3600), or 0 for off".to_owned())?;
        let was = larp_gpu::set_tex_heap_idle_live(secs);
        tracing::info!(secs, "control: tex_heap_idle set live");
        return Ok(map([("name", "tex_heap_idle".into()), ("was", was.into()), ("now", secs.min(3600).into()), ("when", "from the next second".into())]));
    }
    if name.eq_ignore_ascii_case("tex_heap_pack") {
        let on = match value.trim() {
            "1" | "on" => true,
            "0" | "off" => false,
            _ => return Err("tex_heap_pack: on or off".to_owned()),
        };
        let was = larp_gpu::set_tex_heap_pack_live(on);
        tracing::info!(on, "control: tex_heap_pack set live");
        return Ok(map([("name", "tex_heap_pack".into()), ("was", was.into()), ("now", on.into()), ("when", "the next texture placed".into())]));
    }
    if name.eq_ignore_ascii_case("tex_heap_compact") {
        let us: u64 = match value.trim() {
            "on" => 1,
            "off" => 0,
            us => us.parse().map_err(|_| "tex_heap_compact: microseconds a frame, 1 or on for the stock time, 0 or off".to_owned())?,
        };
        let (was, now) = larp_gpu::set_tex_heap_compact_live(us)?;
        tracing::info!(us = now, "control: tex_heap_compact set live");
        return Ok(map([("name", "tex_heap_compact".into()), ("was", was.into()), ("now", now.into()), ("when", "the next submission".into())]));
    }
    if name.eq_ignore_ascii_case("vram_gov") {
        let on = match value.trim() {
            "1" | "on" => true,
            "0" | "off" => false,
            _ => return Err("vram_gov: on or off".to_owned()),
        };
        let was = larp_gpu::set_vram_gov_live(on);
        tracing::info!(on, "control: vram_gov set live");
        return Ok(map([("name", "vram_gov".into()), ("was", was.into()), ("now", on.into()), ("when", "the next frame".into())]));
    }
    if name.eq_ignore_ascii_case("card_constants_shelf") {
        let on = match value.trim() {
            "1" | "on" => true,
            "0" | "off" => false,
            _ => return Err("card_constants_shelf: on or off".to_owned()),
        };
        let was = larp_gpu::set_constants_shelf_live(on);
        tracing::info!(on, "control: card_constants_shelf set live");
        return Ok(map([("name", "card_constants_shelf".into()), ("was", was.into()), ("now", on.into()), ("when", "each list's next reset and first copy".into())]));
    }
    if name.eq_ignore_ascii_case("card_constants_kb") {
        let kb: u64 = value.trim().parse().map_err(|_| "card_constants_kb: 64..=1024, or 0 for the launch value".to_owned())?;
        let was = larp_gpu::set_card_constants_first_live(kb);
        tracing::info!(kb, "control: card_constants_kb set live");
        return Ok(map([("name", "card_constants_kb".into()), ("was", was.into()), ("now", kb.into()), ("when", "each list's next reset or first copy".into())]));
    }
    if name.eq_ignore_ascii_case("dstorage_priority") {
        let was = crate::modules::dstorage::set_priority_live(value)?;
        tracing::info!(value, "control: dstorage_priority set live");
        return Ok(map([("name", "dstorage_priority".into()), ("was", was.into()), ("now", value.trim().to_ascii_lowercase().into()), ("when", "each worker's next job".into())]));
    }
    if name.eq_ignore_ascii_case("reflection_layers") {
        let was = larp_gpu::reflections::set_layers_live(value)?;
        return Ok(map([("name", "reflection_layers".into()), ("was", format!("{was:03x}").into()), ("now", value.to_owned().into()), ("when", "the next frame".into())]));
    }
    if name.eq_ignore_ascii_case("panel_shown") {
        let size = PANEL.iter().position(|p| p.eq_ignore_ascii_case(value)).ok_or_else(|| format!("panel_shown: {}", PANEL.join(", ")))?;
        larp_gpu::control::set_panel(size as u32);
        return Ok(map([("name", "panel_shown".into()), ("now", PANEL[size].into()), ("when", "at once".into())]));
    }
    let done = settings::port_set(name, value)?;
    Ok(map([
        ("name", done.key.into()),
        ("was", done.was.into()),
        ("now", done.now.into()),
        ("when", done.when.into()),
        ("note", "this run only; settings.ini is as it was".into()),
    ]))
}

/// Opens a picture job and waits for its end.
fn job(ask: larp_gpu::control::Ask) -> Result<Json, String> {
    larp_gpu::control::ask(ask)?;
    let (mut taken, mut since) = (0, Instant::now());
    let done = loop {
        let (now, done) = larp_gpu::control::poll();
        if let Some(done) = done {
            break done;
        }
        if now != taken {
            (taken, since) = (now, Instant::now());
        }
        if since.elapsed() > NO_FRAME {
            let done = larp_gpu::control::give_up().unwrap_or_default();
            let mut why = vec![format!("no frame came for {} s; {taken} taken", NO_FRAME.as_secs())];
            why.extend(done.errors);
            return Err(why.join("; "));
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    if done.frames.is_empty() {
        return Err(if done.errors.is_empty() { "no frame was taken".into() } else { done.errors.join("; ") });
    }
    let files = |files: &[PathBuf]| Json::from(files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>());
    let pixels = |(format, [w, h], bytes): &(&'static str, [u32; 2], Vec<u8>)| {
        let hex = |row: &[u8]| row.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let rows: Vec<String> = bytes.chunks_exact(*w as usize * 4).map(hex).collect();
        map([("format", (*format).into()), ("w", (*w).into()), ("h", (*h).into()), ("rows", rows.into())])
    };
    let frames: Vec<Json> = done
        .frames
        .iter()
        .map(|f| {
            map([
                ("frame", f.frame.into()),
                ("ms", rounded(f.ms).into()),
                ("files", files(&f.files)),
                ("pixels", f.bytes.as_ref().map(pixels).into()),
            ])
        })
        .collect();
    let all: Vec<PathBuf> = done.frames.iter().flat_map(|f| f.files.clone()).collect();
    Ok(map([
        ("picture", done.picture.to_vec().into()),
        ("folder", folder().display().to_string().into()),
        ("files", files(&all)),
        ("frames", frames.into()),
        ("views", done.lines.lines().map(str::to_owned).collect::<Vec<_>>().into()),
        ("errors", done.errors.into()),
    ]))
}

/// The textures the named programs' tables show them, once each was bound three times or `time` ends.
fn log_views(programs: &str, time: Duration) -> Result<Json, String> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let Ok(_one) = ONE.try_lock() else { return Err("another log_views is still running".into()) };
    larp_gpu::control::watch_views(programs)?;
    let until = Instant::now() + time;
    let (lines, binds) = loop {
        let seen = larp_gpu::control::watched_views();
        // (The fourth bind: the third's lines are said after it is counted.)
        if Instant::now() >= until || !seen.1.is_empty() && seen.1.iter().all(|b| b.1 > 3) {
            break seen;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    larp_gpu::control::unwatch_views();
    let programs: Vec<Json> =
        binds.into_iter().map(|(program, binds)| map([("program", program.into()), ("compute_binds", binds.into())])).collect();
    Ok(map([("programs", programs.into()), ("lines", lines.into())]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(line: &str) -> Json {
        answer(line.as_bytes())
    }

    #[test]
    fn the_port_is_a_number_or_the_default() {
        for none in [None, Some(""), Some("  ")] {
            assert_eq!(port_of(none), Ok(DEFAULT));
        }
        assert_eq!(port_of(Some(" 50000 ")), Ok(50000));
        for bad in ["0", "80", "65536", "x", "-1"] {
            assert!(port_of(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_line_is_answered_with_its_number() {
        let r = ask(r#"{"id":"a7","cmd":"hello"}"#);
        assert_eq!(r.get("id"), Some(&Json::Text("a7".into())));
        assert_eq!(r.get("ok"), Some(&Json::Bool(true)));
        assert_eq!(r.get("result").and_then(|r| r.get("protocol")), Some(&Json::Number(1.0)));
        let commands = r.get("result").and_then(|r| r.get("commands")).cloned();
        let Some(Json::List(commands)) = commands else { panic!("{r}") };
        assert!(["teleport", "get_camera", "clock"].iter().all(|c| commands.contains(&Json::from(*c))));
        for bad in [
            "{",
            "{}",
            r#"{"cmd":"write_memory","address":0,"bytes":"00"}"#,
            r#"{"cmd":"capture_frames","count":0}"#,
            r#"{"cmd":"capture_frames","count":1.5}"#,
            r#"{"cmd":"capture_frames","x":1}"#,
            r#"{"cmd":"read_pixels"}"#,
            r#"{"cmd":"read_views"}"#,
            r#"{"cmd":"log_views","programs":"zz"}"#,
            r#"{"cmd":"set_switch","name":"no such switch","value":"on"}"#,
            r#"{"cmd":"keys","keys":["NO SUCH KEY"]}"#,
            r#"{"cmd":"input","steps":"1s jump"}"#,
        ] {
            let r = ask(bad);
            assert_eq!(r.get("ok"), Some(&Json::Bool(false)), "{bad}: {r}");
            assert!(r.get("error").is_some(), "{bad}");
        }
    }

    /// What the bench camera's menu lists can change now, has choices, and is a name `set_switch` knows.
    #[test]
    fn the_menus_switches_are_the_ports() {
        let list = live_switches();
        assert!(list.iter().all(|s| !s.choices.is_empty() && !s.about.is_empty()), "{list:?}");
        assert!(list.iter().any(|s| s.name == "panel_shown"));
        assert!(!list.iter().any(|s| s.name == "bench_cam"), "read at the start only");
        let source = include_str!("control.rs");
        for (name, ..) in MEASURING {
            assert!(list.iter().any(|s| s.name == name));
            assert!(source.contains(&format!("if name.eq_ignore_ascii_case(\"{name}\")")), "{name}");
        }
        assert!(!source.contains(&format!("if name.eq_ignore_ascii_case(\"{}\")", "no_such")), "the control");
    }

    #[test]
    fn the_menu_is_told_what_came_of_a_line() {
        assert_eq!(from_menu(r#"{"cmd":"hello"}"#), Ok("done".into()));
        assert!(from_menu(r#"{"cmd":"set_switch","name":"no such switch","value":"on"}"#).is_err());
        assert!(from_menu("{").unwrap_err().contains("no JSON"));
    }

    /// `LARP_LANE_BALLAST`: its counts as rotate.py reads them (`statd:lane_ballast.acted`); null, and
    /// the switch refused, where the run was not started with it (as here).
    #[test]
    fn the_ballast_is_in_the_figures() {
        let counts = larp_gpu::LaneBallastCounts { frames: 90, acted: 88, alone_ms: 352.004, held_up_ms: 12.345, ..Default::default() };
        let loads = vec![("t:4@first".to_owned(), 3000, Some(3.987), counts), ("s:2@rr".to_owned(), 200, None, Default::default())];
        let j = lane_ballast(larp_gpu::LaneBallast { on: true, asked: "t:4@first;s:2@rr".into(), loads, counts });
        for (key, n) in [("frames", 90.0), ("acted", 88.0), ("alone_ms", 352.0), ("held_up_ms", 12.35), ("skipped", 0.0)] {
            assert_eq!(j.get(key), Some(&Json::Number(n)), "{key}");
        }
        let Some(Json::List(loads)) = j.get("loads") else { panic!("{j}") };
        assert_eq!(loads[0].get("sized_ms"), Some(&Json::Number(3.99)));
        assert_eq!((loads[0].get("acted"), loads[1].get("acted")), (Some(&Json::Number(88.0)), Some(&Json::Number(0.0))));
        assert_eq!(loads[1].get("sized_ms"), None, "not sized is no number");
        if std::env::var_os("LARP_LANE_BALLAST").is_none() {
            let r = ask(r#"{"cmd":"get_stats"}"#);
            assert!(r.get("result").expect("figures").get("lane_ballast").is_none());
            let r = ask(r#"{"cmd":"set_switch","name":"lane_ballast","value":"t:4@first"}"#);
            assert_eq!(r.get("ok"), Some(&Json::Bool(false)), "{r}");
        }
    }

    #[test]
    fn the_figures_are_there_before_the_first_frame() {
        let r = ask(r#"{"cmd":"get_stats"}"#);
        let r = r.get("result").expect("figures");
        assert_eq!(r.get("in_world"), Some(&Json::Bool(false)));
        assert!(r.get("pipelines").is_some() && r.get("seconds_in_world").is_none());
    }

    /// A connection over the port itself: JSON is answered, anything else is not.
    #[test]
    fn a_connection_speaks_json_lines_only() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("a port");
        let at = listener.local_addr().expect("its address");
        assert!(at.ip().is_loopback());
        std::thread::spawn(move || listen(&listener));
        let say = |text: &str| {
            let mut s = TcpStream::connect(at).expect("connects");
            // (A refused line may end the connection before all of it is sent.)
            let _ = s.write_all(text.as_bytes());
            let _ = s.shutdown(std::net::Shutdown::Write);
            let mut all = Vec::new();
            let _ = s.read_to_end(&mut all);
            String::from_utf8(all).expect("text")
        };
        let two = say("{\"id\":1,\"cmd\":\"hello\"}\r\n{\"id\":2,\"cmd\":\"nothing\"}\n");
        let lines: Vec<&str> = two.lines().collect();
        assert_eq!(lines.len(), 2, "{two}");
        assert!(lines[0].starts_with(r#"{"id":1,"ok":true"#) && lines[1].starts_with(r#"{"id":2,"ok":false"#));
        assert_eq!(say("POST / HTTP/1.1\r\n\r\n{\"id\":1,\"cmd\":\"hello\"}\n"), "", "a web page gets nothing");
        let long = say(&format!("{{\"id\":1,\"cmd\":\"{}\"}}\n", "x".repeat(70_000)));
        assert!(!long.contains("\"ok\":true"), "{long}");
    }
}
