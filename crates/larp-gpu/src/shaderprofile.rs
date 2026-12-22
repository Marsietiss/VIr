//! SHADER-PGO, step 1: the profile of the listed console programs' draws, taken on the processor
//! while the game runs. No shader changes and nothing is drawn differently.
//!
//! - `LARP_SHADER_PROFILE=<hashes or top>` (off): the programs to profile, by the leading hex
//!   digits of their hash as logged (4 to 16), separated by commas; `top` is [`TOP`]. Unset, empty
//!   or `0`: nothing is installed, every hook is one look at a `None`.
//! - `LARP_SHADER_PROFILE_OUT=<folder>` (required with it): where the profile goes. Captures hold
//!   game data, so a folder inside a git work tree is refused and the switch stays off.
//! - `LARP_SHADER_PROFILE_RATE=<n>` (64): one draw in `n` of a listed program is observed, and at
//!   most [`FRAME_CAP`] draws a frame over all of them; the rest are only counted.
//! - `LARP_SHADER_PROFILE_DRAWS=<n>` (8, at most 64): whole draws captured a program for replay,
//!   at least `LARP_SHADER_PROFILE_GAP_MS` (5000) apart.
//!
//! An observed draw: the registers its console program starts with are made from the root
//! arguments the title bound ([`start_registers`]), and `larp_shader::profile`'s follower reads
//! from them through [`Mapped`]: the tables' and heaps' entries (the layer's records of the views,
//! as the console's descriptor words) and title memory. What it finds goes into the program's
//! value profile, held against the bound pipeline, the bound targets and the bound tables.
//!
//! - `LARP_PROGRAM_CAPTURE=<hashes>` (off; AUTOREWRITE-1; joined by `,` or `+`): captures alone, for the offline
//!   sameness check (`tools/same`): `LARP_PROGRAM_CAPTURE_DRAWS` (4, at most 16) whole draws a
//!   listed program, [`CAPTURE_GAP_MS`] apart, into `LARP_PROGRAM_CAPTURE_DIR` (required, as the
//!   profile's folder), at most `LARP_PROGRAM_CAPTURE_MB` (256, at most 4096) megabytes of draws in
//!   all: a program's first capture up to all of them, its later ones up to half (so a program drawn
//!   late still gets its first record when early ones took many). No value profile: a listed program's other draws are counted and not followed, and no
//!   values file is written. `LARP_SHADER_PROFILE` set too: it wins, and this one says so.
//! - `LARP_PROGRAM_CAPTURE_CARD=1` (off; AUTOREWRITE-2): with `LARP_PROGRAM_CAPTURE`, the ranges a
//!   capture refuses as card-written (memory the card owns, has taken or holds in pieces; not the
//!   range of an unordered-access view, nor a range the program stores to) are read back from the
//!   card: a copy of the bound host buffer's range into a read-back buffer right after the draw, two
//!   waits around it ([`cardback`]), and the draw's file is written once its submission has run,
//!   the bytes as areas of their own. Off: the capture is the processor's alone, as before.
//!
//! Files in the folder: `<hash>.values.txt` (rewritten every few seconds), `<hash>.draw-<n>.txt`
//! (a captured draw, `larp_shader::profile::Draw`), `profile-run.txt` (counts, the follower's
//! time, what was refused). `larp-shader`'s `profile_report` test turns them into a report.
//!
//! What is refused, and said in the capture: memory the card owns or has taken (its bytes are not
//! in title memory), the range of an unordered-access view (programs write it), memory that does
//! not read, a sampler's words, a range larger than [`RANGE_CAP`]. A refused value stays unknown.
//! Bytes are the title's at the bind: a write between the bind and the submission is not seen.
//! A root view whose size the title did not give (none, or `u32::MAX` and up) or larger than
//! [`RANGE_CAP`] is kept as a window of [`RANGE_CAP`] from its address (less where its buffer ends
//! or the draw's bytes run out), and the capture says that reads past the window are made up.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

mod cardback;
mod drawinputs;
pub(crate) use cardback::Arguments;
pub(crate) use drawinputs::not_drawn;

use larp_shader::native::{RootParam, StageIo};
use larp_shader::profile::{Area, Draw, KEY_SGPR, KEY_USER, Prepared, Profile, Read, Refused, STATE_NAMES, Space, View, ViewKind, key};
use larp_shader::{HwStage, NativeProgram, RootType, UsedResource};

/// `top`: the programs the profile was asked for first (a pixel program and its mesh program,
/// six mesh programs, two more).
pub(crate) const TOP: [&str; 10] = ["d4f7cbbb", "da22b2ad", "fd08d25a", "18bbb989", "0a2ea81c", "867e5203", "adc5c689", "ff2afa5e", "df4b2c77", "a6a6702e"];
/// Draws followed a frame at most, over all programs (a capture that is due is not held back).
pub(crate) const FRAME_CAP: u32 = 32;
/// The console addresses the view heap and the sampler heap are given (a table's address is one
/// user-data dword: below 4 GiB), and the bytes of a heap that are reachable there.
pub(crate) const VIEWS_AT: u32 = 0x4000_0000;
pub(crate) const SAMPLERS_AT: u32 = 0x6000_0000;
const HEAP_SPAN: u64 = 0x2000_0000;
/// The bytes of one view a capture keeps at most, and of all of a draw's.
pub(crate) const RANGE_CAP: u64 = 4 << 20;
pub(crate) const DRAW_CAP: u64 = 8 << 20;
/// `LARP_PROGRAM_CAPTURE_CARD`: bytes of the ranges a program writes that a capture copies, before
/// the draw and again after it (each range within [`RANGE_CAP`]).
pub(crate) const WRITE_CAP: u64 = 8 << 20;
/// `LARP_PROGRAM_CAPTURE_CARD`: bytes of the ranges a program only reads that a capture copies from
/// the card right before the draw (each within [`RANGE_CAP`]): title memory at the bind is stale where
/// an earlier pass of the card wrote it (TRAIN 21 Dec 20:18: the replay must give the game's output).
pub(crate) const READ_CAP: u64 = 16 << 20;
/// What [`Back::what`] says of a range the program only reads (copied before the draw alone).
const READ_ONLY: &str = "read by the program";
/// How often the values files are rewritten.
const WRITE_EVERY_MS: u64 = 5000;
/// `LARP_PROGRAM_CAPTURE`: how far apart a program's captures are.
pub(crate) const CAPTURE_GAP_MS: u64 = 1000;

// ---------------------------------------------------------------------------------------------
// The switch
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Config {
    /// Leading hex digits of the listed hashes.
    pub(crate) prefixes: Vec<String>,
    pub(crate) out: PathBuf,
    pub(crate) rate: u64,
    pub(crate) draws: u32,
    pub(crate) gap_ms: u64,
    /// `LARP_PROGRAM_CAPTURE`: captures alone, no value profile.
    pub(crate) only_captures: bool,
    /// The bytes of captured draws written in all, at most.
    pub(crate) bytes: u64,
    /// `LARP_PROGRAM_CAPTURE_CARD`: card-written ranges read back after the draw.
    pub(crate) card: bool,
}

impl Config {
    pub(crate) fn lists(&self, hash: &str) -> bool {
        self.prefixes.iter().any(|p| hash.starts_with(p.as_str()))
    }
}

/// Why profiles must not be written to `out`, if so.
pub(crate) fn out_refusal(out: &Path) -> Option<String> {
    if !out.is_absolute() {
        return Some(format!("`{}` is not an absolute path", out.display()));
    }
    out.ancestors()
        .find(|a| a.join(".git").exists())
        .map(|a| format!("`{}` is inside the git work tree `{}`: captures hold game data and never go into a repository", out.display(), a.display()))
}

/// The switch from its values; `Ok(None)`: off. Anything not understood is an error and leaves
/// the switch off: half a list is not profiled in its place.
pub(crate) fn config(list: Option<&str>, out: Option<&str>, rate: Option<&str>, draws: Option<&str>, gap_ms: Option<&str>) -> Result<Option<Config>, String> {
    let list = list.map(str::trim).unwrap_or("");
    if list.is_empty() || list == "0" {
        return Ok(None);
    }
    let mut prefixes: Vec<String> = Vec::new();
    for t in list.split([',', ';', ' ']).map(str::trim).filter(|t| !t.is_empty()) {
        let t = t.to_ascii_lowercase();
        if t == "top" {
            prefixes.extend(TOP.iter().map(|h| (*h).to_owned()));
        } else if (4..=16).contains(&t.len()) && t.bytes().all(|b| b.is_ascii_hexdigit()) {
            prefixes.push(t);
        } else {
            return Err(format!("`{t}` is no shader hash (4 to 16 hex digits) and not `top`"));
        }
    }
    prefixes.sort();
    prefixes.dedup();
    let out = out.map(str::trim).filter(|o| !o.is_empty()).ok_or("LARP_SHADER_PROFILE_OUT is not set")?;
    let out = PathBuf::from(out);
    if let Some(why) = out_refusal(&out) {
        return Err(why);
    }
    let number = |name: &str, text: Option<&str>, default: u64, most: u64| match text.map(str::trim).filter(|t| !t.is_empty()) {
        None => Ok(default),
        Some(t) => t.parse::<u64>().ok().filter(|n| (1..=most).contains(n)).ok_or_else(|| format!("{name}=`{t}` is no number from 1 to {most}")),
    };
    Ok(Some(Config {
        prefixes,
        out,
        rate: number("LARP_SHADER_PROFILE_RATE", rate, 64, 1 << 20)?,
        draws: number("LARP_SHADER_PROFILE_DRAWS", draws, 8, 64)? as u32,
        gap_ms: number("LARP_SHADER_PROFILE_GAP_MS", gap_ms, 5000, 3_600_000)?,
        only_captures: false,
        bytes: u64::MAX,
        card: false,
    }))
}

/// `LARP_PROGRAM_CAPTURE` from its values; `Ok(None)`: off. As [`config`], with captures alone:
/// every draw of a listed program is a candidate (rate 1), `draws` (4, at most 16) a program,
/// [`CAPTURE_GAP_MS`] apart, `mb` (256, at most 4096) megabytes of them in all; `card`
/// (`LARP_PROGRAM_CAPTURE_CARD`, unset, empty or `0`: off; `1`: on) reads card-written ranges back.
pub(crate) fn capture_config(list: Option<&str>, dir: Option<&str>, draws: Option<&str>, mb: Option<&str>, card: Option<&str>) -> Result<Option<Config>, String> {
    if list.map(str::trim).is_none_or(|l| l.is_empty() || l == "0") {
        return Ok(None);
    }
    if dir.map(str::trim).is_none_or(str::is_empty) {
        return Err("LARP_PROGRAM_CAPTURE_DIR is not set".to_owned());
    }
    let number = |name: &str, text: Option<&str>, default: u64, most: u64| match text.map(str::trim).filter(|t| !t.is_empty()) {
        None => Ok(default),
        Some(t) => t.parse::<u64>().ok().filter(|n| (1..=most).contains(n)).ok_or_else(|| format!("{name}=`{t}` is no number from 1 to {most}")),
    };
    let draws = number("LARP_PROGRAM_CAPTURE_DRAWS", draws, 4, 16)?;
    let mb = number("LARP_PROGRAM_CAPTURE_MB", mb, 256, 4096)?;
    let card = match card.map(str::trim).unwrap_or("") {
        "" | "0" => false,
        "1" => true,
        t => return Err(format!("LARP_PROGRAM_CAPTURE_CARD=`{t}` is neither 0 nor 1")),
    };
    // (`+` joins hashes as `,` does: the bench passes its switches as one list split at commas)
    let list = list.map(|l| l.replace('+', ","));
    if list.as_deref().is_some_and(|l| l.split([',', ';', ' ']).all(|t| t.trim().is_empty())) {
        return Ok(None);
    }
    let Some(mut cfg) = config(list.as_deref(), dir, Some("1"), Some(&draws.to_string()), Some(&CAPTURE_GAP_MS.to_string()))? else { return Ok(None) };
    cfg.only_captures = true;
    cfg.bytes = mb << 20;
    cfg.card = card;
    Ok(Some(cfg))
}

pub(crate) struct Global {
    pub(crate) cfg: Config,
    programs: Mutex<Vec<Arc<Program>>>,
    frame: AtomicU64,
    /// Draws followed this frame.
    budget: AtomicU32,
    began: Instant,
    last_write_ms: AtomicU64,
    writer: Mutex<std::sync::mpsc::Sender<(PathBuf, String)>>,
    /// Bytes of captured draws sent to the folder.
    written: AtomicU64,
    /// The programs (`<hash>` of `<hash>.draw-<n>.txt`) with a captured draw sent ([`admitted`]).
    drawn: Mutex<std::collections::HashSet<String>>,
}

static GLOBAL: OnceLock<Option<Global>> = OnceLock::new();

fn install() -> Option<Global> {
    let var = |name: &str| std::env::var(name).ok();
    let (list, out) = (var("LARP_SHADER_PROFILE"), var("LARP_SHADER_PROFILE_OUT"));
    let (rate, draws, gap) = (var("LARP_SHADER_PROFILE_RATE"), var("LARP_SHADER_PROFILE_DRAWS"), var("LARP_SHADER_PROFILE_GAP_MS"));
    let capture = var("LARP_PROGRAM_CAPTURE");
    let cfg = match config(list.as_deref(), out.as_deref(), rate.as_deref(), draws.as_deref(), gap.as_deref()) {
        Ok(None) => match capture_config(
            capture.as_deref(),
            var("LARP_PROGRAM_CAPTURE_DIR").as_deref(),
            var("LARP_PROGRAM_CAPTURE_DRAWS").as_deref(),
            var("LARP_PROGRAM_CAPTURE_MB").as_deref(),
            var("LARP_PROGRAM_CAPTURE_CARD").as_deref(),
        ) {
            Ok(None) => return None,
            Ok(Some(cfg)) => cfg,
            Err(why) => {
                tracing::warn!(%why, "LARP_PROGRAM_CAPTURE: off");
                return None;
            }
        },
        Ok(Some(cfg)) => {
            if capture.as_deref().map(str::trim).is_some_and(|c| !c.is_empty() && c != "0") {
                tracing::warn!("LARP_PROGRAM_CAPTURE: off, LARP_SHADER_PROFILE is on and captures as it says");
            }
            cfg
        }
        Err(why) => {
            tracing::warn!(%why, "LARP_SHADER_PROFILE: off");
            return None;
        }
    };
    if let Err(e) = std::fs::create_dir_all(&cfg.out) {
        tracing::warn!(error = %e, out = %cfg.out.display(), "LARP_SHADER_PROFILE: off, its folder cannot be made");
        return None;
    }
    let (send, receive) = std::sync::mpsc::channel::<(PathBuf, String)>();
    let spawned = std::thread::Builder::new().name("shader profile".to_owned()).spawn(move || {
        for (to, text) in receive {
            // (whole or not at all: a reader never meets half a file)
            let part = to.with_extension("part");
            if let Err(e) = std::fs::write(&part, text).and_then(|()| std::fs::rename(&part, &to)) {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(error = %e, file = %to.display(), "shader profile: a file was not written"));
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "LARP_SHADER_PROFILE: off, no thread for its files");
        return None;
    }
    if cfg.card {
        tracing::info!(
            programs = %cfg.prefixes.join(","),
            out = %cfg.out.display(),
            draws = cfg.draws,
            mb = cfg.bytes >> 20,
            "LARP_PROGRAM_CAPTURE: on, with LARP_PROGRAM_CAPTURE_CARD (whole draws of the listed programs for the offline sameness check; card-written ranges read back from the card: a copy and two waits behind each captured draw; no shader and no picture changes)"
        );
    } else if cfg.only_captures {
        tracing::info!(
            programs = %cfg.prefixes.join(","),
            out = %cfg.out.display(),
            draws = cfg.draws,
            mb = cfg.bytes >> 20,
            "LARP_PROGRAM_CAPTURE: on (whole draws of the listed programs for the offline sameness check; processor side only: no shader and no picture changes)"
        );
    } else {
        tracing::info!(
            programs = %cfg.prefixes.join(","),
            out = %cfg.out.display(),
            rate = cfg.rate,
            draws = cfg.draws,
            "LARP_SHADER_PROFILE: on (processor side only: no shader and no picture changes)"
        );
    }
    Some(Global {
        cfg,
        programs: Mutex::new(Vec::new()),
        frame: AtomicU64::new(0),
        budget: AtomicU32::new(0),
        began: Instant::now(),
        last_write_ms: AtomicU64::new(0),
        writer: Mutex::new(send),
        written: AtomicU64::new(0),
        drawn: Mutex::new(std::collections::HashSet::new()),
    })
}

#[inline]
pub(crate) fn global() -> Option<&'static Global> {
    GLOBAL.get_or_init(install).as_ref()
}

/// `LARP_SHADER_PROFILE` lists a program.
#[inline]
pub(crate) fn on() -> bool {
    global().is_some()
}

// ---------------------------------------------------------------------------------------------
// A listed program
// ---------------------------------------------------------------------------------------------

/// A program made ready to follow.
pub(crate) struct Ready {
    pub(crate) stage: HwStage,
    pub(crate) wave64: bool,
    pub(crate) vgprs: u16,
    pub(crate) layout: Vec<RootParam>,
    /// The descriptors the program's record names.
    pub(crate) used: Vec<UsedResource>,
    /// How a group starts, by name (`larp_shader::profile::Draw::shape`).
    pub(crate) shape: Vec<(String, u64)>,
    /// The code as the translation takes it.
    pub(crate) code: Vec<u8>,
    pub(crate) prepared: Prepared,
}

fn stage_name(stage: HwStage) -> &'static str {
    match stage {
        HwStage::Cs => "compute",
        HwStage::Ms => "mesh",
        HwStage::Ps => "pixel",
        HwStage::Vs => "vertex",
        _ => "other",
    }
}

impl Ready {
    pub(crate) fn of_native(native: &NativeProgram) -> Result<Ready, String> {
        let code = native.patched_code();
        let prepared = Prepared::of_code(&code, native.wave64, native.vgprs)?;
        let mut shape: Vec<(String, u64)> = Vec::new();
        let mut put = |name: &str, n: u64| shape.push((name.to_owned(), n));
        match &native.io {
            StageIo::Cs(io) => {
                for (name, n) in ["threads.x", "threads.y", "threads.z"].into_iter().zip(io.threads) {
                    put(name, n.into());
                }
                put("ids", io.thread_id_vgprs().into());
                put("lds", io.lds_bytes().into());
                put("sgprs", io.initialized_sgprs().into());
                for (k, at) in io.system_sgprs().0.into_iter().enumerate() {
                    if let Some(at) = at {
                        put(&format!("group.{k}"), at.into());
                    }
                }
            }
            StageIo::Ms(io) => {
                put("threads.x", io.threads.into());
                put("mesh.stride", io.threads.max(io.max_vertices).max(io.max_primitives).into());
                put("lds", io.lds_bytes.into());
            }
            StageIo::Ps { input_addr, .. } => put("ps.input_addr", (*input_addr).into()),
            _ => {}
        }
        put("user", native.stage.user_sgpr(0).into());
        Ok(Ready { stage: native.stage, wave64: native.wave64, vgprs: native.vgprs, layout: native.layout.clone(), used: native.used.clone(), shape, code, prepared })
    }

    /// Of a shader's container, for the stage the layer names.
    fn of_container(container: &[u8], stage: &str) -> Result<Ready, String> {
        use larp_shader::{Container, FourCC};
        let c = Container::parse(container).map_err(|e| e.to_string())?;
        let part = c.part(FourCC::DXIL).ok_or("a container without a program part")?;
        let programs = larp_shader::native_programs(part.data).map_err(|e| e.to_string())?;
        let want = match stage {
            "compute" => HwStage::Cs,
            "mesh" => HwStage::Ms,
            "pixel" => HwStage::Ps,
            "vertex" => HwStage::Vs,
            other => return Err(format!("a {other} program is not profiled")),
        };
        let native = programs.iter().find(|p| p.stage == want).ok_or("no console program of the stage in the container")?;
        Ready::of_native(native)
    }
}

#[derive(Default)]
struct Inner {
    profile: Profile,
    dirty: bool,
    /// Why values stayed unknown, with how often.
    refused: BTreeMap<String, u64>,
    follows: u64,
    nanos: u64,
    captured: u32,
    /// Of the last observed draw: instructions, and those all of whose results are draw-level.
    insts: u32,
    known: u32,
}

pub(crate) struct Program {
    pub(crate) hash: String,
    pub(crate) stage: &'static str,
    pub(crate) ready: Result<Ready, String>,
    draws: AtomicU64,
    /// Captures taken, and the time (ms since the start) the next may be.
    captures: AtomicU32,
    next_capture_ms: AtomicU64,
    inner: Mutex<Inner>,
}

impl Program {
    pub(crate) fn new(hash: &str, stage: &'static str, ready: Result<Ready, String>) -> Program {
        Program {
            hash: hash.to_owned(),
            stage,
            ready,
            draws: AtomicU64::new(0),
            captures: AtomicU32::new(0),
            next_capture_ms: AtomicU64::new(0),
            inner: Mutex::new(Inner::default()),
        }
    }

    /// Counts a draw of the program and says whether it is observed: `Some(capture)`.
    pub(crate) fn turn(&self, cfg: &Config, now_ms: u64, budget: &AtomicU32) -> Option<(u64, bool)> {
        let n = self.draws.fetch_add(1, Relaxed);
        let due = self.next_capture_ms.load(Relaxed);
        if self.captures.load(Relaxed) < cfg.draws
            && now_ms >= due
            && self.next_capture_ms.compare_exchange(due, now_ms + cfg.gap_ms.max(1), Relaxed, Relaxed).is_ok()
        {
            // (one thread takes a due capture; the count may pass the bound by none)
            if self.captures.fetch_add(1, Relaxed) < cfg.draws {
                budget.fetch_add(1, Relaxed);
                return Some((n, true));
            }
            self.captures.fetch_sub(1, Relaxed);
        }
        if cfg.only_captures || n % cfg.rate != 0 {
            return None;
        }
        (budget.fetch_add(1, Relaxed) < FRAME_CAP).then_some((n, false))
    }

    fn inner(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The program's values file.
    pub(crate) fn values(&self, rate: u64) -> String {
        let mut inner = self.inner();
        inner.profile.draws = self.draws.load(Relaxed);
        inner.dirty = false;
        inner.profile.text(&self.hash, self.stage, rate)
    }
}

impl Global {
    fn now_ms(&self) -> u64 {
        self.began.elapsed().as_millis() as u64
    }

    /// The listed program of `hash`, made ready at its first draw.
    pub(crate) fn program(&self, hash: &str, stage: &'static str, container: impl FnOnce() -> Arc<[u8]>) -> Option<Arc<Program>> {
        if !self.cfg.lists(hash) {
            return None;
        }
        let mut programs = self.programs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = programs.iter().find(|p| p.hash == hash && p.stage == stage) {
            return Some(p.clone());
        }
        let ready = Ready::of_container(&container(), stage);
        match &ready {
            Ok(r) => tracing::info!(hash, stage, bytes = r.code.len(), "shader profile: a listed program is ready"),
            Err(why) => tracing::warn!(hash, stage, %why, "shader profile: a listed program is not followed"),
        }
        let p = Arc::new(Program::new(hash, stage, ready));
        programs.push(p.clone());
        Some(p)
    }

    fn write(&self, name: String, text: String) {
        let program = name.split_once(".draw-").map(|(h, _)| h.to_owned());
        let drawn = |p: &str| self.drawn.lock().unwrap_or_else(|e| e.into_inner()).contains(p);
        // (RECOMP-1, drawinputs.rs: the draw taken after one cut for want of room counts as the first)
        let first = program.as_deref().is_some_and(|p| drawinputs::owed(p, true) || !drawn(p));
        if !admitted(&self.written, self.cfg.bytes, &name, text.len(), first) {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(mb = self.cfg.bytes >> 20, "shader profile: the captures reached their bound (a program's later captures half of it); further draws are not written"));
            return;
        }
        if let Some(p) = program.filter(|_| first) {
            self.drawn.lock().unwrap_or_else(|e| e.into_inner()).insert(p);
        }
        let _ = self.writer.lock().unwrap_or_else(|e| e.into_inner()).send((self.cfg.out.join(name), text));
    }
}

/// Whether a file of `len` bytes named `name` goes to the folder: a captured draw while those
/// written stay within `bound` bytes (counted in `written`), half of it where the draw is not the
/// program's `first` captured one; every other file.
fn admitted(written: &AtomicU64, bound: u64, name: &str, len: usize, first: bool) -> bool {
    if !name.contains(".draw-") {
        return true;
    }
    let len = len as u64;
    let bound = if first { bound } else { bound / 2 };
    written.fetch_update(Relaxed, Relaxed, |w| w.checked_add(len).filter(|&n| n <= bound)).is_ok()
}

impl Global {
    /// Whether the values files are written (not with captures alone).
    fn values_written(&self) -> bool {
        !self.cfg.only_captures
    }
}

// ---------------------------------------------------------------------------------------------
// The registers a draw starts with
// ---------------------------------------------------------------------------------------------

/// A root argument as the title bound it.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Arg<'a> {
    None,
    Words(&'a [u32]),
    /// A table's first descriptor: a handle in a heap.
    Table(u64),
    /// A root view's address.
    View(u64),
}

/// The bound heaps: the handle of the first descriptor and the bytes, views then samplers.
pub(crate) type Heaps = [(u64, u64); 2];

/// The console address a handle in a bound heap is given.
pub(crate) fn console_address(heaps: &Heaps, handle: u64) -> Option<u32> {
    [VIEWS_AT, SAMPLERS_AT].into_iter().zip(heaps).find_map(|(base, &(start, bytes))| {
        let at = handle.checked_sub(start)?;
        (start != 0 && at < bytes.min(HEAP_SPAN)).then(|| base + at as u32)
    })
}

/// The scalar registers the console program starts with, from its root layout: register, value,
/// what fills it. A root argument the title did not bind fills nothing: its registers stay
/// unknown, they are not zero.
pub(crate) fn start_registers<'a>(stage: HwStage, layout: &[RootParam], heaps: &Heaps, arg: impl Fn(u8) -> Arg<'a>) -> Vec<(u8, u32, &'static str)> {
    let mut out = Vec::new();
    for p in layout {
        let Some(at) = stage.user_sgpr(0).checked_add(p.user_data) else { continue };
        match (p.root, arg(p.slot)) {
            (RootType::Constants, Arg::Words(words)) => {
                for (d, &w) in words.iter().enumerate().take(p.sgprs as usize) {
                    if let Some(reg) = at.checked_add(d as u8) {
                        out.push((reg, w, "root constant"));
                    }
                }
            }
            (RootType::Table, Arg::Table(handle)) => {
                if let Some(a) = console_address(heaps, handle) {
                    out.push((at, a, "table"));
                }
            }
            (RootType::Descriptor, Arg::View(address)) => {
                out.push((at, address as u32, "root view, low"));
                if let Some(high) = at.checked_add(1) {
                    out.push((high, (address >> 32) as u32, "root view, high"));
                }
            }
            (RootType::ResourceHeap, _) if heaps[0].0 != 0 => out.push((at, VIEWS_AT, "view heap")),
            (RootType::SamplerHeap, _) if heaps[1].0 != 0 => out.push((at, SAMPLERS_AT, "sampler heap")),
            _ => {}
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// The memory a draw is given
// ---------------------------------------------------------------------------------------------

/// What the layer knows of a heap's entries and of title memory.
pub(crate) trait Title {
    /// What the record at a view heap's handle names, and whether programs write through it.
    fn view(&self, handle: u64) -> (ViewKind, bool);
    /// Why `len` bytes of title memory at `at` must not be read as the draw's, if so.
    fn refusal(&self, at: u64, len: u64) -> Option<&'static str>;
    fn read(&self, at: u64, to: &mut [u8]) -> bool;
    /// The title said the range will not be written (`crate::finals`).
    fn is_final(&self, at: u64, len: u64) -> bool;
    /// Bytes of the buffer holding `at` from `at` on, where the layer knows the buffer (a root
    /// view's window ends there).
    fn extent(&self, at: u64) -> Option<u64>;
    /// The title memory a buffer view's host slot is made on (the whole buffer it is of, as the layer
    /// finds the view's host copy by it): a captured range's copy is taken from that same host copy.
    fn view_extent(&self, _handle: u64) -> Option<(u64, u64)> {
        None
    }
}

/// [`Mapped::why_not`]'s reason for the range of an unordered-access view: the program writes it,
/// so it is not read back after the draw.
const UNORDERED_WHY: &str = "card-written: the range of an unordered-access view";
const NOT_READABLE: &str = "not readable";

/// A range refused as card-written, to read back from the card after the draw
/// (`LARP_PROGRAM_CAPTURE_CARD`, [`cardback`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Back {
    pub(crate) at: u64,
    pub(crate) len: u64,
    pub(crate) what: String,
    /// The view's buffer as the layer finds its host copy ([`Title::view_extent`]); `None`: the copy
    /// holding `at`.
    pub(crate) extent: Option<(u64, u64)>,
}

/// An image a captured draw names (`LARP_PROGRAM_CAPTURE_CARD`): its texels are read back from the
/// card before a dispatch, and, where the program writes it, after it too ([`cardback`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Image {
    /// The view's console address (its `view` record's).
    pub(crate) at: u64,
    /// The heap entry's host handle.
    pub(crate) handle: u64,
    pub(crate) written: bool,
    /// The level to copy, from the view's first one on (a dispatch's read image: every level its view has).
    pub(crate) more: u32,
}

/// `images` of a dispatch with every further level of those it reads (`views`: the capture's records),
/// after the first levels of all.
fn with_levels(images: &mut Vec<Image>, views: &[View]) {
    let levels = |at: u64| views.iter().find(|v| v.at == at).map_or(1, |v| if let ViewKind::Texture { mips, .. } = v.kind { mips.clamp(1, 16) } else { 1 });
    let more: Vec<Image> = images.iter().filter(|i| !i.written && i.more == 0).flat_map(|i| (1..levels(i.at)).map(move |more| Image { more, ..i.clone() })).collect();
    images.extend(more);
}

/// `larp_shader::profile::Space` over the bound heaps and title memory.
pub(crate) struct Mapped<'a, T: Title> {
    title: &'a T,
    heaps: Heaps,
    /// A capture: what is read is kept.
    keep: bool,
    views: Vec<View>,
    /// Dwords read, by address.
    dwords: BTreeMap<u64, u32>,
    ranges: Vec<Area>,
    refused: Vec<Refused>,
    /// Ranges of the unordered-access views met.
    written: Vec<(u64, u64)>,
    kept: u64,
    last: Option<(u64, ViewKind)>,
    /// `LARP_PROGRAM_CAPTURE_CARD`: card-written ranges are asked back ([`Back`]).
    card: bool,
    backs: Vec<Back>,
    /// Ranges the program stores to: never read back after the draw as its input (with the switch
    /// they are copied before and after it, [`Mapped::take_writes`]).
    stores: Vec<(u64, u64)>,
    /// With the switch: the images met ([`Image`]).
    images: Vec<Image>,
    /// With the switch: the ranges of the views it reads, copied from the card before the draw.
    reads: Vec<(u64, u64)>,
    /// With the switch: the buffers of the heap's buffer views met ([`Title::view_extent`]).
    extents: Vec<(u64, u64)>,
}

impl<'a, T: Title> Mapped<'a, T> {
    pub(crate) fn new(title: &'a T, heaps: Heaps, keep: bool) -> Self {
        Mapped {
            title,
            heaps,
            keep,
            views: Vec::new(),
            dwords: BTreeMap::new(),
            ranges: Vec::new(),
            refused: Vec::new(),
            written: Vec::new(),
            kept: 0,
            last: None,
            card: false,
            backs: Vec::new(),
            stores: Vec::new(),
            images: Vec::new(),
            reads: Vec::new(),
            extents: Vec::new(),
        }
    }

    /// With `LARP_PROGRAM_CAPTURE_CARD`: a capture's card-written ranges are asked back.
    pub(crate) fn with_card(mut self, on: bool) -> Self {
        self.card = on && self.keep;
        self
    }

    fn note(&mut self, at: u64, kind: &ViewKind, what: &str) {
        if self.keep && !self.views.iter().any(|v| v.at == at) {
            self.views.push(View { at, kind: kind.clone(), what: what.to_owned() });
        }
    }

    fn why_not(&self, at: u64, len: u64) -> Option<&'static str> {
        if self.written.iter().any(|&(a, l)| at < a.saturating_add(l) && a < at.saturating_add(len)) {
            return Some(UNORDERED_WHY);
        }
        self.title.refusal(at, len)
    }

    /// A range refused as card-written is asked back from the card, with the switch, where the
    /// program does not write it and the draw's bytes have room; covered ranges are asked once.
    fn ask_back(&mut self, at: u64, len: u64, why: &str, what: &str) {
        let end = at.saturating_add(len);
        let meets = |&(a, l): &(u64, u64)| at < a.saturating_add(l) && a < end;
        if !self.card || len == 0 || !why.starts_with("card-written") || why == UNORDERED_WHY || self.stores.iter().any(meets) {
            return;
        }
        if self.backs.iter().any(|b| b.at <= at && end <= b.at + b.len) || len > RANGE_CAP || self.kept + len > DRAW_CAP {
            return;
        }
        self.kept += len;
        self.backs.push(Back { at, len, what: what.to_owned(), extent: None });
    }

    /// Keeps `len` bytes at `at`, or says why not (a card-written range is asked back, and still
    /// refused: the bind did not read it).
    fn keep_one(&mut self, at: u64, len: u64, what: &str) -> Result<(), String> {
        if self.ranges.iter().any(|a| a.at == at && a.bytes.len() as u64 == len) {
            return Ok(());
        }
        if len > RANGE_CAP || self.kept + len > DRAW_CAP {
            return Err(format!("{len} bytes: more than a capture keeps ({RANGE_CAP} a view, {DRAW_CAP} a draw)"));
        }
        if let Some(why) = self.why_not(at, len) {
            self.ask_back(at, len, why, what);
            return Err(why.to_owned());
        }
        let mut bytes = vec![0u8; len as usize];
        if !self.title.read(at, &mut bytes) {
            return Err(NOT_READABLE.to_owned());
        }
        self.kept += len;
        let said = if self.title.is_final(at, len) { "said final by the title" } else { "title memory at the bind, not said final" };
        self.ranges.push(Area { at, bytes, what: format!("{what}; {said}") });
        Ok(())
    }

    /// Keeps the whole of a view the lanes read in.
    pub(crate) fn keep_range(&mut self, at: u64, len: u64, what: &str) {
        if !self.keep || len == 0 {
            return;
        }
        if self.card {
            self.reads.push((at, len));
        }
        if let Err(why) = self.keep_one(at, len, what) {
            self.refused.push(Refused { at, len, why });
        }
    }

    /// Keeps root view `slot` at `at`, `given` the size the title gave it (`None`, 0, or
    /// `u32::MAX` and up: unknown). Unknown or larger than [`RANGE_CAP`]: a window of
    /// [`RANGE_CAP`] from its address, less where its buffer ends or the draw's bytes run out,
    /// halved to a page while title memory does not read to its end; the note it returns says
    /// that reads past the window are made up.
    pub(crate) fn keep_root(&mut self, at: u64, given: Option<u64>, slot: u8) -> Option<String> {
        if !self.keep {
            return None;
        }
        let size = given.filter(|&n| n != 0 && n < u64::from(u32::MAX));
        if let Some(n) = size
            && n <= RANGE_CAP
        {
            self.keep_range(at, n, "a root view");
            return None;
        }
        let said = match size {
            Some(n) => format!("{n:#x} bytes given, more than a capture keeps"),
            None => match given {
                Some(n) if n != 0 => format!("size unknown (the title gave {n:#x})"),
                _ => "size unknown (the title gave none)".to_owned(),
            },
        };
        let mut len = RANGE_CAP.min(DRAW_CAP.saturating_sub(self.kept));
        if let Some(e) = self.title.extent(at) {
            len = len.min(e);
        }
        if len < 4 {
            self.refused.push(Refused { at, len: size.unwrap_or(0), why: format!("root view {slot}: {said}; no room for a window") });
            return None;
        }
        let what = format!("a root view, a window ({said})");
        loop {
            match self.keep_one(at, len, &what) {
                Err(why) if why == NOT_READABLE && len > 4096 => len = (len / 2).max(4096) & !4095,
                Err(why) => {
                    let note = format!("root view {slot} at {at:x}: {said}; a window of {len:#x} bytes from its address, refused at the bind ({why}); reads past the window are made up");
                    self.refused.push(Refused { at, len, why });
                    return Some(note);
                }
                Ok(()) => return Some(format!("root view {slot} at {at:x}: {said}; a window of {len:#x} bytes from its address is kept, reads past it are made up")),
            }
        }
    }

    /// The follower's refusals of card-written memory (a chain's reads outside the views kept)
    /// are asked back too, with the switch.
    pub(crate) fn ask_back_refused(&mut self, refused: &[Refused]) {
        for r in refused {
            self.ask_back(r.at, r.len, &r.why, "read by the chain");
        }
    }

    /// The ranges to read back after the draw.
    pub(crate) fn take_backs(&mut self) -> Vec<Back> {
        std::mem::take(&mut self.backs)
    }

    /// With the switch: the ranges the program can write (the unordered-access buffer views met,
    /// the ranges it stores to), joined where they meet, each within [`RANGE_CAP`] and all within
    /// [`WRITE_CAP`], to copy right before the draw (its input, which a replay takes) and right
    /// after it (the translation's output in the game); and what did not fit, said.
    pub(crate) fn take_writes(&mut self) -> (Vec<Back>, Vec<String>) {
        if !self.card {
            return (Vec::new(), Vec::new());
        }
        let mut all: Vec<(u64, u64, &str)> = self
            .written
            .iter()
            .map(|&(a, l)| (a, l, "an unordered-access view"))
            .chain(self.stores.iter().map(|&(a, l)| (a, l, "stored to by the program")))
            .chain(self.reads.iter().map(|&(a, l)| (a, l, READ_ONLY)))
            .filter(|r| r.1 > 0)
            .collect();
        all.sort_by_key(|r| r.0);
        // (ranges that touch are one; written where any part is)
        let mut joined: Vec<(u64, u64, &str)> = Vec::new();
        for (at, len, what) in all {
            let end = at.saturating_add(len);
            match joined.last_mut() {
                Some(j) if at <= j.0.saturating_add(j.1) => {
                    j.1 = j.1.max(end - j.0);
                    if j.2 == READ_ONLY {
                        j.2 = what;
                    }
                }
                _ => joined.push((at, len, what)),
            }
        }
        let (mut out, mut notes, mut kept, mut read) = (Vec::new(), Vec::new(), 0u64, 0u64);
        let (mut big, mut big_written) = (0u64, 0u64);
        for (at, len, what) in joined {
            let only_read = what == READ_ONLY;
            // (RECOMP-1, drawinputs.rs: a read range past RANGE_CAP is copied whole, kept once a run)
            let whole = self.extents.iter().find(|(s, n)| at >= *s && at + len <= s + n).copied();
            if only_read && let Some(b) = drawinputs::big(at, len, &mut big, whole) {
                out.push(b);
                continue;
            }
            if !only_read && let Some(b) = drawinputs::big_write(at, len, what, &mut big_written, whole) {
                out.push(b);
                continue;
            }
            let take = if only_read { len.min(RANGE_CAP).min(READ_CAP - read) } else { len.min(RANGE_CAP).min(WRITE_CAP - kept) };
            if take < len {
                notes.push(if only_read {
                    format!("read range {at:x}: {len:#x} bytes, {take:#x} copied from the card before the draw ({RANGE_CAP} a range, {READ_CAP} a draw): past them its bytes are the title's at the bind")
                } else {
                    format!("written range {at:x}: {len:#x} bytes, {take:#x} copied before and after the draw ({RANGE_CAP} a range, {WRITE_CAP} a draw): past them its input is made up")
                });
            }
            if take == 0 {
                continue;
            }
            if only_read {
                read += take;
            } else {
                kept += take;
            }
            let extent = self.extents.iter().find(|(b, w)| at >= *b && at + take <= b + w).copied();
            out.push(Back { at, len: take, what: what.to_owned(), extent });
        }
        (out, notes)
    }

    /// With the switch: the images met.
    pub(crate) fn take_images(&mut self) -> Vec<Image> {
        std::mem::take(&mut self.images)
    }

    /// Keeps the view the entry at console address `at` names, and its bytes where it is a
    /// buffer the program does not write: what the program's record names is kept whether or not
    /// the follower came by it (a lane may pick it).
    pub(crate) fn keep_view(&mut self, at: u64, what: &str) {
        if !self.keep {
            return;
        }
        let _ = self.word(at);
        let entry = if at >= u64::from(SAMPLERS_AT) { at & !15 } else { at & !31 };
        let range = self.views.iter().find(|v| v.at == entry).and_then(|v| match v.kind {
            ViewKind::Buffer { address, len, .. } | ViewKind::Constants { address, len } => Some((address, len)),
            _ => None,
        });
        if let Some((address, len)) = range {
            self.keep_range(address, len, what);
        }
    }

    /// What the capture keeps: the views, the bytes (the dwords read, joined where they touch,
    /// then the whole ranges), and what it refused beyond the follower's own refusals.
    pub(crate) fn finish(self) -> (Vec<View>, Vec<Area>, Vec<Refused>) {
        let mut areas: Vec<Area> = Vec::new();
        for (&at, &w) in &self.dwords {
            if self.ranges.iter().any(|r| at >= r.at && at + 4 <= r.at + r.bytes.len() as u64) {
                continue;
            }
            match areas.last_mut() {
                Some(a) if a.at + a.bytes.len() as u64 == at => a.bytes.extend(w.to_le_bytes()),
                _ => {
                    let said = if self.title.is_final(at, 4) { "said final by the title" } else { "title memory at the bind, not said final" };
                    areas.push(Area { at, bytes: w.to_le_bytes().to_vec(), what: format!("read by the chain; {said}") });
                }
            }
        }
        areas.extend(self.ranges);
        (self.views, areas, self.refused)
    }
}

impl<T: Title> Space for Mapped<'_, T> {
    fn word(&mut self, at: u64) -> Result<u32, String> {
        if at >> 32 == 0 {
            let low = at as u32;
            for (i, base) in [VIEWS_AT, SAMPLERS_AT].into_iter().enumerate() {
                let (start, bytes) = self.heaps[i];
                let Some(off) = low.checked_sub(base).map(u64::from) else { continue };
                if start == 0 || off >= bytes.min(HEAP_SPAN) {
                    continue;
                }
                if i == 1 {
                    let slot = off / 16;
                    self.note(u64::from(base) + slot * 16, &ViewKind::Sampler, "sampler heap entry");
                    return Err("a sampler: its words are not captured".to_owned());
                }
                let slot = off / 32;
                let handle = start + slot * 32;
                let kind = match &self.last {
                    Some((h, kind)) if *h == handle => kind.clone(),
                    _ => {
                        let (kind, unordered) = self.title.view(handle);
                        if unordered && let ViewKind::Buffer { address, len, .. } = kind {
                            self.written.push((address, len));
                        }
                        if self.card
                            && matches!(kind, ViewKind::Buffer { .. })
                            && let Some(e) = self.title.view_extent(handle)
                            && !self.extents.contains(&e)
                        {
                            self.extents.push(e);
                        }
                        if self.card && matches!(kind, ViewKind::Texture { .. }) && !self.images.iter().any(|i| i.handle == handle) {
                            self.images.push(Image { at: u64::from(base) + slot * 32, handle, written: unordered, more: 0 });
                        }
                        self.last = Some((handle, kind.clone()));
                        kind
                    }
                };
                self.note(u64::from(base) + slot * 32, &kind, "view heap entry");
                let k = (off % 32 / 4) as usize;
                return match kind {
                    ViewKind::Unknown => Err("a heap entry the layer has no record of".to_owned()),
                    ViewKind::Sampler => Err("a sampler: its words are not captured".to_owned()),
                    // (a texture has no console address here: its first word is its identity, so
                    // the profile tells one texture from another)
                    ViewKind::Texture { id, .. } if k == 0 => Ok(id as u32),
                    kind => Ok(kind.words()[k]),
                };
            }
        }
        if let Some(&w) = self.dwords.get(&at) {
            return Ok(w);
        }
        if let Some(why) = self.why_not(at, 4) {
            return Err(why.to_owned());
        }
        let mut b = [0u8; 4];
        if !self.title.read(at, &mut b) {
            return Err(NOT_READABLE.to_owned());
        }
        let w = u32::from_le_bytes(b);
        if self.keep {
            self.dwords.insert(at, w);
        }
        Ok(w)
    }
}

/// The layer itself.
pub(crate) struct Live;

/// A buffer view's record stride from its description's words (0: raw or typed).
fn stride_of(v: &crate::descriptor::View) -> u32 {
    use crate::descriptor::View as V;
    match v {
        V::Shader(_, Some(d)) => d[7],
        V::Unordered(_, _, Some(d)) => d[5],
        V::Placed(false, _, d) => d[7],
        V::Placed(true, _, d) => d[5],
        _ => 0,
    }
}

/// The capture's name for a texture view: identity, format, size, levels, dimension.
fn texture_of(v: &crate::descriptor::View) -> ViewKind {
    use crate::descriptor::View as V;
    // (the resource's dimension: 2 one, 3 two, 4 three dimensions)
    let (id, view, shape) = match v {
        V::Shader(r, d) | V::Unordered(r, _, d) => (*r as u64, d.map(|d| (d[0], d[1])), crate::resource::texture_shape(*r as crate::object::This)),
        V::Placed(_, r, d) => {
            let shape = (r[0], [r[4], r[6], r[7] & 0xffff], r[7] >> 16, r[8]);
            (u64::from(d[10]) | u64::from(d[11]) << 32, Some((d[0], d[1])), Some(shape))
        }
        _ => return ViewKind::Unknown,
    };
    let Some((dimension, size, mips, format)) = shape else { return ViewKind::Unknown };
    // 0 one dimension, 1 two, 2 three, 3 a cube, 5 layers of two (`ViewKind::words`).
    let dim = match view.map(|v| v.1) {
        Some(2 | 3) => 0,
        Some(4 | 6) => 1,
        Some(5 | 7) => 5,
        Some(8) => 2,
        Some(9 | 10) => 3,
        _ => match dimension {
            2 => 0,
            4 => 2,
            _ => 1,
        },
    };
    let format = view.map(|v| v.0).filter(|f| *f != 0).unwrap_or(format);
    ViewKind::Texture { id, format, size, mips, dim }
}

impl Title for Live {
    fn view(&self, handle: u64) -> (ViewKind, bool) {
        use crate::descriptor::View as V;
        let Some(v) = crate::descriptor::view(handle) else { return (ViewKind::Unknown, false) };
        match &v {
            V::Constant(address, len) => (ViewKind::Constants { address: *address, len: u64::from(*len) }, false),
            V::Sampler(_) | V::ConsoleSampler(_) => (ViewKind::Sampler, false),
            _ => {
                let unordered = matches!(v, V::Unordered(..) | V::Placed(true, ..));
                match crate::descriptor::host::buffer_range(&v) {
                    Some((address, len)) => (ViewKind::Buffer { address, len, stride: stride_of(&v), format: crate::descriptor::host::typed_format(&v) }, unordered),
                    None => (texture_of(&v), unordered),
                }
            }
        }
    }
    fn refusal(&self, at: u64, len: u64) -> Option<&'static str> {
        let (a, l) = (at as usize, len as usize);
        if crate::regions::touches_owned(a, l) {
            Some("card-written: memory the card owns, its bytes are not in title memory")
        } else if crate::regions::touches_taken(a, l) {
            Some("card-written: in a buffer the card has taken")
        } else if crate::pieces::holds(at, len) {
            Some("card-written: held by the card in pieces")
        } else {
            None
        }
    }
    fn read(&self, at: u64, to: &mut [u8]) -> bool {
        crate::host::read_title(at as *const u8, to)
    }
    fn is_final(&self, at: u64, len: u64) -> bool {
        crate::finals::touches(at as usize, at.saturating_add(len) as usize)
    }
    fn extent(&self, at: u64) -> Option<u64> {
        if crate::pieces::holds(at, 1) {
            return crate::pieces::answer(at).map(|copy| copy.left(at));
        }
        crate::shadow::extent(at).map(|(start, len)| (start + len).saturating_sub(at))
    }
    fn view_extent(&self, handle: u64) -> Option<(u64, u64)> {
        crate::descriptor::view(handle).and_then(|v| crate::descriptor::host::buffer_extent(&v))
    }
}

// ---------------------------------------------------------------------------------------------
// An observed draw
// ---------------------------------------------------------------------------------------------

/// A draw observed at its bind, until its size is known (or the thread's next bind).
struct Pending {
    program: Arc<Program>,
    state: [u64; 3],
    pairs: Vec<(u64, u64)>,
    refused: Vec<String>,
    insts: (u32, u32),
    nanos: u64,
    draw: Option<Draw>,
    /// Card-written ranges to read back after the draw (`LARP_PROGRAM_CAPTURE_CARD`).
    backs: Vec<Back>,
    /// Ranges the program writes, copied before and after the draw (`LARP_PROGRAM_CAPTURE_CARD`).
    writes: Vec<Back>,
    images: Vec<Image>,
}

/// A captured draw whose file waits for its read-back: settled (it has its size), and taken by
/// [`after`] once the draw is recorded.
struct Awaiting {
    name: String,
    draw: Draw,
    backs: Vec<Back>,
    writes: Vec<Back>,
    images: Vec<Image>,
    /// The copies made right before the draw ([`before`]), which those after it join.
    open: Option<cardback::Open>,
}

thread_local! {
    static PENDING: RefCell<Vec<Pending>> = const { RefCell::new(Vec::new()) };
    static AWAITING: RefCell<Vec<Awaiting>> = const { RefCell::new(Vec::new()) };
    /// The groups of the dispatch [`weigh`] settles next ([`groups`]).
    static GROUPS: Cell<Option<[u32; 3]>> = const { Cell::new(None) };
}

/// A dispatch's groups as the title asked them, for the captured draws the next [`weigh`] settles
/// (`groups x y z` in their files: a replay can run the dispatch's own groups).
pub(crate) fn groups(dims: [u32; 3]) {
    GROUPS.set(Some(dims));
}

/// Follows one draw of a listed program and leaves it pending. `start`: [`start_registers`];
/// `user`: the host program's user data as sent (index, value, kind); `state`: the bound
/// pipeline, targets and tables.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn observe<T: Title>(
    program: &Arc<Program>,
    ready: &Ready,
    title: &T,
    heaps: Heaps,
    start: &[(u8, u32, &'static str)],
    user: &[(u32, u32, String)],
    state: [u64; 3],
    at: (u64, u64),
    capture: bool,
) {
    observe_with(program, ready, title, heaps, start, user, state, at, capture, &[], false);
}

/// [`observe`], with the sizes the title gave its root views (root parameter, bytes; 0 or
/// `u32::MAX` and up: unknown, [`Mapped::keep_root`]): a capture keeps their bytes. `card`
/// (`LARP_PROGRAM_CAPTURE_CARD`): a capture's card-written ranges are read back after the draw.
#[allow(clippy::too_many_arguments)]
pub(crate) fn observe_with<T: Title>(
    program: &Arc<Program>,
    ready: &Ready,
    title: &T,
    heaps: Heaps,
    start: &[(u8, u32, &'static str)],
    user: &[(u32, u32, String)],
    state: [u64; 3],
    at: (u64, u64),
    capture: bool,
    views: &[(u8, u64)],
    card: bool,
) {
    let began = Instant::now();
    let mut space = Mapped::new(title, heaps, capture).with_card(card);
    let registers: Vec<(u8, u32)> = start.iter().map(|s| (s.0, s.1)).collect();
    let followed = ready.prepared.follow(&registers, &mut space);
    let mut pairs: Vec<(u64, u64)> = Vec::with_capacity(start.len() + user.len() + followed.values.len() + followed.reads.len() + followed.branches.len());
    pairs.extend(start.iter().map(|s| (key(KEY_SGPR, s.0.into(), 0), u64::from(s.1))));
    pairs.extend(user.iter().map(|u| (key(KEY_USER, u.0 as usize, 0), u64::from(u.1))));
    followed.pairs(&mut pairs);
    let refused: Vec<String> = followed.refused.iter().map(|r| r.why.clone()).collect();
    let mut backs = Vec::new();
    let (mut writes, mut images) = (Vec::new(), Vec::new());
    let mut taken = drawinputs::Taken::Whole;
    let mut draw = capture.then(|| {
        space.stores = followed.reads.iter().filter(|r| r.store).map(|r| (r.at, r.len)).collect();
        let mut windows: Vec<String> = Vec::new();
        for r in followed.reads.iter().filter(|r| r.lane) {
            if r.store {
                space.refused.push(Refused { at: r.at, len: r.len, why: "written by the program: not read-only".to_owned() });
            } else {
                space.keep_range(r.at, r.len, "a view the lanes read in");
            }
        }
        // What the program's record names in its tables, and its root views.
        for u in &ready.used {
            let first = ready.stage.user_sgpr(0);
            let register = |root: RootType| {
                let p = ready.layout.iter().find(|p| p.root == root && p.slot == u.slot)?;
                let reg = first.checked_add(p.user_data)?;
                start.iter().find(|s| s.0 == reg).map(|s| (reg, s.1))
            };
            match u.root {
                RootType::Table => {
                    if let Some((_, table)) = register(RootType::Table) {
                        space.keep_view(u64::from(table) + u64::from(u.table_offset_dwords) * 4, "a view the program's record names");
                    }
                }
                RootType::Descriptor => {
                    let high = |reg: u8| start.iter().find(|s| Some(s.0) == reg.checked_add(1)).map(|s| s.1);
                    if let Some((reg, low)) = register(RootType::Descriptor)
                        && let Some(high) = high(reg)
                    {
                        let given = views.iter().find(|v| v.0 == u.slot).map(|v| v.1);
                        windows.extend(space.keep_root(u64::from(low) | u64::from(high) << 32, given, u.slot));
                    }
                }
                _ => {}
            }
        }
        space.ask_back_refused(&followed.refused);
        backs = space.take_backs();
        let (w, mut cut) = space.take_writes();
        writes = w;
        taken = drawinputs::cut(&program.hash, &mut cut);
        images = space.take_images();
        let card = space.card;
        let (views, areas, more) = space.finish();
        let mut notes = vec![
            "bytes are the title's at the bind: a write between the bind and the submission is not seen".to_owned(),
            if card {
                "texels: the images the draw names are read back from the card before it (a dispatch's it writes after it too; a graphics draw's it writes not), within bounds (texels records); the others are their identity, format, size and levels".to_owned()
            } else {
                "texels are not captured: a texture is its identity, format, size and levels".to_owned()
            },
            "per-lane inputs (thread ids, a group's number, a pixel's weights and attributes) are not draw state: the replay makes them up".to_owned(),
        ];
        notes.extend(cut);
        if !followed.unbounded.is_empty() {
            notes.push(format!("{} memory instruction(s) by raw address: their bytes are not bounded by a view and are not captured", followed.unbounded.len()));
        }
        notes.extend(windows);
        Draw {
            hash: program.hash.clone(),
            stage: stage_name(ready.stage).to_owned(),
            wave64: ready.wave64,
            vgprs: ready.vgprs,
            frame: at.0,
            serial: at.1,
            state: STATE_NAMES.iter().zip(state).map(|(n, s)| ((*n).to_owned(), s)).collect(),
            weight: None,
            shape: ready.shape.clone(),
            code: ready.code.clone(),
            sgprs: start.iter().map(|s| (s.0, s.1, s.2.to_owned())).collect(),
            user: user.to_vec(),
            areas,
            views,
            refused: followed.refused.iter().cloned().chain(more).collect(),
            reads: followed
                .reads
                .iter()
                .map(|r| Read { offset: r.offset, op: r.op.to_owned(), at: r.at, len: r.len, depth: r.meta.depth, lane: r.lane, vec: r.meta.vec })
                .collect(),
            branches: followed.branches.iter().map(|b| (b.offset, b.taken)).collect(),
            notes,
            groups: None,
            afters: Vec::new(),
            texels: Vec::new(),
        }
    });
    // (RECOMP-1, drawinputs.rs: no room in flight for a big view it reads: another draw is taken later)
    if taken != drawinputs::Taken::Whole {
        program.captures.fetch_sub(1, Relaxed);
    }
    if taken == drawinputs::Taken::Dropped {
        drawinputs::dropped(&mut writes);
        (draw, backs, images) = (None, Vec::new(), Vec::new());
    }
    let pending = Pending {
        program: program.clone(),
        state,
        pairs,
        refused,
        insts: (followed.insts, followed.known),
        nanos: began.elapsed().as_nanos() as u64,
        draw,
        backs,
        writes,
        images,
    };
    PENDING.with_borrow_mut(|p| p.push(pending));
}

/// The thread's pending draws get their size (`None`: the processor does not know it) and go
/// into their programs' profiles; a captured one goes to its file, or with ranges to read back
/// waits for [`after`] (one settled before and not taken goes to its file as it is).
fn settle(weight: Option<(&'static str, u64)>, mut write: impl FnMut(String, String)) {
    flush_awaiting("the draw was not recorded where the capture reads back", &mut write);
    let dims = GROUPS.take();
    let pending = PENDING.with_borrow_mut(std::mem::take);
    for mut p in pending {
        {
            let mut inner = p.program.inner();
            inner.profile.observe(p.state, weight.map(|w| w.1), &p.pairs);
            inner.dirty = true;
            inner.follows += 1;
            inner.nanos += p.nanos;
            (inner.insts, inner.known) = p.insts;
            for why in p.refused.drain(..) {
                *inner.refused.entry(why).or_default() += 1;
            }
            inner.captured += u32::from(p.draw.is_some());
        }
        if let Some(mut draw) = p.draw.take() {
            draw.weight = weight.map(|(name, n)| (name.to_owned(), n));
            draw.groups = dims;
            let name = format!("{}.draw-{}.txt", p.program.hash, draw.serial);
            if p.backs.is_empty() && p.writes.is_empty() && p.images.is_empty() {
                write(name, draw.text());
            } else {
                let (backs, writes, images) = (std::mem::take(&mut p.backs), std::mem::take(&mut p.writes), std::mem::take(&mut p.images));
                AWAITING.with_borrow_mut(|a| a.push(Awaiting { name, draw, backs, writes, images, open: None }));
            }
        }
    }
}

/// The thread's draws waiting for a read-back go to their files without it, `why` said.
fn flush_awaiting(why: &str, mut write: impl FnMut(String, String)) {
    for a in AWAITING.with_borrow_mut(std::mem::take) {
        let mut draw = a.draw;
        land(&mut draw, &a.backs, a.backs.iter().map(|_| Err(why.to_owned())).collect());
        land_card(&mut draw, &a.writes, a.writes.iter().map(|_| Err(why.to_owned())).collect(), a.images.iter().map(|i| Err((i.clone(), why.to_owned()))).collect());
        write(a.name, draw.text());
    }
}

/// What the copies before and after a captured draw gave it (`LARP_PROGRAM_CAPTURE_CARD`): each
/// written range's bytes before (first among the areas: a replay's input) and after (`afters`: the
/// translation's output in the game), or why not; each image's texels, or why not.
pub(crate) fn land_card(
    draw: &mut Draw,
    writes: &[Back],
    got: Vec<Result<(Vec<u8>, Vec<u8>), String>>,
    texels: Vec<Result<larp_shader::profile::Texels, (Image, String)>>,
) {
    let (mut areas, mut bytes, mut reads, mut read_bytes) = (Vec::new(), 0u64, 0usize, 0u64);
    let mut whys: BTreeMap<String, usize> = BTreeMap::new();
    for (w, got) in writes.iter().zip(got) {
        // (RECOMP-1, drawinputs.rs: a big read view lands as a file of the run, named in a note)
        if drawinputs::before_only(&w.what) {
            drawinputs::land(draw, w, got);
            continue;
        }
        if drawinputs::land_written(draw, w, &got) {
            continue;
        }
        let only_read = w.what == READ_ONLY;
        match got {
            Ok((before, _)) if !before.is_empty() && only_read => {
                (reads, read_bytes) = (reads + 1, read_bytes + before.len() as u64);
                areas.push(Area { at: w.at, bytes: before, what: format!("{}: the card's bytes right before the draw", w.what) });
            }
            Ok((before, after)) if !before.is_empty() => {
                bytes += before.len() as u64;
                areas.push(Area { at: w.at, bytes: before, what: format!("{}; written by the program: the card's bytes right before the draw", w.what) });
                draw.afters.push(Area { at: w.at, bytes: after, what: format!("{}; the card's bytes right after the draw (the translation's output)", w.what) });
            }
            Ok(_) => *whys.entry(format!("{}no bytes", if only_read { "read: " } else { "" })).or_default() += 1,
            Err(why) => *whys.entry(if only_read { format!("read: {why}") } else { why }).or_default() += 1,
        }
    }
    let written = areas.len() - reads;
    if written > 0 {
        draw.notes.push(format!(
            "written memory (LARP_PROGRAM_CAPTURE_CARD): {written} range(s), {bytes} bytes, copied from the card right before the draw (areas: its input) and right after it (after records)"
        ));
    }
    if reads > 0 {
        draw.notes.push(format!(
            "read memory (LARP_PROGRAM_CAPTURE_CARD): {reads} range(s), {read_bytes} bytes, copied from the card right before the draw (areas: in place of the title's bytes at the bind)"
        ));
    }
    for (why, n) in whys {
        match why.strip_prefix("read: ") {
            Some(why) => draw.notes.push(format!("read memory (LARP_PROGRAM_CAPTURE_CARD): {n} range(s) not copied: {why}")),
            None => draw.notes.push(format!("written memory (LARP_PROGRAM_CAPTURE_CARD): {n} range(s) not copied: {why}")),
        }
    }
    areas.append(&mut draw.areas);
    draw.areas = areas;
    let mut whys: BTreeMap<String, usize> = BTreeMap::new();
    let (mut images, mut texel_bytes) = (0usize, 0u64);
    for t in texels {
        match t {
            Ok(mut t) => {
                let n = t.bytes.len() as u64;
                if let Err(why) = drawinputs::land_texels(draw, &mut t) {
                    *whys.entry(format!("{}: {why}", if t.after { "written" } else { "its texels before the draw" })).or_default() += 1;
                    continue;
                }
                images += usize::from(!t.after);
                texel_bytes += n;
                draw.texels.push(t);
            }
            Err((i, why)) => *whys.entry(format!("{}: {why}", if i.written { "written" } else { "read" })).or_default() += 1,
        }
    }
    if images > 0 {
        draw.notes.push(format!("texels (LARP_PROGRAM_CAPTURE_CARD): {images} image(s), {texel_bytes} bytes, read back from the card"));
    }
    for (why, n) in whys {
        draw.notes.push(format!("texels (LARP_PROGRAM_CAPTURE_CARD): {n} image(s) not read back ({why})"));
    }
}

/// Right before a draw is recorded on `list` (with the switch on): the captured draws waiting for
/// a read-back get the copies of what they write, and with `images` (a dispatch, whose images'
/// layouts are known there: the program's own writes in unordered access) of the images they
/// name, on the list; those after the draw join them ([`after`]).
pub(crate) fn before(list: &crate::host::HostList, images: bool) {
    before_indirect(list, images, None);
}

/// [`before`] of a dispatch whose groups the card reads from `arguments` (they go to the draw's file as a
/// direct dispatch's do, `groups x y z`).
pub(crate) fn before_indirect(list: &crate::host::HostList, images: bool, arguments: Option<cardback::Arguments>) {
    AWAITING.with_borrow_mut(|awaiting| {
        for a in awaiting.iter_mut().filter(|a| a.open.is_none()) {
            // (RECOMP-1, drawinputs.rs: a graphics draw's images it reads are read back too)
            if !images && !a.images.is_empty() {
                let written = drawinputs::draw_images(&mut a.images);
                if written > 0 {
                    a.draw.notes.push(format!("texels (LARP_PROGRAM_CAPTURE_CARD): {written} image(s) not read back (written by a graphics draw)"));
                }
            }
            if images {
                with_levels(&mut a.images, &a.draw.views);
            }
            a.open = Some(cardback::open(list, &a.backs, &a.writes, &a.images, images, arguments.as_ref()));
        }
    });
}

/// What a read-back gave a captured draw: each range's bytes, or why not. The bytes go first
/// among the areas (a replay takes the first area that holds an address); the refusals stay,
/// as the bind's.
pub(crate) fn land(draw: &mut Draw, backs: &[Back], got: Vec<Result<Vec<u8>, String>>) {
    let mut areas = Vec::new();
    let mut whys: BTreeMap<String, usize> = BTreeMap::new();
    let mut bytes = 0u64;
    for (b, got) in backs.iter().zip(got) {
        match got {
            Ok(read) if !read.is_empty() => {
                bytes += read.len() as u64;
                areas.push(Area { at: b.at, bytes: read, what: format!("{}; card-written, read back from the card right after the draw", b.what) });
            }
            Ok(_) => *whys.entry("no bytes".to_owned()).or_default() += 1,
            Err(why) => *whys.entry(why).or_default() += 1,
        }
    }
    if !areas.is_empty() {
        draw.notes.push(format!(
            "card-written memory (LARP_PROGRAM_CAPTURE_CARD): {} range(s), {bytes} bytes, read back from the bound host buffers right after the draw, which does not write them; their refusals are the bind's",
            areas.len()
        ));
    }
    for (why, n) in whys {
        draw.notes.push(format!("card-written memory (LARP_PROGRAM_CAPTURE_CARD): {n} range(s) not read back: {why}"));
    }
    areas.append(&mut draw.areas);
    draw.areas = areas;
}

/// After a draw is recorded on `list` (with the switch on): the captured draws waiting for a
/// read-back get their copies on the list, and their files wait for its submission to run
/// ([`cardback`]).
pub(crate) fn after(list: &crate::host::HostList) {
    let awaiting = AWAITING.with_borrow_mut(std::mem::take);
    if awaiting.is_empty() {
        return;
    }
    let Some(g) = global() else { return };
    for a in awaiting {
        match a.open {
            Some(open) => cardback::send_open(list, a.name, a.draw, a.backs, a.writes, a.images, open, frame_number(g)),
            None => {
                let mut draw = a.draw;
                let why = "no copy before the draw on this path";
                land_card(&mut draw, &a.writes, a.writes.iter().map(|_| Err(why.to_owned())).collect(), a.images.iter().map(|i| Err((i.clone(), why.to_owned()))).collect());
                cardback::send(list, a.name, draw, a.backs, frame_number(g), |name, text| g.write(name, text));
            }
        }
    }
}

/// A draw's size at its call: `groups` of a dispatch, `vertices` of a draw; `None` where the
/// card reads it from a buffer.
pub(crate) fn weigh(weight: Option<(&'static str, u64)>) {
    let Some(g) = global() else { return };
    settle(weight, |name, text| g.write(name, text));
}

/// The run's counts as `profile-run.txt` has them.
fn summary(programs: &[Arc<Program>], cfg: &Config, frames: u64) -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    let _ = writeln!(s, "shader profile: frames {frames}, rate 1 in {}, at most {FRAME_CAP} follows a frame, {} captures a program", cfg.rate, cfg.draws);
    for p in programs {
        let inner = p.inner();
        let each = inner.nanos.checked_div(inner.follows).unwrap_or(0);
        let _ = writeln!(
            s,
            "program {} {} draws {} observed {} captured {} keys {} follow {} us each ({} ms in all) draw-level {} of {} instructions",
            p.hash,
            p.stage,
            p.draws.load(Relaxed),
            inner.follows,
            inner.captured,
            inner.profile.keys.len(),
            each / 1000,
            inner.nanos / 1_000_000,
            inner.known,
            inner.insts
        );
        if let Err(why) = &p.ready {
            let _ = writeln!(s, "  not followed: {why}");
        }
        for (why, n) in &inner.refused {
            let _ = writeln!(s, "  refused {n} x {why}");
        }
    }
    for want in &cfg.prefixes {
        if !programs.iter().any(|p| p.hash.starts_with(want.as_str())) {
            let _ = writeln!(s, "listed {want}: not drawn yet");
        }
    }
    s
}

/// Once a frame: a new budget, and every few seconds the files.
pub(crate) fn frame() {
    let Some(g) = global() else { return };
    g.budget.store(0, Relaxed);
    let frames = g.frame.fetch_add(1, Relaxed) + 1;
    if g.cfg.card {
        cardback::landed(frames, |name, text| g.write(name, text));
    }
    let now = g.now_ms();
    if now.saturating_sub(g.last_write_ms.load(Relaxed)) < WRITE_EVERY_MS {
        return;
    }
    g.last_write_ms.store(now, Relaxed);
    let programs: Vec<Arc<Program>> = g.programs.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for p in programs.iter().filter(|_| g.values_written()) {
        if p.inner().dirty {
            g.write(format!("{}.values.txt", p.hash), p.values(g.cfg.rate));
        }
    }
    g.write("profile-run.txt".to_owned(), summary(&programs, &g.cfg, frames));
}

/// The frame number, for a capture.
pub(crate) fn frame_number(g: &Global) -> u64 {
    g.frame.load(Relaxed)
}

/// Whether a draw of `program` is observed now.
pub(crate) fn turn(g: &Global, program: &Program) -> Option<(u64, bool)> {
    program.turn(&g.cfg, g.now_ms(), &g.budget)
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_shader::profile::{KEY_BRANCH, KEY_READ, ValueLine};

    fn cfg(rate: u64, draws: u32, gap_ms: u64) -> Config {
        Config { prefixes: vec!["5e70".to_owned()], out: PathBuf::new(), rate, draws, gap_ms, only_captures: false, bytes: u64::MAX, card: false }
    }

    /// A folder outside every work tree, for the tests' files.
    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("larp-shader-profile-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Off: unset, empty and `0` install nothing, whatever else is set; and in a test process
    /// (the switch unset) the hooks do nothing.
    #[test]
    fn off_installs_nothing() {
        for list in [None, Some(""), Some(" "), Some("0")] {
            assert_eq!(config(list, Some("C:\\nowhere"), Some("1"), Some("8"), None), Ok(None));
        }
        if std::env::var_os("LARP_SHADER_PROFILE").is_none() {
            assert!(!on());
            weigh(Some(("groups", 4)));
            frame();
        }
    }

    #[test]
    fn on_reads_the_list_and_its_bounds() {
        let out = folder("on");
        let o = out.to_str().unwrap();
        let c = config(Some("top"), Some(o), None, None, None).unwrap().unwrap();
        assert_eq!((c.prefixes.len(), c.rate, c.draws, c.gap_ms), (TOP.len(), 64, 8, 5000));
        assert!(c.lists("d4f7cbbb00112233") && c.lists("a6a6702e99999999") && !c.lists("0123456789abcdef"));
        let c = config(Some("D4F7CBBB, 0a2ea81c;top"), Some(o), Some("1"), Some("2"), Some("100")).unwrap().unwrap();
        assert_eq!((c.prefixes.len(), c.rate, c.draws, c.gap_ms), (TOP.len(), 1, 2, 100));
        let c = config(Some("0123456789abcdef"), Some(o), None, None, None).unwrap().unwrap();
        assert!(c.lists("0123456789abcdef") && !c.lists("d4f7cbbb00112233"));
        // Must fail: a word that is no hash, a rate that is none, no folder.
        assert!(config(Some("top,zebra"), Some(o), None, None, None).unwrap_err().contains("zebra"));
        assert!(config(Some("abc"), Some(o), None, None, None).is_err());
        assert!(config(Some("top"), Some(o), Some("0"), None, None).unwrap_err().contains("RATE"));
        assert!(config(Some("top"), Some(o), None, Some("65"), None).unwrap_err().contains("DRAWS"));
        assert!(config(Some("top"), None, None, None, None).unwrap_err().contains("LARP_SHADER_PROFILE_OUT"));
        let _ = std::fs::remove_dir_all(out);
    }

    /// Must fail: captures hold game data, so a folder in a work tree (a `.git` in it or above
    /// it, a folder or a worktree's file) and a relative one are refused.
    #[test]
    fn a_folder_in_a_work_tree_is_refused() {
        let tree = folder("tree");
        std::fs::create_dir_all(tree.join(".git")).unwrap();
        let inside = tree.join("captures").join("run1");
        assert!(out_refusal(&inside).unwrap().contains("git work tree"));
        assert!(config(Some("top"), inside.to_str(), None, None, None).unwrap_err().contains("git work tree"));
        let worktree = folder("worktree");
        std::fs::write(worktree.join(".git"), "gitdir: elsewhere").unwrap();
        assert!(out_refusal(&worktree).is_some());
        assert!(out_refusal(Path::new("captures")).unwrap().contains("absolute"));
        // The control: beside the tree it is taken.
        let beside = folder("beside");
        assert_eq!(out_refusal(&beside.join("run1")), None);
        for d in [tree, worktree, beside] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    /// AUTOREWRITE-1: `LARP_PROGRAM_CAPTURE` off (unset, empty, `0`) is nothing, and in a test
    /// process (unset) no hook does anything.
    #[test]
    fn program_capture_off_installs_nothing() {
        for list in [None, Some(""), Some(" "), Some("0")] {
            assert_eq!(capture_config(list, Some("C:\\nowhere"), Some("4"), None, None), Ok(None));
        }
        if std::env::var_os("LARP_SHADER_PROFILE").is_none() && std::env::var_os("LARP_PROGRAM_CAPTURE").is_none() {
            assert!(!on());
            weigh(Some(("groups", 4)));
            frame();
        }
    }

    /// On: captures alone, 4 a program by default (at most 16), a second apart, 256 MB in all;
    /// the folder's rules are the profile's.
    #[test]
    fn program_capture_on_takes_captures_alone_within_bounds() {
        let out = folder("capture");
        let o = out.to_str().unwrap();
        let c = capture_config(Some("db875f50a166bd91, 18bbb989"), Some(o), None, None, None).unwrap().unwrap();
        assert_eq!((c.prefixes.len(), c.rate, c.draws, c.gap_ms, c.only_captures, c.bytes), (2, 1, 4, CAPTURE_GAP_MS, true, 256 << 20));
        assert!(c.lists("db875f50a166bd91") && !c.lists("d4f7cbbb00112233"));
        let c = capture_config(Some("db875f50"), Some(o), Some("16"), Some("1"), None).unwrap().unwrap();
        assert_eq!((c.draws, c.bytes), (16, 1 << 20));
        // Must fail: no folder, a folder in a work tree, more draws or bytes than allowed, no hash.
        assert!(capture_config(Some("db875f50"), None, None, None, None).unwrap_err().contains("LARP_PROGRAM_CAPTURE_DIR"));
        let tree = folder("capture-tree");
        std::fs::create_dir_all(tree.join(".git")).unwrap();
        assert!(capture_config(Some("db875f50"), tree.join("c").to_str(), None, None, None).unwrap_err().contains("git work tree"));
        assert!(capture_config(Some("db875f50"), Some(o), Some("17"), None, None).unwrap_err().contains("LARP_PROGRAM_CAPTURE_DRAWS"));
        assert!(capture_config(Some("db875f50"), Some(o), None, Some("4097"), None).unwrap_err().contains("LARP_PROGRAM_CAPTURE_MB"));
        assert!(capture_config(Some("zebra"), Some(o), None, None, None).unwrap_err().contains("zebra"));
        // A listed program's draws: the due captures alone are followed, none in between.
        let p = Program::new("db875f50", "mesh", Err(String::new()));
        let c = capture_config(Some("db875f50"), Some(o), Some("2"), None, None).unwrap().unwrap();
        let budget = AtomicU32::new(0);
        let turns: Vec<Option<(u64, bool)>> = (0..4).map(|_| p.turn(&c, 0, &budget)).collect();
        assert_eq!(turns, [Some((0, true)), None, None, None]);
        assert_eq!(p.turn(&c, CAPTURE_GAP_MS, &budget), Some((4, true)));
        assert_eq!(p.turn(&c, 10 * CAPTURE_GAP_MS, &budget), None, "two captures and no more");
        // The control: the profile's switch at rate 1 follows every draw.
        let mut every = c.clone();
        every.only_captures = false;
        assert_eq!(p.turn(&every, 10 * CAPTURE_GAP_MS, &budget), Some((6, false)));
        for d in [out, tree] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    /// The captures' bytes stay within the bound; other files are not counted.
    #[test]
    fn program_capture_stops_writing_draws_at_its_bound() {
        let written = AtomicU64::new(0);
        assert!(admitted(&written, 100, "db875f50.draw-1.txt", 60, true));
        assert!(!admitted(&written, 100, "db875f50.draw-2.txt", 41, true), "past the bound");
        assert!(admitted(&written, 100, "db875f50.draw-3.txt", 40, true));
        assert!(admitted(&written, 100, "profile-run.txt", 1000, false), "not a draw");
        assert_eq!(written.load(Relaxed), 100);
        assert!(admitted(&AtomicU64::new(0), u64::MAX, "x.draw-1.txt", usize::MAX, true), "the profile's own: no bound");
        // a program's later captures stop at half the bound; a first capture may take the rest
        let written = AtomicU64::new(0);
        assert!(admitted(&written, 100, "a.draw-0.txt", 30, true));
        assert!(admitted(&written, 100, "a.draw-5.txt", 20, false));
        assert!(!admitted(&written, 100, "a.draw-9.txt", 1, false), "a later capture past half");
        assert!(admitted(&written, 100, "b.draw-0.txt", 50, true), "a first capture to the whole bound");
        assert_eq!(written.load(Relaxed), 100);
    }

    // The synthetic program of `larp-shader`'s `reference::profile_tests`:
    // `id -> (table[1].view[2] == s2 ? 7 : 9) + view[id]`.
    fn code() -> Vec<u8> {
        let words: [u32; 16] = [
            0xF400_0000 | 2 << 18 | 1 << 17 | 4 << 6,
            0x20 | 125 << 25,
            0xF400_0000 | 8 << 18 | 1 << 17 | 8 << 6 | 2,
            8 | 125 << 25,
            0xBF06_0000 | 2 << 8 | 8,
            0xBF85_0000 | 2,
            0x7E00_0000 | 1 << 17 | 1 << 9 | 137,
            0xBF82_0000 | 1,
            0x7E00_0000 | 1 << 17 | 1 << 9 | 135,
            0x1a << 25 | 3 << 17 | 130,
            0xE000_0000 | 0xc << 18 | 1 << 12,
            3 | 2 << 8 | 1 << 16 | 128 << 24,
            0x25 << 25 | 1 << 17 | 2 << 9 | 257,
            0x36 << 26 | 0x0d << 18,
            1 << 8 | 3,
            0xBF81_0000,
        ];
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn layout() -> Vec<RootParam> {
        vec![
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 2, slot: 1 },
        ]
    }

    fn ready() -> Ready {
        let code = code();
        let prepared = Prepared::of_code(&code, true, 8).unwrap();
        let shape = [("threads.x", 64), ("threads.y", 1), ("threads.z", 1), ("ids", 1), ("lds", 512)].map(|(n, v)| (n.to_owned(), v)).to_vec();
        Ready { stage: HwStage::Cs, wave64: true, vgprs: 8, layout: layout(), used: Vec::new(), shape, code, prepared }
    }

    const HEAP: u64 = 0x7ff0_1234_0000;
    const BUFFER: u64 = 0x1_2345_6000;

    /// A layer of the test's making: one heap whose entry 9 is a buffer view of 512 bytes
    /// (dword `i` holds `100 + i`).
    struct Fake {
        unordered: bool,
        card: bool,
        stride: u32,
    }

    impl Title for Fake {
        fn view(&self, handle: u64) -> (ViewKind, bool) {
            match (handle - HEAP) / 32 {
                9 => (ViewKind::Buffer { address: BUFFER, len: 512, stride: self.stride, format: 0 }, self.unordered),
                10 => (ViewKind::Texture { id: 0xabc0_0000_feed, format: 28, size: [256, 256, 1], mips: 9, dim: 1 }, false),
                _ => (ViewKind::Unknown, false),
            }
        }
        fn refusal(&self, at: u64, _: u64) -> Option<&'static str> {
            (self.card && at >= BUFFER).then_some("card-written: memory the card owns, its bytes are not in title memory")
        }
        fn read(&self, at: u64, to: &mut [u8]) -> bool {
            let Some(from) = at.checked_sub(BUFFER).filter(|f| f + to.len() as u64 <= 512) else { return false };
            for (k, b) in to.iter_mut().enumerate() {
                let at = from as usize + k;
                *b = (100 + at as u32 / 4).to_le_bytes()[at % 4];
            }
            true
        }
        fn is_final(&self, _: u64, _: u64) -> bool {
            false
        }
        fn extent(&self, at: u64) -> Option<u64> {
            at.checked_sub(BUFFER).filter(|f| *f < 512).map(|f| 512 - f)
        }
    }

    /// Title memory of `readable` bytes from [`BUFFER`] on, each byte 7, in a buffer the layer
    /// knows to be `extent` bytes from an address (none: unknown); with `card`, held by the card.
    struct Window {
        readable: u64,
        extent: Option<u64>,
        card: bool,
    }

    impl Title for Window {
        fn view(&self, _: u64) -> (ViewKind, bool) {
            (ViewKind::Unknown, false)
        }
        fn refusal(&self, _: u64, _: u64) -> Option<&'static str> {
            self.card.then_some("card-written: held by the card in pieces")
        }
        fn read(&self, at: u64, to: &mut [u8]) -> bool {
            let fits = at.checked_sub(BUFFER).is_some_and(|f| f + to.len() as u64 <= self.readable);
            to.fill(7);
            fits
        }
        fn is_final(&self, _: u64, _: u64) -> bool {
            false
        }
        fn extent(&self, at: u64) -> Option<u64> {
            self.extent.map(|e| e.saturating_sub(at - BUFFER))
        }
    }

    const HEAPS: Heaps = [(HEAP, 64 * 32), (0, 0)];

    /// The table of root 0 is the heap's entries from 8 on; root 1 is one constant.
    fn start(constant: &[u32]) -> Vec<(u8, u32, &'static str)> {
        start_registers(HwStage::Cs, &layout(), &HEAPS, |slot| match slot {
            0 => Arg::Table(HEAP + 8 * 32),
            1 => Arg::Words(constant),
            _ => Arg::None,
        })
    }

    /// (the synthetic program reads its table through `s[0:1]` without clearing the high half as
    /// the console's compiler does: the test gives it)
    fn start_with_high(constant: &[u32]) -> Vec<(u8, u32, &'static str)> {
        let mut s = start(constant);
        s.push((1, 0, "the test's high half"));
        s
    }

    #[test]
    fn the_start_registers_follow_the_root_layout() {
        assert_eq!(start(&[102]), [(0, VIEWS_AT + 8 * 32, "table"), (2, 102, "root constant")]);
        // A mesh program's user data begins at s8; a root view is two registers; the heaps are
        // their console addresses.
        let l = [
            RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 1, slot: 3 },
            RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 3, slot: 0 },
            RootParam { root: RootType::SamplerHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 0 },
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 3, base_register: 0, user_data: 5, slot: 4 },
        ];
        let got = start_registers(HwStage::Ms, &l, &[(HEAP, 64), (HEAP + 0x1000, 64)], |slot| match slot {
            3 => Arg::View(0x12_3456_789a),
            4 => Arg::Words(&[7, 8]),
            _ => Arg::None,
        });
        let regs: Vec<(u8, u32)> = got.iter().map(|g| (g.0, g.1)).collect();
        assert_eq!(regs, [(9, 0x3456_789a), (10, 0x12), (11, VIEWS_AT), (12, SAMPLERS_AT), (13, 7), (14, 8)]);
        // Must fail: an argument the title did not bind, a table outside the bound heaps and a
        // heap that is not bound fill no register (unknown, not zero).
        assert!(start_registers(HwStage::Cs, &layout(), &HEAPS, |_| Arg::None).is_empty());
        assert!(start_registers(HwStage::Cs, &layout(), &HEAPS, |_| Arg::Table(HEAP + 64 * 32)).is_empty());
        assert!(start_registers(HwStage::Ms, &l[1..3], &[(0, 0), (0, 0)], |_| Arg::None).is_empty());
    }

    fn run(fake: &Fake, constant: u32, capture: bool) -> (Arc<Program>, Vec<(String, String)>) {
        let program = Arc::new(Program::new("5e70f1c7ed000001", "compute", Err("the test's own".to_owned())));
        observe(&program, &ready(), fake, HEAPS, &start_with_high(&[constant]), &[(0, 0x100, "table".to_owned())], [1, 2, 3], (5, 40), capture);
        let mut files = Vec::new();
        settle(Some(("groups", 6)), |name, text| files.push((name, text)));
        (program, files)
    }

    fn lines(p: &Program) -> Vec<ValueLine> {
        p.values(1).lines().skip(1).map(|l| ValueLine::parse(l).unwrap()).collect()
    }

    /// On: a draw's chain table -> descriptor -> value is followed through the layer's records
    /// and title memory, and lands in the program's profile with the draw's size.
    #[test]
    fn an_observed_draw_lands_in_the_profile() {
        let fake = Fake { unordered: false, card: false, stride: 0 };
        let (program, files) = run(&fake, 102, false);
        assert!(files.is_empty(), "no capture was asked for");
        let got = lines(&program);
        let value = |name: &str| got.iter().find(|l| l.name == name).map(|l| (l.top[0].0, l.weight));
        assert_eq!(value("sgpr.0"), Some((u64::from(VIEWS_AT) + 0x100, 6)));
        assert_eq!(value("sgpr.2"), Some((102, 6)));
        assert_eq!(value("user.0"), Some((0x100, 6)));
        // The descriptor's first word is the buffer's address; the value behind it; the branch.
        assert_eq!(value(&larp_shader::profile::key_name(key(KEY_READ, 0, 0))), Some((BUFFER & 0xffff_ffff, 6)));
        assert_eq!(value(&larp_shader::profile::key_name(key(KEY_READ, 8, 0))), Some((102, 6)));
        assert_eq!(value("addr.8"), Some((BUFFER + 8, 6)));
        assert_eq!(value(&larp_shader::profile::key_name(key(KEY_BRANCH, 0x14, 0))), Some((1, 6)));
        // Another constant: the branch goes the other way, and the profile holds both.
        observe(&program, &ready(), &fake, HEAPS, &start_with_high(&[5]), &[], [1, 2, 3], (6, 41), false);
        settle(None, |_, _| panic!("no file"));
        let got = lines(&program);
        let branch = got.iter().find(|l| l.name == "branch.14").unwrap();
        assert_eq!((branch.seen, branch.distinct, branch.weight), (2, 2, 6));
    }

    /// Must fail: memory the card owns and the range of an unordered-access view are refused;
    /// the value and the branch on it stay unknown, and the refusal is counted with its reason.
    #[test]
    fn card_written_memory_is_refused_not_read() {
        for fake in [Fake { unordered: false, card: true, stride: 0 }, Fake { unordered: true, card: false, stride: 0 }] {
            let (program, _) = run(&fake, 102, false);
            let got = lines(&program);
            assert!(got.iter().any(|l| l.name == "read.0.0"), "the descriptor is still read");
            assert!(!got.iter().any(|l| l.name == "read.8.0" || l.name == "branch.14"), "nothing is claimed of refused bytes");
            let inner = program.inner();
            assert_eq!(inner.refused.len(), 1);
            assert!(inner.refused.keys().next().unwrap().starts_with("card-written"), "{:?}", inner.refused);
        }
    }

    /// A captured draw holds what the reference needs and reads back; what it leaves out is said.
    #[test]
    fn a_capture_holds_the_draw() {
        let fake = Fake { unordered: false, card: false, stride: 0 };
        let (_, files) = run(&fake, 102, true);
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].0, "5e70f1c7ed000001.draw-40.txt");
        let d = Draw::parse(&files[0].1).expect("the capture reads back");
        assert_eq!((d.stage.as_str(), d.frame, d.serial, d.weight.clone()), ("compute", 5, 40, Some(("groups".to_owned(), 6))));
        assert_eq!(d.state, [("pipeline".to_owned(), 1), ("targets".to_owned(), 2), ("tables".to_owned(), 3)]);
        assert_eq!(d.code, code());
        assert_eq!(d.sgprs.iter().map(|s| (s.0, s.1)).collect::<Vec<_>>(), [(0, VIEWS_AT + 0x100), (2, 102), (1, 0)]);
        // The table's entry as the console's descriptor, and the whole view the lanes read in.
        assert_eq!(d.views.len(), 1);
        assert_eq!((d.views[0].at, &d.views[0].kind), (u64::from(VIEWS_AT) + 0x120, &ViewKind::Buffer { address: BUFFER, len: 512, stride: 0, format: 0 }));
        assert_eq!(d.areas.len(), 1);
        assert_eq!((d.areas[0].at, d.areas[0].bytes.len()), (BUFFER, 512));
        assert_eq!(&d.areas[0].bytes[8..12], &102u32.to_le_bytes());
        assert_eq!(d.branches, [(0x14, true)]);
        assert_eq!(d.reads.iter().map(|r| (r.offset, r.lane, r.depth)).collect::<Vec<_>>(), [(0, false, 1), (8, false, 2), (0x28, true, 2)]);
        assert!(d.refused.is_empty());
        assert!(d.notes.iter().any(|n| n.contains("texels are not captured")));
        // Must fail: a view larger than a capture keeps is refused and said, not cut.
        let mut space = Mapped::new(&fake, HEAPS, true);
        space.keep_range(BUFFER, RANGE_CAP + 4, "a view");
        let (_, areas, refused) = space.finish();
        assert!(areas.is_empty());
        assert!(refused[0].why.contains("more than a capture keeps"));
        // Must fail: a view that does not read is refused; a view the program stores to is not
        // captured as read-only.
        let mut space = Mapped::new(&fake, HEAPS, true);
        space.keep_range(BUFFER + 256, 512, "a view");
        assert_eq!(space.finish().2[0].why, "not readable");
    }

    /// What the program's record names is kept though the follower never came by it: a table's
    /// texture (its identity, no bytes) and a root view's bytes.
    #[test]
    fn a_capture_keeps_what_the_record_names() {
        use larp_shader::ResourceType;
        let fake = Fake { unordered: false, card: false, stride: 0 };
        let mut r = ready();
        r.layout.push(RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 4, slot: 2 });
        let used = |root, table_offset_dwords, slot| UsedResource { kind: ResourceType::Srv, root, table_offset_dwords, lower_bound: 0, stride: 0, dwords: 8, user_data: 0, slot };
        r.used = vec![used(RootType::Table, 16, 0), used(RootType::Descriptor, 0, 2)];
        let mut start = start_with_high(&[102]);
        start.extend([(4, (BUFFER + 256) as u32, "root view, low"), (5, ((BUFFER + 256) >> 32) as u32, "root view, high")]);
        let program = Arc::new(Program::new("5e70f1c7ed000001", "compute", Err(String::new())));
        observe_with(&program, &r, &fake, HEAPS, &start, &[], [1, 2, 3], (5, 41), true, &[(2, 64)], false);
        let mut files = Vec::new();
        settle(None, |name, text| files.push((name, text)));
        let d = Draw::parse(&files[0].1).unwrap();
        assert_eq!(d.weight, None);
        assert_eq!(d.views.len(), 2);
        assert!(matches!(d.views[1].kind, ViewKind::Texture { id: 0xabc0_0000_feed, mips: 9, .. }));
        assert_eq!(d.views[1].at, u64::from(VIEWS_AT) + 0x140);
        // (the root view lies in the view the lanes read in, kept whole already: its own range
        // is kept beside it)
        assert!(d.areas.iter().any(|a| a.at == BUFFER + 256 && a.bytes.len() == 64 && a.what.starts_with("a root view")));
        // A root view whose size the title did not give: a window to its buffer's end, and the
        // capture says that reads past it are made up.
        observe_with(&program, &r, &fake, HEAPS, &start, &[], [1, 2, 3], (5, 42), true, &[], false);
        let mut files = Vec::new();
        settle(None, |name, text| files.push((name, text)));
        let d = Draw::parse(&files[0].1).unwrap();
        assert!(d.areas.iter().any(|a| a.at == BUFFER + 256 && a.bytes.len() == 256 && a.what.starts_with("a root view, a window")), "{:?}", d.areas);
        assert!(d.notes.iter().any(|n| n.contains("root view 2") && n.contains("size unknown") && n.contains("reads past it are made up")), "{:?}", d.notes);
    }

    /// `LARP_PROGRAM_CAPTURE_CARD`: off unless `1`; anything else leaves the capture off.
    #[test]
    fn the_capture_list_takes_plus_as_well_as_comma() {
        let out = folder("capture-plus");
        let o = out.to_str().unwrap();
        let want = vec!["321d411b20a35ef9".to_owned(), "9b330a4c15bc3e97".to_owned(), "ff2afa5e9a460ff0".to_owned()];
        for list in ["9b330a4c15bc3e97+ff2afa5e9a460ff0+321d411b20a35ef9", "9b330a4c15bc3e97,ff2afa5e9a460ff0,321d411b20a35ef9", "9b330a4c15bc3e97+ff2afa5e9a460ff0,321d411b20a35ef9+"] {
            assert_eq!(capture_config(Some(list), Some(o), None, None, None).unwrap().unwrap().prefixes, want, "{list}");
        }
        // Must fail: a part that is no hash; `+` alone is no list (off).
        assert!(capture_config(Some("9b330a4c+xyz"), Some(o), None, None, None).is_err());
        assert!(capture_config(Some("+"), Some(o), None, None, None).unwrap().is_none());
        let _ = std::fs::remove_dir_all(out);
    }

    #[test]
    fn the_card_read_back_switch_is_off_unless_asked() {
        let out = folder("capture-card");
        let o = out.to_str().unwrap();
        for card in [None, Some(""), Some(" "), Some("0")] {
            assert!(!capture_config(Some("db875f50"), Some(o), None, None, card).unwrap().unwrap().card);
        }
        assert!(capture_config(Some("db875f50"), Some(o), None, None, Some("1")).unwrap().unwrap().card);
        // Must fail: a value that is neither, and the profile's own switch never reads back.
        assert!(capture_config(Some("db875f50"), Some(o), None, None, Some("yes")).unwrap_err().contains("LARP_PROGRAM_CAPTURE_CARD"));
        assert!(!config(Some("db875f50"), Some(o), None, None, None).unwrap().unwrap().card);
        let _ = std::fs::remove_dir_all(out);
    }

    /// Off: a card-written view is refused and the draw goes to its file at once (the processor's
    /// alone). On: the view is asked back, the draw waits for its read-back, and a draw whose
    /// read-back never came says so.
    #[test]
    fn card_written_views_are_read_back_only_with_the_switch() {
        let fake = Fake { unordered: false, card: true, stride: 0 };
        let program = Arc::new(Program::new("5e70f1c7ed000001", "compute", Err(String::new())));
        let observe_card = |serial: u64, card: bool, fake: &Fake| {
            observe_with(&program, &ready(), fake, HEAPS, &start_with_high(&[102]), &[], [1, 2, 3], (5, serial), true, &[], card);
        };
        // Off.
        observe_card(50, false, &fake);
        let mut files = Vec::new();
        settle(Some(("groups", 6)), |name, text| files.push((name, text)));
        assert_eq!(files.len(), 1, "written at once");
        let d = Draw::parse(&files[0].1).unwrap();
        assert!(d.refused.iter().any(|r| r.at == BUFFER && r.len == 512 && r.why.starts_with("card-written")));
        assert!(!d.areas.iter().any(|a| a.at == BUFFER) && !d.notes.iter().any(|n| n.contains("LARP_PROGRAM_CAPTURE_CARD")));
        assert!(AWAITING.with_borrow(Vec::is_empty));
        // On: no file yet; the view is the one range asked (the chain's read lies in it).
        observe_card(51, true, &fake);
        settle(Some(("groups", 6)), |_, _| panic!("the draw waits for its read-back"));
        let backs = AWAITING.with_borrow(|a| a.iter().map(|w| w.backs.clone()).collect::<Vec<_>>());
        assert_eq!(backs, [vec![Back { at: BUFFER, len: 512, what: "a view the lanes read in".to_owned(), extent: None }]]);
        // A draw no recorded draw took goes to its file at the next settle, said.
        let mut files = Vec::new();
        settle(None, |name, text| files.push((name, text)));
        assert_eq!(files[0].0, "5e70f1c7ed000001.draw-51.txt");
        let d = Draw::parse(&files[0].1).unwrap();
        assert_eq!(d.weight, Some(("groups".to_owned(), 6)), "its own size, not the next draw's");
        assert!(d.notes.iter().any(|n| n.contains("1 range(s) not read back: the draw was not recorded")), "{:?}", d.notes);
        assert!(d.refused.iter().any(|r| r.at == BUFFER && r.why.starts_with("card-written")), "the bind's refusal stays");
        // The range of an unordered-access view is the program's to write: never read back after
        // the draw as its input, but copied before and after it (its input, its output); nor is a
        // range the program stores to read back; nor anything without a capture.
        observe_card(52, true, &Fake { unordered: true, card: false, stride: 0 });
        settle(Some(("groups", 6)), |_, _| panic!("the draw waits for its copies"));
        let (backs, writes) = AWAITING.with_borrow(|a| (a[0].backs.clone(), a[0].writes.clone()));
        assert!(backs.is_empty(), "{backs:?}");
        assert_eq!(writes, [Back { at: BUFFER, len: 512, what: "an unordered-access view".to_owned(), extent: None }]);
        let mut files = Vec::new();
        settle(None, |name, text| files.push((name, text)));
        assert_eq!(files.len(), 1);
        let d = Draw::parse(&files[0].1).unwrap();
        assert!(d.notes.iter().any(|n| n.contains("written memory (LARP_PROGRAM_CAPTURE_CARD): 1 range(s) not copied: the draw was not recorded")), "{:?}", d.notes);
        assert!(d.afters.is_empty() && !d.areas.iter().any(|a| a.at == BUFFER));
        // Without the switch nothing is copied: written at once.
        observe_card(53, false, &Fake { unordered: true, card: false, stride: 0 });
        let mut files = Vec::new();
        settle(None, |name, text| files.push((name, text)));
        assert_eq!(files.len(), 1, "nothing to copy: written at once");
        let mut space = Mapped::new(&fake, HEAPS, true).with_card(true);
        space.stores = vec![(BUFFER + 8, 4)];
        space.keep_range(BUFFER, 512, "a view");
        assert!(space.take_backs().is_empty());
        assert!(!Mapped::new(&fake, HEAPS, false).with_card(true).card);
    }

    /// What a read-back gives: its bytes first among the areas, its count and its failures said.
    #[test]
    fn a_read_back_lands_in_the_draw() {
        let mut d = Draw {
            hash: "5e70f1c7ed000001".to_owned(),
            stage: "compute".to_owned(),
            areas: vec![Area { at: BUFFER, bytes: vec![1; 8], what: "read by the chain".to_owned() }],
            ..Draw::default()
        };
        let backs = [Back { at: BUFFER, len: 4, what: "a view".to_owned(), extent: None }, Back { at: BUFFER + 64, len: 4, what: "a root view".to_owned(), extent: None }];
        land(&mut d, &backs, vec![Ok(vec![9, 9, 9, 9]), Err("no host buffer holds it".to_owned())]);
        assert_eq!(d.areas.len(), 2);
        assert_eq!((d.areas[0].at, d.areas[0].bytes.clone()), (BUFFER, vec![9; 4]));
        assert!(d.areas[0].what.contains("read back from the card right after the draw"));
        assert_eq!(larp_shader::profile::AreaSpace(&d.areas).word(BUFFER), Ok(0x0909_0909), "a replay takes the card's bytes");
        assert!(d.notes.iter().any(|n| n.contains("1 range(s), 4 bytes")), "{:?}", d.notes);
        assert!(d.notes.iter().any(|n| n.contains("1 range(s) not read back: no host buffer holds it")), "{:?}", d.notes);
        let text = d.text();
        assert_eq!(Draw::parse(&text).unwrap(), d, "the file reads back");
    }

    /// A dispatch's read images are copied with every level of their views, the first levels first; a
    /// written one has its own alone.
    #[test]
    fn a_dispatch_s_read_images_have_their_levels() {
        let view = |at, mips| View { at, kind: ViewKind::Texture { id: 1, format: 98, size: [64, 64, 1], mips, dim: 1 }, what: String::new() };
        let image = |at, written, more| Image { at, handle: at, written, more };
        let mut images = vec![image(0x20, false, 0), image(0x40, true, 0), image(0x60, false, 0)];
        with_levels(&mut images, &[view(0x20, 3), view(0x40, 3), view(0x60, 1)]);
        assert_eq!(images, [image(0x20, false, 0), image(0x40, true, 0), image(0x60, false, 0), image(0x20, false, 1), image(0x20, false, 2)]);
    }

    /// What the copies before and after a draw give it: the bytes before first among the areas (a
    /// replay's input), the bytes after in `afters`, the texels; failures said; the groups of the
    /// dispatch that settled it.
    #[test]
    fn copies_before_and_after_land_in_the_draw() {
        let mut d = Draw {
            hash: "5e70f1c7ed000001".to_owned(),
            stage: "compute".to_owned(),
            areas: vec![Area { at: BUFFER, bytes: vec![1; 8], what: "made at the bind".to_owned() }],
            ..Draw::default()
        };
        let writes = [Back { at: BUFFER, len: 4, what: "an unordered-access view".to_owned(), extent: None }, Back { at: BUFFER + 64, len: 4, what: "stored to".to_owned(), extent: None }];
        let image = Image { at: 0x4000_0140, handle: HEAP + 10 * 32, written: true, more: 0 };
        let t = larp_shader::profile::Texels { view: image.at, after: false, level: 0, slice: 0, slices: 1, size: [1, 1, 1], format: 28, texel: 4, bytes: vec![5; 4], what: String::new() };
        let after = larp_shader::profile::Texels { after: true, bytes: vec![6; 4], ..t.clone() };
        land_card(
            &mut d,
            &writes,
            vec![Ok((vec![2; 4], vec![3; 4])), Err("no host buffer holds it".to_owned())],
            vec![Ok(t), Ok(after), Err((image.clone(), "a depth image".to_owned()))],
        );
        assert_eq!((d.areas[0].at, d.areas[0].bytes.clone()), (BUFFER, vec![2; 4]), "the bytes before come first");
        assert_eq!(larp_shader::profile::AreaSpace(&d.areas).word(BUFFER), Ok(0x0202_0202), "a replay takes them");
        assert_eq!((d.afters.len(), d.afters[0].bytes.clone()), (1, vec![3; 4]));
        assert_eq!(d.texels.len(), 2);
        assert!(d.notes.iter().any(|n| n.contains("1 range(s), 4 bytes")), "{:?}", d.notes);
        assert!(d.notes.iter().any(|n| n.contains("1 range(s) not copied: no host buffer holds it")), "{:?}", d.notes);
        assert!(d.notes.iter().any(|n| n.contains("texels (LARP_PROGRAM_CAPTURE_CARD): 1 image(s), 8 bytes")), "{:?}", d.notes);
        assert!(d.notes.iter().any(|n| n.contains("1 image(s) not read back (written: a depth image)")), "{:?}", d.notes);
        assert_eq!(Draw::parse(&d.text()).unwrap(), d, "the file reads back");
        // The groups a dispatch asked go to the draws its weigh settles, and to those alone.
        let program = Arc::new(Program::new("5e70f1c7ed000001", "compute", Err(String::new())));
        let fake = Fake { unordered: false, card: false, stride: 0 };
        observe_with(&program, &ready(), &fake, HEAPS, &start_with_high(&[102]), &[], [1, 2, 3], (5, 60), true, &[], false);
        groups([120, 68, 2]);
        let mut files = Vec::new();
        settle(Some(("groups", 120 * 68 * 2)), |name, text| files.push((name, text)));
        assert_eq!(Draw::parse(&files[0].1).unwrap().groups, Some([120, 68, 2]));
        observe_with(&program, &ready(), &fake, HEAPS, &start_with_high(&[102]), &[], [1, 2, 3], (5, 61), true, &[], false);
        let mut files = Vec::new();
        settle(None, |name, text| files.push((name, text)));
        assert_eq!(Draw::parse(&files[0].1).unwrap().groups, None, "a draw without a dispatch's groups");
    }

    /// A root view of unknown size (none given, or `u32::MAX`) or larger than a capture keeps is
    /// a window of `RANGE_CAP` at most: to its buffer's end, within the draw's bytes, halved while
    /// title memory does not read; a card-written one is asked back whole with the switch.
    #[test]
    fn a_root_view_of_unknown_size_is_a_window() {
        let known = Window { readable: 1 << 30, extent: Some(5000), card: false };
        let mut space = Mapped::new(&known, HEAPS, true);
        let note = space.keep_root(BUFFER, None, 2).unwrap();
        assert!(note.contains("root view 2") && note.contains("the title gave none") && note.contains("0x1388 bytes") && note.contains("reads past it are made up"), "{note}");
        assert!(space.keep_root(BUFFER + 16, Some(0xffff_ffff), 3).unwrap().contains("the title gave 0xffffffff"));
        assert_eq!(space.keep_root(BUFFER + 32, Some(64), 4), None, "a size that fits: kept as given");
        assert!(space.keep_root(BUFFER + 48, Some(RANGE_CAP + 4), 5).unwrap().contains("more than a capture keeps"));
        let (_, areas, refused) = space.finish();
        assert!(refused.is_empty(), "{refused:?}");
        let lens: Vec<(u64, usize)> = areas.iter().map(|a| (a.at - BUFFER, a.bytes.len())).collect();
        assert_eq!(lens, [(0, 5000), (16, 4984), (32, 64), (48, 4952)]);
        // Unknown buffer: 4 MiB, halved to what reads (16 KiB of 20,000 bytes).
        let unknown = Window { readable: 20_000, extent: None, card: false };
        let mut space = Mapped::new(&unknown, HEAPS, true);
        assert!(space.keep_root(BUFFER, None, 2).unwrap().contains("a window of 0x4000 bytes"));
        assert_eq!(space.finish().1[0].bytes.len(), 16384);
        // The draw's bytes: two windows of 4 MiB fill them; a third finds no room.
        let big = Window { readable: 1 << 30, extent: Some(1 << 30), card: false };
        let mut space = Mapped::new(&big, HEAPS, true);
        space.keep_root(BUFFER, None, 2);
        space.keep_root(BUFFER + (8 << 20), None, 3);
        space.keep_root(BUFFER + (16 << 20), None, 4);
        let (_, areas, refused) = space.finish();
        assert_eq!(areas.iter().map(|a| a.bytes.len() as u64).collect::<Vec<_>>(), [RANGE_CAP, RANGE_CAP]);
        assert!(refused[0].why.contains("no room for a window"), "{refused:?}");
        // Card-written: refused at the bind; with the switch the window is asked back.
        let card = Window { readable: 1 << 30, extent: Some(5000), card: true };
        for on in [false, true] {
            let mut space = Mapped::new(&card, HEAPS, true).with_card(on);
            assert!(space.keep_root(BUFFER, Some(0xffff_ffff), 2).unwrap().contains("refused at the bind"));
            let backs = space.take_backs();
            assert_eq!(backs.iter().map(|b| (b.at, b.len)).collect::<Vec<_>>(), if on { vec![(BUFFER, 5000)] } else { vec![] });
            assert!(space.finish().2[0].why.contains("held by the card in pieces"));
        }
    }

    /// A heap's entries read as the console's words; a texture's first word is its identity; a
    /// sampler and an entry without a record are refused.
    #[test]
    fn heap_entries_are_the_consoles_words() {
        let fake = Fake { unordered: false, card: false, stride: 16 };
        let mut space = Mapped::new(&fake, [(HEAP, 64 * 32), (HEAP + 0x10000, 64 * 16)], true);
        let entry = |k: u64| u64::from(VIEWS_AT) + k * 32;
        let words = ViewKind::Buffer { address: BUFFER, len: 512, stride: 16, format: 0 }.words();
        assert_eq!((0..4).map(|k| space.word(entry(9) + 4 * k).unwrap()).collect::<Vec<_>>(), words[..4]);
        assert_eq!(space.word(entry(10)), Ok(0xfeed));
        assert!(space.word(entry(11)).unwrap_err().contains("no record"));
        assert!(space.word(u64::from(SAMPLERS_AT) + 16).unwrap_err().contains("sampler"));
        // Must fail: past the heap's end is no entry, and nothing there reads.
        assert_eq!(space.word(entry(64)), Err("not readable".to_owned()));
        let (views, _, _) = space.finish();
        assert_eq!(views.iter().map(|v| v.at).collect::<Vec<_>>(), [entry(9), entry(10), entry(11), u64::from(SAMPLERS_AT) + 16]);
    }

    /// One draw in `rate` is observed, at most `FRAME_CAP` a frame; captures are `draws` at most
    /// and `gap_ms` apart.
    #[test]
    fn draws_are_sampled_and_captures_spaced() {
        let p = Program::new("5e70", "compute", Err(String::new()));
        let c = cfg(4, 2, 1000);
        let budget = AtomicU32::new(0);
        // The first draw is captured; then one in four is observed.
        let turns: Vec<Option<(u64, bool)>> = (0..9).map(|_| p.turn(&c, 0, &budget)).collect();
        assert_eq!(turns, [Some((0, true)), None, None, None, Some((4, false)), None, None, None, Some((8, false))]);
        // The second capture only after the gap; no third.
        assert_eq!(p.turn(&c, 999, &budget), None);
        assert_eq!(p.turn(&c, 1000, &budget), Some((10, true)));
        assert_eq!(p.turn(&c, 5000, &budget), None);
        assert_eq!(p.turn(&c, 5000, &budget), Some((12, false)));
        // Must fail: with the frame's budget spent a sampled draw is only counted.
        let c = cfg(1, 0, 1000);
        let budget = AtomicU32::new(FRAME_CAP);
        assert_eq!(p.turn(&c, 9000, &budget), None);
        budget.store(0, Relaxed);
        assert_eq!(p.turn(&c, 9000, &budget), Some((14, false)));
        assert_eq!(p.draws.load(Relaxed), 15);
    }

    #[test]
    fn the_summary_names_what_was_refused_and_what_was_not_drawn() {
        let fake = Fake { unordered: false, card: true, stride: 0 };
        let (program, _) = run(&fake, 102, false);
        let mut c = cfg(64, 8, 5000);
        c.prefixes.push("d4f7cbbb".to_owned());
        let text = summary(&[program], &c, 9);
        assert!(text.contains("program 5e70f1c7ed000001 compute draws 0 observed 1 captured 0"), "{text}");
        assert!(text.contains("not followed: the test's own"), "{text}");
        assert!(text.contains("refused 1 x card-written"), "{text}");
        assert!(text.contains("listed d4f7cbbb: not drawn yet"), "{text}");
    }
}
