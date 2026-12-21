//! FORM-ALT-1 (`LARP_FORM_ALT`): both forms of a shader program in one launch, changed over the
//! control port, so that a translator switch gets a number in the game without a launch of its own.
//!
//! `LARP_FORM_ALT=<plan file>` (launch, default unset: nothing is read, made or asked). A plan names
//! sets, one a line ([`parse_plan`]):
//!
//! ```text
//! @hot = fd08d25a+adc5c689            a list of programs, by the first 8 to 16 digits of their hash
//! flat | LARP_WATERFALL_FLAT=1 | @hot+89a62261
//! cut  | LARP_X=1 LARP_Y=      | compute        every compute program the scene binds; Y set to nothing
//! ```
//!
//! How a second form is made. The translator reads its switches from the environment, once a
//! process, in some sixty places, and those sources are in the key of every kept translation. So
//! neither is touched: a child process of the same executable (`form-alt <folder>`) starts with the
//! set's switches changed and translates the listed programs; what it gives back is, by
//! construction, what a launch with that switch would have run. A child with nothing changed goes
//! first and must give this process's own code back: a program it does not is left out of every
//! set, and counted. Switches this process reads too when it binds are refused ([`COUPLED`]): a
//! second form made under another value of one would be bound by the first one's rules.
//!
//! The order of things (control port, `set_switch form_alt <value>`):
//! - `prepare`: looks for [`LOOK`] which pipelines the scene binds, has the children translate,
//!   makes the second pipelines on the pipeline workers, and says `forms ready` in the log. All of
//!   it before any scored block: a pick never makes a pipeline.
//! - `own`: every program's own form, with the same look-ups as a pick (the reference of a bench).
//! - `<set>` or `<set>+<set>`: their second forms (of a pipeline in two sets, the first named).
//! - `spec` (alone or with sets): `LARP_SPEC`'s variants ([`crate::spec`]), which no other pick has.
//! - `off`: as launched, no look-up. `state`: what it is doing; changes nothing.
//!
//! A pipeline not seen while looking, one whose second form was not made and a draw with a quad
//! sample mask keep their own form; each is counted, and a line every [`SAY_FRAMES`] frames says how
//! many second forms were bound (what a bench takes as its proof).
//!
//! Not covered: the mesh prepass (`LARP_MESH_PREPASS`) draws with forms of its own; its draws are
//! counted, not changed.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use larp_shader::emit::ports::ExportRounding;

use crate::host::FastHash;
use crate::pipeline::host::HostPipeline;
use crate::pipeline::make::{self, Pending};
use crate::pipeline::{self, Shader};

/// How long `prepare` looks at what the scene binds.
const LOOK: Duration = Duration::from_secs(3);
/// The most second pipelines over all sets, unless `LARP_FORM_ALT_MAX` says otherwise.
const MOST: usize = 600;
/// Second pipelines asked of the workers at a time: the title's own asks are not kept waiting.
const AT_ONCE: usize = 24;
/// How long a child, and then the making of all the pipelines, may take.
const PATIENCE: Duration = Duration::from_secs(600);
const SAY_FRAMES: u64 = 50;
const MOST_SETS: usize = 48;
/// Combinations of sets kept for the run (each a table of the pipelines seen).
const MOST_PICKS: usize = 1024;

/// Beginnings of names of switches the binding side reads as well, or that choose which code is
/// bound: no set may change one.
const COUPLED: [&str; 20] = [
    "LARP_ROOT_VIEWS",
    "LARP_DIRECT_",
    "LARP_MESH_REPACK",
    "LARP_MESH_SPLIT_GROUPS",
    "LARP_MESH_PREPASS",
    "LARP_MESH_LOOP",
    "LARP_LOOP_REPORT",
    "LARP_EXPORT_HALF",
    "LARP_REFLECTION",
    "LARP_GLASS",
    "LARP_OMM",
    "LARP_RT_",
    "LARP_RQ_",
    "LARP_SPEC",
    "LARP_FORM_ALT",
    "LARP_PICK_SEEN",
    "LARP_SHADER_REPLACE",
    "LARP_SHADER_PROFILE",
    "LARP_SHADER_DXIL",
    "LARP_CACHE",
];
/// Those that begin like one of [`COUPLED`] and are the translator's alone.
const TRANSLATOR_ONLY: [&str; 2] = ["LARP_MESH_LOOP_READS", "LARP_MESH_LOOP_SKIP"];
/// `LARP_NATIVE_<program>` picks hand-written code by a program's hash when its pipeline is made or
/// dispatched; `LARP_NATIVE_IR` is the translator's.
const NATIVE: &str = "LARP_NATIVE_";

// ---------------------------------------------------------------------------------------------
// The plan
// ---------------------------------------------------------------------------------------------

/// One set of a plan.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Set {
    pub(crate) name: String,
    /// The switches as the child gets them (an empty value: set to nothing, which the translator
    /// reads as unset; a name taken away would get its release default back).
    pub(crate) change: Vec<(String, String)>,
    pub(crate) programs: Programs,
}

/// The programs a set or a list names.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Programs {
    /// First digits of their hashes, in the plan's order.
    list: Vec<String>,
    /// And every program the scene binds of these stages (a bit each, as [`STAGES`]).
    stages: u8,
}

impl Programs {
    fn takes_stage(&self, stage: &str) -> bool {
        STAGES.iter().position(|s| *s == stage).is_some_and(|i| self.stages & 1 << i != 0)
    }
    /// A program's place: in the list, or the list's end where only its stage takes it.
    fn place(&self, hash: &str, stage: &str) -> Option<usize> {
        self.list.iter().position(|p| hash.starts_with(p.as_str())).or(self.takes_stage(stage).then_some(self.list.len()))
    }
}

impl Set {
    fn said(&self) -> String {
        self.change.iter().map(|(n, v)| format!("{n}={v}")).collect::<Vec<_>>().join(" ")
    }
}

/// Why `name` may not be in a set, if it may not.
fn refused_switch(name: &str) -> Option<&'static str> {
    let plain = name
        .strip_prefix("LARP_")
        .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'));
    if !plain {
        return Some("is no LARP_ switch");
    }
    if TRANSLATOR_ONLY.contains(&name) {
        return None;
    }
    if COUPLED.iter().any(|c| name.starts_with(c)) || (name.starts_with(NATIVE) && name != "LARP_NATIVE_IR") {
        return Some("is read when a program is bound too: a form made with it would be bound by the first one's rules");
    }
    None
}

/// 8 to 16 digits of a program's hash.
pub(crate) fn hash_prefix(word: &str) -> Option<String> {
    let w = word.trim().to_ascii_lowercase();
    ((8..=16).contains(&w.len()) && w.bytes().all(|b| b.is_ascii_hexdigit())).then_some(w)
}

type Lists = HashMap<String, Programs>;

/// The programs `words` names.
fn programs(lists: &Lists, words: &str) -> Result<Programs, String> {
    let mut all = Programs::default();
    for word in words.split(['+', ',', ' ', '\t']).filter(|w| !w.is_empty()) {
        if let Some(stage) = STAGES.iter().position(|s| word.eq_ignore_ascii_case(s)) {
            all.stages |= 1 << stage;
        } else if let Some(list) = word.strip_prefix('@') {
            let of = lists.get(list).ok_or_else(|| format!("no list @{list} above it"))?;
            all.list.extend(of.list.iter().cloned());
            all.stages |= of.stages;
        } else {
            all.list.push(hash_prefix(word).ok_or_else(|| format!("{word} is no stage and not 8 to 16 digits of a program's hash"))?);
        }
    }
    let mut seen = HashSet::new();
    all.list.retain(|p| seen.insert(p.clone()));
    if all == Programs::default() { Err("it names no program".to_owned()) } else { Ok(all) }
}

/// The set of a line `name | SWITCH=value ... | programs`.
fn parse_set(line: &str, lists: &Lists, sets: &[Set]) -> Result<Set, String> {
    let parts: Vec<&str> = line.split('|').map(str::trim).collect();
    let [name, change, words] = parts[..] else { return Err("a set is `name | SWITCH=value ... | programs`".to_owned()) };
    let plain = !name.is_empty() && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'-'));
    if !plain || ["off", "own", "spec", "prepare", "state"].contains(&name) || sets.iter().any(|s| s.name == name) {
        return Err(format!("{name:?} cannot name a set (small letters, digits, - and _; no word of the port's, no name twice)"));
    }
    let mut pairs = Vec::new();
    for word in change.split_whitespace() {
        let (k, v) = word.split_once('=').ok_or_else(|| format!("{name}: {word} is not SWITCH=value"))?;
        if let Some(no) = refused_switch(k) {
            return Err(format!("{name}: {k} {no}"));
        }
        pairs.push((k.to_owned(), v.to_owned()));
    }
    if pairs.is_empty() {
        return Err(format!("{name}: it changes no switch"));
    }
    if sets.len() >= MOST_SETS {
        return Err(format!("{name}: more than {MOST_SETS} sets"));
    }
    let programs = programs(lists, words).map_err(|e| format!("{name}: {e}"))?;
    Ok(Set { name: name.to_owned(), change: pairs, programs })
}

/// A plan's sets, and the lines that are none with why: one bad line costs no other.
pub(crate) fn parse_plan(text: &str) -> (Vec<Set>, Vec<String>) {
    let (mut lists, mut sets, mut bad) = (Lists::new(), Vec::new(), Vec::new());
    for (n, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        let done = if line.is_empty() {
            Ok(())
        } else if let Some(list) = line.strip_prefix('@') {
            list.split_once('=')
                .ok_or_else(|| "a list is `@name = programs`".to_owned())
                .and_then(|(name, words)| Ok((name.trim().to_owned(), programs(&lists, words)?)))
                .map(|(name, p)| drop(lists.insert(name, p)))
        } else {
            parse_set(line, &lists, &sets).map(|s| sets.push(s))
        };
        if let Err(why) = done {
            bad.push(format!("line {}: {why}", n + 1));
        }
    }
    (sets, bad)
}

/// The plan of this launch; `None` without the switch, or where the file has no set.
fn plan() -> Option<&'static [Set]> {
    static PLAN: OnceLock<Option<Vec<Set>>> = OnceLock::new();
    PLAN.get_or_init(|| {
        let path = std::env::var("LARP_FORM_ALT").ok()?;
        let path = path.trim();
        if path.is_empty() || ["0", "off", "false", "no"].iter().any(|w| path.eq_ignore_ascii_case(w)) {
            return None;
        }
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) => {
                tracing::error!("LARP_FORM_ALT: {path}: {e}; every program has its one form");
                return None;
            }
        };
        let (sets, bad) = parse_plan(&text);
        for why in &bad {
            tracing::error!("LARP_FORM_ALT: {path}: {why}; that line is left out");
        }
        tracing::info!(
            "LARP_FORM_ALT: {} set(s) of second forms: {} (set_switch form_alt prepare makes them; until then every program has its one form)",
            sets.len(),
            sets.iter().map(|s| format!("{} ({})", s.name, s.said())).collect::<Vec<_>>().join(", ")
        );
        (!sets.is_empty()).then_some(sets)
    })
    .as_deref()
}

fn most() -> usize {
    std::env::var("LARP_FORM_ALT_MAX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(MOST)
}

// ---------------------------------------------------------------------------------------------
// The bind path
// ---------------------------------------------------------------------------------------------

const OFF: u8 = 0;
const LOOKING: u8 = 1;
const PICKED: u8 = 2;
static MODE: AtomicU8 = AtomicU8::new(OFF);
static NOW: AtomicPtr<Pick> = AtomicPtr::new(std::ptr::null_mut());

/// What a pick binds for a pipeline `prepare` saw.
#[derive(Clone, Copy)]
enum Form {
    /// Its own: in no picked set, or changed by none.
    Own,
    /// Its second form, of set `.1`.
    Second(&'static HostPipeline, u8),
    /// A picked set changes it and its second form was not made (refused, or past the cap).
    Lost,
}

type Table = HashMap<usize, Form, FastHash>;

// What is counted of a bind; from [`SETS`] on, the second forms by set.
const OWN: usize = 0;
const QUAD: usize = 1;
const LATE: usize = 2;
const LOST: usize = 3;
const PREPASS: usize = 4;
const SETS: usize = 5;
const KINDS: usize = SETS + MOST_SETS;

/// A pick: what each pipeline `prepare` saw binds under it. Kept for the run.
struct Pick {
    name: String,
    at: Table,
    /// The programs of its sets, for a pipeline `prepare` did not see; none for `own`.
    listed: Programs,
    spec: bool,
    counts: [AtomicU64; KINDS],
}

impl Pick {
    /// What a pipeline binds, by its address and its (hash, stage)s, and what that counts as.
    fn look<'s>(&self, key: usize, mut programs: impl Iterator<Item = (&'s str, &'s str)>) -> (usize, Option<&'static HostPipeline>) {
        match self.at.get(&key) {
            Some(Form::Own) => (OWN, None),
            Some(&Form::Second(p, set)) => (SETS + usize::from(set), Some(p)),
            Some(Form::Lost) => (LOST, None),
            None if programs.any(|(hash, stage)| self.listed.place(hash, stage).is_some()) => (LATE, None),
            None => (OWN, None),
        }
    }
}

/// A thread's counts since it last gave them to their pick: the recording threads bind thousands of
/// times a frame and must not meet at one counter.
struct Tally {
    pick: Cell<Option<&'static Pick>>,
    n: [Cell<u32>; KINDS],
    all: Cell<u32>,
}
thread_local! {
    static TALLY: Tally = const { Tally { pick: Cell::new(None), n: [const { Cell::new(0) }; KINDS], all: Cell::new(0) } };
}

fn count(pick: &'static Pick, kind: usize) {
    TALLY.with(|t| {
        if t.all.get() >= 64 || !t.pick.get().is_some_and(|of| std::ptr::eq(of, pick)) {
            if let Some(of) = t.pick.replace(Some(pick)) {
                for (n, c) in t.n.iter().zip(&of.counts) {
                    c.fetch_add(u64::from(n.replace(0)), Ordering::Relaxed);
                }
            }
            t.all.set(0);
        }
        t.n[kind].set(t.n[kind].get() + 1);
        t.all.set(t.all.get() + 1);
    });
}

fn now() -> Option<&'static Pick> {
    // SAFETY: null, or a pick, which is kept for the run.
    unsafe { NOW.load(Ordering::Acquire).as_ref() }
}

fn names(p: &HostPipeline) -> impl Iterator<Item = (&str, &str)> {
    p.stages.iter().map(|s| (s.shader.hash.as_str(), s.shader.stage))
}

/// The second form to bind for a draw or dispatch of the title's pipeline `this`, whose host
/// pipeline is `p` and which would bind `drawn` (`p`, or its quad mask variant). `None`: what it
/// would bind without this module. Unset or off: one load.
#[inline]
pub(crate) fn of(this: usize, p: &HostPipeline, drawn: &HostPipeline) -> Option<&'static HostPipeline> {
    match MODE.load(Ordering::Relaxed) {
        OFF => None,
        mode => of_on(mode, this, p, std::ptr::eq(p, drawn)),
    }
}

#[inline(never)]
fn of_on(mode: u8, this: usize, p: &HostPipeline, whole: bool) -> Option<&'static HostPipeline> {
    if mode == LOOKING {
        saw(this, p, false);
        return None;
    }
    let pick = now()?;
    let (kind, second) = pick.look(std::ptr::from_ref(p) as usize, names(p));
    let masked = second.is_some() && !whole;
    count(pick, if masked { QUAD } else { kind });
    second.filter(|_| !masked)
}

/// The mesh prepass draws a draw of `p` with its own forms: counted where the pick has another.
#[inline]
pub(crate) fn passed_by(this: usize, p: &HostPipeline) {
    let mode = MODE.load(Ordering::Relaxed);
    if mode == LOOKING {
        saw(this, p, true);
    } else if mode == PICKED
        && let Some(pick) = now()
        && pick.look(std::ptr::from_ref(p) as usize, names(p)).0 != OWN
    {
        count(pick, PREPASS);
    }
}

/// A pipeline bound while `prepare` looks.
struct Seen {
    base: Arc<Pending>,
    binds: u64,
    prepass: u64,
}
static SEEN: Mutex<Option<HashMap<usize, Seen, FastHash>>> = Mutex::new(None);

fn saw(this: usize, p: &HostPipeline, prepass: bool) {
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let Some(seen) = seen.as_mut() else { return };
    let key = std::ptr::from_ref(p) as usize;
    if let std::collections::hash_map::Entry::Vacant(e) = seen.entry(key) {
        let Some(base) = pipeline::pending(this) else { return };
        e.insert(Seen { base, binds: 0, prepass: 0 });
    }
    if let Some(s) = seen.get_mut(&key) {
        s.binds += u64::from(!prepass);
        s.prepass += u64::from(prepass);
    }
}

/// The line of the pick in use, every [`SAY_FRAMES`] frames (`crate::host`'s frame hook).
pub(crate) fn frame() {
    if MODE.load(Ordering::Relaxed) != PICKED {
        return;
    }
    /// The pick's address, the frames since it was picked, and its counts and the pipelines made at the last line.
    struct Last {
        pick: usize,
        frames: u64,
        counts: [u64; KINDS],
        made: u64,
    }
    static LAST: Mutex<Last> = Mutex::new(Last { pick: 0, frames: 0, counts: [0; KINDS], made: 0 });
    let Some(pick) = now() else { return };
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let counts: [u64; KINDS] = std::array::from_fn(|i| pick.counts[i].load(Ordering::Relaxed));
    if last.pick != std::ptr::from_ref(pick) as usize {
        *last = Last { pick: std::ptr::from_ref(pick) as usize, frames: 0, counts, made: make::made_so_far() };
        return;
    }
    last.frames += 1;
    if last.frames % SAY_FRAMES == 0 {
        let rise = std::array::from_fn(|i| counts[i] - last.counts[i]);
        let names: Vec<&str> = plan().unwrap_or_default().iter().map(|s| s.name.as_str()).collect();
        tracing::info!("{}", pick_line(&pick.name, &names, &rise, SAY_FRAMES, make::made_so_far() - last.made));
        last.counts = counts;
    }
}

fn pick_line(pick: &str, names: &[&str], n: &[u64; KINDS], frames: u64, made: u64) -> String {
    let a = |kind: usize| n[kind] as f64 / frames.max(1) as f64;
    let second: Vec<String> =
        names.iter().enumerate().filter(|&(i, _)| n[SETS + i] > 0).map(|(i, name)| format!("{name} {:.1}", a(SETS + i))).collect();
    format!(
        "form alt [{pick}]: second forms bound a frame: {}; own form {:.1}; kept their own for the quad mask {:.1}, not seen by prepare {:.1}, \
         not made {:.1}, drawn by the mesh prepass {:.1}; pipelines made since the pick: {made}",
        if second.is_empty() { "none".to_owned() } else { second.join(", ") },
        a(OWN),
        a(QUAD),
        a(LATE),
        a(LOST),
        a(PREPASS),
    )
}

// ---------------------------------------------------------------------------------------------
// What goes to a child and comes back
// ---------------------------------------------------------------------------------------------

/// What this process's translations depend on beside the switches: the card's facts. The child is
/// told them and makes no device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Facts {
    view_limit: u32,
    title_limit: u32,
    wave32: bool,
    nvidia: bool,
    fp16: bool,
    /// `crate::host::native_16bit_ops`: 0 not known, 1 no, 2 yes.
    native16: u8,
    /// The NVIDIA driver's number (0: none) and whether the card is a Blackwell (`shader_replace`).
    driver: u32,
    blackwell: bool,
}

/// What [`crate::host`] told the translator of native 16-bit operations (which has no way to ask back).
static FP16: AtomicU8 = AtomicU8::new(0);
pub(crate) fn note_fp16(supported: bool) {
    FP16.store(u8::from(supported), Ordering::Relaxed);
}

impl Facts {
    fn here() -> Facts {
        use larp_shader::emit;
        let host = crate::host::host_if_initialized();
        Facts {
            view_limit: emit::view_heap_limit(),
            title_limit: emit::view_title_limit(),
            wave32: emit::host_uses_wave32(),
            nvidia: emit::host_nvidia(),
            fp16: FP16.load(Ordering::Relaxed) != 0,
            native16: crate::host::native_16bit_ops().map_or(0, |y| 1 + u8::from(y)),
            driver: host.and_then(|h| h.nvidia_driver_version()).unwrap_or(0),
            blackwell: host.is_some_and(|h| h.is_nvidia_blackwell()),
        }
    }
    fn tell(&self) {
        use larp_shader::emit;
        emit::set_view_heap_limit(self.view_limit);
        emit::set_view_title_limit(self.title_limit);
        emit::set_host_max_wave(if self.wave32 { 32 } else { 64 });
        emit::set_host_nvidia(self.nvidia);
        emit::set_host_native_fp16(self.fp16);
        if self.native16 > 0 {
            crate::host::tell_native_16bit(self.native16 == 2);
        }
    }
}

/// The facts a child was told; unset in the game.
static TOLD: OnceLock<Facts> = OnceLock::new();

/// Whether this process is a child: it has been told the card's facts, and makes no device.
pub(crate) fn is_child() -> bool {
    TOLD.get().is_some()
}

/// In a child: the driver's number and whether the card is a Blackwell, as the game knows them.
pub(crate) fn told_nvidia() -> Option<(Option<u32>, bool)> {
    TOLD.get().map(|f| ((f.driver != 0).then_some(f.driver), f.blackwell))
}

const STAGES: [&str; 4] = ["vertex", "pixel", "compute", "mesh"];

/// A program to translate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Ask {
    stage: &'static str,
    /// The targets' rounding of a pixel program (`LARP_EXPORT_HALF`): (cut, half).
    rounding: (u8, u8),
    /// A pipeline of it binds the translation through the lists: that one too.
    lists: bool,
    container: Vec<u8>,
}

/// A program's code, each translation as the shader cache writes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Made {
    /// A replacement's code stands in the translation's place.
    replaced: bool,
    /// That replacement picks structures from the view heap.
    heap: bool,
    plain: Vec<u8>,
    lists: Option<Vec<u8>>,
}

const ASKED: &[u8; 8] = b"VFALTQ1\0";
const ANSWERED: &[u8; 8] = b"VFALTA1\0";

fn put(o: &mut Vec<u8>, v: &[u8]) {
    o.extend((v.len() as u32).to_le_bytes());
    o.extend(v);
}
/// A file ends with the digest of what is before it.
fn sealed(mut o: Vec<u8>) -> Vec<u8> {
    let end = *blake3::hash(&o).as_bytes();
    o.extend(end);
    o
}

struct In<'a>(&'a [u8]);
impl<'a> In<'a> {
    fn of(bytes: &'a [u8], magic: &[u8; 8]) -> Option<In<'a>> {
        let (body, end) = bytes.split_at_checked(bytes.len().checked_sub(32)?)?;
        (blake3::hash(body).as_bytes() == end).then_some(())?;
        Some(In(body.strip_prefix(magic)?))
    }
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (v, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(v)
    }
    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|v| v[0])
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn bytes(&mut self) -> Option<&'a [u8]> {
        let n = self.u32()? as usize;
        self.take(n)
    }
}

fn write_ask(f: &Facts, asks: &[Ask]) -> Vec<u8> {
    let mut o = ASKED.to_vec();
    for v in [f.view_limit, f.title_limit, f.driver, asks.len() as u32] {
        o.extend(v.to_le_bytes());
    }
    o.extend([u8::from(f.wave32), u8::from(f.nvidia), u8::from(f.fp16), u8::from(f.blackwell), f.native16]);
    for a in asks {
        let stage = STAGES.iter().position(|s| *s == a.stage).unwrap_or(STAGES.len());
        o.extend([stage as u8, a.rounding.0, a.rounding.1, u8::from(a.lists)]);
        put(&mut o, &a.container);
    }
    sealed(o)
}

fn read_ask(bytes: &[u8]) -> Option<(Facts, Vec<Ask>)> {
    let mut i = In::of(bytes, ASKED)?;
    let (view_limit, title_limit, driver, n) = (i.u32()?, i.u32()?, i.u32()?, i.u32()?);
    let (wave32, nvidia, fp16, blackwell) = (i.u8()? == 1, i.u8()? == 1, i.u8()? == 1, i.u8()? == 1);
    let facts = Facts { view_limit, title_limit, wave32, nvidia, fp16, native16: i.u8()?, driver, blackwell };
    let mut asks = Vec::new();
    for _ in 0..n {
        let stage = STAGES.get(usize::from(i.u8()?))?;
        asks.push(Ask { stage, rounding: (i.u8()?, i.u8()?), lists: i.u8()? == 1, container: i.bytes()?.to_vec() });
    }
    i.0.is_empty().then_some((facts, asks))
}

fn write_answer(made: &[Result<Made, String>]) -> Vec<u8> {
    let mut o = ANSWERED.to_vec();
    o.extend((made.len() as u32).to_le_bytes());
    for m in made {
        match m {
            Ok(m) => {
                o.push(1 | u8::from(m.replaced) << 1 | u8::from(m.heap) << 2 | u8::from(m.lists.is_some()) << 3);
                put(&mut o, &m.plain);
                if let Some(l) = &m.lists {
                    put(&mut o, l);
                }
            }
            Err(why) => {
                o.push(0);
                put(&mut o, why.as_bytes());
            }
        }
    }
    sealed(o)
}

fn read_answer(bytes: &[u8]) -> Option<Vec<Result<Made, String>>> {
    let mut i = In::of(bytes, ANSWERED)?;
    let mut made = Vec::new();
    for _ in 0..i.u32()? {
        let bits = i.u8()?;
        let first = i.bytes()?.to_vec();
        made.push(if bits & 1 == 0 {
            Err(String::from_utf8_lossy(&first).into_owned())
        } else {
            let lists = if bits & 8 != 0 { Some(i.bytes()?.to_vec()) } else { None };
            Ok(Made { replaced: bits & 2 != 0, heap: bits & 4 != 0, plain: first, lists })
        });
    }
    i.0.is_empty().then_some(made)
}

/// The code this process has, or makes, for a shader.
fn forms(s: &Shader, lists: bool) -> Result<Made, String> {
    let t = s.translated().ok_or("it does not translate")?;
    let lists = match lists {
        true => Some(form_bytes(s.lists_translated().ok_or("it does not translate through the lists")?)),
        false => None,
    };
    Ok(Made { replaced: t.replaced, heap: crate::shader_replace::heap_structures(&s.hash), plain: form_bytes(t), lists })
}

/// A translation as the shader cache writes it, its code in it (also where [`pipeline::code`] let it go).
fn form_bytes(t: &pipeline::Translated) -> Vec<u8> {
    let mut host = t.host.clone();
    host.dxil = t.dxil().to_vec();
    crate::shader_cache::to_bytes(&host)
}

/// `form-alt <folder>`: the child. Reads `ask` there, translates with this process's switches and
/// no kept translation, writes `answer`; says what it did.
pub fn child(dir: &Path, jobs: usize) -> Result<String, String> {
    let began = Instant::now();
    let at = dir.join("ask");
    let bytes = std::fs::read(&at).map_err(|e| format!("{}: {e}", at.display()))?;
    let (facts, asks) = read_ask(&bytes).ok_or_else(|| format!("{}: not a list of programs, or cut short", at.display()))?;
    if *TOLD.get_or_init(|| facts) != facts {
        return Err("this process was told another card's facts before".to_owned());
    }
    facts.tell();
    let made = translate_all(&asks, jobs);
    let (part, whole) = (dir.join("answer.part"), dir.join("answer"));
    std::fs::write(&part, write_answer(&made))
        .and_then(|()| std::fs::rename(&part, &whole))
        .map_err(|e| format!("{}: {e}", whole.display()))?;
    let bad = made.iter().filter(|m| m.is_err()).count();
    Ok(format!("{} programs translated, {bad} not, with {jobs} threads in {:.1} s", made.len() - bad, began.elapsed().as_secs_f64()))
}

fn translate_all(asks: &[Ask], jobs: usize) -> Vec<Result<Made, String>> {
    let next = AtomicU64::new(0);
    let made: Vec<OnceLock<Result<Made, String>>> = asks.iter().map(|_| OnceLock::new()).collect();
    let work = || {
        while let i = next.fetch_add(1, Ordering::Relaxed) as usize
            && let Some(a) = asks.get(i)
        {
            let one = std::panic::catch_unwind(|| translate_one(a));
            let _ = made[i].set(one.unwrap_or_else(|_| Err("the translator panicked".to_owned())));
        }
    };
    std::thread::scope(|s| {
        for _ in 0..jobs.clamp(1, asks.len().max(1)) {
            let _ = thread().spawn_scoped(s, work);
        }
    });
    made.into_iter().map(|m| m.into_inner().unwrap_or_else(|| Err("not reached".to_owned()))).collect()
}

/// A thread with the stack of a pipeline worker, which the translator's recursion needs.
fn thread() -> std::thread::Builder {
    let b = std::thread::Builder::new().name("larp-form-alt".to_owned());
    match make::worker_stack() {
        Some(stack) => b.stack_size(stack),
        None => b,
    }
}

fn translate_one(a: &Ask) -> Result<Made, String> {
    let base = pipeline::shader(a.stage, &a.container);
    let rounding = ExportRounding { cut: a.rounding.0, half: a.rounding.1 };
    let s = if rounding.is_none() { base } else { pipeline::rounded_shader(&base, rounding).ok_or("it has no rounded form here")? };
    forms(&s, a.lists)
}

// ---------------------------------------------------------------------------------------------
// The child's start and end
// ---------------------------------------------------------------------------------------------

/// The child's command: this executable (tests: the test binary, at the test that is the child).
fn command(dir: &Path) -> std::io::Result<std::process::Command> {
    let mut c = std::process::Command::new(std::env::current_exe()?);
    if cfg!(test) {
        c.args(["--exact", "formalt::tests::the_child_itself", "--test-threads=1"]).env("TEST_FORM_ALT_CHILD", dir);
    } else {
        c.arg("form-alt").arg(dir);
    }
    Ok(c)
}

/// A child, ended with its handle.
struct Running(std::process::Child);
impl Drop for Running {
    fn drop(&mut self) {
        if matches!(self.0.try_wait(), Ok(None)) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

/// Has a child with `change` translate `asks`; `dir` is its folder.
fn translated_by_a_child(dir: &Path, facts: &Facts, asks: &[Ask], change: &[(String, String)]) -> Result<Vec<Result<Made, String>>, String> {
    use std::os::windows::process::CommandExt;
    let io = |e: std::io::Error| format!("{}: {e}", dir.display());
    std::fs::create_dir_all(dir).map_err(io)?;
    std::fs::write(dir.join("ask"), write_ask(facts, asks)).map_err(io)?;
    let log = std::fs::File::create(dir.join("log.txt")).map_err(io)?;
    let mut c = command(dir).map_err(io)?;
    c.stdin(std::process::Stdio::null()).stdout(log.try_clone().map_err(io)?).stderr(log);
    for (name, value) in change {
        c.env(name, value);
        // (a `VIR_` name the launcher set is copied over its `LARP_` one at the start)
        if let Some(rest) = name.strip_prefix("LARP_") {
            c.env_remove(format!("VIR_{rest}"));
        }
    }
    // It must not write where the game writes.
    c.env_remove("LARP_SHADER_SAVE").env_remove("LARP_FORM_ALT");
    // CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS
    c.creation_flags(0x0800_0000 | 0x0000_4000);
    let mut child = Running(c.spawn().map_err(io)?);
    let began = Instant::now();
    let status = loop {
        match child.0.try_wait().map_err(io)? {
            Some(status) => break status,
            None if began.elapsed() > PATIENCE => return Err(format!("the child was not done in {} s and was ended", PATIENCE.as_secs())),
            None => std::thread::sleep(Duration::from_millis(50)),
        }
    };
    let answer = std::fs::read(dir.join("answer")).ok().filter(|_| status.success());
    let Some(answer) = answer else {
        let log = std::fs::read_to_string(dir.join("log.txt")).unwrap_or_default();
        let lines: Vec<&str> = log.lines().collect();
        return Err(format!("the child ended with {status}: {}", lines[lines.len().saturating_sub(4)..].join(" / ")));
    };
    read_answer(&answer).filter(|m| m.len() == asks.len()).ok_or_else(|| "the child's answer is cut short".to_owned())
}

// ---------------------------------------------------------------------------------------------
// Prepare
// ---------------------------------------------------------------------------------------------

/// A program of the scene: the shader its pipelines bind (a rounded one where they round).
struct Program {
    shader: Arc<Shader>,
    lists: bool,
    /// Whether it may have a second form: not native code, not another program's fallback.
    can: bool,
}

/// A pipeline of the scene.
struct Pipe {
    base: &'static Arc<Pending>,
    p: &'static HostPipeline,
    binds: u64,
    /// Its stages' programs, by number.
    programs: Vec<usize>,
}

/// What a set came to.
#[derive(Default)]
struct Outcome {
    /// Its programs in the scene; those it changes; those the child refused, and why the first was.
    programs: usize,
    changed: usize,
    failed: usize,
    why: Option<String>,
    /// The changed ones' code before and after, in bytes.
    code: [u64; 2],
    /// Second pipelines made; refused or not in time; left out by the cap.
    made: usize,
    refused: usize,
    left: usize,
    /// The pipelines it changes.
    pipes: Vec<usize>,
}

/// What `prepare` made.
struct Forms {
    said: String,
    /// Every pipeline seen; by set, what those it changes bind.
    seen: Vec<usize>,
    sets: Vec<Table>,
    picks: BTreeMap<String, &'static Pick>,
}

enum Stand {
    Idle,
    Preparing(String),
    Failed(String),
    Ready(Forms),
}
static STAND: Mutex<Stand> = Mutex::new(Stand::Idle);
fn stand() -> std::sync::MutexGuard<'static, Stand> {
    STAND.lock().unwrap_or_else(|e| e.into_inner())
}
fn step(what: String) {
    tracing::info!("form alt: {what}");
    *stand() = Stand::Preparing(what);
}

/// The pipelines bound during [`LOOK`] and their programs, and how many the mesh prepass draws.
fn look() -> (Vec<Pipe>, Vec<Program>, usize) {
    *SEEN.lock().unwrap_or_else(|e| e.into_inner()) = Some(HashMap::default());
    MODE.store(LOOKING, Ordering::Release);
    std::thread::sleep(LOOK);
    MODE.store(OFF, Ordering::Release);
    let seen = SEEN.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let prepass = seen.values().filter(|s| s.prepass > 0).count();
    let (mut pipes, mut programs): (Vec<Pipe>, Vec<Program>) = (Vec::new(), Vec::new());
    let mut number: HashMap<usize, usize> = HashMap::new();
    for (key, s) in seen {
        // Kept for the run: the tables hold its pipeline's address, and the title may release it.
        let base: &'static Arc<Pending> = Box::leak(Box::new(s.base));
        let Some(p) = make::peek(base).filter(|p| std::ptr::from_ref(*p) as usize == key && s.binds > 0) else { continue };
        let of = p.stages.iter().map(|stage| {
            let n = *number.entry(Arc::as_ptr(&stage.shader) as usize).or_insert_with(|| {
                let s = &stage.shader;
                let can = s.hash.len() == 16
                    && STAGES.contains(&s.stage)
                    && !s.container.is_empty()
                    && s.translated().is_some_and(|t| !crate::native::takes(&s.hash, s.stage, &t.host));
                programs.push(Program { shader: s.clone(), lists: false, can });
                programs.len() - 1
            });
            programs[n].lists |= stage.lists;
            programs[n].can &= !stage.fallback && !stage.quad;
            n
        });
        pipes.push(Pipe { base, p, binds: s.binds, programs: of.collect() });
    }
    // (the map's order is the addresses', another one in every launch)
    pipes.sort_by(|a, b| b.binds.cmp(&a.binds).then_with(|| a.base.key().cmp(b.base.key())));
    (pipes, programs, prepass)
}

/// The folder of this process's children; taken away when `prepare` is done with them.
struct Folder(PathBuf);
impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn prepare(sets: &[Set]) -> Result<Forms, String> {
    let began = Instant::now();
    if make::lets_idle_go() {
        return Err("LARP_RAM_PIPELINE_IDLE lets go pipelines no draw asked for: the forms not picked would be some".to_owned());
    }
    step(format!("looking for {} s at what the scene binds", LOOK.as_secs()));
    let (pipes, programs, prepass) = look();
    if pipes.is_empty() {
        return Err("nothing was bound while it looked: the world is not drawn".to_owned());
    }
    let place = |s: &Set, n: usize| s.programs.place(&programs[n].shader.hash, programs[n].shader.stage);
    let of_set = |s: &Set| (0..programs.len()).filter(|&n| programs[n].can && place(s, n).is_some()).collect::<Vec<usize>>();
    let of_set: Vec<Vec<usize>> = sets.iter().map(of_set).collect();
    let mut asked: Vec<usize> = of_set.concat();
    asked.sort_unstable();
    asked.dedup();
    if asked.is_empty() {
        return Err(format!("none of the sets' programs is among the {} the scene binds", programs.len()));
    }
    let ask = |n: &usize| {
        let p = &programs[*n];
        Ask { stage: p.shader.stage, rounding: (p.shader.rounding.cut, p.shader.rounding.half), lists: p.lists, container: p.shader.container.get().to_vec() }
    };
    let (facts, folder) = (Facts::here(), Folder(std::env::temp_dir().join(format!("vir-form-alt-{}", std::process::id()))));

    // This process's own code, and the same from a child with nothing changed.
    step(format!("{} pipelines of {} programs bound; the control: {} programs translated again, nothing changed", pipes.len(), programs.len(), asked.len()));
    let own: HashMap<usize, Made> = asked.iter().filter_map(|&n| Some((n, forms(&programs[n].shader, programs[n].lists).ok()?))).collect();
    let again = translated_by_a_child(&folder.0.join("control"), &facts, &asked.iter().map(ask).collect::<Vec<_>>(), &[])
        .map_err(|e| format!("the control: {e}"))?;
    let back: HashSet<usize> = asked.iter().zip(&again).filter(|(n, made)| made.as_ref().ok().is_some_and(|m| own.get(n) == Some(m))).map(|(n, _)| *n).collect();
    let strange: Vec<&str> = asked.iter().filter(|n| !back.contains(n)).map(|&n| programs[n].shader.hash.as_str()).collect();
    tracing::info!(
        "form alt: the control: {} of {} programs came back as this process has them; left out of every set: {}",
        back.len(),
        asked.len(),
        if strange.is_empty() { "none".to_owned() } else { strange[..strange.len().min(24)].join(" ") }
    );
    if back.len() * 10 < asked.len() * 9 {
        return Err(format!("the control: only {} of {} programs came back as this process has them", back.len(), asked.len()));
    }

    // Each set's code.
    let (mut outcome, mut second): (Vec<Outcome>, Vec<HashMap<usize, Arc<Shader>>>) = (Vec::new(), Vec::new());
    for (i, set) in sets.iter().enumerate() {
        step(format!("set {} of {}: {} ({})", i + 1, sets.len(), set.name, set.said()));
        let of: Vec<usize> = of_set[i].iter().copied().filter(|n| back.contains(n)).collect();
        let (mut o, mut changed) = (Outcome { programs: of.len(), ..Default::default() }, HashMap::new());
        let made = match of.is_empty() {
            true => Ok(Vec::new()),
            false => translated_by_a_child(&folder.0.join(&set.name), &facts, &of.iter().map(ask).collect::<Vec<_>>(), &set.change),
        };
        // (a child that failed as a whole failed each of them)
        let made = made.unwrap_or_else(|why| of.iter().map(|_| Err(why.clone())).collect());
        for (n, made) in of.into_iter().zip(made) {
            match second_of(&programs[n].shader, &own[&n], made) {
                Ok(None) => {}
                Ok(Some((shader, code))) => {
                    o.code = [o.code[0] + code[0], o.code[1] + code[1]];
                    changed.insert(n, shader);
                }
                Err(why) => {
                    o.failed += 1;
                    o.why.get_or_insert(format!("{}: {why}", programs[n].shader.hash));
                }
            }
        }
        o.changed = changed.len();
        o.pipes = (0..pipes.len()).filter(|&k| pipes[k].programs.iter().any(|n| changed.contains_key(n))).collect();
        let first = |k: usize| pipes[k].programs.iter().filter(|n| changed.contains_key(n)).filter_map(|&n| place(set, n)).min();
        o.pipes.sort_by_key(|&k| (first(k), k));
        outcome.push(o);
        second.push(changed);
    }
    drop(folder);

    // The pipelines.
    let key = |set: usize, k: usize| form_key(&pipes[k], &second[set]);
    let (chosen, left) = share(&outcome.iter().map(|o| o.pipes.as_slice()).collect::<Vec<_>>(), most(), key);
    let memory = || [crate::host::private_bytes(), crate::host::host_if_initialized().and_then(|h| h.video_memory()).map_or(0, |m| m[1])];
    let before = memory();
    let mut made: HashMap<String, &'static Arc<Pending>> = HashMap::new();
    for (&(set, k), key) in &chosen {
        made.entry(key.clone()).or_insert_with(|| {
            let swap = |s: &Shader| pipes[k].programs.iter().filter_map(|n| second[set].get(n)).find(|v| v.stage == s.stage && v.hash == s.hash).cloned();
            Box::leak(Box::new(Arc::new(Pending::form_of(pipes[k].base, key.clone(), swap))))
        });
    }
    step(format!("{} second pipelines being made", made.len()));
    make_all(made.values().copied().collect());
    let after = memory();
    let mut tables: Vec<Table> = vec![HashMap::default(); sets.len()];
    for (set, o) in outcome.iter_mut().enumerate() {
        o.left = left[set];
        for &k in &o.pipes {
            let form = match chosen.get(&(set, k)).map(|key| make::peek(made[key]).filter(|v| drop_in(pipes[k].p, v))) {
                Some(Some(v)) => Form::Second(v, set as u8),
                Some(None) => {
                    o.refused += 1;
                    Form::Lost
                }
                None => Form::Lost,
            };
            o.made += usize::from(matches!(form, Form::Second(..)));
            tables[set].insert(std::ptr::from_ref(pipes[k].p) as usize, form);
        }
    }
    let spec_left = crate::spec::settle(Duration::from_secs(120));
    for line in sets.iter().zip(&outcome).map(|(s, o)| set_line(s, o)).chain(shared_lines(sets, &outcome, &pipes, &programs)) {
        tracing::info!("form alt: {line}");
    }
    let mb = |bytes: f64| bytes / f64::from(1u32 << 20);
    let said = format!(
        "bench pose: forms ready: {} sets, {} second pipelines made of {} asked for (cap {}), their code {:.1} MB; private memory {:+.0} MB, card memory {:+.0} MB \
         while they were made; {} pipelines bound, {prepass} of them by the mesh prepass, which keeps its own forms; LARP_SPEC variants still on the way: {spec_left}; {:.0} s in all",
        sets.len(),
        made.values().filter(|p| make::peek(p).is_some()).count(),
        made.len(),
        most(),
        mb(outcome.iter().map(|o| o.code[1]).sum::<u64>() as f64),
        mb(after[0] as f64 - before[0] as f64),
        mb(after[1] as f64 - before[1] as f64),
        pipes.len(),
        began.elapsed().as_secs_f64()
    );
    Ok(Forms { said, seen: pipes.iter().map(|x| std::ptr::from_ref(x.p) as usize).collect(), sets: tables, picks: BTreeMap::new() })
}

/// The second form of `shader` from what the child made, and both codes' bytes; `None`: the same code.
fn second_of(shader: &Arc<Shader>, own: &Made, made: Result<Made, String>) -> Result<Option<(Arc<Shader>, [u64; 2])>, String> {
    let made = made?;
    if made == *own {
        return Ok(None);
    }
    if made.heap != own.heap {
        return Err("its replacement finds its structures another way".to_owned());
    }
    let read = |b: &[u8]| crate::shader_cache::from_bytes(b).ok_or("its code does not read back");
    let (had, host) = (read(&own.plain)?, read(&made.plain)?);
    let lists = made.lists.as_deref().map(read).transpose()?;
    let code = [had.dxil.len() as u64, host.dxil.len() as u64];
    let shader = pipeline::form_shader(shader, host, lists, made.replaced).ok_or("its own form is gone")?;
    Ok(Some((shader, code)))
}

/// The key of a pipeline's second form under a set: its own, and the code of what is swapped (two
/// sets that make the same of it share the pipeline).
fn form_key(pipe: &Pipe, second: &HashMap<usize, Arc<Shader>>) -> String {
    let mut hash = blake3::Hasher::new();
    hash.update(b"FORM-ALT-1");
    hash.update(pipe.base.key().as_bytes());
    for n in &pipe.programs {
        let code = second.get(n).and_then(|s| s.translated()).map(|t| blake3::hash(&form_bytes(t)));
        hash.update(code.as_ref().map_or(&[0; 32], |c| c.as_bytes()));
    }
    hash.finalize().to_hex()[..32].to_owned()
}

/// Whether `v` is drawn with as `p` is.
fn drop_in(p: &HostPipeline, v: &HostPipeline) -> bool {
    (p.compute, p.mesh, p.rects, p.slots, p.samples, p.sample_mask, p.stages.len()) == (v.compute, v.mesh, v.rects, v.slots, v.samples, v.sample_mask, v.stages.len())
}

/// Deals out the sets' pipelines, each set's in its order and the sets in turn, until there are
/// `most` different ones by `key`: the chosen (set, pipeline) with their keys, and how many of each
/// set's are left out.
fn share(order: &[&[usize]], most: usize, key: impl Fn(usize, usize) -> String) -> (HashMap<(usize, usize), String>, Vec<usize>) {
    let (mut chosen, mut left, mut keys) = (HashMap::new(), vec![0; order.len()], HashSet::new());
    for turn in 0..order.iter().map(|o| o.len()).max().unwrap_or(0) {
        for (set, of) in order.iter().enumerate() {
            let Some(&k) = of.get(turn) else { continue };
            let key = key(set, k);
            if keys.len() < most || keys.contains(&key) {
                keys.insert(key.clone());
                chosen.insert((set, k), key);
            } else {
                left[set] += 1;
            }
        }
    }
    (chosen, left)
}

/// Has the workers make them, [`AT_ONCE`] at a time.
fn make_all(mut waiting: Vec<&'static Arc<Pending>>) {
    let began = Instant::now();
    while !waiting.is_empty() && began.elapsed() < PATIENCE {
        for p in waiting.iter().take(AT_ONCE) {
            let _ = make::ready_prepass(p);
        }
        std::thread::sleep(Duration::from_millis(20));
        waiting.retain(|p| !p.has_answer());
    }
    if !waiting.is_empty() {
        tracing::warn!("form alt: {} second pipelines not made in {} s", waiting.len(), PATIENCE.as_secs());
    }
}

fn set_line(set: &Set, o: &Outcome) -> String {
    format!(
        "set {} ({}): {} of its programs are bound, {} changed, {} refused; {} second pipelines, {} refused, {} past the cap; code {:.0} -> {:.0} kB{}{}",
        set.name,
        set.said(),
        o.programs,
        o.changed,
        o.failed,
        o.made,
        o.refused,
        o.left,
        o.code[0] as f64 / 1024.0,
        o.code[1] as f64 / 1024.0,
        if o.made == 0 { "; NOTHING TO MEASURE" } else { "" },
        o.why.as_ref().map(|w| format!("; {w}")).unwrap_or_default()
    )
}

/// A line for each two sets that change the same pipelines (picked together, the first named wins
/// there), `LARP_SPEC`'s programs as a set of their own.
fn shared_lines(sets: &[Set], outcome: &[Outcome], pipes: &[Pipe], programs: &[Program]) -> Vec<String> {
    let spec = (0..pipes.len()).filter(|&k| pipes[k].programs.iter().any(|&n| crate::spec::listed(&programs[n].shader.hash).is_some()));
    let mut all: Vec<(&str, HashSet<usize>)> = sets.iter().zip(outcome).map(|(s, o)| (s.name.as_str(), o.pipes.iter().copied().collect())).collect();
    all.push(("spec", spec.collect()));
    let mut lines = Vec::new();
    for (i, (a, of_a)) in all.iter().enumerate() {
        for (b, of_b) in &all[i + 1..] {
            let n = of_a.intersection(of_b).count();
            if n > 0 {
                lines.push(format!("shared: {a} {b} {n} pipelines"));
            }
        }
    }
    lines
}

// ---------------------------------------------------------------------------------------------
// The control port
// ---------------------------------------------------------------------------------------------

/// What each pipeline seen binds with `picked` sets: the first that changes it.
fn table(seen: &[usize], sets: &[Table], picked: &[usize]) -> Table {
    seen.iter().map(|key| (*key, picked.iter().find_map(|&s| sets[s].get(key).copied()).unwrap_or(Form::Own))).collect()
}

/// The sets `value` names, by number, and whether it names `spec`.
fn picked(value: &str, plan: &[Set]) -> Result<(Vec<usize>, bool), String> {
    let (mut of, mut spec) = (Vec::new(), false);
    for name in value.split('+').filter(|_| value != "own") {
        if name == "spec" {
            spec = true;
            continue;
        }
        let names = || plan.iter().map(|s| s.name.as_str()).collect::<Vec<_>>().join(", ");
        let n = plan.iter().position(|s| s.name == name).ok_or_else(|| format!("form_alt: no set {name:?}: prepare, state, off, own, spec, {}", names()))?;
        if !of.contains(&n) {
            of.push(n);
        }
    }
    if spec && !crate::spec::enabled() {
        return Err("form_alt: spec needs LARP_SPEC=<programs> at the start".to_owned());
    }
    Ok((of, spec))
}

fn pick(pick: &'static Pick) {
    crate::spec::pick(pick.spec);
    NOW.store(std::ptr::from_ref(pick).cast_mut(), Ordering::Release);
    MODE.store(PICKED, Ordering::Release);
}

/// `set_switch form_alt <value>` (the values: this module's lines): what it was, is now, and when
/// that takes effect.
pub fn set_live(value: &str) -> Result<(String, String, String), String> {
    let plan = plan().ok_or("form_alt: no second forms in this launch: start it with LARP_FORM_ALT=<plan file>")?;
    let value = value.trim().to_ascii_lowercase();
    let was = now().filter(|_| MODE.load(Ordering::Relaxed) == PICKED).map_or("off", |p| p.name.as_str()).to_owned();
    let mut at = stand();
    match value.as_str() {
        "state" => {
            let said = match &*at {
                Stand::Idle => "not prepared".to_owned(),
                Stand::Preparing(what) => format!("preparing: {what}"),
                Stand::Failed(why) => format!("failed: {why}"),
                Stand::Ready(forms) => format!("ready: {}", forms.said),
            };
            Ok((was.clone(), was, said))
        }
        "prepare" => {
            if let Stand::Preparing(_) | Stand::Ready(_) = &*at {
                return Err("form_alt: prepared already, or on the way: `state` says".to_owned());
            }
            let work = || {
                let end = match std::panic::catch_unwind(|| prepare(plan)).unwrap_or_else(|_| Err("it panicked".to_owned())) {
                    Ok(forms) => {
                        tracing::info!("form alt: {}", forms.said);
                        Stand::Ready(forms)
                    }
                    Err(why) => {
                        tracing::error!("form alt: NOT READY: {why}");
                        Stand::Failed(why)
                    }
                };
                *stand() = end;
            };
            thread().spawn(work).map_err(|e| format!("form_alt: no thread: {e}"))?;
            *at = Stand::Preparing("starting".to_owned());
            Ok((was.clone(), was, "`state` says when it is ready".to_owned()))
        }
        "off" => {
            MODE.store(OFF, Ordering::Release);
            crate::spec::pick(true);
            Ok((was, value, "the next bind".to_owned()))
        }
        _ => {
            let (sets, spec) = picked(&value, plan)?;
            let forms = match &mut *at {
                Stand::Ready(forms) => forms,
                Stand::Failed(why) => return Err(format!("form_alt: not ready: {why}")),
                _ => return Err("form_alt: not ready: `prepare` first, then wait for `state`".to_owned()),
            };
            if !forms.picks.contains_key(&value) {
                if forms.picks.len() >= MOST_PICKS {
                    return Err(format!("form_alt: more than {MOST_PICKS} different picks in one launch"));
                }
                let new = Pick {
                    name: value.clone(),
                    at: table(&forms.seen, &forms.sets, &sets),
                    listed: Programs {
                        list: sets.iter().flat_map(|&s| plan[s].programs.list.iter().cloned()).collect(),
                        stages: sets.iter().fold(0, |all, &s| all | plan[s].programs.stages),
                    },
                    spec,
                    counts: [const { AtomicU64::new(0) }; KINDS],
                };
                forms.picks.insert(value.clone(), Box::leak(Box::new(new)));
            }
            pick(forms.picks[&value]);
            Ok((was, value, "the next bind".to_owned()))
        }
    }
}

#[cfg(test)]
mod tests;
