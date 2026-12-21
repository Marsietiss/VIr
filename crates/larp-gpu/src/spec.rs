//! DC-SPEC-1: shader specialization keyed to PROVEN runtime invariants.
//!
//! A console program carries branches for material / lighting / layout
//! configurations a given pipeline and binding never take. When a user-data
//! dword (the title's root constants) holds ONE value across the draws of a
//! pipeline, a variant of the program with that dword folded to a constant
//! lets the clean-up passes (`larp_shader` opt.rs FOLD/FACTS/DEAD) remove the
//! dead paths and shorten register lifetimes — the card is latency/occupancy
//! bound (LARP-RQ-CARD-1), so fewer live registers and fewer taken branches is
//! the lever, not fewer instructions for their own sake.
//!
//! Correctness is the GUARD, not the census: a hash match alone is not
//! equivalence. The variant is used only while every folded dword's bound
//! value equals the folded value, checked every draw against the title's root
//! words; the moment one differs the variant is poisoned and the general
//! translated program runs (counted per frame). The folded dwords stay in the
//! variant's user-data list, so it binds under the same root signature.
//!
//! Switches (launch, default off = the old path byte-identical):
//! - `LARP_SPEC=<hash>+<hash>...`: specialize those programs (8 to 16 digits of
//!   each hash; any pipeline that binds one, its first listed stage). `0`/unset:
//!   off. A variant compiles OFF the frame on the pipeline workers (`make`); the
//!   general program runs until it is ready. With `LARP_FORM_ALT` the control port
//!   turns the variants on and off in play (`crate::formalt`: `spec`, `own`).
//! - `LARP_SPEC_CENSUS=1`: observe, for every program seen, which inputs are
//!   invariant per pipeline over the run (root-constant dwords, constant-buffer
//!   words, descriptor/resource classes, dispatch/draw shapes), how often they
//!   change, and print the breakdown. Every input observed lands in exactly one
//!   bucket; `unaccounted` is 0. A positive control (a word seen to change) is
//!   reported so a vacuous "all invariant" is visible.
//!
//! Admission (CONDUCTOR): every draw of a pipeline that binds a selected
//! program is a candidate and lands in one of [`BUCKETS`], printed with their sum
//! and by program every [`SAY_FRAMES`] frames.
//!
//! PRIVATE: no push, no posting. The census and the variant are research
//! instruments; nothing here changes a title-visible rule (the guard keeps the
//! bound value's meaning, kit xbox-one-gpu-overview "Constants": user data holds
//! one value per wave, which the variant asserts only while it equals it).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use larp_shader::RootType;
use larp_shader::emit::UserData;

use crate::pipeline::{self, host::HostPipeline, make, Shader};

/// Draws of one pipeline observed before a dword is called invariant, and the
/// most dwords folded into one variant (the guard's per-draw cost is one root
/// word read + compare each; 8 keeps it nanoseconds).
const LEARN_DRAWS: u32 = 64;
const MAX_FACTS: usize = 8;
/// Constant-buffer dwords sampled per view per draw (the rest counted as cut).
const CB_SAMPLE: u32 = 64;

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// The most programs `LARP_SPEC` takes.
const MOST_PROGRAMS: usize = 32;

/// `LARP_SPEC`'s programs; what names none is said and left out.
fn programs_of(value: &str) -> Vec<String> {
    if matches!(value.trim().to_ascii_lowercase().as_str(), "" | "0" | "off" | "false") {
        return Vec::new();
    }
    let mut list = Vec::new();
    for word in value.split(['+', ',', ' ']).filter(|w| !w.is_empty()) {
        match crate::formalt::hash_prefix(word) {
            Some(h) if list.len() < MOST_PROGRAMS => list.push(h),
            _ => tracing::warn!(word, "LARP_SPEC: not 8 to 16 digits of a shader hash, or past {MOST_PROGRAMS} of them: left out"),
        }
    }
    list
}

fn programs() -> &'static [String] {
    static V: OnceLock<Vec<String>> = OnceLock::new();
    V.get_or_init(|| programs_of(&std::env::var("LARP_SPEC").unwrap_or_default()))
}

/// The selected program `hash` is, by its place in `LARP_SPEC`.
pub(crate) fn listed(hash: &str) -> Option<usize> {
    programs().iter().position(|p| hash.starts_with(p.as_str()))
}

/// Whether specialization is enabled (`LARP_SPEC` names a program).
pub(crate) fn enabled() -> bool {
    !programs().is_empty()
}

/// Whether the variants are bound now; on until `crate::formalt` picks another form.
static PICKED: AtomicBool = AtomicBool::new(true);

pub(crate) fn pick(on: bool) {
    PICKED.store(on, Relaxed);
}

pub(crate) fn picked() -> bool {
    enabled() && PICKED.load(Relaxed)
}

/// Whether the census runs (`LARP_SPEC_CENSUS=1`).
pub(crate) fn census_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        let on = matches!(
            std::env::var("LARP_SPEC_CENSUS").ok().as_deref().map(str::trim),
            Some("1" | "on" | "true" | "yes")
        );
        if on {
            tracing::info!("LARP_SPEC_CENSUS: observing invariant inputs per pipeline (root constants, CB words, descriptor classes, shapes)");
        }
        on
    })
}

// ---------------------------------------------------------------------------
// Admission counters (per frame; the breakdown must close)
// ---------------------------------------------------------------------------

/// What becomes of a candidate draw. Excluded by another mechanism (`QUAD`): a
/// pixel program whose quad sample mask leaves out pixels keeps its quad-mask
/// variant (`draw::quad_pipeline`), which the spec variant (built from the
/// general base) would drop. `NONE`: nothing is invariant, or the program with
/// its facts folded is the general one, does not translate or is refused.
const BUCKETS: [&str; 7] = ["admitted", "refused-guard", "compiling", "poisoned", "learning", "excluded-quad", "no-variant"];
const ADMITTED: usize = 0;
const REFUSED: usize = 1;
const COMPILING: usize = 2;
const POISONED: usize = 3;
const LEARNING: usize = 4;
const QUAD: usize = 5;
const NONE: usize = 6;

type Counts = [AtomicU64; BUCKETS.len()];
/// By program ([`listed`]).
static COUNTS: [Counts; MOST_PROGRAMS] = [const { [const { AtomicU64::new(0) }; BUCKETS.len()] }; MOST_PROGRAMS];
const SAY_FRAMES: u64 = 100;

/// One candidate draw of program `program` classified.
fn count(program: usize, bucket: usize) {
    if let Some(c) = COUNTS.get(program) {
        c[bucket].fetch_add(1, Relaxed);
    }
}

/// The admission lines of `programs` from their counts over `frames` frames: all, then each that
/// had a candidate.
fn admission(programs: &[String], counts: &[[u64; BUCKETS.len()]], frames: u64) -> Vec<String> {
    let row = |n: &[u64; BUCKETS.len()]| {
        let parts: Vec<String> = BUCKETS.iter().zip(n).filter(|(_, n)| **n > 0).map(|(b, n)| format!("{b} {n}")).collect();
        format!("candidates {} = {}", n.iter().sum::<u64>(), parts.join(" + "))
    };
    let all = std::array::from_fn(|b| counts.iter().map(|c| c[b]).sum());
    if all.iter().sum::<u64>() == 0 {
        return Vec::new();
    }
    let each = programs.iter().zip(counts).filter(|(_, c)| c.iter().any(|n| *n > 0)).map(|(p, c)| format!("LARP_SPEC: {p}: {}", row(c)));
    std::iter::once(format!("LARP_SPEC: in {frames} frames {}", row(&all))).chain(each).collect()
}

/// The admission lines every [`SAY_FRAMES`] frames and the census report.
/// Called from the frame hook (`crate::frame`).
pub(crate) fn frame() {
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    if enabled() && (FRAMES.fetch_add(1, Relaxed) + 1) % SAY_FRAMES == 0 {
        let counts: Vec<[u64; BUCKETS.len()]> = COUNTS.iter().map(|c| std::array::from_fn(|b| c[b].swap(0, Relaxed))).collect();
        for line in admission(programs(), &counts, SAY_FRAMES) {
            tracing::info!("{line}");
        }
    }
    if census_on() {
        census_report();
    }
}

// ---------------------------------------------------------------------------
// Per-pipeline learning + guard + variant
// ---------------------------------------------------------------------------

/// One user-data dword's observation over the draws of a pipeline.
struct Word {
    slot: u8,
    dword: u32,
    first: u32,
    seen: u32,
    changes: u32,
}

#[derive(Default)]
struct Learn {
    words: HashMap<u32, Word>,
    draws: u32,
    /// [`LEARN_DRAWS`] are past: `guard` is final, and the words are read no more.
    learnt: bool,
    /// What the variant has folded, as (slot, dword, value); empty: nothing was invariant.
    guard: Vec<(u8, u32, u32)>,
    /// (`crate::pipeline::optional`: with `LARP_VARIANT_NO_WAIT` translated off the drawing thread)
    variant: Option<Arc<crate::pipeline::optional::Slot>>,
    poisoned: bool,
}

static LEARN: Mutex<Option<HashMap<usize, Learn>>> = Mutex::new(None);

/// The base pending of a title pipeline (for building its spec variant).
fn base_pending(this: usize) -> Option<Arc<make::Pending>> {
    pipeline::pending(this)
}

/// Whether every folded dword's bound value equals the folded value: the guard.
/// `read(slot, dword)` reads the title's bound root word. A single differing
/// word fails it (the variant is poisoned and the general program runs).
fn guard_holds(guard: &[(u8, u32, u32)], read: impl Fn(u8, u32) -> u32) -> bool {
    guard.iter().all(|&(slot, dword, value)| read(slot, dword) == value)
}

/// A resource kind as a small code for the census key (ResourceType carries
/// `Other(u8)`, so it is not a fieldless enum).
fn kind_code(k: larp_shader::native::ResourceType) -> u8 {
    use larp_shader::native::ResourceType::*;
    match k {
        Srv => 0,
        Sampler => 1,
        Cbv => 2,
        Uav => 3,
        Other(n) => 4u8.wrapping_add(n),
    }
}

/// Waits until every variant asked for is made or refused, at most `most`; how many are not.
pub(crate) fn settle(most: std::time::Duration) -> usize {
    use crate::pipeline::optional::State;
    let began = std::time::Instant::now();
    loop {
        let waiting = LEARN.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |m| {
            let on_the_way = |l: &&Learn| match l.variant.as_ref().map(|v| v.state()) {
                Some(State::Preparing) => true,
                Some(State::Prepared(p)) => !p.has_answer(),
                Some(State::Rejected) | None => false,
            };
            m.values().filter(on_the_way).count()
        });
        if waiting == 0 || began.elapsed() >= most {
            return waiting;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

/// One draw of a pipeline that binds the selected program: observe its
/// Constants dwords, learn the invariants, build the variant when proven, guard
/// it, and return it when admitted. `read(slot, dword)` reads the title's bound
/// root word (the same value the constants fill sends). `shader` is the base
/// stage's shared shader (stage `idx`, program `program` of [`listed`]);
/// `user_data` its translation's user-data list.
///
/// Returns the variant host pipeline when the guard passes and it is made;
/// `None` (the general program) otherwise, with the candidate counted.
pub(crate) fn step<'p>(
    this: usize,
    idx: usize,
    program: usize,
    shader: &Arc<Shader>,
    user_data: &[UserData],
    read: impl Fn(u8, u32) -> u32,
) -> Option<&'p HostPipeline> {
    let mut map = LEARN.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    let learn = map.entry(this).or_default();
    if learn.poisoned {
        count(program, POISONED);
        return None;
    }
    if !learn.learnt {
        // The foldable class: the title's root constants (RootType::Constants).
        // Table offsets and host-generated words (Other) are not the title's
        // invariant inputs and are never folded.
        let constants = || user_data.iter().filter(|u| u.root == RootType::Constants);
        learn.draws += 1;
        for u in constants() {
            let value = read(u.slot, u.dword);
            let w = learn.words.entry(u.index).or_insert_with(|| Word {
                slot: u.slot,
                dword: u.dword,
                first: value,
                seen: 0,
                changes: 0,
            });
            w.seen += 1;
            if w.first != value {
                w.changes += 1;
            }
        }
        if learn.draws < LEARN_DRAWS {
            count(program, LEARNING);
            return None;
        }
        // Prove the invariants: enough draws, every candidate seen every draw with
        // one value. A hash match is not equivalence; the guard below enforces it.
        learn.learnt = true;
        let mut facts = Vec::new();
        for u in constants() {
            if let Some(w) = learn.words.get(&u.index)
                && w.changes == 0
                && w.seen >= LEARN_DRAWS
                && facts.len() < MAX_FACTS
            {
                facts.push((u.index, w.first));
                learn.guard.push((w.slot, w.dword, w.first));
            }
        }
        tracing::info!(hash = %shader.hash, facts = ?facts, of = learn.words.len(), "LARP_SPEC: invariant inputs after {LEARN_DRAWS} draws of a pipeline");
        if !facts.is_empty() {
            // (the title's pipeline is read here, on the drawing thread)
            let (base, what) = (base_pending(this), format!("{} LARP_SPEC", shader.hash));
            let shader = shader.clone();
            let prepare = move || {
                let spec = pipeline::spec_shader(&shader, &facts)?;
                Some(make::shared(make::Pending::spec_of(&base?, idx, spec)))
            };
            learn.variant = if make::variant_no_wait() {
                Some(crate::pipeline::optional::Slot::later(what, prepare))
            } else {
                prepare().map(|p| crate::pipeline::optional::Slot::now(Some(p)))
            };
        }
    }
    // Guard: every folded dword's bound value must equal the folded value.
    if !guard_holds(&learn.guard, &read) {
        learn.poisoned = true;
        learn.variant = None;
        count(program, REFUSED);
        tracing::info!(
            hash = %shader.hash,
            "LARP_SPEC: an invariant changed, variant poisoned, general program from here"
        );
        return None;
    }
    use crate::pipeline::optional::State;
    let (bucket, ready) = match learn.variant.as_ref().map(|slot| (slot, slot.state())) {
        None | Some((_, State::Rejected)) => (NONE, None),
        Some((_, State::Preparing)) => (COMPILING, None),
        Some((slot, State::Prepared(p))) => match make::ready_variant(p) {
            Some(v) => {
                slot.adopted();
                (ADMITTED, Some(v))
            }
            None => (if p.has_answer() { NONE } else { COMPILING }, None),
        },
    };
    count(program, bucket);
    // SAFETY: the variant pending is kept in LEARN for the process
    // lifetime (never removed), so its HostPipeline outlives any draw;
    // the reference is stable as `pipeline::host_pipeline`'s is.
    ready.map(|v| unsafe { std::mem::transmute::<&HostPipeline, &'p HostPipeline>(v) })
}

/// Whether a poisoned variant exists for this pipeline (for the census/report).
pub(crate) fn is_poisoned(this: usize) -> bool {
    LEARN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&this))
        .is_some_and(|l| l.poisoned)
}

// ---------------------------------------------------------------------------
// Census (LARP_SPEC_CENSUS=1): every program seen, every input accounted
// ---------------------------------------------------------------------------

/// One input's tally over the run: observations, and how many were a change
/// from the value first seen (varying) vs the same (invariant).
#[derive(Default, Clone, Copy)]
struct Tally {
    seen: u64,
    changes: u64,
    first: u64,
    has_first: bool,
}

impl Tally {
    fn observe(&mut self, value: u64) {
        self.seen += 1;
        if !self.has_first {
            self.first = value;
            self.has_first = true;
        } else if self.first != value {
            self.changes += 1;
        }
    }
    fn invariant(&self) -> bool {
        self.seen > 0 && self.changes == 0
    }
}

/// Per program (hash) + pipeline + stage: the input classes observed.
#[derive(Default)]
struct Prog {
    /// Root-constant dwords (the foldable class), by user-data index.
    rootconst: HashMap<u32, Tally>,
    /// Table-offset / host-generated dwords (not foldable), counted as a class.
    hostwords: Tally,
    /// Constant-buffer words sampled (address, dword index).
    cb: HashMap<(u64, u32), Tally>,
    /// CB dwords past the sample cap, and views whose bytes could not be read.
    cb_cut: u64,
    cb_unreadable: u64,
    /// CB views whose address was not recovered from the title's roots.
    cb_no_address: u64,
    /// Descriptor/resource classes the stage reads (kind, slot), from its used
    /// resources: the set is stable per program; a change is a different binding.
    descriptors: HashMap<(u8, u32), Tally>,
    /// Dispatch/draw shapes: direct (x,y,z / vertices,instances) and indirect.
    shapes: Tally,
    indirect: u64,
    /// Draws/dispatches observed (the ranking proxy; card ms joins from
    /// LARP_CARD_TIMES rows in the same log).
    calls: u64,
}

static CENSUS: Mutex<Option<HashMap<(String, usize, usize), Prog>>> = Mutex::new(None);

fn with_prog<R>(hash: &str, this: usize, idx: usize, f: impl FnOnce(&mut Prog) -> R) -> R {
    let mut map = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    let p = map.entry((hash.to_owned(), this, idx)).or_default();
    f(p)
}

/// Observe a stage's user-data dwords at the constants fill: the foldable
/// root-constant class per index, and the table/host class. `values` are the
/// dwords the host sends (index-aligned). Every dword lands in one bucket.
pub(crate) fn census_constants(hash: &str, this: usize, idx: usize, user_data: &[UserData], values: &[u32]) {
    if !census_on() {
        return;
    }
    with_prog(hash, this, idx, |p| {
        p.calls += 1;
        for u in user_data {
            let Some(&v) = values.get(u.index as usize) else { continue };
            match u.root {
                RootType::Constants => {
                    p.rootconst.entry(u.index).or_default().observe(u64::from(v));
                }
                _ => {
                    // Table offsets and host words: one class, counted, not foldable.
                    p.hostwords.observe(u64::from(v));
                }
            }
        }
    });
}

/// Observe the constant-buffer words of a stage's root constant views: each
/// address sampled up to [`CB_SAMPLE`] dwords via the title's memory (the same
/// bytes the card reads when fed). Unreadable / cut / no-address are counted,
/// never silent. `addresses` are the title addresses of the stage's constant
/// views (recovered by the caller from the bound roots; empty when none).
pub(crate) fn census_cb(hash: &str, this: usize, idx: usize, addresses: &[(u64, u32)]) {
    if !census_on() {
        return;
    }
    with_prog(hash, this, idx, |p| {
        for &(address, size) in addresses {
            if address == 0 {
                p.cb_no_address += 1;
                continue;
            }
            // size 0: the engine stored none (`crate::rootsize`); sample the cap
            // anyway at the valid address (read_title checks the pages).
            let kept = if size == 0 { CB_SAMPLE * 4 } else { size.min(CB_SAMPLE * 4) };
            p.cb_cut += u64::from(size > 0 && kept < size);
            let mut buf = vec![0u8; kept as usize];
            // SAFETY: read_title checks every source page is readable and
            // returns false otherwise; a wrong address counts unreadable, it
            // cannot fault.
            if !unsafe { crate::host::read_title(address as *const u8, &mut buf) } {
                p.cb_unreadable += 1;
                continue;
            }
            for (i, chunk) in buf.chunks_exact(4).enumerate() {
                let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                p.cb.entry((address, i as u32)).or_default().observe(u64::from(v));
            }
        }
    });
}

/// Observe the descriptor/resource classes a stage reads (kind, slot) from its
/// used resources: the binding's shape, invariant per program when stable.
pub(crate) fn census_descriptors(hash: &str, this: usize, idx: usize, used: &[larp_shader::UsedResource]) {
    if !census_on() {
        return;
    }
    with_prog(hash, this, idx, |p| {
        for r in used {
            // A resource class observed once per call: its presence is the
            // descriptor set the program reads (formats/dims live in the views;
            // the class set is the stable part the census can see in release).
            p.descriptors.entry((kind_code(r.kind), u32::from(r.slot))).or_default().observe(1);
        }
    });
}

/// Observe a dispatch/draw shape. `direct`: the shape words (dispatch x,y,z or
/// draw vertices,instances,first); `indirect`: the args come from a GPU buffer
/// (counted as its own class, never read on the CPU).
pub(crate) fn census_shape(hash: &str, this: usize, idx: usize, direct: Option<[u32; 3]>, indirect: bool) {
    if !census_on() {
        return;
    }
    with_prog(hash, this, idx, |p| {
        if indirect {
            p.indirect += 1;
        } else if let Some(s) = direct {
            // Pack the three words into one observation key (the shape).
            let key = (u64::from(s[0]) << 32) | u64::from(s[1]) ^ (u64::from(s[2]) << 16);
            p.shapes.observe(key);
        }
    });
}

/// The census report: per program, each class's breakdown closing to its
/// observations (unaccounted 0), the invariant inputs, and a positive control
/// (words seen to change). Sorted by calls (the card-ms ranking joins from the
/// LARP_CARD_TIMES rows in the same log; the recipe runs both).
fn census_report() {
    let map = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = map.as_ref() else { return };
    if map.is_empty() {
        return;
    }
    // Aggregate per hash across pipelines (the report names programs).
    let mut by_hash: HashMap<&str, Vec<&Prog>> = HashMap::new();
    for ((hash, _, _), p) in map {
        by_hash.entry(hash.as_str()).or_default().push(p);
    }
    let mut rows: Vec<(&str, u64)> = by_hash
        .iter()
        .map(|(h, ps)| (*h, ps.iter().map(|p| p.calls).sum()))
        .collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1));
    let mut control_varying = 0u64;
    for (hash, calls) in rows.iter().take(30) {
        let ps = &by_hash[*hash];
        // Word counts (inv/var) and observation counts: every observation of a
        // word lands in the invariant or the varying side, so the class closes.
        let (mut rc_inv, mut rc_var, mut rc_obs, mut rc_inv_obs, mut rc_var_obs) = (0u64, 0u64, 0u64, 0u64, 0u64);
        let (mut cb_inv, mut cb_var, mut cb_obs, mut cb_inv_obs, mut cb_var_obs) = (0u64, 0u64, 0u64, 0u64, 0u64);
        let (mut cb_cut, mut cb_unread, mut cb_noaddr, mut host) = (0u64, 0u64, 0u64, 0u64);
        let (mut desc_inv, mut desc_var, mut shape_inv, mut shape_var, mut indirect) = (0u64, 0u64, 0u64, 0u64, 0u64);
        for p in ps {
            for t in p.rootconst.values() {
                rc_obs += t.seen;
                if t.invariant() {
                    rc_inv += 1;
                    rc_inv_obs += t.seen;
                } else {
                    rc_var += 1;
                    rc_var_obs += t.seen;
                }
            }
            for t in p.cb.values() {
                cb_obs += t.seen;
                if t.invariant() {
                    cb_inv += 1;
                    cb_inv_obs += t.seen;
                } else {
                    cb_var += 1;
                    cb_var_obs += t.seen;
                }
            }
            cb_cut += p.cb_cut;
            cb_unread += p.cb_unreadable;
            cb_noaddr += p.cb_no_address;
            host += p.hostwords.seen;
            for t in p.descriptors.values() {
                if t.invariant() {
                    desc_inv += 1;
                } else {
                    desc_var += 1;
                }
            }
            if p.shapes.seen > 0 {
                if p.shapes.invariant() {
                    shape_inv += 1;
                } else {
                    shape_var += 1;
                }
            }
            indirect += p.indirect;
        }
        control_varying += rc_var + cb_var + shape_var;
        // The breakdown closes: observations = invariant-side + varying-side.
        let rc_unaccounted = rc_obs as i64 - (rc_inv_obs + rc_var_obs) as i64;
        let cb_unaccounted = cb_obs as i64 - (cb_inv_obs + cb_var_obs) as i64;
        tracing::info!(
            "LARP_SPEC_CENSUS: {hash} calls {calls} | rootconst words inv {rc_inv} var {rc_var} (obs {rc_obs} = inv {rc_inv_obs} + var {rc_var_obs}, unaccounted {rc_unaccounted}) | hostwords {host} | cb words inv {cb_inv} var {cb_var} (obs {cb_obs} = inv {cb_inv_obs} + var {cb_var_obs}, unaccounted {cb_unaccounted}, cut {cb_cut}, unreadable {cb_unread}, no-address {cb_noaddr}) | descriptors inv {desc_inv} var {desc_var} | shapes inv {shape_inv} var {shape_var} indirect {indirect}"
        );
    }
    tracing::info!(
        "LARP_SPEC_CENSUS: positive control: {control_varying} inputs seen varying over the run (0 means nothing changed: suspect at a static spot; move the camera during the census)"
    );
}

/// Test access: reset the census and admission state (unit tests run side by
/// side; per-thread isolation is the caller's, these globals are process-wide).
#[cfg(test)]
pub(crate) fn reset_for_test() {
    *CENSUS.lock().unwrap_or_else(|e| e.into_inner()) = None;
    *LEARN.lock().unwrap_or_else(|e| e.into_inner()) = None;
    COUNTS.iter().flatten().for_each(|c| c.store(0, Relaxed));
}

/// A candidate draw excluded by the quad-mask mechanism (a pixel program with
/// an active quad sample mask keeps its quad variant). Counted, named.
pub(crate) fn excluded_quad(program: usize) {
    count(program, QUAD);
}

/// Test access: a program's counts, as [`BUCKETS`].
#[cfg(test)]
fn counts_for_test(program: usize) -> [u64; BUCKETS.len()] {
    std::array::from_fn(|b| COUNTS[program][b].load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The global-state tests run one at a time (they share CENSUS / LEARN /
    /// the counters; side-by-side tests would pollute each other's deltas).
    static SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn guard_catches_a_planted_change() {
        let guard = [(0u8, 0u32, 5u32), (1u8, 2u32, 9u32)];
        // The bound words equal the folded ones: the variant may run.
        assert!(guard_holds(&guard, |slot, _| if slot == 0 { 5 } else { 9 }));
        // A planted wrong invariant (slot 0's word changed): the guard fails.
        assert!(!guard_holds(&guard, |slot, _| if slot == 0 { 6 } else { 9 }));
        // Empty guard (nothing folded): trivially holds.
        assert!(guard_holds(&[], |_, _| 0));
    }

    #[test]
    fn tally_separates_invariant_from_varying() {
        let mut t = Tally::default();
        for _ in 0..64 {
            t.observe(7);
        }
        assert!(t.invariant());
        assert_eq!((t.seen, t.changes), (64, 0));
        t.observe(8); // the positive control: a word known to change
        assert!(!t.invariant());
        assert_eq!((t.seen, t.changes), (65, 1));
    }

    #[test]
    fn admission_is_said_by_program_and_adds_up() {
        let programs = ["aaaaaaaa".to_owned(), "bbbbbbbb".to_owned(), "cccccccc".to_owned()];
        let counts = [[1, 2, 3, 4, 5, 6, 7], [10, 0, 0, 0, 0, 0, 1], [0; 7]];
        let lines = admission(&programs, &counts, 100);
        assert_eq!(lines[0], "LARP_SPEC: in 100 frames candidates 39 = admitted 11 + refused-guard 2 + compiling 3 + poisoned 4 + learning 5 + excluded-quad 6 + no-variant 8");
        assert_eq!(lines[1..].iter().map(|l| l.split(" = ").next().unwrap()).collect::<Vec<_>>(), ["LARP_SPEC: aaaaaaaa: candidates 28", "LARP_SPEC: bbbbbbbb: candidates 11"]);
        assert!(admission(&programs, &[[0; 7]; 3], 100).is_empty());
    }

    #[test]
    fn the_switch_names_programs_by_their_first_digits() {
        for off in ["", "0", " off ", "false"] {
            assert!(programs_of(off).is_empty(), "{off:?}");
        }
        assert_eq!(programs_of("48E74D16+1cd9bc63aabbccdd, xyz +1234567"), ["48e74d16", "1cd9bc63aabbccdd"]);
        assert_eq!(programs_of(&vec!["48e74d16"; MOST_PROGRAMS + 3].join("+")).len(), MOST_PROGRAMS);
        // Unset: no program is one, nothing is picked.
        assert_eq!((listed("48e74d16aabbccdd"), enabled(), picked()), (None, false, false));
    }

    fn shader() -> Arc<Shader> {
        Shader::for_test("pixel", "48e74d16aabbccdd", crate::pipeline::Translated {
            host: larp_shader::emit::host::stub_ps(),
            used: Vec::new(),
            stores: false,
            stores_by_address: false,
            stores_images: false,
            threads: None,
            // (no translation to fold: no variant is made)
            replaced: true,
            replaced_by: None,
            code: None,
        }, None)
    }
    fn word(index: u32) -> UserData {
        UserData { index, root: RootType::Constants, slot: 0, dword: index }
    }

    /// A draw past the learning reads the folded words alone; one that differs stops the variant
    /// for good, whatever comes after.
    #[test]
    fn a_wrong_fact_is_met_by_the_guard_at_the_first_draw_and_for_good() {
        let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset_for_test();
        let (shader, data) = (shader(), [word(0), word(1)]);
        // Word 0 is 5 at every draw, word 1 the draw's number.
        for draw in 0..LEARN_DRAWS + 3 {
            assert!(step(0, 0, 4, &shader, &data, |_, d| if d == 0 { 5 } else { draw }).is_none());
        }
        // (the four past it: its variant on the way, then none)
        let [admitted, refused, compiling, poisoned, learning, quad, none] = counts_for_test(4);
        assert_eq!([admitted, refused, compiling + none, poisoned, learning, quad], [0, 0, 4, 0, u64::from(LEARN_DRAWS) - 1, 0]);
        assert_eq!(LEARN.lock().unwrap().as_ref().unwrap()[&0].guard, [(0, 0, 5)], "the word that changed is no fact");
        for value in [6, 5, 5] {
            assert!(step(0, 0, 4, &shader, &data, |_, d| { assert_eq!(d, 0); value }).is_none());
        }
        assert_eq!(counts_for_test(4), [0, 1, compiling, 2, learning, 0, none]);
        assert!(is_poisoned(0) && !is_poisoned(1));
        assert_eq!(settle(std::time::Duration::ZERO), 0);
        reset_for_test();
    }

    #[test]
    fn census_accounts_every_observation() {
        let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset_for_test();
        // Two root-constant dwords of one program: one invariant, one varying.
        with_prog("abc", 1, 0, |p| {
            p.calls += 3;
            for _ in 0..3 {
                p.rootconst.entry(0).or_default().observe(5);
            }
            for v in [1, 2, 3] {
                p.rootconst.entry(1).or_default().observe(v);
            }
            p.hostwords.observe(9);
        });
        let map = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        let p = &map.as_ref().unwrap()[&("abc".to_owned(), 1usize, 0usize)];
        let obs: u64 = p.rootconst.values().map(|t| t.seen).sum();
        let inv_obs: u64 = p.rootconst.values().filter(|t| t.invariant()).map(|t| t.seen).sum();
        let var_obs: u64 = p.rootconst.values().filter(|t| !t.invariant()).map(|t| t.seen).sum();
        assert_eq!(obs, 6);
        assert_eq!(obs, inv_obs + var_obs, "every observation accounted");
        assert_eq!((inv_obs, var_obs), (3, 3));
        assert_eq!(p.hostwords.seen, 1);
        drop(map);
        reset_for_test();
    }
}