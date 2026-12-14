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
//! - `LARP_SPEC=<16-hex hash>`: specialize that one program (any pipeline that
//!   binds it). `0`/unset: off. The variant compiles OFF the frame on the
//!   pipeline workers (`make`); the general program runs until it is ready.
//! - `LARP_SPEC_CENSUS=1`: observe, for every program seen, which inputs are
//!   invariant per pipeline over the run (root-constant dwords, constant-buffer
//!   words, descriptor/resource classes, dispatch/draw shapes), how often they
//!   change, and print the breakdown. Every input observed lands in exactly one
//!   bucket; `unaccounted` is 0. A positive control (a word seen to change) is
//!   reported so a vacuous "all invariant" is visible.
//!
//! Admission (CONDUCTOR): every draw of a pipeline that binds the selected
//! program is a candidate; candidates = admitted + refused-guard + compiling +
//! poisoned + learning, unaccounted 0, printed per frame.
//!
//! PRIVATE: no push, no posting. The census and the variant are research
//! instruments; nothing here changes a title-visible rule (the guard keeps the
//! bound value's meaning, kit xbox-one-gpu-overview "Constants": user data holds
//! one value per wave, which the variant asserts only while it equals it).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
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

fn spec_value() -> Option<&'static str> {
    static V: OnceLock<Option<String>> = OnceLock::new();
    V.get_or_init(|| {
        let raw = std::env::var("LARP_SPEC").ok()?;
        let v = raw.trim().to_ascii_lowercase();
        if v.is_empty() || v == "0" || v == "off" || v == "false" {
            return None;
        }
        if v.len() == 16 && v.bytes().all(|b| b.is_ascii_hexdigit()) {
            Some(v)
        } else {
            tracing::warn!(value = %raw, "LARP_SPEC: expects a 16-digit shader hash or 0, ignored");
            None
        }
    })
    .as_deref()
}

/// The selected program's hash, or `None` (off).
pub(crate) fn hash() -> Option<&'static str> {
    spec_value()
}

/// Whether specialization is enabled (`LARP_SPEC=<hash>`).
pub(crate) fn enabled() -> bool {
    hash().is_some()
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

static CANDIDATES: AtomicU64 = AtomicU64::new(0);
static ADMITTED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static COMPILING: AtomicU64 = AtomicU64::new(0);
static POISONED: AtomicU64 = AtomicU64::new(0);
static LEARNING: AtomicU64 = AtomicU64::new(0);
/// Excluded by another mechanism: a pixel program whose quad sample mask leaves
/// out pixels keeps its quad-mask variant (`draw::quad_pipeline`), which the
/// spec variant (built from the general base) would drop. Named, never silent.
static EXCLUDED: AtomicU64 = AtomicU64::new(0);

/// One candidate draw classified. `bucket`: 0 admitted, 1 refused-guard,
/// 2 compiling, 3 poisoned, 4 learning, 5 excluded-quad.
fn count(bucket: usize) {
    CANDIDATES.fetch_add(1, Relaxed);
    match bucket {
        0 => &ADMITTED,
        1 => &REFUSED,
        2 => &COMPILING,
        3 => &POISONED,
        4 => &LEARNING,
        _ => &EXCLUDED,
    }
    .fetch_add(1, Relaxed);
}

/// The per-frame admission line and census report; resets the frame counters.
/// Called from the frame hook (`crate::frame`).
pub(crate) fn frame() {
    if enabled() {
        let c = CANDIDATES.swap(0, Relaxed);
        let a = ADMITTED.swap(0, Relaxed);
        let r = REFUSED.swap(0, Relaxed);
        let m = COMPILING.swap(0, Relaxed);
        let p = POISONED.swap(0, Relaxed);
        let l = LEARNING.swap(0, Relaxed);
        let e = EXCLUDED.swap(0, Relaxed);
        if c > 0 {
            let unaccounted = c as i64 - (a + r + m + p + l + e) as i64;
            tracing::info!(
                "LARP_SPEC: candidates {c} = admitted {a} + refused-guard {r} + compiling {m} + poisoned {p} + learning {l} + excluded-quad {e}, unaccounted {unaccounted}"
            );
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

struct Learn {
    idx: usize,
    compute: bool,
    words: HashMap<u32, Word>,
    draws: u32,
    facts: Option<Vec<(u32, u32)>>,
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

/// One draw of a pipeline that binds the selected program: observe its
/// Constants dwords, learn the invariants, build the variant when proven, guard
/// it, and return it when admitted. `read(slot, dword)` reads the title's bound
/// root word (the same value the constants fill sends). `shader` is the base
/// stage's shared shader; `user_data` its translation's user-data list.
///
/// Returns the variant host pipeline when the guard passes and it is made;
/// `None` (the general program) otherwise, with the candidate counted.
pub(crate) fn step<'p>(
    this: usize,
    idx: usize,
    compute: bool,
    shader: &Arc<Shader>,
    user_data: &[UserData],
    read: impl Fn(u8, u32) -> u32,
) -> Option<&'p HostPipeline> {
    let mut map = LEARN.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    let learn = map.entry(this).or_insert_with(|| Learn {
        idx,
        compute,
        words: HashMap::new(),
        draws: 0,
        facts: None,
        guard: Vec::new(),
        variant: None,
        poisoned: false,
    });
    if learn.poisoned {
        count(3);
        return None;
    }
    // The foldable class: the title's root constants (RootType::Constants).
    // Table offsets and host-generated words (Other) are not the title's
    // invariant inputs and are never folded.
    let constants: Vec<&UserData> = user_data
        .iter()
        .filter(|u| u.root == RootType::Constants)
        .collect();
    learn.draws += 1;
    for u in &constants {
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
    // Prove the invariants: enough draws, every candidate seen every draw with
    // one value. A hash match is not equivalence; the guard below enforces it.
    if learn.facts.is_none() && learn.draws >= LEARN_DRAWS {
        let mut facts = Vec::new();
        let mut guard = Vec::new();
        for u in &constants {
            if let Some(w) = learn.words.get(&u.index)
                && w.changes == 0
                && w.seen >= LEARN_DRAWS
                && facts.len() < MAX_FACTS
            {
                facts.push((u.index, w.first));
                guard.push((w.slot, w.dword, w.first));
            }
        }
        if !facts.is_empty() {
            learn.facts = Some(facts.clone());
            learn.guard = guard;
            // (the title's pipeline is read here, on the drawing thread)
            let (base, what) = (base_pending(this), format!("{} LARP_SPEC", shader.hash));
            let (shader, idx) = (shader.clone(), learn.idx);
            let prepare = move || {
                let spec = pipeline::spec_shader(&shader, &facts)?;
                let base = base?;
                let pending = make::Pending::spec_of(&base, idx, spec);
                tracing::info!(
                    hash = %shader.hash, facts = facts.len(),
                    "LARP_SPEC: invariant inputs proven, variant queued (general program until made)"
                );
                Some(make::shared(pending))
            };
            learn.variant = if make::variant_no_wait() {
                Some(crate::pipeline::optional::Slot::later(what, prepare))
            } else {
                prepare().map(|p| crate::pipeline::optional::Slot::now(Some(p)))
            };
        }
    }
    if learn.facts.is_none() {
        count(4); // learning: not enough draws yet, or nothing invariant
        return None;
    }
    // Guard: every folded dword's bound value must equal the folded value.
    if !guard_holds(&learn.guard, &read) {
        learn.poisoned = true;
        learn.variant = None;
        count(1);
        tracing::info!(
            hash = %shader.hash,
            "LARP_SPEC: an invariant changed, variant poisoned, general program from here"
        );
        return None;
    }
    let ready = learn.variant.as_ref().and_then(|slot| match slot.state() {
        crate::pipeline::optional::State::Prepared(p) => make::ready_variant(p).inspect(|_| slot.adopted()),
        _ => None,
    });
    match ready {
        Some(v) => {
            count(0);
            // SAFETY: the variant pending is kept in LEARN for the process
            // lifetime (never removed), so its HostPipeline outlives any draw;
            // the reference is stable as `pipeline::host_pipeline`'s is.
            Some(unsafe { std::mem::transmute::<&HostPipeline, &'p HostPipeline>(v) })
        }
        None => {
            count(2); // compiling off the frame
            None
        }
    }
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
    for c in [&CANDIDATES, &ADMITTED, &REFUSED, &COMPILING, &POISONED, &LEARNING, &EXCLUDED] {
        c.store(0, Relaxed);
    }
}

/// A candidate draw excluded by the quad-mask mechanism (a pixel program with
/// an active quad sample mask keeps its quad variant). Counted, named.
pub(crate) fn excluded_quad() {
    count(5);
}

/// Test access: the admission counters (candidates, admitted, refused,
/// compiling, poisoned, learning, excluded-quad).
#[cfg(test)]
pub(crate) fn counters_for_test() -> [u64; 7] {
    [
        CANDIDATES.load(Relaxed),
        ADMITTED.load(Relaxed),
        REFUSED.load(Relaxed),
        COMPILING.load(Relaxed),
        POISONED.load(Relaxed),
        LEARNING.load(Relaxed),
        EXCLUDED.load(Relaxed),
    ]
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
    fn admission_breakdown_closes_to_zero_unaccounted() {
        let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset_for_test();
        for b in [0, 1, 2, 3, 4, 5, 0, 0] {
            count(b);
        }
        let c = counters_for_test();
        assert_eq!(c[0], 8, "candidates");
        assert_eq!(c[0], c[1] + c[2] + c[3] + c[4] + c[5] + c[6], "unaccounted must be 0");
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