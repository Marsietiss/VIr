//! Host pipelines are made by workers, from the start on: every pipeline
//! the list of an earlier run names ([`listed`], `super::created`) and
//! every one the title creates is queued at once, and the title is kept at
//! its menu until the queue is empty ([`holding_input`]), with the count
//! across the top of the picture ([`progress`]). Translating a shader and
//! the host driver's compile take from milliseconds to seconds each, and
//! the title draws with any of its 84,000 pipelines with no word before:
//! made at the first draw, each held the title's thread for its making
//! (one run: 1,050 first uses in 19 minutes of driving, 809 made by
//! title threads).
//!
//! A draw or dispatch whose pipeline is still not made (a first run has no
//! list, and the title creates its second batch 23 s before its world)
//! asks for it ahead of the queue and waits ([`ready`]).
//!
//! By default, a graphics pipeline made before any draw asked for it is released as
//! soon as it is made ([`Pending::make`]): what its making leaves is its
//! cached blob on disk (`super::blobs`), compiled if the host had none or
//! refused the one it had, and the first draw with it makes it again from
//! that blob, in milliseconds, on the thread that asks ([`claim`]). Kept
//! alive, each of the 95,000 held its own cache of the driver's code and
//! its SPIR-V in the host's memory for the whole run (11.7 GB resident in
//! one run, the size of the blobs on disk), for the few thousand a
//! session draws with. Set `keep_graphics_pipelines = on` or
//! `LARP_KEEP_GRAPHICS_PIPELINES=1` to retain those pipelines through first use.
//!
//! A compute pipeline is kept from its making on, as the title holds its
//! own: it creates each of its few thousand before its world. They are the
//! slowest to make again from a blob, a thread that dispatches with one not
//! made makes it itself, and a dispatch dropped meanwhile loses what later
//! passes and frames read ([`Pending::lasting`]).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
/// PERF/LOWS-1: `LARP_PSO_MEMORY_LIMIT` (off: nothing in it runs but its switch).
mod admit;
/// PIPEWAIT: what a draw in play waited for, counted (always on).
pub(crate) mod firstdraw;
mod memlimit;
/// OWN-LEADS-1 (A): `LARP_PIPELINE_PACE` (off: nothing in it runs).
mod pace;
/// PERF/LOWS-1: `LARP_PIPELINE_PREBIND` (off: nothing in it runs but its switch).
mod prebind;
/// FIRSTDRAW-2: what bounds `LARP_CREATE_HOLD_MS` (off: nothing in it runs).
mod holdbound;
/// WARMFIRST part 2: `LARP_LOAD_AHEAD` (off: one load at the title's set and a draw's first ask).
mod loadahead;
/// FIRSTDRAW-1: `LARP_DRAWN_SHIPPED` (on unless `0`): the shipped list of drawn pipelines.
mod shipped;
/// PIPELINE-SPEED-1: `LARP_PIPELINE_STAGE_TIMES` (off: nothing in it runs but its switch).
pub(super) mod stagetimes;
pub(super) mod slow;
pub(super) mod stream;
/// MEM-PRO2 round 3: `LARP_RAM_PIPELINE_IDLE` (off: one load per ask, nothing else runs).
pub(super) mod idle;
/// PIPELINE-SPEED-1: an offline measurement on the card (one ignored test).
#[cfg(test)]
mod offline;
use super::host::{GraphicsState, HostPipeline};

/// Sentinel for [`Pending::dropped_frame`] when no budgeted wait has missed yet.
const NO_DROPPED_FRAME: u64 = u64::MAX;

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Arc<GraphicsState>>,
    queue_state: AtomicU8,
    /// The worker making it now, as its index plus one; 0 while no worker
    /// is ([`Queue::pop`] sets it, the worker clears it when done): whose
    /// priority a thread that waits for it raises ([`boost_maker`]).
    maker: AtomicU32,
    made: idle::MadeSlot,
    /// MEM-PRO2 round 3 (`LARP_RAM_PIPELINE_IDLE`, [`idle`]): the frame a draw or dispatch last
    /// asked for it; 0 with the switch off (never written).
    idle_used: AtomicU64,
    /// [`idle`]'s marks ([`idle::WATCHED`], [`idle::GONE`]); always 0 with the switch off.
    idle_bits: AtomicU8,
    /// [`idle`]: the frame it was last used in when it was released (its cohort); `u64::MAX`
    /// while never released.
    idle_used_at_release: AtomicU64,
    /// PIPELINE-SPEED-1 (`LARP_PIPELINE_STREAM`): the host pipeline while it is kept and no
    /// draw has asked for it ([`stream`]). Its first draw moves it to `made` under this lock;
    /// only from here can it be let go. Always empty with the switch off.
    held: Mutex<Option<HostPipeline>>,
    /// [`stream`]'s marks for this pipeline ([`STREAM_EFFECT`], [`STREAM_GONE`], [`STREAM_WANTED`]).
    stream_bits: AtomicU8,
    /// Signalled when its making ends, however it ends ([`notify_done`]).
    done: (Mutex<()>, Condvar),
    /// What identifies it across runs (shader containers and state).
    key: String,
    /// The frame a draw or dispatch first asked for it in ([`first_ask`]).
    asked: AtomicU64,
    /// It was made with nothing asking for it and released
    /// ([`Pending::make`]): the title's creation of it queues it no more
    /// ([`queue`]), the first draw or dispatch with it does.
    warmed: AtomicBool,
    /// Created by the title during its world's load (after the menu's hold,
    /// before the render phases): made and kept, since the world draws it
    /// within seconds ([`created`]).
    world: AtomicBool,
    /// Draws and dispatches dropped while it was being made: how many, the
    /// first and the last frame ([`note_dropped`]).
    #[cfg(feature = "diagnostics")]
    dropped: Mutex<Option<(u64, u64, u64)>>,
    /// A budgeted wait already dropped a draw or dispatch with this
    /// pipeline: never budget-drop it again (`ready` waits in full), so a
    /// one-time draw unknown to [`Pending::lasting`] can only be lost once
    /// per pipeline, not forever (#335).
    dropped_once: AtomicBool,
    world_timeout: AtomicBool,
    /// Budgeted waits that dropped a draw with this pipeline (`LARP_PIPELINE_WAIT_DROPS`).
    budget_drops: std::sync::atomic::AtomicU32,
    /// Latest title frame in which a budgeted wait (`LARP_PIPELINE_WAIT_MS`)
    /// dropped a draw with this pipeline (`NO_DROPPED_FRAME` while never
    /// dropped). Tracking the latest missed frame instead of a boolean
    /// prevents same-frame repeats (including zero-budget returns and
    /// out-of-order concurrent misses) from escalating into an unbounded
    /// `wait_for` / inline `claim()` while a worker is building the PSO, while
    /// preserving strictly-later-frame full-wait protection (#335).
    dropped_frame: AtomicU64,
    /// The quad mask variant of this one's pipeline ([`Pending::quad_of`]),
    /// made with its graphics state.
    base: Option<Arc<Pending>>,
    /// The stall-watch's record of this pipeline's create (only written when
    /// `LARP_STALL_WATCH=1`): translation us, driver-create us, and flags
    /// (bit 0 blob hit, bit 1 recorded). The thread that waits reads them.
    watch_translate_us: AtomicU64,
    watch_driver_us: AtomicU64,
    watch_flags: AtomicU32,
    /// Made ahead of its first draw by the CPU helper (`LARP_CPU_HELP`,
    /// [`ahead_step`]): kept once made, under the same commit guard as the
    /// drawn ones. Never set while the helper is off.
    ahead: AtomicBool,
    /// `LARP_PIPELINE_PACE` (OWN-LEADS-1 A): when a draw or dispatch first asked for it
    /// (`pace::now_ns`); 0 if nothing has, or the switch is off.
    requested_ns: AtomicU64,
    /// [`firstdraw`]: when its last making began, and the title's last creation of it in play
    /// (`pace::now_ns`; 0: none), and whether a thread waited for it.
    began_ns: AtomicU64,
    created_ns: AtomicU64,
    waited_for: AtomicBool,
    /// WARMFIRST (`LARP_LOAD_AHEAD`, [`loadahead`]): queued on the workers ahead of its draw. Never
    /// set with the switch off.
    load_ahead: AtomicBool,
    /// FIRSTDRAW-1 (`LARP_LOAD_AHEAD`): of those, one a list just set: its draw follows, so it is
    /// kept once made whatever memory reads, as that draw would.
    set_now: AtomicBool,
    /// PERF/LOWS-1 (`LARP_PREWARM_EFFECT_QUADS`): an effect-like graphics pipeline
    /// (`GraphicsState::effect_like`) known before the render phases: made ahead with the
    /// first set and kept resident under the commit guard ([`effect_mark`]). Set at
    /// construction only, never changed: [`is_first`] reads it at queueing and at the end.
    /// Always false with the switch off.
    effect: bool,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Arc<GraphicsState>>) -> Pending {
        let described = graphics.as_deref().map(GraphicsState::describe);
        Self::new_described(shaders, graphics, described.as_deref().unwrap_or(""))
    }

    pub(crate) fn new_described(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Arc<GraphicsState>>,
        described: &str,
    ) -> Pending {
        let key = key_of_described(shaders.iter().map(|s| (s.stage, s.hash.as_str())), described);
        let effect = effect_mark(|| graphics.as_deref().is_some_and(GraphicsState::effect_like));
        Pending {
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            maker: AtomicU32::new(0),
            made: idle::MadeSlot::new(),
            idle_used: AtomicU64::new(0),
            idle_bits: AtomicU8::new(0),
            idle_used_at_release: AtomicU64::new(u64::MAX),
            held: Mutex::new(None),
            stream_bits: AtomicU8::new(0),
            done: (Mutex::new(()), Condvar::new()),
            key,
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            world: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_once: AtomicBool::new(false),
            world_timeout: AtomicBool::new(false),
            budget_drops: std::sync::atomic::AtomicU32::new(0),
            dropped_frame: AtomicU64::new(NO_DROPPED_FRAME),
            base: None,
            watch_translate_us: AtomicU64::new(0),
            watch_driver_us: AtomicU64::new(0),
            watch_flags: AtomicU32::new(0),
            ahead: AtomicBool::new(false),
            requested_ns: AtomicU64::new(0),
            began_ns: AtomicU64::new(0),
            created_ns: AtomicU64::new(0),
            waited_for: AtomicBool::new(false),
            load_ahead: AtomicBool::new(false),
            set_now: AtomicBool::new(false),
            effect,
        }
    }

    /// What the quad mask variant of `base`'s host pipeline is made from
    /// (`super::quad_pipeline`): the same shaders and graphics state, and a key
    /// of its own.
    pub(crate) fn quad_of(base: &Arc<Pending>) -> Pending {
        Pending {
            shaders: base.shaders.clone(),
            graphics: None,
            queue_state: AtomicU8::new(NOT_QUEUED),
            maker: AtomicU32::new(0),
            made: idle::MadeSlot::new(),
            idle_used: AtomicU64::new(0),
            idle_bits: AtomicU8::new(0),
            idle_used_at_release: AtomicU64::new(u64::MAX),
            held: Mutex::new(None),
            stream_bits: AtomicU8::new(0),
            done: (Mutex::new(()), Condvar::new()),
            key: quad_key(&base.key),
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            world: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_once: AtomicBool::new(false),
            world_timeout: AtomicBool::new(false),
            budget_drops: std::sync::atomic::AtomicU32::new(0),
            dropped_frame: AtomicU64::new(NO_DROPPED_FRAME),
            base: Some(base.clone()),
            watch_translate_us: AtomicU64::new(0),
            watch_driver_us: AtomicU64::new(0),
            watch_flags: AtomicU32::new(0),
            ahead: AtomicBool::new(false),
            requested_ns: AtomicU64::new(0),
            began_ns: AtomicU64::new(0),
            created_ns: AtomicU64::new(0),
            waited_for: AtomicBool::new(false),
            load_ahead: AtomicBool::new(false),
            set_now: AtomicBool::new(false),
            effect: false,
        }
    }

    /// The specialization variant of `base`'s host pipeline (DC-SPEC-1): the
    /// same shaders and graphics state, with stage `stage_idx`'s program
    /// replaced by `spec` (its translation the folded one, `super::spec_shader`,
    /// hash `-spec`). A normal pending (no quad base): the make worker builds it
    /// with `HostPipeline::new(.., false)`, binding the folded translation in
    /// that stage and every other stage as before. Its key is its own (the
    /// `-spec` hash enters `key_of_described`), so its blob and disk entry never
    /// collide with the general pipeline's. Queued on first use; the general
    /// pipeline is used until it is made (`super::spec::select`).
    pub(crate) fn spec_of(base: &Arc<Pending>, stage_idx: usize, spec: Arc<Shader>) -> Pending {
        let shaders = base
            .shaders
            .iter()
            .enumerate()
            .map(|(i, s)| if i == stage_idx { spec.clone() } else { s.clone() })
            .collect();
        Pending::new(shaders, base.graphics.clone())
    }

    /// FORM-ALT-1 (`crate::formalt`): `base`'s pipeline with another translation in each stage
    /// `swap` has one for, under `key` (`Pending::new`'s is of the shaders' names, which are the
    /// same). It stands as asked for, so it is kept once made and enters none of the lists of what
    /// is drawn that the next start reads.
    pub(crate) fn form_of(base: &Pending, key: String, swap: impl Fn(&Shader) -> Option<Arc<Shader>>) -> Pending {
        let shaders = base.shaders.iter().map(|s| swap(s).unwrap_or_else(|| s.clone())).collect();
        Pending {
            key,
            asked: AtomicU64::new(crate::frame::current()),
            effect: false,
            ..Pending::new(shaders, base.graphics.clone())
        }
    }

    #[cfg(test)]
    pub(crate) fn shaders(&self) -> &[Arc<Shader>] {
        &self.shaders
    }

    #[cfg(test)]
    pub(crate) fn stands_as_asked(&self) -> bool {
        self.asked.load(Ordering::Relaxed) != u64::MAX
    }

    /// Whether its making has ended: there is a host pipeline, or there will be none.
    pub(crate) fn has_answer(&self) -> bool {
        self.made.get().is_some()
    }

    /// What identifies it across runs ([`key_of`]).
    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    /// The stall-watch: keep this thread's last create stats (translation us,
    /// driver us, blob hit) on the pending, for the thread that waits for it.
    fn record_watch_stats(&self) {
        if crate::stallwatch::on()
            && let Some((t, d, b)) = crate::stallwatch::take_create()
        {
            self.watch_translate_us.store(t, Ordering::Relaxed);
            self.watch_driver_us.store(d, Ordering::Relaxed);
            self.watch_flags.store(2 | u32::from(b), Ordering::Relaxed);
        }
    }

    /// The stall-watch: this pending's create stats, when they were recorded.
    fn watch_stats(&self) -> Option<(u64, u64, bool)> {
        let f = self.watch_flags.load(Ordering::Relaxed);
        (f & 2 != 0).then(|| {
            (
                self.watch_translate_us.load(Ordering::Relaxed),
                self.watch_driver_us.load(Ordering::Relaxed),
                f & 1 != 0,
            )
        })
    }

    /// Makes the host pipeline, and keeps it if it is a compute pipeline,
    /// if a draw has asked for it or if it cannot be made (which is kept
    /// as the answer); a graphics pipeline nothing has asked for is
    /// released, its blob on disk, and stands as not queued again. That
    /// choice is made under the queue's lock, where a first ask queues it
    /// ([`start`]): an ask before the choice is seen by it, and one after
    /// finds the pipeline not queued.
    fn make(&self) {
        if self.made.get().is_some() || self.is_held() {
            return;
        }
        self.began_ns.store(pace::now_ns(), Ordering::Relaxed);
        firstdraw::begin();
        // The driver's compiler crashed on this pipeline before: never made,
        // without waking a worker. Ported from RedHex, from eikkapine/jaxe
        // amd 09023980 (larp #208: amdxc64.dll+0x861b9f).
        if is_bad_key(&self.key) {
            SKIPPED_BAD.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(pipeline = %self.key, shaders = ?self.shaders, "pipeline: not made, the driver's compiler crashed on it before (LARP_WARM_BAD=0: the list is unread)");
            let _ = self.made.set(None);
            let (lock, done) = &self.done;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
            return;
        }
        if let Some(why) = left_out(&self.shaders) {
            tracing::info!(pipeline = %self.key, reason = why, "pipeline: left out");
            let _ = self.made.set(None);
            notify_done(self);
            return;
        }
        let host = || match &self.base {
            None => HostPipeline::new(&self.shaders, self.graphics.as_deref(), false),
            Some(base) => {
                let made = HostPipeline::new(&self.shaders, base.graphics.as_deref(), true);
                if let Some(p) = &made {
                    tracing::debug!(shaders = ?self.shaders, pixel_stage_added = p.quad_stage, "quad mask variant: made");
                    #[cfg(feature = "diagnostics")]
                    crate::draw::quad_variant_made(p.quad_stage);
                }
                made
            }
        };
        self.make_with(host);
    }

    fn make_with(&self, host: impl Fn() -> Option<HostPipeline> + Copy) {
        // A graphics pipeline nothing has asked for is made only for its
        // blob (released below), so not at all when its blob is there
        // already (`super::blobs::unless_on_disk`): at a start after the
        // first, the listed ones were all read and created from their blobs
        // and released again, 102,687 in 43 to 47 s of the menu's hold
        // (two runs: 17 GB of blobs read). A draw asking for it
        // since makes it now; one asking later finds it released.
        // In resident mode an existing blob must still become a live D3D12
        // object during warmup, including for a quad-mask variant. Graphics
        // pipelines that draws asked for in earlier runs (`drawn-pipelines.txt`)
        // are also kept resident unless opted out or Windows commit headroom is low.
        let compute = self.computes();
        let keep_drawn = !compute && keep_drawn_pipeline(&self.key);
        // Loading draw history for the first time can publish a commit pause.
        // The CPU helper's memory relief (`LARP_CPU_HELP_MEM`, never while the
        // helper is off) pauses it too while available RAM is low.
        // (PIPELINE-SPEED-1, `LARP_PIPELINE_STREAM`: its low mark pauses no keep here. One kept
        // while it is set is held like any other and let go in its turn, the youngest of its
        // class last, under the release's own guards; so it is known to the reload and its
        // waits are counted, which one never kept would not be.)
        let commit_low = DRAWN_COMMIT_LOW.load(Ordering::Relaxed) || crate::cpuhelp::ram_low();
        // A quad mask variant is kept once made, under the same commit
        // guard as the drawn ones: the runs list a few hundred
        // (`super::created::note_quad`) and make them while the title is
        // held; released there, each was made again at its first draw, and
        // drawn whole with its base pipeline until then ([`ready`]), which
        // shows (dithered clouds flickering).
        // LARP-RAM-CUT-1: `LARP_RAM_KEEP_CAP_QUAD=1` puts the quad mask
        // variants under the cap too (the ram-cap run kept 16,459 of them by
        // this rule past a cap of 8000: 27,643 alive). One drawn in an
        // earlier run stays kept; past the cap any other is made again at its
        // first draw (drawn whole with its base pipeline until then).
        let quad_capped = self.base.is_some()
            && quad_under_cap(keep_cap_quad(), drawn_before(&self.key), KEPT_FOR_DRAWS.load(Ordering::Relaxed), keep_cap());
        let keep_quad = !compute && !quad_capped && keeps_quad_variant(self.base.is_some(), commit_low);
        // One the title created during its world's load (`LARP_KEEP_WORLD_LOAD`)
        // is made and kept too, as if a draw had asked for it, under the same
        // commit guard as the drawn ones and the quad mask variants.
        let world = !compute && kept_under_commit_guard(self.world.load(Ordering::Relaxed), commit_low);
        // Made ahead by the CPU helper (`LARP_CPU_HELP`): kept like the drawn ones.
        let ahead = !compute && kept_under_commit_guard(self.ahead.load(Ordering::Relaxed), commit_low);
        // FIRSTDRAW-1: a list set it just now, its draw follows. Never set with `LARP_LOAD_AHEAD=0`.
        let set_now = !compute && self.set_now.load(Ordering::Relaxed);
        // PERF/LOWS-1 (`LARP_PREWARM_EFFECT_QUADS`): an effect-like one known before the render
        // phases is kept like the drawn ones, at most [`EFFECT_MAX`]. Always false with the switch
        // off (`self.effect` is then never set).
        let effect = self.effect && !compute && effect_room() && kept_under_commit_guard(true, commit_low);
        // LARP_KEEP_GRAPHICS_PIPELINES=1 pauses while the CPU helper's memory
        // class says RAM is low (`LARP_CPU_HELP_MEM`; never while it is off).
        // LARP-RAM-CUT-1: `LARP_RAM_KEEP_CAP=<n>` stops keeping every graphics
        // pipeline once n are alive (the drawn, quad, world-load and ahead
        // ones are still kept, under their commit guard).
        let keep_all = keep_all_under_cap(keep_graphics_pipelines(), KEPT_FOR_DRAWS.load(Ordering::Relaxed), keep_cap());
        let paused = !compute && keep_all && crate::cpuhelp::keep_paused();
        if keep_all && !compute && crate::cpuhelp::on() {
            crate::cpuhelp::keep_noted(paused);
        }
        let always_keep = always_keep(compute, keep_all, paused);
        // PIPELINE-SPEED-1 (`LARP_KEEP_SLOW`): one of the slowest listed pipelines no draw
        // asked for is kept like the drawn ones. Off, always false.
        let slow = !compute && slow::keeps(&self.key) && kept_under_commit_guard(true, commit_low);
        // MEMORY-1 (`LARP_PIPELINE_ADMIT_MB`, [`admit`]): a keep that rests only on a
        // speculative class (effect, quad of an undrawn base, slow, keep-all) is refused past
        // the driver-memory budget, before the driver makes it: then made only for its blob,
        // as with those switches off. Asked, compute, drawn, world and ahead: never. Off: one load.
        let (effect, keep_quad, slow, always_keep, keep_drawn) = if admit::on() && !compute && self.asked.load(Ordering::Relaxed) == u64::MAX {
            // (FIRSTDRAW-1: a variant drawn is on the shipped list under its own key.)
            let quad_drawn = self.base.is_some()
                && (drawn_before(&self.key) || self.base.as_deref().is_some_and(|base| first_drawn().contains(base.key())));
            // `LARP_PIPELINE_ADMIT_DRAWN=1`: drawn-history keeps are refusable too.
            let drawn_soft = admit::drawn_refusable();
            let firm = (keep_drawn && !drawn_soft) || world || ahead || set_now || (keep_quad && quad_drawn && !drawn_soft);
            let speculative = admit::only_speculative(firm, effect || (drawn_soft && keep_drawn), keep_quad, slow, always_keep);
            let said = admit::admits(speculative, drawn_soft && (keep_drawn || quad_drawn));
            if said == admit::Admission::Stands {
                (effect, keep_quad, slow, always_keep, keep_drawn)
            } else {
                // FIRSTDRAW-2: refused only for listed ones that may never come: looked at again at
                // the hold's end ([`take_back_at_hold_end`]).
                if said == admit::Admission::HeldBack {
                    admit::held_back(&self.key);
                }
                (false, false, false, false, false)
            }
        } else {
            (effect, keep_quad, slow, always_keep, keep_drawn)
        };
        let always_keep = always_keep || set_now;
        let guarded = keep_drawn || keep_quad || world || ahead || effect || slow;
        // PIPELINE-SPEED-1: the helper's "made and not kept while paused" count read 0 past
        // `LARP_RAM_KEEP_CAP` (n30-all2: 8,015 kept, then "0 not kept" while drawn ones were
        // let go): past the cap the lines above note nothing, yet the drawn, quad, world-load,
        // ahead and effect keeps pause under the same low mark. One of those let go for it is
        // counted now. Only the count changes, and only while the mark is set.
        if past_cap_unkept(crate::cpuhelp::on(), compute, keep_graphics_pipelines(), keep_all, crate::cpuhelp::ram_low())
            && !guarded
            && ((keep_drawn_pipelines_enabled() && drawn_before(&self.key))
                || (self.base.is_some() && !quad_capped)
                || self.world.load(Ordering::Relaxed)
                || self.ahead.load(Ordering::Relaxed)
                || (self.effect && effect_room())
                || slow::keeps(&self.key))
        {
            crate::cpuhelp::keep_noted(true);
        }
        let keep_resident = always_keep || kept_under_commit_guard(guarded, commit_low);
        let warming = self.needs_blob_only(keep_resident);
        // A pipeline made only for its blob, whose blob the warm manifest
        // names and is on disk, is passed over without being described
        // (`super::manifest`): no translation, no root signature.
        let expected = if warming { super::manifest::expected(&self.key) } else { None };
        let decision = super::manifest::warm_decision(
            super::manifest::mode(),
            warming,
            expected.is_some(),
            expected.as_deref().is_some_and(super::blobs::on_disk),
        );
        let skip = decision == super::manifest::Warm::Skip;
        let warmed = warm_or_make(
            skip,
            || {
                forget_described();
                let (made, passed) = super::blobs::unless_on_disk(warming, host);
                let name = super::blobs::take_last_name();
                let checked = match (decision, expected.as_deref()) {
                    (super::manifest::Warm::Verify, Some(expected)) => {
                        super::manifest::verified(&self.key, expected, name.as_deref())
                    }
                    _ => true,
                };
                if made.is_some() || passed {
                    super::manifest::note(&self.key, name, super::samplers::take_run_own());
                } else if !checked {
                    super::manifest::forget(&self.key);
                }
                (made, passed)
            },
            || self.release_if_unasked(keep_resident),
            || {
                forget_described();
                let made = host();
                if made.is_some() {
                    let name = super::blobs::take_last_name();
                    super::manifest::note(&self.key, name, super::samplers::take_run_own());
                }
                made
            },
        );
        // PIPELINE-SPEED-1 (`LARP_KEEP_SLOW`): the driver's time for it, recorded. Off, one load.
        slow::made(&self.key, compute);
        // Passed over and released: only now is it not made.
        let (passed_over, skipped) = passed_over_counted(skip, warmed.is_none());
        if passed_over {
            super::blobs::PASSED_OVER.fetch_add(1, Ordering::Relaxed);
        }
        if skipped {
            super::manifest::SKIPPED.fetch_add(1, Ordering::Relaxed);
        }
        let Some(made) = warmed else {
            // PIPELINE-SPEED-1: counted only while memory is low (off and otherwise, one test).
            self.note_unkept_for_low(compute, commit_low, always_keep);
            notify_done(self);
            return;
        };
        // A worker or the progress thread can pause retention while the driver builds.
        // A draw that asked meanwhile still wins under the queue lock in release_if_unasked.
        let keep_finished = always_keep
            || (made.is_some()
                && retain_built_graphics(guarded, &GUARDED_BUILDS, &DRAWN_COMMIT_LOW, refresh_drawn_commit_guard));
        if made.is_none() || !self.release_if_unasked(keep_finished) {
            if world && keep_finished && made.is_some() {
                WORLD_LOAD_KEPT.fetch_add(1, Ordering::Relaxed);
            }
            if slow && keep_finished && made.is_some() {
                slow::kept();
            }
            let effect_counted = effect && keep_finished && made.is_some();
            if effect_counted {
                EFFECT_KEPT.fetch_add(1, Ordering::Relaxed);
                if !keep_drawn {
                    EFFECT_ADDED.fetch_add(1, Ordering::Relaxed);
                }
            }
            let kept = if compute { &KEPT_COMPUTE } else { &KEPT_FOR_DRAWS };
            kept.fetch_add(u64::from(made.is_some()), Ordering::Relaxed);
            if made.is_some() {
                admit::charge(admit::on() && !compute && keep_drawn_pipelines_enabled() && drawn_before(&self.key));
            }
            if let Some(p) = &made {
                crate::slowdown::pipeline_born(windows::core::Interface::as_raw(&p.pso) as usize);
                // `LARP_NATIVE_AHEAD` (default on since 2026-12-13): before a dispatch can have it.
                crate::native::ahead(p);
            }
            // PIPELINE-SPEED-1 (`LARP_PIPELINE_STREAM`): a graphics pipeline kept before any
            // draw asked for it goes to its held slot. Off, `made` as before.
            if stream::on() && !compute {
                if let Some(made) = self.hold(made, effect_counted) {
                    let _ = self.made.set(made);
                }
            } else {
                let _ = self.made.set(made);
            }
        } else {
            RELEASED.fetch_add(1, Ordering::Relaxed);
            drop(made);
            self.note_unkept_for_low(compute, commit_low, always_keep);
        }
        notify_done(self);
        #[cfg(feature = "diagnostics")]
        if let Some((count, first, last)) = self.dropped.lock().unwrap_or_else(|e| e.into_inner()).take() {
            tracing::debug!(
                count,
                first,
                last,
                shaders = %self.named(),
                "pipeline: made after draws or dispatches with it were dropped while it was being made"
            );
        }
    }

    /// PIPELINE-SPEED-1: this pipeline was let go (made only for its blob, or passed over
    /// for it) during the hold although a draw of an earlier run asked for it or for the
    /// pipeline it is the quad mask variant of, because memory read low at that moment
    /// (`commit_low`: the commit guard, or the CPU helper's low mark). It is then made again
    /// at its first draw in play, a wait on the drawing thread. Counted ([`UNKEPT_LOW`]);
    /// with `LARP_REKEEP_DRAWN=1` its key is kept to be queued again before the hold ends
    /// ([`rekeep_at_hold_end`]). Nothing but the test of `commit_low` runs while memory is
    /// not low.
    fn note_unkept_for_low(&self, compute: bool, commit_low: bool, always_keep: bool) {
        if !commit_low || compute || always_keep || !HOLD.load(Ordering::Relaxed) {
            return;
        }
        let drawn = keep_drawn_pipelines_enabled()
            && (drawn_before(&self.key) || self.base.as_deref().is_some_and(|base| first_drawn().contains(base.key())));
        if !drawn {
            return;
        }
        UNKEPT_LOW.fetch_add(1, Ordering::Relaxed);
        if rekeep_drawn() {
            UNKEPT_KEYS.lock().unwrap_or_else(|e| e.into_inner()).push(self.key.clone());
        }
    }

    /// Whether [`stream`] holds its host pipeline. Off: false, one load.
    fn is_held(&self) -> bool {
        stream::on() && self.held.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    /// Whether its making has an answer (a host pipeline, or that there is none).
    pub(super) fn is_made(&self) -> bool {
        self.made.get().is_some()
    }

    /// [`stream`]: the PSO of a held pipeline, for the prebind's list (a reference of its own).
    pub(super) fn held_pso(&self) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12PipelineState> {
        if !stream::on() {
            return None;
        }
        self.held.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|h| h.pso.clone())
    }

    /// [`stream`]: puts the pipeline a worker made and the keep rules keep in the held slot
    /// when no draw has asked for it; else hands it back for `made`. The ask and this are
    /// ordered by the slot's lock: an asking thread marks `asked` before it takes the lock
    /// ([`Pending::take_held`]), so either this sees the mark or that finds the pipeline.
    fn hold(&self, made: Option<HostPipeline>, effect_counted: bool) -> Option<Option<HostPipeline>> {
        let Some(pipeline) = made else { return Some(None) };
        // The registry's own `Arc`, for the release list; one not in it is made only when asked.
        let Some(this) = SHARED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|all| all.get(&self.key).cloned())
        else {
            return Some(Some(pipeline));
        };
        let before = {
            let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
            if self.asked.load(Ordering::SeqCst) != u64::MAX {
                return Some(Some(pipeline));
            }
            *held = Some(pipeline);
            let before = self.stream_bits.load(Ordering::Relaxed);
            self.stream_bits.store(if effect_counted { STREAM_EFFECT } else { 0 }, Ordering::Relaxed);
            before
        };
        // One brought back because a draw is foreseen is not let go again in this session
        // (it would go at the next look while memory is still low, and come back, and go).
        stream::held(
            &this,
            stream::class_of(self.effect, drawn_before(&self.key)),
            before & STREAM_GONE != 0,
            before & STREAM_WANTED == 0,
        );
        None
    }

    /// [`stream`]: a draw asks for it: a held pipeline becomes the made one. Whether it did.
    fn take_held(&self) -> bool {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pipeline) = held.take() else { return false };
        let _ = self.made.set(Some(pipeline));
        drop(held);
        stream::moved();
        notify_done(self);
        true
    }

    /// [`stream`]: lets a held pipeline go if no draw has asked for it and its blob is there
    /// to make it from again. It then stands as one made for its blob and released
    /// ([`Pending::release_if_unasked`]): not queued, made at its first ask or when queued
    /// again. The driver's object is dropped outside the locks. Whether it was let go.
    pub(super) fn let_go(&self) -> bool {
        stream::lets_go(self.computes(), self.blob_to_make_it_from()) && self.let_go_now()
    }

    /// [`Pending::let_go`] past the checks of what it is and of its blob.
    fn let_go_now(&self) -> bool {
        let pipeline = {
            let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
            if self.asked.load(Ordering::SeqCst) != u64::MAX {
                return false;
            }
            let Some(pipeline) = held.take() else { return false };
            {
                let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                self.warmed.store(true, Ordering::Relaxed);
                self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
            }
            let bits = self.stream_bits.swap(STREAM_GONE, Ordering::Relaxed);
            KEPT_FOR_DRAWS.fetch_sub(1, Ordering::Relaxed);
            if bits & STREAM_EFFECT != 0 {
                EFFECT_KEPT.fetch_sub(1, Ordering::Relaxed);
            }
            pipeline
        };
        drop(pipeline);
        true
    }

    /// Whether a pipeline let go can be made again from its blob: the blob store is on, and
    /// where the warm manifest names its blob, that file is on disk. (One the manifest does
    /// not name was made by a worker of this run at least [`stream::WORLD_GRACE`] ago; its
    /// blob went to the writer then.)
    fn blob_to_make_it_from(&self) -> bool {
        super::blobs::dir().is_some()
            && super::manifest::expected(&self.key).is_none_or(|name| super::blobs::on_disk(&name))
    }

    /// [`stream`]: queues one it let go on the workers again; with `foreseen` (a draw is
    /// expected) it is held from then on and not let go again in this session, although the
    /// low mark may still be set. Whether it was queued.
    pub(super) fn queue_again(self: &Arc<Self>, foreseen: bool) -> bool {
        if self.is_made() || self.is_held() {
            return false;
        }
        if foreseen {
            self.stream_bits.fetch_or(STREAM_WANTED, Ordering::Relaxed);
        }
        start(self, QUEUED);
        true
    }

    /// Leaves a disk-warmed pipeline available to be queued by its first
    /// draw. An ask racing the warmup observes this change under QUEUE.
    pub(super) fn release_if_unasked(&self, keep_resident: bool) -> bool {
        if keep_resident {
            return false;
        }
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if self.asked.load(Ordering::Relaxed) != u64::MAX {
            return false;
        }
        self.warmed.store(true, Ordering::Relaxed);
        self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        true
    }

    pub(super) fn needs_blob_only(&self, keep_resident: bool) -> bool {
        !keep_resident && self.asked.load(Ordering::Relaxed) == u64::MAX
    }

    /// Whether it is a compute pipeline.
    fn computes(&self) -> bool {
        matches!(self.shaders.as_slice(), [only] if only.stage == "compute")
    }

    /// What the host driver compiles for it, one key per shader ([`Queue::pop`]):
    /// the shared container (never freed), and the low bit for a quad mask
    /// variant's pixel stage, which is a program of its own.
    fn stage_keys(&self) -> impl Iterator<Item = usize> + '_ {
        let quad = self.base.is_some();
        self.shaders
            .iter()
            .map(move |s| Arc::as_ptr(s) as usize | usize::from(quad && s.stage == "pixel"))
    }


    /// Whether what a draw or dispatch with it would have written can be
    /// lost for good when it is dropped ([`wait_lasting`]): a dispatch's
    /// results are read by later passes and frames, and the title's
    /// decoration bake draws its characters' skin once, while it loads.
    fn lasting(&self) -> bool {
        self.computes()
            || self.shaders.iter().any(|s| crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str()))
    }

    /// Its shaders with the title's names for them, from their containers
    /// (diagnostics).
    #[cfg(feature = "diagnostics")]
    fn named(&self) -> String {
        let named: Vec<String> = self
            .shaders
            .iter()
            .map(|s| format!("{} {} {}", s.stage, s.hash, entry_name(&s.container.get()).unwrap_or("?")))
            .collect();
        named.join(", ")
    }
}

/// What identifies a title pipeline across runs: its shaders, by stage and
/// container hash, and a preformatted `GraphicsState::describe()` string.
pub(crate) fn key_of_described<'a>(
    shaders: impl Iterator<Item = (&'a str, &'a str)>,
    described: &str,
) -> String {
    let mut key = blake3::Hasher::new();
    for (stage, hash) in shaders {
        key.update(stage.as_bytes());
        key.update(hash.as_bytes());
    }
    key.update(described.as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// What identifies a title pipeline across runs: its shaders, by stage and
/// container hash, and all its graphics state holds.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn key_of<'a>(shaders: impl Iterator<Item = (&'a str, &'a str)>, graphics: Option<&GraphicsState>) -> String {
    let described = graphics.map(GraphicsState::describe);
    key_of_described(shaders, described.as_deref().unwrap_or(""))
}

/// The title's name of a shader (`PS_<name>_<hash>_Wrapped`), as its
/// container holds it (diagnostics).
#[cfg(feature = "diagnostics")]
fn entry_name(container: &[u8]) -> Option<&str> {
    const END: &[u8] = b"_Wrapped";
    let end = container.windows(END.len()).position(|w| w == END)? + END.len();
    let start = container[..end]
        .iter()
        .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
        .map_or(0, |i| i + 1);
    std::str::from_utf8(&container[start..end]).ok()
}

/// A draw or dispatch with `p` was dropped while it was being made
/// (diagnostics): its first such drop is said at once, with the shaders'
/// names; how many there were, and in which frames, when it is made. (The
/// frame lines' counts of drops by reason cover one second in five.)
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dropped(p: &Pending) {
    let frame = crate::frame::current();
    let mut dropped = p.dropped.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((count, _, last)) = dropped.as_mut() {
        *count += 1;
        *last = frame;
        return;
    }
    *dropped = Some((1, frame, frame));
    drop(dropped);
    tracing::debug!(
        frame,
        lasting = p.lasting(),
        shaders = %p.named(),
        "pipeline: a draw or dispatch dropped while it is being made (the first with this pipeline)"
    );
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

static KEEP_GRAPHICS_PIPELINES: OnceLock<bool> = OnceLock::new();

// The resident gameplay run reached about 65 GiB of process private commit.
// Warn about comparable workloads at startup without imposing a hard limit.
const STARTUP_COMMIT_HEADROOM_BYTES: u64 = 64 << 30;
const LOW_COMMIT_HEADROOM_BYTES: u64 = 8 << 30;
/// Stop retaining additional previously-drawn graphics pipelines once Windows
/// commit headroom drops below 4 GiB so 16-32 GiB PCs cannot OOM.
const DRAWN_LOW_COMMIT_HEADROOM_BYTES: u64 = 4 << 30;
/// Resume that retention once the headroom is back to 6 GiB or more: 2 GiB
/// above the floor, so a reading near it does not switch the pause on and
/// off every sample (#2446).
const DRAWN_RESUME_COMMIT_HEADROOM_BYTES: u64 = 6 << 30;
const DRAWN_COMMIT_CHECK_STRIDE: u64 = 64;
const COMMIT_SAMPLE_INTERVAL: Duration = Duration::from_secs(30);

static GUARDED_BUILDS: AtomicU64 = AtomicU64::new(0);
static DRAWN_COMMIT_LOW: AtomicBool = AtomicBool::new(false);
static DRAWN_COMMIT_WARNED: AtomicBool = AtomicBool::new(false);

fn parse_keep_drawn_pipelines(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

fn keep_drawn_pipelines_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        // The same reading as the preload run's own check (`preload_asked`),
        // so `LARP_PRELOAD=0 ` (cmd keeps the space) is a normal run here too.
        let preload = preload_asked(std::env::var("LARP_PRELOAD").ok().as_deref());
        !preload && parse_keep_drawn_pipelines(std::env::var("LARP_KEEP_DRAWN_PIPELINES").ok().as_deref())
    })
}

fn drawn_commit_headroom_low(headroom_bytes: u64) -> bool {
    headroom_bytes < DRAWN_LOW_COMMIT_HEADROOM_BYTES
}

/// Count only candidates subject to the commit guard. An ordinary draw on every
/// stride boundary of the overall graphics counter used to suppress every sample.
fn retain_built_graphics(
    guarded: bool,
    builds: &AtomicU64,
    low: &AtomicBool,
    refresh: impl FnOnce(),
) -> bool {
    if !guarded || low.load(Ordering::Relaxed) {
        return false;
    }
    let previous = builds.fetch_add(1, Ordering::Relaxed);
    if previous % DRAWN_COMMIT_CHECK_STRIDE == DRAWN_COMMIT_CHECK_STRIDE - 1 {
        refresh();
    }
    !low.load(Ordering::Relaxed)
}

/// Whether the progress thread samples the system commit: for the
/// warnings of full graphics retention, for drawn-pipeline retention's
/// guard, and while the guard is paused whatever the settings (a quad mask
/// variant's worker pauses it with both off, and only a sample resumes it).
fn commit_sample_wanted(keep_graphics: bool, keep_drawn: bool, paused: bool) -> bool {
    keep_graphics || keep_drawn || paused
}

/// Whether the drawn-pipeline retention is paused after a reading of
/// `headroom_bytes`, given whether it was (`paused`): it pauses below the
/// floor, and resumes only from [`DRAWN_RESUME_COMMIT_HEADROOM_BYTES`] up.
/// A pause used to last the rest of the run, so one low reading (a browser
/// opening, or a page file Windows had not grown yet) stopped retention for
/// the whole session (#2446).
fn drawn_commit_paused(paused: bool, headroom_bytes: u64) -> bool {
    match paused {
        true => headroom_bytes < DRAWN_RESUME_COMMIT_HEADROOM_BYTES,
        false => drawn_commit_headroom_low(headroom_bytes),
    }
}

/// Reads the system commit and pauses or resumes the drawn-pipeline and
/// quad mask variant retention ([`drawn_commit_paused`]).
fn refresh_drawn_commit_guard() {
    // One refresh at a time, the sample taken under the lock: two callers
    // (workers, the progress thread) could otherwise store readings of
    // different moments out of order, and an older one clear a newer pause.
    let _one = GUARD_REFRESH.lock().unwrap_or_else(|e| e.into_inner());
    let Some(commit) = SystemCommit::sample() else {
        return;
    };
    apply_drawn_commit_guard(&commit);
}

/// Serializes [`refresh_drawn_commit_guard`].
static GUARD_REFRESH: Mutex<()> = Mutex::new(());

/// The pause or resume [`drawn_commit_paused`] gives for `commit`, said in
/// the log when it changes. Called with [`GUARD_REFRESH`] held.
fn apply_drawn_commit_guard(commit: &SystemCommit) {
    let was = DRAWN_COMMIT_LOW.load(Ordering::Relaxed);
    let paused = drawn_commit_paused(was, commit.headroom());
    if paused == was {
        return;
    }
    DRAWN_COMMIT_LOW.store(paused, Ordering::Relaxed);
    if paused && !DRAWN_COMMIT_WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            used_mib = commit.used >> 20,
            limit_mib = commit.limit >> 20,
            page_file_can_grow_mib = commit.growable() >> 20,
            headroom_mib = commit.headroom() >> 20,
            floor_mib = DRAWN_LOW_COMMIT_HEADROOM_BYTES >> 20,
            resume_mib = DRAWN_RESUME_COMMIT_HEADROOM_BYTES >> 20,
            "pipelines: Windows commit headroom fell below 4 GiB; pausing drawn-pipeline and quad mask variant retention to avoid OOM until it is back to 6 GiB"
        );
    } else {
        tracing::info!(
            used_mib = commit.used >> 20,
            limit_mib = commit.limit >> 20,
            headroom_mib = commit.headroom() >> 20,
            "pipelines: drawn-pipeline and quad mask variant retention {}",
            if paused {
                "paused again (Windows commit headroom below 4 GiB)"
            } else {
                "resumed (Windows commit headroom back to 6 GiB or more)"
            }
        );
    }
}

fn drawn_before(key: &str) -> bool {
    static DRAWN: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    DRAWN
        .get_or_init(|| {
            refresh_drawn_commit_guard();
            let mut drawn = super::created::drawn();
            tracing::info!(
                count = drawn.len(),
                "pipelines: graphics pipelines draws asked for in earlier runs are kept resident (LARP_KEEP_DRAWN_PIPELINES=0 to disable)"
            );
            // FIRSTDRAW-1: and those of the shipped list, a new install has none of its own.
            let shipped = shipped::kept(&drawn, total_ram_gib());
            drawn.extend(shipped);
            // (FIRSTDRAW-2: with either switch off, the budget as before the list was shipped.)
            if shipped::on() && keep_drawn_pipelines_enabled() {
                admit::reserve(drawn.len() as u64);
            }
            drawn
        })
        .contains(key)
}

/// The host pipeline [`Pending::make`] ends with for a pipeline, or `None`
/// if it was passed over for its blob and released ([`Pending::release_if_unasked`]).
///
/// `skip`: the warm manifest passes it over (`super::manifest::Warm::Skip`)
/// without describing it; otherwise `describe` makes it, loads it or passes
/// it over for its blob on disk (`super::blobs::unless_on_disk`), returning
/// what it made and whether it passed it over. Passed over either way, it is
/// released only if nothing asked for it meanwhile: the warming decision was
/// taken before (`Pending::needs_blob_only`), and a draw that asked since
/// then, under the queue's lock, makes `release` refuse, so the pipeline is
/// made here (`host`) rather than left unmade for a draw waiting for it.
fn warm_or_make<T>(
    skip: bool,
    describe: impl FnOnce() -> (Option<T>, bool),
    release: impl FnOnce() -> bool,
    host: impl FnOnce() -> Option<T>,
) -> Option<Option<T>> {
    let (made, passed) = if skip { (None, true) } else { describe() };
    if !passed {
        return Some(made);
    }
    if release() {
        return None;
    }
    Some(host())
}

/// Which counters a pipeline [`warm_or_make`] passed over adds to:
/// `super::blobs::PASSED_OVER`, and `super::manifest::SKIPPED` when the warm
/// manifest passed it over (`skip`). Neither unless it was `released`: one a
/// draw asked for meanwhile is made after all, and is counted as made.
fn passed_over_counted(skip: bool, released: bool) -> (bool, bool) {
    (released, released && skip)
}

/// Forgets what this thread's last description left for the warm manifest
/// (`super::blobs::take_last_name`, `super::samplers::take_run_own`), before
/// [`Pending::make`] describes a pipeline: what it notes is that pipeline's.
fn forget_described() {
    let _ = super::blobs::take_last_name();
    let _ = super::samplers::take_run_own();
}

/// Whether a quad mask variant is kept resident once made: yes, unless the
/// Windows commit headroom fell below the drawn-pipeline floor
/// ([`refresh_drawn_commit_guard`]), which pauses this retention as it does
/// the drawn pipelines'.
fn keeps_quad_variant(is_quad_variant: bool, commit_low: bool) -> bool {
    kept_under_commit_guard(is_quad_variant, commit_low)
}

/// Whether a pipeline `wanted` resident is kept: not while the Windows
/// commit headroom is below the drawn-pipeline floor
/// ([`refresh_drawn_commit_guard`]). The one guard of the quad mask variants
/// ([`keeps_quad_variant`]) and of the world's load (`LARP_KEEP_WORLD_LOAD`,
/// [`world_load_may_mark`]).
fn kept_under_commit_guard(wanted: bool, commit_low: bool) -> bool {
    wanted && !commit_low
}

fn keep_drawn_pipeline(key: &str) -> bool {
    keep_drawn_pipelines_enabled() && !DRAWN_COMMIT_LOW.load(Ordering::Relaxed) && drawn_before(key)
}

/// Whether the last look at the system's memory found it low, for caches elsewhere that give
/// their memory back then (`crate::mips`' read buffers): two loads, nothing is read here.
pub(crate) fn commit_low_now() -> bool {
    DRAWN_COMMIT_LOW.load(Ordering::Relaxed) || crate::cpuhelp::ram_low()
}

/// Sets the startup policy before any host pipelines are created.
pub fn configure_graphics_pipeline_residency(keep: bool) {
    if KEEP_GRAPHICS_PIPELINES.set(keep).is_ok() {
        tracing::info!(keep_graphics_pipelines = keep, "pipelines: graphics pipeline residency");
        if keep {
            if let Some(commit) = SystemCommit::sample() {
                commit.report(STARTUP_COMMIT_HEADROOM_BYTES, "startup");
            } else {
                tracing::warn!("resident graphics pipelines: could not read Windows system commit");
            }
        }
    }
}

fn keep_graphics_pipelines() -> bool {
    KEEP_GRAPHICS_PIPELINES.get().copied().unwrap_or(false)
}

/// LARP-RAM-CUT-1 (D86): the most graphics pipelines kept alive by
/// `LARP_KEEP_GRAPHICS_PIPELINES=1` (`LARP_RAM_KEEP_CAP`; unset or 0 = no
/// cap, the old path). Each one alive holds the driver's code and state for
/// it in the process's RAM: the 12-11 count run kept 97,419 and the NVIDIA
/// driver's rows grew 2.0 -> 6.3 GB while they were made (14:34:26-14:38:26),
/// the compiler's 0.85 -> 1.95 GB; 3,539 of them had ever been drawn.
fn keep_cap() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| keep_cap_of(std::env::var("LARP_RAM_KEEP_CAP").ok().as_deref()))
}

fn keep_cap_of(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0)
}

/// `LARP_RAM_KEEP_CAP_QUAD` (on by default since 21 Dec): the cap also stops the prewarmed quad
/// mask variants (`0`: they keep their own rule).
fn keep_cap_quad() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on_unless_off("LARP_RAM_KEEP_CAP_QUAD"))
}

/// Whether a quad mask variant is refused its keeping by the cap: the
/// switch on, a cap set and reached, and no earlier run drew it.
fn quad_under_cap(on: bool, drawn_before: bool, kept: u64, cap: u64) -> bool {
    on && !drawn_before && cap != 0 && kept >= cap
}

/// PIPELINE-SPEED-1: whether a graphics pipeline made now belongs to the CPU helper's count
/// of pipelines not kept for low memory although "keep every graphics pipeline" no longer
/// applies to it (`keep_all` false: the cap is reached): the helper and the keep switch on,
/// and the helper's low mark set. Under the cap the count is taken where it always was.
fn past_cap_unkept(helper: bool, compute: bool, keep_switch: bool, keep_all: bool, ram_low: bool) -> bool {
    helper && !compute && keep_switch && !keep_all && ram_low
}

/// Whether "keep every graphics pipeline" still applies with `kept` alive.
fn keep_all_under_cap(keep_all: bool, kept: u64, cap: u64) -> bool {
    keep_all && (cap == 0 || kept < cap)
}

/// For the RAM count's line: graphics pipelines kept, compute kept,
/// released once made, the cap (0 = none).
pub(crate) fn ram_counts() -> [u64; 4] {
    [
        KEPT_FOR_DRAWS.load(Ordering::Relaxed),
        KEPT_COMPUTE.load(Ordering::Relaxed),
        RELEASED.load(Ordering::Relaxed),
        keep_cap(),
    ]
}

/// Whether every graphics pipeline is kept (`LARP_KEEP_GRAPHICS_PIPELINES=1`).
pub(crate) fn keeps_all_graphics() -> bool {
    keep_graphics_pipelines()
}

/// Whether a made pipeline is kept whatever asks for it: a compute one, and a
/// graphics one with `LARP_KEEP_GRAPHICS_PIPELINES=1` unless the CPU helper's
/// memory class paused that (`paused`).
pub(crate) fn always_keep(compute: bool, keep_all: bool, paused: bool) -> bool {
    compute || (keep_all && !paused)
}

/// Whether a graphics pipeline made now is kept by the keep switch (the CPU
/// helper's positive control).
pub(crate) fn graphics_kept_now() -> bool {
    graphics_kept_under(crate::cpuhelp::keep_paused())
}

/// [`graphics_kept_now`] for a pause given by the caller instead of read: the CPU helper's
/// self-test asks what a low reading would decide without making one (PIPELINE-SPEED-1).
pub(crate) fn graphics_kept_under(paused: bool) -> bool {
    let keep_all = keep_all_under_cap(keep_graphics_pipelines(), KEPT_FOR_DRAWS.load(Ordering::Relaxed), keep_cap());
    always_keep(false, keep_all, paused)
}

struct SystemCommit {
    used: u64,
    limit: u64,
    /// The commit limit the page files can grow to: the limit and what
    /// they can still grow ([`page_file_growth`]), read at one moment.
    /// Windows extends a page file below its maximum on demand, so part of
    /// it is commit the limit does not show yet (#2446); and as a file
    /// grows, the limit takes what the growth gives up, so the sum stays
    /// what it was and an older reading of it holds against a fresh limit.
    ceiling: u64,
}

/// One page file: its size now, the most Windows may grow it to, and the
/// free space on its volume (all bytes).
#[derive(Clone, Copy, Debug)]
struct PageFile {
    size: u64,
    most: u64,
    volume_free: u64,
}

/// How much `files` can still grow: per file, its maximum less its size
/// now, never more than its volume's free space (a volume shared by two
/// files is counted once).
fn growth_of(files: &[(PageFile, char)]) -> u64 {
    let mut per_volume: Vec<(char, u64, u64)> = Vec::new();
    for &(f, volume) in files {
        let grows = f.most.saturating_sub(f.size);
        match per_volume.iter_mut().find(|v| v.0 == volume) {
            Some(v) => v.1 = v.1.saturating_add(grows),
            None => per_volume.push((volume, grows, f.volume_free)),
        }
    }
    per_volume.iter().fold(0u64, |sum, &(_, grows, free)| {
        sum.saturating_add(grows.min(free))
    })
}

/// The drive letter of a page file named as the system names it
/// (`\??\C:\pagefile.sys`).
fn page_file_volume(name: &str) -> Option<char> {
    let path = name.strip_prefix("\\??\\").unwrap_or(name);
    let mut chars = path.chars();
    match (chars.next(), chars.next()) {
        (Some(letter), Some(':')) if letter.is_ascii_alphabetic() => {
            Some(letter.to_ascii_uppercase())
        }
        _ => None,
    }
}

/// [`SystemCommit::ceiling`], `limit` (read now) and [`page_file_growth`]
/// added, read at most once every [`COMMIT_SAMPLE_INTERVAL`]: the guard is
/// refreshed from pipeline workers every [`DRAWN_COMMIT_CHECK_STRIDE`]
/// pipelines kept, and the page files' query with a free-space query per
/// volume is not for every one of those. The sum, not the growth, is kept:
/// a page file that grows after the reading moves commit from the growth
/// to the limit, and a kept growth added to the fresh limit would count it
/// twice.
fn commit_ceiling_cached(limit: u64) -> u64 {
    static LAST: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    cached(&LAST, Instant::now(), COMMIT_SAMPLE_INTERVAL, || {
        limit.saturating_add(page_file_growth())
    })
}

/// The value in `cell` if it was read less than `every` before `now`, else
/// `read()`, kept with `now`. Readers that find it due at once wait on the
/// lock and take the one fresh reading.
fn cached<T: Copy>(
    cell: &Mutex<Option<(Instant, T)>>,
    now: Instant,
    every: Duration,
    read: impl FnOnce() -> T,
) -> T {
    let mut last = cell.lock().unwrap_or_else(|e| e.into_inner());
    match *last {
        Some((at, value)) if now.saturating_duration_since(at) < every => value,
        _ => {
            let value = read();
            *last = Some((now, value));
            value
        }
    }
}

/// How much the system's page files can still grow (`SystemPageFileInformationEx`:
/// each file's size now and maximum, a system-managed one's included),
/// capped by its volume's free space. 0 if it cannot be read: the reading
/// without it, the safe side.
fn page_file_growth() -> u64 {
    #[repr(C)]
    struct UnicodeString {
        length: u16,
        maximum_length: u16,
        buffer: *const u16,
    }
    #[repr(C)]
    struct PageFileInformationEx {
        next_entry_offset: u32,
        total_size: u32,
        total_in_use: u32,
        peak_usage: u32,
        page_file_name: UnicodeString,
        minimum_size: u32,
        maximum_size: u32,
    }
    const SYSTEM_PAGE_FILE_INFORMATION_EX: u32 = 144;
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtQuerySystemInformation(
            class: u32,
            info: *mut std::ffi::c_void,
            length: u32,
            returned: *mut u32,
        ) -> i32;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            root: *const u16,
            free_to_caller: *mut u64,
            total: *mut u64,
            free: *mut u64,
        ) -> i32;
    }
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
    // SAFETY: a plain query into a local.
    let page = unsafe {
        let mut info: SYSTEM_INFO = std::mem::zeroed();
        GetSystemInfo(&mut info);
        u64::from(info.dwPageSize)
    };
    /// `STATUS_INFO_LENGTH_MISMATCH`: the buffer is too small for the list.
    const LENGTH_MISMATCH: i32 = 0xC000_0004_u32 as i32;
    // u64s keep the entries (pointers inside) aligned. 4 KiB holds about a
    // hundred files; a longer list is asked for again in a buffer its size.
    let mut buffer = vec![0u64; 512];
    let mut returned = 0u32;
    let mut status = 0;
    for _ in 0..3 {
        // SAFETY: the buffer and its byte length describe writable memory.
        status = unsafe {
            NtQuerySystemInformation(
                SYSTEM_PAGE_FILE_INFORMATION_EX,
                buffer.as_mut_ptr().cast(),
                (buffer.len() * 8) as u32,
                &mut returned,
            )
        };
        if status != LENGTH_MISMATCH {
            break;
        }
        let wanted = (returned as usize).div_ceil(8).max(buffer.len() * 2);
        buffer = vec![0u64; wanted];
    }
    if status < 0 || returned == 0 || page == 0 {
        tracing::debug!(
            status = format_args!("{status:#x}"),
            returned,
            "pipelines: the page files' sizes are not read; the commit guard counts no growth"
        );
        return 0;
    }
    let bytes = (returned as usize).min(buffer.len() * 8);
    let base = buffer.as_ptr().cast::<u8>();
    let mut files = Vec::new();
    let entries = entry_offsets(bytes, size_of::<PageFileInformationEx>(), |at| {
        // SAFETY: inside the buffer: `entry_offsets` asks only where a whole
        // entry fits; its first field, 8-aligned.
        unsafe { base.add(at).cast::<u32>().read() }
    });
    for at in entries {
        // SAFETY: an entry the system wrote inside the buffer, 8-aligned.
        let entry = unsafe { &*base.add(at).cast::<PageFileInformationEx>() };
        // SAFETY: the name the system points the entry at, `length` bytes.
        let name = unsafe {
            String::from_utf16_lossy(std::slice::from_raw_parts(
                entry.page_file_name.buffer,
                usize::from(entry.page_file_name.length) / 2,
            ))
        };
        if let Some(volume) = page_file_volume(&name) {
            let root: Vec<u16> = format!("{volume}:\\").encode_utf16().chain([0]).collect();
            let mut free = 0u64;
            // SAFETY: a NUL-terminated root and a local to write.
            let known = unsafe {
                GetDiskFreeSpaceExW(
                    root.as_ptr(),
                    &mut free,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            } != 0;
            let file = PageFile {
                size: u64::from(entry.total_size) * page,
                most: u64::from(entry.maximum_size) * page,
                volume_free: if known { free } else { 0 },
            };
            files.push((file, volume));
        } else if !UNNAMED_SAID.swap(true, Ordering::Relaxed) {
            // The system names page files `\??\X:\...`; one named another
            // way (a volume device path) has its growth not counted.
            tracing::debug!(name = %name, "pipelines: a page file named without a drive letter; its growth is not counted");
        }
    }
    growth_of(&files)
}

static UNNAMED_SAID: AtomicBool = AtomicBool::new(false);

/// Where the entries of a list the system wrote lie: `bytes` long, entries
/// of `entry` bytes, each giving (`next`, from its place) how far on the
/// next one begins (0: the last). Only entries that fit whole are given;
/// an offset that would not move past the entry (a loop or an overlap)
/// ends the walk.
pub(crate) fn entry_offsets(bytes: usize, entry: usize, next: impl Fn(usize) -> u32) -> Vec<usize> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at.checked_add(entry).is_some_and(|end| end <= bytes) {
        out.push(at);
        let step = next(at) as usize;
        if step < entry {
            break;
        }
        at += step;
    }
    out
}

impl SystemCommit {
    fn sample() -> Option<Self> {
        let (used, limit) = crate::host::system_commit()?;
        Some(Self {
            used,
            limit,
            ceiling: commit_ceiling_cached(limit),
        })
    }

    /// What the page files can still grow by, as of [`Self::ceiling`].
    fn growable(&self) -> u64 {
        self.ceiling.saturating_sub(self.limit)
    }

    /// The commit still to be had: up to the limit the page files can grow
    /// to (Windows grows them as commit nears the limit); never less than
    /// up to the limit now.
    fn headroom(&self) -> u64 {
        self.ceiling.max(self.limit).saturating_sub(self.used)
    }

    fn report(&self, threshold: u64, phase: &str) {
        let used_mib = self.used >> 20;
        let limit_mib = self.limit >> 20;
        let page_file_can_grow_mib = self.growable() >> 20;
        let headroom_mib = self.headroom() >> 20;
        if self.headroom() < threshold {
            tracing::warn!(
                phase,
                used_mib,
                limit_mib,
                page_file_can_grow_mib,
                headroom_mib,
                warning_below_mib = threshold >> 20,
                "resident graphics pipelines: Windows commit headroom is low. Close other apps, check the Windows page file, or disable pipeline retention and restart."
            );
        } else {
            tracing::info!(
                phase,
                used_mib,
                limit_mib,
                page_file_can_grow_mib,
                headroom_mib,
                "resident graphics pipelines: Windows system commit"
            );
        }
    }
}

/// Graphics pipelines kept for draws, including those retained at warmup, compute
/// pipelines (all kept), and the graphics pipelines released as soon as
/// made because nothing had asked ([`Pending::make`]).
static KEPT_FOR_DRAWS: AtomicU64 = AtomicU64::new(0);
static KEPT_COMPUTE: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);

/// UNNEEDED-WORK-1 (vfrcp-larp #4037, GPL-3.0-or-later): `LARP_PIPELINE_FASTPATHS` (launch,
/// on by default since 21 Dec, `0` turns it off): a pipeline done takes its lock ([`Pending::done`]) to wake its waiters only when a thread
/// waits ([`DONE_WAITERS`]), and two more lookups skip their lock (`samplers.rs`,
/// `shader_replace.rs`). No wake-up is lost: a waiter counts itself (SeqCst) before it locks and
/// looks; the maker sets the pipeline, fences (SeqCst) and reads the count. Off: every pipeline
/// done locks and wakes, as before.
pub(crate) fn pipeline_fastpaths() -> bool {
    #[cfg(test)]
    if let Some(value) = larp_core::switch::override_raw("LARP_PIPELINE_FASTPATHS") {
        return larp_core::switch::on_unless_off_in("LARP_PIPELINE_FASTPATHS", value.as_deref().map(std::ffi::OsStr::new));
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on_unless_off("LARP_PIPELINE_FASTPATHS"))
}

/// #4037: threads waiting for any pipeline (counted only with `LARP_PIPELINE_FASTPATHS`).
static DONE_WAITERS: AtomicUsize = AtomicUsize::new(0);

/// #4037: one thread counted in `waiters` for as long as it waits.
struct DoneWaiter<'a>(Option<&'a AtomicUsize>);

impl<'a> DoneWaiter<'a> {
    fn enter_in(waiters: &'a AtomicUsize, on: bool) -> Self {
        if !on {
            return Self(None);
        }
        waiters.fetch_add(1, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);
        Self(Some(waiters))
    }

    fn enter() -> DoneWaiter<'static> {
        DoneWaiter::enter_in(&DONE_WAITERS, pipeline_fastpaths())
    }
}

impl Drop for DoneWaiter<'_> {
    fn drop(&mut self) {
        if let Some(waiters) = self.0 {
            waiters.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Wakes the threads waiting on `done` for a pipeline just finished: always without the switch;
/// with it, only when `waiters` counts one.
fn notify_done_in(waiters: &AtomicUsize, done: &(Mutex<()>, Condvar), on: bool) {
    if on {
        std::sync::atomic::fence(Ordering::SeqCst);
        if waiters.load(Ordering::SeqCst) == 0 {
            return;
        }
    }
    let (lock, cond) = done;
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    cond.notify_all();
}

/// Wakes the threads waiting for `p`, and no other pipeline's (upstream #470).
fn notify_done(p: &Pending) {
    notify_done_in(&DONE_WAITERS, &p.done, pipeline_fastpaths());
}

/// Worker state each updated on its own does not share a cache line (upstream #470).
#[repr(align(64))]
struct Aligned<T>(T);

impl<T> std::ops::Deref for Aligned<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

/// Waiting allowed per title frame, over all threads.
const WAIT_BUDGET: Duration = Duration::from_millis(500);

/// Pipelines queued and not made yet.
static WAITING: Aligned<AtomicU64> = Aligned(AtomicU64::new(0));

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// Non-blocking peek of `p`'s host pipeline: returns `Some` only if already
/// made, without queuing, waiting, or updating drop state.
pub(crate) fn peek(p: &Pending) -> Option<&HostPipeline> {
    p.made.get()?.as_ref()
}

/// `LARP_RAM_PIPELINE_IDLE`: whether made pipelines may be let go for want of a draw.
pub(crate) fn lets_idle_go() -> bool {
    idle::on()
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    ready_or_skip(p, false)
}

/// [`ready`] for an optional variant ([`Pending::spec_of`]), whose caller draws with the
/// program's own pipeline while this one is not made. With `LARP_VARIANT_NO_WAIT=1`
/// ([`variant_no_wait`]) it is queued and never waited for; off, as [`ready`].
pub(crate) fn ready_variant(p: &Arc<Pending>) -> Option<&HostPipeline> {
    ready_or_skip(p, variant_no_wait())
}

/// Optional mesh prepass: enqueue without waiting, regardless of other variant policy.
pub(crate) fn ready_prepass(p: &Arc<Pending>) -> Option<&HostPipeline> {
    ready_or_skip(p, true)
}

/// [`ready`]; with `skip`, one not made yet is queued and answered `None` at once.
fn ready_or_skip(p: &Arc<Pending>, skip: bool) -> Option<&HostPipeline> {
    let frame = crate::frame::current();
    // MEM-PRO2 round 3 (`LARP_RAM_PIPELINE_IDLE`): the frame of this ask; the first ask of one
    // released for being idle queues those used beside it, and its wait is counted when this
    // returns. Off: one load.
    let _idle_wait = if idle::on() { idle::asked(p, frame) } else { None };
    if p.asked.load(Ordering::Relaxed) == u64::MAX
        && p.asked.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        if let Some(base) = &p.base {
            // The next start makes the variant with its pipeline ([`listed`]).
            super::created::note_quad(&base.key);
        }
        if p.computes() {
            // COMPILE-SPEED-1: the next start's first set ([`is_first`]); nothing with it off.
            note_dispatched(&p.key);
        }
        if !p.computes() {
            // The next start keeps it resident once made ([`drawn_before`]).
            super::created::note_drawn(&p.key);
            // The CPU helper: its successors in the first-use order are made
            // ahead ([`ahead_step`]). Off: nothing.
            if crate::cpuhelp::pipelines_on() {
                note_first_use(&p.key);
            }
            // PIPELINE-SPEED-1 (`LARP_PIPELINE_STREAM`): those let go that follow it in the
            // first-use order are queued again. Nothing let go (and off): one load.
            stream::first_use(&p.key);
        }
        // WARMFIRST (`LARP_LOAD_AHEAD`): counted if it was queued ahead; those after it in the
        // first-use order of earlier runs are queued ahead. Off: one load.
        if loadahead::on() {
            loadahead::first_ask(p);
        }
    }
    if p.made.get().is_none() {
        // PIPELINE-SPEED-1 (`LARP_PIPELINE_STREAM`): a held pipeline becomes the made one at
        // its first ask; one let go is waited for below, counted with its time when this
        // block ends. Off: one load, and only here, where the pipeline is not made.
        let _stream_wait = if stream::on() {
            if p.take_held() {
                return p.made.get()?.as_ref();
            }
            (p.stream_bits.load(Ordering::Relaxed) & STREAM_GONE != 0)
                .then(|| StreamWait { p: p.as_ref(), since: Instant::now() })
        } else {
            None
        };
        // A worker already owns this optional PSO. Do not initialize the worker pool,
        // touch the driver, or acquire the queue lock just to ask again. A later draw
        // retries if this worker releases its claim without producing the pipeline.
        if skip && p.queue_state.load(Ordering::Acquire) == MAKING {
            return p.made.get()?.as_ref();
        }
        // `LARP_VARIANT_NO_WAIT`: with no workers, `start` would make it here, on the drawing
        // thread; an optional variant is then never made (the program's own is drawn).
        if skip && !workers() {
            return None;
        }
        // COMPILE-SPEED-1 (`LARP_WARM_FIRST`): read before the ask queues it.
        let was_queued = warm_first() != WarmFirst::Off && p.queue_state.load(Ordering::Relaxed) != NOT_QUEUED;
        start(p, REQUESTED);
        if skip {
            return p.made.get()?.as_ref();
        }
        // (upstream ebd92b72, #1642) With no workers `start` made it here, on this thread: no
        // budget or wait to apply.
        if p.made.get().is_some() {
            return p.made.get()?.as_ref();
        }
        // (`LARP_PIPELINE_WAIT_DROPS=N`, #4597: N budgeted drops before the full wait; unset or
        // 1: the one drop as before.) Its first N asks see a pipeline never dropped.
        let drops = pipeline_wait_drops();
        let fresh = AtomicU64::new(NO_DROPPED_FRAME);
        let dropped_frame =
            if drops > 1 && p.budget_drops.load(Ordering::Relaxed) < drops { &fresh } else { &p.dropped_frame };
        match run_budgeted_wait(
            p.lasting(),
            p.base.is_some(),
            dropped_frame,
            frame,
            pipeline_wait_budget(),
            quad_variant_waits() || warm_first_variant_waits(warm_first(), was_queued),
            |budget| wait_budgeted(p, frame, budget),
            || {
                let made = p.made.get().is_some();
                if !made {
                    // This pipeline has now lost a draw to the budget in this frame: a later
                    // frame's ask waits in full (below), so an unknown one-time draw can only
                    // be lost once, never forever; asks again in this frame skip at once
                    // (upstream ebd92b72). LARP_ASYNC_PIPELINES' once-mode reads `dropped_once`.
                    record_budget_miss(&p.dropped_frame, frame);
                    p.dropped_once.store(true, Ordering::Relaxed);
                    if drops > 1 {
                        p.budget_drops.fetch_add(1, Ordering::Relaxed);
                    }
                }
                made
            },
        ) {
            BudgetedWait::SkipQuadVariant => {
                // `quad_mask` variant: `draw::State::quad_pipeline` seamlessly falls
                // back to the already-compiled `base` pipeline while workers compile
                // this variant in the background. Spend 0 ms of the frame's wait
                // budget so normal pipelines keep the full budget.
            }
            BudgetedWait::SkipInFlight => {
                // Already queued and dropped earlier in this frame: return `None`
                // immediately (0 us) without spending more frame budget or
                // escalating into a same-frame `wait_for` / inline `claim()`.
            }
            BudgetedWait::Wait(_) => {
                // `run_budgeted_wait` already ran `wait_budgeted` and recorded the miss.
            }
            BudgetedWait::DefaultPath => {
                if waits_for_all() {
                    // LARP_ASYNC_PIPELINES (#2673): once the world is loaded,
                    // non-lasting graphics pipelines build on the background
                    // workers instead of stalling this thread in wait_for.
                    // `once` bounds the miss to the first use (dropped_once);
                    // `1`/`repeat` allows repeated skips. lasting() (compute +
                    // skin-bake, the lighting/LUT caches) and pre-world-load
                    // always wait. Off (default): today's synchronous wait_for.
                    let mode = async_pipelines();
                    if mode != AsyncPipelines::Off {
                        ASYNC_ASKS.fetch_add(1, Ordering::Relaxed);
                    }
                    if mode == AsyncPipelines::Off
                        || !claim_async_skip(
                            p.lasting(),
                            world_loaded(),
                            &p.dropped_once,
                            mode == AsyncPipelines::Repeat,
                        )
                    {
                        wait_for(p, frame);
                    } else {
                        ASYNC_SKIPS.fetch_add(1, Ordering::Relaxed);
                    }
                } else {
                    wait(p, frame);
                    if p.made.get().is_none() && p.lasting() && p.asked.load(Ordering::Relaxed) == frame {
                        wait_lasting(p, frame);
                    }
                }
            }
        }
    }
    p.made.get()?.as_ref()
}

/// [`stream`]: a draw's wait for a pipeline that was let go, said when the ask returns.
struct StreamWait<'a> {
    p: &'a Pending,
    since: Instant,
}

impl Drop for StreamWait<'_> {
    fn drop(&mut self) {
        let made = self.p.is_made();
        // A draw dropped for the frame's budget asks again every frame: one wait a pipeline.
        let first = self.p.stream_bits.fetch_or(STREAM_WAITED, Ordering::Relaxed) & STREAM_WAITED == 0;
        if made {
            self.p.stream_bits.fetch_and(!(STREAM_GONE | STREAM_WAITED), Ordering::Relaxed);
        }
        stream::waited(&self.p.key, self.since.elapsed(), made, first);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BudgetedWait {
    SkipQuadVariant,
    SkipInFlight,
    Wait(Duration),
    DefaultPath,
}

/// Wait policy for pipelines not yet ready in [`ready`]:
///
/// - `lasting` pipelines (compute + `BAKE_PIXEL_SHADERS`, including lasting
///   quad mask variants) always use `DefaultPath`.
/// - Non-lasting quad mask variants are never waited for unless
///   `LARP_QUAD_VARIANT_WAIT=1` ([`quad_variant_waits`], #1640) — and even then
///   skip the budget under `LARP_PIPELINE_WAIT_MS` (#1277) because
///   `draw::State::quad_pipeline` falls back to the base pipeline.
/// - Without `LARP_PIPELINE_WAIT_MS` (unset or `0`), all other pipelines use
///   `DefaultPath`.
/// - Under `LARP_PIPELINE_WAIT_MS > 0`:
///   - First miss (`dropped_frame == NO_DROPPED_FRAME`) spends up to `budget`
///     so fast PSOs still complete in-frame.
///   - Same-frame repeats (`frame <= dropped_frame`, also covering any earlier
///     concurrent frame when a newer frame already missed) take `SkipInFlight`
///     instead of escalating to same-frame `wait_for` / inline `claim()`.
///   - Strictly later frames (`frame > dropped_frame`) fall back to
///     `DefaultPath` to preserve Issue #335 cross-frame protection for unknown
///     one-time passes.
fn budgeted_wait(
    lasting: bool,
    is_quad_variant: bool,
    dropped_frame: u64,
    frame: u64,
    budget: Option<Duration>,
    quad_variant_waits: bool,
) -> BudgetedWait {
    if lasting {
        return BudgetedWait::DefaultPath;
    }
    if is_quad_variant && !quad_variant_waits {
        return BudgetedWait::SkipQuadVariant;
    }
    match budget {
        Some(_) if is_quad_variant => BudgetedWait::SkipQuadVariant,
        Some(d) if dropped_frame == NO_DROPPED_FRAME => BudgetedWait::Wait(d),
        Some(_) if frame <= dropped_frame => BudgetedWait::SkipInFlight,
        _ => BudgetedWait::DefaultPath,
    }
}

/// `LARP_PIPELINE_WAIT_DROPS=<N>` (launch; unset, 0, 1 or not a number: 1, as before; port of
/// larpcity #4597, vfrcp's fork): a non-lasting pipeline not ready within the wait budget
/// (`LARP_PIPELINE_WAIT_MS`) loses its draw up to N times before the next ask waits in full.
/// NOT exact: each drop is a draw not drawn in that frame (a stall traded for a missing draw
/// while it compiles); for the user's sign-off, not in the -Set.
fn pipeline_wait_drops() -> u32 {
    static DROPS: OnceLock<u32> = OnceLock::new();
    *DROPS.get_or_init(|| {
        // More drops remove visible draws. Keep #4597 in differential tests only.
        let drops = if cfg!(test) { parse_wait_drops(std::env::var("LARP_PIPELINE_WAIT_DROPS").ok().as_deref()) } else { 1 };
        if drops > 1 {
            tracing::info!(max_drops = drops, "LARP_PIPELINE_WAIT_DROPS: a pipeline may lose up to {drops} draws to the wait budget (#4597)");
        }
        drops
    })
}

/// [`pipeline_wait_drops`]' value of `raw`. Pure, for testing.
fn parse_wait_drops(raw: Option<&str>) -> u32 {
    raw.and_then(|s| s.trim().parse::<u32>().ok()).filter(|&n| n >= 1).unwrap_or(1)
}

/// Must fail without the switch's rule: the default (1) waits in full after one drop; N=4
/// gives four budgeted waits first.
#[cfg(test)]
#[test]
fn pipeline_wait_drops_defaults_to_one_and_counts_n() {
    assert_eq!(parse_wait_drops(None), 1);
    assert_eq!(parse_wait_drops(Some("")), 1);
    assert_eq!(parse_wait_drops(Some("0")), 1);
    assert_eq!(parse_wait_drops(Some("x")), 1);
    assert_eq!(parse_wait_drops(Some(" 4 ")), 4);
    let b = Some(Duration::from_millis(8));
    // (upstream ebd92b72: a pipeline dropped in frame 10, asked in frame 11)
    let by = |drops: u32, n: u32| budgeted_wait(false, false, if drops >= n { 10 } else { NO_DROPPED_FRAME }, 11, b, false);
    for d in 0..4 {
        assert_eq!(by(d, 4), BudgetedWait::Wait(Duration::from_millis(8)), "drop {d} of 4");
    }
    assert_eq!(by(4, 4), BudgetedWait::DefaultPath);
    assert_eq!(by(1, 1), BudgetedWait::DefaultPath, "the default: one drop");
}

/// Whether a draw waits for its quad mask variant (`Pending::quad_of`)
/// being made, `LARP_QUAD_VARIANT_WAIT=1` (the earlier behaviour). By
/// default it does not: a variant not made yet is made on the thread that
/// waits for it, the title's, a graphics compile of up to 2.7 s in one run
/// at sea with the whole frame held. Drawn with its base pipeline meanwhile,
/// the draw covers the pixels the mask would leave out, for the frames until
/// the workers have made the variant.
fn quad_variant_waits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_QUAD_VARIANT_WAIT").as_deref() == Ok("1");
        if on {
            tracing::info!("pipelines: draws wait for their quad mask variant being made (LARP_QUAD_VARIANT_WAIT)");
        }
        on
    })
}

/// `LARP_VARIANT_NO_WAIT` (launch; on unless set, default since 2026-12-13, user decision; set,
/// on only for `1`, anything else (`0`) off = as before): a draw never waits for an
/// optional variant ([`ready_variant`]: the 64/64 mesh form, the mesh split, `LARP_SPEC`).
/// A variant has no base in its [`Pending`], so without this it is waited for as a required
/// pipeline and made on the drawing thread, its caller's map locked meanwhile: one cold
/// `-ms64` create held a frame for 44.3 s (run play-vir-merged-slots, frame 158082).
/// It also has the variant's shader translated off the drawing thread (`super::optional`), and
/// the callers' record checks made with their maps unlocked (`crate::mesh_repack`).
pub(crate) fn variant_no_wait() -> bool {
    #[cfg(test)]
    if let Some(v) = larp_core::switch::override_raw("LARP_VARIANT_NO_WAIT") {
        return no_wait_of(v.as_deref());
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = match std::env::var("LARP_VARIANT_NO_WAIT") {
            Ok(v) => Some(v),
            Err(std::env::VarError::NotPresent) => None,
            // Set, but no text: not `1`, off as before the default changed.
            Err(std::env::VarError::NotUnicode(_)) => Some(String::new()),
        };
        let on = no_wait_of(raw.as_deref());
        if on {
            let how = if raw.is_some() { "set" } else { "unset, the default since 2026-12-13" };
            tracing::info!("pipelines: optional variants are never waited for, the program's own is used until they are made (LARP_VARIANT_NO_WAIT, {how}; =0 for off)");
        } else {
            tracing::info!("pipelines: optional variants are waited for as before (LARP_VARIANT_NO_WAIT set to {raw:?}; default on since 2026-12-13)");
        }
        on
    })
}

/// [`variant_no_wait`]'s value: unset on (default since 2026-12-13); set, on only for exactly `1`
/// (as before: `0`, ` 1`, `on` are off). Pure, for testing.
fn no_wait_of(raw: Option<&str>) -> bool {
    raw.is_none_or(|v| v == "1")
}

/// Records the latest frame in which a pipeline missed its budgeted wait.
/// Uses a monotonic CAS (`fetch_update`) from `NO_DROPPED_FRAME` to the
/// highest missed frame so out-of-order concurrent misses cannot regress the
/// marker to an earlier frame and re-expose a later already-dropped frame to
/// same-frame `DefaultPath` escalation. Because [`budgeted_wait`] only returns
/// `Wait` while `dropped_frame == NO_DROPPED_FRAME`, only threads already
/// inside a budgeted wait before the first miss publishes can call this; once
/// those in-flight misses settle at `F_max`, every strictly later frame
/// (`frame > F_max`) escalates to `DefaultPath` (#335).
fn record_budget_miss(dropped_frame: &AtomicU64, frame: u64) {
    // Clamp below the sentinel so a pathological `u64::MAX` frame can never
    // re-open `BudgetedWait::Wait`.
    let recorded = frame.min(NO_DROPPED_FRAME - 1);
    let _ = dropped_frame.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
        if cur == NO_DROPPED_FRAME || recorded > cur {
            Some(recorded)
        } else {
            None
        }
    });
}

/// Evaluates [`budgeted_wait`] against a pipeline's `dropped_frame` atomic,
/// invokes `wait_fn` on `BudgetedWait::Wait`, and records the miss via
/// [`record_budget_miss`] if `is_ready()` is still false afterward.
fn run_budgeted_wait(
    lasting: bool,
    is_quad_variant: bool,
    dropped_frame: &AtomicU64,
    frame: u64,
    budget: Option<Duration>,
    quad_variant_waits: bool,
    wait_fn: impl FnOnce(Duration),
    is_ready: impl FnOnce() -> bool,
) -> BudgetedWait {
    let action = budgeted_wait(
        lasting,
        is_quad_variant,
        dropped_frame.load(Ordering::Acquire),
        frame,
        budget,
        quad_variant_waits,
    );
    if let BudgetedWait::Wait(d) = action {
        wait_fn(d);
        if !is_ready() {
            record_budget_miss(dropped_frame, frame);
        }
    }
    action
}

fn parse_wait_budget(raw: Option<&str>) -> Option<Duration> {
    let ms = raw?.trim().parse::<u64>().ok()?;
    (ms > 0).then(|| Duration::from_millis(ms))
}

/// Opt-in per-frame wait budget (`LARP_PIPELINE_WAIT_MS=<ms>`) for
/// non-lasting graphics pipelines. Unset or 0 keeps the default wait path.
fn pipeline_wait_budget() -> Option<Duration> {
    static BUDGET: OnceLock<Option<Duration>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let budget = parse_wait_budget(std::env::var("LARP_PIPELINE_WAIT_MS").ok().as_deref());
        if let Some(d) = budget {
            tracing::info!(
                budget_ms = d.as_millis() as u64,
                "pipelines: graphics pipelines use opt-in per-frame wait budget (LARP_PIPELINE_WAIT_MS)"
            );
        }
        budget
    })
}

/// `LARP_ASYNC_PIPELINES` (#2673): how a pending non-lasting
/// graphics pipeline is treated after the world loads. `Off` (default):
/// today's synchronous `wait_for`. `Once`: skip only the first pending use
/// (`dropped_once`), then wait — upstream's bounded default. `Repeat`
/// (`1`/`on`/`true`/`yes`/`repeat`): repeated async skips — upstream's opt-in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AsyncPipelines {
    Off,
    Once,
    Repeat,
}

fn parse_async_pipelines(raw: Option<&str>) -> AsyncPipelines {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("0") | Some("off") | Some("false") | Some("no") => AsyncPipelines::Off,
        Some("once") | Some("bounded") => AsyncPipelines::Once,
        Some("1") | Some("on") | Some("true") | Some("yes") | Some("repeat") => AsyncPipelines::Repeat,
        Some(_) => {
            tracing::warn!("LARP_ASYNC_PIPELINES: unknown value, read as `once` (bounded); use off, once or 1");
            AsyncPipelines::Once
        }
    }
}

/// The latched mode; a test override is per thread (checked before the latch).
pub(crate) fn async_pipelines() -> AsyncPipelines {
    #[cfg(test)]
    if let Some(v) = larp_core::switch::override_raw("LARP_ASYNC_PIPELINES") {
        return parse_async_pipelines(v.as_deref());
    }
    static MODE: OnceLock<AsyncPipelines> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_async_pipelines(std::env::var("LARP_ASYNC_PIPELINES").ok().as_deref());
        if mode != AsyncPipelines::Off {
            tracing::info!(?mode, "pipelines: non-lasting graphics pipelines build async after world load (LARP_ASYNC_PIPELINES)");
        }
        mode
    })
}

/// Whether the async path is enabled at all (for the Meter hook and report).
pub(crate) fn async_pipelines_on() -> bool {
    async_pipelines() != AsyncPipelines::Off
}

/// Gameplay frames (>= 500 draws) rendered in the current world. Once a world
/// has finished loading (120 gameplay frames after PHASES_DONE), non-lasting
/// graphics pipelines build asynchronously. Returning to a menu/loading
/// screen (3 consecutive <500-draw windows) resets the counter so a newly
/// loaded world/mission gets synchronous first-frame waits again.
static GAMEPLAY_FRAMES: AtomicU64 = AtomicU64::new(0);
static NON_GAMEPLAY_WINDOWS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_gameplay_frames(frames: u64) {
    NON_GAMEPLAY_WINDOWS.store(0, Ordering::Relaxed);
    GAMEPLAY_FRAMES.fetch_add(frames, Ordering::Relaxed);
}

pub(crate) fn note_non_gameplay_window() {
    if NON_GAMEPLAY_WINDOWS.fetch_add(1, Ordering::Relaxed) + 1 >= 3 {
        GAMEPLAY_FRAMES.store(0, Ordering::Relaxed);
    }
}

pub(crate) fn world_loaded() -> bool {
    PHASES_DONE.load(Ordering::Relaxed) && GAMEPLAY_FRAMES.load(Ordering::Relaxed) >= 120
}

/// MEM-PRO2 round 4: whether a world is in play, for [`idle`] and
/// `LARP_RAM_STREAM_IN_PLAY` ([`stream`]). [`world_loaded`]'s gameplay frames are
/// fed only by the Meter with `LARP_ASYNC_PIPELINES` on, which no arm of ours sets:
/// without it the world never counts as loaded and both waited for it for the
/// whole run (pc5-rv46p-tracy: one idle line at frame 1, `watched=0`, nothing
/// released; the stream set its low mark with 8,839 held and let go none). Here:
/// [`world_loaded`], or the title's render phases built, the hold over and
/// [`IN_PLAY_FRAMES`] frames of at least [`IN_PLAY_DRAWS`] draws counted by the
/// progress thread from the frame and draw counters at each look (250 ms); 12
/// low looks in a row (3 s, the Meter's 3 windows) count again from 0.
/// Called by the progress thread only, and only with a switch on that needs it.
fn world_in_play(hold: bool) -> bool {
    static PLAY: Mutex<InPlay> = Mutex::new(InPlay { frame: 0, drawn: 0, frames: 0, low_looks: 0 });
    let mut play = PLAY.lock().unwrap_or_else(|e| e.into_inner());
    let now = (crate::frame::current(), crate::draw::drawn());
    play.look(now.0, now.1);
    world_loaded() || (PHASES_DONE.load(Ordering::Relaxed) && !hold && play.frames >= IN_PLAY_FRAMES)
}

/// [`world_in_play`]: frames of play counted.
const IN_PLAY_FRAMES: u64 = 120;
/// [`world_in_play`]: draws a frame of play has at least (the Meter's mark).
const IN_PLAY_DRAWS: u64 = 500;

/// [`world_in_play`]'s count.
struct InPlay {
    frame: u64,
    drawn: u64,
    frames: u64,
    low_looks: u32,
}

impl InPlay {
    /// One look at the frame and draw counters: the frames since the last look
    /// count as play if they drew [`IN_PLAY_DRAWS`] each on average.
    fn look(&mut self, frame: u64, drawn: u64) {
        let (frames, draws) = (frame.saturating_sub(self.frame), drawn.saturating_sub(self.drawn));
        (self.frame, self.drawn) = (frame, drawn);
        if frames == 0 {
            return;
        }
        if draws >= frames * IN_PLAY_DRAWS {
            self.frames += frames;
            self.low_looks = 0;
        } else {
            self.low_looks += 1;
            if self.low_looks >= 12 {
                self.frames = 0;
            }
        }
    }
}

/// Atomically claims a post-load async skip for a pending graphics pipeline.
/// `Once`: `dropped_once.swap(true, AcqRel)` guarantees at most one thread
/// skips waiting per pending pipeline (the first miss); `Repeat`: repeated
/// skips allowed. lasting or pre-load never skips.
fn claim_async_skip(lasting: bool, loaded: bool, dropped_once: &AtomicBool, repeat: bool) -> bool {
    if lasting || !loaded {
        return false;
    }
    if repeat {
        dropped_once.store(true, Ordering::Relaxed);
        return true;
    }
    !dropped_once.swap(true, Ordering::AcqRel)
}

/// Admission of the async-skip mechanism (only while the switch is on):
/// asks = skips + waits, unaccounted 0. `waits` covers lasting pipelines,
/// pre-world-load, and the bounded second use.
static ASYNC_ASKS: AtomicU64 = AtomicU64::new(0);
static ASYNC_SKIPS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn async_pipelines_report(frames: f64) {
    if !async_pipelines_on() {
        return;
    }
    let asks = ASYNC_ASKS.load(Ordering::Relaxed);
    let skips = ASYNC_SKIPS.load(Ordering::Relaxed);
    let waits = asks.saturating_sub(skips);
    tracing::debug!(
        "async pipelines (LARP_ASYNC_PIPELINES {:?}): {:.2} asks/frame = {:.2} skips + {:.2} waits (unaccounted {}), \
         world_loaded {}, gameplay frames {}",
        async_pipelines(),
        asks as f64 / frames,
        skips as f64 / frames,
        waits as f64 / frames,
        asks - skips - waits,
        world_loaded(),
        GAMEPLAY_FRAMES.load(Ordering::Relaxed),
    );
}

#[cfg(test)]
mod world_load_tests {
    use super::{
        AsyncPipelines, GAMEPLAY_FRAMES, NON_GAMEPLAY_WINDOWS, PHASES_DONE, claim_async_skip,
        IN_PLAY_FRAMES, InPlay, note_gameplay_frames, note_non_gameplay_window, parse_async_pipelines,
        world_loaded,
    };
    use std::sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    struct ResetGuard {
        prev_frames: u64,
        prev_non_gp: u64,
        prev_phases: bool,
    }

    impl Drop for ResetGuard {
        fn drop(&mut self) {
            GAMEPLAY_FRAMES.store(self.prev_frames, Ordering::Relaxed);
            NON_GAMEPLAY_WINDOWS.store(self.prev_non_gp, Ordering::Relaxed);
            PHASES_DONE.store(self.prev_phases, Ordering::Relaxed);
        }
    }

    #[test]
    fn the_world_in_play_is_counted_without_the_async_meter() {
        // MEM-PRO2 round 4: frames of 500+ draws count; 12 low looks reset. Must fail with
        // round 3's gate: nothing here touches GAMEPLAY_FRAMES, which stays 0 without
        // `LARP_ASYNC_PIPELINES`.
        let mut play = InPlay { frame: 0, drawn: 0, frames: 0, low_looks: 0 };
        play.look(10, 10 * 600);
        assert_eq!(play.frames, 10);
        play.look(10, 10 * 600);
        assert_eq!(play.frames, 10, "no frame since the last look: nothing counted");
        play.look(200, 10 * 600 + 190 * 800);
        assert!(play.frames >= IN_PLAY_FRAMES);
        let (mut f, mut d) = (200, 10 * 600 + 190 * 800);
        for _ in 0..11 {
            (f, d) = (f + 10, d + 10 * 50);
            play.look(f, d);
        }
        assert!(play.frames >= IN_PLAY_FRAMES, "11 low looks (a menu glimpse) keep the count");
        play.look(f + 10, d + 10 * 50);
        assert_eq!(play.frames, 0, "the 12th low look: a menu or a load, counted again");
    }

    #[test]
    fn world_loaded_resets_across_menu_and_world_reload() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = ResetGuard {
            prev_frames: GAMEPLAY_FRAMES.swap(0, Ordering::Relaxed),
            prev_non_gp: NON_GAMEPLAY_WINDOWS.swap(0, Ordering::Relaxed),
            prev_phases: PHASES_DONE.swap(false, Ordering::Relaxed),
        };

        // Even >=120 high-draw frames before PHASES_DONE must not unlock async skips.
        note_gameplay_frames(150);
        assert!(!world_loaded());

        PHASES_DONE.store(true, Ordering::Relaxed);
        assert!(world_loaded());

        note_non_gameplay_window();
        note_non_gameplay_window();
        assert!(world_loaded());
        note_non_gameplay_window();
        assert!(!world_loaded());

        note_gameplay_frames(60);
        assert!(!world_loaded());
        note_gameplay_frames(60);
        assert!(world_loaded());
    }

    #[test]
    fn pending_non_lasting_pipeline_bounds_drops_unless_opted_in() {
        let flag = AtomicBool::new(false);
        assert!(!claim_async_skip(false, false, &flag, false));
        assert!(!flag.load(Ordering::Relaxed));
        assert!(!claim_async_skip(true, true, &flag, true));
        assert!(!flag.load(Ordering::Relaxed));
        // Once: bounded to first miss (dropped_once == false), waits on second use.
        assert!(claim_async_skip(false, true, &flag, false));
        assert!(!claim_async_skip(false, true, &flag, false));
        // Repeat (LARP_ASYNC_PIPELINES=1): allows repeated async misses while pending.
        assert!(claim_async_skip(false, true, &flag, true));
    }

    #[test]
    fn concurrent_claim_async_skip_allows_exactly_one_skip_by_default() {
        const THREADS: usize = 8;
        let flag = Arc::new(AtomicBool::new(false));
        let barrier = Arc::new(Barrier::new(THREADS));
        let winners = Arc::new(AtomicUsize::new(0));
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let flag = Arc::clone(&flag);
                let barrier = Arc::clone(&barrier);
                let winners = Arc::clone(&winners);
                std::thread::spawn(move || {
                    barrier.wait();
                    if claim_async_skip(false, true, &flag, false) {
                        winners.fetch_add(1, Ordering::Relaxed);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(winners.load(Ordering::Relaxed), 1);
        assert!(flag.load(Ordering::Relaxed));
    }

    #[test]
    fn async_pipelines_modes_parse_off_once_repeat() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("FALSE"), Some(" no ")] {
            assert_eq!(parse_async_pipelines(off), AsyncPipelines::Off, "{off:?}");
        }
        for once in [Some("once"), Some("bounded"), Some("ONCE")] {
            assert_eq!(parse_async_pipelines(once), AsyncPipelines::Once, "{once:?}");
        }
        for repeat in [Some("1"), Some("on"), Some("true"), Some("yes"), Some("repeat")] {
            assert_eq!(parse_async_pipelines(repeat), AsyncPipelines::Repeat, "{repeat:?}");
        }
        // Unknown reads as the bounded mode, never the aggressive one.
        assert_eq!(parse_async_pipelines(Some("garbage")), AsyncPipelines::Once);
    }
}

/// Whether a draw or dispatch whose pipeline is being made waits for it,
/// however long that takes: nothing is dropped for a pipeline that is
/// being made. On where the title's watchdog can be fed
/// ([`feed_watchdog_at`]: this build of the title); otherwise the frame's
/// budget ([`wait`]) and the waits past it ([`wait_lasting`]).
///
/// Two cold runs dropped the first frames of work the title
/// sets up once and then carries from frame to frame (hair strands, the
/// sky's and the lights' caches), and stayed wrong minutes after every
/// pipeline was made (hair broken, the scene darker); a warm run,
/// same build, dropped almost nothing and was right. A warm run's late
/// pipeline is rare (18 first drops in all of it) and costs one load or
/// compile (a tenth of a second mostly; graphics ones are made on the
/// waiting thread), so it is waited for too.
fn waits_for_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = HEARTBEAT.load(Ordering::Relaxed) != 0;
        tracing::info!(
            on,
            "pipelines: draws and dispatches wait for every pipeline being made, however long (where the title's \
             watchdog is fed)"
        );
        on
    })
}

/// The title's watchdog heartbeat (0: not known for this build).
static HEARTBEAT: AtomicUsize = AtomicUsize::new(0);

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`).
pub(crate) fn feed_watchdog_at(at: usize) {
    HEARTBEAT.store(at, Ordering::Relaxed);
    feeder();
}

/// Whether the watchdog is fed for the whole run and not only while a title
/// thread waits for a pipeline: with GPU-based validation on
/// (`LARP_D3D12_GBV` with the debug layer; [`crate::host::d3d12_gbv_on`]). Validation
/// patches every shader, a pipeline's first use then takes a third of a
/// second to a second with no title thread in [`wait_for`], and the
/// world's first frame outlasts the watchdog's 30 seconds (one run
/// was ended by the watchdog). A frame's time under validation
/// says nothing the watchdog should judge.
fn feeds_always() -> bool {
    crate::host::d3d12_gbv_on()
}

/// Title threads waiting in [`wait_for`] now.
static IN_WAIT: AtomicU64 = AtomicU64::new(0);

/// A stretch of time in which title threads waited for pipelines
/// ([`wait_for`]), from the first wait to the last one's end with less
/// than a second between waits.
struct Episode {
    began: Instant,
    frame: u64,
    /// Library loads and compiles so far when it began, and those made by
    /// title threads ([`MADE_HERE`]).
    made: u64,
    here: u64,
    waits: u64,
    longest: Duration,
    /// When the last wait ended (`None` while one is under way).
    ended: Option<Instant>,
    /// When it was last said while under way ([`tell_episode`]).
    told: Option<Instant>,
}

static EPISODE: Mutex<Option<Episode>> = Mutex::new(None);

/// Library loads and compiles so far.
pub(crate) fn made_so_far() -> u64 {
    super::blobs::MADE.load(Ordering::Relaxed) + super::blobs::LOADED.load(Ordering::Relaxed)
}

/// Episodes under a second, and their milliseconds (said in the
/// "host pipelines: all made" line).
static SHORT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Every microsecond a title thread spent in a pipeline wait scope, sampled
/// or not, including time in a compile past the frame's budget. Sequential
/// waits for one draw add up; the scopes do not nest.
static BLOCKED_US: AtomicU64 = AtomicU64::new(0);

/// [`BLOCKED_US`]: the performance panel takes its rise over the last seconds.
pub(crate) fn blocked_us() -> u64 {
    BLOCKED_US.load(Ordering::Relaxed)
}

/// [`BLOCKED_US`] in ms, for the log.
fn blocked_ms() -> f64 {
    BLOCKED_US.load(Ordering::Relaxed) as f64 / 1e3
}

/// Waits for `p` until it is made: on this thread if no worker has taken
/// it, else until the worker is done. The watchdog is fed meanwhile
/// ([`feeder`]).
///
/// A compute pipeline is made here too, not put at the front of the queue
/// for a worker: in one cold run a thread that waited hid the title's next
/// dispatch, so one pipeline was made at a time (240 compute
/// pipelines, one or two in flight, 7 of the 8 workers idle). With every
/// pipeline queued at creation ([`created`]) the workers are all busy, and
/// a pipeline put at the front waited for one of them to come free; made
/// here, the title's next need is a compiler of its own beside the
/// workers. (The budgeted waits leave compute to the workers: a compile
/// can take many seconds, and those waits can end.)
fn world_wait_limit(enabled: bool, loaded: bool, cull: bool, lasting: bool) -> Option<Duration> {
    (enabled && loaded && !cull).then(|| Duration::from_secs(if lasting { 10 } else { 4 }))
}

#[test]
fn bounded_world_wait_policy() {
    assert_eq!(world_wait_limit(false, true, false, false), None);
    assert_eq!(world_wait_limit(true, false, false, false), None);
    assert_eq!(world_wait_limit(true, true, true, false), None);
    assert_eq!(world_wait_limit(true, true, false, false), Some(Duration::from_secs(4)));
    assert_eq!(world_wait_limit(true, true, false, true), Some(Duration::from_secs(10)));
}

fn wait_for(p: &Arc<Pending>, frame: u64) {
    p.waited_for.store(true, Ordering::Relaxed);
    let _zone = larp_tracy::zone!("pipeline: wait until made");
    feeder();
    if IN_WAIT.fetch_add(1, Ordering::Relaxed) == 0 {
        let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
        match episode.as_mut() {
            Some(e) => e.ended = None,
            None => {
                *episode = Some(Episode {
                    began: Instant::now(),
                    frame,
                    made: made_so_far(),
                    here: MADE_HERE.load(Ordering::Relaxed),
                    waits: 0,
                    longest: Duration::ZERO,
                    ended: None,
                    told: None,
                })
            }
        }
    }
    let started = Instant::now();
    static BOUNDED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *BOUNDED.get_or_init(|| std::env::var("LARP_PSO_WORLD_BOUND").as_deref() == Ok("1"));
    let limit = enabled.then(|| {
        let base = p.base.as_deref().unwrap_or(p);
        world_wait_limit(enabled, world_loaded() && !holding_input(),
            base.shaders.iter().any(|shader| crate::cullfirst::is(shader)), p.lasting())
    }).flatten();
    // A driver call on this thread cannot be interrupted at the deadline.
    let here = limit.is_none() && claim(p);
    if here {
        let _noted = crate::stall::doing(crate::stall::Doing::PipelineMake, frame);
        make_here(p);
    } else {
        let _noted = crate::stall::doing(crate::stall::Doing::PipelineWait, frame);
        // A worker took it ([`claim`] saw it taken, and [`Queue::pop`] set
        // its maker under the same lock): it runs below normal, this thread
        // does not, so it is raised for as long as it makes it.
        boost_maker(p);
        let _waiter = DoneWaiter::enter();
        let (lock, done) = &p.done;
        let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut said = Duration::from_secs(if enabled { 5 } else { 60 });
        let mut retried = false;
        while p.made.get().is_none() {
            let mut delay = Duration::from_secs(1);
            if let Some(max) = limit {
                if p.world_timeout.load(Ordering::Relaxed) { break; }
                let left = max.saturating_sub(started.elapsed());
                if left.is_zero() {
                    if !p.world_timeout.swap(true, Ordering::Relaxed) {
                        tracing::warn!(frame, key = %p.key(), "world PSO wait expired, work skipped until ready");
                    }
                    break;
                }
                delay = delay.min(left);
            }
            held = done.wait_timeout(held, delay).unwrap_or_else(|e| e.into_inner()).0;
            if !retried && p.made.get().is_none() && started.elapsed() >= Duration::from_secs(1)
                && world_loaded() && !holding_input() {
                retried = true;
                drop(held);
                crate::drivercache::long_wait();
                held = lock.lock().unwrap_or_else(|e| e.into_inner());
            }
            if started.elapsed() >= said {
                said *= 2;
                tracing::warn!(
                    s = started.elapsed().as_secs(),
                    being_made = waiting(),
                    shaders = ?p.shaders,
                    "pipeline: a draw or dispatch is still waiting for it"
                );
            }
        }
    }
    let waited = started.elapsed();
    BLOCKED_US.fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
    // The stall-watch: every hard wait over 50 ms said with its create split,
    // and every wait fed to the per-5 s line. Off by default.
    crate::stallwatch::note_wait(
        &p.key(),
        p.computes(),
        crate::stall::thread_id(),
        waited,
        here,
        p.watch_stats(),
        frame,
    );
    if long_in_play(waited, holding_input()) {
        // Said for the first 16 and then at each power of two: which pipeline
        // a frame of the world stood for, and whether this thread made it.
        static SAID: AtomicU64 = AtomicU64::new(0);
        let nth = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if nth <= 16 || nth.is_power_of_two() {
            let (from_blob, compiled) = super::blobs::in_play_counts();
            tracing::info!(
                ms = waited.as_millis() as u64,
                made_by_this_thread = here,
                compute = p.computes(),
                lasting = p.lasting(),
                shaders = ?p.shaders,
                nth,
                frame,
                pso = %p.key(),
                quad = p.base.is_some(),
                base_pso = p.base.as_ref().map(|base| base.key()),
                created_in_play = from_blob.n + compiled.n,
                created_in_play_from_blob = from_blob.n,
                from_blob_driver_ms = format_args!("{:.1}", from_blob.total_ms),
                from_blob_longest_ms = format_args!("{:.1}", from_blob.longest_ms),
                created_in_play_compiled = compiled.n,
                compiled_driver_ms = format_args!("{:.1}", compiled.total_ms),
                compiled_longest_ms = format_args!("{:.1}", compiled.longest_ms),
                blocked_ms_total = format_args!("{:.3}", blocked_ms()),
                "pipeline: a draw or dispatch waited for its pipeline in play"
            );
        }
    }
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = episode.as_mut() {
        e.waits += 1;
        e.longest = e.longest.max(waited);
        if IN_WAIT.fetch_sub(1, Ordering::Relaxed) == 1 {
            e.ended = Some(Instant::now());
        }
    } else {
        IN_WAIT.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A wait for a pipeline long enough to be seen as a hitch.
const LONG_WAIT: Duration = Duration::from_millis(250);

/// Whether a wait of `waited` is said in the log ([`wait_for`]): a long one
/// once the title has its input (while it is held at its menu every draw
/// waits for the pipelines being made, and the count across the top says so).
fn long_in_play(waited: Duration, holding: bool) -> bool {
    !holding && waited >= LONG_WAIT
}

/// Ends the episode if no wait is under way and the last ended a second
/// ago or more: said in a line if it took a second or more.
fn end_episode() {
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_ref() else { return };
    let Some(ended) = e.ended else { return };
    if IN_WAIT.load(Ordering::Relaxed) != 0 || ended.elapsed() < Duration::from_secs(1) {
        return;
    }
    let took = ended.duration_since(e.began);
    if took >= Duration::from_secs(1) {
        let (from_blob, compiled) = super::blobs::in_play_counts();
        tracing::debug!(
            frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
            first_frame = e.frame,
            s = format_args!("{:.1}", took.as_secs_f64()),
            pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
            created_in_play = from_blob.n + compiled.n,
            created_in_play_from_blob = from_blob.n,
            from_blob_driver_ms = format_args!("{:.1}", from_blob.total_ms),
            from_blob_longest_ms = format_args!("{:.1}", from_blob.longest_ms),
            created_in_play_compiled = compiled.n,
            compiled_driver_ms = format_args!("{:.1}", compiled.total_ms),
            compiled_longest_ms = format_args!("{:.1}", compiled.longest_ms),
            blocked_ms_total = format_args!("{:.3}", blocked_ms()),
            waits = e.waits,
            longest_s = format_args!("{:.1}", e.longest.as_secs_f64()),
            still_being_made = waiting(),
            "pipelines: title threads waited for pipelines being made"
        );
    } else {
        SHORT[0].fetch_add(1, Ordering::Relaxed);
        SHORT[1].fetch_add(took.as_millis() as u64, Ordering::Relaxed);
    }
    *episode = None;
}

/// Says an episode under way every 30 s (its end is said by
/// [`end_episode`]; in one run it never ended, and no single wait reached
/// the minute that [`wait_for`] warns at): how long so far, the pipelines
/// made meanwhile (by anyone: loaded or compiled), and who is making what.
fn tell_episode() {
    const EVERY: Duration = Duration::from_secs(30);
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_mut() else { return };
    if e.told.unwrap_or(e.began).elapsed() < EVERY {
        return;
    }
    e.told = Some(Instant::now());
    let workers = WORKERS.load(Ordering::Relaxed);
    let busy = BUSY.load(Ordering::Relaxed);
    tracing::debug!(
        s = e.began.elapsed().as_secs(),
        first_frame = e.frame,
        frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
        pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
        made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
        waits_ended = e.waits,
        title_threads_waiting = IN_WAIT.load(Ordering::Relaxed),
        title_threads_making = HERE_NOW.load(Ordering::Relaxed),
        workers_making = busy,
        workers_idle = workers.saturating_sub(busy),
        being_made = waiting(),
        "pipelines: title threads are waiting for pipelines being made (every 30 s while it lasts)"
    );
}

/// Starts, once, the thread that feeds the title's watchdog twice a second
/// while pipelines are queued or being made ([`WAITING`]) or a title thread
/// waits for one, or all the time ([`feeds_always`]) (its heartbeat changes,
/// as when the title advances: the watchdog ends the title after 30 seconds
/// without a change), and ends the wait episodes ([`end_episode`]).
///
/// While the queue is not empty, and not only while a title thread waits
/// in here: at its start the title maps its memory pool for some hundred
/// frames' worth of time without ending a frame, in no call of ours, and
/// that stretch grows with what the workers compile beside it (2.3 s with
/// every pipeline loaded from its blob in one run; with the blobs refused
/// and compiled anew, 88 s in another, and three more were ended by
/// the watchdog 30 s into it with no wait of ours under way).
fn feeder() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("larp-watchdog-feed".into()).spawn(|| {
            let mut fed = false;
            loop {
                std::thread::sleep(Duration::from_millis(500));
                let at = HEARTBEAT.load(Ordering::Relaxed);
                if at != 0
                    && (WAITING.load(Ordering::Relaxed) != 0
                        || IN_WAIT.load(Ordering::Relaxed) != 0
                        || AT_PHASES.load(Ordering::Relaxed)
                        || feeds_always())
                {
                    // SAFETY: the heartbeat of this build of the title
                    // (`larp_loader::watchdog_heartbeat`), an aligned
                    // 8-byte value in its mapped data; the title only
                    // stores times there and compares them.
                    unsafe { (*(at as *const AtomicU64)).fetch_add(1, Ordering::Relaxed) };
                    FEEDS.fetch_add(1, Ordering::Relaxed);
                    if !fed {
                        fed = true;
                        if feeds_always() {
                            tracing::info!("title's watchdog: fed for the whole run (GPU-based validation is on)");
                        } else {
                            tracing::info!("title's watchdog: fed while pipelines are being made");
                        }
                    }
                }
                end_episode();
                tell_episode();
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "title's watchdog: no thread to feed it");
        }
    });
}

/// Times the watchdog was fed ([`feeder`]).
static FEEDS: AtomicU64 = AtomicU64::new(0);

/// The waits past the frame's budget ([`wait_lasting`]) go only to work
/// the title asks for once (as first made they did not):
///
/// - Only in the frame a pipeline is first asked for. A program the title
///   runs every frame asks again in the next one and loses one frame's
///   output; one it runs once has no next frame. At world entry in one cold run
///   753 pipelines' lasting work and 562 others
///   were dropped in one frame; "made after drops" showed most of them
///   running every frame (CS_ComputeImposterTransform: 16,294 dispatches
///   dropped over 54 frames), and 15 of the 17 waits were lost, at
///   4 s a frame, until the 60 s the run had were gone.
/// - The pipeline waited for goes to the front of the queue: it waited
///   behind the 1,145 asked for before it, which a 4 s wait cannot outlast.
/// - In place of 60 s per run: waits bank a quarter of the time that
///   passes, up to this, so later once-work (a character baked as it
///   streams in) still finds some, and frames are held for no more than a
///   quarter of any long stretch.
const LASTING_BANK: Duration = Duration::from_secs(8);

/// Puts `p`, asked for and not taken by a worker yet, at the front of the queue.
fn bump(p: &Arc<Pending>) {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).promote(p);
}

/// A draw or dispatch keeps what it would write when its pipeline is still
/// being made:
///
/// - A graphics pipeline no worker has taken yet is made by the title's
///   thread that waits for it, within the frame's wait ([`wait`]), not
///   behind the queued ones. In one run the workers were
///   at the compute programs a change had made new (1,757 queued), and the
///   decoration bake's first draw (`PS_BakeDecorations`) waited
///   its 500 ms for one of them to come free and was dropped: its pipeline
///   was made 0.8 s after its first bind, the driver's part in 11 ms.
///   Graphics pipelines took a driver at most 2.1 s in those runs
///   (90% under 0.45 s); compute pipelines up to 14 s (90% under 2.6 s),
///   and are left to the workers.
/// - A draw or dispatch whose loss lasts ([`Pending::lasting`]) waits on
///   past the frame's wait ([`wait_lasting`]).
///
/// Takes `p` from the queue for the calling thread to make, if it is queued
/// and no worker has taken it ([`Queue::pop`] passes it over then); whether
/// it did.
fn claim(p: &Pending) -> bool {
    let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let state = p.queue_state.load(Ordering::Relaxed);
    if state != QUEUED && state != REQUESTED {
        return false;
    }
    p.queue_state.store(MAKING, Ordering::Relaxed);
    true
}

/// Makes `p` on this thread ([`claim`]ed): counted as a worker counts it,
/// and the last one made says the queue ran out as a worker would (in one run
/// title threads made the last ones of world entry, and the "all
/// made" line after it never came).
///
/// Its creation is counted towards the in-play split
/// ([`super::blobs::in_play`]).
fn make_here(p: &Pending) {
    HERE_NOW.fetch_add(1, Ordering::Relaxed);
    // The stall-watch's pipeline-create plant (a positive control): a 1.5 s
    // create the over-50 ms wait line must catch. Off by default.
    let plant = crate::stallwatch::plant_pipeline_ms();
    if plant > 0 {
        std::thread::sleep(Duration::from_millis(plant));
    }
    super::blobs::in_play(|| p.make());
    p.record_watch_stats();
    HERE_NOW.fetch_sub(1, Ordering::Relaxed);
    MADE_HERE.fetch_add(1, Ordering::Relaxed);
    finished(p);
}

/// Pipelines made by the title's threads that waited for them ([`claim`]).
static MADE_HERE: Aligned<AtomicU64> = Aligned(AtomicU64::new(0));
/// Title threads making a pipeline now ([`make_here`]), workers making one
/// now, and workers started ([`workers`]).
static HERE_NOW: Aligned<AtomicU64> = Aligned(AtomicU64::new(0));
static BUSY: Aligned<AtomicU64> = Aligned(AtomicU64::new(0));
static WORKERS: Aligned<AtomicU64> = Aligned(AtomicU64::new(0));

/// Pipelines being made now, by workers and by title threads.
pub(crate) fn making_now() -> u64 {
    BUSY.load(Ordering::Relaxed) + HERE_NOW.load(Ordering::Relaxed)
}

/// What all of a frame's waits past its budget may take ([`wait_lasting`]).
const LASTING_FRAME: Duration = Duration::from_secs(4);

/// Waits on for `p` after the frame's budget ([`wait`]) when what its draw
/// or dispatch writes would be lost for good: up to [`LASTING_FRAME`] for
/// all of a frame's such waits together, and what is banked
/// ([`LASTING_BANK`]), so no frame is held anywhere near the title's watchdog (about 30 s
/// without its main thread advancing, `larp-loader` `hooks`). A compute
/// pipeline is waited for, not made here: one can take a driver many
/// seconds, and a wait can end.
fn wait_lasting(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait past the frame's budget");
    /// The frame `frame_spent` is of; what was taken of it; what is
    /// banked ([`LASTING_BANK`]) and when that was last counted.
    struct Spent {
        frame: u64,
        frame_spent: Duration,
        bank: Option<(Duration, Instant)>,
    }
    static SPENT: Mutex<Spent> = Mutex::new(Spent {
        frame: u64::MAX,
        frame_spent: Duration::ZERO,
        bank: None,
    });
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame != frame {
            (spent.frame, spent.frame_spent) = (frame, Duration::ZERO);
        }
        let now = Instant::now();
        let (banked, at) = spent.bank.unwrap_or((LASTING_BANK, now));
        let room = (banked + now.duration_since(at) / 4).min(LASTING_BANK);
        spent.bank = Some((room, now));
        let left = LASTING_FRAME.saturating_sub(spent.frame_spent).min(room);
        spent.frame_spent += left;
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = banked.saturating_sub(left);
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    if !p.computes() && claim(p) {
        make_here(p);
    } else {
        bump(p);
        until_made(p, started, left);
    }
    let whole = started.elapsed();
    BLOCKED_US.fetch_add(whole.as_micros() as u64, Ordering::Relaxed);
    let waited = whole.min(left);
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame == frame {
            spent.frame_spent = spent.frame_spent.saturating_sub(left - waited);
        }
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = (*banked + (left - waited)).min(LASTING_BANK);
        }
    }
    let kept = p.made.get().is_some();
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::debug!(
            frame,
            ms = waited.as_millis() as u64,
            kept,
            "pipeline: a draw or dispatch whose loss would last waited for it past the frame's budget (the first)"
        );
    });
    KEPT[usize::from(!kept)].fetch_add(1, Ordering::Relaxed);
    KEPT_MS.fetch_add(waited.as_millis() as u64, Ordering::Relaxed);
}

/// Waits past the frames' budgets ([`wait_lasting`]) that ended with the
/// pipeline made, and those that did not; and their milliseconds.
static KEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static KEPT_MS: AtomicU64 = AtomicU64::new(0);

/// Waits until `p` is made or `left` has passed since `started`. At each wake the worker
/// making it, once one has taken it, is raised to normal priority
/// ([`boost_maker`]), outside its completion lock; `made` is looked at under the
/// lock before each wait, and set before the lock is taken to notify, so no
/// notification is missed. A pipeline still queued when the wait begins has
/// no maker to raise, and the next wake may be its own completion: the
/// worker that takes it raises itself then, the ask being made before
/// ([`boost_on_pop`]).
fn until_made(p: &Pending, started: Instant, left: Duration) {
    let _waiter = DoneWaiter::enter();
    let (lock, done) = &p.done;
    loop {
        boost_maker(p);
        let held = lock.lock().unwrap_or_else(|e| e.into_inner());
        if p.made.get().is_some() {
            break;
        }
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        let _ = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner());
    }
}

/// The key of the quad mask variant of the pipeline with `key`.
fn quad_key(key: &str) -> String {
    blake3::hash(format!("{key} quad mask").as_bytes()).to_hex()[..32].to_owned()
}

/// Title pipelines by key: the title's creation of one the list named
/// gets the one queued or made already, and so does a second creation of
/// the same.
static SHARED: Mutex<Option<HashMap<String, Arc<Pending>>>> = Mutex::new(None);

/// The listed pipelines read since the last call ([`listed`]), to the workers: each the one of
/// its key, and after it, where its mark says so, its quad mask variant, which refers to that one
/// even when the title created it at the same time. Their lookups take [`SHARED`] once and their
/// queueing [`QUEUE`] once, not once each (upstream #470); never one while the other is held.
fn queue_listed(batch: &mut Vec<(Arc<Pending>, bool)>, ready: &mut Vec<Arc<Pending>>) {
    if batch.is_empty() {
        return;
    }
    {
        let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let map = shared.get_or_insert_with(HashMap::new);
        for (p, variant) in batch.drain(..) {
            let base = map.entry(p.key.clone()).or_insert(p).clone();
            if variant {
                let quad = Pending::quad_of(&base);
                ready.push(base);
                ready.push(map.entry(quad.key.clone()).or_insert_with(|| Arc::new(quad)).clone());
            } else {
                ready.push(base);
            }
        }
    }
    ready.retain(|p| queueable(p));
    if ready.is_empty() {
        return;
    }
    if !workers() {
        for p in ready.drain(..) {
            start(&p, QUEUED);
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let mut changed = false;
    for p in ready.drain(..) {
        changed |= enqueue(&mut queue, &p, QUEUED);
    }
    drop(queue);
    if changed {
        AVAILABLE.notify_all();
    }
}

/// The one pipeline with `p`'s key.
pub(crate) fn shared(p: Pending) -> Arc<Pending> {
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    shared.get_or_insert_with(HashMap::new).entry(p.key.clone()).or_insert_with(|| Arc::new(p)).clone()
}

/// [`Pending::stream_bits`]: it is counted in [`EFFECT_KEPT`]; [`stream`] let it go and it is
/// not made again yet; [`stream`] queued it again for a draw it foresees.
const STREAM_EFFECT: u8 = 1;
const STREAM_GONE: u8 = 2;
const STREAM_WANTED: u8 = 4;
/// A draw's wait for it was counted since it was let go.
const STREAM_WAITED: u8 = 8;

/// PIPELINE-SPEED-1: drawn pipelines (and quad mask variants of drawn ones) let go during
/// the hold because memory read low ([`Pending::note_unkept_for_low`]): how many, and with
/// `LARP_REKEEP_DRAWN=1` their keys until they are queued again.
static UNKEPT_LOW: AtomicU64 = AtomicU64::new(0);
static UNKEPT_KEYS: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// How often the hold is prolonged to make them again.
const REKEEP_ROUNDS: u32 = 2;

/// PIPELINE-SPEED-1, `LARP_REKEEP_DRAWN` (on unless `0`, read once; opt-in before FIRSTDRAW-1,
/// 22 Dec: on a 16 GB PC memory reads low while the workers compile, so that a first start would
/// keep none of the drawn ones, shipped list or not): a pipeline a draw of an
/// earlier run asked for that the hold made while memory read low is not kept (the commit
/// guard and the CPU helper's low mark pause retention), so its first draw in play waits
/// for it to be made again: a driver load on the drawing thread, seconds when a lock in
/// Windows' shader cache is held. With the switch, when the hold is about to end and
/// memory no longer reads low, those pipelines are queued again and the hold goes on until
/// they are made, now kept under the same commit guard; at most [`REKEEP_ROUNDS`] times,
/// and not at all while memory still reads low (the hold then ends as before, and a line
/// says how many of the first set are not resident). Which pipelines are resident changes,
/// not what any is made from: runtime-only for the warm manifest.
fn rekeep_drawn() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var_os("LARP_REKEEP_DRAWN");
        let on = lows_on_unless_off("LARP_REKEEP_DRAWN", raw.as_deref());
        if raw.is_some() {
            tracing::info!(
                on,
                rounds = REKEEP_ROUNDS,
                "pipelines (LARP_REKEEP_DRAWN): drawn pipelines let go while memory read low during the hold are \
                 queued again before the hold ends"
            );
        }
        on
    })
}

/// Whether the hold goes on for another round: the switch is on, memory does not read low
/// now, some are waiting to be queued again, and the rounds are not used up.
fn rekeep_again(on: bool, low_now: bool, unkept: usize, rounds: u32) -> bool {
    on && !low_now && unkept > 0 && rounds < REKEEP_ROUNDS
}

/// Of the pipelines known to be drawn ([`drawn_before`]: earlier runs' and the shipped list's),
/// how many the title or the list named this run, and how many of those are not resident now.
fn drawn_not_resident() -> (u64, u64) {
    if !keep_drawn_pipelines_enabled() {
        return (0, 0);
    }
    let shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(shared) = shared.as_ref() else { return (0, 0) };
    let (mut known, mut absent) = (0, 0);
    for p in shared.iter().filter(|(key, _)| drawn_before(key)).map(|(_, p)| p) {
        known += 1;
        absent += u64::from(!matches!(p.made.get(), Some(Some(_))) && !p.is_held());
    }
    (known, absent)
}

/// Queues those of `keys` that exist and are not resident; how many.
fn queue_let_go(keys: &[String]) -> u64 {
    let again: Vec<Arc<Pending>> = {
        let shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        keys.iter().filter_map(|key| shared.as_ref()?.get(key).cloned()).collect()
    };
    let mut queued = 0;
    for p in again.iter().filter(|p| p.made.get().is_none() && !p.is_held()) {
        // Not `queue`: that leaves a released one to its first draw.
        start(p, QUEUED);
        queued += 1;
    }
    queued
}

/// FIRSTDRAW-2 (REVIEW-111 A): called once, when the hold is about to end and every listed
/// pipeline that exists is made. The part of the budget still held back is for keys this PC does
/// not have; the speculative ones refused for it alone are queued again, up to the budget, and the
/// hold goes on until they are resident, as they were before a list was shipped. Where the listed
/// ones exist they have taken their part and none is queued. How many listed ones were not made,
/// and how many were queued.
fn take_back_at_hold_end() -> (u64, u64) {
    let (listed_not_made, keys) = admit::take_back();
    if keys.is_empty() {
        return (listed_not_made, 0);
    }
    // One made while memory reads low would not be kept.
    let low_now = DRAWN_COMMIT_LOW.load(Ordering::Relaxed) || crate::cpuhelp::ram_low();
    let queued = if low_now { 0 } else { queue_let_go(&keys) };
    tracing::info!(
        taken_back = queued,
        listed_not_made,
        memory_reads_low_now = low_now,
        "pipelines (LARP_PIPELINE_ADMIT_MB): speculative pipelines refused only for listed ones this PC does not have \
         are made resident after all; the hold goes on until they are made"
    );
    (listed_not_made, queued)
}

/// Called when the hold is about to end. Off: a line if any drawn pipeline was let go for
/// low memory, and the hold ends. On: queues those again and returns true (the hold goes
/// on) while [`rekeep_again`] says so; else says the first set's state and returns false.
fn rekeep_at_hold_end(rounds: &mut u32) -> bool {
    let unkept_total = UNKEPT_LOW.load(Ordering::Relaxed);
    if !rekeep_drawn() {
        if unkept_total > 0 {
            tracing::info!(
                unkept_for_low_memory = unkept_total,
                "pipelines: drawn pipelines (and quad mask variants of drawn ones) made during the hold were not \
                 kept because memory read low; each is made again at its first draw (LARP_REKEEP_DRAWN=0)"
            );
        }
        return false;
    }
    let low_now = DRAWN_COMMIT_LOW.load(Ordering::Relaxed) || crate::cpuhelp::ram_low();
    let waiting = UNKEPT_KEYS.lock().unwrap_or_else(|e| e.into_inner()).len();
    if rekeep_again(true, low_now, waiting, *rounds) {
        *rounds += 1;
        let keys = std::mem::take(&mut *UNKEPT_KEYS.lock().unwrap_or_else(|e| e.into_inner()));
        let queued = queue_let_go(&keys);
        tracing::info!(
            queued,
            round = *rounds,
            unkept_for_low_memory = unkept_total,
            "pipelines (LARP_REKEEP_DRAWN): drawn pipelines let go while memory read low are queued again; the \
             hold goes on until they are made"
        );
        if queued > 0 {
            return true;
        }
    }
    let (known, not_resident) = drawn_not_resident();
    tracing::info!(
        drawn_before_known_this_run = known,
        not_resident,
        unkept_for_low_memory = unkept_total,
        still_waiting = UNKEPT_KEYS.lock().unwrap_or_else(|e| e.into_inner()).len(),
        memory_reads_low_now = low_now,
        rounds = *rounds,
        "pipelines (LARP_REKEEP_DRAWN): the pipelines draws of earlier runs asked for, at the hold's end"
    );
    false
}

/// Hands `p` to the workers unless it is queued or made, or one of its
/// shaders is skipped (`LARP_SKIP_PIPELINES`).
fn queue(p: &Arc<Pending>) {
    if queueable(p) {
        start(p, QUEUED);
    }
}

/// Whether [`queue`] hands `p` to the workers.
fn queueable(p: &Pending) -> bool {
    // One made and released already has its blob: its first draw makes it,
    // unless the title created it during its world's load: a blob on disk
    // is not a live pipeline, so that one is made and kept now.
    if queue_skips_warmed(p.warmed.load(Ordering::Relaxed), p.world.load(Ordering::Relaxed)) {
        return false;
    }
    // COMPILE-SPEED-1 (`LARP_WARM_FIRST=lazy`): after the hold, one outside the
    // first set is made at its first use only.
    if warm_first() == WarmFirst::Lazy && FIRST_HOLD_OVER.load(Ordering::Relaxed) && !is_first(p) {
        LAZY_LEFT.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    super::skipped_shader(&p.shaders).is_none() && !p.shaders.is_empty()
}

/// Whether [`queue`] leaves a pipeline to its first draw: one warmed from
/// its blob and released, unless it is kept for the world's load.
fn queue_skips_warmed(warmed: bool, world: bool) -> bool {
    warmed && !world
}

/// At the title's creation of a pipeline: the one with its key, queued for
/// the workers. The first creation starts the listed ones ([`listed`]).
pub(crate) fn created(p: Pending) -> Arc<Pending> {
    static LISTED: std::sync::Once = std::sync::Once::new();
    LISTED.call_once(listed);
    CREATED[usize::from(p.computes())].fetch_add(1, Ordering::Relaxed);
    let p = shared(p);
    let after_hold = !holding_input();
    if after_hold {
        p.created_ns.store(pace::now_ns(), Ordering::Relaxed);
        crate::titlethread::created(
            PHASES_DONE.load(Ordering::Relaxed),
            p.warmed.load(Ordering::Relaxed),
            crate::frame::current(),
        );
    }
    // The world's load (after the menu's hold, before the render phases):
    // kept once made (`LARP_KEEP_WORLD_LOAD=1`, opt-in). Otherwise these
    // are made and let go with nothing asking, and the world's first frames
    // make them again at their draws (139 in the first second of one run, a
    // 1.6 s frame).
    if keep_world_load()
        && !p.computes()
        && in_world_load(
            PHASES_HOOKED.load(Ordering::Relaxed),
            HOLD.load(Ordering::Relaxed),
            PHASES_DONE.load(Ordering::Relaxed),
            world_window_from(HOLD_ENDED_MS.load(Ordering::Relaxed), note_creation_burst(crate::host::now_ms())),
            crate::host::now_ms(),
        )
        && world_load_admits(&p)
    {
        p.world.store(true, Ordering::Relaxed);
    }
    // FIRSTDRAW-1 (`LARP_CREATE_AHEAD`): one made for its blob and let go, which `queue` leaves to
    // its first draw, is made again from now on, on a worker; one never made is kept once made.
    // Queued here, `queue` finds it queued.
    if after_hold && PHASES_DONE.load(Ordering::Relaxed) {
        loadahead::at_creation(&p);
    }
    queue(&p);
    // `LARP_QUAD_PREWARM`: a creation before the render phases (the menu's
    // set, the world's load) has its quad mask variant queued with it, so
    // that the hold and the load make both, and keep it (`keeps_quad_variant`,
    // under the commit guard). Without it, on a start with no list of
    // variants (a new install) each variant's first draw finds none: drawn
    // whole with its base pipeline until the workers have made it
    // (`BudgetedWait::SkipQuadVariant`, the dithered fade-in flickering), or
    // made on the draw thread with `LARP_QUAD_VARIANT_WAIT=1`. `shared` and
    // the queue hand back the one already queued or made, so a variant is
    // never queued twice.
    // (PIPELINE-SPEED-1, `LARP_QUAD_PREWARM=drawn`: only of a pipeline a draw of an earlier
    // run asked for; `quad_guessed` reads the list only for that value.)
    if quad_prewarm() != QuadPrewarm::Off
        && !PHASES_DONE.load(Ordering::Relaxed)
        && let Some(g) = p.graphics.as_deref()
        && g.takes_quad_mask()
        && quad_guessed(quad_prewarm(), || first_drawn().contains(p.key()))
    {
        let q = shared(Pending::quad_of(&p));
        if q.made.get().is_none() && !q.is_held() {
            queue(&q);
            QUAD_AT_CREATION.fetch_add(1, Ordering::Relaxed);
        }
    }
    p
}

/// Pipelines made and kept because the title created them during its
/// world's load ([`Pending::world`]).
static WORLD_LOAD_KEPT: AtomicU64 = AtomicU64::new(0);

/// The most creations the world's load marks to keep: the world's first
/// second made 139 at their draws in one run, so this covers the entry burst
/// while bounding what an 8-12 GB card or a 16-32 GB PC holds extra.
const WORLD_LOAD_MAX: u64 = 256;

/// Creations the world's load has marked ([`world_load_admits`]).
static WORLD_LOAD_MARKED: AtomicU64 = AtomicU64::new(0);

/// Whether one more creation in the world's load may be marked to keep: not
/// past [`WORLD_LOAD_MAX`], and not once Windows commit headroom is low (the
/// same 4 GiB floor that pauses drawn-pipeline retention).
fn world_load_admits(p: &Pending) -> bool {
    if p.world.load(Ordering::Relaxed) {
        return true;
    }
    let marked = WORLD_LOAD_MARKED.load(Ordering::Relaxed);
    static SKIPPED: Mutex<u64> = Mutex::new(0);
    if marked.is_multiple_of(DRAWN_COMMIT_CHECK_STRIDE)
        && sample_commit_now(
            &mut SKIPPED.lock().unwrap_or_else(|e| e.into_inner()),
            DRAWN_COMMIT_LOW.load(Ordering::Relaxed),
        )
    {
        refresh_drawn_commit_guard();
    }
    if !world_load_may_mark(marked, DRAWN_COMMIT_LOW.load(Ordering::Relaxed)) {
        return false;
    }
    WORLD_LOAD_MARKED.fetch_add(1, Ordering::Relaxed) < WORLD_LOAD_MAX
}

/// Whether [`world_load_admits`] reads the system commit for this creation. While the guard
/// pauses it the count of marked ones stands still, and every creation would read it: creations
/// are counted instead then (`skipped`), one read each [`DRAWN_COMMIT_CHECK_STRIDE`]
/// (upstream #470).
fn sample_commit_now(skipped: &mut u64, paused: bool) -> bool {
    if paused && *skipped < DRAWN_COMMIT_CHECK_STRIDE - 1 {
        *skipped += 1;
        return false;
    }
    *skipped = 0;
    true
}

/// [`world_load_admits`] for `marked` creations so far and the commit guard.
fn world_load_may_mark(marked: u64, commit_low: bool) -> bool {
    kept_under_commit_guard(marked < WORLD_LOAD_MAX, commit_low)
}

/// Whether `LARP_KEEP_WORLD_LOAD` keeps the pipelines made for the world's
/// load: opt-in, only when it is `1`.
fn parse_keep_world_load(value: Option<&str>) -> bool {
    // On by default since 21 Dec (SWITCH-CLEANUP-2); `0` turns it off.
    value.map_or(true, |v| v.trim() == "1")
}

fn keep_world_load() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_keep_world_load(std::env::var("LARP_KEEP_WORLD_LOAD").ok().as_deref()))
}

/// The detour of the title's render-phase build is placed
/// ([`render_phases_hooked`]): only then does [`wait_until_all_made`] run,
/// so only then can [`PHASES_DONE`] close the world-load window.
static PHASES_HOOKED: AtomicBool = AtomicBool::new(false);

/// When (host ms) the menu's hold ended; 0 while it has not.
static HOLD_ENDED_MS: AtomicU64 = AtomicU64::new(0);

/// The longest the world-load window stays open after the hold, in case the
/// render phases are never built (a title left at its menu).
const WORLD_LOAD_WINDOW_MS: u64 = 600_000;

/// The menu's hold ended: opens the world-load window ([`in_world_load`]).
/// The clock is read only with `LARP_KEEP_WORLD_LOAD=1`.
fn note_hold_ended() {
    if keep_world_load() {
        HOLD_ENDED_MS.store(crate::host::now_ms().max(1), Ordering::Relaxed);
    }
}

/// WARMFIRST: the world-load window also opens at the title's first burst of creations after the
/// hold ([`BURST_MIN`] within [`BURST_SPAN_MS`]): the start pressed, its world's materials created
/// (some 23,500, about 23 s before the world's first frame). A tester sat at the menu for 12 min
/// after the hold (21 Dec, 0.6.0): the window had closed 600 s after the hold's end, the world's
/// load marked none (`world_load_marked=0`) and its first frame waited for 385 pipelines (1.45 s).
const BURST_MIN: u64 = 32;
const BURST_SPAN_MS: u64 = 1000;
/// When (host ms) the first burst after the hold began; 0 while none has.
static WORLD_BURST_MS: AtomicU64 = AtomicU64::new(0);
static BURST_FROM_MS: AtomicU64 = AtomicU64::new(0);
static BURST_N: AtomicU64 = AtomicU64::new(0);

/// A creation at `now_ms` ([`created`], with `LARP_KEEP_WORLD_LOAD`): counted towards the first
/// burst after the hold. The burst's start once there was one, else 0.
fn note_creation_burst(now_ms: u64) -> u64 {
    let opened = WORLD_BURST_MS.load(Ordering::Relaxed);
    if opened != 0 || HOLD.load(Ordering::Relaxed) || HOLD_ENDED_MS.load(Ordering::Relaxed) == 0 {
        return opened;
    }
    burst_step(&BURST_FROM_MS, &BURST_N, &WORLD_BURST_MS, now_ms)
}

/// One creation at `now_ms` into the burst count (`from`, `n`); sets `opened` to the burst's
/// start when it reaches [`BURST_MIN`] within [`BURST_SPAN_MS`]. Returns `opened`.
fn burst_step(from: &AtomicU64, n: &AtomicU64, opened: &AtomicU64, now_ms: u64) -> u64 {
    let start = from.load(Ordering::Relaxed);
    if start == 0 || now_ms.saturating_sub(start) > BURST_SPAN_MS {
        from.store(now_ms.max(1), Ordering::Relaxed);
        n.store(1, Ordering::Relaxed);
    } else if n.fetch_add(1, Ordering::Relaxed) + 1 >= BURST_MIN {
        let _ = opened.compare_exchange(0, start, Ordering::Relaxed, Ordering::Relaxed);
    }
    opened.load(Ordering::Relaxed)
}

/// Where the world-load window's time runs from: the hold's end, or the first burst of creations
/// after it if there was one (always later). 0 (closed) while the hold has not ended.
fn world_window_from(hold_ended_ms: u64, burst_ms: u64) -> u64 {
    if hold_ended_ms == 0 { 0 } else { hold_ended_ms.max(burst_ms) }
}

/// Called when the detour of the title's render-phase build is placed.
pub(crate) fn render_phases_hooked() {
    PHASES_HOOKED.store(true, Ordering::Relaxed);
}

/// Whether a creation now falls in the world's load: the render-phase
/// detour is placed, the hold is over, the phases are not built yet, and
/// the hold ended less than [`WORLD_LOAD_WINDOW_MS`] ago. Without the
/// detour nothing would close the window, so it never opens.
fn in_world_load(hooked: bool, hold: bool, phases_done: bool, hold_ended_ms: u64, now_ms: u64) -> bool {
    hooked && !hold && !phases_done && hold_ended_ms != 0 && now_ms.saturating_sub(hold_ended_ms) < WORLD_LOAD_WINDOW_MS
}
// Only the implicit D3D shader cache. Leave the driver's own cache and
// the application PSO blobs alone. Never clear existing entries.
static PRELOAD_CACHE: std::sync::Mutex<Option<windows::Win32::Graphics::Direct3D12::ID3D12Device9>> =
    std::sync::Mutex::new(None);

fn preload_cache_requested(value: Option<&str>, wine: bool) -> bool {
    !wine && value.map(str::trim) == Some("1")
}

/// PIPELINE-SPEED-1: the values of `LARP_PRELOAD_D3D_CACHE_OFF` past `1` (which is off
/// during the hold only, [`preload_cache_requested`]): the caches named are switched off
/// once, when the listed pipelines are about to be queued, and stay off until the process
/// ends. `run`: Direct3D's cache of driver compilations (`D3DSCache`, one folder per
/// program path, 1 to 6 GB each here). `driver`: the driver's own cache, which Direct3D
/// passes on as a hint the driver may ignore. `all`: both. Anything else, and Wine: none.
///
/// Why: at the first start of a build from a new path Windows opens an empty cache for it,
/// and 10 to 13 thousand pipelines loaded from our own blobs took 700 to 3,579
/// worker-seconds against 111 to 183 at later starts, with every worker waiting on one
/// lock in `D3DSCache.dll` in the stack samples; a rebuild's cold compiles waited the same
/// way on a lock around the driver's cache file. But our blobs (`super::blobs`) do not spare the
/// driver its compile without Direct3D's cache (PIPEWAIT, 21 Dec, one exe): with `run` the menu's
/// hold took 54.6 s against 21.3 s, 9 of 16 workers compiling in a stack sample while every
/// pipeline counted as loaded with its blob. An experiment, off by default. `ShaderCacheControl` works only with Windows'
/// developer mode on; without it the call is refused and the line says so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CachesOff {
    d3d: bool,
    driver: bool,
}

fn run_caches_off(value: Option<&str>, wine: bool) -> Option<CachesOff> {
    if wine {
        return None;
    }
    match value.map(str::trim) {
        Some("run") => Some(CachesOff { d3d: true, driver: false }),
        Some("driver") => Some(CachesOff { d3d: false, driver: true }),
        Some("all") => Some(CachesOff { d3d: true, driver: true }),
        _ => None,
    }
}

/// Switches `off`'s caches off for the rest of the run, once.
fn run_caches_begin(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device9, off: CachesOff) {
    use windows::Win32::Graphics::Direct3D12::*;
    static DONE: AtomicBool = AtomicBool::new(false);
    if DONE.swap(true, Ordering::Relaxed) {
        return;
    }
    let kinds = [
        (off.d3d, D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CACHE_FOR_DRIVER, "Direct3D's cache of driver compilations"),
        (off.driver, D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_DRIVER_MANAGED, "the driver's own cache (a hint)"),
    ];
    for (asked, kind, name) in kinds {
        if !asked {
            continue;
        }
        // SAFETY: live device, one documented cache kind and one control flag; nothing is cleared.
        match unsafe { device.ShaderCacheControl(kind, D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE) } {
            Ok(()) => tracing::info!(cache = name, "pipelines (LARP_PRELOAD_D3D_CACHE_OFF): switched off for this run"),
            Err(e) => tracing::warn!(
                cache = name,
                error = %e,
                "pipelines (LARP_PRELOAD_D3D_CACHE_OFF): not switched off (the call needs Windows' developer mode)"
            ),
        }
    }
}

fn preload_cache_begin() {
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D12::*;
    let Ok(value) = std::env::var("LARP_PRELOAD_D3D_CACHE_OFF") else { return };
    let run = run_caches_off(Some(&value), crate::host::on_wine());
    if run.is_none() && !preload_cache_requested(Some(&value), crate::host::on_wine()) { return; }
    let Some(h) = crate::host::host() else { return };
    let Ok(device) = h.device.cast::<ID3D12Device9>() else {
        tracing::warn!("pipeline cache experiment unavailable: device9 missing");
        return;
    };
    // PIPELINE-SPEED-1: `run`, `driver`, `all`; `1` goes on below as before.
    if let Some(off) = run {
        run_caches_begin(&device, off);
        return;
    }
    let mut slot = PRELOAD_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_some() || !HOLD.load(Ordering::Acquire) { return; }
    // SAFETY: live device, one documented cache kind and one control flag.
    match unsafe { device.ShaderCacheControl(D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CACHE_FOR_DRIVER,
                                            D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE) } {
        Ok(()) => {
            *slot = Some(device);
            tracing::info!("implicit D3D shader cache disabled during pipeline warmup");
        }
        Err(e) => tracing::warn!(error = %e, "implicit cache unchanged"),
    }
}

fn preload_cache_end() {
    use windows::Win32::Graphics::Direct3D12::*;
    let mut slot = PRELOAD_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(device) = slot.as_ref() {
        // SAFETY: restore only the cache this device successfully disabled.
        match unsafe { device.ShaderCacheControl(D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CACHE_FOR_DRIVER,
                                                D3D12_SHADER_CACHE_CONTROL_FLAG_ENABLE) } {
            Ok(()) => {
                *slot = None;
                tracing::info!("implicit D3D shader cache restored");
            }
            Err(e) => tracing::warn!(error = %e, "could not restore implicit D3D shader cache"),
        }
    }
}

#[test]
fn preload_cache_is_opt_in_and_native_only() {
    for value in [None, Some(""), Some("0"), Some("true")] {
        assert!(!preload_cache_requested(value, false));
    }
    assert!(preload_cache_requested(Some("1"), false));
    // PIPELINE-SPEED-1: the whole-run values are not the hold's, and the hold's is not theirs.
    for value in ["run", "driver", "all"] {
        assert!(!preload_cache_requested(Some(value), false));
    }
    for value in [None, Some(""), Some("0"), Some("1"), Some("true"), Some("Run"), Some("running")] {
        assert_eq!(run_caches_off(value, false), None, "{value:?}");
    }
    assert_eq!(run_caches_off(Some("run"), false), Some(CachesOff { d3d: true, driver: false }));
    assert_eq!(run_caches_off(Some(" driver "), false), Some(CachesOff { d3d: false, driver: true }));
    assert_eq!(run_caches_off(Some("all"), false), Some(CachesOff { d3d: true, driver: true }));
    for value in ["run", "driver", "all"] {
        assert_eq!(run_caches_off(Some(value), true), None, "{value} under Wine");
    }
    assert!(!preload_cache_requested(Some("1"), true));
}



/// Queues every pipeline the list of earlier runs names
/// (`super::created`), on a thread of its own, and starts the progress
/// ([`progress`]). The title creates its first pipelines in its first
/// seconds, before its menu; from then the workers have the whole set, the
/// second batch included, which the title itself creates only when its
/// world loads.
///
/// Prewarm quad mask variants ([`Pending::quad_of`]) only for pipeline
/// keys a previous draw requested. Many pipelines share render targets
/// with fading draws but never use the mask. A first request for a new
/// variant is handled by [`ready`], including its usual cache lookup.
/// `LARP_QUAD_PREWARM=1` ([`quad_prewarm`]) adds the variant of every
/// pipeline that can take the mask.
fn listed() {
    HOLD.store(true, Ordering::Relaxed);
    let spawned = std::thread::Builder::new().name("larp-pipelines-listed".into()).spawn(|| {
        let began = Instant::now();
        // Before any listed pipeline is queued: those it names are then
        // passed over undescribed (`Pending::make`).
        crate::drivercache::warm_at_startup();
        preload_cache_begin();
        warm_first_begin();
        // PIPELINE-SPEED-1 (`LARP_KEEP_SLOW`): off, nothing is read.
        if slow::count() != 0 {
            slow::begin(first_drawn());
        }
        super::manifest::load();
        let with_variant = super::created::quads();
        let [mut queued, mut variants] = [0u64; 2];
        // What is read here is also what the first save of the list needs
        // of the files (`super::created::seed`), so that the blobs' writer
        // does not read and key them again; only when both read whole.
        const BATCH: usize = 256;
        let mut batch = Vec::with_capacity(BATCH);
        let mut ready = Vec::with_capacity(BATCH * 2);
        let read = super::blobs::dir().map(|dir| super::created::read_listed(dir, |pending| {
            // (The list's reader only reads the key back: the one of its key is looked up in
            // batches, [`queue_listed`].)
            let p = Arc::new(pending);
            queued += 1;
            // `LARP_QUAD_PREWARM=1`: also every pipeline that can take the
            // quad sample mask (the title's dithered fade-in), not only those
            // an earlier run's draw asked a variant of. An unseen variant is
            // not ready at its first fade-in draw: since v1.2.1 that draw is
            // drawn whole with the base pipeline until the workers have made
            // it (by default), or waits for it to be compiled on the draw
            // thread, 0.3-1.8 s each (83 of one run's 93 in-play compiles),
            // with `LARP_QUAD_VARIANT_WAIT=1`. Prewarmed, it is made here and
            // kept (`keeps_quad_variant`), so it is ready. Guessing is why it
            // is opt-in: #109 narrowed the startup prewarm to the variants
            // used before, as guessed ones caused real creations on warm
            // starts. `takes_quad_mask` keeps the guess to pipelines that can
            // take the mask at all.
            // PIPELINE-SPEED-1, `LARP_QUAD_PREWARM=drawn`: the guess is kept to the
            // pipelines a draw of an earlier run asked for (`drawn-pipelines.txt`).
            let variant = variant_listed(&p, &with_variant);
            variants += u64::from(variant);
            batch.push((p.clone(), variant));
            if batch.len() == BATCH {
                queue_listed(&mut batch, &mut ready);
            }
            p
        }));
        queue_listed(&mut batch, &mut ready);
        let without_shader = match read {
            Some(Ok(read)) => {
                let n = read.without_shader;
                super::created::seed(read);
                n
            }
            Some(Err(e)) => {
                tracing::warn!(error = %e, "pipelines: the listed creations could not be read");
                0
            }
            None => 0,
        };
        tracing::info!(
            listed = queued + without_shader,
            queued,
            quad_mask_variants = variants,
            without_a_stored_shader = without_shader,
            ms = began.elapsed().as_millis() as u64,
            "pipelines: those of the title's creations in earlier runs are queued"
        );
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread to queue the listed ones");
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    }
    progress();
}

/// Whether [`listed`] queues the quad mask variant of `p`: an earlier run's draw asked for it
/// (`with_variant`), or `LARP_QUAD_PREWARM` guesses it.
fn variant_listed(p: &Pending, with_variant: &std::collections::HashSet<String>) -> bool {
    p.graphics.as_deref().is_some_and(|g| {
        with_variant.contains(p.key())
            || (quad_prewarm() != QuadPrewarm::Off
                && g.takes_quad_mask()
                && quad_guessed(quad_prewarm(), || first_drawn().contains(p.key())))
    })
}

/// TRANSLATOR-2 1b (`crate::cachefill`): the shaders of the pipelines [`listed`] would queue,
/// and the pixel shaders whose quad mask variant it would, a pixel shader as its pipeline runs it
/// (`super::rounded_shader`). Nothing is queued or made.
pub(crate) fn listed_shaders(dir: &std::path::Path) -> std::io::Result<(Vec<Arc<Shader>>, Vec<Arc<Shader>>)> {
    let with_variant = super::created::quads();
    let mut all: std::collections::HashMap<_, Arc<Shader>> = std::collections::HashMap::new();
    let mut quads: std::collections::HashMap<_, Arc<Shader>> = std::collections::HashMap::new();
    super::created::read_listed(dir, |pending| {
        let p = Arc::new(pending);
        let variant = variant_listed(&p, &with_variant);
        let rounding = p.graphics.as_deref().map(super::host::GraphicsState::export_rounding).unwrap_or_default();
        for s in &p.shaders {
            let s = super::rounded_shader(s, rounding).unwrap_or_else(|| s.clone());
            let key = (s.hash.clone(), s.rounding);
            if variant && s.stage == "pixel" {
                quads.entry(key.clone()).or_insert_with(|| s.clone());
            }
            all.entry(key).or_insert(s);
        }
        p
    })?;
    Ok((all.into_values().collect(), quads.into_values().collect()))
}

/// `LARP_QUAD_PREWARM=1`: [`listed`] and [`created`] also prewarm the quad
/// mask variant of every pipeline that can take the mask
/// (`GraphicsState::takes_quad_mask`), not only those a draw asked for in an
/// earlier run. Opt-in: upstream's #109 narrowed the startup prewarm to
/// previously used variants because guessing caused real creations on warm
/// starts. Since v1.2.1 every quad mask variant made is kept resident while
/// the commit headroom holds (`keeps_quad_variant`), so the guessed ones cost
/// memory too; the drawn-pipeline commit guard pauses that.
///
/// PIPELINE-SPEED-1, `LARP_QUAD_PREWARM=drawn`: the variant of every such pipeline that a
/// draw of an earlier run asked for (`drawn-pipelines.txt`, [`first_drawn`]), and of no
/// other. Of one install's 86,349 listed graphics pipelines 16,509 can take the mask, draws
/// asked for 5,335 pipelines in all its runs, and for 708 variants: `1` makes and keeps
/// 16,509 guessed variants, each with a pixel program of its own (a translation and a
/// driver compile at a rebuild, a blob to load and memory at every start), of which at
/// least 10,400 are of pipelines nothing ever drew. A fade-in of a pipeline never drawn
/// before is then as with the switch off: drawn whole until its variant is made.
fn quad_prewarm() -> QuadPrewarm {
    static ON: OnceLock<QuadPrewarm> = OnceLock::new();
    *ON.get_or_init(|| {
        let mode = parse_quad_prewarm(std::env::var("LARP_QUAD_PREWARM").ok().as_deref());
        match mode {
            QuadPrewarm::Off => {}
            QuadPrewarm::All => {
                tracing::info!("pipelines (LARP_QUAD_PREWARM): quad mask variants of every depth-tested triangle pipeline are prewarmed");
            }
            QuadPrewarm::Drawn => tracing::info!(
                drawn_before = first_drawn().len(),
                "pipelines (LARP_QUAD_PREWARM=drawn): quad mask variants of the depth-tested triangle pipelines \
                 draws of earlier runs asked for are prewarmed"
            ),
        }
        mode
    })
}

/// What `LARP_QUAD_PREWARM` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuadPrewarm {
    /// Only the variants draws of earlier runs asked for (`quad-pipelines.txt`).
    Off,
    /// Also the variant of every pipeline that can take the mask and that a draw of an
    /// earlier run asked for (PIPELINE-SPEED-1).
    Drawn,
    /// Also the variant of every pipeline that can take the mask.
    All,
}

/// Whether the variant of a pipeline that can take the mask is queued on a guess:
/// `drawn_before` (whether a draw of an earlier run asked for the pipeline) is asked only
/// by [`QuadPrewarm::Drawn`].
fn quad_guessed(mode: QuadPrewarm, drawn_before: impl FnOnce() -> bool) -> bool {
    match mode {
        QuadPrewarm::Off => false,
        QuadPrewarm::All => true,
        QuadPrewarm::Drawn => drawn_before(),
    }
}

/// An opt-in switch of PERF/LOWS-1 read from `value`: on for `1` / `on`, off unset, empty,
/// `0` or `off`; any other value warns (`larp_core::switch::word_in`) and is off, the default.
pub(super) fn lows_opt_in(name: &str, value: Option<&std::ffi::OsStr>) -> bool {
    matches!(larp_core::switch::word_in(name, value, &["0", "off", "1", "on"]), Some("1" | "on"))
}

/// [`lows_opt_in`]'s words for a switch made on by default (a measured win, 21 Dec): only `0`
/// or `off` turns it off; unset, empty or another word (with a warning) leaves it on.
pub(super) fn lows_on_unless_off(name: &str, value: Option<&std::ffi::OsStr>) -> bool {
    !matches!(larp_core::switch::word_in(name, value, &["0", "off", "1", "on"]), Some("0" | "off"))
}

/// PERF/LOWS-1, `LARP_PREWARM_EFFECT_QUADS` (on by default since 21 Dec, `0` turns it off; read once): the graphics pipelines an
/// in-world effect draws with (explosions, debris, smoke, sparks, glass: blended,
/// depth-tested, no depth write; `GraphicsState::effect_like`) that the title creates or an
/// earlier run listed before its render phases are made with the first set and kept
/// resident, under the drawn pipelines' commit guard, at most [`EFFECT_MAX`]. Without it one
/// that no earlier run drew is made only for its blob and released (or passed over by the
/// warm manifest without its shaders translated), and its first draw in play waits for it
/// to be made again: a translation and a driver load on the drawing thread. The rule reads
/// only the state the title describes, no program name or hash. Which pipelines are made
/// ahead changes, not what any of them is made from: runtime-only for the warm manifest.
fn effect_prewarm() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var_os("LARP_PREWARM_EFFECT_QUADS");
        let on = lows_on_unless_off("LARP_PREWARM_EFFECT_QUADS", raw.as_deref());
        if raw.is_some() {
            tracing::info!(
                on,
                max = EFFECT_MAX,
                "pipelines (LARP_PREWARM_EFFECT_QUADS): effect-like pipelines (blended, depth-tested, no depth \
                 write) known before the render phases are made with the first set and kept resident"
            );
        }
        on
    })
}

/// Whether a pipeline constructed now is marked an effect ([`Pending::effect`]): the switch
/// on, the render phases not built yet, and its state effect-like (`effect_like`, asked
/// only then).
fn effect_mark(effect_like: impl FnOnce() -> bool) -> bool {
    effect_prewarm() && !PHASES_DONE.load(Ordering::Relaxed) && effect_like()
}

/// The most effect pipelines kept ([`effect_prewarm`]): 5,296 effect-like states in a
/// user's list of 89,028 creations (12-13), so all of them, while a title with far more
/// cannot hold unbounded memory this way (the commit guard bounds it too).
const EFFECT_MAX: u64 = 8192;

/// Effect pipelines kept, and of those, the ones no earlier run drew (`drawn-pipelines.txt`
/// keeps the others anyway).
static EFFECT_KEPT: AtomicU64 = AtomicU64::new(0);
static EFFECT_ADDED: AtomicU64 = AtomicU64::new(0);

/// Whether another effect pipeline may be kept.
fn effect_room() -> bool {
    EFFECT_KEPT.load(Ordering::Relaxed) < EFFECT_MAX
}

/// The value of `LARP_QUAD_PREWARM`: every pipeline only for `1`, the drawn ones only for
/// `drawn` (PIPELINE-SPEED-1), off for anything else.
fn parse_quad_prewarm(value: Option<&str>) -> QuadPrewarm {
    match value.map(str::trim) {
        Some("1") => QuadPrewarm::All,
        Some("drawn") => QuadPrewarm::Drawn,
        _ => QuadPrewarm::Off,
    }
}

/// Quad mask variants queued with their pipeline's creation before the
/// render phases (`LARP_QUAD_PREWARM`).
static QUAD_AT_CREATION: AtomicU64 = AtomicU64::new(0);

/// Whether [`listed`] has queued all it had.
static LISTED_QUEUED: AtomicBool = AtomicBool::new(false);

/// Whether the title is kept at its menu ([`holding_input`]).
static HOLD: AtomicBool = AtomicBool::new(false);

/// Ends the menu's hold, under the queue's lock and with every parked worker woken, so that the
/// workers only the hold has ([`leaves`]) leave now and not after one more pipeline each
/// (upstream #470).
fn release_hold() {
    {
        // A worker looks whether it leaves and parks under this lock ([`next`]).
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        HOLD.store(false, Ordering::Release);
    }
    AVAILABLE.notify_all();
}

/// Whether the title gets no input yet: from its first creation of a
/// pipeline until the workers' queue has been empty for [`HOLD_EMPTY`]
/// with the listed pipelines queued. The title's menu shows and its world
/// does not start; the menu's own first batch is created within 4 s of
/// the first creation (58,003 graphics pipelines), far
/// faster than the workers make it, so a queue that long empty has no
/// more coming before a button is pressed. Held once: the pipelines the title creates
/// later (the second batch of a first run, with no list; tens in play)
/// are made beside the title.
pub fn holding_input() -> bool {
    HOLD.load(Ordering::Relaxed)
}

const HOLD_EMPTY: Duration = Duration::from_secs(3);

/// The title's render phases are built ([`wait_until_all_made`] returned):
/// its creations from then are in play.
static PHASES_DONE: AtomicBool = AtomicBool::new(false);

/// Whether the title stands in [`wait_until_all_made`] (its watchdog is
/// fed meanwhile, [`feeder`]).
static AT_PHASES: AtomicBool = AtomicBool::new(false);

/// Returns when no pipeline is queued or being made: called on the
/// title's thread where the title itself waits for all its pipeline jobs,
/// at the end of the routine that builds its render phases
/// (`frame_render_phases_create`).
/// That routine's constructors create the
/// title's second batch, some 23,500 pipelines, after the start is
/// pressed, and then wait with no limit for the console's compiles; here
/// a creation returns at once, so that wait is over at once and the world
/// started 23 s later with the batch still being made. In a run whose
/// list named the batch ([`listed`]) the queue is empty by then, and this
/// returns at once; in a first run the title stands on its loading screen
/// until the batch is made, the count at the top ([`progress`]).
pub fn wait_until_all_made() {
    let began = Instant::now();
    let waiting = WAITING.load(Ordering::Relaxed);
    feeder();
    AT_PHASES.store(true, Ordering::Relaxed);
    // COMPILE-SPEED-1 (`LARP_WARM_FIRST`): only the first set ([`is_first`]);
    // the rest is made at its first use (a draw waits for it) or behind.
    while held_left(warm_first(), true, WAITING.load(Ordering::Relaxed), FIRST_LEFT.load(Ordering::Relaxed)) > 0 {
        std::thread::sleep(Duration::from_millis(50));
    }
    AT_PHASES.store(false, Ordering::Relaxed);
    PHASES_DONE.store(true, Ordering::Relaxed);
    tracing::info!(
        queued_at_its_start = waiting,
        ms = began.elapsed().as_millis() as u64,
        "pipelines: the title's render phases are built, it was held until every queued pipeline was made"
    );
    if keep_world_load() {
        tracing::info!(
            world_load_kept = WORLD_LOAD_KEPT.load(Ordering::Relaxed),
            world_load_marked = WORLD_LOAD_MARKED.load(Ordering::Relaxed),
            "pipelines (LARP_KEEP_WORLD_LOAD): the world's load is over"
        );
    }
}

/// Pipelines made of those ever queued (by workers and by title threads).
static FINISHED: Aligned<AtomicU64> = Aligned(AtomicU64::new(0));

/// One left the queue made.
fn finished(p: &Pending) {
    // (OWN-LEADS-1 A) the requested-wait counters, always on (`pace`'s line)
    let asked = p.requested_ns.swap(0, Ordering::Relaxed);
    pace::requested_made(asked);
    let driver = firstdraw::take_create();
    if p.waited_for.swap(false, Ordering::Relaxed) && asked != 0 && !holding_input() {
        let ended = pace::now_ns();
        // WARMFIRST (`LARP_LOAD_AHEAD`): one queued ahead that a draw still waited for. Never set off.
        loadahead::waited(p, asked, ended);
        firstdraw::note(&firstdraw::Made {
            asked,
            began: p.began_ns.load(Ordering::Relaxed),
            ended,
            created: p.created_ns.load(Ordering::Relaxed),
            again: p.warmed.load(Ordering::Relaxed),
            driver,
        });
    }
    pace::report_maybe();
    // (OWN-LEADS-1 B) `LARP_RECOMPILE=best`'s positive control: a line each time another listed
    // program is translated with its chosen set (0 lines with it on = none of them was translated)
    if larp_shader::emit::xcost::recompile_best_on() {
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = larp_shader::emit::xcost::best_count() as u64;
        if n > SAID.load(Ordering::Relaxed) && SAID.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(listed_translated = n, "LARP_RECOMPILE=best: {n} listed program(s) translated with their chosen set (recompile_best.txt)");
        }
    }
    // (TRANSLATOR-GAPS) `LARP_EXCHANGE_PAIR`'s positive control: the paired exchanges the
    // translations of this run hold (no line with it on = no program with one was translated)
    if larp_shader::emit::ports::exchange_pair_set() {
        static PAIRS: AtomicU64 = AtomicU64::new(0);
        let n = larp_shader::emit::ports::exchange_pairs();
        let said = PAIRS.load(Ordering::Relaxed);
        if n > said + said / 4 && PAIRS.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(paired_exchanges = n, "LARP_EXCHANGE_PAIR: {n} paired exchange(s) in the programs translated so far");
        }
    }
    // (TRANSLATOR-GAPS) `LARP_MESH_PASSES`'s positive control: the looped mesh programs given the
    // early end and those left without it (no line with it on = no looped mesh program was
    // translated in this run)
    if larp_shader::emit::ports::mesh_passes_set() {
        static ENDED: AtomicU64 = AtomicU64::new(0);
        let (made, left) = larp_shader::emit::ports::mesh_passes_counts();
        let (n, said) = (made + left, ENDED.load(Ordering::Relaxed));
        if n > said + said / 4 && ENDED.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(ended = made, left, "LARP_MESH_PASSES: {made} looped mesh program(s) end at the counts they ask for, {left} left as they were, in the programs translated so far");
        }
    }
    // (TRANSLATOR-GAPS) `LARP_FMA_PRECISE`'s positive control: the multiply-adds lowered as a
    // marked FMad in the translations of this run (no line with it on = no program with a
    // fused multiply-add was translated); once, what `LARP_FMA_SPLIT` set with it means
    if let (true, split) = larp_shader::emit::ports::fma_precise_set() {
        static BOTH: std::sync::Once = std::sync::Once::new();
        if split {
            BOTH.call_once(|| {
                tracing::warn!("LARP_FMA_PRECISE with LARP_FMA_SPLIT: the split wins, the console's fused f32 multiply-adds are a multiply and an add (two roundings); only the other FMad are marked precise");
            });
        }
        static MARKED: AtomicU64 = AtomicU64::new(0);
        let n = larp_shader::emit::ports::fma_precise_count();
        let said = MARKED.load(Ordering::Relaxed);
        if n > said + said / 4 && MARKED.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(marked_fmads = n, "LARP_FMA_PRECISE: {n} multiply-add(s) lowered as FMad marked precise in the programs translated so far");
        }
    }
    // (TRANSLATOR-GAPS) `LARP_LANE_EXACT`'s positive control: the programs that read or write other
    // lanes where a lane may be missing, by whether they were taken with their branches wave-wide
    // (no line with it on = no such program was translated in this run)
    if larp_shader::emit::ports::lane_exact_raw() {
        static LANES: AtomicU64 = AtomicU64::new(0);
        let [taken, kept] = larp_shader::emit::ports::lane_exact_count();
        let (n, said) = (taken + kept, LANES.load(Ordering::Relaxed));
        if n > said + said / 4 && LANES.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(taken, kept, "LARP_LANE_EXACT: {taken} program(s) with code that asks other lanes have their branches taken wave-wide, {kept} kept their form (a lane may be missing there still), in the programs translated so far");
        }
    }
    // (TRANSLATOR-2) `LARP_WAVE_WHOLE`'s positive control: the console wave64 programs whose halves
    // each had a wave-wide value of their own, by the form they were given instead (no such line
    // with it on = none was translated in this run), and the listed ones the run asked for,
    // translated or found translated
    if larp_shader::emit::ports::wave_whole_raw() != larp_shader::emit::ports::WAVE_AS_IS {
        static WAVES: AtomicU64 = AtomicU64::new(0);
        static ASKED: AtomicU64 = AtomicU64::new(0);
        for (hash, kind) in larp_shader::emit::ports::wave_whole_new() {
            let form = ["two console lanes to a thread (whole wave)", "two halves that exchange (whole wave)", "its form as before (each half for itself)"][kind.min(2)];
            tracing::info!("LARP_WAVE_WHOLE: program {hash:016x} translated as {form}");
        }
        let [pairs, exchange, kept] = larp_shader::emit::ports::wave_whole_count();
        let (n, said) = (pairs + exchange + kept, WAVES.load(Ordering::Relaxed));
        if n > said + said / 4 && WAVES.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(pairs, exchange, kept, "LARP_WAVE_WHOLE: {pairs} console wave64 program(s) run as two lanes to a thread, {exchange} as two halves that exchange, {kept} kept their form (each half may differ from the console there still), in the programs translated so far");
        }
        let asked = larp_shader::emit::ports::wave_whole_asked();
        if ASKED.fetch_max(asked.len() as u64, Ordering::Relaxed) < asked.len() as u64 {
            let names: Vec<String> = asked.iter().map(|h| format!("{h:016x}")).collect();
            tracing::info!(
                "LARP_WAVE_WHOLE=listed: {} of {} listed program(s) asked for so far, translated now or kept from an earlier run: {}",
                asked.len(),
                larp_shader::emit::ports::wave_whole_list().len(),
                names.join(" ")
            );
        }
    }
    // (TRANSLATOR-2) `LARP_WAVE_ORDER`'s positive control: the float minimums and maximums over a
    // wave taken by whole numbers in their order (no line with it on = none was translated)
    if larp_shader::emit::ports::wave_order_raw() || larp_shader::emit::ports::wave_whole_raw() != larp_shader::emit::ports::WAVE_AS_IS {
        static ORDERS: AtomicU64 = AtomicU64::new(0);
        let n = larp_shader::emit::ports::wave_order_count();
        let said = ORDERS.load(Ordering::Relaxed);
        if n > said + said / 4 && ORDERS.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(reductions = n, "LARP_WAVE_ORDER: {n} float minimum(s) and maximum(s) over a wave taken by whole numbers in the programs translated so far");
        }
    }
    // (TRANSLATOR-2) `LARP_CONST_EXACT`'s positive control: the constants read the console's way
    // (no line with it on = no program translated so far holds one)
    if larp_shader::emit::ports::const_exact_raw() {
        static CONSTANTS: AtomicU64 = AtomicU64::new(0);
        let n = larp_shader::emit::ports::const_exact_count();
        let said = CONSTANTS.load(Ordering::Relaxed);
        if n > said + said / 4 && CONSTANTS.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(constants = n, "LARP_CONST_EXACT: {n} constant(s) of 64-bit sources and legacy multiplies read as the console does in the programs translated so far");
        }
    }
    // (TRANSLATOR-GAPS) `LARP_HALF_EXACT`'s positive control: the multiply-adds rounded once to a
    // half by way of an f32 rounded to odd (no line with it on = none was translated in this run)
    if larp_shader::emit::ports::half_exact_raw() {
        static HALVES: AtomicU64 = AtomicU64::new(0);
        let n = larp_shader::emit::ports::half_exact_count();
        let said = HALVES.load(Ordering::Relaxed);
        if n > said + said / 4 && HALVES.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(once = n, "LARP_HALF_EXACT: {n} multiply-add(s) rounded once to a half in the programs translated so far");
        }
    }
    // (TRANSLATOR-GAPS) `LARP_OMOD_ZERO`'s positive control: the output modifiers written so
    // that -0 comes out as +0 (no line with it on = none was translated in this run)
    if larp_shader::emit::ports::omod_zero_raw() {
        static OMODS: AtomicU64 = AtomicU64::new(0);
        let n = larp_shader::emit::ports::omod_zero_count();
        let said = OMODS.load(Ordering::Relaxed);
        if n > said + said / 4 && OMODS.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(sites = n, "LARP_OMOD_ZERO: {n} output modifier(s) give +0 for -0 in the programs translated so far");
        }
    }
    // (DRAW-TIME-1) `LARP_MESH_LOOP_READS`'s positive control: the looped programs with reads moved
    if larp_shader::emit::xcost::mesh_loop_reads_run() {
        static READS: AtomicU64 = AtomicU64::new(0);
        let (made, moved, left) = larp_shader::emit::xcost::mesh_loop_reads_counts();
        let (n, said) = (made + left, READS.load(Ordering::Relaxed));
        if n > said + said / 4 && READS.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(programs = made, moved, left, "LARP_MESH_LOOP_READS: {made} looped mesh program(s) make {moved} read(s) once, not in every pass; {left} had none to move");
        }
    }
    // (DRAW-TIME-1) `LARP_VIEW_BASES`'s positive control: the reads moved to a record's place
    {
        static MOVED: AtomicU64 = AtomicU64::new(0);
        let [programs, moved, joined, kept] = larp_shader::emit::xcost::view_bases_counts();
        let said = MOVED.load(Ordering::Relaxed);
        if moved > said + said / 4 && MOVED.fetch_max(moved, Ordering::Relaxed) < moved {
            tracing::info!(programs, moved, joined, kept, "LARP_VIEW_BASES: {moved} read(s) of {programs} program(s) at a record's place, {joined} joined to a neighbour's, {kept} kept for want of a proof, so far");
        }
    }
    // (CARD-NATIVE-1) `LARP_HALF_TIES`' positive control
    {
        static MADE: AtomicU64 = AtomicU64::new(0);
        let made = larp_shader::emit::xcost::half_ties_count();
        let said = MADE.load(Ordering::Relaxed);
        if made > said + said / 4 && MADE.fetch_max(made, Ordering::Relaxed) < made {
            tracing::info!(made, "LARP_HALF_TIES: {made} multiply-add(s) that end in a half rounded to odd at ties only, so far");
        }
    }
    // (CARD-NATIVE-1) `LARP_HALF_LEAN`'s positive control
    {
        static MADE: AtomicU64 = AtomicU64::new(0);
        let [made, products] = larp_shader::emit::xcost::half_lean_counts();
        let said = MADE.load(Ordering::Relaxed);
        if made > said + said / 4 && MADE.fetch_max(made, Ordering::Relaxed) < made {
            tracing::info!(made, products, "LARP_HALF_LEAN: {made} multiply-add(s) that end in a half rounded to odd in fewer steps, {products} of a product alone, so far");
        }
    }
    // (MESH-1) `LARP_MESH_ONCE`'s positive control
    {
        static SAID: AtomicU64 = AtomicU64::new(0);
        let [made, reads, refused] = larp_shader::emit::xcost::mesh_once_counts();
        let said = SAID.load(Ordering::Relaxed);
        if made + refused > said && SAID.fetch_max(made + refused, Ordering::Relaxed) < made + refused {
            tracing::info!(made, reads, refused, "LARP_MESH_ONCE: {made} mesh program(s) make {reads} read(s) once before the loop, {refused} named one(s) left as they were, so far");
        }
    }
    // (WATERFALL-FLAT) `LARP_WATERFALL_FLAT`'s positive control
    {
        static SAID: AtomicU64 = AtomicU64::new(0);
        let [made, loops] = larp_shader::emit::xcost::waterfall_counts();
        if made > SAID.load(Ordering::Relaxed) && SAID.fetch_max(made, Ordering::Relaxed) < made {
            tracing::info!(made, loops, "LARP_WATERFALL_FLAT: {loops} first-lane loop(s) in {made} mesh program(s) made straight, so far");
        }
    }
    // (CAR-STALL-1) `LARP_PS_FEW_INPUTS`'s positive control: the picture is wrong on purpose
    {
        static SAID: AtomicU64 = AtomicU64::new(0);
        let [made, floats] = larp_shader::emit::xcost::few_inputs_counts();
        if made > SAID.load(Ordering::Relaxed) && SAID.fetch_max(made, Ordering::Relaxed) < made {
            tracing::info!(made, floats, "LARP_PS_FEW_INPUTS (diagnostic, wrong picture): {made} pixel program(s) no longer read {floats} input float(s), so far");
        }
    }
    // (CARD-NATIVE-1) `LARP_ROW_JOINS`'s positive control: the reads that went into a neighbour's
    {
        static JOINED: AtomicU64 = AtomicU64::new(0);
        let [programs, met, joined] = larp_shader::emit::xcost::row_joins_counts();
        let said = JOINED.load(Ordering::Relaxed);
        if joined > said + said / 4 && JOINED.fetch_max(joined, Ordering::Relaxed) < joined {
            tracing::info!(programs, met, joined, "LARP_ROW_JOINS: {joined} of {met} read(s) of {programs} program(s) joined to a neighbour's, so far");
        }
    }
    // (DRAW-TIME-1) `LARP_VODKA_FOR`'s positive control: the named programs translated
    {
        static NAMED: AtomicUsize = AtomicUsize::new(0);
        let n = larp_shader::emit::ports::vodka_for_count();
        if n > NAMED.load(Ordering::Relaxed) && NAMED.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(programs = n, "LARP_VODKA_FOR: {n} named program(s) translated with the select-tree pass, so far");
        }
    }
    // (DRAW-TIME-1) `LARP_MESH_LOOP_SKIP`'s positive control: the programs of the list kept whole
    {
        static WHOLE: AtomicU64 = AtomicU64::new(0);
        let n = larp_shader::emit::xcost::mesh_loop_skipped();
        if n > WHOLE.load(Ordering::Relaxed) && WHOLE.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(kept_whole = n, "LARP_MESH_LOOP_SKIP: {n} mesh translation(s) kept whole, not looped, so far");
        }
    }
    // (TRANSLATOR-GAPS) `LARP_GATHER_BITS`'s positive control: the gathers whose packed
    // words are kept (no line with it on = none was translated in this run)
    if larp_shader::emit::ports::gather_bits_raw() {
        static GATHERS: AtomicU64 = AtomicU64::new(0);
        let n = larp_shader::emit::ports::gather_bits_count();
        let said = GATHERS.load(Ordering::Relaxed);
        if n > said + said / 4 && GATHERS.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(sites = n, "LARP_GATHER_BITS: {n} gather(s) keep the packed words in the programs translated so far");
        }
    }
    // (TRANSLATOR-GAPS) `LARP_DENORM_EXACT`'s positive control (no line with it on = none was translated
    // in this run)
    if larp_shader::emit::ports::denorm_exact_raw() {
        static DENORMS: AtomicU64 = AtomicU64::new(0);
        let n = larp_shader::emit::ports::denorm_exact_count();
        let said = DENORMS.load(Ordering::Relaxed);
        if n > said + said / 4 && DENORMS.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(sites = n, "LARP_DENORM_EXACT: {n} source(s) and result(s) keep or drop a denormal as the console does in the programs translated so far");
        }
    }
    // (TRANSLATOR-GAPS) `LARP_MASK_JOINS`'s positive control (no line with it on = no program needed it
    // in this run)
    if larp_shader::emit::ports::mask_joins_raw() {
        static JOINS: AtomicU64 = AtomicU64::new(0);
        let n = larp_shader::emit::ports::mask_joins_count();
        let said = JOINS.load(Ordering::Relaxed);
        if n > said + said / 4 && JOINS.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(edges = n, "LARP_MASK_JOINS: {n} unread edge(s) of lane-mask joins taken for dead in the programs translated so far");
        }
    }
    // (TRANSLATOR-GAPS) `LARP_MED3_ZERO`'s positive control (no line with it on = none was translated
    // in this run)
    if larp_shader::emit::ports::med3_zero_raw() {
        static MEDIANS: AtomicU64 = AtomicU64::new(0);
        let n = larp_shader::emit::ports::med3_zero_count();
        let said = MEDIANS.load(Ordering::Relaxed);
        if n > said + said / 4 && MEDIANS.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(sites = n, "LARP_MED3_ZERO: {n} median(s) give the zero of the guide's formula in the programs translated so far");
        }
    }
    // (TRANSLATOR-GAPS) `LARP_BVH_BOX_EXACT`'s positive control (no line with it on = none was
    // translated in this run)
    if larp_shader::emit::ports::bvh_box_exact_raw() {
        static BOXES: AtomicU64 = AtomicU64::new(0);
        let n = larp_shader::emit::ports::bvh_box_exact_count();
        let said = BOXES.load(Ordering::Relaxed);
        if n > said + said / 4 && BOXES.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(sites = n, "LARP_BVH_BOX_EXACT: {n} ray-tracing node test(s) miss boxes turned inside out in the programs translated so far");
        }
    }
    // (TRANSLATOR-GAPS) `LARP_XLATE_SCOPE`'s positive control: what the scope is, once, and how
    // many programs in it were translated so far (0 lines of the second kind with it on = none was)
    if larp_shader::emit::ports::scope_active() {
        static HEADER: std::sync::Once = std::sync::Once::new();
        HEADER.call_once(|| {
            tracing::info!(
                scope = larp_shader::emit::ports::scope_described().as_deref().unwrap_or(""),
                "LARP_XLATE_SCOPE: the translator switches it governs act on the programs in scope only"
            );
        });
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = larp_shader::emit::ports::scope_count() as u64;
        let said = SAID.load(Ordering::Relaxed);
        // (the first, then each time a quarter more: a few dozen lines for a thousand programs)
        if n > said + said / 4 && SAID.fetch_max(n, Ordering::Relaxed) < n {
            tracing::info!(in_scope_translated = n, "LARP_XLATE_SCOPE: {n} program(s) in scope translated with the governed switches");
        }
    }
    if warm_first() != WarmFirst::Off && is_first(p) {
        FIRST_LEFT.fetch_sub(1, Ordering::Relaxed);
    }
    FINISHED.fetch_add(1, Ordering::Relaxed);
    if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
        say_drained();
    }
}

// COMPILE-SPEED-1: `LARP_WARM_FIRST` (launch, read once).
//
// Measured 12-12 (local benchmark logs, end-of-hold line): a first launch of a build or
// switch set whose pipelines have no blob holds the title at its menu until
// every listed pipeline is made: play-one5 105,493 made, 79,383 compiled by the
// driver without a blob, `workers_making_s` 17,558 thread-s of which translation
// 1,351: 24.4 min of hold. Draws of earlier runs asked for 5,006 graphics
// pipelines (`drawn-pipelines.txt`); the rest are made for their blob only.
//
// Unset (the default again since WARMFIRST, 21 Dec), empty, `0`, `off`: the hold and the
// render phases wait for every queued pipeline. `drawn` (also `1`, `on`): the queue makes the first
// set first (every compute pipeline, every graphics pipeline a draw of an
// earlier run asked for, and their quad mask variants), the hold and the render
// phases wait for that set only, and the rest is made behind the world by the
// same workers (below normal priority), with a log line every 15 s and none of
// the bar over the world. `lazy`: as `drawn`, and the rest is not made at all
// until a draw asks for it.
//
// The picture: a draw or dispatch whose pipeline is not made waits for it
// (`ready`, `wait_for`, as at any first use in play), never draws without it;
// a quad mask variant the old hold would have made is waited for too
// ([`warm_first_variant_waits`]). Only where the draw path itself waits for
// every pipeline (the title's watchdog heartbeat is known, [`waits_for_all`]);
// without it the hold is as before. Off: nothing of this runs.

/// What `LARP_WARM_FIRST` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WarmFirst {
    Off,
    Drawn,
    Lazy,
}

/// The value of `LARP_WARM_FIRST`; `None`: a value it does not take.
/// Unset is `off` (WARMFIRST, 21 Dec): the menu holds until every known pipeline is made.
/// `drawn` held only for the pipelines earlier runs drew (a new install's list: 493), and a
/// tester's first start entered the world with 91,477 graphics pipelines still to make
/// (216 hitch lines, 6.06 s of pipeline waits, presents up to 1,451 ms). `drawn` and `lazy`
/// stay as values for benches.
fn parse_warm_first(value: Option<&str>) -> Option<WarmFirst> {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None => Some(WarmFirst::Off),
        Some("" | "0" | "off" | "false" | "no") => Some(WarmFirst::Off),
        Some("1" | "on" | "true" | "yes" | "drawn") => Some(WarmFirst::Drawn),
        Some("lazy") => Some(WarmFirst::Lazy),
        Some(_) => None,
    }
}

pub(crate) fn warm_first() -> WarmFirst {
    static MODE: OnceLock<WarmFirst> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("LARP_WARM_FIRST").ok();
        parse_warm_first(raw.as_deref()).unwrap_or_else(|| {
            tracing::warn!(value = raw.as_deref().unwrap_or(""), "LARP_WARM_FIRST: not a value it takes (off, drawn, lazy): off");
            WarmFirst::Off
        })
    })
}

/// The graphics pipelines draws of earlier runs asked for, read once for
/// [`is_first`] (the same file as [`drawn_before`], without its guard).
fn first_drawn() -> &'static std::collections::HashSet<String> {
    static DRAWN: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    DRAWN.get_or_init(super::created::drawn)
}

/// Whether `p` is of the first set: a compute pipeline, a graphics pipeline a
/// draw of an earlier run asked for, or the quad mask variant of one.
fn is_first(p: &Pending) -> bool {
    if p.computes() {
        return compute_first(&p.key, first_dispatched());
    }
    // PERF/LOWS-1: an effect-like one (`LARP_PREWARM_EFFECT_QUADS`) is of the first set too, so
    // the hold makes it; `effect` is fixed at construction, so this answer never changes
    // between its queueing and its end (`FIRST_LEFT`).
    first_of(false, &p.key, p.base.as_deref().map(Pending::key), first_drawn()) || p.effect
}

fn first_of(computes: bool, key: &str, base: Option<&str>, drawn: &std::collections::HashSet<String>) -> bool {
    computes || drawn.contains(key) || base.is_some_and(|b| drawn.contains(b))
}

/// A compute pipeline is of the first set if a dispatch of an earlier run asked for it,
/// or, with no such list yet (`dispatched-computes.txt`, written with the switch on), every one.
fn compute_first(key: &str, dispatched: &std::collections::HashSet<String>) -> bool {
    dispatched.is_empty() || dispatched.contains(key)
}

/// The file of the compute pipelines dispatches asked for, beside the blobs: one key a line,
/// appended at a first ask with `LARP_WARM_FIRST` on ([`note_dispatched`]).
const DISPATCHED_FILE: &str = "dispatched-computes.txt";

/// The compute pipelines dispatches of earlier runs asked for, read once.
fn first_dispatched() -> &'static std::collections::HashSet<String> {
    static DISPATCHED: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    DISPATCHED.get_or_init(|| {
        super::blobs::dir()
            .and_then(|dir| std::fs::read(dir.join(DISPATCHED_FILE)).ok())
            .map_or_else(std::collections::HashSet::new, |bytes| dispatched_keys(&bytes))
    })
}

/// The whole keys (32 hex digits) of a dispatched list; a torn last line is left out.
fn dispatched_keys(bytes: &[u8]) -> std::collections::HashSet<String> {
    bytes
        .split(|&b| b == b'\n')
        .filter_map(|l| std::str::from_utf8(l).ok())
        .map(str::trim)
        .filter(|l| l.len() == 32 && l.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(str::to_owned)
        .collect()
}

/// Compute pipelines asked for by a dispatch in this run and not written yet.
static DISPATCHED_NEW: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// A dispatch asked for compute pipeline `key` (at most once a pipeline a run, `ready`).
fn note_dispatched(key: &str) {
    if warm_first() != WarmFirst::Off && !first_dispatched().contains(key) {
        DISPATCHED_NEW.lock().unwrap_or_else(|e| e.into_inner()).push(key.to_owned());
    }
}

/// Appends the keys [`note_dispatched`] took ([`progress`], every 250 ms).
fn save_dispatched() {
    let new = std::mem::take(&mut *DISPATCHED_NEW.lock().unwrap_or_else(|e| e.into_inner()));
    if new.is_empty() {
        return;
    }
    let Some(dir) = super::blobs::dir() else { return };
    let text: String = new.iter().map(|k| format!("{k}\n")).collect();
    let written = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join(DISPATCHED_FILE))
        .and_then(|mut f| std::io::Write::write_all(&mut f, text.as_bytes()));
    if let Err(e) = written {
        tracing::debug!(error = %e, "pipelines (LARP_WARM_FIRST): the dispatched list was not written");
    }
}

/// First-set pipelines queued and not made yet.
static FIRST_LEFT: AtomicU64 = AtomicU64::new(0);
/// The hold ended on the first set ([`warm_first_hold_ends`]).
static FIRST_HOLD_OVER: AtomicBool = AtomicBool::new(false);
/// `lazy`: pipelines taken from the queue at the hold's end, and creations
/// left to their first use after it.
static LAZY_DROPPED: AtomicU64 = AtomicU64::new(0);
static LAZY_LEFT: AtomicU64 = AtomicU64::new(0);

/// Whether the switch acts: on, and the draw path waits for every pipeline
/// (the watchdog heartbeat is known, as [`waits_for_all`] reads it).
/// Also not without a list of drawn pipelines (a new cache folder): the first set
/// would be the compute pipelines alone, and every graphics pipeline of the
/// world's first frames a first use (the hold is as before then).
fn warm_first_active(mode: WarmFirst) -> bool {
    mode != WarmFirst::Off && HEARTBEAT.load(Ordering::Relaxed) != 0 && !first_drawn().is_empty()
}

/// What a gate (the hold, `gate` while it lasts; the render phases, always)
/// waits for: every queued pipeline, or with the switch acting the first set.
fn held_left(mode: WarmFirst, gate: bool, waiting: u64, first_left: u64) -> u64 {
    // WARM-HOLD-CAP (`LARP_WARM_HOLD_MAX_S`, off): the hold lets the world in after so many
    // seconds; what is left is made behind it, a draw waits for a pipeline not made.
    if gate && waiting > 0 && hold_cap_hit() {
        return 0;
    }
    // HOLD-STALL: the count says pipelines are left but none is queued and none is being
    // made ([`hold_stall_look`]): nothing can lower it, so the hold does not wait for it.
    if gate && HOLD_COUNT_LOST.load(Ordering::Relaxed) {
        return 0;
    }
    held_left_of(warm_first_active(mode), gate, waiting, first_left)
}

/// HOLD-STALL: set when the hold's count was found with nothing behind it.
static HOLD_COUNT_LOST: AtomicBool = AtomicBool::new(false);

/// HOLD-STALL: called by the progress thread while the hold lasts. When no pipeline has been
/// made for 15 s with some left, says (every 15 s) what is left: each lane's queued count, the
/// workers' compiles in flight, and up to 24 of the queued ones (lane, key, first set or not).
/// When nothing is queued and nothing is being made, the count cannot fall any more: said, and
/// the hold no longer waits for it ([`HOLD_COUNT_LOST`]).
fn hold_stall_look(finished: u64, waiting: u64) {
    struct Look {
        finished: u64,
        since: Instant,
        said: Option<Instant>,
    }
    static LOOK: Mutex<Option<Look>> = Mutex::new(None);
    const STALL: Duration = Duration::from_secs(15);
    let mut look = LOOK.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let l = look.get_or_insert(Look { finished, since: now, said: None });
    if waiting == 0 || l.finished != finished {
        *l = Look { finished, since: now, said: None };
        return;
    }
    if l.since.elapsed() < STALL || l.said.is_some_and(|s| s.elapsed() < STALL) {
        return;
    }
    l.said = Some(now);
    let first_left = FIRST_LEFT.load(Ordering::Relaxed);
    let q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let live = |lane: &VecDeque<Arc<Pending>>, state: u8| lane.iter().filter(|p| p.queue_state.load(Ordering::Relaxed) == state).count();
    let lanes = [
        ("requested", live(&q.requested, REQUESTED)),
        ("compute", live(&q.compute_queued, QUEUED)),
        ("first", live(&q.first_queued, QUEUED)),
        ("later_compute", live(&q.later_compute, QUEUED)),
        ("graphics", live(&q.queued, QUEUED)),
    ];
    let queued: usize = lanes.iter().map(|l| l.1).sum();
    let mut shown = Vec::new();
    for (name, lane) in [
        ("requested", &q.requested),
        ("compute", &q.compute_queued),
        ("first", &q.first_queued),
        ("later_compute", &q.later_compute),
        ("graphics", &q.queued),
    ] {
        for p in lane.iter().filter(|p| matches!(p.queue_state.load(Ordering::Relaxed), QUEUED | REQUESTED)) {
            if shown.len() < 24 {
                shown.push(format!("{name}:{}:{}", p.key(), if is_first(p) { "first" } else { "rest" }));
            }
        }
    }
    let in_flight: Vec<String> = q.first_by_worker.iter().map(|(w, k)| format!("w{w}:{k}")).collect();
    let workers = WORKERS.load(Ordering::Relaxed);
    let lost = queued == 0 && q.compiling.is_empty();
    drop(q);
    tracing::warn!(
        stalled_s = l.since.elapsed().as_secs(),
        waiting,
        first_left,
        workers,
        lanes = ?lanes,
        compiles_in_flight = ?in_flight,
        queued_shown = ?shown,
        count_lost = lost,
        "pipelines (HOLD-STALL): the hold has pipelines left and none was made for 15 s; what is left"
    );
    if lost && !HOLD_COUNT_LOST.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            waiting,
            first_left,
            "pipelines (HOLD-STALL): nothing is queued and nothing is being made, but the count says {waiting} left: \
             the count is lost, the hold no longer waits for it"
        );
    }
}

/// `LARP_WARM_HOLD_MAX_S=<seconds>` (WARM-HOLD-CAP, launch, read once; off unless set above 0):
/// the loading hold ends at the latest this long after it first had pipelines to wait for; the
/// rest of the queue is made behind the world as `LARP_WARM_FIRST=drawn` makes its rest, and a
/// draw or dispatch whose pipeline is not made yet waits for it (first-use stalls, no wrong draw).
fn warm_hold_max() -> Option<Duration> {
    static MAX: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        let s = std::env::var("LARP_WARM_HOLD_MAX_S").ok()?.trim().parse::<u64>().ok().filter(|&s| s > 0)?;
        tracing::info!(seconds = s, "pipelines (LARP_WARM_HOLD_MAX_S): the loading hold ends after at most this long; the rest is made behind the world");
        Some(Duration::from_secs(s))
    })
}

/// Whether the hold has lasted [`warm_hold_max`] (said once when it has).
fn hold_cap_hit() -> bool {
    let Some(max) = warm_hold_max() else { return false };
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    if START.get_or_init(Instant::now).elapsed() < max {
        return false;
    }
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        tracing::info!(
            seconds = max.as_secs(),
            waiting = WAITING.load(Ordering::Relaxed),
            first_left = FIRST_LEFT.load(Ordering::Relaxed),
            "pipelines (LARP_WARM_HOLD_MAX_S): the hold's time is up, the world goes in; the rest is made behind it"
        );
    }
    true
}

fn held_left_of(active: bool, gate: bool, waiting: u64, first_left: u64) -> u64 {
    if active && gate { first_left } else { waiting }
}

/// Whether a draw waits for its quad mask variant under the switch: one the
/// old hold would have made (it was queued), and with `lazy` every one.
fn warm_first_variant_waits(mode: WarmFirst, was_queued: bool) -> bool {
    match mode {
        WarmFirst::Off => false,
        WarmFirst::Drawn => was_queued,
        WarmFirst::Lazy => true,
    }
}

/// Says the mode at the first queueing ([`listed`]) and reads the first set.
fn warm_first_begin() {
    let mode = warm_first();
    if mode == WarmFirst::Off {
        return;
    }
    let drawn = first_drawn().len();
    tracing::info!(
        ?mode,
        drawn_before = drawn,
        computes_dispatched_before = first_dispatched().len(),
        "pipelines (LARP_WARM_FIRST, COMPILE-SPEED-1): the hold waits for the first set only (every compute pipeline, \
         the graphics pipelines draws of earlier runs asked for and their quad mask variants); the rest is made behind \
         the world (drawn) or at its first use (lazy); a draw or dispatch waits for any pipeline not made"
    );
    if async_pipelines() != AsyncPipelines::Off || pipeline_wait_budget().is_some() {
        tracing::warn!(
            "LARP_WARM_FIRST with LARP_ASYNC_PIPELINES or LARP_PIPELINE_WAIT_MS: those let a draw go without its pipeline \
             (their own design); with the hold ended early that can be seen"
        );
    }
}

/// The hold ends on the first set: said with the counts, and with `lazy` the
/// rest of the graphics lane taken out of the queue.
fn warm_first_hold_ends(mode: WarmFirst, waiting: u64) {
    if !warm_first_active(mode) {
        tracing::warn!(
            drawn_before = first_drawn().len(),
            "pipelines (LARP_WARM_FIRST): the title's watchdog is not known for this build, or no draws of earlier runs are \
             listed (drawn-pipelines.txt beside the blobs): the hold waited for every pipeline as before"
        );
        return;
    }
    FIRST_HOLD_OVER.store(true, Ordering::Relaxed);
    let mut dropped = 0u64;
    if mode == WarmFirst::Lazy {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let q = &mut *queue;
        let later: Vec<Arc<Pending>> = q.later_compute.drain(..).chain(q.queued.drain(..)).collect();
        for p in later {
            if p.queue_state.compare_exchange(QUEUED, NOT_QUEUED, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
                WAITING.fetch_sub(1, Ordering::Relaxed);
                dropped += 1;
            }
        }
        LAZY_DROPPED.store(dropped, Ordering::Relaxed);
    }
    *FIRST_ENDED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
    tracing::info!(
        ?mode,
        behind = waiting.saturating_sub(dropped),
        left_to_first_use = dropped,
        "pipelines (LARP_WARM_FIRST): the first set is made, the hold ends (the line after this has the counts so far)"
    );
}

/// When the hold ended on the first set.
static FIRST_ENDED: Mutex<Option<Instant>> = Mutex::new(None);

/// After the early hold: a line every 15 s while pipelines are made behind the
/// world, and one when none are left (the old hold's end line, its counts).
fn warm_first_in_play(hold: bool, waiting: u64) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    static DONE_SAID: AtomicBool = AtomicBool::new(false);
    if hold || !FIRST_HOLD_OVER.load(Ordering::Relaxed) || DONE_SAID.load(Ordering::Relaxed) {
        return;
    }
    let since = FIRST_ENDED.lock().unwrap_or_else(|e| e.into_inner()).map_or(0.0, |t| t.elapsed().as_secs_f64());
    let secs = |ns: &AtomicU64| ns.load(Ordering::Relaxed) as f64 / 1e9;
    if waiting == 0 {
        DONE_SAID.store(true, Ordering::Relaxed);
        let (shader_cache_hits, shader_cache_misses) = crate::shader_cache::counts();
        tracing::info!(
            s_after_the_hold = format_args!("{since:.1}"),
            made = FINISHED.load(Ordering::Relaxed),
            loaded_with_blob = super::blobs::LOADED.load(Ordering::Relaxed),
            skipped_with_blob = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
            created_without_blob = super::blobs::MADE.load(Ordering::Relaxed),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed),
            translating_s = format_args!("{:.1}", secs(&super::TRANSLATION_NS[0])),
            workers_making_s = format_args!("{:.1}", secs(&WORKER_NS[1])),
            shader_cache_hits,
            shader_cache_misses,
            left_to_first_use = LAZY_DROPPED.load(Ordering::Relaxed) + LAZY_LEFT.load(Ordering::Relaxed),
            blocked_ms_total = format_args!("{:.3}", blocked_ms()),
            "pipelines (LARP_WARM_FIRST): nothing is made behind the world any more (measure frame times from here)"
        );
        if let Some(report) = crate::shader_cache::rv_report() {
            tracing::info!("shader cache (LARP_CACHE_KEY_RV): {report}");
        }
        return;
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|t| t.elapsed() < Duration::from_secs(15)) {
        return;
    }
    *last = Some(Instant::now());
    tracing::info!(
        s_after_the_hold = format_args!("{since:.1}"),
        left = waiting,
        made = FINISHED.load(Ordering::Relaxed),
        created_without_blob = super::blobs::MADE.load(Ordering::Relaxed),
        made_by_title_threads = MADE_HERE.load(Ordering::Relaxed),
        blocked_ms_total = format_args!("{:.3}", blocked_ms()),
        "pipelines (LARP_WARM_FIRST): made behind the world"
    );
}

/// Starts the thread that shows the queue's progress across the top of
/// the picture while pipelines are being made, a bar and "made / of" for
/// the batch since the queue was last empty ([`panel_shown`]), and that ends the hold.
fn progress() {
    let spawned = std::thread::Builder::new().name("larp-pipelines-progress".into()).spawn(|| {
        // What was finished when the batch began, and since when the queue is empty.
        let mut batch_from = FINISHED.load(Ordering::Relaxed);
        let mut batch_made_from = super::blobs::MADE.load(Ordering::Relaxed);
        let mut batch_loaded_from = super::blobs::LOADED.load(Ordering::Relaxed);
        let mut batch_ahead_from = AHEAD_QUEUED.load(Ordering::Relaxed);
        let mut empty_since: Option<Instant> = None;
        let mut shown: Option<(u64, u64, bool)> = None;
        let mut last_commit_sample = Instant::now();
        let mut commit_warning_active = false;
        // PIPELINE-SPEED-1 (`LARP_REKEEP_DRAWN`): the rounds the hold was prolonged by.
        let mut rekeep_rounds = 0u32;
        // FIRSTDRAW-2: what [`take_back_at_hold_end`] said, once.
        let mut taken_back: Option<(u64, u64)> = None;
        loop {
            std::thread::sleep(Duration::from_millis(250));
            // PIPELINE-SPEED-1 (`LARP_PIPELINE_STAGE_TIMES`): off, nothing.
            stagetimes::tick();
            // PIPELINE-SPEED-1 (`LARP_KEEP_SLOW`): off, one load.
            slow::save(false);
            // MEM-PRO2 round 4: the world in play without `LARP_ASYNC_PIPELINES`
            // ([`world_in_play`]), for the idle release and `LARP_RAM_STREAM_IN_PLAY`.
            // Both off: two loads, `world_loaded` as before.
            let hold_now = HOLD.load(Ordering::Relaxed);
            let in_play =
                (idle::on() || stream::in_play() || crate::ramcut::play_switches_on()).then(|| world_in_play(hold_now));
            // PIPELINE-SPEED-1 (`LARP_PIPELINE_STREAM`): off, one load.
            stream::tick(hold_now, if stream::in_play() { in_play.unwrap_or(false) } else { world_loaded() });
            // MEM-PRO2 round 3 (`LARP_RAM_PIPELINE_IDLE`): off, one load.
            idle::tick(hold_now, in_play.unwrap_or(false));
            // MEM-PRO2 round 7 (`LARP_RAM_PLAY_*`): the in-play instant
            // for the count's thread and the texture feed. Off: one load.
            if crate::ramcut::play_switches_on() && (in_play.unwrap_or(false) || world_loaded()) {
                crate::ramcut::note_in_play();
            }
            let paused = DRAWN_COMMIT_LOW.load(Ordering::Relaxed);
            if commit_sample_wanted(keep_graphics_pipelines(), keep_drawn_pipelines_enabled(), paused)
                && last_commit_sample.elapsed() >= COMMIT_SAMPLE_INTERVAL
            {
                last_commit_sample = Instant::now();
                let _one = GUARD_REFRESH.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(commit) = SystemCommit::sample() {
                    if keep_graphics_pipelines() {
                        let low = commit.headroom() < LOW_COMMIT_HEADROOM_BYTES;
                        if low && !commit_warning_active {
                            commit.report(LOW_COMMIT_HEADROOM_BYTES, "running");
                        }
                        commit_warning_active = low;
                    }
                    // Every sample, not only a low one: a pause ends once
                    // the headroom is back (#2446). A paused guard is
                    // looked at whatever the settings: a quad mask variant's
                    // worker pauses it with drawn-pipeline retention off.
                    if keep_drawn_pipelines_enabled() || DRAWN_COMMIT_LOW.load(Ordering::Relaxed) {
                        apply_drawn_commit_guard(&commit);
                    }
                }
            }
            // (Read on both sides of the two counts below: a new batch begins from the first, and
            // no pipeline in `of` is missing from the second.)
            let ahead_before = AHEAD_QUEUED.load(Ordering::Relaxed);
            let waiting = WAITING.load(Ordering::Relaxed);
            let made = FINISHED.load(Ordering::Relaxed).saturating_sub(batch_from);
            let of = made + waiting;
            let ahead = AHEAD_QUEUED.load(Ordering::Relaxed).saturating_sub(batch_ahead_from);
            let compiled = super::blobs::MADE.load(Ordering::Relaxed).saturating_sub(batch_made_from);
            let loaded = super::blobs::LOADED.load(Ordering::Relaxed).saturating_sub(batch_loaded_from);
            let loading_cache = loaded > 0 && loaded >= compiled;
            let hold = HOLD.load(Ordering::Relaxed);
            // HOLD-STALL: the hold with pipelines left and none made for 15 s: what is left, said.
            if hold {
                hold_stall_look(FINISHED.load(Ordering::Relaxed), waiting);
            }
            // WARMFIRST (`LARP_LOAD_AHEAD`): its line. Off: one load.
            if loadahead::on() {
                loadahead::say_maybe();
            }
            crate::titlethread::say_maybe();
            // COMPILE-SPEED-1 (`LARP_WARM_FIRST`): off, `waiting` as before.
            let mode = warm_first();
            if mode != WarmFirst::Off {
                warm_first_in_play(hold, waiting);
                save_dispatched();
            }
            if held_left(mode, hold, waiting, FIRST_LEFT.load(Ordering::Relaxed)) == 0 {
                let since = *empty_since.get_or_insert_with(Instant::now);
                if hold && LISTED_QUEUED.load(Ordering::Relaxed) && since.elapsed() >= HOLD_EMPTY {
                    // PIPELINE-SPEED-1 (`LARP_REKEEP_DRAWN`): off, at most a line, and the
                    // hold ends as before.
                    if taken_back.is_none() {
                        if rekeep_at_hold_end(&mut rekeep_rounds) || taken_back.insert(take_back_at_hold_end()).1 > 0 {
                            empty_since = None;
                            continue;
                        }
                    }
                    if mode != WarmFirst::Off {
                        warm_first_hold_ends(mode, waiting);
                    }
                    preload_cache_end();
                    note_hold_ended();
                    slow::save(true);
                    release_hold();
                    // PIPELINE-SPEED-1 (`LARP_PIPELINE_STAGE_TIMES`): off, nothing.
                    stagetimes::hold_ended();
                    let (shader_cache_hits, shader_cache_misses) = crate::shader_cache::counts();
                    // The `_s` times are thread-seconds summed over every
                    // thread since the start, as in the "host pipelines: all
                    // made" line: they run past the wall time with workers
                    // side by side.
                    let secs = |ns: &AtomicU64| ns.load(Ordering::Relaxed) as f64 / 1e9;
                    tracing::info!(
                        made,
                        resident_graphics = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
                        loaded_with_blob = super::blobs::LOADED.load(Ordering::Relaxed),
                        skipped_with_blob = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
                        created_without_blob = super::blobs::MADE.load(Ordering::Relaxed),
                        manifest_skipped = super::manifest::SKIPPED.load(Ordering::Relaxed),
                        translating_s = format_args!("{:.1}", secs(&super::TRANSLATION_NS[0])),
                        waiting_for_translations_s = format_args!("{:.1}", secs(&super::TRANSLATION_NS[1])),
                        workers_making_s = format_args!("{:.1}", secs(&WORKER_NS[1])),
                        pipeline_queue_peak = HOLD_PEAK.load(Ordering::Relaxed),
                        blob_writer_queue_peak = super::blobs::queue_peak(),
                        shader_cache_hits,
                        shader_cache_misses,
                        worker_priority_boosts = BOOSTS.load(Ordering::Relaxed),
                        "pipelines: every queued one is made, the title gets its input"
                    );
                    // LARP_CACHE_KEY_PER_SHADER (LARP-CACHE-KEY-1): the per-program
                    // key's tally; nothing with the key as before.
                    if let Some(report) = crate::shader_cache::key_report() {
                        tracing::info!("shader cache per-program key: {report}");
                    }
                    // COMPILE-SPEED-1 (`LARP_CACHE_KEY_RV`): nothing with it off.
                    if let Some(report) = crate::shader_cache::rv_report() {
                        tracing::info!("shader cache (LARP_CACHE_KEY_RV): {report}");
                    }
                    // GPU-RECOMPILE-1: what the exact passes did in the translations made in
                    // this run. A translation taken from the shader cache runs no pass, so 0
                    // seen with a warm cache is no observation, not no site.
                    {
                        use larp_shader::emit::xcost as x;
                        if x::maxmin_prove() || x::clamp_prove() || x::legacy_mul_prove() || x::uniform_recover() || std::env::var_os("LARP_NATIVE_IR").is_some() {
                            let (_, legacy_seen, legacy_proven) = x::counts();
                            let (fix_seen, fix_proven, clamp_seen, clamp_proven) = x::spec_counts();
                            let (uniform_reads, uniform_marked, uniform_branches, uniform_folded) = x::uniform_counts();
                            tracing::info!(
                                legacy_seen,
                                legacy_proven,
                                fix_seen,
                                fix_proven,
                                clamp_seen,
                                clamp_proven,
                                uniform_reads,
                                uniform_marked,
                                uniform_branches,
                                uniform_folded,
                                native_ir_programs = x::native_ir_count(),
                                translated_this_run = shader_cache_misses,
                                "exact passes (LARP_LEGACY_MUL_PROVE / LARP_MAXMIN_PROVE / LARP_CLAMP_PROVE / LARP_UNIFORM / LARP_NATIVE_IR) in the translations made this run (cache hits run none)"
                            );
                        }
                    }
                    if quad_prewarm() != QuadPrewarm::Off {
                        tracing::info!(
                            quad_variants_at_creation = QUAD_AT_CREATION.load(Ordering::Relaxed),
                            "pipelines (LARP_QUAD_PREWARM): quad mask variants queued with their pipeline's creation"
                        );
                    }
                    if effect_prewarm() {
                        tracing::info!(
                            kept = EFFECT_KEPT.load(Ordering::Relaxed),
                            not_drawn_before = EFFECT_ADDED.load(Ordering::Relaxed),
                            max = EFFECT_MAX,
                            "pipelines (LARP_PREWARM_EFFECT_QUADS): effect pipelines kept resident at the hold's end"
                        );
                    }
                    let (listed_not_made, taken_back) = taken_back.unwrap_or_default();
                    if let Some((kept, refused, charged_mb, budget_mb)) = admit::summary() {
                        tracing::info!(
                            kept,
                            refused,
                            charged_mb,
                            budget_mb,
                            listed_not_made,
                            taken_back,
                            "pipelines (LARP_PIPELINE_ADMIT_MB): resident pipelines charged and speculative ones refused at the hold's end"
                        );
                    }
                    // MEMORY-1 (`LARP_MI_PURGE`): the warm-up's freed heap pages, from every worker.
                    larp_core::mipurge::sweep("hold end");
                    // MEMORY-1 (`LARP_SHADER_DXIL_EVICT`): cold translations' host code let go from now on.
                    super::code::start(super::visit_codes);
                    // MEM-PRO2 round 3 (`LARP_RAM_SHADER_CONTAINERS`): cold book containers let go
                    // from now on. Off, nothing.
                    super::bytes::start(super::visit_containers);
                    // PERF/LOWS-1 (`LARP_PIPELINE_PREBIND`): off, nothing.
                    prebind::start();
                    if preload_asked(std::env::var("LARP_PRELOAD").ok().as_deref()) {
                        preload_done(made);
                    }
                }
                if !HOLD.load(Ordering::Relaxed) {
                    batch_from = FINISHED.load(Ordering::Relaxed);
                    batch_made_from = super::blobs::MADE.load(Ordering::Relaxed);
                    batch_loaded_from = super::blobs::LOADED.load(Ordering::Relaxed);
                    batch_ahead_from = ahead_before;
                    if shown.take().is_some() {
                        crate::overlay::hide_top();
                    }
                    continue;
                }
            } else {
                empty_since = None;
            }
            // COMPILE-SPEED-1 (`LARP_WARM_FIRST`): no bar over the world for what
            // is made behind it (a log line every 15 s says it instead).
            if panel_shown(hold, mode == WarmFirst::Off, of, ahead) && shown != Some((made, of, loading_cache)) {
                shown = Some((made, of, loading_cache));
                crate::overlay::show_at_top(progress_panel(made, of, loading_cache));
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread for their progress, the title is not held at its menu");
        note_hold_ended();
        release_hold();
        preload_cache_end();
    }
}

/// Whether the progress panel is up for a batch of `of` pipelines, `ahead` of them queued ahead of
/// their draw: while the title is held, and later (`in_play`: `LARP_WARM_FIRST` off) for a batch of
/// 10 or more that something asked for: a handful made in play would flash the bar, and nothing
/// waits for those queued ahead (FIRSTDRAW-2, REVIEW-111 C: bursts of up to 32 of them).
fn panel_shown(hold: bool, in_play: bool, of: u64, ahead: u64) -> bool {
    const SHOWN_FROM: u64 = 10;
    hold || (in_play && of.saturating_sub(ahead) >= SHOWN_FROM)
}

/// The progress panel: the count, and a bar under it, the panel widened
/// for a title longer than the English one ([`crate::overlay::Panel::fit`]).
fn progress_panel(made: u64, of: u64, loading_cache: bool) -> crate::overlay::Panel {
    use crate::overlay::{Band, Panel, Row, Span, Tone};
    const COLUMNS: u16 = 40;
    let key = if loading_cache { "overlay.loading_pipelines" } else { "overlay.compiling_pipelines" };
    let title = larp_core::i18n::text(key);
    let count = format!("{made} / {of}");
    let count_w = larp_core::i18n::display_width(&count) as u16;
    let filled = if of == 0 { u16::MAX } else { (made * u64::from(u16::MAX) / of) as u16 };
    Panel {
        columns: COLUMNS,
        rows: vec![
            Row {
                band: Band::Plain,
                spans: vec![
                    Span { column: 0, text: title.into(), tone: Tone::Text },
                    Span { column: COLUMNS.saturating_sub(count_w), text: count, tone: Tone::Value },
                ],
            },
            Row { band: Band::Meter { parts: vec![(filled, [120, 170, 255])], mark: None, thick: 4 }, spans: Vec::new() },
        ],
    }
    .fit(COLUMNS)
}

/// Title pipelines created (with shaders): graphics and mesh, compute.
static CREATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The frame a wait budget belongs to (none before the first wait) and what
/// was waited of it, or is taken by a thread waiting now.
type FrameSpent = (Option<u64>, Duration);

/// Waits for `p` while frame `frame` has budget left ([`WAIT_BUDGET`]).
///
/// The frame's budget is one for all threads together: a thread that
/// waits takes what is left of it and gives back what it did not use.
/// Counted only when a wait had ended, the budget was one per thread: each
/// of the title's five recording threads began its first wait of a frame
/// with nothing counted yet and waited the whole half second, 2.5 s of
/// waiting in every frame in which pipelines were being made (several runs:
/// "2504 ms waiting for pipelines" in each such frame).
///
/// The budget is the newest frame's: a thread still recording an older
/// frame when a newer one has begun gets nothing. Reset for it, the count
/// went back to that older frame, the next thread on the newer frame reset
/// it again, and each of them waited a whole budget (#4270).
fn run_with_frame_budget(
    spent_lock: &Mutex<FrameSpent>,
    budget: Duration,
    frame: u64,
    f: impl FnOnce(Duration),
) {
    let left = {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        match spent.0 {
            Some(newest) if frame < newest => Duration::ZERO,
            Some(newest) if frame == newest => {
                let left = budget.saturating_sub(spent.1);
                spent.1 += left;
                left
            }
            // No frame yet, or a newer one: its budget begins, taken whole.
            _ => {
                *spent = (Some(frame), budget);
                budget
            }
        }
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    f(left);
    let whole = started.elapsed();
    BLOCKED_US.fetch_add(whole.as_micros() as u64, Ordering::Relaxed);
    let waited = whole.min(left);
    {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == Some(frame) {
            spent.1 = spent.1.saturating_sub(left - waited);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::PipelineWaitUs, whole.as_micros() as u64);
}

fn wait(p: &Pending, frame: u64) {
    p.waited_for.store(true, Ordering::Relaxed);
    let _zone = larp_tracy::zone!("pipeline: wait in the frame's budget");
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now).
    static SPENT: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
    run_with_frame_budget(&SPENT, WAIT_BUDGET, frame, |left| {
        let started = Instant::now();
        // (A graphics pipeline takes a driver well under the budget mostly;
        // one made here can take longer, and the frame's budget is spent then.)
        if !p.computes() && claim(p) {
            make_here(p);
        } else {
            until_made(p, started, left);
        }
    });
}

/// Waits up to `budget` per title frame (shared across all threads) for a
/// worker to finish `p`, never calling `make_here()` on the title thread.
fn wait_budgeted(p: &Pending, frame: u64, budget: Duration) {
    p.waited_for.store(true, Ordering::Relaxed);
    let _zone = larp_tracy::zone!("pipeline: budgeted worker wait");
    static SPENT: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
    run_with_frame_budget(&SPENT, budget, frame, |left| {
        until_made(p, Instant::now(), left);
    });
}

/// Where a pipeline stands with the makers.
const NOT_QUEUED: u8 = 0;
/// Listed, or created by the title, and asked for by nothing yet.
const QUEUED: u8 = 1;
/// A draw or dispatch asks for it now ([`ready`]): ahead of the queued.
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

/// How far into the graphics lane [`Queue::pop`] looks for a pipeline
/// whose new shaders no other worker is compiling: a material's variants
/// run to more than 64 in the world's load (a model of the queue over its
/// 22,882 pipelines left 441 such starts at 64, 4 at 256).
const GRAPHICS_SCAN: usize = 256;

struct Queue {
    /// Compute pipelines, made ahead of the graphics variants: the slowest
    /// to make start with every worker free, not as the last few. (Each
    /// lane in the order queued: largest shaders first took a quarter
    /// longer, 2,164 s against 1,731 s for the whole set made anew.)
    compute_queued: VecDeque<Arc<Pending>>,
    /// COMPILE-SPEED-1 (`LARP_WARM_FIRST`): graphics pipelines of the first
    /// set ([`is_first`]), ahead of [`Queue::queued`]. Empty with it off.
    first_queued: VecDeque<Arc<Pending>>,
    /// COMPILE-SPEED-1: compute pipelines outside the first set (none dispatched them in
    /// an earlier run), after the first set's lane. Empty with it off.
    later_compute: VecDeque<Arc<Pending>>,
    queued: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
    /// Every shader a popped pipeline had ([`Pending::stage_keys`]): the
    /// first pipeline with one has the driver compile it.
    started: HashSet<usize>,
    /// Of those, the ones the first pipeline is still being made with
    /// (`compiling`), and by which worker: until that worker pops again
    /// ([`Queue::done`]). Each has one first worker.
    compiling: HashSet<usize>,
    first_by_worker: Vec<(usize, usize)>,
    /// `LARP_PIPELINE_PACE` (OWN-LEADS-1 A): what each worker makes now (`pace::Kind`), and
    /// how many make a required / a speculative one. Untouched with the switch off (only
    /// [`Queue::pop_paced`] sets them).
    kind_by: [pace::Kind; BOOSTABLE],
    required_in_flight: usize,
    speculative_in_flight: usize,
}

impl Queue {
    fn new() -> Self {
        Self {
            compute_queued: VecDeque::new(),
            first_queued: VecDeque::new(),
            later_compute: VecDeque::new(),
            queued: VecDeque::new(),
            requested: VecDeque::new(),
            started: HashSet::new(),
            compiling: HashSet::new(),
            first_by_worker: Vec::new(),
            kind_by: [pace::Kind::None; BOOSTABLE],
            required_in_flight: 0,
            speculative_in_flight: 0,
        }
    }

    /// Worker `worker` made what it popped last (or leaves).
    fn done(&mut self, worker: usize) {
        let compiling = &mut self.compiling;
        self.first_by_worker.retain(|&(w, key)| {
            if w == worker {
                compiling.remove(&key);
            }
            w != worker
        });
        self.pace_done(worker);
    }

    /// Notes `p`'s shaders as started, and those no pipeline had before as being compiled by
    /// `worker`.
    fn begin(&mut self, worker: usize, p: &Pending) {
        for key in p.stage_keys() {
            if self.started.insert(key) {
                self.compiling.insert(key);
                self.first_by_worker.push((worker, key));
            }
        }
    }

    /// Moves `p`, asked for and not taken yet, to the front of those asked for; whether anything
    /// changed. Moved, not queued a second time (upstream #470).
    fn promote(&mut self, p: &Arc<Pending>) -> bool {
        if p.queue_state.load(Ordering::Relaxed) != REQUESTED
            || self.requested.front().is_some_and(|first| Arc::ptr_eq(first, p))
        {
            return false;
        }
        let at = self.requested.iter().position(|other| Arc::ptr_eq(other, p));
        let entry = at.and_then(|at| self.requested.remove(at)).unwrap_or_else(|| p.clone());
        self.requested.push_front(entry);
        true
    }

    /// Queues a pipeline, or puts a queued one among those asked for.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            // (OWN-LEADS-1 A) the ask's time, for the always-on wait counters
            let _ = p.requested_ns.compare_exchange(0, pace::now_ns(), Ordering::Relaxed, Ordering::Relaxed);
            self.requested.push_back(p.clone());
        } else if p.computes() {
            if warm_first() != WarmFirst::Off && !is_first(p) {
                self.later_compute.push_back(p.clone());
            } else {
                self.compute_queued.push_back(p.clone());
            }
        } else if warm_first() != WarmFirst::Off && is_first(p) {
            self.first_queued.push_back(p.clone());
        } else if slow::keeps(p.key()) {
            // PIPELINE-SPEED-1 (`LARP_KEEP_SLOW`): ahead of the rest, right after the first set.
            self.queued.push_front(p.clone());
        } else {
            self.queued.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    /// [`enqueue_front`]'s part under the lock: a graphics pipeline not queued goes to the front of
    /// the first set's lane (`first`) or of the graphics lane. Whether it was queued.
    fn push_front_new(&mut self, p: &Arc<Pending>, first: bool) -> bool {
        if p.queue_state.load(Ordering::Relaxed) != NOT_QUEUED || p.computes() {
            return false;
        }
        p.queue_state.store(QUEUED, Ordering::Relaxed);
        if first {
            self.first_queued.push_front(p.clone());
        } else {
            self.queued.push_front(p.clone());
        }
        true
    }

    /// The next pipeline for worker `worker` to make, marked as being made
    /// by it ([`Pending::maker`]) under the queue's lock.
    fn pop(&mut self, worker: usize) -> Option<Arc<Pending>> {
        // `LARP_PIPELINE_PACE` (OWN-LEADS-1 A): off, the order as before ([`Queue::pop_old`]).
        pace::report_maybe();
        if pace::capping() {
            return self.pop_paced(worker, pace::View::now(warm_first_active(warm_first())));
        }
        self.pop_old(worker)
    }

    /// [`Queue::pop`] for a worker `LARP_PSO_MEMORY_LIMIT` leaves out (PERF/LOWS-1): a pipeline
    /// a draw or dispatch asked for, taken as [`Queue::pop`] takes it (asked-for ones come
    /// first in every order), or none; what the worker made before is done either way.
    fn pop_requested_only(&mut self, worker: usize) -> Option<Arc<Pending>> {
        if self.requested.iter().any(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED) {
            return self.pop(worker);
        }
        self.done(worker);
        None
    }

    /// [`Queue::pop`] with `LARP_PIPELINE_PACE` off: the order as before the switch.
    fn pop_old(&mut self, worker: usize) -> Option<Arc<Pending>> {
        self.done(worker);
        // A requested entry can have been claimed by a title thread ([`claim`]).
        let requested = std::iter::from_fn(|| self.requested.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED);
        if let Some(r) = &requested {
            pace::requested_started(r.requested_ns.load(Ordering::Relaxed));
        }
        // A queued entry can have been asked for since, and claimed.
        let p = requested
            .or_else(|| {
                std::iter::from_fn(|| self.compute_queued.pop_front())
                    .find(|p| p.queue_state.load(Ordering::Relaxed) == QUEUED)
            })
            .or_else(|| Self::pop_lane(&mut self.first_queued, &self.compiling))
            .or_else(|| {
                std::iter::from_fn(|| self.later_compute.pop_front())
                    .find(|p| p.queue_state.load(Ordering::Relaxed) == QUEUED)
            })
            .or_else(|| self.pop_graphics())?;
        self.begin(worker, &p);
        p.queue_state.store(MAKING, Ordering::Relaxed);
        p.maker.store(worker_id(worker), Ordering::Release);
        Some(p)
    }

    /// [`Queue::pop`] under `LARP_PIPELINE_PACE` (OWN-LEADS-1 A): the same lanes in the same
    /// order, but a lane whose work is speculative under `v` ([`pace::View::speculative`]) is
    /// entered only if [`pace::admit`] lets it: never while a required pipeline is in flight
    /// (the cutoff: the last required ones of the menu hold finish with no speculative compile
    /// beside them), then at most N at once, none under memory pressure. Requests are taken
    /// first, as before, by any worker; with `LARP_PIPELINE_PACE_RESERVE`, in play, worker 0
    /// takes only those.
    fn pop_paced(&mut self, worker: usize, v: pace::View) -> Option<Arc<Pending>> {
        self.done(worker);
        let requested = std::iter::from_fn(|| self.requested.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED);
        let (p, lane) = match requested {
            Some(r) => {
                pace::requested_started(r.requested_ns.load(Ordering::Relaxed));
                (r, pace::Lane::Requested)
            }
            None => {
                let mut got = None;
                // The lanes are in the order of [`Queue::pop_old`]; under `v` the speculative
                // ones come after the required ones, so a refusal ends the look.
                for lane in [pace::Lane::Compute, pace::Lane::First, pace::Lane::LaterCompute, pace::Lane::Graphics] {
                    if self.lane_empty(lane) {
                        continue;
                    }
                    if v.speculative(lane)
                        && let Err(why) = pace::admit(v, worker, self.required_in_flight, self.speculative_in_flight)
                    {
                        pace::refused(why);
                        break;
                    }
                    if let Some(p) = self.pop_from(lane) {
                        got = Some((p, lane));
                        break;
                    }
                }
                got?
            }
        };
        self.begin(worker, &p);
        p.queue_state.store(MAKING, Ordering::Relaxed);
        p.maker.store(worker_id(worker), Ordering::Release);
        let kind = if v.speculative(lane) { pace::Kind::Speculative } else { pace::Kind::Required };
        if let Some(k) = self.kind_by.get_mut(worker) {
            *k = kind;
        }
        match kind {
            pace::Kind::Speculative => {
                self.speculative_in_flight += 1;
                pace::speculative_started(self.speculative_in_flight);
            }
            _ => self.required_in_flight += 1,
        }
        Some(p)
    }

    /// `LARP_PIPELINE_PACE`: worker `worker` is done with what it took.
    fn pace_done(&mut self, worker: usize) {
        let Some(k) = self.kind_by.get_mut(worker) else { return };
        match std::mem::replace(k, pace::Kind::None) {
            pace::Kind::Required => {
                self.required_in_flight = self.required_in_flight.saturating_sub(1);
                if self.required_in_flight == 0 && !self.speculative_lanes_empty() {
                    // the cutoff is over: the workers it refused may take speculative ones
                    AVAILABLE.notify_all();
                }
            }
            pace::Kind::Speculative => {
                self.speculative_in_flight = self.speculative_in_flight.saturating_sub(1);
                pace::speculative_done(self.speculative_in_flight);
            }
            pace::Kind::None => {}
        }
    }

    fn speculative_lanes_empty(&self) -> bool {
        self.compute_queued.is_empty() && self.first_queued.is_empty() && self.later_compute.is_empty() && self.queued.is_empty()
    }

    fn lane_empty(&self, lane: pace::Lane) -> bool {
        match lane {
            pace::Lane::Requested => self.requested.is_empty(),
            pace::Lane::Compute => self.compute_queued.is_empty(),
            pace::Lane::First => self.first_queued.is_empty(),
            pace::Lane::LaterCompute => self.later_compute.is_empty(),
            pace::Lane::Graphics => self.queued.is_empty(),
        }
    }

    /// The next entry of `lane`, as [`Queue::pop_old`] takes it from that lane.
    fn pop_from(&mut self, lane: pace::Lane) -> Option<Arc<Pending>> {
        match lane {
            pace::Lane::Requested => std::iter::from_fn(|| self.requested.pop_front())
                .find(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED),
            pace::Lane::Compute => std::iter::from_fn(|| self.compute_queued.pop_front())
                .find(|p| p.queue_state.load(Ordering::Relaxed) == QUEUED),
            pace::Lane::First => Self::pop_lane(&mut self.first_queued, &self.compiling),
            pace::Lane::LaterCompute => std::iter::from_fn(|| self.later_compute.pop_front())
                .find(|p| p.queue_state.load(Ordering::Relaxed) == QUEUED),
            pace::Lane::Graphics => self.pop_graphics(),
        }
    }

    /// The first queued graphics pipeline none of whose shaders another
    /// worker is compiling for the first time, within [`GRAPHICS_SCAN`] of
    /// the front; else the front one. The host driver compiles each new
    /// shader at the pipeline it first comes with and reuses it whatever
    /// the partner or state (NVIDIA, cold cache: 5.0 s for a pipeline with
    /// a new mesh and pixel shader, 37 ms with both compiled), and the title
    /// creates a material's variants one after another. Taken in order, 12
    /// workers started 5,943 of the world load's 22,882 pipelines while one
    /// of their shaders was being compiled elsewhere, and the driver compiled
    /// it again: 8,354 s of process time; 7 such starts and 7,164 s (-14 %)
    /// with this (2,000 of them: 1,151-1,177 s against 856-907 s).
    /// Only the order changes, never what is made.
    fn pop_graphics(&mut self) -> Option<Arc<Pending>> {
        Self::pop_lane(&mut self.queued, &self.compiling)
    }

    /// [`Queue::pop_graphics`] of one graphics lane (COMPILE-SPEED-1: the first set's
    /// lane too, [`Queue::first_queued`]).
    fn pop_lane(lane: &mut VecDeque<Arc<Pending>>, compiling: &HashSet<usize>) -> Option<Arc<Pending>> {
        // A queued entry can have been asked for since, and claimed.
        while lane.front().is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != QUEUED) {
            lane.pop_front();
        }
        let at = if compiling.is_empty() {
            0
        } else {
            lane
                .iter()
                .take(GRAPHICS_SCAN)
                .position(|p| {
                    p.queue_state.load(Ordering::Relaxed) == QUEUED
                        && !p.stage_keys().any(|k| compiling.contains(&k))
                })
                .unwrap_or(0)
        };
        lane.remove(at)
    }
}
static QUEUE: std::sync::LazyLock<Mutex<Queue>> = std::sync::LazyLock::new(|| Mutex::new(Queue::new()));
static AVAILABLE: Condvar = Condvar::new();

/// Queues `p`, or puts it ahead of the queued for a draw that asks. Queue
/// changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    // An ask looks under the lock ([`Queue::push`]): a worker may be about
    // to release the pipeline it is making ([`Pending::make`]).
    if priority != REQUESTED && p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            // No worker started: the callers make them, one at a time, not all side by side
            // (upstream #470).
            static ONE: Mutex<()> = Mutex::new(());
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            p.make();
            p.record_watch_stats();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if priority == REQUESTED
        && p.queue_state.load(Ordering::Relaxed) == MAKING
        && p.requested_ns.compare_exchange(0, pace::now_ns(), Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        // (OWN-LEADS-1 A) asked for while a worker makes it: it waits for that compile
        pace::asked_while_making();
    }
    if enqueue(&mut queue, p, priority) {
        AVAILABLE.notify_one();
    }
}

/// [`start`] under the queue's lock: whether anything changed, for the caller to wake workers.
fn enqueue(queue: &mut Queue, p: &Arc<Pending>, priority: u8) -> bool {
    let Some(new) = queue.push(p, priority) else { return false };
    if new {
        if warm_first() != WarmFirst::Off && is_first(p) {
            FIRST_LEFT.fetch_add(1, Ordering::Relaxed);
        }
        let waiting = WAITING.fetch_add(1, Ordering::Relaxed) + 1;
        PEAK.fetch_max(waiting, Ordering::Relaxed);
        HOLD_PEAK.fetch_max(waiting, Ordering::Relaxed);
    }
    true
}

/// [`enqueue`] at the front of its lane, for one not queued (WARMFIRST, `LARP_LOAD_AHEAD`): what
/// a draw is about to ask for goes before what is made behind the world. Whether it was queued.
fn enqueue_front(queue: &mut Queue, p: &Arc<Pending>) -> bool {
    let first = warm_first() != WarmFirst::Off && is_first(p);
    if !queue.push_front_new(p, first) {
        return false;
    }
    if first {
        FIRST_LEFT.fetch_add(1, Ordering::Relaxed);
    }
    // (Before [`WAITING`], for [`panel_shown`].)
    AHEAD_QUEUED.fetch_add(1, Ordering::Relaxed);
    let waiting = WAITING.fetch_add(1, Ordering::Relaxed) + 1;
    PEAK.fetch_max(waiting, Ordering::Relaxed);
    true
}

/// Queued ahead of their draw since the start ([`enqueue_front`]).
static AHEAD_QUEUED: AtomicU64 = AtomicU64::new(0);

/// WARMFIRST (`LARP_LOAD_AHEAD`): whether it is on (read once).
pub(crate) fn load_ahead_on() -> bool {
    loadahead::on()
}

/// WARMFIRST (`LARP_LOAD_AHEAD`): the title's list set the pipeline `p` is the host one of; if it
/// is not made nor queued, it is queued on the workers now, ahead of its draw.
pub(crate) fn load_ahead(p: &Arc<Pending>) {
    loadahead::at_set(p);
}

/// The next pipeline for worker `worker`; none once it is to leave ([`leaves`]).
fn next(worker: usize, steady: usize) -> Option<Arc<Pending>> {
    // MEMORY-1 (`LARP_MI_PURGE`): this worker's freed heap pages, between jobs. Off: one load.
    larp_core::mipurge::tick(true);
    wait_for_room(worker, steady);
    // PERF/LOWS-1 (`LARP_PSO_MEMORY_LIMIT`): off, the loop below as before.
    if memlimit::on() {
        return next_limited(worker, steady);
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let mut idle = larp_core::mipurge::Idle::pipeline();
    loop {
        if leaves(worker, steady, holding_input()) {
            return None;
        }
        if let Some(p) = queue.pop(worker) {
            return Some(p);
        }
        // A worker may have finished its final warm-up job just before the
        // hold-end sweep. Only LARP_MI_COLLECT re-arms after the first pass.
        if let Some(remaining) = idle.remaining() {
            if remaining.is_zero() {
                drop(queue);
                idle.collect();
                queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            } else {
                let wait = if pace::capping() { remaining.min(Duration::from_millis(50)) } else { remaining };
                queue = AVAILABLE.wait_timeout(queue, wait).unwrap_or_else(|e| e.into_inner()).0;
            }
            continue;
        }
        // `LARP_PIPELINE_PACE` capping (OWN-LEADS-1 A): a worker refused one may be woken by no
        // one (the memory mark clears, a pipeline in flight is made by another worker).
        if pace::capping() {
            queue = AVAILABLE.wait_timeout(queue, Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
            continue;
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// The hold's workers that need no look at free memory ([`hold_base_for`]).
static HOLD_BASE: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Keeps one of the hold's extra workers (from [`HOLD_BASE`] on) from its next pipeline until free
/// memory has room for it ([`memlimit::extra_admits`]) or it is to leave ([`leaves`]). What it made
/// last is handed in first, so nothing waits for it.
fn wait_for_room(worker: usize, steady: usize) {
    let base = HOLD_BASE.load(Ordering::Relaxed);
    if worker < base {
        return;
    }
    let mut handed_in = false;
    while !leaves(worker, steady, holding_input())
        && !memlimit::extra_admits(worker, base, BUSY.load(Ordering::Relaxed) as usize)
    {
        if !std::mem::replace(&mut handed_in, true) {
            QUEUE.lock().unwrap_or_else(|e| e.into_inner()).done(worker);
            AVAILABLE.notify_all();
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// [`next`] under `LARP_PSO_MEMORY_LIMIT` (PERF/LOWS-1, `memlimit`): memory is read outside
/// the queue's lock (at most every 250 ms); a worker the limit leaves out (by its index) takes
/// only a pipeline a draw or dispatch asked for. A refused or idle worker looks again within
/// 50 ms: nothing wakes it when memory frees up.
fn next_limited(worker: usize, steady: usize) -> Option<Arc<Pending>> {
    let mut idle = larp_core::mipurge::Idle::pipeline();
    loop {
        if idle.remaining() == Some(Duration::ZERO) {
            idle.collect();
        }
        let workers = WORKERS.load(Ordering::Relaxed) as usize;
        memlimit::refresh_maybe(workers);
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if leaves(worker, steady, holding_input()) {
            return None;
        }
        let p = if memlimit::admits(worker, workers) { queue.pop(worker) } else { queue.pop_requested_only(worker) };
        if p.is_some() {
            return p;
        }
        drop(AVAILABLE.wait_timeout(queue, Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()));
    }
}

/// How many workers make pipelines: three quarters of the logical
/// processors, 2 to 24. A worker is busy for the whole of a compile (the
/// driver's compiler runs on the calling thread), and the whole set is
/// made while the title stands at its menu ([`holding_input`]), where it
/// has little to do itself. On a 32-thread PC (16 cores) the
/// driver's compiles run side by side, at a cost each: the 176 compute
/// pipelines over 0.2 s that one run made one or two at a time took 344 s
/// there, 427 s with eight in flight (1.24 times as long each)
/// and 710 s with 24 (an offline warm of that time on an empty cache, our
/// translation on the same threads, 2.06 times): 8 / 1.24 = 6.5 and
/// 24 / 2.06 = 11.7 compiles' worth at once. Offline, 32 threads made the
/// 83,579 listed pipelines anew in 253 s.
///
/// Fewer on a PC with less memory ([`default_workers_for`]), and more
/// while the title is held at its menu ([`hold_workers_for`]): the second
/// count, of which those past the first leave when the hold ends.
/// On AMD the default is capped at 8: the driver's compiler (amdxc64)
/// crashes under parallel load (larp #208). An explicit
/// `LARP_PRELOAD_THREADS` (or `LARP_PRELOAD_CPU`) value still wins:
/// `low`, `medium`, `high`, `max` or a number.
fn worker_count() -> (usize, usize) {
    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    let ram_gib = total_ram_gib();
    let default = default_workers_for(logical, ram_gib);
    let env_val = std::env::var("LARP_PRELOAD_THREADS")
        .or_else(|_| std::env::var("LARP_PRELOAD_CPU"))
        .ok();
    let asked = match env_val.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("low") => Some((logical / 4).max(1)),
        Some("medium" | "med") => Some((logical / 2).max(2)),
        Some("high") => Some((logical * 3 / 4).clamp(2, 24)),
        Some("max" | "full") => Some(logical.clamp(2, 32)),
        Some(n) => n.parse::<usize>().ok().map(|v| v.clamp(1, 32)),
        None => None,
    };
    let (mut workers, mut while_held) = match asked {
        Some(n) => (n, n),
        None => (default, hold_workers_for(logical, ram_gib)),
    };
    if asked.is_none() && amd_host() {
        workers = workers.min(8);
        while_held = while_held.min(8);
        tracing::info!(
            workers,
            while_held,
            logical,
            "host pipeline workers: AMD default capped at 8 (amdxc64 compiler crashes, larp #208; LARP_PRELOAD_THREADS wins)"
        );
    }
    // A count asked for by hand is taken as it is.
    let base = if asked.is_some() { while_held } else { hold_base_for(logical, ram_gib).min(while_held) };
    HOLD_BASE.store(base, Ordering::Relaxed);
    tracing::info!(workers, while_held, past_this_by_free_memory = base, logical, ram_gib = ?ram_gib, "host pipeline workers: started");
    (workers, while_held)
}

/// Installed physical RAM in GiB (rounded down), or `None` if unavailable.
fn total_ram_gib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut mem = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..unsafe { std::mem::zeroed() }
    };
    // SAFETY: `dwLength` is initialized to the struct's exact size.
    if unsafe { GlobalMemoryStatusEx(&mut mem) } != 0 && mem.ullTotalPhys > 0 {
        Some(mem.ullTotalPhys >> 30)
    } else {
        None
    }
}

/// Default pipeline compiler worker count: scaled to CPU threads AND capped by
/// physical RAM so concurrent D3D12 driver compiles (~400–600 MB working set each)
/// do not exhaust system memory or thrash the pagefile on 16–32 GiB PCs.
///
/// Measured on 12 threads with 32 GiB, the whole set made anew (83,961
/// pipelines, the driver's own cache empty): 8 workers 2,104 s and 9.9 GB
/// private at most, 9 workers 1,854 s and 9.5 GB, 12 workers 1,723 s and
/// 11.5 GB with 13 GB of the PC's memory still free.
fn default_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    let cpu_target = (logical * 3 / 4).clamp(2, 24);
    cpu_target.min(memory_cap(ram_gib)).max(2)
}

/// The most workers a PC's memory lets compile at once.
fn memory_cap(ram_gib: Option<u64>) -> usize {
    // (A PC sold with n GiB reports a little under it: 31 for 32.)
    match ram_gib {
        Some(gb) if gb <= 16 => 4,
        Some(gb) if gb <= 24 => 6,
        Some(gb) if gb <= 32 => 12,
        Some(gb) if gb <= 64 => 16,
        Some(_) => 24,
        None => 8,
    }
}

/// How many workers make pipelines while the title is held at its menu
/// ([`holding_input`]): one for each logical processor, up to 32. The title draws
/// its menu and nothing else then, and the workers stay below its threads'
/// priority. Those past [`hold_base_for`] wait for free memory ([`wait_for_room`]).
fn hold_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    logical.clamp(2, 32).max(default_workers_for(logical, ram_gib))
}

/// How many of [`hold_workers_for`] need no look at free memory: up to 24 and to what
/// the installed memory lets ([`memory_cap`]).
fn hold_base_for(logical: usize, ram_gib: Option<u64>) -> usize {
    logical.clamp(2, 24).min(memory_cap(ram_gib)).max(default_workers_for(logical, ram_gib))
}

/// Whether worker `index` leaves: one of those only the hold has
/// ([`hold_workers_for`]), once the hold is over.
fn leaves(index: usize, steady: usize, holding: bool) -> bool {
    index >= steady && !holding
}

/// The pipeline workers' stack size, if not the default (2 MiB).
///
/// The host driver compiles on these threads: under Wine, vkd3d-proton's
/// DXIL to SPIR-V translation recurses deep enough to pass 2 MiB on some of
/// the title's programs (taken from the Darner fork, `0a7cc751e`).
/// `LARP_WORKER_STACK_MB=<n>` sets it (`0`: the default); unset, 64 MiB
/// under Wine, the default elsewhere. Reserved, not committed: it costs
/// address space, not memory.
pub(crate) fn worker_stack() -> Option<usize> {
    let mb = std::env::var("LARP_WORKER_STACK_MB").ok().and_then(|v| v.trim().parse::<usize>().ok());
    match mb {
        Some(0) => None,
        Some(mb) => Some(mb.min(1024) << 20),
        None => crate::host::on_wine().then_some(64 << 20),
    }
}

/// Starts the workers ([`worker_count`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        guard_start();
        let (steady, while_held) = worker_count();
        for i in 0..while_held {
            running |= spawn_worker_slot(i, steady);
        }
        running
    })
}

/// Whether the workers run at normal priority while the title is held at
/// its menu ([`holding_input`]), and below normal only from then on.
/// `LARP_PIPELINE_HOLD_PRIORITY=normal|below`.
fn raise_in_hold() -> bool {
    static RAISE: OnceLock<bool> = OnceLock::new();
    *RAISE.get_or_init(|| parse_raise_in_hold(std::env::var("LARP_PIPELINE_HOLD_PRIORITY").ok().as_deref()))
}

fn parse_raise_in_hold(value: Option<&str>) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("normal" | "1") => true,
        Some("below" | "below_normal" | "0") => false,
        _ => RAISE_IN_HOLD_DEFAULT,
    }
}

const RAISE_IN_HOLD_DEFAULT: bool = false;

/// Whether a worker runs at normal priority for the pipeline it makes next.
fn raised_now(holding: bool, raise_in_hold: bool) -> bool {
    holding && raise_in_hold
}

/// Starts pipeline worker `i` (of which those from `steady` on leave when
/// the hold ends, [`leaves`]). A worker the driver's compiler crashes under
/// never returns (`LARP_COMPILER_GUARD`, [`guard_start`]): [`lost`] starts
/// another in its place, with the same `i`.
fn spawn_worker_slot(i: usize, steady: usize) -> bool {
    let slot = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
    if let Some(role) = SLOT_ROLE.get(slot) {
        role.store(i, Ordering::Relaxed);
    }
    STEADY.store(steady, Ordering::Relaxed);
    let mut builder = std::thread::Builder::new().name(format!("larp-pipelines-{i}"));
    if let Some(stack) = worker_stack() {
        builder = builder.stack_size(stack);
    }
    // Before it runs: it counts itself out when it leaves.
    WORKERS.fetch_add(1, Ordering::Relaxed);
    let spawned = builder.spawn(move || {
                    WORKER_SLOT.set(slot);
                    register_worker(i);
                    // Its lock and mark ([`PRIORITY_LOCKS`], [`BOOSTED`]); a
                    // worker past them has its own, which no waiter raises by.
                    let spare = (Mutex::new(()), AtomicU8::new(BOOST_NONE));
                    let (lock, mark) = match (PRIORITY_LOCKS.get(i), BOOSTED.get(i)) {
                        (Some(lock), Some(mark)) => (&lock.0, &mark.0),
                        _ => (&spare.0, &spare.1),
                    };
                    let mut raised: Option<bool> = None;
                    loop {
                        if leaves(i, steady, holding_input()) {
                            QUEUE.lock().unwrap_or_else(|e| e.into_inner()).done(i);
                            WORKERS.fetch_sub(1, Ordering::Relaxed);
                            // A wake meant for a worker that stays.
                            AVAILABLE.notify_all();
                            return;
                        }
                        let asked = Instant::now();
                        // None: it leaves, above.
                        let Some(p) = next(i, steady) else { continue };
                        // A draw asked for it before this worker took it: a
                        // title thread may be waiting for it since it was
                        // queued, and found no maker to raise then
                        // ([`until_made`] raises at each wake, and the next
                        // wake may be this pipeline made). Raised from the
                        // start, and set back after it ([`after_made`]).
                        if boost_on_pop(lock, mark, &p, || set_own_thread_priority(true)) {
                            BOOSTS.fetch_add(1, Ordering::Relaxed);
                        }
                        // Below the title's own threads (loading, recording),
                        // but not while it is held at its menu, where it has
                        // little to do ([`raise_in_hold`]); not over a raise
                        // a waiter made meanwhile ([`set_own_priority`]).
                        let want = raised_now(holding_input(), raise_in_hold());
                        raised = set_own_priority(lock, mark, raised, want, |normal| {
                            set_own_thread_priority(normal);
                        });
                        let began = Instant::now();
                        BUSY.fetch_add(1, Ordering::Relaxed);
                        {
                            // Cleared however `make` ends: no stale maker
                            // for a waiter to raise.
                            let _making = Making::new(&p.maker, worker_id(i));
                            // If the driver's compiler crashes in here this
                            // thread never returns: [`lost`] accounts for
                            // what follows for it (`LARP_COMPILER_GUARD`).
                            let _compile = Compile::begin(slot, &p);
                            p.make();
                            p.record_watch_stats();
                        }
                        BUSY.fetch_sub(1, Ordering::Relaxed);
                        // Raised by a waiter: only the worker sets itself
                        // back, at its next pipeline ([`after_made`]).
                        raised = after_made(lock, mark, raised);
                        let ns = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
                        WORKER_NS[0].fetch_add(ns(began - asked), Ordering::Relaxed);
                        WORKER_NS[1].fetch_add(ns(began.elapsed()), Ordering::Relaxed);
                        finished(&p);
                    }
                });
    if let Err(e) = spawned {
        WORKERS.fetch_sub(1, Ordering::Relaxed);
        tracing::warn!(error = %e, "host pipeline workers: one not started");
        false
    } else {
        true
    }
}

/// Workers a waiting thread can raise ([`boost_maker`]); any past these
/// keep their own priority throughout.
const BOOSTABLE: usize = 64;

/// Each worker's thread, duplicated with only the rights to set and read
/// its priority ([`register_worker`]); 0 before it starts or if that
/// failed. Never closed: a waiter may hold one it just read, and a closed
/// handle's value can be reused for another object; a thread that left
/// keeps a valid handle its priority calls fail on.
static WORKER_HANDLES: [AtomicUsize; BOOSTABLE] = [const { AtomicUsize::new(0) }; BOOSTABLE];

/// Boost state per worker in [`BOOSTED`]: unboosted, provisionally
/// checking ownership under [`PRIORITY_LOCKS`], or raised to normal priority.
/// Separating `BOOST_CHECKING` from `BOOST_RAISED` keeps `after_made`
/// lock-free when unboosted without letting a stale waiter's provisional
/// check make a live waiter (or `boost_on_pop`) skip raising on its
/// lock-free fast path.
const BOOST_NONE: u8 = 0;
const BOOST_CHECKING: u8 = 1;
const BOOST_RAISED: u8 = 2;

/// Workers raised to normal priority by a thread waiting for the pipeline
/// they make ([`boost_maker`]), until they set themselves back
/// ([`after_made`]). Set and cleared only under the worker's lock
/// ([`PRIORITY_LOCKS`]); read without it only to skip taking it.
static BOOSTED: [Aligned<AtomicU8>; BOOSTABLE] = [const { Aligned(AtomicU8::new(BOOST_NONE)) }; BOOSTABLE];

/// Taken around each change of worker `i`'s priority and of its mark in
/// [`BOOSTED`], by the worker and by the threads that raise it: every
/// priority call on one worker is ordered by it, so a worker never sets
/// itself back over a raise it has not seen, and a raise never lands after
/// the worker is done with the pipeline it was for. Not taken by a worker
/// whose priority stays as it knows it, nor by a waiter that finds it marked.
static PRIORITY_LOCKS: [Aligned<Mutex<()>>; BOOSTABLE] = [const { Aligned(Mutex::new(())) }; BOOSTABLE];

/// Worker `i`'s id in [`Pending::maker`]: its index plus one.
fn worker_id(i: usize) -> u32 {
    u32::try_from(i + 1).unwrap_or(u32::MAX)
}

/// Sets the calling worker's own priority: normal, or below normal.
/// Whether it was set.
fn set_own_thread_priority(normal: bool) -> bool {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL,
    };
    let priority = if normal { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_BELOW_NORMAL };
    // SAFETY: a plain call on our own thread's pseudo handle.
    unsafe { SetThreadPriority(GetCurrentThread(), priority) != 0 }
}

/// Keeps worker `i`'s thread handle for [`boost_maker`] (on the worker's own thread).
fn register_worker(i: usize) {
    use windows_sys::Win32::Foundation::{DuplicateHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_INFORMATION,
        THREAD_SET_LIMITED_INFORMATION,
    };
    let Some(slot) = WORKER_HANDLES.get(i) else { return };
    let mut handle: HANDLE = std::ptr::null_mut();
    // Wine checks `THREAD_SET_INFORMATION` for a thread's base priority.
    let access = if crate::host::on_wine() { THREAD_SET_INFORMATION } else { THREAD_SET_LIMITED_INFORMATION };
    // SAFETY: duplicates this thread's pseudo handle into a real one, for
    // this process, with no options.
    let duplicated = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentThread(),
            GetCurrentProcess(),
            &mut handle,
            access | THREAD_QUERY_LIMITED_INFORMATION,
            0,
            0,
        )
    } != 0;
    if duplicated {
        slot.store(handle as usize, Ordering::Release);
    } else {
        tracing::debug!(worker = i, "host pipeline workers: no handle to raise one by, waits on it are not boosted");
    }
}

/// The worker a thread waiting for a pipeline raises: the one making it
/// (`maker`, its index plus one, [`Pending::maker`]), unless it is made or
/// past [`BOOSTABLE`].
fn boost_target(maker: u32, made: bool) -> Option<usize> {
    let i = usize::try_from(maker).ok()?.checked_sub(1)?;
    (!made && i < BOOSTABLE).then_some(i)
}

/// Raises a worker (`raise`) and marks it raised (`mark`), under its lock
/// (`lock`), if it is not marked yet and still makes the pipeline the raise
/// is for (`still_making`): whether it raised it. A `raise` that fails
/// (false) leaves it unmarked. Once at most, never retried: the worker
/// clears the mark and sets itself back only under the same lock
/// ([`after_made`], [`set_own_priority`]), so no raise lands unmarked after
/// it set itself back, and none outlasts the pipeline it was for.
///
/// `BOOST_CHECKING` is stored before `still_making` looks, as the worker
/// gives the pipeline up ([`Making`]) before it looks at the mark
/// ([`after_made`]), all sequentially consistent: either the worker sees
/// `!= BOOST_NONE` and waits for the lock to clear it, or `still_making`
/// sees the pipeline given up and the mark returns to `BOOST_NONE` with no
/// raise. Because the lock-free fast path only skips on `BOOST_RAISED`, a
/// stale waiter checking an already-finished pipeline never causes a
/// concurrent live waiter or `boost_on_pop` to skip raising.
fn raise_marked(
    lock: &Mutex<()>,
    mark: &AtomicU8,
    still_making: impl FnOnce() -> bool,
    raise: impl FnOnce() -> bool,
) -> bool {
    if mark.load(Ordering::Acquire) == BOOST_RAISED {
        return false;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.load(Ordering::Relaxed) == BOOST_RAISED {
        return false;
    }
    mark.store(BOOST_CHECKING, Ordering::SeqCst);
    if still_making() && raise() {
        mark.store(BOOST_RAISED, Ordering::SeqCst);
        return true;
    }
    mark.store(BOOST_NONE, Ordering::SeqCst);
    false
}

/// A worker's priority as it knows it (`raised`, [`raised_now`]) after a
/// pipeline: forgotten if a waiter raised it meanwhile (`mark`), so the
/// worker sets it again before its next pipeline. Waiters only raise; only
/// the worker lowers itself. Its lock (`lock`) is taken only when
/// `mark != BOOST_NONE`.
fn after_made(lock: &Mutex<()>, mark: &AtomicU8, raised: Option<bool>) -> Option<bool> {
    if mark.load(Ordering::SeqCst) == BOOST_NONE {
        return raised;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.swap(BOOST_NONE, Ordering::SeqCst) == BOOST_RAISED { None } else { raised }
}

/// Sets a worker's own priority (`set`, normal if true) to `want` for its
/// next pipeline, unless it has it already as it knows it (`raised`), or a
/// waiter raised it (`mark`): raised, it stays so until [`after_made`].
/// The priority it knows then. Under its lock (`lock`) only to change it,
/// so no waiter's raise falls between the look at the mark and the change.
fn set_own_priority(
    lock: &Mutex<()>,
    mark: &AtomicU8,
    raised: Option<bool>,
    want: bool,
    set: impl FnOnce(bool),
) -> Option<bool> {
    if raised == Some(want) {
        return raised;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.load(Ordering::Relaxed) == BOOST_RAISED {
        return raised;
    }
    set(want);
    Some(want)
}

/// Raises a worker that just took `p` ([`Queue::pop`]) itself (`raise`), if
/// a draw asked for `p` before ([`ready`] marks the ask before it queues it,
/// under the queue's lock): whether it did ([`raise_marked`]). A thread that
/// waits for `p` and looks at its maker later ([`boost_maker`]) finds it
/// marked and leaves it.
fn boost_on_pop(lock: &Mutex<()>, mark: &AtomicU8, p: &Pending, raise: impl FnOnce() -> bool) -> bool {
    p.asked.load(Ordering::Relaxed) != u64::MAX && raise_marked(lock, mark, || true, raise)
}

/// Raises the worker making `p` (`raise`, given its index), through its
/// lock and mark in `locks` and `marks` ([`raise_marked`]): whether it did.
/// Its maker is looked at again under the lock, so a worker that finished
/// `p` or gave it up to another meanwhile is left as it is.
fn boost_maker_in(
    p: &Pending,
    locks: &[Aligned<Mutex<()>>],
    marks: &[Aligned<AtomicU8>],
    raise: impl FnOnce(usize) -> bool,
) -> bool {
    let target = || boost_target(p.maker.load(Ordering::SeqCst), p.made.get().is_some());
    let Some(i) = target() else { return false };
    let (Some(lock), Some(mark)) = (locks.get(i), marks.get(i)) else { return false };
    raise_marked(lock, mark, || target() == Some(i), || raise(i))
}

/// Raises the worker making `p` to normal priority, for a thread that waits
/// for it: a below-normal worker is otherwise preempted by the title's own
/// threads while the title's render thread waits on it (priority
/// inversion). Once per worker until it sets itself back ([`after_made`]);
/// never one that is done with `p` ([`boost_maker_in`]).
fn boost_maker(p: &Pending) {
    let raised = boost_maker_in(p, &PRIORITY_LOCKS, &BOOSTED, |i| {
        let handle = WORKER_HANDLES[i].load(Ordering::Acquire);
        // SAFETY: a handle of ours with the right to set the priority, never closed.
        handle != 0
            && unsafe {
                use windows_sys::Win32::System::Threading::{SetThreadPriority, THREAD_PRIORITY_NORMAL};
                SetThreadPriority(handle as windows_sys::Win32::Foundation::HANDLE, THREAD_PRIORITY_NORMAL) != 0
            }
    });
    if raised {
        BOOSTS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Workers raised by a waiting thread ([`boost_maker`]), since the start.
static BOOSTS: AtomicU64 = AtomicU64::new(0);

/// Gives up a pipeline's maker (`slot`, [`Pending::maker`]) when the worker
/// whose id it holds (`id`, [`worker_id`]) is done with it, however
/// [`Pending::make`] ends. Left to another worker that took it since: one
/// released unasked ([`Pending::release_if_unasked`]) can be asked for,
/// queued and taken again before the worker that released it gets here.
struct Making<'a> {
    slot: &'a AtomicU32,
    id: u32,
}

impl<'a> Making<'a> {
    fn new(slot: &'a AtomicU32, id: u32) -> Self {
        Self { slot, id }
    }
}

impl Drop for Making<'_> {
    fn drop(&mut self) {
        // Sequentially consistent, before the worker looks at its mark
        // ([`raise_marked`]).
        let _ = self.slot.compare_exchange(self.id, 0, Ordering::SeqCst, Ordering::SeqCst);
    }
}

/// The workers' time since the start, in ns: waiting for a pipeline to
/// make, and making them (of which the translations' and the host's are
/// `TRANSLATION_NS` and the blobs' counts). Read by [`say_drained`].
static WORKER_NS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The most pipelines waiting at once since the start: never reset, unlike
/// [`PEAK`] ([`say_drained`]); said when the hold ends ([`progress`]).
static HOLD_PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: the "host pipelines: all made" line, after
/// a batch of 10 or more.
fn say_drained() {
    use super::blobs::{LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        let (from_blob, compiled) = super::blobs::in_play_counts();
        tracing::debug!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed),
            created_in_play = from_blob.n + compiled.n,
            created_in_play_from_blob = from_blob.n,
            from_blob_driver_ms = format_args!("{:.1}", from_blob.total_ms),
            from_blob_longest_ms = format_args!("{:.1}", from_blob.longest_ms),
            created_in_play_compiled = compiled.n,
            compiled_driver_ms = format_args!("{:.1}", compiled.total_ms),
            compiled_longest_ms = format_args!("{:.1}", compiled.longest_ms),
            blocked_ms_total = format_args!("{:.3}", blocked_ms()),
            kept_for_draws = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
            kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
            released_unasked = RELEASED.load(Ordering::Relaxed),
            not_made_blob_on_disk = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
            lasting_waits_kept = KEPT[0].load(Ordering::Relaxed),
            lasting_waits_lost = KEPT[1].load(Ordering::Relaxed),
            lasting_wait_ms = KEPT_MS.load(Ordering::Relaxed),
            created_graphics = CREATED[0].load(Ordering::Relaxed),
            created_compute = CREATED[1].load(Ordering::Relaxed),
            skipped_compiler_crash_list = SKIPPED_BAD.load(Ordering::Relaxed),
            workers_lost_to_compiler_crashes = GUARD_CAUGHT.load(Ordering::Relaxed),
            short_wait_episodes = SHORT[0].load(Ordering::Relaxed),
            short_wait_episode_ms = SHORT[1].load(Ordering::Relaxed),
            watchdog_feeds = FEEDS.load(Ordering::Relaxed),
            resident_gb = %crate::host::resident_gb(crate::host::private_resident()),
            workers_waiting_s = WORKER_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            workers_making_s = WORKER_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            translating_s = super::TRANSLATION_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            waiting_for_translations_s =
                super::TRANSLATION_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            "host pipelines: all made"
        );
    }
}

/// Breakable-glass alpha prepass pixel shader that crashes AMD's `amdxc64`
/// shader compiler on RX 9060 XT / 9070 XT (RDNA 3/4). Skipped automatically
/// on AMD GPUs unless `LARP_AMD_GLASS_PREPASS=1`.
const AMD_GLASS_PREPASS: &str = "cad3ecfdcdcf2a7d";

/// Parses `LARP_LEAVE_OUT` hashes (with an optional `0x` prefix) and invalid entries.
fn parse_leave_out(value: Option<&str>) -> (Vec<String>, Vec<String>) {
    let mut hashes = Vec::new();
    let mut invalid = Vec::new();
    for raw in value.unwrap_or_default().split(',') {
        let token = raw.trim();
        if token.is_empty() {
            continue;
        }
        let hash = token
            .strip_prefix("0x")
            .or_else(|| token.strip_prefix("0X"))
            .unwrap_or(token)
            .to_ascii_lowercase();
        if hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            if !hashes.contains(&hash) {
                hashes.push(hash);
            }
        } else {
            invalid.push(token.to_owned());
        }
    }
    (hashes, invalid)
}

/// Shader hashes whose pipelines are skipped via `LARP_LEAVE_OUT=<hash>[,...]`.
fn leave_out() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let value = std::env::var("LARP_LEAVE_OUT").ok();
        let (hashes, invalid) = parse_leave_out(value.as_deref());
        if !invalid.is_empty() {
            tracing::warn!(
                invalid = ?invalid,
                valid = hashes.len(),
                "LARP_LEAVE_OUT ignored invalid shader hash entries"
            );
        }
        hashes
    })
}

fn amd_glass_left_out(shaders: &[Arc<Shader>]) -> bool {
    static KEEP: OnceLock<bool> = OnceLock::new();
    if *KEEP.get_or_init(|| std::env::var_os("LARP_AMD_GLASS_PREPASS").is_some_and(|v| v == "1")) {
        return false;
    }
    static IS_AMD: OnceLock<bool> = OnceLock::new();
    let is_amd = *IS_AMD.get_or_init(|| crate::host::host().is_some_and(|h| h.is_amd()));
    is_amd && shaders.iter().any(|s| s.hash.eq_ignore_ascii_case(AMD_GLASS_PREPASS))
}

fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    left_out_from(shaders, leave_out(), amd_glass_left_out(shaders))
}

/// The driver crash workaround takes precedence over the skip list.
fn left_out_from(
    shaders: &[Arc<Shader>],
    leave_out: &[String],
    glass_prepass_skipped: bool,
) -> Option<&'static str> {
    if glass_prepass_skipped {
        return Some("AMD amdxc64 breakable-glass prepass crash workaround (LARP_AMD_GLASS_PREPASS=1 keeps it)");
    }
    super::named_in(shaders, leave_out).map(|_| "named in LARP_LEAVE_OUT")
}

/// Compiler crashes and hangs recorded by the runtime guard, one per line
/// (`warm-bad.txt` beside the pipeline blobs). Ported from RedHex's
/// `pipeline/known.rs`, from eikkapine/jaxe amd 09023980: recorded entries
/// use `<key> fp=<fingerprint> ...` so older binaries still see the key in
/// column one while translator updates retry them automatically; bare
/// `<key> ...` lines remain compatible and `#` begins a comment.
pub(crate) const WARM_BAD_FILE: &str = "warm-bad.txt";

/// Pipelines not made for being on the warm-bad list: the driver's compiler
/// crashed on them before.
static SKIPPED_BAD: AtomicU64 = AtomicU64::new(0);
/// Workers the driver's compiler crashed under and `lost` replaced.
static GUARD_CAUGHT: AtomicU64 = AtomicU64::new(0);

/// The keys of the pipelines the driver's compiler crashed or hung on.
/// Loaded on first use; `LARP_WARM_BAD=0` leaves the file unread.
static BAD_KEYS: Mutex<Option<HashSet<String>>> = Mutex::new(None);

/// Whether `warm-bad.txt` is ignored (`LARP_WARM_BAD=0`).
fn warm_bad_disabled() -> bool {
    std::env::var("LARP_WARM_BAD").is_ok_and(|v| v.trim() == "0")
}

/// Whether the host GPU is an AMD card (read-only use of the existing host
/// detector; `host.rs` is untouched by this lane).
fn amd_host() -> bool {
    static AMD: OnceLock<bool> = OnceLock::new();
    *AMD.get_or_init(|| crate::host::host().is_some_and(|h| h.is_amd()))
}

/// What a warm-bad entry depends on besides the title: the translator with
/// its settings, the crate build, the host vendor and its driver's version.
/// A translator or driver update retries guarded pipelines automatically;
/// bare-key lines apply regardless.
fn warm_fingerprint() -> String {
    let mut h = blake3::Hasher::new();
    for source in larp_shader::sources() {
        h.update(&(source.len() as u64).to_le_bytes());
        h.update(source.as_bytes());
    }
    h.update(env!("CARGO_PKG_VERSION").as_bytes());
    h.update(&[u8::from(amd_host())]);
    h.update(&driver_version().to_le_bytes());
    h.finalize().to_hex()[..16].to_owned()
}

/// The host adapter's user-mode driver version (DXGI's
/// `CheckInterfaceSupport`), 0 when it is not told.
fn driver_version() -> i64 {
    static VERSION: OnceLock<i64> = OnceLock::new();
    *VERSION.get_or_init(|| {
        use windows::Win32::Graphics::Dxgi::*;
        use windows::core::Interface;
        let Some(host) = crate::host::host() else {
            return 0;
        };
        // SAFETY: plain factory and adapter queries for a live device.
        unsafe {
            CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter1>(host.device.GetAdapterLuid()))
                .and_then(|adapter| adapter.CheckInterfaceSupport(&IDXGIDevice::IID))
                .unwrap_or(0)
        }
    })
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Appends `line` to the list at `path` as a line of its own, in one write.
/// A run that ended while it wrote can leave the last line without its end;
/// joined onto a comment or another entry, an entry would be no entry.
fn append_line(path: &std::path::Path, line: &str) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom, Write};
    let mut file = std::fs::OpenOptions::new().create(true).read(true).append(true).open(path)?;
    let mut last = [b'\n'];
    if file.metadata()?.len() > 0 {
        file.seek(SeekFrom::End(-1))?;
        file.read_exact(&mut last)?;
    }
    let before = if last == [b'\n'] { "" } else { "\n" };
    file.write_all(format!("{before}{line}\n").as_bytes())
}

/// Formats a `warm-bad.txt` entry with the pipeline key in column one (so
/// older binaries still quarantine the key) and a tagged fingerprint so
/// translator updates retry it automatically.
fn format_bad_entry(key: &str, fingerprint: &str, reason: &str) -> String {
    if reason.is_empty() {
        format!("{key} fp={fingerprint}")
    } else {
        format!("{key} fp={fingerprint} {reason}")
    }
}

/// Pipeline keys from `warm-bad.txt` that apply to `fingerprint`.
///
/// Blank lines and `#` comments are ignored. Entries tagged with a
/// fingerprint (`<key> fp=<16-hex-fingerprint> ...`, or
/// `<16-hex-fingerprint> <32-hex-key> ...`) apply only when their
/// fingerprint matches `fingerprint`, so a translator update
/// automatically retries them. Legacy or manually added bare-key lines
/// (`<key> ...`) continue to apply regardless of fingerprint.
fn parse_bad_keys(text: &str, fingerprint: &str) -> HashSet<String> {
    let mut keys = HashSet::new();
    for line in text.lines() {
        let line = line.trim_start();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(first) = parts.next() else {
            continue;
        };
        if let Some(second) = parts.next() {
            if let Some(fp) = second.strip_prefix("fp=")
                && is_hex(fp, 16)
            {
                if fp == fingerprint {
                    keys.insert(first.to_owned());
                }
                continue;
            }
            if is_hex(first, 16) && is_hex(second, 32) {
                if first == fingerprint {
                    keys.insert(second.to_owned());
                }
                continue;
            }
        }
        keys.insert(first.to_owned());
    }
    keys
}

fn bad_keys<R>(f: impl FnOnce(&mut HashSet<String>) -> R) -> R {
    let mut keys = BAD_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    let keys = keys.get_or_insert_with(|| {
        if warm_bad_disabled() {
            return Default::default();
        }
        let listed = super::blobs::dir()
            .and_then(|d| std::fs::read_to_string(d.join(WARM_BAD_FILE)).ok())
            .unwrap_or_default();
        if listed.is_empty() {
            return Default::default();
        }
        parse_bad_keys(&listed, &warm_fingerprint())
    });
    f(keys)
}

fn is_bad_key(key: &str) -> bool {
    bad_keys(|keys| keys.contains(key))
}

/// Whether the driver's compiler crashes are caught: `LARP_COMPILER_GUARD=1`.
/// Off unless set in ours (upstream has it on): it is a handler on the
/// pipeline workers and a list of pipelines left out, made for AMD's
/// compiler (larp #208), and not a plain fix on the cards we run.
fn guard_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::donorsw::opt_in("LARP_COMPILER_GUARD"))
}

/// Worker threads that can be told apart by the guard, over the run.
const MAX_SLOTS: usize = 128;
/// Per worker slot: its compile crashed (set in the handler), where.
static CRASHED: [AtomicBool; MAX_SLOTS] = [const { AtomicBool::new(false) }; MAX_SLOTS];
static FAULT_ADDR: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static FAULT_RIP: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);
/// Per worker slot: the worker index ([`spawn_worker_slot`]'s `i`) its
/// thread took, for the one [`lost`] starts in its place.
static SLOT_ROLE: [AtomicUsize; MAX_SLOTS] = [const { AtomicUsize::new(usize::MAX) }; MAX_SLOTS];
/// The workers that stay once the hold ends ([`worker_count`]'s first).
static STEADY: AtomicUsize = AtomicUsize::new(0);
/// The event the handler signals (a Win32 handle).
static CRASH_EVENT: AtomicUsize = AtomicUsize::new(0);
/// What each slot's worker is making. Never locked by the handler.
static ACTIVE_JOBS: Mutex<Vec<Option<Arc<Pending>>>> = Mutex::new(Vec::new());

thread_local! {
    /// This worker's slot (`usize::MAX`: none).
    static WORKER_SLOT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    /// Whether this thread is inside the compile of a pipeline.
    static COMPILING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A worker's compile of `p`: noted for the guard while it lasts.
struct Compile {
    slot: usize,
}

impl Compile {
    fn begin(slot: usize, p: &Arc<Pending>) -> Compile {
        if slot < MAX_SLOTS && guard_on() {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if jobs.len() < MAX_SLOTS {
                jobs.resize(MAX_SLOTS, None);
            }
            jobs[slot] = Some(p.clone());
            COMPILING.set(true);
        }
        Compile { slot }
    }
}

impl Drop for Compile {
    fn drop(&mut self) {
        if COMPILING.replace(false) && self.slot < MAX_SLOTS {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(job) = jobs.get_mut(self.slot) {
                *job = None;
            }
        }
    }
}

/// Installs the handler for the driver's compiler crashing (AMD's does on an
/// RX 9070 XT, and not on the same pipelines in every run: an access of the
/// first pages in `amdxc64.dll`, larp #208) and the thread that deals with
/// what it left. The handler does the least there is: it notes where,
/// signals, and leaves the worker asleep for good. No allocation, no lock,
/// no file: the crash may have been under any of them. The watcher puts the
/// pipeline on the list of those left out (`warm-bad.txt`), says it is not
/// made and starts another worker.
fn guard_start() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    use windows_sys::Win32::System::Threading::CreateEventW;
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !guard_on() {
        return;
    }
    ONCE.call_once(|| {
        // SAFETY: an unnamed auto-reset event, no security attributes.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            tracing::warn!("no event for the driver's compiler crashes: they are not caught");
            return;
        }
        CRASH_EVENT.store(event as usize, Ordering::Release);
        let spawned = std::thread::Builder::new().name("larp-pipeline-watch".into()).spawn(watch);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread for the driver's compiler crashes: they are not caught");
            return;
        }
        // SAFETY: a handler that lives as long as the process.
        unsafe {
            AddVectoredExceptionHandler(1, Some(compiler_crashed));
        }
        tracing::info!("the driver's compiler crashing on a worker is caught (LARP_COMPILER_GUARD=0: not)");
    });
}

/// The handler: a worker inside a compile read or wrote one of the first
/// pages. See [`guard_start`].
unsafe extern "system" fn compiler_crashed(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_CONTINUE_SEARCH;
    use windows_sys::Win32::System::Threading::{SetEvent, Sleep};
    // SAFETY: the system passes a live record.
    unsafe {
        let record = &*(*info).ExceptionRecord;
        if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || record.NumberParameters < 2
            || record.ExceptionInformation[1] >= 0x10000
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if !COMPILING.try_with(|c| c.get()).unwrap_or(false) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let slot = WORKER_SLOT.try_with(|s| s.get()).unwrap_or(usize::MAX);
        if slot >= MAX_SLOTS {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let _ = COMPILING.try_with(|c| c.set(false));
        FAULT_ADDR[slot].store(record.ExceptionInformation[1] as u64, Ordering::Relaxed);
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the system passes a live context.
        FAULT_RIP[slot].store((*(*info).ContextRecord).Rip, Ordering::Relaxed);
        CRASHED[slot].store(true, Ordering::Release);
        let event = CRASH_EVENT.load(Ordering::Acquire);
        if event != 0 {
            // SAFETY: the event lives as long as the process.
            SetEvent(event as windows_sys::Win32::Foundation::HANDLE);
        }
        loop {
            // SAFETY: a plain sleep.
            Sleep(u32::MAX - 1);
        }
    }
}

/// How long pipelines may be in the making with none created by the driver
/// since its compiler crashed before the run is ended ([`watch`]). The
/// longest compiles seen took 14 s.
const STUCK_AFTER_CRASH: Duration = Duration::from_secs(120);

/// The thread that deals with the workers the compiler crashed under.
///
/// A crashed worker sleeps inside the driver, holding whatever the driver
/// held there: if that is a lock of its own, every later creation waits on
/// it for good and the title stands frozen. So after a crash, pipelines
/// in the making with none created or loaded by the driver for
/// [`STUCK_AFTER_CRASH`] end the run as a host failure: the pipeline is on
/// `warm-bad.txt` already, and the next run passes over it.
fn watch() {
    use windows_sys::Win32::System::Threading::{INFINITE, WaitForSingleObject};
    let created = || super::blobs::MADE.load(Ordering::Relaxed) + super::blobs::LOADED.load(Ordering::Relaxed);
    // Since the last crash: when, and the driver's creations then.
    let mut since: Option<(Instant, u64)> = None;
    loop {
        let event = CRASH_EVENT.load(Ordering::Acquire);
        let wait = if since.is_some() { 5_000 } else { INFINITE };
        // SAFETY: the event lives as long as the process.
        unsafe { WaitForSingleObject(event as windows_sys::Win32::Foundation::HANDLE, wait) };
        for slot in 0..MAX_SLOTS {
            if CRASHED[slot].swap(false, Ordering::AcqRel) {
                lost(slot);
                since = Some((Instant::now(), created()));
            }
        }
        if let Some((at, then)) = since {
            if created() != then || making_now() == 0 {
                since = None;
            } else if at.elapsed() >= STUCK_AFTER_CRASH {
                crate::host::fail(format_args!(
                    "pipelines: none created in {} s since the driver's compiler crashed, with {} in the making: \
                     the driver is stuck where the crash left it. The pipeline it crashed on is in warm-bad.txt, \
                     and the next run passes over it (larp #208; LARP_COMPILER_GUARD=0: not caught)",
                    STUCK_AFTER_CRASH.as_secs(),
                    making_now()
                ));
            }
        }
    }
}

/// The worker at `slot` is gone with the pipeline it was making.
fn lost(slot: usize) {
    let job = {
        let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
        jobs.get_mut(slot).and_then(Option::take)
    };
    let Some(p) = job else {
        return;
    };
    GUARD_CAUGHT.fetch_add(1, Ordering::Relaxed);
    tracing::error!(
        key = p.key,
        shaders = ?p.shaders,
        rip = format_args!("{:#x}", FAULT_RIP[slot].load(Ordering::Relaxed)),
        address = format_args!("{:#x}", FAULT_ADDR[slot].load(Ordering::Relaxed)),
        "the driver's compiler crashed making a pipeline: it is left out, the worker is replaced (larp #208; LARP_COMPILER_GUARD=0: not caught)"
    );
    let known = bad_keys(|keys| !keys.insert(p.key.clone()));
    if !known
        && let Some(dir) = super::blobs::dir()
    {
        let path = dir.join(WARM_BAD_FILE);
        let reason = format!("ended the compiler in a run: {:?}", p.shaders);
        if let Err(e) = append_line(&path, &format_bad_entry(&p.key, &warm_fingerprint(), &reason)) {
            tracing::warn!(error = %e, path = %path.display(), "pipelines: the crash could not be noted for later runs");
        }
    }
    let _ = p.made.set(None);
    std::sync::atomic::fence(Ordering::SeqCst);
    {
        let (lock, done) = &p.done;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
    // The crashed worker never comes back from its compile: drop its busy
    // and worker counts before replacing it, and count its queue slot done.
    BUSY.fetch_sub(1, Ordering::Relaxed);
    WORKERS.fetch_sub(1, Ordering::Relaxed);
    finished(&p);
    let role = SLOT_ROLE.get(slot).map_or(usize::MAX, |r| r.load(Ordering::Relaxed));
    if role != usize::MAX {
        // What the worker popped last is not being made any more.
        QUEUE.lock().unwrap_or_else(|e| e.into_inner()).done(role);
    }
    if role == usize::MAX || !spawn_worker_slot(role, STEADY.load(Ordering::Relaxed)) {
        tracing::warn!("no worker to take the place of the one the compiler crashed under");
    }
}

/// `LARP_PRELOAD=1` (off unless set): the run only makes the pipelines the
/// list of earlier runs names, then leaves before any input, once the
/// list and the blobs are on disk; the next start finds them all and its
/// hold at the menu is short. `LARP_PRELOAD_FLUSH_S` (default 120): how long
/// it waits at most for the blob writer before leaving.
fn preload_done(made: u64) {
    super::blobs::save_created();
    // The blobs are written by their own thread: until it has none left.
    let limit = Duration::from_secs(flush_limit_s(std::env::var("LARP_PRELOAD_FLUSH_S").ok().as_deref()));
    let began = Instant::now();
    while !flushed(super::blobs::queued_writes(), began.elapsed(), limit) {
        std::thread::sleep(Duration::from_millis(100));
    }
    let not_written = super::blobs::queued_writes();
    tracing::info!(made, blobs_not_written = not_written, "pipelines: preload done, leaving");
    std::process::exit(0);
}

const PRELOAD_FLUSH_S: u64 = 120;

/// Whether `LARP_PRELOAD`'s value asks for a preload run, which leaves
/// before any input: only `1` (or `on`, `true`, `yes`), case and
/// surrounding whitespace ignored. Anything else, empty and `0 ` (cmd
/// keeps the space in `set LARP_PRELOAD=0 && ...`) among them, is a
/// normal run.
fn preload_asked(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// `LARP_PRELOAD_FLUSH_S`'s value in seconds, [`PRELOAD_FLUSH_S`] when unset or not a number.
fn flush_limit_s(value: Option<&str>) -> u64 {
    value.and_then(|s| s.trim().parse().ok()).unwrap_or(PRELOAD_FLUSH_S)
}

/// Whether a preload run leaves: the blob writer has none queued (and had
/// a moment to be handed the last), or `limit` has passed. With a fixed
/// wait of 10 s a run of 12 workers left 5,722 of 74,632 blobs unwritten.
fn flushed(queued: u64, waited: Duration, limit: Duration) -> bool {
    waited >= limit || (queued == 0 && waited >= Duration::from_secs(1).min(limit))
}

// ---------------------------------------------------------------------------
// LARP_CPU_HELP class 1 (`crate::cpuhelp`): pipelines made ahead of their
// first draw, on the helper thread, in the first-use order of earlier runs.
// ---------------------------------------------------------------------------

/// The first-use order of earlier runs (`drawn-pipelines.txt`: each key
/// appended at its first ask): each key and its place.
struct Order {
    keys: Vec<String>,
    at: HashMap<String, u32>,
}

fn first_use_order() -> &'static Order {
    static ORDER: OnceLock<Order> = OnceLock::new();
    ORDER.get_or_init(|| {
        let own = super::created::drawn_in_order();
        let of_this_pc = own.len();
        // FIRSTDRAW-1: then the shipped list's, which a new install has alone; no more of it than
        // is kept resident on this PC (FIRSTDRAW-2, REVIEW-111 B).
        let keys = shipped::after(own, shipped::used(total_ram_gib()));
        let at = keys.iter().enumerate().map(|(i, k)| (k.clone(), i as u32)).collect();
        tracing::info!(
            keys = keys.len(),
            of_this_pc,
            "cpu-help pipelines: the first-use order of earlier runs is read (drawn-pipelines.txt); a first ask in \
             play has its successors in it made ahead"
        );
        Order { keys, at }
    })
}

/// What the helper makes ahead.
enum AheadItem {
    Key(String),
    /// The positive control (`LARP_CPU_HELP_PLANT=1`).
    Plant,
}

/// Keys a draw first asked for in play ([`ready`]), for the helper to look past.
static FIRST_USES: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());
/// The helper's candidates, by first-use place, then arrival.
static AHEAD: Mutex<BTreeMap<(u32, u64), AheadItem>> = Mutex::new(BTreeMap::new());
/// Keys ever put in [`AHEAD`]: each is looked at once a run.
static AHEAD_SEEN: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
static AHEAD_SEQ: AtomicU64 = AtomicU64::new(0);
static AHEAD_MADE: AtomicU64 = AtomicU64::new(0);
const AHEAD_CAP: usize = 4096;
const FIRST_USES_CAP: usize = 1024;

/// A draw asked for `key` the first time ([`ready`]; only with the helper's
/// pipeline class on).
fn note_first_use(key: &str) {
    let mut q = FIRST_USES.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() < FIRST_USES_CAP {
        q.push_back(key.to_owned());
    }
}

/// The positive control: one planted item through the queue.
pub(crate) fn ahead_plant() {
    let seq = AHEAD_SEQ.fetch_add(1, Ordering::Relaxed);
    AHEAD.lock().unwrap_or_else(|e| e.into_inner()).insert((0, seq), AheadItem::Plant);
}

/// The successors of the first uses noted since the last call, in the
/// first-use order (`window` after each), each key once a run.
fn expand_first_uses(order: &Order, firsts: &[String], window: usize, seen: &mut std::collections::HashSet<String>) -> Vec<(u32, String)> {
    let mut out = Vec::new();
    for k in firsts {
        let Some(&at) = order.at.get(k) else { continue };
        for (i, next) in order.keys.iter().enumerate().skip(at as usize + 1).take(window) {
            if seen.insert(next.clone()) {
                out.push((i as u32, next.clone()));
            }
        }
    }
    out
}

/// How the helper's look at one candidate ended (the admission slots of
/// `crate::cpuhelp`'s pipeline class).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ahead {
    Made = 1,
    MadeAlready = 2,
    Taken = 3,
    Compute = 4,
    MemoryLow = 5,
    NotInPlay = 7,
    NotMade = 8,
    NotCreated = 9,
}

/// The decision before the helper takes a pipeline, pure so it is testable:
/// `None` = take it.
fn ahead_refusal(holding: bool, created: bool, made: bool, compute: bool, memory_low: bool, state: u8) -> Option<Ahead> {
    if holding {
        Some(Ahead::NotInPlay)
    } else if !created {
        Some(Ahead::NotCreated)
    } else if made {
        Some(Ahead::MadeAlready)
    } else if compute {
        Some(Ahead::Compute)
    } else if memory_low {
        Some(Ahead::MemoryLow)
    } else if state == MAKING {
        Some(Ahead::Taken)
    } else {
        None
    }
}

/// One step of the helper's pipeline class: takes the new first uses' successors
/// in, then makes the first candidate ahead if it is created and not made.
/// Whether it looked at one.
pub(crate) fn ahead_step() -> bool {
    use crate::cpuhelp::{PIPELINES, candidate, outcome};
    let firsts: Vec<String> = FIRST_USES.lock().unwrap_or_else(|e| e.into_inner()).drain(..).collect();
    if !firsts.is_empty() {
        let order = first_use_order();
        let window = crate::cpuhelp::switches().ahead;
        let new = {
            let mut seen = AHEAD_SEEN.lock().unwrap_or_else(|e| e.into_inner());
            expand_first_uses(order, &firsts, window, seen.get_or_insert_with(Default::default))
        };
        let mut ahead = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
        for (at, key) in new {
            if ahead.len() >= AHEAD_CAP {
                candidate(PIPELINES, 1);
                outcome(PIPELINES, 10, 1);
                continue;
            }
            let seq = AHEAD_SEQ.fetch_add(1, Ordering::Relaxed);
            ahead.insert((at, seq), AheadItem::Key(key));
        }
    }
    let Some((_, item)) = AHEAD.lock().unwrap_or_else(|e| e.into_inner()).pop_first() else { return false };
    candidate(PIPELINES, 1);
    let key = match item {
        AheadItem::Plant => {
            tracing::info!("cpu-help plant: a planted pipeline item went through the helper's pipeline queue");
            outcome(PIPELINES, Ahead::Made as usize, 1);
            return true;
        }
        AheadItem::Key(key) => key,
    };
    let p = SHARED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&key).cloned());
    let memory_low = DRAWN_COMMIT_LOW.load(Ordering::Relaxed) || crate::cpuhelp::ram_low();
    // Taken under the queue's lock, as a worker or a draw's thread takes one:
    // one not queued (released after its blob was written) or queued and not
    // taken by a worker yet.
    // (`LARP_PIPELINE_STREAM`: read before the queue's lock; a release takes the held slot's
    // lock first and the queue's inside it, never the other way round.)
    let held = p.as_ref().is_some_and(|p| p.is_held());
    let taken = {
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let refusal = ahead_refusal(
            holding_input(),
            p.is_some(),
            held || p.as_ref().is_some_and(|p| p.made.get().is_some()),
            p.as_ref().is_some_and(|p| p.computes()),
            memory_low,
            p.as_ref().map_or(NOT_QUEUED, |p| p.queue_state.load(Ordering::Relaxed)),
        );
        match (refusal, &p) {
            (None, Some(p)) => {
                let was = p.queue_state.load(Ordering::Relaxed);
                p.ahead.store(true, Ordering::Relaxed);
                p.queue_state.store(MAKING, Ordering::Relaxed);
                Ok(was)
            }
            (Some(r), _) => Err(r),
            (None, None) => Err(Ahead::NotCreated),
        }
    };
    let (was, p) = match (taken, p) {
        (Ok(was), Some(p)) => (was, p),
        (Err(r), _) => {
            outcome(PIPELINES, r as usize, 1);
            return true;
        }
        (Ok(_), None) => {
            outcome(PIPELINES, Ahead::NotCreated as usize, 1);
            return true;
        }
    };
    super::blobs::in_play(|| p.make());
    p.record_watch_stats();
    // One taken from the queue was counted waiting when it was queued.
    if was != NOT_QUEUED {
        finished(&p);
    }
    // (`LARP_PIPELINE_STREAM`: one made ahead and kept is in its held slot.)
    let made = p.made.get().is_some_and(Option::is_some) || p.is_held();
    if made {
        AHEAD_MADE.fetch_add(1, Ordering::Relaxed);
    }
    let slot = if made { Ahead::Made } else { Ahead::NotMade };
    outcome(PIPELINES, slot as usize, 1);
    true
}

/// The window's budget ran out: the candidates still queued are counted as
/// refused for it (they stay queued for the next window).
pub(crate) fn ahead_budget_left() {
    let left = AHEAD.lock().unwrap_or_else(|e| e.into_inner()).len() as u64;
    crate::cpuhelp::still_queued(crate::cpuhelp::PIPELINES, 6, left);
}

#[cfg(test)]
mod cpu_help_tests {
    use super::*;

    fn order(keys: &[&str]) -> Order {
        let keys: Vec<String> = keys.iter().map(|k| (*k).to_owned()).collect();
        let at = keys.iter().enumerate().map(|(i, k)| (k.clone(), i as u32)).collect();
        Order { keys, at }
    }

    #[test]
    fn a_first_use_brings_its_successors_in_first_use_order_each_once() {
        let o = order(&["a", "b", "c", "d", "e"]);
        let mut seen = Default::default();
        let got = expand_first_uses(&o, &["b".into()], 2, &mut seen);
        assert_eq!(got, vec![(2, "c".to_owned()), (3, "d".to_owned())]);
        // The same area again: nothing new.
        assert!(expand_first_uses(&o, &["b".into()], 2, &mut seen).is_empty());
        // A key no earlier run drew predicts nothing.
        assert!(expand_first_uses(&o, &["zz".into()], 2, &mut seen).is_empty());
        // Must fail: predecessors are never predicted.
        let got = expand_first_uses(&o, &["d".into()], 4, &mut Default::default());
        assert!(!got.iter().any(|(_, k)| k == "a" || k == "c"), "{got:?}");
    }

    #[test]
    fn the_helper_takes_only_a_created_unmade_graphics_pipeline_in_play_that_no_one_makes() {
        assert_eq!(ahead_refusal(false, true, false, false, false, NOT_QUEUED), None);
        assert_eq!(ahead_refusal(false, true, false, false, false, QUEUED), None);
        assert_eq!(ahead_refusal(false, true, false, false, false, REQUESTED), None);
        assert_eq!(ahead_refusal(true, true, false, false, false, NOT_QUEUED), Some(Ahead::NotInPlay));
        assert_eq!(ahead_refusal(false, false, false, false, false, NOT_QUEUED), Some(Ahead::NotCreated));
        assert_eq!(ahead_refusal(false, true, true, false, false, NOT_QUEUED), Some(Ahead::MadeAlready));
        assert_eq!(ahead_refusal(false, true, false, true, false, NOT_QUEUED), Some(Ahead::Compute));
        assert_eq!(ahead_refusal(false, true, false, false, true, NOT_QUEUED), Some(Ahead::MemoryLow));
        // Must fail: one a worker or a draw's thread is making is never taken twice.
        assert_eq!(ahead_refusal(false, true, false, false, false, MAKING), Some(Ahead::Taken));
    }

    #[test]
    fn a_pipeline_marked_ahead_is_kept_only_under_the_commit_guard() {
        assert!(kept_under_commit_guard(true, false));
        assert!(!kept_under_commit_guard(true, true));
        assert!(!kept_under_commit_guard(false, false));
    }
}

#[cfg(test)]
mod ram_cut_tests {
    use super::*;

    /// LARP-RAM-CUT-1: the cap is off unless a positive number is given
    /// (the old path), and "keep every graphics pipeline" stops at it.
    /// MUST-FAIL half: past the cap a pipeline is not kept by keep-all (a cap
    /// that kept counting on would keep it and fail here); compute and the
    /// guarded ones are untouched by it.
    #[test]
    fn the_keep_cap_stops_keep_all_at_its_count_and_is_off_by_default() {
        assert_eq!(keep_cap_of(None), 0);
        assert_eq!(keep_cap_of(Some("")), 0);
        assert_eq!(keep_cap_of(Some("x")), 0);
        assert_eq!(keep_cap_of(Some(" 8000 ")), 8000);
        // Off: keep-all as asked, at any count.
        assert!(keep_all_under_cap(true, 1_000_000, 0));
        assert!(!keep_all_under_cap(false, 0, 0));
        // On: below the cap kept, at and past it not.
        assert!(keep_all_under_cap(true, 7999, 8000));
        assert!(!keep_all_under_cap(true, 8000, 8000));
        assert!(!keep_all_under_cap(true, 97_419, 8000));
        // Past the cap a graphics pipeline is no longer always kept; a
        // compute one still is.
        assert!(!always_keep(false, keep_all_under_cap(true, 8000, 8000), false));
        assert!(always_keep(true, keep_all_under_cap(true, 8000, 8000), false));
        // The guarded ones (drawn, quad, world, ahead) keep their own rule.
        assert!(kept_under_commit_guard(true, false));
    }

    /// LARP_RAM_KEEP_CAP_QUAD: off (`0`) never refuses a quad variant;
    /// on, refused only past a set cap and when no earlier run drew it.
    /// MUST-FAIL half: a drawn-before variant is never refused.
    #[test]
    fn the_quad_cap_is_off_by_default_and_spares_drawn_variants() {
        assert!(!quad_under_cap(false, false, 100_000, 8000));
        assert!(!quad_under_cap(true, false, 100_000, 0));
        assert!(!quad_under_cap(true, false, 7999, 8000));
        assert!(quad_under_cap(true, false, 8000, 8000));
        assert!(!quad_under_cap(true, true, 100_000, 8000));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// STALL-WATCH-1 plant 1: a 1.5 s pipeline create (planted in make_here)
    /// drives wait_for, and the over-50 ms hard-wait line MUST be said with
    /// its milliseconds. A watch silent under its plant is a failed test.
    #[test]
    fn stall_watch_plant_pipeline_create_is_caught() {
        let _turn = HARD_WAITS.lock().unwrap_or_else(|e| e.into_inner());
        use std::sync::{Arc, Mutex};
        struct Lines(Arc<Mutex<Vec<String>>>);
        impl tracing::Subscriber for Lines {
            fn enabled(&self, m: &tracing::Metadata<'_>) -> bool {
                *m.level() <= tracing::Level::WARN
            }
            fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
            fn event(&self, e: &tracing::Event<'_>) {
                struct T(String);
                impl tracing::field::Visit for T {
                    fn record_debug(&mut self, f: &tracing::field::Field, v: &dyn std::fmt::Debug) {
                        if f.name() == "message" {
                            self.0 = format!("{v:?}");
                        } else {
                            self.0.push_str(&format!(" {}={:?}", f.name(), v));
                        }
                    }
                }
                let mut t = T(String::new());
                e.record(&mut t);
                self.0.lock().unwrap().push(t.0);
            }
            fn enter(&self, _: &tracing::span::Id) {}
            fn exit(&self, _: &tracing::span::Id) {}
        }
        let lines = Arc::new(Mutex::new(Vec::new()));
        crate::stallwatch::force_on_for_test(true);
        crate::stallwatch::set_plant_pipeline_ms(1500);
        let p = Arc::new(Pending::new_described(Vec::new(), None, ""));
        p.queue_state.store(QUEUED, Ordering::Relaxed);
        let sub = Lines(lines.clone());
        let began = std::time::Instant::now();
        tracing::subscriber::with_default(sub, || wait_for(&p, 1));
        let elapsed = began.elapsed();
        crate::stallwatch::set_plant_pipeline_ms(0);
        crate::stallwatch::force_on_for_test(false);
        let got = lines.lock().unwrap().clone();
        assert!(elapsed >= Duration::from_millis(1400), "the plant stalled the create: {elapsed:?}");
        let hit = got
            .iter()
            .find(|l| l.contains("hard pipeline wait over 50 ms"))
            .unwrap_or_else(|| panic!("no wait line under the plant; got {got:?}"));
        assert!(hit.contains("ms=1500") || hit.contains("ms=1501") || hit.contains("ms=1499"), "{hit}");
    }

    #[test]
    fn a_paused_guard_is_sampled_with_every_retention_setting_off() {
        assert!(commit_sample_wanted(false, false, true));
        assert!(!commit_sample_wanted(false, false, false));
        assert!(commit_sample_wanted(true, false, false));
        assert!(commit_sample_wanted(false, true, false));
    }

    #[test]
    fn the_page_file_query_runs_once_per_interval_however_often_it_is_asked() {
        let cell = Mutex::new(None);
        let reads = std::cell::Cell::new(0u32);
        let read = || {
            reads.set(reads.get() + 1);
            u64::from(reads.get()) << 30
        };
        let start = Instant::now();
        let every = Duration::from_secs(30);
        // 1,000 stride checks inside one interval: one query.
        for k in 0..1000u64 {
            assert_eq!(
                cached(&cell, start + Duration::from_millis(k * 20), every, read),
                1 << 30
            );
        }
        assert_eq!(reads.get(), 1);
        // Due again at the interval: read once more, then kept.
        assert_eq!(cached(&cell, start + every, every, read), 2 << 30);
        assert_eq!(
            cached(&cell, start + every + Duration::from_secs(1), every, read),
            2 << 30
        );
        assert_eq!(reads.get(), 2);
    }

    #[test]
    fn the_world_load_marks_at_most_its_cap_and_none_when_commit_is_low() {
        assert!(world_load_may_mark(0, false));
        assert!(world_load_may_mark(WORLD_LOAD_MAX - 1, false));
        assert!(!world_load_may_mark(WORLD_LOAD_MAX, false));
        assert!(!world_load_may_mark(0, true));
    }

    #[test]
    fn a_warmed_pipeline_is_queued_again_only_for_the_world_load() {
        assert!(!queue_skips_warmed(false, false));
        assert!(!queue_skips_warmed(false, true));
        assert!(queue_skips_warmed(true, false));
        assert!(!queue_skips_warmed(true, true));
    }

    #[test]
    fn world_load_window_needs_the_detour_and_closes() {
        let ended = 10_000;
        // Open: detour placed, hold over, phases not built, within the window.
        assert!(in_world_load(true, false, false, ended, ended + 5_000));
        // No detour (no hook for this build, or not placed): never opens.
        assert!(!in_world_load(false, false, false, ended, ended + 5_000));
        // Still at the menu's hold, or the hold never ended.
        assert!(!in_world_load(true, true, false, ended, ended + 5_000));
        assert!(!in_world_load(true, false, false, 0, 5_000));
        // The render phases are built: closed.
        assert!(!in_world_load(true, false, true, ended, ended + 5_000));
        // Past the time limit: closed.
        assert!(in_world_load(true, false, false, ended, ended + WORLD_LOAD_WINDOW_MS - 1));
        assert!(!in_world_load(true, false, false, ended, ended + WORLD_LOAD_WINDOW_MS));
    }

    #[test]
    fn keep_world_load_is_on_unset_and_off_unless_one_when_set() {
        assert!(parse_keep_world_load(None), "unset: the default since 21 Dec");
        assert!(parse_keep_world_load(Some("1")));
        assert!(parse_keep_world_load(Some(" 1 ")));
        assert!(!parse_keep_world_load(Some("")));
        assert!(!parse_keep_world_load(Some("junk")));
        assert!(!parse_keep_world_load(Some("0")));
        assert!(!parse_keep_world_load(Some(" 0 ")));
    }

    #[test]
    fn commit_headroom_saturates_at_zero() {
        let commit = SystemCommit {
            used: 60 << 30,
            limit: 64 << 30,
            ceiling: 64 << 30,
        };
        assert_eq!(commit.headroom(), 4 << 30);
        let over_limit = SystemCommit { used: 65 << 30, ..commit };
        assert_eq!(over_limit.headroom(), 0);
    }

    #[test]
    fn headroom_counts_what_the_page_file_can_still_grow() {
        const GIB: u64 = 1 << 30;
        // #2446: 32 GB RAM, page file 8 GB now of 24 GB at most, 37.4 of 40.1 GB committed.
        let pf = PageFile {
            size: 8 * GIB,
            most: 24 * GIB,
            volume_free: 500 * GIB,
        };
        let growable = growth_of(&[(pf, 'C')]);
        assert_eq!(growable, 16 * GIB);
        let commit = SystemCommit {
            used: 37_387 << 20,
            limit: 40_084 << 20,
            ceiling: (40_084 << 20) + growable,
        };
        assert!(commit.headroom() > 18 * GIB);
        assert!(!drawn_commit_headroom_low(commit.headroom()));
        assert_eq!(commit.growable(), 16 * GIB);

        // A fixed page file (maximum = size) adds nothing; a full volume caps the growth.
        assert_eq!(
            growth_of(&[(
                PageFile {
                    most: 8 * GIB,
                    ..pf
                },
                'C'
            )]),
            0
        );
        assert_eq!(
            growth_of(&[(
                PageFile {
                    volume_free: 3 * GIB,
                    ..pf
                },
                'C'
            )]),
            3 * GIB
        );
        // Two files on one volume share its free space; another volume adds its own.
        let d = PageFile {
            size: GIB,
            most: 5 * GIB,
            volume_free: 2 * GIB,
        };
        assert_eq!(
            growth_of(&[
                (
                    PageFile {
                        volume_free: 10 * GIB,
                        ..pf
                    },
                    'C'
                ),
                (d, 'C')
            ]),
            10 * GIB
        );
        assert_eq!(growth_of(&[(pf, 'C'), (d, 'D')]), 18 * GIB);
        // Nothing read: nothing added.
        assert_eq!(growth_of(&[]), 0);
    }

    #[test]
    fn page_file_names_give_their_drive() {
        assert_eq!(page_file_volume("\\??\\C:\\pagefile.sys"), Some('C'));
        assert_eq!(page_file_volume("d:\\pagefile.sys"), Some('D'));
        assert_eq!(
            page_file_volume("\\Device\\HarddiskVolume3\\pagefile.sys"),
            None
        );
        assert_eq!(page_file_volume(""), None);
    }

    #[test]
    fn a_page_file_grown_after_the_reading_is_not_counted_twice() {
        const GIB: u64 = 1 << 30;
        // Read: limit 40 GiB, the page file can grow 16 GiB more.
        let ceiling = 40 * GIB + 16 * GIB;
        // Windows then grows the file by 4 GiB: a fresh limit of 44 GiB,
        // 50 GiB in use. The kept ceiling still holds: 6 GiB left, not 10.
        let grown = SystemCommit {
            used: 50 * GIB,
            limit: 44 * GIB,
            ceiling,
        };
        assert_eq!(grown.headroom(), 6 * GIB);
        assert_eq!(grown.growable(), 12 * GIB);
        // A limit past the kept ceiling (a page file made larger since)
        // counts as it is.
        let raised = SystemCommit {
            used: 50 * GIB,
            limit: 60 * GIB,
            ceiling,
        };
        assert_eq!(raised.headroom(), 10 * GIB);
        assert_eq!(raised.growable(), 0);
    }

    #[test]
    fn the_page_file_list_is_walked_only_over_whole_entries() {
        // Entries of 48 bytes; `next` gives each entry's offset to the next.
        let chain = |nexts: &'static [(usize, u32)]| {
            move |at: usize| nexts.iter().find(|n| n.0 == at).map_or(0, |n| n.1)
        };
        // Nothing written.
        assert_eq!(entry_offsets(0, 48, chain(&[])), Vec::<usize>::new());
        // Less than one entry.
        assert_eq!(entry_offsets(40, 48, chain(&[])), Vec::<usize>::new());
        // One entry, the last.
        assert_eq!(entry_offsets(48, 48, chain(&[(0, 0)])), vec![0]);
        // Three chained.
        assert_eq!(entry_offsets(160, 48, chain(&[(0, 56), (56, 56), (112, 0)])), vec![0, 56, 112]);
        // The second entry is cut off by the end of what was written.
        assert_eq!(entry_offsets(80, 48, chain(&[(0, 56)])), vec![0]);
        // An offset that does not move past its entry (a loop, an overlap).
        assert_eq!(entry_offsets(200, 48, chain(&[(0, 8)])), vec![0]);
        // An offset far past the end.
        assert_eq!(entry_offsets(100, 48, chain(&[(0, u32::MAX)])), vec![0]);
    }

    #[test]
    fn the_page_file_query_reads_on_this_machine() {
        // Whatever the setup, the query answers without fault; a system with
        // a page file below its maximum reports some growth.
        let _ = page_file_growth();
    }

    #[test]
    fn only_disk_warmed_unasked_pipelines_become_eligible_for_recreation() {
        let base = Arc::new(Pending::new(Vec::new(), None));
        let quad = Pending::quad_of(&base);
        for pipeline in [&*base, &quad] {
            pipeline.queue_state.store(MAKING, Ordering::Relaxed);
            assert!(!pipeline.release_if_unasked(true));
            assert!(!pipeline.warmed.load(Ordering::Relaxed));
            assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), MAKING);

            pipeline.asked.store(0, Ordering::Relaxed);
            assert!(!pipeline.release_if_unasked(false));
            assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), MAKING);

            pipeline.asked.store(u64::MAX, Ordering::Relaxed);
            assert!(pipeline.release_if_unasked(false));
            assert!(pipeline.warmed.load(Ordering::Relaxed));
            assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        }
    }

    #[test]
    fn preload_runs_only_when_asked_for() {
        assert!(!preload_asked(None));
        // `set LARP_PRELOAD=0 && larp ...` in cmd keeps the space before `&&`.
        for off in ["0", "0 ", " 0", "", " ", "off", "OFF", "false", "no"] {
            assert!(!preload_asked(Some(off)), "{off:?}");
        }
        for on in ["1", " 1 ", "on", "True", "yes"] {
            assert!(preload_asked(Some(on)), "{on:?}");
        }
    }

    #[test]
    fn flush_limit_reads_a_padded_number() {
        assert_eq!(flush_limit_s(None), PRELOAD_FLUSH_S);
        assert_eq!(flush_limit_s(Some("30")), 30);
        assert_eq!(flush_limit_s(Some("30 ")), 30);
        assert_eq!(flush_limit_s(Some("soon")), PRELOAD_FLUSH_S);
    }

    #[test]
    fn parse_wait_budget_handles_opt_in_values() {
        assert_eq!(parse_wait_budget(None), None);
        assert_eq!(parse_wait_budget(Some("")), None);
        assert_eq!(parse_wait_budget(Some("0")), None);
        assert_eq!(parse_wait_budget(Some(" 0 ")), None);
        assert_eq!(parse_wait_budget(Some("-5")), None);
        assert_eq!(parse_wait_budget(Some("invalid")), None);
        assert_eq!(parse_wait_budget(Some("8")), Some(Duration::from_millis(8)));
        assert_eq!(parse_wait_budget(Some(" 12 ")), Some(Duration::from_millis(12)));
    }

    #[test]
    fn parse_quad_prewarm_is_on_only_for_one() {
        assert_eq!(parse_quad_prewarm(None), QuadPrewarm::Off);
        assert_eq!(parse_quad_prewarm(Some("")), QuadPrewarm::Off);
        assert_eq!(parse_quad_prewarm(Some("0")), QuadPrewarm::Off);
        assert_eq!(parse_quad_prewarm(Some("true")), QuadPrewarm::Off);
        assert_eq!(parse_quad_prewarm(Some("11")), QuadPrewarm::Off);
        assert_eq!(parse_quad_prewarm(Some("1")), QuadPrewarm::All);
        assert_eq!(parse_quad_prewarm(Some(" 1 ")), QuadPrewarm::All);
        // PIPELINE-SPEED-1: `drawn`, and no near word.
        assert_eq!(parse_quad_prewarm(Some("drawn")), QuadPrewarm::Drawn);
        assert_eq!(parse_quad_prewarm(Some(" drawn ")), QuadPrewarm::Drawn);
        assert_eq!(parse_quad_prewarm(Some("Drawn")), QuadPrewarm::Off);
        assert_eq!(parse_quad_prewarm(Some("draw")), QuadPrewarm::Off);
    }

    /// PIPELINE-SPEED-1, `LARP_REKEEP_DRAWN`: the hold is prolonged only with the switch on,
    /// memory not reading low now, something to queue again, and rounds left. Must fail:
    /// each of the four conditions alone stops it.
    #[test]
    fn rekeep_goes_on_only_when_it_can_help() {
        assert!(rekeep_again(true, false, 3, 0));
        assert!(rekeep_again(true, false, 1, REKEEP_ROUNDS - 1));
        assert!(!rekeep_again(false, false, 3, 0), "the switch off");
        assert!(!rekeep_again(true, true, 3, 0), "memory still reads low: they would be let go again");
        assert!(!rekeep_again(true, false, 0, 0), "nothing was let go");
        assert!(!rekeep_again(true, false, 3, REKEEP_ROUNDS), "the rounds are used up");
    }

    fn in_registry(name: &str) -> Arc<Pending> {
        shared(Arc::try_unwrap(pending("pixel", name)).ok().expect("one owner"))
    }

    /// PIPELINE-SPEED-1 (`LARP_PIPELINE_STREAM`): a pipeline kept before any draw asked is
    /// held, not made; its first ask moves it to `made`, and from then on it is never let go.
    #[test]
    fn a_held_pipeline_becomes_the_made_one_at_its_first_ask() {
        let p = in_registry("stream: held then asked");
        assert!(p.hold(Some(HostPipeline::fake("a")), false).is_none(), "nothing asked: held");
        assert!(p.made.get().is_none() && p.held.lock().unwrap().is_some());
        // The ask marks `asked` first, then takes the slot.
        p.asked.store(7, Ordering::SeqCst);
        assert!(p.take_held());
        assert!(matches!(p.made.get(), Some(Some(_))));
        assert!(p.held.lock().unwrap().is_none());
        assert!(!p.let_go_now(), "a made pipeline was let go");
        assert!(!p.take_held(), "moved twice");
    }

    /// Let go: the slot is empty, the pipeline stands as one made for its blob and released
    /// (not queued, warmed), marked gone; made again it is held again and the marks are
    /// cleared. Must fail: nothing is let go twice.
    #[test]
    fn a_held_pipeline_no_draw_asked_for_is_let_go_and_can_come_back() {
        let p = in_registry("stream: held then let go");
        p.queue_state.store(MAKING, Ordering::Relaxed);
        KEPT_FOR_DRAWS.fetch_add(1, Ordering::Relaxed);
        EFFECT_KEPT.fetch_add(1, Ordering::Relaxed);
        assert!(p.hold(Some(HostPipeline::fake("a")), true).is_none());
        assert_eq!(p.stream_bits.load(Ordering::Relaxed), STREAM_EFFECT);
        assert!(p.let_go_now());
        assert!(p.held.lock().unwrap().is_none() && p.made.get().is_none());
        assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert!(p.warmed.load(Ordering::Relaxed));
        assert_eq!(p.stream_bits.load(Ordering::Relaxed), STREAM_GONE);
        assert!(!p.let_go_now(), "let go twice");
        // A worker makes it again before any draw: held again.
        p.stream_bits.fetch_or(STREAM_WANTED, Ordering::Relaxed);
        assert!(p.hold(Some(HostPipeline::fake("b")), false).is_none());
        assert_eq!(p.stream_bits.load(Ordering::Relaxed), 0);
        assert!(p.held.lock().unwrap().is_some());
    }

    /// The race's two orders. An ask that came before the worker's keep: the pipeline goes to
    /// `made`, not to the held slot. An ask that came after it was held and before a release
    /// looked: the release finds `asked` set and lets nothing go, and the ask finds it.
    #[test]
    fn an_asked_pipeline_is_never_held_or_let_go() {
        let first = in_registry("stream: asked before it was made");
        first.asked.store(3, Ordering::SeqCst);
        assert!(matches!(first.hold(Some(HostPipeline::fake("a")), false), Some(Some(_))), "held although asked");
        assert!(first.held.lock().unwrap().is_none());

        let later = in_registry("stream: asked while held");
        assert!(later.hold(Some(HostPipeline::fake("b")), false).is_none());
        later.asked.store(4, Ordering::SeqCst);
        assert!(!later.let_go_now(), "let go under its first draw");
        assert!(later.take_held());
        // A pipeline that could not be made is the kept answer, never held.
        let none = in_registry("stream: not made");
        assert!(matches!(none.hold(None, false), Some(None)));
        // One the registry does not know is made only when asked: never held.
        let outside = pending("pixel", "stream: outside the registry");
        assert!(matches!(outside.hold(Some(HostPipeline::fake("c")), false), Some(Some(_))));
    }

    /// PIPELINE-SPEED-1: past the cap a pipeline let go for the helper's low mark is counted;
    /// must fail: not under the cap (counted there already), not without the low mark, not
    /// for a compute one, not with the helper or the keep switch off.
    #[test]
    fn the_not_kept_count_goes_on_past_the_cap() {
        assert!(past_cap_unkept(true, false, true, false, true));
        assert!(!past_cap_unkept(true, false, true, true, true), "under the cap: counted by the keep-all rule");
        assert!(!past_cap_unkept(true, false, true, false, false), "memory does not read low");
        assert!(!past_cap_unkept(true, true, true, false, true), "compute is always kept");
        assert!(!past_cap_unkept(false, false, true, false, true), "the helper is off");
        assert!(!past_cap_unkept(true, false, false, false, true), "the keep switch is off");
    }

    /// REVIEW-111 C: no bar over the world for pipelines queued ahead.
    #[test]
    fn the_panel_is_up_in_the_hold_and_for_a_batch_asked_for() {
        assert!(panel_shown(true, true, 1, 0) && panel_shown(true, false, 40, 40), "the hold");
        assert!(!panel_shown(false, true, 32, 32), "a burst queued ahead");
        assert!(!panel_shown(false, true, 41, 32), "and nine asked for beside it");
        assert!(panel_shown(false, true, 42, 32), "ten asked for");
        assert!(panel_shown(false, true, 10, 0), "as before");
        assert!(!panel_shown(false, true, 3, 5), "one more queued ahead since it was counted");
        assert!(!panel_shown(false, false, 500, 0), "LARP_WARM_FIRST: made behind the world");
    }

    /// What is queued ahead is counted as such, what is queued otherwise is not.
    #[test]
    fn only_those_queued_ahead_count_as_ahead() {
        super::super::isolated_pipeline_test(&[], || {
            let mut queue = Queue::new();
            assert!(enqueue(&mut queue, &pending("pixel", "a"), QUEUED));
            assert!(enqueue(&mut queue, &pending("pixel", "b"), REQUESTED));
            assert_eq!((AHEAD_QUEUED.load(Ordering::Relaxed), waiting()), (0, 2));
            let p = pending("pixel", "c");
            assert!(enqueue_front(&mut queue, &p) && !enqueue_front(&mut queue, &p));
            assert_eq!((AHEAD_QUEUED.load(Ordering::Relaxed), waiting()), (1, 3));
        });
    }

    /// `LARP_REKEEP_DRAWN` unset: on (FIRSTDRAW-1); with nothing let go for low memory the hold
    /// is not prolonged either way, and no key is kept.
    #[test]
    fn rekeep_does_not_prolong_the_hold_with_nothing_let_go() {
        assert!(lows_on_unless_off("LARP_REKEEP_DRAWN", None), "unset: on");
        assert!(!lows_on_unless_off("LARP_REKEEP_DRAWN", Some("0".as_ref())), "turned off");
        let mut rounds = 0;
        assert!(!rekeep_at_hold_end(&mut rounds));
        assert_eq!(rounds, 0);
        assert!(UNKEPT_KEYS.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
    }

    /// PIPELINE-SPEED-1: `LARP_QUAD_PREWARM=drawn` guesses the variant only of a pipeline a
    /// draw of an earlier run asked for; `1` of every one and off of none, as before, neither
    /// reading the list of drawn pipelines.
    #[test]
    fn quad_prewarm_drawn_guesses_only_for_drawn_pipelines() {
        let drawn: std::collections::HashSet<String> = ["a".to_owned()].into();
        assert!(quad_guessed(QuadPrewarm::Drawn, || drawn.contains("a")));
        assert!(!quad_guessed(QuadPrewarm::Drawn, || drawn.contains("b")), "a pipeline never drawn");
        assert!(quad_guessed(QuadPrewarm::All, || unreachable!("`1` reads no list")));
        assert!(!quad_guessed(QuadPrewarm::Off, || unreachable!("off reads no list")));
    }

    #[test]
    fn default_workers_are_capped_by_memory_and_never_exceed_the_processors_share() {
        // 12 threads: 9 by the processors, 8 with 32 GiB (reported as 31).
        assert_eq!(default_workers_for(12, Some(31)), 9);
        assert_eq!(default_workers_for(12, Some(32)), 9);
        assert_eq!(default_workers_for(24, Some(31)), 12);
        assert_eq!(default_workers_for(12, Some(15)), 4);
        assert_eq!(default_workers_for(12, Some(23)), 6);
        assert_eq!(default_workers_for(12, Some(63)), 9);
        assert_eq!(default_workers_for(12, None), 8);
        // A large PC keeps what it had without the cap.
        assert_eq!(default_workers_for(32, Some(63)), 16);
        assert_eq!(default_workers_for(32, Some(127)), 24);
        assert_eq!(default_workers_for(64, Some(255)), 24);
        // Never fewer than 2, and memory never raises the count.
        assert_eq!(default_workers_for(1, Some(7)), 2);
        assert_eq!(default_workers_for(4, Some(127)), 3);
    }

    #[test]
    fn reset_after_cached_creation_wakes_a_waiter_without_retrying() {
        use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_RESET;

        let p = pending("compute", "reset");
        let (ready, waiting) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let pipeline = &p;
            let waiter = scope.spawn(move || {
                let (lock, done) = &pipeline.done;
                let held = lock.lock().unwrap_or_else(|e| e.into_inner());
                ready.send(()).unwrap();
                let (_held, timeout) = done
                    .wait_timeout_while(held, Duration::from_secs(5), |_| pipeline.made.get().is_none())
                    .unwrap_or_else(|e| e.into_inner());
                assert!(!timeout.timed_out());
                assert!(matches!(pipeline.made.get(), Some(None)));
            });
            waiting.recv().unwrap();
            // The waiter has released the mutex inside wait_timeout_while.
            drop(p.done.0.lock().unwrap_or_else(|e| e.into_inner()));
            p.make_with(|| {
                let error = super::super::blobs::tests::reset_after_cached_creation().unwrap_err();
                assert_eq!(error.code(), DXGI_ERROR_DEVICE_RESET);
                // HostPipeline::new reports a failed creation to Pending as None.
                None
            });
            waiter.join().unwrap();
        });
    }

    fn pending(stage: &'static str, name: &str) -> Arc<Pending> {
        let shader = Arc::new(Shader {
            stage,
            hash: name.to_owned(),
            container: Default::default(),
            builder: OnceLock::new(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            lists: OnceLock::new(),
            unreplaced: OnceLock::new(),
            rounding: Default::default(),
        });
        Arc::new(Pending::new(vec![shader], None))
    }

    fn drained(queue: &mut Queue) -> Vec<String> {
        std::iter::from_fn(|| queue.pop(0)).map(|p| p.shaders[0].hash.clone()).collect()
    }

    // The real make and notify paths, with no driver: it is left out by name.
    const OMITTED: &str = "fedcba9876543210";

    #[test]
    fn budgeted_and_lasting_waits_claim_graphics_inline() {
        super::super::isolated_pipeline_test(&[("LARP_LEAVE_OUT", OMITTED)], || {
            for lasting in [false, true] {
                let p = pending("pixel", OMITTED);
                assert!(enqueue(&mut QUEUE.lock().unwrap(), &p, REQUESTED));
                if lasting { wait_lasting(&p, 1) } else { wait(&p, 1) }
                assert!(matches!(p.made.get(), Some(None)));
                assert_eq!(waiting(), 0);
            }
            assert_eq!(MADE_HERE.load(Ordering::Relaxed), 2);
        });
    }

    #[test]
    fn publishing_a_pending_wakes_all_its_waiters() {
        super::super::isolated_pipeline_test(&[("LARP_LEAVE_OUT", OMITTED)], || {
            let guard = Duration::from_secs(5);
            let (ready, started) = std::sync::mpsc::channel();
            let (tx, rx) = std::sync::mpsc::channel();
            let mut waiters = Vec::new();
            for _ in 0..4 {
                let (send, jobs) = std::sync::mpsc::channel::<Arc<Pending>>();
                let (ready, tx) = (ready.clone(), tx.clone());
                let waiter = std::thread::spawn(move || {
                    for p in jobs {
                        ready.send(()).unwrap();
                        until_made(&p, Instant::now(), Duration::from_secs(30));
                        assert!(matches!(p.made.get(), Some(None)));
                        tx.send(()).unwrap();
                    }
                });
                waiters.push((send, waiter));
            }
            for _ in 0..256 {
                let p = pending("pixel", OMITTED);
                for (send, _) in &waiters {
                    send.send(p.clone()).unwrap();
                }
                for _ in &waiters {
                    started.recv_timeout(guard).unwrap();
                }
                p.make();
                for _ in &waiters {
                    rx.recv_timeout(guard).expect("missed pending notification");
                }
            }
            for (send, waiter) in waiters {
                drop(send);
                waiter.join().unwrap();
            }
        });
    }

    #[test]
    fn repeated_promotions_move_a_single_request() {
        let mut queue = Queue::new();
        let a = pending("compute", "a");
        let b = pending("pixel", "b");
        queue.push(&a, REQUESTED);
        queue.push(&b, REQUESTED);
        for p in [&b, &a, &b] {
            assert!(queue.promote(p));
            assert!(!queue.promote(p));
            assert_eq!(queue.requested.len(), 2);
        }
        assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &b));
        assert!(Arc::ptr_eq(&queue.pop(1).unwrap(), &a));
        assert!(queue.pop(2).is_none());
    }

    /// WARMFIRST (`LARP_LOAD_AHEAD`): one queued ahead goes before what waits behind the world,
    /// once; never a compute pipeline, nor one queued, being made or asked for.
    #[test]
    fn a_pipeline_queued_ahead_goes_first_once_and_never_a_queued_or_compute_one() {
        let mut queue = Queue::new();
        let rest = pending("pixel", "rest");
        queue.push(&rest, QUEUED);
        let ahead = pending("pixel", "ahead");
        assert!(queue.push_front_new(&ahead, false));
        assert!(!queue.push_front_new(&ahead, false), "once");
        assert!(!queue.push_front_new(&rest, false), "already queued");
        assert!(!queue.push_front_new(&pending("compute", "c"), false), "never a compute pipeline");
        let asked = pending("pixel", "asked");
        queue.push(&asked, REQUESTED);
        assert!(!queue.push_front_new(&asked, false), "a draw asked for it already");
        assert_eq!(drained(&mut queue), ["asked", "ahead", "rest"], "a draw's ask first, then the one ahead, then the rest");
    }

    /// WARMFIRST: the world-load window opens at the first burst of creations after the hold, so a
    /// long stay at the menu no longer closes it before the world's load.
    #[test]
    fn the_world_load_window_runs_from_the_first_burst_after_the_hold() {
        let (from, n, opened) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
        // A trickle (one a second and more apart) opens nothing.
        for i in 0..10u64 {
            assert_eq!(burst_step(&from, &n, &opened, 100_000 + i * 1_500), 0);
        }
        // A burst: BURST_MIN creations within the span.
        let start = 200_000;
        for i in 0..BURST_MIN {
            let got = burst_step(&from, &n, &opened, start + i);
            assert_eq!(got != 0, i + 1 >= BURST_MIN, "creation {i}");
        }
        assert_eq!(opened.load(Ordering::Relaxed), start, "the burst's start");
        // Opened once: a later burst does not move it.
        for i in 0..2 * BURST_MIN {
            burst_step(&from, &n, &opened, 900_000 + i);
        }
        assert_eq!(opened.load(Ordering::Relaxed), start);
        // The tester's case: the hold ended 715 s before the world's load.
        let ended = 10_000;
        let burst = ended + 715_000;
        assert!(!in_world_load(true, false, false, world_window_from(ended, 0), burst + 1), "as before: closed");
        assert!(in_world_load(true, false, false, world_window_from(ended, burst), burst + 1), "from the burst: open");
        assert!(!in_world_load(true, false, true, world_window_from(ended, burst), burst + 1), "the phases built close it");
        assert_eq!(world_window_from(0, burst), 0, "never before the hold ends");
        assert_eq!(world_window_from(ended, 0), ended, "no burst: the hold's end, as before");
    }

    #[test]
    fn a_paused_world_load_samples_by_attempt_even_when_nothing_was_admitted() {
        let mut skipped = 0;
        for i in 1..=128 {
            assert_eq!(sample_commit_now(&mut skipped, true), i % 64 == 0);
        }
        assert!(sample_commit_now(&mut skipped, false));
    }

    /// The hold's end lets a parked worker only the hold has leave with no pipeline to make, and
    /// leaves a steady one parked.
    #[test]
    fn a_parked_worker_of_the_hold_leaves_when_the_hold_ends() {
        super::super::isolated_pipeline_test(&[], || {
            HOLD.store(true, Ordering::Relaxed);
            let (tx, rx) = std::sync::mpsc::channel();
            for worker in [1, 5] {
                let tx = tx.clone();
                std::thread::spawn(move || tx.send((worker, next(worker, 2).map(|p| p.shaders[0].hash.clone()))));
            }
            assert!(rx.recv_timeout(Duration::from_millis(200)).is_err(), "both are parked in the hold");
            release_hold();
            assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok((5, None)));
            assert!(rx.recv_timeout(Duration::from_millis(100)).is_err(), "the steady one stays");
            assert!(enqueue(&mut QUEUE.lock().unwrap(), &pending("compute", "c"), QUEUED));
            AVAILABLE.notify_one();
            assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok((1, Some("c".into()))));
        });
    }

    #[test]
    fn queue_makes_asked_first_then_compute_then_graphics() {
        let mut queue = Queue::new();
        let [v1, c1, v2, c2] =
            [pending("vertex", "v1"), pending("compute", "c1"), pending("vertex", "v2"), pending("compute", "c2")];
        for p in [&v1, &c1, &v2, &c2] {
            assert_eq!(queue.push(p, QUEUED), Some(true));
        }
        // Queued again changes nothing; asked for, it goes ahead of all.
        assert_eq!(queue.push(&v1, QUEUED), None);
        assert_eq!(queue.push(&v2, REQUESTED), Some(false));
        assert_eq!(drained(&mut queue), ["v2", "c1", "c2", "v1"]);
        assert_eq!(v1.queue_state.load(Ordering::Relaxed), MAKING);
    }

    #[test]
    fn amd_glass_workaround_precedes_leave_out() {
        let shaders = [shader("compute", "0123456789abcdef")];
        let named = ["0123456789abcdef".to_owned()];
        let other = ["fedcba9876543210".to_owned()];
        assert_eq!(left_out_from(&shaders, &named, false), Some("named in LARP_LEAVE_OUT"));
        assert_eq!(left_out_from(&shaders, &other, false), None);
        assert!(left_out_from(&shaders, &named, true).is_some_and(|why| why.starts_with("AMD")));
        assert_eq!(super::super::named_in(&shaders, &named), Some("0123456789abcdef"));
        assert_eq!(super::super::named_in(&shaders, &[]), None);
    }

    fn shader(stage: &'static str, name: &str) -> Arc<Shader> {
        Arc::new(Shader {
            stage,
            hash: name.to_owned(),
            container: Default::default(),
            builder: OnceLock::new(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            lists: OnceLock::new(),
            unreplaced: OnceLock::new(),
            rounding: Default::default(),
        })
    }

    /// What worker `worker` pops, by its shaders' names.
    fn took(queue: &mut Queue, worker: usize) -> String {
        let p = queue.pop(worker).expect("a pipeline queued");
        p.shaders.iter().map(|s| s.hash.as_str()).collect::<Vec<_>>().join("+")
    }

    #[test]
    fn graphics_lane_passes_over_a_shader_another_worker_compiles_first() {
        let [m1, m2, m3, m4] = ["m1", "m2", "m3", "m4"].map(|n| shader("mesh", n));
        let [pa, pb, pc, pd, pe, pf, pg] = ["pa", "pb", "pc", "pd", "pe", "pf", "pg"].map(|n| shader("pixel", n));
        let of = |m: &Arc<Shader>, p: &Arc<Shader>| Arc::new(Pending::new(vec![m.clone(), p.clone()], None));
        let mut queue = Queue::new();
        let [a1, a2, b1, c1] = [of(&m1, &pa), of(&m1, &pb), of(&m2, &pc), of(&m3, &pd)];
        for p in [&a1, &a2, &b1, &c1] {
            queue.push(p, QUEUED);
        }
        assert_eq!(took(&mut queue, 0), "m1+pa");
        // m1 is being compiled by worker 0: a2 waits, not compiled twice.
        assert_eq!(took(&mut queue, 1), "m2+pc");
        // One asked for by a draw goes first all the same.
        let asked = of(&m1, &pe);
        queue.push(&asked, REQUESTED);
        assert_eq!(took(&mut queue, 2), "m1+pe");
        // Worker 0 made a1: m1 is compiled, a2 is next again, in order.
        assert_eq!(took(&mut queue, 0), "m1+pb");
        assert_eq!(took(&mut queue, 1), "m3+pd");
        // With none to pass to, the front one is made anyway.
        let [e1, e2] = [of(&m4, &pf), of(&m4, &pg)];
        queue.push(&e1, QUEUED);
        queue.push(&e2, QUEUED);
        assert_eq!(took(&mut queue, 0), "m4+pf");
        assert_eq!(took(&mut queue, 1), "m4+pg");
        assert!(queue.pop(2).is_none());
        // A quad mask variant shares its base's mesh program, not its pixel one.
        let quad = Pending::quad_of(&a1);
        let [base, variant] = [a1.stage_keys().collect::<Vec<_>>(), quad.stage_keys().collect::<Vec<_>>()];
        assert_eq!(base[0], variant[0]);
        assert_ne!(base[1], variant[1]);
    }

    /// PIPEWAIT: a pipeline refused by the budget (made for its blob, released) is made at its first
    /// draw at once by the thread that asks, past any number of speculative ones, and the queue's
    /// lock is free all the while; the counters say it was a remake, once.
    #[test]
    fn a_refused_pipelines_first_draw_waits_behind_nothing_and_holds_no_lock() {
        super::super::isolated_pipeline_test(&[("LARP_LEAVE_OUT", OMITTED)], || {
            let speculative: Vec<_> = (0..500).map(|i| pending("pixel", &format!("{i:016x}"))).collect();
            for s in &speculative {
                assert!(enqueue(&mut QUEUE.lock().unwrap(), s, QUEUED));
            }
            let p = pending("pixel", OMITTED);
            p.warmed.store(true, Ordering::Relaxed);
            assert!(enqueue(&mut QUEUE.lock().unwrap(), &p, REQUESTED));
            crate::stallwatch::set_plant_pipeline_ms(300);
            let done = AtomicBool::new(false);
            let (looks, longest) = std::thread::scope(|scope| {
                let watcher = scope.spawn(|| {
                    let (mut looks, mut longest) = (0u32, Duration::ZERO);
                    while !done.load(Ordering::Relaxed) {
                        let began = Instant::now();
                        drop(QUEUE.lock().unwrap());
                        longest = longest.max(began.elapsed());
                        looks += 1;
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    (looks, longest)
                });
                wait_for(&p, 1);
                done.store(true, Ordering::Relaxed);
                watcher.join().unwrap()
            });
            crate::stallwatch::set_plant_pipeline_ms(0);
            assert!(p.made.get().is_some());
            assert_eq!(MADE_HERE.load(Ordering::Relaxed), 1);
            assert!(speculative.iter().all(|s| s.queue_state.load(Ordering::Relaxed) == QUEUED), "none was made before it");
            assert!(looks > 3 && longest < Duration::from_millis(200), "{looks} looks, the longest {longest:?}");
            let text = firstdraw::frame_text().expect("the frame's counts");
            assert!(text.contains("made again without it 1 in "), "no driver here, so no blob: {text}");
            assert!(text.contains("made the first time 0 in "), "{text}");
            assert!(firstdraw::frame_text().is_none(), "a frame's counts are said once");
        });
    }

    #[test]
    fn queue_passes_over_one_a_title_thread_claimed() {
        let mut queue = Queue::new();
        let [a, b] = [pending("compute", "a"), pending("compute", "b")];
        queue.push(&a, QUEUED);
        queue.push(&b, QUEUED);
        a.queue_state.store(MAKING, Ordering::Relaxed);
        assert_eq!(drained(&mut queue), ["b"]);
    }

    /// OWN-LEADS-1 (A), `LARP_PIPELINE_PACE`: the last required (first-set) menu pipeline in
    /// flight, idle workers start no speculative one, while a pipeline a draw asks for meanwhile
    /// is still taken at once; after it, speculative ones start up to the cap. Must fail on the
    /// old order (checked below: there worker 1 starts a speculative one at once).
    #[test]
    fn pace_cutoff_holds_speculative_while_required_in_flight() {
        let gate = |mode| pace::View { mode, holding: false, gate: true, first_set: true, in_play: false, ram_low: false, reserve: false };
        let fill = |q: &mut Queue| {
            let f = pending("pixel", "first");
            f.queue_state.store(QUEUED, Ordering::Relaxed);
            q.first_queued.push_back(f);
            for n in ["s1", "s2", "s3"] {
                let s = pending("pixel", n);
                s.queue_state.store(QUEUED, Ordering::Relaxed);
                q.queued.push_back(s);
            }
        };
        let name = |p: Option<Arc<Pending>>| p.map(|p| p.shaders[0].hash.clone());

        let v = gate(pace::Mode::Cap(2));
        let mut q = Queue::new();
        fill(&mut q);
        assert_eq!(name(q.pop_paced(0, v)).as_deref(), Some("first"));
        // the last required one in flight: idle workers take nothing speculative
        assert_eq!(name(q.pop_paced(1, v)), None);
        assert_eq!(name(q.pop_paced(2, v)), None);
        // a draw asks for one meanwhile: it is taken at once
        let asked = pending("pixel", "asked");
        q.push(&asked, REQUESTED);
        assert_eq!(name(q.pop_paced(1, v)).as_deref(), Some("asked"));
        // worker 0 made `first`; `asked` is still in flight: still nothing speculative
        assert_eq!(name(q.pop_paced(0, v)), None);
        // `asked` made: the cutoff is over, speculative ones start, at most 2 at once
        assert_eq!(name(q.pop_paced(1, pace::View { holding: true, ..v })), None);
        assert_eq!(name(q.pop_paced(1, v)).as_deref(), Some("s1"));
        assert_eq!(name(q.pop_paced(2, v)).as_deref(), Some("s2"));
        assert_eq!(name(q.pop_paced(0, v)), None);
        assert_eq!(q.speculative_in_flight, 2);
        // one done: the next may start
        assert_eq!(name(q.pop_paced(1, v)).as_deref(), Some("s3"));
        // memory under the low mark: none speculative even with room
        let mut q2 = Queue::new();
        fill(&mut q2);
        let low = pace::View { ram_low: true, ..v };
        assert_eq!(name(q2.pop_paced(0, low)).as_deref(), Some("first"));
        assert_eq!(name(q2.pop_paced(0, low)), None);
        assert_eq!(q2.queued.len(), 3);

        // must fail on the old order: with no cap a speculative one starts beside `first`
        let mut old = Queue::new();
        fill(&mut old);
        let off = gate(pace::Mode::Off);
        assert_eq!(name(old.pop_paced(0, off)).as_deref(), Some("first"));
        assert_eq!(name(old.pop_paced(1, off)).as_deref(), Some("s1"));
        // and the old path itself does the same
        let mut old2 = Queue::new();
        fill(&mut old2);
        assert_eq!(name(old2.pop_old(0)).as_deref(), Some("first"));
        assert_eq!(name(old2.pop_old(1)).as_deref(), Some("s1"));
    }

    #[test]
    fn hold_priority_switch_parses() {
        assert!(parse_raise_in_hold(Some("normal")));
        assert!(parse_raise_in_hold(Some(" 1 ")));
        assert!(!parse_raise_in_hold(Some("Below")));
        assert!(!parse_raise_in_hold(Some(" 0 ")));
        // The default is below normal on every host: `normal` is opt-in only.
        // Literals, not `RAISE_IN_HOLD_DEFAULT`, so flipping the default fails.
        assert!(!parse_raise_in_hold(None));
        assert!(!parse_raise_in_hold(Some("")));
        assert!(!parse_raise_in_hold(Some("other")));
        assert!(!raised_now(true, parse_raise_in_hold(None)));
    }

    #[test]
    fn the_hold_has_a_worker_for_each_processor_within_the_memory_and_the_extra_leave_after() {
        assert_eq!(hold_base_for(12, Some(31)), 12);
        assert_eq!(hold_base_for(12, Some(15)), 4);
        assert_eq!(hold_base_for(12, Some(23)), 6);
        assert_eq!(hold_base_for(16, Some(31)), 12);
        assert_eq!(hold_base_for(32, Some(63)), 16);
        assert_eq!(hold_base_for(64, Some(255)), 24);
        assert_eq!(hold_base_for(1, None), 2);
        // One for each logical processor, whatever the memory: the rest wait for free memory.
        assert_eq!(hold_workers_for(32, Some(31)), 32);
        assert_eq!(hold_workers_for(12, Some(15)), 12);
        assert_eq!(hold_workers_for(64, Some(255)), 32);
        assert_eq!(hold_workers_for(1, None), 2);
        // Free memory: 4 GiB stay, then one more worker for each 640 MiB; never under the base.
        const G: u64 = 1 << 30;
        assert_eq!(memlimit::hold_limit(12, 12, 14 * G), 28);
        assert_eq!(memlimit::hold_limit(12, 28, 5 * G), 29);
        assert_eq!(memlimit::hold_limit(12, 28, 4 * G), 28);
        assert_eq!(memlimit::hold_limit(4, 0, 4 * G), 4);
        assert_eq!(memlimit::hold_limit(4, 4, G), 4);
        assert_eq!(memlimit::hold_limit(4, 4, 6 * G), 7);
        for (logical, ram) in [(1, None), (4, Some(7)), (12, Some(31)), (32, Some(127)), (128, Some(15))] {
            assert!(hold_workers_for(logical, ram) >= default_workers_for(logical, ram), "{logical} {ram:?}");
        }
        // Workers 0..9 stay; 9..12 leave once the hold is over, not before.
        assert!(!leaves(8, 9, false));
        assert!(!leaves(9, 9, true));
        assert!(leaves(9, 9, false));
        assert!(leaves(11, 9, false));
    }

    #[test]
    fn a_preload_run_leaves_when_the_writer_has_none_queued_or_at_its_limit() {
        let s = Duration::from_secs;
        assert!(!flushed(5, s(0), s(120)));
        assert!(!flushed(5, s(119), s(120)));
        assert!(flushed(5, s(120), s(120)));
        // Not in its first second: the last blobs may not be queued yet.
        assert!(!flushed(0, Duration::from_millis(500), s(120)));
        assert!(flushed(0, s(1), s(120)));
        assert!(flushed(0, s(0), s(0)));
    }

    #[test]
    fn a_wait_is_said_only_when_long_and_in_play() {
        assert!(long_in_play(LONG_WAIT, false));
        assert!(long_in_play(Duration::from_secs(5), false));
        assert!(!long_in_play(LONG_WAIT - Duration::from_millis(1), false));
        assert!(!long_in_play(Duration::from_secs(5), true));
    }

    #[test]
    fn workers_are_raised_only_while_the_title_is_held_and_only_if_asked() {
        assert!(raised_now(true, true));
        assert!(!raised_now(false, true));
        assert!(!raised_now(true, false));
        assert!(!raised_now(false, false));
    }

    #[test]
    fn guarded_pipeline_completions_sample_even_with_interleaved_demand_and_honor_a_pause() {
        let builds = AtomicU64::new(0);
        let low = AtomicBool::new(false);
        // Guarded builds take the odd slots, ordinary draws all even slots.
        // The last guarded completion samples low headroom before retaining its PSO.
        for i in 1..=DRAWN_COMMIT_CHECK_STRIDE {
            let keep = retain_built_graphics(true, &builds, &low, || low.store(true, Ordering::Relaxed));
            assert_eq!(keep, i < DRAWN_COMMIT_CHECK_STRIDE);
            assert!(!retain_built_graphics(false, &builds, &low, || panic!("ordinary draw sampled")));
        }
        assert_eq!(builds.load(Ordering::Relaxed), DRAWN_COMMIT_CHECK_STRIDE);

        // A second speculative build already in flight sees the pause at completion.
        let keep = retain_built_graphics(true, &builds, &low, || panic!("already paused"));
        let unasked = pending("pixel", "background");
        assert!(unasked.release_if_unasked(keep));
        let demanded = pending("pixel", "a draw asked during the build");
        demanded.asked.store(1, Ordering::Relaxed);
        assert!(!demanded.release_if_unasked(keep));
    }

    #[test]
    fn drawn_pipeline_residency_defaults_on_with_opt_out_and_commit_guard() {
        assert!(parse_keep_drawn_pipelines(None));
        assert!(parse_keep_drawn_pipelines(Some("")));
        assert!(parse_keep_drawn_pipelines(Some("1")));
        assert!(parse_keep_drawn_pipelines(Some("on")));
        assert!(!parse_keep_drawn_pipelines(Some("0")));
        assert!(!parse_keep_drawn_pipelines(Some("off")));
        assert!(!parse_keep_drawn_pipelines(Some("FALSE")));
        assert!(!parse_keep_drawn_pipelines(Some(" no ")));

        assert!(drawn_commit_headroom_low(DRAWN_LOW_COMMIT_HEADROOM_BYTES - 1));
        assert!(!drawn_commit_headroom_low(DRAWN_LOW_COMMIT_HEADROOM_BYTES));
        assert!(!drawn_commit_headroom_low(16 << 30));
    }

    #[test]
    fn the_commit_pause_ends_once_headroom_is_back_above_the_band() {
        const GIB: u64 = 1 << 30;
        // Running: pauses below 4 GiB only.
        assert!(!drawn_commit_paused(false, 5 * GIB));
        assert!(!drawn_commit_paused(false, 4 * GIB));
        assert!(drawn_commit_paused(false, 4 * GIB - 1));
        // Paused: stays paused inside the band, resumes from 6 GiB.
        assert!(drawn_commit_paused(true, 2 * GIB));
        assert!(drawn_commit_paused(true, 5 * GIB));
        assert!(drawn_commit_paused(true, 6 * GIB - 1));
        assert!(!drawn_commit_paused(true, 6 * GIB));
        assert!(!drawn_commit_paused(true, 16 * GIB));

        // #2446's run: one sample at 2.6 GiB, then the page file grows.
        let mut paused = false;
        let mut seen = Vec::new();
        for headroom_mib in [9000u64, 2696, 3500, 5000, 7000, 7500, 4500, 3000] {
            paused = drawn_commit_paused(paused, headroom_mib << 20);
            seen.push(paused);
        }
        assert_eq!(seen, [false, true, true, true, false, false, false, true]);
    }

    #[test]
    fn quad_mask_variants_skip_wait_budget_and_same_frame_retries_skip_in_flight() {
        let b = Some(Duration::from_millis(8));
        // With LARP_QUAD_VARIANT_WAIT=1, an unset budget keeps the default path.
        for lasting in [false, true] {
            for is_quad in [false, true] {
                for dropped_frame in [u64::MAX, 10, 11] {
                    assert_eq!(
                        budgeted_wait(lasting, is_quad, dropped_frame, 11, None, true),
                        BudgetedWait::DefaultPath
                    );
                }
            }
        }
        // Lasting pipelines always keep the default wait path.
        for is_quad in [false, true] {
            for dropped_frame in [u64::MAX, 10, 11] {
                assert_eq!(
                    budgeted_wait(true, is_quad, dropped_frame, 11, b, true),
                    BudgetedWait::DefaultPath
                );
            }
        }
        // Non-lasting quad_mask variants skip spending wait budget immediately (#1277).
        assert_eq!(budgeted_wait(false, true, u64::MAX, 10, b, true), BudgetedWait::SkipQuadVariant);
        assert_eq!(budgeted_wait(false, true, 10, 10, b, true), BudgetedWait::SkipQuadVariant);
        assert_eq!(budgeted_wait(false, true, 10, 11, b, true), BudgetedWait::SkipQuadVariant);
        // Normal non-lasting pipelines spend budget on first miss, skip repeats in the
        // same frame (and 1-frame stale reads across ORIGIN), and fall back to DefaultPath
        // on strictly later frames to preserve Issue #335 cross-frame protection.
        assert_eq!(
            budgeted_wait(false, false, u64::MAX, 10, b, true),
            BudgetedWait::Wait(Duration::from_millis(8))
        );
        assert_eq!(budgeted_wait(false, false, 10, 10, b, true), BudgetedWait::SkipInFlight);
        assert_eq!(budgeted_wait(false, false, 11, 10, b, true), BudgetedWait::SkipInFlight);
        assert_eq!(budgeted_wait(false, false, 10, 11, b, true), BudgetedWait::DefaultPath);
    }

    #[test]
    fn quad_mask_variants_stay_resident_only_while_commit_headroom_holds() {
        assert!(keeps_quad_variant(true, false));
        // Low Windows commit headroom pauses their retention, as the drawn pipelines'.
        assert!(!keeps_quad_variant(true, true));
        assert!(!keeps_quad_variant(false, false));
        assert!(!keeps_quad_variant(false, true));
    }

    #[test]
    fn quad_mask_variants_are_not_waited_for_by_default() {
        let b = Some(Duration::from_millis(8));
        for budget in [None, b] {
            for dropped_frame in [u64::MAX, 10, 11] {
                assert_eq!(
                    budgeted_wait(false, true, dropped_frame, 11, budget, false),
                    BudgetedWait::SkipQuadVariant
                );
                // A lasting variant (a bake target) keeps the default wait.
                assert_eq!(
                    budgeted_wait(true, true, dropped_frame, 11, budget, false),
                    BudgetedWait::DefaultPath
                );
            }
        }
        // Other pipelines are unchanged by it.
        assert_eq!(budgeted_wait(false, false, u64::MAX, 10, None, false), BudgetedWait::DefaultPath);
        assert_eq!(budgeted_wait(true, false, u64::MAX, 10, None, false), BudgetedWait::DefaultPath);
        assert_eq!(
            budgeted_wait(false, false, u64::MAX, 10, b, false),
            BudgetedWait::Wait(Duration::from_millis(8))
        );
    }

    #[test]
    fn blocked_time_counts_the_whole_wait_past_the_frame_budget() {
        // A title thread making a pipeline itself does not stop at `left`:
        // the counter keeps the compile past the budget, which the clamped
        // value used for the give-back would drop.
        static SPENT: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
        let before = BLOCKED_US.load(Ordering::Relaxed);
        run_with_frame_budget(&SPENT, Duration::from_millis(2), 42, |left| {
            assert!(left <= Duration::from_millis(2));
            std::thread::sleep(Duration::from_millis(20));
        });
        let added = BLOCKED_US.load(Ordering::Relaxed).saturating_sub(before);
        assert!(added >= 10_000, "only {added} us of a >=20 ms wait counted");
    }

    #[test]
    fn a_thread_still_on_an_older_frame_takes_none_of_a_newer_frames_budget() {
        let budget = Duration::from_millis(500);
        let spent: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
        // Frame 11 waits and uses nearly nothing: all but that is given back.
        let mut ran = 0;
        run_with_frame_budget(&spent, budget, 11, |left| {
            assert_eq!(left, budget);
            ran += 1;
        });
        let after_11 = *spent.lock().unwrap();
        assert_eq!(after_11.0, Some(11));
        assert!(after_11.1 < budget);
        // A late thread of frame 10 gets no wait and leaves frame 11's
        // count as it is (it used to reset it and wait a whole budget).
        run_with_frame_budget(&spent, budget, 10, |_| ran += 1);
        assert_eq!(ran, 1, "the older frame waited");
        assert_eq!(*spent.lock().unwrap(), after_11);
        // Frame 11 goes on with what it has left, not a fresh budget.
        run_with_frame_budget(&spent, budget, 11, |left| {
            assert_eq!(left, budget - after_11.1);
            ran += 1;
        });
        assert_eq!(ran, 2);
        // A newer frame begins with a whole budget.
        run_with_frame_budget(&spent, budget, 12, |left| {
            assert_eq!(left, budget);
            ran += 1;
        });
        assert_eq!(ran, 3);
        assert_eq!(spent.lock().unwrap().0, Some(12));
    }

    #[test]
    fn a_frame_whose_budget_is_taken_gives_a_second_thread_nothing() {
        let budget = Duration::from_millis(500);
        let spent: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
        // While one thread waits with the whole budget, another of the same
        // frame finds none left and does not wait.
        run_with_frame_budget(&spent, budget, 7, |left| {
            assert_eq!(left, budget);
            run_with_frame_budget(&spent, budget, 7, |_| panic!("a second budget in one frame"));
        });
    }

    #[test]
    fn boost_targets_only_a_worker_making_a_pipeline_not_yet_made() {
        // No worker (queued, or a title thread makes it).
        assert_eq!(boost_target(0, false), None);
        assert_eq!(boost_target(1, false), Some(0));
        assert_eq!(boost_target(BOOSTABLE as u32, false), Some(BOOSTABLE - 1));
        // Made already: nothing to wait for.
        assert_eq!(boost_target(3, true), None);
        // Past the handles kept: left at its own priority.
        assert_eq!(boost_target(BOOSTABLE as u32 + 1, false), None);
        assert_eq!(boost_target(u32::MAX, false), None);
    }

    /// One worker's lock and mark ([`PRIORITY_LOCKS`], [`BOOSTED`]).
    fn priority_slot() -> (Mutex<()>, AtomicU8) {
        (Mutex::new(()), AtomicU8::new(BOOST_NONE))
    }

    /// Runs `f` on another thread while `lock` is held here: what it
    /// returned, or `None` if it waited for the lock (5 s).
    fn without_lock<T: Send>(lock: &Mutex<()>, f: impl FnOnce() -> T + Send) -> Option<T> {
        let held = lock.lock().unwrap();
        std::thread::scope(|s| {
            let (sent, got) = std::sync::mpsc::channel();
            s.spawn(move || {
                let _ = sent.send(f());
            });
            let got = got.recv_timeout(Duration::from_secs(5)).ok();
            drop(held);
            got
        })
    }

    #[test]
    fn boost_is_raised_once_and_only_the_worker_sets_itself_back() {
        let (lock, mark) = priority_slot();
        // Not raised, and at the priority it knows: the worker keeps it,
        // without taking its lock.
        assert_eq!(without_lock(&lock, || after_made(&lock, &mark, Some(false))), Some(Some(false)));
        let kept = without_lock(&lock, || set_own_priority(&lock, &mark, Some(false), false, |_| panic!("kept")));
        assert_eq!(kept, Some(Some(false)));
        // The first waiter raises it; later ones find it marked, and leave
        // it without taking the lock.
        let mut raises = 0;
        assert!(raise_marked(&lock, &mark, || true, || {
            raises += 1;
            true
        }));
        assert_eq!(raises, 1);
        let later = without_lock(&lock, || raise_marked(&lock, &mark, || true, || panic!("raised already")));
        assert_eq!(later, Some(false));
        // Raised: the worker does not set itself back over it...
        assert_eq!(set_own_priority(&lock, &mark, None, false, |_| panic!("raised by a waiter")), None);
        // ...until done with the pipeline: forgotten, so set again before
        // the next, and only once.
        assert_eq!(after_made(&lock, &mark, Some(false)), None);
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);
        assert_eq!(after_made(&lock, &mark, Some(false)), Some(false));
        let mut set = Vec::new();
        assert_eq!(set_own_priority(&lock, &mark, None, false, |normal| set.push(normal)), Some(false));
        assert_eq!(set, [false]);
        // A raise that fails (the thread is gone) leaves it unmarked.
        assert!(!raise_marked(&lock, &mark, || true, || false));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);
    }

    /// Each place the worker's finishing can fall around a waiter's raise:
    /// the raise is made at most once (`raise` is `FnOnce`), never retried,
    /// and never left on a worker that no longer knows it is raised.
    #[test]
    fn a_raise_never_retries_or_outlasts_the_pipeline_it_was_for() {
        let id = worker_id(0);
        let still = |maker: &AtomicU32| boost_target(maker.load(Ordering::SeqCst), false) == Some(0);

        // Finished before the waiter took the lock: no raise, no mark.
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(id);
        drop(Making::new(&maker, id));
        assert!(!raise_marked(&lock, &mark, || still(&maker), || panic!("no raise for a pipeline given up")));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

        // Finished between the waiter's mark and its look: the worker sees
        // the mark and waits for the lock; the look sees the pipeline given
        // up, so no raise, and the mark is taken back before the worker
        // gets the lock. The worker keeps the priority it knows.
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(id);
        let (did, after) = std::thread::scope(|s| {
            let mut worker = None;
            let did = raise_marked(
                &lock,
                &mark,
                || {
                    assert_eq!(mark.load(Ordering::SeqCst), BOOST_CHECKING, "checking before the look");
                    assert!(lock.try_lock().is_err(), "looked at under the lock");
                    drop(Making::new(&maker, id));
                    worker = Some(s.spawn(|| after_made(&lock, &mark, Some(false))));
                    still(&maker)
                },
                || panic!("no raise for a pipeline given up"),
            );
            (did, worker.unwrap().join().unwrap())
        });
        assert_eq!((did, after), (false, Some(false)));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

        // Finished during the raise: the worker waits for the lock, then
        // clears the mark and forgets its priority, so it sets itself back
        // before its next pipeline. Raised once.
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(id);
        let mut raises = 0;
        let (did, after) = std::thread::scope(|s| {
            let mut worker = None;
            let did = raise_marked(&lock, &mark, || still(&maker), || {
                raises += 1;
                drop(Making::new(&maker, id));
                worker = Some(s.spawn(|| after_made(&lock, &mark, Some(false))));
                true
            });
            (did, worker.unwrap().join().unwrap())
        });
        assert_eq!((did, after, raises), (true, None, 1));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

        // The worker setting itself below normal for a pipeline while a
        // waiter raises it for that pipeline: whichever takes the lock
        // first, it ends raised and marked.
        for worker_first in [true, false] {
            let (lock, mark) = priority_slot();
            let normal = AtomicBool::new(true);
            let set = |n: bool| normal.store(n, Ordering::SeqCst);
            let raise = || {
                normal.store(true, Ordering::SeqCst);
                true
            };
            let raised = if worker_first {
                let raised = set_own_priority(&lock, &mark, None, false, set);
                assert!(raise_marked(&lock, &mark, || true, raise));
                raised
            } else {
                assert!(raise_marked(&lock, &mark, || true, raise));
                set_own_priority(&lock, &mark, None, false, set)
            };
            assert!(
                normal.load(Ordering::SeqCst) && mark.load(Ordering::SeqCst) == BOOST_RAISED,
                "worker_first={worker_first}"
            );
            // Set back after that pipeline.
            assert_eq!(after_made(&lock, &mark, raised), None);
            assert_eq!(set_own_priority(&lock, &mark, None, false, set), Some(false));
            assert!(!normal.load(Ordering::SeqCst));
        }
    }

    /// A stale waiter provisionally checking a finished pipeline must not make
    /// a concurrent live waiter (or `boost_on_pop`) skip raising the worker for
    /// its new pipeline on the lock-free fast path.
    #[test]
    fn a_stale_waiter_checking_does_not_skip_a_live_waiter() {
        let (lock, mark) = priority_slot();
        let raises = AtomicU64::new(0);
        let (in_check_tx, in_check_rx) = std::sync::mpsc::channel();
        let (live_entered_tx, live_entered_rx) = std::sync::mpsc::channel();
        let (live_done_tx, live_done_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (stale_did, live_did) = std::thread::scope(|s| {
            let (lock, mark, raises) = (&lock, &mark, &raises);
            let stale = s.spawn(move || {
                raise_marked(
                    lock,
                    mark,
                    || {
                        in_check_tx.send(()).unwrap();
                        let _ = release_rx.recv_timeout(Duration::from_secs(5));
                        false
                    },
                    || panic!("stale waiter must not raise"),
                )
            });
            in_check_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(mark.load(Ordering::SeqCst), BOOST_CHECKING);
            let live = s.spawn(move || {
                live_entered_tx.send(()).unwrap();
                let did = raise_marked(
                    lock,
                    mark,
                    || true,
                    || {
                        raises.fetch_add(1, Ordering::SeqCst);
                        true
                    },
                );
                let _ = live_done_tx.send(did);
                did
            });
            live_entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            // While `stale` holds `lock` with `mark == BOOST_CHECKING`, `live` must wait on
            // `lock` rather than returning `false` on the lock-free fast path.
            assert_eq!(
                live_done_rx.recv_timeout(Duration::from_millis(30)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout),
                "live waiter returned early while stale waiter held BOOST_CHECKING"
            );
            release_tx.send(()).unwrap();
            let live_did = live_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(live.join().unwrap(), live_did);
            (stale.join().unwrap(), live_did)
        });
        assert!(!stale_did);
        assert!(live_did, "live waiter must raise once stale waiter rolls back");
        assert_eq!(raises.load(Ordering::SeqCst), 1);
    }

    /// A worker making pipelines one after another against a waiter that
    /// raises it all the time: while it makes one, it is marked or at the
    /// priority it knows (a raise it does not know of would be kept for
    /// good); and once nothing raises it, it is back below normal.
    #[test]
    fn raises_and_set_backs_on_one_worker_never_leave_it_raised() {
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(0);
        let normal = AtomicBool::new(false);
        let stop = AtomicBool::new(false);
        let raises = AtomicU64::new(0);
        let started = std::sync::Barrier::new(2);
        let id = worker_id(0);
        let raised = std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                started.wait();
                while !stop.load(Ordering::SeqCst) {
                    let target = || boost_target(maker.load(Ordering::SeqCst), false);
                    if target() == Some(0)
                        && raise_marked(&lock, &mark, || target() == Some(0), || {
                            normal.store(true, Ordering::SeqCst);
                            true
                        })
                    {
                        raises.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
            started.wait();
            let mut raised = None;
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut iter = 0u32;
            while iter < 20_000 || (raises.load(Ordering::Relaxed) == 0 && Instant::now() < deadline) {
                maker.store(id, Ordering::Release);
                raised = set_own_priority(&lock, &mark, raised, false, |n| normal.store(n, Ordering::SeqCst));
                {
                    let _making = Making::new(&maker, id);
                    if iter >= 20_000 && raises.load(Ordering::Relaxed) == 0 {
                        std::thread::yield_now();
                    }
                    let _held = lock.lock().unwrap();
                    assert!(
                        mark.load(Ordering::SeqCst) == BOOST_RAISED || raised == Some(normal.load(Ordering::SeqCst)),
                        "raised without the worker knowing it"
                    );
                }
                raised = after_made(&lock, &mark, raised);
                iter += 1;
            }
            stop.store(true, Ordering::SeqCst);
            waiter.join().unwrap();
            assert!(raises.load(Ordering::Relaxed) > 0, "the waiter raised it at least once");
            raised
        });
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE, "no mark outlasts the last pipeline");
        set_own_priority(&lock, &mark, raised, false, |n| normal.store(n, Ordering::SeqCst));
        assert!(!normal.load(Ordering::SeqCst), "back below normal");
    }

    /// A waiter that looked at the maker of the pipeline it waits for, but
    /// takes the worker's lock only after that worker finished it or gave
    /// it up to another: it leaves the worker as it is.
    #[test]
    fn a_waiter_leaves_a_worker_that_finished_or_gave_up_its_pipeline() {
        let locks = [const { Aligned(Mutex::new(())) }; 4];
        let marks = [const { Aligned(AtomicU8::new(BOOST_NONE)) }; 4];
        for switched in [false, true] {
            let p = pending("pixel", "awaited");
            p.maker.store(worker_id(2), Ordering::Release);
            let raised = Mutex::new(Vec::new());
            let did = std::thread::scope(|s| {
                let held = locks[2].lock().unwrap();
                let waiter = s.spawn(|| {
                    boost_maker_in(&p, &locks, &marks, |i| {
                        raised.lock().unwrap().push(i);
                        true
                    })
                });
                // Time for the waiter to look and wait for the lock; one that
                // looks later finds the same and leaves worker 2 as well.
                std::thread::sleep(Duration::from_millis(20));
                if switched {
                    // Released unasked, asked for and taken by worker 3
                    // before worker 2's guard drops.
                    let _making = Making::new(&p.maker, worker_id(2));
                    p.maker.store(worker_id(3), Ordering::Release);
                } else {
                    let _ = p.made.set(None);
                    drop(Making::new(&p.maker, worker_id(2)));
                }
                drop(held);
                waiter.join().unwrap()
            });
            let raised = raised.into_inner().unwrap();
            assert_eq!(marks[2].load(Ordering::SeqCst), BOOST_NONE, "switched={switched}: worker 2 not raised");
            // A waiter that looked after the switch raises worker 3, which makes `p` now.
            assert!(raised.iter().all(|&i| switched && i == 3), "switched={switched}: {raised:?}");
            assert_eq!(did, !raised.is_empty());
            assert_eq!(p.maker.load(Ordering::Acquire), if switched { worker_id(3) } else { 0 });
            marks.iter().for_each(|m| m.store(BOOST_NONE, Ordering::SeqCst));
        }
        // Made before the first look: nothing to raise.
        let p = pending("pixel", "made");
        p.maker.store(worker_id(1), Ordering::Release);
        let _ = p.made.set(None);
        assert!(!boost_maker_in(&p, &locks, &marks, |_| panic!("made already")));
        // Past the slots: never raised.
        let past = pending("pixel", "past the slots");
        past.maker.store(worker_id(9), Ordering::Release);
        assert!(!boost_maker_in(&past, &locks, &marks, |_| panic!("no slot, no raise")));
    }

    /// A pipeline a draw asked for while it was still queued: a thread that
    /// waited for it from then (`wait_budgeted`, [`until_made`]) found no
    /// maker to raise, and might not wake again before it is made. The
    /// worker that takes it raises itself, once; the waiter then leaves it.
    #[test]
    fn a_worker_raises_itself_for_a_pipeline_asked_for_before_it_took_it() {
        let locks = [const { Aligned(Mutex::new(())) }; 4];
        let boosted = [const { Aligned(AtomicU8::new(BOOST_NONE)) }; 4];
        let mut queue = Queue::new();
        let [asked, unasked] = [pending("pixel", "asked"), pending("vertex", "unasked")];
        // As `ready` does: the ask is marked, then the pipeline queued.
        asked.asked.store(7, Ordering::Relaxed);
        assert_eq!(queue.push(&unasked, QUEUED), Some(true));
        assert_eq!(queue.push(&asked, REQUESTED), Some(true));
        // A waiter now finds no maker.
        assert_eq!(boost_target(asked.maker.load(Ordering::Acquire), false), None);

        let first = queue.pop(2).unwrap();
        assert!(Arc::ptr_eq(&first, &asked));
        let mut raises = 0;
        assert!(
            boost_on_pop(&locks[2], &boosted[2], &first, || {
                raises += 1;
                true
            }),
            "raised at the pop"
        );
        assert_eq!(raises, 1);
        assert_eq!(boosted[2].load(Ordering::SeqCst), BOOST_RAISED);
        // The waiter's next look finds it raised already, and leaves it.
        assert_eq!(boost_target(first.maker.load(Ordering::Acquire), false), Some(2));
        assert!(!boost_maker_in(&first, &locks, &boosted, |_| panic!("raised already")));
        // Set back after it, as after a waiter's raise.
        assert_eq!(after_made(&locks[2], &boosted[2], Some(false)), None);
        assert_eq!(boosted[2].load(Ordering::SeqCst), BOOST_NONE);

        // One nothing asked for keeps the worker where it is.
        let second = queue.pop(1).unwrap();
        assert!(Arc::ptr_eq(&second, &unasked));
        assert!(!boost_on_pop(&locks[1], &boosted[1], &second, || panic!("not asked for")));
        assert_eq!(boosted[1].load(Ordering::SeqCst), BOOST_NONE);
    }

    /// `LARP_VARIANT_NO_WAIT`'s default since 2026-12-13 (user decision): unset on, `1` on as it
    /// was, `0` off (the old default: the optional variant waited for as a required pipeline).
    /// Any other value means what it meant: only exactly `1` was on. Must fail with the old
    /// default (unset off) or with `0` read as on.
    #[test]
    fn variant_no_wait_is_on_unless_set_to_off() {
        assert!(no_wait_of(None), "unset: on");
        assert!(no_wait_of(Some("1")), "`1`, the user's launcher: on");
        assert!(!no_wait_of(Some("0")), "`0`: off, as unset was before");
        for before in ["", " 1", "1 ", "on", "true", "yes", "2"] {
            assert!(!no_wait_of(Some(before)), "{before:?} was off and stays off");
        }
        // The reader the draws ask, through the test override.
        for (value, on) in [(None, true), (Some("1"), true), (Some("0"), false)] {
            larp_core::switch::set_override("LARP_VARIANT_NO_WAIT", value);
            assert_eq!(variant_no_wait(), on, "{value:?}");
        }
        larp_core::switch::set_override("LARP_VARIANT_NO_WAIT", None);
    }

    /// Tests that wait hard, one at a time: a wait on a thread without a subscriber while the
    /// stall-watch test has the watch on leaves the wait line disabled for that test too.
    static HARD_WAITS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// `LARP_VARIANT_NO_WAIT`: a variant a worker is still making is answered at once, so its
    /// draw takes the program's own pipeline; once made (here: refused), its answer is given.
    /// Must fail without the switch's rule: the same ask through [`ready`] is still waiting
    /// when the variant's ask has long returned, and returns only once it is made.
    #[test]
    fn an_optional_variant_is_never_waited_for() {
        let _turn = HARD_WAITS.lock().unwrap_or_else(|e| e.into_inner());
        let ask = |skip: bool| {
            let p = pending("mesh", if skip { "v-ms64" } else { "v-ms64 waited" });
            // A worker has it: no ask claims or queues it again.
            p.queue_state.store(MAKING, Ordering::Relaxed);
            // Asked before: the first ask notes it for the next start.
            p.asked.store(0, Ordering::Relaxed);
            let (tx, rx) = std::sync::mpsc::channel();
            let asked = p.clone();
            let t = std::thread::spawn(move || {
                let none = match skip {
                    true => ready_or_skip(&asked, true).is_none(),
                    // The full wait `ready` takes where the watchdog is fed (play).
                    false => {
                        wait_for(&asked, 0);
                        asked.made.get().is_some_and(Option::is_none)
                    }
                };
                let _ = tx.send(none);
            });
            let early = rx.recv_timeout(Duration::from_millis(300));
            assert!(p.made.set(None).is_ok(), "nothing else makes it");
            notify_done(&p);
            let late = early.or_else(|_| rx.recv_timeout(Duration::from_secs(10)));
            t.join().unwrap();
            (early.is_ok(), late)
        };
        assert_eq!(ask(true), (true, Ok(true)), "answered before it was made");
        assert_eq!(ask(false), (false, Ok(true)), "the old path waits until it is made");
    }

    /// `LARP_VARIANT_NO_WAIT`, a whole optional variant with a delayed fake driver (performance audit
    /// 5 item 1): its shader takes 150 ms to translate and its pipeline 400 ms more to make.
    /// Draws every 5 ms each get a pipeline (none is dropped: the program's own until the
    /// variant is made), none waits, and the variant is taken once and kept. Must fail (the old
    /// path: translated by the first draw, then waited for in full): a draw is held for the
    /// translation and the driver.
    #[test]
    fn a_delayed_optional_variant_keeps_every_draw_and_is_taken_once() {
        let _turn = HARD_WAITS.lock().unwrap_or_else(|e| e.into_inner());
        let run = |later: bool| {
            let base = HostPipeline::fake("base");
            let variant = pending("mesh", if later { "d-ms64" } else { "d-ms64 waited" });
            // The fake driver below is its worker: no ask queues it again.
            variant.queue_state.store(MAKING, Ordering::Relaxed);
            variant.asked.store(0, Ordering::Relaxed);
            let given = variant.clone();
            let mut prepare = Some(move || {
                std::thread::sleep(Duration::from_millis(150));
                Some(given)
            });
            let driven = variant.clone();
            let began = Instant::now();
            let driver = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(550));
                let _ = driven.made.set(Some(HostPipeline::fake("variant")));
                notify_done(&driven);
            });
            let mut slot: Option<Arc<super::super::optional::Slot>> = None;
            let (mut forms, mut longest, mut first_variant) = (Vec::new(), Duration::ZERO, None);
            while began.elapsed() < Duration::from_millis(1100) {
                let t = Instant::now();
                let s = slot.get_or_insert_with(|| {
                    let prepare = prepare.take().expect("prepared once");
                    if later {
                        super::super::optional::Slot::later("d-ms64".into(), prepare)
                    } else {
                        super::super::optional::Slot::now(prepare())
                    }
                });
                let hp = match s.state() {
                    super::super::optional::State::Prepared(v) if later => ready_or_skip(v, true).unwrap_or(&base),
                    super::super::optional::State::Prepared(v) => {
                        // `ready` where the title's watchdog is fed: a full wait.
                        if v.made.get().is_none() {
                            wait_for(v, 0);
                        }
                        v.made.get().and_then(Option::as_ref).unwrap_or(&base)
                    }
                    _ => &base,
                };
                longest = longest.max(t.elapsed());
                if hp.name == "variant" && first_variant.is_none() {
                    first_variant = Some(began.elapsed());
                }
                forms.push(hp.name.clone());
                std::thread::sleep(Duration::from_millis(5));
            }
            driver.join().unwrap();
            (forms, longest, first_variant)
        };
        let (forms, longest, first) = run(true);
        assert!(longest < Duration::from_millis(100), "a draw waited {longest:?}");
        assert_eq!(forms.first().map(String::as_str), Some("base"), "the program's own first");
        assert_eq!(forms.last().map(String::as_str), Some("variant"), "the variant once made");
        let changes = forms.windows(2).filter(|w| w[0] != w[1]).count();
        assert_eq!(changes, 1, "taken once and kept: {forms:?}");
        assert!(first.is_some_and(|t| t >= Duration::from_millis(500)), "not before the driver made it: {first:?}");
        let (_, held, _) = run(false);
        assert!(held >= Duration::from_millis(400), "the old path holds a draw: {held:?}");
    }

    /// The warm manifest passes a pipeline over for its blob (`warming`
    /// decided while nothing had asked for it); a draw that asks before it is
    /// released makes the release refuse, and the pipeline is made, not left
    /// unmade for the draw waiting for it.
    #[test]
    fn a_pipeline_the_manifest_passes_over_is_made_if_a_draw_asks_meanwhile() {
        let p = pending("pixel", "warm");
        let warming = p.needs_blob_only(false);
        assert!(warming);
        let skip = super::super::manifest::warm_decision(super::super::manifest::Mode::On, warming, true, true)
            == super::super::manifest::Warm::Skip;
        assert!(skip);
        // A draw asks after the decision ([`ready`]).
        p.asked.store(3, Ordering::Relaxed);
        let made = warm_or_make(
            skip,
            || panic!("passed over undescribed"),
            || p.release_if_unasked(false),
            || Some("host pipeline"),
        );
        assert_eq!(made, Some(Some("host pipeline")));
        assert!(!p.warmed.load(Ordering::Relaxed), "not released");

        // Nothing asked: released, nothing made.
        let q = pending("pixel", "warm unasked");
        let made = warm_or_make(true, || panic!("undescribed"), || q.release_if_unasked(false), || -> Option<&str> {
            panic!("not made")
        });
        assert_eq!(made, None);
        assert!(q.warmed.load(Ordering::Relaxed));
        assert_eq!(q.queue_state.load(Ordering::Relaxed), NOT_QUEUED);

        // Passed over for its blob on disk without the manifest: the same.
        let r = pending("pixel", "on disk");
        let made = warm_or_make(
            false,
            || {
                r.asked.store(4, Ordering::Relaxed);
                (None, true)
            },
            || r.release_if_unasked(false),
            || Some("host pipeline"),
        );
        assert_eq!(made, Some(Some("host pipeline")));
        // Made or refused without being passed over: as described.
        assert_eq!(warm_or_make(false, || (Some(1), false), || panic!("no release"), || panic!("no remake")), Some(Some(1)));
        assert_eq!(warm_or_make(false, || (None::<u8>, false), || panic!("no release"), || panic!("no remake")), Some(None));
    }

    /// A pipeline passed over counts as passed over (and as skipped by the
    /// manifest, if it was) only once released: refused because a draw asked
    /// meanwhile, it is made after all and counted by neither.
    #[test]
    fn a_pipeline_passed_over_is_counted_only_once_released() {
        for (skip, released, expected) in [
            (true, true, (true, true)),
            (false, true, (true, false)),
            (true, false, (false, false)),
            (false, false, (false, false)),
        ] {
            assert_eq!(passed_over_counted(skip, released), expected, "skip={skip} released={released}");
        }
        // Refused, then made: `warm_or_make` returns what it made, so
        // `Pending::make` never reaches the count.
        let p = pending("pixel", "refused then made");
        p.asked.store(1, Ordering::Relaxed);
        assert_eq!(warm_or_make(true, || panic!("undescribed"), || p.release_if_unasked(false), || Some(1)), Some(Some(1)));
    }

    /// One kept resident (the world's load, `LARP_KEEP_WORLD_LOAD`, or any
    /// other reason) is not made only for its blob, so the manifest never
    /// passes it over unless the commit guard clears retention.
    #[test]
    fn a_kept_pipeline_is_never_passed_over_by_the_manifest() {
        use super::super::manifest::{Mode, Warm, warm_decision};
        let p = pending("pixel", "world load");
        p.world.store(true, Ordering::Relaxed);
        let kept = kept_under_commit_guard(p.world.load(Ordering::Relaxed), false);
        assert!(!p.needs_blob_only(kept));
        for mode in [Mode::Off, Mode::On, Mode::Verify] {
            assert_eq!(warm_decision(mode, p.needs_blob_only(kept), true, true), Warm::Normal, "{mode:?}");
        }
        let under_pressure = kept_under_commit_guard(p.world.load(Ordering::Relaxed), true);
        assert!(p.needs_blob_only(under_pressure));
        assert_eq!(warm_decision(Mode::On, p.needs_blob_only(under_pressure), true, true), Warm::Skip);
    }

    #[test]
    fn a_popped_pipeline_names_its_worker_until_it_is_done() {
        let mut queue = Queue::new();
        let [v, c] = [pending("vertex", "v"), pending("compute", "c")];
        for p in [&v, &c] {
            assert_eq!(queue.push(p, QUEUED), Some(true));
        }
        assert_eq!(v.maker.load(Ordering::Acquire), 0);
        let first = queue.pop(3).unwrap();
        assert!(Arc::ptr_eq(&first, &c));
        assert_eq!(c.maker.load(Ordering::Acquire), 4);
        assert_eq!(boost_target(c.maker.load(Ordering::Acquire), false), Some(3));
        {
            let _making = Making::new(&c.maker, worker_id(3));
        }
        assert_eq!(c.maker.load(Ordering::Acquire), 0);
        // Cleared on a panic out of `make` too.
        let second = queue.pop(0).unwrap();
        assert_eq!(second.maker.load(Ordering::Acquire), worker_id(0));
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _making = Making::new(&second.maker, worker_id(0));
            panic!("make failed");
        }));
        assert!(unwound.is_err());
        assert_eq!(v.maker.load(Ordering::Acquire), 0);
    }

    /// A worker that released its pipeline unasked ([`Pending::release_if_unasked`])
    /// can see it asked for, queued and taken by another worker before its
    /// own guard drops: the guard leaves the new worker's id, so a thread
    /// waiting for the pipeline raises the worker that makes it.
    #[test]
    fn a_departing_worker_clears_only_its_own_maker() {
        let mut queue = Queue::new();
        let p = pending("pixel", "released and taken again");
        assert_eq!(queue.push(&p, QUEUED), Some(true));
        let taken = queue.pop(2).unwrap();
        {
            let _making = Making::new(&taken.maker, worker_id(2));
            assert!(taken.release_if_unasked(false));
            taken.asked.store(5, Ordering::Relaxed);
            assert_eq!(queue.push(&taken, REQUESTED), Some(true));
            let again = queue.pop(5).unwrap();
            assert!(Arc::ptr_eq(&again, &taken));
        }
        assert_eq!(taken.maker.load(Ordering::Acquire), worker_id(5), "the successor's id is kept");
        assert_eq!(boost_target(taken.maker.load(Ordering::Acquire), false), Some(5));
        // The successor's own guard clears it.
        drop(Making::new(&taken.maker, worker_id(5)));
        assert_eq!(taken.maker.load(Ordering::Acquire), 0);
    }

    #[test]
    fn warm_bad_list_expires_with_fingerprint_and_skips_comments() {
        let k_stale = "a".repeat(32);
        let k_warm = "b".repeat(32);
        let k_no_reason = "c".repeat(32);
        let k_tab = "d".repeat(32);
        let k_fp_first = "e".repeat(32);
        let k_legacy = "f".repeat(32);
        let k_bare = "1".repeat(32);
        let k_bad_tag = "2".repeat(32);

        let warm_line = format_bad_entry(&k_warm, "8899aabbccddeeff", "hung for 180 s");
        assert_eq!(warm_line.split(' ').next(), Some(k_warm.as_str()));
        let stale_line = format_bad_entry(&k_stale, "0011223344556677", "exit code: 0xc0000005");
        let no_reason_line = format_bad_entry(&k_no_reason, "8899aabbccddeeff", "");
        assert_eq!(no_reason_line, format!("{k_no_reason} fp=8899aabbccddeeff"));

        let text = format!(
            "\n   \n# comment\n   # indented comment\n\
             {stale_line}\n\
             {warm_line}\n\
             {no_reason_line}\n\
             \t{k_tab}\tfp=8899aabbccddeeff\tended the compiler\n\
             8899aabbccddeeff {k_fp_first} legacy fp-first\n\
             {k_legacy} legacy crash\n\
             {k_bare}\n\
             manual-skip-key reason\n\
             {k_bad_tag} fp=nothex reason\n"
        );

        assert_eq!(
            parse_bad_keys(&text, "8899aabbccddeeff"),
            HashSet::from([
                k_warm,
                k_no_reason,
                k_tab,
                k_fp_first,
                k_legacy.clone(),
                k_bare.clone(),
                "manual-skip-key".to_owned(),
                k_bad_tag.clone(),
            ])
        );
        assert_eq!(
            parse_bad_keys(&text, "0011223344556677"),
            HashSet::from([
                k_stale,
                k_legacy.clone(),
                k_bare.clone(),
                "manual-skip-key".to_owned(),
                k_bad_tag.clone(),
            ])
        );
        assert_eq!(
            parse_bad_keys(&text, "ffffffffffffffff"),
            HashSet::from([k_legacy, k_bare, "manual-skip-key".to_owned(), k_bad_tag,])
        );
    }

    #[test]
    fn a_warm_bad_line_cut_off_mid_write_does_not_swallow_the_next() {
        let path = std::env::temp_dir().join(format!("larp-warm-bad-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let fp = "8899aabbccddeeff";
        let (cut, listed, after) = ("a".repeat(32), "b".repeat(32), "c".repeat(32));

        // The first line of a new file has nothing before it.
        append_line(&path, &format!("# {listed}")).unwrap();
        let first = std::fs::read_to_string(&path).unwrap();
        assert_eq!(first, format!("# {listed}\n"));

        // A comment cut off before its line's end, then two entries.
        std::fs::write(&path, format!("{first}# {cut} fp=8899")).unwrap();
        append_line(&path, &format_bad_entry(&listed, fp, "ended the compiler in a run")).unwrap();
        append_line(&path, &format_bad_entry(&after, fp, "ended the compiler in a run")).unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(parse_bad_keys(&text, fp), HashSet::from([listed, after]));
        assert_eq!(text.lines().count(), 4, "no empty line is left between entries: {text:?}");
    }

    #[test]
    #[ignore = "makes the host device (vendor and driver version): card tests only"]
    fn warm_fingerprint_is_stable_and_versioned() {
        let a = warm_fingerprint();
        let b = warm_fingerprint();
        assert_eq!(a.len(), 16);
        assert!(is_hex(&a, 16));
        assert_eq!(a, b);
    }

    #[test]
    fn dropped_frame_state_transitions_across_same_and_next_frame() {
        let b = Some(Duration::from_millis(8));

        // 1. A pipeline that finishes within its budgeted wait keeps `NO_DROPPED_FRAME`.
        let fast = pending("vertex", "v_fast");
        let mut waited = 0usize;
        assert_eq!(
            run_budgeted_wait(
                fast.lasting(),
                fast.base.is_some(),
                &fast.dropped_frame,
                10,
                b,
                false,
                |_| waited += 1,
                || true,
            ),
            BudgetedWait::Wait(Duration::from_millis(8))
        );
        assert_eq!(waited, 1);
        assert_eq!(fast.dropped_frame.load(Ordering::Acquire), NO_DROPPED_FRAME);

        // 2. First miss on frame 10 records `10`; same-frame repeat returns
        //    `SkipInFlight` without re-waiting; next frame escalates to
        //    `DefaultPath` (#335).
        let slow = pending("vertex", "v_slow");
        let mut wait_calls = 0usize;
        assert_eq!(
            run_budgeted_wait(
                slow.lasting(),
                slow.base.is_some(),
                &slow.dropped_frame,
                10,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::Wait(Duration::from_millis(8))
        );
        assert_eq!(wait_calls, 1);
        assert_eq!(slow.dropped_frame.load(Ordering::Acquire), 10);

        // Same-frame repeat skips immediately (0 us, wait_fn not called).
        assert_eq!(
            run_budgeted_wait(
                slow.lasting(),
                slow.base.is_some(),
                &slow.dropped_frame,
                10,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::SkipInFlight
        );
        assert_eq!(wait_calls, 1);

        // Strictly later frame escalates to DefaultPath (#335).
        assert_eq!(
            run_budgeted_wait(
                slow.lasting(),
                slow.base.is_some(),
                &slow.dropped_frame,
                11,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::DefaultPath
        );
        assert_eq!(wait_calls, 1);

        // 3. Frame 0 transitions cleanly out of `NO_DROPPED_FRAME` without
        //    sentinel collision: repeat on 0 skips, frame 1 escalates.
        let zero = pending("vertex", "v_zero");
        let mut zero_waits = 0usize;
        assert_eq!(
            run_budgeted_wait(
                zero.lasting(),
                zero.base.is_some(),
                &zero.dropped_frame,
                0,
                b,
                false,
                |_| zero_waits += 1,
                || false,
            ),
            BudgetedWait::Wait(Duration::from_millis(8))
        );
        assert_eq!(zero_waits, 1);
        assert_eq!(zero.dropped_frame.load(Ordering::Acquire), 0);
        assert_eq!(
            run_budgeted_wait(
                zero.lasting(),
                zero.base.is_some(),
                &zero.dropped_frame,
                0,
                b,
                false,
                |_| zero_waits += 1,
                || false,
            ),
            BudgetedWait::SkipInFlight
        );
        assert_eq!(
            run_budgeted_wait(
                zero.lasting(),
                zero.base.is_some(),
                &zero.dropped_frame,
                1,
                b,
                false,
                |_| zero_waits += 1,
                || false,
            ),
            BudgetedWait::DefaultPath
        );
        assert_eq!(zero_waits, 1);
    }

    #[test]
    fn out_of_order_budget_misses_preserve_latest_frame() {
        let b = Some(Duration::from_millis(8));

        // Scenario 1: later frame (12) drops first, then a delayed concurrent
        // miss from earlier frame (11) arrives second. The marker must keep 12
        // so repeats in frame 12 (and 11) still skip instead of escalating to
        // same-frame `DefaultPath`, while strictly later frame 13 retries.
        let p = pending("vertex", "v_race_12_11");
        record_budget_miss(&p.dropped_frame, 12);
        assert_eq!(p.dropped_frame.load(Ordering::Acquire), 12);
        record_budget_miss(&p.dropped_frame, 11);
        assert_eq!(p.dropped_frame.load(Ordering::Acquire), 12);

        let mut wait_calls = 0usize;
        assert_eq!(
            run_budgeted_wait(
                p.lasting(),
                p.base.is_some(),
                &p.dropped_frame,
                12,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::SkipInFlight
        );
        assert_eq!(
            run_budgeted_wait(
                p.lasting(),
                p.base.is_some(),
                &p.dropped_frame,
                11,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::SkipInFlight
        );
        assert_eq!(
            run_budgeted_wait(
                p.lasting(),
                p.base.is_some(),
                &p.dropped_frame,
                13,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::DefaultPath
        );
        assert_eq!(wait_calls, 0);

        // Scenario 2: frame 12 drops first, concurrent frame 13 drops next,
        // then a delayed frame 12 report arrives. The marker must advance to
        // and stay at 13 so frame 13 repeats still skip, while frame 14 retries.
        let q = pending("vertex", "v_race_12_13_12");
        record_budget_miss(&q.dropped_frame, 12);
        assert_eq!(q.dropped_frame.load(Ordering::Acquire), 12);
        record_budget_miss(&q.dropped_frame, 13);
        assert_eq!(q.dropped_frame.load(Ordering::Acquire), 13);
        record_budget_miss(&q.dropped_frame, 12);
        assert_eq!(q.dropped_frame.load(Ordering::Acquire), 13);

        assert_eq!(
            run_budgeted_wait(
                q.lasting(),
                q.base.is_some(),
                &q.dropped_frame,
                13,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::SkipInFlight
        );
        assert_eq!(
            run_budgeted_wait(
                q.lasting(),
                q.base.is_some(),
                &q.dropped_frame,
                12,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::SkipInFlight
        );
        assert_eq!(
            run_budgeted_wait(
                q.lasting(),
                q.base.is_some(),
                &q.dropped_frame,
                14,
                b,
                false,
                |_| wait_calls += 1,
                || false,
            ),
            BudgetedWait::DefaultPath
        );
        assert_eq!(wait_calls, 0);
    }

    #[test]
    fn peek_returns_none_without_side_effects_on_cold_pipeline() {
        let p = pending("vertex", "v_cold");
        assert!(peek(&p).is_none());
        assert_eq!(p.asked.load(Ordering::Relaxed), u64::MAX);
        assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert_eq!(p.dropped_frame.load(Ordering::Relaxed), u64::MAX);
    }

    #[test]
    fn frame_budget_exhausts_within_frame_and_resets_next_frame() {
        let spent: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
        let budget = Duration::from_millis(8);
        let mut ran = 0usize;

        // First caller sleeps past the budget, exhausting frame 100.
        run_with_frame_budget(&spent, budget, 100, |left| {
            assert_eq!(left, budget);
            ran += 1;
            std::thread::sleep(Duration::from_millis(12));
        });
        assert_eq!(ran, 1);

        // Second caller in the same frame sees zero remaining budget and skips closure.
        run_with_frame_budget(&spent, budget, 100, |_| {
            ran += 1;
        });
        assert_eq!(ran, 1);

        // Concurrent caller while budget is held by another thread also skips immediately.
        {
            let mut guard = spent.lock().unwrap();
            *guard = (Some(101), budget);
        }
        run_with_frame_budget(&spent, budget, 101, |_| {
            ran += 1;
        });
        assert_eq!(ran, 1);

        // Next frame resets the shared budget cleanly.
        run_with_frame_budget(&spent, budget, 102, |left| {
            assert_eq!(left, budget);
            ran += 1;
        });
        assert_eq!(ran, 2);
    }
}

#[cfg(test)]
mod leave_out_tests {
    use super::parse_leave_out;

    #[test]
    fn parses_prefixed_and_unprefixed_hashes_case_insensitively() {
        let (hashes, invalid) = parse_leave_out(Some(
            " 0xC10E7D95D8266D2A, 0X43FC2AF1F70920F1, c10e7d95d8266d2a, ",
        ));
        assert_eq!(hashes, [
            "c10e7d95d8266d2a",
            "43fc2af1f70920f1",
        ]);
        assert!(invalid.is_empty());
    }

    #[test]
    fn reports_non_hash_tokens_and_ignores_empty_entries() {
        let (hashes, invalid) = parse_leave_out(Some(" , all,not-a-hash,0x,1234, "));
        assert!(hashes.is_empty());
        assert_eq!(invalid, ["all", "not-a-hash", "0x", "1234"]);
        assert_eq!(parse_leave_out(None), (Vec::new(), Vec::new()));
        assert_eq!(parse_leave_out(Some(" , ")), (Vec::new(), Vec::new()));
    }
}

#[cfg(test)]
mod warm_first_tests {
    //! COMPILE-SPEED-1: `LARP_WARM_FIRST`.
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn warm_first_parses() {
        assert_eq!(
            parse_warm_first(None),
            Some(WarmFirst::Off),
            "unset: off (WARMFIRST 21 Dec), the menu holds until every known pipeline is made"
        );
        for off in [Some(""), Some("0"), Some(" off "), Some("FALSE"), Some("no")] {
            assert_eq!(parse_warm_first(off), Some(WarmFirst::Off), "{off:?}");
        }
        for drawn in ["1", "on", "drawn", "Drawn", "yes", "true"] {
            assert_eq!(parse_warm_first(Some(drawn)), Some(WarmFirst::Drawn), "{drawn}");
        }
        assert_eq!(parse_warm_first(Some("lazy")), Some(WarmFirst::Lazy));
        assert_eq!(parse_warm_first(Some("maybe")), None);
    }

    /// Off (or on without the watchdog heartbeat): every gate waits for every
    /// queued pipeline, as before. On: the hold and the render phases wait for
    /// the first set; after the hold the progress line follows the whole queue.
    #[test]
    fn the_gates_wait_for_every_pipeline_unless_the_switch_acts() {
        for gate in [false, true] {
            for (waiting, first) in [(0, 0), (7, 0), (7, 3), (0, 3)] {
                assert_eq!(held_left_of(false, gate, waiting, first), waiting);
            }
        }
        assert_eq!(held_left_of(true, true, 105_000, 0), 0, "the hold ends on the first set");
        assert_eq!(held_left_of(true, true, 105_000, 12), 12);
        assert_eq!(held_left_of(true, false, 105_000, 0), 105_000, "after the hold: the whole queue");
        assert_eq!(held_left(WarmFirst::Off, true, 9, 0), 9);
    }

    #[test]
    fn a_compute_pipeline_is_first_if_dispatched_before_or_with_no_list() {
        let none = HashSet::new();
        assert!(compute_first("c1", &none), "no list yet: every compute pipeline");
        let listed: HashSet<String> = ["c1".to_owned()].into();
        assert!(compute_first("c1", &listed));
        assert!(!compute_first("c2", &listed), "never dispatched: made behind the world");
        let keys = dispatched_keys(b"0123456789abcdef0123456789abcdef\nshort\n0123456789abcdef0123456789abcdeF\n0123456789ab");
        assert_eq!(keys.len(), 2, "whole keys only, a torn last line left out: {keys:?}");
    }

    #[test]
    fn the_first_set_is_compute_drawn_and_variants_of_drawn() {
        let drawn: HashSet<String> = ["a".to_owned(), "q-of-c".to_owned()].into();
        assert!(first_of(true, "x", None, &drawn), "every compute pipeline");
        assert!(first_of(false, "a", None, &drawn), "a drawn graphics pipeline");
        assert!(first_of(false, "q-of-a", Some("a"), &drawn), "the quad mask variant of a drawn one");
        assert!(first_of(false, "q-of-c", Some("c"), &drawn), "a drawn quad mask variant");
        assert!(!first_of(false, "b", None, &drawn), "a graphics pipeline never drawn");
        assert!(!first_of(false, "q-of-b", Some("b"), &drawn));
    }

    /// The picture: a draw whose quad mask variant the old hold would have made
    /// (it was queued) waits for it under the switch, never draws whole with its
    /// base; one the old hold would not have made is as before.
    fn picture_exact(variant_waits: impl Fn(WarmFirst, bool) -> bool) {
        for mode in [WarmFirst::Drawn, WarmFirst::Lazy] {
            assert!(variant_waits(mode, true), "{mode:?}: a variant the old hold made must be waited for");
        }
        assert!(!variant_waits(WarmFirst::Off, true), "off: as before");
        assert!(!variant_waits(WarmFirst::Off, false), "off: as before");
    }

    #[test]
    fn a_variant_the_old_hold_made_is_waited_for() {
        picture_exact(warm_first_variant_waits);
        assert!(warm_first_variant_waits(WarmFirst::Lazy, false), "lazy: every variant");
    }

    /// Must fail: a planted rule that lets a variant draw whole with its base
    /// while the old hold would have had it made is caught.
    #[test]
    #[should_panic(expected = "must be waited for")]
    fn a_planted_variant_skip_is_caught() {
        picture_exact(|_, _| false);
    }
}

#[cfg(test)]
mod pipeline_fastpaths_tests {
    use super::{DoneWaiter, notify_done_in};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::time::Duration;

    #[test]
    fn pipeline_fastpaths_skip_the_lock_with_no_waiter_and_never_miss_one() {
        // With no waiter the notify does not take the lock (held here: it would block).
        let waiters = AtomicUsize::new(0);
        let done = (Mutex::new(()), Condvar::new());
        let held = done.0.lock().unwrap();
        notify_done_in(&waiters, &done, true);
        drop(held);
        // Off, a guard counts nothing.
        {
            let _w = DoneWaiter::enter_in(&waiters, false);
            assert_eq!(waiters.load(Ordering::SeqCst), 0);
        }
        // A waiter is never left asleep: many rounds of a maker racing one waiter, each wait
        // bounded by 2 s (a lost wake-up shows as a round that took the whole bound).
        for round in 0..200 {
            let waiters = Arc::new(AtomicUsize::new(0));
            let done = Arc::new((Mutex::new(()), Condvar::new()));
            let made = Arc::new(OnceLock::<()>::new());
            let (w2, d2, m2) = (waiters.clone(), done.clone(), made.clone());
            let maker = std::thread::spawn(move || {
                let _ = m2.set(());
                notify_done_in(&w2, &d2, true);
            });
            let began = std::time::Instant::now();
            {
                let _w = DoneWaiter::enter_in(&waiters, true);
                let (lock, cond) = &*done;
                let mut held = lock.lock().unwrap();
                while made.get().is_none() {
                    let (h, timeout) = cond.wait_timeout(held, Duration::from_secs(2)).unwrap();
                    held = h;
                    assert!(!timeout.timed_out() || made.get().is_some(), "round {round}: woken by nobody");
                }
            }
            maker.join().unwrap();
            assert!(began.elapsed() < Duration::from_secs(2), "round {round}: a lost wake-up");
            assert_eq!(waiters.load(Ordering::SeqCst), 0);
        }
        // Must fail: a notify that skipped with a waiter counted would leave it to the timeout.
        let waiters = AtomicUsize::new(1);
        let done = (Mutex::new(()), Condvar::new());
        let held = done.0.lock().unwrap();
        let skipped = waiters.load(Ordering::SeqCst) == 0;
        drop(held);
        assert!(!skipped, "a waiter counted is woken");
    }
}

/// PERF/LOWS-1: the opt-in switches' parsing and their off paths, without a device.
#[cfg(test)]
mod lows_tests {
    use super::*;
    use std::ffi::OsStr;

    /// The shared opt-in reading: `1`/`on` (any case, cmd's padding) on; unset, empty, `0`,
    /// `off` off; anything else (warned) off, the default. Must fail: the generic switch
    /// reader (`larp_core::switch::on`) reads a typo as on, this one does not.
    #[test]
    fn lows_switches_are_opt_in_and_a_typo_is_off() {
        let on = |v: Option<&str>| lows_opt_in("LARP_TEST_LOWS", v.map(OsStr::new));
        for v in [None, Some(""), Some(" "), Some("0"), Some("off"), Some("OFF "), Some("yes"), Some("2"), Some("true")] {
            assert!(!on(v), "{v:?}");
        }
        for v in ["1", "on", " ON\r\n", "1 "] {
            assert!(on(Some(v)), "{v:?}");
        }
        assert_ne!(larp_core::switch::on_value("LARP_TEST_LOWS", Some("yes")), on(Some("yes")));
    }

    /// `LARP_PREWARM_EFFECT_QUADS` unset (the test process): on (the default since 21 Dec), an
    /// effect-like state is marked and another is not; the default state is no effect.
    #[test]
    fn effect_marking_is_on_when_unset() {
        if std::env::var_os("LARP_PREWARM_EFFECT_QUADS").is_some() || PHASES_DONE.load(Ordering::Relaxed) {
            return;
        }
        assert!(effect_prewarm());
        assert!(effect_mark(|| true));
        assert!(!effect_mark(|| false));
        let on = |v: Option<&str>| lows_on_unless_off("LARP_TEST_LOWS", v.map(std::ffi::OsStr::new));
        assert!(on(None) && on(Some("1")) && on(Some("")) && on(Some("maybe")));
        assert!(!on(Some("0")) && !on(Some(" OFF ")));
        let p = Pending::new(Vec::new(), Some(Arc::new(GraphicsState::default())));
        assert!(!p.effect);
        assert!(effect_room(), "nothing kept, room for all");
    }

    /// `LARP_PIPELINE_PREBIND` unset: on (the default since 21 Dec). The binding's bound: it goes
    /// on until every resident one is bound or the time budget is spent. Must fail: at the
    /// budget, or with all bound, it stops.
    #[test]
    fn prebind_is_on_unset_and_bounded_by_count_and_time() {
        if std::env::var_os("LARP_PIPELINE_PREBIND").is_none() {
            assert!(prebind::on());
        }
        let zero = Duration::ZERO;
        assert!(prebind::goes_on(0, 3, zero));
        assert!(prebind::goes_on(2, 3, prebind::BUDGET - Duration::from_millis(1)));
        assert!(!prebind::goes_on(3, 3, zero), "all bound");
        assert!(!prebind::goes_on(0, 0, zero), "nothing resident");
        assert!(!prebind::goes_on(1, 3, prebind::BUDGET), "budget spent");
        assert!(prebind::CHUNK >= 1);
    }

    /// `LARP_PSO_MEMORY_LIMIT`'s rule: all workers from 3.5 GiB free, half below 3 GiB (at
    /// least two), two below 1 GiB, back to half from 1.5 GiB; every step up needs 512 MiB
    /// more than the step down. Must fail: a rule without hysteresis would go back to all at
    /// 3.1 GiB after dropping to half at 2.9; this one does not.
    #[test]
    fn the_memory_limit_follows_free_memory_with_hysteresis() {
        use memlimit::{Tier, limit, tier_after};
        const G: u64 = 1 << 30;
        const M: u64 = 1 << 20;
        let walk = |start: Tier, frees: &[u64]| {
            frees.iter().scan(start, |t, &f| {
                *t = tier_after(*t, f);
                Some(*t)
            }).collect::<Vec<_>>()
        };
        // Plenty, then down through both marks, and back up through both resumes.
        let frees = [8 * G, 3 * G, 3 * G - M, 3 * G + 100 * M, 3 * G + 511 * M, 3 * G + 512 * M, G - M, G + 200 * M,
            G + 512 * M, 2 * G, 3 * G + 512 * M];
        assert_eq!(
            walk(Tier::All, &frees),
            [Tier::All, Tier::All, Tier::Half, Tier::Half, Tier::Half, Tier::All, Tier::Two, Tier::Two, Tier::Half,
                Tier::Half, Tier::All]
        );
        // Straight from plenty to under 1 GiB, and from two straight back to all.
        assert_eq!(tier_after(Tier::All, 512 * M), Tier::Two);
        assert_eq!(tier_after(Tier::Two, 16 * G), Tier::All);
        // Planted must-fail: a rule with no hysteresis.
        let flat = |f: u64| if f < G { Tier::Two } else if f < 3 * G { Tier::Half } else { Tier::All };
        let near = 3 * G + 100 * M;
        assert_ne!(flat(near), tier_after(Tier::Half, near), "the hysteresis keeps half at 3.1 GiB");
        // How many build: all, half (at least two, never more than there are), two.
        assert_eq!(limit(Tier::All, 16), 16);
        assert_eq!(limit(Tier::Half, 16), 8);
        assert_eq!(limit(Tier::Half, 3), 2);
        assert_eq!(limit(Tier::Half, 1), 1);
        assert_eq!(limit(Tier::Two, 16), 2);
        assert_eq!(limit(Tier::Two, 1), 1);
        assert_eq!(limit(Tier::All, 0), 0);
    }

    /// `LARP_PSO_MEMORY_LIMIT` unset: off, and the tier stays at all (nothing read it), so
    /// every worker is admitted.
    #[test]
    fn the_memory_limit_is_off_unset() {
        if std::env::var_os("LARP_PSO_MEMORY_LIMIT").is_some() {
            return;
        }
        assert!(!memlimit::on());
        assert!((0..24).all(|i| memlimit::admits(i, 24)));
    }

    /// A worker the limit leaves out takes an asked-for pipeline and nothing else.
    #[test]
    fn a_limited_worker_takes_only_asked_for_pipelines() {
        let mut q = Queue::new();
        let queued = Arc::new(Pending::new(Vec::new(), None));
        queued.queue_state.store(QUEUED, Ordering::Relaxed);
        q.queued.push_back(queued.clone());
        assert!(q.pop_requested_only(0).is_none(), "a queued, unasked one is left");
        assert_eq!(queued.queue_state.load(Ordering::Relaxed), QUEUED);
        let asked = Arc::new(Pending::new(Vec::new(), None));
        asked.queue_state.store(REQUESTED, Ordering::Relaxed);
        q.requested.push_back(asked.clone());
        let got = q.pop_requested_only(0).expect("the asked-for one");
        assert!(Arc::ptr_eq(&got, &asked));
        assert_eq!(asked.queue_state.load(Ordering::Relaxed), MAKING);
    }
}
