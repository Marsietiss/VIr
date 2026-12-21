//! The switches of the translator changes ported from public forks (FORK-SCOUT-3, all
//! GPL-3.0-or-later; each names its author and commit). Every one is off unless set to an on
//! word, changes the translated code, and is therefore in [`crate::SWITCHES`] (the shader
//! cache keys on it); set to an off word it is keyed as unset ([`crate::key_value`]).

/// An on word (`1`, `on`, `true`, `yes`, any case) in `name`; unset or anything else is off.
fn on_word(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| ["1", "on", "true", "yes"].iter().any(|w| v.trim().eq_ignore_ascii_case(w)))
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`smem_vec`], whatever the environment says.
    pub(crate) static TEST_SMEM_VEC: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: the wide loads [`smem_vec`] made read their first dword
    /// only (the other dwords zero): the planted error its tests must catch.
    pub(crate) static TEST_SMEM_VEC_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `LARP_SMEM_VEC`: the dwords of a scalar load of several (`s_buffer_load_dwordx2` to
/// `x16` from a buffer view, a buffer picked from the view heap or a table's constants at
/// an offset the code computes, and `global_load_dwordx2` to `x4` from a root view) are
/// read by raw loads of up to four dwords, not by one load, one offset sum, one shift and
/// one clamp per dword (`lower/wide.rs` says where that is the same read). On NVIDIA hosts
/// only, as `LARP_CUT_SMEM` is, which reads the rows at offsets fixed in the code and goes
/// first where both are on. Ported from sozialamt's `LARP_SMEM_VEC` (dilih PR #354, head
/// 0923a611, in RicerBoy/DropItLikeItsHot fc49d612), which is on by default there and acts
/// on every host; here it is OFF unless set to an on word.
pub fn smem_vec() -> bool {
    smem_vec_raw() && lets()
}

/// [`smem_vec`] as the run set it, whichever program is translated ([`lets`]).
fn smem_vec_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_SMEM_VEC.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_SMEM_VEC"))
}

/// Tests: whether [`smem_vec`]'s wide loads are the planted wrong ones.
#[cfg(test)]
pub(crate) fn smem_vec_planted() -> bool {
    TEST_SMEM_VEC_PLANT.get()
}

/// Tests: runs `f` with [`smem_vec`] set as given on this thread (`plant`: the wrong form).
#[cfg(test)]
pub(crate) fn with_smem_vec<R>(on: bool, plant: bool, f: impl FnOnce() -> R) -> R {
    let was = (TEST_SMEM_VEC.replace(Some(on)), TEST_SMEM_VEC_PLANT.replace(plant));
    let r = f();
    TEST_SMEM_VEC.set(was.0);
    TEST_SMEM_VEC_PLANT.set(was.1);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`first_lane_select`], whatever the environment says.
    pub(crate) static TEST_FIRST_LANE_SELECT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: the one select takes the upper half's lane whenever that
    /// half has one (the lower half's lane is not asked): the planted error.
    pub(crate) static TEST_FIRST_LANE_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `LARP_FIRST_LANE_SELECT`: `v_readfirstlane_b32` of a console wave64 run as two host
/// waves picks between the two halves' first lanes with one select on one condition
/// (`upper has a lane && lower has none ? upper : lower`) instead of the nested
/// `lower has ? lower : (upper has ? upper : lower)`. The same truth table. On an RTX 5070
/// Ti (driver 610.88) the nested form gave the upper half's value where neither half has a
/// lane in EXEC (the console reads lane 0), 20 of 20 runs, although the DXIL is correct
/// (vanya890, upstream larpcity/larp ca056094, #5912; GPL-3.0-or-later; there it replaces
/// the nested form outright). Here OFF unless set to an on word, because it translates the
/// programs with such a read again; not yet run on the RTX 5080.
pub fn first_lane_select() -> bool {
    first_lane_select_raw() && lets()
}

/// [`first_lane_select`] as the run set it, whichever program is translated ([`lets`]).
fn first_lane_select_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FIRST_LANE_SELECT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_FIRST_LANE_SELECT"))
}

/// Tests: whether [`first_lane_select`]'s select is the planted wrong one.
#[cfg(test)]
pub(crate) fn first_lane_planted() -> bool {
    TEST_FIRST_LANE_PLANT.get()
}

/// Tests: runs `f` with [`first_lane_select`] set as given on this thread (`plant`: the
/// wrong form).
#[cfg(test)]
pub(crate) fn with_first_lane_select<R>(on: bool, plant: bool, f: impl FnOnce() -> R) -> R {
    let was = (TEST_FIRST_LANE_SELECT.replace(Some(on)), TEST_FIRST_LANE_PLANT.replace(plant));
    let r = f();
    TEST_FIRST_LANE_SELECT.set(was.0);
    TEST_FIRST_LANE_PLANT.set(was.1);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`vodka_passes`], whatever the environment says.
    pub(crate) static TEST_VODKA_PASSES: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: the passes of [`vodka_passes`] (their bits) that run their
    /// planted wrong form (`bitcode/opt/vodka.rs` says which): the errors its tests must catch.
    pub(crate) static TEST_VODKA_PLANT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// A pass of [`vodka_passes`]: a raw read of more dwords than are used reads up to the last
/// used one (vodka's `narrow_raw_loads`; the bit dilih 1.4.1 gives it).
pub const VODKA_NARROW: u32 = 1 << 17;
/// A pass of [`vodka_passes`]: a two-armed branch whose arms hold a few instructions without
/// an effect runs them above and selects at the join (vodka's `fold_simple_diamonds`).
pub const VODKA_DIAMONDS: u32 = 1 << 19;
/// A pass of [`vodka_passes`]: selects of selects under two conditions are one select under
/// both, and what both sides of a select share comes out of it (vodka's
/// `simplify_select_trees`).
pub const VODKA_SELECT_TREES: u32 = 1 << 21;
/// Tests: what plants the wrong form of each rule of [`VODKA_SELECT_TREES`] alone
/// (`bitcode/opt/vodka.rs` numbers them 1 to 5). Not passes: no switch can name them.
pub(crate) const SELECT_TREE_RULES: [u32; 5] = [VODKA_SELECT_TREES, 1, 1 << 1, 1 << 2, 1 << 3];
/// Every pass [`vodka_passes`] can name here.
pub const VODKA_ALL: u32 = VODKA_NARROW | VODKA_DIAMONDS | VODKA_SELECT_TREES;

/// What `LARP_VODKA_PASSES` set to `v` asks for: an on word, every pass ported
/// ([`VODKA_ALL`]); a number (decimal or `0x` hex), those of its bits that are passes here;
/// anything else, none.
fn vodka_word(v: &str) -> u32 {
    let v = v.trim();
    if ["1", "on", "true", "yes", "all"].iter().any(|w| v.eq_ignore_ascii_case(w)) {
        return VODKA_ALL;
    }
    let n = match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        Some(hex) => u32::from_str_radix(hex, 16),
        None => v.parse::<u32>(),
    };
    n.unwrap_or(0) & VODKA_ALL
}

/// `LARP_VODKA_PASSES`: the clean-up passes over the translated module ported from vodka
/// 0.6.1 (skuza-oss/vodka a3afc7a, GPL-3.0-or-later) by way of dilih 1.4.1
/// (RicerBoy/DropItLikeItsHot b01eee1d2), as bits: [`VODKA_NARROW`], [`VODKA_DIAMONDS`],
/// [`VODKA_SELECT_TREES`] (`bitcode/opt/vodka.rs`, which also says which of dilih's eleven
/// are not here and why). On by default there; here 0 (none) unless set.
pub fn vodka_passes() -> u32 {
    #[cfg(test)]
    if let Some(bits) = TEST_VODKA_PASSES.get() {
        return if lets() { bits } else { 0 };
    }
    if vodka_for(super::by_hash::current_hash(), current_stage()) {
        return VODKA_FOR_PASSES | if lets() { vodka_passes_raw() } else { 0 };
    }
    if lets() { vodka_passes_raw() } else { 0 }
}

/// What `LARP_VODKA_FOR` gives the programs it names: the select trees, the one pass that made
/// them faster, and whose own planted fault the card check catches in them.
pub const VODKA_FOR_PASSES: u32 = VODKA_SELECT_TREES;

/// `LARP_VODKA_FOR` (DRAW-TIME-1): the programs that take [`VODKA_FOR_PASSES`] of [`vodka_passes`]
/// whatever `LARP_VODKA_PASSES` and `LARP_XLATE_SCOPE` say, as `LARP_VIEW_BASES` names its own
/// (stages and hash prefixes, or an on word). Only their keys change (`by_hash::vodka_keyed`).
pub(super) fn vodka_for(h: u64, stage: Option<crate::HwStage>) -> bool {
    use super::xcost::Names;
    #[cfg(test)]
    if let Some(v) = TEST_VODKA_FOR.with_borrow(|t| t.clone()) {
        return Names::of(v.as_deref()).says(h, stage);
    }
    static NAMES: std::sync::OnceLock<Names> = std::sync::OnceLock::new();
    NAMES.get_or_init(|| Names::of(std::env::var("LARP_VODKA_FOR").ok().as_deref())).says(h, stage)
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: `LARP_VODKA_FOR`, whatever the environment says.
    static TEST_VODKA_FOR: std::cell::RefCell<Option<Option<String>>> = const { std::cell::RefCell::new(None) };
}

/// Tests: runs `f` with `LARP_VODKA_FOR` set to `value` on this thread.
#[cfg(test)]
pub(crate) fn with_vodka_for<R>(value: Option<&str>, f: impl FnOnce() -> R) -> R {
    let was = TEST_VODKA_FOR.replace(Some(value.map(str::to_owned)));
    let r = f();
    TEST_VODKA_FOR.replace(was);
    r
}

/// Tests: runs `f` with the planted wrong form of the passes `plant` (their bits) on this thread.
#[cfg(test)]
pub(crate) fn with_vodka_plant<R>(plant: u32, f: impl FnOnce() -> R) -> R {
    let was = TEST_VODKA_PLANT.replace(plant);
    let r = f();
    TEST_VODKA_PLANT.set(was);
    r
}

/// The programs `LARP_VODKA_FOR` names that were emitted since the start (distinct).
static VODKA_FOR_SEEN: std::sync::Mutex<Option<std::collections::HashSet<u64>>> = std::sync::Mutex::new(None);

/// How many programs `LARP_VODKA_FOR` names were translated so far: its positive control.
pub fn vodka_for_count() -> usize {
    VODKA_FOR_SEEN.lock().map_or(0, |s| s.as_ref().map_or(0, |s| s.len()))
}

/// [`vodka_passes`] as the run set it, whichever program is translated ([`lets`]).
fn vodka_passes_raw() -> u32 {
    #[cfg(test)]
    if let Some(bits) = TEST_VODKA_PASSES.get() {
        return bits;
    }
    static BITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BITS.get_or_init(|| std::env::var("LARP_VODKA_PASSES").map_or(0, |v| vodka_word(&v)))
}

/// Whether `bitcode/opt/vodka.rs`'s code runs for every program (`LARP_VODKA_PASSES`
/// without `LARP_XLATE_SCOPE`), for [`crate::switched_sources`]: under a scope the file is in
/// the keys of the programs in scope instead ([`scope_key`]), whichever thread asks first.
pub fn vodka_code_runs() -> bool {
    vodka_passes_raw() != 0 && !scope_active()
}

/// Tests: the passes of [`vodka_passes`] that run their planted wrong form.
#[cfg(test)]
pub(crate) fn vodka_planted() -> u32 {
    TEST_VODKA_PLANT.get()
}

/// Tests: runs `f` with [`vodka_passes`] as given on this thread (`plant`: the passes that
/// run their wrong form).
#[cfg(test)]
pub(crate) fn with_vodka_passes<R>(bits: u32, plant: u32, f: impl FnOnce() -> R) -> R {
    let was = (TEST_VODKA_PASSES.replace(Some(bits)), TEST_VODKA_PLANT.replace(plant));
    let r = f();
    TEST_VODKA_PASSES.set(was.0);
    TEST_VODKA_PLANT.set(was.1);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`fma_split`], whatever the environment says.
    pub(crate) static TEST_FMA_SPLIT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: the split form leaves the addend out (the product alone):
    /// the planted error.
    pub(crate) static TEST_FMA_SPLIT_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `LARP_FMA_SPLIT`: the console's fused f32 multiply-adds (`v_fma_f32`, `v_fmaak_f32`,
/// `v_fmamk_f32`, `v_fmac_f32`) are a multiply then an add, each rounded (no fast-math
/// flags, so the host compiler keeps them apart), instead of DXIL `FMad`, which a driver
/// may or may not fuse. Neither is the console's one rounding; `FMad` is it only where the
/// driver fuses. From the bandaid larp fork by way of dilih 1.4.1 (RicerBoy/DropItLikeItsHot
/// b01eee1d2, `emit/levers.rs` `fused`; GPL-3.0), which found a tiled shadow pass that
/// rebuilds a normal from a difference of near-equal fused products wrong under `FMad` on
/// NVIDIA (sunlit faces shadowed in 16 x 16 blocks). On by default there; here OFF unless
/// set to an on word: it changes the last bit of every such sum (a picture change).
/// `v_mad_*` / `v_mac_*` are a multiply and an add already; f16 and f64 multiply-adds keep
/// `FMad`.
pub fn fma_split() -> bool {
    fma_split_raw() && lets()
}

/// [`fma_split`] as the run set it, whichever program is translated ([`lets`]).
fn fma_split_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FMA_SPLIT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_FMA_SPLIT"))
}

/// Tests: whether [`fma_split`]'s form is the planted wrong one.
#[cfg(test)]
pub(crate) fn fma_split_planted() -> bool {
    TEST_FMA_SPLIT_PLANT.get()
}

/// Tests: runs `f` with [`fma_split`] set as given on this thread (`plant`: the wrong form).
#[cfg(test)]
pub(crate) fn with_fma_split<R>(on: bool, plant: bool, f: impl FnOnce() -> R) -> R {
    let was = (TEST_FMA_SPLIT.replace(Some(on)), TEST_FMA_SPLIT_PLANT.replace(plant));
    let r = f();
    TEST_FMA_SPLIT.set(was.0);
    TEST_FMA_SPLIT_PLANT.set(was.1);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`fma_precise`], whatever the environment says.
    pub(crate) static TEST_FMA_PRECISE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: the console's fused multiply-adds are a multiply then an
    /// add under [`fma_precise`] (two roundings): the planted error.
    pub(crate) static TEST_FMA_PRECISE_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `LARP_FMA_PRECISE` (TRANSLATOR-GAPS, asked for by RT-SHIMMER-2): the multiply-adds of a
/// translation say which kind they are. The console fuses `v_fma_f32`, `v_fmaak_f32`,
/// `v_fmamk_f32`, `v_fmac_f32`, `v_div_fmas_f32` and `v_fma_mix_f32` (one rounding) and does
/// not fuse `v_mad_f32`, `v_madak_f32`, `v_madmk_f32`, `v_mac_f32` and the legacy forms (the
/// product rounded, then the sum). A translation writes the first kind as DXIL `FMad`
/// without a mark, which leaves the driver free to fuse or split each place as it likes.
/// With the switch every `FMad` of the module carries `!dx.precise !{i32 1}`, as DXC writes
/// a precise `mad`: D3D then asks the driver to treat all of them alike (fused, where the
/// card fuses a marked one: a device test says which). The second kind is a multiply and
/// an add without fast-math flags already, which is the precise form of a binary operation;
/// with `LARP_FAST_FP` the switch keeps that pair without flags.
///
/// The console's fused f16 multiply-adds (`v_fma_f16`, `v_fmac_f16`, `v_pk_fma_f16`) are an
/// f32 `FMad` narrowed, which rounds twice (f32, then f16: off by one where the f32 sum
/// lands on a tie between two halves). With the switch and native halves
/// (`LARP_F16_NATIVE=1` or `LARP_FP16_FULL=1`; to nearest even, no output modifier or clamp) each is one half
/// `FMad`, marked: one rounding where the card fuses a marked half `FMad`. A NaN's bits are
/// then the host's. Elsewhere they keep the f32 form.
///
/// The other `FMad` a module holds are marked with them (the mark is the module's): the
/// f16 multiply-adds left in f32 (their product is exact there, so fused or not is one
/// value; `v_fma_mixlo_f16` and `v_fma_mixhi_f16` among them), the input interpolation and
/// `LARP_CUT_NORM`'s quotient (exact either way by its own test).
/// With `LARP_FMA_SPLIT` also on, the console's fused f32 multiply-adds are split (that
/// switch wins) and only the others are marked.
pub fn fma_precise() -> bool {
    fma_precise_raw() && lets()
}

/// [`fma_precise`] as the run set it, whichever program is translated ([`lets`]).
fn fma_precise_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FMA_PRECISE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_FMA_PRECISE"))
}

/// The `FMad` lowered under [`fma_precise`] so far, in every program translated
/// (`LARP_FMA_PRECISE`'s positive control: 0 with the switch on means no program with a
/// fused multiply-add was translated in this run).
static FMA_PRECISE_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One more `FMad` lowered under [`fma_precise`].
pub(super) fn fma_precise_made() {
    FMA_PRECISE_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The `FMad` lowered under [`fma_precise`] so far ([`fma_precise_made`]).
pub fn fma_precise_count() -> u64 {
    FMA_PRECISE_MADE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the run set `LARP_FMA_PRECISE`, and `LARP_FMA_SPLIT` with it (for the log;
/// [`fma_precise`] is per program).
pub fn fma_precise_set() -> (bool, bool) {
    (fma_precise_raw(), fma_split_raw())
}

#[cfg(test)]
thread_local! {
    /// Tests: the console's f16 and mixed multiply-adds lowered on this thread, by kind
    /// ([`HALF_FMA_KINDS`]).
    static HALF_FMA_SITES: std::cell::Cell<[u32; 8]> = const { std::cell::Cell::new([0; 8]) };
}

/// Tests: the kinds [`half_fma_site`] counts. The first six are `v_fma_f16`, `v_fmac_f16`
/// and the halves' `v_pk_fma_f16` by the rounding mode and modifiers they are lowered
/// under (the first is what [`fma_precise`] makes a half `FMad` with native halves); then
/// `v_fma_mixlo_f16` / `v_fma_mixhi_f16` by their sources, and `v_fma_mix_f32`.
#[cfg(test)]
pub(crate) const HALF_FMA_KINDS: [&str; 8] = [
    "nearest_plain",
    "nearest_clamp",
    "nearest_omod",
    "toward_zero",
    "other_mode",
    "mix16_all_f16",
    "mix16_some_f32",
    "mix_f32",
];

/// Tests: one more multiply-add of kind `kind` ([`HALF_FMA_KINDS`]) lowered.
#[cfg(test)]
pub(crate) fn half_fma_site(kind: usize) {
    let mut n = HALF_FMA_SITES.get();
    n[kind] += 1;
    HALF_FMA_SITES.set(n);
}

/// Tests: the multiply-adds lowered on this thread since the last call, by kind.
#[cfg(test)]
pub(crate) fn take_half_fma_sites() -> [u32; 8] {
    HALF_FMA_SITES.replace([0; 8])
}

/// Tests: whether [`fma_precise`]'s form is the planted wrong one.
#[cfg(test)]
pub(crate) fn fma_precise_planted() -> bool {
    TEST_FMA_PRECISE_PLANT.get()
}

/// Tests: runs `f` with [`fma_precise`] set as given on this thread (`plant`: the wrong
/// form).
#[cfg(test)]
pub(crate) fn with_fma_precise<R>(on: bool, plant: bool, f: impl FnOnce() -> R) -> R {
    let was = (TEST_FMA_PRECISE.replace(Some(on)), TEST_FMA_PRECISE_PLANT.replace(plant));
    let r = f();
    TEST_FMA_PRECISE.set(was.0);
    TEST_FMA_PRECISE_PLANT.set(was.1);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`lane_exact`], whatever the environment says.
    pub(crate) static TEST_LANE_EXACT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: a lane write stays under EXEC with [`lane_exact`]: the
    /// planted error.
    pub(crate) static TEST_LANE_EXACT_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `LARP_LANE_EXACT` (TRANSLATOR-GAPS, from the exactness work on b1eb5db3 and 1f1fbd86):
/// compute programs read and write the registers of other lanes as the console does.
///
/// On the console every lane of a wave is there to the end: a lane that is out of EXEC, has
/// left a loop or has "ended" keeps its registers, `v_readlane_b32` reads them and
/// `v_writelane_b32` writes them whatever EXEC says. A translation gives each lane its own way
/// through the branches, and then
/// - `v_writelane_b32` was held to the written lane's EXEC bit, and is lost to a lane that went
///   another way (the title's ray walks keep their stack in the lanes of one register);
/// - `v_readlane_b32`, DPP, `ds_swizzle_b32`, `ds_bpermute_b32` and `v_permlane*` read a lane
///   that is not there, which gives what the host likes;
/// - DPP, `v_permlane*` and `ds_swizzle_b32` took the register of a source lane outside EXEC,
///   where the console, unless the instruction fetches inactive lanes, gives 0 or leaves the
///   reading lane unwritten (RDNA ISA; LLVM's `fi` and `bound_ctrl`).
///
/// With the switch lane writes ignore EXEC, source lanes follow the console's rule, and a
/// program with such code where a lane may be missing is taken once more with the branches
/// around that code decided by the whole wave (`emit::whole_wave_form`), as on the console,
/// EXEC a guard on each instruction. A program that does not translate so, and one whose
/// halves run as waves of their own (an approximate form), keeps its form:
/// [`lane_exact_count`] counts both.
pub fn lane_exact() -> bool {
    lane_exact_raw() && lets()
}

/// [`lane_exact`] as the run set it, whichever program is translated ([`lets`]).
pub fn lane_exact_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LANE_EXACT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_LANE_EXACT"))
}

/// Programs taken with their branches wave-wide under [`lane_exact`], and those that needed it
/// and kept their form.
static LANE_EXACT_MADE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// One more program with cross-lane code where a lane may be missing: taken wave-wide, or not.
pub(super) fn lane_exact_made(taken: bool) {
    LANE_EXACT_MADE[usize::from(!taken)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// [`LANE_EXACT_MADE`] so far.
pub fn lane_exact_count() -> [u64; 2] {
    [0, 1].map(|k: usize| LANE_EXACT_MADE[k].load(std::sync::atomic::Ordering::Relaxed))
}

/// Whether [`lane_exact`]'s lane writes are the planted wrong ones (never outside the tests).
pub(crate) fn lane_exact_planted() -> bool {
    #[cfg(test)]
    return TEST_LANE_EXACT_PLANT.get();
    #[cfg(not(test))]
    false
}

/// Tests: runs `f` with [`lane_exact`] set as given on this thread (`plant`: the wrong form).
#[cfg(test)]
pub(crate) fn with_lane_exact<R>(on: bool, plant: bool, f: impl FnOnce() -> R) -> R {
    let was = (TEST_LANE_EXACT.replace(Some(on)), TEST_LANE_EXACT_PLANT.replace(plant));
    let r = f();
    TEST_LANE_EXACT.set(was.0);
    TEST_LANE_EXACT_PLANT.set(was.1);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`half_exact`], whatever the environment says.
    pub(crate) static TEST_HALF_EXACT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: the step to an odd f32 is taken from an infinity too, as before
    /// 12-14 (infinity became a NaN): the planted error of the special values' test.
    pub(crate) static TEST_HALF_EXACT_STEPS_ALL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// For tests on this thread: [`half_exact`]'s multiply-adds round twice: the planted error.
    pub(crate) static TEST_HALF_EXACT_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `LARP_WAVE_WHOLE` (TRANSLATOR-2, piece 4): a console wave of 64 lanes is one wave on a host
/// of 32-lane waves too.
///
/// The console gives a wave one first lane, one count of a mask, one least value; several forms
/// of `emit::emit_forms` give each half of 32 lanes its own (`v_readfirstlane_b32` outside an
/// exchange, the approximate forms of each half-wave for itself). That is the console's result
/// only where every lane holds the same ([`super::alike`]) or where the value is the allocation
/// idiom's (`lower::wave_local`). With the switch, a program translated otherwise is taken
/// again as the console runs it (`emit::console_wave_form`):
///
/// - `listed`: the programs of `emit/wave_whole.txt` alone, as `pairs` does: those read to be
///   wrong as two halves. The form costs a program up to three times its code, so one whose
///   halves give the console's values keeps its own. A line with the word `exchange` after the
///   hash lets its program take the second form of `1` where it has no form as pairs;
/// - `pairs`: two console lanes to a host thread (`emit::lane_pairs`), which adds no group
///   barrier but the one the host waves of a larger group count themselves behind; for
///   programs without group memory;
/// - `1`: that, else the two halves exchanging, the branches around the places where they meet
///   taken by the whole wave. It puts group barriers inside branches and loops.
///
/// Every other program is translated as without it, and keyed so (`by_hash::wave_keyed`: not
/// in `crate::SWITCHES`). [`wave_whole_count`] counts.
pub fn wave_whole() -> u8 {
    match if lets() { wave_whole_raw() } else { WAVE_AS_IS } {
        WAVE_LISTED if !wave_whole_listed(super::by_hash::current_hash()) => WAVE_AS_IS,
        v => v,
    }
}

/// The programs of `LARP_WAVE_WHOLE=listed`: one a line, its hash (`by_hash::hash`, sixteen hex
/// digits) and why it is there. Read by this file alone and in no key: a program added to it
/// changes that program's key and no other.
const WAVE_WHOLE_LIST: &str = include_str!("wave_whole.txt");

/// The programs of `text` ([`WAVE_WHOLE_LIST`]), and whether the line says `exchange`; `Err`
/// with the first line that does not read.
pub(crate) fn wave_whole_list_of(text: &str) -> Result<Vec<(u64, bool)>, String> {
    text.lines()
        .map(|line| line.split('#').next().unwrap_or("").trim())
        .filter(|line| !line.is_empty())
        .map(|line| {
            let hash = line.strip_suffix(" exchange");
            let digits = hash.unwrap_or(line).trim_end();
            match u64::from_str_radix(digits, 16) {
                Ok(h) if h != 0 && digits.len() == 16 => Ok((h, hash.is_some())),
                _ => Err(line.to_owned()),
            }
        })
        .collect()
}

/// The programs `LARP_WAVE_WHOLE=listed` names (a list that does not read whole names none: a
/// test holds that it does).
pub fn wave_whole_list() -> &'static [(u64, bool)] {
    static LIST: std::sync::OnceLock<Vec<(u64, bool)>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| wave_whole_list_of(WAVE_WHOLE_LIST).unwrap_or_default())
}

/// Whether [`wave_whole_list`] names the program of hash `h`.
pub fn wave_whole_listed(h: u64) -> bool {
    wave_whole_list().iter().any(|l| l.0 == h)
}

/// Whether the program being translated may run as two halves that exchange: every program with
/// `1`, the lines that say `exchange` with `listed`.
pub(super) fn wave_whole_exchanges() -> bool {
    match wave_whole() {
        WAVE_WHOLE => true,
        WAVE_LISTED => wave_whole_list().contains(&(super::by_hash::current_hash(), true)),
        _ => false,
    }
}

/// [`wave_whole`]: off.
pub const WAVE_AS_IS: u8 = 0;
/// [`wave_whole`]: `pairs`.
pub const WAVE_PAIRS: u8 = 1;
/// [`wave_whole`]: `1`.
pub const WAVE_WHOLE: u8 = 2;
/// [`wave_whole`]: `listed`.
pub const WAVE_LISTED: u8 = 3;

/// What `LARP_WAVE_WHOLE`'s value `v` asks for; any other word is off.
pub(crate) fn wave_whole_of(v: Option<&str>) -> u8 {
    match v.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("listed") => WAVE_LISTED,
        Some("pairs") => WAVE_PAIRS,
        Some("1" | "on" | "true" | "yes") => WAVE_WHOLE,
        _ => WAVE_AS_IS,
    }
}

/// [`wave_whole`] as the run set it, whichever program is translated ([`lets`]).
pub fn wave_whole_raw() -> u8 {
    #[cfg(test)]
    if let Some(v) = TEST_WAVE_WHOLE.get() {
        return v;
    }
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| wave_whole_of(std::env::var("LARP_WAVE_WHOLE").ok().as_deref()))
}

/// What [`wave_whole`]'s setting adds to the key of the program `h` (`by_hash::wave_keyed`):
/// nothing where it changes nothing. `listed`: the listed programs; the two test values: every
/// program.
pub(super) fn wave_whole_key(h: u64) -> Option<&'static str> {
    match wave_whole_raw() {
        WAVE_LISTED if wave_whole_listed(h) => {
            let mut asked = WAVE_WHOLE_ASKED.lock().unwrap_or_else(|e| e.into_inner());
            if !asked.contains(&h) {
                asked.push(h);
            }
            Some(if wave_whole_list().contains(&(h, true)) { "listed, exchange" } else { "listed" })
        }
        WAVE_PAIRS => Some("pairs"),
        WAVE_WHOLE => Some("whole"),
        _ => None,
    }
}

/// The listed programs [`wave_whole_key`] was asked about: translated or found translated.
static WAVE_WHOLE_ASKED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

/// [`WAVE_WHOLE_ASKED`] so far, for the log: a run that finds them in the cache translates none.
pub fn wave_whole_asked() -> Vec<u64> {
    WAVE_WHOLE_ASKED.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Programs [`wave_whole`] took as pairs, as two halves that exchange, and those it left in a
/// form where the halves differ from the console.
static WAVE_WHOLE_MADE: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The programs of [`WAVE_WHOLE_MADE`] by hash (`by_hash::hash`) and kind, each once, and how
/// many of them [`wave_whole_new`] gave.
static WAVE_WHOLE_NAMES: std::sync::Mutex<(Vec<(u64, usize)>, usize)> = std::sync::Mutex::new((Vec::new(), 0));

/// One more program, `hash`, of [`WAVE_WHOLE_MADE`]'s kind `k`.
pub(super) fn wave_whole_made(k: usize, hash: u64) {
    WAVE_WHOLE_MADE[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut names = WAVE_WHOLE_NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if !names.0.contains(&(hash, k)) {
        names.0.push((hash, k));
    }
}

/// The programs [`wave_whole`] found since the last call, for the log: hash, and 0 for two lanes
/// to a thread, 1 for two halves that exchange, 2 for one that kept its form.
pub fn wave_whole_new() -> Vec<(u64, usize)> {
    let mut names = WAVE_WHOLE_NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let new = names.0[names.1..].to_vec();
    names.1 = names.0.len();
    new
}

/// [`WAVE_WHOLE_MADE`] so far.
pub fn wave_whole_count() -> [u64; 3] {
    [0, 1, 2].map(|k: usize| WAVE_WHOLE_MADE[k].load(std::sync::atomic::Ordering::Relaxed))
}

/// Tests: runs `f` with [`wave_whole`] set as given on this thread.
#[cfg(test)]
pub(crate) fn with_wave_whole<R>(v: u8, f: impl FnOnce() -> R) -> R {
    let was = TEST_WAVE_WHOLE.replace(Some(v));
    let r = f();
    TEST_WAVE_WHOLE.set(was);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`wave_whole`], whatever the environment says.
    pub(crate) static TEST_WAVE_WHOLE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// `LARP_WAVE_ORDER` (TRANSLATOR-2, piece 4): the least and the greatest float of a wave by whole
/// numbers in the same order ([`super::lower`]'s `order_key`).
///
/// The console's `v_min_f32` and `v_max_f32` skip a NaN, so the reduction its compiler makes of
/// them gives every lane the same number. The host's `WaveActiveMin` and `WaveActiveMax` do not
/// promise that for NaNs: measured on an RTX 5080, one NaN among 64 values gave one thread of
/// the wave another minimum than the others. A program that goes a way by it as one wave then
/// has its threads on two.
///
/// On with [`wave_whole`], whose forms count on it. In the key of the programs with such a
/// reduction alone (`by_hash::wave_keyed`, [`float_extremes`]: not in `crate::SWITCHES`).
pub fn wave_order() -> bool {
    wave_order_raw() && lets() || wave_whole() != WAVE_AS_IS
}

/// `LARP_WAVE_ORDER` as the run set it, whichever program is translated ([`lets`]).
pub fn wave_order_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_WAVE_ORDER.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_WAVE_ORDER"))
}

/// `LARP_INDEX_WRAP` (TRANSLATOR-2): a structured access the host makes raw keeps an index past
/// every host view out of the view, where the 32-bit byte would wrap into it
/// (`Lower::element_byte`). In the key of the programs that index a buffer alone
/// (`by_hash::index_keyed`: not in `crate::SWITCHES`).
pub fn index_wrap() -> bool {
    index_wrap_raw() && lets()
}

/// [`index_wrap`] as the run set it, whichever program is translated ([`lets`]).
pub fn index_wrap_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_INDEX_WRAP.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_INDEX_WRAP"))
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`index_wrap`], whatever the environment says.
    static TEST_INDEX_WRAP: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `f` with [`index_wrap`] as said, on this thread.
#[cfg(test)]
pub(crate) fn with_index_wrap<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let was = TEST_INDEX_WRAP.replace(Some(on));
    let out = f();
    TEST_INDEX_WRAP.set(was);
    out
}

/// `LARP_EXPORT_CHANNELS` (TRANSLATOR-2): a colour export gives every channel the console's gives.
///
/// The translation takes the form of a render target's export that gives 32-bit values
/// ([`crate::native::ExportPatch`]). Where the source leaves a channel of its target unwritten, that
/// form leaves it out and the host's target gets whatever its driver writes; the packed forms,
/// which the console takes for a target of 8, 10 or 16 bits a channel, give it the register the
/// title's compiler chose. On, the 32-bit form gets that register too
/// ([`crate::native::ExportPatch::completed`]). In the key of the programs it changes alone
/// (`by_hash::channels_keyed`: not in `crate::SWITCHES`).
pub fn export_channels() -> bool {
    export_channels_raw() && lets()
}

/// [`export_channels`] as the run set it, whichever program is translated ([`lets`]).
pub fn export_channels_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_EXPORT_CHANNELS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_EXPORT_CHANNELS"))
}

/// `LARP_EXPORT_HALF` (TRANSLATOR-2, plan row A9k; off unless set): the colours of a pipeline's
/// pixel program are rounded as the console's half form of its exports rounds them, for the
/// render targets `larp-gpu` names ([`ExportRounding`]). Off, no target is named and every
/// program is translated and keyed as before. Read by `larp-gpu` where it makes a pipeline.
pub fn export_half() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_EXPORT_HALF"))
}

/// The render targets (a bit each) whose colours a pixel program rounds before they leave it.
///
/// The console picks one of the title's ready-made forms of each export by the target's format
/// when it makes a pipeline; the one for targets of up to 16 bits a channel converts the colour
/// to a half, toward zero (`v_cvt_pkrtz_f16_f32`), and the target converts that. The translation
/// takes the 32-bit form ([`crate::native::NativeProgram::patched_code`]), so the host's target
/// rounds a value the console has already cut.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ExportRounding {
    /// Fixed-point targets of up to 10 bits a channel: the 13 low bits of a colour that a half
    /// has no room for are cleared. What else the half changes such a target does not see: a
    /// value a half holds as a denormal is below a quarter of a step, one past its largest is
    /// past 1.
    pub cut: u8,
    /// Float targets: the colour is made a half and widened again, with the half's denormals
    /// and its largest value. No pipeline names one: the host's float targets round so
    /// themselves; a comparison of the colours with the console's, bit for bit, does.
    pub half: u8,
}

impl ExportRounding {
    pub fn is_none(self) -> bool {
        self == ExportRounding::default()
    }
}

thread_local! {
    static ROUNDING: std::cell::Cell<ExportRounding> = const { std::cell::Cell::new(ExportRounding { cut: 0, half: 0 }) };
}

/// Runs `f` (a translation) with the colours of these render targets rounded.
pub fn with_export_rounding<R>(rounding: ExportRounding, f: impl FnOnce() -> R) -> R {
    let was = ROUNDING.replace(rounding);
    let r = f();
    ROUNDING.set(was);
    r
}

/// The rounding of the translation being made on this thread ([`with_export_rounding`]).
pub(super) fn export_rounding() -> ExportRounding {
    ROUNDING.get()
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`export_channels`], whatever the environment says.
    static TEST_EXPORT_CHANNELS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `f` with [`export_channels`] as said, on this thread.
#[cfg(test)]
pub(crate) fn with_export_channels<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let was = TEST_EXPORT_CHANNELS.replace(Some(on));
    let out = f();
    TEST_EXPORT_CHANNELS.set(was);
    out
}

/// `LARP_GONE_ALL` (TRANSLATOR-2): the marks of [`super::by_hash::STRIPPED_GONE`] for every program.
///
/// A console wave with no lane left jumps over the code behind an `s_cbranch_execz`. The forms that
/// leave such branches out (`ir::without_early_outs`, `ir::without_skips`: every thread has to reach
/// the group barriers of the two host waves) walk that code with no lane. Nothing is stored, but the
/// scalar loads and loops run on whatever is there: counts of records the console does not read.
/// CS_Emit_Static_Model (9662515112a3f961) hung the card so in the title test, behind its first
/// early-out (0x1c4), where the console ends after 85 instructions. On, each such form keeps the marks
/// and a wave with no lane does there what the console does; a program the marks leave without a
/// form of 32-lane waves keeps the one it has without them ([`gone_all_falls_back`]). In the key of
/// the programs it can change alone (`by_hash::gone_keyed`: not in `crate::SWITCHES`).
pub fn gone_all() -> bool {
    gone_all_raw() && lets()
}

/// [`gone_all`] as the run set it, whichever program is translated ([`lets`]).
pub fn gone_all_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_GONE_ALL.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_GONE_ALL"))
}

/// Whether a program [`gone_all`]'s marks leave at 64 lanes, or untranslated, is made without them:
/// always, but for the test that shows what would be refused otherwise.
pub(super) fn gone_all_falls_back() -> bool {
    #[cfg(test)]
    return !TEST_GONE_KEPT.get();
    #[cfg(not(test))]
    true
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`gone_all`], whatever the environment says.
    static TEST_GONE_ALL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: no [`gone_all_falls_back`], the planted fault.
    static TEST_GONE_KEPT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `f` without [`gone_all_falls_back`], on this thread.
#[cfg(test)]
pub(crate) fn without_gone_fall_back<T>(f: impl FnOnce() -> T) -> T {
    let was = TEST_GONE_KEPT.replace(true);
    let out = f();
    TEST_GONE_KEPT.set(was);
    out
}

/// `f` with [`gone_all`] as said, on this thread.
#[cfg(test)]
pub(crate) fn with_gone_all<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let was = TEST_GONE_ALL.replace(Some(on));
    let out = f();
    TEST_GONE_ALL.set(was);
    out
}

/// Whether `program` can hold a reduction [`wave_order`] lowers otherwise: a `v_min_f32` or
/// `v_max_f32` between a whole-wave section's start (`emit::wave::sections`: `s_or_saveexec` of
/// -1, `s_nand_saveexec` of 0) and the restore of the mask it saved, in the order of the code.
/// A section is inside one block, so none is missed; a program taken too many is keyed by a
/// switch that changes nothing in it. One that does not decode: yes.
pub(super) fn float_extremes(program: &crate::native::NativeProgram) -> bool {
    let Ok(code) = crate::gfx10::decode(&program.patched_code()) else { return true };
    let mut saved = None;
    for i in &code {
        let (name, w) = (i.name().unwrap_or(""), i.words[0]);
        let (src, dst) = (w & 0xff, w >> 16 & 0x7f);
        match name {
            "s_or_saveexec_b64" | "s_or_saveexec_b32" if src == 193 => saved = Some(dst),
            "s_nand_saveexec_b64" | "s_nand_saveexec_b32" if src == 128 => saved = Some(dst),
            "v_min_f32" | "v_max_f32" if saved.is_some() => return true,
            _ if i.encoding == crate::gfx10::Encoding::Sop1 && dst == u32::from(crate::ir::EXEC) && saved == Some(src) => saved = None,
            _ => {}
        }
    }
    false
}

/// The reductions [`wave_order`] lowered.
static WAVE_ORDER_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One more of [`WAVE_ORDER_MADE`].
pub(super) fn wave_order_made() {
    #[cfg(test)]
    TEST_WAVE_ORDER_MADE.set(TEST_WAVE_ORDER_MADE.get() + 1);
    WAVE_ORDER_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// [`WAVE_ORDER_MADE`] so far.
pub fn wave_order_count() -> u64 {
    WAVE_ORDER_MADE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Tests: runs `f` with [`wave_order`]'s switch set as given on this thread.
#[cfg(test)]
pub(crate) fn with_wave_order<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let was = TEST_WAVE_ORDER.replace(Some(on));
    let r = f();
    TEST_WAVE_ORDER.set(was);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`wave_order_raw`], whatever the environment says.
    pub(crate) static TEST_WAVE_ORDER: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests: the reductions [`wave_order`] lowered on this thread.
    pub(crate) static TEST_WAVE_ORDER_MADE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `LARP_CONST_EXACT` (TRANSLATOR-2): two constants the translation reads otherwise than the
/// console.
///
/// - A float constant (codes 240 to 248) as a 64-bit source of a whole-number instruction is the
///   double of that value; the translation had the single's bits with a high half of its sign.
/// - A legacy multiply with a factor written as a denormal constant gives +0 (f32 denormals are
///   read as zero under the title's FLOAT_MODE); the host's compiler compares it unflushed.
///
/// Keyed only for the programs that hold one of them ([`odd_constants`]).
pub fn const_exact() -> bool {
    const_exact_raw() && lets()
}

/// [`const_exact`] as the run set it, whichever program is translated ([`lets`]).
pub fn const_exact_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_CONST_EXACT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_CONST_EXACT"))
}

/// The inline float constant `code` as a 64-bit source reads it; none for another code.
pub(super) fn wide_float(code: u8) -> Option<u64> {
    let x: f64 = match code {
        240 => 0.5,
        241 => -0.5,
        242 => 1.0,
        243 => -1.0,
        244 => 2.0,
        245 => -2.0,
        246 => 4.0,
        247 => -4.0,
        248 => return Some(0x3fc4_5f30_6dc9_c882),
        _ => return None,
    };
    Some(x.to_bits())
}

/// Whether one of the two factors of the legacy multiply `v` is written as a denormal constant.
pub(super) fn denormal_factor(v: &crate::gfx10::Valu) -> bool {
    v.sdwa.is_none()
        && v.src.iter().take(2).any(|op| match *op {
            // (the whole numbers 1 to 64)
            crate::gfx10::Operand::Const(129..=192) => true,
            crate::gfx10::Operand::Literal(x) => f32::from_bits(x).is_subnormal(),
            _ => false,
        })
}

/// Whether `program` holds a constant [`const_exact`] reads otherwise (one that does not decode:
/// yes). A 64-bit instruction counts by its name, whichever of its sources the constant is.
pub(super) fn odd_constants(program: &crate::native::NativeProgram) -> bool {
    use crate::gfx10::{Fields, Operand};
    let Ok(code) = crate::gfx10::decode(&program.patched_code()) else { return true };
    let float = |ops: &[Operand]| ops.iter().any(|op| matches!(*op, Operand::Const(c) if wide_float(c).is_some()));
    code.iter().any(|i| {
        let Some(name) = i.name() else { return false };
        let wide = ["_b64", "_i64", "_u64"].iter().any(|t| name.contains(t));
        if !wide && !name.contains("_legacy_") {
            return false;
        }
        match i.fields(program.wave64) {
            Fields::Sop { src, .. } => wide && float(&src),
            Fields::Valu(v) => wide && float(&v.src) || name.contains("_legacy_") && denormal_factor(&v),
            _ => false,
        }
    })
}

/// The constants [`const_exact`] read the console's way.
static CONST_EXACT_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One more of [`CONST_EXACT_MADE`].
pub(super) fn const_exact_made() {
    CONST_EXACT_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// [`CONST_EXACT_MADE`] so far.
pub fn const_exact_count() -> u64 {
    CONST_EXACT_MADE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Tests: runs `f` with [`const_exact`] set as given on this thread.
#[cfg(test)]
pub(crate) fn with_const_exact<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let was = TEST_CONST_EXACT.replace(Some(on));
    let r = f();
    TEST_CONST_EXACT.set(was);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`const_exact_raw`], whatever the environment says.
    pub(crate) static TEST_CONST_EXACT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests: the legacy multiplies lowered on this thread whose factor is a denormal constant
    /// by way of a register, which [`const_exact`] leaves as it is (and no key names).
    pub(crate) static TEST_DENORMAL_FOLLOWED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `LARP_HALF_EXACT` (TRANSLATOR-GAPS): the console's 16-bit float results where the
/// translation's way through f32 differs from them.
///
/// - `v_fma_mixlo_f16` and `v_fma_mixhi_f16` round the exact `a * b + c` once, straight to the
///   half (measured on RDNA2 hardware by others, published); the translation rounded to an f32
///   and that to a half. The same for `v_fma_f16`, `v_fmac_f16` and `v_pk_fma_f16` where
///   [`fma_precise`]'s half `FMad` does not stand: clamped, or rounding toward zero.
/// - Sums of halves rounding toward zero: the f32 sum rounds to nearest first.
/// - The clamp is taken on the half (a NaN and -0 give +0), and an output modifier on a half
///   result does nothing, as halves keep their denormals in every program of the title.
pub fn half_exact() -> bool {
    half_exact_raw() && lets()
}

/// [`half_exact`] as the run set it, whichever program is translated ([`lets`]).
pub fn half_exact_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HALF_EXACT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_HALF_EXACT"))
}

/// The multiply-adds lowered by [`half_exact`].
static HALF_EXACT_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One more multiply-add rounded once to a half by way of an f32 rounded to odd.
pub(super) fn half_exact_made() {
    HALF_EXACT_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// [`HALF_EXACT_MADE`] so far.
pub fn half_exact_count() -> u64 {
    HALF_EXACT_MADE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Tests: whether [`half_exact`]'s form is the planted wrong one.
#[cfg(test)]
pub(crate) fn half_exact_planted() -> bool {
    TEST_HALF_EXACT_PLANT.get()
}

/// Tests: runs `f` with [`half_exact`] set as given on this thread (`plant`: the wrong form).
#[cfg(test)]
pub(crate) fn with_half_exact<R>(on: bool, plant: bool, f: impl FnOnce() -> R) -> R {
    let was = (TEST_HALF_EXACT.replace(Some(on)), TEST_HALF_EXACT_PLANT.replace(plant));
    let r = f();
    TEST_HALF_EXACT.set(was.0);
    TEST_HALF_EXACT_PLANT.set(was.1);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`omod_zero`], whatever the environment says.
    pub(crate) static TEST_OMOD_ZERO: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: [`omod_zero`] keeps -0: the planted error.
    pub(crate) static TEST_OMOD_ZERO_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `LARP_OMOD_ZERO` (TRANSLATOR-GAPS): an output modifier (x2, x4, /2) on an f32 result gives
/// +0 where the result is -0, as the console does (AMD's RDNA 2 ISA guide, 6.2.2: "Output
/// modifiers are not IEEE compatible: -0 is flushed to +0"); the translation multiplied, which
/// keeps the sign. A compare and a select on the product's bits. (Halves: the modifier does
/// nothing at all, [`half_exact`].)
pub fn omod_zero() -> bool {
    omod_zero_raw() && lets()
}

/// [`omod_zero`] as the run set it, whichever program is translated ([`lets`]).
pub fn omod_zero_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_OMOD_ZERO.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_OMOD_ZERO"))
}

/// The output modifiers lowered by [`omod_zero`].
static OMOD_ZERO_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One more output modifier whose -0 is +0.
pub(super) fn omod_zero_made() {
    OMOD_ZERO_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// [`OMOD_ZERO_MADE`] so far.
pub fn omod_zero_count() -> u64 {
    OMOD_ZERO_MADE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether [`omod_zero`]'s form is the planted wrong one (never outside the tests).
pub(crate) fn omod_zero_planted() -> bool {
    #[cfg(test)]
    return TEST_OMOD_ZERO_PLANT.get();
    #[cfg(not(test))]
    false
}

/// Tests: runs `f` with [`omod_zero`] set as given on this thread (`plant`: the wrong form).
#[cfg(test)]
pub(crate) fn with_omod_zero<R>(on: bool, plant: bool, f: impl FnOnce() -> R) -> R {
    let was = (TEST_OMOD_ZERO.replace(Some(on)), TEST_OMOD_ZERO_PLANT.replace(plant));
    let r = f();
    TEST_OMOD_ZERO.set(was.0);
    TEST_OMOD_ZERO_PLANT.set(was.1);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`denorm_exact`], whatever the environment says.
    pub(crate) static TEST_DENORM_EXACT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: the absolute value drops the last bit: the planted error.
    pub(crate) static TEST_DENORM_EXACT_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `LARP_DENORM_EXACT` (TRANSLATOR-GAPS): a denormal f32 is kept and dropped where the console
/// does. `v_cndmask_b32` and `v_mov_b32` move bits, and their absolute value and negation act on
/// the sign bit alone; the host's `FAbs` flushes a denormal. `v_cvt_f32_f64` gives a zero of the
/// same sign for a result under the least normal f32; the translation kept the denormal.
pub fn denorm_exact() -> bool {
    denorm_exact_raw() && lets()
}

/// [`denorm_exact`] as the run set it, whichever program is translated ([`lets`]).
pub fn denorm_exact_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_DENORM_EXACT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_DENORM_EXACT"))
}

/// The sources and results lowered by [`denorm_exact`].
static DENORM_EXACT_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One more of [`DENORM_EXACT_MADE`].
pub(super) fn denorm_exact_made() {
    DENORM_EXACT_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// [`DENORM_EXACT_MADE`] so far.
pub fn denorm_exact_count() -> u64 {
    DENORM_EXACT_MADE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether [`denorm_exact`]'s form is the planted wrong one (never outside the tests).
pub(crate) fn denorm_exact_planted() -> bool {
    #[cfg(test)]
    return TEST_DENORM_EXACT_PLANT.get();
    #[cfg(not(test))]
    false
}

/// Tests: runs `f` with [`denorm_exact`] set as given on this thread (`plant`: the wrong form).
#[cfg(test)]
pub(crate) fn with_denorm_exact<R>(on: bool, plant: bool, f: impl FnOnce() -> R) -> R {
    let was = (TEST_DENORM_EXACT.replace(Some(on)), TEST_DENORM_EXACT_PLANT.replace(plant));
    let r = f();
    TEST_DENORM_EXACT.set(was.0);
    TEST_DENORM_EXACT_PLANT.set(was.1);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`mask_joins`], whatever the environment says.
    pub(crate) static TEST_MASK_JOINS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: the unread edges bring a set bit, not a clear one: nothing may
    /// change with it.
    pub(crate) static TEST_MASK_JOINS_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `LARP_MASK_JOINS` (TRANSLATOR-GAPS): where paths join, a scalar register may hold a lane mask
/// on one and an old descriptor on the other. An edge over which no read of the joined mask can
/// be reached is taken for dead, as one of a join of numbers is. Without it the program's form
/// was refused ("a constant buffer's descriptor read as data") and it got one that loses other
/// lanes' values. A program that is not refused does not change.
pub fn mask_joins() -> bool {
    mask_joins_raw() && lets()
}

/// [`mask_joins`] as the run set it, whichever program is translated ([`lets`]).
pub fn mask_joins_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_MASK_JOINS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_MASK_JOINS"))
}

/// The edges taken for dead by [`mask_joins`].
static MASK_JOINS_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `n` more of [`MASK_JOINS_MADE`].
pub(super) fn mask_joins_made(n: usize) {
    MASK_JOINS_MADE.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
}

/// [`MASK_JOINS_MADE`] so far.
pub fn mask_joins_count() -> u64 {
    MASK_JOINS_MADE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the dead edges of [`mask_joins`] bring the other bit (never outside the tests).
pub(crate) fn mask_joins_planted() -> bool {
    #[cfg(test)]
    return TEST_MASK_JOINS_PLANT.get();
    #[cfg(not(test))]
    false
}

/// Tests: runs `f` with [`mask_joins`] set as given on this thread (`plant`: the other bit).
#[cfg(test)]
pub(crate) fn with_mask_joins<R>(on: bool, plant: bool, f: impl FnOnce() -> R) -> R {
    let was = (TEST_MASK_JOINS.replace(Some(on)), TEST_MASK_JOINS_PLANT.replace(plant));
    let r = f();
    TEST_MASK_JOINS.set(was.0);
    TEST_MASK_JOINS_PLANT.set(was.1);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`bvh_box_exact`], whatever the environment says.
    pub(crate) static TEST_BVH_BOX_EXACT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: a box turned inside out is hit, as without the switch: the planted error.
    pub(crate) static TEST_BVH_BOX_EXACT_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `LARP_BVH_BOX_EXACT` (TRANSLATOR-GAPS): the box test of `image_bvh(64)_intersect_ray` with the
/// edge cases below; not measured on the console's hardware:
/// - a box whose minimum lies over its maximum on an axis, or is not a number, is missed. The
///   translation took the smaller and the larger of the two, so that a box turned inside out
///   (a child that is not there) was one around everything: it was hit before every other,
///   its pointer (none) came back first, and a walk that takes a none in front for the end
///   stopped there;
/// - a box entered behind the ray's origin is entered at 0, and boxes entered at one distance
///   come back in the order the sort's swaps leave them;
/// - a box entered just at the ray's extent is hit.
pub fn bvh_box_exact() -> bool {
    bvh_box_exact_raw() && lets()
}

/// [`bvh_box_exact`] as the run set it, whichever program is translated ([`lets`]).
pub fn bvh_box_exact_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_BVH_BOX_EXACT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_BVH_BOX_EXACT"))
}

/// The node tests lowered by [`bvh_box_exact`].
static BVH_BOX_EXACT_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One more of [`BVH_BOX_EXACT_MADE`].
pub(super) fn bvh_box_exact_made() {
    BVH_BOX_EXACT_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// [`BVH_BOX_EXACT_MADE`] so far.
pub fn bvh_box_exact_count() -> u64 {
    BVH_BOX_EXACT_MADE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether [`bvh_box_exact`]'s form is the planted wrong one (never outside the tests).
pub(crate) fn bvh_box_exact_planted() -> bool {
    #[cfg(test)]
    return TEST_BVH_BOX_EXACT_PLANT.get();
    #[cfg(not(test))]
    false
}

/// Tests: runs `f` with [`bvh_box_exact`] set as given on this thread (`plant`: the wrong form).
#[cfg(test)]
pub(crate) fn with_bvh_box_exact<R>(on: bool, plant: bool, f: impl FnOnce() -> R) -> R {
    let was = (TEST_BVH_BOX_EXACT.replace(Some(on)), TEST_BVH_BOX_EXACT_PLANT.replace(plant));
    let r = f();
    TEST_BVH_BOX_EXACT.set(was.0);
    TEST_BVH_BOX_EXACT_PLANT.set(was.1);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`med3_zero`], whatever the environment says.
    pub(crate) static TEST_MED3_ZERO: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: the first operand is never taken for the largest: the planted error.
    pub(crate) static TEST_MED3_ZERO_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `LARP_MED3_ZERO` (TRANSLATOR-GAPS): the zero `v_med3_f32` and `v_med3_f16` give has the sign of
/// the console's formula (AMD's RDNA 2 ISA guide: the larger of the two operands left without the
/// first one that equals the largest), not that of the middle one by order. From the guide's
/// text; not measured on the console's hardware. Medians with two constants other than 0 have
/// no such case and stay.
pub fn med3_zero() -> bool {
    med3_zero_raw() && lets()
}

/// [`med3_zero`] as the run set it, whichever program is translated ([`lets`]).
pub fn med3_zero_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_MED3_ZERO.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_MED3_ZERO"))
}

/// The medians lowered by [`med3_zero`].
static MED3_ZERO_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One more of [`MED3_ZERO_MADE`].
pub(super) fn med3_zero_made() {
    MED3_ZERO_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// [`MED3_ZERO_MADE`] so far.
pub fn med3_zero_count() -> u64 {
    MED3_ZERO_MADE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether [`med3_zero`]'s form is the planted wrong one (never outside the tests).
pub(crate) fn med3_zero_planted() -> bool {
    #[cfg(test)]
    return TEST_MED3_ZERO_PLANT.get();
    #[cfg(not(test))]
    false
}

/// Tests: runs `f` with [`med3_zero`] set as given on this thread (`plant`: the wrong form).
#[cfg(test)]
pub(crate) fn with_med3_zero<R>(on: bool, plant: bool, f: impl FnOnce() -> R) -> R {
    let was = (TEST_MED3_ZERO.replace(Some(on)), TEST_MED3_ZERO_PLANT.replace(plant));
    let r = f();
    TEST_MED3_ZERO.set(was.0);
    TEST_MED3_ZERO_PLANT.set(was.1);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`gather_bits`], whatever the environment says.
    pub(crate) static TEST_GATHER_BITS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: [`gather_bits`] takes the texel one to the right: the planted error.
    pub(crate) static TEST_GATHER_BITS_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `LARP_GATHER_BITS` (TRANSLATOR-GAPS): a gather whose texels the program takes as packed words
/// gives the words as they are. On the host a gather through a float view turns every denormal
/// pattern (a word below 0x0080_0000) into 0 and every NaN pattern into one NaN; the console's
/// moves the bits. Where the gather gives such a 0 or NaN, the texel is read by a load, which
/// keeps its bits. Nothing changes for a texture whose view is an integer format (the host's
/// gather keeps those); gathers with clamped samplers only, which are all the title's of the kind.
pub fn gather_bits() -> bool {
    gather_bits_raw() && lets()
}

/// [`gather_bits`] as the run set it, whichever program is translated ([`lets`]).
pub fn gather_bits_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_GATHER_BITS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_GATHER_BITS"))
}

/// The gathers lowered by [`gather_bits`].
static GATHER_BITS_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One more gather whose words are kept.
pub(super) fn gather_bits_made() {
    GATHER_BITS_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// [`GATHER_BITS_MADE`] so far.
pub fn gather_bits_count() -> u64 {
    GATHER_BITS_MADE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether [`gather_bits`]'s form is the planted wrong one (never outside the tests).
pub(crate) fn gather_bits_planted() -> bool {
    #[cfg(test)]
    return TEST_GATHER_BITS_PLANT.get();
    #[cfg(not(test))]
    false
}

/// Tests: runs `f` with [`gather_bits`] set as given on this thread (`plant`: the wrong form).
#[cfg(test)]
pub(crate) fn with_gather_bits<R>(on: bool, plant: bool, f: impl FnOnce() -> R) -> R {
    let was = (TEST_GATHER_BITS.replace(Some(on)), TEST_GATHER_BITS_PLANT.replace(plant));
    let r = f();
    TEST_GATHER_BITS.set(was.0);
    TEST_GATHER_BITS_PLANT.set(was.1);
    r
}


#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`fast_fp`], whatever the environment says.
    pub(crate) static TEST_FAST_FP: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: no output's cone stays strict (the position's operations
    /// get `fast` too): the planted error.
    pub(crate) static TEST_FAST_FP_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `LARP_FAST_FP`: LLVM's `fast` flags on the f32 adds, subtractions, products and
/// quotients of the translated code, except in what the position, depth, render-target and
/// viewport index, clip and cull outputs are computed from, what a NaN or infinity test
/// reads, quotients, and sums or products of a value that may be an infinity; the multiply
/// and add of `LARP_FMA_SPLIT` keep none (`bitcode/fastfp.rs`). The flags of vodka's
/// `FAST_FP` (skuza-oss/vodka a3afc7a) by way of dilih 1.4.1 (RicerBoy/DropItLikeItsHot
/// b01eee1d2; GPL-3.0-or-later; on by default there); the seven lowerings dilih's switch
/// also changes are not ported. NOT exact: the host compiler may reassociate and fuse
/// what carries the flags. Here OFF unless set to an on word.
pub fn fast_fp() -> bool {
    fast_fp_raw() && lets()
}

/// [`fast_fp`] as the run set it, whichever program is translated ([`lets`]).
fn fast_fp_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FAST_FP.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_FAST_FP"))
}

/// Whether `bitcode/fastfp.rs`'s code runs for every program (`LARP_FAST_FP` without
/// `LARP_XLATE_SCOPE`), for [`crate::switched_sources`]: under a scope the file is in the
/// keys of the programs in scope instead ([`scope_key`]).
pub fn fast_fp_code_runs() -> bool {
    fast_fp_raw() && !scope_active()
}

/// Tests: whether [`fast_fp`]'s strict set is the planted wrong one.
#[cfg(test)]
pub(crate) fn fast_fp_planted() -> bool {
    TEST_FAST_FP_PLANT.get()
}

/// Tests: runs `f` with [`fast_fp`] set as given on this thread (`plant`: the wrong form).
#[cfg(test)]
pub(crate) fn with_fast_fp<R>(on: bool, plant: bool, f: impl FnOnce() -> R) -> R {
    let was = (TEST_FAST_FP.replace(Some(on)), TEST_FAST_FP_PLANT.replace(plant));
    let r = f();
    TEST_FAST_FP.set(was.0);
    TEST_FAST_FP_PLANT.set(was.1);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`exchange_pair`], whatever the environment says.
    pub(crate) static TEST_EXCHANGE_PAIR: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: the pair's second word is read from the first word's
    /// dwords (the planted error).
    pub(crate) static TEST_EXCHANGE_PAIR_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `LARP_EXCHANGE_PAIR` (TRANSLATOR-GAPS): a console wave64 run as two host waves of 32
/// that exchange through group memory gives two words at one place in one exchange. An
/// exchange is a store, a group barrier, two loads and a second group barrier
/// (`lower.rs`, `exchange_halves`); two places ask for two words back to back: the guarded
/// first-lane read (`v_readfirstlane_b32`: whether each half has a lane in EXEC, then each
/// half's first lane) and the halves of a 64-bit wave sum. With the switch each of them
/// stores both words into two pairs of dwords, meets once, loads four dwords and meets
/// once more: two group barriers where there were four, and the same values (both words
/// are made before the first store either way). Two more dwords of group memory a console
/// wave. Off unless set to an on word: it translates the programs with such a place again.
pub fn exchange_pair() -> bool {
    exchange_pair_raw() && lets()
}

/// [`exchange_pair`] as the run set it, whichever program is translated ([`lets`]).
fn exchange_pair_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_EXCHANGE_PAIR.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_EXCHANGE_PAIR"))
}

/// How many paired exchanges the translations of this process hold so far
/// (`LARP_EXCHANGE_PAIR`'s positive control: 0 with the switch on means no program with
/// such a place was translated in this run).
static EXCHANGE_PAIRS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes a paired exchange made (`lower.rs`, `exchange_halves2`).
pub(super) fn exchange_pair_made() {
    EXCHANGE_PAIRS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The paired exchanges made so far ([`exchange_pair_made`]).
pub fn exchange_pairs() -> u64 {
    EXCHANGE_PAIRS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the run set `LARP_EXCHANGE_PAIR` (for the log; [`exchange_pair`] is per program).
pub fn exchange_pair_set() -> bool {
    exchange_pair_raw()
}

/// Tests: whether [`exchange_pair`]'s second word is read from the wrong dwords.
#[cfg(test)]
pub(crate) fn exchange_pair_planted() -> bool {
    TEST_EXCHANGE_PAIR_PLANT.get()
}

/// Tests: runs `f` with [`exchange_pair`] set as given on this thread (`plant`: the wrong
/// form).
#[cfg(test)]
pub(crate) fn with_exchange_pair<R>(on: bool, plant: bool, f: impl FnOnce() -> R) -> R {
    let was = (TEST_EXCHANGE_PAIR.replace(Some(on)), TEST_EXCHANGE_PAIR_PLANT.replace(plant));
    let r = f();
    TEST_EXCHANGE_PAIR.set(was.0);
    TEST_EXCHANGE_PAIR_PLANT.set(was.1);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`mesh_passes`], whatever the environment says.
    pub(crate) static TEST_MESH_PASSES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: the loop leaves at half the count asked for, and the
    /// primitives of the passes after the first are not culled before the loop (the planted
    /// errors: a group with more than 32 of either loses outputs, and a pass that does not
    /// run leaves its primitives as their memory was).
    pub(crate) static TEST_MESH_PASSES_PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// For tests on this thread: raw buffer stores a fixture's program makes that are let
    /// through the "writes only its outputs" test of [`mesh_passes`]'s step.
    pub(crate) static TEST_MESH_PASSES_STORES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `LARP_MESH_PASSES` (TRANSLATOR-GAPS): a mesh program run as one wave of 32 threads that
/// loops over the waves of its console group (`LARP_MESH_LOOP`, `bitcode::Module::mesh_loop`)
/// runs every pass, whatever the group draws: four for a group of 128 threads. Thread `t`
/// writes vertex `t` and primitive `t` only below the counts the program asked the console
/// for (its allocation request, `s_sendmsg` GS_ALLOC_REQ: M0 = vertices | primitives << 12;
/// the title guards each export with its count), so the threads of a pass at or past both
/// counts write nothing of the program's. What they do write is the translation's own cull
/// of their primitive (the host draws every primitive of the declared count), which the
/// switch does before the loop for the passes after the first, so a pass that does not
/// run leaves its primitives culled. With the switch the loop ends after the last pass that holds a
/// thread below either count: the thread that sends the request notes the larger count,
/// the wave takes it at the pass's end (the least over its lanes; a lane that sent nothing
/// holds the largest number), and the next pass runs only if its first thread is below
/// it. Until a request was seen every pass runs, as without the switch. Left as it was
/// where the program writes anything but its outputs, or sends no request the lowering
/// follows. Off unless set to an on word: it translates the looped mesh programs again.
pub fn mesh_passes() -> bool {
    mesh_passes_raw() && lets() && !MESH_PASSES_WITHOUT.get()
}

thread_local! {
    /// This thread translates a program again without [`mesh_passes`], after its loop was
    /// left without the early end ([`without_mesh_passes`]).
    static MESH_PASSES_WITHOUT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The last lowering on this thread noted counts for the early end and then left the
    /// loop without it: the counts' code is in the module for nothing
    /// ([`take_mesh_passes_idle`]).
    static MESH_PASSES_IDLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The lowering noted a request's counts and the loop did not get its early end
/// (`lower.rs`): the program is translated once more without the switch, so that a
/// program left without the early end is byte for byte the program with the switch off.
pub(super) fn mesh_passes_idle() {
    MESH_PASSES_IDLE.set(true);
}

/// Whether the last lowering on this thread left counts noted for nothing; cleared.
pub(super) fn take_mesh_passes_idle() -> bool {
    MESH_PASSES_IDLE.replace(false)
}

/// Runs `f` with [`mesh_passes`] off on this thread, whatever the run set.
pub(super) fn without_mesh_passes<R>(f: impl FnOnce() -> R) -> R {
    let was = MESH_PASSES_WITHOUT.replace(true);
    let r = f();
    MESH_PASSES_WITHOUT.set(was);
    r
}

/// [`mesh_passes`] as the run set it, whichever program is translated ([`lets`]).
fn mesh_passes_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_MESH_PASSES.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_MESH_PASSES"))
}

/// Looped mesh programs given the early end, and left without it, in the translations of
/// this process so far (`LARP_MESH_PASSES`'s positive control).
static MESH_PASSES_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MESH_PASSES_LEFT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// Tests only: the last outcome of [`mesh_passes`]'s step on this thread.
    pub(crate) static LAST_MESH_PASSES: std::cell::Cell<Option<Result<(), &'static str>>> = const { std::cell::Cell::new(None) };
}

/// Notes the outcome of the early end for one looped mesh program (`lower.rs`).
pub(super) fn mesh_passes_done(result: Result<(), &'static str>) {
    let n = if result.is_ok() { &MESH_PASSES_MADE } else { &MESH_PASSES_LEFT };
    n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    LAST_MESH_PASSES.set(Some(result));
}

/// (looped mesh programs given the early end, left without it) so far.
pub fn mesh_passes_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (MESH_PASSES_MADE.load(Relaxed), MESH_PASSES_LEFT.load(Relaxed))
}

/// Whether the run set `LARP_MESH_PASSES` (for the log; [`mesh_passes`] is per program).
pub fn mesh_passes_set() -> bool {
    mesh_passes_raw()
}

/// Tests: whether [`mesh_passes`] leaves the loop at half the count.
#[cfg(test)]
pub(crate) fn mesh_passes_planted() -> bool {
    TEST_MESH_PASSES_PLANT.get()
}

/// Tests: runs `f` with [`mesh_passes`] set as given on this thread (`plant`: the wrong
/// form).
#[cfg(test)]
pub(crate) fn with_mesh_passes<R>(on: bool, plant: bool, f: impl FnOnce() -> R) -> R {
    let was = (TEST_MESH_PASSES.replace(Some(on)), TEST_MESH_PASSES_PLANT.replace(plant));
    let r = f();
    TEST_MESH_PASSES.set(was.0);
    TEST_MESH_PASSES_PLANT.set(was.1);
    r
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`proven_reads`], whatever the environment says.
    pub(crate) static TEST_PROVEN_READS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `LARP_PROVEN_READS` (upstream larpcity/larp #550, c3b32ce1; GPL-3.0-or-later): reads made once,
/// or not at all, where the code itself proves that nothing is lost:
/// - a read of the title's memory by address, aligned to its own size, lies in one 64 KiB page: no
///   second way for a read over a page's end, and one look in the directory for all of a scalar
///   load of 8 or 16 dwords;
/// - a write of the group's memory or of an output does not end a raw buffer's reads, which are
///   joined and made once over it (with `LARP_XLATE_LOADS`' passes);
/// - the LDS reads of several dwords of the programs named in `by_hash::IDLE_LDS_READS` are made by
///   the lanes in EXEC alone;
/// - a console wave run as 32 host lanes of two (`bitcode/pairs.rs`) takes its number only where
///   the program asks for one, one lane a wave.
/// What else #550 does is here by other names: `LARP_WAVE_TICKET_LEADER` and
/// `LARP_WAVE_TICKET_SHORT` (one lane takes a wave's range, the short wave the last),
/// `LARP_CUT_FENCE` (UAV fences), `LARP_SMEM_VEC` and `LARP_CUT_SMEM` (rows), `LARP_VODKA_PASSES`
/// (diamonds). OFF unless set to an on word.
pub fn proven_reads() -> bool {
    proven_reads_raw() && lets()
}

/// [`proven_reads`] as the run set it, whichever program is translated ([`lets`]).
fn proven_reads_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_PROVEN_READS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_word("LARP_PROVEN_READS"))
}

/// Whether `bitcode/proven.rs`'s code runs for every program, for [`crate::switched_sources`]
/// (under `LARP_XLATE_SCOPE` it is in the keys of the programs in scope: [`scope_key`]).
pub fn proven_reads_code_runs() -> bool {
    proven_reads_raw() && !scope_active()
}

/// Tests: runs `f` with [`proven_reads`] set as given on this thread.
#[cfg(test)]
pub(crate) fn with_proven_reads<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let was = TEST_PROVEN_READS.replace(Some(on));
    let r = f();
    TEST_PROVEN_READS.set(was);
    r
}

/// Tests: the switch of this file named `name` as this thread reads it now.
#[cfg(test)]
pub(crate) fn named(name: &str) -> Option<bool> {
    match name {
        "LARP_SMEM_VEC" => Some(smem_vec()),
        "LARP_FIRST_LANE_SELECT" => Some(first_lane_select()),
        "LARP_VODKA_PASSES" => Some(vodka_passes() != 0),
        "LARP_FMA_SPLIT" => Some(fma_split()),
        "LARP_FAST_FP" => Some(fast_fp()),
        "LARP_EXCHANGE_PAIR" => Some(exchange_pair()),
        "LARP_MESH_PASSES" => Some(mesh_passes()),
        "LARP_FMA_PRECISE" => Some(fma_precise()),
        "LARP_LANE_EXACT" => Some(lane_exact()),
        "LARP_HALF_EXACT" => Some(half_exact()),
        "LARP_OMOD_ZERO" => Some(omod_zero()),
        "LARP_WAVE_WHOLE" => Some(wave_whole() != WAVE_AS_IS),
        "LARP_WAVE_ORDER" => Some(wave_order()),
        "LARP_CONST_EXACT" => Some(const_exact()),
        "LARP_GATHER_BITS" => Some(gather_bits()),
        "LARP_DENORM_EXACT" => Some(denorm_exact()),
        "LARP_MED3_ZERO" => Some(med3_zero()),
        "LARP_BVH_BOX_EXACT" => Some(bvh_box_exact()),
        "LARP_MASK_JOINS" => Some(mask_joins()),
        "LARP_PROVEN_READS" => Some(proven_reads()),
        _ => None,
    }
}

/// Tests: runs `f` with the switch of this file named `name` set as given on this thread;
/// none for a name that is not one.
#[cfg(test)]
pub(crate) fn with_named<R>(name: &str, on: bool, f: impl FnOnce() -> R) -> Option<R> {
    match name {
        "LARP_SMEM_VEC" => Some(with_smem_vec(on, false, f)),
        "LARP_FIRST_LANE_SELECT" => Some(with_first_lane_select(on, false, f)),
        "LARP_VODKA_PASSES" => Some(with_vodka_passes(if on { VODKA_ALL } else { 0 }, 0, f)),
        "LARP_FMA_SPLIT" => Some(with_fma_split(on, false, f)),
        "LARP_FAST_FP" => Some(with_fast_fp(on, false, f)),
        "LARP_EXCHANGE_PAIR" => Some(with_exchange_pair(on, false, f)),
        "LARP_MESH_PASSES" => Some(with_mesh_passes(on, false, f)),
        "LARP_FMA_PRECISE" => Some(with_fma_precise(on, false, f)),
        "LARP_LANE_EXACT" => Some(with_lane_exact(on, false, f)),
        "LARP_HALF_EXACT" => Some(with_half_exact(on, false, f)),
        "LARP_OMOD_ZERO" => Some(with_omod_zero(on, false, f)),
        "LARP_WAVE_WHOLE" => Some(with_wave_whole(if on { WAVE_WHOLE } else { WAVE_AS_IS }, f)),
        "LARP_WAVE_ORDER" => Some(with_wave_order(on, f)),
        "LARP_CONST_EXACT" => Some(with_const_exact(on, f)),
        "LARP_GATHER_BITS" => Some(with_gather_bits(on, false, f)),
        "LARP_DENORM_EXACT" => Some(with_denorm_exact(on, false, f)),
        "LARP_MED3_ZERO" => Some(with_med3_zero(on, false, f)),
        "LARP_BVH_BOX_EXACT" => Some(with_bvh_box_exact(on, false, f)),
        "LARP_MASK_JOINS" => Some(with_mask_joins(on, false, f)),
        "LARP_PROVEN_READS" => Some(with_proven_reads(on, f)),
        _ => None,
    }
}

/// The switches of this file, for [`crate::key_value`]: set to an off word, each is keyed
/// as unset.
pub(crate) const SWITCHES: &[&str] =
    &["LARP_SMEM_VEC", "LARP_FIRST_LANE_SELECT", "LARP_VODKA_PASSES", "LARP_FMA_SPLIT", "LARP_FAST_FP", "LARP_EXCHANGE_PAIR", "LARP_MESH_PASSES", "LARP_FMA_PRECISE", "LARP_LANE_EXACT", "LARP_HALF_EXACT", "LARP_OMOD_ZERO", "LARP_GATHER_BITS", "LARP_DENORM_EXACT", "LARP_MED3_ZERO", "LARP_BVH_BOX_EXACT", "LARP_MASK_JOINS", "LARP_PROVEN_READS"];

// ---- `LARP_XLATE_SCOPE` (TRANSLATOR-GAPS): the switches above, WAVE-TICKET's and the
// own-leads flags for some programs only ----
//
// Measured 12-13 (n28-all): the ten translator switches of the day set for a whole run
// changed the translation of nearly every program, so 104,512 pipelines were queued for the
// driver and the run gave no frame time. A scope names the programs they act on; every
// other program is translated, and keyed, as with them unset, so a run translates again
// and has the driver compile only what the scope names.

/// The switches a scope governs that are in [`crate::SWITCHES`]: under a scope each is
/// keyed as unset for the run ([`crate::switch_key_value`]) and enters the keys of the
/// programs in scope ([`scope_key`]).
pub const SCOPED_KEYED: &[&str] = &[
    "LARP_WAVE_TICKET_LEADER",
    "LARP_WAVE_TICKET_SHORT",
    "LARP_WAVE_TICKET_ONE",
    "LARP_SMEM_VEC",
    "LARP_FIRST_LANE_SELECT",
    "LARP_VODKA_PASSES",
    "LARP_FMA_SPLIT",
    "LARP_FAST_FP",
    "LARP_EXCHANGE_PAIR",
    "LARP_MESH_PASSES",
    "LARP_FMA_PRECISE",
    "LARP_LANE_EXACT",
    "LARP_HALF_EXACT",
    "LARP_OMOD_ZERO",
    "LARP_GATHER_BITS",
    "LARP_DENORM_EXACT",
    "LARP_MED3_ZERO",
    "LARP_BVH_BOX_EXACT",
    "LARP_MASK_JOINS",
    "LARP_PROVEN_READS",
];

/// The switches a scope governs that `by_hash::own_flags` keys per program already
/// (`by_hash::rules_for`): under a scope a program outside it has none of them.
pub const SCOPED_OWN: &[&str] =
    &["LARP_LOAD_SPEC_BUDGET", "LARP_LIVERY_MASK", "LARP_UNIFORM_JOINS", "LARP_LICM_PRESSURE", "LARP_DOM_PRESSURE"];

/// What `LARP_XLATE_SCOPE` names: whole stages and programs by the first digits of their
/// hash (`by_hash::hash`, the sixteen hex digits the card-time lines print).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Scope {
    /// The stages wholly in scope, a bit each ([`stage_bit`]).
    stages: u8,
    /// Hash prefixes: the digits as a number, and how many there are (4 to 16).
    prefixes: Vec<(u64, u8)>,
    /// The items that are neither: with one, nothing is in scope ([`Scope::admits`]).
    refused: Vec<String>,
}

fn stage_bit(stage: crate::HwStage) -> u8 {
    match stage {
        crate::HwStage::Cs => 1,
        crate::HwStage::Ps => 2,
        crate::HwStage::Ms => 4,
        crate::HwStage::Vs => 8,
        _ => 0,
    }
}

impl Scope {
    /// Whether the program of hash `h` and stage `stage` (none: it does not parse) is in
    /// scope: its stage is named, or its hash begins with a named prefix. With an item that
    /// was not understood nothing is: a typing error translates no program otherwise, and
    /// never every one.
    pub fn admits(&self, h: u64, stage: Option<crate::HwStage>) -> bool {
        self.refused.is_empty()
            && (stage.is_some_and(|s| self.stages & stage_bit(s) != 0)
                || self.prefixes.iter().any(|&(p, n)| h >> (64 - 4 * u32::from(n)) == p))
    }

    /// Whether it names programs by hash and nothing else (no stage, nothing refused).
    pub(super) fn only_programs(&self) -> bool {
        self.stages == 0 && self.refused.is_empty() && !self.prefixes.is_empty()
    }

    /// The items that were not understood.
    pub fn refused(&self) -> &[String] {
        &self.refused
    }

    /// For a log line: the stages, how many prefixes, what was refused.
    pub fn describe(&self) -> String {
        let stages: Vec<&str> = [(1, "compute"), (2, "pixel"), (4, "mesh"), (8, "vertex")]
            .iter()
            .filter(|(bit, _)| self.stages & bit != 0)
            .map(|(_, name)| *name)
            .collect();
        let mut out = format!("stages [{}], {} program prefix(es)", stages.join(" "), self.prefixes.len());
        if !self.refused.is_empty() {
            out.push_str(&format!("; NOT UNDERSTOOD {:?}: nothing is in scope", self.refused));
        }
        out
    }
}

/// `LARP_XLATE_SCOPE`'s value `v` as a scope. Unset, empty or an off word (`0`, `off`,
/// `false`, `no`): none, the governed switches act on every program as before. Else items
/// separated by commas, semicolons, `+` or spaces: a stage (`compute`, `pixel`, `mesh`,
/// `vertex`, or `cs`, `ps`, `ms`, `vs`) or the first 4 to 16 hex digits of a program's hash.
pub fn scope_of(v: Option<&str>) -> Option<Scope> {
    let v = v?.trim();
    if ["", "0", "off", "false", "no"].iter().any(|w| v.eq_ignore_ascii_case(w)) {
        return None;
    }
    let mut scope = Scope::default();
    for item in v.split([',', ';', '+', ' ', '\t']).map(str::trim).filter(|i| !i.is_empty()) {
        match item.to_ascii_lowercase().as_str() {
            "compute" | "cs" => scope.stages |= 1,
            "pixel" | "ps" => scope.stages |= 2,
            "mesh" | "ms" => scope.stages |= 4,
            "vertex" | "vs" => scope.stages |= 8,
            hex if (4..=16).contains(&hex.len()) && hex.bytes().all(|b| b.is_ascii_hexdigit()) => {
                let p = u64::from_str_radix(hex, 16).expect("hex digits");
                if !scope.prefixes.contains(&(p, hex.len() as u8)) {
                    scope.prefixes.push((p, hex.len() as u8));
                }
            }
            _ => scope.refused.push(item.to_owned()),
        }
    }
    Some(scope)
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: the scope, whatever the environment says (`Some(None)`: none).
    pub(crate) static TEST_SCOPE: std::cell::RefCell<Option<Option<Scope>>> = const { std::cell::RefCell::new(None) };
}

/// Tests: runs `f` with the scope of `value` ([`scope_of`]) on this thread.
#[cfg(test)]
pub(crate) fn with_scope<R>(value: Option<&str>, f: impl FnOnce() -> R) -> R {
    let was = TEST_SCOPE.replace(Some(scope_of(value)));
    let r = f();
    TEST_SCOPE.set(was);
    r
}

/// This run's scope, read once.
fn run_scope() -> Option<&'static Scope> {
    static SCOPE: std::sync::OnceLock<Option<Scope>> = std::sync::OnceLock::new();
    SCOPE.get_or_init(|| scope_of(std::env::var("LARP_XLATE_SCOPE").ok().as_deref())).as_ref()
}

/// `f` of this run's scope (tests: this thread's).
fn scope_with<R>(f: impl FnOnce(Option<&Scope>) -> R) -> R {
    #[cfg(test)]
    if let Some(r) = TEST_SCOPE.with_borrow(|t| t.as_ref().map(|s| s.as_ref().cloned())) {
        return f(r.as_ref());
    }
    f(run_scope())
}

/// Whether `LARP_XLATE_SCOPE` names a scope.
pub fn scope_active() -> bool {
    scope_with(|s| s.is_some())
}

/// The scope as a log line says it; none without one.
pub fn scope_described() -> Option<String> {
    scope_with(|s| s.map(Scope::describe))
}

/// Whether the program of hash `h` and stage `stage` is in this run's scope; false
/// without one (ask [`scope_active`] first: without a scope every program has the switches).
pub fn scope_admits(h: u64, stage: Option<crate::HwStage>) -> bool {
    scope_with(|s| s.is_some_and(|s| s.admits(h, stage)))
}

thread_local! {
    /// Whether the program being emitted on this thread is in scope ([`enter_scope`]).
    static IN_SCOPE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The stage of the program being emitted on this thread ([`enter_scope`]).
    static STAGE: std::cell::Cell<Option<crate::HwStage>> = const { std::cell::Cell::new(None) };
}

/// Restores what held before [`enter_scope`] when dropped.
pub(super) struct EnteredScope(bool, Option<crate::HwStage>);

impl Drop for EnteredScope {
    fn drop(&mut self) {
        IN_SCOPE.set(self.0);
        STAGE.set(self.1);
    }
}

/// The programs in scope emitted since the start (distinct): the positive control
/// ([`scope_count`]).
static SCOPE_SEEN: std::sync::Mutex<Option<std::collections::HashSet<u64>>> = std::sync::Mutex::new(None);

/// Says whether the program of hash `h` and stage `stage` is in scope, for the governed
/// switches read on this thread until the result is dropped ([`lets`]).
pub(super) fn enter_scope(h: u64, stage: crate::HwStage) -> EnteredScope {
    let (active, admitted) = scope_with(|s| (s.is_some(), s.is_some_and(|s| s.admits(h, Some(stage)))));
    if active && admitted {
        if let Ok(mut seen) = SCOPE_SEEN.lock() {
            seen.get_or_insert_with(Default::default).insert(h);
        }
    }
    if vodka_for(h, Some(stage)) {
        if let Ok(mut seen) = VODKA_FOR_SEEN.lock() {
            seen.get_or_insert_with(Default::default).insert(h);
        }
    }
    EnteredScope(IN_SCOPE.replace(admitted), STAGE.replace(Some(stage)))
}

/// The stage of the program being emitted on this thread; none outside [`enter_scope`].
pub(super) fn current_stage() -> Option<crate::HwStage> {
    STAGE.get()
}

/// Whether the governed switches act on the program being emitted on this thread: always
/// without a scope; under one, only inside [`enter_scope`] of a program it admits.
pub(crate) fn lets() -> bool {
    !scope_active() || IN_SCOPE.get()
}

/// Distinct programs in scope emitted since the start; 0 without a scope. 0 under one says
/// no program it names was translated in this run (all were found in the cache, or none is
/// one of the title's).
pub fn scope_count() -> usize {
    SCOPE_SEEN.lock().map_or(0, |s| s.as_ref().map_or(0, |s| s.len()))
}

/// What the governed switches of [`SCOPED_KEYED`] are set to for the run, as the key of a
/// program in scope takes them: none when all are off (the scope then changes no key).
fn scope_settings() -> Option<String> {
    let ticket = super::lower::wave_ticket_raw();
    let (smem, first, vodka, fma, fast) = (smem_vec_raw(), first_lane_select_raw(), vodka_passes_raw(), fma_split_raw(), fast_fp_raw());
    let pair = exchange_pair_raw();
    let passes = mesh_passes_raw();
    let precise = fma_precise_raw();
    let lanes = lane_exact_raw();
    if !(ticket.0 || ticket.1 || ticket.2 || smem || first || vodka != 0 || fma || fast || pair || passes || precise || lanes || half_exact_raw() || omod_zero_raw() || gather_bits_raw() || denorm_exact_raw() || med3_zero_raw() || bvh_box_exact_raw() || mask_joins_raw() || proven_reads_raw()) {
        return None;
    }
    // (`LARP_MESH_PASSES`, `LARP_FMA_PRECISE`, `LARP_LANE_EXACT`, `LARP_HALF_EXACT`,
    // `LARP_OMOD_ZERO`, `LARP_GATHER_BITS`, `LARP_DENORM_EXACT`,
    // `LARP_MED3_ZERO`, `LARP_BVH_BOX_EXACT`, `LARP_MASK_JOINS` and `LARP_PROVEN_READS` are named only when on: the keys of the runs before them stay.)
    let passes = if passes { " mesh_passes=true" } else { "" };
    let precise = if precise { " fma_precise=true" } else { "" };
    let lanes = if lanes { " lane_exact=true" } else { "" };
    let halves = if half_exact_raw() { " half_exact=true" } else { "" };
    let omods = if omod_zero_raw() { " omod_zero=true" } else { "" };
    let gathers = if gather_bits_raw() { " gather_bits=true" } else { "" };
    let denorms = if denorm_exact_raw() { " denorm_exact=true" } else { "" };
    let medians = if med3_zero_raw() { " med3_zero=true" } else { "" };
    let boxes = if bvh_box_exact_raw() { " bvh_box_exact=true" } else { "" };
    let joins = if mask_joins_raw() { " mask_joins=true" } else { "" };
    let proven = if proven_reads_raw() { " proven_reads=true" } else { "" };
    Some(format!("ticket={ticket:?} smem_vec={smem} first_lane={first} vodka={vodka:#x} fma_split={fma} fast_fp={fast} exchange_pair={pair}{passes}{precise}{lanes}{halves}{omods}{gathers}{denorms}{medians}{boxes}{joins}{proven}"))
}

/// The digest `d` of a program's rules (`by_hash::rules_for`) with the scope's part: `d` as
/// it is for a program outside the scope, without a scope, or with every switch of
/// [`SCOPED_KEYED`] off; else `d`, a tag, the switches' settings and the code only they
/// run (`bitcode/opt/vodka.rs`, `bitcode/fastfp.rs`: out of the translator's digest under a
/// scope, [`vodka_code_runs`], [`fast_fp_code_runs`]).
pub(super) fn scope_key(in_scope: bool, d: [u8; 32]) -> [u8; 32] {
    if !in_scope {
        return d;
    }
    let Some(settings) = scope_settings() else { return d };
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_XLATE_SCOPE v1:");
    k.update(settings.as_bytes());
    let texts = [
        (vodka_passes_raw() != 0, include_str!("bitcode/opt/vodka.rs")),
        (fast_fp_raw(), include_str!("bitcode/fastfp.rs")),
    ];
    for (runs, text) in texts {
        k.update(&[u8::from(runs)]);
        if runs {
            let text = crate::key_text(text);
            k.update(&(text.len() as u64).to_le_bytes());
            k.update(text.as_bytes());
        }
    }
    // (only when it runs: the keys of the runs before it stay)
    if proven_reads_raw() {
        k.update(crate::key_text(include_str!("bitcode/proven.rs")).as_bytes());
    }
    *k.finalize().as_bytes()
}
