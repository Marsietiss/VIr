//! Rules for single programs, keyed by hash: what the general forms cannot give a program, and
//! what in its console code justifies the exception. The title is never updated, so a program's
//! code never changes and a rule here is for good. A rule belongs here when only that program
//! needs it; what many programs need is a rule of the translation itself.
//!
//! Three kinds of rule, each with the key available where it is consulted:
//!
//! - Replaced code ([`CODE`]): a stretch of the program's GFX10 code is swapped for other
//!   GFX10 code before the program is decoded (a program may have several such stretches),
//!   on a host of 32-lane waves or on every host as the rule says ([`replace_code`],
//!   consulted from [`crate::native::NativeProgram::patched_code`], which every translation
//!   path builds its IR from). What follows – IR, structurisation, lowering – then treats the
//!   program like any other. The key is the length and FNV-1a of the code, the only bytes
//!   that path holds.
//! - Lowering rules ([`Rules`], [`TABLE`]): what the lowering does differently for the
//!   program ([`rules`], entered in `emit` for every form tried). The key is the first 8
//!   bytes of the BLAKE3 hash of the container's `DXIL` part (the console code and its stage
//!   data): the 16 hex digits whose first 8 the `translate` tool prints as `~code` beside a
//!   container's `#hash`.
//!
//! - Rules by the program's own hash ([`Rule`], [`WHOLE`], [`IDLE_LDS_READS`], and the
//!   lowering lists [`ALIKE`], [`HALF_WAVE_LDS`], [`BATCHED_LANE_READS`], [`COUNTED_VIEWS`],
//!   [`CHOSEN_SAMPLERS`], [`OWN_BARRIERS`], [`ORDERED_VIEWS`], [`EXCHANGED_ADDS`],
//!   [`BOUNDED_SCALAR_READS`], [`STRIPPED_GONE`]): a
//!   form chosen for the program in `emit`, or a lowering detail ([`rule`], [`idle_lds_reads`],
//!   [`lowering`], [`stripped_gone`]: the lists' analyses are general, the lists say for which
//!   programs they are on). The key is the hash a program is known by ([`hash`]): the first 16 hex digits of the BLAKE3 of
//!   its container, which the saved shaders, the logs and the crash reports name it with.
//!
//! Containers that differ only around the code share either of the first two keys, so such a
//! rule holds for each of them; a rule of the third kind is for the one container.

use crate::dxbc::{Container, FourCC};
use crate::ir::Reg;

/// A stretch of one program's code replaced by other code.
pub(crate) struct Code {
    /// The key: the length in bytes and the FNV-1a (64-bit) of the program's GFX10 code as
    /// stored, which is what is replaced. (Containers that differ only around the code share a
    /// rule.)
    pub len: usize,
    pub fnv: u64,
    /// The bytes replaced, `from..to`: `words`, then `s_nop` up to `to`.
    pub from: usize,
    pub to: usize,
    pub words: &'static [u32],
    /// Whether the rule holds on every host, or only on one of 32-lane waves (code that has
    /// no form there; a host with the console's waves runs the title's code as it is).
    pub every_host: bool,
}

/// The table.
pub(crate) const CODE: &[Code] = include!("by_hash/code.rs");

/// The replacement of CS_DefragHeap_ComputeRelocations' scan (0xcc..0x5dc), for the two builds
/// of the program in [`CODE`]: see the comment of the first.
const DEFRAG_SCAN: &[u32] = include!("by_hash/defrag_scan.rs");

/// `LARP_GLASS_HISTORY`'s entries, `careful` then `strong`: the two programs that resolve the
/// reflections on glass over time, keeping more of the history of a still surface and taking no
/// lone sample whole. Consulted as [`CODE`] is, with the switch on only: off, these programs'
/// code and keys are what they are without the list; on, theirs alone change.
pub(crate) const GLASS: [&[Code]; 2] = include!("by_hash/glass_history.rs");

/// The mode of `LARP_GLASS_HISTORY` (read once): an index of [`GLASS`], `None` with the switch
/// off or a word it does not know (`larp-gpu` says so).
fn glass_mode() -> Option<usize> {
    static MODE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    #[cfg(test)]
    if let Some(mode) = TEST_GLASS.get() {
        return mode;
    }
    *MODE.get_or_init(|| std::env::var("LARP_GLASS_HISTORY").ok().and_then(|v| parse_glass(&v)))
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: what [`glass_mode`] gives, whatever the environment says.
    pub(crate) static TEST_GLASS: std::cell::Cell<Option<Option<usize>>> = const { std::cell::Cell::new(None) };
}

const GLASS_MODES: [&str; 2] = ["careful", "strong"];

pub(crate) fn parse_glass(value: &str) -> Option<usize> {
    GLASS_MODES.iter().position(|m| value.trim().eq_ignore_ascii_case(m))
}

/// The mode of `LARP_GLASS_HISTORY` in force, by name.
pub fn glass_history() -> Option<&'static str> {
    glass_mode().map(|m| GLASS_MODES[m])
}

/// `LARP_SHADOW_ATLAS_2806=1`'s rules (VODKA #2806): the two translated writers of the shadow-mask
/// atlas store `round(63 sqrt(v)) << 2 | class`, as the replacements built for the switch do.
/// Consulted as [`CODE`] is, with the switch on only.
pub(crate) const ATLAS_2806: &[Code] = include!("by_hash/atlas_2806.rs");

/// Whether `LARP_SHADOW_ATLAS_2806=1` (read once).
fn atlas_2806() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ATLAS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_SHADOW_ATLAS_2806").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: what [`atlas_2806`] gives, whatever the environment says.
    pub(crate) static TEST_ATLAS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `LARP_GLASS_RAYS`: a program it changes. Consulted beside [`CODE`], with the switch on only:
/// off, these programs' code and keys are what they are without the list; on, theirs alone change.
pub(crate) struct Rays {
    /// The program's hash, for the log.
    pub hash: &'static str,
    /// The key, as [`Code`]'s.
    pub len: usize,
    pub fnv: u64,
    /// What changes in each of [`RAYS_MODES`].
    pub forms: [&'static [Change]; 2],
}

/// Words of a program's code changed for as many others. All changes of a program are made, or
/// none where the code does not hold `was` at one of them.
pub(crate) struct Change {
    pub at: usize,
    pub was: &'static [u32],
    pub now: &'static [u32],
}

/// What the console compiler fills a program's code with behind its end.
const S_CODE_END: u32 = 0xBF9F_0000;

/// The most rays a dispatch may want for the glass to keep all of its own.
const MOST_RAYS: u32 = 1_500_000;

/// `s_branch` at byte `at` to byte `to`.
const fn s_branch(at: usize, to: usize) -> u32 {
    0xBF82_0000 | ((to as i64 - at as i64 - 4) / 4) as u16 as u32
}

/// `LARP_GLASS_RAYS`'s entries: the two programs that cull the reflections' rays by a budget,
/// with the glass free of it (`all`) or its losses spread over the frames (`spread`).
pub(crate) const RAYS: [Rays; 2] = include!("by_hash/glass_rays.rs");

const RAYS_MODES: [&str; 2] = ["all", "spread"];

pub(crate) fn parse_rays(value: &str) -> Option<usize> {
    RAYS_MODES.iter().position(|m| value.trim().eq_ignore_ascii_case(m))
}

/// The mode of `LARP_GLASS_RAYS` (read once): an index of [`RAYS_MODES`], `None` with the switch
/// off or a word it does not know (`larp-gpu` says so).
fn rays_mode() -> Option<usize> {
    static MODE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    #[cfg(test)]
    if let Some(mode) = TEST_RAYS.get() {
        return mode;
    }
    *MODE.get_or_init(|| std::env::var("LARP_GLASS_RAYS").ok().and_then(|v| parse_rays(&v)))
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: what [`rays_mode`] gives, whatever the environment says.
    pub(crate) static TEST_RAYS: std::cell::Cell<Option<Option<usize>>> = const { std::cell::Cell::new(None) };
}

/// The mode of `LARP_GLASS_RAYS` in force, by name.
pub fn glass_rays() -> Option<&'static str> {
    rays_mode().map(|m| RAYS_MODES[m])
}

/// The programs of [`RAYS`] left as the title's because their code was not what the change was
/// written for, a bit each.
static RAYS_REFUSED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether `LARP_GLASS_RAYS` left the program `hash` as the title's: its code did not hold the
/// instructions the change is made of (`larp-gpu` says so, once).
pub fn glass_rays_refused(hash: &str) -> bool {
    let refused = RAYS_REFUSED.load(std::sync::atomic::Ordering::Relaxed);
    RAYS.iter().position(|r| r.hash == hash).is_some_and(|i| refused >> i & 1 == 1)
}

/// Whether `code` holds the words every one of `changes` is written for.
pub(crate) fn holds(code: &[u8], changes: &[Change]) -> bool {
    changes.iter().all(|c| {
        let was = c.was.iter().flat_map(|w| w.to_le_bytes());
        code.get(c.at..c.at + 4 * c.was.len()).is_some_and(|b| b.iter().copied().eq(was)) && c.was.len() == c.now.len()
    })
}

/// What `LARP_REFLECTION_QUALITY` changes in a program of the reflections (`lower/reflections.rs`), by the
/// byte offsets of its instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reflections {
    /// The rays' cull by a budget.
    Cull,
    /// The compares that give a pixel no ray by a dither.
    Masks { tests: [usize; 8] },
    /// The opaque ray set-up: where it forms its place in the table of samples, where which scalar register
    /// holds the frame's number, and whether its random bytes are replaced too.
    OpaqueRays { table: usize, frame: (usize, u8), numbers: bool },
    /// The water's: its two conversions of a random byte.
    WaterRays { numbers: [usize; 2] },
    Resolve(Resolve),
}

/// A resolve of the reflections, by the dwords of its table 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Resolve {
    /// This frame's samples.
    pub samples: u32,
    /// The image it stores to, twice.
    pub outputs: [u32; 2],
    /// The rays' words, read where `shift` is given.
    pub rays: u32,
    /// The layer's rate in the host's word (`REFLECTION_RATES`), where its samples are divided by it
    /// here; the opaque layer's are by the host's own pass.
    pub shift: Option<u32>,
    /// Without a rate, a pixel whose ray was culled keeps the program's own result.
    pub fills: bool,
}

/// A program of `LARP_REFLECTION_QUALITY`: consulted with the switch on only.
pub(crate) struct Reflected {
    pub hash: &'static str,
    pub part: Reflections,
    /// The code's words at the places the change is made at: it is not made where one differs.
    pub words: &'static [(usize, &'static [u32])],
}

pub(crate) const REFLECTED: [Reflected; 9] = include!("by_hash/reflections.rs");

/// `LARP_REFLECTION_QUALITY`: `None` for a word it does not know.
pub(crate) fn parse_reflection_quality(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "off" => Some(false),
        "1" | "on" | "menu" => Some(true),
        _ => None,
    }
}

/// Whether `LARP_REFLECTION_QUALITY` is on (read once): the programs of [`REFLECTED`] take the sampling rates
/// the host gives them. A word it does not know is off (`larp-gpu` says so).
pub fn reflection_quality() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if let Some(on) = TEST_REFLECTIONS.get() {
        return on;
    }
    *ON.get_or_init(|| std::env::var("LARP_REFLECTION_QUALITY").ok().and_then(|v| parse_reflection_quality(&v)) == Some(true))
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: what [`reflection_quality`] gives, whatever the environment says.
    pub(crate) static TEST_REFLECTIONS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The programs of [`REFLECTED`] left as the title's, a bit each ([`reflection_quality_refused`]).
static REFLECTED_REFUSED: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);

/// Whether `LARP_REFLECTION_QUALITY` left the program `hash` as the title's in this process: its code did not
/// hold the instructions the change is made at, or it did not translate with it.
pub fn reflection_quality_refused(hash: &str) -> bool {
    let refused = REFLECTED_REFUSED.load(std::sync::atomic::Ordering::Relaxed);
    REFLECTED.iter().position(|r| r.hash == hash).is_some_and(|i| refused >> i & 1 == 1)
}

pub(super) fn refuse_reflections(h: u64) {
    if let Some(i) = reflected(h) {
        REFLECTED_REFUSED.fetch_or(1 << i, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether `hash` (16 hex digits) is one of the programs `LARP_REFLECTION_QUALITY` changes.
pub fn reflection_program(hash: &str) -> bool {
    REFLECTED.iter().any(|r| r.hash == hash)
}

/// The place of the program `h` in [`REFLECTED`].
fn reflected(h: u64) -> Option<usize> {
    REFLECTED.iter().position(|r| u64::from_str_radix(r.hash, 16) == Ok(h))
}

/// Whether `code` holds what the change `r` is made at.
pub(crate) fn reflected_holds(code: &[u8], r: &Reflected) -> bool {
    r.words.iter().all(|&(at, words)| {
        let was = words.iter().flat_map(|w| w.to_le_bytes());
        code.get(at..at + 4 * words.len()).is_some_and(|b| b.iter().copied().eq(was))
    })
}

const S_NOP: u32 = 0xBF80_0000;

/// The rules of [`CODE`] for a program's GFX10 code as stored, on this host, in the table's
/// order: a program may have several, each a stretch of its own.
fn code_rules(code: &[u8]) -> impl Iterator<Item = &'static Code> {
    let (len, fnv) = (code.len(), code_key(code));
    CODE.iter()
        .chain(glass_mode().into_iter().flat_map(|m| GLASS[m]))
        .chain(atlas_2806().then_some(ATLAS_2806).into_iter().flatten())
        .chain(picture_switches()[2].then_some(SUN_TILE_PACK).into_iter().flatten())
        .filter(|r| r.every_host || super::host_uses_wave32())
        .filter(move |r| r.len == len && r.fnv == fnv)
}

/// `code` (a program's GFX10 code as stored) with what [`CODE`] replaces in that program on
/// this host.
pub(crate) fn replace_code(code: &mut [u8]) {
    let rules: Vec<&Code> = code_rules(code).collect();
    // (`LARP_GLASS_RAYS`'s programs have no rule in the lists)
    for change in program_changes(code) {
        for (i, word) in change.now.iter().enumerate() {
            code[change.at + 4 * i..][..4].copy_from_slice(&word.to_le_bytes());
        }
    }
    for rule in rules {
        let words = rule.words.iter().copied().chain(std::iter::repeat(S_NOP));
        for (at, word) in (rule.from..rule.to).step_by(4).zip(words) {
            code[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
}

/// What [`RAYS`] changes in a program's GFX10 code as stored: nothing with the switch off, in
/// another program, or where the code is not what the change is written for ([`RAYS_REFUSED`]).
fn program_changes(code: &[u8]) -> &'static [Change] {
    let Some(mode) = rays_mode() else { return &[] };
    // (the length first: the key is a walk over the code)
    let Some(i) = RAYS.iter().position(|r| r.len == code.len() && r.fnv == code_key(code)) else { return &[] };
    // `LARP_REFLECTION_QUALITY` changes the same cull at the same instruction and gives the glass its own rate:
    // with it on, it has the program (its change is checked against the title's code).
    if reflection_quality() && REFLECTED.iter().any(|r| r.hash == RAYS[i].hash) {
        return &[];
    }
    let changes = RAYS[i].forms[mode];
    if !holds(code, changes) {
        RAYS_REFUSED.fetch_or(1 << i, std::sync::atomic::Ordering::Relaxed);
        return &[];
    }
    changes
}

/// The FNV-1a (64-bit) of a program's code as stored: with the code's length, the key of a
/// [`Code`] rule.
pub fn code_key(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// What is overridden for one program. The default overrides nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Rules {
    /// `ds_swizzle_b32` gives 0 for a source lane outside EXEC, as the ISA has it (the
    /// instruction reads `thread_valid[j] ? data[j] : 0`), where every lane of the wave walks
    /// the code and EXEC is each lane's guard. Without the rule a swizzle reads whatever the
    /// source lane's register holds.
    pub swizzle_exec: bool,
    /// Registers whose values coming into a join over one of its edges the console never
    /// reads ([`Unread`]): the lowering takes those edges for dead (`Lower::live_edges`), so a
    /// value without a host form there stops nothing. The entry's comment says why no lane
    /// that comes that way reads them.
    pub unread: &'static [Unread],
}

/// Registers no lane carries to a read over one edge into a join: the join's and the
/// predecessor's block, each by the offset of its first instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Unread {
    pub join: usize,
    pub from: usize,
    pub regs: &'static [Reg],
}

/// (code hash, the saved container and the program's name, what is overridden).
const TABLE: &[(u64, &str, Rules)] = include!("by_hash/rules.rs");

/// The key of the program in `c`: see the module notes. None without a `DXIL` part.
fn key(c: &Container) -> Option<u64> {
    let code = c.part(FourCC::DXIL)?.data;
    let hash = blake3::hash(code);
    let mut first = [0u8; 8];
    first.copy_from_slice(&hash.as_bytes()[..8]);
    Some(u64::from_be_bytes(first))
}

/// The rules of the program in `c`.
pub(super) fn rules(c: &Container) -> Rules {
    let Some(key) = key(c) else {
        return Rules::default();
    };
    let Some(row) = TABLE.iter().find(|row| row.0 == key) else {
        return Rules::default();
    };
    row.2
}

thread_local! {
    /// The rules of the program being emitted on this thread ([`enter`]).
    static CURRENT: std::cell::Cell<Rules> =
        const { std::cell::Cell::new(Rules { swizzle_exec: false, unread: &[] }) };
}

/// Restores the rules that held before [`enter`] when dropped.
pub(super) struct Entered(Rules);

impl Drop for Entered {
    fn drop(&mut self) {
        CURRENT.set(self.0);
    }
}

/// Makes `rules` the current ones on this thread until the result is dropped: the lowering
/// reads them ([`current`]) for every form of the program it tries.
pub(super) fn enter(rules: Rules) -> Entered {
    Entered(CURRENT.replace(rules))
}

/// The rules of the program being emitted on this thread; none outside [`enter`].
pub(super) fn current() -> Rules {
    CURRENT.get()
}

thread_local! {
    /// The hash of the program being emitted on this thread ([`enter_hash`]).
    static HASH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Restores the hash that held before [`enter_hash`] when dropped.
pub(super) struct EnteredHash(u64);

impl Drop for EnteredHash {
    fn drop(&mut self) {
        HASH.set(self.0);
    }
}

/// Makes `hash` ([`hash`]) the current program's on this thread until the result is dropped.
pub(super) fn enter_hash(hash: u64) -> EnteredHash {
    EnteredHash(HASH.replace(hash))
}

/// The hash of the program being emitted on this thread; 0 outside [`enter_hash`].
pub(super) fn current_hash() -> u64 {
    HASH.get()
}

/// What is done differently for a program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rule {
    /// A console wave64 compute program whose thread group is one console wave, on a host of
    /// 32-lane waves: the program as it is, with the per-lane branches around its cross-lane
    /// code taken by the whole console wave (`widen` in the parent module) and the two host
    /// waves exchanging through group memory – before the forms that leave skips out and
    /// before any approximate form. For a program whose wave is its unit of work (a tile, a probe):
    /// each half-wave on its own would compute half-tile results.
    WaveWide,
    /// A console wave64 compute program on a host of 32-lane waves: before any other form
    /// for such a host, the program as the console runs it with every thread carrying two
    /// console lanes (`lane_pairs` in the parent module). A host wave then is a whole console
    /// wave and gives the wave-wide values itself: no group barrier, no group memory but the
    /// dword the host waves count themselves with. The entry's comment names the wave-wide
    /// values and why each half-wave's own would be wrong.
    LanePairs,
    /// A console wave64 compute program whose thread group is one console wave, on a host of
    /// 32-lane waves: before any approximate form, the program as the console runs it. The
    /// per-lane branches around its wave-wide values are taken by the whole console wave
    /// (`widen` in the parent module, on the program with every skip left in), and the two
    /// host waves exchange those values through group memory. The entry's comment names the
    /// wave-wide values and why each half-wave's own would be wrong.
    ///
    /// Unlike [`Rule::WaveWide`] it is tried after the exact forms, with the resources
    /// (waterfall proofs) tracked on the per-lane form of the program and with the lowering's
    /// rules for console branches (`lower::with_console_branches`: lane loops kept whole in
    /// their regions, values made of scalars read without an exchange).
    ConsoleBranches,
    /// A console wave64 compute program whose thread group is one console wave, on a host of
    /// 32-lane waves: the program as it is, with the per-lane branches around its cross-lane
    /// code taken by the whole console wave (`widen` in the parent module) and the two host
    /// waves exchanging through group memory – before the forms that leave skips out and
    /// before any approximate form – and its first-lane reads of values made of scalars alone
    /// given as what each thread's scalars make (`lower::with_made`, `made`), with no
    /// exchange. For a program whose wave is its unit of work: each half-wave on its own would
    /// compute half-wave results.
    ///
    /// Not `emit`'s own wave-wide form, which starts from the program with its skips left
    /// out: there a wave with no lane in EXEC walks into loops the console never enters with
    /// EXEC empty, and a loop left by a VCC test (`s_cbranch_vccz` back while no lane's compare
    /// holds) never ends, since no lane's compare can hold. It runs to the iteration limit
    /// with every group barrier inside it, which is what stood on the card in four runs
    /// (`ptfx_CS_lightAtlas_Sprite`, 0x3898..0x612c, entered with the skip at 0x377c gone).
    WaveWideMade,
    /// A console wave64 compute program on a host of 32-lane waves whose only wave-wide values
    /// are the allocation idiom's (`lower::wave_local` proves it, or the rule does nothing):
    /// before any other form, each host wave as a wave of its own (`lower::with_local_waves`).
    /// Each host wave counts its own lanes and reserves its own slots with its own atomic add:
    /// no group barrier and no group memory but the dword the host waves count themselves with.
    /// For a program whose first form translates, with the two host waves exchanging lane masks
    /// and the reservation's base through group memory, and loses one host wave's slots on a
    /// host: the entry's comment says what was seen.
    LocalWaves,
}

const WHOLE: &[(u64, Rule)] = include!("by_hash/whole.rs");

/// Programs whose LDS reads stay inside the group's memory in the lanes outside EXEC
/// (`lower::with_idle_lds_reads`). Each of them runs on a host of 32-lane waves in a form that
/// leaves skips or early-outs out, so that every lane walks to the group barriers its LDS
/// accesses need; the lanes the console keeps out of a region then stand at its `ds_read`s
/// with whatever their address registers last held (the places of each program with its
/// entries).
// The same holds for every program that reads LDS under a guard; the rule is by hash only so
// that the other programs' translations stay as they are.
const IDLE_LDS_READS: &[u64] = include!("by_hash/idle_lds_reads.rs");

/// Whether the program in `c` is one of [`IDLE_LDS_READS`].
pub(super) fn idle_lds_reads(c: &Container) -> bool {
    idle_lds_reads_of(hash(c))
}

fn idle_lds_reads_of(h: u64) -> bool {
    IDLE_LDS_READS.contains(&h)
}

/// Programs that are one console wave per group and keep wave-uniform data in VGPRs: the
/// lowering asks [`super::alike`] what every lane of the console wave holds alike and which
/// blocks the wave reaches together, instead of the plainer `lower::lane_uniform` and
/// `lower::all_lane_blocks`. A first-lane read of a value alike in every lane is then the
/// lane's own value (no exchange), and a branch on such values is one the wave takes
/// together (the two host waves can meet behind it).
const ALIKE: &[u64] = include!("by_hash/alike.rs");

/// Programs whose LDS is read and written in one lane-branch region that only lanes of one
/// half of the console wave enter (`lower::lds_meetings` with the lane's number): one host wave
/// holds all of them, and the halves meet before and after the region.
const HALF_WAVE_LDS: &[u64] = include!("by_hash/half_wave_lds.rs");

/// Programs whose lane reads (`v_readlane_b32` at a lane of the other host wave, in a block
/// every lane runs) that stand together in one block share their two group barriers, one LDS
/// dword each (`Lower::lane_reads`).
const BATCHED_LANE_READS: &[u64] = include!("by_hash/batched_lane_reads.rs");

/// Programs that load a 4-dword buffer view from their table only to read its record count
/// (dword 2) as a number, and use the view for nothing else (`Lower::descriptor_data`): the
/// count is the host view's size over the stride of the program's used-resource entry, as for
/// a view an instruction uses.
const COUNTED_VIEWS: &[u64] = include!("by_hash/counted_views.rs");

/// Programs whose immediate sampler is one of two constants by the branch the wave took
/// (`Lower::chosen_samplers`): each constant gets a static sampler of its own, the sample is made
/// with each at the same place and coordinates, and each channel is taken from the sample of the
/// edge the wave came into the join by. The host has no sampler handle that control flow picks
/// (neither a phi nor a select of handles), so the program does not translate otherwise. What
/// the console code does, and the places of each program: with the entries.
const CHOSEN_SAMPLERS: &[u64] = include!("by_hash/chosen_samplers.rs");

/// Programs of several console waves per group, on a host of 32-lane waves, whose LDS needs no
/// barrier beyond the console's own when each host wave runs as a wave of its own (local waves,
/// `lower::with_local_waves`): between two of the console's `s_barrier`s, every LDS dword that
/// one lane writes and another lane reads is touched only by atomics, or by one lane alone. The
/// two host waves of a console wave then keep every order the program relies on without the
/// group barriers a console wave split in two otherwise gets before its LDS accesses
/// (`lower::lds_meetings`), and the wave-wide values are the allocation idiom's, whose
/// reservation may be an atomic add on a counter in LDS (`lower::wave_local`), shared by the
/// whole group as a buffer counter is by every group. These programs' local waves reserve no
/// exchange dwords. (The host waves' own count, `wave_base`, keeps its barrier in the prologue.)
///
/// The number is the LDS the program's own arrays take, in dwords (the console allocates in
/// 512-byte steps): the dword the host waves count themselves with (`wave_base`) goes after it,
/// inside the 32 KiB a host group may have. Every form of the program gets its LDS cut to that
/// number, so the program must not reach past it: say in the entry what bounds its addresses.
const OWN_BARRIERS: &[(u64, u32)] = include!("by_hash/own_barriers.rs");

/// Pixel programs whose unordered views are all rasterizer ordered on the console (its
/// primitive-ordered section, which waits for the earlier overlapping waves before it reads
/// and writes them): every UAV handle of the program is declared rasterizer ordered
/// (`Shader::heap_handle`). What in the console code shows which views the section orders:
/// with the entries.
const ORDERED_VIEWS: &[u64] = include!("by_hash/ordered_views.rs");

/// Compute programs whose LDS atomic adds (`ds_add_u32`, `ds_add_rtn_u32`) are emitted as a
/// compare-exchange loop on the dword (`lower::Lower::lds_exchanged_add`) instead of an
/// `atomicrmw add`: the same value stored, the same old value returned, for a host driver that
/// refuses the pipeline of the program with the atomic add. What the program adds and what
/// the driver refuses: with the entries.
const EXCHANGED_ADDS: &[u64] = include!("by_hash/exchanged_adds.rs");

/// Programs whose scalar buffer reads (`s_buffer_load_dword*`) of a table's SRV at an offset
/// the code computes must stop at the title's view (`Lower::smem`): each such entry is taken
/// as a slot alone (`HostShader::slot_views`), so the host binds a raw view with the title's
/// bounds and D3D12 gives zero past it, as the console's range check does. Elsewhere the
/// entry may be served from the whole-heap view (`BYTES_IN_HEAP`), which keeps the view's
/// start but not its end. What the program reads past its view: with the entries.
const BOUNDED_SCALAR_READS: &[u64] = include!("by_hash/bounded_scalar_reads.rs");

/// `LARP_CUBE_ARRAYS`: programs with a sample of the console's 2D array dimension that reads a cube
/// array: the code adds 8 times the slice to the face, and the title binds a cube array view. Each
/// entry names that one sample's byte offset (`lower::array_kind`).
const CUBE_ARRAYS: &[(u64, usize)] = include!("by_hash/cube_arrays.rs");

/// `LARP_ROUNDED_POINT_SAMPLES`: programs whose point samples must round to the nearest texel at a
/// texel's corner, as the console's sampler does with its truncation bit clear.
const ROUNDED_POINT_SAMPLES: &[u64] = include!("by_hash/rounded_point_samples.rs");

/// `LARP_SUN_TILE_PACK` (VODKA, from nerofrizzy/Whiskey v0.1.1, GPL-3.0): 2f03a2df10503cef keeps the
/// low nibble of its OR reduction (s20) in s9 before the load at 0x1334 replaces s20, and packs
/// s8 + 16 * s9 for the store at 0x13e4. Consulted as [`CODE`] is, with the switch on only.
pub(crate) const SUN_TILE_PACK: &[Code] = &[
    Code { len: 7424, fnv: 0x7c6d_ae8c_1b0c_607b, from: 0x1330, to: 0x1334, words: &[0x8709_8F14], every_host: true },
    Code { len: 7424, fnv: 0x7c6d_ae8c_1b0c_607b, from: 0x1354, to: 0x1358, words: &[0x98AE_0809], every_host: true },
];

/// The three picture switches above (cube arrays, rounded points, sun tiles), read once: off unless
/// `1`. They enter the keys of the programs they change alone ([`rules_digest`]).
fn picture_switches() -> [bool; 3] {
    #[cfg(test)]
    if let Some(on) = TEST_PICTURES.get() {
        return on;
    }
    static ON: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        ["LARP_CUBE_ARRAYS", "LARP_ROUNDED_POINT_SAMPLES", "LARP_SUN_TILE_PACK"]
            .map(|name| std::env::var(name).is_ok_and(|v| v.trim() == "1"))
    })
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: what [`picture_switches`] gives, whatever the environment says.
    static TEST_PICTURES: std::cell::Cell<Option<[bool; 3]>> = const { std::cell::Cell::new(None) };
}

/// The lowering details switched on for one program. The default switches nothing on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Lowering {
    /// [`ALIKE`].
    pub alike: bool,
    /// [`HALF_WAVE_LDS`].
    pub halves: bool,
    /// [`BATCHED_LANE_READS`].
    pub batch: bool,
    /// [`COUNTED_VIEWS`].
    pub counted: bool,
    /// [`CHOSEN_SAMPLERS`].
    pub chosen_samplers: bool,
    /// [`OWN_BARRIERS`]: the dwords of LDS the program's own arrays take.
    pub own_barriers: Option<u32>,
    /// [`ORDERED_VIEWS`].
    pub ordered_views: bool,
    /// [`EXCHANGED_ADDS`].
    pub exchanged_adds: bool,
    /// [`BOUNDED_SCALAR_READS`].
    pub bounded_scalar_reads: bool,
    /// [`CUBE_ARRAYS`]: the sample's byte offset.
    pub cube_array_sample: Option<usize>,
    /// [`ROUNDED_POINT_SAMPLES`].
    pub rounded_points: bool,
    /// Table view containing a scalar unsigned UAV: user-data index and table dword.
    pub uint_buffer: Option<(u8, u32)>,
    /// [`REFLECTED`], with its switch on.
    pub reflections: Option<Reflections>,
    /// [`EMIT_LOOPS`], with its switch on: the rounds after which a loop is left.
    pub loop_rounds: Option<u32>,
}

thread_local! {
    static REFLECTION_FALLBACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The ordinary title form is tried only after all modified forms have failed.
pub(super) fn without_reflections<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { REFLECTION_FALLBACK.set(self.0); }
    }
    let _restore = Restore(REFLECTION_FALLBACK.replace(true));
    f()
}

/// The lowering details of the program in `c`.
pub(super) fn lowering(c: &Container) -> Lowering {
    let h = hash(c);
    let mut l = lowering_of(h);
    if REFLECTION_FALLBACK.get() {
        l.reflections = None;
        return l;
    }
    if l.reflections.is_some()
        && let Some(i) = reflected(h)
        && !super::translated_program(c).is_ok_and(|p| reflected_holds(&p.code, &REFLECTED[i]))
    {
        #[cfg(test)] eprintln!("reflection code guard refused {h:016x}");
        refuse_reflections(h);
        l.reflections = None;
    }
    l
}

fn lowering_of(h: u64) -> Lowering {
    Lowering {
        alike: ALIKE.contains(&h),
        halves: HALF_WAVE_LDS.contains(&h),
        batch: BATCHED_LANE_READS.contains(&h),
        counted: COUNTED_VIEWS.contains(&h),
        chosen_samplers: CHOSEN_SAMPLERS.contains(&h),
        own_barriers: OWN_BARRIERS.iter().find(|e| e.0 == h).map(|e| e.1),
        ordered_views: ORDERED_VIEWS.contains(&h),
        exchanged_adds: EXCHANGED_ADDS.contains(&h),
        bounded_scalar_reads: BOUNDED_SCALAR_READS.contains(&h),
        cube_array_sample: CUBE_ARRAYS.iter().find(|e| e.0 == h && picture_switches()[0]).map(|e| e.1),
        rounded_points: ROUNDED_POINT_SAMPLES.contains(&h) && picture_switches()[1],
        // The shadow and raster classifiers access packed tile flags through R32_UINT.
        uint_buffer: matches!(h, 0x9991e29feaa26e3e | 0x67353810417f6c19 | 0x4e9b58cc637d9272)
            .then_some((4, 480)),
        reflections: if reflection_quality() { reflected(h).map(|i| REFLECTED[i].part) } else { None },
        loop_rounds: emit_rounds_of(h),
    }
}

thread_local! {
    /// The lowering details of the program being emitted on this thread ([`enter_lowering`]).
    static LOWERING: std::cell::Cell<Lowering> =
        const { std::cell::Cell::new(Lowering {
            alike: false,
            halves: false,
            batch: false,
            counted: false,
            chosen_samplers: false,
            own_barriers: None,
            ordered_views: false,
            exchanged_adds: false,
            bounded_scalar_reads: false,
            cube_array_sample: None,
            rounded_points: false,
            uint_buffer: None,
            reflections: None,
            loop_rounds: None,
        }) };
}

/// Restores the details that held before [`enter_lowering`] when dropped.
pub(super) struct EnteredLowering(Lowering);

impl Drop for EnteredLowering {
    fn drop(&mut self) {
        LOWERING.set(self.0);
    }
}

/// Makes `l` the current details on this thread until the result is dropped: the lowering
/// reads them ([`current_lowering`]) for every form of the program it tries.
pub(super) fn enter_lowering(l: Lowering) -> EnteredLowering {
    EnteredLowering(LOWERING.replace(l))
}

/// The lowering details of the program being emitted on this thread; none outside
/// [`enter_lowering`].
pub(super) fn current_lowering() -> Lowering {
    LOWERING.get()
}

/// Programs whose stripped forms (`ir::without_early_outs`, `ir::without_skips`, alone or under
/// the wave-wide branches) keep each `s_cbranch_execz` they leave out as a mark, and keep a wave
/// that has no lane left there from what the console does not run behind it (`ir::gone_on`,
/// `lower::Lower::gone`): at an early-out it ends; behind a skip it loads and stores nothing and
/// leaves every loop at its next test. What in the console code asks for it: with the entries.
///
/// Keyed by hash so that no other program reaches the code: CS_ClusterLightsWorldSpace
/// (d3e5b737ea7cc150), whose APPROXIMATE local-waves form also leaves early-outs out, chose
/// another form with it and stays as it was.
pub(super) const STRIPPED_GONE: &[u64] = include!("by_hash/stripped_gone.rs");

/// Whether the program in `c` is one of [`STRIPPED_GONE`].
pub(super) fn stripped_gone(c: &Container) -> bool {
    stripped_gone_of(hash(c))
}

fn stripped_gone_of(h: u64) -> bool {
    STRIPPED_GONE.contains(&h)
}

/// The hash `c` is known by, as a number (its 16 hex digits).
pub(super) fn hash(c: &Container) -> u64 {
    let h = blake3::hash(c.raw);
    u64::from_be_bytes(h.as_bytes()[..8].try_into().expect("8 bytes"))
}

#[cfg(test)]
thread_local! {
    /// A test's rule for every program it translates, in place of the table's.
    pub(super) static TEST_RULE: std::cell::Cell<Option<Rule>> = const { std::cell::Cell::new(None) };
}

/// The rule for the program in `c`, if it has one.
pub(super) fn rule(c: &Container) -> Option<Rule> {
    #[cfg(test)]
    if let Some(r) = TEST_RULE.get() {
        return Some(r);
    }
    rule_of(hash(c))
}

fn rule_of(h: u64) -> Option<Rule> {
    WHOLE.iter().find(|e| e.0 == h).map(|e| e.1)
}

/// [`rules_for`] of a program no table names.
pub const NO_RULES: [u8; 32] = [0; 32];

fn scoped_digest(cell: &'static std::sync::OnceLock<[u8; 32]>, text: &'static str) -> &'static [u8; 32] {
    cell.get_or_init(|| *blake3::hash(crate::code_key::own_text(text).as_bytes()).as_bytes())
}

fn scoped_rayquery_digest() -> &'static [u8; 32] {
    static DIGEST: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    scoped_digest(&DIGEST, crate::SCOPED_RAYQUERY)
}

fn scoped_alike_digest() -> &'static [u8; 32] {
    static DIGEST: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    scoped_digest(&DIGEST, crate::SCOPED_ALIKE)
}

fn scoped_own_bits_digest() -> &'static [u8; 32] {
    static DIGEST: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    scoped_digest(&DIGEST, crate::SCOPED_OWN_BITS)
}

fn scoped_sites_plan_digest() -> &'static [u8; 32] {
    static DIGEST: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    scoped_digest(&DIGEST, crate::SCOPED_SITES_PLAN)
}

fn scoped_pairs_digest() -> &'static [u8; 32] {
    static DIGEST: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    scoped_digest(&DIGEST, crate::SCOPED_PAIRS)
}

fn scoped_intersect_digest() -> &'static [u8; 32] {
    static DIGEST: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    scoped_digest(&DIGEST, crate::SCOPED_INTERSECT)
}

fn scoped_perm_digest() -> &'static [u8; 32] {
    static DIGEST: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    scoped_digest(&DIGEST, crate::SCOPED_PERM)
}

fn scoped_counted_digest() -> &'static [u8; 32] {
    static DIGEST: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    scoped_digest(&DIGEST, crate::SCOPED_COUNTED)
}

/// A part of the lowering in a file of its own that only some programs can reach (TRANSLATOR-2,
/// 1c): an edit of it changes the keys of those programs and no other.
struct Unit {
    /// What its entry says when it runs ([`unit_ran`]).
    name: &'static str,
    /// Whether a program of this stage (`None`: not known) with these instructions can reach
    /// it. Too narrow, and a translation from before an edit is served: `units_over_the_book`
    /// holds it against what ran.
    reached: fn(Option<crate::native::HwStage>, crate::gfx10::CodeFeatures) -> bool,
    source: &'static str,
}

const UNITS: [Unit; 3] = [
    Unit { name: "group memory", reached: |_, f| f.data_share, source: crate::UNIT_LDS },
    Unit { name: "interpolation", reached: |_, f| f.interpolation, source: crate::UNIT_INTERP },
    Unit { name: "mesh", reached: |stage, _| stage.is_none_or(|s| s == crate::native::HwStage::Ms), source: crate::UNIT_MESH },
];

/// The digest of each unit's source, as the other scoped files have theirs.
fn unit_digest(k: usize) -> &'static [u8; 32] {
    static DIGESTS: [std::sync::OnceLock<[u8; 32]>; UNITS.len()] = [const { std::sync::OnceLock::new() }; UNITS.len()];
    scoped_digest(&DIGESTS[k], UNITS[k].source)
}

#[cfg(test)]
thread_local! {
    /// For the tests: the units that ran on this thread.
    pub(super) static UNITS_RUN: std::cell::RefCell<std::collections::BTreeSet<&'static str>> = const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
    /// For the tests: the unit whose source counts as edited in the keys this thread makes.
    pub(super) static UNIT_EDITED: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// For the tests: the units' names, in the order of their tags.
#[cfg(test)]
pub(super) fn unit_names() -> [&'static str; UNITS.len()] {
    UNITS.map(|u| u.name)
}

/// For the tests: unit `name` runs.
#[cfg(test)]
pub(crate) fn unit_ran(name: &'static str) {
    UNITS_RUN.with_borrow_mut(|u| u.insert(name));
}

/// For the tests: the units in the key of a program with this code.
#[cfg(test)]
pub(super) fn units_keyed(stage: Option<crate::native::HwStage>, features: crate::gfx10::CodeFeatures) -> std::collections::BTreeSet<&'static str> {
    UNITS.iter().filter(|u| (u.reached)(stage, features)).map(|u| u.name).collect()
}

pub(super) fn tag13_gate(program: &crate::native::NativeProgram, host_wave32: bool) -> bool {
    host_wave32
        && program.wave64
        && matches!(
            program.io,
            crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() > 32
        )
}

/// The rules by hash and optional subsystem sources that apply to `container`,
/// as one digest (tags 1–7, 18 and 19 for rules/tables, and tags 11–17 for scoped
/// subsystems: `rayquery.rs` + `sites/plan.rs` for `sites`, `alike.rs` for
/// `ALIKE`, `own_bits.rs` for wave64 CS > 32 threads on wave32 hosts,
/// `bitcode/pairs.rs` for `Rule::LanePairs` on wave64 CS targeting wave32,
/// `intersect.rs` for BVH ops, `lower/perm.rs` for `v_perm_b32`/`v_movrel*`,
/// and `counted.rs` for backward branches); [`NO_RULES`] when none applies.
pub fn rules_for(container: &[u8]) -> [u8; 32] {
    let Ok(c) = Container::parse(container) else {
        return NO_RULES;
    };
    let h = hash(&c);
    let program = super::translated_program(&c).ok();
    let r = rules(&c);
    let d = rules_digest(
        h,
        program.as_ref(),
        r,
        super::host_uses_wave32(),
        #[cfg(test)]
        None,
    );
    // TRANSLATOR-2 (`LARP_CACHE_KEY_CODE`): this file's code, only in the keys of the programs
    // it names; off, it is in the translator's digest and `d` is as it was.
    let d = if crate::code_key::code_key() && named(h, program.as_ref(), r) { own_code_keyed(d) } else { d };
    let d = super::bitcode::cut2_3b8e::keyed(h, super::bitcode::cut2_d4f7::keyed(h, super::bitcode::cut2_de41::keyed(h, best_keyed(h, native_ir_keyed(h, d)))));
    // `LARP_XLATE_SCOPE` (`ports`): under a scope a program outside it is keyed as with the
    // governed switches unset, one in it takes them in its own key
    let scoped = super::ports::scope_active();
    let in_scope = scoped && super::ports::scope_admits(h, program.as_ref().map(|p| p.stage));
    let d = super::ports::scope_key(in_scope, d);
    let d = skip_keyed(h, d);
    let d = wave_keyed(h, program.as_ref(), !scoped || in_scope, d);
    let d = constants_keyed(program.as_ref(), !scoped || in_scope, d);
    let d = channels_keyed(program.as_ref(), !scoped || in_scope, d);
    let d = index_keyed(program.as_ref(), !scoped || in_scope, d);
    let d = gone_keyed(h, program.as_ref(), !scoped || in_scope, super::host_uses_wave32(), d);
    let d = bases_keyed(super::xcost::view_bases_names(h, program.as_ref().map(|p| p.stage)), d);
    let d = rows_keyed(super::xcost::row_joins_names(h, program.as_ref().map(|p| p.stage)), d);
    let d = ties_keyed(super::xcost::half_ties_names(h, program.as_ref().map(|p| p.stage)), d);
    let d = lean_keyed(super::xcost::half_lean_names(h, program.as_ref().map(|p| p.stage)), d);
    let d = vodka_keyed(super::ports::vodka_for(h, program.as_ref().map(|p| p.stage)), d);
    let d = super::lower::table_words_keyed(super::lower::table_words_for(h, program.as_ref().map(|p| p.stage)), d);
    let d = super::lower::view_shifts_keyed(super::lower::view_shifts_for(h, program.as_ref().map(|p| p.stage)), d);
    let mesh = program.as_ref().is_some_and(|p| p.stage == crate::HwStage::Ms);
    let d = reads_keyed(mesh && (!scoped || in_scope), d);
    let d = super::bitcode::cut2_0144::keyed(h, d);
    let d = super::bitcode::cut2_d4fx::keyed(h, d);
    let d = super::bitcode::reg_budget::keyed(h, d);
    let d = super::lower::root_views_except_keyed(h, d);
    let d = super::bitcode::loop_ver::keyed(h, d);
    let d = super::bitcode::mesh_once::keyed(h, d);
    let d = super::bitcode::few_inputs::keyed(h, d);
    let d = super::mesh_fp16::keyed(h, d);
    let flags = if scoped && !in_scope { 0 } else { own_flags(h) };
    if flags == 0 { return d; }
    let mut key = blake3::Hasher::new();
    key.update(&d);
    key.update(b"own-leads-v1");
    key.update(&[flags]);
    for source in [include_str!("bitcode/latency.rs"), include_str!("bitcode/spec.rs"), include_str!("bitcode/uniform.rs"), include_str!("bitcode/opt.rs")] {
        key.update(crate::code_key::own_text(source).as_bytes());
    }
    // the pressure accounting reads the liveness of `bitcode/sink.rs`
    if flags & (LICM_PRESSURE | DOM_PRESSURE) != 0 {
        key.update(crate::code_key::own_text(include_str!("bitcode/sink.rs")).as_bytes());
    }
    *key.finalize().as_bytes()
}

/// `LARP_MESH_LOOP_READS` (DRAW-TIME-1): with it on, a mesh program it may act on (`acts`)
/// takes a tag in its own key; every other digest is `d` as it was.
pub(super) fn reads_keyed(acts: bool, d: [u8; 32]) -> [u8; 32] {
    if !acts || !super::xcost::mesh_loop_reads_run() {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_MESH_LOOP_READS v1");
    *k.finalize().as_bytes()
}

/// `LARP_WAVE_WHOLE` and `LARP_WAVE_ORDER` (TRANSLATOR-2): a program they can change (where the
/// switches act on it, `acts`) takes them in its own key; every other digest is `d` as it was, so
/// setting them translates again only those programs.
pub(super) fn wave_keyed(h: u64, program: Option<&crate::native::NativeProgram>, acts: bool, d: [u8; 32]) -> [u8; 32] {
    if !acts {
        return d;
    }
    let whole = super::ports::wave_whole_key(h);
    let order = super::ports::wave_order_raw() && program.is_none_or(super::ports::float_extremes);
    if whole.is_none() && !order {
        return d;
    }
    wave_key(d, order, whole, scoped_pairs_digest(), scoped_alike_digest())
}

/// `LARP_CONST_EXACT` (TRANSLATOR-2): a program that holds a constant it reads otherwise (where
/// the switch acts on it, `acts`) takes a tag in its own key; every other digest is `d` as it was.
pub(super) fn constants_keyed(program: Option<&crate::native::NativeProgram>, acts: bool, d: [u8; 32]) -> [u8; 32] {
    if !acts || !super::ports::const_exact_raw() || !program.is_none_or(super::ports::odd_constants) {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_CONST_EXACT v1");
    *k.finalize().as_bytes()
}

/// `LARP_INDEX_WRAP` (TRANSLATOR-2): a program with a buffer access by index takes a tag in its own
/// key; every other digest is `d` as it was. (A program that cannot be read is keyed.)
pub(super) fn index_keyed(program: Option<&crate::native::NativeProgram>, acts: bool, d: [u8; 32]) -> [u8; 32] {
    if !acts || !super::ports::index_wrap_raw() || !program.is_none_or(|p| indexes_buffers(&p.patched_code())) {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_INDEX_WRAP v1");
    *k.finalize().as_bytes()
}

/// Whether `code` holds a buffer instruction with an index (MUBUF or MTBUF with `idxen`, bit 13 of
/// its first word); code that does not decode counts as one.
pub(super) fn indexes_buffers(code: &[u8]) -> bool {
    use crate::gfx10::Encoding;
    crate::gfx10::decode(code).map_or(true, |list| {
        list.iter().any(|i| matches!(i.encoding, Encoding::Mubuf | Encoding::Mtbuf) && i.words.first().is_some_and(|w| w >> 13 & 1 == 1))
    })
}

/// `LARP_EXPORT_CHANNELS` (TRANSLATOR-2): a pixel program with a channel it adds takes a tag in its
/// own key; every other digest is `d` as it was.
pub(super) fn channels_keyed(program: Option<&crate::native::NativeProgram>, acts: bool, d: [u8; 32]) -> [u8; 32] {
    if !acts || !super::ports::export_channels_raw() || !program.is_some_and(|p| p.completed_exports().next().is_some()) {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_EXPORT_CHANNELS v1");
    *k.finalize().as_bytes()
}

/// `LARP_GONE_ALL` (TRANSLATOR-2): a program whose stripped forms it can change (a compute program of
/// 64-lane waves on a host of 32-lane ones that [`STRIPPED_GONE`] does not name) takes a tag in its own
/// key; every other digest is `d` as it was.
pub(super) fn gone_keyed(h: u64, program: Option<&crate::native::NativeProgram>, acts: bool, narrow: bool, d: [u8; 32]) -> [u8; 32] {
    let can = narrow && !stripped_gone_of(h) && program.is_none_or(|p| p.stage == crate::HwStage::Cs && p.wave64);
    if !acts || !super::ports::gone_all_raw() || !can {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_GONE_ALL v2");
    *k.finalize().as_bytes()
}

/// The key of a program the two switches can change. The whole-wave forms are made by
/// `bitcode/pairs.rs` and by the proofs of `alike.rs`, which no other key of such a program
/// holds: their text is in it, so that an edit of either translates the program again.
pub(super) fn wave_key(d: [u8; 32], order: bool, whole: Option<&str>, pairs: &[u8; 32], alike: &[u8; 32]) -> [u8; 32] {
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_WAVE_WHOLE, LARP_WAVE_ORDER v2");
    k.update(&[u8::from(order)]);
    if let Some(whole) = whole {
        k.update(whole.as_bytes());
        k.update(pairs);
        k.update(alike);
    }
    *k.finalize().as_bytes()
}

/// `LARP_MESH_LOOP_SKIP` (DRAW-TIME-1): a program the list names takes a tag in its own key;
/// every other program's digest is `d` as it was, so a run with the list set translates
/// again only what it names.
pub(super) fn skip_keyed(h: u64, d: [u8; 32]) -> [u8; 32] {
    if !super::xcost::mesh_loop_skips(h) {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_MESH_LOOP_SKIP v1");
    *k.finalize().as_bytes()
}

/// The particle emitters that place particles on a model's surface (`GpuParticleEmit:
/// CS_Emit_Dynamic_Model*`: the flames along burning cars, objects and people). One console wave of
/// 64 lanes a group, here two host waves of 32 that meet in group memory. Their outer loop takes
/// work from counters there, and the wave leaves it once a vote of the whole wave, which the halves
/// exchange, finds no lane with work left. DropItLikeItsHot counted them in a fire scene (RTX 5080,
/// 1.5 RC5, GPL-3.0-or-later): most walks take a few rounds, 1 to 7 % never see the vote end and
/// run to the compute stage's 4,096, each round a dozen barriers of the whole group. The list, the
/// bound and the switch's name are theirs; the code is ours.
///
/// shortcut: a bound, not the cause. A walk stopped by it was stopped by the stage's before.
const EMIT_LOOPS: [u64; 6] = [
    0x18d9_57e6_2926_ed3e, // CS_Emit_Dynamic_Model
    0x407e_ca66_9212_d400, // CS_Emit_Dynamic_Model_AttachMesh
    0x57f1_b81d_e55c_2842, // CS_Emit_Dynamic_Model_EdgeHashGrid
    0x5e3d_d99e_0f06_7aee, // CS_Emit_Dynamic_Model_AttachMesh_Skinned
    0x9fe7_1156_6bec_0d0a, // CS_Emit_Dynamic_Model_Edge
    0xae0d_eeaf_e219_c15c, // CS_Emit_Dynamic_Model_Skinned
];

/// The most rounds a compute loop takes (`lower::Lower::iteration_limit`).
pub(super) const COMPUTE_ROUNDS: u32 = 1 << 12;

/// `LARP_EMIT_FIX`: the rounds of the loops of [`EMIT_LOOPS`]. `1` or `on`: 256, far above what a
/// walk that ends by itself takes; a number from 2: that many, at most the stage's; anything else
/// and unset: the stage's own.
fn emit_rounds(value: Option<&str>) -> Option<u32> {
    match value.map(str::trim)? {
        "1" | "on" => Some(256),
        v => v.parse().ok().filter(|&n| n >= 2).map(|n: u32| n.min(COMPUTE_ROUNDS)),
    }
}

#[cfg(test)]
thread_local! {
    /// Tests on this thread: [`emit_rounds`] whatever the environment says.
    pub(super) static TEST_EMIT_ROUNDS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// [`emit_rounds`] for the program `h`, if it is one of [`EMIT_LOOPS`].
fn emit_rounds_of(h: u64) -> Option<u32> {
    if !EMIT_LOOPS.contains(&h) {
        return None;
    }
    #[cfg(test)]
    if let Some(n) = TEST_EMIT_ROUNDS.get() {
        return Some(n);
    }
    static ROUNDS: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *ROUNDS.get_or_init(|| emit_rounds(std::env::var("LARP_EMIT_FIX").ok().as_deref()))
}

/// A loop that stands INSIDE another one and takes its count from the title's memory, and the
/// rounds after which it is left: the program, the console offset of the loop's first block, the
/// rounds. The compute stage's 4,096 ([`COMPUTE_ROUNDS`]) bounds one loop, not two that stand in
/// each other: with counts that are not the title's (bytes not there yet, or written anew under a
/// list still to run) such a pair takes 4,096 x 4,096 rounds a lane. That reset the display driver
/// on the bench (22 Dec 16:01, 64 groups, made-up counts in the billions). No switch: with every
/// count the title can mean the bits are the same.
///
/// A loop is listed only where the title's OWN CODE says what its count can be at most, and the
/// bound lies at or above that:
///
/// - CS_Visibility, the loop at 0x1a8 (inside the loop at 0xf8; once a frame, one group of 64
///   lanes). One round a view; the count is the first dword of 16 bytes of the pass's constants,
///   processor-written title memory. Its first instructions take the round's number AND 31 and
///   test that bit of a 32-bit mask: the title cannot mean more than 32 views. (Seen: 3 in ten
///   captures of four sessions, and the buffer of the views' records holds exactly 3.) The loop
///   around it, one round for every 64 items (512 items, 8 rounds, in all ten), keeps the
///   stage's bound: nothing in the code says what its count can be at most. The worst a lane can
///   take is 4,096 x 64 rounds.
///
/// shortcut: a bound, not the cause. Whatever hands such a program counts that are not the
/// title's is still there.
const BOUNDED_LOOPS: [(u64, usize, u32); 1] = [
    (0x369c_be90_6ea7_2764, 0x1a8, 64), // CS_Visibility, a round a view
];

#[cfg(test)]
thread_local! {
    /// Tests on this thread: as before [`BOUNDED_LOOPS`] (no loop takes rounds from it).
    static TEST_NO_BOUNDS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The loop [`BOUNDED_LOOPS`] names in the program `h`: its first block's console offset and
/// its rounds.
fn bound_of(h: u64) -> Option<(usize, u32)> {
    #[cfg(test)]
    if TEST_NO_BOUNDS.get() {
        return None;
    }
    BOUNDED_LOOPS.iter().find(|e| e.0 == h).map(|e| (e.1, e.2))
}

/// The rounds of the loop whose first block lies at console offset `offset` in the program being
/// emitted on this thread, if [`BOUNDED_LOOPS`] names it (`lower::Lower::iteration_limit`).
pub(super) fn bound_rounds_at(offset: usize) -> Option<u32> {
    bound_of(current_hash()).filter(|&(at, _)| at == offset).map(|(_, rounds)| rounds)
}

/// `LARP_VIEW_BASES` (DRAW-TIME-1): a program it names takes a tag and the code of its pass in
/// its own key; every other program's digest is `d` as it was.
pub(super) fn bases_keyed(named: bool, d: [u8; 32]) -> [u8; 32] {
    if !named {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_VIEW_BASES v1");
    for text in [include_str!("bitcode/bases.rs"), include_str!("bitcode/spec.rs")] {
        let text = own_key_text(text);
        k.update(&(text.len() as u64).to_le_bytes());
        k.update(text.as_bytes());
    }
    *k.finalize().as_bytes()
}

/// `LARP_ROW_JOINS` (CARD-NATIVE-1): as [`bases_keyed`], with the code of the pass it runs.
pub(super) fn rows_keyed(named: bool, d: [u8; 32]) -> [u8; 32] {
    if !named {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_ROW_JOINS v1");
    for text in [include_str!("bitcode/rows.rs"), include_str!("bitcode/bases.rs")] {
        let text = own_key_text(text);
        k.update(&(text.len() as u64).to_le_bytes());
        k.update(text.as_bytes());
    }
    *k.finalize().as_bytes()
}

/// `LARP_HALF_TIES` (CARD-NATIVE-1): a program it names takes a tag in its own key (its code
/// is the lowering's, in every key).
pub(super) fn ties_keyed(named: bool, d: [u8; 32]) -> [u8; 32] {
    if !named {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_HALF_TIES v1");
    *k.finalize().as_bytes()
}

/// `LARP_HALF_LEAN` (CARD-NATIVE-1): as [`ties_keyed`].
pub(super) fn lean_keyed(named: bool, d: [u8; 32]) -> [u8; 32] {
    if !named {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_HALF_LEAN v1");
    *k.finalize().as_bytes()
}

/// `LARP_VODKA_FOR` (DRAW-TIME-1): as [`bases_keyed`], with the code of the passes it runs.
pub(super) fn vodka_keyed(named: bool, d: [u8; 32]) -> [u8; 32] {
    if !named {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_VODKA_FOR v2 select trees");
    k.update(own_key_text(include_str!("bitcode/opt/vodka.rs")).as_bytes());
    *k.finalize().as_bytes()
}

pub(crate) const BUDGET: u8 = 1;
pub(crate) const LIVERY: u8 = 2;
pub(crate) const JOINS: u8 = 4;
/// `LARP_LICM_PRESSURE=1` (`bitcode/opt.rs`): `LARP_CUT_LICM` admits a hoist only within a
/// loop's budget of new live words.
pub(crate) const LICM_PRESSURE: u8 = 8;
/// `LARP_DOM_PRESSURE=1` (`bitcode/opt.rs`): `LARP_XLATE_LOADS=dom` keeps a reread in another
/// block where the reuse would hold more words through a high-pressure stretch.
pub(crate) const DOM_PRESSURE: u8 = 16;
#[cfg(test)]
thread_local! {
    /// For tests on this thread: the flags [`own_flags`] reads, whatever the environment says.
    pub(crate) static TEST_OWN_FLAGS: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn own_flags(h: u64) -> u8 {
    static FLAGS: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    #[cfg(test)]
    if let Some(flags) = TEST_OWN_FLAGS.get() {
        return if matches!(h >> 32, 0x19acd330 | 0x3b8e20bf) { flags } else { flags & !LIVERY };
    }
    let flags = *FLAGS.get_or_init(|| {
        let enabled = |name: &str| std::env::var(name).as_deref() == Ok("1");
        u8::from(enabled("LARP_LOAD_SPEC_BUDGET")) * BUDGET
            | u8::from(enabled("LARP_LIVERY_MASK")) * LIVERY
            // On by default since 21 Dec (SWITCH-CLEANUP-2); `0` turns it off.
            | u8::from(crate::on_unless_off("LARP_UNIFORM_JOINS")) * JOINS
            | u8::from(enabled("LARP_LICM_PRESSURE")) * LICM_PRESSURE
            | u8::from(enabled("LARP_DOM_PRESSURE")) * DOM_PRESSURE
    });
    if matches!(h >> 32, 0x19acd330 | 0x3b8e20bf) { flags } else { flags & !LIVERY }
}

pub(crate) fn own(flag: u8) -> bool {
    // (`LARP_XLATE_SCOPE`: for the programs in scope only)
    own_flags(current_hash()) & flag != 0 && super::ports::lets()
}

/// Whether anything this file answers for the program of hash `h` is other than what it
/// answers for a program no table names: the answers a translation asks for ([`replace_code`],
/// [`rules`], [`rule`], [`lowering`], [`idle_lds_reads`], [`stripped_gone`], [`own`]).
fn named(h: u64, program: Option<&crate::native::NativeProgram>, r: Rules) -> bool {
    program.is_some_and(|p| code_rules(&p.code).next().is_some() || !program_changes(&p.code).is_empty())
        || r != Rules::default()
        || rule_of(h).is_some()
        || lowering_of(h) != Lowering::default()
        || idle_lds_reads_of(h)
        || stripped_gone_of(h)
        || bound_of(h).is_some()
        || own_flags(h) != 0
}

/// `d` and this file's code ([`named`]).
fn own_code_keyed(d: [u8; 32]) -> [u8; 32] {
    static CODE: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    let code = CODE.get_or_init(|| *blake3::hash(crate::code_key::code_text(include_str!("by_hash.rs")).as_bytes()).as_bytes());
    let mut k = blake3::Hasher::new();
    k.update(b"TRANSLATOR-2 by_hash.rs");
    k.update(code);
    k.update(&d);
    *k.finalize().as_bytes()
}

/// GPU-RECOMPILE-2: a program listed in `LARP_RECOMPILE=best`'s table (`xcost::best_set`) is
/// translated with its chosen set, so its key takes a tag, the set and the code of every
/// pass a set can run; any other program's digest is `d` as it was.
pub(super) fn best_keyed(h: u64, d: [u8; 32]) -> [u8; 32] {
    let Some(set) = super::xcost::best_set(h) else {
        return d;
    };
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(format!("LARP_RECOMPILE=best:{set:?}").as_bytes());
    for text in [
        include_str!("bitcode/legacy.rs"),
        include_str!("bitcode/spec.rs"),
        include_str!("bitcode/uniform.rs"),
        include_str!("bitcode/remat.rs"),
        include_str!("bitcode/latency.rs"),
        include_str!("bitcode/sink.rs"),
    ]
    .into_iter()
    .chain((set.2 & super::xcost::LOADS_GROUP != 0).then_some(include_str!("bitcode/group.rs")))
    .chain((set.2 & (super::xcost::LOADS_BASES | super::xcost::LOADS_ROWS) != 0).then_some(include_str!("bitcode/bases.rs")))
    .chain((set.2 & super::xcost::LOADS_ROWS != 0).then_some(include_str!("bitcode/rows.rs")))
    {
        let text = own_key_text(text);
        k.update(&(text.len() as u64).to_le_bytes());
        k.update(text.as_bytes());
    }
    *k.finalize().as_bytes()
}

/// What a listed program's key takes of a pass's source: [`crate::key_text`], or its tokens
/// under `LARP_CACHE_KEY_CODE`.
fn own_key_text(text: &str) -> String {
    if crate::code_key::code_key() { crate::code_key::code_text(text) } else { crate::key_text(text) }
}

/// GPU-RECOMPILE-1: a program listed in `LARP_NATIVE_IR` (`xcost::native_ir_listed`) is
/// translated with the exact passes, so its key takes a tag, the f16 form and the passes'
/// code; any other program's digest is `d` as it was.
pub(super) fn native_ir_keyed(h: u64, d: [u8; 32]) -> [u8; 32] {
    if !super::xcost::native_ir_listed(h) {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_NATIVE_IR:legacy,maxmin,clamp,uniform,dom,f16-add");
    for text in [include_str!("bitcode/legacy.rs"), include_str!("bitcode/spec.rs"), include_str!("bitcode/uniform.rs")] {
        let text = own_key_text(text);
        k.update(&(text.len() as u64).to_le_bytes());
        k.update(text.as_bytes());
    }
    *k.finalize().as_bytes()
}

fn rules_digest(
    h: u64,
    program: Option<&crate::native::NativeProgram>,
    r: Rules,
    host_wave32: bool,
    #[cfg(test)] tags: Option<&mut Vec<u64>>,
) -> [u8; 32] {
    rules_digest_with_scoped(
        h,
        program,
        r,
        host_wave32,
        scoped_rayquery_digest(),
        scoped_sites_plan_digest(),
        scoped_alike_digest(),
        scoped_own_bits_digest(),
        scoped_pairs_digest(),
        scoped_intersect_digest(),
        scoped_perm_digest(),
        scoped_counted_digest(),
        #[cfg(test)]
        tags,
    )
}

#[allow(clippy::too_many_arguments)]
fn rules_digest_with_scoped(
    h: u64,
    program: Option<&crate::native::NativeProgram>,
    r: Rules,
    host_wave32: bool,
    scoped_rayquery: &[u8; 32],
    scoped_sites_plan: &[u8; 32],
    scoped_alike: &[u8; 32],
    scoped_own_bits: &[u8; 32],
    scoped_pairs: &[u8; 32],
    scoped_intersect: &[u8; 32],
    scoped_perm: &[u8; 32],
    scoped_counted: &[u8; 32],
    #[cfg(test)] mut tags: Option<&mut Vec<u64>>,
) -> [u8; 32] {
    let mut f = Feed(blake3::Hasher::new());
    let mut any = false;
    macro_rules! push_tag {
        ($tag:expr) => {{
            f.u64($tag);
            #[cfg(test)]
            if let Some(log) = tags.as_deref_mut() {
                log.push($tag);
            }
        }};
    }
    // [`CODE`], by the code of the program `translate` builds from
    // (`NativeProgram::patched_code`), on this host
    for rule in program.into_iter().flat_map(|p| code_rules(&p.code)) {
        let Code { len, fnv, from, to, words, every_host } = rule;
        push_tag!(1);
        f.usize(*len);
        f.u64(*fnv);
        f.usize(*from);
        f.usize(*to);
        f.list(words, |f, &w| f.u32(w));
        f.bool(*every_host);
        any = true;
    }
    // [`RAYS`], by the code and the switch
    for Change { at, was, now } in program.into_iter().flat_map(|p| program_changes(&p.code)) {
        push_tag!(18);
        f.usize(*at);
        f.list(was, |f, &w| f.u32(w));
        f.list(now, |f, &w| f.u32(w));
        any = true;
    }
    // [`TABLE`], by the code's key
    if r != Rules::default() {
        let Rules { swizzle_exec, unread } = r;
        push_tag!(2);
        f.bool(swizzle_exec);
        f.list(unread, |f, u| {
            let Unread { join, from, regs } = u;
            f.usize(*join);
            f.usize(*from);
            f.list(regs, |f, &r| f.reg(r));
        });
        any = true;
    }
    // [`WHOLE`]
    if let Some(rule) = rule_of(h) {
        push_tag!(3);
        f.u64(match rule {
            Rule::WaveWide => 0,
            Rule::LanePairs => 1,
            Rule::ConsoleBranches => 2,
            Rule::WaveWideMade => 3,
            Rule::LocalWaves => 4,
        });
        any = true;
    }
    // the lowering lists
    let l = lowering_of(h);
    if l != Lowering::default() {
        let Lowering {
            alike, halves, batch, counted, chosen_samplers, own_barriers, ordered_views, exchanged_adds,
            bounded_scalar_reads, cube_array_sample, rounded_points, uint_buffer, reflections, loop_rounds,
        } = l;
        push_tag!(4);
        for on in [alike, halves, batch, counted, chosen_samplers] {
            f.bool(on);
        }
        match own_barriers {
            None => f.u64(0),
            Some(dwords) => {
                f.u64(1);
                f.u32(dwords);
            }
        }
        f.bool(ordered_views);
        f.bool(exchanged_adds);
        if let Some((user_data, dword)) = uint_buffer {
            f.u64(8);
            f.u64(u64::from(user_data));
            f.u32(dword);
        }
        // Only when on, so that the digest of every program the list does not name stays
        // as it was.
        if bounded_scalar_reads {
            f.u64(9);
        }
        if let Some(offset) = cube_array_sample {
            f.u64(13);
            f.usize(offset);
        }
        if rounded_points {
            f.u64(15);
        }
        if let Some(rounds) = loop_rounds {
            f.u64(16);
            f.u32(rounds);
        }
        // (the change's places, and the code that makes it)
        if let Some(part) = reflections {
            f.u64(10);
            f.bytes(b"reflection-whole-form-fallback-v2");
            f.bytes(format!("{part:?}").as_bytes());
            if let Some(i) = reflected(h) {
                f.bytes(format!("{:x?}", REFLECTED[i].words).as_bytes());
            }
            f.bytes(crate::code_key::code_text(include_str!("lower/reflections.rs")).as_bytes());
        }
        any = true;
    }
    if idle_lds_reads_of(h) {
        push_tag!(5);
        any = true;
    }
    if stripped_gone_of(h) {
        push_tag!(6);
        any = true;
    }
    // [`BOUNDED_LOOPS`]
    if let Some((at, rounds)) = bound_of(h) {
        push_tag!(19);
        f.usize(at);
        f.u32(rounds);
        any = true;
    }
    // (tag 7 + tag 11 for scoped `emit/rayquery.rs` and `emit/sites/plan.rs`)
    let has_site = super::sites::feed(h, &mut f);
    if has_site {
        #[cfg(test)]
        if let Some(log) = tags.as_deref_mut() {
            log.push(7);
        }
        push_tag!(11);
        f.bytes(scoped_rayquery);
        f.bytes(scoped_sites_plan);
        any = true;
    }
    if l.alike {
        push_tag!(12);
        f.bytes(scoped_alike);
        any = true;
    }
    if program.is_some_and(|p| tag13_gate(p, host_wave32)) {
        push_tag!(13);
        f.bytes(scoped_own_bits);
        any = true;
    }
    if host_wave32
        && rule_of(h) == Some(Rule::LanePairs)
        && program.is_none_or(|p| p.stage == crate::native::HwStage::Cs && p.wave64)
    {
        push_tag!(14);
        f.bytes(scoped_pairs);
        any = true;
    }
    let features = program.map_or(crate::gfx10::CodeFeatures::ALL, |p| {
        crate::gfx10::scan_features(&p.patched_code())
    });
    if features.bvh {
        push_tag!(15);
        f.bytes(scoped_intersect);
        any = true;
    }
    if features.perm_or_indexed_vgpr {
        push_tag!(16);
        f.bytes(scoped_perm);
        any = true;
    }
    if features.backward_branch || has_site {
        push_tag!(17);
        f.bytes(scoped_counted);
        any = true;
    }
    // (the units of the lowering: tags 32 on)
    for (k, unit) in UNITS.iter().enumerate() {
        if (unit.reached)(program.map(|p| p.stage), features) {
            push_tag!(32 + k as u64);
            // (a test edits a unit as a key sees it: another digest for its source)
            #[cfg(test)]
            if UNIT_EDITED.get() == Some(unit.name) {
                f.bytes(blake3::hash(unit_digest(k)).as_bytes());
                any = true;
                continue;
            }
            f.bytes(unit_digest(k));
            any = true;
        }
    }
    if any { *f.0.finalize().as_bytes() } else { NO_RULES }
}

/// The encoding [`rules_for`] digests: every number as 8 bytes little-endian, a list with its
/// length first, a choice by a number of its own.
pub(super) struct Feed(blake3::Hasher);

impl Feed {
    pub(super) fn u64(&mut self, v: u64) {
        self.0.update(&v.to_le_bytes());
    }

    pub(super) fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }

    pub(super) fn u32(&mut self, v: u32) {
        self.u64(u64::from(v));
    }

    pub(super) fn u8(&mut self, v: u8) {
        self.u64(u64::from(v));
    }

    pub(super) fn bool(&mut self, v: bool) {
        self.u64(u64::from(v));
    }

    pub(super) fn reg(&mut self, r: Reg) {
        match r {
            Reg::S(n) => {
                self.u64(0);
                self.u8(n);
            }
            Reg::Scc => self.u64(1),
            Reg::V(n) => {
                self.u64(2);
                self.u8(n);
            }
        }
    }

    pub(super) fn list<T>(&mut self, items: &[T], mut each: impl FnMut(&mut Self, &T)) {
        self.usize(items.len());
        for item in items {
            each(self, item);
        }
    }

    pub(super) fn bytes(&mut self, v: &[u8]) {
        self.usize(v.len());
        self.0.update(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The picture switches change the programs they name, and nothing while they are off.
    #[test]
    fn picture_switches_reach_only_their_programs() {
        struct Off;
        impl Drop for Off {
            fn drop(&mut self) {
                TEST_PICTURES.set(None);
            }
        }
        let _off = Off;
        let atlas = ROUNDED_POINT_SAMPLES[0];
        assert_eq!(CUBE_ARRAYS.len(), 6);
        for on in [false, true] {
            TEST_PICTURES.set(Some([on; 3]));
            for &(h, at) in CUBE_ARRAYS {
                assert_eq!(lowering_of(h).cube_array_sample, on.then_some(at));
            }
            assert_eq!(lowering_of(atlas).rounded_points, on);
            assert_eq!(lowering_of(0), Lowering::default());
            assert!(!lowering_of(atlas ^ 1).rounded_points);
        }
    }

    /// Each program once per table: of a hash [`TABLE`], [`WHOLE`] or [`OWN_BARRIERS`] names
    /// twice only the first entry would be read, and a list that names one twice holds a copy
    /// meant for another program. ([`CODE`] may hold several stretches of one program's code.)
    /// The tables are grouped by program family, not sorted; lookups and [`rules_for`] do not
    /// depend on the order.
    #[test]
    fn tables_name_each_program_once() {
        let tables: [(&str, Vec<u64>); 15] = [
            ("CUBE_ARRAYS", CUBE_ARRAYS.iter().map(|e| e.0).collect()),
            ("ROUNDED_POINT_SAMPLES", ROUNDED_POINT_SAMPLES.to_vec()),
            ("TABLE", TABLE.iter().map(|e| e.0).collect()),
            ("WHOLE", WHOLE.iter().map(|e| e.0).collect()),
            ("OWN_BARRIERS", OWN_BARRIERS.iter().map(|e| e.0).collect()),
            ("IDLE_LDS_READS", IDLE_LDS_READS.to_vec()),
            ("ALIKE", ALIKE.to_vec()),
            ("HALF_WAVE_LDS", HALF_WAVE_LDS.to_vec()),
            ("BATCHED_LANE_READS", BATCHED_LANE_READS.to_vec()),
            ("COUNTED_VIEWS", COUNTED_VIEWS.to_vec()),
            ("CHOSEN_SAMPLERS", CHOSEN_SAMPLERS.to_vec()),
            ("ORDERED_VIEWS", ORDERED_VIEWS.to_vec()),
            ("EXCHANGED_ADDS", EXCHANGED_ADDS.to_vec()),
            ("BOUNDED_SCALAR_READS", BOUNDED_SCALAR_READS.to_vec()),
            ("STRIPPED_GONE", STRIPPED_GONE.to_vec()),
        ];
        for (name, table) in tables {
            let mut seen = std::collections::HashSet::new();
            let twice: Vec<String> = table
                .iter()
                .filter(|&&h| !seen.insert(h))
                .map(|h| format!("{h:016x}"))
                .collect();
            assert!(twice.is_empty(), "{name} names {twice:?} more than once");
        }
    }

    /// `LARP_GLASS_RAYS`: every branch of the changes lands on a word of the change it is meant for
    /// or behind the one it came from, and a program is changed whole or not at all.
    #[test]
    fn the_glass_rays_changes_fit_together() {
        assert_eq!([" all", "Spread", "1", "0", ""].map(parse_rays), [Some(0), Some(1), None, None, None]);
        for r in &RAYS {
            for (mode, changes) in r.forms.iter().enumerate() {
                let mut code = vec![0u8; r.len];
                for c in *changes {
                    for (i, w) in c.was.iter().enumerate() {
                        code[c.at + 4 * i..][..4].copy_from_slice(&w.to_le_bytes());
                    }
                }
                assert!(holds(&code, changes), "{} {mode}", r.hash);
                for c in *changes {
                    // (must fail: one word another)
                    code[c.at] ^= 1;
                    assert!(!holds(&code, changes), "{} {mode}: {:x}", r.hash, c.at);
                    code[c.at] ^= 1;
                }
                assert!(!holds(&code[..r.len - 200], changes), "a shorter program");
                let tail = changes.last().unwrap();
                let inside = |at: usize| at >= tail.at && at < tail.at + 4 * tail.now.len();
                let mut back = Vec::new();
                let mut out = Vec::new();
                for c in *changes {
                    for (i, &w) in c.now.iter().enumerate().filter(|(_, w)| **w >> 16 == 0xBF82) {
                        let at = c.at + 4 * i;
                        let to = (at as i64 + 4 + 4 * i64::from(w as u16 as i16)) as usize;
                        if inside(at) { back.push(to) } else { out.push(at + 4); assert!(inside(to), "{}: {at:x} -> {to:x}", r.hash) }
                    }
                }
                assert_eq!(back, out, "{} {mode}: a way out that does not come back behind where it left", r.hash);
            }
        }
        // off, or another program: nothing
        TEST_RAYS.set(Some(Some(0)));
        assert!(program_changes(&vec![0; RAYS[0].len]).is_empty());
        TEST_RAYS.set(None);
        assert!(!glass_rays_refused(RAYS[0].hash) && !glass_rays_refused("0000000000000000"));
    }

    /// `LARP_INDEX_WRAP` keys a program with `buffer_load_dword ... idxen` and not the same load
    /// by `offen` (the planted difference: one bit of the first word).
    #[test]
    fn index_wrap_keys_programs_that_index_buffers_only() {
        let code = |bit: u32| -> Vec<u8> { [0xE030_0000u32 | bit, 0x8000_0001, 0xBF81_0000].iter().flat_map(|w| w.to_le_bytes()).collect() };
        assert!(indexes_buffers(&code(1 << 13)));
        assert!(!indexes_buffers(&code(1 << 12)));
        assert!(indexes_buffers(&[1, 2, 3]), "code that does not decode counts as indexing");
        let d = [7u8; 32];
        super::super::ports::with_index_wrap(false, || assert_eq!(index_keyed(None, true, d), d));
        super::super::ports::with_index_wrap(true, || {
            assert_ne!(index_keyed(None, true, d), d);
            assert_eq!(index_keyed(None, false, d), d);
        });
    }

    #[test]
    fn scoped_and_core_sources_are_disjoint_and_unparsed_rules_stay_empty() {
        let core = crate::sources();
        let scoped = crate::scoped_sources();
        let aux = crate::aux_sources();
        assert!(!core.is_empty());
        // 8 subsystem sources + the 3 units of the lowering (`UNITS`: group memory, interpolation, mesh).
        assert_eq!(scoped.len(), 8 + UNITS.len());
        // LARP-CACHE-KEY-2: + the four modules `emit/mod.rs` declares only for tests.
        // + DC-NATIVE-1's device test module (`native_f8425d3c_tests`, tests only).
        // + DC-NATIVE-2's device test module (`native_dc2_tests`, tests only).
        // + VODKA-PORT-1's device test module (`native_vodka_tests`, tests only).
        // + COMPILE-SPEED-1's whole-book module (`rv_key_tests`, tests only).
        // + FORK-SCOUT-3's test module (`ports_tests`) and book census (`bitcode/census`), tests only.
        // (How many there are, and that every file is in one list: `tests/sources.rs`.)
        assert!(!aux.is_empty());
        for s in scoped {
            assert!(!core.contains(s), "scoped source leaked into core sources");
            assert!(!aux.contains(s), "scoped source overlapped aux sources");
        }
        for s in aux {
            assert!(!core.contains(s), "aux source leaked into core sources");
        }
        assert_eq!(rules_for(b"not-a-dxbc"), NO_RULES);
    }

    fn cs_program(wave64: bool, threads: [u32; 3]) -> crate::native::NativeProgram {
        crate::native::NativeProgram {
            stage: crate::native::HwStage::Cs,
            wave64,
            vgprs: 0,
            layout: Vec::new(),
            used: Vec::new(),
            io: crate::native::StageIo::Cs(crate::native::ComputeIo { rsrc2: 0, threads }),
            code: 0xBF81_0000u32.to_le_bytes().to_vec(),
        }
    }

    #[test]
    fn tag13_gate_respects_wave64_cs_threads_and_host() {
        const UNLISTED: u64 = 0xDEAD_BEEF_CAFE_0001;
        assert_eq!(rule_of(UNLISTED), None);
        for threads in [[64, 1, 1], [8, 8, 1], [128, 1, 1]] {
            let p = cs_program(true, threads);
            let mut tags = Vec::new();
            let d = rules_digest(UNLISTED, Some(&p), Rules::default(), true, Some(&mut tags));
            assert!(tags.contains(&13), "threads {threads:?} on wave32 host must emit tag 13");
            assert_ne!(d, NO_RULES);

            tags.clear();
            let d_off = rules_digest(UNLISTED, Some(&p), Rules::default(), false, Some(&mut tags));
            assert!(!tags.contains(&13), "wave64 host must not emit tag 13");
            assert_eq!(d_off, NO_RULES);
        }

        let small = cs_program(true, [32, 1, 1]);
        let mut tags = Vec::new();
        let d_small = rules_digest(UNLISTED, Some(&small), Rules::default(), true, Some(&mut tags));
        assert!(!tags.contains(&13));
        assert_eq!(d_small, NO_RULES);

        let w32 = cs_program(false, [64, 1, 1]);
        tags.clear();
        let _ = rules_digest(UNLISTED, Some(&w32), Rules::default(), true, Some(&mut tags));
        assert!(!tags.contains(&13));

        for stage in [crate::native::HwStage::Ps, crate::native::HwStage::Vs] {
            let mut gfx = cs_program(true, [64, 1, 1]);
            gfx.stage = stage;
            gfx.io = crate::native::StageIo::None;
            tags.clear();
            let _ = rules_digest(UNLISTED, Some(&gfx), Rules::default(), true, Some(&mut tags));
            assert!(!tags.contains(&13), "{stage:?} must not emit tag 13");
        }
    }

    #[test]
    fn tag13_includes_local_waves() {
        // `0x1aa247ed3653b616` has `Rule::LocalWaves` which falls back to `own_bits::find`.
        const H: u64 = 0x1aa247ed3653b616;
        assert_eq!(rule_of(H), Some(Rule::LocalWaves));
        let p = cs_program(true, [128, 1, 1]);
        let mut tags = Vec::new();
        let _ = rules_digest(H, Some(&p), Rules::default(), true, Some(&mut tags));
        assert!(tags.contains(&3));
        assert!(tags.contains(&13), "LocalWaves fallback must keep tag 13");
    }

    #[test]
    fn tag12_iff_alike() {
        let p = cs_program(true, [32, 1, 1]);
        let mut tags = Vec::new();
        let _ = rules_digest(ALIKE[0], Some(&p), Rules::default(), false, Some(&mut tags));
        assert!(tags.contains(&4));
        assert!(tags.contains(&12), "ALIKE entry must emit tag 12: {tags:?}");

        tags.clear();
        let _ = rules_digest(0xDEAD_BEEF_CAFE_0002, Some(&p), Rules::default(), false, Some(&mut tags));
        assert!(!tags.contains(&12));
    }

    #[test]
    fn tag11_iff_sites() {
        let h_site = super::super::sites::first_table_hash();
        let p = cs_program(false, [64, 1, 1]);
        let mut tags = Vec::new();
        let _ = rules_digest(h_site, Some(&p), Rules::default(), false, Some(&mut tags));
        assert!(
            tags.contains(&7) && tags.contains(&11) && tags.contains(&17),
            "sites entry must emit tags 7, 11, and 17: {tags:?}"
        );

        tags.clear();
        let _ = rules_digest(0xDEAD_BEEF_CAFE_0003, Some(&p), Rules::default(), false, Some(&mut tags));
        assert!(!tags.contains(&7) && !tags.contains(&11) && !tags.contains(&17));
    }

    #[test]
    fn tags_14_to_17_gate_by_rule_and_code_features() {
        let to_bytes = |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        const UNLISTED: u64 = 0xDEAD_BEEF_CAFE_0004;

        // Tag 14: Rule::LanePairs only on wave64 CS targeting wave32 host.
        let h_pairs = WHOLE
            .iter()
            .find(|(_, r)| *r == Rule::LanePairs)
            .expect("LanePairs rule entry")
            .0;
        let cs64 = cs_program(true, [64, 1, 1]);
        let mut tags = Vec::new();
        let _ = rules_digest(h_pairs, Some(&cs64), Rules::default(), true, Some(&mut tags));
        assert!(tags.contains(&14), "LanePairs wave64 CS on wave32 must emit tag 14: {tags:?}");
        tags.clear();
        let _ = rules_digest(h_pairs, Some(&cs64), Rules::default(), false, Some(&mut tags));
        assert!(!tags.contains(&14), "wave64 host must not emit tag 14: {tags:?}");

        // Tag 15: BVH opcode (`image_bvh64_intersect_ray`: MIMG op 0xE7 => bit 7 in bit 0).
        let mut p_bvh = cs_program(false, [64, 1, 1]);
        p_bvh.code = to_bytes(&[0xF000_0000 | (0x67u32 << 18) | 1, 0x0000_0000, 0xBF81_0000]);
        tags.clear();
        let _ = rules_digest(UNLISTED, Some(&p_bvh), Rules::default(), false, Some(&mut tags));
        assert!(tags.contains(&15) && !tags.contains(&16) && !tags.contains(&17), "{tags:?}");

        // Tag 16: v_perm_b32 / v_movrel*.
        let mut p_perm = cs_program(false, [64, 1, 1]);
        p_perm.code = to_bytes(&[0xD400_0000 | (0x344 << 16), 0x0402_0000, 0xBF81_0000]);
        tags.clear();
        let _ = rules_digest(UNLISTED, Some(&p_perm), Rules::default(), false, Some(&mut tags));
        assert!(tags.contains(&16) && !tags.contains(&15) && !tags.contains(&17), "{tags:?}");

        // Tag 17: backward branch.
        let mut p_loop = cs_program(false, [64, 1, 1]);
        p_loop.code = to_bytes(&[0x0600_0200, 0xBF82_FFFE, 0xBF81_0000]);
        tags.clear();
        let _ = rules_digest(UNLISTED, Some(&p_loop), Rules::default(), false, Some(&mut tags));
        assert!(tags.contains(&17) && !tags.contains(&15) && !tags.contains(&16), "{tags:?}");

        // None program fails closed on code feature tags (15..=17).
        tags.clear();
        let _ = rules_digest(UNLISTED, None, Rules::default(), false, Some(&mut tags));
        assert!(tags.contains(&15) && tags.contains(&16) && tags.contains(&17), "{tags:?}");
    }

    /// TRANSLATOR-2: this file's code is in the key of every program a table here names, and
    /// in no other's.
    #[test]
    fn the_rules_code_is_in_the_keys_of_the_programs_it_names_only() {
        const UNLISTED: u64 = 0xDEAD_BEEF_CAFE_0012;
        let plain = cs_program(false, [64, 1, 1]);
        assert!(!named(UNLISTED, Some(&plain), Rules::default()));
        for &(h, _) in WHOLE {
            assert!(named(h, Some(&plain), Rules::default()), "{h:016x}: a whole-program rule");
        }
        for &h in ALIKE.iter().chain(STRIPPED_GONE) {
            assert!(named(h, Some(&plain), Rules::default()), "{h:016x}: a listed program");
        }
        for (_, name, rules) in TABLE {
            assert!(named(UNLISTED, Some(&plain), *rules), "{name}: rules of its own");
        }
        assert_ne!(own_code_keyed([7; 32]), [7; 32]);
        assert_ne!(own_code_keyed([7; 32]), own_code_keyed([8; 32]));
    }

    #[test]
    fn flipping_each_scoped_digest_changes_only_matching_programs() {
        let to_bytes = |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        const UNLISTED: u64 = 0xDEAD_BEEF_CAFE_0011;
        let h_site = super::super::sites::first_table_hash();
        let h_alike = ALIKE[0];
        let h_pairs = WHOLE.iter().find(|(_, r)| *r == Rule::LanePairs).unwrap().0;

        let p_plain = cs_program(false, [64, 1, 1]);
        let p_own_off = cs_program(true, [32, 1, 1]);
        let p_own_on = cs_program(true, [64, 1, 1]);
        let p_pairs = {
            let mut p = cs_program(true, [32, 1, 1]);
            p.code = vec![0x00, 0x00, 0x81, 0xBF]; // s_endpgm
            p
        };
        let mut p_bvh = cs_program(false, [64, 1, 1]);
        p_bvh.code = to_bytes(&[0xF000_0000 | (0x67u32 << 18) | 1, 0x0000_0000, 0xBF81_0000]);
        let mut p_perm = cs_program(false, [64, 1, 1]);
        p_perm.code = to_bytes(&[0xD400_0000 | (0x344 << 16), 0x0402_0000, 0xBF81_0000]);
        let mut p_loop = cs_program(false, [64, 1, 1]);
        p_loop.code = to_bytes(&[0x0600_0200, 0xBF82_FFFE, 0xBF81_0000]);

        let base: [[u8; 32]; 8] = std::array::from_fn(|i| [0x10 + i as u8; 32]);
        let eval = |d: &[[u8; 32]; 8]| -> Vec<[u8; 32]> {
            vec![
                rules_digest_with_scoped(h_site, Some(&p_plain), Rules::default(), true, &d[0], &d[1], &d[2], &d[3], &d[4], &d[5], &d[6], &d[7], None),
                rules_digest_with_scoped(h_alike, Some(&p_own_off), Rules::default(), true, &d[0], &d[1], &d[2], &d[3], &d[4], &d[5], &d[6], &d[7], None),
                rules_digest_with_scoped(UNLISTED, Some(&p_own_on), Rules::default(), true, &d[0], &d[1], &d[2], &d[3], &d[4], &d[5], &d[6], &d[7], None),
                rules_digest_with_scoped(h_pairs, Some(&p_pairs), Rules::default(), true, &d[0], &d[1], &d[2], &d[3], &d[4], &d[5], &d[6], &d[7], None),
                rules_digest_with_scoped(UNLISTED, Some(&p_bvh), Rules::default(), true, &d[0], &d[1], &d[2], &d[3], &d[4], &d[5], &d[6], &d[7], None),
                rules_digest_with_scoped(UNLISTED, Some(&p_perm), Rules::default(), true, &d[0], &d[1], &d[2], &d[3], &d[4], &d[5], &d[6], &d[7], None),
                rules_digest_with_scoped(UNLISTED, Some(&p_loop), Rules::default(), true, &d[0], &d[1], &d[2], &d[3], &d[4], &d[5], &d[6], &d[7], None),
                rules_digest_with_scoped(UNLISTED, Some(&p_plain), Rules::default(), true, &d[0], &d[1], &d[2], &d[3], &d[4], &d[5], &d[6], &d[7], None),
            ]
        };

        let ref_out = eval(&base);
        // Expected changed indices when each scoped module digest flips:
        // 0:rayquery -> [0], 1:sites/plan -> [0], 2:alike -> [1], 3:own_bits -> [2],
        // 4:pairs -> [3], 5:intersect -> [4], 6:perm -> [5], 7:counted -> [0, 6]
        let expected: [&[usize]; 8] = [&[0], &[0], &[1], &[2], &[3], &[4], &[5], &[0, 6]];
        for (slot, want_changed) in expected.iter().enumerate() {
            let mut mutated = base;
            mutated[slot][0] ^= 1;
            let got = eval(&mutated);
            for (idx, (g, r)) in got.iter().zip(ref_out.iter()).enumerate() {
                assert_eq!(
                    g != r,
                    want_changed.contains(&idx),
                    "slot {slot} flip mismatched at program index {idx}"
                );
            }
        }
    }

    /// #3683's three-bucket flip test, kept beside #3875's eight-bucket one (merge of
    /// both): the other five scoped digests are held fixed.
    #[test]
    fn flipping_rayquery_alike_own_bits_changes_only_matching_programs() {
        const UNLISTED: u64 = 0xDEAD_BEEF_CAFE_0010;
        let h_site = super::super::sites::first_table_hash();
        let h_alike = ALIKE[0];
        let p_w32 = cs_program(false, [64, 1, 1]);
        let p_own_off = cs_program(true, [32, 1, 1]);
        let p_own_on = cs_program(true, [64, 1, 1]);

        let d_rq0 = [0x11u8; 32];
        let d_al0 = [0x22u8; 32];
        let d_ob0 = [0x33u8; 32];
        let flip = |mut d: [u8; 32]| {
            d[0] ^= 1;
            d
        };
        let compute = |h, p: &crate::native::NativeProgram, hw32, rq: &[u8; 32], al: &[u8; 32], ob: &[u8; 32]| {
            let k = [0x44u8; 32];
            rules_digest_with_scoped(h, Some(p), Rules::default(), hw32, rq, &k, al, ob, &k, &k, &k, &k, None)
        };
        let baseline = [
            compute(h_site, &p_w32, true, &d_rq0, &d_al0, &d_ob0),
            compute(h_alike, &p_own_off, true, &d_rq0, &d_al0, &d_ob0),
            compute(UNLISTED, &p_own_on, true, &d_rq0, &d_al0, &d_ob0),
            compute(UNLISTED, &p_w32, true, &d_rq0, &d_al0, &d_ob0),
        ];

        let after_rq = [
            compute(h_site, &p_w32, true, &flip(d_rq0), &d_al0, &d_ob0),
            compute(h_alike, &p_own_off, true, &flip(d_rq0), &d_al0, &d_ob0),
            compute(UNLISTED, &p_own_on, true, &flip(d_rq0), &d_al0, &d_ob0),
            compute(UNLISTED, &p_w32, true, &flip(d_rq0), &d_al0, &d_ob0),
        ];
        assert_ne!(after_rq[0], baseline[0]);
        assert_eq!(after_rq[1..], baseline[1..]);

        let after_al = [
            compute(h_site, &p_w32, true, &d_rq0, &flip(d_al0), &d_ob0),
            compute(h_alike, &p_own_off, true, &d_rq0, &flip(d_al0), &d_ob0),
            compute(UNLISTED, &p_own_on, true, &d_rq0, &flip(d_al0), &d_ob0),
            compute(UNLISTED, &p_w32, true, &d_rq0, &flip(d_al0), &d_ob0),
        ];
        assert_ne!(after_al[1], baseline[1]);
        assert_eq!(after_al[0], baseline[0]);
        assert_eq!(after_al[2..], baseline[2..]);

        let after_ob = [
            compute(h_site, &p_w32, true, &d_rq0, &d_al0, &flip(d_ob0)),
            compute(h_alike, &p_own_off, true, &d_rq0, &d_al0, &flip(d_ob0)),
            compute(UNLISTED, &p_own_on, true, &d_rq0, &d_al0, &flip(d_ob0)),
            compute(UNLISTED, &p_w32, true, &d_rq0, &d_al0, &flip(d_ob0)),
        ];
        assert_ne!(after_ob[2], baseline[2]);
        assert_eq!(after_ob[..2], baseline[..2]);
        assert_eq!(after_ob[3], baseline[3]);

        let w64_base = compute(UNLISTED, &p_own_on, false, &d_rq0, &d_al0, &d_ob0);
        let w64_flip = compute(UNLISTED, &p_own_on, false, &d_rq0, &d_al0, &flip(d_ob0));
        assert_eq!(w64_flip, w64_base);
    }

    #[test]
    fn digest_injective_over_tables() {
        let mut all_hashes: Vec<u64> = WHOLE
            .iter()
            .map(|e| e.0)
            .chain(OWN_BARRIERS.iter().map(|e| e.0))
            .chain(IDLE_LDS_READS.iter().copied())
            .chain(ALIKE.iter().copied())
            .chain(HALF_WAVE_LDS.iter().copied())
            .chain(BATCHED_LANE_READS.iter().copied())
            .chain(COUNTED_VIEWS.iter().copied())
            .chain(CHOSEN_SAMPLERS.iter().copied())
            .chain(ORDERED_VIEWS.iter().copied())
            .chain(EXCHANGED_ADDS.iter().copied())
            .chain(STRIPPED_GONE.iter().copied())
            .chain(BOUNDED_LOOPS.iter().map(|e| e.0))
            .chain([0x9991e29feaa26e3e, 0x67353810417f6c19, 0x4e9b58cc637d9272])
            .chain(super::super::sites::table_hashes())
            .collect();
        all_hashes.sort_unstable();
        all_hashes.dedup();

        let site_digest = |h: u64| -> Option<[u8; 32]> {
            let mut f = Feed(blake3::Hasher::new());
            super::super::sites::feed(h, &mut f).then(|| *f.0.finalize().as_bytes())
        };
        let mut rows: Vec<(u64, [u8; 32])> = all_hashes
            .into_iter()
            .map(|h| (h, rules_digest(h, None, Rules::default(), false, None)))
            .collect();
        for i in 0..rows.len() {
            for j in (i + 1)..rows.len() {
                let (h1, d1) = rows[i];
                let (h2, d2) = rows[j];
                let eq_vals = rule_of(h1) == rule_of(h2)
                    && lowering_of(h1) == lowering_of(h2)
                    && idle_lds_reads_of(h1) == idle_lds_reads_of(h2)
                    && stripped_gone_of(h1) == stripped_gone_of(h2)
                    && bound_of(h1) == bound_of(h2)
                    && site_digest(h1) == site_digest(h2);
                assert_eq!(d1 == d2, eq_vals, "digest equality mismatch for {h1:#018x} vs {h2:#018x}");
            }
        }
        rows.clear();
    }

    /// The decoration blur's two programs, and no other, read their table's SRV with bounds.
    #[test]
    fn bounded_scalar_reads_name_the_decoration_blur_only() {
        for h in [0xfd67_a8f1_ed9d_bd52, 0x99c7_7b68_6a2d_332c] {
            let on = Lowering { bounded_scalar_reads: true, ..Lowering::default() };
            assert_eq!(lowering_of(h), on, "{h:016x}");
        }
        assert!(!lowering_of(0xfd67_a8f1_ed9d_bd53).bounded_scalar_reads);
        assert_eq!(BOUNDED_SCALAR_READS.len(), 2);
    }
}

#[cfg(test)]
mod emit_loop_tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unless_it_names_rounds() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("-3"), Some("x")] {
            assert_eq!(emit_rounds(off), None, "{off:?}");
        }
        assert_eq!([emit_rounds(Some("1")), emit_rounds(Some(" on ")), emit_rounds(Some("2"))], [Some(256), Some(256), Some(2)]);
        assert_eq!(emit_rounds(Some("99999")), Some(COMPUTE_ROUNDS), "never past the stage's own");
    }

    #[test]
    fn only_the_six_emitters_take_rounds_in_their_key() {
        const OTHER: u64 = 0xbe6c_e5d8_49d5_1127;
        let at = |rounds| {
            TEST_EMIT_ROUNDS.set(rounds);
            let d = [EMIT_LOOPS[0], OTHER].map(|h| (lowering_of(h).loop_rounds, rules_digest(h, None, Rules::default(), true, None)));
            TEST_EMIT_ROUNDS.set(None);
            d
        };
        let (off, on, less) = (at(None), at(Some(256)), at(Some(64)));
        assert_eq!([off[0].0, on[0].0, on[1].0], [None, Some(256), None]);
        assert_eq!(off[1].1, on[1].1, "another program's key is as it was");
        assert!(off[0].1 != on[0].1 && on[0].1 != less[0].1);
        assert!(!crate::SWITCHES.contains(&"LARP_EMIT_FIX"), "it must not enter every program's key");
    }

    /// The six programs themselves (`LARP_EMIT_DIR`: a folder of <hash16>.cdxil): with rounds the
    /// translation is another, valid one; the stage's own rounds give the bytes of the switch off.
    #[test]
    #[ignore = "needs the title's programs: run by hand"]
    fn the_rounds_reach_the_programs() {
        let dir = std::path::PathBuf::from(std::env::var_os("LARP_EMIT_DIR").expect("LARP_EMIT_DIR"));
        super::super::set_host_nvidia(true);
        super::super::set_host_max_wave(32);
        let mut seen = 0;
        for h in EMIT_LOOPS {
            let Ok(c) = std::fs::read(dir.join(format!("{h:016x}.cdxil"))) else { continue };
            let make = |rounds| {
                TEST_EMIT_ROUNDS.set(rounds);
                let t = (super::super::translate(&c).expect("translate").dxil, rules_for(&c));
                TEST_EMIT_ROUNDS.set(None);
                t
            };
            let (off, same, on) = (make(None), make(Some(COMPUTE_ROUNDS)), make(Some(256)));
            assert!(off.0 == same.0, "{h:016x}: 4,096 rounds are the stage's");
            assert!(off.0 != on.0 && off.1 != on.1, "{h:016x}: 256 rounds change nothing");
            eprintln!("{h:016x}: {} bytes off, {} on", off.0.len(), on.0.len());
            seen += 1;
        }
        assert!(seen > 0, "no program found");
    }
}

#[cfg(test)]
mod bounded_loop_tests {
    use super::*;

    /// `f` as before [`BOUNDED_LOOPS`].
    fn unbounded<T>(f: impl FnOnce() -> T) -> T {
        TEST_NO_BOUNDS.set(true);
        let out = f();
        TEST_NO_BOUNDS.set(false);
        out
    }

    /// Red before the list: the listed loop ran to the stage's 4,096 like every other (no rounds of
    /// its own), so with the loop around it to 4,096 x 4,096.
    #[test]
    fn a_listed_loop_is_left_at_its_bound_and_no_other_loop_is() {
        for (h, at, rounds) in BOUNDED_LOOPS {
            let _program = enter_hash(h);
            assert_eq!(unbounded(|| bound_rounds_at(at)), None, "{h:016x}: before the list");
            assert_eq!(bound_rounds_at(at), Some(rounds), "{h:016x}");
            assert_eq!(bound_rounds_at(at + 4), None, "{h:016x}: another loop of the program keeps the stage's");
            assert!((2..COMPUTE_ROUNDS).contains(&rounds), "{h:016x}: under the stage's own, or it bounds nothing");
            // Nothing of the program's lowering changes: the rounds are this one loop's.
            assert_eq!(lowering_of(h), unbounded(|| lowering_of(h)), "{h:016x}");
            assert_eq!(lowering_of(h).loop_rounds, None, "{h:016x}: no rounds for all its loops");
            let _other = enter_hash(h ^ 1);
            assert_eq!(bound_rounds_at(at), None, "the same offset in another program");
        }
        // (outside a program's translation)
        assert_eq!(bound_rounds_at(BOUNDED_LOOPS[0].1), None);
    }

    /// The bound is in the key of the listed programs and of no other: a translation made without it
    /// is not taken from the store for a listed program, and no other program is made anew for it.
    #[test]
    fn only_the_listed_programs_take_the_bound_in_their_key() {
        const OTHER: u64 = 0xbe6c_e5d8_49d5_1127;
        let key = |h: u64| rules_digest(h, None, Rules::default(), true, None);
        for (h, ..) in BOUNDED_LOOPS {
            assert_ne!(key(h), unbounded(|| key(h)), "{h:016x}: its key says the bound");
            let mut tags = Vec::new();
            let _ = rules_digest(h, None, Rules::default(), true, Some(&mut tags));
            assert!(tags.contains(&19), "{h:016x}: {tags:?}");
        }
        assert_eq!(key(OTHER), unbounded(|| key(OTHER)), "another program's key is as it was");
        let mut tags = Vec::new();
        let _ = rules_digest(OTHER, None, Rules::default(), true, Some(&mut tags));
        assert!(!tags.contains(&19), "{tags:?}");
    }

    /// The programs themselves (`LARP_EMIT_DIR`: a folder of <hash16>.cdxil): with the bound the
    /// translation is another, valid one. Fails if the offset names no loop of the program.
    #[test]
    #[ignore = "needs the title's programs: run by hand"]
    fn the_bound_reaches_the_programs() {
        let dir = std::path::PathBuf::from(std::env::var_os("LARP_EMIT_DIR").expect("LARP_EMIT_DIR"));
        super::super::set_host_nvidia(true);
        super::super::set_host_max_wave(32);
        let mut seen = 0;
        for (h, ..) in BOUNDED_LOOPS {
            let Ok(c) = std::fs::read(dir.join(format!("{h:016x}.cdxil"))) else { continue };
            let make = || (super::super::translate(&c).expect("translate").dxil, rules_for(&c));
            let (off, on) = (unbounded(&make), make());
            assert!(off.0 != on.0 && off.1 != on.1, "{h:016x}: the bound changes nothing");
            eprintln!("{h:016x}: {} bytes before, {} with the bound", off.0.len(), on.0.len());
            seen += 1;
        }
        assert!(seen > 0, "no program found");
    }
}

#[cfg(test)]
mod tiled_shadow_tests {
    use super::stripped_gone_of;

    /// The nine tiled shadow programs this test names: a stripped form of any of them keeps its
    /// marks. On a 32-lane host three (`d7db57731ada919b`, `b4b0427232707598`,
    /// `abd7a22106898c66`) take lane pairs first (`Rule::LanePairs` in `WHOLE`), so for them a
    /// stripped form, and the whole stall guard in it, runs only if lane pairs refuse the
    /// program.
    const SHADOWS: [u64; 9] = [
        0xd7db57731ada919b,
        0xb4b0427232707598,
        0xabd7a22106898c66,
        0xf133e35efed2a48a,
        0x20b78ee12ecdb57d,
        0xce79e9eba7ae0348,
        0xfa0bd10a35bfef3c,
        0x922e1d0ee1e19a85,
        0xbe6ce5d849d51127,
    ];

    #[test]
    fn every_shadow_program_is_stripped_gone() {
        for h in SHADOWS {
            assert!(stripped_gone_of(h), "{h:#018x}");
        }
    }
}
