//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use larp_shader::{ResourceType, RootType, UsedResource};

use crate::askwhy::{Ask, Who};
use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::ablate::Cut;
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;
use crate::statesets::OnHost;
use crate::tablefill::Described;

pub(crate) mod emptywork;

// Binds and unique fixed entries per bind, also on a warm translation cache.
// These are recording counts, not shader invocations or measured GPU savings.
static TABLE_BINDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static TABLE_READS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static TABLE_MISSING: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn table_cut_report(frames: f64, seconds: f64) {
    let mut enabled = larp_shader::emit::table_cuts();
    enabled[0] |= larp_shader::emit::table_words_listed();
    enabled[1] |= larp_shader::emit::view_shifts_listed();
    if !enabled[0] && !enabled[1] {
        return;
    }
    static WINDOW: Mutex<(f64, f64)> = Mutex::new((0.0, 0.0));
    let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let (elapsed, total) = &mut *window;
    *elapsed += seconds;
    *total += frames;
    if *elapsed < 5.0 {
        return;
    }
    for (i, name) in ["LARP_CUT_TABLE_WORDS", "LARP_CUT_VIEW_SHIFTS"].into_iter().enumerate() {
        if enabled[i] {
            let binds = TABLE_BINDS[i].swap(0, Ordering::Relaxed) as f64 / *total;
            let reads = TABLE_READS[i].swap(0, Ordering::Relaxed) as f64 / *total;
            let missing = TABLE_MISSING[i].swap(0, Ordering::Relaxed);
            // One exposed 100 ns miss per promoted word per stage bind as a scenario.
            // Cache hits, divergence and overlap can change that cost in either direction.
            tracing::info!(
                "{name} per frame: {binds:.1} stage binds, {reads:.1} fixed reads replaced by root words, \
                 est_us_saved={:.1} (model 100 ns/read, unmeasured), missing entries this window={missing}",
                reads * 0.1
            );
        }
    }
    *window = (0.0, 0.0);
}

// STATICVIEW-1 (`LARP_STATIC_VIEW_PROMO`): stage binds with static views, the views bound at their
// list's slot, and those bound at the null slot (no word, or a word that is no slot). Recording
// counts, not shader invocations or measured GPU savings.
static STATIC_BINDS: AtomicU64 = AtomicU64::new(0);
static STATIC_BOUND: AtomicU64 = AtomicU64::new(0);
static STATIC_MISSING: AtomicU64 = AtomicU64::new(0);

/// STATICVIEW-1: the heap slot a static view's one-view table points at, from the word the stage's
/// list holds for its entry (`word`, the word its heap pick read): that word when it is a slot of
/// the heap (`slots` of them), else the title's null slot `null` (no word, or bytes in the heap
/// view: `larp_shader::emit::BYTES_IN_HEAP`). And whether it was the word.
fn static_view_slot(word: Option<u32>, null: u32, slots: u32) -> (u32, bool) {
    match word {
        Some(w) if w & larp_shader::emit::BYTES_IN_HEAP == 0 && w < slots => (w, true),
        _ => (null, false),
    }
}

/// STATICVIEW-1: every 5 s with `LARP_STATIC_VIEW_PROMO` on, what binds did with static views and
/// what this run's translations promoted (programs, views, and the programs refused, by reason).
pub(crate) fn static_view_report(frames: f64, seconds: f64) {
    if larp_shader::emit::static_view_promo() == larp_shader::emit::STATIC_VIEWS_OFF {
        return;
    }
    static WINDOW: Mutex<(f64, f64)> = Mutex::new((0.0, 0.0));
    let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let (elapsed, total) = &mut *window;
    *elapsed += seconds;
    *total += frames;
    if *elapsed < 5.0 {
        return;
    }
    let per = |n: u64| n as f64 / total.max(1.0);
    let binds = per(STATIC_BINDS.swap(0, Ordering::Relaxed));
    let bound = per(STATIC_BOUND.swap(0, Ordering::Relaxed));
    let missing = STATIC_MISSING.swap(0, Ordering::Relaxed);
    let c = larp_shader::emit::static_view_counts();
    let refused: Vec<String> = larp_shader::emit::STATIC_VIEW_REASONS
        .iter()
        .zip(c.refused)
        .filter(|(_, n)| *n > 0)
        .map(|(why, n)| format!("{n} {why}"))
        .collect();
    tracing::info!(
        "LARP_STATIC_VIEW_PROMO per frame: {binds:.1} stage binds with static views, {bound:.1} views bound at their list's slot; at the null slot this window: {missing}; translated this run: {} compute programs with {} views promoted, refused: [{}]{}",
        c.programs,
        c.views,
        refused.join(", "),
        larp_core::switch::default_note("LARP_STATIC_VIEW_PROMO")
    );
    *window = (0.0, 0.0);
}

/// Mirror Lower::listed_shift for a fixed entry. Shifting removes the tag and
/// keeps exactly the low 28 bits, even for an offset in the top half of a heap.
fn table_shift(word: u32, slot_shift: impl FnOnce(u32) -> Option<u32>) -> Option<u32> {
    if word & larp_shader::emit::BYTES_IN_HEAP != 0 {
        Some(word << 4)
    } else {
        slot_shift(word)
    }
}

#[test]
fn table_shift_matches_heap_and_slot_encodings() {
    for units in [0, 1, 0x0800_0000, 0x0fff_ffff] {
        assert_eq!(table_shift(larp_shader::emit::BYTES_IN_HEAP | units, |_| panic!()), Some(units * 16));
    }
    for shift in [0, 4, 8, 12] {
        assert_eq!(table_shift(17, |k| (k == 17).then_some(shift)), Some(shift));
    }
    assert_eq!(table_shift(17, |_| None), None);
}

mod pgo;
mod reflections;

/// A root argument as the title set it.
#[derive(Debug, Clone, Default, Hash)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Short { len: u32, words: [u32; 3] },
    Four([u32; 4]),
    Constants(Vec<u32>),
    /// A root view's GPU address, and the size the engine's setter stored
    /// for it right before the bind (`crate::rootsize`; 0: none).
    View(u64, u64),
}

// The Vec niche leaves sixteen payload bytes in the other variants on x64.
// Store a full four-word write without a separate length field.
impl Root {
    fn words(&self) -> &[u32] {
        match self {
            Self::Short { len, words } => &words[..*len as usize],
            Self::Four(words) => words,
            Self::Constants(words) => words,
            _ => &[],
        }
    }

    #[inline]
    fn write_words(&mut self, values: &[u32], offset: usize) {
        let end = offset + values.len();
        if let Self::Constants(words) = self {
            if words.len() < end {
                words.resize(end, 0);
            }
            words[offset..end].copy_from_slice(values);
            return;
        }
        if offset == 0 {
            if let [a, b, c, d] = values {
                *self = Self::Four([*a, *b, *c, *d]);
                return;
            }
            if let ([value], Self::Short { len, words }) = (values, &mut *self) {
                words[0] = *value;
                *len = (*len).max(1);
                return;
            }
        }
        match self {
            Self::Four(words) if end <= words.len() => words[offset..end].copy_from_slice(values),
            Self::Short { len, words } if end <= words.len() => {
                words[offset..end].copy_from_slice(values);
                *len = (*len).max(end as u32);
            }
            _ if end < 4 => {
                let mut words = [0; 3];
                words[offset..end].copy_from_slice(values);
                *self = Self::Short { len: end as u32, words };
            }
            _ if end == 4 => {
                let mut words = [0; 4];
                let prior = self.words();
                words[..prior.len()].copy_from_slice(prior);
                words[offset..end].copy_from_slice(values);
                *self = Self::Four(words);
            }
            _ => {
                let mut words = Vec::with_capacity(end);
                words.extend_from_slice(self.words());
                words.resize(end, 0);
                words[offset..end].copy_from_slice(values);
                *self = Self::Constants(words);
            }
        }
    }
}

#[cfg(test)]
#[test]
fn root_words_keep_gaps_and_prior_values_when_growing() {
    assert_eq!(size_of::<Root>(), size_of::<Vec<u32>>());
    let mut root = Root::Table(42);
    root.write_words(&[5], 1);
    assert_eq!(root.words(), [0, 5]);
    root.write_words(&[7], 3);
    root.write_words(&[8], 0);
    assert!(matches!(root, Root::Four(_)));
    assert_eq!(root.words(), [8, 5, 0, 7]);
    root.write_words(&[9], 6);
    root.write_words(&[1, 2], 2);
    assert_eq!(root.words(), [8, 5, 1, 2, 0, 0, 9]);
    root = Root::View(12, 4);
    root.write_words(&[], 3);
    assert_eq!(root.words(), [0, 0, 0]);
}

/// cargo test --release -p larp-gpu --lib root_words_throughput -- --ignored --nocapture
#[cfg(test)]
#[test]
#[ignore]
fn root_words_throughput() {
    use std::hint::black_box;
    for width in [1, 4, 8] {
        for reuse in [false, true] {
            for inline in [false, true, true, false] {
                let mut root = Root::None;
                let start = std::time::Instant::now();
                for i in 0..500_000u32 {
                    if !reuse {
                        root = Root::Table(u64::from(i));
                    }
                    let data = [i; 8];
                    let values = black_box(&data[..width]);
                    if inline {
                        root.write_words(values, 0);
                    } else {
                        if !matches!(root, Root::Constants(_)) {
                            root = Root::Constants(Vec::new());
                        }
                        if let Root::Constants(c) = &mut root {
                            if c.len() < values.len() {
                                c.resize(values.len(), 0);
                            }
                            c[..values.len()].copy_from_slice(values);
                        }
                    }
                    black_box(&root);
                }
                println!("{width} words reuse={reuse} inline={inline} {:?}", start.elapsed());
                assert_eq!(root.words(), vec![499_999; width]);
            }
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// What a depth view does with its texture ([`depth_state`]): writes it
/// or only tests it, as the legacy state of each
/// (`crate::host::HostList::uses`).
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;

thread_local! {
    /// While a stage's tables are walked (`State::bind`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// The grid of pixels last read after a draw on this thread
    /// (`State::cells_after`): the host list, the target and the grid's
    /// first slot. The next draw there takes it as its "before".
    #[cfg(feature = "diagnostics")]
    static CELLS_READ: std::cell::Cell<(usize, usize, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
    /// While a draw or dispatch is prepared (`State::bind`): the title
    /// textures its views move to unordered access, and those it reads
    /// through a view in another format that is a view of the texture
    /// itself (`crate::formatviews`).
    static CAST_USE: std::cell::RefCell<CastUse> = const {
        std::cell::RefCell::new(CastUse {
            written: Vec::new(),
            #[cfg(feature = "diagnostics")]
            read: Vec::new(),
            #[cfg(feature = "diagnostics")]
            both: false,
        })
    };
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 12] = [
    // PS_BakeDecorations_*
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    // PS_DecorationBlend_* (one-time character decoration passes, #335)
    "fcee612943c008e0",
    "d126bcae5d5d8d26",
    // One-time env BRDF / area light / hair phase LUT integration (e4d137db, #335):
    // dropped once, these targets stay zeroed (black skin, crushed interiors).
    "a467d848ace5810d",
    "8992ac65c3b6b5eb",
    "f9b6e2728e0628b0",
    "1b86ffadd1d70850",
    "8919e24c5ce2816a",
    "2a0d503ba0532798",
];

// A buffer range a shader names through an unordered access view is given
// to shaders as written (snapshot before the submission, compare and write
// back after) only if that shader's code can store to buffers. The title
// binds buffers its shaders only read through such views, and every range
// declared costs a snapshot and a compare of its bytes: 3.97 GB a frame in
// 31 submissions, 0.49 s of snapshots and 0.28 s of comparing.

/// A mesh prepass's binding (`LARP_MESH_PREPASS`; ported from `vfrcp/Larp-vfrcp` `d66754e0`
/// and `4dc383f5`, GPL-3.0-or-later): the record base and limit its forms read as user data,
/// the buffer, and whether the compute form being bound takes the title's graphics root state
/// ([`State::roots_ref`]).
#[derive(Default, Clone, Copy)]
struct PrepassBind {
    base: u32,
    limit: u32,
    gpu: u64,
    title_graphics: bool,
}

/// One admitted indirect draw. Its index is the ordinal of the ExecuteIndirect
/// command in the held run, not the ordinal of successful bindings.
struct RoutedMesh {
    binding: PrepassBind,
    computed: bool,
    pipeline: usize,
    arguments: u64,
    count: Option<u64>,
    buffer: ID3D12Resource,
    offset: u64,
}

/// Where a run of mesh prepasses held back (`crate::list::thin`, `LARP_MESH_PREPASS`) is in
/// its two passes over the run's calls: [`PrepassPass::Compute`] records each mesh dispatch's
/// compute form alone (and no draw), [`PrepassPass::Thin`] then draws them, each with the
/// thin form its compute form wrote for, after one wait for all of them.
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PrepassPass {
    /// A dispatch at a time: its compute form, a wait, its thin draw.
    #[default]
    Both,
    Admit,
    Compute,
    Thin,
}

/// Since the frame line last took them: mesh dispatches run as a prepass, those whose compute
/// form could not be bound (run as before), of the first the indirect ones, the records
/// the direct ones took, indirect dispatches of several records of a listed program (run
/// as before), the runs of prepasses (no other draw, dispatch or barrier between) and the
/// longest run's length.
pub(crate) static PREPASSED: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Draw slots of the prepass buffer's tables given out so far ([`prepass_records`]).
static PREPASS_SLOT: AtomicU64 = AtomicU64::new(0);

/// `LARP_MESH_PREPASS_WAIT=1`: every prepass waits for all earlier work first, as the first
/// form did (`crate::barriers::Wait::PrepassBefore`). Else none does: each group takes a
/// record of its own on the card, each draw a table of its own.
fn prepass_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_MESH_PREPASS_WAIT").is_ok_and(|v| v.trim() == "1"))
}

/// What a mesh prepass's forms read (`larp_shader::emit::USER_PREPASS_BASE` and `_LIMIT`):
/// the draw's slot in the buffer's tables, given out round and round (2,048 slots, some ten
/// frames of these draws), and the records of the ring (of `bytes` past
/// `PREPASS_RECORDS_AT`, the last one the sink), which the card gives out to the groups;
/// and whether it waits for earlier work ([`prepass_waits`]). `None` for a buffer too small.
fn prepass_records(slot: Option<u64>, groups: Option<u32>, bytes: u64) -> Option<(u32, u32, bool)> {
    use larp_shader::emit::PREPASS_SLOTS;
    let ring = prepass_ring(bytes)?;
    if let Some(x) = groups {
        PREPASSED[3].fetch_add(u64::from(x), Ordering::Relaxed);
    }
    let slot = slot.unwrap_or_else(|| PREPASS_SLOT.fetch_add(1, Ordering::Relaxed)) % u64::from(PREPASS_SLOTS);
    Some((slot as u32, ring, prepass_waits()))
}

/// The ring's pages in a prepass buffer of `bytes` (`larp_shader::emit::PREPASS_PAGE_DWORDS`):
/// a power of two, with room past it for the apron and the sink.
pub(crate) fn prepass_ring(bytes: u64) -> Option<u32> {
    use larp_shader::emit::{PREPASS_APRON_PAGES, PREPASS_PAGE_DWORDS, PREPASS_RECORDS_AT};
    let pages = bytes.checked_sub(u64::from(PREPASS_RECORDS_AT))? / (u64::from(PREPASS_PAGE_DWORDS) * 4);
    let pages = pages.checked_sub(2 * u64::from(PREPASS_APRON_PAGES))?;
    if pages < 2 * u64::from(PREPASS_APRON_PAGES) {
        return None;
    }
    u32::try_from(1u64 << (63 - pages.leading_zeros())).ok()
}

/// The most mesh dispatches of a held run (`crate::list::thin`), and the table slots each
/// run's compute pass takes at once (a block of its own: other lists' draws, translated
/// meanwhile on other threads, take none of them).
pub(crate) const PREPASS_RUN_DRAWS: u32 = 512;

/// Whether a mesh dispatch of `groups` (`None`: indirect, known to the card only) fits a draw's
/// prepass table (`larp_shader::emit::PREPASS_GROUPS`); larger ones draw as before.
fn prepass_fits(groups: Option<u32>) -> bool {
    groups.is_none_or(|x| x <= larp_shader::emit::PREPASS_GROUPS)
}

/// The mesh prepass buffer: its address and size, made on first use (in the card's memory,
/// zeroed, as long as the process; its layout: `larp_shader::emit::PREPASS_TABLE_AT`).
fn prepass_buffer() -> Option<(u64, u64)> {
    const BYTES: u64 = 256 << 20;
    static BUFFER: std::sync::OnceLock<Option<(ID3D12Resource, u64)>> = std::sync::OnceLock::new();
    BUFFER
        .get_or_init(|| {
            let buffer = crate::host::host()?.uav_buffer(crate::hostmem::Pool::Copies, BYTES)?;
            crate::host::name(&buffer, || "mesh prepass records".into());
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            tracing::info!(mb = BYTES >> 20, "mesh prepass: its buffer made");
            Some((buffer, gpu))
        })
        .as_ref()
        .map(|b| (b.1, BYTES))
}

/// What the quad sample mask does to a draw ([`State::quad_class`]).
#[derive(Clone, Copy)]
enum Quad {
    /// Every pixel of the quad as the pipeline's own sample mask has it: drawn
    /// with the pipeline.
    Whole,
    /// Bit `(x & 1) | (y & 1) << 1` set: the pixel at window position (x, y)
    /// has a sample enabled; and whether a pixel has some of its samples but
    /// not all (drawn as if all were: the variant kills whole pixels).
    Pixels(u32, bool),
}

/// Outcome of [`State::prepare_for`] and [`State::execute_indirect`]: ready to
/// record, skipped because its quad sample mask enables no pixel (`MaskedOut`
/// returns without counting a drop or notifying occlusion queries), or dropped.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Prepare {
    Ready,
    MaskedOut,
    Dropped,
}

/// Diagnostics: the quad sample mask's counts ([`quad_report`]).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
enum QuadN {
    /// Per frame: masks set, of them not all enabled, of those put back by a
    /// pipeline set before a draw used them, and of those a draw used (of
    /// several set before one draw, the last).
    Set,
    SetOther,
    ResetUnused,
    UsedSets,
    /// Per frame: draws with a mask other than their pipeline's, by the
    /// pixels of the quad it enables (none: drawn for what their first stage
    /// stores), then 1 to 4.
    Pixels0,
    Pixels1,
    Pixels2,
    Pixels3,
    Pixels4,
    /// Per frame: of those, drawn with the variant, drawn whole, and with a
    /// pixel of only some of its samples; draws not recorded (no pixel).
    Variant,
    Whole,
    Partial,
    Skipped,
    /// Since the start: pixel programs' variants translated, of programs the
    /// console depth-tests before they run, of those storing through views;
    /// variant pipelines made, of them given a pixel stage.
    Translated,
    TranslatedFirst,
    TranslatedFirstStores,
    Made,
    MadeStage,
}

#[cfg(feature = "diagnostics")]
static QUAD: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];

#[cfg(feature = "diagnostics")]
fn quad_count(n: impl Into<usize>, by: u64) {
    QUAD[n.into()].fetch_add(by, Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
impl From<QuadN> for usize {
    fn from(n: QuadN) -> usize {
        n as usize
    }
}

/// Diagnostics: a pixel program's quad mask variant was translated; whether the
/// console depth-tests the program before it runs, and whether it stores.
#[cfg(feature = "diagnostics")]
pub(crate) fn quad_variant_translated(first: bool, stores: bool) {
    quad_count(QuadN::Translated, 1);
    if first {
        quad_count(QuadN::TranslatedFirst, 1);
        if stores {
            quad_count(QuadN::TranslatedFirstStores, 1);
        }
    }
}

/// Diagnostics: a quad mask variant pipeline was made; whether it was given a
/// pixel stage.
#[cfg(feature = "diagnostics")]
pub(crate) fn quad_variant_made(stage: bool) {
    quad_count(QuadN::Made, 1);
    if stage {
        quad_count(QuadN::MadeStage, 1);
    }
}

/// Diagnostics: each distinct quad sample mask value, the first time it is set
/// (at most 1,024 of them).
#[cfg(feature = "diagnostics")]
fn quad_value_seen(mask: u64) {
    static SEEN: std::sync::Mutex<Option<crate::host::FastSet<u64>>> = std::sync::Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(Default::default);
    if seen.len() < 1024 && seen.insert(mask) {
        let fields = [0, 1, 2, 3].map(|i| format!("{:#06x}", (mask >> (16 * i)) & 0xffff));
        tracing::debug!(
            frame = crate::frame::current(),
            "quad sample mask: first set: {mask:#018x} (by pixel of the quad, x even y even, x odd y even, x even y \
             odd, x odd y odd: {})",
            fields.join(" ")
        );
    }
}

/// The quad sample mask lines (diagnostics), per frame and since the start.
#[cfg(feature = "diagnostics")]
fn quad_report(frames: f64) {
    use QuadN::*;
    let take = |n: QuadN| QUAD[n as usize].swap(0, Ordering::Relaxed) as f64 / frames;
    let [set, other, reset, used] = [Set, SetOther, ResetUnused, UsedSets].map(take);
    let [p0, p1, p2, p3, p4] = [Pixels0, Pixels1, Pixels2, Pixels3, Pixels4].map(take);
    let [variant, whole, partial, skipped] = [Variant, Whole, Partial, Skipped].map(take);
    let total = |n: QuadN| QUAD[n as usize].load(Ordering::Relaxed);
    tracing::debug!(
        "  quad sample mask, per frame: {set:.1} set ({other:.1} not all enabled, {used:.1} of those used by a draw, \
         {reset:.1} put back by a pipeline set before any draw used them); draws with a mask other than their \
         pipeline's: {:.1} by the pixels of the quad enabled: 1 {p1:.1}, 2 {p2:.1}, 3 {p3:.1}, 4 (fewer samples) \
         {p4:.1}, none {p0:.1} (drawn for their stores); {variant:.1} drawn with the variant, {whole:.1} drawn whole \
         (its variant not made yet, or none), {partial:.1} with a pixel of only some of its samples enabled (drawn as \
         all of them); {skipped:.1} draws not recorded (no pixel enabled); since the start: {} pixel programs' \
         variants translated ({} of programs the console depth-tests before they run, {} of those storing through \
         views, which the variant runs for pixels the depth test rejects), {} variant pipelines made ({} given a pixel \
         stage)",
        p0 + p1 + p2 + p3 + p4,
        total(Translated),
        total(TranslatedFirst),
        total(TranslatedFirstStores),
        total(Made),
        total(MadeStage),
    );
}

/// The indirect lines (diagnostics): root views inside list blocks, per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_report(frames: f64) {
    split_report(frames);
    quad_report(frames);
    let views = UPLOAD_VIEWS[0].swap(0, Ordering::Relaxed);
    let bytes = UPLOAD_VIEWS[1].swap(0, Ordering::Relaxed);
    if views > 0 {
        tracing::debug!(
            "  root views inside a block their list handed out (the list's allocation method): {:.1} a frame, {:.3} MB \
             a frame of blocks shown from the list's upload memory, no copy of title memory",
            views as f64 / frames,
            bytes as f64 / 1e6 / frames,
        );
    }
}

/// Diagnostics: an unordered access view a command binds, as
/// [`State::note_views`] tells them apart: title memory `[start, end)`, or a
/// texture by the title's resource (a placed one by its memory's address).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum ViewKey {
    Range(u64, u64),
    Texture(usize),
}

#[cfg(feature = "diagnostics")]
impl ViewKey {
    /// Whether the two name memory in common.
    fn meets(&self, other: &ViewKey) -> bool {
        match (self, other) {
            (ViewKey::Range(a, b), ViewKey::Range(c, d)) => a < d && c < b,
            (ViewKey::Texture(a), ViewKey::Texture(b)) => a == b,
            _ => false,
        }
    }
}

/// Diagnostics: a view bound in a host list: the title's barrier calls
/// ordering execute-indirect recorded into the list before its last bind,
/// and the barrier calls of any kind before its last bind by a command
/// that may store, if one did (`crate::barriers::epochs`).
#[cfg(feature = "diagnostics")]
struct Bound {
    key: ViewKey,
    ordering: u64,
    stored: Option<u64>,
}

/// Diagnostics: the unordered access views bound in one host list (its
/// number, [`HostList::id`]), whether an indirect execution of the title's
/// record was recorded into it, and the keys of the command in hand.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Views {
    list: u64,
    bound: Vec<Bound>,
    indirect: bool,
    keys: Vec<ViewKey>,
}

#[cfg(feature = "diagnostics")]
impl crate::host::Reuse for Views {
    fn reuse(&mut self) {
        self.list = 0;
        self.bound.reuse();
        self.indirect = false;
        self.keys.reuse();
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires D3D12; two real shader-visible heaps, no title"]
fn every_rebound_stride_table_lives_until_the_list_is_released() {
    let list = crate::host::host().unwrap().new_list().unwrap();
    let heaps = [crate::descriptor::test_view_heap(), crate::descriptor::test_view_heap()];
    let mut state = Box::<State>::default();
    for heap in &heaps {
        state.set_heaps(&[std::ptr::from_ref(heap.as_ref()).cast()]);
        let host = heap.host().unwrap();
        assert_eq!(state.heap_buffers(&list), host.strides_gpu());
    }
    for heap in &heaps {
        assert!(list.kept_for_test(heap.host().unwrap().strides_buffer().unwrap()));
    }
    list.close();
    list.release();
    for heap in &heaps {
        assert!(!list.kept_for_test(heap.host().unwrap().strides_buffer().unwrap()));
    }
    let host_pointers: Vec<usize> = heaps
        .iter()
        .map(|heap| std::ptr::from_ref(heap.host().unwrap()) as usize)
        .collect();
    {
        let mut guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        let picks = guard.get_or_insert_with(Default::default);
        for &at in &host_pointers {
            picks.entry(at).or_insert_with(Picks::default);
        }
    }
    drop(heaps);
    let guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
    for &at in &host_pointers {
        assert!(
            !guard.as_ref().is_some_and(|picks| picks.contains_key(&at)),
            "a destroyed heap's picks must go"
        );
    }
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    hud_radar_group: u8,
    /// `LARP_MESH_REPACK=split` (GPU-RECOMPILE-3 route 1): the cut record buffer the mesh draw
    /// being prepared binds in place of its table entry (`mesh_repack::split_select`); None off.
    split_bind: Option<crate::mesh_repack::SplitBind>,
    /// The stage whose lists are being built is the split draw's mesh stage.
    split_here: bool,
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The bound targets as one number, for the zones of the card's time
    /// (`crate::cardzones::mark`): another set, another zone.
    targets_key: u64,
    /// What the bound depth view needs of its texture ([`depth_state`]):
    /// `DEPTH_WRITE` or `DEPTH_READ`.
    depth_state: u32,
    /// The host list's last uses of its textures (`HostList::uses_key`)
    /// and the depth view's use when the targets were last noted as used:
    /// while both are the same they are not noted again
    /// ([`State::targets_used`]). Dropped whenever the targets are set.
    targets_noted: Option<((u64, u64), u32)>,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The views those handles named when the title set the targets: what
    /// the host list is given when the targets are set on it again
    /// ([`State::set_again`]), whatever the title wrote into the
    /// descriptors since.
    target_views: Vec<crate::descriptor::RtvRecord>,
    depth_view: Option<crate::descriptor::RtvRecord>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    /// The last draw had an empty clip rectangle in place of them (`LARP_ABLATE`).
    ablate_cut: Cut,
    /// Reused output for the HUD's projected scissors; avoids one Vec allocation per draw.
    hud_scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The quad sample mask the title set since it last set a pipeline
    /// ([`State::set_quad_mask`]); none: the pipeline's own sample mask on all
    /// four pixels of the quad. A host list that continues this one after a
    /// cut needs nothing of it: every draw picks its pipeline and sets the
    /// mask's dword ([`State::quad_pipeline`]).
    quad_mask: Option<u64>,
    /// What the mask does to a draw with the host pipeline at this address
    /// ([`State::quad_class`]), until the title sets a mask or a pipeline.
    quad_classed: Option<(usize, Quad)>,
    /// The pixels of the quad the draw being bound enables, for its pixel
    /// stage's dword (`larp_shader::emit::USER_QUAD_MASK`).
    quad_bits: u32,
    /// A mesh prepass being bound (`LARP_MESH_PREPASS`, [`State::dispatch_mesh`]).
    prepass: PrepassBind,
    /// Binds made (each draw's or dispatch's), and at the last prepass: the list, its binds
    /// and barriers then, and the length of its run (for the runs' counts, [`PREPASSED`]).
    binds: u64,
    prepass_run: (u64, u64, u64, u64),
    /// The pass of a held run ([`PrepassPass`]), and what its compute pass bound for each mesh
    /// dispatch in order (`None`: none ran, the dispatch draws as before), which its thin pass
    /// takes.
    prepass_pass: PrepassPass,
    prepass_queue: std::collections::VecDeque<Option<PrepassBind>>,
    /// The table slots of the held run's compute pass: its block's first, and taken so far.
    prepass_slots: Option<(u64, u64)>,
    prepass_serial: u32,
    prepass_batch_word: Option<u32>,
    /// Bounded batches: 0, or 1 in the batch that runs the dispatches its first round's
    /// full page counter refused (`crate::list::thin::flush_run`), with their refused
    /// records by ordinal (the record's buffer and offset; the refused part at +12).
    prepass_round: u8,
    prepass_refused: std::collections::HashMap<u32, (ID3D12Resource, u64)>,
    prepass_routed: std::collections::HashMap<u32, RoutedMesh>,
    /// Diagnostics: a quad sample mask not all enabled was set and no draw has
    /// used it yet.
    #[cfg(feature = "diagnostics")]
    quad_unused: bool,
    /// Diagnostics: the unordered access views bound in the host list
    /// ([`State::note_views`]).
    #[cfg(feature = "diagnostics")]
    views: Views,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    /// The root arguments the host list has under those root signatures.
    sent: Sent,
    host_heaps: [usize; 2],
    /// What the host list was last given, by value (`LARP_STATE_COUNT`, `LARP_STATE_DEDUP`).
    on_host: crate::statesets::OnHost,
    /// The host list ([`HostList::id`]) and the view heap's table (its GPU
    /// address) that [`State::heap_buffers`] and [`State::view_shifts`] last
    /// asked the list about: a bind of the same takes no lock of the list's.
    /// Cached `(list_id, heaps, gpu)` for `heap_buffers` ([0]) and `view_shifts` ([1]).
    heap_tables: [(u64, [usize; 2], u64); 2],
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// The host resources of the views made at single slots of the list's
    /// own that its tables' lists name (views not staged, unsigned twins):
    /// held until the list has run.
    held: Vec<HeldResource>,
    // Direct-mapped hints only. Collisions cost an extra retained reference.
    raw_pins: [usize; 16],
    /// The state's place in the order of lists
    /// (`crate::descriptor::stage::Live`): live from its first bind of
    /// tables through lists until the list has run or is reset, so the
    /// staged slots its lists name stay what they show meanwhile, with
    /// nothing held for them.
    live: crate::descriptor::stage::Live,
    /// The staged slots the host list's tables named and made readable
    /// ([`Seen`]).
    seen: Seen,
    /// Root UAVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none, 0) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_uav_slots: crate::host::FastMap<(usize, u64, u64), RootSlot>,
    /// Graphics, compute: by root parameter, the view table the title bound
    /// there last, what describes it, and the list of a transient one
    /// ([`SlotTable`]).
    table_slots: [Vec<SlotTable>; 2],
    /// The lists of the title's persistent tables, by the table's index in
    /// its array (`crate::tablefill`): a persistent table is bound again
    /// at whatever slot with no fill, and its list stands while nothing
    /// wrote into it.
    persistent: crate::host::FastMap<u32, Box<Built>>,
    /// Recycled [`Built`] allocations for [`State::persistent`], capped so
    /// idle lists do not retain per-table scratch buffers indefinitely.
    built_pool: Vec<Box<Built>>,
    /// What stands in a list's place while [`State::stand`] has it: a list
    /// is taken out and put back by its pointer, at every bind of a table.
    lent: Option<Box<Built>>,
    /// Single dynamic slots the list took and has not used yet, and the
    /// title heap they are of.
    singles: (usize, Vec<u32>),
    /// The raw view of each scratch chunk that holds lists, by the title
    /// heap and the chunk's buffer: its dynamic slot; under chunk 0, the
    /// slot that reads zeros for null constant views
    /// ([`State::null_constants`]).
    list_views: crate::host::FastMap<(usize, usize), u32>,
    // Slots and their resource references belong to this list until tables_done.
    raw_constants: crate::host::FastMap<(usize, usize, u64, u64), u32>,
    transient_cache: Vec<Built>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// The blocks the list handed out to the title (`list.rs`,
    /// `allocate_upload`) since its reset.
    upload_blocks: Vec<UploadBlock>,
    /// The host lists the recording was continued on (cuts at waits).
    part: u64,
    /// Vectors a bind fills and empties again ([`Scratch`]).
    scratch: Scratch,
    /// Host copies the list's draws found by address ([`Memo`]).
    memo: Memo,
    /// Where the host list's root SRVs of table constant views read ([`DirectMemo`]).
    direct: DirectMemo,
    /// What the host list's vertex buffers and its index buffer were recorded
    /// from ([`InputKey`]); none: the next draw that reads them records them.
    input_vertex: Option<InputKey>,
    input_index: Option<InputKey>,
    /// The host copies those recordings named (whether the index buffer's,
    /// the copy, the address and bytes asked): a draw that records nothing
    /// again still notes its use of each ([`crate::shadow::Shadow::used_by`]).
    input_copies: Vec<(bool, std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    /// True only right after [`State::clear_for_recycle`], so [`State::reset`]
    /// on an untouched spare state can skip a redundant [`State::clear`].
    recycled_clean: bool,
}

/// What a recording of the vertex buffers or the index buffer on a host list
/// rests on, beside the title's own set calls (which empty the note): the
/// list and its refreshes ([`HostList::refresh_key`]: another host list has
/// nothing set, and after the list's refreshes were emptied each copy is
/// asked again), the count of changes and the frame the host copies were
/// found at (as [`Memo`] keeps its answers), and the pipeline's vertex slots
/// (0 for the index buffer).
type InputKey = ((u64, u64), u64, u64, u32);

/// The host resource of a view made at a single slot of a list's own
/// ([`State::held`]).
struct HeldResource(#[allow(dead_code)] ID3D12Resource);
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HeldResource {}

fn raw_pin_miss(pins: &mut [usize; 16], ptr: usize) -> bool {
    let entry = &mut pins[(ptr >> 4) & 15];
    std::mem::replace(entry, ptr) != ptr
}

#[test]
fn raw_pin_collision_and_reset() {
    let mut pins = [0; 16];
    assert!(raw_pin_miss(&mut pins, 16));
    assert!(!raw_pin_miss(&mut pins, 16));
    assert!(raw_pin_miss(&mut pins, 272));
    assert!(raw_pin_miss(&mut pins, 16));
    pins.fill(0);
    assert!(raw_pin_miss(&mut pins, 16));
}

/// The repeat check found a skipped push of `what` (at `at`, under the
/// note `note`) missing: counted, the first 16 said.
#[cfg(feature = "diagnostics")]
fn repeat_differs(what: &str, at: u64, note: u64) {
    use crate::descriptor::host::drawstat;
    drawstat::add(drawstat::REPEAT_DIFFERENT, 1);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            note,
            "bind path check: {what} was skipped as a repeat but its list does not have it (the first 16 are said)"
        );
    }
}

/// Who asks the bind path for a host copy by address, for the counts
/// (`drawstat::FINDS` + this, but for the last).
#[derive(Clone, Copy)]
enum Asker {
    Vertex,
    Index,
    RootCbv,
    ViewBias,
    Constants,
    Indirect,
    /// A buffer view of a table, resolved by `buffer_copy` (one or two
    /// finds).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    TableView,
    /// Counted apart (`drawstat::FIND_ROOT_SRV`).
    RootSrv,
}

impl Asker {
    #[cfg(feature = "diagnostics")]
    fn words(self) -> &'static str {
        match self {
            Asker::Vertex => "a vertex buffer",
            Asker::Index => "an index buffer",
            Asker::RootCbv => "a root constant view",
            Asker::RootSrv => "a root shader resource view",
            Asker::ViewBias => "a root view's bias",
            Asker::Constants => "a table's constant view",
            Asker::Indirect => "indirect arguments or count",
            Asker::TableView => "a table's buffer view",
        }
    }
}

/// Slots of a [`Memo`].
const MEMO_SLOTS: usize = 64;

/// The host copies `crate::shadow::find` gave a list's draws, by (address,
/// length), one per slot by a hash of the two (a later answer takes the
/// slot); bytes of the fed heap are answered ahead of it ([`Memo::find`]). An answer stands while no change was told
/// (`crate::descriptor::stage::seq`: every change of what `find` answers
/// for an address is told, `crate::shadow`), in the frame it was given in.
/// Emptied when the count moves or the frame changes (at the next ask), and
/// when the list's tables are done or its state cleared: it holds copies no
/// longer than the list's own refreshes do, and never keeps a window of
/// memory outside buffers from being let go once its list has run
/// (`crate::shadow::let_go_idle` lets one go only when nothing else holds
/// it).
#[derive(Default)]
struct Memo {
    slots: Vec<Option<(u64, u64, std::sync::Arc<crate::shadow::Shadow>)>>,
    /// Slots that hold an answer.
    filled: usize,
    /// The count of changes and the frame the answers were given at.
    seq: u64,
    frame: u64,
}

impl Memo {
    fn clear(&mut self) {
        if self.filled > 0 {
            self.slots.iter_mut().for_each(|s| *s = None);
            self.filled = 0;
        }
    }

    /// The copy `crate::shadow::find(address, len)` gives now: kept, or
    /// found and kept.
    #[track_caller]
    fn find(&mut self, address: u64, len: u64, asker: Asker) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        #[cfg(not(feature = "diagnostics"))]
        let _ = asker;
        // Bytes of the fed heap: its one copy, which every title buffer in
        // the heap answers with and no change replaces
        // (`crate::descriptor::host::fed_bytes`): no lookup, nothing kept.
        if let Some(fed) = crate::heapfeed::copy_holding(address, len) {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_FED, 1);
                let stamp = crate::descriptor::stage::seq();
                let fresh = crate::shadow::find(address, len);
                resolved_check::compare(
                    asker.words(),
                    "the fed heap",
                    address,
                    len,
                    stamp,
                    None,
                    Some((fed, address, len)),
                    fresh.as_ref().map(|f| (f, address, len)),
                );
            }
            return Some(fed.clone());
        }
        // Before the find: a change it does not see moves the count after.
        let seq = crate::descriptor::stage::seq();
        let frame = crate::frame::current();
        if seq != self.seq || frame != self.frame {
            self.clear();
            self.seq = seq;
            self.frame = frame;
        }
        if self.slots.is_empty() {
            self.slots.resize_with(MEMO_SLOTS, || None);
        }
        let h = (address ^ address >> 17 ^ len.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let i = (h >> 58) as usize % MEMO_SLOTS;
        if let Some((a, l, shadow)) = &self.slots[i]
            && *a == address
            && *l == len
        {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_MEMO, 1);
                let fresh = crate::shadow::find(address, len);
                resolved_check::compare(
                    asker.words(),
                    "the draw state's memo",
                    address,
                    len,
                    self.seq,
                    None,
                    Some((shadow, address, len)),
                    fresh.as_ref().map(|f| (f, address, len)),
                );
            }
            shadow.used_again();
            return Some(shadow.clone());
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(
            match asker {
                Asker::RootSrv => drawstat::FIND_ROOT_SRV,
                asker => drawstat::FINDS + asker as usize,
            },
            1,
        );
        let found = crate::shadow::find(address, len);
        if let Some(shadow) = &found {
            if self.slots[i].is_none() {
                self.filled += 1;
            }
            self.slots[i] = Some((address, len, shadow.clone()));
        }
        found
    }
}

/// Diagnostics builds: every kept answer
/// used is compared with the one found now; differences counted, the first
/// few said.
#[cfg(feature = "diagnostics")]
mod resolved_check {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use crate::descriptor::host::drawstat;
    use crate::shadow::Shadow;

    /// A kept answer (`kept`: copy, address, bytes) against the one found
    /// now (`fresh`), for `asker`, kept by `cache` with the count of
    /// changes at `stamp`: a memo's (`range` none: any change since empties
    /// it), or a staged view's, the count up to which no change told met
    /// its `range`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compare(
        asker: &str,
        cache: &str,
        address: u64,
        len: u64,
        stamp: u64,
        range: Option<(u64, u64)>,
        kept: Option<(&Arc<Shadow>, u64, u64)>,
        fresh: Option<(&Arc<Shadow>, u64, u64)>,
    ) {
        drawstat::add(drawstat::CHECK_COMPARED, 1);
        let same = match (kept, fresh) {
            (Some(k), Some(f)) => Arc::ptr_eq(k.0, f.0) && k.1 == f.1 && k.2 == f.2,
            (None, None) => true,
            _ => false,
        };
        if same {
            return;
        }
        // A change told since the stamp that could account for it: the
        // kept answer may be one a change on another thread replaced
        // meanwhile. None: a change of the answer was not told (the
        // premise of the kept answers).
        let now = crate::descriptor::stage::seq();
        let told = match range {
            Some(range) => crate::descriptor::stage::met_since(stamp, range),
            None => now != stamp,
        };
        drawstat::add(if told { drawstat::CHECK_DIFFERENT_TOLD } else { drawstat::CHECK_DIFFERENT }, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            let copy = |c: Option<(&Arc<Shadow>, u64, u64)>| match c {
                Some((s, a, l)) => {
                    let (start, bytes) = s.span();
                    format!("copy {} of {start:#x}+{bytes:#x} ({}), read {a:#x}+{l:#x}", s.id(), s.placement())
                }
                None => "none".into(),
            };
            tracing::warn!(
                address = format_args!("{address:#x}"),
                len,
                stamp,
                now,
                told,
                "bind path check: {cache} kept for {asker} another host copy than a find gives now: kept {}, found {} \
                 (the first 16 are said)",
                copy(kept),
                copy(fresh),
            );
        }
    }
}

/// The temporaries of a bind, kept with the list's state so that a bind
/// allocates none (a run's profile: heap allocation 6% of the recording
/// threads' samples). Each is emptied where it is filled; what one holds
/// between binds is never read.
#[derive(Default)]
struct Scratch {
    /// A stage's user-data dwords ([`State::bind`]).
    values: Vec<u32>,
    /// The tables' user-data dwords of a stage that reads its tables
    /// through lists, by root parameter ([`State::table_lists`]).
    made: Vec<(u8, u32)>,
    /// [`State::memory_ready`]: the root views' addresses and the root
    /// constants.
    addresses: Vec<u64>,
    constants: Vec<u32>,
    /// [`State::set_targets`]: the host's render target views.
    rtvs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    /// [`State::table_lists`]: the words of the stage's own lists, where
    /// the stage reads each table's list, and the entries one table
    /// selects.
    words: Vec<u32>,
    starts: Vec<Placed>,
    selected: Vec<u32>,
}

impl Scratch {
    fn clear(&mut self) {
        use crate::host::Reuse;
        let Scratch { values, made, addresses, constants, rtvs, words, starts, selected } = self;
        values.reuse();
        made.reuse();
        addresses.reuse();
        constants.reuse();
        rtvs.reuse();
        words.reuse();
        starts.reuse();
        selected.reuse();
    }
}

/// Memory the list handed out for the CPU to write and the GPU to read at
/// the same address, the list's until its reset: ours, from our heap, not
/// title memory. A root view bound inside it shows the block's bytes as
/// they are when the list is submitted, in the host list's upload memory;
/// no copy of title memory is made for it.
struct UploadBlock {
    start: u64,
    len: u64,
    /// The block's bytes in the host list's upload memory: the buffer, the
    /// offset there and the host GPU address. Made at the first bind, and
    /// again after a cut (the part before keeps its own memory).
    copy: Option<(ID3D12Resource, u64, u64)>,
}

/// Root views bound inside a list's upload block, and their bytes, since
/// the last report.
#[cfg(feature = "diagnostics")]
static UPLOAD_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Drop for State {
    fn drop(&mut self) {
        crate::descriptor::release_dynamic(&self.dynamic);
    }
}

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its lists and root views took, and what those slots
    /// show, are given back, not kept until the title resets the list.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        self.mark_used();
        self.memo.clear();
        self.on_host.forget();
        self.input_vertex = None;
        self.input_index = None;
        self.input_copies.clear();
        // The staged slots its lists named may be given back.
        self.live.end();
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("descriptor tables: a list ran again after they were given back"));
        }
        crate::descriptor::release_dynamic(&self.dynamic);
        self.dynamic.clear();
        self.held.clear();
        self.raw_pins.fill(0);
        self.root_uav_slots.clear();
        // The lists name the slots given back: built again at their next
        // bind (the tables stay described).
        self.table_slots.iter_mut().flatten().for_each(SlotTable::reuse);
        for (_, mut b) in self.persistent.drain() {
            b.reuse();
            if self.built_pool.len() < BUILT_POOL_MOST {
                self.built_pool.push(b);
            }
        }
        crate::host::Reuse::reuse(&mut self.persistent);
        self.singles.1.clear();
        self.list_views.clear();
        self.raw_constants.clear();
        self.transient_cache.clear();
        self.tables_gone = true;
    }
}

/// A table slot index. `tablefill::INDEX` is the complete index field in
/// an entry, so the byte-slot lists need no wider integer.
type TableSlot = u16;
const _: () = assert!(crate::tablefill::INDEX <= TableSlot::MAX as u32);

/// A view table's list of host view slots ([`State::table_lists`]): a word
/// per slot of the table, the slot its entry's record names
/// ([`State::list_entry`]) for an entry its layout names and the null slot
/// for one it does not (the title does not write such a slot: it holds the
/// page's earlier bytes). Built once at the first draw or dispatch
/// that reads the table, from its description (`crate::tablefill`): a
/// transient table is not written after its fill, so a later bind finds
/// the list where it lies and reads nothing of the table.
///
/// The list stands in the part of the title's list it was built in
/// ([`State::replay`]), in the host list it was built for (its words lie in
/// that list's scratch memory and name the slots it holds), while the state
/// is live as it was then ([`State::live`]: the staged slots it names stay
/// what they show), for the view heap it names slots
/// of, and for a persistent table while nothing wrote into the table
/// (`crate::tablefill::writes`); otherwise it is built again.
///
/// The list's words are the table's: every stage that reads the table reads
/// them (or its own copy of them with some entries replaced,
/// [`State::stage_lists`]). Making an entry's memory readable is the
/// reading stage's work, done for the entries that stage names or selects
/// and no others (a table holds views its stages do not all read, and a
/// view with no steady answer is made readable at every use); an entry
/// named by its bytes' place has the list's read of the fed heap noted at
/// the build, whoever reads it ([`bytes_word`]). So each entry keeps whether that work is
/// owed ([`OWED`]): not done yet, or done with no steady answer (`readable`:
/// unordered access through a copy whose writes do not stay, a view the
/// title placed, a depth texture, unordered access to a texture), and how
/// long the work done stands ([`Lasts`], at [`LASTS_SHIFT`]). A bind does
/// it for the owed entries its stage reads, through the entry's view with
/// nothing taken ([`State::read_entry`]), and reads nothing else; with no
/// entry owed (`owed`), it reads no entry at all. Which those are it finds
/// without a look at the table's other entries: the owed entries are bits
/// by slot (`owing`), and so are the entries a stage names
/// (`TablePlan::named_bits`).
///
/// What undoes that work is an event of the host list, told by the counts
/// the state keeps: the list's bits of buffer views or of texture views
/// emptied ([`Seen`]), after which the work of the entries that lasts
/// until then ([`Lasts::Counts`]) is owed again; a write lock on a buffer
/// object opened, after which the work of the entries of buffer objects'
/// copies is ([`Lasts::Opening`]); and a staged view's slot that may have
/// moved (`stage::moved`), after which the entries are taken again by the
/// function that built them. An entry whose copy's card buffer is the
/// layer's ([`Lasts::List`]) owes nothing more while the list stands: the
/// host list holds the copy, which is all it needs of it.
///
/// A transient table is filled anew for nearly every draw, and most of a
/// fill's records are those of the fill before at the same root slot (the
/// title's flush fills a table whole when one of its slots was bound). So
/// where the list of the fill before would stand but for the new fill, the
/// new list is built from it ([`State::stand`]): an entry whose record's
/// 32 bytes are the ones its word was found from keeps its word, its owed
/// work and how long that lasts, exactly as in a list that stands. The
/// others are found as a build finds them; so is a constant view whose
/// place holds bytes taken when it was made (a copy on the card, scratch
/// memory): only constants the card reads in place are carried, since a
/// fill is at another point of the list than the fill before. A single
/// slot of the list's own is taken again for the same record, as at a walk
/// again. A list no word of which changed keeps its place too.
#[derive(Default, Clone)]
struct Built {
    /// It holds a list.
    made: bool,
    /// Where it stands: the part of the title's list, the host list
    /// ([`HostList::id`]), the state's serial in the order of lists
    /// ([`State::live`]), the view heap (`heap_key`), the persistent
    /// table's writes (else 0).
    part: u64,
    list: u64,
    live: u64,
    heap: usize,
    writes: u64,
    /// Built for a stage that stores, with the objects its writable views name out of the class
    /// first (`crate::bufobj::store_leave_first`; else false).
    stores: bool,
    /// The counts its entries' words and work stand under.
    counts: Counts,
    /// The table's size in slots.
    count: u32,
    /// The entries its layout names, each its index in the table, its class
    /// (`crate::tablefill::CLASS_SHIFT`), how long its work done stands
    /// ([`Lasts`], at [`LASTS_SHIFT`]), whether its work is owed again at
    /// its next use ([`OWED`]) and what its word is ([`Own`], at
    /// [`OWN_SHIFT`]).
    entries: Vec<u32>,
    /// How many of `entries` are [`OWED`], and which, a bit by the entry's
    /// slot of the table.
    owed: u32,
    owing: Vec<u64>,
    /// By slot of the table, its entry's place in `entries` plus one (0: the
    /// layout names none there).
    at: Vec<u16>,
    /// The list: a word per slot, at least one.
    words: Vec<u32>,
    /// The slots whose word names bytes of the fed heap by their place
    /// ([`bytes_word`]): a stage whose program takes one as a slot alone
    /// reads a view of them at it, in a list of its own
    /// ([`State::stage_lists`]).
    bytes: Vec<TableSlot>,
    /// Where its words lie: the scratch chunk (its buffer, as a number) and
    /// the byte offset there.
    chunk: usize,
    offset: u64,
    /// A transient table's, for a build from the list of the fill before
    /// at this root slot ([`State::stand`]): whether a list stood here when
    /// the fill now bound was bound ([`State::set_table`]), the layout the
    /// list was built from, and by entry the 32 bytes of the record its
    /// word was found from (none past the heap's end).
    prior: bool,
    layout: u64,
    records: Vec<Option<[u64; 4]>>,
    /// The entries and the bytes' slots of the list before, while a build
    /// reads them (kept for their room).
    before: Vec<u32>,
    before_bytes: Vec<TableSlot>,
    /// During the bind that built the list from the list before: the
    /// entries the build found anew, a bit by the entry's slot of the table
    /// (their work was done by the build; the carried ones' is owed work).
    found: Vec<u64>,
}

/// The counts a list's entries were walked under ([`Built`]):
/// `stage::moved`, and [`Seen`]'s of the bits of buffer views, of texture
/// views and of buffer objects' views emptied.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Counts {
    moved: u64,
    buffers: u64,
    textures: u64,
    objects: u64,
}

/// The entries of a table a stage reads: those it names (`TablePlan::named`,
/// by entry, and as bits) and those a bind selects beside them (by a root
/// constant, or moved halves through), in order.
#[derive(Clone, Copy)]
struct Reads<'a> {
    named: &'a [Option<ResourceType>],
    bits: &'a [u64],
    picks: &'a [u32],
}

impl Reads<'_> {
    fn names(&self, k: u32) -> bool {
        self.named.get(k as usize).is_some_and(Option::is_some)
    }

    fn has(&self, k: u32) -> bool {
        self.names(k) || self.picks.binary_search(&k).is_ok()
    }
}

/// The view table a root parameter has, as the title last bound it there:
/// its address, what describes it, and its list if it is a transient table
/// (a persistent table's is the state's, [`State::persistent`]).
///
/// `used`: the slot was set or its list built since its list was last
/// emptied ([`SlotTable::reuse`]): the empty at a list's end skips the
/// slots no bind of the list touched, whose lists, behind boxes of their
/// own, are empty already.
#[derive(Default)]
struct SlotTable {
    table: u64,
    described: Described,
    used: bool,
    built: Box<Built>,
}

/// Max capacity kept per vector inside a [`Built`] across list resets.
const BUILT_KEEP_BYTES: usize = 4 << 10;
/// Max recycled [`Built`] boxes kept per idle [`State`].
const BUILT_POOL_MOST: usize = 8;

fn reuse_built_vec<T>(v: &mut Vec<T>) {
    if v.capacity().saturating_mul(std::mem::size_of::<T>()) > BUILT_KEEP_BYTES {
        *v = Vec::new();
    } else {
        v.clear();
    }
}

impl Built {
    /// A list built for a stage that stores nothing may name uploaded copies: it does not serve
    /// one that stores.
    fn serves(&self, stores: bool) -> bool {
        !stores || self.stores
    }

    /// Empties the built list and drops oversized per-vector capacities so
    /// idle command lists do not retain megabytes of descriptor-table scratch.
    fn reuse(&mut self) {
        self.made = false;
        self.prior = false;
        self.stores = false;
        self.owed = 0;
        reuse_built_vec(&mut self.entries);
        reuse_built_vec(&mut self.owing);
        reuse_built_vec(&mut self.at);
        reuse_built_vec(&mut self.words);
        reuse_built_vec(&mut self.bytes);
        reuse_built_vec(&mut self.records);
        reuse_built_vec(&mut self.before);
        reuse_built_vec(&mut self.before_bytes);
        reuse_built_vec(&mut self.found);
    }
}

impl SlotTable {
    /// Its list emptied ([`Built::reuse`]); nothing to do where it was not
    /// used since it was last emptied.
    fn reuse(&mut self) {
        self.reuse_as(crate::host::list_lean());
    }

    /// [`SlotTable::reuse`], `lean` = `LARP_LIST_LEAN`: off, every slot's
    /// list is emptied, as before.
    fn reuse_as(&mut self, lean: bool) {
        if std::mem::take(&mut self.used) || !lean {
            self.built.reuse();
        }
    }

    fn forget(&mut self) {
        self.table = 0;
        self.described = Described::None;
        self.built.reuse();
    }
}

/// What an entry's word in a list is, for a walk again of the list
/// ([`State::list_entry`]): a staged view's slot or the null slot, found
/// again at every walk; or the list's own, which stands: a single slot
/// with a view of the entry's record made in it, a single slot with the
/// null view made for a view staging refused, the place of a constant
/// view's constants or of a view's bytes ([`bytes_word`]).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum Own {
    None = 0,
    View = 1,
    Refused = 2,
    Place = 3,
}

const OWN_SHIFT: u32 = 30;
/// In an entry of [`Built::entries`]: making its memory readable is owed at
/// its next read by a stage ([`Built`]).
const OWED: u32 = 1 << 29;
/// In an entry of [`Built::entries`]: where its [`Lasts`] is (two bits).
const LASTS_SHIFT: u32 = 27;

/// How long the work of making an entry's memory readable stands in its
/// list ([`Built`], [`Seen`]): until the list's bits of the view's kind are
/// emptied (a mirrored copy, a texture); until a write
/// lock on a buffer object opens (a buffer object's copy, whose read under
/// an open lock the list must note, `crate::bufobj::opened`); while the
/// list stands (a copy whose card buffer is the layer's, held by the list;
/// a constant view's place; the null slot).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum Lasts {
    Counts = 0,
    Opening = 1,
    List = 2,
}

impl Lasts {
    fn of(entry: u32) -> Lasts {
        match entry >> LASTS_SHIFT & 3 {
            1 => Lasts::Opening,
            2 => Lasts::List,
            _ => Lasts::Counts,
        }
    }
}

impl Own {
    fn of(entry: u32) -> Own {
        match entry >> OWN_SHIFT {
            1 => Own::View,
            2 => Own::Refused,
            3 => Own::Place,
            _ => Own::None,
        }
    }
}

/// An entry of a list ([`State::list_entry`]): its word, whether its
/// memory's work is owed again at its next use, how long the work done
/// stands, and what the word is.
struct Entry {
    word: u32,
    owed: bool,
    lasts: Lasts,
    own: Own,
}

/// Where a table's list is, for [`State::built_mut`]: in the root slot,
/// or the state's for a persistent table.
#[derive(Clone, Copy)]
enum At {
    Slot(u8),
    Persistent(u32),
}

/// Where a stage's bind reads a table's list ([`State::table_lists`]): the
/// root parameter, the list's words (the table's, or the stage's own: the
/// table's with unsigned twins in place, or longer than the table), and
/// where they lie.
struct Placed {
    slot: u8,
    source: Source,
    len: usize,
    chunk: usize,
    offset: u64,
}

#[derive(Clone, Copy)]
enum Source {
    Table(At),
    /// From this word of `Scratch::words` on.
    Own(usize),
}

/// The staged slots (`crate::descriptor::stage::numbered`) a draw state's
/// tables named in its host list, a bit each: named (the state's lists
/// named the slot since it was made live, [`State::live`]), and made
/// readable with nothing left to do at a later use in the list
/// ([`Steady`]). A slot named is the same view, of the same copy, while the
/// state stays live, so the bits are emptied when it is made live again (a
/// new serial); the made-readable bits also at another host list (a
/// reset, a cut). Within the list: the bits of a copy whose card buffer is
/// the layer's (`owned_read`, `owned_write`) stand, as the list holds the
/// copy; those of a buffer object's copy (`object_read`) are emptied when
/// a write lock on an object has opened since (`crate::bufobj::opened`,
/// looked at before a bind's first entry); those of the other buffer
/// views when the list's refreshes are emptied (a title copy,
/// `HostList::refresh_key`); the textures' when a texture of the list goes
/// from another use to one that writes it (`HostList::texture_writes`).
#[derive(Default)]
struct Seen {
    staged: Vec<(u64, crate::descriptor::stage::Quick)>,
    stage_move: u64,
    /// The state's serial in the order of lists the bits stand under.
    live: u64,
    list: u64,
    refresh: u64,
    textures: u64,
    /// `crate::bufobj::opened` as last looked at.
    opened: u64,
    named: Bits,
    /// Buffer views ready for a read, for unordered access; texture views
    /// ready for a read.
    read: Bits,
    write: Bits,
    texture: Bits,
    /// Buffer views of a copy whose card buffer is the layer's, held by the
    /// list: ready for a read, for any use (the fed heap's, whose shader
    /// writes stay in it).
    owned_read: Bits,
    owned_write: Bits,
    /// Buffer views of a buffer object's copy ready for a read.
    object_read: Bits,
    /// How often the buffer views' bits (`read`, `write`), the texture
    /// views' (`texture`) and the buffer objects' (`object_read`) were
    /// emptied, each with `named` too: while one stands, every bit of its
    /// kind set since stays set ([`Counts`]).
    buffers_emptied: u64,
    textures_emptied: u64,
    objects_emptied: u64,
}

/// What a later use of a view made readable needs in the same list
/// (`readable`'s answer): nothing until the list's refreshes are emptied, for
/// a read ([`Steady::Read`]) or any use ([`Steady::Any`]: a view of
/// nothing); nothing while the
/// list stands, for a read or (`writes`: the fed heap's) any use
/// ([`Steady::Held`]: a copy whose card buffer is the layer's, which the
/// list holds); nothing until a write lock on a buffer object opens, for a
/// read ([`Steady::Object`]); nothing until a texture of the list is
/// written, for a read ([`Steady::Texture`]).
#[derive(Clone, Copy)]
enum Steady {
    Read,
    Any,
    Held { writes: bool },
    Object,
    Texture,
}

impl Steady {
    fn lasts(self) -> Lasts {
        match self {
            Steady::Read | Steady::Any | Steady::Texture => Lasts::Counts,
            Steady::Held { .. } => Lasts::List,
            Steady::Object => Lasts::Opening,
        }
    }
}

impl Seen {
    fn quick(&mut self, r: &crate::descriptor::Record) -> Option<crate::descriptor::stage::Quick> {
        use crate::descriptor::stage;
        static MEMO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // Only ordinary immutable records. Carried records have additional keys.
        if r.generation == 0 || r.generation >> 30 != 0
            || !*MEMO.get_or_init(|| std::env::var("LARP_STAGED_MEMO").as_deref() == Ok("1")) {
            return stage::quick(r);
        }
        let moved = stage::moved();
        if self.stage_move != moved {
            self.staged.clear();
            self.stage_move = moved;
        }
        let key = (u64::from(r.generation) << 32) | u64::from(r.i);
        let at = r.i as usize & 511;
        if let Some(&(saved, answer)) = self.staged.get(at) && saved == key {
            return Some(answer);
        }
        let answer = stage::quick(r)?;
        if self.staged.is_empty() { self.staged.resize(512, (0, answer)); }
        self.staged[at] = (key, answer);
        Some(answer)
    }

    fn clear(&mut self) {
        self.staged.clear();
        (self.live, self.list, self.refresh, self.textures) = (0, 0, 0, 0);
        self.named.clear();
        self.empty_list_bits();
    }

    /// Every made-readable bit, at another host list or serial.
    fn empty_list_bits(&mut self) {
        self.read.clear();
        self.write.clear();
        self.texture.clear();
        self.owned_read.clear();
        self.owned_write.clear();
        self.object_read.clear();
        self.buffers_emptied += 1;
        self.textures_emptied += 1;
        self.objects_emptied += 1;
    }

    /// Before a bind of `list`'s tables, the state live with serial `live`.
    fn begin(&mut self, list: &HostList, live: u64) {
        if self.live != live {
            self.clear();
            self.live = live;
        }
        let id = list.id();
        if self.list != id {
            self.list = id;
            self.staged.clear();
            self.empty_list_bits();
            self.refresh = list.refresh_key().1;
            self.textures = list.texture_writes();
        }
    }

    /// Whether slot `n`'s view was made readable for a use of `kind` in
    /// `list`, with nothing left to do now, and how long that stands;
    /// `texture`: it views a texture.
    fn ready(&mut self, list: &HostList, n: usize, kind: ResourceType, texture: bool) -> Option<Lasts> {
        if texture {
            (kind == ResourceType::Srv && {
                self.textures_now(list);
                self.texture.test(n)
            })
            .then_some(Lasts::Counts)
        } else if kind == ResourceType::Uav {
            if self.owned_write.test(n) {
                return Some(Lasts::List);
            }
            self.refreshes_now(list);
            self.write.test(n).then_some(Lasts::Counts)
        } else {
            if self.owned_read.test(n) {
                return Some(Lasts::List);
            }
            if self.object_read.test(n) {
                return Some(Lasts::Opening);
            }
            self.refreshes_now(list);
            self.read.test(n).then_some(Lasts::Counts)
        }
    }

    /// Slot `n`'s view was made readable in `list`, `steady` so.
    fn made_ready(&mut self, list: &HostList, n: usize, steady: Steady) {
        match steady {
            Steady::Held { writes } => {
                self.owned_read.set(n);
                if writes {
                    self.owned_write.set(n);
                }
            }
            Steady::Object => self.object_read.set(n),
            Steady::Read | Steady::Any => {
                self.refreshes_now(list);
                self.read.set(n);
                if matches!(steady, Steady::Any) {
                    // (A view of nothing is a texture view to `quick` too.)
                    self.textures_now(list);
                    self.write.set(n);
                    self.texture.set(n);
                }
            }
            Steady::Texture => {
                self.textures_now(list);
                self.texture.set(n);
            }
        }
    }

    fn refreshes_now(&mut self, list: &HostList) {
        let epoch = list.refresh_key().1;
        if epoch != self.refresh {
            self.refresh = epoch;
            self.read.clear();
            self.write.clear();
            self.buffers_emptied += 1;
        }
    }

    fn textures_now(&mut self, list: &HostList) {
        let writes = list.texture_writes();
        if writes != self.textures {
            self.textures = writes;
            self.texture.clear();
            self.textures_emptied += 1;
        }
    }

    /// Before a bind's first entry (and only then: an ask of a buffer
    /// object's copy at that bind saw every lock this count includes).
    fn objects_now(&mut self) {
        let opened = crate::bufobj::opened();
        if opened != self.opened {
            self.opened = opened;
            self.object_read.clear();
            self.objects_emptied += 1;
        }
    }
}

/// A staged entry of a list, for the report's counts (diagnostics builds):
/// its slot answered by the kept views' table, by the slot its record
/// carried, by the fallback (the binding thread's views of per-frame
/// memory, the views of placed memory kept by address), made now; the
/// list's first sight of the slot, a later one.
#[derive(Clone, Copy)]
enum Sight {
    Table,
    Carried,
    Fallback,
    Made,
    First,
    Repeat,
}

#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
fn count_view(sight: Sight) {
    #[cfg(feature = "diagnostics")]
    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::SIGHTS + sight as usize, 1);
}

/// Bits by number, grown as set; emptied by the words set since.
#[derive(Default)]
struct Bits {
    words: Vec<u64>,
    set: Vec<u32>,
}

impl Bits {
    fn test(&self, n: usize) -> bool {
        self.words.get(n / 64).is_some_and(|w| w & 1 << (n % 64) != 0)
    }

    fn set(&mut self, n: usize) {
        let at = n / 64;
        if at >= self.words.len() {
            self.words.resize(at + 1, 0);
        }
        if self.words[at] == 0 {
            self.set.push(at as u32);
        }
        self.words[at] |= 1 << (n % 64);
    }

    fn clear(&mut self) {
        for at in self.set.drain(..) {
            self.words[at as usize] = 0;
        }
    }
}

/// Single dynamic slots a list takes at a time (`State::single`).
const SINGLES_AT_ONCE: u32 = 16;

/// The most entries a table's list has: a selected entry past it (an index
/// from a root constant) is not written.
const LIST_MOST: u32 = 1 << 14;

/// How many of the entries of `table`, a handle that lies in `heap`
/// ([`crate::descriptor::Heap::index`]), lie in the heap: the first so
/// many. Entry k, at `table` + 32·k, is at or past the heap's start as
/// `table` is, so it lies in the heap exactly when it is below the heap's
/// end ([`crate::descriptor::Heap::end`]): when k < ceil((end − table) / 32).
/// Found once for a table, so that no entry's test divides; past these, an
/// entry has no record (`State::list_entry` names the null slot).
fn entries_in(heap: &crate::descriptor::Heap, table: u64) -> u32 {
    u32::try_from(heap.end().saturating_sub(table).div_ceil(32)).unwrap_or(u32::MAX)
}

/// A table's constant view of `size` bytes at `address` inside a piece
/// (`crate::pieces`), not on 256 bytes of its buffer: where no program was
/// declared to write the piece, its bytes are its system copy's, read into
/// the list's scratch memory now, and the view reads them there. A piece's
/// system copy is final while the piece lives (a placed buffer's from its
/// place to its release; a vertex copy is not filled again after a bind).
/// None where a program was declared to write it (the card's bytes are not
/// the system copy's) or with no scratch memory: the copy on the card is
/// kept.
fn piece_constants(list: &HostList, address: u64, size: u32) -> Option<Constants> {
    let Some(from) = crate::pieces::readable_unwritten(address, u64::from(size), crate::pieces::Reader::Constants) else {
        crate::host::CARD_CONSTANTS[10].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let Some((buffer, offset, _, to)) = list.scratch_view(u64::from(size)) else {
        crate::host::CARD_CONSTANTS[11].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    // SAFETY: `size` bytes of the list's scratch memory, which it holds
    // until its reset.
    let into = unsafe { std::slice::from_raw_parts_mut(to, size as usize) };
    if !crate::host::read_title(from as *const u8, into) {
        return None;
    }
    Some(Constants::Copied(buffer.to_owned(), offset))
}

/// Where a draw reads the constants of a table's constant view
/// ([`table_constants`]).
enum Constants {
    /// In the heap view (`HostHeap::heap_view`), at this offset in units of
    /// 16 bytes: the card reads the fed heap's bytes where they are.
    InHeap(u32),
    /// At this byte of a buffer of the host's, on 256 bytes with room for
    /// the view: a raw view is made of them at a slot of the list's own.
    /// `true`: the bytes are on the card (a host copy), which title memory
    /// may not have yet; `false`: filled on the CPU.
    At(ID3D12Resource, u64, bool),
    /// A point-in-list snapshot (`HostList::card_constants_at` or
    /// [`piece_constants`]): a later point of the list may write the memory
    /// and read other bytes, so [`DirectMemo`] never caches it.
    Copied(ID3D12Resource, u64),
}

/// Where a table's constant view of `size` bytes at `address` reads its
/// constants for a draw of `list`: in the heap view of `host`, the title's
/// graphics heap fed in the card's memory; the copy on the card where
/// flights write them; the host copy of memory the GPU owns (inside a
/// piece, off 256 bytes: the list's scratch memory, filled now from the
/// piece's system copy); else the list's scratch memory, filled
/// when it is submitted (none without scratch memory).
fn table_constants(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    memo: &mut Memo,
    address: u64,
    size: u32,
) -> Option<Constants> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    // Fed in the card's memory (`crate::heapfeed`): read where it is, at its
    // offset in the heap view. Its bytes are complete before the list is
    // closed (announced before, and the list's submission goes behind their
    // copies). The ask for its refresh moves no bytes: the submission reads
    // it as the list's read of that memory.
    if crate::heapfeed::holds(address, u64::from(size))
        && let Some(shadow) = memo.find(address, u64::from(size), Asker::Constants)
        && shadow.fed()
    {
        if let Some(units) = host.heap_view(address, size) {
            shadow.refresh(list, address, u64::from(size), Ask::sized(Who::TableCbv, u64::from(size)));
            crate::host::CONSTANTS_IN_PLACE.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::CONSTANTS_OFF_256, u64::from(!address.is_multiple_of(256)));
            return Some(Constants::InHeap(units));
        }
        // No heap view: on 256 bytes with the view's room, bound in the card
        // buffer where it is, as a root view is; else filled from title
        // memory below.
        if shadow.room(address) >= u64::from(size).next_multiple_of(256)
            && let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256))
        {
            shadow.refresh(list, address, u64::from(size), Ask::sized(Who::TableCbv, u64::from(size)));
            return Some(Constants::At(shadow.buffer.clone(), offset, true));
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::CONSTANTS_NOT_VIEWED, 1);
    }
    // Memory whose bytes are in a buffer on the card (what flights' shaders
    // write, or memory the GPU owns): read there. On 256 bytes with the
    // view's room they are read where they are, as the console reads them
    // and as a root view is (`root_view`): the title's barriers order the
    // read behind the write. Elsewhere the bytes are copied on the card
    // into the list's constants buffer, a copy between two transitions
    // behind a wait for every earlier store; or, inside a piece no program
    // writes, read on the CPU from its system copy.
    let on_card = |shadow: &std::sync::Arc<crate::shadow::Shadow>, which: usize| {
        shadow.refresh(list, address, u64::from(size), Ask::sized(Who::TableCbv, u64::from(size)));
        let gpu = shadow.gpu(address);
        let reason = if !gpu.is_multiple_of(256) {
            if address.is_multiple_of(256) {
                crate::host::CARD_CONSTANTS[7].fetch_add(1, Ordering::Relaxed);
            }
            // Inside a piece: its system copy's bytes, read on the CPU with
            // no copy on the card where no program writes the piece
            // ([`piece_constants`]).
            if shadow.pieces_buffer() {
                crate::host::CARD_CONSTANTS[8].fetch_add(1, Ordering::Relaxed);
                if let Some(at) = piece_constants(list, address, size) {
                    crate::host::CARD_CONSTANTS[9].fetch_add(1, Ordering::Relaxed);
                    return Some(at);
                }
            }
            crate::host::CARD_CONSTANTS[which + 1].fetch_add(1, Ordering::Relaxed);
            "not on 256 bytes of the host buffer"
        } else if shadow.room(address) < u64::from(size).next_multiple_of(256) {
            crate::host::CARD_CONSTANTS[which + 2].fetch_add(1, Ordering::Relaxed);
            "no room for the view in the host buffer"
        } else if let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256)) {
            crate::host::CARD_CONSTANTS[which].fetch_add(1, Ordering::Relaxed);
            return Some(Constants::At(shadow.buffer.clone(), offset, true));
        } else {
            "not on 256 bytes of the host buffer's own bytes"
        };
        // The first copies in each 64 KiB of title memory, named: what the
        // title keeps there says what would let the view be bound.
        static NAMED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
        let (start, len) = shadow.span();
        let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
        if named.len() < 32 && !named.contains(&(address >> 16)) {
            named.push(address >> 16);
            tracing::debug!(
                "constant view: copied on the card ({reason}): title {address:#x}, {size} bytes, {:#x} bytes into \
                 the copy of {start:#x}+{len:#x}",
                address - start,
            );
        }
        drop(named);
        list.card_constants_at(shadow, address, u64::from(size)).map(|(buffer, at)| Constants::Copied(buffer, at))
    };
    if crate::host::late()
        && crate::host::flights_write(address as usize, address as usize + size as usize)
        && let Some(shadow) = memo.find(address, u64::from(size), Asker::Constants)
        && !shadow.writes_stay()
        && crate::host::flights_write_only(&shadow, address as usize, address as usize + size as usize)
        && let Some(at) = on_card(&shadow, 0)
    {
        return Some(at);
    }
    if (crate::regions::owned(address as usize, size as usize) || crate::pieces::holds(address, u64::from(size)))
        && let Some(shadow) = memo.find(address, u64::from(size), Asker::Constants)
        && shadow.owned()
        && let Some(at) = on_card(&shadow, 3)
    {
        return Some(at);
    }
    if crate::regions::touches_owned(address as usize, size as usize) {
        crate::regions::refused(crate::regions::Refused::Constants, address as usize, size as usize);
    }
    let (buffer, offset, _, to) = list.scratch_view(u64::from(size))?;
    list.defer_fill(to, address as *const u8, size as usize, crate::host::StepFrom::FillTable);
    #[cfg(feature = "diagnostics")]
    drawstat::add(drawstat::CONSTANTS_FILLED, 1);
    Some(Constants::At(buffer.to_owned(), offset, false))
}

/// RT-CYCLE (`crate::probewords`, `crate::frameword`): the constants the shader of a bind reads
/// for the constant view `(address, size)`, as a copy on the card this bind alone reads: taken
/// where the list stands, from wherever [`table_constants`] reads them (so from the bytes the card
/// has, where title memory is not them). The buffer, the byte in it, and the source's name.
fn own_constants(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    memo: &mut Memo,
    address: u64,
    size: u32,
) -> Option<(ID3D12Resource, u64, &'static str)> {
    let len = u64::from(size);
    match table_constants(list, host, memo, address, size)? {
        at @ (Constants::InHeap(_) | Constants::At(_, _, true)) => {
            let shadow = memo.find(address, len, Asker::Constants)?;
            let (buffer, offset) = list.card_constants_at(&shadow, address, len)?;
            let from = if matches!(at, Constants::InHeap(_)) { "the fed heap" } else { "its host copy on the card" };
            Some((buffer, offset, from))
        }
        // The list's upload memory, filled when the list is submitted.
        Constants::At(buffer, offset, false) => {
            let (buffer, offset) = list.card_constants_of(&buffer, offset, None, len, len)?;
            Some((buffer, offset, "title memory at submission"))
        }
        // A copy already, made for this call alone: the card's (each `card_constants_at` takes room
        // of its own, and a `Copied` answer is kept by no memo), so a change of it is seen by no
        // other bind; or upload memory with a piece's bytes.
        Constants::Copied(buffer, offset) => {
            // SAFETY: a live buffer.
            let card = unsafe { buffer.GetDesc() }.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            if card {
                return Some((buffer, offset, "copied on the card from its host copy"));
            }
            let (buffer, offset) = list.card_constants_of(&buffer, offset, None, len, len)?;
            Some((buffer, offset, "a piece's system copy"))
        }
    }
}

/// The hash of the program of `pipeline` translated as `t` (`LARP_PROBE_WORDS`).
fn program_hash(pipeline: usize, t: &crate::pipeline::Translated) -> Option<String> {
    crate::pipeline::host_pipeline(pipeline as This)
        .and_then(|p| p.stages.iter().find(|s| std::ptr::eq(s.translated(), t)))
        .map(|s| s.shader.hash.to_string())
}

/// Diagnostics: the hash of the program of `pipeline` translated as `t`.
#[cfg(feature = "diagnostics")]
fn program_of(pipeline: usize, t: &crate::pipeline::Translated) -> String {
    crate::pipeline::host_pipeline(pipeline as This)
        .and_then(|p| p.stages.iter().find(|s| std::ptr::eq(s.translated(), t)))
        .map_or_else(|| "?".to_owned(), |s| s.shader.hash.to_string())
}

/// Draws recorded on the host GPU so far, from the lists closed so far
/// ([`ListDrawCounts`]).
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// A host list's draws, dispatches and drops since it was last closed.
/// [`State`] counts each on the list it records into, and the list adds them
/// into the totals ([`drawn`], [`dispatched`], [`take_dropped`]) when it
/// closes. Totals bumped on every draw would be one cache line that every
/// recording thread pulls back and forth; a list's own counts sit on a line
/// of their own that only its recording thread writes.
///
/// A D3D12 list is not free-threaded: one thread records it at a time, and
/// whatever hands it to another thread orders the two. So a bump is a load
/// and a store, not a locked add: no two bumps of one list overlap.
///
/// The readers (the frame line, the profiler's plots, the present line, the
/// capture's "frame drew", the deferred lists' adapt) read the totals once a
/// frame or less often, after the frame's lists are closed for submission:
/// they see the same sums, a list's part arriving at its close.
///
/// From aptenstudio/larp 6dc9f509f (branch perf/draw-counts-per-list,
/// "perf(gpu/draw): count draws per list instead of one shared atomic", by
/// aptenstudio, GPL-3.0; CREDITS.md), with its tests.
#[repr(align(64))]
pub(crate) struct ListDrawCounts {
    drawn: AtomicU64,
    dispatched: AtomicU64,
    dropped: AtomicU64,
}

impl ListDrawCounts {
    pub(crate) const fn new() -> Self {
        Self { drawn: AtomicU64::new(0), dispatched: AtomicU64::new(0), dropped: AtomicU64::new(0) }
    }

    /// Bumps a counter only the list's recording thread writes.
    #[inline]
    fn bump(counter: &AtomicU64) {
        counter.store(counter.load(Ordering::Relaxed) + 1, Ordering::Relaxed);
    }

    /// A draw (or mesh dispatch) run on the host.
    #[inline]
    pub(crate) fn drew(&self) {
        Self::bump(&self.drawn);
    }

    /// A dispatch run on the host.
    #[inline]
    pub(crate) fn dispatched(&self) {
        Self::bump(&self.dispatched);
    }

    /// A draw, mesh dispatch or dispatch recorded but not run on the host.
    #[inline]
    pub(crate) fn dropped(&self) {
        Self::bump(&self.dropped);
    }

    /// The counts since the last take (drawn, dispatched, dropped), zeroed.
    fn take(&self) -> [u64; 3] {
        [&self.drawn, &self.dispatched, &self.dropped].map(|c| c.swap(0, Ordering::Relaxed))
    }

    /// Adds the counts into `totals` (drawn, dispatched, dropped) and zeroes them.
    fn flush_into(&self, totals: [&AtomicU64; 3]) {
        for (total, n) in totals.into_iter().zip(self.take()) {
            if n != 0 {
                total.fetch_add(n, Ordering::Relaxed);
            }
        }
    }

    /// Adds the counts into the totals and zeroes them: at the list's close,
    /// on the thread that closes it, and when the list is dropped.
    pub(crate) fn flush(&self) {
        self.flush_into([&DRAWN, &DISPATCHED, &DROPPED]);
    }
}

impl Drop for ListDrawCounts {
    /// A list dropped with counts not yet flushed (never closed since its
    /// last draws) still has them in the totals.
    fn drop(&mut self) {
        self.flush();
    }
}

#[cfg(test)]
mod list_draw_counts_tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::ListDrawCounts;

    fn totals() -> [AtomicU64; 3] {
        [const { AtomicU64::new(0) }; 3]
    }

    fn read(t: &[AtomicU64; 3]) -> [u64; 3] {
        t.each_ref().map(|c| c.load(Ordering::Relaxed))
    }

    #[test]
    fn list_draws_reach_the_total_at_close() {
        let t = totals();
        let list = ListDrawCounts::new();
        for _ in 0..5 {
            list.drew();
        }
        for _ in 0..3 {
            list.dispatched();
        }
        list.dropped();
        list.dropped();
        // Nothing reaches the totals before the close.
        assert_eq!(read(&t), [0, 0, 0]);
        list.flush_into(t.each_ref());
        assert_eq!(read(&t), [5, 3, 2], "drawn, dispatched, dropped after the first close");
        // A second close with nothing new adds nothing; a reused list adds
        // only what it recorded since.
        list.flush_into(t.each_ref());
        assert_eq!(read(&t), [5, 3, 2], "a close with no new draws adds nothing");
        list.drew();
        list.flush_into(t.each_ref());
        assert_eq!(read(&t), [6, 3, 2], "only the draws since the last close are added");
    }

    /// No draw is lost or counted twice when lists close on many threads:
    /// the readers' sums are what the shared atomic gave. Fails if a flush
    /// dropped or doubled a list's part.
    #[test]
    fn lists_closed_on_many_threads_sum_to_every_draw() {
        const THREADS: u64 = 8;
        const DRAWS: u64 = 10_000;
        let t = totals();
        std::thread::scope(|s| {
            for _ in 0..THREADS {
                s.spawn(|| {
                    let list = ListDrawCounts::new();
                    for i in 0..DRAWS {
                        list.drew();
                        if i % 10 == 0 {
                            list.dropped();
                        }
                    }
                    list.flush_into(t.each_ref());
                });
            }
        });
        assert_eq!(read(&t), [THREADS * DRAWS, 0, THREADS * DRAWS / 10]);
    }

    /// The readers' own functions ([`super::drawn`], [`super::dispatched`],
    /// [`super::dropped_now`]) read the totals a list's close writes, each
    /// its own kind, and a list dropped unclosed still reaches them. (The
    /// totals are the process's: other tests' lists may add to them, never
    /// take from the two that only grow.)
    #[test]
    fn the_readers_see_a_closed_or_dropped_lists_counts() {
        let (drawn, dispatched) = (super::drawn(), super::dispatched());
        let list = ListDrawCounts::new();
        for _ in 0..7 {
            list.drew();
        }
        for _ in 0..4 {
            list.dispatched();
        }
        list.flush();
        assert!(super::drawn() >= drawn + 7, "draws reach `drawn` at the close");
        assert!(super::dispatched() >= dispatched + 4, "dispatches reach `dispatched` at the close");
        assert_eq!(list.take(), [0, 0, 0], "and are counted once");
        // Dropped with counts not flushed.
        let drawn = super::drawn();
        let list = ListDrawCounts::new();
        list.drew();
        list.drew();
        drop(list);
        assert!(super::drawn() >= drawn + 2);
        // Drops go to their own total (the frame line takes it, so only its kind is checked).
        let own = totals();
        let list = ListDrawCounts::new();
        list.dropped();
        list.flush_into(own.each_ref());
        assert_eq!(read(&own), [0, 0, 1]);
    }

    /// Shared total bumped by every thread per draw against a per-list count
    /// flushed once at close. Run:
    /// `cargo test --release -p larp-gpu list_draw_counts_throughput -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark: run with --release --ignored --nocapture"]
    fn list_draw_counts_throughput() {
        use std::hint::black_box;
        use std::time::Instant;
        const THREADS: usize = 8;
        const DRAWS: u64 = 20_000_000;
        let shared = AtomicU64::new(0);
        let start = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..THREADS {
                s.spawn(|| {
                    for _ in 0..DRAWS {
                        black_box(&shared).fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        let shared_ms = start.elapsed().as_secs_f64() * 1e3;
        assert_eq!(shared.load(Ordering::Relaxed), THREADS as u64 * DRAWS);

        let t = totals();
        let start = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..THREADS {
                s.spawn(|| {
                    let list = ListDrawCounts::new();
                    for _ in 0..DRAWS {
                        black_box(&list).drew();
                    }
                    list.flush_into(t.each_ref());
                });
            }
        });
        let list_ms = start.elapsed().as_secs_f64() * 1e3;
        assert_eq!(read(&t)[0], THREADS as u64 * DRAWS);
        let per = |ms: f64| ms * 1e6 / (THREADS as f64 * DRAWS as f64);
        println!(
            "{THREADS} threads x {DRAWS} draws: shared atomic {shared_ms:.1} ms ({:.2} ns/draw), \
             per-list counts {list_ms:.1} ms ({:.2} ns/draw), {:.1}x",
            per(shared_ms),
            per(list_ms),
            shared_ms / list_ms
        );
    }
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call, from the lists closed since.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}

/// Draws and dispatches dropped since the last [`take_dropped`].
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>, bool);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Draws that recorded their vertex buffers or index buffer on the host
/// list, and draws that found both as recorded ([`State::input_buffers`]).
#[cfg(feature = "diagnostics")]
static INPUT_SETS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The diagnostics report's line of [`INPUT_SETS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn input_report(frames: f64) {
    let n = |k: usize| INPUT_SETS[k].swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::debug!(
        "vertex and index buffers per frame: draws that recorded them on their host list {:.0}, draws that found them as \
         recorded {:.0}",
        n(0),
        n(1)
    );
}
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Buffer views the pass looked at, and the host copies it refreshed.
pub(crate) static HEAP_PASS_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Of the views looked at, by what named them: the slot was written; a
/// release ended its view; the host copies of its memory changed; a pass
/// over every slot (a heap's first, or after more releases or changes than
/// their logs keep); in a diagnostics build, the sweep's share
/// (`SWEEP_PASSES`).
pub(crate) static HEAP_PASS_WHY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// What the sweep's looks found that none of the events had named
/// ([`Picks::unheard`]): a view that had ended; a view whose memory has no
/// copy any more; a copy where there was none; another copy; another range
/// of the same copy. While these stay 0 the events name every slot whose
/// answer changes, and the sweep finds nothing.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SWEEP_FOUND: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Passes in which the sweep comes round to every buffer view of the heap
/// once.
#[cfg(feature = "diagnostics")]
const SWEEP_PASSES: usize = 16;

/// What the pass over the buffer views shaders pick by index
/// ([`State::heap_buffers`]) keeps of a title slot from pass to pass.
struct Picked<T = crate::shadow::Shadow> {
    /// The host copy the slot's view reads and the range `[from, to)` it
    /// reads there; none while its memory has no copy.
    copy: Option<(std::sync::Arc<T>, u64, u64)>,
    /// The title memory whose host copies decide `copy`
    /// (`descriptor::host::buffer_copy_watched`).
    watch: (u64, u64),
    /// The view table's entry the slot's record names, if it names one.
    entry: Option<u32>,
}

impl<T> Picked<T> {
    fn same(&self, other: &Self) -> bool {
        self.entry == other.entry
            && self.watch == other.watch
            && match (&self.copy, &other.copy) {
                (None, None) => true,
                (Some(a), Some(b)) => std::sync::Arc::ptr_eq(&a.0, &b.0) && a.1 == b.1 && a.2 == b.2,
                _ => false,
            }
    }
}

/// The pass's slots of one host heap, with what names the ones to look at
/// again: a release by the entry of the view it ends, a change of host
/// copies by the memory it is told for.
struct Picks<T = crate::shadow::Shadow> {
    passes: u64,
    /// The counts of copy changes (`descriptor::stage::seq`) and of ended
    /// views (`descriptor::ended_count`) the last pass began at.
    seq: u64,
    ended: u64,
    /// Where the sweep's next share begins.
    #[cfg(feature = "diagnostics")]
    cursor: u32,
    slots: crate::host::FastMap<u32, Picked<T>>,
    /// (entry, slot) of the slots whose record names a table entry.
    by_entry: std::collections::BTreeSet<(u32, u32)>,
    /// The slots of each watched range.
    by_watch: crate::host::FastMap<(u64, u64), std::collections::BTreeSet<u32>>,
    /// Per host copy that slots' views read (by the copy's address): what
    /// they read of it ([`Span`]). Kept as slots are taken and put: a pass
    /// refreshes each copy over the span its views cover, and working the
    /// spans out from every slot at every pass was most of the pass (some
    /// 80,000 slots for 6,400 copies, each hashed into a map made anew).
    spans: crate::host::FastMap<usize, Span<T>>,
    /// The slots whose view reads a copy.
    views: u32,
    /// Cached snapshot of `(shadow, min_from, max_to)` for every entry in
    /// `spans`. Adding/removing a copy or moving an outer endpoint clears
    /// the cache immediately. A pass already using the old slice owns its own reference.
    published: Option<std::sync::Arc<[(std::sync::Arc<T>, u64, u64)]>>,
}

impl<T> Default for Picks<T> {
    fn default() -> Self {
        Self {
            passes: 0,
            seq: 0,
            ended: 0,
            #[cfg(feature = "diagnostics")]
            cursor: 0,
            slots: Default::default(),
            by_entry: Default::default(),
            by_watch: Default::default(),
            spans: Default::default(),
            views: 0,
            published: None,
        }
    }
}

/// The views of [`Picks`]' slots that read one host copy: where they begin
/// and end in title memory, each with the number of views there. The span
/// they cover is from the lowest beginning to the highest end.
struct Span<T = crate::shadow::Shadow> {
    shadow: std::sync::Arc<T>,
    from: std::collections::BTreeMap<u64, u32>,
    to: std::collections::BTreeMap<u64, u32>,
    min_from: u64,
    max_to: u64,
}

/// Returns true when a heap-pass slot was NOT written since the last pass,
/// its previously watched range `[watch.0, watch.1)` now overlaps a GPU-owned
/// (`taken`) buffer (e.g. a newly sized UAV buffer after a renderer reset,
/// #3064), and no registered buffer covers that range. Skipping `host.mirror`
/// and `buffer_copy_watched` for such untouched pre-reset slots avoids
/// creating/refreshing stale 4 MiB loose windows over GPU-owned memory; if the
/// title writes the slot again (`was_written == true`), it mirrors normally.
fn should_skip_stale_taken_slot(
    was_written: bool,
    watch: (u64, u64),
    touches_taken: impl FnOnce() -> bool,
    has_registered: impl FnOnce() -> bool,
) -> bool {
    if was_written || watch.1 <= watch.0 {
        return false;
    }
    touches_taken() && !has_registered()
}

#[cfg(test)]
mod stale_taken_slot_tests {
    use super::{Picked, Picks, should_skip_stale_taken_slot};
    use std::sync::Arc;

    #[test]
    fn skips_untouched_slot_overlapping_taken_without_registered_buffer() {
        assert!(should_skip_stale_taken_slot(false, (0x1000, 0x2000), || true, || false));
    }

    #[test]
    fn preserves_actively_written_slot_without_checking_taken() {
        let mut checked_taken = false;
        let mut checked_reg = false;
        let skip = should_skip_stale_taken_slot(
            true,
            (0x1000, 0x2000),
            || {
                checked_taken = true;
                true
            },
            || {
                checked_reg = true;
                false
            },
        );
        assert!(!skip);
        assert!(!checked_taken);
        assert!(!checked_reg);
    }

    #[test]
    fn preserves_slot_when_registered_buffer_covers_range() {
        assert!(!should_skip_stale_taken_slot(false, (0x1000, 0x2000), || true, || true));
    }

    #[test]
    fn preserves_slot_when_range_does_not_touch_taken_without_locking_buffers() {
        let mut checked_reg = false;
        let skip = should_skip_stale_taken_slot(
            false,
            (0x1000, 0x2000),
            || false,
            || {
                checked_reg = true;
                false
            },
        );
        assert!(!skip);
        assert!(!checked_reg);
    }

    #[test]
    fn skipped_slot_keeps_its_watch_without_retaining_a_copy_and_rechecks_on_rewrite_or_registration() {
        let mut picks = Picks::<u32>::default();
        let watch = (0x3000, 0x4000);
        picks.update(7, Some(Picked { copy: Some((Arc::new(1), watch.0, watch.1)), watch, entry: None }));
        assert_eq!(picks.published_spans().len(), 1);
        for _ in 0..2 {
            assert!(picks.defer_taken(7, false, |from, to| (from, to) == watch, |_, _| false, || unreachable!()));
            assert!(picks.published_spans().is_empty());
            assert_eq!(picks.views, 0);
            assert_eq!(picks.slots[&7].watch, watch);
        }
        assert!(!picks.defer_taken(7, true, |_, _| unreachable!(), |_, _| unreachable!(), || unreachable!()));
        assert!(!picks.defer_taken(7, false, |_, _| true, |_, _| true, || unreachable!()));
    }

    #[test]
    fn table_backed_placed_slot_defers_only_while_the_record_still_names_a_live_placed_buffer() {
        let watch = (0x3000, 0x4000);
        let mut picks = Picks::<u32>::default();
        picks.update(7, Some(Picked { copy: None, watch, entry: Some(4) }));
        assert!(picks.by_entry.contains(&(4, 7)));
        assert!(picks.defer_taken(7, false, |_, _| true, |_, _| false, || true));
        assert!(!picks.defer_taken(7, false, |_, _| true, |_, _| false, || false));
        picks.update(7, None);
        assert!(picks.by_entry.is_empty());
        assert!(picks.by_watch.is_empty());
    }

    // The address map, heap cache and incremental change log are process-wide.
    fn isolated(name: &str) -> bool {
        const CHILD: &str = "LARP_TEST_HEAP_WATCH_CHILD";
        if std::env::var(CHILD).as_deref() == Ok(name) {
            return true;
        }
        let out = std::process::Command::new(std::env::current_exe().expect("this test binary"))
            .args(["--exact", &format!("draw::stale_taken_slot_tests::{name}"), "--include-ignored", "--nocapture"])
            .env(CHILD, name)
            .output()
            .expect("the test binary started again");
        let report = String::from_utf8_lossy(&out.stdout);
        eprint!("{}", String::from_utf8_lossy(&out.stderr));
        assert!(
            out.status.success() && report.contains("test result: ok. 1 passed;"),
            "{report}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        false
    }

    /// A table read first and stored through next, each way a list can be built again: with the
    /// switch on the storing bind names the mirrored copy, with it off it keeps the slot of the
    /// uploaded one (the fault). After upstream #370's test.
    #[test]
    #[ignore = "requires a D3D12 device and a private buffer registry"]
    fn a_storing_bind_leaves_the_uploaded_copy_first() {
        use super::{Built, Counts, Described, Reads, ResourceType, STORES, State};
        if !isolated("a_storing_bind_leaves_the_uploaded_copy_first") {
            return;
        }
        let device = crate::host::host().expect("a D3D12 device");
        let heap = crate::descriptor::registered_test_view_heap();
        let host = heap.host().expect("view heap");
        let key = std::ptr::from_ref(&*heap) as usize;
        let list = device.new_list().expect("open list");
        let mut state = State::default();
        let live = state.live.begin();
        state.seen.begin(&list, live);
        // One transient run of writable views, entry zero, over a structured buffer.
        let mut layout = [0u8; 28];
        layout[8] = 1;
        layout[13] = 1;
        let described = Described::Transient(layout.as_ptr() as u64);
        let reads = Reads { named: &[Some(ResourceType::Uav)], bits: &[1], picks: &[] };
        let data = Box::new([[0u32; 512]; 8]);
        for (i, bytes) in data.iter().enumerate() {
            let (on, staged, prior) = (i & 1 != 0, i & 2 != 0, i & 4 != 0);
            larp_core::switch::set_override("LARP_STORE_LEAVE_FIRST", Some(if on { "1" } else { "0" }));
            let at = bytes.as_ptr() as usize;
            let _guard = crate::bufobj::TestUploaded::register(at, 2048);
            let object = crate::bufobj::at(at).unwrap();
            crate::shadow::register_object(object.clone());
            let slot = i as u32;
            let handle = heap.handle(slot).unwrap();
            let resource = [1, 0, 0, 0, 2048, 0, 1, 65537, 0, 1, 0, 1, 0, 0];
            let mut desc = [0, 1, 0, 0, 512, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            (desc[10], desc[11]) = (at as u32, (at as u64 >> 32) as u32);
            crate::descriptor::create_placed_uav(std::ptr::null(), &resource, &desc, handle);
            assert!(crate::shadow::find(at as u64, 2048).unwrap().uploaded());
            let mut built = Built::default();
            let mut bind = |built: &mut Built, stores: bool| {
                STORES.set(stores);
                state.stand(&list, host, &heap, key, staged, (handle, slot, described), Counts::default(), reads, built).unwrap();
                STORES.set(true);
                built.words[0]
            };
            let read = bind(&mut built, false);
            assert_eq!(bind(&mut built, false), read);
            assert!(crate::bufobj::in_one(at, 2048), "a read leaves the copy ({i})");
            if prior {
                (built.prior, built.made) = (true, false);
            }
            let store = bind(&mut built, true);
            assert!(!crate::bufobj::in_one(at, 2048), "a store leaves the class ({i})");
            assert!(!crate::shadow::find(at as u64, 2048).unwrap().uploaded());
            assert_eq!(built.stores, on, "case {i}");
            if on {
                assert_ne!(store, read, "the uploaded copy's slot was used again ({i})");
            } else if !prior {
                assert_eq!(store, read, "without the switch the fault shows ({i})");
            }
            let again = bind(&mut built, true);
            assert!(!on || again == store, "a list built for stores stands ({i})");
            crate::shadow::let_go_object(&object);
        }
        larp_core::switch::set_override("LARP_STORE_LEAVE_FIRST", None);
    }

    #[test]
    #[ignore = "requires a D3D12 device and a private buffer registry"]
    fn reused_watch_refreshes_the_new_mapping_on_later_frames() {
        if !isolated("reused_watch_refreshes_the_new_mapping_on_later_frames") {
            return;
        }
        if crate::host::host().is_none() {
            eprintln!("skipped: no compatible D3D12 device");
            return;
        }
        const PAGE: usize = 1 << 16;
        let mut source = vec![0x31u8; 2 * PAGE];
        let start = source.as_mut_ptr() as usize;
        let watch = (start as u64, (start + source.len()) as u64);
        let mut picks = Picks::<crate::shadow::Shadow>::default();
        let lookup = || crate::shadow::find(watch.0, watch.1 - watch.0).expect("registered mirror");
        let publish = |copy| Some(Picked { copy: Some((copy, watch.0, watch.1)), watch, entry: None });
        let check = |copy: &crate::shadow::Shadow, expected: &[u8]| {
            assert_eq!(copy.span(), (watch.0, expected.len() as u64));
            assert!(!copy.carded());
            let mut mapped = std::ptr::null_mut();
            // SAFETY: the isolated test owns this CPU-visible buffer. No GPU
            // work is queued, and the checked span covers the complete read.
            unsafe {
                copy.buffer.Map(0, None, Some(&mut mapped)).unwrap();
                let actual = std::slice::from_raw_parts(mapped.cast::<u8>(), expected.len());
                let mismatch = actual.iter().zip(expected).position(|(a, b)| a != b);
                copy.buffer.Unmap(0, None);
                assert_eq!(mismatch, None, "first differing byte");
            }
        };
        crate::shadow::register(1, watch.0, source.len() as u64);
        let old = lookup();
        assert_eq!(old.update(start, source.len()), source.len());
        check(&old, &source);
        picks.update(7, publish(old.clone()));
        crate::shadow::unregister(1, watch.0);
        assert!(crate::regions::take(start, source.len()));
        let taken = |from, to| crate::regions::touches_taken(from as usize, (to - from) as usize);
        let registered = |from, to| crate::shadow::keep_mirror(from, to - from);
        assert!(picks.defer_taken(7, false, taken, registered, || unreachable!()));
        assert!(picks.published_spans().is_empty());
        let seq = crate::descriptor::stage::seq();
        crate::wcheap::released(start, 0);
        let mut slots = Vec::new();
        picks.name_changed(&mut slots, crate::descriptor::stage::changes_in(seq, crate::descriptor::stage::seq()).unwrap());
        assert_eq!(slots, [7]);
        crate::shadow::register(2, watch.0, source.len() as u64);
        assert!(!picks.defer_taken(slots[0], false, taken, registered, || unreachable!()));
        picks.update(slots[0], publish(lookup()));
        source.fill(0x52);
        for (frame, page, byte) in [(1, 0, 0x64), (2, 1, 0x89), (3, 0, 0xab)] {
            source[page * PAGE..(page + 1) * PAGE].fill(byte);
            let spans = picks.published_spans();
            assert_eq!(spans.len(), 1);
            let (copy, from, to) = &spans[0];
            assert!(!Arc::ptr_eq(copy, &old));
            assert_eq!((*from, *to), watch);
            assert!(!copy.unwatched() || copy.whole_due(frame));
            assert_eq!(copy.update(*from as usize, (to - from) as usize), source.len());
            check(copy, &source);
        }
        check(&old, &vec![0x31; source.len()]);
        crate::shadow::unregister(2, watch.0);
    }

    #[test]
    fn a_watch_crossing_the_pieces_base_must_not_defer() {
        if !isolated("a_watch_crossing_the_pieces_base_must_not_defer") {
            return;
        }
        let base = 0x7000_0000u64;
        let size = crate::pieces::LARGE;
        assert!(!crate::shadow::keep_mirror(base - 1, 2));
        crate::pieces::open(base as usize, size as usize);
        assert!(!crate::shadow::keep_mirror(base - 1, 1));
        assert!(crate::shadow::keep_mirror(base - 1, 2));
        assert!(!crate::pieces::meets_reservation(base + 1, base + 1));
        assert!(!crate::pieces::meets_reservation(base + 2, base + 1));
        assert!(crate::regions::take(base as usize - 16, 16));
        let mut picks = Picks::<u32>::default();
        for (slot, end) in [(7, base), (8, base + 1)] {
            let watch = (base - 16, end);
            picks.update(slot, Some(Picked { copy: Some((Arc::new(slot), watch.0, watch.1)), watch, entry: None }));
            let deferred = picks.defer_taken(
                slot,
                false,
                |from, to| crate::regions::touches_taken(from as usize, (to - from) as usize),
                |from, to| crate::shadow::keep_mirror(from, to - from),
                || unreachable!(),
            );
            assert_eq!(deferred, slot == 7, "watch ending at {end:#x}");
        }
        assert_eq!(*picks.published_spans()[0].0, 8);
        assert!(crate::shadow::keep_mirror(base + size - 1, 2));
        assert!(!crate::shadow::keep_mirror(base + size, 1));
        assert!(!crate::shadow::keep_mirror(u64::MAX, 2));
        assert!(crate::shadow::find(base - 1, 2).is_none());
        assert_eq!(crate::regions::untake(base as usize - 16), Some(base as usize));
    }

    #[test]
    fn a_reused_heap_and_buffer_do_not_inherit_the_released_watch() {
        if !isolated("a_reused_heap_and_buffer_do_not_inherit_the_released_watch") {
            return;
        }
        let heap = 0x5071;
        let start = 0x5771_0000_3000usize;
        let watch = (start as u64, start as u64 + 64);
        let taken = |from: u64, to: u64| crate::regions::touches_taken(from as usize, (to - from) as usize);
        let registered = |from, to| crate::shadow::keep_mirror(from, to - from);
        assert!(crate::regions::take(start, 64));
        {
            let mut guard = super::HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
            let picks = guard.get_or_insert_with(Default::default).entry(heap).or_default();
            picks.update(7, Some(Picked { copy: None, watch, entry: None }));
            assert!(picks.defer_taken(7, false, taken, registered, || unreachable!()));
        }
        super::forget_heap_at(heap);
        crate::wcheap::released(start, 0);
        assert!(crate::regions::take(start, 32));
        {
            let mut guard = super::HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
            let picks = guard.as_mut().expect("the cache was created").entry(heap).or_default();
            assert!(!picks.defer_taken(7, false, taken, registered, || unreachable!()));
            picks.update(7, Some(Picked { copy: None, watch, entry: None }));
            assert!(!picks.defer_taken(7, true, taken, registered, || unreachable!()));
            assert!(picks.defer_taken(7, false, taken, registered, || unreachable!()));
        }
        crate::wcheap::released(start, 0);
        super::forget_heap_at(heap);
    }

    #[test]
    fn released_taken_range_names_the_deferred_slot_on_the_next_incremental_pass() {
        if !isolated("released_taken_range_names_the_deferred_slot_on_the_next_incremental_pass") {
            return;
        }
        // The shadow table row can already be gone when the title releases the ownership range.
        let start = 0x5771_0000_2000usize;
        let watch = (start as u64 - 16, start as u64 + 32);
        let mut picks = Picks::<u32>::default();
        picks.update(7, Some(Picked { copy: Some((Arc::new(1), watch.0, watch.1)), watch, entry: None }));
        picks.update(8, Some(Picked { copy: None, watch: (watch.1, watch.1 + 32), entry: None }));
        assert!(crate::regions::take(start, 16));
        let taken = |from, to| crate::regions::touches_taken(from as usize, (to - from) as usize);
        assert!(picks.defer_taken(
            7,
            false,
            taken,
            |from, to| crate::shadow::keep_mirror(from, to - from),
            || unreachable!(),
        ));
        assert!(picks.published_spans().is_empty());
        let seq = crate::descriptor::stage::seq();
        crate::wcheap::released(start, 0);
        let changes = crate::descriptor::stage::changes_in(seq, crate::descriptor::stage::seq()).unwrap();
        let mut slots = Vec::new();
        picks.name_changed(&mut slots, changes);
        assert_eq!(slots, [7]);
        for slot in slots {
            if !picks.defer_taken(slot, false, taken, |_, _| unreachable!(), || unreachable!()) {
                picks.update(slot, Some(Picked { copy: Some((Arc::new(2), watch.0, watch.1)), watch, entry: None }));
            }
        }
        let spans = picks.published_spans();
        assert_eq!(spans.len(), 1);
        assert_eq!((*spans[0].0, spans[0].1, spans[0].2), (2, watch.0, watch.1));
    }
}

/// Monotonic per-frame gate for [`State::heap_buffers`]: `0` means no pass has
/// been claimed yet and `frame + 1` stamps `frame`, so out-of-order recorder
/// arrivals (`11, 10, 11`) cannot regress the gate and re-admit a frame.
/// `saturating_add(1)` gives both `u64::MAX - 1` and `u64::MAX` the stamp
/// `u64::MAX`, which is admitted once.
///
/// The winning recorder claims `frame` atomically before acquiring
/// `WHOLE_PASS`, so same-frame sibling recording threads return immediately
/// instead of stalling on `WHOLE_PASS` while the pass sweeps descriptors and
/// queues refreshes on the winning list. `WHOLE_PASS` still serializes
/// overlapping passes from different frames, and `completed` lets a delayed
/// earlier frame skip if a newer frame already finished while it waited.
struct HeapPass<'a> {
    completed: &'a AtomicU64,
    stamp: u64,
    /// Made by [`Self::begin`] (`LARP_HEAP_PASS_CLAIM`), not [`Self::begin_unclaimed`].
    claimed: bool,
    _lock: std::sync::MutexGuard<'a, ()>,
}

static HEAP_DONE: AtomicU64 = AtomicU64::new(0);
static HEAP_LOCK: Mutex<()> = Mutex::new(());
static HEAP_READY: std::sync::Condvar = std::sync::Condvar::new();

pub(crate) fn settle_heap(stamp: u64) {
    if stamp == 0 || HEAP_DONE.load(Ordering::Acquire) >= stamp { return; }
    let guard = HEAP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    drop(HEAP_READY.wait_while(guard, |_| HEAP_DONE.load(Ordering::Acquire) < stamp)
        .unwrap_or_else(|e| e.into_inner()));
}

impl<'a> HeapPass<'a> {
    fn begin(
        claimed: &AtomicU64,
        completed: &'a AtomicU64,
        lock: &'a Mutex<()>,
        frame: u64,
    ) -> Option<Self> {
        let stamp = frame.saturating_add(1);
        if claimed.load(Ordering::Acquire) >= stamp {
            return None;
        }
        if claimed.fetch_max(stamp, Ordering::AcqRel) >= stamp {
            return None;
        }
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        // A strictly newer frame may have claimed and finished while we waited
        // for `lock`; skip the obsolete earlier frame rather than running it
        // after a newer pass.
        (completed.load(Ordering::Relaxed) < stamp).then_some(Self {
            completed,
            stamp,
            claimed: true,
            _lock: guard,
        })
    }

    /// The gate as it was before #5664 (`LARP_HEAP_PASS_CLAIM` off): same-frame recorders wait on
    /// `lock` while the pass runs, and skip once it has finished.
    fn begin_unclaimed(completed: &'a AtomicU64, lock: &'a Mutex<()>, frame: u64) -> Option<Self> {
        let stamp = frame.saturating_add(1);
        if completed.load(Ordering::Acquire) >= stamp {
            return None;
        }
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder for this frame or a newer one may have finished while we waited.
        (completed.load(Ordering::Relaxed) < stamp).then_some(Self { completed, stamp, claimed: false, _lock: guard })
    }

    fn finish(self) {
        if self.claimed {
            self.completed.fetch_max(self.stamp, Ordering::Release);
        } else {
            self.completed.store(self.stamp, Ordering::Release);
        }
    }
}

/// RT-WAVE-1: the heap-pass gate per report window: [passes run, recorders let through after
/// their frame's pass finished, let through BEFORE it finished (they record against the views as
/// the last pass left them: the claimed gate's shortcut), recorders that waited at the gate,
/// microseconds waited]. Always on; the observer of `LARP_HEAP_PASS_CLAIM` either way.
static HEAP_GATE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A recorder at the gate: `ran` the pass, or was let through with its frame's pass `finished`
/// or not; `waited` at the gate.
fn heap_gate_count(ran: bool, finished: bool, waited: std::time::Duration) {
    let i = if ran { 0 } else if finished { 1 } else { 2 };
    HEAP_GATE[i].fetch_add(1, Ordering::Relaxed);
    let us = waited.as_micros() as u64;
    // A gate that did not block takes well under 50 us (two atomics, an uncontended lock).
    if us >= 50 {
        HEAP_GATE[3].fetch_add(1, Ordering::Relaxed);
        HEAP_GATE[4].fetch_add(us, Ordering::Relaxed);
        crate::pacecount::gate(waited);
    }
}

fn heap_gate_line(v: &[u64; 5], claim: bool, frames: f64) -> Option<String> {
    (v[0] + v[1] + v[2] > 0).then(|| {
        let f = frames.max(1.0);
        format!(
            "heap pass gate (RT-WAVE-1, LARP_HEAP_PASS_CLAIM={}): per frame {:.2} passes, recorders let through after their frame's pass {:.2}, let through before it finished {:.2}, waited at the gate {:.2} ({:.3} ms a frame); window {} passes, {} after, {} before",
            u8::from(claim),
            v[0] as f64 / f,
            v[1] as f64 / f,
            v[2] as f64 / f,
            v[3] as f64 / f,
            v[4] as f64 / 1000.0 / f,
            v[0],
            v[1],
            v[2]
        )
    })
}

/// The line of [`HEAP_GATE`] (INFO, ALWAYS ON: called from the report window in `host.rs` beside
/// `sched::report`). Returns the line it logged.
pub(crate) fn heap_gate_report(frames: f64) -> Option<String> {
    let v: [u64; 5] = std::array::from_fn(|i| HEAP_GATE[i].swap(0, Ordering::Relaxed));
    let line = heap_gate_line(&v, larp_core::switch::on("LARP_HEAP_PASS_CLAIM"), frames)?;
    tracing::info!("{line}");
    Some(line)
}

/// Per host view heap: what each slot's buffer view reads, kept from pass to
/// pass ([`Picks`]). A heap's entry is dropped with the heap
/// ([`forget_heap`]). Without that, entries for destroyed heaps outlive them
/// for the run, and a recycled `HostHeap` address would reuse stale passes,
/// slots, spans and copies — the stale state is the worse half of the bug.
static HEAP_PICKS: std::sync::Mutex<Option<std::collections::HashMap<usize, Picks>>> =
    std::sync::Mutex::new(None);

/// Drops the per-heap buffer-view cache when a title descriptor heap's
/// `HostHeap` is destroyed (`crate::descriptor::Heap::drop`).
pub(crate) fn forget_heap(host: &crate::descriptor::host::HostHeap) {
    forget_heap_at(std::ptr::from_ref(host) as usize);
}

/// [`forget_heap`] by the address `heap_buffers` keys `Picks` by.
fn forget_heap_at(host_ptr: usize) {
    // Take the entry out under the lock and drop it after: a large view
    // heap's `Picks` holds tens of thousands of entries and `Arc<Shadow>`s,
    // and every recording thread passes through this mutex.
    let gone = HEAP_PICKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|kept| kept.remove(&host_ptr));
    drop(gone);
}

impl<T> Picks<T> {
    /// An untouched placed view over GPU-owned memory keeps its watch for the next
    /// change or release, but no copy for the heap pass to refresh.
    fn defer_taken(
        &mut self,
        slot: u32,
        written: bool,
        touches_taken: impl FnOnce(u64, u64) -> bool,
        has_registered: impl FnOnce(u64, u64) -> bool,
        live_table_placed: impl FnOnce() -> bool,
    ) -> bool {
        let Some(pick) = self.slots.get(&slot) else { return false };
        let (from, to) = pick.watch;
        if !should_skip_stale_taken_slot(written, pick.watch, || touches_taken(from, to), || has_registered(from, to)) {
            return false;
        }
        // Large placed addresses can require a table entry. An ended entry or a
        // resource-backed view must still go through the ordinary mirror path.
        if pick.entry.is_some() && !live_table_placed() {
            return false;
        }
        if pick.copy.is_some() {
            self.update(slot, Some(Picked { copy: None, watch: pick.watch, entry: pick.entry }));
        }
        true
    }

    fn name_changed(&self, slots: &mut Vec<u32>, changes: Vec<(u64, u64)>) {
        if changes.is_empty() {
            return;
        }
        let changes = joined(changes);
        for (watch, at) in &self.by_watch {
            if meets(&changes, *watch) {
                slots.extend(at.iter().copied());
            }
        }
    }

    fn take(&mut self, slot: u32) -> Option<Picked<T>> {
        let was = self.slots.remove(&slot)?;
        if let Some(entry) = was.entry {
            self.by_entry.remove(&(entry, slot));
        }
        if let Some((shadow, from, to)) = &was.copy {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if let Some(span) = self.spans.get_mut(&key) {
                let mut from_removed = false;
                if let Some(n) = span.from.get_mut(from) {
                    *n -= 1;
                    if *n == 0 {
                        span.from.remove(from);
                        from_removed = true;
                    }
                }
                let mut to_removed = false;
                if let Some(n) = span.to.get_mut(to) {
                    *n -= 1;
                    if *n == 0 {
                        span.to.remove(to);
                        to_removed = true;
                    }
                }
                if span.from.is_empty() {
                    self.spans.remove(&key);
                    self.published = None;
                } else {
                    if from_removed && *from == span.min_from {
                        span.min_from = *span.from.keys().next().unwrap();
                        self.published = None;
                    }
                    if to_removed && *to == span.max_to {
                        span.max_to = *span.to.keys().next_back().unwrap();
                        self.published = None;
                    }
                }
                self.views -= 1;
            }
        }
        if let Some(at) = self.by_watch.get_mut(&was.watch) {
            at.remove(&slot);
            if at.is_empty() {
                self.by_watch.remove(&was.watch);
            }
        }
        Some(was)
    }

    fn put(&mut self, slot: u32, picked: Picked<T>) {
        if let Some(entry) = picked.entry {
            self.by_entry.insert((entry, slot));
        }
        if let Some((shadow, from, to)) = &picked.copy {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if let Some(span) = self.spans.get_mut(&key) {
                *span.from.entry(*from).or_default() += 1;
                *span.to.entry(*to).or_default() += 1;
                if *from < span.min_from {
                    span.min_from = *from;
                    self.published = None;
                }
                if *to > span.max_to {
                    span.max_to = *to;
                    self.published = None;
                }
            } else {
                let mut from_map = std::collections::BTreeMap::new();
                from_map.insert(*from, 1);
                let mut to_map = std::collections::BTreeMap::new();
                to_map.insert(*to, 1);
                self.spans.insert(
                    key,
                    Span { shadow: shadow.clone(), from: from_map, to: to_map, min_from: *from, max_to: *to },
                );
                self.published = None;
            }
            self.views += 1;
        }
        self.by_watch.entry(picked.watch).or_default().insert(slot);
        self.slots.insert(slot, picked);
    }

    /// Updates `slot` to `now`, skipping all index/span mutations when nothing
    /// changed.
    fn update(&mut self, slot: u32, now: Option<Picked<T>>) {
        match (self.slots.get(&slot), now.as_ref()) {
            (None, None) => return,
            (Some(was), Some(next)) if was.same(next) => return,
            _ => {}
        }
        self.take(slot);
        if let Some(now) = now {
            self.put(slot, now);
        }
    }

    /// Returns the cached snapshot of `(shadow, min_from, max_to)` for every
    /// copy in `spans`, rebuilding only when a span was added, removed, or
    /// changed its outer endpoints.
    fn published_spans(&mut self) -> std::sync::Arc<[(std::sync::Arc<T>, u64, u64)]> {
        let snapshot = self.published.get_or_insert_with(|| {
            let built: Vec<_> =
                self.spans.values().map(|span| (span.shadow.clone(), span.min_from, span.max_to)).collect();
            std::sync::Arc::from(built)
        });
        snapshot.clone()
    }

    /// What a look at a slot no event named found changed, as an index of
    /// [`HEAP_SWEEP_FOUND`]: `before` and `now` what was kept of the slot
    /// and what is, `alive` whether its record names a view now.
    #[cfg(feature = "diagnostics")]
    fn unheard(before: Option<&Picked<T>>, alive: bool, now: Option<&Picked<T>>) -> Option<usize> {
        let had = before.and_then(|p| p.copy.as_ref());
        let has = now.and_then(|p| p.copy.as_ref());
        match (had, has) {
            (_, None) if before.is_some() && !alive => Some(0),
            (Some(_), None) => Some(1),
            (None, Some(_)) => Some(2),
            (Some(a), Some(b)) if !std::sync::Arc::ptr_eq(&a.0, &b.0) => Some(3),
            (Some(a), Some(b)) if (a.1, a.2) != (b.1, b.2) => Some(4),
            _ => None,
        }
    }
}

/// `ranges` in order, those that meet joined.
fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut write = 0;
    for read in 0..ranges.len() {
        let (start, end) = ranges[read];
        if write > 0 && start <= ranges[write - 1].1 {
            ranges[write - 1].1 = ranges[write - 1].1.max(end);
        } else {
            ranges[write] = (start, end);
            write += 1;
        }
    }
    ranges.truncate(write);
    ranges
}

#[cfg(test)]
mod joined_in_place_tests {
    use super::joined;

    #[test]
    fn joins_overlapping_adjacent_and_nested_ranges_in_place() {
        let mut ranges = Vec::with_capacity(16);
        ranges.extend([
            (20, 30),
            (10, 20),
            (12, 15),
            (35, 40),
            (35, 38),
            (50, 60),
        ]);
        let capacity = ranges.capacity();

        let joined = joined(ranges);

        assert_eq!(joined, [(10, 30), (35, 40), (50, 60)]);
        assert_eq!(joined.capacity(), capacity);
    }

    #[test]
    fn joins_empty_ranges_without_allocating() {
        let ranges = Vec::new();
        let joined = joined(ranges);
        assert!(joined.is_empty());
    }
}

/// Whether one of the ranges of [`joined`] meets `[start, end)`.
fn meets(joined: &[(u64, u64)], (start, end): (u64, u64)) -> bool {
    // The first that ends past `start`: they are apart, so in order by
    // their ends too.
    let k = joined.partition_point(|r| r.1 <= start);
    joined.get(k).is_some_and(|r| r.0 < end)
}
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far, from the lists closed so far
/// ([`ListDrawCounts`]).
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// The host address of a root constant buffer view: its buffer's host
/// copy, or for a constant buffer not 256-byte aligned there (the console
/// needs 16) a copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end).
///
/// `size`: what the engine's setter stored for the view (0: nothing).
fn root_view(list: &HostList, memo: &mut Memo, address: u64, size: u64) -> Option<u64> {
    // A root view at a null address: a buffer of zeros, what a null view
    // reads, and no copy of the memory from 0 on.
    if crate::shadow::in_null_page(address) {
        return crate::shadow::zeros();
    }
    let shadow = memo.find(address, 1, Asker::RootCbv)?;
    let len = shadow.left(address).min(1 << 16);
    let gpu = shadow.gpu(address);
    // Who asks: with the engine's size, it is what the reader may read.
    let ask = if size != 0 { Ask::sized(Who::RootCbv, size) } else { Ask::sizeless(Who::RootCbv) };
    if gpu % 256 == 0 {
        shadow.refresh(list, address, len, ask);
        return Some(gpu);
    }
    // Memory the GPU owns: from its host copy, on the card where the list
    // stands.
    if shadow.owned() {
        shadow.refresh(list, address, len, ask);
        if let Some(gpu) = list.card_constants(&shadow, address, len) {
            crate::host::CARD_CONSTANTS[6].fetch_add(1, Ordering::Relaxed);
            return Some(gpu);
        }
        crate::regions::refused(crate::regions::Refused::Constants, address as usize, len as usize);
    }
    let (gpu, to) = list.scratch(len)?;
    list.defer_fill(to, address as *const u8, len as usize, crate::host::StepFrom::FillRoot);
    Some(gpu)
}

/// The user-data dword `USER_VIEW_BIAS` of the root view at `slot` of
/// `roots`: the bytes it begins past 16 in the host copy `find` gives for
/// its address (`State::root_uav`, `State::root_srv`), or in a block
/// of `blocks` the list handed out (on 16 bytes in title memory and in the
/// list's upload memory alike).
/// shortcut: found again here, not taken from the list's slot.
fn view_bias(
    roots: &[Root],
    blocks: &[UploadBlock],
    slot: u8,
    find: impl FnOnce(u64) -> Option<std::sync::Arc<crate::shadow::Shadow>>,
) -> u32 {
    let Some(&Root::View(address, _)) = roots.get(usize::from(slot)) else {
        return 0;
    };
    if blocks.iter().any(|b| b.start <= address && address - b.start < b.len) {
        return (address & 15) as u32;
    }
    find(address).map_or(0, |s| {
        // (`LARP_DRAW_LEAN`, #3043: a copy's `gpu` is its buffer's address, so the offset is
        // `Shadow::offset` with no call into the host)
        if crate::drawlean::on() {
            return (s.offset(address) & 15) as u32;
        }
        // SAFETY: a live buffer.
        let base = unsafe { s.buffer.GetGPUVirtualAddress() };
        ((s.gpu(address) - base) & 15) as u32
    })
}

/// Brings a root shader resource view at `address` in `shadow` up to date
/// for a draw: with a `size` from the engine's setter (`crate::rootsize`)
/// that many bytes, copied whole at submission with nothing asked of the
/// guards (`Shadow::refresh_exact`); without one `len` bytes from there,
/// as root views always were. Counted either way (diagnostics).
fn refresh_root_srv(list: &HostList, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: u64, size: u64, len: u64) {
    let left = shadow.left(address);
    if size != 0 {
        let len = size.min(left);
        #[cfg(feature = "diagnostics")]
        {
            crate::rootsize::used(false, address, size, len, left);
            crate::finals::view_bound(address as usize, len as usize);
        }
        shadow.refresh_exact(list, address, len, Ask::sized(Who::RootSrvSized, size));
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::rootsize::used(false, address, size, len, left);
    shadow.refresh(list, address, len, Ask::sizeless(Who::RootSrv));
}

/// Binds host address `gpu` as the root SRV at `param`, or with none the
/// buffer of zeros (`crate::shadow::zeros`): what a null view reads. False
/// if there is nothing to bind.
fn root_srv_at(sent: &mut Sent, list: &HostList, gpu: Option<u64>, param: u32, compute: bool) -> bool {
    let Some(gpu) = gpu.or_else(crate::shadow::zeros) else {
        return false;
    };
    // SAFETY: an open list; the address is in a buffer the list holds, or
    // in the buffer of zeros, which lives as long as the process.
    unsafe { sent.set(list, compute, param, Arg::Srv, gpu) };
    true
}

/// A kind of root argument a bind sends a host list ([`Sent`]).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Arg {
    Srv = 1,
    Cbv,
    Uav,
    Table,
    Constants,
}

/// One root parameter's argument as the host list has it.
#[derive(Default)]
struct Had {
    /// 0 while not known, else the [`Arg`].
    kind: u8,
    /// A view's address or a table's handle.
    value: u64,
    /// A block of constants.
    words: Vec<u32>,
}

/// The root arguments the host list has, by bind point (graphics, compute)
/// and root parameter, as the binds sent them under the root signature set
/// there ([`State::host_roots`]): a bind sends an argument only if it is
/// another than the list has. A list keeps its root arguments from draw to
/// draw while the root signature stays, and vkd3d-proton does not compare
/// them: every set marks its parameter dirty, and the next draw sends the
/// driver what is dirty (the constants, the tables' offsets, the root
/// descriptors), equal or not.
///
/// Known from the root signature's set on ([`Sent::begin`]). Whatever else
/// sets root arguments on the list, a pass of the layer's, sets its own
/// root signature for them, after which the next bind sets the pipeline's
/// again (`State::host_compute_lost`, `State::set_again`). A dword written
/// alone into a block of constants leaves the block not known
/// ([`Sent::forget`]).
#[derive(Default)]
struct Sent {
    valid: [u64; 2],
    had: [Vec<Had>; 2],
    /// `LARP_STATE_COUNT`.
    counted: crate::statesets::Arguments,
}

fn sent_mask() -> bool {
    static MASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| std::env::var("LARP_SENT_MASK").as_deref() == Ok("1"))
}

impl Sent {
    /// A root signature was set at the bind point: none of its arguments is
    /// known.
    fn begin(&mut self, compute: bool) {
        let i = usize::from(compute);
        if sent_mask() {
            self.valid[i] = 0;
            for h in self.had[i].iter_mut().skip(64) { h.kind = 0; }
        } else {
            self.had[i].iter_mut().for_each(|h| h.kind = 0);
        }
    }

    fn forget(&mut self, compute: bool, param: u32) {
        self.counted.forget(compute, param);
        if let Some(h) = self.had[usize::from(compute)].get_mut(param as usize) {
            h.kind = 0;
        }
    }

    fn at(&mut self, compute: bool, param: u32) -> &mut Had {
        let had = &mut self.had[usize::from(compute)];
        if had.len() <= param as usize {
            had.resize_with(param as usize + 1, Had::default);
        }
        let h = &mut had[param as usize];
        if param < 64 && sent_mask() {
            let bit = 1u64 << param;
            let valid = &mut self.valid[usize::from(compute)];
            if *valid & bit == 0 { h.kind = 0; }
            *valid |= bit;
        }
        h
    }

    /// Sets the view at address `value`, or the table at handle `value`, at
    /// root parameter `param`, unless the list has it there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; the address is
    /// in memory that lives until the list has run, the handle in the bound
    /// heap.
    unsafe fn set(&mut self, list: &HostList, compute: bool, param: u32, kind: Arg, value: u64) {
        use crate::tablefill::{N, add};
        let table = kind == Arg::Table;
        let had = self.at(compute, param);
        if (had.kind, had.value) == (kind as u8, value) {
            add(if table { N::RootTablesSame } else { N::RootViewsSame }, 1);
            return;
        }
        (had.kind, had.value) = (kind as u8, value);
        self.counted.view(list, compute, param, kind as u8, table, value);
        add(if table { N::RootTables } else { N::RootViews }, 1);
        if !compute {
            crate::ablate::set(2);
        }
        let l = &list.list;
        // SAFETY: the caller's.
        unsafe {
            match (kind, compute) {
                (Arg::Srv, false) => l.SetGraphicsRootShaderResourceView(param, value),
                (Arg::Srv, true) => l.SetComputeRootShaderResourceView(param, value),
                (Arg::Cbv, false) => l.SetGraphicsRootConstantBufferView(param, value),
                (Arg::Cbv, true) => l.SetComputeRootConstantBufferView(param, value),
                (Arg::Uav, false) => l.SetGraphicsRootUnorderedAccessView(param, value),
                (Arg::Uav, true) => l.SetComputeRootUnorderedAccessView(param, value),
                (Arg::Table, false) => l.SetGraphicsRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (Arg::Table, true) => l.SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (Arg::Constants, _) => unreachable!("constants use Sent::constants"),
            }
        }
    }

    /// Update the same per-list state used by begin and forget, returning
    /// the word range the caller must write at this bind point.
    fn update_constants(&mut self, compute: bool, param: u32, values: &[u32]) -> std::ops::Range<usize> {
        let had = self.at(compute, param);
        let previous = (had.kind == Arg::Constants as u8).then_some(had.words.as_slice());
        let range = constant_span(previous, values);
        if range.is_empty() {
            return range;
        }
        had.kind = Arg::Constants as u8;
        let changed = &values[range.clone()];
        if had.words.len() == values.len() {
            had.words[range.clone()].copy_from_slice(changed);
        } else {
            had.words.clear();
            had.words.extend_from_slice(values);
        }
        range
    }

    /// Sets the constants `values`, the whole of root parameter `param`,
    /// unless the list has them there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; `values` covers
    /// the parameter.
    unsafe fn constants(&mut self, list: &HostList, compute: bool, param: u32, values: &[u32]) {
        use crate::tablefill::{N, add};
        let range = self.update_constants(compute, param, values);
        if range.is_empty() {
            add(N::RootConstantsSame, 1);
            return;
        }
        let changed = &values[range.clone()];
        add(N::RootConstants, 1);
        self.counted.constants(list, compute, param, values);
        let (l, count, offset) = (&list.list, changed.len() as u32, range.start as u32);
        // SAFETY: the caller covers the parameter. Words outside the span are
        // already set on this list for this signature and bind point.
        unsafe {
            if compute {
                l.SetComputeRoot32BitConstants(param, count, changed.as_ptr().cast(), offset);
            } else {
                crate::ablate::set(3);
                l.SetGraphicsRoot32BitConstants(param, count, changed.as_ptr().cast(), offset);
            }
        }
    }
}

// D3D12 preserves untouched root constants. Keep one call even when
// unchanged words separate the first and last changed word.
fn constant_span(old: Option<&[u32]>, new: &[u32]) -> std::ops::Range<usize> {
    let Some(old) = old.filter(|v| v.len() == new.len()) else {
        return 0..new.len();
    };
    if old == new {
        return 0..0;
    }
    let first = old.iter().zip(new).position(|(a, b)| a != b).unwrap();
    let tail = old[first + 1..]
        .iter()
        .rev()
        .zip(new.iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    first..new.len() - tail
}
use larp_shader::emit::{DirectPlan, DirectSource, direct_plan};

// A raw root SRV can start between CBV boundaries. On a CBV bind the driver
// can drop the low address bits. Reuse the list's aligned copy paths instead.
fn aligned_direct_plan(plan: DirectPlan, source: DirectSource, gpu: u64, end: u32, cbv: bool) -> DirectPlan {
    if cbv && gpu % direct_cbv_align() != 0 && plan == DirectPlan::InPlace {
        DirectPlan::Padded { copy: u64::from(end), on_card: source != DirectSource::Cpu }
    } else {
        plan
    }
}

/// ROOT-VIEWS-50: the alignment a direct view's root CBV place needs to be read in place: 256
/// bytes (D3D12's rule, which the RTX 5080 keeps by dropping the low 8 bits), or 16 with
/// `LARP_DIRECT_CBV_SHIFT` (the CBV is bound on the 256 bytes below, the shader adds the rows
/// between, [`direct_cbv_rows`]).
fn direct_cbv_align() -> u64 {
    if larp_shader::emit::direct_cbv_shift() { 16 } else { 256 }
}

/// ROOT-VIEWS-50 (`LARP_DIRECT_CBV_SHIFT`): where a direct view's root CBV reads, from what
/// [`State::direct_constants`] found: that place on 16 bytes, else (none, or off 16: said once)
/// the buffer of zeros; `None` when there is no buffer of zeros either (the draw is dropped).
/// The CBV is bound at `place & !255` and the shader adds [`direct_cbv_rows`] of it.
fn direct_cbv_place(gpu: Option<u64>) -> Option<u64> {
    gpu.filter(|gpu| {
        let aligned = gpu % 16 == 0;
        if !aligned {
            { static ONCE: std::sync::Once = std::sync::Once::new(); ONCE.call_once(|| tracing::warn!("table constant view: a root CBV's constants are not on 16 bytes; it reads zeros")); }
        }
        aligned
    })
    .or_else(crate::shadow::zeros)
}

/// ROOT-VIEWS-50: the 16-byte rows (0 to 15) place `gpu` lies above the 256 bytes its root CBV
/// is bound at (`larp_shader::emit::USER_DIRECT_SHIFT`).
fn direct_cbv_rows(gpu: u64) -> u32 {
    ((gpu & 255) >> 4) as u32
}

/// `LARP_DIRECT_NO_PAD=1` (ROOT-VIEWS-50, host, launch, read once; off unless set): a direct
/// view the shader reads past its end (a buffer view shorter than its fixed reads, a constant
/// view read past what a list read) is read in place where its buffer holds every byte read,
/// as vfrcp's DIRECT_BUFFERS does and as a list's heap form of a buffer view does
/// (`BYTES_IN_HEAP`: no end there), instead of a copy on the card with zeros after it (each a
/// copy between two transitions behind a global barrier: 707 a frame in pc5-rvs, 18 Dec, the
/// card's work outside shaders 1-4 ms -> 6-11 ms). The bytes past the view are then what lies
/// after it, not zeros. Host only: no translation changes. Off: as before.
pub(crate) fn direct_no_pad() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_DIRECT_NO_PAD").is_ok_and(|v| ["1", "on", "true", "yes"].iter().any(|w| v.trim().eq_ignore_ascii_case(w)));
        if on {
            tracing::info!("LARP_DIRECT_NO_PAD=1: direct views read past their end are read in place where their buffer holds the bytes (no copy on the card)");
        }
        on
    })
}

// The deferred fill supplies the prefix, including zeros for unreadable pages.
// Leave the source read at submission (or close) so late title writes still win.
unsafe fn direct_padding(to: *mut u8, end: usize, copied: usize) {
    static TAIL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let tail = *TAIL.get_or_init(|| {
        let on = std::env::var("LARP_DIRECT_PAD_TAIL").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("LARP_DIRECT_PAD_TAIL=1 active: clear only the deferred upload tail");
        }
        on
    });
    // SAFETY: both callers reserve end writable scratch bytes through list reset.
    unsafe { zero_direct_padding(to, end, copied, tail) };
}

unsafe fn zero_direct_padding(to: *mut u8, end: usize, copied: usize, tail: bool) {
    let start = if tail { copied.min(end) } else { 0 };
    if start < end {
        // SAFETY: the caller provides end writable bytes.
        unsafe { to.add(start).write_bytes(0, end - start) };
    }
}

#[test]
fn direct_padding_preserves_only_the_deferred_prefix() {
    for tail in [false, true] {
        for copied in [0, 1, 127, 255, 256] {
            let mut bytes = [0xa5u8; 257];
            // SAFETY: the array includes all 256 bytes plus a sentinel.
            unsafe { zero_direct_padding(bytes.as_mut_ptr(), 256, copied, tail) };
            assert!(bytes[..256].iter().enumerate().all(|(i, &b)| b == if tail && i < copied { 0xa5 } else { 0 }));
            assert_eq!(bytes[256], 0xa5);
        }
    }
}

/// `LARP_DIRECT_CBV_RING=1` (CBV-RING, host, launch, read once; off unless set): a direct
/// view's root CBV whose place is off 256 bytes (the RTX 5080 drops a root CBV's low 8 address
/// bits) and whose bytes' truth is title memory (the fed heap outside the card's own ranges,
/// `crate::heapfeed::meets_cards_own`; a host copy that is not the GPU's memory and that no
/// shader of a submission not yet copied back writes) is bound on a 256-byte place of the
/// list's scratch (the upload ring, `HostList::scratch`) that the CPU fills from title memory
/// at the submission (`HostList::defer_fill`, as the constant route's `Cpu` places): the view's
/// bytes, zeros after (what the console reads past a view). The shader reads fixed offsets
/// (the 40-series form, `LARP_DIRECT_CBV_SHIFT` off), and no copy on the card is made for it.
/// Any other off-256 view: copied on the card as before. Host only: no translation changes.
pub(crate) fn direct_cbv_ring() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_DIRECT_CBV_RING").is_ok_and(|v| ["1", "on", "true", "yes"].iter().any(|w| v.trim().eq_ignore_ascii_case(w)));
        if on {
            tracing::info!("LARP_DIRECT_CBV_RING=1: root CBVs off 256 bytes are filled by the CPU into 256-byte places of the list's upload ring where title memory holds their bytes");
        }
        on
    })
}

/// CBV-RING per frame line ([`direct_cbv_ring`]): off-256 root CBVs filled into the ring from
/// title memory, of them buffer views; still copied on the card (bytes only there); ring full.
pub(crate) static DIRECT_RING: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// [`direct_no_pad`]'s choice for a padded `plan`: in place where `left` bytes from the view's
/// first hold the `end` read and the place `gpu` is on `align` bytes; else `plan` unchanged.
fn past_end_in_place(plan: Option<DirectPlan>, left: u64, end: u64, gpu: u64, align: u64) -> Option<DirectPlan> {
    past_end_in_place_of(direct_no_pad(), plan, left, end, gpu, align)
}

fn past_end_in_place_of(on: bool, plan: Option<DirectPlan>, left: u64, end: u64, gpu: u64, align: u64) -> Option<DirectPlan> {
    match plan {
        Some(DirectPlan::Padded { .. }) if on && left >= end && gpu.is_multiple_of(align) => Some(DirectPlan::InPlace),
        plan => plan,
    }
}

/// ROOT-VIEWS-50 (`LARP_DIRECT_NO_PAD`): off nothing changes; on, a padded plan goes in place
/// only with room for every byte read and on its alignment (must fail: one byte short, or off
/// the alignment, stays padded).
#[test]
fn past_end_goes_in_place_only_with_room_and_alignment() {
    let padded = Some(DirectPlan::Padded { copy: 48, on_card: true });
    assert_eq!(past_end_in_place_of(false, padded, 4096, 104, 0x10000, 16), padded, "off: as before");
    assert_eq!(past_end_in_place_of(true, padded, 4096, 104, 0x10000, 16), Some(DirectPlan::InPlace));
    assert_eq!(past_end_in_place_of(true, padded, 103, 104, 0x10000, 16), padded, "one byte short of the read");
    assert_eq!(past_end_in_place_of(true, padded, 4096, 104, 0x10004, 16), padded, "off the alignment");
    assert_eq!(past_end_in_place_of(true, None, 4096, 104, 0x10000, 16), None, "no bytes: zeros as before");
    assert_eq!(past_end_in_place_of(true, Some(DirectPlan::InPlace), 0, 104, 0x10004, 16), Some(DirectPlan::InPlace));
}

/// ROOT-VIEWS-50: a root CBV bound at `place & !255` and read `rows` rows down, as the shader does
/// with `LARP_DIRECT_CBV_SHIFT`, reads from `place` for every place on 16 bytes; and the planted
/// form (the CBV bound there, no rows added: what the card made of a view bound off 256 without
/// the switch) is caught for every place off 256.
#[test]
fn a_shifted_root_cbv_reads_its_place() {
    let mut caught = 0;
    for place in (0x1_0000u64..0x1_0200).step_by(16) {
        let (base, rows) = (place & !255, u64::from(direct_cbv_rows(place)));
        assert!(base % 256 == 0 && rows < 16);
        assert_eq!(base + 16 * rows, place, "{place:#x}");
        // Planted: bound on 256 with no rows added reads the 256 bytes' start.
        if base != place {
            caught += 1;
        }
    }
    assert_eq!(caught, 30, "every place off 256 of 32 must be caught by the planted form");
    assert_eq!(direct_cbv_place(Some(0x1_0004)).filter(|&g| g == 0x1_0004), None, "off 16: not bound there");
}

#[test]
fn direct_cbv_preserves_a_sixteen_byte_displacement() {
    use DirectPlan::*;
    for step in (0..256).step_by(16) {
        let address = 1024 + step;
        for source in [DirectSource::Heap, DirectSource::Cpu, DirectSource::Card, DirectSource::Copied] {
            let plan = |cbv| aligned_direct_plan(InPlace, source, address, 32, cbv);
            assert_eq!(plan(false), InPlace);
            assert_eq!(plan(true), if step == 0 { InPlace } else {
                Padded { copy: 32, on_card: source != DirectSource::Cpu }
            });
            let bounded = Padded { copy: 12, on_card: true };
            assert_eq!(aligned_direct_plan(bounded, source, address, 32, true), bounded);
        }
    }
}


/// The title bytes (address, size) a root SRV of a table's constant entry reads
/// that holds `view`, for a shader reading `end` bytes: a constant view's, or a
/// buffer view's from its first element, as a list's raw read of its slot read
/// them (`list_entry`), no more than `end`. None for a view of another kind.
fn direct_bytes(view: &View, end: u32) -> Option<(u64, u32)> {
    match *view {
        View::Constant(address, size) => Some((address, size)),
        _ => crate::descriptor::host::buffer_range(view).map(|(address, len)| (address, len.min(u64::from(end)) as u32)),
    }
}

/// Where a host list's root SRVs of table constant views read
/// ([`State::direct_constants`]), by (address, size, end): resolved once per
/// list refresh epoch (`HostList::refresh_key`, as `Seen` is); forgotten at
/// another list, the list's reset (its fresh id) or its refreshes emptied (a
/// title copy, deferred work). A copy on the card is never kept
/// ([`Constants::Copied`]).
///
/// A two-way set-associative cache of [`DIRECT_SLOTS`] answers, each tagged with
/// the generation it was found in: its memory is fixed (no growth with the views a
/// long list names, none kept past one), a lookup is one hash and two compares, and
/// forgetting them all is one increment. An answer found again since it was put is
/// hot: a new key takes a cold way of its set, and with both hot it clears them
/// (a second chance, as CLOCK gives) and is not kept, so views read once per object
/// do not push out those every draw reads. An answer pushed out is found again, as a
/// miss is.
#[derive(Default)]
struct DirectMemo {
    list: (u64, u64),
    /// Bumped at every forgetting; 0 is never an answer's.
    generation: u64,
    slots: Vec<DirectSlot>,
}

/// One answer of [`DirectMemo`]: its generation, whether it was found again since it
/// was put and its kind (`generation << 2 | hot << 1 | table`: a one-view table's
/// handle, or a root SRV's address), key and answer ([`DirectSlot::NONE`] for none).
#[derive(Clone, Copy, Default)]
struct DirectSlot {
    tag: u64,
    key: (u64, u32, u32),
    answer: u64,
}

impl DirectSlot {
    /// No answer (the buffer of zeros): no GPU address or handle is this.
    const NONE: u64 = u64::MAX;
}

/// [`DirectMemo`]'s answers: 1024 of 32 bytes, 32 KiB a draw state.
const DIRECT_SLOTS: usize = 1024;

impl DirectMemo {
    /// What `list` (its refresh key) resolved `key` to, if it did.
    fn get(&mut self, list: (u64, u64), key: (u64, u32, u32)) -> Option<Option<u64>> {
        self.lookup(list, key, false)
    }

    fn put(&mut self, key: (u64, u32, u32), gpu: Option<u64>) {
        self.store(key, false, gpu);
    }

    /// [`Self::get`] of `key`'s answer of this kind.
    fn lookup(&mut self, list: (u64, u64), key: (u64, u32, u32), table: bool) -> Option<Option<u64>> {
        if self.list != list || self.generation == 0 {
            self.list = list;
            self.forget();
        }
        let set = Self::set(key, table);
        let want = self.generation << 2 | u64::from(table);
        let ways = self.slots.get_mut(set..set + 2)?;
        let s = ways.iter_mut().find(|s| s.tag & !2 == want && s.key == key)?;
        s.tag |= 2;
        Some((s.answer != DirectSlot::NONE).then_some(s.answer))
    }

    /// [`Self::put`] of an answer of this kind: in a way of its set that is not this
    /// generation's or is cold; with both hot, neither is (and it is not kept).
    fn store(&mut self, key: (u64, u32, u32), table: bool, answer: Option<u64>) {
        if self.slots.is_empty() {
            self.slots.resize(DIRECT_SLOTS, DirectSlot::default());
        }
        if self.generation == 0 {
            self.forget();
        }
        let set = Self::set(key, table);
        let generation = self.generation;
        let ways = &mut self.slots[set..set + 2];
        let stale = |s: &DirectSlot| s.tag >> 2 != generation;
        let cold = |s: &DirectSlot| stale(s) || s.tag & 2 == 0;
        // Newest in way 0: a cold way 0 is kept by moving it into way 1 when that is
        // cold too, so of two cold answers the older goes first.
        if cold(&ways[1]) {
            ways[1] = ways[0];
        } else if !cold(&ways[0]) {
            // Both hot: neither is pushed out by a key seen once; both lose their mark.
            ways.iter_mut().for_each(|s| s.tag &= !2);
            return;
        }
        ways[0] = DirectSlot { tag: generation << 2 | u64::from(table), key, answer: answer.unwrap_or(DirectSlot::NONE) };
    }

    /// Forgets every answer.
    fn forget(&mut self) {
        self.generation += 1;
    }

    /// The first slot of `key`'s set of two: its words mixed (splitmix64's finalizer),
    /// the top bits, so keys at a stride (views 256 bytes apart) spread as random ones do.
    fn set((address, size, end): (u64, u32, u32), table: bool) -> usize {
        let mut h = address.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (u64::from(size) << 32 | u64::from(end)).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ u64::from(table);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        ((h >> (64 - (DIRECT_SLOTS / 2).trailing_zeros())) as usize) * 2
    }
}

const _: () = assert!(DIRECT_SLOTS.is_power_of_two() && std::mem::size_of::<DirectSlot>() == 32);

/// A root SRV of a table's constant view reads in place what the view's raw
/// view in a list read (`raw_at`): its size rounded up to 256 bytes, within
/// the buffer; past those, zeros.
#[test]
fn direct_constants_read_in_place_what_a_list_read() {
    use DirectPlan::{InPlace, Padded};
    use DirectSource::*;
    // 16 bytes of view, a shader reading 256: within the list's 256-byte rounding.
    for source in [Card, Copied, Cpu] {
        assert_eq!(direct_plan(source, 1 << 20, 16, 256), InPlace, "{source:?}");
    }
    // Reading 512: past 256 the list read zeros, so the view is copied with zeros after
    // its 16 bytes; on the card for bytes on the card (the PR's first head read on).
    assert_eq!(direct_plan(Copied, 1 << 20, 16, 512), Padded { copy: 16, on_card: true });
    assert_eq!(direct_plan(Card, 1 << 20, 16, 512), Padded { copy: 16, on_card: true });
    assert_eq!(direct_plan(Cpu, 1 << 20, 16, 512), Padded { copy: 16, on_card: false });
    // The heap view reads on to the buffer's end; past it, a copy.
    assert_eq!(direct_plan(Heap, 4096, 16, 4096), InPlace);
    assert_eq!(direct_plan(Heap, 100, 16, 512), Padded { copy: 16, on_card: true });
}

/// [`direct_plan`] against what a list read, byte by byte: for every view size and
/// every end a shader reads (1..=64 KiB each), each source and the buffer room around
/// them, every byte read holds what the list's raw view read there (the view's bytes,
/// fresh; past its 256-byte rounding zeros; never past the buffer), and the view is
/// copied only where reading in place would not. Planted bugs show the check fails.
#[cfg(test)]
mod direct_plan_tests {
    use super::{DirectPlan, DirectSource, direct_plan};
    use DirectSource::{Card, Copied, Cpu, Heap};

    /// What byte `x` of a root SRV's read holds.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Val {
        /// The view's own byte, as fresh as the list's.
        Src,
        /// The buffer's byte past the view's size.
        Buf,
        Zero,
        /// The view's byte from title memory where the card holds it (or the reverse).
        Stale,
        /// Past the buffer: a root SRV has no bounds there.
        Oob,
    }

    type Planner = fn(DirectSource, u64, u32, u32) -> DirectPlan;

    const SOURCES: [DirectSource; 4] = [Heap, Card, Copied, Cpu];

    fn read(source: DirectSource, room: u64, size: u64, plan: DirectPlan, x: u64) -> Val {
        match plan {
            DirectPlan::InPlace if x >= room => Val::Oob,
            DirectPlan::InPlace if x < size => Val::Src,
            DirectPlan::InPlace => Val::Buf,
            DirectPlan::Padded { copy, on_card } if x < copy => {
                if on_card != (source == Cpu) {
                    if x < size { Val::Src } else { Val::Buf }
                } else {
                    Val::Stale
                }
            }
            DirectPlan::Padded { .. } => Val::Zero,
        }
    }

    /// What the list's raw view (or the heap view) read at `x`: the view's bytes, then
    /// what lies after them up to the view's reach (or zeros, which a copy writes), then zeros.
    fn allowed(source: DirectSource, room: u64, size: u64, x: u64, v: Val) -> bool {
        let reach = if source == Heap { room } else { size.next_multiple_of(256) };
        if x < size {
            v == Val::Src
        } else if x < reach {
            matches!(v, Val::Buf | Val::Zero)
        } else {
            v == Val::Zero
        }
    }

    /// The rooms (buffer bytes from the view's first) worth trying for `size` and `end`:
    /// each side of every place the reads can change at. A view in a list's buffer has
    /// at least its 256-byte rounding there (`table_constants`, `card_constants_at`).
    fn rooms(source: DirectSource, size: u64, end: u64) -> impl Iterator<Item = u64> {
        let least = if source == Heap { size } else { size.next_multiple_of(256) };
        [least, least + 1, least + 256, end - 1, end, end + 1, 1 << 20].into_iter().filter(move |&r| r >= least)
    }

    /// Whether `planner` is right at (`source`, `room`, `size`, `end`), with no text for a
    /// counterexample ([`check`] says it): billions of them for a planted bug.
    fn holds(planner: Planner, source: DirectSource, room: u64, size: u32, end: u32) -> bool {
        check_with(planner, source, room, size, end, false).is_none()
    }

    /// A counterexample to `planner` at (`source`, `room`, `size`, `end`), if any.
    fn check(planner: Planner, source: DirectSource, room: u64, size: u32, end: u32) -> Option<String> {
        check_with(planner, source, room, size, end, true)
    }

    /// [`check`], saying why only with `say` (else an empty text). The reads hold one
    /// kind of value between the places checked, so those are all of them.
    fn check_with(planner: Planner, source: DirectSource, room: u64, size: u32, end: u32, say: bool) -> Option<String> {
        let plan = planner(source, room, size, end);
        let (s, e) = (u64::from(size), u64::from(end));
        let copy = match plan {
            DirectPlan::Padded { copy, .. } => {
                if e - copy.min(e) > 1 << 16 {
                    return Some(if say { format!("{plan:?}: {} bytes of zeros, past the zero buffer", e - copy) } else { String::new() });
                }
                copy
            }
            DirectPlan::InPlace => 0,
        };
        let rs = s.next_multiple_of(256);
        let places = [0, s - 1, s, rs - 1, rs, room.saturating_sub(1), room, copy.saturating_sub(1), copy, e - 1];
        let wrong = |p: DirectPlan| places.iter().copied().filter(|&x| x < e).find(|&x| !allowed(source, room, s, x, read(source, room, s, p, x)));
        if let Some(x) = wrong(plan) {
            if !say {
                return Some(String::new());
            }
            return Some(format!(
                "{source:?} room {room} size {size} end {end}: {plan:?} reads {:?} at byte {x}",
                read(source, room, s, plan, x)
            ));
        }
        if plan != DirectPlan::InPlace && wrong(DirectPlan::InPlace).is_none() {
            if !say {
                return Some(String::new());
            }
            return Some(format!("{source:?} room {room} size {size} end {end}: {plan:?} where in place reads what a list read"));
        }
        None
    }

    /// Checks `planner` for every size in `sizes` against every end in `ends` (all
    /// sources, the rooms of [`rooms`]) on every core: the cases checked, the
    /// counterexamples and the first one.
    fn sweep(planner: Planner, sizes: &[u32], ends: &[u32]) -> (u64, u64, Option<String>) {
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
        let chunk = sizes.len().div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            let runs: Vec<_> = sizes
                .chunks(chunk)
                .map(|part| {
                    scope.spawn(move || {
                        let (mut cases, mut wrong, mut first) = (0u64, 0u64, None);
                        for &size in part {
                            for &end in ends {
                                for source in SOURCES {
                                    for room in rooms(source, u64::from(size), u64::from(end)) {
                                        cases += 1;
                                        if !holds(planner, source, room, size, end) {
                                            wrong += 1;
                                            if first.is_none() {
                                                first = check(planner, source, room, size, end);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        (cases, wrong, first)
                    })
                })
                .collect();
            runs.into_iter().map(|r| r.join().expect("sweep thread")).fold((0, 0, None), |(c, w, f), (c2, w2, f2)| (c + c2, w + w2, f.or(f2)))
        })
    }

    /// The bugs a check must catch, each a planner one change away from [`direct_plan`].
    fn planted() -> [(&'static str, Planner); 6] {
        fn reach(source: DirectSource, room: u64, size: u64) -> u64 {
            if source == Heap { room } else { room.min(size.next_multiple_of(256)) }
        }
        fn padded(source: DirectSource, size: u32, end: u32) -> DirectPlan {
            DirectPlan::Padded { copy: u64::from(size.min(end)), on_card: source != Cpu }
        }
        [
            // #3458's head (d8cef2c): bytes on the card read on to the buffer's end,
            // and read past it, filled from title memory.
            ("pr head", |source, room, size, end| {
                let reach = if source == Cpu { room.min(u64::from(size).next_multiple_of(256)) } else { room };
                if u64::from(end) <= reach {
                    DirectPlan::InPlace
                } else {
                    DirectPlan::Padded { copy: u64::from(size.min(end)), on_card: false }
                }
            }),
            ("strict <", |source, room, size, end| {
                if u64::from(end) < reach(source, room, u64::from(size)) { DirectPlan::InPlace } else { padded(source, size, end) }
            }),
            ("no 256 rounding", |source, room, size, end| {
                let reach = if source == Heap { room } else { room.min(u64::from(size)) };
                if u64::from(end) <= reach { DirectPlan::InPlace } else { padded(source, size, end) }
            }),
            ("copies to the end", |source, room, size, end| {
                if u64::from(end) <= reach(source, room, u64::from(size)) {
                    DirectPlan::InPlace
                } else {
                    DirectPlan::Padded { copy: u64::from(end), on_card: source != Cpu }
                }
            }),
            ("heap past its buffer", |source, room, size, end| {
                if source == Heap || u64::from(end) <= reach(source, room, u64::from(size)) {
                    DirectPlan::InPlace
                } else {
                    padded(source, size, end)
                }
            }),
            ("cpu bytes copied on the card", |source, room, size, end| match direct_plan(source, room, size, end) {
                DirectPlan::Padded { copy, .. } => DirectPlan::Padded { copy, on_card: true },
                p => p,
            }),
        ]
    }

    /// Sizes and ends around every place the reads change at: 1..=1024, each side of
    /// every 256 bytes, and the top of the 64 KiB a shader reads.
    fn edges() -> Vec<u32> {
        let mut v: Vec<u32> = (1..=1024).collect();
        v.extend((1..=256).flat_map(|k| [256 * k - 1, 256 * k, 256 * k + 1]));
        v.retain(|&x| (1..=1 << 16).contains(&x));
        v.sort_unstable();
        v.dedup();
        v
    }

    #[test]
    fn direct_plan_reads_what_a_list_read_at_the_edges() {
        let edges = edges();
        let (cases, wrong, first) = sweep(direct_plan, &edges, &edges);
        assert_eq!(wrong, 0, "{wrong} of {cases}: {first:?}");
        for (name, planner) in planted() {
            let (_, wrong, _) = sweep(planner, &edges, &edges);
            assert!(wrong > 0, "planted bug not caught: {name}");
        }
    }

    /// Every size and every end, 1..=64 KiB each (2^32 pairs, all sources and rooms):
    /// `cargo test --release -p larp-gpu direct_plan_reads_what_a_list_read_everywhere -- --ignored --nocapture`.
    #[test]
    #[ignore = "exhaustive: minutes in release"]
    fn direct_plan_reads_what_a_list_read_everywhere() {
        let all: Vec<u32> = (1..=1 << 16).collect();
        let t = std::time::Instant::now();
        let (cases, wrong, first) = sweep(direct_plan, &all, &all);
        println!("direct_plan: {cases} cases, {wrong} wrong, {:.0?}", t.elapsed());
        assert_eq!(wrong, 0, "{first:?}");
        for (name, planner) in planted() {
            let (cases, wrong, first) = sweep(planner, &all, &all);
            println!("planted {name:>28}: {wrong} of {cases} wrong, first {first:?}");
            assert!(wrong > 0, "planted bug not caught: {name}");
        }
    }
}

/// A root SRV of a table's constant entry reads a constant view's bytes, or a
/// buffer view's from its first element as a list's raw read of its slot did,
/// no more than the shader reads; nothing for a view of another kind.
#[test]
fn direct_constants_read_a_buffer_view_at_a_constant_entry_raw() {
    assert_eq!(direct_bytes(&View::Constant(0x2000, 512), 48), Some((0x2000, 512)));
    // A raw view of title memory at 0x10000, from element 4 (16 bytes in), 64 elements.
    let mut desc = [0u32; 16];
    desc[1] = D3D12_SRV_DIMENSION_BUFFER.0 as u32;
    (desc[4], desc[6], desc[8]) = (4, 64, D3D12_BUFFER_SRV_FLAG_RAW.0 as u32);
    desc[10] = 0x10000;
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let view = View::Placed(false, resource, desc);
    assert_eq!(direct_bytes(&view, 48), Some((0x10010, 48)));
    assert_eq!(direct_bytes(&view, 1024), Some((0x10010, 256)));
    assert_eq!(direct_bytes(&View::Sampler([0; 13]), 48), None);
}

/// A root SRV of a table's constant view is resolved once per host list
/// refresh epoch (`HostList::refresh_key`), and again for another list, after
/// the list's reset (a fresh id), or once its refreshes were emptied (a title
/// copy, deferred work: bytes it read may have moved).
#[test]
fn direct_constants_resolve_once_per_host_list() {
    let mut memo = DirectMemo::default();
    let key = (0x2000, 512, 48);
    assert_eq!(memo.get((7, 0), key), None);
    memo.put(key, Some(0xA000));
    assert_eq!(memo.get((7, 0), key), Some(Some(0xA000)));
    assert_eq!(memo.get((7, 0), (0x2000, 512, 64)), None);
    memo.put((0x3000, 16, 16), None);
    assert_eq!(memo.get((7, 0), (0x3000, 16, 16)), Some(None));
    assert_eq!(memo.get((8, 0), key), None);
    assert_eq!(memo.get((7, 0), key), None);
    // The same list at a new refresh epoch resolves again.
    memo.put(key, Some(0xA000));
    assert_eq!(memo.get((7, 1), key), None);
    memo.put(key, Some(0xB000));
    assert_eq!(memo.get((7, 1), key), Some(Some(0xB000)));
    // Forgotten at a draw state's clear.
    memo.forget();
    assert_eq!(memo.get((7, 1), key), None);
}

/// [`DirectMemo`] keeps its memory however many views a list names (a long list of a
/// million distinct views here); an answer it gives is always the one put for its key
/// in this generation, never another key's (a later key may push it out); and its sets
/// spread keys at a stride as random ones (two-way, oldest out: about 1 - 2/e² of the last N kept).
#[test]
fn direct_memo_memory_is_fixed_and_answers_only_its_own_keys() {
    let view = |k: u64| (0x1_0000 + 256 * k, 16 + (k % 7) as u32 * 16, 48);
    let list = (9, 0);
    let mut memo = DirectMemo::default();
    for k in 0..1_000_000u64 {
        assert_eq!(memo.get(list, view(k)), None, "{k}: a key never put");
        memo.put(view(k), Some(k));
        if let Some(answer) = memo.get(list, view(k)) {
            assert_eq!(answer, Some(k), "{k}: another key's answer");
        }
        assert_eq!((memo.slots.len(), memo.slots.capacity()), (DIRECT_SLOTS, DIRECT_SLOTS));
    }
    // Put only (none found again, so none hot): the last N keys in N slots.
    let mut memo = DirectMemo::default();
    let _ = memo.get(list, view(0));
    for k in 0..1_000_000u64 {
        memo.put(view(k), Some(k));
    }
    let n = DIRECT_SLOTS as u64;
    let kept = (1_000_000 - n..1_000_000).filter(|&k| memo.get(list, view(k)) == Some(Some(k))).count();
    assert!(kept * 100 >= DIRECT_SLOTS * 70, "{kept} of {DIRECT_SLOTS} kept: the sets do not spread strided keys");
    assert_eq!(std::mem::size_of::<DirectSlot>() * DIRECT_SLOTS, 32 << 10);
}

/// Lookup cost, hits and memory of [`DirectMemo`] against the `FastMap` it replaced, in
/// two patterns: every view of a long list in turn 16 times (the worst for a cache of
/// fixed size); and draws of a scene, each reading 4 views every draw shares (64 of
/// them) and 12 of its object's own, which the next draw (its other stage) reads again:
/// `cargo test --release -p larp-gpu direct_memo_against_a_map -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement"]
fn direct_memo_against_a_map() {
    fn run(name: &str, keys: &[(u64, u32, u32)], shared: impl Fn(usize) -> bool) {
        let t = std::time::Instant::now();
        let mut memo = DirectMemo::default();
        let (mut hits, mut shared_hits, mut shared_n) = (0u64, 0u64, 0u64);
        for (i, &key) in keys.iter().enumerate() {
            let hit = memo.get((1, 0), key).is_some();
            if !hit {
                memo.put(key, Some(key.0));
            }
            hits += u64::from(hit);
            if shared(i) {
                shared_n += 1;
                shared_hits += u64::from(hit);
            }
        }
        let direct = t.elapsed();
        let t = std::time::Instant::now();
        let mut map: crate::host::FastMap<(u64, u32, u32), Option<u64>> = Default::default();
        let mut map_hits = 0u64;
        for &key in keys {
            match map.get(&key) {
                Some(_) => map_hits += 1,
                None => {
                    map.insert(key, Some(key.0));
                }
            }
        }
        let mapped = t.elapsed();
        let n = keys.len() as f64;
        println!(
            "{name:<34} cache {:>4.1} ns, {:>5.1}% hits ({:>5.1}% of shared), {} KiB | map {:>4.1} ns, {:>5.1}% hits, {:>6} KiB kept",
            direct.as_nanos() as f64 / n,
            100.0 * hits as f64 / n,
            if shared_n > 0 { 100.0 * shared_hits as f64 / shared_n as f64 } else { 0.0 },
            memo.slots.capacity() * std::mem::size_of::<DirectSlot>() >> 10,
            mapped.as_nanos() as f64 / n,
            100.0 * map_hits as f64 / n,
            map.capacity() * (std::mem::size_of::<((u64, u32, u32), Option<u64>)>() + 1) >> 10,
        );
    }
    let view = |k: u64| (0x1_0000 + 256 * k, 64, 48);
    for views in [256u64, 4096, 65_536, 1 << 20] {
        let keys: Vec<_> = (0..16).flat_map(|_| (0..views).map(view)).collect();
        run(&format!("{views} views in turn x16"), &keys, |_| false);
    }
    for draws in [1_000u64, 10_000, 100_000] {
        let mut keys = Vec::new();
        for d in 0..draws {
            for j in 0..4 {
                keys.push(view((d * 7 + j * 13) % 64));
            }
            // The object's own 12, read by this draw and the next.
            let object = d / 2;
            for j in 0..12 {
                keys.push(view(1_000 + object * 12 + j));
            }
        }
        run(&format!("{draws} draws, 4 shared + 12 own"), &keys, |i| i % 16 < 4);
    }
}

#[cfg(test)]
mod names_the_same_tests {
    use super::{OWED, names_the_same, sized_for};
    use crate::tablefill::{CBV, CLASS_SHIFT, SRV, UAV};

    fn entry(k: u32, class: u32) -> u32 {
        k | class << CLASS_SHIFT
    }

    #[test]
    fn the_same_entries_with_a_record_each_carry() {
        let now = [entry(0, SRV), entry(1, SRV), entry(4, UAV), entry(7, CBV)];
        // (The list before keeps its entries' other bits: they are not the shape.)
        let before =
            [entry(0, SRV) | OWED, entry(1, SRV), entry(4, UAV) | 1 << 30, entry(7, CBV)];
        assert!(names_the_same(&now, &before, 4));
        assert!(names_the_same(&[], &[], 0));
    }

    #[test]
    fn another_index_class_or_length_does_not_carry() {
        let now = [entry(0, SRV), entry(1, SRV)];
        assert!(!names_the_same(&now, &[entry(0, SRV), entry(2, SRV)], 2));
        assert!(!names_the_same(&now, &[entry(0, SRV), entry(1, UAV)], 2));
        assert!(!names_the_same(&now, &[entry(0, SRV)], 2));
    }

    /// Issue 3844: seven entries and seven before them, with six records,
    /// was built from the list before and wrote a seventh record.
    #[test]
    fn a_list_before_short_of_records_does_not_carry() {
        let now: Vec<u32> = (0..7).map(|k| entry(k, SRV)).collect();
        assert!(!names_the_same(&now, &now, 6));
        assert!(!names_the_same(&now, &now, 8));
        assert!(names_the_same(&now, &now, 7));
    }

    /// The words and the places are read and written by an entry's index
    /// in the same build: a list before whose sizes are not a whole build's
    /// for the table does not carry either.
    #[test]
    fn words_or_places_of_another_size_do_not_carry() {
        assert!(sized_for(7, 7, 7));
        assert!(sized_for(0, 1, 1));
        assert!(!sized_for(7, 6, 6));
        assert!(!sized_for(7, 8, 8));
        assert!(!sized_for(7, 7, 6));
        assert!(!sized_for(0, 0, 0));
    }
}

#[cfg(test)]
mod constant_span_tests {
    use super::{State, constant_span};

    #[test]
    fn promoted_table_words_follow_the_final_stage_list() {
        use super::{At, Placed, Source};
        let mut state = State::default();
        for (i, slots) in state.table_slots.iter_mut().enumerate() {
            slots.push(Default::default());
            slots[0].built.words.extend([23, 100 + i as u32]);
        }
        state.scratch.starts.push(Placed { slot: 0, source: Source::Table(At::Slot(0)), len: 2, chunk: 1, offset: 4096 });
        assert_eq!(state.stage_word(false, 0, 8), Some(100));
        assert_eq!(state.stage_word(true, 0, 8), Some(101));
        state.scratch.words.extend([0, 0, 31, 57, 91]);
        state.scratch.starts[0].source = Source::Own(2);
        assert_eq!(state.stage_word(true, 0, 8), Some(57));
        assert_eq!(state.stage_word(true, 0, 16), None);
        assert_eq!(state.stage_word(true, 1, 0), None);
    }

    /// STATICVIEW-1: a static view's table fill is the slot the heap pick reads. The
    /// shader's pick for a view at table byte offset `total` loads dword `total >> 5` of the
    /// stage's list (`heap_slot`: `rawBufferLoad` at `(addr >> 5) << 2`); the host reads
    /// `stage_word(compute, table_param, entry * 8)` with `entry = total >> 5`.
    #[test]
    fn static_view_fill_is_the_heap_pick() {
        use super::{At, Placed, Source, static_view_slot};
        let bytes_in_heap = larp_shader::emit::BYTES_IN_HEAP;
        let mut state = State::default();
        // Lists of the title's form: a list of 6 views at word 3 of the stage's own lists.
        let list = [700u32, 701, 702, 703, 9_999_999, 705 | bytes_in_heap];
        state.scratch.words.extend([1, 2, 3]);
        state.scratch.words.extend(list);
        state.scratch.starts.push(Placed { slot: 2, source: Source::Own(3), len: list.len(), chunk: 0, offset: 0 });
        let slots = 1_000_000;
        let null = 5;
        for (entry, &word) in list.iter().enumerate() {
            let total = entry as u32 * 32;
            // What the heap pick reads: the list's dword at `(list start + total) >> 5`.
            let picked = state.scratch.words[3 + (total >> 5) as usize];
            assert_eq!(picked, word);
            let filled = state.stage_word(true, 2, (total >> 5) * 8);
            assert_eq!(filled, Some(picked), "entry {entry}");
            let (slot, bound) = static_view_slot(filled, null, slots);
            if word & bytes_in_heap == 0 && word < slots {
                assert_eq!((slot, bound), (picked, true));
            } else {
                // A word that is no slot (out of the heap, or a raw view's byte offset):
                // the null view, counted, never another view.
                assert_eq!((slot, bound), (null, false));
            }
        }
        // Past the list, or a table the stage does not bind: the null view.
        assert_eq!(state.stage_word(true, 2, list.len() as u32 * 8), None);
        assert_eq!(static_view_slot(None, null, slots), (null, false));
        assert_eq!(state.stage_word(true, 0, 0), None);
        // The same for a list the stage takes from a table slot as built.
        state.table_slots[1].push(Default::default());
        state.table_slots[1][0].built.words.extend([40, 41, 42]);
        state.scratch.starts[0] = Placed { slot: 2, source: Source::Table(At::Slot(0)), len: 3, chunk: 1, offset: 0 };
        assert_eq!(state.stage_word(true, 2, 2 * 8), Some(42));
        assert_eq!(static_view_slot(Some(42), null, slots), (42, true));
    }

    #[test]
    fn root_changes_and_list_reset_invalidate_cached_words() {
        let mut state = State::default();
        let a = [1, 2, 3, 4];
        let b = [1, 9, 3, 4];
        // Stand in only for the D3D12 call. Use the real signature cache,
        // invalidation operations and range selection on both bind points.
        state.bind_root_if_changed(false, 1, || {});
        state.bind_root_if_changed(true, 1, || {});
        assert_eq!(state.sent.update_constants(false, 0, &a), 0..4);
        assert_eq!(state.sent.update_constants(false, 1, &a), 0..4);
        assert_eq!(state.sent.update_constants(true, 0, &a), 0..4);
        state.bind_root_if_changed(false, 1, || panic!("same signature rebound"));
        assert_eq!(state.sent.update_constants(false, 0, &b), 1..2);
        assert_eq!(state.sent.update_constants(false, 0, &b), 0..0);

        // An isolated word write invalidates just its parameter.
        state.sent.forget(false, 0);
        assert_eq!(state.sent.update_constants(false, 0, &b), 0..4);
        assert_eq!(state.sent.update_constants(false, 1, &a), 0..0);

        // A graphics signature change leaves the compute arguments intact.
        state.bind_root_if_changed(false, 2, || {});
        assert_eq!(state.sent.update_constants(false, 0, &a), 0..4);
        assert_eq!(state.sent.update_constants(false, 1, &a), 0..4);
        assert_eq!(state.sent.update_constants(true, 0, &b), 1..2);
        state.host_compute_lost();
        state.bind_root_if_changed(true, 1, || {});
        assert_eq!(state.sent.update_constants(true, 0, &b), 0..4);
        assert_eq!(state.sent.update_constants(false, 0, &a), 0..0);

        // Reset and reuse the same list, signatures and values.
        state.reset(std::ptr::null());
        state.bind_root_if_changed(false, 2, || {});
        state.bind_root_if_changed(true, 1, || {});
        assert_eq!(state.sent.update_constants(false, 0, &a), 0..4);
        assert_eq!(state.sent.update_constants(true, 0, &b), 0..4);
    }

    #[test]
    fn root_invalidation_and_constant_span() {
        let a = [1, 2, 3, 4, 5, 6];
        let b = [1, 7, 3, 8, 5, 6];
        assert_eq!(constant_span(None, &a), 0..6);
        assert_eq!(constant_span(Some(&a[..3]), &a), 0..6);
        assert_eq!(constant_span(Some(&a), &a), 0..0);
        assert_eq!(constant_span(Some(&a), &b), 1..4);
    }
    #[test]
    fn changing_constants_reconstruct_every_word() {
        let mut seed = 23u64;
        for len in 1..=64 {
            let mut old = vec![0; len];
            for i in 0..500 {
                let mut new = old.clone();
                for _ in 0..i % 9 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    new[(seed >> 32) as usize % len] = seed as u32;
                }
                let r = constant_span((i % 13 != 0).then_some(old.as_slice()), &new);
                if i % 13 == 0 {
                    assert_eq!(r, 0..len);
                }
                old[r.clone()].copy_from_slice(&new[r]);
                assert_eq!(old, new);
            }
        }
    }
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// Records the expansion of a checked range of whole rectangles.
/// Returns false for a piece address with no live piece at recording time.
///
/// # Safety
/// The list must own writable scratch at `to` for twice `vertex_len` bytes
/// through every submission. A non-piece source must be a checked title buffer.
unsafe fn defer_rect_read(
    list: &HostList,
    from: u64,
    vertex_len: u64,
    to: usize,
    stride: usize,
    elements: RectElements,
) -> bool {
    let (from, piece) = crate::pieces::readable_piece(from, vertex_len, crate::pieces::Reader::Rects);
    if crate::pieces::holds(from, 1) {
        return false;
    }
    let (from, len) = (from as usize, vertex_len as usize);
    list.defer_host_read(from as *const u8, len, move || {
        // Wait for mapping changes before taking the pieces lock.
        let _mapped = crate::watch::title_memory_reading(from, len);
        // SAFETY: the caller checked the doubled size and owns the scratch through submission.
        let dst = unsafe { std::slice::from_raw_parts_mut(to as *mut u8, len * 2) };
        if let Some(piece) = piece {
            // Deferred reads execute serially on the submitting thread. Grow its
            // snapshot outside STATE, then recheck ownership under the copy lock.
            thread_local! {
                static SNAPSHOT: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            let copied = SNAPSHOT.with_borrow_mut(|src| {
                if src.len() < len {
                    // A stale or padded range must not grow the snapshot.
                    piece.with_source(from, len, || Some(()))?;
                    src.resize(len, 0);
                }
                piece.with_source(from, len, || {
                    crate::safecopy::copy_known(from as *const u8, src.as_mut_ptr(), len).then_some(())
                })?;
                // Expansion only needs the snapshot, so release can proceed now.
                crate::primitive::expand_rects(&src[..len], dst, stride, &elements);
                Some(())
            });
            if copied.is_none() {
                dst.fill(0);
                crate::pieces::rects_gone();
            }
            return;
        }
        // SAFETY: the caller checked the title buffer and its mapping is held.
        let src = unsafe { std::slice::from_raw_parts(from as *const u8, len) };
        crate::primitive::expand_rects(src, dst, stride, &elements);
    });
    true
}

/// The scratch (or vertex-range) size `rects * factor * stride`, refusing
/// overflow instead of wrapping: a wrapped size would hand the GPU a tiny
/// buffer for a huge draw.
fn rects_scratch_len(rects: u64, factor: u64, stride: u64) -> Option<u64> {
    rects.checked_mul(factor)?.checked_mul(stride)
}

/// Whether a list can be built from the list before it ([`State::stand`]):
/// the layout, read now, names the same entries in the same order (each
/// its index and class), and the list before holds a record for each. The
/// last is the list's own invariant, and a list that breaks it is built
/// whole: a build from it would read and write records it does not have.
fn names_the_same(entries: &[u32], before: &[u32], records: usize) -> bool {
    const SHAPE: u32 = crate::tablefill::INDEX | 3 << crate::tablefill::CLASS_SHIFT;
    entries.len() == before.len()
        && records == entries.len()
        && entries.iter().zip(before).all(|(e, old)| (e ^ old) & SHAPE == 0)
}

/// Whether the words of the list before, and the places of their entries,
/// are sized as a whole build sizes them for a table of `count` slots (a
/// word and a place for each slot, one of each for an empty table). A build
/// from the list before reads and writes both by an entry's index, so a
/// list whose sizes are others is built whole, as one short of records is.
fn sized_for(count: u32, words: usize, at: usize) -> bool {
    words == count.max(1) as usize && at == words
}

/// Whether the vertex range `[first, first + count)` fits a buffer of `size`
/// bytes at `stride` bytes per vertex. The sum is taken in u64: added in u32,
/// `first + count` wraps, and a wrapped range would hand the GPU a tiny
/// vertex span for a huge draw.
fn vertices_fit(first: u32, count: u32, stride: u64, size: u64) -> bool {
    let last = u64::from(first) + u64::from(count);
    match last.checked_mul(stride) {
        Some(len) => len <= size,
        None => false,
    }
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

impl State {
    fn bind_root_if_changed(&mut self, compute: bool, root: usize, set: impl FnOnce()) {
        if self.host_roots[usize::from(compute)] != root {
            set();
            self.host_roots[usize::from(compute)] = root;
            self.sent.begin(compute);
        }
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        if !std::mem::take(&mut self.recycled_clean) {
            self.clear();
        }
        self.pipeline = pipeline as usize;
    }

    /// Marks this draw state dirty so the next [`Self::reset`] runs a full
    /// [`Self::clear`] instead of skipping it.
    #[inline]
    pub(crate) fn mark_used(&mut self) {
        self.recycled_clean = false;
    }

    /// Clears this state for `SPARE_STATES` reuse and marks it clean so an
    /// untouched [`Self::reset`] avoids a duplicate [`Self::clear`].
    pub(crate) fn clear_for_recycle(&mut self) {
        self.clear();
        self.recycled_clean = true;
    }

    /// What dropping it and taking `State::default()` did, keeping the
    /// containers' capacity (`crate::host::Reuse`): the dynamic slots given
    /// back first, as [`Drop`] does, then each field in the order of its
    /// declaration, the order they were dropped in (what the slots showed,
    /// `held`, the state's place in the order of lists and the root slots'
    /// copies, goes after the slots).
    pub(crate) fn clear(&mut self) {
        use crate::host::Reuse;
        let State {
            hud_radar_group,
            split_bind,
            split_here,
            pipeline,
            heaps,
            graphics,
            compute,
            vertex,
            index,
            targets,
            depth,
            targets_key,
            depth_state,
            targets_noted,
            topology,
            topology_set,
            target_handles,
            depth_handle,
            targets_set,
            target_views,
            depth_view,
            viewports,
            scissors,
            ablate_cut,
            hud_scissors,
            blend,
            stencil,
            depth_bounds,
            quad_mask,
            quad_classed,
            quad_bits,
            prepass,
            binds: _,
            prepass_run,
            prepass_pass,
            prepass_queue,
            prepass_slots,
            prepass_serial,
            prepass_batch_word,
            prepass_round,
            prepass_refused,
            prepass_routed,
            #[cfg(feature = "diagnostics")]
            quad_unused,
            #[cfg(feature = "diagnostics")]
            views,
            host_pipeline,
            host_roots,
            sent: _,
            host_heaps,
            on_host,
            heap_tables,
            dynamic,
            held,
            raw_pins,
            live,
            seen,
            root_uav_slots,
            table_slots,
            persistent,
            built_pool,
            lent,
            singles,
            list_views,
            raw_constants,
            transient_cache,
            tables_gone,
            upload_blocks,
            part,
            scratch,
            memo,
            direct,
            input_vertex,
            input_index,
            input_copies,
            recycled_clean,
        } = self;
        crate::descriptor::release_dynamic(dynamic);
        *hud_radar_group = 0;
        *split_bind = None;
        *split_here = false;
        *pipeline = 0;
        *heaps = [0; 2];
        graphics.reuse();
        compute.reuse();
        *vertex = [VertexView::default(); 32];
        *index = IndexView::default();
        targets.reuse();
        *depth = 0;
        *targets_key = 0;
        *depth_state = 0;
        *targets_noted = None;
        *topology = 0;
        *topology_set = false;
        target_handles.reuse();
        *depth_handle = 0;
        *targets_set = false;
        target_views.reuse();
        *depth_view = None;
        viewports.reuse();
        scissors.reuse();
        *ablate_cut = Cut::Whole;
        hud_scissors.reuse();
        *blend = None;
        *stencil = None;
        *depth_bounds = None;
        *quad_mask = None;
        *quad_classed = None;
        *quad_bits = 0;
        *prepass = PrepassBind::default();
        *prepass_run = (0, 0, 0, 0);
        *prepass_pass = PrepassPass::Both;
        prepass_queue.clear();
        *prepass_slots = None;
        *prepass_serial = 0;
        *prepass_batch_word = None;
        *prepass_round = 0;
        prepass_refused.clear();
        prepass_routed.clear();
        #[cfg(feature = "diagnostics")]
        {
            *quad_unused = false;
        }
        #[cfg(feature = "diagnostics")]
        views.reuse();
        *host_pipeline = 0;
        *host_roots = [0; 2];
        *host_heaps = [0; 2];
        on_host.forget();
        *heap_tables = [(0, [0; 2], 0); 2];
        dynamic.reuse();
        held.reuse();
        raw_pins.fill(0);
        live.end();
        seen.clear();
        root_uav_slots.reuse();
        // (Kept with bounded vectors' room: a list reset forgets them.)
        table_slots.iter_mut().flatten().for_each(SlotTable::forget);
        for (_, mut b) in persistent.drain() {
            b.reuse();
            if built_pool.len() < BUILT_POOL_MOST {
                built_pool.push(b);
            }
        }
        persistent.reuse();
        if let Some(b) = lent.as_mut() {
            b.reuse();
        }
        singles.0 = 0;
        singles.1.reuse();
        list_views.reuse();
        raw_constants.reuse();
        transient_cache.clear();
        *tables_gone = false;
        upload_blocks.reuse();
        *part = 0;
        scratch.clear();
        memo.clear();
        direct.forget();
        *input_vertex = None;
        *input_index = None;
        input_copies.reuse();
        *recycled_clean = false;
    }

    /// The list handed `[at, at + len)` out to the title (`list.rs`,
    /// `allocate_upload`).
    pub(crate) fn upload_block(&mut self, at: u64, len: u64) {
        if len > 0 {
            self.upload_blocks.push(UploadBlock { start: at, len, copy: None });
        }
    }

    /// Whether `address` lies in a block the list handed out.
    fn in_upload_block(&self, address: u64) -> bool {
        self.upload_blocks.iter().any(|b| b.start <= address && address - b.start < b.len)
    }

    /// For a root view at `address` inside a block the list handed out:
    /// the buffer of `list`'s upload memory that holds the block's bytes,
    /// the offset of `address` there, its host GPU address and the bytes
    /// of the block from there on. The bytes are filled when the list is
    /// submitted, once per block and host list.
    fn upload_view(&mut self, list: &HostList, address: u64) -> Option<(ID3D12Resource, u64, u64, u64)> {
        let block = self.upload_blocks.iter_mut().find(|b| b.start <= address && address - b.start < b.len)?;
        if block.copy.is_none() {
            let (buffer, offset, gpu, to) = list.scratch_view(block.len)?;
            list.defer_fill(to, block.start as *const u8, block.len as usize, crate::host::StepFrom::FillUpload);
            block.copy = Some((buffer.to_owned(), offset, gpu));
        }
        let (buffer, offset, gpu) = block.copy.as_ref()?;
        let into = address - block.start;
        #[cfg(feature = "diagnostics")]
        {
            UPLOAD_VIEWS[0].fetch_add(1, Ordering::Relaxed);
            UPLOAD_VIEWS[1].fetch_add(block.len - into, Ordering::Relaxed);
        }
        Some((buffer.clone(), offset + into, gpu + into, block.len - into))
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    fn cache_topology(&mut self, topology: u32) -> bool {
        if self.topology_set && self.topology == topology {
            return false;
        }
        self.topology = topology;
        self.topology_set = true;
        true
    }

    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        if self.cache_topology(topology) {
            emit_topology(&mut self.on_host, list, topology);
        }
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
        // A pipeline set puts its own sample mask back on the four pixels of
        // the quad.
        #[cfg(feature = "diagnostics")]
        if std::mem::take(&mut self.quad_unused) {
            quad_count(QuadN::ResetUnused, 1);
        }
        self.quad_mask = None;
        self.quad_classed = None;
    }

    /// The title's quad sample mask (slot 142, vt+0x470): sixteen bits of
    /// sample enables for each pixel of a 2 x 2 quad, from the low bits up the
    /// pixels at (x even, y even), (x odd, y even), (x even, y odd) and (x odd,
    /// y odd) of the window. In place of the pipeline's sample mask until the
    /// next pipeline set. (The order of the four is inferred from the
    /// hardware's layout of these masks, not read in code.)
    pub(crate) fn set_quad_mask(&mut self, mask: u64) {
        self.quad_mask = Some(mask);
        self.quad_classed = None;
        #[cfg(feature = "diagnostics")]
        {
            quad_count(QuadN::Set, 1);
            if mask != u64::MAX {
                quad_count(QuadN::SetOther, 1);
                self.quad_unused = true;
            }
            quad_value_seen(mask);
        }
    }

    /// What the quad sample mask does to a draw with `p`.
    fn quad_class(&mut self, p: &HostPipeline) -> Quad {
        let Some(mask) = self.quad_mask else {
            return Quad::Whole;
        };
        // The mask and the pipeline's samples and sample mask say it all: kept
        // until the title sets either.
        let key = std::ptr::from_ref(p) as usize;
        if let Some((k, class)) = self.quad_classed
            && k == key
        {
            return class;
        }
        let class = Self::quad_class_of(mask, p);
        self.quad_classed = Some((key, class));
        class
    }

    fn quad_class_of(mask: u64, p: &HostPipeline) -> Quad {
        // Only the target's samples count: bit 0 alone for one sample.
        let all = if p.samples >= 16 { 0xffff } else { (1u32 << p.samples) - 1 };
        let fields = [0, 1, 2, 3].map(|i| (mask >> (16 * i)) as u32 & all);
        if fields.iter().all(|&f| f == p.sample_mask & all) {
            return Quad::Whole;
        }
        let pixels = fields.iter().enumerate().fold(0, |b, (i, &f)| b | u32::from(f != 0) << i);
        Quad::Pixels(pixels, fields.iter().any(|&f| f != 0 && f != all))
    }

    /// Whether a draw with resolved pipeline `p` has a quad sample mask that
    /// enables no pixel and a first stage that stores nothing (skipped without
    /// recording, dropping, or notifying occlusion queries).
    fn is_masked_out(&mut self, p: &HostPipeline) -> bool {
        if self.quad_mask.is_none() {
            return false;
        }
        let out = matches!(self.quad_class(p), Quad::Pixels(0, _))
            && !p.stages.first().is_some_and(|s| s.translated().stores || s.translated().stores_images);
        #[cfg(feature = "diagnostics")]
        if out {
            quad_count(QuadN::Skipped, 1);
            self.quad_used();
        }
        out
    }

    /// Warm fast-path check for [`State::is_masked_out`] without blocking or
    /// queuing a cold pipeline. When `self.pipeline` is still cold, `prepare_for`
    /// and `execute_indirect` re-check `is_masked_out(p)` right after
    /// `host_pipeline` resolves it so masked-out draws never leak into
    /// `quad_pipeline` or draw whole pixels.
    fn masked_out(&mut self) -> bool {
        if self.quad_mask.is_none() {
            return false;
        }
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else {
            return false;
        };
        self.is_masked_out(p)
    }

    /// The host pipeline a draw with `p`, the bound pipeline's, runs with:
    /// its quad mask variant (`crate::pipeline::quad_pipeline`) when the quad
    /// sample mask leaves out pixels of the quad, with their bits for its
    /// pixel stage; `p` itself otherwise, and while the variant is being made
    /// or when it cannot be (drawn whole, as without the mask).
    fn quad_pipeline<'p>(&mut self, p: &'p HostPipeline) -> &'p HostPipeline {
        #[cfg(feature = "diagnostics")]
        if self.quad_mask.is_some() {
            self.quad_used();
        }
        let Quad::Pixels(pixels, _partial) = self.quad_class(p) else {
            return p;
        };
        #[cfg(feature = "diagnostics")]
        {
            quad_count(QuadN::Pixels0 as usize + pixels.count_ones() as usize, 1);
            if _partial {
                quad_count(QuadN::Partial, 1);
            }
        }
        match crate::pipeline::quad_pipeline(self.pipeline as This) {
            // (the same geometry stage, or none, as the draw was checked for)
            Some(v) if v.rects == p.rects && v.mesh == p.mesh => {
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Variant, 1);
                self.quad_bits = pixels;
                v
            }
            _ => {
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Whole, 1);
                p
            }
        }
    }

    /// Diagnostics: a draw used the quad sample mask set last.
    #[cfg(feature = "diagnostics")]
    fn quad_used(&mut self) {
        if std::mem::take(&mut self.quad_unused) {
            quad_count(QuadN::UsedSets, 1);
        }
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        self.heap_tables = Default::default();
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    /// The title binds the view table at `handle` at root parameter `slot`:
    /// the slot takes what describes it (`crate::tablefill`). A table the
    /// thread has just filled is a new table with that fill's layout,
    /// whatever the slot had. With no fill before it, the address the slot
    /// had last is the table it had (the title binds a table again with no
    /// fill only within the list it filled it in) and nothing changes;
    /// another address is a persistent table's or nothing described it,
    /// and a slot nothing described asks again at its next bind (the
    /// persistent tables are read once the title has made them).
    /*dl{*/#[cfg(not(feature = "defer-lists"))] /*}dl*/pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        let slots = &mut self.table_slots[usize::from(compute)];
        let s = slot as usize;
        if slots.len() <= s {
            slots.resize_with(s + 1, SlotTable::default);
        }
        let at = &mut slots[s];
        if let Some(layout) = crate::tablefill::noted(handle) {
            // (Whether the list of the fill before stands: a build from it.)
            at.built.prior = at.built.made;
            (at.table, at.described, at.built.made) = (handle, Described::Transient(layout), false);
        } else if at.table != handle || at.described == Described::None {
            (at.table, at.described, at.built.made) = (handle, crate::tablefill::unfilled(handle), false);
        }
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64, size: u64) {
        set(self.roots(compute), slot, Root::View(address, size));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if roots.len() <= s {
            roots.resize(s + 1, Root::None);
        }
        roots[s].write_words(values, offset as usize);
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        self.input_vertex = None;
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        self.input_vertex = None;
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.input_index = None;
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        if crate::host::host().is_none() {
            return;
        }
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.target_views.clear();
        for &h in handles {
            match crate::descriptor::rtv_record(h) {
                Some(record) => self.target_views.push(record),
                None => once!(
                    handle = format_args!("{h:#x}"),
                    "render target: no recorded view"
                ),
            }
        }
        self.depth_view = crate::descriptor::dsv_record(depth);
        if self.depth_view.is_some_and(|record| crate::resource::depth_and_unordered(record.resource)) {
            crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
        }
        self.targets_viewed(list);
    }

    /// The targets the title set last, set on `list`: host views of the
    /// views its handles named then.
    fn targets_viewed(&mut self, list: &HostList) {
        let Some(host) = crate::host::host() else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        CELLS_READ.with(|c| c.set((0, 0, 0)));
        self.targets_noted = None;
        self.targets.clear();
        // What each slot shows: the views are made once it is known whether the list has them.
        let mut wanted = [(None, None); D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT as usize];
        let mut count = 0;
        let mut want = |texture, desc| {
            if let Some(slot) = wanted.get_mut(count) {
                *slot = (texture, desc);
                count += 1;
            }
        };
        let collect_rr = crate::rr::gbuffer::active();
        let mut gb_slots = if collect_rr { Vec::with_capacity(self.target_views.len()) } else { Vec::new() };
        for record in &self.target_views {
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                if collect_rr {
                    gb_slots.push((0, 0));
                }
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if null.is_some() {
                    want(None, null);
                }
                continue;
            };
            if collect_rr {
                let fmt = record.desc().map_or(0, |d| d.Format.0 as u32);
                gb_slots.push((record.resource as usize, fmt));
            }
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            want(Some(texture), record.desc());
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let mut gb_depth_fmt = 0u32;
        let dsv = self.depth_view.and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            let dd = record.depth_desc();
            gb_depth_fmt = dd.as_ref().map_or(0, |d| d.Format.0 as u32);
            self.depth_state = depth_state(texture, dd.as_ref());
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((Some(texture), dd))
        });
        if collect_rr {
            crate::rr::gbuffer::bound(&gb_slots, self.depth, gb_depth_fmt);
        }
        self.targets_key = self.targets.iter().fold(self.depth as u64, |key, &t| key.rotate_left(17) ^ t as u64) << 2 | 2;
        let wanted = &wanted[..count];
        if !self.on_host.targets(list, wanted, dsv.as_ref()) {
            return;
        }
        let mut rtvs = std::mem::take(&mut self.scratch.rtvs);
        rtvs.clear();
        rtvs.extend(wanted.iter().zip(0..).map(|((texture, desc), slot)| host.rtv(slot, *texture, desc.as_ref())));
        let dsv = dsv.and_then(|(texture, desc)| Some(host.dsv(texture?, desc.as_ref())));
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
        self.scratch.rtvs = rtvs;
    }

    /// The bound targets for a zone's name (`crate::cardzones`): the size
    /// of the first one's texture (the depth texture's with none), and how
    /// many there are.
    fn targets_name(&self) -> std::borrow::Cow<'static, str> {
        let first = self.targets.first().copied().or((self.depth != 0).then_some(self.depth));
        let Some(texture) = first.and_then(|t| crate::resource::host_resource(t as crate::object::This)) else {
            return "draws, no target".into();
        };
        // SAFETY: a live host texture.
        let desc = unsafe { texture.GetDesc() };
        let depth = if self.depth != 0 { " and depth" } else { "" };
        match self.targets.len() {
            0 => format!("draws {}x{}, depth only", desc.Width, desc.Height).into(),
            1 => format!("draws {}x{}, 1 target{depth}", desc.Width, desc.Height).into(),
            n => format!("draws {}x{}, {n} targets{depth}", desc.Width, desc.Height).into(),
        }
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    fn cache_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) -> bool {
        if !self.viewports.is_empty() && viewports_eq(&self.viewports, viewports) {
            return false;
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        true
    }

    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        if self.cache_viewports(viewports) {
            crate::draw::viewports(&mut self.on_host, list, viewports);
        }
    }

    fn cache_scissors(&mut self, rects: &[RECT]) -> bool {
        if !self.scissors.is_empty() && rects_eq(&self.scissors, rects) {
            return false;
        }
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        true
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        if self.cache_scissors(rects) {
            crate::draw::scissors(&mut self.on_host, list, rects);
        }
    }

    fn cache_blend_factor(&mut self, factor: Option<&[f32; 4]>) -> bool {
        if let (Some(prev), Some(next)) = (self.blend, factor)
            && f32_array_eq(&prev, next)
        {
            return false;
        }
        self.blend = factor.copied();
        true
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        if self.cache_blend_factor(factor) {
            crate::draw::blend_factor(&mut self.on_host, list, factor);
        }
    }

    fn cache_stencil_ref(&mut self, reference: u32) -> bool {
        if self.stencil == Some(reference) {
            return false;
        }
        self.stencil = Some(reference);
        true
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        if self.cache_stencil_ref(reference) {
            crate::draw::stencil_ref(&mut self.on_host, list, reference);
        }
    }

    fn cache_depth_bounds(&mut self, min: f32, max: f32) -> bool {
        if let Some(prev) = self.depth_bounds
            && f32_array_eq(&prev, &[min, max])
        {
            return false;
        }
        self.depth_bounds = Some([min, max]);
        true
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        if self.cache_depth_bounds(min, max) {
            crate::draw::depth_bounds(&mut self.on_host, list, min, max);
        }
    }

    /// Work of the layer's recorded on the host list set its own compute root signature and
    /// pipeline (`crate::rt`): the next dispatch sets the title's again.
    pub(crate) fn host_compute_lost(&mut self) {
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        self.on_host.compute_lost();
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the lists that name
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list has run or is reset.
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.mark_used();
        crate::cardzones::own(list, crate::cardzones::START);
        self.part += 1;
        for block in &mut self.upload_blocks {
            block.copy = None;
        }
        self.set_again(list);
    }

    /// Something not of ours recorded into `list` and left it in a state of
    /// its own (NGX, `crate::dlss`): as for a new list ([`Self::replay`]),
    /// the next draw or dispatch sets the heaps, root signatures and
    /// pipeline, and the fixed-function state the title set is set again.
    pub(crate) fn after_foreign(&mut self, list: &HostList) {
        self.set_again(list);
    }

    fn set_again(&mut self, list: &HostList) {
        crate::statesets::event(list, crate::statesets::Event::SetAgain);
        self.on_host.lost();
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.input_vertex = None;
        self.input_index = None;
        // A compute list of the host's (`crate::queues::async_compute`) takes none of the
        // graphics stages' state: targets, topology, viewports, scissors, blend, stencil.
        if list.compute() {
            return;
        }
        if self.targets_set {
            self.targets_viewed(list);
        } else {
            // The title set none: none of ours stays set (the depth target
            // of the pass that draws a twin into its depth plane).
            if self.on_host.targets(list, &[], None) {
                // SAFETY: an open list.
                unsafe { list.list.OMSetRenderTargets(0, None, false, None) };
            }
        }
        if self.topology_set {
            emit_topology(&mut self.on_host, list, self.topology);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(&mut self.on_host, list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            crate::draw::scissors(&mut self.on_host, list, &self.scissors);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(&mut self.on_host, list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(&mut self.on_host, list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(&mut self.on_host, list, min, max);
        }
    }

    /// Read the final stage list, including any unsigned twin, raw-view conversion,
    /// short-table padding, split mesh or probe override. The CPU arrays belong to
    /// this bind until the next table_lists call, including after chunk relocation.
    fn stage_word(&self, compute: bool, slot: u8, dword: u32) -> Option<u32> {
        let p = self.scratch.starts.iter().find(|p| p.slot == slot)?;
        let k = (dword / 8) as usize;
        if k >= p.len {
            return None;
        }
        match p.source {
            Source::Table(at) => self.built_ref(compute, at).words.get(k).copied(),
            Source::Own(start) => self.scratch.words.get(start + k).copied(),
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table: outside the bound heaps, read as 0"
                    );
                    0
                }
            },
            (Some(c @ (Root::Constants(_) | Root::Short { .. } | Root::Four(_))), RootType::Constants) => {
                c.words().get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "root argument: a shader reads one the title did not set, it reads 0"
                );
                0
            }
        }
    }

    /// The title address of the ray-tracing structure the view at dword `dword` of the
    /// descriptor table of root parameter `slot` names (`crate::bvh::structure_view`).
    fn structure_view_address(&self, compute: bool, slot: u8, dword: u32) -> Option<u64> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        crate::descriptor::view(table + u64::from(dword) * 4).as_ref().and_then(crate::bvh::structure_view)
    }

    /// A user-data dword the host computes for a translated shader
    /// (`larp_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use larp_shader::emit::{
            REFLECTION_FRAME, REFLECTION_LAYER_SIZE, REFLECTION_OPAQUE_SIZE, REFLECTION_RATES, USER_GROUP_BASE,
            USER_MEMORY_BASE, USER_QUAD_MASK, USER_REFLECTIONS, USER_VIEW_ADDRESS, USER_VIEW_BIAS, USER_ZERO,
        };
        // Set between the parts of a large dispatch (`group_base`).
        if kind == USER_GROUP_BASE {
            return 0;
        }
        // A mesh prepass's record base and limit ([`State::dispatch_mesh`]).
        if kind == larp_shader::emit::USER_PREPASS_BASE {
            return self.prepass.base;
        }
        if kind == larp_shader::emit::USER_PREPASS_LIMIT {
            return self.prepass.limit;
        }
        // Added to the row of every other user-data read (`USER_ZERO`).
        if kind == USER_ZERO {
            return 0;
        }
        // The pixels of the quad the draw enables ([`State::quad_pipeline`]).
        if kind == USER_QUAD_MASK {
            return self.quad_bits;
        }
        // The reflections' rates and sizes (`LARP_REFLECTION_QUALITY`).
        if kind == USER_REFLECTIONS {
            return match dword {
                REFLECTION_FRAME => crate::reflections::frame(),
                REFLECTION_RATES => crate::reflections::rates(),
                REFLECTION_OPAQUE_SIZE => self.reflection_size(true),
                REFLECTION_LAYER_SIZE => self.reflection_size(false),
                _ => 0,
            };
        }
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == USER_VIEW_BIAS {
            // ([`view_bias`]; a bind takes it with the list's memo,
            // `State::bind`.)
            return view_bias(self.roots_ref(compute), &self.upload_blocks, slot, |a| {
                crate::descriptor::host::find_in_list(a, 1)
            });
        }
        if kind.wrapping_sub(larp_shader::emit::sites::USER_RTAS) < u32::from(larp_shader::emit::sites::RTAS_VIEWS) {
            // The host structure view a ray query traces (`bind` binds it); the shader
            // does not read the dword.
            return 0;
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "host value: a shader reads one this build does not know, it reads 0");
            return 0;
        }
        // The title address of the buffer view at that dword of the table,
        // or of the ray-tracing structure a view names (the passes that walk
        // structures read the view's address dwords as numbers).
        let view = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        };
        let address = view
            .as_ref()
            .and_then(|view| {
                crate::descriptor::host::buffer_range(view)
                    .map(|range| range.0)
                    .or_else(|| crate::bvh::structure_view(view))
            })
            .unwrap_or(0);
        if address == 0 {
            once!(slot, dword, view = ?view, "buffer view address: a shader takes it of a view that is not there, it reads 0");
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    fn memory_ready(
        &mut self,
        list: &HostList,
        compute: bool,
        writes: bool,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let mut addresses = std::mem::take(&mut self.scratch.addresses);
        let mut constants = std::mem::take(&mut self.scratch.constants);
        addresses.clear();
        constants.clear();
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address, _) => addresses.push(*address),
                Root::Constants(_) | Root::Short { .. } | Root::Four(_) => constants.extend_from_slice(root.words()),
                _ => {}
            }
        }
        let ready = crate::memory::ready(list, heap, &addresses, &constants, writes);
        self.scratch.addresses = addresses;
        self.scratch.constants = constants;
        ready
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// The host pipeline a draw/dispatch runs with under `LARP_SPEC` (DC-SPEC-1):
    /// the specialization variant of the selected program when its proven
    /// invariants still hold (the guard reads the title's bound root words) and
    /// the variant is made; `p` itself otherwise — while learning, while the
    /// variant compiles off the frame, and the moment an input changes (the
    /// variant is poisoned). A pipeline that does not bind the selected program
    /// is out of the mechanism's population and returns `p` uncounted.
    fn spec_select<'p>(&mut self, p: &'p HostPipeline) -> &'p HostPipeline {
        if !crate::spec::picked() {
            return p;
        }
        let this = self.pipeline as usize;
        let Some((idx, stage, program)) = p.stages.iter().enumerate().find_map(|(i, s)| Some((i, s, crate::spec::listed(&s.shader.hash)?))) else {
            return p;
        };
        // A pixel program with an active quad sample mask keeps its quad-mask
        // variant (the spec variant is built from the general base and would drop
        // the mask). Excluded by that mechanism, named and counted.
        if stage.shader.stage == "pixel" && self.quad_mask.is_some() {
            crate::spec::excluded_quad(program);
            return p;
        }
        let compute = p.compute;
        let t = stage.translated();
        let read = |slot: u8, dword: u32| self.user_value(compute, slot, RootType::Constants, dword);
        match crate::spec::step(this, idx, program, &stage.shader, &t.host.user_data, read) {
            Some(v) => v,
            None => p,
        }
    }

    /// The host pipeline a mesh dispatch runs with under `LARP_MESH_REPACK=variant`
    /// (GPU-RECOMPILE-2 route 1): the mesh program's 64/64 variant when the meshlet records its
    /// layout names (a descriptor table root's entry) all fit 64/64 (`mesh_repack::select`);
    /// `p` otherwise. Off: `p`, nothing read.
    fn decl64_select<'p>(&mut self, p: &'p HostPipeline) -> &'p HostPipeline {
        if !crate::mesh_repack::variant_on() || !p.mesh {
            return p;
        }
        let Some((idx, stage)) = p.stages.iter().enumerate().find(|(_, s)| s.shader.stage == "mesh") else {
            return p;
        };
        let shift = stage
            .translated()
            .host
            .user_data
            .iter()
            .find(|u| u.index == crate::mesh_repack::SPLIT_SHIFT_DWORD)
            .map(|u| self.user_value(false, u.slot, u.root, u.dword));
        let roots = self.roots_ref(false);
        let resolve = |root: u32, entry: u32| -> Option<(u64, u64)> {
            match roots.get(root as usize)? {
                Root::Table(t) => {
                    let view = crate::descriptor::view(*t + u64::from(entry) * 32)?;
                    crate::descriptor::host::buffer_range(&view)
                }
                _ => None,
            }
        };
        crate::mesh_repack::select(self.pipeline as usize, idx, &stage.shader, shift, resolve).unwrap_or(p)
    }

    /// The host pipeline a mesh dispatch runs with under `LARP_MESH_REPACK=split|split-loop`
    /// (GPU-RECOMPILE-3 route 1): the program's split form, with `self.split_bind` set to the cut
    /// record buffer its table entry is bound to (`mesh_repack::split_select`); `p` otherwise.
    /// Off: `p`, nothing read.
    fn split_choose<'p>(&mut self, p: &'p HostPipeline) -> &'p HostPipeline {
        self.split_bind = None;
        if !crate::mesh_repack::split_on() || !p.mesh {
            return p;
        }
        let Some((idx, stage)) = p.stages.iter().enumerate().find(|(_, s)| s.shader.stage == "mesh") else {
            return p;
        };
        let t = stage.translated();
        let shift = t
            .host
            .user_data
            .iter()
            .find(|u| u.index == crate::mesh_repack::SPLIT_SHIFT_DWORD)
            .map(|u| self.user_value(false, u.slot, u.root, u.dword));
        let roots = self.roots_ref(false);
        let resolve = |root: u32, entry: u32| -> Option<(u64, u64)> {
            match roots.get(root as usize)? {
                Root::Table(t) => {
                    let view = crate::descriptor::view(*t + u64::from(entry) * 32)?;
                    crate::descriptor::host::buffer_range(&view)
                }
                _ => None,
            }
        };
        match crate::mesh_repack::split_select(self.pipeline as usize, idx, &stage.shader, shift, resolve) {
            Some((hp, bind)) => {
                self.split_bind = Some(bind);
                hp
            }
            None => p,
        }
    }

    /// Brings the host list up to date for a draw.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> Prepare {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> Prepare {
        // A split binding stands for the one mesh draw that chose it (`split_choose`).
        self.split_bind = None;
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return Prepare::Dropped;
        }
        // `LARP_AMORTIZE`: the draw is not recorded (the caller counts it as a drop, as for the line above).
        if self.amortized(list, false) {
            return Prepare::Dropped;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return Prepare::Dropped;
        };
        // Re-check quad mask immediately after cold resolution to preserve exact
        // warm/cold parity with the pre-check in `draw`/`draw_indexed`/`dispatch_mesh`
        // (mesh pipelines normally carry no quad mask).
        if self.is_masked_out(p) {
            return Prepare::MaskedOut;
        }
        if p.compute || p.mesh != mesh {
            once!(mesh, "draw: a draw or mesh dispatch with another kind of pipeline is dropped");
            return Prepare::Dropped;
        }
        if indexed && !mesh && self.topology == RECTANGLES && !p.rects {
            // Indexed rectangles are drawn by the rectangle geometry stage
            // alone (nothing expands them on the CPU); reject before binding
            // or marking targets written.
            once!("rectangles: indexed ones not drawn");
            return Prepare::Dropped;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("rectangle pipeline: drawn with another topology");
        }
        let drawn = self.quad_pipeline(p);
        if let Some(second) = crate::formalt::of(self.pipeline as usize, p, drawn) {
            return self.prepare_bound(list, second, indexed);
        }
        let p = self.spec_select(drawn);
        let p = if mesh { self.decl64_select(p) } else { p };
        let p = if mesh { self.split_choose(p) } else { p };
        self.prepare_bound(list, p, indexed)
    }

    fn prepare_bound(&mut self, list: &HostList, p: &HostPipeline, indexed: bool) -> Prepare {
        if !self.bind(list, p, false) {
            return Prepare::Dropped;
        }
        if !self.input_buffers(list, p.slots, indexed) {
            return Prepare::Dropped;
        }
        self.targets_used(list);
        #[cfg(feature = "diagnostics")]
        if crate::copystat::deep_checks() {
            use std::hash::{Hash, Hasher};
            let mut key = std::collections::hash_map::DefaultHasher::new();
            (&self.target_handles, self.depth_handle).hash(&mut key);
            crate::barriers::drawn(list, key.finish());
        }
        if crate::ablate::on() {
            self.ablate_clip(list);
        }
        Prepare::Ready
    }

    /// `LARP_ABLATE` (measuring): an empty clip rectangle for a draw of the group that is clipped
    /// now, the title's own again for the next draw that is not.
    fn ablate_clip(&mut self, list: &HostList) {
        let now = crate::ablate::takes(crate::pipeline::hashes(self.pipeline as This));
        if now.clips() {
            scissors(&mut self.on_host, list, &[RECT::default()]);
        } else if self.ablate_cut.clips() && !self.scissors.is_empty() {
            scissors(&mut self.on_host, list, &self.scissors);
        }
        self.ablate_cut = now;
    }

    /// `LARP_ABLATE`: what becomes of a draw or dispatch of the title's pipeline now, before it is bound.
    fn ablate_now(&self) -> Cut {
        if crate::ablate::on() { crate::ablate::cut_now(crate::pipeline::hashes(self.pipeline as This)) } else { Cut::Whole }
    }

    /// Binds for a mesh dispatch of pipeline `p` (`LARP_MESH_PREPASS`,
    /// `crate::pipeline::prepass_pipelines`; ported from `vfrcp/Larp-vfrcp` `d66754e0` and
    /// `4dc383f5`, GPL-3.0-or-later): its compute form bound with the draw's graphics state,
    /// `run` (the dispatch of the same groups), a wait for its records, and the pipeline with
    /// the thin mesh form bound in `p`'s place. Falls back to [`State::prepare_for`] otherwise.
    fn prepare_mesh(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        groups: Option<u32>,
        run: impl Fn(&HostList),
    ) -> Prepare {
        self.split_bind = None;
        // The bounded experiment uses only its routed held indirect commands.
        // Unadmitted and direct work must never reach the old global arena.
        if crate::prepass_recovery::on() {
            return self.prepare_for(list, false, true);
        }
        match self.prepass_pass {
            PrepassPass::Both => {}
            PrepassPass::Admit => return Prepare::Ready,
            // A held run's first pass: the compute form alone, its binding queued.
            PrepassPass::Compute => {
                let bound = if self.amortized(list, false) || self.is_masked_out(p) {
                    None
                } else {
                    self.prepass_compute(list, p, groups, run)
                };
                self.prepass_queue.push_back(bound);
                return Prepare::Dropped;
            }
            // Its second: the thin draw of the compute form the first pass ran, if it ran.
            PrepassPass::Thin => {
                if let Some(bind) = self.prepass_queue.pop_front().flatten()
                    && let Some((_, thin, _)) = crate::pipeline::prepass_pipelines(self.pipeline as This)
                {
                    if self.amortized(list, false) {
                        return Prepare::Dropped;
                    }
                    if self.is_masked_out(p) {
                        return Prepare::MaskedOut;
                    }
                    self.prepass = bind;
                    crate::formalt::passed_by(self.pipeline as usize, p);
                    return self.prepare_bound(list, thin, false);
                }
                return self.prepare_for(list, false, true);
            }
        }
        if let Some((cs, thin, forms)) = crate::pipeline::prepass_pipelines(self.pipeline as This)
            && prepass_fits(groups)
            && !matches!(self.quad_class(p), Quad::Pixels(..))
            && let Some((gpu, bytes)) = prepass_buffer()
        {
            if self.amortized(list, false) {
                return Prepare::Dropped;
            }
            if self.is_masked_out(p) {
                return Prepare::MaskedOut;
            }
            if let Some((base, limit, wait)) = prepass_records(None, groups, bytes) {
                self.prepass = PrepassBind { base, limit, gpu, title_graphics: true };
                if wait {
                    crate::barriers::wait(list, crate::barriers::Wait::PrepassBefore);
                }
                let bound = self.bind(list, cs, true);
                self.prepass.title_graphics = false;
                if bound {
                    let (id, binds, barriers) = (list.id(), self.binds, list.barriers_noted());
                    let (last_id, last_binds, last_barriers, length) = self.prepass_run;
                    let length = if id == last_id && binds == last_binds + 1 && barriers == last_barriers {
                        length + 1
                    } else {
                        PREPASSED[5].fetch_add(1, Ordering::Relaxed);
                        1
                    };
                    PREPASSED[6].fetch_max(length, Ordering::Relaxed);
                    run(list);
                    crate::barriers::wait(list, crate::barriers::Wait::PrepassAfter);
                    if crate::cullcount::on() {
                        self.cull_count(list, forms, &run);
                    }
                    PREPASSED[0].fetch_add(1, Ordering::Relaxed);
                    if groups.is_none() {
                        PREPASSED[2].fetch_add(1, Ordering::Relaxed);
                    }
                    crate::formalt::passed_by(self.pipeline as usize, p);
                    let drawn = self.prepare_bound(list, thin, false);
                    self.prepass_run = (id, self.binds, list.barriers_noted(), length);
                    return drawn;
                }
                once!("mesh prepass: its compute form could not be bound, the draw runs as before");
                PREPASSED[1].fetch_add(1, Ordering::Relaxed);
                self.set_again(list);
            }
        }
        self.prepare_for(list, false, true)
    }

    /// Record the admission kernel and compute form for one bounded indirect
    /// command. No geometry is drawn here; the thin pass executes exactly one
    /// of its routed records. A failed admission/bind leaves no route, so the
    /// thin pass uses the unmodified original indirect command.
    fn bounded_mesh_admit(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        serial: u32,
        arguments: u64,
        count: Option<u64>,
        src: (&ID3D12Resource, u64),
        count_src: Option<(&ID3D12Resource, u64)>,
    ) {
        let Some((_, _, forms)) = crate::pipeline::prepass_pipelines(self.pipeline as This) else { return };
        let group_pages = forms.layout.group_pages();
        if !matches!(self.quad_class(p), Quad::Whole)
            || !crate::prepass_recovery::group_pages_valid(group_pages)
            || serial >= PREPASS_RUN_DRAWS
            || list.compute()
        {
            return;
        }
        let Some(batch_word) = self.prepass_batch_word else {
            crate::prepass_recovery::UNROUTED.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let Some(arena) = list.prepass_arena() else { return };
        let Some(limit) = prepass_ring(crate::prepass_recovery::ARENA_BYTES) else { return };
        let Some(page_budget) = crate::prepass_recovery::batch_page_budget(limit) else { return };
        let batch_word = batch_word | u32::from(self.prepass_round) << 16;
        let Some((buffer, offset)) = crate::indirect::route_mesh(list, src, count_src, group_pages, page_budget, batch_word) else { return };
        // The route kernel bound a different compute root and pipeline.
        self.host_compute_lost();
        let binding = PrepassBind {
            base: serial,
            limit,
            gpu: unsafe { arena.GetGPUVirtualAddress() },
            title_graphics: false,
        };
        self.prepass_routed.insert(serial, RoutedMesh {
            binding,
            computed: false,
            pipeline: self.pipeline,
            arguments,
            count,
            buffer,
            offset,
        });
    }

    fn bounded_mesh_compute(
        &mut self,
        list: &HostList,
        serial: u32,
        arguments: u64,
        count: Option<u64>,
        signature: &ID3D12CommandSignature,
    ) {
        let Some(mut route) = self.prepass_routed.remove(&serial) else { return };
        if route.pipeline != self.pipeline || route.arguments != arguments || route.count != count {
            return;
        }
        let Some((cs, _, _)) = crate::pipeline::prepass_pipelines(self.pipeline as This) else { return };
        self.prepass = PrepassBind { title_graphics: true, ..route.binding };
        let bound = self.bind(list, cs, true);
        self.prepass.title_graphics = false;
        if !bound {
            self.set_again(list);
            return;
        }
        // The source is not executed here: the routed fast record is at offset.
        // The admission pass's wait orders its write before ExecuteIndirect.
        list.noted(crate::emptylists::WORK);
        unsafe { list.list.ExecuteIndirect(signature, 1, &route.buffer, route.offset, None, 0) };
        route.computed = true;
        self.prepass_routed.insert(serial, route);
        PREPASSED[0].fetch_add(1, Ordering::Relaxed);
        PREPASSED[2].fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn prepass_compute_phase(&self) -> bool {
        // (the second round's thin pass draws again what the first already counted)
        matches!(self.prepass_pass, PrepassPass::Admit | PrepassPass::Compute) || self.prepass_round > 0
    }

    /// A held run's compute pass for one mesh dispatch ([`PrepassPass::Compute`]): its compute
    /// form bound with the draw's graphics state and `run`; what it bound, or `None` where it
    /// could not run (the dispatch then draws as before in the thin pass).
    fn prepass_compute(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        groups: Option<u32>,
        run: impl Fn(&HostList),
    ) -> Option<PrepassBind> {
        let (cs, _, forms) = crate::pipeline::prepass_pipelines(self.pipeline as This)?;
        if !prepass_fits(groups) || matches!(self.quad_class(p), Quad::Pixels(..)) {
            return None;
        }
        let (gpu, bytes) = prepass_buffer()?;
        let slot = self.prepass_slots.map(|(first, taken)| first + taken);
        let (base, limit, wait) = prepass_records(slot, groups, bytes)?;
        if let Some((_, taken)) = &mut self.prepass_slots {
            *taken += 1;
        }
        self.prepass = PrepassBind { base, limit, gpu, title_graphics: true };
        if wait {
            crate::barriers::wait(list, crate::barriers::Wait::PrepassBefore);
        }
        let bound = self.bind(list, cs, true);
        self.prepass.title_graphics = false;
        if !bound {
            once!("mesh prepass: its compute form could not be bound, the draw runs as before");
            PREPASSED[1].fetch_add(1, Ordering::Relaxed);
            self.set_again(list);
            return None;
        }
        run(list);
        if crate::cullcount::on() {
            crate::barriers::wait(list, crate::barriers::Wait::PrepassAfter);
            self.cull_count(list, forms, &run);
        }
        PREPASSED[0].fetch_add(1, Ordering::Relaxed);
        if groups.is_none() {
            PREPASSED[2].fetch_add(1, Ordering::Relaxed);
        }
        Some(self.prepass)
    }

    /// `LARP_MESH_PREPASS_CULL=count` (`crate::cullcount`): counts the triangles of the draw whose
    /// compute form was just recorded (`self.prepass`) and waited for; `run` its groups again.
    fn cull_count(&mut self, list: &HostList, forms: &crate::pipeline::PrepassForms, run: impl Fn(&HostList)) {
        let Some((raster, samples)) = crate::pipeline::raster_of(self.pipeline as This) else { return };
        let program = crate::cullcount::program(&forms.hash);
        let params =
            crate::cullcount::Params::of(self.prepass.base, program, &forms.layout, &raster, samples, &self.viewports, &self.scissors);
        if let Some(params) = params {
            crate::cullcount::draw(list, &params, self.prepass.gpu, || run(list));
            self.set_again(list);
        }
    }

    /// The pass of a held run of mesh prepasses (`crate::list::thin`): set before each of its
    /// two passes, [`PrepassPass::Both`] after; with the second, the wait for the first's
    /// records. The queue is left empty.
    /// The round of a bounded batch (`crate::list::thin::flush_run`): 1 for the batch of what
    /// the first round refused; [`PrepassPass::Both`] sets it back to 0.
    pub(crate) fn set_prepass_round(&mut self, round: u8) {
        self.prepass_round = round;
    }

    pub(crate) fn set_prepass_pass(&mut self, list: &HostList, pass: PrepassPass) {
        if pass == PrepassPass::Thin {
            crate::barriers::wait(list, crate::barriers::Wait::PrepassAfter);
            PREPASSED[5].fetch_add(1, Ordering::Relaxed);
            let n = if crate::prepass_recovery::on() { self.prepass_routed.len() } else { self.prepass_queue.len() };
            PREPASSED[6].fetch_max(n as u64, Ordering::Relaxed);
        }
        if crate::prepass_recovery::on() {
            self.prepass_serial = 0;
            if matches!(pass, PrepassPass::Admit | PrepassPass::Both) {
                self.prepass_routed.clear();
            }
            if pass == PrepassPass::Admit {
                self.prepass_batch_word = list.next_prepass_batch_word();
                // All consumers of the previous batch in this recording
                // finish before any new batch writes its arena.
                crate::barriers::wait(list, crate::barriers::Wait::PrepassBefore);
            } else if pass == PrepassPass::Both {
                self.prepass_batch_word = None;
                self.prepass_round = 0;
                self.prepass_refused.clear();
            }
            if pass == PrepassPass::Compute {
                // Every routed argument is now immutable until the list retires.
                crate::barriers::wait(list, crate::barriers::Wait::ClampAfter);
            }
            self.prepass_slots = None;
        } else {
            self.prepass_slots = (pass == PrepassPass::Compute)
                .then(|| (PREPASS_SLOT.fetch_add(u64::from(PREPASS_RUN_DRAWS), Ordering::Relaxed), 0));
        }
        if pass == PrepassPass::Both && !self.prepass_queue.is_empty() {
            once!("mesh prepass: a held run's passes did not meet (its draws after the first ran as before)");
            self.prepass_queue.clear();
        }
        self.prepass_pass = pass;
        self.set_again(list);
    }

    /// The title pipeline bound now (as the list's calls so far set it).
    pub(crate) fn current_pipeline(&self) -> This {
        self.pipeline as This
    }

    /// The vertex buffers the pipeline's input layout reads (`slots`) and,
    /// for an indexed draw, the index buffer, on the host list, each brought
    /// up to date when the list is submitted. Recorded where the title set
    /// them anew or what a recording rests on moved ([`InputKey`]); a draw
    /// that finds both as recorded notes its use of the copies and records
    /// nothing. False if the index buffer has no host copy (the draw is
    /// dropped).
    fn input_buffers(&mut self, list: &HostList, slots: u32, indexed: bool) -> bool {
        // Before the finds: a change they do not see moves the count after.
        let at = (list.refresh_key(), crate::descriptor::stage::seq(), crate::frame::current());
        let vertex_key = (at.0, at.1, at.2, slots);
        let index_key = (at.0, at.1, at.2, 0);
        let vertex_stands = self.input_vertex == Some(vertex_key);
        let index_stands = !indexed || self.input_index == Some(index_key);
        // What stands: its copies' use noted.
        for (index, shadow, address, len) in &self.input_copies {
            let (stands, who) = if *index { (indexed && index_stands, Who::Index) } else { (vertex_stands, Who::Vertex) };
            if stands {
                shadow.used_by(list, *address, *len, Ask::sized(who, *len));
            }
        }
        #[cfg(feature = "diagnostics")]
        INPUT_SETS[usize::from(vertex_stands && index_stands)].fetch_add(1, Ordering::Relaxed);
        if !vertex_stands {
            self.input_vertex = None;
            self.input_copies.retain(|c| c.0);
            // Whether every slot the layout reads got its host copy (one
            // without is asked again by the next draw).
            let mut whole = true;
            let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
            let mut count = 0;
            for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
                if slots & 1 << slot == 0 {
                    continue;
                }
                count = slot + 1;
                if v.address == 0 || v.size == 0 {
                    continue;
                }
                let Some(shadow) = self.memo.find(v.address, u64::from(v.size), Asker::Vertex) else {
                    whole = false;
                    continue;
                };
                shadow.refresh(list, v.address, u64::from(v.size), Ask::sized(Who::Vertex, u64::from(v.size)));
                *view = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: v.size,
                    StrideInBytes: v.stride,
                };
                self.input_copies.push((false, shadow, v.address, u64::from(v.size)));
            }
            if count > 0 {
                // SAFETY: an open list; the views name live host buffers.
                unsafe { self.on_host.vertex_buffers(list, 0, &views[..count]) };
            }
            if whole {
                self.input_vertex = Some(vertex_key);
            }
        }
        if !index_stands {
            self.input_index = None;
            self.input_copies.retain(|c| !c.0);
            let v = self.index;
            let Some(shadow) = self.memo.find(v.address, u64::from(v.size), Asker::Index) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size), Ask::sized(Who::Index, u64::from(v.size)));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { self.on_host.index_buffer(list, &view) };
            self.input_copies.push((true, shadow, v.address, u64::from(v.size)));
            self.input_index = Some(index_key);
        }
        true
    }

    /// The render targets and the depth texture noted as the draw uses
    /// them (`HostList::uses`: the title's barriers have them in the
    /// layouts it needs), unless the list's last uses are as the last note
    /// of these targets left them.
    fn targets_used(&mut self, list: &HostList) {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        const RENDER_TARGET: u32 = 0x4;
        let depth_state = if self.depth == 0 { 0 } else { self.depth_state };
        if self.targets_noted == Some((list.uses_key(), depth_state)) {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::TARGETS_SKIPPED, 1);
                self.check_targets(list, RENDER_TARGET, depth_state);
            }
            return;
        }
        for &t in &self.targets {
            crate::list::uses(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            crate::list::uses(list, self.depth as This, depth_state);
        }
        self.targets_noted = Some((list.uses_key(), depth_state));
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::TARGETS_NOTED, 1);
    }

    /// Diagnostics builds, at skipped notes: each target and the
    /// depth texture looked up in the list's last uses; one whose last use
    /// is another than the draw's counted, the first 16 said.
    #[cfg(feature = "diagnostics")]
    fn check_targets(&self, list: &HostList, target_state: u32, depth_state: u32) {
        use crate::descriptor::host::drawstat;
        let wanted = self
            .targets
            .iter()
            .map(|&t| (t, target_state))
            .chain((self.depth != 0).then_some((self.depth, depth_state)));
        for (t, state) in wanted {
            let Some(copy) = crate::resource::host_copy_made(t as This) else { continue };
            drawstat::add(drawstat::TARGETS_COMPARED, 1);
            let want = crate::host::use_class(crate::host::legal_for(copy.flags(), state));
            let found = list.last_use(&copy);
            if found == Some(want) {
                continue;
            }
            drawstat::add(drawstat::TARGETS_DIFFERENT, 1);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::warn!(
                    texture = format_args!("{t:#x}"),
                    wanted = format_args!("{want:#x}"),
                    found = ?found,
                    key = ?list.uses_key(),
                    "bind path check: a draw skipped the note of its targets with a target last used otherwise (the \
                     first 16 are said)"
                );
            }
        }
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        list.noted(crate::emptylists::WORK);
        let _zone = larp_tracy::zone_fine!("draw: bind (pipeline, roots, tables)");
        self.binds += 1;
        // Scope thread-local weak shadow lookups (`descriptor::host::find_in_list`)
        // to this list while binding this draw/dispatch (zero TLS traffic when off).
        let _memo = crate::descriptor::host::copy_memo()
            .then(|| crate::descriptor::host::memo_scope(std::ptr::from_ref(list) as usize));
        // The pass that gave a depth plane what shaders wrote to its twin
        // (`HostList::twin_out`) left the list with state of its own.
        if list.pass_state_left() {
            self.set_again(list);
        }
        if compute || crate::cardzones::draws_by_pipeline() {
            crate::cardzones::mark(list, p.pso.as_raw() as u64, || crate::cardzones::pipeline(p));
        } else {
            crate::cardzones::mark(list, self.targets_key | 2, || self.targets_name());
        }
        if compute && crate::host::ballast::programs() {
            p.stages.iter().for_each(|stage| crate::host::ballast::dispatched(list, &stage.shader.hash));
        }
        let l = &list.list;
        CAST_USE.with_borrow_mut(CastUse::clear);
        #[cfg(feature = "diagnostics")]
        self.watch_picks(p, compute);
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        if self.host_heaps != self.heaps {
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut n = 0usize;
            for &h in &self.heaps {
                if h != 0
                    && let Some(host_heap) = crate::descriptor::heap(h as This).host()
                {
                    list.keep(&host_heap.heap);
                    if n < heaps.len() {
                        heaps[n] = Some(host_heap.heap.clone());
                        n += 1;
                    }
                }
            }
            // SAFETY: an open list and shader-visible heaps.
            unsafe { l.SetDescriptorHeaps(&heaps[..n]) };
            self.on_host.heaps(list, compute, heaps.each_ref().map(|h| h.as_ref().map_or(0, |h| h.as_raw() as usize)));
            self.host_heaps = self.heaps;
            self.host_roots = [0; 2];
        }
        let root = p.root.as_raw() as usize;
        let had = self.host_roots[usize::from(compute)];
        self.bind_root_if_changed(compute, root, || {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    crate::ablate::set(1);
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
        });
        if crate::statesets::counting() {
            let set = (had != root).then(|| self.on_host.root(list, compute, root));
            if let Some(set) = set {
                self.sent.counted.begin(compute, set.stands, Arg::Table as u8);
            }
            self.sent.counted.bind(compute, set);
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            if !compute {
                crate::ablate::set(0);
            }
            self.host_pipeline = p.pso.as_raw() as usize;
            self.on_host.pipeline(list, compute, self.host_pipeline, p.blob);
            crate::slowdown::pipeline_used(self.host_pipeline);
            // `LARP_PSO_IDENTITY` (off: one look at a `None`): its line at its first bind.
            crate::pipeline::identity::bound(p);
            if crate::list7direct::on() {
                // (`LARP_LIST7_DIRECT`, #2416: one lock; the name is noted at the pipeline's
                // first bind on the list, not hashed at every change)
                if list.keep_pipeline(&p.pso, &p.root) {
                    list.used_pipeline(&p.name);
                }
            } else {
                list.used_pipeline(&p.name);
                // The title may release the pipeline before it submits the list.
                list.keep(&p.pso);
                list.keep(&p.root);
            }
        }
        for (stage_idx, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            let plan = &stage.plan;
            if crate::host::overlap::on() {
                use crate::host::overlap::{HEAP, MEMORY, STORES, STORES_BY_ADDRESS};
                crate::host::overlap::bound(list, &stage.shader);
                let picks_from_heap = stage
                    .root_srvs
                    .iter()
                    .any(|&(slot, _)| slot == larp_shader::emit::SLOT_STRIDES || slot == larp_shader::emit::SLOT_SHIFTS);
                let bits = [
                    (plan.memory, MEMORY),
                    (picks_from_heap || stage.heap_structures, HEAP),
                    (t.stores, STORES),
                    (t.stores_by_address, STORES_BY_ADDRESS),
                ]
                .iter()
                .fold(0u8, |bits, &(is, bit)| if is { bits | bit } else { bits });
                if bits != 0 {
                    list.picks.fetch_or(bits, std::sync::atomic::Ordering::Relaxed);
                }
            }
            // GPU-WAITS-1 (`LARP_LAYER_WAIT_EXACT`, or the census with `LARP_CARD_TIMES`): what
            // the stage may reach that the list's `Touch` will not hold.
            if crate::layerwait::census() {
                let bits = crate::layerwait::stage_reach(stage, t, compute);
                if bits != 0 {
                    list.picks.fetch_or(bits, std::sync::atomic::Ordering::Relaxed);
                }
            }
            // Diagnostics, with the fed heap's check: what the stage's roots
            // and tables ask of the fed heap is this program's.
            #[cfg(feature = "diagnostics")]
            let _fed = crate::heapfeed::Binding::stage(stage.shader.stage, &stage.shader.hash);
            #[cfg(feature = "diagnostics")]
            if plan.memory || plan.structures {
                crate::bvh::walker_bound(&stage.shader.hash);
            }
            if stage.walks_listed {
                crate::rt::walks_bound(&stage.shader.hash);
            }
            // Structures it picks from the view heap: kept for the list, or the dispatch is
            // dropped before the host side is ready.
            if stage.heap_structures && !crate::rt::heap_structures(list, &stage.shader.hash) {
                return false;
            }
            // A program that reads title memory by address and traces no host structure walks
            // the console's structures, which nothing builds.
            if plan.memory && !plan.structures {
                crate::rt::walks_unbuilt(&stage.shader.hash);
            }
            STORES.set(t.stores);
            #[cfg(feature = "diagnostics")]
            crate::nullviews::begin();
            // A stage that reads a view descriptor through a table reads
            // its view tables through lists (`t<SLOT_TABLES>`).
            let mut made = std::mem::take(&mut self.scratch.made);
            made.clear();
            self.split_here = !compute && self.split_bind.is_some() && stage.shader.stage == "mesh";
            let list_view = if plan.lists {
                match self.table_lists(list, t, plan, compute, &mut made) {
                    Some(view) => Some(view),
                    None => {
                        made.clear();
                        made.push((0, u32::MAX));
                        None
                    }
                }
            } else {
                #[cfg(feature = "diagnostics")]
                if !plan.table_used.is_empty() {
                    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_NONE, 1);
                }
                self.sampler_tables(list, &plan.table_used, compute);
                None
            };
            #[cfg(feature = "diagnostics")]
            crate::nullviews::end(stage.shader.stage, &stage.shader.hash);
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!(
                    "draw: dropped, its tables' lists could not be made (a table nothing described, no scratch memory or \
                     no free slot)"
                );
                return false;
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = t.stores;
            // Title memory by address: what the shader finds it by.
            let memory = if plan.memory {
                // A shader that stores only through its views declares no copy of title memory
                // by address written (every one was, each list: GBs a frame compared on the
                // CPU).
                let writes = writes && t.stores_by_address;
                let Some(ready) = self.memory_ready(list, compute, writes) else {
                    once!("draw: dropped, its shader reads title memory by address and no view heap holds its views");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            // ROOT-VIEWS-50 (`LARP_DIRECT_CBV_SHIFT`): each direct view's root CBV place, found
            // once for its bind and for the user-data dword of the rows it is bound below it
            // (`larp_shader::emit::USER_DIRECT_SHIFT`), so the two always agree.
            let shift = larp_shader::emit::direct_cbv_shift();
            let mut direct_cbvs = [None; larp_shader::emit::MAX_DIRECT_SLOTS as usize];
            if shift {
                for &(slot, _) in &stage.root_cbvs {
                    if !larp_shader::emit::is_direct_constant_slot(slot) {
                        continue;
                    }
                    let gpu = plan
                        .direct
                        .iter()
                        .find(|d| d.root_slot == slot)
                        .and_then(|&d| self.direct_constants(list, compute, d, true));
                    direct_cbvs[usize::from(slot - larp_shader::emit::SLOT_DIRECT_BASE)] = Some(direct_cbv_place(gpu));
                }
            }
            if let Some((param, dwords)) = stage.user_data {
                let mut values = std::mem::take(&mut self.scratch.values);
                values.clear();
                values.resize(dwords as usize, 0);
                let mut promoted = [0u64; 2];
                for u in &t.host.user_data {
                    use larp_shader::emit::{USER_TABLE_WORD, USER_TABLE_SHIFT};
                    if let RootType::Other(kind @ (USER_TABLE_WORD | USER_TABLE_SHIFT)) = u.root {
                        let i = usize::from(kind == USER_TABLE_SHIFT);
                        // A missing root can occur on a path the shader never takes. Bind
                        // the null view in that case and count it separately in the proof.
                        let host = || {
                            let h = self.heaps[0];
                            (h != 0).then(|| crate::descriptor::heap(h as This).host()).flatten()
                        };
                        let value = list_view.as_ref().and_then(|_| self.stage_word(compute, u.slot, u.dword))
                            .and_then(|word| if i == 0 { Some(word) } else { table_shift(word, |k| host()?.held_shift(k)) });
                        values[u.index as usize] = match value {
                            Some(v) => {
                                promoted[i] += 1;
                                v
                            }
                            None => {
                                TABLE_MISSING[i].fetch_add(1, Ordering::Relaxed);
                                if i == 0 { host().map_or(0, |h| h.title_null()) } else { 0 }
                            }
                        };
                        continue;
                    }
                    if u.root == RootType::Other(larp_shader::emit::USER_DIRECT_SHIFT) {
                        // ROOT-VIEWS-50: the rows below the view its root CBV is bound at.
                        let place = u
                            .slot
                            .checked_sub(larp_shader::emit::SLOT_DIRECT_BASE)
                            .and_then(|k| direct_cbvs.get(usize::from(k)).copied().flatten())
                            .flatten();
                        values[u.index as usize] = place.map_or(0, direct_cbv_rows);
                        continue;
                    }
                    if u.root == RootType::Other(larp_shader::emit::USER_VIEW_BIAS) {
                        // (as [`State::roots_ref`] picks them, by field for the memo's borrow)
                        let roots = if compute && !self.prepass.title_graphics { &self.compute } else { &self.graphics };
                        values[u.index as usize] = view_bias(roots, &self.upload_blocks, u.slot, |a| {
                            self.memo.find(a, 1, Asker::ViewBias)
                        });
                        continue;
                    }
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let listed = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match listed {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                for (i, n) in promoted.into_iter().enumerate() {
                    if n != 0 {
                        TABLE_BINDS[i].fetch_add(1, Ordering::Relaxed);
                        TABLE_READS[i].fetch_add(n, Ordering::Relaxed);
                    }
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe { self.sent.constants(list, compute, param, &values) };
                crate::spec::census_constants(
                    stage.shader.hash.trim_end_matches("-spec"),
                    self.pipeline as usize,
                    stage_idx,
                    &t.host.user_data,
                    &values,
                );
                self.scratch.values = values;
            }
            // SHADER-PGO (`LARP_SHADER_PROFILE`, off: one look at a `None`).
            if crate::shaderprofile::on() {
                let values: &[u32] = if stage.user_data.is_some() { &self.scratch.values } else { &[] };
                self.shader_profile(stage_idx, &stage.shader, compute, &t.host.user_data, values);
            }
            if crate::spec::census_on() {
                let this = self.pipeline as usize;
                let hash = stage.shader.hash.trim_end_matches("-spec");
                crate::spec::census_descriptors(hash, this, stage_idx, &t.used);
                // The stage's root constant views: the title's bound address and
                // size (Root::View). Table-resident CBVs live in the view heap and
                // are counted in the descriptor class, not sampled here.
                let mut cb: Vec<(u64, u32)> = Vec::new();
                for &(slot, _param) in &stage.root_cbvs {
                    if let Some(Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot)) {
                        cb.push((*address, *size as u32));
                    }
                }
                crate::spec::census_cb(hash, this, stage_idx, &cb);
            }
            self.scratch.made = made;
            // STATICVIEW-1 (`LARP_STATIC_VIEW_PROMO`): each static view's one-view table at the heap
            // slot the stage's list holds for its entry (none with the switch off).
            if !stage.static_views.is_empty() && !self.bind_static_views(list, stage, compute, list_view.is_some()) {
                once!("draw: dropped, a stage reads static views without a bound view heap");
                return false;
            }
            // The instance arrays of the top levels bound to the structure views (`crate::rt`).
            let mut arrays = [None; larp_shader::emit::sites::RTAS_VIEWS as usize];
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == larp_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe { self.sent.set(list, compute, param, Arg::Srv, m.directory) };
                        }
                        continue;
                    }
                    if srv && larp_shader::emit::sites::is_rtas_slot(slot) {
                        // Ours: the host top level of the structure view the shader's
                        // query traces (`crate::rt`).
                        let k = u32::from(slot - larp_shader::emit::sites::SLOT_RTAS);
                        let title = plan.structure_user[k as usize]
                            .and_then(|(slot, dword)| self.structure_view_address(compute, slot, dword));
                        let Some((gpu, array)) = crate::rt::structure(list, title, &stage.shader.hash, k) else {
                            return false;
                        };
                        // (its instance array, from the same look-up, for `u<SLOT_INSTANCES + k>`)
                        arrays[k as usize] = Some(array);
                        // SAFETY: an open list; the structure lives while the list holds it.
                        unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) };
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_TABLES {
                        // Ours: the stage's table lists, a one-view table of
                        // the scratch chunk that holds them.
                        if let Some(handle) = list_view {
                            // SAFETY: an open list; the slot is in the bound
                            // view heap and the list holds the chunk.
                            unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
                        }
                        continue;
                    }
                    if srv && larp_shader::emit::is_direct_constant_slot(slot) {
                        // Ours: the constants of a table's constant view the shader reads at
                        // fixed offsets (`larp_shader::emit::DirectConstant`); none, the buffer
                        // of zeros, for the null view or no view.
                        let gpu = plan
                            .direct
                            .iter()
                            .find(|d| d.root_slot == slot)
                            .and_then(|&d| self.direct_constants(list, compute, d, false));
                        if !root_srv_at(&mut self.sent, list, gpu, param, compute) {
                            return false;
                        }
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) },
                            None => once!("view heap: a shader picks buffers from one that is not set"),
                        }
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_PREPASS {
                        // Ours: the mesh prepass buffer the thin mesh form reads.
                        // SAFETY: an open list; the buffer lives as long as the process.
                        unsafe { self.sent.set(list, compute, param, Arg::Srv, self.prepass.gpu) };
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_SHIFTS {
                        // Ours, not the title's: the bytes each raw buffer
                        // view of the bound view heap begins before the
                        // title's view, which the shader adds to its offsets.
                        match self.view_shifts(list) {
                            // SAFETY: an open list; the list holds the table.
                            Some(gpu) => unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) },
                            None => once!("view heap: a shader reads buffers through one that is not set"),
                        }
                        continue;
                    }
                    if !srv && larp_shader::emit::is_direct_constant_slot(slot) {
                        // Ours (`LARP_DIRECT_CBV`): a table's constant view read at fixed
                        // offsets, as a 256-byte aligned root CBV. Use zeros for a null view.
                        let gpu = if shift {
                            // ROOT-VIEWS-50: found above, with its rows' dword; bound on the 256
                            // bytes below it, as the card reads a root CBV.
                            direct_cbvs[usize::from(slot - larp_shader::emit::SLOT_DIRECT_BASE)]
                                .flatten()
                                .map(|gpu| gpu & !255)
                        } else {
                            plan.direct
                                .iter()
                                .find(|d| d.root_slot == slot)
                                .and_then(|&d| self.direct_constants(list, compute, d, true))
                                .filter(|gpu| {
                                    let aligned = gpu % 256 == 0;
                                    if !aligned {
                                        once!("table constant view: a root CBV's constants are not on 256 bytes; it reads zeros");
                                    }
                                    aligned
                                })
                                .or_else(crate::shadow::zeros)
                        };
                        let Some(gpu) = gpu else {
                            return false;
                        };
                        // SAFETY: an open list; the address is in a buffer the list holds, or in
                        // the buffer of zeros, which lives as long as the process.
                        unsafe { self.sent.set(list, compute, param, Arg::Cbv, gpu) };
                        continue;
                    }
                    let Some(&Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "root view: a shader reads one the title did not set");
                        // A root view left unset is undefined: zeros.
                        if srv && !root_srv_at(&mut self.sent, list, None, param, compute) {
                            return false;
                        }
                        continue;
                    };
                    if srv {
                        #[cfg(feature = "diagnostics")]
                        crate::nullviews::clear();
                        // The shader adds the bytes a raw view begins early by.
                        let gpu = self.root_srv(list, address, size, plan.biased(slot));
                        if !root_srv_at(&mut self.sent, list, gpu, param, compute) {
                            return false;
                        }
                        #[cfg(feature = "diagnostics")]
                        crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
                        continue;
                    }
                    // A constant buffer view inside a block the list handed
                    // out: the block's bytes (on 256 bytes of it only).
                    let block = self
                        .upload_view(list, address)
                        .map(|(_, _, gpu, _)| gpu)
                        .filter(|gpu| gpu % 256 == 0);
                    let Some(gpu) = block.or_else(|| root_view(list, &mut self.memo, address, size)) else {
                        continue;
                    };
                    // SAFETY: an open list; the address is in live memory.
                    unsafe { self.sent.set(list, compute, param, Arg::Cbv, gpu) };
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if crate::rt::is_positions_slot(slot) {
                    // Ours: the positions' pool, or the instance array of the top level bound
                    // to structure view k (`crate::rt`; a replacement that declares positions).
                    let gpu = match crate::rt::instances_view(slot) {
                        Some(k) => arrays[k],
                        None => crate::rt::pool(),
                    };
                    let Some(gpu) = gpu else {
                        once!(slot, "dispatch: dropped, its shader reads positions the host side does not have (or its structure view is not bound)");
                        return false;
                    };
                    // SAFETY: an open list; the pool lives as long as the process, the array
                    // while the list holds it.
                    unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
                    continue;
                }
                if slot == larp_shader::emit::sites::SLOT_RT_COUNTS {
                    // Ours: comparison mode's counters (`crate::rt`).
                    let Some(gpu) = crate::rt::counters() else { return false };
                    // SAFETY: an open list; the buffer lives as long as the process.
                    unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
                    continue;
                }
                if slot == larp_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe { self.sent.set(list, compute, param, Arg::Uav, m.faults) };
                    }
                    continue;
                }
                if slot == larp_shader::emit::SLOT_PREPASS {
                    // Ours: the mesh prepass buffer the compute form writes.
                    // SAFETY: an open list; the buffer lives as long as the process.
                    unsafe { self.sent.set(list, compute, param, Arg::Uav, self.prepass.gpu) };
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address, _)) => Some(address),
                    _ => {
                        once!(slot, "root view: a shader writes through one the title did not set");
                        None
                    }
                };
                #[cfg(feature = "diagnostics")]
                crate::nullviews::clear();
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
                #[cfg(feature = "diagnostics")]
                crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
            }
        }
        #[cfg(feature = "diagnostics")]
        if CAST_USE.with_borrow(|c| c.both) {
            crate::formatviews::both_ways(&p.name);
        }
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer.
    fn root_uav(&mut self, list: &HostList, address: Option<u64>, param: u32, compute: bool, writes: bool) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        let find = |a: u64| {
            let s = crate::descriptor::host::find_in_list(a, 1)?;
            let flags = s.host_shape().1;
            if flags.0 & UNORDERED == 0 {
                once!("root UAV: of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a);
            #[cfg(feature = "diagnostics")]
            crate::rootsize::used(true, a, 0, len, s.left(a));
            s.refresh(list, a, len, Ask::sizeless(Who::RootUav));
            if writes {
                s.gpu_writes(list, a, len);
            }
        };
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("draw: dropped, a root UAV without a bound view heap");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0), 0);
        // (A slot made for a shader that stores nothing may show the uploaded copy, or nothing
        // for want of a writable one: made again for one that stores.)
        let leave_first = writes && crate::bufobj::store_leave_first();
        if leave_first && let Some(a) = address {
            crate::bufobj::shader_writes(a, 1);
        }
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow, writable)) if !leave_first || *writable => (*index, address.zip(shadow.clone())),
            _ => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = host.dynamic_waiting(1) else {
                    return false;
                };
                #[cfg(feature = "diagnostics")]
                crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::SLOTS_ROOT_UAVS, 1);
                self.dynamic.push((key.0, index, 1));
                if let Some((a, s)) = &shadow {
                    let offset = if crate::drawlean::on() {
                        s.offset(*a)
                    } else {
                        // SAFETY: a live buffer.
                        let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                        s.gpu(*a) - base
                    };
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`larp_shader::emit::USER_VIEW_BIAS`).
                    let bias = offset & 15;
                    let len = s.left(*a);
                    host.raw_uav_at(index, &s.buffer, offset - bias, len + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                    #[cfg(feature = "diagnostics")]
                    if let Some(a) = address {
                        use crate::descriptor::host::buffer_null as w;
                        crate::nullviews::path(crate::nullviews::PATH_ROOT);
                        crate::nullviews::made_null(if crate::shadow::find(a, 1).is_some() { w::NOT_WRITABLE } else { w::NO_COPY });
                    }
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone()), leave_first));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
        true
    }

    /// Where root SRV `d` of a stage reads its table's constant entry
    /// (`larp_shader::emit::DirectConstant`): the bytes a table's list would
    /// read there ([`direct_bytes`], [`table_constants`]), `d.end` bytes
    /// readable, found once per host list refresh epoch ([`DirectMemo`]); none (the buffer of
    /// zeros) for no view, the null view, a view of no buffer, or no memory for
    /// the bytes (said once).
    ///
    /// `cbv`: the root view is a root CBV (`LARP_DIRECT_CBV`), which wants 256 bytes; else a root
    /// SRV (ROOT-VIEWS-FIX-1: told by the bind site, since with `LARP_DIRECT_BUFFERS_SRV` a
    /// stage has both kinds).
    fn direct_constants(&mut self, list: &HostList, compute: bool, d: larp_shader::emit::DirectConstant, cbv: bool) -> Option<u64> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(d.table_param)) else {
            return None;
        };
        // The entry as a table's list finds it (`stage_lists`, `list_entry`): in the bound
        // view heap, before its end.
        let heap = match self.heaps[0] {
            0 => return None,
            h => crate::descriptor::heap(h as This),
        };
        let host = heap.host()?;
        heap.index(table)?;
        if d.entry >= entries_in(heap, table) {
            return None;
        }
        let view = crate::descriptor::view(table + u64::from(d.entry) * 32)?;
        // Diagnostics: another view's record at an entry read as constants (`list_entry`).
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::CONSTANTS_OTHER_RECORD, u64::from(!matches!(view, View::Constant(..))));
        // ROOT-VIEWS-FIX-1 (`LARP_DIRECT_BUFFERS_HOST=1`): a buffer view's bytes from the host
        // copy its list entry reads, not by a constant view's route; without a host copy, by that
        // route as before.
        if direct_buffers_host()
            && !matches!(view, View::Constant(..))
            && let Some(gpu) = self.direct_buffer_view(list, d, &view, cbv)
        {
            return gpu;
        }
        let Some((address, size)) = direct_bytes(&view, d.end) else {
            once!("table constant view: its root SRV's entry holds a view of no buffer, it reads zeros");
            return None;
        };
        if address == 0 || size == 0 {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::CONSTANTS_NULL, 1);
            return None;
        }
        // (A root CBV's answer, on 256 bytes, kept apart from a root SRV's of the same bytes.)
        let key = (address, size, d.end | if cbv { DIRECT_CBV_KEY } else { 0 });
        if let Some(gpu) = self.direct.get(list.refresh_key(), key) {
            return gpu;
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::DIRECT_BOUND, 1);
        let at = table_constants(list, host, &mut self.memo, address, size);
        // A point-in-list snapshot (card copy or piece system copy, or a copy on the card
        // `direct_place` made) is of the bytes where the list stands: the list's shaders or
        // copies may write them before another bind.
        let mut keep = !matches!(at, Some(Constants::Copied(..)));
        let gpu = at.and_then(|at| self.direct_place(list, d, at, address, size, cbv)).map(|(gpu, snapshot)| {
            keep &= !snapshot;
            gpu
        });
        if gpu.is_none() {
            once!("table constant view: no memory for its root SRV's bytes, it reads zeros");
        }
        if keep {
            self.direct.put(key, gpu);
        }
        if let Some(g) = gpu {
            note_direct_alignment(g, d.end, !keep);
        }
        gpu
    }

    /// ROOT-VIEWS-FIX-1 (`LARP_DIRECT_BUFFERS_HOST=1`): where root view `d` reads the table
    /// *buffer* view `view` (`LARP_DIRECT_BUFFERS`): on the host copy the list's entry of the
    /// view reads ([`crate::descriptor::host::buffer_copy`], made readable as the list makes
    /// it, [`readable`]), not on bytes [`table_constants`] finds for a constant view of the
    /// same range: those are filled from title memory at the submission unless the memory is
    /// the fed heap's, flights' or the GPU's, so what the card wrote into the host copy (a
    /// compute pass's output, a copy on the card) was read stale. In place
    /// ([`direct_buffer_plan`]) or copied on the card from the host copy with zeros past the
    /// view's end. `None`: no host copy, for [`Self::direct_constants`]'s route as before;
    /// `Some(None)`: the buffer of zeros (no bytes, or none readable).
    fn direct_buffer_view(
        &mut self,
        list: &HostList,
        d: larp_shader::emit::DirectConstant,
        view: &View,
        cbv: bool,
    ) -> Option<Option<u64>> {
        use std::sync::atomic::Ordering::Relaxed;
        let (address, len) = crate::descriptor::host::buffer_range(view)?;
        if address == 0 || len == 0 {
            // (as `direct_bytes`' route gives a view of no bytes: zeros)
            DIRECT_BUFFER_ROUTE[5].fetch_add(1, Relaxed);
            return Some(None);
        }
        let end = d.end;
        let size = len.min(u64::from(end)) as u32;
        // Kept apart from the constant route's answers for the same bytes.
        let key = (address, size, end | DIRECT_BUFFER_KEY | if cbv { DIRECT_CBV_KEY } else { 0 });
        if let Some(gpu) = self.direct.get(list.refresh_key(), key) {
            return Some(gpu);
        }
        let Some((copy, at, _)) = crate::descriptor::host::buffer_copy(view) else {
            DIRECT_BUFFER_ROUTE[4].fetch_add(1, Relaxed);
            return None;
        };
        // As the list's entry of the view: its range brought up to date (or the copy held),
        // and the copy kept alive until the list's reset.
        readable(list, ResourceType::Srv, view, None);
        let gpu = copy.gpu(at);
        // ROOT-VIEWS-50 (`LARP_DIRECT_CBV_SHIFT`): a root CBV's place in place on 16 bytes, as a
        // root SRV's by default (the CBV is bound on 256 below it, the shader adds the rows).
        let shifted = cbv && larp_shader::emit::direct_cbv_shift();
        let srv_align = if shifted { 16 } else { direct_srv_align() };
        // ROOT-VIEWS-50 (`LARP_DIRECT_NO_PAD=1`): a view the shader reads past its end is read
        // in place on its host copy where the copy holds those bytes, not copied on the card.
        let plan = direct_buffer_plan(copy.left(at), len, end, gpu, cbv && !shifted, srv_align);
        let plan = past_end_in_place(plan, copy.left(at), u64::from(end), gpu, if cbv && !shifted { 256 } else { srv_align });
        let (gpu, keep) = match plan {
            Some(DirectPlan::InPlace) => {
                DIRECT_BUFFER_ROUTE[0].fetch_add(1, Relaxed);
                (Some(gpu), true)
            }
            // CBV-RING (`LARP_DIRECT_CBV_RING=1`): a root CBV off 256 only (the view holds every
            // byte read) of a host copy whose bytes title memory holds: the upload ring, filled
            // by the CPU at the submission, not a copy on the card.
            Some(DirectPlan::Padded { copy: bytes, .. })
                if cbv && !shifted && direct_cbv_ring() && len >= u64::from(end) && copy.left(at) >= u64::from(end)
                    && !copy.owned() && !copy.writes_pending()
                    && !(copy.fed() && crate::heapfeed::meets_cards_own(address, bytes)) =>
            {
                DIRECT_BUFFER_ROUTE[0].fetch_add(1, Relaxed);
                let ring = list.scratch(u64::from(end)).map(|(gpu, to)| {
                    // SAFETY: `end` bytes of the list's scratch memory, held until its reset.
                    unsafe { direct_padding(to, end as usize, bytes as usize) };
                    list.defer_fill(to, address as *const u8, bytes as usize, crate::host::StepFrom::FillTable);
                    gpu
                });
                DIRECT_RING[if ring.is_some() { 1 } else { 3 }].fetch_add(1, Relaxed);
                (ring, false)
            }
            Some(DirectPlan::Padded { copy: bytes, .. }) => {
                if cbv && !shifted && direct_cbv_ring() {
                    DIRECT_RING[2].fetch_add(1, Relaxed);
                }
                // A point-in-list copy of the host copy's bytes: not kept for another bind.
                once!("table buffer view: its root view reads past the view or off its alignment, it is copied on the card");
                // Why (ROOT-VIEWS-FIX-1, 2nd part): past the view's end, else off the alignment.
                DIRECT_BUFFER_ROUTE[if len < u64::from(end) { 1 } else { 2 }].fetch_add(1, Relaxed);
                let copied = list.card_constants_padded(&copy, at, bytes, u64::from(end));
                if copied.is_none() {
                    DIRECT_BUFFER_ROUTE[3].fetch_add(1, Relaxed);
                }
                (copied, false)
            }
            None => {
                DIRECT_BUFFER_ROUTE[5].fetch_add(1, Relaxed);
                (None, true)
            }
        };
        if gpu.is_none() {
            once!("table buffer view: no memory for its root view's bytes, it reads zeros");
        }
        if keep {
            self.direct.put(key, gpu);
        }
        if let Some(g) = gpu {
            note_direct_alignment(g, end, !keep);
        }
        Some(gpu)
    }

    /// [`Self::direct_constants`]'s place of `size` bytes at `address`, read at `at`
    /// ([`direct_plan`]), and whether it is a copy on the card of the bytes where the
    /// list stands (not to be kept for another bind).
    fn direct_place(
        &mut self,
        list: &HostList,
        d: larp_shader::emit::DirectConstant,
        at: Constants,
        address: u64,
        size: u32,
        cbv: bool,
    ) -> Option<(u64, bool)> {
        let (buffer, offset, source) = match at {
            Constants::InHeap(units) => {
                #[cfg(feature = "diagnostics")]
                {
                    list.heap_constants(address, size, self.pipeline);
                    // As a list's heap view entry is (`crate::constcheck::read_past`).
                    let pipeline = self.pipeline;
                    crate::constcheck::read_past((pipeline, d.table_param, d.entry * 8), address, size, d.end, 0, || {
                        crate::pipeline::host_pipeline(pipeline as This)
                            .and_then(|p| p.stages.iter().find(|s| s.plan.direct.contains(&d)).map(|s| s.shader.hash.to_string()))
                            .unwrap_or_else(|| "?".to_owned())
                    });
                }
                // (The heap view is a raw view of the card buffer from its start.)
                (crate::heapfeed::card_buffer()?.0, u64::from(units) * 16, DirectSource::Heap)
            }
            Constants::At(buffer, offset, true) => (buffer, offset, DirectSource::Card),
            Constants::At(buffer, offset, false) => (buffer, offset, DirectSource::Cpu),
            Constants::Copied(buffer, offset) => (buffer, offset, DirectSource::Copied),
        };
        let end = u64::from(d.end);
        // SAFETY: a live buffer.
        let (width, gpu) = unsafe { (buffer.GetDesc().Width, buffer.GetGPUVirtualAddress()) };
        let plan = direct_plan(source, width.saturating_sub(offset), size, d.end);
        // ROOT-VIEWS-50 (`LARP_DIRECT_NO_PAD=1`): read past what a list read, in place where
        // the buffer holds the bytes (the alignment is judged next, as for any place).
        let plan = match plan {
            DirectPlan::Padded { on_card: true, .. } => {
                past_end_in_place(Some(plan), width.saturating_sub(offset), end, gpu + offset, 1).unwrap_or(plan)
            }
            plan => plan,
        };
        let aligned = aligned_direct_plan(plan, source, gpu + offset, size.min(d.end), cbv);
        // CBV-RING (`LARP_DIRECT_CBV_RING=1`): an off-256 root CBV of the fed heap whose bytes
        // title memory holds goes to the upload ring, filled by the CPU, not copied on the card.
        let aligned = match aligned {
            DirectPlan::Padded { on_card: true, .. } if plan == DirectPlan::InPlace && cbv && direct_cbv_ring() => {
                if source == DirectSource::Heap && !crate::heapfeed::meets_cards_own(address, u64::from(size.min(d.end))) {
                    DIRECT_RING[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    DirectPlan::Padded { copy: u64::from(size.min(d.end)), on_card: false }
                } else {
                    DIRECT_RING[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    aligned
                }
            }
            aligned => aligned,
        };
        match aligned {
            DirectPlan::InPlace => Some((gpu + offset, false)),
            // Read past what a list read: the view's bytes, then zeros up to `end`.
            DirectPlan::Padded { copy, on_card: false } => {
                once!("table constant view: its root SRV is read past what a list read, it is filled with zeros after");
                #[cfg(feature = "diagnostics")]
                crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::DIRECT_PADDED_FILLED, 1);
                let (gpu, to) = list.scratch(end)?;
                // SAFETY: `end` bytes of the list's scratch memory, which it holds until its reset.
                unsafe { direct_padding(to, end as usize, copy as usize) };
                list.defer_fill(to, address as *const u8, copy as usize, crate::host::StepFrom::FillTable);
                Some((gpu, false))
            }
            // Bytes on the card, which title memory may not have yet: copied on the card.
            DirectPlan::Padded { copy, on_card: true } => {
                once!("table constant view: its root SRV is read past what a list read, it is copied on the card");
                #[cfg(feature = "diagnostics")]
                crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::DIRECT_PADDED_CARD, 1);
                let shadow = self.memo.find(address, u64::from(size), Asker::Constants)?;
                let copied = list.card_constants_padded(&shadow, address, copy, end).map(|gpu| (gpu, true));
                // ROOT-VIEWS-FIX-1: a copy that found no room reads zeros: counted.
                if copied.is_none() {
                    DIRECT_COPY_FAILED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                copied
            }
        }
    }

    /// The host address a root SRV at `address` is bound at
    /// ([`root_srv_at`]): of its bytes in a block the list handed out
    /// (`UploadBlock`: the block's bytes in this host list's upload memory,
    /// no copy of title memory, nothing to bring up to date), or in the
    /// title buffer's host copy, brought up to date and held by the list
    /// ([`refresh_root_srv`]); from the 16 bytes below for a shader that
    /// adds the rest (`larp_shader::emit::USER_VIEW_BIAS`). None, for
    /// zeros: a null address, no host copy, or an address not on 16 bytes
    /// of a shader that adds nothing (its every read would be shifted).
    ///
    /// A root descriptor, not a view: the title binds a root SRV at every
    /// draw by its address alone, and a descriptor is that address in the
    /// host copy, with no slot taken and no view made for a bind. Nothing
    /// bounds the shader's reads; the copy reaches to its buffer's end.
    /// shortcut: a root view has no size; without the engine's
    /// (`crate::rootsize`) all that is left of its buffer is brought up to
    /// date. (Root views were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
    /// streams of a cutscene frame reach further, and what lay past the
    /// first megabyte was never brought up to date - meshes without bodies,
    /// exploded triangles.)
    fn root_srv(&mut self, list: &HostList, address: u64, size: u64, biased: bool) -> Option<u64> {
        #[cfg(feature = "diagnostics")]
        let null = |why: u8| {
            crate::nullviews::path(crate::nullviews::PATH_ROOT);
            crate::nullviews::made_null(why);
        };
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::buffer_null;
        if crate::shadow::in_null_page(address) {
            return None;
        }
        let (gpu, offset) = if self.in_upload_block(address) {
            let Some((_, offset, gpu, _)) = self.upload_view(list, address) else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return None;
            };
            (gpu, offset)
        } else {
            let Some(s) = self.memo.find(address, 1, Asker::RootSrv) else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return None;
            };
            refresh_root_srv(list, &s, address, size, s.left(address));
            if crate::drawlean::on() {
                (s.gpu(address), s.offset(address))
            } else {
                // SAFETY: a live buffer.
                let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                (s.gpu(address), s.gpu(address) - base)
            }
        };
        match (biased, offset & 15) {
            (true, bias) => Some(gpu - bias),
            (false, 0) => Some(gpu),
            (false, _) => {
                once!(address = format_args!("{address:#x}"), "root SRV: not on 16 bytes, it reads zeros");
                #[cfg(feature = "diagnostics")]
                null(buffer_null::ROOT_OFF_16);
                None
            }
        }
    }

    /// `LARP_FAST_HEAP_TABLES=0` disables the early `(list.id(), heaps)` cache
    /// check in `heap_buffers` and `view_shifts` (default: on).
    #[inline]
    fn fast_heap_tables() -> bool {
        crate::perf_flags::fast_heap_tables()
    }

    /// For a shader that reads buffers through descriptors from tables or
    /// the view heap: the GPU address of the bound view heap's table of raw
    /// view shifts by host slot (`larp_shader::emit::SLOT_SHIFTS`), held
    /// by `list`.
    fn view_shifts(&mut self, list: &HostList) -> Option<u64> {
        let id = list.id();
        if Self::fast_heap_tables()
            && self.heap_tables[1].0 == id
            && self.heap_tables[1].1 == self.heaps
            && self.heap_tables[1].2 != 0
        {
            return Some(self.heap_tables[1].2);
        }
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.shifts_gpu()?;
        let asked = (id, self.heaps, gpu);
        if self.heap_tables[1] == asked {
            return Some(gpu);
        }
        self.heap_tables[1] = asked;
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.shifts_buffer()
            && list.first_use(buffer.as_raw() as usize)
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&mut self, list: &HostList) -> Option<u64> {
        let _zone = larp_tracy::zone_fine!("draw: heap buffer views pass");
        let id = list.id();
        if Self::fast_heap_tables()
            && self.heap_tables[0].0 == id
            && self.heap_tables[0].1 == self.heaps
            && self.heap_tables[0].2 != 0
        {
            return Some(self.heap_tables[0].2);
        }
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        let asked = (id, self.heaps, gpu);
        if self.heap_tables[0] == asked {
            return Some(gpu);
        }
        self.heap_tables[0] = asked;
        // The sweep is once per list, but every bound table must live until
        // execution, including a second heap bound after the first sweep.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // One key per list, as textures have: no title resource is there.
        const ONCE: usize = usize::MAX - 0x5e;
        if !list.first_use(ONCE) {
            return Some(gpu);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame.
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        static CLAIMED: AtomicU64 = AtomicU64::new(0);
        use HEAP_DONE as COMPLETED;
        use HEAP_LOCK as WHOLE_PASS;
        let frame = crate::frame::current();
        // PERF-PORT-1 item 4 (upstream #5664, yaro, 7605b88d): `LARP_HEAP_PASS_CLAIM=1` (launch,
        // default off) claims the frame before `WHOLE_PASS`, so same-frame sibling recorders
        // return at once instead of waiting on the pass. Off: the gate as before.
        static CLAIM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static DEFER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let defer = *DEFER.get_or_init(|| larp_core::switch::on("LARP_HEAP_PASS_DEFER_WAIT"));
        let claim = defer || *CLAIM.get_or_init(|| larp_core::switch::on("LARP_HEAP_PASS_CLAIM"));
        let at_gate = std::time::Instant::now();
        let pass = if claim {
            HeapPass::begin(&CLAIMED, &COMPLETED, &WHOLE_PASS, frame)
        } else {
            HeapPass::begin_unclaimed(&COMPLETED, &WHOLE_PASS, frame)
        };
        // RT-WAVE-1: the gate's always-on counts (`heap_gate_report`).
        heap_gate_count(pass.is_some(), COMPLETED.load(Ordering::Acquire) > frame, at_gate.elapsed());
        let Some(pass) = pass else {
            if defer && COMPLETED.load(Ordering::Acquire) <= frame {
                list.owe_heap(frame.saturating_add(1));
            }
            return Some(gpu);
        };
        let started = std::time::Instant::now();
        // Diagnostics: the pass is a phase of its own (`crate::vmcalls`).
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::HeapPass);
        // Per host heap: what each slot's buffer view reads, kept from pass
        // to pass ([`Picks`]; to look at all 83,000 slots takes 0.1 s at
        // best). A pass looks again at the slots something named since the
        // last one: the title wrote the slot (`HostHeap::buffer_changes`),
        // a release ended its view (`descriptor::ended_in`), or the host
        // copies of its memory changed (`descriptor::stage::changes_in`).
        // At a heap's first pass, and after more releases or changes than
        // their logs keep, it looks at all of them.
        let mut kept = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        let picks = kept
            .get_or_insert_with(Default::default)
            .entry(std::ptr::from_ref(host) as usize)
            .or_default();
        // The counts before anything is resolved: what this pass finds
        // shows every change and release up to them, and a later one names
        // its slots at the next pass.
        let seq = crate::descriptor::stage::seq();
        let ended = crate::descriptor::ended_count();
        let changes = crate::descriptor::stage::changes_in(picks.seq, seq);
        let entries = crate::descriptor::ended_in(picks.ended, ended);
        let mut slots = host.buffer_changes();
        let mut written_slots = slots.clone();
        written_slots.sort_unstable();
        written_slots.dedup();
        let mut why = [0u64; 5];
        let all = match (picks.passes, changes, entries) {
            (1.., Some(changes), Some(entries)) => {
                let written = slots.len();
                for entry in entries {
                    slots.extend(picks.by_entry.range((entry, 0)..=(entry, u32::MAX)).map(|&(_, slot)| slot));
                }
                let released = slots.len();
                picks.name_changed(&mut slots, changes);
                why[0] = written as u64;
                why[1] = (released - written) as u64;
                why[2] = (slots.len() - released) as u64;
                false
            }
            _ => {
                slots.extend(host.buffer_slots());
                slots.extend(picks.slots.keys().copied());
                true
            }
        };
        slots.sort_unstable();
        slots.dedup();
        if all {
            why[3] = slots.len() as u64;
        }
        picks.seq = seq;
        picks.ended = ended;
        picks.passes += 1;
        // In a diagnostics build, the sweep: a share of the heap's buffer
        // slots at every pass, named or not, so that each is looked at once
        // in `SWEEP_PASSES` passes. It checks the events above: a slot it
        // finds changed that none of them named is counted and said
        // (`HEAP_SWEEP_FOUND`), and brought up to date as a named one is.
        // (One run: none found in 45 reports, 16,000 slots swept a frame.)
        // Without it a slot is looked at when an event names it, and at no
        // other time.
        #[cfg(feature = "diagnostics")]
        let named = slots.len();
        #[cfg(feature = "diagnostics")]
        if !all {
            let share = host.buffer_slot_count().div_ceil(SWEEP_PASSES);
            let swept = host.buffer_slots_from(picks.cursor, share);
            picks.cursor = match swept.last() {
                Some(&last) if swept.len() == share => last.saturating_add(1),
                _ => 0,
            };
            for slot in swept {
                if slots[..named].binary_search(&slot).is_err() {
                    slots.push(slot);
                }
            }
            why[4] = (slots.len() - named) as u64;
        }
        for (count, n) in HEAP_PASS_WHY.iter().zip(why) {
            count.fetch_add(n, Ordering::Relaxed);
        }
        // Whether the device was there before the pass: a view that removes
        // it is named below.
        static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let mut alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
        for (n, &index) in slots.iter().enumerate() {
            // A buffer view slot the title freed keeps what it reads until
            // the title's pool has it back (`HostHeap::buffer_slot_freeing`),
            // for lists in flight that pick it: so does its entry here, and
            // the slot is looked at when the hold ends, which names it.
            if host.buffer_slot_held(index) {
                continue;
            }
            // For a slot of the sweep's share: whether the title wrote it
            // since the pass began, and the counts now. Taken before the
            // look, which may make a copy itself.
            #[cfg(feature = "diagnostics")]
            let swept = (n >= named)
                .then(|| (host.buffer_changed(index), crate::descriptor::stage::seq(), crate::descriptor::ended_count()));
            let handle = heap.handle(index);
            let was_written = written_slots.binary_search(&index).is_ok();
            if picks.defer_taken(
                index,
                was_written,
                |from, to| crate::regions::touches_taken(from as usize, (to - from) as usize),
                |from, to| crate::shadow::keep_mirror(from, to - from),
                || {
                    matches!(
                        handle.and_then(crate::descriptor::view),
                        Some(crate::descriptor::View::Placed(_, resource, _)) if resource[0] == 1
                    )
                },
            ) {
                continue;
            }
            let view = handle.and_then(|handle| host.mirror_by(index, handle, crate::descriptor::host::By::Pick));
            // (Freed and held since the look above: the making left it.)
            if view.is_none() && host.buffer_slot_held(index) {
                continue;
            }
            let now = match (&view, handle) {
                (Some(view), Some(handle)) => {
                    // Every 64 views while the device lives (a cheap query).
                    if alive
                        && n % 64 == 63
                        && let Some(why) = crate::descriptor::host::device_removed()
                    {
                        alive = false;
                        GONE.store(true, Ordering::Relaxed);
                        let last: Vec<String> = slots[n - 63..=n]
                            .iter()
                            .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                            .map(|s| s.chars().take(200).collect())
                            .collect();
                        tracing::error!(why, slot = index, "host device: removed while buffer views of the heap were made; one of: {last:#?}");
                        crate::host::log_removal_context();
                    }
                    // The copy the slot shows (`buffer_copy`), not the one
                    // the view's range alone would find.
                    crate::descriptor::host::buffer_copy_watched(view).map(|(found, watch)| {
                        let copy = found.map(|((shadow, address, len), _)| {
                            #[cfg(feature = "diagnostics")]
                            if host.shows(index, &shadow.buffer) == Some(false) {
                                HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
                            }
                            (shadow.shared(), address, address + len)
                        });
                        Picked { copy, watch, entry: crate::descriptor::entry_at(handle) }
                    })
                }
                _ => None,
            };
            #[cfg(feature = "diagnostics")]
            if let Some((written, seq_then, ended_then)) = swept
                && let before = picks.slots.get(&index)
                && let Some(what) = Picks::unheard(before, view.is_some(), now.as_ref())
                && !written
            {
                // Named since the pass began, for the next pass: by a
                // change of the copies of its memory, or by a release that
                // ended its view. (A log that lost some counts as naming.)
                let watches = [before.map(|p| p.watch), now.as_ref().map(|p| p.watch)];
                let changed = crate::descriptor::stage::changes_in(seq, seq_then).is_none_or(|told| {
                    let told = joined(told);
                    watches.iter().flatten().any(|watch| meets(&told, *watch))
                });
                let released = crate::descriptor::ended_in(ended, ended_then)
                    .is_none_or(|gone| before.and_then(|p| p.entry).is_some_and(|entry| gone.contains(&entry)));
                if !changed && !released {
                    HEAP_SWEEP_FOUND[what].fetch_add(1, Ordering::Relaxed);
                    static SAID: AtomicU64 = AtomicU64::new(0);
                    if SAID.fetch_add(1, Ordering::Relaxed) < 32 {
                        const WHAT: [&str; 5] = [
                            "its view had ended",
                            "its memory has no copy any more",
                            "its memory has a copy where it had none",
                            "its memory has another copy",
                            "its view reads another range of the same copy",
                        ];
                        let text: String =
                            view.as_ref().map(|v| format!("{v:?}")).unwrap_or_default().chars().take(200).collect();
                        tracing::warn!(
                            slot = index,
                            found = WHAT[what],
                            watched = ?before.map(|p| format!("{:#x}..{:#x}", p.watch.0, p.watch.1)),
                            entry = ?before.and_then(|p| p.entry),
                            view = %text,
                            "buffer views picked by index: the sweep found a slot changed that no event had named (the \
                             first 32 are said)"
                        );
                    }
                }
            }
            picks.update(index, now);
        }
        // Per host copy, the span its picked views cover ([`Picks`]' own).
        let views = picks.views;
        let spans = picks.published_spans();
        // Refresh can defer work on the list. Let heap destruction acquire
        // HEAP_PICKS independently of that work.
        drop(kept);
        // Memory that is not write-watched is copied whole by every refresh
        // (and must be refreshed every frame so streamed geometry is never
        // drawn from stale buffers). Each copy tracks its own monotonic
        // last-refreshed frame stamp (`Shadow::whole_due`) so an unwatched
        // copy is refreshed at most once per strictly newer frame without
        // keeping a map of past copy IDs.
        for (shadow, from, to) in spans.iter() {
            if shadow.unwatched() && !shadow.whole_due(frame) {
                continue;
            }
            shadow.refresh(list, *from, to - from, Ask::sized(Who::HeapViews, to - from));
        }
        pass.finish();
        if defer { HEAP_READY.notify_all(); }
        HEAP_PASS_VIEWS[0].fetch_add(slots.len() as u64, Ordering::Relaxed);
        HEAP_PASS_VIEWS[1].fetch_add(spans.len() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        // The first pass and every growth of the set by half.
        let seen = LOGGED.load(Ordering::Relaxed);
        if u64::from(views) > seen + seen / 2 {
            LOGGED.store(u64::from(views), Ordering::Relaxed);
            tracing::debug!(
                slots = slots.len(),
                views,
                copies = spans.len(),
                mb = spans.iter().map(|s| s.2 - s.1).sum::<u64>() >> 20,
                ms = started.elapsed().as_millis(),
                "buffer views picked by index: those of the heap made ready"
            );
        }
        Some(gpu)
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written.
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(_) | Root::Short { .. } | Root::Four(_) => {
                        let v = root.words();
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a, size) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        if *size != 0 {
                            let _ = write!(text, " of {size} bytes");
                        }
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Diagnostics: a draw, dispatch or indirect execution was recorded
    /// into `list` (`compute`: with the compute roots). Its unordered access
    /// views ([`State::view_keys`]) are compared with those bound earlier in
    /// the host list (`crate::barriers` counts):
    /// - `indirect`, an indirect execution of the title's record: `None`
    ///   when clamped, else the record's range. As
    ///   [`crate::barriers::Execution`] has it: the record in a view bound
    ///   earlier in the list, and
    ///   whether a title barrier ordering execute-indirect stands after the
    ///   last such bind; or bound nowhere earlier in it.
    /// - Whether a command that may store bound one of the views earlier in
    ///   the list with no barrier call since: on the host nothing orders the
    ///   two (texture transitions the layer records at binds are not
    ///   counted as barrier calls: an upper bound).
    #[cfg(feature = "diagnostics")]
    fn note_views(&mut self, list: &HostList, compute: bool, indirect: Option<Option<(u64, u64)>>) {
        let Some((calls, ordering)) = crate::barriers::epochs(list) else { return };
        let id = list.id();
        let mut views = std::mem::take(&mut self.views);
        if views.list != id {
            views.bound.clear();
            views.indirect = false;
            views.list = id;
        }
        views.keys.clear();
        let stores = self.view_keys(compute, &mut views.keys);
        if let Some(record) = indirect {
            use crate::barriers::Execution;
            let first = !std::mem::replace(&mut views.indirect, true);
            let e = match record {
                None => Execution::Clamped,
                Some((at, len)) => {
                    let r = ViewKey::Range(at, at.saturating_add(len.max(1)));
                    match views.bound.iter().filter(|b| b.key.meets(&r)).map(|b| b.ordering).max() {
                        Some(last) => Execution::Bound(last < ordering),
                        None => Execution::Elsewhere,
                    }
                }
            };
            crate::barriers::execution(e, first);
        }
        if views.keys.iter().any(|k| views.bound.iter().any(|b| b.stored == Some(calls) && b.key.meets(k))) {
            crate::barriers::unordered(indirect.is_some());
        }
        let Views { bound, keys, .. } = &mut views;
        for k in keys.iter() {
            match bound.iter_mut().find(|b| b.key == *k) {
                Some(b) => {
                    b.ordering = ordering;
                    if stores {
                        b.stored = Some(calls);
                    }
                }
                None => bound.push(Bound { key: *k, ordering, stored: stores.then_some(calls) }),
            }
        }
        self.views = views;
    }

    /// Diagnostics: the unordered access views the bound pipeline's stages
    /// name, into `keys`: root views by the title's address and the size
    /// its setter stored (4 bytes when none), the first view of each table
    /// entry the program reads as unordered access (buffers by the range
    /// they view, textures by resource); the layer's own slots and the views
    /// a program picks from the heap by index are not seen. Whether a stage
    /// may store.
    #[cfg(feature = "diagnostics")]
    fn view_keys(&self, compute: bool, keys: &mut Vec<ViewKey>) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let roots = self.roots_ref(compute);
        let mut stores = false;
        for stage in &p.stages {
            let t = stage.translated();
            stores |= t.stores || t.stores_images;
            for &(slot, _) in &stage.root_uavs {
                if slot >= larp_shader::emit::sites::SLOT_RTAS {
                    continue;
                }
                if let Some(&Root::View(address, size)) = roots.get(usize::from(slot)) {
                    keys.push(ViewKey::Range(address, address.saturating_add(size.max(4))));
                }
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Uav) {
                let Some(&Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    continue;
                };
                let Some(view) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
                    continue;
                };
                let key = match (crate::descriptor::host::buffer_range(&view), &view) {
                    (Some((at, len)), _) => ViewKey::Range(at, at.saturating_add(len.max(1))),
                    (None, View::Unordered(r, _, desc)) => match crate::resource::buffer_bytes(*r as This) {
                        Some((base, size)) if desc.is_none() => {
                            ViewKey::Range(base as u64, (base as u64).saturating_add(size.max(1)))
                        }
                        _ => ViewKey::Texture(*r),
                    },
                    (None, View::Placed(true, _, desc)) => {
                        ViewKey::Texture((u64::from(desc[10]) | u64::from(desc[11]) << 32) as usize)
                    }
                    _ => continue,
                };
                keys.push(key);
            }
        }
        stores
    }

    /// The census's (`LARP_SCHED_CENSUS`) unordered-access view keys of the
    /// bound pipeline, release-available: the same views [`Self::view_keys`]
    /// tells apart in diagnostics, as `(start, end)` ranges or `(texture, 0)`,
    /// whether a stage may store, and whether the observer saw EVERY view the
    /// program touches (`complete`). `complete` is false when a stage stores
    /// through raw addresses (`stores_by_address`), picks a view by an index the
    /// bind cannot evaluate (`picks_by_memory`, the same signals
    /// [`Self::amortize_outputs`] uses), a root/table UAV does not resolve to a
    /// view, or a view is named only in the host-range namespace
    /// (`descriptor::host::buffer_range`) that the title-address barrier ranges
    /// cannot meet. A REMOVABLE / mergeable / fusion-candidate verdict is proven
    /// only when `complete`; otherwise it is an upper bound (proof incomplete).
    fn census_uav_keys(&self, compute: bool) -> (Vec<(u64, u64)>, bool, bool) {
        let mut keys = Vec::new();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return (keys, false, false);
        };
        let roots = self.roots_ref(compute);
        let mut stores = false;
        let mut complete = true;
        for stage in &p.stages {
            let t = stage.translated();
            stores |= t.stores || t.stores_images;
            complete &= !t.stores_by_address;
            complete &= !crate::pipeline::picks_by_memory(&stage.shader);
            for &(slot, _) in &stage.root_uavs {
                if slot >= larp_shader::emit::sites::SLOT_RTAS {
                    continue;
                }
                match roots.get(usize::from(slot)) {
                    Some(&Root::View(address, size)) => {
                        keys.push((address, address.saturating_add(size.max(4))));
                    }
                    _ => complete = false,
                }
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Uav) {
                let Some(&Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    complete = false;
                    continue;
                };
                let Some(view) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
                    complete = false;
                    continue;
                };
                let key = match (crate::descriptor::host::buffer_range(&view), &view) {
                    // Host-range namespace: cannot meet a title-address barrier
                    // range, so the observer is incomplete for hazard matching.
                    (Some((at, len)), _) => {
                        complete = false;
                        (at, at.saturating_add(len.max(1)))
                    }
                    (None, View::Unordered(r, _, desc)) => match crate::resource::buffer_bytes(*r as This) {
                        Some((base, size)) if desc.is_none() => (base as u64, (base as u64).saturating_add(size.max(1))),
                        _ => (*r as u64, 0),
                    },
                    (None, View::Placed(true, _, desc)) => {
                        ((u64::from(desc[10]) | u64::from(desc[11]) << 32), 0)
                    }
                    _ => {
                        complete = false;
                        continue;
                    }
                };
                keys.push(key);
            }
        }
        (keys, stores, complete)
    }

    /// FRAME-GRAPH-1 (`crate::framegraph`, armed only): the draw or dispatch
    /// about to be recorded as the frame graph names it: its pipeline (the name
    /// `LARP_CARD_TIMES` sums under), what it reads (constant, shader-resource
    /// and root views; for an indirect one its records and count) and writes
    /// (unordered-access views, render targets, depth) as the tables and root
    /// views resolve, and whether that saw everything: a program that picks
    /// views by memory, stores by address, or a view not found leaves it
    /// incomplete (the gap host-side descriptor resolution would close).
    pub(crate) fn framegraph_note(&self, list: &HostList, what: &'static str, compute: bool, groups: u64, indirect: &[(u64, u64)]) {
        use crate::framegraph::{Access, key_of, why};
        let mut a = Access { reads_complete: true, writes_complete: true, ..Default::default() };
        a.reads.extend(indirect.iter().filter(|k| k.0 != 0).copied());
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            a.reads_complete = false;
            a.writes_complete = false;
            a.why = why::NO_PIPELINE;
            crate::framegraph::work(list, what, "no pipeline", groups, a);
            return;
        };
        if compute {
            a.threads = p
                .stages
                .first()
                .and_then(|s| s.translated().threads)
                .map_or(0, |g| u64::from(g[0]) * u64::from(g[1]) * u64::from(g[2]));
        }
        let roots = self.roots_ref(compute);
        let push = |v: &mut Vec<(u64, u64)>, k: (u64, u64)| {
            if k != (0, 0) && !v.contains(&k) {
                v.push(k);
            }
        };
        for stage in &p.stages {
            let t = stage.translated();
            a.stores |= t.stores || t.stores_images;
            if t.stores_by_address {
                a.writes_complete = false;
                a.why |= why::BY_ADDRESS;
            }
            static DEFER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *DEFER.get_or_init(|| {
                let on = larp_core::switch::on_unless_off("LARP_GRAPH_DEFER_PICKS");
                if on {
                    tracing::info!("LARP_GRAPH_DEFER_PICKS=1 active: resolve sampled graph shader accesses on the writer");
                }
                on
            }) {
                a.pending.push(stage.shader.clone());
            } else if crate::pipeline::picks_by_memory(&stage.shader) {
                a.reads_complete = false;
                a.writes_complete = false;
                a.why |= why::PICKS;
            }
            for (slots, write) in [(&stage.root_cbvs, false), (&stage.root_srvs, false), (&stage.root_uavs, true)] {
                for &(slot, _) in slots {
                    if slot >= larp_shader::emit::sites::SLOT_RTAS {
                        continue;
                    }
                    match roots.get(usize::from(slot)) {
                        Some(&Root::View(address, size)) if address != 0 => {
                            let k = (address, address.saturating_add(size.max(4)));
                            if write { push(&mut a.writes, k) } else { push(&mut a.reads, k) }
                        }
                        Some(&Root::View(..)) => a.why |= why::NULL_ROOT,
                        _ => {
                            a.why |= why::ROOT_UNSET;
                            if write {
                                a.writes_complete = false;
                            } else {
                                a.reads_complete = false;
                            }
                        }
                    }
                }
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table) {
                let write = match u.kind {
                    ResourceType::Uav => true,
                    ResourceType::Srv | ResourceType::Cbv => false,
                    _ => continue,
                };
                let view = match roots.get(usize::from(u.slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4),
                    _ => None,
                };
                let key = match &view {
                    Some(View::Constant(address, size)) => (*address, address.saturating_add(u64::from(*size).max(1))),
                    Some(View::Shader(r, _)) | Some(View::Unordered(r, _, _)) => key_of(*r as This),
                    Some(View::Placed(_, resource, desc)) => {
                        let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                        (at, at.saturating_add(crate::resource::placed_bytes(resource).unwrap_or(1).max(1)))
                    }
                    _ => (0, 0),
                };
                if key == (0, 0) {
                    a.why |= match (roots.get(usize::from(u.slot)), &view) {
                        (Some(&Root::Table(_)), Some(_)) => why::NO_KEY,
                        (Some(&Root::Table(_)), None) => why::NO_VIEW,
                        _ => why::TABLE_UNSET,
                    };
                    if write {
                        a.writes_complete = false;
                    } else {
                        a.reads_complete = false;
                    }
                    continue;
                }
                if write { push(&mut a.writes, key) } else { push(&mut a.reads, key) }
            }
        }
        if !compute {
            for &t in &self.targets {
                push(&mut a.writes, key_of(t as This));
            }
            if self.depth != 0 {
                push(&mut a.writes, key_of(self.depth as This));
            }
        }
        crate::framegraph::work(list, what, &crate::cardzones::pipeline(p), groups, a);
    }

    /// Opacity micromaps (`crate::omm::link`), in a dispatch of the bound compute program `p`, by
    /// whichever `path` it came by (`dispatch`, `execute_indirect`: every path a title program is
    /// recorded through has this call): when `p` holds the bake and bottom levels wait for it, the
    /// bake is recorded first, in this dispatch's own bindings, and the compute state is set
    /// again as the dispatch had it (the root arguments of an indirect dispatch are in the
    /// title's buffer, which the bake never touches). False if the pipeline could not be bound
    /// again (the dispatch is not recorded).
    fn omm_bake(&mut self, list: &HostList, p: &crate::pipeline::host::HostPipeline, path: crate::omm::link::Path) -> bool {
        if !crate::omm::on() {
            return true;
        }
        crate::omm::link::tick();
        // (`dispatched` counts the dispatch by path: the observer of the admission breakdown)
        if !crate::omm::link::dispatched(crate::omm::vet::bakes(p), path) {
            return true;
        }
        let serviced = crate::omm::link::service(list, &mut |groups| {
            // (the passes of the bake changed the compute state: this program's again)
            self.host_compute_lost();
            if !self.bind(list, p, true) {
                return false;
            }
            // (the bake's own kind of the card's time, not the tracer's: `LARP_CARD_TIMES`)
            crate::cardzones::own(list, crate::omm::link::BAKE_ZONE);
            // SAFETY: an open list with everything set.
            list.noted(crate::emptylists::WORK);
            unsafe { list.list.Dispatch(groups, 1, 1) };
            true
        });
        if serviced {
            self.host_compute_lost();
            if !self.bind(list, p, true) {
                crate::omm::link::dispatch_not_recorded();
                return false;
            }
        }
        true
    }

    /// A dispatch of the program that holds the bake that is not recorded before the hook
    /// ([`Self::omm_bake`]) is reached: counted.
    fn omm_unrecorded(&self) {
        if crate::omm::on()
            && let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This)
            && crate::omm::vet::bakes(p)
        {
            crate::omm::link::dispatch_not_recorded();
        }
    }

    /// `LARP_AMORTIZE` (`crate::amortize`): whether the bound program's
    /// dispatch or draw is not to be recorded this frame. False at once
    /// (nothing else evaluated) with the switch off.
    #[inline]
    fn amortized(&self, list: &HostList, compute: bool) -> bool {
        crate::pipeline::is_amortized(self.pipeline as This, compute, list.queries().open(), &mut || self.amortize_outputs(compute))
    }

    /// What `view` names as memory a program may store into, as
    /// `LARP_AMORTIZE` follows it: a buffer by the range it views, a
    /// texture by the title's resource (a placed one by its memory's
    /// address); a view that stores nowhere (constants, samplers) none.
    fn amortize_view_out(view: &View) -> Option<crate::amortize::Out> {
        use crate::amortize::Out;
        // (a view it only reads is no output: the title's constants and lists move every frame and
        // would fill the program's list of outputs, which then counts as not all seen)
        if !matches!(view, View::Unordered(..) | View::Placed(true, ..)) {
            return None;
        }
        match (crate::descriptor::host::buffer_range(view), view) {
            (Some((at, len)), _) => Some(Out::Range(at, at.saturating_add(len.max(1)))),
            (None, View::Unordered(r, _, desc)) => match crate::resource::buffer_bytes(*r as This) {
                Some((base, size)) if desc.is_none() => {
                    Some(Out::Range(base as u64, (base as u64).saturating_add(size.max(1))))
                }
                _ => Some(Out::Texture(*r)),
            },
            (None, View::Placed(true, _, desc)) => {
                Some(Out::Texture((u64::from(desc[10]) | u64::from(desc[11]) << 32) as usize))
            }
            _ => None,
        }
    }

    /// `LARP_AMORTIZE`: what the bound program may store into, and whether
    /// that is all of it. Seen: the root views of its stages, the table
    /// entries each names and those it picks by a root constant (the
    /// plan's `named` and `indexed`, as the pass recorder reads them), and
    /// the heap slots its user data names. Not complete (so the program is
    /// refused, never skipped): it stores through raw addresses; a root
    /// view, a named unordered entry or a picked entry has no view now; a
    /// table it names is not set; it stores into a view reached by an index the bind
    /// cannot evaluate (read from memory, computed: `pipeline::stores_by_picked_view`);
    /// or it can store yet no output was seen.
    fn amortize_outputs(&self, compute: bool) -> crate::amortize::Seen {
        use crate::amortize::Seen;
        #[cfg(test)]
        if let Some(seen) = TEST_OUTPUTS.with(std::cell::Cell::get) {
            return seen();
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return Seen { outs: Vec::new(), complete: false };
        };
        let roots = self.roots_ref(compute);
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This));
        let (mut outs, mut stores) = (Vec::new(), false);
        // Why the outputs are not all seen, said once a program (it is refused from then on).
        let mut why: Option<&str> = None;
        for stage in &p.stages {
            let t = stage.translated();
            stores |= t.stores || t.stores_images || t.stores_by_address;
            if t.stores_by_address {
                why = Some("it stores by address");
            }
            // A view it stores into, reached by an index the bind cannot evaluate (read from memory, computed): its target is not named here.
            if crate::pipeline::stores_by_picked_view(&stage.shader) {
                why = Some("it stores into a view picked by memory");
            }
            for &(slot, _) in &stage.root_uavs {
                if slot >= larp_shader::emit::sites::SLOT_RTAS {
                    continue;
                }
                match roots.get(usize::from(slot)) {
                    Some(&Root::View(address, size)) => {
                        outs.push(crate::amortize::Out::Range(address, address.saturating_add(size.max(4))));
                    }
                    _ => why = Some("a root view it stores into is not set"),
                }
            }
            for table_plan in &stage.plan.tables {
                // (entry, whether it must hold a view: a named unordered one, or a picked one)
                let mut entries: Vec<(u32, bool)> = table_plan
                    .named
                    .iter()
                    .enumerate()
                    .filter_map(|(k, n)| n.map(|kind| (k as u32, kind == ResourceType::Uav)))
                    .collect();
                for index in &table_plan.indexed {
                    let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
                    entries.push((index.byte_offset.wrapping_add(constant << index.shift) / 32, true));
                }
                let Some(&Root::Table(table)) = roots.get(usize::from(table_plan.slot)) else {
                    if entries.iter().any(|e| e.1) {
                        why = Some("a table it stores into is not set");
                    }
                    continue;
                };
                for (k, must) in entries {
                    match (k < LIST_MOST).then(|| crate::descriptor::view(table + u64::from(k) * 32)).flatten() {
                        Some(view) => outs.extend(Self::amortize_view_out(&view)),
                        None if must => why = Some("a table entry it stores into has no view"),
                        None => {}
                    }
                }
            }
            for u in &t.host.user_data {
                if let RootType::Other(_) = u.root {
                    continue;
                }
                let v = self.user_value(compute, u.slot, u.root, u.dword);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(view) = heap.and_then(|h| h.handle(index)).and_then(crate::descriptor::view) {
                    outs.extend(Self::amortize_view_out(&view));
                }
            }
        }
        // A program that can store with no output seen reaches its views by an index it reads from memory.
        if stores && outs.is_empty() {
            why = Some("it stores and no output was seen");
        }
        if let Some(why) = why {
            let hash = p.stages.first().map_or("", |s| s.shader.hash.as_str());
            tracing::info!("amortize: {} is never skipped: {why}", &hash[..hash.len().min(16)]);
        }
        Seen { outs, complete: why.is_none() }
    }

    /// Runs a dispatch on the host. `threads`: x, y and z count threads
    /// (`DispatchX` with the hardware's `USE_THREAD_DIMENSIONS`), else
    /// thread groups.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, threads: bool) {
        // (`LARP_SKIP_EMPTY_WORK`: no group or thread in a dimension, the card would run nothing)
        if emptywork::skip(emptywork::DISPATCH, emptywork::no_groups(x, y, z)) {
            self.omm_unrecorded();
            return;
        }
        if crate::pipeline::is_skipped(self.pipeline as This) {
            self.omm_unrecorded();
            list.draw_counts.dropped();
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // On purpose, not a drop: nothing of it is recorded (`LARP_AMORTIZE`).
        if self.amortized(list, true) {
            self.omm_unrecorded();
            return;
        }
        // The console's structure builder never runs (`crate::bvh`): reached only with its
        // calls not hooked.
        if crate::pipeline::is_builder(self.pipeline as This) {
            list.draw_counts.dropped();
            once!("ray-tracing structure builder: a stage of the console's is dispatched (its calls are not hooked), not run");
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why_of(
                self.pipeline as This,
                "a stage of the console's ray-tracing structure builder, which never runs".to_owned(),
            );
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "dispatch: dropped, no host pipeline"
            );
            list.draw_counts.dropped();
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("dispatch: dropped, with a graphics pipeline");
            return;
        }
        let p = match crate::formalt::of(self.pipeline as usize, p, p) {
            Some(second) => second,
            None => self.spec_select(p),
        };
        if !self.bind(list, p, true) {
            if crate::omm::on() && crate::omm::vet::bakes(p) {
                crate::omm::link::dispatch_not_recorded();
            }
            list.draw_counts.dropped();
            return;
        }
        self.observe_rr_dispatch(p);
        // Opacity micromaps (`crate::omm::link`): the program that holds the card's bake runs it
        // first, in this dispatch's own bindings, when bottom levels wait for it.
        if !self.omm_bake(list, p, crate::omm::link::Path::Direct) {
            list.draw_counts.dropped();
            return;
        }
        if crate::spec::census_on()
            && let Some(s) = p.stages.first()
        {
            crate::spec::census_shape(
                s.shader.hash.trim_end_matches("-spec"),
                self.pipeline as usize,
                0,
                Some([x, y, z]),
                false,
            );
        }
        if crate::shaderprofile::on() {
            crate::shaderprofile::groups([x, y, z]);
            crate::shaderprofile::weigh(Some(("groups", u64::from(x) * u64::from(y) * u64::from(z))));
            // (`LARP_PROGRAM_CAPTURE_CARD`: what a captured dispatch writes, and its images, copied before it)
            crate::shaderprofile::before(list, true);
        }
        let asked = [x, y, z];
        let [x, y, z] = if threads { groups_of(p, asked) } else { asked };
        #[cfg(feature = "diagnostics")]
        if threads {
            let all = |n: [u32; 3]| n.iter().map(|n| u64::from(*n)).product();
            crate::list::note_dispatch_x(all(asked), all([x, y, z]));
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(not(feature = "diagnostics"))]
        list.note_program(|| self.program_text("dispatch"));
        #[cfg(feature = "diagnostics")]
        let recorded = self.record_before(list, true, || format!("dispatch {x}x{y}x{z}"));
        self.read_pixels(list, p, true);
        // `LARP_ABLATE` (measuring): in an `issue ` phase the group's dispatches run nothing, in a
        // `one ` phase one thread group.
        let cut = self.ablate_now();
        let [x, y, z] = crate::ablate::dispatch(cut, [x, y, z]);
        let issued = cut == Cut::Issue && crate::ablate::nothing(list, 2);
        // A program with native code (`crate::native`, `LARP_NATIVE_<HASH8>`, default off: not asked).
        let native = !issued && crate::native::any_on() && self.native_dispatch(list, p, x, y, z);
        if !issued && !native {
        match group_base(p) {
            Some((param, dword)) if x > crate::indirect::PART => {
                // More than the host runs in one dimension: in parts.
                // SAFETY: an open list with everything set; the parameter
                // and dword are the pipeline's.
                unsafe {
                    let mut base = 0;
                    while base < x {
                        compute_dword(list, param, base, dword);
                        list.noted(crate::emptylists::WORK);
                        list.list.Dispatch((x - base).min(crate::indirect::PART), y, z);
                        base += crate::indirect::PART;
                    }
                    compute_dword(list, param, 0, dword);
                }
                self.sent.forget(true, param);
            }
            // SAFETY: an open list with everything set.
            _ => unsafe { list.list.Dispatch(x, y, z) },
        }
        }
        self.read_pixels(list, p, false);
        self.reflection_energy(list, p);
        self.count_finite(list, p);
        #[cfg(feature = "diagnostics")]
        crate::passrec::after(list, recorded);
        // (`LARP_PROGRAM_CAPTURE_CARD`: a captured draw's card-written ranges read back)
        if crate::shaderprofile::on() {
            crate::shaderprofile::after(list);
        }
        #[cfg(feature = "diagnostics")]
        self.note_views(list, true, None);
        if crate::sched::census_on() {
            let groups = u64::from(x) * u64::from(y) * u64::from(z);
            let group_threads = p
                .stages
                .first()
                .and_then(|s| s.translated().threads)
                .map(|g| u64::from(g[0]) * u64::from(g[1]) * u64::from(g[2]))
                .unwrap_or(0);
            let (keys, stores, complete) = self.census_uav_keys(true);
            let hash = p
                .stages
                .first()
                .and_then(|s| u64::from_str_radix(s.shader.hash.get(..16)?, 16).ok())
                .unwrap_or(0);
            crate::sched::dispatch(list.id(), hash, groups, group_threads, &keys, stores, complete);
        }
        if crate::framegraph::armed() {
            self.framegraph_note(list, "dispatch", true, u64::from(x) * u64::from(y) * u64::from(z), &[]);
        }
        list.draw_counts.dispatched();
    }

    /// The dispatch of bound compute pipeline `p` (`x` by `y` by `z` groups) by its program's
    /// native code (`crate::native`), when its switch is on and its contract holds at this
    /// dispatch: true when the work went into the list (native alone, or in check mode the
    /// native code, the translation and the compare), false when the translation is to run as
    /// ever. Every return between the candidate and the work is a counted refusal
    /// (`crate::native::Refusal`).
    fn native_dispatch(&mut self, list: &HostList, p: &HostPipeline, x: u32, y: u32, z: u32) -> bool {
        use crate::native::{self, Refusal};
        let Some(i) = native::candidate(p) else { return false };
        let refuse = |why: Refusal| {
            native::refused(i, why);
            false
        };
        if let Err(why) = native::static_keys(i, p) {
            return refuse(why);
        }
        let Some((param, dwords)) = p.stages[0].user_data else { return refuse(Refusal::Interface) };
        if dwords < 8 {
            return refuse(Refusal::Interface);
        }
        if z != 1 || x == 0 || y == 0 || x > crate::indirect::PART || y > crate::indirect::PART {
            return refuse(Refusal::Shape);
        }
        // The tables the program reads, bound and indexed as the bind made them.
        let heap = match self.heaps[0] {
            0 => return refuse(Refusal::Table),
            h => crate::descriptor::heap(h as This),
        };
        for &slot in native::NATIVES[i].contract.tables {
            let Some(&Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return refuse(Refusal::Table);
            };
            if heap.index(table).is_none() {
                return refuse(Refusal::Table);
            }
        }
        // The views at the program's half places, found as the bind found them.
        for &(slot, dword) in native::NATIVES[i].contract.half_places {
            let Some(&Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return refuse(Refusal::Table);
            };
            if heap.index(table).is_none() {
                return refuse(Refusal::Table);
            }
            match half_place_format(heap, &self.live, table, dword) {
                None => return refuse(Refusal::NoView),
                // R16G16B16A16 FLOAT, UINT, SINT: four 16-bit channels, read as raw halves.
                Some(10 | 12 | 14) => {}
                Some(_) => return refuse(Refusal::Format),
            }
        }
        let mode = native::mode(i);
        let Some(pso) = native::pso(i, native::variant(i), p) else { return refuse(Refusal::Pipeline) };
        // DC-NATIVE-3: a program whose variant reads a prepass's constants: made ready here (a counted
        // refusal before anything is recorded), recorded right before the program's work below.
        let konst = match self.native_konst(i, p) {
            Ok(k) => k,
            Err(why) => return refuse(why),
        };
        if !mode.checks() {
            if let Some(k) = &konst {
                self.native_konst_record(list, p, param, k);
            }
            // SAFETY: an open list; the native pipeline has the bound root signature, whose
            // parameters the bind set.
            unsafe {
                compute_pipeline(&mut self.on_host, list, &pso);
                list.noted(crate::emptylists::WORK);
                list.list.Dispatch(x, y, 1);
            }
            if let Some(k) = &konst {
                crate::barriers::constants_read(list, &k.buffer);
            }
            self.host_pipeline = pso.as_raw() as usize;
            list.keep(&pso);
            native::ran_native(i);
            return true;
        }
        match native::NATIVES[i].contract.check {
            native::CheckKind::Half { .. } => {
                if konst.is_some() {
                    // No half-form program has a prepass (its contract); refused, not guessed.
                    return refuse(Refusal::Konst);
                }
                let Some(compare) = native::compare_variant(i).and_then(|v| native::pso(i, v, p)) else {
                    return refuse(Refusal::Pipeline);
                };
                if !native::fits(x, y) {
                    return refuse(Refusal::TooLarge);
                }
                let Some(scratch) = native::scratch() else { return refuse(Refusal::Scratch) };
                let Some(host) = heap.host() else { return refuse(Refusal::Scratch) };
                let heap_key = std::ptr::from_ref(heap) as usize;
                let Some(slot) = self.single(heap_key, host) else { return refuse(Refusal::Scratch) };
                host.raw_uav_at(slot, &scratch, 0, native::SCRATCH_BYTES);
                let number = native::check_number(i);
                let barrier = [D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }];
                // SAFETY: an open list; the three pipelines have the bound root signature; user-data
                // dwords 5-7 are read by no translation of the program (its contract: dword 4 alone),
                // and are sent again at the next bind.
                unsafe {
                    compute_dword(list, param, slot, 5);
                    compute_dword(list, param, x | y << 16, 6);
                    compute_dword(list, param, number, 7);
                    // (every check uses the same scratch: the one before may still be comparing from it)
                    list.noted(crate::emptylists::BARRIER);
                    list.list.ResourceBarrier(&barrier);
                    compute_pipeline(&mut self.on_host, list, &pso);
                    list.list.Dispatch(x, y, 1);
                    list.list.ResourceBarrier(&barrier);
                    compute_pipeline(&mut self.on_host, list, &p.pso);
                    list.noted(crate::emptylists::WORK);
                    list.list.Dispatch(x, y, 1);
                    list.list.ResourceBarrier(&barrier);
                    compute_pipeline(&mut self.on_host, list, &compare);
                    list.list.Dispatch(x, y, 1);
                }
                self.host_pipeline = compare.as_raw() as usize;
                self.sent.forget(true, param);
                list.keep(&pso);
                list.keep(&compare);
                list.keep(&scratch);
                native::checked(i, number, x * y);
                true
            }
            native::CheckKind::Texel { dword, .. } => {
                // The translation first (its result is the one the title keeps), then the native
                // check variant: it recomputes, compares each value against the translation's texel
                // in place and restores it (shaders/native/native_check.hlsli). Only the 64-byte
                // record is written to the scratch, so any dispatch fits.
                let Some(scratch) = native::scratch() else { return refuse(Refusal::Scratch) };
                let Some(host) = heap.host() else { return refuse(Refusal::Scratch) };
                let heap_key = std::ptr::from_ref(heap) as usize;
                let Some(slot) = self.single(heap_key, host) else { return refuse(Refusal::Scratch) };
                host.raw_uav_at(slot, &scratch, 0, native::SCRATCH_BYTES);
                let number = native::check_number(i);
                let barrier = [D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }];
                if let Some(k) = &konst {
                    self.native_konst_record(list, p, param, k);
                }
                // SAFETY: an open list; both pipelines have the bound root signature; the check
                // dword is read by no translation of the program (its contract), and is sent again
                // at the next bind.
                unsafe {
                    compute_dword(list, param, slot | number << 21, dword);
                    compute_pipeline(&mut self.on_host, list, &p.pso);
                    list.noted(crate::emptylists::WORK);
                    list.list.Dispatch(x, y, 1);
                    list.list.ResourceBarrier(&barrier);
                    compute_pipeline(&mut self.on_host, list, &pso);
                    list.list.Dispatch(x, y, 1);
                }
                if let Some(k) = &konst {
                    crate::barriers::constants_read(list, &k.buffer);
                }
                self.host_pipeline = pso.as_raw() as usize;
                self.sent.forget(true, param);
                list.keep(&pso);
                list.keep(&scratch);
                native::checked(i, number, x * y);
                true
            }
        }
    }

    /// The native candidate of an INDIRECT dispatch of bound compute pipeline `p`
    /// (`crate::native::Indirect`): the same keys as the direct path (static interface, tables
    /// bound), the PSO made with the bound root signature; check mode's scratch and number ready.
    /// Every return between the candidate and the work is a counted refusal. The half form's check
    /// cannot run here (its scratch is sized by the group count, which is on the card); no half-form
    /// program is dispatched indirectly today.
    fn native_indirect(&mut self, list: &HostList, p: &HostPipeline) -> crate::native::Indirect {
        use crate::native::{self, Indirect, Refusal};
        let Some(i) = native::candidate(p) else { return Indirect::No };
        let refuse = |why: Refusal| {
            native::refused(i, why);
            Indirect::No
        };
        if let Err(why) = native::static_keys(i, p) {
            return refuse(why);
        }
        let Some((param, _)) = p.stages[0].user_data else { return refuse(Refusal::Interface) };
        let heap = match self.heaps[0] {
            0 => return refuse(Refusal::Table),
            h => crate::descriptor::heap(h as This),
        };
        for &slot in native::NATIVES[i].contract.tables {
            let Some(&Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return refuse(Refusal::Table);
            };
            if heap.index(table).is_none() {
                return refuse(Refusal::Table);
            }
        }
        let mode = native::mode(i);
        let Some(pso) = native::pso(i, native::variant(i), p) else { return refuse(Refusal::Pipeline) };
        // DC-NATIVE-3: made ready here (a counted refusal before anything is recorded); recorded at
        // the end, before the executions (the title's records, parts and group base unchanged).
        let konst = match self.native_konst(i, p) {
            Ok(k) => k,
            Err(why) => return refuse(why),
        };
        if !mode.checks() {
            if let Some(k) = &konst {
                self.native_konst_record(list, p, param, k);
            }
            return Indirect::Run { i, pso, konst: konst.map(|k| k.buffer) };
        }
        let native::CheckKind::Texel { dword, .. } = native::NATIVES[i].contract.check else {
            return refuse(Refusal::TooLarge);
        };
        let Some(scratch) = native::scratch() else { return refuse(Refusal::Scratch) };
        let Some(host) = heap.host() else { return refuse(Refusal::Scratch) };
        let heap_key = std::ptr::from_ref(heap) as usize;
        let Some(slot) = self.single(heap_key, host) else { return refuse(Refusal::Scratch) };
        host.raw_uav_at(slot, &scratch, 0, native::SCRATCH_BYTES);
        let number = native::check_number(i);
        if let Some(k) = &konst {
            self.native_konst_record(list, p, param, k);
        }
        Indirect::Check { i, pso, param, dword, word: slot | number << 21, number, scratch, konst: konst.map(|k| k.buffer) }
    }

    /// DC-NATIVE-3: the prepass of native program `i` in bound pipeline `p`, made ready (its PSO, a
    /// region of the constants ring, a raw UAV and a CBV slot naming it), when its contract has one
    /// and its mode's variant reads it; `Ok(None)` otherwise. Nothing is recorded here.
    fn native_konst(&mut self, i: usize, p: &HostPipeline) -> Result<Option<crate::native::Konst>, crate::native::Refusal> {
        use crate::native::{self, Refusal};
        let Some(dword) = native::NATIVES[i].contract.konst else { return Ok(None) };
        if !native::mode(i).konst() {
            return Ok(None);
        }
        let Some(prepass) = native::pso(i, "prepass", p) else { return Err(Refusal::Pipeline) };
        let heap = match self.heaps[0] {
            0 => return Err(Refusal::Table),
            h => crate::descriptor::heap(h as This),
        };
        let Some(host) = heap.host() else { return Err(Refusal::Konst) };
        let Some((buffer, offset)) = native::konst_region() else { return Err(Refusal::Konst) };
        let heap_key = std::ptr::from_ref(heap) as usize;
        let Some(uav) = self.single(heap_key, host) else { return Err(Refusal::Konst) };
        let Some(cbv) = self.single(heap_key, host) else { return Err(Refusal::Konst) };
        host.raw_uav_at(uav, &buffer, offset, native::KONST_BYTES);
        host.constant_view_at(cbv, &buffer, offset, native::KONST_BYTES as u32);
        Ok(Some(native::Konst { prepass, buffer, uav, cbv, dword }))
    }

    /// DC-NATIVE-3: records prepass `k` (one thread, under the bound root signature, its region's
    /// UAV slot in its dword), the barrier that makes its writes the program's constants, then
    /// leaves the CBV slot in the dword and `p`'s own pipeline bound (the caller binds what runs,
    /// and after its last dispatch gives the ring back: `barriers::constants_read`).
    fn native_konst_record(&mut self, list: &HostList, p: &HostPipeline, param: u32, k: &crate::native::Konst) {
        // SAFETY: an open list; the prepass has the bound root signature, whose parameters the bind
        // set; the dword is read by no translation of the program (its contract) and is sent again
        // at the next bind (`sent.forget`).
        unsafe {
            compute_dword(list, param, k.uav, k.dword);
            compute_pipeline(&mut self.on_host, list, &k.prepass);
            list.noted(crate::emptylists::WORK);
            list.list.Dispatch(1, 1, 1);
        }
        crate::barriers::written_for_constants(list, &k.buffer);
        // SAFETY: as above.
        unsafe {
            compute_dword(list, param, k.cbv, k.dword);
            compute_pipeline(&mut self.on_host, list, &p.pso);
        }
        self.host_pipeline = p.pso.as_raw() as usize;
        self.sent.forget(true, param);
        list.keep(&k.prepass);
        list.keep(&k.buffer);
    }

    /// With the pass recorder on (`crate::passrec`), before an execution of
    /// the bound pipeline (`what`: the command as recorded): what it reads
    /// is recorded, and what [`crate::passrec::after`] copies of what it
    /// writes.
    #[cfg(feature = "diagnostics")]
    fn record_before(&self, list: &HostList, compute: bool, what: impl FnOnce() -> String) -> Option<crate::passrec::Token> {
        if !crate::passrec::on() {
            return None;
        }
        let p = crate::pipeline::host_pipeline(self.pipeline as This)?;
        let (targets, depth): (&[usize], _) =
            if compute { (&[], None) } else { (&self.targets, Some((self.depth, self.depth_state != DEPTH_READ))) };
        crate::passrec::before(list, p, what, || self.record_views(p, compute), targets, depth)
    }

    /// The views the tables of `p`'s stages name, as the title's records
    /// have them now: each table's entries the stage names and those it
    /// picks by a root constant (a range of several views is named by its
    /// first; a view the program reaches by a heap index it computes is not
    /// here).
    #[cfg(feature = "diagnostics")]
    fn record_views(&self, p: &HostPipeline, compute: bool) -> Vec<crate::passrec::Named> {
        let roots = self.roots_ref(compute);
        let mut out = Vec::new();
        for stage in &p.stages {
            for table_plan in &stage.plan.tables {
                let Some(&Root::Table(table)) = roots.get(usize::from(table_plan.slot)) else {
                    continue;
                };
                let mut entries: Vec<u32> = table_plan
                    .named
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| n.is_some())
                    .map(|(k, _)| k as u32)
                    .collect();
                for index in &table_plan.indexed {
                    let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
                    entries.push(index.byte_offset.wrapping_add(constant << index.shift) / 32);
                }
                entries.sort_unstable();
                entries.dedup();
                for k in entries.into_iter().filter(|&k| k < LIST_MOST) {
                    if let Some(view) = crate::descriptor::view(table + u64::from(k) * 32) {
                        out.push(crate::passrec::Named { stage: stage.shader.stage, slot: table_plan.slot, entry: k, view });
                    }
                }
            }
        }
        out
    }

    /// Before a draw in a frame whose targets are dumped: the grid of
    /// pixels of its first target (`capture::probe_cells`), read now or as
    /// the draw before it on this list left it. With the draw's line in the
    /// frame's operations, for [`State::cells_after`].
    #[cfg(feature = "diagnostics")]
    fn cells_before(&self, list: &HostList) -> Option<(u64, usize, u64)> {
        let target = *self.targets.first()?;
        let texture = crate::resource::host_made(target as This)?;
        let (on, of, slot) = CELLS_READ.with(std::cell::Cell::get);
        let before = if on == std::ptr::from_ref(list) as usize && of == target {
            slot
        } else {
            crate::capture::probe_cells(&list.list, texture)?
        };
        Some((crate::capture::last_op(), target, before))
    }

    /// After the draw [`State::cells_before`] was called for: reads the
    /// grid again and notes the two for the frame's `frame-<n>-cells.txt`.
    #[cfg(feature = "diagnostics")]
    fn cells_after(&self, list: &HostList, before: Option<(u64, usize, u64)>) {
        CELLS_READ.with(|c| c.set((0, 0, 0)));
        let Some((op, target, before)) = before else { return };
        let Some(texture) = crate::resource::host_made(target as This) else { return };
        let Some(after) = crate::capture::probe_cells(&list.list, texture) else { return };
        crate::capture::cells_of_draw(op, target, before, after);
        CELLS_READ.with(|c| c.set((std::ptr::from_ref(list) as usize, target, after)));
    }

    /// With `LARP_DUMP_DRAW_BYTES`, in a frame whose targets are dumped,
    /// after the draw's line in the frame's operations and before the draw:
    /// for each stage whose hash the switch names, the views its program
    /// reads, with where the host holds each one's bytes, to
    /// `capture::draw_bytes` (`frame-<n>-bytes.txt`).
    ///
    /// `arguments`: an indirect execution's record, read with the first
    /// named stage. Of a dispatch only that is read.
    #[cfg(feature = "diagnostics")]
    fn draw_bytes(&self, list: &HostList, arguments: Option<crate::capture::ByteView>) {
        let Some(wanted) = crate::capture::bytes_wanted() else { return };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else { return };
        let mut arguments = arguments;
        // (The draw's line: the dump's own wait adds one.)
        let op = crate::capture::last_op();
        for stage in &p.stages {
            let hash = stage.shader.hash.to_ascii_lowercase();
            let mut entries = wanted.iter().filter(|w| hash.starts_with(w.hash.as_str())).peekable();
            if entries.peek().is_none() {
                continue;
            }
            let follows: Vec<&crate::capture::Follow> = entries.flat_map(|w| &w.follows).collect();
            let (notes, mut views) = if p.compute {
                (vec!["a dispatch: only its arguments are read".to_owned()], Vec::new())
            } else {
                self.bytes_of(stage, &follows)
            };
            if let Some(arguments) = arguments.take() {
                views.insert(0, arguments);
            }
            crate::capture::draw_bytes(list, op, stage.shader.hash.clone(), notes, views);
        }
    }

    /// [`State::draw_bytes`] for one stage of a draw: lines for what is not
    /// read, and the views to read (each with its name in the op record,
    /// its title address, and the host buffer and offset holding its bytes
    /// as the bind found them, or why none is read). Then, per follow, the
    /// source's word and the target's bytes at the offset it gives, or the
    /// bytes of the view its heap pick names.
    #[cfg(feature = "diagnostics")]
    fn bytes_of(
        &self,
        stage: &crate::pipeline::host::Stage,
        follows: &[&crate::capture::Follow],
    ) -> (Vec<String>, Vec<crate::capture::ByteView>) {
        use crate::capture::ByteView;
        // The host buffer, the offset in it, what it is, and the bytes of
        // it from there that hold the view's memory; or why none is read.
        type Host = Result<(ID3D12Resource, u64, String, u64), String>;
        let t = stage.translated();
        let mut notes = Vec::new();
        if t.host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) {
            notes.push("reads title memory by address too: those reads are not listed".to_owned());
        }
        if t.host.root_srvs.contains(&larp_shader::emit::SLOT_STRIDES) {
            notes.push("picks buffers from the view heap by index too: only those user data names are listed".to_owned());
        }
        // A host copy at a title address: its buffer and the address's
        // offset there.
        let copy_at = |s: &crate::shadow::Shadow, address: u64| -> (ID3D12Resource, u64, String, u64) {
            let offset = if crate::drawlean::on() {
                s.offset(address)
            } else {
                // SAFETY: a live buffer.
                let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                s.gpu(address) - base
            };
            let what = format!("copy {} {}", s.id(), s.placement());
            (s.buffer.clone(), offset, what, s.left(address))
        };
        // A buffer view's host bytes: the copy the slot's making finds.
        let buffer_view = |view: &View| -> Option<(u64, u64, Host)> {
            let (address, len) = crate::descriptor::host::buffer_range(view)?;
            let host = match crate::descriptor::host::buffer_copy(view) {
                Some((s, a, _)) => Ok(copy_at(&s, a)),
                None if len == 0 => Err("an empty view".to_owned()),
                None => Err("no host copy".to_owned()),
            };
            Some((address, len, host))
        };
        // (name, title address, view bytes if known, host)
        let mut base: Vec<(String, u64, Option<u64>, Host)> = Vec::new();
        for (views, what) in [(&stage.root_cbvs, "cbv"), (&stage.root_srvs, "srv"), (&stage.root_uavs, "uav")] {
            for &(slot, _) in views {
                if slot >= larp_shader::emit::sites::SLOT_RTAS || larp_shader::emit::is_direct_constant_slot(slot) {
                    continue;
                }
                let name = format!("root{slot} {what}");
                let Some(&Root::View(address, size)) = self.roots_ref(false).get(usize::from(slot)) else {
                    notes.push(format!("{name}: not set"));
                    continue;
                };
                if crate::shadow::in_null_page(address) {
                    notes.push(format!("{name} {address:#x}: a null address (a buffer of zeros)"));
                    continue;
                }
                let block = self
                    .upload_blocks
                    .iter()
                    .find(|b| b.start <= address && address - b.start < b.len);
                let host: Host = match block {
                    // A view inside a block the list handed out: the
                    // block's bytes in the list's upload memory.
                    Some(UploadBlock { start, len, copy: Some((buffer, offset, gpu)) })
                        if what != "uav" && (what == "srv" || (gpu + address - start) % 256 == 0) =>
                    {
                        let into = address - start;
                        Ok((buffer.clone(), offset + into, "list upload block".to_owned(), len - into))
                    }
                    Some(UploadBlock { copy: None, .. }) if what != "uav" => {
                        Err("in a list upload block not yet copied".to_owned())
                    }
                    _ => match crate::shadow::find(address, 1) {
                        None => Err("no host copy".to_owned()),
                        // A root constant view not on 256 bytes of a copy
                        // the GPU does not own: filled in scratch (`root_view`).
                        Some(s) if what == "cbv" && s.gpu(address) % 256 != 0 && !s.owned() => Err(
                            "constants not on 256 bytes of their copy: filled from title memory into list scratch at \
                             submission"
                                .to_owned(),
                        ),
                        Some(s) => Ok(copy_at(&s, address)),
                    },
                };
                base.push((name, address, (size != 0).then_some(size), host));
            }
        }
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let kind = format!("{:?}", u.kind).to_ascii_lowercase();
            let name = format!("s{}+{} {kind}", u.slot, u.table_offset_dwords);
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                notes.push(format!("{name}: table not set"));
                continue;
            };
            match crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) {
                None => notes.push(format!("{name}: no view in the title's slot")),
                Some(View::Constant(address, size)) => {
                    let len = u64::from(size);
                    let on_card = crate::shadow::find(address, len).filter(|s| {
                        let (a, end) = (address as usize, (address + len) as usize);
                        (crate::host::late()
                            && crate::host::flights_write(a, end)
                            && !s.writes_stay()
                            && crate::host::flights_write_only(s, a, end))
                            || ((crate::regions::owned(a, size as usize) || crate::pieces::holds(address, len))
                                && s.owned())
                    });
                    let host = match on_card {
                        // Copied on the card from its host copy, on the list.
                        Some(s) => Ok(copy_at(&s, address)),
                        None => Err("constants: filled from title memory into list scratch at submission".to_owned()),
                    };
                    base.push((name, address, Some(len), host));
                }
                Some(view) => {
                    if let Some((address, len, host)) = buffer_view(&view) {
                        base.push((name, address, Some(len), host));
                    }
                }
            }
        }
        // User data that names a slot of the view heap holding a buffer
        // view (as the op record reads them).
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This));
        for u in &t.host.user_data {
            if let RootType::Other(_) = u.root {
                continue;
            }
            let v = self.user_value(false, u.slot, u.root, u.dword);
            let index = if u.root == RootType::Table { v / 32 } else { v };
            let Some(view) = heap.and_then(|h| h.handle(index)).and_then(crate::descriptor::view) else {
                continue;
            };
            if let Some((address, len, host)) = buffer_view(&view) {
                base.push((format!("u{} heap slot {index}", u.index), address, Some(len), host));
            }
        }
        // The host side of the bytes `by` past a view's first.
        let shift = |host: &Host, by: u64| -> Host {
            match host.clone()? {
                (_, _, what, left) if by >= left => Err(format!("{what}: {by:#x} is past the bytes it holds ({left:#x})")),
                (buffer, offset, what, left) => Ok((buffer, offset + by, what, left - by)),
            }
        };
        let mut views: Vec<ByteView> = base
            .iter()
            .map(|(name, address, len, host)| ByteView {
                label: name.clone(),
                address: *address,
                // A view of unknown length: its first 128 bytes.
                len: len.unwrap_or(128).min(crate::capture::BYTES_SLOT),
                note: len.map(|l| format!("view {l:#x}")).unwrap_or_default(),
                host: host.clone(),
            })
            .collect();
        let named = |n: &str| base.iter().find(|b| b.0.split(' ').next() == Some(n));
        // `len` bytes of a view from byte `by`, in pieces of what one read
        // holds.
        let pieces = |views: &mut Vec<ByteView>, label: &str, note: String, address: u64, host: &Host, by: u64, len: u64| {
            const PIECE: u64 = 128;
            for at in (0..len).step_by(PIECE as usize) {
                views.push(ByteView {
                    label: if at == 0 { label.to_owned() } else { format!("{label} +{at:#x}") },
                    address: address.wrapping_add(by + at),
                    len: (len - at).min(PIECE),
                    note: if at == 0 { note.clone() } else { String::new() },
                    host: shift(host, by + at),
                });
            }
        };
        for f in follows {
            if let Some(pick) = &f.pick {
                let spec = format!("heap@{}", f.source);
                let Some(u) = t
                    .host
                    .user_data
                    .iter()
                    .find(|u| u.index == pick.user && !matches!(u.root, RootType::Other(_)))
                else {
                    notes.push(format!("{spec}: the program has no such user data"));
                    continue;
                };
                let v = u64::from(self.user_value(false, u.slot, u.root, u.dword));
                let slot = v & pick.slot_mask;
                let picked = heap
                    .and_then(|h| h.handle(slot as u32))
                    .and_then(crate::descriptor::view)
                    .and_then(|view| buffer_view(&view));
                let Some((address, len, host)) = picked else {
                    notes.push(format!("{spec}: value {v:#x}, heap slot {slot} holds no buffer view"));
                    continue;
                };
                let by = ((v >> pick.shift) & pick.element_mask).wrapping_mul(f.scale);
                let note = format!(
                    "value {v:#x}: heap slot {slot}, view {address:#x} of {len:#x} bytes, from byte {by:#x}{}",
                    if by >= len { ", past its end" } else { "" }
                );
                pieces(&mut views, &spec, note, address, &host, by, f.len);
                continue;
            }
            let mut spec = format!("{}@{}.{}", f.target, f.source, f.word);
            if f.shift != 0 {
                spec.push_str(&format!(">>{}", f.shift));
            }
            if f.mask != u64::from(u32::MAX) {
                spec.push_str(&format!("&{}", f.mask));
            }
            spec.push_str(&format!("*{}", f.scale));
            if f.count != 1 {
                spec.push_str(&format!("^{}/{}", f.count, f.stride));
            }
            let Some(source) = named(&f.source) else {
                notes.push(format!("{spec}: the program reads no such view"));
                continue;
            };
            // `None`: the heap slot the value names (`slot@`).
            let target = if f.target == "slot" {
                None
            } else {
                let Some(target) = named(&f.target) else {
                    notes.push(format!("{spec}: the program reads no such view"));
                    continue;
                };
                Some(target)
            };
            // Per heap slot named, the elements that name it.
            let mut slots: std::collections::BTreeMap<u64, Vec<u64>> = std::collections::BTreeMap::new();
            let (mut spent, mut unreadable) = (0u64, 0u64);
            for e in 0..f.count {
                let at = e * f.stride + f.word * 4;
                let past = source.2.is_some_and(|l| at + 4 > l);
                if past && f.count > 1 {
                    notes.push(format!("{spec}: element {e} on is past the source view's end"));
                    break;
                }
                if f.count == 1 && target.is_some() {
                    views.push(ByteView {
                        label: format!("{} word {}", f.source, f.word),
                        address: source.1 + at,
                        len: 4,
                        note: if past { "past the view's end".to_owned() } else { String::new() },
                        host: shift(&source.3, at),
                    });
                }
                let mut word = [0u8; 4];
                if !crate::host::read_title((source.1 + at) as *const u8, &mut word) {
                    unreadable += 1;
                    continue;
                }
                let word = u64::from(u32::from_le_bytes(word));
                let by = ((word >> f.shift) & f.mask).wrapping_mul(f.scale);
                let Some(target) = target else {
                    slots.entry(by).or_default().push(e);
                    continue;
                };
                if spent + f.len > crate::capture::FOLLOW_MOST {
                    notes.push(format!("{spec}: elements from {e} on not read (more than the bytes one follow reads)"));
                    break;
                }
                spent += f.len;
                let note = format!(
                    "word {word:#x} -> {by:#x} into the view{}",
                    if target.2.is_some_and(|l| by >= l) { ", past its end" } else { "" }
                );
                let label = if f.count == 1 {
                    format!("{}@{}.{}", f.target, f.source, f.word)
                } else {
                    format!("{}@{}.{}[{e}]", f.target, f.source, f.word)
                };
                pieces(&mut views, &label, note, target.1, &target.3, by, f.len);
            }
            if unreadable > 0 {
                notes.push(format!("{spec}: the source's word is unreadable in {unreadable} element(s)"));
            }
            let view_heap = self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .map(|&h| crate::descriptor::heap(h as This))
                .find(|h| !h.samplers());
            for (index, elements) in &slots {
                let mut named_by: Vec<String> = elements.iter().take(8).map(u64::to_string).collect();
                if elements.len() > 8 {
                    named_by.push(format!("and {} more", elements.len() - 8));
                }
                let what = match (u32::try_from(*index), view_heap) {
                    (Err(_), _) => "past any heap".to_owned(),
                    (_, None) => "no view heap set".to_owned(),
                    (Ok(index), Some(h)) => match h.host() {
                        Some(host) => host.describe_pick(index, h.handle(index)),
                        None => "the view heap has no host heap".to_owned(),
                    },
                };
                notes.push(format!(
                    "{spec}: heap slot {index} (named by {} element(s): {}): {what}",
                    elements.len(),
                    named_by.join(" ")
                ));
            }
        }
        (notes, views)
    }

    /// What a draw or dispatch runs, for the device-removed report of a
    /// build without diagnostics (`HostList::note_program`): its kind and
    /// the pipeline, whose name is its programs'.
    #[cfg(not(feature = "diagnostics"))]
    fn program_text(&self, kind: &str) -> String {
        match crate::pipeline::host_pipeline(self.pipeline as This) {
            Some(p) => format!("{kind} {}", p.name),
            None => kind.to_owned(),
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address, _)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        let _ = write!(text, " {{mem {}}}", self.placements(&kind, compute).join(","));
        // The timing run's slowest programs: everything they bind, said in
        // the report (`crate::copystat::where_wanted`).
        if crate::host::timing_run()
            && let Some(key) = crate::copystat::where_wanted(&text)
        {
            crate::copystat::where_note(key, self.where_text(&kind, compute));
        }
        text
    }

    /// `LARP_WATCH_PICKS` (`crate::pickwatch`): for a stage of `p` that
    /// is the watched program, the slots it picks by the indices in its
    /// table, each with what the host heap holds there now, and the four
    /// floats of its constants.
    #[cfg(feature = "diagnostics")]
    fn watch_picks(&self, p: &HostPipeline, compute: bool) {
        use crate::pickwatch;
        let Some(w) = pickwatch::wanted() else { return };
        if self.heaps[0] == 0 {
            return;
        }
        let heap = crate::descriptor::heap(self.heaps[0] as This);
        let Some(host) = heap.host() else { return };
        // The view the listing names `s<slot>+<dword>`.
        let named = |(slot, dword): pickwatch::Named| match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        };
        for stage in &p.stages {
            let program = stage.shader.hash.to_string();
            if !program.starts_with(&w.hash) {
                continue;
            }
            let t = stage.translated();
            let Some(u) = t.host.user_data.iter().find(|u| u.index == w.user) else { continue };
            let offset = match u.root {
                RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                _ => self.user_value(compute, u.slot, u.root, u.dword),
            };
            let Some(View::Placed(_, _, desc)) = named(w.heap_view) else { continue };
            let table = (u64::from(desc[10]) | u64::from(desc[11]) << 32) + u64::from(offset);
            for &at in &w.offsets {
                let Some(slot) = pickwatch::peek::<u32>(table + u64::from(at)) else { continue };
                let handle = heap.handle(slot);
                if pickwatch::pick_changed(table, at, slot, host.pick_key(slot, handle)) {
                    pickwatch::say_pick(&program, table, at, slot, &host.describe_pick(slot, handle));
                }
            }
            // The floats' view: constants, or a buffer view (the glass reads
            // them from the first record of a buffer view of its draw).
            let floats_at = w.constants.and_then(|(view, byte)| {
                let address = match named(view)? {
                    View::Constant(address, _) => address,
                    view => crate::descriptor::host::buffer_range(&view)?.0,
                };
                Some(address + u64::from(byte))
            });
            if let Some(at) = floats_at
                && let Some(values) = pickwatch::peek::<[f32; 4]>(at)
            {
                pickwatch::floats(&program, table, values);
            }
        }
    }

    /// The heap of the element stride table of the bound view heap
    /// ([`larp_shader::emit::SLOT_STRIDES`]; diagnostics).
    #[cfg(feature = "diagnostics")]
    fn strides_heap(&self) -> Option<String> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        Some(crate::host::heap_kind(heap.host()?.strides_buffer()?))
    }

    /// Everything a command binds, for the timing run's report on the
    /// slowest programs (diagnostics): the command (group counts of a
    /// dispatch; an indirect one's arguments are the card's, written
    /// before it runs, and are not read here), then per stage its root
    /// views and the views its tables name, each with the title range, the
    /// host copy's range and placement ([`crate::shadow::Shadow::placement`])
    /// and the heap its buffer was made in, whether the program may write
    /// it, textures with their size and heap; our directory of title memory
    /// by address with what it numbers, our fault notes and stride table;
    /// a draw's vertex and index buffers.
    #[cfg(feature = "diagnostics")]
    fn where_text(&self, kind: &str, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return format!("{kind}: no host pipeline");
        };
        let copy = |s: &crate::shadow::Shadow| {
            let (start, len) = s.span();
            format!(
                "copy {start:#x}+{len:#x} {} {}{}",
                s.placement(),
                crate::host::heap_kind(&s.buffer),
                if s.writes_pending() { " (shader writes pending)" } else { "" }
            )
        };
        let texture = |r: This| {
            crate::resource::host_made(r).map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!(
                    "texture dim {} {}x{}x{} mips {} f{} {}",
                    d.Dimension.0,
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.MipLevels,
                    d.Format.0,
                    crate::host::heap_kind(t)
                )
            })
        };
        let mut text = format!("{kind} {}", p.name);
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}: stores {} stores-by-address {}", stage.shader.hash, t.stores, t.stores_by_address);
            if t.host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) {
                let _ = write!(text, "; reads title memory by address: {}", crate::memory::where_text());
            }
            if t.host.root_srvs.contains(&larp_shader::emit::SLOT_STRIDES) {
                let _ = write!(
                    text,
                    "; picks buffers from the view heap by index (any buffer view of the heap; not listed), stride table {}",
                    self.strides_heap().unwrap_or_else(|| "none".into())
                );
            }
            for (views, what) in [(&stage.root_cbvs, "cbv"), (&stage.root_srvs, "srv"), (&stage.root_uavs, "uav (written)")] {
                for &(slot, _) in views {
                    if slot >= larp_shader::emit::sites::SLOT_RTAS || larp_shader::emit::is_direct_constant_slot(slot) {
                        continue;
                    }
                    match self.roots_ref(compute).get(usize::from(slot)) {
                        Some(&Root::View(address, size)) => {
                            let host = crate::shadow::find(address, 1).map(|s| copy(&s)).unwrap_or_else(|| "no copy".into());
                            let _ = write!(text, "; root {slot} {what} {address:#x} size {size:#x}: {host}");
                        }
                        _ => {
                            let _ = write!(text, "; root {slot} {what} not set");
                        }
                    }
                }
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
                let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    let _ = write!(text, "; table {}+{} {:?} not set", u.slot, u.table_offset_dwords, u.kind);
                    continue;
                };
                let view = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4);
                let what = match &view {
                    None => "no view".to_owned(),
                    Some(View::Constant(address, size)) => format!("constants {address:#x} size {size:#x} (scratch: up)"),
                    Some(v) => match crate::descriptor::host::buffer_copy(v) {
                        Some((s, address, len)) => format!("buffer {address:#x} size {len:#x}: {}", copy(&s)),
                        None => match v {
                            View::Shader(r, _) | View::Unordered(r, ..) => {
                                texture(*r as This).unwrap_or_else(|| describe(Some(v)))
                            }
                            _ => describe(Some(v)),
                        },
                    },
                };
                let written = matches!(view, Some(View::Unordered(..)) | Some(View::Placed(true, ..)));
                let _ = write!(
                    text,
                    "; table {}+{} {:?}{}: {what}",
                    u.slot,
                    u.table_offset_dwords,
                    u.kind,
                    if written { " (written)" } else { "" }
                );
            }
        }
        if !compute {
            for (slot, v) in self.vertex.iter().enumerate() {
                if p.slots & 1 << slot != 0 && v.address != 0 {
                    let host = crate::shadow::find(v.address, u64::from(v.size.max(1)))
                        .map(|s| copy(&s))
                        .unwrap_or_else(|| "no copy".into());
                    let _ = write!(text, "; vertex {slot} {:#x} size {:#x}: {host}", v.address, v.size);
                }
            }
            if kind.starts_with("indexed") {
                let host = crate::shadow::find(self.index.address, u64::from(self.index.size.max(1)))
                    .map(|s| copy(&s))
                    .unwrap_or_else(|| "no copy".into());
                let _ = write!(text, "; index {:#x} size {:#x}: {host}", self.index.address, self.index.size);
            }
            for &t in &self.targets {
                if let Some(d) = texture(t as This) {
                    let _ = write!(text, "; target {d}");
                }
            }
            if let Some(d) = texture(self.depth as This) {
                let _ = write!(text, "; depth {d}");
            }
        }
        text
    }

    /// Where the buffer memory a command reads lives (diagnostics, for the
    /// timing run's sums by placement, `crate::copystat`): for its root
    /// views, vertex and index buffers and the buffer views of its tables,
    /// each host copy's [`crate::shadow::Shadow::placement`], and "up" for
    /// constant buffer views of tables (filled in scratch memory, or on the
    /// card behind flights). Views picked by index from the heap are not
    /// looked at.
    #[cfg(feature = "diagnostics")]
    fn placements(&self, kind: &str, compute: bool) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = Vec::new();
        let mut add = |what: &'static str| {
            if !out.contains(&what) {
                out.push(what);
            }
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return Vec::new();
        };
        for stage in &p.stages {
            // Our own buffers of a program that reads title memory by
            // address or picks buffers from the heap by index.
            let host = &stage.translated().host;
            if host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) {
                match crate::memory::directory_in_pc() {
                    Some(true) => add("dir-pc"),
                    Some(false) => add("dir-card"),
                    None => {}
                }
            }
            if host.root_uavs.contains(&larp_shader::emit::SLOT_FAULTS) {
                add("faults-pc");
            }
            if host.root_srvs.contains(&larp_shader::emit::SLOT_STRIDES)
                && self.strides_heap().is_some_and(|h| h.contains("PC memory"))
            {
                add("strides-pc");
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address, _)) = self.roots_ref(compute).get(usize::from(slot))
                    && let Some(s) = crate::shadow::find(*address, 1)
                {
                    add(s.placement());
                }
            }
            for u in stage.translated().used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
                let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    continue;
                };
                match crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) {
                    Some(View::Constant(..)) => add("up"),
                    Some(view) => {
                        if let Some((s, _, _)) = crate::descriptor::host::buffer_copy(&view) {
                            add(s.placement());
                        }
                    }
                    None => {}
                }
            }
        }
        if !compute {
            for (slot, v) in self.vertex.iter().enumerate() {
                if p.slots & 1 << slot != 0
                    && v.address != 0
                    && let Some(s) = crate::shadow::find(v.address, u64::from(v.size.max(1)))
                {
                    add(s.placement());
                }
            }
            if kind.starts_with("indexed")
                && let Some(s) = crate::shadow::find(self.index.address, u64::from(self.index.size.max(1)))
            {
                add(s.placement());
            }
        }
        out
    }

    /// LARP_MESH_REPACK=census: record the raw runtime facts of a mesh draw (MAX 19:1x) —
    /// the program hash, group count, the mesh stage's user-data dwords (incl. offset 0xc0
    /// and the dword feeding s21/s28), and each root buffer's GPU VA/size/descriptor plus a
    /// bounded copy of its first records (the candidate meshlet records and the bytes the
    /// vertex-index loads hit). Rate-limited per program (one a minute); every census-target
    /// program that draws emits a line, so zero lines = not observed. No layout needed: the
    /// layout is recovered FROM these lines after the run.
    fn mesh_repack_census(&mut self, groups: Option<u32>) {
        if !crate::mesh_repack::census_mode() {
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else { return };
        if !p.mesh {
            return;
        }
        let Some(stage) = p.stages.iter().find(|s| s.shader.stage == "mesh") else { return };
        let hash = stage.shader.hash.clone();
        if !crate::mesh_repack::record_due(&hash) {
            return;
        }
        let roots = self.roots_ref(false);
        let (user_data, user_data_why) = match stage.user_data {
            Some((param, _)) => match roots.get(param as usize) {
                Some(c @ (Root::Constants(_) | Root::Short { .. } | Root::Four(_))) if !c.words().is_empty() => (c.words().to_vec(), String::new()),
                Some(Root::Constants(_) | Root::Short { .. } | Root::Four(_)) => (Vec::new(), format!("root {param} holds no constants")),
                Some(Root::Table(_)) => (Vec::new(), format!("root {param} is a table, not constants")),
                Some(Root::View(..)) => (Vec::new(), format!("root {param} is a view, not constants")),
                Some(Root::None) => (Vec::new(), format!("root {param} is not set")),
                None => (Vec::new(), format!("root {param} is past the {} roots bound", roots.len())),
            },
            None => (Vec::new(), "the mesh stage maps no user-data root".to_owned()),
        };
        let describe_roots = roots
            .iter()
            .enumerate()
            .map(|(k, r)| match r {
                Root::None => format!("{k}:none"),
                Root::Table(a) => format!("{k}:table@{a:#x}"),
                Root::Constants(_) | Root::Short { .. } | Root::Four(_) => {
                    let c = r.words();
                    format!("{k}:constants={:?}", &c[..c.len().min(64)])
                }
                Root::View(a, n) => format!("{k}:view@{a:#x}+{n}"),
            })
            .collect::<Vec<_>>()
            .join(" ");
        let mut buffers = Vec::new();
        for &(title_param, slot) in stage.root_srvs.iter().chain(stage.root_cbvs.iter()) {
            if let Some(&Root::View(address, size)) = roots.get(slot as usize) {
                #[cfg(feature = "diagnostics")]
                let desc = crate::resource::describe_at(address, None);
                #[cfg(not(feature = "diagnostics"))]
                let desc = format!("va={address:#x} size={size}");
                buffers.push(crate::mesh_repack::BufferFact {
                    title_param,
                    slot,
                    address,
                    size,
                    desc,
                    first_dwords: crate::mesh_repack::first_dwords(address, size),
                });
            }
        }
        // GPU-RECOMPILE-2: every other root view of the signature too (title_param 254 = a root
        // the stage does not map): m-census 12-11 recorded only the stage's SRV, the vertex
        // attribute blob; the meshlet records (MESH-ALLOC-2: s[0:3] from user data 0xc0) were
        // not among the recorded buffers. Copies only for hot programs (bounded).
        let hot = crate::mesh_repack::is_hot(&hash);
        if hot {
            for (slot, r) in roots.iter().enumerate() {
                if let Root::View(address, size) = *r
                    && !buffers.iter().any(|b| b.slot == slot as u32)
                {
                    buffers.push(crate::mesh_repack::BufferFact {
                        title_param: 254,
                        slot: slot as u32,
                        address,
                        size,
                        desc: format!("va={address:#x} size={size} (a root the mesh stage does not map)"),
                        first_dwords: crate::mesh_repack::first_dwords(address, size),
                    });
                }
                // the buffer views of a table's first 16 descriptors (32 bytes each: the console
                // program's user-data descriptor loads at 0xa0 / 0xc0 / 0x180 are entries 5 / 6 / 12)
                // (title_param 253 = table entry; slot = root * 100 + entry)
                if let Root::Table(table) = *r {
                    for e in 0..16u64 {
                        let Some(view) = crate::descriptor::view(table + e * 32) else { continue };
                        let Some((address, size)) = crate::descriptor::host::buffer_range(&view) else { continue };
                        buffers.push(crate::mesh_repack::BufferFact {
                            title_param: 253,
                            slot: slot as u32 * 100 + e as u32,
                            address,
                            size,
                            desc: format!("va={address:#x} size={size} (table root {slot} entry {e})"),
                            first_dwords: crate::mesh_repack::first_dwords(address, size),
                        });
                    }
                }
            }
        }
        crate::mesh_repack::record_census(&crate::mesh_repack::CensusFacts {
            hot,
            hash,
            groups,
            user_data,
            user_data_why,
            roots: describe_roots,
            buffers,
            planted: false,
        });
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32, key: usize) {
        // (`LARP_SKIP_EMPTY_WORK`: no groups)
        if emptywork::skip(emptywork::MESH, x == 0) {
            return;
        }
        if self.masked_out() {
            return;
        }
        if crate::sched::census_on() {
            crate::sched::mesh_dispatch();
            crate::sched::draw_in(list.id());
        }
        if crate::framegraph::armed() {
            self.framegraph_note(list, "draw", false, u64::from(x), &[]);
        }
        // LARP_MESH_REPACK=census: record the raw runtime facts of this mesh draw (no
        // layout needed); the layout is recovered from these lines after the run.
        self.mesh_repack_census(Some(x));
        // LARP_MESH_SPLIT_GROUPS: one meshlet -> two mesh groups (the split shader
        // emits half the primitives a group, reading meshlet groupId>>1).
        let x = if larp_shader::emit::xcost::split_groups() { x.saturating_mul(2) } else { x };
        // More than 65,535 groups in a dimension is undefined on the host
        // (D3D12's limit); cut to that, said once.
        let x = if x > 65_535 {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(groups = x, "a mesh dispatch over 65,535 groups is cut to 65,535"));
            65_535
        } else {
            x
        };
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        // (`LARP_LIST7_DIRECT`, #2416: the list's own `list7` is a List6, no QueryInterface per
        // mesh draw)
        let own6: &ID3D12GraphicsCommandList6 = &list.list7;
        let prepared = if !larp_shader::emit::xcost::split_groups() {
            match (!crate::pipeline::is_skipped(self.pipeline as This))
                .then(|| crate::pipeline::host_pipeline(self.pipeline as This))
                .flatten()
            {
                Some(p) if !p.compute && p.mesh => {
                    // (`LARP_ABLATE`: the prepass of a draw that runs less runs less too)
                    let cut = self.ablate_now();
                    let ran = cut.runs(crate::ablate::Kind::Mesh, x, 1).0;
                    self.prepare_mesh(list, p, Some(x), |l| {
                        if cut != Cut::Issue || !crate::ablate::nothing(l, 2) {
                            // SAFETY: an open list with the compute form and its roots bound.
                            l.noted(crate::emptylists::WORK);
                            unsafe { l.list.Dispatch(ran, 1, 1) }
                        }
                    })
                }
                // (a held run's compute pass draws nothing; its thin pass takes no queued
                // binding for it either)
                _ if self.prepass_pass == PrepassPass::Compute => Prepare::Dropped,
                _ => self.prepare_for(list, false, true),
            }
        } else if self.prepass_pass == PrepassPass::Compute {
            Prepare::Dropped
        } else {
            self.prepare_for(list, false, true)
        };
        if self.prepass_pass == PrepassPass::Compute {
            return;
        }
        if prepared == Prepare::MaskedOut {
            return;
        }
        if crate::shaderprofile::on() {
            crate::shaderprofile::groups([x, 1, 1]);
            crate::shaderprofile::weigh(Some(("groups", u64::from(x))));
            crate::shaderprofile::before(list, false);
        }
        let ran = prepared == Prepare::Ready
            && match if crate::list7direct::on() {
                Ok(std::borrow::Cow::Borrowed(own6))
            } else {
                list.list.cast::<ID3D12GraphicsCommandList6>().map(std::borrow::Cow::Owned)
            } {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    #[cfg(not(feature = "diagnostics"))]
                    list.note_program(|| self.program_text("mesh"));
                    #[cfg(feature = "diagnostics")]
                    self.draw_bytes(list, None);
                    #[cfg(feature = "diagnostics")]
                    let cells = self.cells_before(list);
                    #[cfg(feature = "diagnostics")]
                    let recorded = self.record_before(list, false, || format!("mesh {x}"));
                    let program = if crate::drawcounts::on() { crate::pipeline::host_pipeline(self.pipeline as This) } else { None };
                    let counted = crate::drawcounts::begin(list, program);
                    let x = crate::ablate::direct(self.ablate_cut, crate::ablate::Kind::Mesh, x, 1).0;
                    if self.ablate_cut != Cut::Issue || !crate::ablate::nothing(list, 10) {
                        // SAFETY: an open list with everything set.
                        unsafe { l6.DispatchMesh(x, 1, 1) };
                    }
                    crate::drawcounts::end(list, counted);
                    if crate::mesh_batch::on() {
                        self.mesh_batch_note(key, Some(x));
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::passrec::after(list, recorded);
                    // (`LARP_PROGRAM_CAPTURE_CARD`: a captured draw's card-written ranges read back)
                    if crate::shaderprofile::on() {
                        crate::shaderprofile::after(list);
                    }
                    #[cfg(feature = "diagnostics")]
                    self.cells_after(list, cells);
                    #[cfg(feature = "diagnostics")]
                    self.note_views(list, false, None);
                    list.draw_counts.drew();
                    true
                }
                Err(_) => false,
            };
        self.queried(list, ran);
        if !ran {
            // (RECOMP-1, `shaderprofile/drawinputs.rs`: a captured draw's copies go with it all the same)
            if crate::shaderprofile::on() {
                crate::shaderprofile::not_drawn(list);
            }
            list.draw_counts.dropped();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// (OWN-LEADS-1 C) `LARP_MESH_BATCH=count`: a mesh draw recorded on the list `key` (the
    /// title's list pointer), with its pipeline and a digest of its graphics root arguments.
    pub(crate) fn mesh_batch_note(&self, key: usize, groups: Option<u32>) {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.graphics.hash(&mut h);
        let threads = groups.and_then(|_| {
            let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
            pipeline.stages.iter().find(|s| s.shader.stage == "mesh")?.shader.cached_mesh_threads()
        });
        crate::mesh_batch::mesh(key, self.pipeline as usize, h.finish(), groups, threads);
    }

    /// The title's bind point a binding reads (0 graphics, 1 compute): a mesh prepass's
    /// compute form reads the draw's graphics state ([`PrepassBind`]).
    fn title_point(&self, compute: bool) -> usize {
        usize::from(compute && !self.prepass.title_graphics)
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        // A mesh prepass binds the draw's graphics state to its compute form.
        if compute && !self.prepass.title_graphics {
            &self.compute
        } else {
            &self.graphics
        }
    }

    /// Where the `count` dwords from `byte_offset` of a table's view lie in the title's memory.
    fn probe_view_address(&self, compute: bool, slot: u8, table_offset_dwords: u32, byte_offset: u64, count: usize) -> Option<u64> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        let view = crate::descriptor::view(table + u64::from(table_offset_dwords) * 4)?;
        let want = (count * 4) as u64;
        let addr = match view {
            View::Constant(addr, size) => (byte_offset + want <= u64::from(size)).then_some(addr)?,
            View::Placed(_, _, desc) => u64::from(desc[10]) | (u64::from(desc[11]) << 32),
            _ => match crate::descriptor::host::buffer_range(&view) {
                Some((addr, size)) if byte_offset + want <= size => addr,
                _ => return None,
            },
        };
        Some(addr + byte_offset)
    }

    fn probe_view_words(
        &self,
        compute: bool,
        slot: u8,
        table_offset_dwords: u32,
        byte_offset: u64,
        count: usize,
    ) -> Vec<u32> {
        let Some(at) = self.probe_view_address(compute, slot, table_offset_dwords, byte_offset, count) else {
            return Vec::new();
        };
        let mut bytes = vec![0u8; count * 4];
        if !crate::host::read_into(at as *const u8, &mut bytes) {
            return Vec::new();
        }
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// STATICVIEW-1: points each static view of `stage` (`larp_shader::emit::StaticView`) at the
    /// heap slot the stage's lists hold for its entry ([`Self::stage_word`], made at this bind:
    /// the word its heap pick read; `listed`: they were made), the null slot where there is none
    /// ([`static_view_slot`], counted). False without a host view heap (the dispatch is dropped,
    /// as a stage's lists are then).
    fn bind_static_views(&mut self, list: &HostList, stage: &crate::pipeline::host::Stage, compute: bool, listed: bool) -> bool {
        let host = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        };
        let Some(host) = host else {
            return false;
        };
        let (null, slots) = (host.title_null(), host.slots());
        let mut bound = 0u64;
        for &(sv, param) in &stage.static_views {
            let word = if listed { self.stage_word(compute, sv.table_param, sv.entry * 8) } else { None };
            let (slot, found) = static_view_slot(word, null, slots);
            bound += u64::from(found);
            let gpu = host.gpu_handle(slot);
            // SAFETY: an open list; the slot is in the bound view heap, and the list holds what the
            // stage's lists name until it ends (`crate::descriptor::stage`'s order of lists).
            unsafe { self.sent.set(list, compute, param, Arg::Table, gpu.ptr) };
        }
        let n = stage.static_views.len() as u64;
        STATIC_BINDS.fetch_add(1, Ordering::Relaxed);
        STATIC_BOUND.fetch_add(bound, Ordering::Relaxed);
        STATIC_MISSING.fetch_add(n - bound, Ordering::Relaxed);
        once!(
            program = %stage.shader.hash,
            views = n,
            at_their_slot = bound,
            "LARP_STATIC_VIEW_PROMO: acting, the first stage bound with static views (each a one-view table at the slot its list holds)"
        );
        true
    }

    fn resolve_table_resource(
        &self,
        compute: bool,
        slot: u8,
        offset_dwords: u32,
    ) -> Option<(usize, ID3D12Resource, D3D12_RESOURCE_DESC)> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        let view = crate::descriptor::view(table + u64::from(offset_dwords) * 4)?;
        let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
        let resource = match view {
            View::Shader(r, _) | View::Unordered(r, ..) => r,
            _ => return None,
        };
        let host_res = crate::resource::host_resource(resource as This)?;
        // SAFETY: live D3D12 resource.
        let desc = unsafe { host_res.GetDesc() };
        Some((resource, host_res.clone(), desc))
    }

    /// The table bound where the program of `stage` has the console user-data dword `index`.
    fn compute_table(&self, stage: &crate::pipeline::host::Stage, index: u32) -> Option<u64> {
        let data = &stage.translated().host.user_data;
        let slot = data.iter().find(|u| u.index == index && u.root == RootType::Table)?.slot;
        match self.roots_ref(true).get(usize::from(slot)) {
            Some(&Root::Table(table)) => Some(table),
            _ => None,
        }
    }

    /// `LARP_FINITE_COUNT=<program>:<table>:<byte>` (`crate::rr::finite`): after the dispatch of `p`,
    /// the values that are no number or negative in the images it names. Off, nothing is recorded.
    fn count_finite(&mut self, list: &HostList, p: &HostPipeline) {
        use crate::rr::finite::{image, of, refused};
        let Some(stage) = p.stages.first() else { return };
        let mut recorded = false;
        for item in of(stage.shader.hash.as_str()) {
            let Some(table) = self.compute_table(stage, item.table) else {
                refused(item, "the program has no table at that user-data dword");
                continue;
            };
            let view = crate::descriptor::view(table + u64::from(item.byte));
            let view = view.map(|v| crate::descriptor::host::placed_texture(&v).unwrap_or(v));
            let (resource, desc, written) = match view {
                Some(View::Unordered(resource, _, desc)) => (resource, desc, true),
                Some(View::Shader(resource, desc)) => (resource, desc, false),
                _ => {
                    refused(item, "that entry is no image object");
                    continue;
                }
            };
            match crate::resource::host_copy_made(resource as This) {
                Some(copy) => recorded |= image(list, item, &copy, desc.as_ref(), written),
                None => refused(item, "the image has no host texture"),
            }
        }
        if recorded {
            self.after_foreign(list);
        }
    }

    /// `LARP_READ_PIXELS` (`crate::readpixels`): what the dispatch of `p` being recorded writes and
    /// reads, copied for the recorded frames, `before` its work or after it.
    fn read_pixels(&mut self, list: &HostList, p: &HostPipeline, before: bool) {
        use crate::readpixels::{What, buffer, image, near, of, refused, words};
        if !near() {
            return;
        }
        let Some(stage) = p.stages.first() else { return };
        for (i, item) in of(stage.shader.hash.as_str()) {
            if before && !item.what.before() {
                continue;
            }
            let Some(table) = self.compute_table(stage, item.table) else {
                refused(i, "the program has no table at that user-data dword");
                continue;
            };
            match (&item.what, crate::descriptor::view(table + u64::from(item.byte))) {
                (What::Buffer { part, .. }, Some(view)) => {
                    match crate::descriptor::host::buffer_copy(&view) {
                        Some((shadow, address, len)) => match shadow.offset_in(address) {
                            Some(at) => buffer(list, i, &shadow, (at, len), *part, before),
                            None => refused(i, "the view lies outside the card's copy of the buffer"),
                        },
                        None => refused(i, "that entry is no buffer view with a copy on the card"),
                    }
                }
                (What::Image { part, .. }, Some(View::Unordered(resource, _, desc))) => {
                    match crate::resource::host_copy_made(resource as This) {
                        Some(copy) => image(list, i, &copy.texture, desc.as_ref(), None, *part, before),
                        None => refused(i, "the image has no host texture"),
                    }
                }
                (What::Image { part, .. }, Some(View::Shader(resource, desc))) => {
                    match crate::resource::host_copy_made(resource as This) {
                        Some(copy) => image(list, i, &copy.texture, desc.as_ref(), Some(&copy), *part, before),
                        None => refused(i, "that entry is no image with a host texture"),
                    }
                }
                (What::Words(at), Some(View::Constant(address, size))) => {
                    let own = self
                        .heap_of(table)
                        .and_then(|heap| heap.host())
                        .and_then(|host| own_constants(list, host, &mut self.memo, address, size));
                    match own {
                        Some((buffer, offset, _)) => words(list, i, (&buffer, offset), size, at),
                        None => refused(i, "the constants were not found on the card"),
                    }
                }
                (What::Image { .. }, _) => refused(i, "that entry is no image object"),
                (What::Words(_), _) => refused(i, "that entry is no constant view"),
                (What::Buffer { .. }, None) => refused(i, "that entry holds no view"),
            }
        }
    }

    fn observe_rr_dispatch(&self, p: &HostPipeline) {
        if crate::glasshistory::on() {
            for s in &p.stages {
                crate::glasshistory::dispatched(&s.shader.hash, || s.translated().replaced);
            }
        }
        self.note_reflection_rays(p);
        if !crate::rr::asked() {
            return;
        }
        if crate::rr::camera::on()
            && let Some((by, slot, byte)) = p.stages.first().and_then(|s| crate::rr::camera::source(&s.shader.hash))
            && let Some(at) = self.probe_view_address(true, slot, byte / 4, 0, 51)
        {
            crate::rr::camera::bound(by, at);
        }
        if p.stages.iter().any(|s| s.shader.hash == "71883e40620a567a") {
            let words = self.probe_view_words(true, 1, 152, 0, 120);
            if !words.is_empty() {
                if crate::rr::camera::on()
                    && let Some(at) = self.probe_view_address(true, 1, 152, 0, 120)
                {
                    crate::rr::camera::noted(at, &words);
                }
                crate::rr::note_view(&words);
            }
        }
        if p.stages.iter().any(|s| s.shader.hash == "63381c3250b287fa")
            && let Some((resource, _, _)) = self.resolve_table_resource(true, 1, crate::rr::sources::filter_image() / 4)
        {
            crate::rr::note_hit_distance(resource);
        }
        // `LARP_RR_SOURCES`: the same two where the title's reflection filters are patched out.
        if crate::rr::sources::camera()
            && p.stages.iter().any(|s| s.shader.hash == crate::rr::sources::PROBES)
        {
            let words = self.probe_view_words(true, 1, crate::rr::sources::PROBES_VIEW / 4, 0, 120);
            if !words.is_empty() {
                crate::rr::sources::probes_view(&words);
            }
        }
        if crate::rr::sources::hits()
            && p.stages.iter().any(|s| s.shader.hash == crate::rr::sources::TRACE)
            && let Some((resource, _, _)) = self.resolve_table_resource(true, 1, crate::rr::sources::TRACE_HIT / 4)
        {
            if crate::rr::sources::glass() || crate::rr::sources::far() {
                let path = p.stages.first().and_then(|s| {
                    let data = &s.translated().host.user_data;
                    let at = data.iter().find(|u| u.index == crate::rr::sources::TRACE_PATH && u.root == RootType::Constants)?;
                    Some(self.user_value(true, at.slot, RootType::Constants, at.dword))
                });
                let rays = self.resolve_table_resource(true, 1, crate::rr::sources::TRACE_RAYS / 4).map(|r| r.0);
                crate::rr::sources::trace_path(path, resource, rays);
            } else {
                crate::rr::sources::trace_hit(resource);
            }
        }
    }
    /// The host slot of the title's slot that the table entry `u` names,
    /// made from the title's record, and the memory of its view made
    /// readable for the draw.
    fn table_entry(&self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        if let Some(view) = host.mirror(index, handle, true) {
            // Why the slot reads nothing: as made now, or as made before.
            #[cfg(feature = "diagnostics")]
            {
                let now = crate::nullviews::last();
                let why = if now != 0 { now } else { host.null_why(index) };
                crate::nullviews::note(why, u.slot, u.table_offset_dwords, &view);
            }
            readable(list, u.kind, &view, None);
            #[cfg(feature = "diagnostics")]
            if crate::descriptor::host::is_texture_view(&view) {
                crate::texlevels::bind(std::ptr::from_ref(list) as usize, handle);
            }
        }
    }

    /// Whether the table entry `u` names lies at or past the host heap's
    /// count: the title's slot there has no host slot of its own.
    fn past_host(&self, u: &UsedResource, compute: bool) -> bool {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return false;
        };
        let end = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(table) else {
            return false;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
            return false;
        };
        index >= host.count()
    }

    /// For a stage that reads no table through lists: the host slots of
    /// the entries `used` names in sampler tables, made from the title's
    /// records. (The translator reads every view descriptor of a table
    /// through the stage's lists; such a stage reads samplers alone through
    /// its tables.)
    fn sampler_tables(&self, list: &HostList, used: &[UsedResource], compute: bool) {
        #[cfg(feature = "diagnostics")]
        let _whole = {
            use crate::descriptor::host::drawstat;
            drawstat::span(drawstat::TABLES, drawstat::TABLES_T)
        };
        // (The plan's entries read through tables.)
        for u in used {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            if self.heap_of(table).is_some_and(|h| h.samplers()) && !self.past_host(u, compute) {
                self.table_entry(list, u, compute);
            }
        }
    }

    /// The view tables the stage of `t` reads, as lists of host view slots
    /// in the host list's scratch memory ([`Built`]). Returns the handle of
    /// the raw view of the scratch chunk that holds them (`t<SLOT_TABLES>`)
    /// and puts into `made`, by root parameter, each table's user-data
    /// dword: its list's byte offset in the chunk times 8. None if the stage
    /// cannot run (no view heap, a table nothing described, no scratch
    /// memory, no single slot); `made` is then as it was. `plan`: the
    /// stage's tables, as its host pipeline laid them out.
    fn table_lists(
        &mut self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        made: &mut Vec<(u8, u32)>,
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        #[cfg(feature = "diagnostics")]
        let _whole = (drawstat::span(drawstat::TABLES, drawstat::TABLES_T), drawstat::span(drawstat::LIST_BINDS, drawstat::LIST_T));
        let mut words = std::mem::take(&mut self.scratch.words);
        let mut starts = std::mem::take(&mut self.scratch.starts);
        let mut selected = std::mem::take(&mut self.scratch.selected);
        words.clear();
        starts.clear();
        let lists = (&mut words, &mut starts, &mut selected);
        let handle = self.stage_lists(list, t, plan, compute, made, lists);
        self.scratch.words = words;
        self.scratch.starts = starts;
        self.scratch.selected = selected;
        #[cfg(feature = "diagnostics")]
        if handle.is_none() {
            drawstat::add(drawstat::LIST_DROPPED, 1);
        }
        handle
    }

    /// [`State::table_lists`], with the bind's vectors: the words of the
    /// stage's own lists, where it reads each table's list, the entries a
    /// table selects.
    ///
    /// A table's list is built at the first bind that reads it and found at
    /// later ones ([`State::stand`]). The stage reads it as it is, unless it
    /// is shown the unsigned twin of a view at an entry (`crate::halves`),
    /// reads an entry named by its bytes' place that its program does not
    /// take so ([`bytes_word`]), or names or selects an entry at or past the
    /// table's size: then it reads a list of its own, made at this bind, the
    /// table's with the twins and those entries' views in place and the null
    /// slot past the table's end.
    ///
    /// The stage reads its lists through one raw view of a scratch chunk: a
    /// list that lies in another chunk than the bind's is copied into it,
    /// its words only, and lies there from then on.
    fn stage_lists(
        &mut self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        made: &mut Vec<(u8, u32)>,
        (words, starts, selected): (&mut Vec<u32>, &mut Vec<Placed>, &mut Vec<u32>),
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let Some(heap) = (match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        }) else {
            once!("draw: dropped, a stage reads its tables through lists without a bound view heap");
            return None;
        };
        let host = heap.host()?;
        let heap_key = std::ptr::from_ref(heap) as usize;
        let staged_here = crate::descriptor::stage::region_in(&host.heap);
        // Live from here, before any look at a staged view
        // (`crate::descriptor::stage::Live`): what the lists name and made
        // readable stands while the state stays live.
        let live = self.live.begin();
        self.seen.begin(list, live);
        // The counts the lists stand under, before any record's slot is
        // loaded: a count that moves after this is found moved at the next
        // bind.
        let now = {
            let moved = crate::descriptor::stage::moved();
            self.seen.refreshes_now(list);
            self.seen.textures_now(list);
            self.seen.objects_now();
            Counts {
                moved,
                buffers: self.seen.buffers_emptied,
                textures: self.seen.textures_emptied,
                objects: self.seen.objects_emptied,
            }
        };
        if !t.host.half_views.is_empty() {
            crate::halves::add(crate::halves::N::Binds, 1);
        }
        // RT-CYCLE (`LARP_PROBE_WORDS`, `LARP_PROBE_FRAME_WORD`): the target this stage's program
        // is, and the root slot of the table its constant view is in.
        let probe = if compute && crate::probewords::wanted() {
            crate::probewords::target_of(self.pipeline, std::ptr::from_ref(t) as usize, || program_hash(self.pipeline, t)).zip(
                t.host
                    .user_data
                    .iter()
                    .find(|u| u.index == crate::probewords::TABLE_DWORD && u.root == RootType::Table)
                    .map(|u| u.slot),
            )
        } else {
            None
        };
        if compute && crate::probewords::wanted() {
            crate::probewords::binding(|| program_hash(self.pipeline, t));
        }
        // RT-SHIMMER-2 (`LARP_LOG_VIEWS`): the named program this stage's is and which of its binds
        // this is; the textures its tables show it are said below, once each table has stood.
        let log_views = if compute && crate::logviews::wanted() {
            crate::logviews::bind(self.pipeline, std::ptr::from_ref(t) as usize, || program_hash(self.pipeline, t))
        } else {
            None
        };
        for table_plan in &plan.tables {
            let slot = table_plan.slot;
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let probe = probe.filter(|p| p.1 == slot).map(|p| p.0);
            // A table of another heap (samplers): as without lists, its
            // entries' host slots made from the title's records. (The view
            // heap is the bound heap `heap_of` asks first, and the other
            // is a sampler heap: the table is of the view heap exactly
            // when it lies in it.)
            let Some(first) = heap.index(table) else {
                for u in &table_plan.used {
                    if !self.past_host(u, compute) {
                        self.table_entry(list, u, compute);
                    }
                }
                continue;
            };
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::LIST_TABLES, 1);
            let described = self.table_slots[self.title_point(compute)]
                .get(usize::from(slot))
                .filter(|s| s.table == table)
                .map_or(Described::None, |s| s.described);/*dl{*/ #[cfg(feature = "defer-lists")] let _table = match described { Described::Persistent(i) => crate::list::table_reading(i), _ => None };/*}dl*/
            let at = match described {
                Described::None => {
                    once!(
                        slot,
                        table = format_args!("{table:#x}"),
                        "descriptor table: a draw or dispatch reads one nothing described (not the table of its \
                         thread's last fill, not a persistent table), it is dropped"
                    );
                    crate::tablefill::add(crate::tablefill::N::Dropped, 1);
                    return None;
                }
                Described::Transient(_) => At::Slot(slot),
                Described::Persistent(i) => At::Persistent(i),
            };
            // The entries the stage reads beside those it names: those it
            // selects by a root constant, those it moves halves through (a
            // range of several views names only its first).
            let picks: &[u32] = if table_plan.indexed.is_empty() && table_plan.halves.last().is_none_or(|&k| k < LIST_MOST) {
                &table_plan.halves
            } else {
                selected.clear();
                selected.extend(table_plan.indexed.iter().map(|index| {
                    let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
                    // The shader adds i32 byte offsets and shifts by 5.
                    index.byte_offset.wrapping_add(constant << index.shift) / 32
                }));
                selected.extend_from_slice(&table_plan.halves);
                selected.sort_unstable();
                selected.dedup();
                if selected.last().is_some_and(|&k| k >= LIST_MOST) {
                    once!(slot, "table entry: one selected past the most a list holds is not written");
                    selected.retain(|&k| k < LIST_MOST);
                }
                &selected[..]
            };
            let reads = Reads { named: &table_plan.named, bits: &table_plan.named_bits, picks };
            let lent = self.lent.take().unwrap_or_default();
            let mut built = std::mem::replace(self.built_mut(compute, at), lent);
            let stood = self.stand(list, host, heap, heap_key, staged_here, (table, first, described), now, reads, &mut built);
            self.lent = Some(std::mem::replace(self.built_mut(compute, at), built));
            stood?;
            let reach = (table_plan.named.len() as u32).max(picks.last().map_or(0, |&k| k + 1));
            if crate::rr::camera::finding() {
                for k in (0..reach).filter(|&k| reads.has(k)) {
                    if let Some(View::Constant(at, size)) = crate::descriptor::view(table + u64::from(k) * 32) {
                        crate::rr::camera::look(|| program_hash(self.pipeline, t), slot, k, at, size);
                    }
                }
            }
            if let Some(turn) = log_views {
                for k in (0..reach).filter(|&k| reads.has(k)) {
                    if let Some(facts) = crate::descriptor::view(table + u64::from(k) * 32)
                        .and_then(|view| crate::descriptor::host::texture_facts(&view))
                    {
                        crate::logviews::entry(turn, slot, k, &facts);
                    }
                }
            }
            // The entries at which the shader is shown the unsigned twin of
            // a 16-bit float or signed view (`crate::halves`).
            let twins = if table_plan.half_dwords.is_empty() {
                Vec::new()
            } else {
                half_twins(heap, &self.live, table, &table_plan.half_dwords)
            };
            // RT-CYCLE: a target program's constants as the card reads them, read back
            // (`LARP_PROBE_WORDS`) and changed (`LARP_PROBE_FRAME_WORD`: the bind reads the changed
            // copy, through a list of its own below).
            let frame_word = probe.and_then(|target| {
                let entry = crate::probewords::entry(target);
                let Some(View::Constant(address, size)) = crate::descriptor::view(table + u64::from(entry) * 32) else {
                    return None;
                };
                let want = crate::probewords::want(target, address, size)?;
                let (buffer, offset, from) = own_constants(list, host, &mut self.memo, address, size)?;
                crate::probewords::record(list, target, (address, size), (&buffer, offset, from), want)
                    .then(|| (target, entry, buffer, offset, u64::from(size).next_multiple_of(256)))
            });
            let built = self.built_ref(compute, at);
            let len = built.words.len();
            // The entries named by their bytes' place that the stage reads
            // and whose word its program takes as a slot alone
            // (`slot_views`): each with the class the layout names it as.
            // (`LARP_LIST7_DIRECT`, #2416: nothing to look at when no byte names an entry or the
            // plan takes no slot; the filter below would keep none)
            let nothing = crate::list7direct::on()
                && (built.bytes.is_empty() || (!table_plan.every_slot && table_plan.slot_bits.is_empty()));
            let viewed: Vec<(u32, ResourceType)> = built
                .bytes
                .iter()
                .take(if nothing { 0 } else { usize::MAX })
                .filter(|&&k| {
                    let slot = table_plan.slot_bits.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0);
                    (table_plan.every_slot || slot) && reads.has(u32::from(k))
                })
                .filter_map(|&k| Some((u32::from(k), entry_kind(*built.entries.get(usize::from(*built.at.get(k as usize)?).checked_sub(1)?)?))))
                .collect();
            // `LARP_MESH_REPACK=split`: the split mesh stage reads its records from the cut buffer
            // at this table's entry (a list of its own, the entry's word a raw view of it).
            let split_entry = self
                .split_bind
                .as_ref()
                .filter(|b| self.split_here && b.root == slot)
                .and_then(|b| Some((b.entry, b.buf.clone()?)));
            if twins.is_empty() && viewed.is_empty() && reach as usize <= len && split_entry.is_none() && frame_word.is_none() {
                starts.push(Placed { slot, source: Source::Table(at), len, chunk: built.chunk, offset: built.offset });
            } else {
                if reach > built.count {
                    once!(
                        slot,
                        reach,
                        count = built.count,
                        "table entry: a stage names or selects one at or past the table's size, it reads the null \
                         slot"
                    );
                }
                let start = words.len();
                words.extend_from_slice(&built.words);
                words.resize(start + len.max(reach as usize), host.title_null());
                // Each twin made readable as the kind the layout names its
                // entry as. A place the layout does not name has no twin:
                // the title wrote no record there, and it reads the null
                // slot as in the table's list.
                let kinds: Vec<Option<ResourceType>> = twins
                    .iter()
                    .map(|(k, ..)| built.entries.iter().find(|&&e| e & crate::tablefill::INDEX == *k).map(|&e| entry_kind(e)))
                    .collect();
                if !twins.is_empty() {
                    crate::halves::add(crate::halves::N::Fresh, 1);
                }
                for ((k, view, twin), kind) in twins.iter().zip(kinds) {
                    let Some(kind) = kind else {
                        continue;
                    };
                    let word = self.twin_entry(list, host, heap_key, view, twin, kind)?;
                    if let Some(w) = words.get_mut(start + *k as usize) {
                        *w = word;
                    }
                }
                if table_plan.every_slot {
                    crate::tablefill::add(crate::tablefill::N::ByteViewsEvery, viewed.len() as u64);
                }
                for (k, kind) in viewed {
                    let word = self.view_entry(list, host, heap_key, table + u64::from(k) * 32, kind)?;
                    if let Some(w) = words.get_mut(start + k as usize) {
                        *w = word;
                    }
                }
                if let Some((entry, buf)) = split_entry {
                    let at = start + entry as usize;
                    if words.len() <= at {
                        words.resize(at + 1, host.title_null());
                    }
                    let Some(index) = self.single(heap_key, host) else {
                        crate::mesh_repack::split_no_slot();
                        return None;
                    };
                    host.raw_at(index, &buf.buffer, 0, buf.len);
                    words[at] = index;
                }
                // (With no slot free the program reads the title's own view, which is said.)
                if let Some((target, entry, buffer, offset, size)) = frame_word {
                    let at = start + entry as usize;
                    let index = if at < words.len() { self.single(heap_key, host) } else { None };
                    if let Some(index) = index {
                        host.raw_at(index, &buffer, offset, size);
                        words[at] = index;
                    }
                    crate::probewords::watch(target).placed(index.is_some());
                }
                starts.push(Placed { slot, source: Source::Own(start), len: words.len() - start, chunk: 0, offset: 0 });
            }
            // Diagnostics: the constant views in the heap view this stage
            // reads past their size (`crate::constcheck::read_past`).
            #[cfg(feature = "diagnostics")]
            if let Some(placed) = starts.last() {
                for &(dword, end, computed) in &table_plan.constant_reads {
                    let k = (dword / 8) as usize;
                    let word = match placed.source {
                        Source::Table(at) => self.built_ref(compute, at).words.get(k).copied(),
                        Source::Own(start) => words[start..start + placed.len].get(k).copied(),
                    };
                    if word.is_some_and(|w| w & larp_shader::emit::CONSTANTS_IN_HEAP != 0)
                        && let Some(View::Constant(address, size)) = crate::descriptor::view(table + k as u64 * 32)
                    {
                        let place = (std::ptr::from_ref(t) as usize, slot, dword);
                        crate::constcheck::read_past(place, address, size, end, computed, || program_of(self.pipeline, t));
                    }
                }
            }
        }
        // A stage that reads no view table here still reads its view.
        let lone = starts.is_empty();
        if lone {
            words.push(host.title_null());
            starts.push(Placed { slot: 0, source: Source::Own(0), len: 1, chunk: 0, offset: 0 });
        }
        // The stage's own lists, together.
        if !words.is_empty() {
            let (chunk, offset) = self.put(list, heap_key, host, words)?;
            for p in starts.iter_mut() {
                if let Source::Own(start) = p.source {
                    (p.chunk, p.offset) = (chunk, offset + start as u64 * 4);
                }
            }
        }
        // One chunk: that of the stage's own lists, written just now, else
        // that of the first table's list. Lists elsewhere are copied into
        // room taken for them together; if that room is in another chunk
        // (the list's scratch memory has gone on to its next), that chunk
        // is the bind's and the rest follow: three rounds at most, the
        // lists in the first chunk, then those in the second.
        let mut target = starts.iter().find(|p| matches!(p.source, Source::Own(_))).unwrap_or(&starts[0]).chunk;
        for _ in 0..3 {
            let away: usize = starts.iter().filter(|p| p.chunk != target).map(|p| p.len).sum();
            if away == 0 {
                break;
            }
            let (chunk, offset, to) = self.place(list, heap_key, host, away)?;
            let mut at = 0;
            for p in starts.iter_mut().filter(|p| p.chunk != target) {
                {
                    let from: &[u32] = match p.source {
                        Source::Table(table) => &self.built_ref(compute, table).words,
                        Source::Own(start) => &words[start..start + p.len],
                    };
                    // SAFETY: room for `away` words at `to`, of the list's
                    // scratch memory, which nothing else writes; `at` and
                    // the list's length are within it.
                    unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), to.add(at), p.len) };
                }
                (p.chunk, p.offset) = (chunk, offset + at as u64 * 4);
                if let Source::Table(table) = p.source {
                    let built = self.built_mut(compute, table);
                    (built.chunk, built.offset) = (p.chunk, p.offset);
                    crate::tablefill::add(crate::tablefill::N::Copied, 1);
                }
                at += p.len;
            }
            target = chunk;
        }
        // Diagnostics: the lists' slots that show a destroyed object
        // (`crate::shows`).
        #[cfg(feature = "diagnostics")]
        if crate::shows::stale_any() {
            for p in starts.iter() {
                let list_words: &[u32] = match p.source {
                    Source::Table(table) => &self.built_ref(compute, table).words,
                    Source::Own(start) => &words[start..start + p.len],
                };
                crate::shows::listed(list_words, |slot| host.cpu(slot).ptr, || program_of(self.pipeline, t));
            }
        }
        let view = match self.list_views.get(&(heap_key, target)) {
            Some(&view) if starts.iter().all(|p| p.chunk == target) => view,
            _ => {
                once!("draw: dropped, a stage's table lists could not be put in one scratch chunk");
                return None;
            }
        };
        if !lone {
            made.extend(starts.iter().map(|p| (p.slot, (p.offset * 8) as u32)));
        }
        Some(host.gpu_handle(view))
    }

    /// Makes `built` the list of the view table at `table`, descriptor
    /// `first` of `heap`, as `described` lays it out, for a bind by a stage
    /// that reads the entries `reads`, under the counts `now` ([`Built`]).
    /// Where the list does not stand it is built: every entry's slot taken,
    /// the memory of those the stage reads made readable, but for the
    /// entries carried from the list of the fill before ([`Built`]), whose
    /// owed work is then done as a standing list's (and theirs alone: the
    /// build did the work of the entries it found). Where it
    /// stands, a staged slot that may have moved has every entry taken
    /// again, and a count moved leaves owed the work of the entries whose
    /// work lasted until it ([`Lasts`]); then, if any entry is owed, the
    /// work owed by the entries the stage reads is done, and nothing else
    /// is read. None (and the list not made) if the description gives no
    /// layout, an entry needs a single slot and none is free, or there is no
    /// scratch memory.
    #[allow(clippy::too_many_arguments)]
    fn stand(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap: &crate::descriptor::Heap,
        heap_key: usize,
        staged_here: bool,
        (table, first, described): (u64, u32, Described),
        now: Counts,
        reads: Reads<'_>,
        built: &mut Built,
    ) -> Option<()> {
        use crate::tablefill::{self, N};
        let writes = match described {
            Described::Persistent(i) => tablefill::writes(i),
            _ => 0,
        };
        let stores = STORES.get() && crate::bufobj::store_leave_first();
        let stands = built.made
            && built.serves(stores)
            && built.part == self.part
            && built.list == list.id()
            && built.live == self.live.serial()
            && built.heap == heap_key
            && built.writes == writes;
        // The entries with a record: those in the heap ([`entries_in`]).
        let in_heap = entries_in(heap, table);
        let title = |k: u32| (k < in_heap).then_some(first + k);
        let handle = |k: u32| table + u64::from(k) * 32;
        if !stands {
            // Built from the list of the fill before at this root slot
            // ([`Built`]), where that list would stand now but for the new
            // fill: it stood when this fill was bound, in the same part of
            // the title's list, host list, live serial and view heap, with
            // no staged slot moved since its words were taken, and the
            // layout is the same one and, read now, names the same entries.
            let layout = match described {
                Described::Transient(layout) => layout,
                _ => 0,
            };
            let from_before = std::mem::take(&mut built.prior)
                && built.serves(stores)
                && layout != 0
                && built.layout == layout
                && built.part == self.part
                && built.list == list.id()
                && built.live == self.live.serial()
                && built.heap == heap_key
                && built.counts.moved == now.moved;
            built.made = false;
            std::mem::swap(&mut built.entries, &mut built.before);
            std::mem::swap(&mut built.bytes, &mut built.before_bytes);
            built.entries.clear();
            built.bytes.clear();
            let count = tablefill::entries(described, &mut built.entries)?;
            static TRANSIENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let cache = layout != 0 && staged_here && count <= 256 && built.entries.len() <= 32
                && *TRANSIENT.get_or_init(|| std::env::var("LARP_TRANSIENT_TABLE_CACHE").as_deref() == Ok("1"));
            if cache {
                let mut records = [[0u64; 4]; 32];
                let records = &mut records[..built.entries.len()];
                crate::descriptor::table_batch(table, &built.entries, tablefill::INDEX, in_heap, records);
                let mask = tablefill::INDEX | (3 << tablefill::CLASS_SHIFT);
                if let Some(hit) = self.transient_cache.iter().rev().find(|b| {
                    b.serves(stores) && b.layout == layout && b.count == count && b.live == self.live.serial()
                        && b.list == list.id() && b.part == self.part && b.heap == heap_key
                        && b.counts == now && b.entries.len() == built.entries.len()
                        && b.entries.iter().zip(&built.entries).all(|(a, b)| a & mask == b & mask)
                        && b.records.iter().zip(records.iter()).all(|(a, b)| *a == Some(*b) && *b != [0; 4])
                }) {
                    built.clone_from(hit);
                    return Some(());
                }
            }
            if from_before
                && built.entries.len() == built.before.len()
                && (built.records.len() != built.entries.len()
                    || !sized_for(count, built.words.len(), built.at.len()))
            {
                // (Issue 3844: such a build wrote a record past the end.)
                once!(
                    entries = built.entries.len(),
                    records = built.records.len(),
                    words = built.words.len(),
                    at = built.at.len(),
                    count,
                    "descriptor tables: the list before is short of a record, a word or a place for some entry; built whole (said once)"
                );
            }
            let from_before = from_before
                && count == built.count
                && names_the_same(&built.entries, &built.before, built.records.len())
                && sized_for(count, built.words.len(), built.at.len());
            if !from_before {
                built.words.clear();
                built.words.resize(count.max(1) as usize, host.title_null());
                built.at.clear();
                built.at.resize(built.words.len(), 0);
                built.records.clear();
                built.records.resize(built.entries.len(), None);
            }
            // What lasted until a count that moved is owed again by a
            // carried entry, as by a standing list's below.
            let emptied = (built.counts.buffers, built.counts.textures) != (now.buffers, now.textures);
            let opened = built.counts.objects != now.objects;
            // Whether a word is another than the list before had there (the
            // draws recorded before read that list where it lies).
            let mut changed = !from_before;
            let (mut carried, mut next_bytes) = (0u64, 0);
            built.found.clear();
            if from_before {
                built.found.resize(built.words.len().div_ceil(64), 0);
            }
            let batch = crate::descriptor::batch_enabled();
            let mut snapshots = [[0u64; 4]; 32];
            for i in 0..built.entries.len() {
                if batch && i % 32 == 0 {
                    let end = (i + 32).min(built.entries.len());
                    crate::descriptor::table_batch(table, &built.entries[i..end], tablefill::INDEX,
                        in_heap, &mut snapshots[..end - i]);
                }
                let e = built.entries[i];
                let k = e & tablefill::INDEX;
                let slot = k as TableSlot;
                // SAFETY: an entry of the table in the view heap, 32 bytes.
                let record = title(k).map(|_| if batch { snapshots[i % 32] } else {
                    unsafe { (handle(k) as *const [u64; 4]).read_unaligned() }
                });
                // The entry of the list before, if its word was found from
                // this very record; and whether its word names bytes by
                // their place (the slots of those are in the entries' order).
                let before = (from_before && record.is_some() && built.records[i] == record).then(|| built.before[i]);
                let was_bytes = from_before && built.before_bytes.get(next_bytes) == Some(&slot);
                next_bytes += usize::from(was_bytes);
                // Carried: a staged view's slot or the null slot, bytes'
                // place, the place of constants the card reads in place.
                let carries = |old: u32| match Own::of(old) {
                    Own::None => true,
                    Own::Place => was_bytes || built.words[k as usize] & larp_shader::emit::CONSTANTS_IN_HEAP != 0,
                    Own::View | Own::Refused => false,
                };
                let kept = match before {
                    Some(old) if carries(old) => {
                        #[cfg(feature = "diagnostics")]
                        if crate::copystat::deep_checks() {
                            self.carry_checked(list, title(k), host, heap_key, staged_here, handle(k), old, built.words[k as usize], was_bytes);
                        }
                        built.entries[i] = match Lasts::of(old) {
                            Lasts::Counts if emptied => old | OWED,
                            Lasts::Opening if opened => old | OWED,
                            _ => old,
                        };
                        if was_bytes {
                            built.bytes.push(slot);
                        }
                        carried += 1;
                        continue;
                    }
                    // A single slot of the list's own with a view of the
                    // record: taken again for the same record, as at a walk
                    // again. (A constant view's bytes are taken anew.)
                    Some(old) if Own::of(old) != Own::Place => Some((Own::of(old), built.words[k as usize])),
                    _ => None,
                };
                if from_before {
                    built.found[k as usize / 64] |= 1 << (k % 64);
                }
                let entry = match title(k).and_then(|_| bytes_word(list, host, handle(k))) {
                    Some(word) => {
                        built.bytes.push(slot);
                        Entry { word, owed: false, lasts: Lasts::List, own: Own::Place }
                    }
                    None => {
                        self.list_entry(list, title(k), host, heap_key, staged_here, handle(k), entry_kind(e), reads.has(k), kept)?
                    }
                };
                changed |= entry.word != built.words[k as usize];
                built.words[k as usize] = entry.word;
                built.at[k as usize] = i as u16 + 1;
                built.records[i] = record;
                built.entries[i] = walked(e, &entry);
            }
            built.owe();
            if changed {
                (built.chunk, built.offset) = self.put(list, heap_key, host, &built.words)?;
            }
            (built.part, built.list, built.live, built.heap, built.writes) =
                (self.part, list.id(), self.live.serial(), heap_key, writes);
            (built.counts, built.count, built.layout, built.made) = (now, count, layout, true);
            built.stores = stores;
            tablefill::add(if matches!(described, Described::Persistent(_)) { N::BuiltPersistent } else { N::BuiltTransient }, 1);
            // Reuse only a fully paid list of named staging slots. Neither null
            // placeholders, dynamic descriptors nor outstanding reads qualify.
            if cache && built.owed == 0 && built.bytes.is_empty()
                && built.entries.iter().all(|&e| Own::of(e) == Own::None
                    && crate::descriptor::stage::numbered(built.words[(e & tablefill::INDEX) as usize])
                        .is_some_and(|n| self.seen.named.test(n))) {
                if self.transient_cache.len() == 32 { self.transient_cache.remove(0); }
                self.transient_cache.push(built.clone());
            }
            tablefill::add(N::Entries, built.entries.len() as u64);
            tablefill::add(N::Bytes, built.bytes.len() as u64);
            if !from_before {
                return Some(());
            }
            tablefill::add(N::Carries, 1);
            tablefill::add(N::Carried, carried);
            tablefill::add(N::CarriesInPlace, u64::from(!changed));
            // (The work owed by the carried entries this stage reads: below,
            // as a standing list's; not that of the entries found anew,
            // whose work this build did.)
        }
        if built.counts.moved != now.moved {
            // Taken again by the function that built it: a word that changed
            // (a staged view's slot moved) is written with the rest anew, as
            // the draws recorded before read the list where it lies.
            tablefill::add(N::Retaken, 1);
            let mut changed = false;
            for e in &mut built.entries {
                let k = *e & tablefill::INDEX;
                // (Bytes named by their place lie there for the run.)
                if built.bytes.contains(&(k as TableSlot)) {
                    continue;
                }
                let word = &mut built.words[k as usize];
                let kept = match Own::of(*e) {
                    Own::None => None,
                    own => Some((own, *word)),
                };
                let entry =
                    self.list_entry(list, title(k), host, heap_key, staged_here, handle(k), entry_kind(*e), reads.has(k), kept);
                let Some(entry) = entry else {
                    built.made = false;
                    return None;
                };
                changed |= entry.word != *word;
                *word = entry.word;
                *e = walked(*e, &entry);
            }
            built.owe();
            if changed {
                let Some(place) = self.put(list, heap_key, host, &built.words) else {
                    built.made = false;
                    return None;
                };
                (built.chunk, built.offset) = place;
            }
            built.counts = now;
            built.stores = stores;
            return Some(());
        }
        if built.counts != now {
            // What lasted until a count that moved is owed again: bits
            // emptied, a write lock on a buffer object opened.
            let emptied = (built.counts.buffers, built.counts.textures) != (now.buffers, now.textures);
            let opened = built.counts.objects != now.objects;
            if emptied {
                tablefill::add(N::Emptied, 1);
            }
            if opened {
                tablefill::add(N::Opened, 1);
            }
            for e in &mut built.entries {
                match Lasts::of(*e) {
                    Lasts::Counts if emptied => *e |= OWED,
                    Lasts::Opening if opened => *e |= OWED,
                    _ => {}
                }
            }
            built.owe();
            built.counts = now;
        }
        // Nothing owed by any entry: nothing to read.
        if built.owed == 0 {
            built.found.clear();
            if stands {
                tablefill::add(N::Found, 1);
                tablefill::add(N::Skipped, 1);
            }
            return Some(());
        }
        // The work owed by the entries this stage reads: those it names,
        // then those the bind selects beside them.
        let mut worked = 0;
        let mut work = |state: &mut Self, built: &mut Built, k: u32| {
            let i = usize::from(built.at[k as usize]) - 1;
            let e = built.entries[i];
            worked += 1;
            if let Some(lasts) = state.read_entry(list, title(k), built.words[k as usize], handle(k), entry_kind(e)) {
                built.entries[i] = e & !(OWED | 3 << LASTS_SHIFT) | (lasts as u32) << LASTS_SHIFT;
                built.owed -= 1;
                built.owing[k as usize / 64] &= !(1 << (k % 64));
            }
        };
        for at in 0..built.owing.len().min(reads.bits.len()) {
            let mut both = built.owing[at] & reads.bits[at] & !built.found.get(at).copied().unwrap_or(0);
            while both != 0 {
                work(self, built, at as u32 * 64 + both.trailing_zeros());
                both &= both - 1;
            }
        }
        for &k in reads.picks {
            if !reads.names(k) && built.owes(k) && !built.found.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0) {
                work(self, built, k);
            }
        }
        built.found.clear();
        if !stands {
            // (A list just built: not a bind of a standing list.)
        } else if worked == 0 {
            tablefill::add(N::Found, 1);
        } else {
            tablefill::add(N::Worked, 1);
            tablefill::add(N::WorkedEntries, worked);
        }
        Some(())
    }

    /// Diagnostics builds: the word a build finds
    /// for the record at `handle`, against `word`, which the list carries
    /// for it from the list before as entry `old`. Found as a build finds it
    /// for a stage that does not read the entry (a view not staged yet is
    /// made, nothing is made readable). The first differences are said.
    #[cfg(feature = "diagnostics")]
    #[allow(clippy::too_many_arguments)]
    fn carry_checked(
        &mut self,
        list: &HostList,
        title: Option<u32>,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: bool,
        handle: u64,
        old: u32,
        word: u32,
        was_bytes: bool,
    ) {
        use crate::tablefill::{self, N};
        let found = if was_bytes {
            bytes_word(list, host, handle)
        } else {
            self.list_entry(list, title, host, heap_key, staged_here, handle, entry_kind(old), false, None)
                .filter(|e| e.own == Own::of(old))
                .map(|e| e.word)
        };
        tablefill::add(N::CarryCompared, 1);
        if found == Some(word) {
            return;
        }
        // A slot of a set of views of per-frame memory that ended (a new
        // frame began, or the set was full): a build makes the view again
        // in the thread's new set, and the list's word shows the same view
        // until the list ends (`stage::moved`), as a standing list's does.
        let record = crate::descriptor::staged_record(handle);
        if !was_bytes && Own::of(old) == Own::None && crate::descriptor::stage::of_ended_set(word) {
            tablefill::add(N::CarrySetEnded, 1);
            return;
        }
        tablefill::add(N::CarryDifferent, 1);
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                handle = format_args!("{handle:#x}"),
                word = format_args!("{word:#x}"),
                found = ?found.map(|w| format!("{w:#x}")),
                was_bytes,
                own = Own::of(old) as u32,
                record = ?record.map(|r| format!("i {:#x} generation {:#x} carried {:x?}", r.i, r.generation, r.carried)),
                quick = ?record.as_ref().and_then(crate::descriptor::stage::quick).map(|q| format!("{:#x} carried {}", q.index, q.carried)),
                "table lists: a list carries for a record another word than a build finds (the first 8 are said)"
            );
        }
    }

    /// The memory of a list's entry made readable for a stage that reads
    /// it, at a bind after the one that took its slot: `word` is the list's
    /// word for the record at `handle`, an entry its layout names as `kind`,
    /// and stands ([`Built`]). Whether nothing is owed at its next read, and
    /// for how long: the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer. The view is the one
    /// the record names, found with nothing taken or made: a staged view at
    /// the slot the record gives with one load (`stage::quick`), else the
    /// record's own view. `title`: as for [`State::list_entry`].
    fn read_entry(
        &mut self,
        list: &HostList,
        title: Option<u32>,
        word: u32,
        handle: u64,
        kind: ResourceType,
    ) -> Option<Lasts> {
        use crate::descriptor::stage;
        if title.is_none() {
            return Some(Lasts::List);
        }
        if let Some(r) = crate::descriptor::staged_record(handle)
            && let Some(q) = self.seen.quick(&r)
            && q.index == word
            && let Some(n) = stage::numbered(word)
        {
            if self.seen.named.test(n)
                && let Some(lasts) = self.seen.ready(list, n, kind, q.texture)
            {
                #[cfg(feature = "diagnostics")]
                self.repeat_checked(list, &r, !q.texture);
                count_view(Sight::Repeat);
                return Some(lasts);
            }
            if let Some(taken) = stage::find(&r, &self.live)
                && taken.index() == word
            {
                return match readable(list, kind, taken.view(), Some(&taken)) {
                    Some(steady) if self.seen.named.test(n) => {
                        self.seen.made_ready(list, n, steady);
                        Some(steady.lasts())
                    }
                    _ => None,
                };
            }
        }
        match crate::descriptor::view(handle) {
            Some(View::Constant(..)) | None => Some(Lasts::List),
            Some(view) => readable(list, kind, &view, None).map(Steady::lasts),
        }
    }

    /// The list at `at` (a root slot's of graphics or of compute, or a
    /// persistent table's), made empty where there is none yet.
    fn built_mut(&mut self, compute: bool, at: At) -> &mut Box<Built> {
        match at {
            At::Slot(slot) => {
                let point = self.title_point(compute);
                let at = &mut self.table_slots[point][usize::from(slot)];
                at.used = true;
                &mut at.built
            }
            At::Persistent(i) => {
                let pool = &mut self.built_pool;
                self.persistent.entry(i).or_insert_with(|| pool.pop().unwrap_or_default())
            }
        }
    }

    /// The list at `at`, which [`State::built_mut`] has made.
    fn built_ref(&self, compute: bool, at: At) -> &Built {
        match at {
            At::Slot(slot) => &self.table_slots[self.title_point(compute)][usize::from(slot)].built,
            At::Persistent(i) => &self.persistent[&i],
        }
    }

    /// Room for `n` words of lists in `list`'s scratch memory: the chunk
    /// they lie in (its buffer, as a number), their byte offset there and
    /// their CPU address. The chunk's raw view, what a stage reads its
    /// lists through (`t<SLOT_TABLES>`), is made at a single slot of the
    /// list's own when a list first lies in the chunk. None without scratch
    /// memory or a free slot.
    fn place(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        n: usize,
    ) -> Option<(usize, u64, *mut u32)> {
        // (The chunk's buffer is lent for this call, not counted: the list
        // holds the chunk until its reset, `HostList::scratch_view`.)
        let Some((buffer, offset, _, to)) = list.scratch_view(n as u64 * 4) else {
            once!("draw: dropped, no scratch memory for a stage's table lists");
            return None;
        };
        let chunk = buffer.as_raw() as usize;
        if !self.list_views.contains_key(&(heap_key, chunk)) {
            let view = self.single(heap_key, host)?;
            // SAFETY: a live buffer.
            let width = unsafe { buffer.GetDesc() }.Width;
            host.raw_at(view, &buffer, 0, width);
            self.list_views.insert((heap_key, chunk), view);
        }
        Some((chunk, offset, to.cast()))
    }

    /// `words` written into `list`'s scratch memory ([`State::place`]):
    /// their chunk and byte offset.
    fn put(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        words: &[u32],
    ) -> Option<(usize, u64)> {
        let (chunk, offset, to) = self.place(list, heap_key, host, words.len())?;
        // SAFETY: room for these words of the list's scratch memory, which
        // nothing else writes.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), to, words.len()) };
        Some((chunk, offset))
    }

    /// The word a table's list holds for the record at `handle`, an entry
    /// its layout names as `kind`: the host view slot of its staged view; a
    /// single slot of the list's own for a view not staged here; the null
    /// slot for no view. For a constant view, where its constants lie: their
    /// offset in the heap view, or a single slot of the list's own made a
    /// raw view of them ([`table_constants`]). `read`: the binding stage
    /// reads the entry, and the view's memory is made readable for `kind`.
    /// The entry says whether that work is owed at its next read by a
    /// stage: unless the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer for a view at a slot
    /// of the list's own; and how long the work done stands ([`Lasts`]). A
    /// constant view's place owes nothing while the list stands: its bytes
    /// were asked for when it was made. None if a single slot is needed and
    /// none is free. `title`: the index of the record's descriptor in its
    /// heap, none past the heap's end (the caller's [`entries_in`]).
    ///
    /// `kept`: at a walk again of a list, the entry's word as built when it
    /// is the list's own ([`Own`]): taken again where the record still asks
    /// for that kind of word, with its view's memory made readable again and
    /// nothing made.
    ///
    /// A staged slot the list named already whose view the list made
    /// readable with nothing left to do ([`Seen`]) is named with no more
    /// work: its record's slot is found with one load
    /// (`crate::descriptor::stage::quick`). Otherwise the view is taken
    /// (found, or made now; nothing is held for it, [`State::live`]) and
    /// made readable.
    #[allow(clippy::too_many_arguments)]
    fn list_entry(
        &mut self,
        list: &HostList,
        title: Option<u32>,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: bool,
        handle: u64,
        kind: ResourceType,
        read: bool,
        kept: Option<(Own, u32)>,
    ) -> Option<Entry> {
        use crate::descriptor::stage::{self, Found, Got};
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let count = |_what: usize| {
            #[cfg(feature = "diagnostics")]
            drawstat::add(_what, 1);
        };
        #[cfg(feature = "diagnostics")]
        let (staged_kind, constant_kind, single_kind, null_kind, elsewhere_kind) =
            (drawstat::LIST_STAGED, drawstat::LIST_CONSTANT, drawstat::LIST_SINGLE, drawstat::LIST_NULL, drawstat::LIST_ELSEWHERE);
        #[cfg(feature = "diagnostics")]
        let constant_made_kind = drawstat::CONSTANTS_MADE;
        #[cfg(not(feature = "diagnostics"))]
        let (staged_kind, constant_kind, single_kind, null_kind, elsewhere_kind, constant_made_kind) = (0, 0, 0, 0, 0, 0);
        // The word kept for the entry, if it was of this kind.
        let kept_as = |own: Own| kept.and_then(|(was, word)| (was == own).then_some(word));
        // Diagnostics: an entry the layout names as constants whose record
        // is another view's (the stage reads that view's slot as a raw view
        // of constants).
        let as_constants = || {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::CONSTANTS_OTHER_RECORD, u64::from(kind == ResourceType::Cbv));
        };
        if title.is_none() {
            count(null_kind);
            return Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None });
        }
        // A stage that stores: its writable buffer view is resolved on the mirrored copy, the
        // entries it does not read too (a later stage shares the list).
        if kind == ResourceType::Uav
            && STORES.get()
            && crate::bufobj::store_leave_first()
            && let Some(view) = crate::descriptor::view(handle)
            && matches!(view, View::Unordered(..) | View::Placed(true, ..))
            && let Some((at, len)) = crate::descriptor::host::buffer_extent(&view).or_else(|| crate::descriptor::host::buffer_range(&view))
        {
            crate::bufobj::shader_writes(at, len);
        }
        let record = crate::descriptor::staged_record(handle);
        // Named by the list already, with nothing left to make readable (or
        // nothing to make readable now: the stage does not read it).
        if staged_here
            && let Some(r) = &record
            && let Some(q) = self.seen.quick(r)
            && let Some(n) = stage::numbered(q.index)
            && self.seen.named.test(n)
        {
            let ready = self.seen.ready(list, n, kind, q.texture);
            if ready.is_some() || !read {
                #[cfg(feature = "diagnostics")]
                self.repeat_checked(list, r, read && !q.texture);
                count_view(if q.carried { Sight::Carried } else { Sight::Table });
                count_view(Sight::Repeat);
                count(staged_kind);
                as_constants();
                let lasts = ready.unwrap_or(Lasts::Counts);
                return Some(Entry { word: q.index, owed: ready.is_none(), lasts, own: Own::None });
            }
        }
        // What follows a view's slot: its memory made readable if the stage
        // reads the entry.
        let after = |view: &View, staged: Option<&stage::Taken>| {
            if read { readable(list, kind, view, staged) } else { None }
        };
        // A buffer view the stage reads left null: counted by why for the
        // stage's program (`crate::nullviews`).
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        let null_read = |_view: &View| {
            #[cfg(feature = "diagnostics")]
            if read {
                crate::nullviews::note(crate::nullviews::buffer_why(crate::nullviews::last()), 0, 0, _view);
            }
        };
        let view = match record {
            Some(r) if staged_here => match stage::take(&r, &self.live) {
                Got::Staged(taken) => {
                    // What its making noted (a structured view read raw).
                    #[cfg(feature = "diagnostics")]
                    let why = taken.why();
                    #[cfg(not(feature = "diagnostics"))]
                    let why = 0;
                    #[cfg(feature = "diagnostics")]
                    if read {
                        crate::nullviews::note(crate::nullviews::buffer_why(why), 0, 0, taken.view());
                    }
                    let index = taken.index();
                    let n = stage::numbered(index);
                    count_view(match (taken.made, taken.found) {
                        (true, _) => Sight::Made,
                        (false, Found::Table) => Sight::Table,
                        (false, Found::Carried) => Sight::Carried,
                        (false, Found::Fallback) => Sight::Fallback,
                    });
                    match n {
                        Some(n) if self.seen.named.test(n) => count_view(Sight::Repeat),
                        _ => {
                            count_view(Sight::First);
                            if let Some(n) = n {
                                self.seen.named.set(n);
                            }
                        }
                    }
                    let texture = if crate::host::list_lean() {
                        let texture = taken.is_texture();
                        debug_assert_eq!(texture, crate::descriptor::host::is_texture_view(taken.view()));
                        texture
                    } else {
                        crate::descriptor::host::is_texture_view(taken.view())
                    };
                    // (A view whose making noted something is made
                    // readable at every use: the note is counted so.)
                    if !n.is_some_and(|n| self.seen.ready(list, n, kind, texture).is_some())
                        && let Some(steady) = after(taken.view(), Some(&taken))
                        && let Some(n) = n
                        && why == 0
                    {
                        self.seen.made_ready(list, n, steady);
                    }
                    // Owed at its next read unless the list's bits say the
                    // slot is ready for the kind.
                    let ready = n.and_then(|n| self.seen.ready(list, n, kind, texture));
                    count(staged_kind);
                    as_constants();
                    let lasts = ready.unwrap_or(Lasts::Counts);
                    return Some(Entry { word: index, owed: ready.is_none(), lasts, own: Own::None });
                }
                Got::Direct(view) | Got::Other(view) => Some(view),
                Got::Refused(view) => {
                    null_read(&view);
                    let index = match kept_as(Own::Refused) {
                        Some(index) => index,
                        None => {
                            let index = self.single(heap_key, host)?;
                            host.make_null_for(index, &view);
                            index
                        }
                    };
                    let steady = after(&view, None);
                    count(single_kind);
                    as_constants();
                    return Some(Entry { word: index, owed: steady.is_none(), lasts: lasts_of(steady), own: Own::Refused });
                }
                Got::Gone => None,
            },
            _ => {
                let view = crate::descriptor::view(handle);
                if record.is_some() && view.as_ref().is_some_and(|v| !matches!(v, View::Constant(..))) {
                    count(elsewhere_kind);
                }
                view
            }
        };
        let constants = |word: u32| Some(Entry { word, owed: false, lasts: Lasts::List, own: Own::Place });
        // A constant view's place, kept: its bytes were asked for when it was
        // made.
        if matches!(view, Some(View::Constant(..)))
            && let Some(word) = kept_as(Own::Place)
        {
            count(constant_kind);
            return constants(word);
        }
        match view {
            // The null constant view (no address, or no bytes): the
            // console's view of no bytes reads zeros, so does the raw view
            // the shader reads it through. (A raw view of its scratch would
            // hold no fewer than four bytes, which no fill writes.)
            Some(View::Constant(address, size)) if address == 0 || size == 0 => {
                let index = self.null_constants(heap_key, host)?;
                count(constant_kind);
                #[cfg(feature = "diagnostics")]
                drawstat::add(drawstat::CONSTANTS_NULL, 1);
                constants(index)
            }
            // A constant view: where its constants lie, for the shader's
            // raw loads (`larp_shader::emit::SLOT_TABLES`).
            Some(View::Constant(address, size)) => match table_constants(list, host, &mut self.memo, address, size) {
                Some(Constants::InHeap(units)) => {
                    count(constant_kind);
                    // Diagnostics: the bytes kept for the compare once the
                    // list has run (`crate::constcheck`); and an entry the
                    // layout names as another kind of view, which reads the
                    // null slot for this dword.
                    #[cfg(feature = "diagnostics")]
                    {
                        list.heap_constants(address, size, self.pipeline);
                        drawstat::add(drawstat::CONSTANTS_OTHER_KIND, u64::from(kind != ResourceType::Cbv));
                    }
                    constants(larp_shader::emit::CONSTANTS_IN_HEAP | units)
                }
                Some(Constants::At(buffer, offset, _) | Constants::Copied(buffer, offset)) => {
                    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let cache = *CACHE.get_or_init(|| std::env::var("LARP_TABLE_RAW_SRV").as_deref() == Ok("1"));
                    let width = u64::from(size).next_multiple_of(256);
                    let key = (heap_key, buffer.as_raw() as usize, offset, width);
                    // Resolve/refresh the bytes on every call. Only the immutable
                    // descriptor is shared, with its COM pin kept by raw_at.
                    let index = if cache && let Some(&index) = self.raw_constants.get(&key) {
                        index
                    } else {
                        let index = self.single(heap_key, host)?;
                        static LIST_PIN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                        if *LIST_PIN.get_or_init(|| std::env::var("LARP_RAW_LIST_PIN").as_deref() == Ok("1")) {
                            let ptr = buffer.as_raw() as usize;
                            if raw_pin_miss(&mut self.raw_pins, ptr) {
                                self.held.push(HeldResource(buffer.clone()));
                            }
                            host.raw_at_held(index, &buffer, offset, width);
                        } else {
                            host.raw_at(index, &buffer, offset, width);
                        }
                        if cache { self.raw_constants.insert(key, index); }
                        count(constant_made_kind);
                        index
                    };
                    count(constant_kind);
                    constants(index)
                }
                None => {
                    count(null_kind);
                    Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None })
                }
            },
            Some(view) => {
                let index = match kept_as(Own::View) {
                    Some(index) => index,
                    None => {
                        let index = self.single(heap_key, host)?;
                        if let Some(resource) = host.make_held(index, &view) {
                            self.held.push(HeldResource(resource));
                        }
                        index
                    }
                };
                null_read(&view);
                let steady = after(&view, None);
                count(single_kind);
                as_constants();
                Some(Entry { word: index, owed: steady.is_none(), lasts: lasts_of(steady), own: Own::View })
            }
            None => {
                once!("table entry: one its layout names holds no view, it is given the null slot");
                count(null_kind);
                Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None })
            }
        }
    }

    /// A list's entry for the view whose record is at `handle`, made in a
    /// single slot of the stage's own list, for a stage whose program takes
    /// as a slot alone an entry named by its bytes' place ([`bytes_word`],
    /// `slot_views`); the view's
    /// memory made readable as `kind`, the layout's class of the entry. The
    /// null slot where the record names no view; None if no single slot is
    /// free.
    fn view_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        handle: u64,
        kind: ResourceType,
    ) -> Option<u32> {
        let Some(view) = crate::descriptor::view(handle) else {
            return Some(host.title_null());
        };
        let index = self.single(heap_key, host)?;
        if let Some(resource) = host.make_held(index, &view) {
            self.held.push(HeldResource(resource));
        }
        readable(list, kind, &view, None);
        crate::tablefill::add(crate::tablefill::N::ByteViews, 1);
        Some(index)
    }

    /// A list's entry for `view`, at a place the shader moves halves
    /// through, shown as `twin`, its unsigned twin (`crate::halves`): a
    /// single slot of the stage's own list; the view's memory made readable
    /// as `kind`, the layout's class of the entry. None if no single slot is
    /// free.
    fn twin_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        view: &View,
        twin: &View,
        kind: ResourceType,
    ) -> Option<u32> {
        let index = self.single(heap_key, host)?;
        if let Some(resource) = host.make_held(index, twin) {
            self.held.push(HeldResource(resource));
        }
        readable(list, kind, view, None);
        crate::halves::add(crate::halves::N::Twins, 1);
        Some(index)
    }

    /// Diagnostics builds, at an entry of
    /// record `r` named with no more work as a staged slot: (`refreshed`: a
    /// buffer view made readable) the list has its refresh, or holds its
    /// copy whose card buffer is the layer's; of a buffer object's copy, if
    /// no write lock on an object opened since the bind's count ([`Seen`])
    /// and one on this object is open, the list noted its use under the open
    /// lock (the lock was open at the ask the slot's bit stands on).
    #[cfg(feature = "diagnostics")]
    fn repeat_checked(&self, list: &HostList, r: &crate::descriptor::Record, refreshed: bool) {
        use crate::descriptor::host::drawstat;
        drawstat::add(drawstat::REPEAT_COMPARED, 1);
        let Some(taken) = crate::descriptor::stage::find(r, &self.live) else {
            return;
        };
        let Some(((shadow, address, len), _, _)) = taken.answer().filter(|_| refreshed) else {
            return;
        };
        if !shadow.refresh_asked(list, address, len) {
            repeat_differs("a staged buffer view's refresh or its copy's hold", address, list.refresh_key().1);
        }
        if let Some(object) = shadow.object()
            && object.in_class()
            && self.seen.opened == crate::bufobj::opened()
            && object.lock_open()
            && !list.noted_open_use(object)
        {
            repeat_differs("a buffer object's use under an open write lock", address, self.seen.opened);
        }
    }

    /// The slot of the list's own, in the view heap `heap_key`, that reads
    /// zeros as a raw view: what a table's null constant view is read
    /// through. Made at the list's first such entry, held with its other
    /// dynamic slots; kept in `list_views` under no chunk.
    fn null_constants(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        if let Some(&index) = self.list_views.get(&(heap_key, 0)) {
            return Some(index);
        }
        let index = self.single(heap_key, host)?;
        host.null_raw_at(index);
        self.list_views.insert((heap_key, 0), index);
        Some(index)
    }

    /// A single dynamic slot of the view heap `heap_key`
    /// for this list, taken [`SINGLES_AT_ONCE`] at a time and held with the
    /// list's other dynamic slots until its submission has run.
    fn single(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        if self.singles.0 != heap_key {
            self.singles = (heap_key, Vec::new());
        }
        if let Some(index) = self.singles.1.pop() {
            return Some(index);
        }
        let (first, n) = match host.dynamic(SINGLES_AT_ONCE) {
            Some(first) => (first, SINGLES_AT_ONCE),
            // (DESC-SLOTS-1: the last resort waits for a landed list with
            // LARP_DESC_SLOTS=1.)
            None => (host.dynamic_waiting(1)?, 1),
        };
        self.dynamic.push((heap_key, first, n));
        #[cfg(feature = "diagnostics")]
        crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_SINGLES, u64::from(n));
        self.singles.1.extend((first + 1..first + n).rev());
        Some(first)
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    /// With frame generation (`crate::hudless`), before a draw into one
    /// colour target without depth: if the target is one the title
    /// presents, the draw is told there, where the colour without the
    /// interface is copied in front of the title's interface composite.
    /// `triangle`: one triangle, one instance (the composite's shape).
    /// Only copies and bracketing barriers are recorded; invoked after
    /// `prepare` succeeds so cold pipelines are resolved and dropped draws
    /// never trigger a copy.
    fn before_shown_target(&self, list: &HostList, triangle: bool) {
        if self.depth != 0 {
            return;
        }
        let &[target] = self.targets.as_slice() else {
            return;
        };
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else {
            return;
        };
        if p.compute || p.mesh {
            return;
        }
        crate::hudless::before_target_draw(list, target as This, p, triangle);
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        // (`LARP_SKIP_EMPTY_WORK`: no vertices or no instances)
        if emptywork::skip(emptywork::DRAW, emptywork::no_elements(vertices, instances)) {
            return;
        }
        // (a held run's compute pass draws nothing: its thin pass draws this in its place)
        if self.prepass_pass == PrepassPass::Compute || self.masked_out() {
            return;
        }
        if crate::spec::census_on()
            && let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This)
            && let Some(s) = p.stages.first()
        {
            crate::spec::census_shape(
                s.shader.hash.trim_end_matches("-spec"),
                self.pipeline as usize,
                0,
                Some([vertices, instances, first]),
                false,
            );
        }
        if crate::sched::census_on() {
            crate::sched::draw_in(list.id());
        }
        if crate::framegraph::armed() {
            self.framegraph_note(list, "draw", false, 0, &[]);
        }
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let prepared = self.prepare(list, false);
        if prepared == Prepare::MaskedOut {
            return;
        }
        // (`LARP_SHADER_PROFILE`: after `prepare`, which meets the draw's programs, as a dispatch does)
        if crate::shaderprofile::on() {
            crate::shaderprofile::weigh(Some(("vertices", u64::from(vertices) * u64::from(instances))));
            crate::shaderprofile::before(list, false);
        }
        let ready = prepared == Prepare::Ready;
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        // Guard behind `ready` so a cold pipeline skips the probe and does not
        // spuriously invalidate `self.input_vertex`.
        let rects = ready && self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if rects {
            // (the expansion set vertex buffers of its own on the host list)
            self.input_vertex = None;
        }
        if ran {
            if crate::hudless::wanted() {
                self.before_shown_target(list, vertices == 3 && instances == 1);
            }
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("draw"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded =
                self.record_before(list, false, || format!("draw {count}x{instances} from {from} instance {first_instance}"));
            let hud = self.hud_viewport();
            let frontend = hud.or_else(|| if count == 3 && instances == 1 { self.native_frontend_viewport() } else { None });
            if let Some(viewport) = hud { self.set_hud_scissors(list, viewport); }
            if let Some(viewport) = frontend {
                viewports(&mut self.on_host, list, &[viewport]);
            }
            let (count, instances) = crate::ablate::direct(self.ablate_cut, crate::ablate::Kind::Plain, count, instances);
            if self.ablate_cut != Cut::Issue || !crate::ablate::nothing(list, 0) {
                // SAFETY: an open list with everything set.
                unsafe {
                    list.noted(crate::emptylists::WORK);
                    list.list
                        .DrawInstanced(count, instances, from, first_instance)
                };
            }
            if hud.is_some() { scissors(&mut self.on_host, list, &self.scissors); }
            if frontend.is_some() {
                viewports(&mut self.on_host, list, &self.viewports);
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            // (`LARP_PROGRAM_CAPTURE_CARD`: a captured draw's card-written ranges read back)
            if crate::shaderprofile::on() {
                crate::shaderprofile::after(list);
            }
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            list.draw_counts.drew();
        }
        self.queried(list, ran);
        if !ran {
            // (RECOMP-1, `shaderprofile/drawinputs.rs`: a captured draw's copies go with it all the same)
            if crate::shaderprofile::on() {
                crate::shaderprofile::not_drawn(list);
            }
            list.draw_counts.dropped();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// A title draw on `list`, recorded on the host if `ran`: the title's
    /// occlusion queries open there note it (`crate::query::drawn`), with
    /// the host pipeline's depth, stencil and blend state and the targets
    /// it drew into (diagnostics).
    pub(crate) fn queried(&self, list: &HostList, ran: bool) {
        // (a held run's compute pass draws nothing: its thin pass is the draw)
        if self.prepass_pass == PrepassPass::Compute || !list.queries().open() {
            return;
        }
        crate::query::drawn(list, ran, || match crate::pipeline::peek_host_pipeline(self.pipeline as This) {
            Some(p) if ran => format!(
                "{}; {} colour targets, depth target {}",
                if p.state.is_empty() { "no state" } else { &p.state },
                self.targets.len(),
                self.depth != 0
            ),
            _ => "not drawn".to_owned(),
        });
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::peek_host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// Draw the legacy frontend projection on its authored canvas (Darner / DexNom).
    fn set_hud_scissors(&mut self, list: &HostList, viewport: D3D12_VIEWPORT) {
        map_hud_scissors_into(&mut self.hud_scissors, &self.scissors, viewport);
        scissors(&mut self.on_host, list, &self.hud_scissors);
    }

    fn hud_viewport(&mut self) -> Option<D3D12_VIEWPORT> {
        if !crate::hud_layout::active() {
            return None;
        }
        let &[target] = self.targets.as_slice() else { return None };
        let resource = crate::resource::host_copy_made(target as This)?;
        // SAFETY: the shared host copy remains live for this query.
        let desc = unsafe { resource.texture.GetDesc() };
        let [viewport] = self.viewports.as_slice() else { return None };
        if (desc.Width, desc.Height, desc.Format.0) != (3840, 2160, 28)
            || (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, 3840.0, 2160.0)
        {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        // A stencil quad begins the radar background group. Identify its
        // geometry as well as its shader, since menus use the same shader.
        if pipeline.stages.iter().any(|s| s.shader.hash == "2372f66e8b65736f") {
            self.hud_radar_group = (|| {
                let Root::Table(table) = self.roots_ref(false).first()? else { return None };
                let View::Constant(address, 768) = crate::descriptor::view(*table)? else { return None };
                let mut bytes = [0u8; 16];
                if !crate::host::read_into(address as *const u8, &mut bytes) { return None; }
                let x = f32::from_le_bytes(bytes[..4].try_into().ok()?);
                let translation = f32::from_le_bytes(bytes[12..].try_into().ok()?);
                Some((x - 0.3229167).abs() < 0.0001 && (translation + 0.97083336).abs() < 0.0001)
            })().is_some_and(|matched| matched) as u8;
        }
        let minimap = (|| {
            if !pipeline.stages.iter().any(|s| s.shader.hash == "67e814f3c3be6dac")
                || !pipeline.stages.iter().any(|s| s.shader.hash == "46447d58f4954cd1")
            {
                return None;
            }
            let Root::Table(table) = self.roots_ref(false).first()? else { return None };
            let View::Shader(source, _) = crate::descriptor::view(*table)? else { return None };
            let source = crate::resource::host_copy_made(source as This)?;
            // SAFETY: the shared host copy remains live for this query.
            let source = unsafe { source.texture.GetDesc() };
            // The isolated radar surface observed in the retail Series X capture.
            Some((source.Width, source.Height, source.Format.0) == (994, 624, 87))
        })().unwrap_or(false);
        let radar_group = self.hud_radar_group != 0;
        if minimap {
            // The adjacent clock and mouse glyph are submitted after the
            // radar texture, until the next stencil group starts.
            self.hud_radar_group = 2;
        }
        crate::hud_layout::viewport(*viewport, minimap || radar_group)
    }

    fn native_frontend_viewport(&self) -> Option<D3D12_VIEWPORT> {
        let &(width, height) = larp_core::NATIVE_OUTPUT.get()?;
        if self.depth != 0 {
            return None;
        }
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        if (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, width as f32, height as f32) {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if !pipeline.stages.iter().any(|stage| stage.shader.hash == "0602c2384acbb3b2")
            || !pipeline.stages.iter().any(|stage| stage.shader.hash == "a78d088fa55aa495")
        {
            return None;
        }
        let Root::Table(table) = self.roots_ref(false).first()? else {
            return None;
        };
        let View::Constant(address, 480) = crate::descriptor::view(table.checked_add(64)?)? else {
            return None;
        };
        let mut matrix = [0u8; 64];
        if !crate::host::read_into(address.checked_add(64)? as *const u8, &mut matrix) {
            return None;
        }
        #[rustfmt::skip]
        let legacy_projection: [f32; 16] = [
            2.0 / 3840.0, 0.0, 0.0, 0.0,
            0.0, -2.0 / 2160.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        if !matrix.as_chunks::<4>().0.iter().zip(legacy_projection).all(|(word, expected)| f32::from_le_bytes(*word) == expected)
        {
            return None;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!("the frontend's legacy 4K projection drawn on the 1440p target"));
        Some(D3D12_VIEWPORT { Width: 3840.0, Height: 2160.0, ..*viewport })
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&mut self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements = RectElements::of(p.inputs.iter().filter(|e| e.slot == slot && !e.per_instance).map(|e| (e.offset, e.format)));
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            // A product that overflows u64 is refused, not wrapped: a
            // wrapped size would hand the GPU a tiny buffer for a huge
            // draw.
            let (Some(vertex_len), Some(scratch_len)) = (
                rects_scratch_len(rects, 3, stride),
                rects_scratch_len(rects, 6, stride),
            ) else {
                once!(slot, "rectangles: scratch size overflows, not drawn");
                return false;
            };
            // The view's `SizeInBytes` is u32: a scratch that does not fit
            // in u32 would truncate there, so the view would not describe
            // the bytes the CPU filled. Refused before any allocation.
            if scratch_len > u64::from(u32::MAX) {
                once!(slot, "rectangles: scratch size exceeds u32, not drawn");
                return false;
            }
            if v.address == 0
                || stride == 0
                || !vertices_fit(first, count, stride, u64::from(v.size))
                || crate::shadow::find(from, vertex_len).is_none()
            {
                once!(slot, "rectangles: vertices outside their buffer, not drawn");
                return false;
            }
            // Vertices in memory the GPU owns: title memory there holds
            // nothing (said once, counted).
            if crate::regions::touches_owned(from as usize, vertex_len as usize) {
                crate::regions::refused(crate::regions::Refused::Rects, from as usize, vertex_len as usize);
                return false;
            }
            let Some((gpu, to)) = list.scratch(scratch_len) else {
                return false;
            };
            // SAFETY: the list owns the scratch allocation for all submissions.
            if !unsafe { defer_rect_read(list, from, vertex_len, to as usize, stride as usize, elements) } {
                once!(slot, "rectangles: vertices at a piece's address with no piece, not drawn");
                return false;
            }
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: scratch_len as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { self.on_host.vertex_buffers(list, slot, &[view]) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        // (`LARP_SKIP_EMPTY_WORK`: no indices or no instances)
        if emptywork::skip(emptywork::DRAW, emptywork::no_elements(indices, instances)) {
            return;
        }
        // (a held run's compute pass draws nothing: its thin pass draws this in its place)
        if self.prepass_pass == PrepassPass::Compute || self.masked_out() {
            return;
        }
        if crate::sched::census_on() {
            crate::sched::draw_in(list.id());
        }
        if crate::framegraph::armed() {
            self.framegraph_note(list, "draw", false, 0, &[]);
        }
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        let prepared = self.prepare(list, true);
        if prepared == Prepare::MaskedOut {
            return;
        }
        if crate::shaderprofile::on() {
            crate::shaderprofile::weigh(Some(("vertices", u64::from(indices) * u64::from(instances))));
            crate::shaderprofile::before(list, false);
        }
        let ran = prepared == Prepare::Ready;
        if ran {
            if crate::hudless::wanted() {
                self.before_shown_target(list, false);
            }
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("indexed"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded = self.record_before(list, false, || {
                format!("indexed {indices}x{instances} from {first} base {base} instance {first_instance}")
            });
            let hud = self.hud_viewport();
            if let Some(viewport) = hud {
                self.set_hud_scissors(list, viewport);
                viewports(&mut self.on_host, list, &[viewport]);
            }
            let (indices, instances) = crate::ablate::direct(self.ablate_cut, crate::ablate::Kind::Indexed, indices, instances);
            if self.ablate_cut != Cut::Issue || !crate::ablate::nothing(list, 1) {
                // SAFETY: an open list with everything set.
                unsafe {
                    list.noted(crate::emptylists::WORK);
                    list.list
                        .DrawIndexedInstanced(indices, instances, first, base, first_instance)
                };
            }
            if hud.is_some() {
                scissors(&mut self.on_host, list, &self.scissors);
                viewports(&mut self.on_host, list, &self.viewports);
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            // (`LARP_PROGRAM_CAPTURE_CARD`: a captured draw's card-written ranges read back)
            if crate::shaderprofile::on() {
                crate::shaderprofile::after(list);
            }
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            list.draw_counts.drew();
        }
        self.queried(list, ran);
        if !ran {
            // (RECOMP-1, `shaderprofile/drawinputs.rs`: a captured draw's copies go with it all the same)
            if crate::shaderprofile::on() {
                crate::shaderprofile::not_drawn(list);
            }
            list.draw_counts.dropped();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. Returns [`Prepare::Ready`] when recorded,
    /// [`Prepare::MaskedOut`] when skipped by a zero-pixel quad mask (no drop
    /// and no occlusion-query update), or [`Prepare::Dropped`] if it cannot
    /// run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> Prepare {
        // The ordinal is advanced even if this command is skipped before binding.
        let bounded_serial = if crate::prepass_recovery::on() && self.prepass_pass != PrepassPass::Both {
            let n = self.prepass_serial;
            self.prepass_serial += 1;
            Some(n)
        } else { None };
        // (`LARP_SKIP_EMPTY_WORK`: a maximum of no commands runs none, whatever the records and
        // the count buffer hold; done, nothing dropped. A maximum above 0 is never left out:
        // its counts are in card memory, `emptywork`.)
        if emptywork::skip(emptywork::INDIRECT, emptywork::no_commands(max)) {
            if kind == 2 {
                self.omm_unrecorded();
            }
            return Prepare::Ready;
        }
        // Skip before the argument clamp can mutate the indirect buffer.
        if crate::pipeline::is_skipped(self.pipeline as This) {
            if kind == 2 {
                self.omm_unrecorded();
            }
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return Prepare::Dropped;
        }
        if crate::framegraph::armed() {
            // (the records, `max` of `stride` bytes, and the count's word)
            let records = (arguments, arguments.saturating_add(u64::from(stride.max(4)) * u64::from(max.max(1))));
            let counted = count.map_or((0, 0), |c| (c, c.saturating_add(4)));
            let what = if kind == 2 { "indirect dispatch" } else { "indirect draw" };
            self.framegraph_note(list, what, kind == 2, 0, &[records, counted]);
        }
        // On purpose (`LARP_AMORTIZE`): handled, nothing recorded; `Ready`, so the caller counts no drop.
        if self.amortized(list, kind == 2) {
            if kind == 2 {
                self.omm_unrecorded();
            }
            return Prepare::Ready;
        }
        if crate::pipeline::is_builder(self.pipeline as This) {
            return Prepare::Dropped;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        if self.prepass_pass == PrepassPass::Compute && matches!(kind, DRAW | INDEXED) {
            return Prepare::Ready;
        }
        // (done: nothing of it exists)
        if kind != DISPATCH && self.masked_out() {
            return Prepare::MaskedOut;
        }
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return Prepare::Dropped;
        };
        // Re-check quad mask once a cold pipeline resolves synchronously,
        // matching the warm fast-path above without a second `host_pipeline` call.
        if kind != DISPATCH && self.is_masked_out(p) {
            return Prepare::MaskedOut;
        }
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("rectangles: indirect ones without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return Prepare::Dropped;
        }
        // (a draw's or mesh dispatch's is chosen in `prepare_for`)
        let second = if kind == DISPATCH { crate::formalt::of(self.pipeline as usize, p, p) } else { None };
        let p = second.unwrap_or(p);
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = self.memo.find(arguments, len, Asker::Indirect) else {
            why("arguments outside title buffers");
            return Prepare::Dropped;
        };
        let counter = match count {
            Some(at) => match self.memo.find(at, 4, Asker::Indirect) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return Prepare::Dropped;
                }
            },
            None => None,
        };
        // `LARP_DRAW_LEAN` (#3043): the signatures are borrowed from the cache that keeps them
        // for the process (no reference taken and given back per execution).
        let lean = crate::drawlean::on();
        let owned_signature;
        let signature_raw;
        let Some(signature) = (if !matches!(kind, DRAW | INDEXED | DISPATCH | MESH) {
            None
        } else if lean {
            signature_raw = host_signature_raw(kind, stride);
            // SAFETY: a signature the process-wide cache holds to the end (`host_signature_made`).
            signature_raw.as_ref().and_then(|raw| unsafe { ID3D12CommandSignature::from_raw_borrowed(raw) })
        } else {
            owned_signature = host_signature(kind, stride);
            owned_signature.as_ref()
        }) else {
            why("no host signature");
            return Prepare::Dropped;
        };
        let offset = args.offset(arguments);
        // (Upstream #532: the host takes records and counts at whole dwords only.)
        if !offset.is_multiple_of(4) || counter.as_ref().is_some_and(|(s, at)| !s.offset(*at).is_multiple_of(4)) {
            why("unaligned host indirect offset");
            return Prepare::Dropped;
        }
        // A dispatch by a program that takes the number of its first group,
        // which may have more groups than the host runs in one dimension:
        // in parts if its program's record can pass that
        // (`crate::indirect::bounded` says no), else as the title made it.
        let based = if kind == DISPATCH && max == 1 && count.is_none() {
            group_base(p)
        } else {
            None
        };
        let exempt = based
            .and(p.stages.first())
            .and_then(|stage| crate::indirect::bounded(stage.shader.hash.as_str()));
        let parts_owned;
        let parts_raw;
        let parts = based.filter(|_| exempt.is_none()).zip(if lean {
            parts_raw = host_signature_raw(DISPATCH, crate::indirect::PART_BYTES as u32);
            // SAFETY: as `signature` above.
            parts_raw.as_ref().and_then(|raw| unsafe { ID3D12CommandSignature::from_raw_borrowed(raw) })
        } else {
            parts_owned = host_signature(DISPATCH, crate::indirect::PART_BYTES as u32);
            parts_owned.as_ref()
        });
        // LARP_MESH_SPLIT_GROUPS: a mesh dispatch runs twice the groups (the split
        // shader emits half the primitives a group, reading meshlet groupId>>1).
        let mesh_split = kind == MESH && larp_shader::emit::xcost::split_groups();
        let (bounded, at) = {
            args.refresh(list, arguments, len, Ask::sized(Who::Indirect, len));
            if let Some((s, at)) = &counter {
                s.refresh(list, *at, 4, Ask::sized(Who::Indirect, 4));
            }
            // The title's own record is executed where it is, in its host
            // copy: an indirect execution as the title made it. By the
            // title's ordering a record holds what its writer put there when
            // it is executed (its barrier to execute-indirect after the
            // write, passed through, or its wait for the writer's value: a
            // barrier at the start of the host list after it, `crate::list`
            // `cut`), and the title bounds nothing itself;
            // a clamp pass per such
            // record changed the counts of none. The list's budget does not
            // apply to it. Records executed in parts are clamped: a clamp
            // binds a compute pipeline of its own and copies clamped active
            // records into a place of a scratch buffer.
            //
            // `LARP_INDIRECT_GUARD` (off by default, `crate::indirect::guard_mode`):
            // a dispatch record the title's processor writes (the batch
            // culls) is read by the execution from a place of the list's
            // own upload memory, which the processor fills from title
            // memory when the list's submission is prepared; in the watch
            // form the record is only read then and executed where it is.
            // No pass, no barrier, and nothing of the list's state is
            // touched: the place is another buffer and offset for the same
            // execution.
            let guard = if kind == DISPATCH
                && max == 1
                && count.is_none()
                && parts.is_none()
                && crate::indirect::guard_mode() != crate::indirect::Guard::Off
            {
                p.stages
                    .first()
                    .map(|stage| stage.shader.hash.as_str())
                    .filter(|hash| {
                        crate::indirect::bounded(hash.trim_end_matches("-spec")) == Some(crate::indirect::Bound::Cpu)
                    })
                    .and_then(|hash| {
                        let tag = hash.get(..8).and_then(|digits| u32::from_str_radix(digits, 16).ok()).unwrap_or(u32::MAX);
                        crate::indirect::guard(list, tag, arguments, stride, &args)
                    })
            } else {
                None
            };
            let unclamped = parts.is_none() && !mesh_split;
            let bounded = if parts.is_some() {
                crate::indirect::bound_split(list, (&args.buffer, offset)).map(|(b, at)| (Some(b), at))
            } else if mesh_split {
                crate::indirect::mesh_double(list, (&args.buffer, offset), max).map(|(b, at)| (Some(b), at))
            } else if let Some((place, at)) = guard {
                Some((Some(place), at))
            } else if lean {
                // (`LARP_DRAW_LEAN`: the title's record buffer is used where it is, not cloned)
                Some((None, offset))
            } else {
                Some((Some(args.buffer.clone()), offset))
            };
            let Some((bounded, at)) = bounded else {
                why("not bounded (no clamp, or arguments not 4-byte aligned)");
                return Prepare::Dropped;
            };
            #[cfg(feature = "diagnostics")]
            note_based(exempt, parts.is_some().then_some(p));
            // Diagnostics: whether a record executed as made by its count's
            // bound asks more than the host runs.
            #[cfg(feature = "diagnostics")]
            let checked = exempt.is_some() && {
                let tag = p.stages.first().and_then(|s| u32::from_str_radix(s.shader.hash.get(..8)?, 16).ok());
                crate::indirect::record_check(list, (bounded.as_ref().unwrap_or(&args.buffer), at), tag.unwrap_or(u32::MAX))
            };
            #[cfg(not(feature = "diagnostics"))]
            let checked = false;
            // (A clamp or a check bound its own compute pipeline and root.)
            if !unclamped || checked {
                self.host_compute_lost();
            }
            // Where the record is in what the execution reads: in the
            // scratch buffer, or in the host copy itself.
            (bounded, at)
        };
        let bounded: &ID3D12Resource = bounded.as_ref().unwrap_or(&args.buffer);
        let counter = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
        // `LARP_ABLATE` (measuring): in an `issue ` or `one ` phase the group's draws and dispatches
        // read a record of ours in place of the title's, the prepass and its routing below as the
        // draw itself. A dispatch in parts reads as many records as it has parts.
        let cut = if kind == DISPATCH { self.ablate_now().of_dispatch() } else { self.ablate_now() };
        let counted = counter.is_some();
        let records = if parts.is_some() { crate::indirect::SPLIT } else { max };
        let instead = crate::ablate::instead(cut, (kind, stride, records), (bounded, at), counter);
        let as_made = instead.is_none();
        let ((bounded, at), counter) = instead.unwrap_or(((bounded, at), counter));
        let noted = |list: &HostList| {
            crate::statesets::indirect(list, kind, max, counted);
            crate::ablate::indirect(cut, kind, max, counted, as_made);
        };
        let dispatch_sig_owned;
        let dispatch_sig_raw;
        let dispatch_sig = if kind == MESH && parts.is_none() && !mesh_split && max == 1 {
            if lean {
                dispatch_sig_raw = host_signature_raw(DISPATCH, stride);
                // SAFETY: a signature the process-wide cache holds to the end.
                dispatch_sig_raw.as_ref().and_then(|raw| unsafe { ID3D12CommandSignature::from_raw_borrowed(raw) })
            } else {
                dispatch_sig_owned = host_signature(DISPATCH, stride);
                dispatch_sig_owned.as_ref()
            }
        } else {
            None
        };
        let mut routed_fallback = None;
        let prepared = match kind {
            MESH if bounded_serial.is_some() => {
                let serial = bounded_serial.unwrap();
                if self.prepass_pass == PrepassPass::Admit {
                    if dispatch_sig.is_some() && stride == 12 {
                        if self.prepass_round == 0 {
                            self.bounded_mesh_admit(
                                list, p, serial, arguments, count, (bounded, at),
                                counter,
                            );
                        } else if let Some((b, o)) = self.prepass_refused.get(&serial).cloned() {
                            // The next batch admits what the full one refused (its record's +12).
                            self.bounded_mesh_admit(list, p, serial, arguments, count, (&b, o + 12), None);
                        }
                    }
                    return Prepare::Ready;
                }
                if self.prepass_pass == PrepassPass::Compute {
                    if let Some(sig) = dispatch_sig {
                        self.bounded_mesh_compute(list, serial, arguments, count, sig);
                    }
                    return Prepare::Ready;
                }
                // The second round draws only what the first refused.
                let refused = if self.prepass_round > 0 {
                    let Some(r) = self.prepass_refused.remove(&serial) else { return Prepare::Ready };
                    Some(r)
                } else {
                    None
                };
                if let Some(route) = self.prepass_routed.remove(&serial)
                    && route.computed && route.pipeline == self.pipeline && route.arguments == arguments && route.count == count
                    && let Some((_, thin, _)) = crate::pipeline::prepass_pipelines(self.pipeline as This)
                {
                    self.prepass = route.binding;
                    crate::formalt::passed_by(self.pipeline as usize, p);
                    if self.prepare_bound(list, thin, false) == Prepare::Ready {
                        // Only the admitted record can contain nonzero groups.
                        list.noted(crate::emptylists::WORK);
                        unsafe { list.list.ExecuteIndirect(signature, 1, &route.buffer, route.offset, None, 0) };
                        if self.prepass_round == 0 {
                            noted(list);
                            // What the full batch refused is the next batch's (`flush_run`), in
                            // order: refused dispatches are always the batch's last.
                            self.prepass_refused.insert(serial, (route.buffer, route.offset));
                            return Prepare::Ready;
                        }
                        // Second round: the original program draws only what even a batch of
                        // its own refused (no table room: over 4,096 groups, y or z over 1).
                        routed_fallback = Some((route.buffer, route.offset + 12));
                    }
                }
                if routed_fallback.is_none() && let Some((b, o)) = refused {
                    // Second round without a route of its own: the refused part, as made.
                    routed_fallback = Some((b, o + 12));
                }
                // Failed/missing admission or thin bind: execute the entire
                // original record, not a clamped or partially consumed one.
                self.prepare_for(list, false, true)
            }
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            // One record: its prepass (`LARP_MESH_PREPASS`) runs the same groups from the same
            // record (a mesh record is a dispatch's three counts). More records would number
            // their groups alike: run as before.
            MESH if dispatch_sig.is_some() => {
                let dispatch_sig = dispatch_sig.unwrap();
                self.mesh_repack_census(crate::mesh_repack::indirect_group_count(arguments));
                self.prepare_mesh(list, p, None, |l| {
                    // SAFETY: an open list with the compute form bound; the record and its
                    // count live while the list holds them.
                    unsafe {
                        l.noted(crate::emptylists::WORK);
                        l.list.ExecuteIndirect(
                            dispatch_sig,
                            max,
                            bounded,
                            at,
                            counter.map(|c| c.0),
                            counter.map_or(0, |c| c.1),
                        );
                    }
                })
            }
            MESH => {
                // LARP_MESH_REPACK=census: record this cull-fed mesh draw's raw facts too
                // (the hot mesh programs run indirect); the group count is the record's x.
                self.mesh_repack_census(crate::mesh_repack::indirect_group_count(arguments));
                if max > 1 && crate::pipeline::prepass_pipelines(self.pipeline as This).is_some() {
                    PREPASSED[4].fetch_add(1, Ordering::Relaxed);
                }
                self.prepare_for(list, false, true)
            }
            DISPATCH => {
                // (only the bind: what goes by the program's name here keeps the program)
                let bound = if second.is_some() { p } else { self.spec_select(p) };
                if self.bind(list, bound, true) {
                    Prepare::Ready
                } else {
                    Prepare::Dropped
                }
            }
            _ => Prepare::Dropped,
        };
        // A held run's compute pass draws nothing (its thin pass draws).
        if self.prepass_pass == PrepassPass::Compute {
            return Prepare::Ready;
        }
        match prepared {
            Prepare::Ready => {}
            Prepare::MaskedOut => return Prepare::MaskedOut,
            Prepare::Dropped => {
                if kind == DISPATCH && crate::omm::on() && crate::omm::vet::bakes(p) {
                    crate::omm::link::dispatch_not_recorded();
                }
                why("prepare failed");
                return Prepare::Dropped;
            }
        }
        let (bounded, at, counter) = match &routed_fallback {
            Some((b, at)) => (b, *at, None),
            None => (bounded, at, counter),
        };
        if kind == DISPATCH {
            self.observe_rr_dispatch(p);
            // Opacity micromaps (`crate::omm::link`): a bake program dispatched indirectly (the
            // tracer is: the 12-09 12:35 run saw 0 dispatches by `dispatch`, and 0.9 ms a frame of
            // the program) records its bake here, with the arguments the title's own
            // (`bounded`, `at`: not touched) and the state set again as the dispatch has it.
            if !self.omm_bake(list, p, crate::omm::link::Path::Indirect) {
                why("opacity micromaps: the pipeline could not be bound again after the bake");
                return Prepare::Dropped;
            }
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        #[cfg(not(feature = "diagnostics"))]
        list.note_program(|| self.program_text("indirect"));
        #[cfg(feature = "diagnostics")]
        self.draw_bytes(
            list,
            Some(crate::capture::ByteView {
                label: "indirect arguments".to_owned(),
                address: arguments,
                len,
                note: format!("kind {kind}, {max} record(s) of {stride} bytes, as the execution reads them"),
                host: if parts.is_some() {
                    Err("clamped into the scratch buffer in parts: not read".to_owned())
                } else {
                    Ok((bounded.clone(), at, format!("copy {} {}", args.id(), args.placement()), len))
                },
            }),
        );
        #[cfg(feature = "diagnostics")]
        let cells = if kind == DISPATCH { None } else { self.cells_before(list) };
        #[cfg(feature = "diagnostics")]
        let recorded = self.record_before(list, kind == DISPATCH, || {
            format!("indirect kind {kind} max {max} stride {stride} at {arguments:#x}{}", if parts.is_some() { " in parts" } else { "" })
        });
        if kind == DISPATCH {
            self.read_pixels(list, p, true);
            crate::ablate::dispatch_indirect(cut, max, as_made);
        }
        // The parts executed: all of them, or with `LARP_INDIRECT_SPLIT` those the screen can fill.
        let parts_run = match (&parts, p.stages.first()) {
            (Some(_), Some(stage)) => crate::indirect::parts_of(stage.shader.hash.as_str()),
            _ => crate::indirect::SPLIT,
        };
        // A program with native code (`crate::native`), dispatched indirectly: the same keys as the
        // direct path; the records, the parts and the group base stay the title's, only the bound
        // pipeline changes. Check mode runs the translation's execution first, then the check
        // variant's (the title keeps the translation's result).
        let nat = if kind == DISPATCH && crate::native::any_on() { self.native_indirect(list, p) } else { crate::native::Indirect::No };
        // SAFETY: an open list with everything set; the scratch buffer and
        if crate::spec::census_on()
            && let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This)
            && let Some(s) = p.stages.first()
        {
            // Indirect: the dispatch shape lives in a GPU buffer, not read on the
            // CPU; counted as its own class (the census accounts for it, never
            // silently drops it).
            crate::spec::census_shape(s.shader.hash.trim_end_matches("-spec"), self.pipeline as usize, 0, None, true);
        }
        if crate::shaderprofile::on() {
            // (the size is the card's to read)
            crate::shaderprofile::weigh(None);
            // (a captured dispatch's groups are read back from there; one record without a count)
            let arguments = (kind == DISPATCH && max == 1 && counter.is_none())
                .then(|| crate::shaderprofile::Arguments { buffer: bounded, at, records: if parts.is_some() { parts_run } else { 1 } });
            crate::shaderprofile::before_indirect(list, kind == DISPATCH, arguments);
        }
        // host copies are kept alive by the list, and the signature is cached.
        let mut exec = || unsafe {
            if let Some(((param, dword), signature)) = &parts {
                for part in 0..parts_run {
                    compute_dword(list, *param, part * crate::indirect::PART, *dword);
                    let at = at + u64::from(part) * crate::indirect::PART_BYTES;
                    list.noted(crate::emptylists::WORK);
                    list.list.ExecuteIndirect(*signature, 1, bounded, at, None, 0);
                }
                compute_dword(list, *param, 0, *dword);
                self.sent.forget(true, *param);
            } else {
                list.noted(crate::emptylists::WORK);
                list.list.ExecuteIndirect(
                    signature,
                    max,
                    bounded,
                    at,
                    counter.map(|c| c.0),
                    counter.map_or(0, |c| c.1),
                )
            }
        };
        match nat {
            crate::native::Indirect::No => {
                if kind != DISPATCH && self.prepass_round == 0 {
                    noted(list);
                }
                let counted = if kind == MESH { crate::drawcounts::begin(list, Some(p)) } else { None };
                exec();
                crate::drawcounts::end(list, counted);
            }
            crate::native::Indirect::Run { i, pso, konst } => {
                // SAFETY: an open list; the native pipeline has the bound root signature, whose
                // parameters the bind set.
                unsafe { compute_pipeline(&mut self.on_host, list, &pso) };
                exec();
                if let Some(ring) = &konst {
                    crate::barriers::constants_read(list, ring);
                }
                self.host_pipeline = pso.as_raw() as usize;
                list.keep(&pso);
                crate::native::ran_native(i);
            }
            crate::native::Indirect::Check { i, pso, param, dword, word, number, scratch, konst } => {
                exec();
                let barrier = [D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }];
                // SAFETY: an open list; the check pipeline has the bound root signature; the check
                // dword is read by no translation of the program (its contract), and is sent again
                // at the next bind.
                unsafe {
                    list.noted(crate::emptylists::BARRIER);
                    list.list.ResourceBarrier(&barrier);
                    compute_dword(list, param, word, dword);
                    compute_pipeline(&mut self.on_host, list, &pso);
                }
                exec();
                if let Some(ring) = &konst {
                    crate::barriers::constants_read(list, ring);
                }
                self.host_pipeline = pso.as_raw() as usize;
                self.sent.forget(true, param);
                list.keep(&pso);
                list.keep(&scratch);
                crate::native::checked(i, number, 0);
            }
        }
        if kind == DISPATCH {
            self.read_pixels(list, p, false);
            self.count_finite(list, p);
        }
        #[cfg(feature = "diagnostics")]
        crate::passrec::after(list, recorded);
        // (`LARP_PROGRAM_CAPTURE_CARD`: a captured draw's card-written ranges read back)
        if crate::shaderprofile::on() {
            crate::shaderprofile::after(list);
        }
        #[cfg(feature = "diagnostics")]
        self.cells_after(list, cells);
        #[cfg(feature = "diagnostics")]
        self.note_views(list, kind == DISPATCH, Some(if parts.is_some() { None } else { Some((arguments, len)) }));
        if kind == DISPATCH {
            list.draw_counts.dispatched();
        } else {
            list.draw_counts.drew();
        }
        Prepare::Ready
    }
}

/// The thread groups that hold `threads` threads in each dimension of a
/// compute pipeline's program: each count divided by the console program's
/// group size, rounded up. The host starts every lane of the last group.
fn groups_of(p: &HostPipeline, threads: [u32; 3]) -> [u32; 3] {
    let Some(stage) = p.stages.first() else { return threads };
    let Some(group) = stage.translated().threads.filter(|g| !g.contains(&0)) else {
        once!(
            pipeline = %p.name,
            "dispatch: counted in threads, of a program without a thread-group size; the counts are dispatched as \
             groups"
        );
        return threads;
    };
    std::array::from_fn(|d| threads[d].div_ceil(group[d]))
}

/// Diagnostics: indirect dispatches of programs with a group base executed
/// as made, by [`crate::indirect::Bound`], and those split, by program.
#[cfg(feature = "diagnostics")]
static BASED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
#[cfg(feature = "diagnostics")]
static SPLIT_BY: std::sync::Mutex<Option<std::collections::HashMap<String, u64>>> = std::sync::Mutex::new(None);

/// Diagnostics: an indirect dispatch of a program with a group base,
/// executed as made by its count's bound (`exempt`), or split (`split`,
/// its pipeline).
#[cfg(feature = "diagnostics")]
fn note_based(exempt: Option<crate::indirect::Bound>, split: Option<&crate::pipeline::host::HostPipeline>) {
    if let Some(b) = exempt {
        BASED[b as usize].fetch_add(1, Ordering::Relaxed);
    }
    if let Some(p) = split {
        let hash = p.stages.first().map_or("?", |s| s.shader.hash.as_str());
        let mut by = SPLIT_BY.lock().unwrap_or_else(|e| e.into_inner());
        let by = by.get_or_insert_with(Default::default);
        match by.get_mut(hash) {
            Some(n) => *n += 1,
            None => {
                by.insert(hash.to_owned(), 1);
            }
        }
    }
}

/// The split lines (diagnostics): indirect dispatches of programs with a
/// group base, executed as made or in parts, and the check of those
/// executed as made, per frame.
#[cfg(feature = "diagnostics")]
fn split_report(frames: f64) {
    let [cpu, writer, screen, unread] = [0, 1, 2, 3].map(|i| BASED[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let mut by: Vec<(String, u64)> =
        SPLIT_BY.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default().into_iter().collect();
    by.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let split = by.iter().map(|(_, n)| *n).sum::<u64>() as f64 / frames;
    let most: Vec<String> = by.iter().take(16).map(|(h, n)| format!("{h} {:.1}", *n as f64 / frames)).collect();
    tracing::debug!(
        "  indirect dispatches of programs that take their first group's number, per frame: {:.1} executed as the \
         title made them ({cpu:.1} bounded by the CPU's caps, {writer:.1} by their writer's groups, {screen:.1} by \
         the screen's tiles, {unread:.1} with no bound read and nothing read that passes the limit); {split:.1} \
         executed in parts through our clamp pass ({} programs), by program, most first: {}",
        cpu + writer + screen + unread,
        by.len(),
        most.join(", "),
    );
    let asked = &crate::indirect::EXEMPT_ASKED;
    let [over, largest, tag] = [0, 1, 2].map(|i| asked[i].swap(0, Ordering::Relaxed));
    tracing::debug!(
        "  indirect records executed as made that asked more than 65,535 groups in a dimension (must be 0; a \
         program that does belongs in indirect.rs OVER): {:.1} per frame; the most groups in x one asked: \
         {largest}; a program one of them was of: {}",
        over as f64 / frames,
        if over == 0 { "none".to_owned() } else { format!("{tag:08x}") },
    );
}

/// Where a compute pipeline's program takes the number of its first thread
/// group (`larp_shader::emit::USER_GROUP_BASE`): the root parameter of
/// its user data and the dword in it.
fn group_base(p: &crate::pipeline::host::HostPipeline) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let base = RootType::Other(larp_shader::emit::USER_GROUP_BASE);
    let word = stage.translated().host.user_data.iter().find(|u| u.root == base)?;
    Some((param, word.index))
}

/// A rectangle draw's vertex elements of one slot (offset, format): with `LARP_RECT_INPUTS`
/// (launch, default off; port of larpcity #2165, vfrcp's fork) held in place (D3D12 input
/// layouts hold 32 elements at most), not in a vector made per draw. The same elements, in the
/// same order.
enum RectElements {
    Made(Vec<(u32, u32)>),
    Held(usize, [(u32, u32); 32]),
}

impl RectElements {
    fn of(elements: impl Iterator<Item = (u32, u32)>) -> RectElements {
        // (the code's own way since 21 Dec, formerly `LARP_RECT_INPUTS`)
        let mut held = [(0, 0); 32];
        let mut n = 0;
        for e in elements {
            if n == held.len() {
                // (More than D3D12 allows: as before.)
                let mut made = held.to_vec();
                made.push(e);
                return RectElements::Made(made);
            }
            held[n] = e;
            n += 1;
        }
        RectElements::Held(n, held)
    }
}

impl std::ops::Deref for RectElements {
    type Target = [(u32, u32)];
    fn deref(&self) -> &[(u32, u32)] {
        match self {
            RectElements::Made(v) => v,
            RectElements::Held(n, e) => &e[..*n],
        }
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
pub(crate) fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    type Made = Vec<((u32, u32), ID3D12CommandSignature)>;
    // Each thread keeps the ones it asked for: the lock is taken at a
    // thread's first ask of a kind only.
    thread_local! {
        static MINE: std::cell::RefCell<Made> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let mine = MINE.with_borrow(|m| m.iter().find(|(k, _)| *k == (kind, stride)).map(|(_, s)| s.clone()));
    if mine.is_some() {
        return mine;
    }
    let signature = host_signature_made(kind, stride)?;
    MINE.with_borrow_mut(|m| m.push(((kind, stride), signature.clone())));
    Some(signature)
}

/// [`host_signature`] as a borrowed pointer (`LARP_DRAW_LEAN`, #3043): no reference is taken.
/// The pointer stays valid to the end of the process: [`host_signature_made`]'s cache keeps
/// every signature it made and never lets one go.
fn host_signature_raw(kind: u32, stride: u32) -> Option<*mut std::ffi::c_void> {
    thread_local! {
        static MINE: std::cell::RefCell<Vec<((u32, u32), usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    if let Some(raw) = MINE.with_borrow(|m| m.iter().find(|(k, _)| *k == (kind, stride)).map(|(_, r)| *r)) {
        return Some(raw as *mut std::ffi::c_void);
    }
    let signature = host_signature_made(kind, stride)?;
    let raw = signature.as_raw() as usize;
    MINE.with_borrow_mut(|m| m.push(((kind, stride), raw)));
    Some(raw as *mut std::ffi::c_void)
}

/// [`host_signature`], from the signatures every thread shares.
fn host_signature_made(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature: refused");
        return None;
    }
    let signature = signature?;
    #[cfg(feature = "diagnostics")]
    crate::passes::signature(&signature, kind);
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// For the table at `table`, the entries among the shader's half places
/// there (`halves`, their dwords, `HostShader::half_views`) whose view has
/// an unsigned twin (`crate::halves::twin`): (entry, view, twin). Each half
/// place's view is counted by its format (`crate::halves::looked`).
fn half_twins(
    heap: &crate::descriptor::Heap,
    live: &crate::descriptor::stage::Live,
    table: u64,
    halves: &[u32],
) -> Vec<(u32, View, View)> {
    let mut twins = Vec::new();
    for &dword in halves {
        let k = dword / 8;
        let handle = table + u64::from(k) * 32;
        // (An entry past the heap's end has no record: the list names the null slot.)
        let view = if heap.index(handle).is_none() {
            None
        } else if let Some(r) = crate::descriptor::staged_record(handle)
            && let Some(taken) = crate::descriptor::stage::find(&r, live)
        {
            Some(taken.view().clone())
        } else {
            crate::descriptor::view(handle)
        };
        if let Some(twin) = crate::halves::looked(view.as_ref())
            && let Some(view) = view
            && !twins.iter().any(|w: &(u32, View, View)| w.0 == k)
        {
            twins.push((k, view, twin));
        }
    }
    twins
}

/// The format of the typed buffer view at a half place (`dword` of the table at `table`), found
/// as [`half_twins`] finds it: None when the place holds no typed buffer view (`crate::native`).
fn half_place_format(
    heap: &crate::descriptor::Heap,
    live: &crate::descriptor::stage::Live,
    table: u64,
    dword: u32,
) -> Option<u32> {
    let handle = table + u64::from(dword / 8) * 32;
    heap.index(handle)?;
    let view = if let Some(r) = crate::descriptor::staged_record(handle)
        && let Some(taken) = crate::descriptor::stage::find(&r, live)
    {
        Some(taken.view().clone())
    } else {
        crate::descriptor::view(handle)
    };
    crate::halves::buffer_format(view.as_ref()?)
}

/// The kind a list's entry is made readable as: its class in the table's
/// layout ([`Built::entries`]).
fn entry_kind(entry: u32) -> ResourceType {
    match entry >> crate::tablefill::CLASS_SHIFT & 3 {
        crate::tablefill::SRV => ResourceType::Srv,
        crate::tablefill::UAV => ResourceType::Uav,
        _ => ResourceType::Cbv,
    }
}

/// The word of the table entry at `handle` if its record carries bytes of
/// the fed heap (`crate::descriptor::stage::carried_bytes`): their place in
/// the heap view (`larp_shader::emit::BYTES_IN_HEAP`), and the list's
/// read of them noted, as for a table's constants ([`table_constants`]):
/// they are complete before the list is closed, and its submission goes
/// behind their copies. No view is made and nothing is held; the word
/// stands while the list does. None for any other record, and for bytes the
/// heap view does not show on 16 bytes (or with no heap view): that entry
/// is a view like any other.
fn bytes_word(list: &HostList, host: &crate::descriptor::host::HostHeap, handle: u64) -> Option<u32> {
    let r = crate::descriptor::staged_record(handle)?;
    let (at, len) = crate::descriptor::stage::carried_bytes(&r)?;
    let units = host.heap_view(at, len)?;
    let copy = crate::heapfeed::copy_holding(at, u64::from(len))?;
    copy.refresh(list, at, u64::from(len), Ask::sized(Who::TableSrv, u64::from(len)));
    Some(larp_shader::emit::BYTES_IN_HEAP | units)
}

/// A list's entry (its index and class) with what a walk found: what its
/// word is ([`Own`]), whether its work is owed again ([`OWED`]) and how long
/// the work done stands ([`Lasts`]).
fn walked(entry: u32, found: &Entry) -> u32 {
    entry & !(3 << OWN_SHIFT | OWED | 3 << LASTS_SHIFT)
        | (found.own as u32) << OWN_SHIFT
        | if found.owed { OWED } else { 0 }
        | (found.lasts as u32) << LASTS_SHIFT
}

impl Built {
    /// Sets `owed` and `owing` by the entries that are [`OWED`].
    fn owe(&mut self) {
        self.owing.clear();
        self.owing.resize(self.words.len().div_ceil(64), 0);
        self.owed = 0;
        for &e in &self.entries {
            if e & OWED != 0 {
                let k = (e & crate::tablefill::INDEX) as usize;
                self.owing[k / 64] |= 1 << (k % 64);
                self.owed += 1;
            }
        }
    }

    /// Whether the entry at slot `k` of the table is owed.
    fn owes(&self, k: u32) -> bool {
        self.owing.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0)
    }
}

/// How long the work of `readable`'s answer stands; with none, it is owed
/// at every read.
fn lasts_of(steady: Option<Steady>) -> Lasts {
    steady.map_or(Lasts::Counts, Steady::lasts)
}

/// What a depth view does with its texture: `DEPTH_READ` if the view
/// writes no plane the format has (the title's read-only flags, with
/// which the host view is made), else `DEPTH_WRITE`
/// (`State::targets_used` notes each).
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// `staged`: the staged view the list took for `view`. What its making
/// resolved is used in place of resolving the view again: a buffer view's
/// copy (`crate::descriptor::stage`'s `Answer`), and what a use of a texture
/// view finds it to be (`crate::descriptor::host::TextureUse`: the view a
/// placed one stands for, the host copy, a cast, an alias). What is left
/// here is the list's and the command's: the note of the use, an alias's
/// copy, the cast's read or write, the twin's hold. Returns what a later use
/// of the view in the same list needs ([`Steady`]); none: all of this again.
///
/// A buffer view's copy whose card buffer is the layer's
/// (`Shadow::only_held`: the fed heap, pieces, memory the GPU owns, a
/// buffer object's copy) needs of the list only that it hold the copy
/// (`Shadow::owned_use`), so the answer stands while the list does; of a
/// buffer object's copy, until a write lock on an object opens (the use
/// under an open lock is noted, `crate::bufobj::opened`). Any other copy
/// gets its refresh step, which stands until the list's refreshes are
/// emptied. Shaders' writes through a copy whose writes do not stay are
/// declared at every use.
fn readable(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    staged: Option<&crate::descriptor::stage::Taken>,
) -> Option<Steady> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    #[cfg(feature = "diagnostics")]
    let _timed = drawstat::span(drawstat::READABLE, drawstat::READABLE_T);
    #[cfg(feature = "diagnostics")]
    crate::texevents::picked(view);
    #[cfg(feature = "diagnostics")]
    if let View::Shader(resource, _) = view
        && crate::descriptor::host::is_texture_view(view)
    {
        crate::texevents::drawn_object(*resource as crate::object::This);
    }
    // Diagnostics: what the ask found.
    #[cfg(feature = "diagnostics")]
    let mut found = drawstat::OTHER;
    const UNORDERED_ACCESS: u32 = 0x8;
    // A view of nothing: nothing to make readable, now or later.
    if crate::descriptor::stage::of_nothing(view) {
        #[cfg(feature = "diagnostics")]
        drawstat::add(found, 1);
        return Some(Steady::Any);
    }
    let mut steady = None;
    // A texture view's resolution, kept by its staged view.
    let kept = staged.and_then(crate::descriptor::stage::Taken::texture);
    #[cfg(feature = "diagnostics")]
    if let Some(kept) = kept {
        use crate::descriptor::host::texture_check;
        drawstat::add(drawstat::TEXTURE_KEPT, 1);
        texture_check::compare(view, kept);
    }
    let fresh_placed;
    let placed = match kept {
        Some(kept) => kept.placed.as_ref(),
        None => {
            fresh_placed = crate::descriptor::host::placed_texture(view);
            fresh_placed.as_ref()
        }
    };
    let view = placed.unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    let fresh;
    let copy = match staged.and_then(crate::descriptor::stage::Taken::answer) {
        Some((resolved, _stamp, _range)) => {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_STAGED, 1);
                let (shadow, address, len) = resolved;
                let now = crate::descriptor::host::buffer_copy(view);
                resolved_check::compare(
                    Asker::TableView.words(),
                    "the staged view",
                    address,
                    len,
                    _stamp,
                    Some(_range),
                    Some((shadow, address, len)),
                    now.as_ref().map(|(s, a, l)| (&**s, *a, *l)),
                );
            }
            resolved.0.used_again();
            Some(resolved)
        }
        // A view of a texture has no buffer copy.
        None if kept.is_some() => None,
        None => {
            #[cfg(feature = "diagnostics")]
            if crate::descriptor::host::buffer_range(view).is_some_and(|r| r.1 > 0) {
                drawstat::add(drawstat::FINDS + Asker::TableView as usize, 1);
            }
            fresh = crate::descriptor::host::buffer_copy(view);
            fresh.as_ref().map(|(copy, address, len)| (&**copy, *address, *len))
        }
    };
    if let Some((shadow, address, len)) = copy {
        let who = match kind {
            ResourceType::Srv => Who::TableSrv,
            ResourceType::Uav => Who::TableUav,
            ResourceType::Cbv => Who::TableCbv,
            _ => Who::TableOther,
        };
        // Shaders' writes through it stay in the buffer, with nothing to
        // declare: the fed heap. Through any other copy they are declared at
        // every use.
        let declared = kind == ResourceType::Uav && !shadow.writes_stay();
        if shadow.only_held() {
            let _first = shadow.owned_use(list, address, len, Ask::sized(who, len));
            steady = match (shadow.uploaded(), declared) {
                (_, true) => None,
                (true, false) => Some(Steady::Object),
                (false, false) => Some(Steady::Held { writes: shadow.writes_stay() }),
            };
            #[cfg(feature = "diagnostics")]
            {
                found = drawstat::BUFFER_OWNED;
                drawstat::add(if _first { drawstat::OWNED_FIRST } else { drawstat::OWNED_AGAIN }, 1);
                drawstat::add(drawstat::OWNED_OBJECT, u64::from(matches!(steady, Some(Steady::Object))));
            }
        } else {
            shadow.refresh(list, address, len, Ask::sized(who, len));
            if !declared {
                steady = Some(Steady::Read);
            }
            #[cfg(feature = "diagnostics")]
            {
                found = drawstat::BUFFER_REFRESH;
                drawstat::add(drawstat::REFRESHES, 1);
            }
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::UNORDERED_DECLARED, u64::from(declared));
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() {
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    if found == drawstat::OTHER && view.is_buffer() {
        found = drawstat::BUFFER_NONE;
    }
    // A texture view's host side, asked by the uses below that read it
    // (`crate::descriptor::host::TextureSide`) unless it was kept.
    let mut asked = None;
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            #[cfg(feature = "diagnostics")]
            if found == drawstat::OTHER {
                found = drawstat::TEXTURE;
            }
            let this = *resource as This;
            // Its host side: whether it is a view the title placed in
            // another format that is a view of the texture the host writes
            // there (`crate::formatviews`), its host copy, and an alias.
            let side = match kept {
                Some(kept) => &kept.side,
                None => &*asked.insert(crate::descriptor::host::TextureSide::of(view, placed.is_some())),
            };
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::TEXTURE_RESOLVED, u64::from(side.copy.is_some()));
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let alias = side.alias.map(|source| source as This);
            let aliased = alias.is_some_and(|source| crate::texture::alias(list, this, source));
            // Diagnostics: a use of a texture the title fills.
            #[cfg(feature = "diagnostics")]
            if !aliased
                && let Some(copy) = &side.copy
                && copy.title_written()
            {
                crate::texture::used(this);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = aliased;
            if let Some(copy) = &side.copy {
                // Read through a view in another format by a command that
                // also writes it (`CS_ScreenProbes_PrefilterRadianceMips`):
                // the command's use of it is the write, as the console
                // reads the memory as it is.
                let written_here = side.cast && CAST_USE.with_borrow_mut(|c| c.read(*resource));
                if !written_here {
                    const SHADER_READ: u32 = 0x40 | 0x80;
                    list.uses(this, copy, SHADER_READ);
                }
                // Read again in the list, the note stands until a texture
                // of the list is written: but a view placed by the title,
                // an alias's copy, and a depth texture (a draw between may
                // write it) are asked at every use.
                const DEPTH_STENCIL: u32 = 0x2;
                if placed.is_none() && alias.is_none() && copy.flags() & DEPTH_STENCIL == 0 {
                    steady = Some(Steady::Texture);
                }
            }
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = &side.copy {
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                crate::skinstat::read(*resource as usize, &d);
                if d.Flags.0 & 7 == 0 {
                    tracing::trace!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "texture read: a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            if found == drawstat::OTHER {
                found = drawstat::TEXTURE_UNORDERED;
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Its host side: its host copy and a depth texture's twin.
            let side = match kept {
                Some(kept) => &kept.side,
                None => &*asked.insert(crate::descriptor::host::TextureSide::of(view, placed.is_some())),
            };
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = &side.copy {
                drawstat::add(drawstat::TEXTURE_RESOLVED, 1);
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                crate::skinstat::written(*resource as usize, &d);
            }
            if let Some(copy) = &side.copy {
                list.uses(*resource as This, copy, UNORDERED_ACCESS);
                match &side.twin {
                    // Unordered access to a depth texture is its colour
                    // twin's, which holds what the texture does from the
                    // title's barrier into that layout on
                    // (`HostList::twin_in`).
                    Some(twin) => list.holds_twin(twin),
                    None => CAST_USE.with_borrow_mut(|c| c.wrote(*resource)),
                }
            }
        }
        _ => {}
    }
    #[cfg(feature = "diagnostics")]
    drawstat::add(found, 1);
    steady
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        // A ray-tracing structure (dimension 11): its location.
        Some(View::Shader(0, Some(d))) if d[1] == 11 => {
            format!("structure at {:#x}", u64::from(d[4]) | u64::from(d[5]) << 32)
        }
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size)) if *size >= 16 => {
            describe_constant(*address, *size)
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

#[cfg(any(feature = "diagnostics", test))]
fn describe_constant(address: u64, size: u32) -> String {
    let label = format!("Constant({address:#x}, {size})");
    match crate::host::constant_preview(address as usize) {
        Some(values) => format!("{label} {values:?}"),
        None => label,
    }
}

#[cfg(test)]
mod constant_note_tests {
    use super::*;

    #[test]
    fn a_command_note_only_previews_constants_wholly_outside_taken_buffers() {
        let values = [1.0_f32, 2.0, 3.0, 4.0, 5.0];
        let address = values.as_ptr() as u64;
        let note = || describe_constant(address, 16);
        let label = format!("Constant({address:#x}, 16)");
        let preview = format!("{label} [1.0, 2.0, 3.0, 4.0]");
        // The adjacent four bytes belong to the GPU. The preview ends before them.
        assert!(crate::regions::take(address as usize + 16, 4));
        let adjacent = note();
        assert_eq!(crate::regions::untake(address as usize + 16), Some(address as usize + 20));
        assert_eq!(adjacent, preview);

        // Only the last float overlaps. Its CPU bytes are still readable.
        assert!(crate::regions::take(address as usize + 12, 4));
        let overlapping = note();
        assert_eq!(crate::regions::untake(address as usize + 12), Some(address as usize + 16));
        assert_eq!(overlapping, label);
        assert_eq!(note(), preview);
        assert_eq!(describe_constant(0, 16), "Constant(0x0, 16)");
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// What one draw or dispatch does with textures it may also read through
/// a view in another format ([`CAST_USE`]).
struct CastUse {
    written: Vec<usize>,
    /// Diagnostics: those read through such a view, and whether one is
    /// both (counted, `crate::formatviews::both_ways`).
    #[cfg(feature = "diagnostics")]
    read: Vec<usize>,
    #[cfg(feature = "diagnostics")]
    both: bool,
}

impl CastUse {
    fn clear(&mut self) {
        self.written.clear();
        #[cfg(feature = "diagnostics")]
        {
            self.read.clear();
            self.both = false;
        }
    }

    /// The command reads `texture` through a view in another format:
    /// whether it moved it to unordered access already.
    fn read(&mut self, texture: usize) -> bool {
        let written = self.written.contains(&texture);
        #[cfg(feature = "diagnostics")]
        {
            self.read.push(texture);
            self.both |= written;
        }
        written
    }

    /// The command moves `texture` to unordered access.
    fn wrote(&mut self, texture: usize) {
        self.written.push(texture);
        #[cfg(feature = "diagnostics")]
        if !self.read.is_empty() && self.read.contains(&texture) {
            self.both = true;
        }
    }
}

/// Sets a compute pipeline of the layer's under the bound root signature.
///
/// # Safety
/// An open list; the pipeline has the root signature bound there and outlives the list's run.
unsafe fn compute_pipeline(on_host: &mut OnHost, list: &HostList, pipeline: &ID3D12PipelineState) {
    on_host.pipeline(list, true, pipeline.as_raw() as usize, 0);
    // SAFETY: the caller's.
    unsafe { list.list.SetPipelineState(pipeline) };
}

/// Writes one dword alone into the constants at compute root parameter `param`.
///
/// # Safety
/// An open list with the root signature of `param` set, whose constants hold `dword`.
unsafe fn compute_dword(list: &HostList, param: u32, value: u32, dword: u32) {
    crate::statesets::count(list, crate::statesets::Kind::Constants, true, crate::statesets::Seen::New);
    // SAFETY: the caller's.
    unsafe { list.list.SetComputeRoot32BitConstant(param, value, dword) };
}

/// Fixed-function state, straight onto the host list.
fn viewports(on_host: &mut OnHost, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    on_host.viewports(list, viewports);
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

fn scissors(on_host: &mut OnHost, list: &HostList, rects: &[RECT]) {
    on_host.scissors(list, rects);
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

fn blend_factor(on_host: &mut OnHost, list: &HostList, factor: Option<&[f32; 4]>) {
    on_host.blend_factor(list, factor);
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

fn stencil_ref(on_host: &mut OnHost, list: &HostList, reference: u32) {
    on_host.stencil(list, reference);
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

fn depth_bounds(on_host: &mut OnHost, list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds()) {
        on_host.bounds(list, min, max);
        // SAFETY: an open list7 (inherits ID3D12GraphicsCommandList1) on a device that supports depth bounds.
        unsafe { list.list7.OMSetDepthBounds(min, max) };
    }
}

fn emit_topology(on_host: &mut OnHost, list: &HostList, topology: u32) {
    let host = match topology {
        RECTANGLES => 4,
        TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
            once!(topology, "topology: a console topology is drawn as a triangle list");
            4
        }
        t => t,
    };
    on_host.topology(list, host as i32);
    // SAFETY: an open list.
    unsafe {
        list.list
            .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
    };
}

fn f32_array_eq<const N: usize>(a: &[f32; N], b: &[f32; N]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn viewports_eq(a: &[D3D12_VIEWPORT], b: &[D3D12_VIEWPORT]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.TopLeftX.to_bits() == y.TopLeftX.to_bits()
                && x.TopLeftY.to_bits() == y.TopLeftY.to_bits()
                && x.Width.to_bits() == y.Width.to_bits()
                && x.Height.to_bits() == y.Height.to_bits()
                && x.MinDepth.to_bits() == y.MinDepth.to_bits()
                && x.MaxDepth.to_bits() == y.MaxDepth.to_bits()
        })
}

fn rects_eq(a: &[RECT], b: &[RECT]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.left == y.left && x.top == y.top && x.right == y.right && x.bottom == y.bottom)
}

#[cfg(test)]
mod fixed_state_tests {
    use super::*;

    #[test]
    fn f32_array_eq_is_bitwise_exact() {
        assert!(f32_array_eq(&[0.0, 1.0, -0.0, 2.5], &[0.0, 1.0, -0.0, 2.5]));
        assert!(!f32_array_eq(&[0.0, 1.0], &[-0.0, 1.0]));
        assert!(f32_array_eq(&[f32::NAN], &[f32::NAN]));
    }

    #[test]
    fn viewports_eq_checks_length_and_all_fields() {
        let vp = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 3840.0,
            Height: 2160.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        assert!(viewports_eq(&[vp], &[vp]));
        assert!(!viewports_eq(&[vp], &[vp, vp]));
        let mut neg_zero = vp;
        neg_zero.TopLeftX = -0.0;
        assert!(!viewports_eq(&[vp], &[neg_zero]));
        let mut diff_depth = vp;
        diff_depth.MaxDepth = 0.5;
        assert!(!viewports_eq(&[vp], &[diff_depth]));
    }

    #[test]
    fn empty_viewport_and_scissor_updates_are_never_suppressed() {
        let mut state = State::default();
        let vp = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 1920.0,
            Height: 1080.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let rect = RECT { left: 0, top: 0, right: 1920, bottom: 1080 };

        // Empty cache + empty update must always emit (not suppressed).
        assert!(state.cache_viewports(&[]));
        assert!(state.cache_viewports(&[]));
        assert!(state.cache_scissors(&[]));
        assert!(state.cache_scissors(&[]));

        // Non-empty update emits once, then deduplicates.
        assert!(state.cache_viewports(&[vp]));
        assert!(!state.cache_viewports(&[vp]));
        assert!(state.cache_scissors(&[rect]));
        assert!(!state.cache_scissors(&[rect]));

        // Bitwise difference (-0.0 vs +0.0) must emit.
        let mut neg_vp = vp;
        neg_vp.TopLeftX = -0.0;
        assert!(state.cache_viewports(&[neg_vp]));
        assert!(!state.cache_viewports(&[neg_vp]));

        // Explicit empty update after non-empty must emit, clear cache, and let next non-empty emit.
        assert!(state.cache_viewports(&[]));
        assert!(state.cache_viewports(&[]));
        assert!(state.cache_viewports(&[vp]));

        assert!(state.cache_scissors(&[]));
        assert!(state.cache_scissors(&[]));
        assert!(state.cache_scissors(&[rect]));
    }

    #[test]
    fn pipeline_switch_and_clear_preserve_and_reset_cached_fixed_state() {
        let mut state = State::default();
        let vp = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 2560.0,
            Height: 1440.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let rect = RECT { left: 0, top: 0, right: 2560, bottom: 1440 };
        let blend = [1.0, 0.5, 0.25, 1.0];

        assert!(state.cache_topology(4));
        assert!(state.cache_viewports(&[vp]));
        assert!(state.cache_scissors(&[rect]));
        assert!(state.cache_blend_factor(Some(&blend)));
        assert!(state.cache_stencil_ref(0x7F));
        assert!(state.cache_depth_bounds(0.1, 0.9));

        // Pipeline switch keeps fixed-function cache intact for subsequent deduplication.
        state.set_pipeline(0xDEAD_BEEF as crate::object::This);
        assert!(!state.cache_topology(4));
        assert!(!state.cache_viewports(&[vp]));
        assert!(!state.cache_scissors(&[rect]));
        assert!(!state.cache_blend_factor(Some(&blend)));
        assert!(!state.cache_stencil_ref(0x7F));
        assert!(!state.cache_depth_bounds(0.1, 0.9));

        // State::clear() (on list reset) invalidates every fixed-function cache entry.
        state.clear();
        assert!(state.cache_topology(4));
        assert!(state.cache_viewports(&[vp]));
        assert!(state.cache_scissors(&[rect]));
        assert!(state.cache_blend_factor(Some(&blend)));
        assert!(state.cache_stencil_ref(0x7F));
        assert!(state.cache_depth_bounds(0.1, 0.9));
    }

    /// A switch of this thread for the length of a test.
    struct Switched(&'static str);
    impl Switched {
        fn new(name: &'static str, value: &str) -> Self {
            larp_core::switch::set_override(name, Some(value));
            Self(name)
        }
    }
    impl Drop for Switched {
        fn drop(&mut self) {
            larp_core::switch::set_override(self.0, None);
        }
    }

    /// The fixed-function state goes back onto a list that another left in its own state, with
    /// the switch on as off: what stood before is not taken for what the list has.
    #[test]
    fn state_is_set_again_after_anothers_work_with_repeats_left_out() {
        use crate::host::pix_test_support::mock_host_list;
        for on in ["0", "1"] {
            let _switch = Switched::new("LARP_STATE_DEDUP", on);
            let (list, log) = mock_host_list();
            let mut state = State::default();
            state.set_topology(&list, 4);
            state.set_again(&list);
            state.set_again(&list);
            let sets = log.sets.lock().unwrap().clone();
            assert_eq!(sets, ["topology", "targets", "topology", "targets", "topology"], "LARP_STATE_DEDUP={on}");
            log.assert_no_failures();
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_fixed_state_cache_and_qi() {
        use std::hint::black_box;
        use std::time::Instant;

        const CALLS: usize = 12_000;
        let mut state = State::default();
        let vp_a = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 2560.0,
            Height: 1440.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let vp_b = D3D12_VIEWPORT { Width: 1280.0, Height: 720.0, ..vp_a };
        let rect_a = RECT { left: 0, top: 0, right: 2560, bottom: 1440 };
        let rect_b = RECT { left: 0, top: 0, right: 1280, bottom: 720 };

        let t0 = Instant::now();
        let mut emitted = 0usize;
        for i in 0..CALLS {
            // ~22% unique changes (every ~9th call), ~78% duplicates matching observed frame traffic.
            let changed = i % 9 == 0;
            let vp = if changed && (i / 9) % 2 == 1 { vp_b } else { vp_a };
            let rect = if changed && (i / 9) % 2 == 1 { rect_b } else { rect_a };
            emitted += usize::from(state.cache_topology(if changed && (i / 9) % 2 == 1 { 3 } else { 4 }));
            emitted += usize::from(state.cache_viewports(black_box(&[vp])));
            emitted += usize::from(state.cache_scissors(black_box(&[rect])));
            emitted += usize::from(state.cache_stencil_ref(if changed && (i / 9) % 2 == 1 { 1 } else { 0 }));
            emitted += usize::from(state.cache_depth_bounds(0.0, if changed && (i / 9) % 2 == 1 { 0.5 } else { 1.0 }));
        }
        let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        println!(
            "fixed_state_cache ({} setter checks across 5 states = {} total): {us:.1} us ({:.2} ns/check), emitted={emitted}",
            CALLS,
            CALLS * 5,
            (us * 1000.0) / (CALLS * 5) as f64
        );
    }
}

#[cfg(test)]
mod rect_elements_tests {
    /// Held or made, the same elements in the same order. Must fail: a planted `Held` that
    /// kept one element fewer differs.
    #[test]
    fn rect_elements_held_are_the_made_ones() {
        let list: Vec<(u32, u32)> = (0..7).map(|i| (i * 4, 40 + i)).collect();
        let made = super::RectElements::Made(list.clone());
        let mut held = [(0, 0); 32];
        held[..7].copy_from_slice(&list);
        let held = super::RectElements::Held(7, held);
        assert_eq!(&*made, &*held);
        let planted = super::RectElements::Held(6, [(0, 0); 32]);
        assert_ne!(&*made, &*planted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// cargo test --locked -p larp-gpu --lib deferred_rect_release_cost -- --ignored --nocapture
    /// The other range stays disjoint so every submission copies a live source.
    /// Include the release lookup and any lock wait, excluding sample collection.
    #[test]
    #[ignore = "CPU benchmark with a concurrent piece release"]
    fn deferred_rect_release_cost() {
        use crate::host::pix_test_support::{mock_host_list, submit_deferred};
        use crate::pieces::test_support::{ADDRESS, PieceRange};
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Instant;

        for (len, runs) in [(48, 30_000), (4096 * 48, 200)] {
            let src = vec![0x37; len];
            let mut dst = vec![0u8; len * 2];
            let range = PieceRange::new();
            range.place(&src);
            let (list, _log) = mock_host_list();
            // SAFETY: both buffers outlive the list and the destination has six vertices per rect.
            assert!(unsafe { defer_rect_read(&list, ADDRESS, len as u64, dst.as_mut_ptr() as usize, 16, RectElements::Made(vec![])) });
            for _ in 0..100 {
                submit_deferred(&list);
            }
            let start = Barrier::new(2);
            let done = AtomicBool::new(false);
            let (per_read, mut waits) = std::thread::scope(|scope| {
                let waiter = scope.spawn(|| {
                    let mut waits = Vec::new();
                    start.wait();
                    while !done.load(Ordering::Relaxed) {
                        let at = Instant::now();
                        crate::pieces::released(0, 1);
                        waits.push(at.elapsed().as_nanos() as u64);
                    }
                    waits
                });
                start.wait();
                let at = Instant::now();
                for _ in 0..runs {
                    submit_deferred(&list);
                }
                let ns = at.elapsed().as_nanos() / runs;
                done.store(true, Ordering::Relaxed);
                (ns, waiter.join().unwrap())
            });
            assert!(dst.iter().all(|&b| b == 0x37));
            assert!(!waits.is_empty());
            waits.sort_unstable();
            let n = waits.len();
            eprintln!("bytes={len} read_ns={per_read} releases={n} p99_ns={} p999_ns={} max_ns={}",
                waits[n * 99 / 100], waits[n * 999 / 1000], waits[n - 1]);
        }
    }

    #[test]
    fn deferred_rect_read_checks_the_recorded_owner_on_each_submission() {
        use crate::host::pix_test_support::{mock_host_list, submit_deferred};
        use crate::pieces::test_support::{ADDRESS, PieceRange};

        let mut src = [0x11u8; 64];
        let mut dst = [0xAAu8; 96];
        let range = PieceRange::new();
        range.place(&src);
        let (list, _log) = mock_host_list();
        // SAFETY: the destination outlives the list and holds six 16-byte vertices.
        assert!(unsafe { defer_rect_read(&list, ADDRESS + 16, 48, dst.as_mut_ptr() as usize, 16, RectElements::Made(vec![])) });
        src[16..].fill(0x33);
        submit_deferred(&list);
        assert_eq!(dst, [0x33; 96], "live vertices are read at submission");

        crate::pieces::released(src.as_ptr() as usize, src.len());
        submit_deferred(&list);
        assert_eq!(dst, [0; 96], "released but readable bytes must be ignored");

        src.fill(0x55);
        range.place(&src);
        dst.fill(0xAA);
        submit_deferred(&list);
        assert_eq!(dst, [0; 96], "both addresses now belong to another piece");
        #[cfg(feature = "diagnostics")]
        assert_eq!(range.gone(), 2);
    }

    /// Valid draws keep the exact products the unchecked code computed:
    /// `rects * 3 * stride` (vertices) and `rects * 6 * stride` (scratch).
    #[test]
    fn rects_scratch_len_keeps_valid_products() {
        for &(rects, stride) in &[
            (0u64, 16u64),
            (1, 16),
            (1, u64::MAX / 6),
            (1_431_655_765, 16),
            (u64::from(u32::MAX) / 3, 2),
            (1_000_000, 1024),
        ] {
            let vertex = rects.checked_mul(3).unwrap().checked_mul(stride).unwrap();
            let scratch = rects.checked_mul(6).unwrap().checked_mul(stride).unwrap();
            assert_eq!(rects_scratch_len(rects, 3, stride), Some(vertex));
            assert_eq!(rects_scratch_len(rects, 6, stride), Some(scratch));
        }
    }

    /// The evidence's inputs: `rects = u32::MAX / 3`, `stride = u32::MAX`.
    /// Pre-fix, `rects * 6 * stride` wrapped to a wrong small u64; the
    /// helper must refuse instead.
    #[test]
    fn rects_scratch_len_refuses_overflow() {
        let rects = u64::from(u32::MAX) / 3;
        let stride = u64::from(u32::MAX);
        assert_eq!(
            rects.checked_mul(6).and_then(|v| v.checked_mul(stride)),
            None,
            "the pre-fix unchecked product must overflow"
        );
        // The pre-fix unchecked `rects * 6 * stride` wraps to this wrong
        // small value: a tiny scratch buffer for a huge draw.
        assert_eq!(rects.wrapping_mul(6).wrapping_mul(stride), 18446744056529682434);
        assert_eq!(rects_scratch_len(rects, 6, stride), None);
        // The vertex product `rects * 3 * stride` does not overflow here
        // (it wraps only past u64::MAX at the scratch factor 6); the
        // helper keeps it exact.
        assert_eq!(
            rects_scratch_len(rects, 3, stride),
            Some(rects.wrapping_mul(3).wrapping_mul(stride))
        );
    }

    /// A scratch product that fits u64 but not u32 (the reviewer's case:
    /// `rects = 699_050`, `stride = 2_048`) must be refused by the u32 cap
    /// before `list.scratch`: `SizeInBytes` is u32, so an unchecked
    /// `scratch_len as u32` would truncate the view.
    #[test]
    fn rects_scratch_len_refuses_u32_narrowing() {
        let rects = 699_050u64;
        let stride = 2_048u64;
        let vertex = rects_scratch_len(rects, 3, stride).unwrap();
        let scratch = rects_scratch_len(rects, 6, stride).unwrap();
        // The vertex span fits u32 (the source limit), so only the scratch
        // cap catches this shape.
        assert!(vertex <= u64::from(u32::MAX));
        assert_eq!(vertex, 4_294_963_200);
        // The scratch product fits u64 but not u32: the pre-cap code would
        // truncate `scratch as u32` in `SizeInBytes`.
        assert!(scratch > u64::from(u32::MAX));
        assert_eq!(scratch, 8_589_926_400);
        assert_ne!(u64::from(scratch as u32), scratch, "the truncation is lossy");
        // The guard's condition refuses this draw.
        assert!(scratch > u64::from(u32::MAX));
    }

    /// The range guard's `first + count` is added in u32: a near-max `first`
    /// plus a small `count` wraps to a small range, so the guard passes and
    /// the GPU is handed a tiny vertex span for a draw whose vertices are at
    /// the end of the buffer. The helper must add in u64 and refuse.
    #[test]
    fn rectangles_vertices_fit_refuses_wrapping_range() {
        // Pre-fix, `first + count` wraps to 0x10, `0x10 * 4 = 64 <= 4096`,
        // so the u32 sum passed the guard.
        let (first, count, stride, size) = (0xFFFF_FFF0u32, 0x20u32, 4u64, 4096u64);
        assert_eq!(
            u64::from(first.wrapping_add(count)) * stride,
            64,
            "the pre-fix wrapped product must fit the buffer"
        );
        assert!(
            !vertices_fit(first, count, stride, size),
            "a range that wraps in u32 must be refused, not drawn"
        );
        // A well-formed draw keeps passing: no behavior change in range.
        assert!(vertices_fit(100, 300, 16, 6400));
    }

    #[test]
    fn forgetting_a_heap_drops_only_that_heaps_picks() {
        let (gone, kept) = (usize::MAX - 1, usize::MAX - 2);
        {
            let mut guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
            let picks = guard.get_or_insert_with(Default::default);
            picks.insert(gone, Picks::default());
            picks.insert(kept, Picks::default());
        }

        forget_heap_at(gone);

        let guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        let picks = guard.as_ref().expect("the cache is made");
        assert!(!picks.contains_key(&gone), "the destroyed heap's picks must go");
        assert!(picks.contains_key(&kept), "another heap's picks must stay");
        drop(guard);
        forget_heap_at(kept);
    }

    #[test]
    fn recycled_clean_skips_redundant_clear_only_when_untouched() {
        use super::State;

        let mut state = Box::<State>::default();
        state.set_pipeline(0x1234 as crate::object::This);
        state.upload_block(0x1000, 64);
        state.clear_for_recycle();
        assert!(state.recycled_clean);
        assert!(state.upload_blocks.is_empty());

        // Inject a test-only probe into `upload_blocks` without calling `mark_used`
        // to prove an untouched `reset()` genuinely skips the duplicate `clear()`.
        state.upload_block(0x2000, 128);
        state.reset(0x5678 as crate::object::This);
        assert!(!state.recycled_clean);
        assert_eq!(state.pipeline, 0x5678);
        assert_eq!(state.upload_blocks.len(), 1);

        // `mark_used()` must force a full `clear()` on the following `reset()`.
        state.clear_for_recycle();
        state.upload_block(0x3000, 64);
        state.mark_used();
        assert!(!state.recycled_clean);
        state.reset(std::ptr::null());
        assert!(!state.recycled_clean);
        assert!(state.upload_blocks.is_empty());

        // `tables_done()` must also clear `recycled_clean` so `tables_gone` is reset.
        state.clear_for_recycle();
        state.tables_done();
        assert!(!state.recycled_clean);
        assert!(state.tables_gone);
        state.reset(std::ptr::null());
        assert!(!state.tables_gone);
    }

    #[test]
    #[ignore = "microbenchmark: compares State::clear + reset vs clear_for_recycle + reset in release"]
    fn bench_recycled_clean_reset() {
        use std::hint::black_box;
        use std::time::Instant;
        use super::{Built, State};

        const ITERS: usize = 50_000;
        let pipe = 0x1234_usize as crate::object::This;

        let make_warm_state = || {
            let mut s = Box::<State>::default();
            for slot in 0..8u32 {
                s.set_table(true, slot, 0x1000 + u64::from(slot) * 0x100);
                s.set_constants(true, slot, &[slot, slot + 1, slot + 2, slot + 3], 0);
            }
            for _ in 0..4 {
                s.built_pool.push(Box::new(Built::default()));
            }
            s.clear();
            s
        };

        let mut s_base = make_warm_state();
        let t0 = Instant::now();
        for _ in 0..ITERS {
            s_base.clear();
            s_base.reset(pipe);
        }
        let base_dt = t0.elapsed();
        black_box(&s_base);

        let mut s_opt = make_warm_state();
        let t1 = Instant::now();
        for _ in 0..ITERS {
            s_opt.clear_for_recycle();
            s_opt.reset(pipe);
        }
        let opt_dt = t1.elapsed();
        black_box(&s_opt);

        eprintln!(
            "recycled_clean benchmark ({ITERS} cycles): baseline (2x clear)={:.2} us ({:.1} ns/cycle) | recycled_clean (1x clear)={:.2} us ({:.1} ns/cycle)",
            base_dt.as_secs_f64() * 1e6,
            base_dt.as_secs_f64() * 1e9 / ITERS as f64,
            opt_dt.as_secs_f64() * 1e6,
            opt_dt.as_secs_f64() * 1e9 / ITERS as f64,
        );
    }
}

fn map_hud_scissors_into(
    output: &mut Vec<RECT>,
    source: &[RECT],
    viewport: D3D12_VIEWPORT,
) {
    output.clear();
    output.extend(source.iter().map(|r| RECT {
        left: (viewport.TopLeftX + r.left as f32 * viewport.Width / 3840.0).floor() as i32,
        right: (viewport.TopLeftX + r.right as f32 * viewport.Width / 3840.0).ceil() as i32,
        top: (viewport.TopLeftY + r.top as f32 * viewport.Height / 2160.0).floor() as i32,
        bottom: (viewport.TopLeftY + r.bottom as f32 * viewport.Height / 2160.0).ceil() as i32,
    }));
}

#[cfg(test)]
mod hud_scissors_reuse_tests {
    use super::{map_hud_scissors_into, RECT};
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    #[test]
    fn reuses_capacity_and_clears_previous_scissors() {
        let source = [RECT { left: 10, top: 20, right: 30, bottom: 40 }];
        let viewport = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 1920.0,
            Height: 1080.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let mut output = Vec::new();

        map_hud_scissors_into(&mut output, &source, viewport);
        let capacity = output.capacity();
        assert_eq!(output.len(), 1);
        assert_eq!(
            (output[0].left, output[0].top, output[0].right, output[0].bottom),
            (5, 10, 15, 20)
        );

        map_hud_scissors_into(&mut output, &source, viewport);
        assert_eq!(output.capacity(), capacity);
        map_hud_scissors_into(&mut output, &[], viewport);
        assert!(output.is_empty());
        assert_eq!(output.capacity(), capacity);
    }
}

#[cfg(test)]
thread_local! {
    /// Test only: what the bound program is taken to store into, in place of the views.
    static TEST_OUTPUTS: std::cell::Cell<Option<fn() -> crate::amortize::Seen>> = const { std::cell::Cell::new(None) };
}

/// `LARP_AMORTIZE` at the call site, with a real host list (a D3D12 device):
/// dispatches of a program the title's pipeline object names, recorded
/// through `State::dispatch`. Run twice, as the process reads the switch once:
///   `LARP_AMORTIZE` unset: every dispatch is recorded, the listing is as before the module (all 40);
///   `LARP_AMORTIZE=2:<the hash this test prints>`: the half of its dispatches the schedule
///   skips are not recorded (21 of 40, the first being the warm-up), and the same dispatches
///   in the listing are the ones the first run lists.
/// `cargo test -p larp-gpu --features diagnostics -- --ignored amortize_site`
/// writes the listing to the file `LARP_TEST_LISTING_OUT` names, to compare.
#[cfg(test)]
mod amortize_site_tests {
    use super::*;

    const BYTES: &[u8] = b"larp-120-2 amortize site test program";
    const DISPATCHES: u64 = 40;

    #[test]
    #[ignore = "requires a D3D12 device; see the doc of the module"]
    fn amortize_site_dispatches_are_recorded_as_before_when_off_and_halved_when_listed() {
        let host = crate::host::host().expect("a D3D12 device");
        let list = host.new_list().expect("a host list");
        let (pipeline, hash) = crate::pipeline::test_compute_pipeline(BYTES);
        eprintln!("amortize site test: the program's hash is {hash} (LARP_AMORTIZE=2:{hash})");
        TEST_OUTPUTS.with(|o| o.set(Some(|| crate::amortize::Seen { outs: vec![crate::amortize::Out::Texture(0x1000)], complete: true })));
        #[cfg(feature = "diagnostics")]
        {
            *crate::capture::TEST_OPS.lock().unwrap() = Some(Vec::new());
        }
        let mut state = State::default();
        state.pipeline = pipeline as usize;
        let before = DROPPED.load(Ordering::Relaxed);
        for frame in 1..=DISPATCHES {
            crate::frame::set_for_test(frame);
            state.dispatch(&list, 1, 1, 1, false);
        }
        // (a dispatch that is recorded reaches the host-pipeline check and is dropped there: the pipeline is never made;
        // the list's own count reaches the total at its close, done here by hand)
        list.draw_counts.flush();
        let recorded = DROPPED.load(Ordering::Relaxed) - before;
        #[cfg(feature = "diagnostics")]
        {
            let lines = crate::capture::TEST_OPS.lock().unwrap().take().unwrap();
            eprintln!("amortize site test: {} listing lines", lines.len());
            if let Some(path) = std::env::var_os("LARP_TEST_LISTING_OUT") {
                std::fs::write(path, lines.join("
")).unwrap();
            }
        }
        let listed = std::env::var("LARP_AMORTIZE").is_ok_and(|v| v.contains(&hash));
        if listed {
            assert!(crate::amortize::on());
            // frame 1: the warm-up runs; frames 2..=40: even ones run (20), odd ones are skipped (19)
            assert_eq!(recorded, 21, "the dispatches recorded with the program listed at rate 2");
        } else {
            assert!(!crate::amortize::on(), "LARP_AMORTIZE is set to something else");
            assert_eq!(recorded, DISPATCHES, "with the switch off every dispatch is recorded, as before");
        }
    }
}
// dl{
/// `LARP_DEFER_LISTS` (upstream #3863): [`State::set_table`] with the fill noted taken
/// already (`crate::tablefill::noted`, on the thread that filled it: a list written down is
/// translated on another, `crate::list::thin`).
#[cfg(feature = "defer-lists")]
impl State {
    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        self.set_table_noted(compute, slot, handle, crate::tablefill::noted(handle));
    }

    pub(crate) fn set_table_noted(&mut self, compute: bool, slot: u32, handle: u64, noted: Option<u64>) {
        let slots = &mut self.table_slots[usize::from(compute)];
        let s = slot as usize;
        if slots.len() <= s {
            slots.resize_with(s + 1, SlotTable::default);
        }
        let at = &mut slots[s];
        at.used = true;
        if let Some(layout) = noted {
            // (Whether the list of the fill before stands: a build from it.)
            at.built.prior = at.built.made;
            (at.table, at.described, at.built.made) = (handle, Described::Transient(layout), false);
        } else if at.table != handle || at.described == Described::None {
            (at.table, at.described, at.built.made) = (handle, crate::tablefill::unfilled(handle), false);
        }
        set(self.roots(compute), slot, Root::Table(handle));
    }
}
// }dl

#[cfg(test)]
mod picks_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{HeapPass, Mutex, Picked, Picks, heap_gate_count, heap_gate_report};

    fn snap_sorted(picks: &mut Picks<u32>) -> Vec<(u32, u64, u64)> {
        let mut out: Vec<(u32, u64, u64)> =
            picks.published_spans().iter().map(|(s, from, to)| (**s, *from, *to)).collect();
        out.sort_unstable();
        out
    }

    fn expected_from_slots(picks: &Picks<u32>) -> Vec<(u32, u64, u64)> {
        let mut by_id: std::collections::BTreeMap<u32, (u64, u64)> = Default::default();
        for picked in picks.slots.values() {
            if let Some((shadow, from, to)) = &picked.copy {
                by_id
                    .entry(**shadow)
                    .and_modify(|(min_f, max_t)| {
                        *min_f = (*min_f).min(*from);
                        *max_t = (*max_t).max(*to);
                    })
                    .or_insert((*from, *to));
            }
        }
        by_id.into_iter().map(|(id, (f, t))| (id, f, t)).collect()
    }

    #[test]
    fn picks_cached_spans_skip_rebuild_on_unchanged_and_interior_updates() {
        let mut picks = Picks::<u32>::default();
        let a = Arc::new(1u32);
        let b = Arc::new(2u32);

        picks.update(0, Some(Picked { copy: Some((a.clone(), 100, 500)), watch: (100, 500), entry: Some(10) }));
        picks.update(1, Some(Picked { copy: Some((a.clone(), 200, 400)), watch: (200, 400), entry: Some(11) }));
        picks.update(2, Some(Picked { copy: Some((b.clone(), 0, 64)), watch: (0, 64), entry: None }));

        let first = picks.published_spans();
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
        assert_eq!(snap_sorted(&mut picks), vec![(1, 100, 500), (2, 0, 64)]);

        // Identical update is a complete no-op and keeps the exact same Arc.
        picks.update(0, Some(Picked { copy: Some((a.clone(), 100, 500)), watch: (100, 500), entry: Some(10) }));
        picks.update(99, None);
        let second = picks.published_spans();
        assert!(Arc::ptr_eq(&first, &second));

        // Interior range change inside [100, 500) does not invalidate the cached snapshot.
        picks.update(1, Some(Picked { copy: Some((a.clone(), 250, 350)), watch: (250, 350), entry: Some(11) }));
        let third = picks.published_spans();
        assert!(Arc::ptr_eq(&first, &third));
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));

        // Expanding the outer bound invalidates and updates the snapshot.
        picks.update(1, Some(Picked { copy: Some((a.clone(), 50, 600)), watch: (50, 600), entry: Some(11) }));
        let fourth = picks.published_spans();
        assert!(!Arc::ptr_eq(&first, &fourth));
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
        assert_eq!(snap_sorted(&mut picks), vec![(1, 50, 600), (2, 0, 64)]);

        // Removing the outer-bound slot shrinks the span back to slot 0's [100, 500).
        picks.update(1, None);
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
        assert_eq!(snap_sorted(&mut picks), vec![(1, 100, 500), (2, 0, 64)]);

        // Removing the last slot of copy `b` removes `b` from the snapshot.
        picks.update(2, None);
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
        assert_eq!(snap_sorted(&mut picks), vec![(1, 100, 500)]);
        assert_eq!(picks.views, 1);

        // Removing the last remaining slot yields an empty snapshot.
        picks.update(0, None);
        assert_eq!(snap_sorted(&mut picks), Vec::<(u32, u64, u64)>::new());
        assert_eq!(picks.views, 0);
        assert!(picks.by_entry.is_empty());
        assert!(picks.by_watch.is_empty());
    }

    #[test]
    fn picks_cached_spans_match_recomputation_across_churn() {
        let mut picks = Picks::<u32>::default();
        let copies: Vec<Arc<u32>> = (0..8u32).map(Arc::new).collect();
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state >> 32
        };

        for _ in 0..2_000 {
            let slot = (next() % 64) as u32;
            let op = next() % 5;
            let now = if op == 0 {
                None
            } else if op == 1 {
                Some(Picked { copy: None, watch: (0x1000, 0x2000), entry: Some(slot % 16) })
            } else {
                let c = &copies[(next() % copies.len() as u64) as usize];
                let from = (next() % 16) * 64;
                let len = ((next() % 16) + 1) * 64;
                Some(Picked {
                    copy: Some((c.clone(), from, from + len)),
                    watch: (from, from + len),
                    entry: (next() % 2 == 0).then_some(slot % 16),
                })
            };
            picks.update(slot, now);
            assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
        }
    }

    #[test]
    fn invalidating_spans_releases_the_cache_reference_but_preserves_active_readers() {
        let mut picks = Picks::<u32>::default();
        let copy = Arc::new(1);
        let weak = Arc::downgrade(&copy);
        picks.update(0, Some(Picked { copy: Some((copy, 10, 20)), watch: (10, 20), entry: None }));

        let reader = picks.published_spans();
        picks.update(0, None);
        assert_eq!(*reader[0].0, 1);
        drop(reader);
        assert_eq!(weak.strong_count(), 0, "the invalidated cache still owns the removed copy");
    }

    #[test]
    fn heap_pass_eight_thread_burst_admits_exactly_one_without_blocking_siblings() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicUsize;

        const THREADS: usize = 8;
        let claimed = Arc::new(AtomicU64::new(0));
        let completed = Arc::new(AtomicU64::new(0));
        let lock = Arc::new(Mutex::new(()));
        let start = Arc::new(Barrier::new(THREADS));
        let winners = Arc::new(AtomicUsize::new(0));
        let skipped = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let claimed = Arc::clone(&claimed);
            let completed = Arc::clone(&completed);
            let lock = Arc::clone(&lock);
            let start = Arc::clone(&start);
            let winners = Arc::clone(&winners);
            let skipped = Arc::clone(&skipped);
            handles.push(std::thread::spawn(move || {
                start.wait();
                if let Some(pass) = HeapPass::begin(&claimed, &completed, &lock, 42) {
                    winners.fetch_add(1, Ordering::Relaxed);
                    // Hold `WHOLE_PASS` until every same-frame sibling has already
                    // returned `None`; if any sibling blocked on `lock`, this
                    // loop would never terminate.
                    while skipped.load(Ordering::Acquire) < THREADS - 1 {
                        std::thread::yield_now();
                    }
                    assert_eq!(claimed.load(Ordering::Acquire), 43);
                    assert_eq!(completed.load(Ordering::Acquire), 0);
                    pass.finish();
                } else {
                    skipped.fetch_add(1, Ordering::Release);
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(winners.load(Ordering::Relaxed), 1);
        assert_eq!(skipped.load(Ordering::Relaxed), THREADS - 1);
        assert_eq!(claimed.load(Ordering::Acquire), 43);
        assert_eq!(completed.load(Ordering::Acquire), 43);
    }

    #[test]
    fn heap_pass_serializes_overlapping_different_frames_and_skips_stale() {
        use std::sync::atomic::AtomicBool;

        let claimed = Arc::new(AtomicU64::new(0));
        let completed = Arc::new(AtomicU64::new(0));
        let lock = Arc::new(Mutex::new(()));

        let pass10 = HeapPass::begin(&claimed, &completed, &lock, 10).unwrap();
        assert_eq!(claimed.load(Ordering::Acquire), 11);
        assert_eq!(completed.load(Ordering::Acquire), 0);

        // Next frame's first recorder claims frame 11 and serializes behind
        // frame 10 on `WHOLE_PASS`.
        let t2_entered = Arc::new(AtomicBool::new(false));
        let t2 = {
            let claimed = Arc::clone(&claimed);
            let completed = Arc::clone(&completed);
            let lock = Arc::clone(&lock);
            let t2_entered = Arc::clone(&t2_entered);
            std::thread::spawn(move || {
                let pass11 = HeapPass::begin(&claimed, &completed, &lock, 11).unwrap();
                assert_eq!(completed.load(Ordering::Acquire), 11);
                t2_entered.store(true, Ordering::Release);
                pass11.finish();
            })
        };

        while claimed.load(Ordering::Acquire) < 12 {
            std::thread::yield_now();
        }
        // While frame 10 still holds `WHOLE_PASS` and frame 11's winner waits
        // on it, sibling recorders for both frames return immediately.
        assert!(HeapPass::begin(&claimed, &completed, &lock, 10).is_none());
        assert!(HeapPass::begin(&claimed, &completed, &lock, 11).is_none());
        assert!(!t2_entered.load(Ordering::Acquire));

        pass10.finish();
        t2.join().unwrap();
        assert!(t2_entered.load(Ordering::Acquire));
        assert_eq!(completed.load(Ordering::Acquire), 12);

        // If a delayed earlier frame reaches `lock` after a strictly newer
        // frame already completed, it is skipped without regressing `completed`.
        let stale_claimed = AtomicU64::new(10);
        let stale_completed = AtomicU64::new(12);
        let stale_lock = Mutex::new(());
        assert!(HeapPass::begin(&stale_claimed, &stale_completed, &stale_lock, 10).is_none());
        assert_eq!(stale_completed.load(Ordering::Acquire), 12);
    }

    /// RT-WAVE-1 conformance: a recorder of the same frame must not get past the gate (go on
    /// recording, then be submitted, reading buffer views by index) before the frame's heap pass
    /// has rewritten those views; else its programs read the slots as the pass left them last
    /// frame (a probe resolve's camera and exposure buffers are read so). `sibling_passes_early`
    /// says whether a sibling returned while the pass still ran: it must be false for the gate
    /// with `LARP_HEAP_PASS_CLAIM` off, and the claimed gate is the planted defect (true).
    fn sibling_passes_early(claim: bool) -> bool {
        use std::sync::atomic::AtomicBool;
        // The gate's shared state, 'static for the sibling thread (leaked: test only).
        let claimed: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
        let completed_s: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
        let lock_s: &'static Mutex<()> = Box::leak(Box::new(Mutex::new(())));
        let gate = move || {
            if claim { HeapPass::begin(claimed, completed_s, lock_s, 7) } else { HeapPass::begin_unclaimed(completed_s, lock_s, 7) }
        };
        let pass = gate().expect("the frame's first recorder runs the pass");
        let pass_done = Arc::new(AtomicBool::new(false));
        let early = Arc::new(AtomicBool::new(false));
        let sibling = {
            let pass_done = Arc::clone(&pass_done);
            let early = Arc::clone(&early);
            std::thread::spawn(move || {
                let got = gate();
                // Past the gate (None = the pass is someone else's): did the pass finish first?
                early.store(!pass_done.load(Ordering::Acquire), Ordering::Release);
                drop(got);
            })
        };
        // The pass takes its time (the views of 80,000 slots).
        std::thread::sleep(std::time::Duration::from_millis(50));
        pass_done.store(true, Ordering::Release);
        pass.finish();
        sibling.join().unwrap();
        early.load(Ordering::Acquire)
    }

    /// Positive control of the always-on gate observer (default features, no `diagnostics`):
    /// counts in the window produce the line, an empty window none, and the report window in
    /// `host.rs` calls it outside every `diagnostics` block.
    #[test]
    fn rt_wave_the_heap_gate_line_is_logged_without_the_diagnostics_feature() {
        heap_gate_count(true, false, std::time::Duration::ZERO);
        heap_gate_count(false, true, std::time::Duration::from_millis(2));
        heap_gate_count(false, false, std::time::Duration::ZERO);
        let line = heap_gate_report(1.0).expect("a window with gate traffic must print the line");
        assert!(line.starts_with("heap pass gate (RT-WAVE-1, LARP_HEAP_PASS_CLAIM="), "{line}");
        assert!(line.contains("window 1 passes, 1 after, 1 before"), "{line}");
        assert!(line.contains("waited at the gate 1.00 (2.000 ms a frame)"), "{line}");
        assert!(heap_gate_report(1.0).is_none(), "the window was emptied by the report");
        let host = include_str!("host.rs");
        let call = host.find("crate::draw::heap_gate_report(line_frames);").expect("host.rs calls the gate line");
        let sched = host.find("crate::sched::report(line_frames);").expect("the always-on report path");
        let gated = host[sched..].find("#[cfg(feature = \"diagnostics\")]").map(|d| sched + d).expect("the diagnostics block");
        assert!(call > sched && call < gated, "the gate line must sit in the always-on part of the report window");
    }

    #[test]
    fn rt_wave_same_frame_recorders_wait_for_the_heap_pass_with_the_claim_off() {
        assert!(!sibling_passes_early(false), "claim off: a same-frame recorder went on before the heap pass finished");
        // Planted defect: the claimed gate lets the sibling through while the pass still runs.
        assert!(sibling_passes_early(true), "the claimed gate was expected to let a sibling through early (the defect this switch setting avoids)");
    }

    /// PERF-PORT-1: the gate with `LARP_HEAP_PASS_CLAIM` off is the one before #5664 (its tests).
    #[test]
    fn unclaimed_heap_pass_publishes_only_after_refresh_and_rejects_old_frames() {
        let completed = AtomicU64::new(0);
        let lock = Mutex::new(());
        let pass = HeapPass::begin_unclaimed(&completed, &lock, 0).unwrap();
        // Another recorder can read this stamp while the first is still refreshing.
        assert_eq!(completed.load(Ordering::Acquire), 0);
        pass.finish();
        assert_eq!(completed.load(Ordering::Acquire), 1);
        assert!(HeapPass::begin_unclaimed(&completed, &lock, 0).is_none());
        let gate = AtomicU64::new(0);
        let run = |f: u64| HeapPass::begin_unclaimed(&gate, &lock, f).map(HeapPass::finish).is_some();
        let admitted: Vec<bool> = [0u64, 0, 11, 10, 11, 12].iter().map(|&f| run(f)).collect();
        assert_eq!(admitted, vec![true, false, true, false, false, true]);
        assert_eq!(gate.load(Ordering::Relaxed), 13);
    }

    fn run_heap_pass(claimed: &AtomicU64, completed: &AtomicU64, lock: &Mutex<()>, frame: u64) -> bool {
        let Some(pass) = HeapPass::begin(claimed, completed, lock, frame) else { return false };
        pass.finish();
        true
    }

    #[test]
    fn heap_pass_frame_gate_rejects_out_of_order_and_duplicate_frames() {
        let claimed = AtomicU64::new(0);
        let completed = AtomicU64::new(0);
        let lock = Mutex::new(());
        let frames = [0u64, 0, 11, 10, 11, 12];
        let admitted: Vec<bool> =
            frames.iter().map(|&f| run_heap_pass(&claimed, &completed, &lock, f)).collect();
        assert_eq!(admitted, vec![true, false, true, false, false, true]);
        assert_eq!(claimed.load(Ordering::Relaxed), 13);
        assert_eq!(completed.load(Ordering::Relaxed), 13);

        assert!(run_heap_pass(&claimed, &completed, &lock, u64::MAX - 2));
        assert_eq!(claimed.load(Ordering::Acquire), u64::MAX - 1);
        assert_eq!(completed.load(Ordering::Acquire), u64::MAX - 1);
        assert!(run_heap_pass(&claimed, &completed, &lock, u64::MAX - 1));
        assert_eq!(claimed.load(Ordering::Acquire), u64::MAX);
        assert_eq!(completed.load(Ordering::Acquire), u64::MAX);
        assert!(!run_heap_pass(&claimed, &completed, &lock, u64::MAX));
        assert!(!run_heap_pass(&claimed, &completed, &lock, 0));
    }

    #[test]
    fn heap_pass_fast_path_and_gate_agree_at_saturation() {
        let claimed = AtomicU64::new(0);
        let completed = AtomicU64::new(0);
        let lock = Mutex::new(());
        let fast_path = |frame: u64| claimed.load(Ordering::Acquire) >= frame.saturating_add(1);

        assert!(!fast_path(u64::MAX - 2));
        assert!(run_heap_pass(&claimed, &completed, &lock, u64::MAX - 2));
        assert!(fast_path(u64::MAX - 2));

        // Both recorders miss the fast path. By the time the earlier frame
        // tries to claim, the later frame has already claimed and finished.
        assert!(!fast_path(u64::MAX - 1));
        assert!(!fast_path(u64::MAX));
        assert!(run_heap_pass(&claimed, &completed, &lock, u64::MAX));
        assert!(!run_heap_pass(&claimed, &completed, &lock, u64::MAX - 1));

        assert!(fast_path(u64::MAX - 2));
        assert!(fast_path(u64::MAX - 1));
        assert!(fast_path(u64::MAX));
    }

    #[test]
    fn picked_same_and_unheard_check_slot_fields() {
        let a1 = Arc::new(1u32);
        let a2 = Arc::new(1u32);
        let base = Picked { copy: Some((a1.clone(), 100, 200)), watch: (0x1000, 0x2000), entry: Some(7) };
        let identical = Picked { copy: Some((a1.clone(), 100, 200)), watch: (0x1000, 0x2000), entry: Some(7) };
        let diff_entry = Picked { copy: Some((a1.clone(), 100, 200)), watch: (0x1000, 0x2000), entry: Some(8) };
        let diff_watch = Picked { copy: Some((a1.clone(), 100, 200)), watch: (0x1000, 0x3000), entry: Some(7) };
        let diff_arc = Picked { copy: Some((a2, 100, 200)), watch: (0x1000, 0x2000), entry: Some(7) };
        let diff_range = Picked { copy: Some((a1.clone(), 100, 256)), watch: (0x1000, 0x2000), entry: Some(7) };
        let no_copy = Picked { copy: None, watch: (0x1000, 0x2000), entry: Some(7) };

        assert!(base.same(&identical));
        assert!(!base.same(&diff_entry));
        assert!(!base.same(&diff_watch));
        assert!(!base.same(&diff_arc));
        assert!(!base.same(&diff_range));
        assert!(!base.same(&no_copy));

        let mut picks = Picks::<u32>::default();
        picks.update(3, Some(base));

        #[cfg(feature = "diagnostics")]
        {
            assert_eq!(Picks::unheard(picks.slots.get(&3), true, Some(&identical)), None);
            assert_eq!(Picks::unheard(picks.slots.get(&3), true, Some(&diff_arc)), Some(3));
            assert_eq!(Picks::unheard(picks.slots.get(&3), true, Some(&diff_range)), Some(4));
            assert_eq!(Picks::unheard(picks.slots.get(&3), true, Some(&no_copy)), Some(1));
            assert_eq!(Picks::unheard(picks.slots.get(&3), false, None), Some(0));
            assert_eq!(Picks::unheard(None, true, Some(&identical)), Some(2));
        }

        let snap = picks.published_spans();
        picks.update(3, Some(identical));
        assert!(Arc::ptr_eq(&snap, &picks.published_spans()));
        picks.update(3, Some(diff_entry));
        assert!(!picks.by_entry.contains(&(7, 3)));
        assert!(picks.by_entry.contains(&(8, 3)));
        let snap = picks.published_spans();
        picks.update(3, Some(diff_range));
        assert!(!Arc::ptr_eq(&snap, &picks.published_spans()));
    }

    #[ignore = "microbenchmark"]
    #[test]
    fn bench_published_spans_vs_rebuild() {
        const SLOTS: u32 = 80_000;
        const COPIES: usize = 6_400;
        const PASSES: usize = 100;
        const UNCHANGED_UPDATES: usize = 1_000;

        let copies: Vec<Arc<u32>> = (0..COPIES as u32).map(Arc::new).collect();
        let mut picks = Picks::<u32>::default();
        for slot in 0..SLOTS {
            let copy_idx = (slot as usize) % COPIES;
            let slot_in_copy = u64::from(slot / COPIES as u32);
            let from = slot_in_copy * 256;
            let to = from + 1024;
            let watch_base = (copy_idx as u64) * 0x1_0000;
            picks.update(
                slot,
                Some(Picked {
                    copy: Some((copies[copy_idx].clone(), from, to)),
                    watch: (watch_base, watch_base + 0x1_0000),
                    entry: Some(slot),
                }),
            );
        }
        let _ = picks.published_spans();

        let start_naive = std::time::Instant::now();
        for _ in 0..PASSES {
            let rebuilt: Vec<(Arc<u32>, u64, u64)> = picks
                .spans
                .values()
                .filter_map(|span| Some((span.shadow.clone(), *span.from.keys().next()?, *span.to.keys().next_back()?)))
                .collect();
            std::hint::black_box(&rebuilt);
        }
        let naive_spans_us = start_naive.elapsed().as_secs_f64() * 1e6 / PASSES as f64;

        let start_cached = std::time::Instant::now();
        for _ in 0..PASSES {
            let cached = picks.published_spans();
            std::hint::black_box(&cached);
        }
        let cached_spans_us = start_cached.elapsed().as_secs_f64() * 1e6 / PASSES as f64;

        let start_take_put = std::time::Instant::now();
        for _ in 0..PASSES {
            for slot in 0..UNCHANGED_UPDATES as u32 {
                let copy_idx = (slot as usize) % COPIES;
                let slot_in_copy = u64::from(slot / COPIES as u32);
                let from = slot_in_copy * 256;
                let to = from + 1024;
                let watch_base = (copy_idx as u64) * 0x1_0000;
                let took = picks.take(slot);
                std::hint::black_box(&took);
                picks.put(
                    slot,
                    Picked {
                        copy: Some((copies[copy_idx].clone(), from, to)),
                        watch: (watch_base, watch_base + 0x1_0000),
                        entry: Some(slot),
                    },
                );
            }
        }
        let take_put_us = start_take_put.elapsed().as_secs_f64() * 1e6 / PASSES as f64;

        let before_snap = picks.published_spans();
        let start_update_noop = std::time::Instant::now();
        for _ in 0..PASSES {
            for slot in 0..UNCHANGED_UPDATES as u32 {
                let copy_idx = (slot as usize) % COPIES;
                let slot_in_copy = u64::from(slot / COPIES as u32);
                let from = slot_in_copy * 256;
                let to = from + 1024;
                let watch_base = (copy_idx as u64) * 0x1_0000;
                picks.update(
                    slot,
                    Some(Picked {
                        copy: Some((copies[copy_idx].clone(), from, to)),
                        watch: (watch_base, watch_base + 0x1_0000),
                        entry: Some(slot),
                    }),
                );
            }
        }
        let update_noop_us = start_update_noop.elapsed().as_secs_f64() * 1e6 / PASSES as f64;
        assert!(Arc::ptr_eq(&before_snap, &picks.published_spans()));

        println!(
            "bench_published_spans_vs_rebuild (80k slots, 6.4k copies, {PASSES} passes): naive_spans={naive_spans_us:.2} us/pass, cached_spans={cached_spans_us:.2} us/pass, take_put_1k={take_put_us:.2} us/pass, update_noop_1k={update_noop_us:.2} us/pass"
        );
    }
}

/// Larp-perf: the places table constant views are bound at as root SRVs
/// (`direct_constants` in `crate::draw`) since the last frame-rate line: all, not on 256 bytes,
/// not on 16, copied, and the bytes read (`end`) summed; for whether they could be root CBVs
/// (which want 256).
pub(crate) static DIRECT_ALIGN: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// `LARP_DIRECT_BUFFERS_HOST=1` (ROOT-VIEWS-FIX-1, launch, read once; off unless set): a table
/// buffer view read through a root view of its own (`LARP_DIRECT_BUFFERS`) is bound on the host
/// copy its list entry reads ([`State::direct_buffer_view`]). Host only: no translation changes.
/// Off: by a constant view's route ([`table_constants`]) as before.
///
/// ROOT-VIEWS-50: on by default with `LARP_DIRECT_CBV_SHIFT=1` (`LARP_DIRECT_BUFFERS_HOST=0` turns
/// it off there): without it a buffer view a compute pass wrote on the card is read from stale
/// title memory (the over-exposed green picture of pc5-rv, 18 Dec: a GPU-written exposure read
/// as old bytes), and the shift's in-place binds make the root view route the common one.
pub(crate) fn direct_buffers_host() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| direct_buffers_host_of(std::env::var("LARP_DIRECT_BUFFERS_HOST").ok().as_deref(), larp_shader::emit::direct_cbv_shift()))
}

/// [`direct_buffers_host`] for the variable's value and whether `LARP_DIRECT_CBV_SHIFT` is on.
fn direct_buffers_host_of(value: Option<&str>, shift: bool) -> bool {
    let word = |words: &[&str]| value.is_some_and(|v| words.iter().any(|w| v.trim().eq_ignore_ascii_case(w)));
    word(&["1", "on", "true", "yes"]) || (shift && !word(&["0", "off", "false", "no"]))
}

#[test]
fn direct_buffers_host_follows_the_shift_unless_told() {
    assert!(!direct_buffers_host_of(None, false));
    assert!(direct_buffers_host_of(Some("1"), false));
    assert!(direct_buffers_host_of(None, true), "the shift turns the host copy route on");
    assert!(!direct_buffers_host_of(Some("0"), true), "LARP_DIRECT_BUFFERS_HOST=0 keeps it off");
    assert!(direct_buffers_host_of(Some("1"), true));
}

/// [`State::direct_buffer_view`]'s answers since the last frame-rate line: in place on the host
/// copy; copied on the card from it because the shader reads past the view's end, or because the
/// place is off the root view's alignment; of those copies, the ones that found no room (zeros);
/// no host copy (the constant route); none readable (zeros).
pub(crate) static DIRECT_BUFFER_ROUTE: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// ROOT-VIEWS-FIX-1: root views of table constant views whose copy on the card found no room in
/// the list's buffer of them since the last frame-rate line, read zeros instead ([`State::direct_place`]).
/// (The buffer views' are [`DIRECT_BUFFER_ROUTE`]'s.) Zero with direct views on is a count.
pub(crate) static DIRECT_COPY_FAILED: [std::sync::atomic::AtomicU64; 1] = [const { std::sync::atomic::AtomicU64::new(0) }; 1];

/// The bit of [`DirectMemo`]'s key's `end` for a root CBV's answer (ROOT-VIEWS-FIX-1).
const DIRECT_CBV_KEY: u32 = 1 << 30;

/// `LARP_DIRECT_SRV_ALIGN=4` (ROOT-VIEWS-FIX-1, host, launch, read once): the alignment a table
/// buffer view's host place needs to be read in place through a root SRV (`direct_buffer_plan`):
/// 16 by default (the root SRV rule of `State::root_srv`), 4 with the switch, as the card reads a
/// raw root SRV at any dword (`buffer_tests`' `a_root_srv_reads_its_place_at_every_dword`). Any
/// other value: 16.
pub(crate) fn direct_srv_align() -> u64 {
    static ALIGN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *ALIGN.get_or_init(|| if std::env::var("LARP_DIRECT_SRV_ALIGN").is_ok_and(|v| v.trim() == "4") { 4 } else { 16 })
}

/// The bit of [`DirectMemo`]'s key's `end` for a buffer view's answer on its host copy (ends are
/// at most 64 KiB, so no constant view's key has it).
const DIRECT_BUFFER_KEY: u32 = 1 << 31;

/// How a root view reads `end` bytes of a table buffer view of `len` bytes whose host copy holds
/// `left` bytes from the view's first, at host address `gpu` (ROOT-VIEWS-FIX-1): as the console
/// reads it, the view's bytes then zeros past its end. In place where every byte read is one of
/// the view's and the address suits the root view (`srv_align` bytes for a root SRV, 16 or 4
/// ([`direct_srv_align`]), 256 for a root CBV); else a copy of the view's first `min(len, end)`
/// bytes, then zeros. None: no byte of it is readable there (the buffer of zeros).
fn direct_buffer_plan(left: u64, len: u64, end: u32, gpu: u64, cbv: bool, srv_align: u64) -> Option<DirectPlan> {
    let end = u64::from(end);
    let copy = len.min(end);
    if copy == 0 || left < copy {
        return None;
    }
    let aligned = gpu.is_multiple_of(if cbv { 256 } else { srv_align });
    Some(if len >= end && left >= end && aligned { DirectPlan::InPlace } else { DirectPlan::Padded { copy, on_card: true } })
}

/// ROOT-VIEWS-FIX-1: [`direct_buffer_plan`] against what the console reads of a table buffer
/// view, byte by byte (the view's bytes, zeros past its end; nothing past the host copy may be
/// read), and an address that suits the root view; and planted planners one change away from
/// it, each of which the check must catch.
#[cfg(test)]
mod direct_buffer_plan_tests {
    use super::{DirectPlan, direct_buffer_plan};

    type Planner = fn(u64, u64, u32, u64, bool, u64) -> Option<DirectPlan>;

    /// What byte `k` of the root view reads under `plan` (None: a byte past the host copy, which
    /// a root view does not bound), against the console's: the view's byte below `len`, else 0.
    /// Bytes are named by their index + 1 (0 is a zero).
    fn wrong(plan: Option<DirectPlan>, left: u64, len: u64, end: u32, gpu: u64, cbv: bool, srv_align: u64) -> bool {
        let console = |k: u64| if k < len { k + 1 } else { 0 };
        let read = |k: u64| -> Option<u64> {
            match plan {
                None => Some(0),
                Some(DirectPlan::InPlace) => (k < left).then_some(k + 1),
                Some(DirectPlan::Padded { copy, .. }) => Some(if k < copy { k + 1 } else { 0 }),
            }
        };
        if matches!(plan, Some(DirectPlan::InPlace)) && !gpu.is_multiple_of(if cbv { 256 } else { srv_align }) {
            return true;
        }
        if let Some(DirectPlan::Padded { copy, .. }) = plan
            && copy > left
        {
            return true;
        }
        (0..u64::from(end)).any(|k| read(k) != Some(console(k)))
    }

    fn sweep(plan: Planner) -> (usize, usize) {
        let (mut cases, mut bad) = (0, 0);
        for len in [0u64, 4, 12, 16, 48, 100, 256, 300, 4096] {
            for extra in [0u64, 4, 256, 1 << 16] {
                let left = len + extra;
                for end in [4u32, 16, 32, 104, 256, 512, 4096] {
                    for gpu in [0x10000u64, 0x10004, 0x10010, 0x10100] {
                        for cbv in [false, true] {
                            for srv_align in [16u64, 4] {
                                cases += 1;
                                let p = plan(left, len, end, gpu, cbv, srv_align);
                                bad += usize::from(wrong(p, left, len, end, gpu, cbv, srv_align));
                            }
                        }
                    }
                }
            }
        }
        (cases, bad)
    }

    #[test]
    fn direct_buffer_plan_reads_what_the_console_reads() {
        let (cases, bad) = sweep(direct_buffer_plan);
        assert!(cases > 4000, "{cases}");
        assert_eq!(bad, 0, "direct_buffer_plan: {bad} of {cases} cases read other bytes");
        // Fixed points.
        assert_eq!(direct_buffer_plan(4096, 4096, 104, 0x10000, false, 16), Some(DirectPlan::InPlace));
        assert_eq!(direct_buffer_plan(4096, 48, 104, 0x10000, false, 16), Some(DirectPlan::Padded { copy: 48, on_card: true }));
        assert_eq!(direct_buffer_plan(4096, 4096, 104, 0x10010, true, 16), Some(DirectPlan::Padded { copy: 104, on_card: true }));
        assert_eq!(direct_buffer_plan(4096, 0, 104, 0x10000, false, 16), None);
        // LARP_DIRECT_SRV_ALIGN=4: a root SRV at a dword in place; a root CBV still on 256.
        assert_eq!(direct_buffer_plan(4096, 4096, 104, 0x10004, false, 16), Some(DirectPlan::Padded { copy: 104, on_card: true }));
        assert_eq!(direct_buffer_plan(4096, 4096, 104, 0x10004, false, 4), Some(DirectPlan::InPlace));
        assert_eq!(direct_buffer_plan(4096, 4096, 104, 0x10004, true, 4), Some(DirectPlan::Padded { copy: 104, on_card: true }));
    }

    /// Must fail: each planted planner is caught by the sweep.
    #[test]
    fn planted_buffer_planners_are_caught() {
        let planted: [(&str, Planner); 6] = [
            // The constant route's room (the view rounded up to 256): reads past a short view.
            ("rounded to 256", |left, len, end, gpu, cbv, _| {
                let room = left.min(len.next_multiple_of(256));
                let aligned = gpu.is_multiple_of(if cbv { 256 } else { 16 });
                Some(if u64::from(end) <= room && aligned && len > 0 { DirectPlan::InPlace } else { DirectPlan::Padded { copy: len.min(u64::from(end)), on_card: true } })
            }),
            // No alignment check.
            ("alignment ignored", |left, len, end, _, _, _| {
                let copy = len.min(u64::from(end));
                (copy > 0 && left >= copy).then_some(if len >= u64::from(end) { DirectPlan::InPlace } else { DirectPlan::Padded { copy, on_card: true } })
            }),
            // Copies `end` bytes, not the view's.
            ("copies past the view", |left, len, end, gpu, cbv, srv_align| {
                let p = direct_buffer_plan(left, len, end, gpu, cbv, srv_align)?;
                Some(match p {
                    DirectPlan::Padded { on_card, .. } => DirectPlan::Padded { copy: u64::from(end), on_card },
                    p => p,
                })
            }),
            // Always in place (vfrcp's bind of a buffer view's start).
            ("always in place", |_, _, _, _, _, _| Some(DirectPlan::InPlace)),
            // A dword for a root SRV whatever the switch says.
            ("srv on 4 always", |left, len, end, gpu, cbv, _| direct_buffer_plan(left, len, end, gpu, cbv, 4)),
            // The root view's type ignored: a root CBV planned as a root SRV (the 1st fix's global
            // `direct_cbv()`, wrong once LARP_DIRECT_BUFFERS_SRV makes a stage hold both kinds).
            ("cbv as srv", |left, len, end, gpu, _, srv_align| direct_buffer_plan(left, len, end, gpu, false, srv_align)),
        ];
        for (what, plan) in planted {
            let (cases, bad) = sweep(plan);
            assert!(bad > 0, "planted planner '{what}' was not caught in {cases} cases");
            eprintln!("planted buffer planner '{what}' CAUGHT: {bad} of {cases} cases");
        }
    }
}

/// ROOT-VIEWS-FIX-1: the bug in a model. A table buffer view's host copy holds bytes the card
/// wrote (a compute pass's output) that title memory does not have yet; the list's entry of the
/// view reads the host copy. The route before the fix (a constant view's: bytes filled from
/// title memory at the submission, [`table_constants`]) reads the stale title bytes - the
/// must-fail case; the fixed route ([`direct_buffer_plan`] on the host copy, [`State::direct_buffer_view`])
/// reads the list's bytes, in place and copied.
#[test]
fn a_direct_buffer_view_reads_the_host_copy_not_title_memory() {
    // Title memory: dword k = k; the card wrote dwords 4..8 of the host copy (vertex transforms).
    let title: Vec<u32> = (0..64).collect();
    let mut host_copy = title.clone();
    for k in 4..8 {
        host_copy[k] = 0xC0DE_0000 + k as u32;
    }
    let (len, end) = (256u64, 104u32);
    let list_reads: Vec<u32> = (0..end as usize / 4).map(|k| if (k as u64) * 4 < len { host_copy[k] } else { 0 }).collect();
    // Before: the constant route's CPU fill from title memory.
    let before: Vec<u32> = (0..end as usize / 4).map(|k| title[k]).collect();
    assert_ne!(before, list_reads, "the model must show the stale read (else it proves nothing)");
    // After: the host copy, by the planner, for an aligned and an unaligned place.
    for gpu in [0x10000u64, 0x10004] {
        for cbv in [false, true] {
            let after: Vec<u32> = match direct_buffer_plan(len * 4, len, end, gpu, cbv, 16) {
                Some(DirectPlan::InPlace) => (0..end as usize / 4).map(|k| host_copy[k]).collect(),
                Some(DirectPlan::Padded { copy, .. }) => {
                    (0..end as usize / 4).map(|k| if (k as u64) * 4 < copy { host_copy[k] } else { 0 }).collect()
                }
                None => vec![0; end as usize / 4],
            };
            assert_eq!(after, list_reads, "gpu {gpu:#x} cbv {cbv}");
        }
    }
    // The memo keeps the two routes' answers apart.
    let mut memo = DirectMemo::default();
    assert_eq!(memo.get((7, 0), (0x2000, 256, 104)), None);
    memo.put((0x2000, 256, 104), Some(0xA000));
    assert_eq!(memo.get((7, 0), (0x2000, 256, 104)), Some(Some(0xA000)));
    assert_eq!(memo.get((7, 0), (0x2000, 256, 104 | DIRECT_BUFFER_KEY)), None);
    assert_eq!(memo.get((7, 0), (0x2000, 256, 104 | DIRECT_CBV_KEY)), None);
    const { assert!((1u32 << 16) < DIRECT_CBV_KEY && DIRECT_CBV_KEY < DIRECT_BUFFER_KEY) };
}

fn note_direct_alignment(gpu: u64, end: u32, copied: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    DIRECT_ALIGN[0].fetch_add(1, Relaxed);
    DIRECT_ALIGN[1].fetch_add(u64::from(gpu & 255 != 0), Relaxed);
    DIRECT_ALIGN[2].fetch_add(u64::from(gpu & 15 != 0), Relaxed);
    DIRECT_ALIGN[3].fetch_add(u64::from(copied), Relaxed);
    DIRECT_ALIGN[4].fetch_add(u64::from(end), Relaxed);
}

#[cfg(test)]
mod slot_table_tests {
    use super::SlotTable;

    /// The empty at a list's end leaves a slot not set or built since the
    /// last one, and empties one that was.
    #[test]
    fn an_empty_skips_a_slot_not_used_since_the_last() {
        let mut s = SlotTable { used: true, ..Default::default() };
        s.built.made = true;
        s.built.words.push(3);
        s.reuse_as(true);
        assert!(!s.built.made && s.built.words.is_empty());
        // Untouched since: left as the empty left it.
        s.built.words.push(7);
        s.reuse_as(true);
        assert_eq!(s.built.words, [7], "an unused slot's list is not touched");
        // Used again: emptied at the next.
        s.used = true;
        s.reuse_as(true);
        assert!(s.built.words.is_empty());
    }

    /// `LARP_LIST_LEAN` off: every slot's list is emptied, used or not (the
    /// old path; the lean test above fails on it).
    #[test]
    fn off_empties_every_slot() {
        let mut s = SlotTable::default();
        s.built.words.push(7);
        s.reuse_as(false);
        assert!(s.built.words.is_empty());
    }
}

