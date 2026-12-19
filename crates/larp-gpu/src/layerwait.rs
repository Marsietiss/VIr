//! GPU-WAITS-1 (`LARP_LAYER_WAIT_EXACT=1`, off unless asked; runtime-only: no shader, no
//! pipeline): the layer's own waits between its two host queues (`crate::queues` `WHY_SEND`,
//! `WHY_UNTOLD`) put only behind a flight of the other queue that may touch what the layer's
//! send writes or its layout change moves.
//!
//! Stock (`crate::host::Host::graphics_send` and its kin): a send of the layer's to the graphics
//! queue (readback objects' bytes, the texture events' uploads, the mip handles' copies, uploads
//! into texture objects, copies in the card's memory brought up to date) goes behind the newest
//! compute flight the card may still run whatever the flights touch, because what a shader reads
//! through a view it picks from a heap by a computed index is in no `Touch`. A texture the layer
//! takes to a copy layout and back for a copy back puts the submission behind every flight of
//! the other queue for the same reason (`untold`), and a flight's copy back behind all of it
//! (`bracketed`).
//!
//! Exact: each stage of every draw and dispatch says, once per pipeline stage, what it may reach
//! that no `Touch` holds ([`stage_reach`]):
//! - [`OPEN_TEX`]: a title texture's host copy it does not name: a used entry through the heap
//!   itself (root type `ResourceHeap`, an index the program computes) or a program whose views
//!   are not all named by a bind (`crate::pipeline::views_named` not known true: a view picked
//!   by an index no bind evaluates, or by a root constant);
//! - [`OPEN_BUF`]: a host copy of title memory it does not name: OPEN_TEX's reasons, title memory
//!   read or written by address, host structures traced or picked from the heap, the sites
//!   table walked, buffers picked from the heap (the `SLOT_STRIDES` and `SLOT_SHIFTS` root SRVs);
//! - [`VIEWS`]: any shader or unordered view at all, through a table or the heap (OPEN_TEX's
//!   reasons too): the streamed textures of the registry (texture events, mip handles) are shown
//!   in heap slots and named by no `Touch`.
//!
//! The bits are or-ed into the list's `picks` at each bind (every title draw and dispatch binds
//! its pipeline, `crate::draw`'s `bind`, at least once per list); a flight's are its lists'
//! (`Touch`). A flight may hold a hazard for a send exactly when its `Touch` is not known, names
//! what the send touches, or has the bit of the send's class ([`decide`]); the send goes behind
//! the newest such flight, none: no wait. A copy back's layout change ([`untold_exact`]) goes
//! behind the newest flight above the queue's wait whose `Touch` is not known or that has
//! OPEN_TEX (a flight that names the texture is `meet`'s, as stock), and a flight's own copy back
//! is waited for only by a submission with OPEN_TEX.
//!
//! The compute queue's lists go behind the sends' signal (`Host::sends_signal`: behind every
//! send of the layer's to the graphics queue so far, with `LARP_SENDS_SIGNAL_FOLD` behind the
//! whole graphics submission too). Exact: each send notes what it writes ([`wrote`]: host copies,
//! title textures' host copies, the registry's streamed textures, or anything: tile mappings);
//! each value the signal is given takes what was noted since ([`signalled`]); a compute
//! submission goes behind the newest value whose sends it may read ([`sends_need`], by its
//! `Touch` and reach bits), never a later one than stock. A compute submission with no graphics
//! flights above the title's order (no `Touch` made) keeps the stock wait. Everything else keeps
//! the stock order: the tile unmappings, the relay's fetch.
//!
//! Census (with the switch or `LARP_CARD_TIMES`; [`report`]): per frame and site, the waits the
//! stock rule asks, split into those behind a flight that names what the send touches (a true
//! hazard), those behind one that may reach it untracked (kept), those the exact rule puts behind
//! an older flight, those it drops (with the switch off: would), and sites it does not narrow;
//! the waits put on the queue; with `LARP_CARD_TIMES`, the time each queue stood sent and not
//! begun behind the layer's waits, by site.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

/// `LARP_LAYER_WAIT_EXACT`: `1` armed and on; `live` armed and off until the control port's
/// `layer_wait_exact` turns it on ([`set_exact_live`]); anything else off and not armed.
/// Armed, the notes the exact rule needs ([`wrote`], [`signalled`], the binds' reach bits) are
/// taken whether the rule is on or not, so turning it on mid-run finds them complete; off, every
/// wait takes the stock value (the exact one is never later), so turning it off is always safe.
pub(crate) fn exact() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_EXACT.get() {
        return on;
    }
    armed() && LIVE.load(Relaxed) != 0
}

/// Whether the launch armed the exact rule (`LARP_LAYER_WAIT_EXACT=1` or `live`); read once.
pub(crate) fn armed() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_EXACT.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let live = std::env::var("LARP_LAYER_WAIT_EXACT").is_ok_and(|v| v.trim().eq_ignore_ascii_case("live"));
        let on = !live && crate::donorsw::opt_in("LARP_LAYER_WAIT_EXACT");
        LIVE.store(u8::from(on), Relaxed);
        if on {
            tracing::info!(
                "the layer's waits between the host queues go behind a flight only where it may touch what the layer's \
                 send or layout change does (LARP_LAYER_WAIT_EXACT=1; GPU-WAITS-1)"
            );
        } else if live {
            tracing::info!("LARP_LAYER_WAIT_EXACT=live: notes taken, exact rule off until the control port's layer_wait_exact");
        }
        on || live
    })
}

/// [`exact`]'s live state (only read when [`armed`]).
static LIVE: AtomicU8 = AtomicU8::new(0);

/// The control port's `layer_wait_exact`: turns the exact rule on or off at once; the previous
/// state. Refused unless the launch armed it (`LARP_LAYER_WAIT_EXACT=live` or `1`).
pub fn set_exact_live(on: bool) -> Result<bool, String> {
    if !armed() {
        return Err("layer_wait_exact: launch with LARP_LAYER_WAIT_EXACT=live (or 1) to switch it live".into());
    }
    let was = LIVE.swap(u8::from(on), Relaxed) != 0;
    tracing::info!(on, was, "control: layer_wait_exact set live");
    Ok(was)
}

#[cfg(test)]
thread_local! {
    /// [`exact`] for this test thread (`None`: the switch as read).
    pub(crate) static TEST_EXACT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `LARP_LAYER_WAIT_FRESH` (off unless asked): the exact rule keeps the waits of the mip handles'
/// copies and of the uploads into texture objects, as most compute programs may pick any texture
/// (pc5-r59gap, 19 Dec: ~1.2 ms a frame of the graphics queue stood behind the two).
/// - `1`: a batch of the mip handles' copies that writes only textures no slot has shown, and
///   copies only out of textures that rest readable and copyable at once, changes nothing a flight
///   can read: no wait (`crate::mips::unseen`).
/// - `2`: also an upload of the bytes the title's CPU wrote into a texture object goes behind a
///   flight only if that names the texture: on the console those writes land in the texture at
///   once, so the title itself must not have work reading it.
/// - `live`: armed, level 0 until the control port's `layer_wait_fresh`.
pub(crate) fn fresh_armed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let (armed, level) = fresh_value(&std::env::var("LARP_LAYER_WAIT_FRESH").unwrap_or_default());
        FRESH.store(level, Relaxed);
        if armed {
            tracing::info!(level, "the layer's uploads nothing on the card can read yet skip their wait for the compute queue (LARP_LAYER_WAIT_FRESH)");
        }
        armed
    })
}

fn fresh_value(value: &str) -> (bool, u8) {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" => (true, 1),
        "2" => (true, 2),
        "live" => (true, 0),
        _ => (false, 0),
    }
}

static FRESH: AtomicU8 = AtomicU8::new(0);

/// The level of [`fresh_armed`]'s switch now.
pub(crate) fn fresh() -> u8 {
    if fresh_armed() { FRESH.load(Relaxed) } else { 0 }
}

/// The control port's `layer_wait_fresh`: 0, 1 or 2; the level before.
pub fn set_fresh_live(level: u8) -> Result<u8, String> {
    if !fresh_armed() {
        return Err("layer_wait_fresh: launch with LARP_LAYER_WAIT_FRESH=live (or 1, 2) to switch it live".into());
    }
    if level > 2 {
        return Err("layer_wait_fresh: 0, 1 or 2".into());
    }
    let was = FRESH.swap(level, Relaxed);
    tracing::info!(level, was, "control: layer_wait_fresh set live");
    Ok(was)
}

/// The class [`decide`] narrows a send of `kind` by: none for the uploads into texture objects at
/// level 2 (only a flight that names the texture, or whose `Touch` is not known, holds them).
pub(crate) fn narrowed(kind: usize, class: u8, level: u8) -> u8 {
    if level >= 2 && kind == SITE_OBJECT_TEXTURES { 0 } else { class }
}

/// Whether the binds note what their stages reach and the sites are counted: with the switch
/// or the card's times.
pub(crate) fn census() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_EXACT.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| armed() || crate::cardzones::times())
}

/// [`stage_reach`]'s bits (above `crate::host::overlap`'s four, in the same `picks`).
pub(crate) const OPEN_TEX: u8 = 16;
pub(crate) const OPEN_BUF: u8 = 32;
pub(crate) const VIEWS: u8 = 64;
/// In a stage's cache: the bits are known.
const KNOWN: u8 = 128;
/// All of [`stage_reach`]'s bits.
pub(crate) const REACH: u8 = OPEN_TEX | OPEN_BUF | VIEWS;

/// What a stage's program reaches, as the bits are worked out from it ([`reach_bits`]).
#[derive(Clone, Copy, Default)]
pub(crate) struct Program {
    /// A used entry through the heap itself (root type `ResourceHeap`).
    pub(crate) heap_entry: bool,
    /// `crate::pipeline::views_named`: `None` not known yet.
    pub(crate) views_named: Option<bool>,
    /// Any shader or unordered view among its used entries.
    pub(crate) views: bool,
    /// Title memory read by address, stores by address, host structures traced or picked from
    /// the heap, the sites table walked, buffers picked from the heap.
    pub(crate) by_address: bool,
}

/// The bits of a program ([`OPEN_TEX`], [`OPEN_BUF`], [`VIEWS`]).
pub(crate) fn reach_bits(p: Program) -> u8 {
    let mut bits = 0;
    if p.heap_entry || p.views_named != Some(true) {
        bits |= OPEN_TEX | OPEN_BUF | VIEWS;
    }
    if p.by_address {
        bits |= OPEN_BUF;
    }
    if p.views {
        bits |= VIEWS;
    }
    bits
}

/// The bits of a stage whose translation is `t`, worked out once per pipeline stage (kept in
/// its `reach` once `crate::pipeline::views_named` is known; until then every bit, unkept). A
/// stage of a graphics pipeline (`compute` false) has every bit, unworked: only the compute
/// queue's flights hold the sends, and their programs alone are traced (on
/// `crate::pipeline::views_named`'s worker thread, once per program).
pub(crate) fn stage_reach(stage: &crate::pipeline::host::Stage, t: &crate::pipeline::Translated, compute: bool) -> u8 {
    if !compute {
        return REACH;
    }
    let cache: &AtomicU8 = &stage.reach;
    let kept = cache.load(Relaxed);
    if kept & KNOWN != 0 {
        return kept & REACH;
    }
    use larp_shader::{ResourceType, RootType};
    let program = Program {
        heap_entry: t.used.iter().any(|u| u.root == RootType::ResourceHeap),
        views_named: crate::pipeline::views_named(&stage.shader),
        views: t.used.iter().any(|u| matches!(u.kind, ResourceType::Srv | ResourceType::Uav)),
        by_address: stage.plan.memory
            || stage.plan.structures
            || stage.heap_structures
            || stage.walks_listed
            || t.stores_by_address
            || stage.root_srvs.iter().any(|&(slot, _)| slot == larp_shader::emit::SLOT_STRIDES || slot == larp_shader::emit::SLOT_SHIFTS),
    };
    let bits = reach_bits(program);
    if program.views_named.is_some() && cache.swap(bits | KNOWN, Relaxed) & KNOWN == 0 {
        for (i, on) in [
            true,
            program.heap_entry,
            program.views_named == Some(false),
            program.by_address,
            program.views,
            bits & OPEN_TEX == 0,
            bits & OPEN_BUF == 0,
            bits == 0,
        ]
        .into_iter()
        .enumerate()
        {
            if on {
                STAGES[i].fetch_add(1, Relaxed);
            }
        }
    }
    bits
}

/// The compute pipelines' stages worked out so far ([`stage_reach`]): all of them, with an entry
/// through the heap, with views not all named, reaching by address, with views; with no
/// OPEN_TEX, no OPEN_BUF, no bit at all.
static STAGES: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The places the layer makes a host queue wait for the other ([`decide`]): its sends to the
/// graphics queue by kind (`crate::queues`' `SEND_`, the same numbers), the relay's fetch, the
/// textures taken to a copy layout and back for a copy back, the compute queue's wait for the
/// sends' signal.
pub(crate) const SITE_READBACK: usize = crate::queues::SEND_READBACK;
pub(crate) const SITE_EVENT_TEXTURES: usize = crate::queues::SEND_EVENT_TEXTURES;
pub(crate) const SITE_MIP_HANDLES: usize = crate::queues::SEND_MIP_HANDLES;
pub(crate) const SITE_OBJECT_TEXTURES: usize = crate::queues::SEND_OBJECT_TEXTURES;
pub(crate) const SITE_COPIES: usize = crate::queues::SEND_COPIES;
pub(crate) const SITE_TILES: usize = crate::queues::SEND_TILES;
pub(crate) const SITE_FETCH: usize = 6;
pub(crate) const SITE_COPY_BACK: usize = 7;
pub(crate) const SITE_SENDS: usize = 8;
pub(crate) const SITES: usize = 9;
const SITE_NAMES: [&str; SITES] = [
    "readback objects' bytes",
    "texture events' uploads",
    "mip handles' copies",
    "uploads into texture objects",
    "card copies brought up to date",
    "tile unmappings",
    "the relay's fetch",
    "copy backs' layout changes",
    "the sends' signal",
];

/// The class a send's kind of resource asks a flight for ([`decide`]): a title texture's host
/// copy, a host copy of title memory, a streamed texture of the registry.
pub(crate) const CLASS_TEXTURE: u8 = OPEN_TEX;
pub(crate) const CLASS_BUFFER: u8 = OPEN_BUF;
pub(crate) const CLASS_REGISTRY: u8 = VIEWS | OPEN_TEX;

/// A flight of the other queue the stock rule puts a send behind: its fence value; whether its
/// `Touch` is known; whether it names what the send touches; its reach bits.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Flight {
    pub(crate) fence: u64,
    pub(crate) known: bool,
    pub(crate) names: bool,
    pub(crate) reach: u8,
}

/// What became of a wait the stock rule asked ([`decide`]).
pub(crate) const KEPT_NAMED: usize = 0;
pub(crate) const KEPT_OPEN: usize = 1;
pub(crate) const OLDER: usize = 2;
pub(crate) const DROPPED: usize = 3;
pub(crate) const STOCK: usize = 4;
const CLASSES: usize = 5;

/// A wait the stock rule asks, as the exact rule takes it: the stock value, the exact one (0: no
/// wait), and what became of it (`KEPT_NAMED` and the others).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Decision {
    pub(crate) stock: u64,
    pub(crate) exact: u64,
    pub(crate) class: usize,
}

/// For a send of `class` (`CLASS_`): `flights` are those the stock rule puts it behind (the
/// other queue's flights the card may still run above what the queue was told to wait for,
/// oldest first; the newest is the stock wait). The exact wait is the newest flight that may hold
/// a hazard: its `Touch` not known, it names what the send touches, or it has a bit of `class`.
/// `None` with no flights.
pub(crate) fn decide(flights: &[Flight], class: u8) -> Option<Decision> {
    let stock = flights.last()?.fence;
    let (mut exact, mut named) = (0, false);
    for f in flights {
        let sure = !f.known || f.names;
        if sure || f.reach & class != 0 {
            if f.fence >= exact {
                exact = f.fence;
            }
            named |= sure;
        }
    }
    let class = if exact == 0 {
        DROPPED
    } else if exact < stock {
        OLDER
    } else if named {
        KEPT_NAMED
    } else {
        KEPT_OPEN
    };
    Some(Decision { stock, exact, class })
}

/// The value a send's wait goes to: the exact one with the switch, else the stock one.
pub(crate) fn value(d: &Decision) -> u64 {
    if exact() { d.exact } else { d.stock }
}

/// For a copy back's layout change of a submission (`crate::host`'s `untold`: textures it takes
/// to a copy layout and back that it does not write and the newest flight does not name): the
/// flights above the queue's wait, oldest first, with whether each one's `Touch` is known and
/// its reach bits. The newest that may pick a texture untracked (`Touch` not known or
/// [`OPEN_TEX`]); a flight that names one of the textures is ordered by `meet`. 0: none.
pub(crate) fn untold_exact(flights: &[(u64, bool, u8)]) -> u64 {
    flights.iter().filter(|&&(_, known, reach)| !known || reach & OPEN_TEX != 0).map(|f| f.0).max().unwrap_or(0)
}

/// For a flight's copy back that a submission does not name (`crate::host`'s `bracketed`):
/// whether the submission's lists may reach the textures untracked (`reach`, its lists' bits).
pub(crate) fn bracketed_reaches(reach: u8) -> bool {
    reach & OPEN_TEX != 0
}

/// What sends of the layer's to the graphics queue wrote ([`wrote`]): anything (tile mappings),
/// streamed textures of the registry, title textures' host copies (`Touch`'s texture keys), host
/// copies of title memory (`Touch`'s copy keys).
#[derive(Default, Debug)]
pub(crate) struct Written {
    pub(crate) all: bool,
    pub(crate) registry: bool,
    pub(crate) textures: Vec<usize>,
    pub(crate) copies: Vec<usize>,
}

impl Written {
    fn join(&mut self, other: Written) {
        self.all |= other.all;
        self.registry |= other.registry;
        self.textures.extend(other.textures);
        self.copies.extend(other.copies);
    }

    fn is_empty(&self) -> bool {
        !self.all && !self.registry && self.textures.is_empty() && self.copies.is_empty()
    }

    /// Whether a submission whose lists have `reach` (its `Touch`'s bits), name the title
    /// textures `texture` names and the host copies `copy` names, may read or write what these
    /// sends wrote.
    pub(crate) fn meets(&self, reach: u8, texture: impl Fn(usize) -> bool, copy: impl Fn(usize) -> bool) -> bool {
        self.all
            || self.registry && reach & CLASS_REGISTRY != 0
            || !self.textures.is_empty() && (reach & CLASS_TEXTURE != 0 || self.textures.iter().any(|&k| texture(k)))
            || !self.copies.is_empty() && (reach & CLASS_BUFFER != 0 || self.copies.iter().any(|&k| copy(k)))
    }
}

/// The sends' log: what was noted since the signal was last given a value, the values given
/// with what each covers (oldest first), and the newest value dropped from the log (a compute
/// submission goes behind it whatever it touches).
struct Sends {
    pending: Written,
    given: std::collections::VecDeque<(u64, Written)>,
    dropped: u64,
}

static SENDS: std::sync::Mutex<Sends> =
    std::sync::Mutex::new(Sends { pending: Written { all: false, registry: false, textures: Vec::new(), copies: Vec::new() }, given: std::collections::VecDeque::new(), dropped: 0 });

/// The most values the log keeps; older ones are dropped into [`Sends::dropped`].
const GIVEN_MOST: usize = 512;

/// A send of the layer's to the graphics queue wrote what `f` notes (with the switch armed only;
/// under the submission lock, as the sends are).
pub(crate) fn wrote(f: impl FnOnce(&mut Written)) {
    if !armed() {
        return;
    }
    let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
    f(&mut sends.pending);
}

/// The sends' signal was given `value` on the graphics queue (`Host::sends_signal`, or a graphics
/// submission's last signal with `LARP_SENDS_SIGNAL_FOLD`): it covers what was noted since the
/// last value. `done`: the graphics queue's fence value the card has reached (entries at or below
/// it are dropped).
pub(crate) fn signalled(value: u64, done: u64) {
    if !armed() {
        return;
    }
    let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
    let mut written = std::mem::take(&mut sends.pending);
    // The signal is given only after sends were made: none noted (a send place not hooked
    // to `wrote`) is taken as anything.
    if written.is_empty() {
        written.all = true;
    }
    while sends.given.front().is_some_and(|(v, _)| *v <= done) {
        sends.given.pop_front();
    }
    match sends.given.back_mut() {
        // (A value not above the last: joined to it, never earlier.)
        Some((last, w)) if *last >= value => w.join(written),
        _ => sends.given.push_back((value, written)),
    }
    while sends.given.len() > GIVEN_MOST {
        if let Some((v, _)) = sends.given.pop_front() {
            sends.dropped = sends.dropped.max(v);
        }
    }
}

/// For a compute submission: the sends' signal value it goes behind with the switch, at most
/// `stock` (the signal's last value): the newest logged value above `floor` (the value the
/// compute queue was told to wait for so far, or the card has reached) whose sends `meets`, or
/// the newest dropped one; 0: none.
pub(crate) fn sends_need(stock: u64, floor: u64, meets: impl Fn(&Written) -> bool) -> u64 {
    let sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
    sends_need_in(&sends.given, sends.dropped, stock, floor, meets)
}

fn sends_need_in(
    given: &std::collections::VecDeque<(u64, Written)>,
    dropped: u64,
    stock: u64,
    floor: u64,
    meets: impl Fn(&Written) -> bool,
) -> u64 {
    let mut need = if dropped > floor { dropped } else { 0 };
    for (value, written) in given.iter().rev() {
        if *value <= floor || *value <= need {
            break;
        }
        if !written.is_empty() && meets(written) {
            need = *value;
            break;
        }
    }
    need.min(stock)
}

/// Per host queue, site and class: the waits the stock rule asked since the last report.
static ASKED: [[[AtomicU64; CLASSES]; SITES]; 2] = [const { [const { [const { AtomicU64::new(0) }; CLASSES] }; SITES] }; 2];
/// Per host queue and site: the waits put on the queue.
static PUT: [[AtomicU64; SITES]; 2] = [const { [const { AtomicU64::new(0) }; SITES] }; 2];
/// Per host queue and site, from `crate::cardzones` (`LARP_CARD_TIMES`): ms a frame and
/// stretches a frame the queue stood sent and not begun behind a layer's wait of the site, as
/// f64 bits.
static STOOD: [[[AtomicU64; 2]; SITES]; 2] = [const { [const { [const { AtomicU64::new(0) }; 2] }; SITES] }; 2];

/// A wait the stock rule asked at `site` of host queue `queue`, of `class` (`KEPT_NAMED` and the
/// others).
pub(crate) fn asked(queue: usize, site: usize, class: usize) {
    if census() {
        ASKED[queue][site][class].fetch_add(1, Relaxed);
    }
}

/// A wait for `site` was put on host queue `queue`.
pub(crate) fn put(queue: usize, site: usize) {
    if census() {
        PUT[queue][site].fetch_add(1, Relaxed);
    }
    crate::cardzones::behind_layer(queue, site);
}

/// From `crate::cardzones`' report: what host queue `queue` stood behind each site's waits, ms a
/// frame and stretches a frame.
pub(crate) fn stood(queue: usize, by_site: [(f64, f64); SITES]) {
    for (c, (ms, n)) in STOOD[queue].iter().zip(by_site) {
        c[0].store(ms.to_bits(), Relaxed);
        c[1].store(n.to_bits(), Relaxed);
    }
}

/// The site names, for `crate::cardzones`.
pub(crate) fn site_name(site: usize) -> &'static str {
    SITE_NAMES.get(site).copied().unwrap_or("?")
}

/// The census line, per frame over `frames` (with [`census`] on).
pub(crate) fn report(frames: u64) {
    if !census() {
        return;
    }
    let frames = frames.max(1) as f64;
    let mut parts = Vec::new();
    for queue in [crate::queues::GRAPHICS, crate::queues::COMPUTE] {
        let mut sites = Vec::new();
        for site in 0..SITES {
            let a: Vec<f64> = ASKED[queue][site].iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
            let put = PUT[queue][site].swap(0, Relaxed) as f64 / frames;
            let ms = f64::from_bits(STOOD[queue][site][0].swap(0, Relaxed));
            let n = f64::from_bits(STOOD[queue][site][1].swap(0, Relaxed));
            if a.iter().sum::<f64>() == 0.0 && put == 0.0 && n == 0.0 {
                continue;
            }
            sites.push(format!(
                "{} asked {:.2} (named {:.2}, may reach untracked {:.2}, behind an older flight {:.2}, no hazard {:.2}, \
                 not narrowed {:.2}), put {:.2}, stood {ms:.3} ms in {n:.2}",
                SITE_NAMES[site], a.iter().sum::<f64>(), a[KEPT_NAMED], a[KEPT_OPEN], a[OLDER], a[DROPPED], a[STOCK], put
            ));
        }
        if !sites.is_empty() {
            parts.push(format!("{}: {}", crate::queues::name(queue), sites.join("; ")));
        }
    }
    let st = STAGES.each_ref().map(|c| c.load(Relaxed));
    tracing::info!(
        "the layer's waits between the host queues per frame (GPU-WAITS-1, LARP_LAYER_WAIT_EXACT={}; asked: by the stock \
         rule, split by what the exact rule {} with them; stood: sent and not begun behind them, LARP_CARD_TIMES): {}; \
         compute stages worked out so far {} (an entry through the heap {}, views not all named {}, by address {}, \
         views {}; may pick no texture untracked {}, no host copy {}, nothing at all {})",
        u8::from(exact()),
        if exact() { "did" } else { "would do" },
        if parts.is_empty() { "none".to_string() } else { parts.join(" | ") },
        st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(fence: u64, known: bool, names: bool, reach: u8) -> Flight {
        Flight { fence, known, names, reach }
    }

    /// The hazard decision: a flight that names what the send touches, or whose `Touch` is not
    /// known, is a true hazard; one that may reach the send's class untracked keeps the wait; the
    /// send goes behind the newest of those, and no wait when there is none. Must fail: a flight
    /// with another class's bit only, or no bit, is no hazard (planted: it would be with the
    /// stock rule, which is the newest flight always).
    #[test]
    fn exact_wait_is_the_newest_flight_that_may_touch() {
        assert_eq!(decide(&[], CLASS_TEXTURE), None);
        // Stock: the newest; exact: none of the flights may touch textures.
        let d = decide(&[f(3, true, false, OPEN_BUF), f(5, true, false, VIEWS)], CLASS_TEXTURE).unwrap();
        assert_eq!(d, Decision { stock: 5, exact: 0, class: DROPPED });
        // An older flight names it: behind that one only.
        let d = decide(&[f(3, true, true, 0), f(5, true, false, 0)], CLASS_TEXTURE).unwrap();
        assert_eq!(d, Decision { stock: 5, exact: 3, class: OLDER });
        // The newest may pick textures from the heap: the stock wait, kept as untracked.
        let d = decide(&[f(3, true, false, 0), f(5, true, false, OPEN_TEX)], CLASS_TEXTURE).unwrap();
        assert_eq!(d, Decision { stock: 5, exact: 5, class: KEPT_OPEN });
        // A flight whose `Touch` is not known: a hazard whatever its bits.
        let d = decide(&[f(5, false, false, 0)], CLASS_BUFFER).unwrap();
        assert_eq!(d, Decision { stock: 5, exact: 5, class: KEPT_NAMED });
        // The newest names it, an older one is open: the newest, named.
        let d = decide(&[f(3, true, false, OPEN_BUF), f(5, true, true, 0)], CLASS_BUFFER).unwrap();
        assert_eq!(d, Decision { stock: 5, exact: 5, class: KEPT_NAMED });
        // Registry textures: any view keeps the wait; a buffer-only flight does not.
        let d = decide(&[f(4, true, false, VIEWS), f(6, true, false, OPEN_BUF)], CLASS_REGISTRY).unwrap();
        assert_eq!(d, Decision { stock: 6, exact: 4, class: OLDER });
        let d = decide(&[f(6, true, false, OPEN_BUF)], CLASS_REGISTRY).unwrap();
        assert_eq!(d.class, DROPPED);
    }

    /// Level 2 lets an upload into a texture object pass a flight that only may pick it, never
    /// one that names it or is not known; no other send's class changes. Must fail: level 1.
    #[test]
    fn fresh_levels_free_only_what_they_say() {
        assert_eq!(fresh_value(""), (false, 0));
        assert_eq!(fresh_value("0"), (false, 0));
        assert_eq!(fresh_value("live"), (true, 0));
        assert_eq!(fresh_value("2"), (true, 2));
        let open = [f(3, true, true, 0), f(5, true, false, OPEN_TEX)];
        let at = |level| decide(&open, narrowed(SITE_OBJECT_TEXTURES, CLASS_TEXTURE, level)).unwrap().exact;
        assert_eq!((at(0), at(1), at(2)), (5, 5, 3));
        let unknown = [f(5, false, false, 0)];
        assert_eq!(decide(&unknown, narrowed(SITE_OBJECT_TEXTURES, CLASS_TEXTURE, 2)).unwrap().exact, 5);
        for kind in (0..SITES).filter(|&k| k != SITE_OBJECT_TEXTURES) {
            assert_eq!(narrowed(kind, CLASS_REGISTRY, 2), CLASS_REGISTRY);
        }
    }

    /// The bits of a program: not known views or heap entries open every class; reads by address
    /// open buffers only; views alone mark views only. Must fail: a closed program with no views
    /// and nothing by address has no bit.
    #[test]
    fn reach_bits_of_programs() {
        let closed = Program { views_named: Some(true), ..Program::default() };
        assert_eq!(reach_bits(closed), 0);
        assert_eq!(reach_bits(Program { views: true, ..closed }), VIEWS);
        assert_eq!(reach_bits(Program { by_address: true, ..closed }), OPEN_BUF);
        assert_eq!(reach_bits(Program { heap_entry: true, ..closed }), REACH);
        assert_eq!(reach_bits(Program { views_named: None, ..closed }), REACH, "not known yet: open");
        assert_eq!(reach_bits(Program { views_named: Some(false), ..closed }), REACH);
    }

    /// The copy backs: only a flight that may pick a texture untracked (or whose `Touch` is not
    /// known) holds the layout change; a submission without OPEN_TEX does not wait for a
    /// flight's copy back. Must fail: a flight with OPEN_BUF or VIEWS only is no hazard here.
    #[test]
    fn copy_back_waits_only_for_flights_that_may_pick_textures() {
        assert_eq!(untold_exact(&[]), 0);
        assert_eq!(untold_exact(&[(3, true, OPEN_BUF | VIEWS), (5, true, 0)]), 0);
        assert_eq!(untold_exact(&[(3, true, OPEN_TEX), (5, true, VIEWS)]), 3);
        assert_eq!(untold_exact(&[(3, true, OPEN_TEX), (5, false, 0)]), 5);
        assert!(bracketed_reaches(OPEN_TEX | VIEWS));
        assert!(!bracketed_reaches(OPEN_BUF | VIEWS));
    }

    /// The sends' log: a compute submission goes behind the newest value whose sends it may
    /// touch, above its floor, never above stock; values dropped from the log bind everyone.
    /// Must fail: a submission that reads a copy an older value's sends wrote waits for that
    /// value, not the newest (planted: the newest wrote only textures it does not reach).
    #[test]
    fn compute_lists_wait_for_the_sends_they_may_read() {
        use std::collections::VecDeque;
        let given: VecDeque<(u64, Written)> = VecDeque::from([
            (4, Written { copies: vec![7], ..Written::default() }),
            (6, Written { textures: vec![9], ..Written::default() }),
            (8, Written { registry: true, ..Written::default() }),
        ]);
        let reads_7 = |w: &Written| w.meets(0, |_| false, |k| k == 7);
        assert_eq!(sends_need_in(&given, 0, 8, 0, reads_7), 4);
        // Above the floor only.
        assert_eq!(sends_need_in(&given, 0, 8, 4, reads_7), 0);
        // Views of the heap: the registry's textures at 8.
        assert_eq!(sends_need_in(&given, 0, 8, 0, |w| w.meets(VIEWS, |_| false, |_| false)), 8);
        // OPEN_TEX: the registry (8) and the texture (6): the newest.
        assert_eq!(sends_need_in(&given, 0, 8, 0, |w| w.meets(OPEN_TEX, |_| false, |_| false)), 8);
        // Names texture 9 only: 6.
        assert_eq!(sends_need_in(&given, 0, 8, 0, |w| w.meets(0, |k| k == 9, |_| false)), 6);
        // Nothing met: no wait; a dropped value binds.
        assert_eq!(sends_need_in(&given, 0, 8, 0, |w| w.meets(0, |_| false, |_| false)), 0);
        assert_eq!(sends_need_in(&given, 5, 8, 0, |w| w.meets(0, |_| false, |_| false)), 5);
        // Never above stock.
        assert_eq!(sends_need_in(&given, 0, 6, 0, |w| w.meets(VIEWS, |_| false, |_| false)), 6);
        // Tile mappings: anything.
        let all: VecDeque<(u64, Written)> = VecDeque::from([(3, Written { all: true, ..Written::default() })]);
        assert_eq!(sends_need_in(&all, 0, 3, 0, |w| w.meets(0, |_| false, |_| false)), 3);
    }

    /// The switch: off unless asked; the value a wait goes to is the stock one off and the exact
    /// one on.
    #[test]
    fn the_switch_picks_the_value() {
        let d = Decision { stock: 9, exact: 4, class: OLDER };
        let prev = TEST_EXACT.get();
        TEST_EXACT.set(Some(false));
        assert_eq!(value(&d), 9);
        TEST_EXACT.set(Some(true));
        assert_eq!(value(&d), 4);
        TEST_EXACT.set(prev);
        if std::env::var_os("LARP_LAYER_WAIT_EXACT").is_none() {
            TEST_EXACT.set(None);
            assert!(!exact(), "unset reads as off");
            TEST_EXACT.set(prev);
        }
    }
}
