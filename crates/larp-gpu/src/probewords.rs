//! RT-CYCLE (`LARP_PROBE_WORDS=1`): the constant words the title's screen-probe and irradiance-cache
//! programs read, as the card has them, read back and logged; and who writes the screen probes'
//! block.
//!
//! The screen-probe programs hash a frame word (constant view +0x28) into their probes' places and
//! rays. Whether it comes back every 32 frames decides where the indirect light's 32-frame cycle
//! comes from. The first form of this probe read title memory, and found one value for a whole run
//! (896): title memory is not what the card reads where the block's bytes are the card's own
//! (`crate::regions::owned`, written by `crate::list` `copy_owned` or by shaders). So now:
//!
//! - At a target program's bind (`draw.rs` `stage_lists`) the constants are copied on the card from
//!   where the bind's shader reads them (`own_constants`), where the list stands, and that copy goes
//!   back into a mapped record. The line says both what the card had and what title memory had, and
//!   by which route the shader reads the block.
//! - Writes of the block by the title's GPU copies ([`copied`], with the word at the copy's source)
//!   and by shaders ([`written`], with the program) are logged as they are recorded.
//! - `LARP_PROBE_FRAME_WORD` changes the same copy (`crate::frameword`), and the record holds the
//!   word again after the change: what the shader found.
//!
//! Lines: one per program per present, in the first 64 presents of every 256, so a run of any length
//! has stretches of 64 consecutive frames to read the counter from. A record is read
//! [`READ_AFTER`] presents later; one the card has not written by [`GIVE_UP`] is said, never shown
//! as a value.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::CardBack;

/// The console user-data dword that names the table all the targets' entries below are of (their
/// listings load the views from `{s5, 0}`; the natives' `t1Base` is the same dword, `ud[1].y`).
pub(crate) const TABLE_DWORD: u32 = 5;

/// The switch: `1` / `on` logs; anything else (unset included) is off.
pub(crate) const SWITCH: &str = "LARP_PROBE_WORDS";

/// How a word is shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Show {
    Hex,
    Float,
}

/// A program whose constant words are logged: its hash, a short name, the table entry holding
/// the constant view (console bytes `entry * 32`), and the byte offsets read from that view.
struct Target {
    hash: &'static str,
    name: &'static str,
    entry: u32,
    words: &'static [(u32, Show)],
}

/// ActivateProbes: `s_load_dwordx4` of the view at table +0x100 (0x2c), the frame word +0x28
/// (0x98; bits 0 and 1 move the probe grid, the whole word is hashed into the probe's pixel).
/// ActivateRays and EvaluateRayRequests: the view at table +0x200, +0x28 hashed (24 bits) into the
/// rays; +0x144 bit 0 a flag. FinalGather 0_1_1_0 (native 2dc364df: `table_word_at(t1Base, 576)`):
/// +0x28 `& 7` the blue-noise layer, +0x144 bit 0. GatherVBuffer_WithFar (b58eb3ca: `slot_5_512`
/// +192): three floats subtracted from the cell before its ray seed is hashed. The screen probes'
/// temporal resolve (native 34fb51b8: `table_word_at(t1Base, 896)` +132, +136): the two caps of
/// the history count (`maxHistA`, `maxHistB`). The bent cones' tile pass and the bent cones
/// (`s_load_dwordx4` of the views at table +0x60 (0x3c) and +0x120 (0x2c)): what makes the tiles
/// that weigh that history (`crate::probehistory`).
const TARGETS: [Target; 9] = [
    Target { hash: "b538852f58c99307", name: "ActivateProbes", entry: 0x100 / 32, words: &[(0x28, Show::Hex), (0x144, Show::Hex)] },
    Target { hash: "39f0e9aeb156a61c", name: "ActivateRays", entry: 0x200 / 32, words: &[(0x28, Show::Hex), (0x144, Show::Hex)] },
    Target {
        hash: "cb6adcc6da2613ff",
        name: "EvaluateRayRequests",
        entry: 0x200 / 32,
        words: &[(0x28, Show::Hex), (0x144, Show::Hex)],
    },
    Target { hash: "2dc364df5d3278b8", name: "FinalGather_0_1_1_0", entry: 576 / 32, words: &[(0x28, Show::Hex), (0x144, Show::Hex)] },
    Target {
        hash: "b58eb3ca6ee46427",
        name: "IC_GatherVBuffer_WithFar",
        entry: 512 / 32,
        words: &[(0xc0, Show::Float), (0xc4, Show::Float), (0xc8, Show::Float)],
    },
    Target { hash: "34fb51b8a0312e82", name: "ScreenProbes_TemporalResolve", entry: 896 / 32, words: RESOLVE_WORDS },
    // RT-SHIMMER-2 (`crate::noiselayer`): the other final gather that runs (native 940c2635:
    // `table_word_at(t1Base, 576)`, +0x28 `& 7` the blue-noise layer), and the bent-cone ambient
    // occlusion (its listing: the view at table +0x120, +0x28 `& 7` the blue-noise layer).
    Target { hash: "940c2635dc1312f4", name: "FinalGather_1_1_1_0", entry: 576 / 32, words: &[(0x28, Show::Hex), (0x144, Show::Hex)] },
    Target { hash: "117143a278e9a631", name: "BentConesCheckerboard", entry: 0x120 / 32, words: TILE_WORDS },
    Target { hash: "3811b0734e389cd6", name: "BentCones_DisocclusionDilate", entry: 0x60 / 32, words: TILE_WORDS },
];

fn parse(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

/// Whether the switch is on (read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var(SWITCH).ok().as_deref());
        if on {
            tracing::info!(
                "{SWITCH}=1: the screen-probe and irradiance-cache programs' constant words are read back from the \
                 card and logged (presents 0-63 of every 256)"
            );
        }
        on
    })
}

/// The target a program hash names, if any.
fn target_index(hash: &str) -> Option<usize> {
    TARGETS.iter().position(|t| t.hash == hash)
}

/// Whether a present's lines are logged.
fn window(present: u64) -> bool {
    present % 256 < 64
}

/// The resolve's render size, which tells a block with the title's values from one without, its
/// frame word's place in the probes' block, the two caps of the history count, and what weighs the
/// history: depth (+0x7c, +0x108, +0x10c) and normal (+0x8c) rejection, the roughness ramp (+0xb8,
/// +0xbc), whether occlusion and roughness do (+0xdc: `crate::probehistory`), the smooth materials'
/// (+0x190, +0x194), the scale of it all (+0x1e8) and the roughness term's slope (+0x208).
const RESOLVE_WORDS: &[(u32, Show)] = &[
    (0x10, Show::Float),
    (0x14, Show::Float),
    (0x28, Show::Hex),
    (0x84, Show::Hex),
    (0x88, Show::Hex),
    (0x7c, Show::Float),
    (0x108, Show::Float),
    (0x10c, Show::Float),
    (0x8c, Show::Float),
    (0xb8, Show::Float),
    (0xbc, Show::Float),
    (0xdc, Show::Float),
    (0x190, Show::Float),
    (0x194, Show::Float),
    (0x1e8, Show::Float),
    (0x208, Show::Float),
];

/// The bent cones' frame word, their two thresholds of a changed visibility (+0xb8, +0xbc), the weight
/// of the occlusion (+0xdc), and of the tile pass the size in tiles (+0x200, +0x204) and the weight of
/// its last step (+0x20c).
const TILE_WORDS: &[(u32, Show)] = &[
    (0x28, Show::Hex),
    (0xb8, Show::Float),
    (0xbc, Show::Float),
    (0xdc, Show::Float),
    (0x200, Show::Float),
    (0x204, Show::Float),
    (0x208, Show::Float),
    (0x20c, Show::Float),
];

/// The entry of target `target`'s view in its table.
pub(crate) fn entry(target: usize) -> u32 {
    TARGETS[target].entry
}

/// Whether target `target` is one of the three programs that hash the frame word into the screen
/// probes' places and rays (`crate::frameword` changes it for them alone).
pub(crate) fn hashes_frame(target: usize) -> bool {
    target < FRAME_TARGETS
}

/// The target that resolves the probes' light over time (`crate::probehistory` changes it for it
/// alone).
const RESOLVE: usize = 5;

/// The targets that gather the probes' light for each pixel, and the one that makes the ambient
/// occlusion (`crate::noiselayer` changes their blue-noise layer).
const GATHERS: [usize; 2] = [3, 6];
const OCCLUSION: usize = 7;
/// The target that makes the tiles that weigh that history (`crate::probehistory` too).
const TILES: usize = 8;

/// Whether any switch looks at the targets' binds.
pub(crate) fn wanted() -> bool {
    on() || crate::frameword::on() || crate::probehistory::on() || crate::noiselayer::on()
}

/// The watch of the switch that changes target `target`'s constants.
pub(crate) fn watch(target: usize) -> &'static crate::frameword::Watch {
    match target {
        RESOLVE => &crate::probehistory::WATCH,
        OCCLUSION => &crate::noiselayer::AO.watch,
        t if GATHERS.contains(&t) => &crate::noiselayer::GATHER.watch,
        TILES => &crate::probehistory::TILES_WATCH,
        _ => &crate::frameword::WATCH,
    }
}

/// The first targets: the programs [`hashes_frame`] names, ActivateProbes first of them in a frame.
const FRAME_TARGETS: usize = 3;

/// The (target, present) last recorded for the log.
static LOGGED: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());

/// The target of each compute stage looked at, by the address of its pipeline and translation.
static STAGES: Mutex<Option<crate::host::FastMap<(usize, usize), Option<usize>>>> = Mutex::new(None);

/// The target of a stage (`pipeline`, the address of its translation), its program's hash asked
/// of `hash` at the first look, and again for a target: an address used a second time never
/// makes a target of another program.
pub(crate) fn target_of(pipeline: usize, translated: usize, hash: impl Fn() -> Option<String>) -> Option<usize> {
    let mut stages = STAGES.lock().unwrap_or_else(|e| e.into_inner());
    let t = *stages
        .get_or_insert_with(Default::default)
        .entry((pipeline, translated))
        .or_insert_with(|| hash().and_then(|h| target_index(&h)));
    t.filter(|&t| hash().is_some_and(|h| h == TARGETS[t].hash))
}

/// Whether target `target` is to be logged at `present`, and if so it is marked logged.
fn first_this_present(logged: &mut Vec<(usize, u64)>, target: usize, present: u64) -> bool {
    match logged.iter_mut().find(|(t, _)| *t == target) {
        Some((_, p)) if *p == present => false,
        Some((_, p)) => {
            *p = present;
            true
        }
        None => {
            logged.push((target, present));
            true
        }
    }
}

/// The words of a line, from the view's bytes `read` at each offset (none: not readable or past
/// the view's size).
fn words_text(words: &[(u32, Show)], read: impl Fn(u32) -> Option<u32>) -> String {
    let mut out = String::new();
    for &(at, show) in words {
        if !out.is_empty() {
            out.push(' ');
        }
        match (read(at), show) {
            (Some(w), Show::Hex) => out.push_str(&format!("+{at:#x}={w:#010x} ({w})")),
            (Some(w), Show::Float) => out.push_str(&format!("+{at:#x}={:?} ({w:#010x})", f32::from_bits(w))),
            (None, _) => out.push_str(&format!("+{at:#x}=?")),
        }
    }
    out
}

/// Presents after which a record is read: the card has run its list by then, or the record's tag is
/// not its own yet and it is looked at again.
const READ_AFTER: u64 = 8;

/// Presents after which a record the card never wrote is given up (and said).
const GIVE_UP: u64 = 120;

/// The records: this many of this many bytes, used round and round. A present takes at most one a
/// target for the log and one a probe program for `crate::frameword`, read within [`GIVE_UP`]
/// presents, so none is used again while pending; a tag is never used twice.
const RECORDS: u64 = 2048;
const RECORD_BYTES: u64 = 2048;

struct Records {
    buffer: ID3D12Resource,
    data: usize,
}
// SAFETY: the mapping is read only through volatile reads.
unsafe impl Send for Records {}
unsafe impl Sync for Records {}

fn records() -> Option<&'static Records> {
    static MADE: OnceLock<Option<Records>> = OnceLock::new();
    MADE.get_or_init(|| {
        let (buffer, data) =
            crate::host::host()?.shared_buffer(crate::hostmem::Pool::Diagnostics, RECORDS * RECORD_BYTES)?;
        // SAFETY: the mapping is the buffer's whole size; nothing ran with it yet.
        unsafe { std::ptr::write_bytes(data, 0, (RECORDS * RECORD_BYTES) as usize) };
        Some(Records { buffer, data: data as usize })
    })
    .as_ref()
}

/// What is to be done with a target's constants at a bind.
pub(crate) struct Want {
    /// They are read back, for the log.
    log: bool,
    /// They are read back, for `crate::frameword` to see its change there.
    confirm: bool,
    change: Option<crate::frameword::Change>,
}

/// A record on its way.
struct Pending {
    tag: u32,
    present: u64,
    target: usize,
    address: u64,
    size: u32,
    from: &'static str,
    log: bool,
    change: Option<crate::frameword::Change>,
}

static PENDING: Mutex<VecDeque<Pending>> = Mutex::new(VecDeque::new());
static TAGS: AtomicU64 = AtomicU64::new(0);

/// What a bind of target `target` is to do with its constants, `size` bytes at title address
/// `address`; none: nothing, and the bind is as without the switches.
pub(crate) fn want(target: usize, address: u64, size: u32) -> Option<Want> {
    if address == 0 || size < crate::frameword::AT + 4 {
        return None;
    }
    let present = crate::queue::presented();
    if on() && hashes_frame(target) && BLOCK[0].load(Relaxed) != address {
        BLOCK[1].store(u64::from(size), Relaxed);
        BLOCK[0].store(address, Relaxed);
    }
    let log = on()
        && window(present)
        && first_this_present(&mut LOGGED.lock().unwrap_or_else(|e| e.into_inner()), target, present);
    let frame = crate::frameword::frame(target == 0, present);
    let change = match target {
        RESOLVE => crate::probehistory::change(crate::probehistory::Part::Resolve, frame, present),
        TILES => crate::probehistory::change(crate::probehistory::Part::Tiles, frame, present),
        _ if hashes_frame(target) => crate::frameword::change(frame, present),
        OCCLUSION => crate::noiselayer::AO.change(frame, present),
        t if GATHERS.contains(&t) => crate::noiselayer::GATHER.change(frame, present),
        _ => None,
    }
    .filter(|c| c.word() + 4 <= size);
    let confirm = change.is_some() && watch(target).unconfirmed(target, present);
    (log || change.is_some()).then_some(Want { log, confirm, change })
}

/// Records on `list` what `want` says of target `target`'s constants, `view` (title address and
/// size), of which the copy on the card is at `copy` (buffer, byte, and where it was taken from).
/// Whether the copy was changed, so the bind is to read it.
pub(crate) fn record(
    list: &crate::host::HostList,
    target: usize,
    view: (u64, u32),
    copy: (&ID3D12Resource, u64, &'static str),
    want: Want,
) -> bool {
    let ((address, size), (buffer, offset, from)) = (view, copy);
    let len = u64::from(size);
    let fits = CardBack::BLOCK + len <= RECORD_BYTES;
    let tag = (TAGS.fetch_add(1, Relaxed) as u32).wrapping_add(1);
    let back = records().filter(|_| (want.log || want.confirm) && fits).map(|r| CardBack {
        buffer: &r.buffer,
        at: u64::from(tag) % RECORDS * RECORD_BYTES,
        tag,
        word: u64::from(want.change.map_or(crate::frameword::AT, |c| c.word())),
    });
    let change = want.change.as_ref().map(|c| (u64::from(c.at), c.bytes()));
    let done = list.card_constants_edit(buffer, offset, len, change, back.as_ref());
    if done && back.is_some() {
        PENDING.lock().unwrap_or_else(|e| e.into_inner()).push_back(Pending {
            tag,
            present: crate::queue::presented(),
            target,
            address,
            size,
            from,
            log: want.log,
            change: want.change,
        });
    }
    done && change.is_some()
}

thread_local! {
    /// The program of the compute bind this thread is making (for [`written`]).
    static BINDING: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// A compute stage's tables are about to be bound. Once a present, the records that landed are read.
pub(crate) fn binding(hash: impl FnOnce() -> Option<String>) {
    static READ: AtomicU64 = AtomicU64::new(u64::MAX);
    let present = crate::queue::presented();
    if READ.swap(present, Relaxed) != present {
        read_records(present);
        if crate::frameword::on() {
            crate::frameword::WATCH.tick(present);
        }
        if crate::probehistory::on() {
            crate::probehistory::tick(present);
        }
        for layer in [&crate::noiselayer::GATHER, &crate::noiselayer::AO] {
            if layer.on() {
                layer.watch.tick(present);
            }
        }
        unwritten(present);
    }
    if on() {
        BINDING.with_borrow_mut(|b| *b = hash().unwrap_or_default());
    }
}

/// The dword at `at` of a record's bytes.
fn dword(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn read_records(present: u64) {
    let Some(records) = records() else { return };
    loop {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let Some(p) = pending.front().filter(|p| p.present + READ_AFTER <= present) else { return };
        let base = records.data + (u64::from(p.tag) % RECORDS * RECORD_BYTES) as usize;
        // SAFETY: a record inside the mapping.
        let read = |i: usize| unsafe { std::ptr::read_volatile((base + i) as *const u8) };
        let bytes: Vec<u8> = (0..RECORD_BYTES as usize).map(read).collect();
        let landed = dword(&bytes, 0) == Some(p.tag);
        if !landed && p.present + GIVE_UP > present {
            return;
        }
        let p = pending.pop_front().expect("the front");
        drop(pending);
        let t = &TARGETS[p.target];
        if !landed {
            tracing::warn!(
                "probe words: present {} {} ({}): its record was never written by the card",
                p.present,
                t.name,
                &t.hash[..8]
            );
            continue;
        }
        let block = &bytes[CardBack::BLOCK as usize..];
        let card = |at: u32| (at + 4 <= p.size).then(|| dword(block, at as usize)).flatten();
        let after = dword(&bytes, CardBack::AFTER as usize).unwrap_or(0);
        let word = p.change.map_or(crate::frameword::AT, |c| c.word());
        if let Some(change) = &p.change {
            watch(p.target).landed(t.name, p.present, card(word).unwrap_or(0), after, change);
        }
        if p.log {
            let title = |at: u32| {
                let mut b = [0u8; 4];
                (at + 4 <= p.size && crate::host::read_title((p.address + u64::from(at)) as *const u8, &mut b))
                    .then(|| u32::from_le_bytes(b))
            };
            tracing::info!(
                "probe words: present {} {} ({}) view {:#x} size {}, read from {}: card {} | title memory now {} | \
                 the copy after any change +{:#x}={after:#010x}",
                p.present,
                t.name,
                &t.hash[..8],
                p.address,
                p.size,
                p.from,
                words_text(t.words, card),
                words_text(t.words, title),
                word,
            );
        }
    }
}

/// The block the screen-probe programs read: its title address (0: none bound yet) and size.
static BLOCK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Writes of it seen.
static WRITES: AtomicU64 = AtomicU64::new(0);

/// The writers said: their names, with how often each was said and the present it was said last.
static WRITERS: Mutex<Vec<(String, u32, u64)>> = Mutex::new(Vec::new());

/// Whether `[at, at + len)` meets the block.
fn meets(block: (u64, u64), at: u64, len: u64) -> bool {
    block.0 != 0 && len != 0 && at < block.0 + block.1 && block.0 < at.saturating_add(len)
}

fn block() -> (u64, u64) {
    (BLOCK[0].load(Relaxed), BLOCK[1].load(Relaxed))
}

/// Whether writer `name` is to be said now: its first 4 writes, then one a present in the window.
fn say(writers: &mut Vec<(String, u32, u64)>, name: &str, present: u64) -> bool {
    match writers.iter_mut().find(|w| w.0 == name) {
        Some(w) => {
            let said = w.1 < 4 || (window(present) && w.2 != present);
            if said {
                (w.1, w.2) = (w.1 + 1, present);
            }
            said
        }
        None => {
            writers.push((name.to_owned(), 1, present));
            true
        }
    }
}

/// The title records a copy on the GPU of `len` bytes from `src` to `dst` (`crate::list`).
pub(crate) fn copied(dst: u64, src: u64, len: u64) {
    let b = block();
    if !meets(b, dst, len) {
        return;
    }
    WRITES.fetch_add(1, Relaxed);
    let present = crate::queue::presented();
    if !say(&mut WRITERS.lock().unwrap_or_else(|e| e.into_inner()), "copy", present) {
        return;
    }
    let word = b.0 + u64::from(crate::frameword::AT);
    let owned = |at: u64| crate::regions::owned(at as usize, len as usize);
    let source = (dst <= word && word + 4 <= dst + len).then(|| src + (word - dst)).and_then(|at| {
        let mut w = [0u8; 4];
        crate::host::read_title(at as *const u8, &mut w).then(|| u32::from_le_bytes(w))
    });
    tracing::info!(
        "probe words: present {present} the block {:#x} is written by a copy of {len} bytes {src:#x} -> {dst:#x} (the \
         card's own memory: source {}, destination {}; fed heap: source {}); the word at the source, in title memory \
         as recorded: {source:x?}",
        b.0,
        owned(src),
        owned(dst),
        crate::heapfeed::holds(src, len),
    );
}

/// Shaders are declared to write `[address, address + len)` (`crate::shadow` `gpu_writes`; a copy
/// on the card declares its destination there too, which [`copied`] says).
#[track_caller]
pub(crate) fn written(address: u64, len: u64) {
    let b = block();
    if !meets(b, address, len) {
        return;
    }
    let at = std::panic::Location::caller();
    if !at.file().ends_with("draw.rs") {
        return;
    }
    WRITES.fetch_add(1, Relaxed);
    let present = crate::queue::presented();
    let program = BINDING.with_borrow(Clone::clone);
    if say(&mut WRITERS.lock().unwrap_or_else(|e| e.into_inner()), &program, present) {
        tracing::info!(
            "probe words: present {present} the block {:#x} may be written by a shader: the last compute program bound \
             on this thread is {program} (a view of {len} bytes at {address:#x}, {}:{})",
            b.0,
            at.file(),
            at.line()
        );
    }
}

/// Says once that the block was bound for 600 presents with no write of it seen.
fn unwritten(present: u64) {
    static SINCE: AtomicU64 = AtomicU64::new(0);
    static SAID: std::sync::Once = std::sync::Once::new();
    if block().0 == 0 || WRITES.load(Relaxed) != 0 || SAID.is_completed() {
        return;
    }
    let since = SINCE.load(Relaxed);
    if since == 0 {
        SINCE.store(present.max(1), Relaxed);
    } else if present.saturating_sub(since) >= 600 {
        SAID.call_once(|| {
            tracing::warn!(
                "probe words: the block {:#x} was written by no copy and no shader the layer saw in 600 presents",
                block().0
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_values() {
        assert!(parse(Some("1")));
        assert!(parse(Some(" on ")));
        for off in [None, Some(""), Some("0"), Some("off"), Some("yes"), Some("2")] {
            assert!(!parse(off), "{off:?}");
        }
    }

    /// The frame word's programs are the three that hash it, and no other target.
    #[test]
    fn the_three_probe_programs_hash_the_frame() {
        let of = |hash: &str| hashes_frame(target_index(hash).unwrap());
        for hash in ["b538852f58c99307", "39f0e9aeb156a61c", "cb6adcc6da2613ff"] {
            assert!(of(hash), "{hash}");
        }
        for other in ["2dc364df5d3278b8", "b58eb3ca6ee46427", "34fb51b8a0312e82", "3811b0734e389cd6", "117143a278e9a631"] {
            assert!(!of(other), "{other}");
        }
        assert_eq!(target_index("b538852f58c99307"), Some(0), "the first in a frame counts the frames");
        assert_eq!(target_index("34fb51b8a0312e82"), Some(RESOLVE));
        assert!(std::ptr::eq(watch(RESOLVE), &crate::probehistory::WATCH));
        assert_eq!(target_index("3811b0734e389cd6"), Some(TILES));
        assert!(std::ptr::eq(watch(TILES), &crate::probehistory::TILES_WATCH));
        assert!((0..FRAME_TARGETS).all(|t| std::ptr::eq(watch(t), &crate::frameword::WATCH)));
        assert_eq!(GATHERS.map(|t| TARGETS[t].hash), ["2dc364df5d3278b8", "940c2635dc1312f4"]);
        assert_eq!(TARGETS[OCCLUSION].hash, "117143a278e9a631");
        for t in GATHERS.into_iter().chain([OCCLUSION]) {
            assert_eq!(TARGETS[t].words[0].0, crate::noiselayer::AT, "{}", TARGETS[t].name);
            assert!(!hashes_frame(t) && t != RESOLVE);
        }
        assert!(GATHERS.iter().all(|&t| std::ptr::eq(watch(t), &crate::noiselayer::GATHER.watch) && TARGETS[t].entry == 576 / 32));
        assert!(std::ptr::eq(watch(OCCLUSION), &crate::noiselayer::AO.watch));
        assert!(std::ptr::eq(watch(4), &crate::frameword::WATCH), "a target no switch changes is never asked");
        for t in &TARGETS[..FRAME_TARGETS] {
            assert_eq!(t.words[0].0, crate::frameword::AT, "{}", t.name);
        }
    }

    #[test]
    fn a_write_of_the_block_is_one_that_meets_it() {
        let b = (0x1000, 544);
        assert!(meets(b, 0x1000, 544) && meets(b, 0xf00, 0x101) && meets(b, 0x1000 + 543, 1));
        // Negative controls: beside it, of no bytes, and with no block known.
        assert!(!meets(b, 0xf00, 0x100) && !meets(b, 0x1000 + 544, 64) && !meets(b, 0x1000, 0));
        assert!(!meets((0, 544), 0, 64));
    }

    #[test]
    fn a_writer_is_said_four_times_then_in_the_window() {
        let mut w = Vec::new();
        assert_eq!((0..10).filter(|_| say(&mut w, "copy", 100)).count(), 4);
        assert!(!say(&mut w, "copy", 101), "outside the window");
        assert!(say(&mut w, "copy", 256) && !say(&mut w, "copy", 256) && say(&mut w, "copy", 257));
        assert!(say(&mut w, "another", 101));
    }

    /// A stage's answer is kept, and a kept target whose address holds another program now is none.
    #[test]
    fn a_stage_is_its_program() {
        let name = |h: &str| { let h = h.to_owned(); move || Some(h.clone()) };
        assert_eq!(target_of(usize::MAX, 1, name("39f0e9aeb156a61c")), Some(1));
        assert_eq!(target_of(usize::MAX, 1, name("39f0e9aeb156a61c")), Some(1));
        assert_eq!(target_of(usize::MAX, 1, name("ffffffffffffffff")), None);
        assert_eq!(target_of(usize::MAX, 2, name("ffffffffffffffff")), None);
        assert_eq!(target_of(usize::MAX, 3, || None), None);
    }

    /// The entries are the console bytes the listings load the views from; a planted entry off by
    /// one record is caught.
    #[test]
    fn entries_are_the_listings_bytes() {
        let bytes = |hash: &str| TARGETS[target_index(hash).unwrap()].entry * 32;
        let expect = [
            ("b538852f58c99307", 0x100),
            ("39f0e9aeb156a61c", 0x200),
            ("cb6adcc6da2613ff", 0x200),
            ("2dc364df5d3278b8", 576),
            ("b58eb3ca6ee46427", 512),
            ("34fb51b8a0312e82", 896),
            ("940c2635dc1312f4", 576),
            ("3811b0734e389cd6", 0x60),
            ("117143a278e9a631", 0x120),
        ];
        for (hash, at) in expect {
            assert_eq!(bytes(hash), at, "{hash}");
        }
        // Negative control: a target planted one record off is told apart.
        let planted = Target { hash: "b538852f58c99307", name: "planted", entry: 0x100 / 32 + 1, words: &[] };
        assert_ne!(planted.entry * 32, 0x100);
        assert_eq!(target_index("0000000000000000"), None);
        assert_eq!(TARGETS.len(), expect.len());
    }

    #[test]
    fn window_is_64_of_256() {
        assert!(window(0) && window(63) && window(256) && window(256 + 63));
        assert!(!window(64) && !window(255) && !window(256 + 64));
        assert_eq!((0..1024).filter(|&p| window(p)).count(), 256);
    }

    #[test]
    fn one_record_per_target_and_present() {
        let mut logged = Vec::new();
        assert!(first_this_present(&mut logged, 0, 5));
        assert!(!first_this_present(&mut logged, 0, 5));
        assert!(first_this_present(&mut logged, 1, 5));
        assert!(first_this_present(&mut logged, 0, 6));
        assert!(!first_this_present(&mut logged, 0, 6));
    }

    /// Records are not used again while one may be pending.
    #[test]
    fn records_outlast_their_wait() {
        assert!(RECORDS > GIVE_UP * (TARGETS.len() + FRAME_TARGETS + 1 + GATHERS.len() + 1) as u64);
        assert_eq!(dword(&[1, 0, 0, 0, 2, 0, 0, 0], 4), Some(2));
        assert_eq!(dword(&[1, 0, 0], 0), None);
    }

    #[test]
    fn words_are_shown_as_read() {
        let words = [(0x28, Show::Hex), (0xc0, Show::Float), (0x200, Show::Hex)];
        let text = words_text(&words, |at| match at {
            0x28 => Some(37),
            0xc0 => Some(1.5f32.to_bits()),
            _ => None,
        });
        assert_eq!(text, "+0x28=0x00000025 (37) +0xc0=1.5 (0x3fc00000) +0x200=?");
        // Negative control: another value reads otherwise.
        assert_ne!(words_text(&words[..1], |_| Some(36)), "+0x28=0x00000025 (37)");
    }

    /// On the card: the copy a bind is given is changed and read back; another bind's copy of the
    /// same view in the same list, taken before or after the change, keeps the title's bytes.
    #[test]
    #[ignore = "requires a D3D12 device"]
    fn a_change_reaches_its_copy_and_no_other() {
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        use windows::core::Interface;

        const LEN: usize = 544;
        let host = crate::host::host().expect("LARP D3D12 host");
        let pool = crate::hostmem::Pool::Diagnostics;
        let (source, data) = host.shared_buffer(pool, 4096).unwrap();
        let (back, landed) = host.shared_buffer(pool, 3 * RECORD_BYTES).unwrap();
        // The title's bytes, off 256 bytes as the block is.
        let title: Vec<u8> = (0..LEN).map(|i| (i * 7 + 3) as u8).collect();
        // SAFETY: both mappings are larger than what is written.
        unsafe {
            std::ptr::copy_nonoverlapping(title.as_ptr(), data.add(128), LEN);
            std::ptr::write_bytes(landed, 0, 3 * RECORD_BYTES as usize);
        }
        let list = host.new_list().unwrap();
        let copy = || list.card_constants_of(&source, 128, None, LEN as u64, LEN as u64).unwrap();
        let (before, own) = (copy(), copy());
        let record = |i: u64| CardBack { buffer: &back, at: i * RECORD_BYTES, tag: 70 + i as u32, word: 0x28 };
        let new = [0x5a, 0xa5];
        assert!(list.card_constants_edit(&own.0, own.1, LEN as u64, Some((0x29, &new)), Some(&record(0))));
        let after = copy();
        assert!(list.card_constants_edit(&before.0, before.1, LEN as u64, None, Some(&record(1))));
        assert!(list.card_constants_edit(&after.0, after.1, LEN as u64, None, Some(&record(2))));
        // Refused: a change past the view.
        assert!(!list.card_constants_edit(&own.0, own.1, LEN as u64, Some((LEN as u64 - 1, &new)), None));
        list.close();
        // SAFETY: a closed list; it and its buffers live through the wait.
        unsafe {
            let queue: ID3D12CommandQueue = host
                .device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap();
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            queue.ExecuteCommandLists(&[Some(list.list.cast().unwrap())]);
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            let waited = WaitForSingleObject(event, 10_000);
            CloseHandle(event).unwrap();
            assert_eq!(waited, WAIT_OBJECT_0);
            host.device.GetDeviceRemovedReason().unwrap();
        }
        // SAFETY: the mapping's whole size; the card is done with it.
        let got = unsafe { std::slice::from_raw_parts(landed, 3 * RECORD_BYTES as usize) };
        let word = dword(&title, 0x28).unwrap();
        let changed = (word & 0xff00_00ff) | 0x00a5_5a00;
        assert_ne!(word, changed);
        for (i, want) in [changed, word, word].into_iter().enumerate() {
            let r = &got[i * RECORD_BYTES as usize..];
            assert_eq!(dword(r, 0), Some(70 + i as u32), "record {i} landed");
            assert_eq!(dword(r, CardBack::AFTER as usize), Some(want), "record {i}: the word its shader is given");
            assert_eq!(&r[CardBack::BLOCK as usize..][..LEN], &title[..], "record {i}: the bytes as copied");
        }
    }
}
