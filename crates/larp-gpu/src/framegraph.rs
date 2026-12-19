//! FRAME-GRAPH-1 (`LARP_FRAME_GRAPH=1`, default off): a count-only record of
//! the frame's barrier-delimited segments and the resources each touches, for
//! the dependency-graph measurement (`builds\frame-graph\fg.py`). Nothing is
//! reordered, no barrier, list or queue changes: the hooks only copy facts.
//!
//! Off (the default) every hook is one relaxed load of [`ARMED`] and a branch.
//! On, the hooks record only while a sampled frame is armed: every
//! `LARP_FRAME_GRAPH_EVERY` presents (300) one frame is armed a frame ahead
//! (the warm frame, so the lists the sampled frame submits were opened while
//! armed), the next frame is taken, and the stream of host submissions between
//! those two presents is written as one JSON file. Frames with fewer than
//! `LARP_FRAME_GRAPH_MIN_SEGMENTS` (300) recorded barrier calls (menus, loading)
//! are dropped and not counted; `LARP_FRAME_GRAPH_FRAMES` (8) are kept. The
//! folder is `LARP_FRAME_GRAPH_DIR`, else the capture or data folder plus
//! `framegraph`, else `framegraph` in the working folder.
//!
//! What a list records, in order:
//! - barrier calls (each a segment boundary): the title's enhanced groups
//!   (buffer entries by the title memory range they name, texture entries by
//!   the texture's memory range, sync / access / layout), the legacy
//!   `ResourceBarrier` entries, the title's wait sync (a global barrier) and the
//!   layer's own waits; `rec` says whether a host barrier was recorded;
//! - work: draws (by pipeline, the name `LARP_CARD_TIMES` sums under, runs of
//!   one pipeline merged with a count), dispatches (program, groups), the
//!   resources each reads and writes as the draw state resolves them through
//!   its tables and root views (render targets and depth as writes), and
//!   whether that resolution saw everything (no view by memory, no store by
//!   address, every table view found);
//! - copies, clears and resolves by their source and destination resources.
//! A submission adds its lists in queue order with the title memory each list
//! declared its shaders may write; host queue signals and waits keep the
//! cross-queue order.
//!
//! Resources are named by their title memory range `[start, end)`, so placed
//! textures that alias one heap range meet as one resource; one with no memory
//! (an object at a loaded handle) is named by its object, `[object, 0]`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use crate::host::HostList;
use crate::object::This;

/// Whether the switch is on (read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_FRAME_GRAPH"))
}

/// Set only while a sampled frame (or its warm frame) records; never set with
/// the switch off.
static ARMED: AtomicBool = AtomicBool::new(false);

/// Whether the hooks record now: one relaxed load.
#[inline]
pub(crate) fn armed() -> bool {
    ARMED.load(Relaxed)
}

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0).unwrap_or(default)
}

struct Settings {
    every: u64,
    frames: u64,
    min_segments: u64,
}

fn settings() -> &'static Settings {
    static S: OnceLock<Settings> = OnceLock::new();
    S.get_or_init(|| Settings {
        every: number("LARP_FRAME_GRAPH_EVERY", 300).max(3),
        frames: number("LARP_FRAME_GRAPH_FRAMES", 8),
        min_segments: number("LARP_FRAME_GRAPH_MIN_SEGMENTS", 300),
    })
}

/// A resource key: a title memory range, or `(object, 0)`.
pub(crate) type Key = (u64, u64);

/// One barrier entry.
#[derive(Clone, Copy)]
pub(crate) struct Entry {
    /// `B` buffer, `T` texture, `G` global (no resource), `F` unknown group or
    /// value (orders everything), `L` legacy transition, `A` legacy aliasing
    /// (key = after, `other` = before), `U` legacy UAV.
    pub(crate) kind: u8,
    pub(crate) key: Key,
    pub(crate) other: Key,
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    pub(crate) layout: [u32; 2],
    /// First mip (`u32::MAX`: every subresource) and flags (discard).
    pub(crate) sub: u32,
    pub(crate) flags: u32,
}

impl Entry {
    pub(crate) fn global(kind: u8, sync: [u32; 2], access: [u32; 2]) -> Self {
        Entry { kind, key: (0, 0), other: (0, 0), sync, access, layout: [0; 2], sub: u32::MAX, flags: 0 }
    }
}

/// What a draw or dispatch touches as the draw state resolves it.
#[derive(Default)]
pub(crate) struct Access {
    // Retain the immutable program, never a title list or a live descriptor.
    pub(crate) pending: Vec<std::sync::Arc<crate::pipeline::Shader>>,
    pub(crate) reads: Vec<Key>,
    pub(crate) writes: Vec<Key>,
    /// Every read view resolved and no view picked by memory.
    pub(crate) reads_complete: bool,
    /// Every write view resolved, no store by address, no view by memory.
    pub(crate) writes_complete: bool,
    /// The pipeline's stores (any store at all).
    pub(crate) stores: bool,
    /// A dispatch's threads per group (the console's `numthreads`; 0: not known).
    pub(crate) threads: u64,
    /// Why something is not named, [`why`]'s bits (`"y"` in the file).
    pub(crate) why: u32,
}

/// The bits of [`Access::why`]. All but [`why::NULL_ROOT`] make the record incomplete.
pub(crate) mod why {
    /// The bound pipeline is not one of ours.
    pub(crate) const NO_PIPELINE: u32 = 1;
    /// The program stores by address.
    pub(crate) const BY_ADDRESS: u32 = 2;
    /// A root view the program uses was never set, or holds something else.
    pub(crate) const ROOT_UNSET: u32 = 4;
    /// A root view at address 0: it reaches no memory, so nothing is missing.
    pub(crate) const NULL_ROOT: u32 = 8;
    /// A table the program uses was never set.
    pub(crate) const TABLE_UNSET: u32 = 16;
    /// No view the layer knows lies at the table's place.
    pub(crate) const NO_VIEW: u32 = 32;
    /// A view whose resource has no title memory and no object.
    pub(crate) const NO_KEY: u32 = 64;
    /// The program picks a view by what it reads from memory (said by the writer).
    pub(crate) const PICKS: u32 = 128;
}

enum Ev {
    Barrier { src: &'static str, rec: bool, entries: Vec<Entry> },
    Work { what: &'static str, name: String, count: u32, groups: u64, access: Access },
}

#[derive(Default)]
struct ListRec {
    /// Opened (reset, or taken at a cut) while armed: nothing before it missed.
    opened: bool,
    compute: bool,
    evs: Vec<Ev>,
}

enum Item {
    Lists { queue: usize, lists: Vec<(u64, Option<ListRec>, Vec<Key>)> },
    Signal { queue: usize, value: u64 },
    Wait { queue: usize, value: u64 },
}

#[derive(Default, PartialEq, Eq, Clone, Copy)]
enum Phase {
    #[default]
    Idle,
    Warm,
    Capture,
}

#[derive(Default)]
struct Rec {
    phase: Phase,
    frame: u64,
    taken: u64,
    dropped: u64,
    lists: HashMap<u64, ListRec>,
    stream: Vec<Item>,
}

static REC: Mutex<Option<Rec>> = Mutex::new(None);

fn with_rec<R>(f: impl FnOnce(&mut Rec) -> R) -> R {
    let mut g = REC.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Default::default))
}

fn with_list(list: &HostList, f: impl FnOnce(&mut ListRec)) {
    let id = list.id();
    let compute = list.compute();
    with_rec(|r| {
        if r.phase == Phase::Idle {
            return;
        }
        let l = r.lists.entry(id).or_default();
        l.compute = compute;
        f(l);
    });
}

// ---- resource keys ----

/// The title memory range of resource `this` (buffer or texture), else
/// `(this, 0)`.
pub(crate) fn key_of(this: This) -> Key {
    if this.is_null() {
        return (0, 0);
    }
    if let Some((data, size)) = crate::resource::buffer_bytes(this) {
        let start = data as u64;
        return (start, start.saturating_add(size.max(1)));
    }
    if let Some((data, desc)) = crate::resource::texture_memory(this) {
        let size = crate::resource::footprint_size(&desc) as u64;
        if !data.is_null() && size > 0 {
            let start = data as u64;
            return (start, start.saturating_add(size));
        }
    }
    (this as u64, 0)
}

/// A buffer entry's range: `offset`/`size` inside buffer `this` (size 0: to
/// its end).
pub(crate) fn buffer_key(this: This, offset: u64, size: u64) -> Key {
    match crate::resource::buffer_bytes(this) {
        Some((data, len)) => {
            let eff = if size == 0 { len.saturating_sub(offset) } else { size };
            let start = (data as u64).saturating_add(offset);
            (start, start.saturating_add(eff.max(1)))
        }
        None => key_of(this),
    }
}

// ---- hooks ----

/// A host list began recording a title list (reset, or a new part at a cut).
pub(crate) fn opened(list: &HostList) {
    with_list(list, |l| {
        l.opened = true;
        l.evs.clear();
    });
}

/// A barrier call: a segment boundary. `src` names who made it (`title`,
/// `legacy`, `sync`, `layer`); `rec` whether a host barrier was recorded.
pub(crate) fn barrier(list: &HostList, src: &'static str, rec: bool, entries: Vec<Entry>) {
    with_list(list, |l| l.evs.push(Ev::Barrier { src, rec, entries }));
}

/// A draw run, dispatch, copy, clear or resolve. Consecutive draws of one
/// pipeline merge into one run with a count (one `LARP_CARD_TIMES` stretch).
pub(crate) fn work(list: &HostList, what: &'static str, name: &str, groups: u64, access: Access) {
    with_list(list, |l| {
        if let Some(Ev::Work { what: w, name: n, count, groups: g, access: a }) = l.evs.last_mut()
            && *w == what
            && what == "draw"
            && n == name
        {
            *count += 1;
            *g += groups;
            for k in access.reads {
                if !a.reads.contains(&k) {
                    a.reads.push(k);
                }
            }
            for k in access.writes {
                if !a.writes.contains(&k) {
                    a.writes.push(k);
                }
            }
            a.reads_complete &= access.reads_complete;
            a.writes_complete &= access.writes_complete;
            a.stores |= access.stores;
            a.why |= access.why;
            for shader in access.pending {
                if !a.pending.iter().any(|s| std::sync::Arc::ptr_eq(s, &shader)) {
                    a.pending.push(shader);
                }
            }
            return;
        }
        l.evs.push(Ev::Work { what, name: name.to_owned(), count: 1, groups, access });
    });
}

/// A copy (or resolve) from `src` into `dst`.
pub(crate) fn copy(list: &HostList, what: &'static str, dst: Key, src: Key) {
    let access = Access {
        pending: Vec::new(),
        reads: if src == (0, 0) { Vec::new() } else { vec![src] },
        writes: if dst == (0, 0) { Vec::new() } else { vec![dst] },
        reads_complete: true,
        writes_complete: dst != (0, 0),
        stores: true,
        threads: 0,
        why: 0,
    };
    work(list, what, what, 0, access);
}

/// A submission's lists go to host queue `queue`, in order, each with the
/// title memory its shaders declared they may write (`declared`).
pub(crate) fn submitted(queue: usize, runs: &[&HostList], declared: impl Fn(&HostList) -> Vec<Key>) {
    let mut lists = Vec::with_capacity(runs.len());
    for &run in runs {
        lists.push((run.id(), None, declared(run)));
    }
    with_rec(|r| {
        if r.phase == Phase::Idle {
            return;
        }
        for (id, rec, _) in &mut lists {
            *rec = r.lists.remove(id);
        }
        r.stream.push(Item::Lists { queue, lists });
    });
}

/// Host queue `queue` signalled its fence at `value`.
pub(crate) fn signal(queue: usize, value: u64) {
    with_rec(|r| {
        if r.phase != Phase::Idle {
            r.stream.push(Item::Signal { queue, value });
        }
    });
}

/// Host queue `queue` waits for the other queue's fence to reach `value`.
pub(crate) fn wait(queue: usize, value: u64) {
    with_rec(|r| {
        if r.phase != Phase::Idle {
            r.stream.push(Item::Wait { queue, value });
        }
    });
}

/// A title present: advances the sampling (switch on only).
pub(crate) fn presented() {
    if !on() {
        return;
    }
    let s = settings();
    let done = with_rec(|r| {
        r.frame += 1;
        match r.phase {
            Phase::Idle => {
                if r.taken < s.frames && r.frame.is_multiple_of(s.every) {
                    r.lists.clear();
                    r.stream.clear();
                    r.phase = Phase::Warm;
                    ARMED.store(true, Relaxed);
                }
                None
            }
            Phase::Warm => {
                // The lists opened in the warm frame stay; what it submitted goes.
                r.stream.clear();
                r.phase = Phase::Capture;
                None
            }
            Phase::Capture => {
                ARMED.store(false, Relaxed);
                r.phase = Phase::Idle;
                let stream = std::mem::take(&mut r.stream);
                let leftover = r.lists.len();
                r.lists.clear();
                let segments = boundaries(&stream);
                if segments < s.min_segments {
                    r.dropped += 1;
                    tracing::info!(
                        frame = r.frame,
                        segments,
                        dropped = r.dropped,
                        "frame graph (LARP_FRAME_GRAPH): a sampled frame with fewer barrier calls than LARP_FRAME_GRAPH_MIN_SEGMENTS, not kept"
                    );
                    return None;
                }
                r.taken += 1;
                Some((r.frame, r.taken, stream, leftover, segments))
            }
        }
    });
    if let Some((frame, taken, stream, leftover, segments)) = done {
        // Written off the present thread.
        std::thread::spawn(move || write(frame, taken, &stream, leftover, segments));
    }
}

fn boundaries(stream: &[Item]) -> u64 {
    let mut n = 0;
    for item in stream {
        if let Item::Lists { lists, .. } = item {
            for (_, rec, _) in lists {
                if let Some(rec) = rec {
                    n += rec.evs.iter().filter(|e| matches!(e, Ev::Barrier { rec: true, .. })).count() as u64;
                }
            }
        }
    }
    n
}

fn folder() -> std::path::PathBuf {
    larp_core::config::env_path("LARP_FRAME_GRAPH_DIR")
        .or_else(|| crate::capture::folder().cloned().map(|f| f.join("framegraph")))
        .or_else(|| larp_core::config::env_path("LARP_DATA_DIR").map(|f| f.join("framegraph")))
        .unwrap_or_else(|| std::path::PathBuf::from("framegraph"))
}

fn keys(out: &mut String, keys: &[Key]) {
    out.push('[');
    for (i, k) in keys.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "[{},{}]", k.0, k.1);
    }
    out.push(']');
}

fn json_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn render(frame: u64, stream: &[Item], leftover: usize, segments: u64) -> String {
    let mut out = String::with_capacity(1 << 20);
    let s = settings();
    let _ = write!(
        out,
        "{{\"version\":1,\"frame\":{frame},\"every\":{},\"segments\":{segments},\"unsubmitted_lists\":{leftover},\"queues\":[\"graphics\",\"compute\"],\"stream\":[\n",
        s.every
    );
    for (i, item) in stream.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        match item {
            Item::Signal { queue, value } => {
                let _ = write!(out, "{{\"t\":\"signal\",\"q\":{queue},\"v\":{value}}}");
            }
            Item::Wait { queue, value } => {
                let _ = write!(out, "{{\"t\":\"wait\",\"q\":{queue},\"v\":{value}}}");
            }
            Item::Lists { queue, lists } => {
                let _ = write!(out, "{{\"t\":\"lists\",\"q\":{queue},\"lists\":[");
                for (j, (id, rec, declared)) in lists.iter().enumerate() {
                    if j > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "\n {{\"id\":{id},\"declared\":");
                    keys(&mut out, declared);
                    match rec {
                        None => out.push_str(",\"recorded\":false}"),
                        Some(rec) => {
                            let _ = write!(
                                out,
                                ",\"recorded\":true,\"opened\":{},\"compute\":{},\"ev\":[",
                                rec.opened, rec.compute
                            );
                            for (k, ev) in rec.evs.iter().enumerate() {
                                if k > 0 {
                                    out.push(',');
                                }
                                out.push_str("\n  ");
                                match ev {
                                    Ev::Barrier { src, rec, entries } => {
                                        let _ = write!(out, "{{\"b\":\"{src}\",\"rec\":{rec},\"e\":[");
                                        for (n, e) in entries.iter().enumerate() {
                                            if n > 0 {
                                                out.push(',');
                                            }
                                            let _ = write!(
                                                out,
                                                "[\"{}\",{},{},{},{},{},{},{},{},{},{},{},{}]",
                                                e.kind as char,
                                                e.key.0,
                                                e.key.1,
                                                e.other.0,
                                                e.other.1,
                                                e.sync[0],
                                                e.sync[1],
                                                e.access[0],
                                                e.access[1],
                                                e.layout[0],
                                                e.layout[1],
                                                e.sub,
                                                e.flags
                                            );
                                        }
                                        out.push_str("]}");
                                    }
                                    Ev::Work { what, name, count, groups, access } => {
                                        let _ = write!(out, "{{\"w\":\"{what}\",\"n\":");
                                        json_str(&mut out, name);
                                        let _ = write!(out, ",\"c\":{count},\"g\":{groups},\"r\":");
                                        keys(&mut out, &access.reads);
                                        out.push_str(",\"wr\":");
                                        keys(&mut out, &access.writes);
                                        // Only the background writer needs this proof. Discarded
                                        // captures need no shader analysis at all.
                                        let direct = !access.pending.iter().any(|s| crate::pipeline::picks_by_memory(s));
                                        let _ = write!(
                                            out,
                                            ",\"rc\":{},\"wc\":{},\"st\":{},\"th\":{},\"y\":{}}}",
                                            access.reads_complete && direct, access.writes_complete && direct, access.stores, access.threads,
                                            access.why | if direct { 0 } else { why::PICKS }
                                        );
                                    }
                                }
                            }
                            out.push_str("]}");
                        }
                    }
                }
                out.push_str("]}");
            }
        }
    }
    out.push_str("\n]}\n");
    out
}

fn write(frame: u64, taken: u64, stream: &[Item], leftover: usize, segments: u64) {
    let dir = folder();
    let path = dir.join(format!("fg-{taken:02}-frame{frame}.json"));
    let text = render(frame, stream, leftover, segments);
    let result = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, text.as_bytes()));
    match result {
        Ok(()) => tracing::info!(
            path = %path.display(),
            frame,
            segments,
            bytes = text.len(),
            "frame graph (LARP_FRAME_GRAPH): a sampled frame's segments written"
        ),
        Err(e) => tracing::warn!(path = %path.display(), "frame graph (LARP_FRAME_GRAPH): the sampled frame could not be written ({e})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_is_json_shaped() {
        let mut rec = ListRec { opened: true, compute: false, evs: Vec::new() };
        rec.evs.push(Ev::Barrier {
            src: "title",
            rec: true,
            entries: vec![Entry::global(b'G', [1, 2], [3, 4])],
        });
        rec.evs.push(Ev::Work {
            what: "draw",
            name: "draws: mesh \"a\" + pixel b".to_owned(),
            count: 3,
            groups: 0,
            access: Access {
                pending: Vec::new(),
                reads: vec![(1, 2)],
                writes: vec![(3, 0)],
                reads_complete: true,
                writes_complete: false,
                stores: true,
                threads: 64,
                why: why::NO_VIEW,
            },
        });
        let stream = vec![
            Item::Wait { queue: 1, value: 7 },
            Item::Lists { queue: 0, lists: vec![(5, Some(rec), vec![(10, 20)]), (6, None, Vec::new())] },
            Item::Signal { queue: 0, value: 8 },
        ];
        let text = render(42, &stream, 0, 1);
        assert!(text.starts_with("{\"version\":1,\"frame\":42"));
        assert!(text.contains("\\\"a\\\""));
        assert!(text.contains("[\"G\",0,0,0,0,1,2,3,4,0,0,4294967295,0]"));
        assert!(text.contains("\"recorded\":false"));
        assert!(text.contains("\"th\":64,\"y\":32}"));
        assert_eq!(boundaries(&stream), 1);
        let opens = text.matches(['{', '[']).count();
        let closes = text.matches(['}', ']']).count();
        assert_eq!(opens, closes);
    }
}
