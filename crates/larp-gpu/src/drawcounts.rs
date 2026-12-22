//! `LARP_DRAW_COUNTS=<program>+<program>..` (read once; off unless set: no query, no buffer): what
//! each mesh draw of the named programs ran on the card, its mesh groups and its pixels
//! (DRAW-TIME-1: whether the 64/64 split form can pay, which it does only for draws of many groups
//! that are small on the screen).
//!
//! A name is a program's hash or its first 8 digits or more, of any stage of the draw's pipeline.
//! `LARP_DRAW_COUNTS=<file>`, a file of groups as `LARP_ABLATE` takes: one line a group, and none a
//! pipeline (its groups that are cut in a way of their own, `clip cars`, are left out: they are
//! those of `cars` again).
//! Each draw stands in a pipeline-statistics query of its own, so an indirect draw is counted as the
//! card ran it, without reading its arguments: groups = the mesh lanes that ran over the program's
//! lanes a group, pixels = the pixel lanes that ran (what the early depth test let through, not the
//! area on the screen). No draw is changed.
//!
//! The query costs the draw a little time, so one present's recording in `LARP_DRAW_COUNTS_EVERY`
//! (default 20) is counted and the others take none: `LARP_CARD_TIMES` of the same run stays usable.
//!
//! Log lines (target `larp_gpu::drawcounts`), with the card times' report: one a pipeline, and the
//! sum of them.

use crate::host::HostList;
use crate::pipeline::host::HostPipeline;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

/// Draws a list counts in one recording; the ones past them are told in the report. Their queries
/// are made [`CHUNK`] at a time, as a list comes to need them.
const MOST: u32 = 8192;
const CHUNK: u32 = 1024;

/// The programs whose draws are counted.
#[derive(Default)]
struct Wanted {
    /// The first 8 digits of a program's hash: the groups it is in, one bit each.
    of: HashMap<u32, u64>,
    groups: Vec<String>,
    /// They came from a file of groups.
    file: bool,
}

/// The programs `text` names, or those of the groups in the file it names (`read` reads one).
fn wanted_of(text: &str, read: impl Fn(&str) -> Option<String>) -> Wanted {
    let names = parse(text);
    if !names.is_empty() {
        let of = names.iter().filter_map(|n| crate::ablate::key(n)).map(|k| (k, 1)).collect();
        return Wanted { of, groups: vec!["all of them".to_owned()], file: false };
    }
    let text = text.trim();
    if matches!(text, "" | "0") {
        return Wanted::default();
    }
    match read(text).ok_or_else(|| "neither programs nor a file".to_owned()).and_then(|t| crate::ablate::parse(&t)) {
        Ok(groups) => {
            let (of, groups) = groups.programs();
            Wanted { of, groups, file: true }
        }
        Err(why) => {
            tracing::warn!(target: "larp_gpu::drawcounts", why, "LARP_DRAW_COUNTS refused: nothing is counted");
            Wanted::default()
        }
    }
}

fn wanted() -> &'static Wanted {
    static WANTED: OnceLock<Wanted> = OnceLock::new();
    WANTED.get_or_init(|| {
        let w = wanted_of(&std::env::var("LARP_DRAW_COUNTS").unwrap_or_default(), |path| std::fs::read_to_string(path).ok());
        if !w.of.is_empty() {
            tracing::info!(target: "larp_gpu::drawcounts", programs = w.of.len(), groups = ?w.groups, "LARP_DRAW_COUNTS: their mesh draws counted, one present in {}", every());
        }
        w
    })
}

/// Names of 8 hexadecimal digits or more; anything else is left out.
fn parse(text: &str) -> Vec<String> {
    text.split('+').map(|n| n.trim().to_ascii_lowercase()).filter(|n| n.len() >= 8 && n.bytes().all(|b| b.is_ascii_hexdigit())).collect()
}

fn every() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| std::env::var("LARP_DRAW_COUNTS_EVERY").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0).unwrap_or(20))
}

#[inline(always)]
pub(crate) fn on() -> bool {
    !wanted().of.is_empty()
}

static PRESENTS: AtomicU64 = AtomicU64::new(0);
/// Presents counted since the last report.
static COUNTED: AtomicU64 = AtomicU64::new(0);
/// Whether what is recorded now is counted.
static NOW: AtomicBool = AtomicBool::new(false);
/// Draws not counted since the last report: their list was full.
static FULL: AtomicU64 = AtomicU64::new(0);

/// At each present.
pub(crate) fn frame() {
    if on() {
        let now = PRESENTS.fetch_add(1, Relaxed) % every() == 0;
        NOW.store(now, Relaxed);
        COUNTED.fetch_add(u64::from(now), Relaxed);
    }
}

struct Queries {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// `back`, mapped for as long as it lives.
    at: *const D3D12_QUERY_DATA_PIPELINE_STATISTICS1,
}

#[derive(Default)]
struct Draws {
    /// Of [`CHUNK`] each.
    queries: Vec<Queries>,
    /// Query `i % CHUNK` of `queries[i / CHUNK]` is draw `i`: its pipeline, the mesh lanes of one
    /// group (0: not known), and the groups of programs it is in.
    draws: Vec<(String, u32, u64)>,
    /// The close copied the queries out.
    closed: bool,
}

// SAFETY: the pointer is into a mapped buffer the struct owns.
unsafe impl Send for Draws {}

/// A host list's counted draws.
#[derive(Default)]
pub(crate) struct OnList {
    draws: Mutex<Draws>,
}

impl OnList {
    fn lock(&self) -> std::sync::MutexGuard<'_, Draws> {
        self.draws.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// For a list taken into use again, or one that is not sent.
    pub(crate) fn reset(&self) {
        if on() {
            let mut d = self.lock();
            d.draws.clear();
            d.closed = false;
        }
    }
}

fn queries() -> Option<Queries> {
    let device = &crate::host::host()?.device;
    let mut can = D3D12_FEATURE_DATA_D3D12_OPTIONS9::default();
    // SAFETY: a feature query into a structure of its size, plain object creation, and a read-back
    // buffer, which may stay mapped.
    unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, (&raw mut can).cast(), size_of_val(&can) as u32).ok()?;
        if !can.MeshShaderPipelineStatsSupported.as_bool() {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(target: "larp_gpu::drawcounts", "LARP_DRAW_COUNTS: this card counts no mesh lanes; nothing is counted"));
            return None;
        }
        let (mut heap, mut back): (Option<ID3D12QueryHeap>, Option<ID3D12Resource>) = (None, None);
        device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1, Count: CHUNK, NodeMask: 0 }, &mut heap).ok()?;
        let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(CHUNK) * size_of::<D3D12_QUERY_DATA_PIPELINE_STATISTICS1>() as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        device.CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back).ok()?;
        let mut at = std::ptr::null_mut();
        back.as_ref()?.Map(0, None, Some(&mut at)).ok()?;
        crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &readback, back.as_ref()?);
        crate::hostmem::query_heap(crate::hostmem::Pool::Diagnostics, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1, MOST, heap.as_ref()?);
        Some(Queries { heap: heap?, back: back?, at: at.cast() })
    }
}

/// Right before a mesh draw of `p` is recorded, everything set: opens its query. What it gives goes
/// to [`end`] right behind the draw.
#[inline(always)]
pub(crate) fn begin(list: &HostList, p: Option<&HostPipeline>) -> Option<u32> {
    if !on() || !NOW.load(Relaxed) {
        return None;
    }
    opened(list, p?)
}

fn opened(list: &HostList, p: &HostPipeline) -> Option<u32> {
    let of = &wanted().of;
    let groups = p.stages.iter().filter_map(|s| of.get(&crate::ablate::key(&s.shader.hash)?)).fold(0u64, |all, groups| all | groups);
    if groups == 0 {
        return None;
    }
    let mut d = list.draw_queries.lock();
    if d.draws.len() as u32 == MOST {
        FULL.fetch_add(1, Relaxed);
        return None;
    }
    let i = d.draws.len() as u32;
    let chunk = (i / CHUNK) as usize;
    if d.queries.len() == chunk {
        d.queries.push(queries()?);
    }
    // SAFETY: an open list and its own heap.
    list.noted(crate::emptylists::QUERY);
    unsafe { list.list.BeginQuery(&d.queries[chunk].heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, i % CHUNK) };
    let lanes = p.stages.iter().find(|s| s.shader.stage == "mesh").and_then(|s| s.shader.cached_mesh_threads()).unwrap_or(0);
    d.draws.push((crate::cardzones::pipeline(p).into_owned(), lanes, groups));
    Some(i)
}

/// Right behind the draw [`begin`] was called for.
#[inline(always)]
pub(crate) fn end(list: &HostList, query: Option<u32>) {
    let Some(i) = query else { return };
    if let Some(q) = list.draw_queries.lock().queries.get((i / CHUNK) as usize) {
        // SAFETY: an open list, its own heap and the query `begin` opened on it.
        list.noted(crate::emptylists::QUERY);
        unsafe { list.list.EndQuery(&q.heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, i % CHUNK) };
    }
}

/// At the close of `list`, behind everything the title recorded into it.
pub(crate) fn close(list: &HostList) {
    if !on() {
        return;
    }
    let mut d = list.draw_queries.lock();
    let n = d.draws.len() as u32;
    for (q, from) in d.queries.iter().zip((0..n).step_by(CHUNK as usize)) {
        // SAFETY: an open list, its own heap and read-back buffer.
        list.noted(crate::emptylists::QUERY);
        unsafe { list.list.ResolveQueryData(&q.heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0, (n - from).min(CHUNK), &q.back, 0) };
    }
    d.closed |= n > 0;
}

/// One counted draw.
#[derive(Clone, Copy)]
struct Draw {
    groups: u64,
    pixels: u64,
}

static SEEN: Mutex<BTreeMap<String, Vec<Draw>>> = Mutex::new(BTreeMap::new());

/// The draws of a group since the last report.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct Sum {
    draws: u64,
    /// Of them: those that ran no mesh lane, and those that ran some and shaded no pixel.
    empty: u64,
    unseen: u64,
    /// Those of programs whose lanes a group are not known: their groups are not in `groups`.
    unknown: u64,
    groups: u64,
    pixels: u64,
}

impl Sum {
    fn add(&mut self, mesh_lanes: u64, lanes_a_group: u32, pixels: u64) {
        self.draws += 1;
        self.pixels += pixels;
        if mesh_lanes == 0 {
            self.empty += 1;
            return;
        }
        self.unseen += u64::from(pixels == 0);
        match lanes_a_group {
            0 => self.unknown += 1,
            lanes => self.groups += mesh_lanes / u64::from(lanes),
        }
    }

    fn text(&self, presents: f64) -> String {
        let [draws, empty, unseen, unknown, groups, pixels] =
            [self.draws, self.empty, self.unseen, self.unknown, self.groups, self.pixels].map(|n| n as f64 / presents);
        format!(
            "{draws:.1} draws, {empty:.1} without a group, {unseen:.1} with groups and no pixel; {groups:.1} groups (those of {unknown:.1} draws not known), \
             {pixels:.1} pixels"
        )
    }
}

/// By group of [`Wanted`].
static SUMS: Mutex<Vec<Sum>> = Mutex::new(Vec::new());

/// After the card ran `list`.
pub(crate) fn landed(list: &HostList) {
    if !on() {
        return;
    }
    let mut d = list.draw_queries.lock();
    if !std::mem::take(&mut d.closed) {
        return;
    }
    let w = wanted();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let mut sums = SUMS.lock().unwrap_or_else(|e| e.into_inner());
    sums.resize(w.groups.len(), Sum::default());
    for (i, (name, lanes, of)) in d.draws.iter().enumerate() {
        let Some(q) = d.queries.get(i / CHUNK as usize) else { break };
        // SAFETY: the mapped buffer the list's run copied this many queries into.
        let s = unsafe { q.at.add(i % CHUNK as usize).read_unaligned() };
        for (_, sum) in sums.iter_mut().enumerate().filter(|(g, _)| of >> g & 1 == 1) {
            sum.add(s.MSInvocations, *lanes, s.PSInvocations);
        }
        if !w.file {
            let groups = if *lanes == 0 { 0 } else { s.MSInvocations / u64::from(*lanes) };
            seen.entry(name.clone()).or_default().push(Draw { groups, pixels: s.PSInvocations });
        }
    }
}

/// The draws by their groups (rows) and their pixels a group (columns).
const GROUPS: [(u64, &str); 5] = [(1, "1"), (8, "2-8"), (31, "9-31"), (100, "32-100"), (u64::MAX, "over 100")];
const PIXELS: [(u64, &str); 4] = [(0, "none"), (50, "to 50"), (400, "to 400"), (u64::MAX, "over 400")];

/// A pipeline's line: draws a counted present, then each row and column that holds draws as
/// `draws / groups / pixels` a counted present.
fn line(draws: &[Draw], presents: f64) -> String {
    let empty = draws.iter().filter(|d| d.groups == 0).count();
    let mut cells = BTreeMap::<(usize, usize), (u64, u64, u64)>::new();
    for d in draws.iter().filter(|d| d.groups > 0) {
        let row = GROUPS.iter().position(|g| d.groups <= g.0).unwrap_or(GROUPS.len() - 1);
        let column = PIXELS.iter().position(|p| d.pixels.div_ceil(d.groups) <= p.0).unwrap_or(PIXELS.len() - 1);
        let c = cells.entry((row, column)).or_default();
        *c = (c.0 + 1, c.1 + d.groups, c.2 + d.pixels);
    }
    let a = |n: u64| n as f64 / presents;
    let cells: Vec<String> = cells
        .iter()
        .map(|((r, c), (n, g, p))| format!("[{} groups, {} pixels a group] {:.1} / {:.0} / {:.0}", GROUPS[*r].1, PIXELS[*c].1, a(*n), a(*g), a(*p)))
        .collect();
    format!("{:.1} draws, {:.1} of them without a group; draws / groups / pixels: {}", a(draws.len() as u64), a(empty as u64), cells.join(", "))
}

/// With the card times' report.
pub(crate) fn report() {
    if !on() {
        return;
    }
    let seen = std::mem::take(&mut *SEEN.lock().unwrap_or_else(|e| e.into_inner()));
    let sums = std::mem::take(&mut *SUMS.lock().unwrap_or_else(|e| e.into_inner()));
    let (presents, full) = (COUNTED.swap(0, Relaxed), FULL.swap(0, Relaxed));
    for (name, sum) in wanted().groups.iter().zip(&sums).filter(|(_, sum)| sum.draws > 0) {
        tracing::info!(target: "larp_gpu::drawcounts", "draw counts of [{name}], a present over {presents} counted: {}", sum.text(presents.max(1) as f64));
    }
    for (name, draws) in &seen {
        tracing::info!(target: "larp_gpu::drawcounts", "draw counts (LARP_DRAW_COUNTS), a present over {presents} counted: {name}: {}", line(draws, presents.max(1) as f64));
    }
    if full > 0 {
        tracing::info!(target: "larp_gpu::drawcounts", "draw counts: {full} draws not counted, their list was full");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_whole_hash_starts() {
        assert_eq!(parse(" 18BBB989+0a2ea81ca59d6510 +1+zzzzzzzz+"), ["18bbb989", "0a2ea81ca59d6510"]);
        assert!(parse("").is_empty() && parse("1").is_empty(), "off without a program");
    }

    #[test]
    fn programs_or_a_file_of_groups_say_what_is_counted() {
        let w = wanted_of("18BBB989+0a2ea81ca59d6510", |_| None);
        assert_eq!((w.of.len(), w.of[&0x18bbb989], w.of[&0x0a2ea81c], w.file), (2, 1, 1, false));
        let file = |path: &str| {
            (path == "C:/groups.txt").then(|| "clip cars: 3b8e20bf\ncars: 3b8e20bf 2af15279\nissue cars: 3b8e20bf\nprops: 2af15279".to_owned())
        };
        let w = wanted_of(" C:/groups.txt ", file);
        assert_eq!((w.groups, w.file), (vec!["cars".to_owned(), "props".to_owned()], true));
        assert_eq!(w.of, HashMap::from([(0x3b8e20bf, 1), (0x2af15279, 3)]));
        for off in ["", "0", "D:/none.txt"] {
            assert!(wanted_of(off, file).of.is_empty(), "{off:?}");
        }
    }

    #[test]
    fn a_groups_sum_tells_empty_unseen_and_unknown_draws() {
        let mut sum = Sum::default();
        // no group, lanes known and not; groups and no pixel; groups and pixels; groups of a size not known
        for (mesh_lanes, lanes, pixels) in [(0, 128, 0), (0, 0, 0), (256, 128, 0), (640, 128, 900), (77, 0, 5)] {
            sum.add(mesh_lanes, lanes, pixels);
        }
        assert_eq!(sum, Sum { draws: 5, empty: 2, unseen: 1, unknown: 1, groups: 7, pixels: 905 });
        assert_eq!(
            sum.text(2.0),
            "2.5 draws, 1.0 without a group, 0.5 with groups and no pixel; 3.5 groups (those of 0.5 draws not known), 452.5 pixels"
        );
        assert_eq!(MOST % CHUNK, 0);
    }

    #[test]
    fn a_line_keeps_every_draw_in_one_cell() {
        let d = |groups, pixels| Draw { groups, pixels };
        // at the edges: 8 | 9 groups, 50 | 51 pixels a group, and a draw the card gave no group
        let text = line(&[d(8, 400), d(9, 460), d(213, 3_900), d(213, 0), d(0, 0), d(1, 401)], 2.0);
        assert_eq!(
            text,
            "3.0 draws, 0.5 of them without a group; draws / groups / pixels: [1 groups, over 400 pixels a group] 0.5 / 0 / 200, \
             [2-8 groups, to 50 pixels a group] 0.5 / 4 / 200, [9-31 groups, to 400 pixels a group] 0.5 / 4 / 230, \
             [over 100 groups, none pixels a group] 0.5 / 106 / 0, [over 100 groups, to 50 pixels a group] 0.5 / 106 / 1950"
        );
    }
}
