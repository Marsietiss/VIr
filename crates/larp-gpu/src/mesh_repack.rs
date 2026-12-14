//! `LARP_MESH_REPACK` (MESH-ALLOC-2): the runtime side of the meshlet repack — the data
//! transform that lets each mesh group declare 64 vertices / 64 primitives instead of
//! 128/128, cutting the dominant VERTEX term of the per-group output reservation
//! (DC-ARCH-1 sec 5c; the split halves only the primitive term).
//!
//! The shader side (`larp_shader::emit::mesh_repack` + the declaration site in `lower.rs`)
//! lowers the declaration to 64/64 for an admitted mesh program. This module repacks the
//! title's meshlet RECORDS into sub-meshlets of <=64v/<=64p (indices remapped into the
//! sub-meshlet's local 0..63, shared vertices duplicated across sub-meshlets), so the
//! program at 64/64 draws exactly the geometry it drew at 128/128. The dispatch runs the
//! repacked sub-meshlet count instead of the meshlet count.
//!
//! Data lifetime (pieces.rs): the title's meshlet descriptor buffers are placed buffers
//! whose bytes the title CPU writes once at load and never changes, so the repack is a
//! ONE-TIME pass cached by the buffer's piece, not per-frame work.
//!
//! The per-program meshlet LAYOUT (record stride, the header's vertex/primitive count and
//! offset fields, the unique-vertex-index list and the primitive-index list, and the
//! descriptor that names the buffer) is program-specific: the console program reads it
//! through its own scalar-descriptor loads (e.g. 89a62261 loads the counts at meshlet+12
//! from the descriptor its user data 0xc0 names). Recovering it per program is the
//! connectivity census's job (`LARP_MESH_REPACK=census` prints what it observes); a
//! program whose layout is not recovered is KEPT at its declaration (never lowered, so it
//! can never clip). This is the U_Lim part: the recovery + the real-title census numbers
//! need the census run; the infrastructure here is built and the transform is unit- and
//! device-tested on controlled meshlet data.
//!
//! Default off: nothing here runs.

use std::collections::HashMap;
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use larp_shader::emit::mesh_repack::{self as algo, Meshlet, MeshletCensus};

/// The per-program meshlet record layout the repack parses and rewrites. All offsets are
/// in dwords from the start of a meshlet record; `stride` is the record stride in dwords
/// (the console's MeshGroup input is `groupId * stride`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MeshletLayout {
    /// Record stride in dwords (the MeshGroup multiplier).
    pub stride: u32,
    /// Dword offset of the vertex count within the record.
    pub vert_count: u32,
    /// Dword offset of the primitive count within the record.
    pub prim_count: u32,
    /// Dword offset of the unique-vertex-index list (global vertex ids, `vert_count` of
    /// them) within the record, or `u32::MAX` when the list lives in a separate buffer
    /// named by a header offset field (then `vertex_refs_offset_field` names that field).
    pub vertex_refs: u32,
    /// Dword offset of the primitive-index list (3 local ids per primitive) within the
    /// record, or `u32::MAX` when it lives in a separate buffer.
    pub indices: u32,
}

/// A repacked meshlet buffer: the sub-meshlet records laid out at the same stride, the
/// total sub-meshlet count (the dispatch's new group count), and the connectivity census.
pub(crate) struct Repacked {
    /// The repacked records, `sub_count * stride` dwords (each sub-meshlet padded to the
    /// stride so the program's `groupId * stride` addressing reads it unchanged).
    pub dwords: Vec<u32>,
    /// The dispatch's group count after the repack (sum of sub-meshlets).
    pub sub_count: u32,
    /// Per-meshlet census, in order.
    pub census: Vec<MeshletCensus>,
}

/// Parse one meshlet record from the buffer at `record_at` (dword index) under `layout`.
fn parse_meshlet(buf: &[u32], record_at: usize, layout: &MeshletLayout) -> Meshlet {
    let get = |off: u32| -> u32 { buf.get(record_at + off as usize).copied().unwrap_or(0) };
    let vertex_count = get(layout.vert_count).min(algo::REPACK_MAX * 2);
    let primitive_count = get(layout.prim_count).min(algo::REPACK_MAX * 2);
    let mut vertex_refs = Vec::with_capacity(vertex_count as usize);
    for v in 0..vertex_count {
        vertex_refs.push(get(layout.vertex_refs + v));
    }
    let mut indices = Vec::with_capacity(3 * primitive_count as usize);
    for p in 0..primitive_count {
        for k in 0..3 {
            indices.push(get(layout.indices + 3 * p + k));
        }
    }
    Meshlet { vertex_count, primitive_count, vertex_refs, indices }
}

/// Serialize a sub-meshlet into a record at `record_at` (dword index), padded to the stride.
/// The counts drop to the sub-meshlet's; the unique-vertex list and the remapped indices
/// are written at the layout's offsets. The rest of the record (bounds, cone, offsets the
/// program reads for vertex data) is copied from the original record so the program's
/// other loads are unchanged.
fn write_sub(buf: &mut [u32], record_at: usize, layout: &MeshletLayout, original: &[u32], sub: &algo::SubMeshlet) {
    let stride = layout.stride as usize;
    // Copy the original record's bytes (bounds, vertex-data offsets, etc.).
    for k in 0..stride {
        buf[record_at + k] = original.get(k).copied().unwrap_or(0);
    }
    let put = |buf: &mut [u32], off: u32, v: u32| {
        if let Some(slot) = buf.get_mut(record_at + off as usize) {
            *slot = v;
        }
    };
    put(buf, layout.vert_count, sub.vertex_count());
    put(buf, layout.prim_count, sub.primitive_count());
    for (v, &g) in sub.vertex_refs.iter().enumerate() {
        put(buf, layout.vertex_refs + v as u32, g);
    }
    for (i, &local) in sub.indices.iter().enumerate() {
        put(buf, layout.indices + i as u32, local);
    }
}

/// Repack `meshlet_count` meshlet records of `buf` (starting at dword `base`) under
/// `layout` into sub-meshlets of <=64v/<=64p, laid out at the same stride. Returns the
/// repacked records, the new dispatch count and the per-meshlet census. The transform
/// preserves every primitive's global vertex triple (`algo::preserves_geometry`).
pub(crate) fn repack_buffer(buf: &[u32], base: usize, meshlet_count: u32, layout: &MeshletLayout) -> Repacked {
    let stride = layout.stride as usize;
    let mut out: Vec<u32> = Vec::new();
    let mut census = Vec::new();
    let mut sub_count = 0u32;
    for m in 0..meshlet_count as usize {
        let record_at = base + m * stride;
        let meshlet = parse_meshlet(buf, record_at, layout);
        let c = algo::census(&meshlet, algo::REPACK_MAX);
        census.push(c);
        let subs = algo::repack(&meshlet, algo::REPACK_MAX, algo::REPACK_MAX);
        let original = &buf[record_at..(record_at + stride).min(buf.len())];
        if subs.is_empty() {
            // An empty meshlet still occupies one record (counts 0) so the dispatch's
            // group indexing stays aligned; it draws nothing.
            let at = out.len();
            out.resize(at + stride, 0);
            for k in 0..stride {
                out[at + k] = original.get(k).copied().unwrap_or(0);
            }
            if let Some(s) = out.get_mut(at + layout.vert_count as usize) { *s = 0; }
            if let Some(s) = out.get_mut(at + layout.prim_count as usize) { *s = 0; }
            sub_count += 1;
            continue;
        }
        for sub in &subs {
            let at = out.len();
            out.resize(at + stride, 0);
            write_sub(&mut out, at, layout, original, sub);
            sub_count += 1;
        }
    }
    Repacked { dwords: out, sub_count, census }
}

/// The connectivity census of a meshlet buffer under a layout (the `census` switch form):
/// per-meshlet vertex/primitive counts, cross-half primitives, shared vertices, bins and
/// the duplication a 64-vertex re-split adds. Printed per hot program by the census run.
pub(crate) fn census_buffer(buf: &[u32], base: usize, meshlet_count: u32, layout: &MeshletLayout) -> Vec<MeshletCensus> {
    let stride = layout.stride as usize;
    (0..meshlet_count as usize)
        .map(|m| algo::census(&parse_meshlet(buf, base + m * stride, layout), algo::REPACK_MAX))
        .collect()
}

/// Aggregate census over many meshlets (the per-program line the census run prints).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CensusTotals {
    pub meshlets: u32,
    pub vertices: u64,
    pub primitives: u64,
    pub cross_half_primitives: u64,
    pub shared_across_halves: u64,
    pub bins: u64,
    pub duplicated_vertices: u64,
}

impl CensusTotals {
    pub fn add(&mut self, c: &MeshletCensus) {
        self.meshlets += 1;
        self.vertices += u64::from(c.vertex_count);
        self.primitives += u64::from(c.primitive_count);
        self.cross_half_primitives += u64::from(c.cross_half_primitives);
        self.shared_across_halves += u64::from(c.shared_across_halves);
        self.bins += u64::from(c.bins);
        self.duplicated_vertices += u64::from(c.duplicated_vertices);
    }
}

/// The repack cache: a buffer piece's repacked records, keyed by its system address and
/// the layout. The title's meshlet bytes are static after load (pieces.rs), so the repack
/// is one-time; a piece released and remade is repacked again under its new address.
static CACHE: Mutex<Option<HashMap<(u64, MeshletLayout), std::sync::Arc<Repacked>>>> = Mutex::new(None);

/// Whether `LARP_MESH_REPACK` lowers the declaration / repacks the data (the `1` form).
pub(crate) fn on() -> bool {
    larp_shader::emit::xcost::repack_lowers()
}

/// Whether the census form is asked (`census`): observe and print, do not lower.
pub(crate) fn census_mode() -> bool {
    larp_shader::emit::xcost::repack() == larp_shader::emit::xcost::REPACK_CENSUS
}

/// The mesh dispatch's group count under the repack: the repacked sub-meshlet count when the
/// one-time repack pass has run for the bound meshlet buffer, else the title's count `x`
/// unchanged. The pass feeds [`CACHE`] keyed by the buffer's piece; until the per-program
/// layout is recovered (U_Lim, the census run) no entry exists and the dispatch is the
/// title's — which is safe because the declaration is then not lowered either (the same
/// `layout_recovered` gate). When the repack fires, `sub_count >= x` (every meshlet becomes
/// >=1 sub-meshlet), so the dispatch draws every primitive across the sub-meshlets.
pub(crate) fn dispatch_groups(x: u32, buffer_address: u64, layout: Option<MeshletLayout>) -> u32 {
    if !on() {
        return x;
    }
    let Some(layout) = layout else { return x };
    let cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = cache.as_ref() {
        if let Some(r) = map.get(&(buffer_address, layout)) {
            return r.sub_count.min(65_535);
        }
    }
    x
}

/// The RAW runtime facts the census records at a mesh draw, WITHOUT needing the layout
/// (MAX 19:1x): the user-data dwords the program reads (incl. 0xc0 and the one feeding
/// s21/s28), the buffer descriptors those resolve to (base GPU VA, size, stride, format),
/// the dispatch/group count, and a bounded CPU-readable copy of the first meshlet records
/// plus the bytes the vertex-index loads hit. The layout is recovered FROM these lines
/// after the run. Every mesh draw of a census-target program emits a line, so ZERO lines
/// for a program means it was not observed (never a silent "no data").
pub(crate) struct BufferFact {
    pub title_param: u8,
    pub slot: u32,
    pub address: u64,
    pub size: u64,
    /// `resource::describe_at`: base VA, size, stride, format.
    pub desc: String,
    /// The first dwords of the buffer's system copy (bounded; the candidate meshlet records
    /// and the bytes the vertex-index loads hit). Empty if not readable.
    pub first_dwords: Vec<u32>,
}

pub(crate) struct CensusFacts {
    pub hash: String,
    /// The group count; None when not observed (an indirect draw whose arguments the
    /// title's culling writes on the card: not CPU-readable at the call).
    pub groups: Option<u32>,
    pub hot: bool,
    /// The mesh stage's root-constant dwords (its user data).
    pub user_data: Vec<u32>,
    /// Why `user_data` is empty when it is (GPU-RECOMPILE-2: m-census 12-11 printed `[]` with
    /// no reason): "" when read.
    pub user_data_why: String,
    /// Every root of the bound signature: `index:kind[=values | @va+size]` (so where the
    /// user data really is can be seen even when the stage's own mapping misses it).
    pub roots: String,
    pub buffers: Vec<BufferFact>,
    /// A planted synthetic draw (the positive control): MUST show up in the census lines.
    pub planted: bool,
}

/// The hot mesh programs the census always records (DC-ARCH-1 / LARP-RQ-CARD-1 m1135); any
/// other mesh program is recorded too (bounded), flagged not-hot.
const HOT: &[&str] = &["89a62261", "adc5c689", "c89489af", "df4b2c77", "b7a81f5b", "fe660f2d", "ff2afa5e", "5bd95fde", "a657e35d", "9b330a4c", "903776ba", "cf43bdbf", "0a2ea81c", "56a84ca7", "ba8d52f4", "cf7742eb", "a6a6702e", "377b1b52"];

pub(crate) fn is_hot(hash: &str) -> bool {
    HOT.iter().any(|h| hash.starts_with(h))
}

/// The bounded byte copy: 64 records x 64 B = 1024 dwords, per program per minute.
const CENSUS_DWORDS: usize = 1024;
static LAST_COPY: Mutex<Option<HashMap<String, std::time::Instant>>> = Mutex::new(None);

/// Whether a census record is due for this program (rate-limited to one a minute, bounding
/// the line + the byte copy). Always true the first time, so every census-target program
/// that draws emits at least one line — zero lines means it was not observed.
pub(crate) fn record_due(hash: &str) -> bool {
    let mut g = LAST_COPY.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    let now = std::time::Instant::now();
    match map.get(hash) {
        Some(&t) if now.duration_since(t).as_secs() < 60 => false,
        _ => { map.insert(hash.to_owned(), now); true }
    }
}

/// Format one census line (the positive control tests this directly).
pub(crate) fn format_census(f: &CensusFacts) -> String {
    let groups = f.groups.map_or_else(|| "NOT-OBSERVED(indirect: arguments written on the card)".to_owned(), |g| g.to_string());
    let mut s = format!(
        "mesh_repack census {}{} groups={} hot={} user_data[{}]={:?}{} roots=[{}]",
        f.hash,
        if f.planted { " PLANTED-CONTROL" } else { "" },
        groups,
        f.hot,
        f.user_data.len(),
        f.user_data,
        if f.user_data_why.is_empty() { String::new() } else { format!(" (NOT OBSERVED: {})", f.user_data_why) },
        f.roots,
    );
    for b in &f.buffers {
        s.push_str(&format!(
            " | srv(param={},slot={}) va={:#x} size={} {} first{}={:?}",
            b.title_param, b.slot, b.address, b.size, b.desc,
            b.first_dwords.len(), b.first_dwords,
        ));
    }
    s
}

/// Record one mesh draw's raw facts (the `census` form). Emits a line every draw; the byte
/// copy is rate-limited per program. Zero lines for a program = not observed.
pub(crate) fn record_census(f: &CensusFacts) {
    // The in-game positive control (MAX 13:1x: PLANTED-CONTROL 0 lines in m-census; the plant
    // existed only in tests): the first census record of the process is written a second
    // time marked PLANTED-CONTROL, through this same writer, in the shipping configuration.
    // Its line proves the census writes lines in this run; no PLANTED-CONTROL line in a
    // census run = the census was not observed at all, never "no mesh draws".
    if !PLANTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::info!(target: "larp_gpu::mesh_repack", "{}", format_census(&planted_copy(f)));
    }
    tracing::info!(target: "larp_gpu::mesh_repack", "{}", format_census(f));
    dump_buffers(f);
}

static PLANTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The planted copy: the same facts, marked, with a known user-data tag and group count.
pub(crate) fn planted_copy(f: &CensusFacts) -> CensusFacts {
    CensusFacts {
        hash: f.hash.clone(),
        groups: Some(7),
        hot: f.hot,
        user_data: vec![0x1234_5678, 0x9abc_def0],
        user_data_why: String::new(),
        roots: f.roots.clone(),
        buffers: Vec::new(),
        planted: true,
    }
}

/// Whole-buffer copies (GPU-RECOMPILE-2: the 1024-dword copy holds the geometry blob's
/// header only; the meshlet records sit at the header's stream offsets, tens to hundreds
/// of KB in): each buffer of a HOT program is written once per (program, address) to
/// `<LARP_MESH_REPACK_DUMP or the exe's ..\logs\census>\<hash>-<va>.bin`, at most 8 MB a
/// buffer and 256 MB a run; the line `mesh_repack dump` names each file (or why not).
fn dump_buffers(f: &CensusFacts) {
    if !f.hot || f.planted {
        return;
    }
    static DONE: Mutex<Option<(std::collections::HashSet<(String, u64)>, u64)>> = Mutex::new(None);
    let dir = std::env::var_os("LARP_MESH_REPACK_DUMP").map(std::path::PathBuf::from).or_else(|| {
        std::env::current_exe().ok().and_then(|e| e.parent().and_then(|b| b.parent()).map(|r| r.join("logs").join("census")))
    });
    let Some(dir) = dir else {
        tracing::info!(target: "larp_gpu::mesh_repack", "mesh_repack dump {}: NOT WRITTEN (no folder)", f.hash);
        return;
    };
    for b in &f.buffers {
        let mut g = DONE.lock().unwrap_or_else(|e| e.into_inner());
        let (seen, total) = g.get_or_insert_with(|| (std::collections::HashSet::new(), 0));
        if !seen.insert((f.hash.clone(), b.address)) {
            continue;
        }
        let size = b.size.min(8 << 20);
        if *total + size > 256 << 20 {
            tracing::info!(target: "larp_gpu::mesh_repack", "mesh_repack dump {} va={:#x}: NOT WRITTEN (256 MB a run reached)", f.hash, b.address);
            continue;
        }
        let ptr = if size == 0 || b.address == 0 { 0 } else { crate::pieces::readable(b.address, size, crate::pieces::Reader::Map) };
        if ptr == 0 || ptr == b.address {
            tracing::info!(target: "larp_gpu::mesh_repack", "mesh_repack dump {} va={:#x} size={}: NOT WRITTEN (not a layer-readable piece)", f.hash, b.address, b.size);
            continue;
        }
        // SAFETY: `readable` gave the piece's system copy for [address, address+size).
        let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, size as usize) };
        let path = dir.join(format!("{}-{:x}.bin", f.hash, b.address));
        let r = std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(&path, bytes));
        *total += size;
        match r {
            Ok(()) => tracing::info!(target: "larp_gpu::mesh_repack", "mesh_repack dump {} va={:#x} size={} -> {}", f.hash, b.address, size, path.display()),
            Err(e) => tracing::info!(target: "larp_gpu::mesh_repack", "mesh_repack dump {} va={:#x}: NOT WRITTEN ({e})", f.hash, b.address),
        }
    }
}

/// Read up to `CENSUS_DWORDS` dwords of a buffer's system copy at `address` (bounded,
/// counted as a census read). Empty if the address is not a readable piece.
pub(crate) fn first_dwords(address: u64, size: u64) -> Vec<u32> {
    let n = ((size / 4) as usize).min(CENSUS_DWORDS);
    if n == 0 || address == 0 {
        return Vec::new();
    }
    let ptr = crate::pieces::readable(address, (n * 4) as u64, crate::pieces::Reader::Map);
    if ptr == 0 || ptr == address {
        // `readable` returns `at` when it holds no piece: not a layer-readable copy.
        return Vec::new();
    }
    // SAFETY: `readable` gave the piece's system copy for [address, address+n*4); it is
    // valid CPU memory of at least that many bytes (the piece spans the request).
    unsafe { std::slice::from_raw_parts(ptr as *const u32, n).to_vec() }
}

/// The first indirect mesh record's group count (x), read from the title's argument buffer
/// at `arguments` if it is a layer-readable piece; 0 when it is GPU-written (cull-fed) and
/// not CPU-readable. The census records the count where it can; the hash/user-data/buffers
/// are recorded regardless.
pub(crate) fn indirect_group_count(arguments: u64) -> Option<u32> {
    if arguments == 0 {
        return None;
    }
    let ptr = crate::pieces::readable(arguments, 4, crate::pieces::Reader::Map);
    if ptr == 0 || ptr == arguments {
        return None;
    }
    // SAFETY: `readable` gave the piece's system copy for [arguments, arguments+4).
    Some(unsafe { *(ptr as *const u32) })
}

// ---------------------------------------------------------------------------------------------
// `LARP_MESH_REPACK=variant` (GPU-RECOMPILE-2 route 1): the 64/64 declaration per DRAW, no data
// repack. The hot mesh draws are indirect and cull-fed (m-census 12-11: group counts written on
// the card), so a repacked record count cannot reach the dispatch without a card-side pass; the
// variant changes neither the data nor the count. A draw binds the program's 64/64 translation
// (`larp_shader::emit::translate_decl64`, the declaration MESH-ALLOC-2 proved on the device 34/34)
// only when EVERY record slot of the bound meshlet record buffer carries <=64 vertices and <=64
// primitives, checked on the buffer's CPU copy once per (piece, making, re-fill) and never for a
// piece a program writes. Then no group of the draw writes a vertex or primitive slot past 64:
// the lowered declaration reserves only slots nothing writes. Any other draw keeps the program's
// own translation. Admission is counted per minute with unaccounted = 0, and the checker's
// planted control runs in the shipping configuration at first use.
// ---------------------------------------------------------------------------------------------

/// Whether the variant form is asked (`LARP_MESH_REPACK=variant`).
pub(crate) fn variant_on() -> bool {
    larp_shader::emit::xcost::repack() == larp_shader::emit::xcost::REPACK_VARIANT
}

/// A program's meshlet record layout (one `mesh_layouts.txt` line): where the records are bound
/// (the signature root holding a descriptor table, and the entry), the first record's start and
/// the stride in bytes, the vertex / primitive count offsets in the record, and the running
/// offset field that confirms the layout on a buffer (bytes; `u32::MAX` none) with the count it
/// advances by (`by_prims`: the primitive count x `scale`, else the vertex count).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RecordLayout {
    pub root: u32,
    pub entry: u32,
    pub start: u32,
    pub stride: u32,
    pub vc: u32,
    pub pc: u32,
    pub chain: u32,
    pub by_prims: bool,
    pub scale: u32,
}

const LAYOUTS: &str = include_str!("mesh_layouts.txt");

/// The table's lines (`hash8 root entry base stride vc_off pc_off voff_off poff_off pscale ...`);
/// a line that does not parse is left out.
pub(crate) fn parse_layouts(text: &str) -> Vec<(String, RecordLayout)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 10 {
            continue;
        }
        let n = |k: usize| f[k].parse::<i64>().ok();
        let (Some(root), Some(entry), Some(start), Some(stride), Some(vc), Some(pc), Some(voff), Some(poff), Some(scale)) =
            (n(1), n(2), n(3), n(4), n(5), n(6), n(7), n(8), n(9))
        else {
            continue;
        };
        if stride <= 0 || stride % 4 != 0 || start < 0 || vc < 0 || pc < 0 || vc % 4 != 0 || pc % 4 != 0 || vc >= stride || pc >= stride {
            continue;
        }
        let (chain, by_prims) = if voff >= 0 { (voff, false) } else if poff >= 0 { (poff, true) } else { continue };
        if chain % 4 != 0 || chain >= stride {
            continue;
        }
        out.push((
            f[0].to_ascii_lowercase(),
            RecordLayout {
                root: root as u32,
                entry: entry as u32,
                start: start as u32,
                stride: stride as u32,
                vc: vc as u32,
                pc: pc as u32,
                chain: chain as u32,
                by_prims,
                scale: if by_prims { scale.max(1) as u32 } else { 1 },
            },
        ));
    }
    out
}

fn layout_for(hash: &str) -> Option<RecordLayout> {
    static TABLE: std::sync::OnceLock<Vec<(String, RecordLayout)>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| parse_layouts(LAYOUTS)).iter().find(|(h, _)| hash.starts_with(h.as_str())).map(|(_, l)| *l)
}

/// Why a record buffer does or does not take the 64/64 variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fit {
    Yes,
    /// A record slot carries more than 64 vertices or primitives.
    Over64,
    /// The layout's running offset does not advance on this buffer's first records (another
    /// layout, or not records): the check is not trusted.
    NotConfirmed,
    /// Fewer bytes than one record past the start.
    Short,
}

/// The record check on a buffer's dwords (`d`, the whole buffer): every record slot from the
/// layout's start to the buffer's end has a vertex count and a primitive count <= 64, and the
/// running offset advances by the count on the first records (up to 8; the layout is this
/// buffer's). Pure: the unit tests and the in-game planted control call it directly.
pub(crate) fn fits(d: &[u32], l: &RecordLayout) -> Fit {
    let (start, stride) = (l.start as usize / 4, l.stride as usize / 4);
    if d.len() < start + stride {
        return Fit::Short;
    }
    let n = (d.len() - start) / stride;
    let at = |k: usize, off: u32| d[start + k * stride + off as usize / 4];
    for k in 0..n.min(8).saturating_sub(1) {
        let step = if l.by_prims { at(k, l.pc).wrapping_mul(l.scale) } else { at(k, l.vc) };
        if at(k + 1, l.chain).wrapping_sub(at(k, l.chain)) != step {
            return Fit::NotConfirmed;
        }
    }
    if (0..n).all(|k| at(k, l.vc) <= REPACK_MAX_U && at(k, l.pc) <= REPACK_MAX_U) { Fit::Yes } else { Fit::Over64 }
}

const REPACK_MAX_U: u32 = larp_shader::emit::mesh_repack::REPACK_MAX;

/// The variant's admission, counted per mesh draw of the switch: candidates = bound + each refusal.
const V_SEEN: usize = 0;
const V_BOUND: usize = 1;
const V_NO_LAYOUT: usize = 2;
const V_NOT_BOUND: usize = 3;
const V_NOT_PIECE: usize = 4;
const V_GPU_WRITTEN: usize = 5;
const V_OVER64: usize = 6;
const V_NOT_CONFIRMED: usize = 7;
const V_SHORT: usize = 8;
const V_COMPILING: usize = 9;
const V_NOT_ADMITTED: usize = 10;
/// Excluded by `LARP_MESH_SPLIT_GROUPS`: the runtime doubles every mesh dispatch on that switch,
/// and the variant's translation is not split.
const V_SPLIT: usize = 11;
/// User dword 13's bits 29..31 are not 0 (GPU-RECOMPILE-3): each group draws 2^s instances of
/// its record, so a record within 64/64 does not bound the group's outputs (a6a6: 16 x 6
/// vertices; c894: 2 x 64).
const V_SHIFTED: usize = 12;
static V: [std::sync::atomic::AtomicU64; 13] = [const { std::sync::atomic::AtomicU64::new(0) }; 13];

fn v_count(k: usize) {
    V[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The per-minute admission line (and the planted control, once, at the first draw).
fn v_report() {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    if last.is_none() {
        // The in-game positive control of the checker (shipping configuration): a fitting record
        // buffer must say Yes and the same buffer with one record planted at 65 vertices must not.
        let l = RecordLayout { root: 0, entry: 0, start: 0, stride: 16, vc: 0, pc: 4, chain: 8, by_prims: false, scale: 1 };
        let mut d = Vec::new();
        let mut off = 0u32;
        for k in 0..16u32 {
            let v = 20 + k;
            d.extend_from_slice(&[v, 30, off, 0]);
            off += v;
        }
        let ok = fits(&d, &l);
        d[4 * 9] = 65;
        let planted = fits(&d, &l);
        tracing::info!(target: "larp_gpu::mesh_repack", "mesh_repack variant PLANTED-CONTROL: fitting buffer {ok:?} (must be Yes), planted 65-vertex record {planted:?} (must be Over64)");
    }
    if last.is_some_and(|t| now.duration_since(t).as_secs() < 60) {
        return;
    }
    *last = Some(now);
    let g = |k: usize| V[k].load(Relaxed);
    let refused: u64 = (V_NO_LAYOUT..=V_SHIFTED).map(g).sum();
    tracing::info!(
        target: "larp_gpu::mesh_repack",
        "mesh_repack variant: candidates {} = bound 64/64 {} + no layout {} + records not bound {} + not a readable piece {} + written by a program {} + a record over 64 {} + layout not confirmed {} + short {} + variant compiling {} + not admitted {} + excluded by LARP_MESH_SPLIT_GROUPS {} + instance shift not 0 {}; unaccounted {}",
        g(V_SEEN), g(V_BOUND), g(V_NO_LAYOUT), g(V_NOT_BOUND), g(V_NOT_PIECE), g(V_GPU_WRITTEN), g(V_OVER64), g(V_NOT_CONFIRMED), g(V_SHORT), g(V_COMPILING), g(V_NOT_ADMITTED), g(V_SPLIT), g(V_SHIFTED),
        g(V_SEEN) as i64 - (g(V_BOUND) + refused) as i64,
    );
}

/// The record check's answers, by (piece address, making, re-fills, buffer va, size).
static FITS: Mutex<Option<HashMap<(u64, u64, u32, u64, u64), Fit>>> = Mutex::new(None);
/// The variant pipeline per (pipeline object, stage): queued on first use, `None` = not admitted.
static VARIANTS: Mutex<Option<HashMap<(usize, usize), std::sync::Arc<crate::pipeline::optional::Slot>>>> = Mutex::new(None);

/// The host pipeline a mesh draw runs with under `LARP_MESH_REPACK=variant`: the 64/64 variant of
/// `this`'s pipeline (stage `idx`'s program `shader`) when the record buffer its layout names
/// (`resolve(root, entry)` = the bound buffer's va and size) passes [`fits`] and the variant is
/// made; None (the pipeline as selected) otherwise. Counted every call.
pub(crate) fn select<'p>(
    this: usize,
    idx: usize,
    shader: &std::sync::Arc<crate::pipeline::Shader>,
    shift: Option<u32>,
    resolve: impl Fn(u32, u32) -> Option<(u64, u64)>,
) -> Option<&'p crate::pipeline::host::HostPipeline> {
    v_count(V_SEEN);
    v_report();
    if larp_shader::emit::xcost::split_groups() {
        v_count(V_SPLIT);
        return None;
    }
    // `shift`: user dword 13 where the program reads it (None: it does not).
    if shift.is_some_and(|s| s >> 29 != 0) {
        v_count(V_SHIFTED);
        return None;
    }
    let Some(l) = layout_for(&shader.hash) else {
        v_count(V_NO_LAYOUT);
        return None;
    };
    let Some((va, size)) = resolve(l.root, l.entry) else {
        v_count(V_NOT_BOUND);
        return None;
    };
    let Some((piece, id, fills, written)) = crate::pieces::generation(va) else {
        v_count(V_NOT_PIECE);
        return None;
    };
    if written {
        v_count(V_GPU_WRITTEN);
        return None;
    }
    let key = (piece, id, fills, va, size);
    let fit = kept_or_checked(&FITS, key, crate::pipeline::make::variant_no_wait(), |_, _| {}, || {
        let ptr = crate::pieces::readable_unwritten(va, size, crate::pieces::Reader::Map);
        let f = match ptr {
            Some(p) if p != va && size >= 4 => {
                // SAFETY: `readable_unwritten` gave the piece's system copy for [va, va+size).
                let d = unsafe { std::slice::from_raw_parts(p as *const u32, (size / 4) as usize) };
                fits(d, &l)
            }
            _ => Fit::Short,
        };
        (f, ptr.is_some() && same_generation(va, key.0, key.1, key.2))
    });
    match fit {
        Fit::Yes => {}
        Fit::Over64 => { v_count(V_OVER64); return None; }
        Fit::NotConfirmed => { v_count(V_NOT_CONFIRMED); return None; }
        Fit::Short => { v_count(V_SHORT); return None; }
    }
    let later = crate::pipeline::make::variant_no_wait();
    let mut g = VARIANTS.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    let slot = map
        .entry((this, idx))
        .or_insert_with(|| {
            let base = crate::pipeline::pending(this);
            let shader = shader.clone();
            optional_slot(later, &shader.hash.clone(), move || {
                let base = base?;
                let s64 = crate::pipeline::decl64_shader(&shader)?;
                tracing::info!(target: "larp_gpu::mesh_repack", hash = %shader.hash, "mesh_repack variant: records fit 64/64, variant queued (the program's own until made)");
                Some(crate::pipeline::make::shared(crate::pipeline::make::Pending::spec_of(&base, idx, s64)))
            })
        })
        .clone();
    // `LARP_VARIANT_NO_WAIT`: no other key waits behind this draw's ask (off: held, as before).
    let _held = if later {
        drop(g);
        None
    } else {
        Some(g)
    };
    let v = match slot.state() {
        crate::pipeline::optional::State::Prepared(v) => v,
        crate::pipeline::optional::State::Rejected => {
            v_count(V_NOT_ADMITTED);
            return None;
        }
        crate::pipeline::optional::State::Preparing => {
            v_count(V_COMPILING);
            return None;
        }
    };
    match crate::pipeline::make::ready_variant(v) {
        Some(hp) => {
            v_count(V_BOUND);
            slot.adopted();
            // SAFETY: the variant pending is kept in VARIANTS (its slot) for the process lifetime
            // (never removed), so its HostPipeline outlives any draw (as `spec::step`'s).
            Some(unsafe { std::mem::transmute::<&crate::pipeline::host::HostPipeline, &'p crate::pipeline::host::HostPipeline>(hp) })
        }
        None => {
            v_count(V_COMPILING);
            None
        }
    }
}

/// An optional variant's slot (`crate::pipeline::optional`): with `later`
/// (`LARP_VARIANT_NO_WAIT`) prepared on the variants' thread; else by this draw, now, as before.
fn optional_slot(
    later: bool,
    what: &str,
    prepare: impl FnOnce() -> Option<std::sync::Arc<crate::pipeline::make::Pending>> + Send + 'static,
) -> std::sync::Arc<crate::pipeline::optional::Slot> {
    if later {
        crate::pipeline::optional::Slot::later(what.to_owned(), prepare)
    } else {
        crate::pipeline::optional::Slot::now(prepare())
    }
}

/// Whether the piece holding `va` is still the one a record check read: the same piece, making
/// and re-fills, and no program declared to write it since.
fn same_generation(va: u64, piece: u64, id: u64, fills: u32) -> bool {
    crate::pieces::generation(va) == Some((piece, id, fills, false))
}

/// The answer kept in `map` for `key`, else `check`'s (`(answer, keep)`).
///
/// Off (`unlocked` false): `check` runs with the map locked and its answer is kept, as before.
/// With `LARP_VARIANT_NO_WAIT` (`unlocked`): `check` runs with the map unlocked, so a draw of
/// another key never waits behind this one's parse (TRANSLATOR-RESEARCH 4.2), and its answer is kept
/// only if `keep` (the buffer's generation still the one read, `same_generation`): an answer read
/// across a re-fill or a program's write is used for this draw alone, and the next draw checks
/// the buffer as it is then. Two draws of one key at once may both check; the first kept stays.
/// `room` makes room for `key` before a new answer is kept (off: before it is looked up).
fn kept_or_checked<K: Eq + std::hash::Hash + Copy, V: Clone>(
    map: &Mutex<Option<HashMap<K, V>>>,
    key: K,
    unlocked: bool,
    room: impl Fn(&mut HashMap<K, V>, &K),
    check: impl FnOnce() -> (V, bool),
) -> V {
    let mut g = map.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(HashMap::new);
    if !unlocked {
        room(m, &key);
        return m.entry(key).or_insert_with(|| check().0).clone();
    }
    if let Some(v) = m.get(&key) {
        return v.clone();
    }
    drop(g);
    let (v, keep) = check();
    if !keep {
        return v;
    }
    let mut g = map.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(HashMap::new);
    room(m, &key);
    m.entry(key).or_insert(v).clone()
}

// ---------------------------------------------------------------------------------------------
// `LARP_MESH_REPACK=split|split-loop` (GPU-RECOMPILE-3 route 1): the meshlet split. A draw of a
// program of the group-mod-count family (the console group g reads record g mod n, instance g / n,
// when user dword 13's bits 29..31 are 0: CODE, tools/native-gen/mesh_counts.py) whose record
// buffer (descriptor table root 1, entry per program) is a layer-readable piece nothing on the card
// writes: the buffer is cut on the CPU into exactly K in-order runs of <=64 vertices and <=64
// primitives per record (`split_padded`, degenerate padding; K <= 4), put once in card memory
// (cached by content), bound in place of the table entry, and the draw runs the program's split
// form (64 threads, 64/64 declared) behind an amplification stage that runs K mesh groups per
// console group with payload {g, K}: group gK+j reads record K(g mod n)+j, instance g/n unchanged.
// No card pass per draw and no indirect-argument rewrite (the DC-ARCH-1 split groups loss came
// from a clamp pass + barrier before every indirect mesh draw, draw.rs mesh_double).
// ---------------------------------------------------------------------------------------------

/// Whether the split form is asked (`LARP_MESH_REPACK=split` or `=split-loop`).
pub(crate) fn split_on() -> bool {
    let r = larp_shader::emit::xcost::repack();
    r == larp_shader::emit::xcost::REPACK_SPLIT || r == larp_shader::emit::xcost::REPACK_SPLIT_LOOP
}

fn split_loop() -> bool {
    larp_shader::emit::xcost::repack() == larp_shader::emit::xcost::REPACK_SPLIT_LOOP
}

/// The programs the split acts on when `LARP_MESH_REPACK_ONLY` is unset: the ones whose split form
/// is faster on their own census records offline (GPU-RECOMPILE-3 sec. 01, MEASURED): df4b (n4
/// Nsight 4,058 -> 1,213 us, x2 1.67x / 1.74x) and 56a8 loop-only (x1 1.19x). 89a6 / fe66 / ff2a are
/// exact but were flat or slower on their own records (n4 0.73-1.09x, x2 0.65-0.78x) and the ON arm
/// of larp-occsplit2 (play-occ2-on, card 98 % busy) was slower with them in; they run only when
/// named (`LARP_MESH_REPACK_ONLY=all` or their hash) until the in-game card times say otherwise.
const ACTS_DEFAULT: [&str; 2] = ["df4b2c7798c14c90", "56a84ca73fca9a9c"];

/// `LARP_MESH_REPACK_ONLY`'s value as the programs it names: None = every program the switch can
/// act on (`all`); unset or empty = [`ACTS_DEFAULT`]; else hash prefixes split at commas,
/// semicolons or spaces. Read per run; no cache key follows it (the split forms are pipelines of
/// their own, keyed by their form: P0b), so choosing other programs translates nothing again.
fn acts_from(v: Option<&str>) -> Option<Vec<String>> {
    match v.map(str::trim) {
        None | Some("") => Some(ACTS_DEFAULT.iter().map(|h| (*h).to_owned()).collect()),
        Some(x) if x.eq_ignore_ascii_case("all") => None,
        Some(x) => Some(
            x.split(|c: char| c == ',' || c == ';' || c.is_whitespace()).filter(|t| !t.is_empty()).map(str::to_ascii_lowercase).collect(),
        ),
    }
}

/// Whether the split acts on program `hash` in this run (`LARP_MESH_REPACK_ONLY`, [`acts_from`]).
pub(crate) fn acts_on(hash: &str) -> bool {
    static ACTS: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    let acts = ACTS.get_or_init(|| acts_from(std::env::var("LARP_MESH_REPACK_ONLY").ok().as_deref()));
    acts.as_ref().is_none_or(|list| list.iter().any(|p| hash.starts_with(p.as_str())))
}

/// `LARP_MESH_REPACK_K1=decl64` (RECOMPILE-REVIEW-1; default off = byte-identical): a draw of a
/// [`K1_PROVEN`] program whose record buffer is already within 64/64 (the cut would be K = 1,
/// [`S_K_ONE`]) runs the program's 64/64 variant (`translate_decl64`: the declaration lowered,
/// nothing else) in place of its own form: no amplification stage, no record cut, no rebinding,
/// the group count the title's. Read per run; the variant is a pipeline of its own keyed by its
/// form (`form_digest("larp-mesh-repack-variant-decl64")`), so no cache key follows the switch.
pub(crate) fn k1_decl64() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| k1_from(std::env::var("LARP_MESH_REPACK_K1").ok().as_deref()))
}

/// `LARP_MESH_REPACK_K1`'s value: on for `decl64`, `1`, `on` (case ignored); off otherwise.
fn k1_from(v: Option<&str>) -> bool {
    matches!(v.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("decl64" | "1" | "on"))
}

/// Programs whose 64/64 declaration at 128 threads is exact AND faster on records within 64/64
/// (MEASURED, GPU-RECOMPILE-3 t1/t2 harness logs, census records cut to runs <= 64/64, same
/// group count: form B = the program's own 128/128 form, form C = the declaration lowered; both
/// geometry EQUAL to A, plants caught; card time B -> C a call): df4b 2.10x (4 cases), 89a6 1.36x
/// / 1.06x (x2 each), fe66 1.47x / 1.11x, 5bd9 1.18x / 1.21x. ff2a is exact but flat (0.91-1.01x,
/// 3 cases): left out (I_Lim, cost). CODE: harness form C lowers through the same
/// `repack_lowers` branch of lower.rs as `with_decl64`. On such records every count is <= 64
/// and no lane writes a vertex or primitive slot at or past 64, so the lowered declaration
/// reserves only slots nothing writes. a6a6 / c894 are left out: their draws are instance-packed
/// (s > 0, 2^s instances a group: a record within 64/64 does not bound the group's outputs).
/// Admission also takes the program's user dword 13 at values its split form was proven on
/// ([`split_ud13_admits`], s = 0 only).
const K1_PROVEN: [&str; 4] = ["89a622617919c92a", "fe660f2d6d57de76", "df4b2c7798c14c90", "5bd95fdec765c0d6"];

fn k1_proven(hash: &str) -> bool {
    K1_PROVEN.iter().any(|h| hash.starts_with(h))
}

/// The group-mod-count family and the table entry of its records (table root [`SPLIT_ROOT`]).
/// 9037 / adc5 read the record at entry 5 too, but their lanes write past the record's counts and
/// the 64/64 forms change their geometry on the title's data (t2, occ_mesh_title_split): their
/// group -> record mapping is not decoded (U_Lim), so they are left out.
/// Only programs whose split form the title-data harness proved exact with the plant caught
/// (t1/t2, GPU-RECOMPILE-3 sec. 2b) are here. a6a6 (12-11 22:0x): its shift form at d = 1 is
/// exact on both census records (x1: 2509467500 s = 4, 250bb1fc00 s = 3, all and cut, plants
/// caught; the earlier "A draws nothing" was the harness reading the instance end from the input
/// pattern), and it is admitted for s >= 2 only ([`SPLIT_UD13`]: no s = 0 case was seen). Out:
/// c894 (its census draws have s = 1, whose split form drops the instance end: x1 c894 cut
/// DIFFERS 4,040 vs 4,034, and 66x slower), 9b33 (exact, slower: x1 0.47x / 0.77x),
/// 0a2e / 56a8 (not group mod count; the wave split is not exact either, w1).
const SPLIT_PROGRAMS: [(&str, u32); 6] = [
    ("89a622617919c92a", 6),
    ("fe660f2d6d57de76", 6),
    ("df4b2c7798c14c90", 3),
    ("ff2afa5e9a460ff0", 4),
    ("5bd95fdec765c0d6", 4),
    ("a6a6702e5c2a8ba9", 3),
];
/// Programs that keep the plain split under `split-loop` (the loop form measured slower:
/// ff2a 250cabb700 L 0.17x of A while S is 1.82x, t2; a6a6 x1 L 0.77-0.82x while S is 0.71-2.20x).
const SPLIT_NO_LOOP: [&str; 2] = ["ff2afa5e9a460ff0", "a6a6702e5c2a8ba9"];

/// Whether `hash`'s split form also loops (`LARP_MESH_REPACK=split-loop`, not [`SPLIT_NO_LOOP`]).
fn loop_for(hash: &str) -> bool {
    split_loop() && !SPLIT_NO_LOOP.iter().any(|h| hash.starts_with(h))
}
pub(crate) const SPLIT_ROOT: u8 = 1;
/// The wave-split family (`larp_shader::emit::translate_split64_wave`): programs whose record is
/// not group mod count (they read no meshlet record table, or pick by list), run as K = 2 mesh
/// groups of 64 threads, sub-group j = console wave j; no data is cut. Only programs whose wave
/// form the title-data harness proved exact (occ_mesh_title_split, LARP_RD_FORM=wave) are here.
/// None yet (w1, MEASURED 12-11 20:4x): 56a8 draws 9 of its 128 primitives a group across the
/// two waves (culled in this form: 110 vs 119 covering triangles a group); 0a2e differs too.
const WAVE_PROGRAMS: [&str; 0] = [];
/// The `d` of a split form that marks the wave split (no instance shift is that large).
pub(crate) const WAVE_D: u32 = 8;
/// Route 2 alone under `LARP_MESH_REPACK=split-loop` (`larp_shader::emit::translate_mesh_loop`):
/// programs whose records are not group mod count, so no split form is exact (56a8, 0a2e: the
/// record split and the wave split both change their geometry, t2 / w1), run their own form
/// (128/128, their own groups, nothing rebound, no amplification stage) with the mesh loop
/// forced: fewer live registers, the draw otherwise as the title made it. Only programs whose
/// loop form the title-data harness proved exact with the plant caught are here
/// (occ_mesh_title_split, LARP_RD_FORM=loop; GPU-RECOMPILE-3 sec. 2g).
/// MEASURED x1 (12-11 21:4x, occ-harness-x1 cf57c2bf, LARP_RD_FORM=loop): 56a8 250dbefc00 EXACT
/// (487,424 covering triangles equal, plant caught), 1,168 -> 981 us (1.19x); 0a2e NOT exact on
/// both census cases (250383f300: 94,017 vs 94,420 covering triangles; 25283d0e00: 95,355 vs
/// 94,938), so 0a2e keeps its own form.
const LOOP_ONLY_PROGRAMS: [&str; 1] = ["56a84ca73fca9a9c"];
/// The `d` of a split form that marks route 2 alone (K = 1, no amplification stage).
pub(crate) const LOOP_D: u32 = 9;

pub(crate) fn split_loop_only(hash: &str) -> bool {
    split_loop() && LOOP_ONLY_PROGRAMS.iter().any(|h| hash.starts_with(h))
}

/// The programs `LARP_MESH_REPACK`'s current value acts on (printed once at the first mesh draw):
/// the split family (with its table entry and whether it loops), the wave family, and under
/// `split-loop` the loop-only family.
pub(crate) fn split_programs_line() -> String {
    let split: Vec<String> = SPLIT_PROGRAMS
        .iter()
        .filter(|(h, _)| acts_on(h))
        .map(|(h, e)| format!("{h}(entry {e}{}{})", if loop_for(h) { ", split-loop" } else { ", split" }, if SHIFT_PROVEN.contains(h) { ", shift form" } else { "" }))
        .collect();
    let loops: Vec<&str> = if split_loop() { LOOP_ONLY_PROGRAMS.iter().copied().filter(|h| acts_on(h)).collect() } else { Vec::new() };
    let left: Vec<&str> = SPLIT_PROGRAMS.iter().map(|(h, _)| *h).chain(LOOP_ONLY_PROGRAMS).filter(|h| !acts_on(h)).collect();
    format!(
        "split [{}] wave [{}] loop-only [{}]; proven but not chosen by LARP_MESH_REPACK_ONLY [{}]; LARP_MESH_REPACK_K1 64/64 on records within 64/64 [{}]",
        split.join(" "),
        WAVE_PROGRAMS.join(" "),
        loops.join(" "),
        left.join(" "),
        if k1_decl64() { K1_PROVEN.join(" ") } else { "off".to_owned() }
    )
}

pub(crate) fn split_wave(hash: &str) -> bool {
    WAVE_PROGRAMS.iter().any(|h| hash.starts_with(h))
}
/// The user dword whose bits 29..31 scale the group's instance (must be 0 for the split).
pub(crate) const SPLIT_SHIFT_DWORD: u32 = 13;
/// Card bytes the cut buffers may hold in all (past it a draw keeps its own form, counted).
const SPLIT_BUDGET: u64 = 64 << 20;

/// A cut record buffer in card memory: its bytes and the runs each record became.
pub(crate) struct SplitBuf {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) len: u64,
    pub(crate) k: u32,
}

/// What a split draw binds: the cut buffer in place of entry `entry` of the table at root `root`
/// (None: an instance-packed draw, whose records are bound as they are).
pub(crate) struct SplitBind {
    pub(crate) root: u8,
    pub(crate) entry: u32,
    pub(crate) buf: Option<std::sync::Arc<SplitBuf>>,
}

/// How a record buffer splits: cut into K runs a record (`Cut`), or, for an instance-packed draw
/// of one record, its 2^s instances in K = 2^d parts (`Shift(d)`).
#[derive(Clone)]
enum Plan {
    Cut(std::sync::Arc<SplitBuf>),
    Shift(u32),
}

/// Programs whose shift form (instance-packed draw: user dword 13 bits 29..31 = s > 0, one
/// record, K = 2 sub-groups at s - 1, [`split_plan`]) runs. Every other program's instance-packed
/// draws keep the program's own form (counted [`S_SHIFT_UNPROVEN`]).
/// Priority 0 (12-11 21:1x, black/white skin under `split-loop`; GPU-RECOMPILE-3 sec. 00): the
/// form the game ran then lowered s by d = 1 or 2 for any s >= 1. The console group (IR fe66
/// %30-%355, %15843-%15849) draws instances base .. min(base + 2^s, end) with base = g << s, and
/// only when count x vertices and count x primitives are both in 1..=128 (else one culled
/// primitive); at s = 0 it takes another path that reads no instance end at all. So:
/// - s = 1 (sub-groups at s = 0) draws the instances past the end (x2, census records cut to one
///   record, ud13 = s << 29 | bit 27 | offset, end poked 5 short: fe66/df4b/89a6/ff2a p2-s1-cut
///   and p8-s1-cut all DIFFER, e.g. 16,384 vs 16,374 covering triangles);
/// - d = 2 passes groups the console kills at > 128 (x2 df4b/89a6/ff2a p8-s3: 262,144 covering
///   triangles where the console draws 0);
/// - d = 1 with s >= 2 is the console's own test at half size (2^(s-1) x v <= 64 iff
///   2^s x v <= 128), and a sub-group wholly past the end wraps its count and dies: EXACT in every
///   x2 case of fe66/df4b/89a6/ff2a (p2/p8, s 2..3, all and cut: covering triangles equal, the
///   only difference one collapsed (0, 0, 0) primitive per dead sub-group, which covers nothing)
///   and on a6a6's census records (x1); plants caught everywhere; model test below.
/// Of those, the ones not slower (geometric mean of the S card ratio over the x1/x2 d = 1 cases):
/// df4b 1.07x, 89a6 1.06x, a6a6 1.25x. Exact but slower, so kept on their own form (I_Lim, cost):
/// fe66 0.98x, ff2a 0.80x.
const SHIFT_PROVEN: [&str; 3] = ["df4b2c7798c14c90", "89a622617919c92a", "a6a6702e5c2a8ba9"];

/// Per family program, the bits of user dword 13 that must be 0 for its split form at s = 0
/// (None: no s = 0 draw was proven, only the shift form): a draw with any of them set keeps the
/// program's own form (counted [`S_UD13_UNPROVEN`]). The shift form always needs bit 28 at 0 (no
/// case had it). MEASURED x2 (12-11 21:4x): fe66/df4b/89a6/ff2a with bit 27 and an instance-table
/// offset at s = 0 are EXACT (s0-bit27: covering triangles equal, plants caught; IR fe66 %278:
/// the offset is read only when s > 0), so for them only bit 28 must be 0; 5bd9 (no instance shift,
/// reads the dword as its own flags) with bit 27 set DIFFERS (452,014 vs 316,150 covering
/// triangles), and with s > 0 too (twice its triangles), so 5bd9 keeps dword 13 = 0.
const SPLIT_UD13: [(&str, Option<u32>); 6] = [
    ("89a622617919c92a", Some(1 << 28)),
    ("fe660f2d6d57de76", Some(1 << 28)),
    ("df4b2c7798c14c90", Some(1 << 28)),
    ("ff2afa5e9a460ff0", Some(1 << 28)),
    ("5bd95fdec765c0d6", Some(u32::MAX)),
    ("a6a6702e5c2a8ba9", None),
];

/// Whether `hash`'s split form is proven for user dword 13 = `ud13` (refusal reason otherwise).
pub(crate) fn split_ud13_admits(hash: &str, ud13: u32) -> Result<(), usize> {
    if ud13 >> 29 != 0 {
        if !SHIFT_PROVEN.iter().any(|h| hash.starts_with(h)) {
            return Err(S_SHIFT_UNPROVEN);
        }
        return if ud13 & 1 << 28 != 0 { Err(S_UD13_UNPROVEN) } else { Ok(()) };
    }
    match SPLIT_UD13.iter().find(|(h, _)| hash.starts_with(h)).map_or(Some(u32::MAX), |&(_, m)| m) {
        Some(mask) if ud13 & mask == 0 => Ok(()),
        _ => Err(S_UD13_UNPROVEN),
    }
}

pub(crate) fn split_entry(hash: &str) -> Option<u32> {
    SPLIT_PROGRAMS.iter().find(|(h, _)| hash.starts_with(h)).map(|&(_, e)| e)
}

const S_SEEN: usize = 0;
const S_BOUND: usize = 1;
const S_NOT_FAMILY: usize = 2;
const S_SHIFTED: usize = 3;
const S_NOT_BOUND: usize = 4;
const S_NOT_PIECE: usize = 5;
const S_GPU_WRITTEN: usize = 6;
const S_NOT_DECODED: usize = 7;
const S_OVER_K: usize = 8;
const S_BUDGET: usize = 9;
const S_COMPILING: usize = 10;
const S_NOT_ADMITTED: usize = 11;
const S_SPLIT_GROUPS: usize = 12;
const S_NO_SLOT: usize = 13;
/// Instance-packed (s > 0) with more than one record: the sub-group's record is not proven.
const S_PACKED_MANY: usize = 14;
/// Instance-packed (s > 0) for a program whose shift form ([`SHIFT_PROVEN`]) is not proven on
/// the title's data (GPU-RECOMPILE-3 priority 0, 12-11 21:2x: the user saw black/white skin with
/// `split-loop` while 252,001 of 1,514,752 bound split draws ran the shift form of programs whose
/// census cases all had user dword 13 = 0; that form had never run in their exactness test).
const S_SHIFT_UNPROVEN: usize = 15;
/// User dword 13 outside the values the program's split form was proven on ([`SPLIT_UD13`]).
const S_UD13_UNPROVEN: usize = 16;
/// Instance-packed with no exact shift form ([`split_plan`]): s = 1 (the sub-groups would run at
/// s = 0, a path that reads no instance end), or a full group over 128 vertices or primitives
/// (the console kills it; sub-groups of 64 would draw it).
const S_SHIFT_INEXACT: usize = 17;
/// Records already within 64/64 (the cut is K = 1): an amplification stage would split nothing
/// and only add its cost (play-occ2-on: fe66 ran such a form), so the draw keeps its own form.
const S_K_ONE: usize = 18;
/// A program the switch can act on that `LARP_MESH_REPACK_ONLY` did not choose ([`acts_on`]).
const S_NOT_CHOSEN: usize = 19;
static S: [std::sync::atomic::AtomicU64; 20] = [const { std::sync::atomic::AtomicU64::new(0) }; 20];
/// The admission line is considered once every this many candidates (then at most once a minute):
/// the per-draw path takes no lock and reads no clock (~6,500 candidates a frame in play-occ2-on).
const REPORT_EVERY: u64 = 1 << 16;
/// Bound split draws that are instance-packed (of `S_BOUND`).
static S_PACKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Bound split draws in the wave split (of `S_BOUND`).
static S_WAVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Bound draws in route 2 alone (loop-only family, of `S_BOUND`).
static S_LOOP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Bound draws of `LARP_MESH_REPACK_K1`: the 64/64 variant on records within 64/64, no
/// amplification stage (of `S_BOUND`).
static S_K1: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn s_count(k: usize) {
    S[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// A bind the draw selected could not take a list slot (counted after the selection).
pub(crate) fn split_no_slot() {
    S[S_BOUND].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    s_count(S_NO_SLOT);
}

/// The data cut's in-game positive control (shipping configuration, once): a buffer of three
/// records (128/128, 64/64, 100/30) cuts into K = 2 runs each with the triangles kept, and the
/// group mapping with the sub-group dropped (the plant) reads another record.
pub(crate) fn split_control() -> (bool, bool) {
    use larp_shader::emit::mesh_repack::{covering_triangles, split_group_record, split_padded, TitleMeshlets, TitleRecord};
    let rec = |v: usize, p: usize, base: u16| TitleRecord {
        hi: 0,
        w2: 0,
        w3: 0,
        refs: (0..v as u16).map(|i| base + i).collect(),
        prims: (0..p as u32).map(|i| (i % v as u32) | ((i + 1) % v as u32) << 7 | ((i + 2) % v as u32) << 14).collect(),
    };
    let m = TitleMeshlets { flags: 0, records: vec![rec(128, 128, 0), rec(64, 64, 200), rec(100, 30, 400)] };
    let ok = match split_padded(&m, 64, 64, 4) {
        // a 128/128 record needs >= 2 runs (3 here: its wrap-around triangles reach back to vertex 0)
        Some((s, k)) => (2..=4).contains(&k) && s.records.len() == 3 * k && covering_triangles(&s) == covering_triangles(&m)
            && s.records.iter().all(|r| r.refs.len() <= 64 && r.prims.len() <= 64),
        None => false,
    };
    let planted_differs = split_group_record(1, 1, 2, 3) != split_group_record(1, 0, 2, 3);
    (ok, planted_differs)
}

fn s_report() {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    if last.is_none() {
        let (ok, planted) = split_control();
        tracing::info!(target: "larp_gpu::mesh_repack", "mesh_repack split PROGRAMS ({}): {}", if split_loop() { "split-loop" } else { "split" }, split_programs_line());
        tracing::info!(target: "larp_gpu::mesh_repack", "mesh_repack split PLANTED-CONTROL: cut of 128/128 + 64/64 + 100/30 into K=2 keeps the triangles {ok} (must be true), dropped sub-group reads another record {planted} (must be true)");
    }
    if last.is_some_and(|t| now.duration_since(t).as_secs() < 60) {
        return;
    }
    *last = Some(now);
    let g = |k: usize| S[k].load(Relaxed);
    let refused: u64 = (S_NOT_FAMILY..=S_NOT_CHOSEN).map(g).sum();
    tracing::info!(
        target: "larp_gpu::mesh_repack",
        "mesh_repack split{}: candidates {} = bound split {} (of them instance-packed {}, wave split {}, loop-only {}, 64/64 without amplification (LARP_MESH_REPACK_K1) {}) + not the group-mod-count family {} + instance shift not observed {} + instance-packed with several records {} + records not bound {} + not a readable piece {} + written by a program {} + records not decoded {} + a record over 4 runs {} + card budget {} MB reached {} + split compiling {} + not admitted {} + excluded by LARP_MESH_SPLIT_GROUPS {} + no list slot {} + instance-packed, shift form not proven {} + user dword 13 outside the proven values {} + instance-packed with no exact shift form (s 1, or a group over 128) {} + records already within 64/64 (K 1) {} + not chosen by LARP_MESH_REPACK_ONLY {}; unaccounted {}; card bytes {}",
        if split_loop() { "-loop" } else { "" },
        g(S_SEEN), g(S_BOUND), S_PACKED.load(Relaxed), S_WAVE.load(Relaxed), S_LOOP.load(Relaxed), S_K1.load(Relaxed), g(S_NOT_FAMILY), g(S_SHIFTED), g(S_PACKED_MANY), g(S_NOT_BOUND), g(S_NOT_PIECE), g(S_GPU_WRITTEN), g(S_NOT_DECODED), g(S_OVER_K),
        SPLIT_BUDGET >> 20, g(S_BUDGET), g(S_COMPILING), g(S_NOT_ADMITTED), g(S_SPLIT_GROUPS), g(S_NO_SLOT), g(S_SHIFT_UNPROVEN), g(S_UD13_UNPROVEN), g(S_SHIFT_INEXACT), g(S_K_ONE), g(S_NOT_CHOSEN),
        g(S_SEEN) as i64 - (g(S_BOUND) + refused) as i64,
        SPLIT_BYTES.load(Relaxed),
    );
}

static SPLIT_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The cut buffers by (piece address, making, re-fills, va, size); `None`: refused (the reason
/// counted again at each use).
static SPLIT_BUFS: Mutex<Option<HashMap<(u64, u64, u32, u64, u64, u32), Result<Plan, usize>>>> = Mutex::new(None);
/// The same cut bytes share one card buffer (by content).
static SPLIT_BY_CONTENT: Mutex<Option<HashMap<[u8; 32], std::sync::Arc<SplitBuf>>>> = Mutex::new(None);
/// `LARP_MESH_REPACK_K1` for a program the split did not choose: whether the buffer's records
/// are within 64/64 at s = 0, by the same key as [`SPLIT_BUFS`] (no card buffer made).
static K1_FITS: Mutex<Option<HashMap<(u64, u64, u32, u64, u64, u32), bool>>> = Mutex::new(None);

/// Most entries [`K1_FITS`] holds: buffer generations come and go and none is ever given back, so
/// past this the map is emptied and the buffers still drawn are checked again (one parse each).
const K1_FITS_CAP: usize = 1 << 16;

/// Makes room for `key` in [`K1_FITS`]: empties a full map unless `key` is already in it.
fn k1_room<K: std::hash::Hash + Eq, V>(map: &mut HashMap<K, V>, key: &K) {
    if map.len() >= K1_FITS_CAP && !map.contains_key(key) {
        map.clear();
    }
}

/// Whether the title's record buffer `d` decodes ([`larp_shader::emit::mesh_repack::parse_title`]:
/// the running offsets and header totals hold) and every record has <= 64 vertices and <= 64
/// primitives: exactly when [`split_buffer`]'s cut is K = 1 ([`S_K_ONE`]).
fn records_fit64(d: &[u8]) -> bool {
    use larp_shader::emit::mesh_repack::{parse_title, REPACK_MAX};
    parse_title(d).is_ok_and(|m| m.records.iter().all(|r| r.refs.len() <= REPACK_MAX as usize && r.prims.len() <= REPACK_MAX as usize))
}

/// `LARP_MESH_REPACK_K1`: the 64/64 variant of `this`'s pipeline (stage `idx`, program `shader`,
/// `crate::pipeline::decl64_shader`), shared with `LARP_MESH_REPACK=variant`'s ([`VARIANTS`]: the
/// same form), once made; the bind changes no table entry (`buf` None: the title's records).
fn k1_variant<'p>(
    this: usize,
    idx: usize,
    shader: &std::sync::Arc<crate::pipeline::Shader>,
    entry: u32,
) -> Option<(&'p crate::pipeline::host::HostPipeline, SplitBind)> {
    let later = crate::pipeline::make::variant_no_wait();
    let mut g = VARIANTS.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    let slot = map
        .entry((this, idx))
        .or_insert_with(|| {
            let base = crate::pipeline::pending(this);
            let shader = shader.clone();
            optional_slot(later, &shader.hash.clone(), move || {
                let base = base?;
                let s64 = crate::pipeline::decl64_shader(&shader)?;
                tracing::info!(target: "larp_gpu::mesh_repack", hash = %shader.hash, "mesh_repack split K1: records within 64/64, the 64/64 variant queued (the program's own until made)");
                Some(crate::pipeline::make::shared(crate::pipeline::make::Pending::spec_of(&base, idx, s64)))
            })
        })
        .clone();
    // `LARP_VARIANT_NO_WAIT`: no other key waits behind this draw's ask (off: held, as before).
    let _held = if later {
        drop(g);
        None
    } else {
        Some(g)
    };
    let v = match slot.state() {
        crate::pipeline::optional::State::Prepared(v) => v,
        crate::pipeline::optional::State::Rejected => {
            s_count(S_NOT_ADMITTED);
            return None;
        }
        crate::pipeline::optional::State::Preparing => {
            s_count(S_COMPILING);
            return None;
        }
    };
    match crate::pipeline::make::ready_variant(v) {
        Some(hp) => {
            s_count(S_BOUND);
            S_K1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            slot.adopted();
            // SAFETY: as `select`: the pending is kept in VARIANTS for the process lifetime.
            let hp = unsafe { std::mem::transmute::<&crate::pipeline::host::HostPipeline, &'p crate::pipeline::host::HostPipeline>(hp) };
            Some((hp, SplitBind { root: SPLIT_ROOT, entry, buf: None }))
        }
        None => {
            s_count(S_COMPILING);
            None
        }
    }
}

/// The split pipeline per (pipeline object, stage, K).
static SPLIT_VARIANTS: Mutex<Option<HashMap<(usize, usize, u32, u32), std::sync::Arc<crate::pipeline::optional::Slot>>>> = Mutex::new(None);

/// Whether a plan (or refusal) is kept for its buffer. Every one is (RECOMPILE-REVIEW-1 P1): a
/// card-budget refusal was re-tried at every draw ("a later piece may find room"), but no cut
/// buffer is ever given back (SPLIT_BUFS / SPLIT_BY_CONTENT never shrink, SPLIT_BYTES never
/// falls), so after the budget was reached (play-occ2-on: card bytes 3.6 -> 6.6 -> 10.8 -> 14.8 MB
/// in minutes 1-4, 64 MB at ~17 min) every family draw of a buffer not yet cut re-ran
/// parse_title + split_padded + write_title + blake3 on the submitting thread, per draw.
fn keeps(_plan: &Result<Plan, usize>) -> bool {
    true
}

/// The plan for the title's records `d` at instance shift `s`.
fn split_plan(d: &[u8], s: u32) -> Result<Plan, usize> {
    if s == 0 {
        return split_buffer(d).map(Plan::Cut);
    }
    let m = larp_shader::emit::mesh_repack::parse_title(d).map_err(|_| S_NOT_DECODED)?;
    if m.records.len() != 1 {
        return Err(S_PACKED_MANY);
    }
    let r = &m.records[0];
    // Exact only at d = 1 with s >= 2 and the half group within 64/64, which is the console's own
    // live test (count x vertices, count x primitives <= 128) for a full group ([`SHIFT_PROVEN`]).
    if s < 2 || (r.refs.len() << (s - 1)) > 64 || (r.prims.len() << (s - 1)) > 64 {
        return Err(S_SHIFT_INEXACT);
    }
    Ok(Plan::Shift(1))
}

/// The cut record buffer of the title's records `d` (bytes), made on the card; Err(reason).
fn split_buffer(d: &[u8]) -> Result<std::sync::Arc<SplitBuf>, usize> {
    use larp_shader::emit::mesh_repack::{parse_title, split_padded, write_title, REPACK_MAX};
    let m = parse_title(d).map_err(|_| S_NOT_DECODED)?;
    let (cut, k) = split_padded(&m, REPACK_MAX as usize, REPACK_MAX as usize, 4).ok_or(S_OVER_K)?;
    if k == 1 {
        return Err(S_K_ONE);
    }
    let bytes = write_title(&cut);
    let digest = *blake3::hash(&bytes).as_bytes();
    let mut by = SPLIT_BY_CONTENT.lock().unwrap_or_else(|e| e.into_inner());
    let by = by.get_or_insert_with(HashMap::new);
    if let Some(b) = by.get(&digest) {
        return Ok(b.clone());
    }
    let len = (bytes.len() as u64).next_multiple_of(256);
    if SPLIT_BYTES.load(std::sync::atomic::Ordering::Relaxed) + len > SPLIT_BUDGET {
        return Err(S_BUDGET);
    }
    let host = crate::host::host().ok_or(S_BUDGET)?;
    let (buffer, ptr) = host
        .card_mapped_buffer_as(crate::hostmem::Pool::Geometry, len, false)
        .or_else(|| host.upload_buffer(crate::hostmem::Pool::Geometry, len))
        .ok_or(S_BUDGET)?;
    // SAFETY: the mapping spans `len` >= bytes.len() bytes; no list reads it before this returns.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        std::ptr::write_bytes(ptr.add(bytes.len()), 0, (len as usize) - bytes.len());
    }
    SPLIT_BYTES.fetch_add(len, std::sync::atomic::Ordering::Relaxed);
    let b = std::sync::Arc::new(SplitBuf { buffer, len, k: k as u32 });
    by.insert(digest, b.clone());
    Ok(b)
}

/// The host pipeline and the record binding a mesh draw runs with under `LARP_MESH_REPACK=split`:
/// the split form of `this`'s pipeline (stage `idx`'s program `shader`, K from the cut) when the
/// program is of the family, `shift` (user dword 13, None: not observed) has bits 29..31 at 0,
/// and the record buffer `resolve(root, entry)` names is a readable piece no program writes that
/// cuts into <= 4 runs a record; None otherwise (the pipeline as selected). Counted every call.
pub(crate) fn split_select<'p>(
    this: usize,
    idx: usize,
    shader: &std::sync::Arc<crate::pipeline::Shader>,
    shift: Option<u32>,
    resolve: impl Fn(u32, u32) -> Option<(u64, u64)>,
) -> Option<(&'p crate::pipeline::host::HostPipeline, SplitBind)> {
    // The report first (it reads the counts without this draw), only every REPORT_EVERY candidates:
    // no lock and no clock on the per-draw path.
    if S[S_SEEN].load(std::sync::atomic::Ordering::Relaxed) % REPORT_EVERY == 0 {
        s_report();
    }
    s_count(S_SEEN);
    if larp_shader::emit::xcost::split_groups() {
        s_count(S_SPLIT_GROUPS);
        return None;
    }
    // The wave split: no record is cut or rebound, K = 2 (a bind without a buffer changes no
    // table entry).
    let chosen = acts_on(&shader.hash);
    if split_wave(&shader.hash) {
        if !chosen {
            s_count(S_NOT_CHOSEN);
            return None;
        }
        return split_variant(this, idx, shader, None, 2, WAVE_D);
    }
    // Route 2 alone (`split-loop` only): the program's own form looped, nothing rebound, K = 1.
    if split_loop_only(&shader.hash) {
        if !chosen {
            s_count(S_NOT_CHOSEN);
            return None;
        }
        return split_variant(this, idx, shader, None, 1, LOOP_D);
    }
    let Some(entry) = split_entry(&shader.hash) else {
        s_count(S_NOT_FAMILY);
        return None;
    };
    // `LARP_MESH_REPACK_K1`: a proven program not chosen for the split still takes the 64/64
    // variant on records within 64/64 (it adds no amplification stage); every other buffer of it
    // is counted as not chosen below, before any record is cut.
    let k1 = k1_decl64() && k1_proven(&shader.hash);
    if !chosen && !k1 {
        s_count(S_NOT_CHOSEN);
        return None;
    }
    let Some(ud13) = shift else {
        s_count(S_SHIFTED);
        return None;
    };
    if let Err(why) = split_ud13_admits(&shader.hash, ud13) {
        s_count(why);
        return None;
    }
    let s = ud13 >> 29;
    let Some((va, size)) = resolve(u32::from(SPLIT_ROOT), entry) else {
        s_count(S_NOT_BOUND);
        return None;
    };
    let Some((piece, id, fills, written)) = crate::pieces::generation(va) else {
        s_count(S_NOT_PIECE);
        return None;
    };
    if written {
        s_count(S_GPU_WRITTEN);
        return None;
    }
    let key = (piece, id, fills, va, size, s);
    // Whether every title record of this buffer is within 64/64 (s = 0), by [`K1_FITS`]. The
    // split's K = 1 refusal is NOT that: [`split_padded`] keeps only the vertices a record's
    // primitives use, so a record of 65 vertices of which 12 are used is K = 1 there, while the
    // program itself still writes all 65 (unit test: (65, 10)).
    let k1_fits = || {
        kept_or_checked(&K1_FITS, key, crate::pipeline::make::variant_no_wait(), k1_room, || {
            let ptr = crate::pieces::readable_unwritten(va, size, crate::pieces::Reader::Map);
            let fit = match ptr {
                Some(p) if p != va && size >= 28 => {
                    // SAFETY: `readable_unwritten` gave the piece's system copy for [va, va+size).
                    let d = unsafe { std::slice::from_raw_parts(p as *const u8, size as usize) };
                    s == 0 && records_fit64(d)
                }
                _ => false,
            };
            (fit, ptr.is_some() && same_generation(va, piece, id, fills))
        })
    };
    if !chosen {
        // k1 only (see above): the records are checked, never cut (no card buffer is made).
        if !k1_fits() {
            s_count(S_NOT_CHOSEN);
            return None;
        }
        return k1_variant(this, idx, shader, entry);
    }
    let got = kept_or_checked(&SPLIT_BUFS, key, crate::pipeline::make::variant_no_wait(), |_, _| {}, || {
        let ptr = crate::pieces::readable_unwritten(va, size, crate::pieces::Reader::Map);
        let r = match ptr {
            Some(p) if p != va && size >= 28 => {
                // SAFETY: `readable_unwritten` gave the piece's system copy for [va, va+size).
                let d = unsafe { std::slice::from_raw_parts(p as *const u8, size as usize) };
                split_plan(d, s)
            }
            _ => Err(S_NOT_DECODED),
        };
        let keep = keeps(&r) && ptr.is_some() && same_generation(va, piece, id, fills);
        (r, keep)
    });
    let (buf, k, d) = match got {
        Ok(Plan::Cut(b)) => {
            let k = b.k;
            (Some(b), k, 0)
        }
        Ok(Plan::Shift(d)) => (None, 1 << d, d),
        // `LARP_MESH_REPACK_K1`: the records are within 64/64 (s = 0: [`split_plan`] cuts only then).
        Err(S_K_ONE) if k1 && k1_fits() => return k1_variant(this, idx, shader, entry),
        Err(why) => {
            s_count(why);
            return None;
        }
    };
    split_variant(this, idx, shader, Some((entry, buf)), k, d)
}

/// The split pipeline of `this` (stage `idx`, program `shader`) for K = `k`, form `d`
/// ([`WAVE_D`]: the wave split), once it is made; `bind`: the table entry and its cut buffer.
fn split_variant<'p>(
    this: usize,
    idx: usize,
    shader: &std::sync::Arc<crate::pipeline::Shader>,
    bind: Option<(u32, Option<std::sync::Arc<SplitBuf>>)>,
    k: u32,
    d: u32,
) -> Option<(&'p crate::pipeline::host::HostPipeline, SplitBind)> {
    let later = crate::pipeline::make::variant_no_wait();
    let mut g = SPLIT_VARIANTS.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    let slot = map
        .entry((this, idx, k, d))
        .or_insert_with(|| {
            let base = crate::pipeline::pending(this);
            let shader = shader.clone();
            optional_slot(later, &format!("{} split K {k} d {d}", shader.hash), move || {
                let base = base?;
                let s = crate::pipeline::split_shader(&shader, k, loop_for(&shader.hash), d)?;
                tracing::info!(target: "larp_gpu::mesh_repack", hash = %shader.hash, k, "mesh_repack split: form queued (the program's own until made)");
                Some(crate::pipeline::make::shared(crate::pipeline::make::Pending::spec_of(&base, idx, s)))
            })
        })
        .clone();
    // `LARP_VARIANT_NO_WAIT`: no other key waits behind this draw's ask (off: held, as before).
    let _held = if later {
        drop(g);
        None
    } else {
        Some(g)
    };
    let v = match slot.state() {
        crate::pipeline::optional::State::Prepared(v) => v,
        crate::pipeline::optional::State::Rejected => {
            s_count(S_NOT_ADMITTED);
            return None;
        }
        crate::pipeline::optional::State::Preparing => {
            s_count(S_COMPILING);
            return None;
        }
    };
    match crate::pipeline::make::ready_variant(v) {
        Some(hp) => {
            s_count(S_BOUND);
            slot.adopted();
            if d == WAVE_D {
                S_WAVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else if d == LOOP_D {
                S_LOOP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else if d > 0 {
                S_PACKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            // SAFETY: as `select`: the pending is kept in SPLIT_VARIANTS for the process lifetime.
            let hp = unsafe { std::mem::transmute::<&crate::pipeline::host::HostPipeline, &'p crate::pipeline::host::HostPipeline>(hp) };
            let (entry, buf) = bind.unwrap_or((0, None));
            Some((hp, SplitBind { root: SPLIT_ROOT, entry, buf }))
        }
        None => {
            s_count(S_COMPILING);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The title's record bytes of `records` (vertices, primitives) each.
    fn title_bytes(records: &[(usize, usize)]) -> Vec<u8> {
        use larp_shader::emit::mesh_repack::{write_title, TitleMeshlets, TitleRecord};
        let mut base = 0u16;
        let recs = records
            .iter()
            .map(|&(v, p)| {
                let r = TitleRecord {
                    hi: 0,
                    w2: 0,
                    w3: 0,
                    refs: (0..v as u16).map(|i| base + i).collect(),
                    prims: (0..p as u32).map(|i| (i % v as u32) | ((i + 1) % v as u32) << 7 | ((i + 2) % v as u32) << 14).collect(),
                };
                base += v as u16;
                r
            })
            .collect();
        write_title(&TitleMeshlets { flags: 0, records: recs })
    }

    #[test]
    fn split_plan_shifts_instance_packed_single_records_and_refuses_the_rest() {
        // a6a6 (census m-census2): one record of 6 vertices / 2 primitives, s = 4: 16 x 6 = 96 > 64,
        // d = 1 gives 8 x 6 = 48.
        assert!(matches!(split_plan(&title_bytes(&[(6, 2)]), 4), Ok(Plan::Shift(1))));
        // a census-cut 18 / 8 record at s = 2 (x2 df4b p8-s2: exact): d = 1 (2 x 18 = 36)
        assert!(matches!(split_plan(&title_bytes(&[(18, 8)]), 2), Ok(Plan::Shift(1))));
        // must fail (priority 0): c894's census record 64 / 32 at s = 1 ran as two s = 0
        // sub-groups, which read no instance end (x1 c894 cut DIFFERS 4,040 vs 4,034)
        assert!(matches!(split_plan(&title_bytes(&[(64, 32)]), 1), Err(S_SHIFT_INEXACT)));
        assert!(matches!(split_plan(&title_bytes(&[(6, 2)]), 1), Err(S_SHIFT_INEXACT)));
        // must fail (priority 0): 18 / 8 at s = 3 = 144 vertices a group, which the console
        // kills; the old plan took d = 2 and drew 262,144 triangles where it draws 0 (x2 p8-s3)
        assert!(matches!(split_plan(&title_bytes(&[(18, 8)]), 3), Err(S_SHIFT_INEXACT)));
        // must fail: two records with s > 0 (the sub-group's record is not proven)
        assert!(matches!(split_plan(&title_bytes(&[(6, 2), (6, 2)]), 4), Err(S_PACKED_MANY)));
        // must fail: 64 vertices with s = 3 (no exact shift form)
        assert!(matches!(split_plan(&title_bytes(&[(64, 2)]), 3), Err(S_SHIFT_INEXACT)));
        // must fail: not the title's layout
        assert!(matches!(split_plan(&[7u8; 64], 1), Err(S_NOT_DECODED)));
        // s = 0 cuts the records into a card buffer (K >= 2 for 128/128); without a device it is
        // refused as budget (counted, never silently).
        match split_plan(&title_bytes(&[(128, 128)]), 0) {
            Ok(Plan::Cut(b)) => assert!((2..=4).contains(&b.k) && b.len % 256 == 0, "k {} len {}", b.k, b.len),
            Ok(Plan::Shift(_)) => panic!("s = 0 must cut, not shift"),
            Err(e) => assert_eq!(e, S_BUDGET),
        }
    }

    /// Priority 0 (12-11 21:2x, black/white skin under `split-loop`): an instance-packed draw
    /// (dword 13 bits 29..31 > 0) runs the shift form only for a program on [`SHIFT_PROVEN`], and
    /// any dword 13 outside the envelope x2 measured keeps the program's own form.
    #[test]
    fn split_admits_only_the_proven_user_dword_13() {
        let packed = 2 << 29 | 1 << 27 | 0x009D_2A4B;
        for h in ["fe660f2d6d57de76", "df4b2c7798c14c90", "ff2afa5e9a460ff0", "89a622617919c92a"] {
            // proven at s = 0: 0, and bit 27 with an instance-table offset (x2 s0-bit27 exact)
            assert_eq!(split_ud13_admits(h, 0), Ok(()), "{h}");
            assert_eq!(split_ud13_admits(h, 1 << 27 | 0x009D_2A4B), Ok(()), "{h}");
            assert_eq!(split_ud13_admits(h, 0x40), Ok(()), "{h}");
            // must fail: bit 28 (no case had it)
            assert_eq!(split_ud13_admits(h, 1 << 28), Err(S_UD13_UNPROVEN), "{h}");
        }
        // the shift form: df4b / 89a6 / a6a6 (exact, not slower); bit 28 never
        for h in ["df4b2c7798c14c90", "89a622617919c92a", "a6a6702e5c2a8ba9"] {
            assert_eq!(split_ud13_admits(h, packed), Ok(()), "{h}");
            assert_eq!(split_ud13_admits(h, 4 << 29), Ok(()), "{h}");
            assert_eq!(split_ud13_admits(h, packed | 1 << 28), Err(S_UD13_UNPROVEN), "{h}");
        }
        // must fail: fe66 / ff2a (exact, slower), 5bd9 (no instance shift: x2 twice its
        // triangles), c894 (not in the family) keep their own form when packed
        for h in ["fe660f2d6d57de76", "ff2afa5e9a460ff0", "5bd95fdec765c0d6", "c89489afd89ee7f0"] {
            assert_eq!(split_ud13_admits(h, packed), Err(S_SHIFT_UNPROVEN), "{h}");
        }
        // must fail: 5bd9 reads dword 13 as flags (x2 s0-bit27 DIFFERS): only 0
        assert_eq!(split_ud13_admits("5bd95fdec765c0d6", 0), Ok(()));
        for v in [1u32 << 27, 1 << 28, 0x40] {
            assert_eq!(split_ud13_admits("5bd95fdec765c0d6", v), Err(S_UD13_UNPROVEN), "{v:#x}");
        }
        // must fail: a6a6 had no s = 0 draw proven
        assert_eq!(split_ud13_admits("a6a6702e5c2a8ba9", 0), Err(S_UD13_UNPROVEN));
    }

    /// The console's instance-packed group (IR fe66 %30-%355 and %15843-%15849, MEASURED x2) as a
    /// model: which instances group `g` draws at shift `s` with instance end `end`, `v` vertices
    /// and `p` primitives a record, `lanes` threads (128 the console's, 64 a sub-group's). At
    /// s = 0 the program takes its other path: the group draws record instance g, no end read.
    fn group_draws(g: u32, s: u32, end: u32, v: u32, p: u32, lanes: u32) -> Vec<u32> {
        if s == 0 {
            return if v <= lanes && p <= lanes { vec![g] } else { Vec::new() };
        }
        let base = g << s;
        let count = (base + (1 << s)).min(end).wrapping_sub(base);
        let (n, m) = (count.wrapping_mul(v), count.wrapping_mul(p));
        if n == 0 || m == 0 || n > lanes || m > lanes {
            return Vec::new();
        }
        (base..base + count).collect()
    }

    /// The split form (K = 2^d sub-groups of 64 lanes at s - d) draws exactly the console group's
    /// instances for every group, end and record size the plan admits; must fail: s = 1 (end
    /// dropped) and d = 2 (a killed group drawn), the two forms behind the black/white skin.
    #[test]
    fn the_shift_form_draws_the_console_groups_instances_exactly_where_the_plan_admits_it() {
        let split = |g: u32, s: u32, d: u32, end: u32, v: u32, p: u32| -> Vec<u32> {
            (0..1u32 << d).flat_map(|j| group_draws((g << d) + j, s - d, end, v, p, 64)).collect()
        };
        let bytes = |v: u32, p: u32| title_bytes(&[(v as usize, p as usize)]);
        let (mut admitted, mut s1_differs, mut d2_differs) = (0u32, false, false);
        for s in 1..=4u32 {
            for v in [1u32, 2, 3, 6, 8, 16, 18, 32, 33, 64] {
                for p in [1u32, 2, 8, 30, 64] {
                    let plan = split_plan(&bytes(v, p), s);
                    for g in 0..6u32 {
                        for end in 0..(7u32 << s) {
                            let want = group_draws(g, s, end, v, p, 128);
                            if let Ok(Plan::Shift(d)) = plan {
                                assert_eq!(split(g, s, d, end, v, p), want, "s {s} d {d} v {v} p {p} g {g} end {end}");
                                admitted += 1;
                            }
                            if s == 1 && split(g, 1, 1, end, v, p) != want {
                                s1_differs = true;
                                assert!(plan.is_err(), "s 1 v {v} p {p}: the plan admits a form that drops the end");
                            }
                            if s >= 2 && split(g, s, 2, end, v, p) != want {
                                d2_differs = true;
                            }
                        }
                    }
                }
            }
        }
        assert!(admitted > 10_000, "the plan admitted {admitted} cases: NOT EXERCISED");
        assert!(s1_differs, "must fail: s = 1 split at s = 0 never differed: the model cannot fail");
        assert!(d2_differs, "must fail: d = 2 never differed: the model cannot fail");
    }

    /// `LARP_MESH_REPACK_ONLY`: unset = df4b + 56a8 (the ones faster offline on their own data);
    /// `all` = every proven program; else the hash prefixes named. Must fail: the default leaves out
    /// 89a6 / fe66 / ff2a (exact, not faster), a list leaves out what it does not name.
    #[test]
    fn repack_only_chooses_the_programs_per_run() {
        let has = |acts: &Option<Vec<String>>, h: &str| acts.as_ref().is_none_or(|l| l.iter().any(|p| h.starts_with(p.as_str())));
        let default = acts_from(None);
        assert_eq!(default, acts_from(Some("  ")));
        assert!(has(&default, "df4b2c7798c14c90") && has(&default, "56a84ca73fca9a9c"));
        for h in ["89a622617919c92a", "fe660f2d6d57de76", "ff2afa5e9a460ff0", "5bd95fdec765c0d6", "a6a6702e5c2a8ba9"] {
            assert!(!has(&default, h), "{h}");
        }
        assert_eq!(acts_from(Some("ALL")), None);
        let named = acts_from(Some("89A62261, fe660f2d;ff2afa5e"));
        assert!(has(&named, "89a622617919c92a") && has(&named, "fe660f2d6d57de76") && has(&named, "ff2afa5e9a460ff0"));
        assert!(!has(&named, "df4b2c7798c14c90"));
    }

    /// The K 1 fit cache is bounded (review: K1_FITS was keyed by buffer generation and never
    /// shrank); must fail without `k1_room`: the map would hold K1_FITS_CAP + 1 entries.
    #[test]
    fn k1_fit_cache_stays_bounded() {
        let mut m: HashMap<u64, bool> = HashMap::new();
        for k in 0..(K1_FITS_CAP as u64 + 1) {
            k1_room(&mut m, &k);
            m.insert(k, true);
        }
        assert!(m.len() <= K1_FITS_CAP, "must fail without k1_room: {} entries", m.len());
        assert_eq!(m.len(), 1, "the full map was emptied before the new key");
        // a key already present never empties it
        let mut f: HashMap<u64, bool> = (0..K1_FITS_CAP as u64).map(|k| (k, true)).collect();
        k1_room(&mut f, &5);
        assert_eq!(f.len(), K1_FITS_CAP);
    }

    /// `LARP_VARIANT_NO_WAIT` (TRANSLATOR-RESEARCH 4.2): a K 1 record check whose buffer the title
    /// re-fills while it reads (here: to one record of 65 vertices, 12 of them used) gives its
    /// answer to that draw alone; the next draw checks the new bytes and keeps the program's own
    /// form, since the program writes all 65 vertices (not within 64/64). Must fail (the old,
    /// locked path): the answer read across the re-fill is kept under the generation it began at.
    #[test]
    fn a_record_check_read_across_a_refill_is_not_kept() {
        let run = |unlocked: bool| {
            let map: Mutex<Option<HashMap<(u64, u32), bool>>> = Mutex::new(None);
            let era = std::sync::atomic::AtomicU32::new(0);
            let bytes = Mutex::new(title_bytes(&[(64, 64), (40, 20)]));
            let checks = std::sync::atomic::AtomicU32::new(0);
            let draw = |refill: Option<Vec<u8>>| {
                use std::sync::atomic::Ordering::SeqCst;
                let g0 = era.load(SeqCst);
                kept_or_checked(&map, (7u64, g0), unlocked, k1_room, || {
                    checks.fetch_add(1, SeqCst);
                    let fit = records_fit64(&bytes.lock().unwrap());
                    if let Some(new) = refill {
                        *bytes.lock().unwrap() = new;
                        era.fetch_add(1, SeqCst);
                    }
                    (fit, era.load(SeqCst) == g0)
                })
            };
            assert!(draw(None), "records within 64/64");
            assert!(draw(None));
            assert_eq!(checks.load(std::sync::atomic::Ordering::SeqCst), 1, "kept: checked once");
            era.store(1, std::sync::atomic::Ordering::SeqCst);
            assert!(draw(Some(title_bytes(&[(65, 12)]))), "read before the re-fill landed");
            assert!(!draw(None), "65 vertices written: the 64/64 form is refused");
            let kept = map.lock().unwrap().as_ref().unwrap().get(&(7, 1)).copied();
            kept
        };
        assert_eq!(run(true), None, "an answer read across a re-fill is not kept");
        assert_eq!(run(false), Some(true), "the old path keeps it (must fail with the switch)");
    }

    /// `LARP_VARIANT_NO_WAIT`: a draw of another buffer finds its kept answer while a check of a
    /// first buffer is still parsing; must fail (the old path): it waits for that parse, behind
    /// the cache's lock. One key checked by two draws at once keeps the first answer.
    #[test]
    fn a_record_check_holds_no_lock_over_other_buffers() {
        let run = |unlocked: bool| {
            let map: Mutex<Option<HashMap<u64, bool>>> = Mutex::new(None);
            kept_or_checked(&map, 2u64, unlocked, |_, _| {}, || (true, true));
            let started = std::sync::Barrier::new(2);
            std::thread::scope(|s| {
                s.spawn(|| {
                    kept_or_checked(&map, 1u64, unlocked, |_, _| {}, || {
                        started.wait();
                        std::thread::sleep(std::time::Duration::from_millis(300));
                        (false, true)
                    })
                });
                started.wait();
                let t = std::time::Instant::now();
                assert!(kept_or_checked(&map, 2u64, unlocked, |_, _| {}, || panic!("key 2 is kept")));
                t.elapsed()
            })
        };
        let free = run(true);
        let held = run(false);
        assert!(free < std::time::Duration::from_millis(150), "waited {free:?} with the switch");
        assert!(held >= std::time::Duration::from_millis(200), "the old path waits behind the parse: {held:?}");
        // the first answer kept for a key stays
        let map: Mutex<Option<HashMap<u64, bool>>> = Mutex::new(None);
        let inner = kept_or_checked(&map, 3u64, true, |_, _| {}, || {
            assert!(kept_or_checked(&map, 3u64, true, |_, _| {}, || (true, true)));
            (false, true)
        });
        assert!(inner, "the one kept first is the answer");
    }

    /// RECOMPILE-REVIEW-1 P1: a card-budget refusal is kept like every other (nothing gives budget
    /// back); must fail (the code before): `keeps` false for S_BUDGET.
    #[test]
    fn a_budget_refusal_is_kept_for_its_buffer() {
        assert!(keeps(&Err(S_BUDGET)), "must fail before RECOMPILE-REVIEW-1: the refusal was re-tried every draw");
        // every outcome is kept, a cut (whether a device made it or not) and each refusal
        let r = split_plan(&title_bytes(&[(128, 128)]), 0);
        assert!(!matches!(r, Err(S_K_ONE)), "128/128 cuts to K > 1");
        assert!(keeps(&r) && keeps(&Err(S_K_ONE)) && keeps(&Err(S_NOT_DECODED)) && keeps(&Err(S_OVER_K)));
    }

    /// RECOMPILE-REVIEW-1 `LARP_MESH_REPACK_K1`: the switch's values (must fail: off, unset, a
    /// longer word), the record check agrees with the split's K = 1 refusal on every fitting shape (must
    /// fail: one vertex or one primitive over 64; a buffer that does not decode), and the proven
    /// list is the split family's s = 0 programs that gained (must fail: a6a6 instance-packed,
    /// ff2a flat, a program outside the family).
    #[test]
    fn k1_takes_the_64_64_variant_only_on_records_within_64_64() {
        for v in ["decl64", "DECL64", " 1 ", "on"] {
            assert!(k1_from(Some(v)), "{v}");
        }
        for v in [None, Some(""), Some("0"), Some("off"), Some("decl64x"), Some("split")] {
            assert!(!k1_from(v), "must fail: {v:?}");
        }
        let fit = [vec![(30, 10)], vec![(64, 64)], vec![(20, 8), (64, 1), (1, 64)]];
        let over = [vec![(65, 10)], vec![(10, 65)], vec![(64, 64), (128, 128)], vec![(30, 10), (65, 64)]];
        for r in &fit {
            let d = title_bytes(r);
            assert!(records_fit64(&d), "{r:?}");
            assert!(matches!(split_plan(&d, 0), Err(S_K_ONE)), "{r:?}: the split's K = 1 refusal must agree");
        }
        for r in &over {
            assert!(!records_fit64(&title_bytes(r)), "must fail: {r:?}");
        }
        // The split's K = 1 is not a fit: (65, 10) uses 12 of its 65 vertices, so the cut is one
        // run, but the program writes all 65. This is why the K1 path asks records_fit64 even
        // after S_K_ONE (split_select: `Err(S_K_ONE) if k1 && k1_fits()`).
        let gap = title_bytes(&[(65, 10)]);
        assert!(matches!(split_plan(&gap, 0), Err(S_K_ONE)) && !records_fit64(&gap));
        assert!(!records_fit64(&[7u8; 64]), "must fail: not records");
        assert!(!records_fit64(&[]), "must fail: empty");
        for h in K1_PROVEN {
            assert!(split_entry(h).is_some(), "{h}: not of the split family");
            assert!(k1_proven(h));
        }
        for h in ["a6a6702e5c2a8ba9", "ff2afa5e9a460ff0", "c89489afd89ee7f0", "0a2ea81ca59d6510", "56a84ca73fca9a9c"] {
            assert!(!k1_proven(h), "must fail: {h}");
        }
        // s = 0 only: an instance-packed value of user dword 13 passes the split's admission only
        // for the shift form, which the K1 path never takes (records_fit64 is asked at s = 0).
        assert_eq!(split_ud13_admits("fe660f2d6d57de76", 3 << 29), Err(S_SHIFT_UNPROVEN));
    }

    /// A record buffer already within 64/64 cuts to K = 1: refused before any card buffer is made
    /// (an amplification stage would split nothing); must fail: 128/128 still cuts (or meets the
    /// budget without a device). Two records that fit one run together are K = 1 too.
    #[test]
    fn split_refuses_a_cut_of_one_run() {
        assert!(matches!(split_plan(&title_bytes(&[(30, 10)]), 0), Err(S_K_ONE)));
        assert!(matches!(split_plan(&title_bytes(&[(20, 8), (20, 8)]), 0), Err(S_K_ONE)));
        assert!(!matches!(split_plan(&title_bytes(&[(128, 128)]), 0), Err(S_K_ONE)));
    }

    #[test]
    fn split_family_amplification_names_and_control() {
        assert_eq!(split_entry("89a622617919c92a"), Some(6));
        assert_eq!(split_entry("df4b2c7798c14c90-ms64"), Some(3));
        // must fail: the plain family (records through a card-written list) and 56a8 are not in it
        assert_eq!(split_entry("0a2ea81ca59d6510"), None);
        assert_eq!(split_entry("56a84ca73fca9a9c"), None);
        // not proven exact on the title's data (t3, w1): out of both families
        assert_eq!(split_entry("a6a6702e5c2a8ba9"), Some(3));
        assert_eq!(split_entry("c89489afd89ee7f0"), None);
        assert_eq!(split_entry("9b330a4c15bc3e97"), None);
        assert!(!split_wave("56a84ca73fca9a9c") && !split_wave("0a2ea81ca59d6510"));
        // route 2 alone: 56a8 / 0a2e only, and only under split-loop (off and split: none)
        assert!(LOOP_ONLY_PROGRAMS.contains(&"56a84ca73fca9a9c"));
        // must fail: 0a2e's loop form is not exact on its census cases (x1)
        assert!(!LOOP_ONLY_PROGRAMS.contains(&"0a2ea81ca59d6510"));
        assert!(!LOOP_ONLY_PROGRAMS.iter().any(|h| split_entry(h).is_some()), "a program in both families");
        assert!(!split_loop_only("56a84ca73fca9a9c") || split_loop(), "loop-only acts without split-loop");
        assert!(split_programs_line().contains("df4b2c7798c14c90"));
        assert_eq!(split_entry("5bd95fdec765c0d6"), Some(4));
        assert_eq!(split_entry("903776ba469c8bac"), None);
        assert_eq!(split_entry("adc5c689b0552cc2"), None);
        use crate::pipeline::host::split_amp;
        assert_eq!(split_amp("89a622617919c92a-split3"), larp_shader::emit::split_amplification(3));
        assert_eq!(split_amp("89a622617919c92a-splitl2"), larp_shader::emit::split_amplification(2));
        assert_eq!(split_amp("a6a6702e5c2a8ba9-split2d1"), larp_shader::emit::split_amplification(2));
        assert!(split_amp("89a622617919c92a-split3").is_some());
        // must fail: no split suffix, K outside 1..4
        assert!(split_amp("89a622617919c92a").is_none());
        assert!(split_amp("89a622617919c92a-ms64").is_none());
        assert!(split_amp("89a622617919c92a-split5").is_none());
        assert_eq!(split_control(), (true, true));
    }

    /// Records of `n` meshlets at `stride` bytes from `start`, vertex counts `v(k)`, primitive
    /// counts 30, the vertex-list running offset at +8.
    fn records(n: u32, start: usize, v: impl Fn(u32) -> u32) -> Vec<u32> {
        let mut d = vec![0xdead_beef; start / 4];
        let mut off = 0;
        for k in 0..n {
            d.extend_from_slice(&[v(k), 30, off, 7]);
            off += v(k);
        }
        d
    }

    fn lay(start: u32) -> RecordLayout {
        RecordLayout { root: 1, entry: 6, start, stride: 16, vc: 0, pc: 4, chain: 8, by_prims: false, scale: 1 }
    }

    #[test]
    fn variant_fits_only_when_every_record_is_within_64() {
        assert_eq!(fits(&records(40, 128, |k| 20 + k), &lay(128)), Fit::Yes);
        // must fail: one record of 65 vertices anywhere (past the first 8 too)
        assert_eq!(fits(&records(40, 128, |k| if k == 33 { 65 } else { 20 + k % 10 }), &lay(128)), Fit::Over64);
        // must fail: the layout of another buffer (start off by one record field): not confirmed
        assert_eq!(fits(&records(40, 128, |k| 20 + k), &lay(132)), Fit::NotConfirmed);
        assert_eq!(fits(&records(0, 128, |k| k), &lay(128)), Fit::Short);
    }

    #[test]
    fn variant_layout_table_parses_census_records_lines() {
        let t = "# header\n89a62261 1 6 140 32 0 4 8 12 3 200 64 64 200\nbad line\nfe660f2d 1 5 0 16 0 4 -1 8 3 10 70 60 9\nab 1 1 0 0 0 4 8 -1 1\n";
        let p = parse_layouts(t);
        assert_eq!(p.len(), 2, "{p:?}");
        assert_eq!(p[0].1, RecordLayout { root: 1, entry: 6, start: 140, stride: 32, vc: 0, pc: 4, chain: 8, by_prims: false, scale: 1 });
        assert_eq!(p[1].1, RecordLayout { root: 1, entry: 5, start: 0, stride: 16, vc: 0, pc: 4, chain: 8, by_prims: true, scale: 3 });
        // the shipped table names no program until a census run fills it: the variant binds nothing
        assert!(parse_layouts(LAYOUTS).is_empty(), "mesh_layouts.txt lists programs: the test must name what the census gave");
    }

    #[test]
    fn variant_planted_control_shapes_hold() {
        // the in-game control's buffer (v_report): Yes, then Over64 with record 9 planted at 65
        let l = RecordLayout { root: 0, entry: 0, start: 0, stride: 16, vc: 0, pc: 4, chain: 8, by_prims: false, scale: 1 };
        let mut d = Vec::new();
        let mut off = 0u32;
        for k in 0..16u32 {
            d.extend_from_slice(&[20 + k, 30, off, 0]);
            off += 20 + k;
        }
        assert_eq!(fits(&d, &l), Fit::Yes);
        d[4 * 9] = 65;
        assert_eq!(fits(&d, &l), Fit::Over64);
    }

    /// A layout with the counts at +0/+1, the unique-vertex list at +2 (128 entries: 2..129)
    /// and the primitive indices at +130 (3*128=384 entries: 130..513), stride 576 dwords
    /// (large enough to hold both lists in one record for the test).
    fn layout() -> MeshletLayout {
        MeshletLayout { stride: 576, vert_count: 0, prim_count: 1, vertex_refs: 2, indices: 2 + 128 }
    }

    /// Build a buffer of `n` meshlet records, each a fan over its 128 local vertices with
    /// cross-half primitives (so the repack fires), identity unique-vertex list.
    fn buffer(n: usize) -> Vec<u32> {
        let l = layout();
        let mut buf = vec![0u32; n * l.stride as usize];
        for m in 0..n {
            let at = m * l.stride as usize;
            buf[at + l.vert_count as usize] = 128;
            buf[at + l.prim_count as usize] = 128;
            for v in 0..128 {
                buf[at + l.vertex_refs as usize + v] = (m * 128 + v) as u32; // global ids
            }
            for p in 0..128 {
                let tri = [p as u32, ((p + 1) % 128) as u32, ((p + 64) % 128) as u32];
                for k in 0..3 {
                    buf[at + l.indices as usize + 3 * p + k] = tri[k];
                }
            }
        }
        buf
    }

    #[test]
    fn repack_preserves_every_global_triangle_and_expands_the_count() {
        let buf = buffer(4);
        let r = repack_buffer(&buf, 0, 4, &layout());
        assert!(r.sub_count > 4, "cross-half meshlets repack into >1 sub-meshlet each");
        assert_eq!(r.dwords.len(), r.sub_count as usize * layout().stride as usize);
        // Reconstruct the drawn triangles from the repacked records and compare to the
        // original buffer's: every global triple preserved, exactly once.
        let l = layout();
        let mut got: Vec<[u32; 3]> = Vec::new();
        for s in 0..r.sub_count as usize {
            let at = s * l.stride as usize;
            let vc = r.dwords[at + l.vert_count as usize] as usize;
            let pc = r.dwords[at + l.prim_count as usize] as usize;
            assert!(vc <= 64 && pc <= 64, "sub-meshlet ceiling");
            let refs = &r.dwords[at + l.vertex_refs as usize..at + l.vertex_refs as usize + vc];
            for p in 0..pc {
                let b = at + l.indices as usize + 3 * p;
                let tri = [
                    refs[r.dwords[b] as usize],
                    refs[r.dwords[b + 1] as usize],
                    refs[r.dwords[b + 2] as usize],
                ];
                assert!(r.dwords[b] < vc as u32 && r.dwords[b + 1] < vc as u32 && r.dwords[b + 2] < vc as u32);
                got.push(tri);
            }
        }
        let mut want: Vec<[u32; 3]> = Vec::new();
        for m in 0..4 {
            let at = m * l.stride as usize;
            let refs = &buf[at + l.vertex_refs as usize..at + l.vertex_refs as usize + 128];
            for p in 0..128 {
                let b = at + l.indices as usize + 3 * p;
                want.push([refs[buf[b] as usize], refs[buf[b + 1] as usize], refs[buf[b + 2] as usize]]);
            }
        }
        got.sort_unstable();
        want.sort_unstable();
        assert_eq!(got, want, "the repack draws exactly the original geometry");
    }

    #[test]
    fn census_counts_cross_half_and_duplication() {
        let buf = buffer(2);
        let c = census_buffer(&buf, 0, 2, &layout());
        assert_eq!(c.len(), 2);
        for m in &c {
            assert_eq!(m.vertex_count, 128);
            assert_eq!(m.primitive_count, 128);
            assert_eq!(m.cross_half_primitives, 128, "every primitive spans both halves");
            assert!(m.bins >= 2);
            assert!(m.duplicated_vertices > 0);
        }
        let mut t = CensusTotals::default();
        for m in &c { t.add(m); }
        assert_eq!(t.meshlets, 2);
        assert_eq!(t.cross_half_primitives, 256);
    }

    #[test]
    fn a_planted_wrong_remap_one_index_off_breaks_the_buffer_equivalence() {
        let buf = buffer(1);
        let mut r = repack_buffer(&buf, 0, 1, &layout());
        let l = layout();
        // Plant: corrupt one remapped index in the first non-empty sub-meshlet record.
        for s in 0..r.sub_count as usize {
            let at = s * l.stride as usize;
            let pc = r.dwords[at + l.prim_count as usize] as usize;
            if pc > 0 {
                let b = at + l.indices as usize;
                r.dwords[b] = (r.dwords[b] + 1) % 64;
                break;
            }
        }
        // The corrupted record no longer draws the original triple multiset.
        let mut got: Vec<[u32; 3]> = Vec::new();
        for s in 0..r.sub_count as usize {
            let at = s * l.stride as usize;
            let vc = r.dwords[at + l.vert_count as usize] as usize;
            let pc = r.dwords[at + l.prim_count as usize] as usize;
            let refs = &r.dwords[at + l.vertex_refs as usize..at + l.vertex_refs as usize + vc];
            for p in 0..pc {
                let b = at + l.indices as usize + 3 * p;
                if (r.dwords[b] as usize) < vc && (r.dwords[b+1] as usize) < vc && (r.dwords[b+2] as usize) < vc {
                    got.push([refs[r.dwords[b] as usize], refs[r.dwords[b+1] as usize], refs[r.dwords[b+2] as usize]]);
                }
            }
        }
        let mut want: Vec<[u32; 3]> = Vec::new();
        let at = 0;
        let refs = &buf[at + l.vertex_refs as usize..at + l.vertex_refs as usize + 128];
        for p in 0..128 {
            let b = at + l.indices as usize + 3 * p;
            want.push([refs[buf[b] as usize], refs[buf[b+1] as usize], refs[buf[b+2] as usize]]);
        }
        got.sort_unstable();
        want.sort_unstable();
        assert_ne!(got, want, "a one-index-off remap MUST break the drawn geometry");
    }

    #[test]
    fn an_empty_meshlet_keeps_one_zero_count_record() {
        let l = layout();
        let mut buf = vec![0u32; l.stride as usize];
        buf[l.vert_count as usize] = 0;
        buf[l.prim_count as usize] = 0;
        let r = repack_buffer(&buf, 0, 1, &l);
        assert_eq!(r.sub_count, 1);
        assert_eq!(r.dwords[l.vert_count as usize], 0);
        assert_eq!(r.dwords[l.prim_count as usize], 0);
    }

    /// POSITIVE CONTROL (MAX 19:1x): a planted synthetic draw MUST show up in the census
    /// line. If the recorder/format ever drops a draw, this fails — zero lines is "not
    /// observed", never a silent "no data".
    #[test]
    fn a_planted_synthetic_draw_shows_up_in_the_census_line() {
        let f = CensusFacts {
            hash: "deadbeef00000000".to_owned(),
            groups: Some(7),
            hot: false,
            user_data: vec![0x1234_5678, 0x9abc_def0],
            user_data_why: String::new(),
            roots: "0:constants=[305419896]".to_owned(),
            buffers: vec![BufferFact {
                title_param: 3,
                slot: 5,
                address: 0x2fb30000,
                size: 4096,
                desc: "buffer stride=128 format=raw".to_owned(),
                first_dwords: vec![128, 128, 0, 1],
            }],
            planted: true,
        };
        let line = format_census(&f);
        assert!(line.contains("PLANTED-CONTROL"), "the planted control must be marked: {line}");
        assert!(line.contains("deadbeef00000000"), "the program hash must appear: {line}");
        assert!(line.contains("groups=7"), "the dispatch count must appear: {line}");
        assert!(line.contains("0x12345678") || line.contains("305419896"), "the user-data dwords must appear: {line}");
        assert!(line.contains("va=0x2fb30000"), "the buffer GPU VA must appear: {line}");
        assert!(line.contains("stride=128"), "the descriptor must appear: {line}");
        assert!(line.contains("roots=[0:constants"), "the roots must appear: {line}");
        // record_census must not panic on the planted draw (it logs the same line).
        record_census(&f);
    }

    /// Must fail as 'not observed', never as 0 / []: an indirect draw's group count and an
    /// unmapped user-data root are said to be unobserved, with the reason (m-census 12-11
    /// printed groups=0 and user_data[0]=[] with no reason). The in-game plant copies the
    /// facts with the known tags.
    #[test]
    fn unobserved_groups_and_user_data_say_so_and_the_game_plant_is_marked() {
        let f = CensusFacts {
            hash: "89a622617919c92a".to_owned(),
            groups: None,
            hot: true,
            user_data: Vec::new(),
            user_data_why: "root 2 is a view, not constants".to_owned(),
            roots: "0:table@0x10 1:view@0x2000+256 2:view@0x3000+64".to_owned(),
            buffers: Vec::new(),
            planted: false,
        };
        let line = format_census(&f);
        assert!(line.contains("groups=NOT-OBSERVED"), "{line}");
        assert!(line.contains("NOT OBSERVED: root 2 is a view"), "{line}");
        assert!(!line.contains("groups=0"), "{line}");
        let p = format_census(&planted_copy(&f));
        assert!(p.contains("PLANTED-CONTROL") && p.contains("groups=7") && p.contains("305419896"), "{p}");
        assert!(p.contains("roots=[0:table@0x10"), "{p}");
    }

    #[test]
    fn the_hot_program_list_matches_the_measured_mesh_rows() {
        assert!(is_hot("89a62261aaaaaaaa"));
        assert!(is_hot("adc5c689bbbbbbbb"));
        assert!(is_hot("df4b2c77cccccccc"));
        assert!(!is_hot("0000000000000000"));
    }
}