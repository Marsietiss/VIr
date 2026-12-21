//! The occupancy harness: a title's translated programs, each in its own named
//! pipeline (`ID3D12Object::SetName` = the job's label), run on the device in a loop
//! for a profiler to read registers per thread, occupancy and its limiter per program
//! (Nsight Graphics GPU Trace through `W\tools\ngfx-trace.ps1`), and its card time a
//! call from timestamps around every call. No output is compared: the inputs are a
//! heap of raw views of one buffer (every slot; zeros, or the pattern with
//! `LARP_OCC_FILL`), zero user data, root views of that buffer, and the programs do
//! what those make them do. A program reading an acceleration structure
//! (root SRV `t<SLOT_RTAS>`) is left out and said so.
//!
//! - `LARP_OCC_JOBS`: a file, a job a line: `<label> cs <container>`,
//!   `<label> ms <mesh container> <pixel container>` (mesh and pixel pipeline;
//!   zero positions: the pixel program rarely runs), `<label> vs <vertex container>
//!   <pixel container>`, or `<label> fs <pixel container>` (the pixel program under
//!   a full-target triangle from [`host::stub_vs_positioned`]), or `<label> fv <pixel
//!   container>` (the same, its float inputs fed from the position: they differ per pixel);
//! - `LARP_OCC_SECS` (default 6): how long the loop runs;
//! - `LARP_OCC_GROUPS` (default 2048): groups a dispatch, mesh groups a dispatch, or
//!   triangles a vertex draw;
//! - `LARP_OCC_SIZE` (default 1024): the targets' width and height;
//! - `LARP_OCC_REPS` (default 1): calls a job a round, inside one marker named by its label
//!   (the profiler's per-range table), timed together and divided;
//! - `LARP_OCC_SEED=<n>` with `LARP_OCC_FILL=pattern`: another pattern;
//! - `LARP_OCC_FRESH=1`: the UAV buffer zeroed before every call (set it to compare forms);
//! - `LARP_OCC_DUMP`: a folder for each listed container's translation (see the test);
//! - `LARP_OCC_UD=pattern`: user data from the pattern too (the equivalence test's);
//! - `LARP_OCC_SEEDS` (equivalence check, default 1): seeds of the pattern a mesh job is
//!   tried on, in order, until its off form writes an output value other than zero;
//! - `LARP_OCC_MAGIC=<hex>[,..]` (equivalence check): from seed 16 on, one dword in four of the
//!   views' buffer holds one of these marker values (programs gated on a marker word);
//! - `LARP_OCC_FILL=pattern`: the views' buffer holds a fixed pseudo-random pattern
//!   ([`pattern`]: floats of magnitude 0.5 to 1 and packed vertex indices below 128)
//!   instead of zeros, so programs that zeros send home early do their work.
//! - `LARP_OCC_SET`, `LARP_OCC_TEX`, `LARP_OCC_TEX_Z`, `LARP_OCC_SAMPLER` (CUT2-MARCH): dwords of
//!   the views' buffer set by hand, real height-map textures at chosen heap slots, and filtering
//!   samplers ([`Bench::set_words`], [`Bench::height_maps`]), so a parallax march (de41d84c)
//!   runs a varying number of steps as in game.
//!
//! [`occ_mesh_equivalence`] (`LARP_MESH_LOOP`, LARP-SHADER-2): each `ms` job of the list
//! drawn with the mesh program translated off, on and in the planted wrong form, on the
//! pattern; every output value each thread writes (a test-only copy, `Lower::tap`), the
//! pipeline statistics and the targets compared.
//!
//! The translator's switches (`LARP_F16_NATIVE`, ...) are read from the environment as
//! a launch reads them: one process per arm.
//!
//! `cargo test -p larp-shader --lib occ_programs -- --ignored --nocapture`.

use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{HSTRING, Interface};

use super::HostShader;
use super::host::{self, Host};

const HEAP: u32 = 1_000_000;
const TITLE_LIMIT: u32 = HEAP - 1 - 1 - (1 << 17) - (1 << 18);
const SAMPLERS: u32 = 2048;
const ZEROS: u64 = 1 << 24;
/// What the equivalence check's tap holds where no thread wrote.
const SENTINEL: u32 = 0xA5A5_5A5A;
/// The first seed on which `LARP_OCC_MAGIC` values are planted in the views' buffer.
const MAGIC_FROM: u32 = 16;

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn translate_as_launched(container: &str) -> Result<HostShader, String> {
    super::shader::set_view_heap_limit(HEAP - 1);
    super::shader::set_view_title_limit(TITLE_LIMIT);
    let bytes = std::fs::read(container).map_err(|e| format!("{container}: {e}"))?;
    super::translate(&bytes).map_err(|e| format!("{container}: {e}"))
}

enum Call {
    Dispatch(u32),
    Mesh(u32),
    Draw { vertices: u32, stride: u32 },
}

struct Job {
    label: String,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    compute: bool,
    /// Root parameters: user data (zeros) per stage, then (parameter, kind) of each root view.
    stages: Vec<u32>,
    /// Per stage, the user dwords that hold a table's entry ([`promoted`]; filled by [`job`],
    /// read by [`occ_programs`]).
    words: Vec<Vec<Promoted>>,
    views: Vec<(u32, u8, u8)>,
    targets: Vec<(u32, DXGI_FORMAT)>,
    dsv: DXGI_FORMAT,
    call: Call,
    ticks: Vec<u64>,
}

/// A user dword `LARP_CUT_TABLE_WORDS` put a table's entry in: (its index, the index of the
/// table's own user dword, the entry). The host writes there what the list holds.
type Promoted = (u32, u32, u32);

fn promoted(s: &HostShader) -> Result<Vec<Promoted>, String> {
    use crate::native::RootType;
    let mut v = Vec::new();
    for u in &s.user_data {
        match u.root {
            RootType::Other(super::USER_TABLE_WORD) => {
                let t = s.user_data.iter().find(|t| t.root == RootType::Table && t.slot == u.slot);
                v.push((u.index, t.ok_or("a promoted entry of a table without user data")?.index, u.dword / 8));
            }
            RootType::Other(super::USER_TABLE_SHIFT) => return Err("LARP_CUT_VIEW_SHIFTS: its shifts are not made here".into()),
            _ => {}
        }
    }
    Ok(v)
}

/// Root views of these stages, as `Host::root_signature_for` orders them: (parameter, slot, kind).
fn root_views(stages: &[&HostShader]) -> Vec<(u32, u8, u8)> {
    let mut v: Vec<(u8, u8)> = stages
        .iter()
        .flat_map(|s| {
            let c = s.root_cbvs.iter().map(|&r| (r, 0));
            c.chain(s.root_srvs.iter().map(|&r| (r, 1))).chain(s.root_uavs.iter().map(|&r| (r, 2)))
        })
        .collect();
    v.sort_unstable();
    v.dedup();
    v.into_iter().enumerate().map(|(k, (slot, kind))| (stages.len() as u32 + k as u32, slot, kind)).collect()
}

/// CAR-STALL-1: a mesh program that gives `ps` its inputs (every float from the vertex's place, the
/// whole numbers zero). `groups` groups lie side by side on a square grid over the viewport, each
/// 81 vertices and 128 triangles (8x8 squares), as a car's meshlets are.
fn grid_mesh(ps: &HostShader, groups: u32) -> Result<HostShader, String> {
    use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
    use super::container::SigElement;
    use super::shader::{Mesh, Shader};
    let mut outputs: Vec<SigElement> = host::inputs(&ps.dxil)?.into_iter().filter(|e| matches!(e.kind, 0 | 3)).collect();
    if !outputs.iter().any(|e| e.kind == 3) {
        let row = outputs.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0);
        outputs.push(SigElement { name: "SV_Position".into(), index: 0, kind: 3, comp: 9, interp: 4, row: Some(row), col: 0, cols: 4, usage: 0, half: false });
    }
    // `LARP_SD_ROWS=<n>`: rows the pixel program does not read, behind its own (only room is taken)
    let rows = outputs.iter().filter_map(|e| e.row).max().map_or(0, |r| r + 1);
    for r in 0..env("LARP_SD_ROWS").map_or(0, |v| v.parse::<u32>().expect("rows")) {
        outputs.push(SigElement { name: "SPARE".into(), index: r, kind: 0, comp: 9, interp: 1, row: Some(rows + r), col: 0, cols: 4, usage: 0, half: false });
    }
    for e in &mut outputs {
        e.usage = (1 << e.cols) - 1;
    }
    println!("grid mesh: {} output rows", outputs.iter().filter_map(|e| e.row).max().map_or(0, |r| r + 1));
    let mut s = Shader::new(false);
    let b = s.entry;
    // `LARP_SD_DOWN=<1..8>`: squares of a group down (8: 128 triangles; 4: 64, half the height)
    let down: u32 = env("LARP_SD_DOWN").map_or(8, |v| v.parse().expect("squares"));
    // `LARP_SD_DECL=<vertices>,<primitives>`: the most the program declares (default: what it makes)
    let (most_v, most_p) = env("LARP_SD_DECL").map_or((9 * (down + 1), 16 * down), |v| {
        let (a, b) = v.split_once(',').expect("LARP_SD_DECL: vertices,primitives");
        (a.parse().expect("vertices"), b.parse().expect("primitives"))
    });
    (s.threads, s.mesh) = (Some([128, 1, 1]), Some(Mesh { max_vertices: most_v, max_primitives: most_p, topology: 2, payload: 0, declared: None }));
    s.outputs = outputs;
    let (i32t, f32t, void) = (s.t.i32, s.t.f32, s.t.void);
    let k = |s: &mut Shader, n: u32| s.m.i32(n);
    let (zero, one, eight, nine, verts, tris) = (k(&mut s, 0), k(&mut s, 1), k(&mut s, 8), k(&mut s, 9), k(&mut s, 9 * (down + 1)), k(&mut s, 16 * down));
    s.op(b, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[verts, tris]);
    let g = s.op(b, "groupId.i32", Attr::ReadNone, i32t, 94, &[zero]);
    let lane = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
    // triangle `lane`: half of square (x, y) of 8x8
    let last_triangle = s.m.bin(b, Bin::Sub, tris, one);
    let drawn = s.m.cmp(b, pred::IULT, lane, tris);
    let triangle = s.m.select(b, drawn, lane, last_triangle);
    let half = s.m.bin(b, Bin::And, triangle, one);
    let square = s.m.bin(b, Bin::LShr, triangle, one);
    let (x, y) = (s.m.bin(b, Bin::URem, square, eight), s.m.bin(b, Bin::UDiv, square, eight));
    let row = s.m.bin(b, Bin::Mul, y, nine);
    let a = s.m.bin(b, Bin::Add, row, x);
    let ten = k(&mut s, 10);
    let (a1, a9, a10) = (s.m.bin(b, Bin::Add, a, one), s.m.bin(b, Bin::Add, a, nine), s.m.bin(b, Bin::Add, a, ten));
    let first = s.m.cmp(b, pred::EQ, half, zero);
    let (v0, v2) = (s.m.select(b, first, a, a10), s.m.select(b, first, a9, a1));
    let v1 = s.m.select(b, first, a1, a9);
    s.op(b, "emitIndices", Attr::NoUnwind, void, 169, &[triangle, v0, v1, v2]);
    // vertex `lane`; the lanes past the 81st give the last one again
    let last = k(&mut s, 9 * (down + 1) - 1);
    let inside = s.m.cmp(b, pred::IULT, lane, verts);
    let v = s.m.select(b, inside, lane, last);
    let side = (f64::from(groups).sqrt().ceil() as u32).max(1);
    let sides = k(&mut s, side);
    let across = |s: &mut Shader, cell: V, at: V, per: u32, cells: u32| -> V {
        let per_cell = s.m.i32(per);
        let c = s.m.bin(b, Bin::Mul, cell, per_cell);
        let c = s.m.bin(b, Bin::Add, c, at);
        let c = s.m.cast(b, Cast::UiToFp, c, f32t);
        let scale = s.m.f32((2.0f32 / (per * cells) as f32).to_bits());
        let c = s.m.bin(b, Bin::Mul, c, scale);
        let less = s.m.f32((-1.0f32).to_bits());
        s.m.bin(b, Bin::Add, c, less)
    };
    let (cx, cy, vx, vy) = (s.m.bin(b, Bin::URem, g, sides), s.m.bin(b, Bin::UDiv, g, sides), s.m.bin(b, Bin::URem, v, nine), s.m.bin(b, Bin::UDiv, v, nine));
    let (px, py) = (across(&mut s, cx, vx, 8, side), across(&mut s, cy, vy, down, groups.div_ceil(side)));
    let (mid, whole) = (s.m.f32(0.5f32.to_bits()), s.m.f32(1.0f32.to_bits()));
    for (id, e) in s.outputs.clone().iter().enumerate() {
        for c in 0..e.cols {
            let (suffix, value) = if e.kind == 3 {
                (".f32", [px, py, mid, whole][usize::from(c)])
            } else if e.comp == 9 {
                (".f32", [px, py][(usize::from(c) + id) % 2])
            } else {
                (".i32", zero)
            };
            let args = [s.m.i32(id as u32), zero, s.m.i8(c), value, v];
            s.op(b, &format!("storeVertexOutput{suffix}"), Attr::NoUnwind, void, 171, &args);
        }
    }
    s.m.terminate(b, Term::Ret);
    let mut h = host::stub_ps();
    h.stage = crate::HwStage::Ms;
    h.dxil = s.finish();
    Ok(h)
}

/// CAR-STALL-1: a pixel program with `ps`'s inputs that reads the first `reads` of their floats and
/// does `work` multiply-adds in a chain on their sum: what reading inputs costs apart from what is
/// done with them.
fn reader_ps(ps: &HostShader, reads: u32, work: u32) -> Result<HostShader, String> {
    use super::bitcode::{Attr, Bin, Term};
    use super::container::SigElement;
    let mut s = super::shader::Shader::new(true);
    let b = s.entry;
    s.inputs = host::inputs(&ps.dxil)?.into_iter().filter(|e| matches!(e.kind, 0 | 3)).collect();
    let (f32t, void) = (s.t.f32, s.t.void);
    let none = s.m.undef(s.t.i32);
    let zero = s.m.i32(0);
    let mut sum = s.m.f32(0.25f32.to_bits());
    // from 100 on: one float of each of `reads - 100` elements
    let each = reads >= 100;
    let reads = reads % 100;
    let mut left = reads;
    for (id, e) in s.inputs.clone().iter().enumerate().filter(|(_, e)| e.kind == 0 && e.comp == 9) {
        let mut used = 0;
        for c in 0..e.cols {
            if left > 0 && (!each || c == 0) {
                left -= 1;
                used |= 1 << c;
                let args = [s.m.i32(id as u32), zero, s.m.i8(c), none];
                let x = s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &args);
                sum = s.m.bin(b, Bin::Add, sum, x);
            }
        }
        s.inputs[id].usage = used;
    }
    println!("reader: {} inputs read, {work} multiply-adds", reads - left);
    let start = sum;
    for k in 0..work {
        let f = s.m.f32((0.5f32 + (k % 97) as f32 / 512.0).to_bits());
        let x = s.m.bin(b, Bin::Mul, sum, f);
        sum = s.m.bin(b, Bin::Add, x, start);
    }
    s.outputs = vec![SigElement { name: "SV_Target".into(), index: 0, kind: 16, comp: 9, interp: 0, row: Some(0), col: 0, cols: 4, usage: 15, half: false }];
    for c in 0..4u8 {
        let args = [zero, zero, s.m.i8(c), sum];
        s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &args);
    }
    s.m.terminate(b, Term::Ret);
    let mut h = host::stub_ps();
    h.dxil = s.finish();
    Ok(h)
}

fn job(host: &Host, line: &str, groups: u32) -> Result<Job, String> {
    let f: Vec<&str> = line.split_whitespace().collect();
    let (label, kind) = (f[0].to_owned(), f[1]);
    let made = |stages: Vec<&HostShader>| -> Result<(), String> {
        for s in &stages {
            if s.root_srvs.contains(&super::sites::SLOT_RTAS) {
                return Err("reads an acceleration structure: not run here".into());
            }
        }
        Ok(())
    };
    let (root, pso, compute, stages, words, views, ps_dxil, call) = match (kind, &f[2..]) {
        ("cs", [c]) => {
            let cs = translate_as_launched(c)?;
            made(vec![&cs])?;
            let (root, pso) = host.compute_pipeline(&cs)?;
            let views = root_views(&[&cs]);
            (root, pso, true, vec![cs.user_data_dwords().max(1)], vec![promoted(&cs)?], views, None, Call::Dispatch(groups))
        }
        ("ms", [m, p]) => {
            // `-`: a mesh program the ranking shows alone, with a pixel program that reads nothing.
            let ps = if *p == "-" { host::stub_ps() } else { translate_as_launched(p)? };
            let ms = translate_as_launched(m)?;
            made(vec![&ms, &ps])?;
            let (root, pso) = host.mesh_pipeline(&ms, &ps)?;
            let views = root_views(&[&ms, &ps]);
            let st = vec![ms.user_data_dwords().max(1), ps.user_data_dwords().max(1)];
            (root, pso, false, st, vec![promoted(&ms)?, promoted(&ps)?], views, Some(ps.dxil.clone()), Call::Mesh(groups))
        }
        ("vs", [v, p]) => {
            let (vs, ps) = (translate_as_launched(v)?, translate_as_launched(p)?);
            made(vec![&vs, &ps])?;
            let (root, pso) = host.pipeline(&vs, &ps)?;
            let views = root_views(&[&vs, &ps]);
            let st = vec![vs.user_data_dwords().max(1), ps.user_data_dwords().max(1)];
            let stride = host::vertex_stride(&vs.dxil)?;
            (root, pso, false, st, vec![promoted(&vs)?, promoted(&ps)?], views, Some(ps.dxil.clone()), Call::Draw { vertices: 3 * groups, stride })
        }
        ("fs" | "fv", [p]) => {
            let ps = translate_as_launched(p)?;
            made(vec![&ps])?;
            // fv: every float input of the pixel program varies across the target (x / y)
            let vs = if kind == "fv" { host::stub_vs_varying(&ps)? } else { host::stub_vs_positioned(&ps)? };
            let (root, pso) = host.pipeline(&vs, &ps)?;
            let views = root_views(&[&vs, &ps]);
            let st = vec![1, ps.user_data_dwords().max(1)];
            (root, pso, false, st, vec![Vec::new(), promoted(&ps)?], views, Some(ps.dxil.clone()), Call::Draw { vertices: 3, stride: 16 })
        }
        // ga: a made pixel program with the named one's inputs ([`reader_ps`]) under the made mesh
        ("ga" | "gb", [p, reads, work]) => {
            let ps = reader_ps(&translate_as_launched(p)?, reads.parse().expect("reads"), work.parse().expect("work"))?;
            let ms = if kind == "ga" { grid_mesh(&ps, groups)? } else { grid_mesh(&ps, 1)? };
            let (root, pso) = host.mesh_pipeline(&ms, &ps)?;
            (root, pso, false, vec![1, 1], vec![Vec::new(), Vec::new()], Vec::new(), Some(ps.dxil.clone()), Call::Mesh(if kind == "ga" { groups } else { 1 }))
        }
        // hl: a compiled pair, `<prefix>.ms.dxil` and `<prefix>.ps.dxil`; the pixel program may read
        // the input buffer as t30, space1, and both may use the spare one as u31
        ("hl", [prefix]) => {
            let read = |stage: &str| std::fs::read(format!("{prefix}.{stage}.dxil")).map_err(|e| format!("{prefix}.{stage}: {e}"));
            let (mut ms, mut ps) = (host::stub_ps(), host::stub_ps());
            ms.stage = crate::HwStage::Ms;
            (ms.dxil, ps.dxil) = (read("ms")?, read("ps")?);
            ps.root_srvs = vec![30];
            ps.root_uavs = vec![31];
            let (root, pso) = host.mesh_pipeline(&ms, &ps)?;
            let views = root_views(&[&ms, &ps]);
            (root, pso, false, vec![1, 1], vec![Vec::new(), Vec::new()], views, Some(ps.dxil.clone()), Call::Mesh(groups))
        }
        // gm: the pixel program under a made mesh of small triangles ([`grid_mesh`])
        // (then a number: with `LARP_PS_FEW_INPUTS` at that many input floats; `words`: with
        // `LARP_TABLE_WORDS_FOR` naming it, `nowords`: without)
        ("gm", [p, few @ ..]) => {
            use super::bitcode::few_inputs::{TEST, counts};
            let was = counts();
            TEST.set(few.iter().find(|n| !n.ends_with("words")).map(|n| n.parse().expect("input floats kept")));
            let ps = match few.iter().find(|n| n.ends_with("words")) {
                Some(&n) => super::lower::with_table_words_for((n == "words").then_some("pixel"), || translate_as_launched(p)),
                None => translate_as_launched(p),
            };
            TEST.set(None);
            let ps = ps?;
            let read: u32 = host::inputs(&ps.dxil)?.iter().map(|e| e.usage.count_ones()).sum();
            println!("gm {p}: {} bytes of DXIL, {read} input values read, {} floats replaced", ps.dxil.len(), counts()[1] - was[1]);
            made(vec![&ps])?;
            let ms = grid_mesh(&ps, groups)?;
            let (root, pso) = host.mesh_pipeline(&ms, &ps)?;
            let views = root_views(&[&ms, &ps]);
            let st = vec![1, ps.user_data_dwords().max(1)];
            (root, pso, false, st, vec![Vec::new(), promoted(&ps)?], views, Some(ps.dxil.clone()), Call::Mesh(groups))
        }
        _ => return Err(format!("bad job line {line:?}")),
    };
    // SAFETY: naming a live object.
    unsafe { pso.SetName(&HSTRING::from(label.as_str())) }.map_err(|e| e.to_string())?;
    let (targets, dsv) = match &ps_dxil {
        Some(d) => host::targets(d)?,
        None => (Vec::new(), DXGI_FORMAT_UNKNOWN),
    };
    Ok(Job { label, root, pso, compute, stages, words, views, targets, dsv, call, ticks: Vec::new() })
}

/// A mesh job of the equivalence check: the mesh container translated as the current
/// `LARP_MESH_LOOP` override says, drawn with [`host::probe_ps`] of its own outputs.
fn mesh_probe_job(host: &Host, label: &str, m: &str, groups: u32) -> Result<Job, String> {
    let ms = translate_as_launched(m)?;
    if ms.root_srvs.contains(&super::sites::SLOT_RTAS) {
        return Err("reads an acceleration structure: not run here".into());
    }
    let ps = host::probe_ps(&ms.dxil)?;
    let (root, pso) = host.mesh_pipeline(&ms, &ps)?;
    let views = root_views(&[&ms, &ps]);
    let stages = vec![ms.user_data_dwords().max(1), ps.user_data_dwords().max(1)];
    let (targets, dsv) = host::targets(&ps.dxil)?;
    Ok(Job { label: label.to_owned(), root, pso, compute: false, stages, views, targets, dsv, call: Call::Mesh(groups), words: Vec::new(), ticks: Vec::new() })
}

fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, uav: bool) -> Result<ID3D12Resource, String> {
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: valid descriptions and out pointer.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: bytes,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
                    ..Default::default()
                },
                state,
                None,
                &mut r,
            )
            .map_err(|e| e.to_string())?;
    }
    r.ok_or_else(|| "no buffer".into())
}

fn target(device: &ID3D12Device, size: u32, format: DXGI_FORMAT, depth: bool) -> Result<ID3D12Resource, String> {
    let mut r: Option<ID3D12Resource> = None;
    let clear = D3D12_CLEAR_VALUE {
        Format: format,
        Anonymous: if depth {
            D3D12_CLEAR_VALUE_0 { DepthStencil: D3D12_DEPTH_STENCIL_VALUE { Depth: 1.0, Stencil: 0 } }
        } else {
            D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] }
        },
    };
    // SAFETY: valid descriptions and out pointer.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(size),
                    Height: size,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: if depth { D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL } else { D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET },
                    ..Default::default()
                },
                if depth { D3D12_RESOURCE_STATE_DEPTH_WRITE } else { D3D12_RESOURCE_STATE_RENDER_TARGET },
                Some(&clear),
                &mut r,
            )
            .map_err(|e| e.to_string())?;
    }
    r.ok_or_else(|| "no target".into())
}


/// The views' buffer content with `LARP_OCC_FILL=pattern`: dword `i` from a hash of `i`,
/// half of them floats of magnitude 0.5 to 1 (positions and factors that land on the
/// target), half three packed 10-bit indices below 128 (a mesh lane's corner indices).
pub(super) fn pattern(i: u32) -> u32 {
    pattern_seeded(i, 0)
}

/// [`pattern`] from another seed (0: [`pattern`] itself): the equivalence check tries seeds
/// until a mesh program's off form writes values (`LARP_OCC_SEEDS`).
pub(super) fn pattern_seeded(i: u32, seed: u32) -> u32 {
    if (MIXED..MIXED + 16).contains(&seed) {
        let h = pattern_seeded(i ^ 0x2B2B_2B2B, seed - MIXED);
        return if (h ^ h >> 7 ^ h >> 15) & 1 == 0 { small(i ^ (seed - MIXED) << 20) } else { pattern_seeded(i, seed - MIXED) };
    }
    if (CLEAR..CLEAR + 32).contains(&seed) {
        let h = pattern_seeded(i ^ 0x1717_1717, seed - CLEAR);
        let high = if (seed - CLEAR) & 1 == 0 { 0 } else { (h ^ h >> 11) & 0x7F80 };
        return 0x3F00_0000 | high | small(i ^ (seed - CLEAR) << 20) & !1;
    }
    if seed == SMALL || seed == WIDE {
        return if seed == WIDE { small(i) | (small(i ^ 0x5A5A_5A5A) & 63) << 12 | (small(i ^ 0x3C3C_3C3C) & 7) << 18 } else { small(i) };
    }
    let mut h = i.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B ^ seed.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    if h & 1 == 1 {
        let sign = (h >> 1 & 1) << 31;
        sign | 0x3F00_0000 | (h >> 9 & 0x7F_FFFF)
    } else {
        (h >> 2) % 128 | ((h >> 11) % 128) << 10 | ((h >> 20) % 128) << 20
    }
}

/// The `k`th seed [`occ_switches_graphics_equivalence`] tries: `k`; with `LARP_OCC_FILL=whole`
/// [`SMALL`], [`WIDE`], eight of [`MIXED`], then the pattern's (CARD-NATIVE-1: with the pattern an index read
/// from memory is past every view, and a fault in the place it gives reads 0 as the right form does).
fn seed_at(k: u32) -> u32 {
    match env("LARP_OCC_FILL").as_deref() {
        Some("whole") => {}
        Some("clear") => return CLEAR + k % 32,
        _ => return k,
    }
    match k {
        0 => SMALL,
        1 => WIDE,
        k @ 2..10 => MIXED + k,
        k => k - 10,
    }
}

/// The seed of `LARP_OCC_FILL=small` ([`small`]).
pub(super) const SMALL: u32 = u32::MAX;
/// The seed of `LARP_OCC_FILL=wide`: [`small`] with 512 steps of 4096 above it, so what is read
/// as an offset lands all over the buffer (a count read as a whole dword is then out of range).
pub(super) const WIDE: u32 = u32::MAX - 1;
/// From here to `MIXED + 15`: half the dwords [`small`], half the pattern's of another seed: an index
/// read from memory is often a place in the buffer, and what is read there often a float that shows.
const MIXED: u32 = u32::MAX - 64;
/// `LARP_OCC_FILL=clear` (WATERFALL-FLAT), 32 seeds from here: every dword a float a little above 0.5
/// whose low half is a [`small`] even number (in odd seeds with more above it) and whose third byte is
/// 0: a factor that shows, a count that is nearly full, and a flag or a fade that is off, so a vertex
/// goes the long way through a program whose branches are on record flags.
const CLEAR: u32 = u32::MAX - 128;

/// `LARP_OCC_FILL=small` (DRAW-TIME-1): every dword a whole number from 64 to 127. Read as a
/// meshlet's counts it is a nearly full meshlet (64 to 127 of 128), as an index a vertex the
/// group has, as an offset a place in the buffer: the mesh programs do a full group's work.
/// With zeros or [`pattern`] their counts are out of range, they ask for one vertex and one
/// primitive, and their threads go home early (the time is then not the program's).
pub(super) fn small(i: u32) -> u32 {
    let mut h = i.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    64 + (h >> 12) % 64
}

/// The resource as a barrier or copy description takes it, WITHOUT a reference of its own: a clone
/// in a `ManuallyDrop` is never released (every draw then kept its targets and tap: the whole-draw
/// runs ended in E_OUTOFMEMORY). `r` outlives the recording call the description is made for.
fn lent(r: &ID3D12Resource) -> std::mem::ManuallyDrop<Option<ID3D12Resource>> {
    // SAFETY: an `Option` of an interface is its pointer; nothing is released through the copy.
    unsafe { std::mem::transmute_copy(r) }
}

/// The device objects every job shares: queue, list, view heap (every slot a raw view of
/// the input buffer), sampler heap, the input buffer and a UAV buffer.
struct Bench {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    cl: ID3D12GraphicsCommandList6,
    heap: ID3D12DescriptorHeap,
    samplers: ID3D12DescriptorHeap,
    input: ID3D12Resource,
    uav: ID3D12Resource,
    fence: ID3D12Fence,
    fenced: std::cell::Cell<u64>,
    /// User data from [`pattern`] (dword `k` of a stage: `pattern(0x4000_0000 + k)`), not zeros.
    ud_pattern: bool,
    /// The seed of the views' buffer and the user data ([`pattern_seeded`]; 0: [`pattern`]).
    seed: u32,
    /// User-data dwords of the first stage set to these values (dword, value) over the rest.
    ud_set: Vec<(u32, u32)>,
    /// [`Bench::fill`] has run: a table's entries hold the pattern, not zero.
    filled: bool,
    /// Flipped in every user dword that holds a table's entry (a planted fault; 0 none).
    word_plant: std::cell::Cell<u32>,
    /// Root views of these slots bound at this byte of the input buffer (slot, byte), not at 0.
    root_at: Vec<(u8, u64)>,
    /// The mesh prepass buffer's address, for root views of `SLOT_PREPASS` (0: none).
    prepass: u64,
}

impl Bench {
    /// SAFETY (all methods): D3D12 calls on live objects with valid descriptions; every
    /// resource and heap outlives the lists that use them, each of which is waited for.
    unsafe fn new(host: &Host, fill: bool) -> Bench {
        unsafe {
            let device = host.device.clone();
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let cl: ID3D12GraphicsCommandList6 = device
                .CreateCommandList::<_, _, ID3D12GraphicsCommandList>(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap()
                .cast()
                .unwrap();
            cl.Close().unwrap();
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: HEAP,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap();
            // CAR-STALL-1 (`LARP_SD_INPUT`): `pc` = the input buffer in the PC's memory (an upload heap,
            // as a list's scratch memory may be), `bar` = the card's memory the processor maps.
            let input = match env("LARP_SD_INPUT").as_deref() {
                Some("pc") => buffer(&device, ZEROS, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false).unwrap(),
                Some("bar") => buffer(&device, ZEROS, D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_RESOURCE_STATE_COMMON, false).unwrap(),
                _ => buffer(&device, ZEROS, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false).unwrap(),
            };
            let uav = buffer(&device, ZEROS, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true).unwrap();
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: (ZEROS / 4) as u32, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
                },
            };
            for slot in 0..HEAP as usize {
                device.CreateShaderResourceView(&input, Some(&raw), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot * step });
            }
            let samplers: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: SAMPLERS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap();
            let sstep = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
            let scpu = samplers.GetCPUDescriptorHandleForHeapStart();
            for slot in 0..SAMPLERS as usize {
                device.CreateSampler(
                    &D3D12_SAMPLER_DESC {
                        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        MaxLOD: f32::MAX,
                        ..Default::default()
                    },
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: scpu.ptr + slot * sstep },
                );
            }
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let mut b = Bench { device, queue, alloc, cl, heap, samplers, input, uav, fence, fenced: std::cell::Cell::new(0), ud_pattern: false, seed: 0, ud_set: Vec::new(), filled: false, word_plant: std::cell::Cell::new(0), root_at: Vec::new(), prepass: 0 };
            if fill {
                b.fill(0);
            }
            b
        }
    }

    /// CAR-STALL-1: every heap slot a view of the input from another place on, so that a program that
    /// takes the wrong slot reads other values (one view in all slots hides it). Every second slot
    /// is one of 61 textures, each of its own colour. Keep what it gives while the heap is used.
    unsafe fn views_apart(&self) -> Vec<ID3D12Resource> {
        unsafe {
            const KINDS: u32 = 61;
            let rtvs: ID3D12DescriptorHeap = self
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: KINDS, ..Default::default() })
                .unwrap();
            let rstep = self.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let textures: Vec<ID3D12Resource> = (0..KINDS).map(|_| target(&self.device, 16, DXGI_FORMAT_R8G8B8A8_UNORM, false).unwrap()).collect();
            self.begin();
            for (k, t) in textures.iter().enumerate() {
                let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtvs.GetCPUDescriptorHandleForHeapStart().ptr + k * rstep };
                self.device.CreateRenderTargetView(t, None, h);
                let c = |n: u32| (pattern_seeded(8 * k as u32 + n, 77) >> 24) as f32 / 255.0;
                self.cl.ClearRenderTargetView(h, &[c(0), c(1), c(2), c(3)], None);
                self.cl.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: lent(t),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_RENDER_TARGET,
                            StateAfter: D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                        }),
                    },
                    ..Default::default()
                }]);
            }
            self.submit();
            let step = self.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = self.heap.GetCPUDescriptorHandleForHeapStart();
            for slot in 0..HEAP - 16 {
                if slot & 1 != 0 {
                    let t = &textures[(slot.wrapping_mul(0x9E37_79B9) >> 8) as usize % textures.len()];
                    self.device.CreateShaderResourceView(t, None, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot as usize * step });
                    continue;
                }
                let first = u64::from(slot.wrapping_mul(0x9E37_79B9) >> 20) * 64;
                let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: (ZEROS / 4 - first) as u32, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
                    },
                };
                self.device.CreateShaderResourceView(&self.input, Some(&raw), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot as usize * step });
            }
            textures
        }
    }

    /// CAR-STALL-1 (`LARP_SD_SPREAD=<MB>`): the filled input repeated over a buffer of that size, and
    /// every view moved to one of its copies by its slot: each program reads the same values, from
    /// places as far apart as a title's buffers are. Called after [`Bench::fill`].
    unsafe fn spread(&self, mb: u64) -> ID3D12Resource {
        unsafe {
            let copies = (mb << 20) / ZEROS;
            let wide = buffer(&self.device, copies * ZEROS, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false).unwrap();
            self.begin();
            for k in 0..copies {
                self.cl.CopyBufferRegion(&wide, k * ZEROS, &self.input, 0, ZEROS);
            }
            self.submit();
            let step = self.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = self.heap.GetCPUDescriptorHandleForHeapStart();
            for slot in 0..HEAP {
                let k = u64::from(slot.wrapping_mul(0x9E37_79B9) >> 12) % copies;
                let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV { FirstElement: k * ZEROS / 4, NumElements: (ZEROS / 4) as u32, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
                    },
                };
                self.device.CreateShaderResourceView(&wide, Some(&raw), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot as usize * step });
            }
            wide
        }
    }

    /// The views' buffer from [`pattern_seeded`] with `seed`, and user data from it too
    /// when [`Self::ud_pattern`].
    unsafe fn fill(&mut self, seed: u32) {
        unsafe {
            self.seed = seed;
            self.filled = true;
            let up = buffer(&self.device, ZEROS, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false).unwrap();
            let mut p = std::ptr::null_mut();
            up.Map(0, None, Some(&mut p)).unwrap();
            let words = std::slice::from_raw_parts_mut(p.cast::<u32>(), (ZEROS / 4) as usize);
            // `LARP_OCC_MAGIC=<hex>[,<hex>...]`: from seed MAGIC_FROM on (past the seeds the
            // other programs were counted on, so their inputs stay as they were), one dword in
            // four holds one of these values: a program that does its work only when a loaded
            // dword equals a marker (c89489af: 0x00CDFFFF) never meets it in the pattern.
            let magic: Vec<u32> = env("LARP_OCC_MAGIC")
                .map(|v| v.split(',').map(|x| u32::from_str_radix(x.trim().trim_start_matches("0x"), 16).expect("LARP_OCC_MAGIC hex")).collect())
                .unwrap_or_default();
            for (i, w) in words.iter_mut().enumerate() {
                *w = pattern_seeded(i as u32, seed);
                if seed >= MAGIC_FROM && !magic.is_empty() {
                    let h = pattern_seeded(i as u32 ^ 0x5A5A_0000, seed);
                    if h >> 3 & 3 == 0 {
                        *w = magic[(h >> 5) as usize % magic.len()];
                    }
                }
            }
            if env("LARP_SD_INPUT").as_deref() == Some("pc") {
                let mut q = std::ptr::null_mut();
                self.input.Map(0, None, Some(&mut q)).unwrap();
                std::ptr::copy_nonoverlapping(words.as_ptr(), q.cast::<u32>(), words.len());
                self.input.Unmap(0, None);
                up.Unmap(0, None);
                return;
            }
            up.Unmap(0, None);
            self.begin();
            self.cl.CopyBufferRegion(&self.input, 0, &up, 0, ZEROS);
            self.submit();
            drop(up);
        }
    }

    /// `bytes` copied into the input buffer at byte `at` (over what is there).
    unsafe fn overlay(&self, at: u64, bytes: &[u8]) {
        unsafe {
            let n = (bytes.len() as u64).max(4);
            let up = buffer(&self.device, n, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false).unwrap();
            let mut p = std::ptr::null_mut();
            up.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len());
            up.Unmap(0, None);
            self.begin();
            self.cl.CopyBufferRegion(&self.input, at, &up, 0, bytes.len() as u64);
            self.submit();
        }
    }

    /// `LARP_OCC_SET=<dword>=<hex>[,..]` (CUT2-MARCH): these dwords of the views' buffer set over
    /// the fill, e.g. a material record's fields (de41d84c: its parallax scale and height map index).
    unsafe fn set_words(&self) {
        let Some(v) = env("LARP_OCC_SET") else { return };
        for item in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (k, x) = item.split_once('=').expect("LARP_OCC_SET: <dword>=<hex>");
            let k: u64 = k.trim().parse().expect("LARP_OCC_SET dword");
            let x = u32::from_str_radix(x.trim().trim_start_matches("0x"), 16).expect("LARP_OCC_SET hex");
            // SAFETY: as `overlay`.
            unsafe { self.overlay(4 * k, &x.to_le_bytes()) };
        }
        eprintln!("set words: {v}");
    }

    /// `LARP_OCC_TEX=<slot>[,..]` (CUT2-MARCH): these heap slots hold a 512 by 512 RGBA8 height map
    /// (every channel the height: smooth waves of 0.1 to 0.9, so a parallax march leaves after a
    /// different step in different pixels) in place of the raw view; `LARP_OCC_TEX_Z=<0..255>`:
    /// one height everywhere instead (0: a march runs all its steps, 255: it leaves at the first).
    /// `LARP_OCC_SAMPLER=wrap-linear|wrap-aniso`: every sampler slot that filter with wrapping
    /// (default point, clamped). The resources are returned, to be kept while the jobs run.
    unsafe fn height_maps(&self) -> Vec<ID3D12Resource> {
        let mut keep = Vec::new();
        unsafe {
            if let Some(s) = env("LARP_OCC_SAMPLER") {
                let (filter, aniso) = match s.as_str() {
                    "wrap-linear" => (D3D12_FILTER_MIN_MAG_MIP_LINEAR, 1),
                    "wrap-aniso" => (D3D12_FILTER_ANISOTROPIC, 16),
                    other => panic!("LARP_OCC_SAMPLER={other}"),
                };
                let sstep = self.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
                let scpu = self.samplers.GetCPUDescriptorHandleForHeapStart();
                for slot in 0..SAMPLERS as usize {
                    self.device.CreateSampler(
                        &D3D12_SAMPLER_DESC {
                            Filter: filter,
                            AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                            AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                            AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                            MaxAnisotropy: aniso,
                            MaxLOD: f32::MAX,
                            ..Default::default()
                        },
                        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: scpu.ptr + slot * sstep },
                    );
                }
                eprintln!("samplers: {s}");
            }
            let Some(v) = env("LARP_OCC_TEX") else { return keep };
            const SIDE: u32 = 512;
            let flat: Option<u8> = env("LARP_OCC_TEX_Z").map(|z| z.parse().expect("LARP_OCC_TEX_Z: 0..255"));
            let tau = std::f32::consts::TAU;
            let mut texels = vec![0u32; (SIDE * SIDE) as usize];
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let (u, w) = (x as f32 / SIDE as f32, y as f32 / SIDE as f32);
                    let h = flat.unwrap_or_else(|| {
                        let f = 0.5 + 0.2 * (tau * (3.0 * u + 0.5 * w)).sin() + 0.13 * (tau * (5.0 * w - 1.3 * u)).sin() + 0.07 * (tau * 17.0 * (u + 0.7 * w)).sin();
                        (f.clamp(0.0, 1.0) * 255.0).round() as u8
                    });
                    texels[(y * SIDE + x) as usize] = u32::from_le_bytes([h, h, h, 255]);
                }
            }
            let tex = self.texture(SIDE, SIDE, &texels);
            let step = self.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = self.heap.GetCPUDescriptorHandleForHeapStart();
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
            };
            for slot in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let slot: usize = slot.parse().expect("LARP_OCC_TEX slot");
                assert!(slot < HEAP as usize, "LARP_OCC_TEX slot {slot}");
                self.device.CreateShaderResourceView(&tex, Some(&view), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot * step });
            }
            eprintln!("height maps at heap slots {v} ({})", flat.map_or("waves".to_owned(), |z| format!("flat {z}")));
            keep.push(tex);
        }
        keep
    }

    /// An RGBA8 texture of one level holding `rgba`, `width` (a multiple of 64) by `height` texels
    /// (0: one of one dimension), to be read.
    unsafe fn texture(&self, width: u32, height: u32, rgba: &[u32]) -> ID3D12Resource {
        unsafe {
            assert_eq!(rgba.len(), (width * height.max(1)) as usize);
            let mut tex: Option<ID3D12Resource> = None;
            self.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: if height == 0 { D3D12_RESOURCE_DIMENSION_TEXTURE1D } else { D3D12_RESOURCE_DIMENSION_TEXTURE2D },
                        Width: u64::from(width),
                        Height: height.max(1),
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut tex,
                )
                .unwrap();
            let tex = tex.unwrap();
            let pitch = 4 * width; // a multiple of 256
            let up = buffer(&self.device, u64::from(pitch * height.max(1)), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false).unwrap();
            let mut p = std::ptr::null_mut();
            up.Map(0, None, Some(&mut p)).unwrap();
            let texels = std::slice::from_raw_parts_mut(p.cast::<u32>(), rgba.len());
            texels.copy_from_slice(rgba);
            up.Unmap(0, None);
            self.begin();
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: lent(&tex), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: lent(&up),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: width, Height: height.max(1), Depth: 1, RowPitch: pitch },
                    },
                },
            };
            self.cl.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            self.cl.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: lent(&tex),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                        StateAfter: D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                    }),
                },
                ..Default::default()
            }]);
            self.submit();
            drop(up);
            tex
        }
    }

    /// `LARP_OCC_LOOK=<slot>:<1|2>[,..]` (WATERFALL-FLAT): these heap slots hold a look-up texture of
    /// one or two dimensions, 64 texels a side, no two channels alike and none 0, in place of the raw
    /// view (a sample of which reads 0). With `LARP_OCC_SET` a table's word names the slot. The
    /// resources are returned, to be kept while the jobs run.
    unsafe fn look_ups(&self) -> Vec<ID3D12Resource> {
        let mut keep = Vec::new();
        let Some(v) = env("LARP_OCC_LOOK") else { return keep };
        for item in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (slot, dims) = item.split_once(':').expect("LARP_OCC_LOOK: <slot>:<1|2>");
            let slot: usize = slot.parse().expect("LARP_OCC_LOOK slot");
            assert!(slot < HEAP as usize && ["1", "2"].contains(&dims), "LARP_OCC_LOOK {item}");
            let side = if dims == "2" { 64u32 } else { 0 };
            let rgba: Vec<u32> = (0..64 * side.max(1))
                .map(|i| u32::from_le_bytes([1 + (i % 64) as u8, 70 + (i / 64) as u8, 140 + (i % 61) as u8, 205 + (i % 47) as u8]))
                .collect();
            // SAFETY: as `height_maps`.
            unsafe {
                let tex = self.texture(64, side, &rgba);
                let step = self.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
                let cpu = self.heap.GetCPUDescriptorHandleForHeapStart();
                self.device.CreateShaderResourceView(&tex, None, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot * step });
                keep.push(tex);
            }
        }
        eprintln!("look-up textures: {v}");
        keep
    }

    unsafe fn begin(&self) {
        unsafe {
            self.alloc.Reset().unwrap();
            self.cl.Reset(&self.alloc, None).unwrap();
            self.cl.SetDescriptorHeaps(&[Some(self.heap.clone()), Some(self.samplers.clone())]);
        }
    }

    /// Closes, runs and waits for the list; panics on a removed device.
    unsafe fn submit(&self) {
        unsafe {
            self.cl.Close().unwrap();
            self.queue.ExecuteCommandLists(&[Some(self.cl.cast().unwrap())]);
            let n = self.fenced.get() + 1;
            self.fenced.set(n);
            self.queue.Signal(&self.fence, n).unwrap();
            while self.fence.GetCompletedValue() < n {
                if let Err(r) = self.device.GetDeviceRemovedReason() {
                    panic!("device removed after list {n}: {r:?}");
                }
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            // a removed device signals every fence (u64::MAX): the loop above ends without a word
            if let Err(r) = self.device.GetDeviceRemovedReason() {
                panic!("device removed in list {n}: {r:?}");
            }
        }
    }

    /// The job's pipeline, root data (zero user data, root views of the input buffer and
    /// the UAV buffer) and, for graphics, its targets and a viewport of `size`.
    unsafe fn bind(&self, j: &Job, rtvs: &[D3D12_CPU_DESCRIPTOR_HANDLE], dsv: Option<&D3D12_CPU_DESCRIPTOR_HANDLE>, size: u32) {
        unsafe {
            let cl = &self.cl;
            cl.SetPipelineState(&j.pso);
            if j.compute {
                cl.SetComputeRootSignature(&j.root);
            } else {
                cl.SetGraphicsRootSignature(&j.root);
            }
            for (p, &dwords) in j.stages.iter().enumerate() {
                let mut ud: Vec<u32> = (0..dwords).map(|k| if self.ud_pattern { pattern_seeded(0x4000_0000 + k, self.seed) } else { 0 }).collect();
                // what the list, bound at the input's first byte, holds at the entry
                for &(at, table, entry) in j.words.get(p).into_iter().flatten() {
                    let dword = u64::from(ud[table as usize] / 4) + u64::from(entry);
                    assert!(dword < ZEROS / 4, "{}: a promoted entry outside the input: run it without LARP_OCC_UD", j.label);
                    ud[at as usize] = if self.filled { pattern_seeded(dword as u32, self.seed) ^ self.word_plant.get() } else { 0 };
                }
                if p == 0 {
                    for &(k, v) in &self.ud_set {
                        if let Some(w) = ud.get_mut(k as usize) {
                            *w = v;
                        }
                    }
                }
                if j.compute {
                    cl.SetComputeRoot32BitConstants(p as u32, dwords, ud.as_ptr().cast(), 0);
                } else {
                    cl.SetGraphicsRoot32BitConstants(p as u32, dwords, ud.as_ptr().cast(), 0);
                }
            }
            for &(p, slot, kind) in &j.views {
                let at = self.root_at.iter().find(|r| r.0 == slot && kind == 1).map_or(0, |r| r.1);
                let (z, u) = if slot == super::SLOT_PREPASS && kind != 0 && self.prepass != 0 {
                    (self.prepass, self.prepass)
                } else {
                    (self.input.GetGPUVirtualAddress() + at, self.uav.GetGPUVirtualAddress())
                };
                match (j.compute, kind) {
                    (true, 0) => cl.SetComputeRootConstantBufferView(p, z),
                    (true, 1) => cl.SetComputeRootShaderResourceView(p, z),
                    (true, _) => cl.SetComputeRootUnorderedAccessView(p, u),
                    (false, 0) => cl.SetGraphicsRootConstantBufferView(p, z),
                    (false, 1) => cl.SetGraphicsRootShaderResourceView(p, z),
                    (false, _) => cl.SetGraphicsRootUnorderedAccessView(p, u),
                }
            }
            if !j.compute {
                cl.OMSetRenderTargets(rtvs.len() as u32, Some(rtvs.as_ptr()), false, dsv.map(|d| d as *const _));
                cl.RSSetViewports(&[D3D12_VIEWPORT { Width: size as f32, Height: size as f32, MaxDepth: 1.0, ..Default::default() }]);
                cl.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: size as i32, bottom: size as i32 }]);
                cl.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            }
        }
    }
}

/// The host's widest wave, as a launch sets it (larp-gpu host.rs: `WaveLaneCountMax`): 32
/// on NVIDIA, which makes console wave64 programs their wave32 forms.
fn launch_waves(host: &Host) {
    let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: a feature query into a structure of its size.
    unsafe { host.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32) }.expect("options1");
    super::set_host_max_wave(o1.WaveLaneCountMax);
    eprintln!("host waves {}..{} lanes", o1.WaveLaneCountMin, o1.WaveLaneCountMax);
}

/// A target's bytes, row by row without the copy's padding.
unsafe fn read_target(b: &Bench, t: &ID3D12Resource, state: D3D12_RESOURCE_STATES) -> Vec<u8> {
    unsafe {
        let desc = t.GetDesc();
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
        b.device.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
        let back = buffer(&b.device, total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false).unwrap();
        b.begin();
        let to = |s0, s1| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: lent(&t),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: s0,
                    StateAfter: s1,
                }),
            },
            ..Default::default()
        };
        b.cl.ResourceBarrier(&[to(state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: lent(&back),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: lent(&t),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        b.cl.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        b.cl.ResourceBarrier(&[to(D3D12_RESOURCE_STATE_COPY_SOURCE, state)]);
        b.submit();
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).unwrap();
        let mut out = Vec::with_capacity((rows as u64 * row_bytes) as usize);
        for r in 0..rows as usize {
            let row = std::slice::from_raw_parts(p.cast::<u8>().add(r * fp.Footprint.RowPitch as usize), row_bytes as usize);
            out.extend_from_slice(row);
        }
        back.Unmap(0, None);
        out
    }
}

/// `LARP_MESH_LOOP` on the device (LARP-SHADER-2): each `ms` job of `LARP_OCC_JOBS` drawn
/// on the pattern ([`pattern`]) with its mesh program translated off, on (the loop) and in
/// the planted wrong form (the loop skips the first wave); every output value each thread
/// writes ([`super::xcost::TAP`]), the drawing statistics, every target and the depth
/// compared with off's. A job counts only where off wrote an output value: nothing
/// written proves nothing. Passes where every counted
/// job's on form is the same as off and the planted form differs from off in every one.
///
/// `LARP_OCC_MESH_PASSES` set (TRANSLATOR-GAPS): the three forms are the loop, the loop with
/// `LARP_MESH_PASSES` (it ends after the last pass the counts asked for reach) and that with
/// its planted wrong form (it ends at half the count), compared the same way; a line gives
/// the passes each group had a writing thread in.
#[test]
#[ignore = "a title's mesh programs named by LARP_OCC_JOBS: run by hand on the device"]
fn occ_mesh_equivalence() {
    use super::xcost::{MESH_LOOP, MESH_OFF, MESH_PLANTED, MeshOverride};
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let jobs_file = env("LARP_OCC_JOBS").expect("LARP_OCC_JOBS names the job list");
    let groups: u32 = env("LARP_OCC_GROUPS").map_or(256, |s| s.parse().expect("groups"));
    let size: u32 = env("LARP_OCC_SIZE").map_or(512, |s| s.parse().expect("size"));
    let host = Host::new().expect("device");
    launch_waves(&host);
    // Every vertex output and primitive the mesh programs write also goes to this slot
    // (`Lower::tap`), a record of 64 dwords a thread: the values compared.
    const TAP_SLOT: u32 = HEAP - 10;
    let tap_before = super::xcost::TAP.replace(Some(TAP_SLOT));
    let (mut counted, mut same, mut planted_caught, mut blank, mut skipped) = (0, 0, 0, 0, 0);
    let (mut seeded, mut values_total) = (0u32, 0usize);
    let mut bad = Vec::new();
    let passes = env("LARP_OCC_MESH_PASSES").is_some();
    // `LARP_OCC_MESH_READS` (DRAW-TIME-1): the arms are the looped program, the looped program
    // with `LARP_MESH_LOOP_READS`, and its planted wrong form.
    let reads = env("LARP_OCC_MESH_READS").is_some();
    // `LARP_OCC_MESH_PASSES`: the counted jobs with a group whose last writing thread is past
    // the first pass (only there can an early end come too early), and those of them the
    // planted form was caught in.
    let (mut late_jobs, mut late_caught) = (0u32, 0u32);
    let mut late = false;
    // SAFETY: see `Bench`.
    unsafe {
        let mut b = Bench::new(&host, true);
        b.ud_pattern = true;
        let rtv_heap: ID3D12DescriptorHeap =
            b.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 8, ..Default::default() }).unwrap();
        let dsv_heap: ID3D12DescriptorHeap =
            b.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: 1, ..Default::default() }).unwrap();
        let rstep = b.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
        let stats_heap: ID3D12QueryHeap = {
            let mut q: Option<ID3D12QueryHeap> = None;
            b.device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1, Count: 1, NodeMask: 0 }, &mut q).unwrap();
            q.unwrap()
        };
        let stats_back = buffer(&b.device, 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false).unwrap();
        // The tap starts as SENTINEL in every dword, so a value written as zero counts as
        // written; a job is tried on seeds 0.. (`LARP_OCC_SEEDS`, default 1) until its off
        // form writes a value other than zero.
        let seeds: u32 = env("LARP_OCC_SEEDS").map_or(1, |s| s.parse().expect("seeds"));
        let tap_bytes = u64::from(groups) * 128 * 256;
        let sentinel_up = buffer(&b.device, tap_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false).unwrap();
        {
            let mut p = std::ptr::null_mut();
            sentinel_up.Map(0, None, Some(&mut p)).unwrap();
            std::slice::from_raw_parts_mut(p.cast::<u32>(), (tap_bytes / 4) as usize).fill(SENTINEL);
            sentinel_up.Unmap(0, None);
        }
        for line in std::fs::read_to_string(&jobs_file).expect("jobs").lines().map(str::trim) {
            if line.is_empty() || line.starts_with('#') || line.split_whitespace().nth(1) != Some("ms") {
                continue;
            }
            let label = line.split_whitespace().next().unwrap_or_default().to_owned();
            let count = || if passes { super::ports::mesh_passes_counts().0 } else if reads { super::xcost::mesh_loop_reads_counts().0 } else { super::xcost::mesh_counts().0 };
            let made_before = count();
            let made: Result<Vec<Job>, String> = [MESH_OFF, MESH_LOOP, MESH_PLANTED]
                .into_iter()
                .enumerate()
                .map(|(arm, form)| {
                    let m = line.split_whitespace().nth(2).unwrap_or_default();
                    if passes {
                        let _o = MeshOverride::set(MESH_LOOP);
                        super::ports::with_mesh_passes(arm != 0, arm == 2, || mesh_probe_job(&host, &label, m, groups))
                    } else if reads {
                        let _o = MeshOverride::set(MESH_LOOP);
                        super::xcost::with_mesh_loop_reads(arm != 0, arm == 2, || mesh_probe_job(&host, &label, m, groups))
                    } else {
                        let _o = MeshOverride::set(form);
                        mesh_probe_job(&host, &label, m, groups)
                    }
                })
                .collect();
            let (looped_before, looped_after) =
                (made_before, count());
            if reads {
                eprintln!("{label}: reads moved before the loop: {:?}", super::xcost::LAST_READS.get());
            }
            let jobs = match made {
                Ok(j) => j,
                Err(e) => {
                    eprintln!("{label}: NOT RUN: {e}");
                    skipped += 1;
                    continue;
                }
            };
            if looped_after < looped_before + 2 {
                if passes {
                    eprintln!("{label}: the loop was not given its early end: {:?}", super::ports::LAST_MESH_PASSES.get());
                }
                eprintln!("{label}: the mesh program was not looped (left as it was): not compared");
                skipped += 1;
                continue;
            }
            let mut pictures: Vec<Vec<Vec<u8>>> = Vec::new();
            let mut stats = Vec::new();
            let mut taps: Vec<Vec<u32>> = Vec::new();
            let mut seed_used = 0;
            for seed in 0..seeds {
            if b.seed != seed {
                b.fill(seed);
            }
            pictures.clear();
            stats.clear();
            taps.clear();
            seed_used = seed;
            for j in &jobs {
                let mut keep = Vec::new();
                let mut rtvs = vec![D3D12_CPU_DESCRIPTOR_HANDLE::default(); j.targets.iter().map(|t| t.0 as usize + 1).max().unwrap_or(0)];
                for &(row, format) in &j.targets {
                    let t = target(&b.device, size, format, false).unwrap();
                    let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_heap.GetCPUDescriptorHandleForHeapStart().ptr + row as usize * rstep };
                    b.device.CreateRenderTargetView(&t, None, h);
                    rtvs[row as usize] = h;
                    keep.push((t, false));
                }
                for row in 0..rtvs.len() {
                    if rtvs[row].ptr == 0 {
                        let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_heap.GetCPUDescriptorHandleForHeapStart().ptr + row * rstep };
                        let desc = D3D12_RENDER_TARGET_VIEW_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D, ..Default::default() };
                        b.device.CreateRenderTargetView(None, Some(&desc), h);
                        rtvs[row] = h;
                    }
                }
                let dsv = (j.dsv != DXGI_FORMAT_UNKNOWN).then(|| {
                    let t = target(&b.device, size, j.dsv, true).unwrap();
                    let h = dsv_heap.GetCPUDescriptorHandleForHeapStart();
                    b.device.CreateDepthStencilView(&t, None, h);
                    keep.push((t, true));
                    h
                });
                let tap = buffer(&b.device, tap_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, true).unwrap();
                let step = b.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
                let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: (tap_bytes / 4) as u32, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                    },
                };
                b.device.CreateUnorderedAccessView(&tap, None, Some(&uav_desc), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: b.heap.GetCPUDescriptorHandleForHeapStart().ptr + TAP_SLOT as usize * step });
                b.begin();
                b.cl.CopyBufferRegion(&tap, 0, &sentinel_up, 0, tap_bytes);
                b.cl.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: lent(&tap),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                            StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        }),
                    },
                    ..Default::default()
                }]);
                for (k, h) in rtvs.iter().enumerate() {
                    if j.targets.iter().any(|t| t.0 as usize == k) {
                        b.cl.ClearRenderTargetView(*h, &[0.0; 4], None);
                    }
                }
                if let Some(d) = &dsv {
                    b.cl.ClearDepthStencilView(*d, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 1.0, 0, None);
                }
                b.bind(j, &rtvs, dsv.as_ref(), size);
                let Call::Mesh(g) = j.call else { unreachable!() };
                b.cl.BeginQuery(&stats_heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0);
                b.cl.DispatchMesh(g, 1, 1);
                b.cl.EndQuery(&stats_heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0);
                b.cl.ResolveQueryData(&stats_heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0, 1, &stats_back, 0);
                b.submit();
                let mut p = std::ptr::null_mut();
                stats_back.Map(0, None, Some(&mut p)).unwrap();
                let st = *p.cast::<D3D12_QUERY_DATA_PIPELINE_STATISTICS1>();
                stats_back.Unmap(0, None);
                stats.push((st.MSInvocations, st.MSPrimitives, st.CInvocations, st.CPrimitives, st.PSInvocations));
                let back = buffer(&b.device, tap_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false).unwrap();
                b.begin();
                b.cl.CopyBufferRegion(&back, 0, &tap, 0, tap_bytes);
                b.submit();
                let mut p = std::ptr::null_mut();
                back.Map(0, None, Some(&mut p)).unwrap();
                taps.push(std::slice::from_raw_parts(p.cast::<u32>(), (tap_bytes / 4) as usize).to_vec());
                back.Unmap(0, None);
                let mut pic = Vec::new();
                for (t, depth) in &keep {
                    let state = if *depth { D3D12_RESOURCE_STATE_DEPTH_WRITE } else { D3D12_RESOURCE_STATE_RENDER_TARGET };
                    pic.push(read_target(&b, t, state));
                }
                pictures.push(pic);
            }
            if taps[0].iter().any(|&x| x != SENTINEL && x != 0) {
                break;
            }
            }
            let cleared = |pic: &Vec<Vec<u8>>, j: &Job| {
                let colours = j.targets.len();
                pic.iter().enumerate().all(|(k, bytes)| {
                    if k < colours {
                        bytes.iter().all(|&x| x == 0)
                    } else {
                        // depth cleared to 1.0 (any format): every texel alike
                        bytes.chunks(4).all(|c| c == &bytes[..4])
                    }
                })
            };
            let differs = |a: &Vec<Vec<u8>>, z: &Vec<Vec<u8>>| -> usize {
                a.iter().zip(z).map(|(x, y)| x.iter().zip(y).filter(|(p, q)| p != q).count()).sum()
            };
            eprintln!("{label}: (mesh lanes, mesh primitives, clipper in, clipper out, pixels) off {:?} on {:?} planted {:?}", stats[0], stats[1], stats[2]);
            // Mesh lanes differ by design (one wave a group on): primitives, clipping and pixels must not.
            let drawn = |t: &(u64, u64, u64, u64, u64)| (t.1, t.2, t.3, t.4);
            if drawn(&stats[0]) != drawn(&stats[1]) {
                bad.push(format!("{label}: pipeline statistics differ: off {:?} on {:?}", stats[0], stats[1]));
            }
            let written = taps[0].iter().filter(|&&x| x != SENTINEL).count();
            let values = taps[0].iter().filter(|&&x| x != SENTINEL && x != 0).count();
            let tap_diff = |k: usize| taps[0].iter().zip(&taps[k]).filter(|(a, z)| a != z).count();
            if values == 0 {
                eprintln!("{label}: off wrote {written} output dwords, none other than zero, on {seeds} seed(s): NOT COUNTED");
                blank += 1;
                continue;
            }
            counted += 1;
            values_total += values;
            if seed_used > 0 {
                seeded += 1;
            }
            if passes {
                // Per group: the passes up to its last thread that wrote an output (0: none).
                let mut needed = [0u32; 5];
                for g in 0..groups as usize {
                    let wrote = |t: usize| taps[0][(g * 128 + t) * 64..(g * 128 + t + 1) * 64].iter().any(|&x| x != SENTINEL);
                    needed[(0..128).rev().find(|&t| wrote(t)).map_or(0, |t| t / 32 + 1)] += 1;
                }
                eprintln!("{label}: groups by the passes that hold their last writing thread (none, 1, 2, 3, 4): {needed:?}");
                late = needed[2..].iter().any(|&n| n != 0);
                late_jobs += u32::from(late);
            }
            let drew = !cleared(&pictures[0], &jobs[0]);
            let (d_on, d_planted) = (
                differs(&pictures[0], &pictures[1]) + tap_diff(1),
                differs(&pictures[0], &pictures[2]) + tap_diff(2),
            );
            eprintln!("{label}: seed {seed_used}, output dwords written {written} ({values} not zero), picture {}; differing from off (target bytes + output dwords): on {d_on}, planted {d_planted}", if drew { "drawn" } else { "blank" });
            if d_on == 0 {
                same += 1;
            } else {
                bad.push(format!("{label}: on differs from off in {d_on} bytes"));
            }
            // the planted form shows in the values or in what it drew (its first wave's
            // outputs left unwritten)
            if d_planted > 0 || drawn(&stats[0]) != drawn(&stats[2]) {
                planted_caught += 1;
                late_caught += u32::from(passes && late);
            } else if passes && !late {
                eprintln!("{label}: planted NOT SHOWN: every group ends in the first pass, which always runs, and the primitives left unculled did not show");
            }
        }
    }
    super::xcost::TAP.set(tap_before);
    println!("mesh loop equivalence: {counted} counted ({seeded} on a seed past 0; {values_total} output dwords other than zero compared), {same} same as off, planted caught in {planted_caught}, {blank} blank (not counted), {skipped} not run or not looped");
    assert!(counted > 0, "no job wrote an output value: the check proves nothing");
    assert!(bad.is_empty(), "{bad:#?}");
    if passes {
        // The early end can only come too early where a group needs a pass past the first:
        // there the planted form must be caught, and there must be such a job.
        println!("mesh passes: {late_jobs} job(s) with a group past the first pass, planted caught in {late_caught} of them");
        assert!(late_jobs > 0, "no job has a group past the first pass: an early end that comes too early could not show");
        assert!(late_caught == late_jobs, "the planted early end was caught in {late_caught} of {late_jobs} jobs that have a group past the first pass");
        return;
    }
    assert!(planted_caught == counted, "the planted wrong form was caught in {planted_caught} of {counted}: the comparison cannot fail there");
}

/// The UAV buffer's dwords, read back (DC-SPEC-1's differential test compares
/// the output every thread wrote, exactly).
unsafe fn read_uav(b: &Bench) -> Vec<u32> {
    unsafe {
        let back = buffer(&b.device, ZEROS, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false).unwrap();
        b.begin();
        b.cl.CopyBufferRegion(&back, 0, &b.uav, 0, ZEROS);
        b.submit();
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).unwrap();
        let words = std::slice::from_raw_parts(p.cast::<u32>(), (ZEROS / 4) as usize);
        let out = words.to_vec();
        back.Unmap(0, None);
        out
    }
}

/// DC-SPEC-1 native differential test: each `cs` job of `LARP_OCC_JOBS` run with
/// its program translated three ways — general, specialized with its Constants
/// user-data dwords folded to the values the harness binds
/// (`pattern_seeded(0x4000_0000 + index, 0)`, `ud_pattern`), and specialized with
/// a PLANTED wrong value (the first dword inverted). The root UAV is compared
/// dword for dword: the correct specialization must equal the general program
/// EXACTLY (tolerance 0), and the planted one must differ (the wrong invariant
/// is caught). A job counts only where the general program wrote a non-zero
/// output: nothing written proves nothing. Run by hand on the device:
/// `cargo test -p larp-shader --lib occ_spec_equivalence -- --ignored --nocapture`
/// with `LARP_OCC_JOBS` naming `<label> cs <container>` lines (the hot computes).
#[test]
#[ignore = "a title's compute programs named by LARP_OCC_JOBS: run by hand on the device"]
fn occ_spec_equivalence() {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let jobs_file = env("LARP_OCC_JOBS").expect("LARP_OCC_JOBS names the job list");
    let groups: u32 = env("LARP_OCC_GROUPS").map_or(256, |s| s.parse().expect("groups"));
    let host = Host::new().expect("device");
    launch_waves(&host);
    // SAFETY: see `Bench`.
    let mut b = unsafe { Bench::new(&host, true) };
    b.ud_pattern = true;
    unsafe { b.fill(0) };
    let zeros = unsafe { buffer(&b.device, ZEROS, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false).unwrap() };
    unsafe {
        let mut p = std::ptr::null_mut();
        zeros.Map(0, None, Some(&mut p)).unwrap();
        std::ptr::write_bytes(p.cast::<u8>(), 0, ZEROS as usize);
        zeros.Unmap(0, None);
    }
    let (mut counted, mut same, mut caught, mut blank) = (0u32, 0u32, 0u32, 0u32);
    let mut bad: Vec<String> = Vec::new();
    for line in std::fs::read_to_string(&jobs_file).expect("jobs").lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 3 || f[1] != "cs" {
            continue;
        }
        let (label, c) = (f[0], f[2]);
        let bytes = match std::fs::read(c) {
            Ok(b) => b,
            Err(_) => continue,
        };
        let general = match translate_as_launched(c) {
            Ok(g) => g,
            Err(_) => continue,
        };
        if general.root_srvs.contains(&super::sites::SLOT_RTAS) {
            continue;
        }
        let facts: Vec<(u32, u32)> = general
            .user_data
            .iter()
            .filter(|u| u.root == crate::RootType::Constants)
            .map(|u| (u.index, pattern_seeded(0x4000_0000 + u.index, 0)))
            .collect();
        if facts.is_empty() {
            blank += 1;
            continue;
        }
        let mut planted_facts = facts.clone();
        planted_facts[0].1 ^= 0xFFFF_FFFF;
        let spec = match super::translate_spec(&bytes, &facts) {
            Ok(s) => s,
            Err(e) => {
                bad.push(format!("{label}: spec translate {e}"));
                continue;
            }
        };
        let planted = match super::translate_spec(&bytes, &planted_facts) {
            Ok(s) => s,
            Err(e) => {
                bad.push(format!("{label}: planted translate {e}"));
                continue;
            }
        };
        let mk = |cs: &HostShader| -> Result<Job, String> {
            let (root, pso) = host.compute_pipeline(cs)?;
            let views = root_views(&[cs]);
            Ok(Job {
                label: label.to_owned(),
                root,
                pso,
                compute: true,
                stages: vec![cs.user_data_dwords().max(1)],
                views,
                targets: Vec::new(),
                dsv: DXGI_FORMAT_UNKNOWN,
                call: Call::Dispatch(groups),
                words: Vec::new(), ticks: Vec::new(),
            })
        };
        let arms = [mk(&general), mk(&spec), mk(&planted)];
        let mut outs: [Vec<u32>; 3] = Default::default();
        let mut ok = true;
        for (k, arm) in arms.iter().enumerate() {
            let j = match arm {
                Ok(j) => j,
                Err(e) => {
                    bad.push(format!("{label}: arm {k} {e}"));
                    ok = false;
                    break;
                }
            };
            unsafe {
                b.begin();
                b.cl.CopyBufferRegion(&b.uav, 0, &zeros, 0, ZEROS);
                b.submit();
                b.begin();
                b.bind(j, &[], None, 0);
                if let Call::Dispatch(g) = j.call {
                    b.cl.Dispatch(g, 1, 1);
                }
                b.submit();
                outs[k] = read_uav(&b);
            }
        }
        if !ok {
            continue;
        }
        let written = outs[0].iter().filter(|&&v| v != 0).count();
        if written == 0 {
            blank += 1;
            continue;
        }
        counted += 1;
        let d_spec = outs[0].iter().zip(&outs[1]).filter(|(a, b)| a != b).count();
        let d_planted = outs[0].iter().zip(&outs[2]).filter(|(a, b)| a != b).count();
        eprintln!("{label}: general wrote {written} non-zero dwords; spec differs {d_spec}, planted differs {d_planted}");
        if d_spec == 0 {
            same += 1;
        } else {
            bad.push(format!("{label}: spec differs from general in {d_spec} dwords"));
        }
        if d_planted > 0 {
            caught += 1;
        } else {
            bad.push(format!("{label}: planted wrong invariant NOT caught"));
        }
    }
    println!("spec equivalence: {counted} counted, {same} same as general, planted caught in {caught}, {blank} blank (not counted)");
    assert!(counted > 0, "no job wrote an output value: the check proves nothing");
    assert!(bad.is_empty(), "{bad:#?}");
    assert!(caught == counted, "the planted wrong invariant was caught in {caught} of {counted}: the comparison cannot fail there");
}

/// `LARP_MESH_DECL_BOUNDS` (DC-ARCH-1): each `ms` job of `LARP_OCC_JOBS` drawn
/// with the declaration off, on (the proven bound) and planted (the minimum
/// 1/1, too low). The outputs (`Lower::tap`), the DRAWN pipeline statistics
/// (clipper in/out, pixels — not MSPrimitives, which is the declared count and
/// legitimately falls) and the targets compared: on must equal off; the planted
/// form must be caught in every lowered job that draws more than one primitive.
/// Programs with no proven bound below their declaration are counted as kept
/// (their three arms are the same translation).
#[test]
#[ignore = "a title's mesh programs named by LARP_OCC_JOBS: run by hand on the device"]
fn occ_mesh_decl_bounds_equivalence() {
    use super::xcost::{DECL_BOUNDS_OFF, DECL_BOUNDS_ON, DECL_BOUNDS_PLANTED, DeclBoundsOverride};
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let jobs_file = env("LARP_OCC_JOBS").expect("LARP_OCC_JOBS names the job list");
    let groups: u32 = env("LARP_OCC_GROUPS").map_or(256, |s| s.parse().expect("groups"));
    let size: u32 = env("LARP_OCC_SIZE").map_or(512, |s| s.parse().expect("size"));
    let host = Host::new().expect("device");
    launch_waves(&host);
    const TAP_SLOT: u32 = HEAP - 10;
    let tap_before = super::xcost::TAP.replace(Some(TAP_SLOT));
    let (mut counted, mut same, mut planted_caught, mut blank, mut skipped, mut kept, mut single) = (0, 0, 0, 0, 0, 0, 0);
    let (mut seeded, mut values_total) = (0u32, 0usize);
    let mut bad = Vec::new();
    // SAFETY: see `Bench`.
    unsafe {
        let mut b = Bench::new(&host, true);
        b.ud_pattern = true;
        let rtv_heap: ID3D12DescriptorHeap =
            b.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 8, ..Default::default() }).unwrap();
        let dsv_heap: ID3D12DescriptorHeap =
            b.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: 1, ..Default::default() }).unwrap();
        let rstep = b.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
        let stats_heap: ID3D12QueryHeap = {
            let mut q: Option<ID3D12QueryHeap> = None;
            b.device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1, Count: 1, NodeMask: 0 }, &mut q).unwrap();
            q.unwrap()
        };
        let stats_back = buffer(&b.device, 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false).unwrap();
        let seeds: u32 = env("LARP_OCC_SEEDS").map_or(1, |s| s.parse().expect("seeds"));
        let tap_bytes = u64::from(groups) * 128 * 256;
        let sentinel_up = buffer(&b.device, tap_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false).unwrap();
        {
            let mut p = std::ptr::null_mut();
            sentinel_up.Map(0, None, Some(&mut p)).unwrap();
            std::slice::from_raw_parts_mut(p.cast::<u32>(), (tap_bytes / 4) as usize).fill(SENTINEL);
            sentinel_up.Unmap(0, None);
        }
        for line in std::fs::read_to_string(&jobs_file).expect("jobs").lines().map(str::trim) {
            if line.is_empty() || line.starts_with('#') || line.split_whitespace().nth(1) != Some("ms") {
                continue;
            }
            let label = line.split_whitespace().next().unwrap_or_default().to_owned();
            let mut forms = Vec::new();
            let made: Result<Vec<Job>, String> = [DECL_BOUNDS_OFF, DECL_BOUNDS_ON, DECL_BOUNDS_PLANTED]
                .into_iter()
                .map(|form| {
                    let _o = DeclBoundsOverride::set(form);
                    super::xcost::LAST_DECL.set(None);
                    let m = line.split_whitespace().nth(2).unwrap_or_default();
                    let j = mesh_probe_job(&host, &label, m, groups);
                    forms.push(super::xcost::LAST_DECL.get());
                    j
                })
                .collect();
            let jobs = match made {
                Ok(j) => j,
                Err(e) => {
                    eprintln!("{label}: NOT RUN: {e}");
                    skipped += 1;
                    continue;
                }
            };
            // forms[1] is the ON arm's outcome: Ok = lowered, Err = kept.
            let lowered = match forms[1] {
                Some(Ok(())) => true,
                Some(Err(why)) => {
                    eprintln!("{label}: kept at the declaration ({why})");
                    kept += 1;
                    false
                }
                None => {
                    eprintln!("{label}: the declaration site did not run: NOT COMPARED");
                    skipped += 1;
                    continue;
                }
            };
            if !lowered {
                continue;
            }
            let mut pictures: Vec<Vec<Vec<u8>>> = Vec::new();
            let mut stats = Vec::new();
            let mut taps: Vec<Vec<u32>> = Vec::new();
            let mut seed_used = 0;
            for seed in 0..seeds {
                if b.seed != seed {
                    b.fill(seed);
                }
                pictures.clear();
                stats.clear();
                taps.clear();
                seed_used = seed;
                for j in &jobs {
                    let mut keep = Vec::new();
                    let mut rtvs = vec![D3D12_CPU_DESCRIPTOR_HANDLE::default(); j.targets.iter().map(|t| t.0 as usize + 1).max().unwrap_or(0)];
                    for &(row, format) in &j.targets {
                        let t = target(&b.device, size, format, false).unwrap();
                        let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_heap.GetCPUDescriptorHandleForHeapStart().ptr + row as usize * rstep };
                        b.device.CreateRenderTargetView(&t, None, h);
                        rtvs[row as usize] = h;
                        keep.push((t, false));
                    }
                    for row in 0..rtvs.len() {
                        if rtvs[row].ptr == 0 {
                            let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_heap.GetCPUDescriptorHandleForHeapStart().ptr + row * rstep };
                            let desc = D3D12_RENDER_TARGET_VIEW_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D, ..Default::default() };
                            b.device.CreateRenderTargetView(None, Some(&desc), h);
                            rtvs[row] = h;
                        }
                    }
                    let dsv = (j.dsv != DXGI_FORMAT_UNKNOWN).then(|| {
                        let t = target(&b.device, size, j.dsv, true).unwrap();
                        let h = dsv_heap.GetCPUDescriptorHandleForHeapStart();
                        b.device.CreateDepthStencilView(&t, None, h);
                        keep.push((t, true));
                        h
                    });
                    let tap = buffer(&b.device, tap_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, true).unwrap();
                    let step = b.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
                    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_TYPELESS,
                        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: (tap_bytes / 4) as u32, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                        },
                    };
                    b.device.CreateUnorderedAccessView(&tap, None, Some(&uav_desc), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: b.heap.GetCPUDescriptorHandleForHeapStart().ptr + TAP_SLOT as usize * step });
                    b.begin();
                    b.cl.CopyBufferRegion(&tap, 0, &sentinel_up, 0, tap_bytes);
                    b.cl.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: lent(&tap),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                                StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            }),
                        },
                        ..Default::default()
                    }]);
                    for (k, h) in rtvs.iter().enumerate() {
                        if j.targets.iter().any(|t| t.0 as usize == k) {
                            b.cl.ClearRenderTargetView(*h, &[0.0; 4], None);
                        }
                    }
                    if let Some(d) = &dsv {
                        b.cl.ClearDepthStencilView(*d, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 1.0, 0, None);
                    }
                    b.bind(j, &rtvs, dsv.as_ref(), size);
                    let Call::Mesh(g) = j.call else { unreachable!() };
                    b.cl.BeginQuery(&stats_heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0);
                    b.cl.DispatchMesh(g, 1, 1);
                    b.cl.EndQuery(&stats_heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0);
                    b.cl.ResolveQueryData(&stats_heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0, 1, &stats_back, 0);
                    b.submit();
                    let mut p = std::ptr::null_mut();
                    stats_back.Map(0, None, Some(&mut p)).unwrap();
                    let st = *p.cast::<D3D12_QUERY_DATA_PIPELINE_STATISTICS1>();
                    stats_back.Unmap(0, None);
                    stats.push((st.MSInvocations, st.MSPrimitives, st.CInvocations, st.CPrimitives, st.PSInvocations));
                    let back = buffer(&b.device, tap_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false).unwrap();
                    b.begin();
                    b.cl.CopyBufferRegion(&back, 0, &tap, 0, tap_bytes);
                    b.submit();
                    let mut p = std::ptr::null_mut();
                    back.Map(0, None, Some(&mut p)).unwrap();
                    taps.push(std::slice::from_raw_parts(p.cast::<u32>(), (tap_bytes / 4) as usize).to_vec());
                    back.Unmap(0, None);
                    let mut pic = Vec::new();
                    for (t, depth) in &keep {
                        let state = if *depth { D3D12_RESOURCE_STATE_DEPTH_WRITE } else { D3D12_RESOURCE_STATE_RENDER_TARGET };
                        pic.push(read_target(&b, t, state));
                    }
                    pictures.push(pic);
                }
                if taps[0].iter().any(|&x| x != SENTINEL && x != 0) {
                    break;
                }
            }
            let differs = |a: &Vec<Vec<u8>>, z: &Vec<Vec<u8>>| -> usize {
                a.iter().zip(z).map(|(x, y)| x.iter().zip(y).filter(|(p, q)| p != q).count()).sum()
            };
            eprintln!("{label}: (mesh lanes, mesh primitives, clipper in, clipper out, pixels) off {:?} on {:?} planted {:?}", stats[0], stats[1], stats[2]);
            // Lowering the declaration reserves fewer slots. The clipper processes
            // the reserved (mostly culled, zero-area) primitives, so clipper in/out
            // fall BY DESIGN exactly as MSPrimitives does; only the pixel count is a
            // picture invariant. The tap is 64 dwords a lane: 0..59 the vertex
            // exports, 60..63 the primitive export (lane id, i0, i1, i2). A REAL
            // primitive is one OFF exported with non-zero indices; a CULLED one has
            // indices (0,0,0) (zero area, no pixel). The EQUIVALENCE is: the rendered
            // picture, every vertex export, and every REAL primitive OFF exported
            // are identical in ON -- ON may remove only CULLED slots (the reserved
            // slots the program never fills), never drop or change a real primitive
            // or a vertex. An unsound bound that clips a real primitive fails this.
            let pixels = |t: &(u64, u64, u64, u64, u64)| t.4;
            let lane_dw = 64usize;
            let lanes = taps[0].len() / lane_dw;
            let vertex_tap_diff = |k: usize| taps[0].iter().zip(&taps[k]).enumerate()
                .filter(|(i, (a, z))| i % lane_dw < 60 && a != z).count();
            // A lane's OFF primitive is REAL when it exported (not SENTINEL) with
            // non-zero indices. real_drop(k): OFF real but ON's 4 dwords differ
            // (dropped to SENTINEL, culled to 0, or changed) -- an equivalence break.
            let off_real = |lane: usize| {
                let b = lane * lane_dw;
                taps[0][b + 60] != SENTINEL
                    && !(taps[0][b + 61] == 0 && taps[0][b + 62] == 0 && taps[0][b + 63] == 0)
            };
            let real_drop = |k: usize| (0..lanes).filter(|&lane| {
                if !off_real(lane) { return false; }
                let b = lane * lane_dw;
                taps[0][b + 60..b + 64] != taps[k][b + 60..b + 64]
            }).count();
            let off_real_count = (0..lanes).filter(|&lane| off_real(lane)).count();
            let full_tap_diff = |k: usize| taps[0].iter().zip(&taps[k]).filter(|(a, z)| a != z).count();
            let written = taps[0].iter().filter(|&&x| x != SENTINEL).count();
            let values = taps[0].iter().filter(|&&x| x != SENTINEL && x != 0).count();
            if values == 0 {
                eprintln!("{label}: off wrote {written} output dwords, none other than zero, on {seeds} seed(s): NOT COUNTED");
                blank += 1;
                continue;
            }
            counted += 1;
            values_total += values;
            if seed_used > 0 {
                seeded += 1;
            }
            let pic_on = differs(&pictures[0], &pictures[1]);
            let pic_planted = differs(&pictures[0], &pictures[2]);
            let (v_on, rd_on, ft_on) = (vertex_tap_diff(1), real_drop(1), full_tap_diff(1));
            let (rd_planted, ft_planted) = (real_drop(2), full_tap_diff(2));
            eprintln!("{label}: seed {seed_used}, output dwords written {written} ({values} not zero), OFF real primitives {off_real_count}; picture diff on {pic_on} planted {pic_planted}; vertex-tap diff on {v_on}; REAL-primitive drop on {rd_on} planted {rd_planted}; full-tap diff on {ft_on} planted {ft_planted}");
            if pic_on == 0 && v_on == 0 && rd_on == 0 && pixels(&stats[0]) == pixels(&stats[1]) {
                same += 1;
            } else {
                bad.push(format!("{label}: on breaks equivalence: picture {pic_on}, vertex-tap {v_on}, real-primitive drop {rd_on}, pixels {:?} vs {:?}", pixels(&stats[0]), pixels(&stats[1])));
            }
            // The planted minimum (1/1) must clip a REAL primitive (or change the
            // picture). A job whose OFF draw has no real primitive cannot show the
            // plant -- counted apart as unplantable, never a silent pass.
            if off_real_count == 0 {
                single += 1;
                eprintln!("{label}: off exported no real primitive (all culled): the plant cannot clip it");
            } else if rd_planted > 0 || pic_planted > 0 {
                planted_caught += 1;
            } else {
                bad.push(format!("{label}: the planted too-low declaration was NOT caught (real-primitive drop {rd_planted}, picture {pic_planted}, full-tap {ft_planted})"));
            }
        }
    }
    super::xcost::TAP.set(tap_before);
    println!("mesh decl-bounds equivalence: {counted} counted ({seeded} on a seed past 0; {values_total} output dwords other than zero compared), {same} same as off, planted caught in {planted_caught}, {single} unplantable (no real primitive), {blank} blank (not counted), {kept} kept at the declaration, {skipped} not run");
    assert!(counted > 0, "no lowered job wrote an output value: the check proves nothing");
    assert!(bad.is_empty(), "{bad:#?}");
    assert!(planted_caught + single == counted, "the planted wrong form was caught in {planted_caught} of {} plantable: the comparison cannot fail there", counted - single);
    // Non-vacuity: the plant must actually clip a real primitive somewhere, or the
    // differential never exercised a violation (a green run would prove nothing).
    assert!(planted_caught > 0, "the planted too-low declaration clipped no real primitive in any job: the differential is NOT EXERCISED (vacuous), not a pass");
}

#[test]
#[ignore = "a title's mesh programs named by LARP_OCC_JOBS: the split differential, by hand on the device"]
fn occ_mesh_split_groups_equivalence() {
    use super::xcost::{SplitOverride, SplitPlant};
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let jobs_file = env("LARP_OCC_JOBS").expect("LARP_OCC_JOBS names the job list");
    let groups: u32 = env("LARP_OCC_GROUPS").map_or(256, |s| s.parse().expect("groups"));
    let size: u32 = env("LARP_OCC_SIZE").map_or(512, |s| s.parse().expect("size"));
    let host = Host::new().expect("device");
    launch_waves(&host);
    const TAP_SLOT: u32 = HEAP - 10;
    let tap_before = super::xcost::TAP.replace(Some(TAP_SLOT));
    let (mut counted, mut same, mut planted_caught, mut blank, mut skipped, mut single) = (0, 0, 0, 0, 0, 0);
    let mut bad = Vec::new();
    // SAFETY: see `Bench`.
    unsafe {
        let mut b = Bench::new(&host, true);
        b.ud_pattern = true;
        let rtv_heap: ID3D12DescriptorHeap =
            b.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 8, ..Default::default() }).unwrap();
        let dsv_heap: ID3D12DescriptorHeap =
            b.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: 1, ..Default::default() }).unwrap();
        let rstep = b.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
        let stats_heap: ID3D12QueryHeap = {
            let mut q: Option<ID3D12QueryHeap> = None;
            b.device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1, Count: 1, NodeMask: 0 }, &mut q).unwrap();
            q.unwrap()
        };
        let stats_back = buffer(&b.device, 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false).unwrap();
        let seeds: u32 = env("LARP_OCC_SEEDS").map_or(1, |s| s.parse().expect("seeds"));
        // the split dispatches twice the groups; the sentinel covers the larger tap.
        let tap_bytes = u64::from(groups) * 2 * 128 * 256;
        let sentinel_up = buffer(&b.device, tap_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false).unwrap();
        {
            let mut p = std::ptr::null_mut();
            sentinel_up.Map(0, None, Some(&mut p)).unwrap();
            std::slice::from_raw_parts_mut(p.cast::<u32>(), (tap_bytes / 4) as usize).fill(SENTINEL);
            sentinel_up.Unmap(0, None);
        }
        for line in std::fs::read_to_string(&jobs_file).expect("jobs").lines().map(str::trim) {
            if line.is_empty() || line.starts_with('#') || line.split_whitespace().nth(1) != Some("ms") {
                continue;
            }
            let label = line.split_whitespace().next().unwrap_or_default().to_owned();
            let m = line.split_whitespace().nth(2).unwrap_or_default();
            // off: one group a meshlet; on/planted: two (the split dispatches 2x).
            let made: Result<Vec<Job>, String> = [(false, false, groups), (true, false, groups * 2), (true, true, groups * 2)]
                .into_iter()
                .map(|(split, plant, g)| {
                    let _o = SplitOverride::set(split);
                    let _p = SplitPlant::set(plant);
                    mesh_probe_job(&host, &label, m, g)
                })
                .collect();
            let jobs = match made {
                Ok(j) => j,
                Err(e) => {
                    eprintln!("{label}: NOT RUN: {e}");
                    skipped += 1;
                    continue;
                }
            };
            let mut pictures: Vec<Vec<Vec<u8>>> = Vec::new();
            let mut taps: Vec<Vec<u32>> = Vec::new();
            let mut seed_used = 0;
            for seed in 0..seeds {
                if b.seed != seed {
                    b.fill(seed);
                }
                pictures.clear();
                taps.clear();
                seed_used = seed;
                for j in &jobs {
                    let Call::Mesh(g) = j.call else { unreachable!() };
                    let jtap_bytes = u64::from(g) * 128 * 256;
                    let mut rtvs = vec![D3D12_CPU_DESCRIPTOR_HANDLE::default(); j.targets.iter().map(|t| t.0 as usize + 1).max().unwrap_or(0)];
                    let mut keep = Vec::new();
                    for &(row, format) in &j.targets {
                        let t = target(&b.device, size, format, false).unwrap();
                        let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_heap.GetCPUDescriptorHandleForHeapStart().ptr + row as usize * rstep };
                        b.device.CreateRenderTargetView(&t, None, h);
                        rtvs[row as usize] = h;
                        keep.push((t, false));
                    }
                    for row in 0..rtvs.len() {
                        if rtvs[row].ptr == 0 {
                            let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_heap.GetCPUDescriptorHandleForHeapStart().ptr + row * rstep };
                            let desc = D3D12_RENDER_TARGET_VIEW_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D, ..Default::default() };
                            b.device.CreateRenderTargetView(None, Some(&desc), h);
                            rtvs[row] = h;
                        }
                    }
                    let dsv = (j.dsv != DXGI_FORMAT_UNKNOWN).then(|| {
                        let t = target(&b.device, size, j.dsv, true).unwrap();
                        let h = dsv_heap.GetCPUDescriptorHandleForHeapStart();
                        b.device.CreateDepthStencilView(&t, None, h);
                        keep.push((t, true));
                        h
                    });
                    let tap = buffer(&b.device, jtap_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, true).unwrap();
                    let step = b.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
                    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_TYPELESS,
                        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: (jtap_bytes / 4) as u32, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                        },
                    };
                    b.device.CreateUnorderedAccessView(&tap, None, Some(&uav_desc), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: b.heap.GetCPUDescriptorHandleForHeapStart().ptr + TAP_SLOT as usize * step });
                    b.begin();
                    b.cl.CopyBufferRegion(&tap, 0, &sentinel_up, 0, jtap_bytes);
                    b.cl.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: lent(&tap),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                                StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            }),
                        },
                        ..Default::default()
                    }]);
                    for (k, h) in rtvs.iter().enumerate() {
                        if j.targets.iter().any(|t| t.0 as usize == k) {
                            b.cl.ClearRenderTargetView(*h, &[0.0; 4], None);
                        }
                    }
                    if let Some(d) = &dsv {
                        b.cl.ClearDepthStencilView(*d, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 1.0, 0, None);
                    }
                    b.bind(j, &rtvs, dsv.as_ref(), size);
                    b.cl.BeginQuery(&stats_heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0);
                    b.cl.DispatchMesh(g, 1, 1);
                    b.cl.EndQuery(&stats_heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0);
                    b.cl.ResolveQueryData(&stats_heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0, 1, &stats_back, 0);
                    b.submit();
                    let back = buffer(&b.device, jtap_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false).unwrap();
                    b.begin();
                    b.cl.CopyBufferRegion(&back, 0, &tap, 0, jtap_bytes);
                    b.submit();
                    let mut p = std::ptr::null_mut();
                    back.Map(0, None, Some(&mut p)).unwrap();
                    taps.push(std::slice::from_raw_parts(p.cast::<u32>(), (jtap_bytes / 4) as usize).to_vec());
                    back.Unmap(0, None);
                    let mut pic = Vec::new();
                    for (t, depth) in &keep {
                        let state = if *depth { D3D12_RESOURCE_STATE_DEPTH_WRITE } else { D3D12_RESOURCE_STATE_RENDER_TARGET };
                        pic.push(read_target(&b, t, state));
                    }
                    pictures.push(pic);
                }
                if taps[0].iter().any(|&x| x != SENTINEL && x != 0) {
                    break;
                }
            }
            // Map the split's two groups back to one meshlet: OFF group m lane p is
            // console primitive p of meshlet m; ON group 2m+(p/64) lane p%64 is the
            // same console primitive (host slot p%64). The vertices: OFF group m lane
            // n == ON group 2m lane n (both halves write every vertex). The EQUIVALENCE
            // is the picture + every vertex export + every REAL primitive's indices.
            let lane_dw = 64usize;
            let g = groups as usize;
            let differs = |a: &Vec<Vec<u8>>, z: &Vec<Vec<u8>>| -> usize {
                a.iter().zip(z).map(|(x, y)| x.iter().zip(y).filter(|(p, q)| p != q).count()).sum()
            };
            let mut vdiff = 0usize;
            for mm in 0..g {
                for n in 0..128 {
                    let ob = (mm * 128 + n) * lane_dw;
                    let nb = (2 * mm * 128 + n) * lane_dw;
                    for dw in 0..60 {
                        if taps[0][ob + dw] != taps[1][nb + dw] {
                            vdiff += 1;
                        }
                    }
                }
            }
            let real_drop = |k: usize| -> (usize, usize) {
                let mut drop = 0;
                let mut real = 0;
                for mm in 0..g {
                    for p in 0..128usize {
                        let ob = (mm * 128 + p) * lane_dw;
                        let o_real = taps[0][ob + 60] != SENTINEL
                            && !(taps[0][ob + 61] == 0 && taps[0][ob + 62] == 0 && taps[0][ob + 63] == 0);
                        if !o_real {
                            continue;
                        }
                        real += 1;
                        // The tap is indexed by the LANE (flat=p), not the host slot:
                        // half h exports console primitive p at lane p, host slot p-64h.
                        let nb = ((2 * mm + p / 64) * 128 + p) * lane_dw;
                        if taps[k][nb + 60] == SENTINEL || taps[0][ob + 61..ob + 64] != taps[k][nb + 61..nb + 64] {
                            drop += 1;
                        }
                    }
                }
                (drop, real)
            };
            let (rd_on, off_real) = real_drop(1);
            let (rd_planted, _) = real_drop(2);
            let pic_on = differs(&pictures[0], &pictures[1]);
            let pic_planted = differs(&pictures[0], &pictures[2]);
            let values = taps[0].iter().filter(|&&x| x != SENTINEL && x != 0).count();
            if values == 0 {
                eprintln!("{label}: off wrote no value on {seeds} seed(s): NOT COUNTED");
                blank += 1;
                continue;
            }
            counted += 1;
            eprintln!("{label}: seed {seed_used}, OFF real primitives {off_real}; vertex-tap diff {vdiff}; real-primitive drop on {rd_on} planted {rd_planted}; picture diff on {pic_on} planted {pic_planted}");
            if vdiff == 0 && rd_on == 0 && pic_on == 0 {
                same += 1;
            } else {
                bad.push(format!("{label}: split breaks equivalence: vertex-tap {vdiff}, real-primitive drop {rd_on}, picture {pic_on}"));
            }
            if off_real == 0 {
                single += 1;
                eprintln!("{label}: off exported no real primitive: the plant cannot clip it");
            } else if rd_planted > 0 || pic_planted > 0 {
                planted_caught += 1;
            } else {
                bad.push(format!("{label}: the planted too-low split declaration was NOT caught (real-primitive drop {rd_planted}, picture {pic_planted})"));
            }
        }
    }
    super::xcost::TAP.set(tap_before);
    println!("mesh split-groups equivalence: {counted} counted, {same} same as off, planted caught in {planted_caught}, {single} unplantable, {blank} blank, {skipped} not run");
    assert!(counted > 0, "no job wrote an output value: the check proves nothing");
    assert!(bad.is_empty(), "{bad:#?}");
    assert!(planted_caught + single == counted, "the plant was caught in {planted_caught} of {} plantable", counted - single);
    assert!(planted_caught > 0, "the planted too-low split clipped no real primitive: NOT EXERCISED (vacuous), not a pass");
}
/// `LARP_MESH_REPACK` (MESH-ALLOC-2): the device proof of the repack's SHADER wiring — the
/// 64/64 declaration the repack drives. Extends [`occ_mesh_split_groups_equivalence`]'s
/// harness: each `ms` job is translated OFF (128/128) and ON (64/64, `RepackOverride`), run
/// on the same pattern buffer, and the tap compared. The 64/64 declaration reserves fewer
/// slots; the program's own guards still write what the data says, so ON's vertex exports
/// equal OFF's at every lane (the declaration only reserves slots the program never writes
/// past its counts), and ON never exports a primitive index >=64 (the written bound culls
/// it). The validator must accept ON. A soundness bug (an index >=64 exported, or a vertex
/// export changed) fails the test.
///
/// This proves the declaration lever on the device on the hot programs. The full repack
/// EQUIVALENCE (repacked data drawing identically at 64/64) needs the per-program meshlet
/// layout to repack the title's records — the census run's job (U_Lim, named in the note);
/// the transform itself is proven by `mesh_repack::tests` and `larp_gpu::mesh_repack::tests`
/// on controlled meshlet data (geometry preserved, planted one-index-off remap caught).
#[test]
#[ignore = "a title's programs named by LARP_OCC_JOBS: run by hand on the device"]
fn occ_mesh_repack_declaration() {
    use super::xcost::{RepackOverride, REPACK_ON, REPACK_OFF};
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let jobs_file = env("LARP_OCC_JOBS").expect("LARP_OCC_JOBS names the job list");
    let groups: u32 = env("LARP_OCC_GROUPS").map_or(256, |s| s.parse().expect("groups"));
    let size: u32 = env("LARP_OCC_SIZE").map_or(512, |s| s.parse().expect("size"));
    let host = Host::new().expect("device");
    launch_waves(&host);
    const TAP_SLOT: u32 = HEAP - 10;
    let tap_before = super::xcost::TAP.replace(Some(TAP_SLOT));
    let (mut counted, mut sound, mut blank, mut skipped) = (0, 0, 0, 0);
    let mut bad = Vec::new();
    // SAFETY: see `Bench`.
    unsafe {
        let mut b = Bench::new(&host, true);
        b.ud_pattern = true;
        let rtv_heap: ID3D12DescriptorHeap =
            b.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 8, ..Default::default() }).unwrap();
        let dsv_heap: ID3D12DescriptorHeap =
            b.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: 1, ..Default::default() }).unwrap();
        let rstep = b.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
        let tap_bytes = u64::from(groups) * 128 * 256;
        let sentinel_up = buffer(&b.device, tap_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false).unwrap();
        {
            let mut p = std::ptr::null_mut();
            sentinel_up.Map(0, None, Some(&mut p)).unwrap();
            std::slice::from_raw_parts_mut(p.cast::<u32>(), (tap_bytes / 4) as usize).fill(SENTINEL);
            sentinel_up.Unmap(0, None);
        }
        let seeds: u32 = env("LARP_OCC_SEEDS").map_or(1, |s| s.parse().expect("seeds"));
        for line in std::fs::read_to_string(&jobs_file).expect("jobs").lines().map(str::trim) {
            if line.is_empty() || line.starts_with('#') || line.split_whitespace().nth(1) != Some("ms") {
                continue;
            }
            let label = line.split_whitespace().next().unwrap_or_default().to_owned();
            let m = line.split_whitespace().nth(2).unwrap_or_default();
            let made: Result<Vec<Job>, String> = [REPACK_OFF, REPACK_ON]
                .into_iter()
                .map(|form| {
                    let _o = RepackOverride::set(form);
                    mesh_probe_job(&host, &label, m, groups)
                })
                .collect();
            let jobs = match made {
                Ok(j) => j,
                Err(e) => { eprintln!("{label}: NOT RUN: {e}"); skipped += 1; continue; }
            };
            // The ON translation must be valid (the validator accepts the 64/64 declaration).
            // Validate WITHOUT the test-only tap UAV (its store write mask is a harness
            // artifact, not the shipping translation; the split test never validated it).
            let on_ms = {
                let _o = RepackOverride::set(REPACK_ON);
                let tap_save = super::xcost::TAP.replace(None);
                let r = translate_as_launched(m);
                super::xcost::TAP.set(tap_save);
                r
            };
            if let Ok(ms) = &on_ms {
                match super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
                    Ok(mut v) => {
                        let mut copy = ms.dxil.clone();
                        if let Err(e) = v.validate(&mut copy) {
                            bad.push(format!("{label}: the 64/64 repack declaration is invalid: {e}"));
                            continue;
                        }
                    }
                    Err(_) => { eprintln!("{label}: no DXIL validator: the 64/64 declaration is not validator-checked"); }
                }
            }
            let mut taps: Vec<Vec<u32>> = Vec::new();
            let mut seed_used = 0;
            for seed in 0..seeds {
                if b.seed != seed { b.fill(seed); }
                taps.clear();
                seed_used = seed;
                for j in &jobs {
                    let mut rtvs = vec![D3D12_CPU_DESCRIPTOR_HANDLE::default(); j.targets.iter().map(|t| t.0 as usize + 1).max().unwrap_or(0)];
                    let mut keep = Vec::new();
                    for &(row, format) in &j.targets {
                        let t = target(&b.device, size, format, false).unwrap();
                        let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_heap.GetCPUDescriptorHandleForHeapStart().ptr + row as usize * rstep };
                        b.device.CreateRenderTargetView(&t, None, h);
                        rtvs[row as usize] = h;
                        keep.push((t, false));
                    }
                    for row in 0..rtvs.len() {
                        if rtvs[row].ptr == 0 {
                            let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_heap.GetCPUDescriptorHandleForHeapStart().ptr + row * rstep };
                            let desc = D3D12_RENDER_TARGET_VIEW_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D, ..Default::default() };
                            b.device.CreateRenderTargetView(None, Some(&desc), h);
                            rtvs[row as usize] = h;
                        }
                    }
                    let dsv = (j.dsv != DXGI_FORMAT_UNKNOWN).then(|| {
                        let t = target(&b.device, size, j.dsv, true).unwrap();
                        let h = dsv_heap.GetCPUDescriptorHandleForHeapStart();
                        b.device.CreateDepthStencilView(&t, None, h);
                        keep.push((t, true));
                        h
                    });
                    let tap = buffer(&b.device, tap_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, true).unwrap();
                    let step = b.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
                    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_TYPELESS,
                        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: (tap_bytes / 4) as u32, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                        },
                    };
                    b.device.CreateUnorderedAccessView(&tap, None, Some(&uav_desc), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: b.heap.GetCPUDescriptorHandleForHeapStart().ptr + TAP_SLOT as usize * step });
                    b.begin();
                    b.cl.CopyBufferRegion(&tap, 0, &sentinel_up, 0, tap_bytes);
                    b.cl.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: lent(&tap),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                                StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            }),
                        },
                        ..Default::default()
                    }]);
                    for (k, h) in rtvs.iter().enumerate() {
                        if j.targets.iter().any(|t| t.0 as usize == k) {
                            b.cl.ClearRenderTargetView(*h, &[0.0; 4], None);
                        }
                    }
                    if let Some(d) = &dsv {
                        b.cl.ClearDepthStencilView(*d, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 1.0, 0, None);
                    }
                    b.bind(j, &rtvs, dsv.as_ref(), size);
                    b.cl.DispatchMesh(groups, 1, 1);
                    b.submit();
                    let back = buffer(&b.device, tap_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false).unwrap();
                    b.begin();
                    b.cl.CopyBufferRegion(&back, 0, &tap, 0, tap_bytes);
                    b.submit();
                    let mut p = std::ptr::null_mut();
                    back.Map(0, None, Some(&mut p)).unwrap();
                    taps.push(std::slice::from_raw_parts(p.cast::<u32>(), (tap_bytes / 4) as usize).to_vec());
                    back.Unmap(0, None);
                    for (t, depth) in &keep {
                        let state = if *depth { D3D12_RESOURCE_STATE_DEPTH_WRITE } else { D3D12_RESOURCE_STATE_RENDER_TARGET };
                        let _ = read_target(&b, t, state);
                    }
                }
                if taps[0].iter().any(|&x| x != SENTINEL && x != 0) { break; }
            }
            let values = taps[0].iter().filter(|&&x| x != SENTINEL && x != 0).count();
            if values == 0 {
                eprintln!("{label}: off wrote no value on {seeds} seed(s): NOT COUNTED");
                blank += 1;
                continue;
            }
            counted += 1;
            // ON (64/64) reserves fewer slots: within the reserved range (lanes <64) the
            // program writes the same data, so the vertex exports must equal OFF's; past it
            // ON legitimately clips (the random pattern's counts can exceed 64 — the repack's
            // DATA transform is what keeps real counts <=64, proven by the unit tests). ON
            // must never export a primitive index >=64 (the declaration's written bound culls
            // it) at any lane.
            let lane_dw = 64usize;
            let g = groups as usize;
            let mut vdiff = 0usize;
            let mut past64 = 0usize;
            for mm in 0..g {
                for n in 0..64 {
                    let ob = (mm * 128 + n) * lane_dw;
                    for dw in 0..60 {
                        let on = taps[1][ob + dw];
                        let off = taps[0][ob + dw];
                        if on != SENTINEL && on != off { vdiff += 1; }
                    }
                }
                for n in 0..128 {
                    let ob = (mm * 128 + n) * lane_dw;
                    for k in 61..64 {
                        let on = taps[1][ob + k];
                        if on != SENTINEL && on >= 64 { past64 += 1; }
                    }
                }
            }
            eprintln!("{label}: seed {seed_used}, vertex-export diff {vdiff}, ON indices >=64 {past64}");
            if vdiff == 0 && past64 == 0 {
                sound += 1;
            } else {
                bad.push(format!("{label}: the 64/64 declaration breaks soundness: vertex diff {vdiff}, indices>=64 {past64}"));
            }
        }
    }
    super::xcost::TAP.set(tap_before);
    for b in &bad { eprintln!("BAD: {b}"); }
    println!("mesh repack declaration: {counted} counted, {sound} sound at 64/64, {blank} blank, {skipped} not run");
    assert!(counted > 0, "no job wrote an output value: the check proves nothing");
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
#[ignore = "a title's programs named by LARP_OCC_JOBS: run by hand on the device (under a profiler)"]
fn occ_programs() {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let jobs_file = env("LARP_OCC_JOBS").expect("LARP_OCC_JOBS names the job list");
    let secs: f64 = env("LARP_OCC_SECS").map_or(6.0, |s| s.parse().expect("secs"));
    let groups: u32 = env("LARP_OCC_GROUPS").map_or(2048, |s| s.parse().expect("groups"));
    let size: u32 = env("LARP_OCC_SIZE").map_or(1024, |s| s.parse().expect("size"));
    let reps: u32 = env("LARP_OCC_REPS").map_or(1, |s| s.parse().expect("reps"));
    let host = Host::new().expect("device");
    let device = host.device.clone();
    launch_waves(&host);
    // Use the same host facts as the register-budget differential. launch_waves
    // alone does not enable the NVIDIA CBV and f16 paths.
    if env("LARP_EQUIV_LAUNCH_NV").as_deref() == Some("1") {
        super::set_host_nvidia(true);
        super::set_host_native_fp16(true);
        eprintln!("occ_programs: NVIDIA translation, native fp16 enabled");
    }
    // `LARP_OCC_DUMP`: write each listed container's translation there as
    // `<hash>.<Cs|Ms|Ps|Vs>.dxil` (the DXIL a launch makes, which the driver figures are
    // read from); with `LARP_OCC_SECS=0` nothing runs.
    if let Some(dir) = env("LARP_OCC_DUMP") {
        std::fs::create_dir_all(&dir).expect("dump dir");
        let text = std::fs::read_to_string(&jobs_file).expect("jobs");
        for path in text.lines().filter(|l| !l.trim_start().starts_with('#')).flat_map(|l| l.split_whitespace().skip(2)) {
            if path == "-" {
                continue;
            }
            let name = std::path::Path::new(path).file_name().and_then(|n| n.to_str()).unwrap_or_default();
            let mut parts = name.split('.');
            let (hash, stage) = (parts.next().unwrap_or_default(), parts.next().unwrap_or_default());
            let letter = match stage {
                // (a container named by its hash alone)
                "cdxil" => "any",
                "compute" => "Cs",
                "mesh" => "Ms",
                "pixel" => "Ps",
                "vertex" => "Vs",
                other => panic!("stage {other:?} of {path}"),
            };
            let before = (super::xcost::remat_counts(), super::xcost::latency_counts(), super::xcost::latency_refusals());
            let sink_before = super::xcost::sink_counts();
            match translate_as_launched(path) {
                Ok(t) => std::fs::write(format!("{dir}/{hash}.{letter}.dxil"), &t.dxil).expect("write"),
                Err(e) => eprintln!("{path}: NOT TRANSLATED: {e}"),
            }
            // GPU-RECOMPILE-2: what the routes did to this program (the per-program admission line)
            let (rm, lat, refused) = (super::xcost::remat_counts(), super::xcost::latency_counts(), super::xcost::latency_refusals());
            let new_refusals: Vec<(&str, u64)> = refused
                .iter()
                .map(|&(k, v)| (k, v - before.2.iter().find(|x| x.0 == k).map_or(0, |x| x.1)))
                .filter(|x| x.1 > 0)
                .collect();
            eprintln!(
                "{hash}.{letter}: remat {} seen / {} copies; load spec {} seen / {} moved; loop {} seen / {} next-step reads; refused {new_refusals:?}",
                rm.0 - before.0.0, rm.1 - before.0.1, lat.0 - before.1.0, lat.1 - before.1.1, lat.2 - before.1.2, lat.3 - before.1.3
            );
            let sk = super::xcost::sink_counts();
            eprintln!(
                "{hash}.{letter}: sink {} candidates / {} to another block / {} down in their block",
                sk.0 - sink_before.0, sk.1 - sink_before.1, sk.2 - sink_before.2
            );
        }
        if secs == 0.0 {
            return;
        }
    }
    // `LARP_OCC_AB=mesh`: each mesh job twice in every round, translated with
    // `LARP_MESH_LOOP` off (`<label>`) and on (`<label>~loop`), side by side, so both
    // arms meet the same clocks and neighbours; and a barrier before each call's first
    // timestamp, so a call's time is its own.
    //
    // `LARP_OCC_AB=f16=1|f16=2|prove|loads=wide|loads=dom|loads=all`: the same for one of
    // LARP-SHADER-1's switches, over EVERY job: `<label>` translated with all three off,
    // `<label>~sw` with the one switch on when that changes some stage's DXIL, and
    // `<label>~same` when it changes none (the control: its driver figures must equal the
    // off form's, or the per-marker method is reading neighbours).
    let ab_mode = env("LARP_OCC_AB");
    let ab = ab_mode.is_some();
    // `LARP_OCC_AB=sw:<set>` (GPU-RECOMPILE-2): any translator switch set as
    // `LARP_EQUIV_SWITCHES` names it (`equiv_tests::switch_set`), e.g. `sw:remat`.
    let sw_set: Option<(u8, bool, u32, u32)> = ab_mode.as_deref().and_then(|m| m.strip_prefix("sw:")).map(super::equiv_tests::switch_set);
    let sw: Option<(u8, bool, u32)> = match ab_mode.as_deref() {
        None | Some("mesh") => None,
        Some(m) if m.starts_with("sw:") => sw_set.map(|s| (s.0, s.1, s.2)),
        Some("f16=1") => Some((super::xcost::F16_NATIVE, false, 0)),
        Some("f16=2") => Some((super::xcost::F16_ADD, false, 0)),
        Some("prove") => Some((super::xcost::F16_BITS, true, 0)),
        Some("loads=wide") => Some((super::xcost::F16_BITS, false, super::xcost::LOADS_WIDE)),
        Some("loads=dom") => Some((super::xcost::F16_BITS, false, super::xcost::LOADS_DOM)),
        Some("loads=all") => Some((super::xcost::F16_BITS, false, super::xcost::LOADS_ALL)),
        Some(other) => panic!("LARP_OCC_AB={other}: not a known form"),
    };
    let off = (super::xcost::F16_BITS, false, 0);
    // `sw:probe-decl64` (GPU-RECOMPILE-2 route 1): the on form's mesh stage at the 64/64 declaration
    // `LARP_MESH_REPACK` drives (registers and warps a SM at 64/64 vs the program's own 128/128).
    let decl64_of = |spec: u32| {
        (
            super::xcost::RepackOverride::set(if spec & super::xcost::SPEC_PROBE_DECL64 != 0 { super::xcost::REPACK_ON } else { super::xcost::REPACK_OFF }),
            super::xcost::MeshOverride::set(if spec & super::xcost::SPEC_PROBE_MESHLOOP != 0 { super::xcost::MESH_LOOP } else { super::xcost::MESH_OFF }),
        )
    };
    let levers = env("LARP_OCC_LEVERS");
    let (mut reached, mut same) = (0u32, 0u32);
    let mut jobs = Vec::new();
    for line in std::fs::read_to_string(&jobs_file).expect("jobs").lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(on) = sw {
            // Does the switch reach any stage of this job? Compare each stage's DXIL.
            let changes = line.split_whitespace().skip(2).filter(|p| *p != "-").any(|p| {
                let a = { let _o = super::xcost::Override::set(off.0, off.1, off.2); let _s = super::xcost::SpecOverride::set(0); translate_as_launched(p).map(|t| t.dxil) };
                let b = { let _o = super::xcost::Override::set(on.0, on.1, on.2); let _s = super::xcost::SpecOverride::set(sw_set.map_or(0, |s| s.3)); let _r = decl64_of(sw_set.map_or(0, |s| s.3)); translate_as_launched(p).map(|t| t.dxil) };
                matches!((a, b), (Ok(a), Ok(b)) if a != b)
            });
            if changes { reached += 1 } else { same += 1 }
            for (form, spec, suffix) in [(off, 0, ""), (on, sw_set.map_or(0, |s| s.3), if changes { "~sw" } else { "~same" })] {
                let _o = super::xcost::Override::set(form.0, form.1, form.2);
                let _s = super::xcost::SpecOverride::set(spec);
                let _r = decl64_of(spec);
                match job(&host, line, groups) {
                    Ok(mut j) => {
                        j.label.push_str(suffix);
                        jobs.push(j);
                    }
                    Err(e) => eprintln!("job {line:?}{suffix}: NOT RUN: {e}"),
                }
            }
            continue;
        }
        // `LARP_OCC_LEVERS=<name>:<levers>/..` (OCC-STEPS): each job as launched with the
        // budget off (`<label>`), then once per lever set (`<label>~<name>`, `reg_budget::parse_levers`;
        // `LARP_REG_BUDGET` must name the program), all in one process, a barrier before each call.
        if let Some(sets) = levers.as_deref() {
            use super::bitcode::reg_budget::{LEVERS, TEST, parse_levers};
            let base = TEST.replace(Some((false, false)));
            match job(&host, line, groups) {
                Ok(j) => jobs.push(j),
                Err(e) => eprintln!("job {line:?}: NOT RUN: {e}"),
            }
            for set in sets.split('/').filter(|s| !s.trim().is_empty()) {
                let (name, spec) = set.split_once(':').unwrap_or((set, set));
                TEST.set(Some((true, false)));
                LEVERS.set(Some(parse_levers(spec)));
                match job(&host, line, groups) {
                    Ok(mut j) => {
                        j.label.push('~');
                        j.label.push_str(name.trim());
                        jobs.push(j);
                    }
                    Err(e) => eprintln!("job {line:?}~{name}: NOT RUN: {e}"),
                }
                LEVERS.set(None);
            }
            TEST.set(base);
            continue;
        }
        // `LARP_OCC_FP16_AB=1` (OCC-STEPS): each `ms` job as launched (`<label>`), with
        // `LARP_MESH_FP16` (`~m16`), with the budget's `sink1` lever (`~s1`) and with both
        // (`~m16s1`), twice in turn (`~2`), all in one process, a barrier before each call.
        if env("LARP_OCC_FP16_AB").is_some() && line.split_whitespace().nth(1) == Some("ms") {
            use super::bitcode::reg_budget::{LEVERS, TEST, parse_levers};
            let (rb, lv) = (TEST.get(), LEVERS.get());
            let m16 = super::mesh_fp16::TEST.get();
            for round in ["", "~2"] {
                for (name, fp16, sink) in [("", false, false), ("~m16", true, false), ("~s1", false, true), ("~m16s1", true, true)] {
                    super::mesh_fp16::TEST.set(Some(fp16));
                    TEST.set(Some((sink, false)));
                    LEVERS.set(sink.then(|| parse_levers("sink1")));
                    match job(&host, line, groups) {
                        Ok(mut j) => {
                            j.label.push_str(name);
                            j.label.push_str(round);
                            jobs.push(j);
                        }
                        Err(e) => eprintln!("job {line:?}{name}: NOT RUN: {e}"),
                    }
                }
            }
            (TEST.set(rb), LEVERS.set(lv), super::mesh_fp16::TEST.set(m16));
            continue;
        }
        if ab && line.split_whitespace().nth(1) == Some("ms") {
            // (`~once`: the loop with `LARP_MESH_LOOP_READS`, DRAW-TIME-1)
            for (form, once, suffix) in [(super::xcost::MESH_OFF, false, ""), (super::xcost::MESH_LOOP, false, "~loop"), (super::xcost::MESH_LOOP, true, "~once")] {
                let _o = super::xcost::MeshOverride::set(form);
                match super::xcost::with_mesh_loop_reads(once, false, || job(&host, line, groups)) {
                    Ok(mut j) => {
                        j.label.push_str(suffix);
                        jobs.push(j);
                    }
                    Err(e) => eprintln!("job {line:?}{suffix}: NOT RUN: {e}"),
                }
            }
            continue;
        }
        match job(&host, line, groups) {
            Ok(j) => jobs.push(j),
            Err(e) => eprintln!("job {line:?}: NOT RUN: {e}"),
        }
    }
    assert!(!jobs.is_empty(), "no job could be made");
    if sw.is_some() {
        eprintln!("ab {}: jobs the switch reaches {reached}, jobs it leaves byte-identical {same}", ab_mode.as_deref().unwrap_or(""));
    }
    let whole = match env("LARP_OCC_FILL").as_deref() {
        Some("small") => Some((SMALL, "small")),
        Some("wide") => Some((WIDE, "wide")),
        _ => None,
    };
    let fill = env("LARP_OCC_FILL").is_some_and(|v| v == "pattern");
    eprintln!("inputs: {}", if let Some((_, name)) = whole { name } else if fill { "pattern" } else { "zeros" });
    // SAFETY: D3D12 calls on live objects with valid descriptions; every resource and
    // heap outlives the lists that use them, each of which is waited for (`Bench`).
    unsafe {
        let mut bench = Bench::new(&host, fill);
        if let Some((seed, _)) = whole {
            bench.fill(seed);
        } else if let Some(seed) = env("LARP_OCC_SEED").filter(|_| fill) {
            bench.fill(seed.parse().expect("LARP_OCC_SEED: a number under 16"));
        }
        bench.set_words();
        let _maps = bench.height_maps();
        bench.ud_pattern = env("LARP_OCC_UD").is_some_and(|v| v == "pattern");
        eprintln!("user data: {}", if bench.ud_pattern { "pattern" } else { "zeros" });
        let (queue, alloc, cl) = (bench.queue.clone(), bench.alloc.clone(), bench.cl.clone());
        let (heap, samplers, zeros, zero_uav) = (bench.heap.clone(), bench.samplers.clone(), bench.input.clone(), bench.uav.clone());
        // Targets: one set per job (formats differ); a full-target triangle's vertices.
        let rtv_heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 8 * jobs.len() as u32, ..Default::default() })
            .unwrap();
        let dsv_heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: jobs.len() as u32, ..Default::default() })
            .unwrap();
        let rstep = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
        let dstep = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize;
        let mut keep = Vec::new();
        let mut binds: Vec<(Vec<D3D12_CPU_DESCRIPTOR_HANDLE>, Option<D3D12_CPU_DESCRIPTOR_HANDLE>)> = Vec::new();
        for (k, j) in jobs.iter().enumerate() {
            let mut rtvs = vec![D3D12_CPU_DESCRIPTOR_HANDLE::default(); j.targets.iter().map(|t| t.0 as usize + 1).max().unwrap_or(0)];
            for &(row, format) in &j.targets {
                let t = target(&device, size, format, false).unwrap();
                let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_heap.GetCPUDescriptorHandleForHeapStart().ptr + (8 * k + row as usize) * rstep };
                device.CreateRenderTargetView(&t, None, h);
                rtvs[row as usize] = h;
                keep.push(t);
            }
            // Rows the pixel program does not write (the pipeline has no format there): null views.
            for row in 0..rtvs.len() {
                if rtvs[row].ptr == 0 {
                    let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_heap.GetCPUDescriptorHandleForHeapStart().ptr + (8 * k + row) * rstep };
                    let desc = D3D12_RENDER_TARGET_VIEW_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D, ..Default::default() };
                    device.CreateRenderTargetView(None, Some(&desc), h);
                    rtvs[row] = h;
                }
            }
            let dsv = (j.dsv != DXGI_FORMAT_UNKNOWN).then(|| {
                let t = target(&device, size, j.dsv, true).unwrap();
                let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dsv_heap.GetCPUDescriptorHandleForHeapStart().ptr + k * dstep };
                device.CreateDepthStencilView(&t, None, h);
                keep.push(t);
                h
            });
            binds.push((rtvs, dsv));
        }
        let max_stride = jobs.iter().map(|j| if let Call::Draw { stride, .. } = j.call { stride } else { 0 }).max().unwrap_or(16).max(16);
        let triangle: [f32; 12] = [-1.0, -1.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0];
        let vbytes = u64::from(max_stride) * u64::from(3 * groups).max(3);
        let vb = buffer(&device, vbytes.max(48), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false).unwrap();
        {
            let mut p = std::ptr::null_mut();
            vb.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::write_bytes(p.cast::<u8>(), 0, vbytes.max(48) as usize);
            std::ptr::copy_nonoverlapping(triangle.as_ptr().cast::<u8>(), p.cast::<u8>(), 48);
            vb.Unmap(0, None);
        }
        let n = jobs.len() as u32;
        let stamps: ID3D12QueryHeap = {
            let mut q: Option<ID3D12QueryHeap> = None;
            device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2 * n, NodeMask: 0 }, &mut q).unwrap();
            q.unwrap()
        };
        let back = buffer(&device, 16 * u64::from(n), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false).unwrap();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let hz = queue.GetTimestampFrequency().unwrap() as f64;
        // `LARP_OCC_COLD=1` (DRAW-TIME-1): before every call, outside its timestamps, a copy of
        // 256 MB from one buffer to another: more than the card's cache holds, so the call's
        // reads come from the card's memory, as a draw's first reads in a frame do. Without it
        // the calls before have the inputs in the cache and no program waits for memory.
        const COLD: u64 = 256 << 20;
        let cold = env("LARP_OCC_COLD").is_some_and(|v| v == "1").then(|| {
            let make = |state| buffer(&device, COLD, D3D12_HEAP_TYPE_DEFAULT, state, false).unwrap();
            (make(D3D12_RESOURCE_STATE_COPY_SOURCE), make(D3D12_RESOURCE_STATE_COPY_DEST))
        });
        eprintln!("card cache before each call: {}", if cold.is_some() { "emptied" } else { "as the calls before leave it" });
        // `LARP_OCC_FRESH=1`: before every call, outside its timestamps, the UAV buffer all jobs
        // share is zeroed. Without it a call reads what the calls before wrote there, and a
        // program whose loops are bounded by such a read takes another time every run (the same
        // bytes timed up to 78x apart, 19 Dec).
        let clean = env("LARP_OCC_FRESH")
            .is_some_and(|v| v == "1")
            .then(|| buffer(&device, ZEROS, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false).unwrap());
        eprintln!("UAV buffer before each call: {}", if clean.is_some() { "zeroed" } else { "as the calls before leave it" });
        eprintln!("table entries in user data: {}", jobs.iter().map(|j| j.words.iter().map(Vec::len).sum::<usize>()).sum::<usize>());
        let start = std::time::Instant::now();
        let mut rounds = 0u64;
        while start.elapsed().as_secs_f64() < secs {
            alloc.Reset().unwrap();
            cl.Reset(&alloc, None).unwrap();
            cl.SetDescriptorHeaps(&[Some(heap.clone()), Some(samplers.clone())]);
            for (k, j) in jobs.iter().enumerate() {
                cl.SetPipelineState(&j.pso);
                if j.compute {
                    cl.SetComputeRootSignature(&j.root);
                } else {
                    cl.SetGraphicsRootSignature(&j.root);
                }
                for (p, &dwords) in j.stages.iter().enumerate() {
                    let mut ud: Vec<u32> = (0..dwords).map(|k| if bench.ud_pattern { pattern(0x4000_0000 + k) } else { 0 }).collect();
                    // what the list, bound at the input's first byte, holds at the entry
                    for &(at, table, entry) in j.words.get(p).into_iter().flatten() {
                        let dword = u64::from(ud[table as usize] / 4) + u64::from(entry);
                        assert!(dword < ZEROS / 4, "{}: a promoted entry outside the input: run it without LARP_OCC_UD", j.label);
                        ud[at as usize] = if fill || whole.is_some() { pattern_seeded(dword as u32, bench.seed) } else { 0 };
                    }
                    if j.compute {
                        cl.SetComputeRoot32BitConstants(p as u32, dwords, ud.as_ptr().cast(), 0);
                    } else {
                        cl.SetGraphicsRoot32BitConstants(p as u32, dwords, ud.as_ptr().cast(), 0);
                    }
                }
                for &(p, _slot, kind) in &j.views {
                    let (z, u) = (zeros.GetGPUVirtualAddress(), zero_uav.GetGPUVirtualAddress());
                    match (j.compute, kind) {
                        (true, 0) => cl.SetComputeRootConstantBufferView(p, z),
                        (true, 1) => cl.SetComputeRootShaderResourceView(p, z),
                        (true, _) => cl.SetComputeRootUnorderedAccessView(p, u),
                        (false, 0) => cl.SetGraphicsRootConstantBufferView(p, z),
                        (false, 1) => cl.SetGraphicsRootShaderResourceView(p, z),
                        (false, _) => cl.SetGraphicsRootUnorderedAccessView(p, u),
                    }
                }
                if !j.compute {
                    let (rtvs, dsv) = &binds[k];
                    cl.OMSetRenderTargets(rtvs.len() as u32, Some(rtvs.as_ptr()), false, dsv.as_ref().map(|d| d as *const _));
                    cl.RSSetViewports(&[D3D12_VIEWPORT { Width: size as f32, Height: size as f32, MaxDepth: 1.0, ..Default::default() }]);
                    cl.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: size as i32, bottom: size as i32 }]);
                    cl.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                }
                // A marker a job (metadata 0: a UTF-16 string): the profiler's ranges by program.
                let name: Vec<u16> = j.label.encode_utf16().chain(std::iter::once(0)).collect();
                cl.BeginEvent(0, Some(name.as_ptr().cast()), 2 * name.len() as u32);
                if let Some((from, to)) = &cold {
                    cl.CopyBufferRegion(to, 0, from, 0, COLD);
                }
                if let Some(clean) = &clean {
                    let turn = |s0, s1| D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: lent(&zero_uav),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: s0,
                                StateAfter: s1,
                            }),
                        },
                        ..Default::default()
                    };
                    cl.ResourceBarrier(&[turn(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)]);
                    cl.CopyBufferRegion(&zero_uav, 0, clean, 0, ZEROS);
                    cl.ResourceBarrier(&[turn(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                }
                if ab || levers.is_some() || cold.is_some() {
                    cl.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
                }
                cl.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 2 * k as u32);
                for _ in 0..reps.max(1) {
                    match j.call {
                        Call::Dispatch(g) => cl.Dispatch(g, 1, 1),
                        Call::Mesh(g) => cl.DispatchMesh(g, 1, 1),
                        Call::Draw { vertices, stride } => {
                            if stride > 0 {
                                cl.IASetVertexBuffers(0, Some(&[D3D12_VERTEX_BUFFER_VIEW { BufferLocation: vb.GetGPUVirtualAddress(), SizeInBytes: vbytes.max(48) as u32, StrideInBytes: stride }]));
                            }
                            cl.DrawInstanced(vertices, 1, 0, 0);
                        }
                    }
                }
                cl.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 2 * k as u32 + 1);
                cl.EndEvent();
            }
            cl.ResolveQueryData(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2 * n, &back, 0);
            cl.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(cl.cast().unwrap())]);
            rounds += 1;
            queue.Signal(&fence, rounds).unwrap();
            while fence.GetCompletedValue() < rounds {
                if let Err(r) = device.GetDeviceRemovedReason() {
                    panic!("device removed after {rounds} rounds: {r:?}");
                }
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).unwrap();
            let t = std::slice::from_raw_parts(p.cast::<u64>(), 2 * n as usize);
            for (k, j) in jobs.iter_mut().enumerate() {
                j.ticks.push(t[2 * k + 1].saturating_sub(t[2 * k]));
            }
            back.Unmap(0, None);
        }
        drop(keep);
        eprintln!("{rounds} rounds in {:.1} s, {groups} groups / triangles a call, targets {size}x{size}", start.elapsed().as_secs_f64());
        println!("label\tcall\tus_median\tus_min\trounds\tblob");
        for j in &mut jobs {
            j.ticks.sort_unstable();
            // what the driver made of the pipeline (DRAW-TIME-1): its size stands for the code's
            let blob = j.pso.GetCachedBlob().map_or(0, |b| b.GetBufferSize());
            let med = j.ticks[j.ticks.len() / 2] as f64 * 1e6 / hz / f64::from(reps.max(1));
            let min = j.ticks[0] as f64 * 1e6 / hz / f64::from(reps.max(1));
            let call = match j.call {
                Call::Dispatch(_) => "dispatch",
                Call::Mesh(_) => "mesh",
                Call::Draw { .. } => "draw",
            };
            println!("{}\t{call}\t{med:.2}\t{min:.2}\t{}\t{blob}", j.label, j.ticks.len());
        }
    }
}

/// One drawing of a mesh + pixel job (GPU-RECOMPILE-1's graphics differential): fresh
/// targets cleared, the tap set to [`SENTINEL`], one `DispatchMesh` of the job's groups
/// (with `reps` > 0 that many more inside two timestamps, after the compared one); returns
/// every target's bytes (colours, then depth), the drawing statistics (mesh lanes, mesh
/// primitives, clipper in, clipper out, pixels), every tap dword, and the card time a
/// call in microseconds of the timed ones.
struct Drawn {
    pictures: Vec<Vec<u8>>,
    stats: [u64; 5],
    tap: Vec<u32>,
    us: Option<f64>,
}

struct GraphicsKit {
    rtv_heap: ID3D12DescriptorHeap,
    dsv_heap: ID3D12DescriptorHeap,
    rstep: usize,
    stats_heap: ID3D12QueryHeap,
    stats_back: ID3D12Resource,
    stamps: ID3D12QueryHeap,
    stamps_back: ID3D12Resource,
    hz: f64,
    sentinel_up: ID3D12Resource,
    tap_bytes: u64,
    tap_slot: u32,
    size: u32,
    /// The full-target triangle (`fs` / `fv` jobs: four floats a vertex).
    vb: ID3D12Resource,
}

impl GraphicsKit {
    /// SAFETY: D3D12 calls on live objects with valid descriptions.
    unsafe fn new(b: &Bench, size: u32, groups: u32, tap_slot: u32) -> GraphicsKit {
        unsafe {
            let rtv_heap: ID3D12DescriptorHeap =
                b.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 8, ..Default::default() }).unwrap();
            let dsv_heap: ID3D12DescriptorHeap =
                b.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: 1, ..Default::default() }).unwrap();
            let rstep = b.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let mut q: Option<ID3D12QueryHeap> = None;
            b.device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1, Count: 1, NodeMask: 0 }, &mut q).unwrap();
            let stats_heap = q.unwrap();
            let stats_back = buffer(&b.device, 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false).unwrap();
            let mut q: Option<ID3D12QueryHeap> = None;
            b.device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut q).unwrap();
            let stamps = q.unwrap();
            let stamps_back = buffer(&b.device, 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false).unwrap();
            let hz = b.queue.GetTimestampFrequency().unwrap() as f64;
            // + a tail of 64 dwords past every record: the cuts' site tap (`xcost::SITE_AT`)
            let tap_bytes = u64::from(groups) * 128 * 256 + 256;
            let sentinel_up = buffer(&b.device, tap_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false).unwrap();
            let mut p = std::ptr::null_mut();
            sentinel_up.Map(0, None, Some(&mut p)).unwrap();
            std::slice::from_raw_parts_mut(p.cast::<u32>(), (tap_bytes / 4) as usize).fill(SENTINEL);
            sentinel_up.Unmap(0, None);
            let triangle: [f32; 12] = [-1.0, -1.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0];
            let vb = buffer(&b.device, 48, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false).unwrap();
            let mut p = std::ptr::null_mut();
            vb.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::copy_nonoverlapping(triangle.as_ptr().cast::<u8>(), p.cast::<u8>(), 48);
            vb.Unmap(0, None);
            GraphicsKit { rtv_heap, dsv_heap, rstep, stats_heap, stats_back, stamps, stamps_back, hz, sentinel_up, tap_bytes, tap_slot, size, vb }
        }
    }

    /// One call of the job: its mesh groups, or (`fs` / `fv`) the full-target triangle.
    /// SAFETY: as [`GraphicsKit::new`], inside a list begun by `b`.
    unsafe fn call(&self, b: &Bench, j: &Job) {
        unsafe {
            match j.call {
                Call::Mesh(g) => b.cl.DispatchMesh(g, 1, 1),
                Call::Draw { vertices: 3, stride: 16 } => {
                    let view = D3D12_VERTEX_BUFFER_VIEW { BufferLocation: self.vb.GetGPUVirtualAddress(), SizeInBytes: 48, StrideInBytes: 16 };
                    b.cl.IASetVertexBuffers(0, Some(&[view]));
                    b.cl.DrawInstanced(3, 1, 0, 0);
                }
                _ => panic!("{}: neither a mesh job nor a full-target pixel job", j.label),
            }
        }
    }

    /// SAFETY: as [`GraphicsKit::new`]; `j` is a mesh job or a full-target pixel job (`fs` / `fv`).
    unsafe fn draw(&self, b: &Bench, j: &Job, reps: u32) -> Drawn {
        unsafe { self.draw_with(b, j, reps, None) }
    }

    /// [`GraphicsKit::draw`], with `pre` the mesh job's prepass first (`j` its thin mesh form):
    /// in the timed calls each alone, or all of them, one wait, then all the draws (`pre.run`).
    /// SAFETY: as [`GraphicsKit::draw`].
    unsafe fn draw_with(&self, b: &Bench, j: &Job, reps: u32, pre: Option<&Pre>) -> Drawn {
        unsafe {
            let size = self.size;
            let mut keep = Vec::new();
            let mut rtvs = vec![D3D12_CPU_DESCRIPTOR_HANDLE::default(); j.targets.iter().map(|t| t.0 as usize + 1).max().unwrap_or(0)];
            for &(row, format) in &j.targets {
                let t = target(&b.device, size, format, false).unwrap();
                let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.rtv_heap.GetCPUDescriptorHandleForHeapStart().ptr + row as usize * self.rstep };
                b.device.CreateRenderTargetView(&t, None, h);
                rtvs[row as usize] = h;
                keep.push((t, false));
            }
            for row in 0..rtvs.len() {
                if rtvs[row].ptr == 0 {
                    let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.rtv_heap.GetCPUDescriptorHandleForHeapStart().ptr + row * self.rstep };
                    let desc = D3D12_RENDER_TARGET_VIEW_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D, ..Default::default() };
                    b.device.CreateRenderTargetView(None, Some(&desc), h);
                    rtvs[row] = h;
                }
            }
            let dsv = (j.dsv != DXGI_FORMAT_UNKNOWN).then(|| {
                let t = target(&b.device, size, j.dsv, true).unwrap();
                let h = self.dsv_heap.GetCPUDescriptorHandleForHeapStart();
                b.device.CreateDepthStencilView(&t, None, h);
                keep.push((t, true));
                h
            });
            let tap = buffer(&b.device, self.tap_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, true).unwrap();
            let step = b.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: (self.tap_bytes / 4) as u32, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                },
            };
            b.device.CreateUnorderedAccessView(&tap, None, Some(&uav_desc), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: b.heap.GetCPUDescriptorHandleForHeapStart().ptr + self.tap_slot as usize * step });
            b.begin();
            b.cl.CopyBufferRegion(&tap, 0, &self.sentinel_up, 0, self.tap_bytes);
            b.cl.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: lent(&tap),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    }),
                },
                ..Default::default()
            }]);
            for (k, h) in rtvs.iter().enumerate() {
                if j.targets.iter().any(|t| t.0 as usize == k) {
                    b.cl.ClearRenderTargetView(*h, &[0.0; 4], None);
                }
            }
            if let Some(d) = &dsv {
                b.cl.ClearDepthStencilView(*d, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 1.0, 0, None);
            }
            if let Some(p) = pre {
                p.compute(b, 0);
                p.turn(b, true);
            }
            b.bind(j, &rtvs, dsv.as_ref(), size);
            if let Some(p) = pre {
                p.thin(b, 0);
            }
            b.cl.BeginQuery(&self.stats_heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0);
            self.call(b, j);
            b.cl.EndQuery(&self.stats_heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0);
            if let Some(p) = pre {
                p.turn(b, false);
            }
            b.cl.ResolveQueryData(&self.stats_heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0, 1, &self.stats_back, 0);
            b.submit();
            let mut p = std::ptr::null_mut();
            self.stats_back.Map(0, None, Some(&mut p)).unwrap();
            let st = *p.cast::<D3D12_QUERY_DATA_PIPELINE_STATISTICS1>();
            self.stats_back.Unmap(0, None);
            let stats = match j.call {
                Call::Mesh(_) => [st.MSInvocations, st.MSPrimitives, st.CInvocations, st.CPrimitives, st.PSInvocations],
                _ => [st.VSInvocations, st.IAPrimitives, st.CInvocations, st.CPrimitives, st.PSInvocations],
            };
            let back = buffer(&b.device, self.tap_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false).unwrap();
            b.begin();
            b.cl.CopyBufferRegion(&back, 0, &tap, 0, self.tap_bytes);
            b.submit();
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).unwrap();
            let tap_words = std::slice::from_raw_parts(p.cast::<u32>(), (self.tap_bytes / 4) as usize).to_vec();
            back.Unmap(0, None);
            let mut pictures = Vec::new();
            for (t, depth) in &keep {
                let state = if *depth { D3D12_RESOURCE_STATE_DEPTH_WRITE } else { D3D12_RESOURCE_STATE_RENDER_TARGET };
                pictures.push(read_target(b, t, state));
            }
            // the timed calls (after the compared one: the compared bytes are from one call)
            let us = (reps > 0).then(|| {
                b.begin();
                b.bind(j, &rtvs, dsv.as_ref(), size);
                // A marker around the timed calls (metadata 0: a UTF-16 string): the profiler's
                // ranges by form (xtitle.py reads labels rd-<form>).
                let name: Vec<u16> = j.label.encode_utf16().chain(std::iter::once(0)).collect();
                b.cl.BeginEvent(0, Some(name.as_ptr().cast()), 2 * name.len() as u32);
                // `LARP_OCC_COLD=1` (with `LARP_OCC_REPS=1`): the card's cache emptied first, as
                // in `occ_programs`
                let _emptied = env("LARP_OCC_COLD").is_some_and(|v| v == "1").then(|| {
                    const COLD: u64 = 256 << 20;
                    let from = buffer(&b.device, COLD, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_SOURCE, false).unwrap();
                    let to = buffer(&b.device, COLD, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, false).unwrap();
                    b.cl.CopyBufferRegion(&to, 0, &from, 0, COLD);
                    b.cl.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
                    (from, to)
                });
                b.cl.EndQuery(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                match pre {
                    None => {
                        for _ in 0..reps {
                            self.call(b, j);
                        }
                    }
                    Some(p) if p.run => {
                        for k in 0..reps {
                            p.compute(b, k);
                        }
                        p.turn(b, true);
                        b.bind(j, &rtvs, dsv.as_ref(), size);
                        for k in 0..reps {
                            p.thin(b, k);
                            self.call(b, j);
                        }
                        p.turn(b, false);
                    }
                    Some(p) => {
                        for k in 0..reps {
                            p.compute(b, k);
                            p.turn(b, true);
                            b.bind(j, &rtvs, dsv.as_ref(), size);
                            p.thin(b, k);
                            self.call(b, j);
                            p.turn(b, false);
                        }
                    }
                }
                b.cl.EndQuery(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                b.cl.EndEvent();
                b.cl.ResolveQueryData(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &self.stamps_back, 0);
                b.submit();
                let mut p = std::ptr::null_mut();
                self.stamps_back.Map(0, None, Some(&mut p)).unwrap();
                let t = std::slice::from_raw_parts(p.cast::<u64>(), 2);
                let ticks = t[1].saturating_sub(t[0]);
                self.stamps_back.Unmap(0, None);
                ticks as f64 * 1e6 / self.hz / f64::from(reps)
            });
            Drawn { pictures, stats, tap: tap_words, us }
        }
    }
}

/// GPU-RECOMPILE-1: translator switches on a title's MESH + PIXEL pair, on the device (the
/// graphics form of `equiv_tests::equiv_switches_write_what_the_translation_writes`). Each
/// `ms` job of `LARP_OCC_JOBS` with a pixel container (`<label> ms <mesh> <pixel>`; the
/// terrain pair: `terrain ms <..>/df4b2c7798c14c90.mesh.cdxil <..>/d9fcb8a4425fc59b.pixel.cdxil`)
/// is translated, BOTH stages, with every switch off, with `LARP_EQUIV_SWITCHES` (default
/// `ir`: the `LARP_NATIVE_IR` form, every exact pass), and with that set planted
/// (`xcost::SPEC_PLANT`), and drawn on the pattern into the same targets:
/// - off is drawn twice: a byte that differs between those two is a race, and the job is
///   NOT counted (no stable picture to compare);
/// - compared: every colour target's bytes and the depth, every output value each mesh
///   thread writes (the tap, [`super::xcost::TAP`]), and the five drawing statistics; at
///   zero tolerance (bit for bit);
/// - a job counts only where off wrote an output value other than zero (seeds 0..
///   `LARP_OCC_SEEDS`, default 4, until it does); its pixel program is EXERCISED only where
///   off ran pixels (`PSInvocations` > 0), and that is printed: a pair whose pixels never
///   ran has its pixel program NOT OBSERVED (absence of observation, not a pass);
/// - the planted form must differ in every counted job (the must-fail control); a mesh plant
///   not seen on the first seed is looked for on later seeds, each of which compares the
///   switched form too (exact on every compared seed); a plant whose mesh code equals the
///   switched code has no site and is reported so (must-fail NOT SHOWN, still a failure);
/// - then both timed: `LARP_OCC_ROUNDS` (default 5) rounds of `LARP_OCC_REPS` (default 16)
///   calls, median card time a call.
/// A set that changes neither stage's translation is reported NO EVENT and not compared.
/// `LARP_OCC_GROUPS` (default 256) mesh groups a call, `LARP_OCC_SIZE` (default 512) targets.
/// `cargo test -p larp-shader --lib occ_switches_graphics_equivalence -- --ignored --nocapture`.
/// `LARP_VODKA_PASSES` for one translation of [`occ_switches_graphics_equivalence`].
struct VodkaArm(Option<u32>, u32);

impl VodkaArm {
    fn set(bits: u32, plant: bool) -> Self {
        use super::ports::{TEST_VODKA_PASSES, TEST_VODKA_PLANT};
        let was = (TEST_VODKA_PASSES.get(), TEST_VODKA_PLANT.get());
        if bits != 0 {
            TEST_VODKA_PASSES.set(Some(bits));
            // `LARP_EQUIV_VODKA_RULE=1..5`: the fault in that rule of the select trees alone
            let rule = env("LARP_EQUIV_VODKA_RULE").map(|v| super::ports::SELECT_TREE_RULES[v.parse::<usize>().expect("LARP_EQUIV_VODKA_RULE: 1 to 5") - 1]);
            TEST_VODKA_PLANT.set(if plant { rule.unwrap_or(bits) } else { 0 });
        }
        Self(was.0, was.1)
    }
}

impl Drop for VodkaArm {
    fn drop(&mut self) {
        super::ports::TEST_VODKA_PASSES.set(self.0);
        super::ports::TEST_VODKA_PLANT.set(self.1);
    }
}

#[test]
#[ignore = "a title's mesh + pixel programs named by LARP_OCC_JOBS: run by hand on the device"]
fn occ_switches_graphics_equivalence() {
    use super::xcost::{F16_BITS, MESH_LOOP, MESH_OFF, MeshOverride, Override, RepackOverride, REPACK_OFF, REPACK_ON, SPEC_PLANT, SPEC_PROBE_DECL64, SPEC_PROBE_LEGACY, SPEC_PROBE_MAXMIN, SPEC_PROBE_MESHLOOP, SpecOverride};
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let jobs_file = env("LARP_OCC_JOBS").expect("LARP_OCC_JOBS names the job list");
    let switches = env("LARP_EQUIV_SWITCHES").unwrap_or_else(|| "ir".to_owned());
    let mut set = super::equiv_tests::switch_set(&switches);
    // Keep the launcher's loop and dominated-load choices in both arms
    // of a cut differential. The planted arm changes only the cuts.
    let cuts = switches.contains("cut-");
    // The cuts' device is the 5080: translate both arms as for an NVIDIA host
    // (`LARP_CUT_SMEM` acts only there).
    if cuts {
        super::set_host_nvidia(true);
    }
    let base_loads = if cuts { super::xcost::xlate_loads() } else { 0 };
    set.2 |= base_loads;
    let base_loop = if cuts { super::xcost::mesh_loop() } else { MESH_OFF };
    let mut base_loop = base_loop;
    let mut launch_off = None;
    // OWN-LEADS-1 B (`LARP_EQUIV_BASE=launch`): against the launch's translation of both stages
    // (its switches, its mesh loop), the set on top; the plant leaves the launch's cuts alone.
    let mut keep_cuts = 0;
    if super::equiv_tests::launch_base() {
        let stages: Vec<String> = std::fs::read_to_string(&jobs_file)
            .expect("jobs")
            .lines()
            .map(str::trim)
            .filter(|l| !l.starts_with('#'))
            .flat_map(|l| l.split_whitespace().skip(2).filter(|w| *w != "-").map(str::to_owned).collect::<Vec<_>>())
            .collect();
        let refs: Vec<&str> = stages.iter().map(String::as_str).collect();
        base_loop = super::xcost::mesh_loop();
        let (b, s) = {
            let _m = MeshOverride::set(base_loop);
            let _r = RepackOverride::set(REPACK_OFF);
            super::equiv_tests::launch_sets(&refs, set)
        };
        launch_off = Some(b);
        set = s;
        keep_cuts = super::xcost::SPEC_PLANT_KEEP_CUTS;
    }
    let probe = set.3 & (SPEC_PROBE_LEGACY | SPEC_PROBE_MAXMIN | SPEC_PROBE_DECL64) != 0;
    // `probe-meshloop` alone is exact (LARP_MESH_LOOP is a 0-ULP rewrite, LARP-SHADER-2): it is
    // checked as an exact arm; with `probe-decl64` it is a probe like that one.
    // `probe-decl64` (GPU-RECOMPILE-2 route 1): the mesh stage at the 64/64 declaration the repack
    // drives; every other form (off included) at the program's own declaration.
    let repack_of = |bits: u32| {
        (
            RepackOverride::set(if bits & SPEC_PROBE_DECL64 != 0 { REPACK_ON } else { REPACK_OFF }),
            // the plant of a mesh-loop arm is the loop's own planted wrong form
            MeshOverride::set(match (bits & SPEC_PROBE_MESHLOOP != 0, bits & SPEC_PLANT != 0) {
                (true, true) => super::xcost::MESH_PLANTED,
                (true, false) => MESH_LOOP,
                _ => base_loop,
            }),
        )
    };
    let off_set = launch_off.unwrap_or((F16_BITS, false, base_loads, 0u32));
    // UNNEEDED-WORK-1: a cut arm taps every site of its cuts in all three forms (`Lower::cut_site`,
    // `Module::tap_bit_fields`): the sites' values reach the compared tap even where they do not
    // reach a target, and the planted form also flips every site's value (`xcost::site_planted`).
    // Only the cuts under test: those the launch's base has on already (`launch_off`) are in
    // both arms, and the plant leaves them alone (`SPEC_PLANT_KEEP_CUTS`).
    const CUT_BITS: u32 = super::xcost::CUT_SHIFT | super::xcost::CUT_SMEM | super::xcost::CUT_HALF | super::xcost::CUT_NORM
        | super::xcost::CUT_BFE | super::xcost::CUT_MASK | super::xcost::CUT_FAULT | super::xcost::CUT_MUL24
        | super::xcost::CUT_USHORT | super::xcost::CUT_CLASS | super::xcost::CUT_UBFE;
    let site_cuts = if cuts { set.3 & !off_set.3 & CUT_BITS } else { 0 };
    let site_tap_before = super::xcost::SITE_TAP.replace(site_cuts);
    let groups_for_tail: u32 = env("LARP_OCC_GROUPS").map_or(256, |s| s.parse().expect("groups"));
    // the tail GraphicsKit adds past every record (groups x 128 threads x 64 dwords)
    let site_at_before = super::xcost::SITE_AT.replace(groups_for_tail * 128 * 64);
    let (site_sum_at, site_runs_at) = super::xcost::site_dwords();
    let plant_set = (set.0, set.1, set.2, set.3 | SPEC_PLANT | keep_cuts);
    // the lanes that ran a tapped site (0: none, or no site tap)
    let site_runs = |d: &Drawn| -> u32 {
        let v = d.tap.get(site_runs_at as usize).copied().unwrap_or(SENTINEL);
        if v == SENTINEL { 0 } else { v.wrapping_sub(SENTINEL) }
    };
    let groups: u32 = env("LARP_OCC_GROUPS").map_or(256, |s| s.parse().expect("groups"));
    let size: u32 = env("LARP_OCC_SIZE").map_or(512, |s| s.parse().expect("size"));
    let seeds: u32 = env("LARP_OCC_SEEDS").map_or(4, |s| s.parse().expect("seeds"));
    let reps: u32 = env("LARP_OCC_REPS").map_or(16, |s| s.parse().expect("reps"));
    let rounds: u32 = env("LARP_OCC_ROUNDS").map_or(5, |s| s.parse().expect("rounds"));
    let host = Host::new().expect("device");
    launch_waves(&host);
    const TAP_SLOT: u32 = HEAP - 10;
    let tap_before = super::xcost::TAP.replace(Some(TAP_SLOT));
    let (mut counted, mut same, mut caught, mut pixels_seen, mut skipped, mut racy) = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
    let (mut px_counted, mut px_same, mut px_caught, mut px_unobserved) = (0u32, 0u32, 0u32, 0u32);
    let differs = |a: &Drawn, z: &Drawn| -> usize {
        let pic: usize = a.pictures.iter().zip(&z.pictures).map(|(x, y)| x.iter().zip(y).filter(|(p, q)| p != q).count()).sum();
        let tap = a.tap.iter().zip(&z.tap).filter(|(p, q)| p != q).count();
        pic + tap + usize::from(a.stats != z.stats)
    };
    let mut bad = Vec::new();
    // `LARP_EQUIV_VODKA=1` (DRAW-TIME-1): `LARP_VODKA_PASSES` too in the switched form, and its
    // wrong form in the planted one (the set must not be empty: the arms are told apart by it).
    // A number: those pass bits. `LARP_EQUIV_VODKA_PLANT=alone`: the planted form is wrong in
    // these passes only, the set's own switches stay right in it.
    let vodka = env("LARP_EQUIV_VODKA").map_or(0, |v| match v.trim() {
        "1" => super::ports::VODKA_ALL,
        n => n.parse::<u32>().expect("LARP_EQUIV_VODKA: 1 or pass bits") & super::ports::VODKA_ALL,
    });
    let alone = vodka != 0 && env("LARP_EQUIV_VODKA_PLANT").is_some_and(|v| v == "alone");
    let spec_of = |bits: u32| if alone { bits & !(SPEC_PLANT | keep_cuts) } else { bits };
    assert!(vodka == 0 || set != off_set, "LARP_EQUIV_VODKA needs a set that differs from the base");
    let vodka_of = |s: (u8, bool, u32, u32)| VodkaArm::set(if s != off_set { vodka } else { 0 }, s == plant_set);
    let made = |s: (u8, bool, u32, u32), line: &str| -> Result<Job, String> {
        let _o = Override::set(s.0, s.1, s.2);
        let _s = SpecOverride::set(spec_of(s.3));
        let _r = repack_of(s.3);
        let _v = vodka_of(s);
        job(&host, line, groups)
    };
    let code = |s: (u8, bool, u32, u32), c: &str| -> Result<Vec<u8>, String> {
        let _o = Override::set(s.0, s.1, s.2);
        let _s = SpecOverride::set(spec_of(s.3));
        let _r = repack_of(s.3);
        let _v = vodka_of(s);
        translate_as_launched(c).map(|t| t.dxil)
    };
    // SAFETY: see `Bench`.
    unsafe {
        let mut b = Bench::new(&host, true);
        b.ud_pattern = true;
        let kit = GraphicsKit::new(&b, size, groups, TAP_SLOT);
        for line in std::fs::read_to_string(&jobs_file).expect("jobs").lines().map(str::trim) {
            let f: Vec<&str> = line.split_whitespace().collect();
            if line.starts_with('#') || f.len() != 4 || f[1] != "ms" || f[3] == "-" {
                continue;
            }
            let label = f[0];
            let before = (super::xcost::counts(), super::xcost::spec_counts(), super::xcost::uniform_counts());
            let rl_before = (super::xcost::remat_counts(), super::xcost::latency_counts());
            let sk_before = super::xcost::sink_counts();
            let changed = match (code(off_set, f[2]), code(set, f[2]), code(off_set, f[3]), code(set, f[3])) {
                (Ok(mo), Ok(mn), Ok(po), Ok(pn)) => [mo != mn, po != pn],
                (a, b2, c, d) => {
                    eprintln!("{label}: NOT RUN: {:?}", [a.err(), b2.err(), c.err(), d.err()]);
                    skipped += 1;
                    continue;
                }
            };
            let after = (super::xcost::counts(), super::xcost::spec_counts(), super::xcost::uniform_counts());
            eprintln!(
                "{label} switches {switches}: legacy {} seen / {} out; max/min {} / {}; clamps {} / {}; uniform reads {} seen / {} marked, {} branches, {} wave tests folded; mesh changed {}, pixel changed {}",
                after.0.1 - before.0.1, after.0.2 - before.0.2, after.1.0 - before.1.0, after.1.1 - before.1.1, after.1.2 - before.1.2, after.1.3 - before.1.3,
                after.2.0 - before.2.0, after.2.1 - before.2.1, after.2.2 - before.2.2, after.2.3 - before.2.3, changed[0], changed[1]
            );
            let rl = (super::xcost::remat_counts(), super::xcost::latency_counts());
            eprintln!(
                "{label}: remat {} seen / {} copies / {} left alone; latency {} reads seen / {} issued above their branch, {} loop reads seen / {} next-step reads (both stages, off + on)",
                rl.0.0 - rl_before.0.0, rl.0.1 - rl_before.0.1, rl.0.2 - rl_before.0.2,
                rl.1.0 - rl_before.1.0, rl.1.1 - rl_before.1.1, rl.1.2 - rl_before.1.2, rl.1.3 - rl_before.1.3
            );
            eprintln!("{label}: latency refusals since the start: {:?}", super::xcost::latency_refusals());
            let sk = super::xcost::sink_counts();
            eprintln!(
                "{label}: sink {} candidates / {} to another block / {} down in their block (both stages, off + on); refusals since the start {:?}",
                sk.0 - sk_before.0, sk.1 - sk_before.1, sk.2 - sk_before.2, super::xcost::sink_refusals()
            );
            // The PIXEL stage (GPU-RECOMPILE-2, amendment a): the mesh draw clips every
            // primitive or covers no sample (PSInvocations 0 in every run4 arm), so the pixel
            // program is drawn on its own under the full-target triangle with inputs that
            // differ per pixel (`fv`), off twice (a race is not counted), switched, planted.
            if changed[1] {
                let pline = format!("{label}-px fv {}", f[3]);
                match (made(off_set, &pline), made(set, &pline), made(plant_set, &pline)) {
                    (Ok(a), Ok(z), Ok(p)) => {
                        let pj = [a, z, p];
                        let mut pd: Vec<Drawn> = Vec::new();
                        let mut pseed = 0;
                        for seed in (0..seeds.max(1)).map(seed_at) {
                            if b.seed != seed {
                                b.fill(seed);
                            }
                            pseed = seed;
                            pd = vec![kit.draw(&b, &pj[0], 0), kit.draw(&b, &pj[0], 0), kit.draw(&b, &pj[1], 0), kit.draw(&b, &pj[2], 0)];
                            if pd[0].pictures.iter().any(|x| x.iter().any(|&v| v != 0)) || site_runs(&pd[0]) > 0 {
                                // A blank plant is not a pass. Try more seeds only
                                // while both real arms match and the plant is invisible.
                                if differs(&pd[0], &pd[1]) != 0
                                    || differs(&pd[0], &pd[2]) != 0 || differs(&pd[0], &pd[3]) != 0 {
                                    break;
                                }
                            }
                        }
                        let ran = pd[0].stats[4];
                        let lit: usize = pd[0].pictures.iter().map(|x| x.iter().filter(|&&v| v != 0).count()).sum();
                        let planted_same_code = code(plant_set, f[3]).ok() == code(set, f[3]).ok();
                        let px_sites = [site_runs(&pd[0]), site_runs(&pd[2]), site_runs(&pd[3])];
                        if site_cuts != 0 {
                            eprintln!("{label}: PIXEL site tap: lanes that ran a site off {} / switched {} / planted {}", px_sites[0], px_sites[1], px_sites[2]);
                        }
                        // a blank target is observed through the site tap where sites ran
                        if ran == 0 || (lit == 0 && px_sites[0] == 0) {
                            eprintln!("{label}: PIXEL NOT OBSERVED: {ran} pixels ran, {lit} target bytes not zero on {seeds} seed(s)");
                            px_unobserved += 1;
                            if !probe {
                                bad.push(format!("{label}: pixel stage NOT OBSERVED ({ran} pixels, {lit} bytes lit)"));
                            }
                        } else if differs(&pd[0], &pd[1]) > 0 {
                            eprintln!("{label}: pixel off differs from itself (a race): NOT COUNTED");
                            racy += 1;
                        } else {
                            px_counted += 1;
                            let (d_on, d_planted) = (differs(&pd[0], &pd[2]), differs(&pd[0], &pd[3]));
                            eprintln!(
                                "{label}: PIXEL seed {pseed}; stats (vertices, prims, clip in, clip out, pixels) off {:?} on {:?} planted {:?}; {lit} target bytes not zero; pixel program EXERCISED; differing from off: on {d_on}, planted {d_planted}{}",
                                pd[0].stats, pd[2].stats, pd[3].stats,
                                if planted_same_code { " (the plant has no site in this pixel program)" } else { "" }
                            );
                            if d_on == 0 {
                                px_same += 1;
                            } else if !probe {
                                bad.push(format!("{label}: the switched PIXEL program differs from the translation in {d_on} places"));
                            }
                            if site_cuts != 0 && px_sites[0] != px_sites[1] {
                                bad.push(format!("{label}: the switched PIXEL program ran its sites {} times, the translation {}", px_sites[1], px_sites[0]));
                            }
                            if d_planted > 0 {
                                px_caught += 1;
                            } else if !probe {
                                bad.push(format!(
                                    "{label}: the planted PIXEL form was not caught{}",
                                    if planted_same_code { " (no plant site in the pixel program: must-fail NOT SHOWN)" } else { " (its sites do not reach the targets)" }
                                ));
                            }
                            let (mut ta, mut tb) = (Vec::new(), Vec::new());
                            for _ in 0..rounds.max(1) {
                                ta.push(kit.draw(&b, &pj[0], reps.max(1)).us.unwrap_or(f64::NAN));
                                tb.push(kit.draw(&b, &pj[1], reps.max(1)).us.unwrap_or(f64::NAN));
                            }
                            let med = |v: &mut Vec<f64>| {
                                v.sort_by(f64::total_cmp);
                                v[v.len() / 2]
                            };
                            let (a, z) = (med(&mut ta), med(&mut tb));
                            eprintln!(
                                "{label}: PIXEL card time a full-target call ({size}x{size}), median of {rounds} x {reps}: translation {a:.2} us, switches {switches} {z:.2} us ({:.3}x){}",
                                a / z,
                                if probe { " [PROBE: not exact]" } else { "" }
                            );
                        }
                    }
                    (a, z, p) => {
                        eprintln!("{label}: PIXEL NOT RUN: {:?}", [a.err(), z.err(), p.err()]);
                        if !probe {
                            bad.push(format!("{label}: pixel stage not run (pipeline not made)"));
                        }
                    }
                }
            } else {
                eprintln!("{label}: pixel translation byte-identical under {switches} (the pixel stage cannot differ)");
            }
            // A standalone pixel job supplies a placeholder mesh path for
            // translation only. Never link an unrelated stage to that mesh.
            if cuts && label.starts_with("pixel-") { continue; }
            if !changed[0] && changed[1] {
                eprintln!("{label}: mesh translation byte-identical under {switches}: mesh stage not compared");
                continue;
            }
            if changed == [false, false] {
                eprintln!("{label}: NO EVENT: the switches change neither stage (nothing compared, nothing timed)");
                skipped += 1;
                continue;
            }
            let jobs = match (made(off_set, line), made(set, line), made(plant_set, line)) {
                (Ok(a), Ok(z), Ok(p)) => [a, z, p],
                (a, z, p) => {
                    eprintln!("{label}: NOT RUN: {:?}", [a.err(), z.err(), p.err()]);
                    skipped += 1;
                    continue;
                }
            };
            // Seeds 0.. in order. The first seed whose off form writes a value and does not race is
            // compared as before. When the plant is not caught there, later seeds are tried too
            // (GPU-RECOMPILE-2 run2: mesh plants of sink / prefetch=3 / remat not caught on the
            // first seed): the switched form must equal off on EVERY compared seed (exactness is
            // checked on more inputs, never fewer), and the must-fail control needs one input
            // where the plant shows.
            let mut first: Option<(u32, [[u64; 5]; 3], usize)> = None;
            let (mut d_on, mut d_planted, mut race, mut compared) = (0usize, 0usize, 0usize, 0u32);
            let mut plant_seed: Option<u32> = None;
            for seed in (0..seeds.max(1)).map(seed_at) {
                if b.seed != seed {
                    b.fill(seed);
                }
                let mut drawn: Vec<Drawn> = Vec::new();
                for (k, form) in [(0, "off"), (0, "off again"), (1, "switched"), (2, "planted")] {
                    // phase lines: a draw that takes the device down names its form
                    eprintln!("{label}: phase: mesh draw, {form}, seed {seed}");
                    drawn.push(kit.draw(&b, &jobs[k], 0));
                }
                // the site tap's dwords are not output values
                let values = drawn[0].tap.iter().enumerate()
                    .filter(|&(n, &x)| x != SENTINEL && x != 0 && (site_cuts == 0 || !(site_sum_at..=site_runs_at).contains(&(n as u32))))
                    .count();
                if site_cuts != 0 {
                    eprintln!("{label}: mesh site tap, seed {seed}: lanes that ran a site off {} / switched {} / planted {}", site_runs(&drawn[0]), site_runs(&drawn[2]), site_runs(&drawn[3]));
                }
                if values == 0 {
                    continue;
                }
                let r = differs(&drawn[0], &drawn[1]);
                if r > 0 {
                    race += r;
                    if first.is_none() {
                        break; // the first seed with values races: not counted (as before)
                    }
                    continue;
                }
                compared += 1;
                let (on, planted) = (differs(&drawn[0], &drawn[2]), differs(&drawn[0], &drawn[3]));
                d_on += on;
                if planted > 0 && plant_seed.is_none() {
                    plant_seed = Some(seed);
                    d_planted = planted;
                }
                if first.is_none() {
                    first = Some((seed, [drawn[0].stats, drawn[2].stats, drawn[3].stats], values));
                }
                if plant_seed.is_some() {
                    break;
                }
            }
            let Some((seed_used, st, values)) = first else {
                if race > 0 {
                    eprintln!("{label}: off differs from itself in {race} places (a race): NOT COUNTED");
                    racy += 1;
                } else {
                    eprintln!("{label}: off wrote no output value other than zero on {seeds} seed(s): NOT COUNTED");
                    skipped += 1;
                }
                continue;
            };
            counted += 1;
            let pixels = st[0][4];
            if pixels > 0 {
                pixels_seen += 1;
            }
            let plant_no_site = code(plant_set, f[2]).ok() == code(set, f[2]).ok();
            eprintln!(
                "{label}: seed {seed_used}; stats (mesh lanes, mesh prims, clip in, clip out, pixels) off {:?} on {:?} planted {:?}; {values} output dwords not zero; pixel program {}; seeds compared {compared}; differing from off: on {d_on}, planted {d_planted} ({}){}",
                st[0], st[1], st[2],
                if pixels > 0 { "EXERCISED" } else { "NOT OBSERVED (no pixel ran: only the mesh stage is compared)" },
                plant_seed.map_or_else(|| "on no seed".to_owned(), |s| format!("seed {s}")),
                if plant_no_site { " (the plant has no site in this mesh program)" } else { "" }
            );
            if d_on == 0 {
                same += 1;
            } else if !probe {
                bad.push(format!("{label}: the switched pair differs from the translation in {d_on} places over {compared} seed(s)"));
            }
            if d_planted > 0 {
                caught += 1;
            } else if !probe {
                bad.push(if plant_no_site {
                    format!("{label}: the planted mesh form equals the switched one (no plant site in the mesh program: must-fail NOT SHOWN)")
                } else {
                    format!("{label}: the planted form was not caught on {compared} seed(s) (the sites left out do not reach the compared outputs: absence of observation)")
                });
            }
            // timing: rounds of reps calls each, alternating
            let (mut ta, mut tb) = (Vec::new(), Vec::new());
            for _ in 0..rounds.max(1) {
                ta.push(kit.draw(&b, &jobs[0], reps.max(1)).us.unwrap_or(f64::NAN));
                tb.push(kit.draw(&b, &jobs[1], reps.max(1)).us.unwrap_or(f64::NAN));
            }
            let med = |v: &mut Vec<f64>| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            let (a, z) = (med(&mut ta), med(&mut tb));
            eprintln!(
                "{label}: card time a call of {groups} mesh groups, median of {rounds} x {reps}: translation {a:.2} us, switches {switches} {z:.2} us ({:.3}x){}",
                a / z,
                if probe { " [PROBE: not exact]" } else { "" }
            );
        }
    }
    super::xcost::TAP.set(tap_before);
    super::xcost::SITE_TAP.set(site_tap_before);
    super::xcost::SITE_AT.set(site_at_before);
    println!(
        "graphics switches {switches}: mesh stage {counted} counted ({pixels_seen} with pixels run), {same} same as off, planted caught in {caught}; pixel stage {px_counted} counted, {px_same} same as off, planted caught in {px_caught}, {px_unobserved} NOT OBSERVED; {racy} racing (not counted), {skipped} not run / no event / blank"
    );
    assert!(counted + px_counted > 0, "no pair was compared: the check proves nothing");
    assert!(bad.is_empty(), "{bad:#?}");
    if !probe {
        assert!(caught == counted, "the planted form was caught in {caught} of {counted}");
    }
}

/// GPU-RECOMPILE-2 route 1 on the TITLE's data: one hot mesh program fed a meshlet record buffer
/// and the vertex buffer it was drawn with in the game (census run m-census2 dumps), drawn
///   A  as the program is (its own 128/128 declaration) on the title's records,
///   B  the same program on the records split in order into runs of <=64 vertices / <=64
///      primitives ([`super::mesh_repack::split_title`]), as many groups as runs,
///   C  the 64/64 variant (`LARP_MESH_REPACK` declaration, [`super::mesh_repack::REPACK_MAX`]) on
///      the split records: route 1's firing form,
///   P  the 64/64 variant on the split records with ONE global vertex index planted wrong
///      (the must-fail control),
/// each repeated over `R` copies of the draw (the program picks record `group mod count`).
/// Compared, bit for bit, in the title's own terms rather than by lane: every vertex output
/// value a lane writes (the tap, [`super::xcost::TAP`]) keyed by the GLOBAL vertex index the
/// record names for that lane (a vertex written twice must be written the same), and every
/// emitted primitive as its three global vertex indices, in draw order. A form is exact when
/// its vertex map and its triangle list equal A's; P must differ. Then each form is timed
/// (`LARP_OCC_ROUNDS` rounds of `LARP_OCC_REPS` calls, median card time a call).
///
/// The input buffer: the pattern, the vertex buffer at 4 MB (root view `LARP_RD_VIEW`, default
/// 3), the record buffer at 8 MB named by list dword `LARP_RD_LIST` (`BYTES_IN_HEAP`), every other
/// list dword 0..256 naming its own 4 KB of the pattern in the heap view; user data zero but
/// `LARP_RD_UD` (`dword=value,..`: the table's list base, 32 x the list dword of entry 0).
/// `LARP_RD_MESH`, `LARP_RD_PIXEL` (containers), `LARP_RD_RECORDS`, `LARP_RD_BLOB` (dumps),
/// `LARP_RD_GROUPS` (default 8192: groups a draw at most, R = that / runs).
/// `cargo test -p larp-shader --lib occ_mesh_title_split -- --ignored --nocapture --test-threads=1`.
#[test]
#[ignore = "a title mesh program and its census dumps named by LARP_RD_*: run by hand on the device"]
fn occ_mesh_title_split() {
    use super::mesh_repack::{parse_title, split_padded, split_title, title_triangles, write_title, TitleMeshlets, REPACK_MAX};
    use super::xcost::{F16_BITS, MESH_OFF, MeshOverride, Override, RepackOverride, REPACK_OFF, REPACK_ON, SpecOverride, SplitPlant};
    use std::collections::BTreeMap;
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let need = |k: &str| env(k).unwrap_or_else(|| panic!("{k} is needed"));
    let (mesh, pixel) = (need("LARP_RD_MESH"), need("LARP_RD_PIXEL"));
    // LARP_RD_RECORDS=- (the wave split of a program that reads no meshlet record table, e.g.
    // 56a8: its data is the dumped view alone): a stand-in record of 3 vertices / 1 primitive so
    // the record forms still build; only A, S, L and Q are judged then.
    let raw = env("LARP_RD_RECORDS").as_deref() == Some("-");
    let records = if raw {
        write_title(&TitleMeshlets { flags: 0, records: vec![super::mesh_repack::TitleRecord { hi: 0, w2: 0, w3: 0, refs: vec![0, 1, 2], prims: vec![1 << 7 | 2 << 14] }] })
    } else {
        std::fs::read(need("LARP_RD_RECORDS")).expect("records dump")
    };
    let blob = std::fs::read(need("LARP_RD_BLOB")).expect("vertex dump");
    let list: u32 = need("LARP_RD_LIST").parse().expect("list dword");
    let view: u8 = env("LARP_RD_VIEW").map_or(3, |s| s.parse().expect("view slot"));
    let mut ud: Vec<(u32, u32)> = env("LARP_RD_UD")
        .map(|s| s.split(',').filter(|x| !x.is_empty()).map(|x| { let (k, v) = x.split_once('=').expect("dword=value"); (k.parse().unwrap(), v.parse().unwrap()) }).collect())
        .unwrap_or_default();
    let most: u32 = env("LARP_RD_GROUPS").map_or(8192, |s| s.parse().expect("groups"));
    let size: u32 = env("LARP_OCC_SIZE").map_or(512, |s| s.parse().expect("size"));
    let reps: u32 = env("LARP_OCC_REPS").map_or(16, |s| s.parse().expect("reps"));
    let rounds: u32 = env("LARP_OCC_ROUNDS").map_or(5, |s| s.parse().expect("rounds"));
    let title = parse_title(&records).expect("the record buffer is not the decoded layout");
    let split = split_title(&title, REPACK_MAX as usize, REPACK_MAX as usize);
    assert_eq!(title_triangles(&split), title_triangles(&title), "the split changed the triangle list (CPU)");
    // the plant: the first split run's first vertex names its second vertex's global index
    let mut planted = split.clone();
    let pr = planted.records.iter().position(|r| r.refs.len() > 1 && r.refs[0] != r.refs[1]).expect("a run with two vertices");
    planted.records[pr].refs[0] = planted.records[pr].refs[1];
    // LARP_RD_ROOT_CONSTS = "<title root slot>=<v0>,<v1>,..": the census's root constants, put at
    // the console user-data dwords the translation maps them to (`HostShader::user_data`).
    if let Some(rc) = env("LARP_RD_ROOT_CONSTS") {
        let ms = {
            let _o = Override::set(F16_BITS, false, 0);
            translate_as_launched(&mesh).expect("translates")
        };
        let (slot, vals) = rc.split_once('=').expect("slot=values");
        let slot: u8 = slot.parse().expect("slot");
        let vals: Vec<u32> = vals.split(',').filter(|x| !x.is_empty()).map(|x| x.parse().expect("value")).collect();
        for u in &ms.user_data {
            if u.slot == slot && u.root == crate::native::RootType::Constants {
                if let Some(&v) = vals.get(u.dword as usize) {
                    ud.push((u.index, v));
                }
            }
        }
        println!("user data from root {slot} constants {vals:?}: {ud:?} (program's map {:?})",
            ms.user_data.iter().map(|u| (u.index, u.slot, u.dword)).collect::<Vec<_>>());
    }
    // GPU-RECOMPILE-3 route 1, the split form: every record cut into exactly K in-order runs
    // (degenerate padding), K mesh groups per console group through the amplification stage.
    // An instance-packed draw (user dword 13 bits 29..31 = s > 0): the records are not cut; the
    // split form lowers s by d (K = 2^d sub-groups of 2^(s-d) instances each), the least d that
    // brings every record's 2^(s-d) instances within 64/64 (d <= 2).
    // LARP_RD_FORM=wave: the wave split (`translate_split64_wave`): records as they are, K = 2,
    // sub-group j = console wave j (programs whose record is not group mod count, e.g. 56a8).
    let wave = env("LARP_RD_FORM").as_deref() == Some("wave");
    // LARP_RD_FORM=loop: route 2 alone (`translate_mesh_loop`): the program's own form (128/128,
    // its own groups, records as they are) with the mesh loop forced; S = L = that form, Q = its
    // planted form (MESH_PLANTED). The form of the loop-only family (56a8 / 0a2e).
    let loop_only = env("LARP_RD_FORM").as_deref() == Some("loop");
    // LARP_RD_FORM=switches: a translator switch set (LARP_EQUIV_SWITCHES, `equiv_tests::switch_set`,
    // the GPU-RECOMPILE-2 arms) on the program's own form: S = L = the set, Q = the set planted
    // (`SPEC_PLANT`); the mesh plants that synthetic data never reaches (run2g: terrain-b / livery
    // 'not caught on 4 seeds') are looked for on the title's data.
    let switches = (env("LARP_RD_FORM").as_deref() == Some("switches")).then(|| {
        let t = env("LARP_EQUIV_SWITCHES").expect("LARP_RD_FORM=switches needs LARP_EQUIV_SWITCHES");
        (t.clone(), super::equiv_tests::switch_set(&t))
    });
    let loop_only = loop_only || switches.is_some();
    let shift = if wave || loop_only { 0 } else { ud.iter().find(|u| u.0 == super::lower::SPLIT_SHIFT_INDEX).map_or(0, |u| u.1 >> 29) };
    // The game's plan (larp-gpu mesh_repack::split_plan): d = 1 with s >= 2 and the half group
    // within 64/64, the only exact shift form. LARP_RD_SHIFT_D = d forces another d as a
    // must-fail twin (s = 1, or d = 2: the forms behind the black/white skin): its S and L must
    // DIFFER from A, judged inverted.
    let forced_d: Option<u32> = env("LARP_RD_SHIFT_D").map(|v| v.parse().expect("LARP_RD_SHIFT_D"));
    let shift_d = if shift == 0 {
        0
    } else if let Some(d) = forced_d {
        assert!((1..=shift).contains(&d), "LARP_RD_SHIFT_D {d} outside 1..={shift}");
        println!("LARP_RD_SHIFT_D={d}: a form the game never runs (must-fail twin): S and L must DIFFER");
        d
    } else {
        assert!(
            shift >= 2 && title.records.iter().all(|r| (r.refs.len() << (shift - 1)) <= 64 && (r.prims.len() << (shift - 1)) <= 64),
            "instance-packed at s {shift}: the game keeps the program's own form here (no exact shift form)"
        );
        1
    };
    let (padded, k) = if loop_only {
        (title.clone(), 1usize)
    } else if wave {
        (title.clone(), 2usize)
    } else if shift == 0 {
        split_padded(&title, REPACK_MAX as usize, REPACK_MAX as usize, 4).expect("a record needs more than 4 runs: the split form refuses this draw")
    } else {
        (title.clone(), 1usize << shift_d)
    };
    println!("instance shift s {shift}: split form {}", if loop_only { "route 2 alone: the program's own form with the mesh loop forced (S = L; Q its plant)".to_owned() } else if wave { "the wave split (K 2, records as they are; L = S, no loop)".to_owned() } else if shift == 0 { "cuts the records".to_owned() } else { format!("lowers s by {shift_d} (K {k}), records as they are") });
    let (n, ns) = (title.records.len() as u32, split.records.len() as u32);
    let np = padded.records.len() as u32;
    let copies = (most / ns.max(np)).max(1);
    // the mesh groups the split forms' tap holds: K per console group (the cut: K x n padded
    // records, np = K n; the instance shift: K = 2^d sub-groups of the n records; the wave split:
    // the tap keeps console numbering, one group each; loop-only: the console's own groups)
    let split_groups = if loop_only || wave { n * copies } else if shift_d > 0 { k as u32 * n * copies } else { np * copies };
    println!("split form: K {k}, padded records {np} (= K x {n}), padding runs {}", np.saturating_sub(ns));
    let fits = |m: &TitleMeshlets| m.records.iter().filter(|r| r.refs.len() <= 64 && r.prims.len() <= 64).count();
    // RECOMPILE-REVIEW-1: whether the split's records are the title's own bytes (K = 1 cases): then
    // C (64/64 on split records) and K (64/64 on title records) are the same work, timed apart.
    println!("split records byte-identical to the title's: {}", write_title(&split) == write_title(&title));
    println!(
        "title records {n} ({} fit 64/64; vertices {}, primitives {}); split runs {ns} (all fit: {}; vertices {}); copies {copies}: groups A {} / split {}",
        fits(&title), title.records.iter().map(|r| r.refs.len()).sum::<usize>(), title.records.iter().map(|r| r.prims.len()).sum::<usize>(),
        fits(&split) == split.records.len(), split.records.iter().map(|r| r.refs.len()).sum::<usize>(), n * copies, ns * copies
    );
    const TAP_SLOT: u32 = HEAP - 10;
    const BLOB_AT: u64 = 4 << 20;
    const REC_AT: u64 = 8 << 20;
    let host = Host::new().expect("device");
    launch_waves(&host);
    let tap_before = super::xcost::TAP.replace(Some(TAP_SLOT));
    let made = |decl64: bool, groups: u32, tag: &str| -> Job {
        let _o = Override::set(F16_BITS, false, 0);
        let _s = SpecOverride::set(0);
        let _r = (RepackOverride::set(if decl64 { REPACK_ON } else { REPACK_OFF }), MeshOverride::set(MESH_OFF));
        job(&host, &format!("rd-{tag}-{} ms {mesh} {pixel}", if decl64 { "decl64" } else { "off" }), groups).expect("job")
    };
    let code = |decl64: bool| {
        let _o = Override::set(F16_BITS, false, 0);
        let _r = RepackOverride::set(if decl64 { REPACK_ON } else { REPACK_OFF });
        translate_as_launched(&mesh).expect("translates").dxil
    };
    assert_ne!(code(false), code(true), "the 64/64 variant equals the program: route 1 does not fire on it");
    // The split form's job: amplification stage K over `as_groups` console groups, the split
    // translation (`loop_`: split-loop; `plant`: the translation drops j, every sub-group reads
    // sub-record 0: must be caught).
    let split_job = |loop_: bool, plant: bool, as_groups: u32| -> Job {
        let _o = Override::set(F16_BITS, false, 0);
        let _s = SpecOverride::set(0);
        let _m = MeshOverride::set(MESH_OFF);
        let _p = SplitPlant::set(plant);
        super::shader::set_view_heap_limit(HEAP - 1);
        super::shader::set_view_title_limit(TITLE_LIMIT);
        let bytes = std::fs::read(&mesh).expect("mesh container");
        let ms = if wave { super::translate_split64_wave(&bytes) } else if shift_d == 0 { super::translate_split64(&bytes, loop_) } else { super::translate_split64_shift(&bytes, loop_, shift_d) }
            .unwrap_or_else(|e| panic!("the split form does not translate: {e}"));
        let ps = if pixel == "-" { host::stub_ps() } else { translate_as_launched(&pixel).expect("pixel translates") };
        let amp = super::split_amplification(k as u32).expect("K 1..4");
        let (root, pso) = host.mesh_pipeline_amp(amp, &ms, &ps).expect("split pipeline");
        let views = root_views(&[&ms, &ps]);
        let stages = vec![ms.user_data_dwords().max(1), ps.user_data_dwords().max(1)];
        let (targets, dsv) = host::targets(&ps.dxil).expect("targets");
        let label = format!("rd-{}-split{}{} {mesh}", if plant { "Q" } else if loop_ { "L" } else { "S" }, if loop_ { "-loop" } else { "" }, if plant { "-planted" } else { "" });
        Job { label, root, pso, compute: false, stages, views, targets, dsv, call: Call::Mesh(as_groups), words: Vec::new(), ticks: Vec::new() }
    };
    // Route 2 alone: the program's own translation with the loop forced (the game's entry,
    // `translate_mesh_loop`), no amplification stage; `plant`: its planted form.
    let loop_job = |plant: bool, groups: u32| -> Job {
        if let Some((name, set)) = &switches {
            let bits = if plant { set.3 | super::xcost::SPEC_PLANT } else { set.3 };
            let _o = Override::set(set.0, set.1, set.2);
            let _s = SpecOverride::set(bits);
            let _r = (RepackOverride::set(REPACK_OFF), MeshOverride::set(MESH_OFF));
            let line = format!("rd-{}-sw:{name}{} ms {mesh} {pixel}", if plant { "Q" } else { "S" }, if plant { "-planted" } else { "" });
            return job(&host, &line, groups).expect("switched job");
        }
        let _o = Override::set(F16_BITS, false, 0);
        let _s = SpecOverride::set(0);
        super::shader::set_view_heap_limit(HEAP - 1);
        super::shader::set_view_title_limit(TITLE_LIMIT);
        let bytes = std::fs::read(&mesh).expect("mesh container");
        let ms = super::translate_mesh_loop(&bytes, plant).unwrap_or_else(|e| panic!("the loop form does not translate: {e}"));
        let own = super::translate(&bytes).expect("translates");
        assert_ne!(ms.dxil, own.dxil, "the loop pass left the program: route 2 alone does not fire on it");
        let ps = if pixel == "-" { host::stub_ps() } else { translate_as_launched(&pixel).expect("pixel translates") };
        let (root, pso) = host.mesh_pipeline(&ms, &ps).expect("loop pipeline");
        let views = root_views(&[&ms, &ps]);
        let stages = vec![ms.user_data_dwords().max(1), ps.user_data_dwords().max(1)];
        let (targets, dsv) = host::targets(&ps.dxil).expect("targets");
        let label = format!("rd-{}-meshloop{} {mesh}", if plant { "Q" } else { "S" }, if plant { "-planted" } else { "" });
        Job { label, root, pso, compute: false, stages, views, targets, dsv, call: Call::Mesh(groups), words: Vec::new(), ticks: Vec::new() }
    };
    /// (global vertex -> its 60 output dwords, triangles in order, lanes that wrote a vertex /
    /// a primitive, lanes past their record's counts that wrote, global vertices written twice
    /// differently, lanes within the counts that wrote nothing)
    struct Canon {
        /// (instance = group / records, global vertex) -> its outputs: a vertex is the same only
        /// within one instance (the instance's transform differs).
        verts: BTreeMap<(u32, u32), Vec<u32>>,
        tris: Vec<[u32; 4]>,
        wrote: (u64, u64),
        stray: u64,
        clash: u64,
        missing: u64,
        values: u64,
    }
    let canon = |tap: &[u32], m: &TitleMeshlets, groups: u32| -> Canon {
        let mut c = Canon { verts: BTreeMap::new(), tris: Vec::new(), wrote: (0, 0), stray: 0, clash: 0, missing: 0, values: 0 };
        let n = m.records.len() as u32;
        for g in 0..groups {
            let r = &m.records[(g % n) as usize];
            for t in 0..128usize {
                let at = (g as usize * 128 + t) * 64;
                let (v, p) = (&tap[at..at + 60], &tap[at + 60..at + 64]);
                let (wv, wp) = (v.iter().any(|&x| x != SENTINEL), p.iter().any(|&x| x != SENTINEL));
                c.values += v.iter().filter(|&&x| x != SENTINEL && x != 0).count() as u64;
                if t < r.refs.len() {
                    if wv {
                        c.wrote.0 += 1;
                        let e = c.verts.entry((g / n, u32::from(r.refs[t]))).or_insert_with(|| v.to_vec());
                        c.clash += u64::from(e.as_slice() != v);
                    } else {
                        c.missing += 1;
                    }
                } else {
                    c.stray += u64::from(wv);
                }
                if t < r.prims.len() {
                    if wp {
                        c.wrote.1 += 1;
                        let g = |x: u32| r.refs.get(x as usize).map_or(u32::MAX, |&y| u32::from(y));
                        c.tris.push([p[0].wrapping_sub(t as u32), g(p[1]), g(p[2]), g(p[3])]);
                    } else {
                        c.missing += 1;
                    }
                } else {
                    c.stray += u64::from(wp);
                }
            }
        }
        c
    };
    let mut bad: Vec<String> = Vec::new();
    // SAFETY: see `Bench`.
    unsafe {
        // LARP_RD_FILL: "zero" (inputs zero but the dumps), a seed number (`Bench::fill`, with
        // LARP_OCC_MAGIC markers from MAGIC_FROM on), default the pattern of seed 0.
        let fill = env("LARP_RD_FILL");
        let mut b = Bench::new(&host, fill.is_none());
        match fill.as_deref() {
            None | Some("zero") => {}
            Some(s) => b.fill(s.parse().expect("LARP_RD_FILL seed")),
        }
        b.ud_set = ud.clone();
        b.root_at = vec![(view, BLOB_AT)];
        b.overlay(BLOB_AT, &blob);
        // LARP_RD_POKE = "<list dword>@<byte offset>=<value>[;..]": a load the program makes past
        // the 16 MB input (a6a6's instance total: table root 0 entry 86 at byte
        // (ud13 & 0x7ffffff) * 4 = ~41 MB; the translation clamps a wrapped offset, so the input
        // cannot be reached by a base) reads 0 and draws nothing. That list dword gets a heap
        // slot of its own: a raw view of an upload buffer holding the value at that byte. "<value>"
        // may be "all" (groups << s, in bits 15..31 as the program reads it: `>> 15`) or "cut"
        // (5 less: the last group partial, the clamp exercised).
        const POKE_SLOT: u32 = 999_900;
        // (list dword, list word, the buffer)
        let mut pokes: Vec<(u32, u32, ID3D12Resource)> = Vec::new();
        for (pi, p) in env("LARP_RD_POKE").unwrap_or_default().split(';').filter(|x| !x.is_empty()).enumerate() {
            let (at, v) = p.split_once('=').expect("dword@offset=value");
            let (d, off) = at.split_once('@').expect("dword@offset");
            let (d, off): (u32, u64) = (d.parse().expect("list dword"), off.parse().expect("byte offset"));
            let total = u64::from(n * copies) << shift;
            let v: u32 = match v {
                "all" => (total.min(0x1ffff) << 15) as u32,
                "cut" => (total.saturating_sub(5).min(0x1ffff) << 15) as u32,
                x => x.parse().expect("value"),
            };
            let size = (off + 16).next_multiple_of(1 << 16);
            let up = buffer(&b.device, size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false).unwrap();
            let mut q = std::ptr::null_mut();
            up.Map(0, None, Some(&mut q)).unwrap();
            std::ptr::write_bytes(q.cast::<u8>(), 0, size as usize);
            q.cast::<u8>().add(off as usize).cast::<u32>().write_unaligned(v);
            up.Unmap(0, None);
            let slot = POKE_SLOT + pi as u32;
            // The translation reads a heap-slot list word's base from the shifts view (t253, the
            // input at byte 0) at byte 4 x slot: 0 there, so the program's byte offset is the one
            // it computes (t3 read the pattern there, every group's instance end was garbage and
            // every group came out dead: one culled primitive, no vertex).
            b.overlay(u64::from(slot) * 4, &0u32.to_le_bytes());
            let step = b.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = b.heap.GetCPUDescriptorHandleForHeapStart();
            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: (size / 4) as u32, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
                },
            };
            b.device.CreateShaderResourceView(&up, Some(&raw), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot as usize * step });
            println!("poke: list dword {d} = heap slot {slot}: a {size}-byte view with {v:#x} (>> 15 = {}) at byte {off}", v >> 15);
            pokes.push((d, slot, up));
        }
        let mut words = Vec::with_capacity(256 * 4);
        for i in 0..256u32 {
            let w = if i == list {
                0x8000_0000 | (REC_AT >> 4) as u32
            } else if let Some(p) = pokes.iter().find(|p| p.0 == i) {
                p.1
            } else {
                0x8000_0000 | ((2 << 20) + 4096 * i) >> 4
            };
            words.extend_from_slice(&w.to_le_bytes());
        }
        b.overlay(0, &words);
        let kit = GraphicsKit::new(&b, size, (n * copies).max(ns * copies).max(split_groups), TAP_SLOT);
        // (name, form: 0 own 128/128, 1 own 64/64, 2 split, 3 split-loop, 4 split with j dropped,
        // fed records, claimed records, mesh groups the canon reads)
        let forms: [(&str, u8, &TitleMeshlets, &TitleMeshlets, u32); 9] = [
            ("A off, title records", 0, &title, &title, n * copies),
            ("B off, split records", 0, &split, &split, ns * copies),
            ("C 64/64, split records (route 1)", 1, &split, &split, ns * copies),
            ("P 64/64, split records, one index planted wrong", 1, &planted, &split, ns * copies),
            ("S split form: AS-K + 64-thread program, padded records (route 1)", 2, &padded, &padded, split_groups),
            ("L split-loop form: S + MESH_LOOP 2 x 32 (routes 1+2)", 3, &padded, &padded, split_groups),
            ("Q split form, translation planted (sub-group j dropped)", 4, &padded, &padded, split_groups),
            // RECOMPILE-REVIEW-1 (LARP_MESH_REPACK_K1): the 64/64 declaration on the title's records
            // as they are, the title's groups. Exact where every record is within 64/64 (the game
            // takes it only then); where a record is over 64 it is the must-fail twin (judged below)
            ("K 64/64 on the title records (LARP_MESH_REPACK_K1)", 1, &title, &title, n * copies),
            // RECOMPILE-REVIEW-1 order control: C again, timed last (after the amplification forms):
            // where C and K are the same work (split == title), C2 tells whether K's time is the
            // form's or its place in the run. Not judged for geometry.
            ("2 C again, timed last (order control)", 1, &split, &split, ns * copies),
        ];
        let mut got: Vec<(Canon, Drawn, f64)> = Vec::new();
        // Every form's record bytes at one length (GPU-RECOMPILE-3 x7): a program that reads
        // past the records (0a2e does, with the harness's root data) would else read what the
        // form before left there, and differ from itself.
        let longest = forms.iter().map(|f| write_title(f.2).len()).max().unwrap_or(0);
        // DRAW-TIME-1: K on a record over 64 writes past its declared output (undefined on the
        // host). A whole-draw run does not need that twin (P and Q are its must-fail controls): A is
        // drawn in its place, and K is not judged.
        let over = title.records.iter().any(|r| r.refs.len() > REPACK_MAX as usize || r.prims.len() > REPACK_MAX as usize);
        let no_k = over && env("LARP_RD_WHOLE").is_some();
        for (at, (name, form, fed, claimed, groups)) in forms.into_iter().enumerate() {
            let (name, form) = if at == 7 && no_k { ("K left out (records over 64): A drawn in its place", 0) } else { (name, form) };
            let mut bytes = write_title(fed);
            bytes.resize(longest, 0);
            b.overlay(REC_AT, &bytes);
            let j = match form {
                0 | 1 => made(form == 1, groups, &name[..1]),
                _ if loop_only => loop_job(form == 4, n * copies),
                _ => split_job(form == 3, form == 4, n * copies),
            };
            let first = kit.draw(&b, &j, 0);
            let again = kit.draw(&b, &j, 0);
            if first.tap != again.tap {
                bad.push(format!("{name}: the tap differs between two draws (a race): not comparable"));
            }
            let mut us: Vec<f64> = (0..rounds.max(1)).map(|_| kit.draw(&b, &j, reps.max(1)).us.unwrap()).collect();
            us.sort_by(f64::total_cmp);
            let med = us[us.len() / 2];
            let c = canon(&first.tap, claimed, groups);
            println!(
                "{name}: groups {groups}, lanes wrote {} vertices / {} primitives, {} (instance, global vertex) pairs, {} triangles, nonzero values {}, past-count writes {}, vertices written twice differently {}, lanes that wrote nothing {}; stats (lanes, prims, clip in, clip out, pixels) {:?}; card {med:.2} us a call (min {:.2}, {} rounds x {reps})",
                c.wrote.0, c.wrote.1, c.verts.len(), c.tris.len(), c.values, c.stray, c.clash, c.missing, first.stats, us[0], us.len()
            );
            got.push((c, first, med));
        }
        // The verdict: the GEOMETRY each form draws, independent of how lanes and groups map to
        // records (it holds for instance-packed groups and any record selection): in group order,
        // each written primitive as the three output-hashes of the vertices its local indices name
        // in its own group, zero-area ones (three equal vertices) left out. Equal in order = the
        // same triangles with the same vertex outputs, in the same order.
        struct Geo {
            tris: Vec<[u64; 3]>,
            /// primitives naming a vertex its group did not write
            dangling: u64,
            /// primitives written (any), degenerate left out
            degenerate: u64,
            /// primitives whose three indices are one vertex: they cannot cover a pixel whatever
            /// the vertex holds (a dead group's culled primitive, indices 0, 0, 0, IR fe66
            /// %15858-%15874); counted apart, not judged (a split form adds one per dead sub-group)
            collapsed: u64,
        }
        let geometry = |tap: &[u32], groups: u32| -> Geo {
            let mut g = Geo { tris: Vec::new(), dangling: 0, degenerate: 0, collapsed: 0 };
            let hv = |at: usize| -> Option<u64> {
                let v = &tap[at..at + 60];
                if v.iter().all(|&x| x == SENTINEL) {
                    return None;
                }
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for &x in v {
                    h = (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3);
                }
                Some(h)
            };
            for grp in 0..groups as usize {
                for t in 0..128usize {
                    let at = (grp * 128 + t) * 64;
                    let p = &tap[at + 60..at + 64];
                    if p.iter().all(|&x| x == SENTINEL) {
                        continue;
                    }
                    if p[1] == p[2] && p[2] == p[3] {
                        g.collapsed += 1;
                        continue;
                    }
                    let c = [p[1], p[2], p[3]].map(|i| if i < 128 { hv((grp * 128 + i as usize) * 64) } else { None });
                    match c {
                        [Some(x), Some(y), Some(z)] => {
                            if x == y && y == z {
                                g.degenerate += 1;
                            } else {
                                g.tris.push([x, y, z]);
                            }
                        }
                        _ => g.dangling += 1,
                    }
                }
            }
            g
        };
        let geos: Vec<Geo> = got.iter().zip(&forms).map(|((_, d, _), f)| geometry(&d.tap, f.4)).collect();
        let a = &got[0].0;
        let ga = &geos[0];
        println!("A geometry: {} covering triangles, {} zero-area, {} naming an unwritten vertex, {} with one index three times", ga.tris.len(), ga.degenerate, ga.dangling, ga.collapsed);
        if ga.tris.is_empty() || a.values == 0 {
            bad.push(format!("A drew {} covering triangles ({} nonzero output values): NOT EXERCISED", ga.tris.len(), a.values));
        }
        if a.clash != 0 {
            println!("A: {} (instance, vertex) pairs written twice differently (record canon; informative: instance-packed groups break its assumption)", a.clash);
        }
        let want_v = u64::from(copies) * title.records.iter().map(|r| r.refs.len() as u64).sum::<u64>();
        if a.wrote.0 != want_v || a.missing != 0 || a.stray != 0 {
            println!("A (record canon, informative): {} vertex lanes wrote, one record a group says {want_v}; {} missing, {} past the counts: groups are not one record each here", a.wrote.0, a.missing, a.stray);
        }
        let first_diff = |x: &Geo| ga.tris.iter().zip(&x.tris).position(|(p, q)| p != q).unwrap_or(ga.tris.len().min(x.tris.len()));
        // C (the 64/64 declaration on cut records) is a probe of the record cut: the shift form
        // cuts no record, so for it C is informative only (printed, not judged)
        let judged: &[(usize, &str)] = if raw || loop_only {
            &[(4, "S"), (5, "L")]
        } else if shift_d > 0 {
            &[(1, "B"), (4, "S"), (5, "L")]
        } else {
            &[(1, "B"), (2, "C"), (4, "S"), (5, "L")]
        };
        if raw {
            println!("LARP_RD_RECORDS=-: B, C and P run on a stand-in record and are not judged");
        }
        if let Some((name, set)) = &switches {
            // the switched and planted forms must differ from off in the code, or there is no event
            let tr = |bits: u32| {
                let _o = Override::set(set.0, set.1, set.2);
                let _s = SpecOverride::set(bits);
                let _r = (RepackOverride::set(REPACK_OFF), MeshOverride::set(MESH_OFF));
                translate_as_launched(&mesh).expect("translates").dxil
            };
            let (on, pl) = (tr(set.3), tr(set.3 | super::xcost::SPEC_PLANT));
            println!("LARP_RD_FORM=switches {name}: S = L = the switched form, Q its plant; mesh code changed by the set {}, plant differs from the set {}", on != code(false), pl != on);
            if on == code(false) {
                println!("{name}: the set does not change this mesh program: NO EVENT (not a pass)");
            }
            if pl == on {
                bad.push(format!("{name}: the plant leaves the mesh code as the set makes it: must-fail NOT SHOWN"));
            }
        } else if loop_only {
            println!("LARP_RD_FORM=loop: S = L = the loop-only form (route 2 alone), Q its plant; B, C and P (record cuts) are not this form and are not judged");
        }
        for &(k, name) in judged {
            let gx = &geos[k];
            let same = gx.tris == ga.tris;
            println!("{name} vs A: GEOMETRY {} ({} vs {} covering triangles, first difference at {}; zero-area {} vs {}, dangling {} vs {}, one-index {} vs {}); record canon: vertex map {}, clashes {}; card {:.2} vs {:.2} us = {:.3}x",
                if same { "EQUAL" } else { "DIFFERS" }, gx.tris.len(), ga.tris.len(), first_diff(gx), gx.degenerate, ga.degenerate, gx.dangling, ga.dangling, gx.collapsed, ga.collapsed,
                if got[k].0.verts == a.verts { "equal" } else { "differs" }, got[k].0.clash, got[k].2, got[0].2, got[0].2 / got[k].2);
            let exact = same && gx.dangling == ga.dangling;
            if forced_d.is_some() && shift > 0 && (name == "S" || name == "L") {
                if exact {
                    bad.push(format!("{name}: the forced form came out exact: the must-fail twin cannot fail here"));
                } else {
                    println!("{name}: must-fail twin CAUGHT (the forced form differs)");
                }
            } else if !exact {
                bad.push(format!("{name}: geometry not exact on the title's data"));
            }
            let pix = got[0].1.pictures.iter().zip(&got[k].1.pictures).map(|(p, q)| p.iter().zip(q).filter(|(u, v)| u != v).count()).sum::<usize>();
            println!("{name} vs A: target bytes differing {pix} (pixels ran: A {}, {name} {})", got[0].1.stats[4], got[k].1.stats[4]);
        }
        let plants: &[(usize, &str)] = if raw || loop_only { &[(6, "Q (split translation planted: j dropped)")] } else { &[(3, "P (planted run index)"), (6, "Q (split translation planted: j dropped)")] };
        for &(k, name) in plants {
            // RECOMPILE-REVIEW-1: Q drops sub-group j of a cut record; where the cut is K = 1 (every
            // title record is one run: ns == n, e.g. df4b 250075db00, 1 record 19/18) there is no
            // sub-group to drop, so Q is not applicable there (said, not counted as caught).
            if k == 6 && ns == n {
                println!("{name} vs A: NOT APPLICABLE (the cut is K = 1: {ns} runs for {n} records, no sub-group to drop)");
                continue;
            }
            let caught = geos[k].tris != ga.tris;
            println!("{name} vs A: {} (geometry {}, first difference at {})", if caught { "CAUGHT" } else { "NOT CAUGHT" }, if caught { "differs" } else { "equal" }, first_diff(&geos[k]));
            if !caught {
                bad.push(format!("{name} was not caught: the comparison cannot fail"));
            }
        }
        // RECOMPILE-REVIEW-1 (LARP_MESH_REPACK_K1): K = the 64/64 declaration on the title's own
        // records and groups. Every record within 64/64 (the only buffers the game gives it): K
        // must EQUAL A. A record over 64: the twin the game never runs, K must DIFFER (CAUGHT), or
        // the comparison could not tell the declaration's cut. Not judged for the shift form
        // (instance-packed groups: a record within 64/64 does not bound the group) nor for raw /
        // loop-only runs (stand-in records).
        if !(raw || loop_only || shift_d > 0 || switches.is_some() || no_k) {
            let fit = title.records.iter().all(|r| r.refs.len() <= REPACK_MAX as usize && r.prims.len() <= REPACK_MAX as usize);
            let gk = &geos[7];
            let same = gk.tris == ga.tris && gk.dangling == ga.dangling;
            println!(
                "K vs A (LARP_MESH_REPACK_K1, records {} 64/64): GEOMETRY {} ({} vs {} covering triangles, first difference at {}); card {:.2} vs {:.2} us = {:.3}x; B -> C (same records, same groups) {:.2} -> {:.2} us = {:.3}x",
                if fit { "within" } else { "over" },
                if same { "EQUAL" } else { "DIFFERS" },
                gk.tris.len(), ga.tris.len(), first_diff(gk), got[7].2, got[0].2, got[0].2 / got[7].2, got[1].2, got[2].2, got[1].2 / got[2].2
            );
            match (fit, same) {
                (true, false) => bad.push("K: the 64/64 declaration on records within 64/64 is not exact".to_string()),
                (false, true) => bad.push("K: the 64/64 declaration on a record over 64 came out equal: the must-fail twin cannot fail here".to_string()),
                (false, false) => println!("K: must-fail twin CAUGHT (a record over 64: the 64/64 declaration differs)"),
                (true, true) => {}
            }
        }
        println!(
            "ORDER CONTROL card us a call: C (3rd) {:.2} | K (8th) {:.2} | C again (9th) {:.2}: C again / C = {:.3}",
            got[2].2, got[7].2, got[8].2, got[8].2 / got[2].2
        );
        println!("TIMING card us a call: A {:.2} | C(probe 64/64 on split records) {:.2} | S split {:.2} ({:.3}x) | L split-loop {:.2} ({:.3}x)",
            got[0].2, got[2].2, got[4].2, got[0].2 / got[4].2, got[5].2, got[0].2 / got[5].2);
        // DRAW-TIME-1 (`LARP_RD_WHOLE=<world list dword>,<view list dword>@<byte>`): the whole draw,
        // mesh and pixel work, without the tap's stores (they are most of the times above). The
        // two matrices the position is made with are set so the mesh covers a part of the target
        // (`LARP_RD_COVER`, default 0.9 of its width), and the forms are drawn in turn: T the
        // launch's own translation, A without the mesh loop, S and L the split forms with the
        // launch's switches. Pictures first: each must be T's byte for byte, the plant's must not.
        if let Some(at) = env("LARP_RD_WHOLE").filter(|_| !(raw || loop_only || shift_d > 0)) {
            let (w, v) = at.split_once(',').expect("world,view@byte");
            let (v, off) = v.split_once('@').expect("view@byte");
            let place = |i: &str| (2u64 << 20) + 4096 * i.parse::<u64>().expect("list dword");
            let (world_at, view_at) = (place(w), place(v) + off.parse::<u64>().expect("byte"));
            // four rows: scale on x, y, z and a place
            let rows = |s: [f32; 3], t: [f32; 3]| -> Vec<u8> {
                [[s[0], 0., 0., 0.], [0., s[1], 0., 0.], [0., 0., s[2], 0.], [t[0], t[1], t[2], 1.]].iter().flatten().flat_map(|x: &f32| x.to_le_bytes()).collect()
            };
            // `LARP_RD_BONES=<user dword>,<entry>`: the table of that user dword moved to list dword
            // 100 (both tables start at 0 else, and the bones were read from the meshlet records),
            // and its entry, the bone matrices (three rows of four), all identity at 12 MB.
            if let Some(v) = env("LARP_RD_BONES") {
                let (dword, entry) = v.split_once(',').expect("user dword,entry");
                let entry: u64 = entry.parse().expect("entry");
                assert!(entry < 156, "the moved table ends at list dword 256");
                const BONES_AT: u64 = 12 << 20;
                b.ud_set.push((dword.parse().expect("user dword"), 100 * 32));
                b.overlay(4 * (100 + entry), &(0x8000_0000u32 | (BONES_AT >> 4) as u32).to_le_bytes());
                let one = [1.0f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.];
                b.overlay(BONES_AT, &one.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>().repeat(8192));
                // the first bone's number and the byte after it (list dword 0, bytes 48..56)
                b.overlay(place("0") + 48, &[0; 8]);
            }
            let feed = |m: &TitleMeshlets| {
                let mut bytes = write_title(m);
                bytes.resize(longest, 0);
                b.overlay(REC_AT, &bytes);
            };
            b.overlay(world_at, &rows([1.0; 3], [0.0; 3]));
            b.overlay(view_at, &rows([1.0; 3], [0.0; 3]));
            feed(&title);
            let seen = kit.draw(&b, &made(false, n, "fit"), 0);
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for lane in seen.tap.chunks_exact(64).take(n as usize * 128).filter(|l| l[..60].iter().any(|&x| x != SENTINEL)) {
                for i in 0..3 {
                    let x = f32::from_bits(lane[i]);
                    if x.is_finite() {
                        (lo[i], hi[i]) = (lo[i].min(x), hi[i].max(x));
                    }
                }
            }
            println!("whole draw: the mesh spans {lo:?} to {hi:?}");
            let cover: f32 = env("LARP_RD_COVER").map_or(0.9, |c| c.parse().expect("LARP_RD_COVER"));
            let wide = (0..3).map(|i| hi[i] - lo[i]).fold(0.0f32, f32::max).max(1e-6);
            let s = [2.0 * cover / wide, 2.0 * cover / wide, 0.8 / wide];
            let t = [0, 1, 2].map(|i| -(lo[i] + hi[i]) / 2.0 * s[i] + if i == 2 { 0.5 } else { 0.0 });
            b.overlay(view_at, &rows(s, t));
            super::xcost::TAP.set(None);
            let split_now = |loop_: bool, plant: bool| -> Job {
                let _p = SplitPlant::set(plant);
                super::shader::set_view_heap_limit(HEAP - 1);
                super::shader::set_view_title_limit(TITLE_LIMIT);
                let bytes = std::fs::read(&mesh).expect("mesh container");
                let ms = super::translate_split64(&bytes, loop_).unwrap_or_else(|e| panic!("the split form does not translate: {e}"));
                let ps = if pixel == "-" { host::stub_ps() } else { translate_as_launched(&pixel).expect("pixel translates") };
                let (root, pso) = host.mesh_pipeline_amp(super::split_amplification(k as u32).expect("K 1..4"), &ms, &ps).expect("split pipeline");
                let (targets, dsv) = host::targets(&ps.dxil).expect("targets");
                let stages = vec![ms.user_data_dwords().max(1), ps.user_data_dwords().max(1)];
                Job { label: "rd-whole".into(), root, pso, compute: false, stages, views: root_views(&[&ms, &ps]), targets, dsv, call: Call::Mesh(n), words: Vec::new(), ticks: Vec::new() }
            };
            let own = |looped: bool| -> Job {
                let _m = (!looped).then(|| MeshOverride::set(MESH_OFF));
                job(&host, &format!("rd-whole ms {mesh} {pixel}"), n).expect("job")
            };
            let mut jobs = [("T the launch's form", own(true), false), ("A without the mesh loop", own(false), false), ("S split", split_now(false, false), true), ("L split, looped", split_now(true, false), true), ("Q planted", split_now(false, true), true)];
            // `LARP_RD_DRAWS=<groups>,..`: the draw's first groups alone too (draws in the game are small)
            let draws: Vec<u32> = env("LARP_RD_DRAWS").map_or(vec![n], |v| v.split(',').map(|x| x.parse::<u32>().expect("groups").min(n)).collect());
            for m in draws {
                let mut first: Vec<Drawn> = Vec::new();
                for (name, j, cut) in &mut jobs {
                    j.call = Call::Mesh(m);
                    feed(if *cut { &padded } else { &title });
                    let d = kit.draw(&b, j, 0);
                    let off = first.first().map_or(0, |t: &Drawn| t.pictures.iter().zip(&d.pictures).map(|(p, q)| p.iter().zip(q).filter(|(u, v)| u != v).count()).sum::<usize>());
                    let lit: usize = d.pictures.iter().map(|p| p.iter().filter(|&&x| x != 0).count()).sum();
                    println!("whole draw, {m} groups, {name}: {} pixels ran, {lit} target bytes not zero, {off} differ from T; stats {:?}", d.stats[4], d.stats);
                    match (name.starts_with('Q'), off) {
                        (true, 0) => bad.push(format!("whole draw, {m} groups: the planted form's picture is T's")),
                        (false, x) if x != 0 => bad.push(format!("whole draw, {m} groups, {name}: {x} target bytes differ")),
                        _ => {}
                    }
                    if d.stats[4] == 0 {
                        bad.push(format!("whole draw, {m} groups, {name}: no pixel ran"));
                    }
                    first.push(d);
                }
                let mut times = vec![Vec::new(); 4];
                for _ in 0..rounds.max(1) {
                    for (i, (_, j, cut)) in jobs.iter().take(4).enumerate() {
                        feed(if *cut { &padded } else { &title });
                        times[i].push(kit.draw(&b, j, reps.max(1)).us.unwrap());
                    }
                }
                let mid: Vec<f64> = times.iter_mut().map(|t| { t.sort_by(f64::total_cmp); t[t.len() / 2] }).collect();
                for (i, t) in times.iter().enumerate() {
                    println!("whole draw, {m} groups, {}: {:.2} us a draw ({:.3}x of T), median of {rounds} x {reps} in turn (min {:.2}, max {:.2})", jobs[i].0, mid[i], mid[0] / mid[i], t[0], t[t.len() - 1]);
                }
            }
            super::xcost::TAP.set(Some(TAP_SLOT));
        }
    }
    super::xcost::TAP.set(tap_before);
    assert!(bad.is_empty(), "{bad:#?}");
}

/// What the card does with a mesh program whose outputs take more than the 32 KiB D3D12 allows
/// a group (50 programs of the title's do: 65 to 69 dwords a vertex with 128 vertices), and
/// whether the order of a signature's rows reaches it (`container::ROWS_BY_COLUMN`).
///
/// RTX 5080, 14 December 2026: every component arrives at 32,768, 34,816 and 36,864 bytes a
/// group; a draw at 49,152 took the device away (so larger ones are not drawn here any more, and
/// `mesh_prologue` refuses what lies past the largest size shown to work).
///
/// 64 groups of 128 lanes run in one draw (`LARP_MESH_GROUPS`: another number). Lane `v` gives vertex `v` in every component of
/// `rows` rows a value of its own (from group, vertex, row and component), and every third
/// vertex begins a triangle that covers the middle of one pixel. The pixel program reads all
/// three vertices of its triangle and counts the components that are not what they must be:
/// it writes 1 plus that count, so 0 is a pixel no triangle covered. The planted fault looks
/// for the next component's value in one place.
#[test]
#[ignore = "draws on the card: run by hand"]
fn mesh_outputs_past_the_limit_arrive_on_the_card() {
    use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
    use super::container::{MESH_OUTPUT_SHOWN, ROWS_BY_COLUMN, SigElement, mesh_output_bytes};
    use super::shader::{Mesh, Shader, flags};
    let groups: u32 = env("LARP_MESH_GROUPS").and_then(|v| v.parse().ok()).unwrap_or(64);
    const LANES: u32 = 128;
    const FACTOR: u32 = 0x9E37_79B1;
    const TAP_SLOT: u32 = HEAP - 10;
    let element = |name: &str, index: u32, kind: u8, comp: u8, interp: u8, row: u32, col: u8, cols: u8| SigElement {
        name: name.into(),
        index,
        kind,
        comp,
        interp,
        row: Some(row),
        col,
        cols,
        usage: (1 << cols) - 1,
        half: false,
    };
    // the position, then `rows` rows: whole, or (`split`) a part in column 3 listed before the
    // part in columns 0 to 2, as the programs the validator refused have it
    let elements = |rows: u32, split: bool| -> Vec<SigElement> {
        let mut e = vec![element("SV_Position", 0, 3, 9, 4, 0, 0, 4)];
        for r in 0..rows {
            if split {
                e.push(element("COLOR", r, 0, 5, 1, r + 1, 3, 1));
                e.push(element("TEXCOORD", r, 0, 5, 1, r + 1, 0, 3));
            } else {
                e.push(element("TEXCOORD", r, 0, 5, 1, r + 1, 0, 4));
            }
        }
        e
    };
    let shader = |s: Shader, stage| HostShader {
        stage,
        dxil: s.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        direct_constants: Vec::new(),
        static_views: Vec::new(),
    };
    // the value of component `c` of vertex `v` of group `g`
    let value = |s: &mut Shader, b: usize, g: V, v: V, c: u32| -> V {
        let (k16, k8, kc, f) = (s.m.i32(16), s.m.i32(8), s.m.i32(c), s.m.i32(FACTOR));
        let (g, v) = (s.m.bin(b, Bin::Shl, g, k16), s.m.bin(b, Bin::Shl, v, k8));
        let x = s.m.bin(b, Bin::Or, g, v);
        let x = s.m.bin(b, Bin::Or, x, kc);
        s.m.bin(b, Bin::Mul, x, f)
    };
    let mesh = |rows: u32, split: bool| -> HostShader {
        let mut s = Shader::new(false);
        let b = s.entry;
        (s.threads, s.mesh) = (Some([LANES, 1, 1]), Some(Mesh { max_vertices: LANES, max_primitives: LANES, topology: 2, payload: 0, declared: None }));
        s.outputs = elements(rows, split);
        let (i32t, f32t, void) = (s.t.i32, s.t.f32, s.t.void);
        let (zero, lanes) = (s.m.i32(0), s.m.i32(LANES));
        s.op(b, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[lanes, lanes]);
        let g = s.op(b, "groupId.i32", Attr::ReadNone, i32t, 94, &[zero]);
        let v = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let (one, two, three, whole) = (s.m.i32(1), s.m.i32(2), s.m.i32(3), s.m.i32(LANES / 3 * 3));
        let corner = s.m.bin(b, Bin::URem, v, three);
        let (first, inside) = (s.m.cmp(b, pred::EQ, corner, zero), s.m.cmp(b, pred::IULT, v, whole));
        let drawn = s.m.bin(b, Bin::And, first, inside);
        let (v1, v2) = (s.m.bin(b, Bin::Add, v, one), s.m.bin(b, Bin::Add, v, two));
        let corners = [v, v1, v2].map(|x| s.m.select(b, drawn, x, zero));
        s.op(b, "emitIndices", Attr::NoUnwind, void, 169, &[v, corners[0], corners[1], corners[2]]);
        // the corners in tenths of a pixel (1, 1), (9, 1), (5, 9) round the middle (5, 5)
        let second = s.m.cmp(b, pred::EQ, corner, one);
        let (k1, k5, k9, k10) = (s.m.i32(1), s.m.i32(5), s.m.i32(9), s.m.i32(10));
        let third_x = s.m.select(b, second, k9, k5);
        let dx = s.m.select(b, first, k1, third_x);
        let up = s.m.bin(b, Bin::Or, first, second);
        let dy = s.m.select(b, up, k1, k9);
        let triangle = s.m.bin(b, Bin::UDiv, v, three);
        // NDC = tenths / (5 * groups) - 1, y turned over
        let (scale, less) = (s.m.f32((1.0f32 / (5.0 * groups as f32)).to_bits()), s.m.f32((-1.0f32).to_bits()));
        let turned = s.m.f32((-1.0f32 / (5.0 * groups as f32)).to_bits());
        let (half, whole1) = (s.m.f32(0.5f32.to_bits()), s.m.f32(1.0f32.to_bits()));
        let x = s.m.bin(b, Bin::Mul, triangle, k10);
        let x = s.m.bin(b, Bin::Add, x, dx);
        let x = s.m.cast(b, Cast::UiToFp, x, f32t);
        let x = s.m.bin(b, Bin::Mul, x, scale);
        let x = s.m.bin(b, Bin::Add, x, less);
        let y = s.m.bin(b, Bin::Mul, g, k10);
        let y = s.m.bin(b, Bin::Add, y, dy);
        let y = s.m.cast(b, Cast::UiToFp, y, f32t);
        let y = s.m.bin(b, Bin::Mul, y, turned);
        let y = s.m.bin(b, Bin::Add, y, whole1);
        for (c, p) in [x, y, half, whole1].into_iter().enumerate() {
            let args = [zero, zero, s.m.i8(c as u8), p, v];
            s.op(b, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &args);
        }
        for (id, e) in s.outputs.clone().iter().enumerate().skip(1) {
            for c in 0..e.cols {
                let x = value(&mut s, b, g, v, 4 * (e.row.unwrap() - 1) + u32::from(e.col + c));
                let args = [s.m.i32(id as u32), zero, s.m.i8(c), x, v];
                s.op(b, "storeVertexOutput.i32", Attr::NoUnwind, void, 171, &args);
            }
        }
        s.m.terminate(b, Term::Ret);
        shader(s, crate::HwStage::Ms)
    };
    let pixel = |rows: u32, split: bool, plant: bool| -> HostShader {
        let mut s = Shader::new(true);
        let b = s.entry;
        s.inputs = elements(rows, split);
        s.inputs[0].usage = 3;
        s.flags |= flags::BARYCENTRICS;
        let (i32t, f32t, void) = (s.t.i32, s.t.f32, s.t.void);
        let (zero, one, three) = (s.m.i32(0), s.m.i32(1), s.m.i32(3));
        let none = s.m.undef(i32t);
        let at = [0u8, 1].map(|c| {
            let args = [zero, zero, s.m.i8(c), none];
            let p = s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &args);
            s.m.cast(b, Cast::FpToUi, p, i32t)
        });
        let start = s.m.bin(b, Bin::Mul, at[0], three);
        let mut sum = one;
        for (id, e) in s.inputs.clone().iter().enumerate().skip(1) {
            for c in 0..e.cols {
                let place = 4 * (e.row.unwrap() - 1) + u32::from(e.col + c);
                for k in 0..3u32 {
                    let args = [s.m.i32(id as u32), zero, s.m.i8(c), s.m.i8(k as u8)];
                    let got = s.op(b, "attributeAtVertex.i32", Attr::ReadNone, i32t, 137, &args);
                    let k = s.m.i32(k);
                    let v = s.m.bin(b, Bin::Add, start, k);
                    let want = value(&mut s, b, at[1], v, place + u32::from(plant && place == 0));
                    let wrong = s.m.cmp(b, pred::NE, got, want);
                    let n = s.m.cast(b, Cast::ZExt, wrong, i32t);
                    sum = s.m.bin(b, Bin::Add, sum, n);
                }
            }
        }
        s.outputs = vec![element("SV_Target", 0, 16, 5, 0, 0, 0, 1)];
        let args = [zero, zero, s.m.i8(0), sum];
        s.op(b, "storeOutput.i32", Attr::NoUnwind, void, 5, &args);
        s.m.terminate(b, Term::Ret);
        shader(s, crate::HwStage::Ps)
    };
    let host = Host::new().expect("a D3D12 device");
    // SAFETY: as every use of the bench here: live objects, waited for.
    let (b, kit) = unsafe {
        let b = Bench::new(&host, false);
        let kit = GraphicsKit::new(&b, groups, groups, TAP_SLOT);
        (b, kit)
    };
    let triangles = (LANES / 3 * groups) as usize;
    let draw = |label: &str, ms: &HostShader, ps: &HostShader| -> Result<(usize, usize, usize), String> {
        let (root, pso) = host.mesh_pipeline(ms, ps)?;
        let (targets, dsv) = host::targets(&ps.dxil)?;
        let j = Job { label: label.into(), root, pso, compute: false, stages: vec![1, 1], views: root_views(&[ms, ps]), targets, dsv, call: Call::Mesh(groups), words: Vec::new(), ticks: Vec::new() };
        // (pixels covered, covered pixels with a wrong component, wrong components), the worst of three
        let mut worst = (usize::MAX, 0, 0);
        for _ in 0..3 {
            // SAFETY: as above.
            let d = unsafe { kit.draw(&b, &j, 0) };
            let counts: Vec<usize> = d.pictures[0].chunks(16).map(|p| u32::from_le_bytes(p[..4].try_into().unwrap()) as usize).collect();
            assert_eq!(counts.len(), (groups * groups) as usize, "the target's size");
            let covered = counts.iter().filter(|&&n| n > 0).count();
            let wrong = counts.iter().filter(|&&n| n > 1).count();
            worst = (worst.0.min(covered), worst.1.max(wrong), worst.2.max(counts.iter().map(|&n| n.saturating_sub(1)).sum()));
        }
        Ok(worst)
    };
    // the order of the rows: as it was and as it is, in either stage
    let mut failed = Vec::new();
    for (was_ms, was_ps) in [(false, false), (true, true), (true, false), (false, true)] {
        ROWS_BY_COLUMN.set(was_ms);
        let ms = mesh(10, true);
        ROWS_BY_COLUMN.set(was_ps);
        let ps = pixel(10, true, false);
        ROWS_BY_COLUMN.set(false);
        let r = draw("rows", &ms, &ps);
        println!("order\tmesh by column {was_ms}, pixel by column {was_ps}\t{r:?}");
        if r != Ok((triangles, 0, 0)) {
            failed.push(format!("the order of the rows ({was_ms}, {was_ps}): {r:?}"));
        }
    }
    let planted = draw("planted", &mesh(10, true), &pixel(10, true, true));
    println!("planted\t{planted:?}");
    assert_eq!(planted, Ok((triangles, triangles, 3 * triangles)), "the count does not see a wrong component");
    // the size: 15 rows and the position are the limit exactly; the title's go to 69 dwords
    for rows in [15u32, 16, 17] {
        let (ms, ps) = (mesh(rows, false), pixel(rows, false, false));
        let bytes = mesh_output_bytes(&elements(rows, false), &[], LANES, LANES);
        let r = draw("size", &ms, &ps);
        println!("size\t{} dwords a vertex, {bytes} bytes a group\t{r:?}", 4 * rows + 4);
        assert!(bytes <= MESH_OUTPUT_SHOWN);
        if r != Ok((triangles, 0, 0)) {
            failed.push(format!("{bytes} bytes a group: {r:?}"));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// An input the program weighs itself, from its three corners and the weights it got
/// (`Interp::Weighted`, 169 pixel programs of the title: the shadow maps', the trail map's, a
/// water surface's), against the card's own interpolation of the same values: the corners and
/// the weights must be in the same order, for a mesh program with its corners in every
/// rotation and for a vertex program, with a depth (`w`) of its own at each corner. The pixel
/// gives 1 plus the number of its four components further off than a 4,096th of the values'
/// range. The planted fault takes the two weights the other way round.
#[test]
#[ignore = "draws on the card: run by hand"]
fn an_input_weighed_from_its_corners_is_the_cards_own() {
    use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
    use super::container::SigElement;
    use super::shader::{Mesh, Shader, flags};
    const SIZE: u32 = 64;
    const TAP_SLOT: u32 = HEAP - 10;
    let element = |name: &str, index: u32, kind: u8, comp: u8, interp: u8, row: Option<u32>, cols: u8| SigElement {
        name: name.into(),
        index,
        kind,
        comp,
        interp,
        row,
        col: 0,
        cols,
        usage: (1 << cols) - 1,
        half: false,
    };
    // the position; the values as the card interpolates them; the same values, constant
    let given = || vec![element("SV_Position", 0, 3, 9, 4, Some(0), 4), element("TEXCOORD", 0, 0, 9, 2, Some(1), 4), element("TEXCOORD", 1, 0, 9, 1, Some(2), 4)];
    let shader = |s: Shader, stage| HostShader {
        stage,
        dxil: s.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        direct_constants: Vec::new(),
        static_views: Vec::new(),
    };
    // component `c` of vertex `v`: 0 to 4,095
    let value = |s: &mut Shader, b: usize, v: V, c: u32| -> V {
        let (four, kc, f, k20, f32t) = (s.m.i32(4), s.m.i32(c + 1), s.m.i32(0x9E37_79B1), s.m.i32(20), s.t.f32);
        let x = s.m.bin(b, Bin::Mul, v, four);
        let x = s.m.bin(b, Bin::Add, x, kc);
        let x = s.m.bin(b, Bin::Mul, x, f);
        let x = s.m.bin(b, Bin::LShr, x, k20);
        s.m.cast(b, Cast::UiToFp, x, f32t)
    };
    // `w` of corner `corner`: 1, 2 or 3
    let depth = |s: &mut Shader, b: usize, corner: V| -> V {
        let (one, f32t) = (s.m.i32(1), s.t.f32);
        let x = s.m.bin(b, Bin::Add, corner, one);
        s.m.cast(b, Cast::UiToFp, x, f32t)
    };
    let mesh = || -> HostShader {
        let mut s = Shader::new(false);
        let b = s.entry;
        (s.threads, s.mesh) = (Some([128, 1, 1]), Some(Mesh { max_vertices: 128, max_primitives: 128, topology: 2, payload: 0, declared: None }));
        s.outputs = given();
        let (i32t, f32t, void) = (s.t.i32, s.t.f32, s.t.void);
        let (zero, one, two, three, eight, lanes, whole) = (s.m.i32(0), s.m.i32(1), s.m.i32(2), s.m.i32(3), s.m.i32(8), s.m.i32(128), s.m.i32(126));
        s.op(b, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[lanes, lanes]);
        let v = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let (corner, triangle) = (s.m.bin(b, Bin::URem, v, three), s.m.bin(b, Bin::UDiv, v, three));
        let (first, inside) = (s.m.cmp(b, pred::EQ, corner, zero), s.m.cmp(b, pred::IULT, v, whole));
        let drawn = s.m.bin(b, Bin::And, first, inside);
        // the corners of triangle `t` begin with corner `t % 3`
        let turn = s.m.bin(b, Bin::URem, triangle, three);
        let corners = [zero, one, two].map(|k| {
            let k = s.m.bin(b, Bin::Add, k, turn);
            let k = s.m.bin(b, Bin::URem, k, three);
            let k = s.m.bin(b, Bin::Add, v, k);
            s.m.select(b, drawn, k, zero)
        });
        s.op(b, "emitIndices", Attr::NoUnwind, void, 169, &[v, corners[0], corners[1], corners[2]]);
        // one cell of 8 by 8 pixels a triangle, its right angle at the cell's corner
        let (column, row) = (s.m.bin(b, Bin::URem, triangle, eight), s.m.bin(b, Bin::UDiv, triangle, eight));
        let (right, below) = (s.m.cmp(b, pred::EQ, corner, one), s.m.cmp(b, pred::EQ, corner, two));
        let (dx, dy) = (s.m.select(b, right, one, zero), s.m.select(b, below, one, zero));
        let (x, y) = (s.m.bin(b, Bin::Add, column, dx), s.m.bin(b, Bin::Add, row, dy));
        let w = depth(&mut s, b, corner);
        let k = |s: &mut Shader, f: f32| s.m.f32(f.to_bits());
        let (quarter, down, less, whole1, half) = (k(&mut s, 0.25), k(&mut s, -0.25), k(&mut s, -1.0), k(&mut s, 1.0), k(&mut s, 0.5));
        let x = s.m.cast(b, Cast::UiToFp, x, f32t);
        let x = s.m.bin(b, Bin::Mul, x, quarter);
        let x = s.m.bin(b, Bin::Add, x, less);
        let y = s.m.cast(b, Cast::UiToFp, y, f32t);
        let y = s.m.bin(b, Bin::Mul, y, down);
        let y = s.m.bin(b, Bin::Add, y, whole1);
        for (c, p) in [x, y, half, whole1].into_iter().enumerate() {
            let p = s.m.bin(b, Bin::Mul, p, w);
            let args = [zero, zero, s.m.i8(c as u8), p, v];
            s.op(b, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &args);
        }
        for c in 0..4u32 {
            let x = value(&mut s, b, v, c);
            for id in [one, two] {
                let args = [id, zero, s.m.i8(c as u8), x, v];
                s.op(b, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &args);
            }
        }
        s.m.terminate(b, Term::Ret);
        shader(s, crate::HwStage::Ms)
    };
    let vertex = || -> HostShader {
        let mut s = Shader::new(false);
        let b = s.entry;
        s.inputs = vec![element("POSITION", 0, 0, 9, 0, Some(0), 4), element("SV_VertexID", 0, 1, 5, 0, Some(1), 1)];
        s.outputs = given();
        let (i32t, f32t, void) = (s.t.i32, s.t.f32, s.t.void);
        let (zero, one, two) = (s.m.i32(0), s.m.i32(1), s.m.i32(2));
        let none = s.m.undef(i32t);
        let args = [one, zero, s.m.i8(0), none];
        let v = s.op(b, "loadInput.i32", Attr::ReadNone, i32t, 4, &args);
        let w = depth(&mut s, b, v);
        for c in 0..4u8 {
            let args = [zero, zero, s.m.i8(c), none];
            let p = s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &args);
            let p = s.m.bin(b, Bin::Mul, p, w);
            let args = [zero, zero, s.m.i8(c), p];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &args);
        }
        for c in 0..4u32 {
            let x = value(&mut s, b, v, c);
            for id in [one, two] {
                let args = [id, zero, s.m.i8(c as u8), x];
                s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &args);
            }
        }
        s.m.terminate(b, Term::Ret);
        shader(s, crate::HwStage::Vs)
    };
    let pixel = |plant: bool| -> HostShader {
        let mut s = Shader::new(true);
        let b = s.entry;
        s.inputs = given();
        s.inputs[0].usage = 0;
        // (as `Lower::barycentric` declares it)
        let mut weights = element("SV_Barycentrics", 0, 28, 9, 2, None, 3);
        weights.usage = 6;
        s.inputs.push(weights);
        s.flags |= flags::BARYCENTRICS;
        let (i32t, f32t, void) = (s.t.i32, s.t.f32, s.t.void);
        let (zero, one, two, three) = (s.m.i32(0), s.m.i32(1), s.m.i32(2), s.m.i32(3));
        let none = s.m.undef(i32t);
        let [i, j] = (if plant { [2u8, 1] } else { [1, 2] }).map(|c| {
            let args = [three, zero, s.m.i8(c), none];
            s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &args)
        });
        let (minus, positive, allowed) = (s.m.f32((-1.0f32).to_bits()), s.m.i32(0x7FFF_FFFF), s.m.f32(1.0f32.to_bits()));
        let mut sum = one;
        let mut worst = zero;
        for c in 0..4u8 {
            let args = [one, zero, s.m.i8(c), none];
            let own = s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &args);
            let p = [0u8, 1, 2].map(|k| {
                let args = [two, zero, s.m.i8(c), s.m.i8(k)];
                s.op(b, "attributeAtVertex.f32", Attr::ReadNone, f32t, 137, &args)
            });
            let back = s.m.bin(b, Bin::Mul, p[0], minus);
            let (p10, p20) = (s.m.bin(b, Bin::Add, p[1], back), s.m.bin(b, Bin::Add, p[2], back));
            let (x, y) = (s.m.bin(b, Bin::Mul, p10, i), s.m.bin(b, Bin::Mul, p20, j));
            let r = s.m.bin(b, Bin::Add, p[0], x);
            let r = s.m.bin(b, Bin::Add, r, y);
            let back = s.m.bin(b, Bin::Mul, own, minus);
            let off = s.m.bin(b, Bin::Add, r, back);
            let off = s.m.cast(b, Cast::Bitcast, off, i32t);
            let off = s.m.bin(b, Bin::And, off, positive);
            // (bits of numbers that are not negative order as the numbers)
            let more = s.m.cmp(b, pred::IUGT, off, worst);
            worst = s.m.select(b, more, off, worst);
            let off = s.m.cast(b, Cast::Bitcast, off, f32t);
            let far = s.m.cmp(b, pred::OGT, off, allowed);
            let n = s.m.cast(b, Cast::ZExt, far, i32t);
            sum = s.m.bin(b, Bin::Add, sum, n);
        }
        s.outputs = vec![element("SV_Target", 0, 16, 5, 0, Some(0), 2)];
        for (c, x) in [sum, worst].into_iter().enumerate() {
            let args = [zero, zero, s.m.i8(c as u8), x];
            s.op(b, "storeOutput.i32", Attr::NoUnwind, void, 5, &args);
        }
        s.m.terminate(b, Term::Ret);
        shader(s, crate::HwStage::Ps)
    };
    let host = Host::new().expect("a D3D12 device");
    // SAFETY: as every use of the bench here: live objects, waited for.
    let (b, kit) = unsafe {
        let b = Bench::new(&host, false);
        let kit = GraphicsKit::new(&b, SIZE, 1, TAP_SLOT);
        (b, kit)
    };
    // (pixels drawn, pixels with a component too far off, the largest difference)
    let draw = |first: &HostShader, ps: &HostShader, call: Call| -> (usize, usize, f32) {
        let (root, pso) = if matches!(call, Call::Mesh(_)) { host.mesh_pipeline(first, ps) } else { host.pipeline(first, ps) }.expect("a pipeline");
        let (targets, dsv) = host::targets(&ps.dxil).expect("targets");
        let j = Job { label: "weights".into(), root, pso, compute: false, stages: vec![1, 1], views: root_views(&[first, ps]), targets, dsv, call, words: Vec::new(), ticks: Vec::new() };
        // SAFETY: as above.
        let d = unsafe { kit.draw(&b, &j, 0) };
        let word = |p: &[u8], k: usize| u32::from_le_bytes(p[4 * k..4 * k + 4].try_into().unwrap());
        let pixels: Vec<(u32, f32)> = d.pictures[0].chunks(16).map(|p| (word(p, 0), f32::from_bits(word(p, 1)))).collect();
        (pixels.iter().filter(|p| p.0 > 0).count(), pixels.iter().filter(|p| p.0 > 1).count(), pixels.iter().map(|p| p.1).fold(0.0, f32::max))
    };
    let mut failed = Vec::new();
    let calls: [fn() -> Call; 2] = [|| Call::Mesh(1), || Call::Draw { vertices: 3, stride: 16 }];
    for (what, first, call) in [("mesh", mesh(), calls[0]), ("vertex", vertex(), calls[1])] {
        let (right, planted) = (draw(&first, &pixel(false), call()), draw(&first, &pixel(true), call()));
        println!("weights\t{what}\tdrawn {} off {} most {}\tplanted: drawn {} off {}", right.0, right.1, right.2, planted.0, planted.1);
        if right.0 == 0 || right.1 != 0 || planted.1 * 2 < planted.0 {
            failed.push(what);
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// A mesh job's prepass (`LARP_MESH_PREPASS`, [`super::translate_mesh_prepass`]) for
/// [`GraphicsKit::draw_with`]: its compute form, the buffer, and the user data each form takes.
struct Pre {
    cs: Job,
    buffer: ID3D12Resource,
    /// The compute form's user data, whole: what the program's own translation is given, by
    /// what each dword is; and the dword of the draw's table slot in it.
    ud: Vec<u32>,
    slot_at: Option<u32>,
    ring: u32,
    groups: u32,
    run: bool,
}

impl Pre {
    /// The compute form over the groups, with table slot `slot`.
    /// SAFETY: inside a list begun by `b`, the buffer writable.
    unsafe fn compute(&self, b: &Bench, slot: u32) {
        unsafe {
            b.bind(&self.cs, &[], None, 0);
            b.cl.SetComputeRoot32BitConstants(0, self.ud.len() as u32, self.ud.as_ptr().cast(), 0);
            if let Some(at) = self.slot_at {
                b.cl.SetComputeRoot32BitConstant(0, slot, at);
            }
            b.cl.Dispatch(self.groups, 1, 1);
        }
    }

    /// The thin form's user data (the mesh stage's, root parameter 0), its pipeline bound.
    /// SAFETY: inside a list begun by `b`.
    unsafe fn thin(&self, b: &Bench, slot: u32) {
        unsafe { b.cl.SetGraphicsRoot32BitConstants(0, 2, [slot, self.ring].as_ptr().cast(), 0) };
    }

    /// The buffer from written to read (`read`), or back.
    /// SAFETY: inside a list begun by `b`.
    unsafe fn turn(&self, b: &Bench, read: bool) {
        let (w, r) = (D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let (before, after) = if read { (w, r) } else { (r, w) };
        // SAFETY: a live buffer in state `before`.
        unsafe {
            b.cl.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: lent(&self.buffer),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
                ..Default::default()
            }]);
        }
    }
}

/// A title's own meshlets for [`occ_mesh_prepass_equivalence`] (a job line
/// `<label> title <mesh> <records> <blob> <list dword> <root constants a,b> [<poke>]`): the
/// record buffer and the vertex blob a census kept, placed as [`occ_mesh_title_split`] places
/// them; the rest is the pattern. `poke` is `<list dword>@<byte>=<value>`, or `=all` for the
/// instances of `groups` groups, in bits 15..31 as the programs read it.
struct TitleInputs {
    records: Vec<u8>,
    blob: Vec<u8>,
    list: u32,
    consts: Vec<u32>,
    poke: Option<(u32, u64, Option<u32>)>,
}

impl TitleInputs {
    fn parse(f: &[&str]) -> TitleInputs {
        let n = |s: &str| -> u32 { s.parse().unwrap_or_else(|_| panic!("{s}: not a number")) };
        TitleInputs {
            records: std::fs::read(f[3]).expect("records dump"),
            blob: std::fs::read(f[4]).expect("vertex dump"),
            list: n(f[5]),
            consts: f[6].split(',').map(n).collect(),
            poke: f.get(7).filter(|p| **p != "-").map(|p| {
                let (at, v) = p.split_once('=').expect("dword@byte=value");
                let (d, off) = at.split_once('@').expect("dword@byte");
                (n(d), off.parse().expect("byte"), (v != "all").then(|| n(v)))
            }),
        }
    }

    /// Places them in `b` for the mesh program `ms` over `groups` groups; the buffer a poke
    /// made, to be kept while `b` draws with it.
    /// SAFETY: as `Bench`.
    unsafe fn place(&self, b: &mut Bench, ms: &HostShader, groups: u32) -> Option<ID3D12Resource> {
        const BLOB_AT: u64 = 4 << 20;
        const REC_AT: u64 = 8 << 20;
        const POKE_SLOT: u32 = 999_900;
        // SAFETY: the caller's.
        unsafe {
            b.fill(0);
            b.ud_pattern = false;
            b.ud_set = ms
                .user_data
                .iter()
                .filter(|u| u.slot == 4 && u.root == crate::native::RootType::Constants)
                .filter_map(|u| Some((u.index as u32, *self.consts.get(u.dword as usize)?)))
                .collect();
            b.root_at = vec![(3, BLOB_AT)];
            b.overlay(BLOB_AT, &self.blob);
            b.overlay(REC_AT, &self.records);
            let mut poked = None;
            if let Some((_, off, v)) = self.poke {
                let shift = self.consts[0] >> 29;
                let v = v.unwrap_or(((u64::from(groups) << shift).min(0x1ffff) << 15) as u32);
                let size = (off + 16).next_multiple_of(1 << 16);
                let up = buffer(&b.device, size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false).unwrap();
                let mut q = std::ptr::null_mut();
                up.Map(0, None, Some(&mut q)).unwrap();
                std::ptr::write_bytes(q.cast::<u8>(), 0, size as usize);
                q.cast::<u8>().add(off as usize).cast::<u32>().write_unaligned(v);
                up.Unmap(0, None);
                // (the base the translation adds for this heap slot: 0)
                b.overlay(u64::from(POKE_SLOT) * 4, &0u32.to_le_bytes());
                let step = b.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
                let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: (size / 4) as u32, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
                    },
                };
                let at = b.heap.GetCPUDescriptorHandleForHeapStart().ptr + POKE_SLOT as usize * step;
                b.device.CreateShaderResourceView(&up, Some(&raw), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at });
                poked = Some(up);
            }
            let mut words = Vec::with_capacity(256 * 4);
            for i in 0..256u32 {
                let w = if i == self.list {
                    0x8000_0000 | (REC_AT >> 4) as u32
                } else if self.poke.is_some_and(|p| p.0 == i) {
                    POKE_SLOT
                } else {
                    0x8000_0000 | ((2 << 20) + 4096 * i) >> 4
                };
                words.extend_from_slice(&w.to_le_bytes());
            }
            b.overlay(0, &words);
            poked
        }
    }
}

/// VFRCP-MESH-PREPASS-1: `LARP_MESH_PREPASS` on the device, on the pattern's inputs (an `ms`
/// job) or a title's meshlets (a `title` job, [`TitleInputs`]). Each job of `LARP_OCC_JOBS` (its pixel program [`host::probe_ps`] of the mesh outputs) drawn
/// - as its whole translation (`LARP_MESH_LOOP` off), twice (a byte that differs is a race);
/// - as its prepass: the compute form, a wait, the thin mesh form;
/// - as the prepass with a planted fault, two kinds ([`super::THIN_PLANT`]): another record
///   read, and a wrong second corner.
///
/// Compared bit for bit: every vertex output value the program wrote against the one the thin
/// form gives the rasterizer for the same group and vertex (the tap), every primitive it
/// emitted against the thin form's indices of that slot, no primitive in a slot where it
/// emitted none (only culled ones), the drawing statistics, and the pictures. A job counts only
/// where the program wrote a value other than zero; both plants must differ in every one.
/// Then timed without the tap (`LARP_OCC_ROUNDS` x `LARP_OCC_REPS` calls of
/// `LARP_OCC_TIME_GROUPS` groups, a pixel program that reads nothing, median card time a call):
/// the launch's form (the environment's `LARP_MESH_LOOP`), the whole one, the prepass a call at
/// a time, and the prepass as one held run.
/// `cargo test -p larp-shader --lib occ_mesh_prepass_equivalence -- --ignored --nocapture`.
#[test]
#[ignore = "a title's mesh programs named by LARP_OCC_JOBS: run by hand on the device"]
fn occ_mesh_prepass_equivalence() {
    use super::xcost::{MESH_OFF, MeshOverride};
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let jobs_file = env("LARP_OCC_JOBS").expect("LARP_OCC_JOBS names the job list");
    // `LARP_OCC_HOST_NVIDIA=1` (OPT-MODEL-1's, 192dc5e7): translate as the game does on an NVIDIA
    // card (`set_host_nvidia`: LARP_CUT_SMEM's rows, the user-data zero of graphics stages).
    if env("LARP_OCC_HOST_NVIDIA").is_some_and(|v| v.trim() == "1") {
        super::lower::set_host_nvidia(true);
        eprintln!("translating as on an NVIDIA host");
    }
    let number = |name: &str, or: u32| env(name).map_or(or, |s| s.parse().expect("a number"));
    let (groups, size, seeds) = (number("LARP_OCC_GROUPS", 256), number("LARP_OCC_SIZE", 512), number("LARP_OCC_SEEDS", 4));
    let (reps, rounds, time_groups) = (number("LARP_OCC_REPS", 32), number("LARP_OCC_ROUNDS", 9), number("LARP_OCC_TIME_GROUPS", 16));
    let host = Host::new().expect("device");
    launch_waves(&host);
    const TAP_SLOT: u32 = HEAP - 10;
    const BYTES: u64 = 256 << 20;
    let (mut counted, mut same, mut skipped, mut values_total, mut tris_total) = (0u32, 0u32, 0u32, 0usize, 0usize);
    let mut caught = [0u32; 2];
    let mut bad = Vec::new();
    let mesh_job = |label: &str, ms: &HostShader, probe: bool, groups: u32| -> Result<Job, String> {
        let ps = if probe { host::probe_ps(&ms.dxil)? } else { host::stub_ps() };
        let (root, pso) = host.mesh_pipeline(ms, &ps)?;
        let (targets, dsv) = host::targets(&ps.dxil)?;
        Ok(Job {
            label: label.to_owned(),
            root,
            pso,
            compute: false,
            stages: vec![ms.user_data_dwords().max(1), ps.user_data_dwords().max(1)],
            views: root_views(&[ms, &ps]),
            targets,
            dsv,
            call: Call::Mesh(groups),
            words: Vec::new(), ticks: Vec::new(),
        })
    };
    // SAFETY: see `Bench`.
    unsafe {
        let mut b = Bench::new(&host, true);
        b.ud_pattern = true;
        let kit = GraphicsKit::new(&b, size, groups, TAP_SLOT);
        let store = buffer(&b.device, BYTES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true).unwrap();
        b.prepass = store.GetGPUVirtualAddress();
        // as `larp-gpu`'s `prepass_ring`: a power of two, room past it for the apron and the sink
        let pages = (BYTES - u64::from(super::PREPASS_RECORDS_AT)) / (u64::from(super::PREPASS_PAGE_DWORDS) * 4) - 2 * u64::from(super::PREPASS_APRON_PAGES);
        let ring = 1u32 << (63 - pages.leading_zeros());
        for line in std::fs::read_to_string(&jobs_file).expect("jobs").lines().map(str::trim) {
            let f: Vec<&str> = line.split_whitespace().collect();
            if line.starts_with('#') || f.len() < 3 || !matches!(f[1], "ms" | "title") {
                continue;
            }
            let (label, container) = (f[0], f[2]);
            let title = (f[1] == "title").then(|| TitleInputs::parse(&f));
            // (which call a lost device was in: written before each)
            let at = |what: &str| eprintln!("{label}: .. {what}");
            let whole = |tap: bool| {
                let _o = MeshOverride::set(MESH_OFF);
                let was = super::xcost::TAP.replace(tap.then_some(TAP_SLOT));
                let r = translate_as_launched(container);
                super::xcost::TAP.set(was);
                r
            };
            let prepass = |tap: bool, plant: u32| {
                let bytes = std::fs::read(container).map_err(|e| format!("{container}: {e}"))?;
                // (with `LARP_PROBE_PCS` the compute form stores the probed results in the tap too)
                let probing = std::env::var_os("LARP_PROBE_PCS").is_some();
                let was = super::xcost::TAP.replace((tap && probing).then_some(TAP_SLOT));
                let made = super::translate_mesh_prepass(&bytes);
                super::xcost::TAP.set(was);
                let (cs, thin, layout) = made.map_err(|e| format!("{container}: prepass: {e}"))?;
                let was = super::xcost::TAP.replace(tap.then_some(TAP_SLOT));
                super::THIN_PLANT.set(plant);
                let thin = if tap || plant != 0 { super::thin_mesh(&layout).map_err(|e| e.to_string()) } else { Ok(thin) };
                super::THIN_PLANT.set(0);
                super::xcost::TAP.set(was);
                Ok::<_, String>((cs, thin?, layout))
            };
            let pre = |cs: &HostShader, like: &HostShader, b: &Bench, groups: u32, run: bool| -> Result<Pre, String> {
                let (root, pso) = host.compute_pipeline(cs)?;
                let mut ud = vec![0u32; cs.user_data_dwords().max(1) as usize];
                let mut slot_at = None;
                for u in &cs.user_data {
                    let is = |code: u32| matches!(u.root, super::RootType::Other(k) if k == code);
                    ud[u.index as usize] = if is(super::USER_PREPASS_BASE) {
                        slot_at = Some(u.index as u32);
                        0
                    } else if is(super::USER_PREPASS_LIMIT) {
                        ring
                    } else {
                        // what the program's own translation is given for the same dword
                        let same = like.user_data.iter().find(|w| (w.slot, w.root, w.dword) == (u.slot, u.root, u.dword));
                        let same = same.ok_or_else(|| format!("{label}: the compute form asks a dword the mesh program does not: {:?}", (u.slot, u.dword)))?;
                        let k = same.index as u32;
                        // (as `Bench::bind` gives the mesh stage)
                        match b.ud_set.iter().find(|s| s.0 == k) {
                            Some(s) => s.1,
                            None if b.ud_pattern => pattern_seeded(0x4000_0000 + k, b.seed),
                            None => 0,
                        }
                    };
                }
                let cs = Job {
                    label: format!("{label}-pre"),
                    root,
                    pso,
                    compute: true,
                    stages: vec![ud.len() as u32],
                    views: root_views(&[cs]),
                    targets: Vec::new(),
                    dsv: DXGI_FORMAT_UNKNOWN,
                    call: Call::Dispatch(groups),
                    words: Vec::new(), ticks: Vec::new(),
                };
                Ok(Pre { cs, buffer: store.clone(), ud, slot_at, ring, groups, run })
            };
            let made = (|| {
                let a = whole(true)?;
                if a.root_srvs.contains(&super::sites::SLOT_RTAS) {
                    return Err("reads an acceleration structure: not run here".to_owned());
                }
                let (cs, thin, layout) = prepass(true, 0)?;
                // (`LARP_OCC_SAVE=<folder>`: the programs compared, to read them)
                if let Some(dir) = env("LARP_OCC_SAVE") {
                    let h = label.split('-').next().unwrap_or(label);
                    for (what, dxil) in [("whole", &whole(false)?.dxil), ("compute", &cs.dxil), ("thin", &prepass(false, 0)?.1.dxil)] {
                        std::fs::write(format!("{dir}/{h}-{what}.dxil"), dxil).map_err(|e| e.to_string())?;
                    }
                }
                let looped = {
                    let _o = MeshOverride::set(super::xcost::MESH_LOOP);
                    let was = super::xcost::TAP.replace(Some(TAP_SLOT));
                    let r = translate_as_launched(container);
                    super::xcost::TAP.set(was);
                    r?
                };
                let plants = [prepass(true, 1)?.1, prepass(true, 2)?.1];
                let jobs = [
                    mesh_job(label, &a, true, groups)?,
                    mesh_job(label, &thin, true, groups)?,
                    mesh_job(label, &plants[0], true, groups)?,
                    mesh_job(label, &plants[1], true, groups)?,
                    mesh_job(label, &looped, true, groups)?,
                ];
                Ok((a, cs, layout, jobs))
            })();
            let (a, cs, layout, jobs) = match made {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("{label}: NOT RUN: {e}");
                    skipped += 1;
                    continue;
                }
            };
            eprintln!(
                "{label}: {} threads, {} vertices x {} outputs, {} primitives, {} pages a group",
                layout.threads, layout.max_vertices, layout.outputs.len(), layout.max_primitives, layout.group_pages()
            );
            let (mut first, mut seed) = (None, 0);
            b.ud_pattern = true;
            b.ud_set.clear();
            b.root_at.clear();
            let mut _poked = match &title {
                Some(t) => t.place(&mut b, &a, groups),
                // (the buffer back to the pattern after a title's job)
                None => {
                    b.fill(0);
                    None
                }
            };
            for s in 0..if title.is_some() { 1 } else { seeds } {
                if b.seed != s {
                    b.fill(s);
                }
                at(&format!("whole, seed {s}"));
                let d = kit.draw(&b, &jobs[0], 0);
                let wrote = d.tap.chunks(64).any(|t| t[..60].iter().any(|&x| x != SENTINEL && x != 0));
                (first, seed) = (Some(d), s);
                if wrote {
                    break;
                }
            }
            let first = first.expect("a seed");
            let again = kit.draw(&b, &jobs[0], 0);
            // (vertex values that differ, primitives that differ or are extra, picture bytes, statistics)
            let threads = layout.threads as usize;
            let compare = |z: &Drawn| -> ([usize; 4], usize, usize, Option<String>) {
                let (mut n, mut values, mut tris, mut example) = ([0usize; 4], 0usize, 0usize, None);
                for g in 0..groups as usize {
                    let at = |t: usize| (g * threads + t) * 64..(g * threads + t + 1) * 64;
                    let mut emitted = vec![None; layout.max_primitives as usize];
                    for t in 0..threads {
                        let (x, y) = (&first.tap[at(t)], &z.tap[at(t)]);
                        for k in (0..60).filter(|&k| x[k] != SENTINEL) {
                            values += usize::from(x[k] != 0);
                            if x[k] != y[k] {
                                n[0] += 1;
                                example.get_or_insert_with(|| format!("group {g} vertex {t} dword {k}: {:#x} / {:#x}", x[k], y[k]));
                            }
                        }
                        if x[60] != SENTINEL
                            && let Some(e) = emitted.get_mut(x[60] as usize)
                        {
                            *e = Some([x[61], x[62], x[63]]);
                        }
                    }
                    for (p, e) in emitted.iter().enumerate().take(threads) {
                        let y = &z.tap[at(p)];
                        let got = (y[60] != SENTINEL).then(|| [y[61], y[62], y[63]]);
                        // none emitted: the prologue's culled one (its corners all 0)
                        let want = e.unwrap_or([0; 3]);
                        tris += usize::from(want != [0; 3]);
                        if got.unwrap_or([0; 3]) != want {
                            n[1] += 1;
                            example.get_or_insert_with(|| format!("group {g} primitive {p}: {want:?} / {got:?}"));
                        }
                    }
                }
                n[2] = first.pictures.iter().zip(&z.pictures).map(|(x, y)| x.iter().zip(y).filter(|(p, q)| p != q).count()).sum();
                n[3] = usize::from(first.stats[1..] != z.stats[1..]);
                (n, values, tris, example)
            };
            let race = compare(&again).0;
            let p = match pre(&cs, &a, &b, groups, false) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{label}: NOT RUN: {e}");
                    skipped += 1;
                    continue;
                }
            };
            let drawn: Vec<Drawn> = jobs[1..4]
                .iter()
                .zip(["prepass", "prepass, planted record", "prepass, planted corner"])
                .map(|(j, what)| {
                    at(what);
                    kit.draw_with(&b, j, 0, Some(&p))
                })
                .collect();
            let (n, values, tris, example) = compare(&drawn[0]);
            let plants = [compare(&drawn[1]).0, compare(&drawn[2]).0];
            eprintln!(
                "{label}: seed {seed}, {values} vertex values not zero, {tris} triangles, statistics whole {:?} prepass {:?}; \
                 differing (values, primitives, picture bytes, statistics): again {race:?}, prepass {n:?}, planted record {:?}, planted corner {:?}{}",
                first.stats, drawn[0].stats, plants[0], plants[1],
                example.map_or(String::new(), |e| format!("; first: {e}"))
            );
            // How far apart the values are, by output dword: (dword, how many, the most steps
            // between two floats of one sign, `far` where the signs differ or a NaN is one).
            let steps = |z: &Drawn| -> String {
                let mut by: std::collections::BTreeMap<usize, (u32, u32, u32)> = Default::default();
                for (k, (x, y)) in first.tap.iter().zip(&z.tap).enumerate().filter(|(k, (x, y))| k % 64 < 60 && **x != SENTINEL && x != y) {
                    let e = by.entry(k % 64).or_default();
                    e.0 += 1;
                    if (x ^ y) >> 31 != 0 || f32::from_bits(*x).is_nan() || f32::from_bits(*y).is_nan() {
                        e.2 += 1;
                    } else {
                        e.1 = e.1.max(x.abs_diff(*y));
                    }
                }
                by.iter().map(|(k, (n, most, far))| format!(" {k}:{n} most {most} far {far};")).collect()
            };
            // (`LARP_OCC_SAVE`: the taps of the whole form and of the prepass, raw dwords)
            if let Some(dir) = std::env::var_os("LARP_OCC_SAVE") {
                for (what, tap) in [("whole", &first.tap), ("prepass", &drawn[0].tap)] {
                    let raw: Vec<u8> = tap.iter().flat_map(|x| x.to_le_bytes()).collect();
                    let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{label}-{what}.tap")), raw);
                }
            }
            // The prepass against itself: what differs of the values the whole form writes, and
            // of those it never writes (the record keeps the ring's old dwords there), with the
            // corners of drawn triangles that hold one of the latter. The planted record is the
            // control: it must differ in the written ones.
            let against_itself = |z: &Drawn| -> ([usize; 3], Vec<usize>) {
                let (mut n, mut dwords) = ([0usize; 3], Vec::new());
                for g in 0..groups as usize {
                    let rec = |t: usize| (g * threads + t) * 64;
                    let mut old = vec![false; threads];
                    for t in 0..threads {
                        for k in 0..60 {
                            let (x, y, w) = (drawn[0].tap[rec(t) + k], z.tap[rec(t) + k], first.tap[rec(t) + k]);
                            if x == y {
                                continue;
                            }
                            n[usize::from(w == SENTINEL)] += 1;
                            if w == SENTINEL {
                                old[t] = true;
                                if !dwords.contains(&k) {
                                    dwords.push(k);
                                }
                            }
                        }
                    }
                    for t in 0..threads {
                        let e = &first.tap[rec(t) + 60..rec(t) + 64];
                        if e[0] != SENTINEL && e[1..] != [0; 3] {
                            n[2] += e[1..].iter().filter(|&&v| old.get(v as usize) == Some(&true)).count();
                        }
                    }
                }
                dwords.sort_unstable();
                (n, dwords)
            };
            at("prepass again");
            let itself = against_itself(&kit.draw_with(&b, &jobs[1], 0, Some(&p)));
            eprintln!(
                "{label}: the prepass against itself (written values, never written ones, drawn corners that hold one; their dwords): {itself:?}; CONTROL planted record {:?}",
                against_itself(&drawn[1]).0
            );
            at("looped");
            let looped = kit.draw(&b, &jobs[4], 0);
            eprintln!("{label}: steps apart by dword: prepass{}; CONTROL, the launch's looped mesh form against the whole one{}", steps(&drawn[0]), steps(&looped));
            if values == 0 || race != [0; 4] {
                eprintln!("{label}: NOT COUNTED ({})", if values == 0 { "nothing written" } else { "a race" });
                skipped += 1;
            } else {
                counted += 1;
                values_total += values;
                tris_total += tris;
                if n == [0; 4] {
                    same += 1;
                } else {
                    bad.push(format!("{label}: the prepass differs: {n:?}"));
                }
                for (c, p) in caught.iter_mut().zip(&plants) {
                    *c += u32::from(*p != [0; 4]);
                }
            }
            if rounds == 0 {
                continue;
            }
            at("timing");
            if let Some(t) = &title {
                _poked = t.place(&mut b, &a, time_groups);
            }
            let timed = (|| {
                let launch = translate_as_launched(container)?;
                let (w, (cs, thin, layout)) = (whole(false)?, prepass(false, 0)?);
                let need = time_groups * layout.group_pages() * reps;
                if need > ring / 2 {
                    return Err(format!("{need} pages a run are over half the ring"));
                }
                let j = [
                    mesh_job(&format!("{label}-launch"), &launch, false, time_groups)?,
                    mesh_job(&format!("{label}-whole"), &w, false, time_groups)?,
                    mesh_job(&format!("{label}-thin"), &thin, false, time_groups)?,
                ];
                let p = [pre(&cs, &w, &b, time_groups, false)?, pre(&cs, &w, &b, time_groups, true)?];
                let mut t = [const { Vec::new() }; 4];
                for _ in 0..rounds {
                    t[0].push(kit.draw(&b, &j[0], reps).us.unwrap_or(f64::NAN));
                    t[1].push(kit.draw(&b, &j[1], reps).us.unwrap_or(f64::NAN));
                    t[2].push(kit.draw_with(&b, &j[2], reps, Some(&p[0])).us.unwrap_or(f64::NAN));
                    t[3].push(kit.draw_with(&b, &j[2], reps, Some(&p[1])).us.unwrap_or(f64::NAN));
                }
                Ok(t.map(|mut v| {
                    v.sort_by(f64::total_cmp);
                    v[v.len() / 2]
                }))
            })();
            match timed {
                Ok([l, w, e, r]) => eprintln!(
                    "{label}: TIME us a call of {time_groups} groups (median of {rounds} x {reps}): launch {l:.2}, whole {w:.2}, \
                     prepass each {e:.2} ({:.3}x of launch), prepass run {r:.2} ({:.3}x of launch)",
                    l / e,
                    l / r
                ),
                Err(e) => eprintln!("{label}: not timed: {e}"),
            }
        }
    }
    println!(
        "mesh prepass equivalence: {counted} counted ({values_total} vertex values other than zero, {tris_total} triangles), {same} same, \
         planted record caught in {}, planted corner in {}, {skipped} not run or not counted",
        caught[0], caught[1]
    );
    assert!(counted > 0, "no job was compared: the check proves nothing");
    assert!(bad.is_empty(), "{bad:#?}");
    assert!(caught == [counted; 2], "a planted fault was not caught: {caught:?} of {counted}");
}

/// OCC-STEPS `LARP_REG_BUDGET` (`bitcode/reg_budget.rs`) on the device: each `ms` job of
/// `LARP_OCC_JOBS` (with a pixel container, or `-`: the stub pixel) and each full-target pixel
/// job (`fs` / `fv`), translated as the launch does (the environment's switches) with the budget
/// off, on, and on with its planted wrong output (a vertex output, or a pixel output), drawn on
/// the pattern into the same targets: off twice (a difference between those is a race: not
/// counted), then every target byte, the depth, every output value each mesh thread writes
/// (the tap) and the drawing statistics compared bit for bit, seeds 0..`LARP_OCC_SEEDS`
/// (default 4; a seed counts only where off wrote a value other than zero: a tap dword for a
/// mesh job, a target byte for a pixel job). Passes where on
/// equals off on every compared seed and the planted form differs. Then timed:
/// `LARP_OCC_ROUNDS` (default 7) x `LARP_OCC_REPS` (default 16) calls, alternating, median.
/// `cargo test -p larp-shader --lib occ_reg_budget_equivalence -- --ignored --nocapture`.
#[test]
#[ignore = "a title's mesh + pixel programs named by LARP_OCC_JOBS: run by hand on the device"]
fn occ_reg_budget_equivalence() {
    use super::bitcode::reg_budget::TEST;
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // the game's host: an RTX 5080 (LARP_CUT_SMEM's rows, native halves)
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    let jobs_file = env("LARP_OCC_JOBS").expect("LARP_OCC_JOBS names the job list");
    let groups: u32 = env("LARP_OCC_GROUPS").map_or(256, |s| s.parse().expect("groups"));
    let size: u32 = env("LARP_OCC_SIZE").map_or(512, |s| s.parse().expect("size"));
    let seeds: u32 = env("LARP_OCC_SEEDS").map_or(4, |s| s.parse().expect("seeds"));
    let reps: u32 = env("LARP_OCC_REPS").map_or(16, |s| s.parse().expect("reps"));
    let rounds: u32 = env("LARP_OCC_ROUNDS").map_or(7, |s| s.parse().expect("rounds"));
    let host = Host::new().expect("device");
    launch_waves(&host);
    const TAP_SLOT: u32 = HEAP - 10;
    let tap_before = super::xcost::TAP.replace(Some(TAP_SLOT));
    // `LARP_OCC_LEVERS_ON=<levers>`: the on arms take this lever set (`reg_budget::parse_levers`)
    // in place of the program's row (a candidate row before it is listed)
    let levers_before = super::bitcode::reg_budget::LEVERS.replace(env("LARP_OCC_LEVERS_ON").map(|s| super::bitcode::reg_budget::parse_levers(&s)));
    let arms = [(false, false), (true, false), (true, true)];
    let in_arm = |arm: (bool, bool), f: &mut dyn FnMut()| {
        let was = TEST.replace(Some(arm));
        f();
        TEST.set(was);
    };
    let differs = |a: &Drawn, z: &Drawn| -> usize {
        assert_eq!(a.pictures.len(), z.pictures.len());
        assert_eq!(a.tap.len(), z.tap.len());
        let pic: usize = a.pictures.iter().zip(&z.pictures).map(|(x, y)| {
            assert_eq!(x.len(), y.len());
            x.iter().zip(y).filter(|(p, q)| p != q).count()
        }).sum();
        let tap = a.tap.iter().zip(&z.tap).filter(|(p, q)| p != q).count();
        pic + tap + usize::from(a.stats != z.stats)
    };
    let (mut counted, mut same, mut caught) = (0u32, 0u32, 0u32);
    let mut bad = Vec::new();
    // SAFETY: see `Bench`.
    unsafe {
        let mut b = Bench::new(&host, true);
        b.ud_pattern = true;
        let kit = GraphicsKit::new(&b, size, groups, TAP_SLOT);
        for line in std::fs::read_to_string(&jobs_file).expect("jobs").lines().map(str::trim) {
            let f: Vec<&str> = line.split_whitespace().collect();
            let mesh = f.len() == 4 && f[1] == "ms";
            if line.starts_with('#') || !(mesh || f.len() == 3 && matches!(f[1], "fs" | "fv")) {
                continue;
            }
            let label = f[0];
            // the stages' code in each arm: the budget is to change the listed stage only
            let mut code: Vec<[Option<Vec<u8>>; 2]> = Vec::new();
            for arm in arms {
                let mut c = [None, None];
                let tr = |c: &str| (c != "-").then(|| translate_as_launched(c).ok().map(|t| t.dxil)).flatten();
                in_arm(arm, &mut || c = [tr(f[2]), f.get(3).and_then(|p| tr(p))]);
                code.push(c);
            }
            eprintln!(
                "{label}: first stage changed by the budget {}, pixel changed {}, plant changes the first stage {}",
                code[0][0] != code[1][0], code[0][1] != code[1][1], code[1][0] != code[2][0]
            );
            if code[0][0] == code[1][0] && code[0][1] == code[1][1] {
                bad.push(format!("{label}: NO EVENT: the budget does not act on this pair"));
                continue;
            }
            let mut jobs = Vec::new();
            for arm in arms {
                let mut j = None;
                in_arm(arm, &mut || j = Some(job(&host, line, groups)));
                match j.unwrap() {
                    Ok(j) => jobs.push(j),
                    Err(e) => panic!("{label}: not made: {e}"),
                }
            }
            let (mut compared, mut d_on, mut d_planted, mut values_seen) = (0u32, 0usize, 0usize, 0usize);
            // The profiler uses patterned views and zero user data. Exercise
            // that exact draw as well as the varying user-data seeds.
            for sample in 0..seeds.max(1) + u32::from(!mesh) {
                let profile_draw = !mesh && sample == seeds.max(1);
                let seed = if profile_draw { 0 } else { sample };
                b.ud_pattern = !profile_draw;
                if b.seed != seed {
                    b.fill(seed);
                }
                let drawn = [kit.draw(&b, &jobs[0], 0), kit.draw(&b, &jobs[0], 0), kit.draw(&b, &jobs[1], 0), kit.draw(&b, &jobs[2], 0)];
                let values = if mesh {
                    drawn[0].tap.iter().filter(|&&x| x != SENTINEL && x != 0).count()
                } else {
                    drawn[0].pictures.iter().map(|p| p.iter().filter(|&&x| x != 0).count()).sum()
                };
                if values == 0 {
                    eprintln!("{label}: seed {seed}: profile {profile_draw}: no nonzero values");
                }
                if differs(&drawn[0], &drawn[1]) > 0 {
                    eprintln!("{label}: seed {seed}: off differs from itself (a race): seed not counted");
                    continue;
                }
                // Even a zero image must match. Only a nonempty output
                // contributes to the number of observable samples.
                compared += u32::from(values > 0);
                values_seen = values_seen.max(values);
                d_on += differs(&drawn[0], &drawn[2]);
                d_planted += differs(&drawn[0], &drawn[3]);
                eprintln!("{label}: seed {seed}: profile {profile_draw}: {values} output values not zero; stats off {:?} on {:?}; differing from off: on {}, planted {}",
                    drawn[0].stats, drawn[2].stats, differs(&drawn[0], &drawn[2]), differs(&drawn[0], &drawn[3]));
            }
            if compared == 0 {
                bad.push(format!("{label}: no seed compared (nothing written, or races)"));
                continue;
            }
            counted += 1;
            if d_on == 0 {
                same += 1;
            } else {
                bad.push(format!("{label}: the budget's form differs from off in {d_on} places"));
            }
            if d_planted > 0 {
                caught += 1;
            } else {
                bad.push(format!("{label}: the planted form was not caught (plant changes the code: {})", code[1][0] != code[2][0]));
            }
            let (mut ta, mut tb) = (Vec::new(), Vec::new());
            for r in 0..rounds.max(1) {
                let (first, second) = if r % 2 == 0 { (1, 0) } else { (0, 1) };
                let x = kit.draw(&b, &jobs[first], reps.max(1)).us.expect("timestamp");
                let y = kit.draw(&b, &jobs[second], reps.max(1)).us.expect("timestamp");
                let (off, on) = if first == 0 { (x, y) } else { (y, x) };
                ta.push(off);
                tb.push(on);
                eprintln!("{label}: round {r} off {off:.3} us on {on:.3} us");
            }
            let med = |v: &mut Vec<f64>| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            let (a, z) = (med(&mut ta), med(&mut tb));
            eprintln!(
                "{label}: seeds compared {compared}, output values not zero {values_seen}, differing from off: on {d_on}, planted {d_planted}; card time a call ({groups} mesh groups or one full-target triangle), median of {rounds} x {reps}: off {a:.2} us, budget {z:.2} us ({:.3}x)",
                a / z
            );
        }
    }
    super::xcost::TAP.set(tap_before);
    super::bitcode::reg_budget::LEVERS.set(levers_before);
    eprintln!("reg budget: {counted} counted, {same} same as off, planted caught in {caught}");
    assert!(counted > 0, "no job was compared: the check proves nothing");
    assert!(bad.is_empty(), "{bad:#?}");
}

/// `LARP_CUT2_D4FX` (`bitcode/cut2_d4fx.rs`) on the device: each `fv`/`fs` job of `LARP_OCC_JOBS`
/// translated as launched with the pass off, on, on with the guard never taken (the slow loop
/// always) and planted (one read of the fast clone 4 bytes off), drawn on the pattern, seeds
/// 0..`LARP_OCC_SEEDS` (default 8): off twice (a race: seed not counted), then every target byte
/// and the statistics bit for bit. Each seed's record base is a pattern word: a seed where the
/// plant differs from off ran the fast clone, one where it does not ran the original loop by
/// the real guard. Passes when on and slow equal off on every compared seed, the plant is caught,
/// and both paths were taken. Then timed on a fast seed (and a slow one): `LARP_OCC_ROUNDS`
/// (default 7) x `LARP_OCC_REPS` (default 16), alternating, median.
#[test]
#[ignore = "d4f7 named by LARP_OCC_JOBS: run by hand on the device"]
fn occ_d4fx_equivalence() {
    use super::bitcode::cut2_d4fx::{ON, PLANT, SLOW, TEST};
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let jobs_file = env("LARP_OCC_JOBS").expect("LARP_OCC_JOBS names the job list");
    let groups: u32 = env("LARP_OCC_GROUPS").map_or(256, |s| s.parse().expect("groups"));
    let size: u32 = env("LARP_OCC_SIZE").map_or(512, |s| s.parse().expect("size"));
    let seeds: u32 = env("LARP_OCC_SEEDS").map_or(8, |s| s.parse().expect("seeds"));
    // `LARP_OCC_SEED_FROM`: the first seed; `LARP_D4FX_DRAW=<arms>` (diagnosis): only these arms
    // drawn (`o` off, `n` on, `s` slow, `p` plant), the others reported equal
    let from: u32 = env("LARP_OCC_SEED_FROM").map_or(0, |s| s.parse().expect("seed from"));
    let draw = env("LARP_D4FX_DRAW").unwrap_or_else(|| "onsp".into());
    let reps: u32 = env("LARP_OCC_REPS").map_or(16, |s| s.parse().expect("reps")).max(1);
    let rounds: u32 = env("LARP_OCC_ROUNDS").map_or(7, |s| s.parse().expect("rounds")).max(1);
    let host = Host::new().expect("device");
    launch_waves(&host);
    const TAP_SLOT: u32 = HEAP - 10;
    let tap_before = super::xcost::TAP.replace(Some(TAP_SLOT));
    let arms = [0u8, ON, SLOW, PLANT];
    let differs = |a: &Drawn, z: &Drawn| -> usize {
        let pic: usize = a.pictures.iter().zip(&z.pictures).map(|(x, y)| x.iter().zip(y).filter(|(p, q)| p != q).count()).sum();
        pic + usize::from(a.stats != z.stats)
    };
    let mut bad = Vec::new();
    let mut counted = 0;
    // SAFETY: see `Bench`.
    unsafe {
        let mut b = Bench::new(&host, true);
        b.ud_pattern = true;
        let kit = GraphicsKit::new(&b, size, groups, TAP_SLOT);
        for line in std::fs::read_to_string(&jobs_file).expect("jobs").lines().map(str::trim) {
            let f: Vec<&str> = line.split_whitespace().collect();
            if line.starts_with('#') || !(f.len() == 3 && matches!(f[1], "fs" | "fv")) {
                continue;
            }
            let label = f[0];
            let mut code = Vec::new();
            let mut jobs = Vec::new();
            for arm in arms {
                let was = TEST.replace(Some(arm));
                code.push(translate_as_launched(f[2]).map(|t| t.dxil).unwrap_or_default());
                jobs.push(job(&host, line, groups).unwrap_or_else(|e| panic!("{label}: not made: {e}")));
                TEST.set(was);
            }
            eprintln!(
                "{label}: bytes off {} on {} slow {} plant {}; on changes the code {}, plant differs from on {}",
                code[0].len(), code[1].len(), code[2].len(), code[3].len(), code[0] != code[1], code[1] != code[3]
            );
            if code[0] == code[1] {
                bad.push(format!("{label}: NO EVENT: the pass does not act"));
                continue;
            }
            let (mut compared, mut fast_seeds, mut slow_seeds) = (0u32, Vec::new(), Vec::new());
            for seed in from..from + seeds.max(1) {
                if b.seed != seed {
                    b.fill(seed);
                }
                let pick = |c: char, k: usize| if draw.contains(c) { k } else { 0 };
                eprintln!("{label}: seed {seed}: drawing");
                let d = [kit.draw(&b, &jobs[0], 0), kit.draw(&b, &jobs[0], 0), kit.draw(&b, &jobs[pick('n', 1)], 0), kit.draw(&b, &jobs[pick('s', 2)], 0), kit.draw(&b, &jobs[pick('p', 3)], 0)];
                let values: usize = d[0].pictures.iter().map(|p| p.iter().filter(|&&x| x != 0).count()).sum();
                if values == 0 {
                    eprintln!("{label}: seed {seed}: off wrote nothing: not counted");
                    continue;
                }
                if differs(&d[0], &d[1]) > 0 {
                    eprintln!("{label}: seed {seed}: off differs from itself (a race): not counted");
                    continue;
                }
                compared += 1;
                let (on, slow, plant) = (differs(&d[0], &d[2]), differs(&d[0], &d[3]), differs(&d[0], &d[4]));
                eprintln!("{label}: seed {seed}: {values} target bytes not zero, stats {:?}; differing from off: on {on}, slow {slow}, plant {plant} ({})",
                    d[0].stats, if plant > 0 { "FAST path" } else { "slow path" });
                if on > 0 || slow > 0 {
                    bad.push(format!("{label}: seed {seed}: on differs in {on}, slow in {slow}"));
                }
                if plant > 0 { fast_seeds.push(seed) } else { slow_seeds.push(seed) }
            }
            eprintln!("{label}: seeds compared {compared}: fast path (plant caught) {fast_seeds:?}, slow path by the real guard {slow_seeds:?}");
            if compared == 0 || fast_seeds.is_empty() {
                bad.push(format!("{label}: the fast clone never ran (plant never caught)"));
                continue;
            }
            if slow_seeds.is_empty() {
                bad.push(format!("{label}: no seed took the slow path"));
            }
            counted += 1;
            let med = |v: &mut Vec<f64>| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            for (what, seed) in [("fast", fast_seeds.first().copied()), ("slow", slow_seeds.first().copied())] {
                let Some(seed) = seed else { continue };
                b.fill(seed);
                let _ = (kit.draw(&b, &jobs[0], reps), kit.draw(&b, &jobs[1], reps));
                let (mut ta, mut tb) = (Vec::new(), Vec::new());
                for r in 0..rounds {
                    let order: [usize; 2] = if r % 2 == 0 { [0, 1] } else { [1, 0] };
                    for k in order {
                        let us = kit.draw(&b, &jobs[k], reps).us.unwrap_or(f64::NAN);
                        if k == 0 { ta.push(us) } else { tb.push(us) }
                    }
                }
                eprintln!("{label}: {what}-path seed {seed}: {ta:?} vs {tb:?}");
                let (a, z) = (med(&mut ta), med(&mut tb));
                eprintln!("D4FX TIME {label} {what} seed {seed}: off {a:.2} us, on {z:.2} us ({:.3}x), median of {rounds} x {reps}", a / z);
            }
        }
    }
    super::xcost::TAP.set(tap_before);
    eprintln!("d4fx: {counted} counted");
    assert!(counted > 0, "no job was compared: the check proves nothing");
    assert!(bad.is_empty(), "{bad:#?}");
}

/// MESH-1 `LARP_MESH_ONCE` (`bitcode/mesh_once.rs`) on the device: each `ms` job of
/// `LARP_OCC_JOBS`, translated as the launch does with the prelude off, on (the form the
/// environment's list gives the label's program, else `LARP_OCC_FORM`, else 3) and on with its
/// reads made 16 bytes off, drawn into the same targets: off twice (a difference there is a
/// race: not counted), then every target byte, the depth, every output value each mesh thread
/// writes (the tap) and the drawing statistics compared bit for bit, seeds 0..`LARP_OCC_SEEDS`
/// (default 14), with the user data patterned and zero by turns. Passes where on equals off on
/// every compared input and the planted form differs on one at least. Nothing is timed.
/// `cargo test -p larp-shader --lib occ_mesh_once_equivalence -- --ignored --nocapture`.
#[test]
#[ignore = "a title's mesh + pixel programs named by LARP_OCC_JOBS: run by hand on the device"]
fn occ_mesh_once_equivalence() {
    use super::bitcode::mesh_once::{TEST, parse};
    let default: u8 = env("LARP_OCC_FORM").map_or(3, |s| s.parse().expect("form"));
    let listed = parse(env("LARP_MESH_ONCE").as_deref());
    let form = |label: &str| listed.iter().find(|(n, _)| n.starts_with(&label[..8.min(label.len())])).map_or(default, |x| x.1);
    mesh_arms_equivalence("mesh once", &|label| format!("form {}", form(label)), &|label, arm, f| {
        let was = TEST.replace(Some([(0, false), (form(label), false), (form(label), true)][arm]));
        f();
        TEST.set(was);
    });
}

/// `LARP_WATERFALL_FLAT` (`bitcode/waterfall.rs`) on the device, as [`occ_mesh_once_equivalence`]:
/// the planted form gives each result the value it had before its loop. `LARP_MESH_ONCE` acts as
/// the environment sets it (the release's list: the form a launch makes). Says how many loops the
/// pass made straight in each program.
/// `cargo test -p larp-shader --lib occ_waterfall_flat_equivalence -- --ignored --nocapture`.
#[test]
#[ignore = "a title's mesh + pixel programs named by LARP_OCC_JOBS: run by hand on the device"]
fn occ_waterfall_flat_equivalence() {
    use super::bitcode::waterfall::{TEST, counts};
    mesh_arms_equivalence("waterfall flat", &|_| "flat".into(), &|label, arm, f| {
        let was = TEST.replace(Some([(false, false), (true, false), (true, true)][arm]));
        let before = counts();
        f();
        let now = counts();
        println!("{label}: arm {arm}: {} loop(s) made straight in {} program(s)", now[1] - before[1], now[0] - before[0]);
        TEST.set(was);
    });
}

/// Each `ms` job of `LARP_OCC_JOBS` drawn off, on and planted (arms 0 to 2, which `with` sets
/// round a translation) on the same inputs: on must equal off, the plant must be caught.
fn mesh_arms_equivalence(title: &str, said: &dyn Fn(&str) -> String, with: &dyn Fn(&str, usize, &mut dyn FnMut())) {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    let jobs_file = env("LARP_OCC_JOBS").expect("LARP_OCC_JOBS names the job list");
    let groups: u32 = env("LARP_OCC_GROUPS").map_or(256, |s| s.parse().expect("groups"));
    let size: u32 = env("LARP_OCC_SIZE").map_or(512, |s| s.parse().expect("size"));
    let seeds: u32 = env("LARP_OCC_SEEDS").map_or(14, |s| s.parse().expect("seeds"));
    let host = Host::new().expect("device");
    launch_waves(&host);
    const TAP_SLOT: u32 = HEAP - 10;
    let tap_before = super::xcost::TAP.replace(Some(TAP_SLOT));
    let differs = |a: &Drawn, z: &Drawn| -> usize {
        let pic: usize = a.pictures.iter().zip(&z.pictures).map(|(x, y)| x.iter().zip(y).filter(|(p, q)| p != q).count()).sum();
        pic + a.tap.iter().zip(&z.tap).filter(|(p, q)| p != q).count() + usize::from(a.stats != z.stats)
    };
    let (mut counted, mut same, mut caught, mut inputs) = (0u32, 0u32, 0u32, 0u32);
    let mut bad = Vec::new();
    // SAFETY: see `Bench`.
    unsafe {
        let mut b = Bench::new(&host, true);
        let kit = GraphicsKit::new(&b, size, groups, TAP_SLOT);
        let _looks = b.look_ups();
        for line in std::fs::read_to_string(&jobs_file).expect("jobs").lines().map(str::trim) {
            let f: Vec<&str> = line.split_whitespace().collect();
            if line.starts_with('#') || f.len() != 4 || f[1] != "ms" {
                continue;
            }
            let label = f[0];
            let form = said(label);
            let code: Vec<_> = (0..3).map(|arm| {
                let mut r = None;
                with(label, arm, &mut || r = translate_as_launched(f[2]).ok().map(|t| t.dxil));
                r
            }).collect();
            if code[0] == code[1] || code[1] == code[2] {
                eprintln!("{label}: NO EVENT: {form} does not act (on {}, planted {})", code[0] != code[1], code[1] != code[2]);
                continue;
            }
            let mut jobs = Vec::new();
            for arm in 0..3 {
                with(label, arm, &mut || match job(&host, line, groups) {
                    Ok(j) => jobs.push(j),
                    Err(e) => bad.push(format!("{label} arm {arm}: not made: {e}")),
                });
            }
            if jobs.len() < 3 {
                continue;
            }
            let (mut compared, mut d_on, mut d_planted) = (0u32, 0usize, 0u32);
            for sample in 0..2 * seeds.max(1) {
                b.ud_pattern = sample & 1 == 0;
                if b.seed != seed_at(sample / 2) {
                    b.fill(seed_at(sample / 2));
                    b.set_words();
                }
                // (said before each drawing: a program that hangs the card names its arm)
                let draw = |arm: usize| {
                    eprintln!("{label}: input {sample}: arm {}", ["off", "on", "planted"][arm]);
                    kit.draw(&b, &jobs[arm], 0)
                };
                let off = draw(0);
                if differs(&off, &draw(0)) > 0 {
                    eprintln!("{label}: input {sample}: off differs from itself (a race): not counted");
                    continue;
                }
                let (on, planted) = (draw(1), draw(2));
                let values = off.tap.iter().filter(|&&x| x != SENTINEL && x != 0).count();
                compared += u32::from(values > 0);
                let (d, p) = (differs(&off, &on), differs(&off, &planted));
                d_on += d;
                d_planted += u32::from(p > 0);
                eprintln!("{label}: input {sample}: {values} output values not zero, stats {:?}; differing: on {d}, planted {p}", off.stats);
            }
            inputs += compared;
            println!("{label}: {form}: {compared} inputs with output, on differs in {d_on} places, plant caught on {d_planted}");
            if d_on > 0 {
                bad.push(format!("{label}: on differs from off in {d_on} places"));
            }
            if compared == 0 {
                bad.push(format!("{label}: no input gave any output: proves nothing"));
                continue;
            }
            counted += 1;
            same += u32::from(d_on == 0);
            caught += u32::from(d_planted > 0);
            if d_planted == 0 {
                bad.push(format!("{label}: the planted form was not caught"));
            }
        }
    }
    super::xcost::TAP.set(tap_before);
    println!("{title} equivalence: {counted} programs on {inputs} inputs, {same} same, plant caught in {caught}");
    assert!(counted > 0, "no job was compared: the check proves nothing");
    assert!(bad.is_empty(), "{bad:#?}");
}

/// CAR-STALL-1: what a SMALL draw of a big pixel program costs when the card does not hold the
/// program's code any more. Each `fs` / `fv` job of `LARP_OCC_JOBS` is drawn on a square of the
/// target (`LARP_SD_SIDES`, its sides in pixels), timed alone behind a full drain, after:
/// - `warm`: the evicting programs, then the job itself on 256x256: its code is there;
/// - `warm2`: the same again (the control: must equal `warm`);
/// - `code`: the job itself, then the evicting programs (`LARP_SD_EVICT`, a job list): its code
///   is pushed out by theirs, and their reads of the same input buffer leave the data there;
/// - `data`: the job itself, then a copy of 64 MB: the last level cache holds neither;
/// - `twin`: after the job's own 256x256 draw through a SECOND pipeline of the same programs
///   (does the driver keep one copy of the code for two pipelines?).
///
/// Every arm records the same draws, only their order differs. `LARP_OCC_ROUNDS` (default 15)
/// rounds in turn, medians.
/// `LARP_SD_SAME=<inputs>` compares pictures instead. Jobs of its own: `gm <pixel> [n|words|nowords]`
/// (the program under [`grid_mesh`]: `LARP_OCC_GROUPS` groups of small triangles), `ga` / `gb
/// <pixel> <floats read> <multiply-adds>` ([`reader_ps`] under small / large triangles). Also
/// `LARP_SD_ROWS`, `LARP_SD_DOWN`, `LARP_SD_DECL`, `LARP_SD_INPUT`, `LARP_SD_SPREAD`, `LARP_OCC_SEED`.
/// `cargo test -p larp-shader --lib occ_small_draws -- --ignored --nocapture`.
#[test]
#[ignore = "draws on the card: run by hand"]
fn occ_small_draws() {
    if env("LARP_EQUIV_LAUNCH_NV").as_deref() == Some("1") {
        super::set_host_nvidia(true);
        super::set_host_native_fp16(true);
    }
    let size: u32 = env("LARP_OCC_SIZE").map_or(1024, |s| s.parse().expect("size"));
    let rounds: usize = env("LARP_OCC_ROUNDS").map_or(15, |s| s.parse().expect("rounds"));
    let sides: Vec<u32> = env("LARP_SD_SIDES").unwrap_or_else(|| "2,16,32,64,104,200,400,1024".into()).split(',').map(|s| s.parse().expect("side")).collect();
    let groups: u32 = env("LARP_OCC_GROUPS").map_or(1, |s| s.parse().expect("groups"));
    let host = Host::new().expect("a D3D12 device");
    launch_waves(&host);
    let list = |name: &str| -> Vec<Job> {
        let text = std::fs::read_to_string(env(name).expect(name)).expect("a job list");
        text.lines().filter(|l| !l.trim().is_empty()).map(|l| job(&host, l, groups).unwrap_or_else(|e| panic!("{l}: {e}"))).collect()
    };
    let (subjects, twins, evict) = (list("LARP_OCC_JOBS"), list("LARP_OCC_JOBS"), list("LARP_SD_EVICT"));
    // SAFETY: as every use of the bench here: live objects, every list waited for.
    unsafe {
        let mut b = Bench::new(&host, true);
        b.ud_pattern = env("LARP_OCC_UD").is_some_and(|v| v == "pattern");
        if let Some(seed) = env("LARP_OCC_SEED").map(|v| v.parse::<u32>().expect("LARP_OCC_SEED")).filter(|&s| s != 0) {
            b.fill(seed);
        }
        let kit = GraphicsKit::new(&b, 1, 1, HEAP - 10);
        let _wide = env("LARP_SD_SPREAD").map(|v| b.spread(v.parse().expect("LARP_SD_SPREAD: MB")));
        let all = subjects.iter().chain(&twins).chain(&evict);
        let rtv_heap: ID3D12DescriptorHeap = b
            .device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 8 * all.clone().count() as u32, ..Default::default() })
            .unwrap();
        let dsv_heap: ID3D12DescriptorHeap = b
            .device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: all.clone().count() as u32, ..Default::default() })
            .unwrap();
        let dstep = b.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize;
        let mut keep = Vec::new();
        let mut views = Vec::new();
        let mut colours: Vec<(usize, D3D12_CPU_DESCRIPTOR_HANDLE, ID3D12Resource)> = Vec::new();
        for (n, j) in all.enumerate() {
            let at = |row: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_heap.GetCPUDescriptorHandleForHeapStart().ptr + (8 * n + row) * kit.rstep };
            let rows = j.targets.iter().map(|t| t.0 as usize + 1).max().unwrap_or(0);
            for row in 0..rows {
                match j.targets.iter().find(|t| t.0 as usize == row) {
                    Some(&(_, format)) => {
                        let t = target(&b.device, size, format, false).unwrap();
                        b.device.CreateRenderTargetView(&t, None, at(row));
                        colours.push((n, at(row), t.clone()));
                        keep.push(t);
                    }
                    None => {
                        let desc = D3D12_RENDER_TARGET_VIEW_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D, ..Default::default() };
                        b.device.CreateRenderTargetView(None, Some(&desc), at(row));
                    }
                }
            }
            let dsv = (j.dsv != DXGI_FORMAT_UNKNOWN).then(|| {
                let t = target(&b.device, size, j.dsv, true).unwrap();
                let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dsv_heap.GetCPUDescriptorHandleForHeapStart().ptr + n * dstep };
                b.device.CreateDepthStencilView(&t, None, h);
                keep.push(t);
                h
            });
            views.push(((0..rows).map(at).collect::<Vec<_>>(), dsv));
        }
        let (s, e) = (subjects.len(), evict.len());
        let draw = |n: usize, side: u32| {
            let j = if n < s { &subjects[n] } else if n < 2 * s { &twins[n - s] } else { &evict[n - 2 * s] };
            b.bind(j, &views[n].0, views[n].1.as_ref(), size);
            let (l, t) = ((size - side) / 2 & !1, (size - side) / 2 & !1);
            b.cl.RSSetViewports(&[D3D12_VIEWPORT { TopLeftX: l as f32, TopLeftY: t as f32, Width: side as f32, Height: side as f32, MaxDepth: 1.0, ..Default::default() }]);
            b.cl.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: l as i32, top: t as i32, right: (l + side) as i32, bottom: (t + side) as i32 }]);
            kit.call(&b, j);
        };
        let drain = || b.cl.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
        // `LARP_SD_SAME=<inputs>`: instead of timing, the colour targets of each job against those of
        // the first job whose label begins alike (up to `:`), byte for byte on that many inputs;
        // then with bits flipped in every table entry in user data, which must show
        if let Some(inputs) = env("LARP_SD_SAME") {
            let _textures = b.views_apart();
            let picture = |b: &Bench, n: usize| -> Vec<Vec<u8>> {
                b.begin();
                for (_, h, _) in colours.iter().filter(|c| c.0 == n) {
                    b.cl.ClearRenderTargetView(*h, &[0.0; 4], None);
                }
                if let Some(h) = views[n].1 {
                    b.cl.ClearDepthStencilView(h, D3D12_CLEAR_FLAG_DEPTH, 0.0, 0, None);
                }
                let j = &subjects[n];
                b.bind(j, &views[n].0, views[n].1.as_ref(), size);
                kit.call(b, j);
                b.submit();
                colours.iter().filter(|c| c.0 == n).map(|c| read_target(b, &c.2, D3D12_RESOURCE_STATE_RENDER_TARGET)).collect()
            };
            // `LARP_SD_SAME=0`: only the mean and the most of each float target's channels over what was drawn
            if inputs == "0" {
                for n in 0..s {
                    for (t, bytes) in picture(&b, n).iter().enumerate() {
                        let (mut sum, mut most, mut count) = ([0f64; 4], [0f32; 4], 0u64);
                        for px in bytes.chunks_exact(16) {
                            count += 1;
                            for c in 0..4 {
                                let x = f32::from_le_bytes(px[4 * c..4 * c + 4].try_into().unwrap());
                                sum[c] += f64::from(x);
                                most[c] = most[c].max(x);
                            }
                        }
                        println!("MEAN\t{}\ttarget {t}\t{:?}\tmost {most:?}\t{count} pixels", subjects[n].label, sum.map(|x| x / count as f64));
                    }
                }
                return;
            }
            let key = |n: usize| subjects[n].label.split(':').next().unwrap_or_default().to_owned();
            let mut wrong = 0;
            for n in 0..s {
                let first = (0..n).find(|&k| key(k) == key(n));
                let Some(first) = first else { continue };
                let (mut same, mut shown, mut wrote) = (0, 0, 0);
                let mut seen = std::collections::HashSet::new();
                let total: u32 = inputs.parse().expect("LARP_SD_SAME: inputs");
                for seed in 0..total {
                    // half the dwords small: a table's entry is then often a slot the heap has
                    b.fill(MIXED + seed);
                    let (a, c) = (picture(&b, first), picture(&b, n));
                    b.word_plant.set(2);
                    let p = picture(&b, n);
                    b.word_plant.set(0);
                    seen.insert(a.iter().map(|t| blake3::hash(t).to_hex().to_string()).collect::<Vec<_>>());
                    if seed == 0 {
                        println!("  {}: different bytes by target {:?}", subjects[n].label, a.iter().map(|t| t.iter().collect::<std::collections::HashSet<_>>().len()).collect::<Vec<_>>());
                    }
                    wrote += u32::from(a.iter().flatten().any(|&x| x != 0));
                    same += u32::from(a == c);
                    shown += u32::from(a != p);
                }
                println!("SAME\t{}\tagainst {}\tequal {same}/{total}\twrote {wrote}/{total}, {} different pictures\tplanted fault shown {shown}/{total}", subjects[n].label, subjects[first].label, seen.len());
                wrong += total - same;
                if subjects[n].words.iter().any(|w| !w.is_empty()) {
                    assert!(shown > 0, "{}: the planted fault does not show", subjects[n].label);
                }
            }
            assert_eq!(wrong, 0, "pictures differ");
            return;
        }
        const COLD: u64 = 64 << 20;
        let from = buffer(&b.device, COLD, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_SOURCE, false).unwrap();
        let to = buffer(&b.device, COLD, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, false).unwrap();
        const ARMS: [&str; 5] = ["warm", "code", "data", "twin", "warm2"];
        // one run: (us, pixels)
        let run = |n: usize, side: u32, arm: &str| -> (f64, u64) {
            b.begin();
            let others = |b: &Bench| {
                for k in 0..e {
                    draw(2 * s + k, 256);
                    b.cl.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
                }
            };
            match arm {
                "code" => {
                    draw(n, 256);
                    drain();
                    others(&b);
                }
                "data" => {
                    others(&b);
                    draw(n, 256);
                    drain();
                    b.cl.CopyBufferRegion(&to, 0, &from, 0, COLD);
                }
                "twin" => {
                    others(&b);
                    draw(s + n, 256);
                }
                _ => {
                    others(&b);
                    draw(n, 256);
                }
            }
            drain();
            b.cl.BeginQuery(&kit.stats_heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0);
            b.cl.EndQuery(&kit.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            draw(n, side);
            b.cl.EndQuery(&kit.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            b.cl.EndQuery(&kit.stats_heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0);
            b.cl.ResolveQueryData(&kit.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &kit.stamps_back, 0);
            b.cl.ResolveQueryData(&kit.stats_heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0, 1, &kit.stats_back, 0);
            b.submit();
            let mut p = std::ptr::null_mut();
            kit.stamps_back.Map(0, None, Some(&mut p)).unwrap();
            let t = std::slice::from_raw_parts(p.cast::<u64>(), 2);
            let us = t[1].saturating_sub(t[0]) as f64 * 1e6 / kit.hz;
            kit.stamps_back.Unmap(0, None);
            let mut p = std::ptr::null_mut();
            kit.stats_back.Map(0, None, Some(&mut p)).unwrap();
            let px = (*p.cast::<D3D12_QUERY_DATA_PIPELINE_STATISTICS1>()).PSInvocations;
            kit.stats_back.Unmap(0, None);
            (us, px)
        };
        println!("SMALL\tprogram\tpixels\t{}\t(us, medians of {rounds}; {} evicting programs)", ARMS.join("\t"), e);
        for n in 0..s {
            for &side in &sides {
                let mut us = vec![Vec::new(); ARMS.len()];
                let mut px = 0;
                for r in 0..rounds + 1 {
                    for k in 0..ARMS.len() {
                        let a = if r % 2 == 0 { k } else { ARMS.len() - 1 - k };
                        let (t, p) = run(n, side, ARMS[a]);
                        px = p;
                        // the first round makes the driver's own first uses
                        if r > 0 {
                            us[a].push(t);
                        }
                    }
                }
                let mid: Vec<String> = us.iter_mut().map(|v| { v.sort_by(f64::total_cmp); format!("{:.2}", v[v.len() / 2]) }).collect();
                println!("SMALL\t{}\t{px}\t{}", subjects[n].label, mid.join("\t"));
            }
        }
    }
}
