//! A replacement on the card against the console program itself, run on the CPU from its machine code
//! ([`crate::reference`]): for ray programs whose translation is a poor witness (it loses the walk's
//! pointers kept in fixed lanes) or does not exist.
//!
//! Both get [`super::word`]'s inputs: the reference as title memory (tables of descriptors, linear images,
//! [`super::title_scene`]'s nodes), the replacement as [`super::run`] gives them to the card. The card's float
//! functions and filters differ from the model's in last places, so a unit counts as near where each of its
//! dwords is within 2^-10 of the other as a float or as two halves, or both are small; what is left is far. Units on
//! which the model gives two answers (the other order of boxes entered at one distance, the groups and their waves backwards)
//! are counted apart: there the title's answer is not known.
//!
//! - `LARP_REFERENCE_LIST`: a line each, tabs between: name, container, views, replacement (`-`: this build's
//!   own translation, with the switches set), groups;
//! - `LARP_REFERENCE_INTERFACE` (a folder): `<hash>.compute.interface` and `.views` for a program without a translation;
//! - `LARP_EXACT_CASES`, `LARP_EQUIV_SCENE`, `_FILL`, `_ONLY`, `_APART`, `_KEEP` as for the exact test (`_KEEP` also
//!   takes the code addresses the model reached, `<hash>.<case>.reached`);
//! - `LARP_REFERENCE_CONSTANTS`: root constants by their user-data dword ([`super::constant`]);
//! - `LARP_REFERENCE_LIMIT`: steps a group (default 2^22).
//!
//! All triangles are opaque, so no candidate body runs, unless a line of the views names the material records
//! (`cut=half` or `cut=all`, [`super::cut_word`]).

use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::native::{NativeProgram, ResourceType, StageIo, native_programs};
use crate::reference::{CODE, Dispatch, Memory, Order, bvh, run as reference};

/// Where the tables and the descriptor heap lie (32-bit addresses), and the views' bytes.
const TABLES: [u64; 2] = [0x0010_0000, 0x0020_0000];
const HEAP_AT: u64 = 0x0040_0000;
const VIEWS: u64 = 0x1_0000_0000;

pub(in crate::emit) fn program(container: &str) -> NativeProgram {
    let bytes = std::fs::read(container).expect("container");
    let c = crate::Container::parse(&bytes).expect("container");
    let part = c.part(crate::FourCC::DXIL).expect("a DXIL part");
    native_programs(part.data).expect("native programs").into_iter().find(|p| p.stage == crate::HwStage::Cs).expect("a compute program")
}

/// A buffer descriptor: address, bytes between records, records, format.
pub(in crate::emit) fn buffer_words(at: u64, stride: u32, records: u32, format: u32, bounds: u32) -> [u32; 4] {
    [at as u32, (at >> 32) as u32 | stride << 16, records, 0xFAC | format << 12 | bounds << 28]
}

/// The descriptor of view `n`, whose bytes lie at `at`.
fn view_words(e: &Entry, at: u64, stride: u32) -> [u32; 8] {
    let (w, h, d) = e.kind.size();
    let whole = e.kind.format() == DXGI_FORMAT_R32G32B32A32_UINT;
    let format = if e.kind == Kind::Rw2One { 20 } else if whole { 75 } else { 77 };
    let mut out = [0; 8];
    let kind = match e.kind {
        Kind::Raw | Kind::RwRaw => {
            let bytes = w * 16;
            // (a raw view counts bytes, a structured one records)
            // (a stride of one byte is a raw view's too: its offsets go past one record)
            let b = if stride <= 1 { buffer_words(at, 0, bytes, 20, 3) } else { buffer_words(at, stride, bytes / stride, 20, 0) };
            out[..4].copy_from_slice(&b);
            return out;
        }
        Kind::Typed | Kind::TypedU | Kind::RwTyped => {
            out[..4].copy_from_slice(&buffer_words(at, 16, w, format, 1));
            return out;
        }
        Kind::Tex1 => 8,
        Kind::Tex3 | Kind::Tex3U | Kind::Rw3 => 10,
        Kind::Cube => 11,
        Kind::Tex2Arr => 13,
        _ => 9,
    };
    out[0] = (at >> 8) as u32;
    out[1] = (at >> 40) as u32 | format << 20 | (w - 1 & 3) << 30;
    out[2] = w - 1 >> 2 | (h - 1) << 14 | 1 << 31;
    out[3] = 0xFAC | kind << 28;
    out[4] = d - 1;
    out
}

/// The structure views of a replacement (`<k> <root parameter> <dword> [positions]` a line), as table and byte.
fn structures(views: &str) -> Vec<(u8, usize, u32)> {
    let mut out = Vec::new();
    for line in views.lines().map(|l| l.split('#').next().unwrap_or("").trim()) {
        let f: Vec<&str> = line.split_whitespace().collect();
        if let [k, table, dword] | [k, table, dword, "positions"] = f[..] {
            let n = |s: &str| s.parse::<u32>().expect("a .views line");
            out.push((n(k) as u8, n(table) as usize, 4 * n(dword)));
        }
    }
    out
}

/// What one run of the console program leaves in the written views, and what it leaned on.
struct Model {
    outputs: Vec<(usize, Vec<u8>)>,
    open: BTreeSet<&'static str>,
    steps: u64,
    reached: BTreeSet<usize>,
}

fn model(p: &NativeProgram, list: &[Entry], rtas: &[(u8, usize, u32)], groups: u32, order: Order) -> Result<Model, String> {
    let StageIo::Cs(io) = &p.io else { return Err("not a compute program".to_owned()) };
    let mut tables = [vec![0u8; 0x8000], vec![0u8; 0x8000]];
    let mut heap = vec![0u8; 32 * 512];
    let mut areas: Vec<(u64, Vec<u8>)> = Vec::new();
    for (n, e) in list.iter().enumerate() {
        let (w, h, d) = e.kind.size();
        let dwords = (w * h * d) as usize * e.kind.dwords();
        let held: Vec<u8> = (0..dwords).flat_map(|i| word(e, n, i).to_le_bytes()).collect();
        let at = VIEWS + ((n as u64) << 24);
        let stride = p
            .used
            .iter()
            .find(|u| usize::from(u.user_data) == e.table + 4 && 4 * u.table_offset_dwords == e.byte && u.kind != ResourceType::Sampler)
            .map_or(0, |u| if u.kind == ResourceType::Cbv { 0 } else { u.stride });
        let words: Vec<u8> = view_words(e, at, stride).iter().flat_map(|w| w.to_le_bytes()).collect();
        tables[e.table][e.byte as usize..][..32].copy_from_slice(&words);
        heap[32 * (FIRST as usize + n)..][..32].copy_from_slice(&words);
        areas.push((at, held));
    }
    if VARY.get().leaves.is_some() {
        heap.resize(32 * (LEAF_TEXTURES as usize + 2), 0);
        let seed = VARY.get().seed;
        let mut place = |slot: u32, words: [u32; 8], held: Vec<u32>| {
            let words: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            heap[32 * slot as usize..][..32].copy_from_slice(&words);
            held.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()
        };
        for (slot, held) in leaf_buffers(seed) {
            let at = VIEWS + ((areas.len() as u64) << 24);
            let mut words = [0; 8];
            words[..4].copy_from_slice(&buffer_words(at, 0, 4 * held.len() as u32, 20, 3));
            areas.push((at, place(slot, words, held)));
        }
        for k in 0..2 {
            // (the same texels as floats: the buffer formats are what the model reads)
            let at = VIEWS + ((areas.len() as u64) << 24);
            let n = LEAF_TEXELS - 1;
            let words = [(at >> 8) as u32, (at >> 40) as u32 | 77 << 20 | (n & 3) << 30, n >> 2 | n << 14 | 1 << 31, 0xFAC | 9 << 28, 0, 0, 0, 0];
            let held = leaf_texels(0, seed + 100 * k);
            let held = held.iter().flat_map(|t| [0u32, 8, 16, 24].map(|s| ((t >> s & 255) as f32 / 255.0).to_bits())).collect();
            areas.push((at, place(LEAF_TEXTURES + k, words, held)));
        }
    }
    for &(k, table, byte) in rtas {
        let at = TITLE_SCENE + if only().is_some_and(|o| o != k) { EMPTY_AT } else { 0 };
        let words: Vec<u8> = buffer_words(at.into(), 0, 1 << 16, 20, 3).iter().flat_map(|w| w.to_le_bytes()).collect();
        tables[table][byte as usize..][..16].copy_from_slice(&words);
    }
    let image = title_scene(&scene_vertices(SCENE_TRIANGLES, VARY.get().seed));
    areas.push((TITLE_SCENE.into(), image.iter().flat_map(|w| w.to_le_bytes()).collect()));
    let [a, b] = tables;
    areas.extend([(TABLES[0], a), (TABLES[1], b), (HEAP_AT, heap), (CODE, p.code.clone())]);
    let mut mem = Memory(areas);
    let mut sgprs = vec![0u32; usize::from(io.initialized_sgprs()).max(16)];
    for u in &p.layout {
        let s = usize::from(u.user_data);
        match u.root {
            RootType::Table if (4..6).contains(&u.user_data) => sgprs[s] = TABLES[s - 4] as u32,
            RootType::Constants => {
                for k in 0..u.sgprs as usize {
                    sgprs[s + k] = constant(s + k);
                }
            }
            RootType::ResourceHeap => sgprs[s] = HEAP_AT as u32,
            RootType::ImmediateSampler => {}
            // (no program here reads it; one that does reads memory there is none of, and is refused)
            RootType::SamplerHeap => sgprs[s] = 0xFFFF_0000,
            other => return Err(format!("a root parameter {other:?} at {s}")),
        }
    }
    let (ids, _) = io.system_sgprs();
    let limit = env("LARP_REFERENCE_LIMIT").map_or(1 << 22, |v| v.parse().expect("LARP_REFERENCE_LIMIT"));
    let mut m = Model { outputs: Vec::new(), open: BTreeSet::new(), steps: 0, reached: BTreeSet::new() };
    // (groups that write one place race on the card: the other order shows those)
    let turned = |n: u32| (0..n).map(move |i| if order == Order::Backward { n - 1 - i } else { i });
    for y in turned(VARY.get().y.max(1)) {
        for x in turned(groups) {
            bvh::note(|| format!("# seed {} {order:?} group {x} {y}\n", VARY.get().seed));
            for (id, v) in ids.iter().zip([x, y, 0]) {
                if let Some(s) = id {
                    sgprs[usize::from(*s)] = v;
                }
            }
            let d = Dispatch {
                wave64: p.wave64,
                vgprs: p.vgprs,
                threads: io.threads,
                sgprs: sgprs.clone(),
                ids: io.thread_id_vgprs(),
                lds_bytes: io.lds_bytes(),
                float_mode: 0xC0,
                order,
                limit,
            };
            let r = reference(&p.code, &d, &mut mem).map_err(|e| format!("group {x} {y}: {e}"))?;
            m.open.extend(r.open);
            m.steps += r.steps;
            m.reached.extend(r.reached);
        }
    }
    for (n, e) in list.iter().enumerate().filter(|(_, e)| e.kind.written()) {
        let _ = e;
        m.outputs.push((n, std::mem::take(&mut mem.0[n].1)));
    }
    Ok(m)
}

/// Whether two dwords say the same but for last places.
fn near(a: u32, b: u32) -> bool {
    let close = |x: f64, y: f64| x == y || (x - y).abs() <= x.abs().max(y.abs()).max(1.0 / 1024.0) / 1024.0;
    let half = |h: u32| {
        let (e, m) = ((h >> 10 & 31) as i32, f64::from(h & 1023));
        let size = if e == 0 { m * 2f64.powi(-24) } else { (1024.0 + m) * 2f64.powi(e - 25) };
        if h >> 15 & 1 == 1 { -size } else { size }
    };
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    // (nor a tiny half: small whole numbers look like those)
    let plain = |h: u32| !matches!(h >> 10 & 31, 0 | 31);
    a == b
        || x.is_nan() && y.is_nan()
        || x.is_finite() && y.is_finite() && close(x.into(), y.into()) && x.abs().max(y.abs()) > 1e-30
        || x.abs() < 1e-6 && y.abs() < 1e-6 && (x.abs().max(y.abs()) > 1e-30)
        || [0, 16].iter().all(|&s| {
            let (p, q) = (a >> s & 0xffff, b >> s & 0xffff);
            p == q || plain(p) && plain(q) && close(half(p), half(q))
        })
}

/// A view's units: both changed what it held, near, far, the model of two answers, changed by one side alone.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct Count {
    written: u32,
    same: u32,
    near: u32,
    far: u32,
    alone: u32,
    open: u32,
}

fn compare(unit: usize, held: &[u8], t: &[&[u8]], r: &[u8], mut far: impl FnMut(usize)) -> Count {
    let mut c = Count::default();
    for i in (0..held.len()).step_by(unit) {
        let of = |v: &[u8]| v[i..i + unit].to_vec();
        let (h, a, b) = (of(held), of(t[0]), of(r));
        if a == h && b == h {
            continue;
        }
        c.written += 1;
        let words = |v: &[u8]| v.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect::<Vec<_>>();
        let alike = |a: &[u8], b: &[u8]| words(a).into_iter().zip(words(b)).all(|(a, b)| near(a, b));
        if a == b {
            c.same += 1;
        } else if alike(&a, &b) {
            c.near += 1;
        } else if t[1..].iter().any(|o| !alike(&of(o), &a)) {
            c.open += 1;
        } else {
            c.far += 1;
            c.alone += u32::from(a == h || b == h);
            far(i / unit);
        }
    }
    c
}

#[test]
fn a_difference_is_counted_where_it_belongs() {
    let w = |v: [f32; 4]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
    let held = [w([9.; 4]), w([9.; 4]), w([9.; 4]), w([9.; 4]), w([9.; 4])].concat();
    let t = [w([1., 2., 3., 4.]), w([1.; 4]), w([1.; 4]), w([9.; 4]), w([9.; 4])].concat();
    let other = [w([1., 2., 3., 4.]), w([1.; 4]), w([2.; 4]), w([9.; 4]), w([9.; 4])].concat();
    let r = [w([1., 2., 3., 4.0001]), w([1.; 4]), w([2.; 4]), w([0.; 4]), w([9.; 4])].concat();
    let c = compare(16, &held, &[&t, &other], &r, |i| assert_eq!(i, 3));
    assert_eq!(c, Count { written: 4, same: 1, near: 1, far: 1, alone: 1, open: 1 });
    assert!(near(0x3C00_3C00, 0x3C01_3C00) && !near(0x3C00_3C00, 0x3D00_3C00));
    assert!(!near(3, 4) && !near(0x3F80_0000, 0xBF80_0000) && !near(0, 0x3F80_0000));
}

/// `<hash>.compute.interface` as a shader's interface (larp-gpu `shader_replace`'s file).
fn interface(text: &str) -> HostShader {
    use super::super::UserData;
    let mut s = HostShader {
        stage: crate::HwStage::Cs,
        dxil: Vec::new(),
        user_data: (0..2).map(|k| UserData { index: 4 + k, slot: k as u8, root: RootType::Table, dword: 0 }).collect(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: vec![super::super::shader::SLOT_TABLES, super::super::shader::SLOT_SHIFTS],
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        direct_constants: Vec::new(),
    };
    for line in text.lines().map(|l| l.split('#').next().unwrap_or("").trim()).filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split_whitespace().collect();
        match f[..] {
            ["user", index, "group-base"] => s.user_data.push(UserData {
                index: index.parse().expect("user"),
                slot: 0,
                root: RootType::Other(super::super::shader::USER_GROUP_BASE),
                dword: 0,
            }),
            ["strides"] => s.root_srvs.push(super::super::shader::SLOT_STRIDES),
            ["sampler", _, a, b, c, d] => {
                let w = [a, b, c, d].map(|w| u32::from_str_radix(w, 16).expect("sampler"));
                s.samplers.push(w);
                s.static_samplers.push(super::super::StaticSampler::from_words(w));
            }
            _ => panic!("interface line {line:?}"),
        }
    }
    s
}

#[test]
#[ignore = "the title's programs and the built replacements, named by LARP_REFERENCE_LIST: run by hand on the device"]
fn replacements_against_the_console_program() {
    let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::super::set_host_max_wave(32);
    super::super::set_host_nvidia(true);
    super::super::set_host_native_fp16(true);
    let cases: u32 = env("LARP_EXACT_CASES").map_or(4, |c| c.parse().expect("cases"));
    let text = std::fs::read_to_string(env("LARP_REFERENCE_LIST").expect("LARP_REFERENCE_LIST")).expect("the list");
    let folder = env("LARP_REFERENCE_INTERFACE").expect("LARP_REFERENCE_INTERFACE");
    let host = Host::new().expect("device");
    let mut models: BTreeMap<(String, String, u32), Result<[Model; 3], String>> = BTreeMap::new();
    let mut bad = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let f: Vec<&str> = line.split('\t').collect();
        let [name, container, views, replacement, x] = f[..] else { panic!("bad line {line:?}") };
        let x: u32 = x.parse().expect("groups");
        let hash = &name[..16];
        let p = program(container);
        let list = entries(&std::fs::read_to_string(views).expect("views"));
        let rtas = structures(&std::fs::read_to_string(format!("{folder}/{hash}.compute.views")).expect(".views"));
        let declared = format!("{folder}/{hash}.compute.interface");
        super::super::FORMS_SAID.take();
        let mut ours = match std::fs::read_to_string(&declared) {
            Ok(text) => interface(&text),
            Err(_) => translate_as_launched(container),
        };
        if replacement != "-" {
            ours.dxil = std::fs::read(replacement).expect("replacement");
        } else {
            // (this build's own: what it is, and what the forms not taken were refused for)
            eprintln!("{name}: {} bytes; {}", ours.dxil.len(), super::super::FORMS_SAID.take().join("; "));
            if let Some(dir) = env("LARP_EQUIV_KEEP") {
                std::fs::write(format!("{dir}/{name}.dxil"), &ours.dxil).expect("LARP_EQUIV_KEEP");
            }
        }
        ours.root_srvs.extend((0..sites::RTAS_VIEWS).map(|k| sites::SLOT_RTAS + k));
        ours.root_srvs.sort_unstable();
        ours.root_srvs.dedup();
        ours.root_uavs.extend([sites::SLOT_RTAS, sites::SLOT_RTAS + 1, SLOT_POSITIONS]);
        ours.root_uavs.sort_unstable();
        ours.root_uavs.dedup();
        let mut sum: BTreeMap<usize, Count> = BTreeMap::new();
        let (mut ran, mut said) = (0, BTreeMap::new());
        for case in 0..cases {
            // (no special values: what each does at them is the other test's)
            let leaves = list.iter().find_map(|e| e.cut).map(|both| Leaves { budget: 250, tree: 0, three: false, cut: false, both, flat: true });
            VARY.set(Vary { seed: case + 1, y: 1, walk: true, leaves, ..Vary::default() });
            let key = (container.to_owned(), views.to_owned(), case);
            let m = models.entry(key).or_insert_with(|| {
                let began = std::time::Instant::now();
                let one = model(&p, &list, &rtas, x, Order::Forward)?;
                let two = bvh::other_order(|| model(&p, &list, &rtas, x, Order::Backward))?;
                let three = bvh::slot_order(|| model(&p, &list, &rtas, x, Order::Forward))?;
                eprintln!("{hash} case {case}: model {} steps, {} places, {:.0?}, open: {:?}", one.steps, one.reached.len(), began.elapsed(), one.open);
                if let Some(dir) = env("LARP_EQUIV_KEEP") {
                    let places: Vec<String> = one.reached.iter().map(|a| format!("{a:x}")).collect();
                    std::fs::write(format!("{dir}/{hash}.{case}.reached"), places.join("\n")).expect("LARP_EQUIV_KEEP");
                }
                Ok([one, two, three])
            });
            let m = match m {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("{name} case {case}: NO MODEL: {e}");
                    break;
                }
            };
            let r = match run(&host, &ours, &list, x, 1) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("{name} case {case}: NOT RUN: {e}");
                    break;
                }
            };
            ran += 1;
            for (k, (n, a)) in m[0].outputs.iter().enumerate() {
                let e = &list[*n];
                let held: Vec<u8> = (0..a.len() / 4).flat_map(|i| word(e, *n, i).to_le_bytes()).collect();
                let b = &r.outputs[k];
                assert_eq!(b.0, *n);
                let unit = e.kind.unit();
                let c = compare(unit, &held, &[a, &m[1].outputs[k].1, &m[2].outputs[k].1], &b.1, |i| {
                    let said = said.entry(*n).or_insert(0);
                    if *said < 5 {
                        *said += 1;
                        let words = |v: &[u8]| {
                            let w = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                            v[i * unit..][..unit].chunks_exact(4).map(|b| format!("{:08x} {:.5}", w(b), f32::from_bits(w(b)))).collect::<Vec<_>>().join(", ")
                        };
                        let part = |v: &[u8]| v[i * unit..][..unit].to_vec();
                        let alone = if part(a) == part(&held) { " (title: as it was)" } else if part(&b.1) == part(&held) { " (ours: as it was)" } else { "" };
                        eprintln!("{name} case {case} table {} +{} unit {i}: title {} | ours {}{alone}", e.table, e.byte, words(a), words(&b.1));
                    }
                });
                if let Some(dir) = env("LARP_EQUIV_KEEP").filter(|_| c.far > 0) {
                    std::fs::write(format!("{dir}/{name}.{case}.{n}.t"), a).expect("LARP_EQUIV_KEEP");
                    std::fs::write(format!("{dir}/{name}.{case}.{n}.r"), &b.1).expect("LARP_EQUIV_KEEP");
                }
                let s = sum.entry(*n).or_default();
                (s.written, s.same, s.near) = (s.written + c.written, s.same + c.same, s.near + c.near);
                (s.far, s.alone, s.open) = (s.far + c.far, s.alone + c.alone, s.open + c.open);
            }
        }
        for (n, c) in &sum {
            let e = &list[*n];
            let say = if c.written == 0 { "NOT REACHED" } else if c.far > 0 { "FAR" } else { "alike" };
            eprintln!("{name} table {} +{} {:?}: {say}: {c:?}", e.table, e.byte, e.kind);
        }
        eprintln!("{name}: {ran} of {cases} cases ran");
        if ran < cases || sum.values().any(|c| c.far > 0) {
            bad.push(name.to_owned());
        }
    }
    VARY.set(Vary::default());
    assert!(bad.is_empty(), "far from the console program, or not run: {bad:?}");
}

/// Two builds of one program against each other among the cut-outs ([`super::leaf_word`]), each line of
/// `LARP_PAIR_LIST` (tabs between): name, container, views, one build, the other, groups x, groups y, and what must be
/// true of them: `same` or `apart`. For a program whose translation is no witness. `LARP_CUT_UVS=1` gives each instance
/// its own UV buffer, so that a build that reads the first lane's for all must come out apart.
#[test]
#[ignore = "the built replacements, named by LARP_PAIR_LIST: run by hand on the device"]
fn two_builds_among_cut_outs() {
    let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::super::set_host_max_wave(32);
    super::super::set_host_nvidia(true);
    super::super::set_host_native_fp16(true);
    let cases: u32 = env("LARP_CUT_CASES").map_or(4, |c| c.parse().expect("cases"));
    let text = std::fs::read_to_string(env("LARP_PAIR_LIST").expect("LARP_PAIR_LIST")).expect("the list");
    let host = Host::new().expect("device");
    let mut bad = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let f: Vec<&str> = line.split('\t').collect();
        let [name, container, views, a, b, x, y, want] = f[..] else { panic!("bad line {line:?}") };
        let (x, y): (u32, u32) = (x.parse().expect("groups x"), y.parse().expect("groups y"));
        let translated = translate_as_launched(container);
        let list = entries(&std::fs::read_to_string(views).expect("views"));
        let [a, b] = [a, b].map(|path| {
            let mut s = HostShader { dxil: std::fs::read(path).expect("replacement"), ..translated.clone() };
            s.root_srvs.extend((0..sites::RTAS_VIEWS).map(|k| sites::SLOT_RTAS + k));
            s.root_srvs.sort_unstable();
            s.root_srvs.dedup();
            s.root_uavs.extend([sites::SLOT_RTAS, sites::SLOT_RTAS + 1, SLOT_COUNTS, SLOT_POSITIONS]);
            s.root_uavs.sort_unstable();
            s.root_uavs.dedup();
            s
        });
        let (mut wrote, mut apart, mut racing) = (0, 0, 0);
        for case in 0..cases {
            let leaves = Some(Leaves { budget: 250, tree: 0, three: false, cut: true, both: false, flat: false });
            VARY.set(Vary { seed: case + 1, wide: case % 2 == 1, y, walk: true, leaves, ..Vary::default() });
            let go = |s: &HostShader| run(&host, s, &list, x, 1).unwrap_or_else(|e| panic!("{name} case {case}: {e}"));
            let (one, again, other) = (go(&a), go(&a), go(&b));
            for (k, (n, o)) in one.outputs.iter().enumerate() {
                let held: Vec<u8> = (0..o.len() / 4).flat_map(|i| word(&list[*n], *n, i).to_le_bytes()).collect();
                let e = exact_view(list[*n].kind, &held, &[o, &again.outputs[k].1], &other.outputs[k].1);
                wrote += e.touched;
                racing += e.racing;
                if (e.differ > 0 && !e.order_only) || e.set_differs {
                    apart += e.differ.max(1);
                }
            }
        }
        eprintln!("{name}: {wrote} units written, {apart} apart, {racing} that one build alone does not repeat; must be {want}");
        if wrote == 0 || (want == "same") != (apart == 0) {
            bad.push(name.to_owned());
        }
    }
    VARY.set(Vary::default());
    assert!(bad.is_empty(), "not as they must be: {bad:?}");
}
