//! DC-NATIVE-2: the native GI gathers, probe resolve and tiled cascaded shadow programs against
//! their translations, on the device (`shaders/native/<hash>.compute.hlsl`,
//! `crates/larp-gpu/src/native.rs`).
//!
//! The console containers are the title's and stay outside the tree:
//! `LARP_NATIVE_DIR=<folder of <hash16>.cdxil>` (cut from the pipeline book, created-shaders.bin),
//! `cargo test -p larp-shader --lib native_dc2 -- --ignored --nocapture --test-threads=1`.
//!
//! The harness binds what the TRANSLATION binds, found in its own DXIL (`dxc -dumpbin`): every
//! heap handle made from a list word of table 0 or 1 (user data 4 / 5) at a fixed byte offset,
//! with the type the translation gives it (Texture2D<float4|uint4>, Texture2DArray, typed buffers,
//! RWTexture2D, RW typed buffers). Every other list entry the program reads is a raw view of
//! constant bytes (its constant views and raw buffers: the translation reads both as
//! ByteAddressBuffer at the slot in the word, top bit clear). Inputs are synthetic (per program,
//! `Fill`); every written view starts as a sentinel, so "written" is observed, not assumed. A run
//! is a list of programs (with a UAV barrier between them) on fresh resources; its result is every
//! written view's bytes.

use std::collections::BTreeMap;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::HostShader;
use super::host::Host;
use crate::native::RootType;

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// The view heap a launch on this card makes (the variant the layer picks by the heap's size).
pub(super) const HEAP: u32 = 1_000_000;
pub(super) const TITLE_LIMIT: u32 = HEAP - 1 - 1 - (1 << 17) - (1 << 18);
const HEAP_VIEW_SLOT: u32 = TITLE_LIMIT + 1;

/// Translates `container` as a launch on a 32-lane host does.
pub(super) fn translate_as_launched(container: &[u8]) -> HostShader {
    super::shader::set_view_heap_limit(HEAP - 1);
    super::shader::set_view_title_limit(TITLE_LIMIT);
    super::lower::set_host_max_wave(32);
    super::translate(container).expect("translate")
}

/// The programs of this task.
pub(super) const PROGRAMS: [&str; 9] = [
    "940c2635dc1312f4",
    "2dc364df5d3278b8",
    "8cb27ccf2d50c606",
    "34fb51b8a0312e82",
    "be6ce5d849d51127",
    "922e1d0ee1e19a85",
    "191ecaed66eea3b1",
    "ab5455fc6abb804f",
    "804b342cb4b9d1e9",
];

fn dir() -> std::path::PathBuf {
    std::path::PathBuf::from(env("LARP_NATIVE_DIR").expect("LARP_NATIVE_DIR names the folder of <hash>.cdxil"))
}

pub(super) fn dxc_path() -> std::path::PathBuf {
    if let Some(d) = env("DXC") {
        return d.into();
    }
    let kits = std::path::Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let mut found: Vec<std::path::PathBuf> = std::fs::read_dir(kits)
        .into_iter()
        .flatten()
        .flatten()
        .map(|v| v.path().join("x64").join("dxc.exe"))
        .filter(|p| p.is_file())
        .collect();
    found.sort();
    found.pop().unwrap_or_else(|| "dxc".into())
}

pub(super) fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("dc-native-2-{}-{name}", std::process::id()))
}

/// `dxil` as `dxc -dumpbin` lists it.
pub(super) fn dumpbin(dxil: &[u8]) -> String {
    let p = tmp("dump.dxil");
    std::fs::write(&p, dxil).expect("write");
    let run = std::process::Command::new(dxc_path()).arg("-dumpbin").arg(&p).output().expect("dxc");
    let _ = std::fs::remove_file(&p);
    assert!(run.status.success(), "dxc -dumpbin: {}", String::from_utf8_lossy(&run.stderr));
    String::from_utf8_lossy(&run.stdout).into_owned()
}

/// The native source of `hash` compiled as `crates/larp-gpu/build.rs` compiles it, with `defines`.
pub(super) fn native(hash: &str, defines: &[&str]) -> Vec<u8> {
    native_from("native", hash, defines)
}

/// VODKA-PORT-1: the same compile, from `shaders/<folder>/` (the vodka replacements live in
/// `shaders/replace-vodka/`; their fused form is what the production replace-folder build ships).
pub(super) fn native_from(folder: &str, hash: &str, defines: &[&str]) -> Vec<u8> {
    native_at(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../shaders/{folder}/{hash}.compute.hlsl")), defines)
}

/// The same compile, of the source at `src`.
pub(super) fn native_at(src: &std::path::Path, defines: &[&str]) -> Vec<u8> {
    let hash = src.file_name().and_then(|n| n.to_str()).expect("a name");
    let text = std::fs::read_to_string(src).unwrap_or_else(|e| panic!("{}: {e}", src.display()));
    let out = tmp(&format!("{hash}-{}.dxil", defines.join("_").replace(['-', '=', ' '], "")));
    let mut cmd = std::process::Command::new(dxc_path());
    cmd.args(["-nologo", "-T", "cs_6_6", "-E", "main", "-HV", "2021", "-enable-16bit-types", "-O3", "-Qstrip_reflect", "-Qstrip_debug"]);
    // As the build scripts: every replacement is strict, and so is a native program (or only its exact
    // variants) that asks for it.
    let replacement = src.parent().and_then(|d| d.file_name()).is_some_and(|d| d.to_string_lossy().starts_with("replace"));
    let all = replacement || text.contains("// native: all-gis");
    if all || text.contains("// native: exact-gis") && defines.iter().any(|d| *d == "NATIVE_EXACT") {
        cmd.arg("-Gis");
    }
    cmd.arg(format!("-DLARP_VIEW_HEAP_SIZE={HEAP}u"));
    for d in defines {
        cmd.arg(format!("-D{d}"));
    }
    let run = cmd.arg(src).arg("-Fo").arg(&out).output().expect("dxc");
    assert!(run.status.success(), "dxc {hash} {defines:?}: {}", String::from_utf8_lossy(&run.stderr));
    let bytes = std::fs::read(&out).expect("dxil");
    let _ = std::fs::remove_file(&out);
    bytes
}

/// What the translation makes of a list entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Ty {
    TexF,
    TexU,
    TexArrF,
    BufF,
    RwTexF,
    RwBufF,
    /// A raw view (ByteAddressBuffer): constants and raw buffers.
    Raw,
    /// VODKA-PORT-1: a 3-D float4 texture UAV (a25ed0e3 Poisson src/dst).
    RwTex3F,
    /// VODKA-PORT-1: a raw byte-address UAV (eae3498e classification counts).
    RwRaw,
}

impl Ty {
    fn written(self) -> bool {
        matches!(self, Ty::RwTexF | Ty::RwBufF | Ty::RwTex3F | Ty::RwRaw)
    }
    fn of(name: &str) -> Option<Ty> {
        Some(match name {
            "Texture2D<4xF32>" => Ty::TexF,
            "Texture2D<4xU32>" => Ty::TexU,
            "Texture2DArray<4xF32>" => Ty::TexArrF,
            "TypedBuffer<4xF32>" => Ty::BufF,
            "RWTexture2D<4xF32>" => Ty::RwTexF,
            "RWTypedBuffer<4xF32>" => Ty::RwBufF,
            "ByteAddressBuffer" => Ty::Raw,
            "RWTexture3D<4xF32>" => Ty::RwTex3F,
            "RWByteAddressBuffer" => Ty::RwRaw,
            _ => return None,
        })
    }
}

/// The list entries the translation reads through typed handles: (table: 0 for user data 4, 1
/// for 5; entry = byte offset / 32) -> type. Found by following each heap handle's index back to
/// `UMin(word of t252 at ((ud + offset) >> 5) << 2, null slot)`.
pub(super) fn typed_entries(ir: &str) -> BTreeMap<(u32, u32), Ty> {
    let mut defs: BTreeMap<&str, &str> = BTreeMap::new();
    for line in ir.lines() {
        let l = line.trim_start();
        if let Some((name, rest)) = l.split_once(" = ")
            && name.starts_with('%')
            && !name.contains(' ')
        {
            defs.insert(name, rest);
        }
    }
    let arg = |s: &str, after: &str| -> Option<String> {
        let i = s.find(after)? + after.len();
        Some(s[i..].split([',', ')', ' ']).next()?.to_owned())
    };
    // The user-data dword a value is (extractvalue of cbufferLoadLegacy of row r, element e).
    let ud_of = |v: &str| -> Option<u32> {
        let d = defs.get(v)?;
        let rest = d.strip_prefix("extractvalue %dx.types.CBufRet.i32 ")?;
        let (src, e) = rest.split_once(", ")?;
        let c = defs.get(src)?;
        let row = arg(c, "i32 59, %dx.types.Handle ")
            .and_then(|_| c.rsplit("i32 ").next()?.trim_end_matches(')').split(')').next()?.parse::<u32>().ok())?;
        Some(row * 4 + e.trim().parse::<u32>().ok()?)
    };
    let table_of = |idx: &str| -> Option<(u32, u32)> {
        let mut v = idx.to_owned();
        let mut d = *defs.get(v.as_str())?;
        if d.contains("binary.i32(i32 40") && d.contains("2147483584") {
            v = arg(d, "binary.i32(i32 40, i32 ")?;
            d = defs.get(v.as_str())?;
        }
        let s = d.strip_prefix("shl i32 ")?.split(',').next()?.to_owned();
        let d = defs.get(s.as_str())?.strip_prefix("lshr i32 ")?.split(',').next()?.to_owned();
        let d = defs.get(d.as_str())?;
        let (ud, off) = match d.strip_prefix("add i32 ") {
            Some(r) => {
                let (a, b) = r.split_once(", ")?;
                (ud_of(a)?, b.trim().parse::<u32>().ok()?)
            }
            None => return None,
        };
        Some((ud, off))
    };
    let mut heap_index: BTreeMap<&str, String> = BTreeMap::new();
    for (name, d) in &defs {
        if d.contains("@dx.op.createHandleFromHeap(i32 218, i32 ") {
            heap_index.insert(name, arg(d, "createHandleFromHeap(i32 218, i32 ").unwrap_or_default());
        }
    }
    let mut out = BTreeMap::new();
    for d in defs.values() {
        if !d.contains("@dx.op.annotateHandle(i32 216") {
            continue;
        }
        let Some(h) = arg(d, "annotateHandle(i32 216, %dx.types.Handle ") else { continue };
        let Some(idx) = heap_index.get(h.as_str()) else { continue };
        let Some(ty) = d.split("resource: ").nth(1).and_then(|n| Ty::of(n.trim())) else { continue };
        if ty == Ty::Raw {
            continue;
        }
        // UMin(bitcast(extract(rawBufferLoad(t252, at))), 999999)
        let Some(i) = defs.get(idx.as_str()) else { continue };
        let Some(x) = arg(i, "binary.i32(i32 40, i32 ") else { continue };
        let Some(b) = defs.get(x.as_str()).and_then(|b| b.strip_prefix("bitcast float ")) else { continue };
        let b = b.split(' ').next().unwrap_or_default();
        let Some(e) = defs.get(b).and_then(|e| e.strip_prefix("extractvalue %dx.types.ResRet.f32 ")) else { continue };
        let e = e.split(',').next().unwrap_or_default();
        let Some(l) = defs.get(e) else { continue };
        let Some(at) = arg(l, "rawBufferLoad.f32(i32 139, %dx.types.Handle ").and_then(|_| {
            let i = l.find("rawBufferLoad.f32(i32 139, %dx.types.Handle ")?;
            l[i..].split(", i32 ").nth(1).map(|s| s.split([',', ')']).next().unwrap_or_default().to_owned())
        }) else {
            continue;
        };
        let Some((ud, off)) = table_of(&at) else { continue };
        if !(4..=5).contains(&ud) || off % 32 != 0 {
            continue;
        }
        let key = (ud - 4, off / 32);
        let prev = out.insert(key, ty);
        assert!(prev.is_none() || prev == Some(ty), "entry {key:?} typed both {prev:?} and {ty:?}");
    }
    out
}

/// Prints each program's translated interface and its typed entries, and writes its DXIL beside
/// the container (`<hash>.translated.dxil`).
#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR: run by hand"]
fn native_dc2_interfaces() {
    let dir = dir();
    for h in PROGRAMS {
        let Ok(c) = std::fs::read(dir.join(format!("{h}.cdxil"))) else {
            eprintln!("{h}: no container");
            continue;
        };
        let t = translate_as_launched(&c);
        let typed = typed_entries(&dumpbin(&t.dxil));
        let console = crate::Container::parse(&c)
            .ok()
            .and_then(|c| c.part(crate::FourCC::DXIL).map(|p| p.data.to_vec()))
            .and_then(|d| crate::native_programs(&d).ok())
            .map(|ps| {
                ps.iter()
                    .filter_map(|p| match p.io {
                        crate::native::StageIo::Cs(cs) => Some((cs.threads, cs.rsrc2)),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        eprintln!("{h}: console (threads, rsrc2) {console:?}; sampler words {:?}; static {:?}", t.samplers, t.static_samplers);
        eprintln!(
            "{h}: dxil {} B; user data {:?}; root cbv {:?} srv {:?} uav {:?}; indexed {}; samplers {}; half {:?}; slot views {:?}; constant reads {:?}; typed {:?}",
            t.dxil.len(),
            t.user_data.iter().map(|u| (u.index, u.root, u.slot, u.dword)).collect::<Vec<_>>(),
            t.root_cbvs,
            t.root_srvs,
            t.root_uavs,
            t.root_indexed_views.len(),
            t.samplers.len(),
            t.half_views,
            t.slot_views,
            t.constant_reads,
            typed,
        );
        std::fs::write(dir.join(format!("{h}.translated.dxil")), &t.dxil).expect("write");
    }
}

// ---------------------------------------------------------------------------------------------
// Synthetic inputs and the device run.
// ---------------------------------------------------------------------------------------------

/// A small deterministic generator.
#[derive(Clone)]
pub(super) struct Rng(u64);
impl Rng {
    /// VODKA-PORT-1: a seeded generator (the field is private to this module).
    pub(super) fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub(super) fn u(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    pub(super) fn f(&mut self, lo: f32, hi: f32) -> f32 {
        // (31 bits: over the whole of u32 only the lower half of the range came out)
        lo + (hi - lo) * (self.u() as f32 / 0x7fff_ffff as f32)
    }
}

/// The contents of one list entry's view.
#[derive(Clone)]
pub(super) enum Data {
    /// A 2-D texture (or array of `layers`), w x h, four 32-bit channels a texel.
    Tex { w: u32, h: u32, layers: u32, texels: Vec<[u32; 4]> },
    /// A typed buffer of four 32-bit channels an element.
    Buf(Vec<[u32; 4]>),
    /// Raw bytes (as dwords).
    Raw(Vec<u32>),
    /// VODKA-PORT-1: a 3-D texture, w x h x d, four 32-bit channels a texel (z-major slabs).
    Tex3D { w: u32, h: u32, d: u32, texels: Vec<[u32; 4]> },
}

/// The inputs of one case: per list entry (table, entry) its type and data, the dispatch, and
/// the user data the case sets beyond the tables (group base etc.).
#[derive(Clone)]
pub(super) struct Case {
    pub(super) name: String,
    pub(super) views: BTreeMap<(u32, u32), (Ty, Data)>,
    pub(super) groups: (u32, u32, u32),
    /// User-data dwords set by the case: (dword, value).
    pub(super) ud: Vec<(u32, u32)>,
    /// Constant views (a list word with the top bit set): the bytes the program reads through the
    /// heap's raw constant view at `word << 4`, per entry. The run gives each a 4 KiB region of
    /// that view and writes the word `0x8000_0000 | (region >> 4)` into the list.
    pub(super) heap_consts: BTreeMap<(u32, u32), Vec<u32>>,
}

/// `LARP_INTEGER_VIEWS=table:entry,...` (a run of one program): these textures get an integer view, as the title gives
/// its packed words, where the program itself names a float one. A gather through it keeps the word.
fn integer_view(k: (u32, u32)) -> bool {
    std::env::var("LARP_INTEGER_VIEWS").is_ok_and(|v| v.split(',').any(|e| e.trim() == format!("{}:{}", k.0, k.1)))
}

/// The sentinel every written view starts as: a NaN with a payload no program writes.
pub(super) const SENTINEL: u32 = 0x7fa5_a5a5;

/// Every entry the program reads: typed ones from the IR, raw ones from its constant reads and
/// its console layout (`raw`: entries read through raw handles, given by the program's fill).
pub(super) fn base_case(
    name: &str,
    typed: &BTreeMap<(u32, u32), Ty>,
    raw: &[(u32, u32)],
    w: u32,
    h: u32,
    seed: u64,
    texel: &mut dyn FnMut(&mut Rng, (u32, u32), Ty) -> [u32; 4],
) -> Case {
    let mut rng = Rng(seed);
    let mut views = BTreeMap::new();
    for (&k, &ty) in typed {
        let data = match ty {
            Ty::TexF | Ty::TexU | Ty::TexArrF => {
                let layers = if ty == Ty::TexArrF { 4 } else { 1 };
                Data::Tex { w, h, layers, texels: (0..w * h * layers).map(|_| texel(&mut rng, k, ty)).collect() }
            }
            Ty::RwTexF => Data::Tex { w, h, layers: 1, texels: vec![[SENTINEL; 4]; (w * h) as usize] },
            Ty::BufF => Data::Buf((0..4096).map(|_| texel(&mut rng, k, ty)).collect()),
            Ty::RwBufF => Data::Buf(vec![[SENTINEL; 4]; 65536]),
            Ty::Raw => Data::Raw((0..1024).map(|_| rng.f(0.25, 2.0).to_bits()).collect()),
            // VODKA-PORT-1: 3-D UAV output starts as a sentinel slab (depth set by the case fill);
            // raw UAV output starts as sentinel dwords (the program's uint stores overwrite them).
            Ty::RwTex3F => Data::Tex3D { w, h, d: 8, texels: vec![[SENTINEL; 4]; (w * h * 8) as usize] },
            Ty::RwRaw => Data::Raw(vec![SENTINEL; 4096]),
        };
        views.insert(k, (ty, data));
    }
    for &k in raw {
        views.entry(k).or_insert_with(|| (Ty::Raw, Data::Raw((0..1024).map(|_| rng.f(0.25, 2.0).to_bits()).collect())));
    }
    Case { name: name.to_owned(), views, groups: (1, 1, 1), ud: Vec::new(), heap_consts: BTreeMap::new() }
}

/// What a run left: every written view's dwords, by entry; card time a repetition.
pub(super) struct Out {
    pub(super) written: BTreeMap<(u32, u32), Vec<u32>>,
    /// Check mode's record (when a scratch was bound).
    pub(super) record: [u32; 16],
    pub(super) us: f64,
}

/// Heap slot of list entry (t, e): tables 0 and 1 get slots 16.. and 1024.. .
fn slot_of(t: u32, e: u32) -> u32 {
    16 + t * 1008 + e
}
pub(super) const SLOT_SCRATCH: u32 = 4000;

thread_local! {
    /// COMPUTE-1, the planted fault: a table entry in user data names another view of its type, a view's shift is 4.
    pub(super) static PLANT_WORDS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The next entry of `case` of the type of `key`'s (itself where there is no other).
fn other_entry(case: &Case, key: (u32, u32)) -> (u32, u32) {
    let Some((ty, _)) = case.views.get(&key) else { return key };
    let same = |r: (&(u32, u32), &(Ty, Data))| (r.1.0 == *ty).then_some(*r.0);
    case.views.range((std::ops::Bound::Excluded(key), std::ops::Bound::Unbounded)).find_map(same).or_else(|| case.views.iter().find_map(same)).unwrap_or(key)
}
pub(super) const SCRATCH_BYTES: u64 = 64 << 20;

fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, uav: bool) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: valid descriptions and out pointer.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }.expect("CreateCommittedResource");
    r.expect("resource")
}

fn upload(device: &ID3D12Device, bytes: &[u8]) -> ID3D12Resource {
    let r = buffer(device, bytes.len() as u64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    // SAFETY: a mapped upload buffer of at least `bytes.len()` bytes.
    unsafe {
        let mut at = std::ptr::null_mut();
        r.Map(0, None, Some(&mut at)).expect("Map");
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at.cast::<u8>(), bytes.len());
        r.Unmap(0, None);
    }
    r
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    }
}

fn transition(r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer the barrier never releases.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: from,
                StateAfter: to,
            }),
        },
    }
}

fn dwords(v: &[[u32; 4]]) -> Vec<u8> {
    v.iter().flat_map(|t| t.iter().flat_map(|x| x.to_le_bytes())).collect()
}

/// VODKA-PORT-1: the shape of a written view, for its readback (2-D texels, 3-D slabs, or bytes).
#[derive(Clone, Copy)]
enum WShape {
    Tex2D(u32, u32),
    Tex3D(u32, u32, u32),
    Buf,
}

/// Runs `programs` in order (UAV barrier between) `reps` times on fresh resources made from
/// `case`. `check` binds the scratch at its slot and sets user-data dword `check.0` to the check
/// word (slot | number << 21) the native check and compare variants read.
pub(super) fn run(
    host: &Host,
    root: &ID3D12RootSignature,
    t: &HostShader,
    programs: &[&ID3D12PipelineState],
    case: &Case,
    reps: u32,
    check: Option<(u32, u32)>,
) -> Out {
    let device = &host.device;
    let e = |err: windows::core::Error| {
        let mut text = err.to_string();
        if let Ok(queue) = windows::core::Interface::cast::<ID3D12InfoQueue>(device) {
            unsafe {
                for i in 0..queue.GetNumStoredMessages() {
                    let mut len = 0usize;
                    let _ = queue.GetMessage(i, None, &mut len);
                    let mut buffer = vec![0u64; len.div_ceil(8)];
                    let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    if queue.GetMessage(i, Some(message), &mut len).is_ok() {
                        let m = &*message;
                        let bytes = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength.saturating_sub(1));
                        text.push_str(" | ");
                        text.push_str(&String::from_utf8_lossy(bytes));
                    }
                }
                queue.ClearStoredMessages();
            }
        }
        text
    };
    let go = || -> Result<Out, String> {
        // SAFETY: D3D12 calls on live objects with valid descriptions; every resource outlives
        // the list's execution, which is waited for.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).map_err(e)?;
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
            let cl: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(e)?;
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: HEAP,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(e)?;
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            let at = |slot: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot as usize * step };
            let raw_srv = |n: u32| D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: n, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
                },
            };
            let zeros = buffer(device, 1 << 20, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false);
            for slot in [0, HEAP - 1] {
                device.CreateShaderResourceView(&zeros, Some(&raw_srv(1 << 18)), at(slot));
            }
            // The heap's raw constant view (HEAP_VIEW_SLOT): each constant-view entry of the case
            // gets a 4 KiB region; its list word is 0x8000_0000 | (region >> 4), so word << 4 is the
            // region's byte offset, as the translation and the native code both read it.
            let const_bytes = (case.heap_consts.len() * 4096).max(1 << 20);
            let mut const_data = vec![0u8; const_bytes];
            for (i, v) in case.heap_consts.values().enumerate() {
                let at = i * 4096;
                for (j, w) in v.iter().enumerate() {
                    let o = at + j * 4;
                    if o + 4 <= const_data.len() {
                        const_data[o..o + 4].copy_from_slice(&w.to_le_bytes());
                    }
                }
            }
            let consts = upload(device, &const_data);
            device.CreateShaderResourceView(&consts, Some(&raw_srv((const_bytes / 4) as u32)), at(HEAP_VIEW_SLOT));
            let mut keep: Vec<ID3D12Resource> = vec![zeros, consts];
            let mut written: Vec<((u32, u32), ID3D12Resource, u64, WShape)> = Vec::new();
            for (&(tb, en), (ty, data)) in &case.views {
                let slot = slot_of(tb, en);
                match (ty, data) {
                    (Ty::TexF | Ty::TexU | Ty::TexArrF | Ty::RwTexF, Data::Tex { w, h, layers, texels }) => {
                        let fmt = if *ty == Ty::TexU || integer_view((tb, en)) { DXGI_FORMAT_R32G32B32A32_UINT } else { DXGI_FORMAT_R32G32B32A32_FLOAT };
                        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                        let desc = D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: u64::from(*w),
                            Height: *h,
                            DepthOrArraySize: *layers as u16,
                            MipLevels: 1,
                            Format: fmt,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Flags: if *ty == Ty::RwTexF { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
                            ..Default::default()
                        };
                        let mut r: Option<ID3D12Resource> = None;
                        device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut r).map_err(e)?;
                        let r = r.ok_or("texture")?;
                        let pitch = u64::from(*w) * 16;
                        let aligned = pitch.next_multiple_of(256);
                        let mut bytes = vec![0u8; (aligned * u64::from(*h) * u64::from(*layers)) as usize];
                        for l in 0..*layers {
                            for y in 0..*h {
                                let row = &texels[((l * h + y) * w) as usize..((l * h + y + 1) * w) as usize];
                                let o = ((u64::from(l) * u64::from(*h) + u64::from(y)) * aligned) as usize;
                                bytes[o..o + pitch as usize].copy_from_slice(&dwords(row));
                            }
                        }
                        let up = upload(device, &bytes);
                        for l in 0..*layers {
                            let src = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: std::mem::transmute_copy(&up),
                                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                        Offset: u64::from(l) * u64::from(*h) * aligned,
                                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: fmt, Width: *w, Height: *h, Depth: 1, RowPitch: aligned as u32 },
                                    },
                                },
                            };
                            let dst = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: std::mem::transmute_copy(&r),
                                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: l },
                            };
                            cl.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                        }
                        if *ty == Ty::RwTexF {
                            cl.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                            let u = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                                Format: fmt,
                                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
                            };
                            device.CreateUnorderedAccessView(&r, None, Some(&u), at(slot));
                            written.push(((tb, en), r.clone(), u64::from(*w) * u64::from(*h) * 16, WShape::Tex2D(*w, *h)));
                        } else {
                            cl.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                            let s = D3D12_SHADER_RESOURCE_VIEW_DESC {
                                Format: fmt,
                                ViewDimension: if *ty == Ty::TexArrF { D3D12_SRV_DIMENSION_TEXTURE2DARRAY } else { D3D12_SRV_DIMENSION_TEXTURE2D },
                                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                                Anonymous: if *ty == Ty::TexArrF {
                                    D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                        Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: *layers, ..Default::default() },
                                    }
                                } else {
                                    D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } }
                                },
                            };
                            device.CreateShaderResourceView(&r, Some(&s), at(slot));
                        }
                        keep.push(up);
                        keep.push(r);
                    }
                    (Ty::BufF | Ty::RwBufF, Data::Buf(v)) => {
                        let bytes = dwords(v);
                        let rw = *ty == Ty::RwBufF;
                        let r = buffer(device, bytes.len() as u64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, rw);
                        let up = upload(device, &bytes);
                        cl.CopyBufferRegion(&r, 0, &up, 0, bytes.len() as u64);
                        if rw {
                            cl.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                            let u = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                    Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: v.len() as u32, ..Default::default() },
                                },
                            };
                            device.CreateUnorderedAccessView(&r, None, Some(&u), at(slot));
                            written.push(((tb, en), r.clone(), bytes.len() as u64, WShape::Buf));
                        } else {
                            cl.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                            let s = D3D12_SHADER_RESOURCE_VIEW_DESC {
                                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                    Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: v.len() as u32, ..Default::default() },
                                },
                            };
                            device.CreateShaderResourceView(&r, Some(&s), at(slot));
                        }
                        keep.push(up);
                        keep.push(r);
                    }
                    // VODKA-PORT-1: a 3-D float4 texture UAV (a25ed0e3). Upload z-major slabs,
                    // bind a TEXTURE3D UAV, read every slab back (the written bytes are z*h*w texels).
                    (Ty::RwTex3F, Data::Tex3D { w, h, d, texels }) => {
                        let fmt = DXGI_FORMAT_R32G32B32A32_FLOAT;
                        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                        let desc = D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                            Width: u64::from(*w),
                            Height: *h,
                            DepthOrArraySize: *d as u16,
                            MipLevels: 1,
                            Format: fmt,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                            ..Default::default()
                        };
                        let mut r: Option<ID3D12Resource> = None;
                        device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut r).map_err(|x| format!("3d CreateCommittedResource w{w} h{h} d{d}: {x}"))?;
                        let r = r.ok_or("texture3d")?;
                        let pitch = u64::from(*w) * 16;
                        let aligned = pitch.next_multiple_of(256);
                        let mut bytes = vec![0u8; (aligned * u64::from(*h) * u64::from(*d)) as usize];
                        for z in 0..*d {
                            for y in 0..*h {
                                let row = &texels[((z * h + y) * w) as usize..((z * h + y + 1) * w) as usize];
                                let o = ((u64::from(z) * u64::from(*h) + u64::from(y)) * aligned) as usize;
                                bytes[o..o + pitch as usize].copy_from_slice(&dwords(row));
                            }
                        }
                        let up = upload(device, &bytes);
                        // A 3-D texture has ONE subresource per mip (the whole volume): copy it in
                        // one placed-footprint region of Depth d (z-major slabs of RowPitch*Height).
                        let src = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&up),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                    Offset: 0,
                                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: fmt, Width: *w, Height: *h, Depth: *d, RowPitch: aligned as u32 },
                                },
                            },
                        };
                        let dst = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&r),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                        };
                        cl.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                        cl.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                        let u = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: fmt,
                            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_UAV { MipSlice: 0, FirstWSlice: 0, WSize: *d } },
                        };
                        device.CreateUnorderedAccessView(&r, None, Some(&u), at(slot));
                        written.push(((tb, en), r.clone(), aligned * u64::from(*h) * u64::from(*d), WShape::Tex3D(*w, *h, *d)));
                        keep.push(up);
                        keep.push(r);
                    }
                    // VODKA-PORT-1: a raw byte-address UAV (eae3498e counts). Upload the sentinel
                    // dwords, bind a RAW buffer UAV, read the bytes back.
                    (Ty::RwRaw, Data::Raw(v)) => {
                        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                        let r = buffer(device, bytes.len() as u64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, true);
                        let up = upload(device, &bytes);
                        cl.CopyBufferRegion(&r, 0, &up, 0, bytes.len() as u64);
                        cl.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                        let u = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: DXGI_FORMAT_R32_TYPELESS,
                            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: (bytes.len() / 4) as u32, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                            },
                        };
                        device.CreateUnorderedAccessView(&r, None, Some(&u), at(slot));
                        written.push(((tb, en), r.clone(), bytes.len() as u64, WShape::Buf));
                        keep.push(up);
                        keep.push(r);
                    }
                    (Ty::Raw, Data::Raw(v)) => {
                        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                        let r = upload(device, &bytes);
                        device.CreateShaderResourceView(&r, Some(&raw_srv((bytes.len() / 4) as u32)), at(slot));
                        keep.push(r);
                    }
                    _ => return Err(format!("entry {:?}: data does not match its type", (tb, en))),
                }
            }
            // The scratch of check mode.
            let scratch = buffer(device, SCRATCH_BYTES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: (SCRATCH_BYTES / 4) as u32, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                },
            };
            device.CreateUnorderedAccessView(&scratch, None, Some(&uav), at(SLOT_SCRATCH));
            // Lists: table 0 at byte 0, table 1 at byte 4096; a list word is its entry's slot
            // (top bit clear: a raw view) or a constant-view word (top bit set, region >> 4).
            let mut list = vec![0u32; 2048];
            for &(tb, en) in case.views.keys() {
                list[(tb * 1024 + en) as usize] = slot_of(tb, en);
            }
            for (i, &(tb, en)) in case.heap_consts.keys().enumerate() {
                list[(tb * 1024 + en) as usize] = 0x8000_0000u32 | ((i * 4096) >> 4) as u32;
            }
            let lists = upload(device, &list.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
            // Raw views' byte shifts (t253): all 0.
            let shifts = buffer(device, 8 << 20, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, false);
            cl.SetDescriptorHeaps(&[Some(heap.clone())]);
            cl.SetComputeRootSignature(root);
            let mut views: Vec<(u8, u8)> = t
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(t.root_srvs.iter().map(|&r| (r, 1)))
                .chain(t.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            for (k, &(reg, kind)) in views.iter().enumerate() {
                match (reg, kind) {
                    (super::shader::SLOT_TABLES, 1) => cl.SetComputeRootShaderResourceView(1 + k as u32, lists.GetGPUVirtualAddress()),
                    (super::shader::SLOT_SHIFTS, 1) => cl.SetComputeRootShaderResourceView(1 + k as u32, shifts.GetGPUVirtualAddress()),
                    // PROGRAMS-1: a table's constant view read through a root view of its own (`LARP_ROOT_VIEWS`):
                    // the case's bytes at 256, zeros after them to the end of what is read.
                    (reg, kind @ (0 | 1)) if super::is_direct_constant_slot(reg) => {
                        let d = t.direct_constants.iter().find(|d| d.root_slot == reg).ok_or("a direct slot of no constant view")?;
                        let key = (u32::from(d.table_param), d.entry);
                        let v = match (case.heap_consts.get(&key), case.views.get(&key)) {
                            (Some(v), _) | (None, Some((Ty::Raw, Data::Raw(v)))) => v,
                            _ => return Err(format!("root view {reg}: the case has no constants at {key:?}")),
                        };
                        let mut bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                        bytes.resize(bytes.len().max(d.end as usize).next_multiple_of(256), 0);
                        let r = upload(device, &bytes);
                        if kind == 0 {
                            cl.SetComputeRootConstantBufferView(1 + k as u32, r.GetGPUVirtualAddress());
                        } else {
                            cl.SetComputeRootShaderResourceView(1 + k as u32, r.GetGPUVirtualAddress());
                        }
                        keep.push(r);
                    }
                    other => return Err(format!("root view {other:?}: not made here")),
                }
            }
            let mut ud = vec![0u32; t.user_data_dwords().max(8) as usize];
            for u in &t.user_data {
                ud[u.index as usize] = match u.root {
                    RootType::Table => u32::from(u.slot) * 4096 * 8,
                    // COMPUTE-1: table entries in user data
                    RootType::Other(super::USER_TABLE_WORD) => {
                        let key = (u32::from(u.slot), u.dword / 8);
                        let key = if PLANT_WORDS.get() { other_entry(case, key) } else { key };
                        list[(key.0 * 1024 + key.1) as usize]
                    }
                    RootType::Other(super::USER_TABLE_SHIFT) => if PLANT_WORDS.get() { 4 } else { 0 },
                    _ => 0,
                };
            }
            for &(d, v) in &case.ud {
                ud[d as usize] = v;
            }
            if let Some((d, word)) = check {
                ud[d as usize] = word;
            }
            cl.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            let stamps: ID3D12QueryHeap = {
                let mut q: Option<ID3D12QueryHeap> = None;
                device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut q).map_err(e)?;
                q.ok_or("query heap")?
            };
            let stamp_back = buffer(device, 16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
            cl.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            for r in 0..reps.max(1) {
                for (i, p) in programs.iter().enumerate() {
                    if i > 0 || r > 0 {
                        cl.ResourceBarrier(&[uav_barrier()]);
                    }
                    cl.SetPipelineState(*p);
                    cl.Dispatch(case.groups.0, case.groups.1, case.groups.2);
                }
            }
            cl.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            cl.ResolveQueryData(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &stamp_back, 0);
            cl.ResourceBarrier(&[uav_barrier()]);
            let total: u64 = written.iter().map(|w| w.2.next_multiple_of(512) * 2).sum::<u64>() + 64;
            let back = buffer(device, total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
            let mut offs = Vec::new();
            let mut o = 0u64;
            for (_, r, bytes, tex) in &written {
                cl.ResourceBarrier(&[transition(r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                match tex {
                    WShape::Tex2D(w, h) => {
                        let pitch = (u64::from(*w) * 16).next_multiple_of(256);
                        let dst = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&back),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                    Offset: o,
                                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                                        Width: *w,
                                        Height: *h,
                                        Depth: 1,
                                        RowPitch: pitch as u32,
                                    },
                                },
                            },
                        };
                        let src = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(r),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                        };
                        cl.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                        offs.push((o, pitch, *w, *h));
                        o += (pitch * u64::from(*h)).next_multiple_of(512);
                    }
                    // VODKA-PORT-1: read the whole volume back in one region (Depth d), z-major
                    // (h*d rows of w texels at RowPitch); a 3-D texture has one subresource per mip.
                    WShape::Tex3D(w, h, d) => {
                        let pitch = (u64::from(*w) * 16).next_multiple_of(256);
                        let slab = (pitch * u64::from(*h) * u64::from(*d)).next_multiple_of(512);
                        let dst = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&back),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                    Offset: o,
                                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                                        Width: *w,
                                        Height: *h,
                                        Depth: *d,
                                        RowPitch: pitch as u32,
                                    },
                                },
                            },
                        };
                        let src = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(r),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                        };
                        cl.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                        offs.push((o, pitch, *w, *h * *d));
                        o += slab;
                    }
                    WShape::Buf => {
                        cl.CopyBufferRegion(&back, o, r, 0, *bytes);
                        offs.push((o, *bytes, (*bytes / 16) as u32, 1));
                        o += bytes.next_multiple_of(512);
                    }
                }
            }
            cl.ResourceBarrier(&[transition(&scratch, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let number = check.map_or(0, |c| c.1 >> 21);
            cl.CopyBufferRegion(&back, o, &scratch, u64::from(number % 1024) * 64, 64);
            cl.Close().map_err(e)?;
            queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&cl).map_err(e)?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(e)?;
            queue.Signal(&fence, 1).map_err(e)?;
            while fence.GetCompletedValue() < 1 {
                if device.GetDeviceRemovedReason().is_err() {
                    return Err(format!("device removed: {:?}", device.GetDeviceRemovedReason()));
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let us = {
                let mut p = std::ptr::null_mut();
                stamp_back.Map(0, None, Some(&mut p)).map_err(e)?;
                let s = std::slice::from_raw_parts(p.cast::<u64>(), 2);
                let ticks = s[1].saturating_sub(s[0]);
                stamp_back.Unmap(0, None);
                let hz = queue.GetTimestampFrequency().map_err(e)?;
                ticks as f64 * 1e6 / hz as f64 / f64::from(reps.max(1))
            };
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(e)?;
            let base = p.cast::<u8>();
            let mut out = BTreeMap::new();
            for ((k, ..), (o, pitch, w, h)) in written.iter().zip(&offs) {
                let mut v = Vec::with_capacity((w * h * 4) as usize);
                for y in 0..*h {
                    let row = std::slice::from_raw_parts(base.add((*o + u64::from(y) * pitch) as usize).cast::<u32>(), (*w * 4) as usize);
                    v.extend_from_slice(row);
                }
                out.insert(*k, v);
            }
            let mut record = [0u32; 16];
            record.copy_from_slice(std::slice::from_raw_parts(base.add(o as usize).cast::<u32>(), 16));
            back.Unmap(0, None);
            drop(keep);
            Ok(Out { written: out, record, us })
        }
    };
    go().expect("device run")
}

/// The comparison of two runs' written views, float by float (every written dword is a 32-bit
/// float channel of an R32G32B32A32 view): equal bits, within `rel` (relative to the larger
/// magnitude, with an absolute floor `abs`), beyond, and class changes (NaN, infinity, or the
/// sentinel = not written, in one only).
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct Cmp {
    pub(super) values: u64,
    pub(super) written: u64,
    pub(super) equal: u64,
    pub(super) within: u64,
    pub(super) beyond: u64,
    pub(super) classes: u64,
    pub(super) max_rel: f32,
    /// GPU-RECOMPILE-1: the largest distance in last places of two differing finite values
    /// of one sign, whatever the tolerance (`max_rel` is updated only above `abs`, so its 0
    /// says nothing of the differences below that floor: DC-NATIVE-3 sec. 5).
    pub(super) max_ulp: u32,
    /// Values that differ in bits at all (within, beyond or class).
    pub(super) differ: u64,
}

pub(super) fn compare(a: &Out, b: &Out, rel: f32, abs: f32) -> Cmp {
    let mut c = Cmp::default();
    for (k, va) in &a.written {
        let vb = &b.written[k];
        for (&x, &y) in va.iter().zip(vb) {
            c.values += 1;
            if x != SENTINEL || y != SENTINEL {
                c.written += 1;
            }
            if x == y {
                c.equal += 1;
                continue;
            }
            c.differ += 1;
            let (fx, fy) = (f32::from_bits(x), f32::from_bits(y));
            if fx.is_finite() && fy.is_finite() && (x ^ y) >> 31 == 0 {
                c.max_ulp = c.max_ulp.max((x & 0x7FFF_FFFF).abs_diff(y & 0x7FFF_FFFF));
            }
            let cls = |v: u32, f: f32| if v == SENTINEL { 0 } else if f.is_nan() { 1 } else if f.is_infinite() { 2 } else { 3 };
            if cls(x, fx) != cls(y, fy) {
                c.classes += 1;
                continue;
            }
            if fx.is_nan() {
                c.within += 1;
                continue;
            }
            let d = (fx - fy).abs();
            let m = fx.abs().max(fy.abs());
            let r = if m > 0.0 { d / m } else { 0.0 };
            if d <= abs || r <= rel {
                c.within += 1;
            } else {
                c.beyond += 1;
            }
            if d > abs {
                c.max_rel = c.max_rel.max(r);
            }
        }
    }
    c
}

/// Of a run's written views: values written (not the sentinel), finite, and distinct.
pub(super) fn coverage(o: &Out) -> (u64, u64, u64, usize) {
    let (mut all, mut wrote, mut finite) = (0u64, 0u64, 0u64);
    let mut distinct = std::collections::BTreeSet::new();
    for v in o.written.values() {
        for &x in v {
            all += 1;
            if x != SENTINEL {
                wrote += 1;
                if f32::from_bits(x).is_finite() {
                    finite += 1;
                    if distinct.len() < 100_000 {
                        distinct.insert(x);
                    }
                }
            }
        }
    }
    (all, wrote, finite, distinct.len())
}

// ---------------------------------------------------------------------------------------------
// 34fb51b8a0312e82: the screen-probe temporal resolve.
// ---------------------------------------------------------------------------------------------

/// The raw-buffer entries (top-bit-clear words): cam, exp, prevExp.
const RAW_34FB: [(u32, u32); 3] = [(1, 0), (0, 23), (0, 38)];
const REL_34FB: f32 = 0.0078125;
const ABS_34FB: f32 = 0.0078125;

pub(super) fn set_tex(c: &mut Case, k: (u32, u32), w: u32, h: u32, texels: Vec<[u32; 4]>) {
    if let Some((_, Data::Tex { w: tw, h: th, texels: t, .. })) = c.views.get_mut(&k) {
        *tw = w;
        *th = h;
        *t = texels;
    }
}

pub(super) fn set_raw(c: &mut Case, k: (u32, u32), dwords: Vec<u32>) {
    if let Some((_, Data::Raw(v))) = c.views.get_mut(&k) {
        *v = dwords;
    }
}

/// VODKA-PORT-1: replace a 3-D texture entry's contents (z-major slabs).
pub(super) fn set_tex3(c: &mut Case, k: (u32, u32), w: u32, h: u32, d: u32, texels: Vec<[u32; 4]>) {
    if let Some((_, Data::Tex3D { w: tw, h: th, d: td, texels: t })) = c.views.get_mut(&k) {
        *tw = w;
        *th = h;
        *td = d;
        *t = texels;
    }
}

/// One case of the probe resolve: `mode` 0 base (history kept), 1 packed outputs, 2 disoccluded
/// (normal flips + depth steps, history dropped), 3 clear-heavy (depth 0 + tile mask), 4 reproj off.
pub(super) fn case_34fb(typed: &BTreeMap<(u32, u32), Ty>, w: u32, h: u32, seed: u64, mode: u32) -> Case {
    let mut c = base_case("34fb", typed, &RAW_34FB, w, h, seed, &mut |rng, _k, _ty| {
        [rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 1.0).to_bits(), 0]
    });
    c.groups = (w / 8, h / 4, 1);
    let mut rng = Rng(seed ^ 0x9e37);
    let n = (w * h) as usize;
    let pack = (mode == 1) as u32;
    let pack_spec = (mode == 1) as u32;
    let disocc = mode == 2;
    let reproj = (mode != 4) as u32;
    // Mode 8, only timed: what a frame mostly is, pieces of 32x32 pixels of one material, normal and signal
    // set, on one plane, all moving alike.
    let calm = mode == 8;
    let piece = |i: usize| if calm { (i / w as usize / 32) * 7 + i % w as usize / 32 } else { i };

    // Per-pixel state the fills share.
    let mut depth = vec![0f32; n];
    let mut linz = vec![0f32; n];
    let mut mat = vec![0u32; n];
    let mut class = vec![0u32; n];
    let mut oct = vec![[0f32; 2]; n];
    let mut rough = vec![0u32; n];
    let mut flags = vec![0u32; n];
    for i in 0..n {
        let d = if mode == 3 && i % 2 == 0 { 0.0 } else if calm { 0.3 + 0.4 * (i / w as usize) as f32 / h as f32 } else { rng.f(0.1, 0.9) };
        depth[i] = d;
        linz[i] = if d == 0.0 { 0.0 } else { 1.0 / (1.0 - d) };
        let m = [0u32, 1, 2, 3, 5, 64, 65, 4][piece(i) % 8];
        mat[i] = m;
        let id3 = m & 7;
        let id2 = m & 3;
        class[i] = if id2 == 1 { 1 } else if id3 == 2 { 2 } else if id3 == 3 || (m & 64) != 0 { 3 } else { 0 };
        // A random unit normal, oct-encoded to [0,1]^2.
        let mut own = Rng(seed ^ (piece(i) as u64 + 1).wrapping_mul(0x9e37_79b9));
        let from = if calm { &mut own } else { &mut rng };
        let (mut x, mut y, mut z) = (from.f(-1.0, 1.0), from.f(-1.0, 1.0), from.f(0.2, 1.0));
        let l = (x * x + y * y + z * z).sqrt();
        x /= l; y /= l; z /= l;
        let inv = 1.0 / (x.abs() + y.abs() + z.abs());
        let (mut ox, mut oy) = (x * inv, y * inv);
        if z < 0.0 {
            let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
            let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
            let (nx, ny) = ((1.0 - oy.abs()) * sx, (1.0 - ox.abs()) * sy);
            ox = nx; oy = ny;
        }
        oct[i] = [ox * 0.5 + 0.5, oy * 0.5 + 0.5];
        let at = piece(i);
        rough[i] = ((at % 8) as u32) << 4 | (at % 16) as u32 | (((at % 2) as u32) << 7);
        // (calm: the diffuse alone in half the pieces, with the specular in most others)
        flags[i] = if calm { [0u32, 4, 0, 4, 0, 4, 0, 12][at % 8] } else { [0u32, 4, 8, 12][at % 4] };
    }

    // depth (0,86)
    set_tex(&mut c, (0, 86), w, h, depth.iter().map(|d| [d.to_bits(), 0, 0, 0]).collect());
    // tile mask (0,56): tile (0,0) marked in the clear case.
    set_tex(&mut c, (0, 56), (w / 16).max(1), (h / 16).max(1), (0..(w / 16).max(1) * (h / 16).max(1)).map(|i| [if mode == 3 && i == 0 { 1u32 } else { 0 }, 0, 0, 0]).collect());
    // gbufMat (0,58): .y = matFlags.
    set_tex(&mut c, (0, 58), w, h, mat.iter().map(|m| [0, *m, 0, 0]).collect());
    // mv (0,65): small motion (in bounds); the disoccluded case keeps motion small so the reset
    // comes from the normal/depth rejection, not the bounds test.
    set_tex(&mut c, (0, 65), w, h, (0..n).map(|_| if calm { [0.0011f32.to_bits(), (-0.0007f32).to_bits(), 0, 0] } else { [rng.f(-0.002, 0.002).to_bits(), rng.f(-0.002, 0.002).to_bits(), 0, 0] }).collect());
    // expLut (0,80): .x = 1.
    set_tex(&mut c, (0, 80), w, h, vec![[1f32.to_bits(), 0, 0, 0]; n]);
    // prevDepth (1,1): the previous linear Z; a step where disoccluded.
    set_tex(&mut c, (1, 1), w, h, linz.iter().map(|z| [if disocc { z * 2.0 } else { z * rng.f(0.999, 1.001) }.to_bits(), 0, 0, 0]).collect());
    // gbufNorm (1,2): 24-bit packed 12+12 oct in RGB8.
    set_tex(&mut c, (1, 2), w, h, oct.iter().map(|o| {
        let qx = (o[0] * 4095.0).round() as u32;
        let qy = (o[1] * 4095.0).round() as u32;
        let n24 = qx | (qy << 12);
        let r = (n24 & 255) as f32 / 255.0;
        let g = ((n24 >> 8) & 255) as f32 / 255.0;
        let b = ((n24 >> 16) & 255) as f32 / 255.0;
        [r.to_bits(), g.to_bits(), b.to_bits(), 0]
    }).collect());
    // curTrans (1,3), prevSpec (1,5), curSpec (1,11), prevTrans (1,13), curDiff (1,15): radiance.
    for k in [(1, 3), (1, 5), (1, 11), (1, 13), (1, 15)] {
        set_tex(&mut c, k, w, h, (0..n).map(|i| {
            let v = rng.f(0.0, if k == (1, 15) { 4.0 } else { 2.0 });
            let z = if k == (1, 13) && i % 3 == 0 { 0.0 } else { v };
            [z.to_bits(), (z * 0.8).to_bits(), (z * 0.6).to_bits(), 0]
        }).collect());
    }
    // prevMeta (1,4): class<<6 | rough2<<4 | hist; class mismatch where disoccluded.
    set_tex(&mut c, (1, 4), w, h, (0..n).map(|i| {
        let cl = if disocc { (class[i] + 1) & 3 } else { class[i] };
        let w = (cl << 6) | (((rough[i] >> 4) & 3) << 4) | (4 + (i % 9) as u32);
        [w, 0, 0, 0]
    }).collect());
    // gbufRough (1,6): .x = roughWord bits.
    set_tex(&mut c, (1, 6), w, h, rough.iter().map(|r| [*r, 0, 0, 0]).collect());
    // halfDepthAo (1,7): .x AO = 1 (ao4 = 1, so the reprojection confidence stays above the
    // history-count threshold and the temporal blend is exercised), .y half depth (a step where
    // disoccluded).
    set_tex(&mut c, (1, 7), w, h, linz.iter().map(|z| [1f32.to_bits(), if disocc { z * 1.5 } else { *z }.to_bits(), 0, 0]).collect());
    // giFlags (1,8): .y = spec/trans bits.
    set_tex(&mut c, (1, 8), w, h, flags.iter().map(|f| [0, *f, 0, 0]).collect());
    // prevDiff (1,9): HDR radiance (exercises the sqrt blend).
    set_tex(&mut c, (1, 9), w, h, (0..n).map(|_| {
        let v = rng.f(0.0, 4.0);
        [v.to_bits(), (v * 0.9).to_bits(), (v * 0.7).to_bits(), 0]
    }).collect());
    // prevHalf (1,10), curHalf (1,12): packed 6-5-5.
    for k in [(1, 10), (1, 12)] {
        set_tex(&mut c, k, w, h, (0..n).map(|_| [rng.u() & 0xffff, 0, 0, 0]).collect());
    }
    // prevNorm (1,14): oct components; flipped where disoccluded (ndot < 0.75).
    set_tex(&mut c, (1, 14), w, h, oct.iter().map(|o| {
        let (x, y) = if disocc { (1.0 - o[0], 1.0 - o[1]) } else { (o[0], o[1]) };
        [x.to_bits(), y.to_bits(), 0, 0]
    }).collect());

    // Raw buffers: cam (1,0), exp (0,23), prevExp (0,38).
    let mut cam = vec![0u32; 1024];
    // +8 cam8 = (1, 0, 1, 0): linearZ = 1/(1-depth), rayDir.x = ndc.x.
    cam[2] = 1f32.to_bits(); cam[3] = 0f32.to_bits(); cam[4] = 1f32.to_bits(); cam[5] = 0f32.to_bits();
    // +24 cam24 = (0, 1, 0, 0): rayDir.y = ndc.y.
    cam[6] = 0f32.to_bits(); cam[7] = 1f32.to_bits(); cam[8] = 0f32.to_bits(); cam[9] = 0f32.to_bits();
    // +40 cam40 = (0, 0, 1): rayDir.z = 1.
    cam[10] = 0f32.to_bits(); cam[11] = 0f32.to_bits(); cam[12] = 1f32.to_bits();
    // +56 clearDepth.
    cam[14] = 100f32.to_bits();
    // +76 mvScale = (1, 1).
    cam[19] = 1f32.to_bits(); cam[20] = 1f32.to_bits();
    set_raw(&mut c, (1, 0), cam);
    set_raw(&mut c, (0, 23), vec![1f32.to_bits(), 1f32.to_bits()]);
    set_raw(&mut c, (0, 38), vec![1f32.to_bits()]);

    // Constant views.
    let mut cb_main = vec![0u32; 1024];
    // +16 screenParams = (W, H, 1/W, 1/H).
    cb_main[4] = (w as f32).to_bits(); cb_main[5] = (h as f32).to_bits();
    cb_main[6] = (1.0 / w as f32).to_bits(); cb_main[7] = (1.0 / h as f32).to_bits();
    // +32 (enableReproj, 0, 0, packFlag).
    cb_main[8] = reproj; cb_main[11] = pack;
    // +124 depthRejSlow.
    cb_main[31] = 8f32.to_bits();
    // +128 (0, maxHistA, maxHistB, normalRejParam).
    cb_main[33] = 16; cb_main[34] = 8; cb_main[35] = 1f32.to_bits();
    // +176 (0, 0, rampHi, rampLo): rampLo -1 so the roughness ramp is 1 and the reprojection
    // confidence stays positive (the depth penalty is then exercised, not zeroed away).
    cb_main[46] = 0f32.to_bits(); cb_main[47] = (-1f32).to_bits();
    // +208 useRoughDisocc.
    cb_main[55] = 1f32.to_bits();
    // +256 (0, 0, depthRejScale, depthBias).
    cb_main[66] = 16f32.to_bits(); cb_main[67] = 0.001f32.to_bits();
    // +336/352/368 prev ray rows (identity basis).
    cb_main[84] = 1f32.to_bits(); cb_main[89] = 1f32.to_bits(); cb_main[94] = 1f32.to_bits();
    // +400 (1, 0.5).
    cb_main[100] = 1f32.to_bits(); cb_main[101] = 0.5f32.to_bits();
    // +480 specHistScale.
    cb_main[122] = 1f32.to_bits();
    // +512 (W/2, H/2, roughMod slope 0 -> roughMod 1, confidence not scaled down).
    cb_main[128] = (w as f32 / 2.0).to_bits(); cb_main[129] = (h as f32 / 2.0).to_bits(); cb_main[130] = 0f32.to_bits();
    c.heap_consts.insert((1, 28), cb_main);
    let mut cb_tonemap = vec![0u32; 1024];
    cb_tonemap[36] = 1f32.to_bits(); // +144 tonemapScale
    cb_tonemap[168] = pack_spec;     // +672 packSpecFlag
    c.heap_consts.insert((0, 120), cb_tonemap);
    let mut cb_tile = vec![0u32; 1024];
    // +2520 tileEnable: on in the clear case (the tile mask path), off otherwise.
    cb_tile[630] = (mode == 3) as u32; cb_tile[631] = (mode == 3) as u32;
    c.heap_consts.insert((0, 123), cb_tile);
    let mut cb_prevvp = vec![0u32; 1024];
    // +416..464 rows r0..r3 (xyw): identity, so clipNdc = ndc and uvDiff ~ 0 at small motion.
    cb_prevvp[104] = 1f32.to_bits(); // r0.x
    cb_prevvp[109] = 1f32.to_bits(); // r1.y
    cb_prevvp[114] = 1f32.to_bits(); // r2.z
    cb_prevvp[119] = 1f32.to_bits(); // r3.w
    c.heap_consts.insert((1, 27), cb_prevvp);
    c
}

#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR: run by hand"]
fn native_dc2_34fb51b8_on_the_device() {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let container = std::fs::read(dir().join("34fb51b8a0312e82.cdxil")).expect("34fb51b8 container");
    let t = translate_as_launched(&container);
    let typed = typed_entries(&dumpbin(&t.dxil));
    let host = Host::new().expect("device");
    let (root, t_pso) = host.compute_pipeline(&t).expect("the translation's pipeline");
    let pso = |defs: &[&str]| host.compute_pipeline_with(&root, &native("34fb51b8a0312e82", defs)).expect("a native pipeline");
    let fused = pso(&[]);
    let exact = pso(&["NATIVE_EXACT"]);
    let planted1 = pso(&["NATIVE_PLANTED=1"]);
    let planted2 = pso(&["NATIVE_PLANTED=2"]);
    let check = pso(&["NATIVE_CHECK"]);
    let check_p1 = pso(&["NATIVE_CHECK", "NATIVE_PLANTED=1"]);
    let check_p2 = pso(&["NATIVE_CHECK", "NATIVE_PLANTED=2"]);
    let check_exact = pso(&["NATIVE_CHECK", "NATIVE_EXACT"]);
    let check_bits = pso(&["NATIVE_CHECK", "NATIVE_BITS"]);
    // A planted fault must fail the differential in at least one case that exercises it (a fresh
    // value carries no history, so the history faults are invisible there - as in the console).
    let (mut p1_caught, mut p2_caught, mut ck1_caught, mut ck2_caught) = (false, false, false, false);
    for mode in 0..5u32 {
        let case = case_34fb(&typed, 64, 32, 100 + u64::from(mode), mode);
        let tr = run(&host, &root, &t, &[&t_pso], &case, 1, None);
        let (all, wrote, finite, distinct) = coverage(&tr);
        eprintln!("case {mode} {}: {all} values, {wrote} written, {finite} finite, {distinct} distinct", case.name);
        assert!(wrote > 0, "case {mode}: the translation wrote nothing: the inputs do not reach its stores");
        let fu = run(&host, &root, &t, &[&fused], &case, 1, None);
        let cf = compare(&tr, &fu, REL_34FB, ABS_34FB);
        eprintln!("case {mode}: fused vs translation: {} values, {} equal, {} within, {} beyond, {} classes, max rel {:e}", cf.values, cf.equal, cf.within, cf.beyond, cf.classes, cf.max_rel);
        assert!(cf.beyond == 0 && cf.classes == 0, "case {mode}: native fused beyond tolerance or class change");
        let ex = run(&host, &root, &t, &[&exact], &case, 1, None);
        let ce = compare(&tr, &ex, REL_34FB, ABS_34FB);
        eprintln!("case {mode}: exact (-Gis) vs translation: {} beyond, {} classes, max rel {:e}", ce.beyond, ce.classes, ce.max_rel);
        assert!(ce.beyond == 0 && ce.classes == 0, "case {mode}: native exact beyond tolerance");
        // Planted faults MUST fail.
        let p1 = run(&host, &root, &t, &[&planted1], &case, 1, None);
        let c1 = compare(&tr, &p1, REL_34FB, ABS_34FB);
        eprintln!("case {mode}: planted 1 (halved diffuse): {} beyond, {} classes", c1.beyond, c1.classes);
        p1_caught |= c1.beyond > 0 || c1.classes > 0;
        let p2 = run(&host, &root, &t, &[&planted2], &case, 1, None);
        let c2 = compare(&tr, &p2, REL_34FB, ABS_34FB);
        eprintln!("case {mode}: planted 2 (1.5x diffuse): {} beyond, {} classes", c2.beyond, c2.classes);
        p2_caught |= c2.beyond > 0 || c2.classes > 0;
        // Check mode as the layer runs it: the translation first, then the check variant; the
        // title's texels restored, the record's counts the comparison's.
        let word = SLOT_SCRATCH | 5u32 << 21;
        let ck = run(&host, &root, &t, &[&t_pso, &check], &case, 1, Some((6, word)));
        let cr = compare(&ck, &tr, 0.0, 0.0);
        assert!(cr.beyond == 0 && cr.classes == 0, "case {mode}: check mode changed what the translation writes");
        eprintln!("case {mode}: check record {:?}", &ck.record[..10]);
        assert_eq!(ck.record[0], 6, "case {mode}: the record's number");
        assert_eq!(ck.record[1], case.groups.0 * case.groups.1, "case {mode}: groups counted");
        assert!(ck.record[2] > 0, "case {mode}: no values compared (vacuous observer)");
        assert_eq!(ck.record[5], 0, "case {mode}: check reports beyond-tolerance values the comparison does not");
        assert_eq!(ck.record[6], 0, "case {mode}: check reports class changes");
        let kp1 = run(&host, &root, &t, &[&t_pso, &check_p1], &case, 1, Some((6, word)));
        eprintln!("case {mode}: check record (planted 1) {:?}", &kp1.record[..10]);
        ck1_caught |= kp1.record[5] > 0;
        let kp2 = run(&host, &root, &t, &[&t_pso, &check_p2], &case, 1, Some((6, word)));
        ck2_caught |= kp2.record[5] > 0;
        let cke = run(&host, &root, &t, &[&t_pso, &check_exact], &case, 1, Some((6, word)));
        assert_eq!(cke.record[0], 6, "case {mode}: check-exact record landed");
        assert!(cke.record[2] > 0, "case {mode}: check-exact compared nothing");
        eprintln!("case {mode}: check-exact record {:?} (zero tolerance: bit differences expected)", &cke.record[..10]);
        // `check-bits`: the running code's bit differences, every one, with a place among them.
        let ckb = run(&host, &root, &t, &[&t_pso, &check_bits], &case, 1, Some((6, word)));
        let r = &ckb.record;
        eprintln!("case {mode}: check-bits record {r:?}; the comparison: {} differ", cf.differ);
        assert_eq!(u64::from(r[5] + r[6] + r[9]), cf.differ, "case {mode}: check-bits counts what the comparison does");
        assert_eq!(r[13] != 0, cf.differ > 0, "case {mode}: a place is named when, and only when, a value differs");
        assert!(r[11] > 0 && r[12] <= r[11], "case {mode}: the border was not compared");
        if r[13] != 0 {
            let at = r[13] - 1;
            assert!((at & 0xffff) < 64 && (at >> 16) < 32 && r[14] != r[15], "case {mode}: the place named");
        }
    }
    assert!(p1_caught, "planted 1 (halved diffuse) never caught: the differential does not see it");
    assert!(p2_caught, "planted 2 (1.5x diffuse) never caught");
    assert!(ck1_caught, "the check observer never saw planted 1 (vacuous observer)");
    assert!(ck2_caught, "the check observer never saw planted 2 (vacuous observer)");
    // Card time on a larger dispatch (the title's render size is larger still: the run decides).
    let big = case_34fb(&typed, 512, 256, 900, 0);
    let reps: u32 = env("LARP_NATIVE_REPS").map_or(16, |r| r.parse().expect("reps"));
    let med = |p: &ID3D12PipelineState| {
        let mut v: Vec<f64> = (0..5).map(|_| run(&host, &root, &t, &[p], &big, reps, None).us).collect();
        v.sort_by(f64::total_cmp);
        v[2]
    };
    let (tt, te, tf) = (med(&t_pso), med(&exact), med(&fused));
    eprintln!(
        "card time a dispatch of 64x64 groups (512x256 pixels), median of 5 x {reps}: translation {tt:.2} us, native exact {te:.2} us ({:.2}x), native fused {tf:.2} us ({:.2}x)",
        tt / te, tt / tf
    );
}

// ---------------------------------------------------------------------------------------------
// The GI final gathers (940c2635 tile list 1 / SSS+translucent, 2dc364df tile list 0 / opaque).
// ---------------------------------------------------------------------------------------------

/// f32 -> f16 bits (nearest even), for the SH coefficient buffer.
fn f16bits(v: f32) -> u32 {
    let b = v.to_bits();
    let sign = (b >> 16) & 0x8000;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x7fffff;
    if exp <= 0 { return sign; }
    if exp >= 31 { return sign | 0x7c00; }
    sign | ((exp as u32) << 10) | (mant >> 13)
}

/// The raw-buffer entries of the GI gathers: cam, gi, env, probe, sh, exp, sss.
const RAW_GI: [(u32, u32); 7] = [(1, 3), (0, 28), (0, 31), (0, 35), (0, 33), (0, 23), (0, 51)];
const REL_GI: f32 = 0.0078125;
const ABS_GI: f32 = 0.0078125;

/// A GI gather case: a grid of 16-pixel cells over a w x h screen, one probe layer, valid probes
/// and SH coefficients so the reservoir resampling and L2 evaluation run; bent normals shorter
/// than 1 so the cone clamp runs; matId 0 (no SSS) so both gathers take the same path.
pub(super) fn case_gi(typed: &BTreeMap<(u32, u32), Ty>, w: u32, h: u32, seed: u64, mode: u32) -> Case {
    let mut c = base_case("gi", typed, &RAW_GI, w, h, seed, &mut |rng, _k, _ty| {
        [rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 1.0).to_bits(), rng.f(0.0, 1.0).to_bits()]
    });
    let mut rng = Rng(seed ^ 0x51ed);
    let n = (w * h) as usize;
    let pack = (mode == 1) as u32;
    let disocc = mode == 2;
    let tiles_w = w / 16;
    let tiles_h = h / 16;
    let grid_w = tiles_w;
    let grid_h = tiles_h;
    let cell = 16.0f32;
    // The GI gathers take a 1D linear group index (groupId = SV_GroupID.x + base): 8 groups a
    // 16x16 tile, dispatched as (tiles * 8, 1, 1), not a 2D grid.
    c.groups = (tiles_w * tiles_h * 8, 1, 1);

    let mut depth = vec![0f32; n];
    let mut linz = vec![0f32; n];
    let mut oct = vec![[0f32; 2]; n];
    for i in 0..n {
        let d = if mode == 3 && i % 2 == 0 { 0.0 } else { rng.f(0.1, 0.9) };
        depth[i] = d;
        linz[i] = if d == 0.0 { 0.0 } else { 1.0 / (1.0 - d) };
        let (mut x, mut y, mut z) = (rng.f(-0.5, 0.5), rng.f(-0.5, 0.5), rng.f(0.6, 1.0));
        let l = (x * x + y * y + z * z).sqrt();
        x /= l; y /= l; z /= l;
        let inv = 1.0 / (x.abs() + y.abs() + z.abs());
        oct[i] = [x * inv * 0.5 + 0.5, y * inv * 0.5 + 0.5];
    }
    let oct24 = |o: &[f32; 2]| -> [u32; 4] {
        let qx = (o[0] * 4095.0).round() as u32;
        let qy = (o[1] * 4095.0).round() as u32;
        let n24 = qx | (qy << 12);
        [(n24 & 255) as f32 / 255.0, ((n24 >> 8) & 255) as f32 / 255.0, ((n24 >> 16) & 255) as f32 / 255.0, 0.5]
            .map(|v| v.to_bits())
    };

    set_tex(&mut c, (0, 86), w, h, depth.iter().map(|d| [d.to_bits(), 0, 0, 0]).collect());
    set_tex(&mut c, (0, 94), w, h, depth.iter().map(|d| [d.to_bits(), 0, 0, 0]).collect());
    set_tex(&mut c, (0, 56), (w / 16).max(1), (h / 16).max(1), vec![[0, 0, 0, 0]; ((w / 16).max(1) * (h / 16).max(1)) as usize]);
    set_tex(&mut c, (0, 58), w, h, vec![[0, 0, 0, 0]; n]);
    set_tex(&mut c, (0, 70), w, h, vec![[0, 0, 0, 0]; n]);
    set_tex(&mut c, (0, 78), w, h, vec![[0, 0, 0, 0]; n]);
    set_tex(&mut c, (0, 95), w, h, vec![[0, 0, 0, 0]; n]);
    set_tex(&mut c, (0, 113), w, h, vec![[0, 0, 0, 0]; n]);
    set_tex(&mut c, (1, 5), w, h, oct.iter().map(|o| { let mut t = oct24(o); t[3] = 0.5f32.to_bits(); t }).collect());
    set_tex(&mut c, (1, 10), w, h, oct.iter().map(|o| { let mut t = oct24(o); t[3] = 0.5f32.to_bits(); t }).collect());
    set_tex(&mut c, (1, 8), w, h, vec![[0, 12u32, 0, 0]; n]);
    set_tex(&mut c, (0, 100), w, h, (0..n).map(|i| {
        let s = if disocc { 0.1 } else { 0.6 };
        [(oct[i][0] * s).to_bits(), (oct[i][1] * s).to_bits(), (0.8 * s).to_bits(), 0]
    }).collect());
    for k in [(0, 79), (0, 92)] {
        set_tex(&mut c, k, w, h, (0..n).map(|_| [rng.f(0.1, 1.0).to_bits(), rng.f(0.1, 1.0).to_bits(), rng.f(0.1, 1.0).to_bits(), 0]).collect());
    }
    for k in [(0, 52), (0, 107)] {
        set_tex(&mut c, k, w, h, vec![[0.5f32.to_bits(), 0, 0, 0]; n]);
    }

    let tiles = (tiles_w * tiles_h) as usize;
    let tile_words: Vec<[u32; 4]> = (0..tiles.max(8)).map(|t| {
        let ox = (t as u32 % tiles_w) * 16;
        let oy = (t as u32 / tiles_w) * 16;
        [((oy << 16) | ox), 0, 0, 0]
    }).collect();
    if let Some((_, Data::Buf(v))) = c.views.get_mut(&(1, 1)) { *v = tile_words; }
    if let Some((_, Data::Buf(v))) = c.views.get_mut(&(0, 48)) { *v = (0..v.len()).map(|_| [rng.u(), 0, 0, 0]).collect(); }
    if let Some((_, Data::Buf(v))) = c.views.get_mut(&(0, 46)) { *v = (0..v.len()).map(|_| [0, 128u32, 0, 0]).collect(); }
    if let Some((_, Data::Buf(v))) = c.views.get_mut(&(1, 0)) { *v = (0..v.len()).map(|_| [rng.u() & 0xffff, 0, 0, 0]).collect(); }
    if let Some((_, Data::Buf(v))) = c.views.get_mut(&(1, 4)) { *v = (0..v.len()).map(|_| [0x3c003c00u32, 0, 0, 0]).collect(); }

    let mut cam = vec![0u32; 1024];
    cam[2] = 1f32.to_bits(); cam[4] = 1f32.to_bits();
    cam[7] = 1f32.to_bits();
    cam[12] = 1f32.to_bits();
    cam[17] = (w as f32).to_bits(); cam[18] = (h as f32).to_bits();
    cam[19] = (1.0 / w as f32).to_bits(); cam[20] = (1.0 / h as f32).to_bits();
    set_raw(&mut c, (1, 3), cam);
    set_raw(&mut c, (0, 23), vec![1f32.to_bits(), 1f32.to_bits()]);
    let mut gi = vec![0u32; 1024];
    gi[449] = grid_w; gi[450] = grid_h; gi[451] = cell.to_bits();
    gi[453] = (1.0 / 64.0f32).to_bits(); gi[454] = (1.0 / 64.0f32).to_bits();
    gi[465] = 0f32.to_bits();
    gi[486] = 0f32.to_bits(); gi[487] = 0f32.to_bits(); gi[488] = 1f32.to_bits(); gi[489] = 0f32.to_bits();
    gi[490] = 1f32.to_bits(); gi[491] = 1f32.to_bits(); gi[492] = 1f32.to_bits(); gi[493] = 1f32.to_bits();
    gi[494] = 1f32.to_bits(); gi[495] = 1f32.to_bits(); gi[496] = 0f32.to_bits(); gi[497] = 0f32.to_bits();
    gi[504] = 0.1f32.to_bits(); gi[505] = 0.1f32.to_bits(); gi[506] = 0.1f32.to_bits();
    set_raw(&mut c, (0, 28), gi);
    let mut env = vec![0u32; 1024];
    env[319] = 1f32.to_bits(); env[320] = 1f32.to_bits(); env[321] = 1f32.to_bits();
    env[436] = 0f32.to_bits();
    env[439] = 100f32.to_bits(); env[440] = 0.01f32.to_bits(); env[441] = 0.01f32.to_bits();
    env[443] = 0f32.to_bits(); env[444] = 0f32.to_bits();
    set_raw(&mut c, (0, 31), env);
    let stride = (grid_w * grid_h) as usize;
    let mut probes = vec![0u32; (stride * 4 + 16) * 3];
    for cy in 0..grid_h as usize {
        for cx in 0..grid_w as usize {
            let idx = cy * grid_w as usize + cx;
            let px = (cx as f32 * cell + cell * 0.5) as u32;
            let py = (cy as f32 * cell + cell * 0.5) as u32;
            let word0 = (px & 8191) | ((py & 8191) << 13);
            probes[idx * 3] = word0;
            probes[idx * 3 + 1] = 5.0f32.to_bits();
            probes[idx * 3 + 2] = 0x808080u32;
        }
    }
    set_raw(&mut c, (0, 35), probes);
    let mut sh = vec![0u32; (stride * 4 + 16) * 14];
    for p in 0..stride * 4 + 16 {
        for k in 0..14 {
            let a = f16bits(if k % 3 == 0 { 0.6 } else { 0.1 });
            let b = f16bits(0.1);
            sh[p * 14 + k] = a | (b << 16);
        }
    }
    set_raw(&mut c, (0, 33), sh);
    set_raw(&mut c, (0, 51), vec![0u32; 1024]);

    let mut cb_main = vec![0u32; 1024];
    cb_main[4] = (w as f32).to_bits(); cb_main[5] = (h as f32).to_bits();
    cb_main[6] = (1.0 / w as f32).to_bits(); cb_main[7] = (1.0 / h as f32).to_bits();
    cb_main[10] = 0; cb_main[11] = pack;
    cb_main[26] = 0.5f32.to_bits();
    cb_main[32] = 1f32.to_bits();
    cb_main[56] = 1f32.to_bits(); cb_main[57] = 1f32.to_bits(); cb_main[58] = 1f32.to_bits(); cb_main[59] = 1f32.to_bits();
    cb_main[55] = 1f32.to_bits();
    cb_main[60] = 1f32.to_bits(); cb_main[61] = 1f32.to_bits(); cb_main[62] = 1f32.to_bits();
    cb_main[65] = 1f32.to_bits();
    cb_main[81] = 0;
    cb_main[104] = 0f32.to_bits(); cb_main[105] = 0f32.to_bits(); cb_main[106] = 0f32.to_bits(); cb_main[107] = 0f32.to_bits();
    cb_main[118] = 0f32.to_bits();
    cb_main[124] = 1; cb_main[125] = 0; cb_main[126] = 1f32.to_bits();
    c.heap_consts.insert((1, 18), cb_main);
    let mut cb_cam = vec![0u32; 1024];
    cb_cam[21] = 1f32.to_bits();
    cb_cam[48] = 0f32.to_bits(); cb_cam[49] = 0f32.to_bits(); cb_cam[50] = 0f32.to_bits();
    c.heap_consts.insert((1, 17), cb_cam);
    let mut cb_tile = vec![0u32; 1024];
    cb_tile[555] = 0f32.to_bits();
    cb_tile[564] = (-1f32).to_bits();
    cb_tile[691] = 1f32.to_bits();
    c.heap_consts.insert((0, 123), cb_tile);
    c
}

/// One GI gather's device differential (shared by 940c2635 and 2dc364df).
fn gi_on_the_device(hash: &str, check_dword: u32) {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let container = std::fs::read(dir().join(format!("{hash}.cdxil"))).expect("GI container");
    let t = translate_as_launched(&container);
    let typed = typed_entries(&dumpbin(&t.dxil));
    let host = Host::new().expect("device");
    let (root, t_pso) = host.compute_pipeline(&t).expect("the translation's pipeline");
    let pso = |defs: &[&str]| host.compute_pipeline_with(&root, &native(hash, defs)).expect("a native pipeline");
    let fused = pso(&[]);
    let exact = pso(&["NATIVE_EXACT"]);
    let planted1 = pso(&["NATIVE_PLANTED=1"]);
    let planted2 = pso(&["NATIVE_PLANTED=2"]);
    let check = pso(&["NATIVE_CHECK"]);
    let check_p1 = pso(&["NATIVE_CHECK", "NATIVE_PLANTED=1"]);
    let check_p2 = pso(&["NATIVE_CHECK", "NATIVE_PLANTED=2"]);
    let (mut p1_caught, mut p2_caught, mut ck1_caught, mut ck2_caught) = (false, false, false, false);
    for mode in 0..4u32 {
        let case = case_gi(&typed, 64, 32, 200 + u64::from(mode), mode);
        let tr = run(&host, &root, &t, &[&t_pso], &case, 1, None);
        let (all, wrote, finite, distinct) = coverage(&tr);
        eprintln!("{hash} case {mode}: {all} values, {wrote} written, {finite} finite, {distinct} distinct");
        assert!(wrote > 0, "{hash} case {mode}: the translation wrote nothing");
        let fu = run(&host, &root, &t, &[&fused], &case, 1, None);
        let cf = compare(&tr, &fu, REL_GI, ABS_GI);
        eprintln!("{hash} case {mode}: fused vs translation: {} equal, {} within, {} beyond, {} classes, max rel {:e}", cf.equal, cf.within, cf.beyond, cf.classes, cf.max_rel);
        assert!(cf.beyond == 0 && cf.classes == 0, "{hash} case {mode}: native fused beyond tolerance or class change");
        let ex = run(&host, &root, &t, &[&exact], &case, 1, None);
        let ce = compare(&tr, &ex, REL_GI, ABS_GI);
        assert!(ce.beyond == 0 && ce.classes == 0, "{hash} case {mode}: native exact beyond tolerance");
        let p1 = run(&host, &root, &t, &[&planted1], &case, 1, None);
        let c1 = compare(&tr, &p1, REL_GI, ABS_GI);
        eprintln!("{hash} case {mode}: planted 1 (halved output): {} beyond, {} classes", c1.beyond, c1.classes);
        p1_caught |= c1.beyond > 0 || c1.classes > 0;
        let p2 = run(&host, &root, &t, &[&planted2], &case, 1, None);
        let c2 = compare(&tr, &p2, REL_GI, ABS_GI);
        eprintln!("{hash} case {mode}: planted 2 (1.5x output): {} beyond, {} classes", c2.beyond, c2.classes);
        p2_caught |= c2.beyond > 0 || c2.classes > 0;
        let word = SLOT_SCRATCH | 5u32 << 21;
        let ck = run(&host, &root, &t, &[&t_pso, &check], &case, 1, Some((check_dword, word)));
        // The GI metadata / half-res outputs are asfloat(small uint) denormals; a store/load round
        // trip can flush them, so the restore is checked at the program's tolerance, not bit-exact.
        let cr = compare(&ck, &tr, REL_GI, ABS_GI);
        assert!(cr.beyond == 0 && cr.classes == 0, "{hash} case {mode}: check mode changed the translation's texels beyond tolerance");
        eprintln!("{hash} case {mode}: check record {:?}", &ck.record[..10]);
        assert_eq!(ck.record[0], 6, "{hash} case {mode}: record number");
        assert!(ck.record[2] > 0, "{hash} case {mode}: no values compared (vacuous)");
        assert_eq!(ck.record[5], 0, "{hash} case {mode}: check beyond tolerance");
        assert_eq!(ck.record[6], 0, "{hash} case {mode}: check class changes");
        let kp1 = run(&host, &root, &t, &[&t_pso, &check_p1], &case, 1, Some((check_dword, word)));
        ck1_caught |= kp1.record[5] > 0;
        let kp2 = run(&host, &root, &t, &[&t_pso, &check_p2], &case, 1, Some((check_dword, word)));
        ck2_caught |= kp2.record[5] > 0;
    }
    assert!(p1_caught, "{hash}: planted 1 never caught");
    assert!(p2_caught, "{hash}: planted 2 never caught");
    assert!(ck1_caught, "{hash}: check observer never saw planted 1 (vacuous)");
    assert!(ck2_caught, "{hash}: check observer never saw planted 2 (vacuous)");
    let big = case_gi(&typed, 512, 256, 900, 0);
    let reps: u32 = env("LARP_NATIVE_REPS").map_or(16, |r| r.parse().expect("reps"));
    let med = |p: &ID3D12PipelineState| {
        let mut v: Vec<f64> = (0..5).map(|_| run(&host, &root, &t, &[p], &big, reps, None).us).collect();
        v.sort_by(f64::total_cmp);
        v[2]
    };
    let (tt, te, tf) = (med(&t_pso), med(&exact), med(&fused));
    eprintln!("{hash} card time (512x256), median of 5 x {reps}: translation {tt:.2} us, exact {te:.2} us ({:.2}x), fused {tf:.2} us ({:.2}x)", tt / te, tt / tf);
}

#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR: run by hand"]
fn native_dc2_940c2635_on_the_device() {
    gi_on_the_device("940c2635dc1312f4", 7);
}

#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR: run by hand"]
fn native_dc2_2dc364df_on_the_device() {
    gi_on_the_device("2dc364df5d3278b8", 7);
}

// ---------------------------------------------------------------------------------------------
// GPU-RECOMPILE-1: translator switches on these programs (the specialized path, and the
// translator-IR route for the exactness of DC-NATIVE-2's three: a program made by the
// translator keeps the translation's operations, so its exactness is decided here at zero
// tolerance).
// ---------------------------------------------------------------------------------------------

/// The program translated as a launch translates it, with translator switches `set` on this
/// thread (`equiv_tests::switch_set`'s order: f16 form, legacy, loads, spec bits).
fn translate_switched(container: &[u8], set: (u8, bool, u32, u32)) -> HostShader {
    let _o = super::xcost::Override::set(set.0, set.1, set.2);
    let _s = super::xcost::SpecOverride::set(set.3);
    translate_as_launched(container)
}

/// `LARP_EQUIV_SWITCHES` (as `equiv_tests`): the switched translation of `hash` against the
/// translation with every switch off, bit for bit, on the program's cases; the planted form
/// must be caught; then both timed on the large case.
fn switches_on_the_device(hash: &str, case: &dyn Fn(&BTreeMap<(u32, u32), Ty>, u32, u32, u64, u32) -> Case, modes: u32) {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let switches = env("LARP_EQUIV_SWITCHES").expect("LARP_EQUIV_SWITCHES names the switches (legacy,maxmin,clamp,f16=..,loads=..,probe-legacy,probe-maxmin)");
    let set = super::equiv_tests::switch_set(&switches);
    let probe = set.3 & (super::xcost::SPEC_PROBE_LEGACY | super::xcost::SPEC_PROBE_MAXMIN) != 0;
    let container = std::fs::read(dir().join(format!("{hash}.cdxil"))).expect("container");
    let off = translate_switched(&container, (super::xcost::F16_BITS, false, 0, 0));
    let before = (super::xcost::counts(), super::xcost::spec_counts());
    let uni_before = super::xcost::uniform_counts();
    let on = translate_switched(&container, set);
    let after = (super::xcost::counts(), super::xcost::spec_counts());
    let uni_after = super::xcost::uniform_counts();
    eprintln!(
        "{hash}: uniform reads {} seen / {} marked, {} branches marked, {} wave tests folded",
        uni_after.0 - uni_before.0, uni_after.1 - uni_before.1, uni_after.2 - uni_before.2, uni_after.3 - uni_before.3
    );
    eprintln!(
        "{hash} switches {switches}: legacy guards {} seen / {} left out; max/min fixes {} / {}; clamps {} / {}; {} -> {} bytes",
        after.0.1 - before.0.1, after.0.2 - before.0.2, after.1.0 - before.1.0, after.1.1 - before.1.1,
        after.1.2 - before.1.2, after.1.3 - before.1.3, off.dxil.len(), on.dxil.len()
    );
    if on.dxil == off.dxil {
        eprintln!("{hash}: NO EVENT: the switches change nothing in this program");
        return;
    }
    let typed = typed_entries(&dumpbin(&off.dxil));
    let host = Host::new().expect("device");
    let (root, off_pso) = host.compute_pipeline(&off).expect("the translation's pipeline");
    let on_pso = host.compute_pipeline_with(&root, &on.dxil).expect("the switched translation's pipeline");
    let planted = translate_switched(&container, (set.0, set.1, set.2, set.3 | super::xcost::SPEC_PLANT));
    let plant_pso = (planted.dxil != on.dxil).then(|| host.compute_pipeline_with(&root, &planted.dxil).expect("the planted pipeline"));
    let mut caught = false;
    for mode in 0..modes {
        let c = case(&typed, 64, 32, 300 + u64::from(mode), mode);
        let a = run(&host, &root, &off, &[&off_pso], &c, 1, None);
        let (_, wrote, _, _) = coverage(&a);
        assert!(wrote > 0, "{hash} case {mode}: the translation wrote nothing");
        let b = run(&host, &root, &off, &[&on_pso], &c, 1, None);
        let d = compare(&a, &b, 0.0, 0.0);
        eprintln!(
            "{hash} case {mode}: switched vs translation: {} values, {wrote} written, {} differ in bits (largest {} last places), {} classes",
            d.values, d.differ, d.max_ulp, d.classes
        );
        if !probe {
            assert!(d.differ == 0, "{hash} case {mode}: the switched translation is not bit-equal");
        }
        if let Some(p) = &plant_pso {
            let pr = run(&host, &root, &off, &[p], &c, 1, None);
            let pd = compare(&a, &pr, 0.0, 0.0);
            eprintln!("{hash} case {mode}: planted: {} differ", pd.differ);
            caught |= pd.differ > 0;
        }
    }
    if !probe {
        assert!(plant_pso.is_some(), "{hash}: nothing planted (no site a pass left out): the comparison is not shown to see the sites");
        assert!(caught, "{hash}: the planted form was never caught (absence of observation, not a pass)");
    }
    let big = case(&typed, 512, 256, 900, 0);
    let reps: u32 = env("LARP_NATIVE_REPS").map_or(16, |r| r.parse().expect("reps"));
    let med = |p: &ID3D12PipelineState| {
        let mut v: Vec<f64> = (0..5).map(|_| run(&host, &root, &off, &[p], &big, reps, None).us).collect();
        v.sort_by(f64::total_cmp);
        v[2]
    };
    let (ta, tb) = (med(&off_pso), med(&on_pso));
    eprintln!(
        "{hash} card time (512x256), median of 5 x {reps}: translation {ta:.2} us, switches {switches} {tb:.2} us ({:.3}x){}",
        ta / tb,
        if probe { " [PROBE: not exact, an upper bound]" } else { "" }
    );
}

#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR and LARP_EQUIV_SWITCHES: run by hand"]
fn switches_34fb51b8_on_the_device() {
    switches_on_the_device("34fb51b8a0312e82", &case_34fb, 5);
}

#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR and LARP_EQUIV_SWITCHES: run by hand"]
fn switches_940c2635_on_the_device() {
    switches_on_the_device("940c2635dc1312f4", &case_gi, 4);
}

#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR and LARP_EQUIV_SWITCHES: run by hand"]
fn switches_2dc364df_on_the_device() {
    switches_on_the_device("2dc364df5d3278b8", &case_gi, 4);
}

/// GPU-RECOMPILE-1 item 4: DC-NATIVE-2's natives against the translation at ZERO tolerance,
/// with the size of every difference (the observer DC-NATIVE-3 found blind below 2^-7).
#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR: run by hand"]
fn natives_dc2_exactness_at_zero_tolerance() {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    type CaseFn = fn(&BTreeMap<(u32, u32), Ty>, u32, u32, u64, u32) -> Case;
    let programs: [(&str, CaseFn, u32); 3] =
        [("34fb51b8a0312e82", case_34fb, 5), ("940c2635dc1312f4", case_gi, 4), ("2dc364df5d3278b8", case_gi, 4)];
    let host = Host::new().expect("device");
    for (hash, case, modes) in programs {
        let container = std::fs::read(dir().join(format!("{hash}.cdxil"))).expect("container");
        let t = translate_as_launched(&container);
        let typed = typed_entries(&dumpbin(&t.dxil));
        let (root, t_pso) = host.compute_pipeline(&t).expect("the translation's pipeline");
        for (form, defs) in [("fused", &[][..]), ("exact", &["NATIVE_EXACT"][..])] {
            let pso = host.compute_pipeline_with(&root, &native(hash, defs)).expect("a native pipeline");
            for mode in 0..modes {
                let c = case(&typed, 64, 32, 100 + u64::from(mode), mode);
                let a = run(&host, &root, &t, &[&t_pso], &c, 1, None);
                let b = run(&host, &root, &t, &[&pso], &c, 1, None);
                let d = compare(&a, &b, 0.0, 0.0);
                eprintln!(
                    "{hash} {form} case {mode}: {} values, {} differ in bits, largest {} last places, {} classes",
                    d.values, d.differ, d.max_ulp, d.classes
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// RT-WAVE-1: 34fb51b8 under its own history, frame after frame.
// ---------------------------------------------------------------------------------------------

/// The probe resolve's outputs that are its next frame's history inputs (table 1 entries,
/// byte offset / 32): outDiffU +704 -> prevDiff +288, outZ +512 -> prevDepth +32 (read through
/// abs), outMeta +544 -> prevMeta +128 (class, roughness, history count), outNorm +576 ->
/// prevNorm +448, outSpecA +768 -> prevSpec +160, outSpecU +672 (the translucent result) ->
/// prevTrans +416, outHalf +832 -> prevHalf +320.
const FEED_34FB: [((u32, u32), (u32, u32)); 7] =
    [((1, 22), (1, 9)), ((1, 16), (1, 1)), ((1, 17), (1, 4)), ((1, 18), (1, 14)), ((1, 24), (1, 5)), ((1, 21), (1, 13)), ((1, 26), (1, 10))];

/// Puts `out`'s history outputs into `case`'s history inputs (an unwritten texel, the sentinel,
/// is a cleared one: 0).
fn feed_34fb(case: &mut Case, out: &Out, w: u32, h: u32) {
    for (from, to) in FEED_34FB {
        let Some(v) = out.written.get(&from) else { panic!("feedback: output {from:?} not written by the run") };
        let texels = v.chunks_exact(4).map(|c| if c[0] == SENTINEL { [0; 4] } else { [c[0], c[1], c[2], c[3]] }).collect();
        set_tex(case, to, w, h, texels);
    }
}

/// One frame's fresh, noisy ray results (curDiff, curSpec, curTrans), as the RT passes hand the
/// resolve a new noisy estimate of the same static scene each frame: per pixel a fixed mean
/// times a noise factor in [0.5, 1.5).
fn noisy_34fb(case: &mut Case, means: &[f32], w: u32, h: u32, frame: u64) {
    let mut rng = Rng(0x5eed_0000 ^ frame.wrapping_mul(0x9e37_79b9));
    for k in [(1, 3), (1, 11), (1, 15)] {
        let texels = means
            .iter()
            .map(|m| {
                let v = m * rng.f(0.5, 1.5);
                [v.to_bits(), (v * 0.8).to_bits(), (v * 0.6).to_bits(), 0]
            })
            .collect();
        set_tex(case, k, w, h, texels);
    }
}

/// What the two chains' diffuse history says after a frame.
struct FeedFrame {
    /// Texels of the history outputs that differ in bits between the chains.
    differ: u64,
    /// Largest relative difference of a diffuse channel between the chains.
    max_rel: f32,
    /// Mean diffuse (red) of either chain, and the mean signed relative difference.
    mean_a: f64,
    mean_b: f64,
    /// Pixels whose history count (outMeta & 15) is above 1 in chain a: the blend is exercised.
    histories: u64,
}

fn feed_frame(a: &Out, b: &Out) -> FeedFrame {
    let mut differ = 0u64;
    for (from, _) in FEED_34FB {
        differ += a.written[&from].iter().zip(&b.written[&from]).filter(|(x, y)| x != y).count() as u64;
    }
    let (da, db) = (&a.written[&(1, 22)], &b.written[&(1, 22)]);
    let (mut max_rel, mut sa, mut sb, mut n) = (0f32, 0f64, 0f64, 0u64);
    for (ca, cb) in da.chunks_exact(4).zip(db.chunks_exact(4)) {
        if ca[0] == SENTINEL || cb[0] == SENTINEL {
            continue;
        }
        for j in 0..3 {
            let (x, y) = (f32::from_bits(ca[j]), f32::from_bits(cb[j]));
            let m = x.abs().max(y.abs());
            if m > 1e-6 {
                max_rel = max_rel.max((x - y).abs() / m);
            }
        }
        sa += f64::from(f32::from_bits(ca[0]));
        sb += f64::from(f32::from_bits(cb[0]));
        n += 1;
    }
    let histories = a.written[&(1, 17)].chunks_exact(4).filter(|c| c[0] != SENTINEL && (c[0] & 15) > 1).count() as u64;
    if std::env::var_os("LARP_FEEDBACK_DEBUG").is_some() {
        let mut h = BTreeMap::new();
        for c in a.written[&(1, 17)].chunks_exact(4) {
            *h.entry(if c[0] == SENTINEL { u32::MAX } else { c[0] }).or_insert(0u32) += 1;
        }
        eprintln!("outMeta words (word: count): {:?}", h.iter().take(24).collect::<Vec<_>>());
    }
    let n = n.max(1) as f64;
    FeedFrame { differ, max_rel, mean_a: sa / n, mean_b: sb / n, histories }
}

/// Runs `frames` frames of the translation's chain and `native`'s chain, each fed its OWN
/// history (as in the game: the program's last output is its next input), on the same noisy
/// ray results; returns the per-frame comparison.
#[allow(clippy::too_many_arguments)]
fn feedback_chains(
    host: &Host,
    root: &ID3D12RootSignature,
    t: &HostShader,
    t_pso: &ID3D12PipelineState,
    native: &ID3D12PipelineState,
    start: &Case,
    w: u32,
    h: u32,
    frames: u64,
) -> Vec<FeedFrame> {
    let means: Vec<f32> = {
        let mut rng = Rng(0xfeed);
        (0..w * h).map(|_| rng.f(0.2, 3.0)).collect()
    };
    let (mut ca, mut cb) = (start.clone(), start.clone());
    let mut seen = Vec::new();
    for f in 0..frames {
        noisy_34fb(&mut ca, &means, w, h, f);
        noisy_34fb(&mut cb, &means, w, h, f);
        let a = run(host, root, t, &[t_pso], &ca, 1, None);
        let b = run(host, root, t, &[native], &cb, 1, None);
        seen.push(feed_frame(&a, &b));
        feed_34fb(&mut ca, &a, w, h);
        feed_34fb(&mut cb, &b, w, h);
    }
    seen
}

/// RT-WAVE-1: the probe resolve's native code against its translation over 48 frames of its own
/// history (the single-dispatch differential compares one frame on synthetic history and passes
/// a drift that compounds; the game feeds the output back every frame). Must-fail: planted 3, a
/// 0.4 % drift a frame inside the single-dispatch tolerance, must exceed the tolerance here; and
/// the single-dispatch comparison must NOT catch it (the blind spot this test closes).
#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR: run by hand"]
fn native_34fb51b8_under_its_own_history() {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let container = std::fs::read(dir().join("34fb51b8a0312e82.cdxil")).expect("34fb51b8 container");
    let t = translate_as_launched(&container);
    let typed = typed_entries(&dumpbin(&t.dxil));
    let host = Host::new().expect("device");
    let (root, t_pso) = host.compute_pipeline(&t).expect("the translation's pipeline");
    let pso = |defs: &[&str]| host.compute_pipeline_with(&root, &native("34fb51b8a0312e82", defs)).expect("a native pipeline");
    let frames: u64 = env("LARP_FEEDBACK_FRAMES").map_or(48, |f| f.parse().expect("frames"));
    let (w, h) = (64, 32);
    let mut start = case_34fb(&typed, w, h, 4242, 0);
    // A still camera, as at the save spot: no motion, and the previous view-projection maps the
    // reconstructed position back onto its own pixel (rows r0..r2 .xyw = the identity on
    // (x, y, z), r3 = 0), so the reprojection keeps the history and the blend runs.
    set_tex(&mut start, (0, 65), w, h, vec![[0; 4]; (w * h) as usize]);
    // The metadata words (class << 6 | roughness << 4 | history count) are small integers: as
    // the bits of a float texel they are denormals, which a gather of a float texture flushes to
    // 0 (MEASURED here: every tap then reads class 0, history 0, and the blend never runs). The
    // title's metadata is an integer texture: bind it as one, so the gather returns the bits.
    if let Some((ty, _)) = start.views.get_mut(&(1, 4)) {
        *ty = Ty::TexU;
    }
    if let Some(vp) = start.heap_consts.get_mut(&(1, 27)) {
        vp[115] = 1f32.to_bits();
        vp[119] = 0;
    }
    let report = |what: &str, seen: &[FeedFrame]| -> (u64, f32, f64) {
        let mut worst = 0f32;
        for (f, s) in seen.iter().enumerate() {
            worst = worst.max(s.max_rel);
            if f < 4 || f % 8 == 7 || f + 1 == seen.len() {
                eprintln!(
                    "{what} frame {f:2}: history texels differing {}, diffuse max rel {:.3e}, mean diffuse translation {:.5} native {:.5} (rel {:+.3e}), pixels with history > 1: {}",
                    s.differ, s.max_rel, s.mean_a, s.mean_b, (s.mean_b - s.mean_a) / s.mean_a.max(1e-9), s.histories
                );
            }
        }
        let last = seen.last().expect("frames");
        (last.histories, worst, (last.mean_b - last.mean_a) / last.mean_a.max(1e-9))
    };
    // Control: the translation against itself under the same feedback: 0 differences (the chains
    // are deterministic), else the comparison below measures noise of the harness.
    let control = feedback_chains(&host, &root, &t, &t_pso, &t_pso, &start, w, h, 8);
    assert!(control.iter().all(|s| s.differ == 0), "the translation against itself differs: the harness is not deterministic");
    if env("LARP_FEEDBACK_DEBUG").is_some() {
        let probe = run(&host, &root, &t, &[&pso(&["NATIVE_PLANTED=9"])], &start, 1, None);
        let mut h = BTreeMap::new();
        for c in probe.written[&(1, 22)].chunks_exact(4) {
            *h.entry(((f32::from_bits(c[0]) * 10.0) as i32, f32::from_bits(c[1]) as i32, (f32::from_bits(c[2]) * 10.0) as i32)).or_insert(0u32) += 1;
        }
        eprintln!("probe (wSum x10, histCount, 16 conf spec x10): {h:?}");
    }
    let fused = pso(&[]);
    let exact = pso(&["NATIVE_EXACT"]);
    let planted = pso(&["NATIVE_PLANTED=3"]);
    // The blind spot: one dispatch on synthetic history does not see planted 3.
    let one = run(&host, &root, &t, &[&t_pso], &start, 1, None);
    let one_p = run(&host, &root, &t, &[&planted], &start, 1, None);
    let c = compare(&one, &one_p, REL_34FB, ABS_34FB);
    eprintln!("single dispatch, planted 3: {} differ, {} beyond tolerance", c.differ, c.beyond);
    assert!(c.differ > 0, "planted 3 changed nothing: the plant is not compiled in");
    assert_eq!(c.beyond, 0, "planted 3 is meant to pass the single-dispatch tolerance");
    let (hist, worst_p, drift_p) = report("planted 3", &feedback_chains(&host, &root, &t, &t_pso, &planted, &start, w, h, frames));
    assert!(hist > (w * h / 8) as u64, "the history blend is not exercised (pixels with history > 1: {hist}): the test would be vacuous");
    assert!(worst_p > REL_34FB, "planted 3 (a compounding drift) NOT caught by the feedback differential (worst rel {worst_p:e}, drift {drift_p:+e})");
    let (_, worst_f, drift_f) = report("fused", &feedback_chains(&host, &root, &t, &t_pso, &fused, &start, w, h, frames));
    let (_, worst_e, drift_e) = report("exact", &feedback_chains(&host, &root, &t, &t_pso, &exact, &start, w, h, frames));
    eprintln!("verdict over {frames} frames: fused worst rel {worst_f:.3e} drift {drift_f:+.3e}; exact worst rel {worst_e:.3e} drift {drift_e:+.3e}; planted 3 worst rel {worst_p:.3e} drift {drift_p:+.3e}; tolerance {REL_34FB:e}");
    assert!(worst_f <= REL_34FB, "the native fused probe resolve drifts from its translation under its own history beyond the tolerance");
    assert!(worst_e <= REL_34FB, "the native exact probe resolve drifts from its translation under its own history beyond the tolerance");
}
