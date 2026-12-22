//! Our own compiled shaders in place of the translator's output, chosen by
//! the title program's hash (the binding contract: `shaders/replace/README.md`).
//!
//! The folder ([`folder`]) is `LARP_SHADER_REPLACE=<folder>` when that is
//! set, else the first that exists of `shader-replace` in the executable's
//! folder (a distribution's layout), then the build tree's
//! `target\shader-replace`, where the build compiles the replacements
//! ([`candidates`] lists them). The folder taken is logged, with any other set
//! that exists beside it, so a package's older shaders shadowing a local build
//! are visible instead of inferred (#2918).
//! `larp run` and `translate` stop at their start, with the folders
//! they looked for, when none is found or it cannot be read ([`open`]):
//! the programs the layer runs are those with their replacements.
//!
//! The folder holds `<hash>.<stage>.dxil`: the 16 hex digits the layer
//! prints for a program, and `vertex`, `pixel`, `compute` or `mesh`. Only
//! the code is replaced: the translation still runs (or comes from the
//! shader cache, which therefore never holds a replacement) and its
//! [`HostShader`] is kept, its `dxil` swapped for the file's bytes. So a
//! replacement binds a subset of what the translation binds; that is
//! checked against the container's `PSV0` at the program's first use.
//!
//! The folder is read once per process, at [`open`]; every file is checked
//! then and a file that is not a usable container is refused with one
//! line. A refused file, or a replacement whose bindings the host does not
//! declare, leaves the translation in place, as does one whose program uses
//! native 16-bit types (`float16_t`, `SFI0`) on a host device without native
//! 16-bit shader operations ([`device_refusal`]).
//!
//! PERF-PORT-1: with `LARP_RQ_5475=1` (or `counts`; launch, default unset) a
//! program that has a build in the folder's `rq/` (upstream #5475, xinsys, and
//! its follow-ups: the ray-query replacements compiled with 16-bit types, from
//! `shaders/replace-rq`) runs that build instead of the default one ([`rq_pick`]);
//! unset, `rq/` is neither read nor keyed and every pick is as before.
//!
//! Beside a container, `<hash>.<stage>.views` declares the structure views
//! the replacement traces with ray queries ([`View`]): what the translation
//! of a program in `sites::TABLE` declares when its walk is substituted, for
//! a program whose walk is not. [`apply`] adds them to the translation's
//! interface. A view declared with `positions` also has its top level's
//! instance array and the pool of the triangles' positions (`crate::rt`) and
//! the counters (`u252`) bound, for the replacement's position reads. A
//! `heap` line says the replacement also traces structures it picks from the
//! view heap by index, which the layer shows in their slots (`crate::rt`
//! "heap slots").
//!
//! A program that does not translate has no interface to take. Its
//! replacement comes with `<hash>.<stage>.interface` ([`Interface`]): the
//! interface is made from the console's layout and that file
//! ([`without_translation`]).
//!
//! NATIVE-PROGRAMS: `LARP_REWRITE_DIR=<folder>` (launch, default unset) names a second
//! folder, of the title's programs written again by hand ([`read_rewrites`]). Its files are
//! checked as this folder's and stand over them by program ([`rewrites_over`]); unset, nothing
//! of it is read and [`identity`] is as before.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use larp_shader::emit::ports::ExportRounding;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use larp_shader::emit::sites::{RTAS_VIEWS, SLOT_RT_COUNTS, SLOT_RTAS, USER_RTAS, is_rtas_slot};
use larp_shader::emit::{
    HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, StaticSampler, USER_DATA_SPACE,
    USER_GROUP_BASE, UserData,
};
use larp_shader::{Container, DxilProgram, FourCC, HwStage, NativeProgram, ResourceType, RootType, ShaderKind};

/// The stages a replacement can be for, as the layer names them.
const STAGES: [(&str, ShaderKind); 4] = [
    ("vertex", ShaderKind::Vertex),
    ("pixel", ShaderKind::Pixel),
    ("compute", ShaderKind::Compute),
    ("mesh", ShaderKind::Mesh),
];

/// The layer's name of a translated program's stage.
pub fn stage_name(stage: HwStage) -> Option<&'static str> {
    match stage {
        HwStage::Vs => Some("vertex"),
        HwStage::Ps => Some("pixel"),
        HwStage::Cs => Some("compute"),
        HwStage::Ms => Some("mesh"),
        _ => None,
    }
}

/// A resource bound by register, as `PSV0` lists it.
#[derive(Debug, Clone, Copy)]
struct Binding {
    /// PSV resource type: 1 sampler, 2 CBV, 3 to 5 SRV (typed, raw,
    /// structured), 6 to 9 UAV (the same, and structured with a counter).
    kind: u32,
    space: u32,
    lower: u32,
    upper: u32,
    /// Whether the resource is a `RaytracingAccelerationStructure` (DXIL
    /// resource kind 16, in the records of `PSV0` version 1 and later; a raw
    /// SRV by its type).
    structure: bool,
}

/// DXIL's resource kind of a `RaytracingAccelerationStructure`.
const KIND_STRUCTURE: u32 = 16;

/// A structure view a replacement declares: the host top level bound at
/// `t<SLOT_RTAS + k> space1` is the one the title's view names that begins
/// at dword `dword` of the descriptor table at root parameter `slot`, as the
/// translation of a substituted walk declares it (`emit::sites`: root SRV
/// `SLOT_RTAS + k` and a user-data dword of kind `USER_RTAS + k` naming the
/// table and dword, which the shader does not read).
///
/// With `positions` (the word after the dword): also the root UAVs
/// `u<SLOT_INSTANCES + k> space1`, the instance array of that top level,
/// `u<SLOT_POOL> space1`, the pool of the bottom levels' copies of their
/// triangles' positions, and `u<SLOT_RT_COUNTS> space1`, the counters the
/// replacement adds to (`crate::rt::POSITION_COUNTS_AT`), all read only but
/// the counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct View {
    k: u8,
    slot: u8,
    dword: u32,
    positions: bool,
}

impl std::fmt::Display for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (class, what) = match self.kind {
            4 if self.structure => ('t', "ray-tracing structure"),
            1 => ('s', "sampler"),
            2 => ('b', "constant buffer"),
            3 => ('t', "typed SRV"),
            4 => ('t', "raw SRV"),
            5 => ('t', "structured SRV"),
            6 => ('u', "typed UAV"),
            7 => ('u', "raw UAV"),
            8 => ('u', "structured UAV"),
            9 => ('u', "structured UAV with a counter"),
            _ => ('?', "resource of unknown type"),
        };
        write!(f, "{what} {class}{}", self.lower)?;
        if self.upper != self.lower {
            write!(f, "..{}", self.upper)?;
        }
        write!(f, " space{}", self.space)
    }
}

/// A compact key for the replacement filename's 16 hexadecimal digits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ReplacementHash(u64);

impl ReplacementHash {
    fn parse(hash: &str) -> Option<Self> {
        if hash.len() != 16 || !hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return None;
        }
        u64::from_str_radix(hash, 16).ok().map(Self)
    }
}

/// A usable file of the folder.
struct File {
    path: PathBuf,
    /// The container, its digest set if the file's did not match.
    bytes: Vec<u8>,
    /// Whether the file's digest was wrong (zero: compiled without
    /// validation) and was set.
    digest_set: bool,
    bindings: Vec<Binding>,
    /// Its program uses native 16-bit types ([`uses_native_16bit`]).
    native_16bit: bool,
    /// The structure views its `.views` file declares (none without one).
    views: Vec<View>,
    /// Its `.views` file has a `heap` line: it picks structures from the view heap.
    heap: bool,
    /// Its `.interface` file, for a program that does not translate.
    interface: Option<Interface>,
    /// Same program and interface compiled for the 2M-slot descriptor heap.
    wide: Option<Box<File>>,
    /// Sidecar `-Od` build for drivers whose compiler OOMs on the `-O3` binary.
    od: Option<Box<File>>,
    /// FRONTGROVE-P9-PORT: the P9 build of [`P9_HASH`] (folder [`P9_FOLDER`], with its own wide
    /// variant), used only with [`P9_SWITCH`] on ([`pick`]).
    p9: Option<Box<File>>,
    /// PERF-PORT-1: the same program compiled with its diagnostic counters (`LARP_RT_COUNTS`,
    /// `rq/rt-counts/`), read only with `LARP_RQ_5475=counts` ([`RqMode::Counts`]).
    counted: Option<Box<File>>,
    /// PERF-PORT-1: the program's build of upstream #5475 (folder [`RQ_FOLDER`], with its own
    /// wide, `-Od`, counters and P9 variants), read and used only with [`RQ_SWITCH`] on ([`rq_pick`]).
    rq: Option<Box<File>>,
    /// UNNEEDED-WORK-1 (vfrcp-larp #3765): the same program built with `LARP_SHADOW_LOADS`
    /// (folder [`LOADS_FOLDER`], with its own wide variant), used only with [`LOADS_SWITCH`] on.
    loads: Option<Box<File>>,
    /// RT-CYCLE: this build built again with the noise define [`NOISE_SWITCH`] or [`DITHER_SWITCH`]
    /// asks for (its folder beside it, [`noise_folders`], with its own wide variant); none with both off.
    noise: Option<Box<File>>,
}

/// The usable files of the folder, or why the folder was not read.
static FOLDER: OnceLock<Result<HashMap<(ReplacementHash, &'static str), File>, String>> =
    OnceLock::new();

/// Programs replaced; files refused (when the folder was read, or at a
/// program's first use); files whose program does not translate.
static REPLACED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static UNTRANSLATED: AtomicU64 = AtomicU64::new(0);
/// Programs replaced without a translation (an interface from the layout and the file).
static WITHOUT: AtomicU64 = AtomicU64::new(0);

/// What the folder [`open`] read holds, taken just before [`read`]: its path
/// and every file of it and of its variant folders, by name and bytes
/// ([`folder_identity`]).
static READ_IDENTITY: OnceLock<[u8; 32]> = OnceLock::new();

/// Likewise what the rewrites' folder holds ([`rewrite_folder`]), when [`open`] read one.
static REWRITE_IDENTITY: OnceLock<[u8; 32]> = OnceLock::new();

/// RECOMP-1: rewrites made for a pixel pipeline that rounds its colours
/// (`<hash>.pixel.round-<cut>-<half>.dxil`, [`read_rounded_rewrites`]), by program and rounding.
static ROUNDED: OnceLock<HashMap<(ReplacementHash, ExportRounding), File>> = OnceLock::new();

/// The rewrites' folder [`open`] read: a file of it is a rewrite, made for one rounding
/// ([`apply_rounded`]).
static REWRITE_DIR: OnceLock<PathBuf> = OnceLock::new();

/// What identifies the replacements this run uses, for the pipelines' warm
/// manifest (`pipeline::manifest`): whether they are switched off, whether
/// and why the folder was not read, and what it holds ([`READ_IDENTITY`]).
pub(crate) fn identity() -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&[u8::from(switched_off())]);
    match FOLDER.get() {
        None => {
            hash.update(b"unopened");
        }
        Some(Err(why)) => {
            hash.update(b"unread");
            hash.update(why.as_bytes());
        }
        Some(Ok(_)) => {
            hash.update(b"read");
            hash.update(READ_IDENTITY.get().map_or(&[0u8; 32][..], |id| &id[..]));
        }
    }
    // VODKA-PORT-1: the per-program vodka switches gate which of the folder's
    // files are ACTIVE, not the folder's bytes, so the folder identity alone
    // would serve a stale pipeline blob across a toggle. Key the switches too.
    // A switch on by default keys its state (`1` on, `0` off): unset reads as `1` did.
    for (_, switch) in VODKA_SWITCHES {
        hash.update(switch.as_bytes());
        hash.update(b"=");
        if VODKA_ON_UNSET.contains(&switch) {
            hash.update(if larp_core::switch::on_unless_off(switch) { b"1" } else { b"0" });
        } else if let Some(value) = std::env::var_os(switch) {
            hash.update(value.as_encoded_bytes());
        }
        hash.update(&[0]);
    }
    // FRONTGROVE-P9-PORT: the switch picks another file of the folder (not hashed by
    // `folder_identity` unless on): keyed only when on, so the default identity is unchanged.
    if p9_asked() {
        hash.update(P9_SWITCH.as_bytes());
        hash.update(b"=1");
    }
    // RT-CYCLE: likewise LARP_RT_NOISE_SHUFFLE, keyed only when on (its folders are hashed then too).
    for folder in noise_folders() {
        hash.update(b"noise folder ");
        hash.update(folder.as_bytes());
    }
    // NATIVE-PROGRAMS: the rewrites' folder, keyed only when one is named.
    if let Some(dir) = rewrite_folder() {
        hash.update(b"rewrites ");
        hash.update(&REWRITE_IDENTITY.get().copied().unwrap_or_else(|| folder_identity(&dir)));
    }
    // PERF-PORT-1: likewise `LARP_RQ_5475`, keyed only when on (its folders are hashed then too).
    match rq_mode() {
        RqMode::Off => {}
        mode => {
            hash.update(RQ_SWITCH.as_bytes());
            hash.update(if mode == RqMode::Counts { b"=counts".as_slice() } else { b"=1".as_slice() });
        }
    }
    *hash.finalize().as_bytes()
}

/// The folder's path and its files and those of its variant folders
/// ([`attach_variants`]), each by its path in the folder and its bytes, in
/// sorted order; a file that does not read counts by its error's kind.
fn folder_identity(dir: &Path) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    let mut part = |bytes: &[u8]| {
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    };
    part(dir.as_os_str().as_encoded_bytes());
    // (the P9 folders only when the switch can pick them: the default identity is as before)
    let p9_subs: &[&str] = if p9_asked() { &["p9", "p9/heap-2097152"] } else { &[] };
    // (and the #5475 folders only with LARP_RQ_5475 on)
    let rq_subs: &[&str] = if rq_mode() == RqMode::Off { &[] } else { &RQ_SUBS };
    // (and the #3765 folders only with LARP_CUT_SHADOW_LOADS on)
    let loads_subs: &[&str] = if loads_asked() { &LOADS_SUBS } else { &[] };
    // (and the noise-shuffle folders only with LARP_RT_NOISE_SHUFFLE on)
    let noise_subs = noise_subs();
    let noise_subs: Vec<&str> = noise_subs.iter().map(String::as_str).collect();
    for sub in ["", "heap-2097152", "nvidia-od", "nvidia-od/heap-2097152"]
        .iter()
        .chain(p9_subs)
        .chain(rq_subs)
        .chain(loads_subs)
        .copied()
        .chain(noise_subs)
    {
        let at = if sub.is_empty() { dir.to_path_buf() } else { dir.join(sub) };
        let Ok(entries) = std::fs::read_dir(&at) else {
            part(format!("{sub}: none").as_bytes());
            continue;
        };
        let mut names: Vec<_> =
            entries.flatten().filter(|e| e.path().is_file()).map(|e| e.file_name()).collect();
        names.sort();
        part(format!("{sub}: {}", names.len()).as_bytes());
        for name in names {
            part(name.as_encoded_bytes());
            match std::fs::read(at.join(&name)) {
                Ok(bytes) => part(&bytes),
                Err(e) => part(format!("unreadable: {:?}", e.kind()).as_bytes()),
            }
        }
    }
    *hash.finalize().as_bytes()
}

/// The programs whose replacement in use picks structures from the view heap, by hash.
static HEAP: std::sync::Mutex<Vec<ReplacementHash>> = std::sync::Mutex::new(Vec::new());
/// #4037: set (Release) once [`HEAP`] holds a program; it is never emptied while the layer runs.
static HEAP_NONEMPTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What `<hash>.<stage>.interface` declares, one per line (`#` begins a comment):
/// - `user <index> group-base`: user-data dword `index` is the number of the first thread
///   group in x (`USER_GROUP_BASE`), which a dispatch in parts sets;
/// - `strides`: the root SRV `t<SLOT_STRIDES> space1`, the stride table of the view heap's
///   buffer views, which also has those views made ready for the dispatch;
/// - `sampler <n> <w0> <w1> <w2> <w3> [compare]`: the immediate sampler `s<n> space0`, the
///   console's four sampler words in hex (a comparison sampler with `compare`), `n` from 0
///   without gaps.
///
/// The rest of the interface is the console layout's (see [`without_translation`]).
#[derive(Debug, Clone, Default)]
struct Interface {
    group_base: Option<u32>,
    strides: bool,
    samplers: Vec<([u32; 4], bool)>,
}

/// VODKA-PORT-1 item 2: the ported skuza-oss/vodka compute replacements
/// (GPL-3.0-or-later; credit skuza-oss / Antigravity and the sprint authors),
/// each behind its own switch, DEFAULT off = the translation. b1317a69 is
/// high-risk (VODKA #23: an AMD device removal at its dispatch; the pass is
/// load-bearing — removing it renders black — so it is never simply dropped,
/// only switched, and judged carefully on NVIDIA). The three others target
/// the 1 MiB-slot view heap layout (null slot 606782); on the wide heap they
/// have no variant and are refused (the translation is used).
const VODKA_SWITCHES: [(&str, &str); 4] = [
    ("f0c91b4d2578f5bf", "LARP_VODKA_F0C91B4D"),
    ("eae3498e6553afa8", "LARP_VODKA_EAE3498E"),
    ("a25ed0e3d4d521ba", "LARP_VODKA_A25ED0E3"),
    ("b1317a69b11072be", "LARP_VODKA_B1317A69"),
];

/// The vodka switches on by default (since 21 Dec, SWITCH-CLEANUP-2; `0` turns one off).
const VODKA_ON_UNSET: [&str; 1] = ["LARP_VODKA_EAE3498E"];

/// Whether a replacement hash is kept: a vodka hash only when its switch is
/// on; every other hash always (the normal replacement set, unchanged).
fn vodka_kept(hash: &str) -> bool {
    match VODKA_SWITCHES.iter().find(|(h, _)| *h == hash) {
        None => true,
        Some((h, switch)) => {
            let on = if VODKA_ON_UNSET.contains(switch) { larp_core::switch::on_unless_off(switch) } else { larp_core::switch::on(switch) };
            on && !crate::reflections::takes(h, switch)
        }
    }
}

/// FRONTGROVE-P9-PORT (Frontgrove / Zeonymous, GPL-3.0-or-later): `LARP_P9_6D7FE774=1` (launch,
/// default off) runs the P9 build of `6d7fe7745ab9c6d8` (RaytraceVBuffer_RayBinning_ShaderBinning_
/// Mixed_WithFar): P9-A, the bin counts by WaveMatch (one atomic add per distinct bin per wave, the
/// same counts), and P9-B, no writes of the position / facing counters `rt::positions_report` reads.
/// `apps/larp/build.rs` writes it to `p9/` (and `p9/heap-2097152/`) of the folder; off, or without
/// that file, the program's default build is used, which is today's.
pub(crate) const P9_HASH: &str = "6d7fe7745ab9c6d8";
pub(crate) const P9_SWITCH: &str = "LARP_P9_6D7FE774";
const P9_FOLDER: &str = "p9";
const P9_FILE: &str = "6d7fe7745ab9c6d8.compute.dxil";

/// Whether [`P9_SWITCH`] asks for the P9 build.
fn p9_asked() -> bool {
    #[cfg(test)]
    if let Some(value) = larp_core::switch::override_raw(P9_SWITCH) {
        return larp_core::switch::on_value(P9_SWITCH, value.as_deref());
    }
    larp_core::switch::on(P9_SWITCH)
}

/// UNNEEDED-WORK-1 (vfrcp-larp #3765, ZerefDragnee1l, GPL-3.0-or-later): `LARP_CUT_SHADOW_LOADS`
/// (launch, on by default since 21 Dec, `0` turns it off) runs, for each program that includes `trace_shadow_rays.hlsli`, its build
/// with `LARP_SHADOW_LOADS` (`apps/larp/build.rs` writes it to `loads3765/` of the folder and of its
/// `rq/`): the candidate body reads each view's shift once and pairs of dwords with one Load2, and
/// reads the light record once where it read it twice (the geometry record is the light record).
/// Off, or without that file, the build used is today's. Not with `LARP_RQ_5475=counts` (the
/// counted builds are diagnostics) nor over a P9 build (6d7fe774 does not include the trace).
pub(crate) const LOADS_SWITCH: &str = "LARP_CUT_SHADOW_LOADS";
const LOADS_FOLDER: &str = "loads3765";
/// The folders under the replacements' folder [`LOADS_SWITCH`] reads ([`attach_variants`]).
const LOADS_SUBS: [&str; 4] = ["loads3765", "loads3765/heap-2097152", "rq/loads3765", "rq/loads3765/heap-2097152"];

/// Whether [`LOADS_SWITCH`] asks for the #3765 builds.
fn loads_asked() -> bool {
    #[cfg(test)]
    if let Some(value) = larp_core::switch::override_raw(LOADS_SWITCH) {
        return larp_core::switch::on_unless_off_in(LOADS_SWITCH, value.as_deref().map(std::ffi::OsStr::new));
    }
    larp_core::switch::on_unless_off(LOADS_SWITCH)
}

/// The #3765 build of `base` (file `fname`) under `at`, with its wide variant; `None` without
/// the switch or the file.
fn loads_variant(at: &Path, base: &File, fname: &std::ffi::OsStr, label: &str, refused: &mut u64) -> Option<File> {
    if !loads_asked() {
        return None;
    }
    let at = at.join(LOADS_FOLDER);
    load_variant(&at.join(fname), base, label, refused).map(|mut f| {
        f.wide = load_variant(&at.join("heap-2097152").join(fname), base, label, refused).map(Box::new);
        f.noise = noise_variant(&at, base, fname, label, refused).map(Box::new);
        f
    })
}

/// RT-CYCLE: `LARP_RT_NOISE_SHUFFLE` (launch, default off) runs, for each program that reads the
/// title's 128 x 128 x 8 blue-noise volume through `LARP_NOISE_AT` (`shaders/replace/noise_shuffle.hlsli`:
/// the ray-traced shadow traces and the reflections' trace, whose layer is stepped by a frame count),
/// another build of it (`apps/larp/build.rs` writes them under the folder of each build: the folder's,
/// `loads3765/`, `rq/`, `rq/loads3765/`):
/// - `1` (an on word): `noise-shuffle/`, each pass through the 8 layers reads the volume moved in x and y
///   by an offset hashed from the pass's number;
/// - `freeze` (diagnostic): `noise-freeze/`, layer 0 always;
/// - `+<n>` or `<n>` (n from 2; diagnostic): `noise-plus<n>/`, the layer of the counter plus n;
/// - either with `-alt` (`freeze-alt`, `+16-alt`): the `-alt` build, which does so only while bit 7
///   of the program's own counter is set (128 counts as today, 128 changed: both in one capture).
/// `LARP_COMPOSITE_NOISE` (launch, default off) does the same for the final composite's dither
/// (`LARP_DITHER_LAYER`, 7c649c422f6208e4): `freeze` (`dither-freeze/`), `+<n>` (`dither-plus<n>/`), or
/// `stamp` (`dither-stamp/`: the dither as today, the frame word written into the top left corner).
/// Off, or without the file, the build used is today's. Not over a counted build (`LARP_RQ_5475=counts`).
pub(crate) const NOISE_SWITCH: &str = "LARP_RT_NOISE_SHUFFLE";
pub(crate) const DITHER_SWITCH: &str = "LARP_COMPOSITE_NOISE";

/// The folder a value of [`NOISE_SWITCH`] (`dither` false) or [`DITHER_SWITCH`] asks for; `None` off.
fn noise_folder_of(value: Option<&str>, dither: bool) -> Option<String> {
    let switch = if dither { DITHER_SWITCH } else { NOISE_SWITCH };
    let word = value?.trim().trim_matches('"').trim().to_ascii_lowercase();
    let prefix = if dither { "dither" } else { "noise" };
    if dither && word == "stamp" {
        return Some("dither-stamp".to_owned());
    }
    // `-alt`: the gated build, changed only in every second 128 counts.
    let (base, alt) = word.strip_suffix("-alt").map_or((word.as_str(), ""), |b| (b, "-alt"));
    if base == "freeze" {
        return Some(format!("{prefix}-freeze{alt}"));
    }
    if let Ok(n) = base.strip_prefix('+').unwrap_or(base).parse::<u32>()
        && (2..=1024).contains(&n)
    {
        return Some(format!("{prefix}-plus{n}{alt}"));
    }
    if !dither && matches!(word.as_str(), "1" | "on" | "true" | "yes") {
        return Some("noise-shuffle".to_owned());
    }
    if !matches!(word.as_str(), "" | "0" | "off" | "false" | "no") {
        tracing::warn!("{switch}={word}: not a value it takes (freeze, +<n>, either with -alt{}); off", if dither { ", stamp" } else { ", 1" });
    }
    None
}

/// `LARP_SHADOW_HISTORY` (launch, `strong` by default since 21 Dec, `0` turns it off): a named deviation from the title in its distant sun
/// shadow, 17829ac71aab4e8d, afeea48bbb9913ad, a1b20bc47e3c9597 and e8c962358d862e3f
/// (`shaders/replace/shadow_history.hlsli` says what and when): a word whose history the title refuses,
/// because its turn or the jitter made it the other surface, takes the history of the same surface beside
/// it instead of starting again from one ray. `careful` (or an on word): `shadow-history/`; `strong`: `shadow-history-strong/`.
/// They are read and picked as the noise builds are (no program has both). Off, or without the file,
/// the build used is today's.
pub(crate) const SHADOW_SWITCH: &str = "LARP_SHADOW_HISTORY";

/// The folder a value of [`SHADOW_SWITCH`] asks for; `None` off.
fn shadow_folder_of(value: Option<&str>) -> Option<String> {
    // Unset: `strong`, the code's default since 21 Dec (proven in the n98-watch set).
    let word = value.unwrap_or("strong").trim().trim_matches('"').trim().to_ascii_lowercase();
    match word.as_str() {
        "careful" | "1" | "on" | "true" | "yes" => Some("shadow-history".to_owned()),
        "strong" => Some("shadow-history-strong".to_owned()),
        "" | "0" | "off" | "false" | "no" => None,
        _ => {
            tracing::warn!("{SHADOW_SWITCH}={word}: not a value it takes (careful, strong); off");
            None
        }
    }
}

/// The folders of builds with another define this run reads: the noise switches' (the RT one first),
/// then [`SHADOW_SWITCH`]'s (a test's overrides first).
fn noise_folders() -> Vec<String> {
    let read = |switch: &str| {
        #[cfg(test)]
        if let Some(value) = larp_core::switch::override_raw(switch) {
            return value;
        }
        std::env::var(switch).ok()
    };
    #[cfg(not(test))]
    {
        static FOLDERS: OnceLock<Vec<String>> = OnceLock::new();
        FOLDERS
            .get_or_init(|| {
                [false, true]
                    .into_iter()
                    .filter_map(|d| noise_folder_of(read(if d { DITHER_SWITCH } else { NOISE_SWITCH }).as_deref(), d))
                    .chain(shadow_folder_of(read(SHADOW_SWITCH).as_deref()))
                    .collect()
            })
            .clone()
    }
    #[cfg(test)]
    {
        [false, true]
            .into_iter()
            .filter_map(|d| noise_folder_of(read(if d { DITHER_SWITCH } else { NOISE_SWITCH }).as_deref(), d))
            .chain(shadow_folder_of(read(SHADOW_SWITCH).as_deref()))
            .collect()
    }
}

/// Whether some noise build is asked for.
fn noise_asked() -> bool {
    !noise_folders().is_empty()
}

/// The folders under the replacements' folder the noise switches read ([`attach_variants`]).
fn noise_subs() -> Vec<String> {
    let mut subs = Vec::new();
    for folder in noise_folders() {
        for parent in ["", "loads3765/", "rq/", "rq/loads3765/"] {
            subs.push(format!("{parent}{folder}"));
            subs.push(format!("{parent}{folder}/heap-2097152"));
        }
    }
    subs
}

/// The noise build of the build of `base` (file `fname`) in folder `at`: of the folders asked
/// ([`noise_folders`]) the first that holds the file, with its wide variant; `None` without.
fn noise_variant(at: &Path, base: &File, fname: &std::ffi::OsStr, label: &str, refused: &mut u64) -> Option<File> {
    noise_folders().into_iter().find_map(|folder| {
        let at = at.join(&folder);
        let label = format!("{label} {folder}");
        load_variant(&at.join(fname), base, &label, refused).map(|mut f| {
            f.wide = load_variant(&at.join("heap-2097152").join(fname), base, &label, refused).map(Box::new);
            f
        })
    })
}

/// Whether some program was put in place with its P9 build ([`apply`]): then the position and
/// facing counters of `6d7fe7745ab9c6d8` are not written, and `rt::positions_report` says it has
/// no data rather than print what the other programs alone counted.
static P9_APPLIED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn p9_applied() -> bool {
    P9_APPLIED.load(Relaxed)
}

/// PERF-PORT-1 item 2 (upstream #5475 by xinsys, with 905c8040 / 321ac4f3 / 5ea84561 by
/// aptenstudio, 35746f06 by montesbelosent-cloud, 62785bee by Hoernchen, 9e7b1c3c by jstBRA;
/// GPL-3.0-or-later): `LARP_RQ_5475` (launch, plain builds by default since 21 Dec) runs, for each program the folder's
/// [`RQ_FOLDER`] holds a build of, that build: `1` the plain one (no diagnostic counters, as
/// upstream ships it), `counts` the one with the position counters (`rq/rt-counts/`, which
/// `rt::positions_report` reads). An off word: `rq/` is not read and nothing changes.
pub(crate) const RQ_SWITCH: &str = "LARP_RQ_5475";
const RQ_FOLDER: &str = "rq";
/// The folders under the replacements' folder `LARP_RQ_5475` reads ([`attach_variants`]).
const RQ_SUBS: [&str; 8] = [
    "rq",
    "rq/heap-2097152",
    "rq/nvidia-od",
    "rq/nvidia-od/heap-2097152",
    "rq/rt-counts",
    "rq/rt-counts/heap-2097152",
    "rq/p9",
    "rq/p9/heap-2097152",
];

/// What [`RQ_SWITCH`] asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RqMode {
    Off,
    Plain,
    Counts,
}

/// [`RqMode`] of a switch value: unset is the plain builds (the code's default since 21 Dec), an
/// off word is off, `counts` the counted builds, any other value (an on word; another with the
/// switch's warning) the plain builds.
fn rq_mode_of(value: Option<&str>) -> RqMode {
    match value {
        None => RqMode::Plain,
        Some(v) if v.trim().trim_matches('"').trim().eq_ignore_ascii_case("counts") => RqMode::Counts,
        v if larp_core::switch::on_value(RQ_SWITCH, v) => RqMode::Plain,
        _ => RqMode::Off,
    }
}

/// What [`RQ_SWITCH`] asks for in this run (a test's override first).
fn rq_mode() -> RqMode {
    #[cfg(test)]
    if let Some(value) = larp_core::switch::override_raw(RQ_SWITCH) {
        return rq_mode_of(value.as_deref());
    }
    static MODE: OnceLock<RqMode> = OnceLock::new();
    *MODE.get_or_init(|| rq_mode_of(std::env::var(RQ_SWITCH).ok().as_deref()))
}

/// Which build of a program [`pick`] starts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RqPick {
    /// The switch is off, or the folder has no #5475 build of the program: the default build.
    Default,
    /// The #5475 build.
    Rq,
    /// The switch is on, but the folder in use holds the micromap bake's copy of the program
    /// (`omm-bake.marker`), which the #5475 build lacks: the default (bake) build (said).
    KeptForBake,
}

/// The decision of [`rq_source`], from what it reads: kept apart so a test can give each case.
fn rq_pick(hash: &str, mode: RqMode, has_rq: bool, bake_folder: bool) -> RqPick {
    if mode == RqMode::Off || !has_rq {
        return RqPick::Default;
    }
    if hash == P9_HASH && bake_folder {
        return RqPick::KeptForBake;
    }
    RqPick::Rq
}

/// The build of program `hash` that [`pick`] starts from: its #5475 build when [`rq_pick`] says
/// so, else `base` itself.
fn rq_source<'a>(hash: &str, base: &'a File) -> &'a File {
    let mode = rq_mode();
    let bake = mode != RqMode::Off && hash == P9_HASH && omm_bake_available();
    match (rq_pick(hash, mode, base.rq.is_some(), bake), base.rq.as_deref()) {
        (RqPick::Rq, Some(rq)) => rq,
        _ => base,
    }
}

/// Whether some program runs a build that leaves out the position / facing counters the default
/// build writes ([`apply`]): the P9 build, or a plain #5475 build of a program that reads
/// positions. `rt::positions_report` then says it has no data, and why.
static RQ_UNCOUNTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Why the position counters are not a measurement in this run, if they are not.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn counters_left_out() -> Option<String> {
    if p9_applied() {
        return Some(format!("6d7fe7745ab9c6d8 runs its P9 build, {P9_SWITCH}=1, which does not write these counters"));
    }
    RQ_UNCOUNTED.load(Relaxed).then(|| {
        format!("programs run their #5475 builds without the counters ({RQ_SWITCH}=1; {RQ_SWITCH}=counts writes them)")
    })
}

/// The start's line on [`RQ_SWITCH`]: how many programs have a #5475 build, and of which kinds.
fn rq_said(files: &HashMap<(String, &'static str), File>) {
    let mode = rq_mode();
    if mode == RqMode::Off {
        return;
    }
    let rq: Vec<&File> = files.values().filter_map(|f| f.rq.as_deref()).collect();
    let line = format!(
        "{RQ_SWITCH}={}: {} programs have a #5475 build (wide {}, -Od {}, counters {}, P9 {}, native 16-bit {}); the others run their default build",
        if mode == RqMode::Counts { "counts" } else { "1" },
        rq.len(),
        rq.iter().filter(|f| f.wide.is_some()).count(),
        rq.iter().filter(|f| f.od.is_some()).count(),
        rq.iter().filter(|f| f.counted.is_some()).count(),
        rq.iter().filter(|f| f.p9.is_some()).count(),
        rq.iter().filter(|f| f.native_16bit).count(),
    );
    if rq.is_empty() {
        tracing::warn!("shader replacements: {line}: the folder has no rq/ builds");
    } else {
        tracing::info!("shader replacements: {line}");
    }
    if files.get(&(P9_HASH.to_owned(), "compute")).is_some_and(|f| f.rq.is_some()) && omm_bake_available() {
        tracing::info!(
            "shader replacements: {P9_HASH} keeps its micromap bake build (this folder's omm-bake.marker): its #5475 build has no bake"
        );
    }
}

/// The start's line on [`NOISE_SWITCH`]: how many programs have a noise-shuffle build, of each build.
fn noise_said(files: &HashMap<(String, &'static str), File>) {
    if !noise_asked() {
        return;
    }
    let shuffled = |f: &File| f.noise.is_some();
    let default = files.values().filter(|f| shuffled(f)).count();
    let loads = files.values().filter_map(|f| f.loads.as_deref()).filter(|f| shuffled(f)).count();
    let rq = files.values().filter_map(|f| f.rq.as_deref()).filter(|f| shuffled(f)).count();
    let rq_loads = files.values().filter_map(|f| f.rq.as_deref()?.loads.as_deref()).filter(|f| shuffled(f)).count();
    let line = format!(
        "{NOISE_SWITCH} / {DITHER_SWITCH} / {SHADOW_SWITCH}: folders {:?}: programs with such a build: default {default}, #3765 {loads}, #5475 {rq}, #5475 #3765 {rq_loads}; \
         a picked build without one runs as before",
        noise_folders()
    );
    if default + loads + rq + rq_loads == 0 {
        tracing::warn!("shader replacements: {line}: the folder has none of these builds");
    } else {
        tracing::info!("shader replacements: {line}");
    }
}

/// Which build of program `hash` is used, before the heap's variant is taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum P9Pick {
    /// Not the P9 program, or the switch is off: the default build.
    Default,
    /// The P9 build.
    P9,
    /// The switch is on and the folder has no P9 build of the program: the default build (said).
    MissingP9,
    /// The switch is on, the wide heap is in use, and the P9 build has no wide variant: the
    /// default build's wide variant (said).
    MissingP9Wide,
}

/// The decision of [`pick`], from what it reads: kept apart so a test can give each case.
fn p9_pick(hash: &str, asked: bool, has_p9: bool, has_p9_wide: bool, wide_heap: bool) -> P9Pick {
    if hash != P9_HASH || !asked {
        return P9Pick::Default;
    }
    match (has_p9, wide_heap, has_p9_wide) {
        (false, _, _) => P9Pick::MissingP9,
        (true, true, false) => P9Pick::MissingP9Wide,
        (true, _, _) => P9Pick::P9,
    }
}

/// The build of `base` (program `hash`) to use: its P9 build when [`p9_pick`] says so, else
/// itself; then the variant for the heap in use ([`pick_heap_variant`]).
fn pick<'a>(hash: &str, base: &'a File) -> Option<&'a File> {
    // PERF-PORT-1: the #5475 build when LARP_RQ_5475 picks it (else `base`, as before); a #5475
    // build without the heap's variant leaves the default build's.
    let source = rq_source(hash, base);
    let picked = pick_in(hash, source);
    if std::ptr::eq(source, base) { picked } else { picked.or_else(|| pick_in(hash, base)) }
}

/// [`pick`] within one build (`base` or its #5475 build): its P9 build when [`p9_pick`] says so,
/// else its counted build with `LARP_RQ_5475=counts` (only #5475 builds have one), else itself;
/// then the variant for the heap in use ([`pick_heap_variant`]).
fn pick_in<'a>(hash: &str, base: &'a File) -> Option<&'a File> {
    let wide_heap = larp_shader::emit::view_heap_limit() == (1 << 21) - 1;
    let p9 = base.p9.as_deref();
    match p9_pick(hash, p9_asked(), p9.is_some(), p9.is_some_and(|f| f.wide.is_some()), wide_heap) {
        P9Pick::P9 => p9.and_then(pick_heap_variant),
        P9Pick::Default | P9Pick::MissingP9 | P9Pick::MissingP9Wide => {
            let counted = (rq_mode() == RqMode::Counts).then_some(base.counted.as_deref()).flatten();
            // UNNEEDED-WORK-1: the #3765 build with LARP_CUT_SHADOW_LOADS on (not over a counted
            // build); without its heap's variant, the build as before.
            let loads = (counted.is_none() && loads_asked()).then_some(base.loads.as_deref()).flatten();
            // RT-CYCLE: of the build so picked, its noise-shuffle build with LARP_RT_NOISE_SHUFFLE on;
            // without its heap's variant, the build itself.
            let shuffled = |build: &'a File| {
                noise_asked().then_some(build.noise.as_deref()).flatten().and_then(pick_heap_variant)
            };
            counted
                .and_then(pick_heap_variant)
                .or_else(|| loads.and_then(|f| shuffled(f).or_else(|| pick_heap_variant(f))))
                .or_else(|| shuffled(base).or_else(|| pick_heap_variant(base)))
        }
    }
}

/// The start's line on [`P9_HASH`]: which build of it this run uses, and why (after the folder is
/// read; the heap is told by the time programs are put in place, and [`apply`] names the file).
fn p9_said(files: &HashMap<(String, &'static str), File>) {
    let asked = p9_asked();
    let Some(base) = files.get(&(P9_HASH.to_owned(), "compute")) else {
        if asked {
            tracing::warn!(
                switch = P9_SWITCH,
                "6d7fe7745ab9c6d8: P9 asked, but the folder has no replacement of the program: the translation is used"
            );
        }
        return;
    };
    let p9 = base.p9.as_deref();
    let (has_p9, has_p9_wide) = (p9.is_some(), p9.is_some_and(|f| f.wide.is_some()));
    let narrow = p9_pick(P9_HASH, asked, has_p9, has_p9_wide, false);
    let wide = p9_pick(P9_HASH, asked, has_p9, has_p9_wide, true);
    let text = |p: P9Pick| match p {
        P9Pick::Default => "default (today's build)",
        P9Pick::P9 => "P9 (Frontgrove P9-A WaveMatch bins + P9-B no position counters)",
        P9Pick::MissingP9 => "default: P9 asked but the folder has no p9/ build of the program",
        P9Pick::MissingP9Wide => "default: P9 asked but p9/heap-2097152/ is missing",
    };
    let line = format!(
        "6d7fe7745ab9c6d8 variant picked ({P9_SWITCH}={}): 1M-slot heap: {}; 2M-slot heap: {}",
        u8::from(asked),
        text(narrow),
        text(wide)
    );
    if matches!(narrow, P9Pick::MissingP9) || matches!(wide, P9Pick::MissingP9Wide) {
        tracing::warn!("shader replacements: {line}");
    } else {
        tracing::info!("shader replacements: {line}");
    }
}

fn entry(hash: &str, stage: &str) -> Option<&'static File> {
    let stage = STAGES.iter().find(|s| s.0 == stage)?.0;
    let hash = ReplacementHash::parse(hash)?;
    files().get(&(hash, stage))
}

fn pick_heap_variant(file: &File) -> Option<&File> {
    if larp_shader::emit::view_heap_limit() == (1 << 21) - 1 {
        return file.wide.as_deref();
    }
    Some(file)
}

/// Whether the folder has a replacement for program `hash` of `stage`, which
/// [`apply`] may put in place of its translation: its code reads the
/// translation's table constant views through the lists
/// (`larp_shader::emit::translate_with_lists`).
pub(crate) fn has(hash: &str, stage: &str) -> bool {
    // (or a rewrite for one of its rounded pipelines: its code reads through the lists too)
    entry(hash, stage).is_some() || rounded_has(hash, stage)
}

/// Whether some rounded pipeline of program `hash` of `stage` has a rewrite of its own.
fn rounded_has(hash: &str, stage: &str) -> bool {
    stage == "pixel"
        && ReplacementHash::parse(hash).is_some_and(|h| ROUNDED.get().is_some_and(|r| r.keys().any(|k| k.0 == h)))
}

/// The usable file for program `hash` of `stage`.
fn file(hash: &str, stage: &str) -> Option<&'static File> {
    entry(hash, stage).and_then(|base| pick(hash, base))
}

/// Reads the folder, once. Called at the start of `larp run` and
/// `translate`, before any program is translated; each stops on the error,
/// which names the folders looked for. `built` lists the build's base replacement
/// filenames (`.dxil`, `.views`, and `.interface`), one per line, for diagnosing
/// an incomplete default folder.
pub fn open(built: &str) -> Result<(), String> {
    FOLDER
        .get_or_init(|| {
            if switched_off() {
                tracing::info!(
                    "shader replacements: off (LARP_SHADER_REPLACE=0), every shader is the translation's"
                );
                return Ok(HashMap::new());
            }
            let named = std::env::var_os("LARP_SHADER_REPLACE").as_deref().and_then(named_folder);
            let (dir, expected) = match named {
                Some(dir) => {
                    // The packaged launchers explicitly name the folder beside larp.exe.
                    let packaged = std::env::current_exe().is_ok_and(|exe| is_packaged_folder(&dir, &exe));
                    (dir, if packaged { built } else { "" })
                }
                None => (folder()?, built),
            };
            // Before the files load: an edit while reading changes this, so it fails closed.
            let _ = READ_IDENTITY.set(folder_identity(&dir));
            let rewrites = rewrite_folder();
            if let Some(over) = &rewrites {
                let _ = REWRITE_IDENTITY.set(folder_identity(over));
            }
            read(&dir, expected).map(|mut files| {
                if let Some(over) = &rewrites {
                    let _ = REWRITE_DIR.set(over.clone());
                    let rounded = read_rounded_rewrites(over)
                        .into_iter()
                        .filter_map(|((hash, rounding), file)| Some(((ReplacementHash::parse(&hash)?, rounding), file)))
                        .collect();
                    let _ = ROUNDED.set(rounded);
                    let (stood, new, kept) = rewrites_over(&mut files, read_rewrites(over));
                    REFUSED.fetch_add(kept, Relaxed);
                    tracing::info!(
                        folder = %over.display(),
                        over_a_replacement = stood,
                        over_a_translation = new,
                        "shader rewrites ({REWRITE_SWITCH}): these programs run their rewrite"
                    );
                }
                compact(files)
            })
        })
        .as_ref()
        .map(|_| ())
        .map_err(Clone::clone)
}

/// `LARP_SHADER_REPLACE=0` (or `off`): no replacement is read and every
/// shader is the translation's, to tell a fault that goes with a
/// replacement from one that does not without moving the folder.
fn switched_off() -> bool {
    std::env::var("LARP_SHADER_REPLACE").is_ok_and(|v| off_value(&v))
}

/// Whether a `LARP_SHADER_REPLACE` value is an off value: `0`, `off` or
/// `none`, in any case, the spaces and quotes around it left out. (`OFF`
/// was taken for a folder of that name, and `larp run` stopped at the start.)
fn off_value(value: &str) -> bool {
    let value = value.trim().trim_matches('"').trim();
    ["0", "off", "none"].iter().any(|off| value.eq_ignore_ascii_case(off))
}

/// The folder a `LARP_SHADER_REPLACE` value names, the spaces and quotes
/// around it left out as for the other folder variables
/// ([`larp_core::config::env_path_value`]): a cmd line's `set X=<folder> &&
/// ...` keeps the space before `&&`, `set X="<folder>"` keeps the quotes, and
/// the folder with either could not be read, which stopped `larp run` at the
/// start. Nothing left names none (the default folders are looked for, as
/// when it is unset).
fn named_folder(value: &std::ffi::OsStr) -> Option<PathBuf> {
    larp_core::config::env_path_value(value)
}

/// The usable files, read by [`open`] at the start.
fn files() -> &'static HashMap<(ReplacementHash, &'static str), File> {
    FOLDER.get().and_then(|f| f.as_ref().ok()).expect("shader_replace::open succeeded at the start")
}

/// Whether a named folder is the package's, including a relative path to it.
fn is_packaged_folder(dir: &Path, exe: &Path) -> bool {
    let Some(parent) = exe.parent() else { return false };
    let beside = parent.join("shader-replace");
    dir == beside || matches!((dir.canonicalize(), beside.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// Active replacements that cannot be used with the wide descriptor heap.
pub(super) fn missing_wide_variants() -> usize {
    FOLDER
        .get()
        .and_then(|folder| folder.as_ref().ok())
        .map_or(0, |files| files.values().filter(|file| file.wide.is_none()).count())
}

/// The replacements' folder: `LARP_SHADER_REPLACE` when set (and not
/// [`switched_off`]), else the
/// first that exists of [`candidates`].
/// Whether the folder in use holds the micromap bake's variant of the program (`apps/larp/build.rs`
/// writes `omm-bake.marker` beside it; `LARP_SHADER_REPLACE` names it).
pub(crate) fn omm_bake_available() -> bool {
    folder().is_ok_and(|dir| dir.join("omm-bake.marker").is_file())
}

/// The replacements' folder of this run, if one is there (`crate::rayhits` reads its list).
pub(crate) fn folder_path() -> Option<PathBuf> {
    folder().ok()
}

fn folder() -> Result<PathBuf, String> {
    if let Some(dir) = std::env::var_os("LARP_SHADER_REPLACE").as_deref().and_then(named_folder) {
        return Ok(dir);
    }
    let exe = std::env::current_exe()
        .map_err(|e| format!("no replacement shaders: the executable's folder is not known ({e})"))?;
    let at = exe.parent().unwrap_or(Path::new("."));
    let looked = candidates(at);
    let taken = first_folder(&looked).ok_or_else(|| {
        let looked: Vec<String> = looked.iter().map(|d| d.display().to_string()).collect();
        format!(
            "no replacement shaders: none of these folders exists: {} (LARP_SHADER_REPLACE=<folder> names another)",
            looked.join(", ")
        )
    })?;
    // #2918: a set that lost, or that the search path never reached, was invisible.
    tracing::info!(folder = %taken.display(), "shader replacements: the folder taken");
    let cwd = std::env::current_dir().ok();
    let others = other_sets(&taken, &looked, cwd.as_deref());
    if !others.is_empty() {
        let others: Vec<String> = others.iter().map(|d| d.display().to_string()).collect();
        tracing::info!(
            folders = %others.join(", "),
            "shader replacements: these other sets exist and are not the one taken"
        );
    }
    Ok(taken)
}

/// Where the replacements' folder is looked for, in order, from the
/// executable's folder `at`: beside the executable (a distribution's
/// layout), then the build tree's `target\shader-replace`, which `build.rs`
/// writes: one level up from `target\<profile>\` (a plain `cargo build`,
/// as the README builds) and two levels up from `target\<target>\<profile>\`
/// (a build with `--target`). `build.rs` writes only `target\shader-replace`,
/// so the folder one level up is tried only when it is `target`: under
/// `--target` it is `target\<target>`, and a stale `shader-replace` left
/// there must not win over the real one.
fn candidates(at: &Path) -> Vec<PathBuf> {
    let up = at.parent().filter(|d| d.file_name().is_some_and(|n| n.eq_ignore_ascii_case("target")));
    [Some(at), up, at.parent().and_then(Path::parent)]
        .into_iter()
        .flatten()
        .map(|d| d.join("shader-replace"))
        .collect()
}

/// The first of `looked` that is a folder.
fn first_folder(looked: &[PathBuf]) -> Option<PathBuf> {
    looked.iter().find(|d| d.is_dir()).cloned()
}

/// The sets that exist and are not `taken`: the candidates after it, and the
/// checkout's own build output when the working directory `cwd` is a
/// repository root -- a set a package's layout never searches, which is the
/// one #2918's report was shadowed by. Named in the log only: the folder
/// taken stays [`first_folder`]'s, so a distribution's install is never
/// overridden by whichever checkout the shell happens to be in.
fn other_sets(taken: &Path, looked: &[PathBuf], cwd: Option<&Path>) -> Vec<PathBuf> {
    let mut others: Vec<PathBuf> =
        looked.iter().filter(|dir| dir.as_path() != taken && dir.is_dir()).cloned().collect();
    let built = cwd
        .and_then(checkout_build_output)
        .filter(|built| built != taken && !others.contains(built));
    if let Some(built) = built {
        others.push(built);
    }
    others
}

/// A checkout's own `target\shader-replace`, when `cwd` is the repository root
/// (`Cargo.toml` beside it). `build.rs` writes that folder.
fn checkout_build_output(cwd: &Path) -> Option<PathBuf> {
    let built = cwd.join("target").join("shader-replace");
    (cwd.join("Cargo.toml").is_file() && built.is_dir()).then_some(built)
}

fn read(dir: &Path, expected: &str) -> Result<HashMap<(String, &'static str), File>, String> {
    let mut files = HashMap::new();
    let mut refused = 0u64;
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("the replacement shaders' folder {} cannot be read: {e}", dir.display()))?;
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    let missing = missing_built_replacements(expected, &paths);
    if !missing.is_empty() {
        tracing::warn!(
            folder = %dir.display(),
            missing = %missing.join(", "),
            "shader replacements: files built for this executable are missing; set LARP_SHADER_REPLACE to the matching compiled folder"
        );
    }
    paths.sort();
    // The names as this pass saw them, for the warning below (no second listing).
    let names = file_names(&paths);
    let (declarations, paths): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| p.extension().is_some_and(|e| e == "views"));
    let (interfaces, paths): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| p.extension().is_some_and(|e| e == "interface"));
    for path in paths {
        match load(&path) {
            Ok((key, file)) => {
                if vodka_kept(&key.0) {
                    files.insert(key, file);
                } else {
                    tracing::debug!(hash = %key.0, "vodka replacement off (its switch is unset); the translation is used");
                }
            }
            Err(why) => {
                refused += 1;
                tracing::warn!(file = %path.display(), "shader replacement refused: {why}; the translation is used");
            }
        }
    }
    for path in declarations {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".views").ok_or_else(|| {
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.views".to_owned()
        });
        let declared = declared.and_then(|(hash, stage, _)| {
            let key = (hash, stage);
            if !files.contains_key(&key) {
                return Err(format!(
                    "a declaration of structure views with no usable {}.{}.dxil beside it",
                    key.0, key.1
                ));
            }
            let views = views(&path);
            match views {
                Ok((views, heap)) => {
                    let file = files.get_mut(&key).expect("checked above");
                    file.views = views;
                    file.heap = heap;
                    Ok(())
                }
                Err(why) => {
                    // The container was written to trace these views: without them it is not used.
                    let name = files.remove(&key).map(|f| f.path.display().to_string()).unwrap_or_default();
                    Err(format!("{why}; the replacement {name} beside it is not used"))
                }
            }
        });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(file = %path.display(), "shader replacement refused: {why}; the translation is used");
        }
    }
    for path in interfaces {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".interface")
            .ok_or_else(|| "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.interface".to_owned())
            .and_then(|(hash, stage, _)| {
                let key = (hash, stage);
                if !files.contains_key(&key) {
                    return Err(format!("an interface with no usable {}.{}.dxil beside it", key.0, key.1));
                }
                let interface = read_interface(&path)?;
                files.get_mut(&key).expect("checked above").interface = Some(interface);
                Ok(())
            });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(file = %path.display(), "shader replacement interface refused: {why}");
        }
    }
    attach_variants(dir, &mut files, &mut refused);
    p9_said(&files);
    rq_said(&files);
    noise_said(&files);
    REFUSED.fetch_add(refused, Relaxed);
    tracing::info!(
        folder = %dir.display(),
        usable = files.len(),
        with_structure_views = files.values().filter(|f| !f.views.is_empty()).count(),
        with_interface = files.values().filter(|f| f.interface.is_some()).count(),
        refused,
        "shader replacements: folder read"
    );
    if let Some(why) = nothing_usable(files.len(), &names) {
        tracing::warn!(folder = %dir.display(), "shader replacements: {why}");
    }
    Ok(files)
}

/// NATIVE-PROGRAMS: `LARP_REWRITE_DIR=<folder>` (launch, default unset: nothing here runs). The
/// folder holds the title's programs written again by hand for the host, `<hash>.<stage>.dxil` as
/// in the replacements' folder and under the same contract (`shaders/replace/README.md`): a file
/// binds what the program's translation through the lists binds. A program with a file there runs
/// it in place of its translation, and in place of the replacements' folder's file if it has one.
/// Not read with `LARP_SHADER_REPLACE=0`. A set of `LARP_FORM_ALT` may name it (it is read where
/// a program's code is made, not where it is bound), which flips a program between its translation
/// and its rewrite in one launch.
pub(crate) const REWRITE_SWITCH: &str = "LARP_REWRITE_DIR";

/// The rewrites' folder, if one is named.
fn rewrite_folder() -> Option<PathBuf> {
    #[cfg(test)]
    if let Some(value) = larp_core::switch::override_raw(REWRITE_SWITCH) {
        return rewrite_folder_of(value.as_deref().map(std::ffi::OsStr::new));
    }
    rewrite_folder_of(std::env::var_os(REWRITE_SWITCH).as_deref())
}

/// The folder a [`REWRITE_SWITCH`] value names: none for nothing or an off value ([`off_value`]).
fn rewrite_folder_of(value: Option<&std::ffi::OsStr>) -> Option<PathBuf> {
    let value = value?;
    if value.to_str().is_some_and(off_value) {
        return None;
    }
    named_folder(value)
}

/// The rewrites' folder `dir`: every `<hash>.<stage>.dxil` of it that [`load`] takes, with its
/// build for the wide heap from `heap-2097152/` beside it. A file that is refused is said and
/// counted and leaves its program as it was, as does a folder that cannot be read. `.views` and
/// `.interface` files are not read: a rewrite takes the translation's interface as it is.
fn read_rewrites(dir: &Path) -> HashMap<(String, &'static str), File> {
    let mut files = HashMap::new();
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => {
            REFUSED.fetch_add(1, Relaxed);
            tracing::warn!(folder = %dir.display(), "shader rewrites ({REWRITE_SWITCH}): the folder cannot be read ({e}); no program runs a rewrite");
            return files;
        }
    };
    // (a rounded pixel pipeline's rewrites, `.round-`, are read by [`read_rounded_rewrites`])
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "dxil") && !is_rounded_name(p))
        .collect();
    paths.sort();
    let mut refused = 0u64;
    for path in paths {
        match load(&path) {
            Ok((key, mut file)) => {
                let fname = path.file_name().expect("a file of the folder").to_owned();
                let wide = load_variant(&dir.join("heap-2097152").join(fname), &file, "wide rewrite", &mut refused);
                file.wide = wide.map(Box::new);
                files.insert(key, file);
            }
            Err(why) => {
                refused += 1;
                tracing::warn!(file = %path.display(), "shader rewrite refused: {why}; the program runs as without it");
            }
        }
    }
    REFUSED.fetch_add(refused, Relaxed);
    tracing::info!(
        folder = %dir.display(),
        usable = files.len(),
        // (each of these keeps the run on the 1,000,000-slot heap: `missing_wide_variants`)
        without_a_wide_build = files.values().filter(|f| f.wide.is_none()).count(),
        refused,
        "shader rewrites ({REWRITE_SWITCH}): folder read"
    );
    files
}

/// Puts `rewrites` over the folder's `files`, by program: how many stand in a replacement's place,
/// how many in a translation's, and how many do not stand: over a replacement that declares
/// structure views or an interface of its own, which a rewrite does not have.
fn rewrites_over(
    files: &mut HashMap<(String, &'static str), File>,
    rewrites: HashMap<(String, &'static str), File>,
) -> (usize, usize, u64) {
    let (mut stood, mut new, mut kept) = (0, 0, 0);
    for (key, file) in rewrites {
        match files.get(&key) {
            Some(had) if !had.views.is_empty() || had.heap || had.interface.is_some() => {
                kept += 1;
                tracing::warn!(
                    file = %file.path.display(),
                    over = %had.path.display(),
                    "shader rewrite refused: the replacement it would stand over declares structure views or an interface; that one is used"
                );
                continue;
            }
            Some(_) => stood += 1,
            None => new += 1,
        }
        files.insert(key, file);
    }
    (stood, new, kept)
}

/// Whether `path` names a rounded pipeline's rewrite (`.round-` in its name).
fn is_rounded_name(path: &Path) -> bool {
    path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains(".round-"))
}

/// The program and rounding a rounded pixel pipeline's rewrite is named for:
/// `<hash>.pixel.round-<cut>-<half>.dxil`, two hex digits each (as the translation's own saved
/// form of such a pipeline is named, `pipeline.rs` `LARP_SHADER_SAVE`). Not a pixel program, not
/// two hex bytes, or no rounding at all (`round-00-00`, the default's file is `<hash>.pixel.dxil`):
/// none.
fn rounded_key(name: &str) -> Option<(String, ExportRounding)> {
    let stem = name.strip_suffix(".dxil")?;
    let (program, rounding) = stem.rsplit_once(".round-")?;
    let (cut, half) = rounding.split_once('-')?;
    let byte = |x: &str| (x.len() == 2 && x.bytes().all(|c| c.is_ascii_hexdigit())).then(|| u8::from_str_radix(x, 16).ok()).flatten();
    let rounding = ExportRounding { cut: byte(cut)?, half: byte(half)? };
    let (hash, stage, _) = key(&format!("{program}.dxil"), ".dxil")?;
    (stage == "pixel" && !rounding.is_none()).then_some((hash, rounding))
}

/// RECOMP-1: the rounded pixel pipelines' rewrites of the rewrites' folder `dir`
/// (`<hash>.pixel.round-<cut>-<half>.dxil`, [`rounded_key`]), loaded as [`read_rewrites`] loads
/// the others, with their builds for the wide heap beside them in `heap-2097152/`. A file with
/// `.round-` in its name that is not so named, or that [`load`] refuses, is said and counted.
fn read_rounded_rewrites(dir: &Path) -> HashMap<(String, ExportRounding), File> {
    let mut files = HashMap::new();
    let Ok(entries) = std::fs::read_dir(dir) else { return files };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "dxil") && is_rounded_name(p))
        .collect();
    paths.sort();
    let mut refused = 0u64;
    for path in paths {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_owned();
        let Some((hash, rounding)) = rounded_key(&name) else {
            refused += 1;
            tracing::warn!(file = %path.display(), "shader rewrite refused: not named <hash>.pixel.round-<cut>-<half>.dxil (two hex digits each, not both 0); the program runs as without it");
            continue;
        };
        match load_named(&path, &format!("{hash}.pixel.dxil")) {
            Ok((_, mut file)) => {
                let wide = load_variant(&dir.join("heap-2097152").join(&name), &file, "wide rewrite", &mut refused);
                file.wide = wide.map(Box::new);
                files.insert((hash, rounding), file);
            }
            Err(why) => {
                refused += 1;
                tracing::warn!(file = %path.display(), "shader rewrite refused: {why}; the program runs as without it");
            }
        }
    }
    REFUSED.fetch_add(refused, Relaxed);
    if !files.is_empty() || refused > 0 {
        tracing::info!(
            folder = %dir.display(),
            usable = files.len(),
            without_a_wide_build = files.values().filter(|f| f.wide.is_none()).count(),
            refused,
            "shader rewrites ({REWRITE_SWITCH}): rounded pixel forms read"
        );
    }
    files
}

/// Which form a pixel pipeline of a rounding other than the default runs ([`apply_rounded`]).
#[derive(Debug, PartialEq, Eq)]
enum RoundedPick {
    /// As [`apply`]: the folder's file of the program, or none.
    AsBefore,
    /// The rewrite made for this rounding.
    Rounded,
    /// The translation: the program's rewrite was made for another rounding.
    Translation,
}

/// `rounded`: the pipeline rounds its colours; `own`: a rewrite was made for its rounding;
/// `rewrite`: the program's file is a rewrite (made for the default rounding). A replacement of the
/// replacements' folder has no rounding of its own and is used as before.
fn rounded_pick(rounded: bool, own: bool, rewrite: bool) -> RoundedPick {
    match (rounded, own, rewrite) {
        (false, _, _) => RoundedPick::AsBefore,
        (true, true, _) => RoundedPick::Rounded,
        (true, false, true) => RoundedPick::Translation,
        (true, false, false) => RoundedPick::AsBefore,
    }
}

/// RECOMP-1: [`apply`] for a pipeline whose translation rounds its colours (`rounding`;
/// `ExportRounding` names what `LARP_EXPORT_HALF` takes the targets to). A rewrite
/// (`LARP_REWRITE_DIR`) is made for one rounding: `<hash>.pixel.dxil` for the default, and
/// `<hash>.pixel.round-<cut>-<half>.dxil` for that one; a pipeline whose rounding has no rewrite of
/// its own keeps its translation (fail closed). The default rounding, and every program whose file
/// is not a rewrite: as [`apply`].
pub fn apply_rounded(hash: &str, stage: &str, rounding: ExportRounding, host: &mut HostShader) -> Option<&'static Path> {
    let own = ReplacementHash::parse(hash).and_then(|h| ROUNDED.get()?.get(&(h, rounding)));
    let rewrite = entry(hash, stage).is_some_and(|f| REWRITE_DIR.get().is_some_and(|d| f.path.parent() == Some(d.as_path())));
    match rounded_pick(!rounding.is_none(), own.is_some(), rewrite) {
        RoundedPick::AsBefore => apply(hash, stage, host),
        RoundedPick::Rounded => apply_from(hash, stage, own?, host),
        RoundedPick::Translation => {
            tracing::debug!(hash, stage, cut = rounding.cut, half = rounding.half, "shader rewrite left out: made for another rounding of the colours; the translation is used");
            None
        }
    }
}

fn load_variant(path: &Path, base: &File, label: &str, refused: &mut u64) -> Option<File> {
    if !path.is_file() {
        return None;
    }
    match load(path) {
        Ok((_, mut variant)) => {
            variant.views.clone_from(&base.views);
            variant.interface.clone_from(&base.interface);
            variant.heap = base.heap;
            Some(variant)
        }
        Err(why) => {
            *refused += 1;
            tracing::warn!(file = %path.display(), "{label} shader replacement refused: {why}");
            None
        }
    }
}

fn compact(
    files: HashMap<(String, &'static str), File>,
) -> HashMap<(ReplacementHash, &'static str), File> {
    files
        .into_iter()
        .map(|((hash, stage), file)| {
            let hash =
                ReplacementHash::parse(&hash).expect("key() validated the replacement hash");
            ((hash, stage), file)
        })
        .collect()
}

/// A variant inherits the portable file's interface and structure views.
/// Only installed replacements qualify, so removing one also removes its variant.
fn attach_variants(dir: &Path, files: &mut HashMap<(String, &'static str), File>, refused: &mut u64) {
    for file in files.values_mut() {
        let fname = file
            .path
            .file_name()
            .expect("loaded from the folder")
            .to_owned();
        file.wide = load_variant(&dir.join("heap-2097152").join(&fname), file, "wide", refused).map(Box::new);
        if let Some(mut od) = load_variant(&dir.join("nvidia-od").join(&fname), file, "-Od", refused) {
            od.wide = load_variant(
                &dir.join("nvidia-od").join("heap-2097152").join(&fname),
                file,
                "-Od wide",
                refused,
            )
            .map(Box::new);
            file.od = Some(Box::new(od));
        }
        // FRONTGROVE-P9-PORT: only the one program has a P9 build (`apps/larp/build.rs`).
        if fname.as_os_str() == std::ffi::OsStr::new(P9_FILE)
            && let Some(mut p9) = load_variant(&dir.join(P9_FOLDER).join(&fname), file, "P9", refused)
        {
            p9.wide = load_variant(&dir.join(P9_FOLDER).join("heap-2097152").join(&fname), file, "P9 wide", refused)
                .map(Box::new);
            file.p9 = Some(Box::new(p9));
        }
        // UNNEEDED-WORK-1: the #3765 build, read only with LARP_CUT_SHADOW_LOADS on.
        file.loads = loads_variant(dir, file, &fname, "#3765", refused).map(Box::new);
        // RT-CYCLE: the noise-shuffle build, read only with LARP_RT_NOISE_SHUFFLE on.
        file.noise = noise_variant(dir, file, &fname, "default", refused).map(Box::new);
        // PERF-PORT-1: the #5475 builds, read only with LARP_RQ_5475 on (off: nothing more is read).
        if rq_mode() != RqMode::Off {
            file.rq = rq_variant(dir, file, &fname, refused).map(Box::new);
        }
    }
}

/// The #5475 build of `base` (file `fname`) under `dir`'s [`RQ_FOLDER`], with its wide, `-Od`,
/// P9 and (with `LARP_RQ_5475=counts`) counted variants; `None` without one. Like every variant
/// it takes the default file's structure views and interface (the #5475 `.views` files differ
/// from the default ones in their comments only).
fn rq_variant(dir: &Path, base: &File, fname: &std::ffi::OsStr, refused: &mut u64) -> Option<File> {
    let rq = dir.join(RQ_FOLDER);
    let mut file = load_variant(&rq.join(fname), base, "#5475", refused)?;
    let with_wide = |at: &Path, label: &str, refused: &mut u64| {
        load_variant(&at.join(fname), base, label, refused).map(|mut f| {
            f.wide = load_variant(&at.join("heap-2097152").join(fname), base, label, refused).map(Box::new);
            f
        })
    };
    file.wide = load_variant(&rq.join("heap-2097152").join(fname), base, "#5475 wide", refused).map(Box::new);
    file.od = with_wide(&rq.join("nvidia-od"), "#5475 -Od", refused).map(Box::new);
    if rq_mode() == RqMode::Counts {
        file.counted = with_wide(&rq.join("rt-counts"), "#5475 counters", refused).map(Box::new);
    }
    if fname == std::ffi::OsStr::new(P9_FILE) {
        file.p9 = with_wide(&rq.join(P9_FOLDER), "#5475 P9", refused).map(Box::new);
    }
    file.loads = loads_variant(&rq, base, fname, "#5475 #3765", refused).map(Box::new);
    file.noise = noise_variant(&rq, base, fname, "#5475", refused).map(Box::new);
    Some(file)
}

/// The file names of `paths` (those that are not valid Unicode left out).
fn file_names(paths: &[PathBuf]) -> Vec<String> {
    paths.iter().filter_map(|p| p.file_name()?.to_str().map(str::to_owned)).collect()
}

fn missing_built_replacements<'a>(expected: &'a str, paths: &[PathBuf]) -> Vec<&'a str> {
    if expected.is_empty() {
        return Vec::new();
    }
    let present: std::collections::HashSet<_> = paths.iter().filter_map(|p| p.file_name()?.to_str()).collect();
    expected.lines().filter(|name| !present.contains(name)).collect()
}

#[cfg(test)]
#[test]
fn an_older_package_reports_only_the_missing_built_shaders() {
    let first = "0000000000000001.pixel.dxil";
    let second = "1aa247ed3653b616.compute.dxil";
    let built = format!("{first}\n{second}");
    let mut paths = vec![
        PathBuf::from("bin/1aa247ed3653b616.compute.views"),
        PathBuf::from("bin/1aa247ed3653b616.pixel.dxil"),
    ];
    assert!(missing_built_replacements("", &paths).is_empty());
    assert_eq!(missing_built_replacements(&built, &paths), [first, second]);
    paths.push(PathBuf::from("bin").join(first));
    assert_eq!(missing_built_replacements(&built, &paths), [second]);
    paths.push(PathBuf::from("bin").join(second));
    assert!(missing_built_replacements(&built, &paths).is_empty());
}

#[cfg(test)]
#[test]
fn missing_built_replacements_reports_missing_sidecars() {
    let dxil = "1aa247ed3653b616.compute.dxil";
    let views = "1aa247ed3653b616.compute.views";
    let iface = "e4a9f58e3acfcf7b.compute.interface";
    let iface_dxil = "e4a9f58e3acfcf7b.compute.dxil";
    let built = format!("{dxil}\n{views}\n{iface_dxil}\n{iface}");

    let only_dxil = vec![PathBuf::from("bin").join(dxil), PathBuf::from("bin").join(iface_dxil)];
    assert_eq!(missing_built_replacements(&built, &only_dxil), [views, iface]);

    let complete = vec![
        PathBuf::from("bin").join(dxil),
        PathBuf::from("bin").join(views),
        PathBuf::from("bin").join(iface_dxil),
        PathBuf::from("bin").join(iface),
    ];
    assert!(missing_built_replacements(&built, &complete).is_empty());
}

/// Whether `name` is an HLSL source, by its extension in any case.
fn is_hlsl(name: &str) -> bool {
    Path::new(name).extension().is_some_and(|e| e.eq_ignore_ascii_case("hlsl"))
}

/// Why a folder that gave no usable replacement deserves a warning: every
/// program then runs as translated, and the ray tracing programs among them
/// (the distant shadow traces, the shadow rays, the VBuffer trace) walk the
/// console's own structures, which nothing builds under host ray tracing, so
/// their effects silently miss (`rt::walks_unbuilt`). The usual cause is
/// naming the HLSL sources (`shaders\replace`) in place of the compiled
/// folder the build writes (`target\shader-replace`). `None` when something
/// is usable.
fn nothing_usable(usable: usize, names: &[String]) -> Option<String> {
    if usable > 0 {
        return None;
    }
    let sources = names.iter().filter(|n| is_hlsl(n)).count();
    Some(if sources > 0 {
        format!(
            "no usable replacement: the folder holds {sources} HLSL sources (.hlsl), not compiled .dxil files; \
             name the compiled folder the build writes (target\\shader-replace, or bin\\shader-replace in the \
             package). Without them ray traced shadows and reflections are missing"
        )
    } else {
        "no usable replacement in the folder: every program runs as translated, and ray traced shadows and \
         reflections are missing (LARP_SHADER_REPLACE=0 is the way to run without them on purpose)"
            .to_owned()
    })
}

#[cfg(test)]
#[test]
fn a_folder_of_sources_or_of_nothing_is_warned_about_and_a_usable_one_is_not() {
    let names = |list: &[&str]| list.iter().map(|n| (*n).to_owned()).collect::<Vec<_>>();
    let sources = names(&["002e93a6cc2aa355.compute.hlsl", "002e93a6cc2aa355.compute.views"]);
    assert!(nothing_usable(0, &sources).is_some_and(|w| w.contains("1 HLSL sources") && w.contains("target\\shader-replace")));
    assert!(nothing_usable(0, &names(&[])).is_some_and(|w| w.contains("no usable replacement in the folder")));
    assert_eq!(nothing_usable(85, &sources), None);
    // Any case of the extension.
    assert!(nothing_usable(0, &names(&["002E93A6CC2AA355.COMPUTE.HLSL"])).is_some_and(|w| w.contains("1 HLSL sources")));
}

#[cfg(test)]
#[test]
fn a_folder_of_hlsl_sources_reads_as_nothing_usable_and_its_names_give_the_hint() {
    let dir = std::env::temp_dir().join(format!("larp-shader-replace-sources-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for name in ["002e93a6cc2aa355.compute.hlsl", "02737aba304c298a.compute.HLSL", "002e93a6cc2aa355.compute.views"] {
        std::fs::write(dir.join(name), b"// source, not a container").unwrap();
    }
    let files = read(&dir, "").expect("a readable folder");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).collect();
    paths.sort();
    let warning = nothing_usable(files.len(), &file_names(&paths));
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(files.is_empty());
    assert!(warning.is_some_and(|w| w.contains("2 HLSL sources") && w.contains("target\\shader-replace")));
}

/// The (hash, stage name, stage) a file of the folder is for, by its name:
/// `<16 lower-case hex digits>.<stage><suffix>`.
fn key(name: &str, suffix: &str) -> Option<(String, &'static str, ShaderKind)> {
    name.strip_suffix(suffix)
        .and_then(|stem| stem.split_once('.'))
        .filter(|(hash, _)| ReplacementHash::parse(hash).is_some())
        .and_then(|(hash, stage)| STAGES.iter().find(|s| s.0 == stage).map(|s| (hash.to_owned(), s.0, s.1)))
}

/// The structure views a `.views` file declares: one per line, `<k> <root
/// parameter> <dword>` (decimal; `#` begins a comment), `k` below
/// `RTAS_VIEWS` and each at most once, the dword a multiple of 8 (a view
/// descriptor is 32 bytes), optionally followed by the word `positions`
/// ([`View`]); and a line `heap` for a replacement that also picks
/// structures from the view heap. Whether it has that line.
fn views(path: &Path) -> Result<(Vec<View>, bool), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    let mut views: Vec<View> = Vec::new();
    let mut heap = false;
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        if line == "heap" {
            heap = true;
            continue;
        }
        let bad =
            |what: &str| format!("line {}: {what} (a line is `<k> <root parameter> <dword>` [positions])", n + 1);
        let mut words: Vec<&str> = line.split_whitespace().collect();
        let positions = words.len() == 4 && words[3] == "positions";
        if positions {
            words.pop();
        }
        let words: Vec<u32> = words
            .into_iter()
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| bad("not three decimal numbers"))?;
        let &[k, slot, dword] = words.as_slice() else {
            return Err(bad("not three numbers"));
        };
        if k >= u32::from(RTAS_VIEWS) {
            return Err(bad(&format!("structure view {k}: there are {RTAS_VIEWS} (t{SLOT_RTAS}..)")));
        }
        let slot = u8::try_from(slot).map_err(|_| bad(&format!("root parameter {slot}")))?;
        if dword % 8 != 0 {
            return Err(bad(&format!("dword {dword} is not the start of a descriptor (a multiple of 8)")));
        }
        if views.iter().any(|v| u32::from(v.k) == k) {
            return Err(bad(&format!("structure view {k} declared twice")));
        }
        views.push(View { k: k as u8, slot, dword, positions });
    }
    if views.is_empty() {
        return Err("it declares no structure view".to_owned());
    }
    Ok((views, heap))
}

/// What an `.interface` file declares ([`Interface`]).
fn read_interface(path: &Path) -> Result<Interface, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    let mut f = Interface::default();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        let bad = |what: &str| format!("line {}: {what}", n + 1);
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["user", index, "group-base"] => {
                let index = index.parse().map_err(|_| bad("not a decimal user-data dword"))?;
                if f.group_base.replace(index).is_some() {
                    return Err(bad("the group base declared twice"));
                }
            }
            ["strides"] => f.strides = true,
            ["sampler", at, w @ ..] if (4..=5).contains(&w.len()) => {
                let at: usize = at.parse().map_err(|_| bad("not a decimal sampler number"))?;
                if at != f.samplers.len() {
                    return Err(bad(&format!("sampler {at} where s{} comes next", f.samplers.len())));
                }
                let compare = match w.get(4) {
                    None => false,
                    Some(&"compare") => true,
                    Some(_) => return Err(bad("the word after the sampler's four is not `compare`")),
                };
                let mut words = [0u32; 4];
                for (k, word) in w[..4].iter().enumerate() {
                    words[k] = u32::from_str_radix(word.trim_start_matches("0x"), 16)
                        .map_err(|_| bad("a sampler word that is not hex"))?;
                }
                f.samplers.push((words, compare));
            }
            _ => {
                return Err(bad(
                    "not `user <index> group-base`, `strides` or `sampler <n> <four hex words> [compare]`",
                ));
            }
        }
    }
    Ok(f)
}

/// A file of the folder: its key (hash, stage) and contents, or why it is
/// refused.
fn load(path: &Path) -> Result<((String, &'static str), File), String> {
    load_named(path, path.file_name().and_then(|n| n.to_str()).unwrap_or_default())
}

/// [`load`] of a file keyed as `name` says (a rounded pipeline's rewrite: its program's name).
fn load_named(path: &Path, name: &str) -> Result<((String, &'static str), File), String> {
    let Some((hash, stage, kind)) = key(name, ".dxil") else {
        return Err(
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.dxil (or .views, a declaration)".to_owned()
        );
    };
    let mut bytes = std::fs::read(path).map_err(|e| format!("unreadable: {e}"))?;
    let c = Container::parse(&bytes).map_err(|e| format!("its container does not parse ({e})"))?;
    if c.size != bytes.len() {
        return Err(format!("{} bytes, its container {}", bytes.len(), c.size));
    }
    let part = c.part(FourCC::DXIL).ok_or("a container without a DXIL part")?;
    let program = DxilProgram::parse(part.data).map_err(|e| format!("its DXIL part does not parse: {e}"))?;
    if program.kind != kind {
        return Err(format!("a {:?} program, named {stage}", program.kind));
    }
    if c.part(FourCC::RTS0).is_some() {
        return Err("it has a root signature of its own (RTS0); the host's is made from the translation".to_owned());
    }
    let bindings = bindings(&c)?;
    let native_16bit = uses_native_16bit(&c);
    let digest = larp_shader::emit::container_digest(&bytes);
    let digest_set = bytes[4..20] != digest;
    if digest_set {
        bytes[4..20].copy_from_slice(&digest);
    }
    let file = File {
        path: path.to_owned(),
        bytes,
        digest_set,
        bindings,
        native_16bit,
        views: Vec::new(),
        heap: false,
        interface: None,
        wide: None,
        od: None,
        p9: None,
        counted: None,
        rq: None,
        loads: None,
        noise: None,
    };
    Ok(((hash, stage), file))
}

/// `SFI0`'s feature bit for native 16-bit (low precision) types, which dxc
/// sets for a program compiled with `-enable-16bit-types` that uses them
/// (`float16_t`, `uint16_t`). (PERF-PORT-1: upstream 321ac4f3, aptenstudio.)
const SFI0_NATIVE_LOW_PRECISION: u64 = 1 << 18;

/// Whether the container's program uses native 16-bit types (its `SFI0`
/// feature bits), which only a device with native 16-bit shader operations
/// runs. No default replacement has it: `apps/larp/build.rs` gives
/// `-enable-16bit-types` to the `rq/` builds only.
fn uses_native_16bit(c: &Container) -> bool {
    c.part(FourCC::SFI0)
        .and_then(|p| p.data.get(..8))
        .is_some_and(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")) & SFI0_NATIVE_LOW_PRECISION != 0)
}

/// Why a replacement cannot run on the host device, if it cannot: its
/// program uses native 16-bit types (`uses`) and the device reports no
/// native 16-bit shader operations (`device`, `crate::host::native_16bit_ops`).
/// An unknown answer (no host device yet, as offline, or a failed query)
/// refuses nothing: the pipeline's creation is then the test.
fn device_refusal(uses: bool, device: Option<bool>) -> Option<&'static str> {
    (uses && device == Some(false)).then_some(
        "it uses native 16-bit types (float16_t) and the host device has no native 16-bit shader operations",
    )
}

/// The resources a container binds by register (`PSV0`: the runtime
/// info's size and the info, the resource count, the record size, the
/// records, each starting type, space, lower and upper register, from
/// version 1 (24-byte records) then the resource kind and flags).
fn bindings(c: &Container) -> Result<Vec<Binding>, String> {
    let psv = c.part(FourCC::PSV0).ok_or("no PSV0 part: its bindings cannot be checked")?.data;
    let word = |at: usize| {
        psv.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
            .ok_or_else(|| "a PSV0 part cut short".to_owned())
    };
    let info = word(0)? as usize;
    let count = word(4 + info)? as usize;
    if count == 0 {
        return Ok(Vec::new());
    }
    let stride = word(8 + info)? as usize;
    if stride < 16 {
        return Err(format!("PSV0 resource records of {stride} bytes"));
    }
    (0..count)
        .map(|i| {
            let at = 12 + info + i * stride;
            Ok(Binding {
                kind: word(at)?,
                space: word(at + 4)?,
                lower: word(at + 8)?,
                upper: word(at + 12)?,
                structure: stride >= 24 && word(at + 16)? == KIND_STRUCTURE,
            })
        })
        .collect()
}

/// Whether the host's root signature declares register `register` of
/// binding `b`'s kind for a stage translated as `host`
/// (`pipeline::host::HostPipeline::new`): user data as root constants at
/// `b0 space0`, root views at `b/t/u<root parameter> space1` (SRVs and UAVs
/// are raw views or, the layer's own, root descriptors), immediate samplers
/// at `s<n> space0`. A structure binds only at a host structure's slot
/// (`t<SLOT_RTAS + k>`), and nothing else does.
fn declared(host: &HostShader, b: &Binding, register: u32) -> bool {
    let root = |slots: &[u8]| b.space == ROOT_CBV_SPACE && u8::try_from(register).is_ok_and(|r| slots.contains(&r));
    match b.kind {
        2 => {
            (b.space == USER_DATA_SPACE && register == 0 && host.user_data_dwords() > 0) || root(&host.root_cbvs)
        }
        4 => root(&host.root_srvs) && u8::try_from(register).is_ok_and(is_rtas_slot) == b.structure,
        7 => root(&host.root_uavs),
        1 => b.space == SAMPLER_SPACE && (register as usize) < host.static_samplers.len(),
        _ => false,
    }
}

/// What the host declares for a stage translated as `host`, for the log.
fn interface(host: &HostShader) -> String {
    let slots = |s: &[u8]| s.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    let user = host
        .user_data
        .iter()
        .map(|u| format!("{}:{}/{:?}/{}", u.index, u.slot, u.root, u.dword))
        .collect::<Vec<_>>()
        .join(" ");
    let (structures, raw): (Vec<u8>, Vec<u8>) = host.root_srvs.iter().partition(|&&s| is_rtas_slot(s));
    format!(
        "user data b0 space0 {} dwords [dword:root parameter/type/dword {user}]; root CBVs b space1 [{}]; raw SRVs t \
         space1 [{}]; structures t space1 [{}]; raw UAVs u space1 [{}]; immediate samplers s0..s{} space0",
        host.user_data_dwords(),
        slots(&host.root_cbvs),
        slots(&raw),
        slots(&structures),
        slots(&host.root_uavs),
        host.static_samplers.len() as i64 - 1,
    )
}

/// The declared structure views, for the log: `t<slot>=<root parameter>/<dword>`, and
/// `+positions` for one declared with them.
fn views_text(views: &[View]) -> String {
    if views.is_empty() {
        return "none declared".to_owned();
    }
    let positions = |v: &View| {
        if v.positions {
            format!("+positions(u{},u{})", crate::rt::SLOT_INSTANCES + v.k, crate::rt::SLOT_POOL)
        } else {
            String::new()
        }
    };
    views
        .iter()
        .map(|v| format!("t{}={}/{}{}", SLOT_RTAS + v.k, v.slot, v.dword, positions(v)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether a container binds the positions' pool (`u<SLOT_POOL> space1`).
fn reads_positions(file: &File) -> bool {
    file.bindings.iter().any(|b| {
        b.kind == 7 && b.space == ROOT_CBV_SPACE && (b.lower..=b.upper).contains(&u32::from(crate::rt::SLOT_POOL))
    })
}

/// vkd3d-proton's hash of a shader (`vkd3d_shader_hash`, FNV-1 over the
/// bytes): the name of its dumps (`VKD3D_SHADER_DUMP_PATH`).
fn fnv1(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| h.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(b))
}

/// `host` with the structure views `views` declared as the translation of a
/// substituted walk declares them (`emit::sites`): root SRV `SLOT_RTAS + k`,
/// and a user-data dword of kind `USER_RTAS + k` naming the view's table and
/// dword, at the first dword after the translation's last (so the root
/// constants, `user_data_dwords`, cover it). A view the translation already
/// declares must be declared at the same place; why not otherwise.
fn with_views(host: &HostShader, views: &[View]) -> Result<HostShader, String> {
    let mut with = host.clone();
    for v in views {
        let root = RootType::Other(USER_RTAS + u32::from(v.k));
        if let Some(u) = host.user_data.iter().find(|u| u.root == root) {
            if (u.slot, u.dword) != (v.slot, v.dword) {
                return Err(format!(
                    "it declares structure view {} at root parameter {} dword {}, the translation at root parameter {} \
                     dword {}",
                    v.k, v.slot, v.dword, u.slot, u.dword
                ));
            }
        } else {
            let index = with.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0);
            with.user_data.push(UserData { index, slot: v.slot, root, dword: v.dword });
        }
        let slot = SLOT_RTAS + v.k;
        if !with.root_srvs.contains(&slot) {
            with.root_srvs.push(slot);
        }
        if v.positions {
            for slot in [crate::rt::SLOT_INSTANCES + v.k, crate::rt::SLOT_POOL, SLOT_RT_COUNTS] {
                if !with.root_uavs.contains(&slot) {
                    with.root_uavs.push(slot);
                }
            }
        }
    }
    Ok(with)
}

/// `host` with the ray tracing counts buffer declared for a file that binds it: a counting build
/// (`crate::rayhits`) of a program that reads no positions. Without the switch such a file is refused
/// as before (it binds what the host does not declare).
fn with_ray_counters(mut host: HostShader, file: &File, on: bool) -> HostShader {
    let binds = |b: &Binding| b.kind == 7 && b.space == ROOT_CBV_SPACE && b.lower == u32::from(SLOT_RT_COUNTS) && b.upper == b.lower;
    if on && !host.root_uavs.contains(&SLOT_RT_COUNTS) && file.bindings.iter().any(binds) {
        host.root_uavs.push(SLOT_RT_COUNTS);
    }
    host
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NvidiaShadowPolicy {
    UseO3,
    UseOd,
    SkipByOverride,
    SkipMissingOd,
}

/// DXIL byte-size ceiling below which the refactored structured `-O3`
/// replacement for `191ecaed66eea3b1` (`CS_ShadowRenderTiledCascades`) avoids
/// NVIDIA Blackwell 616-620 `ptxas` OOM (#249/#230/#520/#750). The legacy flat
/// `-O3` DXIL is ~173 KB (~5,182 PHIs) and triggers `ptxas` OOM, whereas the
/// structured `-O3` DXIL is ~41 KB (~269 PHIs) and compiles cleanly in ~244 ms /
/// ~96 MB RAM. Any replacement larger than this ceiling keeps the `-Od` / skip
/// safety fallback. (PERF-PORT-1: upstream 9e7b1c3c, jstBRA, #5603; the structured
/// source is the `rq/` build, so [`apply`] gives its size only for a #5475 build:
/// the default build is judged as before.)
const STRUCTURED_O3_MAX_BYTES: usize = 80_000;

/// Selects how `191ecaed66eea3b1` (`CS_ShadowRenderTiledCascades`) is loaded:
/// - Only NVIDIA Blackwell (`RTX 50xx`) on `616.00..621.00` triggers `ptxas` OOM
///   (#249/#230/#520/#750); it automatically selects the `-Od` sidecar (falling back to
///   `SkipMissingOd` if `nvidia-od/` is absent).
/// - Ada/Ampere/Turing (`#1201`) keep the `-O3` replacement so blocky shadows do not regress.
/// - `LARP_NVIDIA_SHADOW_REPLACE` overrides: `1`/`o3`/`on`, `od`, or `0`/`off`/`skip`.
fn nvidia_shadow_policy(
    hash: &str,
    stage: &str,
    env_override: Option<&str>,
    driver_version: Option<u32>,
    is_blackwell: bool,
    has_od: bool,
    o3_bytes: usize,
) -> NvidiaShadowPolicy {
    if stage != "compute" || hash != "191ecaed66eea3b1" {
        return NvidiaShadowPolicy::UseO3;
    }
    match env_override.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "o3" | "on") => return NvidiaShadowPolicy::UseO3,
        Some("od") => {
            return if has_od {
                NvidiaShadowPolicy::UseOd
            } else {
                NvidiaShadowPolicy::UseO3
            };
        }
        Some("0" | "off" | "skip") => return NvidiaShadowPolicy::SkipByOverride,
        _ => {}
    }
    if is_blackwell && driver_version.is_some_and(|v| (61600..62100).contains(&v)) {
        if o3_bytes <= STRUCTURED_O3_MAX_BYTES {
            return NvidiaShadowPolicy::UseO3;
        }
        return if has_od {
            NvidiaShadowPolicy::UseOd
        } else {
            NvidiaShadowPolicy::SkipMissingOd
        };
    }
    NvidiaShadowPolicy::UseO3
}

/// Reads NVIDIA driver/Blackwell metadata only if the host D3D12 device is
/// already initialized. Offline `larp translate` runs without a host device and
/// must not lazily initialize D3D12 here, because host creation mutates the
/// process-wide `HOST_MAX_WAVE` mid-run (#3238).
fn initialized_nvidia_shadow_info<T>(
    cell: &std::sync::OnceLock<Option<T>>,
    inspect: impl FnOnce(&T) -> (Option<u32>, bool),
) -> (Option<u32>, bool) {
    match crate::host::initialized(cell) {
        Some(host) => inspect(host),
        None => (None, false),
    }
}

thread_local! {
    /// The bytes of the replacement this thread applied last ([`take_applied`]).
    static APPLIED: std::cell::Cell<Option<&'static [u8]>> = const { std::cell::Cell::new(None) };
}

/// The bytes, there for the run, of the replacement this thread applied last, taken (FIRSTDRAW-1:
/// a program's code is then those, not a copy that is let go and made again).
pub(crate) fn take_applied() -> Option<&'static [u8]> {
    APPLIED.take()
}

/// Puts the replacement for program `hash` of `stage`, if the folder has a
/// usable one, in place of `host`'s code, with the structure views it
/// declares added to the interface. The file's path when it did.
pub fn apply(hash: &str, stage: &str, host: &mut HostShader) -> Option<&'static Path> {
    let base = entry(hash, stage)?;
    apply_from(hash, stage, base, host)
}

/// [`apply`] of the file `base` (the folder's file of the program, or a rounded pipeline's rewrite).
fn apply_from(hash: &str, stage: &str, base: &'static File, host: &mut HostShader) -> Option<&'static Path> {
    // PERF-PORT-1: the build the pick starts from (its #5475 build with LARP_RQ_5475), whose own
    // `-Od` sidecar and size the shadow policy below reads.
    let source = rq_source(hash, base);
    let from_rq = !std::ptr::eq(source, base);
    let o3_variant = pick(hash, base);
    let od_variant = source.od.as_deref().and_then(pick_heap_variant);
    // (the default build's size is not read: usize::MAX keeps its policy exactly as before 9e7b1c3c)
    let o3_bytes = if from_rq { o3_variant.map_or(usize::MAX, |f| f.bytes.len()) } else { usize::MAX };
    let env = std::env::var("LARP_NVIDIA_SHADOW_REPLACE").ok();
    let file = if stage == "compute" && hash == "191ecaed66eea3b1" {
        let (ver, blackwell) = crate::formalt::told_nvidia().unwrap_or_else(|| {
            initialized_nvidia_shadow_info(crate::host::host_cell(), |h| (h.nvidia_driver_version(), h.is_nvidia_blackwell()))
        });
        match nvidia_shadow_policy(hash, stage, env.as_deref(), ver, blackwell, od_variant.is_some(), o3_bytes) {
            NvidiaShadowPolicy::SkipByOverride => {
                tracing::warn!(hash, "shader replacement skipped by LARP_NVIDIA_SHADOW_REPLACE override");
                return None;
            }
            NvidiaShadowPolicy::SkipMissingOd => {
                if let Some(version) = ver {
                    tracing::warn!(
                        hash,
                        driver = format_args!("{}.{:02}", version / 100, version % 100),
                        "shader replacement skipped on NVIDIA Blackwell 616-620 driver (nvidia-od sidecar missing; set LARP_NVIDIA_SHADOW_REPLACE=1 to force)"
                    );
                } else {
                    tracing::warn!(hash, "shader replacement skipped (nvidia-od sidecar missing)");
                }
                return None;
            }
            NvidiaShadowPolicy::UseOd => {
                let driver = ver.map_or_else(|| "override".to_owned(), |v| format!("{}.{:02}", v / 100, v % 100));
                tracing::info!(
                    hash,
                    driver = %driver,
                    "shader replacement using -Od variant for 191ecaed66eea3b1 on NVIDIA Blackwell 616-620 driver to avoid compiler OOM (#249) while keeping shadow fixes (#1201/#1215)"
                );
                od_variant?
            }
            NvidiaShadowPolicy::UseO3 => {
                if env
                    .as_deref()
                    .is_some_and(|v| v.trim().eq_ignore_ascii_case("od"))
                    && od_variant.is_none()
                {
                    tracing::warn!(
                        hash,
                        stage,
                        "LARP_NVIDIA_SHADOW_REPLACE=od requested, but nvidia-od variant is missing; falling back to default replacement"
                    );
                } else if blackwell
                    && ver.is_some_and(|v| (61600..62100).contains(&v))
                    && o3_bytes <= STRUCTURED_O3_MAX_BYTES
                {
                    let driver = ver.map_or_else(|| "unknown".to_owned(), |v| format!("{}.{:02}", v / 100, v % 100));
                    tracing::info!(
                        hash,
                        driver = %driver,
                        o3_bytes,
                        max_bytes = STRUCTURED_O3_MAX_BYTES,
                        "shader replacement using compact structured -O3 variant directly on NVIDIA Blackwell 616-620 driver"
                    );
                }
                o3_variant?
            }
        }
    } else {
        o3_variant?
    };
    if let Some(why) = device_refusal(file.native_16bit, crate::host::native_16bit_ops()) {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(
            hash,
            stage,
            file = %file.path.display(),
            "shader replacement refused: {why}; the translation is used"
        );
        return None;
    }
    let with = match with_views(host, &file.views) {
        Ok(with) => with_ray_counters(with, file, crate::rayhits::on()),
        Err(why) => {
            REFUSED.fetch_add(1, Relaxed);
            tracing::warn!(
                hash,
                stage,
                file = %file.path.display(),
                "shader replacement refused: {why}; the translation is used"
            );
            return None;
        }
    };
    let undeclared = file.bindings.iter().find_map(|b| {
        let unbounded = b.upper < b.lower || b.upper - b.lower >= 256;
        (unbounded || (b.lower..=b.upper).any(|r| !declared(&with, b, r))).then_some(b)
    });
    if let Some(b) = undeclared {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(
            hash,
            stage,
            file = %file.path.display(),
            "shader replacement refused: it binds {b}, which the host does not declare for this program (it \
             declares: {}); the translation is used",
            interface(&with)
        );
        return None;
    }
    *host = with;
    host.dxil = file.bytes.clone();
    APPLIED.set(Some(&file.bytes));
    let is = |v: Option<&File>| {
        v.is_some_and(|p| std::ptr::eq(p, file) || p.wide.as_deref().is_some_and(|w| std::ptr::eq(w, file)))
    };
    let p9 = is(source.p9.as_deref());
    if p9 {
        P9_APPLIED.store(true, Relaxed);
    }
    // PERF-PORT-1: a #5475 build of a program whose default build reads positions writes its
    // counters only in its counted build.
    let counted = is(source.counted.as_deref());
    if from_rq && !p9 && !counted && reads_positions(base) {
        RQ_UNCOUNTED.store(true, Relaxed);
    }
    let variant = match (from_rq, p9, counted) {
        (false, false, _) => "default",
        (false, true, _) => "p9",
        (true, true, _) => "rq+p9",
        (true, false, true) => "rq+counts",
        (true, false, false) => "rq",
    };
    // The replacement's own code says how it reads its views: no place is
    // shown an unsigned twin for it (`crate::halves`).
    host.half_views.clear();
    host.half_accesses = 0;
    // And it takes every entry of its tables as a view's slot alone: none
    // is named by its bytes' place for it
    // (`larp_shader::emit::BYTES_IN_HEAP`).
    host.slot_views = host
        .user_data
        .iter()
        .filter(|u| u.root == RootType::Table)
        .map(|u| (u.slot, larp_shader::emit::EVERY_ENTRY))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    // (nor are the translation's meetings its)
    host.lds_meetings = [0; 2];
    REPLACED.fetch_add(1, Relaxed);
    if file.heap {
        let mut heap = HEAP.lock().unwrap_or_else(|e| e.into_inner());
        let hash = ReplacementHash::parse(hash).expect("entry validated the replacement hash");
        if !heap.contains(&hash) {
            heap.push(hash);
        }
        HEAP_NONEMPTY.store(true, std::sync::atomic::Ordering::Release);
    }
    tracing::info!(
        hash,
        stage,
        file = %file.path.display(),
        size = file.bytes.len(),
        blake3 = %&blake3::hash(&file.bytes).to_hex()[..16],
        vkd3d_hash = format_args!("{:016x}", fnv1(&file.bytes)),
        digest = if file.digest_set { "set (the file's did not match)" } else { "kept" },
        structure_views = %views_text(&file.views),
        heap_structures = file.heap,
        positions = if reads_positions(file) { "read" } else { "not read" },
        variant,
        interface = %interface(host),
        "shader replaced"
    );
    Some(&file.path)
}

/// Program `hash` of `stage` does not translate: said if the folder has a
/// replacement for it, which then is not used.
pub fn untranslated(hash: &str, stage: &str) {
    let Some(file) = file(hash, stage) else {
        return;
    };
    if file.interface.is_some() {
        // Its interface from the layout was refused: said there.
        return;
    }
    UNTRANSLATED.fetch_add(1, Relaxed);
    tracing::warn!(
        hash,
        stage,
        file = %file.path.display(),
        "shader replacement not used: the program does not translate, and its binding interface comes from the \
         translation"
    );
}

/// For program `hash` of `stage`, which does not translate, the interface
/// its replacement's `.interface` file asks for, if the folder has both: what
/// [`apply`] then puts the replacement in. Made from the console layout
/// `native`, as the translation binds the same parameters:
/// - user data for each `Constants` and `Table` parameter: dword `d` of the
///   parameter at index `user_data + d` (a parameter's ranges share it);
/// - the table lists `t<SLOT_TABLES>` when a table holds views;
/// - root descriptors (`Descriptor` parameters) as root views `b`, `t` or
///   `u<root parameter> space1` by the kind the used-resource list gives (a
///   root UAV gets no bias dword: the replacement reads it from its start);
/// - what the file adds ([`Interface`]).
///
/// A program with a spilled user-data table is refused (its parameters'
/// dwords are not where the layout says), as is a layout parameter of another
/// kind.
pub fn without_translation(hash: &str, stage: &str, native: &NativeProgram) -> Option<HostShader> {
    let file = file(hash, stage)?;
    let f = file.interface.as_ref()?;
    let refuse = |why: String| {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(hash, stage, file = %file.path.display(), "shader replacement refused: {why}");
        None
    };
    if larp_shader::spill::is_spilled(native) {
        return refuse("the program does not translate and has a spilled user-data table".to_owned());
    }
    let mut host = HostShader {
        stage: native.stage,
        dxil: Vec::new(),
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
    for p in &native.layout {
        match p.root {
            RootType::Constants | RootType::Table => {
                for dword in 0..p.sgprs.max(1) {
                    let index = u32::from(p.user_data) + dword;
                    if !host.user_data.iter().any(|u| u.index == index) {
                        host.user_data.push(UserData { index, slot: p.slot, root: p.root, dword });
                    }
                }
            }
            RootType::Descriptor => {
                let kinds: Vec<ResourceType> =
                    native.used.iter().filter(|u| u.slot == p.slot && u.root == p.root).map(|u| u.kind).collect();
                let list = match kinds.first() {
                    Some(ResourceType::Cbv) => &mut host.root_cbvs,
                    Some(ResourceType::Srv) => &mut host.root_srvs,
                    Some(ResourceType::Uav) => &mut host.root_uavs,
                    _ => return refuse(format!("root descriptor parameter {} is read as {kinds:?}", p.slot)),
                };
                if !list.contains(&p.slot) {
                    list.push(p.slot);
                }
            }
            RootType::ImmediateSampler | RootType::ResourceHeap | RootType::SamplerHeap => {}
            RootType::Other(n) => return refuse(format!("a layout parameter of kind {n}")),
        }
    }
    let views_in_tables =
        native.used.iter().any(|u| u.root == RootType::Table && !matches!(u.kind, ResourceType::Sampler));
    if views_in_tables {
        host.root_srvs.push(SLOT_TABLES);
    }
    if f.strides {
        host.root_srvs.push(SLOT_STRIDES);
    }
    // The bytes each raw buffer view of the heap begins early by, as the
    // translation binds them for a program that reads views from tables or
    // the heap.
    if views_in_tables || f.strides {
        host.root_srvs.push(SLOT_SHIFTS);
    }
    if let Some(index) = f.group_base {
        if host.user_data.iter().any(|u| u.index == index) {
            return refuse(format!("user-data dword {index} is the layout's and the group base's"));
        }
        host.user_data.push(UserData { index, slot: 0, root: RootType::Other(USER_GROUP_BASE), dword: 0 });
    }
    for &(words, compare) in &f.samplers {
        let mut s = StaticSampler::from_words(words);
        if compare {
            s.filter |= 0x80;
        }
        host.samplers.push(words);
        host.static_samplers.push(s);
    }
    host.user_data.sort_by_key(|u| u.index);
    WITHOUT.fetch_add(1, Relaxed);
    tracing::debug!(
        hash,
        stage,
        file = %file.path.display(),
        interface = %interface(&host),
        "shader replacement: the program does not translate, the replacement's interface is made from the console \
         layout and its .interface file"
    );
    Some(host)
}

/// Whether the replacement in use for program `hash` picks structures from
/// the view heap (its `.views` file's `heap` line).
pub fn heap_structures(hash: &str) -> bool {
    // UNNEEDED-WORK-1 (vfrcp-larp #4037): with LARP_PIPELINE_FASTPATHS=1 an empty list answers
    // without its lock or the hash's parse (set once the first program is put in place).
    if crate::pipeline::make::pipeline_fastpaths() && !HEAP_NONEMPTY.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    ReplacementHash::parse(hash).is_some_and(|hash| {
        HEAP.lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&hash)
    })
}

/// Programs replaced, files refused and files for programs that do not
/// translate (and have no interface of their own), since the start.
pub fn counts() -> [u64; 3] {
    [REPLACED.load(Relaxed), REFUSED.load(Relaxed), UNTRANSLATED.load(Relaxed)]
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let [replaced, refused, untranslated] = counts();
    let without_translation = WITHOUT.load(Relaxed);
    tracing::debug!(
        replaced,
        without_translation,
        refused,
        untranslated,
        "shader replacements since the start: programs replaced, of which without a translation (an interface \
         from the layout), files refused (when the folder was read or at the program's first use), files for \
         programs that do not translate"
    );
}

#[cfg(test)]
#[path = "shader_replace_p9_test.rs"]
mod p9_exact;

#[cfg(test)]
#[path = "shader_replace_noise_test.rs"]
mod noise_text;

#[cfg(test)]
mod rounded_rewrite_tests {
    use super::{ExportRounding, RoundedPick, read_rewrites, read_rounded_rewrites, rounded_key, rounded_pick};

    /// RECOMP-1: a rounded pixel pipeline's rewrite is named for its program and rounding; other
    /// names are none (must fail: another stage, no rounding, not two hex digits, no hash).
    #[test]
    fn a_rounded_rewrite_is_named_for_its_program_and_rounding() {
        let r = |cut, half| ExportRounding { cut, half };
        assert_eq!(rounded_key("0123456789abcdef.pixel.round-01-00.dxil"), Some(("0123456789abcdef".into(), r(1, 0))));
        assert_eq!(rounded_key("0123456789abcdef.pixel.round-ff-0a.dxil"), Some(("0123456789abcdef".into(), r(0xff, 0x0a))));
        for bad in [
            "0123456789abcdef.mesh.round-01-00.dxil",
            "0123456789abcdef.pixel.round-00-00.dxil",
            "0123456789abcdef.pixel.round-1-00.dxil",
            "0123456789abcdef.pixel.round-zz-00.dxil",
            "0123456789abcdef.pixel.round-01-00.hlsl",
            "0123456789abcdef.pixel.dxil",
            "0123456789abcde.pixel.round-01-00.dxil",
        ] {
            assert_eq!(rounded_key(bad), None, "{bad}");
        }
    }

    /// The form a pixel pipeline runs: the default rounding as before; a rounded one its own
    /// rewrite, else the translation where the program's file is a rewrite (made for the default
    /// rounding: must fail to run it), else as before (a replacement has no rounding of its own).
    #[test]
    fn a_rounded_pipeline_runs_only_a_rewrite_made_for_its_rounding() {
        assert_eq!(rounded_pick(false, false, true), RoundedPick::AsBefore);
        assert_eq!(rounded_pick(false, true, true), RoundedPick::AsBefore);
        assert_eq!(rounded_pick(true, true, true), RoundedPick::Rounded);
        assert_eq!(rounded_pick(true, true, false), RoundedPick::Rounded);
        assert_eq!(rounded_pick(true, false, true), RoundedPick::Translation);
        assert_eq!(rounded_pick(true, false, false), RoundedPick::AsBefore);
    }

    /// The folder: rounded files are read apart and never as the program's default rewrite; a
    /// planted wrong one is refused and counted.
    #[test]
    fn rounded_files_are_read_apart_and_a_wrong_one_is_refused() {
        let dir = std::env::temp_dir().join(format!("larp-rewrite-rounded-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["db875f50a166bd91.pixel.round-01-00.dxil", "db875f50a166bd91.mesh.round-01-00.dxil"] {
            std::fs::write(dir.join(name), b"DXBC this is not a container").unwrap();
        }
        let before = super::REFUSED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(read_rewrites(&dir).is_empty(), "a rounded file is not a default rewrite");
        assert!(read_rounded_rewrites(&dir).is_empty(), "a planted wrong file must not become a program's code");
        assert!(super::REFUSED.load(std::sync::atomic::Ordering::Relaxed) >= before + 2, "both are counted");
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(read_rounded_rewrites(&dir).is_empty(), "no folder: nothing");
    }
}

#[cfg(test)]
mod rewrite_tests {
    use super::p9_pick_tests::file;
    use super::{REWRITE_SWITCH, View, read_rewrites, rewrite_folder, rewrite_folder_of, rewrites_over};
    use std::collections::HashMap;
    use std::ffi::OsStr;
    use std::path::PathBuf;

    /// Off: unset, nothing or an off value names no folder, and the identity is the one without
    /// the switch. On: the folder named, and another identity, which follows what the folder holds.
    #[test]
    fn unset_no_folder_is_named_and_the_identity_is_as_before() {
        larp_core::switch::set_override(REWRITE_SWITCH, None);
        let off = super::identity();
        assert_eq!(rewrite_folder(), None);
        for none in ["", "  ", "0", "off", " None "] {
            larp_core::switch::set_override(REWRITE_SWITCH, Some(none));
            assert_eq!(rewrite_folder(), None, "{none:?}");
            assert_eq!(super::identity(), off, "{none:?} keys as unset");
        }
        assert_eq!(rewrite_folder_of(None), None);
        assert_eq!(rewrite_folder_of(Some(OsStr::new(" \"C:\\natives\" "))), Some(PathBuf::from("C:\\natives")));

        let dir = std::env::temp_dir().join(format!("larp-rewrite-identity-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        larp_core::switch::set_override(REWRITE_SWITCH, Some(dir.to_str().unwrap()));
        assert_eq!(rewrite_folder(), Some(dir.clone()));
        let empty = super::identity();
        assert_ne!(empty, off, "a folder named is another pipeline set");
        std::fs::write(dir.join("db875f50a166bd91.mesh.dxil"), b"one").unwrap();
        let one = super::identity();
        assert_ne!(one, empty, "and so is another file in it");
        std::fs::write(dir.join("db875f50a166bd91.mesh.dxil"), b"two").unwrap();
        assert_ne!(super::identity(), one, "or other bytes of it");
        larp_core::switch::set_override(REWRITE_SWITCH, None);
        assert_eq!(super::identity(), off);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A rewrite stands over the folder's file of its program and where there was none; the other
    /// programs keep theirs. Over a replacement with structure views it does not stand.
    #[test]
    fn a_rewrite_stands_over_its_program_s_file_and_no_other() {
        let key = |hash: &str, stage: &'static str| (hash.to_owned(), stage);
        let mut traced = file("folder traced");
        traced.views = vec![View { k: 0, slot: 1, dword: 8, positions: false }];
        let mut files = HashMap::from([
            (key("aaaaaaaaaaaaaaaa", "mesh"), file("folder a")),
            (key("bbbbbbbbbbbbbbbb", "compute"), file("folder b")),
            (key("dddddddddddddddd", "compute"), traced),
        ]);
        let rewrites = HashMap::from([
            (key("aaaaaaaaaaaaaaaa", "mesh"), file("rewrite a")),
            (key("cccccccccccccccc", "pixel"), file("rewrite c")),
            (key("dddddddddddddddd", "compute"), file("rewrite d")),
        ]);
        assert_eq!(rewrites_over(&mut files, rewrites), (1, 1, 1));
        let name = |hash: &str, stage: &'static str| files[&key(hash, stage)].path.display().to_string();
        assert_eq!(name("aaaaaaaaaaaaaaaa", "mesh"), "rewrite a");
        assert_eq!(name("bbbbbbbbbbbbbbbb", "compute"), "folder b");
        assert_eq!(name("cccccccccccccccc", "pixel"), "rewrite c");
        assert_eq!(name("dddddddddddddddd", "compute"), "folder traced");
        assert_eq!(files.len(), 4);
        // Must fail for a merge that ignores the stage: the same hash of another stage is another program.
        assert!(!files.contains_key(&key("aaaaaaaaaaaaaaaa", "pixel")));
        // Nothing to put over: nothing changes (the switch unset reads no folder at all).
        assert_eq!(rewrites_over(&mut files, HashMap::new()), (0, 0, 0));
        assert_eq!(files.len(), 4);
    }

    /// The planted wrong rewrite: a file that is no usable container is refused, so its program
    /// keeps what it had; a file with another name is not looked at; a folder that is not there
    /// gives nothing.
    #[test]
    fn a_planted_wrong_rewrite_is_refused_and_the_program_runs_as_before() {
        let dir = std::env::temp_dir().join(format!("larp-rewrite-plant-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("heap-2097152")).unwrap();
        for name in ["db875f50a166bd91.mesh.dxil", "heap-2097152/db875f50a166bd91.mesh.dxil", "db875f50a166bd91.geometry.dxil"] {
            std::fs::write(dir.join(name), b"DXBC this is not a container").unwrap();
        }
        std::fs::write(dir.join("db875f50a166bd91.mesh.hlsl"), b"// a source").unwrap();
        let before = super::REFUSED.load(std::sync::atomic::Ordering::Relaxed);
        let read = read_rewrites(&dir);
        assert!(read.is_empty(), "a planted wrong file must not become a program's code");
        assert!(super::REFUSED.load(std::sync::atomic::Ordering::Relaxed) >= before + 2, "both .dxil files of the folder are counted");
        let mut files = HashMap::from([(("db875f50a166bd91".to_owned(), "mesh"), file("folder"))]);
        assert_eq!(rewrites_over(&mut files, read), (0, 0, 0));
        assert_eq!(files[&("db875f50a166bd91".to_owned(), "mesh")].path.display().to_string(), "folder");
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(read_rewrites(&dir).is_empty(), "no folder: no rewrite, and the run goes on");
    }
}

#[cfg(test)]
mod p9_pick_tests {
    use super::{
        DITHER_SWITCH, File, LOADS_SWITCH, NOISE_SWITCH, P9_HASH, P9_SWITCH, P9Pick, RQ_SWITCH, RqMode, RqPick, noise_folder_of, noise_folders, shadow_folder_of, SHADOW_SWITCH,
        noise_subs, p9_pick, pick, rq_mode_of, rq_pick,
    };

    pub(super) fn file(name: &str) -> File {
        File {
            path: name.into(),
            bytes: name.as_bytes().to_vec(),
            digest_set: false,
            bindings: Vec::new(),
            native_16bit: false,
            views: Vec::new(),
            heap: false,
            interface: None,
            wide: None,
            od: None,
            p9: None,
            counted: None,
            rq: None,
            loads: None,
            noise: None,
        }
    }

    /// A default build with a #5475 build beside it, which has a counted and a P9 build.
    fn with_rq() -> File {
        let mut rq = file("rq");
        rq.counted = Some(Box::new(file("rq-counts")));
        rq.p9 = Some(Box::new(file("rq-p9")));
        let mut base = file("default");
        base.p9 = Some(Box::new(file("p9")));
        base.rq = Some(Box::new(rq));
        base
    }

    #[test]
    fn shadow_loads_switch_picks_the_loads_build_and_off_keeps_every_default_pick() {
        let other = "0e64f14fae060d04";
        let mut base = with_rq();
        base.loads = Some(Box::new(file("loads")));
        base.rq.as_mut().unwrap().loads = Some(Box::new(file("rq-loads")));
        let name = |f: Option<&File>| f.map(|f| f.path.display().to_string());
        larp_core::switch::set_override(P9_SWITCH, None);
        larp_core::switch::set_override(RQ_SWITCH, Some("0"));
        for off in [Some("off"), Some("0")] {
            larp_core::switch::set_override(LOADS_SWITCH, off);
            assert_eq!(name(pick(other, &base)), Some("default".to_owned()), "{off:?}");
        }
        larp_core::switch::set_override(LOADS_SWITCH, Some("1"));
        assert_eq!(name(pick(other, &base)), Some("loads".to_owned()));
        larp_core::switch::set_override(RQ_SWITCH, Some("1"));
        assert_eq!(name(pick(other, &base)), Some("rq-loads".to_owned()));
        // the counted builds stay the counted builds
        larp_core::switch::set_override(RQ_SWITCH, Some("counts"));
        assert_eq!(name(pick(other, &base)), Some("rq-counts".to_owned()));
        // a program without a #3765 build keeps its build
        larp_core::switch::set_override(RQ_SWITCH, Some("1"));
        base.rq.as_mut().unwrap().loads = None;
        assert_eq!(name(pick(other, &base)), Some("rq".to_owned()));
        // Must fail: off never gives a #3765 build (a picker that ignored the switch would).
        base.rq.as_mut().unwrap().loads = Some(Box::new(file("rq-loads")));
        larp_core::switch::set_override(LOADS_SWITCH, Some("0"));
        assert_ne!(name(pick(other, &base)), Some("rq-loads".to_owned()));
        larp_core::switch::set_override(LOADS_SWITCH, Some("0"));
        larp_core::switch::set_override(RQ_SWITCH, Some("0"));
    }

    #[test]
    fn noise_switch_picks_the_noise_build_of_the_build_picked_and_off_keeps_every_pick() {
        // (the shadow history build, on by default since 21 Dec, off: these are the noise builds' picks)
        larp_core::switch::set_override(SHADOW_SWITCH, Some("0"));
        let other = "0e64f14fae060d04";
        // Each build (default, #3765, #5475, #5475 #3765) with its noise-shuffle build beside it.
        let noised = |name: &str| {
            let mut f = file(name);
            f.noise = Some(Box::new(file(&format!("{name}-noise"))));
            f
        };
        let mut base = with_rq();
        base.noise = Some(Box::new(file("default-noise")));
        base.loads = Some(Box::new(noised("loads")));
        let rq = base.rq.as_mut().unwrap();
        rq.noise = Some(Box::new(file("rq-noise")));
        rq.loads = Some(Box::new(noised("rq-loads")));
        let name = |f: Option<&File>| f.map(|f| f.path.display().to_string());
        larp_core::switch::set_override(P9_SWITCH, None);
        larp_core::switch::set_override(DITHER_SWITCH, None);
        let builds = [(Some("0"), Some("0"), "default"), (Some("0"), Some("1"), "loads"), (Some("1"), Some("0"), "rq"), (Some("1"), Some("1"), "rq-loads")];
        for noise in [None, Some("0"), Some("1")] {
            larp_core::switch::set_override(NOISE_SWITCH, noise);
            let suffix = if noise == Some("1") { "-noise" } else { "" };
            for (rq, loads, want) in builds {
                larp_core::switch::set_override(RQ_SWITCH, rq);
                larp_core::switch::set_override(LOADS_SWITCH, loads);
                assert_eq!(name(pick(other, &base)), Some(format!("{want}{suffix}")), "noise {noise:?} rq {rq:?} loads {loads:?}");
            }
        }
        // the counted builds stay the counted builds
        larp_core::switch::set_override(RQ_SWITCH, Some("counts"));
        larp_core::switch::set_override(LOADS_SWITCH, Some("0"));
        assert_eq!(name(pick(other, &base)), Some("rq-counts".to_owned()));
        // a build without a noise-shuffle build keeps itself
        larp_core::switch::set_override(RQ_SWITCH, Some("1"));
        larp_core::switch::set_override(LOADS_SWITCH, Some("1"));
        base.rq.as_mut().unwrap().loads.as_mut().unwrap().noise = None;
        assert_eq!(name(pick(other, &base)), Some("rq-loads".to_owned()));
        // Must fail: off never gives a noise-shuffle build (a picker that ignored the switch would).
        base.rq.as_mut().unwrap().loads.as_mut().unwrap().noise = Some(Box::new(file("rq-loads-noise")));
        larp_core::switch::set_override(NOISE_SWITCH, Some("0"));
        assert_ne!(name(pick(other, &base)), Some("rq-loads-noise".to_owned()));
        for switch in [NOISE_SWITCH, RQ_SWITCH, LOADS_SWITCH] {
            larp_core::switch::set_override(switch, None);
        }
    }

    #[test]
    fn noise_values_name_their_folders_and_off_reads_none() {
        larp_core::switch::set_override(SHADOW_SWITCH, Some("0"));
        let f = |v: Option<&str>, dither: bool| noise_folder_of(v, dither);
        for (value, dither, want) in [
            (None, false, None),
            (Some("0"), false, None),
            (Some("off"), false, None),
            (Some(""), false, None),
            (Some("1"), false, Some("noise-shuffle")),
            (Some("on"), false, Some("noise-shuffle")),
            (Some("freeze"), false, Some("noise-freeze")),
            (Some(" Freeze "), false, Some("noise-freeze")),
            (Some("+16"), false, Some("noise-plus16")),
            (Some("8"), false, Some("noise-plus8")),
            (Some("+1"), false, None),
            (Some("lots"), false, None),
            (None, true, None),
            (Some("1"), true, None),
            (Some("freeze"), true, Some("dither-freeze")),
            (Some("+4"), true, Some("dither-plus4")),
            (Some("freeze-alt"), false, Some("noise-freeze-alt")),
            (Some("+16-alt"), false, Some("noise-plus16-alt")),
            (Some("+4-ALT"), true, Some("dither-plus4-alt")),
            (Some("1-alt"), false, None),
            (Some("stamp-alt"), true, None),
            (Some("stamp"), true, Some("dither-stamp")),
            (Some("stamp"), false, None),
        ] {
            assert_eq!(f(value, dither).as_deref(), want, "{value:?} dither {dither}");
        }
        // Must fail: an offset is never the shuffle, nor the composite's value the shadows' folder.
        assert_ne!(f(Some("+16"), false).as_deref(), Some("noise-shuffle"));
        assert_ne!(f(Some("freeze"), true).as_deref(), Some("noise-freeze"));
        larp_core::switch::set_override(NOISE_SWITCH, Some("freeze"));
        larp_core::switch::set_override(DITHER_SWITCH, Some("+4"));
        assert_eq!(noise_folders(), ["noise-freeze", "dither-plus4"]);
        let subs = noise_subs();
        assert_eq!(subs.len(), 16);
        assert!(subs.contains(&"rq/loads3765/noise-freeze/heap-2097152".to_owned()) && subs.contains(&"dither-plus4".to_owned()));
        larp_core::switch::set_override(NOISE_SWITCH, None);
        larp_core::switch::set_override(DITHER_SWITCH, None);
        assert!(noise_folders().is_empty() && noise_subs().is_empty());
    }

    #[test]
    fn shadow_history_values_name_their_folders_and_off_reads_none() {
        for (value, want) in [
            (None, Some("shadow-history-strong")),
            (Some(""), None),
            (Some("0"), None),
            (Some("off"), None),
            (Some("lots"), None),
            (Some("1"), Some("shadow-history")),
            (Some(" Careful "), Some("shadow-history")),
            (Some("strong"), Some("shadow-history-strong")),
        ] {
            assert_eq!(shadow_folder_of(value).as_deref(), want, "{value:?}");
        }
        larp_core::switch::set_override(NOISE_SWITCH, None);
        larp_core::switch::set_override(DITHER_SWITCH, None);
        larp_core::switch::set_override(SHADOW_SWITCH, Some("careful"));
        assert_eq!(noise_folders(), ["shadow-history"]);
        assert!(noise_subs().contains(&"rq/shadow-history".to_owned()));
        larp_core::switch::set_override(SHADOW_SWITCH, Some("0"));
        assert!(noise_folders().is_empty() && noise_subs().is_empty());
    }

    #[test]
    fn rq_values_read_as_off_plain_or_counts() {
        for (value, want) in [
            (None, RqMode::Plain),
            (Some("0"), RqMode::Off),
            (Some("off"), RqMode::Off),
            (Some(""), RqMode::Off),
            (Some("1"), RqMode::Plain),
            (Some("on"), RqMode::Plain),
            (Some("counts"), RqMode::Counts),
            (Some(" Counts "), RqMode::Counts),
        ] {
            assert_eq!(rq_mode_of(value), want, "{value:?}");
        }
    }

    #[test]
    fn rq_is_picked_only_with_the_switch_on_and_its_file_there_and_never_over_the_bake() {
        use RqPick::*;
        let other = "0873f80dd84a3c5c";
        let cases = [
            (other, RqMode::Off, true, false, Default),
            (other, RqMode::Off, true, true, Default),
            (other, RqMode::Plain, false, false, Default),
            (other, RqMode::Counts, false, false, Default),
            (other, RqMode::Plain, true, false, Rq),
            (other, RqMode::Counts, true, false, Rq),
            // the bake folder's copy is of 6d7fe774 only
            (other, RqMode::Plain, true, true, Rq),
            (P9_HASH, RqMode::Plain, true, false, Rq),
            (P9_HASH, RqMode::Plain, true, true, KeptForBake),
            (P9_HASH, RqMode::Off, true, true, Default),
        ];
        for (hash, mode, has, bake, want) in cases {
            assert_eq!(rq_pick(hash, mode, has, bake), want, "{hash} {mode:?} rq={has} bake={bake}");
        }
        // Must fail: the switch off never gives a #5475 build (a picker that ignored it would).
        assert_ne!(rq_pick(other, RqMode::Off, true, false), Rq);
    }

    #[test]
    fn the_rq_switch_picks_the_rq_files_and_off_keeps_every_default_pick() {
        let other = "0873f80dd84a3c5c";
        let base = with_rq();
        let name = |f: Option<&File>| f.map(|f| f.path.display().to_string());
        larp_core::switch::set_override(P9_SWITCH, None);
        for off in [Some(""), Some("0"), Some("off")] {
            larp_core::switch::set_override(RQ_SWITCH, off);
            assert_eq!(name(pick(other, &base)), Some("default".to_owned()), "{off:?} = default");
            assert_eq!(name(pick(P9_HASH, &base)), Some("default".to_owned()), "{off:?} = default");
        }
        larp_core::switch::set_override(RQ_SWITCH, Some("1"));
        assert_eq!(name(pick(other, &base)), Some("rq".to_owned()), "1 = the #5475 file");
        larp_core::switch::set_override(RQ_SWITCH, Some("counts"));
        assert_eq!(name(pick(other, &base)), Some("rq-counts".to_owned()), "counts = the counted #5475 file");
        // P9 on top of #5475: the #5475 build's P9 build (and off: the #5475 build alone).
        larp_core::switch::set_override(P9_SWITCH, Some("1"));
        larp_core::switch::set_override(RQ_SWITCH, Some("1"));
        assert_eq!(name(pick(other, &base)), Some("rq".to_owned()), "P9 is of its program only");
        larp_core::switch::set_override(RQ_SWITCH, Some("0"));
        assert_eq!(name(pick(P9_HASH, &base)), Some("p9".to_owned()), "P9 alone = the default P9 file");
        // A program with no #5475 build keeps its default pick with the switch on.
        larp_core::switch::set_override(RQ_SWITCH, Some("1"));
        let plain = file("default");
        assert_eq!(name(pick(other, &plain)), Some("default".to_owned()), "no rq file = default");
        larp_core::switch::set_override(RQ_SWITCH, Some("0"));
        larp_core::switch::set_override(P9_SWITCH, None);
    }

    #[test]
    fn the_default_identity_does_not_change_and_the_rq_switch_on_changes_it() {
        larp_core::switch::set_override(P9_SWITCH, None);
        larp_core::switch::set_override(RQ_SWITCH, Some("0"));
        let off = super::identity();
        larp_core::switch::set_override(RQ_SWITCH, Some("0"));
        assert_eq!(super::identity(), off, "0 keys as unset");
        larp_core::switch::set_override(RQ_SWITCH, Some("1"));
        let on = super::identity();
        assert_ne!(on, off, "on is another pipeline set");
        larp_core::switch::set_override(RQ_SWITCH, Some("counts"));
        assert_ne!(super::identity(), on, "counts is another again");
        larp_core::switch::set_override(RQ_SWITCH, Some("0"));
    }

    /// The planted wrong replacement: a file in `rq/` that is no usable container is refused
    /// (counted) and leaves no #5475 build, so the default build runs; a sound one is taken.
    #[test]
    fn a_planted_wrong_rq_file_is_refused_and_the_default_build_kept() {
        let dir = std::env::temp_dir().join(format!("larp-rq-plant-{}", std::process::id()));
        let rq = dir.join("rq");
        std::fs::create_dir_all(&rq).unwrap();
        let name = "0873f80dd84a3c5c.compute.dxil";
        std::fs::write(rq.join(name), b"DXBC this is not a container").unwrap();
        larp_core::switch::set_override(RQ_SWITCH, Some("1"));
        let base = file("default");
        let mut refused = 0u64;
        let got = super::rq_variant(&dir, &base, std::ffi::OsStr::new(name), &mut refused);
        assert!(got.is_none(), "a planted wrong file must not become the #5475 build");
        assert_eq!(refused, 1, "and it is counted as refused");
        // (no file at all: nothing refused, nothing taken)
        let mut none = 0u64;
        assert!(super::rq_variant(&dir, &base, std::ffi::OsStr::new("1250dc0656b3c091.compute.dxil"), &mut none).is_none());
        assert_eq!(none, 0);
        larp_core::switch::set_override(RQ_SWITCH, Some("0"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn p9_is_picked_only_for_its_program_with_the_switch_on_and_its_file_there() {
        use P9Pick::*;
        // (hash, asked, has_p9, has_p9_wide, wide_heap) -> pick
        let cases = [
            (P9_HASH, false, true, true, false, Default),
            (P9_HASH, false, true, true, true, Default),
            (P9_HASH, false, false, false, false, Default),
            ("191ecaed66eea3b1", true, true, true, false, Default),
            ("0873f80dd84a3c5c", true, false, false, true, Default),
            (P9_HASH, true, true, true, false, P9),
            (P9_HASH, true, true, false, false, P9),
            (P9_HASH, true, true, true, true, P9),
            (P9_HASH, true, false, false, false, MissingP9),
            (P9_HASH, true, false, false, true, MissingP9),
            (P9_HASH, true, true, false, true, MissingP9Wide),
        ];
        for (hash, asked, has, has_wide, wide, want) in cases {
            assert_eq!(p9_pick(hash, asked, has, has_wide, wide), want, "{hash} asked={asked} p9={has} p9_wide={has_wide} wide={wide}");
        }
        // Must fail: the switch off never gives the P9 build (a picker that ignored it would).
        assert_ne!(p9_pick(P9_HASH, false, true, true, false), P9);
    }

    #[test]
    fn the_switch_picks_the_p9_file_and_off_keeps_the_default_file() {
        let mut base = file("default");
        base.p9 = Some(Box::new(file("p9")));
        let name = |f: Option<&File>| f.map(|f| f.path.display().to_string());
        larp_core::switch::set_override(P9_SWITCH, None);
        assert_eq!(name(pick(P9_HASH, &base)), Some("default".to_owned()), "unset = default");
        larp_core::switch::set_override(P9_SWITCH, Some("0"));
        assert_eq!(name(pick(P9_HASH, &base)), Some("default".to_owned()), "0 = default");
        larp_core::switch::set_override(P9_SWITCH, Some("1"));
        assert_eq!(name(pick(P9_HASH, &base)), Some("p9".to_owned()), "1 = the P9 file");
        assert_eq!(name(pick("191ecaed66eea3b1", &base)), Some("default".to_owned()), "another program never");
        let plain = file("default");
        assert_eq!(name(pick(P9_HASH, &plain)), Some("default".to_owned()), "no P9 file = default");
        larp_core::switch::set_override(P9_SWITCH, None);
    }

    #[test]
    fn the_default_identity_does_not_change_and_the_switch_on_changes_it() {
        larp_core::switch::set_override(P9_SWITCH, None);
        let off = super::identity();
        larp_core::switch::set_override(P9_SWITCH, Some("0"));
        assert_eq!(super::identity(), off, "0 keys as unset");
        larp_core::switch::set_override(P9_SWITCH, Some("1"));
        assert_ne!(super::identity(), off, "on is another pipeline set");
        larp_core::switch::set_override(P9_SWITCH, None);
    }
}

#[cfg(test)]
mod tests {
    use super::{NvidiaShadowPolicy, nvidia_shadow_policy};

    #[test]
    fn launcher_paths_to_the_packaged_folder_are_checked() {
        let root = std::env::temp_dir().join(format!("larp-shader-launcher-{}", std::process::id()));
        let bin = root.join("bin");
        let package = bin.join("shader-replace");
        let custom = root.join("shader-replace");
        std::fs::create_dir_all(&package).unwrap();
        std::fs::create_dir_all(&custom).unwrap();
        let exe = bin.join("larp.exe");
        assert!(super::is_packaged_folder(&package, &exe));
        assert!(super::is_packaged_folder(&bin.join("..").join("bin").join("shader-replace"), &exe));
        assert!(!super::is_packaged_folder(&custom, &exe));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn replacement_folder_is_looked_for_beside_the_exe_then_in_both_build_tree_layouts() {
        use std::path::Path;
        let repo = Path::new("repo");
        let target = repo.join("target");
        // `cargo build --release -p larp`: target\release\larp.exe, and build.rs
        // writes target\shader-replace, one level up.
        let plain = target.join("release");
        assert_eq!(
            super::candidates(&plain),
            vec![
                plain.join("shader-replace"),
                target.join("shader-replace"),
                repo.join("shader-replace"),
            ]
        );
        // `--target x86_64-pc-windows-msvc`: target\<target>\release\larp.exe,
        // two levels up, as before, and not target\<target>\shader-replace,
        // which the build never writes.
        let explicit = target.join("x86_64-pc-windows-msvc").join("release");
        assert_eq!(super::candidates(&explicit), vec![explicit.join("shader-replace"), target.join("shader-replace")]);
    }

    #[test]
    fn a_stale_target_triple_shader_replace_does_not_win_over_the_build_output() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let repo = std::env::temp_dir().join(format!("larp-shader-replace-order-{}-{unique}", std::process::id()));
        let triple = repo.join("target").join("x86_64-pc-windows-msvc");
        let built = repo.join("target").join("shader-replace");
        std::fs::create_dir_all(triple.join("shader-replace")).unwrap();
        std::fs::create_dir_all(triple.join("release")).unwrap();
        std::fs::create_dir_all(&built).unwrap();
        let found = super::first_folder(&super::candidates(&triple.join("release")));
        std::fs::remove_dir_all(&repo).unwrap();
        assert_eq!(found, Some(built));
    }

    #[test]
    fn the_sets_that_lose_or_are_never_searched_are_named_and_the_taken_one_is_not() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("larp-shader-replace-others-{}-{unique}", std::process::id()));
        let repo = root.join("repo");
        let package_bin = root.join("Larp").join("bin");
        let packaged = package_bin.join("shader-replace");
        let sibling = root.join("Larp").join("shader-replace");
        let built = repo.join("target").join("shader-replace");
        std::fs::create_dir_all(&packaged).unwrap();
        std::fs::create_dir_all(&sibling).unwrap();
        std::fs::create_dir_all(&built).unwrap();
        std::fs::write(repo.join("Cargo.toml"), "[workspace]\n").unwrap();
        let looked = vec![packaged.clone(), sibling.clone()];
        // Started from the checkout: its build output is named although the
        // search path never reached it, and the candidates after `taken` too.
        let from_checkout = super::other_sets(&packaged, &looked, Some(&repo));
        // Started from a package: nothing of the checkout is named.
        let from_package = super::other_sets(&packaged, &looked, Some(&package_bin));
        // A build output that is already a candidate is not named twice.
        let candidate_copy = super::other_sets(&packaged, &looked, Some(&repo));
        let deduplicated = super::other_sets(&built, &[packaged.clone(), built.clone()], Some(&repo));
        // Every set is the taken one: nothing to say.
        let alone = super::other_sets(&packaged, std::slice::from_ref(&packaged), None);
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(from_checkout, vec![sibling.clone(), built.clone()]);
        assert_eq!(from_package, vec![sibling.clone()]);
        assert_eq!(candidate_copy, from_checkout);
        assert_eq!(deduplicated, vec![packaged]);
        assert!(alone.is_empty());
    }

    #[test]
    fn no_set_that_exists_is_reported_as_none() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("larp-shader-replace-none-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let looked = vec![root.join("bin").join("shader-replace"), root.join("target").join("shader-replace")];
        let taken = super::first_folder(&looked);
        let others = super::other_sets(&root, &looked, Some(&root));
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(taken, None);
        assert!(others.is_empty());
    }

    #[test]
    fn replacement_hash_uses_inline_u64_and_preserves_filename_format() {
        assert_eq!(
            std::mem::size_of::<super::ReplacementHash>(),
            std::mem::size_of::<u64>()
        );
        let hash = super::ReplacementHash::parse("191ecaed66eea3b1").unwrap();
        assert_eq!(hash.0, 0x191ecaed66eea3b1);

        assert!(super::ReplacementHash::parse("191ECAED66EEA3B1").is_none());
        assert!(super::ReplacementHash::parse("191ecaed66eea3").is_none());
        assert!(super::ReplacementHash::parse("191ecaed66eea3bZ").is_none());
        let (parsed, stage, _) = super::key("191ecaed66eea3b1.compute.dxil", ".dxil").unwrap();
        assert_eq!(super::ReplacementHash::parse(&parsed), Some(hash));
        assert_eq!(stage, "compute");
        assert!(super::key("191ECAED66EEA3B1.compute.dxil", ".dxil").is_none());
    }

    #[test]
    fn nvidia_shadow_policy_scopes_oom_workaround_to_blackwell_and_selects_od() {
        const H: &str = "191ecaed66eea3b1";
        const LEGACY_O3: usize = 173_496;
        const COMPACT_O3: usize = 40_712;
        assert_eq!(nvidia_shadow_policy(H, "compute", None, Some(61742), false, true, LEGACY_O3), NvidiaShadowPolicy::UseO3);
        assert_eq!(nvidia_shadow_policy(H, "compute", None, Some(61692), false, false, LEGACY_O3), NvidiaShadowPolicy::UseO3);

        // Legacy large flat -O3 keeps the Blackwell 616-620 -Od / skip safety fallback.
        for drv in [61656, 61664, 61692, 61714] {
            assert_eq!(nvidia_shadow_policy(H, "compute", None, Some(drv), true, true, LEGACY_O3), NvidiaShadowPolicy::UseOd);
            assert_eq!(
                nvidia_shadow_policy(H, "compute", None, Some(drv), true, false, LEGACY_O3),
                NvidiaShadowPolicy::SkipMissingOd
            );
            // Compact structured -O3 avoids ptxas OOM and runs directly on Blackwell 616-620.
            assert_eq!(nvidia_shadow_policy(H, "compute", None, Some(drv), true, true, COMPACT_O3), NvidiaShadowPolicy::UseO3);
            assert_eq!(nvidia_shadow_policy(H, "compute", None, Some(drv), true, false, COMPACT_O3), NvidiaShadowPolicy::UseO3);
        }

        assert_eq!(nvidia_shadow_policy(H, "compute", None, Some(62147), true, true, LEGACY_O3), NvidiaShadowPolicy::UseO3);
        assert_eq!(nvidia_shadow_policy(H, "compute", None, None, true, true, LEGACY_O3), NvidiaShadowPolicy::UseO3);

        assert_eq!(nvidia_shadow_policy(H, "compute", Some("1"), Some(61664), true, true, LEGACY_O3), NvidiaShadowPolicy::UseO3);
        assert_eq!(nvidia_shadow_policy(H, "compute", Some("o3"), Some(61664), true, true, LEGACY_O3), NvidiaShadowPolicy::UseO3);
        assert_eq!(nvidia_shadow_policy(H, "compute", Some("od"), Some(61742), false, true, COMPACT_O3), NvidiaShadowPolicy::UseOd);
        assert_eq!(nvidia_shadow_policy(H, "compute", Some("od"), Some(61742), false, false, COMPACT_O3), NvidiaShadowPolicy::UseO3);
        assert_eq!(nvidia_shadow_policy(H, "compute", Some("0"), Some(61742), false, true, COMPACT_O3), NvidiaShadowPolicy::SkipByOverride);
        assert_eq!(nvidia_shadow_policy(H, "compute", Some("off"), Some(62147), true, true, COMPACT_O3), NvidiaShadowPolicy::SkipByOverride);
        assert_eq!(nvidia_shadow_policy(H, "compute", Some("0"), Some(62147), true, true, COMPACT_O3), NvidiaShadowPolicy::SkipByOverride);
        assert_eq!(nvidia_shadow_policy("07c93bfb77fecebb", "compute", Some("0"), Some(61664), true, true, LEGACY_O3), NvidiaShadowPolicy::UseO3);
    }

    #[test]
    fn nvidia_shadow_info_skips_uninitialized_host_without_creating_device() {
        use std::sync::OnceLock;
        const H: &str = "191ecaed66eea3b1";

        let uninitialized: OnceLock<Option<(Option<u32>, bool)>> = OnceLock::new();
        let mut called = false;
        let (ver, blackwell) = super::initialized_nvidia_shadow_info(&uninitialized, |&(v, b)| {
            called = true;
            (v, b)
        });
        assert!(!called);
        assert!(uninitialized.get().is_none());
        assert_eq!((ver, blackwell), (None, false));
        const LEGACY_O3: usize = 173_496;
        const COMPACT_O3: usize = 40_712;
        assert_eq!(
            nvidia_shadow_policy(H, "compute", None, ver, blackwell, true, LEGACY_O3),
            NvidiaShadowPolicy::UseO3
        );
        assert_eq!(
            nvidia_shadow_policy(H, "compute", Some("od"), ver, blackwell, true, COMPACT_O3),
            NvidiaShadowPolicy::UseOd
        );

        let initialized: OnceLock<Option<(Option<u32>, bool)>> = OnceLock::new();
        let _ = initialized.set(Some((Some(61714), true)));
        let (ver, blackwell) = super::initialized_nvidia_shadow_info(&initialized, |&(v, b)| (v, b));
        assert_eq!((ver, blackwell), (Some(61714), true));
        assert_eq!(
            nvidia_shadow_policy(H, "compute", None, ver, blackwell, true, LEGACY_O3),
            NvidiaShadowPolicy::UseOd
        );
        assert_eq!(
            nvidia_shadow_policy(H, "compute", None, ver, blackwell, true, COMPACT_O3),
            NvidiaShadowPolicy::UseO3
        );
    }

    #[test]
    fn compact_structured_o3_bypasses_blackwell_od_fallback_at_ceiling() {
        const H: &str = "191ecaed66eea3b1";
        let at_ceiling = super::STRUCTURED_O3_MAX_BYTES;
        let above_ceiling = at_ceiling + 1;

        for drv in [61600, 61664, 61714, 62099] {
            // Compact structured -O3 (<= STRUCTURED_O3_MAX_BYTES) runs directly on Blackwell 616-620,
            // even when no -Od sidecar is present.
            assert_eq!(
                nvidia_shadow_policy(H, "compute", None, Some(drv), true, true, at_ceiling),
                NvidiaShadowPolicy::UseO3
            );
            assert_eq!(
                nvidia_shadow_policy(H, "compute", None, Some(drv), true, false, at_ceiling),
                NvidiaShadowPolicy::UseO3
            );
            // Any pack above the ceiling keeps the -Od / skip safety guard against ptxas OOM.
            assert_eq!(
                nvidia_shadow_policy(H, "compute", None, Some(drv), true, true, above_ceiling),
                NvidiaShadowPolicy::UseOd
            );
            assert_eq!(
                nvidia_shadow_policy(H, "compute", None, Some(drv), true, false, above_ceiling),
                NvidiaShadowPolicy::SkipMissingOd
            );
            // Explicit user overrides remain honored for compact packs too.
            assert_eq!(
                nvidia_shadow_policy(H, "compute", Some("od"), Some(drv), true, true, at_ceiling),
                NvidiaShadowPolicy::UseOd
            );
            assert_eq!(
                nvidia_shadow_policy(H, "compute", Some("0"), Some(drv), true, true, at_ceiling),
                NvidiaShadowPolicy::SkipByOverride
            );
        }
    }
}

#[cfg(test)]
mod native_16bit_tests {
    use super::{Container, device_refusal, uses_native_16bit};

    /// A container of one `SFI0` part holding `flags`.
    fn with_features(flags: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"DXBC");
        bytes.extend_from_slice(&[0; 16]);
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.extend_from_slice(&52u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&36u32.to_le_bytes());
        bytes.extend_from_slice(b"SFI0");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&flags.to_le_bytes());
        bytes
    }

    #[test]
    fn the_native_low_precision_feature_bit_is_read_from_sfi0() {
        // What dxc 1.10 writes for a cs_6_6 program using float16_t with
        // -enable-16bit-types (0x40000), alone and with other feature bits beside it.
        for flags in [0x4_0000, 0x4_0000 | 0x4000 | 0x2] {
            let bytes = with_features(flags);
            assert!(uses_native_16bit(&Container::parse(&bytes).unwrap()), "{flags:#x}");
        }
        for flags in [0, 0x4000 | 0x2, 0x10] {
            let bytes = with_features(flags);
            assert!(!uses_native_16bit(&Container::parse(&bytes).unwrap()), "{flags:#x}");
        }
        // No SFI0 part: nothing is required.
        let mut none = with_features(0);
        none.truncate(32);
        none[24..28].copy_from_slice(&32u32.to_le_bytes());
        none[28..32].copy_from_slice(&0u32.to_le_bytes());
        assert!(!uses_native_16bit(&Container::parse(&none).unwrap()));
    }

    #[test]
    fn only_a_device_known_to_lack_native_16bit_ops_refuses_a_16bit_replacement() {
        assert!(device_refusal(true, Some(false)).is_some_and(|why| why.contains("16-bit")));
        assert_eq!(device_refusal(true, Some(true)), None);
        // Unknown (no host device yet, offline translate, failed query): not refused here.
        assert_eq!(device_refusal(true, None), None);
        for device in [Some(false), Some(true), None] {
            assert_eq!(device_refusal(false, device), None);
        }
    }
}

#[cfg(test)]
mod env_tests {
    use super::{named_folder, off_value};
    use std::ffi::OsStr;
    use std::path::PathBuf;

    #[test]
    fn the_off_values_are_read_whatever_their_case_and_spaces() {
        for v in ["0", "off", "none", "OFF", "Off", " None ", "0 ", "\"off\""] {
            assert!(off_value(v), "{v:?} turns the replacements off");
        }
        for v in ["1", r"D:\shaders", "offline"] {
            assert!(!off_value(v), "{v:?} is not an off value");
        }
    }

    #[test]
    fn a_named_folder_is_taken_without_the_spaces_around_it() {
        // `set LARP_SHADER_REPLACE=D:\x && larp ...` in cmd keeps the space
        // before `&&`; Windows names never end in a space.
        assert_eq!(named_folder(OsStr::new(r"D:\larp\shader-replace ")), Some(PathBuf::from(r"D:\larp\shader-replace")));
        assert_eq!(named_folder(OsStr::new(r"D:\larp\shader-replace")), Some(PathBuf::from(r"D:\larp\shader-replace")));
        // cmd keeps the quotes of `set X="D:\My Games\shader-replace"`.
        assert_eq!(
            named_folder(OsStr::new(r#""D:\My Games\shader-replace" "#)),
            Some(PathBuf::from(r"D:\My Games\shader-replace"))
        );
        // Only spaces or quotes: as if unset, the default folders are looked for.
        assert_eq!(named_folder(OsStr::new("  ")), None);
        assert_eq!(named_folder(OsStr::new(r#""""#)), None);
    }
}
