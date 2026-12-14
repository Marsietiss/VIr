//! Exports the two data symbols the D3D12 loader reads to pick the Agility
//! SDK's runtime (`src/agility.rs`), and compiles the replacement shaders.
//!
//! The replacement shaders (`shaders/replace/`, its `README.md`) are loaded
//! by the layer from `target/shader-replace/`, compiled. They are compiled
//! here so that no build of the program leaves them out or behind their
//! sources: each `<16 hex>.<stage>.hlsl` into `<16 hex>.<stage>.dxil` when
//! that is missing or older than the source, any include (`*.hlsli`, `*.h`
//! under `shaders/`), the compiler, or this script; and a `.views` or `.interface` file
//! beside a source of the same name is byte-synced beside the output and listed
//! in `shader-replacements.txt` so missing sidecars are diagnosed at startup. A file that fails,
//! is misnamed, or names no source, and a subdirectory under
//! `shaders/replace`, fails the build.
//!
//! The compiler is dxc: the one `DXC` names, else on a Windows host the
//! newest of the Windows Kits, else `dxc` on the path: the file `PATH` (with
//! `PATHEXT` on Windows) gives for it, as for a bare name in `DXC`
//! (`build_support/dxc_path.rs`). Flags: `-O3` (dxc's
//! default, stated); `-Gis`, IEEE strictness (EXACT-1): without it dxc marks float
//! operations and compares `fast`, which lets the driver take a NaN, an infinity or a -0 for
//! something else than the title's program does (`precise` cannot mark a compare), and an output
//! that still holds a `fast` operation fails the build (`build_support/strict_shader.rs`);
//! validation on, which also writes the container's hash
//! (native D3D12 refuses a container without one outside developer mode);
//! `-Qstrip_reflect` drops the reflection part, which no runtime reads;
//! `-Qstrip_debug` defensively ensures no debug container section is emitted
//! (without `-Zi`/`-Zs`, current SDK 10.0.26100 emits none, keeping `.dxil`
//! outputs byte-for-byte identical).
//!
//! The script runs again when anything under `shaders/` changes, when the
//! resolved dxc.exe does (with `DXC`, and `PATH` and `PATHEXT` when the
//! compiler is found by them; one that is no file cannot be watched, and the
//! build warns), and when the output folder does: a compiled file
//! taken out of it (to see a fault go with a replacement) is put back by the
//! next build. A build that wrote into that folder is therefore followed by
//! one more run of the script, which writes nothing.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

/// The commit the program is built from, for the first line of its log
/// (`src/header.rs`): `LARP_COMMIT` where the build sets it (a source
/// archive has no repository), else what git says of the checkout, with
/// `-dirty` when tracked files differ from it. "unknown" without either.
fn source_commit() {
    println!("cargo:rerun-if-env-changed=LARP_COMMIT");
    println!("cargo:rerun-if-env-changed=LARP_BUILD");
    let git = |args: &[&str]| -> Option<String> {
        let out = Command::new("git").args(args).output().ok()?;
        let text = String::from_utf8(out.stdout).ok()?;
        (out.status.success() && !text.trim().is_empty()).then(|| text.trim().to_owned())
    };
    // A commit or a checkout moves HEAD's log (a linked worktree has its own).
    for file in ["HEAD", "logs/HEAD"] {
        if let Some(path) = git(&["rev-parse", "--git-path", file]) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    let commit = std::env::var("LARP_COMMIT").ok().filter(|c| !c.trim().is_empty()).or_else(|| {
        let commit = git(&["rev-parse", "--short=12", "HEAD"])?;
        let dirty = Command::new("git").args(["diff", "--quiet", "HEAD"]).status().is_ok_and(|s| !s.success());
        Some(if dirty { format!("{commit}-dirty") } else { commit })
    });
    let commit = commit.unwrap_or_else(|| "unknown".to_owned());
    let commit: String = commit.trim().chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_')).collect();
    println!("cargo:rustc-env=LARP_COMMIT_BUILT={commit}");
}

#[path = "build_support/shader_sources.rs"]
mod shader_sources;
#[path = "build_support/dxc_path.rs"]
mod dxc_path;
#[path = "build_support/strict_shader.rs"]
mod strict_shader;
use shader_sources::source_files;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    source_commit();
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
        // A `winmm.dll` proxy beside the program is loaded by `mods::load_all`,
        // not while Windows starts the process: mods that read the host's
        // name then see `LARP_HOST_NAME` (`src/host_name.rs`).
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:winmm.dll");
        // Windows reads `D3D12SDKVersion` when `d3d12.dll` is loaded: on
        // its first use, after `agility::choose` set it in `main`.
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:d3d12.dll");
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
    }
    let built = replacements();
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    std::fs::write(out.join("shader-replacements.txt"), built.join("\n")).expect("write replacement filenames");
    omm_variant();
}

/// A replacement's stage names and dxc's target profiles.
const STAGES: [(&str, &str); 4] = [("compute", "cs_6_6"), ("pixel", "ps_6_6"), ("vertex", "vs_6_6"), ("mesh", "ms_6_6")];

/// The target profile of a file named `<16 hex>.<stage>` (without its
/// extension); `None` for any other name.
fn profile(name: &str) -> Option<&'static str> {
    let (hash, stage) = name.split_once('.')?;
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return None;
    }
    STAGES.iter().find(|(s, _)| *s == stage).map(|(_, p)| *p)
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Walks `dir` and its subdirectories for the shaders' inputs: a rerun line
/// for every directory and every file the compile reads (sources, includes, and
/// the `.views`/`.interface` copies), and the newest include's modification
/// time, since every `.hlsl` output depends on any include.
fn shader_inputs(dir: &Path, newest: &mut Option<SystemTime>, skip: Option<&Path>) {
    let inputs = shader_sources::collect_shader_inputs(dir).unwrap_or_else(|e| panic!("{e}"));
    // (a folder walked on its own: `replacements` gives the #5475 sources their own time)
    let kept = |path: &PathBuf| !skip.is_some_and(|s| path.starts_with(s));
    for subdir in inputs.dirs.iter().filter(|p| kept(p)) {
        println!("cargo:rerun-if-changed={}", subdir.display());
    }
    for file in inputs.files.iter().filter(|p| kept(p)) {
        println!("cargo:rerun-if-changed={}", file.display());
    }
    for include in inputs.includes.iter().filter(|p| kept(p)) {
        *newest = (*newest).max(modified(include));
    }
}

/// The compiler: a file's path wherever one can be told, so that it is
/// watched (`replacements`) and the file watched is the file run.
fn dxc() -> PathBuf {
    let named = std::env::var_os("DXC").filter(|d| !d.is_empty());
    if let Some(named) = &named
        && !dxc_path::is_bare(named)
    {
        return named.into();
    }
    if cfg!(windows) && named.is_none() {
        let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .flatten()
            .map(|version| version.path().join("x64").join("dxc.exe"))
            .filter(|exe| exe.is_file())
            .collect();
        found.sort();
        if let Some(newest) = found.pop() {
            return newest;
        }
    }
    // A bare name (`DXC=dxc`, or no `DXC` and no Windows Kits) is looked for
    // on the path here, not left to the system when dxc is started: cargo
    // watches files, so only a file found now can be watched, and a path
    // that changes gives another one.
    println!("cargo:rerun-if-env-changed=PATH");
    println!("cargo:rerun-if-env-changed=PATHEXT");
    let name = named.unwrap_or_else(|| "dxc".into());
    let path = std::env::var_os("PATH").unwrap_or_default();
    let pathext = cfg!(windows).then(|| std::env::var("PATHEXT").unwrap_or_default());
    dxc_path::on_path(&name, &path, pathext.as_deref(), Path::is_file).unwrap_or_else(|| name.into())
}

/// One file compiled; written beside the output and renamed, so a reader
/// never sees half a file, and on failure the old output stays.
fn compile(
    dxc: &Path,
    from: &Path,
    to: &Path,
    profile: &str,
    heap_size: Option<u32>,
    opt_flag: &str,
    defines: &[&str],
    rq: Option<&Path>,
) -> Result<(), String> {
    let part = to.with_extension("dxil.part");
    let mut command = Command::new(dxc);
    command.args(["-nologo", "-T", profile, "-E", "main", "-HV", "2021", opt_flag, strict_shader::FLAG, "-Qstrip_reflect", "-Qstrip_debug"]);
    // PERF-PORT-1: a #5475 build (`shaders/replace-rq`, `RQ_FOLDER`) is compiled with 16-bit types,
    // as upstream compiles it, and finds the includes it does not change in `shaders/replace` (a
    // quoted include is looked for beside its file first). None for every other output, whose
    // command line is therefore what it was before.
    if let Some(includes) = rq {
        command.arg("-enable-16bit-types").arg("-I").arg(includes);
    }
    if let Some(size) = heap_size {
        // No -validator-version pin: dxc 1.8 (the current Windows SDK) rejects
        // 1.9, and the DXIL it emits is what every existing replacement uses.
        command.arg(format!("-DLARP_VIEW_HEAP_SIZE={size}u"));
    }
    // A variant's own defines (`P9_DEFINES`); none for every default output, whose command line is
    // therefore what it was before variants had any.
    for define in defines {
        command.arg(format!("-D{define}"));
    }
    let run = command
        .arg(from)
        .arg("-Fo")
        .arg(&part)
        .output()
        .map_err(|e| format!("dxc ({}) did not start: {e}; name the compiler in DXC", dxc.display()))?;
    if !run.status.success() {
        return Err(format!("{}:\n{}", from.display(), String::from_utf8_lossy(&run.stderr)));
    }
    // (before the rename: an output that is not strict never takes the place of one)
    strict_shader::check(dxc, &part).map_err(|e| format!("{} ({}): {e}", from.display(), to.display()))?;
    std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display()))
}

/// How many dxc runs go at once. Large sources need no serial pass: dxc peaks
/// near 260 MB on the largest (3 MiB) source and near 110 MB on
/// `191ecaed66eea3b1`, so the default four workers stay near 1 GB. (#249 is the
/// driver's compiler at runtime, not dxc.)
fn parallel_jobs() -> usize {
    if let Ok(val) = std::env::var("LARP_DXC_JOBS")
        && let Ok(n) = val.trim().parse::<usize>()
    {
        return n.clamp(1, 16);
    }
    std::thread::available_parallelism().map_or(2, |n| n.get().min(4))
}

/// FRONTGROVE-P9-PORT: the program that has a P9 variant, the folder it is written to under the
/// output (with its own `heap-2097152` beside the wide one), and the defines it is built with
/// (Frontgrove's P9-A WaveMatch binning and P9-B no position counters; `shaders/replace/
/// p9_wave_binning.hlsli`). The layer loads it only with `LARP_P9_6D7FE774=1`
/// (`larp-gpu/src/shader_replace.rs`); the default output of the program is built as before.
const P9_PROGRAM: &str = "6d7fe7745ab9c6d8.compute";
const P9_FOLDER: &str = "p9";
static P9_DEFINES: [&str; 2] = ["LARP_P9_WAVE_MATCH=1", "LARP_P9_NO_POSITION_COUNTS=1"];

/// PERF-PORT-1 item 2: upstream #5475 (xinsys) and its follow-ups, `shaders/replace-rq`, are
/// written to this folder under the output, each beside the variants upstream builds of it
/// (`heap-2097152`, `nvidia-od` for 191ecaed66eea3b1, `rt-counts` with `LARP_RT_COUNTS=1` for a
/// source that uses the define) and a P9 build of 6d7fe774 (`p9`). The layer reads it only with
/// `LARP_RQ_5475` on (`larp-gpu/src/shader_replace.rs`); the default outputs are built as before.
const RQ_FOLDER: &str = "rq";

/// UNNEEDED-WORK-1 (vfrcp-larp #3765): every program that includes `trace_shadow_rays.hlsli` (of the
/// default set and of `shaders/replace-rq`) is also built with `LARP_SHADOW_LOADS=1` into this folder
/// (and its `heap-2097152`); the layer reads it only with `LARP_CUT_SHADOW_LOADS=1`
/// (`larp-gpu/src/shader_replace.rs`). The default outputs are built as before.
const LOADS_FOLDER: &str = "loads3765";
static LOADS_DEFINES: [&str; 1] = ["LARP_SHADOW_LOADS=1"];

/// Whether a source includes the shadow rays' trace (the #3765 builds are made of these only).
fn includes_shadow_rays(source: &str) -> bool {
    source.lines().any(|line| line.trim_start().starts_with("#include") && line.contains("trace_shadow_rays.hlsli"))
}

/// RT-CYCLE: every program that reads the title's blue-noise volume through `LARP_NOISE_AT`
/// (`shaders/replace/noise_shuffle.hlsli`; of the default set and of `shaders/replace-rq`: the
/// ray-traced shadow and reflection programs) is also built with each define below into its folder
/// under the folder of each of its builds (the output's, `loads3765/`, `rq/` and `rq/loads3765/`, each
/// with its `heap-2097152`), and the composite that dithers through `LARP_DITHER_LAYER` with each of
/// [`DITHER_BUILDS`]; the layer reads them only with `LARP_RT_NOISE_SHUFFLE` / `LARP_COMPOSITE_NOISE`
/// (`larp-gpu/src/shader_replace.rs`). The default outputs are built as before. The diagnostic builds
/// (not the shuffle) are made only with `LARP_NOISE_DIAG_BUILDS=1` in the build's environment; an
/// `-alt` build changes the reads only in every second 128 counts of the program's own counter (the
/// gate), so one capture holds the title's sequence and the changed one. Defines are space-separated.
static NOISE_BUILDS: [(&str, &str, bool); 6] = [
    ("noise-shuffle", "LARP_NOISE_SHUFFLE=1", true),
    ("noise-freeze", "LARP_NOISE_FREEZE=1", false),
    ("noise-freeze-alt", "LARP_NOISE_FREEZE=1 LARP_NOISE_GATE=1", false),
    ("noise-plus4-alt", "LARP_NOISE_OFFSET=4u LARP_NOISE_GATE=1", false),
    ("noise-plus8-alt", "LARP_NOISE_OFFSET=8u LARP_NOISE_GATE=1", false),
    ("noise-plus16-alt", "LARP_NOISE_OFFSET=16u LARP_NOISE_GATE=1", false),
];
static DITHER_BUILDS: [(&str, &str); 5] = [
    ("dither-freeze", "LARP_DITHER_FREEZE=1"),
    ("dither-freeze-alt", "LARP_DITHER_FREEZE=1 LARP_DITHER_GATE=1"),
    ("dither-plus4-alt", "LARP_DITHER_OFFSET=4u LARP_DITHER_GATE=1"),
    ("dither-plus16-alt", "LARP_DITHER_OFFSET=16u LARP_DITHER_GATE=1"),
    ("dither-stamp", "LARP_DITHER_STAMP=1"),
];

/// `LARP_SHADOW_HISTORY` (`larp-gpu/src/shader_replace.rs`): the four distant sun shadow programs, which
/// include `shaders/replace/shadow_history.hlsli`, are also built with each define into its folder,
/// under the output and under `rq/`. The default outputs are built as before, byte for byte.
static SHADOW_HISTORY_BUILDS: [(&str, &str); 2] =
    [("shadow-history", "LARP_SHADOW_HISTORY=1"), ("shadow-history-strong", "LARP_SHADOW_HISTORY=2")];

/// The noise builds of a source (folder, define), and the shadow history's: none for a source that
/// uses neither macro and does not include the shadow history.
fn noise_builds(source: &str) -> Vec<(&'static str, &'static str)> {
    println!("cargo:rerun-if-env-changed=LARP_NOISE_DIAG_BUILDS");
    let diag = std::env::var("LARP_NOISE_DIAG_BUILDS").is_ok_and(|v| v.trim() == "1");
    let mut builds = Vec::new();
    if source.contains("LARP_NOISE_AT(") {
        builds.extend(NOISE_BUILDS.iter().filter(|b| b.2 || diag).map(|b| (b.0, b.1)));
    }
    if diag && source.contains("LARP_DITHER_LAYER(") {
        builds.extend(DITHER_BUILDS.iter().copied());
    }
    if source.contains("#include \"shadow_history.hlsli\"") {
        builds.extend(SHADOW_HISTORY_BUILDS);
    }
    builds
}

/// A variant's defines (`first`, then the space-separated `more`), for the job list's `'static`
/// slices (a build script: leaked once per build).
fn defines(first: Option<&'static str>, more: &'static str) -> &'static [&'static str] {
    Box::leak(first.into_iter().chain(more.split_whitespace()).collect::<Vec<_>>().into_boxed_slice())
}
static RT_COUNTS_DEFINES: [&str; 1] = ["LARP_RT_COUNTS=1"];

fn replacements() -> Vec<String> {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let shaders = repo.join("shaders");
    let sources = shaders.join("replace");
    let out = repo.join("target").join("shader-replace");
    println!("cargo:rerun-if-changed={}", shaders.display());
    println!("cargo:rerun-if-changed={}", out.display());
    println!("cargo:rerun-if-env-changed=DXC");
    println!("cargo:rerun-if-env-changed=LARP_DXC_JOBS");
    // The compiler is an input too: a newer dxc can emit different DXIL, and
    // an output kept from the old one would never be rebuilt. The compiler's
    // file is watched (`dxc` finds the one a bare name has on the path, and
    // watches `PATH` then); `DXC` itself is watched above. One that is no
    // file cannot be watched: say so, since its outputs are not rebuilt when
    // it is replaced.
    let compiler = dxc();
    if compiler.is_file() {
        println!("cargo:rerun-if-changed={}", compiler.display());
    } else {
        println!(
            "cargo:warning=dxc ({}) is not a file found by DXC, the Windows Kits or PATH: the compiler is not \
             cache-tracked, so replacing it does not rebuild target/shader-replace; name its file in DXC",
            compiler.display()
        );
    }
    let mut files = source_files(&sources).unwrap_or_else(|e| {
        panic!(
            "{e}; include `shaders/replace` (also in sparse checkouts); refusing incomplete build"
        )
    });
    // VODKA-PORT-1 item 2: the ported skuza-oss/vodka compute replacements
    // (shaders/replace-vodka, GPL-3.0-or-later), compiled beside the rest into
    // the same output folder. shader_replace loads each only when its own
    // switch is on (default off = the translation), so the default build's
    // active replacement set is unchanged.
    let vodka = shaders.join("replace-vodka");
    if vodka.is_dir() {
        match source_files(&vodka) {
            Ok(mut more) => files.append(&mut more),
            Err(e) => panic!("{e}; shaders/replace-vodka exists but cannot be read"),
        }
    }
    // `source_files` lists one directory: a subdirectory under it would be
    // skipped without a word, so refuse it instead of building a smaller set.
    for path in &files {
        if path.is_dir() {
            panic!(
                "{}: subdirectories under shaders/replace are not compiled; move its files up",
                path.display()
            );
        }
    }
    files.sort();
    // PERF-PORT-1: the #5475 sources, built into `RQ_FOLDER` only (see `rq_jobs`).
    let rq_sources = shaders.join("replace-rq");
    let rq_files = if rq_sources.is_dir() {
        let mut more = source_files(&rq_sources).unwrap_or_else(|e| panic!("{e}; shaders/replace-rq exists but cannot be read"));
        more.sort();
        more
    } else {
        Vec::new()
    };
    std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    let mut include = None;
    shader_inputs(&shaders, &mut include, Some(&rq_sources));
    // PERF-PORT-1: the #5475 includes are inputs of the #5475 builds only (the default outputs
    // are rebuilt as before: not when only `shaders/replace-rq` changes).
    let mut rq_include = None;
    if rq_sources.is_dir() {
        shader_inputs(&rq_sources, &mut rq_include, None);
    }
    // The compiler is an input like an include: an output older than the
    // compiler is rebuilt, so a dxc update does not keep stale DXIL.
    if compiler.is_file() {
        include = include.max(modified(&compiler));
    }
    // So is this script, which holds the compiler's flags (EXACT-1: an output made without `-Gis`
    // would otherwise stay).
    include = include.max(modified(&Path::new(env!("CARGO_MANIFEST_DIR")).join("build.rs")));
    let rq_include = rq_include.max(include);
    let mut failed: Vec<String> = Vec::new();
    let mut built = Vec::new();
    let mut jobs: Vec<Job<'_>> = Vec::new();
    for path in &files {
        let (Some(name), Some(kind)) =
            (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
        else {
            continue;
        };
        if !matches!(kind, "hlsl" | "views" | "interface") {
            continue;
        }
        let Some(profile) = profile(name) else {
            failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.{kind}", path.display()));
            continue;
        };
        if kind != "hlsl" {
            // A `.views`/`.interface` is data for the `.hlsl` of the same
            // name (the stem): one without it would be copied for nothing.
            let source = sources.join(format!("{name}.hlsl"));
            if !source.is_file() {
                failed.push(format!(
                    "{}: no source named {}",
                    path.display(),
                    source.display()
                ));
                continue;
            }
            built.push(format!("{name}.{kind}"));
            let to = out.join(format!("{name}.{kind}"));
            if let Err(e) = shader_sources::sync_sidecar(path, &to) {
                failed.push(e);
            }
            continue;
        }
        let from = modified(path);
        built.push(format!("{name}.dxil"));
        let source = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let uses_layout = source.lines().any(|line| {
            line.trim_start().starts_with("#include") && line.contains("view_heap_layout.hlsli")
        });
        let needs_nvidia_od = name == "191ecaed66eea3b1.compute";
        let p9 = name == P9_PROGRAM;
        let loads = includes_shadow_rays(&source);
        let noise = noise_builds(&source);
        let none: &'static [&'static str] = &[];
        let mut variants: Vec<(PathBuf, Option<u32>, &str, &'static [&'static str])> = [
            (out.clone(), uses_layout.then_some(1_000_000), "-O3", none),
        ]
        .into_iter()
        .chain(uses_layout.then(|| (out.join("heap-2097152"), Some(2_097_152), "-O3", none)))
        .chain(needs_nvidia_od.then(|| (out.join("nvidia-od"), uses_layout.then_some(1_000_000), "-Od", none)))
        .chain((needs_nvidia_od && uses_layout).then(|| {
            (out.join("nvidia-od").join("heap-2097152"), Some(2_097_152), "-Od", none)
        }))
        .chain(p9.then(|| (out.join(P9_FOLDER), uses_layout.then_some(1_000_000), "-O3", &P9_DEFINES[..])))
        .chain((p9 && uses_layout).then(|| {
            (out.join(P9_FOLDER).join("heap-2097152"), Some(2_097_152), "-O3", &P9_DEFINES[..])
        }))
        .chain(loads.then(|| (out.join(LOADS_FOLDER), uses_layout.then_some(1_000_000), "-O3", &LOADS_DEFINES[..])))
        .chain((loads && uses_layout).then(|| {
            (out.join(LOADS_FOLDER).join("heap-2097152"), Some(2_097_152), "-O3", &LOADS_DEFINES[..])
        }))
        .collect();
        for (folder, define) in noise {
            let mut add = |dir: PathBuf, list: &'static [&'static str]| {
                variants.push((dir.clone(), uses_layout.then_some(1_000_000), "-O3", list));
                if uses_layout {
                    variants.push((dir.join("heap-2097152"), Some(2_097_152), "-O3", list));
                }
            };
            add(out.join(folder), defines(None, define));
            if loads {
                add(out.join(LOADS_FOLDER).join(folder), defines(Some(LOADS_DEFINES[0]), define));
            }
        }
        for (dir, heap_size, opt_flag, defines) in variants {
            std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            let to = dir.join(format!("{name}.dxil"));
            if modified(&to).is_some_and(|made| Some(made) >= from && Some(made) >= include) {
                continue;
            }
            jobs.push((path.as_path(), to, profile, heap_size, opt_flag, defines, None));
        }
    }
    rq_jobs(&rq_files, &rq_sources, &sources, &out, rq_include, &mut jobs, &mut failed);
    if !jobs.is_empty() {
        // Every job runs in the pool (see `parallel_jobs`), largest first, so
        // the longest compiles never start last and run alone.
        jobs.sort_by_cached_key(|(from, ..)| std::cmp::Reverse(std::fs::metadata(from).map_or(0, |m| m.len())));
        let workers = parallel_jobs().min(jobs.len());
        let next = AtomicUsize::new(0);
        let compile_failed = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(from, ref to, profile, heap_size, opt_flag, defines, rq)) = jobs.get(index) else {
                            break;
                        };
                        if let Err(e) = compile(&compiler, from, to, profile, heap_size, opt_flag, defines, rq) {
                            compile_failed.lock().unwrap().push((index, e));
                        }
                    }
                });
            }
        });
        let mut compile_failed = compile_failed.into_inner().unwrap();
        compile_failed.sort_by_key(|(index, _)| *index);
        failed.extend(compile_failed.into_iter().map(|(_, e)| e));
    }
    assert!(failed.is_empty(), "replacement shaders:\n{}", failed.join("\n"));
    built
}

/// One dxc run: source, output, profile, heap size, optimization, defines, and for a #5475 build
/// the folder of the includes it does not change (`compile`).
type Job<'a> = (&'a Path, PathBuf, &'static str, Option<u32>, &'static str, &'static [&'static str], Option<&'a Path>);

/// PERF-PORT-1 item 2: the jobs of the #5475 builds (`RQ_FOLDER`). Each `.hlsl` of
/// `shaders/replace-rq` must replace a program the default set replaces (the layer takes the
/// default file's views and interface for it); `.views` there are not used for the same reason,
/// and nothing else but the includes and the README may be there. An output older than its
/// source, any include, the compiler or this script is rebuilt (the script holds its flags).
fn rq_jobs<'a>(
    files: &'a [PathBuf],
    rq_sources: &Path,
    sources: &'a Path,
    out: &Path,
    include: Option<SystemTime>,
    jobs: &mut Vec<Job<'a>>,
    failed: &mut Vec<String>,
) {
    let include = include.max(modified(&Path::new(env!("CARGO_MANIFEST_DIR")).join("build.rs")));
    let rq_out = out.join(RQ_FOLDER);
    for path in files {
        if path.is_dir() {
            failed.push(format!("{}: subdirectories under shaders/replace-rq are not compiled", path.display()));
            continue;
        }
        let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let (Some(name), Some(kind)) =
            (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
        else {
            continue;
        };
        if matches!(kind, "hlsli" | "h" | "md" | "views") {
            continue;
        }
        let Some(profile) = profile(name).filter(|_| kind == "hlsl") else {
            failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.hlsl", path.display()));
            continue;
        };
        if !sources.join(file_name).is_file() {
            failed.push(format!(
                "{}: shaders/replace has no {file_name}: a #5475 build replaces a program of the default set",
                path.display()
            ));
            continue;
        }
        let from = modified(path);
        let source = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let uses_layout = source.lines().any(|line| {
            line.trim_start().starts_with("#include") && line.contains("view_heap_layout.hlsli")
        });
        // (an include is looked for beside the file first, then in shaders/replace, as dxc does)
        let uses_rt_counts = shader_sources::mentions(&source, rq_sources, "LARP_RT_COUNTS", &mut |include| {
            std::fs::read_to_string(include)
                .or_else(|_| std::fs::read_to_string(sources.join(include.file_name().unwrap_or_default())))
                .ok()
        });
        let needs_nvidia_od = name == "191ecaed66eea3b1.compute";
        let p9 = name == P9_PROGRAM;
        let none: &'static [&'static str] = &[];
        let narrow = uses_layout.then_some(1_000_000);
        let mut variants: Vec<(PathBuf, Option<u32>, &'static str, &'static [&'static str])> = Vec::new();
        let mut with_wide = |dir: PathBuf, opt: &'static str, defines: &'static [&'static str]| {
            variants.push((dir.clone(), narrow, opt, defines));
            if uses_layout {
                variants.push((dir.join("heap-2097152"), Some(2_097_152), opt, defines));
            }
        };
        with_wide(rq_out.clone(), "-O3", none);
        if needs_nvidia_od {
            with_wide(rq_out.join("nvidia-od"), "-Od", none);
        }
        if uses_rt_counts {
            // (P9-B leaves the position counters out: P9 is picked over the counted build,
            // `shader_replace::pick_in`, so 6d7fe774 has no counted P9 build)
            with_wide(rq_out.join("rt-counts"), "-O3", &RT_COUNTS_DEFINES[..]);
        }
        if p9 {
            with_wide(rq_out.join(P9_FOLDER), "-O3", &P9_DEFINES[..]);
        }
        if includes_shadow_rays(&source) {
            with_wide(rq_out.join(LOADS_FOLDER), "-O3", &LOADS_DEFINES[..]);
        }
        for (folder, define) in noise_builds(&source) {
            with_wide(rq_out.join(folder), "-O3", defines(None, define));
            if includes_shadow_rays(&source) {
                with_wide(rq_out.join(LOADS_FOLDER).join(folder), "-O3", defines(Some(LOADS_DEFINES[0]), define));
            }
        }
        for (dir, heap_size, opt_flag, defines) in variants {
            std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            let to = dir.join(format!("{name}.dxil"));
            if modified(&to).is_some_and(|made| Some(made) >= from && Some(made) >= include) {
                continue;
            }
            jobs.push((path.as_path(), to, profile, heap_size, opt_flag, defines, Some(sources)));
        }
    }
}

/// The folder `target/shader-replace-omm/` (LARP_RT_OMM): everything of `target/shader-replace/`,
/// with the one program `6d7fe7745ab9c6d8.compute` replaced by a copy of its source that also holds
/// the card's bake of opacity micromaps (`shaders/omm/bake.hlsl`, which says what and how). The
/// shader the layer loads without the switch is the unchanged one in `target/shader-replace/`.
fn omm_variant() {
    const NAME: &str = "6d7fe7745ab9c6d8.compute";
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let shaders = repo.join("shaders");
    let bake = shaders.join("omm").join("bake.hlsl");
    println!("cargo:rerun-if-changed={}", bake.display());
    let original = shaders.join("replace").join(format!("{NAME}.hlsl"));
    let plain = repo.join("target").join("shader-replace");
    let out = repo.join("target").join("shader-replace-omm");
    let generated = repo.join("target").join("shader-replace-omm-src");
    let Ok(source) = std::fs::read_to_string(&original) else { return };
    let Ok(bake_text) = std::fs::read_to_string(&bake) else { return };
    let source = source.replace("\r\n", "\n");
    let bake_text = bake_text.replace("\r\n", "\n");
    let head = "\nvoid comp_main()\n{\n";
    assert_eq!(source.matches(head).count(), 1, "{}: no single `comp_main` to start the bake from", original.display());
    let call = "    if (rt_counts.Load(OMM_AT_BYTES) == OMM_MAGIC)\n    {\n        omm_bake(gl_WorkGroupID.x * 32u + gl_LocalInvocationIndex);\n        return;\n    }\n";
    let text = source.replacen(head, &format!("\n{bake_text}\n{head}{call}"), 1);
    std::fs::create_dir_all(&generated).unwrap_or_else(|e| panic!("{}: {e}", generated.display()));
    let from = generated.join(format!("{NAME}.hlsl"));
    if std::fs::read_to_string(&from).ok().as_deref() != Some(text.as_str()) {
        std::fs::write(&from, &text).unwrap_or_else(|e| panic!("{}: {e}", from.display()));
    }
    // (the include of the heap layout is looked for beside the source)
    let layout = shaders.join("replace").join("view_heap_layout.hlsli");
    let _ = std::fs::copy(&layout, generated.join("view_heap_layout.hlsli"));
    // (and the P9 helper, which the P9 build of the bake's copy includes)
    let p9_helper = shaders.join("replace").join("p9_wave_binning.hlsli");
    println!("cargo:rerun-if-changed={}", p9_helper.display());
    let _ = std::fs::copy(&p9_helper, generated.join("p9_wave_binning.hlsli"));
    let made = out.join(format!("{NAME}.dxil"));
    let newest_in = [
        modified(&from),
        modified(&plain.join(format!("{NAME}.dxil"))),
        modified(&plain.join(P9_FOLDER).join(format!("{NAME}.dxil"))),
    ]
    .into_iter()
    .flatten()
    .max();
    let p9_made = out.join(P9_FOLDER).join(format!("{NAME}.dxil"));
    if modified(&made).is_some() && modified(&made) >= newest_in && modified(&p9_made) >= newest_in {
        return;
    }
    // Everything the plain folder holds, copied (the other programs are the same files).
    copy_tree(&plain, &out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    let compiler = dxc();
    let mut failed = Vec::new();
    // The plain folder's P9 builds of the program (copied above) lack the bake: the bake's copy is
    // built with the P9 defines too, over them, so LARP_P9_6D7FE774=1 keeps the bake in this folder.
    let none: &[&str] = &[];
    for (dir, size, defines) in [
        (out.clone(), 1_000_000u32, none),
        (out.join("heap-2097152"), 2_097_152u32, none),
        (out.join(P9_FOLDER), 1_000_000u32, &P9_DEFINES[..]),
        (out.join(P9_FOLDER).join("heap-2097152"), 2_097_152u32, &P9_DEFINES[..]),
    ] {
        if let Err(e) = std::fs::create_dir_all(&dir)
            .map_err(|e| e.to_string())
            .and_then(|()| compile(&compiler, &from, &dir.join(format!("{NAME}.dxil")), "cs_6_6", Some(size), "-O3", defines, None))
        {
            failed.push(e);
        }
    }
    if failed.is_empty() {
        // (what the layer looks for to know this folder holds the bake)
        let _ = std::fs::write(out.join("omm-bake.marker"), format!("{NAME}
"));
    }
    assert!(failed.is_empty(), "replacement shader with the micromap bake:\n{}", failed.join("\n"));
}

/// `from` copied into `to`, files newer or missing only.
fn copy_tree(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_tree(&entry.path(), &target)?;
        } else if modified(&target) < modified(&entry.path()) {
            std::fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}
