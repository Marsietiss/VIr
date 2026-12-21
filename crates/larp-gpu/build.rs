//! Compiles D3D12 Memory Allocator and the layer's two C functions over it (`d3d12ma/`), for
//! `src/texheap.rs`. Only a Windows target has D3D12.
//!
//! LARP-CACHE-KEY-2: also sets `LARP_DESCRIPTION_CODE`, the digest of the code a host
//! pipeline's description (and so its blob's name) follows from, for the warm manifest's
//! identity (`src/pipeline/manifest.rs`) in place of the executable's hash: this crate and
//! the crates it builds on, the lock file, the toolchain, the shaders compiled into it, the
//! profile, target, flags and features. Not `apps/` nor the crates that build on this one.

use std::path::{Path, PathBuf};

#[path = "../larp-shader/src/key_text.rs"]
mod key_text;

/// The crates of this workspace this one builds on (with itself): their every file but
/// those under `tests/` and `target/`.
const CRATES: [&str; 6] = ["larp-gpu", "larp-shader", "larp-pipeline", "larp-core", "larp-formats", "larp-tracy"];
/// Files and folders of the workspace's root that go in too.
const ROOT: [&str; 6] = ["Cargo.lock", "Cargo.toml", "rust-toolchain.toml", "shaders/omm", "shaders/native", "shaders/replace/view_heap_layout.hlsli"];

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let name = entry.file_name();
            if name != "tests" && name != "target" {
                files(&path, out);
            }
        } else {
            out.push(path);
        }
    }
}

/// `LARP_DESCRIPTION_CODE`: each file by its path under the workspace (`/`-separated),
/// as `key_text` takes it when it is text (bytes as they are otherwise), then the build's
/// profile, target, flags and features.
fn description_code(root: &Path) -> String {
    let mut all = Vec::new();
    for name in CRATES {
        let dir = root.join("crates").join(name);
        println!("cargo:rerun-if-changed={}", dir.display());
        files(&dir, &mut all);
    }
    for name in ROOT {
        let path = root.join(name);
        println!("cargo:rerun-if-changed={}", path.display());
        if path.is_dir() {
            files(&path, &mut all);
        } else {
            all.push(path);
        }
    }
    let mut named: Vec<(String, PathBuf)> = all
        .into_iter()
        .map(|p| (p.strip_prefix(root).unwrap_or(&p).to_string_lossy().replace('\\', "/"), p))
        .collect();
    named.sort();/*dl{*/ named.retain(|(n, _)| defer_lists() || !(n == "crates/larp-gpu/src/list/thin.rs" || n.starts_with("crates/larp-gpu/src/list/thin/")));/*}dl*/
    let mut hash = blake3::Hasher::new();
    hash.update(b"LARP-CACHE-KEY-2 description code v1");
    for (name, path) in &named {
        let bytes = std::fs::read(path).unwrap_or_default();/*dl{*/ let bytes = if defer_lists() { bytes } else { off_text(bytes) };/*}dl*/
        let bytes = match String::from_utf8(bytes) {
            Ok(text) => key_text::key_text(&text).into_bytes(),
            Err(e) => e.into_bytes(),
        };
        hash.update(&(name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(&bytes);
    }
    let mut env: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| {
            k.starts_with("CARGO_FEATURE_")
                || matches!(k.as_str(), "PROFILE" | "OPT_LEVEL" | "DEBUG" | "TARGET" | "CARGO_ENCODED_RUSTFLAGS" | "CARGO_CFG_TARGET_FEATURE")
        })
        .collect();
    env.sort();
    for (k, v) in &env {
        hash.update(&(k.len() as u64).to_le_bytes());
        hash.update(k.as_bytes());
        hash.update(&(v.len() as u64).to_le_bytes());
        hash.update(v.as_bytes());
    }
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    hash.finalize().to_hex().to_string()
}

fn main() {
    let here = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let root = here.join("..").join("..");
    println!("cargo:rustc-env=LARP_DESCRIPTION_CODE={}", description_code(&root));
    println!("cargo:rerun-if-changed=d3d12ma");
    // The directory line covers files added or removed; these name the files
    // compiled below and the header both of them include, so an edit of one
    // reruns the build even where a directory timestamp would not.
    println!("cargo:rerun-if-changed=d3d12ma/D3D12MemAlloc.cpp");
    println!("cargo:rerun-if-changed=d3d12ma/D3D12MemAlloc.h");
    println!("cargo:rerun-if-changed=d3d12ma/shim.cpp");
    natives(&root);
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .include("d3d12ma")
        .file("d3d12ma/D3D12MemAlloc.cpp")
        .file("d3d12ma/shim.cpp")
        .warnings(false);
    // The shim catches what its counts throw (`d3d12ma/shim.cpp`); without
    // `/EHsc` MSVC catches it but runs no destructor on the way, so a lock
    // taken by a guard stays taken. GCC and Clang unwind by default.
    if build.get_compiler().is_like_msvc() {
        build.flag("/EHsc");
    }
    // The tests' helpers (`test-shim`: on for this crate's tests only, see Cargo.toml).
    if std::env::var_os("CARGO_FEATURE_TEST_SHIM").is_some() {
        build.file("d3d12ma/test_shim.cpp");
    }
    build.compile("larp_d3d12ma");
}
/// DC-NATIVE-1: the native compute programs (`shaders/native/<hash>.compute.hlsl`, `src/native.rs`),
/// each variant compiled for both view heap sizes into `OUT_DIR/native/`, and
/// `OUT_DIR/native_programs.rs`: a table of (hash, variant, heap size, DXIL) the layer includes.
/// A target without D3D12 gets an empty table.
fn natives(root: &Path) {
    const VARIANTS: [(&str, &[&str]); 7] = [
        ("fused", &[]),
        ("exact", &["NATIVE_EXACT"]),
        ("check", &["NATIVE_CHECK"]),
        ("check-exact", &["NATIVE_CHECK", "NATIVE_EXACT"]),
        // (`check-bits`: the fused results, through `compare-exact`.)
        ("check-bits", &["NATIVE_CHECK"]),
        // The tolerances: native.rs FUSED_TOL_ULP and 0.
        ("compare", &["NATIVE_COMPARE", "NATIVE_TOL=8u"]),
        ("compare-exact", &["NATIVE_COMPARE", "NATIVE_TOL=0u"]),
    ];
    // DC-NATIVE-2 texel programs (`// native: texel-check`): their check variant compares against
    // the translation's texels in place (native_check.hlsli), so there is no compare variant.
    const TEXEL_VARIANTS: [(&str, &[&str]); 5] = [
        ("fused", &[]),
        ("exact", &["NATIVE_EXACT"]),
        ("check", &["NATIVE_CHECK"]),
        ("check-exact", &["NATIVE_CHECK", "NATIVE_EXACT"]),
        ("check-bits", &["NATIVE_CHECK", "NATIVE_BITS"]),
    ];
    const HEAPS: [u32; 2] = [1_000_000, 2_097_152];
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    let table = out.join("native_programs.rs");
    let src = root.join("shaders").join("native");
    println!("cargo:rerun-if-changed={}", src.display());
    println!("cargo:rerun-if-env-changed=DXC");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        std::fs::write(&table, "pub(crate) static PROGRAMS: &[(&str, &str, u32, &[u8])] = &[];\n").expect("native table");
        return;
    }
    let dxc = native_dxc();
    let dir = out.join("native");
    std::fs::create_dir_all(&dir).expect("OUT_DIR/native");
    let mut names: Vec<PathBuf> = std::fs::read_dir(&src)
        .map(|d| d.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "hlsl")).collect())
        .unwrap_or_default();
    names.sort();
    let mut text = String::from("pub(crate) static PROGRAMS: &[(&str, &str, u32, &[u8])] = &[\n");
    for path in &names {
        println!("cargo:rerun-if-changed={}", path.display());
        let stem = path.file_stem().and_then(|s| s.to_str()).expect("a native source's name");
        let (hash, stage) = stem.split_once('.').expect("<hash>.compute.hlsl");
        // DC-NATIVE-3: pixel and mesh programs too (src/native.rs `GRAPHICS`): the fused and exact variants only
        // (a graphics stage has no check mode), compiled for their stage's target.
        let target = match stage {
            "compute" => "cs_6_6",
            "pixel" => "ps_6_6",
            "mesh" => "ms_6_6",
            _ => "",
        };
        assert!(!target.is_empty() && hash.len() == 16, "{}: native programs are <16 hex>.<compute|pixel|mesh>.hlsl", path.display());
        let src_text = std::fs::read_to_string(path).unwrap_or_default();
        const GRAPHICS_VARIANTS: [(&str, &[&str]); 2] = [("fused", &[]), ("exact", &["NATIVE_EXACT"])];
        let variants: &[(&str, &[&str])] = if stage != "compute" {
            &GRAPHICS_VARIANTS
        } else if src_text.contains("// native: texel-check") {
            &TEXEL_VARIANTS
        } else {
            &VARIANTS
        };
        // DC-NATIVE-3 (`// native: prepass`): a one-thread variant that fills the program's constant
        // region before its `1` / `check` variants run (src/native.rs `konst_region`).
        let prepass: &[(&str, &[&str])] =
            if stage == "compute" && src_text.contains("// native: prepass") { &[("prepass", &["NATIVE_PREPASS"])] } else { &[] };
        // RT-CYCLE (`// native: history`): the probe resolve's diagnostic (native_history.hlsli).
        let history: &[(&str, &[&str])] = if src_text.contains("// native: history") { &[("history", &["NATIVE_HISTORY"])] } else { &[] };
        // PROGRAMS-1 (`// native: root-views`): the form for a translation under LARP_ROOT_VIEWS=1 and
        // LARP_LEGACY_MUL_FAST=3 (src/native.rs `ROOTED`), and its check with no tolerance.
        let rooted: &[(&str, &[&str])] = if src_text.contains("// native: root-views") {
            &[
                ("root", &["NATIVE_ROOT", "NATIVE_FAST_MUL"]),
                ("root-check", &["NATIVE_ROOT", "NATIVE_FAST_MUL", "NATIVE_CHECK", "NATIVE_BITS"]),
            ]
        } else {
            &[]
        };
        // DC-NATIVE-3 (`// native: all-gis`): every variant -Gis. Code generated from the translation's
        // DXIL keeps the translation's arithmetic only with every operation precise (LARP-SHADER-1:
        // without -Gis ~500 texels of 915ed81e differ).
        let all_gis = src_text.contains("// native: all-gis");
        // `// native: exact-gis`: the exact variants compile with every operation precise (-Gis),
        // the zero-optimization control; the fused variants keep -O3 (the 915ed81e lesson: precise
        // cost speed). -Gis does not split a `mad`: the driver fuses an FMad marked precise (EXACT-PORTS, measured).
        let exact_gis = src_text.contains("// native: exact-gis");
        for &(variant, defines) in variants.iter().chain(prepass).chain(history).chain(rooted) {
            for heap in HEAPS {
                let to = dir.join(format!("{hash}-{variant}-{heap}.dxil"));
                let mut command = std::process::Command::new(&dxc);
                command.args(["-nologo", "-T", target, "-E", "main", "-HV", "2021", "-enable-16bit-types", "-O3", "-Qstrip_reflect", "-Qstrip_debug"]);
                if all_gis || (exact_gis && defines.contains(&"NATIVE_EXACT")) {
                    command.arg("-Gis");
                }
                command.arg(format!("-DLARP_VIEW_HEAP_SIZE={heap}u"));
                for d in defines {
                    command.arg(format!("-D{d}"));
                }
                let run = command.arg(path).arg("-Fo").arg(&to).output().unwrap_or_else(|e| panic!("dxc ({}) did not start: {e}; name it in DXC", dxc.display()));
                assert!(run.status.success(), "{} ({variant}, {heap}):\n{}", path.display(), String::from_utf8_lossy(&run.stderr));
                text.push_str(&format!("    ({hash:?}, {variant:?}, {heap}, include_bytes!({:?})),\n", to.display().to_string()));
            }
        }
    }
    text.push_str("];\n");
    std::fs::write(&table, text).expect("native table");
}

/// dxc: `DXC`, else the newest of the Windows Kits, else `dxc` on the path (as `apps/larp/build.rs`).
fn native_dxc() -> PathBuf {
    if let Some(d) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return d.into();
    }
    let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
        .into_iter()
        .flatten()
        .flatten()
        .map(|v| v.path().join("x64").join("dxc.exe"))
        .filter(|p| p.is_file())
        .collect();
    found.sort();
    found.pop().unwrap_or_else(|| "dxc".into())
}
// dl{
/// `LARP_DEFER_LISTS` (upstream #3863) is compiled in (`--features defer-lists`).
fn defer_lists() -> bool {
    std::env::var_os("CARGO_FEATURE_DEFER_LISTS").is_some()
}

/// Without `defer-lists`, the text the build compiles: the port's parts taken out, so the
/// digest is that of the code before the port (and a warm manifest made by it stays warm).
/// The port lies only in `/*dl{*/ .. /*}dl*/` within a line and in whole lines from one that
/// is `// dl{` or `# dl{` through `// }dl` or `# }dl`; `list::thin` is left out by name.
fn off_text(bytes: Vec<u8>) -> Vec<u8> {
    let text = match String::from_utf8(bytes) {
        Ok(text) => text,
        // Not text: as the digest takes it otherwise.
        Err(e) => return e.into_bytes(),
    };
    let (open, close) = (concat!("/*", "dl{*/"), concat!("/*}", "dl*/"));
    let mut out = String::with_capacity(text.len());
    let mut skipping = false;
    for line in text.split_inclusive('\n') {
        let bare = line.trim();
        if !skipping && (bare == "// dl{" || bare == "# dl{") {
            skipping = true;
            continue;
        }
        if skipping {
            skipping = !(bare == "// }dl" || bare == "# }dl");
            continue;
        }
        let mut rest = line;
        while let Some(a) = rest.find(open) {
            out.push_str(&rest[..a]);
            let after = &rest[a + open.len()..];
            rest = after.find(close).map_or("", |b| &after[b + close.len()..]);
        }
        out.push_str(rest);
    }
    out.into_bytes()
}
// }dl
