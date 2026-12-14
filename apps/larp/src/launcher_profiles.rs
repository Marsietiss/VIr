//! What a build is started with: the release's settings, built in, or for a test build the
//! literal settings of the Play script named after it. A script is read as text and never run.
use anyhow::{Context, Result, ensure};
use std::{
    collections::BTreeMap,
    fs,
    path::Path,
};
pub struct Profile {
    pub name: String,
    pub env: BTreeMap<String, String>,
    pub stream_budget: Option<String>,
    pub removed: Vec<String>,
}
fn text(p: &Path) -> Result<String> {
    Ok(fs::read_to_string(p)?
        .trim_start_matches('\u{feff}')
        .to_owned())
}
fn key(k: &str) -> bool {
    k.starts_with("LARP_")
        && k.bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}
fn path_value(root: &Path, p: &str) -> String {
    root.join(p)
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .to_owned()
}
fn relative(s: &str) -> bool {
    !s.is_empty()
        && !s.contains(':')
        && !s.starts_with(['\\', '/'])
        && !s.split(['\\', '/']).any(|s| s == ".." || s == ".")
}
/// The Play script named after a build's own folder: `vir-int1\vir.exe` has `Play-VIr-int1.cmd`.
fn own_script(rel: &str) -> Option<String> {
    let folder = rel.rsplit_once('\\')?.0.rsplit('\\').next()?;
    let prefix = folder.get(..4)?;
    prefix
        .eq_ignore_ascii_case("vir-")
        .then(|| format!("Play-VIr-{}.cmd", &folder[4..]))
}
/// The settings VIr 0.1.0 is played with, built in: a package needs no Play script. Taken on
/// 13 Dec 2026 from the two files the game was started with until then: the switches every start
/// got (`bin\launch-vir.ps1`) and those of `Play-VIr.cmd`, which come after and win. Three of
/// that script belong to one PC and are left out, as in the release package's own list
/// (`bin\vir-settings.env`): the worker count (LARP_PRELOAD_THREADS), one display's peak
/// brightness (LARP_HDR_MAX_NITS) and the frame-rate cap, which options.ini sets (left out there:
/// uncapped). One more is left out because it is the engine testing itself and no setting to play
/// with: LARP_CPU_HELP_PLANT, which reads memory as low for about two seconds some twenty seconds
/// after the start; while the game loads, that drops finished pipelines.
const RELEASE_BASE: &[(&str, &str)] = &[
    ("LARP_DS_TRIGGERS", "1"),
    ("LARP_PROMPTS", "auto"),
    ("LARP_TRAINER", "1"),
    ("LARP_WEATHER_FIX", "1"),
    ("LARP_WEATHER_PROGRESSION", "1"),
    ("LARP_F16_NATIVE", "1"),
    ("LARP_NATIVE_F8425D3C", "1"),
    ("LARP_NATIVE_34FB51B8", "1"),
    ("LARP_NATIVE_940C2635", "1"),
    ("LARP_NATIVE_2DC364DF", "1"),
    ("LARP_VODKA_A25ED0E3", "1"),
    ("LARP_VODKA_EAE3498E", "1"),
    ("LARP_VODKA_B1317A69", "1"),
    ("LARP_VODKA_F0C91B4D", "1"),
    ("LARP_TITLE_DENOISERS", "1"),
    ("LARP_DEFER_LISTS", "1"),
    ("LARP_MIPS_WAVE", "1"),
    ("LARP_MIP_PRECREATE", "1"),
    ("LARP_SENDPREP", "1"),
    ("LARP_KEEP_GRAPHICS_PIPELINES", "1"),
    ("LARP_KEEP_WORLD_LOAD", "1"),
    ("LARP_QUAD_PREWARM", "1"),
    ("LARP_FEED_DIRECT", "0"),
    ("LARP_HEAP_COALESCE", "0"),
    ("LARP_PLACE_MOVE", "1"),
    ("LARP_PLACE_GATE", "target"),
    ("LARP_PAGER_BACKOFF", "1"),
    ("LARP_HEAP_SHARDS", "8"),
    ("LARP_DETILE_THREADS", "4"),
    ("LARP_BCPACK_AVX2", "1"),
    ("LARP_ARENA_KEEP", "64"),
    ("LARP_STALL_WATCH", "1"),
    ("LARP_CPU_HELP", "1"),
    ("LARP_CPU_HELP_MS", "auto"),
];
/// `%~dp0` stands for the package folder, as in a Play script.
const RELEASE_SET: &[(&str, &str)] = &[
    ("LARP_HDR", "1"),
    ("LARP_RAM_KEEP_CAP", "8000"),
    ("LARP_RAM_KEEP_CAP_QUAD", "1"),
    ("LARP_RAM_PC_HEAP_MB", "16"),
    ("LARP_RAM_PC_SPARE", "0"),
    ("LARP_CPU_HELP_TEXTURES_LOW_MB", "512"),
    ("LARP_CPU_HELP_MEM_LOW_MB", "512"),
    ("LARP_STREAM_QUEUE", "1"),
    ("LARP_STREAM_NAME", "1"),
    ("LARP_STREAM_BACKOFF", "floor"),
    ("LARP_STREAM_FLOOR_MB", "1024"),
    ("LARP_STREAM_BOOST", "1"),
    ("LARP_STREAM_MEM", "1"),
    ("LARP_STREAM_TRIM", "1"),
    ("LARP_CPU_HELP", "1"),
    ("LARP_LOG_ASYNC", "1"),
    ("LARP_MESH_REPACK", "split"),
    ("LARP_MESH_REPACK_ONLY", "none"),
    ("LARP_MESH_REPACK_K1", "decl64"),
    ("LARP_MESH_LOOP", "1"),
    ("LARP_XLATE_LOADS", "dom"),
    ("LARP_NATIVE_8BBCBDA6", "0"),
    ("LARP_SHADER_REPLACE", "%~dp0bin\\shader-replace-merged"),
    ("LARP_ROOT_VIEWS", "0"),
    ("LARP_WARM_FIRST", "drawn"),
    ("LARP_WARM_MANIFEST_SETS", "1"),
    ("LARP_CACHE_KEY_RV", "1"),
    ("LARP_DIRECT_CBV", "1"),
    ("LARP_DIRECT_BUFFERS", "1"),
    ("LARP_RQ_5475", "1"),
    ("LARP_LOOP_EXIT", "1"),
    ("LARP_JOIN_EDGES", "1"),
    ("LARP_MIP_READ_UNLOCKED", "1"),
    ("LARP_CARD_DIRTY_FAST", "1"),
    ("LARP_HEAP_PASS_CLAIM", "0"),
    ("LARP_RT_LEVEL_BARRIER", "1"),
    ("LARP_FILL_BATCH", "1"),
    ("LARP_SAFECOPY_SMALL", "1"),
    ("LARP_CARD_HEAP_COPIES", "1"),
    ("LARP_ASYNC_COMPUTE", "1"),
    ("LARP_SUBRENDER_WORKERS", "5"),
    ("LARP_OVERLAP_PROBE", "0"),
    ("LARP_CARD_TIMES", "0"),
    ("LARP_CUT_SHIFT", "1"),
    ("LARP_CUT_SMEM", "1"),
    ("LARP_CUT_HALF", "1"),
    ("LARP_CUT_NORM", "1"),
    ("LARP_CUT_BFE", "1"),
    ("LARP_CUT_MASK", "1"),
    ("LARP_CUT_FAULT", "1"),
    ("LARP_CUT_MUL24", "1"),
    ("LARP_CUT_USHORT", "1"),
    ("LARP_CUT_CLASS", "1"),
    ("LARP_CUT_FENCE", "1"),
    ("LARP_CUT_BARRIERS", "1"),
    ("LARP_CUT_LICM", "1"),
    ("LARP_CUT_DECODE", "1"),
    ("LARP_CUT_SHADOW_LOADS", "1"),
    ("LARP_TARGETED_UAV", "1"),
    ("LARP_DRAW_LEAN", "1"),
    ("LARP_LIST7_DIRECT", "1"),
    ("LARP_BURST_LOGS", "1"),
    ("LARP_DIRTY_SPANS", "1"),
    ("LARP_SCRATCH_MIDDLE", "1"),
    ("LARP_MIP_TRIM_ONCE", "1"),
    ("LARP_READY_SCRATCH", "1"),
    ("LARP_COPY_PLAN_FUSED", "1"),
    ("LARP_WINDOW_CLAMP", "1"),
    ("LARP_RECT_INPUTS", "1"),
    ("LARP_LINEAR_BATCH", "1"),
    ("LARP_BITCODE_BYTES", "1"),
    ("LARP_DETILE_WORKERS", "1"),
    ("LARP_XMA_WORKERS", "1"),
    ("LARP_LIBDEFLATE", "1"),
    ("LARP_PIPELINE_FASTPATHS", "1"),
    ("LARP_DESC_SLOTS", "1"),
    ("LARP_VARIANT_NO_WAIT", "1"),
    ("LARP_NATIVE_AHEAD", "1"),
    ("LARP_NARROW_BARRIERS", "all"),
    ("LARP_COMPUTE_CHAIN", "1"),
    ("LARP_COMPUTE_CHAIN_TEX", "1"),
    ("LARP_SYNC_AFTER_COMPUTE", "1"),
];
/// The name of the built-in settings, as the launcher shows it.
pub const BUILT_IN: &str = "VIr 0.1.0 settings";
/// The shader cache of the built-in settings, in the package folder.
const RELEASE_CACHE: &str = "cache";

fn owned(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect()
}
/// The literal, common assignments made by launch-vir.ps1: only the initial defaults, not
/// user.ps1 code or comments.
fn literal_defaults(script: &str) -> Result<Vec<(String, String)>> {
    let head = script.split("$logs =").next().unwrap_or(script);
    let literal = regex::Regex::new(r"\$env:(LARP_[A-Z0-9_]+)\s*=\s*'([^'\r\n]*)'")?;
    let mut list = Vec::new();
    for l in head.lines() {
        let l = l.split('#').next().unwrap_or("");
        for m in literal.captures_iter(l) {
            list.push((m[1].to_owned(), m[2].to_owned()));
        }
    }
    Ok(list)
}
/// The build the package's own Play-VIr.cmd starts, as its path under bin: only that name is
/// read, to offer the build first in a package that has others beside it.
pub fn main_build(root: &Path) -> Option<String> {
    let script = text(&root.join("Play-VIr.cmd")).ok()?;
    // The line that starts the game, not the one that starts the frame capture for it.
    let exe = regex::Regex::new(r"(?im)-Exe\s+([^\s]+)\s+-Cache\s").ok()?;
    Some(exe.captures(&script)?[1].trim_matches('"').replace('/', "\\"))
}
/// What a build is started with. The built-in settings, unless a Play script named after the
/// build's folder lies in the package (`Play-VIr-int3.cmd` for `bin\vir-int3\vir.exe`): that is
/// a test build's override, read as text and never run. No other script is looked at, so a
/// package needs none, and a build never starts with the engine's bare defaults.
pub fn load(root: &Path, build: &Path) -> Result<Profile> {
    load_as(root, build, cfg!(feature = "launcher-dev"))
}
/// `dev`: whether a Play script named after the build is looked for at all. A release build
/// does not: it starts with the release's settings, whatever lies beside it.
fn load_as(root: &Path, build: &Path, dev: bool) -> Result<Profile> {
    let rel = build
        .strip_prefix(root.join("bin"))
        .context("Selected executable outside bin")?
        .to_string_lossy()
        .replace('/', "\\");
    let script = own_script(&rel)
        .filter(|_| dev)
        .map(|name| root.join(name))
        .filter(|p| p.is_file());
    if let Some(script) = script {
        let re =
            regex::Regex::new(r"(?im)-Exe\s+([^\s]+)\s+-Cache\s+([^\s]+)\s+-Set\s+([^\r\n]+)")?;
        let s = text(&script)?;
        let named = re
            .captures(&s)
            .filter(|c| c[1].trim_matches('"').eq_ignore_ascii_case(&rel));
        if let Some(c) = named {
            let cache = c[2].trim_matches('"');
            ensure!(relative(cache), "Unsafe cache path in play profile");
            // The common switches of the script's own launch-vir.ps1 when the package has it.
            let base = match text(&root.join("bin/launch-vir.ps1")) {
                Ok(base) => literal_defaults(&base)?,
                Err(_) => owned(RELEASE_BASE),
            };
            let set = c[3].trim().strip_suffix("%*").unwrap_or(c[3].trim()).trim();
            let mut pairs = Vec::new();
            for pair in set.split(',') {
                let (k, v) = pair.split_once('=').context("Malformed play switch")?;
                pairs.push((k.to_owned(), v.to_owned()));
            }
            let name = script
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            // launch-vir.ps1 caps at 60 where options.ini names no rate; the script's own
            // switches come after and win.
            return compose(root, name, base, cache, pairs, "60");
        }
    }
    // The release package has the list as a file, `bin\vir-settings.env`, which its Play.cmd
    // reads too: read from there, the two ways to start cannot drift apart. A package without
    // the file gets the list built in.
    if let Ok(file) = text(&root.join("bin/vir-settings.env")) {
        let listed = env_lines(&file).context("bin\\vir-settings.env")?;
        return compose(root, BUILT_IN.into(), listed, RELEASE_CACHE, Vec::new(), "uncap");
    }
    // A folder the package does not have is left out: the launcher's own choice stands then
    // (`shader-replace` beside the build or in bin).
    let set = owned(RELEASE_SET)
        .into_iter()
        .filter(|(_, v)| {
            v.strip_prefix("%~dp0")
                .is_none_or(|rest| root.join(rest).is_dir())
        })
        .collect();
    compose(
        root,
        BUILT_IN.into(),
        owned(RELEASE_BASE),
        RELEASE_CACHE,
        set,
        "uncap",
    )
}
/// `NAME=value` lines as the release's settings file has them: `#` or `;` starts a comment
/// line, nothing in a value is expanded or run.
fn env_lines(file: &str) -> Result<Vec<(String, String)>> {
    let mut list = Vec::new();
    for l in file.lines() {
        let l = l.trim();
        if l.is_empty() || l.starts_with(['#', ';']) {
            continue;
        }
        let (k, v) = l.split_once('=').context("A line that is not NAME=value")?;
        let k = k.trim().to_ascii_uppercase();
        ensure!(key(&k), "Not a setting's name: {k}");
        let v = v.trim().trim_matches('"').trim_matches('\'');
        ensure!(!v.contains('%'), "A variable in the value of {k}");
        if !v.is_empty() {
            list.push((k, v.to_owned()));
        }
    }
    Ok(list)
}
/// One profile from its parts, in the order the launch scripts apply them: the common switches,
/// options.ini (`frame`: the rate where it names none), the folders, the profile's own
/// switches, then the user's user.env.
fn compose(
    root: &Path,
    name: String,
    base: Vec<(String, String)>,
    cache: &str,
    set: Vec<(String, String)>,
    frame: &str,
) -> Result<Profile> {
    let mut env: BTreeMap<String, String> = base.into_iter().collect();
    let mut frame = frame.to_owned();
    let mut budget = None;
    if let Ok(opts) = text(&root.join("options.ini")) {
        for l in opts.lines() {
            let l = l.split(['#', ';']).next().unwrap_or("").trim();
            if let Some((k, v)) = l.split_once('=') {
                match k.trim() {
                    "frame_rate" => {
                        ensure!(
                            matches!(v.trim(), "30" | "40" | "60" | "uncap"),
                            "options.ini: frame_rate is 30, 40, 60 or uncap"
                        );
                        frame = v.trim().into();
                    }
                    "stream_budget" => {
                        let v = v.trim();
                        if v != "default" {
                            ensure!(
                                v.parse::<u32>().is_ok_and(|n| n > 0 && n <= 9_999_999),
                                "Invalid stream budget"
                            );
                            budget = Some(v.into());
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    env.insert("LARP_FRAME_RATE".into(), frame);
    for (k, v) in [
        ("LARP_CACHE_DIR", cache),
        ("LARP_DATA_DIR", "data"),
        // With the separator the Play script's Join-Path gives: the same text, not only the
        // same folder.
        ("LARP_DLSS_PATH", r"bin\dlss"),
        ("LARP_FSR_PATH", r"bin\fsr"),
    ] {
        env.insert(k.into(), path_value(root, v));
    }
    for (k, v) in set {
        ensure!(key(&k), "Invalid play switch: {k}");
        let value = if let Some(v) = v.strip_prefix("%~dp0") {
            ensure!(relative(v), "Unsafe profile path");
            path_value(root, v)
        } else {
            ensure!(!v.contains('%'), "Unsupported variable in play profile");
            v
        };
        env.insert(k, value);
    }
    let mut removed = Vec::new();
    if let Ok(overrides) = text(&root.join("user.env")) {
        for l in overrides.lines() {
            let l = l.trim();
            if l.starts_with(['#', ';']) {
                continue;
            }
            let Some((k, v)) = l.split_once('=') else {
                continue;
            };
            let k = k.trim().to_ascii_uppercase();
            if !key(&k) {
                continue;
            }
            let v = v.trim().trim_matches('"').trim_matches('\'');
            if v.is_empty() {
                env.remove(&k);
                removed.push(k);
            } else {
                env.insert(k, v.into());
            }
        }
    }
    ensure!(
        !root.join("user.ps1").is_file(),
        "This installation uses user.ps1; use its original Play script to preserve custom behavior."
    );
    Ok(Profile {
        name,
        env,
        stream_budget: budget,
        removed,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    #[test]
    fn a_build_has_a_script_of_its_own_name() {
        assert_eq!(own_script(r"vir-int1\vir.exe").as_deref(), Some("Play-VIr-int1.cmd"));
        assert_eq!(own_script(r"VIr-merged2\vir.exe").as_deref(), Some("Play-VIr-merged2.cmd"));
        assert_eq!(own_script(r"play-one5\larp.exe"), None);
        assert_eq!(own_script("vir.exe"), None);
    }
    fn package(build: &str) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("bin").join(build);
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        fs::write(&exe, b"").unwrap();
        (dir, exe)
    }
    #[test]
    fn a_package_without_scripts_starts_with_the_built_in_settings() {
        let (dir, exe) = package("vir.exe");
        let p = load(dir.path(), &exe).unwrap();
        assert_eq!(p.name, BUILT_IN);
        for (k, v) in [
            ("LARP_CARD_TIMES", "0"),
            ("LARP_OVERLAP_PROBE", "0"),
            ("LARP_VARIANT_NO_WAIT", "1"),
            ("LARP_NATIVE_AHEAD", "1"),
            ("LARP_NARROW_BARRIERS", "all"),
            ("LARP_COMPUTE_CHAIN", "1"),
            ("LARP_COMPUTE_CHAIN_TEX", "1"),
            ("LARP_SYNC_AFTER_COMPUTE", "1"),
            ("LARP_FRAME_RATE", "uncap"),
            ("LARP_STALL_WATCH", "1"),
        ] {
            assert_eq!(p.env.get(k).map(String::as_str), Some(v), "{k}");
        }
        assert!(p.env.len() > 100, "{}", p.env.len());
        // What belongs to one PC is no release setting.
        assert!(!p.env.contains_key("LARP_PRELOAD_THREADS"));
        assert!(!p.env.contains_key("LARP_HDR_MAX_NITS"));
        // Nor is the engine's test of itself: no switch that plants a fault is set.
        assert!(!p.env.keys().any(|k| k.contains("PLANT")), "{:?}", p.env.keys());
        // options.ini caps the frame rate; left out, the release runs uncapped.
        fs::write(dir.path().join("options.ini"), "; a comment\nframe_rate = 40\n").unwrap();
        assert_eq!(load(dir.path(), &exe).unwrap().env["LARP_FRAME_RATE"], "40");
        fs::write(dir.path().join("options.ini"), "frame_rate = 144\n").unwrap();
        assert!(load(dir.path(), &exe).is_err());
        fs::remove_file(dir.path().join("options.ini")).unwrap();
        assert!(p.env["LARP_CACHE_DIR"].ends_with(r"\cache"));
        // The replacement shaders' folder is named only when the package has it.
        assert!(!p.env.contains_key("LARP_SHADER_REPLACE"));
        fs::create_dir_all(dir.path().join("bin/shader-replace-merged")).unwrap();
        let p = load(dir.path(), &exe).unwrap();
        assert!(p.env["LARP_SHADER_REPLACE"].ends_with(r"bin\shader-replace-merged"));
    }
    #[test]
    fn the_packages_own_list_of_settings_is_what_is_started() {
        let (dir, exe) = package("vir.exe");
        fs::write(
            dir.path().join("bin/vir-settings.env"),
            "# the release's settings\r\nLARP_TRAINER=1\r\n\r\n; another comment\r\nLARP_NARROW_BARRIERS = all\r\n",
        )
        .unwrap();
        let p = load(dir.path(), &exe).unwrap();
        assert_eq!(p.name, BUILT_IN);
        assert_eq!(p.env["LARP_TRAINER"], "1");
        assert_eq!(p.env["LARP_NARROW_BARRIERS"], "all");
        assert_eq!(p.env["LARP_FRAME_RATE"], "uncap");
        assert!(p.env["LARP_CACHE_DIR"].ends_with(r"\cache"));
        // Only the file's settings and the folders: nothing of the list built in.
        assert!(!p.env.contains_key("LARP_NATIVE_AHEAD"));
        assert_eq!(p.env.len(), 2 + 1 + 4, "{:?}", p.env.keys());
        // user.env still wins; a line that is no setting is refused, not skipped.
        fs::write(dir.path().join("user.env"), "LARP_TRAINER=0\n").unwrap();
        assert_eq!(load(dir.path(), &exe).unwrap().env["LARP_TRAINER"], "0");
        fs::write(dir.path().join("bin/vir-settings.env"), "PATH=C:\\x\n").unwrap();
        assert!(load(dir.path(), &exe).is_err());
    }
    #[test]
    fn only_a_script_named_after_the_build_overrides() {
        let (dir, exe) = package("vir-x/vir.exe");
        let line = |cache: &str, set: &str| {
            format!("powershell -File launch-vir.ps1 -Log l -Exe vir-x\\vir.exe -Cache {cache} -Set {set} %*\r\n")
        };
        // Another script that starts this build is not its profile.
        let capture = "start \"\" /min powershell -File pm-start.ps1 -Exe vir.exe -Csv play.csv\r\n";
        fs::write(
            dir.path().join("Play-VIr.cmd"),
            format!("{capture}{}", line("cache-other", "LARP_CARD_TIMES=1")),
        )
        .unwrap();
        assert_eq!(load_as(dir.path(), &exe, true).unwrap().name, BUILT_IN);
        fs::write(dir.path().join("Play-VIr-x.cmd"), line("cache-x", "LARP_CARD_TIMES=1")).unwrap();
        let p = load_as(dir.path(), &exe, true).unwrap();
        assert_eq!(p.name, "Play-VIr-x.cmd");
        // A release build does not look at it.
        assert_eq!(load_as(dir.path(), &exe, false).unwrap().name, BUILT_IN);
        assert_eq!(p.env["LARP_CARD_TIMES"], "1");
        assert!(p.env["LARP_CACHE_DIR"].ends_with(r"\cache-x"));
        assert_eq!(main_build(dir.path()).as_deref(), Some(r"vir-x\vir.exe"));
        // user.env is the user's own and wins over both.
        fs::write(dir.path().join("user.env"), "LARP_CARD_TIMES=0\nLARP_TRAINER=\n").unwrap();
        let p = load_as(dir.path(), &exe, true).unwrap();
        assert_eq!(p.env["LARP_CARD_TIMES"], "0");
        assert!(!p.env.contains_key("LARP_TRAINER"));
        assert_eq!(p.removed, ["LARP_TRAINER"]);
    }
    #[test]
    fn rejects_traversal() {
        assert!(!relative("../foo"));
        assert!(!relative("C:\\foo"));
        assert!(relative("cache-rc4"));
    }
}
