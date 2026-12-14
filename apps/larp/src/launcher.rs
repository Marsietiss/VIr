//! Native VIr front end. Compiled into the engine with native-launcher.
//! The game runs in a child instance of the selected engine, not inside the
//! GUI's graphics context. Both use the same validated F10 settings file.
use crate::{
    launcher_bench as bench, launcher_mods as mods,
    launcher_profiles as profiles, launcher_report as report, launcher_report_view as report_view,
};
#[cfg(feature = "launcher-mods")]
use crate::launcher_catalog as catalog;
use anyhow::{Context, Result, bail};
use eframe::egui::{self, Color32, RichText};
use larp_game::settings::{Page, SETTINGS, Setting, When};
use larp_hle::settings::{launcher_file, recommend};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::Write,
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::mpsc::{self, Receiver, Sender},
    time::{Duration, Instant, SystemTime},
};

pub(crate) const ACCENT: Color32 = Color32::from_rgb(172, 145, 245);
pub(crate) const BG: Color32 = Color32::from_rgb(18, 17, 24);
pub(crate) const PANEL: Color32 = Color32::from_rgb(27, 25, 35);
pub(crate) const RAIL: Color32 = Color32::from_rgb(23, 21, 30);
pub(crate) const BORDER: Color32 = Color32::from_rgb(52, 48, 63);
pub(crate) const MUTED: Color32 = Color32::from_rgb(161, 155, 174);
pub(crate) const PRIMARY: Color32 = Color32::from_rgb(140, 104, 223);
pub(crate) const HOVER: Color32 = Color32::from_rgb(39, 35, 50);
pub(crate) const ERROR: Color32 = Color32::from_rgb(240, 128, 128);
pub(crate) const WARN: Color32 = Color32::from_rgb(230, 180, 100);
pub(crate) const TEXT: Color32 = Color32::from_rgb(240, 237, 245);
/// Pages stop growing here on a wide screen, so a setting's name and its control, or a card's
/// text and its buttons, stay within one glance.
const CONTENT_MAX: f32 = 1320.;
const NO_WINDOW: u32 = 0x0800_0000;
/// What only a development package has use for (a test build's own Play script as its settings,
/// test and benchmark builds in the list, the folders of one experiment): build feature
/// `launcher-dev`, not in a release build.
const DEV: bool = cfg!(feature = "launcher-dev");
/// The pages in the bar at the top. Mods installs programs from other people's sites: the page
/// and everything behind it is in the build only with the feature `launcher-mods`.
#[cfg(feature = "launcher-mods")]
const TABS: &[&str] = &["Library", "Settings", "Mods", "Run history"];
#[cfg(not(feature = "launcher-mods"))]
const TABS: &[&str] = &["Library", "Settings", "Run history"];
/// The release this launcher belongs to, as it is shown.
const VERSION: &str = "0.1.0";

/// The Console choice of the Library.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Console {
    /// What the game's own settings menu says, Series X when it says nothing: no `--console`
    /// is passed.
    Menu,
    SeriesX,
    SeriesS,
}
impl Console {
    fn label(self) -> &'static str {
        match self {
            Self::Menu => "As in the game's settings",
            Self::SeriesX => "Series X",
            Self::SeriesS => "Series S",
        }
    }
}
type Values = BTreeMap<String, String>;

const PRESETS: [(&str, &str, &str, &str); 5] = [
    ("Ultra low", "ultra performance", "2 levels down", "0.5"),
    ("Low", "performance", "1 level down", "0.4"),
    ("Medium", "balanced", "full", "0.3"),
    ("High", "quality", "full", "0.2"),
    ("Ultra", "native", "full", "off"),
];

fn preset_values(index: usize, rr: bool) -> Values {
    let (_, scale, texture, sharpen) = PRESETS[index];
    [
        ("upscaler_mode", scale),
        ("texture_detail", texture),
        ("upscaler_sharpening", sharpen),
        (
            "ray_reconstruction",
            if rr && index >= 3 { "on" } else { "off" },
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.into(), v.into()))
    .collect()
}

fn stage_setting(saved: &Values, dirty: &mut Values, key: String, value: String) {
    if saved.get(&key).map(String::as_str).unwrap_or("default") == value {
        dirty.remove(&key);
    } else {
        dirty.insert(key, value);
    }
}

fn stage_preset(saved: &Values, dirty: &mut Values, index: usize, rr: bool) {
    for (key, value) in preset_values(index, rr) {
        stage_setting(saved, dirty, key, value);
    }
}

/// A setting's value as the launcher shows it: the file's words are lower case and short.
fn label_value(key: &str, v: &str) -> String {
    if key == "language" {
        let name = match v {
            "en" => "English",
            "de" => "German",
            "es" => "Spanish",
            "fr" => "French",
            "it" => "Italian",
            "pl" => "Polish",
            "pt-BR" => "Portuguese (Brazil)",
            "ru" => "Russian",
            "tr" => "Turkish",
            "zh-CN" => "Chinese (Simplified)",
            "zh-TW" => "Chinese (Traditional)",
            _ => "",
        };
        if !name.is_empty() {
            return name.into();
        }
    }
    match v {
        "default" => return "Automatic".into(),
        "dlss" => return "DLSS".into(),
        "fsr" => return "FSR".into(),
        "mvfg" => return "MVFG".into(),
        "dittosr" | "ditto" => return "DittoSR".into(),
        _ => {}
    }
    let mut chars = v.chars();
    match chars.next() {
        Some(c) => c.to_uppercase().collect::<String>() + chars.as_str(),
        None => "Automatic".into(),
    }
}

#[derive(Clone)]
struct Build {
    path: PathBuf,
    label: String,
    modified: SystemTime,
    rr_model: bool,
}

/// One log of the run history, with what its row shows (read once, not at every frame).
#[derive(Clone)]
struct Run {
    path: PathBuf,
    modified: Option<SystemTime>,
    bytes: u64,
}

/// The time alone for today, with the day before it otherwise.
fn short_time(time: SystemTime) -> String {
    let time = chrono::DateTime::<chrono::Local>::from(time);
    let format = if time.date_naive() == chrono::Local::now().date_naive() {
        "%H:%M"
    } else {
        "%d %b, %H:%M"
    };
    time.format(format).to_string()
}

fn size_text(bytes: u64) -> String {
    match bytes {
        0..1024 => format!("{bytes} B"),
        1024..1_048_576 => format!("{:.0} KB", bytes as f64 / 1024.),
        _ => format!("{:.1} MB", bytes as f64 / 1_048_576.),
    }
}

fn timestamp(time: SystemTime) -> String {
    chrono::DateTime::<chrono::Local>::from(time)
        .format("%d %b %Y, %H:%M")
        .to_string()
}

fn builds(root: &Path) -> Vec<Build> {
    builds_of(root, DEV)
}
/// The game versions under bin, the newest first. `dev`: with the builds made to find a fault,
/// to measure or to try something, which a release does not list.
fn builds_of(root: &Path, dev: bool) -> Vec<Build> {
    let bin = root.join("bin");
    let mut found = Vec::new();
    for entry in walkdir::WalkDir::new(&bin)
        .max_depth(5)
        .into_iter()
        .filter_entry(|e| {
            if e.depth() == 0 || !e.file_type().is_dir() {
                return true;
            }
            let name = e.file_name().to_string_lossy().to_ascii_lowercase();
            !["mods", "d3d12", "dlss", "fsr", "streamline", "dittosr"].contains(&name.as_str())
                && ![
                    "vir-mods-",
                    "vir-sixm-",
                    "vir-native-launcher",
                    ".vir-",
                    "cache",
                    "shader-replace",
                ]
                .iter()
                .any(|p| name.starts_with(p))
        })
        .flatten()
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if !(name.starts_with("larp") || name.starts_with("vir")) || !name.ends_with(".exe") {
            continue;
        }
        if !dev
            && entry.path().strip_prefix(&bin).is_ok_and(|p| {
                let name = p.to_string_lossy().to_ascii_lowercase();
                ["bisect", "bench", "test"].iter().any(|word| name.contains(word))
            })
        {
            continue;
        }
        if let Some(modified) = entry.metadata().ok().and_then(|m| m.modified().ok()) {
            found.push(Build {
                path: entry.path().to_owned(),
                rr_model: bin.join("dlss/nvngx_dlssd.dll").is_file()
                    || entry.path().parent().is_some_and(|p| {
                        p.join("dlss/nvngx_dlssd.dll").is_file()
                            || p.join("nvngx_dlssd.dll").is_file()
                    }),
                label: entry
                    .path()
                    .strip_prefix(&bin)
                    .unwrap_or(entry.path())
                    .display()
                    .to_string(),
                modified,
            });
        }
    }
    found.sort_by(|a, b| b.modified.cmp(&a.modified).then(a.label.cmp(&b.label)));
    found
}

/// `canonicalize` gives `\\?\C:\...`. The game gets the plain form, as from the Play scripts:
/// its folder, `LARP_DATA_DIR` and the remembered installation are then the same text.
fn plain(path: PathBuf) -> PathBuf {
    match path.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        Some(rest) if !rest.starts_with(r"UNC\") => PathBuf::from(rest),
        _ => path,
    }
}
/// A VIr folder: it has `bin` with the program in it, at most one folder down.
fn valid_root(path: &Path) -> bool {
    let engine = |dir: &Path| {
        fs::read_dir(dir).into_iter().flatten().flatten().any(|e| {
            let name = e.file_name().to_string_lossy().to_ascii_lowercase();
            (name.starts_with("vir") || name.starts_with("larp"))
                && name.ends_with(".exe")
                && e.path().is_file()
        })
    };
    let bin = path.join("bin");
    engine(&bin)
        || fs::read_dir(&bin)
            .into_iter()
            .flatten()
            .flatten()
            .any(|e| e.path().is_dir() && engine(&e.path()))
}
fn root_preference() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .map(|p| p.join("VIr").join("installation.txt"))
}
fn remember_root(root: &Path) {
    if let Some(path) = root_preference() {
        if let Some(parent) = path.parent() {
            if fs::create_dir_all(parent).is_ok() {
                let _ = fs::write(&path, root.display().to_string());
            }
        }
    }
}
fn find_root() -> Option<PathBuf> {
    let saved = root_preference()
        .and_then(|p| fs::read_to_string(p).ok())
        .map(|s| PathBuf::from(s.trim()));
    std::env::current_dir()
        .ok()
        .into_iter()
        .chain(std::env::current_exe().ok().into_iter().flat_map(|p| {
            p.ancestors()
                .skip(1)
                .map(Path::to_owned)
                .collect::<Vec<_>>()
        }))
        .chain(saved)
        .find(|p| valid_root(p))
}

/// The game's folder as the package notes it: the first line of game-dir.txt.
fn game_dir(root: &Path) -> Result<PathBuf> {
    let text = fs::read_to_string(root.join("game-dir.txt"))
        .context("The game folder has not been chosen yet.")?;
    let dir = PathBuf::from(
        text.lines()
            .next()
            .unwrap_or("")
            .trim()
            .trim_start_matches('\u{feff}')
            .trim_matches('"'),
    );
    Ok(if dir.is_absolute() {
        dir
    } else {
        root.join(dir)
    })
}
/// What is wrong with a game folder, in words for the person who chose it; `None` when the game
/// is there.
fn game_problem(dir: &Path) -> Option<String> {
    if dir.as_os_str().is_empty() || !dir.is_dir() {
        return Some(format!("There is no folder {}.", dir.display()));
    }
    for (file, what) in [
        ("game_scarlett_master.exe", "the game's program"),
        ("MicrosoftGame.config", "the game's description"),
    ] {
        if !dir.join(file).is_file() {
            return Some(format!(
                "{} has no {file} ({what}): choose the folder of the game itself, complete.",
                dir.display()
            ));
        }
    }
    None
}
/// Why the launcher has to ask for the game folder; `None` when the package knows it.
fn game_setup_reason(root: &Path) -> Option<String> {
    match game_dir(root) {
        Err(_) => Some("VIr runs your own copy of the game and does not know yet where it is.".into()),
        Ok(dir) => game_problem(&dir)
            .map(|_| format!("The game is no longer in {}.", dir.display())),
    }
}
/// Notes the game folder in the package, as configure.cmd does: one line in game-dir.txt, UTF-8
/// with the mark at its start that tells the start script's PowerShell so (without it a folder
/// name with letters outside ASCII would be read wrongly there).
fn set_game_folder(root: &Path, dir: &Path) -> Result<()> {
    if let Some(problem) = game_problem(dir) {
        bail!(problem);
    }
    let dir = plain(dir.canonicalize()?);
    fs::write(root.join("game-dir.txt"), format!("\u{feff}{}\r\n", dir.display()))
        .with_context(|| format!("Could not write game-dir.txt in {}", root.display()))
}

fn game_paths(root: &Path) -> Result<(PathBuf, PathBuf)> {
    let dir = game_dir(root)?;
    if let Some(problem) = game_problem(&dir) {
        bail!(problem);
    }
    let title = dir.join("game_scarlett_master.exe");
    let manifest =
        fs::read_to_string(dir.join("MicrosoftGame.config")).context("Missing title manifest")?;
    let id = larp_hle::runtime::Title::from_manifest(&manifest).id;
    let settings = root
        .join("data")
        .join(format!("{id:08X}"))
        .join("settings.ini");
    Ok((title, settings))
}

/// The name of the mark a launcher holds while it runs: a named mutex with its process id in
/// it. The launcher and the game can have one file name (`VIr.exe` beside `bin\vir.exe` are both
/// "vir.exe" to Windows), so whoever looks for a running game asks for this mark, not for the
/// name. From a script: `[Threading.Mutex]::TryOpenExisting("Local\VIr-Launcher-<process id>", ...)`.
fn launcher_mark(pid: u32) -> Vec<u16> {
    format!("Local\\VIr-Launcher-{pid}")
        .encode_utf16()
        .chain([0])
        .collect()
}
/// Holds this process's mark until it ends: Windows drops it with the process.
fn mark_launcher() {
    use windows_sys::Win32::System::Threading::CreateMutexW;
    unsafe { CreateMutexW(std::ptr::null(), 0, launcher_mark(std::process::id()).as_ptr()) };
}
/// Whether the process `pid` runs and is a launcher window: it holds the mark.
fn is_launcher(pid: u32) -> bool {
    use windows_sys::Win32::{Foundation::CloseHandle, System::Threading::OpenMutexW};
    const SYNCHRONIZE: u32 = 0x0010_0000;
    let handle = unsafe { OpenMutexW(SYNCHRONIZE, 0, launcher_mark(pid).as_ptr()) };
    if handle.is_null() {
        return false;
    }
    unsafe { CloseHandle(handle) };
    true
}

/// A running program, as the check for a running game sees it.
struct Running {
    name: String,
    pid: u32,
}
fn running() -> Result<Vec<Running>> {
    let output = Command::new("tasklist")
        .args(["/FO", "CSV", "/NH"])
        .creation_flags(NO_WINDOW)
        .output()?;
    if !output.status.success() {
        bail!("Could not check running games.");
    }
    Ok(String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| {
            let mut fields = line.trim_matches('"').split("\",\"");
            Some(Running {
                name: fields.next()?.to_owned(),
                pid: fields.next()?.parse().ok()?,
            })
        })
        .collect())
}
/// The first of `all` that is a game: a program with a game's file name that is not this
/// process (`own`) and not a launcher. A launcher is known by its mark (`launcher`), since its
/// file can be named as the game's is; test copies named `VIr-Launcher*.exe` by their name too.
/// Nothing that only builds counts.
fn game_among(all: &[Running], own: u32, launcher: impl Fn(u32) -> bool) -> Option<&Running> {
    all.iter().find(|p| {
        let image = p.name.to_ascii_lowercase();
        p.pid != own
            && !image.starts_with("vir-launcher")
            && (image.starts_with("larp")
                || image.starts_with("victory")
                || image.starts_with("vir")
                || image == "sixm-server.exe"
                || image == "game_scarlett_master.exe")
            && !launcher(p.pid)
    })
}
/// The first running program that counts as a game, as "name (process id)".
fn active_engine() -> Result<Option<String>> {
    Ok(game_among(&running()?, std::process::id(), is_launcher)
        .map(|p| format!("{} (process {})", p.name, p.pid)))
}

struct GameLock {
    paths: Vec<PathBuf>,
    token: String,
}
impl GameLock {
    fn acquire(root: &Path) -> Result<Self> {
        let supervisor = std::env::var_os("VIR_WORK_DIR")
            .map(PathBuf::from)
            .map(|p| p.join("play-coolfox"));
        let mut paths = Vec::new();
        // The development PC's own lock and its hold for builds: not in a release build.
        if let Some(dir) = supervisor.filter(|p| DEV && p.is_dir()) {
            paths.push(dir.join("GAME-LOCK"));
        }
        paths.push(root.join(".vir-game-lock"));
        if DEV
            && paths
                .iter()
                .any(|p| p.with_file_name("BUILD-HOLD").exists())
        {
            bail!("A build holds this PC (BUILD-HOLD). Try again when it has ended.");
        }
        if let Some(image) = active_engine()? {
            bail!("{image} is running: close the game first.");
        }
        let mut guard = Self {
            paths: Vec::new(),
            token: format!(
                "VIr launcher {} {}",
                std::process::id(),
                chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
            ),
        };
        for path in paths {
            let mut file = claim(&path)?;
            if let Err(e) = file.write_all(guard.token.as_bytes()) {
                drop(file);
                let _ = fs::remove_file(&path);
                return Err(e.into());
            }
            guard.paths.push(path);
        }
        if DEV
            && guard
                .paths
                .iter()
                .any(|p| p.with_file_name("BUILD-HOLD").exists())
        {
            bail!("A build took this PC (BUILD-HOLD) while the game was being started.");
        }
        if let Some(image) = active_engine()? {
            bail!("{image} started while the game was being started.");
        }
        Ok(guard)
    }
}
/// The process id in a lock a launcher wrote: `VIr launcher <process id> <time>`.
fn lock_owner(text: &str) -> Option<u32> {
    text.strip_prefix("VIr launcher ")?
        .split(' ')
        .next()?
        .parse()
        .ok()
}
/// Makes the lock file. One that a launcher left behind when it ended without cleaning up (a
/// crash, a power cut) names a process that is gone, or one that is no launcher (Windows gives a
/// process id out again, and the game can carry the launcher's file name): it is nobody's, and is
/// taken over.
fn claim(path: &Path) -> Result<File> {
    let new = || OpenOptions::new().write(true).create_new(true).open(path);
    match new() {
        Ok(file) => Ok(file),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let owner = fs::read_to_string(path).unwrap_or_default();
            match lock_owner(&owner) {
                Some(pid) if !is_launcher(pid) => {
                    fs::remove_file(path)?;
                    Ok(new()?)
                }
                Some(pid) => bail!(
                    "A VIr launcher (process {pid}) is starting or running a game. If none is, delete {}.",
                    path.display()
                ),
                None => bail!(
                    "Another game session holds {}. If no game is running, delete that file.",
                    path.display()
                ),
            }
        }
        Err(e) => Err(e).with_context(|| format!("Could not write {}", path.display())),
    }
}
impl Drop for GameLock {
    fn drop(&mut self) {
        for path in self.paths.iter().rev() {
            if fs::read_to_string(path).is_ok_and(|s| s == self.token) {
                let _ = fs::remove_file(path);
            }
        }
    }
}

fn data_for(root: &Path, build: &Path, sixm: bool) -> PathBuf {
    if sixm {
        return root.join("sixm-local/data");
    }
    if let Some(folder) = build
        .parent()
        .and_then(Path::file_name)
        .and_then(|n| n.to_str())
    {
        if DEV && folder.starts_with("vfrcp-") {
            return root.join(format!("data-{folder}"));
        }
    }
    root.join("data")
}
fn settings_for(root: &Path, build: &Path, sixm: bool) -> Result<PathBuf> {
    let (_, normal) = game_paths(root)?;
    let relative = normal.strip_prefix(root.join("data"))?;
    Ok(data_for(root, build, sixm).join(relative))
}
fn seed_data(root: &Path, dest: &Path) -> Result<()> {
    if dest.exists() || dest == root.join("data") {
        return Ok(());
    }
    if dest == root.join("sixm-local/data") {
        mods::multiplayer_data(root)?;
        return Ok(());
    }
    let parent = dest.parent().context("Missing data parent")?;
    fs::create_dir_all(parent)?;
    let temp = tempfile::Builder::new()
        .prefix(".vir-data-")
        .tempdir_in(parent)?;
    let staged = temp.path().join("data");
    if root.join("data").is_dir() {
        mods::copy_tree(&root.join("data"), &staged)?;
    } else {
        fs::create_dir(&staged)?;
    }
    fs::rename(staged, dest)?;
    Ok(())
}

enum Event {
    Hardware(String, bool),
    End(Result<()>),
    Running(PathBuf),
    Progress(String),
    #[cfg(feature = "launcher-mods")]
    ModsDone(Result<String>),
    #[cfg(feature = "launcher-mods")]
    CatalogLoaded(PathBuf, catalog::Catalog),
    Loaded(Result<Installation>),
    /// A run's report was read: the log it is of, and what came of it.
    Report(PathBuf, Result<report::Report, String>),
}
struct Installation {
    root: PathBuf,
    builds: Vec<Build>,
    selected: usize,
    settings: PathBuf,
    values: Values,
    installed: Vec<mods::Installed>,
    local: Vec<PathBuf>,
    cached: BTreeMap<String, Vec<String>>,
    logs: Vec<Run>,
    last_bench: Option<bench::Report>,
    profile: ProfileNote,
}

/// What the Library says about how the selected version starts.
#[derive(Clone, Default)]
struct ProfileNote {
    /// The settings the launch settings set by a switch, which wins over the settings file: the
    /// setting's key, with the switch and its value.
    fixed: BTreeMap<&'static str, (&'static str, String)>,
    text: String,
    warn: bool,
}
fn profile_note(root: &Path, build: &Path) -> ProfileNote {
    match profiles::load(root, build) {
        Ok(p) => ProfileNote {
            fixed: SETTINGS
                .iter()
                .filter_map(|def| {
                    let name = def.env?;
                    Some((def.key, (name, p.env.get(name)?.clone())))
                })
                .collect(),
            // A Play script named after the build: a test build's own switches.
            warn: p.name != profiles::BUILT_IN,
            text: if p.name == profiles::BUILT_IN {
                format!("{} ({} switches)", p.name, p.env.len())
            } else {
                format!("test settings of {} ({} switches)", p.name, p.env.len())
            },
        },
        Err(e) => ProfileNote {
            fixed: BTreeMap::new(),
            text: e.to_string(),
            warn: true,
        },
    }
}
fn scan_installation(root: PathBuf) -> Result<Installation> {
    let root = plain(root.canonicalize()?);
    let (_, fallback) = game_paths(&root)?;
    let builds = builds(&root);
    let own = std::env::current_exe()
        .ok()
        .and_then(|p| p.canonicalize().ok())
        .map(plain);
    // Offered first: the launcher's own program when it is one of the builds, else the newest. A
    // development package says with its Play-VIr.cmd which build is the one to play.
    let main = if DEV { profiles::main_build(&root) } else { None };
    let selected = own
        .and_then(|p| builds.iter().position(|b| b.path == p))
        .or_else(|| {
            let main = main?;
            builds.iter().position(|b| b.label.eq_ignore_ascii_case(&main))
        })
        .unwrap_or(0);
    let (settings, installed, local) = if let Some(build) = builds.get(selected) {
        let installed = mods::installed(&root, &build.path)?;
        let local = mods::local_files(&root, &build.path)?;
        (
            settings_for(&root, &build.path, installed.iter().any(|m| m.id == "sixm"))?,
            installed,
            local,
        )
    } else {
        (fallback, Vec::new(), Vec::new())
    };
    let cached = builds
        .get(selected)
        .map(|b| mods::cached_versions(&root, &b.path))
        .transpose()?
        .unwrap_or_default();
    let values = launcher_file::read(&settings)?;
    let (logs, last_bench) = history_snapshot(&root);
    let profile = builds
        .get(selected)
        .map(|b| profile_note(&root, &b.path))
        .unwrap_or_default();
    Ok(Installation {
        profile,
        root,
        builds,
        selected,
        settings,
        values,
        installed,
        local,
        cached,
        logs,
        last_bench,
    })
}
/// A few words for whoever opens the launcher: the time of day, and a line that changes with
/// the day.
fn greeting() -> String {
    use chrono::{Datelike, Timelike};
    let now = chrono::Local::now();
    let hello = match now.hour() {
        5..12 => "Good morning.",
        12..18 => "Good afternoon.",
        18..23 => "Good evening.",
        _ => "Up late.",
    };
    const LINES: [&str; 5] = [
        "Ready when you are.",
        "Everything is where you left it.",
        "Pick up where you left off.",
        "Your console game, at home on this PC.",
        "One click from the game.",
    ];
    format!("{hello} {}", LINES[now.ordinal0() as usize % LINES.len()])
}

/// A run in a few words: "Smooth · 52 fps".
fn run_note(r: &report::Report) -> Option<String> {
    if r.end == report::End::Running {
        return Some("Running now".into());
    }
    let ended = if r.end == report::End::Stopped {
        " · did not close cleanly"
    } else {
        ""
    };
    Some(match (&r.stats, r.verdict()) {
        (Some(s), Some(verdict)) if s.of_play => {
            format!("{verdict} · {:.0} fps{ended}", s.average_fps)
        }
        (_, Some(verdict)) => format!("{verdict}{ended}"),
        _ => format!("No frames{ended}"),
    })
}

fn history_snapshot(root: &Path) -> (Vec<Run>, Option<bench::Report>) {
    let mut list: Vec<_> = fs::read_dir(root.join("logs"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "log"))
        .map(|path| {
            let data = path.metadata().ok();
            Run {
                modified: data.as_ref().and_then(|m| m.modified().ok()),
                bytes: data.map(|m| m.len()).unwrap_or(0),
                path,
            }
        })
        .collect();
    list.sort_by_key(|run| std::cmp::Reverse(run.modified.unwrap_or(SystemTime::UNIX_EPOCH)));
    list.truncate(100);
    let last = list.iter().find_map(|run| {
        serde_json::from_reader(File::open(run.path.with_extension("bench.json")).ok()?).ok()
    });
    (list, last)
}

fn start_game(
    root: PathBuf,
    build: PathBuf,
    settings: PathBuf,
    changes: Values,
    console: Console,
    benchmark: bool,
    capture: bool,
    tx: Sender<Event>,
) -> Result<()> {
    let _lock = GameLock::acquire(&root)?;
    let (title, normal_settings) = game_paths(&root)?;
    let profile = profiles::load(&root, &build)?;
    let installed = mods::installed(&root, &build)?;
    let has_sixm = installed.iter().any(|m| m.id == "sixm");
    if benchmark && has_sixm {
        bail!("Disable multiplayer before running a benchmark.");
    }
    if has_sixm && console == Console::SeriesS {
        bail!("SixM currently uses Series X.");
    }
    if settings_for(&root, &build, has_sixm)? != settings {
        bail!("Game settings path changed. Reload the installation.");
    }
    let data = data_for(&root, &build, has_sixm);
    seed_data(&root, &data)?;
    let relative = normal_settings.strip_prefix(root.join("data"))?;
    let log_dir = root.join("logs");
    fs::create_dir_all(&log_dir)?;
    let log = log_dir.join(format!(
        "vir-{}-{}.log",
        chrono::Local::now().format("%Y%m%d-%H%M%S-%3f"),
        std::process::id()
    ));
    let mut bench_data = None;
    let (runtime, launch_data, launch_settings) = if benchmark {
        let temp = tempfile::Builder::new()
            .prefix(".vir-bench-")
            .tempdir_in(&root)?;
        let dst = temp.path().join("data");
        if data.is_dir() {
            mods::copy_tree(&data, &dst)?;
        } else {
            fs::create_dir(&dst)?;
        }
        let cfg = dst.join(relative);
        bench_data = Some(temp);
        (
            mods::Runtime {
                exe: build.clone(),
                sixm: None,
            },
            dst,
            cfg,
        )
    } else {
        (mods::stage(&root, &build)?, data, settings)
    };
    if !changes.is_empty() {
        launcher_file::write(&launch_settings, &changes)?;
    }
    let cache = cache_for(&profile)?;
    fs::create_dir_all(&cache)?;
    // The saves folder too, as the start script makes it: a first start has none yet.
    fs::create_dir_all(&launch_data)?;
    let mut out = OpenOptions::new().create_new(true).write(true).open(&log)?;
    let err = out.try_clone()?;
    let mut cmd = launch_command(&Launch {
        root: &root,
        build: &build,
        exe: &runtime.exe,
        title: &title,
        console,
        profile: Some(&profile),
        cache: &cache,
        data: &launch_data,
        benchmark,
        has_sixm,
    })?;
    // No handle of the launcher's own: it may have given its console back.
    cmd.stdin(Stdio::null())
        .stdout(Stdio::from(out.try_clone()?))
        .stderr(Stdio::from(err))
        .creation_flags(NO_WINDOW);
    let _ = tx.send(Event::Progress(format!(
        "{} · {} launch switches",
        profile.name,
        profile.env.len()
    )));
    let intervals = log.with_extension("intervals.txt");
    if benchmark {
        let script = bench_data
            .as_ref()
            .context("Missing benchmark sandbox")?
            .path()
            .join("input.txt");
        bench::script(&script)?;
        cmd.env("LARP_INPUT_SCRIPT", script)
            .env("LARP_LAUNCHER_INTERVALS", &intervals);
    }
    let _server = runtime
        .sixm
        .as_ref()
        .map(|p| mods::Server::start(&root, p))
        .transpose()?;
    if has_sixm {
        let _ = tx.send(Event::Progress(
            "SixM ready · connect 127.0.0.1:30120 from F8".into(),
        ));
    }
    writeln!(out, "VIr launcher {VERSION}")?;
    writeln!(out, "VIr native launch profile: {}", profile.name)?;
    // Record precisely what the child receives, not a second approximation.
    for (key, value) in cmd.get_envs() {
        if key.to_string_lossy().starts_with("LARP_") {
            if let Some(v) = value {
                writeln!(out, "set {}={}", key.to_string_lossy(), v.to_string_lossy())?;
            }
        }
    }
    out.flush()?;
    if !benchmark {
        start_beside(&root, &runtime.exe, &log, capture);
    }
    let mut child = cmd.spawn().context("Starting the selected game version")?;
    let _ = tx.send(Event::Running(log.clone()));
    if benchmark {
        bench::run(
            &mut child,
            &log,
            &intervals,
            &log.with_extension("bench.json"),
            |status| {
                let _ = tx.send(Event::Progress(status.into()));
            },
        )?;
    } else {
        let status = child.wait()?;
        if !status.success() {
            bail!("Game exited with {status}. Check Run history.");
        }
    }
    Ok(())
}

/// Intel's PresentMon as `winget install Intel.PresentMon.Console` puts it: the program the
/// frame capture needs (bin\pm-start.ps1 starts it from there).
fn presentmon() -> Option<PathBuf> {
    let exe = PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join(
        r"Microsoft\WinGet\Packages\Intel.PresentMon.Console_Microsoft.Winget.Source_8wekyb3d8bbwe\presentmon.exe",
    );
    exe.is_file().then_some(exe)
}
/// Whether a run can be recorded frame by frame: the package's starter and PresentMon are there.
fn capture_available(root: &Path) -> bool {
    root.join("bin/pm-start.ps1").is_file() && presentmon().is_some()
}
/// What the Play scripts start beside the game, when the package has it: the rain fix in a
/// window of its own, which closes with the game, and on request the frame capture, which
/// writes `<log name>.presentmon.csv` beside the log and ends with the game.
fn start_beside(root: &Path, exe: &Path, log: &Path, capture: bool) {
    let quiet = |cmd: &mut Command| {
        cmd.current_dir(root)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(NO_WINDOW)
            .spawn()
            .is_ok()
    };
    let starter = root.join("bin/pm-start.ps1");
    if capture && starter.is_file() {
        quiet(
            Command::new("powershell")
                .args(["-NoProfile", "-ExecutionPolicy", "Bypass"])
                .args(["-WindowStyle", "Hidden", "-File"])
                .arg(&starter)
                .arg("-Exe")
                .arg(exe.file_name().unwrap_or_default())
                .arg("-Csv")
                .arg(log.with_extension("presentmon.csv")),
        );
    }
    let rain = root.join("rain-fix/weather-fix.cmd");
    if rain.is_file() {
        quiet(
            Command::new("cmd")
                .args(["/c", "start", "Rain fix"])
                .arg(&rain)
                .args(["-Season", "game", "-Process"])
                .arg(exe.file_stem().unwrap_or_default()),
        );
    }
}

/// One launch: what is started, for which build, with which folders.
struct Launch<'a> {
    root: &'a Path,
    /// The selected build, whose folder the shader replacements and upscalers are looked for in.
    build: &'a Path,
    /// What is started: the build, or its staged copy with mods.
    exe: &'a Path,
    title: &'a Path,
    console: Console,
    profile: Option<&'a profiles::Profile>,
    cache: &'a Path,
    data: &'a Path,
    benchmark: bool,
    has_sixm: bool,
}

/// The shader cache of a launch: the one its settings name.
fn cache_for(profile: &profiles::Profile) -> Result<PathBuf> {
    Ok(PathBuf::from(
        profile
            .env
            .get("LARP_CACHE_DIR")
            .context("user.env removed LARP_CACHE_DIR")?,
    ))
}

/// Whether two paths name one folder; also before the folder is there, as on a first start,
/// when the names alone are compared.
fn same_folder(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => {
            let name = |p: &Path| {
                p.to_string_lossy()
                    .replace('/', "\\")
                    .trim_end_matches('\\')
                    .to_ascii_lowercase()
            };
            name(a) == name(b)
        }
    }
}

/// The engine's command line and environment for a launch. Nothing is written or started here:
/// Play adds the log and starts it, `--print-launch` prints it.
fn launch_command(l: &Launch) -> Result<Command> {
    let mut cmd = Command::new(l.exe);
    cmd.current_dir(l.root)
        .arg("run")
        .arg(l.title)
        .arg("--execute");
    match l.console {
        Console::SeriesX => drop(cmd.args(["--console", "series-x"])),
        Console::SeriesS => drop(cmd.args(["--console", "series-s"])),
        // Multiplayer is a Series X, whatever the game's menu says.
        Console::Menu if l.has_sixm => drop(cmd.args(["--console", "series-x"])),
        Console::Menu => {}
    }
    if let Some(budget) = l.profile.and_then(|p| p.stream_budget.as_ref()) {
        cmd.args(["--stream-budget", budget.as_str()]);
    }
    cmd.args(["--", "-skipToIIS"]);
    for (key, _) in std::env::vars_os() {
        let upper = key.to_string_lossy().to_ascii_uppercase();
        if upper.starts_with("LARP_")
            || upper.starts_with("VIR_")
            || upper == "CONTROL_PLANE_API_KEY"
        {
            cmd.env_remove(key);
        }
    }
    let adjacent = l.build.parent().context("Engine has no parent folder")?;
    let folder = |name: &str| {
        if adjacent.join(name).is_dir() {
            adjacent.join(name)
        } else {
            l.root.join("bin").join(name)
        }
    };
    cmd.env("LARP_CACHE_DIR", l.cache)
        .env("LARP_DATA_DIR", l.data)
        .env("LARP_SHADER_REPLACE", folder("shader-replace"))
        .env("LARP_DLSS_PATH", folder("dlss"))
        .env("LARP_FSR_PATH", folder("fsr"))
        .env("LARP_HDR", "1")
        // Two measuring switches that are on when unset and cost about 5 ms a frame (and can
        // collapse the frame rate on older builds). Off unless a Play script or user.env asks.
        .env("LARP_CARD_TIMES", "0")
        .env("LARP_OVERLAP_PROBE", "0");
    if DEV
        && adjacent
            .file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with("vfrcp-"))
    {
        cmd.env("LARP_DIRECT_CBV", "0");
    }
    if let Some(p) = l.profile {
        for (k, v) in &p.env {
            cmd.env(k, v);
        }
        for k in &p.removed {
            cmd.env_remove(k);
        }
        // Save path follows the selected build and the benchmark/SixM isolation contract.
        if l.benchmark || l.has_sixm {
            cmd.env("LARP_DATA_DIR", l.data);
        } else if let Some(dir) = p.env.get("LARP_DATA_DIR") {
            let configured = PathBuf::from(dir);
            let resolved = if configured.is_absolute() {
                configured
            } else {
                l.root.join(configured)
            };
            anyhow::ensure!(
                same_folder(&resolved, l.data),
                "Custom data path differs from the launcher settings; use the original Play script."
            );
        }
    }
    if l.benchmark || !l.has_sixm && adjacent.join("mods/sixm.dll").is_file() {
        cmd.env("LARP_NO_MODS", "1");
    }
    Ok(cmd)
}

/// `launcher --print-launch <build>`: what Play would start for a build, as text. A dry run:
/// no lock, log, cache folder or staged copy is made, and nothing is started.
pub fn print_launch(root: Option<PathBuf>, build: &str, console: Option<&str>) -> Result<()> {
    let console = match console {
        Some("series-s") => Console::SeriesS,
        Some(_) => Console::SeriesX,
        None => Console::Menu,
    };
    let root = root
        .or_else(find_root)
        .context("No VIr installation found: give --root")?;
    let root = plain(root.canonicalize()?);
    let (title, _) = game_paths(&root)?;
    let wanted = build.replace('/', "\\");
    let listed = builds(&root);
    let Some(found) = listed
        .iter()
        .find(|b| b.label.eq_ignore_ascii_case(&wanted))
    else {
        let newest: Vec<_> = listed.iter().take(12).map(|b| b.label.as_str()).collect();
        bail!(
            "{wanted} is not a game version the launcher lists. Newest first: {}",
            newest.join(", ")
        );
    };
    let build = &found.path;
    let profile = profiles::load(&root, build)?;
    let installed = mods::installed(&root, build)?;
    let has_sixm = installed.iter().any(|m| m.id == "sixm");
    let data = data_for(&root, build, has_sixm);
    let cache = cache_for(&profile)?;
    let cmd = launch_command(&Launch {
        root: &root,
        build,
        exe: build,
        title: &title,
        console,
        profile: Some(&profile),
        cache: &cache,
        data: &data,
        benchmark: false,
        has_sixm,
    })?;
    println!("VIr {VERSION} launch, dry run: nothing is started or written");
    println!(
        "version: {} ({})",
        friendly_version(&found.label),
        timestamp(found.modified)
    );
    println!("profile: {}", profile.name);
    if !installed.is_empty() || !mods::local_files(&root, build)?.is_empty() {
        println!("mods: Play starts a staged copy of this build under bin\\vir-mods-*, not made here");
    }
    println!("program: {}", cmd.get_program().to_string_lossy());
    let args: Vec<_> = cmd
        .get_args()
        .map(|a| {
            let a = a.to_string_lossy();
            if a.contains(' ') {
                format!("\"{a}\"")
            } else {
                a.into_owned()
            }
        })
        .collect();
    println!("arguments: {}", args.join(" "));
    println!("folder: {}", root.display());
    // As Play writes them at the head of its log: what the child gets, not a second reading.
    for (key, value) in cmd.get_envs() {
        match value {
            Some(v) => println!("set {}={}", key.to_string_lossy(), v.to_string_lossy()),
            None => println!("unset {}", key.to_string_lossy()),
        }
    }
    Ok(())
}

/// The line at the foot of the window: what is going on, or what went wrong.
struct Status {
    text: String,
    error: bool,
    /// Since when it is shown: what is only news goes away by itself.
    at: Instant,
}
impl Default for Status {
    fn default() -> Self {
        Self::info("")
    }
}
impl Status {
    fn info(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            error: false,
            at: Instant::now(),
        }
    }
    fn error(text: impl ToString) -> Self {
        Self {
            text: text.to_string(),
            error: true,
            at: Instant::now(),
        }
    }
}

#[cfg(feature = "launcher-mods")]
type ModJob = Box<dyn FnOnce(&Path, &Path) -> Result<String> + Send>;
/// A run's report as the page holds it.
struct ReportPage {
    log: PathBuf,
    /// `None` while the log is read.
    report: Option<Result<report::Report, String>>,
    /// When a run that is still going is read again.
    again: Option<Instant>,
}

struct Launcher {
    root: Option<PathBuf>,
    root_text: String,
    builds: Vec<Build>,
    selected: usize,
    settings: Option<PathBuf>,
    values: Values,
    dirty: Values,
    console: Console,
    /// Record the run frame by frame (PresentMon), for its report.
    capture: bool,
    /// The game folder is asked for: the VIr folder it is for, and why it is asked.
    game_setup: Option<(PathBuf, String)>,
    game_text: String,
    tab: &'static str,
    section: &'static str,
    status: Status,
    hardware: String,
    rr_gpu: bool,
    busy: bool,
    tx: Sender<Event>,
    rx: Receiver<Event>,
    log: Option<PathBuf>,
    logs: Vec<Run>,
    profile: ProfileNote,
    #[cfg(feature = "launcher-mods")]
    mod_path: String,
    #[cfg(feature = "launcher-mods")]
    mod_tab: &'static str,
    #[cfg(feature = "launcher-mods")]
    catalog_rows: Vec<catalog::Entry>,
    #[cfg(feature = "launcher-mods")]
    catalog_notices: Vec<String>,
    #[cfg(feature = "launcher-mods")]
    catalog_loading: bool,
    #[cfg(feature = "launcher-mods")]
    catalog_requested: bool,
    #[cfg(feature = "launcher-mods")]
    catalog_query: String,
    #[cfg(feature = "launcher-mods")]
    catalog_source: &'static str,
    /// How the catalogue list is ordered: one of catalog::SORTS.
    #[cfg(feature = "launcher-mods")]
    catalog_sort: &'static str,
    /// The recipes that cannot work with a game version, each with the reason, and the version
    /// they were worked out for: its program is read once, not with every frame.
    #[cfg(feature = "launcher-mods")]
    mod_blocks: Option<(PathBuf, BTreeMap<&'static str, String>)>,
    /// The category the list is narrowed to; empty for all.
    #[cfg(feature = "launcher-mods")]
    catalog_category: String,
    #[cfg(feature = "launcher-mods")]
    /// The mod the launcher asks about before it installs it, and what Install then does.
    mod_ask: Option<(String, ModJob)>,
    /// The package can record a run frame by frame (its starter and PresentMon are there).
    capture_possible: bool,
    /// The run whose report the Run history page shows, in place of its list.
    report: Option<ReportPage>,
    /// A word on how each of the newest runs went, for the Library.
    run_notes: BTreeMap<PathBuf, String>,
    installed: Vec<mods::Installed>,
    // Shown on the Mods page only.
    #[cfg_attr(not(feature = "launcher-mods"), allow(dead_code))]
    local_mods: Vec<PathBuf>,
    #[cfg_attr(not(feature = "launcher-mods"), allow(dead_code))]
    cached_mods: BTreeMap<String, Vec<String>>,
    last_bench: Option<bench::Report>,
    loading: bool,
    benchmarking: bool,
    /// How wide this frame's pages lay their panels out: one right edge on every page, whether
    /// a panel stands in a scrolling list or not.
    page_width: f32,
}

impl Launcher {
    fn new(cc: &eframe::CreationContext<'_>, root: Option<PathBuf>) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = BG;
        visuals.window_fill = PANEL;
        visuals.extreme_bg_color = BG;
        visuals.override_text_color = Some(Color32::from_rgb(240, 237, 245));
        visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0_f32, BORDER);
        visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, ACCENT);
        visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, BORDER);
        visuals.selection.bg_fill = Color32::from_rgb(94, 66, 156);
        visuals.widgets.inactive.bg_fill = BG;
        visuals.widgets.inactive.weak_bg_fill = BG;
        visuals.widgets.hovered.bg_fill = HOVER;
        visuals.widgets.hovered.weak_bg_fill = HOVER;
        visuals.widgets.active.bg_fill = Color32::from_rgb(80, 57, 123);
        cc.egui_ctx.set_visuals(visuals);
        let mut style = (*cc.egui_ctx.style()).clone();
        style.spacing.item_spacing = egui::vec2(10., 9.);
        style.spacing.interact_size.y = 34.;
        style.spacing.combo_width = 220.;
        // Seven rows of a list at once: the five presets fit, the versions need less scrolling.
        style.spacing.combo_height = 320.;
        style
            .text_styles
            .insert(egui::TextStyle::Body, egui::FontId::proportional(15.));
        style
            .text_styles
            .insert(egui::TextStyle::Button, egui::FontId::proportional(15.));
        style
            .text_styles
            .insert(egui::TextStyle::Small, egui::FontId::proportional(12.));
        if let Some(win) = std::env::var_os("WINDIR") {
            if let Ok(bytes) = fs::read(PathBuf::from(win).join("Fonts/segoeui.ttf")) {
                let mut fonts = egui::FontDefinitions::default();
                fonts
                    .font_data
                    .insert("Segoe UI".into(), egui::FontData::from_owned(bytes).into());
                fonts
                    .families
                    .entry(egui::FontFamily::Proportional)
                    .or_default()
                    .insert(0, "Segoe UI".into());
                cc.egui_ctx.set_fonts(fonts);
            }
        }
        style.spacing.button_padding = egui::vec2(16., 9.);
        cc.egui_ctx.set_style(style);
        let (tx, rx) = mpsc::channel();
        let mut app = Self {
            root: None,
            root_text: root
                .as_ref()
                .map(|r| r.display().to_string())
                .unwrap_or_default(),
            builds: Vec::new(),
            selected: 0,
            settings: None,
            values: Values::new(),
            dirty: Values::new(),
            console: Console::Menu,
            capture: false,
            game_setup: None,
            game_text: String::new(),
            tab: "Library",
            section: "Graphics",
            status: Status::default(),
            hardware: "Detecting graphics card…".into(),
            rr_gpu: false,
            busy: false,
            tx: tx.clone(),
            rx,
            log: None,
            logs: Vec::new(),
            profile: ProfileNote::default(),
            #[cfg(feature = "launcher-mods")]
            mod_path: String::new(),
            #[cfg(feature = "launcher-mods")]
            mod_tab: "Discover",
            #[cfg(feature = "launcher-mods")]
            catalog_rows: Vec::new(),
            #[cfg(feature = "launcher-mods")]
            catalog_notices: Vec::new(),
            #[cfg(feature = "launcher-mods")]
            catalog_loading: false,
            #[cfg(feature = "launcher-mods")]
            catalog_requested: false,
            #[cfg(feature = "launcher-mods")]
            catalog_query: String::new(),
            #[cfg(feature = "launcher-mods")]
            catalog_source: "All sources",
            #[cfg(feature = "launcher-mods")]
            catalog_sort: catalog::SORTS[0],
            #[cfg(feature = "launcher-mods")]
            mod_blocks: None,
            #[cfg(feature = "launcher-mods")]
            catalog_category: String::new(),
            #[cfg(feature = "launcher-mods")]
            mod_ask: None,
            capture_possible: false,
            report: None,
            run_notes: BTreeMap::new(),
            installed: Vec::new(),
            local_mods: Vec::new(),
            cached_mods: BTreeMap::new(),
            last_bench: None,
            loading: false,
            benchmarking: false,
            page_width: 0.,
        };
        if let Some(root) = root {
            app.load_root(root, &cc.egui_ctx);
        }
        let ctx = cc.egui_ctx.clone();
        std::thread::spawn(move || {
            let hw = recommend::hardware();
            let rr = matches!(
                recommend::family(hw),
                recommend::Family::Rtx20
                    | recommend::Family::Rtx30
                    | recommend::Family::Rtx40
                    | recommend::Family::Rtx50
            );
            let _ = tx.send(Event::Hardware(recommend::hardware_line(hw), rr));
            ctx.request_repaint();
        });
        app
    }
    fn load_root(&mut self, root: PathBuf, ctx: &egui::Context) {
        self.status = Status::default();
        self.game_setup = None;
        if !valid_root(&root) {
            self.status = Status::error(format!(
                "No VIr installation at {}: {}.",
                root.display(),
                if root.is_dir() {
                    "that folder has no bin folder with the VIr program in it"
                } else {
                    "there is no such folder"
                }
            ));
            return;
        }
        // First start, or the game was moved: the game folder is asked for before anything else.
        if let Some(reason) = game_setup_reason(&root) {
            self.game_text = game_dir(&root)
                .map(|d| d.display().to_string())
                .unwrap_or_default();
            self.root_text = root.display().to_string();
            self.game_setup = Some((root, reason));
            return;
        }
        self.loading = true;
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(Event::Loaded(scan_installation(root)));
            ctx.request_repaint();
        });
    }
    fn select_build(&mut self) -> Result<()> {
        if let (Some(root), Some(build)) = (&self.root, self.builds.get(self.selected)) {
            self.installed = mods::installed(root, &build.path)?;
            self.local_mods = mods::local_files(root, &build.path)?;
            self.cached_mods = mods::cached_versions(root, &build.path)?;
            self.profile = profile_note(root, &build.path);
            let sixm = self.installed.iter().any(|m| m.id == "sixm");
            let path = settings_for(root, &build.path, sixm)?;
            if self.settings.as_ref() != Some(&path) {
                self.values = launcher_file::read(&path)?;
                self.dirty.clear();
                self.settings = Some(path);
            }
            if sixm && self.console == Console::SeriesS {
                self.console = Console::SeriesX;
            }
        }
        Ok(())
    }
    fn value(&self, key: &str) -> String {
        self.dirty
            .get(key)
            .or_else(|| self.values.get(key))
            .cloned()
            .unwrap_or_else(|| "default".into())
    }
    fn rr_available(&self) -> bool {
        self.rr_gpu && self.builds.get(self.selected).is_some_and(|b| b.rr_model)
    }
    fn rr_for_preset(&self) -> bool {
        self.rr_available()
            && self.value("hdr") != "off"
            && matches!(self.value("upscaler").as_str(), "dlss" | "default")
    }
    fn selected_preset(&self) -> &'static str {
        for (i, p) in PRESETS.iter().enumerate() {
            if preset_values(i, self.rr_for_preset())
                .iter()
                .all(|(k, v)| self.value(k) == *v)
            {
                return p.0;
            }
        }
        "Custom"
    }
    /// Reads a run off the window's thread; the answer comes as an event.
    fn read_report(&self, log: PathBuf, ctx: &egui::Context) {
        // Its game still runs: this launcher's own, or a log something wrote to a moment ago.
        let own = self.busy && self.log.as_ref() == Some(&log);
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let fresh = log
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age < Duration::from_secs(12));
            let result = report::load(&log, own || fresh).map_err(|e| format!("{e:#}"));
            let _ = tx.send(Event::Report(log, result));
            ctx.request_repaint();
        });
    }
    /// Shows a run's report on the Run history page.
    fn open_report(&mut self, log: PathBuf, ctx: &egui::Context) {
        self.tab = "Run history";
        self.read_report(log.clone(), ctx);
        self.report = Some(ReportPage {
            log,
            report: None,
            again: None,
        });
    }
    /// A word on each of the newest runs, for the Library's list.
    fn note_runs(&mut self, ctx: &egui::Context) {
        for run in self.logs.iter().take(3) {
            if !self.run_notes.contains_key(&run.path) {
                self.read_report(run.path.clone(), ctx);
            }
        }
    }
    fn refresh_logs(&mut self) {
        if let Some(root) = &self.root {
            (self.logs, self.last_bench) = history_snapshot(root);
            // A script may have written a new run under an old name.
            self.run_notes.clear();
        }
    }
    fn save(&mut self) -> Result<()> {
        let root = self.root.as_ref().context("Select a game folder first")?;
        let settings = self.settings.as_ref().context("No game settings")?;
        let _lock = GameLock::acquire(root)?;
        if let Some(build) = self.builds.get(self.selected) {
            seed_data(
                root,
                &data_for(
                    root,
                    &build.path,
                    self.installed.iter().any(|m| m.id == "sixm"),
                ),
            )?;
        }
        launcher_file::write(settings, &self.dirty)?;
        self.values = launcher_file::read(settings)?;
        self.dirty.clear();
        Ok(())
    }
    fn play(&mut self, ctx: &egui::Context, benchmark: bool) {
        let Some(root) = self.root.clone() else {
            return;
        };
        let Some(build) = self.builds.get(self.selected).cloned() else {
            return;
        };
        let Some(settings) = self.settings.clone() else {
            return;
        };
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let changes = self.dirty.clone();
        let console = self.console;
        let capture = self.capture && capture_available(&root);
        self.busy = true;
        self.benchmarking = benchmark;
        self.status = Status::info(if benchmark {
            "Starting benchmark…"
        } else {
            "Starting game…"
        });
        std::thread::spawn(move || {
            let result = start_game(
                root,
                build.path,
                settings,
                changes,
                console,
                benchmark,
                capture,
                tx.clone(),
            );
            let _ = tx.send(Event::End(result));
            ctx.request_repaint();
        });
    }
    fn library(&mut self, ui: &mut egui::Ui) {
        let width = self.page_width;
        // The heading, and at the cards' right edge what concerns the installation as a whole.
        let (row, _) = ui.allocate_exact_size(egui::vec2(width, 41.), egui::Sense::hover());
        ui.new_child(
            egui::UiBuilder::new()
                .id_salt("library-heading")
                .max_rect(row)
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        )
        .heading(RichText::new("Library").size(31.0).strong());
        // A line of its own under the heading would move the cards: the greeting stands beside it.
        ui.painter().text(
            row.left_center() + egui::vec2(124., 4.),
            egui::Align2::LEFT_CENTER,
            greeting(),
            egui::FontId::proportional(14.),
            MUTED,
        );
        // At the right edge, in reading order (so the Tab key goes that way too): their width is
        // known from the frame before.
        let width_id = ui.id().with("installation-buttons-width");
        let known: f32 = ui.data(|d| d.get_temp(width_id)).unwrap_or(0.);
        let mut buttons = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("library-installation")
                .max_rect(row.with_min_x(row.right() - known))
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        self.installation_buttons(&mut buttons);
        let used = buttons.min_rect().width();
        if (used - known).abs() > 0.5 {
            ui.data_mut(|d| d.insert_temp(width_id, used));
            ui.ctx().request_repaint();
        }
        ui.add_space(15.);
        let gap = 20.;
        let left = (width - gap) * 0.60;
        let right = (width - gap - left).max(0.);
        let height = ui.available_height().max(0.);
        // Both columns end on one line: the shorter one gets the difference as empty space. From
        // the frame before: [left height, space given left, right height, space given right].
        let heights_id = ui.id().with("column-heights");
        let before: [f32; 4] = ui.data(|d| d.get_temp(heights_id)).unwrap_or_default();
        let taller = (before[0] - before[1]).max(before[2] - before[3]);
        let left_extra = (taller - (before[0] - before[1])).max(0.);
        let right_extra = (taller - (before[2] - before[3])).max(0.);
        ui.horizontal_top(|ui| {
            let card=ui.allocate_ui_with_layout(egui::vec2(left,0.),egui::Layout::top_down(egui::Align::Min),|ui|{
                ui.set_width(left);
                ui.set_max_width(left);
                egui::Frame::new().fill(PANEL).stroke(egui::Stroke::new(1.0_f32,BORDER)).show(ui,|ui|{
                    ui.set_width((left-2.).max(1.));
                    let (r,_)=ui.allocate_exact_size(egui::vec2(ui.available_width(),3.),egui::Sense::hover());
                    ui.painter().rect_filled(r,0.,PRIMARY);
                    egui::Frame::new().inner_margin(22).show(ui,|ui|{
                        ui.set_width((left-46.).max(1.));
                        ui.set_max_width((left-46.).max(1.));
                        ui.label(RichText::new("Play").size(25.).strong());
                        ui.add_space(5.);
                        ui.label(RichText::new("Game version").color(MUTED).size(13.));
                        let old=self.selected;
                        let selected=self.builds.get(self.selected).map(|b|friendly_version(&b.label)).unwrap_or("No game version found".into());
                        if self.builds.len()==1 {
                            // One version: nothing to choose.
                            ui.label(RichText::new(selected).size(17.));
                        } else {
                            egui::ComboBox::from_id_salt("game-version").width(ui.available_width()-12.).selected_text(selected).show_ui(ui,|ui|{
                                for (i,b) in self.builds.iter().enumerate(){
                                    ui.selectable_value(&mut self.selected,i,format!("{}  ·  {}",friendly_version(&b.label),timestamp(b.modified)));
                                }
                            });
                        }
                        if old!=self.selected {if let Err(e)=self.select_build(){self.status=Status::error(e);self.selected=old;let _=self.select_build();}}
                        if let Some(b)=self.builds.get(self.selected){
                            // When it was built and which Play script's switches it starts with.
                            let small=egui::FontId::proportional(12.);
                            let mut line=egui::text::LayoutJob::default();
                            line.append(&timestamp(b.modified),0.,egui::TextFormat::simple(small.clone(),MUTED));
                            if !self.profile.text.is_empty(){
                                line.append(&format!("  ·  {}",self.profile.text),0.,egui::TextFormat::simple(small,if self.profile.warn{WARN}else{MUTED}));
                            }
                            let more=(!self.profile.text.is_empty()).then_some(self.profile.text.as_str());
                            hover_label(ui,egui::Label::new(line).truncate(),more);
                        }
                        ui.add_space(5.);
                        ui.label(RichText::new("Console").color(MUTED).size(13.));
                        egui::ComboBox::from_id_salt("console-library").width(ui.available_width()-12.).selected_text(self.console.label()).show_ui(ui,|ui|{
                            let sixm=self.installed.iter().any(|m|m.id=="sixm");
                            ui.selectable_value(&mut self.console,Console::Menu,Console::Menu.label());
                            ui.selectable_value(&mut self.console,Console::SeriesX,Console::SeriesX.label());
                            ui.add_enabled_ui(!sixm,|ui|{ui.selectable_value(&mut self.console,Console::SeriesS,Console::SeriesS.label());});
                        }).response.on_hover_text("Which Xbox the game takes itself to run on. The game's own settings menu (F10) has the same choice.");
                        if self.capture_possible {
                            ui.add_space(3.);
                            ui.checkbox(&mut self.capture,RichText::new("Record every frame for the run report").size(13.)).on_hover_text("Uses PresentMon, which asks for administrator rights. The report then shows every frame; without it, one value every 5 seconds from the game's log.");
                        }
                        ui.add_space((height - 545.).clamp(8., 65.) + left_extra);
                        ui.separator();ui.add_space(4.);
                        // The label in the middle of the button.
                        let play=ui.allocate_ui_with_layout(egui::vec2(ui.available_width(),46.),egui::Layout::centered_and_justified(egui::Direction::LeftToRight),|ui|{
                            ui.add_enabled(!self.builds.is_empty(),egui::Button::new(RichText::new("▶   Play").size(18.).strong().color(Color32::WHITE)).fill(PRIMARY))
                        }).inner;
                        if play.clicked(){self.play(ui.ctx(),false);}
                        if self.installed.iter().any(|m|m.id=="sixm"){ui.label(RichText::new("SixM enabled").color(ACCENT));}
                        hover_label(ui,egui::Label::new(RichText::new(&self.hardware).small().color(MUTED)).truncate(),None);
                    });
                });
            });
            ui.add_space((gap-ui.spacing().item_spacing.x).max(0.));
            let side=ui.allocate_ui_with_layout(egui::vec2(right,0.),egui::Layout::top_down(egui::Align::Min),|ui|{
                ui.set_width(right);
                ui.set_max_width(right);
                // The benchmark belongs to the development package: its saves copy and its
                // recording were made for this PC's test builds.
                if DEV {dashboard_card(ui,right,|ui|{
                    ui.label(RichText::new("Benchmark").size(23.).strong());
                    ui.add_space(9.);
                    if let Some(r)=&self.last_bench{
                        ui.label(RichText::new(format!("{:.1} FPS",r.median_fps)).size(23.).color(ACCENT).strong());
                        ui.small(format!("Min {:.1} · p95 {} ms · p99 {} ms",r.min_fps,fmt_stat(r.p95),fmt_stat(r.p99)));
                        ui.small(format!("Longest {} ms · >50 ms {}",fmt_stat(r.longest),r.over50.map(|n|n.to_string()).unwrap_or("not measured".into())));
                    }else{ui.label(RichText::new("No launcher benchmark yet").color(MUTED).size(16.));}
                    ui.add_space(7.);ui.small(RichText::new("Test game performance.").color(MUTED));ui.add_space(8.);
                    if ui.add_enabled(!self.builds.is_empty()&&!self.installed.iter().any(|m|m.id=="sixm"),egui::Button::new("Run benchmark").fill(HOVER).min_size(egui::vec2(ui.available_width(),38.))).on_hover_text("Copied saves, 60s settle, 240s recording. No keyboard focus.").clicked(){self.play(ui.ctx(),true);}
                });
                ui.add_space(10.);}
                dashboard_card(ui,right,|ui|{
                    ui.label(RichText::new("Recent activity").size(23.).strong());
                    ui.add_space(8.);
                    let mut open=None;
                    for run in self.logs.iter().take(3) {
                        ui.horizontal_wrapped(|ui|{
                            let name=run.path.file_stem().unwrap_or_default().to_string_lossy();
                            let short:String=name.chars().take(31).collect();
                            // A run leads to its report.
                            if ui.add(egui::Label::new(short).sense(egui::Sense::click())).on_hover_text(format!("{name}: open the report")).on_hover_cursor(egui::CursorIcon::PointingHand).clicked(){open=Some(run.path.clone());}
                            if let Some(t)=run.modified{ui.small(RichText::new(short_time(t)).color(MUTED));}
                            if let Some(note)=self.run_notes.get(&run.path){ui.small(RichText::new(format!("·  {note}")).color(MUTED));}
                        });
                    }
                    if let Some(log)=open{self.open_report(log,ui.ctx());}
                    if self.logs.is_empty(){ui.label(RichText::new("No runs yet. The first one is a Play away.").color(MUTED));}
                    // The button sits at the foot of the card.
                    ui.add_space(12.+right_extra);
                    match self.logs.first().map(|run|run.path.clone()) {
                        Some(newest) => if ui.add(egui::Button::new("Last run report  →").fill(HOVER).min_size(egui::vec2(ui.available_width(),38.))).on_hover_text("How the newest run went. The other runs are one step back from there, under Run history.").clicked(){self.open_report(newest,ui.ctx());},
                        None => if ui.add(egui::Button::new("View run history  →").fill(HOVER).min_size(egui::vec2(ui.available_width(),38.))).clicked(){self.tab="Run history";},
                    }
                });
            });
            let now=[card.response.rect.height(),left_extra,side.response.rect.height(),right_extra];
            if now.iter().zip(&before).any(|(a,b)|(a-b).abs()>0.5) {
                ui.data_mut(|d|d.insert_temp(heights_id,now));
                ui.ctx().request_repaint();
            }
        });
    }
    /// The first thing a new installation asks, and what "Game folder…" shows: where the game is.
    fn game_page(&mut self, ui: &mut egui::Ui) {
        let Some((root, reason)) = self.game_setup.clone() else {
            return;
        };
        // Before anything is open there is nothing to go back to; a folder that never named its
        // game is a first start.
        let first = self.root.is_none();
        let fresh = first && !root.join("game-dir.txt").is_file();
        let ctx = ui.ctx().clone();
        ui.heading(
            RichText::new(if fresh { "Welcome to VIr" } else { "Game folder" })
                .size(27.)
                .strong(),
        );
        ui.add_space(10.);
        if fresh {
            ui.label(RichText::new("One thing before the first start: where is your game?").size(17.));
            ui.add_space(4.);
        }
        ui.label(RichText::new(reason).color(MUTED));
        ui.add_space(4.);
        ui.label("Choose the folder of the game itself: the one with game_scarlett_master.exe in it. VIr only reads it; nothing in it is changed.");
        ui.add_space(10.);
        let mut chosen = None;
        ui.horizontal(|ui| {
            let width = (ui.available_width() - 150.).max(200.);
            ui.add(text_field(
                &mut self.game_text,
                "The folder with game_scarlett_master.exe",
                width,
            ));
            if ui.button("Browse…").clicked() {
                let mut dialog = rfd::FileDialog::new().set_title("Select the game's folder");
                let current = PathBuf::from(&self.game_text);
                if current.is_dir() {
                    dialog = dialog.set_directory(current);
                }
                if let Some(dir) = dialog.pick_folder() {
                    self.game_text = dir.display().to_string();
                    chosen = Some(dir);
                }
            }
        });
        ui.add_space(4.);
        ui.horizontal(|ui| {
            let go = if fresh { "Continue" } else { "Use this folder" };
            if ui.add(egui::Button::new(go).fill(PRIMARY)).clicked() {
                chosen = Some(PathBuf::from(self.game_text.trim().trim_matches('"')));
            }
            if !first && ui.button("Cancel").clicked() {
                self.game_setup = None;
            }
        });
        ui.add_space(14.);
        ui.small(
            RichText::new(format!(
                "VIr keeps what it writes in its own folder, {}: saves and settings in data, the shader cache in cache, a log of every run in logs.",
                root.display()
            ))
            .color(MUTED),
        );
        if let Some(dir) = chosen {
            if dir.as_os_str().is_empty() {
                self.status = Status::error("Choose the game's folder first.");
                return;
            }
            match set_game_folder(&root, &dir) {
                Ok(()) => self.load_root(root, &ctx),
                Err(e) => self.status = Status::error(format!("{e:#}")),
            }
        }
    }
    /// What concerns the installation as a whole: where the game is, which versions there are,
    /// another VIr folder.
    fn installation_buttons(&mut self, ui: &mut egui::Ui) {
        if ui
            .small_button("Game folder…")
            .on_hover_text("Where the game itself is: change it when the game was moved.")
            .clicked()
        {
            if let Some(root) = self.root.clone() {
                self.game_text = game_dir(&root)
                    .map(|d| d.display().to_string())
                    .unwrap_or_default();
                self.game_setup = Some((
                    root,
                    "Choose another folder if the game was moved.".into(),
                ));
            }
        }
        if ui.small_button("Change installation").clicked() {
            let mut dialog = rfd::FileDialog::new().set_title("Select VIr installation");
            if let Some(root) = &self.root {
                dialog = dialog.set_directory(root);
            }
            // What is wrong with a folder that is none is said by `load_root`.
            if let Some(root) = dialog.pick_folder() {
                self.load_root(root, ui.ctx());
            }
        }
        if ui.small_button("Refresh installed versions").clicked() {
            if let Some(root) = &self.root {
                let current = self.builds.get(self.selected).map(|b| b.path.clone());
                self.builds = builds(root);
                self.selected = current
                    .and_then(|p| self.builds.iter().position(|b| b.path == p))
                    .unwrap_or(0);
                self.status = match self.select_build() {
                    Ok(()) => Status::info(match self.builds.len() {
                        0 => "No game version found under bin".to_owned(),
                        1 => "1 game version found".to_owned(),
                        n => format!("{n} game versions found"),
                    }),
                    Err(e) => Status::error(e),
                };
            }
        }
    }

    fn preset_row(&mut self, ui: &mut egui::Ui, width: f32) {
        let selected = self.selected_preset();
        let rr = self.rr_for_preset();
        let choice_width = 280_f32.min(width * 0.42);
        ui.allocate_ui_with_layout(
            egui::vec2((width - 8.).max(1.), 52.),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.label("Graphics preset").on_hover_text(
                    "Sets render scale, texture detail, sharpening and supported ray reconstruction.",
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    egui::ComboBox::from_id_salt("graphics-preset")
                        .width(choice_width)
                        .truncate()
                        .selected_text(selected)
                        .show_ui(ui, |ui| {
                            for (i, preset) in PRESETS.iter().enumerate() {
                                if ui.selectable_label(selected == preset.0, preset.0).clicked() {
                                    stage_preset(&self.values, &mut self.dirty, i, rr);
                                }
                            }
                        });
                });
            },
        );
        ui.separator();
    }

    fn setting_row(&mut self, ui: &mut egui::Ui, def: &Setting, width: f32) {
        let mut choice = self.value(def.key);
        let old = choice.clone();
        let width = width.max(1.);
        let choice_width = 280_f32.min(width * 0.42);
        let hint_width = 168_f32.min(width * 0.27);
        let (row, _) = ui.allocate_exact_size(egui::vec2(width, 52.), egui::Sense::hover());
        let right = row.right() - 8.;
        let choice_rect = egui::Rect::from_min_max(
            egui::pos2(right - choice_width, row.center().y - 19.),
            egui::pos2(right, row.center().y + 19.),
        );
        let hint_rect = egui::Rect::from_min_max(
            egui::pos2(choice_rect.left() - hint_width - 12., row.top()),
            egui::pos2(choice_rect.left() - 12., row.bottom()),
        );
        let label_rect = egui::Rect::from_min_max(
            row.left_top(),
            egui::pos2((hint_rect.left() - 12.).max(row.left() + 1.), row.bottom()),
        );
        let label = ui.new_child(
            egui::UiBuilder::new()
                .id_salt((def.key, "label"))
                .max_rect(label_rect)
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        let mut label = label;
        label.set_clip_rect(label_rect.intersect(ui.clip_rect()));
        // The two frame-rate settings read alike: each says below its name what it is, in the
        // words of its definition.
        if matches!(def.key, "frame_rate" | "desired_fps") {
            label.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.;
                ui.add(egui::Label::new(def.label).truncate());
                hover_label(
                    ui,
                    egui::Label::new(RichText::new(def.about).size(11.).color(MUTED)).truncate(),
                    None,
                );
            });
        } else {
            hover_label(
                &mut label,
                egui::Label::new(def.label).truncate(),
                Some(def.about),
            );
        }
        let hint = match def.when {
            When::Now => "Applies at once",
            When::Reset => "Applies after a short reload",
            When::Start(_) => "Applies at next start",
        };
        ui.painter_at(hint_rect).text(
            hint_rect.right_center(),
            egui::Align2::RIGHT_CENTER,
            hint,
            egui::FontId::proportional(12.),
            MUTED,
        );
        let mut control = ui.new_child(
            egui::UiBuilder::new()
                .id_salt((def.key, "control"))
                .max_rect(choice_rect)
                .layout(egui::Layout::top_down(egui::Align::Min)),
        );
        control.set_min_width(choice_rect.width());
        // A switch of the launch settings wins over the file: the row says what is in force
        // rather than offer a choice that would do nothing.
        if let Some((switch, value)) = self.profile.fixed.get(def.key) {
            control
                .add_enabled(
                    false,
                    egui::Button::new(format!("Set at start: {value}"))
                        .min_size(choice_rect.size()),
                )
                .on_disabled_hover_text(if def.key == "frame_rate" {
                    format!("The frame-rate cap is set at start ({switch}={value}) and wins over a choice here. To cap it, write frame_rate = 30, 40 or 60 in options.ini, in the VIr folder.")
                } else {
                    format!("This version starts with {switch}={value}, which wins over a choice here. A line {switch}=<value> in user.env, in the VIr folder, changes it.")
                });
            ui.separator();
            return;
        }
        // The list's first entry is "Automatic": the closed box says so too, with what that means.
        let display = match (choice.as_str(), def.target.layer_default()) {
            // What Automatic means, when that is a word or two; a sentence is in the hover text.
            ("default", Some(meaning)) if meaning != "auto" && meaning.len() <= 18 => {
                format!("Automatic ({meaning})")
            }
            ("default", _) => "Automatic".to_owned(),
            (value, _) => label_value(def.key, value),
        };
        egui::ComboBox::from_id_salt(def.key)
            .selected_text(display)
            .truncate()
            .width(choice_rect.width())
            .show_ui(&mut control, |ui| {
                ui.selectable_value(&mut choice, "default".into(), "Automatic");
                for c in def.choices {
                    let supported = !(def.key == "ray_reconstruction"
                        && c.text == "on"
                        && !self.rr_for_preset());
                    ui.add_enabled_ui(supported, |ui| {
                        ui.selectable_value(
                            &mut choice,
                            c.text.into(),
                            label_value(def.key, c.text),
                        );
                    });
                }
            });
        if choice != old {
            stage_setting(&self.values, &mut self.dirty, def.key.into(), choice);
        }
        ui.separator();
    }
    fn graphics(&mut self, ui: &mut egui::Ui) {
        ui.heading(RichText::new("Settings").size(31.0).strong());
        ui.add_space(10.);
        let width = self.page_width;
        tab_bar(
            ui,
            width,
            &["Graphics", "Display", "Gameplay", "Advanced"],
            &mut self.section,
        );
        ui.add_space(5.);
        let content_height = (ui.available_height() - 100.).max(80.);
        egui::Frame::new()
            .fill(PANEL)
            .stroke(egui::Stroke::new(1.0_f32, BORDER))
            .inner_margin(18)
            .show(ui, |ui| {
                ui.set_width((width - 38.).max(1.));
                ui.set_max_width((width - 38.).max(1.));
                egui::ScrollArea::vertical()
                    .id_salt(self.section)
                    .max_height(content_height)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.set_width((width - 58.).max(1.));
                        ui.set_max_width((width - 58.).max(1.));
                        let row_width = (visible_width(ui) - 12.).max(1.);
                        if self.section == "Graphics" {
                            self.preset_row(ui, row_width);
                        }
                        for def in SETTINGS {
                            let section = if def.page == Page::Untested {
                                "Advanced"
                            } else if matches!(
                                def.key,
                                "resolution"
                                    | "frame_rate"
                                    | "hdr"
                                    | "hdr_paper_white"
                                    | "hdr_peak_nits"
                                    | "exposure"
                                    | "hud_scale"
                                    | "hud_placement"
                                    | "gamma"
                                    | "sync_interval"
                            ) {
                                "Display"
                            } else if matches!(def.key, "language" | "first_person" | "weather_fix")
                                || def.key.contains("fov")
                            {
                                "Gameplay"
                            } else {
                                "Graphics"
                            };
                            if section == self.section {
                                self.setting_row(ui, def, row_width);
                            }
                        }
                    });
            });
        ui.add_space(5.);
        ui.horizontal(|ui| {
            let changed = !self.dirty.is_empty();
            if ui
                .add_enabled(
                    changed,
                    egui::Button::new(RichText::new("Save settings").color(Color32::WHITE))
                        .fill(PRIMARY),
                )
                .clicked()
            {
                self.status = match self.save() {
                    Ok(()) => Status::info("Settings saved. They are shared with F10."),
                    Err(e) => Status::error(e),
                };
            }
            if ui
                .add_enabled(changed, egui::Button::new("Discard changes"))
                .clicked()
            {
                self.dirty.clear();
            }
            ui.small(
                RichText::new(match self.dirty.len() {
                    0 => "No unsaved changes".to_owned(),
                    1 => "1 unsaved change".to_owned(),
                    n => format!("{n} unsaved changes"),
                })
                .color(if changed { WARN } else { MUTED }),
            );
        });
    }
    #[cfg(feature = "launcher-mods")]
    /// A mod runs as a program on this PC: before one is installed or turned on, the launcher
    /// asks, naming it.
    fn ask_mod(
        &mut self,
        name: impl Into<String>,
        job: impl FnOnce(&Path, &Path) -> Result<String> + Send + 'static,
    ) {
        self.mod_ask = Some((name.into(), Box::new(job)));
    }
    #[cfg(feature = "launcher-mods")]
    fn mod_question(&mut self, ctx: &egui::Context) {
        let Some((name, _)) = &self.mod_ask else {
            return;
        };
        let mut answer = None;
        let shown = egui::Modal::new(egui::Id::new("mod-question")).show(ctx, |ui| {
            ui.set_width(430.);
            ui.label(RichText::new(format!("Install {name}?")).size(20.).strong());
            ui.add_space(6.);
            ui.label("A mod is a program: it runs inside the game on this PC, with your rights. Install it only if you trust where it comes from.");
            ui.add_space(12.);
            ui.horizontal(|ui| {
                if ui.add(egui::Button::new("Install").fill(PRIMARY)).clicked() {
                    answer = Some(true);
                }
                if ui.button("Cancel").clicked() {
                    answer = Some(false);
                }
            });
        });
        if shown.should_close() {
            answer = answer.or(Some(false));
        }
        if let Some(yes) = answer {
            if let (true, Some((_, job))) = (yes, self.mod_ask.take()) {
                self.mod_job(ctx, job);
            }
            self.mod_ask = None;
        }
    }
    #[cfg(feature = "launcher-mods")]
    fn mod_job(
        &mut self,
        ctx: &egui::Context,
        job: impl FnOnce(&Path, &Path) -> Result<String> + Send + 'static,
    ) {
        let Some(root) = self.root.clone() else {
            return;
        };
        let Some(build) = self.builds.get(self.selected).cloned() else {
            return;
        };
        self.busy = true;
        self.status = Status::info("Updating mods…");
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let result = (|| {
                let _lock = GameLock::acquire(&root)?;
                job(&root, &build.path)
            })();
            let _ = tx.send(Event::ModsDone(result));
            ctx.request_repaint();
        });
    }
    #[cfg(feature = "launcher-mods")]
    fn refresh_catalog(&mut self, ctx: &egui::Context) {
        let Some(root) = self.root.clone() else {
            return;
        };
        if self.catalog_loading {
            return;
        }
        self.catalog_loading = true;
        self.catalog_requested = true;
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let data = catalog::load(&root);
            let _ = tx.send(Event::CatalogLoaded(root, data));
            ctx.request_repaint();
        });
    }
    #[cfg(feature = "launcher-mods")]
    fn mods(&mut self, ui: &mut egui::Ui) {
        ui.heading(RichText::new("Mods").size(31.).strong());
        ui.add_space(6.);
        if let Some(b) = self.builds.get(self.selected) {
            ui.small(
                RichText::new(format!("Selected version: {}", friendly_version(&b.label)))
                    .color(MUTED),
            );
        }
        ui.add_space(4.);
        tab_bar(
            ui,
            self.page_width,
            &["Discover", "Installed & local"],
            &mut self.mod_tab,
        );
        if self.builds.is_empty() {
            ui.label(RichText::new("No game version found under bin: nothing to add mods to.").color(MUTED));
            return;
        }
        self.mod_question(ui.ctx());
        // What the selected version's program cannot run is known before a button is pressed.
        if let Some(b) = self.builds.get(self.selected) {
            if self.mod_blocks.as_ref().map(|(path, _)| path) != Some(&b.path) {
                self.mod_blocks = Some((b.path.clone(), mods::blocks(&b.path)));
            }
        }
        if self.mod_tab == "Discover" {
            if !self.catalog_requested {
                self.refresh_catalog(ui.ctx());
            }
            ui.horizontal_wrapped(|ui| {
                let width = (ui.available_width() - 520.).clamp(160., 520.);
                ui.add(text_field(
                    &mut self.catalog_query,
                    "Search mods, authors, tags…",
                    width,
                ));
                egui::ComboBox::from_id_salt("catalog-source")
                    .width(130.)
                    .selected_text(self.catalog_source)
                    .show_ui(ui, |ui| {
                        for src in ["All sources", catalog::OWN_NAME]
                            .into_iter()
                            .chain(catalog::sources())
                        {
                            ui.selectable_value(&mut self.catalog_source, src, src);
                        }
                    });
                egui::ComboBox::from_id_salt("catalog-sort")
                    .width(140.)
                    .selected_text(self.catalog_sort)
                    .show_ui(ui, |ui| {
                        for by in catalog::SORTS {
                            ui.selectable_value(&mut self.catalog_sort, by, by);
                        }
                    });
                if ui
                    .add_enabled(!self.catalog_loading, egui::Button::new("Refresh"))
                    .clicked()
                {
                    self.refresh_catalog(ui.ctx());
                }
            });
            let q = self.catalog_query.to_lowercase();
            // The categories are those of what the source and the search leave, so that a number
            // on one is what a click on it shows.
            // One card for a mod: what the catalogues list of a mod VIr installs itself is on
            // VIr's own card.
            let (own, rest) = catalog::fold(
                mods::CATALOG.iter().map(own_entry).collect(),
                &self.catalog_rows,
            );
            let found: Vec<&catalog::Entry> = own
                .iter()
                .chain(&rest)
                .filter(|e| catalog::matches(e, self.catalog_source, &q))
                .collect();
            let categories = catalog::categories(&found);
            if !categories
                .iter()
                .any(|(c, _)| catalog::same_category(c, &self.catalog_category))
            {
                self.catalog_category.clear();
            }
            let found = found.len();
            let shown = |e: &&catalog::Entry| {
                catalog::matches(e, self.catalog_source, &q)
                    && catalog::in_category(e, &self.catalog_category)
            };
            // A mod VIr installs itself that no catalogue lists has no category: it shows
            // with "All".
            let built_in: Vec<catalog::Entry> = own.iter().filter(shown).cloned().collect();
            let mut rows: Vec<catalog::Entry> = rest.iter().filter(shown).cloned().collect();
            catalog::sort(&mut rows, self.catalog_sort);
            if !categories.is_empty() {
                ui.add_space(2.);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6., 6.);
                    if chip(ui, self.catalog_category.is_empty(), &format!("All  {found}")) {
                        self.catalog_category.clear();
                    }
                    // The ten fullest; the rest are found by searching for their name.
                    for (name, count) in categories.iter().take(10) {
                        let on = !self.catalog_category.is_empty()
                            && catalog::same_category(name, &self.catalog_category);
                        if chip(ui, on, &format!("{}  {count}", capitalised(name))) {
                            self.catalog_category = if on { String::new() } else { name.clone() };
                        }
                    }
                });
                ui.add_space(2.);
            }
            // Nothing is said of lists that came in. While they are fetched that is shown; a
            // list that could not be fetched is named in one line, the reasons in its hover text.
            if self.catalog_loading {
                ui.horizontal(|ui| {
                    ui.add(egui::Spinner::new().size(12.));
                    ui.small(RichText::new("refreshing the public mod indexes…").color(MUTED));
                });
            } else if let Some(line) = catalog::trouble(&self.catalog_notices) {
                ui.small(RichText::new(line).color(WARN))
                    .on_hover_text(self.catalog_notices.join("\n"));
            }
            ui.add_space(2.);
            egui::ScrollArea::vertical()
                .id_salt("discover-mods")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    if built_in.is_empty() && rows.is_empty() {
                        ui.add_space(8.);
                        ui.label(
                            RichText::new(if self.catalog_loading && self.catalog_rows.is_empty() {
                                "Fetching the lists…"
                            } else if q.is_empty() {
                                "Nothing to show from this source."
                            } else {
                                "No mod matches the search."
                            })
                            .color(MUTED),
                        );
                    }
                    // One list: first what VIr installs itself, then the catalogues' entries.
                    let cards: Vec<catalog::Entry> = built_in.into_iter().chain(rows).collect();
                    // As many cards in a row as fit, three at most, all the same size.
                    const GAP: f32 = 10.;
                    let space = (self.page_width - 2.).max(1.);
                    let columns = (((space + GAP) / 330.).floor() as usize).clamp(1, 3);
                    let width = ((space - GAP * (columns as f32 - 1.)) / columns as f32).floor();
                    for line in cards.chunks(columns) {
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = GAP;
                            for e in line {
                                self.catalog_card(ui, e, width);
                            }
                        });
                        ui.add_space(GAP - ui.spacing().item_spacing.y);
                    }
                });
        } else {
            egui::ScrollArea::vertical()
                .id_salt("installed-mods")
                .auto_shrink([false, false])
                .show(ui, |ui| self.installed_mods(ui));
        }
    }
    /// One catalogue entry: what it is, who made it, how it is rated, and what can be done with it.
    #[cfg(feature = "launcher-mods")]
    fn catalog_card(&mut self, ui: &mut egui::Ui, e: &catalog::Entry, width: f32) {
        const MARGIN: f32 = 14.;
        // Room for a name, the line under it, two lines of description, the facts and the
        // buttons: at 134 the buttons stood on the facts of a card with two lines.
        const HEIGHT: f32 = 146.;
        let recipe = e
            .recipe
            .as_ref()
            .and_then(|id| mods::CATALOG.iter().find(|m| m.id == id))
            .copied();
        let foreign = e.source == catalog::VM_NAME;
        // The version of it that is installed in the selected game version, if one is.
        let installed = recipe.and_then(|m| {
            self.installed
                .iter()
                .find(|i| i.id == m.id)
                .map(|i| i.tag.clone())
        });
        // Why it cannot be installed: the selected game version cannot run it, or what is
        // installed there does not go with it. Said on the card, not after a click.
        let blocked = recipe.and_then(|m| {
            let unfit = self.mod_blocks.as_ref().and_then(|(_, all)| all.get(m.id));
            unfit
                .map(|reason| format!("Not for this game version: {reason}"))
                .or_else(|| mods::conflict(m, &self.installed))
        });
        egui::Frame::new()
            .fill(PANEL)
            // What VIr installs itself is outlined in the launcher's colour.
            .stroke(egui::Stroke::new(
                1.0_f32,
                if recipe.is_some() {
                    PRIMARY.gamma_multiply(0.6)
                } else {
                    BORDER
                },
            ))
            .inner_margin(MARGIN)
            .show(ui, |ui| {
                ui.vertical(|ui| {
                    let inner = (width - 2. * MARGIN - 2.).max(1.);
                    ui.set_width(inner);
                    ui.set_height(HEIGHT);
                    ui.spacing_mut().item_spacing.y = 4.;
                    ui.add(
                        egui::Label::new(RichText::new(clean(&e.name)).size(17.).strong())
                            .truncate(),
                    );
                    let (by, facts) = card_lines(e, installed.as_deref());
                    ui.add(egui::Label::new(RichText::new(by).small().color(MUTED)).truncate());
                    // Two lines of what it says of itself; the rest is on its page.
                    let mut text = egui::text::LayoutJob::simple(
                        clean(&e.summary),
                        egui::FontId::proportional(13.5),
                        TEXT,
                        inner,
                    );
                    text.wrap.max_rows = 2;
                    text.wrap.overflow_character = Some('…');
                    hover_label(ui, egui::Label::new(text), None);
                    if let Some(reason) = &blocked {
                        // In place of the facts: it cannot be installed here, and why.
                        hover_label(
                            ui,
                            egui::Label::new(RichText::new(reason).small().color(WARN)).truncate(),
                            None,
                        );
                    } else if !facts.is_empty() {
                        let more = format!("{}\n{}", facts.join(" · "), clean(&e.compatibility));
                        hover_label(
                            ui,
                            egui::Label::new(RichText::new(facts.join(" · ")).small().color(
                                if recipe.is_some() { ACCENT } else { MUTED },
                            ))
                            .truncate(),
                            Some(&more),
                        );
                    }
                    ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
                        ui.horizontal(|ui| {
                            if let Some(m) = recipe {
                                if ui
                                    .add_enabled(
                                        blocked.is_none(),
                                        egui::Button::new(if installed.is_some() {
                                            "Update"
                                        } else {
                                            "Install"
                                        })
                                        .fill(PRIMARY),
                                    )
                                    .on_hover_text("From the author's own releases.")
                                    .on_disabled_hover_text(blocked.as_deref().unwrap_or_default())
                                    .clicked()
                                {
                                    self.ask_mod(m.name, move |root, build| {
                                        Ok(format!(
                                            "{} {} installed",
                                            m.name,
                                            mods::install(root, build, m)?
                                        ))
                                    });
                                }
                                if installed.is_some() && ui.button("Disable").clicked() {
                                    self.mod_job(ui.ctx(), move |root, build| {
                                        mods::remove(root, build, m)?;
                                        Ok(format!("{} disabled; package retained", m.name))
                                    });
                                }
                            } else if !foreign {
                                if ui.button("Install package…").on_hover_text("Select a downloaded native DLL, ASI or ZIP. VIr validates and installs the package for this game version.").clicked(){
                                    if let Some(source)=rfd::FileDialog::new().add_filter("Native mod package",&["dll","asi","zip"]).pick_file(){
                                        let name=source.file_name().unwrap_or_default().to_string_lossy().into_owned();
                                        self.ask_mod(name,move|root,build|{
                                            mods::import_local(root,build,&source)?;
                                            Ok("Mod installed".into())
                                        });
                                    }
                                }
                            }
                            ui.hyperlink_to("Open its page", &e.page);
                            if foreign {
                                ui.small(RichText::new("needs the Vice Mods loader").color(WARN))
                                    .on_hover_text(
                                        "Made for the loader of the Vice Mods site, which starts \
                                         the game its own way. VIr cannot start that loader yet.",
                                    );
                            }
                        });
                    });
                });
            });
    }
    #[cfg(feature = "launcher-mods")]
    fn managed_card(&mut self, ui: &mut egui::Ui, m: mods::Mod) {
        let version = self
            .installed
            .iter()
            .find(|i| i.id == m.id)
            .map(|i| i.tag.clone());
        let card_width = (self.page_width - 30.).max(1.);
        egui::Frame::new()
            .fill(PANEL)
            .stroke(egui::Stroke::new(1.0_f32, BORDER))
            .inner_margin(14)
            .show(ui, |ui| {
                ui.set_width(card_width);
                ui.set_max_width(card_width);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(m.name).size(18.).strong());
                    if let Some(version) = &version {
                        ui.small(RichText::new(version).color(ACCENT));
                    }
                });
                ui.small(format!("{} · {}", m.description, m.repo));
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add(
                            egui::Button::new(if version.is_some() {
                                "Update"
                            } else {
                                "Install"
                            })
                            .fill(PRIMARY),
                        )
                        .clicked()
                    {
                        self.ask_mod(m.name, move |root, build| {
                            Ok(format!(
                                "{} {} installed",
                                m.name,
                                mods::install(root, build, m)?
                            ))
                        });
                    }
                    if version.is_some() && ui.button("Disable").clicked() {
                        self.mod_job(ui.ctx(), move |root, build| {
                            mods::remove(root, build, m)?;
                            Ok(format!("{} disabled; package retained", m.name))
                        });
                    }
                    ui.hyperlink_to(
                        "Author repository",
                        format!("https://github.com/{}", m.repo),
                    );
                });
            });
        ui.add_space(4.);
    }
    #[cfg(feature = "launcher-mods")]
    fn installed_mods(&mut self, ui: &mut egui::Ui) {
        // What the "Kept versions" control does is said where one is on the page, once.
        if mods::CATALOG
            .iter()
            .any(|m| self.cached_mods.get(m.id).is_some_and(|kept| !kept.is_empty()))
        {
            ui.small("A disabled mod stays on disk: choosing one of its kept versions checks it again and turns it on.");
        }
        let mut shown = 0;
        for &m in mods::CATALOG {
            // Only what is installed, or was and is kept: the rest is under Discover.
            let is_installed = self.installed.iter().any(|i| i.id == m.id);
            let versions = self.cached_mods.get(m.id).cloned().unwrap_or_default();
            if !is_installed && versions.is_empty() {
                continue;
            }
            shown += 1;
            if is_installed {
                self.managed_card(ui, m);
            } else {
                ui.label(format!("{} (disabled, kept on disk)", m.name));
            }
            if !versions.is_empty() {
                let active = self
                    .installed
                    .iter()
                    .find(|i| i.id == m.id)
                    .map(|i| i.tag.clone());
                ui.horizontal(|ui|{
                    ui.small(RichText::new("Kept versions").color(MUTED));
                    egui::ComboBox::from_id_salt(("cached",m.id)).selected_text(active.as_deref().unwrap_or("Disabled")).show_ui(ui,|ui|{
                        for tag in versions {
                            let selected=active.as_deref()==Some(&tag);
                            if ui.add_enabled(!selected,egui::Button::new(&tag)).clicked(){
                                self.ask_mod(format!("{} {tag}",m.name),move|root,build|{
                                    mods::activate(root,build,m,&tag)?;
                                    Ok(format!("{} {} activated",m.name,tag))
                                });
                            }
                        }
                    });
                });
            }
        }
        if shown == 0 {
            ui.add_space(4.);
            ui.label(RichText::new("Nothing installed yet. Discover has what there is.").color(MUTED));
        }
        // A line as wide as the cards above it (a separator would run on to the scroll bar).
        ui.add_space(4.);
        let (line, _) =
            ui.allocate_exact_size(egui::vec2(self.page_width, 1.), egui::Sense::hover());
        ui.painter().hline(
            line.x_range(),
            line.center().y,
            egui::Stroke::new(1.0_f32, BORDER),
        );
        ui.add_space(4.);
        ui.label("Local mods");
        for p in self.local_mods.clone() {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    p.file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned(),
                );
                if ui.button("Remove").clicked() {
                    self.mod_job(ui.ctx(), move |root, build| {
                        mods::remove_local(root, build, &p)?;
                        Ok("Local mod removed".into())
                    });
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            let width = (ui.available_width() - 250.).clamp(140., 600.);
            ui.add(text_field(&mut self.mod_path, "DLL, ASI or ZIP", width));
            if ui.button("Browse…").clicked() {
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter("Native plugins and ZIP packages", &["dll", "asi", "zip"])
                    .pick_file()
                {
                    self.mod_path = p.display().to_string();
                }
            }
            if ui
                .add_enabled(!self.mod_path.trim().is_empty(), egui::Button::new("+ Add mod"))
                .clicked()
            {
                let source = PathBuf::from(self.mod_path.trim().trim_matches('"'));
                let name = source
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                self.ask_mod(name, move |root, build| {
                    mods::import_local(root, build, &source)?;
                    Ok("Local mod installed".into())
                });
            }
        });
    }
    fn history(&mut self, ui: &mut egui::Ui) {
        if self.report.is_some() {
            self.report_page(ui);
            return;
        }
        ui.heading(RichText::new("Run history").size(31.0).strong());
        ui.add_space(10.);
        let width = self.page_width;
        ui.horizontal(|ui| {
            if ui.button("Refresh").clicked() {
                self.refresh_logs();
                self.note_runs(ui.ctx());
            }
            if let Some(logs) = self.root.as_ref().map(|root| root.join("logs")) {
                if ui
                    .add_enabled(logs.is_dir(), egui::Button::new("Open logs folder"))
                    .on_hover_text(format!("Every run writes a log to {}", logs.display()))
                    .clicked()
                {
                    if let Err(e) = show_in_folder(&logs) {
                        self.status = Status::error(format!("{e:#}"));
                    }
                }
            }
            ui.small(
                RichText::new(match self.logs.len() {
                    0 => "Nothing here yet".to_owned(),
                    1 => "1 log".to_owned(),
                    100 => "The 100 newest logs, newest first".to_owned(),
                    n => format!("{n} logs, newest first"),
                })
                .color(MUTED),
            );
        });
        ui.add_space(5.);
        let content_height = (ui.available_height() - 40.).max(80.);
        egui::Frame::new()
            .fill(PANEL)
            .stroke(egui::Stroke::new(1.0_f32, BORDER))
            .inner_margin(18)
            .show(ui, |ui| {
                ui.set_width((width - 38.).max(1.));
                ui.set_max_width((width - 38.).max(1.));
                if self.logs.is_empty() {
                    ui.label(
                        RichText::new("No runs yet. Press Play, and the first one tells its story here.")
                            .color(MUTED),
                    );
                    return;
                }
                egui::ScrollArea::vertical()
                    .id_salt("run-history")
                    .max_height(content_height)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        let row_width = (visible_width(ui) - 12.).max(1.);
                        let mut open = None;
                        for run in &self.logs {
                            // One row: name at the left, then when, how large, and the button,
                            // each in a column of its own so the rows line up.
                            let (row, _) = ui.allocate_exact_size(
                                egui::vec2(row_width, 44.),
                                egui::Sense::hover(),
                            );
                            let button = egui::Rect::from_min_max(
                                egui::pos2(row.right() - 116., row.center().y - 19.),
                                egui::pos2(row.right(), row.center().y + 19.),
                            );
                            let size_right = button.left() - 16.;
                            let when_right = size_right - 84.;
                            let name_right = (when_right - 150.).max(row.left() + 1.);
                            let name = run
                                .path
                                .file_name()
                                .unwrap_or_default()
                                .to_string_lossy()
                                .into_owned();
                            let paint = ui.painter_at(row);
                            paint
                                .with_clip_rect(egui::Rect::from_min_max(
                                    row.left_top(),
                                    egui::pos2(name_right, row.bottom()),
                                ))
                                .text(
                                    row.left_center(),
                                    egui::Align2::LEFT_CENTER,
                                    &name,
                                    egui::FontId::proportional(15.),
                                    TEXT,
                                );
                            if let Some(time) = run.modified {
                                paint.text(
                                    egui::pos2(when_right, row.center().y),
                                    egui::Align2::RIGHT_CENTER,
                                    timestamp(time),
                                    egui::FontId::proportional(12.),
                                    MUTED,
                                );
                            }
                            paint.text(
                                egui::pos2(size_right, row.center().y),
                                egui::Align2::RIGHT_CENTER,
                                size_text(run.bytes),
                                egui::FontId::proportional(12.),
                                MUTED,
                            );
                            if ui
                                .put(button, egui::Button::new("Open report"))
                                .on_hover_text("How this run went: frame times, hitches, memory.")
                                .clicked()
                            {
                                open = Some(run.path.clone());
                            }
                            ui.separator();
                        }
                        if let Some(log) = open {
                            self.open_report(log, ui.ctx());
                        }
                    });
            });
    }
    /// One run's report, with the way back to the list and to the log itself.
    fn report_page(&mut self, ui: &mut egui::Ui) {
        let Some(page) = &self.report else {
            return;
        };
        let log = page.log.clone();
        let width = self.page_width;
        let mut back = false;
        let mut failed = None;
        ui.allocate_ui_with_layout(
            egui::vec2(width, 40.),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_width(width);
                back = ui.button("←  Run history").clicked();
                ui.add_space(6.);
                let name = log.file_stem().unwrap_or_default().to_string_lossy();
                let room = (ui.available_width() - 216.).max(80.);
                ui.allocate_ui_with_layout(
                    egui::vec2(room, 40.),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.set_width(room);
                        ui.add(egui::Label::new(RichText::new(name).size(24.).strong()).truncate());
                    },
                );
                // The log itself, in the program Windows opens logs with, and its folder.
                if ui
                    .button("Open log")
                    .on_hover_text(log.to_string_lossy())
                    .clicked()
                {
                    failed = open_with_windows(&log).err();
                }
                if ui
                    .button("Open folder")
                    .on_hover_text("The folder the game's logs are in.")
                    .clicked()
                {
                    failed = show_in_folder(&log).err();
                }
            },
        );
        ui.add_space(6.);
        let capture_possible = self.capture_possible;
        let mut open_log = false;
        if let Some(page) = &self.report {
            egui::ScrollArea::vertical()
                .id_salt("report-scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| match &page.report {
                    None => {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(RichText::new("Reading the run…").color(MUTED));
                        });
                    }
                    Some(Err(e)) => {
                        ui.label(
                            RichText::new(format!("This run could not be read: {e}")).color(ERROR),
                        );
                    }
                    Some(Ok(r)) => open_log = report_view::show(ui, width, r, capture_possible),
                });
        }
        if open_log {
            failed = open_with_windows(&log).err();
        }
        if let Some(e) = failed {
            self.status = Status::error(format!("{e:#}"));
        }
        // A run still going: its report follows the log.
        if let Some(at) = self.report.as_ref().and_then(|page| page.again) {
            let now = Instant::now();
            if now >= at {
                if let Some(page) = self.report.as_mut() {
                    page.again = None;
                }
                self.read_report(log, ui.ctx());
            } else {
                ui.ctx().request_repaint_after(at - now);
            }
        }
        if back {
            self.report = None;
        }
    }
}

impl eframe::App for Launcher {
    fn clear_color(&self, _: &egui::Visuals) -> [f32; 4] {
        [18. / 255., 17. / 255., 24. / 255., 1.]
    }
    fn update(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        while let Ok(event) = self.rx.try_recv() {
            match event {
                Event::Progress(status) => {
                    self.status = Status::info(status);
                }
                #[cfg(feature = "launcher-mods")]
                Event::CatalogLoaded(root, data) => {
                    if self.root.as_ref() == Some(&root) {
                        self.catalog_rows = data.entries;
                        self.catalog_notices = data.notices;
                        self.catalog_loading = false;
                    }
                }
                #[cfg(feature = "launcher-mods")]
                Event::ModsDone(result) => {
                    self.busy = false;
                    self.status = match result {
                        Ok(done) => Status::info(done),
                        Err(e) => Status::error(e),
                    };
                    if let Err(e) = self.select_build() {
                        self.status = Status::error(e);
                    }
                }
                Event::Loaded(result) => {
                    self.loading = false;
                    match result {
                        Ok(i) => {
                            remember_root(&i.root);
                            self.root_text = i.root.display().to_string();
                            #[cfg(feature = "launcher-mods")]
                            if self.root.as_ref() != Some(&i.root) {
                                self.catalog_rows.clear();
                                self.catalog_notices.clear();
                                self.catalog_requested = false;
                                self.catalog_loading = false;
                            }
                            self.root = Some(i.root);
                            self.builds = i.builds;
                            self.selected = i.selected;
                            self.settings = Some(i.settings);
                            self.values = i.values;
                            self.installed = i.installed;
                            #[cfg(feature = "launcher-mods")]
                            {
                                self.mod_blocks = None;
                            }
                            self.local_mods = i.local;
                            self.cached_mods = i.cached;
                            self.logs = i.logs;
                            self.last_bench = i.last_bench;
                            self.profile = i.profile;
                            self.capture_possible =
                                self.root.as_deref().is_some_and(capture_available);
                            self.dirty.clear();
                            self.status = Status::default();
                            self.report = None;
                            self.note_runs(ctx);
                        }
                        Err(e) => self.status = Status::error(e),
                    }
                }

                Event::Report(log, result) => {
                    if let Ok(r) = &result {
                        if let Some(note) = run_note(r) {
                            self.run_notes.insert(log.clone(), note);
                        }
                    }
                    if let Some(page) = self.report.as_mut().filter(|page| page.log == log) {
                        // A run still going is read again while its log grows.
                        page.again = matches!(&result, Ok(r) if r.end == report::End::Running)
                            .then(|| Instant::now() + Duration::from_secs(5));
                        page.report = Some(result);
                    }
                }
                Event::Hardware(hw, rr) => {
                    self.hardware = hw;
                    self.rr_gpu = rr;
                }
                Event::Running(log) => {
                    self.status = Status::info("Game running. Have a good one.");
                    if !self.benchmarking {
                        self.dirty.clear();
                    }
                    self.log = Some(log);
                }
                Event::End(result) => {
                    self.busy = false;
                    let played = result.is_ok() && !self.benchmarking;
                    self.status = match result {
                        Ok(()) if self.benchmarking => Status::info("Benchmark finished"),
                        Ok(()) => Status::info("Welcome back. Here is how that run went."),
                        Err(e) => Status::error(e),
                    };
                    if let Some(path) = &self.settings {
                        if let Ok(values) = launcher_file::read(path) {
                            self.values = values;
                        }
                    }
                    self.benchmarking = false;
                    self.refresh_logs();
                    // Back from the game: its report.
                    if let (true, Some(log)) = (played, self.log.clone()) {
                        self.open_report(log, ctx);
                    }
                    self.note_runs(ctx);
                }
            }
        }
        if self.loading {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        if self.busy {
            ctx.request_repaint_after(Duration::from_millis(200));
            if ctx.input(|i| i.viewport().close_requested()) {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                self.status = Status::error("Close the game before closing VIr.");
            }
        }
        egui::TopBottomPanel::top("nav")
            .exact_height(76.)
            .frame(egui::Frame::new().fill(RAIL))
            .show(ctx, |ui| {
                // Layout exactly once in viewport coordinates. Nested RTL/horizontal
                // UIs may grow their minimum size beyond the window.
                let bounds = ui.max_rect().intersect(ui.clip_rect());
                let (r, _) =
                    ui.allocate_exact_size(egui::vec2(bounds.width(), 76.), egui::Sense::hover());
                let r = r.intersect(bounds);
                let paint = ui.painter_at(r);
                let pt = |x: f32, y: f32| r.min + egui::vec2(x, y);
                let brand = egui::Rect::from_min_max(pt(0., 0.), pt(132., 76.));
                // Mouse only: the drag areas are no stops for the Tab key.
                let drag = ui.interact(
                    brand,
                    ui.id().with("brand-drag"),
                    egui::Sense::CLICK | egui::Sense::DRAG,
                );
                if drag.drag_started() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                }
                let maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
                if drag.double_clicked() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized));
                }
                paint.add(egui::Shape::convex_polygon(
                    vec![
                        pt(26., 27.),
                        pt(34., 27.),
                        pt(47., 51.),
                        pt(45., 54.),
                        pt(41., 54.),
                    ],
                    ACCENT,
                    egui::Stroke::NONE,
                ));
                paint.add(egui::Shape::convex_polygon(
                    vec![pt(54., 27.), pt(59., 27.), pt(45., 54.), pt(41., 54.)],
                    ACCENT,
                    egui::Stroke::NONE,
                ));
                paint.add(egui::Shape::convex_polygon(
                    vec![pt(38., 27.), pt(45., 27.), pt(48., 34.), pt(44., 42.)],
                    PRIMARY,
                    egui::Stroke::NONE,
                ));
                paint.text(
                    pt(70., 34.),
                    egui::Align2::LEFT_CENTER,
                    "VIr",
                    egui::FontId::proportional(29.),
                    Color32::from_rgb(240, 237, 245),
                );
                paint.text(
                    pt(71., 56.),
                    egui::Align2::LEFT_CENTER,
                    VERSION,
                    egui::FontId::proportional(11.),
                    MUTED,
                );
                let controls_left = (r.right() - 144.).max(r.left());
                let nav_width =
                    ((controls_left - r.left() - 136.) / TABS.len() as f32).clamp(0., 104.);
                for (i, tab) in TABS.iter().copied().enumerate() {
                    let rect = egui::Rect::from_min_size(
                        pt(136. + i as f32 * nav_width, 0.),
                        egui::vec2(nav_width, 76.),
                    );
                    let response =
                        ui.interact(rect, ui.id().with(("nav", tab)), egui::Sense::click());
                    if response.clicked() {
                        self.tab = tab;
                    }
                    let active = self.tab == tab;
                    if response.hovered() {
                        paint.rect_filled(rect.shrink(2.), 0., HOVER);
                    }
                    if response.has_focus() {
                        focus_ring(&paint, rect.shrink(6.));
                    }
                    paint.text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        tab,
                        egui::FontId::proportional(15.),
                        if active { ACCENT } else { MUTED },
                    );
                    if active {
                        paint.line_segment(
                            [
                                rect.left_bottom() + egui::vec2(4., -2.),
                                rect.right_bottom() + egui::vec2(-4., -2.),
                            ],
                            egui::Stroke::new(3.0_f32, ACCENT),
                        );
                    }
                }
                let drag_rect = egui::Rect::from_min_max(
                    pt(136. + 4. * nav_width, 0.),
                    egui::pos2(controls_left, r.bottom()),
                );
                if drag_rect.width() > 0. {
                    let response = ui.interact(
                        drag_rect,
                        ui.id().with("header-drag"),
                        egui::Sense::CLICK | egui::Sense::DRAG,
                    );
                    if response.double_clicked() {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized));
                    } else if response.drag_started() {
                        ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                    }
                }
                for i in 0..3 {
                    let rect = egui::Rect::from_min_size(
                        egui::pos2(controls_left + i as f32 * 48., r.top()),
                        egui::vec2(48., 48.),
                    );
                    let response = ui.interact(
                        rect,
                        ui.id().with(("window-control", i)),
                        egui::Sense::click(),
                    );
                    if response.hovered() {
                        paint.rect_filled(
                            rect,
                            0.,
                            if i == 2 {
                                Color32::from_rgb(164, 48, 59)
                            } else {
                                HOVER
                            },
                        );
                    }
                    if response.has_focus() {
                        focus_ring(&paint, rect.shrink(6.));
                    }
                    let c = rect.center();
                    let stroke = egui::Stroke::new(1.5_f32, Color32::from_rgb(240, 237, 245));
                    match i {
                        0 => {
                            paint.line_segment(
                                [c + egui::vec2(-6., 0.), c + egui::vec2(6., 0.)],
                                stroke,
                            );
                            if response.clicked() {
                                ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true));
                            }
                        }
                        1 => {
                            let box_rect = egui::Rect::from_center_size(c, egui::vec2(11., 11.));
                            paint.rect_stroke(box_rect, 0., stroke, egui::StrokeKind::Inside);
                            if maximized {
                                paint.line_segment(
                                    [
                                        box_rect.left_top() + egui::vec2(3., -3.),
                                        box_rect.right_top() + egui::vec2(3., -3.),
                                    ],
                                    stroke,
                                );
                            }
                            if response.clicked() {
                                ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized));
                            }
                        }
                        _ => {
                            paint.line_segment(
                                [c + egui::vec2(-5., -5.), c + egui::vec2(5., 5.)],
                                stroke,
                            );
                            paint.line_segment(
                                [c + egui::vec2(-5., 5.), c + egui::vec2(5., -5.)],
                                stroke,
                            );
                            if response.clicked() {
                                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                            }
                        }
                    }
                }
            });
        // News goes away by itself; what went wrong stays until something else is said, and so
        // does what is still going on.
        if !self.status.error && !self.busy && !self.status.text.is_empty() {
            let shown = self.status.at.elapsed();
            if shown >= Duration::from_secs(6) {
                self.status = Status::default();
            } else {
                ctx.request_repaint_after(Duration::from_secs(6) - shown);
            }
        }
        // Reserve status space before the tab scroll areas consume the viewport.
        if !self.status.text.is_empty() {
            egui::TopBottomPanel::bottom("status")
                .frame(
                    egui::Frame::new()
                        .fill(RAIL)
                        .inner_margin(egui::Margin::symmetric(24, 8)),
                )
                .show(ctx, |ui| {
                    let colour = if self.status.error { ERROR } else { ACCENT };
                    ui.add(egui::Label::new(RichText::new(&self.status.text).color(colour)).wrap());
                });
        }
        egui::CentralPanel::default()
            .frame(
                // Less at the right: the pages keep 14 there themselves (`page_width`), room for
                // a list's scroll bar.
                egui::Frame::new().fill(BG).inner_margin(egui::Margin {
                    left: 34,
                    right: 20,
                    top: 26,
                    bottom: 26,
                }),
            )
            .show(ctx, |ui| {
                // A window wider than the content needs has it in the middle.
                let area = ui.available_rect_before_wrap();
                let spare = ((area.width() - CONTENT_MAX) / 2.).max(0.);
                let area = egui::Rect::from_min_max(
                    egui::pos2(area.left() + spare, area.top()),
                    egui::pos2(area.left() + spare + area.width().min(CONTENT_MAX), area.bottom()),
                );
                self.page_width = (area.width() - 14.).max(1.);
                ui.scope_builder(egui::UiBuilder::new().max_rect(area), |ui| {
                    if self.loading {
                        // The Library's own heading, so nothing jumps when the list arrives.
                        ui.heading(RichText::new("Library").size(31.0).strong());
                        ui.add_space(15.);
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(RichText::new("Reading installed game versions…").color(MUTED));
                        });
                    } else if self.game_setup.is_some() {
                        self.game_page(ui);
                    } else if self.root.is_none() {
                        ui.heading(RichText::new("Where is VIr?").size(27.).strong());
                        ui.add_space(10.);
                        ui.label("The launcher was started outside its folder. Choose the VIr folder: the one that has this launcher and a bin folder in it (not the game's own folder).");
                        ui.add_space(10.);
                        ui.horizontal(|ui|{
                            let width=(ui.available_width()-150.).max(200.);
                            ui.add(text_field(&mut self.root_text,"The VIr folder",width));
                            if ui.button("Browse…").clicked(){
                                let mut dialog=rfd::FileDialog::new().set_title("Select the VIr folder");
                                let current=PathBuf::from(&self.root_text);
                                if current.is_dir(){dialog=dialog.set_directory(current);}
                                if let Some(root)=dialog.pick_folder(){
                                    self.root_text=root.display().to_string();
                                    self.load_root(root,ctx);
                                }
                            }
                        });
                        if ui.add(egui::Button::new("Open").fill(PRIMARY)).clicked() {
                            let text=self.root_text.trim().trim_matches('"').to_owned();
                            if text.is_empty(){self.status=Status::error("Choose the VIr folder first.");}
                            else{self.load_root(PathBuf::from(text),ctx);}
                        }
                    } else {
                        ui.add_enabled_ui(!self.busy, |ui| match self.tab {
                            "Library" => {egui::ScrollArea::vertical().id_salt("library-scroll").auto_shrink([false,false]).show(ui,|ui|self.library(ui));},
                            "Settings" => self.graphics(ui),
                            #[cfg(feature = "launcher-mods")]
                            "Mods" => self.mods(ui),
                            _ => self.history(ui),
                        });
                    }
                });
            });
        // Last, so its cursor wins over that of whatever lies at the edge.
        resize_edges(ctx);
    }
}

/// The window has no frame of Windows' own, so no border to drag: the outer few pixels of the
/// launcher's picture resize it, as a frame would.
fn resize_edges(ctx: &egui::Context) {
    use egui::{CursorIcon, ResizeDirection as To};
    const EDGE: f32 = 6.;
    if ctx.input(|i| i.viewport().maximized.unwrap_or(false)) {
        return;
    }
    let Some(at) = ctx.input(|i| i.pointer.hover_pos()) else {
        return;
    };
    let window = ctx.screen_rect();
    let north = at.y < window.top() + EDGE;
    let south = at.y > window.bottom() - EDGE;
    let west = at.x < window.left() + EDGE;
    let east = at.x > window.right() - EDGE;
    let (to, cursor) = match (north, south, west, east) {
        (true, _, true, _) => (To::NorthWest, CursorIcon::ResizeNwSe),
        (true, _, _, true) => (To::NorthEast, CursorIcon::ResizeNeSw),
        (_, true, true, _) => (To::SouthWest, CursorIcon::ResizeNeSw),
        (_, true, _, true) => (To::SouthEast, CursorIcon::ResizeNwSe),
        (true, ..) => (To::North, CursorIcon::ResizeVertical),
        (_, true, ..) => (To::South, CursorIcon::ResizeVertical),
        (_, _, true, _) => (To::West, CursorIcon::ResizeHorizontal),
        (_, _, _, true) => (To::East, CursorIcon::ResizeHorizontal),
        _ => return,
    };
    ctx.set_cursor_icon(cursor);
    if ctx.input(|i| i.pointer.primary_pressed()) {
        ctx.send_viewport_cmd(egui::ViewportCommand::BeginResize(to));
    }
}

fn friendly_version(label: &str) -> String {
    let path = Path::new(label);
    let name = path
        .parent()
        .and_then(Path::file_name)
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| path.file_stem().unwrap_or_default())
        .to_string_lossy();
    if name == "play-one5" {
        return "One5 · play build".into();
    }
    if name == "vir-merged" {
        return "VIr · merged".into();
    }
    if name == "vir-native-launcher" {
        return "VIr · native launcher".into();
    }
    name.replace('-', " ")
}
/// A row of section tabs in a rail as wide as the page: Settings and Mods share it.
fn tab_bar(ui: &mut egui::Ui, width: f32, tabs: &[&'static str], current: &mut &'static str) {
    egui::Frame::new()
        .fill(RAIL)
        .stroke(egui::Stroke::new(1.0_f32, BORDER))
        .inner_margin(8)
        .show(ui, |ui| {
            ui.set_width((width - 18.).max(1.));
            ui.set_max_width((width - 18.).max(1.));
            ui.horizontal(|ui| {
                for &tab in tabs {
                    let active = *current == tab;
                    let response = ui.add(
                        egui::Button::new(RichText::new(tab).color(if active {
                            ACCENT
                        } else {
                            MUTED
                        }))
                        .fill(if active { HOVER } else { RAIL })
                        .stroke(egui::Stroke::NONE),
                    );
                    if response.clicked() {
                        *current = tab;
                    }
                    let r = response.rect;
                    if active {
                        ui.painter().line_segment(
                            [
                                egui::pos2(r.left() + 6., r.bottom() - 2.),
                                egui::pos2(r.right() - 6., r.bottom() - 2.),
                            ],
                            egui::Stroke::new(2.0_f32, ACCENT),
                        );
                    }
                    if response.has_focus() {
                        focus_ring(ui.painter(), r);
                    }
                }
            });
        });
}
/// Where the keyboard is, on the parts the launcher draws itself.
fn focus_ring(paint: &egui::Painter, rect: egui::Rect) {
    paint.rect_stroke(
        rect,
        0.,
        egui::Stroke::new(1.0_f32, ACCENT),
        egui::StrokeKind::Inside,
    );
}
/// A one-line text field as tall as the buttons beside it; `width` is the text's own.
/// A rounded choice in a row of them; the chosen one is filled. True when clicked.
#[cfg(feature = "launcher-mods")]
fn chip(ui: &mut egui::Ui, on: bool, text: &str) -> bool {
    let label = RichText::new(text).size(13.).color(if on { TEXT } else { MUTED });
    ui.add(
        egui::Button::new(label)
            .fill(if on { PRIMARY } else { PANEL })
            .stroke(egui::Stroke::new(1.0_f32, if on { PRIMARY } else { BORDER }))
            .corner_radius(13)
            .min_size(egui::vec2(0., 26.)),
    )
    .clicked()
}
/// One of the mods VIr installs itself, as a card of the list shows a catalogue's entry.
#[cfg(feature = "launcher-mods")]
fn own_entry(m: &mods::Mod) -> catalog::Entry {
    catalog::Entry {
        name: m.name.into(),
        summary: m.description.into(),
        source: catalog::OWN_NAME.into(),
        page: format!("https://github.com/{}", m.repo),
        // Found by its repository's name too; tags are searched and not shown.
        tags: m.repo.into(),
        author: m.repo.split('/').next().unwrap_or_default().into(),
        compatibility: "Installed by VIr from the author's releases".into(),
        recipe: Some(m.id.into()),
        ..catalog::Entry::default()
    }
}
/// The two small lines of a card: who made it, its version and the catalogues that list it;
/// then the facts, with the installed version first when there is one. `installed` is the
/// version in the selected game version.
///
/// Not said: that VIr installs it (the Install button does), "Built-in" as a source, and the
/// index's grade, which nothing on the page explains.
#[cfg(feature = "launcher-mods")]
fn card_lines(e: &catalog::Entry, installed: Option<&str>) -> (String, Vec<String>) {
    let mut by = Vec::new();
    if !e.author.is_empty() {
        by.push(format!("by {}", clean(&e.author)));
    }
    if !e.version.is_empty() {
        by.push(format!("version {}", clean(e.version.trim_start_matches('v'))));
    }
    let listed: Vec<&str> = e
        .source
        .split(", ")
        .filter(|source| !source.is_empty() && *source != catalog::OWN_NAME)
        .collect();
    if !listed.is_empty() {
        by.push(listed.join(", "));
    }
    let mut facts = Vec::new();
    if let Some(tag) = installed {
        facts.push(format!("installed: {}", clean(tag)));
    }
    if !e.category.is_empty() {
        facts.push(clean(&e.category));
    }
    if e.downloads > 0 {
        facts.push(format!("{} downloads", report_view::grouped(e.downloads)));
    }
    if e.ratings > 0 {
        facts.push(format!("rated {:.1} of 5 by {}", e.rating, e.ratings));
    }
    if !e.updated.is_empty() {
        facts.push(format!("changed {}", clean(&e.updated)));
    }
    if !e.dependencies.is_empty() {
        facts.push(format!("needs {}", clean(&e.dependencies)));
    }
    (by.join(" · "), facts)
}
/// A category's name as a label: its first letter large, "UI" as it is written.
#[cfg(feature = "launcher-mods")]
fn capitalised(word: &str) -> String {
    if word == "ui" {
        return "UI".into();
    }
    let mut letters = word.chars();
    match letters.next() {
        Some(first) => first.to_uppercase().chain(letters).collect(),
        None => String::new(),
    }
}
/// A catalogue's text on one line: it is other people's, and may hold line ends or control marks.
#[cfg(feature = "launcher-mods")]
fn clean(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .filter(|c| !c.is_control())
        .collect()
}
/// Draws a label that may be cut to its room, with one hover box at most.
///
/// egui opens a box with the whole text by itself whenever a label's text is cut; a hover text
/// set on top of that made two boxes, one under the other. So egui lays the label out and it is
/// painted here, and the one box is chosen by `hover_text`.
pub(crate) fn hover_label(
    ui: &mut egui::Ui,
    label: egui::Label,
    more: Option<&str>,
) -> egui::Response {
    let (at, galley, response) = label.layout_in_ui(ui);
    let cut = galley.elided;
    let whole = galley.text().to_owned();
    if ui.is_rect_visible(response.rect) {
        let colour = ui.visuals().text_color();
        // As egui paints a label: its text can be marked and copied, as before.
        if ui.style().interaction.selectable_labels {
            egui::text_selection::LabelSelectionState::label_text_selection(
                ui,
                &response,
                at,
                galley,
                colour,
                egui::Stroke::NONE,
            );
        } else {
            ui.painter()
                .add(egui::epaint::TextShape::new(at, galley, colour));
        }
    }
    match hover_text(&whole, cut, more) {
        Some(text) => response.on_hover_text(text),
        None => response,
    }
}
/// What the one hover box of a label says, if it has one: `more` when that says something the
/// label does not, else the whole text when the label is cut. A box that only repeats what can
/// be read on the label is not opened.
fn hover_text<'a>(shown: &'a str, cut: bool, more: Option<&'a str>) -> Option<&'a str> {
    match more {
        Some(more) if more != shown => Some(more),
        _ => cut.then_some(shown),
    }
}
fn text_field<'a>(text: &'a mut String, hint: &str, width: f32) -> egui::TextEdit<'a> {
    egui::TextEdit::singleline(text)
        .hint_text(hint.to_owned())
        .desired_width(width)
        .margin(egui::Margin::symmetric(10, 9))
}
/// Opens a file as a double click would.
fn open_with_windows(path: &Path) -> Result<()> {
    // `start` takes its first quoted argument for a title.
    Command::new("cmd")
        .args(["/c", "start", ""])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(NO_WINDOW)
        .spawn()
        .map(drop)
        .with_context(|| format!("Could not open {}", path.display()))
}
/// Opens the folder a file is in, with the file marked; a folder is opened itself.
fn show_in_folder(path: &Path) -> Result<()> {
    let mut explorer = Command::new("explorer.exe");
    if path.is_dir() {
        explorer.arg(path);
    } else {
        let mut select = std::ffi::OsString::from("/select,\"");
        select.push(path);
        select.push("\"");
        explorer.raw_arg(select);
    }
    explorer
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map(drop)
        .with_context(|| format!("Could not open the folder of {}", path.display()))
}

fn visible_width(ui: &egui::Ui) -> f32 {
    ui.available_width()
        .min(ui.clip_rect().right() - ui.max_rect().left())
        .max(1.)
}
fn dashboard_card(ui: &mut egui::Ui, width: f32, contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(PANEL)
        .stroke(egui::Stroke::new(1.0_f32, BORDER))
        .inner_margin(22)
        .show(ui, |ui| {
            ui.set_width((width - 46.).max(1.));
            ui.set_max_width((width - 46.).max(1.));
            contents(ui);
        });
}
fn fmt_stat(v: Option<f64>) -> String {
    v.map(|x| format!("{x:.1}")).unwrap_or("—".into())
}

/// Started by a double click, the program has a console window of its own (the same file is the
/// engine, a console program). The launcher gives it back at once; a console shared with the
/// prompt it was started from is left alone.
fn leave_console() {
    use windows_sys::Win32::System::Console::{FreeConsole, GetConsoleProcessList};
    let mut ids = [0u32; 2];
    // SAFETY: the buffer holds the two ids its length says.
    if unsafe { GetConsoleProcessList(ids.as_mut_ptr(), 2) } == 1 {
        // SAFETY: no pointer is passed.
        unsafe { FreeConsole() };
    }
}

pub fn run(root: Option<PathBuf>) -> Result<()> {
    leave_console();
    mark_launcher();
    let root = root.or_else(find_root);
    let mut viewport = egui::ViewportBuilder::default()
        .with_inner_size([1200., 760.])
        // The smallest window that shows the whole Library page.
        .with_min_inner_size([1000., 700.])
        .with_decorations(false)
        .with_resizable(true);
    // For tests that look at the window while somebody works at the PC: it is shown without
    // being made the active window, so it takes no keyboard input from another program.
    if std::env::var_os("VIR_LAUNCHER_INACTIVE").is_some_and(|v| v == "1") {
        viewport = viewport.with_active(false);
    }
    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    let started = eframe::run_native(
        "VIr",
        options,
        Box::new(move |cc| Ok(Box::new(Launcher::new(cc, root)))),
    )
    .map_err(|e| anyhow::anyhow!("{e}"));
    // A window program has nowhere else to say that its window could not be made.
    if let Err(e) = &started {
        rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title("VIr")
            .set_description(format!(
                "The VIr launcher could not open its window: {e}\n\nIt needs a graphics driver with OpenGL 2.0 or newer."
            ))
            .show();
    }
    started
}

#[cfg(test)]
mod tests {
    use super::*;
    /// How many hover boxes are open once the pointer has rested on what `add` draws, in room
    /// 120 points wide.
    fn hover_boxes(add: impl Fn(&mut egui::Ui) -> egui::Response) -> usize {
        let ctx = egui::Context::default();
        let over = std::cell::Cell::new(egui::Pos2::ZERO);
        let mut open = 0;
        for frame in 0..8 {
            let mut input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(400., 300.),
                )),
                // A second a frame: the pointer has rested longer than a box waits to open.
                time: Some(frame as f64),
                ..Default::default()
            };
            if frame == 1 {
                input.events.push(egui::Event::PointerMoved(over.get()));
            }
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    // A panel's own width cannot be made smaller: the room is a part of it.
                    let part = ui.allocate_ui(egui::vec2(120., 30.), |ui| add(ui));
                    over.set(part.inner.rect.center());
                });
            });
            open = ctx.memory(|m| {
                m.areas()
                    .visible_layer_ids()
                    .iter()
                    .filter(|layer| layer.order == egui::Order::Tooltip)
                    .count()
            });
        }
        open
    }
    #[test]
    fn a_label_has_one_hover_box_at_most() {
        const LONG: &str = "A description that is a good deal longer than the room it is given";
        // What the launcher did, as the control: a cut label and its own text again.
        let twice = hover_boxes(|ui| ui.add(egui::Label::new(LONG).truncate()).on_hover_text(LONG));
        assert_eq!(twice, 2, "the control no longer shows the fault");
        // Cut, with the same text or none of its own: one box.
        assert_eq!(hover_boxes(|ui| hover_label(ui, egui::Label::new(LONG).truncate(), Some(LONG))), 1);
        assert_eq!(hover_boxes(|ui| hover_label(ui, egui::Label::new(LONG).truncate(), None)), 1);
        // Cut, with something else to say: still one.
        assert_eq!(hover_boxes(|ui| hover_label(ui, egui::Label::new(LONG).truncate(), Some("More."))), 1);
        // Not cut: nothing that only repeats it, one box when there is more to say.
        assert_eq!(hover_boxes(|ui| hover_label(ui, egui::Label::new("Short").truncate(), Some("Short"))), 0);
        assert_eq!(hover_boxes(|ui| hover_label(ui, egui::Label::new("Short").truncate(), None)), 0);
        assert_eq!(hover_boxes(|ui| hover_label(ui, egui::Label::new("Short").truncate(), Some("More."))), 1);
        // Two lines at most, as a card's description: one box when lines are left out.
        let two_lines = |text: &'static str| {
            move |ui: &mut egui::Ui| {
                let mut job = egui::text::LayoutJob::simple(
                    text.into(),
                    egui::FontId::proportional(13.5),
                    TEXT,
                    120.,
                );
                job.wrap.max_rows = 2;
                hover_label(ui, egui::Label::new(job), None)
            }
        };
        let longer: &'static str = Box::leak(LONG.repeat(3).into_boxed_str());
        assert_eq!(hover_boxes(two_lines(longer)), 1);
        assert_eq!(hover_boxes(two_lines("Short")), 0);
    }
    #[cfg(feature = "launcher-mods")]
    #[test]
    fn a_card_says_what_a_player_can_use() {
        // What VIr installs itself, listed by no catalogue: who made it, and no more.
        let own = own_entry(&mods::CATALOG[0]);
        let (by, facts) = card_lines(&own, None);
        assert_eq!(by, format!("by {}", own.author));
        assert!(facts.is_empty(), "{facts:?}");
        assert_eq!(card_lines(&own, Some("v1.2")).1, ["installed: v1.2"]);
        // With what two catalogues know of it: their names, not "Built-in"; version, downloads
        // and the day of the last change are kept.
        let hook = mods::CATALOG.iter().find(|m| m.id == "vicehook").unwrap();
        let listed = [
            catalog::Entry {
                source: catalog::SH_NAME.into(),
                recipe: Some("vicehook".into()),
                version: "v0.3.2".into(),
                downloads: 185,
                updated: "2026-12-05".into(),
                category: "script".into(),
                ..catalog::Entry::default()
            },
            catalog::Entry {
                source: catalog::INDEX_NAME.into(),
                recipe: Some("vicehook".into()),
                version: "0.3.0".into(),
                grade: "B".into(),
                updated: "2026-12-01".into(),
                category: "tools".into(),
                ..catalog::Entry::default()
            },
        ];
        let (cards, rest) = catalog::fold(vec![own_entry(hook)], &listed);
        assert!(rest.is_empty());
        let (by, facts) = card_lines(&cards[0], None);
        assert_eq!(by, "by 0x000NULL · version 0.3.2 · mods.sh, GitHub index");
        assert_eq!(facts, ["script, tools", "185 downloads", "changed 2026-12-05"]);
        assert_eq!(cards[0].page, "https://github.com/0x000NULL/vicehook");
        // A catalogue's own card: its source stays, the index's grade is not said.
        let (by, facts) = card_lines(&listed[1], None);
        assert_eq!(by, "version 0.3.0 · GitHub index");
        assert_eq!(facts, ["tools", "changed 2026-12-01"]);
        // Searched for by its repository's name, as before.
        assert!(catalog::matches(&cards[0], "All sources", "0x000null/vicehook"));
    }
    #[test]
    fn the_hover_box_says_what_the_label_does_not() {
        assert_eq!(hover_text("Label", false, None), None);
        assert_eq!(hover_text("Label", false, Some("Label")), None);
        assert_eq!(hover_text("Label", true, None), Some("Label"));
        assert_eq!(hover_text("Label", true, Some("Label")), Some("Label"));
        assert_eq!(hover_text("Label", false, Some("About it")), Some("About it"));
        assert_eq!(hover_text("Label", true, Some("About it")), Some("About it"));
    }
    #[test]
    fn preset_tracks_only_real_changes_and_preserves_other_edits() {
        let saved = preset_values(3, true);
        let mut dirty = Values::new();
        stage_preset(&saved, &mut dirty, 3, true);
        assert!(dirty.is_empty());
        dirty.insert("language".into(), "fr".into());
        stage_preset(&saved, &mut dirty, 4, true);
        assert_eq!(dirty.len(), 3);
        assert_eq!(dirty["upscaler_mode"], "native");
        assert_eq!(dirty["upscaler_sharpening"], "off");
        stage_preset(&saved, &mut dirty, 3, true);
        assert_eq!(dirty, Values::from([("language".into(), "fr".into())]));
        stage_setting(&saved, &mut dirty, "language".into(), "default".into());
        assert!(dirty.is_empty());
    }

    #[test]
    fn presets_use_only_actual_engine_choices() {
        for i in 0..PRESETS.len() {
            for rr in [false, true] {
                for (key, value) in preset_values(i, rr) {
                    let def = SETTINGS.iter().find(|d| d.key == key).unwrap();
                    assert!(def.choices.iter().any(|c| c.text == value), "{key}={value}");
                }
            }
        }
    }
    #[test]
    fn measuring_switches_are_off_unless_a_profile_asks() {
        let env_of = |profile: Option<&profiles::Profile>| -> Values {
            let cmd = launch_command(&Launch {
                root: Path::new("root"),
                build: Path::new("root/bin/vir-x/vir.exe"),
                exe: Path::new("root/bin/vir-x/vir.exe"),
                title: Path::new("game.exe"),
                console: Console::Menu,
                profile,
                cache: Path::new("cache"),
                data: Path::new("data"),
                benchmark: false,
                has_sixm: false,
            })
            .unwrap();
            cmd.get_envs()
                .filter_map(|(k, v)| {
                    Some((
                        k.to_string_lossy().into_owned(),
                        v?.to_string_lossy().into_owned(),
                    ))
                })
                .collect()
        };
        let unprofiled = env_of(None);
        assert_eq!(unprofiled["LARP_CARD_TIMES"], "0");
        assert_eq!(unprofiled["LARP_OVERLAP_PROBE"], "0");
        let asks = profiles::Profile {
            name: "Play-VIr-x.cmd".into(),
            env: [("LARP_CARD_TIMES".to_owned(), "1".to_owned())].into(),
            stream_budget: None,
            removed: Vec::new(),
        };
        let profiled = env_of(Some(&asks));
        assert_eq!(profiled["LARP_CARD_TIMES"], "1");
        assert_eq!(profiled["LARP_OVERLAP_PROBE"], "0");
    }
    #[test]
    fn the_console_is_passed_only_when_chosen() {
        let args_of = |console, has_sixm| -> Vec<String> {
            launch_command(&Launch {
                root: Path::new("root"),
                build: Path::new("root/bin/vir.exe"),
                exe: Path::new("root/bin/vir.exe"),
                title: Path::new("game.exe"),
                console,
                profile: None,
                cache: Path::new("cache"),
                data: Path::new("data"),
                benchmark: false,
                has_sixm,
            })
            .unwrap()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
        };
        assert_eq!(args_of(Console::Menu, false), ["run", "game.exe", "--execute", "--", "-skipToIIS"]);
        assert!(args_of(Console::SeriesS, false).join(" ").contains("--console series-s"));
        assert!(args_of(Console::SeriesX, false).join(" ").contains("--console series-x"));
        assert!(args_of(Console::Menu, true).join(" ").contains("--console series-x"));
    }
    #[test]
    fn a_folder_that_is_not_there_yet_is_compared_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("data");
        // A first start: the saves folder is made by the game.
        assert!(same_folder(&data, &dir.path().join("DATA\\")));
        assert!(!same_folder(&data, &dir.path().join("data-2")));
        fs::create_dir_all(&data).unwrap();
        assert!(same_folder(&data, &dir.path().join("bin\\..\\data")) || !dir.path().join("bin").exists());
        fs::create_dir_all(dir.path().join("bin")).unwrap();
        assert!(same_folder(&data, &dir.path().join("bin\\..\\data")));
    }

    #[test]
    fn a_launcher_is_told_from_a_game_of_the_same_name() {
        let all: Vec<Running> = [
            ("explorer.exe", 5),
            // The release: the launcher at the top of the package, the game under bin.
            ("VIr.exe", 10),
            ("VIr.exe", 12),
            ("VIr-Launcher-Polish.exe", 13),
            ("cargo.exe", 14),
            ("vir.exe", 11),
        ]
        .into_iter()
        .map(|(name, pid)| Running { name: name.into(), pid })
        .collect();
        // Seen from launcher 10, with a second launcher 12 open: the game is 11.
        let marked = |pid| pid == 10 || pid == 12;
        assert_eq!(game_among(&all, 10, marked).map(|p| p.pid), Some(11));
        // No game: two launchers alone do not hold each other up.
        assert!(game_among(&all[..5], 10, marked).is_none());
        // A program of that name without the mark is taken for a game: an older launcher too.
        assert_eq!(game_among(&all[..5], 10, |_| false).map(|p| p.pid), Some(12));

        // The mark itself, with real processes: this one holds it, a child does not.
        mark_launcher();
        assert!(is_launcher(std::process::id()));
        let mut child = Command::new("cmd")
            .args(["/c", "pause"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .creation_flags(NO_WINDOW)
            .spawn()
            .unwrap();
        assert!(!is_launcher(child.id()));
        let listed = running().unwrap();
        assert!(listed.iter().any(|p| p.pid == child.id() && p.name.eq_ignore_ascii_case("cmd.exe")));
        // A lock that names a live program that is no launcher is nobody's: taken over.
        let dir = tempfile::tempdir().unwrap();
        let lock = dir.path().join(".vir-game-lock");
        fs::write(&lock, format!("VIr launcher {} 1", child.id())).unwrap();
        drop(claim(&lock).unwrap());
        child.kill().unwrap();
        child.wait().unwrap();
    }

    #[test]
    fn a_lock_names_its_launcher() {
        assert_eq!(lock_owner("VIr launcher 4242 1797169803000000000"), Some(4242));
        assert_eq!(lock_owner("coolfox play session"), None);
        assert_eq!(lock_owner(""), None);
        // A lock whose launcher is gone is taken over; one of a live launcher is not.
        mark_launcher();
        let dir = tempfile::tempdir().unwrap();
        let lock = dir.path().join(".vir-game-lock");
        fs::write(&lock, "VIr launcher 4294967294 1").unwrap();
        drop(claim(&lock).unwrap());
        fs::write(&lock, format!("VIr launcher {} 1", std::process::id())).unwrap();
        let held = claim(&lock).unwrap_err().to_string();
        assert!(held.contains("is starting or running a game"), "{held}");
        fs::write(&lock, "somebody else").unwrap();
        assert!(claim(&lock).is_err());
    }
    #[test]
    fn a_new_folder_asks_for_the_game_and_says_what_is_missing() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("VIr");
        // No bin, then a bin without the program: no VIr folder.
        fs::create_dir_all(&root).unwrap();
        assert!(!valid_root(&root));
        fs::create_dir_all(root.join("bin")).unwrap();
        assert!(!valid_root(&root));
        fs::write(root.join("bin/vir.exe"), b"").unwrap();
        assert!(valid_root(&root));
        // The program one folder down counts too; test builds are not offered.
        fs::create_dir_all(root.join("bin/vir-bisect-a")).unwrap();
        fs::write(root.join("bin/vir-bisect-a/vir.exe"), b"").unwrap();
        fs::write(root.join("bin/larp-rc3-test1.exe"), b"").unwrap();
        fs::create_dir_all(root.join("bin/vir-bench")).unwrap();
        fs::write(root.join("bin/vir-bench/vir.exe"), b"").unwrap();
        let listed = |dev| -> Vec<String> {
            let mut all: Vec<_> = builds_of(&root, dev).into_iter().map(|b| b.label).collect();
            all.sort();
            all
        };
        assert_eq!(listed(false), ["vir.exe"]);
        assert_eq!(
            listed(true),
            ["larp-rc3-test1.exe", r"vir-bench\vir.exe", r"vir-bisect-a\vir.exe", "vir.exe"]
        );
        // The game folder is not known yet.
        assert!(game_setup_reason(&root).unwrap().contains("does not know yet"));
        let game = dir.path().join("game");
        assert!(set_game_folder(&root, &game).unwrap_err().to_string().contains("There is no folder"));
        fs::create_dir_all(&game).unwrap();
        let missing = set_game_folder(&root, &game).unwrap_err().to_string();
        assert!(missing.contains("has no game_scarlett_master.exe"), "{missing}");
        assert!(!root.join("game-dir.txt").exists());
        fs::write(game.join("game_scarlett_master.exe"), b"").unwrap();
        fs::write(game.join("MicrosoftGame.config"), b"<Game/>").unwrap();
        set_game_folder(&root, &game).unwrap();
        // As configure.cmd writes it: UTF-8 with its mark, one line.
        let written = fs::read(root.join("game-dir.txt")).unwrap();
        assert!(written.starts_with(&[0xef, 0xbb, 0xbf]) && written.ends_with(b"\r\n"));
        assert_eq!(game_setup_reason(&root), None);
        assert_eq!(
            game_dir(&root).unwrap().canonicalize().unwrap(),
            game.canonicalize().unwrap()
        );
        // The game is moved away afterwards: asked again, with the folder it was in.
        fs::remove_file(game.join("game_scarlett_master.exe")).unwrap();
        assert!(game_setup_reason(&root).unwrap().starts_with("The game is no longer in"));
    }
    #[test]
    fn the_game_gets_plain_paths() {
        assert_eq!(plain(PathBuf::from(r"\\?\C:\VIr")), PathBuf::from(r"C:\VIr"));
        assert_eq!(plain(PathBuf::from(r"C:\VIr")), PathBuf::from(r"C:\VIr"));
        let share = PathBuf::from(r"\\?\UNC\pc\share");
        assert_eq!(plain(share.clone()), share);
    }
    #[test]
    fn values_read_as_names_not_file_words() {
        assert_eq!(label_value("upscaler", "dlss"), "DLSS");
        assert_eq!(label_value("upscaler", "fsr"), "FSR");
        assert_eq!(label_value("upscaler_mode", "ultra performance"), "Ultra performance");
        assert_eq!(label_value("language", "pt-BR"), "Portuguese (Brazil)");
        assert_eq!(label_value("resolution", "default"), "Automatic");
        // Every language the engine offers has a name here.
        let languages = SETTINGS.iter().find(|d| d.key == "language").unwrap();
        for choice in languages.choices {
            assert!(
                label_value("language", choice.text).len() > 3,
                "{}",
                choice.text
            );
        }
    }
    #[test]
    fn ray_reconstruction_is_never_forced_without_support() {
        assert_eq!(preset_values(4, false)["ray_reconstruction"], "off");
        assert_eq!(preset_values(4, true)["ray_reconstruction"], "on");
        assert_eq!(preset_values(0, true)["ray_reconstruction"], "off");
    }
}
