//! Native, per-build mod management. No Python, install scripts, proxy loaders,
//! or mutations of the selected executable's original directory.
use anyhow::{Context, Result, bail, ensure};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    net::UdpSocket,
    os::windows::process::CommandExt,
    path::{Component, Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

const MAX_ASSET: u64 = 100_000_000;
const MAX_EXPANDED: u64 = 300_000_000;
const NO_WINDOW: u32 = 0x0800_0000;

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Mod {
    pub id: &'static str,
    pub name: &'static str,
    pub repo: &'static str,
    pub description: &'static str,
    suffixes: &'static [&'static str],
}
pub const CATALOG: &[Mod] = &[
    Mod {
        id: "sixm",
        name: "SixM",
        repo: "traidy2222/sixm",
        description: "Multiplayer",
        suffixes: &["sixm-mod-p11.zip", "sixm-server-p11.zip"],
    },
    Mod {
        id: "vise",
        name: "VISE",
        repo: "letilav0/VISE",
        description: "Native script loader, trainer, Luau and VFS framework",
        suffixes: &["-windows-x64.zip"],
    },
    Mod {
        id: "kerosene",
        name: "Kerosene",
        repo: "ACDevkit/Kerosene",
        description: "Story mode trainer",
        suffixes: &["-larp.zip"],
    },
    Mod {
        id: "vicehook",
        name: "ViceHook / ViceMenu",
        repo: "0x000NULL/vicehook",
        description: "Script loader and trainer",
        suffixes: &["-windows-x64.zip"],
    },
    Mod {
        id: "riptide",
        name: "Riptide",
        repo: "Dev-gu/Riptide",
        description: "Story mode trainer",
        suffixes: &["-larp.zip"],
    },
];

#[derive(Deserialize)]
struct Release {
    tag_name: String,
    assets: Vec<Asset>,
}
#[derive(Deserialize)]
struct Asset {
    name: String,
    size: u64,
    digest: Option<String>,
    browser_download_url: String,
}
#[derive(Serialize, Deserialize)]
struct Manifest {
    tag: String,
    files: BTreeMap<String, String>,
}
#[derive(Clone, Debug)]
pub struct Installed {
    pub id: String,
    pub tag: String,
}

fn safe_component(s: &str) -> bool {
    if s.is_empty()
        || s.len() > 150
        || s.ends_with('.')
        || s.ends_with(' ')
        || s == "."
        || s == ".."
        || s.chars().any(|c| {
            c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*')
        })
    {
        return false;
    }
    let stem = s.split('.').next().unwrap_or("").to_ascii_uppercase();
    !(matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || stem.len() == 4
        && (stem.starts_with("COM") || stem.starts_with("LPT"))
        && stem.as_bytes()[3].is_ascii_digit())
}
fn safe_tag(s: &str) -> bool {
    safe_component(s)
        && s.len() <= 80
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
}
fn safe_rel(s: &str) -> Result<PathBuf> {
    ensure!(s.split('/').all(safe_component), "Unsafe mod path");
    let p = PathBuf::from(s);
    ensure!(
        p.components().all(|c| matches!(c, Component::Normal(_))),
        "Unsafe mod path"
    );
    Ok(p)
}
fn relative_text(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn sha(path: &Path) -> Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

fn client() -> Result<Client> {
    Ok(Client::builder()
        .user_agent("VIr-launcher")
        .timeout(Duration::from_secs(60))
        .redirect(reqwest::redirect::Policy::custom(|a| {
            let host = a.url().host_str().unwrap_or("");
            if a.previous().len() >= 5
                || a.url().scheme() != "https"
                || !matches!(
                    host,
                    "github.com"
                        | "api.github.com"
                        | "release-assets.githubusercontent.com"
                        | "objects.githubusercontent.com"
                )
            {
                a.error("Unexpected release redirect")
            } else {
                a.follow()
            }
        }))
        .build()?)
}

fn download(client: &Client, repo: &str, tag: &str, asset: &Asset, path: &Path) -> Result<()> {
    ensure!(safe_tag(&asset.name), "Unexpected asset name");
    ensure!(
        asset.size > 0 && asset.size <= MAX_ASSET,
        "Unexpected release size"
    );
    ensure!(
        asset.browser_download_url
            == format!(
                "https://github.com/{repo}/releases/download/{tag}/{}",
                asset.name
            ),
        "Unexpected release URL"
    );
    let digest = asset
        .digest
        .as_deref()
        .and_then(|d| d.strip_prefix("sha256:"))
        .context("Release has no SHA-256 checksum")?;
    ensure!(
        digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
        "Invalid release checksum"
    );
    let response = client
        .get(&asset.browser_download_url)
        .send()?
        .error_for_status()?;
    let mut bounded = response.take(asset.size + 1);
    let mut out = OpenOptions::new().create_new(true).write(true).open(path)?;
    let n = io::copy(&mut bounded, &mut out)?;
    out.sync_all()?;
    drop(out);
    ensure!(
        n == asset.size && sha(path)?.eq_ignore_ascii_case(digest),
        "Release checksum or size did not match"
    );
    Ok(())
}

fn unpack(archive: &Path, dest: &Path) -> Result<()> {
    let mut zip = zip::ZipArchive::new(File::open(archive)?)?;
    ensure!(zip.len() <= 20_000, "Too many archive entries");
    let mut total = 0u64;
    let mut names = BTreeSet::new();
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        let name = entry.name().trim_end_matches('/').to_owned();
        let path = safe_rel(&name)?;
        ensure!(
            names.insert(name.to_ascii_lowercase()),
            "Duplicate archive path"
        );
        ensure!(
            entry.unix_mode().is_none_or(|m| m & 0o170000 != 0o120000),
            "Archive contains symlink"
        );
        total = total
            .checked_add(entry.size())
            .context("Archive size overflow")?;
        ensure!(total <= MAX_EXPANDED, "Expanded package is too large");
        let target = dest.join(path);
        if entry.is_dir() {
            fs::create_dir_all(&target)?;
            continue;
        }
        fs::create_dir_all(target.parent().context("Missing archive parent")?)?;
        let expected = entry.size();
        let mut out = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(target)?;
        ensure!(
            io::copy(&mut entry.by_ref().take(expected + 1), &mut out)? == expected,
            "Archive entry size mismatch"
        );
    }
    Ok(())
}

fn copy_new(src: &Path, dest: &Path) -> Result<()> {
    ensure!(
        src.is_file() && !src.symlink_metadata()?.file_type().is_symlink(),
        "Missing or unsafe package file"
    );
    fs::create_dir_all(dest.parent().context("Missing destination parent")?)?;
    let mut out = OpenOptions::new().write(true).create_new(true).open(dest)?;
    io::copy(&mut File::open(src)?, &mut out)?;
    Ok(())
}
pub(super) fn copy_tree(src: &Path, dst: &Path) -> Result<()> {
    if !src.exists() {
        return Ok(());
    }
    for entry in walkdir::WalkDir::new(src).follow_links(false) {
        let e = entry?;
        ensure!(
            !e.file_type().is_symlink(),
            "Unexpected symlink in installation"
        );
        let rel = e.path().strip_prefix(src)?;
        if e.file_type().is_dir() {
            fs::create_dir_all(dst.join(rel))?;
        } else if e.file_type().is_file() {
            copy_new(e.path(), &dst.join(rel))?;
        }
    }
    Ok(())
}
fn tree_hashes(root: &Path) -> Result<BTreeMap<String, String>> {
    let mut files = BTreeMap::new();
    for entry in walkdir::WalkDir::new(root).follow_links(false) {
        let e = entry?;
        ensure!(!e.file_type().is_symlink(), "Unexpected symlink");
        if e.file_type().is_file() {
            let rel = relative_text(e.path().strip_prefix(root)?);
            if rel != "manifest.json" {
                files.insert(rel, sha(e.path())?);
            }
        }
    }
    Ok(files)
}
fn verify(dir: &Path, tag: &str) -> Result<Manifest> {
    let manifest: Manifest = serde_json::from_reader(File::open(dir.join("manifest.json"))?)?;
    ensure!(
        manifest.tag == tag && manifest.files == tree_hashes(dir)?,
        "Cached mod files changed"
    );
    Ok(manifest)
}
fn key_for(root: &Path, build: &Path) -> Result<String> {
    let rel = build
        .strip_prefix(root.join("bin"))
        .context("Build is outside the installation")?;
    Ok(blake3::hash(relative_text(rel).to_ascii_lowercase().as_bytes()).to_hex()[..24].to_owned())
}
fn store(root: &Path, build: &Path) -> Result<PathBuf> {
    Ok(root.join(".vir/mods").join(key_for(root, build)?))
}
fn release_dir(folder: &Path, m: Mod) -> Result<Option<(String, PathBuf)>> {
    let marker = folder.join(m.id).join("current.txt");
    let tag = match fs::read_to_string(marker) {
        Ok(v) => v.trim().to_owned(),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    ensure!(safe_tag(&tag), "Invalid installed mod tag");
    let dir = folder.join(m.id).join(&tag);
    ensure!(
        dir.join("manifest.json").is_file(),
        "Installed mod is missing"
    );
    Ok(Some((tag, dir)))
}
pub fn installed(root: &Path, build: &Path) -> Result<Vec<Installed>> {
    let folder = store(root, build)?;
    let mut result = Vec::new();
    for &m in CATALOG {
        if let Some((tag, _)) = release_dir(&folder, m)? {
            result.push(Installed {
                id: m.id.into(),
                tag,
            });
        }
    }
    Ok(result)
}
pub fn local_files(root: &Path, build: &Path) -> Result<Vec<PathBuf>> {
    let dir = store(root, build)?.join("local");
    let mut list = Vec::new();
    if dir.is_dir() {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let ty = entry.file_type()?;
            if (ty.is_file() && is_plugin(&entry.path()))
                || (ty.is_dir() && !ty.is_symlink() && entry.path().join("manifest.json").is_file())
            {
                list.push(entry.path());
            }
        }
    }
    list.sort();
    Ok(list)
}
fn is_plugin(path: &Path) -> bool {
    path.extension().is_some_and(|s| {
        matches!(
            s.to_string_lossy().to_ascii_lowercase().as_str(),
            "dll" | "asi"
        )
    })
}
pub fn loader_present(build: &Path) -> Result<bool> {
    let mut file = File::open(build)?;
    ensure!(
        file.metadata()?.len() <= 200_000_000,
        "Unexpected engine size"
    );
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(loader_in(&bytes))
}
fn loader_in(bytes: &[u8]) -> bool {
    bytes
        .windows(b"LARP_NO_MODS".len())
        .any(|x| x == b"LARP_NO_MODS")
        && bytes.windows(b"mods.rs".len()).any(|x| x == b"mods.rs")
}
/// What of an engine decides whether a recipe can work with it.
pub struct Engine {
    /// It has the loader that loads what is in its mods folders.
    pub loader: bool,
    /// The libraries Windows loads with it at its start, by their names in small letters.
    pub imports: Vec<String>,
}
/// Reads an engine's program for what the recipes need of it. The program is not run.
pub fn engine(build: &Path) -> Result<Engine> {
    let mut file = File::open(build)?;
    ensure!(
        file.metadata()?.len() <= 200_000_000,
        "Unexpected engine size"
    );
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(Engine {
        loader: loader_in(&bytes),
        imports: imports_of(&bytes),
    })
}
/// Why a recipe cannot work with an engine, in words for the user; None when it can.
pub fn blocked(m: Mod, e: &Engine) -> Option<String> {
    if !e.loader {
        return Some(
            "This game version cannot load mods: it has no mod loader built in. Use a newer \
             game version."
                .into(),
        );
    }
    // VISE does not come in through the mods folder: its xinput1_4.dll lies beside the game's
    // program and passes the controller calls on, so Windows has to load that name at the start.
    if m.id == "vise" && !e.imports.iter().any(|name| name == VISE_ENTRY) {
        return Some(format!(
            "VISE starts as {VISE_ENTRY} beside the game's program, and this game version does \
             not load that library at its start. Use another game version if you have one, or \
             ViceHook / ViceMenu, which needs no such start."
        ));
    }
    None
}
/// Why a recipe cannot be turned on beside what is installed for a game version, in words for
/// the user; None when it can.
pub fn conflict(m: Mod, installed: &[Installed]) -> Option<String> {
    let name = |id: &str| {
        CATALOG
            .iter()
            .find(|c| c.id == id)
            .map_or(id.to_owned(), |c| c.name.to_owned())
    };
    // ViceHook-based trainers share incompatible hook versions.
    if m.id != "sixm" {
        if let Some(other) = installed.iter().find(|i| i.id != "sixm" && i.id != m.id) {
            return Some(format!(
                "Disable {} first: the trainers share ViceHook, and only one of them can be on.",
                name(&other.id)
            ));
        }
    }
    // The game is not started with both (see stage): said here, before either is fetched.
    let pair = match m.id {
        "vise" => "sixm",
        "sixm" => "vise",
        _ => return None,
    };
    installed.iter().any(|i| i.id == pair).then(|| {
        format!(
            "Disable {} first: VISE and SixM together are untested, and the game is not started \
             with both.",
            name(pair)
        )
    })
}
/// Each recipe that cannot work with this engine, with the reason.
pub fn blocks(build: &Path) -> BTreeMap<&'static str, String> {
    let facts = engine(build);
    CATALOG
        .iter()
        .filter_map(|&m| {
            let reason = match &facts {
                Ok(e) => blocked(m, e)?,
                Err(err) => format!("This game version's program could not be read: {err}"),
            };
            Some((m.id, reason))
        })
        .collect()
}
/// The library VISE's bundle is entered through.
const VISE_ENTRY: &str = "xinput1_4.dll";
// VISE's author documents a Windows runner-side layout, not a flat mods DLL.
// Verify the inner manifest and checksums, and copy only runtime assets.
fn map_vise(raw: &Path, package: &Path) -> Result<()> {
    let entries = fs::read_dir(raw)?.collect::<io::Result<Vec<_>>>()?;
    ensure!(
        entries.len() == 1 && entries[0].file_type()?.is_dir(),
        "Expected a single VISE bundle folder"
    );
    let base = entries[0].path();
    let manifest: serde_json::Value =
        serde_json::from_reader(File::open(base.join("vise-bundle.json"))?)?;
    ensure!(
        manifest["schema"] == "vise.bundle_manifest.v1"
            && manifest["platform"] == "windows-x64"
            && manifest["target_build"] == "1.0.2.1"
            && manifest["entry_proxy"] == "xinput1_4.dll"
            && manifest["core_library"] == "vise_core.dll",
        "Unsupported VISE bundle contract"
    );
    let mut checked = BTreeMap::new();
    for line in fs::read_to_string(base.join("SHA256SUMS.txt"))?.lines() {
        let (digest, name) = line
            .split_once("  ")
            .context("Invalid VISE checksum line")?;
        ensure!(
            digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
            "Invalid VISE checksum"
        );
        let p = safe_rel(name)?;
        ensure!(
            sha(&base.join(&p))?.eq_ignore_ascii_case(digest),
            "VISE checksum mismatch: {name}"
        );
        ensure!(
            checked
                .insert(relative_text(&p), digest.to_owned())
                .is_none(),
            "Duplicate VISE checksum"
        );
    }
    for required in [
        "xinput1_4.dll",
        "vise_core.dll",
        "ViceHook.dll",
        "vise-bundle.json",
        "vise.ini",
        "profiles/1.0.2.1.json",
        "profiles/natives.1.0.2.1.json",
        "plugins/vise-menu.asi",
    ] {
        ensure!(
            checked.contains_key(required),
            "VISE bundle missing {required}"
        );
    }
    for (name, _) in checked {
        let p = safe_rel(&name)?;
        // No installer scripts, sample active scripts, SDK, executable tools,
        // or overwriting the selected engine. Leave optional examples inactive.
        let selected = matches!(
            name.as_str(),
            "xinput1_4.dll" | "vise_core.dll" | "ViceHook.dll" | "vise-bundle.json" | "vise.ini"
        ) || name.starts_with("profiles/")
            || name.starts_with("plugins/")
            || name.starts_with("scripts/lib/")
            || name.starts_with("scripts/examples/")
            || name.starts_with("licenses/");
        if !selected {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|v| v.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        ensure!(
            matches!(
                ext.as_str(),
                "dll"
                    | "asi"
                    | "json"
                    | "ini"
                    | "luau"
                    | "lua"
                    | "png"
                    | "wav"
                    | "txt"
                    | "md"
                    | "ttf"
                    | "otf"
                    | "jpg"
                    | "dds"
            ),
            "Unexpected VISE runtime file: {name}"
        );
        if matches!(ext.as_str(), "dll" | "asi") {
            ensure!(
                matches!(
                    name.as_str(),
                    "xinput1_4.dll" | "vise_core.dll" | "ViceHook.dll"
                ) || name.starts_with("plugins/"),
                "Unexpected VISE native module: {name}"
            );
        }
        copy_new(&base.join(&p), &package.join("runner").join(&p))?;
    }
    Ok(())
}
/// The libraries a 64-bit Windows program names in its import table: those Windows loads
/// with it before its first instruction runs. Small letters; empty if it is no such program.
fn imports_of(b: &[u8]) -> Vec<String> {
    let u16at = |i: usize| {
        b.get(i..i.checked_add(2)?)
            .map(|v| u16::from_le_bytes(v.try_into().unwrap()))
    };
    let u32at = |i: usize| {
        b.get(i..i.checked_add(4)?)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
    };
    let mut names = Vec::new();
    let Some(pe) = u32at(60).map(|v| v as usize) else {
        return names;
    };
    // The signature is four bytes: P, E and two zero bytes.
    if b.get(pe..pe.saturating_add(4)) != Some(b"PE\0\0".as_slice()) {
        return names;
    }
    let opt = pe + 24;
    if u16at(opt) != Some(0x20b) {
        return names;
    }
    let (Some(n), Some(size)) = (u16at(pe + 6), u16at(pe + 20)) else {
        return names;
    };
    let sec = opt + size as usize;
    let offset = |r: u32| -> Option<usize> {
        for i in 0..n as usize {
            let at = sec + i * 40;
            let vs = u32at(at + 8)?;
            let va = u32at(at + 12)?;
            let rs = u32at(at + 16)?;
            let ptr = u32at(at + 20)?;
            if r >= va && r - va < vs.max(rs) {
                return Some(ptr as usize + (r - va) as usize);
            }
        }
        None
    };
    let Some(mut at) = u32at(opt + 120).and_then(offset) else {
        return names;
    };
    for _ in 0..4096 {
        let Some(row) = b.get(at..at + 20) else {
            break;
        };
        if row.iter().all(|&x| x == 0) {
            break;
        }
        if let Some(name) = u32at(at + 12).and_then(offset).and_then(|i| b.get(i..)) {
            if let Some(end) = name.iter().position(|&x| x == 0) {
                names.push(String::from_utf8_lossy(&name[..end]).to_ascii_lowercase());
            }
        }
        at += 20;
    }
    names
}
fn package_mapping(m: Mod, raw: &Path, package: &Path) -> Result<()> {
    match m.id {
        "sixm" => {
            for name in ["sixm.dll", "sixm_host.dll"] {
                copy_new(
                    &raw.join("client").join(name),
                    &package.join("mods").join(name),
                )?;
            }
            let server = raw.join("server/sixm-server-p11");
            ensure!(
                server.join("sixm-server.exe").is_file(),
                "SixM server package missing"
            );
            copy_tree(&server, &package.join("server"))?;
        }
        "vise" => {
            map_vise(raw, package)?;
        }
        "vicehook" => {
            for name in ["ViceHook.dll", "ViceMenu.asi"] {
                copy_new(
                    &raw.join("bin").join(name),
                    &package.join("mods").join(name),
                )?;
            }
        }
        "kerosene" | "riptide" => {
            let name = m.name;
            copy_new(
                &raw.join("mods").join(format!("{name}.asi")),
                &package.join("mods").join(format!("{name}.asi")),
            )?;
            copy_new(
                &raw.join(if m.id == "kerosene" { "mods" } else { "bin" })
                    .join("ViceHook.dll"),
                &package.join("mods/ViceHook.dll"),
            )?;
            let data = raw.join("mods").join(name);
            if data.is_dir() {
                for e in walkdir::WalkDir::new(&data).follow_links(false) {
                    let e = e?;
                    if e.file_type().is_file()
                        && !e.path().extension().is_some_and(|v| {
                            matches!(
                                v.to_string_lossy().to_ascii_lowercase().as_str(),
                                "exe"
                                    | "bat"
                                    | "cmd"
                                    | "ps1"
                                    | "msi"
                                    | "dll"
                                    | "asi"
                                    | "lnk"
                                    | "vbs"
                                    | "scr"
                            )
                        })
                    {
                        copy_new(e.path(), &package.join(e.path().strip_prefix(raw)?))?;
                    }
                }
            }
        }
        _ => bail!("Unknown mod"),
    }
    Ok(())
}
pub fn install(root: &Path, build: &Path, m: Mod) -> Result<String> {
    if let Some(reason) = blocked(m, &engine(build)?) {
        bail!(reason);
    }
    let folder = store(root, build)?;
    // ViceHook-based trainers share incompatible hook versions.
    if let Some(reason) = conflict(m, &installed(root, build)?) {
        bail!(reason);
    }
    let client = client()?;
    let release: Release = client
        .get(format!(
            "https://api.github.com/repos/{}/releases/latest",
            m.repo
        ))
        .header("Accept", "application/vnd.github+json")
        .send()?
        .error_for_status()?
        .json()?;
    let tag = release.tag_name;
    ensure!(safe_tag(&tag), "Invalid release tag");
    let base = folder.join(m.id);
    fs::create_dir_all(&base)?;
    let dest = base.join(&tag);
    if !dest.exists() {
        let temp = tempfile::Builder::new()
            .prefix(".download-")
            .tempdir_in(&base)?;
        let raw = temp.path().join("raw");
        let package = temp.path().join("package");
        fs::create_dir(&raw)?;
        fs::create_dir(&package)?;
        for (i, suffix) in m.suffixes.iter().enumerate() {
            let matches: Vec<_> = release
                .assets
                .iter()
                .filter(|a| {
                    a.name.ends_with(*suffix)
                        && (m.id != "vise" || a.name.starts_with("VISE-Runner-Bundle-"))
                })
                .collect();
            ensure!(
                matches.len() == 1,
                "No unique supported Windows package in this release"
            );
            let archive = temp.path().join(format!("{i}.zip"));
            download(&client, m.repo, &tag, matches[0], &archive)?;
            let target = if m.id == "sixm" {
                raw.join(if i == 0 { "client" } else { "server" })
            } else {
                raw.clone()
            };
            unpack(&archive, &target)?;
        }
        package_mapping(m, &raw, &package)?;
        let manifest = Manifest {
            tag: tag.clone(),
            files: tree_hashes(&package)?,
        };
        serde_json::to_writer(File::create(package.join("manifest.json"))?, &manifest)?;
        fs::rename(&package, &dest)?;
    }
    activate(root, build, m, &tag)?;
    Ok(tag)
}
pub fn cached_versions(root: &Path, build: &Path) -> Result<BTreeMap<String, Vec<String>>> {
    let folder = store(root, build)?;
    let mut result = BTreeMap::new();
    for &m in CATALOG {
        let mut tags = Vec::new();
        for entry in fs::read_dir(folder.join(m.id))
            .into_iter()
            .flatten()
            .flatten()
        {
            let tag = entry.file_name().to_string_lossy().into_owned();
            if safe_tag(&tag)
                && entry
                    .file_type()
                    .is_ok_and(|t| t.is_dir() && !t.is_symlink())
                && entry.path().join("manifest.json").is_file()
            {
                tags.push(tag);
            }
        }
        tags.sort_by(|a, b| b.cmp(a));
        if !tags.is_empty() {
            result.insert(m.id.into(), tags);
        }
    }
    Ok(result)
}
pub fn activate(root: &Path, build: &Path, m: Mod, tag: &str) -> Result<()> {
    ensure!(safe_tag(tag), "Invalid cached version");
    if let Some(reason) = blocked(m, &engine(build)?) {
        bail!(reason);
    }
    if let Some(reason) = conflict(m, &installed(root, build)?) {
        bail!(reason);
    }
    let base = store(root, build)?.join(m.id);
    verify(&base.join(tag), tag)?;
    let marker = base.join("current.txt");
    let previous = match fs::read(&marker) {
        Ok(v) => Some(v),
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };
    let mut temp = tempfile::NamedTempFile::new_in(&base)?;
    temp.write_all(tag.as_bytes())?;
    temp.as_file().sync_all()?;
    drop(temp.persist(&marker)?);
    if let Err(e) = stage(root, build) {
        match previous {
            Some(bytes) => fs::write(&marker, bytes)?,
            None => fs::remove_file(&marker)?,
        }
        return Err(e);
    }
    Ok(())
}
pub fn remove(root: &Path, build: &Path, m: Mod) -> Result<()> {
    let marker = store(root, build)?.join(m.id).join("current.txt");
    match fs::remove_file(marker) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}
pub fn import_local(root: &Path, build: &Path, source: &Path) -> Result<()> {
    ensure!(
        loader_present(build)?,
        "This game version has no recognized mod loader"
    );
    if source
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
    {
        return import_zip(root, build, source);
    }
    ensure!(is_plugin(source), "Choose a DLL, ASI or ZIP package");
    let name = source
        .file_name()
        .and_then(|n| n.to_str())
        .context("Invalid mod file name")?;
    ensure!(
        safe_component(name)
            && !matches!(
                name.to_ascii_lowercase().as_str(),
                "sixm.dll" | "sixm_host.dll"
            ),
        "Use the SixM entry to install multiplayer"
    );
    let folder = store(root, build)?.join("local");
    fs::create_dir_all(&folder)?;
    let target = folder.join(name);
    let temp = tempfile::Builder::new()
        .prefix(".mod-")
        .tempdir_in(&folder)?;
    copy_new(source, &temp.path().join(name))?;
    ensure!(
        !target.exists(),
        "A local mod with this name already exists"
    );
    fs::rename(temp.path().join(name), &target)?;
    if let Err(e) = stage(root, build) {
        fs::remove_file(target)?;
        return Err(e);
    }
    Ok(())
}
pub fn remove_local(root: &Path, build: &Path, path: &Path) -> Result<()> {
    ensure!(
        local_files(root, build)?.iter().any(|p| p == path),
        "Not a VIr-managed local mod"
    );
    if path.is_dir() {
        // Removal disables the exact managed package, not the original downloaded file.
        fs::remove_dir_all(path)?;
    } else {
        fs::remove_file(path)?;
    }
    Ok(())
}

fn import_zip(root: &Path, build: &Path, source: &Path) -> Result<()> {
    ensure!(
        source.is_file() && source.metadata()?.len() <= MAX_ASSET,
        "ZIP exceeds package limit"
    );
    let folder = store(root, build)?.join("local");
    fs::create_dir_all(&folder)?;
    let temp = tempfile::Builder::new()
        .prefix(".zip-")
        .tempdir_in(&folder)?;
    let raw = temp.path().join("raw");
    fs::create_dir(&raw)?;
    unpack(source, &raw)?;
    // Explicit mods/ layout, optional single wrapper directory, or flat DLL/ASI bundle.
    // Do not infer VM6/VIper or proxy loader install contracts from their file extensions.
    let mut base = raw.clone();
    if !base.join("mods").is_dir() {
        let dirs: Vec<_> = fs::read_dir(&base)?.collect::<io::Result<Vec<_>>>()?;
        if dirs.len() == 1 && dirs[0].file_type()?.is_dir() {
            base = dirs[0].path();
        }
    }
    let payload = if base.join("mods").is_dir() {
        base.join("mods")
    } else {
        base
    };
    ensure!(
        !payload.join("manifest.json").is_file() && !payload.join("vicemod.json").is_file(),
        "Manifest-driven package: use its intended loader"
    );
    let entries = fs::read_dir(&payload)?.collect::<io::Result<Vec<_>>>()?;
    ensure!(
        entries
            .iter()
            .any(|e| e.path().is_file() && is_plugin(&e.path())),
        "ZIP needs top-level DLL/ASI files or a mods/ folder"
    );
    let package = temp.path().join("package");
    let dest_mods = package.join("mods");
    fs::create_dir_all(&dest_mods)?;
    for e in walkdir::WalkDir::new(&payload).follow_links(false) {
        let e = e?;
        ensure!(!e.file_type().is_symlink(), "Unexpected symlink");
        if !e.file_type().is_file() {
            continue;
        }
        let rel = e.path().strip_prefix(&payload)?;
        let name = e.file_name().to_string_lossy().to_ascii_lowercase();
        let ext = e
            .path()
            .extension()
            .unwrap_or_default()
            .to_string_lossy()
            .to_ascii_lowercase();
        // Reject installers, game archives, loader proxies and multi-loader packages.
        ensure!(
            !matches!(
                ext.as_str(),
                "exe" | "msi" | "bat" | "cmd" | "ps1" | "vbs" | "scr" | "lnk" | "rpf" | "vmod"
            ),
            "Unsupported package file: {name}"
        );
        ensure!(
            !matches!(
                name.as_str(),
                "sixm.dll"
                    | "sixm_host.dll"
                    | "winmm.dll"
                    | "dinput8.dll"
                    | "dxgi.dll"
                    | "d3d12.dll"
                    | "version.dll"
                    | "xinput1_4.dll"
                    | "xinput1_3.dll"
                    | "xinput9_1_0.dll"
            ),
            "Use the dedicated loader installer for {name}"
        );
        let allowed = matches!(
            ext.as_str(),
            "dll"
                | "asi"
                | "ini"
                | "json"
                | "xml"
                | "toml"
                | "cfg"
                | "txt"
                | "md"
                | "lua"
                | "luau"
                | "png"
                | "jpg"
                | "jpeg"
                | "dds"
                | "ttf"
                | "otf"
                | "csv"
                | "dat"
                | "bin"
                | "wav"
                | "ogg"
        );
        ensure!(allowed, "Unsupported package file: {name}");
        copy_new(e.path(), &dest_mods.join(safe_rel(&relative_text(rel))?))?;
    }
    let tag = sha(source)?;
    let display = source
        .file_stem()
        .and_then(|v| v.to_str())
        .filter(|v| safe_component(v) && v.len() < 80)
        .unwrap_or("Native mod");
    let dest = folder.join(format!("{display}-{}", &tag[..12]));
    ensure!(!dest.exists(), "This package is already installed");
    let manifest = Manifest {
        tag: tag.clone(),
        files: tree_hashes(&package)?,
    };
    serde_json::to_writer(File::create(package.join("manifest.json"))?, &manifest)?;
    fs::rename(&package, &dest)?;
    if let Err(e) = stage(root, build) {
        fs::remove_dir_all(&dest)?;
        return Err(e);
    }
    Ok(())
}

pub struct Runtime {
    pub exe: PathBuf,
    pub sixm: Option<PathBuf>,
}
pub fn stage(root: &Path, build: &Path) -> Result<Runtime> {
    let folder = store(root, build)?;
    let mut additions = BTreeMap::<String, PathBuf>::new();
    let mut sixm = None;
    let mut vise = false;
    for &m in CATALOG {
        if let Some((tag, dir)) = release_dir(&folder, m)? {
            let manifest = verify(&dir, &tag)?;
            if m.id == "sixm" {
                sixm = Some(dir.join("server"));
            }
            if m.id == "vise" {
                vise = true;
            }
            for (rel, _) in manifest.files {
                if m.id == "vise" && rel.starts_with("runner/") {
                    let target = rel.strip_prefix("runner/").unwrap().to_owned();
                    let source = dir.join(safe_rel(&rel)?);
                    ensure!(
                        !additions.keys().any(|k| k.eq_ignore_ascii_case(&target)),
                        "Conflicting VISE file: {target}"
                    );
                    additions.insert(target, source);
                } else if rel.starts_with("mods/") {
                    let path = safe_rel(&rel)?;
                    ensure!(
                        !additions.keys().any(|k| k.eq_ignore_ascii_case(&rel)),
                        "Conflicting mod file: {rel}"
                    );
                    additions.insert(rel, dir.join(path));
                }
            }
        }
    }
    ensure!(
        !(vise && sixm.is_some()),
        "Disable SixM before enabling VISE; their combined hooks are untested"
    );
    for p in local_files(root, build)? {
        if p.is_dir() {
            let manifest: Manifest = serde_json::from_reader(File::open(p.join("manifest.json"))?)?;
            let verified = verify(&p, &manifest.tag)?;
            for (rel, _) in verified.files {
                ensure!(
                    rel.starts_with("mods/"),
                    "Invalid local package destination"
                );
                ensure!(
                    !additions.keys().any(|k| k.eq_ignore_ascii_case(&rel)),
                    "Conflicting package file: {rel}"
                );
                let source = p.join(safe_rel(&rel)?);
                additions.insert(rel, source);
            }
            continue;
        }
        let rel = format!(
            "mods/{}",
            p.file_name()
                .context("Invalid local mod path")?
                .to_string_lossy()
        );
        ensure!(
            !additions.keys().any(|k| k.eq_ignore_ascii_case(&rel)),
            "Conflicting local mod: {rel}"
        );
        additions.insert(rel, p);
    }
    if additions.is_empty() {
        return Ok(Runtime {
            exe: build.to_owned(),
            sixm,
        });
    }
    ensure!(
        loader_present(build)?,
        "This game version has no recognized mod loader"
    );
    let adjacent = build.parent().context("Missing engine folder")?;
    let name = build.file_name().context("Missing engine file name")?;
    let mut files = BTreeMap::<String, PathBuf>::new();
    files.insert(relative_text(Path::new(name)), build.to_owned());
    for e in fs::read_dir(adjacent)? {
        let e = e?;
        let p = e.path();
        if e.file_type()?.is_file() && p.extension().is_some_and(|v| v.eq_ignore_ascii_case("dll"))
        {
            files.insert(relative_text(Path::new(&e.file_name())), p);
        }
    }
    for sub in ["D3D12", "mods"] {
        let dir = adjacent.join(sub);
        if !dir.is_dir() {
            continue;
        }
        for e in walkdir::WalkDir::new(&dir).follow_links(false) {
            let e = e?;
            ensure!(!e.file_type().is_symlink(), "Unexpected symlink in build");
            if e.file_type().is_file() {
                files.insert(
                    relative_text(e.path().strip_prefix(adjacent)?),
                    e.path().to_owned(),
                );
            }
        }
    }
    if vise {
        ensure!(
            !files
                .keys()
                .any(|k| k.eq_ignore_ascii_case("mods/ViceHook.dll")),
            "Selected build already has a separate ViceHook; use a clean build for VISE"
        );
        for shared in [root.join("mods"), root.join("bin/mods")] {
            ensure!(
                !shared.join("ViceHook.dll").exists(),
                "Remove the shared ViceHook before enabling VISE"
            );
        }
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            ensure!(
                !PathBuf::from(local).join("larp/mods/ViceHook.dll").exists(),
                "Remove the shared ViceHook before enabling VISE"
            );
        }
        ensure!(
            !additions
                .keys()
                .any(|k| k.eq_ignore_ascii_case("mods/ViceHook.dll")),
            "VISE already supplies a ViceHook compatibility library"
        );
    }
    for (rel, p) in additions {
        if let Some((_, existing)) = files.iter().find(|(k, _)| k.eq_ignore_ascii_case(&rel)) {
            ensure!(
                sha(existing)? == sha(&p)?,
                "Mod conflicts with an existing build file: {rel}"
            );
            continue;
        }
        // The native loader searches shared folders too. Refuse shadowing.
        let mut shared = vec![root.join("mods"), root.join("bin/mods")];
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            shared.push(PathBuf::from(local).join("larp/mods"));
        }
        if is_plugin(&p) {
            let n = p.file_name().context("Missing plugin name")?;
            for dir in shared {
                if let Ok(entries) = fs::read_dir(dir) {
                    for e in entries.flatten() {
                        if e.file_name().eq_ignore_ascii_case(n) {
                            ensure!(
                                sha(&e.path())? == sha(&p)?,
                                "Mod conflicts with a shared plugin: {rel}"
                            );
                        }
                    }
                }
            }
        }
        files.insert(rel, p);
    }
    let mut hashes = BTreeMap::new();
    for (rel, p) in &files {
        hashes.insert(rel.clone(), sha(p)?);
    }
    let id = blake3::hash(&serde_json::to_vec(&hashes)?).to_hex()[..24].to_owned();
    let bin = root.join("bin");
    let dest = bin.join(format!("vir-mods-{id}"));
    if !dest.exists() {
        let temp = tempfile::Builder::new()
            .prefix(".vir-stage-")
            .tempdir_in(&bin)?;
        let stage = temp.path().join("runtime");
        fs::create_dir(&stage)?;
        for (rel, p) in &files {
            copy_new(p, &stage.join(safe_rel(rel)?))?;
        }
        ensure!(
            tree_hashes(&stage)? == hashes,
            "Build changed while preparing mods"
        );
        fs::rename(stage, &dest)?;
    }
    let actual = tree_hashes(&dest)?;
    if vise {
        let mutable = |name: &str| {
            matches!(
                name,
                "vise.ini"
                    | "vise.log"
                    | "plugins/vise-menu-settings.json"
                    | "plugins/vise-mnk.ini"
            )
        };
        ensure!(
            hashes
                .iter()
                .all(|(k, v)| mutable(k) || actual.get(k) == Some(v))
                && actual.keys().all(|k| hashes.contains_key(k) || mutable(k)),
            "VISE staged binaries or unmanaged files have changed"
        );
    } else {
        ensure!(
            actual == hashes,
            "Staged files have changed; original build is intact"
        );
    }
    Ok(Runtime {
        exe: dest.join(name),
        sixm,
    })
}

pub struct Server {
    child: Child,
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Server {
    pub fn start(root: &Path, verified: &Path) -> Result<Self> {
        // Fresh, verified binaries in a mutable per-release server directory.
        let socket =
            UdpSocket::bind("127.0.0.1:30120").context("Local SixM port is already in use")?;
        drop(socket);
        let id =
            blake3::hash(&serde_json::to_vec(&tree_hashes(verified)?)?).to_hex()[..24].to_owned();
        let base = root.join("sixm-local");
        fs::create_dir_all(&base)?;
        let run = base.join(format!("vir-native-server-{id}"));
        if !run.exists() {
            let temp = tempfile::Builder::new()
                .prefix(".server-")
                .tempdir_in(&base)?;
            let dst = temp.path().join("server");
            copy_tree(verified, &dst)?;
            fs::rename(dst, &run)?;
        }
        // Check the executable before every use, even though server state may change.
        for (rel, hash) in tree_hashes(verified)? {
            ensure!(
                sha(&run.join(safe_rel(&rel)?))? == hash,
                "SixM server package changed: {rel}"
            );
        }
        let child = Command::new(run.join("sixm-server.exe"))
            .current_dir(&run)
            .args([
                "--bind",
                "127.0.0.1:30120",
                "--no-open-port",
                "--who",
                "home",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::from(File::create(base.join("server.log"))?))
            .stderr(Stdio::from(File::create(base.join("server.err"))?))
            .creation_flags(NO_WINDOW)
            .spawn()?;
        let mut server = Self { child };
        let until = Instant::now() + Duration::from_secs(10);
        loop {
            if server.child.try_wait()?.is_some() {
                bail!("SixM server stopped. Check server.err");
            }
            // netstat -ano is read-only: verify the exact child owns the loopback endpoint,
            // not merely that the port became busy.
            let output = Command::new("netstat.exe")
                .args(["-ano", "-p", "UDP"])
                .creation_flags(NO_WINDOW)
                .output()?;
            ensure!(
                output.status.success(),
                "Could not inspect SixM's local port"
            );
            let pid = server.child.id().to_string();
            let rows = String::from_utf8_lossy(&output.stdout);
            let mut found = false;
            for line in rows.lines() {
                let f: Vec<_> = line.split_whitespace().collect();
                if f.len() >= 4
                    && f[0].eq_ignore_ascii_case("UDP")
                    && f.last() == Some(&pid.as_str())
                    && f[1].ends_with(":30120")
                {
                    ensure!(
                        f[1] == "127.0.0.1:30120",
                        "SixM server did not bind to loopback only"
                    );
                    found = true;
                }
            }
            if found {
                return Ok(server);
            }
            ensure!(Instant::now() < until, "SixM server did not become ready");
            std::thread::sleep(Duration::from_millis(300));
        }
    }
}
pub fn multiplayer_data(root: &Path) -> Result<PathBuf> {
    let dest = root.join("sixm-local/data");
    if !dest.exists() {
        let base = dest.parent().context("Missing multiplayer directory")?;
        fs::create_dir_all(base)?;
        let temp = tempfile::Builder::new().prefix(".seed-").tempdir_in(base)?;
        let staged = temp.path().join("data");
        if root.join("data").exists() {
            copy_tree(&root.join("data"), &staged)?;
        } else {
            fs::create_dir(&staged)?;
        }
        fs::rename(staged, &dest)?;
    }
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The least of a 64-bit Windows program that has an import table with these names.
    fn program(imports: &[&str]) -> Vec<u8> {
        let mut b = vec![0u8; 0x400];
        let put16 = |b: &mut Vec<u8>, at: usize, v: u16| b[at..at + 2].copy_from_slice(&v.to_le_bytes());
        let put32 = |b: &mut Vec<u8>, at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        b[..2].copy_from_slice(b"MZ");
        let pe = 64;
        put32(&mut b, 60, pe as u32);
        b[pe..pe + 4].copy_from_slice(&[b'P', b'E', 0, 0]);
        put16(&mut b, pe + 6, 1); // one section
        put16(&mut b, pe + 20, 240); // size of the optional header
        let opt = pe + 24;
        put16(&mut b, opt, 0x20b);
        put32(&mut b, opt + 120, 0x1000); // the import table's address
        let sec = opt + 240;
        put32(&mut b, sec + 8, 0x200); // the section: size, address, size and place in the file
        put32(&mut b, sec + 12, 0x1000);
        put32(&mut b, sec + 16, 0x200);
        put32(&mut b, sec + 20, 0x200);
        let mut text = 0x100; // names after the rows, within the section
        for (i, name) in imports.iter().enumerate() {
            put32(&mut b, 0x200 + i * 20 + 12, 0x1000 + text as u32);
            b[0x200 + text..0x200 + text + name.len()].copy_from_slice(name.as_bytes());
            text += name.len() + 1;
        }
        b
    }
    #[test]
    fn the_libraries_a_program_starts_with_are_read() {
        // As the engines have it: the name in capitals among others.
        let with = program(&["KERNEL32.dll", "XINPUT1_4.dll", "dxgi.dll"]);
        assert_eq!(imports_of(&with), ["kernel32.dll", "xinput1_4.dll", "dxgi.dll"]);
        assert_eq!(imports_of(&program(&["KERNEL32.dll"])), ["kernel32.dll"]);
        // No program at all, a cut one, and one with a wrong signature: nothing, and no panic.
        assert!(imports_of(b"test LARP_NO_MODS mods.rs").is_empty());
        assert!(imports_of(&with[..0x210]).len() <= 1);
        let mut wrong = with.clone();
        wrong[66] = b'\\';
        assert!(imports_of(&wrong).is_empty());
        // A real program, this test's own: Windows loads kernel32.dll with every one.
        let own = fs::read(std::env::current_exe().unwrap()).unwrap();
        assert!(imports_of(&own).iter().any(|name| name == "kernel32.dll"));
    }
    #[test]
    fn a_recipe_is_refused_before_anything_is_fetched_when_the_engine_cannot_run_it() {
        let by_id = |id: &str| *CATALOG.iter().find(|m| m.id == id).unwrap();
        let engine = |loader, imports: &[&str]| Engine {
            loader,
            imports: imports.iter().map(|s| s.to_string()).collect(),
        };
        // An engine as the user's are: the loader and the controller library.
        let usual = engine(true, &["kernel32.dll", "xinput1_4.dll"]);
        for m in CATALOG {
            assert_eq!(blocked(*m, &usual), None, "{}", m.id);
        }
        // Without the controller library only VISE has no way in; the message says what to do.
        let other = engine(true, &["kernel32.dll"]);
        let reason = blocked(by_id("vise"), &other).unwrap();
        assert!(reason.contains("xinput1_4.dll") && reason.contains("ViceHook"), "{reason}");
        for id in ["sixm", "kerosene", "vicehook", "riptide"] {
            assert_eq!(blocked(by_id(id), &other), None, "{id}");
        }
        // Without the mod loader nothing can work.
        let old = engine(false, &["xinput1_4.dll"]);
        assert!(CATALOG.iter().all(|m| blocked(*m, &old).unwrap().contains("no mod loader")));
        // From a file: a program with the loader's marks and the library, and one that is no
        // program (every recipe but VISE can still work with a loader that is there).
        let t = tempfile::tempdir().unwrap();
        let mut bytes = program(&["XINPUT1_4.dll"]);
        bytes.extend_from_slice(b"LARP_NO_MODS mods.rs");
        fs::write(t.path().join("a.exe"), &bytes).unwrap();
        assert!(blocks(&t.path().join("a.exe")).is_empty());
        fs::write(t.path().join("b.exe"), b"test LARP_NO_MODS mods.rs").unwrap();
        let b = blocks(&t.path().join("b.exe"));
        assert_eq!(b.keys().copied().collect::<Vec<_>>(), ["vise"]);
        let missing = blocks(&t.path().join("none.exe"));
        assert_eq!(missing.len(), CATALOG.len());
        assert!(missing["vise"].contains("could not be read"));
    }
    #[test]
    fn what_is_installed_decides_what_can_be_added() {
        let by_id = |id: &str| *CATALOG.iter().find(|m| m.id == id).unwrap();
        let have = |ids: &[&str]| -> Vec<Installed> {
            ids.iter()
                .map(|id| Installed {
                    id: id.to_string(),
                    tag: "1".into(),
                })
                .collect()
        };
        // Nothing installed: everything can be; an installed one can be updated.
        for m in CATALOG {
            assert_eq!(conflict(*m, &[]), None);
            assert_eq!(conflict(*m, &have(&[m.id])), None);
        }
        // One trainer at a time, named in the message; SixM goes with a trainer.
        let reason = conflict(by_id("vise"), &have(&["sixm", "vicehook"])).unwrap();
        assert!(reason.starts_with("Disable ViceHook / ViceMenu first"), "{reason}");
        assert!(conflict(by_id("riptide"), &have(&["kerosene"])).unwrap().contains("Kerosene"));
        assert_eq!(conflict(by_id("sixm"), &have(&["vicehook"])), None);
        assert_eq!(conflict(by_id("vicehook"), &have(&["sixm"])), None);
        // VISE and SixM not together, whichever comes second.
        assert!(conflict(by_id("vise"), &have(&["sixm"])).unwrap().starts_with("Disable SixM"));
        assert!(conflict(by_id("sixm"), &have(&["vise"])).unwrap().starts_with("Disable VISE"));
    }
    #[test]
    fn rejects_windows_archive_traversal_and_devices() {
        for name in [
            "../bad", "/bad", "C:/bad", "a\\b", "a/../b", "x:stream", "CON.txt", "foo.",
        ] {
            assert!(safe_rel(name).is_err(), "{name}");
        }
        assert!(safe_rel("mods/trainer.asi").is_ok());
    }
    #[test]
    fn local_mods_are_isolated_and_source_is_unchanged() {
        let t = tempfile::tempdir().unwrap();
        let root = t.path();
        let build = root.join("bin/version/larp.exe");
        fs::create_dir_all(build.parent().unwrap()).unwrap();
        fs::write(&build, b"test LARP_NO_MODS mods.rs").unwrap();
        let plugin = root.join("test.asi");
        fs::write(&plugin, b"fixture, never executed").unwrap();
        import_local(root, &build, &plugin).unwrap();
        let runtime = stage(root, &build).unwrap();
        assert_ne!(runtime.exe, build);
        assert_eq!(fs::read(runtime.exe).unwrap(), fs::read(&build).unwrap());
        assert!(!build.parent().unwrap().join("mods/test.asi").exists());
        assert!(import_local(root, &build, &plugin).is_err());
        let installed = local_files(root, &build).unwrap();
        remove_local(root, &build, &installed[0]).unwrap();
        assert_eq!(stage(root, &build).unwrap().exe, build);
        assert!(plugin.exists());
    }
}
