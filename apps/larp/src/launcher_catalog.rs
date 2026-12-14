//! Public catalogue discovery. Catalogue metadata is not installation authority.
//! Only known native deployment recipes in launcher_mods can install code.
use crate::launcher_mods as mods;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeSet, fs, io::Read, path::Path, time::Duration};

const INDEX: &str =
    "https://raw.githubusercontent.com/dazacode/gta6-mods-catalog/main/data/index.json";
const SH: &str = "https://gta6mods.sh/api/v1/mods";
const VM: &str = "https://api.vicemods6.com/v1/mods";
const LIMIT: u64 = 2_000_000;
/// The catalogues by the names the page shows, each with its address and its saved copy.
const SOURCES: [(&str, &str, &str); 3] = [
    (INDEX_NAME, INDEX, "github.json"),
    (SH_NAME, SH, "sh.json"),
    (VM_NAME, VM, "vm6.json"),
];
pub const INDEX_NAME: &str = "GitHub index";
pub const SH_NAME: &str = "mods.sh";
pub const VM_NAME: &str = "Vice Mods";
/// The source of what VIr installs itself, as the page names it.
pub const OWN_NAME: &str = "Built-in";
/// Whether Vice Mods is listed. Off since 2026-12-13: the site has withdrawn its downloads, so
/// nothing it lists can be had. While off its address is not asked, and a saved copy of its list
/// is not shown. Turn it on again if the downloads come back.
pub const VICE_MODS_LISTED: bool = false;
fn listed(source: &str) -> bool {
    VICE_MODS_LISTED || source != VM_NAME
}
/// The catalogues that are listed, by the names the page shows.
pub fn sources() -> impl Iterator<Item = &'static str> {
    SOURCES
        .into_iter()
        .map(|(name, _, _)| name)
        .filter(|name| listed(name))
}
/// The ways the page can order the list.
pub const SORTS: [&str; 4] = ["Most downloaded", "Best rated", "Newest", "Name"];
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Entry {
    pub name: String,
    pub summary: String,
    pub category: String,
    pub version: String,
    pub source: String,
    pub page: String,
    pub author: String,
    pub compatibility: String,
    pub dependencies: String,
    pub downloads: u64,
    pub recipe: Option<String>,
    /// The catalogue's own tags, comma separated.
    pub tags: String,
    /// The day of the last change as the catalogue gives it, year first.
    pub updated: String,
    /// The average of the catalogue's ratings and how many there are; 0 of them means none.
    pub rating: f32,
    pub ratings: u64,
    /// The index's grade of how well an entry can be checked and installed, A the best.
    pub grade: String,
}
#[derive(Default, Debug)]
pub struct Catalog {
    pub entries: Vec<Entry>,
    pub notices: Vec<String>,
}
fn string(v: &Value, k: &str) -> String {
    v.get(k)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .chars()
        .take(1000)
        .collect()
}
fn strings(v: &Value) -> String {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .take(20)
        .collect::<Vec<_>>()
        .join(", ")
}
fn slug(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 100
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
        && s != "."
        && s != ".."
}
fn github_repo(url: &str) -> Option<&str> {
    let repo = url.strip_prefix("https://github.com/")?;
    let mut parts = repo.split('/');
    if slug(parts.next()?) && slug(parts.next()?) && parts.next().is_none() {
        Some(repo)
    } else {
        None
    }
}
fn recipe_for(repo: &str) -> Option<String> {
    mods::CATALOG
        .iter()
        .find(|m| m.repo.eq_ignore_ascii_case(repo))
        .map(|m| m.id.to_owned())
}
/// Whether an index entry is something VIr could load or apply as a mod, by the index's own
/// fields; no entry is judged by its name.
fn loadable(x: &Value) -> bool {
    // Not a mod at all: an engine or a fork of one, a launcher, research, a tool or converter,
    // or a patch (a change to an engine, a console or the game's files that some other tool
    // applies).
    if matches!(
        string(x, "kind").as_str(),
        "port" | "launcher" | "research" | "tool" | "utility" | "patch"
    ) || matches!(string(x, "category").as_str(), "ports" | "research")
    {
        return false;
    }
    // Made for the title as VIr runs it, the console's build on a PC ("pc-port"). "pc" alone is
    // the PC game, which VIr does not run.
    if !strings(&x["targets"]).split(", ").any(|t| t == "pc-port") {
        return false;
    }
    // Something to install: a released file of a kind "Install package…" takes. An entry that
    // is to be built from its source has none.
    string(x, "install") == "download-asset"
        && x["artifacts"].as_array().into_iter().flatten().any(|a| {
            let name = string(a, "name").to_ascii_lowercase();
            [".zip", ".dll", ".asi"].iter().any(|end| name.ends_with(end))
        })
}
fn fetch(url: &str) -> Result<Value> {
    let c = reqwest::blocking::Client::builder()
        .user_agent("VIr-catalog-research/1.0")
        .timeout(Duration::from_secs(12))
        .redirect(reqwest::redirect::Policy::none())
        .build()?;
    let r = c
        .get(url)
        .header("Accept", "application/json")
        .send()?
        .error_for_status()?;
    let mut bytes = Vec::new();
    r.take(LIMIT + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= LIMIT, "Catalogue exceeds size limit");
    Ok(serde_json::from_slice(&bytes)?)
}
/// A catalogue's whole list. Vice Mods gives its list in pages, each naming the next.
fn fetch_source(source: &str, url: &str) -> Result<Value> {
    let mut first = fetch(url)?;
    if source != VM_NAME {
        return Ok(first);
    }
    let mut rows = first["items"]
        .as_array()
        .context("Missing catalogue entries")?
        .clone();
    let mut cursor = first["nextCursor"].as_str().map(str::to_owned);
    let mut cursors = BTreeSet::new();
    let mut ids: BTreeSet<String> = rows
        .iter()
        .filter_map(|x| x["id"].as_str().map(str::to_owned))
        .collect();
    for _ in 0..20 {
        let Some(next) = cursor.take() else {
            break;
        };
        ensure!(
            next.len() <= 1024 && cursors.insert(next.clone()),
            "Invalid or repeated catalogue cursor"
        );
        let mut page_url = reqwest::Url::parse(url)?;
        page_url.query_pairs_mut().append_pair("cursor", &next);
        let page = fetch(page_url.as_str())?;
        for x in page["items"]
            .as_array()
            .context("Missing paginated entries")?
        {
            if let Some(id) = x["id"].as_str() {
                if ids.insert(id.to_owned()) {
                    rows.push(x.clone());
                }
            }
        }
        ensure!(rows.len() <= 2000, "Too many catalogue entries");
        cursor = page["nextCursor"].as_str().map(str::to_owned);
    }
    ensure!(cursor.is_none(), "Catalogue exceeds page limit");
    first["items"] = Value::Array(rows);
    first["nextCursor"] = Value::Null;
    ensure!(
        serde_json::to_vec(&first)?.len() as u64 <= LIMIT,
        "Combined catalogue exceeds size limit"
    );
    Ok(first)
}
fn day(s: &str) -> String {
    s.chars().take(10).collect()
}
fn parse(source: &str, v: &Value) -> Result<Vec<Entry>> {
    let key = match source {
        INDEX_NAME => "entries",
        SH_NAME => "mods",
        VM_NAME => "items",
        _ => anyhow::bail!("Unknown catalogue source"),
    };
    if source == INDEX_NAME {
        ensure!(
            v["schema_version"].as_u64() == Some(1),
            "Unsupported index schema"
        );
    }
    let rows = v[key].as_array().context("Missing catalogue entries")?;
    ensure!(rows.len() <= 2000, "Too many catalogue entries");
    let mut out = Vec::new();
    for x in rows {
        let name = string(x, "name");
        if name.is_empty() {
            continue;
        }
        let mut e = Entry {
            name,
            summary: string(x, "summary"),
            category: string(x, "kind"),
            version: string(x, "version"),
            source: source.into(),
            page: String::new(),
            author: String::new(),
            compatibility: "Not tested in VIr".into(),
            ..Entry::default()
        };
        match source {
            INDEX_NAME => {
                let repo = string(x, "repo");
                let Some(repo_name) = github_repo(&repo) else {
                    continue;
                };
                let category = string(x, "category");
                // Only what VIr installs itself, or what the index's own fields make a mod VIr
                // could load: not other engines, tools, dumps, benchmarks or research.
                let known = recipe_for(repo_name);
                if known.is_none() && !loadable(x) {
                    continue;
                }
                // The index grades how well an entry can be checked and installed, A to F, from a
                // score of 0 to 100; its README asks to keep E and F (F is 66 and up) away from
                // the list. A limit of 3 here once hid everything but the entries scored 0.
                let grade = string(x, "trust");
                if string(x, "status").eq_ignore_ascii_case("malware")
                    || matches!(grade.as_str(), "E" | "F")
                    || x["risk"].as_u64().unwrap_or(0) >= 66
                {
                    continue;
                }
                e.grade = grade;
                e.updated = day(&string(x, "updated"));
                e.page = repo.clone();
                e.author = repo_name.split('/').next().unwrap_or_default().into();
                e.category = category;
                e.recipe = known;
                e.compatibility = format!("Targets: {} · VIr untested", strings(&x["targets"]));
            }
            SH_NAME => {
                if string(x, "kind") == "tool" {
                    continue;
                }
                let id = string(x, "slug");
                if !slug(&id) {
                    continue;
                }
                e.page = format!("https://gta6mods.sh/m/{id}");
                e.author = string(x, "author");
                e.dependencies = strings(&x["needs"]);
                e.downloads = x["downloads"].as_u64().unwrap_or(0);
                e.updated = day(&string(x, "updated"));
                e.compatibility = format!("Source: {} · VIr untested", string(x, "on_build"));
                if id == "vicehook" && e.author.eq_ignore_ascii_case("0x000null") {
                    e.recipe = Some("vicehook".into());
                }
            }
            VM_NAME => {
                if x["nsfw"].as_bool() == Some(true) {
                    continue;
                }
                // The page of a mod is named by its owner and its own short name.
                let place = if x["page"].is_object() {
                    &x["page"]
                } else {
                    &x["ref"]
                };
                let (owner, id) = (string(place, "owner"), string(place, "slug"));
                if !slug(&owner) || !slug(&id) {
                    continue;
                }
                e.page = format!("https://vicemods6.com/mods/{owner}/{id}");
                e.author = string(&x["author"], "displayName");
                e.category = strings(&x["categories"]);
                e.tags = strings(&x["tags"]);
                e.version = string(&x["latestVersion"], "version");
                e.downloads = x["stats"]["downloads"].as_u64().unwrap_or(0);
                e.rating = x["stats"]["rating"]["avg"].as_f64().unwrap_or(0.) as f32;
                e.ratings = x["stats"]["rating"]["count"].as_u64().unwrap_or(0);
                e.updated = day(&string(x, "updatedAt"));
                // These packages are made for that site's own loader, which has its own way of
                // starting the game. Nothing is concluded from a name: none of them is installable
                // here until VIr can start that loader.
                e.compatibility = "Made for the Vice Mods loader".into();
            }
            _ => unreachable!(),
        }
        out.push(e);
    }
    Ok(out)
}
pub fn load(root: &Path) -> Catalog {
    load_with(root, fetch_source)
}
/// As load, with the way a source's list is fetched given: its name and its address.
fn load_with(root: &Path, get: impl Fn(&str, &str) -> Result<Value>) -> Catalog {
    let cache = root.join(".vir/catalog");
    let mut result = Catalog::default();
    let mut seen = BTreeSet::new();
    // A source that is not listed is not asked, and its saved copy is not read.
    for (source, url, file) in SOURCES.into_iter().filter(|s| listed(s.0)) {
        let path = cache.join(file);
        let online = get(source, url).and_then(|v| Ok((parse(source, &v)?, v)));
        let entries = match online {
            Ok((rows, v)) => {
                if fs::create_dir_all(&cache).is_ok() {
                    if let Ok(bytes) = serde_json::to_vec(&v) {
                        let _ = fs::write(&path, bytes);
                    }
                }
                result
                    .notices
                    .push(format!("{source}: {} live entries", rows.len()));
                rows
            }
            Err(err) => {
                let saved = fs::metadata(&path)
                    .ok()
                    .filter(|m| m.len() <= LIMIT)
                    .and_then(|_| fs::read(&path).ok())
                    .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
                    .and_then(|v| parse(source, &v).ok());
                if let Some(rows) = saved {
                    result
                        .notices
                        .push(format!("{source}: cached ({})", rows.len()));
                    rows
                } else {
                    result
                        .notices
                        .push(format!("{source}: unavailable ({err})"));
                    Vec::new()
                }
            }
        };
        for e in entries {
            // Same display name in multiple feeds is not proof of the same artifact.
            let key = format!("{}:{}", e.source, e.page.to_lowercase());
            if seen.insert(key) {
                result.entries.push(e);
            }
        }
    }
    result.entries.sort_by(|a, b| {
        b.downloads
            .cmp(&a.downloads)
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });
    result
}
/// A category's name without what tells one from many, in small letters: the sources write
/// "script" and "scripts", "utility" and "utilities" for the same thing.
fn category_key(name: &str) -> String {
    let name = name.trim().to_lowercase();
    if let Some(stem) = name.strip_suffix("ies").filter(|stem| stem.len() >= 2) {
        return format!("{stem}y");
    }
    if let Some(stem) = name.strip_suffix('s') {
        if stem.len() >= 2 && !stem.ends_with('s') {
            return stem.to_owned();
        }
    }
    name
}
/// Whether two names are one category: the same word, for one or for many.
pub fn same_category(a: &str, b: &str) -> bool {
    category_key(a) == category_key(b)
}
/// The categories of a list with how many entries each has, the fullest first. One written for
/// one and for many ("script", "scripts") is one category, named the longer way it was seen.
pub fn categories(rows: &[&Entry]) -> Vec<(String, usize)> {
    let mut count = std::collections::BTreeMap::<String, (usize, BTreeSet<String>)>::new();
    for e in rows {
        let mut counted = BTreeSet::new();
        for c in e.category.split(", ").filter(|c| !c.is_empty()) {
            let key = category_key(c);
            let (entries, forms) = count.entry(key.clone()).or_default();
            forms.insert(c.trim().to_lowercase());
            // An entry that names a category both ways is one entry of it.
            if counted.insert(key) {
                *entries += 1;
            }
        }
    }
    let mut all: Vec<_> = count
        .into_values()
        .map(|(entries, forms)| {
            let name = forms.into_iter().max_by_key(String::len).unwrap_or_default();
            (name, entries)
        })
        .collect();
    all.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    all
}
/// One card for a mod VIr installs itself. `own` are VIr's entries of them; what the catalogues
/// list of the same project goes onto VIr's entry and is not a card of its own: the version of
/// the catalogue entry changed last, the downloads, the day of the last change, the categories
/// and the catalogues' names. Returns VIr's entries, and the catalogue entries that are left.
///
/// A catalogue entry is the same project only where `parse` named VIr's recipe for it, which it
/// does by the author and the project (the repository, or the site's own short name with its
/// author), never by what the entry is called.
pub fn fold(mut own: Vec<Entry>, rows: &[Entry]) -> (Vec<Entry>, Vec<Entry>) {
    let mut rest = Vec::new();
    for e in rows {
        let same = own
            .iter_mut()
            .find(|o| e.recipe.is_some() && o.recipe == e.recipe);
        let Some(o) = same else {
            rest.push(e.clone());
            continue;
        };
        if !e.version.is_empty() && (o.version.is_empty() || e.updated > o.updated) {
            o.version = e.version.clone();
        }
        if e.updated > o.updated {
            o.updated = e.updated.clone();
        }
        // Each catalogue counts its own downloads: the larger count, not a sum of two counts
        // that may be of the same files.
        o.downloads = o.downloads.max(e.downloads);
        if e.ratings > o.ratings {
            (o.rating, o.ratings) = (e.rating, e.ratings);
        }
        if o.dependencies.is_empty() {
            o.dependencies = e.dependencies.clone();
        }
        for c in e.category.split(", ").filter(|c| !c.is_empty()) {
            if !o.category.split(", ").any(|have| same_category(have, c)) {
                if !o.category.is_empty() {
                    o.category.push_str(", ");
                }
                o.category.push_str(c);
            }
        }
        if !o.source.split(", ").any(|have| have == e.source) {
            o.source = format!("{}, {}", o.source, e.source);
        }
    }
    (own, rest)
}
/// What to tell a player when a catalogue's list could not be fetched, from the notices of
/// `load`; nothing when every list came in.
pub fn trouble(notices: &[String]) -> Option<String> {
    let mut names = Vec::new();
    let mut saved = false;
    for notice in notices {
        if let Some((source, _)) = notice.split_once(": cached (") {
            names.push(source);
            saved = true;
        } else if let Some((source, _)) = notice.split_once(": unavailable (") {
            names.push(source);
        }
    }
    let (who, lists) = match names.as_slice() {
        [] => return None,
        [one] => ((*one).to_owned(), "list"),
        [most @ .., last] => (format!("{} and {last}", most.join(", ")), "lists"),
    };
    Some(if saved {
        format!("Could not get the {lists} from {who}: showing what was saved earlier.")
    } else {
        format!("Could not get the {lists} from {who}.")
    })
}
/// Whether an entry is of this source ("All sources" for any) and has the words searched for.
/// What VIr installs itself is also of every catalogue that lists it.
pub fn matches(e: &Entry, source: &str, query: &str) -> bool {
    (source == "All sources" || e.source.split(", ").any(|of| of == source))
        && format!(
            "{} {} {} {} {} {}",
            e.name, e.summary, e.category, e.author, e.dependencies, e.tags
        )
        .to_lowercase()
        .contains(&query.to_lowercase())
}
/// Whether an entry is in this category; an empty one means all.
pub fn in_category(e: &Entry, category: &str) -> bool {
    category.is_empty() || e.category.split(", ").any(|c| same_category(c, category))
}
/// Orders a list one of the ways of SORTS; what is equal goes by name.
pub fn sort(rows: &mut [Entry], by: &str) {
    let name = |a: &Entry, b: &Entry| a.name.to_lowercase().cmp(&b.name.to_lowercase());
    match by {
        "Best rated" => rows.sort_by(|a, b| {
            // An entry nobody has rated comes after every rated one.
            (b.ratings > 0)
                .cmp(&(a.ratings > 0))
                .then_with(|| b.rating.total_cmp(&a.rating))
                .then_with(|| b.ratings.cmp(&a.ratings))
                .then_with(|| name(a, b))
        }),
        "Newest" => rows.sort_by(|a, b| b.updated.cmp(&a.updated).then_with(|| name(a, b))),
        "Name" => rows.sort_by(name),
        _ => rows.sort_by(|a, b| b.downloads.cmp(&a.downloads).then_with(|| name(a, b))),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn index_rejects_non_repo_url_and_port() {
        let v = serde_json::json!({"schema_version":1,"entries":[
            {"name":"Fake","repo":"https://evil.invalid/a/b","kind":"menu"},
            {"name":"Runtime","repo":"https://github.com/a/b","kind":"port","targets":["pc"]},
            {"name":"ViceHook","repo":"https://github.com/0x000NULL/vicehook","kind":"framework","targets":["pc-port"]}
        ]});
        let rows = parse(INDEX_NAME, &v).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].recipe.as_deref(), Some("vicehook"));
    }
    #[test]
    fn index_shows_what_it_grades_installable() {
        // The index scores from 0 to 100 and grades from A to F; rows as it has them.
        let v = serde_json::json!({"schema_version":1,"entries":[
            {"name":"Radio","repo":"https://github.com/a/radio","kind":"audio","category":"audio","targets":["pc-port"],"install":"download-asset","artifacts":[{"name":"radio.zip"}],"status":"verified","risk":5,"trust":"A","updated":"2026-12-01T10:00:00Z"},
            {"name":"Pack","repo":"https://github.com/a/pack","kind":"menu","category":"scripts","targets":["xbox","pc-port"],"install":"download-asset","artifacts":[{"name":"Pack.ASI"}],"status":"verified","risk":30,"trust":"C"},
            {"name":"Broken","repo":"https://github.com/a/broken","kind":"menu","category":"scripts","targets":["pc-port"],"install":"download-asset","artifacts":[{"name":"b.zip"}],"status":"verified","risk":70,"trust":"F"},
            {"name":"Bad","repo":"https://github.com/a/bad","kind":"menu","category":"scripts","targets":["pc-port"],"install":"download-asset","artifacts":[{"name":"b.zip"}],"status":"malware","risk":0,"trust":"A"}
        ]});
        let rows = parse(INDEX_NAME, &v).unwrap();
        let names: Vec<_> = rows.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["Radio", "Pack"]);
        assert_eq!((rows[0].grade.as_str(), rows[0].updated.as_str()), ("A", "2026-12-01"));
    }
    #[test]
    fn vice_mods_entries_are_listed_and_never_installable() {
        // Rows in the form of the site's list, cut down; the second has no page of its own.
        let v = serde_json::json!({"items":[
            {"name":"Menu","summary":"A menu.","kind":"plugin","categories":["gameplay","tools"],"tags":["menu","vise"],
             "author":{"displayName":"Someone"},"latestVersion":{"version":"4.0.1","sizeBytes":74057676},
             "page":{"owner":"opensource","slug":"menu"},"ref":{"owner":"vicemods","slug":"menu"},
             "stats":{"downloads":1034,"followers":5,"rating":{"avg":4.2,"count":6}},"nsfw":false,
             "updatedAt":"2026-12-11T11:56:12.758Z","download":"https://evil.invalid/x.zip"},
            {"name":"Kerosene","categories":["vehicles"],"ref":{"owner":"vicemods","slug":"kerosene"},"stats":{"downloads":7}},
            {"name":"Hidden","nsfw":true,"ref":{"owner":"a","slug":"b"}},
            {"name":"Bad","ref":{"owner":"..","slug":"../x"}}
        ],"nextCursor":null,"total":4});
        let rows = parse(VM_NAME, &v).unwrap();
        assert_eq!(rows.len(), 2);
        let e = &rows[0];
        assert_eq!(e.page, "https://vicemods6.com/mods/opensource/menu");
        assert_eq!((e.author.as_str(), e.version.as_str()), ("Someone", "4.0.1"));
        assert_eq!((e.downloads, e.ratings, e.updated.as_str()), (1034, 6, "2026-12-11"));
        assert_eq!((e.category.as_str(), e.tags.as_str()), ("gameplay, tools", "menu, vise"));
        assert!((e.rating - 4.2).abs() < 1e-6);
        assert_eq!(rows[1].page, "https://vicemods6.com/mods/vicemods/kerosene");
        // Not even a name the launcher has a recipe for makes one of them installable.
        assert!(rows.iter().all(|e| e.recipe.is_none()));
    }
    #[test]
    fn the_index_lists_mods_and_not_engines_tools_or_sources() {
        // Rows with the fields of the index's own entries of each sort; the names say nothing.
        let row = |name: &str, kind: &str, category: &str, targets: &[&str], install: &str, files: &[&str]| {
            serde_json::json!({
                "name": name, "repo": format!("https://github.com/a/{name}"), "kind": kind,
                "category": category, "targets": targets, "install": install,
                "artifacts": files.iter().map(|f| serde_json::json!({"name": f, "kind": "archive"})).collect::<Vec<_>>(),
                "status": "verified", "risk": 5, "trust": "A",
            })
        };
        let zip = &["release.zip"][..];
        let v = serde_json::json!({"schema_version":1,"entries":[
            // Shown: a trainer and a menu for the console's build on a PC, with a released file.
            row("a", "menu", "scripts", &["xbox", "pc-port"], "download-asset", zip),
            row("b", "framework", "tools", &["xbox", "pc-port"], "download-asset", zip),
            // Another engine, a decoder with a benchmark: patches. A converter: a utility.
            row("c", "patch", "scripts", &["xbox", "pc-port"], "download-asset", zip),
            row("d", "utility", "scripts", &["xbox", "pc-port"], "download-asset", &["a.zip", "a.exe"]),
            row("e", "tool", "tools", &["pc-port"], "download-asset", zip),
            row("f", "port", "ports", &["pc-port"], "download-asset", zip),
            row("g", "research", "research", &["pc-port"], "download-asset", zip),
            row("h", "launcher", "tools", &["pc-port"], "download-asset", zip),
            // For the PC game only, which VIr does not run.
            row("i", "audio", "audio", &["pc"], "download-asset", zip),
            // To be built from its source, or with no file a package can be: nothing to install.
            row("j", "map", "maps", &["pc-port"], "git-build", &[]),
            row("k", "menu", "scripts", &["pc-port"], "git-clone", zip),
            row("l", "menu", "scripts", &["pc-port"], "download-asset", &["patch.xml"]),
            // What VIr installs itself is shown whatever its fields say.
            {"name":"m","repo":"https://github.com/0x000NULL/vicehook","kind":"tool","category":"tools","targets":["pc"],"install":"git-build"}
        ]});
        let rows = parse(INDEX_NAME, &v).unwrap();
        let names: Vec<_> = rows.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["a", "b", "m"]);
        assert_eq!(rows[2].recipe.as_deref(), Some("vicehook"));
    }
    #[test]
    fn a_source_that_is_not_listed_is_neither_asked_nor_shown() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join(".vir/catalog");
        fs::create_dir_all(&cache).unwrap();
        // Saved copies from an earlier day: one of Vice Mods, one of the index.
        let saved = serde_json::json!({"items":[
            {"name":"Menu","ref":{"owner":"vicemods","slug":"menu"},"stats":{"downloads":7}}
        ]});
        assert_eq!(parse(VM_NAME, &saved).unwrap().len(), 1);
        fs::write(cache.join("vm6.json"), saved.to_string()).unwrap();
        let index = serde_json::json!({"schema_version":1,"entries":[
            {"name":"Radio","repo":"https://github.com/a/radio","kind":"audio","category":"audio","targets":["pc-port"],"install":"download-asset","artifacts":[{"name":"radio.zip"}],"status":"verified","risk":5,"trust":"A"}
        ]});
        fs::write(cache.join("github.json"), index.to_string()).unwrap();
        // No network: every source that is asked is noted and fails, so the saved copies count.
        let asked = std::cell::RefCell::new(Vec::new());
        let result = load_with(dir.path(), |source, url| {
            asked.borrow_mut().push((source.to_owned(), url.to_owned()));
            anyhow::bail!("offline")
        });
        let asked = asked.into_inner();
        let names: Vec<_> = result.entries.iter().map(|e| e.name.as_str()).collect();
        // The index's saved copy is shown either way: the control.
        assert!(names.contains(&"Radio"), "{names:?}");
        assert!(asked.iter().any(|(source, _)| source == INDEX_NAME));
        let vice_asked = asked.iter().any(|(source, url)| source == VM_NAME || url == VM);
        let vice_shown = result.entries.iter().any(|e| e.source == VM_NAME)
            || result.notices.iter().any(|n| n.starts_with(VM_NAME));
        assert_eq!((vice_asked, vice_shown), (VICE_MODS_LISTED, VICE_MODS_LISTED));
        assert_eq!(sources().any(|name| name == VM_NAME), VICE_MODS_LISTED);
    }
    #[test]
    fn the_list_is_filtered_and_ordered() {
        let entry = |name: &str, source: &str, category: &str, downloads, rating, ratings, updated: &str| Entry {
            name: name.into(),
            source: source.into(),
            category: category.into(),
            downloads,
            rating,
            ratings,
            updated: updated.into(),
            ..Entry::default()
        };
        let mut rows = vec![
            entry("Beta", VM_NAME, "gameplay, vehicles", 50, 3.0, 2, "2026-12-01"),
            entry("alpha", VM_NAME, "vehicles", 900, 0., 0, "2026-12-09"),
            entry("Gamma", INDEX_NAME, "audio", 0, 4.5, 1, "2026-11-20"),
        ];
        let names = |rows: &[Entry]| rows.iter().map(|e| e.name.clone()).collect::<Vec<_>>().join(" ");
        sort(&mut rows, "Most downloaded");
        assert_eq!(names(&rows), "alpha Beta Gamma");
        sort(&mut rows, "Best rated");
        assert_eq!(names(&rows), "Gamma Beta alpha");
        sort(&mut rows, "Newest");
        assert_eq!(names(&rows), "alpha Beta Gamma");
        sort(&mut rows, "Name");
        assert_eq!(names(&rows), "alpha Beta Gamma");
        let all: Vec<&Entry> = rows.iter().collect();
        assert_eq!(
            categories(&all),
            [("vehicles".to_owned(), 2), ("audio".to_owned(), 1), ("gameplay".to_owned(), 1)]
        );
        assert!(matches(&rows[1], "All sources", "BET") && !matches(&rows[1], INDEX_NAME, ""));
        assert!(in_category(&rows[1], "Vehicles") && in_category(&rows[1], ""));
        assert!(!in_category(&rows[2], "vehicles"));
    }
    #[test]
    fn a_category_written_for_one_and_for_many_is_one_category() {
        let entry = |category: &str| Entry {
            category: category.into(),
            ..Entry::default()
        };
        let rows = [
            entry("script"),
            entry("Scripts"),
            entry("scripts, script"),
            entry("utility"),
            entry("utilities"),
            entry("maps"),
            entry("ui"),
            entry("class"),
        ];
        let all: Vec<&Entry> = rows.iter().collect();
        assert_eq!(
            categories(&all),
            [
                ("scripts".to_owned(), 3),
                ("utilities".to_owned(), 2),
                ("class".to_owned(), 1),
                ("maps".to_owned(), 1),
                ("ui".to_owned(), 1),
            ]
        );
        // A click on the one category shows the entries of both spellings.
        assert!(in_category(&rows[0], "scripts") && in_category(&rows[1], "script"));
        assert!(in_category(&rows[3], "Utilities") && in_category(&rows[4], "utility"));
        assert!(same_category("Script", "scripts") && !same_category("script", "maps"));
        // Different words stay different categories.
        assert!(!in_category(&rows[5], "map packs") && !same_category("class", "clas"));
        // One alone keeps the name the source gave it.
        assert_eq!(categories(&[&rows[0]]), [("script".to_owned(), 1)]);
    }
    #[test]
    fn what_vir_installs_is_one_card_with_what_the_catalogues_know() {
        let own = |name: &str, recipe: &str, repo: &str| Entry {
            name: name.into(),
            source: OWN_NAME.into(),
            page: format!("https://github.com/{repo}"),
            recipe: Some(recipe.into()),
            ..Entry::default()
        };
        let index = serde_json::json!({"schema_version":1,"entries":[
            {"name":"vicehook","repo":"https://github.com/0x000NULL/vicehook","kind":"framework","category":"tools","targets":["pc-port"],"version":"0.3.0","status":"verified","risk":20,"trust":"B","updated":"2026-12-01T08:00:00Z"},
            // Called the same, by somebody else: another project.
            {"name":"vicehook","repo":"https://github.com/somebody/vicehook","kind":"menu","category":"scripts","targets":["pc-port"],"install":"download-asset","artifacts":[{"name":"vicehook.zip"}],"version":"9.0","status":"verified","risk":5,"trust":"A","updated":"2026-12-10T08:00:00Z"}
        ]});
        let site = serde_json::json!({"mods":[
            {"slug":"vicehook","name":"ViceHook","author":"0x000null","kind":"script","version":"0.3.2","downloads":185,"updated":"2026-12-05T10:00:00Z"},
            // The same short name on the site under another author, and a name that only looks
            // like it: neither is VIr's ViceHook.
            {"slug":"vicehook","name":"ViceHook","author":"impostor","kind":"script","version":"1.0","downloads":9000},
            {"slug":"vicehook-plus","name":"ViceHook / ViceMenu","author":"0x000null","kind":"script","version":"2.0","downloads":7}
        ]});
        let mut rows = parse(INDEX_NAME, &index).unwrap();
        rows.extend(parse(SH_NAME, &site).unwrap());
        assert_eq!(rows.len(), 5);
        let (own, rest) = fold(
            vec![
                own("ViceHook / ViceMenu", "vicehook", "0x000NULL/vicehook"),
                own("Riptide", "riptide", "Dev-gu/Riptide"),
            ],
            &rows,
        );
        // One card of it, VIr's, with nothing lost that the catalogues knew.
        assert_eq!(own.len(), 2);
        let hook = &own[0];
        assert_eq!(hook.name, "ViceHook / ViceMenu");
        assert_eq!(hook.recipe.as_deref(), Some("vicehook"));
        assert_eq!(hook.version, "0.3.2", "the version of the entry changed last");
        assert_eq!(hook.updated, "2026-12-05");
        assert_eq!(hook.downloads, 185);
        assert_eq!(hook.page, "https://github.com/0x000NULL/vicehook");
        assert_eq!(hook.category, "tools, script");
        assert_eq!(hook.source, format!("{OWN_NAME}, {INDEX_NAME}, {SH_NAME}"));
        assert!(matches(hook, SH_NAME, "") && matches(hook, OWN_NAME, "") && in_category(hook, "scripts"));
        // What no catalogue lists is as it was.
        assert_eq!((own[1].version.as_str(), own[1].source.as_str()), ("", OWN_NAME));
        // The three that are called alike are cards of their own, with no recipe of VIr's.
        let apart: Vec<_> = rest
            .iter()
            .map(|e| (e.name.as_str(), e.author.as_str(), e.version.as_str()))
            .collect();
        assert_eq!(
            apart,
            [
                ("vicehook", "somebody", "9.0"),
                ("ViceHook", "impostor", "1.0"),
                ("ViceHook / ViceMenu", "0x000null", "2.0"),
            ]
        );
        assert!(rest.iter().all(|e| e.recipe.is_none()));
    }
    #[test]
    fn a_list_that_could_not_be_fetched_is_said_in_one_plain_line() {
        let notices = |all: &[&str]| all.iter().map(|n| (*n).to_owned()).collect::<Vec<_>>();
        assert_eq!(trouble(&notices(&["GitHub index: 3 live entries", "mods.sh: 1 live entries"])), None);
        assert_eq!(trouble(&[]), None);
        assert_eq!(
            trouble(&notices(&["GitHub index: 3 live entries", "mods.sh: cached (1)"])).as_deref(),
            Some("Could not get the list from mods.sh: showing what was saved earlier.")
        );
        assert_eq!(
            trouble(&notices(&["GitHub index: unavailable (timed out)", "mods.sh: unavailable (timed out)"])).as_deref(),
            Some("Could not get the lists from GitHub index and mods.sh.")
        );
        assert_eq!(
            trouble(&notices(&["GitHub index: cached (3)", "mods.sh: unavailable (timed out)"])).as_deref(),
            Some("Could not get the lists from GitHub index and mods.sh: showing what was saved earlier.")
        );
    }
    #[test]
    fn site_metadata_never_supplies_downloads() {
        let v = serde_json::json!({"mods":[{"slug":"../../bad","name":"Bad"},{"slug":"turf","name":"TURF","needs":["ViceHook"],"download":"https://evil.invalid/mod.dll"}]});
        let rows = parse(SH_NAME, &v).unwrap();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].recipe.is_none());
        assert_eq!(rows[0].dependencies, "ViceHook");
    }
}
