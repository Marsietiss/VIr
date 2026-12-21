//! The switch registry (SWITCH-CLEANUP-2): one entry for every `LARP_*` name the code reads, in
//! `switches.tsv` beside this file (name, subsystem, kind, code default, values, control-port word,
//! key, description, last measured result). Static data, compiled only by tests: no runtime
//! cost, no behaviour change, no key change. It extends the manifest's own lists: an entry's
//! key column must agree with `larp_shader::SWITCHES` (`Shader`) and [`super::RUNTIME_ONLY`]
//! and its prefixes (`Runtime`); `-` is a test-only name.
//!
//! [`switch_registry_is_complete_and_the_reference_current`] fails when a name read has no
//! entry, an entry names something nothing reads, or `docs/switches.md` and
//! `docs/settings-for-players.md` are stale. Regenerate them with
//! `cargo test -p larp-gpu --lib write_switch_reference -- --ignored`.
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

/// The kinds an entry may have.
const KINDS: [&str; 7] =
    ["Player setting", "Setting", "Hardware dependent", "Picture option", "Fix under test", "Diagnostic", "Test only"];

fn sources(dir: &Path, names: &mut BTreeSet<String>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            if !path.ends_with("target") {
                sources(&path, names);
            }
        } else if path.extension().is_some_and(|x| x == "rs") && !path.ends_with("manifest/registry.rs") {
            scan(&path, &fs::read_to_string(&path).unwrap(), names);
        }
    }
}

// Include test readers, not synthetic keys in the tests of the inventory itself.
// List declarations must never be able to count themselves as a reader.
fn scan(path: &Path, source: &str, names: &mut BTreeSet<String>) {
    let mut skip: Option<&str> = None;
    for line in source.lines() {
        if let Some(end) = skip {
            if line == end || (end == "];" && line.trim_end().ends_with(end)) {
                skip = None;
            }
            continue;
        }
        if path.ends_with("pipeline/manifest.rs") && line == "mod tests {" { break; }
        if path.ends_with("apps/larp/src/main.rs") && line == "mod release_default_tests {" {
            skip = Some("}");
            continue;
        }
        if [
            "const RELEASE_DEFAULTS:", "pub const CODE_DEFAULTS:", "const DEFAULT_ENV:",
            "const RUNTIME_ONLY:", "const RETIRED_ENV:", "pub const SWITCHES:", "const COUPLED:",
            "pub const ON_UNSET:", "pub const ON_UNSET_OWN:", "pub const WORD_DEFAULTS:",
        ]
            .iter().any(|prefix| line.starts_with(prefix)) {
            if !line.contains("];") { skip = Some("];"); }
            continue;
        }
        let code = line.split("//").next().unwrap();
        for (start, _) in code.match_indices('"') {
            let Some(word) = code[start + 1..].split_once('"').map(|(s, _)| s) else { continue };
            if word.is_empty() || word.ends_with('_') { continue; }
            if path.ends_with("overlay/panels.rs") && word.starts_with("panel_")
                && word.bytes().all(|c| c.is_ascii_lowercase() || c == b'_') {
                names.insert(format!("LARP_{}", word.to_ascii_uppercase()));
            }
            if !word.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_') { continue; }
            if word.starts_with("LARP_") {
                if !matches!(word, "LARP_X" | "LARP_TEST" | "LARP_NO_SUCH_SWITCH") {
                    names.insert(word.to_owned());
                }
            } else if path.ends_with("pipeline/make/stream.rs")
                && ["small(", "n(", "get("].iter().any(|p| code[..start].ends_with(p)) {
                names.insert(format!("LARP_RAM_STREAM_{word}"));
            }
        }
    }
}

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap()
}

/// The key a name has by the manifest's and the translator's lists.
fn key_of(name: &str) -> &'static str {
    if larp_shader::SWITCHES.contains(&name) {
        "Shader"
    } else if super::RUNTIME_ONLY.contains(&name) || super::RUNTIME_ONLY_PREFIXES.iter().any(|p| name.starts_with(p)) {
        "Runtime"
    } else {
        "Manifest"
    }
}

type Row<'a> = [&'a str; 9];

fn registry() -> Vec<Row<'static>> {
    let mut seen = BTreeSet::new();
    let rows: Vec<Row<'static>> = include_str!("switches.tsv")
        .lines()
        .skip(1)
        .map(|line| {
            let cols: Row = line.split('\t').collect::<Vec<_>>().try_into().expect("nine registry fields");
            assert!(cols.iter().all(|c| !c.is_empty()), "empty field for {}", cols[0]);
            assert!(seen.insert(cols[0]), "duplicate {}", cols[0]);
            assert!(KINDS.contains(&cols[2]), "{}: kind {:?}", cols[0], cols[2]);
            let key = if cols[2] == "Test only" { "-" } else { key_of(cols[0]) };
            assert_eq!(cols[6], key, "{}: key column", cols[0]);
            cols
        })
        .collect();
    rows
}

fn reference(rows: &[Row]) -> [(String, String); 2] {
    use std::fmt::Write;
    let mut rows = rows.to_vec();
    rows.sort_by_key(|r| (r[1], KINDS.iter().position(|k| *k == r[2]), r[0]));
    let open = rows.iter().filter(|r| r[7] == "not described yet").count();
    [false, true].map(|players| {
        let (file, mut text) = if players {
            (
                "settings-for-players",
                String::from(
                    "# Settings for players\n\nUse the settings menu where it has the option. The names below are for a launcher or `user.env`; \
                     leave the other switches at their defaults. Every switch is in the [switch reference](switches.md).\n",
                ),
            )
        } else {
            (
                "switches",
                format!(
                    "# Switch reference\n\nEvery `LARP_*` name the program reads: {} names, {open} not described yet. \
                     The default is the code's own, with nothing set; a description written before 21 Dec may still name the old one. \
                     Key: `Shader`, part of a translation's key; `Manifest`, part of the warm pipeline book's identity; `Runtime`, neither; \
                     `-`, read by tests alone. Control: the word the control port changes it by. \
                     See also [settings for players](settings-for-players.md) and [commands and launchers](environment-variables.md).\n",
                    rows.len()
                ),
            )
        };
        text.push_str("\n<!-- Generated from crates/larp-gpu/src/pipeline/manifest/switches.tsv by write_switch_reference. -->\n");
        let mut section = ("", "");
        for &[name, area, kind, default, values, port, key, description, result] in &rows {
            if players && kind != "Player setting" {
                continue;
            }
            if section != (area, kind) {
                if section.0 != area {
                    writeln!(text, "\n## {area}").unwrap();
                }
                if !players {
                    writeln!(text, "\n### {kind}").unwrap();
                }
                text.push_str(if players {
                    "\n| Name | Default | Values | What it changes |\n|---|---|---|---|\n"
                } else {
                    "\n| Name | Default | Values | Control | Key | What it does | Last result |\n|---|---|---|---|---|---|---|\n"
                });
                section = (area, kind);
            }
            if players {
                writeln!(text, "| `{name}` | {default} | {values} | {description} |").unwrap();
            } else {
                writeln!(text, "| `{name}` | {default} | {values} | {port} | {key} | {description} | {result} |").unwrap();
            }
        }
        (format!("docs/{file}.md"), text)
    })
}

#[test]
fn switch_registry_is_complete_and_the_reference_current() {
    let rows = registry();
    let mut found = BTreeSet::new();
    for dir in ["apps", "crates"] {
        sources(&root().join(dir), &mut found);
    }
    let listed: BTreeSet<String> = rows.iter().map(|r| r[0].to_owned()).collect();
    assert!(
        found == listed,
        "switches read with no registry entry {:?}; entries nothing reads {:?} (crates/larp-gpu/src/pipeline/manifest/switches.tsv)",
        found.difference(&listed).collect::<Vec<_>>(),
        listed.difference(&found).collect::<Vec<_>>()
    );
    for (path, text) in reference(&rows) {
        let actual = fs::read_to_string(root().join(&path)).unwrap_or_default();
        assert!(actual.replace("\r\n", "\n") == text, "{path} is stale: run write_switch_reference");
    }
}

/// Must fail: a name read with no entry, and an entry with a wrong key, are caught.
#[test]
fn the_registry_check_catches_a_missing_name_and_a_wrong_key() {
    let mut names = BTreeSet::new();
    scan(Path::new("x.rs"), "let a = std::env::var(\"LARP_NO_ENTRY_ANYWHERE\");", &mut names);
    scan(Path::new("x.rs"), "const DEFAULT_ENV: &[(&str, &str)] = &[\n    (\"LARP_STALE_READER\", \"1\"),\n];", &mut names);
    scan(Path::new("x.rs"), "pub const WORD_DEFAULTS: [(&str, &str); 1] =\n    [(\"LARP_STALE_READER\", \"1\")];", &mut names);
    assert!(!names.contains("LARP_STALE_READER"));
    let listed: BTreeSet<String> = registry().iter().map(|r| r[0].to_owned()).collect();
    assert!(names.difference(&listed).any(|n| n == "LARP_NO_ENTRY_ANYWHERE"));
    assert_eq!(key_of("LARP_MESH_LOOP"), "Shader");
    assert_eq!(key_of("LARP_LOG_ASYNC"), "Runtime");
    assert_ne!(key_of("LARP_MESH_LOOP"), "Manifest");
}

#[test]
#[ignore = "writes docs/switches.md and docs/settings-for-players.md from switches.tsv"]
fn write_switch_reference() {
    for (path, text) in reference(&registry()) {
        fs::write(root().join(path), text).unwrap();
    }
}
