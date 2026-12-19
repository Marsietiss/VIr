//! TRANSLATOR-2 (`LARP_CACHE_KEY_CODE`): the key by code holds everything a translation runs,
//! and moves with nothing else. Outside `src/`, as `tests/sources.rs` is.

use larp_shader::code_key::{code_digest, code_digest_of, code_text, key_only};

fn name_of(text: &str) -> &str {
    text.lines().next().unwrap_or("")
}

/// The sources as the digest takes them, with `edit` applied to the one whose first line
/// starts with `first`.
fn digest_with_edit(first: &str, edit: impl Fn(&str) -> String) -> [u8; 32] {
    let mut hit = 0;
    let texts: Vec<String> = larp_shader::sources()
        .iter()
        .map(|t| {
            if name_of(t).starts_with(first) {
                hit += 1;
                edit(t)
            } else {
                (*t).to_owned()
            }
        })
        .collect();
    assert_eq!(hit, 1, "one source starts with {first:?}");
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let switched: Vec<(&str, bool, &str)> = larp_shader::switched_sources().iter().map(|&(n, on, t)| (n, on(), t)).collect();
    code_digest_of(&refs, &switched)
}

const LOWER: &str = "//! IR to DXIL, one machine instruction at a time";
const EMIT: &str = "//! DXIL emission (decision 0003, step 3)";
const LIB: &str = "//! Xbox Series shaders to host shaders.";
const RULES: &str = "//! Rules for single programs, keyed by hash:";

#[test]
fn the_digest_moves_with_code_and_with_nothing_else() {
    let base = *code_digest();
    let same = |first: &str, edit: &dyn Fn(&str) -> String| digest_with_edit(first, edit) == base;
    assert!(same(LOWER, &|t| t.to_owned()));
    // The five steps of 12-13 that made every translation again for nothing: a test module
    // declared in `emit/mod.rs`, a test file listed in `lib.rs`; and a comment, a layout.
    assert!(same(EMIT, &|t| format!("{t}\n/// What it tests.\n#[cfg(all(test, windows))]\nmod planted_tests;\n")));
    assert!(same(LIB, &|t| t.replacen("include_str!(\"ir/tests.rs\"),", "include_str!(\"ir/tests.rs\"), include_str!(\"x.rs\"),", 1)));
    assert!(same(LOWER, &|t| t.replacen("//! ", "//! Planted. ", 1).replace('\n', "\r\n")));
    // A rule of one program: in that program's key (`emit::rules_for`), not in every one.
    assert!(same(RULES, &|t| format!("{t}\nconst PLANTED: u32 = 1;\n")));
    // Must fail: code of the translation, in the largest file, in the smallest and in a list.
    assert!(!same(LOWER, &|t| t.replacen("const MAX_KNOWN: usize = 4;", "const MAX_KNOWN: usize = 5;", 1)));
    assert!(!same(EMIT, &|t| format!("{t}\nfn planted() {{}}\n")));
    for text in larp_shader::sources().iter().filter(|t| !key_only(t)) {
        let first = name_of(text);
        assert!(!same(first, &|t| format!("{t}\nfn planted() {{}}\n")), "{first}: an edit of it kept the key");
    }
}

/// What `lib.rs` defines that a translation could read: every function and constant but the
/// key's own. `lib.rs` is not in the key by code, so no source in it may read them.
#[test]
fn no_translator_source_reads_what_lib_defines() {
    let lib = larp_shader::sources().iter().find(|t| name_of(t).starts_with(LIB)).expect("lib.rs");
    let text = code_text(lib);
    let words: Vec<&str> = text.split(' ').collect();
    let defined: Vec<&str> = words
        .windows(2)
        .filter(|w| matches!(w[0], "fn" | "const" | "static"))
        .map(|w| w[1])
        .collect();
    assert!(defined.contains(&"sources") && defined.contains(&"SWITCHES") && defined.contains(&"key_value"), "{defined:?}");
    let readers = |texts: &[&str]| -> Vec<String> {
        let mut out = Vec::new();
        for t in texts.iter().filter(|t| !key_only(t)) {
            let text = code_text(t);
            let words: Vec<&str> = text.split(' ').collect();
            for w in words.windows(4) {
                if w[0] == "crate" && w[1] == ":" && w[2] == ":" && defined.contains(&w[3]) {
                    out.push(format!("{}: crate::{}", name_of(t), w[3]));
                }
            }
        }
        out
    };
    let mut all = larp_shader::sources().to_vec();
    all.extend(larp_shader::scoped_sources());
    all.extend(larp_shader::switched_sources().iter().map(|s| s.2));
    assert_eq!(readers(&all), Vec::<String>::new());
    // Must fail: a source that does is named.
    all.push("//! Planted.\nfn f() { crate::switch_key_value(\"X\"); }\n");
    assert_eq!(readers(&all), vec!["//! Planted.: crate::switch_key_value".to_owned()]);
}

/// The lexer reads every source of the crate to its end (one it could not would be taken
/// whole, comments included: safe, and worth nothing), and what is left still has the code.
#[test]
fn every_source_is_read_by_tokens() {
    let mut all = larp_shader::sources().to_vec();
    all.extend(larp_shader::scoped_sources());
    all.extend(larp_shader::switched_sources().iter().map(|s| s.2));
    for t in all {
        let text = code_text(t);
        assert!(text.len() < t.len() && !text.contains("\n///"), "{}: taken whole", name_of(t));
        // (what may stay under `cfg(test)`: a field, an argument, a call: kept, for safety)
        for kind in ["mod", "fn", "use", "static", "thread_local", "impl", "if", "let"] {
            assert!(!text.contains(&format!("cfg ( test ) ] {kind} ")), "{}: a test-only `{kind}` stays in the key", name_of(t));
        }
    }
}

/// What the rest of the translator reads of `emit/by_hash.rs`. The file's code is only in the
/// keys of the programs `by_hash::named` finds an answer for, so every way to an answer must be
/// one that function asks (or one that answers no program by itself: a hash, a type, what is
/// entered for the program being made).
#[test]
fn every_way_into_the_rules_by_hash_is_known_to_the_key() {
    const KNOWN: &[&str] = &[
        // asked by `named`
        "replace_code", "rules", "rule", "lowering", "idle_lds_reads", "stripped_gone", "own", "own_flags",
        // what was entered for the program being made, from the answers above
        "enter", "current", "enter_hash", "current_hash", "enter_lowering", "current_lowering",
        // no answer about a program, or the key itself
        "hash", "rules_for", "best_keyed", "native_ir_keyed", "glass_history", "glass_rays", "glass_rays_refused", "reflection_program", "reflection_quality", "reflection_quality_refused", "code_key",
        // LARP_REFLECTION_QUALITY: the part is in `Lowering` (keyed by `lowering`); a refusal only sets the log's bit
        "Reflections", "refuse_reflections", "without_reflections",
        // a unit's mark that it ran (tests read it; it answers nothing)
        "unit_ran",
        // types, and flags `own` takes
        "Rule", "Rules", "Lowering", "Unread", "Feed", "BUDGET", "LIVERY", "JOINS", "LICM_PRESSURE", "DOM_PRESSURE",
    ];
    let unknown = |texts: &[&str]| -> Vec<String> {
        let mut out = Vec::new();
        for t in texts.iter().filter(|t| !name_of(t).starts_with(RULES)) {
            let text = code_text(t);
            let words: Vec<&str> = text.split(' ').collect();
            for (i, w) in words.windows(4).enumerate() {
                if w[0] != "by_hash" || w[1] != ":" || w[2] != ":" {
                    continue;
                }
                // (`by_hash::x`, or `by_hash::{x, y}`)
                let names: Vec<&str> = if w[3] == "{" {
                    words[i + 4..].iter().copied().take_while(|w| *w != "}").filter(|w| *w != ",").collect()
                } else {
                    vec![w[3]]
                };
                out.extend(names.into_iter().filter(|n| !KNOWN.contains(n)).map(|n| format!("{}: by_hash::{n}", name_of(t))));
            }
        }
        out
    };
    let mut all = larp_shader::sources().to_vec();
    all.extend(larp_shader::scoped_sources());
    all.extend(larp_shader::switched_sources().iter().map(|s| s.2));
    assert!(all.iter().any(|t| code_text(t).contains("by_hash : : current_lowering")), "the scan sees a use");
    assert_eq!(unknown(&all), Vec::<String>::new());
    // Must fail: a source that reads a table itself, alone or in a list.
    all.push("//! Planted.\nuse super::by_hash::{rule, WHOLE};\nfn f() { by_hash::TABLE.len(); }\n");
    assert_eq!(unknown(&all), vec!["//! Planted.: by_hash::WHOLE".to_owned(), "//! Planted.: by_hash::TABLE".to_owned()]);
}
