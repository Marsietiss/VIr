//! `larp_shader::sources` (part of what identifies the translator, and so
//! of every kept translation's key) holds every source of the crate but the
//! data entries of the rules by hash and the files only tests compile, each
//! exactly once.
//!
//! Here, not in `src/`: `lib.rs` is among the sources, and a test added to
//! it would change the key of every kept translation.

use std::path::{Path, PathBuf};

/// What a file of data entries begins with (`emit/by_hash/`, and
/// `emit/sites/table.rs`): each program's key takes its own entries, not
/// the translator's.
const DATA_ENTRIES: &str = "// The entries of ";

/// Whether `name` (relative to `src`, `/`-separated) is a module its parent
/// declares only for tests: `#[cfg(test)]` on the line before `mod <stem>;`.
/// Such a file is never compiled into the translator, so editing it must not
/// change every kept translation's key. Nothing else is exempt: a file the
/// translator compiles, `#[cfg(test)]` blocks inside it included, stays listed.
fn test_only(src: &Path, name: &str) -> bool {
    let path = Path::new(name);
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { return false };
    let dir = path.parent().unwrap_or(Path::new(""));
    // The parent module: `dir/mod.rs`, or `dir.rs` beside the folder, or
    // `lib.rs` for a file at the top.
    let parents = if dir.as_os_str().is_empty() {
        vec![src.join("lib.rs")]
    } else {
        vec![src.join(dir).join("mod.rs"), src.join(dir.with_extension("rs"))]
    };
    // `#[cfg(test)]` or (LARP-CACHE-KEY-2) `#[cfg(all(test, ...))]` on the line before.
    let decl = format!("mod {stem};");
    parents.iter().filter_map(|p| std::fs::read_to_string(p).ok()).any(|t| {
        let lines: Vec<&str> = t.lines().map(str::trim).collect();
        lines.windows(2).any(|w| {
            w[1] == decl && (w[0] == "#[cfg(test)]" || (w[0].starts_with("#[cfg(all(test,") && w[0].ends_with(")]")))
        })
    })
}

/// LARP-CACHE-KEY-2: the files of `src` the translator compiles (not data entries, not a
/// scoped subsystem, not an auxiliary file) whose text is not in `core`: each one a
/// translator file left out of the key. The completeness test wants none; the must-fail
/// test leaves one out and wants it named.
fn left_out_of(src: &Path, core: &[&str]) -> Vec<String> {
    let mut files = Vec::new();
    rust_files(src, &mut files);
    files.sort();
    let mut out = Vec::new();
    for path in &files {
        let text = std::fs::read_to_string(path).unwrap();
        let name = path.strip_prefix(src).unwrap().to_string_lossy().replace('\\', "/");
        if text.starts_with(DATA_ENTRIES) || SCOPED.contains(&name.as_str()) || AUX.contains(&name.as_str()) || SWITCHED.contains(&name.as_str()) || SELF_KEYED.contains(&name.as_str()) || OBSERVERS.contains(&name.as_str()) {
            continue;
        }
        if !core.iter().any(|s| *s == text) {
            out.push(name);
        }
    }
    out
}

/// LARP-CACHE-KEY-2: the files of `core` that only tests compile (named): a test edit in
/// one of them would change every kept translation's key.
fn test_only_in(src: &Path, core: &[&str]) -> Vec<String> {
    let mut files = Vec::new();
    rust_files(src, &mut files);
    files.sort();
    let mut out = Vec::new();
    for path in &files {
        let text = std::fs::read_to_string(path).unwrap();
        let name = path.strip_prefix(src).unwrap().to_string_lossy().replace('\\', "/");
        if test_only(src, &name) && core.iter().any(|s| *s == text) {
            out.push(name);
        }
    }
    out
}

/// (d) Completeness: every file the translator compiles is in `sources()`, and no file
/// only tests compile is. Must fail: the same check with `emit/lower.rs` left out of the
/// list names it, and with a test module put in names that.
#[test]
fn key_sources_are_complete_and_a_file_left_out_is_named() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let core = larp_shader::sources();
    assert_eq!(left_out_of(&src, core), Vec::<String>::new(), "translator files left out of the key");
    assert_eq!(test_only_in(&src, core), Vec::<String>::new(), "test-only files in the key");
    // Must fail: a translator file left out is named.
    let lower = std::fs::read_to_string(src.join("emit/lower.rs")).unwrap();
    let short: Vec<&str> = core.iter().copied().filter(|s| *s != lower).collect();
    assert_eq!(short.len() + 1, core.len(), "emit/lower.rs is in sources() once");
    assert_eq!(left_out_of(&src, &short), vec!["emit/lower.rs".to_owned()]);
    // Must fail: a test-only module put in the key is named.
    let tests = std::fs::read_to_string(src.join("emit/xcost_tests.rs")).unwrap();
    let mut long: Vec<&str> = core.to_vec();
    long.push(&tests);
    assert_eq!(test_only_in(&src, &long), vec!["emit/xcost_tests.rs".to_owned()]);
    // The `#[cfg(all(test, windows))]` modules are seen as test-only.
    assert!(test_only(&src, "emit/equiv_tests.rs") && test_only(&src, "emit/occ_tests.rs"));
}

/// (a) and (c) on the digest itself: a planted edit of translator code changes it; an edit
/// of an auxiliary file, of a module only tests compile written inline, or the checkout's
/// line endings do not.
#[test]
fn translator_digest_follows_translator_code_only() {
    let core = larp_shader::sources();
    let base = larp_shader::digest_of(core);
    assert_eq!(&base, larp_shader::translator_digest(), "the run's digest is the digest of sources()");
    // (a) must fail: one character of translator code changed.
    let at = core.iter().position(|s| s.contains("fn ")).unwrap();
    let mut planted: Vec<String> = core.iter().map(|s| s.to_string()).collect();
    planted[at] = planted[at].replacen("fn ", "fn  ", 1);
    let planted_refs: Vec<&str> = planted.iter().map(String::as_str).collect();
    assert_ne!(larp_shader::digest_of(&planted_refs), base, "a translator edit must change the key");
    // (c) line endings: the same sources with LF only, and with CRLF everywhere.
    let lf: Vec<String> = core.iter().map(|s| s.replace('\r', "")).collect();
    let crlf: Vec<String> = lf.iter().map(|s| s.replace('\n', "\r\n")).collect();
    let lf_refs: Vec<&str> = lf.iter().map(String::as_str).collect();
    let crlf_refs: Vec<&str> = crlf.iter().map(String::as_str).collect();
    assert_eq!(larp_shader::digest_of(&lf_refs), base);
    assert_eq!(larp_shader::digest_of(&crlf_refs), base);
    // (c) an inline test module edited.
    let text = "fn real() -> u32 {\n    1\n}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() {\n        assert_eq!(super::real(), 1);\n    }\n}\n";
    let edited = text.replace("assert_eq!(super::real(), 1);", "assert!(super::real() > 0);");
    assert_eq!(larp_shader::key_text(text), larp_shader::key_text(&edited));
    assert_eq!(larp_shader::key_text(text), "fn real() -> u32 {\n    1\n}\n\n");
    // Must fail: code outside the module changed, a module with another attribute between
    // the two lines edited, and a module of another cfg, all stay in the key.
    let outside = text.replace("    1\n", "    2\n");
    assert_ne!(larp_shader::key_text(text), larp_shader::key_text(&outside));
    let attr = text.replace("#[cfg(test)]\nmod tests {", "#[cfg(test)]\n#[allow(dead_code)]\nmod tests {");
    let attr_edited = attr.replace("assert_eq!(super::real(), 1);", "assert_eq!(super::real(), 2);");
    assert_ne!(larp_shader::key_text(&attr), larp_shader::key_text(&attr_edited));
    let not_test = text.replace("#[cfg(test)]", "#[cfg(windows)]");
    assert!(larp_shader::key_text(&not_test).contains("mod tests"), "only test modules leave the key");
    // (c) no auxiliary file is in the digest's input.
    for aux in larp_shader::aux_sources() {
        assert!(!core.contains(aux));
    }
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

const SCOPED: &[&str] = &[
    "emit/alike.rs",
    "emit/bitcode/pairs.rs",
    "emit/counted.rs",
    "emit/intersect.rs",
    "emit/lower/interp.rs",
    "emit/lower/lds.rs",
    "emit/lower/mesh.rs",
    "emit/lower/perm.rs",
    "emit/own_bits.rs",
    "emit/rayquery.rs",
    "emit/sites/plan.rs",
];
/// LARP-CACHE-KEY-2: translator files only a switch reaches (`larp_shader::switched_sources`).
const SWITCHED: &[&str] = &["emit/bitcode/legacy.rs", "emit/mesh_bounds.rs", "emit/mesh_split.rs", "emit/mesh_repack.rs", "emit/bitcode/spec.rs", "emit/bitcode/uniform.rs", "emit/bitcode/remat.rs", "emit/bitcode/latency.rs", "emit/bitcode/sink.rs", "emit/bitcode/group.rs", "emit/bitcode/bases.rs", "emit/bitcode/rows.rs", "emit/bitcode/opt/vodka.rs", "emit/bitcode/fastfp.rs", "emit/bitcode/proven.rs", "emit/bitcode/waterfall.rs", "emit/static_views.rs"];
/// Files in the own key of the programs they change (`keyed` in each, called by
/// `emit::by_hash::rules_for`), not in the translator's digest: an edit makes those programs
/// again and no other ([`self_keyed_files_key_themselves`]).
const SELF_KEYED: &[&str] = &[
    "emit/bitcode/cut2_0144.rs",
    "emit/bitcode/cut2_3b8e.rs",
    "emit/bitcode/cut2_d4f7.rs",
    "emit/bitcode/cut2_d4fx.rs",
    "emit/bitcode/cut2_de41.rs",
    "emit/bitcode/few_inputs.rs",
    "emit/bitcode/loop_ver.rs",
    "emit/bitcode/mesh_once.rs",
    "emit/bitcode/pick_store.rs",
    "emit/bitcode/reg_budget.rs",
    "emit/mesh_fp16.rs",
];
/// Of them, those `rules_for` reaches through another of them (so that `by_hash.rs`, whose text is
/// in the keys of the programs it names, stays as it is).
const KEYED_THROUGH: &[(&str, &str)] = &[("emit/bitcode/pick_store.rs", "emit/bitcode/cut2_d4fx.rs")];
/// Counts registers of a finished module by shared reference and changes nothing.
const OBSERVERS: &[&str] = &["emit/bitcode/sgpr_census.rs"];
const AUX: &[&str] = &[
    "emit/buffer_tests.rs",
    "emit/buffer_tests/gpu/glass_history.rs",
    "emit/cache_key_tests.rs",
    "emit/ports_tests.rs",
    "emit/proven_tests.rs",
    "emit/exact_tests.rs",
    "emit/first_lane_tests.rs",
    "emit/target_rounding_tests.rs",
    "emit/bitcode/census.rs",
    "emit/rv_key_tests.rs",
    "emit/equiv_tests.rs",
    "emit/equiv_tests/against_reference.rs",
    "emit/equiv_tests/screen.rs",
    "emit/occ_tests.rs",
    "emit/native_f8425d3c_tests.rs",
    "emit/native_dc2_tests.rs",
    "emit/native_vodka_tests.rs",
    "emit/xcost_tests.rs",
    "emit/host.rs",
    "emit/rect.rs",
    "emit/validator.rs",
    "ir/tests.rs",
    "emit/card_probe_tests.rs",
    "emit/exact_native_tests.rs",
    "emit/shadow_history_tests.rs",
    "emit/water_tiles_tests.rs",
    "emit/glass_cull_tests.rs",
    "code_key.rs",
    "emit/xlate_cpu_tests.rs",
    "reference/mod.rs",
    "reference/formats.rs",
    "reference/num.rs",
    "reference/run.rs",
    "reference/image.rs",
    "reference/bvh.rs",
    "reference/image_tests.rs",
    "reference/scalar.rs",
    "reference/share.rs",
    "reference/stage.rs",
    "reference/vector.rs",
    "reference/tests.rs",
    "profile.rs",
    "pick_seen.rs",
    "reference/profile_tests.rs",
    "emit/buffer_tests/gpu/against.rs",
    "emit/buffer_tests/gpu/against_waves.rs",
    "emit/buffer_tests/gpu/title_programs.rs",
    "emit/buffer_tests/gpu/lift.rs",
];

#[test]
fn sources_holds_every_source_but_the_data_entries_once() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    files.sort();
    let core = larp_shader::sources();
    let scoped = larp_shader::scoped_sources();
    let aux = larp_shader::aux_sources();
    let switched: Vec<&str> = larp_shader::switched_sources().iter().map(|s| s.2).collect();
    let mut code = 0;
    let mut missing = Vec::new();
    for path in &files {
        let text = std::fs::read_to_string(path).unwrap();
        let name = path
            .strip_prefix(&src)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let in_core = core.iter().any(|s| *s == text);
        let in_scoped = scoped.iter().any(|s| *s == text);
        let in_aux = aux.iter().any(|s| *s == text);
        let in_switched = switched.iter().any(|s| *s == text);
        if text.starts_with(DATA_ENTRIES) {
            assert!(
                name.starts_with("emit/by_hash/") || name == "emit/sites/table.rs",
                "{name}: data entries outside `emit/by_hash/` and `emit/sites/table.rs`"
            );
            assert!(
                !in_core && !in_scoped && !in_aux,
                "{name}: data entries are not the translator's sources"
            );
        } else {
            // A module only tests compile (`#[cfg(test)] mod x;`) is never in
            // the key, but it is still listed explicitly in `aux_sources` (the
            // `AUX` allowlist below): a heuristic exemption could hide a file
            // the translator compiles too (#3099 review).
            if test_only(&src, &name) {
                assert!(
                    !in_core && !in_scoped,
                    "{name}: only tests compile it; it is not the translator's source"
                );
            }
            if SELF_KEYED.contains(&name.as_str()) || OBSERVERS.contains(&name.as_str()) {
                assert!(!in_core && !in_scoped && !in_aux && !in_switched, "{name}: keyed by itself and listed too");
                continue;
            }
            code += 1;
            let count = usize::from(in_core) + usize::from(in_scoped) + usize::from(in_aux) + usize::from(in_switched);
            assert!(
                count <= 1,
                "{name}: listed across multiple source buckets ({in_core}/{in_scoped}/{in_aux})"
            );
            if count == 0 {
                missing.push(name.clone());
            }
            if SCOPED.contains(&name.as_str()) {
                assert!(in_scoped, "{name}: expected in `scoped_sources`");
            } else if AUX.contains(&name.as_str()) {
                assert!(in_aux, "{name}: expected in `aux_sources`");
            } else if SWITCHED.contains(&name.as_str()) {
                assert!(in_switched, "{name}: expected in `switched_sources`");
            } else {
                assert!(in_core, "{name}: expected in core `sources`");
            }
        }
    }
    assert!(
        missing.is_empty(),
        "sources not in `larp_shader::{{sources,scoped_sources,aux_sources}}`: {missing:?}"
    );
    assert_eq!(
        code,
        core.len() + scoped.len() + aux.len() + switched.len(),
        "`larp_shader` source lists hold an entry twice"
    );
}

/// Each of [`SELF_KEYED`] takes its own text in the key it makes and `rules_for` calls it; an
/// observer is only handed a shared reference.
#[test]
fn self_keyed_files_key_themselves() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let by_hash = std::fs::read_to_string(src.join("emit/by_hash.rs")).unwrap();
    let keys_itself = |name: &str, text: &str| {
        let stem = Path::new(name).file_stem().unwrap().to_str().unwrap();
        let caller = match KEYED_THROUGH.iter().find(|k| k.0 == name) {
            Some((_, through)) => {
                assert!(SELF_KEYED.contains(through) && KEYED_THROUGH.iter().all(|k| k.0 != *through), "{through}: not called by `rules_for` itself");
                std::fs::read_to_string(src.join(through)).unwrap()
            }
            None => by_hash.clone(),
        };
        (text.contains(&format!("include_str!(\"{stem}.rs\")")) || text.contains(&format!("include_bytes!(\"{stem}.rs\")")))
            && caller.contains(&format!("{stem}::keyed("))
    };
    for name in SELF_KEYED {
        assert!(keys_itself(name, &std::fs::read_to_string(src.join(name)).unwrap()), "{name}: not in the key of what it changes");
    }
    assert!(!keys_itself("emit/lower.rs", &std::fs::read_to_string(src.join("emit/lower.rs")).unwrap()), "must fail for a file that has no key of its own");
    for name in OBSERVERS {
        let text = std::fs::read_to_string(src.join(name)).unwrap();
        assert!(text.contains("pub(crate) fn observe(m: &"), "{name}: an observer takes the module by shared reference");
        assert!(!text.contains("&mut Module") && !text.contains("&mut super::Module"), "{name}: an observer changes no module");
    }
}

#[test]
fn core_reaches_scoped_only_at_known_sites() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    files.sort();

    let mut actual_refs: Vec<(String, String)> = Vec::new();
    for path in &files {
        let name = path
            .strip_prefix(&src)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if SCOPED.contains(&name.as_str())
            || AUX.contains(&name.as_str())
            || name.starts_with("emit/by_hash/")
            || name == "emit/sites/table.rs"
        {
            continue;
        }
        let text = std::fs::read_to_string(path).unwrap();
        for raw_line in text.lines() {
            let trimmed = raw_line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            if trimmed.contains("own_bits::")
                || trimmed.contains("alike::")
                || trimmed.contains("rayquery::")
                || trimmed.contains("self.synthetic(")
                || trimmed.contains("counted::")
                || trimmed.contains(".bvh(")
                || trimmed.contains("self.indexed_read(")
                || trimmed.contains(".ds(")
                || trimmed.contains(".interp(")
                || trimmed.contains(".mesh_prologue(")
                || trimmed.contains(".asked_here(")
                || trimmed.contains(".mesh_passes(")
                || trimmed.contains(".emit_indices(")
                || trimmed.contains("self.perm_constant(")
                || trimmed.contains("self.perm_dynamic(")
                || trimmed.contains(".pair_lanes(")
                || trimmed.contains("dx_code(")
                || trimmed.contains("mod plan;")
                || trimmed.contains("plan::")
            {
                actual_refs.push((name.clone(), trimmed.to_owned()));
            }
        }
    }

    let expected_refs: Vec<(String, String)> = vec![
        // (both off by default and keyed by themselves; `loop_ver` reads an opcode with `pairs.rs`'s
        // helper: a change of what that returns needs a new tag in its key)
        ("emit/bitcode/cut2_d4fx.rs", "fn loopv_dx_code(&self, f: u32, args: &[V], name: &str) -> Option<u64> {"),
        ("emit/bitcode/cut2_d4fx.rs", "if self.loopv_dx_code(*f, args, \"dx.op.binary.i32\") != Some(UMIN) || args.len() != 3 {"),
        ("emit/bitcode/cut2_d4fx.rs", "if self.loopv_dx_code(*g, margs, \"dx.op.binary.i32\") != Some(UMAX) || margs.len() != 3 {"),
        ("emit/bitcode/loop_ver.rs", "if self.dx_code(x) != Some(UMIN) {"),
        ("emit/bitcode/loop_ver.rs", "if self.dx_code(y) != Some(UMAX) {"),
        ("emit/bitcode/loop_ver.rs", "if self.dx_code(i) != Some(139) {"),
        ("emit/bitcode/loop_ver.rs", "if self.dx_code(i).is_some_and(|c| LANE_CODES.contains(&c)) {"),
        ("emit/bitcode/loop_ver.rs", "if self.dx_code(x) != Some(UMIN) {"),
        ("emit/bitcode/loop_ver.rs", "if self.dx_code(y) != Some(UMAX) {"),
        ("emit/bitcode/loop_ver.rs", ".filter(|&&i| m.dx_code(i) == Some(139))"),
        // (upstream #550: the tests of `proven.rs`, a file keyed under `LARP_PROVEN_READS`, look at a paired wave)
        ("emit/bitcode/proven.rs", "s.m.pair_lanes(Some((lds, 0, BOTH))).expect(\"paired\");"),
        ("emit/bitcode/proven.rs", "all().filter(|&&i| m.dx_code(i) == Some(BARRIER)).count(),"),
        ("emit/bitcode/proven.rs", "assert_eq!(m.dx_code(thread), Some(FLAT_THREAD_ID));"),
        ("emit/bitcode/proven.rs", "assert!(m.blocks[meet].body.iter().any(|&i| m.dx_code(i) == Some(BARRIER)));"),
        ("emit/bitcode/proven.rs", "assert_eq!(m.dx_code(first), Some(WAVE_LANE_INDEX));"),
        ("emit/bitcode/proven.rs", "assert!(m.blocks[join].body.iter().any(|&i| m.dx_code(i) == Some(WAVE_READ_FIRST)));"),
        ("emit/lower.rs", "alike: Option<super::alike::Alike>,"),
        ("emit/lower.rs", "own_bits: super::own_bits::OwnBits,"),
        // (asked only with `LARP_WAVE_WHOLE` on: `by_hash::wave_key` holds the text of `alike`)
        ("emit/lower.rs", "first_proof: Option<Option<super::alike::Alike>>,"),
        ("emit/lower.rs", "ray_queries: HashMap<u32, rayquery::OpenQuery>,"),
        ("emit/lower.rs", "return super::alike::find(p, st, &res.waterfall.reads)?.branches_around(p, st, needs);"),
        ("emit/lower.rs", "let mut alike: Option<super::alike::Alike> = None;"),
        ("emit/lower.rs", "alike = super::alike::find(p, x.st, &x.res.waterfall.reads);"),
        ("emit/lower.rs", "let own_bits: super::own_bits::OwnBits = match &exchange {"),
        ("emit/lower.rs", "super::own_bits::find(p, x.st)"),
        // (with `LARP_WAVE_WHOLE` on alone)
        ("emit/lower.rs", "let proof = super::alike::find(p, x.st, &x.res.waterfall.reads);"),
        ("emit/lower.rs", "&& counted.get_or_insert_with(|| super::counted::Counted::new(p)).passes(b, back).is_none();"),
        ("emit/lower.rs", "self.mesh_prologue(mesh);"),
        ("emit/lower.rs", "self.s.pair_lanes(MEETING_MODE).map_err(|w| unsupported(0, w))?;"),
        ("emit/lower.rs", "let end = self.mesh_passes(made, threads);"),
        ("emit/lower.rs", "let proof = self.first_proof.get_or_insert_with(|| super::alike::find(x.p, x.st, &x.res.waterfall.reads));"),
        ("emit/lower.rs", "self.spanned(inst, live, |l| l.bvh(inst, b, i)).map_err(|why| unsupported(offset, why))?;"),
        ("emit/lower.rs", "Fields::Ds { .. } => self.spanned(inst, live, |l| l.ds(inst, b, i)),"),
        ("emit/lower.rs", "return self.synthetic(inst, b, i, s).map_err(|why| unsupported(offset, why));"),
        ("emit/lower.rs", "self.asked_here(inst);"),
        ("emit/lower.rs", "Fields::Valu(_) if name.starts_with(\"v_interp_\") => self.interp(inst, (b, i)),"),
        ("emit/lower.rs", "Fields::Vintrp { .. } => self.interp(inst, (b, i)),"),
        ("emit/lower.rs", ".bvh(inst, b, i)"),
        ("emit/lower.rs", "Fields::Ds { .. } => self.ds(inst, b, i),"),
        ("emit/lower.rs", "self.indexed_read(c, m0, regs)"),
        ("emit/lower.rs", "Ok(x) => self.perm_constant(a, b, x),"),
        ("emit/lower.rs", "Err(sv) => self.perm_dynamic(a, b, sv),"),
        ("emit/lower.rs", "return self.emit_indices(e, guard);"),
        // (asked only with `LARP_WAVE_WHOLE=1`: in the same key as `first_proof`)
        ("emit/mod.rs", "&& alike::find(p, st, &res.waterfall.reads).is_some_and(|alike| !alike.stale(p, st).is_empty())"),
        ("emit/mod.rs", "let Some(alike) = alike::find(p, st, &res.waterfall.reads) else { return Err(STALE) };"),
        ("emit/shader.rs", "self.m.pair_lanes(counter)?;"),
        ("emit/sites.rs", "mod plan;"),
        ("emit/sites.rs", "pub(crate) use plan::note;"),
        ("emit/sites.rs", "plan::substituted(c, native, p)"),
    ]
    .into_iter()
    .map(|(f, s)| (f.to_owned(), s.to_owned()))
    .collect();
    assert_eq!(
        actual_refs, expected_refs,
        "core references to scoped subsystems changed; audit cache keys!"
    );

    let extract_exports = |rel: &str| -> Vec<String> {
        let text = std::fs::read_to_string(src.join(rel)).unwrap();
        let mut items = Vec::new();
        let mut prev_cfg_test = false;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed == "#[cfg(test)]" {
                prev_cfg_test = true;
                continue;
            }
            if trimmed.starts_with("mod tests") {
                break;
            }
            let exported = trimmed
                .strip_prefix("pub(super) ")
                .or_else(|| trimmed.strip_prefix("pub(crate) "))
                .or_else(|| trimmed.strip_prefix("pub "));
            if let Some(rest) = exported {
                let is_item = rest.starts_with("fn ")
                    || rest.starts_with("struct ")
                    || rest.starts_with("enum ")
                    || rest.starts_with("static ")
                    || rest.starts_with("const ")
                    || rest.starts_with("type ");
                if is_item {
                    if prev_cfg_test {
                        prev_cfg_test = false;
                        continue;
                    }
                    let sig = rest
                        .split(['{', '('])
                        .next()
                        .unwrap()
                        .trim()
                        .to_owned();
                    items.push(sig);
                } else {
                    prev_cfg_test = false;
                }
            } else if !trimmed.starts_with("//") && !trimmed.is_empty() {
                prev_cfg_test = false;
            }
        }
        items
    };

    assert_eq!(
        extract_exports("emit/alike.rs"),
        vec!["struct Stale", "struct Alike", "fn holds", "fn stale", "fn branches_around", "fn find"]
    );
    assert_eq!(
        extract_exports("emit/own_bits.rs"),
        vec!["struct OwnBits", "fn find"]
    );
    assert_eq!(
        extract_exports("emit/rayquery.rs"),
        vec!["struct OpenQuery", "fn synthetic"]
    );
    assert_eq!(
        extract_exports("emit/sites/plan.rs"),
        vec!["fn substituted", "fn note"]
    );
    assert_eq!(
        extract_exports("emit/bitcode/pairs.rs"),
        vec!["fn dx_code", "fn pair_lanes"]
    );
    assert_eq!(
        extract_exports("emit/intersect.rs"),
        vec!["fn bvh"]
    );
    assert_eq!(
        extract_exports("emit/lower/perm.rs"),
        vec!["fn perm_constant", "fn perm_dynamic", "fn indexed_read"]
    );
    assert_eq!(
        extract_exports("emit/lower/lds.rs"),
        vec!["fn ds"]
    );
    assert_eq!(extract_exports("emit/lower/interp.rs"), vec!["fn interp"]);
    assert_eq!(
        extract_exports("emit/lower/mesh.rs"),
        vec!["fn mesh_validate_and_clamp", "fn mesh_prologue", "fn asked_here", "fn mesh_passes", "fn emit_indices"]
    );
    assert_eq!(
        extract_exports("emit/counted.rs"),
        vec!["struct Counted<'a>", "fn new", "fn passes"]
    );
}

/// Only a module its parent declares with `#[cfg(test)]` is exempt: the
/// buffer tests are; a module the translator compiles is not, even one that
/// holds `#[cfg(test)]` blocks of its own (`emit/lower.rs`).
#[test]
fn only_modules_declared_for_tests_are_left_out() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    assert!(test_only(&src, "emit/buffer_tests.rs"));
    for name in ["emit/lower.rs", "emit/mod.rs", "lib.rs", "emit/bitcode/opt.rs"] {
        assert!(!test_only(&src, name), "{name}");
    }
    let sources = larp_shader::sources();
    let tests = std::fs::read_to_string(src.join("emit/buffer_tests.rs")).unwrap();
    assert!(!sources.iter().any(|s| *s == tests), "buffer tests in the translator's key");
}

/// LARP-CACHE-KEY-2: the lines of the files other than `emit/bitcode/legacy.rs` (and the
/// modules only tests compile) that reach into it, from `texts` (name, text).
fn legacy_reaches(texts: &[(String, String)]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (name, text) in texts {
        if SWITCHED.contains(&name.as_str()) || AUX.contains(&name.as_str()) {
            continue;
        }
        for line in larp_shader::key_text(text).lines() {
            let l = line.trim();
            if l.starts_with("//") {
                continue;
            }
            if l.contains("legacy::") || l.contains("mod legacy") || l.contains("prove_legacy_muls") || l.contains("exact_when_zero") || l.contains("Fact::") {
                out.push((name.clone(), l.to_owned()));
            }
        }
    }
    out
}

/// LARP-CACHE-KEY-2: `emit/bitcode/legacy.rs` is reached only at its known sites: its
/// module line, the pass under `legacy_mul_prove()` (the line before the call is the
/// gate), and the report's counts; so its code runs only with `LARP_LEGACY_MUL_PROVE` on
/// and stays out of the key off. Must fail: a planted call from the lowering is named.
#[test]
fn switched_code_is_reached_only_under_its_switch() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    files.sort();
    let mut texts: Vec<(String, String)> = files
        .iter()
        .map(|p| (p.strip_prefix(&src).unwrap().to_string_lossy().replace('\\', "/"), std::fs::read_to_string(p).unwrap()))
        .collect();
    let mut expected: Vec<(String, String)> = [
        ("emit/bitcode.rs", "pub mod legacy;"),
        ("emit/bitcode/opt.rs", "if crate::emit::xcost::legacy_mul_prove() && self.prove_legacy_muls().proven > 0 {"),
        ("emit/xcost.rs", "let (seen, proven) = super::bitcode::legacy::counts();"),
    ]
    .iter()
    .map(|(a, b)| (a.to_string(), b.to_string()))
    .collect();
    expected.sort();
    let mut found = legacy_reaches(&texts);
    found.sort();
    assert_eq!(found, expected, "a new reach into a switched file: audit the key");
    let opt = &texts.iter().find(|(n, _)| n == "emit/bitcode/opt.rs").unwrap().1;
    let lines: Vec<&str> = opt.lines().map(str::trim).collect();
    // LARP-UPDATE-1 joined the switch and the call into one condition (the dead pass reruns
    // when a guard is left out); the call still runs only under the switch, first in the `&&`.
    let at = lines.iter().position(|l| l.contains("self.prove_legacy_muls()")).unwrap();
    assert!(lines[at].starts_with("if crate::emit::xcost::legacy_mul_prove() && self.prove_legacy_muls()"), "the pass is not under its switch");
    // The switched list is these files, with their switch.
    let switched = larp_shader::switched_sources();
    assert_eq!(switched.len(), SWITCHED.len());
    assert_eq!(switched[0].0, "LARP_LEGACY_MUL_PROVE");
    assert_eq!(switched[0].2, std::fs::read_to_string(src.join("emit/bitcode/legacy.rs")).unwrap());
    // Must fail: a planted reach from the lowering is named.
    let lower = texts.iter_mut().find(|(n, _)| n == "emit/lower.rs").unwrap();
    lower.1.push_str("\nfn planted() { let _ = super::bitcode::legacy::counts(); }\n");
    let found = legacy_reaches(&texts);
    assert!(found.iter().any(|(n, l)| n == "emit/lower.rs" && l.contains("legacy::counts")), "the planted reach was not seen");
}

/// GPU-RECOMPILE-1: the lines outside the switched files (and the modules only tests
/// compile) that reach into `emit/bitcode/spec.rs`.
fn spec_reaches(texts: &[(String, String)]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (name, text) in texts {
        if SWITCHED.contains(&name.as_str()) || AUX.contains(&name.as_str()) {
            continue;
        }
        for line in larp_shader::key_text(text).lines() {
            let l = line.trim();
            if l.starts_with("//") {
                continue;
            }
            if l.contains("spec::") || l.contains("mod spec") || l.contains("prove_maxmin_fixes") || l.contains("prove_clamps") || l.contains("fix_is_identity") || l.contains("umax(") || l.contains("prove_masks(") {
                out.push((name.clone(), l.to_owned()));
            }
        }
    }
    out
}

/// GPU-RECOMPILE-1: `emit/bitcode/spec.rs` is reached only at its known sites: its module
/// line, its two passes each under its switch, and the report's counts; so it is in the
/// key exactly when `LARP_MAXMIN_PROVE` or `LARP_CLAMP_PROVE` runs it, and `legacy.rs`
/// (whose facts the max/min pass reads) is in the key when either of its two users runs.
/// Must fail: a planted reach from the lowering is named.
#[test]
fn spec_code_is_reached_only_under_its_switches() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    files.sort();
    let mut texts: Vec<(String, String)> = files
        .iter()
        .map(|p| (p.strip_prefix(&src).unwrap().to_string_lossy().replace('\\', "/"), std::fs::read_to_string(p).unwrap()))
        .collect();
    let mut expected: Vec<(String, String)> = [
        ("emit/bitcode.rs", "pub mod spec;"),
        ("emit/bitcode/opt.rs", "if crate::emit::xcost::maxmin_prove() && self.prove_maxmin_fixes().proven > 0 {"),
        ("emit/bitcode/opt.rs", "if crate::emit::xcost::clamp_prove() && self.prove_clamps().proven > 0 {"),
        ("emit/bitcode/opt.rs", "if crate::emit::xcost::cut(crate::emit::xcost::CUT_MASK) && self.prove_masks() {"),
        // (`LARP_CUT_UBFE`'s site, and its tap, which only tests compile)
        ("emit/lower.rs", "&& self.s.m.umax(width, &mut HashMap::new(), 0) <= 31"),
        ("emit/lower.rs", "let r = if super::xcost::site_tapped(super::xcost::CUT_UBFE) && self.s.m.umax(width, &mut HashMap::new(), 0) <= 31 {"),
        ("emit/xcost.rs", "super::bitcode::spec::counts()"),
    ]
    .iter()
    .map(|(a, b)| (a.to_string(), b.to_string()))
    .collect();
    expected.sort();
    let mut found = spec_reaches(&texts);
    found.sort();
    assert_eq!(found, expected, "a new reach into a switched file: audit the key");
    let switched = larp_shader::switched_sources();
    let spec = switched.iter().find(|s| s.2 == std::fs::read_to_string(src.join("emit/bitcode/spec.rs")).unwrap());
    assert!(spec.is_some(), "spec.rs is not in switched_sources");
    // legacy.rs's accessor runs with the max/min pass too (the pass reads its facts).
    let legacy = switched.iter().find(|s| s.2 == std::fs::read_to_string(src.join("emit/bitcode/legacy.rs")).unwrap()).unwrap();
    assert_eq!(legacy.1(), larp_shader::emit::xcost::legacy_mul_prove() || larp_shader::emit::xcost::maxmin_prove());
    let lower = texts.iter_mut().find(|(n, _)| n == "emit/lower.rs").unwrap();
    lower.1.push_str("\nfn planted() { let _ = super::bitcode::spec::counts(); }\n");
    let found = spec_reaches(&texts);
    assert!(found.iter().any(|(n, l)| n == "emit/lower.rs" && l.contains("spec::counts")), "the planted reach was not seen");
}

/// LARP-CACHE-KEY-2: a switched file is in the digest only with its code running: off, an
/// edit of it leaves the digest (so the key) as it is; on, the edit changes it (must fail),
/// and on and off are different digests.
#[test]
fn a_switched_file_is_in_the_key_only_when_its_switch_runs_it() {
    let core = larp_shader::sources();
    let sw = larp_shader::switched_sources();
    let (name, accessor, text) = sw[0];
    let edited = text.replacen("fn ", "fn  ", 1);
    assert_ne!(edited, text);
    // The other switched sources stay at their running state: the digest takes
    // them all, so toggling only the file under test isolates its effect.
    let others: Vec<(&str, bool, &str)> = sw[1..].iter().map(|&(n, a, t)| (n, a(), t)).collect();
    let with = |on0: bool, t0: &str| {
        let mut v = vec![(name, on0, t0)];
        v.extend(others.iter().copied());
        larp_shader::digest_with(core, &v)
    };
    let off = with(false, text);
    assert_eq!(off, with(false, &edited), "off: an edit of the switched file changed the key");
    let on = with(true, text);
    assert_ne!(on, off, "on and off the same key");
    assert_ne!(on, with(true, &edited), "on: an edit of the switched file kept the key");
    // This run (the switch unset in the test's environment unless set): the run's digest is
    // the one its accessor says.
    let running = accessor();
    let expect = if running { on } else { off };
    assert_eq!(&expect, larp_shader::translator_digest());
}

/// GPU-RECOMPILE-1: the lines outside the switched files (and the modules only tests
/// compile) that reach into `emit/bitcode/uniform.rs`.
fn uniform_reaches(texts: &[(String, String)]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (name, text) in texts {
        if SWITCHED.contains(&name.as_str()) || AUX.contains(&name.as_str()) {
            continue;
        }
        for line in larp_shader::key_text(text).lines() {
            let l = line.trim();
            if l.starts_with("//") {
                continue;
            }
            if l.contains("uniform::") || l.contains("mod uniform") || l.contains(".uniform_recover()") || l.contains("invariant_insts") {
                out.push((name.clone(), l.to_owned()));
            }
        }
    }
    out
}

/// GPU-RECOMPILE-1: `emit/bitcode/uniform.rs` is reached only at its known sites: its
/// module line, its pass under `LARP_UNIFORM` (the line before the call is the gate), and
/// the report's counts; so it is in the key exactly when its switch runs it. Must fail: a
/// planted reach from the lowering is named.
#[test]
fn uniform_code_is_reached_only_under_its_switch() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    files.sort();
    let mut texts: Vec<(String, String)> = files
        .iter()
        .map(|p| (p.strip_prefix(&src).unwrap().to_string_lossy().replace('\\', "/"), std::fs::read_to_string(p).unwrap()))
        .collect();
    let mut expected: Vec<(String, String)> = [
        ("emit/bitcode.rs", "pub mod uniform;"),
        ("emit/bitcode/opt.rs", "if self.uniform_recover().changed() {"),
        ("emit/xcost.rs", "super::bitcode::uniform::counts()"),
    ]
    .iter()
    .map(|(a, b)| (a.to_string(), b.to_string()))
    .collect();
    expected.sort();
    let mut found = uniform_reaches(&texts);
    found.sort();
    assert_eq!(found, expected, "a new reach into a switched file: audit the key");
    let opt = &texts.iter().find(|(n, _)| n == "emit/bitcode/opt.rs").unwrap().1;
    let lines: Vec<&str> = opt.lines().map(str::trim).collect();
    let at = lines.iter().position(|l| l.contains("self.uniform_recover()")).unwrap();
    assert!(lines[..at].iter().rev().take(3).any(|l| l.starts_with("if crate::emit::xcost::uniform_recover() {")), "the pass is not under its switch");
    let switched = larp_shader::switched_sources();
    let entry = switched.iter().find(|s| s.2 == std::fs::read_to_string(src.join("emit/bitcode/uniform.rs")).unwrap());
    assert!(entry.is_some_and(|e| e.0 == "LARP_UNIFORM"), "uniform.rs is not in switched_sources under LARP_UNIFORM");
    let lower = texts.iter_mut().find(|(n, _)| n == "emit/lower.rs").unwrap();
    lower.1.push_str("\nfn planted() { let _ = super::bitcode::uniform::counts(); }\n");
    let found = uniform_reaches(&texts);
    assert!(found.iter().any(|(n, l)| n == "emit/lower.rs" && l.contains("uniform::counts")), "the planted reach was not seen");
}
