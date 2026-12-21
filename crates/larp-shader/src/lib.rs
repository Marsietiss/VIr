//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.

pub mod bvh;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub mod gfx10;
pub mod io;
pub mod ir;
pub mod native;
pub mod pick_seen;
// SHADER-PGO: a profile of draws; run by no translation (`aux_sources`).
pub mod profile;
pub mod resource;
pub mod spill;
pub mod structure;

// LARP-CACHE-KEY-2: also compiled into `larp-gpu`'s build script (`#[path]`), which
// hashes the code a pipeline's description follows from with it.
mod key_text;
pub use key_text::key_text;
pub mod code_key;
#[cfg(test)]
mod reference;

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, native_programs,
};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}

/// Subsystem sources included per-program via [`emit::rules_for`] rather than
/// hashing them into every shader's global key (`emit/rayquery.rs` and
/// `emit/sites/plan.rs` for inline ray-query sites, `emit/alike.rs` for
/// `by_hash::ALIKE`, `emit/own_bits.rs` for wave64 CS > 32 threads on wave32
/// hosts, `emit/bitcode/pairs.rs` for `Rule::LanePairs`, `emit/intersect.rs`
/// for BVH ray-intersection opcodes, `emit/lower/perm.rs` for `v_perm_b32` /
/// `v_movrel*`, and `emit/counted.rs` for shaders with backward branches).
pub(crate) const SCOPED_ALIKE: &str = include_str!("emit/alike.rs");
pub(crate) const SCOPED_OWN_BITS: &str = include_str!("emit/own_bits.rs");
pub(crate) const SCOPED_RAYQUERY: &str = include_str!("emit/rayquery.rs");
pub(crate) const SCOPED_SITES_PLAN: &str = include_str!("emit/sites/plan.rs");
pub(crate) const SCOPED_PAIRS: &str = include_str!("emit/bitcode/pairs.rs");
pub(crate) const SCOPED_INTERSECT: &str = include_str!("emit/intersect.rs");
pub(crate) const SCOPED_PERM: &str = include_str!("emit/lower/perm.rs");
pub(crate) const SCOPED_COUNTED: &str = include_str!("emit/counted.rs");
/// The first unit cut out of `emit/lower.rs` (TRANSLATOR-2, 1c), keyed by the table
/// `by_hash::UNITS`: for programs with an instruction of the data share.
pub(crate) const UNIT_LDS: &str = include_str!("emit/lower/lds.rs");
/// Likewise: for programs with a `v_interp_*`.
pub(crate) const UNIT_INTERP: &str = include_str!("emit/lower/interp.rs");
/// Likewise: for mesh programs.
pub(crate) const UNIT_MESH: &str = include_str!("emit/lower/mesh.rs");

/// The translator's core sources, by which translations kept on disk tell
/// whether this translator made them (`larp-gpu` `shader_cache`): a
/// rebuild that changed no file here keeps them (the fork larp-amd,
/// 4436f8f1).
///
/// Excluded here (all verified in `tests/sources.rs`):
/// - Data files of rules by hash (`emit/by_hash/*.rs`, `emit/sites/table.rs`):
///   keyed per program via [`emit::rules_for`].
/// - Scoped subsystem implementations ([`scoped_sources`]): keyed per matching
///   program inside [`emit::rules_for`].
/// - Auxiliary/test/non-translator sources ([`aux_sources`]): never executed
///   by [`emit::translate`] or [`emit::translate_quad_masked`].
pub fn sources() -> &'static [&'static str] {
    &[
        include_str!("bvh.rs"),
        include_str!("dxbc.rs"),
        include_str!("dxil.rs"),
        include_str!("emit/bitcode.rs"),
        include_str!("emit/bitcode/guards.rs"),
        include_str!("emit/bitcode/opt.rs"),
        include_str!("emit/by_hash.rs"),
        include_str!("emit/container.rs"),
        include_str!("emit/halves.rs"),
        include_str!("emit/lower.rs"),
        include_str!("emit/lower/reflections.rs"),
        include_str!("emit/lower/wide.rs"),
        include_str!("emit/made.rs"),
        include_str!("emit/mod.rs"),
        include_str!("emit/ports.rs"),
        include_str!("emit/sampler.rs"),
        include_str!("emit/shader.rs"),
        include_str!("emit/sites.rs"),
        include_str!("emit/threading.rs"),
        include_str!("emit/wave.rs"),
        include_str!("emit/xcost.rs"),
        include_str!("gfx10/fields.rs"),
        include_str!("gfx10/mod.rs"),
        include_str!("gfx10/opcodes.rs"),
        include_str!("gfx10/sp3.rs"),
        include_str!("io.rs"),
        include_str!("ir.rs"),
        include_str!("lib.rs"),
        include_str!("native.rs"),
        include_str!("resource.rs"),
        include_str!("spill.rs"),
        include_str!("key_text.rs"),
        include_str!("structure.rs"),
    ]
}

/// Optional translation subsystems hashed per-program in [`emit::rules_for`]
/// rather than globally in [`sources`].
pub fn scoped_sources() -> &'static [&'static str] {
    &[
        SCOPED_ALIKE,
        SCOPED_OWN_BITS,
        SCOPED_RAYQUERY,
        SCOPED_SITES_PLAN,
        SCOPED_PAIRS,
        SCOPED_INTERSECT,
        SCOPED_PERM,
        SCOPED_COUNTED,
        UNIT_LDS,
        UNIT_INTERP,
        UNIT_MESH,
    ]
}

/// Crate source files outside shader translation (`emit::translate` /
/// `emit::translate_quad_masked`): offline tests, host D3D12 test runner,
/// DXIL validator wrapper, the synthetic geometry shader `rect_list_gs`, and
/// `ir.rs`'s tests (`ir/tests.rs`, compiled by tests only). LARP-CACHE-KEY-2: the
/// modules `emit/mod.rs` declares only for tests (`xcost_tests`, `cache_key_tests`,
/// `equiv_tests`, `occ_tests`) are here, not in [`sources`]: an edit of a test changed
/// every kept translation's key.
pub fn aux_sources() -> &'static [&'static str] {
    &[
        include_str!("emit/buffer_tests.rs"),
        include_str!("emit/buffer_tests/gpu/glass_history.rs"),
        include_str!("emit/xcost_tests.rs"),
        include_str!("emit/cache_key_tests.rs"),
        include_str!("emit/ports_tests.rs"),
        include_str!("emit/proven_tests.rs"),
        include_str!("emit/exact_tests.rs"),
        include_str!("emit/first_lane_tests.rs"),
        include_str!("emit/bitcode/census.rs"),
        include_str!("emit/rv_key_tests.rs"),
        include_str!("emit/equiv_tests.rs"),
        include_str!("emit/equiv_tests/against_reference.rs"),
        include_str!("emit/equiv_tests/screen.rs"),
        include_str!("emit/occ_tests.rs"),
        include_str!("emit/native_f8425d3c_tests.rs"),
        include_str!("emit/native_dc2_tests.rs"),
        include_str!("emit/native_vodka_tests.rs"),
        include_str!("emit/host.rs"),
        include_str!("emit/rect.rs"),
        include_str!("emit/validator.rs"),
        include_str!("ir/tests.rs"),
        include_str!("emit/card_probe_tests.rs"),
        include_str!("emit/target_rounding_tests.rs"),
        include_str!("emit/exact_native_tests.rs"),
        include_str!("emit/shadow_history_tests.rs"),
        include_str!("emit/water_tiles_tests.rs"),
        include_str!("emit/glass_cull_tests.rs"),
        // TRANSLATOR-2: makes keys and no translation.
        include_str!("code_key.rs"),
        include_str!("emit/xlate_cpu_tests.rs"),
        // TRANSLATOR-2: the reference the tests hold the translation against.
        include_str!("reference/mod.rs"),
        include_str!("reference/formats.rs"),
        include_str!("reference/num.rs"),
        include_str!("reference/run.rs"),
        include_str!("reference/image.rs"),
        include_str!("reference/bvh.rs"),
        include_str!("reference/image_tests.rs"),
        include_str!("reference/scalar.rs"),
        include_str!("reference/share.rs"),
        include_str!("reference/stage.rs"),
        include_str!("reference/vector.rs"),
        include_str!("reference/tests.rs"),
        // SHADER-PGO: the profile and its replay in the reference.
        include_str!("profile.rs"),
        // PICK-SEEN: the list and the counts; `emit/bitcode/pick_store.rs` is the pass.
        include_str!("pick_seen.rs"),
        include_str!("reference/profile_tests.rs"),
        include_str!("emit/buffer_tests/gpu/against.rs"),
        include_str!("emit/buffer_tests/gpu/against_waves.rs"),
        include_str!("emit/buffer_tests/gpu/title_programs.rs"),
        include_str!("emit/buffer_tests/gpu/lift.rs"),
    ]
}

/// LARP-CACHE-KEY-2: translator files only a switch reaches, with the switch and what says
/// whether its code runs (the accessor the code is gated by): in [`translator_digest`]
/// only when it does. `emit/bitcode/legacy.rs` is reached only by
/// `bitcode::opt`'s `prove_legacy_muls()` under `emit::xcost::legacy_mul_prove()`
/// (`LARP_LEGACY_MUL_PROVE`), and by `xcost::counts` for the end-of-load report, which
/// makes nothing (`tests/sources.rs` holds the references to these known sites); it is
/// in the key also when `LARP_MAXMIN_PROVE` runs (GPU-RECOMPILE-1: that pass reads its
/// facts). `emit/bitcode/spec.rs` is reached only by `prove_maxmin_fixes()` under
/// `maxmin_prove()` and `prove_clamps()` under `clamp_prove()`, and by `xcost::spec_counts`.
/// `emit/bitcode/uniform.rs` is reached only by `uniform_recover()` under
/// `xcost::uniform_recover()` (`LARP_UNIFORM`), and by `xcost::uniform_counts`.
/// GPU-RECOMPILE-2: `emit/bitcode/remat.rs` only by `remat()` under `xcost::remat_code_runs()`
/// (`LARP_REMAT`) and by `xcost::remat_counts`; `emit/bitcode/latency.rs` only by
/// `load_spec()` / `loop_prefetch()` under `xcost::latency_code_runs()` (`LARP_LOAD_SPEC`,
/// `LARP_LOOP_PREFETCH`) and by `xcost::latency_counts`; `emit/bitcode/sink.rs` only by
/// `sink()` under `xcost::sink_code_runs()` (`LARP_SINK`) and by `xcost::sink_counts`.
pub fn switched_sources() -> &'static [(&'static str, fn() -> bool, &'static str)] {
    &[
        ("LARP_LEGACY_MUL_PROVE", emit::xcost::legacy_code_runs, include_str!("emit/bitcode/legacy.rs")),
        ("LARP_MESH_DECL_BOUNDS", emit::xcost::decl_bounds_on, include_str!("emit/mesh_bounds.rs")),
        ("LARP_MESH_SPLIT_GROUPS", emit::xcost::split_groups_on, include_str!("emit/mesh_split.rs")),
        // only `on` runs it in a program's own translation (`repack_changes_own`); the other
        // forms' entries take it in their own key ([`repack_form_source`])
        ("LARP_MESH_REPACK", emit::xcost::repack_changes_own, include_str!("emit/mesh_repack.rs")),
        ("LARP_MAXMIN_PROVE", emit::xcost::spec_code_runs, include_str!("emit/bitcode/spec.rs")),
        ("LARP_UNIFORM", emit::xcost::uniform_code_runs, include_str!("emit/bitcode/uniform.rs")),
        ("LARP_REMAT", emit::xcost::remat_code_runs, include_str!("emit/bitcode/remat.rs")),
        // both GPU-RECOMPILE-2 latency switches (`LARP_LOAD_SPEC`, `LARP_LOOP_PREFETCH`) run this file,
        // and `LARP_SINK` runs its read helpers (`lat_read`, `lat_heap_view`, `lat_float_data`)
        ("LARP_LOAD_SPEC", emit::xcost::latency_file_runs, include_str!("emit/bitcode/latency.rs")),
        ("LARP_SINK", emit::xcost::sink_code_runs, include_str!("emit/bitcode/sink.rs")),
        // DRAW-TIME-1: reached only by `view_bases()` under `xcost::LOADS_BASES`; a program
        // `LARP_VIEW_BASES` or `LARP_RECOMPILE=best` names takes it in its own key (`emit::by_hash`)
        ("LARP_XLATE_LOADS", emit::xcost::view_bases_code_runs, include_str!("emit/bitcode/bases.rs")),
        // CARD-NATIVE-1: reached only by `row_joins()` under `xcost::LOADS_ROWS`; a program
        // `LARP_ROW_JOINS` names takes it in its own key
        ("LARP_XLATE_LOADS", emit::xcost::row_joins_code_runs, include_str!("emit/bitcode/rows.rs")),
        // TITLE-COMPUTE: reached only by `loop_reads()` / `drop_meetings()` under `xcost::group_code_runs()`
        // (a set of `LARP_RECOMPILE=best`, whose programs' own keys take it: `by_hash::best_keyed`)
        ("LARP_RECOMPILE", emit::xcost::group_code_runs, include_str!("emit/bitcode/group.rs")),
        // FORK-SCOUT-3: reached only by `vodka_round()` / `vodka_last()` under `ports::vodka_passes()`
        ("LARP_VODKA_PASSES", emit::ports::vodka_code_runs, include_str!("emit/bitcode/opt/vodka.rs")),
        // FORK-SCOUT-3: reached only by `Shader::finish`, `Lower::fused` and the writer under `ports::fast_fp()`
        ("LARP_FAST_FP", emit::ports::fast_fp_code_runs, include_str!("emit/bitcode/fastfp.rs")),
        // upstream #550: reached only by `Lower::memory_group`, `Lower::memory_smem` and `bitcode::opt` under `ports::proven_reads()`
        ("LARP_PROVEN_READS", emit::ports::proven_reads_code_runs, include_str!("emit/bitcode/proven.rs")),
        // WATERFALL-FLAT: reached only by `waterfall_flat_now()` under its own switch, and by the count
        ("LARP_WATERFALL_FLAT", emit::xcost::waterfall_code_runs, include_str!("emit/bitcode/waterfall.rs")),
        // STATICVIEW-1: reached only under `emit::static_view_promo()` (the plan, the handle's checks,
        // the budget's cap and the counts)
        ("LARP_STATIC_VIEW_PROMO", emit::static_view_code_runs, include_str!("emit/static_views.rs")),
    ]
}

/// `emit/mesh_repack.rs`, the code the 64/64 forms of `LARP_MESH_REPACK` (`variant`, `split`,
/// `split-loop`: `translate_decl64`, `translate_split64*`) run: in the key of those forms'
/// entries, not in the translator's digest under them (GPU-RECOMPILE-3 priority 0b).
pub fn repack_form_source() -> &'static str {
    include_str!("emit/mesh_repack.rs")
}

/// Translator switches made on by default (21 Dec, proven in the n98-watch set): each reads as on
/// unless set to an off word ([`off_word`]), and is keyed ([`key_value`]) as unset while on and as
/// `0` when off, so a launcher that still sets `=1` keeps the keys of one that leaves them out.
pub const ON_UNSET: [&str; 16] = [
    "LARP_CUT_SHIFT",
    "LARP_CUT_SMEM",
    "LARP_CUT_HALF",
    "LARP_CUT_NORM",
    "LARP_CUT_BFE",
    "LARP_CUT_MASK",
    "LARP_CUT_FAULT",
    "LARP_CUT_MUL24",
    "LARP_CUT_USHORT",
    "LARP_CUT_CLASS",
    "LARP_CUT_FENCE",
    "LARP_CUT_BARRIERS",
    "LARP_LOOP_EXIT",
    "LARP_JOIN_EDGES",
    "LARP_MESH_LOOP",
    "LARP_GATHER18_TABLE_HOIST",
];

/// Switches on by default (21 Dec) that key per program, not in [`SWITCHES`]
/// (`emit::ports::SCOPED_OWN`): keyed by [`key_value`] as those of [`ON_UNSET`].
pub const ON_UNSET_OWN: [&str; 1] = ["LARP_UNIFORM_JOINS"];

/// Translator word switches with a default value (21 Dec): unset reads as the value, and the value
/// set keys as unset ([`key_value`]).
pub const WORD_DEFAULTS: [(&str, &str); 4] = [
    ("LARP_XLATE_LOADS", "dom"),
    ("LARP_F16_NATIVE", "1"),
    ("LARP_LEGACY_MUL_FAST", "3"),
    ("LARP_STATIC_VIEW_PROMO", "all"),
];

/// An off word of a switch: empty, `0`, `off`, `false`, `no` (case and spaces ignored).
pub fn off_word(value: &str) -> bool {
    ["", "0", "off", "false", "no"].iter().any(|w| value.trim().eq_ignore_ascii_case(w))
}

/// Whether the switch `name` of [`ON_UNSET`] is on in this run: unset, or not an off word.
pub fn on_unless_off(name: &str) -> bool {
    // (This crate's unit tests read the bare environment, asked for only, as their byte and
    // count cases were written with every switch off; the defaults' keys have their own tests.)
    #[cfg(test)]
    return std::env::var(name).is_ok_and(|v| !off_word(&v));
    #[cfg(not(test))]
    on_unless_off_value(std::env::var_os(name).as_deref())
}

/// [`on_unless_off`] of a value read (text that is not Unicode reads as off).
pub fn on_unless_off_value(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v.to_str().is_some_and(|v| !off_word(v)))
}

/// The value of the word switch `name` of [`WORD_DEFAULTS`]: its own, else its default.
pub fn word_or_default(name: &str) -> Option<String> {
    // (unit tests: the bare environment, as [`on_unless_off`] reads it there)
    #[cfg(test)]
    return std::env::var(name).ok();
    #[cfg(not(test))]
    std::env::var(name).ok().or_else(|| WORD_DEFAULTS.iter().find(|(n, _)| *n == name).map(|(_, v)| (*v).to_owned()))
}

#[cfg(test)]
#[test]
fn switches_on_unset_key_as_unset_while_on() {
    use std::ffi::OsString;
    for name in ON_UNSET {
        assert!(SWITCHES.contains(&name), "{name} is a translator switch");
        assert_eq!(key_value(name, None), None, "{name} unset");
        for on in ["1", " on ", "yes"] {
            assert_eq!(key_value(name, Some(OsString::from(on))), None, "{name}={on:?} is the default");
        }
        for off in ["0", "off", ""] {
            assert_eq!(key_value(name, Some(OsString::from(off))), Some(OsString::from("0")), "{name}={off:?} keys apart");
        }
    }
    assert!(on_unless_off_value(None) && on_unless_off_value(Some(std::ffi::OsStr::new("1"))));
    assert!(!on_unless_off_value(Some(std::ffi::OsStr::new(" OFF "))));
    // A word switch at its default keys as unset, another value as itself.
    assert_eq!(key_value("LARP_XLATE_LOADS", Some(OsString::from(" dom "))), None);
    assert_eq!(key_value("LARP_XLATE_LOADS", Some(OsString::from("all"))), Some(OsString::from("all")));
}

/// The value switch `name` set to `value` (`None`: unset) takes in a cache or pipeline key:
/// `value`, except where that value leaves every program's own translation as the switch
/// unset does, which is keyed as unset: `LARP_MESH_REPACK` at a form other than `on`
/// ([`emit::xcost::repack_form_changes_own`]). So turning such a switch on keeps every key
/// (no program is translated or made again), and turning it off again finds them all.
pub fn key_value(name: &str, value: Option<std::ffi::OsString>) -> Option<std::ffi::OsString> {
    let value = value?;
    // On by default (21 Dec): on keys as unset, off as `0`.
    if ON_UNSET.iter().chain(&ON_UNSET_OWN).any(|s| name.eq_ignore_ascii_case(s)) {
        return (!on_unless_off_value(Some(&value))).then(|| std::ffi::OsString::from("0"));
    }
    if let Some((_, default)) = WORD_DEFAULTS.iter().find(|(s, _)| name.eq_ignore_ascii_case(s))
        && value.to_str().is_some_and(|v| v.trim().eq_ignore_ascii_case(default))
    {
        return None;
    }
    if name.starts_with("LARP_CUT_") && value.to_str().map(str::trim) != Some("1") {
        return None;
    }
    // PERF-PORT-1: its switches (all default off) keyed as unset when set to an off word, so
    // a launcher that lists them `=0` keeps the keys of one that leaves them out.
    // (WATERFALL-FLAT's likewise.)
    if PERF_PORT_1_SWITCHES.iter().chain(&WAVE_TICKET_SWITCHES).chain(&["LARP_WATERFALL_FLAT"]).any(|s| name.eq_ignore_ascii_case(s))
        && value.to_str().is_some_and(|v| ["", "0", "off", "false", "no"].iter().any(|w| v.trim().eq_ignore_ascii_case(w)))
    {
        return None;
    }
    // FORK-SCOUT-3 (`emit::ports`): its switches (all default off) likewise.
    if emit::ports::SWITCHES.iter().any(|s| name.eq_ignore_ascii_case(s))
        && value.to_str().is_some_and(|v| ["", "0", "off", "false", "no"].iter().any(|w| v.trim().eq_ignore_ascii_case(w)))
    {
        return None;
    }
    // PERF-PORT-1: vfrcp's two forms of the root views make nothing without them
    // (`emit::root_views`): keyed as unset then, so setting them alone keeps every key.
    if (name.eq_ignore_ascii_case("LARP_DIRECT_CBV") || name.eq_ignore_ascii_case("LARP_DIRECT_BUFFERS"))
        && !emit::root_views()
        && !emit::direct_alone()
    {
        return None;
    }
    // ROOT-VIEWS-FIX-1: `LARP_DIRECT_ALONE` changes a translation only without `LARP_ROOT_VIEWS`
    // and with one of the two forms on (`emit::direct_views`): keyed as unset otherwise.
    if name.eq_ignore_ascii_case("LARP_DIRECT_ALONE") && (emit::root_views() || !emit::direct_views()) {
        return None;
    }
    // ROOT-VIEWS-FIX-1: `LARP_DIRECT_BUFFERS_SRV` changes a translation only with direct views,
    // `LARP_DIRECT_CBV` and `LARP_DIRECT_BUFFERS` all on: keyed as unset otherwise.
    if name.eq_ignore_ascii_case("LARP_DIRECT_BUFFERS_SRV")
        && !(emit::direct_views() && emit::direct_cbv() && emit::direct_buffers())
    {
        return None;
    }
    // ROOT-VIEWS-50: `LARP_DIRECT_CBV_SHIFT` changes a translation only with direct views read
    // as root CBVs (`emit::direct_cbv_shift`): keyed as unset otherwise.
    if name.eq_ignore_ascii_case("LARP_DIRECT_CBV_SHIFT") && !(emit::direct_views() && emit::direct_cbv_shift()) {
        return None;
    }
    // STATICVIEW-1: keyed by the form it names (`1` and its other on words alike, and `0` for every
    // value that names none); `all`, the default, left above as unset.
    if name.eq_ignore_ascii_case("LARP_STATIC_VIEW_PROMO") {
        return Some(if emit::static_view_form(value.to_str()) == emit::STATIC_VIEWS_GATED { "1" } else { "0" }.into());
    }
    if name.eq_ignore_ascii_case("LARP_MESH_REPACK") {
        let form = emit::xcost::parse_repack(value.to_str());
        if !emit::xcost::repack_form_changes_own(form) {
            return None;
        }
    }
    if name.eq_ignore_ascii_case("LARP_DEBUG_MESH_MAX")
        && emit::xcost::debug_mesh_max_of(value.to_str()).is_none()
    {
        return None;
    }
    Some(value)
}

/// WAVE-TICKET's translator switches (`emit::lower::wave_ticket_switches`), keyed as unset when
/// set to an off word as PERF-PORT-1's are ([`key_value`]).
const WAVE_TICKET_SWITCHES: [&str; 3] = ["LARP_WAVE_TICKET_LEADER", "LARP_WAVE_TICKET_SHORT", "LARP_WAVE_TICKET_ONE"];

/// PERF-PORT-1's translator switches ([`key_value`]).
const PERF_PORT_1_SWITCHES: [&str; 8] = [
    "LARP_ROOT_VIEWS",
    "LARP_DIRECT_CBV",
    "LARP_DIRECT_BUFFERS",
    "LARP_LOOP_EXIT",
    "LARP_JOIN_EDGES",
    "LARP_DIRECT_ALONE",
    "LARP_DIRECT_BUFFERS_SRV",
    "LARP_DIRECT_CBV_SHIFT",
];

#[cfg(test)]
#[test]
fn perf_port_1_switches_set_off_key_as_unset_and_on_keys() {
    use std::ffi::OsString;
    for name in PERF_PORT_1_SWITCHES {
        if ON_UNSET.contains(&name) {
            continue;
        }
        for off in ["0", "off", " 0 ", "No", ""] {
            assert_eq!(key_value(name, Some(OsString::from(off))), None, "{name}={off:?}");
        }
        assert_eq!(key_value(name, None), None, "{name} unset");
    }
    // Must fail: an on value is keyed (a key_value that dropped every PERF-PORT-1 value would pass above).
    assert_eq!(key_value("LARP_ROOT_VIEWS", Some(OsString::from("1"))), Some(OsString::from("1")));
    // (and another switch's 0 is still its own key)
    assert_eq!(key_value("LARP_FP16_FULL", Some(OsString::from("0"))), Some(OsString::from("0")));
}

/// [`key_value`] of this run's value of `name`.
pub fn switch_key_value(name: &str) -> Option<std::ffi::OsString> {
    // `LARP_XLATE_SCOPE` (`emit::ports`): under a scope the switches it governs are keyed as
    // unset for the run, and enter the keys of the programs in scope (`emit::rules_for`), so
    // every other program keeps its kept translation. ([`key_value`] of a value given still
    // says it: the warm manifest's identity takes the environment as it is set.)
    scoped_key_value(name, std::env::var_os(name))
}

/// [`switch_key_value`] of the switch `name` set to `value`.
pub fn scoped_key_value(name: &str, value: Option<std::ffi::OsString>) -> Option<std::ffi::OsString> {
    if emit::ports::scope_active() && emit::ports::SCOPED_KEYED.iter().any(|s| name.eq_ignore_ascii_case(s)) {
        return None;
    }
    key_value(name, value)
}

/// LARP-CACHE-KEY-2: the translator's identity in a kept translation's key when
/// `LARP_CACHE_KEY_STABLE` is on (the default): the BLAKE3 of [`sources`], each
/// [`key_text`] (carriage returns and the modules only tests compile left out), and of
/// [`switched_sources`] each whose switch runs its code, so a build that changed none of
/// the code a translation runs keeps every translation, whatever else it changed and
/// whichever checkout's line endings it was built from.
pub fn translator_digest() -> &'static [u8; 32] {
    static DIGEST: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    DIGEST.get_or_init(|| digest_of(sources()))
}

/// The tag [`digest_with`] starts with: a change of what the digest takes changes it.
pub const DIGEST_TAG: &[u8] = b"larp translator sources, key text v1 (LARP-CACHE-KEY-2)";

/// [`translator_digest`] of the sources `texts`, with this run's [`switched_sources`].
pub fn digest_of(texts: &[&str]) -> [u8; 32] {
    let switched: Vec<(&str, bool, &str)> = switched_sources().iter().map(|&(name, on, text)| (name, on(), text)).collect();
    digest_with(texts, &switched)
}

/// [`translator_digest`] of the sources `texts` and of the switched sources `switched`
/// (name, whether its code runs, text): each one's name and whether it runs are in it,
/// its text only when it runs.
pub fn digest_with(texts: &[&str], switched: &[(&str, bool, &str)]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(DIGEST_TAG);
    hash.update(&(texts.len() as u64).to_le_bytes());
    for text in texts {
        let text = key_text(text);
        hash.update(&(text.len() as u64).to_le_bytes());
        hash.update(text.as_bytes());
    }
    hash.update(&(switched.len() as u64).to_le_bytes());
    for &(name, on, text) in switched {
        hash.update(&(name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        hash.update(&[u8::from(on)]);
        if on {
            let text = key_text(text);
            hash.update(&(text.len() as u64).to_le_bytes());
            hash.update(text.as_bytes());
        }
    }
    *hash.finalize().as_bytes()
}

/// The switches the translation of a shader reads (`LARP_...`): part of
/// what a kept translation was made with.
pub const SWITCHES: &[&str] = &[
    "LARP_CUT_TABLE_WORDS",
    "LARP_CUT_VIEW_SHIFTS",
    "LARP_CUT_SHIFT",
    "LARP_CUT_SMEM",
    "LARP_CUT_HALF",
    "LARP_CUT_NORM",
    "LARP_CUT_BFE",
    "LARP_CUT_MASK",
    "LARP_CUT_FAULT",
    "LARP_CUT_MUL24",
    "LARP_CUT_USHORT",
    "LARP_CUT_CLASS",
    "LARP_CUT_UBFE",
    "LARP_CUT_FENCE",
    "LARP_CUT_BARRIERS",
    "LARP_CUT_LICM",
    "LARP_FP16_FULL",
    // (Larp-perf v3.2: native f32 -> f16 rounding, on with LARP_FP16_FULL's native halves.)
    "LARP_FP16_NATIVE_CVT",
    // (Larp-perf v3.2: the cheaper legacy multiply.)
    "LARP_LEGACY_MUL_FAST",
    // (VODKA #2806: the shadow-mask atlas writers' layout.)
    "LARP_SHADOW_ATLAS_2806",
    // (TimberPlay diary: the cheaper legacy multiply in compute and pixel programs only.)
    "LARP_LEGACY_MUL_STAGES",
    // (Gather18: the hoisted table address of the gather programs.)
    "LARP_GATHER18_TABLE_HOIST",
    // (Larp-perf v3.2: direct constant views as root CBVs.)
    "LARP_DIRECT_CBV",
    "LARP_DIRECT_BUFFERS",
    // (PERF-PORT-1: upstream PR #3458's root views of table constant views, behind a switch.)
    "LARP_ROOT_VIEWS",
    // (STATICVIEW-1: larp-more-better v0.8.0's static views, compute programs' typed views.)
    "LARP_STATIC_VIEW_PROMO",
    // (ROOT-VIEWS-FIX-1: the two forms above without it.)
    "LARP_DIRECT_ALONE",
    // (ROOT-VIEWS-FIX-1: buffer views as root SRVs with LARP_DIRECT_CBV.)
    "LARP_DIRECT_BUFFERS_SRV",
    // (ROOT-VIEWS-50: root CBVs bound on 256 bytes, the rows below added in the shader.)
    "LARP_DIRECT_CBV_SHIFT",
    // (PERF-PORT-1: ambrosia-works ca64b8f7, default off on every host; `1` asks for them on any vendor.)
    "LARP_JOIN_EDGES",
    "LARP_LOOP_EXIT",
    "LARP_LOOP_REPORT",
    "LARP_MESH_EDGE_FLAGS",
    "LARP_SHADER_LOOP_LIMIT",
    "LARP_SHADER_OPT",
    "LARP_F16_NATIVE",
    "LARP_LEGACY_MUL_PROVE",
    "LARP_XLATE_LOADS",
    "LARP_MESH_LOOP",
    "LARP_MESH_DECL_BOUNDS",
    "LARP_MESH_SPLIT_GROUPS",
    "LARP_MESH_REPACK",
    "LARP_MAXMIN_PROVE",
    "LARP_CLAMP_PROVE",
    "LARP_UNIFORM",
    "LARP_REMAT",
    "LARP_LOAD_SPEC",
    "LARP_LOOP_PREFETCH",
    "LARP_SINK",
    // (WAVE-TICKET: how the host waves of a console wave64 program take their console threads.)
    "LARP_WAVE_TICKET_LEADER",
    "LARP_WAVE_TICKET_SHORT",
    "LARP_WAVE_TICKET_ONE",
    // (FORK-SCOUT-3, `emit::ports`: sozialamt's wide scalar loads, dilih PR #354.)
    "LARP_SMEM_VEC",
    // (FORK-SCOUT-3: vanya890's one select for a first-lane read, upstream ca056094 #5912.)
    "LARP_FIRST_LANE_SELECT",
    // (FORK-SCOUT-3: vodka's clean-up passes by way of dilih 1.4.1, `emit/bitcode/opt/vodka.rs`.)
    "LARP_VODKA_PASSES",
    // (FORK-SCOUT-3: the bandaid fork's split of the fused f32 multiply-adds, by way of dilih 1.4.1.)
    "LARP_FMA_SPLIT",
    // (FORK-SCOUT-3: vodka's fast float flags by way of dilih 1.4.1, `emit/bitcode/fastfp.rs`.)
    "LARP_FAST_FP",
    // (TRANSLATOR-GAPS: two words in one exchange between the halves of a console wave.)
    "LARP_EXCHANGE_PAIR",
    // (TRANSLATOR-GAPS: a looped mesh program ends after the last pass its counts reach.)
    "LARP_MESH_PASSES",
    // (TRANSLATOR-GAPS: the fused multiply-adds marked precise, the others kept apart.)
    "LARP_FMA_PRECISE",
    // (TRANSLATOR-GAPS: other lanes' registers read and written as the console does.)
    "LARP_LANE_EXACT",
    "LARP_HALF_EXACT",
    "LARP_OMOD_ZERO",
    "LARP_GATHER_BITS",
    "LARP_DENORM_EXACT",
    "LARP_MED3_ZERO",
    "LARP_BVH_BOX_EXACT",
    "LARP_MASK_JOINS",
    // (upstream #550: reads of memory whose alignment or whose writes between are proven harmless.)
    "LARP_PROVEN_READS",
    // (WATERFALL-FLAT: first-lane loops around work that is the same in every round, once.)
    "LARP_WATERFALL_FLAT",
    // (vfrcp/Larp-vfrcp d66754e0: a measurement switch, lowered mesh maxima; drops geometry.)
    "LARP_DEBUG_MESH_MAX",
];
