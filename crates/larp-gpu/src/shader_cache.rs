//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and settings, [`build`]),
//! and by the rules by hash that apply to the container's program
//! (`larp_shader::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through a rebuild, and a rule by hash edited, added or removed translates
//! again only the programs it applies to. Entries go through
//! `larp-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! `LARP_CACHE_KEY_PER_SHADER` (LARP-CACHE-KEY-1, [`key_mode`]): unset, empty, `0` or
//! `off`, the key as before (one identity for every program, every switch of
//! `larp_shader::SWITCHES` in it). `1` or `on`: a switch decided per program
//! (`larp_shader::emit::xcost::PER_PROGRAM`, today `LARP_MESH_LOOP`) leaves the identity and
//! enters a program's key only where its own admission
//! (`larp_shader::emit::per_program_admissions`, the code the pass runs) says it can change
//! that program, or cannot tell; the other switches stay in every key. So a run with
//! `LARP_MESH_LOOP=1` translates again the mesh programs of whole waves past one and takes
//! every other translation from the runs without it. These entries are of another
//! converter version (3) and identity: never read as the old key's, nor the other way.
//! `check`: as `1`, and every entry found is translated again and compared byte for byte
//! with what the cache holds ([`check_counts`]; a mismatch is said, counted and the fresh
//! translation used; the first comparison is made once more against the entry with a byte
//! changed, a positive control that must count as a mismatch of its own).
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use larp_pipeline::{Cache, Converter};
use larp_shader::emit::ports::ExportRounding;
use larp_shader::emit::{DirectConstant, HostShader, StaticSampler, UserData};
use larp_shader::resource::RootIndexedView;
use larp_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// `LARP_CACHE_KEY_PER_SHADER`'s modes ([`key_mode`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeyMode {
    /// One identity for every program, every switch in it (as before).
    Global,
    /// A switch of `PER_PROGRAM` in a program's key only where its admission says it can
    /// change it.
    PerProgram,
    /// [`KeyMode::PerProgram`], every entry found translated again and compared.
    Check,
}

/// What `LARP_CACHE_KEY_PER_SHADER`'s value `v` asks for; `None`: a value it does not take.
fn parse_key_mode(v: Option<&str>) -> Option<KeyMode> {
    match v.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        None | Some("" | "0" | "off" | "false" | "no") => Some(KeyMode::Global),
        Some("1" | "on" | "true" | "yes") => Some(KeyMode::PerProgram),
        Some("check" | "verify") => Some(KeyMode::Check),
        Some(_) => None,
    }
}

/// `LARP_CACHE_KEY_PER_SHADER`'s mode; a value it does not take warns and is
/// [`KeyMode::Global`] (the key as before).
pub(crate) fn key_mode() -> KeyMode {
    static MODE: OnceLock<KeyMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var("LARP_CACHE_KEY_PER_SHADER").ok();
        let mode = parse_key_mode(value.as_deref()).unwrap_or_else(|| {
            tracing::warn!(value = value.as_deref().unwrap_or(""), "LARP_CACHE_KEY_PER_SHADER: not a value it takes (0, 1, check): the key as before");
            KeyMode::Global
        });
        if mode != KeyMode::Global {
            tracing::info!(
                ?mode,
                per_program = ?larp_shader::emit::xcost::PER_PROGRAM,
                "shader cache: switches decided per program enter a program's key only where they can change it (LARP_CACHE_KEY_PER_SHADER)"
            );
        }
        mode
    })
}

/// Per-program keys made, by switch of `PER_PROGRAM`: the switch in the key (its admission
/// says it can change the program), left out (it cannot), and undecided (the container's
/// program not found: in the key). Lookups counts the keys made; each switch's three add
/// up to it.
static LOOKUPS: AtomicU64 = AtomicU64::new(0);
static KEYED_IN: [AtomicU64; larp_shader::emit::xcost::PER_PROGRAM.len()] = [const { AtomicU64::new(0) }; larp_shader::emit::xcost::PER_PROGRAM.len()];
static KEPT_OUT: [AtomicU64; larp_shader::emit::xcost::PER_PROGRAM.len()] = [const { AtomicU64::new(0) }; larp_shader::emit::xcost::PER_PROGRAM.len()];
static UNDECIDED: [AtomicU64; larp_shader::emit::xcost::PER_PROGRAM.len()] = [const { AtomicU64::new(0) }; larp_shader::emit::xcost::PER_PROGRAM.len()];

/// `check`: entries found and translated again, those whose bytes differed, and the
/// positive control's mismatches (1 once a comparison was made: it ran and fired).
static CHECKED: AtomicU64 = AtomicU64::new(0);
static MISMATCHED: AtomicU64 = AtomicU64::new(0);
static CONTROL_RAN: AtomicBool = AtomicBool::new(false);
static CONTROL_FIRED: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache.with_records(records_asked()));
        }
        Err(e) => tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
    }
}

/// `LARP_CACHE_RECORDS=1` (TRANSLATOR-2 1b): an entry is a small record that names its
/// translation by content, and equal translations are kept once ([`Cache::with_records`]). A new
/// translator still translates every program once (no entry is another translator's), yet writes
/// again only the translations that changed. Unset, empty, `0`, `off`: an entry holds its
/// translation. The two ways do not read each other's entries. In no key: where an entry is kept
/// changes no translation.
fn records_asked() -> bool {
    let value = std::env::var("LARP_CACHE_RECORDS").ok();
    let on = parse_records(value.as_deref()).unwrap_or_else(|| {
        tracing::warn!(value = value.as_deref().unwrap_or(""), "LARP_CACHE_RECORDS: not a value it takes (0, 1): off");
        false
    });
    if on {
        tracing::info!("shader cache (LARP_CACHE_RECORDS): entries are records, equal translations are kept once");
    }
    on
}

fn parse_records(v: Option<&str>) -> Option<bool> {
    match v.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "0" | "off" | "false" | "no") => Some(false),
        Some("1" | "on" | "true" | "yes") => Some(true),
        Some(_) => None,
    }
}

/// With records: translations made that were kept already, and those written.
static SAME: AtomicU64 = AtomicU64::new(0);
static WRITTEN: AtomicU64 = AtomicU64::new(0);

/// With `LARP_CACHE_RECORDS`: (translations made whose bytes were kept already, written).
pub(crate) fn record_counts() -> Option<(u64, u64)> {
    CACHE.get().filter(|c| c.records()).map(|_| (SAME.load(Ordering::Relaxed), WRITTEN.load(Ordering::Relaxed)))
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// The per-program key's tally for the end-of-load line (`pipeline::make`): one line per
/// switch of `PER_PROGRAM` and the check's counts; `None` with the key as before.
pub(crate) fn key_report() -> Option<String> {
    let mode = key_mode();
    if mode == KeyMode::Global {
        return None;
    }
    let lookups = LOOKUPS.load(Ordering::Relaxed);
    let mut out = format!("mode={mode:?} keys={lookups}");
    for (i, name) in larp_shader::emit::xcost::PER_PROGRAM.iter().enumerate() {
        let (inn, out_, und) = (
            KEYED_IN[i].load(Ordering::Relaxed),
            KEPT_OUT[i].load(Ordering::Relaxed),
            UNDECIDED[i].load(Ordering::Relaxed),
        );
        let unaccounted = lookups as i64 - (inn + out_ + und) as i64;
        out += &format!("; {name}: in the key {inn} (admitted), left out {out_} (admission: cannot change), undecided {und} (in the key), unaccounted {unaccounted}");
    }
    if mode == KeyMode::Check {
        let (checked, mismatched, control) = check_counts();
        out += &format!("; check: {checked} entries found translated again, {mismatched} differed, positive control fired {control}");
    }
    Some(out)
}

/// `check`: (entries found and translated again, those that differed, positive control
/// mismatches: 1 once any entry was compared).
pub(crate) fn check_counts() -> (u64, u64, u64) {
    (
        CHECKED.load(Ordering::Relaxed),
        MISMATCHED.load(Ordering::Relaxed),
        CONTROL_FIRED.load(Ordering::Relaxed),
    )
}

/// What identifies this translator: the BLAKE3 of its sources
/// (`larp_shader::sources`: the rules by hash are not among them, each
/// program's key takes its own, [`cached`]), of this file (the entries' encoding), of
/// and of the translation settings it runs with (the loop limit, the view heap's null slot and the
/// end of the title's slots there, the clean-up passes, and every
/// `LARP_` switch a translation reads, `larp_shader::SWITCHES`).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| said(build_hash(false)))
}

/// [`build`] of the per-program key: the switches of `PER_PROGRAM` are not in it (each
/// program's key takes them as its admission says, [`program_switches`]), and it ends with
/// [`PER_PROGRAM_TAG`], so no identity of the key as before is one of these.
fn build_per_program() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| said(build_hash(true)))
}

/// TRANSLATOR-2 1b: says the identity once, so that a start can be held against the offline
/// filling (`larp fill-cache`) that should have served it.
fn said(id: [u8; 32]) -> [u8; 32] {
    tracing::info!(identity = %blake3::Hash::from_bytes(id).to_hex(), "shader cache: the identity in this run's keys");
    id
}

/// The per-program key's tag: in its identity and in each program's switch digest.
const PER_PROGRAM_TAG: &[u8] = b"LARP-CACHE-KEY-1 per-program key v1";

/// This file's text, as the key takes it ([`code_identity`]).
const OWN_SOURCE: &str = include_str!("shader_cache.rs");

/// `LARP_CACHE_KEY_STABLE` (LARP-CACHE-KEY-2, launch, read once): unset, empty, `1`,
/// `on`: the translator's code enters the key as [`code_identity`] (the default); `0` or
/// `off`: as before, every source of `larp_shader::sources` and the whole of this file
/// byte for byte, so a rebuild that edited only a test of the translator, a counter here,
/// or the checkout's line endings, translated every shader again. Any other value warns
/// and is on.
pub(crate) fn stable_key() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("LARP_CACHE_KEY_STABLE").ok();
        let on = parse_stable(value.as_deref()).unwrap_or_else(|| {
            tracing::warn!(value = value.as_deref().unwrap_or(""), "LARP_CACHE_KEY_STABLE: not a value it takes (0, 1): on");
            true
        });
        tracing::info!(
            stable = on,
            translator = %blake3::Hash::from_bytes(*larp_shader::translator_digest()).to_hex(),
            entry_code = %blake3::Hash::from_bytes(*blake3::hash(larp_shader::key_text(keyed_region(OWN_SOURCE)).as_bytes()).as_bytes()).to_hex(),
            "shader cache: the translator's identity in the key (LARP_CACHE_KEY_STABLE; translator = its sources' digest)"
        );
        on
    })
}

/// What `LARP_CACHE_KEY_STABLE`'s value `v` asks for; `None`: a value it does not take.
fn parse_stable(v: Option<&str>) -> Option<bool> {
    match v.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        None | Some("" | "1" | "on" | "true" | "yes") => Some(true),
        Some("0" | "off" | "false" | "no") => Some(false),
        Some(_) => None,
    }
}

/// The tag [`code_identity`] starts with.
const STABLE_TAG: &[u8] = b"LARP-CACHE-KEY-2 stable code identity v1";

/// The marks around the part of this file in the key, spelt in two pieces so that the
/// marks' own text here is not taken for them.
const KEYED_OPEN: &str = concat!("// CACHE-", "KEY{");
const KEYED_CLOSE: &str = concat!("// CACHE-", "KEY}");

/// The part of `own` between the marks, the marks' lines included; all of `own` when they
/// are not both there in order (more in the key, never less).
fn keyed_region(own: &str) -> &str {
    let Some(open) = own.find(KEYED_OPEN) else { return own };
    let Some(close) = own[open..].find(KEYED_CLOSE) else { return own };
    let end = open + close + KEYED_CLOSE.len();
    &own[open..end]
}

/// LARP-CACHE-KEY-2: the code in the key with `LARP_CACHE_KEY_STABLE` on: the translator's
/// digest (`larp_shader::translator_digest`: its sources, without carriage returns or the
/// modules only tests compile) and this file's part that makes, reads and writes an entry
/// ([`keyed_region`], as `larp_shader::key_text` takes it). Nothing of the executable:
/// a build that changed neither keeps every translation.
fn code_identity(translator: &[u8; 32], own: &str) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(STABLE_TAG);
    hash.update(translator);
    let entry = larp_shader::key_text(keyed_region(own));
    hash.update(&(entry.len() as u64).to_le_bytes());
    hash.update(entry.as_bytes());
    *hash.finalize().as_bytes()
}

/// The tag [`code_key_identity`] starts with.
const CODE_KEY_TAG: &[u8] = b"TRANSLATOR-2 key by code v1";

/// TRANSLATOR-2 (`LARP_CACHE_KEY_CODE`): [`code_identity`] by tokens
/// (`larp_shader::code_key`): of the translator and of this file's part in the key.
fn code_key_identity(translator: &[u8; 32], own: &str) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(CODE_KEY_TAG);
    hash.update(translator);
    hash.update(larp_shader::code_key::code_text(keyed_region(own)).as_bytes());
    *hash.finalize().as_bytes()
}

/// Once: that the keys follow the code, and which code this build's is.
fn code_key_line() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            translator = %blake3::Hash::from_bytes(*larp_shader::code_key::code_digest()).to_hex(),
            identity = %blake3::Hash::from_bytes(code_key_identity(larp_shader::code_key::code_digest(), OWN_SOURCE)).to_hex(),
            "shader cache (LARP_CACHE_KEY_CODE=1): kept translations are keyed by the translator's code, not its comments, \
             tests or unset switches"
        );
    });
}

/// STATICVIEW-1: once, at the start, with `LARP_STATIC_VIEW_PROMO` on, the proof that it is read.
fn static_views_line() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let form = larp_shader::emit::static_view_promo();
        if form != larp_shader::emit::STATIC_VIEWS_OFF {
            tracing::info!(
                form = if form == larp_shader::emit::STATIC_VIEWS_ALL { "all" } else { "gated (700 instructions, 12 views)" },
                "LARP_STATIC_VIEW_PROMO: on: compute programs' typed views loaded from one fixed table entry are declared \
                 as static views (one-view tables at the slot the stage's list holds), port of larp-more-better v0.8.0{}",
                larp_core::switch::default_note("LARP_STATIC_VIEW_PROMO")
            );
        }
    });
}

/// PERF-PORT-1: once, at the start, how the translations read table constant views:
/// `LARP_ROOT_VIEWS` (upstream PR #3458) and vfrcp's two forms on it, and a warning when one
/// of those is set without it (it then changes nothing, and is keyed as unset).
fn root_views_line() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let set = |name: &str| std::env::var(name).is_ok_and(|v| v.trim() == "1");
        let (cbv, buffers) = (set("LARP_DIRECT_CBV"), set("LARP_DIRECT_BUFFERS"));
        if larp_shader::emit::root_views() {
            tracing::info!(
                direct_cbv = larp_shader::emit::direct_cbv(),
                direct_buffers = larp_shader::emit::direct_buffers(),
                "LARP_ROOT_VIEWS=1: table constant views read at fixed offsets go through root views of their own (PR #3458); \
                 LARP_DIRECT_CBV as root CBVs (NVIDIA only), LARP_DIRECT_BUFFERS also buffer views"
            );
        } else if larp_shader::emit::direct_views() {
            // ROOT-VIEWS-FIX-1 (`LARP_DIRECT_ALONE=1`): the two forms without the root views.
            tracing::info!(
                direct_cbv = larp_shader::emit::direct_cbv(),
                direct_buffers = larp_shader::emit::direct_buffers(),
                "LARP_DIRECT_ALONE=1 without LARP_ROOT_VIEWS: LARP_DIRECT_CBV reads table constant views as root CBVs \
                 (NVIDIA only), LARP_DIRECT_BUFFERS table buffer views through root views of their own; \
                 every other view through the lists"
            );
        } else if larp_shader::emit::root_views_listed() {
            // ROOT-VIEWS-GATE (`LARP_ROOT_VIEWS_FOR`): root views for the listed programs only.
            tracing::info!(
                direct_cbv = larp_shader::emit::direct_cbv(),
                direct_buffers = larp_shader::emit::direct_buffers(),
                programs = %std::env::var("LARP_ROOT_VIEWS_FOR").unwrap_or_default(),
                "LARP_ROOT_VIEWS_FOR: table constant views read at fixed offsets go through root views of their own \
                 in the listed programs only; every other program as without LARP_ROOT_VIEWS"
            );
        } else if cbv || buffers {
            tracing::warn!(
                cbv,
                buffers,
                "LARP_DIRECT_CBV / LARP_DIRECT_BUFFERS are set but LARP_ROOT_VIEWS is not: they change nothing without it"
            );
        }
        // ROOT-VIEWS-FIX-1: the second part's switches, with what each does in this launch.
        if larp_shader::emit::direct_views() {
            tracing::info!(
                buffers_srv = larp_shader::emit::direct_cbv() && larp_shader::emit::direct_buffers() && larp_shader::emit::direct_buffers_srv(),
                buffers_host = crate::draw::direct_buffers_host(),
                srv_align = crate::draw::direct_srv_align(),
                card_constants_grow = crate::host::card_constants_grow(),
                "ROOT-VIEWS-FIX-1: LARP_DIRECT_BUFFERS_SRV (buffer views stay root SRVs beside root CBVs), \
                 LARP_DIRECT_BUFFERS_HOST (buffer views read their host copy), LARP_DIRECT_SRV_ALIGN (a root SRV's \
                 place in place: 16 or 4 bytes), LARP_CARD_CONSTANTS_GROW (a list's copies on the card never run out of room)"
            );
        }
    });
}

/// [`build`]'s hash; `per_program`: [`build_per_program`]'s. Without it, the bytes hashed
/// are those of the key before LARP-CACHE-KEY-1, in the same order.
fn build_hash(per_program: bool) -> [u8; 32] {
    build_hash_of(per_program, false)
}

/// [`build_hash`]; `rv_neutral`: without the root-view switches ([`RV_SWITCHES`]) and
/// ending with [`RV_TAG`] (COMPILE-SPEED-1, [`rv_neutral_build`]).
fn build_hash_of(per_program: bool, rv_neutral: bool) -> [u8; 32] {
    root_views_line();
    static_views_line();
    {
        let limit = larp_shader::emit::loop_limit();
        if limit != larp_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::info!(
                limit,
                "LARP_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut hash = blake3::Hasher::new();
        let by_code = larp_shader::code_key::code_key();
        if by_code {
            code_key_line();
            hash.update(&code_key_identity(larp_shader::code_key::code_digest(), OWN_SOURCE));
        } else if stable_key() {
            hash.update(&code_identity(larp_shader::translator_digest(), OWN_SOURCE));
        } else {
            // The sources as before (`emit/bitcode/legacy.rs`, now among the switched ones,
            // in its place at the end of the list's order is not kept: this formula's key
            // changed with this file anyway).
            let switched = larp_shader::switched_sources().iter().map(|s| s.2);
            for source in larp_shader::sources().iter().copied().chain(switched).chain([OWN_SOURCE]) {
                hash.update(&(source.len() as u64).to_le_bytes());
                hash.update(source.as_bytes());
            }
        }
        hash.update(&limit.to_le_bytes());
        // So are the view heap's null slot (it differs by host GPU) and the
        // null slot that ends the title's slots there (it follows from the
        // host's own regions, `descriptor/host.rs`): a translation cached
        // with another clamp must not be served.
        crate::descriptor::host::probe_view_limit();
        hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
        hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
        // And whether the host runs waves of 32 (wave64 programs are made
        // for them then): known once the host is made, as it is now.
        hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
        hash.update(&larp_shader::emit::host_float_bits().to_le_bytes());
        // And whether the host is NVIDIA's, whose graphics stages read user
        // data at rows the driver cannot know (`larp_shader::emit::USER_ZERO`).
        hash.update(&[u8::from(larp_shader::emit::host_nvidia())]);
        // So are the switches a translation reads: without them here a
        // run with a translator switch set is served the translations an
        // earlier run of the same executable cached with the switch unset.
        for name in larp_shader::SWITCHES {
            if per_program && larp_shader::emit::xcost::PER_PROGRAM.contains(name) {
                continue;
            }
            if rv_neutral && RV_SWITCHES.contains(name) {
                continue;
            }
            // a value that leaves every program's own translation as unset is keyed as unset
            // (`larp_shader::key_value`: LARP_MESH_REPACK's split forms; GPU-RECOMPILE-3 0b)
            let value = larp_shader::switch_key_value(name);
            // (TRANSLATOR-2: an unset switch is not in a key by code, so a switch the list
            // gains changes no key until it is set)
            if by_code && value.is_none() {
                continue;
            }
            hash.update(name.as_bytes());
            hash.update(b"=");
            if let Some(value) = value {
                hash.update(value.as_encoded_bytes());
            }
            hash.update(&[0]);
        }
        // And which clean-up passes ran over the translated code.
        hash.update(&[u8::from(larp_shader::emit::native_fp16_enabled())]);
        hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
        if per_program {
            hash.update(PER_PROGRAM_TAG);
        }
        if rv_neutral {
            hash.update(RV_TAG);
        }
        *hash.finalize().as_bytes()
    }
}

/// A program's digest of the switches decided per program: for each of `PER_PROGRAM`, its
/// name, whether it is in the key (`admitted`: the admission says it can change the program,
/// `None`: undecided, in), and then its value (`value`, as the identity takes a switch's).
fn program_switches(
    admitted: Option<&[bool]>,
    value: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(PER_PROGRAM_TAG);
    for (i, name) in larp_shader::emit::xcost::PER_PROGRAM.iter().enumerate() {
        let keyed = admitted.is_none_or(|a| a.get(i).copied().unwrap_or(true));
        hash.update(&(name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        hash.update(&[u8::from(keyed)]);
        if keyed {
            match value(name) {
                Some(v) => {
                    let v = v.as_encoded_bytes();
                    hash.update(&[1]);
                    hash.update(&(v.len() as u64).to_le_bytes());
                    hash.update(v);
                }
                None => {
                    hash.update(&[0]);
                }
            }
        }
    }
    *hash.finalize().as_bytes()
}

/// [`program_switches`] of `container` with this run's switches, counted by switch.
fn program_key(container: &[u8]) -> [u8; 32] {
    let admitted = larp_shader::emit::per_program_admissions(container);
    LOOKUPS.fetch_add(1, Ordering::Relaxed);
    for i in 0..larp_shader::emit::xcost::PER_PROGRAM.len() {
        match admitted.as_ref().map(|a| a[i]) {
            Some(true) => &KEYED_IN[i],
            Some(false) => &KEPT_OUT[i],
            None => &UNDECIDED[i],
        }
        .fetch_add(1, Ordering::Relaxed);
    }
    program_switches(admitted.as_ref().map(|a| &a[..]), larp_shader::switch_key_value)
}

// COMPILE-SPEED-1: `LARP_CACHE_KEY_RV` (launch, read once). Measured 12-12: rv-warm
// translated all 24,335 programs again (1,473 of its 2,338 worker thread-s) for a new
// setting of the root-view switches, and then found every pipeline's blob on disk: the
// translations came out as before. A program none of whose views the root-view switches
// could read directly (`larp_shader::emit::rv_free_end`: no candidate of any kind) is
// translated alike under every setting of them; its translation is also kept under a
// key without them ([`rv_neutral_build`]), and a run of another setting finds it there.
// Unset, empty, `0`, `off`: as before. `1`, `on`: that second key. `check`: and each entry
// found there translated again and compared (with the positive control of
// [`checked_entry`]).

/// The switches of `larp_shader::SWITCHES` that only choose which views are read
/// directly (`emit::lower`'s `Direct` places).
const RV_SWITCHES: [&str; 6] = [
    "LARP_ROOT_VIEWS",
    "LARP_DIRECT_CBV",
    "LARP_DIRECT_BUFFERS",
    "LARP_DIRECT_ALONE",
    "LARP_DIRECT_BUFFERS_SRV",
    "LARP_DIRECT_CBV_SHIFT",
];
/// The neutral key's tag (in its identity).
const RV_TAG: &[u8] = b"COMPILE-SPEED-1 rv-neutral key v1";

/// `LARP_CACHE_KEY_RV`'s modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RvKey {
    Off,
    On,
    Check,
}

fn parse_rv_key(v: Option<&str>) -> Option<RvKey> {
    match v.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        // Unset: on, the code's default since 21 Dec (proven in the n98-watch set).
        None => Some(RvKey::On),
        Some("" | "0" | "off" | "false" | "no") => Some(RvKey::Off),
        Some("1" | "on" | "true" | "yes") => Some(RvKey::On),
        Some("check") => Some(RvKey::Check),
        Some(_) => None,
    }
}

pub(crate) fn rv_key() -> RvKey {
    static MODE: OnceLock<RvKey> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var("LARP_CACHE_KEY_RV").ok();
        let mode = parse_rv_key(value.as_deref()).unwrap_or_else(|| {
            tracing::warn!(value = value.as_deref().unwrap_or(""), "LARP_CACHE_KEY_RV: not a value it takes (0, 1, check): off");
            RvKey::Off
        });
        if mode != RvKey::Off {
            tracing::info!(
                ?mode,
                switches = ?RV_SWITCHES,
                "shader cache (LARP_CACHE_KEY_RV, COMPILE-SPEED-1): a program with no view the root-view switches could read \
                 directly is also kept under a key without them"
            );
        }
        mode
    })
}

/// [`build`] (or [`build_per_program`]) without the root-view switches.
fn rv_neutral_build(per_program: bool) -> &'static [u8; 32] {
    static BUILD: [OnceLock<[u8; 32]>; 2] = [const { OnceLock::new() }; 2];
    BUILD[usize::from(per_program)].get_or_init(|| build_hash_of(per_program, true))
}

/// Found under the neutral key, kept there, translated and found not free, and with
/// `check` found and translated again, and those that differed.
static RV_HITS: AtomicU64 = AtomicU64::new(0);
static RV_KEPT: AtomicU64 = AtomicU64::new(0);
static RV_NOT_FREE: AtomicU64 = AtomicU64::new(0);
static RV_CHECKED: AtomicU64 = AtomicU64::new(0);
static RV_DIFFERED: AtomicU64 = AtomicU64::new(0);

/// The tally for the end-of-hold line; `None` with `LARP_CACHE_KEY_RV` off.
pub(crate) fn rv_report() -> Option<String> {
    let mode = rv_key();
    if mode == RvKey::Off {
        return None;
    }
    let mut out = format!(
        "mode={mode:?} found under the neutral key {}, translated and kept there too (no view to read directly) {}, translated with such a view (kept under the full key only) {}",
        RV_HITS.load(Ordering::Relaxed),
        RV_KEPT.load(Ordering::Relaxed),
        RV_NOT_FREE.load(Ordering::Relaxed)
    );
    if mode == RvKey::Check {
        out += &format!(
            "; check: {} translated again, {} differed, positive control fired {}",
            RV_CHECKED.load(Ordering::Relaxed),
            RV_DIFFERED.load(Ordering::Relaxed),
            CONTROL_FIRED.load(Ordering::Relaxed)
        );
    }
    Some(out)
}

// CACHE-KEY{ (LARP-CACHE-KEY-2: from here to the closing mark, the part of this file that
// makes, reads and writes an entry; with `LARP_CACHE_KEY_STABLE` on it is in every key,
// [`code_identity`], and the rest of the file is not.)

/// The translation of a console shader container, from the cache when
/// there is one; its colours rounded as `rounding` says ([`rounded`]).
pub(crate) fn host_shader(container: &[u8], rounding: ExportRounding) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate(c).map_err(|e| e.to_string());
    rounded(container, ["shader.dxil", "shader-round.dxil"], rounding, translate)
}

/// The translation of a console shader container with every table constant
/// view read through the lists (`larp_shader::emit::translate_with_lists`),
/// for a program with a replacement (`crate::shader_replace`), whose code
/// reads them so: an entry of its own, beside the program's translation.
pub(crate) fn host_shader_with_lists(container: &[u8], rounding: ExportRounding) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate_with_lists(c).map_err(|e| e.to_string());
    rounded(container, ["shader-lists.dxil", "shader-lists-round.dxil"], rounding, translate)
}

/// The quad mask variant of a pixel program's translation
/// (`larp_shader::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
pub(crate) fn host_shader_quad_masked(container: &[u8], rounding: ExportRounding) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate_quad_masked(c).map_err(|e| e.to_string());
    rounded(container, ["shader-quad-mask.dxil", "shader-quad-mask-round.dxil"], rounding, translate)
}

/// [`translation`] with the colours of the targets `rounding` names rounded
/// (`LARP_EXPORT_HALF`, `larp_shader::emit::ports::with_export_rounding`): an entry of its own,
/// the second of `ids`, its key the program's with the rounding in it. With no target named,
/// the first: the entry and the key as ever.
fn rounded(
    container: &[u8],
    ids: [&'static str; 2],
    rounding: ExportRounding,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    if rounding.is_none() {
        return translation(container, ids[0], translate);
    }
    let translate = |c: &[u8]| larp_shader::emit::ports::with_export_rounding(rounding, || translate(c));
    let Some(cache) = CACHE.get() else { return translate(container) };
    let per = key_mode() != KeyMode::Global;
    let program = per.then(|| program_key(container));
    cached(
        cache,
        ids[1],
        if per { build_per_program() } else { build() },
        larp_shader::emit::host_uses_wave32(),
        larp_shader::emit::differs_by_diagnostics(container),
        &larp_shader::emit::rules_for(container),
        Some(&rounding_digest(program.as_ref(), rounding)),
        false,
        container,
        translate,
    )
}

/// What the key of a [`rounded`] entry has in the place of the program's own part `program`.
fn rounding_digest(program: Option<&[u8; 32]>, rounding: ExportRounding) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(b"LARP_EXPORT_HALF v1");
    hash.update(program.map_or(&[], |p| &p[..]));
    hash.update(&[rounding.cut, rounding.half]);
    *hash.finalize().as_bytes()
}

/// The specialization variant of a program's translation
/// (`larp_shader::emit::translate_spec`, DC-SPEC-1): an entry of its own beside
/// the program's translation, keyed by the folded facts' digest. `facts` are
/// the `(index, value)` user-data dwords proved invariant for the pipeline and
/// binding; two invariant sets of one container are two entries, and neither
/// is the general translation's entry (a different converter `id` and a
/// different key). The general translation's key is untouched, so a run with
/// `LARP_SPEC` set keeps every general translation it cached without it.
pub(crate) fn host_shader_spec(container: &[u8], facts: &[(u32, u32)]) -> Result<HostShader, String> {
    let digest = spec_facts_digest(facts);
    let translate = |c: &[u8]| larp_shader::emit::translate_spec(c, facts).map_err(|e| e.to_string());
    let Some(cache) = CACHE.get() else { return translate(container) };
    cached(
        cache,
        "shader-spec.dxil",
        build(),
        larp_shader::emit::host_uses_wave32(),
        larp_shader::emit::differs_by_diagnostics(container),
        &larp_shader::emit::rules_for(container),
        Some(&digest),
        false,
        container,
        translate,
    )
}

/// The digest of a `LARP_MESH_REPACK` form's entries: its tag and `emit/mesh_repack.rs`
/// (`larp_shader::repack_form_source`, as the key takes text), which those forms run and which
/// the translator's digest leaves out under them (GPU-RECOMPILE-3 priority 0b).
fn form_digest(tag: &str) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(tag.as_bytes());
    let source = larp_shader::key_text(larp_shader::repack_form_source());
    hash.update(&(source.len() as u64).to_le_bytes());
    hash.update(source.as_bytes());
    *hash.finalize().as_bytes()
}

/// The per-draw 64/64 variant of a mesh program's translation (`LARP_MESH_REPACK=variant`,
/// GPU-RECOMPILE-2; `larp_shader::emit::translate_decl64`): an entry of its own beside the
/// program's translation (its own file name and digest), so the general entry is untouched.
pub(crate) fn host_shader_decl64(container: &[u8]) -> Result<HostShader, String> {
    let digest = form_digest("larp-mesh-repack-variant-decl64");
    let translate = |c: &[u8]| larp_shader::emit::translate_decl64(c).map_err(|e| e.to_string());
    let Some(cache) = CACHE.get() else { return translate(container) };
    cached(
        cache,
        "shader-ms64.dxil",
        build(),
        larp_shader::emit::host_uses_wave32(),
        larp_shader::emit::differs_by_diagnostics(container),
        &larp_shader::emit::rules_for(container),
        Some(&digest),
        false,
        container,
        translate,
    )
}

/// The split form of a mesh program's translation (`LARP_MESH_REPACK=split|split-loop`,
/// GPU-RECOMPILE-3 route 1; `larp_shader::emit::translate_split64`): an entry of its own beside
/// the program's translation, one per form, so the general entry is untouched.
/// `d` > 0: the instance-packed form (`larp_shader::emit::translate_split64_shift`).
pub(crate) fn host_shader_split64(container: &[u8], loop_passes: bool, d: u32) -> Result<HostShader, String> {
    let tag = format!("larp-mesh-repack-split64{}-d{d}", if loop_passes { "-loop" } else { "" });
    let file: &'static str = match (loop_passes, d) {
        (_, crate::mesh_repack::LOOP_D) => "shader-ms-loop.dxil",
        (false, 0) => "shader-ms-split.dxil",
        (true, 0) => "shader-ms-splitl.dxil",
        (false, crate::mesh_repack::WAVE_D) => "shader-ms-splitw.dxil",
        (true, crate::mesh_repack::WAVE_D) => "shader-ms-splitlw.dxil",
        (false, 1) => "shader-ms-splitd1.dxil",
        (true, 1) => "shader-ms-splitld1.dxil",
        (false, _) => "shader-ms-splitd2.dxil",
        (true, _) => "shader-ms-splitld2.dxil",
    };
    let digest = form_digest(&tag);
    let translate = |c: &[u8]| {
        if d == crate::mesh_repack::LOOP_D {
            // route 2 alone: the program's own form, the mesh loop forced
            larp_shader::emit::translate_mesh_loop(c, false)
        } else if d == crate::mesh_repack::WAVE_D {
            // the wave split does not loop (`translate_split64_wave`)
            larp_shader::emit::translate_split64_wave(c)
        } else if d == 0 {
            larp_shader::emit::translate_split64(c, loop_passes)
        } else {
            larp_shader::emit::translate_split64_shift(c, loop_passes, d)
        }
            .map_err(|e| e.to_string())
    };
    let Some(cache) = CACHE.get() else { return translate(container) };
    cached(
        cache,
        file,
        build(),
        larp_shader::emit::host_uses_wave32(),
        larp_shader::emit::differs_by_diagnostics(container),
        &larp_shader::emit::rules_for(container),
        Some(&digest),
        false,
        container,
        translate,
    )
}

/// The digest of a specialization variant's folded facts: a tag, the count,
/// then each `(index, value)` in order, so two invariant sets of one container
/// never share an entry and an empty set is its own (the general translation).
pub(crate) fn spec_facts_digest(facts: &[(u32, u32)]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"LARP-SPEC-1 facts v1");
    h.update(&(facts.len() as u64).to_le_bytes());
    for &(i, v) in facts {
        h.update(&i.to_le_bytes());
        h.update(&v.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

fn translation(
    container: &[u8],
    id: &'static str,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let Some(cache) = CACHE.get() else { return translate(container) };
    let mode = key_mode();
    let rv = rv_key();
    if rv != RvKey::Off {
        return translation_rv(cache, mode, rv, container, id, translate);
    }
    if mode == KeyMode::Global {
        return cached(
            cache,
            id,
            build(),
            larp_shader::emit::host_uses_wave32(),
            larp_shader::emit::differs_by_diagnostics(container),
            &larp_shader::emit::rules_for(container),
            None,
            false,
            container,
            translate,
        );
    }
    cached(
        cache,
        id,
        build_per_program(),
        larp_shader::emit::host_uses_wave32(),
        larp_shader::emit::differs_by_diagnostics(container),
        &larp_shader::emit::rules_for(container),
        Some(&program_key(container)),
        mode == KeyMode::Check,
        container,
        translate,
    )
}

/// COMPILE-SPEED-1 (`LARP_CACHE_KEY_RV`): [`translation`] looking first under the key
/// without the root-view switches, and keeping there a translation whose programs had no
/// view to read directly (`larp_shader::emit::rv_free_end`).
fn translation_rv(
    cache: &Cache,
    mode: KeyMode,
    rv: RvKey,
    container: &[u8],
    id: &'static str,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let per = mode != KeyMode::Global;
    let program = per.then(|| program_key(container));
    rv_cached(
        cache,
        id,
        if per { build_per_program() } else { build() },
        rv_neutral_build(per),
        larp_shader::emit::host_uses_wave32(),
        larp_shader::emit::differs_by_diagnostics(container),
        &larp_shader::emit::rules_for(container),
        program.as_ref(),
        mode == KeyMode::Check,
        rv,
        container,
        translate,
    )
}

/// [`translation_rv`] with its key's parts: `full` the build of the key as it is
/// ([`cached`]), `neutral` the same without the root-view switches.
#[allow(clippy::too_many_arguments)]
fn rv_cached(
    cache: &Cache,
    id: &'static str,
    full: &[u8; 32],
    neutral: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    program: Option<&[u8; 32]>,
    check: bool,
    rv: RvKey,
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let neutral_input = [
        &neutral[..],
        &[u8::from(wave32)],
        &[u8::from(diagnostics)],
        &rules[..],
        program.map_or(&[][..], |p| &p[..]),
        container,
    ]
    .concat();
    let look = Kept { id, bytes: Vec::new() };
    if let Some(bytes) = cache.find(&look, &neutral_input)
        && let Some(shader) = decode(&bytes)
    {
        HITS.fetch_add(1, Ordering::Relaxed);
        RV_HITS.fetch_add(1, Ordering::Relaxed);
        if rv == RvKey::Check {
            let fresh = translate(container)?;
            RV_CHECKED.fetch_add(1, Ordering::Relaxed);
            if !checked_entry(&encode(&fresh), &bytes, &cache.entry(&look, &neutral_input)) {
                RV_DIFFERED.fetch_add(1, Ordering::Relaxed);
                return Ok(fresh);
            }
        }
        return Ok(shader);
    }
    // 0: not translated here (found under the full key), 1: free, 2: not free.
    let state = std::sync::atomic::AtomicU8::new(0);
    let shader = cached(
        cache,
        id,
        full,
        wave32,
        diagnostics,
        rules,
        program,
        check,
        container,
        |c: &[u8]| {
            larp_shader::emit::rv_free_begin();
            let made = translate(c);
            let free = larp_shader::emit::rv_free_end() == Some(true);
            state.store(if free { 1 } else { 2 }, Ordering::Relaxed);
            made
        },
    )?;
    match state.load(Ordering::Relaxed) {
        1 => {
            let kept = Kept { id, bytes: encode(&shader) };
            match cache.output(&kept, &neutral_input) {
                Ok(_) => RV_KEPT.fetch_add(1, Ordering::Relaxed),
                Err(e) => {
                    tracing::debug!(error = %e, "shader cache (LARP_CACHE_KEY_RV): the neutral entry was not written");
                    0
                }
            };
        }
        2 => {
            RV_NOT_FREE.fetch_add(1, Ordering::Relaxed);
        }
        _ => {}
    }
    Ok(shader)
}

/// The neutral key's converter ([`translation_rv`]): writes the encoded translation it
/// holds. Its own version, so never an entry of [`Translate`]'s.
struct Kept {
    id: &'static str,
    bytes: Vec<u8>,
}

/// The neutral key's converter version (COMPILE-SPEED-1).
const VERSION_RV: u32 = 4;

impl Converter for Kept {
    fn id(&self) -> &'static str {
        self.id
    }
    fn version(&self) -> u32 {
        VERSION_RV
    }
    fn convert(&self, _input: &[u8]) -> anyhow::Result<Vec<u8>> {
        Ok(self.bytes.clone())
    }
}

/// The cache entry's converter: the build, host wave mode, diagnostics mark,
/// rules and container in ([`KEYED`] bytes before the container), the encoded
/// translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    /// The converter's name: the translation or its quad mask variant.
    id: &'static str,
    translate: F,
    ran: AtomicBool,
    /// The key's bytes before the container: [`KEYED`], and 32 more with a per-program key.
    keyed: usize,
    /// The converter's version: [`VERSION`], or [`VERSION_PER_PROGRAM`].
    version: u32,
}

/// The converter's version of the key as before (version 1 did not distinguish
/// translations made for 32-lane hosts).
const VERSION: u32 = 2;
/// The converter's version of the per-program key (LARP-CACHE-KEY-1): its input holds the
/// program's switch digest before the container. Never the same entry as [`VERSION`]'s.
const VERSION_PER_PROGRAM: u32 = 3;

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        self.id
    }
    fn version(&self) -> u32 {
        self.version
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[self.keyed..]).map_err(anyhow::Error::msg)?;
        let _zone = larp_tracy::zone!("shader cache: encode");
        Ok(encode(&shader))
    }
}

/// The key's bytes before the container: the build, the host wave mode, the
/// diagnostics mark and the rules.
const KEYED: usize = 32 + 1 + 1 + 32;

/// `diagnostics`: whether this build's translation of the container is one a
/// build without the diagnostics feature does not make
/// (`larp_shader::emit::differs_by_diagnostics`). Only those entries are
/// kept apart: every other translation is the same in both builds, which
/// share them. `rules`: the digest of the rules by hash that apply to the
/// container's program (`larp_shader::emit::rules_for`). `program`: the
/// per-program key's switch digest ([`program_switches`], with
/// [`build_per_program`] as `build`), `None` for the key as before. `check`: an
/// entry found is translated again and compared ([`checked_entry`]).
#[allow(clippy::too_many_arguments)]
fn cached(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    program: Option<&[u8; 32]>,
    check: bool,
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let program: &[u8] = program.map_or(&[], |p| &p[..]);
    let input = [&build[..], &[u8::from(wave32)], &[u8::from(diagnostics)], &rules[..], program, container].concat();
    let keyed = KEYED + program.len();
    debug_assert_eq!(input.len(), keyed + container.len());
    let converter = Translate {
        id,
        translate,
        ran: AtomicBool::new(false),
        keyed,
        version: if program.is_empty() { VERSION } else { VERSION_PER_PROGRAM },
    };
    for _ in 0..2 {
        let (bytes, how) = cache.output(&converter, &input).map_err(|e| format!("{e:#}"))?;
        let counter = match how {
            Some(larp_pipeline::Shared::Same) => Some(&SAME),
            Some(larp_pipeline::Shared::New) => Some(&WRITTEN),
            Some(larp_pipeline::Shared::Found) | None => None,
        };
        if let Some(counter) = counter {
            counter.fetch_add(1, Ordering::Relaxed);
        }
        let path = cache.entry(&converter, &input);
        let read = {
            let _zone = larp_tracy::zone!("shader cache: read");
            bytes.as_deref().and_then(decode)
        };
        if let Some(shader) = read {
            let ran = converter.ran.load(Ordering::Relaxed);
            let (counter, what) = if ran {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(path = %path.display(), "shader cache: {what}");
            if check && !ran {
                let fresh = (converter.translate)(container)?;
                let cached_bytes = bytes.unwrap_or_default();
                if !checked_entry(&encode(&fresh), &cached_bytes, &path) {
                    return Ok(fresh);
                }
            }
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "shader cache: entry unreadable, translated again");
        cache.forget(&converter, &input);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

/// `check`: whether `fresh` (this run's translation of an entry found, encoded) is the
/// entry's `cached` bytes; a mismatch is counted and said. The first comparison of the
/// process is also made against the entry with its last byte changed, which must count as
/// a mismatch ([`CONTROL_FIRED`]): the comparison is shown to run and to see a difference.
fn checked_entry(fresh: &[u8], cached: &[u8], path: &std::path::Path) -> bool {
    if !CONTROL_RAN.swap(true, Ordering::Relaxed) {
        let mut planted = cached.to_vec();
        match planted.last_mut() {
            Some(b) => *b ^= 0x01,
            None => planted.push(0),
        }
        if !same_bytes(fresh, &planted) {
            CONTROL_FIRED.fetch_add(1, Ordering::Relaxed);
        }
    }
    CHECKED.fetch_add(1, Ordering::Relaxed);
    if same_bytes(fresh, cached) {
        return true;
    }
    let n = MISMATCHED.fetch_add(1, Ordering::Relaxed);
    if n < 16 {
        tracing::warn!(
            path = %path.display(),
            fresh = fresh.len(),
            cached = cached.len(),
            "shader cache check: an entry found differs from this run's translation (LARP_CACHE_KEY_PER_SHADER=check), the translation is used"
        );
    }
    false
}

fn same_bytes(a: &[u8], b: &[u8]) -> bool {
    a == b
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    // PERF-PORT-1 (`LARP_ROOT_VIEWS`): only a translation with root views of table constant
    // views writes their list, so every other entry's bytes are as before the port.
    // STATICVIEW-1 (`LARP_STATIC_VIEW_PROMO`): a translation with static views writes the count of
    // its root views (none among them too) and then its static views: every other entry's bytes
    // are as before the port.
    if !s.direct_constants.is_empty() || !s.static_views.is_empty() {
        word(&mut out, s.direct_constants.len() as u32);
    }
    for d in &s.direct_constants {
        for value in [u32::from(d.root_slot), u32::from(d.table_param), d.entry, d.end] {
            word(&mut out, value);
        }
    }
    if !s.static_views.is_empty() {
        word(&mut out, s.static_views.len() as u32);
    }
    for v in &s.static_views {
        for value in [v.reg, u8::from(v.uav), v.table_param, v.shape, v.comp_ty, v.comp_count] {
            word(&mut out, u32::from(value));
        }
        word(&mut out, v.entry);
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    // (none written: no root views, an entry as before PERF-PORT-1; a list of none is written only
    // before static views, STATICVIEW-1)
    let wrote = !r.0.is_empty();
    let n = if wrote { r.word()? as usize } else { 0 };
    let mut direct_constants = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        direct_constants.push(DirectConstant {
            root_slot: u8::try_from(r.word()?).ok().filter(|&s| larp_shader::emit::is_direct_constant_slot(s))?,
            table_param: u8::try_from(r.word()?).ok()?,
            entry: r.word()?,
            // (The host keeps that many bytes readable: none read is no entry's.)
            end: r.word().filter(|end| (1..=1 << 16).contains(end))?,
        });
    }
    let m = if r.0.is_empty() { 0 } else { r.word().filter(|&m| m > 0)? as usize };
    if wrote && n == 0 && m == 0 {
        return None;
    }
    let mut static_views = Vec::with_capacity(m.min(64));
    for _ in 0..m {
        let mut byte = || r.word().and_then(|w| u8::try_from(w).ok());
        let (reg, uav, table_param, shape, comp_ty, comp_count) = (byte()?, byte()?, byte()?, byte()?, byte()?, byte()?);
        let uav = match uav {
            0 => false,
            1 => true,
            _ => return None,
        };
        let v = larp_shader::emit::StaticView { reg, uav, table_param, entry: r.word()?, shape, comp_ty, comp_count };
        // (only the forms a translation gives one: a typed view's, below the caps)
        let typed = matches!(v.shape, 1 | 2 | 4 | 5 | 6 | 7 | 9 | 10) && matches!(v.comp_ty, 4 | 5 | 9) && (1..=4).contains(&v.comp_count);
        if !typed || v.reg >= if uav { 16 } else { 32 } {
            return None;
        }
        static_views.push(v);
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        half_views,
        half_accesses,
        lds_meetings,
        constant_reads,
        slot_views,
        direct_constants,
        static_views,
    })
}

// CACHE-KEY} (the end of the part in the key)

/// A translation as its entry holds it, for `crate::formalt`'s files and comparisons.
pub(crate) fn to_bytes(s: &HostShader) -> Vec<u8> {
    encode(s)
}

/// [`to_bytes`] read back.
pub(crate) fn from_bytes(bytes: &[u8]) -> Option<HostShader> {
    decode(bytes)
}

/// The host code (DXIL) in an entry's bytes, without reading the rest of it (FIRSTDRAW-1,
/// `crate::pipeline`'s `code`): [`encode`] writes the magic, the stage, then the code behind its length.
pub(crate) fn code_in_entry(bytes: &[u8]) -> Option<&[u8]> {
    let rest = bytes.strip_prefix(&MAGIC[..])?.get(4..)?;
    let (len, rest) = rest.split_first_chunk::<4>()?;
    rest.get(..u32::from_le_bytes(*len) as usize)
}

/// The forms of a program's translation a pipeline asks for at a start.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Form {
    /// [`host_shader`].
    Plain,
    /// [`host_shader_with_lists`].
    Lists,
    /// [`host_shader_quad_masked`].
    Quad,
}

/// The digest of the entry of a container's `form`, found or made as a pipeline asks for it.
pub(crate) fn entry_digest(container: &[u8], form: Form, rounding: ExportRounding) -> Result<String, String> {
    match form {
        Form::Plain => host_shader(container, rounding),
        Form::Lists => host_shader_with_lists(container, rounding),
        Form::Quad => host_shader_quad_masked(container, rounding),
    }
    .map(|s| blake3::hash(&encode(&s)).to_hex().to_string())
}

/// The identity in this process's keys (the translator, the card's facts, the switches), as
/// [`build`] says it in the log: two processes with the same one find each other's entries.
pub(crate) fn key_identity() -> String {
    let id = if key_mode() == KeyMode::Global { build() } else { build_per_program() };
    blake3::Hash::from_bytes(*id).to_hex().to_string()
}

/// FIRSTDRAW-1: the code read out of an entry is the code the whole entry decodes to; bytes that
/// are cut short or are no entry give none.
#[test]
fn an_entrys_code_is_read_without_the_rest() {
    let shader = HostShader { dxil: vec![7, 8, 9, 10, 11], ..larp_shader::emit::host::stub_ps() };
    let entry = encode(&shader);
    assert_eq!(code_in_entry(&entry), Some(&shader.dxil[..]));
    assert_eq!(code_in_entry(&entry), decode(&entry).map(|s| s.dxil).as_deref());
    assert_eq!(code_in_entry(&entry[..14]), None, "cut short in the code");
    assert_eq!(code_in_entry(&entry[..10]), None, "cut short in the length");
    assert_eq!(code_in_entry(b"not an entry at all"), None);
    assert_eq!(code_in_entry(b""), None);
}

/// The key of a rounded entry follows the program's own part and each kind of rounding.
#[test]
fn a_rounding_has_a_key_of_its_own() {
    let of = |program: Option<[u8; 32]>, cut, half| rounding_digest(program.as_ref(), ExportRounding { cut, half });
    let all = [of(None, 1, 0), of(None, 0, 1), of(None, 2, 0), of(Some([1; 32]), 1, 0), of(Some([2; 32]), 1, 0)];
    for (i, a) in all.iter().enumerate() {
        assert!(all[i + 1..].iter().all(|b| a != b), "{i}");
    }
    assert_eq!(all[0], of(None, 1, 0));
}

/// An entry of a translation with root SRVs of table constant views reads
/// back as it was written, and one cut short or with a slot that is not one
/// of theirs does not.
#[test]
fn direct_constants_read_back_as_written() {
    use larp_shader::emit::SLOT_DIRECT_BASE;
    let mut s = larp_shader::emit::host::stub_ps();
    s.root_srvs = vec![SLOT_DIRECT_BASE, SLOT_DIRECT_BASE + 1];
    s.direct_constants = vec![
        DirectConstant { root_slot: SLOT_DIRECT_BASE, table_param: 3, entry: 7, end: 64 },
        DirectConstant { root_slot: SLOT_DIRECT_BASE + 1, table_param: 0, entry: 0, end: 1 << 16 },
    ];
    let bytes = encode(&s);
    assert_eq!(decode(&bytes), Some(s.clone()));
    assert_eq!(decode(&bytes[..bytes.len() - 4]), None);
    let mut other = s.clone();
    other.direct_constants[0].root_slot = larp_shader::emit::SLOT_TABLES;
    assert_eq!(decode(&encode(&other)), None);
    s.direct_constants.clear();
    assert_ne!(encode(&s), bytes);
}

/// PERF-PORT-1: a translation without root views of table constant views (every one with
/// `LARP_ROOT_VIEWS` off) is encoded as before the port: no list of them at the end (the bytes
/// end with the slot views), and such bytes read back; one with a view writes its count and
/// its four words. A list of none written by hand is refused (never written).
#[test]
fn an_entry_without_root_views_is_encoded_as_before() {
    use larp_shader::emit::SLOT_DIRECT_BASE;
    let mut s = larp_shader::emit::host::stub_ps();
    s.slot_views = vec![(3, 9)];
    let before = encode(&s);
    assert_eq!(&before[before.len() - 8..], &[3, 0, 0, 0, 9, 0, 0, 0], "the slot views end the entry");
    assert_eq!(decode(&before), Some(s.clone()));
    let mut with = s.clone();
    with.root_srvs.push(SLOT_DIRECT_BASE);
    with.direct_constants = vec![DirectConstant { root_slot: SLOT_DIRECT_BASE, table_param: 1, entry: 2, end: 48 }];
    let on = encode(&with);
    assert_eq!(decode(&on), Some(with));
    let mut none = before.clone();
    none.extend(0u32.to_le_bytes());
    assert_eq!(decode(&none), None, "a list of no root views is never written");
}

/// STATICVIEW-1: an entry with static views reads back as written (with root views and
/// without: then a count of none comes first); an entry without them is encoded as before
/// (the PERF-PORT-1 test above), and a view in a form a translation never gives is refused.
#[test]
fn static_views_read_back_as_written() {
    use larp_shader::emit::{SLOT_DIRECT_BASE, StaticView};
    let mut s = larp_shader::emit::host::stub_ps();
    s.slot_views = vec![(3, 9)];
    let before = encode(&s);
    let views = vec![
        StaticView { reg: 0, uav: false, table_param: 2, entry: 5, shape: 2, comp_ty: 9, comp_count: 4 },
        StaticView { reg: 0, uav: true, table_param: 2, entry: 9, shape: 7, comp_ty: 5, comp_count: 1 },
    ];
    let mut with = s.clone();
    with.static_views = views.clone();
    let on = encode(&with);
    assert_eq!(&on[..before.len()], &before[..], "the entry as before, then its views");
    assert_eq!(&on[before.len()..before.len() + 8], &[0, 0, 0, 0, 2, 0, 0, 0], "no root views, two static views");
    assert_eq!(decode(&on), Some(with.clone()));
    assert_eq!(decode(&on[..on.len() - 4]), None);
    let mut both = with.clone();
    both.root_srvs.push(SLOT_DIRECT_BASE);
    both.direct_constants = vec![DirectConstant { root_slot: SLOT_DIRECT_BASE, table_param: 1, entry: 2, end: 48 }];
    assert_eq!(decode(&encode(&both)), Some(both.clone()));
    for bad in [
        StaticView { shape: 11, ..views[0] },
        StaticView { comp_ty: 7, ..views[0] },
        StaticView { comp_count: 0, ..views[0] },
        StaticView { reg: 16, ..views[1] },
        StaticView { reg: 32, ..views[0] },
    ] {
        let mut other = with.clone();
        other.static_views = vec![bad];
        assert_eq!(decode(&encode(&other)), None, "{bad:?}");
    }
    // (a count of no static views is never written)
    let mut none = before.clone();
    none.extend(0u32.to_le_bytes());
    none.extend(0u32.to_le_bytes());
    assert_eq!(decode(&none), None);
}

#[cfg(test)]
#[path = "../../larp-shader/tests/page_boundaries/dispatch.rs"]
pub(crate) mod page_boundary;

#[cfg(test)]
#[test]
#[ignore = "requires D3D12 with shader model 6.6"]
fn page_boundary_shader_cache_replays_dispatch() {
    use larp_shader::emit::{self, host::Host};

    let host = Host::new().expect("D3D12 host");
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-shader-boundary-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).expect("create empty shader cache");
    let lookup = |cache: &Cache, container: &[u8], translate: fn(&[u8]) -> Result<HostShader, String>| {
        let build = build();
        cached(
            cache,
            "shader.dxil",
            build,
            emit::host_uses_wave32(),
            emit::differs_by_diagnostics(container),
            &emit::rules_for(container),
            None,
            false,
            container,
            translate,
        )
        .expect("load shader translation")
    };

    let before = counts();
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |bytes| emit::translate(bytes).map_err(|e| e.to_string()))
    });
    assert_eq!(counts(), (before.0, before.1 + 1), "cold dispatch must translate");

    let cache = Cache::open(&dir).expect("reopen populated shader cache");
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |_| panic!("disk cache did not serve the translation"))
    });
    assert_eq!(counts(), (before.0 + 1, before.1 + 1), "warm dispatch must load from disk");
    std::fs::remove_dir_all(dir).expect("remove test shader cache");
}

#[cfg(test)]
#[test]
fn scoped_rules_invalidation_preserves_unaffected_cache_entries() {
    use std::sync::atomic::AtomicUsize;

    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-shader-scoped-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).expect("open scoped cache");

    let stub = |tag: u8| -> HostShader {
        HostShader {
            direct_constants: Vec::new(),
            static_views: Vec::new(),
            stage: HwStage::Cs,
            dxil: vec![0x44, 0x58, 0x42, 0x43, tag],
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0, 0],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        }
    };

    let build_digest = [0xAAu8; 32];
    let containers: [&[u8]; 4] = [
        b"bucket-rayquery",
        b"bucket-alike",
        b"bucket-own-bits",
        b"bucket-plain",
    ];
    let base_rules: [[u8; 32]; 4] = [[1u8; 32], [2u8; 32], [3u8; 32], [0u8; 32]];

    let run_pass = |rules: &[[u8; 32]; 4]| -> usize {
        let misses = AtomicUsize::new(0);
        for (i, &c) in containers.iter().enumerate() {
            let tag = i as u8;
            let got = cached(&cache, "shader.dxil", &build_digest, true, false, &rules[i], None, false, c, |_| {
                misses.fetch_add(1, Ordering::Relaxed);
                Ok(stub(tag))
            })
            .expect("cached lookup");
            assert_eq!(got.dxil, vec![0x44, 0x58, 0x42, 0x43, tag]);
        }
        misses.load(Ordering::Relaxed)
    };

    // Cold pass: all 4 entries miss.
    assert_eq!(run_pass(&base_rules), 4);
    // Warm pass: all 4 hit on disk.
    assert_eq!(run_pass(&base_rules), 0);

    // Independent change in each scoped bucket invalidates only that 1 entry; 3 remain warm.
    for bucket in 0..3 {
        let mut mutated = base_rules;
        mutated[bucket][0] ^= 0xFF;
        assert_eq!(run_pass(&mutated), 1, "bucket {bucket} flip must miss exactly 1 entry");
        // Immediate replay with the mutated rules is 100% warm again.
        assert_eq!(run_pass(&mutated), 0);
    }

    // Aux-only edit leaves both `build_digest` and `rules` unchanged: 0 misses.
    assert_eq!(run_pass(&base_rules), 0);
    std::fs::remove_dir_all(dir).expect("remove test scoped cache");
}

/// LARP-CACHE-KEY-1: the per-program key, its versioning and its check, on a cache in a
/// temporary folder with translations made up by the test (no device, no title).
#[cfg(test)]
mod key_tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;

    fn shader(dxil: Vec<u8>) -> HostShader {
        HostShader {
            direct_constants: Vec::new(),
            static_views: Vec::new(),
            stage: HwStage::Ms,
            dxil,
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        }
    }

    fn temp_cache(tag: &str) -> (Cache, PathBuf) {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-cache-key-{tag}-{}-{unique}", std::process::id()));
        (Cache::open(&dir).expect("temporary cache"), dir)
    }

    const BUILD: [u8; 32] = [7; 32];
    const RULES: [u8; 32] = [9; 32];

    #[test]
    fn key_mode_parses() {
        for v in [None, Some(""), Some("0"), Some("off"), Some(" no ")] {
            assert_eq!(parse_key_mode(v), Some(KeyMode::Global), "{v:?}");
        }
        for v in [Some("1"), Some("on"), Some("TRUE")] {
            assert_eq!(parse_key_mode(v), Some(KeyMode::PerProgram), "{v:?}");
        }
        assert_eq!(parse_key_mode(Some("check")), Some(KeyMode::Check));
        assert_eq!(parse_key_mode(Some("2")), None);
    }

    /// A switch the admission leaves out does not change a program's digest, whatever its
    /// value; one it keeps in (or cannot decide) does.
    #[test]
    fn program_digest_takes_a_switch_only_where_admitted() {
        let unset = |_: &str| None;
        let set = |_: &str| Some(std::ffi::OsString::from("1"));
        let zero = |_: &str| Some(std::ffi::OsString::from("0"));
        let out = [false; larp_shader::emit::xcost::PER_PROGRAM.len()];
        let inn = [true; larp_shader::emit::xcost::PER_PROGRAM.len()];
        assert_eq!(program_switches(Some(&out), unset), program_switches(Some(&out), set));
        assert_ne!(program_switches(Some(&inn), unset), program_switches(Some(&inn), set));
        assert_ne!(program_switches(Some(&inn), zero), program_switches(Some(&inn), set));
        assert_ne!(program_switches(None, unset), program_switches(None, set), "undecided must stay in the key");
        assert_eq!(program_switches(None, set), program_switches(Some(&inn), set));
        assert_ne!(program_switches(Some(&out), set), program_switches(Some(&inn), set));
    }

    /// GPU-RECOMPILE-3 priority 0b: `LARP_MESH_REPACK=split|split-loop|census|variant` leave a
    /// program's per-program key as unset does (they change no program's own translation),
    /// `on` changes it (the must-fail twin); the split forms' own entries key on their tag and
    /// on `emit/mesh_repack.rs` (planted without the source, the digest differs).
    #[test]
    fn repack_split_keeps_every_programs_key_and_keys_its_own_forms() {
        let inn = vec![true; larp_shader::emit::xcost::PER_PROGRAM.len()];
        let with = |v: Option<&'static str>| {
            program_switches(Some(&inn), move |name| {
                larp_shader::key_value(name, if name == "LARP_MESH_REPACK" { v.map(std::ffi::OsString::from) } else { None })
            })
        };
        let off = with(None);
        for v in ["split", "split-loop", "census", "variant"] {
            assert_eq!(with(Some(v)), off, "{v} changed a program's key");
        }
        assert_ne!(with(Some("on")), off, "must fail: `on` lowers mesh programs in place");
        let tags = ["larp-mesh-repack-split64-d0", "larp-mesh-repack-split64-loop-d0", "larp-mesh-repack-split64-d9", "larp-mesh-repack-variant-decl64"];
        let digests: Vec<[u8; 32]> = tags.iter().map(|t| form_digest(t)).collect();
        for (i, d) in digests.iter().enumerate() {
            assert_ne!(*d, *blake3::hash(tags[i].as_bytes()).as_bytes(), "{}: the form's digest leaves emit/mesh_repack.rs out", tags[i]);
            for e in &digests[i + 1..] {
                assert_ne!(d, e, "two forms share entries");
            }
        }
    }

    /// (d) An entry of the key as before is never read as a per-program one, nor the other
    /// way: same build, rules and container, each key translates once of its own.
    #[test]
    fn per_program_entries_are_apart_from_the_old_keys() {
        let (cache, dir) = temp_cache("version");
        let made = AtomicUsize::new(0);
        let translate = |c: &[u8]| {
            made.fetch_add(1, Ordering::Relaxed);
            Ok(shader(c.to_vec()))
        };
        let container = b"container".as_slice();
        let digest = program_switches(Some(&[false; larp_shader::emit::xcost::PER_PROGRAM.len()]), |_| None);
        let old = |c: &Cache| cached(c, "shader.dxil", &BUILD, true, false, &RULES, None, false, container, translate).unwrap();
        let new = |c: &Cache| cached(c, "shader.dxil", &BUILD, true, false, &RULES, Some(&digest), false, container, translate).unwrap();
        assert_eq!(old(&cache).dxil, container);
        assert_eq!(made.load(Ordering::Relaxed), 1);
        assert_eq!(new(&cache).dxil, container, "the per-program key read the container as part of its key");
        assert_eq!(made.load(Ordering::Relaxed), 2, "a per-program key was served an entry of the old key");
        old(&cache);
        new(&cache);
        assert_eq!(made.load(Ordering::Relaxed), 2, "an entry was not found again under its own key");
        let v2 = larp_pipeline::CacheKey::new(&Translate { id: "shader.dxil", translate, ran: AtomicBool::new(false), keyed: KEYED, version: VERSION }, b"x");
        let v3 = larp_pipeline::CacheKey::new(&Translate { id: "shader.dxil", translate, ran: AtomicBool::new(false), keyed: KEYED + 32, version: VERSION_PER_PROGRAM }, b"x");
        assert_ne!(v2, v3, "the versions share entries");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// (b) must fail, and (c): a switch that changes a program but is planted out of its key
    /// serves the stale entry, and `check` catches it (a mismatch counted, the fresh
    /// translation returned); its positive control fires; the true admission keeps the
    /// switch in the key and translates afresh instead; a correct entry checks clean.
    #[test]
    fn planted_key_is_caught_by_the_check_and_the_true_key_misses() {
        let (cache, dir) = temp_cache("planted");
        let on = AtomicBool::new(false);
        let made = AtomicUsize::new(0);
        // The switch changes this program: its first byte says whether it was on.
        let translate = |c: &[u8]| {
            made.fetch_add(1, Ordering::Relaxed);
            let mut dxil = vec![u8::from(on.load(Ordering::Relaxed))];
            dxil.extend_from_slice(c);
            Ok(shader(dxil))
        };
        let value = |_: &str| on.load(Ordering::Relaxed).then(|| std::ffi::OsString::from("1"));
        let n = larp_shader::emit::xcost::PER_PROGRAM.len();
        let container = b"mesh of four waves".as_slice();
        let lookup = |admitted: &[bool], check: bool| {
            let digest = program_switches(Some(admitted), value);
            cached(&cache, "shader.dxil", &BUILD, true, false, &RULES, Some(&digest), check, container, translate).unwrap()
        };
        let planted = vec![false; n];
        let truth = vec![true; n];

        // Planted: cached off, then on without the check: the stale entry is served.
        on.store(false, Ordering::Relaxed);
        assert_eq!(lookup(&planted, false).dxil[0], 0);
        on.store(true, Ordering::Relaxed);
        assert_eq!(lookup(&planted, false).dxil[0], 0, "planted: expected the stale entry (the must-fail case)");
        // With the check, the same lookup is caught.
        let (checked, mismatched, _) = check_counts();
        let fresh = lookup(&planted, true);
        let (checked2, mismatched2, control) = check_counts();
        assert_eq!(fresh.dxil[0], 1, "check: the fresh translation was not used");
        assert!(checked2 > checked, "check: the entry was not compared");
        assert!(mismatched2 > mismatched, "check: the planted stale entry was not caught");
        assert!(control >= 1, "check: the positive control did not fire");

        // The true admission: off and on are different keys, each translated.
        let before = made.load(Ordering::Relaxed);
        on.store(false, Ordering::Relaxed);
        assert_eq!(lookup(&truth, false).dxil[0], 0);
        on.store(true, Ordering::Relaxed);
        assert_eq!(lookup(&truth, false).dxil[0], 1, "true key served a stale entry");
        assert_eq!(made.load(Ordering::Relaxed), before + 2, "true key: off and on not both translated");
        // A correct entry checks clean.
        let (_, mismatched3, _) = check_counts();
        assert_eq!(lookup(&truth, true).dxil[0], 1);
        assert_eq!(check_counts().1, mismatched3, "a correct entry counted as a mismatch");
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// LARP-CACHE-KEY-2: the stable key (`LARP_CACHE_KEY_STABLE`, [`code_identity`]) on a cache
/// in a temporary folder with translations made up by the test (no device, no title).
#[cfg(test)]
mod stable_key_tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn shader(tag: u8) -> HostShader {
        HostShader {
            direct_constants: Vec::new(),
            static_views: Vec::new(),
            stage: HwStage::Cs,
            dxil: vec![0x44, 0x58, 0x49, 0x4c, tag],
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        }
    }

    /// The sources with one character of translator code changed (`fn ` -> `fn  ` in the
    /// first source that has one): a change of translation.
    fn planted_sources() -> Vec<String> {
        let core = larp_shader::sources();
        let at = core.iter().position(|s| s.contains("fn ")).unwrap();
        let mut planted: Vec<String> = core.iter().map(|s| s.to_string()).collect();
        planted[at] = planted[at].replacen("fn ", "fn  ", 1);
        planted
    }

    fn digest(sources: &[String]) -> [u8; 32] {
        larp_shader::digest_of(&sources.iter().map(String::as_str).collect::<Vec<_>>())
    }

    #[test]
    fn stable_switch_parses() {
        for v in [None, Some(""), Some("1"), Some("on"), Some(" TRUE ")] {
            assert_eq!(parse_stable(v), Some(true), "{v:?}");
        }
        for v in [Some("0"), Some("off"), Some("no")] {
            assert_eq!(parse_stable(v), Some(false), "{v:?}");
        }
        assert_eq!(parse_stable(Some("2")), None);
    }

    /// The marks are found, in order, around the code that makes, reads and writes an
    /// entry, and the rest of the file (key modes, counters, reports, tests) is outside.
    #[test]
    fn the_keyed_region_holds_the_entry_code_and_only_it() {
        let region = keyed_region(OWN_SOURCE);
        assert_ne!(region.len(), OWN_SOURCE.len(), "the marks were not found: the whole file is in the key");
        for inside in ["fn host_shader(", "fn host_shader_quad_masked(", "fn translation(", "fn cached(", "fn encode(", "fn decode(", "fn root_code(", "fn root_type(", "const VERSION: u32", "const KEYED: usize", "const MAGIC", "impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F>"] {
            assert!(region.contains(inside), "{inside} is not in the keyed region");
        }
        for not_in in ["fn key_report(", "fn counts(", "fn parse_key_mode(", "fn stable_key(", "fn code_identity(", "mod key_tests", "mod stable_key_tests"] {
            assert!(!region.contains(not_in), "{not_in} is in the keyed region");
        }
        // The translator is called from inside the region, and not from the code before it
        // (after it come only tests).
        assert!(region.contains("larp_shader::emit::translate(c)") && region.contains("larp_shader::emit::translate_quad_masked(c)"));
        let before = &OWN_SOURCE[..OWN_SOURCE.find(region).unwrap()];
        assert!(!before.contains("emit::translate"), "a call of the translator before the keyed region");
        // Must fail: without its closing mark, the whole file is taken.
        let open_only = OWN_SOURCE.replace(KEYED_CLOSE, "// CLOSE GONE");
        assert_eq!(keyed_region(&open_only), open_only.as_str());
    }

    /// (a) A changed translator source changes the key; (c) a change outside the translator
    /// (a test of the translator, this file's code outside the keyed region, a comment
    /// there, the line endings) leaves it unchanged; a change inside the keyed region
    /// changes it.
    #[test]
    fn the_key_follows_translator_code_only() {
        let base = code_identity(larp_shader::translator_digest(), OWN_SOURCE);
        println!("LARP-CACHE-KEY-2 code identity (this build): {}", blake3::Hash::from_bytes(base).to_hex());
        // (a) must fail: a planted translator edit.
        let planted = code_identity(&digest(&planted_sources()), OWN_SOURCE);
        println!("LARP-CACHE-KEY-2 code identity (planted translator edit): {}", blake3::Hash::from_bytes(planted).to_hex());
        assert_ne!(planted, base, "a translator edit kept the key");
        // (c) outside the keyed region of this file: a counter's report line edited.
        let outside = OWN_SOURCE.replacen("fn key_report() -> Option<String> {", "fn key_report() -> Option<String> {\n    // edited", 1);
        assert_ne!(outside, OWN_SOURCE);
        assert_eq!(code_identity(larp_shader::translator_digest(), &outside), base, "an edit outside the keyed region changed the key");
        // (c) the line endings of this file.
        let crlf = OWN_SOURCE.replace('\r', "").replace('\n', "\r\n");
        assert_eq!(code_identity(larp_shader::translator_digest(), &crlf), base, "line endings changed the key");
        // (c) a test module of the translator edited: not among the sources at all.
        let tests = larp_shader::aux_sources();
        assert!(tests.iter().any(|s| s.contains("fn ") && s.contains("#[test]")));
        assert!(!larp_shader::sources().iter().any(|s| tests.contains(s)));
        // Must fail: inside the keyed region (the entry's encoding) the key changes.
        let inside = OWN_SOURCE.replacen("const MAGIC: &[u8; 4] = b\"VSH1\";", "const MAGIC: &[u8; 4] = b\"VSH2\";", 1);
        assert_ne!(inside, OWN_SOURCE);
        assert_ne!(code_identity(larp_shader::translator_digest(), &inside), base, "an edit of the entry's encoding kept the key");
        // The legacy formula, for the record: a test edit or line endings changed it.
        let legacy = |own: &str, sources: &[&str]| {
            let mut hash = blake3::Hasher::new();
            for source in sources.iter().copied().chain([own]) {
                hash.update(&(source.len() as u64).to_le_bytes());
                hash.update(source.as_bytes());
            }
            *hash.finalize().as_bytes()
        };
        let core = larp_shader::sources();
        let switched: Vec<&str> = larp_shader::switched_sources().iter().map(|s| s.2).collect();
        let all: Vec<&str> = core.iter().copied().chain(switched).collect();
        println!("LARP-CACHE-KEY-2 legacy code identity (this build, LARP_CACHE_KEY_STABLE=0): {}", blake3::Hash::from_bytes(legacy(OWN_SOURCE, &all)).to_hex());
        assert_ne!(legacy(OWN_SOURCE, core), legacy(&outside, core), "legacy: an edit outside the region changed the key");
        assert_ne!(legacy(OWN_SOURCE, core), legacy(&crlf, core), "legacy: line endings changed the key");
    }

    /// (b) A stale entry is never served after a translation change: stored under the key of
    /// this translator, looked up with the key of a translator one character different, the
    /// lookup misses and returns the new translation. Must fail: with the old key kept for
    /// the changed translator (what an identity that left the change out would do), the
    /// stale entry is served, and the test sees it.
    #[test]
    fn a_stale_entry_is_never_served_after_a_translation_change() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-cache-key2-{}-{unique}", std::process::id()));
        let cache = Cache::open(&dir).expect("temporary cache");
        let made = AtomicUsize::new(0);
        let rules = [3u8; 32];
        let lookup = |build: &[u8; 32], tag: u8| {
            cached(&cache, "shader.dxil", build, true, false, &rules, None, false, b"container-1", |_| {
                made.fetch_add(1, Ordering::Relaxed);
                Ok(shader(tag))
            })
            .expect("lookup")
        };
        let key_a = code_identity(larp_shader::translator_digest(), OWN_SOURCE);
        let key_b = code_identity(&digest(&planted_sources()), OWN_SOURCE);
        // Stored under key A (translation 1), served from the cache on the next lookup.
        assert_eq!(lookup(&key_a, 1).dxil[4], 1);
        assert_eq!(lookup(&key_a, 1).dxil[4], 1);
        assert_eq!(made.load(Ordering::Relaxed), 1, "key A: not served from the cache");
        // The translation changed (translator B makes translation 2): the lookup misses.
        let got = lookup(&key_b, 2);
        println!(
            "LARP-CACHE-KEY-2 stale-entry test: key A {} stored translation 1; key B {} (translator changed) got translation {} with {} translations made",
            &blake3::Hash::from_bytes(key_a).to_hex()[..16],
            &blake3::Hash::from_bytes(key_b).to_hex()[..16],
            got.dxil[4],
            made.load(Ordering::Relaxed)
        );
        assert_eq!(got.dxil[4], 2, "a stale entry was served after a translation change");
        assert_eq!(made.load(Ordering::Relaxed), 2, "the changed translator did not translate");
        // Must fail: the changed translator under the old key is served the stale entry.
        assert_eq!(lookup(&key_a, 2).dxil[4], 1, "must-fail control: the old key should serve the stale entry");
        assert_eq!(made.load(Ordering::Relaxed), 2);
        // (c) a rebuild that changed nothing of the translator (key A again): served, no translation.
        assert_eq!(lookup(&code_identity(larp_shader::translator_digest(), &OWN_SOURCE.replace('\r', "")), 1).dxil[4], 1);
        assert_eq!(made.load(Ordering::Relaxed), 2, "an unchanged translator translated again");
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[cfg(test)]
mod rv_key_tests {
    //! COMPILE-SPEED-1: `LARP_CACHE_KEY_RV`'s neutral key.
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn shader(dxil: Vec<u8>) -> HostShader {
        HostShader {
            direct_constants: Vec::new(),
            static_views: Vec::new(),
            stage: HwStage::Cs,
            dxil,
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        }
    }

    fn temp_cache(tag: &str) -> (Cache, PathBuf) {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-rv-key-{tag}-{}-{unique}", std::process::id()));
        (Cache::open(&dir).expect("temporary cache"), dir)
    }

    /// Two settings of the root-view switches: two full builds, one neutral.
    const SETTING_A: [u8; 32] = [1; 32];
    const SETTING_B: [u8; 32] = [2; 32];
    const NEUTRAL: [u8; 32] = [3; 32];
    const RULES: [u8; 32] = [9; 32];

    fn run(cache: &Cache, full: &[u8; 32], rv: RvKey, container: &[u8], free: bool, dxil: u8, made: &AtomicUsize) -> HostShader {
        rv_cached(cache, "rv-test", full, &NEUTRAL, false, false, &RULES, None, false, rv, container, |_| {
            made.fetch_add(1, Ordering::Relaxed);
            larp_shader::emit::rv_note_lowered(free);
            Ok(shader(vec![dxil]))
        })
        .expect("translated")
    }

    #[test]
    fn rv_key_parses() {
        assert_eq!(parse_rv_key(None), Some(RvKey::On), "unset: the default since 21 Dec");
        for v in [Some(""), Some("0"), Some("off"), Some(" no ")] {
            assert_eq!(parse_rv_key(v), Some(RvKey::Off), "{v:?}");
        }
        assert_eq!(parse_rv_key(Some("1")), Some(RvKey::On));
        assert_eq!(parse_rv_key(Some("on")), Some(RvKey::On));
        assert_eq!(parse_rv_key(Some("check")), Some(RvKey::Check));
        assert_eq!(parse_rv_key(Some("2")), None);
    }

    /// A free program translated under setting A is found by a run of setting B without
    /// translating; a program that is not free is translated again under B (its full key).
    #[test]
    fn a_free_translation_is_found_by_another_setting_and_only_a_free_one() {
        for records in [false, true] {
            free_or_not(records);
        }
    }

    fn free_or_not(records: bool) {
        let (cache, dir) = temp_cache("free");
        let cache = cache.with_records(records);
        let made = AtomicUsize::new(0);
        let a = run(&cache, &SETTING_A, RvKey::On, b"free program", true, 1, &made);
        let b = run(&cache, &SETTING_B, RvKey::On, b"free program", true, 2, &made);
        assert_eq!(made.load(Ordering::Relaxed), 1, "setting B found A's translation under the neutral key");
        assert_eq!(a, b);

        let made = AtomicUsize::new(0);
        let a = run(&cache, &SETTING_A, RvKey::On, b"program with a view", false, 1, &made);
        let b = run(&cache, &SETTING_B, RvKey::On, b"program with a view", false, 2, &made);
        assert_eq!(made.load(Ordering::Relaxed), 2, "not free: translated again under B");
        assert_ne!(a, b, "B's own translation, not A's");
        // A run of setting A again: its full key.
        let again = run(&cache, &SETTING_A, RvKey::On, b"program with a view", false, 3, &made);
        assert_eq!(again, a);
        assert_eq!(made.load(Ordering::Relaxed), 2);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Off: the neutral key is never written nor read (the path as before is `translation`'s
    /// own; here the full key alone answers a second setting).
    #[test]
    fn the_neutral_entry_is_apart_from_the_full_key() {
        let input = |build: &[u8; 32]| [&build[..], &[0u8], &[0u8], &RULES[..], b"c"].concat();
        let full = larp_pipeline::CacheKey::new(
            &Translate { id: "rv-test", translate: |_: &[u8]| Err(String::new()), ran: AtomicBool::new(false), keyed: KEYED, version: VERSION },
            &input(&NEUTRAL),
        );
        let neutral = larp_pipeline::CacheKey::new(&Kept { id: "rv-test", bytes: Vec::new() }, &input(&NEUTRAL));
        assert_ne!(full, neutral, "the converter's version keeps them apart");
    }

    #[test]
    fn records_parse() {
        for v in [None, Some(""), Some("0"), Some(" off ")] {
            assert_eq!(parse_records(v), Some(false), "{v:?}");
        }
        assert_eq!(parse_records(Some("1")), Some(true));
        assert_eq!(parse_records(Some("2")), None);
    }

    /// With records: another build's key never finds a translation, it makes its own; where the
    /// bytes are equal only a record is written, and where they differ the new one is served to
    /// the new build and the old one to the old.
    #[test]
    fn a_new_build_never_takes_an_old_translation_by_its_record() {
        let (cache, dir) = temp_cache("records");
        let cache = cache.with_records(true);
        let made = AtomicUsize::new(0);
        let run = |build: &[u8; 32], container: &[u8], dxil: u8| {
            cached(&cache, "records-test", build, false, false, &RULES, None, false, container, |_| {
                made.fetch_add(1, Ordering::Relaxed);
                Ok(shader(vec![dxil; 100]))
            })
            .expect("translated")
            .dxil[0]
        };
        let objects = || -> usize {
            std::fs::read_dir(dir.join("objects")).unwrap().map(|d| std::fs::read_dir(d.unwrap().path()).unwrap().count()).sum()
        };
        assert_eq!((run(&SETTING_A, b"equal", 1), run(&SETTING_A, b"changed", 2)), (1, 2));
        assert_eq!((made.load(Ordering::Relaxed), objects()), (2, 2));
        assert_eq!((run(&SETTING_B, b"equal", 1), run(&SETTING_B, b"changed", 3)), (1, 3));
        assert_eq!((made.load(Ordering::Relaxed), objects()), (4, 3), "each translated again, one written");
        assert_eq!((run(&SETTING_A, b"changed", 9), run(&SETTING_B, b"changed", 9)), (2, 3), "each build its own");
        assert_eq!(made.load(Ordering::Relaxed), 4);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Must fail: a stale entry planted under the neutral key (another translation) is
    /// served with `on` (what the check is for), and caught with `check`, which returns the
    /// fresh translation.
    #[test]
    fn a_stale_neutral_entry_is_caught_by_the_check() {
        let (cache, dir) = temp_cache("stale");
        let made = AtomicUsize::new(0);
        run(&cache, &SETTING_A, RvKey::On, b"planted", true, 1, &made);
        // Plant: the neutral entry now holds another translation.
        let input = [&NEUTRAL[..], &[0u8], &[0u8], &RULES[..], b"planted"].concat();
        let path = cache.path_for(&larp_pipeline::CacheKey::new(&Kept { id: "rv-test", bytes: Vec::new() }, &input));
        std::fs::write(&path, encode(&shader(vec![0xEE]))).unwrap();
        let served = run(&cache, &SETTING_B, RvKey::On, b"planted", true, 2, &made);
        assert_eq!(served.dxil, [0xEE], "on: the stale entry is served (the case must fail without the check)");
        let checked = run(&cache, &SETTING_B, RvKey::Check, b"planted", true, 2, &made);
        assert_eq!(checked.dxil, [2], "check: the fresh translation, the stale entry caught");
        let _ = std::fs::remove_dir_all(dir);
    }
}
