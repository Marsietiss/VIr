//! Native compute (DC-NATIVE-1): console compute programs whose ALGORITHM is reimplemented for the
//! host card, chosen per dispatch where the program's runtime contract is proven there, the
//! translation everywhere else.
//!
//! A shader replacement (`crate::shader_replace`) swaps a program's code for every use, by hash
//! alone, at its translation. A native program is chosen at each DISPATCH, by four keys, each of
//! which must hold or the translation runs (and the reason is counted, [`Refusal`]):
//! 1. the hash: the 16 hex digits of the blake3 of the console container (`pipeline::shader`),
//!    the program's identity as the layer names it;
//! 2. the static interface: the translation's user data, root views and half places are those the
//!    native code was written against ([`Contract`]; checked once per host pipeline). A
//!    translator that lays the program out otherwise (another release) is refused, not guessed;
//! 3. not replaced: a program a `shader_replace` file took is the file's, not ours;
//! 4. the dispatch: the views at the program's half places are typed buffer views of a 16-bit
//!    four-channel format (what the native code reads as raw halves), and the dispatch's shape
//!    is one the code covers (z = 1) — read from the bound table at the dispatch.
//!
//! The native code binds the translation's interface and nothing else (its root signature, the
//! lists the bind made, the unsigned twins of `crate::halves`): its PSO is made with the host
//! pipeline's own root signature, once per (host pipeline, variant), and kept for the run.
//! Invalidation: everything a native PSO follows from is a key above or the host pipeline it was
//! made for; a host pipeline made again (another root signature) makes another.
//!
//! Switches, read once at launch: `LARP_NATIVE_<HASH8>` (`LARP_NATIVE_F8425D3C`), values `0` (default,
//! but `1` for the programs of [`ON_UNSET`]: nothing of this module runs, the dispatch path is the old one), `1` (the fused half form),
//! `exact` (34fb51b8: the same code as `1`, which is the translation's bit for bit; f8425d3c and the fog gathers: the translation's arithmetic, bit for bit; the others: their own
//! code unfused, which is NOT the translation's), `check` and `check-exact`: the native
//! code runs into a scratch buffer, then the translation runs as before (its result is the one
//! the title gets), then a compare program counts the differences into a record the layer reads
//! back a few frames later; one line per frame (`native compute` in the log). `check-exact` compares the
//! UNFUSED code; `check-bits` holds the code that `1` runs to the translation's bits. `history` (the probe
//! resolve alone): the translation runs, then a variant that stores nothing counts the frames of
//! history its pixels keep and what cut them ([`history_text`]).
//! `root` (PROGRAMS-1; the programs of [`ROOTED`] only): the form written for the launch's translation
//! (`LARP_ROOT_VIEWS=1` and its kin: constant views as root constant buffers; `LARP_LEGACY_MUL_FAST=3`: its product
//! rule). `1` is written for the translation without them and is refused ([`Refusal::Interface`]) under them.
//! `root-check`: the translation's result is kept and `root`'s is compared with it bit for bit.
//!
//! Admission breakdown (CONDUCTOR "Admission breakdown"): per program, candidates (dispatches
//! with the switch on) = native + checked + refused by reason; `unaccounted` printed, 0 by
//! construction, a test fails when a path is not counted.

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use larp_shader::RootType;

include!(concat!(env!("OUT_DIR"), "/native_programs.rs"));

/// What a program's switch says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Fused,
    Exact,
    Check,
    CheckExact,
    /// The fused code, as `1` runs it, compared with tolerance 0.
    CheckBits,
    /// RT-CYCLE: the probe resolve's history, counted beside the translation.
    History,
    /// PROGRAMS-1: the form for the launch's layout and product rule ([`ROOTED`]).
    Root,
    /// [`Mode::Root`]'s code compared with the translation's texels, tolerance 0.
    RootCheck,
}

impl Mode {
    fn parse(v: Option<&str>) -> Mode {
        match v.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("1" | "on" | "fused") => Mode::Fused,
            Some("exact") => Mode::Exact,
            Some("check") => Mode::Check,
            Some("check-exact") => Mode::CheckExact,
            Some("check-bits") => Mode::CheckBits,
            Some("history") => Mode::History,
            Some("root") => Mode::Root,
            Some("root-check") => Mode::RootCheck,
            _ => Mode::Off,
        }
    }
    fn variant(self) -> &'static str {
        match self {
            Mode::Fused | Mode::Off => "fused",
            Mode::Exact => "exact",
            Mode::Check => "check",
            Mode::CheckExact => "check-exact",
            Mode::CheckBits => "check-bits",
            Mode::History => "history",
            Mode::Root => "root",
            Mode::RootCheck => "root-check",
        }
    }
    fn compare(self) -> Option<&'static str> {
        match self {
            Mode::Check => Some("compare"),
            Mode::CheckExact | Mode::CheckBits => Some("compare-exact"),
            _ => None,
        }
    }
    pub(crate) fn checks(self) -> bool {
        matches!(self, Mode::Check | Mode::CheckExact | Mode::CheckBits | Mode::History | Mode::RootCheck)
    }
    /// DC-NATIVE-3: whether this mode's variant reads the prepass's constant buffer (the
    /// `exact` variants of a program with a prepass are its group-shared control: no prepass).
    pub(crate) fn konst(self) -> bool {
        matches!(self, Mode::Fused | Mode::Check | Mode::CheckBits)
    }
    /// Whether a check compares bits, whatever the program's tolerance.
    fn bits(self) -> bool {
        matches!(self, Mode::CheckExact | Mode::CheckBits | Mode::RootCheck)
    }
    /// Whether this mode's code is written for the launch's layout ([`ROOTED`]).
    fn rooted(self) -> bool {
        matches!(self, Mode::Root | Mode::RootCheck)
    }
}

/// The tolerance of check mode for the fused form, in last places of an output half (the
/// HLSL's `NATIVE_TOL`, `build.rs`): the rejection bound DC-NATIVE-1 states before any run.
pub(crate) const FUSED_TOL_ULP: u32 = 8;

/// How a program's check mode compares (DC-NATIVE-2 adds the texel form).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum CheckKind {
    /// The pilot's form: the native code writes its results into the scratch, the translation runs,
    /// then a compare program counts the differences; tolerance in last places of an output half.
    Half { tol_ulp: u32 },
    /// The texel programs (GI gathers, probe resolve, tiled shadows): the translation runs FIRST
    /// (its result is the one the title keeps), then the native check variant recomputes and, for
    /// every value it would store, reads the translation's texel, stores its own, reads that back
    /// through the view's format, restores the translation's, and counts the difference
    /// (`shaders/native/native_check.hlsli`). `dword`: the user-data dword no translation of the
    /// program reads, carrying the check word (scratch heap slot | number << 21).
    Texel { dword: u32, tol_rel: f32, tol_abs: f32 },
}

/// The static interface a native program was written against: what the translation of its
/// console program must declare.
pub(crate) struct Contract {
    /// The user-data dwords the translation reads: (index, root type, root parameter, dword).
    pub(crate) user_data: &'static [(u32, RootType, u8, u32)],
    /// The root SRVs it reads (`t<n> space1`).
    pub(crate) root_srvs: &'static [u8],
    /// The table places (root parameter, dword in the table) it moves halves through: each must
    /// hold a four-channel 16-bit typed buffer view at the dispatch.
    pub(crate) half_places: &'static [(u8, u32)],
    /// The console group size.
    pub(crate) threads: [u32; 3],
    /// The immediate samplers it declares (the four words of each `s<n>`).
    pub(crate) samplers: &'static [[u32; 4]],
    /// DC-NATIVE-3: `Some(n)`: the translation must declare `n` immediate samplers, their words not
    /// compared. Only for native code GENERATED from the translation's own DXIL
    /// (tools/native-gen): it samples through the translation's root signature (the same object,
    /// `pso`), so its `s<n>` are the translation's by construction; the count guards a translator
    /// that numbers them otherwise. `None`: `samplers` word for word.
    pub(crate) sampler_count: Option<usize>,
    /// DC-NATIVE-3: `Some(dword)`: the program's `1` / `check` variants read their dispatch-uniform
    /// values from a constant buffer a one-thread `prepass` variant fills first ([`konst_region`]);
    /// the slot (a raw UAV for the prepass, a CBV for the program) goes in user-data dword `dword`,
    /// one the translation does not read. `None`: no prepass.
    pub(crate) konst: Option<u32>,
    /// The root parameter slots that must hold a bound, indexed table at the dispatch.
    pub(crate) tables: &'static [u8],
    /// How its check mode compares.
    pub(crate) check: CheckKind,
}

/// A native program.
pub(crate) struct Native {
    pub(crate) hash: &'static str,
    pub(crate) switch: &'static str,
    pub(crate) contract: Contract,
}

/// The programs this layer has native code for.
pub(crate) static NATIVES: &[Native] = &[
    Native {
        hash: "f8425d3c03df62a0",
        switch: "LARP_NATIVE_F8425D3C",
        contract: Contract {
            user_data: &[(4, RootType::Table, 0, 0)],
            root_srvs: &[larp_shader::emit::SLOT_TABLES],
            half_places: &[(0, 0), (0, 8), (0, 16)],
            threads: [16, 16, 1],
            samplers: &[],
            tables: &[0],
            sampler_count: None,
            konst: None,
            check: CheckKind::Half { tol_ulp: FUSED_TOL_ULP },
        },
    },
    // DC-NATIVE-2: the screen-probe temporal resolve (CS_ScreenProbes_TemporalResolve_ReflectiveCaustics).
    // Its translation reads user-data dwords 4 and 5 alone (the two tables); dword 6 carries the check
    // word. Direct dispatch, 8x4 console groups, two immediate samplers (point clamp, linear clamp).
    Native {
        hash: "34fb51b8a0312e82",
        switch: "LARP_NATIVE_34FB51B8",
        contract: Contract {
            user_data: &[(4, RootType::Table, 0, 0), (5, RootType::Table, 1, 0)],
            root_srvs: &[larp_shader::emit::SLOT_TABLES, larp_shader::emit::SLOT_SHIFTS],
            half_places: &[],
            threads: [8, 4, 1],
            samplers: &[[146, 12582912, 335544320, 0], [146, 12582912, 340787200, 0]],
            tables: &[0, 1],
            sampler_count: None,
            konst: None,
            check: CheckKind::Texel { dword: 6, tol_rel: 0.0078125, tol_abs: 0.0078125 },
        },
    },
    // DC-NATIVE-2: the GI final gathers (tile-list driven, INDIRECT, in parts of 65,535 groups).
    // Their translation reads dwords 4/5 (tables) and 6 (the group base, Other(USER_GROUP_BASE));
    // dword 7 carries the check word. The native code adds the group base to SV_GroupID.x.
    Native {
        hash: "940c2635dc1312f4",
        switch: "LARP_NATIVE_940C2635",
        contract: Contract {
            user_data: &[(4, RootType::Table, 0, 0), (5, RootType::Table, 1, 0), (6, RootType::Other(larp_shader::emit::USER_GROUP_BASE), 0, 0)],
            root_srvs: &[larp_shader::emit::SLOT_TABLES, larp_shader::emit::SLOT_SHIFTS],
            half_places: &[],
            threads: [8, 4, 1],
            samplers: &[[146, 12582912, 340787200, 0], [438, 12582912, 407896064, 0]],
            tables: &[0, 1],
            sampler_count: None,
            konst: None,
            check: CheckKind::Texel { dword: 7, tol_rel: 0.0078125, tol_abs: 0.0078125 },
        },
    },
    Native {
        hash: "2dc364df5d3278b8",
        switch: "LARP_NATIVE_2DC364DF",
        contract: Contract {
            user_data: &[(4, RootType::Table, 0, 0), (5, RootType::Table, 1, 0), (6, RootType::Other(larp_shader::emit::USER_GROUP_BASE), 0, 0)],
            root_srvs: &[larp_shader::emit::SLOT_TABLES, larp_shader::emit::SLOT_SHIFTS],
            half_places: &[],
            threads: [8, 4, 1],
            samplers: &[[146, 12582912, 340787200, 0], [438, 12582912, 407896064, 0]],
            tables: &[0, 1],
            sampler_count: None,
            konst: None,
            check: CheckKind::Texel { dword: 7, tol_rel: 0.0078125, tol_abs: 0.0078125 },
        },
    },
    // DC-NATIVE-3: the volumetric scattering gathers (CS_Gather_Classified_19 / _3 / _2, one source,
    // one class each; INDIRECT over their class's tiles, in parts of 65,535 groups with the group base
    // in dword 7). GENERATED from the translation's DXIL (tools/native-gen): the translation's
    // arithmetic statement for statement (every variant -Gis), its dispatch-uniform values computed
    // once by a prepass into a constant buffer (dword 6); `exact` = the group-shared form (control).
    // Check: bit for bit (tolerance 0), the check word in dword 3. Interface MEASURED 22:1x 12-10
    // (`shader replaced ... interface=` of the combined translator): user data 4:0/Table 5:1/Table
    // 7:0/Other(260), t252 t253, samplers s0..s7.
    Native { hash: "87df99711607dd60", switch: "LARP_NATIVE_87DF9971", contract: FOG_WAVE },
    Native { hash: "915ed81ea580a276", switch: "LARP_NATIVE_915ED81E", contract: FOG_WAVE },
    Native { hash: "8bbcbda6008eaa37", switch: "LARP_NATIVE_8BBCBDA6", contract: FOG_8X4 },
];

/// DC-NATIVE-3: the gathers' interface (sec. 2 of notes/current/DC-NATIVE-3.md); 87df9971 and
/// 915ed81e are one console wave a group (32 x 1), 8bbcbda6 a tile of 8 x 4.
const FOG_USER_DATA: &[(u32, RootType, u8, u32)] = &[
    (4, RootType::Table, 0, 0),
    (5, RootType::Table, 1, 0),
    (7, RootType::Other(larp_shader::emit::USER_GROUP_BASE), 0, 0),
];
const FOG_WAVE: Contract = Contract {
    user_data: FOG_USER_DATA,
    root_srvs: &[larp_shader::emit::SLOT_TABLES, larp_shader::emit::SLOT_SHIFTS],
    half_places: &[],
    threads: [32, 1, 1],
    samplers: &[],
    tables: &[0, 1],
    sampler_count: Some(8),
    konst: Some(6),
    check: CheckKind::Texel { dword: 3, tol_rel: 0.0, tol_abs: 0.0 },
};
const FOG_8X4: Contract = Contract { threads: [8, 4, 1], ..FOG_WAVE };

/// PROGRAMS-1: the launch's layout of a program that has a `root` form.
pub(crate) struct Rooted {
    pub(crate) hash: &'static str,
    pub(crate) root_srvs: &'static [u8],
    /// The constant views, in register order: (root slot, table's root parameter, entry, end of the bytes read).
    pub(crate) direct: &'static [(u8, u8, u32, u32)],
}

/// The programs with a `root` form (`// native: root-views` in the source, `build.rs`).
pub(crate) static ROOTED: &[Rooted] = &[Rooted {
    hash: "34fb51b8a0312e82",
    root_srvs: &[larp_shader::emit::SLOT_TABLES],
    direct: &[
        (128, 1, 28, 528),
        (129, 0, 120, 676),
        (130, 1, 0, 84),
        (131, 0, 38, 4),
        (132, 0, 23, 8),
        (133, 0, 123, 2528),
        (134, 1, 27, 480),
    ],
}];

/// Why a dispatch of a native candidate ran the translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Refusal {
    /// The translation's interface is not the contract's (static).
    Interface = 0,
    /// A shader replacement took the program.
    Replaced,
    /// The native PSO could not be made (dxc output refused by the driver, or no variant for
    /// the heap size).
    Pipeline,
    /// No bound view heap or table at the dispatch.
    Table,
    /// A half place holds no view, or not a typed buffer view.
    NoView,
    /// A half place's view is of another format than a four-channel 16-bit one.
    Format,
    /// The dispatch's shape (z != 1, or x or y past 65,535).
    Shape,
    /// Check mode: the scratch could not be had (memory, or no single slot).
    Scratch,
    /// Check mode: the dispatch's groups do not fit the scratch.
    TooLarge,
    /// DC-NATIVE-3: the prepass's constant region or its two slots could not be had.
    Konst,
}

const REFUSALS: usize = 10;
const REFUSAL_NAMES: [&str; REFUSALS] =
    ["interface", "replaced", "pipeline", "table", "no view", "format", "shape", "scratch", "too large", "constants"];

/// Per program: candidates, native, checked, refused by reason.
struct Counts {
    candidates: AtomicU64,
    native: AtomicU64,
    checked: AtomicU64,
    refused: [AtomicU64; REFUSALS],
}

static COUNTS: [Counts; NATIVES.len()] = [const {
    Counts {
        candidates: AtomicU64::new(0),
        native: AtomicU64::new(0),
        checked: AtomicU64::new(0),
        refused: [const { AtomicU64::new(0) }; REFUSALS],
    }
}; NATIVES.len()];

fn index_of(hash: &str) -> Option<usize> {
    NATIVES.iter().position(|n| n.hash == hash)
}

/// Whether native code stands in for this program (its switch on, and for a compute program its
/// translation `t` laid out as the code wants it): a second form of the translation
/// (`crate::formalt`) would be compared with that.
pub(crate) fn takes(hash: &str, stage: &str, t: &larp_shader::emit::HostShader) -> bool {
    index_of(hash).is_some_and(|i| mode(i) != Mode::Off && layout_holds(i, mode(i), root_products(), t))
        || GRAPHICS.iter().enumerate().any(|(i, g)| g.hash == hash && g.stage == stage && graphics_mode(i) != Mode::Off)
}

/// The native programs on (`1`) with their switch unset: the code's default since 21 Dec (proven
/// in the n98-watch set); `0` turns one off.
pub(crate) const ON_UNSET: [&str; 3] = ["LARP_NATIVE_2DC364DF", "LARP_NATIVE_940C2635", "LARP_NATIVE_F8425D3C"];

/// The value program `switch`'s mode is read from: its own, else `1` for those [`ON_UNSET`].
fn native_value(switch: &str, value: Option<String>) -> Option<String> {
    value.or_else(|| ON_UNSET.contains(&switch).then(|| "1".to_owned()))
}

/// The switch of program `i`, read once.
pub(crate) fn mode(i: usize) -> Mode {
    static MODES: OnceLock<Vec<Mode>> = OnceLock::new();
    MODES.get_or_init(|| {
        NATIVES
            .iter()
            .map(|n| {
                let m = Mode::parse(native_value(n.switch, std::env::var(n.switch).ok()).as_deref());
                if m != Mode::Off {
                    tracing::info!(program = n.hash, switch = n.switch, mode = ?m, "native compute: on");
                }
                m
            })
            .collect()
    })[i]
}

/// Whether any native program is switched on (the dispatch path asks nothing else when not).
pub(crate) fn any_on() -> bool {
    static ANY: OnceLock<bool> = OnceLock::new();
    *ANY.get_or_init(|| (0..NATIVES.len()).any(|i| mode(i) != Mode::Off))
}

/// Whether `t`'s translation lays the program out as `c` says.
pub(crate) fn interface_holds(c: &Contract, t: &larp_shader::emit::HostShader) -> bool {
    let mut ud: Vec<(u32, RootType, u8, u32)> = t.user_data.iter().map(|u| (u.index, u.root, u.slot, u.dword)).collect();
    ud.sort_by_key(|u| u.0);
    let mut half = t.half_views.clone();
    half.sort_unstable();
    let mut want_half = c.half_places.to_vec();
    want_half.sort_unstable();
    ud == c.user_data
        && t.root_srvs == c.root_srvs
        && t.root_cbvs.is_empty()
        && t.root_uavs.is_empty()
        && t.root_indexed_views.is_empty()
        // (STATICVIEW-1: a hand-written form reads its views through the lists)
        && t.static_views.is_empty()
        && half == want_half
        && match c.sampler_count {
            Some(n) => t.samplers.len() == n,
            None => t.samplers == c.samplers,
        }
}

/// Whether `t`'s translation lays the program out as `r` (and the rest of its contract `c`) says: the same constant
/// views at the same registers, each bound with the bytes the native code reads, nothing else at the root.
pub(crate) fn rooted_holds(c: &Contract, r: &Rooted, t: &larp_shader::emit::HostShader) -> bool {
    let mut direct: Vec<(u8, u8, u32, u32)> = t.direct_constants.iter().map(|d| (d.root_slot, d.table_param, d.entry, d.end)).collect();
    direct.sort_unstable();
    let mut cbvs = t.root_cbvs.clone();
    cbvs.sort_unstable();
    let mut ud: Vec<(u32, RootType, u8, u32)> = t.user_data.iter().map(|u| (u.index, u.root, u.slot, u.dword)).collect();
    ud.sort_by_key(|u| u.0);
    ud == c.user_data
        && t.root_srvs == r.root_srvs
        && direct == r.direct
        && cbvs.iter().eq(r.direct.iter().map(|d| &d.0))
        && t.root_uavs.is_empty()
        && t.static_views.is_empty()
        && t.root_indexed_views.is_empty()
        && t.half_views.is_empty()
        && t.samplers == c.samplers
}

/// Whether the translations of this launch have the product rule the `root` forms are written with
/// (`LARP_LEGACY_MUL_FAST=3`, [`Mode::Root`]). Read once.
fn root_products() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // `3` is the default since 21 Dec (SWITCH-CLEANUP-2): unset reads as `3`.
    *ON.get_or_init(|| std::env::var("LARP_LEGACY_MUL_FAST").map_or(true, |v| v.trim() == "3"))
}

/// Whether mode `m` of program `i` may run in place of translation `t`.
fn layout_holds(i: usize, m: Mode, products: bool, t: &larp_shader::emit::HostShader) -> bool {
    let n = &NATIVES[i];
    if m.rooted() {
        products && ROOTED.iter().find(|r| r.hash == n.hash).is_some_and(|r| rooted_holds(&n.contract, r, t))
    } else {
        interface_holds(&n.contract, t)
    }
}

/// A dispatch's candidate program: its index, when its switch is on and the pipeline is a
/// compute pipeline of it. Counts the candidate.
pub(crate) fn candidate(p: &crate::pipeline::host::HostPipeline) -> Option<usize> {
    if !p.compute {
        return None;
    }
    let stage = p.stages.first()?;
    let i = index_of(&stage.shader.hash)?;
    if mode(i) == Mode::Off {
        return None;
    }
    COUNTS[i].candidates.fetch_add(1, Relaxed);
    report(false);
    Some(i)
}

/// Counts a refusal of program `i`'s candidate.
pub(crate) fn refused(i: usize, why: Refusal) {
    COUNTS[i].refused[why as usize].fetch_add(1, Relaxed);
    let n = COUNTS[i].refused[why as usize].load(Relaxed);
    if n == 1 {
        tracing::info!(program = NATIVES[i].hash, why = REFUSAL_NAMES[why as usize], "native compute: a dispatch ran the translation (first of its reason)");
    }
}

pub(crate) fn ran_native(i: usize) {
    if COUNTS[i].native.fetch_add(1, Relaxed) == 0 {
        tracing::info!(program = NATIVES[i].hash, mode = ?mode(i), "native compute: the first dispatch ran the native code");
    }
}

/// [`static_keys`]' answers, by the host pipeline's PSO address and root signature.
static KEYED: Mutex<Vec<(usize, usize, Result<(), Refusal>)>> = Mutex::new(Vec::new());

/// MEM-PRO2 round 3 (`LARP_RAM_PIPELINE_IDLE`): the host compute pipeline whose PSO is at
/// `pso_of` is about to be dropped (released for being idle): its address may be another
/// pipeline's next, so the answers and native PSOs kept by that address are forgotten (a
/// dispatch of the pipeline made again asks for them again). Never called with the switch off.
pub(crate) fn forget(pso_of: usize) {
    KEYED.lock().unwrap_or_else(|e| e.into_inner()).retain(|k| k.0 != pso_of);
    let gone: Vec<Made> = {
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, kept): (Vec<Made>, Vec<Made>) = std::mem::take(&mut *made).into_iter().partition(|m| m.pso_of == pso_of);
        *made = kept;
        gone
    };
    drop(gone);
}

/// The static keys (interface, not replaced) of program `i` in host pipeline `p`, checked once
/// per pipeline (by its PSO's address and root signature).
pub(crate) fn static_keys(i: usize, p: &crate::pipeline::host::HostPipeline) -> Result<(), Refusal> {
    let key = (p.pso.as_raw() as usize, p.root.as_raw() as usize);
    let mut keyed = KEYED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(k) = keyed.iter().find(|k| (k.0, k.1) == key) {
        return k.2;
    }
    let found = static_keys_of(i, p);
    keyed.push((key.0, key.1, found));
    found
}

fn static_keys_of(i: usize, p: &crate::pipeline::host::HostPipeline) -> Result<(), Refusal> {
    let t = p.stages[0].translated();
    if t.replaced {
        return Err(Refusal::Replaced);
    }
    if !layout_holds(i, mode(i), root_products(), &t.host) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                program = NATIVES[i].hash,
                user_data = ?t.host.user_data.iter().map(|u| (u.index, u.root, u.slot, u.dword)).collect::<Vec<_>>(),
                root_srvs = ?t.host.root_srvs,
                half_views = ?t.host.half_views,
                root_cbvs = ?t.host.root_cbvs,
                direct_constants = ?t.host.direct_constants,
                mode = ?mode(i),
                root_products = root_products(),
                "native compute: the translation's interface is not the one the native code was written against; the translation runs"
            );
        });
        return Err(Refusal::Interface);
    }
    if t.threads.is_some_and(|g| g != NATIVES[i].contract.threads) {
        return Err(Refusal::Interface);
    }
    Ok(())
}

/// A native PSO made for a host pipeline.
struct Made {
    pso_of: usize,
    root_of: usize,
    variant: &'static str,
    pso: ID3D12PipelineState,
    _root: ID3D12RootSignature,
}

// SAFETY: D3D12 pipeline states and root signatures are free-threaded objects.
unsafe impl Send for Made {}

static MADE: Mutex<Vec<Made>> = Mutex::new(Vec::new());

/// The DXIL of program `i`'s `variant` for the view heap in use.
fn dxil(i: usize, variant: &str) -> Option<&'static [u8]> {
    // The heap's size is its null slot + 1; a heap of a size no variant was built for: none
    // (the translation runs, counted as `pipeline`).
    let heap = larp_shader::emit::view_heap_limit().wrapping_add(1);
    PROGRAMS.iter().find(|(h, v, s, _)| *h == NATIVES[i].hash && *v == variant && *s == heap).map(|(.., d)| *d)
}

/// Program `i`'s `variant` as a PSO with host pipeline `p`'s root signature, made at its first
/// ask and kept for the run.
pub(crate) fn pso(i: usize, variant: &'static str, p: &crate::pipeline::host::HostPipeline) -> Option<ID3D12PipelineState> {
    let (pso_of, root_of) = (p.pso.as_raw() as usize, p.root.as_raw() as usize);
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = made.iter().find(|m| m.pso_of == pso_of && m.root_of == root_of && m.variant == variant) {
        return Some(m.pso.clone());
    }
    let new = create(i, variant, p)?;
    let pso = new.pso.clone();
    made.push(new);
    Some(pso)
}

/// Makes program `i`'s `variant` with host pipeline `p`'s root signature, not yet in [`MADE`].
fn create(i: usize, variant: &'static str, p: &crate::pipeline::host::HostPipeline) -> Option<Made> {
    let (pso_of, root_of) = (p.pso.as_raw() as usize, p.root.as_raw() as usize);
    let code = dxil(i, variant)?;
    let host = crate::host::host()?;
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        // SAFETY: a borrowed pointer the description never releases.
        pRootSignature: unsafe { std::mem::transmute_copy(&p.root) },
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
        ..Default::default()
    };
    // SAFETY: the description points at live data.
    match unsafe { host.device.CreateComputePipelineState::<ID3D12PipelineState>(&desc) } {
        Ok(pso) => {
            tracing::info!(program = NATIVES[i].hash, variant, size = code.len(), pipeline = %p.name, "native compute: pipeline made");
            Some(Made { pso_of, root_of, variant, pso, _root: p.root.clone() })
        }
        Err(e) => {
            tracing::warn!(program = NATIVES[i].hash, variant, error = %e, "native compute: the driver refused the pipeline; the translation runs");
            None
        }
    }
}

/// `LARP_NATIVE_AHEAD` (launch; on unless set since 2026-12-13, user decision; set, on only for
/// `1`, `0` off as before): the native pipelines of a compute program are made
/// when its host pipeline is, by the thread that makes that one (a pipeline worker while the menu
/// is held), not at the program's first dispatch by the thread that records it.
///
/// Why (MEM-STALL-1): in the run of 2026-12-13 02:56Z the frame that first dispatched f8425d3c
/// took 2,364 ms (stall-1797130899): a list thread stood in [`pso`]'s `CreateComputePipelineState`,
/// another waited for [`MADE`] behind it, and "native compute: pipeline made" came 50 ms before
/// the frame's end, four minutes after the start.
fn ahead_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = match std::env::var("LARP_NATIVE_AHEAD") {
            Ok(v) => Some(v),
            Err(std::env::VarError::NotPresent) => None,
            // Set, but no text: not `1`, off as before the default changed.
            Err(std::env::VarError::NotUnicode(_)) => Some(String::new()),
        };
        let on = ahead_of(raw.as_deref());
        // (only where a native program is on: `ahead` asks `any_on` too)
        if any_on() {
            let how = if raw.is_none() { "unset, the default since 2026-12-13" } else { "set" };
            tracing::info!(on, "native compute: made ahead of the first dispatch (LARP_NATIVE_AHEAD, {how}; =0 for off)");
        }
        on
    })
}

/// [`ahead_on`]'s value: unset on (default since 2026-12-13); set, on only for `1` with any
/// surrounding space (as before: `0`, `on`, empty are off). Pure, for testing.
pub(crate) fn ahead_of(v: Option<&str>) -> bool {
    v.is_none_or(|v| v.trim() == "1")
}

/// The variants a dispatch in `mode` asks [`pso`] for (`prepass`: the program's contract has one).
fn variants_of(mode: Mode, prepass: bool) -> Vec<&'static str> {
    if mode == Mode::Off {
        return Vec::new();
    }
    let mut v = vec![mode.variant()];
    v.extend(mode.compare());
    if prepass && mode.konst() {
        v.push("prepass");
    }
    v
}

/// Puts what `make` gives into `store` unless `has` finds it there. `make` runs with the store
/// unlocked, so nobody who looks something else up waits for it. Two makers at once: the first
/// one's stays.
fn add_unlocked<T>(store: &Mutex<Vec<T>>, has: impl Fn(&T) -> bool, make: impl FnOnce() -> Option<T>) -> bool {
    if store.lock().unwrap_or_else(|e| e.into_inner()).iter().any(&has) {
        return false;
    }
    let Some(new) = make() else { return false };
    let mut store = store.lock().unwrap_or_else(|e| e.into_inner());
    if store.iter().any(&has) {
        return false;
    }
    store.push(new);
    true
}

/// Host pipeline `p` was just made and no dispatch has it yet: with [`ahead_on`], makes the native
/// pipelines its dispatches will ask for. One that cannot be made here is asked for again at the
/// dispatch, as without the switch.
pub(crate) fn ahead(p: &crate::pipeline::host::HostPipeline) {
    if !ahead_on() || !any_on() || !p.compute {
        return;
    }
    let Some(i) = p.stages.first().and_then(|s| index_of(&s.shader.hash)) else { return };
    if mode(i) == Mode::Off || static_keys(i, p).is_err() {
        return;
    }
    let (pso_of, root_of) = (p.pso.as_raw() as usize, p.root.as_raw() as usize);
    for variant in variants_of(mode(i), NATIVES[i].contract.konst.is_some()) {
        let began = std::time::Instant::now();
        let same = |m: &Made| m.pso_of == pso_of && m.root_of == root_of && m.variant == variant;
        if add_unlocked(&MADE, same, || create(i, variant, p)) {
            tracing::info!(
                program = NATIVES[i].hash,
                variant,
                ms = began.elapsed().as_millis() as u64,
                "native compute: made ahead of its first dispatch (LARP_NATIVE_AHEAD)"
            );
        }
    }
}

/// The compare variant of a check mode.
pub(crate) fn compare_variant(i: usize) -> Option<&'static str> {
    mode(i).compare()
}

/// What the indirect path does with a native candidate (DC-NATIVE-2): the title's records, parts
/// and group base stay as they are; only the bound pipeline changes. The dispatch's shape is the
/// record's, on the card, unknown here: the native code covers any group count (it derives its
/// outputs from the group id and the group base, as the console program does).
pub(crate) enum Indirect {
    /// Not a candidate, or a counted refusal: the translation runs as ever.
    No,
    /// Bind this PSO before the execution (switch `1` / `exact`). `konst`: the constants ring a
    /// prepass was recorded into (DC-NATIVE-3), given back after the execution
    /// (`barriers::constants_read`).
    Run { i: usize, pso: ID3D12PipelineState, konst: Option<ID3D12Resource> },
    /// The translation's execution first (the title keeps its result), then this check variant's,
    /// the check word in the user-data dword `dword` of root parameter `param`; `konst` as above,
    /// after the check variant's execution.
    Check { i: usize, pso: ID3D12PipelineState, param: u32, dword: u32, word: u32, number: u32, scratch: ID3D12Resource, konst: Option<ID3D12Resource> },
}

pub(crate) fn variant(i: usize) -> &'static str {
    mode(i).variant()
}

// --- Check mode ------------------------------------------------------------------------------

/// The scratch (`Pool::Diagnostics`, mapped): 1024 records of 64 bytes, then the native results
/// of a dispatch, 8 KiB a group (the HLSL's layout).
pub(crate) const SCRATCH_BYTES: u64 = 64 << 20;
const RECORDS: u64 = 1024;
const RECORD_BYTES: u64 = 64;
pub(crate) const GROUP_BYTES: u64 = 256 * 4 * 8;

struct Scratch {
    buffer: ID3D12Resource,
    data: usize,
}
// SAFETY: the mapping is read only through volatile reads of records the card finished with.
unsafe impl Send for Scratch {}
unsafe impl Sync for Scratch {}

static SCRATCH: OnceLock<Option<Scratch>> = OnceLock::new();

/// The scratch buffer, made at the first check.
pub(crate) fn scratch() -> Option<ID3D12Resource> {
    SCRATCH
        .get_or_init(|| {
            let host = crate::host::host()?;
            let (buffer, data) = host.shared_buffer(crate::hostmem::Pool::Diagnostics, SCRATCH_BYTES)?;
            // SAFETY: the mapping is the buffer's whole size; nothing ran with it yet.
            unsafe { std::ptr::write_bytes(data, 0, (RECORDS * RECORD_BYTES) as usize) };
            Some(Scratch { buffer, data: data as usize })
        })
        .as_ref()
        .map(|s| s.buffer.clone())
}

// --- The prepass's constants (DC-NATIVE-3) ------------------------------------------------------

/// One prepass's region: room for 1024 dwords (tools/native-gen asserts a program fits), a whole
/// number of 256-byte constant-buffer placements.
pub(crate) const KONST_BYTES: u64 = 4096;
/// Regions in the ring. A region is written again 4096 native dispatches later; between, every
/// list in which the earlier main pass read it has run (a list boundary orders all its accesses
/// before the next list's, and a frame holds a few such dispatches), so no read of a region
/// overlaps its next write. Within one list the regions of consecutive dispatches differ.
const KONST_REGIONS: u64 = 4096;

static KONST: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
static KONST_NEXT: AtomicU64 = AtomicU64::new(0);

/// The next region of the constants ring (a card buffer, `Pool::Diagnostics`, made at the first
/// ask): the buffer and the region's byte offset.
pub(crate) fn konst_region() -> Option<(ID3D12Resource, u64)> {
    let buffer = KONST
        .get_or_init(|| crate::host::host()?.uav_buffer(crate::hostmem::Pool::Diagnostics, KONST_BYTES * KONST_REGIONS))
        .clone()?;
    let n = KONST_NEXT.fetch_add(1, Relaxed) % KONST_REGIONS;
    Some((buffer, n * KONST_BYTES))
}

/// A prepass made ready for one dispatch (`draw.rs` `native_konst`): its PSO, the region of the
/// ring it fills, the two slots naming that region (a raw UAV for the prepass, a CBV for the
/// program) and the user-data dword that carries them.
pub(crate) struct Konst {
    pub(crate) prepass: ID3D12PipelineState,
    pub(crate) buffer: ID3D12Resource,
    pub(crate) uav: u32,
    pub(crate) cbv: u32,
    pub(crate) dword: u32,
}

/// Whether a dispatch of `x` by `y` groups fits the scratch.
pub(crate) fn fits(x: u32, y: u32) -> bool {
    RECORDS * RECORD_BYTES + u64::from(x) * u64::from(y) * GROUP_BYTES <= SCRATCH_BYTES
}

/// A check recorded and not yet read: its number, groups, the present it was recorded at.
struct Pending {
    program: usize,
    number: u32,
    groups: u32,
    at: u64,
}

/// What the checks read since the last line. `payloads` is the half form's NaN-payload count and
/// the texel form's both-NaN count (record word 9); `max_ulp` the half form's, `max_rel` the texel
/// form's largest relative difference (record word 7, float bits).
#[derive(Default, Clone, Copy)]
struct Seen {
    read: u64,
    unlanded: u64,
    incomplete: u64,
    elements: u64,
    equal: u64,
    within: u64,
    beyond: u64,
    classes: u64,
    payloads: u64,
    max_ulp: u32,
    max_rel: f32,
    max_abs: f32,
    /// The texel form's record words 10-12: values that are a NaN, an infinity, a denormal or -0 on
    /// either side; values at the view's first or last row or column, and how many of those differ.
    special: u64,
    border: u64,
    border_differ: u64,
    /// Words 13-15 of the last record with a difference: the texel (x | y << 16), the translation's
    /// bits and the native code's.
    at: Option<[u32; 3]>,
}

impl Seen {
    const NONE: Seen = Seen {
        read: 0,
        unlanded: 0,
        incomplete: 0,
        elements: 0,
        equal: 0,
        within: 0,
        beyond: 0,
        classes: 0,
        payloads: 0,
        max_ulp: 0,
        max_rel: 0.0,
        max_abs: 0.0,
        special: 0,
        border: 0,
        border_differ: 0,
        at: None,
    };

    /// Adds `s`: the counts summed, the largest differences kept, the newest place.
    fn add(&mut self, s: &Seen) {
        self.read += s.read;
        self.unlanded += s.unlanded;
        self.incomplete += s.incomplete;
        self.elements += s.elements;
        self.equal += s.equal;
        self.within += s.within;
        self.beyond += s.beyond;
        self.classes += s.classes;
        self.payloads += s.payloads;
        self.max_ulp = self.max_ulp.max(s.max_ulp);
        self.max_rel = self.max_rel.max(s.max_rel);
        self.max_abs = self.max_abs.max(s.max_abs);
        self.special += s.special;
        self.border += s.border;
        self.border_differ += s.border_differ;
        self.at = s.at.or(self.at);
    }

    /// Adds a record that landed (native_check.hlsli; the half form's compare leaves words 10-15 zero).
    fn record(&mut self, kind: &CheckKind, r: &[u32; 16]) {
        let mut one = Seen {
            read: 1,
            elements: u64::from(r[2]),
            equal: u64::from(r[3]),
            within: u64::from(r[4]),
            beyond: u64::from(r[5]),
            classes: u64::from(r[6]),
            max_abs: f32::from_bits(r[8]),
            payloads: u64::from(r[9]),
            ..Seen::NONE
        };
        match kind {
            CheckKind::Half { .. } => one.max_ulp = r[7],
            CheckKind::Texel { .. } => {
                one.max_rel = f32::from_bits(r[7]);
                (one.special, one.border, one.border_differ) = (u64::from(r[10]), u64::from(r[11]), u64::from(r[12]));
                // (word 13 is the texel + 1 in its x half: 0 is none)
                one.at = (r[13] != 0).then(|| [r[13] - 1, r[14], r[15]]);
            }
        }
        self.add(&one);
    }

    /// What the texel form adds to a run's line: the edge cases, and one place that differs.
    fn edges_text(&self) -> String {
        let place = self.at.map_or_else(String::new, |[at, h, n]| {
            format!(", a difference at {},{}: {:e} [{h:08x}] native {:e} [{n:08x}]", at & 0xffff, at >> 16, f32::from_bits(h), f32::from_bits(n))
        });
        format!("equal {} classes {} max abs {:e}, NaN/inf/denormal/-0 {}, border {} differ {}{place}",
            self.equal, self.classes, self.max_abs, self.special, self.border, self.border_differ)
    }
}

struct CheckState {
    next: u32,
    pending: std::collections::VecDeque<Pending>,
    /// By program: one program's differences are not another's.
    seen: [Seen; NATIVES.len()],
    total: [Seen; NATIVES.len()],
}

static CHECKS: Mutex<CheckState> =
    Mutex::new(CheckState { next: 0, pending: std::collections::VecDeque::new(), seen: [Seen::NONE; NATIVES.len()], total: [Seen::NONE; NATIVES.len()] });

/// Presents after which a check's record is read: the card has run the list by then (the layer
/// never runs that many frames ahead); a record whose number is not the check's is counted as
/// not landed, never as clean.
const READ_AFTER: u64 = 8;

/// A new check's number (the record it writes is `number % 1024`). The record is cleared here:
/// the texel check variant accumulates into it with atomics (`native_check.hlsli`). A record
/// rewritten 1024 checks later while its old check is still pending is read as not landed, never
/// as clean (the number does not match).
pub(crate) fn check_number(i: usize) -> u32 {
    let mut c = CHECKS.lock().unwrap_or_else(|e| e.into_inner());
    let n = c.next;
    c.next = c.next.wrapping_add(1);
    let _ = i;
    if let Some(Some(s)) = SCRATCH.get() {
        let at = (u64::from(n) % RECORDS * RECORD_BYTES) as usize;
        // SAFETY: inside the mapping's records; the card finished the check that wrote this slot
        // 1024 checks ago (READ_AFTER presents, a few checks a frame) or its number will not match.
        unsafe { std::ptr::write_bytes((s.data + at) as *mut u8, 0, RECORD_BYTES as usize) };
        if mode(i) == Mode::History {
            // SAFETY: as above, the same number's counts, past the records and inside the mapping.
            unsafe { std::ptr::write_bytes((s.data + history_at(n)) as *mut u8, 0, HISTORY_BYTES) };
        }
    }
    n
}

/// Where check `number`'s history counts are in the scratch, and their size (native_history.hlsli).
fn history_at(number: u32) -> usize {
    (RECORDS * RECORD_BYTES) as usize + number as usize % RECORDS as usize * HISTORY_BYTES
}
const HISTORY_BYTES: usize = 1024;
/// The regions counted: the whole picture, and the places of the test scene that shimmer.
const HISTORY_REGIONS: [&str; 4] = ["all", "underside", "pier cap", "far caps"];
const HISTORY_CUTS: [&str; 7] = ["tile", "pixel", "slope", "responsive", "reprojection", "count", "nothing"];
const _: () = assert!(HISTORY_REGIONS.len() * 256 == HISTORY_BYTES);

/// What a record's first dword is for check `number`: the half form sends the whole number, the
/// texel form (and the history) its low 11 bits beside the slot.
fn record_tag(kind: &CheckKind, number: u32) -> u32 {
    match kind {
        CheckKind::Half { .. } => number.wrapping_add(1),
        CheckKind::Texel { .. } => (number & 0x7ff) + 1,
    }
}

/// One region's 64 counts (native_history.hlsli) as a line's text; none where it has no surface.
fn history_text(c: &[u32]) -> Option<String> {
    let of = |n: u32, d: u32| f64::from(n) / f64::from(d.max(1));
    let mean = |i: usize, d: u32| of(c[i], d) / 256.0;
    let (pixels, found, weighed) = (c[0], c[1], c[2]);
    if pixels == 0 {
        return None;
    }
    let shares = |counts: &[u32], d: u32| counts.iter().map(|&n| format!("{:.0}", 100.0 * of(n, d))).collect::<Vec<_>>().join(" ");
    let cuts: Vec<String> =
        HISTORY_CUTS.iter().zip(&c[10..17]).map(|(name, &n)| format!("{name} {:.0}%", 100.0 * of(n, found))).collect();
    Some(format!(
        "{pixels} px, with a history {:.1}%, weighed by the three terms {:.1}% | frames kept {:.2}, without the three \
         terms {:.2}, count before {:.2} | tile {:.3} (^4 {:.3}) pixel {:.3} slope {:.3} responsive {:.3} reprojection \
         {:.3} | cut most by {} | kept 1..16 %: {} | without 1..16 %: {} | tile eighths %: {}",
        100.0 * of(found, pixels),
        100.0 * of(weighed, found),
        of(c[17], pixels),
        of(c[18], found),
        of(c[9], found),
        mean(3, weighed),
        mean(4, weighed),
        mean(5, weighed),
        mean(6, weighed),
        mean(7, found),
        mean(8, found),
        cuts.join(", "),
        shares(&c[32..48], pixels),
        shares(&c[48..64], found),
        shares(&c[24..32], weighed),
    ))
}

/// Logs the history counts of check `number`, recorded at present `at`, in the first 64 presents of
/// every 256 (as `crate::probewords`).
fn history_lines(data: usize, number: u32, at: u64) {
    if at % 256 >= 64 {
        return;
    }
    for (k, region) in HISTORY_REGIONS.iter().enumerate() {
        // SAFETY: inside the mapping; the card wrote this number's counts lists ago (its tag matched).
        let c: Vec<u32> =
            (0..64).map(|w| unsafe { std::ptr::read_volatile((data + history_at(number) + 256 * k + 4 * w) as *const u32) }).collect();
        if let Some(text) = history_text(&c) {
            tracing::info!("probe history: present {at} {region}: {text}");
        }
    }
}

/// A check was recorded (the three dispatches went into the list).
pub(crate) fn checked(i: usize, number: u32, groups: u32) {
    COUNTS[i].checked.fetch_add(1, Relaxed);
    let mut c = CHECKS.lock().unwrap_or_else(|e| e.into_inner());
    // A record is rewritten 1024 checks later: older pending ones are read as they are.
    c.pending.push_back(Pending { program: i, number, groups, at: crate::queue::presented() });
}

fn read_records(c: &mut CheckState, now: u64) {
    let Some(Some(s)) = SCRATCH.get() else { return };
    while let Some(p) = c.pending.front() {
        if p.at + READ_AFTER > now && c.pending.len() < RECORDS as usize / 2 {
            break;
        }
        let p = c.pending.pop_front().expect("front");
        let _ = p.program;
        let at = (u64::from(p.number) % RECORDS * RECORD_BYTES) as usize;
        let mut r = [0u32; 16];
        for (k, w) in r.iter_mut().enumerate() {
            // SAFETY: inside the mapping's records; the card wrote it lists ago (or is writing it:
            // then its number or group count does not match and it is not taken).
            *w = unsafe { std::ptr::read_volatile((s.data + at + 4 * k) as *const u32) };
        }
        if r[0] != record_tag(&NATIVES[p.program].contract.check, p.number) {
            c.seen[p.program].unlanded += 1;
            continue;
        }
        // groups 0: an indirect dispatch, its count on the card, unknown here; at least one group
        // must have run (a record of zero groups is not an observation).
        if (p.groups != 0 && r[1] != p.groups) || (p.groups == 0 && r[1] == 0) {
            c.seen[p.program].incomplete += 1;
            continue;
        }
        if mode(p.program) == Mode::History {
            history_lines(s.data, p.number, p.at);
            c.seen[p.program].read += 1;
            continue;
        }
        c.seen[p.program].record(&NATIVES[p.program].contract.check, &r);
    }
}

/// One line per present with native compute on: the admission breakdown and the checks read.
fn report(force: bool) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::queue::presented();
    let last = LAST.load(Relaxed);
    if !force && now == last {
        return;
    }
    if LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    graphics_report();
    let mut c = CHECKS.lock().unwrap_or_else(|e| e.into_inner());
    read_records(&mut c, now);
    let seen = std::mem::replace(&mut c.seen, [Seen::NONE; NATIVES.len()]);
    for (t, s) in c.total.iter_mut().zip(&seen) {
        t.add(s);
    }
    let total = c.total;
    drop(c);
    for (i, n) in NATIVES.iter().enumerate() {
        let m = mode(i);
        if m == Mode::Off {
            continue;
        }
        if !force && !m.checks() && now % 300 != 0 {
            continue;
        }
        let (s, t) = (&seen[i], &total[i]);
        let k = &COUNTS[i];
        let candidates = k.candidates.load(Relaxed);
        let native = k.native.load(Relaxed);
        let checked = k.checked.load(Relaxed);
        let refused: Vec<u64> = k.refused.iter().map(|r| r.load(Relaxed)).collect();
        let refused_sum: u64 = refused.iter().sum();
        let unaccounted = candidates as i64 - (native + checked + refused_sum) as i64;
        let reasons: Vec<String> =
            refused.iter().zip(REFUSAL_NAMES).filter(|(r, _)| **r > 0).map(|(r, w)| format!("{w} {r}")).collect();
        let check = if m == Mode::History {
            static NOTHING: std::sync::Once = std::sync::Once::new();
            if checked >= 600 && t.read == 0 {
                NOTHING.call_once(|| {
                    tracing::error!("probe history: NOTHING READ: {checked} dispatches were counted and no record came back");
                });
            }
            format!("; history records read {} (not landed {}, incomplete {}); run: {}", s.read, s.unlanded, s.incomplete, t.read)
        } else if m.checks() {
            match n.contract.check {
                CheckKind::Half { tol_ulp } => format!(
                    "; check frame {now}: records read {} (not landed {}, incomplete {}), halves {} equal {} within {} beyond {} \
                     (class changes {}, NaN payloads {}), max ulp {} max abs {:e}; run: records {} halves {} beyond {} max ulp {} (tolerance {})",
                    s.read, s.unlanded, s.incomplete, s.elements, s.equal, s.within, s.beyond, s.classes, s.payloads,
                    s.max_ulp, s.max_abs, t.read, t.elements, t.beyond, t.max_ulp,
                    if m.bits() { 0 } else { tol_ulp }
                ),
                CheckKind::Texel { tol_rel, tol_abs, .. } => format!(
                    "; check frame {now}: records read {} (not landed {}, incomplete {}), values {} equal {} within {} beyond {} \
                     (class changes {}, both NaN {}), max rel {:e} max abs {:e}; run: records {} values {} beyond {} max rel {:e} (tolerance rel {:e} abs {:e}) {}",
                    s.read, s.unlanded, s.incomplete, s.elements, s.equal, s.within, s.beyond, s.classes, s.payloads,
                    s.max_rel, s.max_abs, t.read, t.elements, t.beyond, t.max_rel,
                    if m.bits() { 0.0 } else { tol_rel },
                    if m.bits() { 0.0 } else { tol_abs },
                    t.edges_text()
                ),
            }
        } else {
            String::new()
        };
        tracing::info!(
            "native compute {} ({:?}): candidates {candidates} = native {native} + checked {checked} + translation {refused_sum} [{}], unaccounted {unaccounted}{check}",
            n.hash,
            m,
            reasons.join(", ")
        );
    }
}

// ---- DC-NATIVE-3: graphics stages ----------------------------------------------------------------------------

/// A native graphics program: stage `stage` (`pixel` or `mesh`) of program `hash`, run in every host pipeline that
/// contains it (`pipeline::host::HostPipeline::new`). Only that stage's code bytes change: the root signature, every
/// binding and the graphics state stay the translation's (the native is generated from the translation, so it binds
/// what the translation binds). A pipeline's name on disk hashes its stages' code (`pipeline::blobs::name`), so a
/// switch turned on rebuilds only the pipelines that contain its program, never the others and never the shader
/// cache. No check mode: a pixel program cannot run beside its translation in one pipeline (an in-game check needs a
/// second draw into scratch targets: I_Lim, cost); the gate is the device differential. `LARP_NATIVE_<HASH>=0|1|exact`,
/// read at launch, default 0 = the translation's bytes = the pipelines and their names as before.
pub(crate) struct GraphicsNative {
    pub(crate) hash: &'static str,
    pub(crate) stage: &'static str,
    pub(crate) switch: &'static str,
}

/// Empty until the first graphics program passes its device differential (note DC-NATIVE-3 sec. 3: the decompile
/// route stops at two constructs SPIRV-Cross's HLSL output cannot write, I_Lim of that tool).
pub(crate) static GRAPHICS: &[GraphicsNative] = &[];

/// What [`graphics_code`] decided for one stage of one pipeline being made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GraphicsPick {
    /// No native program is listed for this stage's program (not a candidate).
    NotListed,
    /// Candidate, switch off.
    Off,
    /// Candidate, its quad-mask variant (the translation's own variant of the pixel stage): not replaced.
    Quad,
    /// Candidate, no variant built for this heap size, or a check mode asked (graphics have none).
    Missing,
    /// Candidate, the driver refused the pipeline with the native code earlier: the translation's from then on.
    Failed,
    /// Candidate, the native code runs.
    Native,
}

struct GraphicsCounts {
    candidates: AtomicU64,
    native: AtomicU64,
    off: AtomicU64,
    quad: AtomicU64,
    missing: AtomicU64,
    failed: AtomicU64,
    /// Pipelines the driver refused with the native code (each then made again with the translation's).
    refused: AtomicU64,
}

static GRAPHICS_COUNTS: [GraphicsCounts; GRAPHICS.len()] = [const {
    GraphicsCounts {
        candidates: AtomicU64::new(0),
        native: AtomicU64::new(0),
        off: AtomicU64::new(0),
        quad: AtomicU64::new(0),
        missing: AtomicU64::new(0),
        failed: AtomicU64::new(0),
        refused: AtomicU64::new(0),
    }
}; GRAPHICS.len()];

static GRAPHICS_FAILED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// The switch of graphics program `i`, read once: `1`/`exact` run; a check mode is not offered (logged, off).
fn graphics_mode(i: usize) -> Mode {
    static MODES: OnceLock<Vec<Mode>> = OnceLock::new();
    MODES.get_or_init(|| {
        GRAPHICS
            .iter()
            .map(|n| {
                let m = Mode::parse(std::env::var(n.switch).ok().as_deref());
                if m.checks() {
                    tracing::warn!(program = n.hash, switch = n.switch, "native graphics: no check mode, the translation runs");
                    return Mode::Off;
                }
                if m != Mode::Off {
                    tracing::info!(program = n.hash, stage = n.stage, switch = n.switch, mode = ?m, "native graphics: on");
                }
                m
            })
            .collect()
    })[i]
}

/// The pure choice behind [`graphics_code`], over a table, a program list and the switches given.
fn graphics_pick(
    table: &[GraphicsNative],
    programs: &[(&str, &str, u32, &'static [u8])],
    mode: impl Fn(usize) -> Mode,
    failed: &[usize],
    heap: u32,
    hash: &str,
    stage: &str,
    quad: bool,
) -> (Option<usize>, GraphicsPick, Option<&'static [u8]>) {
    let Some(i) = table.iter().position(|n| n.hash == hash && n.stage == stage) else {
        return (None, GraphicsPick::NotListed, None);
    };
    let m = mode(i);
    if m == Mode::Off {
        return (Some(i), GraphicsPick::Off, None);
    }
    if quad {
        return (Some(i), GraphicsPick::Quad, None);
    }
    if failed.contains(&i) {
        return (Some(i), GraphicsPick::Failed, None);
    }
    match programs.iter().find(|(h, v, s, _)| *h == hash && *v == m.variant() && *s == heap) {
        Some((.., d)) => (Some(i), GraphicsPick::Native, Some(*d)),
        None => (Some(i), GraphicsPick::Missing, None),
    }
}

/// The code a stage of a host pipeline being made runs: the native program's when one is listed for it, switched
/// on, built for the view heap in use and not refused by the driver before; else `translated` (the same bytes as
/// before: the default path is byte-identical). Every listed program's pipelines are counted (candidates = native +
/// off + quad + missing + failed). Returns the program's index when its native code was chosen.
pub(crate) fn graphics_code<'a>(hash: &str, stage: &str, quad: bool, translated: &'a [u8]) -> (&'a [u8], Option<usize>) {
    if GRAPHICS.is_empty() {
        return (translated, None);
    }
    let failed = GRAPHICS_FAILED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let heap = larp_shader::emit::view_heap_limit().wrapping_add(1);
    let (i, pick, code) = graphics_pick(GRAPHICS, PROGRAMS, graphics_mode, &failed, heap, hash, stage, quad);
    let Some(i) = i else { return (translated, None) };
    let k = &GRAPHICS_COUNTS[i];
    k.candidates.fetch_add(1, Relaxed);
    // The admission line prints from here too: with only graphics natives on, no compute candidate would print it.
    report(false);
    match pick {
        GraphicsPick::Native => {
            k.native.fetch_add(1, Relaxed);
            return (code.unwrap_or(translated), Some(i));
        }
        GraphicsPick::Off => k.off.fetch_add(1, Relaxed),
        GraphicsPick::Quad => k.quad.fetch_add(1, Relaxed),
        GraphicsPick::Missing => k.missing.fetch_add(1, Relaxed),
        GraphicsPick::Failed => k.failed.fetch_add(1, Relaxed),
        GraphicsPick::NotListed => 0,
    };
    (translated, None)
}

/// The driver refused a pipeline made with graphics program `i`'s native code: from now on its pipelines take the
/// translation's code (the caller makes this one again). Counted and logged.
pub(crate) fn graphics_refused(i: usize) {
    GRAPHICS_COUNTS[i].refused.fetch_add(1, Relaxed);
    // The pipeline's native pick was counted; it is made again with the translation's code, which counts it as failed.
    GRAPHICS_COUNTS[i].native.fetch_sub(1, Relaxed);
    GRAPHICS_COUNTS[i].candidates.fetch_sub(1, Relaxed);
    let mut f = GRAPHICS_FAILED.lock().unwrap_or_else(|e| e.into_inner());
    if !f.contains(&i) {
        f.push(i);
        tracing::warn!(program = GRAPHICS[i].hash, stage = GRAPHICS[i].stage, "native graphics: the driver refused a pipeline with it; the translation runs from now on");
    }
}

/// One line per listed graphics program whose switch is on: pipelines made = native + each reason the translation ran.
fn graphics_report() {
    for (i, n) in GRAPHICS.iter().enumerate() {
        if graphics_mode(i) == Mode::Off {
            continue;
        }
        let k = &GRAPHICS_COUNTS[i];
        let (c, nat, off, quad, miss, fail, refused) = (
            k.candidates.load(Relaxed),
            k.native.load(Relaxed),
            k.off.load(Relaxed),
            k.quad.load(Relaxed),
            k.missing.load(Relaxed),
            k.failed.load(Relaxed),
            k.refused.load(Relaxed),
        );
        let unaccounted = c as i64 - (nat + off + quad + miss + fail) as i64;
        tracing::info!(
            "native graphics {} {} ({:?}): pipelines {c} = native {nat} + translation [off {off}, quad {quad}, no variant {miss}, refused before {fail}], unaccounted {unaccounted}; driver refusals {refused}",
            n.hash,
            n.stage,
            graphics_mode(i)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// MEM-STALL-1: on unless set to anything but `1` (default since 2026-12-13, user decision),
    /// and what is made ahead is what a dispatch asks [`pso`] for.
    #[test]
    fn ahead_is_on_by_default_and_names_what_a_dispatch_asks_for() {
        for v in [Some(""), Some("0"), Some("on"), Some("11")] {
            assert!(!ahead_of(v), "{v:?}");
        }
        assert!(ahead_of(Some(" 1 ")));
        assert!(ahead_of(None), "unset: on");
        assert!(variants_of(Mode::Off, true).is_empty(), "a program that is off makes nothing");
        assert_eq!(variants_of(Mode::Fused, false), ["fused"]);
        assert_eq!(variants_of(Mode::Fused, true), ["fused", "prepass"]);
        assert_eq!(variants_of(Mode::Exact, true), ["exact"]);
        assert_eq!(variants_of(Mode::Check, true), ["check", "compare", "prepass"]);
    }

    /// `LARP_NATIVE_AHEAD`'s three cases since 2026-12-13: unset on, `1` on as it was, `0` off
    /// (the old default: made at the first dispatch). Must fail with the old default (unset off)
    /// or with `0` read as on.
    #[test]
    fn native_ahead_is_on_unless_set_to_off() {
        assert!(ahead_of(None), "unset: on");
        assert!(ahead_of(Some("1")), "`1`, the user's launcher: on");
        assert!(!ahead_of(Some("0")), "`0`: off, as unset was before");
    }

    /// MEM-STALL-1: while one is made ahead, a recording thread still finds the others. Negative
    /// control: made under the lock, as [`pso`] does at a first dispatch, it cannot look.
    #[test]
    fn made_ahead_without_holding_the_store() {
        let store = Mutex::new(vec![1]);
        let mut free = false;
        assert!(add_unlocked(&store, |&x| x == 2, || {
            free = store.try_lock().is_ok_and(|s| s.contains(&1));
            Some(2)
        }));
        assert!(free, "the store was locked while the pipeline was made");
        assert!(!add_unlocked(&store, |&x| x == 2, || panic!("made twice")));
        assert!(!add_unlocked(&store, |&x| x == 3, || None), "a refused one is not kept");
        assert_eq!(*store.lock().unwrap(), [1, 2]);

        let held = store.lock().unwrap();
        assert!(store.try_lock().is_err(), "must fail: made under the lock, the others are out of reach");
        drop(held);
    }

    /// DC-NATIVE-3 graphics: the choice per stage, every outcome reachable, and the default is the translation's.
    #[test]
    fn graphics_pick_outcomes() {
        static CODE: [u8; 4] = [1, 2, 3, 4];
        let table = [GraphicsNative { hash: "00000000000000aa", stage: "pixel", switch: "LARP_NATIVE_TEST_AA" }];
        let programs: [(&str, &str, u32, &'static [u8]); 1] = [("00000000000000aa", "fused", 1_000_000, &CODE)];
        let on = |_: usize| Mode::Fused;
        let off = |_: usize| Mode::Off;
        let pick = |mode: &dyn Fn(usize) -> Mode, failed: &[usize], heap: u32, hash: &str, stage: &str, quad: bool| {
            let (i, p, d) = graphics_pick(&table, &programs, mode, failed, heap, hash, stage, quad);
            (i, p, d.map(|d| d.len()))
        };
        assert_eq!(pick(&on, &[], 1_000_000, "00000000000000bb", "pixel", false), (None, GraphicsPick::NotListed, None));
        assert_eq!(pick(&on, &[], 1_000_000, "00000000000000aa", "mesh", false), (None, GraphicsPick::NotListed, None));
        assert_eq!(pick(&off, &[], 1_000_000, "00000000000000aa", "pixel", false), (Some(0), GraphicsPick::Off, None));
        assert_eq!(pick(&on, &[], 1_000_000, "00000000000000aa", "pixel", true), (Some(0), GraphicsPick::Quad, None));
        assert_eq!(pick(&on, &[0], 1_000_000, "00000000000000aa", "pixel", false), (Some(0), GraphicsPick::Failed, None));
        assert_eq!(pick(&on, &[], 2_097_152, "00000000000000aa", "pixel", false), (Some(0), GraphicsPick::Missing, None));
        assert_eq!(pick(&|_| Mode::Exact, &[], 1_000_000, "00000000000000aa", "pixel", false), (Some(0), GraphicsPick::Missing, None));
        assert_eq!(pick(&on, &[], 1_000_000, "00000000000000aa", "pixel", false), (Some(0), GraphicsPick::Native, Some(4)));
    }

    /// The shipping table: with nothing listed, every stage keeps the translation's bytes, the same slice.
    #[test]
    fn graphics_default_is_the_translation() {
        let t = [9u8, 8, 7];
        let (code, i) = graphics_code("df4b2c7798c14c90", "mesh", false, &t);
        assert!(std::ptr::eq(code, &t[..]) && i.is_none());
        for n in GRAPHICS {
            assert!(matches!(n.stage, "pixel" | "mesh"), "{}: graphics natives are pixel or mesh", n.hash);
            assert!(NATIVES.iter().all(|c| c.switch != n.switch), "{}: a switch of its own", n.switch);
        }
    }

    #[test]
    fn switch_values() {
        assert_eq!(Mode::parse(None), Mode::Off);
        assert_eq!(Mode::parse(Some("0")), Mode::Off);
        // Unset: on for the programs made on by default (21 Dec), off for the others; a value given wins.
        for s in ON_UNSET {
            assert!(NATIVES.iter().any(|n| n.switch == s), "{s} is a native program's switch");
            assert_eq!(Mode::parse(native_value(s, None).as_deref()), Mode::Fused, "{s}");
            assert_eq!(Mode::parse(native_value(s, Some("0".into())).as_deref()), Mode::Off, "{s}");
        }
        assert_eq!(Mode::parse(native_value("LARP_NATIVE_8BBCBDA6", None).as_deref()), Mode::Off);
        assert_eq!(Mode::parse(Some("garbage")), Mode::Off);
        assert_eq!(Mode::parse(Some("1")), Mode::Fused);
        assert_eq!(Mode::parse(Some(" EXACT ")), Mode::Exact);
        assert_eq!(Mode::parse(Some("check")), Mode::Check);
        assert_eq!(Mode::parse(Some("check-exact")), Mode::CheckExact);
        assert_eq!(Mode::parse(Some("check-bits")), Mode::CheckBits);
        // The bits of the code `1` runs: its variant is not the unfused one, its compare has no tolerance.
        assert!(Mode::CheckBits.checks() && Mode::CheckBits.konst() && Mode::CheckBits.bits() && !Mode::Check.bits());
        assert_eq!(variants_of(Mode::CheckBits, true), ["check-bits", "compare-exact", "prepass"]);
        assert_eq!(Mode::parse(Some("history")), Mode::History);
        assert!(Mode::History.checks() && !Mode::History.konst() && Mode::History.compare().is_none());
        assert_eq!(variants_of(Mode::History, false), ["history"]);
        assert_eq!(Mode::Check.compare(), Some("compare"));
        assert_eq!(Mode::Fused.compare(), None);
        assert_eq!((Mode::parse(Some("root")), Mode::parse(Some("root-check"))), (Mode::Root, Mode::RootCheck));
        assert!(!Mode::Root.checks() && Mode::RootCheck.checks() && Mode::RootCheck.bits());
        assert_eq!((variants_of(Mode::Root, false), variants_of(Mode::RootCheck, false)), (vec!["root"], vec!["root-check"]));
    }

    /// Every variant the dispatch path asks for is in the build's table, for both heap sizes.
    /// The texel programs have no compare variant: their check variant compares in place.
    #[test]
    fn every_variant_is_built() {
        for n in NATIVES {
            let variants: &[&str] = match n.contract.check {
                CheckKind::Half { .. } => &["fused", "exact", "check", "check-exact", "check-bits", "compare", "compare-exact"],
                CheckKind::Texel { .. } => &["fused", "exact", "check", "check-exact", "check-bits"],
            };
            let prepass: &[&str] = if n.contract.konst.is_some() { &["prepass"] } else { &[] };
            let history: &[&str] = if n.hash == "34fb51b8a0312e82" { &["history"] } else { &[] };
            assert_eq!(PROGRAMS.iter().any(|(h, w, ..)| *h == n.hash && *w == "history"), !history.is_empty(), "{}", n.hash);
            let root: &[&str] = if ROOTED.iter().any(|r| r.hash == n.hash) { &["root", "root-check"] } else { &[] };
            assert_eq!(PROGRAMS.iter().any(|(h, w, ..)| *h == n.hash && *w == "root"), !root.is_empty(), "{}", n.hash);
            for v in variants.iter().chain(prepass).chain(history).chain(root) {
                for heap in [1_000_000u32, 2_097_152] {
                    let d = PROGRAMS.iter().find(|(h, w, s, _)| *h == n.hash && *w == *v && *s == heap);
                    let d = d.unwrap_or_else(|| panic!("{} {v} {heap}: not built", n.hash));
                    assert_eq!(&d.3[..4], b"DXBC", "{} {v} {heap}: not a container", n.hash);
                }
            }
        }
    }

    /// The contract of f8425d3c is what the translator gives it (rc translation of the program:
    /// table at user-data dword 4, t252, three half places), and a changed interface is refused.
    #[test]
    fn interface_check_refuses_another_layout() {
        let c = &NATIVES[0].contract;
        let mut t = larp_shader::emit::HostShader {
            direct_constants: Vec::new(),
            static_views: Vec::new(),
            stage: larp_shader::HwStage::Cs,
            dxil: Vec::new(),
            user_data: vec![larp_shader::emit::UserData { index: 4, slot: 0, root: RootType::Table, dword: 0 }],
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: vec![larp_shader::emit::SLOT_TABLES],
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: vec![(0, 16), (0, 0), (0, 8)],
            half_accesses: 16,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        };
        assert!(interface_holds(c, &t));
        t.half_views.pop();
        assert!(!interface_holds(c, &t), "a missing half place");
        t.half_views.push((0, 8));
        t.user_data[0].index = 5;
        assert!(!interface_holds(c, &t), "the table at another dword");
        t.user_data[0].index = 4;
        t.root_uavs.push(3);
        assert!(!interface_holds(c, &t), "a root UAV");
    }

    /// The texel contract (34fb51b8, the probe resolve): two tables at dwords 4/5, two immediate
    /// samplers, no half places; the check dword (6) is one its translation does not read. A changed
    /// sampler word, a moved table or an extra user-data dword is refused, not guessed.
    #[test]
    fn texel_contract_refuses_another_layout() {
        let c = &NATIVES[1].contract;
        let mut t = larp_shader::emit::HostShader {
            direct_constants: Vec::new(),
            static_views: Vec::new(),
            stage: larp_shader::HwStage::Cs,
            dxil: Vec::new(),
            user_data: vec![
                larp_shader::emit::UserData { index: 4, slot: 0, root: RootType::Table, dword: 0 },
                larp_shader::emit::UserData { index: 5, slot: 1, root: RootType::Table, dword: 0 },
            ],
            samplers: vec![[146, 12582912, 335544320, 0], [146, 12582912, 340787200, 0]],
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: vec![larp_shader::emit::SLOT_TABLES, larp_shader::emit::SLOT_SHIFTS],
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        };
        assert!(interface_holds(c, &t));
        let CheckKind::Texel { dword, .. } = c.check else { panic!("34fb51b8 checks texels") };
        assert!(!t.user_data.iter().any(|u| u.index == dword), "the check dword is read by the translation");
        t.samplers[0][2] = 0;
        assert!(!interface_holds(c, &t), "another sampler word");
        t.samplers[0][2] = 335544320;
        t.user_data[1].index = 6;
        assert!(!interface_holds(c, &t), "the second table at another dword");
        t.user_data[1].index = 5;
        t.root_srvs.pop();
        assert!(!interface_holds(c, &t), "the shifts root SRV missing");
    }

    /// PROGRAMS-1: `root` takes the layout today's launch gives 34fb51b8 (measured from its translation,
    /// `native_arms_on_the_device`) and no other; `1` still refuses that layout, and `root` the old one.
    #[test]
    fn root_form_takes_the_launch_layout_only() {
        use larp_shader::emit::{DirectConstant, UserData};
        let i = index_of("34fb51b8a0312e82").unwrap();
        let direct = |root_slot, table_param, entry, end| DirectConstant { root_slot, table_param, entry, end };
        let t = || larp_shader::emit::HostShader {
            direct_constants: vec![
                direct(128, 1, 28, 528),
                direct(129, 0, 120, 676),
                direct(130, 1, 0, 84),
                direct(131, 0, 38, 4),
                direct(132, 0, 23, 8),
                direct(133, 0, 123, 2528),
                direct(134, 1, 27, 480),
            ],
            static_views: Vec::new(),
            stage: larp_shader::HwStage::Cs,
            dxil: Vec::new(),
            user_data: vec![
                UserData { index: 4, slot: 0, root: RootType::Table, dword: 0 },
                UserData { index: 5, slot: 1, root: RootType::Table, dword: 0 },
            ],
            samplers: vec![[146, 12582912, 335544320, 0], [146, 12582912, 340787200, 0]],
            static_samplers: Vec::new(),
            root_cbvs: vec![128, 130, 133, 132, 134, 131, 129],
            root_srvs: vec![larp_shader::emit::SLOT_TABLES],
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        };
        assert!(layout_holds(i, Mode::Root, true, &t()) && layout_holds(i, Mode::RootCheck, true, &t()));
        assert!(!layout_holds(i, Mode::Root, false, &t()), "another product rule");
        assert!(!layout_holds(i, Mode::Fused, true, &t()), "`1` is written for the other layout");
        let refuses = |why: &str, change: &dyn Fn(&mut larp_shader::emit::HostShader)| {
            let mut t = t();
            change(&mut t);
            assert!(!layout_holds(i, Mode::Root, true, &t), "{why}");
        };
        refuses("a view at another entry", &|t| t.direct_constants[3].entry = 39);
        refuses("a view bound with fewer bytes", &|t| t.direct_constants[0].end = 512);
        refuses("a view less", &|t| drop(t.direct_constants.pop()));
        refuses("a root buffer more", &|t| t.root_cbvs.push(135));
        refuses("a root UAV", &|t| t.root_uavs.push(3));
        refuses("another sampler", &|t| t.samplers[0][2] = 0);
        refuses("the old layout", &|t| {
            t.direct_constants.clear();
            t.root_cbvs.clear();
            t.root_srvs.push(larp_shader::emit::SLOT_SHIFTS);
        });
        let gi = index_of("2dc364df5d3278b8").unwrap();
        assert!(!layout_holds(gi, Mode::Root, true, &t()), "a program without a root form");
    }

    /// The program itself, translated under the switches in the environment (a launch's): its layout is the one
    /// `root` runs for, so its dispatches are taken. `LARP_NATIVE_DIR` names the folder of <hash16>.cdxil.
    #[test]
    #[ignore = "needs the title's program and a launch's switches: run by hand"]
    fn root_form_fits_the_launch() {
        let dir = std::path::PathBuf::from(std::env::var_os("LARP_NATIVE_DIR").expect("LARP_NATIVE_DIR"));
        // What the host tells the translator before its first program (host.rs, descriptor.rs): without
        // the vendor, LARP_DIRECT_CBV leaves the direct views root SRVs.
        larp_shader::emit::set_host_nvidia(true);
        larp_shader::emit::set_host_max_wave(32);
        for r in ROOTED {
            let i = index_of(r.hash).unwrap();
            let container = std::fs::read(dir.join(format!("{}.cdxil", r.hash))).expect("the container");
            let t = larp_shader::emit::translate(&container).expect("translate");
            assert!(layout_holds(i, Mode::Root, root_products(), &t), "{}: {:?} {:?} {:?}", r.hash, t.root_srvs, t.root_cbvs, t.direct_constants);
            assert!(!layout_holds(i, Mode::Fused, root_products(), &t), "{}: `1` is refused under this launch", r.hash);
            eprintln!("{}: `root` fits this launch's translation, `1` does not", r.hash);
        }
    }

    /// The breakdown accounts for every candidate: native + checked + refusals = candidates.
    #[test]
    fn every_refusal_is_named() {
        assert_eq!(REFUSAL_NAMES.len(), REFUSALS);
        assert_eq!(Refusal::Konst as usize, REFUSALS - 1);
    }

    /// DC-NATIVE-3: the gathers' contract is what the combined translator gives them (MEASURED, the
    /// `shader replaced ... interface=` line): tables at dwords 4/5, the group base at 7, eight
    /// samplers; the prepass dword (6) and the check dword (3) are read by no translation of them;
    /// another sampler count or a moved group base is refused.
    #[test]
    fn fog_contract_refuses_another_layout() {
        for (k, n) in NATIVES.iter().enumerate().filter(|(_, n)| n.contract.konst.is_some()) {
            let c = &n.contract;
            let mut t = larp_shader::emit::HostShader {
                direct_constants: Vec::new(),
                static_views: Vec::new(),
                stage: larp_shader::HwStage::Cs,
                dxil: Vec::new(),
                user_data: vec![
                    larp_shader::emit::UserData { index: 4, slot: 0, root: RootType::Table, dword: 0 },
                    larp_shader::emit::UserData { index: 5, slot: 1, root: RootType::Table, dword: 0 },
                    larp_shader::emit::UserData { index: 7, slot: 0, root: RootType::Other(larp_shader::emit::USER_GROUP_BASE), dword: 0 },
                ],
                samplers: vec![[k as u32, 0, 0, 0]; 8],
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: vec![larp_shader::emit::SLOT_TABLES, larp_shader::emit::SLOT_SHIFTS],
                root_uavs: Vec::new(),
                root_indexed_views: Vec::new(),
                half_views: Vec::new(),
                half_accesses: 0,
                lds_meetings: [0; 2],
                constant_reads: Vec::new(),
                slot_views: Vec::new(),
            };
            assert!(interface_holds(c, &t), "{}", n.hash);
            let CheckKind::Texel { dword, tol_rel, tol_abs } = c.check else { panic!("{} checks texels", n.hash) };
            assert_eq!((tol_rel, tol_abs), (0.0, 0.0), "{}: bit for bit", n.hash);
            for free in [dword, c.konst.expect("konst")] {
                assert!(!t.user_data.iter().any(|u| u.index == free), "{}: dword {free} is read by the translation", n.hash);
            }
            assert_ne!(dword, c.konst.expect("konst"));
            t.samplers.pop();
            assert!(!interface_holds(c, &t), "{}: seven samplers", n.hash);
            t.samplers.push([0; 4]);
            t.user_data[2].index = 6;
            assert!(!interface_holds(c, &t), "{}: the group base at another dword", n.hash);
        }
    }

    #[test]
    fn konst_modes() {
        assert!(Mode::Fused.konst() && Mode::Check.konst());
        assert!(!Mode::Exact.konst() && !Mode::CheckExact.konst() && !Mode::Off.konst());
        assert_eq!(KONST_BYTES % 256, 0);
    }

    /// The history's counts as text: a planted record reads back as what was planted, another reads
    /// otherwise, and a region with no surface has no line.
    #[test]
    fn history_counts_are_read_as_written() {
        let mut c = [0u32; 64];
        assert_eq!(history_text(&c), None);
        // 200 pixels, 100 with a history, 50 weighed: tiles of 0.5, pixel term and slope 1 and 0.75.
        (c[0], c[1], c[2]) = (200, 100, 50);
        (c[3], c[4], c[5], c[6]) = (50 * 128, 50 * 64, 50 * 256, 50 * 192);
        (c[7], c[8], c[9]) = (100 * 256, 100 * 256, 300);
        (c[10], c[16]) = (75, 25);
        (c[17], c[18], c[28], c[32], c[63]) = (200, 1600, 50, 200, 100);
        let text = history_text(&c).unwrap();
        for part in [
            "200 px, with a history 50.0%, weighed by the three terms 50.0%",
            "frames kept 1.00, without the three terms 16.00, count before 3.00",
            "tile 0.500 (^4 0.250) pixel 1.000 slope 0.750 responsive 1.000 reprojection 1.000",
            "cut most by tile 75%, pixel 0%",
            "nothing 25%",
            "tile eighths %: 0 0 0 0 100 0 0 0",
        ] {
            assert!(text.contains(part), "{part}: {text}");
        }
        c[10] = 0;
        assert_ne!(history_text(&c).unwrap(), text);
    }

    /// The counts' places: after the records, in the scratch, one number's beside the next's; and the
    /// shader's are the same.
    #[test]
    fn history_places() {
        assert_eq!((history_at(0), history_at(1), history_at(1024)), (65536, 66560, 65536));
        assert!((history_at(1023) + HISTORY_BYTES) as u64 <= SCRATCH_BYTES);
        let hlsl = include_str!("../../../shaders/native/native_history.hlsli");
        assert!(hlsl.contains("#define HISTORY_AT 65536u") && hlsl.contains("#define HISTORY_REGIONS 4u"));
        assert!(hlsl.contains("HISTORY_AT + (number & 1023u) * 1024u + k * 256u"));
    }

    /// A texel check's number is sent in 11 bits: its record is known past 2,048 checks.
    #[test]
    fn a_record_is_its_checks() {
        let (half, texel) = (NATIVES[0].contract.check, NATIVES[1].contract.check);
        for n in [0, 1, 2047, 2048, 70_000] {
            assert_eq!(record_tag(&half, n), n + 1);
            assert_eq!(record_tag(&texel, n), ((1 | n << 21) >> 21) + 1);
        }
        assert_ne!(record_tag(&texel, 2048), 2049);
        assert_ne!(record_tag(&texel, 5), record_tag(&texel, 6));
    }

    /// A record's words reach the line as the shader wrote them, and the totals keep the largest
    /// difference and a place. Must fail: a clean record after it does not take the place away.
    #[test]
    fn a_record_with_a_difference_is_told() {
        let texel = NATIVES[1].contract.check;
        let (h, n) = (0.5f32.to_bits(), 0.25f32.to_bits());
        let r = [1, 2, 100, 97, 1, 1, 1, 0.5f32.to_bits(), 0.25f32.to_bits(), 0, 7, 12, 1, (3 | 9 << 16) + 1, h, n];
        let mut seen = Seen::NONE;
        seen.record(&texel, &r);
        seen.record(&texel, &[1, 2, 100, 100, 0, 0, 0, 0, 0, 0, 0, 12, 0, 0, 0, 0]);
        assert_eq!((seen.read, seen.elements, seen.equal, seen.beyond, seen.classes), (2, 200, 197, 1, 1));
        assert_eq!((seen.special, seen.border, seen.border_differ), (7, 24, 1));
        let text = seen.edges_text();
        for part in ["equal 197 classes 1 max abs 2.5e-1", "NaN/inf/denormal/-0 7", "border 24 differ 1", "at 3,9: 5e-1 [3f000000] native 2.5e-1 [3e800000]"] {
            assert!(text.contains(part), "{part}: {text}");
        }
        assert!(!Seen::NONE.edges_text().contains("a difference at"));
        // The half form has no words 10-15: whatever they hold is not read.
        let mut half = Seen::NONE;
        half.record(&NATIVES[0].contract.check, &r);
        assert_eq!((half.special, half.border, half.at, half.max_ulp), (0, 0, None, 0.5f32.to_bits()));
    }

    #[test]
    fn scratch_fits() {
        assert!(fits(64, 64));
        assert!(!fits(128, 128));
    }
}
