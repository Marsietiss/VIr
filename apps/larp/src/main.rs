//! `larp`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod advisor;
mod agility;
mod census;
mod copyback;
mod fgtools;
mod header;
mod heap_events;
mod hooks;
mod host_name;
mod hud_virtual;
mod inspect;
mod micollect;
mod mips;
mod mods;
#[cfg(windows)]
mod nvprofile;
mod own_log;
mod pieces;
#[cfg(windows)]
mod ramhooks;
mod recommend;
mod record_room;
mod run;
mod shader;
mod startup_report;
mod subrender;
mod translate;
mod weather;
mod ziplogs;

use std::path::{Path, PathBuf};

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

fn open_shader_replacements() -> Result<()> {
    let built = include_str!(concat!(env!("OUT_DIR"), "/shader-replacements.txt"));
    larp_gpu::shader_replace::open(built).map_err(anyhow::Error::msg)
}

/// The process's allocator: mimalloc v3 (3.3.2, as the `mimalloc` crate
/// bundles it with its default features), whose per-thread heaps keep the
/// translation workers and the recording threads from queueing on the
/// system heap's locks. It replaces no `malloc`: only what goes through
/// Rust's global allocator comes from mimalloc (ours, and the blocks
/// `XMemAllocDefault` takes with `std::alloc::alloc`), while the title's
/// CRT `malloc`, `XMemVirtualAlloc`, the graphics runtime and the driver
/// keep the system's heaps and `VirtualAlloc`, and no block is freed by an
/// allocator other than its own. Its memory comes from `VirtualAlloc` with
/// no fixed address, only a hint from 2 TiB up that falls back to an
/// address the OS picks when that range is taken, so its blocks normally
/// lie above 2^40 as the system heap's do: the same exposure, not a
/// guarantee. Freed pages are scheduled for decommit once
/// `MIMALLOC_PURGE_DELAY` (1000 ms by default) has passed, and that expiry
/// is checked while the allocator runs or collects, so idle time alone
/// does not promise the memory back.
/// Global allocator wrapped by [`larp_gpu::ramheap::Sampled`] so
/// `LARP_RAM_HEAP_SAMPLE=1` (off by default) can profile live engine-heap
/// call sites on any build. When inactive, `Sampled` performs one relaxed
/// atomic load and forwards straight to the inner allocator without touching
/// any table page or loading any DLL.
#[cfg(not(feature = "diagnostics"))]
#[global_allocator]
static HEAP: larp_gpu::ramheap::Sampled<mimalloc::MiMalloc> = larp_gpu::ramheap::Sampled(mimalloc::MiMalloc);

/// With deep checks enabled, counting starts with the first allocation through
/// mimalloc (`larp_gpu` `copystat`'s memory lines). Only this binary's own
/// `diagnostics` feature selects it: other binaries and the tests, and a
/// build that turns on just `larp-gpu/diagnostics` (feature unification
/// included), leave their allocator uncounted and those counters at zero.
#[cfg(feature = "diagnostics")]
#[global_allocator]
static HEAP: larp_gpu::ramheap::Sampled<larp_gpu::Counting<mimalloc::MiMalloc>> =
    larp_gpu::ramheap::Sampled(larp_gpu::Counting(mimalloc::MiMalloc));

unsafe extern "C" {
    fn mi_collect(force: bool);
    fn mi_option_set(option: i32, value: std::ffi::c_long);
}

// Verified against bundled libmimalloc-sys-0.1.49 v3 (`mimalloc/v3/include/mimalloc-stats.h`).
const MI_STAT_VERSION: usize = 5;
const MI_BIN_HUGE: usize = 73;
const MI_CBIN_COUNT: usize = 6;

#[repr(transparent)]
#[derive(Clone, Copy)]
struct MiSubprocId(*mut std::ffi::c_void);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MiStatCount {
    total: i64,
    peak: i64,
    current: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MiStatCounter {
    total: i64,
}

/// Exact `mi_stats_t` layout from bundled `mimalloc/v3/include/mimalloc-stats.h`
/// (`MI_STAT_VERSION = 5`). mimalloc checks `size == sizeof(mi_stats_t)` and
/// `version == MI_STAT_VERSION` before copying, returning `false` on any ABI mismatch.
#[repr(C)]
struct MiStats {
    size: usize,
    version: usize,
    pages: MiStatCount,
    reserved: MiStatCount,
    committed: MiStatCount,
    _rest_fields: [u8; 456],
    _stat_reserved: [MiStatCount; 4],
    _stat_counter_reserved: [MiStatCounter; 4],
    _malloc_bins: [MiStatCount; MI_BIN_HUGE + 1],
    _page_bins: [MiStatCount; MI_BIN_HUGE + 1],
    _chunk_bins: [MiStatCount; MI_CBIN_COUNT],
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<MiStats>() == 4368);
    assert!(std::mem::offset_of!(MiStats, reserved) == 40);
    assert!(std::mem::offset_of!(MiStats, committed) == 64);
};

unsafe extern "C" {
    fn mi_subproc_main() -> MiSubprocId;
    fn mi_subproc_stats_get_exclusive(subproc_id: MiSubprocId, stats: *mut MiStats) -> bool;
}

/// Reads mimalloc's subprocess-level committed and reserved bytes with a single
/// lock-free copy (`mi_subproc_stats_get_exclusive`, ~1 us, no heap walk).
pub(crate) fn mimalloc_commit() -> Option<larp_gpu::AllocatorCommit> {
    // SAFETY: `MiStats` is plain POD data where all-zero is valid; `size` and
    // `version` are set before calling mimalloc, which validates both.
    let mut stats: MiStats = unsafe { std::mem::zeroed() };
    stats.size = size_of::<MiStats>();
    stats.version = MI_STAT_VERSION;
    // SAFETY: `mi_subproc_main()` returns the main subprocess id and `stats` is
    // a writable, properly sized `MiStats` on this stack.
    let ok = unsafe { mi_subproc_stats_get_exclusive(mi_subproc_main(), &mut stats) };
    if !ok {
        return None;
    }
    Some(larp_gpu::AllocatorCommit {
        committed: stats.committed.current.max(0) as u64,
        reserved: stats.reserved.current.max(0) as u64,
    })
}

/// `LARP_MI_PURGE` ([`larp_core::mipurge`]): mimalloc's collect of the calling thread's heap.
fn mi_collect_entry(force: bool) {
    // SAFETY: mimalloc's own entry (linked by the `mimalloc` crate), callable from any thread.
    unsafe { mi_collect(force) };
}

/// `LARP_MI_PURGE=<ms>`: one of mimalloc's options (`mi_option_t` index).
fn mi_option_set_entry(option: i32, value: i64) {
    // SAFETY: as above; an option index of mimalloc v3's `mi_option_t`.
    unsafe { mi_option_set(option, value as std::ffi::c_long) };
}

#[derive(Parser)]
#[command(
    name = if larp_core::VIR { "VIr" } else { "larp" },
    version = if larp_core::VIR { larp_core::VIR_VERSION } else { env!("CARGO_PKG_VERSION") },
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    /// Display language (e.g. en, de, fr, es, pl, pt-BR, ru, tr, zh-CN, zh-TW, auto).
    #[arg(long, global = true, value_name = "TAG")]
    lang: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the game directory
    /// (`LARP_GAME_DIR`).
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`LARP_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<std::num::NonZeroUsize>,
    },
    /// Translate every shader of the pipeline book into the shader cache, as the next start
    /// with this executable and these switches will look for them. Does not start the title.
    FillCache {
        /// The title's executable, for its settings file (the folder of compiled pipelines).
        exe: PathBuf,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<std::num::NonZeroUsize>,
        /// Write each program's hash and the digest of its translation here.
        #[arg(long)]
        record: Option<PathBuf>,
        /// Name the programs whose translation differs from this earlier record.
        #[arg(long)]
        against: Option<PathBuf>,
    },
    /// Started by a game that makes second forms of its shader programs (`LARP_FORM_ALT`): translates
    /// the programs listed in <DIR> with this process's switches and leaves them there.
    #[command(hide = true)]
    FormAlt { dir: PathBuf },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory). Without
        /// it, the one chosen in the settings menu, else Series X.
        #[arg(long, value_enum)]
        console: Option<Console>,
        /// The title's budget for streamed memory (texture levels and
        /// geometry) in MB, in place of the one it sets for the console it
        /// sees: for a card with less memory than that console. Lower
        /// only; the title drops levels to fit.
        #[arg(long, value_name = "MB", value_parser = parse_budget_mb)]
        stream_budget: Option<u64>,
        /// The budget of the card's memory the layer goes by, in MB, in
        /// place of the system's where it is lower: for a card other
        /// programs share, or to run as a smaller card.
        #[arg(long, value_name = "MB", value_parser = parse_budget_mb)]
        card_budget: Option<u64>,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the paths the environment gives (`LARP_GAME_DIR`,
    /// `LARP_CACHE_DIR`, `LARP_DATA_DIR`) and check them.
    Config,
    /// Show the settings that work best on this PC (card, memory, processor,
    /// display) beside what is set now, each with its reason. Changes nothing
    /// unless `--apply` is given.
    Recommend {
        /// The title's executable or folder (default: `LARP_GAME_DIR`).
        exe: Option<PathBuf>,
        /// Write the recommended lines to `settings.ini` and the menu's file.
        #[arg(long)]
        apply: bool,
    },
    /// Bundle the latest logs and settings into a ZIP. Review it for personal information before sharing.
    ZipLogs,
    /// Report startup timings from the latest play.log without starting the game.
    StartupReport {
        /// Use a specific log instead of looking in the usual logs folders.
        #[arg(long, value_name = "FILE")]
        log: Option<PathBuf>,
    },
    /// Inspect or set NVIDIA's shader heap (driver setting `0x001ABC0F`) to
    /// 1024 or 2048 MiB to prevent `0x887A0005` Device Lost crashes.
    #[cfg(windows)]
    NvProfile {
        /// Set the shader heap to 1024 or 2048 MiB (requires Administrator).
        #[arg(long, value_name = "MB")]
        mb: Option<u32>,
        /// Remove the "Larp (shader heap)" profile (requires Administrator).
        #[arg(long, conflicts_with_all = ["mb", "exes"])]
        remove: bool,
        /// Extra executables to check by name or full path; --mb installs by basename.
        #[arg(long = "exe", value_name = "EXE")]
        exes: Vec<String>,
    },
    /// Hidden: started by a crashing larp to write its memory dump from
    /// outside it (`larp_loader::crash_dump_helper`, which reads the words).
    #[cfg(windows)]
    #[command(hide = true)]
    CrashDump {
        #[arg(num_args = 0.., allow_hyphen_values = true)]
        words: Vec<std::ffi::OsString>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

const MAX_BUDGET_MB: u64 = 1_048_576;

fn parse_budget_mb(value: &str) -> Result<u64, String> {
    let mb = value
        .parse::<u64>()
        .map_err(|_| format!("budget must be a positive integer in MB (1..={MAX_BUDGET_MB})"))?;
    if (1..=MAX_BUDGET_MB).contains(&mb) {
        Ok(mb)
    } else {
        Err(format!(
            "budget must be a positive integer in MB (1..={MAX_BUDGET_MB})"
        ))
    }
}

/// Release defaults (user 12-11 18:4x: "set the good switches as default"). Each is set only when
/// the environment does not name it, so `VAR=0` (or any value) still wins. `LARP_RELEASE_DEFAULTS=0`
/// turns all off. SWITCH-CLEANUP-2 (21 Dec): the measured wins of class A (the streaming and
/// CPU-help set, the n98-watch set, the probes, RAM and submission wins) are the code's own
/// defaults now and left this list; what is left are switches not yet decided (class C), picture
/// options, hardware-dependent ones, tuning values and the inconsistent ones (class G).
const RELEASE_DEFAULTS: &[(&str, &str)] = &[
    ("LARP_LOG_ASYNC", "1"),
    // Proven together in the game, 2026-12-14 (n98-watch: 46 fps, p99 31 ms, no standstill, 10.3 GB in RAM).
    // LARP_PRELOAD_THREADS is not set (USER 20 Dec): the engine sizes it by processors and memory, and caps it on AMD.
    // 0 (USER 19 Dec, hard pipeline waits must be zero): a cap drops pipelines a draw then waits for.
    ("LARP_RAM_KEEP_CAP", "0"),
    ("LARP_MESH_REPACK", "split"),
    ("LARP_MESH_REPACK_ONLY", "none"),
    ("LARP_MESH_REPACK_K1", "decl64"),
    ("LARP_NATIVE_8BBCBDA6", "0"),
    // On since 18 Dec in the daily launcher, with the next two: without the ring an RTX 50 copies every view
    // off 256 bytes on the card (707 a frame, pc5-rvs). LARP_DIRECT_NO_PAD is no part of it (device removed).
    ("LARP_ROOT_VIEWS", "1"),
    ("LARP_DIRECT_CBV_RING", "1"),
    ("LARP_DIRECT_PAD_TAIL", "1"),
    // With root views on, this pixel program is ~17 % faster without its own (occ harness, 19 Dec).
    ("LARP_ROOT_VIEWS_EXCEPT", "e5e9af2b"),
    ("LARP_DIRECT_CBV", "1"),
    ("LARP_DIRECT_BUFFERS", "1"),
    ("LARP_HEAP_PASS_CLAIM", "0"),
    ("LARP_RT_LEVEL_BARRIER", "1"),
    ("LARP_FILL_BATCH", "1"),
    ("LARP_SUBRENDER_WORKERS", "5"),
    ("LARP_CUT_LICM", "1"),
    ("LARP_BURST_LOGS", "1"),
    ("LARP_WINDOW_CLAMP", "1"),
    ("LARP_LINEAR_BATCH", "1"),
    ("LARP_BITCODE_BYTES", "1"),
    ("LARP_DETILE_WORKERS", "1"),
    ("LARP_XMA_WORKERS", "1"),
    ("LARP_DESC_SLOTS", "1"),
    ("LARP_VARIANT_NO_WAIT", "1"),
    ("LARP_COMPUTE_CHAIN", "1"),
    ("LARP_COMPUTE_CHAIN_TEX", "1"),
    ("LARP_KEEP_GRAPHICS_PIPELINES", "0"),
    ("LARP_PSO_MEMORY_LIMIT", "1"),
    ("LARP_CPU_HELP_DRIVER_CACHE", "0"),
    // By hand, bit-equal to the translation on the card in game (pc5-r84chk, 4,737 dispatches, 155 billion
    // values, 20 Dec); under another layout the translation runs.
    ("LARP_NATIVE_34FB51B8", "root"),
    ("LARP_VODKA_F0C91B4D", "0"),
    ("LARP_VODKA_A25ED0E3", "0"),
    // With LARP_RR_SOURCES (its code default since 21 Dec): int26 n115 against n110.
    ("LARP_RR_HIT_FAR", "1"),
    ("LARP_RR_PROJECTION", "title"),
    ("LARP_RR_REACTIVE", "0"),
    ("LARP_LEVEL_BIAS", "1"),
    ("LARP_SAMPLER_POINT", "1"),
    ("LARP_EXPORT_CHANNELS", "1"),
    ("LARP_RR_CAMERA_NOW", "1"),
    ("LARP_TEX_COMPACT", "1"),
    ("LARP_CHUNK_COMPACT", "1"),
    ("LARP_ELASTIC_BUDGET", "1"),
    ("LARP_GONE_ALL", "1"),
    ("LARP_EXPORT_HALF", "1"),
    ("LARP_MASK_JOINS", "1"),
    ("LARP_BVH_BOX_EXACT", "1"),
    ("LARP_RR_HIT_RAY", "1"),
    // The count, not the trim: LARP_RAM_CARD_ONLY and LARP_RAM_TRIM_HOLDERS act under it alone
    // (pc5-r61: 859 MB given, 293 came back).
    ("LARP_RAM", "count"),
    ("LARP_RAM_CARD_ONLY", "1"),
    ("LARP_RAM_TRIM_HOLDERS", "NvMemMapStoragex.dll"),
    ("LARP_RAM_TRIM_MB", "256"),
    ("LARP_RAM_PLAY_HEAP_KEEP", "1"),
    ("LARP_RAM_PLAY_UPLOAD_BOUND_MB", "64"),
    ("LARP_RAM_TRIM_ALSO", "NvMemMapStoragex.dll"),
    ("LARP_CACHE_KEY_CODE", "1"),
    ("LARP_CACHE_RECORDS", "1"),
    ("LARP_DENORM_EXACT", "1"),
    ("LARP_MED3_ZERO", "1"),
    ("LARP_GATHER_BITS", "1"),
    ("LARP_RECOMPILE", "best"),
    ("LARP_WAVE_WHOLE", "listed"),
    ("LARP_VIEW_BASES", "2af15279+3b8e20bf+19acd330+b3d05023+a6e15c9b+7bdefdfd+4b3d2c8f"),
    // The select trees of these pixel programs: 6 to 14 % faster each (occ harness, 19 Dec), the same
    // output on 24 inputs. The card shows rule 1's planted fault only (not in 7bdefdfd, b3d05023);
    // the five rules are boolean identities and the unit test catches a fault in each.
    ("LARP_VODKA_FOR", "2af15279+3b8e20bf+19acd330+4b3d2c8f+7bdefdfd+b3d05023"),
    // Table entries in user data for these programs: 2 to 17 % faster (occ harness, 4 inputs, 19 Dec;
    // b0e293b1 1.6 % on one of them). Mesh programs lose by it, so never for all.
    ("LARP_TABLE_WORDS_FOR", "47ec4323+7bdefdfd+84eafa50+a6e15c9b+41a3abc0+ef05293f+f0c91b4d+b0e293b1+6d7fe774+3b8e20bf+2af15279+19acd330+8866d7d1+488b12f5+bad01f53+117143a2+2f03a2df+57724872+c89f7bd3+11bbed94+f1eff11f+c7feccae+8bb272e7+2da4beb3+559fb027+0c028454+f753697c+a3d1a26a+565cc0b3+3d002bca+2cc4c197+291822a2+4e65e428+14264103+b80cd30e+66081415+422b8982+3932709b+ab619d0b+aab1b3c7+51b2cf55+6a62009b+715da27a+5ee34f7a+da2fdff4+5ff1c28e+04be1ad6+9e096a11+627936a2+4edee813+754e38ca+142dd782+e4a4da9c+dc20f390+82849f7a+78f54f95+49460c1d+7d165f43+fd3c748e+a64f464c+8317f868+13dfdd3b+88994c34+af1bc518+07f451a1+5b2ce592+f7f9f225+fa0c0819+af702fa3+3173882c+10efcf59+5e436c09+24317e78+6697dff1+d9978c76+ffdb4344+f8f50ab8+5d113aa6+9f017d90+bfad8c67+02384a60+3cfb50ad+495c6013+970c4fbb+570f1473+87bf9e3f+186de577+06cf47db+196bf611+24da8a76+339d476c+058b0f63+804b342c+e07a678d+1c4b3c05+139e01b0+690e2883+81e79f68+9cf35ba0+b0095eb5+e14f4a9c+e81fd015+9854c48c+321cc098+3f2cbdc7+ebf622dc+2781ba7c+ebe4e53f+0452fc2d+2bfdc19d+068c90ba+ab5455fc+f76d0645+2dc364df+940c2635+a25ed0e3"),
    // COMPUTE-1: the byte shifts of raw views handed over with the dispatch, bit-equal offline
    ("LARP_VIEW_SHIFTS_FOR", "bad01f53+2f03a2df+57724872+f1eff11f+8bb272e7+559fb027+0c028454+f753697c+3d002bca+2cc4c197+2c21eabe+14264103+b80cd30e+66081415+3932709b+ab619d0b+aab1b3c7+51b2cf55+6a62009b+715da27a+5ee34f7a+da2fdff4+5ff1c28e+627936a2+2fa2f94f+e4a4da9c+dc20f390+49460c1d+7d165f43+af1bc518+24317e78+ffdb4344+f8f50ab8+9f017d90+bfad8c67+02384a60+3cfb50ad+495c6013+970c4fbb+570f1473+87bf9e3f+186de577+06cf47db+196bf611+24da8a76+339d476c+058b0f63+e07a678d+1c4b3c05+139e01b0+690e2883+81e79f68+9cf35ba0+b0095eb5+5af5bbc0+e14f4a9c+e81fd015+9854c48c+321cc098+3f2cbdc7+ebf622dc+2781ba7c+ebe4e53f+0452fc2d+2bfdc19d+068c90ba+ab5455fc+2dc364df+940c2635+f0c91b4d"),
    // A half's multiply-add rounded once in fewer steps, for these mesh programs: up to 15 % faster
    // each, bit-equal on the card with a planted fault caught (CARD-NATIVE-1, 19 Dec).
    ("LARP_HALF_LEAN", "674e860f+dbbc6ccc+b7a81f5b+fd08d25a+0a2ea81c+18bbb989+c962201c+867e5203+ba8d52f4"),
    // Neighbouring dwords by one read, for these two only: others get slower (b3756505 13 %).
    ("LARP_ROW_JOINS", "d4f7cbbb+867e5203"),
    // Reads every pass of a looped mesh group repeats, made once before the loop (the number is the form):
    // bit-equal on the card with a planted fault caught, most 5 to 30 % faster each (MESH-1, 20 Dec).
    (
        "LARP_MESH_ONCE",
        "adc5c689:17+674e860f:3+dbbc6ccc:11+89a62261:17+903776ba:17+ba8d52f4:3+fe660f2d:17+910b4be0:19+\
         0a2ea81c:3+18bbb989:3+792314ea:3+e135eaf3:3+8ded0d53:19+da22b2ad:3+cf43bdbf:3+6b57e37f:3+\
         867e5203:3+38ad582f:3+8f690b0f:19+656fdcac:19+0d9d1c59:3+9bfc2a16:19+fd08d25a:3+c7ede3ef:3+\
         8c8f0165:3+9b89a04a:3+bad29c92:19+f841ad74:3+3b408d7e:3+c5ffa556:19+5cbcffe7:3+5bd95fde:3+\
         adb3ace5:3+f2d1a68d:19+29f7805f:3+38399c46:3+443890ea:3+f698acc9:3+82585ef9:19+2ee026ab:19+\
         a8e5e4f0:19+9214ed39:19+c89489af:19+6937838f:3+3e6992c0:3+9e3584ab:19+7f7b42a2:19+53a2a19c:3+\
         97356b4f:3+89036e16:3+8a1dba33:3+41746154:19+c0f0db84:19+db4835a3:19+f5804c93:19+3a087a87:19+\
         87836f07:3+a5a65da1:3+9aff566c:19+ea2eadde:3+f607be37:19+2cdb0c5a:3+d27a28b2:3+80e6426b:3+\
         ef5353ad:3+4f23fd8d:3+56651bed:3+37f363f0:3+04b9be37:3+8c0c0024:19+857b2e13:3+f5e50eb2:3+\
         f9fd1dbc:19+f0c7efd2:3+1e7c73fd:3+3ce15f2b:19+94172d16:3+59874b28:3+74a70fe5:3+736b337d:19+\
         0b150579:19+953bedd8:3+2a3ee88b:3+4c8d9b5b:3+3c58e939:3+6220f704:3+def5ac33:3+3c067b19:3+\
         95a280f6:3+0750cb2d:3+0c6c5a3a:3+43c92378:3+9d63a413:3+8563c39d:3+c18cd310:19+c962201c:3+\
         45f08139:19+26d16674:19+956f3d6b:3+84f26a52:3+89736274:19+ecfe2f83:3+f5257487:3+81ded3fe:3+\
         69d26490:3+fb4ece57:3+14b229d6:3+39833fb2:3+09c742c5:19+ab5add8d:19+1921f28e:3+4ef35022:3+\
         fb5e4cf7:19+684173d6:19+0384efa1:19+5b8b7845:3+babb8f7e:3+41f04527:3+480d53fc:3+a56a5849:3+\
         63083c77:19",
    ),
    // 19 Dec pc5-r71mi, r73up: page faults 183k -> 67k a second, p99 no worse; 150 MB less RAM by the pool.
    ("LARP_RAM_ALLOC_IDLE", "300"),
    ("LARP_RAM_ALLOC_RENEW", "1800"),
    ("LARP_SEND_EARLY", "1"),
    ("LARP_JOIN_SENDS", "1"),
    // Off (USER 19 Dec, "drop pipeline eviction"): pipelines let go and read back made most frames over 50 ms.
    ("LARP_PIPELINE_STREAM", "0"),
    ("LARP_PIPELINE_STREAM_LOW_MB", "4096"),
    ("LARP_QUAD_PREWARM", "1"),
    ("LARP_LANE_EXACT", "1"),
    ("LARP_HALF_EXACT", "1"),
    ("LARP_OMOD_ZERO", "1"),
    ("LARP_FMA_PRECISE", "1"),
    ("LARP_EXCHANGE_PAIR", "1"),
    ("LARP_MESH_LOOP_READS", "1"),
    ("LARP_RR_LEAN", "1"),
    ("LARP_MESH_LOOP_SKIP", "df4b2c77+b7a81f5b"),
    ("LARP_MESH_PASSES", "1"),
    ("LARP_GLASS_RAYS", "all"),
    ("LARP_P9_6D7FE774", "1"),
    ("LARP_FP16_FULL", "1"),
    ("LARP_FP16_NATIVE_CVT", "lean"),
    ("LARP_MESH_PREPASS_BOUNDED", "1"),
    // USER 19 Dec: on. Rotation pc5-r59rot (int59, 15 rounds): neutral within noise, fewer queue waits.
    ("LARP_LAYER_WAIT_EXACT", "1"),
    // CRASH-1, 22 Dec (LEAD: on in 0.7.0): the five batch culls' dispatch records run from the list's own memory.
    ("LARP_INDIRECT_GUARD", "1"),
    // The daily launcher's other switches (Play-VIr.cmd, launch-vir.ps1; the 0.5.0 package set them in its
    // vir-settings.env), so a start of the program alone runs as they do. Most were judged in sets, not alone.
    // Shader cuts and forms (LARP_LEGACY_MUL_FAST=3, median 26.8 -> 22.3 ms in pc3-lmul3, and the `root` form above
    // needs it; it, F16_NATIVE, GATHER18_TABLE_HOIST, UNIFORM_JOINS and VODKA_EAE3498E are code defaults since 21 Dec).
    ("LARP_SHADER_CUT", "8a7b6807+1d4d2029"),
    ("LARP_CUT2_0144", "1"),
    ("LARP_REG_SINK", "3ec62ecabb36f1d2:3"),
    // Barriers and work left out (pc5-allb).
    ("LARP_BARRIER_COALESCE", "1"),
    // Recording and submitting: LARP_DEFER_LISTS 1.7 to 2 ms a frame; LARP_HEAP_SEND_BATCH preparation 10.8 -> 7.8 ms (pc5-rv43).
    ("LARP_SENDPREP", "1"),
    ("LARP_HEAP_SHARDS", "8"),
    ("LARP_JOIN_SENDS_CLOCK", "1"),
    ("LARP_LAZY_CARD_CLOCK", "1"),
    ("LARP_COPY_WAIT_HOST_US", "300"),
    ("LARP_LONGEST_FIRST", "78+1"),
    // Streaming, and pipelines of the world's load.
    ("LARP_DETILE_THREADS", "4"),
    ("LARP_BCPACK_AVX2", "1"),
    // The NVIDIA driver's cache file opened at the start: a 3.6 s freeze in play without (pc5-r68w). NVIDIA on Windows only, by the code.
    // PC memory: the heap set is pc5-rvm (frames over 50 ms 53 -> 6); LARP_SHADER_DXIL_EVICT 403 MB, no reload (pc5-memb).
    ("LARP_RAM_PC_HEAP_MB", "32"),
    ("LARP_PC_HEAP_KEEP", "4"),
    ("LARP_SCRATCH_KEEP_MB", "256"),
    ("LARP_ARENA_KEEP", "64"),
    ("LARP_MI_COLLECT", "5"),
    // `fit` (FIRSTDRAW-1, 22 Dec): 2,048 as before, 4,096 from 48 GB of memory on.
    ("LARP_PIPELINE_ADMIT_MB", "fit"),
    ("LARP_BIND_COLD_TRIM", "1"),
    // Card memory. LARP_RT_PREBUILT_COMPACT: NVIDIA on Windows only, by the code.
    ("LARP_PLACE_GATE", "target"),
    ("LARP_MEM_TEX_COMPACT", "10"),
    ("LARP_RT_PREBUILT_COMPACT", "1"),
];

fn release_defaults() {
    if std::env::var_os("LARP_RELEASE_DEFAULTS").is_some_and(|v| v == "0") {
        return;
    }
    for (k, v) in RELEASE_DEFAULTS {
        if std::env::var_os(k).is_none() {
            // SAFETY: first thing in main, before any thread of ours exists or reads the environment.
            unsafe { std::env::set_var(k, v) };
        }
    }
}

#[cfg(test)]
mod release_default_tests {
    use super::RELEASE_DEFAULTS;
    use std::collections::{BTreeMap, HashSet};
    use std::path::{Path, PathBuf};

    /// The program's own lines of one source file: no comment, and no test item that starts at the line's
    /// first column (a test that names a switch does not read it for the program). The warm manifest's list
    /// of names that change no pipeline (`RUNTIME_ONLY`) reads none of them either.
    fn program_lines(text: &str) -> String {
        let mut kept = String::new();
        let mut attribute = false;
        // The line that ends what is passed over.
        let mut until: Option<&str> = None;
        for line in text.lines() {
            if let Some(end) = until {
                if line == end {
                    until = None;
                }
                continue;
            }
            if line.starts_with("const RUNTIME_ONLY: ") {
                until = Some("];");
                continue;
            }
            if line == "#[cfg(test)]" || line == "#[test]" {
                attribute = true;
                continue;
            }
            if attribute && line.starts_with("#[") {
                continue;
            }
            if attribute {
                attribute = false;
                until = line.ends_with('{').then_some("}");
                continue;
            }
            if !line.trim_start().starts_with("//") {
                kept.push_str(line);
                kept.push('\n');
            }
        }
        kept
    }

    fn sources(dir: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_str().unwrap().to_owned();
            if path.is_dir() {
                if name != "tests" && name != "target" {
                    sources(&path, found);
                }
            } else if name.ends_with(".rs") && name != "tests.rs" && !name.ends_with("_tests.rs") {
                found.push(path);
            }
        }
    }

    /// Those of `names` that no program code of the workspace names, this file (the defaults) aside.
    fn unread<'a>(names: &[&'a str]) -> Vec<&'a str> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut files = Vec::new();
        sources(&root.join("apps"), &mut files);
        sources(&root.join("crates"), &mut files);
        files.retain(|p| !p.ends_with("apps/larp/src/main.rs"));
        assert!(files.len() > 300, "the sources were not found: {} files", files.len());
        let mut left: BTreeMap<&str, String> = names.iter().map(|n| (*n, format!("\"{n}\""))).collect();
        for file in files {
            let text = program_lines(&std::fs::read_to_string(&file).unwrap());
            left.retain(|_, quoted| !text.contains(quoted.as_str()));
        }
        left.into_keys().collect()
    }

    #[test]
    fn every_release_default_is_read_by_code() {
        let mut names: Vec<&str> = RELEASE_DEFAULTS.iter().map(|(name, _)| *name).collect();
        // A name nothing reads, put in on purpose: the search must find it, and it alone.
        let planted = "LARP_NO_CODE_READS_THIS";
        names.push(planted);
        assert_eq!(unread(&names), [planted], "a release default no code reads changes nothing: take it out or put its name right");
    }

    #[test]
    fn a_name_in_a_comment_a_test_or_the_manifest_list_is_no_reader() {
        let text = "const RUNTIME_ONLY: &[&str] = &[\n    \"LARP_E\",\n];\n// \"LARP_A\"\n#[cfg(test)]\nmod tests {\n    f(\"LARP_B\");\n}\n#[test]\nfn t() {\n    f(\"LARP_C\");\n}\nfn g() {\n    f(\"LARP_D\");\n}\n";
        let kept = program_lines(text);
        assert!(["LARP_A", "LARP_B", "LARP_C", "LARP_E"].iter().all(|n| !kept.contains(n)), "{kept}");
        assert!(kept.contains("LARP_D"), "{kept}");
    }

    /// `LARP_INDIRECT_GUARD` after the exe set its defaults, for the test below (a process of its own: the
    /// environment is the whole process's).
    #[test]
    #[ignore = "run by the_guard_is_on_with_no_switch_and_0_turns_it_off"]
    fn says_the_guard() {
        super::release_defaults();
        println!("guard is {:?}", std::env::var("LARP_INDIRECT_GUARD"));
    }

    #[test]
    fn the_guard_is_on_with_no_switch_and_0_turns_it_off() {
        let me = std::thread::current().name().unwrap().replace("the_guard_is_on_with_no_switch_and_0_turns_it_off", "says_the_guard");
        for (set, want) in [(None, "1"), (Some("0"), "0"), (Some("watch"), "watch")] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args([me.as_str(), "--exact", "--ignored", "--nocapture"]);
            child.env_remove("LARP_INDIRECT_GUARD").env_remove("LARP_RELEASE_DEFAULTS");
            if let Some(value) = set {
                child.env("LARP_INDIRECT_GUARD", value);
            }
            let said = String::from_utf8(child.output().unwrap().stdout).unwrap();
            assert!(said.contains(&format!("guard is Ok({want:?})")), "set {set:?}: {said}");
        }
    }

    #[test]
    fn release_defaults_are_set_once_and_hold_what_goes_together() {
        // The first of two entries would win without a word.
        let mut seen = HashSet::new();
        for (name, _) in RELEASE_DEFAULTS {
            assert!(seen.insert(*name), "{name} is listed twice");
        }
        let value = |name: &str| RELEASE_DEFAULTS.iter().find(|(n, _)| *n == name).map(|(_, v)| *v);
        // LARP_DIRECT_NO_PAD: device removed in a drive (USER 20 Dec). LARP_SHADER_REPLACE: a path of one PC.
        // LARP_PRELOAD_THREADS: a set value beats the caps for little memory and AMD's compiler.
        // LARP_MESH_PREPASS: off is part of the set measured 21 Dec (-0.59 ms native, RR off); the other three of
        // it are the code's own defaults, which a line here would only hide.
        for never in [
            "LARP_DIRECT_NO_PAD",
            "LARP_SHADER_REPLACE",
            "LARP_PRELOAD_THREADS",
            "LARP_MESH_PREPASS",
            "LARP_NATIVE_COMPUTE_QUEUE",
            "LARP_NATIVE_COMPUTE_RT",
            "LARP_STATIC_VIEW_PROMO",
        ] {
            assert_eq!(value(never), None, "{never} is never a release default");
        }
        if value("LARP_ROOT_VIEWS") == Some("1") {
            assert_eq!(value("LARP_DIRECT_CBV_RING"), Some("1"), "root views without the ring copy on the card on an RTX 50");
        }
        if value("LARP_RAM_CARD_ONLY") == Some("1") {
            assert_eq!(value("LARP_RAM"), Some("count"), "LARP_RAM_CARD_ONLY acts under LARP_RAM=count alone");
        }
        if value("LARP_NATIVE_34FB51B8") == Some("root") {
            // LARP_LEGACY_MUL_FAST is `3` by the code unless a value is listed here.
            assert_eq!((value("LARP_ROOT_VIEWS"), value("LARP_LEGACY_MUL_FAST").or(Some("3"))), (Some("1"), Some("3")), "the root form runs under these alone");
        }
    }
}

/// WARMFIRST (USER 21 Dec): `LARP_WARM_FIRST=drawn` (or `lazy`, `1`, `on`) is for our own runs on a warm
/// store with a long list of drawn pipelines; a release holds its menu until every known pipeline is
/// made (`off`, the code's default). Whether a value from a release's settings would end the hold early.
#[cfg(test)]
fn warm_first_ships(value: &str) -> bool {
    !matches!(value.trim().to_ascii_lowercase().as_str(), "" | "0" | "off" | "false" | "no")
}

/// The `LARP_WARM_FIRST` values an env file sets (`NAME=value` lines, `#` comments, an optional `set `).
#[cfg(test)]
fn warm_first_lines(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.strip_prefix("set ").unwrap_or(l))
        .filter_map(|l| l.split_once('='))
        .filter(|(k, _)| k.trim().eq_ignore_ascii_case("LARP_WARM_FIRST") || k.trim().eq_ignore_ascii_case("VIR_WARM_FIRST"))
        .map(|(_, v)| v.trim().to_owned())
        .collect()
}

#[cfg(test)]
mod release_warm_first_tests {
    use super::{RELEASE_DEFAULTS, warm_first_lines, warm_first_ships};
    use std::path::{Path, PathBuf};

    fn env_files(dir: &Path, found: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                env_files(&path, found);
            } else if path.extension().is_some_and(|e| e == "env") {
                found.push(path);
            }
        }
    }

    /// No release setting ends the menu's hold before every known pipeline is made: not the exe's
    /// own release defaults, and not a settings file under `packaging/` (where a release's
    /// `vir-settings.env` lives on the public branch; none in a tree without it).
    #[test]
    fn no_release_setting_carries_warm_first_drawn() {
        for (name, value) in RELEASE_DEFAULTS {
            if name.eq_ignore_ascii_case("LARP_WARM_FIRST") {
                assert!(!warm_first_ships(value), "RELEASE_DEFAULTS sets LARP_WARM_FIRST={value}: never in a release");
            }
        }
        let mut files = Vec::new();
        env_files(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packaging"), &mut files);
        for file in files {
            for value in warm_first_lines(&std::fs::read_to_string(&file).unwrap_or_default()) {
                assert!(!warm_first_ships(&value), "{} sets LARP_WARM_FIRST={value}: never in a release", file.display());
            }
        }
    }

    /// The check catches a planted `drawn` and passes `off` (both controls).
    #[test]
    fn the_check_catches_drawn_and_passes_off() {
        let planted = "# settings\nLARP_HDR=1\nset LARP_WARM_FIRST=drawn\n# LARP_WARM_FIRST=lazy\n";
        assert_eq!(warm_first_lines(planted), ["drawn"], "a commented line is no setting");
        assert!(warm_first_lines(planted).iter().any(|v| warm_first_ships(v)), "drawn must be caught");
        for v in ["drawn", "Drawn", "lazy", "1", "on"] {
            assert!(warm_first_ships(v), "{v}");
        }
        for v in ["off", "0", " OFF ", ""] {
            assert!(!warm_first_ships(v), "{v:?}");
        }
        assert_eq!(warm_first_lines("VIR_WARM_FIRST=lazy"), ["lazy"], "the VIR_ alias too");
    }
}

fn vir_alias(name: &str) -> Option<String> {
    let name = name.to_ascii_uppercase();
    let suffix = name.strip_prefix("VIR_")?;
    (!suffix.is_empty()).then(|| format!("LARP_{suffix}"))
}

#[test]
fn vir_aliases_preserve_legacy_names_and_only_map_the_prefix() {
    assert_eq!(vir_alias("vir_root_views").as_deref(), Some("LARP_ROOT_VIEWS"));
    assert_eq!(vir_alias("LARP_ROOT_VIEWS"), None);
    assert_eq!(vir_alias("VIR_"), None);
    assert_eq!(vir_alias("OTHER_VIR_LOG"), None);
}

fn main() -> Result<()> {
    if larp_core::VIR {
        let aliases: Vec<_> = std::env::vars_os()
            .filter_map(|(name, value)| Some((vir_alias(name.to_str()?)?, value)))
            .collect();
        for (name, value) in aliases {
            // SAFETY: startup precedes logging and creation of worker threads.
            unsafe { std::env::set_var(name, value) };
        }
    }
    release_defaults();
    // Read first (it loads no Direct3D 12): a run started by itself (as Steam
    // starts it), with no launcher to keep the log, keeps it in the package's
    // logs\play.log as the launchers do, from its first line on.
    let cli = Cli::parse();
    // The crash dump's helper loads nothing else: no log, no Direct3D 12
    // choice, no profiler wait. The crashed process waits for its exit code.
    #[cfg(windows)]
    if let Command::CrashDump { words } = &cli.command {
        std::process::exit(larp_loader::crash_dump_helper(words));
    }
    if matches!(cli.command, Command::Run { .. }) {
        own_log::keep();
    }
    agility::choose();
    larp_core::logging::init();
    // PGO-1: writes the profile of a `-Cprofile-generate` build; empty otherwise.
    larp_pgo::start();
    larp_tracy::thread_name("larp-main");
    larp_tracy::wait_for_profiler();
    larp_core::i18n::initialize(cli.lang.as_deref());
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
        } => {
            // `LARP_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            // there, with the end of the title's slots that follows from it.
            if let Some(n) = view_limit_from_env(std::env::var("LARP_VIEW_LIMIT").ok().as_deref()) {
                larp_hle::translate_as_host(n);
            }
            translate::run(paths, validate, pipelines, list, jobs.map(std::num::NonZeroUsize::get))
        }
        Command::FillCache { exe, jobs, record, against } => {
            // (the settings menu's choices reach the environment as at a start)
            run::menu_choices(&exe, None, None);
            run::fill_cache(&exe, jobs.map(std::num::NonZeroUsize::get), record.as_deref(), against.as_deref())
        }
        Command::FormAlt { dir } => {
            open_shader_replacements()?;
            // (the game runs meanwhile: half the cores, below normal priority by its start)
            let jobs = std::thread::available_parallelism().map_or(1, |n| n.get().div_ceil(2));
            println!("{}", larp_gpu::formalt::child(&dir, jobs).map_err(anyhow::Error::msg)?);
            Ok(())
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            stream_budget,
            card_budget,
            title_args,
        } => {
            // The log's first lines: which larp this is and what it runs on.
            header::print(&run_options(unimplemented, strict, execute, console, stream_budget, card_budget, title_args.len()));
            // LARP-RAM-CUT-1 (`LARP_RAM=count|trim`, default off: nothing put in): the
            // allocation hooks go in before any graphics DLL is loaded.
            #[cfg(windows)]
            ramhooks::install();
            // MEMORY-1 (`LARP_MI_PURGE`, 1000 ms by default since 21 Dec, `0` for nothing set or called): mimalloc's
            // entries for the per-thread collects.
            larp_core::mipurge::install(mi_collect_entry, mi_option_set_entry);
            if let Some(period) = larp_core::mipurge::interval() {
                micollect::start(period);
            }
            // Save the real executable path, then apply the mod alias before
            // querying the driver. Loading `nvapi64.dll` can pull in a
            // `winmm.dll` proxy beside larp.exe as its own dependency.
            // A proxy or mod reads the process' name once, in its
            // `DllMain`, so `LARP_HOST_NAME` (see `host_name::apply`) has to
            // be in place by then, or a patch gated on that name stays off.
            #[cfg(windows)]
            let own = nvprofile::own_path();
            #[cfg(windows)]
            let own_exe = own
                .as_ref()
                .ok()
                .map(std::path::PathBuf::from)
                .or_else(|| std::env::current_exe().ok());
            #[cfg(not(windows))]
            let own_exe: Option<std::path::PathBuf> = None;
            let host = execute.then(host_name::apply);
            #[cfg(windows)]
            let read = nvprofile::startup_heap(own);
            #[cfg(not(windows))]
            let read: Option<larp_hle::settings::HeapRead> = None;
            larp_hle::settings::shader_heap_is(read.clone());
            // The start options chosen in the settings menu, where the
            // environment and the command line leave them.
            let (stream_budget, card_budget) = run::menu_choices(&exe, stream_budget, card_budget);
            if let Some(host) = host {
                advisor::check(read.as_ref(), own_exe.as_deref());
                mods::load_all(host);
            }
            run::run(
                &exe,
                unimplemented,
                strict,
                execute,
                console,
                stream_budget,
                card_budget,
                &title_args,
            )
        }
        Command::Recommend { exe, apply } => {
            #[cfg(windows)]
            // The effective profile of this larp.exe by its full path, as at start (#4313).
            let heap = nvprofile::startup_heap(nvprofile::own_path());
            #[cfg(not(windows))]
            let heap = None;
            recommend::run(exe.as_deref(), apply, heap)
        }
        Command::Config => show_config(),
        Command::ZipLogs => ziplogs::run(),
        Command::StartupReport { log } => startup_report::run(log),
        // Ended above, before the log is set up.
        #[cfg(windows)]
        Command::CrashDump { .. } => Ok(()),
        #[cfg(windows)]
        Command::NvProfile { mb, remove, exes } => {
            if remove {
                nvprofile::remove()
            } else if let Some(mb) = mb {
                let names = nvprofile::exe_names(Some(&nvprofile::own_name()), &exes);
                nvprofile::install(mb, &names)
            } else {
                nvprofile::status(&exes)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{describe_game_dir, parse_budget_mb, title_profile_paths, Cli};
    use clap::Parser;

    #[test]
    fn budget_parser_accepts_positive_values_without_shift_overflow() {
        assert_eq!(parse_budget_mb("1").unwrap(), 1);
        assert_eq!(parse_budget_mb("1048576").unwrap(), 1_048_576);
        assert!(parse_budget_mb("0").is_err());
        assert!(parse_budget_mb("1048577").is_err());
        assert!(parse_budget_mb("18446744073709551615").is_err());
    }

    #[test]
    fn run_budgets_reject_zero_and_values_above_one_tib() {
        for option in ["--stream-budget", "--card-budget"] {
            for value in ["0", "1048577"] {
                let parsed = Cli::try_parse_from(["larp", "run", "game.exe", option, value]);
                assert!(parsed.is_err(), "{option} {value} should be rejected");
            }
        }
        assert!(Cli::try_parse_from([
            "larp",
            "run",
            "game.exe",
            "--stream-budget",
            "1048576",
            "--card-budget",
            "1"
        ])
        .is_ok());
    }

    /// The crash dump's helper takes the words a crashing larp gives it,
    /// and is not listed in the help.
    #[cfg(windows)]
    #[test]
    fn crash_dump_is_hidden_and_takes_its_words() {
        let argv = ["larp", "crash-dump", "kind=small", "pid=4892", "thread=7", "pointers=0x1f0", "process=0x2a4", "file=0x2b0"];
        let super::Command::CrashDump { words } = Cli::try_parse_from(argv).unwrap().command else {
            panic!("not crash-dump");
        };
        assert_eq!(words, argv[2..].iter().map(std::ffi::OsString::from).collect::<Vec<_>>());
        let help = <Cli as clap::CommandFactory>::command().render_help().to_string();
        assert!(help.contains("nv-profile") && !help.contains("crash-dump"), "{help}");
    }

    #[cfg(windows)]
    #[test]
    fn nv_profile_remove_rejects_install_and_executable_arguments() {
        for args in [["--mb", "1024"], ["--exe", "other.exe"]] {
            let parsed = Cli::try_parse_from(["larp", "nv-profile", "--remove", args[0], args[1]]);
            assert_eq!(
                parsed.err().unwrap().kind(),
                clap::error::ErrorKind::ArgumentConflict
            );
        }
        assert!(Cli::try_parse_from(["larp", "nv-profile", "--remove"]).is_ok());
        assert!(
            Cli::try_parse_from(["larp", "nv-profile", "--mb", "1024", "--exe", "other.exe"])
                .is_ok()
        );
    }

    #[test]
    fn config_distinguishes_a_game_file_from_its_directory() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        assert_eq!(describe_game_dir(Some(dir)), dir.display().to_string());
        assert!(describe_game_dir(Some(&dir.join("Cargo.toml"))).contains("expected a directory"));
    }

    #[test]
    fn config_resolves_title_specific_save_and_storage_paths() {
        let data_dir = std::path::PathBuf::from("data");
        let manifest = "<Game><TitleId>7952987A</TitleId></Game>";
        let (title_id, profile, saves, storage) =
            title_profile_paths(&data_dir, manifest).expect("manifest has a title id");
        assert_eq!(title_id, 0x7952_987A);
        assert_eq!(profile, data_dir.join("7952987A"));
        assert_eq!(saves, profile.join("saves"));
        assert_eq!(storage, profile.join("storage"));
    }

    #[test]
    fn config_does_not_guess_save_paths_without_a_title_id() {
        assert!(title_profile_paths(std::path::Path::new("data"), "<Game/>").is_none());
    }
}

/// `larp run`'s options in words, for the log's `launch` line: the ones
/// given, without the title's path or its arguments' text.
fn run_options(
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Option<Console>,
    stream_budget: Option<u64>,
    card_budget: Option<u64>,
    title_args: usize,
) -> String {
    let mut options = Vec::new();
    match console {
        Some(Console::SeriesX) => options.push("--console series-x".to_owned()),
        Some(Console::SeriesS) => options.push("--console series-s".to_owned()),
        None => options.push("no --console (the settings menu's choice, else Series X)".to_owned()),
    }
    if execute {
        options.push("--execute".to_owned());
    }
    if strict {
        options.push("--strict".to_owned());
    }
    if matches!(unimplemented, Unimplemented::Zero) {
        options.push("--unimplemented zero".to_owned());
    }
    if let Some(mb) = stream_budget {
        options.push(format!("--stream-budget {mb}"));
    }
    if let Some(mb) = card_budget {
        options.push(format!("--card-budget {mb}"));
    }
    if title_args > 0 {
        options.push(format!("{title_args} arguments for the title"));
    }
    options.join(" ")
}

#[cfg(test)]
#[test]
fn run_options_are_said_without_the_titles_path() {
    assert_eq!(
        run_options(Unimplemented::Trap, false, true, Some(Console::SeriesS), None, Some(6144), 0),
        "--console series-s --execute --card-budget 6144"
    );
    assert_eq!(
        run_options(Unimplemented::Zero, true, false, None, Some(2500), None, 2),
        "no --console (the settings menu's choice, else Series X) --strict --unimplemented zero --stream-budget 2500 2 arguments for the title"
    );
}

fn describe_game_dir(path: Option<&std::path::Path>) -> String {
    match path {
        Some(p) if p.is_dir() => p.display().to_string(),
        Some(p) if p.is_file() => format!("{}  (expected a directory, got a file)", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    }
}

fn title_profile_paths(
    data_dir: &Path,
    manifest: &str,
) -> Option<(u32, PathBuf, PathBuf, PathBuf)> {
    let title_id = larp_hle::runtime::Title::from_manifest(manifest).id;
    (title_id != 0).then(|| {
        let profile = data_dir.join(format!("{title_id:08X}"));
        (
            title_id,
            profile.clone(),
            profile.join("saves"),
            profile.join("storage"),
        )
    })
}

fn show_config() -> Result<()> {
    let cfg = larp_core::Config::load()?;
    let game = describe_game_dir(cfg.game_dir.as_deref());
    let tag = larp_core::i18n::language();
    let lang_name = larp_core::i18n::language_name(tag).unwrap_or(tag);
    println!("language    : {tag} ({lang_name})");
    println!("game_dir    : {game}");
    let cache_dir = cfg.effective_cache_dir();
    println!("cache_dir   : {}", cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    let title_paths = cfg
        .game_dir
        .as_deref()
        .and_then(|dir| std::fs::read_to_string(dir.join("MicrosoftGame.config")).ok())
        .and_then(|manifest| title_profile_paths(&cfg.data_dir, &manifest));
    if let Some((title_id, profile, saves, storage)) = title_paths {
        println!("title_id    : {title_id:08X}");
        println!("profile_dir : {}", profile.display());
        println!("saves_dir   : {}", saves.display());
        println!("storage_dir : {}", storage.display());
    } else {
        println!(
            "save_paths  : (unresolved; LARP_GAME_DIR must contain MicrosoftGame.config with Game/TitleId)"
        );
    }
    for p in cfg.game_dir.as_deref().into_iter().chain([cache_dir, cfg.data_dir.as_path()]) {
        if let Err(e) = larp_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn translate_requires_a_positive_worker_count() {
    let zero = Cli::try_parse_from(["larp", "translate", "--jobs", "0"]);
    assert_eq!(zero.err().unwrap().kind(), clap::error::ErrorKind::ValueValidation);
    assert!(Cli::try_parse_from(["larp", "translate", "--jobs", "1"]).is_ok());
    assert!(Cli::try_parse_from(["larp", "translate"]).is_ok());
}

/// Paths given on the command line, or the game directory (`LARP_GAME_DIR`).
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    use anyhow::Context;

    let paths = if paths.is_empty() {
        vec![larp_core::Config::load()?.game_dir.context("no paths given and LARP_GAME_DIR is not set")?]
    } else {
        paths
    };
    for root in &paths {
        std::fs::metadata(root).with_context(|| format!("opening scan root {}", root.display()))?;
    }
    Ok(paths)
}

#[cfg(test)]
#[test]
fn scans_report_a_missing_root_even_when_another_exists() {
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let missing = file.join("missing");
    assert!(default_paths(vec![file.clone()]).is_ok());
    let err = default_paths(vec![file, missing.clone()]).unwrap_err();
    assert!(err.to_string().contains(&*missing.to_string_lossy()));
}

/// Parses the diagnostic null-slot override. Trim shell-added whitespace, as other LARP switches do.
fn view_limit_from_env(value: Option<&str>) -> Option<u32> {
    value.and_then(|value| value.trim().parse().ok())
}

#[cfg(test)]
mod view_limit_tests {
    use super::view_limit_from_env;

    #[test]
    fn view_limit_accepts_shell_whitespace() {
        assert_eq!(view_limit_from_env(Some(" 1024 ")), Some(1024));
        assert_eq!(view_limit_from_env(Some("1024 ")), Some(1024));
        assert_eq!(view_limit_from_env(Some("\t1024\n")), Some(1024));
    }

    #[test]
    fn view_limit_ignores_missing_or_invalid_values() {
        for value in [None, Some(""), Some("   "), Some("abc"), Some("4294967296")] {
            assert_eq!(view_limit_from_env(value), None, "{value:?}");
        }
    }
}

#[cfg(test)]
mod mimalloc_commit_tests {
    use super::mimalloc_commit;

    #[test]
    fn mimalloc_commit_reports_committed_and_reserved_bytes() {
        let before = mimalloc_commit().expect("mi_subproc_stats_get_exclusive accepts MiStats v5");
        let buf = vec![0x5Au8; 16 << 20];
        std::hint::black_box(&buf);
        let during = mimalloc_commit().expect("mimalloc stats stay readable");
        assert!(during.committed >= before.committed, "{before:?} -> {during:?}");
        assert!(during.committed >= 16 << 20, "{during:?}");
        assert!(during.reserved >= during.committed, "{during:?}");
        drop(buf);
    }
}
