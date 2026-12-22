//! The warm manifest: for each title pipeline made in an earlier run of the
//! same build, the name of its blob on disk (`super::blobs::name`), so that a
//! start after the first passes over a pipeline made only for its blob
//! (`super::make`, `Pending::make`) without translating its shaders or
//! describing its host pipeline (`HostPipeline::new`) to learn that name.
//!
//! A blob's name is a hash of the host description, which follows from the
//! title pipeline's key only for one build of everything between them: the
//! executable (translator, root signatures, the host's description of the
//! state), the translation's settings ([`translation_settings`]), the
//! shader replacements, the driver, the static samplers' places
//! (`super::samplers`), the host's D3D12 runtime and the environment's
//! switches. The file holds a hash of all of them ([`Parts`]); a file of
//! another identity is not read, and the next save writes it anew. A name
//! with this run's own sampler places is never kept ([`note`]). A pipeline
//! passed over by the manifest still has its blob checked on disk
//! (`super::blobs::on_disk`), so a missing or deleted blob is made as before.
//!
//! The file, `warm-manifest-v1.bin` beside the blobs: [`MAGIC`], the
//! identity (32 bytes), then records of 32 bytes: the title pipeline's key
//! and its blob's name, 16 bytes each (both are 32 hex digits). A torn last
//! record is ignored; of two records of one key the later wins. It is written
//! whole, to a temporary name renamed over it, by whoever saves the list of
//! creations (`super::blobs::save_created`), when something changed.
//!
//! `LARP_WARM_MANIFEST` (read as `larp_core::switch::word_in` reads a word):
//! unset, empty, `1`, `on`, `true` or `yes` on; `0`, `off`, `false` or `no`
//! off; `verify` makes each pipeline the manifest would pass over anyway and
//! warns of an entry whose name differs. Any other value warns and is on. Off
//! with the blobs off (`LARP_PIPELINE_BLOBS=0`) or kept in process.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

const FILE: &str = "warm-manifest-v1.bin";
const MAGIC: &[u8; 8] = b"VICMAN01";
/// The first of the identity's parts: a change of the format or of what a
/// name follows from changes it.
const VERSION: &[u8] = b"warm-manifest-v1";
const IDENTITY: usize = 32;
const HEADER: usize = MAGIC.len() + IDENTITY;
const RECORD: usize = 32;
/// [`load`]'s word for a manifest of another identity.
const STALE: &str = "another build's, replaced at the next save";

/// Variables of these names change nothing a blob's name follows from:
/// runtime knobs, logging, shader dumps, stall and crash diagnostics, and this switch
/// itself.
const RUNTIME_ONLY: &[&str] = &[
    // PICK-SEEN (`crate::pickseen`): how often the map is read and where the rows go. The switch
    // and its list change translations and stay in.
    "LARP_PICK_SEEN_EVERY",
    "LARP_PICK_SEEN_DIR",
    // The samplers of the title's heap only (`crate::sampler::console`): no pipeline or static sampler.
    "LARP_LEVEL_BIAS",
    "LARP_SAMPLER_POINT",
    "LARP_SAMPLER_LOG",
    // Startup-only WDDM scheduling for the current host process.
    "LARP_UNFOCUSED_WDDM_HIGH",
    // FG-COMPUTE (vfrcp e859086, upstream #4297): which queue the swap chain is made on
    // (`crate::present_queue`): no pipeline, translation or description follows from it.
    "LARP_PRESENT_QUEUE",
    // FG-COMPUTE (vfrcp c3f5316): which queue DLSS's frame generation is evaluated on
    // (`crate::dlssfg`): lists of the layer's own, no pipeline of the title's.
    "LARP_FG_COMPUTE",
    // RT-SHIMMER-2: which guides DLSS Ray Reconstruction is given and its preset (`crate::rr`):
    // inputs of the upscaler's own passes, no title program or pipeline.
    "LARP_RR_REACTIVE",
    "LARP_RR_HIT",
    "LARP_RR_SOURCES",
    "LARP_RR_CAMERA_FIND",
    "LARP_RR_CAMERA_NOW",
    "LARP_RR_HIT_FAR",
    "LARP_RR_HIT_RAY",
    "LARP_RR_PROJECTION",
    "LARP_RR_PRESET",
    // UPSCALER-TIME-2: how our own preparation pass for Ray Reconstruction is recorded
    // (`crate::rr`), no title program or pipeline.
    "LARP_RR_LEAN",
    // RR-COMPUTE: which host queue Ray Reconstruction is evaluated on (`crate::rr::queue`): a list of
    // the layer's own, no title program or pipeline.
    "LARP_RR_QUEUE",
    "LARP_REFLECTION_LAYERS",
    // RT-SHIMMER-2: a constant word two gathers and the occlusion read (`crate::noiselayer`), and the
    // count of jitter places the title is told (`crate::dlss`); change no shader.
    "LARP_GATHER_LAYER",
    "LARP_AO_LAYER",
    "LARP_JITTER_CYCLE",
    // RT-CYCLE: constant bytes three programs read (`crate::frameword`); changes no shader.
    "LARP_PROBE_FRAME_WORD",
    // RT-CYCLE: a constant one program reads (`crate::probehistory`); changes no shader.
    "LARP_PROBE_HISTORY",
    // RT-CYCLE: logs constant words the title wrote (`crate::probewords`); changes no shader or bind.
    "LARP_PROBE_WORDS",
    // Reads counters and the top levels' instances (`crate::rayhits`); the counting programs are a
    // replacements' folder of their own, which the identity holds as any.
    "LARP_RAY_HITS",
    // Copies what programs wrote and read beside the recorded frames (`crate::readpixels`).
    "LARP_READ_PIXELS",
    // RT-WAVE: passes of the layer's own that count values that are no number and keep them out of
    // Ray Reconstruction's colour (`crate::rr::finite`); no title program or pipeline.
    "LARP_FINITE_COUNT",
    "LARP_RR_FINITE",
    // The control port (`larp_hle::control`): pictures, figures, pad input and the menu's own options.
    "LARP_CONTROL",
    "LARP_CONTROL_PORT",
    // FORK-PORTS-2 (vfrcp 8899ac7): the texture heaps' size, card memory only (`crate::texheap`).
    "LARP_TEX_BLOCK_MB",
    // FORK-PORTS-2 (vfrcp 68f8ea3): the card's buffer heaps' size (`crate::heaps`).
    "LARP_CARD_HEAP_MB",
    "LARP_COPY_ON_GRAPHICS",
    // TRANSLATOR-GAPS: how lists reach the host queues (`crate::sendjoin`); no shader, no pipeline.
    "LARP_JOIN_SENDS",
    "LARP_JOIN_SENDS_CLOCK",
    "LARP_CARD_COPY_JOIN",
    // CARD-GAPS: when translated lists go to the card (`crate::sendearly`), and a log line of the
    // card's empty time (`crate::dryclock`); no shader, no pipeline.
    "LARP_SEND_EARLY",
    "LARP_BARRIER_PROBE",
    "LARP_CARD_CLOCK",
    "LARP_RT_PARALLEL_BLAS",
    "LARP_TEX_BATCH",
    "LARP_BYTEVIEW_PLAIN",
    "LARP_ALLOCATOR_TRIM",
    "LARP_PREP_TIMES",
    "LARP_COPY_DRAIN_EARLY",
    "LARP_TWIN_COPY_SKIP",
    "LARP_HEAP_MERGE",
    "LARP_HEAP_SEND_BATCH",
    "LARP_QUEUE_FENCE_PACK",
    "LARP_LAZY_CARD_CLOCK",
    // COPY-WAIT-HOST: a host queue's wait for the copy queue polled on the host first
    // (`crate::copywait`); no shader, no pipeline.
    "LARP_COPY_WAIT_HOST_US",
    // TWIN-SKIP: depth twin copies that would copy what is already there left out
    // (`crate::twinskip`); no shader, no pipeline.
    "LARP_TWIN_SKIP",
    // CARD-SEAMS: the layer's lists ahead of a submission sealed so they may share a call, and the
    // signal behind its sends folded into the submission's own (`crate::seams`); no shader, no
    // pipeline.
    "LARP_SEAM_SEAL",
    "LARP_SENDS_SIGNAL_FOLD",
    // GPU-WAITS-1: the layer's own waits between the host queues put only where the waited-for
    // flight may touch what the send or layout change does (`crate::layerwait`); no shader, no
    // pipeline.
    "LARP_LAYER_WAIT_EXACT",
    "LARP_LAYER_WAIT_FRESH",
    // Listed programs recorded on every Nth frame only, and the bench clocks (`crate::amortize`,
    // `crate::barriers::port_switch`); no shader, no pipeline.
    "LARP_ABLATE",
    "LARP_ABLATE_PHASES",
    "LARP_AMORTIZE",
    "LARP_AMORTIZE_PHASES",
    "LARP_STORE_LEAVE_FIRST",
    "LARP_EMPTY_FLIGHT_SKIP",
    // Title lists with no card command counted / left out (`crate::emptylists`); no shader.
    "LARP_EMPTY_LIST_SKIP",
    "LARP_SCRATCH_COUNT",
    "LARP_STATE_COUNT",
    "LARP_STATE_DEDUP",
    "LARP_SWITCH_PHASES",
    // SPARSE-OFFLOCK: reserved buffers' chunk pieces taken off the buffers' lock and a tile
    // mapping call's ranges merged (`crate::sparse`, upstream #306); no shader, no pipeline.
    "LARP_SPARSE_OFFLOCK",
    // VODKA-080: texture registry locking on slot teardown and
    // shadow refreshes' reused write lists (`crate::shadow`); no shader, no pipeline.
    "LARP_TEX_FORGET_FILTER",
    "LARP_SCRATCH_TAKE",
    "LARP_LIST_LEAN",
    "LARP_LIST_FIRST",
    "LARP_LIST_WORKER_SMALL_CCD", // Deferred translation thread placement only.
    "LARP_FRAME_CCD_SPLIT", // Affinity of named dedicated frame workers only.
    "LARP_SUBMIT_AHEAD",
    // A log line of counts (`crate::pacecount`).
    "LARP_PACE_COUNT",
    "LARP_SUBMIT_INDEX_QPC", // One-shot CPU queue observer: no PSO inputs.
    // Which type of host queue the title's compute queues run on (`crate::queues`): no
    // pipeline's description follows from it (vfrcp c014971). Nor from the probe of what
    // lists touch (vfrcp 64477df).
    "LARP_ASYNC_COMPUTE",
    // Which of the title's compute lists run on a compute queue (`crate::queues::native`; upstream #530-#532, #551).
    "LARP_NATIVE_COMPUTE_QUEUE",
    // SUBMITFEED-1: which of them go to the graphics queue all the same, and which waits for the compute
    // queue are put (`crate::queuefold`); no shader, no pipeline.
    "LARP_QUEUE_TRIP_FOLD",
    "LARP_COMPUTE_ON_GRAPHICS",
    "LARP_NATIVE_COMPUTE_RT",
    // Upstream #404 and #419: where a copy's own buffer lies, and when a read-back buffer goes.
    "LARP_COPY_HEAPS",
    "LARP_TRIM_FETCH",
    // Upstream #529: how much of a buffer goes up at a lock's close, and which heap writes share a copy.
    "LARP_LOCK_RANGES",
    "LARP_HEAP_PACK",
    // Upstream #528: which of a send's texture copies are recorded.
    "LARP_SKIP_SUPERSEDED",
    // Upstream #527: which small textures the device is asked to place on 4 KiB.
    "LARP_SMALL_PRESCREEN",
    // Upstream #136: textures of the layer's own for Streamline's frame generation.
    "LARP_SL_HUDLESS",
    "LARP_SL_UI",
    "LARP_OVERLAP_PROBE",
    "LARP_OVERLAP_PICKS",
    // LANE-BALLAST-1: a made-up load of the layer's own on the compute queue (`crate::host::ballast`),
    // its one pipeline made by itself; no title program or pipeline.
    "LARP_LANE_BALLAST",
    "LARP_LANE_BALLAST_ALT",
    // Records frame generation once more into a compute list (vfrcp 423e81a): no pipeline.
    "LARP_FG_COMPUTE_PROBE",
    "LARP_PRELOAD",
    "LARP_KEEP_GRAPHICS_PIPELINES",
    "LARP_KEEP_DRAWN_PIPELINES",
    "LARP_KEEP_WORLD_LOAD",
    "LARP_QUAD_PREWARM",
    "LARP_QUAD_VARIANT_WAIT",
    "LARP_VARIANT_NO_WAIT",
    "LARP_PIPELINE_WAIT_MS",
    "LARP_PIPELINE_HOLD_PRIORITY",
    "LARP_PIPELINE_BLOBS_MEMORY_MB",
    // Whether the warm-up reads an entry before it passes over it (`super::blobs`).
    "LARP_BLOB_VERIFY",
    "LARP_WORKER_STACK_MB",
    "LARP_LOG",
    "LARP_RUN_NAME", // Window/run label; never a pipeline description input.
    "LARP_CARD_TIMES",
    // DRAW-TIME-1: queries around mesh draws (`crate::drawcounts`), no shader changes.
    "LARP_DRAW_COUNTS",
    "LARP_DRAW_COUNTS_EVERY",
    "LARP_TRACY_FINE",
    // Diagnostics-only invariant checks, allocation tracking, and capture
    // output controls never alter PSO descriptions or shader translation.
    "LARP_DIAG_CHECKS",
    "LARP_DUMP_TARGETS",
    "LARP_CAPTURE_FRAMES",
    "LARP_CAPTURE_FULL",
    "LARP_LIGHTING_PHASE_SMALL_CCD", // CPU scheduling only, no pipeline inputs.
    "LARP_LIGHTING_PHASE_CCD_BENCH", // The local phase-only observer and rotation.
    "LARP_RUN_NAME", // Window/run caption, not PSO input.
    "LARP_LIGHTING_QUEUE_TRACE", // Tracy-only CPU observation; no pipeline inputs.
    "LARP_TRACY_WAIT",
    "LARP_NARROW_BARRIERS",
    // LOOM-PORT-1: barrier switches, no shader changes (`crate::barriers`, `crate::rt`).
    "LARP_COMPUTE_CHAIN",
    "LARP_COMPUTE_CHAIN_TEX",
    "LARP_BARRIER_COALESCE",
    "LARP_SYNC_AFTER_COMPUTE",
    "LARP_RT_POLICY",
    "LARP_WARM_MANIFEST",
    // LARP-MEM-CARD-2: memory routes, no shader changes (`crate::memcard`).
    "LARP_RT_COUNTS_VRAM",
    // Alias-pool sharing selects resource backing memory, independent of the PSO description.
    "LARP_ALIAS_SHARE",
    "LARP_ALIAS_SHARE_NEED",
    "LARP_ALIAS_POOL_AHEAD",
    "LARP_POOL_EVICT",
    // Streaming and recording-buffer guards; no pipeline's description or
    // translation follows from them.
    "LARP_STREAM_PRESSURE",
    "LARP_RECORD_SET_GUARD",
    "LARP_PAGER_BACKOFF",
    "LARP_REFUSAL_PARK",
    // Host-runtime knobs, none reaching a pipeline's description or a
    // translation's settings: `LARP_DESCRIPTOR_STRIPES` picks the descriptor
    // slot locks (`descriptor::host`), `LARP_COPY_MEMO` memoizes a list's
    // shadow lookups (`descriptor::host`), and
    // `LARP_OPT_SKIP_UNTOUCHED_LISTS` skips submitting a title list given
    // back with nothing recorded (`host`). An A/B of any of them keeps the
    // warm manifest.
    "LARP_DESCRIPTOR_STRIPES",
    "LARP_COPY_MEMO",
    "LARP_OPT_SKIP_UNTOUCHED_LISTS",
    "LARP_FEED_DIRECT",
    "LARP_HEAP_COALESCE_SMALL",
    "LARP_STALL_S",
    // stall-watch present threshold and dump count (diagnostics only)
    "LARP_STALL_WATCH_PRESENT_MS",
    "LARP_STALL_WATCH_DUMPS",
    "LARP_STACKS",
    "LARP_STACKS_AT_KILL",
    "LARP_TITLE_WATCHDOG",
    // Where the crash dump is written from (`larp-loader` `crash_dump`).
    "LARP_CRASH_DUMP_INSIDE",
    // Shader dump output only; the saved containers are not inputs to a pipeline.
    "LARP_SHADER_SAVE",
    // The CPU convolution reverb's bypass (`larp_hle` `dsp`): it reaches no pipeline's
    // description, so live A/B of it keeps the manifest. (Upstream f882d559, #5003; its other
    // name, LARP_SUBRENDER_WORKERS, belongs to a feature ours does not have.)
    "LARP_DSP_REVERB",
    // LARP-STUTTER-PORT-1: submit/recording scheduling, no shader changes.
    "LARP_MIPS_WAVE",
    "LARP_MIP_PRECREATE",
    "LARP_ASYNC_PIPELINES",
    "LARP_SENDPREP",
    // LARP-RAM-CUT-1: the RAM count and its cuts (`crate::ramcut`, the keep
    // caps of `super::make`): which host pipelines stay alive and which pages
    // stay resident, no shader or description changes. Out of the identity,
    // else each run with them on found the manifest "of another setting",
    // translated all ~100k pipelines and kept their translations (ram-cap,
    // ram-trim 12-11: 821 MB of our heap).
    "LARP_RAM",
    // GPU-RECOMPILE-3: which programs the mesh split acts on (each split form
    // is a pipeline of its own, keyed by its form) and the card-time report's
    // row names: choosing them per run translates nothing again.
    "LARP_MESH_REPACK_ONLY",
    "LARP_SHADER_NAMES",
    // RECOMPILE-REVIEW-1: whether a draw whose records are within 64/64 runs the
    // 64/64 variant (a pipeline of its own, keyed by its form): translates nothing again.
    "LARP_MESH_REPACK_K1",
    // COMPILE-SPEED-1: which pipelines the hold waits for; what each is made from is unchanged.
    "LARP_WARM_FIRST",
    // COMPILE-SPEED-1: where the manifest is kept (one file per identity), not what it holds.
    "LARP_WARM_MANIFEST_SETS",
    // MEM-STALL-1: when the native compute pipelines are made; they have no blob of ours.
    "LARP_NATIVE_AHEAD",
    // Whether the driver compiles shaders again behind the game (`crate::background`): nothing
    // we describe, translate or keep follows from it.
    "LARP_D3D12_BACKGROUND",
    // How many of the parts of a dispatch in parts are executed (`crate::indirect`): the
    // programs and their pipelines are the same.
    "LARP_INDIRECT_SPLIT",
    // Where the execution reads a batch cull's dispatch record from, and what is said of it
    // (`crate::indirect` `guard_mode`): the programs and their pipelines are the same.
    "LARP_INDIRECT_GUARD",
    // The ceiling of the kept unused mip levels (`crate::mips`, `kept_cap`): texture memory, no
    // pipeline, translation or description follows from it (upstream larp 22e84b858).
    "LARP_KEPT_MIPS_MB",
    // What a pipeline's first bind says (`super::identity`): no pipeline changes.
    "LARP_PSO_IDENTITY",
    // RT-WOBBLE: how many jitter positions the title is told a cycle has under Ray
    // Reconstruction (`crate::dlss`): a number the title's camera takes, no program or pipeline.
    "LARP_RR_JITTER_PHASES",
    // PORTS-GPU (dilih 1.4.1 and aptenstudio ports): barrier scopes, no shader or description.
    "LARP_DEEP_BARRIERS",
    // Which title calls are recorded at all (those with no work are not): no pipeline.
    "LARP_SKIP_EMPTY_WORK",
    // How retired host objects wait for their submission (`crate::host` `retirebuckets`).
    "LARP_RETIRE_BUCKETS",
    // Which thread makes a mip handle's host texture (`crate::mips` `ahead`), as LARP_MIP_PRECREATE.
    "LARP_MIPS_AHEAD",
    // HEAP-COMPACTION: where textures and buffers lie on the card, and how much the title streams
    // (`crate::compact`, `crate::cardmem`): no shader, pipeline or description follows from it.
    "LARP_TEX_COMPACT",
    "LARP_CHUNK_COMPACT",
    "LARP_ELASTIC_BUDGET",
    "LARP_STREAM_PRESSURE",
    // DRIVE-BENCH: the title spawns no traffic (`apps/larp` `hooks::population`): no pipeline.
    "LARP_BENCH_NO_TRAFFIC",
    "LARP_BENCH_SPAWN_CENSUS",
    // DRIVE-BENCH: where the player is, logged (`larp_hle::vehicle`): no pipeline.
    "LARP_BENCH_POSE",
    // The control port moves the player (`larp_hle::teleport`): no pipeline.
    "LARP_TELEPORT",
    // The bench camera (`larp_hle::benchcam`): which camera the title draws from, no shader of ours.
    "LARP_BENCH_CAM",
    "LARP_BENCH_WRITE_ALLOW",
    // The in-game clock and weather held still (`larp_hle::benchworld`): no pipeline.
    "LARP_BENCH_CLOCK",
    "LARP_BENCH_WEATHER",
    // The performance panel's size at the start (`crate::overlay::perf`): what is drawn over the
    // picture, nothing a pipeline follows from. `larp run` sets it from the menu's file.
    "LARP_PERF_OVERLAY",
    // DRIVE-BENCH: how far off its path the follower may get (`larp_hle` `gameinput::follow`): no pipeline.
    "LARP_BENCH_FOLLOW_LIMIT",
    // DRIVE-BENCH: the host's input kept from the title in a driven run (`larp_hle` `gameinput`): no pipeline.
    "LARP_BENCH_NO_HOST_INPUT",
    // PERF/LOWS-1: the DirectStorage workers' thread priority (`larp_hle` `dstorage`): no pipeline.
    "LARP_DSTORAGE_PRIORITY",
    "LARP_STREAM_WAITS",
    // Runtime-only Tracy witness for texture upload drain stalls.
    "LARP_TEX_DRAIN_TRACE",
    // PERF/STREAM: how many DirectStorage workers decompress (`larp_hle` `dstorage`): no pipeline.
    "LARP_DSTORAGE_WORKERS",
    // ROOT-VIEWS-50: direct views read past their end bound in place, not copied (`crate::draw`): no pipeline.
    "LARP_DIRECT_NO_PAD",
    "LARP_DIRECT_CBV_RING",
    "LARP_DIRECT_PAD_TAIL",
    "LARP_COPY_ORDER_EARLY",
    "LARP_GRAPH_DEFER_PICKS",
    "LARP_COPY_RECORD_SPLIT",
    "LARP_TEX_ARENA_SINGLE",
    "LARP_TEX_COMPACT_BUDGET_US",
    "LARP_TEX_DRAIN_BUDGET_US",
    "LARP_TEX_DRAIN_OFFTHREAD",
    // PACING-2 (`crate::host` `front`, `crate::idlesend`): in which call and when uploads go up.
    "LARP_TEX_DRAIN_IN_PRELUDE",
    "LARP_UPLOAD_PRELUDE",
    "LARP_UPLOAD_WHEN_IDLE",
    "LARP_TEX_MAKE_AHEAD",
    "LARP_HITCH_LINE_MS",
    "LARP_COMPUTE_LIST_REUSE",
    "LARP_MIP_LAND_POOL",
    "LARP_LIST_STAMP_WARM",
    // WARM-HOLD-CAP: when the loading hold ends (`super::make`): no pipeline.
    "LARP_WARM_HOLD_MAX_S",
    // MEM-PRO2: host memory only (`crate::heaps` empty PC heaps kept, `crate::host` list scratch kept): no pipeline.
    "LARP_PC_HEAP_KEEP",
    "LARP_SCRATCH_KEEP_MB",
    // MEM-PRO2 round 2: the count's holders-only trim (also covered by the LARP_RAM_ prefix) and the memory account at INFO.
    "LARP_RAM_TRIM_HOLDERS",
    "LARP_HOSTMEM_INFO",
    // What more the memory account says (`crate::vramaccount`): counts and a log line, no pipeline.
    "LARP_COPY_LEN_HIST",
    "LARP_RT_ACCOUNT",
    // Where small host copies lie on the card (`crate::reuse::small`): no pipeline.
    "LARP_COPY_SLAB",
    // What became of each texture object (`crate::vramcut::census`): records and log lines, no pipeline.
    "LARP_TEX_CENSUS",
    // The far streamed textures while the card is past its budget (`crate::vramcut::over`): no pipeline.
    "LARP_VRAM_OVER",
    // The title's stream budget while it does not fit the card (`crate::pager::fit`): no pipeline.
    "LARP_STREAM_FIT",
    // How a list's buffer of constants on the card is sized (`crate::host`): no pipeline.
    "LARP_RAM_VRAM_CONSTANTS_KB",
    "LARP_CARD_CONSTANTS_GROW",
    // VRAM2: whose buffer a list's constants go to: no pipeline.
    "LARP_RAM_VRAM_CONSTANTS_SHELF",
    // VRAM2: which heap a streamed texture goes to and when an empty one goes (`crate::texheap`): no pipeline.
    "LARP_RAM_TEX_HEAP_IDLE",
    "LARP_RAM_TEX_HEAP_PACK",
    // VRAM3: heaps emptied whole by moving their textures (`crate::mips::drain`): no pipeline.
    "LARP_RAM_TEX_HEAP_COMPACT",
    // VRAM-GOV: when the layer's own card memory releases run (`crate::cardmem::governor`): no pipeline.
    "LARP_VRAM_GOV",
    // MEM-PRO3 (round 3, also covered by the LARP_RAM_ prefix): idle pipelines released and remade
    // (`pipeline::make::idle`), the inflate scratch pool cap (larp-hle dstorage), the per-list
    // keep cap (`crate::host`), shader containers reread from the warm book (`pipeline::bytes`),
    // rounded DXIL eviction and its cold age (`pipeline::code`), depth twins made at first ask
    // (`crate::resource`). None changes a translation or a description.
    "LARP_RAM_PIPELINE_IDLE",
    "LARP_RAM_PIPELINE_IDLE_COMPUTE",
    "LARP_RAM_PIPELINE_IDLE_LOW_MB",
    "LARP_RAM_INFLATE_POOL_MB",
    "LARP_RAM_SHADER_CONTAINERS",
    "LARP_RAM_DXIL_EVICT_ROUNDED",
    "LARP_RAM_DXIL_COLD_S",
    "LARP_RAM_TWIN_LAZY",
    // RAMHOLD (also covered by the LARP_RAM_ prefix): upload staging arenas shared between
    // their users (`crate::staging`): host memory only, no pipeline.
    "LARP_RAM_STAGING_SHARE_MB",
    // RAMHOLD: the pieces' upload buffers reused and let go idle (`crate::pieces`).
    "LARP_RAM_PIECES_LET_GO",
    // MEM-PRO2 round 4 (also covered by the LARP_RAM_ prefix): the feed's card upload buffers
    // kept and reused (`crate::texevents`), the stream's world gate (`pipeline::make::stream`).
    "LARP_RAM_UPLOAD_CARD_KEEP_MB",
    "LARP_RAM_STREAM_IN_PLAY",
    // MEM-PRO2 round 6: LARP_RAM_STREAM_IN_PLAY=3's settings (`pipeline::make::stream` Knobs3).
    "LARP_RAM_STREAM_FREE_MB",
    "LARP_RAM_STREAM_CLEAR_MB",
    "LARP_RAM_STREAM_PER_S",
    "LARP_RAM_STREAM_AHEAD",
    "LARP_RAM_STREAM_BEHIND",
    "LARP_RAM_STREAM_ROUTE_S",
    "LARP_RAM_STREAM_CORE",
    "LARP_RAM_STREAM_LEAD_S",
    "LARP_RAM_STREAM_PREFETCH_S",
    "LARP_RAM_STREAM_TIMES",
    // In-play grace, upload bound and PC heap keep affect host memory only.
    "LARP_RAM_STREAM_GRACE_S",
    "LARP_RAM_PLAY_UPLOAD_BOUND_MB",
    "LARP_RAM_PLAY_HEAP_KEEP",
    // MEM-PRO2 round 8 (also covered by the LARP_RAM_ prefix): card memory holders' line, kept
    // mip textures by age, alias through buffers idle, geometry tile mappings on the copy queue.
    "LARP_RAM_VRAM_HOLDERS",
    "LARP_RAM_VRAM_KEPT_AGE_S",
    "LARP_RAM_VRAM_THROUGH_IDLE_S",
    "LARP_RAM_TILES_ON_COPY",
    // RAM-TWIN-1 (also covered by the LARP_RAM_ prefix): no PC twin for card-only arena GPU
    // chunks (`crate::cardonly`): host memory only, no pipeline.
    "LARP_RAM_CARD_ONLY",
    "LARP_RAM_CARD_ONLY_AGE_S",
    "LARP_RAM_CARD_ONLY_MB",
    "LARP_RAM_CARD_ONLY_SLICE_KB",
    "LARP_RAM_CARD_ONLY_FUSE_MB",
    "LARP_RAM_GIVE_SPREAD",
    // RAM-60 (also covered by the LARP_RAM_ prefix): cold title CPU memory out of the working
    // set (`crate::coldram`): host memory only, no pipeline.
    "LARP_RAM_COLD",
    "LARP_RAM_COLD_AGE_S",
    "LARP_RAM_COLD_MB",
    "LARP_RAM_COLD_SLICE_KB",
    "LARP_RAM_COLD_FUSE_MB",
    "LARP_RAM_COLD_BLOCK_KB",
    "LARP_RAM_COLD_LOW_MB",
    "LARP_STREAM_WAKE",
    // PERF/LOWS-1 (upstream #6004): the title's recording threads' priority (`crate::list`).
    "LARP_OPT_RECORD_PRIORITY",
    // PERF/LOWS-1: which pipelines are made ahead and kept (`super::make`), as LARP_QUAD_PREWARM
    // and LARP_KEEP_DRAWN_PIPELINES: what each is made from, and so its blob's name, is unchanged.
    "LARP_PREWARM_EFFECT_QUADS",
    // PERF/LOWS-1: binds made pipelines once on a list never executed (`super::make` `prebind`).
    "LARP_PIPELINE_PREBIND",
    // PERF/LOWS-1: how many pipeline workers build at once under memory pressure (`super::make` `memlimit`).
    "LARP_PSO_MEMORY_LIMIT",
    // PIPELINE-SPEED-1: log lines of the time of making pipelines by stage (`super::make` `stagetimes`).
    "LARP_PIPELINE_STAGE_TIMES",
    // PIPELINE-SPEED-1: drawn pipelines let go for low memory during the hold are made again
    // before it ends (`super::make`): which are resident, not what any is made from.
    "LARP_REKEEP_DRAWN",
    // PIPELINE-SPEED-1: the slowest listed pipelines no draw asked for are made earlier and
    // kept (`super::make::slow`): order and residency, not what any is made from.
    "LARP_KEEP_SLOW",
    // PIPELINE-SPEED-1: unused resident pipelines are let go while memory is low and made
    // again (`super::make::stream`): residency, not what any is made from; and its two marks.
    "LARP_PIPELINE_STREAM",
    "LARP_PIPELINE_STREAM_LOW_MB",
    "LARP_PIPELINE_STREAM_CLEAR_MB",
    // WARMFIRST: a pipeline not made is queued on the workers at the title's set, ahead of its draw
    // (`super::make::loadahead`): when one is made, not what it is made from.
    "LARP_LOAD_AHEAD",
    // FIRSTDRAW-1: which pipelines are resident and when they are made again, not what any is made
    // from (`make::shipped`, `make::loadahead`); and where a translation's bytes are read again
    // (`code`), checked to be the same.
    "LARP_DRAWN_SHIPPED",
    "LARP_CREATE_AHEAD",
    "LARP_CREATE_HOLD_MS",
    "LARP_SHADER_CODE_DIRECT",
    "LARP_RAM_HEAP_SAMPLE",
    // MEMORY-1: a driver-memory budget for speculative resident pipelines (`super::make::admit`):
    // residency, not what any is made from.
    "LARP_PIPELINE_ADMIT_MB",
    "LARP_PIPELINE_ADMIT_KB",
    "LARP_MI_PURGE",
    "LARP_MI_SOFT",
    "LARP_MI_COLLECT",
    "LARP_DSTORAGE_TLS_TRIM",
    "LARP_SHADER_DXIL_EVICT",
    "LARP_XMEM_LAZY_COMMIT",
    "LARP_CAPTURE_SIZE",
    "LARP_CAPTURE_MEM_MB",
    // VFRCP-MESH-PREPASS-1 (vfrcp/Larp-vfrcp d66754e0, 4dc383f5, GPL-3.0-or-later): which mesh
    // programs run their compute prepass + thin mesh pipelines (separate pipelines of their own)
    // and how runs of prepasses are held; no base translation or pipeline blob changes.
    "LARP_MESH_PREPASS",
    "LARP_MESH_PREPASS_RUNS",
    "LARP_MESH_PREPASS_BOUNDED",
    "LARP_MESH_PREPASS_DRAWS",
    "LARP_MESH_PREPASS_WAIT",
    "LARP_MESH_PREPASS_CULL",
    // The title's record allocation and overflow guard leave PSOs unchanged (upstream #371).
    "LARP_RECORD_POOL",
    // The input mapping and button prompts, and the mouse and driving knobs
    // with them: the play launchers set different values of the first four
    // (mnk/pad, keys/xbox/playstation) and of the last two between them, and
    // all of them are read in `larp_hle`'s input module (`gameinput`) or in
    // the host's window - none reaches a pipeline's description or a
    // translation's settings. Leaving them in the identity threw the warm
    // manifest away every time a run switched between launchers (say
    // keyboard/mouse to a pad), and the whole description of the drawn
    // pipelines was then made again: a minute or more of worker time, on
    // every change of controller.
    "LARP_CONTROLS",
    "LARP_PROMPTS",
    "LARP_MOUSE_CAMERA",
    "LARP_KEYBOARD_DRIVING",
    "LARP_VEHICLE_AUTO_CENTER",
    "LARP_SMOOTH_STEERING",
    // Start options of the settings menu that `larp run` sets from the
    // menu's file (#6794): the advisor, the picture's stretch (`planes`),
    // the window's display mode (the presenter; Alt+Enter keeps it for the
    // next start), and the DualSense and haptics options (`larp_hle`'s
    // input module). The planes make their own pipelines on the device,
    // apart from the title's pipelines and their blobs, so none of these
    // reaches a title pipeline's description or a translation's settings.
    // In the identity, each change of one of them in the menu threw the
    // warm manifest away at the next start. The performance panel's are
    // above (`LARP_PERF_OVERLAY`) and under the `LARP_PANEL_` prefix; the
    // menu's frame-generation options stay in the identity.
    "LARP_NO_ADVISOR",
    "LARP_STRETCH",
    "LARP_DISPLAY_MODE",
    "LARP_DS_TRIGGERS",
    "LARP_DS_TRIGGER_STRENGTH",
    "LARP_DS_LIGHTBAR",
    "LARP_DS_HAPTICS",
    "LARP_HAPTICS_GAIN_DB",
    // Host-runtime fast-path optimizations and fence-wait detours (`perf_flags`, #6733):
    // they alter host list scheduling, view mirroring, copy batching and heap
    // table lookup caching, never a pipeline's description or translation.
    "LARP_OPT_COPY_BATCH",
    "LARP_OPT_VIEW_MIRROR",
    "LARP_OPT_LIST_REUSE",
    "LARP_OPT_RELEASE_HELD",
    // Startup-only Windows process execution-speed policy.
    "LARP_UNFOCUSED_HIGHQOS",
    "LARP_OPT_FENCE_WAIT",
    "LARP_FAST_HEAP_TABLES",
    // Periodic diagnostics (`sessionwatch`).
    "LARP_SESSION_WATCH",
    // WDDM residency priority tagging (`residency`): only selects priority
    // tiers on existing allocations; resource and PSO descriptions stay equal.
    "LARP_RESIDENCY_PRIORITY",
    "LARP_RESIDENCY_ALIAS_POOL",
    // HLE working-set accounting (`xmem`) and movie-skip hooks (`bink`): never
    // reach GPU pipeline creation or shader translation.
    "LARP_TITLE_MEMORY",
    "LARP_SKIP_INTRO",
    "LARP_SKIP_BINK",
];
/// Nor do those with these prefixes.
/// `LARP_CARD_TIMES_` (`_ALL`, `_TOP`): how many card-time rows are printed. `LARP_PANEL_`: how
/// the performance panel and the slowdown card look and whether they show (`crate::overlay`),
/// set by `larp run` from the menu's file. `LARP_FRAME_GRAPH` (and its `_EVERY`, `_FRAMES`,
/// `_MIN_SEGMENTS`, `_DIR`): the frame-graph record (`crate::framegraph`), which changes no
/// pipeline.
const RUNTIME_ONLY_PREFIXES: [&str; 6] = ["LARP_PRELOAD_", "LARP_LOG_", "LARP_RAM_", "LARP_CARD_TIMES_", "LARP_PANEL_", "LARP_FRAME_GRAPH"];
/// Raw spellings already represented by the resolved translation settings.
/// `LARP_HOST_FLOAT` is hashed as effective bits and `LARP_HOST_NVIDIA` as
/// the probed host vendor; the latter environment variable is only used by
/// the offline translate command, not runtime device selection.
const TRANSLATION_SETTINGS_ENV: &[&str] = &["LARP_HOST_FLOAT", "LARP_HOST_NVIDIA"];
/// Nor do these folders and files, which say where larp keeps or finds
/// things outside the title's pipelines: its data, the blobs' folder (which
/// is in the identity as the folder itself), captures, the input script
/// and the input recording, the bench's path recording and the path it follows,
/// controls, and the upscaler, frame generation and pad libraries. Moving
/// one, or only quoting it differently, changed the hash and kept no
/// manifest before (the paths themselves are still read by their own code,
/// with its own rules). Not
/// `LARP_SHADER_REPLACE`, whose replacements a description is made from, nor
/// `LARP_GAME_DIR`, the title itself.
const PLACES: [&str; 17] = [
    "LARP_DATA_DIR",
    "LARP_CACHE_DIR",
    "LARP_CACHE_BESIDE_GAME",
    // How the shader cache keeps an entry (`crate::shader_cache`): no translation follows from it.
    "LARP_CACHE_RECORDS",
    "LARP_CAPTURE",
    "LARP_CONTROL_DIR",
    "LARP_INPUT_SCRIPT",
    "LARP_INPUT_RECORD",
    "LARP_BENCH_PATH_RECORD",
    "LARP_BENCH_FOLLOW",
    "LARP_CONTROLS_INI",
    "LARP_DLSS_PATH",
    "LARP_FSR_PATH",
    "LARP_DITTOSR_PATH",
    "LARP_STREAMLINE_DIR",
    "LARP_SDL_PATH",
    "LARP_MFG_UNLOCKER_DLL",
];

/// `LARP_WARM_MANIFEST`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Verify,
}

/// The words `LARP_WARM_MANIFEST` takes.
const WORDS: [&str; 9] = ["0", "off", "false", "no", "1", "on", "true", "yes", "verify"];

/// `LARP_WARM_MANIFEST`'s mode: on unless an off word or `verify`; a value
/// that is none of [`WORDS`] warns (`larp_core::switch::word_in`) and is on.
fn parse_mode(value: Option<&OsStr>) -> Mode {
    match larp_core::switch::word_in("LARP_WARM_MANIFEST", value, &WORDS) {
        Some("0" | "off" | "false" | "no") => Mode::Off,
        Some("verify") => Mode::Verify,
        _ => Mode::On,
    }
}

/// What `Pending::make` does with a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Warm {
    /// Describes and makes it as without a manifest (`blobs::unless_on_disk`).
    Normal,
    /// Passes it over: its blob is on disk under the name the manifest has.
    Skip,
    /// Describes it as without a manifest and checks the name against it.
    Verify,
}

/// What `Pending::make` does with a pipeline made only for its blob
/// (`warming`), given whether the manifest has a name for it (`listed`) and
/// whether a blob of that name is on disk.
pub(crate) fn warm_decision(mode: Mode, warming: bool, listed: bool, on_disk: bool) -> Warm {
    if !warming || !listed || !on_disk {
        return Warm::Normal;
    }
    match mode {
        Mode::Off => Warm::Normal,
        Mode::On => Warm::Skip,
        Mode::Verify => Warm::Verify,
    }
}

/// Pipelines passed over by the manifest, and entries `verify` found wrong.
pub(crate) static SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(crate) static MISMATCHED: AtomicU64 = AtomicU64::new(0);

type Entries = HashMap<[u8; 16], [u8; 16]>;

struct Loaded {
    mode: Mode,
    path: PathBuf,
    identity: [u8; IDENTITY],
    state: Mutex<State>,
}

struct State {
    entries: Entries,
    /// Changed since the file was read or written.
    dirty: bool,
}

static MANIFEST: OnceLock<Loaded> = OnceLock::new();
/// One save at a time, in the order their contents were taken.
static FLUSHING: Mutex<()> = Mutex::new(());

fn state(loaded: &Loaded) -> std::sync::MutexGuard<'_, State> {
    loaded.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Reads the manifest of this build, if it is on (`make::listed`, before
/// the listed pipelines are queued; until then every pipeline is made as
/// without one). Hashes the executable, on the calling thread.
pub(crate) fn load() {
    if MANIFEST.get().is_some() {
        return;
    }
    let mode = parse_mode(std::env::var_os("LARP_WARM_MANIFEST").as_deref());
    if mode == Mode::Off {
        tracing::info!("pipeline warm manifest: off (LARP_WARM_MANIFEST)");
        return;
    }
    let Some(dir) = super::blobs::entries_dir() else {
        tracing::debug!("pipeline warm manifest: off, the pipelines' blobs are not kept on disk");
        return;
    };
    let began = std::time::Instant::now();
    let Some(identity) = identity_now(dir) else { return };
    // COMPILE-SPEED-1 (`LARP_WARM_MANIFEST_SETS`): one file per identity, so a run of a
    // setting or build met before finds its own; off, the one file as before.
    let sets = sets_on();
    let path = if sets { set_path(dir, &identity) } else { dir.join(FILE) };
    if sets {
        prune_sets(dir, &path);
    }
    let read = |path: &Path| std::fs::read(path);
    let first = read(&path);
    // The one file of the path as before, when it is of this identity (a run before the switch).
    let first = match first {
        Err(e) if sets && e.kind() == io::ErrorKind::NotFound => read(&dir.join(FILE))
            .ok()
            .filter(|b| decode(b, &identity).is_some())
            .ok_or(e),
        other => other,
    };
    let (entries, found) = match first {
        Ok(bytes) => match decode(&bytes, &identity) {
            Some(entries) => (entries, "this build's"),
            None => (Entries::new(), STALE),
        },
        Err(e) if e.kind() == io::ErrorKind::NotFound => (Entries::new(), "none"),
        Err(e) => {
            tracing::warn!(error = %e, path = %path.display(), "pipeline warm manifest: not read, written anew");
            (Entries::new(), "unreadable")
        }
    };
    let count = entries.len();
    let loaded = Loaded { mode, path, identity, state: Mutex::new(State { entries, dirty: false }) };
    if MANIFEST.set(loaded).is_err() {
        return;
    }
    let ms = began.elapsed().as_millis() as u64;
    if count > 0 {
        tracing::info!(entries = count, ?mode, ms, "pipeline warm manifest: loaded, pipelines with a blob on disk are passed over undescribed");
    } else if found == STALE {
        // Every pipeline is then described again (a minute or more): say
        // so where a release build's log shows it.
        tracing::info!(
            ?mode,
            ms,
            "pipeline warm manifest: made under another build, driver or another setting a pipeline depends on; not used, written anew"
        );
    } else {
        tracing::debug!(file = found, ?mode, ms, "pipeline warm manifest: no entries");
    }
}

/// COMPILE-SPEED-1: `LARP_WARM_MANIFEST_SETS` (launch, read once): `1`/`on` keeps one
/// manifest file per identity (`warm-manifest-v1-<identity>.bin`, the [`SETS_KEPT`] last
/// used), so that an A/B arm whose switches or build were met before passes over its
/// pipelines again instead of describing all of them (on unset too: the code's default since
/// 21 Dec); off (`0`): the one file.
/// The identity, and what an entry is trusted for, are as before.
fn sets_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_sets(std::env::var("LARP_WARM_MANIFEST_SETS").ok().as_deref());
        if on {
            tracing::info!(kept = SETS_KEPT, "pipeline warm manifest (LARP_WARM_MANIFEST_SETS): one file per identity");
        }
        on
    })
}

fn parse_sets(value: Option<&str>) -> bool {
    matches!(value.map(|v| v.trim().to_ascii_lowercase()).as_deref(), None | Some("1" | "on" | "true" | "yes"))
}

/// How many manifests of other identities are kept (about 3.4 MB each at 105,000 entries).
const SETS_KEPT: usize = 16;

/// The file of the manifest of `identity` with `LARP_WARM_MANIFEST_SETS`.
fn set_path(dir: &Path, identity: &[u8; IDENTITY]) -> PathBuf {
    let hex: String = identity[..8].iter().map(|b| format!("{b:02x}")).collect();
    dir.join(format!("warm-manifest-v1-{hex}.bin"))
}

/// Removes the per-identity manifests past the [`SETS_KEPT`] most recently written, never
/// `own`.
fn prune_sets(dir: &Path, own: &Path) {
    let Ok(read) = std::fs::read_dir(dir) else { return };
    let mut sets: Vec<(std::time::SystemTime, PathBuf)> = read
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with("warm-manifest-v1-") && n.ends_with(".bin")))
        .filter(|e| e.path() != own)
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    sets.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, path) in sets.into_iter().skip(SETS_KEPT) {
        let _ = std::fs::remove_file(path);
    }
}

/// The mode of a loaded manifest; [`Mode::Off`] without one.
pub(crate) fn mode() -> Mode {
    MANIFEST.get().map_or(Mode::Off, |loaded| loaded.mode)
}

/// The blob's name the manifest has for the title pipeline with `key`.
pub(crate) fn expected(key: &str) -> Option<String> {
    let loaded = MANIFEST.get()?;
    let key = hex16(key)?;
    let name = *state(loaded).entries.get(&key)?;
    Some(to_hex(&name))
}

/// The title pipeline with `key` was made, loaded or passed over under the
/// blob's name `name` (`blobs::take_last_name`). A key or name that is not
/// 32 lower-case hex digits is not kept. A name that holds this run's own
/// static sampler places (`run_own`, `super::samplers::take_run_own`) is not
/// kept either, and drops the key's entry: a later run never reads that blob,
/// and would pass the pipeline over for an older one of another name.
pub(crate) fn note(key: &str, name: Option<String>, run_own: bool) {
    let Some(loaded) = MANIFEST.get() else { return };
    let mut state = state(loaded);
    if described_into(&mut state.entries, key, name.as_deref(), run_own) {
        state.dirty = true;
    }
}

/// [`note`] in `entries`; whether that changed them.
fn described_into(entries: &mut Entries, key: &str, name: Option<&str>, run_own: bool) -> bool {
    if run_own {
        return hex16(key).is_some_and(|key| entries.remove(&key).is_some());
    }
    name.is_some_and(|name| note_into(entries, key, name))
}

/// Puts `key`'s `name` in `entries`; whether that changed them.
fn note_into(entries: &mut Entries, key: &str, name: &str) -> bool {
    let (Some(key), Some(name)) = (hex16(key), hex16(name)) else { return false };
    entries.insert(key, name) != Some(name)
}

/// Drops the entry of the title pipeline with `key`.
pub(crate) fn forget(key: &str) {
    let (Some(loaded), Some(key)) = (MANIFEST.get(), hex16(key)) else { return };
    let mut state = state(loaded);
    if state.entries.remove(&key).is_some() {
        state.dirty = true;
    }
}

/// `verify`: whether the name the pipeline with `key` was described under
/// (`actual`) is the one the manifest has; a mismatch is counted and said.
pub(crate) fn verified(key: &str, expected: &str, actual: Option<&str>) -> bool {
    if actual == Some(expected) {
        return true;
    }
    let n = MISMATCHED.fetch_add(1, Ordering::Relaxed);
    if n < 16 {
        tracing::warn!(
            pipeline = key,
            expected,
            actual = actual.unwrap_or("none"),
            "pipeline warm manifest: an entry names another blob than the pipeline's (LARP_WARM_MANIFEST=verify), it is replaced"
        );
    }
    false
}

/// Writes the manifest if it changed (`blobs::save_created`): the number of
/// entries written, `None` without a manifest or a change. A failed write
/// is tried again at the next save.
pub(crate) fn flush() -> Option<io::Result<usize>> {
    let loaded = MANIFEST.get()?;
    let _one = FLUSHING.lock().unwrap_or_else(|e| e.into_inner());
    let entries: Vec<([u8; 16], [u8; 16])> = {
        let mut state = state(loaded);
        if !state.dirty {
            return None;
        }
        state.dirty = false;
        state.entries.iter().map(|(k, v)| (*k, *v)).collect()
    };
    let count = entries.len();
    let bytes = encode(&loaded.identity, entries);
    match write_whole(&loaded.path, &bytes) {
        Ok(()) => {
            tracing::debug!(
                entries = count,
                skipped = SKIPPED.load(Ordering::Relaxed),
                mismatched = MISMATCHED.load(Ordering::Relaxed),
                "pipeline warm manifest: written"
            );
            Some(Ok(count))
        }
        Err(e) => {
            state(loaded).dirty = true;
            Some(Err(e))
        }
    }
}

/// The file's entries, if it is a manifest of `identity`.
fn decode(bytes: &[u8], identity: &[u8; IDENTITY]) -> Option<Entries> {
    if bytes.len() < HEADER || &bytes[..MAGIC.len()] != MAGIC || bytes[MAGIC.len()..HEADER] != identity[..] {
        return None;
    }
    let mut entries = Entries::new();
    // `chunks_exact` leaves a torn last record out.
    for record in bytes[HEADER..].chunks_exact(RECORD) {
        let (key, name) = record.split_at(16);
        if let (Ok(key), Ok(name)) = (key.try_into(), name.try_into()) {
            entries.insert(key, name);
        }
    }
    Some(entries)
}

/// The file of `entries` (in sorted order, so that one content is one file).
fn encode(identity: &[u8; IDENTITY], mut entries: Vec<([u8; 16], [u8; 16])>) -> Vec<u8> {
    entries.sort_unstable();
    let mut bytes = Vec::with_capacity(HEADER + entries.len() * RECORD);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(identity);
    for (key, name) in entries {
        bytes.extend_from_slice(&key);
        bytes.extend_from_slice(&name);
    }
    bytes
}

/// Writes `bytes` to a temporary name beside `path`, renamed over it when
/// whole: the file under `path` is always a whole one.
pub(super) fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = path.with_file_name(format!("warm-manifest-v1.{}.tmp", std::process::id()));
    let written = File::create(&tmp)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_data()
        })
        .and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

/// 32 lower-case hex digits as 16 bytes; `None` for anything else.
pub(super) fn hex16(text: &str) -> Option<[u8; 16]> {
    let digits = text.as_bytes();
    if digits.len() != 32 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut bytes = [0u8; 16];
    for (byte, pair) in bytes.iter_mut().zip(digits.chunks_exact(2)) {
        *byte = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Some(bytes)
}

fn to_hex(bytes: &[u8; 16]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::with_capacity(32), |mut text, b| {
        let _ = write!(text, "{b:02x}");
        text
    })
}

/// What a blob's name follows from, beyond the title pipeline's key.
#[derive(Clone)]
struct Parts {
    /// The blobs' folder (adapter, driver and PIX mode, or vkd3d-proton's host).
    dir: Vec<u8>,
    /// The executable's hash: the translator, the host's description of a
    /// pipeline and every other compiled part; with `LARP_CACHE_KEY_STABLE` on, the
    /// digest of the code a description follows from instead ([`code_part`]).
    exe: [u8; 32],
    /// The translation's settings ([`translation_settings`]); its sources
    /// are in [`Parts::exe`].
    translation: [u8; 32],
    diagnostics: bool,
    /// The shader replacements (`crate::shader_replace::identity`).
    replacements: [u8; 32],
    /// The NVIDIA driver's version and whether the GPU is a Blackwell
    /// (they choose a replacement's variant).
    driver: Option<u32>,
    blackwell: bool,
    /// What the static samplers' places in a name are this run
    /// (`super::samplers::identity`): the list's, as many of them as were
    /// placed, or unordered.
    samplers: Vec<u8>,
    /// The loaded D3D12 runtime's modules: path, size and time.
    modules: [Vec<u8>; 2],
    /// The `LARP_` and `VKD3D_` variables that may change a description.
    env: Vec<(Vec<u8>, Vec<u8>)>,
}

impl Parts {
    fn identity(&self) -> [u8; IDENTITY] {
        let mut hash = blake3::Hasher::new();
        let mut part = |bytes: &[u8]| {
            hash.update(&(bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        };
        part(VERSION);
        part(&self.dir);
        part(&self.exe);
        part(&self.translation);
        part(&[u8::from(self.diagnostics)]);
        part(&self.replacements);
        let mut driver = vec![u8::from(self.driver.is_some())];
        driver.extend_from_slice(&self.driver.unwrap_or(0).to_le_bytes());
        driver.push(u8::from(self.blackwell));
        part(&driver);
        part(&self.samplers);
        for module in &self.modules {
            part(module);
        }
        part(&(self.env.len() as u64).to_le_bytes());
        for (key, value) in &self.env {
            part(key);
            part(value);
        }
        *hash.finalize().as_bytes()
    }
}

/// This run's identity, `None` (no manifest) if the executable cannot be read.
fn identity_now(dir: &Path) -> Option<[u8; IDENTITY]> {
    // LARP-CACHE-KEY-2: with `LARP_CACHE_KEY_STABLE` on (the default), the code a
    // description follows from ([`code_part`]) stands where the executable's hash stood.
    if crate::shader_cache::stable_key() {
        return Some(parts_now(dir, code_part(env!("LARP_DESCRIPTION_CODE"), larp_shader::code_key::identity())).identity());
    }
    let exe = match exe_hash() {
        Ok(exe) => exe,
        Err(e) => {
            tracing::warn!(error = %e, "pipeline warm manifest: off, the executable cannot be read");
            return None;
        }
    };
    Some(parts_now(dir, exe).identity())
}

/// LARP-CACHE-KEY-2: the part that stands for the code with `LARP_CACHE_KEY_STABLE` on:
/// the digest of the code a description follows from (`LARP_DESCRIPTION_CODE`, made by
/// `build.rs`: this crate, the crates it builds on, the lock file, the toolchain, the
/// shaders compiled in, the profile and features) and the translator's digest. Every other
/// part (the blobs' folder with the adapter and driver, the translation's settings, the
/// replacements, the NVIDIA driver, the static samplers' places with their generation, the
/// D3D12 runtime, the environment) is as before.
fn code_part(description: &str, translator: &[u8; 32]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(b"LARP-CACHE-KEY-2 warm manifest code part v1");
    hash.update(&(description.len() as u64).to_le_bytes());
    hash.update(description.as_bytes());
    hash.update(translator);
    *hash.finalize().as_bytes()
}

/// This run's [`Parts`] with `exe` as the code's part.
fn parts_now(dir: &Path, exe: [u8; 32]) -> Parts {
    let host = crate::host::host();
    Parts {
        dir: dir.as_os_str().as_encoded_bytes().to_vec(),
        exe,
        translation: translation_settings(),
        diagnostics: cfg!(feature = "diagnostics"),
        replacements: crate::shader_replace::identity(),
        driver: host.and_then(|h| h.nvidia_driver_version()),
        blackwell: host.is_some_and(|h| h.is_nvidia_blackwell()),
        // After the host is made: its device primes the samplers.
        samplers: super::samplers::identity(),
        modules: [module("d3d12.dll"), module("D3D12Core.dll")],
        env: blob_env(std::env::vars_os()),
    }
}

/// The settings a translation runs with, as the shader cache's identity
/// takes them in: `build` in `crate::shader_cache` hashes the translator's
/// sources (`larp_shader::sources`), its own source,
/// the loop limit (`larp_shader::emit::loop_limit`), the view heap's null
/// slot (`view_heap_limit`) and the end of the title's slots there
/// (`view_title_limit`), whether the host runs waves of 32
/// (`host_uses_wave32`), the host's float lowering mode
/// (`host_float_bits`), whether the host is NVIDIA's (`host_nvidia`),
/// whether native FP16 lowering is active (`native_fp16_enabled`),
/// every switch a translation reads
/// (`larp_shader::SWITCHES`) and the clean-up passes (`shader_opt`). This
/// hashes the same settings, by the same accessors, the switches by name
/// whatever their prefix, so none is left to [`blob_env`]; the sources, that
/// file are in the executable's hash
/// ([`Parts::exe`]). Not `build`'s hash itself: that file is left as it is.
/// An input added to `build` is to be added here.
fn translation_settings() -> [u8; 32] {
    translation_settings_for(larp_shader::emit::host_float_bits())
}

/// [`translation_settings`], with the host's float bits given so a test can
/// prove they change the identity.
fn translation_settings_for(float_bits: u32) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&larp_shader::emit::loop_limit().to_le_bytes());
    // The view heap's limits follow from the host's regions, known once
    // they are probed (as the shader cache's identity probes them).
    crate::descriptor::host::probe_view_limit();
    hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
    hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
    // `LARP_HOST_FLOAT`: the shader cache hashes it, so a warm entry made
    // under another mode must not be reused.
    hash.update(&float_bits.to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::host_nvidia())]);
    hash.update(&[u8::from(larp_shader::emit::native_fp16_enabled())]);
    hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
    hash.update(&(larp_shader::SWITCHES.len() as u64).to_le_bytes());
    for name in larp_shader::SWITCHES {
        hash.update(&(name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        match larp_shader::switch_key_value(name) {
            Some(value) => {
                let value = value.as_encoded_bytes();
                hash.update(&[1]);
                hash.update(&(value.len() as u64).to_le_bytes());
                hash.update(value);
            }
            None => {
                hash.update(&[0]);
            }
        }
    }
    *hash.finalize().as_bytes()
}

fn exe_hash() -> io::Result<[u8; 32]> {
    let file = File::open(std::env::current_exe()?)?;
    let mut hash = blake3::Hasher::new();
    hash.update_reader(file)?;
    Ok(*hash.finalize().as_bytes())
}

/// The loaded module `name`: its path and the bytes of its file, or that it
/// is not loaded.
fn module(name: &str) -> Vec<u8> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    const ROOM: usize = 32_768;
    let mut out = name.as_bytes().to_vec();
    let wide: Vec<u16> = name.encode_utf16().chain(Some(0)).collect();
    // SAFETY: a terminated name; no reference is taken.
    let handle = unsafe { GetModuleHandleW(wide.as_ptr()) };
    if handle.is_null() {
        out.extend_from_slice(b": not loaded");
        return out;
    }
    let mut path = vec![0u16; ROOM];
    // SAFETY: a module's handle and a buffer of the length given.
    let length = unsafe { GetModuleFileNameW(handle, path.as_mut_ptr(), ROOM as u32) } as usize;
    // The whole buffer: a path cut short.
    let Some(path) = path.get(..length).filter(|p| !p.is_empty() && p.len() < ROOM) else {
        out.extend_from_slice(b": no path");
        return out;
    };
    let path = PathBuf::from(OsString::from_wide(path));
    out.extend_from_slice(b": ");
    out.extend_from_slice(path.as_os_str().as_encoded_bytes());
    match module_bytes(&path) {
        Ok(identity) => {
            out.push(1);
            out.extend_from_slice(&identity);
        }
        Err(e) => {
            out.push(0);
            out.extend_from_slice(format!(" unreadable {:?}", e.kind()).as_bytes());
        }
    }
    out
}

/// The bytes of the file at `path`, hashed: a replaced module changes this
/// even when its size and modification time are put back.
fn module_bytes(path: &Path) -> std::io::Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut hash = blake3::Hasher::new();
    hash.update_reader(&mut file)?;
    Ok(*hash.finalize().as_bytes())
}

// Old launchers and recorded arms still export these names. A stale setting must
// neither enable work nor invalidate a warm pipeline book. RAM names are already
// covered by the runtime-only prefix.
const RETIRED_ENV: &[&str] = &[
    "LARP_ASYNC_WIDEN",
    "LARP_WARM_WORKERS",
    "LARP_CULL_FIRST",
    "LARP_RT_ENHANCED_BARRIERS",
    "LARP_HEAP_COALESCE",
    "LARP_SUBMIT_ORDERED",
    "LARP_DISPATCH_GROUP",
    "LARP_SCOPED_COPY_BARRIER",
    "LARP_BARRIER_DEDUP",
    "LARP_BARRIER_SUBSUME",
    "LARP_CLAMP_SINGLE",
    "LARP_BATCH_INLINE_INDEX",
    "LARP_NARROW_INDIRECT",
    "LARP_PRESENT_AHEAD",
    // SWITCH-CLEANUP-2 (21 Dec): always on now, their switches gone.
    "LARP_CARD_DIRTY_FAST",
    "LARP_CARD_HEAP_COPIES",
    "LARP_COPY_PLAN_FUSED",
    "LARP_MIP_READ_UNLOCKED",
    "LARP_MIP_TRIM_ONCE",
    "LARP_READY_SCRATCH",
    "LARP_SAFECOPY_SMALL",
    "LARP_SCRATCH_MIDDLE",
    "LARP_RECT_INPUTS",
];

// SWITCH-CLEANUP-2 (21 Dec): switches whose measured value became the code's default, at that value.
// A launcher or arm that still sets one so describes every pipeline as the program alone does, so it
// keeps the book (the translator's own are keyed so by `larp_shader::key_value`).
const DEFAULT_ENV: &[(&str, &str)] = &[
    ("LARP_CPU_HELP", "1"),
    ("LARP_CPU_HELP_MS", "auto"),
    ("LARP_CPU_HELP_TEXTURES_LOW_MB", "512"),
    ("LARP_CPU_HELP_MEM_LOW_MB", "512"),
    ("LARP_STREAM_QUEUE", "1"),
    ("LARP_STREAM_BACKOFF", "floor"),
    ("LARP_STREAM_FLOOR_MB", "1024"),
    ("LARP_STREAM_NAME", "1"),
    ("LARP_STREAM_BOOST", "1"),
    ("LARP_STREAM_MEM", "1"),
    ("LARP_STREAM_TRIM", "1"),
    ("LARP_CACHE_KEY_RV", "1"),
    ("LARP_RQ_5475", "1"),
    ("LARP_CUT_DECODE", "1"),
    ("LARP_CUT_SHADOW_LOADS", "1"),
    ("LARP_TARGETED_UAV", "1"),
    ("LARP_DRAW_LEAN", "1"),
    ("LARP_LIST7_DIRECT", "1"),
    ("LARP_DIRTY_SPANS", "1"),
    ("LARP_LIBDEFLATE", "1"),
    ("LARP_PIPELINE_FASTPATHS", "1"),
    ("LARP_NATIVE_2DC364DF", "1"),
    ("LARP_NATIVE_940C2635", "1"),
    ("LARP_SHADOW_HISTORY", "strong"),
    // SWITCH-CLEANUP-2 step 4: the daily launcher's on-switches, code defaults since 21 Dec.
    ("LARP_LEGACY_MUL_FAST", "3"),
    ("LARP_F16_NATIVE", "1"),
    ("LARP_GATHER18_TABLE_HOIST", "1"),
    ("LARP_UNIFORM_JOINS", "1"),
    ("LARP_VODKA_EAE3498E", "1"),
    ("LARP_DEFER_LISTS", "1"),
    ("LARP_DXCACHE_WARM", "1"),
    ("LARP_COPY_SLAB_REUSE", "1"),
    ("LARP_PLACE_MOVE", "1"),
    ("LARP_CARD_HEAP_32", "1"),
    ("LARP_SPARSE_PRESSURE", "1"),
    ("LARP_ELASTIC_PRESSURE", "1"),
    ("LARP_RT_STALE_TRIM", "1"),
    ("LARP_RT_TILE_ISOLATION", "1"),
    ("LARP_NATIVE_F8425D3C", "1"),
];

/// Whether `key=value` is a [`DEFAULT_ENV`] switch at its default (case and spaces aside).
fn at_code_default(key: &OsStr, value: &OsStr) -> bool {
    let (key, value) = (key.to_string_lossy(), value.to_string_lossy());
    DEFAULT_ENV.iter().any(|(k, v)| key.eq_ignore_ascii_case(k) && value.trim().eq_ignore_ascii_case(v))
}

#[test]
fn a_switch_at_its_code_default_keeps_the_book() {
    let env = |pairs: &[(&str, &str)]| blob_env(pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))));
    for (k, v) in DEFAULT_ENV {
        assert!(env(&[(k, v)]).is_empty(), "{k}={v} is the default");
        assert!(!RETIRED_ENV.contains(k) && !RUNTIME_ONLY.contains(k), "{k} listed twice");
    }
    // Must fail: another value of one is still in the identity.
    assert_eq!(env(&[("LARP_DRAW_LEAN", "0")]).len(), 1);
}

#[test]
fn retired_environment_does_not_invalidate_the_book() {
    for name in RETIRED_ENV {
        assert!(!affects_blobs(OsStr::new(name)));
        assert!(affects_blobs(OsStr::new(&format!("{name}_NEW"))));
    }
}

/// Whether the variable `key` may change what a pipeline is described as.
pub(super) fn affects_blobs(key: &OsStr) -> bool {
    let key = key.to_string_lossy().to_ascii_uppercase();
    (key.starts_with("LARP_") || key.starts_with("VKD3D_"))
        && !RUNTIME_ONLY.contains(&key.as_str())
        && !RETIRED_ENV.contains(&key.as_str())
        && !PLACES.contains(&key.as_str())
        && !RUNTIME_ONLY_PREFIXES.iter().any(|prefix| key.starts_with(prefix))
}

/// Those of `vars` that [`affects_blobs`], sorted by name and value.
fn blob_env(vars: impl Iterator<Item = (OsString, OsString)>) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut env: Vec<_> = vars
        .filter(|(key, _)| {
            affects_blobs(key) && !TRANSLATION_SETTINGS_ENV.iter().any(|&name| key.eq_ignore_ascii_case(name))
        })
        // a translator switch at a value that leaves every program as unset is left out as
        // unset (`larp_shader::key_value`: LARP_MESH_REPACK's split forms, GPU-RECOMPILE-3 0b)
        .filter(|(key, value)| larp_shader::key_value(&key.to_string_lossy(), Some(value.clone())).is_some())
        .filter(|(key, value)| !at_code_default(key, value))
        .map(|(key, value)| (key.as_encoded_bytes().to_vec(), value.as_encoded_bytes().to_vec()))
        .collect();
    env.sort();
    env
}

/// The switch registry and its generated reference (`manifest/switches.tsv`).
#[cfg(test)]
mod registry;

#[cfg(test)]
mod tests {
    use super::*;

    fn parts() -> Parts {
        Parts {
            dir: b"C:/cache/pipelines/blobs-windows-v1-x".to_vec(),
            exe: [1; 32],
            translation: [2; 32],
            diagnostics: false,
            replacements: [3; 32],
            driver: Some(61664),
            blackwell: false,
            samplers: b"title places".to_vec(),
            modules: [b"d3d12.dll: C:/w/d3d12.dll".to_vec(), b"D3D12Core.dll: not loaded".to_vec()],
            env: vec![(b"LARP_X".to_vec(), b"1".to_vec())],
        }
    }

    #[test]
    fn resolved_translation_settings_are_not_hashed_again_as_raw_environment() {
        for name in TRANSLATION_SETTINGS_ENV {
            let lowercase = name.to_ascii_lowercase();
            for key in [*name, lowercase.as_str()] {
                assert!(
                    blob_env([(OsString::from(key), OsString::from("1"))].into_iter()).is_empty(),
                    "{key} must be represented by resolved translation settings or ignored at runtime"
                );
            }
        }
        assert_eq!(
            blob_env([(OsString::from("LARP_X"), OsString::from("1"))].into_iter()).len(),
            1
        );
    }

    #[test]
    fn a_host_float_mode_changes_the_translation_identity() {
        // `shader_cache::build` hashes the same bits; a warm entry made under
        // one mode must not be reused under another.
        assert_ne!(translation_settings_for(0), translation_settings_for(1));
        assert_ne!(translation_settings_for(1), translation_settings_for(0b111));
        assert_eq!(translation_settings_for(0b101), translation_settings_for(0b101));
    }

    /// LARP-CACHE-KEY-2: the code part follows the description code's digest and the
    /// translator's (must fail: one digit of either changed changes it), and not the
    /// executable: it is a constant of the build (`env!`), the same for two executables
    /// built from the same code.
    #[test]
    fn the_code_part_follows_the_code_not_the_executable() {
        let code = env!("LARP_DESCRIPTION_CODE");
        assert_eq!(code.len(), 64, "LARP_DESCRIPTION_CODE is a BLAKE3 in hex");
        let translator = larp_shader::translator_digest();
        let base = code_part(code, translator);
        assert_eq!(base, code_part(code, translator), "deterministic");
        let mut other = code.to_owned().into_bytes();
        other[0] = if other[0] == b'0' { b'1' } else { b'0' };
        assert_ne!(code_part(std::str::from_utf8(&other).unwrap(), translator), base, "a description code change kept the part");
        let mut t2 = *translator;
        t2[0] ^= 1;
        assert_ne!(code_part(code, &t2), base, "a translator change kept the part");
        let mut p = parts();
        p.exe = base;
        let mut q = parts();
        q.exe = code_part(code, &t2);
        assert_ne!(p.identity(), q.identity(), "the code part is not in the identity");
        println!("LARP-CACHE-KEY-2 description code (this build): {code}");
    }

    #[test]
    fn a_module_is_identified_by_its_bytes() {
        // A replaced module with the same size and time must change this.
        let dir = std::env::temp_dir().join(format!("larp-module-bytes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("module.dll");
        std::fs::write(&path, b"abcd").unwrap();
        let first = module_bytes(&path).unwrap();
        let before = std::fs::metadata(&path).unwrap();
        std::fs::write(&path, b"abce").unwrap();
        // The point of the test: the bytes change, the size and the time do
        // not, so the old path/size/mtime identity would not see it.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(before.modified().unwrap())
            .unwrap();
        let after = std::fs::metadata(&path).unwrap();
        assert_eq!(after.len(), before.len());
        assert_eq!(after.modified().unwrap(), before.modified().unwrap());
        let second = module_bytes(&path).unwrap();
        assert_ne!(first, second);
        std::fs::write(&path, b"abcd").unwrap();
        assert_eq!(first, module_bytes(&path).unwrap());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn every_part_changes_the_identity() {
        type Flip = fn(&mut Parts);
        let flips: [(&str, Flip); 15] = [
            ("dir", |p| p.dir.push(b'2')),
            ("exe", |p| p.exe[31] ^= 1),
            ("translation settings", |p| p.translation[0] ^= 1),
            ("diagnostics", |p| p.diagnostics = true),
            ("replacements", |p| p.replacements[5] ^= 1),
            ("driver version", |p| p.driver = Some(61665)),
            ("driver unknown", |p| p.driver = None),
            ("blackwell", |p| p.blackwell = true),
            // The static samplers' places: part of the list, or no order kept.
            ("samplers in part", |p| p.samplers.extend(25u32.to_le_bytes())),
            ("samplers unordered", |p| p.samplers = b"unordered".to_vec()),
            ("d3d12", |p| p.modules[0].push(b'!')),
            ("d3d12core", |p| p.modules[1] = b"D3D12Core.dll: C:/w/D3D12Core.dll".to_vec()),
            ("env value", |p| p.env[0].1 = b"2".to_vec()),
            ("env added", |p| p.env.push((b"VKD3D_CONFIG".to_vec(), b"fault".to_vec()))),
            // Length prefixes: moving a byte between parts is a change.
            ("env split", |p| p.env[0] = (b"LARP_X1".to_vec(), Vec::new())),
        ];
        let base = parts().identity();
        assert_eq!(base, parts().identity(), "deterministic");
        let mut seen = std::collections::HashSet::from([base]);
        for (name, flip) in flips {
            let mut p = parts();
            flip(&mut p);
            assert!(seen.insert(p.identity()), "{name} did not change the identity");
        }
    }

    #[test]
    fn the_environment_leaves_out_runtime_knobs() {
        let vars = [
            "LARP_PRELOAD", "LARP_PRELOAD_FLUSH_S", "LARP_KEEP_GRAPHICS_PIPELINES", "LARP_KEEP_DRAWN_PIPELINES",
            "LARP_KEEP_WORLD_LOAD", "LARP_QUAD_PREWARM", "LARP_QUAD_VARIANT_WAIT", "LARP_VARIANT_NO_WAIT", "LARP_PIPELINE_BLOBS_MEMORY_MB",
            "LARP_PIPELINE_WAIT_MS", "LARP_PIPELINE_HOLD_PRIORITY", "LARP_WORKER_STACK_MB", "LARP_LOG",
            "LARP_LOG_FILE", "LARP_CARD_TIMES", "LARP_WARM_MANIFEST", "LARP_DSP_REVERB", "larp_log", "PATH", "LARPX",
            "LARP_SHADER_REPLACE", "LARP_SHADER_SAVE", "VKD3D_CONFIG", "LARP_PRELOADX", "Larp_Pipeline_Blobs", "LARP_D3D12_BACKGROUND",
            "LARP_INDIRECT_SPLIT", "LARP_KEPT_MIPS_MB", "LARP_PSO_IDENTITY", "LARP_RR_JITTER_PHASES", "LARP_CACHE_RECORDS",
        ];
        let env = blob_env(vars.iter().rev().map(|k| (OsString::from(k), OsString::from("v"))));
        let names: Vec<&[u8]> = env.iter().map(|(k, _)| k.as_slice()).collect();
        assert_eq!(names, [&b"LARP_PRELOADX"[..], b"LARP_SHADER_REPLACE", b"Larp_Pipeline_Blobs", b"VKD3D_CONFIG"]);
    }

    #[test]
    fn changing_runtime_knobs_reuses_the_warm_manifest() {
        let base = parts();
        let bytes = encode(&base.identity(), vec![(name(1), name(2))]);
        for (key, value) in [
            ("LARP_DIAG_CHECKS", "1"),
            ("LARP_TRACY_FINE", "1"),
            ("LARP_TRACY_WAIT", "10"),
            ("LARP_DSP_REVERB", "0"),
            ("LARP_KEPT_MIPS_MB", "512"),
            ("LARP_KEPT_MIPS_MB", "0"),
            ("LARP_ALIAS_SHARE_NEED", "1"),
            ("LARP_STREAM_PRESSURE", "1"),
            ("LARP_RECORD_SET_GUARD", "1"),
            ("LARP_PAGER_BACKOFF", "1"),
            ("LARP_REFUSAL_PARK", "1"),
            ("LARP_DESCRIPTOR_STRIPES", "0"),
            ("LARP_DESCRIPTOR_STRIPES", "1"),
            ("LARP_COPY_MEMO", "0"),
            ("LARP_COPY_MEMO", "1"),
            ("LARP_OPT_SKIP_UNTOUCHED_LISTS", "0"),
            ("LARP_OPT_SKIP_UNTOUCHED_LISTS", "1"),
        ] {
            let mut recording = base.clone();
            recording.env.extend(blob_env([(OsString::from(key), OsString::from(value))].into_iter()));
            let entries = decode(&bytes, &recording.identity())
                .unwrap_or_else(|| panic!("{key} invalidated the manifest"));
            assert_eq!(entries.get(&name(1)), Some(&name(2)));
        }
    }

    /// The launchers' input mapping and button prompts (and the mouse and
    /// driving knobs they also set) are read only by `larp_hle`'s input
    /// module and the host's window, so switching launcher - keyboard/mouse
    /// to a pad, keys to xbox prompts - keeps the warm manifest, where it
    /// used to throw it away and describe every drawn pipeline again.
    #[test]
    fn input_mapping_and_prompts_keep_the_warm_manifest() {
        let base = parts();
        let bytes = encode(&base.identity(), vec![(name(1), name(2))]);
        for (key, value) in [
            ("LARP_CONTROLS", "mnk"),
            ("LARP_CONTROLS", "pad"),
            ("LARP_PROMPTS", "keys"),
            ("LARP_PROMPTS", "xbox"),
            ("LARP_PROMPTS", "playstation"),
            ("LARP_MOUSE_CAMERA", "direct"),
            ("LARP_KEYBOARD_DRIVING", "1"),
            ("LARP_VEHICLE_AUTO_CENTER", "0"),
            ("LARP_ALIAS_SHARE", "0"),
            ("LARP_ALIAS_SHARE", "1"),
        ] {
            let mut recording = base.clone();
            recording.env.extend(blob_env([(OsString::from(key), OsString::from(value))].into_iter()));
            let entries = decode(&bytes, &recording.identity())
                .unwrap_or_else(|| panic!("{key}={value} invalidated the manifest"));
            assert_eq!(entries.get(&name(1)), Some(&name(2)));
        }
        // A description input still changes the identity.
        let mut changed = base.clone();
        changed.env.extend(blob_env(
            [("LARP_SHADER_REPLACE", "1")].into_iter().map(|(k, v)| (OsString::from(k), OsString::from(v))),
        ));
        assert!(decode(&bytes, &changed.identity()).is_none());
    }

    /// The settings menu's start options (the values `larp run` sets from
    /// the menu's file) change only the overlay, the presenter's window and
    /// input, so changing one in the menu keeps the warm manifest at the
    /// next start. A description input still changes the identity.
    #[test]
    fn settings_menu_start_options_keep_the_warm_manifest() {
        let base = parts();
        let bytes = encode(&base.identity(), vec![(name(1), name(2))]);
        for (key, value) in [
            ("LARP_PERF_OVERLAY", "mini"),
            ("LARP_PERF_OVERLAY", "medium"),
            ("LARP_PANEL_SCALE", "150"),
            ("LARP_PANEL_CORNER", "bottom-right"),
            ("LARP_PANEL_OPACITY", "0"),
            ("LARP_PANEL_COLOR", "navy"),
            ("LARP_PANEL_SMALL_DETAIL", "0"),
            ("LARP_NO_ADVISOR", "1"),
            ("LARP_STRETCH", "1"),
            ("LARP_DISPLAY_MODE", "borderless"),
            ("LARP_DS_TRIGGERS", "0"),
            ("LARP_DS_TRIGGER_STRENGTH", "weak"),
            ("LARP_DS_LIGHTBAR", "red"),
            ("LARP_DS_HAPTICS", "0"),
            ("LARP_HAPTICS_GAIN_DB", "10"),
        ] {
            let mut recording = base.clone();
            recording.env.extend(blob_env([(OsString::from(key), OsString::from(value))].into_iter()));
            assert_eq!(recording.identity(), base.identity(), "{key}={value} changed the identity");
            let entries = decode(&bytes, &recording.identity())
                .unwrap_or_else(|| panic!("{key}={value} invalidated the manifest"));
            assert_eq!(entries.get(&name(1)), Some(&name(2)));
        }
        let mut changed = base.clone();
        changed.env.extend(blob_env(
            [("LARP_SHADER_REPLACE", "1")].into_iter().map(|(k, v)| (OsString::from(k), OsString::from(v))),
        ));
        assert!(decode(&bytes, &changed.identity()).is_none());
    }

    /// The stall, stack-dump and watchdog switches only change what a run
    /// reports or whether the title's watchdog may end it, so turning one on
    /// for a diagnostic run keeps the normal run's manifest, and the other
    /// way round. A description input still changes the identity.
    #[test]
    fn diagnostic_switches_keep_the_warm_manifest() {
        let with = |extra: Option<(&str, &str)>| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra);
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let base = with(None);
        for (key, value) in [
            ("LARP_STALL_S", "20"),
            ("LARP_STALL_S", "0"),
            ("LARP_STACKS", "10,60"),
            ("LARP_STACKS_AT_KILL", "1"),
            ("LARP_SUBMIT_INDEX_QPC", "1"),
            ("LARP_EMPTY_FLIGHT_SKIP", "alt"),
            ("LARP_TEX_DRAIN_TRACE", "1"),
            ("LARP_TITLE_WATCHDOG", "0"),
            ("LARP_RAM", "trim"),
            ("LARP_RAM_KEEP_CAP", "8000"),
            ("LARP_RAM_KEEP_CAP_QUAD", "1"),
            ("LARP_RAM_TRIM_ALSO", "nvgpucomp64.dll"),
        ] {
            assert_eq!(with(Some((key, value))), base, "{key}={value} changed the identity");
        }
        assert_ne!(with(Some(("LARP_RESOLUTION", "3840x2160"))), base);
    }

    /// Upstream larp 22e84b858: the kept-mips ceiling is texture memory only, so changing it keeps
    /// the warm manifest (it threw it away, and every pipeline was described and translated
    /// again). Must fail: a description input beside it still changes the identity.
    #[test]
    fn the_kept_mips_ceiling_keeps_the_warm_manifest() {
        let with = |extra: Option<(&str, &str)>| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra);
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let base = with(None);
        for value in ["0", "256", "1024"] {
            assert_eq!(with(Some(("LARP_KEPT_MIPS_MB", value))), base, "LARP_KEPT_MIPS_MB={value} changed the identity");
        }
        assert_ne!(with(Some(("LARP_KEPT_MIPS", "256"))), base, "a name it does not list must stay in");
    }

    /// `LARP_PSO_IDENTITY` and `LARP_VARIANT_NO_WAIT` change no translation (neither is a switch
    /// the translator or its cache key reads) and keep the warm manifest. Must fail: a
    /// translator switch beside them changes the identity.
    #[test]
    fn the_identity_and_no_wait_switches_change_no_pipeline() {
        for name in ["LARP_PSO_IDENTITY", "LARP_VARIANT_NO_WAIT"] {
            assert!(!larp_shader::SWITCHES.contains(&name), "{name} is read by the translator");
        }
        let with = |extra: Option<(&str, &str)>| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra);
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let base = with(None);
        for (key, value) in [("LARP_PSO_IDENTITY", "1"), ("LARP_PSO_IDENTITY", "best"), ("LARP_VARIANT_NO_WAIT", "1")] {
            assert_eq!(with(Some((key, value))), base, "{key}={value} changed the identity");
        }
        let switch = larp_shader::SWITCHES.first().copied().expect("a translator switch");
        assert_ne!(with(Some((switch, "1"))), base, "{switch} must stay in");
    }

    /// RT-WAVE: counting values that are no number, and keeping them out of Ray Reconstruction's
    /// colour, are passes of the layer's own: the manifest stays. Must fail: a name beside them that
    /// is not on the list changes it.
    #[test]
    fn the_finite_switches_keep_the_warm_manifest() {
        let with = |more: Option<&str>| {
            let mut p = parts();
            let vars = [Some("LARP_SHADER_REPLACE"), more];
            p.env = blob_env(vars.into_iter().flatten().map(|k| (OsString::from(k), OsString::from("1"))));
            p.identity()
        };
        let unset = with(None);
        for name in ["LARP_FINITE_COUNT", "LARP_RR_FINITE"] {
            assert!(!larp_shader::SWITCHES.contains(&name), "{name} is read by the translator");
            assert_eq!(with(Some(name)), unset, "{name}");
        }
        assert_ne!(with(Some("LARP_RR_FINITE_OTHER")), unset);
    }

    /// `LARP_PICK_SEEN` and its list change the listed programs: they are in the identity when
    /// set. How often and where the map is written are not; unset, the identity is as it was.
    #[test]
    fn pick_seen_is_in_the_warm_manifest_only_when_set() {
        let with = |extra: &[(&str, &str)]| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra.iter().copied());
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let unset = with(&[]);
        assert_eq!(with(&[("LARP_PICK_SEEN_EVERY", "30"), ("LARP_PICK_SEEN_DIR", "C:/rows")]), unset);
        for name in ["LARP_PICK_SEEN", "LARP_PICK_SEEN_LIST"] {
            assert!(!larp_shader::SWITCHES.contains(&name), "{name} must not enter every program's key");
            assert_ne!(with(&[(name, "head")]), unset, "must fail: {name} set names other pipelines by the old ones' identity");
        }
    }

    /// The six switches whose default became on on 2026-12-13 (user decision) change no
    /// translation and no description: none is a translator switch, all are runtime-only, so the
    /// warm manifest's identity is the same unset, at `0` and at `1` (or `all`): a launcher that
    /// sets them to 1 (the user's) keys as before, and so does one that sets them to 0 or leaves
    /// them unset. Must fail: a description input beside them still changes the identity.
    #[test]
    fn the_six_new_defaults_keep_the_warm_manifest() {
        let six = [
            "LARP_NARROW_BARRIERS",
            "LARP_COMPUTE_CHAIN",
            "LARP_COMPUTE_CHAIN_TEX",
            "LARP_SYNC_AFTER_COMPUTE",
            "LARP_VARIANT_NO_WAIT",
            "LARP_NATIVE_AHEAD",
        ];
        let with = |extra: &[(&str, &str)]| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra.iter().copied());
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let unset = with(&[]);
        for name in six {
            assert!(RUNTIME_ONLY.contains(&name), "{name} is not runtime-only");
            assert!(!larp_shader::SWITCHES.contains(&name), "{name} is read by the translator");
            for value in ["1", "0", "all", "on", ""] {
                assert_eq!(with(&[(name, value)]), unset, "{name}={value} changed the identity");
            }
        }
        let ones: Vec<(&str, &str)> = six.iter().map(|n| (*n, "1")).collect();
        let zeros: Vec<(&str, &str)> = six.iter().map(|n| (*n, "0")).collect();
        assert_eq!(with(&ones), unset, "all six at 1 (the user's launcher)");
        assert_eq!(with(&zeros), unset, "all six at 0");
        assert_ne!(with(&[("LARP_RESOLUTION", "3840x2160")]), unset, "a description input must stay in");
    }

    /// The switches ported from vfrcp's fork (PERF-DONORS-1, FORK-PORTS-2) change no
    /// translation and no description: each is runtime-only and none is read by the
    /// translator, so the warm manifest's identity is the same unset and at any value.
    /// Must fail: a description input beside them still changes the identity.
    const FORK_PORT_SWITCHES: [&str; 18] = [
        // CARD-GAPS, ours: the same must hold.
        "LARP_SEND_EARLY",
        "LARP_CARD_CLOCK",
        "LARP_PRESENT_QUEUE",
        "LARP_FG_COMPUTE",
        "LARP_COPY_DRAIN_EARLY",
        "LARP_TWIN_COPY_SKIP",
        "LARP_HEAP_MERGE",
        "LARP_LIST_LEAN",
        "LARP_LIST_FIRST",
        "LARP_SUBMIT_AHEAD",
        "LARP_PREP_TIMES",
        "LARP_COPY_ON_GRAPHICS",
        "LARP_TEX_BLOCK_MB",
        "LARP_TEX_COMPACT",
        "LARP_CHUNK_COMPACT",
        "LARP_ELASTIC_BUDGET",
        "LARP_STREAM_PRESSURE",
        "LARP_CARD_HEAP_MB",
    ];

    /// Upstream #551: which queue the title's compute lists run on is no part of a pipeline, so the
    /// warm manifest is kept across the switch.
    #[test]
    fn the_native_compute_queue_keeps_the_manifest() {
        let with = |extra: Option<(&str, &str)>| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra);
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let base = with(None);
        for value in ["0", "1"] {
            assert_eq!(with(Some(("LARP_NATIVE_COMPUTE_QUEUE", value))), base, "{value}");
        }
        // Must fail: a name beside it.
        assert_ne!(with(Some(("LARP_NATIVE_COMPUTE_QUEUE_2", "1"))), base);
    }

    #[test]
    fn fork_port_switches_are_runtime_only() {
        let with = |extra: &[(&str, &str)]| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra.iter().copied());
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let unset = with(&[]);
        for name in FORK_PORT_SWITCHES {
            assert!(RUNTIME_ONLY.contains(&name), "{name} is not runtime-only");
            assert!(!affects_blobs(OsStr::new(name)), "{name} is in the identity");
            assert!(!larp_shader::SWITCHES.contains(&name), "{name} is read by the translator");
            for value in ["1", "0", "32", "64", "on", "x", ""] {
                assert_eq!(with(&[(name, value)]), unset, "{name}={value} changed the identity");
            }
        }
        // Must fail: a name not on the list, and a description input, stay in.
        assert!(affects_blobs(OsStr::new("LARP_FORK_PORT_NOT_LISTED")));
        assert_ne!(with(&[("LARP_RESOLUTION", "3840x2160")]), unset, "a description input must stay in");
    }

    /// PERF/LOWS-1's hitch switches change no translation and no description: thread
    /// priorities, how many pipelines are kept or bound ahead, how many workers build at once.
    /// Each is runtime-only and none is read by the translator, so the warm manifest's identity
    /// is the same unset and at any value. Must fail: a near name and a description input stay in.
    const LOWS_SWITCHES: [&str; 6] = [
        "LARP_DSTORAGE_PRIORITY",
        "LARP_DSTORAGE_TLS_TRIM",
        "LARP_OPT_RECORD_PRIORITY",
        "LARP_PREWARM_EFFECT_QUADS",
        "LARP_PIPELINE_PREBIND",
        "LARP_PSO_MEMORY_LIMIT",
    ];

    #[test]
    fn unfocused_highqos_does_not_change_pipeline_identity() {
        let flags = [
            (OsString::from("LARP_UNFOCUSED_HIGHQOS"), OsString::from("1")),
            (OsString::from("LARP_UNFOCUSED_HIGHQOS"), OsString::from("0")),
        ];
        for flag in flags {
            let mut arm = parts();
            arm.env.extend(blob_env([flag].into_iter()));
            assert_eq!(arm.identity(), parts().identity());
        }
        assert!(!larp_shader::SWITCHES.contains(&"LARP_UNFOCUSED_HIGHQOS"));
        assert!(affects_blobs(OsStr::new("LARP_UNFOCUSED_HIGHQOS_2")));
    }

    #[test]
    fn unfocused_wddm_experiment_is_runtime_only() {
        let named = OsStr::new("LARP_UNFOCUSED_WDDM_HIGH");
        assert!(!affects_blobs(named));
        assert!(affects_blobs(OsStr::new("LARP_UNFOCUSED_WDDM_HIGH_EXTRA")));
        assert!(!larp_shader::SWITCHES.contains(&"LARP_UNFOCUSED_WDDM_HIGH"));
    }

    #[test]
    fn lows_switches_are_runtime_only() {
        let with = |extra: &[(&str, &str)]| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra.iter().copied());
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let unset = with(&[]);
        for name in LOWS_SWITCHES {
            assert!(RUNTIME_ONLY.contains(&name), "{name} is not runtime-only");
            assert!(!affects_blobs(OsStr::new(name)), "{name} is in the identity");
            assert!(!larp_shader::SWITCHES.contains(&name), "{name} is read by the translator");
            for value in ["1", "0", "ab", "below", "highest", "x", ""] {
                assert_eq!(with(&[(name, value)]), unset, "{name}={value} changed the identity");
            }
        }
        assert!(affects_blobs(OsStr::new("LARP_DSTORAGE_PRIORITY_2")), "whole names only");
        assert_ne!(with(&[("LARP_RESOLUTION", "3840x2160")]), unset, "a description input must stay in");
    }

    /// MEM-PRO2: the host-memory switches leave the warm manifest's identity
    /// alone at any value. Must fail: a description input stays in.
    #[test]
    fn mem_pro2_switches_are_runtime_only() {
        let with = |extra: &[(&str, &str)]| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra.iter().copied());
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let unset = with(&[]);
        for name in [
            "LARP_PC_HEAP_KEEP",
            "LARP_SCRATCH_KEEP_MB",
            "LARP_RAM_TRIM_HOLDERS",
            "LARP_HOSTMEM_INFO",
            "LARP_COPY_LEN_HIST",
            "LARP_COPY_SLAB",
            "LARP_RT_ACCOUNT",
            "LARP_TEX_CENSUS",
            "LARP_VRAM_OVER",
            "LARP_STREAM_FIT",
            "LARP_ALIAS_POOL_AHEAD",
            "LARP_POOL_EVICT",
            "LARP_RAM_VRAM_CONSTANTS_KB",
            "LARP_CARD_CONSTANTS_GROW",
            "LARP_RAM_VRAM_CONSTANTS_SHELF",
            "LARP_RAM_TEX_HEAP_IDLE",
            "LARP_RAM_TEX_HEAP_PACK",
            "LARP_RAM_TEX_HEAP_COMPACT",
            "LARP_VRAM_GOV",
            // MEM-PRO3
            "LARP_RAM_PIPELINE_IDLE",
            "LARP_RAM_PIPELINE_IDLE_COMPUTE",
            "LARP_RAM_PIPELINE_IDLE_LOW_MB",
            "LARP_RAM_INFLATE_POOL_MB",
            "LARP_RAM_SHADER_CONTAINERS",
            "LARP_RAM_DXIL_EVICT_ROUNDED",
            "LARP_RAM_DXIL_COLD_S",
            "LARP_RAM_TWIN_LAZY",
            // RAMHOLD
            "LARP_RAM_STAGING_SHARE_MB",
            "LARP_RAM_PIECES_LET_GO",
            // MEM-PRO2 round 4
            "LARP_RAM_UPLOAD_CARD_KEEP_MB",
            "LARP_RAM_STREAM_IN_PLAY",
            // MEM-PRO2 round 6
            "LARP_RAM_STREAM_FREE_MB",
            "LARP_RAM_STREAM_CLEAR_MB",
            "LARP_RAM_STREAM_PER_S",
            "LARP_RAM_STREAM_AHEAD",
            "LARP_RAM_STREAM_BEHIND",
            "LARP_RAM_STREAM_ROUTE_S",
            "LARP_RAM_STREAM_CORE",
            "LARP_RAM_STREAM_LEAD_S",
            "LARP_RAM_STREAM_PREFETCH_S",
            "LARP_RAM_STREAM_TIMES",
            // MEM-PRO2 round 7
            "LARP_RAM_STREAM_GRACE_S",
            "LARP_RAM_PLAY_UPLOAD_BOUND_MB",
            "LARP_RAM_PLAY_HEAP_KEEP",
            // MEM-PRO2 round 8
            "LARP_RAM_VRAM_HOLDERS",
            "LARP_RAM_VRAM_KEPT_AGE_S",
            "LARP_RAM_VRAM_THROUGH_IDLE_S",
            "LARP_RAM_TILES_ON_COPY",
            // RAM-TWIN-1
            "LARP_RAM_CARD_ONLY",
            "LARP_RAM_CARD_ONLY_AGE_S",
            "LARP_RAM_CARD_ONLY_MB",
            "LARP_RAM_CARD_ONLY_SLICE_KB",
            "LARP_RAM_CARD_ONLY_FUSE_MB",
            "LARP_RAM_GIVE_SPREAD",
            // RAM-60
            "LARP_RAM_COLD",
            "LARP_RAM_COLD_AGE_S",
            "LARP_RAM_COLD_MB",
            "LARP_RAM_COLD_SLICE_KB",
            "LARP_RAM_COLD_FUSE_MB",
            "LARP_RAM_COLD_BLOCK_KB",
            "LARP_RAM_COLD_LOW_MB",
        ] {
            assert!(RUNTIME_ONLY.contains(&name), "{name} is not runtime-only");
            assert!(!larp_shader::SWITCHES.contains(&name), "{name} is read by the translator");
            assert!(!affects_blobs(OsStr::new(name)), "{name} is in the identity");
            for value in ["0", "4", "256"] {
                assert_eq!(with(&[(name, value)]), unset, "{name}={value} changed the identity");
            }
        }
        assert!(affects_blobs(OsStr::new("LARP_SHADER_REPLACE")));
    }

    /// PIPELINE-SPEED-1's switches change no translation and no description: log lines of
    /// stage times, which guessed quad mask variants are made ahead, and whether Windows'
    /// and the driver's own caches are used beside our blobs. Each is runtime-only (the
    /// last by its prefix) and none is read by the translator, so the warm manifest's
    /// identity is the same unset and at any value, the new ones included. Must fail: a
    /// near name and a description input stay in.
    #[test]
    fn pipeline_speed_switches_are_runtime_only() {
        let with = |extra: &[(&str, &str)]| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra.iter().copied());
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let unset = with(&[]);
        for name in ["LARP_PIPELINE_STAGE_TIMES", "LARP_QUAD_PREWARM", "LARP_REKEEP_DRAWN", "LARP_KEEP_SLOW", "LARP_PIPELINE_STREAM", "LARP_PIPELINE_STREAM_LOW_MB", "LARP_PIPELINE_STREAM_CLEAR_MB"] {
            assert!(RUNTIME_ONLY.contains(&name), "{name} is not runtime-only");
        }
        assert!(RUNTIME_ONLY_PREFIXES.iter().any(|prefix| "LARP_PRELOAD_D3D_CACHE_OFF".starts_with(prefix)));
        for name in ["LARP_PIPELINE_STAGE_TIMES", "LARP_QUAD_PREWARM", "LARP_REKEEP_DRAWN", "LARP_KEEP_SLOW", "LARP_PRELOAD_D3D_CACHE_OFF", "LARP_LOAD_AHEAD", "LARP_DRAWN_SHIPPED", "LARP_CREATE_AHEAD", "LARP_CREATE_HOLD_MS", "LARP_SHADER_CODE_DIRECT"] {
            assert!(!affects_blobs(OsStr::new(name)), "{name} is in the identity");
            assert!(!larp_shader::SWITCHES.contains(&name), "{name} is read by the translator");
            for value in ["1", "0", "on", "drawn", "run", "driver", "all", "x", ""] {
                assert_eq!(with(&[(name, value)]), unset, "{name}={value} changed the identity");
            }
        }
        assert!(affects_blobs(OsStr::new("LARP_PIPELINE_STAGE_TIMES_2")), "whole names only");
        assert_ne!(with(&[("LARP_RESOLUTION", "3840x2160")]), unset, "a description input must stay in");
    }

    /// Changing the Ray Reconstruction queue leaves compiled blobs usable.
    #[test]
    fn rr_queue_is_runtime_only() {
        let with = |extra: &[(&str, &str)]| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra.iter().copied());
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let unset = with(&[]);
        for name in [
            "LARP_RR_QUEUE",
        ] {
            assert!(RUNTIME_ONLY.contains(&name), "{name} is not runtime-only");
            assert!(!affects_blobs(OsStr::new(name)), "{name} is in the identity");
            assert!(!larp_shader::SWITCHES.contains(&name), "{name} is read by the translator");
            for value in ["1", "2", "0", "64", "2dc364df+34fb51b8", ""] {
                assert_eq!(with(&[(name, value)]), unset, "{name}={value} changed the identity");
            }
        }
        assert!(affects_blobs(OsStr::new("LARP_RR_QUEUE_2")), "whole names only");
    }

    /// VODKA-080: the v0.8.0 ports change no blob, so none of their switches rekeys the cache.
    /// The worker counts a warm start reads must not either. Must fail: a near name stays in.
    #[test]
    fn vodka_080_switches_are_runtime_only() {
        let with = |extra: &[(&str, &str)]| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra.iter().copied());
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let unset = with(&[]);
        for name in ["LARP_TEX_FORGET_FILTER", "LARP_SCRATCH_TAKE"] {
            assert!(RUNTIME_ONLY.contains(&name), "{name} is not runtime-only");
            assert!(!affects_blobs(OsStr::new(name)), "{name} is in the identity");
            assert!(!larp_shader::SWITCHES.contains(&name), "{name} is read by the translator");
            for value in ["1", "0", "on", ""] {
                assert_eq!(with(&[(name, value)]), unset, "{name}={value} changed the identity");
            }
        }
        for name in ["LARP_PRELOAD_THREADS", "LARP_PRELOAD_CPU"] {
            assert!(!affects_blobs(OsStr::new(name)), "{name} is in the identity");
        }
        assert!(affects_blobs(OsStr::new("LARP_SCRATCH_TAKE_2")), "whole names only");
    }

    /// #6733 (a): the host-runtime, telemetry, residency-priority, memory-accounting and
    /// movie-skip switches change no translation and no description, so a manifest written
    /// without one is read with it. Every switch that fails is named, not only the first.
    /// Must fail: near names and a description input stay in.
    #[test]
    fn runtime_and_telemetry_switches_keep_the_warm_manifest() {
        let base = parts();
        let bytes = encode(&base.identity(), vec![(name(1), name(2))]);
        let with = |key: &str, value: &str| {
            let mut p = base.clone();
            p.env.extend(blob_env([(OsString::from(key), OsString::from(value))].into_iter()));
            decode(&bytes, &p.identity())
        };
        let mut lost = Vec::new();
        for (key, values) in [
            ("LARP_OPT_COPY_BATCH", ["0", "1"]),
            ("Larp_Opt_Copy_Batch", ["0", "1"]),
            ("LARP_OPT_VIEW_MIRROR", ["0", "1"]),
            ("LARP_OPT_LIST_REUSE", ["0", "1"]),
            ("LARP_OPT_RELEASE_HELD", ["0", "1"]),
            ("LARP_OPT_FENCE_WAIT", ["0", "1"]),
            ("LARP_FAST_HEAP_TABLES", ["0", "1"]),
            ("LARP_SESSION_WATCH", ["0", "1"]),
            ("LARP_RESIDENCY_PRIORITY", ["0", "1"]),
            ("LARP_RESIDENCY_ALIAS_POOL", ["0", "1"]),
            ("LARP_TITLE_MEMORY", ["process", "title"]),
            ("LARP_SKIP_INTRO", ["0", "1"]),
            ("LARP_SKIP_BINK", ["0", "all"]),
            ("LARP_LANE_BALLAST", ["live", "t:4@first"]),
            ("LARP_LANE_BALLAST_ALT", ["0", "1"]),
            ("LARP_OVERLAP_PICKS", ["0", "picks.txt"]),
            ("LARP_PACE_COUNT", ["0", "1"]),
            ("LARP_CARD_TIMES_GAP_FRAMES", ["0", "1"]),
            ("LARP_SEAM_SEAL", ["0", "1"]),
            ("LARP_SENDS_SIGNAL_FOLD", ["0", "1"]),
            ("LARP_QUEUE_TRIP_FOLD", ["0", "1"]),
            ("LARP_NATIVE_COMPUTE_RT", ["0", "1"]),
            ("LARP_COMPUTE_ON_GRAPHICS", ["1", "a1f6cdf8874960a9"]),
            ("LARP_LAYER_WAIT_EXACT", ["0", "1"]),
            ("LARP_LAYER_WAIT_FRESH", ["0", "live"]),
        ] {
            assert!(!larp_shader::SWITCHES.contains(&key), "{key} is read by the translator");
            for value in values {
                match with(key, value) {
                    Some(entries) => assert_eq!(entries.get(&name(1)), Some(&name(2))),
                    None => lost.push(format!("{key}={value}")),
                }
            }
        }
        assert!(lost.is_empty(), "{} settings threw the manifest away: {}", lost.len(), lost.join(" "));
        for longer in ["LARP_OPT_COPY_BATCH_2", "LARP_SESSION_WATCH_2", "LARP_SKIP_INTRO_2", "LARP_SEAM_SEAL_2", "LARP_LAYER_WAIT_EXACT_2", "LARP_RESOLUTION"] {
            assert!(with(longer, "1").is_none(), "{longer} should change the identity");
        }
    }

    #[test]
    fn list_worker_affinity_and_run_caption_keep_the_warm_manifest() {
        let with = |extra: &[(&str, &str)]| {
            let mut p = parts();
            let vars = [("LARP_FP16_FULL", "1")].into_iter().chain(extra.iter().copied());
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let base = with(&[]);
        assert_eq!(with(&[("LARP_LIST_WORKER_SMALL_CCD", "0"), ("LARP_RUN_NAME", "before")]), base);
        assert_eq!(with(&[("LARP_LIST_WORKER_SMALL_CCD", "1"), ("LARP_RUN_NAME", "after")]), base);
        assert!(!larp_shader::SWITCHES.contains(&"LARP_LIST_WORKER_SMALL_CCD"));
        assert!(!larp_shader::SWITCHES.contains(&"LARP_RUN_NAME"));
        let mut p = parts();
        p.env = blob_env([(OsString::from("LARP_FP16_FULL"), OsString::from("0"))].into_iter());
        assert_ne!(p.identity(), base);
    }

    #[test]
    fn frame_ccd_plans_keep_title_manifest_identity() {
        let with = |worker: &str, roles: &str| {
            let mut p = parts();
            p.env = blob_env([
                ("LARP_LIST_WORKER_SMALL_CCD", worker),
                ("LARP_FRAME_CCD_SPLIT", roles),
            ].into_iter().map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let off = with("0", "0");
        assert_eq!(with("1", "0"), off);
        assert_eq!(with("0", "relay+lander+shadow+pacer"), off);
        assert!(affects_blobs(OsStr::new("LARP_FRAME_CCD_SPLIT_EXTRA")));
    }

    /// The panel's and the card's display variables (the menu's file sets them at each start)
    /// keep the warm manifest: choosing the classic panel or turning the card off must not
    /// make the next start's pipelines cold.
    #[test]
    fn the_panels_display_variables_keep_the_warm_manifest() {
        let with = |extra: &[(&str, &str)]| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra.iter().copied());
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let unset = with(&[]);
        for (name, value) in [
            ("LARP_PERF_OVERLAY", "1"),
            ("LARP_PERF_OVERLAY", "full"),
            ("LARP_PANEL_STYLE", "classic"),
            ("LARP_PANEL_CARD", "0"),
            ("LARP_PANEL_SCALE", "120"),
            ("LARP_PANEL_CORNER", "top-right"),
        ] {
            assert!(!larp_shader::SWITCHES.contains(&name), "{name} is read by the translator");
            assert_eq!(with(&[(name, value)]), unset, "{name}={value} changed the identity");
        }
        // Negative control: a description input still changes it.
        assert_ne!(with(&[("LARP_RESOLUTION", "3840x2160")]), unset, "a description input must stay in");
    }

    /// GPU-RECOMPILE-3 priority 0b (12-11 21:2x, MEASURED: the off launch after a split-loop
    /// launch of the same exe queued 52,019 pipelines): `LARP_MESH_REPACK` at a form that
    /// changes no program's own translation leaves the manifest's environment and settings as
    /// unset; `on` stays in (must fail).
    #[test]
    fn repack_split_forms_keep_the_manifest() {
        let env = |v: Option<&str>| {
            blob_env(
                v.map(|v| (OsString::from("LARP_MESH_REPACK"), OsString::from(v)))
                    .into_iter()
                    .chain([(OsString::from("LARP_RESOLUTION"), OsString::from("1920x1080"))]),
            )
        };
        let off = env(None);
        for v in ["split", "split-loop", "census", "variant", "4", "5"] {
            assert_eq!(env(Some(v)), off, "LARP_MESH_REPACK={v} changed the manifest");
        }
        assert_ne!(env(Some("on")), off, "must fail: `on` changes mesh programs");
        assert_ne!(env(Some("1")), off, "must fail: `1` is `on`");
    }

    /// The per-run choices of GPU-RECOMPILE-3 (which programs the split acts
    /// on, the card-time rows and their names) keep the manifest; must fail:
    /// a translator switch next to them (`LARP_MESH_DECL_BOUNDS`) still
    /// changes it, and so does `LARP_MESH_REPACK=on`.
    #[test]
    fn split_choice_and_card_time_rows_keep_the_manifest() {
        let env = |extra: &[(&str, &str)]| {
            blob_env(
                extra
                    .iter()
                    .map(|(k, v)| (OsString::from(k), OsString::from(v)))
                    .chain([(OsString::from("LARP_MESH_REPACK"), OsString::from("split-loop"))]),
            )
        };
        let base = env(&[]);
        for (k, v) in [
            ("LARP_MESH_REPACK_ONLY", "all"),
            ("LARP_MESH_REPACK_ONLY", "fe660f2d,89a62261"),
            ("LARP_CARD_TIMES_ALL", "1"),
            ("LARP_CARD_TIMES_TOP", "80"),
            ("LARP_SHADER_NAMES", "1"),
            ("LARP_CARD_TIMES", "1"),
        ] {
            assert_eq!(env(&[(k, v)]), base, "{k}={v} changed the manifest");
        }
        assert_ne!(env(&[("LARP_MESH_DECL_BOUNDS", "1")]), base, "must fail: a translator switch");
        assert_ne!(env(&[("LARP_MESH_REPACK_ONLYX", "1")]), base, "must fail: whole names only");
    }

    /// RECOMPILE-REVIEW-1: `LARP_MESH_REPACK_K1` (which draws run the 64/64 variant, a pipeline
    /// keyed by its own form) keeps the manifest under split and off; must fail: a longer name
    /// and a translator switch still change it.
    #[test]
    fn k1_choice_keeps_the_manifest() {
        let env = |extra: &[(&str, &str)], repack: Option<&str>| {
            blob_env(
                extra
                    .iter()
                    .map(|(k, v)| (OsString::from(k), OsString::from(v)))
                    .chain(repack.map(|r| (OsString::from("LARP_MESH_REPACK"), OsString::from(r)))),
            )
        };
        for repack in [None, Some("split"), Some("split-loop")] {
            let base = env(&[], repack);
            for v in ["decl64", "1", "off"] {
                assert_eq!(env(&[("LARP_MESH_REPACK_K1", v)], repack), base, "LARP_MESH_REPACK_K1={v} changed the manifest ({repack:?})");
            }
            assert_ne!(env(&[("LARP_MESH_REPACK_K1X", "decl64")], repack), base, "must fail: whole names only");
            assert_ne!(env(&[("LARP_MESH_LOOP", "0")], repack), base, "must fail: a translator switch (on by default, so off)");
        }
    }

    /// No runtime knob, by name or prefix, leaves out of the identity a
    /// variable a blob's name follows from: the translator's switches, the
    /// shader replacements, or the blobs' own switch.
    #[test]
    fn runtime_knobs_never_name_a_description_input() {
        assert!(RUNTIME_ONLY.contains(&"LARP_DIAG_CHECKS"));
        assert!(RUNTIME_ONLY.contains(&"LARP_DUMP_TARGETS"));
        assert!(RUNTIME_ONLY.contains(&"LARP_CAPTURE_FRAMES"));
        assert!(RUNTIME_ONLY.contains(&"LARP_CAPTURE_FULL"));
        assert!(RUNTIME_ONLY.contains(&"LARP_RECORD_POOL"));
        assert!(!affects_blobs(OsStr::new("larp_record_pool")));
        // (RT-CYCLE: LARP_RT_NOISE_SHUFFLE and LARP_COMPOSITE_NOISE pick other replacement builds, other shader bytes)
        let inputs = larp_shader::SWITCHES.iter().copied().chain([
            "LARP_SHADER_REPLACE",
            "LARP_PIPELINE_BLOBS",
            // (TRANSLATOR-GAPS: which programs the governed translator switches act on)
            "LARP_XLATE_SCOPE",
            // (DRAW-TIME-1: which mesh programs the loop leaves whole)
            "LARP_MESH_LOOP_SKIP",
            // (and whether the loop's unchanging reads are made once)
            "LARP_MESH_LOOP_READS",
            // (MESH-1: and which make the reads their passes share once, before the loop)
            "LARP_MESH_ONCE",
            // (which rounds the particle emitters on models stop their loops after)
            "LARP_EMIT_FIX",
            // (CAR-STALL-1, a diagnostic: which pixel programs read only their first inputs)
            "LARP_PS_FEW_INPUTS",
            // (TRANSLATOR-2: which programs run as one wave of 64 lanes, and the order of floats in a wave)
            "LARP_WAVE_WHOLE",
            "LARP_WAVE_ORDER",
            // (and two kinds of constant)
            "LARP_CONST_EXACT",
            // (and which colour channels an export gives)
            "LARP_EXPORT_CHANNELS",
            // (and whether its colours are cut to a half first)
            "LARP_EXPORT_HALF",
            // (and whether a wave with no lane left skips what the console skips)
            "LARP_GONE_ALL",
            // (and which programs read a record at one place)
            "LARP_VIEW_BASES",
            // (and which read an aligned piece of a record by one read)
            "LARP_ROW_JOINS",
            // (and which round a half's multiply-add to odd at ties only)
            "LARP_HALF_TIES",
            "LARP_HALF_LEAN",
            // (and which take vodka's select-tree pass by name)
            "LARP_VODKA_FOR",
            // (and which have their table entries in user data by name)
            "LARP_TABLE_WORDS_FOR",
            // (and which have their raw views' byte shifts there)
            "LARP_VIEW_SHIFTS_FOR",
            crate::shader_replace::NOISE_SWITCH,
            crate::shader_replace::DITHER_SWITCH,
            crate::shader_replace::SHADOW_SWITCH,
        ]);
        for input in inputs {
            assert!(affects_blobs(OsStr::new(input)), "{input} is left out of the identity");
            assert!(!RUNTIME_ONLY.contains(&input), "{input} is listed as runtime-only");
        }
        for &knob in RUNTIME_ONLY {
            assert!(!affects_blobs(OsStr::new(knob)), "{knob}");
        }
        for place in PLACES {
            assert!(!affects_blobs(OsStr::new(place)), "{place}");
        }
        // Whole names only: a longer name that starts with one still counts.
        assert!(affects_blobs(OsStr::new("LARP_RR_JITTER_PHASES_2")));
        assert!(!affects_blobs(OsStr::new("LARP_BENCH_NO_TRAFFIC")));
        assert!(!affects_blobs(OsStr::new("LARP_BENCH_SPAWN_CENSUS")));
        assert!(affects_blobs(OsStr::new("LARP_BENCH_NO_TRAFFIC_2")));
        assert!(!affects_blobs(OsStr::new("LARP_BENCH_CAM")));
        assert!(affects_blobs(OsStr::new("LARP_BENCH_CAMERA")));
        assert!(!affects_blobs(OsStr::new("LARP_BENCH_FOLLOW")));
        assert!(affects_blobs(OsStr::new("LARP_BENCH_FOLLOWER")));
        assert!(affects_blobs(OsStr::new("LARP_INPUT_SCRIPT_2")));
        assert!(affects_blobs(OsStr::new("LARP_CAPTURE_WORLD")));
    }

    /// A run with its data, captures and input script somewhere else (as a
    /// test harness or a second install does) keeps the manifest.
    #[test]
    fn moving_larps_own_folders_reuses_the_warm_manifest() {
        let base = parts();
        let bytes = encode(&base.identity(), vec![(name(1), name(2))]);
        let mut moved = base.clone();
        moved.env.extend(blob_env(
            [
                ("LARP_DATA_DIR", "D:\\runs\\a\\data"),
                ("LARP_CAPTURE", "\"D:\\runs\\a\\cap\""),
                ("LARP_INPUT_SCRIPT", "0:A;3:A"),
                ("LARP_INPUT_RECORD", "D:\\runs\\a\\drive.txt"),
                ("LARP_DLSS_PATH", "D:\\dlss"),
            ]
            .into_iter()
            .map(|(k, v)| (OsString::from(k), OsString::from(v))),
        ));
        let entries = decode(&bytes, &moved.identity()).expect("a folder invalidated the manifest");
        assert_eq!(entries.get(&name(1)), Some(&name(2)));
        // A shader replacement folder still does.
        let mut replaced = base.clone();
        replaced.env.extend(blob_env([(OsString::from("LARP_SHADER_REPLACE"), OsString::from("D:\\r"))].into_iter()));
        assert!(decode(&bytes, &replaced.identity()).is_none());
    }

    /// The memory-route switch (`crate::memcard`) changes no shader: it
    /// never makes the warm manifest's identity, so turning it off keeps the
    /// warm pipelines.
    #[test]
    fn memory_route_switches_are_runtime_only() {
        assert!(!affects_blobs(OsStr::new("LARP_MI_COLLECT")));
        assert!(!affects_blobs(OsStr::new("LARP_MI_SOFT")));
        for name in crate::memcard::NAMES {
            assert!(!affects_blobs(OsStr::new(name)), "{name}");
        }
    }

    fn name(n: u8) -> [u8; 16] {
        [n; 16]
    }

    #[test]
    fn the_file_round_trips_and_reads_safely() {
        let identity = [7u8; IDENTITY];
        let entries = vec![(name(1), name(2)), (name(3), name(4)), (name(5), name(6))];
        let bytes = encode(&identity, entries.clone());
        assert_eq!(bytes.len(), HEADER + 3 * RECORD);
        let expected: Entries = entries.iter().copied().collect();
        assert_eq!(decode(&bytes, &identity), Some(expected.clone()));
        // Sorted: one content is one file.
        assert_eq!(bytes, encode(&identity, entries.iter().rev().copied().collect()));

        // A torn last record is left out.
        let mut torn = bytes.clone();
        torn.extend_from_slice(&[9; RECORD - 1]);
        assert_eq!(decode(&torn, &identity), Some(expected.clone()));

        // Another build's, another format's, or no manifest at all.
        assert_eq!(decode(&bytes, &[8u8; IDENTITY]), None);
        let mut magic = bytes.clone();
        magic[0] ^= 1;
        assert_eq!(decode(&magic, &identity), None);
        assert_eq!(decode(&bytes[..HEADER - 1], &identity), None);
        assert_eq!(decode(&bytes[..HEADER], &identity), Some(Entries::new()));

        // Of two records of one key, the later wins.
        let mut twice = bytes.clone();
        twice.extend_from_slice(&name(3));
        twice.extend_from_slice(&name(9));
        assert_eq!(decode(&twice, &identity).unwrap().get(&name(3)), Some(&name(9)));

        // Written whole and read back.
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-manifest-test-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(FILE);
        write_whole(&path, &bytes).unwrap();
        write_whole(&path, &twice).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), twice);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "no temporary file left");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_32_hex_digit_keys_and_names_are_kept() {
        let key = "0123456789abcdef0123456789abcdef";
        let name = "fedcba9876543210fedcba9876543210";
        assert_eq!(hex16(key).map(|b| to_hex(&b)).as_deref(), Some(key));
        let mut entries = Entries::new();
        assert!(note_into(&mut entries, key, name));
        assert!(!note_into(&mut entries, key, name), "the same entry is no change");
        for bad in [
            "",
            "abc",
            "0123456789abcdef0123456789abcde",
            "0123456789abcdef0123456789abcdef0",
            "0123456789ABCDEF0123456789abcdef",
            "0123456789abcdef0123456789abcdeg",
            "0123456789abcdef0123456789abcdé",
        ] {
            assert_eq!(hex16(bad), None, "{bad:?}");
            assert!(!note_into(&mut entries, bad, name));
            assert!(!note_into(&mut entries, key, bad));
        }
        assert_eq!(entries.len(), 1);
        assert_eq!(entries.get(&hex16(key).unwrap()).map(to_hex).as_deref(), Some(name));
    }

    /// A name with this run's own static sampler places (`super::samplers`)
    /// is never kept: the next run would find this run's blob on disk under
    /// it and pass over a pipeline whose name by then is another.
    #[test]
    fn a_name_of_this_runs_own_is_never_kept_and_drops_the_entry() {
        let key = "0123456789abcdef0123456789abcdef";
        let name = "fedcba9876543210fedcba9876543210";
        let later = "00112233445566778899aabbccddeeff";
        let mut entries = Entries::new();
        assert!(!described_into(&mut entries, key, Some(name), true), "nothing to drop");
        assert!(entries.is_empty());
        assert!(described_into(&mut entries, key, Some(name), false));
        assert!(!described_into(&mut entries, key, None, false), "no name leaves the entry");
        assert_eq!(entries.get(&hex16(key).unwrap()).map(to_hex).as_deref(), Some(name));
        // Described again under this run's own name: the older entry goes.
        assert!(described_into(&mut entries, key, Some(later), true));
        assert!(entries.is_empty());
        assert!(!described_into(&mut entries, key, None, true));
        assert!(!described_into(&mut entries, "not a key", Some(name), true));
    }

    #[test]
    fn the_decision_passes_over_only_a_listed_blob_only_pipeline_on_disk() {
        for mode in [Mode::Off, Mode::On, Mode::Verify] {
            for warming in [false, true] {
                for listed in [false, true] {
                    for on_disk in [false, true] {
                        let expected = match (mode, warming && listed && on_disk) {
                            (Mode::On, true) => Warm::Skip,
                            (Mode::Verify, true) => Warm::Verify,
                            _ => Warm::Normal,
                        };
                        assert_eq!(
                            warm_decision(mode, warming, listed, on_disk),
                            expected,
                            "{mode:?} warming={warming} listed={listed} on_disk={on_disk}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_switch_reads_off_verify_and_on() {
        let mode = |value: Option<&str>| parse_mode(value.map(OsStr::new));
        for off in ["0", "off", "OFF", " false ", "no", "No", "0\r"] {
            assert_eq!(mode(Some(off)), Mode::Off, "{off:?}");
        }
        assert_eq!(mode(Some("verify")), Mode::Verify);
        assert_eq!(mode(Some(" Verify")), Mode::Verify);
        for on in [None, Some("1"), Some(""), Some(" "), Some("on"), Some("TRUE"), Some("yes")] {
            assert_eq!(mode(on), Mode::On, "{on:?}");
        }
        // Not one of the words: warned of, and on.
        for bogus in ["2", "disabled", "verify-all", "\"0\""] {
            assert_eq!(mode(Some(bogus)), Mode::On, "{bogus:?}");
        }
    }
}

#[cfg(test)]
mod sets_tests {
    //! COMPILE-SPEED-1: `LARP_WARM_MANIFEST_SETS`.
    use super::*;

    #[test]
    fn sets_parse_on_unless_set_off() {
        assert!(parse_sets(None), "unset: the default since 21 Dec");
        for off in [Some(""), Some("0"), Some("off"), Some("2")] {
            assert!(!parse_sets(off), "{off:?}");
        }
        for on in ["1", "on", " ON ", "yes", "true"] {
            assert!(parse_sets(Some(on)), "{on}");
        }
    }

    #[test]
    fn each_identity_has_its_own_file_and_the_oldest_are_pruned() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-manifest-sets-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = set_path(&dir, &[1; IDENTITY]);
        let b = set_path(&dir, &[2; IDENTITY]);
        assert_ne!(a, b);
        assert_ne!(a, dir.join(FILE), "never the one file as before");
        let mut made = Vec::new();
        for i in 0..(SETS_KEPT as u8 + 4) {
            let p = set_path(&dir, &[i + 10; IDENTITY]);
            std::fs::write(&p, b"x").unwrap();
            // Distinct times, the oldest first.
            let t = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000 + u64::from(i));
            File::options().write(true).open(&p).unwrap().set_modified(t).unwrap();
            made.push(p);
        }
        std::fs::write(dir.join(FILE), b"y").unwrap();
        let own = made[0].clone();
        prune_sets(&dir, &own);
        assert!(own.exists(), "this run's own file is never pruned");
        assert!(dir.join(FILE).exists(), "the one file as before is not a set's");
        let left = made.iter().filter(|p| p.exists()).count();
        assert_eq!(left, SETS_KEPT + 1, "the {SETS_KEPT} newest others and this run's own");
        assert!(!made[1].exists(), "the oldest other is pruned");
        assert!(made.last().unwrap().exists());
        let _ = std::fs::remove_dir_all(dir);
    }
}
