# Credits

This file lists the code ported into this tree from other projects, file by file, as DropItLikeItsHot's CREDITS.md
does. The project's own credits section is in `README.md` ("Credits, Contributors & License"); this tree is
GPL-3.0-or-later (`LICENSE`).

## Static views (STATICVIEW-1, branch `perf/static-view`, 2026-12-21)

- **larp-more-better** v0.8.0 (engine `4f79012`; its base is larp-frontier by CuddlyBlanket), GPL-3.0-or-later,
  ported by hand behind `LARP_STATIC_VIEW_PROMO`, `all` by default since 21 Dec: the typed views a compute program loads from one
  fixed table entry declared as registers of their own (its `select_static_views`, `static_table_entry_of`,
  `static_view_handle`, `static_view_md_type`, and its gates of 700 instructions and 12 views).
  `crates/larp-shader/src/emit/static_views.rs`, `emit/shader.rs` (`static_view_handle`), `emit/lower.rs`
  (`Lower::static_view`); the host side in `crates/larp-gpu/src/pipeline/host.rs` and `draw.rs`. Ours, not the
  original's: each view a one-view table at the heap slot the stage's list holds (no copies, no shadow heap),
  compute and typed views only, the root budget's retry.

## The swap chain's own queue and frame generation on the compute queue (FG-COMPUTE, branch `feat/fg-compute`, 2026-12-13)

- **janvitos** (larpcity/larp#1232, `c0dc823`) and **nikitronick-crypto** (its port onto upstream main as #4297:
  `f81d186`, and the review fixes `f05a172` and `b8d2894`), as merged in **vfrcp**'s fork (`e859086`), GPL-3.0-or-later:
  `LARP_PRESENT_QUEUE`, the swap chain on a queue of its own. `crates/larp-gpu/src/present_queue.rs` (the queue, its
  fences, the title's plain present through a texture of its own, `idle` before a resize, their tests),
  `crates/larp-gpu/src/dlssfg.rs` (`OnPresentQueue`, `Waiting`, `run_on_present_queue`, `show_from`, `let_go`,
  `next_on_queue`, `free_list` / `free_or_new` / `Tried` / `settle` and their test, the pacer's present-queue step),
  `crates/larp-gpu/src/host.rs` (`graphics_queue`, `graphics_waits_for`, the present's staging and turn, the swap
  chain made on the queue). On by default with an NVIDIA card there; a switch here, off by default
  (`present_queue::wanted`), and refused with a log line for Streamline's swap chain.
- **vfrcp** (`c3f5316`, in the same fork, GPL-3.0-or-later): `LARP_FG_COMPUTE`, DLSS's frame generation on the
  compute queue. `crates/larp-gpu/src/dlssfg.rs` (`OnCompute`: the graphics queue's list signals a fence of the compute
  side, the compute queue waits for it, runs NGX's evaluations and alone signals the fence the pictures are shown
  behind; the pictures' state of rest a compute list names, `PICTURE_REST_COMPUTE`; the stretched draw's states around
  it in `show_from`), `crates/larp-gpu/src/host.rs` (`run_on_compute_behind`). Ours, not the original's: the compute
  queue's own copies of depth and motion vectors (the original gives the title two sets in turn by the present's
  count), the hold on the colour without the interface (`crates/larp-gpu/src/hudless.rs`), the graphics queue's wait
  for the generations at each present, the way back to the graphics queue (a restore list, three failures in a row),
  the refusals said in the log, the card's time in a generation and the ten-second line (`tally`).

## Fork ports for the card's frame (PORTS-GPU, branch `perf/ports-gpu`, 2026-12-13)

- **DropItLikeItsHot** by RicerBoy and contributors (github.com/RicerBoy/DropItLikeItsHot, dilih-stable 1.4.1,
  commit `b01eee1d2`), GPL-3.0, ported by hand, each behind a switch of the same name as theirs and off by
  default here (on by default there unless said):
  - `LARP_DEEP_BARRIERS` (theirs after the Atlas package's Loom C46, after VIKit d50d6df8, and C51A/C51B,
    GPL-3.0-or-later): `crates/larp-gpu/src/barriers/deep.rs` and its hooks in `barriers/loom.rs` and
    `barriers.rs` (`title_groups`); coverage is decided by their rule and our `Global::subsumes` together, and
    the owed wait is ours.
  - `LARP_NARROW_INDIRECT` (theirs after Loom C24 and C15 G1): `crates/larp-gpu/src/barriers/clampwait.rs`,
    `Wait::ClampBefore` in `barriers.rs`, the wait in `crates/larp-gpu/src/indirect.rs` (`clamp_into_at`). Its
    companions `LARP_CLAMP_WAIT_NARROW` and `LARP_SYNC_AFTER_COPY` are not taken.
  - `LARP_SKIP_EMPTY_WORK` (theirs after Loom C52; off by default there too):
    `crates/larp-gpu/src/draw/emptywork.rs` and its returns at the head of `State::dispatch`, `dispatch_mesh`,
    `draw`, `draw_indexed` and `execute_indirect` in `crates/larp-gpu/src/draw.rs`; the line's call in `host.rs`.
  - `LARP_RETIRE_BUCKETS` (theirs after the Atlas package's C11, after Darner's retirement buckets, Darner #274;
    off by default there too): `crates/larp-gpu/src/host/retirebuckets.rs` and its branches in `retire`,
    `retire_release`, `stamp_ready_retirements`, `bury` and `retired_waiting` in `crates/larp-gpu/src/host.rs`;
    the count of what waits and the check under the lock are ours.
  - Not taken: `LARP_COPY_BATCH_BARRIERS` (every title copy call flushes Loom's buffer at its entry, so the held
    wait never meets the next copy's) and `LARP_RT_PARALLEL_BUILDS` (see `perf/donors`' `LARP_RT_PARALLEL_BLAS`).
- **aptenstudio/larp** (github.com/aptenstudio/larp, a fork of larpcity/larp, GPL-3.0), by aptenstudio:
  - `LARP_MIPS_AHEAD` (off by default; theirs has no switch), after `7bd608462` (branch
    `perf/mips-ahead-texture-create`): `put`, `ahead`, `make_ahead_of` and the tests `make_ahead_tests` in
    `crates/larp-gpu/src/mips.rs`; the thread makes with our `Hosted::try_precreate`
    (`crates/larp-gpu/src/texevents.rs`, `mips_ahead_on`, `precreates`) in place of their `make_ahead` and
    `publish_first`.
  - `ListDrawCounts` and its tests (`crates/larp-gpu/src/draw.rs`, `HostList::draw_counts`), from `6dc9f509f`
    (branch `perf/draw-counts-per-list`): a list's draws, dispatches and drops are counted on the list and added
    to the totals at its close. No switch: the readers' sums are the same.
  - `spawn_walk` and its tests (`crates/larp-gpu/src/shadow.rs`), from `347fd39da` (branch
    `perf/memory-line-off-present`): the once-a-minute memory line is made on the thread `larp-memory-line`, not
    the presenting one. No switch: the three lines' text is unchanged.
- **larpcity/larp** (upstream, GPL-3.0), by volkra, found and bisected there by garlique (#3845):
  - Thick 3D textures laid out slab by slab, each 16-slice slab holding its whole mip chain as addrlib does
    (`crates/larp-formats/src/texture.rs`, `Layout::new`, `Layout::offset` and the copies), with its four golden
    tests, from `98afe781` (#4123). No switch: a layout correction pinned by the tests.

## Async compute, guard-free legacy multiplies and their probes (VFRCP-ASYNC-PORT-1, branch `perf/async-port`, 2026-12-12)

- **vfrcp** (vfrcp/Larp-vfrcp, GPL-3.0), each behind its own switch, all off by default here (vfrcp's
  `259143b`, which turns `LARP_ASYNC_COMPUTE` and `LARP_LEGACY_MUL_FAST=3` on by default, is not taken):
  - `LARP_ASYNC_COMPUTE` (`c014971`, after skuza-oss/vodka's switch of that name, `fb9c548d` and later fixes): the
    title's compute queues on a D3D12 compute queue; `crates/larp-gpu/src/queues.rs` (`async_compute`,
    `compute_type`, `allocator_kind`), `allocators.rs` (the third kind), `barriers.rs` (`compute`, its test; here also
    our buffer group), `draw.rs`, `host.rs` (list kinds, small lists by kind, the lists of the queue's type),
    `list.rs` (`fresh_list_for`, `spare_list_for`, the legacy transitions' states), `pipeline/manifest.rs`;
    `a7b1cf0`: `crates/larp-gpu/src/list/thin.rs` (our lists kept by their host list's type).
  - `LARP_LEGACY_MUL_FAST=2` and `3` (`e27eb73`): `crates/larp-shader/src/emit/bitcode/guards.rs` and its hooks in
    `emit/lower.rs` and `emit/shader.rs`.
  - `LARP_OVERLAP_PROBE` (`64477df`): `crates/larp-gpu/src/host/overlap.rs`, `cardzones.rs` (`span_of`), the
    stage flags in `draw.rs`; `LARP_FG_COMPUTE_PROBE` (`423e81a`): `crates/larp-gpu/src/dlssfg.rs`
    (`compute_probe`), `Host::run_own_on_compute`; `d5ae9a3`: the card's times say why a queue waited
    (`cardzones.rs` `WAIT_SHARED` / `WAIT_LAYER` / `WAIT_SETUP`).

## Barrier work (LOOM-PORT-1, branch `perf/loom-port`, 2026-12-12)

- **Atlas Package** (Atlas, Mid-Layer, Loom; "Atlas Package Contributors"; its CREDITS name no handles),
  GPL-3.0-or-later. Loom, taken from DropItLikeItsHot's copy (`crates/larp-gpu/src/barriers/loom.rs`, commit
  `c39a535492`), ported by intent onto our `barriers.rs` (which records title buffer entries as global barriers and
  carries `LARP_SCHED_NARROW`'s buffer barriers), each part behind its own switch with the same name as theirs,
  all off by default here:
  - `LARP_COMPUTE_CHAIN`, `LARP_COMPUTE_CHAIN_TEX`, `LARP_BARRIER_COALESCE`, `LARP_SYNC_AFTER_COMPUTE`:
    `crates/larp-gpu/src/barriers/loom.rs` (narrowing rules, buffering, the 30-s count line) and its tests
    `barriers/loom/tests.rs`; the hooks in `crates/larp-gpu/src/list.rs`, `host.rs` (the `HostList.loom` field,
    open, close, the once-a-second line), `dlss.rs`, `fsr.rs` and `barriers.rs`. Our rules are stricter than theirs
    in the chain's access coverage, the chain's restart and the owed graphics wait (`notes`: LOOM-PORT-1).
  - `LARP_RT_ENHANCED_BARRIERS` (their C44): the scoped ray-tracing structure barriers, `crates/larp-gpu/src/rt.rs`
    (`EnhancedRt`, `rt_global_barrier`, tests `enhanced_tests`), with COPY before the builds and ALL after them.
- **DropItLikeItsHot** by RicerBoy and contributors (github.com/RicerBoy/DropItLikeItsHot, larp-dilih 1.3,
  commit `c39a535492`), GPL-3.0: the source of the Loom and ray-tracing ports above, and of
  - `LARP_EMIT_FIX` (1.5 RC5, `83d632421`: the six programs, the cause and the bound; `EMIT_LOOPS` in
    `crates/larp-shader/src/emit/by_hash.rs`) and `LARP_RT_POLICY` (same; `host_flags` in `crates/larp-gpu/src/rt.rs`),
  - `LARP_SCOPED_COPY_BARRIER` (`Wait::BufferCopyBefore` / `BufferCopyAfter`, `Wait::global_for` in
    `crates/larp-gpu/src/barriers.rs`; theirs after DelusionFix 1.5.2, by way of CNF's larp source),
  - `LARP_BARRIER_DEDUP` and `LARP_BARRIER_SUBSUME` (`Read::dedup_globals`, `Global::subsumes` in
    `crates/larp-gpu/src/barriers.rs`; theirs after uwutaube's PR #272), with their tests `port_tests`.
- **Darner** (TrustNo1/Darner and contributors, GPL-3.0-or-later): `LARP_NARROW_BARRIERS` (`groups`, `place`;
  `crates/larp-gpu/src/narrow.rs`, the read-time drop in `barriers.rs`, the copy waits in `list.rs`), after
  `DARNER_NARROW_BARRIERS` by way of VIctory's `VICTORY_NARROW_BARRIERS` and trustno1 #799; ported in
  `port/card-time` 41d451d and brought onto this branch.

## Ray-traced V-buffer (FRONTGROVE-P9-PORT, branch `perf/vfrcp-port`, 2026-12-12)

- **Frontgrove** by Zeonymous (git.gtahub.st/Zeonymous/Frontgrove, commit `d7187fe`, "P9: qualified RC10.1
  release overlay"), GPL-3.0-or-later: P9 on the replacement of `6d7fe7745ab9c6d8`
  (RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar), behind `LARP_P9_6D7FE774` (default off):
  - P9-A, the bin counts by WaveMatch (one atomic add per distinct bin per wave in place of the serialized
    WaveReadLaneFirst loops): `shaders/replace/p9_wave_binning.hlsli` (after theirs, with our `NULL_SLOT` in place
    of their 1M-heap literal) and its call in `shaders/replace/6d7fe7745ab9c6d8.compute.hlsl`;
  - P9-B, no position / facing counter writes (`rt_count` in the same file), with `rt::positions_report` saying
    it has no data while the P9 build runs;
  - the variant's build (`apps/larp/build.rs`, `p9/` and `p9/heap-2097152/`) and its pick
    (`crates/larp-gpu/src/shader_replace.rs`) are ours; the exactness test
    `crates/larp-gpu/src/shader_replace_p9_test.rs` is ours.

## Root views, ray-query replacements, loop shaping and the merged batch (PERF-PORT-1, branch `perf/one5`, 2026-12-12)

All of it from upstream Larp and the vfrcp fork, GPL-3.0-or-later; each behind its own switch, default off.

- **egemego**: upstream PR #3458 (`d8cef2c`), table constant views and fixed-offset buffer views as root views,
  shader cache version 2 -> 3, the root signature budget (`crates/larp-shader/src/emit/`, `crates/larp-gpu/src/`
  root signature and binding). Gated here by `LARP_ROOT_VIEWS` (ours).
- **AritoUser**: the review fix of #3458 (`pr-3458-fix.patch`, posted on the PR), bounds of the promoted views.
- **vfrcp** (vfrcp/larp): `LARP_DIRECT_CBV` (`f3cf297`), `LARP_DIRECT_BUFFERS` (`8393dfb`) and the alignment count
  of table constant views as root views (`1c6fcab`); they act only with `LARP_ROOT_VIEWS` on.
- **xinsys**: upstream PR #5475 (merged as `5616ce07`), the ray-query replacement programs compiled at -O3 with
  ray-query and branch optimizations; here the `shaders/replace-rq/` folder, built as `rq/` variants and picked by
  `LARP_RQ_5475` (the folder's build and pick are ours, as is P9 on top of it).
- **aptenstudio**: `905c8040` (NaN sign and payload in the f16 sort keys), `321ac4f3` (the translation where a
  16-bit replacement cannot run: `native_16bit` refusal in `crates/larp-gpu/src/shader_replace.rs` and
  `host.rs`), `5ea84561` (the RT counters as their own variant, found through includes:
  `apps/larp/build_support/shader_sources.rs`).
- **montesbelosent-cloud**: `35746f06` (#4871), negative TMin clamped in seven ray-query replacements.
- **Hoernchen**: `62785bee` (#3958), local-shadow denoise records counted on the ballot taken before the branch.
- **jstBRA**: `9e7b1c3c` (#5603), structured -O3 for `191ecaed66eea3b1` within the Blackwell ptxas memory limit
  (`STRUCTURED_O3_MAX_BYTES`, `nvidia_shadow_policy`).
- **ambrosia-works**: `ca64b8f7`, `LARP_LOOP_EXIT` and `LARP_JOIN_EDGES` (`crates/larp-shader/src/emit/lower.rs`,
  `bitcode.rs`); made selectable on every host here (upstream: on by default on Windows, off under Wine).
- **owsware**: #4448 (`13d9b4f1`), the mip lock released before reading upload memory
  (`crates/larp-gpu/src/mips.rs`), behind `LARP_MIP_READ_UNLOCKED`.
- **modeape**: #5646 (`b99238c7`), the lock-free card-dirty fast path and allocation-free watch scans
  (`crates/larp-gpu/src/shadow.rs`, `watch.rs`), behind `LARP_CARD_DIRTY_FAST`.
- **yaro**: #5664 (`7605b88d`), the heap pass frame claimed before the whole pass (`crates/larp-gpu/src/draw.rs`),
  behind `LARP_HEAP_PASS_CLAIM`.
- **SnakeD (G. Corrêa)**: #5409 (`ce8bda10`), the region checks of a list's table constant fills batched at
  its close (`crates/larp-gpu/src/fillclose.rs`), behind `LARP_FILL_BATCH`.
- **shreezzz**: #4774 (`8c61cff6`), the SSE2 leaf copy for reads in place of up to 1 KiB
  (`crates/larp-gpu/src/safecopy.rs`), behind `LARP_SAFECOPY_SMALL`.
- **liam-mcelhaney122**: #5119 (`8e8c8aaf`), buffer objects' uploaded copies as pieces of the card heaps
  (`crates/larp-gpu/src/shadow.rs`, `heaps.rs`, `host.rs`), behind `LARP_CARD_HEAP_COPIES`.
