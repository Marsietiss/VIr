# Architecture

VIr is the Windows integration build of a Rust compatibility layer. The Cargo application is `apps/larp`; the `vir` feature changes branding and accepts `VIR_*` environment aliases. It does not create a second runtime. The workspace root `Cargo.toml` lists the application and its libraries.

## Follow a call through the runtime

1. `apps/larp/src/main.rs` selects a command and resolves launch configuration; `apps/larp/src/run.rs` coordinates startup. Shared configuration, logging and filesystem policy belong in `crates/larp-core`.
2. `crates/larp-pe` reads executable metadata without loading code. `crates/larp-loader` prepares the process image, binds imports and manages thread startup. `crates/larp-hle` implements console APIs and decides what can pass through to the host. Keep metadata parsing separate from loading and host calls.
3. Graphics calls enter `crates/larp-gpu`, which manages host D3D12 resources, descriptors, command lists, pipeline states, queues and presentation. `crates/larp-shader` handles shader containers and translation into host shader code. A shader translation issue and a resource lifetime issue can look alike on screen; establish which boundary failed before changing either.
4. Texture layout, compressed-texture and audio routines live in `crates/larp-formats`. `larp-pipeline` supplies a reusable converter and local cache; the shader translation cache uses that machinery but stores a different artifact from prepared data or driver pipeline blobs. See [Formats and preparation](formats-and-preparation.md). Title-specific build recognition and configuration belong in `crates/larp-game`, not in a general format parser.

## Beyond the renderer

The renderer is only one part of a running session. After startup, `larp-hle` provides [runtime services and local data](runtime-services.md), including input, storage requests, and persistent saves. Audio crosses a separate boundary: `larp-hle` handles runtime audio work, `larp-formats` supplies format routines, and the Windows audio path receives the mix. See [Audio](audio.md).

Start with [Renderer objects](renderer-objects.md) to understand the GPU-side objects, or [Troubleshooting](troubleshooting.md) for the application’s startup diagnostics.

## Find the owner of a change

The [Developer reference](developer-reference.md) follows individual ownership and scheduling boundaries through code, fallback paths, and focused tests.

In the sidebar, **Development** puts memory and streaming under **Subsystems → Memory**, shader checks under **Shader verification → Evidence and replay**, and capture reading under **Performance and diagnostics**. Start with the first boundary that did not behave as expected, then open its source.

| Problem | Read first | Code to inspect |
| --- | --- | --- |
| Wrong setting, option precedence or launch behavior | [Check what the launcher fixed](settings-notes.md#check-what-the-launcher-fixed) | `apps/larp/src/main.rs`, `crates/larp-core` |
| XMA decode differs, or playback has no sound | [Audio diagnostics](audio.md#diagnose-missing-or-intermittent-sound) | `crates/larp-formats/src/xma.rs` for decode; `crates/larp-hle/src/modules/audio.rs` for voices and output rings. Opus and sample-rate conversion use `apu.rs`. |
| Runtime import or startup failure | [Troubleshooting](troubleshooting.md#save-a-useful-diagnostic) | `crates/larp-loader`, `crates/larp-hle` |
| Title list recording or queue submission | [From a title draw to the screen](frame-walk.md) | Under `crates/larp-gpu/src/`: `list.rs` records, `queue.rs` receives title calls, and `queues.rs` plus `host.rs` route and submit host work. |
| Wrong resource view or premature reuse | [Renderer objects](renderer-objects.md#storage-views-and-pipeline-state) | `crates/larp-gpu/src/descriptor.rs` for view slots; `crates/larp-gpu/src/resource.rs` for resource and heap ownership. |
| Storage limit or a save that does not persist | [Runtime services and local data](runtime-services.md#which-data-belongs-to-which-part) | Under `crates/larp-hle/src/modules/`: `storage.rs` for quota and free space, `xgamesave.rs` for save versions. |
| Incorrect controller or layout behavior | [Controls and input](controls-and-input.md#choose-a-device-and-layout) | `crates/larp-hle/src/modules/gameinput.rs` and its `gameinput/` submodules. |
| File read stalls, or the decoded bytes are wrong | [Streaming](streaming.md) and [Format transformations](formats-and-preparation.md#format-transformations) | `crates/larp-hle/src/modules/dstorage.rs` for request completion; `texture.rs` or `bcpack.rs` under `crates/larp-formats/src/` for layout or decode. |
| File read completed, but a draw still sees an old or missing mip | [Follow the handle, upload and bound view](streaming.md#diagnose-an-old-or-missing-mip) | `crates/larp-gpu/src/mips.rs` for visibility; `descriptor.rs` for the bound view. |
| Private commit grows or the PC pages | [Diagnose commit pressure or paging](host-ram.md#diagnose-commit-pressure-or-paging) | `crates/larp-gpu/src/ramcut.rs` for host-memory figures and give-back. |
| Local GPU use rises or resources repeatedly retire and reload | [VRAM and residency](vram-residency.md#local-and-non-local-memory) | `crates/larp-gpu/src/host.rs` for local and non-local budget readings; `cardmem/governor.rs` for VIr's release policy. |
| Shader lowering changes or an unexpected cache miss | [Shader translation](shader-translation.md#three-different-kinds-of-reuse) | `crates/larp-shader` for translation; `crates/larp-gpu/src/shader_cache.rs` for cache identity. |
| A candidate was selected, but its output or execution is unproven | [Verify a shader candidate](shader-verification-workflow.md#before-treating-a-result-as-evidence) | `tools/same/` for replay; `crates/larp-gpu/src/formalt.rs` for selection and `draw.rs` for the draw or dispatch path. |
| Pipeline reuse differs across runs or devices | [Shader translation](shader-translation.md#three-different-kinds-of-reuse) | `crates/larp-gpu/src/pipeline/blobs.rs`; preserve adapter, driver and PIX scoping. |
| Missing markers, uncertain capture window, or inconclusive offline result | [Inspect a performance capture](performance-captures.md) | `crates/larp-tracy` and the marker-emitting subsystem; `tools/queue-report/` or `tools/measure/` for offline reading. |

Before reporting a behavior change, record the executable and its build features, not just its branch. For example, `defer-lists` controls whether the deferred command-list path is built at all; the applicable settings still determine which path runs. `diagnostics` and `tracy` are separate build features. Use [Renderer defaults](renderer-defaults.md) to understand how current switches select a path and [Benchmark methods](benchmarks.md) to compare it. Unit tests can establish a local invariant; they cannot establish real-device ordering or a frame-time improvement.

Read `CONTRIBUTING.md` and `AGENTS.md` before changing code. Keep platform-specific behavior gated, preserve cache identity, and prefer synthetic fixtures. Do not commit logs, dumps, binaries, or user-supplied or derived game data.

*Diagnosis pointers checked against train `ae3fb5bef` on 21 December 2026.*
