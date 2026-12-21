# Runtime services internals

This is a developer map for input, local saves, and audio in the Windows VIr runtime. The title still decides when to read input, write a save, or mix sound. VIr supplies the service behind those calls. A call returning successfully, a result becoming available, and the title using that result are different events. For player recovery, see [Runtime services and local data](runtime-services.md), [Controls and input](controls-and-input.md), and [Audio](audio.md).

## Find the live receiver

`crates/larp-hle/src/modules/mod.rs` registers GameInput, the audio coprocessor, the Opus/PCM service, and the DSP service as separate modules. Local saves are a runtime interface: `modules/xgameruntime.rs` includes `xgamesave::INTERFACES`, whose method table lives in `modules/xgamesave.rs`. Follow the registered receiver before attributing a timing counter or changing a worker. A similarly named module compiled only for testing is not a second shipping implementation.

| Symptom | First boundary to check | Do not infer |
| --- | --- | --- |
| Pad disconnects or a key is ignored | Host connection, F10 or startup input hold, title-facing device/read result | A host sample reached the title or the wrong button reached gameplay. |
| A save is missing after a successful caller return | Update admission, completion result, selected committed version | That a blob was durably committed, that every older version was readable, or that cloud sync ran. |
| Sound missing or intermittent | Decoder/command result, mixer input, then Windows endpoint initialization | That a ready buffer was heard or that device initialization proved speaker output. |

## Input: host samples, title-facing readings, and callbacks

**Dispatch.** `GameInputCreate` returns the process-wide hub's input object. `Hub::start` initially polls the selected backend, then starts the polling and rumble loops separately. `Hub::poll` samples pads and keys under the source lock, lets the menu consume its input, and hands the remaining state to `State::poll`. The requested poll sleep is 8 ms; it is not a guarantee of actual sample spacing or input-to-display latency.

**Mapping and publication.** F10 and pipeline prewarm can deliberately hold game input. That does not unplug a pad: the runtime can publish a neutral state for a connected slot. `State::poll` decides whether keyboard and mouse mappings are active and whether the keyboard-backed stand-in gamepad should exist. `drop_pause` can temporarily withhold the stand-in when the last pad in use disconnects, so the title sees a real disconnect. `takeover` handles a newly connected pad taking the stand-in slot when permitted, preserving the logical device the title was using. `State::update` publishes a reading on connection or value change and keeps a bounded history of 32 readings per device. It does not publish one reading for each poll.

**Read path.** `current_reading` returns the newest matching reading from connected slots, or checks the specified device. `next_reading` and `previous_reading` walk from the reference reading on its own device; they do not merge every device's history. A reference older than retained history returns `REFERENCE_TOO_OLD`. A current-reading request for a disconnected device can return `DEVICE_DISCONNECTED`. These are distinct from a connected device intentionally reporting neutral input.

**Callbacks and lifetime.** Device enumeration may deliver existing devices on the caller's thread, or queue them for the poll thread, depending on enumeration mode. Connection-change events are built under the state lock but dispatched without it so callbacks can call back into the service. Unregister removes queued callbacks; it can wait for an in-flight call up to its timeout, but will not wait for itself. A timeout or self-call can return false with an entered callback still holding its context. The reading-callback entry returns a token and logs that it does not dispatch reading callbacks. Do not equate that token with event-stream support.

**Test footprint.** `idle_or_disconnected_pads_hand_mapped_input_back_without_stealing_it_from_another_pad` covers device handoff. `a_pad_connecting_beside_the_stand_in_leaves_the_titles_gamepad_connected` covers logical-device continuity. `post_close_step_clears_swallow_on_release_and_reports_expiry_when_stuck` covers held digital input after the settings menu. These cases do not establish device compatibility with a specific PC or end-to-end latency.

## Local saves: submit order, commit, and recovery

**Dispatch and ownership.** `initialize_async` returns a local provider through the matching `xasync` result. A container identifies a collection of named blobs. `create_update` prepares changes for one container; `write_blob` copies caller data into that update, and `delete_blob` records a removal. Neither operation changes the committed version by itself. `submit_async` clones the update for its worker and takes a `Turn` before queuing it, preserving submission order even if workers start in a different order. This is the ordinary path; `LARP_SAVE_IN_CALL=1` runs the submit inside the caller instead.

**Completion contract.** The worker waits for earlier turns, acquires the save lock, applies the update, then releases the lock and turn before completion. A read that begins after an earlier submit waits for that turn. It sees the committed state, not the contents of an unfinished update. Distinguish a failed apply from a canceled request. A failed apply does not publish a new version. Cancellation can complete the async request as `E_ABORT` while its already-started worker continues; it does not roll back a write. Async result status is also published before a completion callback is queued. `submit_result` is the call to check for the submission outcome. The `game save: written in the background` line includes the status as well as timing; its presence alone is not success. Its total elapsed time includes waiting for the turn and is not solely filesystem time.

**Commit point.** `Update::apply` merges changes with the current version and checks update size, quota, and filesystem space. `commit` stages the next version, keeping unchanged blobs by linking them when possible, with a copy fallback. It writes and flushes changed blobs and metadata before the final directory rename publishes the new version. Cleanup of the old version follows publication. Readers do not treat an uncommitted staging directory as a successful save.

**Failure and recovery.** `current` examines committed versions newest-first. It checks container identity, manifest shape, the blob count when present, and whether the referenced files exist. A structurally incomplete newer version does not displace an older complete version. This is not a data-integrity scan: a file that exists is not proof its contents are correct. Certain I/O errors return an error rather than silently falling back. Missing storage space and exceeding the title's quota are separate failures: replacing a blob can reduce its quota cost without freeing space before the new version commits.

**Support limits and tests.** The blocking initialize, quota, delete, and submit entries are unimplemented at this revision; similarly named asynchronous entries are separate receivers. Some asynchronous interfaces finish through `xasync` on the calling thread, so the interface name does not prove a worker ran. Cloud sync and console save portability are not inferred from local save success. `updates_keep_their_order_and_reads_see_them` covers ordered writes and read visibility. `a_kill_at_any_step_leaves_old_or_new` covers interruption at the test's staged steps, not power-loss durability. The torn-manifest and copy-fallback tests cover distinct conditions; use synthetic containers for changes to recovery.

## Audio: decode, effect results, and output

### XMA voices and the audio coprocessor

`audio.rs` supplies the audio heap, SHAPE contexts, and a coprocessor command/result path. Each XMA slot keeps VIr's private decoder state, while the title-facing context carries shared ring positions and format. The title issues commands such as enable, disable, and read advancement. Decoder workers pump eligible voices without treating an entire refill as one uninterrupted unit of work. The single-worker route and the optional partitioned XMA route share the same ring-publication logic.

`step` decodes into local PCM, writes a complete output block, then calls `publish` to advance the write side. Publication rechecks the live read position rather than overwriting the mixer's concurrent progress with a snapshot. Failed worker starts are logged. The partitioned path assigns slots across the workers that actually started; if none start (or the sole decoder fails to start), there is no title-thread decode fallback. Another outcome is intentional silence from unsupported SHAPE flowgraphs: the request may receive a completion message even though the graph did not run. Distinguish that documented shortfall from a decoder or endpoint regression.

### Opus, PCM conversion, and DSP

`apu.rs` is the live Opus/PCM module in this train. A connection owns stream state and a result queue. `XApuEnqueueCommand` validates the stream and queue capacity, runs supported decode or conversion work on the calling thread, and appends the result. `XApuDequeueResult` removes results in order and releases the stream's queued slot. There are two failure channels: invalid or full requests can be rejected by enqueue, and accepted commands can carry a failure in their result. A successful enqueue alone is not a decoded packet.

`modules/mod.rs:11–22` gates `apu_async` and `dsp_async` behind `#[cfg(test)]`. The live `all_with` registration at `:56–65` selects `apu::module()` and `dsp::module()`. The `LARP_AUDIO_ASYNC` reader in `apu_async.rs:221–232` is therefore not a production switch on this train. Do not document that test-only worker path as a live setting or use its timings to explain caller-thread stalls.

`dsp.rs` handles supported mono 1,024-sample convolution blocks. `XDspSubmitCommand` writes the samples before publishing the completed ticket when an output buffer is provided. A null output can complete without writing. Unsupported stream shapes can produce zeros and still complete. The supported dry path is different: it passes through the input with the gain ramp instead of running the reverb. Keep completion, non-silent output, and a mixer consuming that output separate.

### Windows output and failure isolation

The title's mixer opens playback through WASAPI. Where the supported spatial initialization hook is installed, an initial failure can retry stereo on the same endpoint, then try eligible alternative endpoints. `spatial_fallback.rs` differentiates a failing capability probe from a later failure it cannot attribute to a probe. `hooks.rs` reports transitions into and out of no-output mode; repeated silence is not a repeat count of decoder failures. A successful `recovered spatial audio` line establishes initialization, not which sounds reached the speakers. Record the first failed boundary, the retry outcome if any, and whether the user heard sound in that same run.

**Test footprint.** `xma_publication_uses_the_live_read_position` covers the mixer/worker handoff; `xma_write_blocks_past_the_ring_end_wrap` covers wraparound. `decode_convert_opus_drains_and_flushes_empty_input_without_plc` covers the Opus/conversion boundary. `active_mono_convolution_runs_through_submit_command` exercises the supported DSP shape. `force_stereo_retry_restores_on_failure_and_keeps_on_success` covers endpoint retry state. None is a playback or audio-quality test of a particular title scene.

## Source map

| Boundary | Tracked files and entry points |
| --- | --- |
| Module registration | `crates/larp-hle/src/modules/mod.rs`: `all_with`; `crates/larp-hle/src/modules/xgameruntime.rs`: `AREAS`. |
| Input | `crates/larp-hle/src/modules/gameinput.rs`: `Hub::poll`, `Hub::deliver`, `State::poll`, `State::update`, `current_reading`, `relative`, `register_device`, `unregister_callback`; adjacent `gameinput/drop_pause.rs` and `gameinput/takeover.rs` own the disconnect policy. |
| Local save and async | `crates/larp-hle/src/modules/xgamesave.rs`: `Turn`, `saves_lock`, `submit_async`, `submit_result`, `Update::apply`, `commit`, `current`; `crates/larp-hle/src/modules/xasync.rs`: `pending_with`. |
| Audio decode and effect | `crates/larp-hle/src/modules/audio.rs`: `xma_command`, `pump_partition`, `step`, `publish`; `crates/larp-hle/src/modules/apu.rs`: `XApuEnqueueCommand`, `XApuDequeueResult`; `crates/larp-hle/src/modules/dsp.rs`: `XDspSubmitCommand`. |
| Playback and diagnostics | `crates/larp-hle/src/spatial_fallback.rs`: spatial initialization and recovery; `apps/larp/src/hooks.rs`: audio output-mode transition reporting; `apps/larp/src/run.rs`: startup registration. |

*Checked against train `ae3fb5bef` on 21 December 2026. The test names identify source coverage, not newly executed tests or a new runtime result.*
