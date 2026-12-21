# Texture streaming internals

This chapter follows one DirectStorage request into one managed mip change, through the GPU copy and into the descriptor a draw actually binds. Storage completion, mip completion, descriptor publication, and GPU retirement belong to different owners. None can stand in for the others. See [Streaming](streaming.md) for the player-visible path and [Formats and preparation](formats-and-preparation.md) for the transformations themselves.

## Source map

| Boundary | Start in the source | What that code owns |
| --- | --- | --- |
| Request, admission, and status | `crates/larp-hle/src/modules/dstorage.rs`: `enqueue_request`, `Lanes::submit`, `Lanes::start`, `finish_landing`, `Lane::flush` | Destination classification, resource holds, in-flight staging, storage results, and the next status marker. |
| Reuse of ordinary destinations | `crates/larp-hle/src/modules/dstorage/destinations.rs`: `Destinations`; `dstorage.rs`: `destination_in_flight`, `close_lane` | Range overlap until every overlapping request has landed or been cancelled. |
| Decode and local result reuse | `dstorage.rs`: `execute`, `unpacked_source`, `unpack`, `into_destination`; `dstorage/store.rs`: `wanted` | Source reads, decompression or cache hit, and writing bytes to the classified destination. The cache is not a GPU residency index. |
| Handle and change | `crates/larp-gpu/src/mips.rs`: `read_into`, `issued`, `landed`, `advance`, `complete`, `exchange` | Buffer ownership, coverage, subresource layout, order of changes for one handle, and queued upload, copy, and show operations. |
| Texture queue and publication | `crates/larp-gpu/src/texevents.rs`: `take`, `handle_shows`, `handle_sent`, `hold`, `lingered`; `texdrain.rs`: `plan` | Placed-view uploads, the order in which mip changes become visible, and the holds that protect older readers. |
| GPU order and retirement | `crates/larp-gpu/src/host.rs`: `texture_send`, `mips_send_within`, `sends_signal`, `compute_lists`, `retire_unique_upload_buffers`; `host/front.rs`: `Front` | Recording and ordering GPU work, forwarding fence dependencies to other queues, and holding resources beyond the CPU-side drain. |

## Storage: a status marks a queue prefix

At enqueue, the request takes a reference to its file and classifies its destination. A request fully inside a managed mip buffer holds that buffer until landing, even if the handle is released in the meantime. A request that names a handle as memory or crosses a managed buffer boundary is refused. Ordinary destination ranges go in the overlap index; duplicate or overlapping requests keep separate holds. Queue closure drops work that has not started, waits for running writes, and reports dropped managed destinations as failed landings. Pending status entries discarded during close are not published as successful.

Submitting a batch moves its reads and status markers to the lane in sequence order. A full command queue can submit automatically. Workers share a scheduler, take the head read from each eligible lane, and charge bytes for the file bounce buffer and any simultaneously held intermediate decode buffer. A bounded bypass lets a smaller request from another lane start while the selected request waits for staging space. An oversized request can start with no staging already charged. This budget is not the size of the mip-buffer pool, GPU upload heap, or physical RAM commitment.

`execute` reads a file or memory source, uses plain copy, zlib, or BCPack as requested, and writes the result. Plain file reads use scratch before the copy into title memory. The ordinary title-memory path notifies the memory layer after writing, including a failed fill that may have partially written. A managed destination instead uses the buffer already held by the request. An eligible cached file decode goes through the same destination write; a cache hit does not create a shortcut around landing.

`finish_landing` calls the managed-buffer completion handler **before** `Lanes::finish` removes the running request and can publish its status. A deferred landing still counts as running for that purpose. `Lane::flush` checks earlier queued and running sequence numbers, then publishes the first failure in queue order since the preceding marker, or success. Group membership follows the next status marker even across separate calls to Submit. A read after a marker does not delay that marker just because it ran first. In `dstorage/stream_waits.rs`, `Entry::signal` publishes the result with a release store and `poll` reads it with an acquire load. The optional poll-generation counter identifies reuse of a status entry for diagnostics; it is not a mip handle generation or a GPU fence.

## Mip completion: coverage is not validity

A whole load gets a new handle; an in-place residency change keeps its handle while the available level range changes. The registry index and generation together identify the live handle. The change has its own ID and a pending-buffer count. `mips::read_into` creates a transient destination for an offset in that change; `issued` says the producer has asked for all its reads, not that any have completed.

`mips::landed` merges request ranges into a union. Two overlapping responses do not cover the same bytes twice. The union closes at first full coverage. Failure recorded before that point suppresses the buffer upload. An overlapping callback after that buffer record is gone does not retroactively revoke the upload; request status still belongs to the storage queue. On the successful path, detiling happens outside the mip-table lock. It selects only complete level/slice pieces that the read contains, converts tiled bytes into host upload footprints, and rebases title levels to the destination's subresource indices. Partial thick, volume, and multisampled images are not handled by the partial-slice path. The code revalidates the handle on reentry, queues the upload, and accounts for that buffer's completion.

`advance` only pops an issued, zero-open-buffer change at the front of the handle's change queue. A later change whose reads landed first still cannot jump this boundary. `complete` queues GPU copies of unchanged levels from the previous host texture, then a show operation. Failed or missing pieces do not necessarily stop the change from advancing; an incomplete texture is not eligible for the kept-texture store. A valid kept texture can supply a change without new storage reads, but a kept hit is not a GPU completion receipt; an unsent hosted texture still has to be ordered. Releasing a handle invalidates its generation without making a still-held request buffer or an older GPU texture available for immediate reuse.

## Before the draw: drain, order, and publish

- **Take the right operations.** `Host::texture_send` drains managed mip operations before placed-view texture events. It handles due descriptor remakes and released slots afterwards. `texdrain::plan` tracks textures read or written and the handle an operation shows. An urgent first upload takes its prerequisites with it. When one operation waits, later operations that depend on it wait too; independent eligible work can proceed. Deferred operations return ahead of newly arrived work, in their original relative order.
- **Order the GPU work.** `mips_send_within` records upload footprints and texture-to-texture copies with the necessary copy-source or copy-destination transitions and restores each texture to its resting state. The graphics queue runs the copy list ahead of the consuming work. The optional submission prelude can carry the copy lists instead of issuing a separate call; it does not change their order. A consumer on another queue needs the relevant fence ordering rather than the graphics queue's local ordering alone. `sends_signal` and `compute_lists` carry the graphics-side dependency to later compute work.
- **Publish the correct view.** `exchange` installs the pending registry change and the operations under the mip-operation queue lock. If the handle already shows an older texture, a replacement that has not been drained waits behind that entry; a first texture has no old entry and makes its copies urgent. Once the drain assigns graphics order, `handle_sent` can promote the pending entry and remake affected descriptors. A dedicated copy list is already queued at this point; with the prelude, copies are recorded for submission ahead of the consumers. The loaded-handle readback notification waits until the prelude reaches the queue, not merely until registry promotion. `hold` can retain the old binding until earlier readers can no longer see the slot changed before the replacement's copy. `Hosted::ready` and `set_sent` describe the drain/order state, not completion of the copy or validity of every level.
- **Retire separately.** A released registry entry can leave a slot lingering on its old texture. The linger path checks the finished submission, a frame-age grace period, and current slot holds; it rechecks the binding before making the slot null. Upload buffers used by the mip batch follow the submission's retirement path, not the status queue. The retirement batch deduplicates references to the same buffer, which can back several uploads.

Placed-view events are not managed mip replacements: the source is title-owned memory and a matching address and description can still mean a real refill. For a release while a placed texture is being prepared, start at `texevents::drop_for_release` and `settle_reading`. A placed-upload reservation belongs to the queue epoch in which it was charged; an old cancellation cannot subtract bytes from a newer epoch after a drain reset. Do not equate that accounting epoch with a storage status marker, a mip change, or a fence value.

## Debug one stale level

First tie the read and status marker to the same handle generation, change, and level/slice. Check whether it was a kept hit, a completed upload, or a failed or missing piece. Next identify the actual drain that took that operation, the order or fence seen by the consuming queue, and the descriptor bound by the draw. If the descriptor deliberately retained the old texture while the copy or readers were outstanding, that is expected. If the correct new texture and subresource were bound after the copy and the picture is still stale, inspect the decoded or detiled contents before changing synchronization. If any link cannot be identified, stop at that boundary rather than treating an aggregate counter as proof.

For example, one queue can enqueue a read for a new level, then a status marker, then a read for another texture. The second texture's read can land first. The marker must still wait for the first read's managed landing. At the marker the upload may be queued but not executed, so a descriptor may correctly still show the old texture. A later draw may use the new one once the drain has ordered the copy and the descriptor hold is satisfied. Those observations are compatible; they are not contradictory completions.

## Existing validation seams

These are exact tests in the pinned source, not a report of test execution for this chapter.

| Code | Test | Boundary it exercises |
| --- | --- | --- |
| `dstorage.rs` | `repeated_submit_preserves_status_boundaries_and_releases_status_ownership` | Repeated Submit calls preserve status boundaries and their references. |
| `dstorage.rs` | `deferred_landing_keeps_mip_status_pending_until_completion` | A managed read remains pending until its deferred landing completes. |
| `dstorage.rs` | `cancelling_a_queue_leaves_an_overlapping_running_read_protected` | Cancelling queued work does not unprotect a running overlapping write. |
| `dstorage/destinations.rs` | `a_block_is_reusable_only_after_its_last_overlapping_read_lands_or_is_cancelled` | The overlap index releases only the completed or cancelled range. |
| `dstorage/store.rs` | `corrupt_record_evicted_without_affecting_other_keys` | A bad cached result does not invalidate unrelated entries. |
| `mips.rs` | `cover_inserts_sparse_ranges_and_merges_exact_touch`; `partial_array_reads_select_only_intersecting_slices_and_rebase_levels` | Coverage union and partial array footprint selection, separately. |
| `mips.rs` | `late_storage_enqueue_still_pins_the_buffer_after_issue_and_release`; `a_moved_texture_is_read_from_its_old_one_until_its_copy_is_sent` | Request-buffer lifetime and the distinction between an old visible texture and a pending copy. |
| `texdrain.rs` | `what_is_urgent_goes_with_all_it_follows_from`; `over_the_drains_no_dependent_ops_change_places_and_none_is_lost` | Urgent dependencies are retained and dependent operations keep order across drains. |
| `texevents.rs` | `a_release_across_a_drain_does_not_take_a_newer_reservation` | A release cannot steal a new drain's accounting. |
| `host.rs` | `deduplicates_upload_buffers_and_counts_unique_bytes_once` | Retirement accounting counts each upload buffer once, not once per copy. |

These seams do not replace a matching capture of a real draw and its queues. For that evidence, see [Performance captures](performance-captures.md) and [Frame pacing and hitches](frame-pacing.md).

*Source checked against integration train `ae3fb5bef` on 21 December 2026. No new game run, build, or benchmark was performed for this chapter.*
