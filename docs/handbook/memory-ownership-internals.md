# Memory ownership internals

A title address answers **where** a caller looks. It does not answer which allocation is live, whose bytes are current, or when the host can reclaim storage. The renderer answers those questions at different boundaries. This chapter follows those boundaries; [Host RAM](host-ram.md) and [VRAM residency](vram-residency.md) explain what to measure on either side.

## Four identities to keep separate

| Identity | Where it is checked | What it establishes |
| --- | --- | --- |
| Mapped page | `xmem::mapped_pages`, `regions::pool_pages`, `poolheap` | A 64 KiB title virtual page is backed by a page in a particular live section. Two addresses can resolve to the same section and page index. This is a snapshot of live mappings, not a persistent ID. |
| Allocation and fill | `pieces`, `pager` | A piece has a base and allocation ID. A new allocation can reuse a base; a refill can change bytes without changing the allocation. A GPU write can make the CPU bytes obsolete even if both the base and allocation ID still match. |
| Cached texture view | `texture`, `host` | The view has its own layout and lifetime. Cache release generation prevents stale publication; source object identity and write epoch tell a recording list whether its last alias copy is still current. They are separate checks. |
| Submission | `host`, `host/retirebuckets` | A resource can lose its logical name before already-recorded GPU work finishes. Submission registration and completion determine when that work no longer holds the resource. |

The historical ARCH design grouped direct shared backing (ARCH-1), selective refresh (ARCH-2 and ARCH-5), versioned backing (ARCH-3), semantic ownership (ARCH-4), and common correctness rules (ARCH-6). Those names describe design goals, not a switch-to-receiver map. Start from the resource’s actual path below. There is no single generation counter that covers all four identities, and some correct paths still copy.

## Mapping, placement, and CPU refresh

The physical-memory map stores virtual views over a live section and page offset. The pool allocator uses that mapping to decide whether **host placed resources may overlap**. It packs by host size and alignment and permits overlap only when the relevant title members share mapped backing. It does not reproduce the title page layout byte for byte: a title resource can span noncontiguous pages, whereas a placed D3D12 resource uses a host heap range. Heap-tier restrictions also affect which resources can share a heap. If the mapping snapshot is busy or placement is unsupported, the pool cannot infer that the ranges are disjoint or overlapping; the eligible path uses a compatible placement or falls back to a separate allocation. Mapping discovery is nonblocking here because waiting under renderer locks can deadlock a mapper waiting for readers.

On the ordinary mirrored path, CPU title memory supplies the bytes for refresh. Write tracking can narrow refresh to stale ranges, but an unproven range needs conservative treatment. A deferred refresh must not overwrite ranges with pending GPU shader writes. The shadow's `owned`/held classification is a routing rule, not a declaration that all those bytes are GPU truth: fed heaps and buffer-object backings also use producer-specific feeds or lock-close handling instead of the ordinary refresh walk. Start at `shadow.rs` to see which path was selected, then follow the relevant producer.

For a deferred piece read, `PieceRead` holds the piece-state lock during the source access, checks the allocation ID, and bounds the read to the **used payload**, not the aligned capacity. Pager reuse invalidates overlapping pieces before giving the range to a new owner. Do not acquire or wait on the pager mapping lock inside that protected read: it reverses the mapping-to-piece order. A deferred rectangle with a stale source substitutes zeroes rather than reading the new occupant’s bytes. That fallback belongs to that path, not to all CPU reads. In particular, a valid lease is not proof of fresh CPU contents after a GPU write.

## One lifetime: a GPU-copied alias view

1. **Find a compatible view.** The copy-through path matches the source and view layout, including mip/layer structure and footprints. An equal number of subresources is not sufficient. It checks the cache release generation across view construction so a concurrent release cannot reinsert an obsolete entry. If a valid competing cache insertion exists it may be reused; otherwise a local view whose insertion lost the generation check can still serve the recording that owns it without becoming a cached entry.
2. **Check content freshness on the recording list.** A named view tracks the source object and its last copied write epoch. A write-capable use or a transition marked as writing advances the relevant epoch; an intervening read does not undo it. On first use in a new list, or when the relevant identity or epoch differs, the list records the copy. It records that copy before marking the view current. An unrecordable copy does not prove that the existing backing is current.
3. **Record and pin the work.** This path uses two GPU copies: source texture to device-local scratch, then scratch to the destination view, with the required resource transitions. The CPU records commands and holds references rather than copying the texture payload. The list pins the source, destination and scratch. This is **GPU-only copying**, not zero-copy; it is not the same path as overlapping heap placement.
4. **Remove the name, then retire storage.** Releasing the texture removes its lookup, advances the cache release generation and sends the held object to retirement. A replaced pool layout likewise survives until its placed resources and remaining descriptor references are gone. Do not equate release, queue submission, or driver return with completed GPU use.

The host retirement gate covers the gap between a submitter entering registration and advancing the started-submission counter. The idle drop requires both that no registration can race it and that started work is accounted as finished. On the deferred path, the host waits for the relevant contiguous registrations to settle, ties the resource to completion, and rechecks under the retirement lock. Otherwise one race drops a still-needed object and the opposite race queues an object after its completion already passed. The release-only reaper moves storage drops off the completion path; it does not replace completion actions such as publishing a readback. See [Submission internals](submission-internals.md) for the queue side.

## Explicit GPU-to-CPU publication

A texture copyback uses a host readback buffer and gives the CPU reader access to that buffer. It does **not** make the original CPU title texture bytes current. The read path returns the latest available result without waiting for a newer producer.

Buffer readback is a different path. Explicitly marked regions are copied behind the producer and carry a reference to the original backing. On completion the landing code checks that backing's live state under the same object lock used by release. If that object was released and another was allocated at the same address, the old completion must not write to the new allocation. A failed mapping likewise publishes nothing. A successful landing uses the renderer's own-write path so write tracking does not classify it as a new CPU edit. On the supported lock-close path, a separate check detects real CPU changes since the last publication and can schedule an upload into the next submission; it abandons an unstable comparison if publication races it. This is explicit ownership transfer, not automatic CPU/GPU coherence.

## Where to start reviewing

Paths are repository-relative; line ranges are tied to the source revision below.

| Question | Source |
| --- | --- |
| Why did two addresses share, or why did a pool fail to place? | `crates/larp-hle/src/modules/xmem.rs:1374–1402`, `crates/larp-gpu/src/regions.rs:1215–1238`, `crates/larp-gpu/src/poolheap.rs:13–71,524–639` |
| Which CPU refresh, producer feed, or piece lease applied? | `crates/larp-gpu/src/shadow.rs:2492–2563,3530–3695`, `crates/larp-gpu/src/wcheap.rs:209–239`, `crates/larp-gpu/src/pieces.rs:1512–1591`, `crates/larp-gpu/src/pager.rs:15–40` |
| Is the alias view current, and can it still be published? | `crates/larp-gpu/src/texture.rs:198–228,283–354,413–433`, `crates/larp-gpu/src/host.rs:5168–5223,16426–16458` |
| Did the result land, and could a stale completion hit a new allocation? | `crates/larp-gpu/src/copyback.rs:1–42`, `crates/larp-gpu/src/copyback/readbacks.rs:352–377,500–595,662–687` |
| What held the storage after release? | `crates/larp-gpu/src/host.rs:228–321,2027–2078,2372–2414,14929–14970`, `crates/larp-gpu/src/host/retirebuckets.rs:136–200` |

### Existing invariants and regression coverage

| Invariant | Tests to inspect |
| --- | --- |
| Replacing a placement must not discard an old layout with live placements. | `poolheap.rs`: `a_placement_of_the_same_range_replaces_the_layout_before_it`, `a_replaced_layout_stays_until_nothing_is_placed_in_it` |
| Release during construction must not resurrect a cache entry; equal part counts must not conceal incompatible layouts. | `texture.rs`: `release_during_creation_leaves_no_cached_buffer`, `alias_layouts_reject_same_part_count_with_different_mip_layer_split` |
| An intervening read must not hide a write, and a replacement source must not inherit the previous copy's freshness. | `host.rs`: `refreshes_after_source_write_even_if_a_read_intervenes`, `tracks_alias_source_identity_and_write_generation` |
| A deferred piece reader must hold release off through the copy and refuse padded bytes. | `pieces.rs`: `deferred_rect_read_holds_release_lock_through_copy_and_rejects_padding` |
| Retirement must see a submitter even before the started counter moves. | `host.rs`: `execute_own_active_guard_concurrent_retire_in_pre_started_window`, `retire_defers_when_submitter_enters_after_zero_registering_observation` |
| CPU comparison during readback must not mistake concurrent publication for a CPU edit. | `copyback/readbacks/tests.rs`: `seqlock_detects_cpu_write_and_rejects_mid_check_landing`, `seqlock_concurrent_land_and_upload_never_produce_false_different`. `readback_write_ranges_on_hardware` exercises the device path separately. |

These are source references, not test results for this revision. A model or race fixture covers its specific contract; it does not demonstrate that a particular gameplay allocation used shared backing, or that reducing copies improved a frame. For the surrounding boundaries see [Renderer objects](renderer-objects.md), [Texture streaming internals](streaming-internals.md), and [Frame walk](frame-walk.md).

*Source reference checked against train `ae3fb5bef` on 21 December 2026.*
