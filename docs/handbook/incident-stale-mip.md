# Incident playbook: a stale mip after a successful read

A storage status says that a queue prefix finished. The incident starts when a later draw still looks like it is sampling the previous mip. Diagnose one texture, one expected level, and one affected draw. Do not widen a barrier or change retention policy until you know which boundary failed.

## First three checks

1. **Identify the reader.** Pick the affected draw and shader stage, then the actual view entry in its bound table. Record the title mip, slice and plane you expect it can read. A coarse texture at distance isn't enough. First find out whether the view excludes the level or the shader's LOD selected a different one.
2. **Join the read to the change.** Match the storage queue and status marker to its request, then the managed destination buffer, handle generation, change ID, and byte range. A success with no verified join does not establish that this particular mip arrived.
3. **Join that change to the reader.** Follow the exact upload or kept-level copy to its destination backing and host subresource. Identify the actual send, the consumer's queue order or fence dependency, and the backing and range that its recorded view really names. The current registry entry is not the binding of an earlier draw.

## Stop at the first missing boundary

- **Destination or coverage is missing.** A read can succeed into ordinary memory, or cover only part of the managed buffer. Inspect the union of completed byte ranges, not their summed lengths, and the complete level/slice pieces that became upload footprints. A change can advance despite a failed piece; `issued` is not proof every piece uploaded. Distinguish a kept hit (possibly no new read) and the copies of unchanged levels from the replacement's fresh upload. If the correct piece was never prepared, check offset, row and slice placement against [Formats and preparation](formats-and-preparation.md#verify-detiling-with-a-cpu-fixture). [Streaming internals](streaming-internals.md#mip-completion-coverage-is-not-validity) describes the coverage rules.
- **The copy was queued or recorded, but its order is missing.** A drain can defer dependent operations. Its dedicated copy list can be sent separately, or the graphics prelude can carry its commands to a later send. Neither a recording marker nor `Hosted::ready` proves execution. Establish that the copy precedes the reader on the same physical queue; on a different physical queue, find the dependency covering the copy, whether a wait or already completed fence point. Then check the selected range's layout separately using [Resource transitions](resource-transitions-internals.md#keep-three-boundaries-separate). An earlier draw binding the old texture while the copy or hold is pending can be correct.
- **The order is right, but the draw uses the wrong view.** Resolve the copied title slot or rebuilt table at that draw. Compare its actual backing and view format, most detailed mip, mip count, minimum LOD clamp, slice and plane with the producer's host range. Host mip 0 can correspond to a nonzero title mip. If the draw did not sample that range, a matching readback of the new texture cannot clear the binding or LOD branch. See [Descriptor binding](descriptor-binding-internals.md#start-here-when-a-view-looks-stale). **Black is a decoy:** a null texture view, a draw dropped because its table could not be made, and real black texels are distinct outcomes. Check whether the draw was emitted and what it bound before calling any of them stale bytes.
- **The view is right; check contents and lifetime independently.** Compare expected bytes with an identified GPU readback of that backing and subresource, ordered after the producer. The loaded-handle image helper is not always that readback: it may read the upload buffer before send or the old backing during a pending move. Even a matching GPU readback covers its own copy, range and time, not what the draw sampled. If the issue coincides with release or reuse, separately join the last use of the old backing and slot to the retirement gate. A finished upload does not by itself prove that earlier readers on another queue finished; a release, a hold ending, and eligibility to null or reuse a slot are not interchangeable. Without the matching lifetime evidence, leave the retirement cause undetermined.

## Worked example: correct bytes, wrong mip range

This is synthetic shorthand, not a log format or a measured incident. Both draws run on graphics; one array slice and one plane are shown.

```text
storage lane S / marker 12: success, handle H:g7 change 19, slice 0
coverage: buffer W complete; upload -> B, title mip 1 -> host mip 0
graphics send 81: draw D1 binds A, base title mip 2; replacement still pending
graphics send 82: copy to B mip 0, plus retained levels from A
graphics send 83: draw D2 binds B, base title mip 1; entry requests title mip 2
D2 effective view: host first mip 1 (title mip 2)
readback after send 83: B host mip 0 matches expected title mip 1
```

D1 is not evidence of failure. For D2, the new backing and upload order are correct, but the effective view excludes the level. Compare the table entry's requested first mip with the expected title view before investigating how the table was recorded or remade. Do not change copy order on this evidence. Had D2 used the right view, the next check would be its selected LOD and coordinates, not another read of B alone.

## Source and verification anchors

- Storage: `larp-hle/src/modules/dstorage.rs::finish_landing` and `Lane::flush` separate landing from the status marker. `deferred_landing_keeps_mip_status_pending_until_completion` checks this ordering.
- Coverage and drains: `larp-gpu/src/mips.rs::landed` and `host.rs::mips_send_within`. `partial_array_reads_select_only_intersecting_slices_and_rebase_levels` checks a CPU slice selection and detile case; `texdrain.rs::over_the_drains_no_dependent_ops_change_places_and_none_is_lost` checks ordering in the drain plan, not GPU completion.
- Binding and lifetime: `texevents.rs::handle_sent`, `hold`, `from_level`, `lingered`; `descriptor/host.rs::unmake_shown` rechecks the old binding and holds before nulling. `mips.rs::a_moved_texture_is_read_from_its_old_one_until_its_copy_is_sent` checks that the move's own send clears the old read source, not a completed GPU transfer.

*Source paths are under `crates/`, pinned to train `ae3fb5bef`. No tests, capture, or game run were performed for this playbook.*
