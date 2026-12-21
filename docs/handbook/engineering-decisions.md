# Engineering decisions

These entries record what we kept or left parked, and what would make us change our minds. For measurements and their conditions, use [History and results](history-and-results.md). Don't turn a short decision note into a second scoreboard.

## Narrow a barrier; don't remove a class of barriers

Keep the access, layout and ordering rules between passes. The broad removal experiment was diagnostic; we don't have a matched result that puts a price on those barriers.

There is a smaller rule we can defend. In `barriers/deep.rs`, `refine_textures` can omit an entry for a recognized read-to-read access when the defined layout stays the same and there are no flags. For a different boundary, `barriers_cut_generated_copyback_after_discard_without_moving_fence_marks` in `host/scopes.rs` checks that the host call splits without moving its fence marks. Neither the rule nor the test tells us how much time a barrier costs.

Before trying another cut, name the producer, consumer, range and host queue. For removal, prove there is no required layout, access or ordering edge. For narrowing, show that only the scope you're discarding is redundant. Plant a missing required dependency and make sure the check rejects it. Then measure the candidate with the new path confirmed active. [Resource transitions](resource-transitions-internals.md#keep-three-boundaries-separate) separates the three kinds of boundary.

## Don't batch a dispatch chain just because it looks serial

The tiny-dispatch census found a chain worth inspecting; it didn't identify the shader's job or measure the part of frame time that grouping could remove. Two dispatches binding the same writable buffer might touch different ranges, or the second might read the first's result. The binding alone can't tell you which. [Trace intervals](tracing-internals.md#follow-a-draw-through-the-trace) can also include work beside the dispatch.

Reopen this for one measured chain. For batching, account for group IDs, per-dispatch constants and read/write order. Compare actual outputs and make the batcher decline dependent cases or cases where it cannot account for all views. For a queue move, show the preserved waits and the graphics work it would overlap. A wait that moved to another lane is not time saved.

## Diagnose with a trace; score without it

Use the trace to explain the score, not as the score. The [int98 example](frame-walk.md#a-measured-example) separates the 23.01 ms profiled path from the 21.53 ms mean with the profiler disconnected. The samples aren't the same frames or the same statistic. Don't subtract them to calculate profiler overhead.

If a trace suggests a win, repeat with the same warm workload, effective settings and timing source, with the profiler disconnected and detailed counters off. If activation needs detailed counters, prove it in a separate matched diagnostic run. Compare the scored result with a same-setting control and its normal repeat spread. Keep the trace as an explanation alongside the [score evidence](benchmarks.md#before-sharing-a-score).

## Keep the old view until the replacement is ordered

Successful storage completion isn't permission to publish a mip, and publication isn't permission to retire the old backing. For a managed replacement with an existing valid view, keep that view available to earlier readers. A first upload has no old view; a placed refill is not the same path. Order the new copy before any reader that can sample the replacement; retire the previous backing on its own lifetime boundary.

The existing checks split this up: `deferred_landing_keeps_mip_status_pending_until_completion` covers storage status, `a_moved_texture_is_read_from_its_old_one_until_its_copy_is_sent` covers which texture a reader gets, and `over_the_drains_no_dependent_ops_change_places_and_none_is_lost` covers drain order. None establishes a pacing gain.

Revisit this for a specific handle generation and level. Follow it through storage, the actual ordered upload, and the bound view. Keep an old reader alive in the fixture, and exercise a delayed or failed read. If you can't tell when the new view became legal to sample, don't shorten its wait. See [Streaming internals](streaming-internals.md#before-the-draw-drain-order-and-publish).

*Source checked against train `2ef129bba` on 21 December 2026. Historical observations retain their original executable and workload identities.*
