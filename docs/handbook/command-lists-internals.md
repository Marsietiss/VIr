# Command-list recording and handoff

When a draw uses the wrong state, or runs on the wrong side of a wait, find which object owns that part of the recording. A title command list, its pending translation, a closed host list, and a submitted **flight** are different objects with different lifetimes. This chapter follows a single recording through those boundaries. See [From a title draw to the screen](frame-walk.md) for how they fit into a frame.

## Source map

File paths in this table are under `crates/larp-gpu/src/`.

| Boundary | Start in | Look for |
| --- | --- | --- |
| Title call to deferred recording | `list/thin.rs` | `Front::begin`, `put_with`, `hand_over_now`, and `Recording::wait` |
| Recording to host portions | `list.rs`, `draw.rs` | `cut_with`, `end_at_write_with`, and draw-state replay |
| Closed portions to an ordered submission | `list.rs`, `queue.rs` | `detach`, `detach_parts`, `submit_cut`, and the `Held` queue |
| Submit relay to physical queue | `submitahead.rs`, `queue.rs`, `queues.rs` | `Ahead::take`, `Ahead::run`, and host queue routing |
| Sent work to reusable resources | `host.rs`, `list.rs` | `Host::execute_late`, `Flight`, and list recycling |

## Walk through a recording with a wait

Consider a title graphics list that resets, sets a viewport, records draw A, waits for a value from a producer, records draw B, and closes. This is an example of a dependency, not a prescribed ordering for every frame.

1. **Capture call-time data.** With thin recording active, `list_reset` starts a new `Recording`; `viewports` writes the count and copies the viewport array into the stream through `put_with`. The helper later calls `state::viewports` with the stored data. The viewport descriptor can change on the caller's side without changing the recorded call. That is not a snapshot of all GPU memory: resources and shader-visible data still follow their own visibility and lifetime rules.
2. **Handoff is per recording.** `hand_over_now` queues a chunk and schedules the recording if nobody is handling it. The translator takes chunks from the front and uses the same backing recording for their state. More than one list can translate concurrently; chunks of one list cannot exchange places. `Close` normally writes the close operation and hands off the tail. A submitted list must finish replay before its host portion can be sent. A caller waiting for it can claim queued translation work itself; if another worker owns it, it waits rather than replaying the same chunk twice.
3. **Put the wait before B.** The recorded value-wait method replays into `list.rs::wait_for` and then `cut_with`. With A already recorded, the normal path closes that portion and opens a new one with the wait at its front. It replays the title's current draw state on the new host list and transfers any open queries. The second portion must not depend on host bindings accidentally surviving on a different native list. If the current portion has no recorded work, the wait can join its existing front gate without another split.
4. **Send or hold each portion.** `queue.rs::execute` resolves thin lists to completed backing recordings. `detach_parts` groups closed portions in order, starting a new group at a wait; a following portion without a wait can join the preceding group. On a queue with nothing already held, the prefix before the first wait can go ahead. The held queue checks the gate before sending B. A CPU-visible match needs no extra queue wait; a recognized in-flight match can allow B to be sent before the value is CPU-visible, using same-queue order or an exact cross-queue wait. If overlap is uncertain, it settles and checks again. A memory-value gate is not a global GPU-idle wait. A producer's recognized bottom-of-pipe write can end its own host list so that B need not wait for unrelated commands following that write.

Two fallbacks matter when reading this path. An operation that records outside the thin stream, such as an upscaler call, uses `for_external` to hand over and finish the earlier recorded chunks before adding its own work. That preserves order without requiring the whole title recording to close. If `cut_with` cannot get a new host list, it instead puts the wait at the start of the unsplit portion and logs the fallback. It must not let B run early, but A no longer has the normal opportunity to run separately. Treat that trace as the fallback, not as evidence about the usual split path.

## Track what may be reused

- **Title list and pending recording:** Reset starts a new recording. In thin mode the previous unsubmitted recording can be abandoned, but work already detached from it is owned elsewhere. A reused title list identity is not proof that two events refer to the same recording.
- **Detached work:** `detach` and `detach_parts` take the closed host lists away from the title object. The recording's upload memory and draw state, including dynamic descriptor-table ownership, travel with its last portion. Earlier portions may use those resources, so do not free them when only the first portion completes. Submit-ahead changes who sends the detached work, not where that ownership belongs. A repeated list name is not necessarily a second independent list: on the wait-split path a repeated entry can run again only if it has no wait and still belongs to the group being filled.
- **GPU flight:** `Host::execute_late` keeps detached work in a `Flight` with its logical fence owner, fence value, and execution order. This does not identify the physical queue used by each list. Translation complete, sent to the queue, fence complete, and reclaimed are different milestones. Reuse depends on settling the work, not on the title's submission call returning. Direct and compute list pools stay separate because their allocators are not interchangeable.

Queue choice is another independent boundary. When native compute routing rejects a whole recording that has not already recorded external host work, `list/thin.rs` can replay it on a direct list. A list already used for early ray-build recording takes a compute-compatible follow-on path instead of replaying external work. A compute label on the title submission is not proof that the physical compute queue executed it. See [Renderer objects](renderer-objects.md#device-and-queues) for the device and queue distinctions, and [Submission internals](submission-internals.md#find-the-owner-of-the-work) for the fence that owns mixed-queue work.

## When a recording does not become a host send

When enabled, the ordinary untouched-list shortcut applies only when the deferred-work check reports nothing queued and the other guards hold. On train **`2ef129bba`**, the separate `LARP_EMPTY_LIST_SKIP` diagnostic can also recognize a title list whose deferred steps ran but left no card commands. The list records work, barrier, and query bits at recording sites and clears them on reset; title entry points can mark conservatively before the resulting command is known. Timing markers are not card work. A named texture, barrier, query activity, or PIX capture still prevents this omission. The omitted list's own timing data is discarded, but the list stays with the allocator runs until normal reuse. A separately prepared prelude is not omitted by this check.

Unset is off; `count` reports the census without changing sends, `1` omits eligible lists, and `alt` alternates the skip in measured phases. The census field labelled `sent` counts title lists judged at this branch, including the `left out` subset. It excludes earlier released or untouched shortcuts and does not count native queue calls or measure frame time. `emptylists.rs::judge_counts_and_leaves_out_only_lists_with_nothing` and `host.rs::empty_seen_says_what_was_recorded_and_clear_forgets` are source checks to start from. Neither this switch nor the census is the CPU-side empty-flight write-index optimization.


## Validate one boundary at a time

Choose a fixture with observable work on both sides of the wait. Before the producer satisfies it, check that A can complete and B has not written its output. Then check that B runs once with the expected bindings, viewport and query behavior. Exercise an untouched portion, an ordinary split, and any fallback your change touches. For a lifetime change, reset the title list while its old work is still in flight and verify that the old resources are not reused early. Test the direct fallback separately from the native path if queue routing changed.

Existing test sources give useful starting points: `list/thin.rs` contains `a_lists_calls_are_translated_in_order_across_chunks_and_threads` and a planted reorder test; `list/wait_tests.rs` checks masked value waits; its ignored GPU fixture `wait32_mask_on_guest_queues` uses enhanced barriers, late submission, and two queues. A blocked producer lets it distinguish a submitted consumer from one that has actually produced its output; `list.rs` covers restoring open PIX scopes across a cut. A source test name is not a receipt that it ran. In an existing trace, match the recording, the split, the actual host queue and its completion evidence before attributing a delay or declaring the path exercised. See [Inspect a performance capture](performance-captures.md) for interpreting capture intervals.

*Checked against train `ae3fb5bef` on 21 December 2026 for recording, split, routing fallback and ownership behavior. No runtime test or performance measurement is claimed.*
