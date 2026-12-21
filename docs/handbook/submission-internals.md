# Submission internals

This reference covers the tracked VIr submission path after recording, from title queue calls to host-list reuse. For scene context and frame measurements, start with the [frame walk](frame-walk.md) and [frame pacing](frame-pacing.md). A **title queue** owns the title's pending commands and waits. A **host queue** executes D3D12 lists. These are different objects, and a title compute submission can use more than one host queue.

## Find the owner of the work

All source paths in this chapter are under `crates/larp-gpu/src/`.

| Boundary | Code owner | What it owns, and what it does not prove |
| --- | --- | --- |
| [Record and detach](command-lists-internals.md#walk-through-a-recording-with-a-wait) | `queue.rs::execute`, `submit_cut`; `list.rs::detach`, `detach_parts` | Resolves the title lists to host lists, takes the host-side state the work still needs, and carries memory-value waits with their cut portions. The title may reset its own list once the host sides are detached. Detachment does not establish a host send. |
| Admit a title call | `submitahead.rs::push_prepared`, `worker`, `wait_all` | Serializes preparation and admission for list calls and queued operations such as Signal and Wait. The worker takes calls in FIFO order across the queues. Completion here means the worker returned from the call; a call can have parked work in a title queue instead of sending it. |
| Hold and resume title work | `queue.rs::Ahead::run`, `drain_held_with`, `wait_now`, `signal_now` | A queue's `Held` entries keep runs, fence waits, memory-value waits, signals and applicable markers in order. A value wait that is met carries its producer's host-fence values into the following run; an unrelated later run cannot jump that entry. |
| Prepare and send to the host | `host.rs::submit`, `submit_locked`, `send_groups`, `send_routed` | Acquires a submission guard before the submission lock, checks earlier flights that may affect the preparation reads, orders required uploads, and sends the lists. Returns completion information with the submission lock still held. Neither a send nor its CPU return by itself establishes that the GPU has executed. |
| Admit and land a flight | `host.rs::late_flight`, `relay_worker`, `relay_land` | Publishes the flight and its pending-write ranges while the caller still owns the submission lock. The relay uses the completed host fences to find a landable prefix and makes title-visible results available in order. An observed fence on a later flight cannot leapfrog an earlier unconfirmed one. |
| Recycle landed host lists | `host.rs::lander`; `list.rs::recycle` | Takes the landed lists from the relay and returns allocator leases, slots and scratch for reuse. The separate `late_helper` checks held title queues after landing. A waiter released by the relay does not have to wait for this recycling or for unrelated object drops. |

## Worked path: a logical compute submission with a direct list

Consider a synthetic title compute submission with one eligible compute list followed by a list that needs graphics commands. Assume the deferred-list feature and native compute routing are active, submit-ahead is on, and no title wait is already holding the queue.

1. `queue.rs::submit_cut` puts an `Ahead` produced by `Ahead::take` into `submitahead`. The detached lists carry their recorded order. `Ahead::run` sees no held work and calls `Host::execute_late` with that order and the **logical compute** queue. If there had been a wait, it would have placed the affected portions behind it instead.
2. `Host::submit` prepares the lists and input dependencies. `send_groups` selects `send_routed` for native compute. `queues.rs::physical` sends the compute list to the host compute queue and the direct list to graphics. A move across queues signals behind the work already sent on the outgoing queue, then queues a wait for that point on the incoming queue.
3. `send_routed` switches back to logical compute before signaling the group's mark or final submission fence. The logical compute fence must therefore cover the direct list as well. If the route changes again, a previous mark is reusable only when it still covers the work that precedes the handoff; continuing on the same queue consumes that saved mark. The code for this is `host.rs::QueueRun::switch`, not the title-facing `Wait` method.
4. `late_flight` records the resulting fence and transfers ownership of the detached lists to the flight. The relay can land it only after that logical fence and the earlier flight prefix are confirmed. If the title follows its submission with a queue Signal, `queue.rs::signal_now` first preserves it behind any held work on that title queue. If flights are pending or settling, the signal can then enter the shared landing order rather than a private queue fence. Landing publishes copy-back before the ordered bottom-of-pipe writes and title fence signals tell readers the results are ready.

```text
logical compute: compute list -> host signal A -> [wait B] -> logical completion fence
host graphics:                   [wait A] -> direct list -> host signal B
```

The example shows producer/consumer order, not a required pattern for every frame. Native routing needs separate host queues and the deferred-list feature. Without it this particular split does not describe the normal send path. Do not infer queue type from the title queue name.

## Distinguish the waits before changing them

| Symptom or path | Predicate to inspect | Do not substitute |
| --- | --- | --- |
| The title stalls before a call enters submit-ahead | `submitahead::push_prepared` takes the admission lock before detaching; `push` waits for room at 64 pending CPU calls. A popped call is no longer pending, but capacity sleepers are notified on worker return, not on pop. | The host's in-flight-list count. It measures lists admitted after sending, not calls waiting to be picked up. |
| Present or queue destruction drains submit-ahead | `wait_all` snapshots the already-pushed ticket and waits until that ticket is done. It does not wait on newly admitted calls and does not guarantee that the GPU is idle. | A GPU fence wait, or proof that a title queue has no held work. |
| A title queue won't release its next run | Check the first held wait and its expected fence value or memory-value predicate before looking at later entries. The late Present path runs the ordinary pass first, then permits the **presenting queue only** to pass unmet waits. | Global forced release, or a new signal that masks which producer failed to make the value visible. |
| Submission waits after a host send | Compare the effective host-list threshold and the relay's tracked list count. This throttle takes work first and waits until the count drops below the threshold, not until it is zero. | The 64-call FIFO limit or an individual GPU fence duration. The shared wait reason can also appear when card-result buffers are low. |
| `LARP_GPU_TIMING` requested or submit worker unavailable | That switch disables the late path and submit-ahead; ordinary synchronous sends settle before reuse. Failure to spawn the submit-ahead worker runs calls inline. | Evidence of native queue routing or successful background submission. An inline call can still use late flights when timing did not disable them. |

## Invariants and focused checks

- **Preserve ownership until the last consumer is done.** A title reset, an accepted work ticket, a host fence, and allocator reuse are separate events. `late_flight` records writes before the submission lock is released; `relay_land` does not reopen a range still declared by another flight. Check `host.rs::landable` and `list.rs::recycle` before shortening a hold.
- **Preserve both ordering namespaces.** A mixed submission must return a logical fence that covers all physical subgroups. The relay must not publish a later write or signal through an unfinished prefix. The special device-removed fence completion value is not a very large successful completion.
- **Do not move blocking cleanup onto the relay.** A caller may hold the submission lock while it waits for a landing. The relay must be able to publish and wake it without taking that lock; list reset, held-queue scans and deferred drops are kept out of the waiter's critical section.

For a narrow change, pick existing checks that exercise the boundary you touched:

| Change | Focused checks to start with |
| --- | --- |
| Admission, lifetime or queue-call drain | `submitahead.rs`: `preparation_reserves_order_before_detaching`, `calls_run_in_order_and_a_drain_waits_for_them`. `queue.rs`: `queued_wait_and_signal_retain_fence_until_drained_or_queue_released`. |
| Physical queue transition or completion mark | `queues.rs`: `native_route_and_graphics_fallback`, `mixed_lists_return_to_the_logical_fence`. `host.rs`: `physical_runs_keep_scopes_and_bridge_observed_marks`. |
| Relay publication or a Present-specific exception | `host.rs`: `landable_stops_at_the_first_pending_flight`, `completed_fence_rejects_only_device_removal`. `list/wait_tests.rs`: `present_x_late_pass_runs_ready_producer_first`, `present_x_keeps_other_fence_waits`. |

For a trace, state which boundary you can actually match: CPU ticket, host send on the physical queue, completed host fence, landing, or displayed frame. A nearby timestamp is not an identity. Use the same executable and interval, and use [Inspect a performance capture](performance-captures.md) for missing or unverified links. These code checks are not a benchmark, and successful progress through one boundary does not show improvement at another.

*Submission path and named checks reviewed against train `ae3fb5bef` on 21 December 2026. No new runtime or test result is claimed.*
