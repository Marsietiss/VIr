# Tracing internals

A blank stretch in a GPU trace does not say that the card was idle. A long zone with a shader name does not say that only that shader ran. To change the instrumentation or diagnose a late submission, follow the marker from recording to the queue that executed it and the readback that made it visible.

## Follow a draw through the trace

Take a graphics list that records draws into target set A, followed by target set B with no intervening marks. The example uses Tracy-only target grouping; card-time sums instead group these draws by pipeline, so two target sets with one PSO need not produce two marks. This is a walkthrough, not a measured frame.

1. **Name the recording boundary.** The draw path in `draw.rs` calls `cardzones::mark`. Graphics can group by target set or by pipeline; compute groups by pipeline. The marker also picks up the recording thread's current title phase, if it has one. A key change writes a timestamp query and stores its name with the list. Repeated draws with the same key do not each acquire a timestamp. Grouping changes the recorded timestamp boundaries, not the work the list was asked to do. Because the bind marks before draw admission, a label alone does not prove a draw executed.
2. **Close the recording.** `cardzones::close_on` writes a final timestamp behind the recorded work, then records a resolve into the list's persistently mapped readback buffer. The CPU has recorded commands, not measured the elapsed GPU time yet. No additional CPU wait is inserted to read these queries; the report uses the existing completion path.
3. **Record when the list is actually sent.** On the ordinary `Host::ecl` path, card-time sums sample the destination queue clock just before the actual `ExecuteCommandLists` call and associates the returned call record with the list identities afterwards. This happens after any join, cut, or wait for the queue's turn. A title submit, deferred send request, and relay thread's name are not substitutes: two lists can share one call, and a different thread can flush a pending group. The call batch belongs to the flight, so recycling a list object in a later flight cannot reuse the earlier association. Separate direct submits, such as a reconstruction side evaluation's compute call, do not all carry this stamp.
4. **Read back and publish.** The flight landing path walks the lists in execution order and selects the queue row from recorded routing, not from an independent GPU queue identity observation. Once the list's work has finished, `cardzones::landed_on` reads the resolved timestamps. With a connected Tracy client and a usable queue clock, it publishes the A interval from its marker to B's marker, and B from its marker to the close. A title phase, when recorded, is a parent interval around its runs of markers, not another charge on top. The timestamp packets can arrive after the intervals they depict.

Each queue's Tracy row uses its D3D12 timestamp frequency to convert ticks to time. The runtime samples the queue clock when it creates the row and resynchronizes it when publishing after the refresh interval. This conversion is separate from the before-call stamp used for the card-time gap report. Do not mix raw ticks across queues or add concurrent row durations to get a frame time. Work between two marks can include clears, barriers, or copies, and time on a queue can include contention with another queue. Neither a pipeline name nor a queue row isolates shader execution.

## Check whether the next list arrived late

With valid card-time sums, use distinct observations on the **same queue**: the previous marked span's end, the sampled stamp of the next actual call, and the next span's start. For example, if those are ticks 100, 112 and 120, respectively, the report can split the 20-tick gap into 12 ticks before the next recorded send and eight after it. If the next call was stamped at or before 100, the observed gap is after the call. If both lists came from the same call, the gap is inside one call, not evidence that the CPU sent the second list late.

The split is an attribution of a **marked gap**, not a measurement of idle hardware or of removable CPU time. Card-time gap probes can use a timestamp after the first query resolve, whereas the Tracy child interval ends at the close mark. Unmeasured work may still intervene. The wait mask records which tracked waits the sender put ahead of the work, not how long each wait blocked. If the call record is missing, the same list was sent twice in one flight and cannot be associated uniquely, or the clock sample is missing or later than the next span's start, the attribution is unknown. A zero sample is not zero submit delay.

## Tell missing labels from missing work

| What is missing? | What to check first |
| --- | --- |
| No card row at all | Check that this executable includes the Tracy client, GPU timestamps were allowed, and the marks were collected with card-time sums active or Tracy connected. Tracy export still needs a connection when the completed timestamps are published. A failed clock query or GPU context creation can also leave no row. This producer has graphics and compute rows, not coverage of every queue. |
| A phase name, but there are draw or compute intervals | The parent name comes from thread-local state at the mark. Inspect the thread that actually recorded the host commands. A title hook's scope name need not follow deferred commands onto another worker. Ordinary intervals can still be present without that wrapper. |
| A kind of work after several named spans on one list | Check the marker limit and grouping. Work after the cap is absorbed into the last interval, and repeated work of one kind can share a marker. A missing label is not a zero invocation count. |
| A frame or list at the capture boundary | Look for a complete recording, a successful resolve, and flight landing while connected. Some submission paths explicitly leave timing data unread; an [omitted title list](command-lists-internals.md#when-a-recording-does-not-become-a-host-send) also drops its GPU marks while CPU preparation and retirement can still appear. An incomplete interval is unknown, not a sample to treat as zero. |

An application name, Tracy frame marker, card-time frame index, or familiar timing pattern cannot identify a Windows swap chain. The Tracy frame marker is at the title-facing Present boundary; it is not confirmation that the swap chain accepted or displayed a frame. When joining to display evidence, match the process instance, swap chain, and capture interval independently and check that displayed events were captured. The existing report reader does not establish those identities for you. The graphics layer: the present's copy mark also does not time the final staging-to-backbuffer copy on the separate presentation queue; see [Presentation completion boundaries](presentation-internals.md#which-completion-has-actually-happened). See [Inspect a performance capture](performance-captures.md) for using the readers and [Benchmark methods](benchmarks.md#before-sharing-a-score) for evidence requirements.

## Source map and focused checks

| Boundary | Code owner |
| --- | --- |
| Draw label, mark, scope, close | `crates/larp-gpu/src/draw.rs` and `crates/larp-gpu/src/cardzones.rs` (`mark`, `close_on`). |
| Actual call stamp and flight ownership | `crates/larp-gpu/src/host.rs` (`ecl`, `Flight`) and `cardzones.rs` (`Sending`, `Calls`). See [Submission internals](submission-internals.md) for ordering and retirement. |
| Queue clock, readback, publication | `host.rs` (`queue_clock`, `queue_timestamp`, flight landing); `cardzones.rs` (`landed_on`, `row`); `crates/larp-tracy/src/lib.rs` (`CardRow`). |
| Frame-marker boundary and gap classification | `crates/larp-gpu/src/queue.rs` (`present`); `cardzones.rs` (`Span::arrival`, `collect_gaps`). |

Start with `readiness_uses_the_actual_call_for_joins_cuts_and_reused_lists`: its fixtures share an actual call across two lists, distinguish a later call, refuse a missing or ambiguous association, and allow the same list identity in another flight. `readiness_excludes_every_wait_mask_from_both_no_wait_buckets` protects the unmasked subset. Both are logic tests; neither establishes that a marker was recorded, that a driver supplied a usable clock, or that a title stalled.

*Source checked against train `ae3fb5bef` on 21 December 2026. No tests or captures were run for this page.*
