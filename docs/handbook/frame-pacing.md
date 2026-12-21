# Frame pacing and hitches

Average FPS can stay the same while a game feels less smooth. A hitch is one long frame interval. Find what delayed that frame, then check whether the delay repeats under the same conditions. See [From a title draw to the screen](frame-walk.md) for the threads and queues involved.

## Read the interval, not a sum of the counters

The hitch line measures elapsed time between successive Presents on the title’s host path. It is not a GPU execution duration or display refresh measurement. `LARP_HITCH_LINE_MS` controls the reporting threshold. The default is 50 ms; a lower positive value reports more frames, and `0` turns off the hitch line and its slow-call and submit-thread breakdowns. Larger values do not raise the cutoff above 50 ms. The output is rate-limited, so counting printed lines alone does not count all hitches.

Counters record work or waits when they finish. A wait that started during the previous interval can appear here, and two threads can wait at the same time. **Do not add those durations to the frame interval.** With submit-ahead active, the worker’s elapsed time by cause is distinct from its summed lateness: one stall can delay multiple calls, so their accumulated delay can exceed the frame time. Look at time with at least one call waiting to distinguish one shared stall from independent ones.

**Example hitch line (invented values, shortened and wrapped):**

```text
hitch line: 58.0 ms between presents, frame 100: ... title's wait at present 12.0 ms/1, ...
; the submit thread's time by the clock: waiting for the card 8.0 (one 7.0),
  waiting for flights the card has ended to land 2.0 ...;
  calls waited for it in 9.0 ms of it, all of them together: waiting for the card 24.0
```

58.0 ms is the Present interval. The title's 12.0 ms wait can overlap the submit worker's time. The worker’s wait is attributed as 8.0 ms to the card (largest attributed piece: 7.0 ms) and 2.0 ms to flight retirement. For an in-flight-list wait, the worker waits on the retirement thread. The accounting assigns the time that overlaps that thread’s fence waits to the card and the remainder to retirement. Neither number times one specific fence or measures GPU execution. At least one queued call was waiting for 9.0 ms of worker time. The 24.0 ms sums fence-related delay across all those calls, so overlapping delays count more than once. Do not add these figures to the 58.0 ms.

## Work out what held the frame

| Pattern | What the evidence can establish |
| --- | --- |
| **End-of-frame submit burst** | The title waits at Present while the submit worker handles already queued calls. A worker cannot submit title work it has not received. Separate that timing from layer uploads the worker might have been able to do earlier. |
| **In-flight backlog** | The worker waits for flights to retire. Its accounting splits the wait according to whether the retirement thread was at a GPU fence. Hitting the tracked-list threshold does not identify a particular fence or prove which wait held the frame. |
| **Texture stage or slow host call** | Keep texture-copy recording, texture creation, descriptor updates, and fence waits separate. Int101’s detailed summary can name an instrumented call, its thread, and when it started. Check whether submission or Present depended on that call before attributing a hitch to it. |
| **Host-memory release** | Compare `longest_run_us` with `longest_run_on_core_us`. A large difference tells you the thread spent much of the run off-core, not which thread or lock delayed it. Line up the release, a measured waiter, and the startup or drive phase. Page faults alone do not prove paging or identify a lock holder. |

On the asynchronous path, the relay adds a submission's host lists to its tracked in-flight count before checking the limit. The wait begins at or above 256 tracked host lists by default, and ends when the count falls below the effective limit, not when it reaches zero or the GPU goes idle. Some helper submissions count as one list. This is a threshold checked after admitting work, not a hard maximum or a count of title submissions, frames, or draws. A launch or live setting can change the threshold; the Tracy label `execute_late: the wait under 256 lists` does not change with it.

Earlier native drives showed both late submit bursts and fence-limited frames. Those were observed patterns, not a rule that RR off is CPU-bound or RR on is GPU-bound. Some of the longest upload-related calls were from loading, not the measured road. In the 21 December int100 native RR-on route launch, a long give-back event occurred during startup, overlapped the driver-cache trim, and did not trigger page-fault backoff. That is not a steady-drive hitch or evidence that the backoff fixed it.

### Collect one useful hitch comparison

- **Choose the windows.** Keep one suspect interval and one nearby ordinary interval from the same workload, including the events just before each. Keep loading and the parked tail out of drive results.
- **CPU submit.** In the Tracy twin, follow the title's submission through the worker to Present. If the submit-index diagnostic has a sealed receipt, match the same queue ticket. Separate time waiting to be picked up from work or waits inside the worker. A call returning does not establish GPU execution. Tracy's `frame event wait` is presentation pacing, not a GPU fence wait.
- **GPU queues.** Use card marks to see what ran and when. Name a fence or predecessor only when evidence connects it to the delayed work. A coincident gap is a lead, not proof of idle time. The copy queue is not directly timestamped here and some work is unmarked.
- **Display.** Treat title Presents, the GPU Present-copy marker, and displayed intervals as different events. A divergence helps locate the symptom, but does not establish its cause.
- **Stop.** Don't score a mix of plain, Tracy-connected, hardware-counter, or submit-index windows. If a capture is clipped or unsealed, or a route endpoint or dependency is missing, keep what you can verify and name the first unresolved boundary.

## Tell a switch doing work from a pacing win

| Switch | What it targets | What to verify |
| --- | --- | --- |
| `LARP_TEX_DRAIN_IN_PRELUDE` | Records eligible texture copies on helpers and puts those commands before the graphics submission’s regular work. | Drains actually join the prelude; separate calls and submit-thread recording fall; texture contents and ordering stay correct. |
| `LARP_UPLOAD_PRELUDE` | Folds eligible small buffer uploads into the graphics submission instead of separate copy-queue sends. | Folded calls appear and copy signals or polls fall without increasing dependencies elsewhere. A moved wait is not a removed wait. |
| `LARP_UPLOAD_WHEN_IDLE` | Sends pending layer uploads while the submit-ahead thread has no title calls queued. | Idle uploads occur, the later burst costs less, and newly arriving title calls do not wait longer. Check that the same bytes were not uploaded twice. |
| `LARP_RAM_GIVE_SPREAD` | Gives host pages back in short runs rather than one longer burst. | The longest release and the wait it imposed both fall, while the requested memory is still returned. Keep startup and in-motion evidence separate. |

The three upload switches are default-off experiments on the int101 train. The 21 December native RR-off trial of those switches was void: available host RAM fell to 886 MB while other work was active. It supplies no pacing result. Counters can show that a path ran, but a pacing claim still needs a matched, completed drive, equivalent pictures, and comparable frame-time tails. See [Host RAM and commit](host-ram.md#host-memory-counters) for headroom and [Benchmark methods](benchmarks.md) for the route and timing checks.

## Startup trim and texture compaction in int102

On int102, when NVIDIA driver-cache warm mapping and `LARP_RAM_GIVE_SPREAD` are active, a helper trims cached pages from the process's working set in chunks. It does not delete cache files. In `driver shader cache: startup warm-map`, check the spread marker, bytes removed, longest timed trim run, and total `trim_ms`. Compare with `RAM give-back of this walk` and the load interval, not with road frame time.

Texture compaction used by `LARP_RAM_TEX_HEAP_COMPACT` or `LARP_VRAM_GOV` asks a helper to prepare destination slots. Submission rechecks them before moving textures and can fall back if the helper cannot run. In `streamed textures' heaps emptied whole`, distinguish prepared destinations, unused destinations, and actual moves. Check the longest submission step separately. Positive counters prove work occurred, not that hitches fell.

*These int102 paths were checked at `662087c60` on 21 December 2026; no matched, completed pacing comparison was found.*
