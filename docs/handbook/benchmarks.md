# Measuring a performance change

Use the test that answers the question. A parked scene can show whether a switch shortens a steady frame. A drive can expose streaming stalls the parked scene never reaches. A shader comparison can show that one program got faster without changing the frame rate.

| Question | Tool | Example |
| --- | --- | --- |
| Did a launch-time change shorten a steady frame? | `r142.sh`, fixed-scene comparison | Compare queue routing against the matching base and prove that the new queue handled eligible work. |
| Did the change improve pacing or memory in motion? | `r144.sh`, whole-road drive | Check whether a memory change leaves more headroom on the same road without adding long frames. Keep the route-completion receipt. |
| Did a replacement shader get faster without changing the sampled picture? | `r139.sh`, alternating shader forms | Compare the translated and replacement forms in the same scene. Keep candidate-set selections and fallbacks, matched work and pictures, and GPU timing attributed to the exact program. |
| Where did a measured frame-time gain come from? | Tracy twin, the matching instrumented build | Check whether a shorter wait for submission shortened the path to Present. This is diagnostic evidence, not a second FPS score. |
| Which kind of GPU work changed? | Card times, GPU timestamp groups | Check whether a pass became cheaper or ran fewer times. A group timestamp does not isolate a particular program unless the group identifies it. |
| Did both shader forms get the same inputs? | `LARP_PROGRAM_CAPTURE`, bounded capture of selected programs | Use a recorded draw to check whether the intended program and observed inputs reached the offline comparison. Missing data can make the check inconclusive; the capture does not score speed. |
| What limits a range while it runs on the card? | Nsight Graphics GPU Trace, a hardware-counter capture | Inspect a marked range for activity in shader units, caches, or memory. Verify the gameplay window and count the frames in the export, not the number the capture requested. |

These are internal benchmark identifiers, not player launcher commands. For recorded results, see [History and results](history-and-results.md). For sharp spikes, start with [Frame pacing and hitches](frame-pacing.md).

## Read a GPU Trace export

See [Inspect a performance capture](performance-captures.md#read-a-gpu-trace-export) for how to identify the window, count what was exported, and interpret named GPU ranges.

## Read an existing Lighting trace export

See [Read an existing Lighting trace export](performance-captures.md#read-an-existing-lighting-trace-export) for worker attribution and rejected windows.

## Validate one existing PresentMon run

See [Validate one existing PresentMon run](performance-captures.md#validate-one-existing-presentmon-run) for the read-only inputs, report files, and limits of a pass.

## Fix the workload before comparing times

Record the executable hash, effective settings, GPU and driver, internal and output resolutions, frame generation, Ray Reconstruction, and cache state. For a native 60 FPS claim, rendered and output resolution must match, frame generation must be off, and the frame budget is **16.67 ms**. Keep Ray Reconstruction on and off as separate results. The project benchmark uses HDR on at 1,000 nits and ultra reflection quality; these are comparison settings, not requirements for players.

Test the candidate in game first. Use an existing baseline only when its executable and workload match the comparison being made. Don’t rerun an unchanged baseline by habit. A first launch spent compiling pipelines is a warm-up, not a score. If the machine is in use, record the competing load: the run can still provide diagnostic evidence without settling a small performance difference.

### Before sharing a score

Do not report a clean win if any of these checks fail:

- **Warmth:** Identify the cache used by each build and check for pipeline creation in the scored interval. Label cold or compile-inclusive runs separately.
- **Observer:** Score without an attached profiler or detailed diagnostic counters. Name the timing collector and use the same setup for both arms. Use instrumented windows to explain the score, not replace it.
- **Scope:** Verify effective render size, frame generation, Ray Reconstruction, and that the tested path ran. For a drive, confirm route completion. State the timing source and statistic. Keep parked, road, per-program and display results separate, and label any visual trade-off.
- **Pressure and noise:** Record minimum free RAM and remaining commit headroom for both arms. Paging, competing load, insufficient headroom, or a difference within the spread of matched repeats makes the result inconclusive as a clean win.

**Verify scope and reuse.** Adapter-wide traffic divided by the number of game frames is still adapter traffic, not VIr bytes per frame. A PresentMon file matched only by process name or frame-time pattern does not establish which run or swap chain it saw. For display cadence, verify the process instance, swap chain, and matching interval, and confirm the capture recorded displayed frames. A Present-only capture measures Present cadence, not display cadence.

After changing configuration, the same executable and cache directory do not prove a warm run. Check whether each arm's warm manifest was accepted, what was reused during preparation, and whether pipeline work carried into the score. A loaded manifest can reference missing blobs, and a rejected manifest does not mean every cache artifact is cold. See [Three different kinds of reuse](shader-translation.md#three-different-kinds-of-reuse).

## Hold the parked scene, not just the camera

For the supported benchmark build, `LARP_BENCH_NO_TRAFFIC` changes the population requests the title receives in that process:

| Value | Suppressed |
| --- | --- |
| `0` | Nothing; the title’s population behavior is unchanged. |
| `1` | Ambient vehicles and random-cop spawning. |
| `2` | The above, plus ambient pedestrian density. Ordinary parked cars can remain. |
| `3` | The above, plus parked-vehicle density. This is the fixed-scene `r142` setting. |

The old fixed scene kept ordinary parked cars. Their models varied between launches even with the same camera and similar draw counts, changing the depth and material pass costs. Level `3` removes that source of variation from new spawns; it does not prove that the rendered views match. Check the installed getter, population counters, `bench world` lines, and the picture. Do not compare the empty-lot setup with a retained parked-car baseline as if they were the same scene.

The development `larp-bench` controls let the harness hold a camera, pin the in-game clock, and inspect live switches. A camera request is not a receipt: require `holds: true` and a `rendered_seq` that advances between reads. Compare the recorded position and heading, clock and weather, and world counts between blocks. Freezing the clock does not pause traffic, weather effects, or the simulation. Use only a benchmark copy of a save because the title can save the clock, weather, and player position.

For a switch that can change live, record the starting value, the accepted name and effective value, and proof that it was exercised during the block. Verify restoration after comparing. Live changes do not write `settings.ini`; values locked by the launch environment and startup-only options are not valid live arms.

## Steady frames: score first, profile second

For a launch-time switch, `r142` holds the scene and mode fixed. Match the baseline and candidate to the same executable hash within each test pair, and identify the Tracy twin separately. For a comparison of different executables, record both identities and match the workload; that is a different question from flipping one switch in the same executable.

Once the scene and pipelines are warm, the harness measures 20 seconds without a profiler attached, then captures about 60 seconds with Tracy. **Use the first window for the score and the second to explain the change.** Look for an operation, counter or binding that proves the tested path ran. An enabled switch with no eligible work is *not exercised*, not *measured flat*.

After a measurable gain, compare traces to find what the frame is waiting on now. Don’t add times from overlapping CPU workers or GPU queues: two jobs that took 1 ms concurrently did not cost the frame 2 ms.

### Read the `-vs.txt` report from top to bottom

1. **Identity and proof.** Check the base, candidate, mode, and switch list. `ACTED` means the supplied proof text matched; read the actual line and any refusal warnings. `NO PROOF` or `VOID` is not evidence that the change was flat.
2. **Score.** The unprofiled mean, median, and p99 are the measured frame times. Differences are candidate minus base; a negative frame-time difference is faster. Compare the difference with the spread for that same setup.
3. **Instrument cost.** The change between each arm’s unprofiled and connected windows shows how much the capture disturbed it. Don’t add that cost to the score or treat the two windows as independent runs.
4. **Path.** Read the per-link changes before the summary `critical path: before -> after; now limited by …`. The tool walks back from a GPU Present-copy marker through recorded work and inferred waits. It also groups visible list boundaries and programs running on the graphics queue. The largest attributed link is the next place to investigate, not time guaranteed to be removable.

A path report is not a displayed-frame clock or a complete dependency graph. Its queue and wake links can be inferred from timing, and older traces infer queue identities. Copy-queue work has no direct timestamps in this report. Leave an unobserved dependency unknown rather than calling it GPU idle.

## In motion: measure the whole road

`r144` follows a repeatable route at a fixed time of day and records ten-second blocks. Check that the expected route ended normally. Report mean frame time, longest frame, slow-frame counts, lowest free system RAM, and peak process-private and GPU memory. Label the source of frame timing. If a capture is missing frames or cannot be tied to the measured process and interval, don’t use it to claim display pacing.

The drive report’s **mean of block p99s** is not the p99 of every frame on the road. Likewise, cumulative bytes released are not a reduction in peak memory: the allocator can free and remake the same heap. For a memory change, show whether headroom improved **and** whether hitches worsened. A partial road, paging run or unmatched launch can expose a problem; it cannot establish a clean before/after win.

## Shader changes: separate the program from the frame

`r139` keeps a translated shader and its candidate replacement in one process. It compares three things separately:

1. **Frame time.** Alternate forms in short blocks without GPU timestamps. Check candidate selections, fallback counts, and comparable nonempty work in the measured blocks. Selection totals are not exact per-program bind counts or proof that the GPU ran the replacement.
2. **Program time.** Enable GPU timestamps for alternating A/B/B/A holds. Use samples wholly inside each hold and check that both forms handled the same amount of work. A marker covering several programs does not establish one program’s cost.
3. **Picture.** Compare 30 frames per form against the variation between baseline frames. A match supports equivalence in the sampled scene, not across every workload.

If a program gets faster but the unprofiled frame does not, report both results. Per-program card time is not a frame-time prediction. Holding both forms in one process is itself a difference from using only the candidate, so a separate candidate-only comparison can address that confound.

Program captures can contain game data. Keep them out of the repository and out of shared reports. A capture that omits an input the program actually reads cannot prove equivalence; report what was covered instead.

*Checked against train `688adb40f` on 21 December 2026.*
