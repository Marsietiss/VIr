# From a title draw to the screen

Take one ordinary frame: a texture streams in, a compute pass reads it, and a draw uses that pass’s output. This example follows the dependency when those operations land on different queues. It is not a fixed sequence for every frame.

```text
Title records → VIr records host lists → CPU submission
                                      → GPU queue execution
                         copy upload → compute pass → graphics draw
                                      → layer output work → DXGI Present → display
```

1. **Record and translate.** With deferred recording active, a **thin list** records command arguments and copies the data the API must read at call time. VIr can hand off chunks while the title is still recording. Helpers translate chunks in order for each list onto VIr's host recording; different lists can be prepared in parallel. Submission waits for the recording or translates it itself if no helper started it. This translates command-list operations, not the shader program. A title wait can split one recording into host portions so commands after the wait cannot run early.
2. **Hand off the lists.** VIr detaches the host lists and the state they still need so the title can reset its own list for later use. With submit-ahead active, a worker processes the queued submissions, signals and waits in order; an inline path also exists. The title’s `ExecuteCommandLists` returning, the worker reaching the host `ExecuteCommandLists` call, and the GPU executing the lists are three different events. A host call can carry multiple closed lists; a single title submission need not map to a single host call.
3. **Order the queues.** In this example the **copy queue** uploads the texture and signals a fence. The **compute queue** waits for the upload before dispatching. The **graphics queue** waits for the compute producer before drawing its output. These are dependencies, not global pauses: unrelated work can still overlap. With native compute routing, an eligible title compute list stays on the compute queue; one that needs graphics-only commands runs as a direct list on the graphics queue with the required ordering preserved. Not every copy uses the copy queue. See [Renderer defaults](renderer-defaults.md).
4. **Reconstruct and prepare output.** Where VIr handles the title's upscaler call, it records reconstruction work before presentation. On the DLSS path, Ray Reconstruction consumes the rendered image, history and eligible guides; if it does not run for that evaluation, the code can fall back to DLSS Super Resolution. These are alternatives at this point, not times to add together. HDR10 output depends on the display capability, swap-chain format and color space. HDR input to reconstruction does not prove HDR10 presentation. See [Image reconstruction and frame generation](image-reconstruction.md).
5. **Present the image.** The title’s present drains queued submission calls where applicable, then VIr prepares the output from the title’s presented image and any overlays. On the normal swapchain path it orders that work before calling DXGI `Present`. A CPU-side drain is not a GPU-idle wait. A title frame marker, the DXGI call returning and the image reaching the display describe different points. Use a display capture with a verified process, swapchain and interval for claims about what was displayed.

## Separate the CPU workers

The title's recording workers produce draw and dispatch lists. VIr's thin-list helpers translate those records into host lists, and the submit relay sends the resulting host work to the selected queue. When the graphics queue looks empty, follow the last completed handoff: title recording, helper translation, or host submit. An idle submitter alone does not tell you which upstream work was missing or whether the GPU was idle.

## A measured example

On 21 December 2026, the **int98 Tracy twin**, at **native resolution with RR off** and a **fixed parked camera with parked cars removed**, showed a 23.01 ms profiled path. The path contributions are means over 262 frames around the median, selected from 2,610 card frames. The report attributed 9.79 ms to compute programs marked on graphics, 7.64 ms to draws, 3.23 ms to layer work (including 2.92 ms in the native-size DLSS preset M), 1.00 ms between lists, and 0.46 ms at list starts. Those groups account for 22.12 ms of the profiled path. The remaining time was not listed in this breakdown. Don’t add DLSS a second time or treat an unlisted gap as GPU idle.

The same int98 configuration scored 21.53 ms without the profiler. Keep that score apart from the profiled path and its component attribution.

| Stage | Source owner |
| --- | --- |
| Translate and split title lists | `crates/larp-gpu/src/list/` and `list.rs` |
| Submit, signal and wait | `queue.rs`, `submitahead.rs`, `queues.rs` |
| Record output work and call Present | `host.rs`; see [Image reconstruction and frame generation](image-reconstruction.md) for mode differences |

### What the list count counts

A separate int99 native RR-off, parked-noon Tracy example on 21 December averaged about **180 host graphics lists per frame** across 200 inspected frames. That graphics-queue breakdown reported about 19 title submissions and 28 host `ExecuteCommandLists` calls per frame: a title submission can produce several host lists, and a host call can send more than one list. The report attributed about 1.05 ms to gaps between lists and 0.47 ms to list starts. Those were instrumented categories, not a removable launch cost: gaps can include dependencies on another queue, and list-start spans can contain work without its own marker. Keep these int99 counts separate from the int98 score above.

For code ownership after the output is prepared, see [Presentation internals](presentation-internals.md). It distinguishes swap-chain acceptance from the title's frame count and external display timing.

## Read one trace without counting work twice

Start from the event that matters: for a late draw, identify the list portion that carried it, the host call and physical queue that took it, then any fence value from its producer. A title list address or a nearby timestamp is not enough: lists are reused and portions can be sent together. If the trace doesn’t identify the recording and the executing submission, leave that link unknown.

Measure elapsed time along the linked path. A CPU wait can cover GPU work already timed elsewhere; CPU workers, queues and adjacent frames can overlap. Don’t add all the zones. A gap without markers is unmeasured, not proof that the GPU was idle.

For source ownership see [Architecture](architecture.md). For comparisons and what can be scored, see [Benchmark methods](benchmarks.md).

*Checked against train `688adb40f` on 21 December 2026.*
