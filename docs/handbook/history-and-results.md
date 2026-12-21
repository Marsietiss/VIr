# History and results

The target is **60 FPS (16.67 ms per frame) at native 3440 × 1440 with frame generation off**, with stable pacing. These are selected measurements, not release claims or evidence that the target has been reached. A parked sample isolates one scene; a full drive includes streaming and changing scenery. Keep those series separate, and record render scale, output size and Ray Reconstruction (RR) state before comparing. See [Benchmark methods](benchmarks.md) and [Renderer defaults](renderer-defaults.md).

## Road runs

These runs were configured for 3440 × 1440 output, frame generation off and RR on. The daily arm requested a half-size render on each axis (DLSS Performance); the native arms requested a full-size render. None of the three left a PresentMon file, so these rows report logged game-frame timing, not measured display cadence.

| Date | Executable | Render mode and scene | Result |
| --- | --- | --- | --- |
| 20 Dec 2026 | `int76` | Daily, 0.5× per axis; 195-second road run | 17.6 ms average of five-second medians, 25 ms average of five-second p99s (39 windows); clean exit |
| 20 Dec 2026 | `int76` | Native; separate 195-second road run | 29.3 ms average of five-second medians, 33 ms average of five-second p99s (39 windows); clean exit |
| 21 Dec 2026 | `int98` | Native; 200-second full road at noon, streaming/renderer test stack | 27.94 ms mean, 32.14 ms average of the block p99 values; clean exit |

Do not treat the `int76` averages of window medians and the `int98` mean as one improvement series. The `int98` block statistic is not a whole-drive p99. Keep capture and warm-cache checks with any new score rather than carrying a historical label forward.

## Parked tests

All rows below were configured for native 3440 × 1440 render and output with frame generation off, and used a stationary camera at noon. The paired `int98` and `int99` rows used the improved fixed scene, which removes the varying lot of parked cars. Their means come from warmed, no-profiler-connected score windows in the Tracy-enabled executable.

| Date | Executable | Mode and scene | Result |
| --- | --- | --- | --- |
| 20 Dec 2026 | `int91` | RR off; DLSS SR preset M, first `r125` launch before the lot fix | Log review reported 23.62 ms across about 164 seconds with all groups in. The control connection dropped before any group comparisons were measured. |
| 20 Dec 2026 | `int91` | RR off; DLSS SR preset M, separate `r125` repeat before the lot fix | 23.82 ms mean across five all-in blocks (23.79–23.87 ms) |
| 21 Dec 2026 | `int98` Tracy twin | RR off; fixed scene, renderer bundle A/B | 22.12 → 21.53 ms mean; an unchanged baseline repeated at 22.04 ms |
| 21 Dec 2026 | `int98` Tracy twin | RR on; separate fixed-scene renderer bundle A/B | 26.59 ms base and 26.08 ms with the bundle requested, both measured without a profiler connected and with zero pipelines built. Qualified observation; see below. |
| 21 Dec 2026 | `int99` Tracy twin | RR off; fixed scene, old-settings request vs default-bundle arm on the same executable (mesh prepass requested off in the bundle arm) | 22.17 → 21.51 ms mean, with zero pipelines built in either scored window; old-settings activation unverified |

The `int91` readings come from separate launches, not a measured improvement or a baseline for subtracting from `int99`. In the earlier scene, parked cars changed between launches. Another GPU test was reported around the RR-on `int98` candidate launch. The receipts do not establish that it overlapped the unprofiled score window, so keep 26.08 ms as context, not a clean gain or a lower bound.

## Tried without a measured win

- **Present Ahead:** In the 20 December `int91` native RR-on parked repeat, both arms used the raised in-flight limit. The queue acted and the title’s present-call wait fell from 1.02 to 0.13 ms, but mean frame time was 28.94 ms off and 29.03 ms on. Moving a wait is not the same as shortening a frame.
- **Proven reads:** On 21 December, `int99` native RR-off fixed-bench windows read 21.56 ms mean at defaults and 21.72 ms with the switch requested. There was no proof line that the path acted, so this is not evidence that the optimization itself costs 0.16 ms. It did not earn a default change.

- **Lane shift and ballast:** On 20 December, the parked `int92` tests configured for native rendering added synthetic compute beside the first graphics lists. A load that took about 2 ms alone added about 1.6 ms with RR on and 1.3 ms with RR off. Both missed the overlap gate. This did not measure moving real lighting. A separate RR-to-compute arm was unverified, and the sky-camera arm was refused.
- **One-record clamp:** The 20 December parked `int84` rotation reported a 32.58 ms off mean and a +0.09 ms mean change across 14 neighboring comparisons (0.06 ms standard error). The terminal receipt identifies the phases but does not confirm that eligible records were clamped. It did not establish a gain.
- **List move:** In the clean 21 December `int99` Tracy twin fixed-bench comparison configured for native rendering with RR off, the second list-move arm recorded 23.39 ms mean against 21.56 ms for its base, both without a profiler connected. The `ACTED` line confirms that at least one eligible compute list was assigned to graphics, not that it executed in the scored window or why the frame was slower. This arm did not earn a default change.

- **Picture-settings ladder:** The 20 December `int93` parked `r138` test was configured for native rendering with RR off. It was stopped on request during its first launch. The partial observations do not rank the options or establish a reproducible speedup; the remaining runs were not completed.

### Attribution that the data cannot support

**PCIe, 20 December, parked `int83`:** The same run gave an adapter-wide estimate of about 204 MB inbound per game frame and a software ledger of about 44 MB of submitted copy-queue payload per frame. They did not share a verified window or accounting scope. Subtracting them does not reveal VIr's other transfers. The run did not establish a per-process transfer rate or a performance gain.

**Draw matches, 20 December, parked `int88`:** The `r104` one-group test reported about 3,500 static-prop matches per game frame under `left out`. The counter was updated during draw preparation, and the one-group cap applied to direct draws, not all indirect records. Neither that count nor the remaining frame-time difference measures time spent on indirect draws.

*Historical entries retain their original executable and workload identities. Archive receipts reviewed on 21 December 2026.*
