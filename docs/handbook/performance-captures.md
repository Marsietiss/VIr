# Inspect a performance capture

Start with an existing capture or log from one identified run. Record the executable, workload and actual interval before reading it; a similar filename or matching average is not an identity check. Use this chapter to interpret artifacts, [Benchmark methods](benchmarks.md) to score comparisons, and [Frame pacing and hitches](frame-pacing.md) to trace a delay.

If a trace itself looks incomplete, [Tracing internals](tracing-internals.md) follows marker grouping, actual queue submission, and timestamp readback in the producer.

## Read a GPU Trace export

A successful launch is not a successful capture. The profiler host must have been connected before triggering the trace, and the export must cover the intended in-game scene. A frame-zero capture can help diagnose startup, but it does not describe gameplay. Do not treat instrumented times and plain scores as interchangeable.

Count distinct frames in the export's event data. In one int94 parked RR-off analysis, dividing five to six exported frames of ranges by the three requested frames inflated the counts and timings. The corrected report used the exported frame count instead. Low shader-unit utilization inside a range does not identify an idle queue. Check queue activity and explicit waits separately.

A name identifies a measured interval, not necessarily one shader's isolated cost. A range can include barriers, clears or copies between its two timestamps. A gap with no marks can still contain work. Check which queue and operations the range covered before attributing elapsed time.

## Read an existing Lighting trace export

To inspect Lighting worker timing without running a benchmark, read an existing Tracy per-zone CSV from the matching capture. From the repository root:

```sh
python tools/lighting-queue-trace/analyse.py exported-lighting.csv
```

The reader prints JSON without collecting a trace or writing a report file. Check `attributable_worker_windows` alongside `guest_windows` and `rejected`. Zero attributable windows means the export cannot answer the worker-wait question, not that the wait was zero. Packet initialization happens before publication, so init-to-worker time is not queue-ready delay. This is diagnostic evidence, not a frame-time score.

## Inspect queue timing in an existing log

For a log that already contains recording and submission histograms from `LARP_CARD_TIMES=1`, supply the matching interval: inclusive start and exclusive end. The timestamps below are examples; use the recorded window for your capture.

```sh
python tools/queue-report/queue_timing.py capture/scene.log 2026-01-01T12:00:00Z 2026-01-01T12:02:00Z
```

The JSON distinguishes histogram coverage (`histogram_frames`) from the frame coverage of call durations (`duration_frames`). The final histogram bucket starts 47 ms after Present. Its percentages estimate when recorded calls or submissions happened, not how long the GPU was executing. Call durations can overlap; a field with no duration coverage can be `null`, not zero.

### Was graphics waiting for a submission?

Start with a graphics `between lists` gap and find `card readiness graphics` in the same report. In that report window, `cpu_ms` is the part of a gap before the host sent the next submission. `late_queued_ms` is the remaining part of a late submission's gap, and `on_time_ms` covers gaps where the next submission was already sent. `unknown_ms` means the send timing was not verified.

A gap in `on_time_ms` was not waiting for that host send. Check `the time submissions stood sent and not begun` for a recorded wait category, but stop at **queued delay, cause unverified** unless matching evidence identifies the dependency. These are aggregate times on one queue, not proof of GPU idle or an explanation for a single hitch.

## Validate one existing PresentMon run

Use the matching `scene.summary.json`, `scene.presentmon.csv`, and `scene.log` from one run. The analyzer reads the whole supplied CSV and log; give it bounded files for the intended run, not a multi-run export. `--measure-sec` supplies the recorded requested duration when the summary lacks it. It does not crop either input. From the repository root, use fresh output names because existing reports at those destinations are overwritten:

```sh
python tools/measure/analyze.py --summary capture/scene.summary.json --report review/scene-offline.report.json --summary-md review/scene-offline.summary.md
```

The reader looks for the CSV and log beside the input summary. Exit `0` means the inputs passed the one-run checks, `1` means a recorded title crash or device removal, and `2` means inconclusive evidence. Separately confirm that both the JSON report and the Markdown summary were written. A successful exit does not guarantee both files exist. Read `status`, `flags`, `evidence`, and `source` in the `larp-measure-report@1` JSON.

A pass does not establish a clean A/B result. The parser reads `MsBetweenPresents`, not display cadence, and does not verify the process instance or swap chain. It also retains timing metrics supplied by the summary rather than recomputing all of them. Review both outputs before sharing; reported host hardware describes the machine running the reader.

*Checked against train `ae3fb5bef` on 21 December 2026. Capture examples are historical; no new run is implied.*
