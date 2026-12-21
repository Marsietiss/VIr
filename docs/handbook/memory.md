# Memory and residency

If VIr hitches or runs out of memory, start by finding which kind of pressure tracked the affected interval. RAM and VRAM are not one budget, and a release counter does not tell you how much memory a run saved.

## Is it memory pressure, paging, or GPU residency churn?

Compare the same build, warm cache, render settings, and scene or route. Keep startup and steady gameplay separate. Align memory samples with the slow intervals; a one-second sample cannot explain one frame.

- Low system commit headroom or signs of paging? Start with [Host RAM and commit](host-ram.md#host-memory-counters).
- Local GPU use close to budget or resources repeatedly remade? Start with [VRAM and residency](vram-residency.md#local-and-non-local-memory).

If none of these signals lines up with the slow intervals, leave memory unproven and follow the [hitch path](frame-pacing.md).

## Controls, not presets

Choose the control that matches the suspected cause: [host memory controls](host-ram.md#host-memory-controls) or [VRAM controls](vram-residency.md#vram-controls).

### VRAM governor tiers

See [VRAM governor tiers](vram-residency.md#vram-governor-tiers) for thresholds, eligibility and step timing.

## Where the allocations come from

Separate [host-side holders and pools](host-ram.md#evidence-that-a-host-memory-policy-acted) from [GPU memory owners](vram-residency.md#where-the-allocations-come-from).

## Evidence that an allocation policy acted

Use [host evidence](host-ram.md#evidence-that-a-host-memory-policy-acted) or [GPU evidence](vram-residency.md#evidence-that-an-allocation-policy-acted).

Treat these as **activity counters**, not peak savings or FPS results. Some are cumulative and some cover one report window. The same allocation can be released and remade many times.

## Keep mip visibility ordered

For old or missing mips, follow [the handle, upload and bound view](streaming.md#diagnose-an-old-or-missing-mip). Freeing a cached mip and ordering a replacement for a live mip are separate operations.

## What the first native drive showed

See [the first native governor drive](vram-residency.md#what-the-first-native-drive-showed) for the recorded releases, peak-memory context and comparison limits.

*Checked against train `688adb40f` on 21 December 2026; notes on the newer governor and memory controls are pinned in their owning chapters.*
