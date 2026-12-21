# VRAM and residency

Usage, budget, allocation ownership and actual evictions tell you different things. Report GPU memory alongside [host RAM and commit](host-ram.md), not added to it.

## Local and non-local memory

| Counter | What it tells you |
| --- | --- |
| GPU local use and budget | The process’s use and current budget for the selected adapter’s local memory segment. With a discrete GPU this is the VRAM-side measurement. The budget can move and is not the card’s advertised capacity or total adapter use. |
| GPU non-local use and budget | The process’s use and budget in the other GPU memory segment. On the discrete Windows test rig this represents system-side memory used by the GPU. Do not add it to local use and call the sum VRAM, or add it to host counters as if those measurements could not overlap. |

A high sample or budget change is not an eviction. Repeated retirements followed by remakes or reloads can show churn in VIr's own memory policy. To attribute churn to OS residency, look for matching eviction and make-resident evidence.

## VRAM controls

| Control | What it changes |
| --- | --- |
| `LARP_RAM_TWIN_LAZY` | Changes when depth-texture copies are made. Level `2` lets demand-driven copies participate in the governor’s idle release. More may be created later when needed, so check both remakes and visual correctness. |
| `LARP_RAM_TEX_HEAP_COMPACT` | Enables the standalone whole-heap compaction policy. It can operate even in a calm tier. When both policies apply, VIr uses the larger per-frame budget. While standalone compaction is active, the governor does not count those heap releases in its compaction totals, but its longest-step timer can still include the work in a non-calm tier. |
| `LARP_VRAM_GOV` | Off by default. Enables pressure-based scheduling of eligible release and compaction work. On a supporting build, the control port can change `vram_gov` to `on` or `off` for the next frame. It is a runtime-only switch: changing it does not rekey shaders or require a rebuild. |

## VRAM governor tiers

The governor compares local use with the effective budget, VIr's target, and the **near line**: the target minus its reserve, with a floor of about 80% of the effective budget. The highest threshold exceeded determines the requested tier. The ages below are nominal eligibility thresholds, not release deadlines.

| Tier | Threshold | What it can do |
| --- | --- | --- |
| Calm | No threshold exceeded | Starts no new governor releases. Standalone policies can still act. |
| Near | Above the near line | Compacts streamed-texture heaps and considers eligible depth twins after 10 s at rest and idle mesh-prepass arenas after 30 s. |
| Over target | Above VIr's target | Also considers empty texture heaps without an additional idle-age threshold and alias-copy scratch after 10 s idle. The arena age drops to 10 s; the twin age stays at 10 s. |
| Over budget | Above the effective budget | Keeps those release paths and lowers nominal ages to 5 s for twins and 2 s for arenas and alias-copy scratch. |

The tier rises after two consecutive qualifying samples. It falls after two samples at least 256 MiB below the current tier's threshold, or 600 samples at or below that threshold. Resources must still qualify, and recent remakes can lengthen the idle ages. Governor-driven twin release requires `LARP_RAM_TWIN_LAZY=2`; level `3` releases twins separately.

The governor's compaction allowance is 200 µs per frame in near and over-target tiers, and 800 µs over budget. This is a scheduling allowance, not a bound on the longest step. Check actual releases, remakes and step times beside local-memory use.

## Where the allocations come from

Use `card memory by part` to identify a pool, then `card memory, of the layer's own` to narrow down its owner. An owner total is not an extra amount to add to local or non-local use. Some owners allocate outside local memory.

| Owner | What to separate |
| --- | --- |
| Streamed textures and their heaps | Free space inside a heap can be reused without reducing local memory use. A freed texture and a heap actually released to the system are different events. |
| Depth-texture companions | The `depth twins` counters track writable companions for depth textures, not all depth or texture memory. Check how many were deferred or released and how many had to be made again. |
| Mesh-prepass arenas | Check live, free and simultaneously leased arenas, plus allocation time. A free arena may stay reserved for the next burst. |
| Command-list constants | The `list constants` line separates the total bytes in live GPU constant buffers from the aggregate written high-water of those live buffers. Neither field is a transfer counter. |

## Evidence that an allocation policy acted

| Control | What changes | Evidence to check |
| --- | --- | --- |
| `LARP_RAM_TEX_HEAP_IDLE` | Returns empty streamed-texture heaps after they and their pool have been idle long enough. | `streamed textures' heaps`: empty heaps returned idle, and the number and time of heap allocations. |
| `LARP_RAM_VRAM_KEPT_AGE_S` | Drops expired streamed mip textures kept only for reuse. A later request reads them again. | In the mip-cache proof line, `released` means cached textures dropped. `back` means the title requested a dropped name again, not a byte-for-byte resident-memory measurement. |
| `LARP_RAM_VRAM_THROUGH_IDLE_S` | Off when unset. Accepts whole seconds from `1` to `3600`; other values leave this standalone policy off. Retires idle alias-copy scratch from its cache. Recorded command lists keep their references; a later copy may allocate scratch again. The governor can retire the same kind of scratch independently. | `alias copies' through buffers let go idle`: `back` counts remakes for the same view. Dropping a cache reference does not prove that local use fell then. |
| `LARP_RAM_PREPASS_IDLE` | Returns eligible idle arenas when bounded mesh prepass is active, retaining capacity for recent simultaneous demand. | `mesh prepass arenas`: live and free counts, observed leases, idle releases and slowest new allocation. |
| `LARP_RAM_VRAM_CONSTANTS_SHELF` | Lends each recording a whole GPU constants buffer until the list’s last submission completes. | `list constants` / `shelf`: held and lent now, leases, fresh allocations, and releases. |

For the ordering that keeps a live mip safe to sample, see [Streaming](streaming.md#diagnose-an-old-or-missing-mip).

## What the first native drive showed

The int100 `r144on` drive with Ray Reconstruction and the governor enabled spent about 204 seconds in the **near** tier. Over the run the governor emptied 64 heaps through compaction (4,096 MB) and released 149 MB of depth copies. It recorded 589 MB made again within 60 seconds. Those are cumulative activity counters, not a reduction in peak use. The longest compaction step was 10.2 ms; it is not, on its own, proof of a 10.2 ms frame stall.

In the route report, peak local use was 13,077 MB versus 13,226 MB on the older int98 run without the governor. Mean frame time was 28.19 ms versus 27.94 ms. These are separate builds and launches, not a matched on/off comparison; the int100 run also reached just 4,399 MB of available host RAM. The result shows the governor acted. It does not show how much peak memory it saved or that it improved pacing.

For a decision, hold the build, route, render settings and cache state fixed. Confirm the effective setting and that the test enters a tier where the governor can act. Compare matched intervals for local use, peak, remakes, system-memory headroom, frame times and visible output. See [Benchmark methods](benchmarks.md) and [How to read the switch reference](switches.md).

*Checked against train `688adb40f` on 21 December 2026; the governor and alias-copy scratch control were rechecked against `ae3fb5bef` the same day.*
