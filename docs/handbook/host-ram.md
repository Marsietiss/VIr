# Host RAM and commit

Use these counters to tell whether VIr is committing more memory or the system is running low on physical RAM. For how those possibilities differ from GPU pressure, start with [Memory and residency](memory.md).

## Host memory counters

| Counter | What it tells you |
| --- | --- |
| Process private commit | How much private committed memory is charged to the process. It is not a count of pages resident in physical RAM. |
| Process working set | How much memory mapped into the process currently occupies physical RAM. It includes shared pages and can shrink under pressure even when private commit does not. |
| System available physical RAM | How much memory the whole system can make available to new work. It depends on other processes, not just VIr. Record the minimum during the measured section, not just the value before launch. |
| System commit headroom | The difference between current system commit and its limit. This is separate from available physical RAM; record both if a run starts paging or allocations fail. |

## Diagnose commit pressure or paging

**Commit pressure:** Follow process-private bytes through comparable steady sections, then look for an allocation group growing with them. If only system commit headroom falls, inspect system-wide load before blaming VIr. A small working set or plenty of free RAM does not rule out commit pressure. Rising private bytes alone do not prove a leak.

**Paging:** Low available RAM, a shrinking or oscillating working set, and process-attributed hard faults in the slow interval support this lead. Ordinary fault counters include soft faults. Hard faults can read mapped files as well as the pagefile; system reads can belong to another process. Missing data is unknown, not zero.

## Host memory controls

A launch or profile can override code defaults. See [How to read the switch reference](switches.md) for what unset means.

| Control | What it changes |
| --- | --- |
| `LARP_RAM_INFLATE_POOL_MB` | Caps how much decompression scratch the workers retain between chunks, in MiB. The current code default is `64`; this is not a cap on all streaming memory. |
| `LARP_RAM_GIVE_SPREAD` | Off by default. Spreads eligible host-memory releases across short runs when the RAM walker is active. Read the longest actual release time; the intended slice length is not a latency bound. |

## Evidence that a host memory policy acted

| Control | What changes | Evidence to check |
| --- | --- | --- |
| `LARP_RAM_SHADER_CONTAINERS` | On when unset; `1` and `on` also enable it, `0` disables it. Shares host-side shader container bytes with variants. After the loading hold, containers backed by a saved record can drop their bytes after at least 60 s without a read and reload on demand. | `shaders … sweep`: look at `freed_now_mb`, `reloads`, `reload_max_ms` and `reload_failed`. `resident_mb` counts shared bytes once per holder, not distinct RAM pages or VRAM. |
| `LARP_RAM_STAGING_SHARE_MB` | Shares idle upload arenas among users. It sets an arena size, not a staging budget. | `staging arenas shared`: pool returns and releases to the system are different events. |
| `LARP_KEEP_GRAPHICS_PIPELINES` | Retains warmed graphics pipelines subject to the keep cap and any active memory-pressure pause. | `pipelines alive`: graphics and compute counts and releases. Read process commit beside it. |

The `pipelines alive` line counts objects, not their VRAM cost. The CPU writes upload staging for later GPU use; staging and its destinations are different allocations. For how in-flight copies affect reuse, see [Streaming](streaming.md).

*Checked against train `688adb40f` on 21 December 2026; the shader-container control was rechecked against `ae3fb5bef` the same day.*
