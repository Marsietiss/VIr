# Renderer defaults

These four values are built into the development train from int99 onward. None comes from the executable’s release preset. They apply when the effective launch environment does not supply an override. See [Check what the launcher fixed](settings-notes.md#check-what-the-launcher-fixed).

| Switch | When unset | What changes |
| --- | --- | --- |
| `LARP_NATIVE_COMPUTE_QUEUE` | On where supported | Eligible title compute lists run on the compute queue; lists that need graphics commands run on the graphics queue. Requires the `defer-lists` build feature and separate queues. |
| `LARP_NATIVE_COMPUTE_RT` | On when the native compute queue is active | Lets an eligible title compute list that VIr opens early to record ray-tracing builds stay on the compute queue. Lists that need a direct queue, or exceed the early-recording limit, still fall back. It does not enable ray tracing. |
| `LARP_STATIC_VIEW_PROMO` | `all` | Every compute program is eligible for promotion of typed views read from fixed table entries. Individual views must still qualify. `1` selects the gated form; `0` disables promotion. This setting affects the shader translation key. |
| `LARP_MESH_PREPASS` | Off | Mesh draws use the normal path unless a prepass is explicitly selected. The release preset no longer sets this switch to `1`. |

When native queue routing is active, it takes precedence over `LARP_ASYNC_COMPUTE`. To disable both compute-routing modes, set `LARP_NATIVE_COMPUTE_QUEUE=0` and `LARP_ASYNC_COMPUTE=0`, then restart. This differs from `LARP_ONE_QUEUE=1`, which puts title compute submissions on the same host queue as graphics.

## When an early compute list qualifies

`LARP_NATIVE_COMPUTE_RT` defaults on in code, not in the release preset. An explicit off value disables just the early-list exception. It is inert without native compute routing and applies only to title compute lists using the normal late-submission path with a host device.

Normally VIr classifies the whole recording after close. A native ray-tracing build can need the host list before then. The early list can use compute only if its recorded prefix has no command the classifier rejects and is below the 3 MiB recording limit. For example, an early prefix containing only compute dispatches and compatible barriers can qualify; a prefix containing a draw or a copy, or one that reaches the limit, uses a direct list on the graphics queue. Once an early compute list has been opened for work recorded directly into it, VIr cannot replay it as a different list type. Later commands use the compute-compatible translation path.

The first `compute builds: ACTED` line reports a routing choice. The `native compute lists per frame` report also counts these lists when taken for submission. Neither is evidence that a specific build executed on the GPU or saved frame time.

## What was measured

On 21 December, in the int98 fixed parked scene with native input, Ray Reconstruction off and parked cars disabled, the four-setting bundle reduced unprofiled mean frame time from 22.12 ms to 21.53 ms. That is a result for the bundle in that scene, not a per-switch gain or a full-route FPS prediction. See [Benchmark methods](benchmarks.md) for what the comparison controls.

*Checked against train `ae3fb5bef` on 21 December 2026.*
