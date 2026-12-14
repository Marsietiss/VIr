# #5475 ray-query replacements (`LARP_RQ_5475`)

Another build of 70 programs of `shaders/replace` (64 changed by #5475, 6 more by its follow-ups): upstream PR #5475 (xinsys, "compile RT replacement
shaders at -O3 with RayQuery & branch optimizations", merged as 5616ce07) with the fixes made on top of
it upstream:

| commit | author | what |
|---|---|---|
| 5616ce07 (#5475) | xinsys | the ray-query and branch rewrites of the RT replacements, 16-bit sort keys |
| 905c8040 | aptenstudio | keep a NaN's sign and payload in the f16 sort keys |
| 321ac4f3 | aptenstudio | refuse a 16-bit replacement on a device without native 16-bit ops (loader, not here) |
| 5ea84561 | aptenstudio | the RT position counters only under `LARP_RT_COUNTS`, built as their own variant |
| 35746f06 (#4871) | montesbelosent-cloud | clamp a negative TMin in seven hand-written ray queries |
| 62785bee (#3958) | Hoernchen | count the local-shadow denoise records on the ballot taken before the branch |
| 9e7b1c3c (#5603) | jstBRA | structured -O3 `191ecaed66eea3b1`, under the Blackwell 616-620 compiler's limit |

`6d7fe7745ab9c6d8` keeps our FRONTGROVE-P9-PORT blocks (`LARP_P9_WAVE_MATCH`, `LARP_P9_NO_POSITION_COUNTS`),
so P9 and #5475 can both be on. GPL-3.0-or-later, as the rest of the tree; credits in `CREDITS.md`.

## How it is built and picked

`apps/larp/build.rs` compiles each `<hash>.<stage>.hlsl` here into `target/shader-replace/rq/`, with
`-enable-16bit-types` and `shaders/replace` as the include folder for the includes this folder does not
change (`view_heap_layout.hlsli`, `p9_wave_binning.hlsli`, `noise_shuffle.hlsli`). Beside each it builds what upstream builds:
`heap-2097152/` (the 2M-slot heap), `nvidia-od/` (`191ecaed66eea3b1`), `rt-counts/` (a source that uses
`LARP_RT_COUNTS`, with the counters) and, for `6d7fe7745ab9c6d8`, `p9/`. The default outputs of
`shaders/replace` are built exactly as before (same flags, same inputs).

Every file here replaces a program the default set replaces: the layer takes the default file's
structure views (`.views`) and interface for it, so none is kept here (upstream's `.views` differ from
ours in their comments only). The build refuses a source here without a default one.

`LARP_RQ_5475` (launch, default unset):

| value | what runs |
|---|---|
| unset, `0`, `off` | the default builds; `rq/` is not read and is not part of the pipelines' key |
| `1` | each program's `rq/` build (no position counters, as upstream ships it); P9 on top with `LARP_P9_6D7FE774=1` |
| `counts` | as `1`, but the `rq/rt-counts/` builds, which write the counters `rt::positions_report` reads |

A program without an `rq/` build, or whose `rq/` build lacks the heap's variant, keeps its default
build. In a folder that holds the micromap bake (`omm-bake.marker`), `6d7fe7745ab9c6d8` keeps its bake
build. On a device without native 16-bit shader operations the 16-bit builds are refused and the
program's translation runs.
