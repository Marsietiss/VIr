# Static shader recompilation

Static recompilation prepares host shader replacements ahead of play. A replacement covers a specific program and stage; it must preserve the inputs, interface and output the running renderer expects. The renderer keeps its normal path for programs without an accepted replacement.

VIr already uses selected native shader forms and per-program translator tuning. They are not the same thing: `LARP_RECOMPILE=best` selects translation options for listed programs, while the experimental `LARP_REWRITE_DIR` path loads precompiled replacements. The broader static-recompilation effort is an experiment, not a new default.

## Measure coverage before chasing a fast shader

1. **Census.** Record the programs that actually bind in a named workload, their stages and queues, their frequency, and their total GPU time. Rank families by time across all occurrences, not by the duration of one call or the number of shader files. If a timestamp covers mesh and pixel work together, keep that draw’s time grouped or mark any split as an estimate.
2. **Lift.** Generate a host form while the program’s operations and workgroup structure are still visible. Preserve the binding interface the running renderer expects. Record unsupported operations, missing inputs, and compiler refusals instead of counting those programs as completed.
3. **Prove.** Compare outputs against the translation on inputs that exercise the work. Matching empty output does not show that the candidate works. Keep unfinished or inconclusive comparisons out of the verified set. See [Verify a shader candidate](shader-verification-workflow.md#before-treating-a-result-as-evidence) and [The RDNA2 shader model](rdna2-model.md).
4. **Bind.** Check that the exact executable accepts the candidate and that gameplay binds it for the intended program and stage. A file on disk or a successful offline compile is not coverage in game.
5. **Time.** Compare matched unprofiled frames and report GPU timing separately. Alternation can isolate one candidate, but keeping both forms can add work. A candidate-only comparison of the verified set tests the broader effect. See [Benchmark methods](benchmarks.md).

Track both the fraction of scene programs that bind a verified replacement and the fraction of observed GPU time those programs account for. Keep blocked work in the denominator, and report unassigned spans separately. Both figures describe that scene and configuration, not the whole title. GPU work can also overlap across queues, so covered time is not a forecast of savings.

## Where the proof needs more care

- **Skinned or animated geometry:** Check moving as well as parked cases. A quiet pose can miss a difference in posed vertices or later frames.
- **Mesh:** Check emitted geometry and output counts, not just that the shader ran. Time attributed to a draw may belong to rasterization or its pixel shader rather than the mesh stage.
- **Compute:** Preserve workgroup behavior and memory writes. A capture that misses GPU-produced input or an output range leaves a coverage gap, not evidence of equivalence.

The earlier [native shader pilots](native-shaders.md) found both a faster individual program and a flat one; they did not establish a whole-frame gain. A breadth census identifies where verified coverage could matter. It does not show that the broader set is faster.

*Checked against train `688adb40f` on 21 December 2026. No new benchmark was run for this chapter.*
