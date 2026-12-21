# Native shader replacements

Normally VIr binds the host program emitted by [shader translation](shader-translation.md). A native replacement supplies precompiled host code for one program and stage. It replaces the executable shader body, not the pipeline or the renderer’s resource and ordering rules. The binding layout and outputs still have to match. See [From a title draw to the screen](frame-walk.md) for where it binds.

## Hand-written and lifted forms

A hand-written form and a lifted form use the same replacement loader. The lifter starts from the translator’s intermediate representation, preserves the program’s operations, control flow and resource accesses, and emits structured HLSL for the host compiler. For some mesh programs it can express the work as a host mesh group instead of reproducing the translator’s lane passes. It refuses shapes or operations it cannot handle; the translated form remains the fallback. Several mesh programs have passed replay. A compute emitter in development does not establish parity or speedup for hot compute programs. `LARP_REWRITE_DIR` is a launch overlay, not a new default.

## Three different proofs

1. **Same outputs in a nonempty replay.** `tools/same/same.sh` compares the replacement against the translation on the same inputs and, when available, a reference. It checks mesh counts and drawn outputs, pixel targets or compute writes as appropriate. `NOTHING TO COMPARE` is not a pass. Run a deliberately incorrect form through the same fixture as a negative control: the mesh pilot detected a planted operand swap. A pass establishes the compared outputs on the tested inputs, not every input, real-GPU rounding or visual equivalence in the game.
2. **Selected, bound, and exercised are separate.** `LARP_FORM_ALT` prepares eligible second pipelines before scoring. `forms ready` and a successful pick prove preparation, not use. The log's `second forms bound` line counts second forms selected by the command recorder by set, before binding can fail. Check the selection and fallback counts, then tie the exact candidate pipeline to nonempty GPU work before making a program-specific claim.
3. **Faster at the right level.** Alternate forms in matched blocks, keep the same camera and render options, and compare the program’s GPU markers and the whole frame separately. A capture tool or a second form can change measurement conditions. Measure final performance with only the candidate loaded and with diagnostics off; see [Benchmark methods](benchmarks.md).

`LARP_SHADER_SAVE` dumps shader containers and available translations; it is not replay input by itself. `LARP_PROGRAM_CAPTURE` records bounded inputs for selected programs. GPU input readback adds work and can miss unsupported inputs. A capture is not a complete snapshot of GPU memory. Keep diagnostic data out of the book and repo.

## Measured so far

On 21 December 2026, **int99** used a **parked-noon scene before the parked-car fix** at **native 3440 × 1440 with Ray Reconstruction off**. Ordinary parked cars could still vary in this setup. This is diagnostic card-marker evidence, not a clean whole-frame comparison or a route score.

| Variant against the translation | `ff2afa5e` card time | Whole frame |
| --- | ---: | --- |
| Lifted | 0.282 → 0.208 ms | +0.06 ±0.02 ms |
| Lifted, no-zero-row diagnostic | 0.273 → 0.199 ms | +0.06 ±0.02 ms |
| Lifted, all GPU markers enabled | 0.275 → 0.204 ms | +0.16 ±0.21 ms; inconclusive |

The named GPU timing stretches held at 15 per frame in both arms. The `db875f50` mesh pilot showed no card-time gain. The repeated ~26% reduction is local to one measured program, not a frame-time win. A separate translation-only loop test was disturbed by a camera change, so it did not establish the cause. The next comparison needs more proven programs and a launch with the replacement as the only form.

*Checked against train `688adb40f` on 21 December 2026.*
