# Shader oracles and verification

A shader oracle tells us what a specified set of outputs should be for the same inputs. It cannot turn a fixture into proof about every invocation, and it cannot tell us whether a shader is faster. See the [RDNA2 reference model](rdna2-model.md) for what the model implements, [Shader translation](shader-translation.md) for the production path, and [Native shader replacements](native-shaders.md) for loading and live timing. For the workflow from candidate selection to replay, see [Static shader recompilation](static-recompilation.md).

## What the comparisons tell us

| Comparison | What it checks | What it does not prove |
| --- | --- | --- |
| Recorded AMD RDNA2 hardware outputs vs CPU model | Given the recorded inputs and work, the model reproduces a physical RDNA2 device’s output byte for byte on the compared ranges. | That the console chip behaves identically or that all title programs are covered. Most fixtures are individual instructions or short kernels. |
| CPU model vs translated host program | An independent execution path checks the translation’s outputs for the same fixture. The two paths share a decoder, not the compiler’s lowering, so a shared decode mistake can escape. | Complete rendering correctness. The model does not reproduce the whole host graphics pipeline. |
| Native replacement vs translated host program and CPU model | Pairwise outputs can separate a replacement mismatch from an existing baseline difference. The `same` harness runs host forms on Microsoft’s software GPU (WARP); it can also use a matching whole-program chip record when available. | A real host GPU follows every WARP rounding rule, or a program with no matching chip record was hardware-verified. |
| Host GPU replay or live game | An offscreen hardware replay tests the host driver/device. In the game, recorder counters show candidate-set selections. A captured draw or dispatch with the exact candidate pipeline and nonempty GPU work establishes narrower in-game coverage. Matched images check the sampled result. | A faster draw/frame or broad visual parity. Check timing independently and compare the original against its own repeated frames to see scene noise. |

## Before treating a result as evidence

See [Verify a shader candidate](shader-verification-workflow.md#before-treating-a-result-as-evidence) for fixture identity, nonempty outputs and controls that must disagree.

## Read the verdict, not just the exit code

See [Read the verdict](shader-verification-workflow.md#read-the-verdict-not-just-the-exit-code) to distinguish bitwise agreement, tolerated differences and missing evidence.

As of 21 December 2026, the recorded chip cases cited for the model were instruction or short-kernel evidence. They did not supply a whole-program chip verdict for the mesh pilot. Keep the fixture type, compared work and device beside any quoted result.

*Checked against train `688adb40f` on 21 December 2026.*
