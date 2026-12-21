# The RDNA2 shader model

VIr’s RDNA2 reference runs supported shader instructions on the CPU. Its job is to answer **what values a particular program writes for particular inputs**, not how fast a GPU runs it. It models 32- and 64-lane waves, lane masks, scalar and vector instructions, control flow, registers, group memory and memory accesses. With explicit starting registers and attributes it can also run supported graphics-stage code and record exports. Selected linear image operations, interpolation and ray–node intersection are modeled. This is not a full renderer or a model of queues, occupancy, cache traffic or frame time. The reference is test-only; the running VIr executable does not consult it.

The reference and the translator share an instruction decoder, not the translator’s intermediate representation or lowering. A mismatch can flag a bad translation, but a decoder error may affect both paths. The two can also disagree on a rule the model marks as open. Inspect the executed operations and report `open` separately from agreement or refusal. A matching output for an open rule is not proof of that rule.

## What the hardware cases established

The 15 December 2026 receipt at `ffd94b403` records **5,907 of 5,907** selected cases matching an AMD `gfx1036` device, and **16 of 16** deliberately wrong controls differing. Each recorded case contains inputs and expected output ranges; the CPU checker runs the same instruction stream on the recorded initial state and compares the specified bytes. The controls check whether the tests reject a wrong result. The corpus is not 5,907 complete game shaders, a console-wide model, or a fresh run of this integration build.

The receipt includes sampled image forms and filter cases; earlier records in that set cover scalar operations, addressing and interpolation. A separate commit, `d0a1ed982`, documents later `image_get_lod` verification against the same chip family. An exact level-of-detail calculation does **not** make sampling from a multi-level image supported. Don’t combine the two receipts into a new total.

## Where the model stops

A case that reaches an unsupported instruction, resource representation or invalid test state can be refused. Examples include actual tiled, compressed and multi-mip image contents, partial-residency image instructions, and some image view or coordinate forms. The model can also report a rule it reached without having an exact answer, or produce a different result under another legal execution order. Missing operations, an open rule or incomplete coverage are limits on the result, not evidence that the game or hardware is wrong.

## Use it without launching the game

Start with a small synthetic fixture or an approved, already recorded hardware case. Identify the exact program, model revision, initial state and output bytes being checked. In an existing test checkout, `igpu_cases_against_the_reference` can replay saved cases entirely on the CPU. Supply the case directory with `LARP_IGPU_CASES`; if it is unset, the test returns without comparing any cases. `LARP_IGPU_STRICT=1` fails the test on a difference or refusal. Check the actual case count and any `open` notices even when the test succeeds. No game launch or new hardware capture is needed to interpret or replay a recorded case.

Use [Shader oracles and verification](shader-oracle.md) to understand the different comparisons. Use a matched GPU replay to check the emitted host shader on its target device. Neither an exact model result nor an exact replay output is a performance measurement.

*Checked against train `688adb40f` on 21 December 2026. Historical hardware receipts: `ffd94b403` and `d0a1ed982`, 15 December 2026.*
