# Shader translation

VIr converts the title’s rendering programs into code that host Direct3D 12 can use. The translator is in `crates/larp-shader`; the renderer consumes its output in `crates/larp-gpu`. A shader translation is not yet a compiled graphics pipeline. See [Architecture](architecture.md) and [From a title draw to the screen](frame-walk.md).

## From the source program to DXIL

1. **Decode.** Read the shader container and decode its GFX10 instructions. The decoded program includes the shader stage, control flow, and resource information.
2. **Make register values explicit.** Build a single static assignment (SSA) representation. Each write creates a value that following reads refer to; a merge selects the incoming value when control flow rejoins. Lane masks and registers that instructions read implicitly become explicit, so the compiler can reason about which values must survive.
3. **Lower and emit.** Convert operations and resource access to their host forms. Emit a DXIL container and binding metadata. The host still combines the shader with its root signature and other pipeline state before drawing or dispatching.

A translator cut is a narrow optimization pass, not a graphics-quality preset. It may affect only an eligible instruction pattern or a listed program. Check that the pass reached that program, that output and bindings remain correct, and that the measured GPU work changed. A validator accepting a container does not establish that it draws the same picture.

For example, set `LARP_RECOMPILE=best:1d4d2029` in both arms. Leave `LARP_SHADER_CUT` unset in the control and set it to `1d4d2029` in the candidate. This adds the proof pass also controlled globally by `LARP_CLAMP_PROVE`. It removes an unsigned clamp only when it can prove that the input never exceeds the clamp's constant limit; otherwise the clamp stays. The cut selector accepts listed eight-digit IDs and respects the `best:` filter. The changed pass set enters this program's translation key, not unrelated programs' keys. Selecting the cut does not prove that it removed a clamp, that the resulting shader bound in game, or that it ran faster.

For a source-level example of the translation stages and their failure boundaries, see [Shader lowering internals](shader-lowering-internals.md).

## Three different kinds of reuse

| Cache | What it reuses | What can prevent reuse |
| --- | --- | --- |
| **Translated shader** | The translator’s shader and binding metadata. | A different input container, relevant translator source or settings, or a rule that applies to that program. A change to a scoped rule can affect only its programs. |
| **Host pipeline blob** | The driver’s compiled pipeline for a specific host description. | A changed shader, root signature or pipeline state gives a different description. Native Windows also scopes persistent blobs to adapter, driver and PIX mode; when that identity is incomplete, blobs stay in process. |
| **Warm manifest** | A prior title pipeline’s mapping to its cached host blob. This can avoid translating and describing a pipeline just to look up that blob. | The manifest checks its own build, configuration and host identity. A mapping is useful only if the corresponding blob is still present. A stale manifest does not mean every translated shader or compiled blob is unusable. |

The [switch reference](switches.md) labels each entry by key. `Shader` means the value can enter the translation key; a per-program rule can narrow which programs are affected. `Manifest` means it can affect the warm-manifest identity without entering the translation key. `Runtime` means it is excluded from both identities, not that it is live-editable.

## Test a candidate form

`LARP_SHADER_REPLACE` selects a checked set of replacement shaders. `LARP_REWRITE_DIR` selects a second replacement set that takes precedence for matching programs. These are launch settings. Replacements belong to the rendering pipeline that binds them, not in the base translated-shader cache; an incompatible binding can cause a candidate to be refused.

`LARP_FORM_ALT` is a diagnostic for alternating the normal and candidate forms in one process. It repeats the unchanged translation as a control, excludes programs that fail that control, and prepares eligible second pipelines before the comparison. Its counters report candidate selections while recording, not successful host binds or execution. Keeping both forms resident can itself change a measurement. Use [Benchmark methods](benchmarks.md) to compare matched work, sampled output, per-program GPU time and unprofiled frame time. Report those as separate results.

*Checked against train `688adb40f`; scoped cut example checked against `ae3fb5bef` on 21 December 2026.*
