# Compatibility and known issues

This page describes the supplied Windows VIr runtime. It is not a GPU, device, or OS-version support matrix. Check the notes for your exact package before carrying a result over to another build.

| Status | What it means |
| --- | --- |
| **Known issue** | A problem reproduced on an identified build and setup. Match the build, selected feature, and symptom before applying a workaround. A report without a confirmed reproduction is not a known issue. |
| **Not tested** | There is no verified result for this combination. A successful launch also does not test every feature. Neither means the combination is unsupported. |
| **Unsupported** | A documented requirement is not met, or the runtime explicitly refuses that mode. Name the missing requirement. An unreadable capability or an unrelated startup error is not proof of missing support. |

## What the runtime checks

- **Rendering:** The Windows renderer uses D3D12. Startup refuses when it confirms the device lacks shader barycentrics or Shader Model 6.6 mesh shaders. Host ray tracing requires DXR 1.1; a device reporting DXR 1.0 can start with host ray tracing off. A successful start is not a rendering-correctness result. See [Renderer objects](renderer-objects.md) and [Image reconstruction and frame generation](image-reconstruction.md) for what the session actually used.
- **Audio and input:** The Windows audio path uses WASAPI. No usable output can leave the game running without sound; it does not identify an unsupported device. See [Audio](audio.md) and [Controls and input](controls-and-input.md). A working controller connection does not establish support for all of its effects.
- **Settings:** A choice can be fixed by the launcher or remain inactive when the requested feature is unavailable. Read the effective setting before diagnosing compatibility. See [Settings for players](../settings-for-players.md).

## The selected GPU does not prove a native path ran

If the graphics path you expected did not run, keep the same launch's `gpu` line and the specific capability warning or refusal. `D3D12 runtime: asking Windows` records a requested runtime version, not which runtime loaded; the line may be absent. A capability that could not be read is not a confirmed lack of support.

For native half-precision translation, `host device: native 16-bit shader ops` reports `supported` and `enabled` separately. `supported=true` with `enabled=false` means the general translator's native-half path was not enabled, not that the hardware lacks support. Neither field tells you what an individual shader used. `shader replacement refused: …; the translation is used` is evidence of a fallback for that replacement. To show a specific native shader ran, identify the recorded pipeline and a draw or dispatch with actual work in a capture. See [Native shaders](native-shaders.md).

For a problem on your build, follow [Troubleshooting](troubleshooting.md#save-a-useful-diagnostic). Keep the exact launcher and build, the active settings, and the error or symptom. Review any log before sharing it.

*Checked against train `662087c60` on 21 December 2026.*
*Native path diagnostic checked against `ae3fb5bef`.*
