# Image reconstruction and frame generation

VIr tracks three separate things: the resolution the title renders, the resolution it presents, and whether any presented frames were generated. A label such as “3440 × 1440,” “DLSS,” or “2×” does not tell you all three.

## Read the two resolutions

**Output resolution** is the size of the picture VIr presents. **Render resolution** is the size of the title’s image before reconstruction. Upscaler mode scales each side of the output, not the total number of pixels. Below-native scaling rounds the input dimensions to the renderer’s 16-pixel grid. An equal-size Native input within the renderer’s limit preserves the output dimensions without grid rounding.

At 3440 × 1440 output, the layer upscaler takes 3440 × 1440 input in **Native**, 2288 × 960 in **Quality**, and 1728 × 720 in **Performance**. These are examples, not recommendations. If the requested render size exceeds the lighting limit of 4096 pixels on either side, the renderer reduces both sides together. At 5120 × 1440 output, even **Native** takes 4096 × 1152 input.

The **Upscaler** choice `Off` leaves the title’s own upscaler in place. It does not mean the title is rendering at output resolution. The separate **Render scale (title's)** setting applies on that path.

## Know which feature is doing the work

| Feature | What it does |
| --- | --- |
| **DLSS Super Resolution (SR)** | Reconstructs one output image per title frame, using the current input and history. At equal input and output sizes, it still resolves and anti-aliases the image; it does not enlarge it. |
| **DLSS Ray Reconstruction (RR)** | Uses additional scene information to denoise ray-traced reflections and shadows. It takes the place of SR when it can evaluate. It can run with native-size input and does not turn ray tracing or frame generation on. |
| **Frame generation (FG)** | Adds images between frames rendered by the title. A higher displayed cadence is not a higher title-rendered frame rate. The chosen **Frame generator** is separate from the upscaler; FG needs a working layer upscaler and a supported generator. |

See the [NVIDIA DLSS overview](https://www.nvidia.com/en-eu/geforce/technologies/dlss/) for the feature definitions. The behavior below describes the VIr development train, not a guarantee for every build or driver.

RR requires a compatible NVIDIA runtime, HDR input, and valid guides for the frame. If those inputs are absent, DLSS can use SR for that frame; repeated driver refusals can leave SR in use for the rest of the session. The default upscaler selection tries DLSS, then FSR, then the title’s own path. An explicitly requested but unavailable upscaler leaves the title’s path in place. An unavailable explicitly requested frame generator leaves FG off rather than substituting another generator.

## Read what the session actually used

A valid environment value supplied to the executable takes precedence over the saved `settings.ini` choice, and F10 shows the setting as fixed by the environment. The startup `settings` line identifies these overrides. For output resolution, the first valid value wins in this order: `LARP_NATIVE_OUTPUT`, `LARP_NATIVE_SIZE`, `LARP_RESOLUTION`. `LARP_UPSCALER_SCALE` is a separate input-size control. In a VIr-branded build, the `VIR_` alias is copied over its matching `LARP_` key before settings are read.

| State | Where to check |
| --- | --- |
| **Output and render size** | The startup `resolution` line identifies the output selection. The upscaler’s first-dispatch diagnostic, when present, gives its `render` and `upscale` sizes. `DLSS: feature made` logs the dimensions of the feature it created; that line alone does not establish the size of every later dispatch. |
| **Upscaler or scale change** | F10 distinguishes a choice waiting for the title’s frame reset from one waiting for the next start. Output resolution itself is applied at startup. |
| **Ray Reconstruction** | The F10 setting, saved as `ray_reconstruction` or overridden by `LARP_RR`, applies at startup. The status shows whether RR is awaiting a usable pass, unavailable, active, or fallen back. A rising RR count indicates successful evaluations; a feature-created line or a saved setting alone does not. |
| **Frame generation** | The requested generator and multiplier take effect at a subsequent present when supported. Check the active generator and multiplier, not just the saved request. |

**When frame generation is on but motion still looks uneven:** Cycle F9 to the new panel’s Standard or Details view. The main FPS is the title’s frame rate. The extra `fps shown` figure uses accepted swap-chain presents plus any additional presents reported by the generator. It is not a measurement of how evenly frames reached the screen. The Minimal view omits that figure even when frame generation is active. To verify uneven display pacing, compare intervals between displayed frames from the affected window in a capture matched to the same process, swap chain, and time span. A Present-only capture cannot verify those intervals. See [Benchmark methods](benchmarks.md#before-sharing-a-score).

**HDR output:** A saved HDR setting is a request. Look for `swap chain: HDR10 … active` to confirm HDR10 output. VIr can fall back to SDR if the display query fails, the selected output is not in HDR mode, or the swap chain rejects HDR10. The HDR output line does not tell you whether Ray Reconstruction ran.

A single resolution in F9's **Picture** row can mean the sizes match or the input size is unknown. Two sizes describe the last layer request, not proof of a successful evaluation or the whole scored interval. For a native score, keep independent render and output readback for that interval. On the title's own upscaler path, check for the `upscaler: the title's own renders at` line when present; it only logs size changes.

## Keep benchmark labels separate

A native, FG-off result means equal render and output sizes and no generated frames. Record **RR on** and **RR off** as separate cases; RR changes both the picture and the work per frame. A **DLSS Performance, FG-off** result still renders at reduced resolution even on the same display.

Earlier drives recorded both 3440 × 1440 → 3440 × 1440 and 1728 × 720 → 3440 × 1440 at the same output. Some logs also show both RR and SR feature creation in one session. Preserve the measured mode and fallback evidence with every result instead of treating the launch settings as measurements.

## A native-resolution example

These are separate **int91 native 3440 × 1440 parked-noon launches on 20 December 2026**, not a comparison that isolates a single setting. With RR on, the preset D and E runs measured 29.84 ms and 29.02 ms mean frame time, with 6.84 ms and 6.87 ms marked for RR on the GPU. The later RR-off repeat with native-size DLSS SR preset M measured 23.82 ms mean frame time, with 2.92 ms marked for the upscaler. Do not treat the gaps as guaranteed RR overhead: these launches used the earlier traffic setting that could leave ordinary parked cars in the scene, the reconstruction presets differed, and the RR path can change the reflection ray rate. The timing marks describe the instrumented regions, not the entire frame.

See [Settings for players](../settings-for-players.md) for the controls and [Benchmark methods](benchmarks.md) for comparable measurements.

*Checked against train `688adb40f` on 21 December 2026.*
